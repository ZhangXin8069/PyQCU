# [PASS-v20261220]
"""Four-stage multi-field 3D Laplacian matvec facade (``pyqcu.laplace_matvec``).

This mirrors :class:`pyqcu.matvec.matvec` (``give -> init -> run -> end``)
for the 3D gauge-covariant colour Laplacian on a local slab:

* field layout ``[color=3, x, y, z]`` (no spin, no time, no parity);
* gauge layout ``[color_out=3, color_in=3, direction=3, x, y, z]``;
* operator ``L x(n) = 6 x(n) - sum_mu [ U_mu(n) x(n+mu)
  + U_mu(n-mu)^dag x(n-mu) ]`` with ``mu in {x, y, z}``.

The public interface deliberately mirrors ``pyqcu.matvec`` / ``pyqcu.mrhs``:
``give(local_fermion_out_list_in_Cxyz=..., local_fermion_in_list_in_Cxyz=...,
local_gauge_in_CCDxyz=..., whole_lat_size=..., grid_size=...,
matvec_batch=..., backend=...)`` then ``init()``, ``run()`` and ``end()``.
The input/output lists are held by reference and may be replaced between
``init()`` and ``end()``; ``end()`` never frees the caller's fields or gauge.

Backends
--------
``torch`` (alias ``reference``)
    Vectorised Torch/CANN implementation with arbitrary gauge, optional
    spatial boundary phases, and distributed MPI halo exchange on the three
    spatial axes.  ``matvec_batch > 1`` fuses the chunk into one batched
    einsum and one face exchange per axis.
``cuda`` (alias ``dcu``)
    Native ``applyLaplacianQcu`` on the CUDA/DCU device (requires the CUDA
    bridge and a device tensor).
``kupl``
    Native ``applyLaplacianQcu`` on CPU via the independent KUPL library.

Native backends are periodic in the three spatial directions (the current
native kernel has no boundary-phase table); a non-periodic spatial
``boundary_phase`` is rejected fail-closed for ``cuda``/``kupl``.  ``auto``
resolves to ``torch``.
"""
from __future__ import annotations

import math
import os
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["LaplaceMatvec", "laplace_matvec"]


def _torch_module():
    import pyqcu.cann as _cann
    return _cann.torch


def _is_tensor(value: Any) -> bool:
    return (hasattr(value, "detach") and hasattr(value, "is_contiguous")
            and hasattr(value, "device") and hasattr(value, "dtype"))


def _require_tensor(value: Any, name: str) -> Any:
    if not _is_tensor(value):
        raise TypeError(
            f"{name} must be a torch.Tensor (complex64/complex128), got "
            f"{type(value)!r}")
    dtype = str(value.dtype)
    if dtype not in ("torch.complex64", "torch.complex128"):
        raise TypeError(f"{name} must be complex64 or complex128, got {value.dtype}")
    if not bool(value.is_contiguous()):
        raise ValueError(f"{name} must be contiguous")
    return value


def _tuple3(values: Sequence[int], name: str) -> tuple[int, int, int]:
    try:
        result = tuple(int(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain positive integers") from exc
    if len(result) not in (3, 4):
        raise ValueError(f"{name} must contain three or four extents, got {result}")
    if len(result) == 4 and result[3] != 1:
        raise ValueError(
            f"{name} must be 3D (or 4D with extent 1 on axis 3), got {result}")
    if any(result[axis] <= 0 for axis in range(3)):
        raise ValueError(f"{name} extents must be positive, got {result}")
    return result[:3]  # type: ignore[return-value]


def _mpi_state() -> tuple[int, int]:
    try:
        from mpi4py import MPI
    except Exception:
        return 0, 1
    if MPI.Is_initialized():
        comm = MPI.COMM_WORLD
        return int(comm.Get_rank()), int(comm.Get_size())
    return 0, 1


def _rank_coord(rank: int, grid: tuple[int, int, int]) -> tuple[int, int, int]:
    grid4 = (grid[0], grid[1], grid[2], 1)
    coord = np.unravel_index(int(rank), grid4, order="C")
    return tuple(int(value) for value in coord[:3])  # type: ignore[return-value]


def _exchange_halo_tensor(tensor: Any, axis: int, grid: tuple[int, int, int],
                          rank: int, tag_base: int) -> tuple[Any, Any] | None:
    """Return ``(first_halo, last_halo)`` from rank-neighbours on ``axis``."""
    if grid[axis] <= 1:
        return None
    from mpi4py import MPI
    torch = _torch_module()
    comm = MPI.COMM_WORLD
    spatial_axis = tensor.ndim - 3 + axis
    coord = _rank_coord(rank, grid)

    def neighbor(delta: int) -> int:
        c = list(coord)
        c[axis] = (c[axis] + delta) % grid[axis]
        return int(np.ravel_multi_index((*c, 0), (*grid, 1), order="C"))

    plus = neighbor(1)
    minus = neighbor(-1)
    low = tensor.select(spatial_axis, 0).detach().cpu().contiguous().numpy()
    high = tensor.select(spatial_axis, tensor.shape[spatial_axis] - 1
                         ).detach().cpu().contiguous().numpy()
    recv_low = np.empty_like(low)
    recv_high = np.empty_like(high)
    comm.Sendrecv(
        sendbuf=high, dest=plus, sendtag=int(tag_base),
        recvbuf=recv_high, source=minus, recvtag=int(tag_base))
    comm.Sendrecv(
        sendbuf=low, dest=minus, sendtag=int(tag_base) + 1,
        recvbuf=recv_low, source=plus, recvtag=int(tag_base) + 1)
    first_halo = torch.from_numpy(recv_high).to(
        device=tensor.device, dtype=tensor.dtype)
    last_halo = torch.from_numpy(recv_low).to(
        device=tensor.device, dtype=tensor.dtype)
    return first_halo, last_halo


def _torch_laplacian_apply(batch_fields: Any, gauge_axes: list[Any], *,
                           grid: tuple[int, int, int], rank: int,
                           phase: tuple[int, int, int, int]) -> Any:
    """Apply the 3D Laplacian to ``[B,3,x,y,z]`` with arbitrary gauge."""
    torch = _torch_module()
    x = batch_fields
    out = x * 6.0
    coord = _rank_coord(rank, grid)
    for axis in range(3):
        spatial_axis = x.ndim - 3 + axis
        g = gauge_axes[axis]
        g_spatial_axis = g.ndim - 3 + axis
        x_halo = _exchange_halo_tensor(
            x, axis, grid, rank, 0x3100 + 16 * axis)
        g_halo = _exchange_halo_tensor(
            g, axis, grid, rank, 0x3110 + 16 * axis)
        if x_halo is None:
            x_fwd = torch.roll(x, shifts=-1, dims=spatial_axis)
            x_bwd = torch.roll(x, shifts=1, dims=spatial_axis)
            g_bwd = torch.roll(g, shifts=1, dims=g_spatial_axis)
        else:
            first_halo, last_halo = x_halo
            x_fwd = torch.roll(x, shifts=-1, dims=spatial_axis)
            x_bwd = torch.roll(x, shifts=1, dims=spatial_axis)
            idx = [slice(None)] * x_bwd.ndim
            idx[spatial_axis] = 0
            x_bwd[tuple(idx)] = first_halo
            idx[spatial_axis] = x_fwd.shape[spatial_axis] - 1
            x_fwd[tuple(idx)] = last_halo
            g_first, _g_last = g_halo  # type: ignore[misc]
            g_bwd = torch.roll(g, shifts=1, dims=g_spatial_axis)
            gidx = [slice(None)] * g_bwd.ndim
            gidx[g_spatial_axis] = 0
            g_bwd[tuple(gidx)] = g_first
        if phase[axis] < 0:
            if coord[axis] == 0:
                idx = [slice(None)] * x_bwd.ndim
                idx[spatial_axis] = 0
                x_bwd = x_bwd.clone()
                x_bwd[tuple(idx)] = -x_bwd[tuple(idx)]
            if coord[axis] == grid[axis] - 1:
                idx = [slice(None)] * x_fwd.ndim
                idx[spatial_axis] = -1
                x_fwd = x_fwd.clone()
                x_fwd[tuple(idx)] = -x_fwd[tuple(idx)]
        forward = torch.einsum("ocxyz,bcxyz->boxyz", g, x_fwd)
        backward_matrix = torch.conj(g_bwd).transpose(0, 1)
        backward = torch.einsum(
            "ocxyz,bcxyz->boxyz", backward_matrix, x_bwd)
        out = out - forward - backward
    return out.contiguous()


class laplace_matvec:
    """Stateful four-stage multi-field 3D Laplacian matvec facade."""

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._local_inputs: list[Any] = []
        self._local_outputs: list[Any] = []
        self._local_gauge: Any = None
        self._torch_gauge_axes: list[Any] = []
        self._native_session: Any = None
        self._native_backend: str | None = None
        self._init_gauge_ref: Any = None
        self._init_seconds: float | None = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None
        self._validated_signature: Any = None
        self._validated_value: Any = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_fermion_out_list_in_Cxyz: Any = None,
            local_fermion_in_list_in_Cxyz: Any = None,
            local_gauge_in_CCDxyz: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            matvec_verbose: Any = False,
            *,
            matvec_batch: int = 1,
            backend: str = "torch",
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "laplace_matvec":
        """Store production inputs and parameters (no tensor copies)."""
        if self._initialized:
            raise RuntimeError(
                "laplace_matvec is already initialized; call end() before give()")
        if local_fermion_in_list_in_Cxyz is None:
            raise ValueError(
                "give() requires local_fermion_in_list_in_Cxyz (list of "
                "rank-local [3,x,y,z] color fields)")
        if local_fermion_out_list_in_Cxyz is None:
            raise ValueError(
                "give() requires local_fermion_out_list_in_Cxyz (list of "
                "rank-local [3,x,y,z] color fields)")
        if local_gauge_in_CCDxyz is None:
            raise ValueError(
                "give() requires local_gauge_in_CCDxyz "
                "([3,3,3,x,y,z] rank-local spatial gauge links)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError(
                "give() requires whole_lat_size and grid_size")
        if not isinstance(local_fermion_in_list_in_Cxyz, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_Cxyz must be a non-empty list of "
                "torch.Tensors")
        if not isinstance(local_fermion_out_list_in_Cxyz, (list, tuple)):
            raise TypeError(
                "local_fermion_out_list_in_Cxyz must be a non-empty list of "
                "torch.Tensors")
        inputs = local_fermion_in_list_in_Cxyz
        outputs = local_fermion_out_list_in_Cxyz
        if not inputs or not outputs:
            raise ValueError("fermion input/output lists must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input and output field lists differ in length: "
                f"{len(inputs)} != {len(outputs)}")
        if isinstance(matvec_batch, bool):
            raise TypeError("matvec_batch must be a positive integer")
        try:
            batch = int(matvec_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError("matvec_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(f"matvec_batch must be >= 1, got {matvec_batch}")
        if batch > len(inputs) or len(inputs) % batch:
            raise ValueError(
                f"matvec_batch={batch} must be a divisor of the number of "
                f"input fields ({len(inputs)})")

        whole = _tuple3(whole_lat_size, "whole_lat_size")
        if isinstance(grid_size, (str, bytes)):
            raise TypeError("grid_size must contain positive integers")
        grid4 = tuple(int(value) for value in grid_size)
        if len(grid4) == 4:
            if grid4[3] != 1:
                raise ValueError(
                    "the 3D Laplacian requires grid_size[3] == 1, got "
                    f"{grid4}")
            grid = grid4[:3]
        elif len(grid4) == 3:
            grid = grid4
        else:
            raise ValueError(
                f"grid_size must contain three or four integers, got {grid4}")
        if any(value <= 0 for value in grid):
            raise ValueError(f"grid_size extents must be positive, got {grid}")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(3):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(3))

        gauge = _require_tensor(local_gauge_in_CCDxyz, "local_gauge_in_CCDxyz")
        if tuple(int(v) for v in gauge.shape) != (3, 3, 3, *local_shape):
            raise ValueError(
                "local_gauge_in_CCDxyz must have shape "
                f"[3,3,3,{local_shape[0]},{local_shape[1]},{local_shape[2]}], "
                f"got {tuple(gauge.shape)}")
        expected_field = (3, *local_shape)
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_Cxyz[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_field:
                raise ValueError(
                    f"local_fermion_in_list_in_Cxyz[{index}] must have shape "
                    f"{expected_field}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_in_list_in_Cxyz[{index}] must match gauge "
                    "dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_Cxyz[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_field:
                raise ValueError(
                    f"local_fermion_out_list_in_Cxyz[{index}] must have shape "
                    f"{expected_field}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_out_list_in_Cxyz[{index}] must match gauge "
                    "dtype/device")
        if dtype is not None:
            if isinstance(dtype, str):
                aliases = {"c64": "torch.complex64", "c128": "torch.complex128",
                           "complex64": "torch.complex64",
                           "complex128": "torch.complex128"}
                wanted = aliases.get(dtype.lower(), dtype)
            else:
                wanted = str(dtype)
            if str(gauge.dtype) != wanted:
                raise TypeError(
                    f"dtype {dtype!r} does not match gauge dtype {gauge.dtype}")
        if device is not None and str(device) != str(gauge.device):
            raise ValueError(
                f"device {device!r} does not match gauge device {gauge.device}")

        backend_name = str(backend).strip().lower()
        if backend_name in ("auto", "reference", "torch"):
            backend_name = "torch"
        elif backend_name == "dcu":
            backend_name = "cuda"
        if backend_name not in ("torch", "cuda", "kupl"):
            raise ValueError(
                "laplace_matvec backend must be 'torch'/'reference', 'cuda', "
                f"'kupl' or 'auto', got {backend!r}")
        if backend_name == "cuda" and gauge.device.type != "cuda":
            raise ValueError(
                "laplace_matvec backend='cuda' requires CUDA tensors, got "
                f"{gauge.device}")
        if backend_name == "kupl" and gauge.device.type != "cpu":
            raise ValueError(
                "laplace_matvec backend='kupl' requires CPU tensors, got "
                f"{gauge.device}")

        if boundary_phase is not None:
            phase = tuple(int(v) for v in boundary_phase)
            if len(phase) != 4 or any(v not in (-1, 1) for v in phase):
                raise ValueError(
                    "boundary_phase must contain four entries in {-1, +1}, "
                    f"got {boundary_phase}")
        else:
            phase = None
        if t_boundary is not None:
            if int(t_boundary) not in (-1, 1):
                raise ValueError("t_boundary must be +1 or -1")
            if phase is not None:
                raise ValueError("pass either boundary_phase or t_boundary, not both")
            phase = (1, 1, 1, int(t_boundary))
        if backend_name in ("cuda", "kupl"):
            spatial_phase = (1, 1, 1) if phase is None else phase[:3]
            if tuple(spatial_phase) != (1, 1, 1):
                raise NotImplementedError(
                    "native 3D Laplacian ABI has no boundary-phase table; "
                    "non-periodic spatial boundary_phase requires backend='torch'")

        self.local_fermion_in_list_in_Cxyz = local_fermion_in_list_in_Cxyz
        self.local_fermion_out_list_in_Cxyz = local_fermion_out_list_in_Cxyz
        self.local_gauge_in_CCDxyz = local_gauge_in_CCDxyz
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.matvec_verbose = matvec_verbose
        self.matvec_batch = batch
        self.backend = backend_name
        self.boundary_phase = phase
        self.t_boundary = (None if t_boundary is None else int(t_boundary))
        self.dtype = gauge.dtype
        self.device = gauge.device
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._local_inputs = []
        self._local_outputs = []
        self._local_gauge = None
        self._torch_gauge_axes = []
        self._native_session = None
        self._native_backend = None
        self._init_gauge_ref = None
        self._init_seconds = None
        self._last_report = None
        self._last_run_seconds = None
        self._validated_signature = None
        self._validated_value = None
        if bool(matvec_verbose):
            print(
                "PYQCU::LAPLACE_MATVEC::GIVE:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} nfields={len(inputs)} matvec_batch={batch} "
                f"dtype={self.dtype} device={self.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-input validation
    # ------------------------------------------------------------------
    def _validate_current_fields(self, *, label: str) -> tuple[
            list[Any], list[Any], tuple[int, int, int], tuple[int, int, int]]:
        if not self._given:
            raise RuntimeError(f"{label}: give() must be called first")
        gauge = self.local_gauge_in_CCDxyz
        inputs_raw = self.local_fermion_in_list_in_Cxyz
        outputs_raw = self.local_fermion_out_list_in_Cxyz
        if (isinstance(inputs_raw, (list, tuple))
                and isinstance(outputs_raw, (list, tuple))
                and _is_tensor(gauge)):
            signature = (
                id(gauge), gauge.dtype, gauge.device,
                tuple(int(v) for v in gauge.shape),
                id(inputs_raw), tuple(id(v) for v in inputs_raw),
                id(outputs_raw), tuple(id(v) for v in outputs_raw),
            )
            if signature == self._validated_signature:
                cached = self._validated_value
                return (list(cached[0]), list(cached[1]),
                        cached[2], cached[3])
        _require_tensor(gauge, "local_gauge_in_CCDxyz")
        whole = _tuple3(self.whole_lat_size, "whole_lat_size")
        grid = _tuple3(self.grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(3):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(3))
        if tuple(int(v) for v in gauge.shape) != (3, 3, 3, *local_shape):
            raise ValueError(
                f"local_gauge_in_CCDxyz shape {tuple(gauge.shape)} does not "
                f"match local lattice {local_shape}")
        if gauge.dtype != self.dtype or gauge.device != self.device:
            raise TypeError(
                "local_gauge_in_CCDxyz dtype/device changed since give()")
        inputs = self.local_fermion_in_list_in_Cxyz
        outputs = self.local_fermion_out_list_in_Cxyz
        if not isinstance(inputs, (list, tuple)) or not isinstance(outputs, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_Cxyz and "
                "local_fermion_out_list_in_Cxyz must be lists of torch.Tensors")
        if not inputs or not outputs:
            raise ValueError("fermion input/output lists must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input/output list length mismatch: {len(inputs)} != {len(outputs)}")
        batch = self.matvec_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("matvec_batch must be a positive integer")
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"matvec_batch must be >= 1, got {batch}")
        if batch > len(inputs) or len(inputs) % batch:
            raise ValueError(
                f"matvec_batch={batch} must be a divisor of the number of input "
                f"fields ({len(inputs)})")
        expected = (3, *local_shape)
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_Cxyz[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_in_list_in_Cxyz[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_in_list_in_Cxyz[{index}] must match gauge "
                    "dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_Cxyz[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_out_list_in_Cxyz[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_out_list_in_Cxyz[{index}] must match gauge "
                    "dtype/device")
        result = (list(inputs), list(outputs), local_shape, grid)
        if (isinstance(inputs_raw, (list, tuple))
                and isinstance(outputs_raw, (list, tuple))
                and _is_tensor(gauge)):
            self._validated_signature = (
                id(gauge), gauge.dtype, gauge.device,
                tuple(int(v) for v in gauge.shape),
                id(inputs_raw), tuple(id(v) for v in inputs_raw),
                id(outputs_raw), tuple(id(v) for v in outputs_raw),
            )
            self._validated_value = (list(inputs), list(outputs),
                                     local_shape, grid)
        return result  # type: ignore[return-value]

    def _pinned_phase(self) -> tuple[int, int, int, int]:
        if self.boundary_phase is not None:
            return tuple(int(v) for v in self.boundary_phase)  # type: ignore[return-value]
        if self.t_boundary is not None:
            return (1, 1, 1, int(self.t_boundary))
        return (1, 1, 1, 1)

    # ------------------------------------------------------------------
    # Torch gauge-covariant 3D Laplacian
    # ------------------------------------------------------------------
    def _torch_laplacian(self, batch_fields: Any, gauge: Any, *,
                         grid: tuple[int, int, int], rank: int,
                         phase: tuple[int, int, int, int]) -> Any:
        """Apply the 3D Laplacian to ``[B,3,x,y,z]`` with arbitrary gauge."""
        return _torch_laplacian_apply(
            batch_fields, self._torch_gauge_axes, grid=grid, rank=rank,
            phase=phase)

    def _apply_torch_chunk(self, chunk: list[Any], outputs: list[Any]) -> float:
        torch = _torch_module()
        started = perf_counter()
        stacked = torch.stack(chunk, dim=0).contiguous()
        result = self._torch_laplacian(
            stacked, self._local_gauge, grid=self.grid_size, rank=_mpi_state()[0],
            phase=self._pinned_phase())
        if tuple(int(v) for v in result.shape) != tuple(int(v) for v in stacked.shape):
            raise RuntimeError(
                f"laplace matvec returned shape {tuple(result.shape)}, "
                f"expected {tuple(stacked.shape)}")
        for index, output in enumerate(outputs):
            output.copy_(result[index])
        return perf_counter() - started

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "laplace_matvec":
        """Initialize the selected backend operator (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError(
                "this laplace_matvec instance has ended; call give() again")
        if self._initialized:
            return self
        inputs, _outputs, local_shape, grid = self._validate_current_fields(
            label="init")
        gauge = self.local_gauge_in_CCDxyz
        started = perf_counter()
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            (str(int(grid[0])), str(int(grid[1])), str(int(grid[2])), "1"))
        from pyqcu import tools as _tools
        observed = tuple(int(v) for v in _tools.give_grid_size())
        if observed != (*grid, 1):
            raise RuntimeError(
                f"process grid {observed} does not match grid_size {grid}")

        if self.backend == "torch":
            torch = _torch_module()
            self._torch_gauge_axes = [
                gauge[:, :, axis].contiguous() for axis in range(3)
            ]
            self._local_gauge = gauge
            self._local_inputs = inputs
            self._local_outputs = _outputs
        else:
            if self.backend == "cuda":
                torch = _torch_module()
                if gauge.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.set_device(gauge.device)
            from pyqcu.torch.tools._laplacian import NativeLaplacianSession
            self._native_session = NativeLaplacianSession(
                inputs[0], backend=self.backend, gauge=gauge,
                grid=(*grid, 1), device=gauge.device, dtype=None)
            self._native_backend = self.backend
        self._init_gauge_ref = gauge
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.matvec_verbose):
            print(
                "PYQCU::LAPLACE_MATVEC::INIT:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def run(self) -> Any:
        """Apply the Laplacian to current input list into current outputs."""
        if not self._initialized:
            raise RuntimeError("init() must be called before run()")
        inputs, outputs, _local_shape, grid = self._validate_current_fields(
            label="run")
        pinned = os.environ.get("PYQCU_PROCESS_GRID", "")
        try:
            pinned_grid = tuple(int(value) for value in pinned.split(","))
        except ValueError:
            pinned_grid = ()
        if pinned_grid != (*grid, 1):
            raise RuntimeError(
                "PYQCU_PROCESS_GRID changed after init(); the operator is "
                "tied to the grid given to give()")
        if self.local_gauge_in_CCDxyz is not self._init_gauge_ref:
            raise RuntimeError(
                "local_gauge_in_CCDxyz changed after init(); call end() and "
                "give() again (the operator is tied to the gauge identity)")
        batch = int(self.matvec_batch)
        count = len(inputs)
        batch_count = count // batch
        started = perf_counter()
        rows: list[dict[str, Any]] = []
        if batch == 1:
            mode = "single_field_fallback"
            for index in range(count):
                if self.backend == "torch":
                    seconds = self._apply_torch_chunk(
                        [inputs[index]], [outputs[index]])
                else:
                    t0 = perf_counter()
                    source = inputs[index]
                    output = outputs[index]
                    if (output.is_contiguous() and source.is_contiguous()
                            and output.dtype == source.dtype
                            and output.device == source.device):
                        self._native_session.matvec_into(source, output)
                    else:
                        result = self._native_session.matvec(source)
                        if tuple(int(v) for v in result.shape) != tuple(
                                int(v) for v in output.shape):
                            raise RuntimeError(
                                f"native laplace matvec returned shape "
                                f"{tuple(result.shape)}, expected "
                                f"{tuple(output.shape)}")
                        output.copy_(result)
                    seconds = perf_counter() - t0
                rows.append({
                    "source_index": int(index),
                    "batch_index": int(index),
                    "seconds": float(seconds),
                })
        else:
            mode = "matvec_batch"
            for batch_index in range(batch_count):
                begin = batch_index * batch
                end = begin + batch
                chunk_in = inputs[begin:end]
                chunk_out = outputs[begin:end]
                if self.backend == "torch":
                    seconds = self._apply_torch_chunk(chunk_in, chunk_out)
                else:
                    seconds = 0.0
                    for source, output in zip(chunk_in, chunk_out):
                        t0 = perf_counter()
                        if (output.is_contiguous() and source.is_contiguous()
                                and output.dtype == source.dtype
                                and output.device == source.device):
                            self._native_session.matvec_into(source, output)
                        else:
                            result = self._native_session.matvec(source)
                            output.copy_(result)
                        seconds += perf_counter() - t0
                for offset, index in enumerate(range(begin, end)):
                    rows.append({
                        "source_index": int(index),
                        "batch_index": int(batch_index),
                        "seconds": float(seconds) if offset == 0 else 0.0,
                        "batch_seconds": float(seconds),
                    })
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        self._last_report = {
            "backend": self.backend,
            "operator": "laplacian_3d",
            "mode": mode,
            "matvec_batch": batch,
            "batch_count": batch_count,
            "source_count": count,
            "seconds": float(elapsed),
            "batched_kernel": bool(self.backend == "torch" and batch > 1),
            "sources": rows,
        }
        if bool(self.matvec_verbose):
            print(
                "PYQCU::LAPLACE_MATVEC::RUN:\n"
                f" mode={mode} matvec_batch={batch} batches={batch_count} "
                f"fields={count} seconds={elapsed:.3f}",
                flush=True)
        return self.local_fermion_out_list_in_Cxyz

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release native session/intermediates; never free given fields/gauge."""
        try:
            if self._native_session is not None:
                session = self._native_session
                self._native_session = None
                try:
                    session.close()
                except Exception:
                    pass
        finally:
            self._torch_gauge_axes = []
            self._local_gauge = None
            self._local_inputs = []
            self._local_outputs = []
            self._native_backend = None
            self._init_gauge_ref = None
            self._validated_signature = None
            self._validated_value = None
            if self._given:
                self._initialized = False
                self._ended = True
        if bool(getattr(self, "matvec_verbose", False)):
            print(
                "PYQCU::LAPLACE_MATVEC::END:\n"
                " native/session resources released",
                flush=True)

    @property
    def initialized(self) -> bool:
        return bool(self._initialized)

    @property
    def last_report(self) -> dict[str, Any] | None:
        return self._last_report

    @property
    def last_run_seconds(self) -> float | None:
        return self._last_run_seconds

    @property
    def init_seconds(self) -> float | None:
        return self._init_seconds

    def __enter__(self) -> "laplace_matvec":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


# CamelCase alias and concise shortcut name.
LaplaceMatvec = laplace_matvec
laplace = laplace_matvec
