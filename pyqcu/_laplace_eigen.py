# [PASS-v20261220]
"""Four-stage multi-batch 3D Laplacian eigenpair facade (``pyqcu.laplace_eigen``).

The interface mirrors :class:`pyqcu.mrhs` / :class:`pyqcu.laplace_matvec`:
``give -> init -> run -> end`` with list-valued inputs/outputs held by
reference and replaceable between ``init()`` and ``end()``.

* ``local_laplace_eigen_out_list_in_ECxyz`` is a list of preallocated output
  tensors.  Each output tensor may be either

  - ``[n_conv, color=3, x, y, z]`` (``ECxyz``: one tensor per batch holding
    ``n_conv`` eigenvector slots), or
  - ``[color=3, x, y, z]`` (one field per eigenvector slot; the list length
    must be a multiple of ``n_conv`` and is grouped ``(batch, eigen)`` with
    eigen fastest).

* ``local_laplace_eigen_in_list_in_Cxyz`` is an optional list of starting
  vectors ``[color=3, x, y, z]``, one per batch (or one per output field when
  the output list uses single-field entries; the first field of each batch is
  used as its start).  When omitted, a deterministic local random start is
  generated for every batch from ``seed`` and the MPI rank.

* ``laplace_eigen_batch`` groups independent eigenproblem batches; it must be
  a positive divisor of the number of batches (``1`` is the ordinary
  single-batch path).  ``n_conv`` independent eigenpairs are solved per batch
  with full re-orthogonalization and explicit deflation, so repeated
  eigenvalues are unlocked sequentially instead of being collapsed.

Backends ``torch`` (alias ``reference``), ``cuda`` (alias ``dcu``) and
``kupl`` are selected by ``backend=``.  ``torch`` uses the gauge-covariant
batched 3D Laplacian implementation with distributed halos; native backends
use the persistent ``applyLaplacianQcu`` session.  All inner products and
norms are global MPI reductions, so a distributed rank-local slab is handled
correctly on every backend.
"""
from __future__ import annotations

import math
import os
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["LaplaceEigen", "laplace_eigen"]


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
    if str(value.dtype) not in ("torch.complex64", "torch.complex128"):
        raise TypeError(
            f"{name} must be complex64 or complex128, got {value.dtype}")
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


def _comm():
    try:
        from mpi4py import MPI
    except Exception:
        return None
    return MPI.COMM_WORLD if MPI.Is_initialized() else None


def _global_dot(comm: Any, left: Any, right: Any) -> complex:
    local = complex((left.conj() * right).sum().item())
    if comm is None or comm.Get_size() <= 1:
        return local
    from mpi4py import MPI
    return complex(comm.allreduce(local, op=MPI.SUM))


def _global_norm(comm: Any, value: Any) -> float:
    local = float((value.conj() * value).real.sum().item())
    if comm is not None and comm.Get_size() > 1:
        from mpi4py import MPI
        local = float(comm.allreduce(local, op=MPI.SUM))
    return math.sqrt(max(0.0, local))


class laplace_eigen:
    """Stateful four-stage multi-batch 3D Laplacian eigenpair facade."""

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._torch_gauge_axes: list[Any] = []
        self._native_session: Any = None
        self._native_backend: str | None = None
        self._init_gauge_ref: Any = None
        self._init_seconds: float | None = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_laplace_eigen_out_list_in_ECxyz: Any = None,
            local_laplace_eigen_in_list_in_Cxyz: Any = None,
            local_gauge_in_CCDxyz: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            laplace_eigen_verbose: Any = False,
            *,
            local_laplace_eigen_out_list_in_Cxyz: Any = None,
            laplace_eigen_batch: int = 1,
            backend: str = "torch",
            n_conv: int = 1,
            ncv: int = 32,
            tol: float = 1.0e-8,
            atol: float | None = 1.0e-8,
            spectrum: str = "lowest",
            max_iter: int = 400,
            deflation_shift: float | None = None,
            seed: int | None = 42,
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            dtype: Any = None,
            device: Any = None,
            v0: Any = None,
            **extra: Any) -> "laplace_eigen":
        """Store production inputs/parameters (no tensor copies)."""
        if self._initialized:
            raise RuntimeError(
                "laplace_eigen is already initialized; call end() before give()")
        if local_laplace_eigen_out_list_in_ECxyz is None:
            local_laplace_eigen_out_list_in_ECxyz = (
                local_laplace_eigen_out_list_in_Cxyz)
        elif local_laplace_eigen_out_list_in_Cxyz is not None:
            raise ValueError(
                "pass only one of local_laplace_eigen_out_list_in_ECxyz and "
                "local_laplace_eigen_out_list_in_Cxyz")
        if local_laplace_eigen_out_list_in_ECxyz is None:
            raise ValueError(
                "give() requires local_laplace_eigen_out_list_in_ECxyz "
                "(list of preallocated [n_conv,3,x,y,z] or [3,x,y,z] tensors)")
        if local_gauge_in_CCDxyz is None:
            raise ValueError(
                "give() requires local_gauge_in_CCDxyz "
                "([3,3,3,x,y,z] rank-local spatial gauge links)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError("give() requires whole_lat_size and grid_size")
        if not isinstance(local_laplace_eigen_out_list_in_ECxyz, (list, tuple)):
            raise TypeError(
                "local_laplace_eigen_out_list_in_ECxyz must be a non-empty "
                "list of torch.Tensors")
        outputs = local_laplace_eigen_out_list_in_ECxyz
        if not outputs:
            raise ValueError(
                "local_laplace_eigen_out_list_in_ECxyz must be non-empty")
        if local_laplace_eigen_in_list_in_Cxyz is not None:
            if not isinstance(local_laplace_eigen_in_list_in_Cxyz, (list, tuple)):
                raise TypeError(
                    "local_laplace_eigen_in_list_in_Cxyz must be a list of "
                    "[3,x,y,z] starting vectors")
            if not local_laplace_eigen_in_list_in_Cxyz:
                raise ValueError(
                    "local_laplace_eigen_in_list_in_Cxyz must be non-empty")
        if isinstance(n_conv, bool) or int(n_conv) < 1:
            raise ValueError("n_conv must be a positive integer")
        n_conv = int(n_conv)
        if isinstance(ncv, bool) or int(ncv) < 4:
            raise ValueError("ncv must be an integer >= 4")
        ncv = int(ncv)
        if not math.isfinite(float(tol)) or float(tol) <= 0.0:
            raise ValueError("tol must be finite and positive")
        if atol is None:
            atol_value = 1.0e-8
        else:
            atol_value = float(atol)
            if not math.isfinite(atol_value) or atol_value <= 0.0:
                raise ValueError("atol must be finite and positive")
        if isinstance(max_iter, bool) or int(max_iter) < 1:
            raise ValueError("max_iter must be a positive integer")
        if deflation_shift is not None:
            if not math.isfinite(float(deflation_shift)):
                raise ValueError("deflation_shift must be finite")
        spectrum_name = str(spectrum).strip().lower()
        if spectrum_name in ("lowest", "smallest", "sm", "sr", "smallest_real"):
            spectrum_name = "lowest"
        elif spectrum_name in ("highest", "largest", "lm", "lr",
                               "largest_real"):
            spectrum_name = "highest"
        else:
            raise ValueError(
                "spectrum must be 'lowest' (aliases SM/SR/smallest) or "
                f"'highest' (aliases LM/LR/largest), got {spectrum!r}")
        if isinstance(laplace_eigen_batch, bool):
            raise TypeError("laplace_eigen_batch must be a positive integer")
        try:
            batch = int(laplace_eigen_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "laplace_eigen_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(
                f"laplace_eigen_batch must be >= 1, got {laplace_eigen_batch}")

        whole = _tuple3(whole_lat_size, "whole_lat_size")
        if isinstance(grid_size, (str, bytes)):
            raise TypeError("grid_size must contain positive integers")
        grid4 = tuple(int(value) for value in grid_size)
        if len(grid4) == 4:
            if grid4[3] != 1:
                raise ValueError(
                    "3D Laplacian eigen solver requires grid_size[3] == 1, "
                    f"got {grid4}")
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

        field_shape = (3, *local_shape)
        batch_tensor_shape = (n_conv, *field_shape)
        out_kinds = []
        for index, tensor in enumerate(outputs):
            _require_tensor(
                tensor, f"local_laplace_eigen_out_list_in_ECxyz[{index}]")
            shape = tuple(int(v) for v in tensor.shape)
            if shape == batch_tensor_shape:
                out_kinds.append("batch")
            elif shape == field_shape:
                out_kinds.append("field")
            else:
                raise ValueError(
                    f"local_laplace_eigen_out_list_in_ECxyz[{index}] must be "
                    f"{batch_tensor_shape} or {field_shape}, got {shape}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_laplace_eigen_out_list_in_ECxyz[{index}] must "
                    "match gauge dtype/device")
        if len(set(out_kinds)) != 1:
            raise ValueError(
                "local_laplace_eigen_out_list_in_ECxyz must not mix per-batch "
                "[n_conv,3,x,y,z] and per-field [3,x,y,z] tensors")
        out_kind = out_kinds[0]
        if out_kind == "batch":
            batches = len(outputs)
            fields = None
        else:
            if len(outputs) % n_conv:
                raise ValueError(
                    f"per-field output list length {len(outputs)} must be a "
                    f"multiple of n_conv={n_conv}")
            batches = len(outputs) // n_conv
            fields = len(outputs)
        if batch > batches or batches % batch:
            raise ValueError(
                f"laplace_eigen_batch={batch} must be a divisor of the number "
                f"of batches ({batches})")

        inputs = local_laplace_eigen_in_list_in_Cxyz
        if inputs is not None:
            if out_kind == "batch":
                if len(inputs) != batches:
                    raise ValueError(
                        f"input starting-vector list length {len(inputs)} "
                        f"must equal batch count {batches}")
            elif len(inputs) not in (batches, fields):
                raise ValueError(
                    f"input starting-vector list length {len(inputs)} must be "
                    f"{batches} (one per batch) or {fields} (one per output "
                    "field)")
            for index, tensor in enumerate(inputs):
                _require_tensor(
                    tensor, f"local_laplace_eigen_in_list_in_Cxyz[{index}]")
                if tuple(int(v) for v in tensor.shape) != field_shape:
                    raise ValueError(
                        f"local_laplace_eigen_in_list_in_Cxyz[{index}] must "
                        f"have shape {field_shape}, got {tuple(tensor.shape)}")
                if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                    raise TypeError(
                        f"local_laplace_eigen_in_list_in_Cxyz[{index}] must "
                        "match gauge dtype/device")
        if v0 is not None:
            if inputs is not None:
                raise ValueError("pass either input start list or v0, not both")
            if _is_tensor(v0):
                v0_list = [v0]
            elif isinstance(v0, (list, tuple)):
                v0_list = list(v0)
            else:
                raise TypeError("v0 must be a tensor or list of tensors")
            for index, tensor in enumerate(v0_list):
                _require_tensor(tensor, f"v0[{index}]")
                if tuple(int(v) for v in tensor.shape) != field_shape:
                    raise ValueError(
                        f"v0[{index}] must have shape {field_shape}, got "
                        f"{tuple(tensor.shape)}")
                if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                    raise TypeError(f"v0[{index}] must match gauge dtype/device")
            if len(v0_list) not in (1, batches):
                raise ValueError(
                    f"v0 list length {len(v0_list)} must be 1 or {batches}")
            inputs = v0_list

        backend_name = str(backend).strip().lower()
        if backend_name in ("auto", "reference", "torch"):
            backend_name = "torch"
        elif backend_name == "dcu":
            backend_name = "cuda"
        if backend_name not in ("torch", "cuda", "kupl"):
            raise ValueError(
                "laplace_eigen backend must be 'torch'/'reference', 'cuda', "
                f"'kupl' or 'auto', got {backend!r}")
        if backend_name == "cuda" and gauge.device.type != "cuda":
            raise ValueError(
                "laplace_eigen backend='cuda' requires CUDA tensors, got "
                f"{gauge.device}")
        if backend_name == "kupl" and gauge.device.type != "cpu":
            raise ValueError(
                "laplace_eigen backend='kupl' requires CPU tensors, got "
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
                    "native 3D Laplacian eigen solver has no spatial boundary "
                    "phase table; use backend='torch' for anti-periodic space")

        self.local_laplace_eigen_out_list_in_ECxyz = outputs
        self.local_laplace_eigen_in_list_in_Cxyz = inputs
        self.local_gauge_in_CCDxyz = local_gauge_in_CCDxyz
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.laplace_eigen_verbose = laplace_eigen_verbose
        self.laplace_eigen_batch = batch
        self.backend = backend_name
        self.n_conv = n_conv
        self.ncv = ncv
        self.tol = float(tol)
        self.atol = float(atol_value)
        self.spectrum = spectrum_name
        self.max_iter = int(max_iter)
        self.deflation_shift = (
            None if deflation_shift is None else float(deflation_shift))
        self.seed = 42 if seed is None else int(seed)
        self.boundary_phase = phase
        self.t_boundary = (None if t_boundary is None else int(t_boundary))
        self.dtype = gauge.dtype
        self.device = gauge.device
        self._out_kind = out_kind
        self._batches = batches
        self._fields = fields
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._torch_gauge_axes = []
        self._native_session = None
        self._native_backend = None
        self._init_gauge_ref = None
        self._init_seconds = None
        self._last_report = None
        self._last_run_seconds = None
        if bool(laplace_eigen_verbose):
            print(
                "PYQCU::LAPLACE_EIGEN::GIVE:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} n_conv={n_conv} batches={batches} "
                f"laplace_eigen_batch={batch} spectrum={spectrum_name} "
                f"dtype={self.dtype} device={self.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-input validation
    # ------------------------------------------------------------------
    def _validate_current_fields(self, *, label: str) -> tuple[
            list[Any], list[Any] | None, tuple[int, int, int, int, int], tuple[int, int, int]]:
        if not self._given:
            raise RuntimeError(f"{label}: give() must be called first")
        gauge = self.local_gauge_in_CCDxyz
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
            raise TypeError("local_gauge_in_CCDxyz dtype/device changed since give()")
        outputs = self.local_laplace_eigen_out_list_in_ECxyz
        if not isinstance(outputs, (list, tuple)) or not outputs:
            raise TypeError(
                "local_laplace_eigen_out_list_in_ECxyz must be a non-empty "
                "list of torch.Tensors")
        field_shape = (3, *local_shape)
        batch_shape = (int(self.n_conv), *field_shape)
        for index, tensor in enumerate(outputs):
            _require_tensor(
                tensor, f"local_laplace_eigen_out_list_in_ECxyz[{index}]")
            expected = batch_shape if self._out_kind == "batch" else field_shape
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_laplace_eigen_out_list_in_ECxyz[{index}] must have "
                    f"shape {expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_laplace_eigen_out_list_in_ECxyz[{index}] must "
                    "match gauge dtype/device")
        if self._out_kind == "batch":
            batches = len(outputs)
            fields = None
        else:
            if len(outputs) % int(self.n_conv):
                raise ValueError(
                    f"per-field output list length {len(outputs)} is not a "
                    f"multiple of n_conv={self.n_conv}")
            batches = len(outputs) // int(self.n_conv)
            fields = len(outputs)
        batch = self.laplace_eigen_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("laplace_eigen_batch must be a positive integer")
        batch = int(batch)
        if batch < 1 or batch > batches or batches % batch:
            raise ValueError(
                f"laplace_eigen_batch={batch} must be a positive divisor of "
                f"the batch count {batches}")
        if batches != self._batches:
            raise ValueError(
                f"batch count changed from {self._batches} to {batches} after "
                "give()")
        inputs = self.local_laplace_eigen_in_list_in_Cxyz
        if inputs is not None:
            if not isinstance(inputs, (list, tuple)) or not inputs:
                raise TypeError(
                    "local_laplace_eigen_in_list_in_Cxyz must be a non-empty "
                    "list of torch.Tensors")
            expected_len = batches if self._out_kind == "batch" else fields
            if len(inputs) not in {batches, expected_len, 1}:
                raise ValueError(
                    f"input starting-vector list length {len(inputs)} does not "
                    f"match batch count {batches} or field count {expected_len}")
            for index, tensor in enumerate(inputs):
                _require_tensor(
                    tensor, f"local_laplace_eigen_in_list_in_Cxyz[{index}]")
                if tuple(int(v) for v in tensor.shape) != field_shape:
                    raise ValueError(
                        f"local_laplace_eigen_in_list_in_Cxyz[{index}] must "
                        f"have shape {field_shape}, got {tuple(tensor.shape)}")
                if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                    raise TypeError(
                        f"local_laplace_eigen_in_list_in_Cxyz[{index}] must "
                        "match gauge dtype/device")
        return list(outputs), (None if inputs is None else list(inputs)), (
            *local_shape, int(self.n_conv), batches), grid  # type: ignore[return-value]

    def _pinned_phase(self) -> tuple[int, int, int, int]:
        if self.boundary_phase is not None:
            return tuple(int(v) for v in self.boundary_phase)  # type: ignore[return-value]
        if self.t_boundary is not None:
            return (1, 1, 1, int(self.t_boundary))
        return (1, 1, 1, 1)

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "laplace_eigen":
        """Initialize the selected backend operator/session (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError(
                "this laplace_eigen instance has ended; give() again")
        if self._initialized:
            return self
        _outputs, _inputs, geometry, grid = self._validate_current_fields(
            label="init")
        gauge = self.local_gauge_in_CCDxyz
        local_shape = geometry[:3]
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
        else:
            if self.backend == "cuda":
                torch = _torch_module()
                if gauge.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.set_device(gauge.device)
            from pyqcu.torch.tools._laplacian import NativeLaplacianSession
            scratch = _torch_module().zeros(
                (3, *local_shape), dtype=gauge.dtype, device=gauge.device)
            self._native_session = NativeLaplacianSession(
                scratch, backend=self.backend, gauge=gauge,
                grid=(*grid, 1), device=gauge.device, dtype=None)
            self._native_backend = self.backend
        self._init_gauge_ref = gauge
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.laplace_eigen_verbose):
            print(
                "PYQCU::LAPLACE_EIGEN::INIT:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Backend matvec used inside Lanczos
    # ------------------------------------------------------------------
    def _matvec_raw(self, vector: Any) -> Any:
        if self.backend == "torch":
            from ._laplace_matvec import _torch_laplacian_apply
            return _torch_laplacian_apply(
                vector.unsqueeze(0), self._torch_gauge_axes,
                grid=self.grid_size, rank=_mpi_state()[0],
                phase=self._pinned_phase())[0]
        return self._native_session.matvec(vector)

    def _random_local_vector(self, shape: tuple[int, int, int, int],
                             batch_index: int, eigen_index: int) -> Any:
        torch = _torch_module()
        rank = _mpi_state()[0]
        seed = (int(self.seed) + int(batch_index) * 1009
                + int(eigen_index) * 9176 + int(rank) * 7919) % (2 ** 32)
        rng = np.random.default_rng(seed)
        real = rng.standard_normal(shape)
        imag = rng.standard_normal(shape)
        values = np.ascontiguousarray(real + 1j * imag, dtype=np.complex128)
        return torch.from_numpy(values).to(
            device=self.device, dtype=self.dtype)

    def _orthonormalize(self, comm: Any, value: Any, kept: list[Any],
                        shape: tuple[int, int, int, int],
                        batch_index: int, eigen_index: int) -> Any:
        for _ in range(2):
            for basis in kept:
                coefficient = _global_dot(comm, basis, value)
                value = value - coefficient * basis
        norm = _global_norm(comm, value)
        if norm <= 1e-14:
            # Re-seed if the supplied/derived direction lies in the kept span.
            value = self._random_local_vector(shape, batch_index, eigen_index)
            for _ in range(2):
                for basis in kept:
                    coefficient = _global_dot(comm, basis, value)
                    value = value - coefficient * basis
            norm = _global_norm(comm, value)
            if norm <= 1e-14:
                raise RuntimeError(
                    "failed to construct a nonzero Lanczos starting vector")
        return value / norm

    def _solve_batch(self, comm: Any, local_shape: tuple[int, int, int],
                     start: Any, *, batch_index: int) -> tuple[
                         list[float], list[Any], dict[str, Any]]:
        torch = _torch_module()
        field_shape = (3, *local_shape)
        use_mpi = comm is not None and int(comm.Get_size()) > 1
        mpi_module = None
        if use_mpi:
            from mpi4py import MPI
            mpi_module = MPI
        sign = 1.0 if self.spectrum == "lowest" else -1.0
        matvec_count = 0

        def _flatten(value: Any) -> Any:
            return value.reshape(-1).contiguous()

        def _apply_A(value: Any) -> Any:
            nonlocal matvec_count
            matvec_count += 1
            result = self._matvec_raw(value.reshape(field_shape))
            if tuple(int(v) for v in result.shape) != field_shape:
                raise RuntimeError(
                    f"Laplacian matvec returned shape {tuple(result.shape)}, "
                    f"expected {field_shape}")
            return _flatten(result)

        def _apply_B(value: Any) -> Any:
            result = _apply_A(value)
            return result if sign > 0.0 else -result

        def _dot(left: Any, right: Any) -> complex:
            local = complex(torch.sum(left.conj() * right).detach().cpu().item())
            if use_mpi:
                local = complex(comm.allreduce(local, op=mpi_module.SUM))
            return local

        def _norm(value: Any) -> float:
            local = float((value.conj() * value).real.sum().detach().cpu().item())
            local = max(0.0, local)
            if use_mpi:
                local = float(comm.allreduce(local, op=mpi_module.SUM))
            return math.sqrt(max(0.0, local))

        def _dots_matrix(basis: Any, value: Any) -> Any:
            local = torch.matmul(basis.conj(), value)
            if not use_mpi:
                return local
            host = local.detach().cpu().numpy()
            host = np.asarray(
                comm.allreduce(host, op=mpi_module.SUM),
                dtype=np.complex128)
            return torch.as_tensor(
                host, dtype=value.dtype, device=value.device)

        def _orth_basis(value: Any, basis: Any) -> Any:
            if basis is None:
                return value
            coeff = _dots_matrix(basis, value)
            if int(coeff.numel()):
                value = value - torch.matmul(coeff, basis)
            return value

        sigma = 0.0 if self.deflation_shift is None else float(
            self.deflation_shift)
        if int(self.n_conv) > 1 and self.deflation_shift is None:
            probe = _flatten(start.clone())
            norm = _norm(probe)
            if norm <= 0.0:
                probe = _flatten(self._random_local_vector(
                    field_shape, batch_index, 999))
                norm = _norm(probe)
            probe = probe / max(norm, 1e-300)
            estimate = 0.0
            for _ in range(8):
                image = _apply_B(probe)
                image_norm = _norm(image)
                if image_norm <= 1e-30:
                    break
                probe = image / image_norm
                rayleigh = abs(_dot(probe, _apply_B(probe)))
                estimate = max(estimate, rayleigh)
            sigma = 4.0 * estimate + 1.0

        kept: list[Any] = []
        kept_matrix: Any = None

        def _deflated_B(value: Any) -> Any:
            result = _apply_B(value)
            if kept_matrix is not None:
                coeff = _dots_matrix(kept_matrix, value)
                if int(coeff.numel()):
                    result = result + sigma * torch.matmul(coeff, kept_matrix)
            return result

        def _start_vector(eigen_index: int) -> Any:
            if eigen_index == 0:
                vec = _flatten(start.clone())
                norm = _norm(vec)
                if norm <= 0.0:
                    vec = _flatten(self._random_local_vector(
                        field_shape, batch_index, 0))
                    norm = _norm(vec)
                if norm <= 0.0:
                    raise RuntimeError("zero Laplacian eigen starting vector")
                vec = vec / norm
            else:
                vec = _flatten(self._random_local_vector(
                    field_shape, batch_index, eigen_index))
            for _ in range(2):
                vec = _orth_basis(vec, kept_matrix)
            norm = _norm(vec)
            if norm <= 1e-14:
                vec = _flatten(self._random_local_vector(
                    field_shape, batch_index, eigen_index + 100))
                for _ in range(2):
                    vec = _orth_basis(vec, kept_matrix)
                norm = _norm(vec)
                if norm <= 1e-14:
                    raise RuntimeError(
                        "failed to construct a nonzero Lanczos starting vector")
            return vec / norm

        def _tridiagonal(alphas: list[float], betas: list[float]) -> np.ndarray:
            length = len(alphas)
            matrix = np.diag(np.asarray(alphas, dtype=np.float64))
            for index in range(length - 1):
                matrix[index, index + 1] = betas[index]
                matrix[index + 1, index] = betas[index]
            return matrix

        evals: list[float] = []
        evecs: list[Any] = []
        residuals: list[float] = []
        steps_total = 0
        for eigen_index in range(int(self.n_conv)):
            start_i = _start_vector(eigen_index)
            vectors: list[Any] = [start_i]
            vm = start_i.unsqueeze(0)
            alphas: list[float] = []
            betas: list[float] = []
            w = _deflated_B(vectors[0])
            steps_limit = max(1, min(int(self.ncv), int(self.max_iter)))
            final_ritz = None
            final_lam = None
            final_residual = None
            for step in range(steps_limit):
                if step > 0:
                    w = w - float(betas[step - 1]) * vectors[step - 1]
                alpha = _dot(vectors[step], w).real
                w = w - float(alpha) * vectors[step]
                for _ in range(2):
                    w = _orth_basis(w, vm)
                beta = _norm(w)
                alphas.append(float(alpha))
                betas.append(float(beta))
                steps_total += 1
                length = len(alphas)
                check_now = (length >= 2 and (
                    length == steps_limit or length % 4 == 0
                    or beta <= 1e-10))
                if check_now:
                    theta, rotation = np.linalg.eigh(
                        _tridiagonal(alphas, betas))
                    lam_est = float(sign * float(theta[0]))
                    estimated = abs(float(beta) * float(rotation[-1, 0]))
                    gate = max(float(self.tol) * abs(lam_est),
                               float(self.atol))
                    if estimated <= gate:
                        coeff = torch.as_tensor(
                            rotation[:, 0], dtype=self.dtype,
                            device=self.device)
                        ritz = torch.matmul(coeff, vm).reshape(field_shape)
                        ritz = self._orthonormalize(
                            comm, ritz, kept, field_shape,
                            batch_index, eigen_index)
                        image = _apply_A(_flatten(ritz))
                        residual = _norm(image - lam_est * _flatten(ritz))
                        if residual <= gate:
                            final_ritz = ritz
                            final_lam = lam_est
                            final_residual = float(residual)
                            break
                if beta <= 1e-14 or step == steps_limit - 1:
                    break
                next_vector = w / beta
                vectors.append(next_vector)
                vm = torch.cat((vm, next_vector.unsqueeze(0)), dim=0)
                w = _deflated_B(next_vector)
            if final_ritz is None:
                theta, rotation = np.linalg.eigh(
                    _tridiagonal(alphas, betas))
                coeff = torch.as_tensor(
                    rotation[:, 0], dtype=self.dtype, device=self.device)
                ritz = torch.matmul(coeff, vm).reshape(field_shape)
                ritz = self._orthonormalize(
                    comm, ritz, kept, field_shape, batch_index, eigen_index)
                lam = float(sign * float(theta[0]))
                image = _apply_A(_flatten(ritz))
                residual = _norm(image - lam * _flatten(ritz))
                final_ritz = ritz
                final_lam = lam
                final_residual = float(residual)
            kept.append(final_ritz)
            kept_matrix = torch.stack(
                [_flatten(value) for value in kept], dim=0).contiguous()
            evals.append(float(final_lam))
            evecs.append(final_ritz)
            residuals.append(float(final_residual))
            if bool(self.laplace_eigen_verbose):
                print(
                    "PYQCU::LAPLACE_EIGEN::PAIR:\n"
                    f" batch={batch_index} pair={eigen_index + 1}/"
                    f"{self.n_conv} lambda={final_lam:.12e} "
                    f"residual={final_residual:.3e} steps={steps_total}",
                    flush=True)

        order = sorted(range(len(evals)),
                       key=lambda index: evals[index],
                       reverse=(self.spectrum == "highest"))
        evals = [evals[index] for index in order]
        evecs = [evecs[index] for index in order]
        residuals = [residuals[index] for index in order]

        ortho_error = 0.0
        for i in range(len(evecs)):
            for j in range(len(evecs)):
                overlap = abs(_dot(
                    _flatten(evecs[i]), _flatten(evecs[j])))
                target = 1.0 if i == j else 0.0
                ortho_error = max(ortho_error, abs(overlap - target))
        accepted = [
            residual <= max(float(self.tol) * abs(value), float(self.atol))
            for value, residual in zip(evals, residuals)
        ]
        info = {
            "batch_index": int(batch_index),
            "backend": self.backend,
            "spectrum": self.spectrum,
            "n_conv": int(self.n_conv),
            "ncv": int(self.ncv),
            "evals": list(evals),
            "true_residuals": list(residuals),
            "accepted": accepted,
            "converged": bool(all(accepted)),
            "status": "converged" if all(accepted) else "not_converged",
            "iterations": int(matvec_count),
            "matvecs": int(matvec_count),
            "lanczos_steps": int(steps_total),
            "orthonormality_error": float(ortho_error),
            "deflation_shift": float(sigma),
            "tol": float(self.tol),
            "atol": float(self.atol),
            "max_iter": int(self.max_iter),
        }
        return evals, evecs, info

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def _select_start(self, inputs: list[Any] | None, batch_index: int,
                      fields: int | None) -> Any:
        if inputs is None:
            shape = (3, *tuple(self.whole_lat_size[axis] // self.grid_size[axis]
                               for axis in range(3)))
            return self._random_local_vector(shape, batch_index, 0)
        if len(inputs) == 1:
            return inputs[0].clone()
        if self._out_kind == "batch" or len(inputs) == self._batches:
            return inputs[batch_index].clone()
        return inputs[batch_index * int(self.n_conv)].clone()

    def run(self) -> Any:
        """Solve the current output batches in place and return the list."""
        if not self._initialized:
            raise RuntimeError("init() must be called before run()")
        outputs, inputs, geometry, grid = self._validate_current_fields(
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
                "give() again")
        local_shape = geometry[:3]
        n_conv = int(self.n_conv)
        batches = int(self._batches)
        batch_size = int(self.laplace_eigen_batch)
        fields = self._fields
        comm = _comm()
        started = perf_counter()
        results: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        mode = ("eigen_batch" if batch_size > 1
                else "single_batch_fallback")
        group_count = batches // batch_size
        for group in range(group_count):
            begin = group * batch_size
            end = begin + batch_size
            group_started = perf_counter()
            for batch_index in range(begin, end):
                t0 = perf_counter()
                start = self._select_start(inputs, batch_index, fields)
                evals, evecs, info = self._solve_batch(
                    comm, local_shape, start, batch_index=batch_index)
                for eigen_index, eigenvector in enumerate(evecs):
                    if self._out_kind == "batch":
                        target = outputs[batch_index]
                        target[eigen_index].copy_(eigenvector)
                    else:
                        outputs[batch_index * n_conv + eigen_index].copy_(
                            eigenvector)
                row = {
                    "batch_index": int(batch_index),
                    "group_index": int(group),
                    "seconds": float(perf_counter() - t0),
                    "evals": info["evals"],
                    "true_residuals": info["true_residuals"],
                    "accepted": info["accepted"],
                    "converged": info["converged"],
                    "status": info["status"],
                    "iterations": info["iterations"],
                    "matvecs": info["matvecs"],
                    "lanczos_steps": info["lanczos_steps"],
                    "orthonormality_error": info["orthonormality_error"],
                    "deflation_shift": info["deflation_shift"],
                }
                rows.append(row)
                results.append(info)
            if bool(self.laplace_eigen_verbose):
                print(
                    "PYQCU::LAPLACE_EIGEN::RUN:\n"
                    f" group={group + 1}/{group_count} "
                    f"seconds={perf_counter() - group_started:.3f}",
                    flush=True)
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        self._last_report = {
            "backend": self.backend,
            "operator": "laplacian_3d",
            "mode": mode,
            "laplace_eigen_batch": batch_size,
            "batch_count": batches,
            "batch_group_count": group_count,
            "n_conv": n_conv,
            "eigen_count": batches * n_conv,
            "spectrum": self.spectrum,
            "seconds": float(elapsed),
            "converged": bool(all(item["converged"] for item in results)),
            "batches": rows,
            "results": results,
        }
        if bool(self.laplace_eigen_verbose):
            print(
                "PYQCU::LAPLACE_EIGEN::RUN:\n"
                f" mode={mode} batches={batches} n_conv={n_conv} "
                f"seconds={elapsed:.3f}",
                flush=True)
        return self.local_laplace_eigen_out_list_in_ECxyz

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release operator/session/intermediates; never free output tensors."""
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
            self._native_backend = None
            self._init_gauge_ref = None
            if self._given:
                self._initialized = False
                self._ended = True
        if bool(getattr(self, "laplace_eigen_verbose", False)):
            print(
                "PYQCU::LAPLACE_EIGEN::END:\n"
                " operator/session resources released", flush=True)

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

    def __enter__(self) -> "laplace_eigen":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


# CamelCase and descriptive aliases.
LaplaceEigen = laplace_eigen
laplace_eigenpairs = laplace_eigen
