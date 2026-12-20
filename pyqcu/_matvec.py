# [PASS-v20261220]
"""Four-stage multi-field Dslash matvec facade (``pyqcu.matvec``).

The class mirrors :class:`pyqcu.mrhs` (``give -> init -> run -> end``)
but applies the full Wilson-Clover Dirac operator ``D = I + T - (kappa/u_0)
* hopping`` to one or more rank-local fermion fields:

1. :meth:`matvec.give` stores the production inputs and parameters.  The
   hard-checked input form is

   * ``local_fermion_out_list_in_SCxyzt`` -- list/tuple of preallocated
     rank-local output tensors, each ``[spin=4, color=3, x, y, z, t]``;
   * ``local_fermion_in_list_in_SCxyzt`` -- list/tuple of rank-local input
     tensors with the same shapes/dtype/device;
   * ``local_gauge_in_CCDxyzt`` -- rank-local canonical gauge
     ``[color=3, color=3, dir=4, x, y, z, t]``;
   * ``whole_lat_size`` and ``grid_size`` -- global ``[X,Y,Z,T]`` and 4D
     process grid; every local tensor must match ``whole // grid``;
   * ``qcu_verbose``, ``matvec_verbose`` and ``matvec_batch`` -- verbosity
     and the number of fields per matvec batch.  ``matvec_batch`` must be a
     positive divisor of the input list length; ``1`` selects the ordinary
     single-field path.  Larger batches use the Torch fused ``matvec_batch``
     kernel where available (native CUDA/KUPL process a chunk field-by-field
     because their public ABI exposes only the single-field full Dirac entry).

2. :meth:`matvec.init` (no arguments) initializes the selected backend's
   operator: Clover terms/inverses and native sessions on ``cuda``/``kupl``,
   or the Torch full operator on ``torch``.
3. :meth:`matvec.run` (no arguments) applies the operator to the **current**
   contents of ``local_fermion_in_list_in_SCxyzt`` and writes results in
   place into the **current** ``local_fermion_out_list_in_SCxyzt``.  Both
   list attributes may be replaced after ``init()`` and before ``end()``;
   ``run()`` reads them afresh.  Input/output tensors are stored by
   reference and never copied into private storage.
4. :meth:`matvec.end` (no arguments) releases operator/session/intermediate
   resources and never clears or frees the data passed to :meth:`give`.

Backends
--------

``torch``
    Public Torch/CANN full Wilson-Clover operator (CPU/CUDA/NPU).  Dense
    ``matvec_batch`` uses the operator's fused batch hopping/sitting path.
``cuda``
    Native CUDA/DCU full Clover-Dirac matvec via ``applyCloverDiracQcu``.
    All tensors must be contiguous CUDA tensors; local extents must be even
    (the native parity-compact layout compresses ``T/2``).  The native ABI
    has no batch entry, so a batch chunk is issued as sequential single-field
    calls on the same persistent session.
``kupl``
    Native KUPL CPU full Clover-Dirac matvec via ``applyCloverDiracQcu``
    (calling ``LatticeSet::clover_full_apply``).  All tensors must be
    contiguous CPU tensors; local extents must be even.  Batches are issued
    field-by-field on one persistent session.

``backend="auto"`` resolves to ``"torch"`` for deterministic cross-machine
behavior.  Native backend setup validates the same ``mass/kappa`` and
``boundary_phase/t_boundary`` conventions as ``mrhs``; the native ABI assumes
``u_0 == 1``, so a non-unit ``u_0`` is rejected fail-closed on native
backends.
"""
from __future__ import annotations

import math
import os
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["DiracMatvec", "Matvec", "dirac_matvec", "matvec"]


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


def _tuple4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    try:
        result = tuple(int(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be four positive integers") from exc
    if len(result) != 4:
        raise ValueError(f"{name} must contain four extents, got {result}")
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} extents must be positive, got {result}")
    return result  # type: ignore[return-value]


def _mpi_state() -> tuple[int, int]:
    try:
        from mpi4py import MPI
    except Exception:
        return 0, 1
    if MPI.Is_initialized():
        comm = MPI.COMM_WORLD
        return int(comm.Get_rank()), int(comm.Get_size())
    return 0, 1


class matvec:
    """Stateful four-stage multi-field Wilson-Clover dslash facade."""

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._operator: Any = None
        # torch backend references
        self._clover_term: Any = None
        self._torch_op: Any = None
        # native backend references
        self._runtime: Any = None
        self._session: Any = None
        self._native_define: Any = None
        self._native_qcu: Any = None
        self._gauge_compact: Any = None
        self._clover_even: Any = None
        self._clover_odd: Any = None
        self._clover_even_inv: Any = None
        self._clover_odd_inv: Any = None
        self._compact_scratch: Any = None
        self._init_gauge_ref: Any = None
        self._init_seconds: float | None = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_fermion_out_list_in_SCxyzt: Any = None,
            local_fermion_in_list_in_SCxyzt: Any = None,
            local_gauge_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            matvec_verbose: Any = False,
            *,
            matvec_batch: int = 1,
            backend: str = "torch",
            mass: float | None = 0.05,
            csw: float = 1.0,
            kappa: float | None = None,
            u_0: Any = 1.0,
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "matvec":
        """Store production inputs and parameters (no tensor copies).

        The input/output list attributes are stored by reference; replacing
        them between ``init()`` and ``end()`` is the supported production
        pattern.  Exact list form, tensor shapes, dtype/device and
        ``matvec_batch`` divisor constraints are enforced here.
        """
        if self._initialized:
            raise RuntimeError("matvec is already initialized; call end() before give()")
        if local_fermion_in_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_in_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] input tensors)")
        if local_fermion_out_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_out_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] output tensors)")
        if local_gauge_in_CCDxyzt is None:
            raise ValueError(
                "give() requires local_gauge_in_CCDxyzt "
                "([C,C,D,x,y,z,t] rank-local gauge tensor)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError(
                "give() requires whole_lat_size and grid_size ([X,Y,Z,T] and "
                "[Gx,Gy,Gz,Gt])")
        if not isinstance(local_fermion_in_list_in_SCxyzt, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_SCxyzt must be a non-empty list of "
                "torch.Tensors")
        if not isinstance(local_fermion_out_list_in_SCxyzt, (list, tuple)):
            raise TypeError(
                "local_fermion_out_list_in_SCxyzt must be a non-empty list of "
                "torch.Tensors")
        inputs = local_fermion_in_list_in_SCxyzt
        outputs = local_fermion_out_list_in_SCxyzt
        if not inputs or not outputs:
            raise ValueError(
                "local_fermion_in_list_in_SCxyzt and "
                "local_fermion_out_list_in_SCxyzt must be non-empty")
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

        whole = _tuple4(whole_lat_size, "whole_lat_size")
        grid = _tuple4(grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))

        gauge = _require_tensor(local_gauge_in_CCDxyzt, "local_gauge_in_CCDxyzt")
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                "local_gauge_in_CCDxyzt must have shape "
                f"[3,3,4,{local_shape[0]},{local_shape[1]},{local_shape[2]},"
                f"{local_shape[3]}], got {tuple(gauge.shape)}")
        expected_field = (4, 3, *local_shape)
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_field:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have shape "
                    f"{expected_field}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_field:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have shape "
                    f"{expected_field}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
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
        if device is not None:
            if str(device) != str(gauge.device):
                raise ValueError(
                    f"device {device!r} does not match gauge device {gauge.device}")

        backend_name = str(backend).strip().lower()
        if backend_name == "auto":
            backend_name = "torch"
        if backend_name == "dcu":
            backend_name = "cuda"
        if backend_name not in ("torch", "cuda", "kupl"):
            raise ValueError(
                "matvec backend must be 'torch', 'cuda' (alias 'dcu'), "
                f"'kupl' or 'auto', got {backend!r}")
        if backend_name == "cuda" and gauge.device.type != "cuda":
            raise ValueError(
                "matvec backend='cuda' requires gauge/input/output tensors "
                f"on a CUDA device, got {gauge.device}")
        if backend_name == "kupl" and gauge.device.type != "cpu":
            raise ValueError(
                "matvec backend='kupl' requires contiguous CPU tensors, got "
                f"{gauge.device}")
        if backend_name in ("cuda", "kupl"):
            if any(int(extent) % 2 for extent in local_shape):
                raise ValueError(
                    "native matvec requires even local lattice extents for "
                    f"the parity-compact layout, got {local_shape}")
        if not math.isfinite(float(csw)):
            raise ValueError("csw must be finite")
        mass_value = 0.05 if mass is None else float(mass)
        if not math.isfinite(mass_value):
            raise ValueError("mass must be finite")
        if kappa is None:
            if 2.0 * mass_value + 8.0 == 0.0:
                raise ValueError("mass must not make kappa infinite")
            kappa_value = 1.0 / (2.0 * mass_value + 8.0)
        else:
            kappa_value = float(kappa)
            if not math.isfinite(kappa_value) or kappa_value <= 0.0:
                raise ValueError("kappa must be finite and positive")
            if 1.0 / kappa_value - 8.0 == 0.0:
                mass_value = 0.0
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
            u_value = 1.0 if u_0 is None else float(u_0)
            if not math.isfinite(u_value) or u_value != 1.0:
                raise NotImplementedError(
                    "native matvec ABI has no u_0 slot; use u_0=1.0 or the "
                    "torch backend")

        # Store references exactly: no copies of the caller's tensors.
        self.local_fermion_in_list_in_SCxyzt = local_fermion_in_list_in_SCxyzt
        self.local_fermion_out_list_in_SCxyzt = local_fermion_out_list_in_SCxyzt
        self.local_gauge_in_CCDxyzt = local_gauge_in_CCDxyzt
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.matvec_verbose = matvec_verbose
        self.matvec_batch = batch
        self.backend = backend_name
        self.mass = mass_value
        self.csw = float(csw)
        self.kappa = kappa_value
        self.u_0 = u_0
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
        self._operator = None
        self._clover_term = None
        self._torch_op = None
        self._runtime = None
        self._session = None
        self._gauge_compact = None
        self._clover_even = None
        self._clover_odd = None
        self._clover_even_inv = None
        self._clover_odd_inv = None
        self._compact_scratch = None
        self._source_compact_scratch = None
        self._init_gauge_ref = None
        self._init_seconds = None
        self._last_report = None
        self._last_run_seconds = None
        if bool(matvec_verbose):
            print(
                "PYQCU::MATVEC::GIVE:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} nfields={len(inputs)} "
                f"matvec_batch={batch} dtype={self.dtype} device={self.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-input validation (called by init/run from current attributes)
    # ------------------------------------------------------------------
    def _validate_current_fields(self, *, label: str) -> tuple[
            list[Any], list[Any], tuple[int, int, int, int], tuple[int, int, int, int]]:
        if not self._given:
            raise RuntimeError(f"{label}: give() must be called first")
        gauge = self.local_gauge_in_CCDxyzt
        _require_tensor(gauge, "local_gauge_in_CCDxyzt")
        whole = _tuple4(self.whole_lat_size, "whole_lat_size")
        grid = _tuple4(self.grid_size, "grid_size")
        _rank, size = _mpi_state()
        if math.prod(grid) != size:
            raise ValueError(
                f"grid_size {grid} contains {math.prod(grid)} ranks but the "
                f"MPI communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                f"local_gauge_in_CCDxyzt shape {tuple(gauge.shape)} does not "
                f"match local lattice {local_shape}")
        if gauge.dtype != self.dtype or gauge.device != self.device:
            raise TypeError(
                "local_gauge_in_CCDxyzt dtype/device changed since give()")
        inputs = self.local_fermion_in_list_in_SCxyzt
        outputs = self.local_fermion_out_list_in_SCxyzt
        if not isinstance(inputs, (list, tuple)) or not isinstance(outputs, (list, tuple)):
            raise TypeError(
                "local_fermion_in_list_in_SCxyzt and "
                "local_fermion_out_list_in_SCxyzt must be lists of torch.Tensors")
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
        expected = (4, 3, *local_shape)
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match gauge "
                    "dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must match gauge "
                    "dtype/device")
        return list(inputs), list(outputs), local_shape, grid  # type: ignore[return-value]

    def _pinned_phase(self) -> tuple[int, int, int, int]:
        if self.boundary_phase is not None:
            return tuple(int(v) for v in self.boundary_phase)  # type: ignore[return-value]
        if self.t_boundary is not None:
            return (1, 1, 1, int(self.t_boundary))
        return (1, 1, 1, 1)

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "matvec":
        """Initialize the selected backend operator (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError("this matvec instance has ended; call give() again")
        if self._initialized:
            return self
        _inputs, _outputs, _local_shape, grid = self._validate_current_fields(
            label="init")
        gauge = self.local_gauge_in_CCDxyzt
        torch = _torch_module()
        started = perf_counter()

        # Torch dslash/hopping and make_clover resolve the MPI geometry from
        # PYQCU_PROCESS_GRID; pin it to grid_size before constructing either
        # the Torch operator or a native runtime.
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
        from pyqcu import tools as _tools
        observed_grid = tuple(int(value) for value in _tools.give_grid_size())
        if observed_grid != tuple(grid):
            raise RuntimeError(
                f"process grid {observed_grid} does not match grid_size {grid}")

        if self.backend == "torch":
            from pyqcu.torch import dslash as _dslash
            clover = _dslash.make_clover(
                gauge, kappa=float(self.kappa), u_0=self.u_0, csw=self.csw,
                support_parallel=(math.prod(grid) > 1))
            real_dtype = (torch.float64 if gauge.dtype == torch.complex128
                          else torch.float32)
            u0 = self.u_0
            if _is_tensor(u0):
                u0 = u0.to(device=gauge.device, dtype=real_dtype)
            elif u0 is not None:
                u0 = torch.tensor([float(u0)], dtype=real_dtype,
                                  device=gauge.device)
            else:
                u0 = torch.tensor([1.0], dtype=real_dtype, device=gauge.device)
            operator = _dslash.operator(
                U=gauge, clover_term=clover, kappa=float(self.kappa), u_0=u0,
                verbose=bool(self.qcu_verbose), support_parity=False,
                boundary_phase=self.boundary_phase,
                t_boundary=self.t_boundary)
            self._clover_term = clover
            self._torch_op = operator
            self._operator = operator
        else:
            from pyqcu.cuda import QcuRuntime, define
            if self.backend == "cuda":
                from pyqcu.cuda import qcu as qcu_module
                device = gauge.device
                # Native kappa is derived from argv mass; if the caller gave an
                # explicit kappa, pass the equivalent mass.
                runtime_mass = float(self.mass)
                if abs(1.0 / float(self.kappa) - 8.0 - 2.0 * runtime_mass) > 1e-12 * max(1.0, abs(runtime_mass)):
                    runtime_mass = 0.5 * (1.0 / float(self.kappa) - 8.0)
            else:
                from pyqcu.kupl import qcu as qcu_module
                device = torch.device("cpu")
                runtime_mass = float(self.mass)
                if abs(1.0 / float(self.kappa) - 8.0 - 2.0 * runtime_mass) > 1e-12 * max(1.0, abs(runtime_mass)):
                    runtime_mass = 0.5 * (1.0 / float(self.kappa) - 8.0)
            runtime = QcuRuntime.from_lattice(
                tuple(_local_shape), mass=runtime_mass, csw=self.csw,
                atol=1.0e-6, dtype=gauge.dtype, device=device,
                plan=define._SET_PLAN2_, max_iter=1000, seed=42,
                grid=grid, qcu_module=qcu_module)
            runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
                _tools.encode_boundary_phase(self._pinned_phase()))
            gauge_compact = _tools.oooxyzt2poooxyzt(gauge).contiguous()
            ce, cei = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=0)
            co, coi = runtime.make_clover(
                gauge_compact, with_inverse=True, parity=1)
            # KUPL's clover_full_apply requires plan=1; CUDA accepts it too.
            runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
            session = runtime.session(synchronize=True)
            session.__enter__()
            self._runtime = runtime
            self._session = session
            self._native_define = define
            self._native_qcu = qcu_module
            self._gauge_compact = gauge_compact
            self._clover_even = ce
            self._clover_odd = co
            self._clover_even_inv = cei
            self._clover_odd_inv = coi
            compact_shape = (2, 4, 3, *_local_shape[:3], _local_shape[3] // 2)
            self._compact_scratch = torch.empty(
                compact_shape, dtype=gauge.dtype, device=gauge.device)
            self._source_compact_scratch = torch.empty(
                compact_shape, dtype=gauge.dtype, device=gauge.device)
            self._operator = runtime

        self._init_gauge_ref = gauge
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.matvec_verbose):
            print(
                "PYQCU::MATVEC::INIT:\n"
                f" backend={self.backend} local_lattice={_local_shape} "
                f"grid={grid} seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def _apply_single_torch(self, source: Any, output: Any) -> float:
        started = perf_counter()
        result = self._torch_op.matvec(source)
        elapsed = perf_counter() - started
        if tuple(int(v) for v in result.shape) != tuple(int(v) for v in output.shape):
            raise RuntimeError(
                f"matvec returned shape {tuple(result.shape)}, expected "
                f"{tuple(output.shape)}")
        output.copy_(result)
        return elapsed

    def _apply_batch_torch(self, chunk: list[Any], outputs: list[Any]) -> float:
        torch = _torch_module()
        started = perf_counter()
        stacked = torch.stack(chunk, dim=0).contiguous()
        result = self._torch_op.matvec_batch(stacked)
        if tuple(int(v) for v in result.shape) != tuple(int(v) for v in stacked.shape):
            raise RuntimeError(
                f"matvec_batch returned shape {tuple(result.shape)}, expected "
                f"{tuple(stacked.shape)}")
        for index, output in enumerate(outputs):
            output.copy_(result[index])
        return perf_counter() - started

    def _apply_single_native(self, source: Any, output: Any) -> float:
        from pyqcu import tools as _tools
        started = perf_counter()
        source_compact = self._source_compact_scratch
        _tools.oooxyzt2poooxyzt(source, out=source_compact)
        dest_compact = self._compact_scratch
        self._session(
            "applyCloverDiracQcu", dest_compact, source_compact,
            self._gauge_compact, self._clover_even, self._clover_odd,
            self._clover_even_inv, self._clover_odd_inv)
        if output.is_contiguous():
            _tools.poooxyzt2oooxyzt(dest_compact, out=output)
        else:
            expanded = _tools.poooxyzt2oooxyzt(dest_compact).contiguous()
            if tuple(int(v) for v in expanded.shape) != tuple(
                    int(v) for v in output.shape):
                raise RuntimeError(
                    f"native matvec returned shape {tuple(expanded.shape)}, "
                    f"expected {tuple(output.shape)}")
            output.copy_(expanded)
        return perf_counter() - started

    def run(self) -> Any:
        """Apply the operator to current input list into current output list.

        Reads both list attributes fresh so callers may replace them after
        ``init()`` without rebuilding the operator.  Returns the current
        output list (results written in place).
        """
        if not self._initialized or self._operator is None:
            raise RuntimeError("init() must be called before run()")
        inputs, outputs, _local_shape, _grid = self._validate_current_fields(
            label="run")
        pinned = os.environ.get("PYQCU_PROCESS_GRID", "")
        try:
            pinned_grid = tuple(int(value) for value in pinned.split(","))
        except ValueError:
            pinned_grid = ()
        if pinned_grid != tuple(_grid):
            raise RuntimeError(
                "PYQCU_PROCESS_GRID changed after init(); the operator is "
                "tied to the grid given to give()")
        if self.local_gauge_in_CCDxyzt is not self._init_gauge_ref:
            raise RuntimeError(
                "local_gauge_in_CCDxyzt changed after init(); call end() and "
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
                    seconds = self._apply_single_torch(inputs[index], outputs[index])
                else:
                    seconds = self._apply_single_native(inputs[index], outputs[index])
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
                    seconds = self._apply_batch_torch(chunk_in, chunk_out)
                else:
                    # Native ABI has no batch entry: issue one call per field
                    # on the same persistent session.
                    seconds = 0.0
                    for source, output in zip(chunk_in, chunk_out):
                        seconds += self._apply_single_native(source, output)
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
                "PYQCU::MATVEC::RUN:\n"
                f" mode={mode} matvec_batch={batch} batches={batch_count} "
                f"fields={count} seconds={elapsed:.3f}",
                flush=True)
        return self.local_fermion_out_list_in_SCxyzt

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release operator/session/intermediate resources; never free inputs."""
        try:
            if self._session is not None:
                session = self._session
                self._session = None
                try:
                    session.__exit__(None, None, None)
                except Exception:
                    pass
        finally:
            self._torch_op = None
            self._clover_term = None
            self._operator = None
            self._runtime = None
            self._gauge_compact = None
            self._clover_even = None
            self._clover_odd = None
            self._clover_even_inv = None
            self._clover_odd_inv = None
            self._compact_scratch = None
            self._source_compact_scratch = None
            self._native_define = None
            self._native_qcu = None
            self._init_gauge_ref = None
            if self._given:
                self._initialized = False
                self._ended = True
        if bool(getattr(self, "matvec_verbose", False)):
            print("PYQCU::MATVEC::END:\n intermediate operator resources released",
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

    def __enter__(self) -> "matvec":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


# CamelCase alias for callers that prefer project type naming.
Matvec = matvec
dirac_matvec = matvec
DiracMatvec = matvec
