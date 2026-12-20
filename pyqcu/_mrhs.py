"""Four-stage multi-RHS production solver facade (``pyqcu.mrhs``).

The public class :class:`mrhs` manages a shared-setup solve over a mutable
group of right-hand sides:

1. :meth:`mrhs.give` stores the production inputs and parameters.  The
   expected, hard-checked input form is

   * ``local_fermion_out_list_in_SCxyzt`` — list of preallocated rank-local
     output tensors, each ``[spin=4, color=3, x, y, z, t]``;
   * ``local_fermion_in_list_in_SCxyzt`` — list of rank-local source tensors
     with the same shapes/dtype/device;
   * ``local_gauge_in_CCDxyzt`` — rank-local canonical gauge
     ``[color=3, color=3, dir=4, x, y, z, t]``;
   * ``whole_lat_size`` and ``grid_size`` — global ``[X,Y,Z,T]`` and 4D
     process grid; every local tensor must match ``whole // grid``;
   * ``qcu_verbose``, ``mrhs_verbose`` and ``mrhs_batch`` — verbosity and the
     number of sources per MRHS call (must be a divisor of the current input
     list length; ``1`` rolls back to ordinary single-source solves).

2. :meth:`mrhs.init` (no arguments) initializes the underlying solver and
   builds the Legacy-MG hierarchy once.  It currently uses the public Torch
   Legacy-MG backend (which runs on CPU or any Torch-visible device); native
   CUDA/KUPL shared-setup asset builders live outside the shipped package and
   are rejected fail-closed rather than silently substituting another backend.
3. :meth:`mrhs.run` (no arguments) solves the **current** contents of
   ``local_fermion_in_list_in_SCxyzt`` into the **current** contents of
   ``local_fermion_out_list_in_SCxyzt``.  The attributes may be replaced
   between ``init()`` and ``end()``; ``run()`` always reads them afresh.  The
   class never copies the caller's input tensors into private storage — only
   references are retained, and solutions are written in place into the
   caller-provided output tensors.
4. :meth:`mrhs.end` (no arguments) destroys the underlying solver and releases
   intermediate hierarchy/device resources; it never clears or frees the data
   objects passed to :meth:`give` or stored in the list attributes.

The class is deliberately strict about the tensor layout and device checks so
a wrong layout is rejected at :meth:`give` instead of corrupting a later
solve.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["MRHS", "dirac_mrhs", "mrhs"]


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
    except TypeError as exc:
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


class mrhs:
    """Stateful shared-setup multi-RHS solver (``give -> init -> run -> end``).

    See the module docstring for the four-stage contract and input forms.
    """

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._solver: Any = None
        self._clover_term: Any = None
        self._init_gauge_ref: Any = None
        self._gauge_id: int | None = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_fermion_out_list_in_SCxyzt: Any = None,
            local_gauge_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            mrhs_verbose: Any = False,
            *,
            local_fermion_in_list_in_SCxyzt: Any = None,
            mrhs_batch: int = 1,
            backend: str = "torch",
            mass: float | None = 0.05,
            csw: float = 1.0,
            kappa: float | None = None,
            atol: float | None = 1.0e-6,
            acceptance_atol: float | None = None,
            max_iter: int = 1000,
            levels: int = 2,
            dof: Sequence[int] | int = (12, 24),
            mg_grid: Sequence[int] = (2, 2, 2, 2),
            nv_iters: int = 3,
            nv_tol: float = 1.0e-2,
            restart: int = 5,
            coarse_max_iter: int = 200,
            coarse_tol: float = 1.0e-4,
            coarse_tol_factor: float = 1.0e4,
            min_size: int = 4,
            outer: str = "bicgstab",
            smoother: str = "default",
            mu_pre: int = 0,
            mu_post: int = 0,
            boundary_phase: Sequence[int] | None = None,
            t_boundary: int | None = None,
            seed: int = 42,
            u_0: Any = 1.0,
            coarse_assets: Any = None,
            coarse_cache: Any = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "mrhs":
        """Store production inputs and parameters (no tensor copies).

        The two fermion list attributes are stored by reference; replacing
        them before :meth:`run` is the supported production pattern.  The
        exact input form is enforced here.
        """
        if self._initialized:
            raise RuntimeError("mrhs is already initialized; call end() before give()")
        if local_fermion_in_list_in_SCxyzt is None:
            raise ValueError(
                "give() requires local_fermion_in_list_in_SCxyzt (list of "
                "rank-local [S,C,x,y,z,t] source tensors)")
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
                f"input and output source lists differ in length: "
                f"{len(inputs)} != {len(outputs)}")
        if isinstance(mrhs_batch, bool):
            raise TypeError("mrhs_batch must be a positive integer")
        try:
            batch = int(mrhs_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError("mrhs_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(f"mrhs_batch must be >= 1, got {mrhs_batch}")
        if batch > len(inputs) or len(inputs) % batch:
            raise ValueError(
                f"mrhs_batch={batch} must be a divisor of the number of "
                f"input sources ({len(inputs)})")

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
        expected_fermion = (4, 3, *local_shape)
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_fermion_in_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_fermion:
                raise ValueError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must have "
                    f"shape {expected_fermion}, got {tuple(tensor.shape)}")
            if tensor.dtype != gauge.dtype or tensor.device != gauge.device:
                raise TypeError(
                    f"local_fermion_in_list_in_SCxyzt[{index}] must match "
                    "gauge dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_fermion_out_list_in_SCxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_fermion:
                raise ValueError(
                    f"local_fermion_out_list_in_SCxyzt[{index}] must have "
                    f"shape {expected_fermion}, got {tuple(tensor.shape)}")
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
            from_device = str(gauge.device)
            if str(device) != from_device:
                raise ValueError(
                    f"device {device!r} does not match gauge device {from_device}")

        backend_name = str(backend).strip().lower()
        if backend_name == "auto":
            backend_name = "torch"
        if backend_name != "torch":
            raise NotImplementedError(
                "pyqcu.mrhs currently implements the Torch Legacy-MG "
                f"shared-setup backend (backend='torch'), got {backend!r}; "
                "native CUDA/KUPL MRHS requires its same-end MG asset builder"
                " and is fail-closed here")
        if not math.isfinite(float(csw)):
            raise ValueError("csw must be finite")
        mass_value = 0.05 if mass is None else float(mass)
        if kappa is None:
            if not math.isfinite(mass_value) or 2.0 * mass_value + 8.0 == 0.0:
                raise ValueError("mass must be finite and kappa must be finite")
            kappa_value = 1.0 / (2.0 * mass_value + 8.0)
        else:
            kappa_value = float(kappa)
        if not math.isfinite(kappa_value) or kappa_value <= 0.0:
            raise ValueError("kappa must be finite and positive")
        if atol is None:
            atol = 1.0e-6
        if not math.isfinite(float(atol)) or float(atol) <= 0.0:
            raise ValueError("atol must be finite and positive")
        if acceptance_atol is None:
            acceptance_atol = float(atol)
        if int(max_iter) <= 0:
            raise ValueError("max_iter must be positive")
        if int(levels) <= 0:
            raise ValueError("levels must be positive")
        levels_value = int(levels)
        if isinstance(dof, (int, np.integer)):
            dof_values = (int(dof),)
        else:
            dof_values = tuple(int(v) for v in dof)
        if not dof_values or any(v <= 0 for v in dof_values):
            raise ValueError("dof must contain positive extents")
        if len(dof_values) < levels_value:
            dof_values = dof_values + (dof_values[-1],) * (
                levels_value - len(dof_values))
        else:
            dof_values = dof_values[:levels_value]
        mg_grid_values = _tuple4(mg_grid, "mg_grid")
        if int(min_size) <= 0:
            raise ValueError("min_size must be positive")
        if int(nv_iters) < 0:
            raise ValueError("nv_iters must be nonnegative")
        if float(nv_tol) <= 0.0 or not math.isfinite(float(nv_tol)):
            raise ValueError("nv_tol must be finite and positive")
        if int(restart) < 0:
            raise ValueError("restart must be nonnegative")
        if int(coarse_max_iter) <= 0:
            raise ValueError("coarse_max_iter must be positive")
        if not math.isfinite(float(coarse_tol)) or float(coarse_tol) <= 0.0:
            raise ValueError("coarse_tol must be finite and positive")
        if not math.isfinite(float(coarse_tol_factor)) or float(coarse_tol_factor) <= 0.0:
            raise ValueError("coarse_tol_factor must be finite and positive")
        outer_name = str(outer).strip().lower().replace("_", "-")
        if outer_name not in ("bicgstab", "ca-gcr"):
            raise ValueError(
                "Torch Legacy-MG supports outer 'bicgstab' or 'ca-gcr', got "
                f"{outer!r} (there is no FGMRES outer); pass a compatible outer")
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
        if coarse_assets is None and coarse_cache is not None:
            coarse_assets = ([coarse_cache] if isinstance(
                coarse_cache, (str, Path)) else list(coarse_cache))

        # Store references exactly: no copies of the caller's input tensors.
        self.local_fermion_in_list_in_SCxyzt = local_fermion_in_list_in_SCxyzt
        self.local_fermion_out_list_in_SCxyzt = local_fermion_out_list_in_SCxyzt
        self.local_gauge_in_CCDxyzt = local_gauge_in_CCDxyzt
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.mrhs_verbose = mrhs_verbose
        self.mrhs_batch = batch
        self.backend = backend_name
        self.mass = mass_value
        self.csw = float(csw)
        self.kappa = kappa_value
        self.atol = float(atol)
        self.acceptance_atol = float(acceptance_atol)
        self.max_iter = int(max_iter)
        self.levels = levels_value
        self.dof = dof_values
        self.mg_grid = mg_grid_values
        self.nv_iters = int(nv_iters)
        self.nv_tol = float(nv_tol)
        self.restart = int(restart)
        self.coarse_max_iter = int(coarse_max_iter)
        self.coarse_tol = float(coarse_tol)
        self.coarse_tol_factor = float(coarse_tol_factor)
        self.min_size = int(min_size)
        self.outer = outer_name
        self.smoother = str(smoother)
        self.mu_pre = int(mu_pre)
        self.mu_post = int(mu_post)
        self.boundary_phase = phase
        self.t_boundary = (None if t_boundary is None else int(t_boundary))
        self.seed = int(seed)
        self.u_0 = u_0
        self.coarse_assets = coarse_assets
        self.dtype = gauge.dtype
        self.device = gauge.device
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._solver = None
        self._clover_term = None
        self._init_gauge_ref = None
        self._gauge_id = None
        self._last_report = None
        if bool(mrhs_verbose):
            print(
                "PYQCU::MRHS::GIVE:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} nsrc={len(inputs)} mrhs_batch={batch} "
                f"dtype={self.dtype} device={self.device}",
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
                f"grid_size {grid} contains {math.prod(grid)} ranks but the MPI "
                f"communicator has {size} ranks")
        for axis in range(4):
            if whole[axis] % grid[axis]:
                raise ValueError(
                    f"whole_lat_size {whole} is not divisible by grid_size {grid}")
        local_shape = tuple(whole[axis] // grid[axis] for axis in range(4))
        if tuple(int(v) for v in gauge.shape) != (3, 3, 4, *local_shape):
            raise ValueError(
                f"local_gauge_in_CCDxyzt shape {tuple(gauge.shape)} does not "
                f"match local lattice {local_shape}")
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
        batch = self.mrhs_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("mrhs_batch must be a positive integer")
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"mrhs_batch must be >= 1, got {batch}")
        if batch > len(inputs) or len(inputs) % batch:
            raise ValueError(
                f"mrhs_batch={batch} must be a divisor of the number of input "
                f"sources ({len(inputs)})")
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

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "mrhs":
        """Initialize the solver and build its MG hierarchy (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError("this mrhs instance has ended; call give() again")
        if self._initialized:
            return self
        _inputs, _outputs, _local_shape, grid = self._validate_current_fields(
            label="init")
        gauge = self.local_gauge_in_CCDxyzt
        torch = _torch_module()
        from pyqcu.torch import dslash as _dslash
        from pyqcu.torch.solver import LegacyMultigrid

        # Torch dslash/hopping and make_clover resolve the MPI geometry from
        # ``PYQCU_PROCESS_GRID``.  ``give(grid_size=...)`` is the authoritative
        # process grid, so pin the environment before constructing the
        # operator; otherwise the default factorisation for 4 ranks is
        # [1,1,2,2] and rank data/halos would silently disagree with grid
        # [1,1,1,4].
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
        from pyqcu import tools as _tools
        observed_grid = tuple(int(value) for value in _tools.give_grid_size())
        if observed_grid != tuple(grid):
            raise RuntimeError(
                f"process grid {observed_grid} does not match grid_size "
                f"{grid}")

        real_dtype = torch.float64 if gauge.dtype == torch.complex128 else torch.float32
        kappa = float(self.kappa)
        csw = float(self.csw)
        # Multi-rank Clover construction must exchange face/corner gauge
        # halos; a local-only clover term is the wrong operator at rank seams.
        _clover = _dslash.make_clover(
            gauge, kappa=kappa, u_0=self.u_0, csw=csw,
            support_parallel=(math.prod(grid) > 1))
        dtype_list = [gauge.dtype] * self.levels
        device_list = [gauge.device] * self.levels
        solver_kwargs: dict[str, Any] = dict(
            dtype_list=dtype_list,
            device_list=device_list,
            U=gauge,
            clover_term=_clover,
            kappa=kappa,
            min_size=self.min_size,
            max_level=self.levels,
            mg_grid_size=list(self.mg_grid),
            dof_list=list(self.dof),
            tol=self.atol,
            max_iter=self.max_iter,
            num_restart=self.restart,
            support_parity=False,
            verbose=bool(self.qcu_verbose),
            seed=self.seed,
            coarse_assets=self.coarse_assets,
            coarse_tol=self.coarse_tol,
            coarse_max_iter=self.coarse_max_iter,
            process_grid=list(grid),
            outer_solver=self.outer,
            boundary_phase=self.boundary_phase,
            t_boundary=self.t_boundary,
        )
        # ``u_0`` is accepted as a Python scalar or tensor; the Torch wrapper
        # expects a tensor (or leaves its default).
        u0 = self.u_0
        if _is_tensor(u0):
            solver_kwargs["u_0"] = u0.to(device=gauge.device, dtype=real_dtype)
        elif u0 is not None:
            solver_kwargs["u_0"] = torch.tensor(
                [float(u0)], dtype=real_dtype, device=gauge.device)
        else:
            solver_kwargs.pop("u_0", None)
        if "u_0" not in solver_kwargs:
            solver_kwargs["u_0"] = torch.tensor(
                [1.0], dtype=real_dtype, device=gauge.device)
        started = perf_counter()
        solver = LegacyMultigrid(**solver_kwargs)
        solver.init()
        self._solver = solver
        self._clover_term = _clover
        self._init_gauge_ref = gauge
        self._gauge_id = id(gauge)
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.mrhs_verbose):
            print(
                "PYQCU::MRHS::INIT:\n"
                f" backend={self.backend} levels={self.levels} "
                f"dof={self.dof} mg_grid={self.mg_grid} "
                f"seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def _solve_one(self, source: Any, output: Any, *, batch_index: int,
                   source_index: int) -> dict[str, Any]:
        started = perf_counter()
        solution = self._solver.solve(source)
        seconds = perf_counter() - started
        if tuple(int(v) for v in solution.shape) != tuple(
                int(v) for v in output.shape):
            raise RuntimeError(
                f"mrhs solve returned shape {tuple(solution.shape)}, expected "
                f"{tuple(output.shape)}")
        # Write the result into the caller's preallocated output tensor.  This
        # is the only tensor update; the caller's input tensor is untouched.
        output.copy_(solution)
        report = getattr(self._solver, "last_solve_report", None) or {}
        relative = report.get("full_relative_residual")
        if relative is None:
            relative = report.get("native_relative_residual")
        if relative is None:
            samples = report.get("iteration_samples")
            if isinstance(samples, list) and samples:
                relative = samples[-1].get("relative_residual")
        if relative is None:
            history = report.get("convergence_history")
            if isinstance(history, list) and history:
                history_value = history[-1]
                if isinstance(history_value, (int, float)):
                    relative = float(history_value)
        row: dict[str, Any] = {
            "source_index": int(source_index),
            "batch_index": int(batch_index),
            "seconds": float(seconds),
            "iterations": report.get("iterations"),
            "vcycles": report.get("vcycles"),
            "relative_residual": relative,
            "stop_reason": report.get("stop_reason"),
            "native_residual": report.get("native_residual"),
        }
        return row

    def run(self) -> Any:
        """Solve current ``local_fermion_in_list_in_SCxyzt`` into output list.

        Reads both list attributes fresh so callers may replace them after
        ``init()`` without rebuilding the hierarchy.  Returns the current
        output list (solutions are written in place).
        """
        if not self._initialized or self._solver is None:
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
                "PYQCU_PROCESS_GRID changed after init(); the Torch "
                "operator/hierarchy is tied to the grid given to give()")
        if self.local_gauge_in_CCDxyzt is not self._init_gauge_ref:
            raise RuntimeError(
                "local_gauge_in_CCDxyzt changed after init(); call end() and "
                "give() again (the hierarchy is tied to the gauge identity)")
        batch = int(self.mrhs_batch)
        count = len(inputs)
        batch_count = count // batch
        started = perf_counter()
        rows: list[dict[str, Any]] = []
        if batch == 1:
            # Explicit rollback: one ordinary single-source solve per item,
            # no MRHS grouping/batching semantics.
            mode = "single_source_fallback"
            for index in range(count):
                rows.append(self._solve_one(
                    inputs[index], outputs[index], batch_index=index,
                    source_index=index))
        else:
            mode = "mrhs_shared_setup"
            for batch_index in range(batch_count):
                begin = batch_index * batch
                end = begin + batch
                for index in range(begin, end):
                    rows.append(self._solve_one(
                        inputs[index], outputs[index],
                        batch_index=batch_index, source_index=index))
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        self._last_report = {
            "backend": self.backend,
            "mode": mode,
            "mrhs_batch": batch,
            "batch_count": batch_count,
            "source_count": count,
            "seconds": float(elapsed),
            "sources": rows,
        }
        if bool(self.mrhs_verbose):
            print(
                "PYQCU::MRHS::RUN:\n"
                f" mode={mode} mrhs_batch={batch} batches={batch_count} "
                f"sources={count} seconds={elapsed:.3f}",
                flush=True)
        return self.local_fermion_out_list_in_SCxyzt

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release solver/intermediate resources; never free given inputs."""
        if self._solver is not None:
            try:
                close = getattr(self._solver, "close", None)
                if close is not None:
                    close()
                else:
                    end = getattr(self._solver, "end", None)
                    if end is not None:
                        end()
            finally:
                self._solver = None
                self._clover_term = None
                self._init_gauge_ref = None
                self._gauge_id = None
                self._initialized = False
                self._ended = True
        elif self._given:
            self._initialized = False
            self._ended = True
        # Deliberately do NOT clear/mutate:
        #   self.local_fermion_in_list_in_SCxyzt
        #   self.local_fermion_out_list_in_SCxyzt
        #   self.local_gauge_in_CCDxyzt
        # Those objects belong to the caller.
        if bool(getattr(self, "mrhs_verbose", False)):
            print("PYQCU::MRHS::END:\n intermediate solver resources released",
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

    def __enter__(self) -> "mrhs":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


# CamelCase alias for callers that prefer project type naming.
MRHS = mrhs
# Alias used by the paired production facades (dirac_mrhs/
# dirac_matvec and laplace_eigen/laplace_matvec).
dirac_mrhs = mrhs
