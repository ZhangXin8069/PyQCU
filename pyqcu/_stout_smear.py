# [PASS-v20261220]
"""Four-stage multi-field Stout smearing facade (``pyqcu.stout_smear``).

The class mirrors :class:`pyqcu.mrhs` / :class:`pyqcu.matvec`
(``give -> init -> run -> end``) for gauge-link Stout smearing.  Every gauge
field is the canonical PyQCU layout ``[C=3, C=3, direction=4, x, y, z, t]``:

1. :meth:`stout_smear.give` stores the production inputs and parameters.  The
   hard-checked input form is

   * ``local_gauge_out_list_in_CCDxyzt`` -- list/tuple of preallocated
     rank-local output gauge tensors, each ``[3, 3, 4, x, y, z, t]``;
   * ``local_gauge_in_list_in_CCDxyzt`` -- list/tuple of rank-local input
     gauge tensors with the same shape/dtype/device;
   * ``whole_lat_size`` and ``grid_size`` -- global ``[X, Y, Z, T]`` and 4D
     process grid; every local tensor must match ``whole // grid``;
   * ``qcu_verbose``, ``stout_smear_verbose`` and ``stout_smear_batch`` --
     verbosity and the number of gauge fields per batch.  The batch size must
     be a positive divisor of the input list length; ``1`` selects the
     ordinary single-field path.

2. :meth:`stout_smear.init` (no arguments) validates the current fields and
   pins ``PYQCU_PROCESS_GRID`` to ``grid_size`` (the Torch and native wrappers
   resolve rank halos from that process grid).  The selected backend is
   checked up front: ``torch`` accepts any Torch-visible device, ``cuda``
   (alias ``dcu``) requires CUDA tensors, and ``kupl`` requires CPU tensors.

3. :meth:`stout_smear.run` (no arguments) smears the **current** contents of
   ``local_gauge_in_list_in_CCDxyzt`` into the **current** contents of
   ``local_gauge_out_list_in_CCDxyzt``.  Both list attributes may be replaced
   between ``init()`` and ``end()``; ``run()`` reads them afresh.  Input
   tensors are never modified and output tensors receive the smeared gauge
   in place.  ``nstep=0`` copies the input field through unchanged.

4. :meth:`stout_smear.end` (no arguments) releases intermediate state and
   never clears or frees the caller's gauge tensors or list attributes.

Backends
--------
``torch`` (default)
    :func:`pyqcu.torch.smear.stout_smear` on the full ``[3,3,4,x,y,z,t]``
    gauge field.  ``support_parallel`` is enabled automatically when the
    process grid has more than one rank (MPI halo exchange each step).
    Batches are processed field-by-field on the same backend function; no
    input tensor is copied into private storage.
``cuda`` (alias ``dcu``)
    :mod:`pyqcu.cuda.stout` native ``applyStoutSmearQcu`` on CUDA/DCU tensors.
    Distributed grids use the native rank halos (or the
    ``PYQCU_CUDA_STOUT_GHOST_PATCH=1`` reference path) exactly as the direct
    wrapper does.
``kupl``
    :func:`pyqcu.kupl.qcu.stout_smear` on CPU tensors with MPI rank halos
    rebuilt every step by the independent C++ backend.

All native paths use the parity-compressed ``[2,3,3,4,x,y,z,t/2]`` layout
internally and therefore require an even local time extent; CUDA distributed
grids additionally require even local spatial extents and even rank origins
(the same constraints as the direct CUDA wrapper).  ``staple_convention``
defaults to QUDA's gauge-covariant ``U_nu^dagger`` forward factor; the
historical ``"legacy"`` elementwise conjugate is kept only for reproducing old
results.  ``dir_ignore`` in ``0..3`` selects 3D smearing that leaves that
direction untouched; any other value selects 4D smearing.
"""
from __future__ import annotations

import math
import os
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["StoutSmear", "stout_smear"]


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


class stout_smear:
    """Stateful four-stage multi-field Stout smearing facade.

    See the module docstring for the lifecycle, tensor layout and backend
    contracts.
    """

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._init_gauge_ref: Any = None
        self._init_seconds: float | None = None
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_gauge_out_list_in_CCDxyzt: Any = None,
            local_gauge_in_list_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            stout_smear_verbose: Any = False,
            *,
            stout_smear_batch: int = 1,
            backend: str = "torch",
            nstep: int = 1,
            rho: float = 0.12,
            dir_ignore: int = 4,
            staple_convention: str = "quda",
            support_parallel: bool | None = None,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "stout_smear":
        """Store production inputs and parameters (no tensor copies)."""
        if self._initialized:
            raise RuntimeError(
                "stout_smear is already initialized; call end() before give()")
        if local_gauge_in_list_in_CCDxyzt is None:
            raise ValueError(
                "give() requires local_gauge_in_list_in_CCDxyzt (list of "
                "rank-local [3,3,4,x,y,z,t] gauge tensors)")
        if local_gauge_out_list_in_CCDxyzt is None:
            raise ValueError(
                "give() requires local_gauge_out_list_in_CCDxyzt (list of "
                "rank-local [3,3,4,x,y,z,t] gauge tensors)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError(
                "give() requires whole_lat_size and grid_size ([X,Y,Z,T] and "
                "[Gx,Gy,Gz,Gt])")
        if not isinstance(local_gauge_in_list_in_CCDxyzt, (list, tuple)):
            raise TypeError(
                "local_gauge_in_list_in_CCDxyzt must be a non-empty list of "
                "torch.Tensors")
        if not isinstance(local_gauge_out_list_in_CCDxyzt, (list, tuple)):
            raise TypeError(
                "local_gauge_out_list_in_CCDxyzt must be a non-empty list of "
                "torch.Tensors")
        inputs = local_gauge_in_list_in_CCDxyzt
        outputs = local_gauge_out_list_in_CCDxyzt
        if not inputs or not outputs:
            raise ValueError(
                "local_gauge_in_list_in_CCDxyzt and "
                "local_gauge_out_list_in_CCDxyzt must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"input and output gauge lists differ in length: "
                f"{len(inputs)} != {len(outputs)}")
        if isinstance(stout_smear_batch, bool):
            raise TypeError("stout_smear_batch must be a positive integer")
        try:
            batch = int(stout_smear_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "stout_smear_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(
                f"stout_smear_batch must be >= 1, got {stout_smear_batch}")
        if batch > len(inputs) or len(inputs) % batch:
            raise ValueError(
                f"stout_smear_batch={batch} must be a divisor of the number "
                f"of input gauge fields ({len(inputs)})")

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

        first = _require_tensor(inputs[0], "local_gauge_in_list_in_CCDxyzt[0]")
        expected_gauge = (3, 3, 4, *local_shape)
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_gauge_in_list_in_CCDxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_gauge:
                raise ValueError(
                    f"local_gauge_in_list_in_CCDxyzt[{index}] must have shape "
                    f"{expected_gauge}, got {tuple(tensor.shape)}")
            if tensor.dtype != first.dtype or tensor.device != first.device:
                raise TypeError(
                    f"local_gauge_in_list_in_CCDxyzt[{index}] must match the "
                    "first input gauge dtype/device")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_gauge_out_list_in_CCDxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_gauge:
                raise ValueError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must have shape "
                    f"{expected_gauge}, got {tuple(tensor.shape)}")
            if tensor.dtype != first.dtype or tensor.device != first.device:
                raise TypeError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must match the "
                    "input gauge dtype/device")
        for index in range(len(inputs)):
            if inputs[index] is outputs[index]:
                raise ValueError(
                    "input and output gauge fields must not alias each other")

        if dtype is not None:
            if isinstance(dtype, str):
                aliases = {"c64": "torch.complex64", "c128": "torch.complex128",
                           "complex64": "torch.complex64",
                           "complex128": "torch.complex128"}
                wanted = aliases.get(dtype.lower(), dtype)
            else:
                wanted = str(dtype)
            if str(first.dtype) != wanted:
                raise TypeError(
                    f"dtype {dtype!r} does not match gauge dtype {first.dtype}")
        if device is not None and str(device) != str(first.device):
            raise ValueError(
                f"device {device!r} does not match gauge device {first.device}")

        backend_name = str(backend).strip().lower()
        if backend_name in ("auto", "reference", "torch"):
            backend_name = "torch"
        elif backend_name == "dcu":
            backend_name = "cuda"
        if backend_name not in ("torch", "cuda", "kupl"):
            raise ValueError(
                "stout_smear backend must be 'torch'/'reference', 'cuda' "
                f"(alias 'dcu'), 'kupl' or 'auto', got {backend!r}")
        if backend_name == "cuda" and first.device.type != "cuda":
            raise ValueError(
                "stout_smear backend='cuda' requires CUDA tensors, got "
                f"{first.device}")
        if backend_name == "kupl" and first.device.type != "cpu":
            raise ValueError(
                "stout_smear backend='kupl' requires CPU tensors, got "
                f"{first.device}")

        if isinstance(nstep, bool):
            raise TypeError("nstep must be a non-negative integer")
        try:
            nstep_value = int(nstep)
        except (TypeError, ValueError) as exc:
            raise TypeError("nstep must be a non-negative integer") from exc
        if nstep_value < 0:
            raise ValueError(f"nstep must be >= 0, got {nstep}")
        try:
            rho_value = float(rho)
        except (TypeError, ValueError) as exc:
            raise TypeError("rho must be a finite real number") from exc
        if not math.isfinite(rho_value):
            raise ValueError("rho must be finite")
        if isinstance(dir_ignore, bool):
            raise TypeError("dir_ignore must be an integer")
        dir_value = int(dir_ignore)
        if dir_value < 0 or dir_value > 3:
            dir_value = 4
        convention = str(staple_convention).strip().lower()
        if convention not in ("quda", "legacy"):
            raise ValueError(
                "staple_convention must be 'quda' or 'legacy', got "
                f"{staple_convention!r}")
        if support_parallel is not None and not isinstance(support_parallel, bool):
            raise TypeError("support_parallel must be True/False or None")
        parallel = (bool(support_parallel) if support_parallel is not None
                    else (math.prod(grid) > 1))
        if backend_name in ("torch", "cuda"):
            if math.prod(grid) > 1 and not parallel:
                raise ValueError(
                    "support_parallel=False is invalid on a multi-rank process "
                    f"grid {grid}; distributed smearing must exchange halos")
        if backend_name in ("cuda", "kupl"):
            if local_shape[3] % 2:
                raise ValueError(
                    f"{backend_name} stout smearing requires an even local "
                    f"time extent, got local_shape={local_shape}")
            if backend_name == "cuda" and math.prod(grid) > 1:
                rank, _size = _mpi_state()
                coord = tuple(int(v) for v in np.unravel_index(
                    rank, grid, order="C"))
                starts = tuple(coord[axis] * local_shape[axis]
                               for axis in range(4))
                if (any(extent % 2 for extent in local_shape)
                        or any(start % 2 for start in starts)):
                    raise ValueError(
                        "CUDA distributed stout smearing requires even local "
                        f"extents and even rank origins; got local_shape="
                        f"{local_shape}, starts={starts}")

        self.local_gauge_in_list_in_CCDxyzt = local_gauge_in_list_in_CCDxyzt
        self.local_gauge_out_list_in_CCDxyzt = local_gauge_out_list_in_CCDxyzt
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.stout_smear_verbose = stout_smear_verbose
        self.stout_smear_batch = batch
        self.backend = backend_name
        self.nstep = nstep_value
        self.rho = rho_value
        self.dir_ignore = dir_value
        self.staple_convention = convention
        self.support_parallel = parallel
        self.dtype = first.dtype
        self.device = first.device
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._init_gauge_ref = None
        self._init_seconds = None
        self._last_report = None
        self._last_run_seconds = None
        if bool(stout_smear_verbose):
            print(
                "PYQCU::STOUT_SMEAR::GIVE:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} nfields={len(inputs)} "
                f"stout_smear_batch={batch} nstep={nstep_value} rho={rho_value} "
                f"dir_ignore={dir_value} dtype={self.dtype} "
                f"device={self.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-input validation
    # ------------------------------------------------------------------
    def _validate_current_fields(self, *, label: str) -> tuple[
            list[Any], list[Any], tuple[int, int, int, int],
            tuple[int, int, int, int]]:
        if not self._given:
            raise RuntimeError(f"{label}: give() must be called first")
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
        expected = (3, 3, 4, *local_shape)
        inputs = self.local_gauge_in_list_in_CCDxyzt
        outputs = self.local_gauge_out_list_in_CCDxyzt
        if (not isinstance(inputs, (list, tuple))
                or not isinstance(outputs, (list, tuple))):
            raise TypeError(
                "local_gauge_in_list_in_CCDxyzt and "
                "local_gauge_out_list_in_CCDxyzt must be lists of torch.Tensors")
        if not inputs or not outputs:
            raise ValueError("gauge input/output lists must be non-empty")
        if len(inputs) != len(outputs):
            raise ValueError(
                f"gauge input/output list length mismatch: "
                f"{len(inputs)} != {len(outputs)}")
        batch = self.stout_smear_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("stout_smear_batch must be a positive integer")
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"stout_smear_batch must be >= 1, got {batch}")
        if batch > len(inputs) or len(inputs) % batch:
            raise ValueError(
                f"stout_smear_batch={batch} must be a divisor of the number "
                f"of gauge fields ({len(inputs)})")
        for index, tensor in enumerate(inputs):
            _require_tensor(tensor, f"local_gauge_in_list_in_CCDxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_gauge_in_list_in_CCDxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != self.dtype or tensor.device != self.device:
                raise TypeError(
                    f"local_gauge_in_list_in_CCDxyzt[{index}] must match the "
                    "dtype/device given to give()")
        for index, tensor in enumerate(outputs):
            _require_tensor(tensor, f"local_gauge_out_list_in_CCDxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != self.dtype or tensor.device != self.device:
                raise TypeError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must match the "
                    "dtype/device given to give()")
        for index in range(len(inputs)):
            if inputs[index] is outputs[index]:
                raise ValueError(
                    "input and output gauge fields must not alias each other")
        return list(inputs), list(outputs), local_shape, grid  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "stout_smear":
        """Validate current fields and pin the process grid (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError(
                "this stout_smear instance has ended; call give() again")
        if self._initialized:
            return self
        _inputs, _outputs, local_shape, grid = self._validate_current_fields(
            label="init")
        started = perf_counter()
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
        from pyqcu import tools as _tools
        observed = tuple(int(value) for value in _tools.give_grid_size())
        if observed != tuple(grid):
            raise RuntimeError(
                f"process grid {observed} does not match grid_size {grid}")
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.stout_smear_verbose):
            print(
                "PYQCU::STOUT_SMEAR::INIT:\n"
                f" backend={self.backend} local_lattice={local_shape} "
                f"grid={grid} seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def _apply_one(self, source: Any) -> Any:
        """Call the selected backend's single-field smearing implementation."""
        if self.backend == "torch":
            from pyqcu.torch.smear import stout_smear as _torch_stout
            return _torch_stout(
                source, nstep=self.nstep, rho=self.rho,
                support_parallel=self.support_parallel,
                dir_ignore=self.dir_ignore,
                staple_convention=self.staple_convention)
        if self.backend == "cuda":
            from pyqcu.cuda.stout import stout_smear as _cuda_stout
            return _cuda_stout(
                source, nstep=self.nstep, rho=self.rho,
                support_parallel=self.support_parallel,
                dir_ignore=self.dir_ignore,
                staple_convention=self.staple_convention)
        from pyqcu.kupl.qcu import stout_smear as _kupl_stout
        return _kupl_stout(
            source, nstep=self.nstep, rho=self.rho,
            support_parallel=self.support_parallel,
            dir_ignore=self.dir_ignore,
            staple_convention=self.staple_convention)

    def run(self) -> Any:
        """Smear current inputs into current outputs and return the output list.

        Both list attributes are read afresh so callers may replace them
        after ``init()`` without rebuilding the facade.
        """
        if not self._initialized:
            raise RuntimeError("init() must be called before run()")
        inputs, outputs, _local_shape, grid = self._validate_current_fields(
            label="run")
        pinned = os.environ.get("PYQCU_PROCESS_GRID", "")
        try:
            pinned_grid = tuple(int(value) for value in pinned.split(","))
        except ValueError:
            pinned_grid = ()
        if pinned_grid != tuple(grid):
            raise RuntimeError(
                "PYQCU_PROCESS_GRID changed after init(); the smearing backend "
                "is tied to the grid given to give()")
        batch = int(self.stout_smear_batch)
        count = len(inputs)
        batch_count = count // batch
        started = perf_counter()
        rows: list[dict[str, Any]] = []
        mode = "single_field_fallback" if batch == 1 else "stout_smear_batch"
        for batch_index in range(batch_count):
            begin = batch_index * batch
            end = begin + batch
            chunk_started = perf_counter()
            for offset, index in enumerate(range(begin, end)):
                t0 = perf_counter()
                result = self._apply_one(inputs[index])
                if tuple(int(v) for v in result.shape) != tuple(
                        int(v) for v in outputs[index].shape):
                    raise RuntimeError(
                        f"stout smearing returned shape {tuple(result.shape)}, "
                        f"expected {tuple(outputs[index].shape)}")
                outputs[index].copy_(result)
                elapsed_field = perf_counter() - t0
                rows.append({
                    "source_index": int(index),
                    "batch_index": int(batch_index),
                    "seconds": float(elapsed_field),
                    "batch_seconds": float(perf_counter() - chunk_started)
                    if offset == end - begin - 1 else None,
                })
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        self._last_report = {
            "backend": self.backend,
            "operator": "stout_smear",
            "mode": mode,
            "stout_smear_batch": batch,
            "batch_count": batch_count,
            "source_count": count,
            "nstep": self.nstep,
            "rho": self.rho,
            "dir_ignore": self.dir_ignore,
            "staple_convention": self.staple_convention,
            "support_parallel": bool(self.support_parallel),
            "seconds": float(elapsed),
            "batched_kernel": False,
            "sources": rows,
        }
        if bool(self.stout_smear_verbose):
            print(
                "PYQCU::STOUT_SMEAR::RUN:\n"
                f" mode={mode} stout_smear_batch={batch} "
                f"batches={batch_count} fields={count} seconds={elapsed:.3f}",
                flush=True)
        return self.local_gauge_out_list_in_CCDxyzt

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release intermediate state; never clear or free given gauges."""
        self._init_gauge_ref = None
        if self._given:
            self._initialized = False
            self._ended = True
        if bool(getattr(self, "stout_smear_verbose", False)):
            print(
                "PYQCU::STOUT_SMEAR::END:\n intermediate resources released",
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

    def __enter__(self) -> "stout_smear":
        return self.init()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.end()


# CamelCase alias.
StoutSmear = stout_smear
