# [PASS-v20261222]
"""Four-stage multi-field Gaussian SU(3) gauge facade (``pyqcu.gauss_gauge``).

The class follows the root facade contract (``give -> init -> run -> end``)
for deterministic Gaussian SU(3) gauge generation.  Every output tensor is
the canonical full gauge layout ``[C=3, C=3, direction=4, x, y, z, t]``; the
native CUDA/DCU and KUPL backends build the parity-compressed ABI layout
``[parity=2, 3, 3, 4, x, y, z, t/2]`` internally and restore the canonical
full layout before ``run()`` writes the caller's output tensor.

Backends
--------
``torch`` (default)
    :func:`pyqcu.lattice.generate_gauge_field` on the local output tensor
    (CPU, CUDA or NPU).  Each output field ``i`` uses ``seed + i``.
``kupl``
    Native KUPL ``applyGaussGaugeQcu`` through ``QcuRuntime`` with plan -1 and
    parity-compressed gauge scratch; each output field ``i`` uses
    ``seed + i``.
``cuda`` (alias ``dcu``)
    Native CUDA/DCU ``applyGaussGaugeQcu`` through ``QcuRuntime`` with plan
    -1 and parity-compressed gauge scratch; each output field ``i`` uses
    ``seed + i``.

Native backends require positive even local extents (``QcuRuntime`` parity
layout contract).  The generated fields are deterministic per backend, seed
and sigma; CUDA/DCU and KUPL use different RNG/rounding implementations, so
the same seed is not the same field across those two backends.
"""
from __future__ import annotations

import math
import os
from time import perf_counter
from typing import Any, Sequence

import numpy as np

__all__ = ["GaussGauge", "gauss_gauge"]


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


class gauss_gauge:
    """Stateful four-stage Gaussian SU(3) gauge generation facade."""

    def __init__(self) -> None:
        self._given = False
        self._initialized = False
        self._ended = False
        self._last_report: dict[str, Any] | None = None
        self._last_run_seconds: float | None = None
        self._init_seconds: float | None = None

    # ------------------------------------------------------------------
    # Stage 1: give
    # ------------------------------------------------------------------
    def give(
            self,
            local_gauge_out_list_in_CCDxyzt: Any = None,
            whole_lat_size: Sequence[int] | None = None,
            grid_size: Sequence[int] | None = None,
            qcu_verbose: Any = False,
            gauss_gauge_verbose: Any = False,
            *,
            gauss_gauge_batch: int = 1,
            backend: str = "torch",
            seed: int = 42,
            sigma: float = 0.1,
            dtype: Any = None,
            device: Any = None,
            **extra: Any) -> "gauss_gauge":
        """Store output gauge list and generation parameters by reference."""
        if self._initialized:
            raise RuntimeError(
                "gauss_gauge is already initialized; call end() before give()")
        if local_gauge_out_list_in_CCDxyzt is None:
            raise ValueError(
                "give() requires local_gauge_out_list_in_CCDxyzt (list of "
                "preallocated rank-local [3,3,4,x,y,z,t] gauge tensors)")
        if whole_lat_size is None or grid_size is None:
            raise ValueError(
                "give() requires whole_lat_size and grid_size ([X,Y,Z,T] and "
                "[Gx,Gy,Gz,Gt])")
        if not isinstance(local_gauge_out_list_in_CCDxyzt, (list, tuple)):
            raise TypeError(
                "local_gauge_out_list_in_CCDxyzt must be a non-empty list of "
                "torch.Tensors")
        outputs = local_gauge_out_list_in_CCDxyzt
        if not outputs:
            raise ValueError("local_gauge_out_list_in_CCDxyzt must be non-empty")
        if isinstance(gauss_gauge_batch, bool):
            raise TypeError("gauss_gauge_batch must be a positive integer")
        try:
            batch = int(gauss_gauge_batch)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "gauss_gauge_batch must be a positive integer") from exc
        if batch < 1:
            raise ValueError(
                f"gauss_gauge_batch must be >= 1, got {gauss_gauge_batch}")
        if batch > len(outputs) or len(outputs) % batch:
            raise ValueError(
                f"gauss_gauge_batch={batch} must be a divisor of the number "
                f"of output gauge fields ({len(outputs)})")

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

        expected_gauge = (3, 3, 4, *local_shape)
        for index, tensor in enumerate(outputs):
            _require_tensor(
                tensor, f"local_gauge_out_list_in_CCDxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected_gauge:
                raise ValueError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must have shape "
                    f"{expected_gauge}, got {tuple(tensor.shape)}")
            if index and (tensor.dtype != outputs[0].dtype
                          or tensor.device != outputs[0].device):
                raise TypeError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must match the "
                    "first output gauge dtype/device")
        first = outputs[0]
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
                    f"dtype {dtype!r} does not match output dtype {first.dtype}")
        if device is not None and str(device) != str(first.device):
            raise ValueError(
                f"device {device!r} does not match output device {first.device}")

        backend_name = str(backend).strip().lower()
        if backend_name in ("auto", "reference", "torch"):
            backend_name = "torch"
        elif backend_name == "dcu":
            backend_name = "cuda"
        if backend_name not in ("torch", "cuda", "kupl"):
            raise ValueError(
                "gauss_gauge backend must be 'torch'/'reference', 'cuda' "
                f"(alias 'dcu'), 'kupl' or 'auto', got {backend!r}")
        if backend_name == "cuda" and first.device.type != "cuda":
            raise ValueError(
                "gauss_gauge backend='cuda' requires CUDA tensors, got "
                f"{first.device}")
        if backend_name == "kupl" and first.device.type != "cpu":
            raise ValueError(
                "gauss_gauge backend='kupl' requires CPU tensors, got "
                f"{first.device}")
        if backend_name in ("cuda", "kupl") and any(
                int(extent) % 2 for extent in local_shape):
            raise ValueError(
                f"{backend_name} gauss_gauge requires even local lattice "
                f"extents for the parity-compressed layout, got {local_shape}")

        if isinstance(seed, bool):
            raise TypeError("seed must be an integer")
        try:
            seed_value = int(seed)
        except (TypeError, ValueError) as exc:
            raise TypeError("seed must be an integer") from exc
        if seed_value + len(outputs) - 1 > 0x7FFFFFFF:
            raise ValueError("seed + field index must fit in int32")
        try:
            sigma_value = float(sigma)
        except (TypeError, ValueError) as exc:
            raise TypeError("sigma must be a finite nonnegative number") from exc
        if not math.isfinite(sigma_value) or sigma_value < 0.0:
            raise ValueError("sigma must be finite and nonnegative")

        self.local_gauge_out_list_in_CCDxyzt = local_gauge_out_list_in_CCDxyzt
        self.whole_lat_size = whole
        self.grid_size = grid
        self.qcu_verbose = qcu_verbose
        self.gauss_gauge_verbose = gauss_gauge_verbose
        self.gauss_gauge_batch = batch
        self.backend = backend_name
        self.seed = seed_value
        self.sigma = sigma_value
        self.dtype = first.dtype
        self.device = first.device
        self.extra_params = dict(extra)
        for name, value in extra.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        self._given = True
        self._initialized = False
        self._ended = False
        self._init_seconds = None
        self._last_report = None
        self._last_run_seconds = None
        if bool(gauss_gauge_verbose):
            print(
                "PYQCU::GAUSS_GAUGE::GIVE:\n"
                f" backend={backend_name} local_lattice={local_shape} "
                f"grid={grid} nfields={len(outputs)} batch={batch} "
                f"seed={seed_value} sigma={sigma_value} "
                f"dtype={first.dtype} device={first.device}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Active-output validation
    # ------------------------------------------------------------------
    def _validate_current_outputs(self, *, label: str) -> tuple[
            list[Any], tuple[int, int, int, int], tuple[int, int, int, int]]:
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
        outputs = self.local_gauge_out_list_in_CCDxyzt
        if not isinstance(outputs, (list, tuple)):
            raise TypeError(
                "local_gauge_out_list_in_CCDxyzt must be a list of torch.Tensors")
        if not outputs:
            raise ValueError("local_gauge_out_list_in_CCDxyzt must be non-empty")
        batch = self.gauss_gauge_batch
        if isinstance(batch, bool) or not isinstance(batch, (int, np.integer)):
            raise TypeError("gauss_gauge_batch must be a positive integer")
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"gauss_gauge_batch must be >= 1, got {batch}")
        if batch > len(outputs) or len(outputs) % batch:
            raise ValueError(
                f"gauss_gauge_batch={batch} must be a divisor of the number "
                f"of output gauge fields ({len(outputs)})")
        for index, tensor in enumerate(outputs):
            _require_tensor(
                tensor, f"local_gauge_out_list_in_CCDxyzt[{index}]")
            if tuple(int(v) for v in tensor.shape) != expected:
                raise ValueError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must have shape "
                    f"{expected}, got {tuple(tensor.shape)}")
            if tensor.dtype != self.dtype or tensor.device != self.device:
                raise TypeError(
                    f"local_gauge_out_list_in_CCDxyzt[{index}] must match the "
                    "dtype/device given to give()")
        return list(outputs), local_shape, grid  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Stage 2: init
    # ------------------------------------------------------------------
    def init(self) -> "gauss_gauge":
        """Validate outputs and pin the process grid (no arguments)."""
        if not self._given:
            raise RuntimeError("give() must be called before init()")
        if self._ended:
            raise RuntimeError(
                "this gauss_gauge instance has ended; call give() again")
        if self._initialized:
            return self
        _outputs, _local_shape, grid = self._validate_current_outputs(
            label="init")
        started = perf_counter()
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
        from pyqcu import tools as _tools
        observed = tuple(int(value) for value in _tools.give_grid_size())
        if observed != tuple(grid):
            raise RuntimeError(
                f"process grid {observed} does not match grid_size {grid}")
        if self.backend in ("cuda", "kupl"):
            # Fail closed early if the selected native library is missing.
            if self.backend == "cuda":
                from pyqcu.cuda import qcu as _qcu  # noqa: F401
            else:
                from pyqcu.kupl import qcu as _qcu  # noqa: F401
        self._initialized = True
        self._init_seconds = perf_counter() - started
        if bool(self.gauss_gauge_verbose):
            print(
                "PYQCU::GAUSS_GAUGE::INIT:\n"
                f" backend={self.backend} local_lattice={_local_shape} "
                f"grid={grid} seconds={self._init_seconds:.3f}",
                flush=True)
        return self

    # ------------------------------------------------------------------
    # Stage 3: run
    # ------------------------------------------------------------------
    def _generate_one(self, output: Any, local_shape: tuple[int, int, int, int],
                      grid: tuple[int, int, int, int], field_index: int,
                      field_seed: int) -> None:
        if self.backend == "torch":
            from pyqcu import lattice as _lattice
            _lattice.generate_gauge_field(
                output, sigma=self.sigma, seed=field_seed, verbose=False)
            return
        from pyqcu.cuda import QcuRuntime, define
        from pyqcu import tools as _tools
        if self.backend == "cuda":
            from pyqcu.cuda import qcu as qcu_module
        else:
            from pyqcu.kupl import qcu as qcu_module
        runtime = QcuRuntime.from_lattice(
            tuple(int(value) for value in local_shape),
            mass=0.05, csw=1.0, atol=1.0e-6, sigma=self.sigma,
            dtype=self.dtype, device=self.device,
            plan=define._SET_PLAN_N_1_, parity=0,
            seed=int(field_seed), verbose=int(bool(self.qcu_verbose)),
            grid=grid, qcu_module=qcu_module)
        compact_shape = (
            2, 3, 3, 4,
            *[int(value) for value in local_shape[:3]],
            int(local_shape[3]) // 2)
        gauge_eo = _torch_module().empty(
            compact_shape, dtype=self.dtype, device=self.device)
        runtime.call("applyGaussGaugeQcu", gauge_eo)
        full = _tools.poooxyzt2oooxyzt(gauge_eo)
        if tuple(int(v) for v in full.shape) != tuple(
                int(v) for v in output.shape):
            raise RuntimeError(
                f"gauss_gauge parity restore returned shape {tuple(full.shape)}, "
                f"expected {tuple(output.shape)}")
        output.copy_(full)

    def run(self) -> Any:
        """Generate gauge fields into current outputs and return the list."""
        if not self._initialized:
            raise RuntimeError("init() must be called before run()")
        outputs, local_shape, grid = self._validate_current_outputs(label="run")
        pinned = os.environ.get("PYQCU_PROCESS_GRID", "")
        try:
            pinned_grid = tuple(int(value) for value in pinned.split(","))
        except ValueError:
            pinned_grid = ()
        if pinned_grid != tuple(grid):
            raise RuntimeError(
                "PYQCU_PROCESS_GRID changed after init(); the gauss_gauge "
                "backend is tied to the grid given to give()")
        batch = int(self.gauss_gauge_batch)
        count = len(outputs)
        batch_count = count // batch
        started = perf_counter()
        rows: list[dict[str, Any]] = []
        mode = ("single_field_fallback" if batch == 1
                else "gauss_gauge_batch")
        for batch_index in range(batch_count):
            begin = batch_index * batch
            end = begin + batch
            chunk_started = perf_counter()
            for offset, index in enumerate(range(begin, end)):
                field_seed = self.seed + index
                t0 = perf_counter()
                self._generate_one(
                    outputs[index], local_shape, grid, index, field_seed)
                elapsed_field = perf_counter() - t0
                rows.append({
                    "source_index": int(index),
                    "batch_index": int(batch_index),
                    "seed": int(field_seed),
                    "seconds": float(elapsed_field),
                    "batch_seconds": float(perf_counter() - chunk_started)
                    if offset == end - begin - 1 else None,
                })
        elapsed = perf_counter() - started
        self._last_run_seconds = elapsed
        self._last_report = {
            "backend": self.backend,
            "operator": "gauss_gauge",
            "mode": mode,
            "gauss_gauge_batch": batch,
            "batch_count": batch_count,
            "source_count": count,
            "seed": self.seed,
            "sigma": self.sigma,
            "seconds": float(elapsed),
            "batched_kernel": False,
            "sources": rows,
        }
        if bool(self.gauss_gauge_verbose):
            print(
                "PYQCU::GAUSS_GAUGE::RUN:\n"
                f" mode={mode} gauss_gauge_batch={batch} "
                f"batches={batch_count} fields={count} seconds={elapsed:.3f}",
                flush=True)
        return self.local_gauge_out_list_in_CCDxyzt

    # ------------------------------------------------------------------
    # Stage 4: end
    # ------------------------------------------------------------------
    def end(self) -> None:
        """Release intermediate state; never clear or free given gauges."""
        if self._given:
            self._initialized = False
            self._ended = True
        if bool(getattr(self, "gauss_gauge_verbose", False)):
            print(
                "PYQCU::GAUSS_GAUGE::END:\n intermediate resources released",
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


# CamelCase alias used by paired production facades.
GaussGauge = gauss_gauge
