#!/usr/bin/env python3
"""Benchmark CUDA QCU Clover setup and Schur BiStabCG from one LIME gauge.

The script keeps setup and solve timing separate, supports one GPU per MPI
rank, and writes one combined JSON report from rank 0. It does not initialize
CUDA until the MPI local rank has been selected in
``PYQCU_MPI_DEVICE_ID``.

WARNING (2026-12-17 third severe measurement error): align comparisons must
use --max-iter 5000, split solver --atol (5e-7 c64 / 5e-9 c128) from the
independent --acceptance-atol gate (1e-6 / 1e-8), and never publish
qcu_mg_smallE (fake MG).  For MG results also require
preconditioner_gate_events==0 / gate_disabled==False in the solve report and
an explicit-cache vs in-run spot check: a null-builder alias bug
(clover_odd_inv=clover_even_inv consumed as A_oo^{-1} by symmetric BiCGStab)
silently produced weak in-run hierarchies (L24 stout_laplace c128: 1934 it /
9.34 s in-run vs 51 it / 1.943 s explicit cache; tuner forced to mu35).
Do not cite v2 qcu_mg_best in-run rows; see logs/v202612172050.txt.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import importlib.util
import json
import math
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


REPO = Path(__file__).resolve().parents[3]
SIMPLE_DIR = REPO / "pyqcu" / "testing" / "simple"
DEFAULT_LAT = (24, 24, 24, 64)
DEFAULT_ATOL = 1.0e-6
DEFAULT_MAX_ITER = 1000
DEFAULT_WARMUPS = 1
DEFAULT_REPEATS = 5
DEFAULT_SEED = 42


def _load_common():
    """Load the NumPy-only LIME/layout helpers without importing pyqcu."""
    module_name = "_pyqcu_lime_benchmark_common"
    module = sys.modules.get(module_name)
    if module is not None:
        return module
    # ``_common`` was split into sibling ``_lime``/``_layouts`` modules.  A
    # file-based import does not establish their package context, so make the
    # helpers discoverable through their direct-execution import path.
    simple_path = str(SIMPLE_DIR)
    if simple_path not in sys.path:
        sys.path.insert(0, simple_path)
    spec = importlib.util.spec_from_file_location(
        module_name, SIMPLE_DIR / "_common.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {SIMPLE_DIR / '_common.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _tuple4(values: Sequence[int], name: str) -> tuple[int, int, int, int]:
    result = tuple(int(value) for value in values)
    if len(result) != 4:
        raise ValueError(f"{name} must contain four integers")
    return result  # type: ignore[return-value]


def _validate_lattice(lattice: Sequence[int]) -> tuple[int, int, int, int]:
    result = _tuple4(lattice, "lattice")
    if any(value <= 0 or value % 2 for value in result):
        raise ValueError(f"lattice must be four positive even extents: {result}")
    return result


def _default_grid(size: int) -> tuple[int, int, int, int]:
    """Match pyqcu.tools.give_grid_size() without importing pyqcu."""
    size = int(size)
    if size <= 0:
        raise ValueError("MPI size must be positive")
    factors: list[int] = []
    divisor = 2
    remaining = size
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
        divisor += 1
    if remaining > 1:
        factors.append(remaining)
    groups = [1, 1, 1, 1]
    for factor in sorted(factors, reverse=True):
        axis = min(range(4), key=lambda index: groups[index])
        groups[axis] *= factor
    return tuple(sorted(groups))  # type: ignore[return-value]


def _grid_coordinate(grid: Sequence[int], rank: int) -> tuple[int, int, int, int]:
    values = _tuple4(grid, "grid")
    if any(value <= 0 for value in values):
        raise ValueError(f"grid must contain positive values: {values}")
    coordinate = tuple(int(value) for value in np.unravel_index(
        int(rank), values))
    return coordinate  # type: ignore[return-value]


def _local_geometry(
    lattice: Sequence[int], grid: Sequence[int], rank: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int],
           tuple[int, int, int, int]]:
    global_shape = _validate_lattice(lattice)
    process_grid = _tuple4(grid, "grid")
    if any(value <= 0 for value in process_grid):
        raise ValueError(f"grid must contain positive values: {process_grid}")
    if int(np.prod(process_grid)) <= int(rank):
        raise ValueError(f"rank {rank} is outside grid {process_grid}")
    if any(global_shape[axis] % process_grid[axis]
           for axis in range(4)):
        raise ValueError(
            f"lattice {global_shape} is not divisible by grid {process_grid}")
    local_shape = tuple(
        global_shape[axis] // process_grid[axis] for axis in range(4))
    if any(value % 2 for value in local_shape):
        raise ValueError(
            "checkerboard MPI layout requires every local extent to be even: "
            f"lattice={global_shape}, grid={process_grid}, local={local_shape}")
    coordinate = _grid_coordinate(process_grid, rank)
    starts = tuple(
        coordinate[axis] * local_shape[axis] for axis in range(4))
    return local_shape, starts, coordinate  # type: ignore[return-value]


def _slice_last4(
    array: np.ndarray, starts: Sequence[int], local_shape: Sequence[int],
) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim < 4:
        raise ValueError(f"expected at least four lattice axes, got {values.shape}")
    slices = [slice(None)] * (values.ndim - 4)
    slices.extend(
        slice(int(starts[axis]), int(starts[axis] + local_shape[axis]))
        for axis in range(4))
    return np.ascontiguousarray(values[tuple(slices)])


def _slice_qdp_gauge(
    gauge: np.ndarray, starts: Sequence[int], local_shape: Sequence[int],
) -> np.ndarray:
    """Slice QDP [dir,t,z,y,x,row,col] by an XY ZT process coordinate."""
    values = np.asarray(gauge)
    if values.ndim != 7 or values.shape[0] != 4 or values.shape[-2:] != (3, 3):
        raise ValueError(
            "QDP gauge must be [dir,t,z,y,x,color_out,color_in]")
    local_x, local_y, local_z, local_t = (int(value) for value in local_shape)
    start_x, start_y, start_z, start_t = (int(value) for value in starts)
    return np.ascontiguousarray(values[
        :,
        start_t:start_t + local_t,
        start_z:start_z + local_z,
        start_y:start_y + local_y,
        start_x:start_x + local_x,
        :,
        :,
    ])


def _parity_mask(shape: Sequence[int]) -> np.ndarray:
    x_dim, y_dim, z_dim, t_dim = (int(value) for value in shape)
    if any(value <= 0 for value in (x_dim, y_dim, z_dim, t_dim)):
        raise ValueError(f"invalid lattice shape: {tuple(shape)}")
    x = np.arange(x_dim, dtype=np.int16)[:, None, None, None]
    y = np.arange(y_dim, dtype=np.int16)[None, :, None, None]
    z = np.arange(z_dim, dtype=np.int16)[None, None, :, None]
    t = np.arange(t_dim, dtype=np.int16)[None, None, None, :]
    return ((x + y + z + t) & 1).astype(bool)


def _parity_compress(array: np.ndarray) -> np.ndarray:
    """Convert canonical [...,x,y,z,t] to QCU [parity,...,x,y,z,t/2]."""
    values = np.asarray(array)
    if values.ndim < 4:
        raise ValueError(f"expected at least four lattice axes, got {values.shape}")
    shape = tuple(int(value) for value in values.shape[-4:])
    if shape[3] % 2:
        raise ValueError(f"time extent must be even for parity packing: {shape}")
    prefix = values.shape[:-4]
    parity = _parity_mask(shape)
    output = np.empty(
        (2, *prefix, *shape[:-1], shape[3] // 2), dtype=values.dtype)
    output[0] = values[..., ~parity].reshape(
        *prefix, *shape[:-1], shape[3] // 2)
    output[1] = values[..., parity].reshape(
        *prefix, *shape[:-1], shape[3] // 2)
    return np.ascontiguousarray(output)


def _parity_expand(array: np.ndarray) -> np.ndarray:
    """Convert QCU [parity,...,x,y,z,t/2] to canonical [...,x,y,z,t]."""
    values = np.asarray(array)
    if values.ndim < 5 or values.shape[0] != 2:
        raise ValueError(
            "QCU parity field must have shape [2,...,x,y,z,t/2]")
    prefix = values.shape[1:-4]
    shape = (*values.shape[-4:-1], values.shape[-1] * 2)
    parity = _parity_mask(shape)
    output = np.empty((*prefix, *shape), dtype=values.dtype)
    output[..., ~parity] = values[0].reshape(*prefix, -1)
    output[..., parity] = values[1].reshape(*prefix, -1)
    return np.ascontiguousarray(output)


def _h5_dataset(
    path: Path, ndim: int, preferred: Sequence[str],
) -> tuple[np.ndarray, str]:
    import h5py

    with h5py.File(path, "r") as handle:
        names: list[str] = []

        def collect(name: str, item: Any) -> None:
            if isinstance(item, h5py.Dataset) and item.ndim == ndim:
                names.append(name)

        handle.visititems(collect)
        if not names:
            raise ValueError(f"{path} has no {ndim}-dimensional dataset")
        selected = None
        for name in preferred:
            if name in names:
                selected = name
                break
        if selected is None:
            selected = sorted(names)[0]
        return np.asarray(handle[selected][...]), selected


def _read_array(
    path: Path, ndim: int, preferred: Sequence[str],
) -> tuple[np.ndarray, str, str]:
    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        array, dataset = _h5_dataset(path, ndim, preferred)
        return array, dataset, "hdf5"
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
        if array.ndim != ndim:
            raise ValueError(f"{path} has shape {array.shape}, expected ndim={ndim}")
        return np.asarray(array), "<array>", "npy"
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as handle:
            names = [name for name in handle.files if handle[name].ndim == ndim]
            if not names:
                raise ValueError(f"{path} has no {ndim}-dimensional array")
            selected = next(
                (name for name in preferred if name in names), sorted(names)[0])
            return np.asarray(handle[selected]), selected, "npz"
    try:
        array, dataset = _h5_dataset(path, ndim, preferred)
    except Exception as exc:
        raise ValueError(f"unsupported input format: {path}") from exc
    return array, dataset, "hdf5"


def _read_gauge(path: Path) -> tuple[np.ndarray, str, str]:
    common = _load_common()
    if path.suffix.lower() == ".lime":
        return np.asarray(common.read_lime_gauge(path)), "<lime>", "lime"
    array, dataset, file_format = _read_array(
        path, 7, ("data", "g", "gauge", "U"))
    if array.shape[0] == 4 and array.shape[-2:] == (3, 3):
        return array, dataset, file_format
    if array.shape[:3] == (3, 3, 4):
        return np.ascontiguousarray(common.qcu_gauge_to_qdp(array)), dataset, file_format
    if array.shape[:4] == (2, 3, 3, 4):
        canonical = _parity_expand(array)
        return np.ascontiguousarray(
            common.qcu_gauge_to_qdp(canonical)), dataset, file_format
    raise ValueError(
        "gauge must be QDP [dir,t,z,y,x,3,3], canonical "
        "[3,3,4,x,y,z,t], or QCU parity [2,3,3,4,x,y,z,t/2]")


def _read_source(
    path: Path, lattice: Sequence[int],
) -> tuple[np.ndarray, str, str]:
    common = _load_common()
    desired_shape = (4, 3, *tuple(int(value) for value in lattice))
    candidates: list[tuple[np.ndarray, str, str]] = []
    errors: list[str] = []
    for ndim in (6, 7):
        try:
            array, dataset, file_format = _read_array(
                path, ndim, ("data", "source", "src", "b"))
            candidates.append((array, dataset, file_format))
        except Exception as exc:
            errors.append(str(exc))
    for array, dataset, file_format in candidates:
        if array.shape == desired_shape:
            return np.asarray(array), dataset, file_format
        qdp_shape = (
            2, desired_shape[5], desired_shape[4], desired_shape[3],
            desired_shape[2] // 2, 4, 3)
        if array.shape == qdp_shape:
            return np.ascontiguousarray(
                common.qdp_fermion_to_qcu(array)), dataset, file_format
        parity_shape = (
            2, 4, 3, desired_shape[2], desired_shape[3],
            desired_shape[4], desired_shape[5] // 2)
        if array.shape == parity_shape:
            return _parity_expand(array), dataset, file_format
    raise ValueError(
        f"source {path} does not match global lattice {tuple(lattice)}; "
        f"tried canonical, QDP-compressed and QCU-parity layouts ({errors})")


def _gauge_metadata(path: Path) -> dict[str, Any]:
    common = _load_common()
    if path.suffix.lower() == ".lime":
        return dict(common.lime_metadata(path))
    if path.suffix.lower() not in (".h5", ".hdf5"):
        return {}
    import h5py

    metadata: dict[str, Any] = {}
    with h5py.File(path, "r") as handle:
        for key, value in handle.attrs.items():
            array = np.asarray(value)
            metadata[str(key)] = array.item() if array.shape == () else array.tolist()
    return metadata


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    contiguous = np.ascontiguousarray(array)
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _generate_global_rhs(
    lattice: Sequence[int], dtype: np.dtype, seed: int,
) -> np.ndarray:
    shape = (4, 3, *tuple(int(value) for value in lattice))
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    # Keep one cross-backend source stream: PCG64 float64 normals are
    # generated first and only then cast to the requested field precision.
    real = generator.standard_normal(shape)
    imag = generator.standard_normal(shape)
    return np.ascontiguousarray(real + 1j * imag, dtype=dtype)


def _gather_local_blocks(value: Any, process_grid: Sequence[int],
                         root: int = 0, comm: Any | None = None) -> Any:
    """Gather a rank-local ``...xyzt`` tensor into the global lattice."""
    import torch
    if comm is None:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    if int(comm.Get_size()) == 1:
        return torch.from_numpy(array).to(device=value.device)
    grid = _tuple4(process_grid, "process_grid")
    local = tuple(int(item) for item in array.shape[-4:])
    global_shape = (
        *array.shape[:-4],
        *(local[axis] * grid[axis] for axis in range(4)),
    )
    from mpi4py import MPI

    dtype_map = {
        np.dtype(np.complex64): MPI.C_FLOAT_COMPLEX,
        np.dtype(np.complex128): MPI.C_DOUBLE_COMPLEX,
        np.dtype(np.float32): MPI.FLOAT,
        np.dtype(np.float64): MPI.DOUBLE,
        np.dtype(np.int32): MPI.INT32_T,
        np.dtype(np.int64): MPI.INT64_T,
    }
    try:
        mpi_dtype = dtype_map[np.dtype(array.dtype)]
    except KeyError as exc:
        raise TypeError(f"unsupported MPI gather dtype {array.dtype}") from exc
    counts = comm.gather(int(array.size), root=root)
    receive = None
    displacements = None
    if rank == root:
        assert counts is not None
        displacements = [0]
        for count in counts[:-1]:
            displacements.append(displacements[-1] + int(count))
        receive = np.empty(sum(int(count) for count in counts), dtype=array.dtype)
    comm.Gatherv(
        array, (receive, counts, displacements, mpi_dtype) if rank == root else None,
        root=root)
    comm.Barrier()
    if rank != root:
        return None
    assert receive is not None and counts is not None
    blocks = []
    offset = 0
    for count in counts:
        count = int(count)
        blocks.append(receive[offset:offset + count].reshape(array.shape))
        offset += count
    whole = np.empty(global_shape, dtype=array.dtype)
    for block_rank, block in enumerate(blocks or []):
        coordinate = _grid_coordinate(grid, block_rank)
        selection = [slice(None)] * (array.ndim - 4)
        selection.extend(
            slice(coordinate[axis] * local[axis],
                  (coordinate[axis] + 1) * local[axis])
            for axis in range(4))
        whole[tuple(selection)] = block
    return torch.from_numpy(whole).to(device=value.device)


def _independent_true_residual(
    *, solution_eo: Any, rhs_eo: Any, gauge_eo: Any,
    clover_even: Any, clover_odd: Any, mass: float,
    process_grid: Sequence[int], coordinate: Sequence[int],
    comm: Any | None = None,
    boundary_phase: Sequence[int] | None = None,
) -> float:
    """Independent distributed NumPy Wilson-Clover residual.

    Deliberately does NOT use the Torch ``give_wilson`` helper: that helper
    decides whether the wrap slice is the global boundary from
    ``tools.give_grid_size()``, i.e. the auto-factorised MPI grid, which can
    disagree with the benchmark's ``--grid``.  With ``--grid 1 2 1 1`` on two
    ranks the auto grid split ``t``, so one rank silently skipped the
    antiperiodic sign and an 8^3 solve that passes on one rank (1.0e-6)
    reported 0.149 on two ranks (job 75084673).  The NumPy path below takes
    this rank's explicit coordinate and grid, exactly like the production
    worker.
    """
    from pyqcu.testing.simple.kupl_residual import (
        distributed_relative_residual_streaming)

    if comm is None:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD

    def _flatten(parity_field: Any) -> np.ndarray:
        array = parity_field.detach().cpu().numpy()
        if array.ndim != 7 or array.shape[:3] != (2, 4, 3):
            raise RuntimeError(
                f"expected [2,4,3,x,y,z,t/2] parity field, got {array.shape}")
        return np.ascontiguousarray(
            array.reshape(2, 12, *array.shape[3:]))

    solution = _flatten(solution_eo)
    rhs = _flatten(rhs_eo)
    gauge = np.ascontiguousarray(gauge_eo.detach().cpu().numpy())
    phase = (tuple(int(value) for value in boundary_phase)
             if boundary_phase is not None and
             tuple(int(value) for value in boundary_phase) != (1, 1, 1, 1)
             else None)
    value = distributed_relative_residual_streaming(
        solution, rhs, gauge,
        lambda target: (clover_even if target == 0 else clover_odd)
        .detach().cpu().numpy(),
        float(1.0 / (2.0 * float(mass) + 8.0)),
        comm,
        tuple(int(value) for value in coordinate),
        tuple(int(value) for value in process_grid),
        phase=phase,
    )
    if not math.isfinite(value):
        raise RuntimeError(f"nonfinite independent true residual: {value!r}")
    return float(value)


def _write_canonical_solution(
    path_value: str, solution_eo: Any, process_grid: Sequence[int],
    lattice: Sequence[int], comm: Any, t_boundary: int,
) -> dict[str, Any] | None:
    """Gather the even/odd solution and write canonical [spin,color,x,y,z,t]."""
    from pyqcu import tools

    local = tools.poooxyzt2oooxyzt(solution_eo)
    global_solution = _gather_local_blocks(local, process_grid, comm=comm)
    if global_solution is None:
        return None
    import h5py

    path = Path(path_value).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    array = np.ascontiguousarray(global_solution.detach().cpu().numpy())
    with h5py.File(temporary, "w") as handle:
        handle.create_dataset("data", data=array)
        handle.attrs["format"] = "pyqcu.simple.v1"
        handle.attrs["layout"] = "[spin,color,x,y,z,t]"
        handle.attrs["lattice"] = [int(value) for value in lattice]
        handle.attrs["t_boundary"] = int(t_boundary)
    os.replace(temporary, path)
    return {
        "path": str(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(memoryview(array).cast("B")).hexdigest(),
    }


def _summary(values: Sequence[Any]) -> dict[str, Any]:
    samples = [float(value) for value in values if value is not None]
    if not samples:
        return {"count": 0, "median": None, "mad": None}
    array = np.asarray(samples, dtype=np.float64)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    return {"count": len(samples), "median": median, "mad": mad}


def _bucket(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "samples": list(samples),
        "operation_seconds": _summary(
            [sample.get("operation_seconds") for sample in samples]),
        "lifecycle_seconds": _summary(
            [sample.get("lifecycle_seconds") for sample in samples]),
        "iterations": _summary(
            [sample.get("iterations") for sample in samples]),
    }


def _stage(cold: Mapping[str, Any],
           warmups: Sequence[Mapping[str, Any]],
           steady: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "cold": _bucket([cold]),
        "warmup": _bucket(warmups),
        "steady": _bucket(steady),
    }


def _run_lifecycle(
    *,
    comm: Any,
    torch: Any,
    qcu: Any,
    define: Any,
    params: Any,
    argv: Any,
    set_ptrs: Any,
    device: Any,
    plan: int,
    parity: int,
    operation: Callable[[], Any],
    getter: Callable[[], Any] | None = None,
    max_iter: int,
) -> dict[str, Any]:
    """Run init, operation, end, then advance and recycle the ordinary slot."""
    slot_limit = int(define._SET_PTRS_COARSE_BASE_)
    index = int(params[define._SET_INDEX_].item())
    if not 0 <= index < slot_limit:
        raise RuntimeError(
            f"QCU ordinary slot {index} is outside [0,{slot_limit})")
    if int(set_ptrs[index].item()) != 0:
        raise RuntimeError(f"QCU slot {index} is already occupied")

    params[define._SET_PLAN_] = int(plan)
    params[define._PARITY_] = int(parity)
    torch.cuda.synchronize(device)
    lifecycle_started = time.perf_counter()
    qcu.applyInitQcu(set_ptrs, params, argv)
    try:
        # Exclude rank-to-rank init skew and start distributed timing from a
        # common point.  The post-sync barrier includes the slowest rank in the
        # measured wall time.
        comm.Barrier()
        operation_started = time.perf_counter()
        operation()
        torch.cuda.synchronize(device)
        operation_seconds = time.perf_counter() - operation_started
        raw_iterations = getter() if getter is not None else None
        iterations = None if raw_iterations is None else int(raw_iterations)
        native_converged = (
            None if iterations is None
            else bool(0 < iterations < int(max_iter)))
    finally:
        qcu.applyEndQcu(set_ptrs, params)
        params[define._SET_INDEX_] += 1
        if int(params[define._SET_INDEX_].item()) >= slot_limit:
            params[define._SET_INDEX_] = 0
        lifecycle_seconds = time.perf_counter() - lifecycle_started

    return {
        "operation_seconds": float(operation_seconds),
        "lifecycle_seconds": float(lifecycle_seconds),
        "iterations": iterations,
        "native_converged": native_converged,
        "native_convergence_criterion": (
            None if iterations is None
            else "iterations < max_iter under native rnorm2 < atol^2"
        ),
    }


def _measure_stage(
    *,
    comm: Any,
    torch: Any,
    qcu: Any,
    define: Any,
    params: Any,
    argv: Any,
    set_ptrs: Any,
    device: Any,
    plan: int,
    parity: int,
    operation: Callable[[], Any],
    getter: Callable[[], Any] | None,
    max_iter: int,
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    def measure() -> dict[str, Any]:
        return _run_lifecycle(
            comm=comm, torch=torch, qcu=qcu, define=define, params=params, argv=argv,
            set_ptrs=set_ptrs, device=device, plan=plan, parity=parity,
            operation=operation, getter=getter, max_iter=max_iter)

    comm.Barrier()
    cold = measure()
    warmup_samples = [measure() for _ in range(int(warmups))]
    comm.Barrier()
    steady_samples = [measure() for _ in range(int(repeats))]
    return _stage(cold, warmup_samples, steady_samples)


def _measure_reused_stage(
    *,
    comm: Any,
    torch: Any,
    qcu: Any,
    define: Any,
    params: Any,
    argv: Any,
    set_ptrs: Any,
    device: Any,
    plan: int,
    parity: int,
    operation: Callable[[], Any],
    getter: Callable[[], Any] | None,
    max_iter: int,
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    """Measure repeated solves sharing one initialized ordinary QCU slot."""
    slot_limit = int(define._SET_PTRS_COARSE_BASE_)
    index = int(params[define._SET_INDEX_].item())
    if not 0 <= index < slot_limit:
        raise RuntimeError(
            f"QCU ordinary slot {index} is outside [0,{slot_limit})")
    if int(set_ptrs[index].item()) != 0:
        raise RuntimeError(f"QCU slot {index} is already occupied")

    params[define._SET_PLAN_] = int(plan)
    params[define._PARITY_] = int(parity)
    torch.cuda.synchronize(device)
    comm.Barrier()
    setup_started = time.perf_counter()
    try:
        qcu.applyInitQcu(set_ptrs, params, argv)
    except BaseException:
        # Initialization may have allocated part of the slot before failing.
        # Attempt native teardown, but preserve the original init exception.
        try:
            params[define._SET_INDEX_] = index
            try:
                qcu.applyEndQcu(set_ptrs, params)
            except BaseException:
                pass
        finally:
            try:
                set_ptrs[index] = 0
            finally:
                params[define._SET_INDEX_] = index
        raise
    comm.Barrier()
    setup_seconds = time.perf_counter() - setup_started

    samples: list[dict[str, Any]] = []
    try:
        for _ in range(1 + int(warmups) + int(repeats)):
            torch.cuda.synchronize(device)
            comm.Barrier()
            operation_started = time.perf_counter()
            operation()
            torch.cuda.synchronize(device)
            operation_seconds = time.perf_counter() - operation_started
            raw_iterations = getter() if getter is not None else None
            iterations = (
                None if raw_iterations is None else int(raw_iterations))
            samples.append({
                "operation_seconds": float(operation_seconds),
                "lifecycle_seconds": float(operation_seconds),
                "iterations": iterations,
                "native_converged": (
                    None if iterations is None
                    else bool(0 < iterations < int(max_iter))),
                "native_convergence_criterion": (
                    None if iterations is None
                    else "iterations < max_iter under native rnorm2 < atol^2"),
            })
    finally:
        close_started = time.perf_counter()
        try:
            # End must release the slot selected for init even if an operation
            # changed the control array.
            params[define._SET_INDEX_] = index
            qcu.applyEndQcu(set_ptrs, params)
        finally:
            try:
                set_ptrs[index] = 0
            finally:
                params[define._SET_INDEX_] = (index + 1) % slot_limit
                close_seconds = time.perf_counter() - close_started

    cold = samples[0]
    warmup_samples = samples[1:1 + int(warmups)]
    steady_samples = samples[1 + int(warmups):]
    result = _stage(cold, warmup_samples, steady_samples)
    operation_total = sum(
        float(sample["operation_seconds"]) for sample in samples)
    reuse_count = len(samples)
    result["reuse"] = {
        "setup_seconds": float(setup_seconds),
        "close_seconds": float(close_seconds),
        "operation_seconds_total": float(operation_total),
        "reuse_count": int(reuse_count),
        "amortized_lifecycle_seconds": float(
            (setup_seconds + operation_total + close_seconds) / reuse_count),
        "scope": (
            "one applyInitQcu/applyEndQcu lifecycle shared by cold, warmup, "
            "and steady solves; per-call lifecycle equals operation time"),
    }
    return result


def _parse_iteration_residuals(text: str) -> list[dict[str, Any]]:
    """Extract ``##LOOP:n##Residual(norm2):x##Relative(norm2):y`` records.

    ``cpp/cuda/qcu/include/lattice_clover_bistabcg.h`` prints exactly that line
    from both the single-rank fast path and the multi-rank reference path, so
    the same parser covers 1, 2 and 4 ranks.  ``Relative`` is
    ``||r||^2 / ||b||^2``; ``relative_norm`` below is ``||r||/||b||``, which is
    the quantity the task asks to record.

    The residual is a ``LatticeComplex<T>`` streamed by the C++ operator<<,
    which renders it as ``(3032.11,1.48435e-08i)`` -- the imaginary part carries
    a **trailing ``i``**.  The previous pattern ``([-+0-9.eE]+),([-+0-9.eE]+)``
    could not match that suffix, so every record was dropped and
    ``residual_trace.count`` stayed 0 even when the capture itself worked
    (reproduced in job 74814840: 2 ``##LOOP`` lines in the log, 0 parsed).
    """
    import re

    pattern = re.compile(
        r"##RANK:(-?\d+)##LOOP:(-?\d+)##Residual\(norm2\):"
        r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eEi]+)\s*\)"
        r"##Relative\(norm2\):\s*([-+0-9.eE]+)")
    records: list[dict[str, Any]] = []
    for match in pattern.finditer(text or ""):
        loop = int(match.group(2))
        residual_norm2 = float(match.group(3))
        relative = float(match.group(5))
        records.append({
            "loop": loop,
            # loop - 1 is the 0-based index the native code printed; the
            # iteration ordinal is loop + 1 values consumed.
            "iteration": loop + 1,
            "residual_norm2": residual_norm2,
            "relative_norm2": relative,
            "relative_norm": math.sqrt(abs(relative)),
        })
    return records


class _Tee:
    """Capture **file descriptor 1** so native ``std::cout`` is recorded too.

    Replacing ``sys.stdout`` with a Python object (the previous implementation)
    only intercepts Python-level writes.  The native Clover-Schur BiCGStab
    prints its ``##LOOP:...##Residual(norm2):...`` records with ``std::cout``
    (``cpp/cuda/qcu/include/lattice_clover_bistabcg.h:557/642``), which goes
    straight to file descriptor 1 and therefore never reached
    ``_Tee._buffer``: every report carried ``residual_trace.count == 0`` even
    with ``--trace-residual`` (measured on jobs 74813191/74813250).

    This version installs a pipe on fd 1 and pumps it from a reader thread, so
    native writes are both echoed to the original descriptor (the Slurm log
    keeps everything) and buffered for parsing.
    """

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._buffer: list[str] = []
        self._lock = threading.Lock()
        self._saved_fd: int | None = None
        self._read_fd: int | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_Tee":
        try:
            self._stream.flush()
        except Exception:
            pass
        read_fd, write_fd = os.pipe()
        self._saved_fd = os.dup(1)
        self._read_fd = read_fd
        self._thread = threading.Thread(
            target=self._pump, args=(read_fd, self._saved_fd), daemon=True)
        self._thread.start()
        os.dup2(write_fd, 1)
        os.close(write_fd)
        return self

    def _pump(self, read_fd: int, echo_fd: int) -> None:
        while True:
            try:
                data = os.read(read_fd, 65536)
            except OSError:
                break
            if not data:
                break
            with self._lock:
                self._buffer.append(data.decode("utf-8", "replace"))
            try:
                os.write(echo_fd, data)
            except OSError:
                pass

    def __exit__(self, *_exc: Any) -> bool:
        try:
            self._stream.flush()
        except Exception:
            pass
        if self._saved_fd is not None:
            # Closing the pipe's write end (fd 1) makes the pump see EOF; the
            # original descriptor is restored first so later writes still land.
            os.dup2(self._saved_fd, 1)
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None
        if self._read_fd is not None:
            try:
                os.close(self._read_fd)
            except OSError:
                pass
            self._read_fd = None
        if self._saved_fd is not None:
            try:
                os.close(self._saved_fd)
            except OSError:
                pass
            self._saved_fd = None
        return False

    @property
    def captured(self) -> str:
        with self._lock:
            return "".join(self._buffer)


def _stout_smear_gauge(
    torch: Any, gauge: Any, *, nstep: int, rho: float, dir_ignore: int,
    staple_convention: str, backend: str,
) -> tuple[Any, dict[str, Any]]:
    """Apply ``nstep`` stout steps to a canonical ``[3,3,4,x,y,z,t]`` gauge.

    ``nstep == 0`` is the identity and returns the input unchanged, so the
    unsmeared baseline costs nothing.  ``dir_ignore`` and
    ``staple_convention`` are always recorded, because PyQCU defaults to
    ``dir_ignore=4`` while QUDA defaults to 3, and only ``"quda"`` is gauge
    covariant (hence comparable with QUDA).
    """
    record: dict[str, Any] = {
        "nstep": int(nstep), "rho": float(rho),
        "dir_ignore": int(dir_ignore),
        "staple_convention": str(staple_convention),
        "backend": str(backend) if int(nstep) > 0 else None,
        "applied": bool(int(nstep) > 0),
    }
    if int(nstep) <= 0:
        return gauge, record
    if backend == "cuda":
        smeared, record = _stout_smear_cuda_native(
            torch, gauge, nstep=int(nstep), rho=float(rho),
            dir_ignore=int(dir_ignore),
            staple_convention=str(staple_convention), record=record)
        return smeared, record
    from pyqcu.torch.smear import stout_smear as torch_stout
    smeared = torch_stout(
        gauge.detach().cpu(), nstep=int(nstep), rho=float(rho),
        dir_ignore=int(dir_ignore), staple_convention=str(staple_convention))
    record["implementation"] = "pyqcu.torch.smear.stout_smear"
    record["input_sha256"] = _sha256_array(gauge.detach().cpu().numpy())
    record["output_sha256"] = _sha256_array(smeared.detach().cpu().numpy())
    return smeared.contiguous(), record


def _stout_smear_cuda_native(
    torch: Any, gauge: Any, *, nstep: int, rho: float, dir_ignore: int,
    staple_convention: str, record: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Smear with ``applyStoutSmearQcu`` directly on a single rank.

    ``pyqcu.cuda.stout.stout_smear`` cannot do this: it builds ``argv`` with
    ``argv[_CSW_] = 1.0`` and leaves ``argv[_ATOL_] = 0.0``, and
    ``qcu.applyInitQcu`` validates ``atol > 0`` *before* consulting the plan, so
    the shipped wrapper raises ``ValueError: atol must be finite and positive``
    on every call (reproduced in sbatch job 74812128).  This function issues the
    identical ``applyInitQcu -> applyStoutSmearQcu -> applyEndQcu`` sequence
    with a valid ``argv`` and reuses the layout conversion from the shipped
    module, so the kernel under test is unchanged.
    """
    from pyqcu.cuda import define, qcu
    from pyqcu.cuda.stout import _qcu_gauge_from_torch, _torch_gauge_from_qcu
    from pyqcu.tools import give_grid_size

    grid = [1, 1, 1, 1]   # whole-lattice buffer: a serial LatticeSet context,
                          # explicitly supported while MPI_COMM_WORLD exceeds 1.

    lattice = tuple(int(value) for value in gauge.shape[3:])
    if lattice[3] % 2:
        raise ValueError("CUDA stout requires an even time extent")
    contiguous = gauge if gauge.is_contiguous() else gauge.contiguous()
    compressed = _qcu_gauge_from_torch(contiguous)
    output = torch.empty_like(compressed)

    data_type = (define._LAT_C64_ if contiguous.dtype == torch.complex64
                 else define._LAT_C128_)
    params = np.zeros(58, dtype=np.int32)
    params[0:4] = lattice
    params[4] = int(np.prod(lattice))
    params[5:9] = grid
    params[9] = 0                         # _PARITY_
    params[10] = 0                        # _NODE_RANK_ (serial context)
    params[11] = 1                        # _NODE_SIZE_
    params[13] = 0                        # _MAX_ITER_
    params[14] = int(data_type)
    params[15] = 0                        # _SET_INDEX_
    params[16] = define._SET_PLAN_N_1_    # gauge-only plan (no solver scratch)
    params[51] = 0                        # _VERBOSE_
    real_dtype = (np.float32 if data_type == define._LAT_C64_
                  else np.float64)
    argv = np.zeros(8, dtype=real_dtype)
    argv[0] = 0.05       # _MASS_  (not read by stout, must be finite)
    argv[1] = 1.0e-6     # _ATOL_  (validated > 0 by applyInitQcu)
    argv[2] = 0.1        # _SIGMA_
    argv[7] = 1.0        # _CSW_   (not read by stout)

    params_t = torch.from_numpy(params)
    argv_t = torch.from_numpy(argv)
    set_ptrs_t = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    qcu.applyInitQcu(set_ptrs_t, params_t, argv_t)
    try:
        qcu.applyStoutSmearQcu(output, compressed, set_ptrs_t, params_t,
                               int(nstep), float(rho), int(dir_ignore),
                               str(staple_convention))
    finally:
        qcu.applyEndQcu(set_ptrs_t, params_t)
    smeared = _torch_gauge_from_qcu(output)
    record["implementation"] = (
        "pyqcu.cuda.qcu.applyStoutSmearQcu (direct flat ABI)")
    record["input_sha256"] = _sha256_array(contiguous.detach().cpu().numpy())
    record["output_sha256"] = _sha256_array(smeared.detach().cpu().numpy())
    return smeared.contiguous(), record


def _build_params(
    torch: Any, define: Any, local_shape: Sequence[int],
    grid: Sequence[int], rank: int, size: int, data_type: int,
    max_iter: int, seed: int,
) -> Any:
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_] = int(local_shape[0])
    params[define._LAT_Y_] = int(local_shape[1])
    params[define._LAT_Z_] = int(local_shape[2])
    params[define._LAT_T_] = int(local_shape[3])
    params[define._LAT_XYZT_] = int(np.prod(local_shape, dtype=np.int64))
    params[define._GRID_X_] = int(grid[0])
    params[define._GRID_Y_] = int(grid[1])
    params[define._GRID_Z_] = int(grid[2])
    params[define._GRID_T_] = int(grid[3])
    params[define._PARITY_] = 0
    params[define._NODE_RANK_] = int(rank)
    params[define._NODE_SIZE_] = int(size)
    params[define._DAGGER_] = 0
    params[define._MAX_ITER_] = int(max_iter)
    params[define._DATA_TYPE_] = int(data_type)
    params[define._SET_INDEX_] = 0
    params[define._SET_PLAN_] = define._SET_PLAN0_
    params[define._VERBOSE_] = 0
    params[define._SEED_] = int(seed)
    params[define._TEST_IN_CPU_] = 0
    params[define._MG_USE_INIT_GUESS_] = 0
    return params.contiguous()


def _build_argv(
    torch: Any, define: Any, mass: float, csw: float, atol: float,
    data_type: int,
) -> Any:
    real_dtype = torch.float32 if data_type == define._LAT_C64_ else torch.float64
    argv = torch.zeros(define._ARGV_SIZE_, dtype=real_dtype)
    argv[define._MASS_] = float(mass)
    argv[define._ATOL_] = float(atol)
    argv[define._SIGMA_] = 0.1
    argv[define._CSW_] = float(csw)
    return argv.contiguous()


def _libqcu_path() -> Path | None:
    configured = os.environ.get("PYQCU_LIBQCU")
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text(encoding="utf-8", errors="ignore").splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and "libqcu.so" in fields[5]:
                candidates.append(Path(fields[5].replace(" (deleted)", "")))
    candidates.append(REPO / "cpp" / "cuda" / "qcu" / "libqcu.so")
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if entry:
            candidates.append(Path(entry) / "libqcu.so")
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    return None


def _hip_device_uuid(device_index: int) -> str | None:
    """Return a HIP device UUID when PyTorch omits it on DCU systems."""
    candidates = []
    for variable in ("ROCM_PATH", "HIP_PATH"):
        root = os.environ.get(variable)
        if root:
            candidates.append(Path(root).expanduser() / "lib" / "libamdhip64.so")
    library_name = ctypes.util.find_library("amdhip64")
    if library_name:
        candidates.append(Path(library_name))

    class HipUuid(ctypes.Structure):
        _fields_ = [("bytes", ctypes.c_char * 16)]

    seen: set[str] = set()
    for candidate in candidates:
        load_name = str(candidate)
        key = str(candidate.resolve()) if candidate.exists() else load_name
        if key in seen:
            continue
        seen.add(key)
        try:
            runtime = ctypes.CDLL(load_name)
            get_uuid = runtime.hipDeviceGetUuid
        except (AttributeError, OSError):
            continue
        value = HipUuid()
        if int(get_uuid(ctypes.byref(value), ctypes.c_int(device_index))) != 0:
            continue
        raw = bytes(value.bytes)
        printable = raw.rstrip(b"\0")
        if printable and all(32 <= byte < 127 for byte in printable):
            return f"hip:{printable.decode('ascii')}"
        if any(raw):
            return f"hip:{raw.hex()}"
    return None


def _rocm_smi_unique_id(device_index: int) -> str | None:
    """Read the card's real unique id from ROCm SMI.

    The DTK HIP runtime returns the placeholder ``hip:XX`` from
    ``hipDeviceGetUuid`` and torch 2.1.0 exposes the same placeholder, while
    ``rocm-smi --showuniqueid`` returns the board id that QUDA also reports
    (``TC...``).  Parse only the JSON form; any failure returns ``None``.
    """
    import json
    import subprocess

    try:
        completed = subprocess.run(
            ["rocm-smi", "--showuniqueid", "--json"],
            capture_output=True, text=True, check=False, timeout=15)
        if completed.returncode != 0:
            return None
        payload = json.loads(completed.stdout)
    except Exception:  # noqa: BLE001 - provenance fallback must not raise
        return None
    if not isinstance(payload, dict):
        return None
    item = payload.get(f"card{int(device_index)}")
    if not isinstance(item, dict):
        return None
    value = item.get("Unique ID")
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in ("", "n/a", "na", "none", "unknown", "0", "0x0"):
        return None
    return text


def _device_record(torch: Any, device: Any) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    torch_uuid = getattr(properties, "uuid", None)
    uuid = None if torch_uuid is None else str(torch_uuid).strip()
    if uuid in ("", "00000000-0000-0000-0000-000000000000", "hip:XX", "XX"):
        uuid = None
    uuid_source = "torch"
    if uuid is None:
        uuid = _rocm_smi_unique_id(int(device.index))
        uuid_source = "rocm-smi"
    if uuid is None:
        uuid = _hip_device_uuid(int(device.index))
        uuid_source = "hip"
        if uuid in ("hip:XX", "hip:0000000000000000"):
            uuid = None
    if uuid is None:
        raise RuntimeError(
            "neither PyTorch, ROCm SMI nor HIP exposed a device UUID; refusing "
            "to omit required GPU provenance")
    return {
        "index": int(device.index),
        "string": str(device),
        "uuid": uuid,
        "uuid_source": uuid_source,
        "name": str(properties.name),
        "total_memory_bytes": int(properties.total_memory),
        "compute_capability": [
            int(properties.major), int(properties.minor)],
    }


def _solver_native_summary(stage: Mapping[str, Any]) -> dict[str, Any]:
    samples: list[Mapping[str, Any]] = []
    for phase in ("cold", "warmup", "steady"):
        samples.extend(stage[phase]["samples"])
    iterations = [int(sample["iterations"]) for sample in samples
                  if sample.get("iterations") is not None]
    converged = [bool(sample["native_converged"]) for sample in samples
                 if sample.get("native_converged") is not None]
    return {
        "criterion": "native iterations < max_iter with C++ rnorm2 < atol^2",
        "all_samples_converged": bool(converged) and all(converged),
        "converged_samples": sum(converged),
        "sample_count": len(converged),
        "iterations": iterations,
    }


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", required=True,
                        help="global LIME or HDF5 gauge configuration")
    parser.add_argument("--lat", nargs=4, type=int, default=DEFAULT_LAT,
                        metavar=("X", "Y", "Z", "T"),
                        help="global lattice (default: 24 24 24 64)")
    parser.add_argument("--grid", nargs=4, type=int, default=None,
                        metavar=("X", "Y", "Z", "T"),
                        help="MPI process grid; default: balanced MPI size")
    parser.add_argument("--mass", type=float, default=None,
                        help="quark mass; default: LIME Mass, else 0.05")
    parser.add_argument("--csw", type=float, default=None,
                        help="Clover coefficient; default: LIME clovCoeff")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"),
        help=(
            "four-direction global boundary phase (x,y,z,t); each entry is "
            "+1 periodic or -1 antiperiodic"
        ))
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None,
        help="QUDA-style convenience alias for --boundary-phase 1 1 1 PT")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument(
        "--acceptance-atol", type=float, default=None,
        help=(
            "independent true-residual acceptance gate; defaults to --atol. "
            "Use a tighter solver target with the production gate, e.g. "
            "--atol 5e-7 --acceptance-atol 1e-6 (c64) or --atol 5e-9 "
            "--acceptance-atol 1e-8 (c128), so native recursive stopping does "
            "not leave the final true residual just outside the strict gate "
            "(2026-12-17 PM correction)."))
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--reuse-runtime", action="store_true",
        help="also measure one persistent LatticeSet across repeated solves")
    parser.add_argument("--source", default=None,
                        help="optional global canonical/QDP-compressed source")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="fixed seed for the generated global RHS")
    parser.add_argument(
        "--solution-output", default=None,
        help="optional canonical HDF5 solution output gathered by rank 0")
    parser.add_argument("--report", default=None,
                        help="JSON report path; default under logs/qcu/")
    # ---- stout smearing of the gauge field (applied before Clover setup) ----
    parser.add_argument("--stout-nstep", type=int, default=0,
                        help="stout steps applied to the gauge (0 = unsmeared)")
    parser.add_argument("--stout-rho", type=float, default=0.12,
                        help="stout step size (default 0.12)")
    parser.add_argument(
        "--stout-dir-ignore", type=int, default=None,
        help="direction excluded from the staple sum.  PyQCU defaults to 4, "
             "QUDA to 3, so this must be given explicitly for a QUDA "
             "comparison; it is recorded verbatim in the report")
    parser.add_argument(
        "--stout-staple-convention", choices=("quda", "legacy"),
        default=None,
        help="'quda' uses U_nu^dagger (gauge covariant, required to match "
             "QUDA); 'legacy' uses the elementwise conjugate and is NOT "
             "covariant.  Default: 'quda' when --stout-nstep > 0")
    parser.add_argument(
        "--stout-backend", choices=("cuda", "torch"), default="cuda",
        help="which backend smears the gauge (default: cuda)")
    parser.add_argument(
        "--stout-already-applied", action="store_true",
        help="the input gauge file has already been stout-smeared.  Record "
             "the nstep/rho/dir_ignore/convention provenance but do NOT "
             "re-smear (stout is a global operation and the CUDA kernel has "
             "no MPI halo, so a decomposed read cannot smear correctly)")
    # ---- per-iteration residual trace ----
    parser.add_argument(
        "--trace-residual", action="store_true",
        help="record every solver iteration's ||r||/||b|| (parsed from the "
             "native ##LOOP/##Relative printout) into the JSON report")
    parser.add_argument(
        "--mixed-precision", action="store_true",
        help="enable G40 true mixed-precision Clover BiCGStab "
             "(PYQCU_CLOVER_BISTABCG_MIXED=1; c64 Krylov + c128 true residual)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mixed_precision:
        os.environ["PYQCU_CLOVER_BISTABCG_MIXED"] = "1"
        os.environ.setdefault("PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE", "1")
    from pyqcu import tools as _phase_tools
    args.boundary_phase = _phase_tools.normalize_boundary_phase(
        args.boundary_phase if args.boundary_phase is not None
        else (None if args.t_boundary is None
              else (1, 1, 1, int(args.t_boundary))))
    lattice = _validate_lattice(args.lat)
    if not math.isfinite(float(args.atol)) or args.atol <= 0.0:
        raise ValueError("--atol must be finite and positive")
    if (args.acceptance_atol is not None
            and (not math.isfinite(float(args.acceptance_atol))
                 or float(args.acceptance_atol) <= 0.0)):
        raise ValueError("--acceptance-atol must be finite and positive")
    if int(args.max_iter) <= 0:
        raise ValueError("--max-iter must be positive")
    if int(args.warmups) < 0:
        raise ValueError("--warmups must be nonnegative")
    if int(args.repeats) <= 0:
        raise ValueError("--repeats must be positive")

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED, 0)
    try:
        local_rank = int(local_comm.Get_rank())
    finally:
        local_comm.Free()

    # This must precede importing torch or any QCU module.
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)

    grid = _tuple4(args.grid, "grid") if args.grid is not None else _default_grid(size)
    if int(np.prod(grid)) != size:
        raise ValueError(
            f"grid {grid} contains {int(np.prod(grid))} ranks, MPI_COMM_WORLD "
            f"contains {size}")
    local_shape, starts, coordinate = _local_geometry(lattice, grid, rank)

    common = _load_common()
    gauge_path = common.resolve_path(args.gauge, common.DEFAULT_LIME)
    if not gauge_path.is_file():
        raise FileNotFoundError(gauge_path)
    metadata = _gauge_metadata(gauge_path)
    metadata_lattice = metadata.get("lattice_xyzt")
    if metadata_lattice is not None and _tuple4(metadata_lattice, "LIME lattice") != lattice:
        raise ValueError(
            f"LIME lattice {tuple(metadata_lattice)} does not match --lat {lattice}")

    reference_mass = metadata.get("reference_mass", metadata.get("mass"))
    if args.mass is not None:
        mass = float(args.mass)
        mass_source = "cli"
    elif reference_mass is not None:
        mass = float(reference_mass)
        mass_source = "gauge-metadata"
    else:
        mass = float(common.DEFAULT_MASS)
        mass_source = "default"
    if not math.isfinite(mass) or 2.0 * mass + 8.0 == 0.0:
        raise ValueError("--mass must be finite and produce a finite kappa")
    csw = float(common.resolve_csw(args.csw, metadata))
    csw_source = ("cli" if args.csw is not None
                  else "gauge-metadata" if metadata.get("csw") is not None
                  else "default")
    gauge_csw = metadata.get("csw")
    warnings: list[str] = []
    if gauge_csw is not None and not common.csw_matches(csw, float(gauge_csw)):
        warnings.append(
            f"requested csw={csw:g} differs from gauge metadata csw={gauge_csw:g}")
    if mass < 0.0:
        warnings.append("negative mass; confirm it matches the gauge ensemble")

    dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)
    gauge_qdp, gauge_dataset, gauge_format = _read_gauge(gauge_path)
    gauge_global_shape = tuple(int(value) for value in gauge_qdp.shape[1:5])
    if gauge_global_shape != (lattice[3], lattice[2], lattice[1], lattice[0]):
        raise ValueError(
            f"QDP gauge lattice [t,z,y,x]={gauge_global_shape} does not match "
            f"--lat {lattice}")
    local_qdp = _slice_qdp_gauge(gauge_qdp, starts, local_shape)
    local_canonical = common.qdp_gauge_to_qcu(local_qdp)
    del gauge_qdp, local_qdp

    stout_dir_ignore = (args.stout_dir_ignore if args.stout_dir_ignore is not None
                        else 4)
    stout_convention = (args.stout_staple_convention
                        if args.stout_staple_convention is not None
                        else "quda")
    stout_record: dict[str, Any] = {
        "nstep": int(args.stout_nstep), "rho": float(args.stout_rho),
        "dir_ignore": int(stout_dir_ignore),
        "staple_convention": str(stout_convention),
        "backend": str(args.stout_backend) if int(args.stout_nstep) > 0 else None,
        "applied": bool(int(args.stout_nstep) > 0),
    }

    if args.source is not None:
        source_path = common.resolve_path(args.source, common.DATA_DIR / args.source)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        global_rhs, source_dataset, source_format = _read_source(
            source_path, lattice)
        source_origin = "file"
        source_sha256 = _sha256_file(source_path)
    else:
        source_path = None
        global_rhs = _generate_global_rhs(lattice, dtype, args.seed)
        source_dataset = "<generated>"
        source_format = "pcg64-normal"
        source_origin = "generated-fixed-seed"
        source_sha256 = _sha256_array(global_rhs)
    local_rhs = _parity_compress(
        _slice_last4(global_rhs, starts, local_shape)).astype(dtype, copy=False)
    del global_rhs

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this benchmark on GPU nodes")
    visible_devices = int(torch.cuda.device_count())
    if local_rank >= visible_devices:
        raise RuntimeError(
            f"MPI local rank {local_rank} has no private CUDA device "
            f"(visible={visible_devices})")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    # ---- stout smearing of the gauge, before any Clover setup --------------
    if args.stout_already_applied:
        stout_record["applied"] = True
        stout_record["preapplied_input"] = True
        print(json.dumps({"rank": rank, "stage": "stout_presmeared",
                          **stout_record}), flush=True)
    elif int(args.stout_nstep) > 0:
        print(json.dumps({"rank": rank, "stage": "stout_start",
                          "nstep": int(args.stout_nstep),
                          "rho": float(args.stout_rho),
                          "dir_ignore": int(stout_dir_ignore),
                          "staple_convention": stout_convention,
                          "backend": args.stout_backend}), flush=True)
        smeared, stout_record = _stout_smear_gauge(
            torch, torch.from_numpy(np.ascontiguousarray(local_canonical)),
            nstep=int(args.stout_nstep), rho=float(args.stout_rho),
            dir_ignore=int(stout_dir_ignore),
            staple_convention=stout_convention, backend=args.stout_backend)
        local_canonical = smeared.detach().cpu().numpy()
        del smeared
        print(json.dumps({"rank": rank, "stage": "stout_done",
                          **stout_record}), flush=True)
    local_gauge = _parity_compress(local_canonical).astype(dtype, copy=False)
    del local_canonical

    from pyqcu.cuda import define, qcu

    libqcu = _libqcu_path()
    if libqcu is None:
        raise RuntimeError("cannot locate libqcu.so for the required SHA256 record")

    data_type = define._LAT_C64_ if args.dtype == "c64" else define._LAT_C128_
    params = _build_params(
        torch, define, local_shape, grid, rank, size, data_type,
        args.max_iter, args.seed)
    argv = _build_argv(torch, define, mass, csw, args.atol, data_type)
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    if tuple(args.boundary_phase) != (1, 1, 1, 1):
        # Slot 100 is copied into every LatticeSet at applyInitQcu; without it
        # the dedicated solver would run the periodic operator while the MG and
        # QUDA sides run the same four-direction phase.
        from pyqcu import tools as _tools
        set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
            _tools.encode_boundary_phase(args.boundary_phase))
    tensor_dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    g = torch.from_numpy(local_gauge).to(
        device=device, dtype=tensor_dtype).contiguous()
    rhs = torch.from_numpy(local_rhs).to(device=device, dtype=g.dtype).contiguous()
    out = torch.empty_like(rhs)
    clover_shape = (4, 3, 4, 3, *local_shape[:3], local_shape[3] // 2)
    ce = torch.empty(clover_shape, dtype=g.dtype, device=device)
    cei = torch.empty_like(ce)
    co = torch.empty_like(ce)
    coi = torch.empty_like(ce)
    del local_gauge, local_rhs

    timings: dict[str, Any] = {}
    print(json.dumps({"rank": rank, "stage": "clover_setup_even"}),
          flush=True)
    timings["clover_setup_even"] = _measure_stage(
        comm=comm, torch=torch, qcu=qcu, define=define, params=params,
        argv=argv, set_ptrs=set_ptrs, device=device,
        plan=define._SET_PLAN2_, parity=0,
        operation=lambda: qcu.applyCloversQcu(ce, cei, g, set_ptrs, params),
        getter=None, max_iter=args.max_iter, warmups=args.warmups,
        repeats=args.repeats)
    print(json.dumps({"rank": rank, "stage": "clover_setup_odd"}),
          flush=True)
    timings["clover_setup_odd"] = _measure_stage(
        comm=comm, torch=torch, qcu=qcu, define=define, params=params,
        argv=argv, set_ptrs=set_ptrs, device=device,
        plan=define._SET_PLAN2_, parity=1,
        operation=lambda: qcu.applyCloversQcu(co, coi, g, set_ptrs, params),
        getter=None, max_iter=args.max_iter, warmups=args.warmups,
        repeats=args.repeats)
    print(json.dumps({"rank": rank, "stage": "clover_bistabcg"}),
          flush=True)
    if args.trace_residual:
        # The native solver prints its ##LOOP/##Residual line with std::cout, so
        # the capture has to happen at the file-descriptor level (see _Tee).
        # The printout is not gated on _VERBOSE_, so no params change is needed.
        with _Tee(sys.stdout) as tee:
            timings["clover_schur_bistabcg_solve"] = _measure_stage(
                comm=comm, torch=torch, qcu=qcu, define=define, params=params,
                argv=argv, set_ptrs=set_ptrs, device=device,
                plan=define._SET_PLAN1_, parity=0,
                operation=lambda: qcu.applyCloverBistabCgQcu(
                    out, rhs, g, ce, co, cei, coi, set_ptrs, params),
                getter=lambda: qcu.getCloverBistabCgIterationsQcu(
                    set_ptrs, params),
                max_iter=args.max_iter, warmups=args.warmups,
                repeats=args.repeats)
        residual_trace = _parse_iteration_residuals(tee.captured)
    else:
        residual_trace = []
        timings["clover_schur_bistabcg_solve"] = _measure_stage(
            comm=comm, torch=torch, qcu=qcu, define=define, params=params,
            argv=argv, set_ptrs=set_ptrs, device=device,
            plan=define._SET_PLAN1_, parity=0,
            operation=lambda: qcu.applyCloverBistabCgQcu(
                out, rhs, g, ce, co, cei, coi, set_ptrs, params),
            getter=lambda: qcu.getCloverBistabCgIterationsQcu(
                set_ptrs, params),
            max_iter=args.max_iter, warmups=args.warmups,
            repeats=args.repeats)
    if args.reuse_runtime:
        print(json.dumps({"rank": rank, "stage": "clover_bistabcg_reused"}),
              flush=True)
        timings["clover_schur_bistabcg_solve_reused"] = _measure_reused_stage(
            comm=comm, torch=torch, qcu=qcu, define=define, params=params,
            argv=argv, set_ptrs=set_ptrs, device=device,
            plan=define._SET_PLAN1_, parity=0,
            operation=lambda: qcu.applyCloverBistabCgQcu(
                out, rhs, g, ce, co, cei, coi, set_ptrs, params),
            getter=lambda: qcu.getCloverBistabCgIterationsQcu(
                set_ptrs, params),
            max_iter=args.max_iter, warmups=args.warmups,
            repeats=args.repeats)

    torch.cuda.synchronize(device)
    print(json.dumps({"rank": rank, "stage": "true_residual_start"}),
          flush=True)
    true_residual = _independent_true_residual(
        solution_eo=out, rhs_eo=rhs, gauge_eo=g,
        clover_even=ce, clover_odd=co, mass=mass, process_grid=grid,
        coordinate=coordinate, comm=comm,
        boundary_phase=tuple(args.boundary_phase))
    print(json.dumps({"rank": rank, "stage": "true_residual_done",
                      "value": true_residual}), flush=True)
    acceptance_target = float(
        args.acceptance_atol if args.acceptance_atol is not None
        else args.atol)
    residual_floor = common.solver_acceptance(acceptance_target, dtype=dtype)
    independent_pass = bool(
        math.isfinite(true_residual) and true_residual <= residual_floor)
    solver_native = _solver_native_summary(
        timings["clover_schur_bistabcg_solve"])
    solver_native_reused = (
        _solver_native_summary(
            timings["clover_schur_bistabcg_solve_reused"])
        if args.reuse_runtime else None)
    native_pass = bool(solver_native["all_samples_converged"])
    reused_pass = (
        bool(solver_native_reused["all_samples_converged"])
        if solver_native_reused is not None else True)
    rank_pass = bool(native_pass and reused_pass and independent_pass)
    solution_output = None
    if args.solution_output:
        solution_output = _write_canonical_solution(
            args.solution_output, out, grid, lattice, comm,
            int(args.boundary_phase[3]))
    rank_payload = {
        "solution_output": solution_output,
        "rank": rank,
        "local_rank": local_rank,
        "grid": list(grid),
        "grid_coordinate": list(coordinate),
        "global_shape": list(lattice),
        "local_shape": list(local_shape),
        "local_starts": list(starts),
        "device": _device_record(torch, device),
        "params": {
            "shape": list(params.shape),
            "dtype": str(params.dtype).replace("torch.", ""),
            "grid": [int(params[index].item()) for index in
                     range(define._GRID_X_, define._GRID_T_ + 1)],
            "node_rank": int(params[define._NODE_RANK_].item()),
            "node_size": int(params[define._NODE_SIZE_].item()),
            "set_index": int(params[define._SET_INDEX_].item()),
        },
        "timings": timings,
        "residual_trace": {
            "enabled": bool(args.trace_residual),
            "source": ("native ##LOOP/##Relative printout; "
                       "||r||/||b|| = sqrt(Relative(norm2))"),
            "records": residual_trace,
            "count": len(residual_trace),
        },
        "solver_native": solver_native,
        "solver_native_reused": solver_native_reused,
        "independent_true_residual": {
            "verified": True,
            "value": float(true_residual),
            "acceptance": float(residual_floor),
            "pass": independent_pass,
            "source": (
                "root-gathered independent PyQCU Wilson-Clover operator "
                "using the existing even/odd Clover terms with I stripped; "
                "value broadcast to every MPI rank"),
            "phase": "after final steady solve; excluded from timing",
        },
        "status": "PASS" if rank_pass else "FAIL",
    }
    print(json.dumps({
        "rank": rank,
        "local_rank": local_rank,
        "grid": list(grid),
        "local_shape": list(local_shape),
        "gpu_uuid": rank_payload["device"]["uuid"],
        "gpu_name": rank_payload["device"]["name"],
        "solver_steady_median_seconds": timings[
            "clover_schur_bistabcg_solve"]["steady"][
                "operation_seconds"]["median"],
        "solver_iterations": solver_native["iterations"],
        "native_converged": solver_native["all_samples_converged"],
        "independent_true_residual": true_residual,
        "independent_pass": independent_pass,
    }, ensure_ascii=False), flush=True)

    gathered = comm.gather(rank_payload, root=0)
    report_status = None
    if rank == 0:
        rank_payloads = sorted(gathered or [], key=lambda item: item["rank"])
        report_status = (
            "PASS" if rank_payloads and all(
                item["status"] == "PASS"
                for item in rank_payloads) else "FAIL")
        solver_medians = [
            item["timings"]["clover_schur_bistabcg_solve"]["steady"][
                "operation_seconds"]["median"]
            for item in rank_payloads
            if item["timings"]["clover_schur_bistabcg_solve"]["steady"][
                "operation_seconds"]["median"] is not None
        ]
        solver_wall = max(solver_medians) if solver_medians else None
        reused_operation_medians = [
            item["timings"]["clover_schur_bistabcg_solve_reused"]["steady"][
                "operation_seconds"]["median"]
            for item in rank_payloads
            if args.reuse_runtime and item["timings"][
                "clover_schur_bistabcg_solve_reused"]["steady"][
                    "operation_seconds"]["median"] is not None
        ]
        reused_amortized_values = [
            item["timings"]["clover_schur_bistabcg_solve_reused"]["reuse"][
                "amortized_lifecycle_seconds"]
            for item in rank_payloads if args.reuse_runtime
        ]
        reused_setup_values = [
            item["timings"]["clover_schur_bistabcg_solve_reused"]["reuse"][
                "setup_seconds"]
            for item in rank_payloads if args.reuse_runtime
        ]
        reused_close_values = [
            item["timings"]["clover_schur_bistabcg_solve_reused"]["reuse"][
                "close_seconds"]
            for item in rank_payloads if args.reuse_runtime
        ]
        reused_operation_wall = (
            max(reused_operation_medians)
            if reused_operation_medians else None)
        reused_amortized_wall = (
            max(reused_amortized_values)
            if reused_amortized_values else None)
        reused_setup_wall = (
            max(reused_setup_values) if reused_setup_values else None)
        reused_close_wall = (
            max(reused_close_values) if reused_close_values else None)
        iteration_values = [
            int(value) for item in rank_payloads
            for value in item["solver_native"]["iterations"]]
        representative_iterations = (
            int(np.median(iteration_values)) if iteration_values else 0)
        gflops = (
            common.estimated_clover_gflops(
                lattice, representative_iterations, solver_wall)
            if solver_wall and representative_iterations > 0 else None)
        libqcu_record = {
            "path": str(libqcu),
            "sha256": _sha256_file(libqcu),
        }
        report = {
            "schema": "pyqcu.qcu.lime_mpi_benchmark.v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": report_status,
            "command": list(sys.argv),
            "inputs": {
                "gauge": {
                    "path": str(gauge_path),
                    "sha256": _sha256_file(gauge_path),
                    "format": gauge_format,
                    "dataset": gauge_dataset,
                    "metadata": metadata,
                },
                "source": {
                    "path": None if source_path is None else str(source_path),
                    "sha256": source_sha256,
                    "origin": source_origin,
                    "format": source_format,
                    "dataset": source_dataset,
                    "seed": int(args.seed),
                },
            },
            "physics": {
                "lattice": list(lattice),
                "mass": mass,
                "mass_source": mass_source,
                "kappa": 1.0 / (2.0 * mass + 8.0),
                "csw": csw,
                "csw_source": csw_source,
                "gauge_csw": gauge_csw,
                "atol": float(args.atol),
                "acceptance_atol": acceptance_target,
                "max_iter": int(args.max_iter),
                "dtype": args.dtype,
                "boundary_phase": list(args.boundary_phase),
                "stout": stout_record,
                "operator": {
                    "pyqcu": "clover_schur_bistabcg_solve "
                              "(even-odd Schur complement "
                              "A_oo - kappa^2 D_oe A_ee^-1 D_eo)",
                    "quda": "QUDA_DIRECT_PC_SOLVE (even-odd Schur complement)",
                    "both_schur": True,
                    "note": "Both sides solve the same odd-site Schur "
                            "complement, so iteration counts are directly "
                            "comparable.",
                },
            },
            "execution": {
                "mpi_size": size,
                "grid": list(grid),
                "mixed_precision": os.environ.get(
                    "PYQCU_CLOVER_BISTABCG_MIXED", "0") not in ("", "0"),
                "warmups": int(args.warmups),
                "repeats": int(args.repeats),
                "initial_guess": {
                    "use_init_guess": False,
                    "params_index": define._MG_USE_INIT_GUESS_,
                    "params_value": int(
                        define._MG_USE_INIT_GUESS_ in params and
                        params[define._MG_USE_INIT_GUESS_] == 1),
                },
                "device_policy": "PYQCU_MPI_DEVICE_ID=<MPI shared-memory local rank>",
                "mpi_device_aware": os.environ.get(
                    "PYQCU_MPI_DEVICE_AWARE", "auto"),
                "libqcu": libqcu_record,
            },
            "strong_scaling": {
                "global_sites": int(np.prod(lattice, dtype=np.int64)),
                "solver_steady_operation_seconds_max_rank": solver_wall,
                "solver_reused_steady_operation_seconds_max_rank": (
                    reused_operation_wall),
                "solver_reused_amortized_lifecycle_seconds_max_rank": (
                    reused_amortized_wall),
                "solver_iterations_median": representative_iterations,
                "estimated_gflops": gflops,
                "baseline": None,
                "note": (
                    "Compare separate --grid/MPI-size runs with identical gauge, "
                    "RHS seed, mass, csw, dtype and solver controls"),
            },
            "reuse_runtime": {
                "enabled": bool(args.reuse_runtime),
                "setup_seconds_max_rank": reused_setup_wall,
                "close_seconds_max_rank": reused_close_wall,
                "steady_operation_seconds_max_rank": reused_operation_wall,
                "amortized_lifecycle_seconds_max_rank": reused_amortized_wall,
                "amortization_scope": (
                    "setup + cold + warmups + steady operations + close, "
                    "divided by all solves in the persistent session"),
            },
            "ranks": rank_payloads,
            "warnings": warnings,
            "limitations": [
                "Native convergence is conservatively inferred from iterations < max_iter.",
                "Cold is the first call within each stage; only even Clover setup is process-cold.",
                "estimated_gflops is a documented operation-count model, not a hardware counter.",
            ],
        }
        report_path = (
            REPO / "logs" / "qcu" /
            f"benchmark_qcu_lime_mpi_{size}rank.json"
            if args.report is None else Path(args.report).expanduser())
        common.write_json(report_path, report)
        print(json.dumps({
            "status": report_status,
            "report": str(report_path),
            "mpi_size": size,
            "solver_steady_operation_seconds_max_rank": solver_wall,
            "solver_reused_steady_operation_seconds_max_rank": (
                reused_operation_wall),
            "solver_reused_amortized_lifecycle_seconds_max_rank": (
                reused_amortized_wall),
            "estimated_gflops": None if gflops is None else gflops["estimated_gflops"],
            "independent_true_residual_verified": all(
                item["independent_true_residual"]["verified"]
                for item in rank_payloads),
            "independent_true_residual_max": max(
                item["independent_true_residual"]["value"]
                for item in rank_payloads),
            "independent_true_residual_pass": all(
                item["independent_true_residual"]["pass"]
                for item in rank_payloads),
        }, ensure_ascii=False), flush=True)

    final_status = comm.bcast(report_status, root=0)
    return 0 if final_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
