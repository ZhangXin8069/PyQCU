#!/usr/bin/env python3
"""Minimal KUPL Clover multigrid example with Galerkin verification.

WARNING (2026-12-17): never judge MG speedup from mismatched configuration or a
contended shared node.  A valid L24 production comparison must match input
(gauge/source), grid/mg-grid/dof/outer/mu-pre/mu-post/mixed-coarse/fine64/atol,
kernel build SHA and report fields; see ``docs/kupl_kunpeng_guide.md`` §12.4
and ``logs/nsls-v20261217.txt`` §8.  ``--grid 4 4 1 1`` requires
``--mg-grid 2 2 2 2``; 16-rank ``--mg-grid 4 4 4 4`` requires ``--grid 2 2 2 2``.
Validated production recipe (2026-12-18, NSLS): stout1 gauge + random seed42,
grid 2 2 2 2, mg-grid 4 4 4 4, dof 12 20, nv-iters 3, nv-tol 0.05,
``--outer default --mu-pre 0 --mu-post 6 --coarse-tol-factor 1e9 --mixed-coarse
--restart 5 --skip-export-galerkin``, ``PYQCU_MG_FINE64=1``, preferred+HUGEPAGE=1
(MG peak 6.97 GiB/rank > 4 GiB HBM domain): build 412.912 s, solve 12.6279 s
(6.571e-10 PASS), 4.050x vs mixed BiCGStab and 4.777x vs full c128.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Near-null vector inverse-iteration tolerance (the QUDA setup_tol analogue).
# main() overrides it from --nv-tol; the module default keeps library users
# on the historical 1e-2 behaviour.
NV_TOL_DEFAULT = 1.0e-2

from pyqcu.tools._legacy_mg_cache import (
    LEGACY_MG_ASSET_COARSE_AXES,
    LEGACY_MG_ASSET_NAMES,
    build_legacy_mg_ranked_cache_manifest,
    file_sha256,
    is_legacy_mg_ranked_cache,
    legacy_mg_cache_identity,
    legacy_mg_cache_shapes,
    legacy_mg_local_shapes,
    load_legacy_mg_cache_patch,
    load_legacy_mg_cache_slab,
    logical_array_sha256,
    null_vector_builder,
    read_legacy_mg_ranked_manifest,
    save_legacy_mg_cache,
    validate_legacy_mg_cache,
    write_legacy_mg_assets,
    write_legacy_mg_rank_slice,
    write_legacy_mg_ranked_cache,
)

try:
    from mpi4py import MPI
except ImportError:  # pragma: no cover - KUPL itself requires MPI.
    MPI = None

try:
    from ._common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_BLOCK, DEFAULT_MASS,
                          acceptance_relaxed, convergence_status, json_safe,
                          qcu_fermion_to_kupl, qcu_gauge_to_kupl,
                          read_h5_metadata, resolve_csw, resolve_path,
                          solver_acceptance, write_json)
    from ._layouts import qcu_gauge_to_kupl as gauge_to_parity
    from ._layouts import qdp_gauge_to_qcu
    from .kupl_bistabcg import (NumpyTensor, PLAN_CLOVER, PLAN_SOLVER,
                                PARITY, SET_PLAN, cpu_memory_snapshot,
                                kupl_backend, load_gauge, load_source,
                                make_params, prebind_kupl_inputs,
                                relative_full_residual)
    from .kupl_residual import (distributed_relative_residual,
                                publish_solution)
except ImportError:
    from _common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_BLOCK, DEFAULT_MASS,
                         acceptance_relaxed, convergence_status, json_safe,
                         qcu_fermion_to_kupl, qcu_gauge_to_kupl,
                         read_h5_metadata, resolve_csw, resolve_path,
                         solver_acceptance, write_json)
    from _layouts import qcu_gauge_to_kupl as gauge_to_parity
    from _layouts import qdp_gauge_to_qcu
    from kupl_bistabcg import (NumpyTensor, PLAN_CLOVER, PLAN_SOLVER,
                               PARITY, SET_PLAN, cpu_memory_snapshot,
                               kupl_backend, load_gauge, load_source,
                               make_params, prebind_kupl_inputs,
                               relative_full_residual)
    from kupl_residual import (distributed_relative_residual,
                               publish_solution)

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


MG_NUM_LEVEL, MG_LEVEL_INDEX = 17, 18
MG_LEVEL_BASE, MG_LEVEL_STRIDE = 19, 8
MG_LEVEL_MAX_ITER = 5
MG_LEVEL_DATA_TYPE = 6
MG_LEVEL_NUM_RESTART = 7
MG_USE_DEFLATE = 55
# CUDA's outer-solver mode word.  KUPL Legacy-MG implements TWO outer solvers:
# right-preconditioned FGMRES(10) with MR smoothing (`fgmres_solve`) and the
# communication-avoiding block GCR (`ca_gcr_solve`, ported from CUDA's
# run_ca_gcr).  It accepts _MG_MODE_FGMRES_(1), _MG_MODE_MR_SMOOTHER_(2) and
# _MG_MODE_CA_GCR_(8) and rejects every other bit
# (kMgKuplAcceptedModeBits in cpp/kupl/qcu/include/kupl/mg_arithmetic.hpp).
# This entry can therefore issue the same CUDA arms the GPU runs, which is what
# makes a fine-only x MG x outer ablation comparable across backends.
MG_USE_OUTER_MODE = 54
# params[57]: warm start from the caller-prefilled fermion_out (same slot and
# semantics as the CUDA worker's --init-guess / _MG_USE_INIT_GUESS_)
MG_USE_INIT_GUESS = 57
MG_MODE_FGMRES = 1
MG_MODE_MR_SMOOTHER = 2
MG_MODE_CHEBYSHEV = 4
MG_MODE_CA_GCR = 8
MG_MODE_BICGSTABL = 128
# Block size of the CA-GCR outer solver; kMgCaGcrBlockDim in
# cpp/kupl/qcu/include/kupl/mg_arithmetic.hpp.  The report names the arm it ran.
MG_CA_GCR_BLOCK_DIM = 4
SET_PTRS_COARSE_BASE = 30
SET_PTRS_LEGACY_LAYOUT = 99
LEGACY_LAYOUT_ODD_SCHUR = 1
ARGV_MG_LEVEL_BASE = 3
DATA_TYPE = 14


def _environment_enabled(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value != "" and value.lower() not in {
        "0", "false", "no", "off"}


def _hdf5_mpio_read_enabled(comm) -> bool:
    """Return a uniform opt-in decision for collective HDF5 input reads."""
    requested = int(_environment_enabled("KUPL_HDF5_MPIO_READ"))
    if comm is None:
        return bool(requested)
    votes = comm.allgather(requested)
    if len(set(votes)) != 1:
        raise RuntimeError(
            "KUPL_HDF5_MPIO_READ must be identical on every MPI rank")
    if not requested:
        return False
    import h5py

    supported = int(bool(h5py.get_config().mpi))
    support = comm.allgather(supported)
    if not all(support):
        raise RuntimeError(
            "KUPL_HDF5_MPIO_READ=1 requires h5py built with MPI support")
    return True


def resolve_legacy_layout(requested: str, use_coarse_assets: bool,
                          null_vectors: tuple[np.ndarray, ...],
                          local_lattice: tuple[int, int, int, int]) -> int:
    """Resolve the KUPL Legacy fine layout from the loaded cache geometry."""
    if not use_coarse_assets or not null_vectors:
        if requested == "odd-schur":
            raise ValueError(
                "odd-schur layout requires a compatible coarse cache")
        return 0
    shape = null_vectors[0].shape
    cached_time = int(shape[-2]) * int(shape[-1])
    inferred = "full-site" if cached_time == int(local_lattice[3]) else (
        "odd-schur" if cached_time == int(local_lattice[3]) // 2 else None)
    if inferred is None:
        raise ValueError(
            f"coarse cache time span {cached_time} matches neither full-site "
            f"{local_lattice[3]} nor odd-Schur {local_lattice[3] // 2}")
    if requested != "auto" and requested != inferred:
        raise ValueError(
            f"coarse cache layout is {inferred}, but --legacy-layout="
            f"{requested}")
    return LEGACY_LAYOUT_ODD_SCHUR if inferred == "odd-schur" else 0


def inspect_cache_layout(path: Path, lattice: tuple[int, int, int, int],
                         mg_grid: list[int], process_grid: list[int],
                         local_starts: tuple[int, int, int, int],
                         requested: str) -> tuple[str, tuple[int, int, int, int],
                                                   tuple[int, int, int, int]]:
    """Return inferred cache layout and its rank-local coarse slab geometry."""
    import h5py

    if any(int(value) < 1 for value in mg_grid):
        raise ValueError(f"--mg-grid {tuple(mg_grid)} must be positive")
    if is_legacy_mg_ranked_cache(path):
        manifest = read_legacy_mg_ranked_manifest(path)
        declared = manifest["global_shapes"].get("lonv")
        if declared is None or len(declared) != 10:
            raise ValueError(
                f"multi-rank coarse cache {path} has no valid lonv geometry")
        shape = tuple(int(value) for value in declared)
    else:
        with h5py.File(path, "r") as handle:
            if "lonv" not in handle or handle["lonv"].ndim != 10:
                raise ValueError(f"coarse cache {path} has no valid lonv dataset")
            shape = tuple(int(value) for value in handle["lonv"].shape)
    global_time = shape[-2] * shape[-1]
    inferred = (
        "full-site" if global_time == lattice[3] else
        "odd-schur" if global_time == lattice[3] // 2 else None)
    if inferred is None:
        raise ValueError(
            f"coarse cache time span {global_time} matches neither full-site "
            f"{lattice[3]} nor odd-Schur {lattice[3] // 2}")
    if requested != "auto" and requested != inferred:
        raise ValueError(
            f"coarse cache layout is {inferred}, but --legacy-layout={requested}")
    global_coarse_time = global_time // int(mg_grid[3])
    if global_coarse_time % int(process_grid[3]):
        raise ValueError("coarse cache time extent is not divisible by grid_t")
    local_coarse = (
        lattice[0] // process_grid[0] // mg_grid[0],
        lattice[1] // process_grid[1] // mg_grid[1],
        lattice[2] // process_grid[2] // mg_grid[2],
        global_coarse_time // process_grid[3],
    )
    if any(int(extent) < 1 for extent in local_coarse):
        raise ValueError(
            f"coarse lattice {local_coarse} has a zero extent; reduce "
            f"--mg-grid {tuple(mg_grid)} for the {tuple(process_grid)} grid")
    coarse_starts = (
        local_starts[0] // mg_grid[0],
        local_starts[1] // mg_grid[1],
        local_starts[2] // mg_grid[2],
        (local_starts[3] // (2 if inferred == "odd-schur" else 1)) // mg_grid[3],
    )
    return inferred, local_coarse, coarse_starts


def configure_mg(params: np.ndarray, argv: np.ndarray, set_ptrs: np.ndarray,
                 levels: int, atol: float, restart: int,
                 coarse_max_iter: int,
                 coarse_tol_factor: float, deflate: bool,
                 null_vectors: list[Any], hop_nn: list[Any],
                 hop_diag: list[Any], sitting: list[Any]) -> None:
    # The Legacy-MG has ONE outer solver: right-preconditioned FGMRES(m=10)
    # whose M^-1 is nu_pre MR steps, one coarse cycle and the prolongation with
    # weight 1 (no post-smoothing).  There is no additive in-loop corrector and
    # no correction cadence any more, so `restart` here is only the COARSE
    # level's BiCGStab restart length - and, because it is the slot the backend
    # gates on, a non-zero value is what enables the hierarchy at all.
    # Historical measurements that report `accepted_corrections=N` on the
    # MG_LEVEL_ITERS line came from a different solver: that token now counts
    # preconditioner applications.
    params[MG_NUM_LEVEL] = levels
    params[MG_USE_DEFLATE] = int(deflate)
    for level in range(1, levels):
        block = null_vectors[level - 1].shape
        base = MG_LEVEL_BASE + (level - 1) * MG_LEVEL_STRIDE
        params[base] = int(block[0])
        params[base + 1] = int(block[2])
        params[base + 2] = int(block[4])
        params[base + 3] = int(block[6])
        params[base + 4] = int(block[8])
        params[base + MG_LEVEL_MAX_ITER] = int(coarse_max_iter)
        params[base + MG_LEVEL_DATA_TYPE] = int(params[DATA_TYPE])
        params[base + MG_LEVEL_NUM_RESTART] = int(restart)
        argv[ARGV_MG_LEVEL_BASE + level - 1] = float(
            atol * coarse_tol_factor * (3 ** (level - 1)))
        slot = SET_PTRS_COARSE_BASE + 4 * (level - 1)
        set_ptrs[slot] = int(np.ascontiguousarray(null_vectors[level - 1]).ctypes.data)
        set_ptrs[slot + 1] = int(np.ascontiguousarray(hop_nn[level - 1]).ctypes.data)
        set_ptrs[slot + 2] = int(np.ascontiguousarray(hop_diag[level - 1]).ctypes.data)
        set_ptrs[slot + 3] = int(np.ascontiguousarray(sitting[level - 1]).ctypes.data)


def mg_coarse_geometry(
        local_lattice: tuple[int, int, int, int],
        mg_grid: list[int] | tuple[int, ...]) -> tuple[int, int, int, int]:
    """Validate the odd-Schur MG block grid and return the coarse lattice."""
    if any(int(value) < 1 for value in mg_grid):
        raise ValueError(f"--mg-grid {tuple(mg_grid)} must be positive")
    fine_odd = (
        int(local_lattice[0]), int(local_lattice[1]), int(local_lattice[2]),
        int(local_lattice[3]) // 2)
    coarse = tuple(
        fine_odd[axis] // int(mg_grid[axis]) for axis in range(4))
    if (any(fine_odd[axis] % int(mg_grid[axis]) for axis in range(4)) or
            any(extent < 1 for extent in coarse)):
        raise ValueError(
            f"local lattice {tuple(local_lattice)} has odd-Schur fine extent "
            f"{fine_odd} (coarse {coarse}), which is not compatible with "
            f"--mg-grid {tuple(mg_grid)}; every coarse extent must be at "
            "least 1 and divide evenly. Reduce --mg-grid (use 1 on t for "
            "t-only rank grids) or use a different --grid.")
    return coarse


def _coarse_step(mg_grid, axis: int) -> int:
    """Fine-to-cache coarse stride of one axis (odd-Schur time halves)."""
    return int(mg_grid[axis]) * (2 if axis == 3 else 1)


def _patch_axis(global_extent: int, local_extent: int, coordinate: int,
                block: int, axis: int = 0) -> tuple[int, int, int]:
    """Return ``(start, extent, center)`` of a rank-local overlap patch.

    The clipped serial stencil evaluates the second dslash only on the
    center-block support window ``[center-2, center+block+2)``; the second
    dslash itself reads one more fine site, so one coarse block of halo
    per side is sufficient for block >= 2 on spatial axes.  The parity-
    compressed time axis keeps the historical two-block halo (one full-time
    coarse step 2*block), and block < 2 keeps two blocks because the support
    radius is two fine sites.  When the halo does not fit, the patch falls
    back to the whole global axis (only possible when the block grid divides
    it).
    """
    if int(block) >= 2 and int(axis) != 3:
        halo = int(block)
    else:
        halo = 2 * int(block)
    desired = int(local_extent) + 2 * halo
    if desired <= int(global_extent):
        start = (int(coordinate) * int(local_extent) - halo) % int(global_extent)
        return int(start), int(desired), int(halo)
    if int(global_extent) % int(block) == 0:
        return 0, int(global_extent), int(coordinate) * int(local_extent)
    raise ValueError(
        f"cannot build an aligned overlap patch for global={global_extent} "
        f"local={local_extent} block={block}")


def _boundary_sign_positions(
        patch_starts: Sequence[int],
        patch_extent: Sequence[int],
        lattice: Sequence[int],
        phase: Sequence[int]) -> tuple[int, ...]:
    """Patch-local hop-sign positions for the tagged stencil build.

    Mirrors ``pyqcu/testing/simple/mpi/_distributed_mg_cache.py``: for each
    direction ``(back, forward)`` site coordinates at which the hop sign
    applies, or ``(-1, -1)`` when the direction is untwisted or the patch does
    not contain the global boundary link.  A cyclic overlap patch can hold the
    twisted global boundary in its interior, where the patch wrap itself is
    untwisted, so the phase must be applied at these sites.
    """
    positions: list[int] = []
    for axis in range(4):
        extent = int(patch_extent[axis])
        if int(phase[axis]) == 1:
            positions.extend((-1, -1))
            continue
        index = ((int(lattice[axis]) - 1 - int(patch_starts[axis]))
                 % int(lattice[axis]))
        if index < extent:
            positions.extend(((index + 1) % extent, index))
        else:
            positions.extend((-1, -1))
    return tuple(positions)


def _periodic_window(array: np.ndarray, starts, extents,
                     axes) -> np.ndarray:
    """Cut a periodically wrapped window over the listed axes."""
    value = np.asarray(array)
    for axis, extent, start in zip(axes, extents, starts):
        size = int(value.shape[axis])
        indices = (int(start) + np.arange(int(extent))) % size
        value = np.take(value, indices, axis=axis)
    return np.ascontiguousarray(value)


def _slice_asset(asset: np.ndarray, name: str, starts, extents) -> np.ndarray:
    """Cut one rank-local coarse window out of a coarse-block tensor."""
    value = np.asarray(asset)
    selection = [slice(None)] * value.ndim
    for axis, storage_axis in enumerate(LEGACY_MG_ASSET_COARSE_AXES[name]):
        selection[storage_axis] = slice(
            int(starts[axis]), int(starts[axis] + extents[axis]))
    return np.ascontiguousarray(value[tuple(selection)])


def ranked_coarse_geometry(
        lattice: tuple[int, int, int, int],
        local_lattice: tuple[int, int, int, int],
        coordinate: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        mg_grid: list[int] | tuple[int, ...],
        dof: list[int] | tuple[int, ...],
        ) -> dict[str, Any]:
    """Plan one rank's local coarse slice and its overlap patch.

    The returned geometry is the single source of truth for the multi-rank
    writer: ``local_coarse``/``coarse_starts`` describe the hyperslab this rank
    publishes, while ``patch_*`` describes the periodic gauge/lonv window the
    local stencil build consumes before the slice is cut.
    """
    mg = [int(value) for value in mg_grid]
    if any(value < 1 for value in mg):
        raise ValueError(f"--mg-grid {tuple(mg)} must be positive")
    fine_odd = (
        int(lattice[0]), int(lattice[1]), int(lattice[2]), int(lattice[3]) // 2)
    local_odd = (
        int(local_lattice[0]), int(local_lattice[1]), int(local_lattice[2]),
        int(local_lattice[3]) // 2)
    for axis in range(4):
        if local_odd[axis] % mg[axis]:
            raise ValueError(
                f"local odd extent {local_odd[axis]} is not divisible by "
                f"--mg-grid {mg[axis]} on axis {axis}")
    coarse = tuple(fine_odd[axis] // mg[axis] for axis in range(4))
    local_coarse = tuple(local_odd[axis] // mg[axis] for axis in range(4))
    if any(local_coarse[axis] * int(grid[axis]) != coarse[axis]
           for axis in range(4)):
        raise ValueError(
            f"local coarse slab {local_coarse} with process grid "
            f"{tuple(grid)} does not tile {coarse}")
    coarse_starts = tuple(
        int(coordinate[axis]) * local_coarse[axis] for axis in range(4))
    spec = [
        _patch_axis(int(lattice[axis]), int(local_lattice[axis]),
                    int(coordinate[axis]), mg[axis], axis=axis)
        for axis in range(4)
    ]
    patch_starts = tuple(item[0] for item in spec)
    patch_extent = tuple(item[1] for item in spec)
    patch_center = tuple(item[2] for item in spec)
    steps = tuple(_coarse_step(mg, axis) for axis in range(4))
    for axis in range(4):
        for value, label in ((patch_starts[axis], "start"),
                             (patch_extent[axis], "extent"),
                             (patch_center[axis], "center")):
            if value % steps[axis]:
                raise ValueError(
                    f"overlap patch {label} {value} on axis {axis} is not a "
                    f"multiple of the coarse step {steps[axis]}")
    patch_coarse_starts = tuple(
        patch_starts[axis] // steps[axis] for axis in range(4))
    patch_coarse_extent = tuple(
        patch_extent[axis] // steps[axis] for axis in range(4))
    patch_coarse_center = tuple(
        patch_center[axis] // steps[axis] for axis in range(4))
    for axis in range(4):
        if patch_coarse_center[axis] + local_coarse[axis] > \
                patch_coarse_extent[axis]:
            raise ValueError(
                f"local coarse slab {local_coarse} does not fit the patch "
                f"{patch_coarse_extent} at {patch_coarse_center}")
        if coarse_starts[axis] + local_coarse[axis] > coarse[axis]:
            raise ValueError(
                f"local coarse slab {coarse_starts}+{local_coarse} exceeds "
                f"the global coarse box {coarse}")
    shapes = legacy_mg_cache_shapes(lattice, mg, tuple(int(v) for v in dof))
    return {
        "fine_odd": fine_odd,
        "local_odd": local_odd,
        "coarse": coarse,
        "local_coarse": local_coarse,
        "coarse_starts": coarse_starts,
        "patch_starts": patch_starts,
        "patch_extent": patch_extent,
        "patch_center": patch_center,
        "patch_coarse_starts": patch_coarse_starts,
        "patch_coarse_extent": patch_coarse_extent,
        "patch_coarse_center": patch_coarse_center,
        "global_shapes": shapes,
        "local_shapes": legacy_mg_local_shapes(shapes, local_coarse),
    }


def _periodic_indices(start: int, extent: int, size: int) -> np.ndarray:
    """Index vector of a cyclically wrapped window of one axis."""
    if extent <= 0 or size <= 0 or extent > size:
        raise ValueError(
            f"invalid periodic window start={start} extent={extent} size={size}")
    return (int(start) + np.arange(int(extent))) % int(size)


def _hdf5_gauge_patch(
        path: Path,
        starts: tuple[int, int, int, int],
        extent: tuple[int, int, int, int],
        dtype: np.dtype) -> np.ndarray:
    """Read one periodic QCU gauge patch straight from the global HDF5 file.

    Only the patch window is touched: every wrapped axis is read through a
    sorted-unique selection (a wrapped window is one or two contiguous runs) and
    re-ordered back to the requested index vector, so the read never gathers the
    whole global gauge.
    """
    import h5py

    def sorted_axis(source: Any, values: np.ndarray, axis: int) -> np.ndarray:
        ordered = np.unique(values)
        selection = [slice(None)] * source.ndim
        selection[axis] = ordered
        selected = source[tuple(selection)]
        return np.take(selected, np.searchsorted(ordered, values), axis=axis)

    with h5py.File(path, "r") as handle:
        dataset = handle["data"]
        if dataset.ndim != 7:
            raise ValueError(f"unsupported gauge HDF5 shape {dataset.shape}")
        if tuple(dataset.shape[:3]) == (3, 3, 4):
            storage_axes = (3, 4, 5, 6)
            qdp_layout = False
            sizes = tuple(int(value) for value in dataset.shape[3:])
        elif int(dataset.shape[0]) == 4 and tuple(dataset.shape[-2:]) == (3, 3):
            # QDP ``[dir, t, z, y, x, color, color]``; lattice order is x,y,z,t.
            storage_axes = (4, 3, 2, 1)
            qdp_layout = True
            sizes = tuple(
                int(value) for value in
                (dataset.shape[4], dataset.shape[3], dataset.shape[2],
                 dataset.shape[1]))
        else:
            raise ValueError(f"unsupported gauge HDF5 shape {dataset.shape}")
        value = dataset
        for axis, window_start, window_extent, size in zip(
                storage_axes, starts, extent, sizes):
            indices = _periodic_indices(window_start, window_extent, size)
            value = sorted_axis(value, indices, axis)
    if qdp_layout:
        value = qdp_gauge_to_qcu(value)
    return np.ascontiguousarray(value, dtype=dtype)


def _gathered_gauge_patch(
        gauge_local: np.ndarray,
        lattice: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        starts: tuple[int, int, int, int],
        extent: tuple[int, int, int, int],
        dtype: np.dtype,
        comm) -> np.ndarray:
    """Assemble the global gauge from the rank slabs, then cut the patch.

    This is the fallback for input that is neither a single global HDF5 file nor
    already resident (e.g. ``--gauge-slab-dir`` without ``--gauge``).  It costs
    one global gauge per rank, so the caller is told to pass ``--gauge`` when the
    box is large.
    """
    local = np.ascontiguousarray(gauge_local)
    if comm is None:
        global_gauge = local
    else:
        pieces = comm.allgather(local)
        global_gauge = np.empty((local.shape[0], local.shape[1], local.shape[2],
                                 *lattice), dtype=local.dtype)
        for source, value in enumerate(pieces):
            source_coordinate = np.unravel_index(
                source, tuple(int(item) for item in grid), order="C")
            selection = [slice(None)] * 3 + [
                slice(int(source_coordinate[axis]) * int(lattice[axis])
                      // int(grid[axis]),
                      (int(source_coordinate[axis]) + 1) * int(lattice[axis])
                      // int(grid[axis]))
                for axis in range(4)
            ]
            global_gauge[tuple(selection)] = value
        del pieces
    return _periodic_window(global_gauge, starts, extent, axes=(3, 4, 5, 6))


def read_gauge_patch(
        path: Path | None,
        gauge_full: np.ndarray | None,
        gauge_local: np.ndarray,
        lattice: tuple[int, int, int, int],
        grid: tuple[int, int, int, int],
        starts: tuple[int, int, int, int],
        extent: tuple[int, int, int, int],
        dtype: np.dtype,
        comm) -> np.ndarray:
    """Return the periodic QCU gauge patch ``[3, 3, 4, *extent]`` of one rank.

    The patch must be cut from the *global* gauge: wrapping a rank-local slab on
    its own extent would tile the local data instead of continuing into the
    neighbouring ranks, which is exactly the class of error the overlap-patch
    builder replaces.  A single global HDF5 file is read in place, an
    already-loaded global array is windowed in memory, and the slab-directory
    case falls back to a global gather.
    """
    if gauge_full is not None:
        return _periodic_window(gauge_full, starts, extent, axes=(3, 4, 5, 6))
    if path is not None and Path(path).suffix.lower() in (".h5", ".hdf5"):
        return _hdf5_gauge_patch(Path(path), starts, extent, dtype)
    return _gathered_gauge_patch(
        gauge_local, lattice, grid, starts, extent, dtype, comm)


def read_periodic_coarse_asset(
        cache_path: Path, name: str, dtype: np.dtype,
        starts: tuple[int, int, int, int],
        extents: tuple[int, int, int, int],
        global_coarse: tuple[int, int, int, int],
        global_shapes, *,
        allow_incomplete: bool = True) -> np.ndarray:
    """Read a periodically wrapped coarse window from a ranked cache.

    Thin wrapper over :func:`pyqcu.tools._legacy_mg_cache.load_legacy_mg_cache_patch`
    kept for the synthetic ranked-cache regression, which pins the wrapped read
    independently of the C++ builder.
    """
    return load_legacy_mg_cache_patch(
        cache_path, name, dtype, starts=starts, extents=extents,
        global_coarse=global_coarse, global_shapes=global_shapes,
        allow_incomplete=allow_incomplete)


def build_local_null_vectors(wrapped, params: np.ndarray, argv: np.ndarray,
                             set_ptrs: np.ndarray, local_lattice, mg_grid,
                             dof: list[int], nv_iters: int, seed: int,
                             dtype: np.dtype) -> tuple[np.ndarray, float]:
    """Build this rank's null-vector slab with the collective KUPL builder.

    ``params`` must already carry the process grid/rank/size, so the C++
    inverse iteration performs its halo exchange and global reductions exactly
    like a serial global build of the same geometry.
    """
    from pyqcu.kupl import qcu

    fine_odd = (
        int(local_lattice[0]), int(local_lattice[1]), int(local_lattice[2]),
        int(local_lattice[3]) // 2)
    mg = [int(value) for value in mg_grid]
    coarse = tuple(fine_odd[axis] // mg[axis] for axis in range(4))
    E, e = int(dof[1]), 12
    null_shape = (
        E, e, coarse[0], mg[0], coarse[1], mg[1], coarse[2], mg[2],
        coarse[3], mg[3])
    null_vectors = np.empty(null_shape, dtype=dtype)
    null_arg = NumpyTensor(null_vectors)
    params_arg = NumpyTensor(params)
    argv_arg = NumpyTensor(argv)
    set_ptrs_arg = NumpyTensor(set_ptrs)
    started = time.perf_counter()
    qcu.applyInitQcu(set_ptrs_arg, params_arg, argv_arg)
    try:
        params[PARITY] = 1
        params[SET_PLAN] = PLAN_SOLVER
        status = qcu.applyMultigridBuildNullVectorsQcu(
            null_arg, wrapped["gauge"], wrapped["even"], wrapped["odd"],
            wrapped["even_inv"], wrapped["odd_inv"], set_ptrs_arg, params_arg,
            E, e, *fine_odd, *coarse, max(1, int(nv_iters)), int(seed),
            NV_TOL_DEFAULT)
    finally:
        qcu.applyEndQcu(set_ptrs_arg, params_arg)
    seconds = time.perf_counter() - started
    if int(status) != 0:
        raise RuntimeError(f"KUPL null-vector setup failed: {status}")
    return null_vectors, seconds


def export_ranked_coarse_cache(
        cache_path: Path, *, wrapped, params: np.ndarray, argv: np.ndarray,
        set_ptrs: np.ndarray, gauge_local: np.ndarray, dtype: np.dtype,
        lattice: tuple[int, int, int, int],
        local_lattice: tuple[int, int, int, int],
        coordinate: tuple[int, int, int, int],
        grid: tuple[int, int, int, int], rank: int, size: int, comm,
        mg_grid: list[int], dof: list[int], nv_iters: int, seed: int,
        mass: float, kappa: float, csw: float, identity: dict[str, Any],
        mg_config: dict[str, Any], metadata: dict[str, Any],
        batch_size: int, source_digest: str | None = None,
        verbose: bool = False, gauge_path: Path | None = None,
        gauge_full: np.ndarray | None = None,
        reuse_lonv: Path | None = None,
        patch_galerkin: bool = True
) -> tuple[tuple[Any, ...], dict[str, Any], dict]:
    """Build and publish one rank's Legacy-MG coarse slice from a patch.

    This is the CUDA-QCU ``_distributed_mg_cache`` algorithm on the KUPL
    backend.  Every rank cuts a **periodic overlap patch** -- its own fine
    extent plus one coarse-block halo per spatial axis when the clipped
    serial stencil support allows it (block factor >= 2; two blocks otherwise
    and on the parity-compressed time axis) -- runs the verified *single-rank*
    C++ 33-stencil builder on that patch through a serial-local ``1x1x1x1``
    LatticeSet (grid ``1,1,1,1``, node rank 0, node size 1), keeps only the
    **center** coarse block of the patch result, and publishes its own
    hyperslab.  No distributed stencil halo/ownership path is involved: the
    patch is an independent serial geometry, so the operator it produces is the
    already validated single-rank operator.

    The patch is cut from the *global* gauge (``gauge_path``/``gauge_full``) and
    from the published global null vectors; ``reuse_lonv`` reuses an existing
    cache's null vectors (the CUDA ``--reuse-lonv`` option) so a reference
    stencil can be reproduced bit for bit.  Rank zero commits the manifest, so a
    half-written cache is never reported as ``PASS``.
    """
    geometry = ranked_coarse_geometry(
        lattice, local_lattice, coordinate, grid, mg_grid, dof)
    shapes = geometry["global_shapes"]
    local_coarse = geometry["local_coarse"]
    timings: dict[str, float] = {
        "null_vector_seconds": 0.0,
        "lonv_publish_seconds": 0.0,
        "lonv_patch_seconds": 0.0,
        "gauge_patch_seconds": 0.0,
        "stencil_seconds": 0.0,
        "asset_write_seconds": 0.0,
        "manifest_seconds": 0.0,
    }
    started = time.perf_counter()
    if reuse_lonv is None:
        null_vectors, timings["null_vector_seconds"] = build_local_null_vectors(
            wrapped, params, argv, set_ptrs, local_lattice, mg_grid, dof,
            nv_iters, seed, dtype)
        lonv_source = "distributed-null-vector"
    else:
        null_vectors = np.ascontiguousarray(
            load_legacy_mg_cache_slab(
                Path(reuse_lonv), dtype, starts=geometry["coarse_starts"],
                local_shape=local_coarse, names=("lonv",))["lonv"], dtype=dtype)
        expected = tuple(
            int(value) for value in geometry["local_shapes"]["lonv"])
        if tuple(int(value) for value in null_vectors.shape) != expected:
            raise ValueError(
                f"reused lonv slab {tuple(null_vectors.shape)} != {expected}")
        lonv_source = str(reuse_lonv)
        if verbose:
            print(
                f"PYQCU::CXX::MG_CACHE:\n rank={rank} reuse-lonv={reuse_lonv} "
                f"slab={list(null_vectors.shape)}", flush=True)

    def rank_record(datasets, mode) -> dict[str, Any]:
        return write_legacy_mg_rank_slice(
            cache_path, datasets, rank=rank, coordinate=coordinate,
            process_grid=grid, starts=geometry["coarse_starts"],
            local_coarse=local_coarse, global_shapes=shapes,
            identity=identity, mode=mode)

    stage = time.perf_counter()
    lonv_record = rank_record({"lonv": null_vectors}, "w")
    timings["lonv_publish_seconds"] = time.perf_counter() - stage
    if comm is not None:
        comm.Barrier()

    # Rank zero publishes the interim manifest so every rank can read the
    # neighbours' null vectors through the regular ranked-cache reader.
    stage = time.perf_counter()
    if comm is not None:
        stage_records = comm.gather(lonv_record, root=0)
    else:
        stage_records = [lonv_record]
    interim_error = None
    if rank == 0:
        try:
            interim = build_legacy_mg_ranked_cache_manifest(
                cache_path, identity, process_grid=grid, ranks=stage_records,
                global_shapes=shapes, local_shapes=geometry["local_shapes"],
                global_coarse=geometry["coarse"], local_coarse=local_coarse,
                setup_method="cxx-null-vector+overlap-local-33-stencil",
                setup_backend="kupl-qcu-cxx-mpi",
                mg_config=mg_config, source_metadata=metadata,
                extra_metadata={
                    "mpi_size": int(size), "grid": list(grid),
                    "local_lattice": list(local_lattice),
                    "stage": "null-vectors",
                },
                assets=("lonv",), status="BUILDING")
            write_legacy_mg_ranked_cache(cache_path, interim)
        except BaseException as error:
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            interim_error = f"{type(error).__name__}: {error}"
    if comm is not None:
        comm.Barrier()
        interim_error = comm.bcast(interim_error, root=0)
    if interim_error:
        raise RuntimeError(
            f"interim MG cache manifest failed: {interim_error}")
    timings["manifest_seconds"] += time.perf_counter() - stage

    stage = time.perf_counter()
    lonv_patch = read_periodic_coarse_asset(
        cache_path, "lonv", dtype, geometry["patch_coarse_starts"],
        geometry["patch_coarse_extent"], geometry["coarse"], shapes,
        allow_incomplete=True)
    del null_vectors
    timings["lonv_patch_seconds"] = time.perf_counter() - stage

    stage = time.perf_counter()
    gauge_patch = read_gauge_patch(
        gauge_path, gauge_full, gauge_local, lattice, grid,
        geometry["patch_starts"], geometry["patch_extent"], dtype, comm)
    timings["gauge_patch_seconds"] = time.perf_counter() - stage

    stage = time.perf_counter()
    stencil_stats: dict[str, Any] = {}
    patch_phase = tuple(int(value) for value in identity.get(
        "boundary_phase", (1, 1, 1, 1)))
    patch_assets = build_coarse_assets(
        gauge_patch, geometry["patch_extent"], mass, kappa, csw, dtype, 2,
        list(dof), list(mg_grid), nv_iters, seed,
        verbose=verbose, local_stencil=True,
        local_stencil_batch_size=batch_size, device_name="cpu",
        setup_stats=stencil_stats, supplied_null_vectors=lonv_patch,
        validate_galerkin=patch_galerkin,
        boundary_phase=patch_phase,
        boundary_positions=_boundary_sign_positions(
            geometry["patch_starts"], geometry["patch_extent"], lattice,
            patch_phase))
    del gauge_patch, lonv_patch
    timings["stencil_seconds"] = time.perf_counter() - stage
    patch_galerkin_error = float(stencil_stats.get("galerkin_relative_error", 0.0))
    local_assets = tuple(
        _slice_asset(patch_assets[index][0], name,
                     geometry["patch_coarse_center"], local_coarse)
        for index, name in enumerate(LEGACY_MG_ASSET_NAMES))
    del patch_assets

    stage = time.perf_counter()
    final_record = rank_record(
        {name: value for name, value in zip(
            ("hnn", "hdg", "sit"), local_assets[1:])}, "r+")
    final_record = dict(final_record, patch_galerkin_error=patch_galerkin_error,
                        patch_extent=list(geometry["patch_extent"]),
                        lonv_source=lonv_source)
    timings["asset_write_seconds"] = time.perf_counter() - stage
    if comm is not None:
        comm.Barrier()

    stage = time.perf_counter()
    final_records = (comm.gather(final_record, root=0) if comm is not None
                     else [final_record])
    manifest: dict[str, Any] = {}
    final_error = None
    if rank == 0:
        try:
            manifest = build_legacy_mg_ranked_cache_manifest(
                cache_path, identity, process_grid=grid, ranks=final_records,
                global_shapes=shapes, local_shapes=geometry["local_shapes"],
                global_coarse=geometry["coarse"], local_coarse=local_coarse,
                setup_method="cxx-null-vector+periodic-overlap-patch-serial-stencil",
                setup_backend="kupl-qcu-cxx-mpi",
                mg_config=mg_config,
                setup_validation={
                    "schema": "pyqcu.legacy-mg-ranked.v1",
                    "mpi_size": int(size),
                    "grid": list(grid),
                    "local_lattice": list(local_lattice),
                    "local_starts": list(
                        int(coordinate[axis]) * int(local_lattice[axis])
                        for axis in range(4)),
                    "local_coarse": list(local_coarse),
                    "coarse_starts": list(geometry["coarse_starts"]),
                    "patch_starts": list(geometry["patch_starts"]),
                    "patch_extent": list(geometry["patch_extent"]),
                    "patch_coarse_starts": list(geometry["patch_coarse_starts"]),
                    "patch_coarse_extent": list(geometry["patch_coarse_extent"]),
                    "patch_coarse_center": list(geometry["patch_coarse_center"]),
                    "patch_halo": [
                        int(geometry["patch_center"][axis]) for axis in range(4)],
                    "builder": "kupl-qcu-cxx-local-stencil-patch",
                    "builder_geometry": "serial-local 1x1x1x1 LatticeSet",
                    "patch_galerkin_error": max(
                        (float(record.get("patch_galerkin_error", 0.0))
                         for record in (final_records or [])), default=0.0),
                    "lonv_source": lonv_source,
                    "timings": timings,
                },
                source_metadata=metadata,
                extra_metadata={
                    "mpi_size": int(size),
                    "grid": list(grid),
                    "build_device": "cpu",
                    "source": f"ranked-cache-export rank {rank} of {size}",
                    "source_file_sha256": source_digest,
                    "stage": "complete",
                },
                setup_seconds=time.perf_counter() - started)
            write_legacy_mg_ranked_cache(cache_path, manifest)
        except BaseException as error:
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            final_error = f"{type(error).__name__}: {error}"
    if comm is not None:
        comm.Barrier()
        final_error = comm.bcast(final_error, root=0)
    if final_error:
        raise RuntimeError(f"final MG cache manifest failed: {final_error}")
    timings["manifest_seconds"] += time.perf_counter() - stage
    timings["seconds"] = time.perf_counter() - started

    # Fail closed on the artifact we just published: every rank verifies its
    # own slab digests and rank zero re-checks the manifest tiling.  Any
    # rank's failure is exchanged collectively so none blocks in the final
    # barrier.
    validation_error = None
    try:
        validate_legacy_mg_cache(
            cache_path, identity, verify_file_sha256=True,
            verify_dataset_sha256=True, ranks=(rank,))
        if rank == 0:
            validate_legacy_mg_cache(
                cache_path, identity, verify_file_sha256=True,
                verify_dataset_sha256=False, ranks=())
    except BaseException as error:
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        validation_error = f"{type(error).__name__}: {error}"
    if comm is not None:
        errors = comm.allgather(validation_error)
        first_error = next((text for text in errors if text), None)
        comm.Barrier()
        if first_error:
            raise RuntimeError(
                f"MG cache validation failed: {first_error}")
    elif validation_error:
        raise RuntimeError(
            f"MG cache validation failed: {validation_error}")
    if verbose:
        print(
            f"PYQCU::CXX::MG_CACHE:\n rank={rank} local_coarse={local_coarse} "
            f"patch_coarse={geometry['patch_coarse_extent']} "
            f"seconds={timings['seconds']:.3f}", flush=True)
    return (tuple([local_assets[0]]),
            tuple([local_assets[1]]),
            tuple([local_assets[2]]),
            tuple([local_assets[3]])), timings, manifest


def gate_sit_condition(sit: np.ndarray, rank: int) -> None:
    """Fail closed when the published on-site coarse blocks are ill conditioned.

    A correct Schur/Galerkin on-site block is well conditioned: every
    validated cache measures ``smin/smax >= 0.36`` (L24 c128 E12 and L32 c64
    E20, sampled over all sites).  The 2026-12-13 L32 c128 patch build
    published blocks at ``<= 0.055`` with an all-zero rank-0 slab while its
    own lonv slab reconstruction still passed, so the reconstruction check is
    blind to a corrupt stencil.  This host-side gate costs a handful of
    E x E SVDs and refuses to publish such a cache.
    """
    if os.environ.get("PYQCU_MG_SKIP_STENCIL_CONDITION_GATE") == "1":
        return
    E = int(sit.shape[0])
    flat = np.asarray(sit).transpose(2, 3, 4, 5, 0, 1).reshape(-1, E, E)
    sample = np.linspace(0, flat.shape[0] - 1,
                         min(16, flat.shape[0])).astype(int)
    worst = 1.0
    scale_max = 0.0
    for index in sample:
        singular = np.linalg.svd(flat[index], compute_uv=False)
        scale = float(singular[0])
        ratio = float(singular[-1] / scale) if scale > 0.0 else 0.0
        worst = min(worst, ratio)
        scale_max = max(scale_max, scale)
    if worst < 0.1:
        raise RuntimeError(
            f"rank {rank} coarse on-site block is ill conditioned "
            f"(smin/smax={worst:.4f} < 0.1, largest singular value "
            f"{scale_max:.3e}); refusing to publish the cache")


def build_coarse_assets(gauge: np.ndarray, lattice: tuple[int, int, int, int],
                        mass: float, kappa: float, csw: float,
                        dtype: np.dtype, levels: int, dof: list[int],
                        mg_grid: list[int], nv_iters: int, seed: int,
                        verbose: bool = False, local_stencil: bool = False,
                        local_stencil_batch_size: int = 4,
                        device_name: str = "cpu",
                        setup_stats: dict[str, Any] | None = None,
                        supplied_null_vectors: np.ndarray | None = None,
                        supplied_null_vectors_left: np.ndarray | None = None,
                        build_left: bool = False,
                        return_left: bool = False,
                        left_mode: str = "sv",
                        validate_galerkin: bool = True,
                        gauge_parity: np.ndarray | None = None,
                        clover_assets: (
                            tuple[np.ndarray, np.ndarray, np.ndarray,
                                  np.ndarray] | None) = None,
                        boundary_phase: int | Sequence[int] | None = None,
                        boundary_positions: Sequence[int] | None = None,
                        solve_atol: float | None = None,
                        nv_tol: float | None = None,
                        grid: Sequence[int] | None = None,
                        rank: int = 0,
                        size: int = 1,
                        host_starts: Sequence[int] | None = None,
                        host_shape: Sequence[int] | None = None,
                        device_assets: bool = False,
                        gauge_device_in: Any | None = None):
    """Build the two-level coarse assets.

    ``solve_atol`` separates the inner Krylov tolerance used for each S^-1
    application from the outer null-vector gate ``nv_tol``.  The C++ builder
    historically coupled them (it overwrote argv[_ATOL_] with nv_tol); it now
    reads ``PYQCU_MG_NV_INNER_ATOL`` when set, which this function exports
    whenever ``solve_atol`` is not None.  ``None`` (default) keeps the
    historical coupling bit for bit.  The MG-setup optimization task sweeps
    both because the inner solve dominates the setup wall time.

    ``grid``/``rank``/``size`` describe the live MPI process grid (default
    single-rank); on a multi-rank grid each rank builds its local coarse slab
    and the C++ distributed 33-stencil builder exchanges ghost layers and
    pushes cross-rank couplings (``logs/v202612150310.txt``).
    """
    if solve_atol is not None:
        os.environ["PYQCU_MG_NV_INNER_ATOL"] = repr(float(solve_atol))
    if levels != 2:
        raise ValueError("the independent simple MG fixture supports two levels")
    if boundary_phase is not None and not isinstance(
            boundary_phase, (tuple, list, np.ndarray)):
        # Legacy spelling: a single t-boundary sign.
        boundary_phase = (1, 1, 1, int(boundary_phase))
    if boundary_phase is not None:
        from pyqcu import tools as _tools
        boundary_phase = _tools.normalize_boundary_phase(boundary_phase)
    del kappa
    coarse_lattice = mg_coarse_geometry(lattice, mg_grid)
    if gauge_parity is None:
        gauge_parity = gauge_to_parity(np.ascontiguousarray(gauge))
    else:
        gauge_parity = np.ascontiguousarray(gauge_parity)
    fine_odd = (lattice[0], lattice[1], lattice[2], lattice[3] // 2)
    block = tuple(
        fine_odd[index] // coarse_lattice[index] for index in range(4))
    local_stencil_window = max(3 * extent + 2 for extent in block)
    E, e = int(dof[1]), 12
    if left_mode not in ("sv", "gamma5"):
        raise ValueError(f"unsupported left_mode {left_mode!r}")
    # S2b (U1): the full-operator (A) transfer basis stores one *full* 4-spinor
    # per lattice site, so its blocked layout runs over the full time extent.
    # The C++ null builder doubles the compressed T internally; the Python
    # buffer, the block ortho and the block extents use the doubled extent.
    a_basis = os.environ.get("PYQCU_MG_NULL_A", "") not in ("", "0")
    fine_full = (fine_odd[0], fine_odd[1], fine_odd[2], 2 * fine_odd[3])
    # The A transfer basis builds on the *full* lattice, so its coarse grid is
    # the full extent divided by the aggregation grid (the S basis halves t
    # first).  Both must reach the C++ builder through the geometry arguments
    # and _MG_LEVEL1_*.
    coarse_nv = tuple(
        lattice[index] // int(mg_grid[index]) for index in range(4)) \
        if a_basis else coarse_lattice
    # Block extents must match the *storage* time axis: for the A basis the
    # null vector runs over the full (doubled) time extent, for the S basis
    # over the compressed odd-Schuhr extent.  Mixing the two here produced a
    # 2x oversized allocation whose reshape failed (regression fixed
    # 2026-12-12; always build an 8^3 cache in both the A and the S env after
    # touching this function).
    block_nv = (
        tuple(fine_full[index] // coarse_nv[index] for index in range(4))
        if a_basis else block)
    null_shape = (
        E, e, coarse_nv[0], block_nv[0], coarse_nv[1], block_nv[1],
        coarse_nv[2], block_nv[2], coarse_nv[3], block_nv[3])
    onsite_shape = (4, 3, 4, 3, *fine_odd)
    sit_shape = (E, E, *coarse_nv)
    hnn_shape = (2, 4, E, E, *coarse_nv)
    hdg_shape = (2, 2, 6, E, E, *coarse_nv)
    if supplied_null_vectors is not None:
        supplied_null_vectors = np.ascontiguousarray(
            supplied_null_vectors, dtype=dtype)
        if supplied_null_vectors.shape != null_shape:
            raise ValueError(
                f"supplied null-vector shape {supplied_null_vectors.shape} "
                f"!= {null_shape}")
    if supplied_null_vectors_left is not None:
        supplied_null_vectors_left = np.ascontiguousarray(
            supplied_null_vectors_left, dtype=dtype)
        if supplied_null_vectors_left.shape != null_shape:
            raise ValueError(
                "supplied left null-vector shape "
                f"{supplied_null_vectors_left.shape} != {null_shape}")

    stage_started = time.perf_counter()
    # ``torch`` is imported only on the CUDA build path; keep the name bound so
    # the tensor-vs-numpy dispatch below cannot raise NameError on the CPU path.
    torch = None
    galerkin_error = 0.0
    timings = {
        "null_vector_seconds": 0.0,
        "stencil_seconds": 0.0,
        "galerkin_validation_seconds": 0.0,
        "host_transfer_seconds": 0.0,
    }
    if device_name.startswith("cuda"):
        try:
            import torch
            from pyqcu.cuda import define, qcu
        except ImportError as exc:
            raise RuntimeError(f"CUDA QCU setup unavailable: {exc}") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA QCU setup requested without a visible DCU")
        device = torch.device(device_name)
        torch_dtype = torch.complex64 if dtype == np.dtype(np.complex64) else \
            torch.complex128
        expected_gauge_shape = (2, 3, 3, 4, *fine_odd)
        reuse_gauge = (
            isinstance(gauge_device_in, torch.Tensor)
            and gauge_device_in.device.type == device.type
            and (device.index is None
                 or gauge_device_in.device.index == device.index)
            and gauge_device_in.dtype == torch_dtype
            and gauge_device_in.is_contiguous()
            and tuple(gauge_device_in.shape) == expected_gauge_shape)
        if reuse_gauge:
            gauge_device = gauge_device_in
        else:
            gauge_device = torch.from_numpy(gauge_parity).to(
                device=device, dtype=torch_dtype,
                non_blocking=False).contiguous()
        # Reuse already-resident CUDA Clover tensors supplied by the caller
        # (e.g. the in-run MG patch builder) instead of allocating four empty
        # tensors and copying into them.  At L48 grid [2,1,1,4] the patch
        # Clover is ~2.1 GB per tensor: allocating another four while the
        # supplied two are alive pushed the 16 GB DCU over the limit
        # (torch.cuda.OutOfMemoryError during the 3.3 GiB null-vector copy).
        supplied_clovers = None
        if clover_assets is not None:
            supplied = tuple(clover_assets)
            if len(supplied) != 4:
                raise ValueError(
                    "clover_assets must hold (even, odd, even_inv, odd_inv)")
            supplied_clovers = []
            for array in supplied:
                if (isinstance(array, torch.Tensor)
                        and array.device == device
                        and array.dtype == torch_dtype
                        and tuple(array.shape) == tuple(onsite_shape)
                        and array.is_contiguous()):
                    supplied_clovers.append(array)
                    continue
                if isinstance(array, torch.Tensor):
                    value = array.to(device=device, dtype=torch_dtype)
                else:
                    value = torch.from_numpy(np.ascontiguousarray(
                        array, dtype=dtype)).to(
                            device=device, dtype=torch_dtype)
                if tuple(value.shape) != tuple(onsite_shape):
                    raise ValueError(
                        f"supplied Clover asset {tuple(value.shape)} does "
                        f"not match {tuple(onsite_shape)}")
                supplied_clovers.append(value.contiguous())
        if supplied_clovers is not None:
            (clover_even, clover_odd, clover_even_inv,
             clover_odd_inv) = supplied_clovers
        if supplied_null_vectors is None:
            null_vectors = torch.empty(
                null_shape, dtype=torch_dtype, device=device)
        else:
            if supplied_clovers is not None:
                # Release cached scratch/gauge blocks from the caller's Clover
                # build before the large null-vector copies.
                torch.cuda.empty_cache()
            null_vectors = torch.from_numpy(supplied_null_vectors).to(
                device=device, dtype=torch_dtype, non_blocking=False
            ).contiguous()
        null_vectors_left = None
        if supplied_null_vectors_left is not None:
            null_vectors_left = torch.from_numpy(
                supplied_null_vectors_left).to(
                device=device, dtype=torch_dtype, non_blocking=False
            ).contiguous()
        sitting = torch.zeros(sit_shape, dtype=torch_dtype, device=device)
        hop_nn = torch.zeros(hnn_shape, dtype=torch_dtype, device=device)
        hop_diag = torch.zeros(hdg_shape, dtype=torch_dtype, device=device)
        params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
        params[define._LAT_X_], params[define._LAT_Y_] = lattice[:2]
        params[define._LAT_Z_], params[define._LAT_T_] = lattice[2:]
        params[define._LAT_XYZT_] = int(np.prod(lattice))
        params[define._GRID_X_], params[define._GRID_Y_] = 1, 1
        params[define._GRID_Z_], params[define._GRID_T_] = 1, 1
        params[define._NODE_RANK_], params[define._NODE_SIZE_] = 0, 1
        params[define._MAX_ITER_] = 1000
        params[define._DATA_TYPE_] = int(define.epytd(torch_dtype).item())
        params[define._SET_INDEX_] = 0
        params[define._SET_PLAN_] = define._SET_PLAN2_
        params[define._MG_LEVEL1_E_] = E
        params[define._MG_LEVEL1_X_] = coarse_nv[0]
        params[define._MG_LEVEL1_Y_] = coarse_nv[1]
        params[define._MG_LEVEL1_Z_] = coarse_nv[2]
        params[define._MG_LEVEL1_T_] = coarse_nv[3]
        params[define._SEED_] = int(seed)
        argv = define.make_argv(
            float(mass), csw=float(csw),
            atol=(1.0e-7 if solve_atol is None else float(solve_atol)),
            data_type=int(params[DATA_TYPE]))
        set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
        if boundary_phase is not None:
            # Slot 100 is the four-direction phase word consumed by
            # LatticeSet::give/fill_hop_signs before the first kernel launch.
            from pyqcu import tools
            set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
                tools.encode_boundary_phase(boundary_phase))
        qcu.applyInitQcu(set_ptrs, params, argv)
        try:
            if clover_assets is None:
                clover_even = torch.empty(
                    onsite_shape, dtype=torch_dtype, device=device)
                clover_odd = torch.empty_like(clover_even)
                clover_even_inv = torch.empty_like(clover_even)
                clover_odd_inv = torch.empty_like(clover_even)
                params[define._PARITY_] = 0
                qcu.applyCloversQcu(
                    clover_even, clover_even_inv, gauge_device, set_ptrs,
                    params)
                params[define._PARITY_] = 1
                qcu.applyCloversQcu(
                    clover_odd, clover_odd_inv, gauge_device, set_ptrs,
                    params)
            else:
                # Supplied Clover terms (already validated/converted above):
                # the caller built them from the *unflipped* periodic gauge
                # (the boundary phase is a hopping twist, not a change of the
                # Clover field; QUDA's loadCloverQuda likewise forces a
                # periodic T).  The gauge passed here may carry a folded
                # boundary link for the dslash.  Reused in place; no copy/
                # extra allocation.
                pass
            params[define._SET_PLAN_] = define._SET_PLAN1_
            if verbose and supplied_null_vectors is None:
                print(
                    "PYQCU::CUDA::MG_SETUP:\n C++ null-space start",
                    flush=True)
            stage = time.perf_counter()
            if supplied_null_vectors is None:
                qcu.applyMultigridBuildNullVectorsQcu(
                    null_vectors, gauge_device, clover_even, clover_odd,
                    clover_even_inv, clover_odd_inv, set_ptrs, params, E, e,
                    *fine_odd, *coarse_nv, max(1, nv_iters), seed,
                    NV_TOL_DEFAULT if nv_tol is None else float(nv_tol))
            timings["null_vector_seconds"] = time.perf_counter() - stage
            fine_ortho = fine_full if a_basis else fine_odd
            if os.environ.get("PYQCU_MG_BLOCK_ORTHO", "1") not in ("0", ""):
                stage = time.perf_counter()
                flat_null = null_vectors.reshape(E, e, *fine_ortho)
                if torch is not None and isinstance(null_vectors, torch.Tensor):
                    # CUDA build: null_vectors is a device tensor and the
                    # bridge takes it directly.  np.empty_like(tensor) used to
                    # raise "can't convert cuda:0 device type tensor to numpy"
                    # (job 75413076), so build_coarse_assets with
                    # --build-device cuda could never run.
                    blocked_ortho = torch.empty_like(null_vectors)
                    # The CUDA bridge raises on a non-zero status and
                    # returns None on success (the KUPL ctypes wrapper
                    # returns the int), so None must count as success here.
                    status = qcu.applyMultigridLocalOrthogonalizeQcu(
                        flat_null, blocked_ortho,
                        E, e, *fine_ortho, *coarse_nv,
                        int(params[DATA_TYPE]))
                    if status not in (None, 0):
                        raise RuntimeError(
                            "CUDA block orthogonalisation failed: "
                            f"status={status} E={E} e={e} "
                            f"fine_ortho={fine_ortho} coarse_nv={coarse_nv} "
                            f"lattice={lattice} shape={tuple(flat_null.shape)} "
                            f"dtype={flat_null.dtype} "
                            f"ptr={flat_null.data_ptr()}//"
                            f"{blocked_ortho.data_ptr()}")
                else:
                    blocked_ortho = np.empty_like(null_vectors)
                    status = qcu.applyMultigridLocalOrthogonalizeQcu(
                        NumpyTensor(flat_null), NumpyTensor(blocked_ortho),
                        E, e, *fine_ortho, *coarse_nv,
                        int(params[DATA_TYPE]))
                    # KUPL ctypes returns an int status; CUDA raises on error
                    # and returns None, so only a non-zero int is a failure.
                if status not in (None, 0):
                    raise RuntimeError(
                        f"block orthogonalisation failed: {status}")
                null_vectors = blocked_ortho
                # Drop the flat input view and return the original null-vector
                # allocation to the HIP allocator before the coarse stencil
                # build allocates its 4 field buffers + 33*E*E*q_dev tensors.
                # At L48 keeping both 3.3 GiB null buffers cached pushed the
                # 16 GB DCU over the limit (multigrid.cu:3398 OOM, job
                # 131336732).
                flat_null = None
                if torch is not None:
                    torch.cuda.empty_cache()
                # CUDA path: blocked_ortho is a device tensor and the bridge
                # consumes it directly; wrapping it in NumpyTensor would call
                # Tensor.__array__ (job 75414050).
                null_arg = (null_vectors if torch is not None and
                            isinstance(null_vectors, torch.Tensor)
                            else NumpyTensor(null_vectors))
                timings["block_ortho_seconds"] = (
                    time.perf_counter() - stage)
            if (build_left and null_vectors_left is None and
                    left_mode == "gamma5"):
                # gamma5-rotated left basis: U = gamma5 V.  gamma5 is
                # unitary, so V's per-block orthonormality is preserved;
                # A_c = U^dag S V = V^dag gamma5 S V is Hermitian for a
                # gamma5-Hermitian S (S^dag = gamma5 S gamma5).  Unlike the
                # default U = S V/|S V| this is the standard gamma5-Hermitian
                # two-level pair, not the SVD deflation.
                stage = time.perf_counter()
                sign = torch.ones(e, dtype=torch_dtype, device=device)
                sign[e // 2:] = -1   # spin-major s*3+c: gamma5=diag(+,+,-,-)
                view_shape = (1, e) + (1,) * (null_vectors.ndim - 2)
                null_vectors_left = (null_vectors *
                                     sign.view(*view_shape)).contiguous()
                timings["left_null_seconds"] = (
                    time.perf_counter() - stage)
            if build_left and null_vectors_left is None:
                # Petrov-Galerkin pair: U_i = S v_i / |S v_i|.  The Schur
                # operator maps right singular vectors to left ones, so this
                # is exact for a singular basis and makes A_c = U^dag S V
                # approximately diag(sigma) > 0.
                stage = time.perf_counter()
                flat_right = null_vectors.reshape(E, e, *fine_odd)
                flat_left = torch.empty_like(flat_right)
                for column in range(E):
                    qcu.applyCloverBistabCgDslashQcu(
                        flat_left[column], flat_right[column], gauge_device,
                        clover_even, clover_odd, clover_even_inv,
                        clover_odd_inv, set_ptrs, params)
                torch.cuda.synchronize(device)
                norms = torch.linalg.vector_norm(
                    flat_left.reshape(E, -1), dim=1).clamp_min(1.0e-30)
                flat_left = flat_left / norms.reshape(
                    (E,) + (1,) * (flat_left.ndim - 1)).to(flat_left.dtype)
                # Orthonormalize per aggregation block, exactly like V.  This
                # is not cosmetic: V's columns have per-block unit norm, so
                # |V_i|^2 = #blocks; a globally normalized U would make the
                # restricted coarse rhs sqrt(#blocks) times smaller and trip
                # the coarse-solve skip guard, silently dropping the
                # correction.  Block normalization keeps both sets on the same
                # scale, and A_c = U^dag S V stays Hermitian positive
                # semi-definite either way.
                null_vectors_left = torch.empty_like(null_vectors)
                qcu.applyMultigridLocalOrthogonalizeQcu(
                    flat_left, null_vectors_left, E, e, *fine_odd,
                    *coarse_lattice, int(params[define._DATA_TYPE_].item()))
                del flat_right, flat_left
                # The left-basis pass allocates two full E x e x fine_odd
                # tensors (2.7 GB at E16/c128).  ``del`` only drops the Python
                # references; torch keeps the blocks in its caching allocator,
                # so the following C++ tagged setup hit CUDA OOM at
                # multigrid.cu:3141 (job 75482926).  Return them to the driver
                # before the setup allocates q_dev/tags.
                torch.cuda.empty_cache()
                timings["left_null_seconds"] = time.perf_counter() - stage
            if a_basis and not os.environ.get("PYQCU_MG_QUDA_SETUP"):
                # S2b gate: with no QUDA-style assembly requested, only the
                # transfer basis is built; the S-layout tensors stay at zero.
                if verbose:
                    print(
                        "PYQCU::CUDA::MG_SETUP:\n A-basis null vectors ready;"
                        " 9-block stencil build requires PYQCU_MG_QUDA_SETUP",
                        flush=True)
            else:
                stencil_geometry = (
                    (*fine_full, *coarse_nv) if a_basis
                    else (*fine_odd, *coarse_lattice))
                if verbose:
                    print(
                        "PYQCU::CUDA::MG_SETUP:\n C++ stencil start",
                        flush=True)
                stage = time.perf_counter()
                # Patch-local hop-sign positions: the tagged build may run on
                # a cyclic patch whose window contains the global boundary in
                # its interior.  Set them only for this synchronous call so a
                # later solve in the same process keeps the default edges.
                if boundary_positions is not None:
                    os.environ["PYQCU_MG_BOUNDARY_POS"] = ",".join(
                        str(int(value)) for value in boundary_positions)
                # The QCU backend runs every kernel on its own non-blocking
                # stream, while the gauge/null-vector/Clover tensors this call
                # consumes were filled by torch H2D copies on the default
                # stream.  Without this barrier the stencil kernels can read a
                # partially copied tensor: the L32 c128 patch build (multi-GB
                # copies) nondeterministically published an all-zero rank-0
                # stencil slab (job 75629281 cache vs the 75637412 rebuild).
                torch.cuda.synchronize(device)
                previous_setup_env = os.environ.get("PYQCU_MG_QUDA_SETUP")
                if previous_setup_env is None:
                    # The legacy patch-wide probe path returns garbage for the
                    # block-local null vectors (L8 Galerkin 1.0369, F4); default
                    # CUDA builds to the tagged assembly unless the caller
                    # explicitly provided the switch.
                    os.environ["PYQCU_MG_QUDA_SETUP"] = "1"
                try:
                    qcu.applyMultigridBuildStencilLocalQcu(
                        sitting, hop_nn, hop_diag, null_vectors, gauge_device,
                        clover_even, clover_odd, clover_even_inv,
                        clover_odd_inv, set_ptrs, params, E, e,
                        *stencil_geometry, 8, local_stencil_batch_size,
                        null_vectors_left)
                finally:
                    os.environ.pop("PYQCU_MG_BOUNDARY_POS", None)
                    if previous_setup_env is None:
                        os.environ.pop("PYQCU_MG_QUDA_SETUP", None)
                    else:
                        os.environ["PYQCU_MG_QUDA_SETUP"] = previous_setup_env
                timings["stencil_seconds"] = time.perf_counter() - stage
                if validate_galerkin and not a_basis:
                    stage = time.perf_counter()
                    generator = torch.Generator(device="cpu").manual_seed(941)
                    coarse_vector = torch.randn(
                        (E, *coarse_lattice), generator=generator,
                        dtype=torch_dtype).to(device)
                    prolonged = torch.empty(
                        (e, *fine_odd), dtype=torch_dtype, device=device)
                    schur_vector = torch.empty_like(prolonged)
                    restricted = torch.empty_like(coarse_vector)
                    stencil_vector = torch.empty_like(coarse_vector)
                    qcu.applyMultigridProLongQcu(
                        prolonged, coarse_vector, null_vectors, set_ptrs, params)
                    qcu.applyCloverBistabCgDslashQcu(
                        schur_vector, prolonged, gauge_device, clover_even,
                        clover_odd, clover_even_inv, clover_odd_inv, set_ptrs,
                        params)
                    qcu.applyMultigridRestrictQcu(
                        restricted, schur_vector,
                        null_vectors if null_vectors_left is None
                        else null_vectors_left, set_ptrs, params)
                    qcu.applyMultigridCoarseDslashWideQcu(
                        stencil_vector, coarse_vector, sitting, hop_nn, hop_diag,
                        set_ptrs, params)
                    denominator = torch.linalg.vector_norm(
                        restricted).clamp_min(1.0)
                    galerkin_error = float((
                        torch.linalg.vector_norm(stencil_vector - restricted) /
                        denominator).item())
                    if ((not np.isfinite(galerkin_error) or
                            galerkin_error > 2.0e-5) and
                            os.environ.get(
                                "PYQCU_MG_SKIP_GALERKIN_GATE") != "1"):
                        raise RuntimeError(
                            "CUDA C++ stencil Galerkin error "
                            f"{galerkin_error:.3e}")
                    timings["galerkin_validation_seconds"] = (
                        time.perf_counter() - stage)
                    del prolonged, schur_vector, restricted, stencil_vector
        finally:
            qcu.applyEndQcu(set_ptrs, params)
        stage = time.perf_counter()
        if host_starts is not None and host_shape is not None:
            # Keep only the rank-local coarse slab of the patch assets.
            asset_axes = {
                "lonv": (2, 4, 6, 8),
                "hnn": (4, 5, 6, 7),
                "hdg": (5, 6, 7, 8),
                "sit": (2, 3, 4, 5),
            }

            def _asset_slice(tensor: Any, name: str) -> Any:
                selection = [slice(None)] * tensor.ndim
                for axis, storage_axis in enumerate(asset_axes[name]):
                    start = int(host_starts[axis])
                    selection[storage_axis] = slice(
                        start, start + int(host_shape[axis]))
                sliced = tensor[tuple(selection)]
                if not sliced.is_contiguous():
                    sliced = sliced.contiguous()
                if device_assets:
                    return sliced.detach()
                return sliced.detach().cpu().numpy()

            values = tuple(
                _asset_slice(tensor, name)
                for tensor, name in zip(
                    (null_vectors, hop_nn, hop_diag, sitting),
                    ("lonv", "hnn", "hdg", "sit")))
            left_value = None
            if null_vectors_left is not None:
                left_value = _asset_slice(null_vectors_left, "lonv")
        else:
            values = tuple(
                tensor.detach().cpu().contiguous().numpy()
                for tensor in (null_vectors, hop_nn, hop_diag, sitting))
            left_value = None
            if null_vectors_left is not None:
                left_value = (
                    null_vectors_left.detach().cpu().contiguous().numpy())
        timings["host_transfer_seconds"] = time.perf_counter() - stage
    elif device_name == "cpu":
        if supplied_null_vectors_left is not None:
            raise ValueError(
                "the independent KUPL setup does not build left null vectors")
        left_value = None
        from pyqcu.kupl import qcu
        try:
            from pyqcu.kupl import define
        except ImportError as exc:
            raise RuntimeError(f"KUPL C++ setup unavailable: {exc}") from exc
        if clover_assets is None:
            clover_even = np.empty(onsite_shape, dtype=dtype)
            clover_odd = np.empty(onsite_shape, dtype=dtype)
            clover_even_inv = np.empty(onsite_shape, dtype=dtype)
            clover_odd_inv = np.empty(onsite_shape, dtype=dtype)
            reuse_clovers = False
        else:
            clover_even, clover_odd, clover_even_inv, clover_odd_inv = (
                np.ascontiguousarray(array) for array in clover_assets)
            for array in (clover_even, clover_odd, clover_even_inv,
                          clover_odd_inv):
                if array.shape != onsite_shape or array.dtype != dtype:
                    raise ValueError(
                        f"supplied Clover asset {array.shape}/{array.dtype} "
                        f"does not match {onsite_shape}/{dtype}")
            reuse_clovers = True
        if supplied_null_vectors is None:
            null_vectors = np.empty(null_shape, dtype=dtype)
        else:
            null_vectors = supplied_null_vectors.copy()
        sitting = np.zeros(sit_shape, dtype=dtype)
        hop_nn = np.zeros(hnn_shape, dtype=dtype)
        hop_diag = np.zeros(hdg_shape, dtype=dtype)
        params = np.zeros(58, dtype=np.int32)
        params[0:4] = lattice
        params[4] = int(np.prod(lattice))
        params[5:9] = 1 if grid is None else tuple(int(v) for v in grid)
        params[10], params[11] = int(rank), int(size)
        params[13] = 1000
        params[DATA_TYPE] = define.LAT_C64 if dtype == np.dtype(np.complex64) else \
            define.LAT_C128
        params[15] = 0
        params[SET_PLAN] = PLAN_CLOVER
        params[19] = E
        params[20:24] = coarse_lattice
        params[52] = int(seed)
        argv = np.zeros(8, dtype=np.float32 if dtype == np.dtype(np.complex64)
                        else np.float64)
        argv[0], argv[1], argv[2], argv[7] = mass, 1.0e-7, 0.1, csw
        # 101 slots: KUPL reads set_ptrs[_SET_PTRS_BOUNDARY_PHASE_] (100) at
        # make_geometry(); a 100-element array makes that read land in the
        # adjacent heap and decode arbitrary pointer bits as a phase word
        # ("bits outside the four directions", MPI_Abort at rank>1).
        if boundary_phase is not None:
            # KUPL's geometry path reads this environment variable before
            # applyInitQcu; the set_ptrs word then documents the same phase.
            os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
                str(int(value)) for value in boundary_phase)
        if boundary_positions is not None:
            # A cyclic overlap patch can hold the twisted global boundary in
            # its interior, where its own wrap is untwisted; make_geometry()
            # reads the tagged hop-sign positions so every dslash on this
            # patch (builder and Galerkin gate alike) applies the phase at the
            # true global boundary sites.
            os.environ["PYQCU_MG_BOUNDARY_POS"] = ",".join(
                str(int(value)) for value in boundary_positions)
        set_ptrs = np.zeros(define._SET_PTRS_SIZE_, dtype=np.int64)
        if boundary_phase is not None:
            from pyqcu import tools
            set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
                tools.encode_boundary_phase(boundary_phase))
        gauge_arg = NumpyTensor(gauge_parity)
        clover_even_arg = NumpyTensor(clover_even)
        clover_odd_arg = NumpyTensor(clover_odd)
        clover_even_inv_arg = NumpyTensor(clover_even_inv)
        clover_odd_inv_arg = NumpyTensor(clover_odd_inv)
        null_arg = NumpyTensor(null_vectors)
        sitting_arg = NumpyTensor(sitting)
        hop_nn_arg = NumpyTensor(hop_nn)
        hop_diag_arg = NumpyTensor(hop_diag)
        params_arg = NumpyTensor(params)
        argv_arg = NumpyTensor(argv)
        set_ptrs_arg = NumpyTensor(set_ptrs)
        qcu.applyInitQcu(set_ptrs_arg, params_arg, argv_arg)
        try:
            if not reuse_clovers:
                params[PARITY] = 0
                qcu.applyCloversQcu(
                    clover_even_arg, clover_even_inv_arg, gauge_arg,
                    set_ptrs_arg, params_arg)
                params[PARITY] = 1
                qcu.applyCloversQcu(
                    clover_odd_arg, clover_odd_inv_arg, gauge_arg,
                    set_ptrs_arg, params_arg)
            params[PARITY] = 1
            params[SET_PLAN] = PLAN_SOLVER
            stage = time.perf_counter()
            if supplied_null_vectors is None:
                status = qcu.applyMultigridBuildNullVectorsQcu(
                    null_arg, gauge_arg, clover_even_arg, clover_odd_arg,
                    clover_even_inv_arg, clover_odd_inv_arg, set_ptrs_arg,
                    params_arg, E, e,
                    *fine_odd, *coarse_lattice, max(1, nv_iters), seed,
                    NV_TOL_DEFAULT)
                if status != 0:
                    raise RuntimeError(
                        f"KUPL null-vector setup failed: {status}")
            timings["null_vector_seconds"] = time.perf_counter() - stage
            if os.environ.get("PYQCU_MG_BLOCK_ORTHO", "1") not in ("0", ""):
                # QUDA block_orthogonalize parity: orthonormalise the coarse
                # basis inside every aggregation block (the builder only does
                # a global Gram-Schmidt).  Required for P^dag P = I per block,
                # which is what MG::verify's (1 - P P^dag) v check enforces.
                stage = time.perf_counter()
                flat_null = null_vectors.reshape(E, e, *fine_odd)
                blocked_ortho = np.empty_like(null_vectors)
                status = qcu.applyMultigridLocalOrthogonalizeQcu(
                    NumpyTensor(flat_null), NumpyTensor(blocked_ortho),
                    E, e, *fine_odd, *coarse_lattice, int(params[DATA_TYPE]))
                if status != 0:
                    raise RuntimeError(
                        f"KUPL block orthogonalisation failed: {status}")
                null_vectors = blocked_ortho
                null_arg = NumpyTensor(null_vectors)
                timings["block_ortho_seconds"] = (
                    time.perf_counter() - stage)
            stage = time.perf_counter()
            status = qcu.applyMultigridBuildStencilLocalQcu(
                sitting_arg, hop_nn_arg, hop_diag_arg, null_arg, gauge_arg,
                clover_even_arg, clover_odd_arg, clover_even_inv_arg,
                clover_odd_inv_arg, set_ptrs_arg, params_arg, E, e,
                *fine_odd, *coarse_lattice, local_stencil_window,
                local_stencil_batch_size)
            if status != 0:
                raise RuntimeError(f"KUPL stencil setup failed: {status}")
            timings["stencil_seconds"] = time.perf_counter() - stage
            if validate_galerkin:
                stage = time.perf_counter()
                rng = np.random.default_rng(941)
                coarse_vector = (
                    rng.normal(size=(E, *coarse_lattice)) +
                    1j * rng.normal(size=(E, *coarse_lattice))).astype(dtype)
                prolonged = np.empty((e, *fine_odd), dtype=dtype)
                schur_vector = np.empty_like(prolonged)
                restricted = np.empty_like(coarse_vector)
                stencil_vector = np.empty_like(coarse_vector)
                qcu.applyMultigridProLongQcu(
                    NumpyTensor(prolonged), NumpyTensor(coarse_vector),
                    null_arg, set_ptrs_arg, params_arg)
                qcu.applyCloverBistabCgDslashQcu(
                    NumpyTensor(schur_vector), NumpyTensor(prolonged),
                    gauge_arg, clover_even_arg, clover_odd_arg,
                    clover_even_inv_arg, clover_odd_inv_arg, set_ptrs_arg,
                    params_arg)
                qcu.applyMultigridRestrictQcu(
                    NumpyTensor(restricted), NumpyTensor(schur_vector),
                    null_arg, set_ptrs_arg, params_arg)
                qcu.applyMultigridCoarseDslashWideQcu(
                    NumpyTensor(stencil_vector), NumpyTensor(coarse_vector),
                    sitting_arg, hop_nn_arg, hop_diag_arg, set_ptrs_arg,
                    params_arg)
                denominator = max(float(np.linalg.norm(restricted)), 1.0)
                galerkin_error = float(
                    np.linalg.norm(stencil_vector - restricted) / denominator)
                if (not np.isfinite(galerkin_error) or
                        galerkin_error > 2.0e-5):
                    difference = stencil_vector - restricted
                    site_difference = np.linalg.norm(
                        difference.reshape(E, -1), axis=0)
                    site_reference = np.linalg.norm(
                        restricted.reshape(E, -1), axis=0)
                    worst_site = int(np.argmax(site_difference))
                    worst_coordinate = np.unravel_index(
                        worst_site, coarse_lattice)
                    raise RuntimeError(
                        f"KUPL C++ stencil Galerkin error "
                        f"{galerkin_error:.3e} worst={worst_coordinate} "
                        f"diff_norm={site_difference[worst_site]:.3e} "
                        f"reference_norm={site_reference[worst_site]:.3e}")
                timings["galerkin_validation_seconds"] = (
                    time.perf_counter() - stage)
        finally:
            os.environ.pop("PYQCU_MG_BOUNDARY_POS", None)
            qcu.applyEndQcu(set_ptrs_arg, params_arg)
        values = (null_vectors, hop_nn, hop_diag, sitting)
    else:
        raise ValueError(f"unsupported build device {device_name!r}")

    null_vectors, hop_nn, hop_diag, sitting = values
    gram_error = 0.0
    if supplied_null_vectors is None:
        columns = null_vectors.reshape(
            E, e, coarse_nv[0], block_nv[0], coarse_nv[1], block_nv[1],
            coarse_nv[2], block_nv[2], coarse_nv[3], block_nv[3]
        ).transpose(2, 4, 6, 8, 0, 1, 3, 5, 7, 9).reshape(
            int(np.prod(coarse_nv)), E,
            e * int(np.prod(block_nv)))
        gram = columns.conj() @ np.swapaxes(columns, 1, 2)
        gram_error = float(np.max(np.abs(
            gram - np.eye(E, dtype=complex))))
        if not np.isfinite(gram_error) or gram_error > 1.0e-4:
            raise RuntimeError(f"MG null-vector Gram error {gram_error:.3e}")
    if verbose:
        print(
            "PYQCU::CXX::MG_SETUP:\n "
            f"device={device_name} method=CXX_NULL_STENCIL "
            f"fine_odd={fine_odd} "
            f"coarse={coarse_nv if a_basis else coarse_lattice} "
            f"gram={gram_error:.3e} galerkin={galerkin_error:.3e} "
            f"seconds={time.perf_counter()-stage_started:.3f}",
            flush=True)
    if setup_stats is not None:
        _asset_timings = dict(timings)
        if supplied_null_vectors is not None:
            # The caller already built the null basis (in-run path) and
            # recorded its real wall time in setup_stats["null_vector_seconds"].
            # The no-op branch above would otherwise overwrite it with ~1e-6 s
            # (2026-12-17 reporting bug: report showed 7.9e-7 s while
            # null_vector_total_seconds was 3.2 s).
            _asset_timings.pop("null_vector_seconds", None)
        setup_stats.update({
            "method": "cxx-null-vector+local-33-stencil",
            "backend": (
                "cuda-qcu-cxx" if device_name.startswith("cuda")
                else "kupl-qcu-cxx"),
            "fine_odd": list(fine_odd),
            "fine_full": list(fine_full),
            "null_basis": "A" if a_basis else "S",
            "coarse": list(coarse_nv),
            "local_stencil_window": 8,
            "local_stencil_batch_size": int(local_stencil_batch_size),
            "gram_max_abs_error": gram_error,
            "galerkin_relative_error": galerkin_error,
            "null_vectors_supplied": supplied_null_vectors is not None,
            "left_null_vectors_supplied":
                supplied_null_vectors_left is not None,
            "galerkin_validated": bool(validate_galerkin),
            **_asset_timings,
            "seconds": time.perf_counter() - stage_started,
        })
    returned = tuple([value] for value in values)
    if return_left:
        returned = returned + ([left_value],)
    return returned


def load_coarse_assets(path: Path, dtype: np.dtype,
                       starts: tuple[int, int, int, int] | None = None,
                       local_shape: tuple[int, int, int, int] | None = None,
                       with_left: bool = False):
    """Load the backend-neutral ``lonv/hnn/hdg/sit`` 33-tensor cache.

    ``with_left=True`` additionally returns the left null vectors ``lonv_l``
    (Petrov-Galerkin pair, A_c = U^dag S V).  Caches written before that pair
    existed do not carry the dataset; the caller then gets ``None``.
    """
    if with_left:
        try:
            values = load_legacy_mg_cache_slab(
                path, dtype, starts=starts, local_shape=local_shape,
                names=("lonv", "lonv_l", "hnn", "hdg", "sit"))
        except ValueError:
            values = load_legacy_mg_cache_slab(
                path, dtype, starts=starts, local_shape=local_shape)
            values["lonv_l"] = None
    else:
        values = load_legacy_mg_cache_slab(
            path, dtype, starts=starts, local_shape=local_shape)
    # Match build_coarse_assets(): each return value is a per-level sequence.
    # Returning the raw 10-D array makes callers interpret its E axis as levels.
    assets = ((values["lonv"],), (values["hnn"],), (values["hdg"],),
              (values["sit"],))
    if with_left:
        left = values.get("lonv_l")
        assets = assets + ((None if left is None else (left,)),)
    return assets


def write_coarse_assets(path: Path, null_vectors, hop_nn, hop_diag, sitting,
                        null_vectors_left=None):
    datasets = {
        "lonv": null_vectors, "hnn": hop_nn,
        "hdg": hop_diag, "sit": sitting,
    }
    if null_vectors_left is not None:
        datasets["lonv_l"] = null_vectors_left
    write_legacy_mg_assets(path, datasets)


def _slice_last4(array: np.ndarray, starts: tuple[int, int, int, int],
                 local_shape: tuple[int, int, int, int]) -> np.ndarray:
    values = np.asarray(array)
    if values.ndim < 4:
        raise ValueError(f"expected at least four lattice axes, got {values.shape}")
    slices = [slice(None)] * (values.ndim - 4)
    slices.extend(
        slice(int(starts[axis]), int(starts[axis] + local_shape[axis]))
        for axis in range(4))
    return np.ascontiguousarray(values[tuple(slices)])


def _read_local_slab(path_value, starts: tuple[int, int, int, int],
                     local_shape: tuple[int, int, int, int], *,
                     hdf5_mpio: bool = False, comm=None,
                     slab_dir: Path | None = None, rank: int = 0):
    """Read only this rank's HDF5 hyperslab (dataset ``data``, last four axes).

    Observed (remote L48, 2026-11-17): this is a rank-local hyperslab, never a
    full-file read, but the canonical file is one *contiguous* dataset with
    ``t`` fastest, so splitting ``t`` leaves 3,981,312 elementary 384 B runs
    per rank (10,380 ``pread`` calls, +3.56x bytes read).  The shared ``dtfs``
    client also stalls intermittently (same file and node: 43.8 s vs 276.8 s),
    which is why ``slab_dir`` (contiguous ``rank_XXXX.h5``) is the preferred
    input path.  ``hdf5_mpio`` cannot fix this here: the remote h5py is built
    without MPI support.
    """
    if slab_dir is not None:
        slab_path = Path(slab_dir) / f"rank_{int(rank):04d}.h5"
        if not slab_path.is_file():
            raise FileNotFoundError(slab_path)
        import h5py

        with h5py.File(slab_path, "r") as handle:
            value = np.ascontiguousarray(handle["data"][...])
        if tuple(value.shape[-4:]) != tuple(local_shape):
            raise ValueError(
                f"slab {slab_path} trailing shape {value.shape[-4:]} != "
                f"{tuple(local_shape)}")
        return value
    if path_value is None:
        return None
    path = resolve_path(path_value, resolve_path(None, path_value))
    if path.suffix not in (".h5", ".hdf5"):
        return None
    import h5py

    selection = (Ellipsis,) + tuple(
        slice(int(start), int(start) + int(count))
        for start, count in zip(starts, local_shape))
    open_kwargs = {}
    if hdf5_mpio:
        if comm is None:
            raise ValueError("collective HDF5 read requires an MPI communicator")
        open_kwargs = {"driver": "mpio", "comm": comm}
    with h5py.File(path, "r", **open_kwargs) as handle:
        return np.ascontiguousarray(handle["data"][selection])


def _rank_geometry(lattice: tuple[int, int, int, int],
                   grid: tuple[int, int, int, int], rank: int):
    if int(np.prod(grid)) < rank + 1:
        raise ValueError(f"rank {rank} is outside process grid {grid}")
    if any(lattice[axis] % grid[axis] for axis in range(4)):
        raise ValueError(f"lattice {lattice} is not divisible by grid {grid}")
    local = tuple(lattice[axis] // grid[axis] for axis in range(4))
    if any(extent % 2 for extent in local):
        raise ValueError(f"KUPL CHROMA layout requires even local dims: {local}")
    coordinate = tuple(
        int(value) for value in np.unravel_index(rank, grid, order="C"))
    starts = tuple(coordinate[axis] * local[axis] for axis in range(4))
    return coordinate, local, starts


def build_mixed_coarse_set(qcu, gauge_full, local_lattice, mass, kappa, csw,
                           args, params, set_ptrs, grid, rank, size,
                           coarse_stencils=None):
    """Build/register the c64 coarse ``LatticeSet`` for ``--mixed-coarse``.

    The c128 solve references it through the registry-key slots 48/49 and the
    c64 stencils 50/51/52; the c64 set stays registered until the caller's
    solve finishes and must then be released with ``applyEndQcu``.
    """
    from pyqcu.kupl import define as kupl_define

    if int(args.levels) != 2:
        raise ValueError("--mixed-coarse requires --levels 2")
    dtype = np.dtype(np.complex64)
    if gauge_full is None:
        # Distributed/slab path: reuse the already-built c128 coarse basis at
        # c64 precision.  This is the QUDA "sloppy" composition (same basis,
        # lower precision) and needs no full-gauge replica on each rank.  The
        # c64 set is registered per rank; the C++ coarse halo keys on the
        # process grid.  Exercised on 4 ranks (2026-12-13 boundary-phase fix;
        # 12-14 HEAD verify 0 / 8.58e-13) and on the 8-rank production bed.
        if (coarse_stencils is None or len(coarse_stencils) < 4
                or not coarse_stencils[1]):
            raise ValueError(
                "--mixed-coarse needs either a full gauge or the c128 coarse "
                "stencils for the shared-basis c64 path; run with --restart > 0")
        params64, argv64, set_ptrs64 = make_params(
            local_lattice, mass, args.atol, csw, dtype, args.max_iter,
            grid=grid, rank=rank, size=size)
        params64[kupl_define._MG_NUM_LEVEL_] = int(args.levels)
        params64_t = NumpyTensor(params64)
        argv64_t = NumpyTensor(argv64)
        set_ptrs64_t = NumpyTensor(set_ptrs64)
        qcu.applyInitQcu(set_ptrs64_t, params64_t, argv64_t)
        hop_nn = np.ascontiguousarray(np.asarray(
            coarse_stencils[1][0], dtype=dtype))
        hop_diag = np.ascontiguousarray(np.asarray(
            coarse_stencils[2][0], dtype=dtype))
        sitting = np.ascontiguousarray(np.asarray(
            coarse_stencils[3][0], dtype=dtype))
        params[kupl_define._MG_LEVEL1_DATA_TYPE_] = kupl_define._LAT_C64_
        set_ptrs[kupl_define._SET_PTRS_COARSE64_SET_PTRS_] = int(
            set_ptrs64.ctypes.data)
        set_ptrs[kupl_define._SET_PTRS_COARSE64_PARAMS_] = int(
            params64.ctypes.data)
        set_ptrs[kupl_define._SET_PTRS_COARSE64_HNN_] = int(
            hop_nn.ctypes.data)
        set_ptrs[kupl_define._SET_PTRS_COARSE64_HDG_] = int(
            hop_diag.ctypes.data)
        set_ptrs[kupl_define._SET_PTRS_COARSE64_SIT_] = int(
            sitting.ctypes.data)
        return {
            "params": params64, "argv": argv64, "set_ptrs": set_ptrs64,
            "params_t": params64_t, "argv_t": argv64_t,
            "set_ptrs_t": set_ptrs64_t, "assets": None, "clovers": None,
            "hop_nn": hop_nn, "hop_diag": hop_diag, "sitting": sitting,
        }
    gauge64 = qcu_gauge_to_kupl(gauge_full.astype(dtype, copy=False))
    params64, argv64, set_ptrs64 = make_params(
        local_lattice, mass, args.atol, csw, dtype, args.max_iter,
        grid=grid, rank=rank, size=size)
    params64[kupl_define._MG_NUM_LEVEL_] = int(args.levels)
    params64_t = NumpyTensor(params64)
    argv64_t = NumpyTensor(argv64)
    set_ptrs64_t = NumpyTensor(set_ptrs64)
    qcu.applyInitQcu(set_ptrs64_t, params64_t, argv64_t)
    shape = (4, 3, 4, 3, *local_lattice[:3], local_lattice[3] // 2)
    clovers = [np.empty(shape, dtype=dtype) for _ in range(4)]
    params64[SET_PLAN] = PLAN_CLOVER
    for parity in (0, 1):
        params64[PARITY] = parity
        qcu.applyCloversQcu(
            NumpyTensor(clovers[2 * parity]),
            NumpyTensor(clovers[2 * parity + 1]),
            NumpyTensor(gauge64), set_ptrs64_t, params64_t)
    assets = build_coarse_assets(
        gauge_full.astype(dtype, copy=False), local_lattice, mass, kappa,
        csw, dtype, int(args.levels), list(args.dof[:int(args.levels)]),
        list(args.mg_grid), args.nv_iters, args.seed, verbose=False,
        device_name="cpu", gauge_parity=gauge64,
        clover_assets=tuple(clovers),
        boundary_phase=tuple(args.boundary_phase))
    hop_nn = np.ascontiguousarray(assets[1][0])
    hop_diag = np.ascontiguousarray(assets[2][0])
    sitting = np.ascontiguousarray(assets[3][0])
    params[kupl_define._MG_LEVEL1_DATA_TYPE_] = kupl_define._LAT_C64_
    set_ptrs[kupl_define._SET_PTRS_COARSE64_SET_PTRS_] = int(
        set_ptrs64.ctypes.data)
    set_ptrs[kupl_define._SET_PTRS_COARSE64_PARAMS_] = int(
        params64.ctypes.data)
    set_ptrs[kupl_define._SET_PTRS_COARSE64_HNN_] = int(
        hop_nn.ctypes.data)
    set_ptrs[kupl_define._SET_PTRS_COARSE64_HDG_] = int(
        hop_diag.ctypes.data)
    set_ptrs[kupl_define._SET_PTRS_COARSE64_SIT_] = int(
        sitting.ctypes.data)
    return {
        "params": params64, "argv": argv64, "set_ptrs": set_ptrs64,
        "params_t": params64_t, "argv_t": argv64_t,
        "set_ptrs_t": set_ptrs64_t, "assets": assets, "clovers": clovers,
        "hop_nn": hop_nn, "hop_diag": hop_diag, "sitting": sitting,
    }


def main(argv=None) -> int:
    global NV_TOL_DEFAULT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--grid", nargs=4, type=int, default=None,
                        help="MPI process grid; default: one rank in x")
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"),
        help="four-direction global boundary phase (x,y,z,t).  KUPL reads it "
             "when it builds the lattice geometry, so this sets "
             "KUPL_BOUNDARY_PHASE for this process before any applyInitQcu")
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None,
        help="QUDA-style convenience alias for --boundary-phase 1 1 1 PT")
    parser.add_argument("--mass", type=float, default=None)
    parser.add_argument("--csw", type=float, default=None)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument(
        "--strict-acceptance", action="store_true",
        help="gate the reported PASS/FAIL on atol alone (production policy)")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    # Before interpreting any sweep over the four knobs below (--levels,
    # --restart, --mg-grid, --coarse-tol-factor), assert that the recorded
    # configuration equals the requested one: a row that still reports the
    # default value means the knob never reached the solver.  Learned on
    # 2026-11-24 - job 2238157 ran six named points as one identical point
    # because pyqcu.test's Case dropped restart/mg_grid/coarse_tol_factor.
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 2, 2, 2, 2))
    parser.add_argument("--mg-grid", nargs=4, type=int, default=DEFAULT_BLOCK)
    parser.add_argument(
        "--restart", type=int, default=5,
        help="coarse-level BiCGStab restart length; a non-zero value is also "
             "what enables the hierarchy, and 0 selects the optimized "
             "parity-Schur BiCGStab (no MG preconditioner)")
    parser.add_argument("--coarse-max-iter", type=int, default=200)
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e4)
    parser.add_argument("--nv-iters", type=int, default=2)
    parser.add_argument(
        "--nv-tol", type=float, default=NV_TOL_DEFAULT,
        help="near-null vector inverse-iteration tolerance (the QUDA setup_tol analogue; default 1e-2).  Tighter tolerances build a better coarse space at the cost of setup time.")
    # Observed (L48, 2026-11-17): reuse the cache instead of rebuilding it.  A
    # 16-rank E=2 (`--dof 12 2`) build measured 1.276 GiB and 1741.9 s of
    # builder, there is no matching 32r/two-node cache yet, and break-even
    # against the no-cache baseline is ~24 solves.
    parser.add_argument("--coarse-cache", type=Path, default=None,
                        help="load lonv/hnn/hdg/sit instead of rebuilding setup")
    parser.add_argument("--write-coarse-cache", type=Path, default=None)
    parser.add_argument(
        "--reuse-lonv", type=Path, default=None,
        help="multi-rank export reuses the null vectors of this cache instead "
             "of rebuilding them (reproduces a reference stencil bit for bit)")
    parser.add_argument(
        "--skip-export-galerkin", action="store_true",
        help="skip the in-band Galerkin self-check of each rank's overlap patch")
    parser.add_argument("--build-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--seed-null-from-source", action="store_true",
        help="inject the source field as the first null vector (column 0) "
             "and a seeded random field as column 1, instead of inverse "
             "iteration (1-rank local path only). The coarse space then "
             "contains the source direction, single-rank experiment arm.")
    parser.add_argument(
        "--mu-pre", type=int, default=None, metavar="N",
        help="MR pre-smoothing steps per preconditioner application "
             "(params[56], CUDA's _MG_MU_PRE_).  Omitted leaves the slot at "
             "0 (backend default: 4 for an explicit mode word, 0 for the "
             "zero-word default); 0 disables pre-smoothing (stored as -1, "
             "CUDA's worker sentinel); a positive value is used as written.")
    parser.add_argument(
        "--mu-post", type=int, default=None, metavar="N",
        help="MR post-smoothing steps, encoded in outer-mode bits 16..23 as "
             "N+1 (CUDA's packing).  Omitted leaves the field unset (zero "
             "word -> 20, explicit mode -> 0); N in 0..254 is encoded "
             "explicitly and, with --outer default, also writes the implied "
             "FGMRES|MR bits so the word matches CUDA's worker.")
    parser.add_argument("--no-deflate", action="store_true")
    parser.add_argument(
        "--outer", choices=("default", "fgmres", "ca-gcr", "bicgstab-l"), default="default",
        help="outer-solver mode word written to params[54].\n"
             "  default (0):     zero word -> C++ fills FGMRES(10)|MR|post20 (CUDA default)\n"
             "  fgmres  (1):     right-preconditioned FGMRES(10) (MR named by --smoother)\n"
             "  ca-gcr  (8):     **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。\n"
             "                   Communication-avoiding block GCR (ca_gcr_solve)\n"
             "  bicgstab-l (128): BiCGStab(2) outer (CUDA run_bicgstab_l, mutually exclusive with fgmres/ca-gcr)\n"
             "There is no plain BiCGStab outer option: the in-loop BiCGStab\n"
             "corrector was deleted on 2026-11-25. CUDA's CG bit is still refused\n"
             "by the C++ gate.")
    parser.add_argument(
        "--smoother", choices=("mr", "chebyshev"), default="mr",
        help="smoother named in the outer-mode word (default mr, matching "
             "CUDA's worker).  chebyshev writes _MG_MODE_CHEBYSHEV_(4) and "
             "replaces the fine pre-smoother and the inner-level pre/post "
             "smoothers; the fine post-smoother stays MR (CUDA parity).")
    parser.add_argument("--cycle", choices=("v", "w", "f", "k"), default="v",
        help="coarse cycle kind written into the outer-mode word (W=16, "
             "F=32, K=64; mutually exclusive).  Default v writes no bit.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--local-stencil", action="store_true")
    parser.add_argument("--local-stencil-batch", type=int, default=4)
    parser.add_argument(
        "--legacy-layout", choices=("auto", "odd-schur", "full-site"),
        default="auto",
        help="canonical input layout used by the KUPL Legacy MG ABI")
    parser.add_argument("--gauge", default=None)
    parser.add_argument(
        "--gauge-sha256", default=None,
        help="whole-file SHA256 for a LIME --gauge; rank 0 verifies it once "
             "and every rank reads only its own QDP slab")
    parser.add_argument("--source", default=None)
    parser.add_argument(
        "--mixed-coarse", action="store_true",
        help=("G10: c128-fine/c64-coarse Legacy hierarchy.  Requires --levels 2.  "
              "With a file-backed gauge the c64 coarse set/stencils are built in this "
              "process; with a c64 ranked --coarse-cache the shared c64 basis is "
              "upcast for the c128 hierarchy vectors and cast back for the c64 "
              "coarse operator (multi-rank verified)."))
    parser.add_argument(
        "--num-src", type=int, default=1,
        help=("number of right-hand sides solved on one hierarchy/setup.  "
              ">1 requires an HDF5 --source whose data has a leading batch "
              "axis [B,4,3,x,y,z,t]; each RHS is solved on the same "
              "applyInitQcu context and gets its own true residual."))
    # Preferred over the global --gauge/--source files for large lattices: a
    # slab directory skips the 384 B-request hyperslab pattern described in
    # _read_local_slab.
    parser.add_argument("--gauge-slab-dir", type=Path, default=None,
                        help="directory of contiguous rank_XXXX.h5 gauge slabs")
    parser.add_argument("--source-slab-dir", type=Path, default=None,
                        help="directory of contiguous rank_XXXX.h5 source slabs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-independent-residual", action="store_true",
        help="skip the expensive Python full-operator residual for timing scans")
    parser.add_argument(
        "--init-guess", default=None,
        help="HDF5 solution in the global QCU [4,3,x,y,z,t] layout used as the "
             "initial guess (warm start, params[57]=1); the two-stage "
             "mixed-precision recipe runs a c64 stage first and passes its "
             "output here to a c128 stage.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default="performance_kupl_multigrid.json")
    args = parser.parse_args(argv)
    NV_TOL_DEFAULT = float(args.nv_tol)
    from pyqcu._multigrid_warnings import warn_deprecated_outer_solver
    warn_deprecated_outer_solver(args.outer, backend="kupl",
                                 context="simple/kupl_multigrid")
    # The ranked cache root is a FILE (HDF5 manifest); per-rank slices live in
    # ``<root>.d``.  A directory was passed here once and
    # ``write_legacy_mg_ranked_cache`` only failed after a rank had already
    # entered a collective, hanging the others until the job timeout
    # (75282718: IsADirectoryError, 900 s wasted).  Fail before any MPI work.
    for _name in ("coarse_cache", "write_coarse_cache"):
        _value = getattr(args, _name, None)
        if _value is not None and Path(_value).expanduser().is_dir():
            parser.error(
                f"--{_name.replace('_', '-')} must be an HDF5 file path, not "
                f"a directory {str(_value)!r}; rank slices are written to "
                f"<path>.d")
    from pyqcu import tools as _tools
    args.boundary_phase = _tools.normalize_boundary_phase(
        args.boundary_phase if args.boundary_phase is not None
        else (None if args.t_boundary is None
              else (1, 1, 1, int(args.t_boundary))))
    # KUPL reads the four-direction phase from the environment when
    # make_geometry() runs (applyInitQcu).  Set it before any QCU call so the
    # lattice geometry, the null-vector builder, the 33-tensor stencil builder
    # and the solve all see the same operator.  Set it for both choices: an
    # inherited KUPL_BOUNDARY_PHASE would otherwise silently disagree with the
    # phase this driver records in the cache identity and uses for the
    # independent residual.
    os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
        str(int(value)) for value in args.boundary_phase)

    backend = kupl_backend()
    if isinstance(backend, Exception):
        print(json.dumps({"status": "SKIP", "reason": str(backend)}))
        return 0
    qcu = backend
    if args.levels not in (1, 2) or len(args.dof) < args.levels:
        parser.error(
            "--levels is the number of LEVELS THIS BUILDER CONSTRUCTS, and it "
            "constructs precisely one coarse transition, so 2 is the maximum "
            "(1 disables the coarse space).  --dof needs one entry per level.  A "
            "deeper hierarchy is not built here: transition 1 comes from this "
            "tool (its C++ builder has the gauge and the Clover terms) and every "
            "transition above it comes from "
            "python -m pyqcu.testing.simple.mg_transition, which probes the "
            "parent's 33-tensor stencil.  Run the hierarchy with "
            "`python -m pyqcu.test --mg-levels N --cache-dir <L1> "
            "--coarse-cache-level <L2> ...`.")
    lattice = tuple(args.lat)
    if lattice[3] % 2:
        parser.error("KUPL requires an even time extent")
    comm = MPI.COMM_WORLD if MPI is not None else None
    rank = int(comm.Get_rank()) if comm is not None else 0
    size = int(comm.Get_size()) if comm is not None else 1
    grid = tuple(args.grid) if args.grid is not None else (size, 1, 1, 1)
    if int(np.prod(grid)) != size:
        parser.error(f"--grid {grid} must contain {size} ranks")
    coordinate, local_lattice, local_starts = _rank_geometry(
        lattice, grid, rank)
    if (args.levels > 1 and args.restart != 0
            and args.coarse_cache is None):
        try:
            mg_coarse_geometry(local_lattice, args.mg_grid)
        except ValueError as exc:
            parser.error(str(exc))
    if (size > 1 and args.levels > 1 and args.restart != 0
            and args.coarse_cache is None
            and args.write_coarse_cache is None):
        # Only a run that actually HAS a coarse space needs a cache.  `use_coarse`
        # below is `levels > 1 and restart != 0`, so a one-level arm is a plain
        # solve and was wrongly refused here - which made a multi-rank baseline at
        # restart != 0 impossible through this entry.
        parser.error(
            "multi-rank coarse-correction mode requires a global --coarse-cache "
            "or --write-coarse-cache (rank-local export)")
    if size > 1 and args.write_coarse_cache is not None:
        if args.build_device != "cpu":
            parser.error(
                "multi-rank coarse-cache export currently requires "
                "--build-device cpu (the KUPL C++ local 33-stencil builder)")
        if args.levels < 2 or args.restart == 0:
            parser.error(
                "multi-rank coarse-cache export requires --levels 2 and "
                "--restart != 0")
    if args.reuse_lonv is not None and not (
            size > 1 and args.write_coarse_cache is not None):
        parser.error(
            "--reuse-lonv applies to the multi-rank coarse-cache export "
            "(--write-coarse-cache with more than one rank)")
    dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)
    hdf5_mpio_read = _hdf5_mpio_read_enabled(comm)
    # Observed (L48, 2026-11-17): `input_prebind_seconds` is KUPL
    # applyInitQcu/register work (MPI topology plus scratch allocation, then
    # torn down again), not a second read of the inputs and not overlapped
    # with them.
    input_prebind_seconds = 0.0
    if (_environment_enabled("KUPL_NUMA_BIND")
            and not _environment_enabled("KUPL_SKIP_INPUT_PREBIND")):
        started = time.perf_counter()
        prebind_kupl_inputs(
            qcu, local_lattice,
            float(args.mass if args.mass is not None else DEFAULT_MASS),
            args.atol, float(args.csw if args.csw is not None else 1.0), dtype,
            args.max_iter, grid, rank, size)
        input_prebind_seconds = time.perf_counter() - started
    input_read_started = time.perf_counter()
    gauge_full = None
    gauge_slab_dir = (
        resolve_path(args.gauge_slab_dir, args.gauge_slab_dir)
        if args.gauge_slab_dir is not None else None)
    gauge_local = _read_local_slab(
        args.gauge, local_starts, local_lattice,
        hdf5_mpio=hdf5_mpio_read, comm=comm,
        slab_dir=gauge_slab_dir, rank=rank)
    if gauge_local is None:
        if args.gauge_sha256:
            # Production LIME path: one rank hashes the whole file and
            # broadcasts the digest; every rank then memory-maps only its own
            # QDP slab.  The SciDAC checksum covers the global field and costs
            # minutes at L64, so the whole-file SHA256 replaces it.
            from pyqcu.testing.simple._lime import read_lime_gauge_slab
            from pyqcu.testing.simple.mpi._common import (
                is_lime_file, lime_metadata)

            gauge_path = (resolve_path(args.gauge, resolve_path(None, args.gauge))
                          if args.gauge is not None else None)
            if gauge_path is None or not is_lime_file(gauge_path):
                raise ValueError(
                    "--gauge-sha256 requires a LIME --gauge")
            expected_sha = str(args.gauge_sha256).strip().lower()
            actual_sha = file_sha256(gauge_path) if rank == 0 else None
            if comm is not None:
                actual_sha = str(comm.bcast(actual_sha, root=0))
            else:
                actual_sha = str(actual_sha)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"gauge file sha256 mismatch: {actual_sha} != "
                    f"{expected_sha}")
            gauge_local = qdp_gauge_to_qcu(
                read_lime_gauge_slab(
                    gauge_path, local_starts, local_lattice))
            metadata = lime_metadata(gauge_path)
        else:
            gauge_full, metadata = load_gauge(args.gauge, lattice, dtype)
            gauge_local = _slice_last4(
                gauge_full, local_starts, local_lattice)
    else:
        gauge_local = gauge_local.astype(dtype, copy=False)
        if args.gauge is not None:
            metadata = read_h5_metadata(
                resolve_path(args.gauge, resolve_path(None, args.gauge)))
        else:
            # Slab-only mode: optional attrs provide mass/csw defaults; the
            # lattice and dtype come from --lat/--dtype.
            slab_path = Path(gauge_slab_dir) / f"rank_{int(rank):04d}.h5"
            metadata = (read_h5_metadata(slab_path)
                        if slab_path.is_file() else {})
    gauge_read_seconds = time.perf_counter() - input_read_started
    gauge = qcu_gauge_to_kupl(gauge_local)
    num_src = int(getattr(args, "num_src", 1))
    if num_src < 1:
        parser.error("--num-src must be >= 1")
    source_read_started = time.perf_counter()
    if num_src > 1:
        # Multi-RHS: the HDF5 source carries a leading batch axis and every
        # rank reads its own spatial slab from each member, so the B solves
        # share one gauge/Clover/hierarchy setup (the production MRHS path).
        if args.source_slab_dir is not None:
            raise ValueError(
                "--num-src > 1 does not support --source-slab-dir")
        if args.source is None:
            raise ValueError("--num-src > 1 requires an HDF5 --source")
        source_path = resolve_path(
            args.source, Path(args.source).expanduser())
        if source_path.suffix.lower() not in (".h5", ".hdf5"):
            raise ValueError(
                "--num-src > 1 requires an HDF5 --source with data "
                "[B,4,3,x,y,z,t]")
        import h5py
        spatial = tuple(
            slice(int(local_starts[axis]),
                  int(local_starts[axis] + local_lattice[axis]))
            for axis in range(4))
        with h5py.File(source_path, "r") as handle:
            data = handle["data"]
            if data.ndim != 7 or int(data.shape[0]) < num_src:
                raise ValueError(
                    f"batch source data must be [B,4,3,x,y,z,t] with B >= "
                    f"{num_src}, got {tuple(data.shape)}")
            batch = np.ascontiguousarray(
                data[(slice(0, num_src), slice(None), slice(None), *spatial)],
                dtype=dtype)
        source_locals = [np.ascontiguousarray(batch[index])
                         for index in range(num_src)]
    else:
        source_local = _read_local_slab(
            args.source, local_starts, local_lattice,
            hdf5_mpio=hdf5_mpio_read, comm=comm,
            slab_dir=(resolve_path(args.source_slab_dir, args.source_slab_dir)
                      if args.source_slab_dir is not None else None),
            rank=rank)
        if source_local is None:
            source_full = load_source(args.source, lattice, args.seed, dtype)
            source_local = _slice_last4(
                source_full, local_starts, local_lattice)
        else:
            source_local = source_local.astype(dtype, copy=False)
        source_locals = [source_local]
    source_read_seconds = time.perf_counter() - source_read_started
    sources = [qcu_fermion_to_kupl(value) for value in source_locals]
    source = sources[0]
    if args.init_guess is not None:
        guess_local = _read_local_slab(
            args.init_guess, local_starts, local_lattice)
        if guess_local is None:
            raise ValueError("--init-guess must be an HDF5 solution file")
        if num_src > 1:
            raise ValueError(
                "--init-guess is not supported with --num-src > 1")
        solution = qcu_fermion_to_kupl(
            guess_local.astype(dtype, copy=False))
        solutions = [solution]
    else:
        solutions = [np.zeros_like(value) for value in sources]
        solution = solutions[0]
    clover_shape = (4, 3, 4, 3, *local_lattice[:3], local_lattice[3] // 2)
    clover_even = np.empty(clover_shape, dtype=dtype)
    clover_odd = np.empty_like(clover_even)
    clover_even_inv = np.empty_like(clover_even)
    clover_odd_inv = np.empty_like(clover_even)
    mass = float(args.mass if args.mass is not None else metadata.get(
        "reference_mass", metadata.get("mass", DEFAULT_MASS)))
    csw = resolve_csw(args.csw, metadata)
    kappa = 1.0 / (2.0 * mass + 8.0)
    params, argv, set_ptrs = make_params(
        local_lattice, mass, args.atol, csw, dtype, args.max_iter,
        grid=grid, rank=rank, size=size)
    params[MG_NUM_LEVEL] = (
        args.levels if (args.levels > 1 and args.restart != 0) else 1)
    params[MG_USE_INIT_GUESS] = 1 if args.init_guess is not None else 0
    if args.mu_pre is not None:
        # CUDA worker semantics: 0 (or negative) disables pre-smoothing and
        # is stored as -1 because 0 means "unset" in the native backend.
        params[56] = int(args.mu_pre) if int(args.mu_pre) > 0 else -1
    smoother_bit = (MG_MODE_MR_SMOOTHER if args.smoother == "mr"
                    else MG_MODE_CHEBYSHEV)
    cycle_bit = {"v": 0, "w": 16, "f": 32, "k": 64}[args.cycle]
    outer_bits = {
        "default": 0,
        "fgmres": MG_MODE_FGMRES,
        "ca-gcr": MG_MODE_CA_GCR,
        "bicgstab-l": MG_MODE_BICGSTABL,
    }[args.outer]
    # The untouched zero word is left as 0 so the C++ applies CUDA's implied
    # FGMRES(10)|MR|post20 with zero pre-smoothing.  Any explicit choice that
    # makes the word nonzero must name the implied outer/smoother bits.
    if (args.outer != "default" or args.mu_post is not None or
            args.smoother != "mr" or cycle_bit != 0):
        if outer_bits == 0:
            outer_bits = MG_MODE_FGMRES
        outer_bits |= smoother_bit | cycle_bit
    params[MG_USE_OUTER_MODE] = outer_bits
    if args.mu_post is not None:
        if int(args.mu_post) < 0 or int(args.mu_post) > 254:
            parser.error("--mu-post must be in 0..254")
        params[MG_USE_OUTER_MODE] |= ((int(args.mu_post) + 1) << 16)
    if args.verbose:
        params[51] = 1
    wrapped = {
        name: NumpyTensor(array) for name, array in {
            "gauge": gauge, "source": source, "solution": solution,
            "even": clover_even, "odd": clover_odd,
            "even_inv": clover_even_inv, "odd_inv": clover_odd_inv,
            "params": params, "argv": argv, "set_ptrs": set_ptrs,
        }.items()
    }

    clover_assets = None
    if args.build_device == "cpu":
        clover_assets = (
            clover_even, clover_odd, clover_even_inv, clover_odd_inv)
        # Build the Clover terms once; build_coarse_assets() reuses these
        # arrays for its null-vector/stencil setup on the CPU backend. The
        # CUDA builder cannot reuse host arrays, so it keeps applying them
        # itself and the solver builds the host terms later as before.
        qcu.applyInitQcu(
            wrapped["set_ptrs"], wrapped["params"], wrapped["argv"])
        try:
            params[SET_PLAN] = PLAN_CLOVER
            params[PARITY] = 0
            qcu.applyCloversQcu(
                wrapped["even"], wrapped["even_inv"], wrapped["gauge"],
                wrapped["set_ptrs"], wrapped["params"])
            params[PARITY] = 1
            qcu.applyCloversQcu(
                wrapped["odd"], wrapped["odd_inv"], wrapped["gauge"],
                wrapped["set_ptrs"], wrapped["params"])
        finally:
            qcu.applyEndQcu(wrapped["set_ptrs"], wrapped["params"])

    use_coarse_assets = args.levels > 1 and args.restart != 0
    null_vectors, hop_nn, hop_diag, sitting = ((), (), (), ())
    builder_seconds = 0.0
    coarse_export = None
    coarse_source = "built" if use_coarse_assets else "unused: restart=0"
    cache_layout = args.legacy_layout
    coarse_starts = tuple(
        local_starts[axis] // args.mg_grid[axis] for axis in range(4))
    coarse_local = tuple(
        local_lattice[axis] // args.mg_grid[axis] for axis in range(4))
    if use_coarse_assets:
        started = time.perf_counter()
        gauge_file_digest = None
        gauge_canonical_digest = None
        if args.gauge is not None:
            gauge_path = resolve_path(
                args.gauge, Path(args.gauge).expanduser())
            if rank == 0:
                gauge_file_digest = file_sha256(gauge_path)
        # The canonical digest is required by legacy_mg_cache_identity() in
        # every case, not only for file-backed gauges: a generated gauge has no
        # file hash but its logical content still identifies the asset.  Keying
        # this on args.gauge alone left the digest None for generated gauges and
        # the identity builder then raised "requires a gauge SHA256", which made
        # a levels>=2 run impossible without --gauge.
        if rank == 0:
            if gauge_full is not None:
                gauge_canonical_digest = logical_array_sha256(gauge_full)
            elif args.gauge is not None:
                hash_gauge, _ = load_gauge(args.gauge, lattice, dtype)
                gauge_canonical_digest = logical_array_sha256(hash_gauge)
                del hash_gauge
        # The broadcast must run on EVERY rank: placing it inside
        # ``if rank == 0`` left rank>0 with a None digest (ValueError) while
        # rank 0 blocked in the collective, which looked like a very slow
        # builder and only surfaced as a per-run timeout.
        if comm is not None:
            gauge_file_digest = comm.bcast(gauge_file_digest, root=0)
            gauge_canonical_digest = comm.bcast(
                gauge_canonical_digest, root=0)
        cache_identity = legacy_mg_cache_identity(
            gauge_canonical_sha256=gauge_canonical_digest,
            **({
                "gauge_file_sha256": gauge_file_digest
            } if gauge_file_digest is not None else {}),
            lattice=lattice,
            dtype=dtype,
            mass=mass,
            csw=csw,
            dof=args.dof[:args.levels],
            mg_grid=args.mg_grid,
            nv_iters=args.nv_iters,
            seed=args.seed,
            boundary_phase=list(args.boundary_phase),
            # This builder uses the KUPL null-vector loop, which has been a real
            # inverse iteration since commit 0c4b62a6 (97508c6a only added the
            # per-pass renormalisation).  Declaring the revision
            # makes the artifact refuse a case that asks for a different builder;
            # an artifact that does not declare one cannot be told apart from the
            # old `v -= S^-1(S v)` (solver-noise) basis and is rejected by
            # pyqcu.test.  The CUDA builder deliberately does NOT declare it.
            # ``null_vector_builder()`` reads KUPL_NV_BUILDER so this manifest
            # names the loop the C++ actually ran (legacy-residual/1 when the
            # switch asks for the old one), in both the write and validate paths
            # below: the same `cache_identity` object is used for both.
            nv_builder=null_vector_builder(),
        )
        if args.coarse_cache is not None:
            cache_path = resolve_path(
                args.coarse_cache, Path(args.coarse_cache).expanduser())
            if not cache_path.is_file():
                raise FileNotFoundError(cache_path)
            ranked_cache = is_legacy_mg_ranked_cache(cache_path)
            # Shared-basis mixed path (c128 fine + c64 coarse, CUDA's
            # PYQCU_MG_COARSE_C64 composition): a c64 cache may drive a c128
            # solve when --mixed-coarse is selected.  Validate the manifest
            # against its own dtype, load c64, and upcast the transfer/stencil
            # arrays to c128 for the fine-side hierarchy (c64 values are
            # exactly representable in c128); build_mixed_coarse_set casts the
            # coarse stencils back to c64 for the coarse64 operator.
            cache_dtype = dtype
            if (getattr(args, "mixed_coarse", False) and
                    dtype == np.dtype(np.complex128)):
                _peek_dtype = None
                try:
                    _sidecar = cache_path.with_suffix(".json")
                    if _sidecar.is_file():
                        _peek_dtype = json.loads(
                            _sidecar.read_text(encoding="utf-8")).get(
                                "identity", {}).get("dtype")
                except Exception:
                    _peek_dtype = None
                if (_peek_dtype is not None and
                        np.dtype(_peek_dtype) == np.dtype(np.complex64)):
                    cache_dtype = np.dtype(np.complex64)
            validation_identity = cache_identity
            if cache_dtype != dtype:
                validation_identity = dict(cache_identity)
                validation_identity["dtype"] = "complex64"
                # The c64 builder hashes the c64-cast gauge as its canonical
                # digest while the c128 run hashes the c128 gauge; both are
                # the same field.  Fall back to the file digest, which is
                # dtype-independent, when the gauge is file-backed.
                if validation_identity.get("gauge_file_sha256") is not None:
                    validation_identity.pop("gauge_canonical_sha256", None)
            validation_error = None
            if ranked_cache:
                # Every rank proves its own hyperslab first; rank zero then
                # re-checks the manifest tiling of the whole cache.
                try:
                    validate_legacy_mg_cache(
                        cache_path, validation_identity,
                        verify_file_sha256=True,
                        verify_dataset_sha256=True, ranks=(rank,))
                    if rank == 0:
                        validate_legacy_mg_cache(
                            cache_path, validation_identity,
                            verify_file_sha256=True,
                            verify_dataset_sha256=False, ranks=())
                except (OSError, TypeError, ValueError) as exc:
                    validation_error = f"{type(exc).__name__}: {exc}"
                if comm is not None:
                    errors = comm.allgather(validation_error)
                    validation_error = next(
                        (item for item in errors if item is not None), None)
            else:
                if rank == 0:
                    try:
                        validate_legacy_mg_cache(
                            cache_path, validation_identity,
                            verify_file_sha256=True,
                            verify_dataset_sha256=True)
                    except (OSError, TypeError, ValueError) as exc:
                        validation_error = f"{type(exc).__name__}: {exc}"
                if comm is not None:
                    validation_error = comm.bcast(validation_error, root=0)
            if validation_error is not None:
                raise ValueError(
                    f"coarse cache identity validation failed: "
                    f"{validation_error}")
            cache_layout, coarse_local, coarse_starts = inspect_cache_layout(
                cache_path, lattice, list(args.mg_grid), list(grid),
                local_starts, args.legacy_layout)
            null_vectors, hop_nn, hop_diag, sitting = load_coarse_assets(
                cache_path, cache_dtype,
                starts=coarse_starts if size > 1 else None,
                local_shape=coarse_local if size > 1 else None)
            if cache_dtype != dtype:
                null_vectors = [
                    np.ascontiguousarray(value, dtype=dtype)
                    for value in null_vectors]
                hop_nn = [
                    np.ascontiguousarray(value, dtype=dtype)
                    for value in hop_nn]
                hop_diag = [
                    np.ascontiguousarray(value, dtype=dtype)
                    for value in hop_diag]
                sitting = [
                    np.ascontiguousarray(value, dtype=dtype)
                    for value in sitting]
            coarse_source = str(cache_path)
        elif size > 1:
            cache_output = resolve_path(
                args.write_coarse_cache,
                Path(args.write_coarse_cache).expanduser())
            if comm is not None:
                cache_output = Path(comm.bcast(str(cache_output), root=0))
            source_digest = None
            if args.source is not None and rank == 0:
                source_path = Path(args.source).expanduser()
                if source_path.is_file():
                    source_digest = file_sha256(source_path)
            if comm is not None:
                source_digest = comm.bcast(source_digest, root=0)
            reuse_lonv_path = None
            if args.reuse_lonv is not None:
                reuse_lonv_path = resolve_path(
                    args.reuse_lonv, Path(args.reuse_lonv).expanduser())
                if comm is not None:
                    reuse_lonv_path = Path(
                        comm.bcast(str(reuse_lonv_path), root=0))
                reuse_error = None
                if rank == 0:
                    try:
                        validate_legacy_mg_cache(
                            reuse_lonv_path, cache_identity,
                            verify_file_sha256=False,
                            verify_dataset_sha256=False, ranks=())
                    except (OSError, TypeError, ValueError) as exc:
                        reuse_error = f"{type(exc).__name__}: {exc}"
                if comm is not None:
                    reuse_error = comm.bcast(reuse_error, root=0)
                if reuse_error is not None:
                    raise ValueError(
                        f"--reuse-lonv identity validation failed: {reuse_error}")
            (null_vectors, hop_nn, hop_diag, sitting), export_timings, _ = \
                export_ranked_coarse_cache(
                    cache_output, wrapped=wrapped, params=params, argv=argv,
                    set_ptrs=set_ptrs, gauge_local=gauge_local, dtype=dtype,
                    lattice=lattice, local_lattice=local_lattice,
                    coordinate=coordinate, grid=grid, rank=rank, size=size,
                    comm=comm, mg_grid=list(args.mg_grid),
                    dof=list(args.dof), nv_iters=args.nv_iters,
                    seed=args.seed, mass=mass, kappa=kappa, csw=csw,
                    identity=cache_identity,
                    mg_config={
                        "levels": int(args.levels),
                        "restart": int(args.restart),
                        "mg_grid": [int(value) for value in args.mg_grid],
                        "nv_iters": int(args.nv_iters),
                        "dof": [int(value) for value in args.dof[:args.levels]],
                        "coarse_max_iter": int(args.coarse_max_iter),
                        "coarse_tol_factor": float(args.coarse_tol_factor),
                        "deflate": not args.no_deflate,
                    },
                    metadata=metadata, batch_size=args.local_stencil_batch,
                    source_digest=source_digest,
                    verbose=args.verbose or args.verbose_build,
                    gauge_path=(gauge_path if args.gauge is not None else None),
                    gauge_full=gauge_full,
                    reuse_lonv=reuse_lonv_path,
                    patch_galerkin=not args.skip_export_galerkin)
            export_seconds = export_timings
            coarse_source = f"{cache_output} (rank-local export)"
            coarse_export = export_seconds
        else:
            coarse_export = None
            supplied = None
            if getattr(args, "seed_null_from_source", False):
                # Column 0 is the source itself (odd-parity block); the rest
                # is a seeded random field.  build_coarse_assets then skips
                # the inverse-iteration builder and builds the stencil from
                # these vectors, so the coarse solve sees the source directly.
                odd = qcu_fermion_to_kupl(source_locals[0])[1]
                fine_odd_local = (
                    int(local_lattice[0]), int(local_lattice[1]),
                    int(local_lattice[2]), int(local_lattice[3]) // 2)
                E_prefill = int(args.dof[1])
                e_prefill = 12
                supplied = np.zeros(
                    (E_prefill, e_prefill) + fine_odd_local, dtype=dtype)
                supplied[0] = odd.reshape(e_prefill, *fine_odd_local)
                if E_prefill > 1:
                    rng = np.random.default_rng(int(args.seed))
                    noise = (rng.standard_normal(
                        (E_prefill - 1, e_prefill) + fine_odd_local)
                        + 1j * rng.standard_normal(
                            (E_prefill - 1, e_prefill) + fine_odd_local))
                    supplied[1:] = noise.astype(dtype)
                provided = tuple(
                    int(fine_odd_local[axis]) // int(args.mg_grid[axis])
                    for axis in range(4))
                supplied = supplied.reshape(
                    (E_prefill, e_prefill, provided[0], int(args.mg_grid[0]),
                     provided[1], int(args.mg_grid[1]), provided[2],
                     int(args.mg_grid[2]), provided[3], int(args.mg_grid[3])))
                supplied = np.ascontiguousarray(supplied)
                if args.verbose:
                    print(
                        "PYQCU::CXX::MG_SETUP:\n seed-null-from-source: "
                        "column0=source column1=seeded-noise", flush=True)
            null_vectors, hop_nn, hop_diag, sitting = build_coarse_assets(
                gauge_local, lattice, mass, kappa, csw, dtype, args.levels,
                list(args.dof), list(args.mg_grid), args.nv_iters,
                args.seed, verbose=args.verbose or args.verbose_build,
                local_stencil=args.local_stencil,
                supplied_null_vectors=supplied,
                local_stencil_batch_size=args.local_stencil_batch,
                device_name=args.build_device, gauge_parity=gauge,
                # Diagnostic: KUPL_MG_SKIP_GALERKIN=1 exports the stencil even
                # when the Galerkin gate fails, so the serial and distributed
                # builds can be diffed tensor by tensor.
                validate_galerkin=(
                    os.environ.get("KUPL_MG_SKIP_GALERKIN") is None),
                boundary_phase=args.boundary_phase,
                clover_assets=(
                    clover_assets if args.build_device == "cpu" else None))
        if int(null_vectors[0].shape[0]) != int(args.dof[1]):
            raise ValueError(
                f"coarse cache E={null_vectors[0].shape[0]} does not match "
                f"--dof[1]={args.dof[1]}")
        configure_mg(params, argv, set_ptrs, args.levels, args.atol,
                     args.restart, args.coarse_max_iter,
                     args.coarse_tol_factor,
                     not args.no_deflate, list(null_vectors), list(hop_nn),
                     list(hop_diag), list(sitting))
        builder_seconds = time.perf_counter() - started
        if args.write_coarse_cache is not None and size == 1:
            cache_output = resolve_path(
                args.write_coarse_cache,
                Path(args.write_coarse_cache).expanduser())
            save_legacy_mg_cache(
                cache_output,
                {
                    "lonv": null_vectors[0], "hnn": hop_nn[0],
                    "hdg": hop_diag[0], "sit": sitting[0],
                },
                identity=cache_identity,
                setup_method="cxx-null-vector+local-33-stencil",
                setup_backend="kupl-qcu-cxx",
                source_metadata=metadata,
                setup_seconds=builder_seconds)

    set_ptrs[SET_PTRS_LEGACY_LAYOUT] = resolve_legacy_layout(
        cache_layout, use_coarse_assets, tuple(null_vectors), local_lattice)

    # Observed (L48, 2026-11-17): `wall_seconds` is the solve call only, max
    # over ranks.  For the same 11 BiCGStab iterations it was 1.665 s at 32
    # ranks on one exclusive node and 183 s at 16 ranks on a shared node; the
    # 16-rank shared point is pathological (the node, not the rank count), so
    # 32-rank comparisons need an exclusive node.
    verify_status = None
    wall_seconds_list = []
    iterations_list = []
    mixed64 = None
    qcu.applyInitQcu(wrapped["set_ptrs"], wrapped["params"], wrapped["argv"])
    try:
        if args.build_device != "cpu":
            params[SET_PLAN] = PLAN_CLOVER
            params[PARITY] = 0
            qcu.applyCloversQcu(
                wrapped["even"], wrapped["even_inv"], wrapped["gauge"],
                wrapped["set_ptrs"], wrapped["params"])
            params[PARITY] = 1
            qcu.applyCloversQcu(
                wrapped["odd"], wrapped["odd_inv"], wrapped["gauge"],
                wrapped["set_ptrs"], wrapped["params"])
        if getattr(args, "mixed_coarse", False):
            mixed64 = build_mixed_coarse_set(
                qcu, gauge_full, local_lattice, mass, kappa, csw, args,
                params, set_ptrs, grid, rank, size,
                coarse_stencils=(null_vectors, hop_nn, hop_diag, sitting))
        params[SET_PLAN] = PLAN_SOLVER
        if use_coarse_assets:
            verify_status = qcu.verifyCloverMultigridQcu(
                NumpyTensor(solutions[0]), NumpyTensor(sources[0]),
                wrapped["gauge"], wrapped["even"], wrapped["odd"],
                wrapped["even_inv"], wrapped["odd_inv"],
                wrapped["set_ptrs"], wrapped["params"])
        # One applyInitQcu context for every RHS: the hierarchy, Clover terms
        # and scratch slots are shared; only the source/solution pair changes.
        for index, source_value in enumerate(sources):
            started = time.perf_counter()
            qcu.applyCloverMultigridQcu(
                NumpyTensor(solutions[index]), NumpyTensor(source_value),
                wrapped["gauge"], wrapped["even"], wrapped["odd"],
                wrapped["even_inv"], wrapped["odd_inv"],
                wrapped["set_ptrs"], wrapped["params"])
            wall_seconds_list.append(time.perf_counter() - started)
            # CUDA/Torch parity (2026-12-18): the KUPL Legacy-MG solver now
            # publishes its total outer iterations through
            # set_.set_iterations(), so the common getter works for both
            # BiCGStab and MG solves.
            iterations_list.append(
                qcu.getCloverBistabCgIterationsQcu(
                    wrapped["set_ptrs"], wrapped["params"]))
    finally:
        qcu.applyEndQcu(wrapped["set_ptrs"], wrapped["params"])
        if mixed64 is not None:
            qcu.applyEndQcu(mixed64["set_ptrs_t"], mixed64["params_t"])

    wall_seconds = max(wall_seconds_list)
    iteration_values = [value for value in iterations_list
                        if value is not None]
    iterations = (iterations_list[0] if num_src == 1 else
                  (min(iteration_values) if iteration_values else None))
    if comm is not None:
        builder_seconds = float(comm.allreduce(builder_seconds, op=MPI.MAX))
        wall_seconds = float(comm.allreduce(wall_seconds, op=MPI.MAX))
        if verify_status is not None:
            verify_status = int(comm.allreduce(verify_status, op=MPI.MAX))

    # Observed (L48, 2026-11-17): `residual_seconds` below times the
    # independent NumPy reconstruction in kupl_residual, not the solver.  It can
    # dominate the row (139.8 s against `wall_seconds` 183.0 s at 16 ranks;
    # 161.7 s against 110.4 s with a coarse cache), so it is never added to the
    # solver wall.
    residual_seconds = 0.0
    residual_started = time.perf_counter()
    residual_details = []
    for index, (source_value, solution_value) in enumerate(
            zip(sources, solutions)):
        if args.skip_independent_residual:
            value = None
            acceptance = solver_acceptance(args.atol, dtype=dtype)
            if verify_status == 0:
                converged_i, status_i = True, "PASS"
            elif verify_status is None:
                # No independent residual and no native verification: the
                # solve is unverified, so it must not be reported as PASS.
                converged_i, status_i = False, "WARN"
            else:
                converged_i, status_i = False, "FAIL"
            residual_source_i = (
                "KUPL native fail-closed solve; independent check skipped")
        elif size > 1:
            value = distributed_relative_residual(
                solution_value, source_value, gauge, clover_even, clover_odd,
                kappa, comm, coordinate, grid,
                phase=tuple(args.boundary_phase))
            converged_i, status_i, acceptance = convergence_status(
                value, args.atol, dtype=dtype,
                strict=getattr(args, "strict_acceptance", False))
            residual_source_i = (
                "independent distributed NumPy full Wilson-Clover "
                "reconstruction with MPI halo exchange")
        else:
            value = relative_full_residual(
                source_value, solution_value, gauge, clover_even, clover_odd,
                kappa, phase=tuple(args.boundary_phase))
            converged_i, status_i, acceptance = convergence_status(
                value, args.atol, dtype=dtype,
                strict=getattr(args, "strict_acceptance", False))
            residual_source_i = (
                "independent NumPy full Wilson-Clover reconstruction")
        residual_details.append({
            "source": index + 1,
            "residual": value,
            "converged": converged_i,
            "status": status_i,
            "acceptance": acceptance,
            "residual_source": residual_source_i,
            "iterations": iterations_list[index],
            "wall_seconds": wall_seconds_list[index],
        })
    residual_seconds = time.perf_counter() - residual_started
    if comm is not None:
        residual_seconds = float(comm.allreduce(residual_seconds, op=MPI.MAX))
    if verify_status not in (None, 0):
        for detail in residual_details:
            detail["status"] = "FAIL"
            detail["converged"] = False
    residual_values = [detail["residual"] for detail in residual_details
                       if detail["residual"] is not None]
    residual = max(residual_values) if residual_values else None
    converged = all(detail["converged"] for detail in residual_details)
    if any(detail["status"] == "FAIL" for detail in residual_details):
        status = "FAIL"
    elif any(detail["status"] == "WARN" for detail in residual_details):
        status = "WARN"
    else:
        status = "PASS"
    acceptance = max(detail["acceptance"] for detail in residual_details)
    residual_source = (
        residual_details[0]["residual_source"] if num_src == 1 else
        "per-source independent NumPy full Wilson-Clover reconstruction")
    solution_io = []
    if args.output:
        output = resolve_path(args.output, resolve_path(None, args.output))
        for index, solution_value in enumerate(solutions):
            target = output
            if num_src > 1:
                target = output.with_name(
                    f"{output.stem}.src{index + 1}{output.suffix}")
            started = time.perf_counter()
            writer = publish_solution(
                solution_value, lattice, grid, local_starts, comm, target,
                metadata={
                    "backend": "kupl", "solver": "applyCloverMultigridQcu",
                    "mass": mass, "kappa": kappa, "csw": csw,
                    "atol": args.atol, "levels": args.levels,
                    "dof": list(args.dof[:args.levels]),
                    "mg_grid": list(args.mg_grid), "mpi_size": size,
                    "grid": list(grid), "num_src": num_src,
                    "source": (index + 1 if num_src > 1 else None),
                    "layout": "[spin,color,x,y,z,t]",
                })
            solution_io.append({
                "writer": writer,
                "path": str(target),
                "seconds": round(time.perf_counter() - started, 6),
                "bytes": int(target.stat().st_size) if rank == 0 else None,
            })
    report = {
        "backend": "kupl", "solver": "applyCloverMultigridQcu",
        "lattice": list(lattice), "local_lattice": list(local_lattice),
        "local_starts": list(local_starts), "grid": list(grid),
        "grid_coordinate": list(coordinate), "mpi_rank": rank,
        "mpi_size": size, "dtype": str(dtype), "mass": mass,
        "kappa": kappa, "mass_normalization": "kappa", "csw": csw,
        "atol": args.atol, "max_iter": args.max_iter, "levels": args.levels,
        # Record the outer-solver word the C++ actually received: a row that
        # asks for one arm and silently runs another is the failure this file's
        # own header comment warns about.
        "outer": args.outer,
        "outer_solver_mode": int(params[MG_USE_OUTER_MODE]),
        "mu_post": 0 if args.mu_post is None else int(args.mu_post),
        "outer_solver": ("ca-gcr-block%d" % MG_CA_GCR_BLOCK_DIM
                         if args.outer == "ca-gcr"
                         else "fgmres10+mr"),
        "dof": list(args.dof[:args.levels]), "mg_grid": list(args.mg_grid),
        "restart": args.restart, "coarse_max_iter": args.coarse_max_iter,
        "coarse_tol_factor": args.coarse_tol_factor,
        "deflate": not args.no_deflate, "builder_seconds": builder_seconds,
        "input_prebind_seconds": input_prebind_seconds,
        "hdf5_mpio_read": hdf5_mpio_read,
        "gauge_slab_dir": (str(args.gauge_slab_dir)
                           if args.gauge_slab_dir is not None else None),
        "source_slab_dir": (str(args.source_slab_dir)
                            if args.source_slab_dir is not None else None),
        "gauge_read_seconds": gauge_read_seconds,
        "source_read_seconds": source_read_seconds,
        "coarse_source": coarse_source,
        "coarse_export": coarse_export,
        "num_src": num_src,
        "per_source": residual_details,
        "wall_seconds_per_source": wall_seconds_list,
        "iterations_per_source": iterations_list,
        "wall_seconds": wall_seconds, "iterations": iterations,
        "residual_seconds": residual_seconds,
        "verify_status": verify_status,
        "final_true_residual": residual, "residual_acceptance": acceptance,
        "atol_relaxed_by_dtype_floor": acceptance_relaxed(
            residual, args.atol, dtype=dtype,
            strict=getattr(args, "strict_acceptance", False)),
        "residual_source": residual_source,
        "converged": converged, "memory": cpu_memory_snapshot(),
        "solution_io": solution_io,
        "status": status,
    }
    if comm is not None:
        failed = int(comm.allreduce(int(status == "FAIL"), op=MPI.MAX))
        warned = int(comm.allreduce(int(status == "WARN"), op=MPI.MAX))
        status = "FAIL" if failed else ("WARN" if warned else "PASS")
        report["status"] = status
    if rank == 0:
        report = json_safe(report, omit_none=True)
        write_json(resolve_path(args.report, DATA_DIR / args.report), report,
                   omit_none=True)
        print(json.dumps(report, ensure_ascii=False))
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    exit_code = main()
    if MPI is not None and not MPI.Is_finalized():
        MPI.Finalize()
    raise SystemExit(exit_code)
