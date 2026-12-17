#!/usr/bin/env python3
"""Minimal KUPL Clover BiStabCG example with an independent NumPy residual.

WARNING (2026-12-17): performance conclusions require identical production
configuration/input/atol/build/kernel SHA and a quiet/exclusive node.  Do not
use mismatched-config or shared-node timings to deny a known baseline or claim
a regression; see ``docs/kupl_kunpeng_guide.md`` §12.4 and
``logs/nsls-v20261217.txt`` §8.  Validated L24 production numbers (2026-12-18,
NSLS, stout1+random seed42, atol=1e-9): c128 mixed 896 it / 51.1406 s /
7.586e-11 PASS; full c128 925 it / 60.3204 s / 7.349e-11 PASS.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from ._common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_MASS,
                          acceptance_relaxed, convergence_status,
                          estimated_clover_gflops,
                          lime_metadata, qcu_fermion_to_kupl,
                          qcu_gauge_to_kupl, qdp_gauge_to_qcu,
                          read_h5, read_h5_metadata, read_qdp_gauge,
                          kupl_fermion_to_qcu, resolve_csw, resolve_path,
                          write_h5, write_json)
except ImportError:
    from _common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_MASS,
                         acceptance_relaxed, convergence_status,
                         estimated_clover_gflops,
                         lime_metadata, qcu_fermion_to_kupl,
                         qcu_gauge_to_kupl, qdp_gauge_to_qcu, read_h5,
                         read_h5_metadata, read_qdp_gauge,
                         kupl_fermion_to_qcu, resolve_csw, resolve_path,
                         write_h5, write_json)

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


PARAMS_SIZE = 58
ARGV_SIZE = 8
# Single source of truth: the table grew to 101 entries when the shared
# boundary-phase word was appended.  A hard-coded 100 here would both reject the
# real table and index out of bounds when a driver writes the phase slot.
from pyqcu.kupl import define as _kupl_define
SET_PTRS_SIZE = _kupl_define._SET_PTRS_SIZE_
LAT_X, LAT_Y, LAT_Z, LAT_T = range(4)
LAT_XYZT, GRID_X, GRID_Y, GRID_Z, GRID_T = range(4, 9)
PARITY, NODE_RANK, NODE_SIZE = 9, 10, 11
MAX_ITER, DATA_TYPE, SET_INDEX, SET_PLAN = 13, 14, 15, 16
LAT_C64, LAT_C128 = 2, 3
PLAN_CLOVER, PLAN_SOLVER = 2, 1
VERBOSE = 51
MASS, ATOL, CSW = 0, 1, 7


class NumpyTensor:
    """Small tensor protocol adapter for the shared KUPL ctypes binding."""

    def __init__(self, array: np.ndarray):
        self.array = np.ascontiguousarray(array)

    def is_contiguous(self) -> bool:
        return bool(self.array.flags.c_contiguous)

    @property
    def size(self) -> int:
        return int(self.array.size)

    @property
    def dtype(self) -> str:
        # The shared KUPL ctypes binding validates operand dtypes against the
        # ABI ``params[_DATA_TYPE_]`` (applyMultigridBuildNullVectorsQcu and
        # friends read ``blocked_out.dtype``).  Expose the NumPy dtype name so
        # the adapter satisfies that contract instead of reporting None.
        return str(self.array.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.array.shape)

    def data_ptr(self) -> int:
        return int(self.array.ctypes.data)


def kupl_backend():
    try:
        from pyqcu.kupl import qcu
        return qcu
    except (FileNotFoundError, OSError) as exc:
        return exc


def cpu_memory_snapshot() -> dict[str, Any]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    resident_kib = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("VmRSS:"):
                resident_kib = int(line.split()[1])
                break
    except OSError:
        pass
    return {
        "available": True,
        "max_rss_kib": int(usage.ru_maxrss),
        "resident_kib": resident_kib,
        "omp_threads": os.environ.get("KUPL_OMP_THREADS"),
    }


def gamma_matrix(direction: int) -> np.ndarray:
    i = 1j
    if direction == 0:
        return np.array([[0, 0, 0, i], [0, 0, i, 0],
                         [0, -i, 0, 0], [-i, 0, 0, 0]], dtype=np.complex128)
    if direction == 1:
        return np.array([[0, 0, 0, -1], [0, 0, 1, 0],
                         [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=np.complex128)
    if direction == 2:
        return np.array([[0, 0, i, 0], [0, 0, 0, -i],
                         [-i, 0, 0, 0], [0, i, 0, 0]], dtype=np.complex128)
    return np.array([[0, 0, 1, 0], [0, 0, 0, 1],
                     [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128)


def hop_gamma(direction: int, sign: int) -> np.ndarray:
    return np.eye(4, dtype=np.complex128) - sign * gamma_matrix(direction)


def bare_dslash_reference(field: np.ndarray, gauge: np.ndarray,
                          target_parity: int,
                          phase: tuple[int, int, int, int] | None = None
                          ) -> np.ndarray:
    """Apply KUPL's D_bare to one parity using only NumPy.

    ``phase`` is the four-direction global boundary phase (x, y, z, t); a -1
    component multiplies the hop that wraps the global boundary.  The field is
    a single-rank (or already global) field, so every wrap is a global wrap.
    """
    _, _, x_dim, y_dim, z_dim, ht = field.shape
    source_parity = 1 - target_parity
    boundary_phase = (1, 1, 1, 1) if phase is None else tuple(int(v) for v in phase)
    if len(boundary_phase) != 4 or any(v not in (-1, 1) for v in boundary_phase):
        raise ValueError("phase must be four components of +1/-1")
    output = np.zeros((12, x_dim, y_dim, z_dim, ht), dtype=np.complex128)
    for x in range(x_dim):
        for y in range(y_dim):
            for z in range(z_dim):
                for t2 in range(ht):
                    time_coord = 2 * t2 + (((x + y + z) & 1) ^ target_parity)
                    coordinate = np.array([x, y, z, time_coord], dtype=np.int64)
                    extent = np.array([x_dim, y_dim, z_dim, 2 * ht],
                                      dtype=np.int64)
                    for direction in range(4):
                        forward = coordinate.copy()
                        forward[direction] = (forward[direction] + 1) % extent[direction]
                        forward_field = field[source_parity, :, forward[0],
                                              forward[1], forward[2],
                                              forward[3] // 2].reshape(4, 3)
                        link = gauge[target_parity, :, :, direction,
                                     x, y, z, t2]
                        transported = np.einsum(
                            "ij,sj->si", link, forward_field)
                        if (boundary_phase[direction] < 0 and
                                coordinate[direction] == extent[direction] - 1):
                            transported = -transported
                        output[:, x, y, z, t2] += np.einsum(
                            "st,tc->sc", hop_gamma(direction, 1),
                            transported).reshape(12)

                        backward = coordinate.copy()
                        backward[direction] = (backward[direction] - 1) % extent[direction]
                        backward_field = field[source_parity, :, backward[0],
                                               backward[1], backward[2],
                                               backward[3] // 2].reshape(4, 3)
                        backward_link = gauge[source_parity, :, :, direction,
                                              backward[0], backward[1],
                                              backward[2], backward[3] // 2]
                        transported = np.einsum(
                            "ji,sj->si", np.conj(backward_link),
                            backward_field)
                        if (boundary_phase[direction] < 0 and
                                coordinate[direction] == 0):
                            transported = -transported
                        output[:, x, y, z, t2] += np.einsum(
                            "st,tc->sc", hop_gamma(direction, -1),
                            transported).reshape(12)
    return output


def relative_full_residual(source: np.ndarray, solution: np.ndarray,
                           gauge: np.ndarray, clover_even: np.ndarray,
                           clover_odd: np.ndarray, kappa: float,
                           phase: tuple[int, int, int, int] | None = None
                           ) -> float:
    clover = (clover_even, clover_odd)
    numerator = 0.0
    denominator = 0.0
    for parity in range(2):
        onsite = clover[parity].reshape(12, 12, -1)
        parity_source = source[parity].reshape(12, -1)
        parity_solution = solution[parity].reshape(12, -1)
        matrix_solution = np.einsum(
            "rsn,sn->rn", onsite.astype(np.complex128), parity_solution)
        residual = (matrix_solution - kappa *
                    bare_dslash_reference(
                        solution.astype(np.complex128),
                        gauge.astype(np.complex128), parity,
                        phase=phase).reshape(12, -1) -
                    parity_source)
        numerator += float(np.linalg.norm(residual) ** 2)
        denominator += float(np.linalg.norm(parity_source) ** 2)
    return float(np.sqrt(numerator) / max(np.sqrt(denominator), np.finfo(float).tiny))


def load_gauge(path_value: str | None, lattice: tuple[int, int, int, int],
               dtype: np.dtype) -> tuple[np.ndarray, dict[str, Any]]:
    if path_value is None:
        eye = np.eye(3, dtype=dtype)
        gauge = np.broadcast_to(
            eye[:, :, None, None, None, None, None],
            (3, 3, 4, *lattice)).copy()
        return gauge, {}
    path = resolve_path(path_value, resolve_path(None, path_value))
    if path.suffix == ".lime":
        metadata = lime_metadata(path)
        gauge = qdp_gauge_to_qcu(read_qdp_gauge(path))
    elif path.suffix in (".h5", ".hdf5"):
        metadata = read_h5_metadata(path)
        gauge = read_h5(path)
    else:
        raw = np.load(path, allow_pickle=False)
        metadata = {}
        gauge = raw if raw.ndim == 7 and raw.shape[:3] == (3, 3, 4) \
            else qdp_gauge_to_qcu(raw)
    if tuple(gauge.shape[-4:]) != tuple(lattice):
        raise ValueError(f"gauge lattice {tuple(gauge.shape[-4:])} does not "
                         f"match --lat {tuple(lattice)}")
    return np.ascontiguousarray(gauge.astype(dtype, copy=False)), metadata


def load_source(path_value: str | None,
                lattice: tuple[int, int, int, int], seed: int,
                dtype: np.dtype) -> np.ndarray:
    if path_value is None:
        rng = np.random.default_rng(seed)
        return (rng.normal(size=(4, 3, *lattice)) +
                1j * rng.normal(size=(4, 3, *lattice))).astype(dtype)
    path = resolve_path(path_value, resolve_path(None, path_value))
    source = read_h5(path)
    if tuple(source.shape) != (4, 3, *lattice):
        raise ValueError(f"source shape {source.shape} does not match "
                         f"(4,3,{','.join(map(str, lattice))})")
    return np.ascontiguousarray(source.astype(dtype, copy=False))


def make_params(lattice: tuple[int, int, int, int], mass: float,
                atol: float, csw: float, dtype: np.dtype,
                max_iter: int,
                grid: tuple[int, int, int, int] = (1, 1, 1, 1),
                rank: int = 0,
                size: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    params = np.zeros(PARAMS_SIZE, dtype=np.int32)
    params[LAT_X:LAT_T + 1] = lattice
    params[LAT_XYZT] = int(np.prod(lattice))
    params[GRID_X:GRID_T + 1] = grid
    params[PARITY] = 0
    params[NODE_RANK] = int(rank)
    params[NODE_SIZE] = int(size)
    params[MAX_ITER] = int(max_iter)
    params[DATA_TYPE] = LAT_C64 if dtype == np.dtype(np.complex64) else LAT_C128
    params[SET_INDEX] = 0
    params[SET_PLAN] = PLAN_CLOVER
    # Optional KUPL_VERBOSE=1 captures the C++ path evidence (e.g. the
    # CLOVER_BISTABCG_SCHUR "mixed=1 iterations=... reliable_updates=..."
    # line); default 0 preserves the historical silent-driver behavior.
    params[VERBOSE] = 1 if os.environ.get("KUPL_VERBOSE", "").strip().lower() \
        not in ("", "0", "false", "no", "off") else 0
    real_dtype = np.float32 if dtype == np.dtype(np.complex64) else np.float64
    argv = np.zeros(ARGV_SIZE, dtype=real_dtype)
    argv[MASS] = mass
    argv[ATOL] = atol
    argv[CSW] = csw
    return params, argv, np.zeros(SET_PTRS_SIZE, dtype=np.int64)


def prebind_kupl_inputs(qcu: Any, lattice: tuple[int, int, int, int],
                        mass: float, atol: float, csw: float,
                        dtype: np.dtype, max_iter: int,
                        grid: tuple[int, int, int, int], rank: int,
                        size: int) -> None:
    """Establish process placement before the caller first-touches inputs.

    NSLS production runs set ``KUPL_NUMA_BIND=1`` together with
    ``KUPL_MEMORY_NODE=local+16``/``KUPL_MEMORY_POLICY=bind``; the gauge,
    source and Clover arrays must be allocated after that policy is active,
    otherwise first-touch pages stay in DDR and the strict HBM profile only
    covers later solver scratch.  ``main`` calls this whenever
    ``KUPL_NUMA_BIND`` is enabled (same contract as the MPI benchmark driver).
    ``lattice`` must be the rank-local extent tuple: the KUPL ABI reads
    ``params[_LAT_*_]`` as local extents (passing the global lattice makes
    every rank allocate grid-product scratch and OOM under strict HBM bind).
    """
    params, argv, set_ptrs = make_params(
        lattice, mass, atol, csw, dtype, max_iter, grid=grid, rank=rank,
        size=size)
    params_tensor = NumpyTensor(params)
    argv_tensor = NumpyTensor(argv)
    set_ptrs_tensor = NumpyTensor(set_ptrs)
    qcu.applyInitQcu(set_ptrs_tensor, params_tensor, argv_tensor)
    try:
        return
    finally:
        try:
            qcu.applyEndQcu(set_ptrs_tensor, params_tensor)
        finally:
            set_ptrs[params[SET_INDEX]] = 0
            params[SET_INDEX] += 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=None)
    parser.add_argument("--csw", type=float, default=None)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--gauge", default=None)
    parser.add_argument("--gauge-sha256", default=None,
                        help="expected SHA256 of a LIME gauge; every rank "
                             "memory-maps only its own rank slab")
    parser.add_argument("--gauge-h5", default=None,
                        help="pre-smeared HDF5 gauge [3,3,4,x,y,z,t]; each "
                             "rank reads only its own spatial slab")
    parser.add_argument("--source", default=None,
                        help="source field; an HDF5 [4,3,x,y,z,t] file is "
                             "read per rank slab for multi-rank runs "
                             "(same field as kupl_multigrid.py --source); "
                             "omitted on multi-rank = the same global "
                             "load_source(None, seed) default as MG")
    parser.add_argument("--source-eig", default=None,
                        help="Laplacian eigenvector .npy [3,Lx,Ly,Lz]; inject "
                             "it spin-diagonally at --source-t into the "
                             "4-spin MRHS source (refer/sush convention)")
    parser.add_argument("--source-random", type=int, default=None,
                        help="seed for a per-rank random source; reference "
                             "timing runs only (not a physics source)")
    parser.add_argument("--source-t", type=int, default=0,
                        help="global time slice filled by --source-eig")
    parser.add_argument("--lattice-grid", nargs=4, type=int, default=None,
                        help="4D process grid; the product must equal MPI size")
    parser.add_argument("--boundary-phase", nargs=4, type=int, default=None,
                        help="four-direction global boundary phase, e.g. 1 1 1 -1")
    parser.add_argument("--stout-nstep", type=int, default=0,
                        help="stout smearing steps applied to the 4D gauge "
                             "before the Clover build (refer/sush: 1)")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--stout-convention", choices=("quda", "legacy"),
                        default="quda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default="performance_kupl_bistabcg.json")
    args = parser.parse_args(argv)

    backend = kupl_backend()
    if isinstance(backend, Exception):
        print(json.dumps({"status": "SKIP", "reason": str(backend)}))
        return 0
    qcu = backend
    dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)
    lattice = tuple(args.lat)
    if lattice[3] % 2:
        parser.error("KUPL requires an even time extent")

    # ---- MPI geometry ----
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    except Exception:  # noqa: BLE001 - single-process runs have no mpi4py
        comm = None
    rank = int(comm.Get_rank()) if comm is not None else 0
    size = int(comm.Get_size()) if comm is not None else 1
    grid = (tuple(int(value) for value in args.lattice_grid)
            if args.lattice_grid is not None else (1, 1, 1, 1))
    if int(np.prod(grid)) != size:
        parser.error(f"--lattice-grid {grid} product != MPI size {size}")
    from pyqcu.testing.simple.mpi._common import local_geometry
    local_lattice, local_starts, coordinate = local_geometry(lattice, grid, rank)

    # NSLS production profile: establish the strict HBM memory policy before
    # the caller first touches any gauge/source/scratch buffer.  Without this
    # init/end prebind, NumPy inputs are first-touched in DDR and stay there
    # even when the later solver init sets KUPL_MEMORY_POLICY=bind/local+16.
    # Keep this aligned with benchmark_kupl_lime_mpi.py::prebind_kupl_inputs.
    if (os.environ.get("KUPL_NUMA_BIND", "").strip().lower() not in (
            "", "0", "false", "no", "off")
            and os.environ.get("KUPL_SKIP_INPUT_PREBIND", "").strip().lower()
            in ("", "0", "false", "no", "off")):
        prebind_kupl_inputs(
            qcu, local_lattice,
            float(args.mass if args.mass is not None else DEFAULT_MASS),
            float(args.atol),
            float(args.csw) if args.csw is not None else 0.0,
            dtype, int(args.max_iter), grid, rank, size)

    # ---- gauge: rank slab (production LIME) or whole-field fallback ----
    if args.gauge_sha256 is not None:
        from pyqcu.testing.simple._lime import read_lime_gauge_slab
        from pyqcu.testing.simple.mpi._common import (
            is_lime_file, lime_metadata)
        from pyqcu.tools._legacy_mg_cache import file_sha256
        gauge_path = (resolve_path(args.gauge, resolve_path(None, args.gauge))
                      if args.gauge is not None else None)
        if gauge_path is None or not is_lime_file(gauge_path):
            parser.error("--gauge-sha256 requires a LIME --gauge")
        actual_sha = file_sha256(gauge_path) if rank == 0 else None
        actual_sha = (str(comm.bcast(actual_sha, root=0))
                      if comm is not None else str(actual_sha))
        expected_sha = str(args.gauge_sha256).strip().lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"gauge file sha256 mismatch: {actual_sha} != {expected_sha}")
        gauge_local = qdp_gauge_to_qcu(
            read_lime_gauge_slab(gauge_path, local_starts, local_lattice))
        metadata = lime_metadata(gauge_path)
    elif args.gauge_h5 is not None:
        import h5py
        gauge_path = resolve_path(
            args.gauge_h5, resolve_path(None, args.gauge_h5))
        spatial = tuple(
            slice(int(local_starts[axis]),
                  int(local_starts[axis] + local_lattice[axis]))
            for axis in range(4))
        with h5py.File(gauge_path, "r") as handle:
            dataset = handle["data"]
            expected = (3, 3, 4, *lattice)
            if tuple(dataset.shape) != expected:
                raise ValueError(
                    f"--gauge-h5 expects {expected}, got {tuple(dataset.shape)}")
            gauge_local = np.ascontiguousarray(
                dataset[(slice(None), slice(None), slice(None), *spatial)],
                dtype=dtype)
        metadata = {}
    elif size > 1:
        parser.error("multi-rank runs require --gauge-sha256 or --gauge-h5")
    else:
        gauge_full, metadata = load_gauge(args.gauge, lattice, dtype)
        gauge_local = gauge_full

    gauge = qcu_gauge_to_kupl(gauge_local)

    # ---- source: spin-diagonal eigenvector injection (refer/sush MRHS) ----
    if args.source_eig is not None:
        vector = np.load(
            resolve_path(args.source_eig, resolve_path(None, args.source_eig)))
        vector = np.asarray(vector)
        expected = (3, *lattice[:3])
        if vector.shape != expected:
            raise ValueError(
                f"--source-eig expects {expected}, got {vector.shape}")
        lx, ly, lz, lt = local_lattice
        xs, ys, zs, ts = local_starts
        slab = vector[:, xs:xs + lx, ys:ys + ly, zs:zs + lz]
        source_local = np.zeros((4, 3, lx, ly, lz, lt), dtype=dtype)
        t_local = int(args.source_t) - ts
        if 0 <= t_local < lt:
            # Spin-diagonal MRHS (refer/sush): source spin component ``s``
            # carries the colour eigenvector, the other spin components are 0.
            for spin in range(4):
                source_local[spin, :, :, :, :, t_local] = slab
        del vector, slab
    elif args.source_random is not None:
        rng = np.random.default_rng(int(args.source_random) + 1000 * rank)
        source_local = (
            rng.standard_normal((4, 3, *local_lattice))
            + 1j * rng.standard_normal((4, 3, *local_lattice))).astype(dtype)
    elif args.source is not None:
        # B4: multi-rank --source HDF5 reads only this rank's slab, the same
        # convention as kupl_multigrid.py::_read_local_slab (last four axes
        # are the lattice).  Single-rank non-HDF5 inputs keep the old path.
        source_path = resolve_path(
            args.source, resolve_path(None, args.source))
        if source_path.suffix.lower() in (".h5", ".hdf5"):
            import h5py
            spatial = tuple(
                slice(int(local_starts[axis]),
                      int(local_starts[axis] + local_lattice[axis]))
                for axis in range(4))
            with h5py.File(source_path, "r") as handle:
                dataset = handle["data"]
                expected = (4, 3, *lattice)
                if tuple(dataset.shape) != expected:
                    raise ValueError(
                        f"--source expects {expected}, got {tuple(dataset.shape)}")
                source_local = np.ascontiguousarray(
                    dataset[(slice(None), slice(None), *spatial)],
                    dtype=dtype)
        elif size > 1:
            parser.error("multi-rank --source must be an HDF5 file")
        else:
            source_local = load_source(args.source, lattice, args.seed, dtype)
    elif size > 1:
        # Same global default source as kupl_multigrid.py (the full field
        # from load_source(None, lattice, seed, dtype) sliced to this rank's
        # slab), so a multi-rank BiCGStab vs MG comparison is same-source
        # without an extra file.
        source_full = load_source(None, lattice, args.seed, dtype)
        slices = (slice(None), slice(None)) + tuple(
            slice(int(local_starts[axis]),
                  int(local_starts[axis] + local_lattice[axis]))
            for axis in range(4))
        source_local = np.ascontiguousarray(source_full[slices])
        del source_full
    else:
        source_local = load_source(args.source, lattice, args.seed, dtype)
    source = qcu_fermion_to_kupl(source_local)
    solution = np.zeros_like(source)
    clover_even = np.empty(
        (4, 3, 4, 3, *local_lattice[:3], local_lattice[3] // 2), dtype=dtype)
    clover_odd = np.empty_like(clover_even)
    clover_even_inv = np.empty_like(clover_even)
    clover_odd_inv = np.empty_like(clover_even)

    mass = float(args.mass if args.mass is not None else metadata.get(
        "reference_mass", metadata.get("mass", DEFAULT_MASS)))
    csw = resolve_csw(args.csw, metadata)
    kappa = 1.0 / (2.0 * mass + 8.0)
    # The KUPL ABI reads params[_LAT_*_] as the rank's **local** extents
    # (`make_geometry` uses them directly; the grid only selects neighbours).
    # Passing the global lattice made every rank write grid-product times past
    # its buffers and crashed compute_clover on all multi-rank runs.
    params, argv, set_ptrs = make_params(
        local_lattice, mass, args.atol, csw, dtype, args.max_iter,
        grid=grid, rank=rank, size=size)
    phase = None
    if args.boundary_phase is not None:
        from pyqcu import tools as _tools
        phase = _tools.normalize_boundary_phase(args.boundary_phase)
        set_ptrs[_kupl_define._SET_PTRS_BOUNDARY_PHASE_] = int(
            _tools.encode_boundary_phase(phase))
    smeared_gauge = (np.zeros_like(gauge)
                     if int(args.stout_nstep) > 0 else None)
    entries = {
        "gauge": gauge, "source": source, "solution": solution,
        "even": clover_even, "odd": clover_odd,
        "even_inv": clover_even_inv, "odd_inv": clover_odd_inv,
        "params": params, "argv": argv, "set_ptrs": set_ptrs,
    }
    if smeared_gauge is not None:
        entries["smeared"] = smeared_gauge
    wrapped = {name: NumpyTensor(array) for name, array in entries.items()}

    qcu.applyInitQcu(wrapped["set_ptrs"], wrapped["params"], wrapped["argv"])
    try:
        if smeared_gauge is not None:
            # Native KUPL stout on the parity-compressed gauge (MPI halo
            # included).  Using the same kernel for the eigen basis and the
            # solve guarantees both see the identical smeared field.
            qcu.applyStoutSmearQcu(
                wrapped["smeared"], wrapped["gauge"], wrapped["set_ptrs"],
                wrapped["params"], int(args.stout_nstep),
                float(args.stout_rho), int(args.stout_dir_ignore),
                args.stout_convention)
            gauge = smeared_gauge
            wrapped["gauge"] = wrapped["smeared"]
        params[SET_PLAN] = PLAN_CLOVER
        params[PARITY] = 0
        qcu.applyCloversQcu(
            wrapped["even"], wrapped["even_inv"], wrapped["gauge"],
            wrapped["set_ptrs"], wrapped["params"])
        params[PARITY] = 1
        qcu.applyCloversQcu(
            wrapped["odd"], wrapped["odd_inv"], wrapped["gauge"],
            wrapped["set_ptrs"], wrapped["params"])
        params[SET_PLAN] = PLAN_SOLVER
        started = time.perf_counter()
        qcu.applyCloverBistabCgQcu(
            wrapped["solution"], wrapped["source"], wrapped["gauge"],
            wrapped["even"], wrapped["odd"], wrapped["even_inv"],
            wrapped["odd_inv"], wrapped["set_ptrs"], wrapped["params"])
        wall_seconds = time.perf_counter() - started
        iterations = qcu.getCloverBistabCgIterationsQcu(
            wrapped["set_ptrs"], wrapped["params"])
    finally:
        qcu.applyEndQcu(wrapped["set_ptrs"], wrapped["params"])

    if size > 1:
        from pyqcu.testing.simple.kupl_residual import (
            distributed_relative_residual)
        residual = distributed_relative_residual(
            solution, source, gauge, clover_even, clover_odd, kappa,
            comm, coordinate, grid, phase=phase)
    else:
        residual = relative_full_residual(
            source, solution, gauge, clover_even, clover_odd, kappa)
    converged, status, acceptance = convergence_status(
        residual, args.atol, dtype=dtype)
    solution_full = None
    if args.output and size == 1:
        solution_full = kupl_fermion_to_qcu(solution)
        output = resolve_path(args.output, resolve_path(None, args.output))
        write_h5(output, solution_full, metadata={
            "backend": "kupl", "solver": "applyCloverBistabCgQcu",
            "mass": mass, "kappa": kappa, "csw": csw, "atol": args.atol,
            "layout": "[spin,color,x,y,z,t]",
        })
    gflops = estimated_clover_gflops(
        lattice, iterations, wall_seconds, operator="schur")
    report = {
        "backend": "kupl", "solver": "applyCloverBistabCgQcu",
        "lattice": list(lattice), "dtype": str(dtype), "mass": mass,
        "kappa": kappa, "mass_normalization": "kappa", "csw": csw,
        "atol": args.atol, "max_iter": args.max_iter,
        "iterations": iterations, "wall_seconds": wall_seconds,
        "seconds_per_iteration": wall_seconds / iterations if iterations else None,
        "final_true_residual": residual, "residual_acceptance": acceptance,
        "atol_relaxed_by_dtype_floor": acceptance_relaxed(
            residual, args.atol, dtype=dtype),
        "residual_source": ("independent NumPy distributed Wilson-Clover "
                            "reconstruction" if size > 1 else
                            "independent NumPy full Wilson-Clover reconstruction"),
        "converged": converged, "gflops": gflops,
        "process_grid": [int(value) for value in grid],
        "rank_count": size,
        "rank": rank,
        "local_lattice": [int(value) for value in local_lattice],
        "boundary_phase": None if phase is None else [int(value) for value in phase],
        "mixed_precision": os.environ.get("KUPL_CLOVER_MIXED"),
        "gauge_h5": (None if args.gauge_h5 is None
                     else str(resolve_path(args.gauge_h5,
                                           resolve_path(None, args.gauge_h5)))),
        "source_mode": ("eigen" if args.source_eig is not None else "field"),
        "source_t": int(args.source_t) if args.source_eig is not None else None,
        "stout": {"nstep": int(args.stout_nstep),
                  "rho": float(args.stout_rho),
                  "dir_ignore": int(args.stout_dir_ignore),
                  "convention": str(args.stout_convention)},
        "memory": cpu_memory_snapshot(), "status": status,
    }
    if rank == 0:
        report_path = resolve_path(args.report, DATA_DIR / args.report)
        write_json(report_path, report)
        print(json.dumps(report, ensure_ascii=False))
    if comm is not None:
        comm.Barrier()
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
