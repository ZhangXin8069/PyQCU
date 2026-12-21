"""Distributed Legacy-MG cache construction for the simple MPI entry point."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from pyqcu.testing.simple._common import (
    qcu_gauge_to_kupl,
    qdp_gauge_to_qcu,
    read_h5_metadata,
    resolve_path,
    write_json,
)
from pyqcu.testing.simple.kupl_bistabcg import NumpyTensor
from pyqcu.testing.simple.kupl_multigrid import (
    build_coarse_assets, gate_sit_condition)
from pyqcu.testing.simple.mpi._common import (
    canonical_gauge,
    is_lime_file,
    lime_metadata,
    local_geometry,
    read_gauge,
    resolve_grid,
    validate_lattice,
)
from pyqcu.testing.simple.mpi.mpi_ranks_power_of_two import validate_rank_count
from pyqcu.tools._legacy_mg_cache import (
    LEGACY_MG_ASSET_NAMES,
    LEGACY_MG_ASSET_NAMES_WITH_LEFT,
    null_vector_builder,
    build_legacy_mg_cache_manifest,
    file_sha256,
    legacy_mg_cache_identity,
    legacy_mg_cache_shapes,
    load_legacy_mg_cache_slab,
    logical_array_sha256,
    logical_array_sha256_chunked,
    logical_dataset_sha256,
    validate_legacy_mg_cache,
    write_legacy_mg_asset_subset,
    write_legacy_mg_cache_manifest,
)


ASSET_LATTICE_AXES = {
    "lonv": (2, 4, 6, 8),
    "lonv_l": (2, 4, 6, 8),
    "hnn": (4, 5, 6, 7),
    "hdg": (5, 6, 7, 8),
    "sit": (2, 3, 4, 5),
}

NON_LONV_ASSETS = ("hnn", "hdg", "sit")


def _patch_galerkin_enabled() -> bool:
    """Opt-in Galerkin self-check for the distributed patch stencil.

    The patch build normally skips the Galerkin validation (the production
    path only trusts the single-process global build's check).  Setting
    ``PYQCU_MG_PATCH_GALERKIN=1`` makes every rank compare its patch-built
    wide coarse dslash against R A P on its own patch, which is the only
    self-consistency gate the distributed builder has.
    """
    return os.environ.get("PYQCU_MG_PATCH_GALERKIN") == "1"


def _asset_coarse_step(mg_grid: Sequence[int], axis: int) -> int:
    """Return the physical-fine to cache-coarse stride for one axis."""
    return int(mg_grid[axis]) * (2 if axis == 3 else 1)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", required=True)
    parser.add_argument("--lat", nargs=4, type=int, required=True)
    parser.add_argument("--mass", type=float, required=True)
    parser.add_argument("--csw", type=float, required=True)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 12))
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument(
        "--stout-nstep", type=int, default=0,
        help="stout smearing steps applied to the gauge before the hierarchy "
             "is built; recorded in the cache identity so a smeared hierarchy "
             "can never be served for an unsmeared operator")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument(
        "--petrov", action="store_true",
        help=("build the optional Petrov-Galerkin coarse pair (left null "
              "vectors U = S V / |S V| for R = U^dag, A_c = U^dag S V).  "
              "Experiment only; the historical Galerkin pair stays default"))
    parser.add_argument(
        "--nv-smooth-steps", type=int, default=0,
        help=("smoothed-aggregation basis: run exactly this many fixed "
              "BiCGStab steps per column (atol 0) instead of inverse "
              "iteration.  A polynomial filter cannot collapse the columns "
              "onto the lowest mode, which is what breaks inverse iteration "
              "for the non-normal Schur operator on large lattices"))
    parser.add_argument(
        "--nv-singular", action="store_true",
        help=("build the null space from low SINGULAR vectors: each round "
              "runs x <- (S S^dag)^{-1} x as two Schur solves with a gamma5 "
              "flip in between.  The Schur complement is only gamma5-Hermitian, "
              "so eigenvector bases give an indefinite coarse operator whose "
              "correction barely reduces the residual"))
    parser.add_argument(
        "--nv-tol", type=float, default=1.0e-4,
        help=("relative tolerance of each null-vector inverse-iteration solve; "
              "the historical value was 1e-2, which only filters the lowest "
              "modes on a small lattice"))
    parser.add_argument(
        "--nv-solve-atol", type=float, default=None,
        help=("inner Krylov tolerance for every S^-1 application inside the "
              "null-vector builder (argv[1]; historical hardcoded 1e-7).  "
              "The MG-setup optimization task sweeps it: the inner solve "
              "dominates the setup wall time, and the outer gate --nv-tol "
              "(1e-4) is usually far looser, so 1e-7 can be wasteful"))
    parser.add_argument(
        "--nv-iters", type=int, default=1,
        help=("CUDA null-vector builder rounds.  1 keeps the historical "
              "single inverse-iteration pass; N>1 enables block subspace "
              "iteration (solve all E columns, then re-orthonormalize them per "
              "aggregation block).  Subspace iteration gives a much better "
              "basis on small lattices (8^3: block coherence 0.87-0.98) but "
              "collapses to noise on L24x64 with the 1e-2 solve tolerance, so "
              "it stays opt-in"))
    parser.add_argument("--seed", type=int, default=42)
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"),
        help="four-direction global boundary phase (x,y,z,t) used by the "
             "null-vector and stencil builders and recorded in the identity")
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None,
        help="QUDA-style convenience alias for --boundary-phase 1 1 1 PT")
    parser.add_argument("--build-device", choices=("cpu", "cuda"),
                        default="cpu")
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="coarse sites per native local-stencil launch.  Measured on the "
             "L24x64 production cache: batch 4 -> 16 -> 32 cuts the stencil "
             "from 240.8 s to 198.4 s to 190.0 s with bit-identical asset "
             "SHA256; the kernel allows up to 64.")
    parser.add_argument("--grid", nargs=4, type=int, default=None)
    parser.add_argument("--ranks", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--reuse-lonv", type=Path, default=None)
    parser.add_argument("--reuse-existing-assets", action="store_true")
    parser.add_argument("--trust-existing-asset", action="append",
                        choices=LEGACY_MG_ASSET_NAMES, default=[])
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _hdf5_gauge_slab(
    path: Path,
    starts: tuple[int, int, int, int],
    local: tuple[int, int, int, int],
    dtype: np.dtype,
) -> np.ndarray:
    import h5py

    lattice_slices = tuple(
        slice(int(starts[axis]), int(starts[axis] + local[axis]))
        for axis in range(4)
    )
    with h5py.File(path, "r") as handle:
        dataset = handle["data"]
        if dataset.ndim != 7:
            raise ValueError(f"unsupported gauge HDF5 shape {dataset.shape}")
        if tuple(dataset.shape[:3]) == (3, 3, 4):
            slab = dataset[(slice(None), slice(None), slice(None),
                            *lattice_slices)]
        elif int(dataset.shape[0]) == 4 and tuple(dataset.shape[-2:]) == (3, 3):
            raw = dataset[(slice(None), *lattice_slices,
                           slice(None), slice(None))]
            slab = qdp_gauge_to_qcu(raw)
        else:
            raise ValueError(f"unsupported gauge HDF5 shape {dataset.shape}")
    return np.ascontiguousarray(slab, dtype=dtype)


def _hdf5_gauge_patch(
    path: Path,
    starts: tuple[int, int, int, int],
    extent: tuple[int, int, int, int],
    dtype: np.dtype,
) -> np.ndarray:
    """Read one periodic QCU/QDP gauge patch without gathering MPI world.

    The QCU layout is read with bounded memory: the modular index sequence on
    each axis splits into maximal runs of consecutive file indices, and every
    run combination is a pure HDF5 hyperslab.  The historical fancy-index
    path read the full axis-3 slab (e.g. 5.1 GB per rank at L48) before
    taking the remaining axes; the run path reads exactly the patch bytes.
    """
    import h5py

    def sorted_axis(dataset: Any, values: np.ndarray, axis: int) -> np.ndarray:
        ordered = np.unique(values)
        selection = [slice(None)] * dataset.ndim
        selection[axis] = ordered
        selected = dataset[tuple(selection)]
        positions = np.searchsorted(ordered, values)
        return np.take(selected, positions, axis=axis)

    def consecutive_runs(values: np.ndarray) -> list[tuple[slice, slice]]:
        # (output slice, file slice) pairs for maximal runs of consecutive
        # source indices; a modular window yields at most two runs per axis.
        runs: list[tuple[slice, slice]] = []
        begin = 0
        for position in range(1, len(values) + 1):
            if (position == len(values)
                    or values[position] != values[position - 1] + 1):
                runs.append((slice(begin, position),
                             slice(int(values[begin]),
                                   int(values[position - 1]) + 1)))
                begin = position
        return runs

    with h5py.File(path, "r") as handle:
        dataset = handle["data"]
        if dataset.ndim != 7:
            raise ValueError(f"unsupported gauge HDF5 shape {dataset.shape}")
        global_shape = tuple(int(value) for value in dataset.shape[-4:])
        indices = tuple(
            (int(starts[axis]) + np.arange(int(extent[axis]))) % global_shape[axis]
            for axis in range(4)
        )
        if tuple(dataset.shape[:3]) == (3, 3, 4):
            value = np.empty(
                (3, 3, 4, *(int(width) for width in extent)), dtype=dtype)
            runs = tuple(consecutive_runs(values) for values in indices)
            for combination in product(*runs):
                source = tuple(item[1] for item in combination)
                target = tuple(item[0] for item in combination)
                value[(slice(None), slice(None), slice(None)) + target] = (
                    dataset[(slice(None), slice(None), slice(None)) + source])
        elif int(dataset.shape[0]) == 4 and tuple(dataset.shape[-2:]) == (3, 3):
            value = sorted_axis(dataset, indices[0], 1)
            value = np.take(value, indices[1], axis=1)
            value = np.take(value, indices[2], axis=2)
            value = np.take(value, indices[3], axis=3)
            value = qdp_gauge_to_qcu(value)
        else:
            raise ValueError(f"unsupported gauge HDF5 shape: {dataset.shape}")
    return np.ascontiguousarray(value, dtype=dtype)


def _lime_gauge_patch(
    path: Path,
    starts: tuple[int, int, int, int],
    extent: tuple[int, int, int, int],
    dtype: np.dtype,
) -> np.ndarray:
    """Read one periodic QCU gauge patch directly from a LIME file.

    Mirrors ``_hdf5_gauge_patch``: each rank reads only its own periodic
    window (each axis splits into at most two consecutive runs) without
    gathering the global LIME gauge through MPI.  At L48 the global gauge is
    ~3 GB; the old ``comm.gather``/``comm.scatter`` path failed with
    ``MPI_ERR_ARG`` on the >2^31-byte pickled gather, and the HDF5 path avoids
    it only for HDF5 inputs.  The returned layout is canonical QCU
    ``[color, color, dir, x, y, z, t]`` in ``dtype``.
    """
    from pyqcu.testing.simple import _lime as _lime_mod
    from pyqcu.testing.simple._layouts import qdp_gauge_to_qcu

    path = Path(path).expanduser()
    records = _lime_mod._lime_records(path)
    file_name = _lime_mod._lime_record_name(
        records, "scidac-private-file-xml", "scidac-file-xml")
    record_name = _lime_mod._lime_record_name(
        records, "scidac-private-record-xml", "scidac-record-xml")
    file_xml = _lime_mod._lime_xml(path, records, file_name)
    record_xml = _lime_mod._lime_xml(path, records, record_name)
    dims = tuple(int(value) for value in file_xml.findtext("dims", "").split())
    if len(dims) != 4:
        raise ValueError(f"invalid LIME lattice dimensions: {dims}")
    if int(record_xml.findtext("datacount", "0")) != 4:
        raise ValueError("only four-link gauge fields are supported")
    if int(record_xml.findtext("colors", "0")) != 3:
        raise ValueError("only Nc=3 gauge fields are supported")
    precision = record_xml.findtext("precision", "D")
    raw_dtype = np.dtype(">c16" if precision == "D" else ">c8")
    offset, length = records["ildg-binary-data"]
    lx, ly, lz, lt = dims
    expected = lx * ly * lz * lt * 4 * 3 * 3 * raw_dtype.itemsize
    if length != expected:
        raise ValueError(f"LIME payload size mismatch: {length} != {expected}")
    raw = np.memmap(path, dtype=raw_dtype, mode="r", offset=offset,
                    shape=(lt, lz, ly, lx, 4, 3, 3))
    global_shape = (lx, ly, lz, lt)
    # Axis order in the QDP memmap is (t, z, y, x); build runs per QCU axis.
    indices_axis = [
        (int(starts[axis]) + np.arange(int(extent[axis]))) % global_shape[axis]
        for axis in range(4)
    ]

    def runs(values: np.ndarray) -> list[tuple[slice, slice]]:
        out: list[tuple[slice, slice]] = []
        begin = 0
        for position in range(1, len(values) + 1):
            if (position == len(values)
                    or values[position] != values[position - 1] + 1):
                out.append((slice(begin, position),
                            slice(int(values[begin]),
                                  int(values[position - 1]) + 1)))
                begin = position
        return out

    qdp = np.empty(
        (4, int(extent[3]), int(extent[2]), int(extent[1]), int(extent[0]),
         3, 3),
        dtype=np.complex64 if precision == "F" else np.complex128)
    for x_out, x_file in runs(indices_axis[0]):
        for y_out, y_file in runs(indices_axis[1]):
            for z_out, z_file in runs(indices_axis[2]):
                for t_out, t_file in runs(indices_axis[3]):
                    block = raw[t_file, z_file, y_file, x_file]
                    qdp[0:4, t_out, z_out, y_out, x_out, :, :] =                         block.transpose(4, 0, 1, 2, 3, 5, 6)
    return np.ascontiguousarray(qdp_gauge_to_qcu(qdp), dtype=dtype)


def _hdf5_gauge_canonical_sha256(path: Path) -> str:
    """Stream the canonical QCU HDF5 gauge digest on rank zero."""
    import h5py

    with h5py.File(path, "r") as handle:
        dataset = handle["data"]
        if tuple(dataset.shape[:3]) == (3, 3, 4):
            return logical_dataset_sha256(dataset)
        if int(dataset.shape[0]) == 4 and tuple(dataset.shape[-2:]) == (3, 3):
            return logical_array_sha256(qdp_gauge_to_qcu(dataset[...]))
        raise ValueError(f"unsupported gauge HDF5 shape: {dataset.shape}")


def _asset_slab_selection(
    starts: Sequence[int],
    local_shape: Sequence[int],
    name: str,
) -> tuple[slice, ...]:
    storage_axes = ASSET_LATTICE_AXES[name]
    selection: list[slice] = [slice(None)] * (max(storage_axes) + 1)
    for axis, storage_axis in enumerate(storage_axes):
        selection[storage_axis] = slice(
            int(starts[axis]), int(starts[axis] + local_shape[axis]))
    return tuple(selection)


def _write_rank_slabs_serial(
    path: Path,
    name: str,
    local_value: np.ndarray,
    global_shape: tuple[int, ...],
    coarse_starts: tuple[int, int, int, int],
    selection_builder: Any,
    comm: Any,
    *,
    create: bool = False,
) -> None:
    """Funnel every rank slab through rank 0 and write with the serial driver.

    h5py's mpio driver sustains only ~30 MB/s on the production filesystem
    (52 s for the 1.56 GB L24x64 cache) while a serial HDF5 write reaches
    >1 GB/s.  The ranks hand their slabs to rank 0 through point-to-point
    messages and rank 0 writes them one by one; the resulting file is
    logically identical to the historical collective path (verified by
    bit-identical asset SHA256).
    """
    import h5py
    import zlib

    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    tag = 20000 + (zlib.crc32(name.encode("utf-8")) % 10000)
    meta = comm.gather(
        (tuple(int(value) for value in coarse_starts),
         tuple(int(value) for value in local_value.shape)), root=0)
    if rank != 0:
        comm.Send(np.ascontiguousarray(local_value), dest=0, tag=tag)
        comm.Barrier()
        return
    with h5py.File(path, "w" if create else "r+") as handle:
        dataset = (
            handle[name] if name in handle else
            handle.create_dataset(name, shape=global_shape,
                                  dtype=local_value.dtype))
        own = np.ascontiguousarray(local_value)
        dataset[selection_builder(meta[0][0], meta[0][1])] = own
        del own
        for source_rank in range(1, size):
            starts, slab_shape = meta[source_rank]
            chunk = np.empty(slab_shape, dtype=local_value.dtype)
            comm.Recv(chunk, source=source_rank, tag=tag)
            dataset[selection_builder(starts, slab_shape)] = chunk
            del chunk
    comm.Barrier()


def _blocked_slab_selection(name: str) -> Any:
    """Selection builder for blocked [E,e,Xc,bx,...] tensors."""

    def build(starts: Any, slab_shape: tuple[int, ...]) -> tuple[slice, ...]:
        return _asset_slab_selection(starts, slab_shape[2::2], name)

    return build


def _asset_slab_storage_selection(name: str) -> Any:
    """Selection builder for tensors whose coarse axes follow the storage map."""
    storage_axes = ASSET_LATTICE_AXES[name]
    ndim = max(storage_axes) + 1

    def build(starts: Any, slab_shape: tuple[int, ...]) -> tuple[slice, ...]:
        selection = [slice(None)] * ndim
        for axis, storage_axis in enumerate(storage_axes):
            selection[storage_axis] = slice(
                int(starts[axis]),
                int(starts[axis]) + int(slab_shape[-4 + axis]))
        return tuple(selection)

    return build


def _create_distributed_lonv(
    path: Path,
    local_lonv: np.ndarray,
    global_shape: tuple[int, ...],
    coarse_starts: tuple[int, int, int, int],
    comm: Any,
) -> None:
    """Write one rank's blocked lonv slab into the staged cache."""
    _write_rank_slabs_serial(
        path, "lonv", local_lonv, global_shape, coarse_starts,
        _blocked_slab_selection("lonv"), comm, create=True)


def _write_distributed_blocked_slab(
    path: Path,
    name: str,
    local_value: np.ndarray,
    global_shape: tuple[int, ...],
    coarse_starts: tuple[int, int, int, int],
    comm: Any,
) -> None:
    """Write one rank's slab of a blocked [E,e,Xc,bx,...] tensor."""
    _write_rank_slabs_serial(
        path, name, local_value, global_shape, coarse_starts,
        _blocked_slab_selection(name), comm)


def _write_rank_slabs_serial_batch(
    path: Path,
    entries: list[tuple[str, np.ndarray, tuple[int, ...], Any]],
    coarse_starts: tuple[int, int, int, int],
    comm: Any,
    *,
    create: bool = False,
) -> None:
    """Write every asset slab through rank 0 in ONE HDF5 handle.

    The per-asset ``h5py.File(path, "r+")`` reopen stalls the AC9R Parastor
    client once the cache file is multi-GB (measured: the L32 c128 build
    froze right after the 4.03 GB lonv dataset in jobs 75609728/75612197/
    75614184, both ranks in dlm_wait_schedule), so every dataset shares one
    handle and one open.  The MPI staging is unchanged: rank 0 receives the
    other ranks' slabs with the historical per-name tags and writes them.
    """
    import h5py
    import zlib

    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    staged = []
    for name, local_value, global_shape, selection_builder in entries:
        tag = 20000 + (zlib.crc32(name.encode("utf-8")) % 10000)
        meta = comm.gather(
            (tuple(int(value) for value in coarse_starts),
             tuple(int(value) for value in local_value.shape)), root=0)
        staged.append((name, local_value, global_shape, selection_builder,
                       tag, meta))
    if rank != 0:
        for name, local_value, _, _, tag, _ in staged:
            comm.Send(np.ascontiguousarray(local_value), dest=0, tag=tag)
        comm.Barrier()
        return
    with h5py.File(path, "w" if create else "r+") as handle:
        for name, local_value, global_shape, selection_builder, tag, meta in \
                staged:
            dataset = (
                handle[name] if name in handle else
                handle.create_dataset(name, shape=global_shape,
                                      dtype=local_value.dtype))
            own = np.ascontiguousarray(local_value)
            dataset[selection_builder(meta[0][0], meta[0][1])] = own
            del own
            for source_rank in range(1, size):
                starts, slab_shape = meta[source_rank]
                chunk = np.empty(slab_shape, dtype=local_value.dtype)
                comm.Recv(chunk, source=source_rank, tag=tag)
                dataset[selection_builder(starts, slab_shape)] = chunk
                del chunk
    comm.Barrier()


def _stage_reused_lonv(path: Path, source: Path, comm: Any) -> None:
    """Publish a validated lonv-only HDF5 scratch file into the staged cache."""
    status = 0
    if int(comm.Get_rank()) == 0:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, path)
            except OSError:
                shutil.copyfile(source, path)
        except BaseException:
            status = 1
    status = int(comm.bcast(status, root=0))
    if status != 0:
        raise RuntimeError(f"failed to stage reused lonv cache {source}")


def _validate_lonv_source(
    path: Path,
    expected_shape: tuple[int, ...],
    dtype: np.dtype,
) -> None:
    import h5py

    with h5py.File(path, "r") as handle:
        if "lonv" not in handle:
            raise ValueError(f"reused cache {path} has no lonv dataset")
        dataset = handle["lonv"]
        if tuple(dataset.shape) != expected_shape:
            raise ValueError(
                f"reused lonv shape {dataset.shape} != {expected_shape}")
        if np.dtype(dataset.dtype) != dtype:
            raise ValueError(
                f"reused lonv dtype {dataset.dtype} != {dtype}")


def _write_distributed_asset_slab(
    path: Path,
    name: str,
    local_value: np.ndarray,
    shape: tuple[int, ...],
    coarse_starts: tuple[int, int, int, int],
    comm: Any,
) -> None:
    """Write one non-lonv cache tensor through rank 0 (serial HDF5)."""
    _write_rank_slabs_serial(
        path, name, local_value, shape, coarse_starts,
        _asset_slab_storage_selection(name), comm)


def _existing_asset_slab_matches(
    path: Path,
    name: str,
    coarse_starts: tuple[int, int, int, int],
    local_value: np.ndarray,
    local_sha256: str,
    comm: Any,
) -> bool:
    """Check an existing tensor slab symmetrically on every MPI rank."""
    import h5py

    matches = False
    with h5py.File(path, "r", driver="mpio", comm=comm) as handle:
        if name in handle:
            dataset = handle[name]
            selection = _asset_slab_selection(
                coarse_starts, local_value.shape[-4:], name)
            slab = dataset[selection]
            matches = logical_array_sha256_chunked(slab) == local_sha256
            del slab
    return all(comm.allgather(bool(matches)))


def _lonv_block_view(lonv: np.ndarray, coord: Sequence[int]) -> np.ndarray:
    """Strided view of one blocked coarse block ``[E, 12, bx, by, bz, bt]``.

    The blocked layout makes a block a strided slice.  Returning the view
    (instead of an ``ascontiguousarray`` copy) lets the pack and patch writes
    copy straight into their destinations; the old helper copied each block
    twice (once to make it contiguous, once into patch/sendbuf).
    """
    return lonv[:, :, coord[0], :, coord[1], :, coord[2], :, coord[3], :]


def _exchange_lonv_patch(
        local_lonv: np.ndarray,
        lattice: Sequence[int],
        grid: Sequence[int],
        mg_grid: Sequence[int],
        patch_starts: Sequence[int],
        patch_extent: Sequence[int],
        comm: Any,
        dtype: np.dtype,
        phase: Sequence[int] | None = None) -> np.ndarray:
    """Assemble the cyclic blocked-lonv patch from the rank-local tensors.

    In-run replacement for the dev cache builder's write-then-read file round
    trip: the blocked layout is ``[E, 12, Xc, bx, Yc, by, Zc, bz, Tc, bt]``
    with the local coarse extents on the even axes, and the patch is the
    cyclic coarse window ``[patch_starts, patch_starts + patch_extent)``.
    The exchange is an Alltoallv of whole coarse blocks; the block data is
    copied (the blocked layout makes a block a strided slice).

    The geometry is symmetric: every rank can enumerate every rank's patch,
    so no request metadata needs to be exchanged first.
    """
    E, sc = int(local_lonv.shape[0]), int(local_lonv.shape[1])
    block = tuple(int(local_lonv.shape[3 + 2 * axis]) for axis in range(4))
    local_coarse = tuple(
        int(local_lonv.shape[2 + 2 * axis]) for axis in range(4))
    step = tuple(_asset_coarse_step(mg_grid, axis) for axis in range(4))
    coarse_global = tuple(
        int(lattice[axis]) // step[axis] for axis in range(4))
    grid = tuple(int(value) for value in grid)
    size = int(comm.Get_size())
    rank = int(comm.Get_rank())
    my_coord = tuple(
        int(value) for value in np.unravel_index(rank, grid, order="C"))
    my_starts = tuple(my_coord[axis] * local_coarse[axis] for axis in range(4))
    block_elems = E * sc
    for value in block:
        block_elems *= value

    def owner_of(global_coord: tuple[int, ...]) -> int:
        coord = tuple(
            global_coord[axis] // local_coarse[axis] for axis in range(4))
        return int(np.ravel_multi_index(coord, grid, order="C"))

    def patch_spec(target_rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Coarse patch window of one rank, from the shared halo convention.

        Every rank must enumerate every rank's window, otherwise the send and
        receive block counts disagree and MPI aborts with MPI_ERR_TRUNCATE
        (the partial-t window is rank-dependent: rank r starts at
        (r*local_t - 2*mg_grid) mod lattice_t).
        """
        target_local, _, target_coord = local_geometry(
            lattice, grid, target_rank)
        signs = (tuple(int(value) for value in phase)
                 if phase is not None else (1, 1, 1, 1))
        spec = tuple(
            _phase_safe_patch_axis(
                int(lattice[axis]), int(target_local[axis]),
                int(target_coord[axis]), int(mg_grid[axis]), signs[axis])
            for axis in range(4))
        starts = tuple(
            int(item[0]) // step[axis] for axis, item in enumerate(spec))
        extent = tuple(
            int(item[1]) // step[axis] for axis, item in enumerate(spec))
        return starts, extent

    my_spec = patch_spec(rank)
    if (my_spec[0] != tuple(int(value) for value in patch_starts)
            or my_spec[1] != tuple(int(value) for value in patch_extent)):
        raise ValueError(
            f"lonv patch window {tuple(patch_starts)}/{tuple(patch_extent)} "
            f"does not match the shared geometry {my_spec}")

    def patch_blocks(target_rank: int) -> list[tuple[int, ...]]:
        starts, extent = patch_spec(target_rank)
        ranges = [
            _periodic_dataset_ranges(
                starts[axis] % coarse_global[axis],
                extent[axis], coarse_global[axis])
            for axis in range(4)
        ]
        blocks: list[tuple[int, ...]] = []
        for xs, _ in ranges[0]:
            for ys, _ in ranges[1]:
                for zs, _ in ranges[2]:
                    for ts, _ in ranges[3]:
                        for gx in range(xs.start, xs.stop):
                            for gy in range(ys.start, ys.stop):
                                for gz in range(zs.start, zs.stop):
                                    for gt in range(ts.start, ts.stop):
                                        blocks.append((gx, gy, gz, gt))
        return blocks

    patch_shape = (
        E, sc, int(patch_extent[0]), block[0], int(patch_extent[1]), block[1],
        int(patch_extent[2]), block[2], int(patch_extent[3]), block[3])
    spatial_direct = all(
        int(patch_extent[axis]) == local_coarse[axis]
        and int(my_starts[axis]) == int(patch_starts[axis])
        for axis in range(3))
    # The whole-layer spatial_direct path below computes its own layer
    # metadata; skip the per-block enumeration/sort on that path (the block
    # lists are only consumed by the fallback exchange).
    patches = None
    send_blocks = None
    recv_blocks = None
    if not spatial_direct:
        patches = [patch_blocks(target) for target in range(size)]
        send_blocks = [[] for _ in range(size)]
        recv_blocks = [[] for _ in range(size)]
        for target in range(size):
            if target == rank:
                continue
            for global_coord in patches[target]:
                if owner_of(global_coord) == rank:
                    send_blocks[target].append(global_coord)
        for global_coord in patches[rank]:
            owner = owner_of(global_coord)
            if owner != rank:
                recv_blocks[owner].append(global_coord)

        # Stream the exchange in bounded chunks.  A single Alltoallv with
        # every send and receive block resident needs ~2 GB at L48 (patch 2 GB
        # + send ~0.5 GB + recv ~1.5 GB), which pushed the 13.5 GB per-task
        # cgroup over the limit and OOM-killed the 8-rank L48 sample.  Both
        # sides sort the intersection by global block coordinate so chunk k
        # carries the same blocks on both ends (the send and receive lists are
        # the same set, but they are enumerated in different patch orders).
        for values in send_blocks:
            values.sort()
        for values in recv_blocks:
            values.sort()
    patch = np.empty(patch_shape, dtype=dtype)
    if spatial_direct:
        # When the patch carries the full spatial coarse extent at the rank's
        # origin (t-only decomposition), every spatial block is aligned.
        # Exchange whole local t layers instead of per-block chunks: each
        # layer is one contiguous payload and one strided assignment at both
        # ends (bitwise identical).
        layer_elems = int(patch.size // int(patch_extent[3]))
        layer_shape = patch_shape[:8] + (patch_shape[9],)
        import torch as _torch
        torch_local = _torch.from_numpy(local_lonv)
        torch_patch = _torch.from_numpy(patch)
        def _copy_local_layers() -> None:
            if os.environ.get("PYQCU_LONV_MERGE_LOCAL", "1") not in ("0", ""):
                # Copy consecutive local t layers as one strided run: the
                # local layout has Tc adjacent to bt, so a run of k layers is
                # one contiguous k*bt block per coarse site instead of k
                # separate 1*bt transfers (bitwise identical).
                runs: list[tuple[int, int, int]] = []
                run_layer = -1
                run_patch = -1
                run_count = 0
                for layer in range(local_coarse[3]):
                    patch_t = (my_starts[3] + layer
                               - int(patch_starts[3])) % coarse_global[3]
                    if patch_t >= int(patch_extent[3]):
                        if run_count:
                            runs.append((run_layer, run_patch, run_count))
                            run_count = 0
                        continue
                    if (run_count and layer == run_layer + run_count
                            and patch_t == run_patch + run_count):
                        run_count += 1
                    else:
                        if run_count:
                            runs.append((run_layer, run_patch, run_count))
                        run_layer, run_patch, run_count = layer, patch_t, 1
                if run_count:
                    runs.append((run_layer, run_patch, run_count))
                for layer_start, patch_start, count in runs:
                    torch_patch.narrow(8, patch_start, count).copy_(
                        torch_local.narrow(8, layer_start, count))
            else:
                for layer in range(local_coarse[3]):
                    patch_t = (my_starts[3] + layer
                               - int(patch_starts[3])) % coarse_global[3]
                    if patch_t >= int(patch_extent[3]):
                        continue
                    torch_patch.select(8, patch_t).copy_(
                        torch_local.select(8, layer))

        my_global_layers = [
            (int(my_starts[3]) + layer) % coarse_global[3]
            for layer in range(local_coarse[3])]
        send_layers: list[list[int]] = [[] for _ in range(size)]
        recv_layers: list[list[tuple[int, int]]] = [[] for _ in range(size)]
        for target in range(size):
            if target == rank:
                continue
            tstarts, textent = patch_spec(target)
            tbase = int(tstarts[3]) % coarse_global[3]
            wanted = {
                (tbase + index) % coarse_global[3]
                for index in range(int(textent[3]))}
            pairs = sorted(
                (global_t, layer)
                for layer, global_t in enumerate(my_global_layers)
                if global_t in wanted
                and owner_of((0, 0, 0, global_t)) == rank)
            send_layers[target] = [layer for _, layer in pairs]
        for index in range(int(patch_extent[3])):
            global_t = (int(patch_starts[3]) + index) % coarse_global[3]
            owner = owner_of((0, 0, 0, global_t))
            if owner != rank:
                patch_t = (global_t - int(patch_starts[3])) % coarse_global[3]
                recv_layers[owner].append((global_t, patch_t))
        for owner in range(size):
            recv_layers[owner].sort(key=lambda item: item[0])
        send_counts = [
            len(layers) * layer_elems for layers in send_layers]
        recv_counts = [
            len(layers) * layer_elems for layers in recv_layers]
        send_displs = [0] * size
        recv_displs = [0] * size
        for index in range(1, size):
            send_displs[index] = (
                send_displs[index - 1] + send_counts[index - 1])
            recv_displs[index] = (
                recv_displs[index - 1] + recv_counts[index - 1])
        unpack_plan = None
        if (os.environ.get("PYQCU_LONV_PERMUTE_UNPACK", "1")
                not in ("0", "") and layer_elems > 0
                and all(len(layers) <= 1 for layers in recv_layers)):
            slots = []
            for owner in range(size):
                for _global_t, patch_t in recv_layers[owner]:
                    slots.append((patch_t, owner))
            if slots:
                slots.sort()
                positions = [patch_t for patch_t, _owner in slots]
                step = positions[1] - positions[0] if len(positions) > 1 else 1
                ok = step > 0 and positions[0] >= 0 and all(
                    positions[index] == positions[0] + index * step
                    for index in range(len(positions)))
                if ok:
                    recv_displs = [0] * size
                    for slot_index, (_patch_t, owner) in enumerate(slots):
                        recv_displs[owner] = slot_index * layer_elems
                    unpack_plan = (positions[0], step, len(positions))
        local_thread = None
        local_error: list[BaseException] = []

        def _local_worker() -> None:
            try:
                _copy_local_layers()
            except BaseException as exc:  # noqa: BLE001
                local_error.append(exc)

        sendbuf = np.empty(sum(send_counts), dtype=dtype)
        try:
            # The local-layer copy writes patch positions disjoint from the
            # remote receive slots, so overlap it with pack + Alltoallv
            # (2026-12-21 A/B: lonv_exchange -14--18%, setup total -1--3%,
            # bitwise identical).  PYQCU_LONV_OVERLAP_LOCAL=0 restores the
            # synchronous copy.
            if os.environ.get(
                    "PYQCU_LONV_OVERLAP_LOCAL", "1").strip().lower() not in (
                        "0", "", "false", "no", "off"):
                import threading
                local_thread = threading.Thread(
                    target=_local_worker, name="lonv-local-copy")
                local_thread.start()
            else:
                _copy_local_layers()
            torch_send = _torch.from_numpy(sendbuf)
            for target in range(size):
                offset = send_displs[target]
                for layer in send_layers[target]:
                    torch_send.narrow(0, offset, layer_elems).view(
                        layer_shape).copy_(torch_local.select(8, layer))
                    offset += layer_elems
            recvbuf = np.empty(sum(recv_counts), dtype=dtype)
            comm.Alltoallv(
                [sendbuf, (send_counts, send_displs)],
                [recvbuf, (recv_counts, recv_displs)])
            torch_recv = _torch.from_numpy(recvbuf)
            if unpack_plan is not None:
                first, step, count = unpack_plan
                src = torch_recv.view(
                    (count,) + layer_shape).permute(
                        1, 2, 3, 4, 5, 6, 7, 8, 0, 9)
                stop = first + step * (count - 1) + 1
                torch_patch[..., first:stop:step, :].copy_(src)
            else:
                for owner in range(size):
                    offset = recv_displs[owner]
                    for _global_t, patch_t in recv_layers[owner]:
                        torch_patch.select(8, patch_t).copy_(
                            torch_recv.narrow(0, offset, layer_elems).view(
                                layer_shape))
                        offset += layer_elems
        finally:
            if local_thread is not None:
                local_thread.join()
        if local_error:
            raise local_error[0]
        return patch
    else:
        for global_coord in patches[rank]:
            if owner_of(global_coord) != rank:
                continue
            patch_coord = tuple(
                (global_coord[axis] - int(patch_starts[axis]))
                % coarse_global[axis] for axis in range(4))
            local_coord = tuple(
                global_coord[axis] - my_starts[axis] for axis in range(4))
            patch[:, :, patch_coord[0], :, patch_coord[1], :,
                  patch_coord[2], :, patch_coord[3], :] = (
                      _lonv_block_view(local_lonv, local_coord))
    chunk_blocks = 16
    longest = max(
        [len(values) for values in send_blocks]
        + [len(values) for values in recv_blocks] + [0])
    # The chunk count must be identical on every rank (Alltoallv is
    # collective); the per-rank list lengths differ, so take the global max.
    from mpi4py import MPI as _MPI
    longest = int(comm.allreduce(longest, op=_MPI.MAX))
    for start in range(0, longest, chunk_blocks):
        send_counts = [
            (min(chunk_blocks, len(values) - start) * block_elems
             if len(values) > start else 0)
            for values in send_blocks]
        recv_counts = [
            (min(chunk_blocks, len(values) - start) * block_elems
             if len(values) > start else 0)
            for values in recv_blocks]
        send_displs = [0] * size
        recv_displs = [0] * size
        for index in range(1, size):
            send_displs[index] = (
                send_displs[index - 1] + send_counts[index - 1])
            recv_displs[index] = (
                recv_displs[index - 1] + recv_counts[index - 1])
        sendbuf = np.empty(sum(send_counts), dtype=dtype)
        for target in range(size):
            offset = send_displs[target]
            for global_coord in send_blocks[target][start:start + chunk_blocks]:
                local_coord = tuple(
                    global_coord[axis] - my_starts[axis] for axis in range(4))
                send_view = sendbuf[offset:offset + block_elems].reshape(
                    E, sc, block[0], block[1], block[2], block[3])
                send_view[...] = _lonv_block_view(local_lonv, local_coord)
                offset += block_elems
        recvbuf = np.empty(sum(recv_counts), dtype=dtype)
        comm.Alltoallv(
            [sendbuf, (send_counts, send_displs)],
            [recvbuf, (recv_counts, recv_displs)])
        for owner in range(size):
            offset = recv_displs[owner]
            for global_coord in recv_blocks[owner][start:start + chunk_blocks]:
                patch_coord = tuple(
                    (global_coord[axis] - int(patch_starts[axis]))
                    % coarse_global[axis] for axis in range(4))
                patch[:, :, patch_coord[0], :, patch_coord[1], :,
                      patch_coord[2], :, patch_coord[3], :] = recvbuf[
                          offset:offset + block_elems].reshape(
                              E, sc, block[0], block[1], block[2], block[3])
                offset += block_elems
    return patch


def _build_patch_clovers(
        gauge_patch: np.ndarray,
        patch_lattice: Sequence[int],
        mass: float,
        csw: float,
        dtype: np.dtype,
        device_name: str,
        gauge_parity: np.ndarray | None = None,
        device_output: dict[str, Any] | None = None) -> tuple[Any, ...]:
    """Build the patch Clover term and inverse from the periodic gauge.

    The boundary phase is a hopping twist, not a change of the Clover field:
    the fine operator (and QUDA's ``loadCloverQuda``) builds the Clover from
    the periodic gauge, so the stencil's Clover must come from the *unflipped*
    patch even when its dslash runs on the flipped one.  Flipping the
    boundary link changes the plaquettes through it, which would corrupt the
    Clover exactly at the boundary sites the flip is meant to repair.
    """
    patch_lattice = tuple(int(value) for value in patch_lattice)
    fine_odd = (*patch_lattice[:3], patch_lattice[3] // 2)
    onsite_shape = (4, 3, 4, 3, *fine_odd)
    # applyCloversQcu consumes the parity-compressed KUPL layout, exactly like
    # the builder's gauge_to_parity() conversion (the C++ clover entry reads
    # [2,3,3,4,x,y,z,t/2], not the full [3,3,4,...] field).
    if gauge_parity is None:
        gauge_parity = canonical_gauge(gauge_patch)
    else:
        gauge_parity = np.ascontiguousarray(gauge_parity)
    if gauge_parity.shape != (2, 3, 3, 4, *fine_odd):
        raise ValueError(
            f"patch gauge parity shape {gauge_parity.shape} does not match "
            f"{(2, 3, 3, 4, *fine_odd)}")
    if device_name.startswith("cuda"):
        import torch
        from pyqcu.cuda import define, qcu
        device = torch.device(device_name)
        torch_dtype = (torch.complex64 if dtype == np.dtype(np.complex64)
                       else torch.complex128)
        # The tagged stencil consumes only the even-parity Clover inverse and
        # the odd-parity Clover matrix (multigrid_local_onsite_inverse uses
        # clover_even_inv, multigrid_local_onsite_subtract uses clover_odd);
        # the other two tensors are unused there.  Building all four costs
        # 4 x 2.4 GB on the L32 c128 patch and OOMs the 16 GB DCU, so build
        # the two needed tensors, free the scratch ones, and duplicate them
        # into the (even, odd, even_inv, odd_inv) tuple.  The A-basis path
        # (PYQCU_MG_NULL_A) really uses all four, so keep the full build
        # there.
        a_basis = os.environ.get("PYQCU_MG_NULL_A") is not None
        if a_basis:
            tensors = [
                torch.empty(onsite_shape, dtype=torch_dtype, device=device)
                for _ in range(4)]
        else:
            tensors = [
                torch.empty(onsite_shape, dtype=torch_dtype, device=device)
                for _ in range(2)]
        gauge_device = torch.from_numpy(
            gauge_parity).to(device=device, dtype=torch_dtype).contiguous()
        if device_output is not None:
            device_output["gauge_device"] = gauge_device
        # The Clover kernels run on the QCU set's non-blocking stream; the
        # gauge H2D copy above is on torch's default stream.  Order them, or
        # a large patch can build Clovers from a partially copied gauge.
        torch.cuda.synchronize(device)
        params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
        params[define._LAT_X_], params[define._LAT_Y_] = patch_lattice[:2]
        params[define._LAT_Z_], params[define._LAT_T_] = patch_lattice[2:]
        params[define._LAT_XYZT_] = int(np.prod(patch_lattice))
        params[define._GRID_X_] = params[define._GRID_Y_] = 1
        params[define._GRID_Z_] = params[define._GRID_T_] = 1
        params[define._NODE_RANK_] = 0
        params[define._NODE_SIZE_] = 1
        params[define._DATA_TYPE_] = int(define.epytd(torch_dtype).item())
        params[define._SET_INDEX_] = 0
        params[define._SET_PLAN_] = define._SET_PLAN2_
        argv = define.make_argv(
            float(mass), csw=float(csw), atol=1.0e-7,
            data_type=int(params[define._DATA_TYPE_]))
        set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
        qcu.applyInitQcu(set_ptrs, params, argv)
        try:
            if a_basis:
                params[define._PARITY_] = 0
                qcu.applyCloversQcu(
                    tensors[0], tensors[2], gauge_device, set_ptrs, params)
                params[define._PARITY_] = 1
                qcu.applyCloversQcu(
                    tensors[1], tensors[3], gauge_device, set_ptrs, params)
            else:
                # even_inv = tensors[0], odd = tensors[1].  The Clover kernel
                # supports in-place inverse (clover == clover_inv skips the
                # copy) and make-only mode (skips the unused odd inverse), so
                # no scratch tensor or unused inverse work is needed.
                params[define._PARITY_] = 0
                qcu.applyCloversQcu(
                    tensors[0], tensors[0], gauge_device, set_ptrs, params)
                params[define._PARITY_] = 1
                previous_make_only = os.environ.get(
                    "PYQCU_CLOVER_MAKE_ONLY")
                os.environ["PYQCU_CLOVER_MAKE_ONLY"] = "1"
                try:
                    qcu.applyCloversQcu(
                        tensors[1], tensors[1], gauge_device, set_ptrs,
                        params)
                finally:
                    if previous_make_only is None:
                        os.environ.pop("PYQCU_CLOVER_MAKE_ONLY", None)
                    else:
                        os.environ["PYQCU_CLOVER_MAKE_ONLY"] = (
                            previous_make_only)
            torch.cuda.synchronize(device)
        finally:
            qcu.applyEndQcu(set_ptrs, params)
        if os.environ.get("PYQCU_MG_PATCH_NORMS") == "1":
            print("PYQCU::CXX::MG_CACHE:\n patch clover maxabs "
                  f"even_inv={float(tensors[0].abs().max()):.3e} "
                  f"odd={float(tensors[1].abs().max()):.3e} "
                  f"lattice={patch_lattice}", flush=True)
        if a_basis:
            return tuple(tensors)
        return (tensors[0], tensors[1], tensors[0], tensors[1])
    from pyqcu.kupl import define as kdefine
    from pyqcu.kupl import qcu as kqcu
    tensors = [np.empty(onsite_shape, dtype=dtype) for _ in range(4)]
    params = np.zeros(58, dtype=np.int32)
    params[0:4] = patch_lattice
    params[4] = int(np.prod(patch_lattice))
    params[5:9] = 1
    params[10], params[11] = 0, 1
    params[13] = 1000
    params[14] = (kdefine.LAT_C64 if dtype == np.dtype(np.complex64)
                  else kdefine.LAT_C128)
    params[15] = 0
    params[kdefine._SET_PLAN_] = kdefine._SET_PLAN2_
    argv = np.zeros(
        8, dtype=np.float32 if dtype == np.dtype(np.complex64) else np.float64)
    argv[0], argv[1], argv[2], argv[7] = float(mass), 1.0e-7, 0.1, float(csw)
    set_ptrs = np.zeros(kdefine._SET_PTRS_SIZE_, dtype=np.int64)
    args = {
        name: NumpyTensor(value) for name, value in (
            ("gauge", gauge_parity),
            ("even", tensors[0]), ("odd", tensors[1]),
            ("even_inv", tensors[2]), ("odd_inv", tensors[3]),
            ("params", params), ("argv", argv), ("set_ptrs", set_ptrs))
    }
    kqcu.applyInitQcu(args["set_ptrs"], args["params"], args["argv"])
    try:
        params[kdefine._PARITY_] = 0
        kqcu.applyCloversQcu(
            args["even"], args["even_inv"], args["gauge"], args["set_ptrs"],
            args["params"])
        params[kdefine._PARITY_] = 1
        kqcu.applyCloversQcu(
            args["odd"], args["odd_inv"], args["gauge"], args["set_ptrs"],
            args["params"])
    finally:
        kqcu.applyEndQcu(args["set_ptrs"], args["params"])
    return tuple(tensors)


def build_in_run_mg_assets(
        gauge_full: np.ndarray,
        lattice: Sequence[int],
        grid: Sequence[int],
        local_lattice: Sequence[int],
        coordinate: Sequence[int],
        comm: Any,
        *,
        mass: float,
        csw: float,
        dof: Sequence[int],
        mg_grid: Sequence[int],
        nv_iters: int,
        nv_tol: float,
        nv_solve_atol: float | None,
        nv_smooth_steps: int = 0,
        seed: int,
        batch_size: int,
        boundary_phase: Any,
        dtype: np.dtype,
        gauge_patch_path: Path | None,
        device_name: str,
        verbose: bool = False,
        return_device: bool = False,
) -> tuple[tuple[tuple[np.ndarray], ...], dict[str, float]]:
    """Build the level-1 Legacy-MG hierarchy in-run on every MPI rank.

    This is the production replacement for the dev cache builder: QUDA builds
    the hierarchy on the fly and never touches a cache, and a propagator group
    solves many right-hand sides on one hierarchy, so the setup cost is
    amortised.  The pieces are the same as ``_main_native``'s cache build:

    1. distributed null vectors from ``applyMultigridBuildNullVectorsQcu``;
    2. the rank's cyclic lonv overlap patch, assembled by an MPI block
       exchange (``_exchange_lonv_patch``) instead of the write-then-read
       HDF5 round trip;
    3. the gauge overlap patch (parallel HDF5 read of the production gauge,
       or a gather for smeared/LIME inputs);
    4. the 33-tensor coarse stencil via ``build_coarse_assets``.

    The tagged stencil defaults to the device demux (``PYQCU_MG_DEMUX_GPU``)
    in this in-run path only: production setups have no persisted cache values
    to match, and it cuts the host-only Cholesky demux from the critical path.
    Cache builders keep the host demux default; set
    ``PYQCU_MG_INRUN_HOST_DEMUX=1`` to force the host path in-run.

    In-run c64 null builds also default the distributed BiCGStab inner loop to
    a single stream (``PYQCU_BISTABCG_SINGLE_STREAM=1``, bitwise identical
    assets, lower null-builder wall time) and reuse the block-diagonal probe,
    compact Clover packing and warm-start A*x0 across the column solves
    (``PYQCU_BISTABCG_OP_CACHE=1``, bitwise identical assets).  Set
    ``PYQCU_MG_INRUN_LEGACY_STREAMS=1`` or
    ``PYQCU_BISTABCG_SINGLE_STREAM=0`` for the legacy five-stream loop, and
    ``PYQCU_BISTABCG_OP_CACHE=0`` for per-solve operator preparation; cache
    builders are unchanged.

    Returns the rank-local asset slabs in the same flat structure as
    ``mpi/_common.load_coarse_assets(with_left=True)``:
    ``(lonv, hnn, hdg, sit, None)``.
    """
    import argparse

    # The tagged-source QUDA-style setup is what makes the local 33-stencil
    # build valid with window=8; without it build_coarse_assets silently
    # leaves the S-layout tensors at zero (the Galerkin 5.0x trap).
    os.environ.setdefault("PYQCU_MG_QUDA_SETUP", "1")
    lattice = tuple(int(value) for value in lattice)
    grid = tuple(int(value) for value in grid)
    local_lattice = tuple(int(value) for value in local_lattice)
    mg_grid = tuple(int(value) for value in mg_grid)
    stats: dict[str, float] = {}
    entry_stage = time.perf_counter()

    namespace = argparse.Namespace(
        mass=float(mass), csw=float(csw), dof=list(dof),
        mg_grid=list(mg_grid), nv_iters=int(nv_iters),
        nv_tol=float(nv_tol), nv_solve_atol=nv_solve_atol,
        nv_smooth_steps=int(nv_smooth_steps), nv_singular=False,
        seed=int(seed),
        boundary_phase=boundary_phase, t_boundary=None,
        verbose=bool(verbose))
    phase = tuple(int(value) for value in boundary_phase)
    patch_spec = tuple(
        _phase_safe_patch_axis(
            lattice[axis], local_lattice[axis], coordinate[axis],
            mg_grid[axis], phase[axis])
        for axis in range(4))
    patch_starts = tuple(item[0] for item in patch_spec)
    patch_extent = tuple(item[1] for item in patch_spec)
    patch_centers = tuple(item[2] for item in patch_spec)
    coarse_centers = tuple(
        patch_centers[axis] // _asset_coarse_step(mg_grid, axis)
        for axis in range(4))
    fine_odd = (*local_lattice[:3], local_lattice[3] // 2)
    if local_lattice[3] % 2 or any(
            fine_odd[axis] % mg_grid[axis] for axis in range(4)):
        # The native null-vector builder lays out blocks with
        # bt = fine_odd[t] / mg_grid[t] from the t/2 checkerboard extent; a
        # non-divisible fine_odd (e.g. L48 48^3x96 with grid [1,1,1,8]:
        # local_t=12 -> fine_odd_t=6, 6 % 4 != 0) floors to the wrong block
        # extent and the orthogonalization kernel writes out of bounds
        # (KERNEL VMFault on DCU).  Fail closed with the geometry instead.
        raise ValueError(
            "in-run MG requires fine_odd lattice "
            f"{fine_odd} divisible by mg-grid {mg_grid} "
            f"(local lattice {local_lattice}, grid {grid}); choose a grid "
            "where local_t/2 is a multiple of mg_grid[3] (e.g. L48 8 ranks "
            "grid [2,1,1,4] gives fine_odd [24,48,48,12], coarse "
            "[6,12,12,3])")
    local_coarse = tuple(
        fine_odd[axis] // mg_grid[axis] for axis in range(4))
    lonv_patch_starts = tuple(
        patch_starts[axis] // _asset_coarse_step(mg_grid, axis)
        for axis in range(4))
    lonv_patch_extent = tuple(
        patch_extent[axis] // _asset_coarse_step(mg_grid, axis)
        for axis in range(4))

    # Phase overlap (2026-12-13): the production HDF5 gauge patch is host I/O
    # and the patch Clover build is device work; neither depends on the null
    # vectors.  Read the patch in a background thread under the null-vector
    # build, then let the Clover build overlap the MPI lonv exchange (the
    # device is idle there).  The non-HDF5 gather path stays serial because it
    # uses MPI collectives.
    gauge_thread = None
    threaded: dict[str, Any] = {}
    null_done = None
    if gauge_patch_path is not None:
        import threading

        null_done = threading.Event()

        def _gauge_and_clovers() -> None:
            try:
                read_stage = time.perf_counter()
                _patch_path = Path(gauge_patch_path)
                if _patch_path.suffix.lower() == ".lime":
                    patch = _lime_gauge_patch(
                        _patch_path, patch_starts, patch_extent, dtype)
                else:
                    patch = _hdf5_gauge_patch(
                        _patch_path, patch_starts, patch_extent, dtype)
                threaded["gauge_patch"] = patch
                # One parity conversion serves both the patch Clover build and
                # the stencil builder.  Converting twice used to add a second
                # full-patch gather to the setup critical path; doing it here
                # also overlaps it with the null-vector build.
                threaded["gauge_parity"] = canonical_gauge(patch)
                threaded["gauge_seconds"] = time.perf_counter() - read_stage
                # Never touch the device while the null builder owns it.
                null_done.wait()
                clover_stage = time.perf_counter()
                threaded["clover_assets"] = _build_patch_clovers(
                    patch, patch_extent, mass, csw, dtype, device_name,
                    gauge_parity=threaded["gauge_parity"],
                    device_output=threaded)
                threaded["clover_seconds"] = time.perf_counter() - clover_stage
            except BaseException as exc:  # noqa: BLE001
                threaded["error"] = exc

        gauge_thread = threading.Thread(
            target=_gauge_and_clovers, name="mg-gauge-clover")
        gauge_thread.start()

    stage = time.perf_counter()
    null_source = os.environ.get("PYQCU_MG_NULL_SOURCE")
    if null_source:
        # Diagnostic: reuse a global blocked lonv (e.g. the 1-rank dump) and
        # take this rank's slab, so the exchange/stencil path can be tested
        # with a known-good null space.
        import h5py
        with h5py.File(null_source, "r") as handle:
            global_lonv = handle["lonv"][...]
        starts = tuple(
            int(coordinate[axis]) * local_coarse[axis] for axis in range(4))
        local_lonv = np.ascontiguousarray(global_lonv[
            :, :,
            slice(starts[0], starts[0] + local_coarse[0]), :,
            slice(starts[1], starts[1] + local_coarse[1]), :,
            slice(starts[2], starts[2] + local_coarse[2]), :,
            slice(starts[3], starts[3] + local_coarse[3]), :], dtype=dtype)
        stats["null_vector_total_seconds"] = 0.0
        stats["null_vector_source"] = "external"
    else:
        # In-run c64 null builds run 48 inner Clover BiCGStab solves; the
        # single-stream distributed loop removes six per-iteration host
        # stream synchronizations (2026-12-21 A/B: null -5-6%) and the
        # operator/warm-start reuse cache skips repeated block-diagonal probe,
        # compact packing and A*x0 work (A/B: null -3.3% L24 / -1.4% L32) while
        # keeping the null vectors and coarse stencil bitwise identical.
        # Cache builders keep both legacy defaults.
        single_prev = os.environ.get("PYQCU_BISTABCG_SINGLE_STREAM")
        single_defaulted = False
        op_cache_prev = os.environ.get("PYQCU_BISTABCG_OP_CACHE")
        op_cache_defaulted = False
        if dtype == np.dtype(np.complex64):
            if (single_prev is None
                    and os.environ.get(
                        "PYQCU_MG_INRUN_LEGACY_STREAMS", "0").strip().lower()
                    not in ("1", "true", "yes", "on")):
                os.environ["PYQCU_BISTABCG_SINGLE_STREAM"] = "1"
                single_defaulted = True
            if op_cache_prev is None:
                os.environ["PYQCU_BISTABCG_OP_CACHE"] = "1"
                op_cache_defaulted = True
        try:
            local_lonv, null_timings = _build_cuda_null_vectors(
                gauge_full, local_lattice, grid, comm, namespace, dtype)
        finally:
            if single_defaulted:
                os.environ.pop("PYQCU_BISTABCG_SINGLE_STREAM", None)
            if op_cache_defaulted:
                os.environ.pop("PYQCU_BISTABCG_OP_CACHE", None)
        stats.update(null_timings)
        stats["null_vector_total_seconds"] = time.perf_counter() - stage
        # Return the null builder's Clover blocks to the driver before the
        # stencil build allocates its own patch-sized Clover tensors; the torch
        # caching allocator otherwise keeps both generations resident.
        import torch as _torch
        _torch.cuda.empty_cache()
    if null_done is not None:
        null_done.set()

    stage = time.perf_counter()
    lonv_patch = _exchange_lonv_patch(
        local_lonv, lattice, grid, mg_grid, lonv_patch_starts,
        lonv_patch_extent, comm, dtype, phase=phase)
    stats["lonv_exchange_seconds"] = time.perf_counter() - stage

    if gauge_thread is not None:
        gauge_thread.join()
        if "error" in threaded:
            raise threaded["error"]
        gauge_patch = threaded["gauge_patch"]
        gauge_parity = threaded["gauge_parity"]
        gauge_device_in = threaded.pop("gauge_device", None)
        clover_assets = threaded["clover_assets"]
        stats["gauge_patch_seconds"] = threaded["gauge_seconds"]
        stats["clover_patch_seconds"] = threaded["clover_seconds"]
    else:
        stage = time.perf_counter()
        global_gauge = _global_gauge(gauge_full, lattice, grid, comm)
        gauge_patches = None
        if int(comm.Get_rank()) == 0:
            assert global_gauge is not None
            gauge_patches = []
            for source_rank in range(int(comm.Get_size())):
                source_local, _, source_coordinate = local_geometry(
                    lattice, grid, source_rank)
                source_spec = tuple(
                    _phase_safe_patch_axis(
                        lattice[axis], source_local[axis],
                        source_coordinate[axis], mg_grid[axis], phase[axis])
                    for axis in range(4))
                gauge_patches.append(_periodic_patch(
                    global_gauge,
                    tuple(item[0] for item in source_spec),
                    tuple(item[1] for item in source_spec)))
            del global_gauge
        gauge_patch = comm.scatter(gauge_patches, root=0)
        gauge_patch = np.ascontiguousarray(gauge_patch, dtype=dtype)
        stats["gauge_patch_seconds"] = time.perf_counter() - stage
        stage = time.perf_counter()
        gauge_parity = canonical_gauge(gauge_patch)
        device_holder: dict[str, Any] = {}
        clover_assets = _build_patch_clovers(
            gauge_patch, patch_extent, mass, csw, dtype, device_name,
            gauge_parity=gauge_parity, device_output=device_holder)
        gauge_device_in = device_holder.get("gauge_device")
        stats["clover_patch_seconds"] = time.perf_counter() - stage

    # In-run production setups have no persisted cache values to preserve, so
    # use the device demux by default (2026-12-21 A/B: L24 stencil_total
    # 2.10 -> 1.40 s, L32 6.13 -> 4.03 s, both PASS with gate_events=0).
    # Cache builders keep the host demux default because their manifests were
    # generated with it and the last bits differ.  An explicit
    # PYQCU_MG_DEMUX_GPU always wins; PYQCU_MG_INRUN_HOST_DEMUX=1 opts out.
    demux_prev = os.environ.get("PYQCU_MG_DEMUX_GPU")
    demux_defaulted = False
    if (device_name.startswith("cuda") and demux_prev is None
            and os.environ.get("PYQCU_MG_INRUN_HOST_DEMUX", "0").strip().lower()
            not in ("1", "true", "yes", "on")):
        os.environ["PYQCU_MG_DEMUX_GPU"] = "1"
        demux_defaulted = True
    stage = time.perf_counter()
    try:
        patch_assets = build_coarse_assets(
            gauge_patch, patch_extent, float(mass),
            1.0 / (2.0 * float(mass) + 8.0), float(csw), dtype, 2,
            list(dof[:2]), list(mg_grid), int(nv_iters), int(seed),
            verbose=bool(verbose), local_stencil=True,
            local_stencil_batch_size=int(batch_size),
            # The phase-safe patch ends at the twisted global boundary whenever
            # the window would contain it, so the validated hop-sign path
            # applies the phase at the right link.
            boundary_phase=phase,
            boundary_positions=_boundary_sign_positions(
                patch_starts, patch_extent, lattice, phase),
            device_name=device_name, gauge_parity=gauge_parity,
            gauge_device_in=gauge_device_in,
            setup_stats=stats, supplied_null_vectors=lonv_patch,
            clover_assets=clover_assets,
            validate_galerkin=_patch_galerkin_enabled(),
            host_starts=coarse_centers, host_shape=local_coarse,
            device_assets=bool(return_device and device_name.startswith("cuda")))
    finally:
        if demux_defaulted:
            os.environ.pop("PYQCU_MG_DEMUX_GPU", None)
    stats["stencil_total_seconds"] = time.perf_counter() - stage
    # The coarse stencil has copied everything it needs; drop the patch
    # Clover tensors and their cached GPU blocks before the fine solve.
    clover_assets = None
    threaded.pop("clover_assets", None)
    threaded.clear()
    try:
        import torch as _torch
        _torch.cuda.empty_cache()
    except Exception:
        pass
    del lonv_patch, gauge_patch

    if device_name.startswith("cuda"):
        local_assets = tuple(value[0] for value in patch_assets)
    else:
        local_assets = tuple(
            _asset_patch_view(value[0], name, coarse_centers, local_coarse)
            for name, value in zip(LEGACY_MG_ASSET_NAMES, patch_assets))
    # Authoritative wall: the phase seconds overlap (gauge read under the
    # null build, Clover build under the lonv exchange), so their sum
    # overstates the cost.
    stats["total_seconds"] = time.perf_counter() - entry_stage
    # Match mpi/_common.load_coarse_assets(with_left=True): a flat 5-tuple
    # whose optional left null-vector slot is empty (the in-run builder does
    # not build the Petrov-Galerkin pair yet).
    return local_assets + (None,), stats


def _periodic_dataset_ranges(
    start: int,
    extent: int,
    global_extent: int,
    *,
    max_extent: int | None = None,
) -> list[tuple[slice, slice]]:
    """Split a cyclic dataset interval into bounded contiguous reads."""
    if extent <= 0 or extent > global_extent:
        raise ValueError(
            f"invalid periodic interval start={start} extent={extent} "
            f"global={global_extent}")
    source = int(start) % global_extent
    destination = 0
    remaining = int(extent)
    ranges: list[tuple[slice, slice]] = []
    while remaining:
        width = min(remaining, global_extent - source)
        if max_extent is not None:
            width = min(width, int(max_extent))
        ranges.append((
            slice(source, source + width),
            slice(destination, destination + width),
        ))
        source = (source + width) % global_extent
        destination += width
        remaining -= width
    return ranges


def _hdf5_asset_patch(
    path: Path,
    name: str,
    starts: tuple[int, int, int, int],
    extent: tuple[int, int, int, int],
    dtype: np.dtype,
    *,
    comm: Any | None = None,
    max_first_axis_extent: int | None = None,
) -> np.ndarray:
    """Read one cyclic blocked-asset patch without a global root gather."""
    import h5py

    open_kwargs = (
        {"driver": "mpio", "comm": comm} if comm is not None else {})
    with h5py.File(path, "r", **open_kwargs) as handle:
        dataset = handle[name]
        if dataset.ndim != 10:
            raise ValueError(
                f"unsupported {name} HDF5 rank {dataset.ndim}: {dataset.shape}")
        patch_shape = list(dataset.shape)
        axes = ASSET_LATTICE_AXES[name]
        for axis, storage_axis in enumerate(axes):
            patch_shape[storage_axis] = int(extent[axis])
        patch = np.empty(tuple(patch_shape), dtype=dtype)
        ranges = [
            _periodic_dataset_ranges(
                starts[axis], extent[axis], int(dataset.shape[storage_axis]),
                max_extent=(
                    max_first_axis_extent if axis == 0 else None))
            for axis, storage_axis in enumerate(axes)
        ]
        for selected_ranges in product(*ranges):
            source = [slice(None)] * dataset.ndim
            destination = [slice(None)] * dataset.ndim
            for axis, (source_range, destination_range) in enumerate(
                    selected_ranges):
                source[axes[axis]] = source_range
                destination[axes[axis]] = destination_range
            patch[tuple(destination)] = dataset[tuple(source)]
    return np.ascontiguousarray(patch, dtype=dtype)


def _load_local_gauge(
    args: argparse.Namespace,
    comm: Any,
    lattice: tuple[int, int, int, int],
    local: tuple[int, int, int, int],
    starts: tuple[int, int, int, int],
    dtype: np.dtype,
) -> tuple[np.ndarray, dict[str, Any], str]:
    path = resolve_path(args.gauge, Path(args.gauge).expanduser())
    rank = int(comm.Get_rank())
    if is_lime_file(path):
        payload: tuple[dict[str, Any], str, Exception | None] | None = None
        local_slabs: list[np.ndarray] | None = None
        if rank == 0:
            try:
                full, metadata, input_format = read_gauge(
                    path, lattice, dtype)
                local_slabs = []
                grid = tuple(args.grid)
                for source_rank in range(int(comm.Get_size())):
                    source_local, source_starts, _ = local_geometry(
                        lattice, grid, source_rank)
                    selection = [slice(None)] * (full.ndim - 4)
                    selection.extend(
                        slice(source_starts[axis],
                              source_starts[axis] + source_local[axis])
                        for axis in range(4)
                    )
                    local_slabs.append(np.ascontiguousarray(
                        full[tuple(selection)]))
                payload = (metadata, input_format, None)
            except Exception as exc:  # propagated symmetrically below
                payload = ({}, "LIME/SciDAC", exc)
        metadata, input_format, error = comm.bcast(payload, root=0)
        if error is not None:
            raise RuntimeError(f"rank 0 failed to read {path}: {error}")
        gauge = comm.scatter(local_slabs, root=0)
        return np.ascontiguousarray(gauge, dtype=dtype), metadata, input_format

    metadata = read_h5_metadata(path) if rank == 0 else None
    metadata = comm.bcast(metadata, root=0)
    if path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(f"gauge input must be LIME or HDF5: {path}")
    gauge = _hdf5_gauge_slab(path, starts, local, dtype)
    return gauge, dict(metadata or {}), "HDF5"


def _resolve_boundary_phase(args: argparse.Namespace) -> tuple[int, int, int, int]:
    """Four-direction phase from the canonical or legacy CLI spelling."""
    from pyqcu import tools
    explicit = getattr(args, "boundary_phase", None)
    if explicit is not None:
        return tools.normalize_boundary_phase(explicit)
    t_boundary = getattr(args, "t_boundary", None)
    return tools.normalize_boundary_phase(
        None if t_boundary is None else (1, 1, 1, int(t_boundary)))


def _cuda_local_rank(comm: Any) -> int:
    from mpi4py import MPI

    shared = comm.Split_type(MPI.COMM_TYPE_SHARED, 0)
    try:
        return int(shared.Get_rank())
    finally:
        shared.Free()


def _smear_local_gauge(
    gauge: np.ndarray,
    args: argparse.Namespace,
    grid: tuple[int, int, int, int],
    comm: Any,
    dtype: np.dtype,
) -> np.ndarray:
    """Stout-smear the rank-local QCU gauge with the same recipe as the solver.

    The cache's null vectors and its stencil assets must be built from the
    *same* operator.  The stencil path smears each periodic patch serially;
    this distributed path is bit-identical to it (verified rank by rank), so
    both stages see one smeared field instead of one smeared and one bare.
    """
    if int(getattr(args, "stout_nstep", 0)) <= 0:
        return gauge
    import torch

    from pyqcu.torch.smear import stout_smear

    if int(comm.Get_size()) > 1:
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(
            str(int(value)) for value in grid)
    torch_dtype = (torch.complex64 if dtype == np.dtype(np.complex64)
                   else torch.complex128)
    tensor = torch.from_numpy(np.ascontiguousarray(gauge)).to(torch_dtype)
    tensor = stout_smear(
        tensor, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
        support_parallel=(int(comm.Get_size()) > 1),
        dir_ignore=int(args.stout_dir_ignore))
    result = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=dtype)
    del tensor
    return result


def _build_cuda_null_vectors(
    gauge: np.ndarray,
    local_lattice: tuple[int, int, int, int],
    grid: tuple[int, int, int, int],
    comm: Any,
    args: argparse.Namespace,
    dtype: np.dtype,
) -> tuple[np.ndarray, dict[str, float]]:
    local_rank = _cuda_local_rank(comm)
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
    import torch
    from pyqcu import tools as _tools
    from pyqcu.cuda import define, qcu

    os.environ["PYQCU_MG_NV_SINGULAR"] = "1" if args.nv_singular else "0"
    device = torch.device(f"cuda:{local_rank}")
    torch_dtype = (
        torch.complex64 if dtype == np.dtype(np.complex64)
        else torch.complex128)
    fine_odd = (*local_lattice[:3], local_lattice[3] // 2)
    if local_lattice[3] % 2 or any(
            fine_odd[axis] % args.mg_grid[axis] for axis in range(4)):
        raise ValueError(
            "CUDA in-run MG requires fine_odd lattice "
            f"{fine_odd} divisible by mg-grid {args.mg_grid} "
            f"(local lattice {local_lattice}, grid {grid})")
    coarse = tuple(fine_odd[axis] // args.mg_grid[axis]
                   for axis in range(4))
    block = tuple(args.mg_grid)
    null_shape = (
        int(args.dof[1]), 12, coarse[0], block[0], coarse[1], block[1],
        coarse[2], block[2], coarse[3], block[3])
    onsite_shape = (4, 3, 4, 3, *fine_odd)

    if (gauge.ndim == 7
            and tuple(gauge.shape[:3]) == (3, 3, 4)
            and gauge.shape[-1] % 2 == 0
            and gauge.flags.c_contiguous):
        # Upload the full local gauge once and build the parity-compressed
        # tensor on the device; this removes the CPU parity conversion from
        # the null-setup critical path (values identical to qcu_gauge_to_kupl).
        full_gauge = torch.from_numpy(gauge).to(
            device=device, dtype=torch_dtype, non_blocking=False)
        gx, gy, gz, gt = gauge.shape[-4:]
        gt2 = gt // 2
        paired = full_gauge.reshape(3, 3, 4, gx, gy, gz, gt2, 2)
        gauge_device = torch.empty(
            (2, 3, 3, 4, gx, gy, gz, gt2), device=device,
            dtype=torch_dtype)
        for xp in (0, 1):
            for yp in (0, 1):
                for zp in (0, 1):
                    parity = (xp + yp + zp) & 1
                    spatial = (
                        slice(None), slice(None), slice(None),
                        slice(xp, None, 2), slice(yp, None, 2),
                        slice(zp, None, 2), slice(None))
                    if parity == 0:
                        gauge_device[0][spatial].copy_(paired[spatial + (0,)])
                        gauge_device[1][spatial].copy_(paired[spatial + (1,)])
                    else:
                        gauge_device[0][spatial].copy_(paired[spatial + (1,)])
                        gauge_device[1][spatial].copy_(paired[spatial + (0,)])
        del full_gauge, paired
    else:
        gauge_device = torch.from_numpy(
            canonical_gauge(gauge)).to(
                device=device, dtype=torch_dtype).contiguous()
    # The QCU Clover kernels run on the set's non-blocking stream while the
    # gauge H2D copy is on torch's default stream.  Order them explicitly:
    # at L48 the local gauge copy is ~382 MB and an unsynchronized launch
    # raced the transfer (make_clover_all HSA illegal-instruction fault,
    # job 131337356).  Same fix already exists in _build_patch_clovers.
    torch.cuda.synchronize(device)
    clover_even_inv = torch.empty(
        onsite_shape, device=device, dtype=torch_dtype)
    clover_odd = torch.empty_like(clover_even_inv)
    # WARNING (2026-12-17 severe measurement error): the null-builder inner
    # solver used to run with the QUDA-aligned symmetric preconditioner
    # (default since 92b889cb) while clover_odd_inv here is only an alias of
    # clover_even_inv (the true A_oo^{-1} is intentionally not built to save a
    # full-size device tensor).  The symmetric solver consumed A_ee^{-1} as
    # A_oo^{-1}, silently producing a garbage null basis: in-run MG degraded
    # to a smoothing-only preconditioner, FGMRES-GATE disabled it at window
    # factor ~0.90 and required ~1900 it / 9.3 s instead of ~50 it / 1.9 s
    # (explicit historical cache was unaffected).  The C++ null builder now
    # forces PYQCU_CLOVER_BISTABCG_SYMMETRIC=0/EVEN=0 for these inner solves
    # (the unconditional odd-Schur operator only needs A_ee^{-1} and A_oo);
    # lattice_clover_bistabcg.h also fails closed if the odd inverse aliases
    # the even inverse.  Do NOT enable the symmetric path here without
    # allocating/build the real A_oo^{-1} (applyCloversQcu(clover_odd,
    # clover_odd_inv) without PYQCU_CLOVER_MAKE_ONLY).
    clover_even = clover_odd
    clover_odd_inv = clover_even_inv
    null_vectors = torch.empty(
        null_shape, device=device, dtype=torch_dtype)
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_], params[define._LAT_Y_] = local_lattice[:2]
    params[define._LAT_Z_], params[define._LAT_T_] = local_lattice[2:]
    params[define._LAT_XYZT_] = int(np.prod(local_lattice))
    params[define._GRID_X_], params[define._GRID_Y_] = grid[:2]
    params[define._GRID_Z_], params[define._GRID_T_] = grid[2:]
    params[define._NODE_RANK_] = int(comm.Get_rank())
    params[define._NODE_SIZE_] = int(comm.Get_size())
    smooth_steps = int(getattr(args, "nv_smooth_steps", 0) or 0)
    params[define._MAX_ITER_] = (smooth_steps if smooth_steps > 0 else 1000)
    params[define._DATA_TYPE_] = int(define.epytd(torch_dtype).item())
    params[define._SET_INDEX_] = 0
    params[define._SET_PLAN_] = define._SET_PLAN2_
    params[define._SEED_] = int(args.seed)
    if getattr(args, "nv_solve_atol", None) is not None:
        # Separate the inner S^-1 tolerance from the outer gate; unset keeps
        # the historical C++ coupling (inner atol = nv_tol).
        os.environ["PYQCU_MG_NV_INNER_ATOL"] = repr(
            float(args.nv_solve_atol))
    argv = define.make_argv(
        float(args.mass), csw=float(args.csw),
        atol=float(getattr(args, "nv_solve_atol", None) or 1.0e-7),
        data_type=int(params[define._DATA_TYPE_]))
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
        _tools.encode_boundary_phase(_resolve_boundary_phase(args)))
    timings = {"clover_seconds": 0.0, "null_vector_seconds": 0.0,
               "host_transfer_seconds": 0.0}
    qcu.applyInitQcu(set_ptrs, params, argv)
    try:
        stage = time.perf_counter()
        params[define._PARITY_] = 0
        qcu.applyCloversQcu(
            clover_even_inv, clover_even_inv, gauge_device, set_ptrs, params)
        params[define._PARITY_] = 1
        # Only A_oo (raw) is needed: the null builder forces the unconditional
        # odd-Schur inner solver (no A_oo^{-1}); MAKE_ONLY skips the unused
        # inverse and preserves the 2-tensor memory budget (L48 is tight).
        # 2026-12-17 severe error — see the allocation comment above.
        previous_make_only = os.environ.get("PYQCU_CLOVER_MAKE_ONLY")
        os.environ["PYQCU_CLOVER_MAKE_ONLY"] = "1"
        try:
            qcu.applyCloversQcu(
                clover_odd, clover_odd, gauge_device, set_ptrs, params)
        finally:
            if previous_make_only is None:
                os.environ.pop("PYQCU_CLOVER_MAKE_ONLY", None)
            else:
                os.environ["PYQCU_CLOVER_MAKE_ONLY"] = previous_make_only
        timings["clover_seconds"] = time.perf_counter() - stage
        params[define._SET_PLAN_] = define._SET_PLAN1_
        stage = time.perf_counter()
        status = qcu.applyMultigridBuildNullVectorsQcu(
            null_vectors, gauge_device, clover_even, clover_odd,
            clover_even_inv, clover_odd_inv, set_ptrs, params,
            int(args.dof[1]), 12, *fine_odd, *coarse, int(args.nv_iters),
            int(args.seed),
            (1.0e-30 if smooth_steps > 0 else float(args.nv_tol)))
        if int(status) != 0:
            raise RuntimeError(f"CUDA distributed null-vector setup failed: {status}")
        torch.cuda.synchronize(device)
        timings["null_vector_seconds"] = time.perf_counter() - stage
    finally:
        qcu.applyEndQcu(set_ptrs, params)
    stage = time.perf_counter()
    host = null_vectors.detach().cpu().contiguous().numpy()
    timings["host_transfer_seconds"] = time.perf_counter() - stage
    return np.ascontiguousarray(host, dtype=dtype), timings


def _build_kupl_null_vectors(
    gauge: np.ndarray,
    local_lattice: tuple[int, int, int, int],
    grid: tuple[int, int, int, int],
    comm: Any,
    args: argparse.Namespace,
    dtype: np.dtype,
) -> tuple[np.ndarray, dict[str, float]]:
    # KUPL reads the global boundary phase from the environment when it builds
    # its geometry; set it before the first applyInitQcu of this process.
    os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
        str(int(value)) for value in _resolve_boundary_phase(args))
    from pyqcu.kupl import define, qcu

    fine_odd = (*local_lattice[:3], local_lattice[3] // 2)
    if local_lattice[3] % 2 or any(
            fine_odd[axis] % args.mg_grid[axis] for axis in range(4)):
        raise ValueError(
            "KUPL in-run MG requires fine_odd lattice "
            f"{fine_odd} divisible by mg-grid {args.mg_grid} "
            f"(local lattice {local_lattice}, grid {grid})")
    coarse = tuple(fine_odd[axis] // args.mg_grid[axis]
                   for axis in range(4))
    block = tuple(args.mg_grid)
    null_shape = (
        int(args.dof[1]), 12, coarse[0], block[0], coarse[1], block[1],
        coarse[2], block[2], coarse[3], block[3])
    onsite_shape = (4, 3, 4, 3, *fine_odd)
    gauge_parity = canonical_gauge(gauge)
    clover_even = np.empty(onsite_shape, dtype=dtype)
    clover_odd = np.empty(onsite_shape, dtype=dtype)
    clover_even_inv = np.empty(onsite_shape, dtype=dtype)
    clover_odd_inv = np.empty(onsite_shape, dtype=dtype)
    null_vectors = np.empty(null_shape, dtype=dtype)
    params = np.zeros(58, dtype=np.int32)
    params[0:4] = local_lattice
    params[4] = int(np.prod(local_lattice))
    params[5:9] = grid
    params[10] = int(comm.Get_rank())
    params[11] = int(comm.Get_size())
    params[13] = 1000
    params[14] = (
        define.LAT_C64 if dtype == np.dtype(np.complex64)
        else define.LAT_C128)
    params[15] = 0
    params[16] = 2
    params[52] = int(args.seed)
    argv = np.zeros(
        8, dtype=np.float32 if dtype == np.dtype(np.complex64)
        else np.float64)
    if getattr(args, "nv_solve_atol", None) is not None:
        os.environ["PYQCU_MG_NV_INNER_ATOL"] = repr(
            float(args.nv_solve_atol))
    argv[0], argv[1], argv[2], argv[7] = (
        args.mass, float(getattr(args, "nv_solve_atol", None) or 1.0e-7),
        0.1, args.csw)
    # 101 slots: slot 100 is the shared boundary-phase word read by
    # make_geometry(); a short array turns it into an out-of-bounds read.
    set_ptrs = np.zeros(define._SET_PTRS_SIZE_, dtype=np.int64)
    args_gauge = NumpyTensor(gauge_parity)
    args_even = NumpyTensor(clover_even)
    args_odd = NumpyTensor(clover_odd)
    args_even_inv = NumpyTensor(clover_even_inv)
    args_odd_inv = NumpyTensor(clover_odd_inv)
    args_null = NumpyTensor(null_vectors)
    args_params = NumpyTensor(params)
    args_argv = NumpyTensor(argv)
    args_set_ptrs = NumpyTensor(set_ptrs)
    timings = {"clover_seconds": 0.0, "null_vector_seconds": 0.0,
               "host_transfer_seconds": 0.0}
    qcu.applyInitQcu(args_set_ptrs, args_params, args_argv)
    try:
        stage = time.perf_counter()
        params[9] = 0
        qcu.applyCloversQcu(
            args_even, args_even_inv, args_gauge, args_set_ptrs, args_params)
        params[9] = 1
        qcu.applyCloversQcu(
            args_odd, args_odd_inv, args_gauge, args_set_ptrs, args_params)
        timings["clover_seconds"] = time.perf_counter() - stage
        params[16] = 1
        stage = time.perf_counter()
        status = qcu.applyMultigridBuildNullVectorsQcu(
            args_null, args_gauge, args_even, args_odd, args_even_inv,
            args_odd_inv, args_set_ptrs, args_params, int(args.dof[1]), 12,
            *fine_odd, *coarse, int(args.nv_iters), int(args.seed), 1.0e-2)
        if int(status) != 0:
            raise RuntimeError(f"KUPL distributed null-vector setup failed: {status}")
        timings["null_vector_seconds"] = time.perf_counter() - stage
    finally:
        qcu.applyEndQcu(args_set_ptrs, args_params)
    if args.verbose and int(comm.Get_rank()) == 0:
        print(
            f"PYQCU::MPI::MG_CACHE:\n local={local_lattice} "
            f"fine_odd={fine_odd} coarse={coarse} block={block} "
            f"null_shape={null_vectors.shape}",
            flush=True)
    return null_vectors, timings


def _fill_last4(
    destination: np.ndarray,
    source: np.ndarray,
    starts: Sequence[int],
) -> None:
    selection = [slice(None)] * (destination.ndim - 4)
    selection.extend(
        slice(int(starts[axis]), int(starts[axis] + source.shape[-4 + axis]))
        for axis in range(4)
    )
    destination[tuple(selection)] = source


def _asset_patch(
    source: np.ndarray,
    name: str,
    starts: Sequence[int],
    local: Sequence[int],
) -> np.ndarray:
    selection = [slice(None)] * source.ndim
    for axis, storage_axis in enumerate(ASSET_LATTICE_AXES[name]):
        selection[storage_axis] = slice(
            int(starts[axis]), int(starts[axis] + local[axis]))
    return np.ascontiguousarray(source[tuple(selection)])


def _asset_patch_view(
    source: np.ndarray,
    name: str,
    starts: Sequence[int],
    local: Sequence[int],
) -> np.ndarray:
    selection = [slice(None)] * source.ndim
    for axis, storage_axis in enumerate(ASSET_LATTICE_AXES[name]):
        selection[storage_axis] = slice(
            int(starts[axis]), int(starts[axis] + local[axis]))
    return source[tuple(selection)]


def _drop_file_cache(path: Path) -> None:
    """Ask the kernel to evict completed HDF5 writes from this cgroup."""
    # The eviction is a page-cache hint, not a correctness step.  On the
    # AC9R Parastor client an os.open(O_RDONLY) of a freshly written multi-GB
    # cache file stalls in the DLM (measured: both ranks froze in
    # dlm_wait_schedule right after the 4.03 GB lonv write, jobs 75609728 and
    # 75612197), so allow the build to skip it.
    if os.environ.get("PYQCU_MG_SKIP_FILE_CACHE_DROP") is not None:
        return
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _boundary_sign_positions(
    patch_starts: Sequence[int],
    patch_extent: Sequence[int],
    lattice: Sequence[int],
    phase: Sequence[int],
) -> tuple[int, ...]:
    """Patch-local hop-sign positions for the tagged stencil build.

    For each direction: ``(back, forward)`` site coordinates at which the hop
    sign applies, or ``(-1, -1)`` when the direction is untwisted or the
    patch does not contain the global boundary link.  With the historical
    patch-edge window this reduces to ``(0, extent - 1)`` — the kernel
    default — so the solver path is unaffected.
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


def _phase_safe_patch_axis(
    global_extent: int,
    local_extent: int,
    coordinate: int,
    block: int,
    phase: int,
) -> tuple[int, int, int]:
    """Single patch-geometry entry point for the tagged stencil build.

    The historical cyclic window is used for every rank.  The tagged setup
    applies the hop signs at the site positions passed via
    ``PYQCU_MG_BOUNDARY_POS`` (see ``_boundary_sign_positions``), so a window
    that contains the twisted global boundary in its interior is exact and no
    full-axis fallback is needed.  The helper is kept as the one place that
    computes the patch window so the exchange, the gauge read, the sign
    positions and the asset extraction can never drift apart.
    """
    return _patch_axis(global_extent, local_extent, coordinate, block)


def _patch_axis(
    global_extent: int,
    local_extent: int,
    coordinate: int,
    block: int,
) -> tuple[int, int, int]:
    halo = 2 * block
    desired = local_extent + 2 * halo
    if desired <= global_extent:
        start = (coordinate * local_extent - halo) % global_extent
        center = halo
        return start, desired, center
    if global_extent % block == 0:
        center = coordinate * local_extent
        return 0, global_extent, center
    raise ValueError(
        f"cannot build aligned overlap patch for global={global_extent} "
        f"local={local_extent} block={block}")


def _periodic_patch(
    source: np.ndarray,
    start: Sequence[int],
    extent: Sequence[int],
) -> np.ndarray:
    value = source
    last4 = value.ndim - 4
    for axis in range(4):
        size = int(value.shape[last4 + axis])
        indices = (int(start[axis]) + np.arange(int(extent[axis]))) % size
        value = np.take(value, indices, axis=last4 + axis)
    return np.ascontiguousarray(value)


def _periodic_asset_patch(
    source: np.ndarray,
    name: str,
    start: Sequence[int],
    extent: Sequence[int],
) -> np.ndarray:
    value = source
    for axis, storage_axis in enumerate(ASSET_LATTICE_AXES[name]):
        size = int(value.shape[storage_axis])
        indices = (int(start[axis]) + np.arange(int(extent[axis]))) % size
        value = np.take(value, indices, axis=storage_axis)
    return np.ascontiguousarray(value)


def _global_gauge(
    local_gauge: np.ndarray,
    lattice: tuple[int, int, int, int],
    grid: tuple[int, int, int, int],
    comm: Any,
) -> np.ndarray | None:
    gathered = comm.gather(local_gauge, root=0)
    if int(comm.Get_rank()) != 0:
        return None
    global_gauge = np.empty((3, 3, 4, *lattice), dtype=local_gauge.dtype)
    for source_rank, value in enumerate(gathered or []):
        local, starts, _ = local_geometry(lattice, grid, source_rank)
        _fill_last4(global_gauge, value, starts)
    return global_gauge


def _main_native(argv: Sequence[str] | None = None) -> int:
    from mpi4py import MPI

    args = _parse_args(argv)
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    try:
        size = validate_rank_count(int(comm.Get_size()))
        if args.ranks is not None and int(args.ranks) != size:
            raise ValueError(
                f"--ranks={args.ranks} does not match MPI_COMM_WORLD size {size}")
        lattice = validate_lattice(args.lat)
        grid = resolve_grid(lattice, size, args.grid)
        local, starts, coordinate = local_geometry(lattice, grid, rank)
        args.grid = grid
        if len(args.dof) < 2 or int(args.dof[0]) != 12:
            raise ValueError("Legacy MG cache requires --dof 12 E [E ...]")
        if int(args.dof[1]) <= 0 or args.nv_iters <= 0 or args.batch_size <= 0:
            raise ValueError("dof[1], nv-iters and batch-size must be positive")
        fine_odd = (*local[:3], local[3] // 2)
        if any(fine_odd[axis] % args.mg_grid[axis] for axis in range(4)):
            raise ValueError(
                f"local odd lattice {fine_odd} is not divisible by "
                f"mg-grid {args.mg_grid}")
    except ValueError as exc:
        if rank == 0:
            print(f"error: {exc}", file=os.sys.stderr)
        return 2

    dtype = np.dtype(
        np.complex64 if args.dtype == "c64" else np.complex128)
    stage = time.perf_counter()
    try:
        local_gauge, metadata, input_format = _load_local_gauge(
            args, comm, lattice, local, starts, dtype)
        loading_seconds = time.perf_counter() - stage
        stage = time.perf_counter()
        local_lonv: np.ndarray | None
        if args.reuse_lonv is not None:
            local_lonv = None
            null_timings = {
                "clover_seconds": 0.0,
                "null_vector_seconds": 0.0,
                "host_transfer_seconds": 0.0,
            }
        elif args.build_device == "cuda":
            local_lonv, null_timings = _build_cuda_null_vectors(
                _smear_local_gauge(local_gauge, args, grid, comm, dtype),
                local, grid, comm, args, dtype)
        else:
            local_lonv, null_timings = _build_kupl_null_vectors(
                _smear_local_gauge(local_gauge, args, grid, comm, dtype),
                local, grid, comm, args, dtype)
        setup_seconds = time.perf_counter() - stage

        shapes = legacy_mg_cache_shapes(lattice, args.mg_grid, args.dof[:2])
        phase = _resolve_boundary_phase(args)
        patch_spec = tuple(
            _phase_safe_patch_axis(
                lattice[axis], local[axis], coordinate[axis],
                int(args.mg_grid[axis]), phase[axis])
            for axis in range(4))
        patch_starts = tuple(item[0] for item in patch_spec)
        patch_extent = tuple(item[1] for item in patch_spec)
        patch_centers = tuple(item[2] for item in patch_spec)
        coarse_centers = tuple(
            patch_centers[axis] // _asset_coarse_step(args.mg_grid, axis)
            for axis in range(4))
        local_coarse = tuple(
            fine_odd[axis] // int(args.mg_grid[axis])
            for axis in range(4))
        output = Path(comm.bcast(
            str(resolve_path(args.output, args.output.expanduser()))
            if rank == 0 else None, root=0))
        report_path = Path(comm.bcast(
            str(
                resolve_path(args.report, args.report.expanduser())
                if args.report is not None
                else output.with_suffix(".json"))
            if rank == 0 else None, root=0))

        gauge_path = resolve_path(args.gauge, Path(args.gauge).expanduser())
        hdf5_gauge = gauge_path.suffix.lower() in (".h5", ".hdf5")
        gauge_canonical_sha: str | None = None
        global_gauge: np.ndarray | None = None
        if hdf5_gauge:
            if rank == 0:
                gauge_canonical_sha = _hdf5_gauge_canonical_sha256(gauge_path)
            gauge_canonical_sha = str(comm.bcast(gauge_canonical_sha, root=0))
        else:
            global_gauge = _global_gauge(local_gauge, lattice, grid, comm)
            # LIME input has no HDF5 dataset to hash: rank 0 already holds the
            # gathered canonical QCU field, so derive the same logical digest
            # from it (the HDF5 path converts QDP->QCU before hashing).
            if rank == 0:
                assert global_gauge is not None
                gauge_canonical_sha = logical_array_sha256(global_gauge)
            gauge_canonical_sha = str(comm.bcast(gauge_canonical_sha, root=0))

        lonv_patch_starts = tuple(
            patch_starts[axis] // _asset_coarse_step(args.mg_grid, axis)
            for axis in range(4))
        lonv_patch_extent = tuple(
            patch_extent[axis] // _asset_coarse_step(args.mg_grid, axis)
            for axis in range(4))
        coarse_starts = tuple(
            coordinate[axis] * local_coarse[axis] for axis in range(4))
        stage = time.perf_counter()
        if args.reuse_lonv is None:
            assert local_lonv is not None
            published_lonv_sha256 = logical_array_sha256_chunked(local_lonv)
            _create_distributed_lonv(
                output, local_lonv, shapes["lonv"], coarse_starts, comm)
            del local_lonv
        else:
            published_lonv_sha256 = None
            reused_source = Path(comm.bcast(
                str(resolve_path(
                    args.reuse_lonv, args.reuse_lonv.expanduser()))
                if rank == 0 else None, root=0))
            _validate_lonv_source(reused_source, shapes["lonv"], dtype)
            _stage_reused_lonv(output, reused_source, comm)
        lonv_patch = _hdf5_asset_patch(
            output, "lonv", lonv_patch_starts, lonv_patch_extent, dtype,
            comm=comm, max_first_axis_extent=4)
        lonv_exchange_seconds = time.perf_counter() - stage

        gauge_patches = None
        if rank == 0 and not hdf5_gauge:
            assert global_gauge is not None
            gauge_patches = []
            for source_rank in range(size):
                source_local, _, source_coordinate = local_geometry(
                    lattice, grid, source_rank)
                source_spec = tuple(
                    _phase_safe_patch_axis(
                        lattice[axis], source_local[axis],
                        source_coordinate[axis], int(args.mg_grid[axis]),
                        phase[axis])
                    for axis in range(4))
                gauge_patches.append(_periodic_patch(
                    global_gauge,
                    tuple(item[0] for item in source_spec),
                    tuple(item[1] for item in source_spec)))
        gauge_patch = (
            _hdf5_gauge_patch(gauge_path, patch_starts, patch_extent, dtype)
            if hdf5_gauge else comm.scatter(gauge_patches, root=0))
        patch_lattice = tuple(int(value) for value in patch_extent)
        if int(args.stout_nstep) > 0:
            # The overlap patch wraps periodically and carries a 2-block halo,
            # so a self-contained (non-MPI) stout on the patch is exact for the
            # rank's own slab: the interior never sees the patch boundary.
            import torch as _torch
            from pyqcu.torch.smear import stout_smear as _stout_smear
            _dtype = _torch.complex64 if dtype == np.dtype(np.complex64) \
                else _torch.complex128
            _patch = _torch.from_numpy(
                np.ascontiguousarray(gauge_patch)).to(_dtype)
            _patch = _stout_smear(
                _patch, nstep=int(args.stout_nstep),
                rho=float(args.stout_rho), support_parallel=False,
                dir_ignore=int(args.stout_dir_ignore))
            gauge_patch = _patch.detach().cpu().numpy()
            del _patch
        # The phase-safe patch spec above expands any window that would
        # contain the twisted global boundary to the full axis, so the
        # validated hop-sign path applies the phase at the right link.  The
        # Clover stays periodic (the phase is a hopping twist, not a change
        # of the Clover field).
        if args.build_device == "cuda":
            cuda_local_rank = _cuda_local_rank(comm)
            os.environ["PYQCU_MPI_DEVICE_ID"] = str(cuda_local_rank)
            stencil_device = f"cuda:{cuda_local_rank}"
        else:
            stencil_device = "cpu"
        gauge_parity = canonical_gauge(gauge_patch)
        patch_clovers = _build_patch_clovers(
            gauge_patch, patch_lattice, args.mass, args.csw, dtype,
            stencil_device, gauge_parity=gauge_parity)
        stencil_stats: dict[str, Any] = {}
        stage = time.perf_counter()
        # The overlap patch is an independent serial geometry: grid=1x1x1x1
        # and no halo path. The CUDA local-stencil entry checks that geometry
        # rather than MPI_COMM_WORLD size, so every rank can build its patch on
        # its own GPU without entering CUDA halo collectives.
        # Optional Petrov-Galerkin pair (--petrov): the LEFT null vectors are
        # derived from the supplied RIGHT ones as U_i = S v_i / |S v_i|, which
        # makes A_c = U^dag S V Hermitian positive semi-definite at the uniform
        # mode (measured eigenvalues 15.4..21.6) instead of the indefinite
        # V^dag S V.  Off by default: with the current null-space quality it
        # does not improve the V-cycle contraction (measured on 8^3: 2-4% per
        # cycle against a random-subspace baseline of 6.25%), so the historical
        # Galerkin pair stays the production default.
        patch_assets = build_coarse_assets(
            gauge_patch, patch_lattice, args.mass,
            1.0 / (2.0 * args.mass + 8.0), args.csw, dtype, 2,
            args.dof[:2], list(args.mg_grid), args.nv_iters, args.seed,
            verbose=bool(args.verbose), local_stencil=True,
            local_stencil_batch_size=args.batch_size,
            # The phase word stays on; the positions tell the kernel where
            # the global boundary link actually sits inside the patch.
            boundary_phase=phase,
            boundary_positions=_boundary_sign_positions(
                patch_starts, patch_extent, lattice, phase),
            device_name=stencil_device, gauge_parity=gauge_parity,
            setup_stats=stencil_stats, supplied_null_vectors=lonv_patch,
            clover_assets=patch_clovers,
            build_left=bool(args.petrov), return_left=bool(args.petrov),
            validate_galerkin=_patch_galerkin_enabled())
        if os.environ.get("PYQCU_MG_PATCH_NORMS") == "1":
            import numpy as _np
            _names = ("lonv", "hnn", "hdg", "sit")
            _norms = " ".join(
                f"{name}={float(_np.abs(_np.asarray(value[0])).max()):.3e}"
                for name, value in zip(_names, patch_assets))
            print(f"PYQCU::CXX::MG_CACHE:\n rank {rank} patch asset "
                  f"maxabs {_norms} starts={patch_starts}", flush=True)
        stencil_seconds = time.perf_counter() - stage
        patch_coarse = tuple(
            patch_extent[axis] // _asset_coarse_step(args.mg_grid, axis)
            for axis in range(4))
        # build_coarse_assets has copied the supplied vectors; release the large
        # fine-gauge and lonv staging patches before extracting rank-local slabs.
        del lonv_patch, gauge_patch
        stage = time.perf_counter()
        local_asset_sha256: dict[str, str] = {}
        patch_values = list(patch_assets)
        _drop_file_cache(output)
        asset_names = (
            LEGACY_MG_ASSET_NAMES_WITH_LEFT if len(patch_assets) == 5
            else LEGACY_MG_ASSET_NAMES)
        asset_entries: list[tuple[str, np.ndarray, tuple[int, ...], Any]] = []
        for index, name in enumerate(asset_names):
            local_value = _asset_patch_view(
                patch_values[index][0], name, coarse_centers, local_coarse)
            local_asset_sha256[name] = logical_array_sha256_chunked(local_value)
            if name == "sit":
                gate_sit_condition(local_value, rank)
            if name in NON_LONV_ASSETS:
                trusted = name in args.trust_existing_asset
                reuse = trusted or (
                    args.reuse_existing_assets and
                    _existing_asset_slab_matches(
                        output, name, coarse_starts, local_value,
                        local_asset_sha256[name], comm))
                if not reuse:
                    asset_entries.append(
                        (name, local_value, shapes[name],
                         _asset_slab_storage_selection(name)))
            elif name == "lonv_l":
                # Blocked [E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt] like lonv, so it needs
                # the blocked slab writer rather than the last-four-axes one.
                asset_entries.append(
                    (name, local_value, shapes[name],
                     _blocked_slab_selection(name)))
            patch_values[index] = None
        # One handle for every dataset: a per-asset reopen of a multi-GB
        # cache stalls the Parastor DLM (see _write_rank_slabs_serial_batch).
        _write_rank_slabs_serial_batch(
            output, asset_entries, coarse_starts, comm)
        _drop_file_cache(output)
        del asset_entries
        asset_write_seconds = time.perf_counter() - stage
        del patch_assets, patch_values
        rank_records = comm.gather({
            "rank": rank,
            "coordinate": list(coordinate),
            "local": list(local),
            "local_coarse": list(local_coarse),
            "patch_start": list(patch_starts),
            "patch_extent": list(patch_extent),
            "patch_coarse": list(patch_coarse),
            "null_timings": null_timings,
            "stencil_seconds": stencil_seconds,
            "lonv_exchange_seconds": lonv_exchange_seconds,
            "asset_write_seconds": asset_write_seconds,
        }, root=0)
        status = 0
        if rank == 0:
            try:
                assert gauge_canonical_sha is not None
                identity = legacy_mg_cache_identity(
                    gauge_canonical_sha256=gauge_canonical_sha,
                    gauge_file_sha256=file_sha256(gauge_path),
                    lattice=lattice, dtype=dtype, mass=args.mass, csw=args.csw,
                    dof=args.dof[:2], mg_grid=args.mg_grid,
                    stout={
                        "nstep": int(args.stout_nstep),
                        "rho": float(args.stout_rho),
                        "dir_ignore": int(args.stout_dir_ignore),
                        "convention": "quda",
                    },
                    nv_iters=args.nv_iters, seed=args.seed,
                    # Transition-1 stencil caches keep the null-vector
                    # builder revision unclaimed: the solve's transition-1
                    # identity is UNSPECIFIED (the historical caches match
                    # it), so a claimed revision here is refused as a
                    # mismatch (job 75631347: "nv_builder
                    # 'cuda-subspace-iteration/6-smooth0-tol0.0001' !=
                    # expected 'unspecified'").  Only the petrov left-basis
                    # variant claims its own revision.
                    nv_builder=(
                        "cuda-petrov-left/6-smooth%d-tol%g"
                        % (int(getattr(args, "nv_smooth_steps", 0) or 0),
                           args.nv_tol)
                        if args.petrov else None),
                    boundary_phase=list(_resolve_boundary_phase(args)),
                    t_boundary=int(_resolve_boundary_phase(args)[3]))
                write_legacy_mg_asset_subset(
                    output, {}, identity=identity)
                report = build_legacy_mg_cache_manifest(
                    output, identity, datasets=None,
                    setup_method=(
                        "mpi-distributed-null-vector+overlap-local-stencil"),
                    setup_backend=(
                        "cuda-qcu-mpi-cxx" if args.build_device == "cuda"
                        else "kupl-qcu-mpi-cxx"),
                    setup_validation={
                        "ranks": size,
                        "grid": list(grid),
                        "local": list(local),
                        "patch_extent": list(patch_extent),
                        "patch_coarse": list(patch_coarse),
                        "rank_records": rank_records or [],
                        "gauge_input_format": input_format,
                        "stencil_device": stencil_device,
                        "stencil": stencil_stats,
                        "loading_seconds": loading_seconds,
                        "distributed_null_vector_seconds": setup_seconds,
                        "lonv_hdf5_mpi_seconds": lonv_exchange_seconds,
                        "stencil_seconds": stencil_seconds,
                        "asset_hdf5_mpi_seconds": asset_write_seconds,
                    },
                    source_metadata=metadata,
                    setup_seconds=(
                        loading_seconds + setup_seconds +
                        lonv_exchange_seconds + stencil_seconds +
                        asset_write_seconds))
                write_legacy_mg_cache_manifest(output, report)
                validate_legacy_mg_cache(
                    output, identity, verify_file_sha256=False,
                    verify_dataset_sha256=False)
                report.update({
                    "gauge": str(gauge_path),
                    "build_device": args.build_device,
                    "output": str(output),
                    "distributed": True,
                    "global_asset_sha256": {
                        name: report["assets"][name]["sha256"]
                        for name in LEGACY_MG_ASSET_NAMES},
                })
            except BaseException:
                import traceback

                print(traceback.format_exc(), file=os.sys.stderr)
                status = 1
        status = int(comm.bcast(status, root=0))
        if status != 0:
            return status

        reconstructed = True
        try:
            for name in LEGACY_MG_ASSET_NAMES:
                cache_slab = load_legacy_mg_cache_slab(
                    output, dtype, starts=tuple(
                        coordinate[axis] * local_coarse[axis]
                        for axis in range(4)),
                    local_shape=local_coarse, names=(name,))[name]
                if logical_array_sha256(cache_slab) != local_asset_sha256[name]:
                    reconstructed = False
                    print(
                        f"PYQCU::CXX::MG_CACHE:\n rank {rank} slab {name} "
                        f"mismatch starts="
                        f"{tuple(coordinate[axis] * local_coarse[axis] for axis in range(4))} "
                        f"shape={cache_slab.shape} "
                        f"cache_sha={logical_array_sha256(cache_slab)[:16]} "
                        f"local_sha={local_asset_sha256[name][:16]} "
                        f"published_lonv_sha="
                        f"{str(published_lonv_sha256)[:16]}",
                        flush=True)
                    break
                del cache_slab
        except BaseException as exc:
            reconstructed = False
            if rank == 0:
                print(f"rank-0 cache slab validation failed: {exc}",
                      file=os.sys.stderr)
        reconstruction_checks = comm.allgather({
            "rank": rank,
            "pass": reconstructed,
        })
        if not all(item["pass"] for item in reconstruction_checks):
            if rank == 0:
                print("error: published cache does not match rank slabs",
                      file=os.sys.stderr)
            return 1
        if rank == 0:
            report["reconstruction_verified"] = True
            report["rank_slab_reconstruction"] = reconstruction_checks
            write_legacy_mg_cache_manifest(output, report)
            if report_path != output.with_suffix(".json"):
                write_json(report_path, report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        return status
    except BaseException:
        import traceback

        error = traceback.format_exc()
        errors = comm.allgather(error)
        if rank == 0:
            for source_rank, value in enumerate(errors):
                if value:
                    print(f"rank {source_rank} failed:\n{value}",
                          file=os.sys.stderr, end="")
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the native MPI builder on every rank."""
    return _main_native(argv)


__all__ = ["main"]
