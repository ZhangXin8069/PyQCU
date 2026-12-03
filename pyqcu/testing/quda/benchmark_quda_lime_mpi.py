#!/usr/bin/env python3
"""Benchmark QUDA Clover gauge setup and BiCGStab on one distributed LIME input.

The same global gauge configuration and deterministic global right-hand side
are read/split for 1, 2, or 4 MPI ranks.  During runs, ``pyquda.mpi.init`` is
intentionally called before any local gauge slab is read.  This script does
not create Slurm jobs and must only be launched on a CUDA compute node.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import struct
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import h5py
import numpy as np


SCHEMA_VERSION = "pyqcu.quda-lime-mpi.v1"
LIME_MAGIC = b"\x45\x67\x89\xab"
DEFAULT_LAT = (24, 24, 24, 64)
DEFAULT_GRID = (1, 1, 1, 1)
DEFAULT_TOL = 1.0e-6
DEFAULT_MAX_ITER = 1000
DEFAULT_WARMUPS = 1
DEFAULT_REPEATS = 5
DEFAULT_SEED = 42
RHS_MPI_TAG = 41021


class BenchmarkFailure(RuntimeError):
    """A fail-closed benchmark error with per-rank details."""

    def __init__(self, message: str, errors: Sequence[Mapping[str, Any]] = ()) -> None:
        super().__init__(message)
        self.errors = [dict(item) for item in errors]


@dataclass(frozen=True)
class LimeMetadata:
    path: Path
    lattice_xyzt: tuple[int, int, int, int]
    precision_bits: int
    binary_dtype: np.dtype
    binary_offset: int
    binary_length: int
    csw: float | None
    reference_mass: float | None
    checksum_present: bool


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("value must be finite")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = _finite_float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gauge", required=True, help="global LIME/QIO gauge file")
    parser.add_argument(
        "--lat", nargs=4, type=_positive_int, default=DEFAULT_LAT,
        metavar=("X", "Y", "Z", "T"), help="global lattice dimensions",
    )
    parser.add_argument(
        "--grid", nargs=4, type=_positive_int, default=DEFAULT_GRID,
        metavar=("GX", "GY", "GZ", "GT"),
        help="4D MPI process grid; product must equal MPI_COMM_WORLD size",
    )
    parser.add_argument(
        "--mass", type=_finite_float, default=None,
        help="QCU/KUPL bare mass; defaults to LIME record XML Mass",
    )
    parser.add_argument(
        "--csw", type=_nonnegative_float, default=None,
        help="Clover csw; defaults to LIME record XML clovCoeff",
    )
    parser.add_argument(
        "--dtype", choices=("c64", "c128"), default="c64",
        help="QUDA device precision; host QDP staging remains complex128",
    )
    parser.add_argument(
        "--solver", choices=("bicgstab", "mg"), default="bicgstab",
        help="plain BiCGStab reference or recursive multigrid",
    )
    parser.add_argument(
        "--levels", type=_positive_int, default=2,
        help="MG levels including the fine level",
    )
    parser.add_argument(
        "--nvec", type=_positive_int, default=6,
        help="MG near-null vectors; installed build supports 6,24,32",
    )
    parser.add_argument("--nu-pre", type=_nonnegative_int, default=None)
    parser.add_argument("--nu-post", type=_nonnegative_int, default=None)
    parser.add_argument(
        "--smoother", choices=("mr", "cg", "cagcr"), default=None)
    parser.add_argument(
        "--coarse-solver-maxiter", type=_positive_int, default=None)
    parser.add_argument(
        "--no-mma", action="store_true",
        help="disable QUDA multigrid setup/dslash/transfer MMA paths")
    parser.add_argument(
        "--mg-block", nargs=4, type=_positive_int, default=(2, 2, 2, 2),
        metavar=("BX", "BY", "BZ", "BT"), help="MG block size",
    )
    parser.add_argument("--tol", type=_positive_float, default=DEFAULT_TOL)
    parser.add_argument("--max-iter", type=_positive_int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--warmups", type=_nonnegative_int, default=DEFAULT_WARMUPS)
    parser.add_argument("--repeats", type=_positive_int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--source", default=None,
        help="optional global RHS (.npy/.npz/.h5) in [spin,color,x,y,z,t]",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="seed for the deterministic global RHS when --source is absent",
    )
    parser.add_argument(
        "--report", default="quda_lime_mpi_report.json",
        help="JSON report path written by rank 0; use '-' for stdout only",
    )
    parser.add_argument(
        "--solution-output", default=None,
        help="optional canonical HDF5 solution output gathered by rank 0",
    )
    parser.add_argument(
        "--allow-shared-device", action="store_true",
        help=(
            "permit more ranks per host than visible devices (e.g. one DCU "
            "under a --gres=dcu:1 QOS cap) by folding the rank->device map into "
            "range and sharing a single device; without it the benchmark still "
            "requires one visible device per rank"
        ),
    )
    # ---- stout smearing of the gauge field --------------------------------
    parser.add_argument(
        "--stout-steps", type=_nonnegative_int, default=0,
        help="stout smearing steps applied to the gauge before Clover setup "
             "(0 = unsmeared baseline)",
    )
    parser.add_argument(
        "--stout-rho", type=_finite_float, default=0.12,
        help="stout step size rho (QUDA divides nothing: Omega = rho*S*U^dag)",
    )
    parser.add_argument(
        "--stout-dir-ignore", type=int, default=4,
        help=(
            "0..3 = do not smear that direction (3 = spatial-only 3D stout), "
            "anything else = full 4D.  NOTE: PyQCU defaults to 4, the QUDA "
            "interface default for APE/STOUT is 3 (lib/interface_quda.cpp), so "
            "always pass this explicitly when comparing backends"
        ),
    )
    parser.add_argument(
        "--stout-already-applied", action="store_true",
        help=(
            "the input gauge file has already been stout-smeared by PyQCU "
            "(same-gauge protocol).  Records the nstep/rho/dir_ignore "
            "provenance but does NOT re-smear; requires --stout-steps > 0"
        ),
    )
    # ---- per-iteration residual trace -------------------------------------
    parser.add_argument(
        "--trace-residual", action="store_true",
        help=(
            "record every solver iteration's ||r||/||b|| into the JSON report. "
            "Implemented by raising QudaInvertParam.verbosity to QUDA_VERBOSE "
            "and parsing QUDA's per-iteration 'BiCGstab: k iterations, "
            "<r,r> = ..., |r|/|b| = ...' lines from stdout"
        ),
    )
    return parser


def _lime_records(path: Path) -> dict[str, tuple[int, int]]:
    records: dict[str, tuple[int, int]] = {}
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        while True:
            magic = handle.read(4)
            if not magic or magic.startswith((b"\n", b"\r\n")):
                break
            if magic.strip(b"\0 \t\r\n") == b"":
                break
            if magic != LIME_MAGIC:
                raise ValueError(f"not a LIME file at byte {handle.tell() - 4}: {path}")
            if len(handle.read(4)) != 4:
                raise ValueError("truncated LIME header")
            raw_length = handle.read(8)
            raw_name = handle.read(128)
            if len(raw_length) != 8 or len(raw_name) != 128:
                raise ValueError("truncated LIME record header")
            length = struct.unpack(">Q", raw_length)[0]
            name = raw_name.split(b"\0", 1)[0].decode("utf-8")
            offset = handle.tell()
            padded_length = ((length + 7) // 8) * 8
            if offset + padded_length > file_size:
                raise ValueError(f"LIME record {name!r} exceeds file size")
            records[name] = (offset, length)
            handle.seek(padded_length, os.SEEK_CUR)
    if not records:
        raise ValueError(f"LIME file contains no records: {path}")
    return records


def _lime_record_bytes(
    path: Path, records: Mapping[str, tuple[int, int]], name: str,
) -> bytes:
    try:
        offset, length = records[name]
    except KeyError as exc:
        raise ValueError(f"LIME file is missing required record {name!r}: {path}") from exc
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(length)
    if len(payload) != length:
        raise ValueError(f"truncated LIME record {name!r}")
    return payload


def _xml_root(path: Path, records: Mapping[str, tuple[int, int]], name: str) -> ET.Element:
    payload = _lime_record_bytes(path, records, name).rstrip(b"\0 \t\r\n")
    try:
        return ET.fromstring(payload.decode("utf-8"))
    except (UnicodeDecodeError, ET.ParseError) as exc:
        raise ValueError(f"invalid XML in LIME record {name!r}") from exc


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_element(root: ET.Element, name: str) -> ET.Element | None:
    for element in root.iter():
        if _local_name(element.tag) == name:
            return element
    return None


def _find_text(root: ET.Element, name: str) -> str | None:
    element = _find_element(root, name)
    if element is None or element.text is None:
        return None
    text = element.text.strip()
    return text or None


def _find_float(root: ET.Element, name: str) -> float | None:
    text = _find_text(root, name)
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"invalid floating-point {name}={text!r} in LIME XML") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite {name} in LIME XML")
    return value


def _find_float_in_roots(roots: Sequence[ET.Element], name: str) -> float | None:
    for root in roots:
        value = _find_float(root, name)
        if value is not None:
            return value
    return None


def read_lime_metadata(path: str | os.PathLike[str]) -> LimeMetadata:
    """Read gauge dimensions, precision, clover coefficient, and reference mass."""
    input_path = Path(path).expanduser().resolve()
    records = _lime_records(input_path)

    ildg_root: ET.Element | None = None
    ildg_precision: str | None = None
    if "ildg-format" in records:
        ildg_root = _xml_root(input_path, records, "ildg-format")
        ildg_dims = tuple(
            int(_find_text(ildg_root, axis) or "0") for axis in ("lx", "ly", "lz", "lt")
        )
        ildg_precision = _find_text(ildg_root, "precision")

    if "scidac-private-file-xml" in records:
        file_root = _xml_root(input_path, records, "scidac-private-file-xml")
        dims_text = _find_text(file_root, "dims")
        if dims_text is None:
            raise ValueError("LIME private file XML has no <dims>")
        try:
            dims = tuple(int(item) for item in dims_text.split())
        except ValueError as exc:
            raise ValueError(f"invalid LIME <dims>: {dims_text!r}") from exc
    elif ildg_root is not None:
        dims = ildg_dims
    else:
        raise ValueError("LIME has neither private-file dimensions nor ildg-format")
    if len(dims) != 4 or any(item <= 0 for item in dims):
        raise ValueError(f"invalid LIME lattice dimensions: {dims}")
    if ildg_root is not None and ildg_dims != dims:
        raise ValueError(
            f"LIME dimension mismatch: private XML {dims}, ILDG XML {ildg_dims}"
        )

    record_name = next(
        (name for name in ("scidac-private-record-xml", "scidac-record-xml")
         if name in records),
        None,
    )
    if record_name is None:
        raise ValueError("LIME file has no SciDAC record XML for mass/csw metadata")
    record_root = _xml_root(input_path, records, record_name)
    metadata_roots = [record_root]
    other_record_name = (
        "scidac-record-xml"
        if record_name == "scidac-private-record-xml"
        else "scidac-private-record-xml"
    )
    if other_record_name in records:
        metadata_roots.append(_xml_root(input_path, records, other_record_name))

    ildg_is_gauge = ildg_root is not None and _find_text(ildg_root, "field") == "su3gauge"
    datacount = int(_find_text(record_root, "datacount") or ("4" if ildg_is_gauge else "0"))
    colors = int(_find_text(record_root, "colors") or ("3" if ildg_is_gauge else "0"))
    if datacount != 4:
        raise ValueError(f"LIME gauge has datacount={datacount}, expected 4")
    if colors != 3:
        raise ValueError(f"LIME gauge has colors={colors}, expected 3")

    record_precision = _find_text(record_root, "precision")
    precision_text = record_precision or ildg_precision
    if precision_text in ("D", "64"):
        precision_bits, dtype = 64, np.dtype(">c16")
    elif precision_text in ("F", "32"):
        precision_bits, dtype = 32, np.dtype(">c8")
    else:
        raise ValueError(f"unsupported LIME gauge precision: {precision_text!r}")

    try:
        binary_offset, binary_length = records["ildg-binary-data"]
    except KeyError as exc:
        raise ValueError("LIME file has no ildg-binary-data record") from exc
    expected_length = int(np.prod(dims, dtype=np.int64)) * 4 * 3 * 3 * dtype.itemsize
    if binary_length != expected_length:
        raise ValueError(
            f"LIME gauge payload size mismatch: {binary_length} != {expected_length}"
        )

    return LimeMetadata(
        path=input_path,
        lattice_xyzt=dims,
        precision_bits=precision_bits,
        binary_dtype=dtype,
        binary_offset=binary_offset,
        binary_length=binary_length,
        csw=_find_float_in_roots(metadata_roots, "clovCoeff"),
        reference_mass=_find_float_in_roots(metadata_roots, "Mass"),
        checksum_present="scidac-checksum" in records,
    )


def _process_coord(rank: int, grid: Sequence[int]) -> tuple[int, int, int, int]:
    _, gy, gz, gt = (int(value) for value in grid)
    return (
        rank // gt // gz // gy,
        rank // gt // gz % gy,
        rank // gt % gz,
        rank % gt,
    )


def _local_lattice(
    global_lattice: Sequence[int], grid: Sequence[int],
) -> tuple[int, int, int, int]:
    return tuple(
        int(length) // int(processes)
        for length, processes in zip(global_lattice, grid)
    )


def _local_bounds(
    global_lattice: Sequence[int], grid: Sequence[int], coord: Sequence[int],
) -> tuple[slice, slice, slice, slice]:
    local = _local_lattice(global_lattice, grid)
    return tuple(
        slice(int(c) * size, (int(c) + 1) * size)
        for size, c in zip(local, coord)
    )


def _validate_geometry(
    mpi_size: int, global_lattice: Sequence[int], grid: Sequence[int],
) -> tuple[int, int, int, int]:
    if len(global_lattice) != 4 or len(grid) != 4:
        raise ValueError("both --lat and --grid need four dimensions")
    if math.prod(grid) != mpi_size:
        raise ValueError(
            f"MPI rank count {mpi_size} does not match --grid product {math.prod(grid)}"
        )
    for axis, (length, processes) in enumerate(zip(global_lattice, grid)):
        if length % processes:
            raise ValueError(
                f"global axis {axis} length {length} is not divisible by grid {processes}"
            )
    local = _local_lattice(global_lattice, grid)
    if any(extent <= 0 or extent % 2 for extent in local):
        raise ValueError(
            f"all local extents must be positive and even for parity layouts, got {local}"
        )
    return local


def read_lime_local_gauge(
    metadata: LimeMetadata,
    grid: Sequence[int],
    coord: Sequence[int],
) -> np.ndarray:
    """Read one global LIME memmap and copy only this rank's QDP local slab."""
    lx, ly, lz, lt = metadata.lattice_xyzt
    raw = np.memmap(
        metadata.path,
        dtype=metadata.binary_dtype,
        mode="r",
        offset=metadata.binary_offset,
        shape=(lt, lz, ly, lx, 4, 3, 3),
    )
    x_slice, y_slice, z_slice, t_slice = _local_bounds(
        metadata.lattice_xyzt, grid, coord,
    )
    slab = np.array(raw[t_slice, z_slice, y_slice, x_slice], copy=True)
    del raw
    return np.ascontiguousarray(
        slab.transpose(4, 0, 1, 2, 3, 5, 6), dtype=np.complex128,
    )


def _resolve_mass_and_csw(
    explicit_mass: float | None,
    explicit_csw: float | None,
    metadata: LimeMetadata,
) -> tuple[float, str, float, str]:
    if explicit_mass is not None:
        mass, mass_source = float(explicit_mass), "cli"
    elif metadata.reference_mass is not None:
        mass, mass_source = float(metadata.reference_mass), "lime"
    else:
        raise BenchmarkFailure(
            "LIME has no <Mass>; pass --mass explicitly rather than using a hidden default"
        )
    if explicit_csw is not None:
        csw, csw_source = float(explicit_csw), "cli"
    elif metadata.csw is not None:
        csw, csw_source = float(metadata.csw), "lime"
    else:
        raise BenchmarkFailure(
            "LIME has no <clovCoeff>; pass --csw explicitly rather than using a hidden default"
        )
    if not math.isfinite(mass) or mass <= -4.0:
        raise BenchmarkFailure(f"mass={mass} must be finite and greater than -4")
    if not math.isfinite(csw) or csw < 0.0:
        raise BenchmarkFailure(f"csw={csw} must be finite and non-negative")
    return mass, mass_source, csw, csw_source


def kappa_from_mass(mass: float) -> float:
    """QCU/KUPL bare-mass convention used by PyQuda's getDslash."""
    return 1.0 / (2.0 * (float(mass) + 4.0))


def median_and_mad(values: Sequence[float]) -> dict[str, float | int | list[float]]:
    samples = np.asarray(list(values), dtype=np.float64)
    if samples.size == 0:
        raise ValueError("median/MAD requires at least one sample")
    if not np.isfinite(samples).all():
        raise ValueError("median/MAD samples must all be finite")
    median = float(np.median(samples))
    mad = float(np.median(np.abs(samples - median)))
    return {
        "count": int(samples.size),
        "samples": [float(item) for item in samples],
        "median_seconds": median,
        "mad_seconds": mad,
    }


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def _field_dtype(dtype: str | np.dtype) -> np.dtype:
    name = str(dtype)
    if name in ("c64", "complex64"):
        return np.dtype(np.complex64)
    if name in ("c128", "complex128"):
        return np.dtype(np.complex128)
    raise ValueError(f"unsupported complex field dtype: {dtype!r}")


def _global_rhs_canonical(
    lattice: Sequence[int], seed: int, dtype: str | np.dtype = "c64",
) -> np.ndarray:
    shape = (4, 3, *(int(item) for item in lattice))
    rng = np.random.default_rng(int(seed))
    # Match the float64 RNG stream used by the QCU/KUPL LIME benchmarks.
    real = rng.standard_normal(shape)
    imag = rng.standard_normal(shape)
    return np.ascontiguousarray(real + 1j * imag, dtype=_field_dtype(dtype))


def _read_global_rhs(
    path: Path, lattice: Sequence[int], dtype: str | np.dtype,
) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "data" not in archive:
                raise ValueError(f"{path} has no 'data' array")
            array = np.asarray(archive["data"])
    elif suffix in (".h5", ".hdf5"):
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required for --source HDF5 input") from exc
        with h5py.File(path, "r") as handle:
            if "data" not in handle:
                raise ValueError(f"{path} has no /data dataset")
            array = np.asarray(handle["data"])
    else:
        raise ValueError("--source must be .npy, .npz, .h5, or .hdf5")
    expected_shape = (4, 3, *(int(item) for item in lattice))
    if array.shape != expected_shape:
        raise ValueError(f"source shape {array.shape} does not match {expected_shape}")
    if not np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"source dtype must be complex, got {array.dtype}")
    array = np.ascontiguousarray(array, dtype=_field_dtype(dtype))
    if not np.isfinite(array).all():
        raise ValueError("source contains non-finite values")
    return array


def slice_global_rhs(
    global_rhs: np.ndarray,
    lattice: Sequence[int],
    grid: Sequence[int],
    coord: Sequence[int],
) -> np.ndarray:
    if global_rhs.shape != (4, 3, *(int(item) for item in lattice)):
        raise ValueError("global RHS shape does not match --lat")
    x_slice, y_slice, z_slice, t_slice = _local_bounds(lattice, grid, coord)
    return np.ascontiguousarray(
        global_rhs[:, :, x_slice, y_slice, z_slice, t_slice],
        dtype=global_rhs.dtype,
    )


def _canonical_fermion_to_qdp(local_rhs: np.ndarray) -> np.ndarray:
    if local_rhs.ndim != 6 or local_rhs.shape[:2] != (4, 3):
        raise ValueError("local RHS must have shape [spin,color,x,y,z,t]")
    return np.ascontiguousarray(
        local_rhs.transpose(5, 4, 3, 2, 0, 1), dtype=np.complex128,
    )


def _local_solution_canonical(solution: Any) -> np.ndarray:
    full = solution.latt_info.lexico(solution.getHost(), False)
    if full.ndim != 6 or full.shape[-2:] != (4, 3):
        raise ValueError(f"unexpected lexicographic solution shape {full.shape}")
    return np.ascontiguousarray(full.transpose(4, 5, 3, 2, 1, 0))


def _write_canonical_solution(
    path_value: str,
    rank_solutions: Sequence[np.ndarray],
    lattice: Sequence[int],
    grid: Sequence[int],
) -> dict[str, Any]:
    path = Path(path_value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    full = np.zeros(
        (4, 3, *(int(value) for value in lattice)), dtype=rank_solutions[0].dtype)
    for rank, local_solution in enumerate(rank_solutions):
        coord = _process_coord(rank, grid)
        x_slice, y_slice, z_slice, t_slice = _local_bounds(lattice, grid, coord)
        slices = (slice(None), slice(None), x_slice, y_slice, z_slice, t_slice)
        if full[slices].shape != local_solution.shape:
            raise ValueError(
                f"rank {rank} solution shape {local_solution.shape} does not "
                f"match assembled slice {full[slices].shape}")
        full[slices] = local_solution
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with h5py.File(temporary, "w") as handle:
        handle.create_dataset("data", data=full)
        handle.attrs["format"] = "pyqcu.simple.v1"
        handle.attrs["layout"] = "[spin,color,x,y,z,t]"
        handle.attrs["lattice"] = list(int(value) for value in lattice)
        handle.attrs["backend"] = "quda-cupy-hip"
    os.replace(temporary, path)
    return {
        "path": str(path),
        "shape": list(full.shape),
        "dtype": str(full.dtype),
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def _broadcast_root_result(
    comm: Any,
    label: str,
    function: Callable[[], Any],
) -> Any:
    payload: tuple[bool, Any] | None
    if comm.Get_rank() == 0:
        try:
            payload = (True, function())
        except Exception:
            payload = (False, traceback.format_exc())
    else:
        payload = None
    ok, value = comm.bcast(payload, root=0)
    if not ok:
        raise BenchmarkFailure(f"{label} failed on rank 0:\n{value}")
    return value


def _distribute_global_rhs(
    comm: Any,
    lattice: Sequence[int],
    grid: Sequence[int],
    coord: Sequence[int],
    source_path: str | None,
    seed: int,
    dtype: str | np.dtype,
) -> tuple[np.ndarray, dict[str, Any]]:
    def prepare_root() -> tuple[np.ndarray, dict[str, Any]]:
        if source_path is None:
            global_rhs = _global_rhs_canonical(lattice, seed, dtype)
            metadata = {
                "kind": "seeded-global",
                "seed": int(seed),
                "dtype": str(_field_dtype(dtype)),
                "global_shape": list(global_rhs.shape),
                "global_sha256": _sha256_array(global_rhs),
            }
        else:
            path = Path(source_path).expanduser().resolve()
            global_rhs = _read_global_rhs(path, lattice, dtype)
            metadata = {
                "kind": "file",
                "path": str(path),
                "dtype": str(_field_dtype(dtype)),
                "global_shape": list(global_rhs.shape),
                "global_sha256": _sha256_array(global_rhs),
                "file_sha256": _sha256_file(path),
            }
        return global_rhs, metadata

    root_result: tuple[np.ndarray, dict[str, Any]] | None
    error: str | None
    if comm.Get_rank() == 0:
        try:
            root_result = prepare_root()
            error = None
        except Exception:
            root_result = None
            error = traceback.format_exc()
    else:
        root_result, error = None, None
    shared = comm.bcast(
        {
            "ok": error is None,
            "error": error,
            "metadata": None if root_result is None else root_result[1],
        },
        root=0,
    )
    if not shared["ok"]:
        raise BenchmarkFailure(f"global RHS preparation failed on rank 0:\n{shared['error']}")

    local_shape = (4, 3, *_local_lattice(lattice, grid))
    if comm.Get_rank() == 0:
        assert root_result is not None
        global_rhs = root_result[0]
        local_rhs = slice_global_rhs(global_rhs, lattice, grid, coord)
        for destination in range(1, comm.Get_size()):
            destination_coord = _process_coord(destination, grid)
            send_slab = slice_global_rhs(
                global_rhs, lattice, grid, destination_coord,
            )
            comm.Send(np.ascontiguousarray(send_slab), dest=destination, tag=RHS_MPI_TAG)
        del global_rhs
    else:
        local_rhs = np.empty(local_shape, dtype=_field_dtype(dtype))
        comm.Recv(local_rhs, source=0, tag=RHS_MPI_TAG)
    return np.ascontiguousarray(local_rhs), dict(shared["metadata"])


def _configure_cuda_device(
    comm: Any, allow_shared_device: bool = False,
) -> dict[str, Any]:
    """Set the rank-local CUDA device before the first ``import pyquda``."""
    from mpi4py import MPI
    array_backend = _load_array_backend()

    shared_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    local_rank = int(shared_comm.Get_rank())
    shared_size = int(shared_comm.Get_size())
    if _array_backend_name() == "torch":
        device_count = int(array_backend.cuda.device_count())
    else:
        device_count = int(array_backend.cuda.runtime.getDeviceCount())
    if device_count <= 0:
        raise BenchmarkFailure("CUDA reports no visible devices")
    effective_device = local_rank
    shared_device = False
    if allow_shared_device and device_count < shared_size:
        # Fewer visible devices than ranks on this host (e.g. the AC9R QOS cap
        # of --gres=dcu:1).  Fold the rank->device map back into range and let
        # the driver time-slice one card across all local ranks.
        effective_device = local_rank % device_count
        shared_device = True
        # Both QUDA (comm_init_common) and pyquda_comm.initDevice() abort on a
        # rank->device map that runs past the visible device count unless this
        # switch is set: they read it as the "device sharing is allowed" flag
        # and modulo the rank, so it must be set before ``import pyquda``.
        os.environ["QUDA_ENABLE_MPS"] = "1"
    mps_enabled = os.environ.get("QUDA_ENABLE_MPS") == "1"
    if effective_device >= device_count:
        raise BenchmarkFailure(
            f"local rank {local_rank} exceeds {device_count} visible CUDA devices; "
            "strong-scaling runs require one visible GPU per rank"
        )
    # This must remain before ``import pyquda`` in _load_pyquda_modules().
    if _array_backend_name() == "torch":
        array_backend.cuda.set_device(effective_device)
    else:
        array_backend.cuda.Device(effective_device).use()
    record = {
        "local_rank": local_rank,
        "device": effective_device,
        "visible_device_count": device_count,
        "mps_enabled": mps_enabled,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    # Only emitted on the opt-in path so the default (one device per rank)
    # report keeps exactly the historical key set.
    if allow_shared_device:
        record["shared_device"] = shared_device
        record["shared_local_size"] = shared_size
    return record


def _gpu_info(array_backend: Any, device: int) -> dict[str, Any]:
    if _array_backend_name() == "torch":
        properties = array_backend.cuda.get_device_properties(int(device))
        return {
            "device": int(device),
            "name": str(properties.name),
            "compute_capability": f"{properties.major}.{properties.minor}",
            "multiprocessor_count": int(properties.multi_processor_count),
            "total_global_memory_bytes": int(properties.total_memory),
            "uuid": _json_safe_uuid(getattr(properties, "uuid", None)),
        }
    properties = array_backend.cuda.runtime.getDeviceProperties(int(device))
    name = properties.get("name", "")
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    uuid = properties.get("uuid")
    return {
        "device": int(device),
        "name": str(name),
        "compute_capability": f"{properties.get('major')}.{properties.get('minor')}",
        "multiprocessor_count": int(properties.get("multiProcessorCount", 0)),
        "total_global_memory_bytes": int(properties.get("totalGlobalMem", 0)),
        "uuid": _json_safe_uuid(uuid),
    }


def _json_safe_uuid(value: Any) -> str | None:
    """Convert torch/CUDA UUID objects to a stable JSON/MPI-safe string."""
    if value is None:
        return None
    if isinstance(value, bytes):
        return _format_uuid_hex(value.hex())
    raw = getattr(value, "bytes", None)
    if callable(raw):
        raw = raw()
    if isinstance(raw, bytes):
        return _format_uuid_hex(raw.hex())
    text = str(value)
    hexdigits = "0123456789abcdef"
    compact = "".join(ch for ch in text.lower() if ch in hexdigits)
    if len(compact) == 32:
        return _format_uuid_hex(compact)
    return text


def _format_uuid_hex(value: str) -> str:
    compact = "".join(ch for ch in value.lower() if ch in "0123456789abcdef")
    if len(compact) != 32:
        return value
    return "-".join((
        compact[:8], compact[8:12], compact[12:16],
        compact[16:20], compact[20:]))


def _array_backend_name() -> str:
    value = os.environ.get("PYQCU_QUDA_ARRAY_BACKEND", "torch").strip().lower()
    if value not in ("torch", "cupy"):
        raise BenchmarkFailure(
            "PYQCU_QUDA_ARRAY_BACKEND must be 'torch' or 'cupy'")
    return value


def _load_array_backend() -> Any:
    if _array_backend_name() == "torch":
        import torch
        return torch
    import cupy
    return cupy


def _array_backend_target(pyquda: Any) -> str:
    define_module = getattr(pyquda, "quda_define", None)
    target_getter = getattr(define_module, "target", None)
    if not callable(target_getter):
        raise BenchmarkFailure(
            "PyQuda does not expose quda_define.target() for runtime backend selection")
    target = str(target_getter()).strip().lower()
    if target not in ("cuda", "hip"):
        raise BenchmarkFailure(
            f"unsupported PyQuda array backend target {target!r}")
    return target


def _quda_enable_p2p() -> int:
    raw = os.environ.get("PYQCU_QUDA_ENABLE_P2P", "0")
    try:
        value = int(raw)
    except ValueError as exc:
        raise BenchmarkFailure(
            f"PYQCU_QUDA_ENABLE_P2P must be an integer, got {raw!r}") from exc
    if value < -3 or value > 7:
        raise BenchmarkFailure(
            f"PYQCU_QUDA_ENABLE_P2P is outside QUDA's supported range: {value}")
    return value


def _install_legacy_torch_dtype_shim() -> None:
    if _array_backend_name() != "torch":
        return
    import torch
    try:
        import pyquda_comm.array as array_module
    except ImportError:
        # PyQuda 0.3.x predates pyquda_comm and does not need this shim.
        return

    if getattr(array_module.arrayDType, "_pyqcu_dtype_shim", False):
        return
    original = array_module.arrayDType

    def array_dtype(dtype: Any, backend: str) -> Any:
        if backend != "torch":
            return original(dtype, backend)
        # The DTK PyTorch build predates uint16/uint32/uint64.  PyQUDA's
        # eager dtype dictionary fails merely by accessing those attributes,
        # even when the requested field dtype is complex64/complex128.
        return torch.from_numpy(np.empty((), dtype=np.dtype(dtype))).dtype

    array_dtype._pyqcu_dtype_shim = True
    array_module.arrayDType = array_dtype
    field_module = sys.modules.get("pyquda_comm.field")
    if field_module is not None:
        field_module.arrayDType = array_dtype


def _load_pyquda_modules(
) -> tuple[Any, Any, Any, Any, Any, Any, Any, str]:
    # Device selection in _configure_cuda_device() has already happened.
    import pyquda
    _install_legacy_torch_dtype_shim()
    try:
        import pyquda_utils.core as core
        api = "pyquda_utils"
    except ImportError:
        import pyquda.core as core
        api = "pyquda"
    from pyquda.enum_quda import (
        QudaDslashType,
        QudaInverterType,
        QudaMassNormalization,
        QudaPrecision,
        QudaResidualType,
        QudaSolveType,
        QudaUseInitGuess,
    )
    from pyquda.field import LatticeFermion, LatticeGauge, cb2

    enums = {
        "QudaDslashType": QudaDslashType,
        "QudaInverterType": QudaInverterType,
        "QudaMassNormalization": QudaMassNormalization,
        "QudaPrecision": QudaPrecision,
        "QudaResidualType": QudaResidualType,
        "QudaSolveType": QudaSolveType,
        "QudaUseInitGuess": QudaUseInitGuess,
    }
    try:
        from pyquda.enum_quda import QudaTune
    except ImportError:
        pass
    else:
        enums["QudaTune"] = QudaTune

    return (
        pyquda,
        core,
        LatticeFermion,
        LatticeGauge,
        cb2,
        enums,
        pyquda if api == "pyquda_utils" else pyquda.mpi,
        api,
    )


def _activate_pyquda(
    pyquda: Any,
    pyquda_mpi: Any,
    grid: Sequence[int],
    expected_device: int,
    lattice: Sequence[int],
    api: str,
) -> None:
    if api == "pyquda_utils":
        if not hasattr(pyquda_mpi, "init"):
            raise BenchmarkFailure("PyQuda API mismatch: pyquda.init is unavailable")
        os.environ["LOCAL_RANK"] = str(int(expected_device))
        backend_target = _array_backend_target(pyquda)
        enable_p2p = _quda_enable_p2p()
        pyquda_mpi.init(
            grid_size=[int(item) for item in grid],
            latt_size=[int(item) for item in lattice],
            backend=_array_backend_name(),
            backend_target=backend_target,
            enable_nvshmem=False,
            enable_p2p=enable_p2p,
            enable_tuning=False,
            enable_device_memory_pool=False,
            enable_pinned_memory_pool=False,
        )
        if tuple(int(item) for item in pyquda.getGridSize()) != tuple(grid):
            raise BenchmarkFailure(
                f"PyQuda grid {pyquda.getGridSize()} does not match requested "
                f"{tuple(grid)}"
            )
        array_backend = _load_array_backend()
        if _array_backend_name() == "torch":
            selected_device = int(array_backend.cuda.current_device())
        else:
            selected_device = int(array_backend.cuda.Device().id)
        if selected_device != int(expected_device):
            raise BenchmarkFailure(
                f"PyQuda selected device {selected_device}, "
                f"expected {expected_device}"
            )
        return

    if not hasattr(pyquda, "mpi") or not hasattr(pyquda.mpi, "init"):
        raise BenchmarkFailure("PyQuda API mismatch: pyquda.mpi.init is unavailable")
    # All LIME/local-gauge I/O in this script occurs after this call.
    pyquda_mpi.init(list(int(item) for item in grid))
    if int(pyquda_mpi.gpuid) != int(expected_device):
        raise BenchmarkFailure(
            f"PyQuda selected device {pyquda_mpi.gpuid}, expected {expected_device}"
        )
    if tuple(pyquda_mpi.grid) != tuple(int(item) for item in grid):
        raise BenchmarkFailure(
            f"PyQuda grid {pyquda_mpi.grid} does not match requested {tuple(grid)}"
        )


def _loaded_libquda_path() -> Path:
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.rstrip().split(maxsplit=5)
            if len(fields) != 6:
                continue
            candidate = fields[5].replace("\\040", " ")
            if candidate.endswith(" (deleted)"):
                continue
            name = Path(candidate).name
            if name == "libquda.so" or name.startswith("libquda.so."):
                return Path(candidate).resolve()
    candidates: list[Path] = []
    for variable in ("QUDA_INSTALL", "QUDA_BUILD_DIR"):
        raw = os.environ.get(variable)
        if not raw:
            continue
        root = Path(raw).expanduser()
        candidates.extend((
            root / "lib" / "libquda.so",
            root / "lib64" / "libquda.so",
            root / "libquda.so",
            root / "usqcd" / "lib" / "libquda.so",
        ))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise BenchmarkFailure(
        "cannot identify the loaded libquda.so; set QUDA_INSTALL or QUDA_BUILD_DIR"
    )


def _verify_injected_quda(loaded: Path) -> dict[str, Any]:
    resolved_loaded = loaded.resolve()
    injected_candidates: list[Path] = []
    for variable in ("QUDA_INSTALL", "QUDA_BUILD_DIR"):
        raw = os.environ.get(variable)
        if not raw:
            continue
        root = Path(raw).expanduser()
        injected_candidates.extend((
            root / "lib" / "libquda.so",
            root / "lib64" / "libquda.so",
            root / "libquda.so",
            root / "usqcd" / "lib" / "libquda.so",
        ))
    existing = {path.resolve() for path in injected_candidates if path.is_file()}
    if existing and resolved_loaded not in existing:
        raise BenchmarkFailure(
            f"loaded libquda {resolved_loaded} does not match injected candidates "
            f"{sorted(str(path) for path in existing)}"
        )
    return {
        "path": str(resolved_loaded),
        "size_bytes": resolved_loaded.stat().st_size,
    }


def stout_smear_qdp(
    qdp_gauge: np.ndarray,
    nstep: int,
    rho: float,
    dir_ignore: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stout-smear a *rank-local* QDP gauge with PyQCU's KUPL kernel.

    Stout is a purely local operation given the 4-direction neighbour links, so
    applying it to the rank-local slab gives exactly the same result as smearing
    the whole configuration and then slicing it (KUPL rebuilds the MPI
    face/corner halo itself, so cross-slab staples still see the right links).

    Returns the smeared QDP gauge and a provenance record.  The ``"quda"``
    staple convention is mandatory: only ``U_nu(x+mu)^dagger`` matches QUDA's
    ``include/kernels/gauge_utils.cuh``, the ``"legacy"`` elementwise conjugate
    is not gauge covariant.
    """
    record: dict[str, Any] = {
        "implementation": "pyqcu.kupl.qcu.stout_smear",
        "staple_convention": "quda",
        "nstep": int(nstep),
        "rho": float(rho),
        "dir_ignore": int(dir_ignore),
    }
    if int(nstep) <= 0:
        record.update({"applied": False, "library": None,
                       "library_sha256": None})
        return np.ascontiguousarray(qdp_gauge), record
    try:
        import torch
        from pyqcu.kupl import qcu as kupl_qcu
    except ImportError as exc:  # pragma: no cover - environment guarantee
        raise BenchmarkFailure(
            f"PyQCU KUPL stout backend is unavailable: {exc}") from exc
    canonical = np.ascontiguousarray(np.transpose(
        qdp_gauge, (5, 6, 0, 1, 2, 3, 4)), dtype=np.complex128)
    tensor = torch.from_numpy(canonical)
    smeared = kupl_qcu.stout_smear(
        tensor, nstep=int(nstep), rho=float(rho),
        dir_ignore=int(dir_ignore), staple_convention="quda")
    smeared_np = np.ascontiguousarray(smeared.detach().cpu().numpy())
    del tensor, smeared
    library = Path(kupl_qcu.library_path()).expanduser()
    record.update({
        "applied": True,
        "library": str(library),
        "library_sha256": _sha256_file(library) if library.is_file() else None,
        "output_sha256": _sha256_array(smeared_np),
    })
    # Unitarity must hold to c128 round-off; a real regression gate, because a
    # stale libqcu.so silently loads the pre-stout-fix kernel.
    unitarity = float(np.max(np.abs(
        np.einsum("ai...,aj...->ij...", smeared_np.conj(), smeared_np)
        - np.eye(3)[:, :, None, None, None, None, None])))
    record["unitarity"] = unitarity
    if not math.isfinite(unitarity) or unitarity > 1e-10:
        raise BenchmarkFailure(
            f"stout-smeared gauge is not unitary: max|U^dag U - I| = {unitarity:g}")
    return np.ascontiguousarray(np.transpose(
        smeared_np, (2, 3, 4, 5, 0, 1, 6))), record


def _parse_quda_residual_trace(text: str) -> list[dict[str, Any]]:
    """Extract QUDA's per-iteration residual lines.

    ``lib/solver.cpp:PrintStats`` prints, once per iteration and gated on
    ``QudaInvertParam.verbosity >= QUDA_VERBOSE``::

        BiCGstab:     5 iterations, <r,r> = 1.234567e-03, |r|/|b| = 4.5e-03

    ``|r|/|b|`` is exactly the relative iteration residual this task records.
    """
    pattern = re.compile(
        r"^(?P<name>[A-Za-z0-9 _]+):\s*(?P<iter>\d+) iterations,\s*"
        r"(?:n = (?P<src>\d+),\s*)?"
        r"<r,r> = (?P<r2>[-+0-9.eE]+),\s*\|r\|/\|b\| = (?P<rel>[-+0-9.eE]+)",
        re.MULTILINE)
    records: list[dict[str, Any]] = []
    for match in pattern.finditer(text or ""):
        records.append({
            "iteration": int(match.group("iter")),
            "solver": match.group("name").strip(),
            "source": int(match.group("src") or 0),
            "residual_norm2": float(match.group("r2")),
            "relative_norm": float(match.group("rel")),
        })
    # QUDA prints a preamble residual at iteration 0 plus one line per
    # iteration; keep them ordered and de-duplicated per (solver, source, iter).
    seen: set[tuple[str, int, int]] = set()
    unique: list[dict[str, Any]] = []
    for item in records:
        key = (item["solver"], item["source"], item["iteration"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    unique.sort(key=lambda item: (item["source"], item["iteration"]))
    return unique


class _Tee:
    """Capture **file descriptor 1** so QUDA's native ``printf`` is recorded.

    QUDA's ``lib/solver.cpp:PrintStats`` writes with ``printf``/``std::printf``
    from inside ``libquda.so``; that goes to file descriptor 1 and never passes
    through a Python ``sys.stdout`` replacement.  A ``sys.stdout`` shim (the
    previous implementation) therefore produced an empty capture, so
    ``--trace-residual`` silently yielded no points for the native side.

    This version pipes fd 1 and pumps it from a reader thread, echoing every
    byte back to the original descriptor so the Slurm log stays complete.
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

    def write(self, data: str) -> int:
        with self._lock:
            self._buffer.append(data)
        return self._stream.write(data)

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._stream.fileno()

    @property
    def captured(self) -> str:
        with self._lock:
            return "".join(self._buffer)


def _build_fields(
    metadata: LimeMetadata,
    local_rhs: np.ndarray,
    grid: Sequence[int],
    coord: Sequence[int],
    LatticeGauge: Any,
    LatticeFermion: Any,
    cb2: Any,
    core: Any,
    smeared_qdp_gauge: np.ndarray | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    if smeared_qdp_gauge is None:
        global_qdp_gauge = read_lime_local_gauge(metadata, grid, coord)
    else:
        # Same-gauge protocol: the caller already ran PyQCU's KUPL stout kernel
        # on this rank's slab, so QUDA solves exactly the field PyQCU solved.
        global_qdp_gauge = np.ascontiguousarray(smeared_qdp_gauge)
    local_lattice = _local_lattice(metadata.lattice_xyzt, grid)
    qdp_rhs = _canonical_fermion_to_qdp(local_rhs)
    if hasattr(core, "LatticeInfo"):
        array_backend = _load_array_backend()
        info = core.LatticeInfo(list(metadata.lattice_xyzt), 1, 1.0)
        # PyQuda's host field contract is complex128 only: every host buffer
        # reaches QUDA through pyquda_comm.pointer._NDArray, which rejects
        # anything but <i4/<f8/<c16, and QudaGaugeParam.cpu_prec /
        # QudaInvertParam.cpu_prec are pinned to QUDA_DOUBLE_PRECISION
        # (pyquda/dirac/general.py: precision_cpu).  c64 is a *device* precision
        # and must only appear in cuda_prec, never in the host storage dtype.
        parity_gauge = info.evenodd(
            global_qdp_gauge.astype(np.complex128, copy=False), True,
        ).astype(np.complex128, copy=False)
        parity_rhs = info.evenodd(
            qdp_rhs.astype(np.complex128, copy=False), False,
        ).astype(np.complex128, copy=False)
        if _array_backend_name() == "torch":
            device_gauge = array_backend.from_numpy(parity_gauge).to("cuda")
            device_rhs = array_backend.from_numpy(parity_rhs).to("cuda")
        else:
            device_gauge = array_backend.asarray(parity_gauge)
            device_rhs = array_backend.asarray(parity_rhs)
        gauge = LatticeGauge(
            info, 4, device_gauge)
        rhs = LatticeFermion(
            info, device_rhs)
    else:
        parity_gauge = cb2(global_qdp_gauge, [1, 2, 3, 4])
        gauge = LatticeGauge(
            list(local_lattice), parity_gauge,
            t_boundary=int(coord[3]) == int(grid[3]) - 1,
        )
        parity_rhs = cb2(qdp_rhs, [0, 1, 2, 3])
        rhs = LatticeFermion(list(local_lattice), parity_rhs)
    rhs.toDevice()

    return gauge, rhs, {
        "qdp_gauge_shape": list(global_qdp_gauge.shape),
        "parity_gauge_shape": list(gauge.data.shape),
        "qdp_rhs_shape": list(qdp_rhs.shape),
        "parity_rhs_shape": list(rhs.data.shape),
    }


def _enum_name(value: Any, enum_type: Any = None) -> str:
    if enum_type is not None:
        try:
            return enum_type(int(value)).name
        except (TypeError, ValueError):
            pass
    return getattr(value, "name", str(value))


def _build_dirac(
    core: Any,
    enum_quda: Mapping[str, Any],
    local_lattice: Sequence[int],
    mass: float,
    csw: float,
    tol: float,
    max_iter: int,
    dtype: str,
    solver: str,
    levels: int,
    nvec: int,
    mg_block: Sequence[int],
    global_lattice: Sequence[int],
    nu_pre: int | None = None,
    nu_post: int | None = None,
    smoother: str | None = None,
    coarse_solver_maxiter: int | None = None,
    disable_mma: bool = False,
) -> tuple[Any, dict[str, Any]]:
    if not hasattr(core, "getDslash"):
        raise BenchmarkFailure("PyQuda API mismatch: pyquda.core.getDslash is unavailable")
    modern_api = hasattr(core, "LatticeInfo")
    if modern_api:
        from pyquda.dirac import general as dirac_general
    else:
        from pyquda.dslash import general as dirac_general
    from pyquda.enum_quda import QudaPrecision

    device_precision = (
        QudaPrecision.QUDA_SINGLE_PRECISION
        if dtype == "c64" else QudaPrecision.QUDA_DOUBLE_PRECISION
    )
    multigrid = None
    if solver == "mg":
        if levels < 2:
            raise BenchmarkFailure("MG requires at least two levels")
        multigrid = [list(int(item) for item in mg_block)
                     for _ in range(levels - 1)]
    # pyquda_utils.core.getDslash is a compatibility wrapper around the
    # deprecated interface: it multiplies this argument by the process grid.
    # Passing the global lattice therefore inflates a multi-rank geometry and
    # makes the QUDA gauge field disagree with the rank-local input.
    quda_lattice = local_lattice
    dirac = core.getDslash(
        list(int(item) for item in quda_lattice),
        float(mass),
        float(tol),
        int(max_iter),
        clover_coeff_t=float(csw),
        anti_periodic_t=False,
        multigrid=False if multigrid is None else multigrid,
    )
    if modern_api:
        dirac.setPrecision(
            cuda=device_precision,
            sloppy=device_precision,
            refinement_sloppy=device_precision,
            precondition=device_precision,
            eigensolver=device_precision,
        )
        # PyQuda pins both QudaGaugeParam.cpu_prec and QudaInvertParam.cpu_prec
        # to QUDA_DOUBLE_PRECISION (pyquda/dirac/general.py: precision_cpu) and
        # that is also the only host dtype pyquda_comm.pointer._NDArray accepts
        # for complex data (<c16).  Do not demote it to the device precision.
        if int(dirac.gauge_param.cpu_prec) != int(
                QudaPrecision.QUDA_DOUBLE_PRECISION):
            raise BenchmarkFailure(
                "PyQuda set gauge_param.cpu_prec to "
                f"{_enum_name(dirac.gauge_param.cpu_prec, QudaPrecision)}; "
                "the host gauge buffer is always complex128")
        if int(dirac.invert_param.cpu_prec) != int(
                QudaPrecision.QUDA_DOUBLE_PRECISION):
            raise BenchmarkFailure(
                "PyQuda set invert_param.cpu_prec to "
                f"{_enum_name(dirac.invert_param.cpu_prec, QudaPrecision)}; "
                "the host fermion buffer is always complex128")
        dirac.gauge_param.cpu_prec = QudaPrecision.QUDA_DOUBLE_PRECISION
        dirac.invert_param.cpu_prec = QudaPrecision.QUDA_DOUBLE_PRECISION
    else:
        for name in (
            "cuda_prec",
            "cuda_prec_sloppy",
            "cuda_prec_precondition",
            "cuda_prec_eigensolver",
        ):
            setattr(dirac_general, name, device_precision)
    invert = dirac.invert_param
    invert.mass_normalization = enum_quda["QudaMassNormalization"].QUDA_KAPPA_NORMALIZATION
    if solver == "bicgstab":
        invert.inv_type = enum_quda["QudaInverterType"].QUDA_BICGSTAB_INVERTER
    invert.solve_type = enum_quda["QudaSolveType"].QUDA_DIRECT_PC_SOLVE
    invert.use_init_guess = enum_quda["QudaUseInitGuess"].QUDA_USE_INIT_GUESS_NO
    invert.compute_true_res = 1
    invert.tol = float(tol)
    invert.maxiter = int(max_iter)
    tune_enum = enum_quda.get("QudaTune")
    invert_tune_exposed = hasattr(invert, "tune")
    if invert_tune_exposed:
        if tune_enum is None:
            raise BenchmarkFailure(
                "PyQuda exposes QudaInvertParam.tune without QudaTune")
        invert.tune = tune_enum.QUDA_TUNE_NO
    gauge_tune_exposed = hasattr(dirac.gauge_param, "tune")
    if gauge_tune_exposed:
        if tune_enum is None:
            raise BenchmarkFailure(
                "PyQuda exposes QudaGaugeParam.tune without QudaTune")
        dirac.gauge_param.tune = tune_enum.QUDA_TUNE_NO

    mg_param = getattr(dirac, "mg_param", None)
    if mg_param is None:
        mg_param = getattr(getattr(dirac, "multigrid", None), "param", None)
    if mg_param is None:
        mg_param = getattr(getattr(dirac, "mg", None), "param", None)
    nvec_applied = False
    nvec_resolved: list[int] | None = None
    mg_controls: dict[str, Any] = {}
    if solver == "mg":
        if mg_param is None:
            raise BenchmarkFailure("MG Dirac has no QudaMultigridParam")
        current_nvec = list(getattr(mg_param, "n_vec"))
        if not current_nvec:
            raise BenchmarkFailure("QudaMultigridParam.n_vec is empty")
        mg_param.n_vec = [int(nvec)] * len(current_nvec)
        nvec_resolved = [int(value) for value in mg_param.n_vec]
        nvec_applied = all(value == int(nvec) for value in nvec_resolved)
        if not nvec_applied:
            raise BenchmarkFailure(
                f"QUDA n_vec assignment did not stick: {nvec_resolved}")
        active_levels = int(getattr(mg_param, "n_level", levels))
        if active_levels < levels:
            raise BenchmarkFailure(
                f"QUDA n_level={active_levels} is below requested {levels}")
        mg_controls["mma_requested"] = not disable_mma
        if disable_mma:
            from pyquda.enum_quda import QudaBoolean
            disabled = int(QudaBoolean.QUDA_BOOLEAN_FALSE)
            for name in (
                    "setup_use_mma", "dslash_use_mma", "transfer_use_mma"):
                if not hasattr(mg_param, name):
                    mg_controls[f"{name}_exposed"] = False
                    continue
                current = [int(item) for item in list(getattr(mg_param, name))]
                updated = list(current)
                for level in range(active_levels):
                    updated[level] = disabled
                setattr(mg_param, name, updated)
                resolved = [
                    int(item) for item in list(getattr(mg_param, name))]
                if resolved[:active_levels] != updated[:active_levels]:
                    raise BenchmarkFailure(
                        f"QUDA MG {name} assignment did not stick: {resolved}")
                mg_controls[f"{name}_exposed"] = True
                mg_controls[f"{name}_resolved"] = resolved

        def assign_repeated(name: str, value: int) -> list[int]:
            current = [int(item) for item in list(getattr(mg_param, name))]
            if len(current) < active_levels:
                raise BenchmarkFailure(
                    f"QUDA MG {name} has only {len(current)} entries")
            updated = list(current)
            for level in range(active_levels):
                updated[level] = int(value)
            setattr(mg_param, name, updated)
            resolved = [int(item) for item in list(getattr(mg_param, name))]
            if resolved[:active_levels] != updated[:active_levels]:
                raise BenchmarkFailure(
                    f"QUDA MG {name} assignment did not stick: {resolved}")
            return resolved

        if nu_pre is not None:
            mg_controls["nu_pre_requested"] = int(nu_pre)
            mg_controls["nu_pre_resolved"] = assign_repeated("nu_pre", nu_pre)
        if nu_post is not None:
            mg_controls["nu_post_requested"] = int(nu_post)
            mg_controls["nu_post_resolved"] = assign_repeated(
                "nu_post", nu_post)
        if coarse_solver_maxiter is not None:
            mg_controls["coarse_solver_maxiter_requested"] = int(
                coarse_solver_maxiter)
            mg_controls["coarse_solver_maxiter_resolved"] = assign_repeated(
                "coarse_solver_maxiter", coarse_solver_maxiter)
        if smoother is not None:
            inverter = enum_quda["QudaInverterType"]
            smoother_value = {
                "mr": inverter.QUDA_MR_INVERTER,
                "cg": inverter.QUDA_CG_INVERTER,
                "cagcr": inverter.QUDA_CA_GCR_INVERTER,
            }[smoother]
            current = list(getattr(mg_param, "smoother"))
            updated = list(current)
            for level in range(active_levels):
                updated[level] = smoother_value
            setattr(mg_param, "smoother", updated)
            resolved = list(getattr(mg_param, "smoother"))
            if [int(item) for item in resolved[:active_levels]] != [
                    int(item) for item in updated[:active_levels]]:
                raise BenchmarkFailure(
                    f"QUDA MG smoother assignment did not stick: {resolved}")
            tolerances = list(getattr(mg_param, "smoother_tol"))
            updated_tolerances = list(tolerances)
            for level in range(active_levels):
                updated_tolerances[level] = 0.0
            setattr(mg_param, "smoother_tol", updated_tolerances)
            mg_controls["smoother_requested"] = smoother
            mg_controls["smoother_resolved"] = [
                _enum_name(item, inverter) for item in resolved]

    expected_kappa = kappa_from_mass(mass)
    expected_clover_coeff = expected_kappa * float(csw)
    dslash_type = enum_quda["QudaDslashType"]
    is_clover = invert.dslash_type == dslash_type.QUDA_CLOVER_WILSON_DSLASH
    is_wilson = invert.dslash_type == dslash_type.QUDA_WILSON_DSLASH
    checks = {
        "dslash_matches_csw": is_clover if csw > 0.0 else (is_wilson or is_clover),
        "solve_type_is_direct_pc": invert.solve_type == enum_quda["QudaSolveType"].QUDA_DIRECT_PC_SOLVE,
        "mass_normalization_is_kappa": (
            invert.mass_normalization
            == enum_quda["QudaMassNormalization"].QUDA_KAPPA_NORMALIZATION
        ),
        "kappa_matches_qcu": math.isclose(
            float(invert.kappa), expected_kappa, rel_tol=1.0e-12, abs_tol=1.0e-15,
        ),
        "clover_coeff_matches_kappa_csw": math.isclose(
            float(invert.clover_coeff), expected_clover_coeff,
            rel_tol=1.0e-12, abs_tol=1.0e-15,
        ),
        "cuda_precision_matches_request": (
            int(invert.cuda_prec) == int(device_precision)),
        "cuda_sloppy_precision_matches_request": (
            int(invert.cuda_prec_sloppy) == int(device_precision)),
        "cuda_refinement_precision_matches_request": (
            int(invert.cuda_prec_refinement_sloppy)
            == int(device_precision)),
        "cuda_precondition_precision_matches_request": (
            int(invert.cuda_prec_precondition) == int(device_precision)),
        "cuda_eigensolver_precision_matches_request": (
            int(invert.cuda_prec_eigensolver) == int(device_precision)),
        "environment_tuning_disabled": (
            os.environ.get("QUDA_ENABLE_TUNING") == "0"),
    }
    if invert_tune_exposed:
        checks["invert_tuning_disabled"] = (
            invert.tune == tune_enum.QUDA_TUNE_NO)
    if gauge_tune_exposed:
        checks["gauge_tuning_disabled"] = (
            dirac.gauge_param.tune == tune_enum.QUDA_TUNE_NO)
    if solver == "bicgstab":
        checks["inverter_is_bicgstab"] = (
            invert.inv_type ==
            enum_quda["QudaInverterType"].QUDA_BICGSTAB_INVERTER)
    else:
        checks["multigrid_attached"] = mg_param is not None
        checks["nvec_applied"] = nvec_applied
    if not all(checks.values()):
        raise BenchmarkFailure(f"PyQuda/QUDA parameter contract failed: {checks}")
    config = {
        **checks,
        "dslash_type": _enum_name(
            invert.dslash_type, enum_quda["QudaDslashType"]),
        "inverter_type": _enum_name(
            invert.inv_type, enum_quda["QudaInverterType"]),
        "solve_type": _enum_name(
            invert.solve_type, enum_quda["QudaSolveType"]),
        "mass_normalization": _enum_name(
            invert.mass_normalization,
            enum_quda["QudaMassNormalization"]),
        "residual_type": _enum_name(
            invert.residual_type, enum_quda["QudaResidualType"]),
        "compute_true_res": int(invert.compute_true_res),
        "tuning_enabled": False,
        "invert_tune": (
            _enum_name(invert.tune, tune_enum)
            if invert_tune_exposed else "not_exposed_by_pyquda"),
        "gauge_tune": (
            _enum_name(dirac.gauge_param.tune, tune_enum)
            if gauge_tune_exposed else "not_exposed_by_pyquda"),
        "invert_tune_field_exposed": invert_tune_exposed,
        "gauge_tune_field_exposed": gauge_tune_exposed,
        "quda_enable_tuning_environment": os.environ.get(
            "QUDA_ENABLE_TUNING"),
        "solver": solver,
        "levels": int(levels),
        "nvec_requested": int(nvec),
        "nvec_resolved": nvec_resolved,
        "mg_block": [int(item) for item in mg_block],
        "mg_controls": mg_controls,
        "tol": float(invert.tol),
        "maxiter": int(invert.maxiter),
        "requested_dtype": dtype,
        "qcu_mass": float(mass),
        "pyquda_getdslash_mass": float(mass),
        "kappa": float(invert.kappa),
        "quda_clover_coeff": float(invert.clover_coeff),
        "cpu_precision": _enum_name(invert.cpu_prec, enum_quda["QudaPrecision"]),
        "cuda_precision": _enum_name(
            invert.cuda_prec, enum_quda["QudaPrecision"]),
        "cuda_sloppy_precision": _enum_name(
            invert.cuda_prec_sloppy, enum_quda["QudaPrecision"]),
        "cuda_refinement_sloppy_precision": _enum_name(
            invert.cuda_prec_refinement_sloppy,
            enum_quda["QudaPrecision"]),
        "cuda_precondition_precision": _enum_name(
            invert.cuda_prec_precondition,
            enum_quda["QudaPrecision"]),
        "cuda_eigensolver_precision": _enum_name(
            invert.cuda_prec_eigensolver,
            enum_quda["QudaPrecision"]),
    }
    return dirac, config


def _synchronize_gpu(array_backend: Any) -> None:
    if _array_backend_name() == "torch":
        array_backend.cuda.synchronize()
    else:
        array_backend.cuda.runtime.deviceSynchronize()


def _timed_gpu_operation(
    comm: Any, cp: Any, operation: Callable[[], Any],
) -> tuple[Any, float]:
    comm.Barrier()
    _synchronize_gpu(cp)
    started = time.perf_counter()
    try:
        result = operation()
        _synchronize_gpu(cp)
    except Exception:
        try:
            _synchronize_gpu(cp)
        except Exception:
            pass
        raise
    return result, time.perf_counter() - started


def _collective_guard(
    comm: Any, stage: str, operation: Callable[[], Any],
) -> Any:
    result: Any = None
    local_error: str | None = None
    try:
        result = operation()
    except Exception:
        local_error = traceback.format_exc()
    errors = comm.allgather({
        "rank": int(comm.Get_rank()),
        "stage": stage,
        "error": local_error,
    })
    failures = [item for item in errors if item["error"] is not None]
    if failures:
        raise BenchmarkFailure(f"stage {stage!r} failed", failures)
    return result


def _solve_record(
    invert: Any,
    wall_seconds: float,
    kappa_normalization: Any,
) -> dict[str, Any]:
    def scalar(value: Any) -> Any:
        if isinstance(value, (str, bytes)):
            return value
        try:
            return value[0]
        except (IndexError, KeyError, TypeError):
            return value

    iterations = int(scalar(invert.iter))
    max_iter = int(scalar(invert.maxiter))
    solver_seconds = float(scalar(invert.secs))
    true_res = float(scalar(invert.true_res))
    gflops = float(scalar(invert.gflops))
    if int(scalar(invert.mass_normalization)) != int(scalar(kappa_normalization)):
        raise BenchmarkFailure(
            "mass normalization changed during solve: "
            f"{int(invert.mass_normalization)} != {int(kappa_normalization)}"
        )
    if int(scalar(invert.compute_true_res)) != 1:
        raise BenchmarkFailure("QUDA compute_true_res was not enabled during solve")
    if iterations <= 0:
        raise BenchmarkFailure(f"QUDA returned non-positive iteration count: {iterations}")
    if iterations > max_iter:
        raise BenchmarkFailure(
            f"QUDA iteration count {iterations} exceeds max_iter={max_iter}"
        )
    if not math.isfinite(true_res) or true_res < 0.0:
        raise BenchmarkFailure(f"QUDA returned invalid true_res: {true_res}")
    if not math.isfinite(solver_seconds) or solver_seconds < 0.0:
        raise BenchmarkFailure(f"QUDA returned invalid solver seconds: {solver_seconds}")
    if not math.isfinite(gflops) or gflops < 0.0:
        raise BenchmarkFailure(f"QUDA returned invalid GFLOP/s: {gflops}")
    return {
        "wall_seconds": float(wall_seconds),
        "quda_solver_seconds": solver_seconds,
        "iterations": iterations,
        "true_res": true_res,
        "gflops": gflops,
    }


def _metadata_json(metadata: LimeMetadata) -> dict[str, Any]:
    return {
        "path": str(metadata.path),
        "lattice_xyzt": list(metadata.lattice_xyzt),
        "precision_bits": metadata.precision_bits,
        "binary_dtype": metadata.binary_dtype.str,
        "binary_length": metadata.binary_length,
        "checksum_present": metadata.checksum_present,
        "lime_csw": metadata.csw,
        "lime_reference_mass": metadata.reference_mass,
    }


def _config_payload(
    args: argparse.Namespace,
    metadata: LimeMetadata,
    mpi_size: int,
    mass: float,
    mass_source: str,
    csw: float,
    csw_source: str,
) -> dict[str, Any]:
    local_lattice = _validate_geometry(mpi_size, args.lat, args.grid)
    kappa = kappa_from_mass(mass)
    payload = {
        "gauge": str(metadata.path),
        "global_lattice_xyzt": list(args.lat),
        "process_grid_xyzt": list(args.grid),
        "local_lattice_xyzt": list(local_lattice),
        "mpi_rank_count": int(mpi_size),
        "mass": float(mass),
        "mass_source": mass_source,
        "mass_semantics": "QCU/KUPL bare mass in kappa = 1 / (2 * (mass + 4))",
        "mass_normalization": "QUDA_KAPPA_NORMALIZATION",
        "dtype": args.dtype,
        "kappa": kappa,
        "pyquda_solution_postscale": 2.0 * kappa,
        "pyquda_solution_postscale_formula": "2 * kappa = 1 / (mass + 4)",
        "csw": float(csw),
        "csw_source": csw_source,
        "quda_clover_coeff": kappa * float(csw),
        "quda_clover_coeff_formula": "kappa * csw",
        "onsite_coefficient_formula": "-kappa * csw / 8",
        "tol": float(args.tol),
        "max_iter": int(args.max_iter),
        "warmups": int(args.warmups),
        "repeats": int(args.repeats),
        "seed": int(args.seed),
        "no_mma": bool(args.no_mma),
        "use_init_guess": False,
        "stout": {
            "nstep": int(args.stout_steps),
            "rho": float(args.stout_rho),
            "dir_ignore": (int(args.stout_dir_ignore)
                           if 0 <= int(args.stout_dir_ignore) <= 3 else 4),
            "dir_ignore_requested": int(args.stout_dir_ignore),
            "already_applied": bool(args.stout_already_applied),
        },
        "trace_residual": bool(getattr(args, "trace_residual", False)),
    }
    # Only recorded when the opt-in switch is used, so the default (one device
    # per rank) config stays byte-identical to previous reports.
    if getattr(args, "allow_shared_device", False):
        payload["allow_shared_device"] = True
    return payload


def _phase_samples(rank_records: Sequence[Mapping[str, Any]], phase: str) -> list[dict[str, Any]]:
    per_rank = [list(record[phase]) for record in rank_records]
    counts = {len(samples) for samples in per_rank}
    if len(counts) != 1:
        raise BenchmarkFailure(f"rank sample counts differ for phase {phase}: {sorted(counts)}")
    count = counts.pop()
    samples: list[dict[str, Any]] = []
    for index in range(count):
        rank_samples = [samples_for_rank[index] for samples_for_rank in per_rank]
        wall_seconds = [float(sample["wall_seconds"]) for sample in rank_samples]
        true_res = [float(sample["true_res"]) for sample in rank_samples]
        iterations = [int(sample["iterations"]) for sample in rank_samples]
        solver_seconds = [float(sample["quda_solver_seconds"]) for sample in rank_samples]
        samples.append({
            "sample": index,
            "max_wall_seconds": max(wall_seconds),
            "wall_seconds_by_rank": wall_seconds,
            "quda_solver_seconds_by_rank": solver_seconds,
            "iterations_by_rank": iterations,
            "true_res_by_rank": true_res,
            "true_res_max": max(true_res),
        })
    return samples


def _summarize_phases(
    rank_records: Sequence[Mapping[str, Any]], tol: float,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    setup_seconds = [float(record["gauge_load_setup_seconds"]) for record in rank_records]
    setup_summary = median_and_mad(setup_seconds)
    setup_summary["max_seconds"] = max(setup_seconds)
    setup_summary["seconds_by_rank"] = setup_seconds

    warmups = _phase_samples(rank_records, "warmups")
    steady = _phase_samples(rank_records, "steady")
    if not steady:
        raise BenchmarkFailure("steady phase contains no samples")

    warmup_max = [sample["max_wall_seconds"] for sample in warmups]
    steady_max = [sample["max_wall_seconds"] for sample in steady]
    warmup_wall = median_and_mad(warmup_max) if warmup_max else None
    steady_wall = median_and_mad(steady_max)

    for phase, samples in (("warmup", warmups), ("steady", steady)):
        for sample in samples:
            if sample["true_res_max"] > tol:
                errors.append(
                    f"{phase} sample {sample['sample']} true_res "
                    f"{sample['true_res_max']:.9g} exceeds tol {tol:.9g}"
                )
            if min(sample["iterations_by_rank"]) <= 0:
                errors.append(f"{phase} sample {sample['sample']} has non-positive iterations")

    return {
        "gauge_load_setup": {
            **setup_summary,
            "timing_scope": "CloverWilson.loadGauge including clover construction/load",
        },
        "warmups": {
            "distributed_wall": warmup_wall,
            "samples": warmups,
        },
        "steady": {
            "distributed_wall": steady_wall,
            "samples": steady,
        },
        "timing_semantics": {
            "clock": "time.perf_counter with CUDA device synchronize",
            "mpi_aggregation": "maximum rank wall time per sample, then median/MAD",
            "mad_definition": "median(abs(sample - median(sample)))",
            "warmup_excluded_from_steady": True,
        },
    }, errors


def _rank_json_fingerprint(rank_records: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
    return tuple(
        (
            record["process_grid_xyzt"],
            record["local_lattice_xyzt"],
            record["libquda"]["sha256"],
            record["parameter_contract"]["mass_normalization"],
            record["parameter_contract"]["kappa"],
            record["parameter_contract"]["quda_clover_coeff"],
        )
        for record in rank_records
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_report(path_value: str, report: Mapping[str, Any]) -> None:
    payload = json.dumps(
        _json_safe(report), indent=2, ensure_ascii=False, allow_nan=False,
    )
    if path_value == "-":
        print(payload)
        return
    path = Path(path_value).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(payload + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _run_benchmark(
    args: argparse.Namespace,
    comm: Any,
) -> tuple[int, dict[str, Any]]:
    # QUDA reads this process-global switch before its tuning singleton is
    # initialized.  Set it before importing PyQuda on every rank.
    os.environ["QUDA_ENABLE_TUNING"] = "0"
    rank = int(comm.Get_rank())
    mpi_size = int(comm.Get_size())
    grid = tuple(int(item) for item in args.grid)
    lattice = tuple(int(item) for item in args.lat)
    _validate_geometry(mpi_size, lattice, grid)
    coord = _process_coord(rank, grid)
    # The KUPL stout kernel rebuilds its own MPI face/corner halo, so it must be
    # told this run's process grid; otherwise it guesses from MPI_COMM_WORLD's
    # size alone and a 2-rank run can pair the wrong neighbour slabs.
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(item) for item in grid)

    device_record = _collective_guard(
        comm, "select_cuda_device",
        lambda: _configure_cuda_device(
            comm, allow_shared_device=bool(
                getattr(args, "allow_shared_device", False))),
    )
    modules = _collective_guard(comm, "import_pyquda", _load_pyquda_modules)
    (pyquda, core, LatticeFermion, LatticeGauge, cb2, enum_quda,
     pyquda_mpi, pyquda_api) = modules
    _collective_guard(
        comm,
        "initialize_pyquda_mpi",
        lambda: _activate_pyquda(
            pyquda, pyquda_mpi, grid, int(device_record["device"]),
            lattice, pyquda_api,
        ),
    )
    array_backend = _load_array_backend()

    gpu = _collective_guard(
        comm, "read_gpu_info",
        lambda: _gpu_info(array_backend, int(device_record["device"])),
    )
    libquda_identity = _collective_guard(
        comm, "fingerprint_libquda",
        lambda: _verify_injected_quda(_loaded_libquda_path()),
    )
    libquda_paths = comm.allgather(libquda_identity["path"])
    if len(set(libquda_paths)) != 1:
        raise BenchmarkFailure(f"ranks loaded libquda from different paths: {libquda_paths}")
    libquda_sizes = comm.allgather(libquda_identity["size_bytes"])
    if len(set(libquda_sizes)) != 1:
        raise BenchmarkFailure(f"ranks loaded different libquda sizes: {libquda_sizes}")
    libquda_sha256 = _broadcast_root_result(
        comm, "hash_libquda", lambda: _sha256_file(libquda_identity["path"]),
    )
    libquda = {**libquda_identity, "sha256": libquda_sha256}
    metadata = _collective_guard(
        comm, "read_lime_metadata",
        lambda: read_lime_metadata(args.gauge),
    )
    if metadata.lattice_xyzt != lattice:
        raise BenchmarkFailure(
            f"LIME lattice {metadata.lattice_xyzt} does not match --lat {lattice}"
        )
    mass, mass_source, csw, csw_source = _resolve_mass_and_csw(
        args.mass, args.csw, metadata,
    )
    config = _config_payload(
        args, metadata, mpi_size, mass, mass_source, csw, csw_source,
    )
    configs = comm.allgather(config)
    if any(item != configs[0] for item in configs[1:]):
        raise BenchmarkFailure("rank configurations differ")

    # ---- stout provenance --------------------------------------------------
    stout_dir_ignore = int(args.stout_dir_ignore)
    if stout_dir_ignore < 0 or stout_dir_ignore > 3:
        stout_dir_ignore = 4
    stout_record: dict[str, Any] = {
        "nstep": int(args.stout_steps),
        "rho": float(args.stout_rho),
        "dir_ignore": stout_dir_ignore,
        "dir_ignore_requested": int(args.stout_dir_ignore),
        "staple_convention": "quda",
        "implementation": None,
        "applied": False,
        "already_applied": bool(args.stout_already_applied),
        "policy": (
            "PyQCU-applied (same-gauge protocol): the gauge is smeared once by "
            "pyqcu.kupl.qcu.stout_smear on rank-local QDP slabs and the smeared "
            "field feeds QUDA's Clover setup, so both backends solve the "
            "identical smeared gauge"
            if int(args.stout_steps) > 0 and not args.stout_already_applied
            else "input file already smeared"
            if args.stout_already_applied else "unsmeared baseline"
        ),
    }
    if args.stout_already_applied:
        if int(args.stout_steps) <= 0:
            raise BenchmarkFailure(
                "--stout-already-applied records provenance for a pre-smeared "
                "gauge and therefore requires --stout-steps > 0")
        stout_record.update({
            "applied": True, "implementation": "external (pre-smeared input)",
        })
    elif int(args.stout_steps) > 0:
        stout_record.update({
            "applied": True,
            "implementation": "pyqcu.kupl.qcu.stout_smear",
        })

    # The file is hashed once on rank 0, outside all timed phases.
    gauge_sha256 = _broadcast_root_result(
        comm, "hash_lime_gauge", lambda: _sha256_file(metadata.path),
    )
    local_rhs, source_metadata = _collective_guard(
        comm,
        "prepare_global_rhs",
        lambda: _distribute_global_rhs(
            comm, lattice, grid, coord, args.source, args.seed, args.dtype,
        ),
    )
    stout_details: dict[str, Any] = {}

    def build_fields_with_stout() -> tuple[Any, Any, dict[str, Any]]:
        if stout_record["applied"] and not stout_record["already_applied"]:
            local_qdp = read_lime_local_gauge(metadata, grid, coord)
            smeared, details = stout_smear_qdp(
                local_qdp,
                int(stout_record["nstep"]),
                float(stout_record["rho"]),
                int(stout_record["dir_ignore"]),
            )
            stout_details.update(details)
            del local_qdp
            gauge_field = smeared
        else:
            gauge_field = None
        return _build_fields(
            metadata, local_rhs, grid, coord,
            LatticeGauge, LatticeFermion, cb2, core,
            gauge_field,
        )

    gauge, rhs, layout = _collective_guard(
        comm, "build_local_fields", build_fields_with_stout,
    )
    if stout_details:
        # The library identity must agree across ranks: a stale libqcu.so on one
        # node would silently smear with the pre-fix kernel.
        lib_hashes = comm.allgather(stout_details.get("library_sha256"))
        unique_hashes = {item for item in lib_hashes if item is not None}
        if len(unique_hashes) > 1:
            raise BenchmarkFailure(
                f"ranks smeared with different libqcu.so: {sorted(unique_hashes)}")
        unitarities = comm.allgather(stout_details.get("unitarity"))
        stout_record = dict(stout_record)
        stout_record.update(stout_details)
        stout_record["library_sha256_all_ranks"] = lib_hashes
        stout_record["unitarity_max_rank"] = max(
            float(item) for item in unitarities if item is not None)
    del local_rhs
    dirac, parameter_contract = _collective_guard(
        comm,
        "construct_clover_bicgstab",
        lambda: _build_dirac(
            core, enum_quda, _local_lattice(lattice, grid),
            mass, csw, args.tol, args.max_iter, args.dtype, args.solver,
            args.levels, args.nvec, args.mg_block, lattice,
            args.nu_pre, args.nu_post, args.smoother,
            args.coarse_solver_maxiter, args.no_mma,
        ),
    )
    if bool(getattr(args, "trace_residual", False)):
        # QUDA prints one ``BiCGstab: k iterations, ... |r|/|b| = ...`` line per
        # iteration only at QUDA_VERBOSE (lib/solver.cpp:PrintStats).  Applied
        # after _build_dirac so the parameter-contract assertions there (which
        # compare against the defaults PyQuda installed) stay untouched.
        verbosity_enum = enum_quda.get("QudaVerbosity")
        if verbosity_enum is None:
            try:
                from pyquda.enum_quda import QudaVerbosity as verbosity_enum
            except ImportError as exc:
                raise BenchmarkFailure(
                    "pyquda has no QudaVerbosity enum; --trace-residual "
                    "cannot raise QUDA's solver verbosity") from exc
        dirac.invert_param.verbosity = verbosity_enum.QUDA_VERBOSE
        dirac.invert_param.verbosity_precondition = verbosity_enum.QUDA_VERBOSE
        parameter_contract = dict(parameter_contract)
        parameter_contract["trace_verbosity"] = "QUDA_VERBOSE"

    _, setup_seconds = _collective_guard(
        comm,
        "gauge_load_setup",
        lambda: _timed_gpu_operation(
            comm, array_backend, lambda: dirac.loadGauge(gauge)),
    )

    last_solution: Any | None = None
    warmups: list[dict[str, Any]] = []
    for _ in range(int(args.warmups)):
        def warmup_once() -> dict[str, Any]:
            solution, seconds = _timed_gpu_operation(
                comm, array_backend, lambda: dirac.invert(rhs))
            del solution
            return _solve_record(
                dirac.invert_param, seconds,
                enum_quda["QudaMassNormalization"].QUDA_KAPPA_NORMALIZATION)

        warmups.append(_collective_guard(comm, "warmup_solve", warmup_once))

    steady: list[dict[str, Any]] = []
    residual_trace: list[dict[str, Any]] = []
    for repeat_index in range(int(args.repeats)):
        def steady_once() -> dict[str, Any]:
            nonlocal last_solution
            solution, seconds = _timed_gpu_operation(
                comm, array_backend, lambda: dirac.invert(rhs))
            last_solution = solution
            return _solve_record(
                dirac.invert_param, seconds,
                enum_quda["QudaMassNormalization"].QUDA_KAPPA_NORMALIZATION)

        if bool(getattr(args, "trace_residual", False)):
            with _Tee(sys.stdout) as tee:
                record = _collective_guard(
                    comm, "steady_solve", steady_once)
            trace = _parse_quda_residual_trace(tee.captured)
            for item in trace:
                item["repeat"] = repeat_index
            residual_trace.extend(trace)
            record = dict(record)
            record["residual_trace_points"] = len(trace)
            steady.append(record)
        else:
            steady.append(_collective_guard(
                comm, "steady_solve", steady_once))

    solution_output: dict[str, Any] | None = None
    if args.solution_output:
        if last_solution is None:
            raise BenchmarkFailure("steady solve did not produce a solution")
        local_solution = _collective_guard(
            comm, "lexicographic_solution",
            lambda: _local_solution_canonical(last_solution),
        )
        rank_solutions = comm.gather(local_solution, root=0)
        solution_output = _broadcast_root_result(
            comm, "write_canonical_solution",
            lambda: _write_canonical_solution(
                args.solution_output, rank_solutions, lattice, grid),
        )
        del local_solution, rank_solutions
    del last_solution

    local_record = {
        "rank": rank,
        "coord_xyzt": list(coord),
        "process_grid_xyzt": list(grid),
        "local_lattice_xyzt": list(_local_lattice(lattice, grid)),
        "host": platform.node(),
        "device_selection": device_record,
        "array_backend": {
            "name": _array_backend_name(),
            "target": _array_backend_target(pyquda),
            "enable_p2p": _quda_enable_p2p(),
        },
        "gpu": gpu,
        "libquda": libquda,
        "layout": layout,
        "parameter_contract": parameter_contract,
        "gauge_load_setup_seconds": float(setup_seconds),
        "solution_output": solution_output,
        "stout": stout_record,
        "residual_trace": residual_trace if bool(
            getattr(args, "trace_residual", False)) else None,
        "warmups": warmups,
        "steady": steady,
    }
    rank_records = comm.gather(local_record, root=0)

    def finalize_root() -> tuple[int, dict[str, Any]]:
        records = [dict(item) for item in rank_records if item is not None]
        if len(records) != mpi_size:
            raise BenchmarkFailure(
                f"received {len(records)} rank records, expected {mpi_size}"
            )
        hashes = {record["libquda"]["sha256"] for record in records}
        if len(hashes) != 1:
            raise BenchmarkFailure(f"ranks loaded different libquda SHA256 values: {hashes}")
        fingerprints = _rank_json_fingerprint(records)
        if any(item != fingerprints[0] for item in fingerprints[1:]):
            raise BenchmarkFailure("rank parameter/layout contracts differ")
        phases, residual_errors = _summarize_phases(records, float(args.tol))
        status = "PASS" if not residual_errors else "FAIL"
        report = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "errors": residual_errors,
            "config": config,
            "input": {
                "lime": _metadata_json(metadata),
                "lime_sha256": gauge_sha256,
                "source": source_metadata,
            },
            "environment": {
                "python": sys.version,
                "pyquda_module": str(getattr(pyquda, "__file__", None)),
                "quda_install": os.environ.get("QUDA_INSTALL"),
                "quda_build_dir": os.environ.get("QUDA_BUILD_DIR"),
                "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
            "libquda": {
                "path": records[0]["libquda"]["path"],
                "sha256": records[0]["libquda"]["sha256"],
                "size_bytes": records[0]["libquda"]["size_bytes"],
            },
            "solution": records[0].get("solution_output"),
            "mpi": {
                "rank_count": mpi_size,
                "process_grid_xyzt": list(grid),
                "ranks": records,
            },
            "phases": phases,
            "solver": {
                "implementation": (
                    f"{pyquda_api}.core.getDslash -> Dirac.invert"),
                "inverter": records[0]["parameter_contract"][
                    "inverter_type"],
                "true_res_source": "QudaInvertParam.true_res (compute_true_res=1)",
                "true_res_tolerance": float(args.tol),
                "operator": (
                    "Clover Wilson, QUDA_DIRECT_PC_SOLVE (even-odd "
                    "preconditioned Schur complement); QUDA solves the "
                    "odd-parity Schur system (D_oo - D_oe D_ee^-1 D_eo)"),
            },
            "stout": records[0]["stout"],
            "residual_trace": (records[0]["residual_trace"]
                               if bool(getattr(args, "trace_residual", False))
                               else None),
            "fairness": {
                "same_lime_sha256": True,
                "same_rhs_sha256": True,
                "same_libquda_sha256": True,
                "same_mass_csw_and_normalization": True,
                "all_reported_solves_converged": not residual_errors,
            },
        }
        _write_report(args.report, report)
        return (0 if status == "PASS" else 1), report

    payload: dict[str, Any] | None
    if rank == 0:
        try:
            status, report = finalize_root()
            payload = {"ok": True, "status": status, "report": report}
        except Exception:
            payload = {"ok": False, "error": traceback.format_exc()}
    else:
        payload = None
    shared = comm.bcast(payload, root=0)
    if not shared["ok"]:
        raise BenchmarkFailure(f"rank 0 finalization failed:\n{shared['error']}")
    if rank == 0 and args.report != "-":
        print(json.dumps(_json_safe(shared["report"]), ensure_ascii=False))
    elif rank != 0:
        print(json.dumps({
            "rank": rank,
            "status": shared["report"]["status"],
            "grid": list(grid),
            "local_shape_xyzt": list(_local_lattice(lattice, grid)),
        }))
    return int(shared["status"]), dict(shared["report"])


def _failure_report(
    args: argparse.Namespace,
    errors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "FAIL",
        "errors": list(errors),
        "config": {
            "gauge": str(Path(args.gauge).expanduser()),
            "global_lattice_xyzt": list(args.lat),
            "process_grid_xyzt": list(args.grid),
            "mass": args.mass,
            "csw": args.csw,
            "tol": args.tol,
            "max_iter": args.max_iter,
            "warmups": args.warmups,
            "repeats": args.repeats,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        from mpi4py import MPI
    except ImportError as exc:
        print(f"ERROR: mpi4py is required to launch this benchmark: {exc}", file=sys.stderr)
        return 1

    comm = MPI.COMM_WORLD
    try:
        status, _ = _run_benchmark(args, comm)
        return status
    except KeyboardInterrupt:
        print(f"ERROR: interrupted on rank {comm.Get_rank()}", file=sys.stderr)
        return 130
    except Exception as exc:
        local_error = {
            "rank": int(comm.Get_rank()),
            "stage": "main",
            "error": traceback.format_exc(),
        }
        try:
            gathered = comm.allgather(local_error)
        except Exception:
            gathered = [local_error]
        if isinstance(exc, BenchmarkFailure) and exc.errors:
            gathered = list(exc.errors)
        if comm.Get_rank() == 0:
            print(f"ERROR: {exc}", file=sys.stderr)
            try:
                _write_report(args.report, _failure_report(args, gathered))
            except Exception as report_error:
                print(f"ERROR: cannot write failure report: {report_error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
