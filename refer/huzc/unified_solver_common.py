#!/usr/bin/env python3
"""Shared unified input/output contract for quda_bicg.py / qcu_bicg.py / qcu_mg.py.

Unified input format
--------------------
* ``--gauge``: LIME/QIO gauge file (same as ``refer/huzc/quda_mg.py`` and the
  Kunshan production benchmarks), or a NumPy/HDF5 gauge array with layout auto
  detected:
  - PyQUDA/QUDA parity layout ``[dir, parity, t, z, y, x/2, color, color]``
    (the native PyQUDA layout used by ``quda_mg.py``), or
  - PyQCU canonical ``[color, color, dir, x, y, z, t]``.
  Array gauges are converted to canonical/QDP and materialized as a temporary
  LIME so both PyQUDA and PyQCU can read exactly the same gauge.
* ``--source`` (optional): NumPy/HDF5 fermion array.  Unified preferred layout
  is the PyQUDA/QUDA parity layout ``[parity, t, z, y, x/2, spin, color]``
  (same array shape PyQUDA fields expose in ``quda_mg.py``); PyQCU canonical
  ``[spin, color, x, y, z, t]`` is also auto-detected.  If ``--source`` is
  omitted, a deterministic point/wall/random source is generated from
  ``--source-type``/``--source-coord``/``--seed``.
* common physics/protocol flags: ``--lat``, ``--grid``/``--grid-size``,
  ``--mass``, ``--csw``, ``--t-boundary``, ``--dtype``, ``--tol``,
  ``--max-iter``, ``--warmup``, ``--repeat``, ``--seed``.

Unified output format
---------------------
All three programs write the same JSON report schema
(``schema_version = "pyqcu.unified_solver.v1"``) and the same canonical
solution converted to ``--output-layout`` (default ``quda`` =
``[parity, t, z, y, x/2, spin, color]``; ``canonical`` =
``[spin, color, x, y, z, t]``).  Files may be ``.npy`` (preferred, no h5py
needed) or ``.h5`` (dataset ``data`` with layout attributes).

PyQCU dimension conversion
--------------------------
The canonical PyQCU layout is ``[spin, color, x, y, z, t]`` and gauge
``[color, color, dir, x, y, z, t]`` (xyzt ascending, no parity axis).  PyQUDA
uses tzyx descending with the **x** axis checkerboard-split into
``[parity, t, z, y, x/2, ...]``.  The helpers below implement the exact
mapping used by ``pyqcu/testing/pyquda/common.py``; QCU drivers call them to
accept/emit PyQUDA-compatible (quda_mg.py-compatible) arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "pyqcu.unified_solver.v1"
CANONICAL_FERMION_LAYOUT = "[spin,color,x,y,z,t]"
QUDA_FERMION_LAYOUT = "[parity,t,z,y,x/2,spin,color]"
CANONICAL_GAUGE_LAYOUT = "[color,color,dir,x,y,z,t]"
QUDA_GAUGE_LAYOUT = "[dir,parity,t,z,y,x/2,color,color]"


# ---------------------------------------------------------------------------
# PyQCU canonical <-> PyQUDA/QUDA parity layout conversions
# ---------------------------------------------------------------------------
def evenodd_split_x(array: np.ndarray, lattice: Sequence[int], x_axis: int) -> np.ndarray:
    """Split the x axis by checkerboard parity: [..., T,Z,Y,X, ...] ->
    [..., parity, T,Z,Y,X/2, ...].  parity=0 is (x+y+z+t)%2==0, matching
    PyQUDA/QUDA.  Vectorized equivalent of pyqcu/testing/pyquda/common.py."""
    lx, ly, lz, lt = (int(v) for v in lattice)
    t_axis = x_axis - 3
    pref = array.shape[:t_axis]
    suffix = array.shape[x_axis + 1:]
    sl = (slice(None),) * t_axis
    suf_sl = (slice(None),) * len(suffix)
    even = array[sl + (slice(None), slice(None), slice(None), slice(0, None, 2)) + suf_sl]
    odd = array[sl + (slice(None), slice(None), slice(None), slice(1, None, 2)) + suf_sl]
    t = np.arange(lt)[:, None, None]
    z = np.arange(lz)[None, :, None]
    y = np.arange(ly)[None, None, :]
    positive = ((t + z + y) % 2 == 0)
    mask = positive.reshape((1,) * len(pref) + (lt, lz, ly, 1) + (1,) * len(suffix))
    q0 = np.where(mask, even, odd)
    q1 = np.where(mask, odd, even)
    return np.stack((q0, q1), axis=len(pref))


def evenodd_merge_x(array: np.ndarray, lattice: Sequence[int], x_axis: int) -> np.ndarray:
    """Inverse of evenodd_split_x: [..., parity,T,Z,Y,X/2, ...] ->
    [..., T,Z,Y,X, ...].  ``x_axis`` is the X axis index in the merged output."""
    lx, ly, lz, lt = (int(v) for v in lattice)
    t_axis = x_axis - 3
    pref = array.shape[:t_axis]
    suffix = array.shape[t_axis + 5:]
    sl = (slice(None),) * t_axis
    suf_sl = (slice(None),) * len(suffix)
    q0 = array[sl + (0, slice(None), slice(None), slice(None), slice(None)) + suf_sl]
    q1 = array[sl + (1, slice(None), slice(None), slice(None), slice(None)) + suf_sl]
    t = np.arange(lt)[:, None, None]
    z = np.arange(lz)[None, :, None]
    y = np.arange(ly)[None, None, :]
    positive = ((t + z + y) % 2 == 0)
    mask = positive.reshape((1,) * len(pref) + (lt, lz, ly, 1) + (1,) * len(suffix))
    even = np.where(mask, q0, q1)
    odd = np.where(mask, q1, q0)
    stacked = np.stack((even, odd), axis=len(pref) + 4)
    shape = pref + (lt, lz, ly, lx) + suffix
    return stacked.reshape(shape)


def pyqcu_gauge_to_quda(gauge_canonical: np.ndarray, lattice: Sequence[int]) -> np.ndarray:
    """PyQCU [3,3,4,X,Y,Z,T] -> PyQUDA [4,2,T,Z,Y,X/2,3,3]."""
    u = np.ascontiguousarray(np.transpose(gauge_canonical, (2, 6, 5, 4, 3, 0, 1)))
    return evenodd_split_x(u, lattice, x_axis=4)


def quda_gauge_to_pyqcu(gauge_quda: np.ndarray, lattice: Sequence[int]) -> np.ndarray:
    """PyQUDA [4,2,T,Z,Y,X/2,3,3] -> PyQCU [3,3,4,X,Y,Z,T]."""
    u = evenodd_merge_x(gauge_quda, lattice, x_axis=4)
    return np.ascontiguousarray(np.transpose(u, (5, 6, 0, 4, 3, 2, 1)))


def pyqcu_fermion_to_quda(fermion_canonical: np.ndarray, lattice: Sequence[int]) -> np.ndarray:
    """PyQCU [4,3,X,Y,Z,T] -> PyQUDA [2,T,Z,Y,X/2,4,3]."""
    b = np.ascontiguousarray(np.transpose(fermion_canonical, (5, 4, 3, 2, 0, 1)))
    return evenodd_split_x(b, lattice, x_axis=3)


def quda_fermion_to_pyqcu(fermion_quda: np.ndarray, lattice: Sequence[int]) -> np.ndarray:
    """PyQUDA [2,T,Z,Y,X/2,4,3] -> PyQCU [4,3,X,Y,Z,T]."""
    b = evenodd_merge_x(fermion_quda, lattice, x_axis=3)
    return np.ascontiguousarray(np.transpose(b, (4, 5, 3, 2, 1, 0)))


# Aliases used by QCU scripts/diagnostics.
quda_to_canonical_gauge = quda_gauge_to_pyqcu
canonical_to_quda_gauge = pyqcu_gauge_to_quda
quda_to_canonical_fermion = quda_fermion_to_pyqcu
canonical_to_quda_fermion = pyqcu_fermion_to_quda


# ---------------------------------------------------------------------------
# Small file / metadata helpers
# ---------------------------------------------------------------------------
def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def values_equal_layout(layout: str, kind: str) -> str:
    if kind == "fermion":
        return QUDA_FERMION_LAYOUT if layout == "quda" else CANONICAL_FERMION_LAYOUT
    return QUDA_GAUGE_LAYOUT if layout == "quda" else CANONICAL_GAUGE_LAYOUT


def read_lime_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Minimal LIME metadata reader (dims/csw/reference_mass)."""
    path = Path(path).expanduser()
    records: dict[str, tuple[int, int]] = {}
    with path.open("rb") as handle:
        while True:
            magic = handle.read(4)
            if not magic or magic == b"\n":
                break
            if magic != b"\x45\x67\x89\xab":
                raise ValueError(f"not a LIME file: {path}")
            handle.read(4)
            length = struct.unpack(">Q", handle.read(8))[0]
            name = handle.read(128).split(b"\0", 1)[0].decode("utf-8")
            offset = handle.tell()
            records[name] = (offset, length)
            handle.seek(offset + ((length + 7) // 8) * 8)
    if "scidac-private-file-xml" not in records and "scidac-file-xml" not in records:
        raise ValueError(f"LIME file has no SciDAC file metadata: {path}")
    file_name = ("scidac-private-file-xml"
                 if "scidac-private-file-xml" in records else "scidac-file-xml")
    with path.open("rb") as handle:
        handle.seek(records[file_name][0])
        root = ET.fromstring(handle.read(records[file_name][1]).rstrip(b"\0").decode("utf-8"))
    dims = tuple(int(v) for v in (root.findtext("dims") or "").split())
    if len(dims) != 4:
        raise ValueError(f"invalid LIME dims in {path}: {dims}")
    meta: dict[str, Any] = {"lattice_xyzt": dims, "file": str(path)}
    rec_name = ("scidac-record-xml" if "scidac-record-xml" in records
                else "scidac-private-record-xml" if "scidac-private-record-xml" in records
                else None)
    if rec_name is not None:
        with path.open("rb") as handle:
            handle.seek(records[rec_name][0])
            rroot = ET.fromstring(handle.read(records[rec_name][1]).rstrip(b"\0").decode("utf-8"))
        coeff = rroot.find(".//clovCoeff")
        if coeff is not None and coeff.text:
            meta["csw"] = float(coeff.text)
        mass = rroot.find(".//Mass")
        if mass is not None and mass.text:
            meta["reference_mass"] = float(mass.text)
    return meta


def load_optional_lime_module():
    """Load pyqcu/testing/simple/_lime.py directly without importing torch."""
    import importlib.util
    repo = Path(__file__).resolve().parents[2]
    lime_path = repo / "pyqcu" / "testing" / "simple" / "_lime.py"
    spec = importlib.util.spec_from_file_location("_pq_unified_lime", lime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load LIME helper: {lime_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_array(path: str | os.PathLike[str]) -> np.ndarray:
    path = Path(path).expanduser()
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as handle:
            key = "data" if "data" in handle else next(iter(handle.keys()))
            return np.asarray(handle[key])
    raise ValueError(f"unsupported array file (use .npy or .h5): {path}")


def write_array(path: Path, array: np.ndarray, *, layout: str, kind: str,
                attrs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    os.close(fd)
    try:
        if path.suffix.lower() == ".npy":
            with open(temp_name, "wb") as handle:
                np.save(handle, array, allow_pickle=False)
        elif path.suffix.lower() in (".h5", ".hdf5"):
            import h5py
            with h5py.File(temp_name, "w") as handle:
                handle.create_dataset("data", data=array)
                handle.attrs["layout"] = values_equal_layout(layout, kind)
                handle.attrs["schema_version"] = SCHEMA_VERSION
                if attrs:
                    for key, value in attrs.items():
                        if value is not None:
                            handle.attrs[str(key)] = value
        else:
            raise ValueError(f"output solution must be .npy or .h5: {path}")
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return {
        "path": str(path),
        "format": path.suffix.lower().lstrip("."),
        "layout": values_equal_layout(layout, kind),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _materialize_canonical_source(path: Path, canonical: np.ndarray) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    os.close(fd)
    try:
        with open(temp_name, "wb") as handle:
            np.save(handle, canonical, allow_pickle=False)
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return {
        "path": str(path),
        "format": "npy",
        "layout": CANONICAL_FERMION_LAYOUT,
        "shape": list(canonical.shape),
        "dtype": str(canonical.dtype),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def _materialize_lime(path: Path, canonical_gauge: np.ndarray,
                      lattice: Sequence[int], mass: float, csw: float) -> dict[str, Any]:
    lime = load_optional_lime_module()
    # QDP layout expected by write_lime_gauge: [dir,t,z,y,x,color,color].
    qdp = np.ascontiguousarray(np.transpose(canonical_gauge, (2, 6, 5, 4, 3, 0, 1)))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    os.close(fd)
    try:
        os.unlink(temp_name)
        lime.write_lime_gauge(temp_name, qdp, metadata={
            "csw": float(csw), "reference_mass": float(mass)})
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return {
        "path": str(path),
        "format": "lime",
        "layout": CANONICAL_GAUGE_LAYOUT,
        "shape": list(canonical_gauge.shape),
        "sha256": sha256_file(path),
    }


def detect_gauge_array_layout(array: np.ndarray, lattice: Sequence[int]) -> tuple[np.ndarray, str]:
    """Return canonical PyQCU [3,3,4,X,Y,Z,T] gauge and source layout name."""
    lx, ly, lz, lt = (int(v) for v in lattice)
    if array.shape == (3, 3, 4, lx, ly, lz, lt):
        return np.ascontiguousarray(array), "canonical"
    if array.shape == (4, 2, lt, lz, ly, lx // 2, 3, 3):
        return quda_gauge_to_pyqcu(np.asarray(array), lattice), "quda"
    raise ValueError(
        f"gauge array shape {array.shape} matches neither PyQCU canonical "
        f"(3,3,4,{lx},{ly},{lz},{lt}) nor PyQUDA/QUDA (4,2,{lt},{lz},{ly},{lx//2},3,3)")


def detect_fermion_array_layout(array: np.ndarray, lattice: Sequence[int],
                                expected: str = "auto") -> tuple[np.ndarray, str, bool]:
    """Return canonical [4,3,X,Y,Z,T] fermion and (layout, converted)."""
    lx, ly, lz, lt = (int(v) for v in lattice)
    canonical_shape = (4, 3, lx, ly, lz, lt)
    quda_shape = (2, lt, lz, ly, lx // 2, 4, 3)
    if expected == "quda":
        if array.shape != quda_shape:
            raise ValueError(f"expected QUDA layout shape {quda_shape}, got {array.shape}")
        return quda_fermion_to_pyqcu(np.asarray(array), lattice), "quda", True
    if expected == "canonical":
        if array.shape != canonical_shape:
            raise ValueError(f"expected canonical shape {canonical_shape}, got {array.shape}")
        return np.ascontiguousarray(array), "canonical", False
    if array.shape == quda_shape:
        return quda_fermion_to_pyqcu(np.asarray(array), lattice), "quda", True
    if array.shape == canonical_shape:
        return np.ascontiguousarray(array), "canonical", False
    raise ValueError(
        f"source array shape {array.shape} matches neither PyQUDA/QUDA "
        f"{quda_shape} nor canonical {canonical_shape}")


def make_source_canonical(lattice: Sequence[int], *, source_type: str,
                          coord: Sequence[int], seed: int,
                          dtype: np.dtype = np.dtype(np.complex128)) -> np.ndarray:
    lx, ly, lz, lt = (int(v) for v in lattice)
    array = np.zeros((4, 3, lx, ly, lz, lt), dtype=dtype)
    x, y, z, t = (int(v) for v in coord)
    if source_type == "point":
        array[:, :, x % lx, y % ly, z % lz, t % lt] = 1.0
    elif source_type == "wall":
        array[:, :, :, :, :, t % lt] = 1.0
    elif source_type == "random":
        rng = np.random.default_rng(int(seed))
        real = rng.standard_normal(array.shape)
        imag = rng.standard_normal(array.shape)
        array = (real + 1j * imag).astype(dtype)
    else:
        raise ValueError(f"unsupported source type: {source_type}")
    return array


def _env_mpi_rank_size() -> tuple[int, int] | None:
    for rank_name, size_name in (
            ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),
            ("PMI_RANK", "PMI_SIZE"),
            ("PMIX_RANK", "PMIX_SIZE"),
            ("SLURM_PROCID", "SLURM_NTASKS")):
        if rank_name in os.environ and size_name in os.environ:
            try:
                return int(os.environ[rank_name]), int(os.environ[size_name])
            except ValueError:
                pass
    return None


def mpi_rank_size() -> tuple[int, int]:
    env = _env_mpi_rank_size()
    if env is not None:
        return env
    if not any(name in os.environ for name in (
            "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "SLURM_NTASKS")):
        # Plain single-process invocation (e.g. --help/--dry-run on login node):
        # do not import mpi4py, which would initialize UCX and print warnings.
        return 0, 1
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        return int(comm.Get_rank()), int(comm.Get_size())
    except Exception:
        return 0, 1


def mpi_barrier() -> None:
    env = _env_mpi_rank_size()
    if env is None or env[1] <= 1:
        return
    try:
        from mpi4py import MPI
        MPI.COMM_WORLD.Barrier()
    except Exception:
        pass


def default_grid(lattice: Sequence[int], mpi_size: int) -> list[int]:
    if mpi_size <= 1:
        return [1, 1, 1, 1]
    if lattice[3] % mpi_size == 0:
        return [1, 1, 1, mpi_size]
    if lattice[0] % mpi_size == 0:
        return [mpi_size, 1, 1, 1]
    raise ValueError(f"cannot infer a default grid for lattice {tuple(lattice)} with {mpi_size} ranks")


def resolve_lattice(value: Sequence[int] | None, metadata: Mapping[str, Any] | None,
                    source_path: str | None = None) -> list[int]:
    if value is not None:
        return [int(v) for v in value]
    if metadata and metadata.get("lattice_xyzt"):
        return [int(v) for v in metadata["lattice_xyzt"]]
    if source_path:
        array = load_array(source_path)
        if array.ndim == 6 and array.shape[:2] == (4, 3):
            return list(reversed(array.shape[2:]))  # x,y,z,t from canonical axes
    raise ValueError("--lat is required (could not infer from LIME or source metadata)")


def resolve_grid(value: Sequence[int] | None, lattice: Sequence[int], mpi_size: int) -> list[int]:
    grid = [int(v) for v in value] if value is not None else default_grid(lattice, mpi_size)
    if grid[0] * grid[1] * grid[2] * grid[3] != mpi_size:
        raise ValueError(f"--grid {grid} product does not equal MPI size {mpi_size}")
    for axis in range(4):
        if lattice[axis] % grid[axis] != 0:
            raise ValueError(f"--grid {grid} does not divide lattice {tuple(lattice)}")
    return grid


def prepare_unified_run(args: argparse.Namespace, program: str) -> dict[str, Any]:
    """Resolve unified inputs, materialize canonical shared files, return state.

    Must be called by every MPI rank.  Rank 0 writes temporary canonical files
    and all ranks synchronize before returning paths.
    """
    rank, size = mpi_rank_size()
    gauge = Path(args.gauge).expanduser().resolve()
    if not gauge.is_file():
        raise FileNotFoundError(f"gauge not found: {gauge}")
    metadata: dict[str, Any] = {}
    gauge_array_info = None
    temp_gauge_path = None
    if gauge.suffix.lower() == ".lime" or gauge.suffix.lower() in (".h5", ".hdf5", ".npy"):
        if gauge.suffix.lower() == ".lime":
            metadata = read_lime_metadata(gauge)
        else:
            metadata = {}
        # For non-LIME arrays, lattice is required or inferred from array shape later.
        if gauge.suffix.lower() != ".lime" and args.lat is None:
            if rank == 0:
                arr_shape = tuple(int(v) for v in load_array(gauge).shape)
                if len(arr_shape) == 8 and arr_shape[0] == 4 and arr_shape[1] == 2 and arr_shape[-2:] == (3, 3):
                    # PyQUDA/QUDA gauge [dir,parity,t,z,y,x/2,color,color]
                    metadata["lattice_xyzt"] = (
                        2 * arr_shape[5], arr_shape[4], arr_shape[3], arr_shape[2])
                elif len(arr_shape) == 7 and arr_shape[:3] == (3, 3, 4):
                    metadata["lattice_xyzt"] = tuple(arr_shape[3:])
                else:
                    raise ValueError(
                        f"cannot infer lattice from gauge array shape {arr_shape}; pass --lat")
            if size > 1:
                from mpi4py import MPI
                metadata = MPI.COMM_WORLD.bcast(metadata, root=0)
    else:
        raise ValueError(f"unsupported gauge format: {gauge} (use LIME or .npy/.h5)")

    # source path may determine lattice if gauge metadata lacks it
    source_arg = args.source
    if source_arg and args.lat is None and not metadata.get("lattice_xyzt"):
        if rank == 0:
            arr = load_array(source_arg)
            if arr.ndim == 6 and arr.shape[:2] == (4, 3):
                metadata["lattice_xyzt"] = tuple(int(v) for v in arr.shape[2:])
            elif arr.ndim == 6 and arr.shape[0] == 2 and arr.shape[-2:] == (4, 3):
                # PyQUDA fermion [parity,Lt,Lz,Ly,Lx/2,spin,color]
                metadata["lattice_xyzt"] = (
                    2 * int(arr.shape[4]), int(arr.shape[3]),
                    int(arr.shape[2]), int(arr.shape[1]))
        if size > 1:
            from mpi4py import MPI
            metadata = MPI.COMM_WORLD.bcast(metadata, root=0)

    lattice = resolve_lattice(args.lat, metadata, source_arg)
    grid = resolve_grid(args.grid, lattice, size)
    mass = args.mass
    if mass is None:
        mass = metadata.get("reference_mass")
    if mass is None:
        raise ValueError("--mass is required when gauge/source metadata has no Mass")
    mass = float(mass)
    csw = args.csw
    if csw is None:
        csw = metadata.get("csw", 1.0)
    csw = float(csw)
    if args.t_boundary not in (1, -1):
        raise ValueError("--t-boundary must be +1 or -1")
    tol = float(args.tol)
    dtype_name = args.dtype
    numpy_dtype = np.dtype(np.complex64 if dtype_name == "c64" else np.complex128)
    kappa = 1.0 / (2.0 * mass + 8.0)

    out_dir = Path(args.out_dir).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else out_dir / "work"
    output_path = Path(args.output).expanduser().resolve() if args.output else out_dir / "solution.npy"
    report_path = Path(args.report).expanduser().resolve() if args.report else out_dir / "report.json"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

    # canonical gauge: pass LIME through; convert array -> canonical -> temp LIME.
    canonical_gauge_path = gauge
    if gauge.suffix.lower() != ".lime":
        if rank == 0:
            gauge_arr = load_array(gauge)
            canon_gauge, g_layout = detect_gauge_array_layout(gauge_arr, lattice)
            temp_gauge_path = work_dir / "gauge_canonical_from_unified.lime"
            gauge_array_info = _materialize_lime(
                temp_gauge_path, canon_gauge, lattice, mass, csw)
            gauge_array_info["input_layout"] = g_layout
            gauge_array_info["converted_from_quda"] = bool(g_layout == "quda")
            gauge_array_info["input_path"] = str(gauge)
        if size > 1:
            from mpi4py import MPI
            gauge_array_info = MPI.COMM_WORLD.bcast(gauge_array_info, root=0)
        canonical_gauge_path = Path(gauge_array_info["path"])
    else:
        # LIME contains no parity/layout axis; both backends read the same file.
        gauge_array_info = {
            "path": str(gauge),
            "format": "lime",
            "layout": "LIME/QIO",
            "input_layout": "lime",
            "converted_from_quda": False,
        }

    source_info: dict[str, Any] = {}
    canonical_source_path = None
    if source_arg:
        source_path = Path(source_arg).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"source not found: {source_path}")
        if rank == 0:
            source_arr = load_array(source_path)
            canonical_source, src_layout, converted = detect_fermion_array_layout(
                np.asarray(source_arr), lattice, getattr(args, "source_layout", "auto"))
            canonical_source = np.ascontiguousarray(canonical_source, dtype=numpy_dtype)
            temp_source = work_dir / "source_canonical_from_unified.npy"
            source_info = _materialize_canonical_source(temp_source, canonical_source)
            source_info.update({
                "kind": "file",
                "input_path": str(source_path),
                "input_layout": src_layout,
                "converted_to_canonical": converted,
                "input_shape": list(np.asarray(source_arr).shape),
            })
        if size > 1:
            from mpi4py import MPI
            source_info = MPI.COMM_WORLD.bcast(source_info, root=0)
        canonical_source_path = Path(source_info["path"])
    else:
        if rank == 0:
            coord = list(args.source_coord)
            if getattr(args, "t_src", None) is not None:
                coord[3] = int(args.t_src)
            canonical_source = make_source_canonical(
                lattice, source_type=args.source_type, coord=coord,
                seed=int(args.seed), dtype=numpy_dtype)
            temp_source = work_dir / f"source_generated_{args.source_type}.npy"
            source_info = _materialize_canonical_source(temp_source, canonical_source)
            source_info.update({
                "kind": args.source_type,
                "input_layout": "canonical(generated)",
                "converted_to_canonical": False,
                "source_coord": [int(v) for v in coord],
            })
        if size > 1:
            from mpi4py import MPI
            source_info = MPI.COMM_WORLD.bcast(source_info, root=0)
        canonical_source_path = Path(source_info["path"])
    mpi_barrier()

    kwargs = {
        "program": program,
        "rank": rank,
        "size": size,
        "gauge_input": str(gauge),
        "gauge_path": str(canonical_gauge_path),
        "gauge_metadata": metadata,
        "gauge_conversion": gauge_array_info,
        "lattice": lattice,
        "grid": grid,
        "mass": mass,
        "csw": csw,
        "kappa": kappa,
        "t_boundary": int(args.t_boundary),
        "dtype": dtype_name,
        "numpy_dtype": numpy_dtype,
        "tol": tol,
        "max_iter": int(args.max_iter),
        "warmup": int(args.warmup),
        "repeat": int(args.repeat),
        "seed": int(args.seed),
        "out_dir": str(out_dir),
        "work_dir": str(work_dir),
        "output_path": str(output_path),
        "report_path": str(report_path),
        "output_layout": args.output_layout,
        "source": source_info,
        "source_path": str(canonical_source_path),
        "backend_solution_path": str(work_dir / "backend_solution_canonical.h5"),
        "backend_report_path": str(work_dir / "backend_report.json"),
        "gauge_sha256": sha256_file(canonical_gauge_path) if canonical_gauge_path.suffix == ".lime" and rank == 0 else None,
    }
    if size > 1:
        from mpi4py import MPI
        kwargs["gauge_sha256"] = MPI.COMM_WORLD.bcast(kwargs["gauge_sha256"], root=0)
    return kwargs


def write_unified_solution(state: Mapping[str, Any], canonical_solution: np.ndarray,
                           attrs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Convert canonical [4,3,X,Y,Z,T] solution to the unified output layout."""
    lattice = state["lattice"]
    layout = state["output_layout"]
    if layout == "quda":
        payload = pyqcu_fermion_to_quda(np.asarray(canonical_solution), lattice)
        converted = True
    elif layout == "canonical":
        payload = np.ascontiguousarray(canonical_solution)
        converted = False
    else:
        raise ValueError(f"unsupported --output-layout: {layout}")
    info = write_array(
        Path(state["output_path"]), payload, layout=layout, kind="fermion",
        attrs=attrs)
    info["canonical_source_converted_from_canonical"] = converted
    return info


def build_common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--gauge", required=True,
                        help="LIME/QIO gauge file or .npy/.h5 gauge array "
                             "(QUDA/PyQUDA layout auto-detected)")
    parser.add_argument("--source", default=None,
                        help="optional fermion source .npy/.h5 (unified QUDA/PyQUDA "
                             "layout preferred; canonical auto-detected)")
    parser.add_argument("--source-layout", choices=("auto", "quda", "canonical"),
                        default="auto", help="layout of --source array")
    parser.add_argument("--source-type", choices=("point", "wall", "random"),
                        default="point", help="generated source when --source omitted")
    parser.add_argument("--source-coord", nargs=4, type=int,
                        default=(0, 0, 0, 0), metavar=("X", "Y", "Z", "T"),
                        help="point/wall source coordinate (global lattice)")
    parser.add_argument("--t-src", type=int, default=None,
                        help="alias overriding source-coord[3] (quda_mg.py style)")
    parser.add_argument("--lat", nargs=4, type=int, default=None,
                        metavar=("LX", "LY", "LZ", "LT"),
                        help="global lattice dimensions (inferred from LIME if omitted)")
    parser.add_argument("--grid", "--grid-size", "-grid_size", dest="grid", nargs=4, type=int,
                        default=None, metavar=("GX", "GY", "GZ", "GT"),
                        help="4D MPI process grid (default [1,1,1,ranks] when dividing)")
    parser.add_argument("--mass", "-mq", type=float, default=None,
                        help="bare quark mass (defaults to LIME Mass metadata)")
    parser.add_argument("--csw", type=float, default=None,
                        help="Clover csw (defaults to LIME clovCoeff or 1.0)")
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1,
                        help="+1 periodic / -1 antiperiodic time boundary")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128",
                        help="field precision")
    parser.add_argument("--tol", "-precise", type=float, default=1.0e-8,
                        help="relative true-residual tolerance")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="./output")
    parser.add_argument("--work-dir", default=None,
                        help="directory for backend temp/report files (default <out-dir>/work)")
    parser.add_argument("--output", default=None,
                        help="unified solution output (.npy/.h5; default <out-dir>/solution.npy)")
    parser.add_argument("--report", default=None,
                        help="unified JSON report path (default <out-dir>/report.json)")
    parser.add_argument("--output-layout", choices=("quda", "canonical"),
                        default="quda",
                        help="unified solution layout: quda=[parity,t,z,y,x/2,spin,color] "
                             "(PyQUDA/quda_mg.py compatible) or canonical=[spin,color,x,y,z,t]")
    parser.add_argument("--dry-run", action="store_true",
                        help="resolve inputs and print the planned backend invocation without launching")
    return parser


def _safe_get(mapping: Any, *keys: str, default: Any = None) -> Any:
    current = mapping
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def write_unified_report(state: Mapping[str, Any], *, backend: str, solver: str,
                         status: str, converged: bool | None,
                         iterations: int | None,
                         iterations_per_solve: Sequence[int] | None,
                         true_residual: float | None,
                         solve_seconds: float | None,
                         solve_samples_seconds: Sequence[float] | None,
                         setup_seconds: float | None,
                         warmup_seconds: Sequence[float] | None,
                         solution_info: Mapping[str, Any] | None,
                         backend_report_path: str | None,
                         solver_parameters: Mapping[str, Any],
                         extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    tol = state["tol"]
    gate_pass = bool(
        status == "PASS" and converged is not False and true_residual is not None
        and true_residual <= 1.05 * tol)
    report = {
        "schema_version": SCHEMA_VERSION,
        "program": state["program"],
        "backend": backend,
        "solver": solver,
        "status": status,
        "converged": converged,
        "gate_pass": gate_pass,
        "input": {
            "gauge": state["gauge_input"],
            "gauge_read_path": state["gauge_path"],
            "gauge_sha256": state["gauge_sha256"],
            "gauge_conversion": state["gauge_conversion"],
            "source": state["source"],
            "lattice_xyzt": list(state["lattice"]),
            "process_grid_xyzt": list(state["grid"]),
            "mpi_size": state["size"],
            "mass": state["mass"],
            "kappa": state["kappa"],
            "csw": state["csw"],
            "t_boundary": state["t_boundary"],
            "dtype": state["dtype"],
            "tol": tol,
            "max_iter": state["max_iter"],
            "warmup": state["warmup"],
            "repeat": state["repeat"],
            "seed": state["seed"],
        },
        "solver_parameters": dict(solver_parameters),
        "results": {
            "iterations": iterations,
            "iterations_per_solve": (list(iterations_per_solve)
                                     if iterations_per_solve is not None else None),
            "true_residual": true_residual,
            "true_residual_tolerance": tol,
            "solve_seconds": solve_seconds,
            "solve_samples_seconds": (list(solve_samples_seconds)
                                      if solve_samples_seconds is not None else []),
            "setup_seconds": setup_seconds,
            "warmup_seconds": (list(warmup_seconds)
                               if warmup_seconds is not None else []),
        },
        "solution": dict(solution_info) if solution_info else None,
        "layout_conversion": {
            "canonical_fermion_layout": CANONICAL_FERMION_LAYOUT,
            "quda_fermion_layout": QUDA_FERMION_LAYOUT,
            "canonical_gauge_layout": CANONICAL_GAUGE_LAYOUT,
            "quda_gauge_layout": QUDA_GAUGE_LAYOUT,
            "source_input_layout": (state["source"] or {}).get("input_layout"),
            "source_converted_to_canonical": (state["source"] or {}).get("converted_to_canonical"),
            "output_layout": state["output_layout"],
            "output_layout_used": (solution_info or {}).get("layout"),
            "output_converted_from_canonical": (
                (solution_info or {}).get("canonical_source_converted_from_canonical")
                if solution_info else None),
            "gauge_input_layout": (state["gauge_conversion"] or {}).get("input_layout"),
            "gauge_converted_from_quda": (state["gauge_conversion"] or {}).get("converted_from_quda"),
        },
        "backend_report": backend_report_path,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        report.update(dict(extra))
    out = Path(state["report_path"])
    if state["rank"] == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="." + out.name + ".", dir=str(out.parent))
        os.close(fd)
        try:
            with open(temp_name, "w", encoding="utf-8") as handle:
                json.dump(_json_safe(report), handle, indent=2, ensure_ascii=False,
                          allow_nan=False)
                handle.write("\n")
            os.replace(temp_name, out)
        except BaseException:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        print(json.dumps(_json_safe(report), ensure_ascii=False))
    mpi_barrier()
    return report


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def summarize_qcu_report(report: Mapping[str, Any]) -> dict[str, Any]:
    status = str(report.get("status", "FAIL"))
    converged = report.get("converged")
    iterations = report.get("iterations")
    ips = report.get("iterations_per_solve")
    if iterations is None and isinstance(ips, (list, tuple)) and ips:
        iterations = int(round(float(np.median([int(v) for v in ips]))))
    true_res = report.get("final_true_residual")
    solve_seconds = report.get("wall_seconds")
    if solve_seconds is None:
        solve_seconds = report.get("solve_seconds")
    samples = report.get("wall_seconds_samples") or []
    setup = report.get("in_run_setup")
    setup_seconds = setup.get("total_seconds") if isinstance(setup, Mapping) else None
    warm = report.get("warmup_seconds") or []
    return {
        "status": status,
        "converged": (bool(converged) if converged is not None else None),
        "iterations": (int(iterations) if iterations is not None else None),
        "iterations_per_solve": ([int(v) for v in ips] if isinstance(ips, (list, tuple)) else None),
        "true_residual": (float(true_res) if true_res is not None else None),
        "solve_seconds": (float(solve_seconds) if solve_seconds is not None else None),
        "solve_samples_seconds": [float(v) for v in samples],
        "setup_seconds": (float(setup_seconds) if setup_seconds is not None else None),
        "warmup_seconds": [float(v) for v in warm],
    }


def run_qcu_worker_driver(
    program: str,
    state: Mapping[str, Any],
    *,
    worker_argv: Sequence[str],
    solver: str,
    solver_parameters: Mapping[str, Any],
    dry_run: bool = False,
) -> int:
    """Run ``pyqcu.testing.simple.mpi.worker`` in-process and write unified output."""
    import contextlib
    backend_solution = Path(state["backend_solution_path"])
    backend_report = Path(state["backend_report_path"])
    work = Path(state["work_dir"])
    if dry_run:
        if state["rank"] == 0:
            print(json.dumps(_json_safe({
                "program": program, "dry_run": True, "backend": "qcu",
                "solver": solver, "backend_argv": list(worker_argv),
                "state": {k: state[k] for k in (
                    "gauge_path", "source_path", "lattice", "grid", "mass",
                    "csw", "kappa", "t_boundary", "dtype", "tol", "max_iter",
                    "warmup", "repeat", "output_path", "report_path",
                    "output_layout", "source", "gauge_conversion")},
            }), indent=2, ensure_ascii=False))
        return 0
    if state["rank"] == 0:
        work.mkdir(parents=True, exist_ok=True)
    common_barrier = mpi_barrier
    common_barrier()
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in os.sys.path:
        os.sys.path.insert(0, str(repo))
    os.environ.setdefault("PYQCU_ROOT", str(repo))
    log_path = work / f"{Path(program).stem}_backend_rank{state['rank']}.log"
    try:
        from pyqcu.testing.simple.mpi import worker as _worker
        with log_path.open("w", encoding="utf-8") as log_handle:
            with contextlib.redirect_stdout(log_handle), contextlib.redirect_stderr(log_handle):
                rc = int(_worker.main(list(worker_argv)))
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:
        rc = 1
        if state["rank"] == 0:
            with log_path.open("a", encoding="utf-8") as log_handle:
                log_handle.write(f"\nworker exception: {type(exc).__name__}: {exc}\n")
    common_barrier()
    report_payload: Mapping[str, Any] = {}
    if state["rank"] == 0 and backend_report.is_file():
        try:
            report_payload = json.loads(backend_report.read_text(encoding="utf-8"))
        except Exception:
            report_payload = {}
    summary = summarize_qcu_report(report_payload) if report_payload else {
        "status": "FAIL", "converged": False, "iterations": None,
        "iterations_per_solve": None, "true_residual": None,
        "solve_seconds": None, "solve_samples_seconds": [], "setup_seconds": None,
        "warmup_seconds": [],
    }
    solution_info = None
    if state["rank"] == 0 and backend_solution.is_file():
        canonical_solution = load_array(backend_solution)
        solution_info = write_unified_solution(
            state, canonical_solution,
            attrs={"solver": solver, "backend": "qcu", "mass": state["mass"],
                   "kappa": state["kappa"], "csw": state["csw"],
                   "t_boundary": state["t_boundary"], "tol": state["tol"]})
    unified = write_unified_report(
        state, backend="qcu", solver=solver,
        status=summary["status"], converged=summary["converged"],
        iterations=summary["iterations"],
        iterations_per_solve=summary["iterations_per_solve"],
        true_residual=summary["true_residual"],
        solve_seconds=summary["solve_seconds"],
        solve_samples_seconds=summary["solve_samples_seconds"],
        setup_seconds=summary["setup_seconds"],
        warmup_seconds=summary["warmup_seconds"],
        solution_info=solution_info,
        backend_report_path=str(backend_report) if backend_report.is_file() else None,
        solver_parameters=solver_parameters,
        extra={"backend_exit_code": rc, "backend_log": str(log_path)})
    return 0 if unified.get("gate_pass") else 1

