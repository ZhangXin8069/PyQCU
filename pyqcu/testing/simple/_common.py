"""Minimal shared helpers for the QUDA/QCU examples.

The file formats are intentionally explicit:

* QCU gauge: HDF5 ``[color_out,color_in,dir,x,y,z,t]``.
* QUDA/QDP gauge: ``[dir,t,z,y,x,color_out,color_in]`` in a NumPy file,
  or the same array packed in a single-file SciDAC/LIME ``.lime`` file.
* QCU fermion: HDF5 ``[spin,color,x,y,z,t]``.
* QUDA fermion: parity-compressed ``[q,t,z,y,x/2,spin,color]``.
* QUDA clover: packed real ``[q,t,z,y,x/2,chirality,36]``.

The helpers stay NumPy-only so conversion scripts do not initialize CUDA or
either solver library.
"""

from __future__ import annotations

import ctypes
import os
import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np

try:
    from ._lime import (lime_checksum, lime_metadata, read_lime_gauge,
                        write_lime_gauge)
    from ._layouts import (
        kupl_fermion_to_qcu,
        kupl_gauge_to_qcu,
        qcu_clover_to_quda,
        qcu_fermion_to_kupl,
        qcu_fermion_to_qdp,
        qcu_gauge_to_kupl,
        qcu_gauge_to_qdp,
        qdp_fermion_to_qcu,
        qdp_gauge_to_qcu,
        quda_clover_to_qcu,
    )
except ImportError:  # direct script execution from this directory
    from _lime import (lime_checksum, lime_metadata, read_lime_gauge,
                       write_lime_gauge)
    from _layouts import (
        kupl_fermion_to_qcu,
        kupl_gauge_to_qcu,
        qcu_clover_to_quda,
        qcu_fermion_to_kupl,
        qcu_fermion_to_qdp,
        qcu_gauge_to_kupl,
        qcu_gauge_to_qdp,
        qdp_fermion_to_qcu,
        qdp_gauge_to_qcu,
        quda_clover_to_qcu,
    )


REPO = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("PYQCU_DATA_DIR", str(REPO / "data"))).expanduser()

_LIME_NAME = "beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"


def _default_lime() -> Path:
    """Resolve the shared L24 reference configuration.

    The gauge is not tracked inside the repository, so the same file legitimately
    lives in ``$PYQCU_DATA_DIR`` or in the user's ``~/data`` tree. Resolve an
    existing copy instead of hard-coding one location; when neither exists the
    ``DATA_DIR`` candidate is returned so the run-time error names the expected
    path.
    """
    override = os.environ.get("PYQCU_REFERENCE_LIME")
    if override:
        return Path(override).expanduser()
    primary = DATA_DIR / _LIME_NAME
    if primary.is_file():
        return primary
    fallback = Path.home() / "data" / _LIME_NAME
    return fallback if fallback.is_file() else primary


DEFAULT_LIME = _default_lime()

DEFAULT_MASS = 0.05
DEFAULT_CSW = 1.160920226
DEFAULT_ATOL = 1.0e-6
DEFAULT_MAX_ITER = 1000
DEFAULT_NVEC = 24
DEFAULT_BLOCK = (2, 2, 2, 2)

_QUDA_LIBRARY_HANDLE = None


def configure_quda_runtime(*, preload: bool = True) -> Path | None:
    """Select a repository or explicitly configured QUDA installation.

    PyQUDA's extension has a stale RUNPATH, while some hosts expose an old
    QUDA build through LD_LIBRARY_PATH. Loading the selected library by its
    absolute path before importing PyQUDA pins the intended ABI and GPU
    architecture.
    """
    global _QUDA_LIBRARY_HANDLE
    candidates = []
    if os.environ.get("QUDA_INSTALL"):
        candidates.append(Path(os.environ["QUDA_INSTALL"]).expanduser())
    candidates.extend((
        REPO / "data/quda-sm70-install",
        REPO / "data/quda-double-install",
    ))
    selected = None
    for candidate in candidates:
        library = candidate / "lib" / "libquda.so"
        if library.is_file():
            selected = candidate.resolve()
            break
    if selected is None:
        return None

    os.environ["QUDA_INSTALL"] = str(selected)
    os.environ["QUDA_PATH"] = str(selected)
    search_path = os.environ.get("LD_LIBRARY_PATH", "")
    entries = [entry for entry in search_path.split(":") if entry]
    library_dir = str(selected / "lib")
    if library_dir not in entries:
        os.environ["LD_LIBRARY_PATH"] = ":".join([library_dir, *entries])
    if preload and _QUDA_LIBRARY_HANDLE is None:
        _QUDA_LIBRARY_HANDLE = ctypes.CDLL(
            str(selected / "lib" / "libquda.so"), mode=ctypes.RTLD_GLOBAL)
    return selected


def resolve_csw(explicit: float | None,
                metadata: Mapping[str, Any] | None = None) -> float:
    """Resolve PyQUDA's ``csw`` precedence: CLI, file metadata, default."""
    if explicit is not None:
        value = float(explicit)
    elif metadata is not None and metadata.get("csw") is not None:
        value = float(metadata["csw"])
    else:
        value = float(DEFAULT_CSW)
    if not np.isfinite(value):
        raise ValueError("csw must be finite")
    return value


def csw_matches(left: float, right: float | None, *,
                rtol: float = 2.0e-7) -> bool:
    """Compare clover coefficients with a tolerance suitable for LIME XML."""
    return right is None or bool(np.isclose(float(left), float(right), rtol=rtol,
                                            atol=0.0))


def resolve_path(value: str | os.PathLike[str] | None, default: Path) -> Path:
    """Resolve a CLI path relative to the repository data directory."""
    path = Path(value).expanduser() if value is not None else Path(default)
    if path.is_absolute():
        return path
    # Accept both ``--input data/foo`` from the repository root and the
    # documented ``--input foo`` shorthand rooted at ``data/``.
    if path.parts and path.parts[0] == "data":
        return (REPO / path).resolve()
    if path.exists():
        return path.resolve()
    return DATA_DIR / path


def _attrs(path: Path) -> dict[str, Any]:
    return {
        "format": "pyqcu.simple.v1",
        "source_path": str(path),
    }


def read_h5(path: str | os.PathLike[str], dataset: str = "data") -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle[dataset][...])


def read_h5_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read HDF5 attributes, decoding array-valued attributes (e.g. lattice)."""
    metadata: dict[str, Any] = {}
    with h5py.File(path, "r") as handle:
        for key, value in handle.attrs.items():
            array = np.asarray(value)
            metadata[key] = (array.tolist() if array.ndim and array.size > 1
                             else array.item())
    return metadata


def write_h5(
    path: str | os.PathLike[str],
    array: np.ndarray,
    *,
    dataset: str = "data",
    metadata: Mapping[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    attributes = _attrs(path)
    if metadata:
        attributes.update(metadata)
    with h5py.File(path, "w") as handle:
        handle.create_dataset(dataset, data=np.asarray(array))
        for key, value in attributes.items():
            if value is not None:
                handle.attrs[key] = value


def read_array(path: str | os.PathLike[str], dataset: str = "data") -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as handle:
            return np.asarray(handle[dataset])
    return read_h5(path, dataset)


def write_array(
    path: str | os.PathLike[str],
    array: np.ndarray,
    *,
    dataset: str = "data",
    metadata: Mapping[str, Any] | None = None,
) -> None:
    path = Path(path)
    if path.suffix == ".npy":
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(array), allow_pickle=False)
    elif path.suffix == ".npz":
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {dataset: np.asarray(array)}
        if metadata:
            payload["metadata"] = np.asarray(
                [str({key: str(value) for key, value in metadata.items()})])
        np.savez_compressed(path, **payload)
    else:
        write_h5(path, array, dataset=dataset, metadata=metadata)


def json_safe(value: Any, *, omit_none: bool = False) -> Any:
    """Convert a report to JSON-native values, optionally dropping nulls."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            converted = json_safe(item, omit_none=omit_none)
            if omit_none and converted is None:
                continue
            result[str(key)] = converted
        return result
    if isinstance(value, (list, tuple)):
        converted = [json_safe(item, omit_none=omit_none) for item in value]
        if omit_none:
            converted = [item for item in converted if item is not None]
        return converted
    return value


def write_json(path: str | os.PathLike[str], payload: Mapping[str, Any],
               *, omit_none: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
                        json_safe(payload, omit_none=omit_none), indent=2,
                        ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def cuda_memory_snapshot(device: str | int = 0) -> dict[str, Any]:
    """Return process-local CUDA allocation and device-wide free-memory data."""
    import torch

    if not torch.cuda.is_available():
        return {"available": False}
    dev = torch.device(device if isinstance(device, int) else str(device))
    torch.cuda.synchronize(dev)
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    return {
        "available": True,
        "device": str(dev),
        "device_name": torch.cuda.get_device_name(dev),
        "allocated_bytes": int(torch.cuda.memory_allocated(dev)),
        "reserved_bytes": int(torch.cuda.memory_reserved(dev)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
        "device_free_bytes": int(free_bytes),
        "device_total_bytes": int(total_bytes),
    }


def estimated_clover_gflops(lattice: tuple[int, int, int, int], iterations: int,
                             wall_seconds: float,
                             applications_per_iteration: int = 2,
                             operator: str = "schur") -> dict[str, Any]:
    """Estimate operator throughput from native iteration count and wall time.

    ``schur`` counts the two bare hops and two onsite 12x12 products on the
    two parity halves used by each preconditioned Clover application.  A
    direct parity dslash counts one bare hop and one onsite product on half
    the lattice.  Both are converted to a full-lattice equivalent.  This is a
    documented FLOP model, not a hardware counter.
    """
    sites = int(np.prod(lattice))
    if operator == "schur":
        flops_per_site = (288 + 144) * 8
    elif operator == "dslash":
        flops_per_site = (288 + 144) * 8 // 2
    else:
        raise ValueError(f"unsupported Clover operator model: {operator}")
    flops_per_matvec = sites * flops_per_site
    applications = max(0, int(iterations)) * int(applications_per_iteration)
    flops = applications * flops_per_matvec
    return {
        "model": ("parity Schur Wilson-Clover, complex MAC=8 flop"
                  if operator == "schur" else
                  "parity Wilson-Clover dslash, complex MAC=8 flop"),
        "operator": operator,
        "flops_per_full_site": int(flops_per_site),
        "applications_per_iteration": int(applications_per_iteration),
        "operator_applications": applications,
        "estimated_flops": int(flops),
        "estimated_gflops": float(flops / wall_seconds / 1.0e9) if wall_seconds > 0 else None,
    }


def solver_acceptance(
        atol: float, *, dtype: np.dtype = np.dtype(np.complex64),
        strict: bool = False) -> float:
    """Return the relative residual acceptance used by the simple examples.

    With ``strict=True`` the requested ``atol`` is the gate (production
    policy: c64 1e-6 / c128 1e-9, relative norm).  The dtype floor remains
    available for tests that intentionally probe float round-off limits.
    """
    if strict:
        return float(atol)
    real_dtype = np.empty((), dtype=dtype).real.dtype
    multiplier = 2048 if real_dtype.itemsize <= 4 else 128
    return max(float(atol), float(np.finfo(real_dtype).eps) * multiplier)


def acceptance_relaxed(
        residual: float, atol: float, *,
        dtype: np.dtype = np.dtype(np.complex64),
        strict: bool = False) -> bool:
    """True when the dtype floor (not the requested ``atol``) admitted the run.

    ``convergence_status(..., strict=False)`` intentionally widens c64 to
    ``max(atol, 2048*eps32)``; production reports make that automatic
    relaxation machine-readable so a PASS at 1e-4 with ``--atol 1e-6`` is not
    mistaken for a solve at the requested tolerance.
    """
    try:
        value = float(residual)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(value):
        return False
    return float(atol) < value <= solver_acceptance(
        atol, dtype=dtype, strict=strict)


def convergence_status(
        residual: float, atol: float, *, comparison_valid: bool = True,
        dtype: np.dtype = np.dtype(np.complex64),
        strict: bool = False) -> tuple[bool, str, float]:
    """Classify a relative true residual without hard-coded 1e-2 success."""
    acceptance = solver_acceptance(atol, dtype=dtype, strict=strict)
    converged = bool(np.isfinite(residual) and residual <= acceptance)
    if not converged:
        return False, "FAIL", acceptance
    return True, "PASS" if comparison_valid else "WARN", acceptance


def read_qdp_gauge(path: str | os.PathLike[str]) -> np.ndarray:
    path = Path(path).expanduser()
    if path.suffix == ".lime":
        return read_lime_gauge(path)
    array = read_array(path)
    if array.ndim != 7 or array.shape[0] != 4 or array.shape[-2:] != (3, 3):
        raise ValueError("QUDA gauge must be [dir,t,z,y,x,3,3]")
    return np.asarray(array)


def write_qdp_gauge(path: str | os.PathLike[str], gauge: np.ndarray,
                    metadata: Mapping[str, Any] | None = None) -> None:
    path = Path(path).expanduser()
    if path.suffix == ".lime":
        write_lime_gauge(path, gauge, metadata)
        return
    if gauge.ndim != 7 or gauge.shape[0] != 4 or gauge.shape[-2:] != (3, 3):
        raise ValueError("QUDA gauge must be [dir,t,z,y,x,3,3]")
    write_array(path, np.ascontiguousarray(gauge), metadata=metadata)


def _grid_candidates(extent: int) -> tuple[int, ...]:
    """Process-grid extents that split ``extent`` into an even local extent."""
    return tuple(value for value in range(1, int(extent) + 1)
                 if int(extent) % value == 0 and (int(extent) // value) % 2 == 0)


def _product(values: Sequence[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def choose_balanced_grid(
        lattice: Sequence[int], size: int,
        *,
        axis_preference: Sequence[int] = (0, 1, 2, 3),
        mg_grid: Sequence[int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Return the most isotropic even-local 4D process grid for ``size`` ranks.

    Every candidate ``grid`` satisfies all of the following, which are the
    constraints the KUPL geometry and the coarse-grid guess both need:

    * ``grid[axis]`` divides ``lattice[axis]`` and ``prod(grid) == size``;
    * every local extent ``lattice[axis] // grid[axis]`` is a positive even
      number (KUPL checkerboards the time axis and rejects odd local extents);
    * ``grid[3]`` divides the parity-compressed time extent ``lattice[3] // 2``,
      so a ``--mg-grid`` block still divides the local time axis;
    * when ``mg_grid`` is given, the odd-Schur local lattice
      ``(Lx/gx, Ly/gy, Lz/gz, T/(2*gt))`` is divisible by ``mg_grid`` on every
      axis.  This is what the Legacy hierarchy builder actually consumes: the
      default ``mg_best`` block ``4 4 4 4`` needs a local odd-Schur extent
      divisible by 4, so the historical ``(1,1,1,4)`` grid of ``8 8 8 16`` is
      rejected and ``(1,1,2,2)`` is chosen instead.

    Candidates are ranked by the smallest ``max(local) / min(local)`` aspect
    ratio.  Ties are broken on ``grid`` read in ``axis_preference`` order, so
    the default keeps x unsplit as long as another axis can carry the ranks.
    The function is pure and returns ``None`` when no grid satisfies the
    constraints; the caller must then demand an explicit ``--grid``.

    Note that this is a geometric default, not a performance model: measured
    production runs pin their grid explicitly (the L24 KUPL optimum uses the
    pure time split ``1 1 1 32``, which this ranking does *not* select).
    """
    values = tuple(int(value) for value in lattice)
    if len(values) != 4:
        raise ValueError(f"lattice must contain four extents: {values}")
    ranks = int(size)
    if ranks <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if any(value <= 0 for value in values):
        return None
    order = tuple(int(axis) for axis in axis_preference)
    if sorted(order) != [0, 1, 2, 3]:
        raise ValueError(f"axis_preference must be a permutation of 0..3: {order}")
    mg_values: tuple[int, int, int, int] | None = None
    if mg_grid is not None:
        mg_values = tuple(int(value) for value in mg_grid)
        if len(mg_values) != 4 or any(value <= 0 for value in mg_values):
            raise ValueError(
                f"mg_grid must contain four positive extents: {mg_values}")
    if ranks == 1:
        if mg_values is not None:
            fine_odd = (*values[:3], values[3] // 2)
            if any(fine_odd[axis] % mg_values[axis] for axis in range(4)):
                return None
        return (1, 1, 1, 1)
    if any(value % 2 for value in values):
        return None
    compressed_time = values[3] // 2
    options = [_grid_candidates(values[axis]) for axis in range(3)]
    options.append(tuple(value for value in _grid_candidates(values[3])
                         if compressed_time % value == 0))
    if any(not axis_options for axis_options in options):
        return None

    best_key: tuple[Any, ...] | None = None
    best: tuple[int, int, int, int] | None = None

    def visit(axis: int, grid: list[int]) -> None:
        nonlocal best, best_key
        if axis == 4:
            if _product(grid) != ranks:
                return
            local = tuple(values[index] // grid[index] for index in range(4))
            if mg_values is not None:
                fine_odd = (*local[:3], local[3] // 2)
                if any(fine_odd[index] % mg_values[index]
                       for index in range(4)):
                    return
            aspect = Fraction(max(local), min(local))
            key = (aspect, *(grid[index] for index in order))
            if best_key is None or key < best_key:
                best_key = key
                best = tuple(grid)  # type: ignore[assignment]
            return
        partial = _product(grid) if axis else 1
        for extent in options[axis]:
            if ranks % (partial * extent):
                continue
            grid.append(extent)
            visit(axis + 1, grid)
            grid.pop()

    visit(0, [])
    return best
