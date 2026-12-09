"""Independent gauge/source/dest/Laplace-eigen format conversion.

The two conventions in this module are deliberately explicit:

* **PyQCU HDF5** stores the canonical internal layout
  ``gauge [color,color,dir,x,y,z,t]`` and
  ``fermion [spin,color,x,y,z,t]`` (the last four axes are always
  ``x,y,z,t``).  Eigenvectors are ``[color,x,y,z]``.
* **PyQUDA/QDP** stores ``gauge [dir,t,z,y,x,color,color]`` and full
  fermions ``[t,z,y,x,spin,color]``; parity-compressed fermions are
  ``[parity,t,z,y,x/2,spin,color]``.  ``.lime`` files carry the QDP gauge
  layout, while ``.npy``/``.npz`` carry whichever array the caller saved.

Nothing here imports a backend library or initializes MPI; the functions are
plain NumPy/HDF5/LIME converters and can run on a login node.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np

from ._lime import lime_metadata, read_lime_gauge, write_lime_gauge

__all__ = [
    "canonical_fermion",
    "canonical_gauge",
    "qcu_eigenvector_to_qdp",
    "qcu_fermion_to_qdp",
    "qcu_fermion_to_qdp_compressed",
    "qcu_gauge_to_qdp",
    "qdp_compressed_fermion_to_qcu",
    "qdp_eigenvector_to_qcu",
    "qdp_fermion_to_qcu",
    "qdp_gauge_to_qcu",
    "read_fermion",
    "read_gauge",
    "read_laplace_eigen",
    "write_fermion",
    "write_gauge",
    "write_laplace_eigen",
]


def _as_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        if np.issubdtype(array.dtype, np.complexfloating):
            array = array.astype(np.complex128)
        else:
            raise TypeError(
                f"complex field expected, got dtype {array.dtype}")
    return np.ascontiguousarray(array)


def qcu_gauge_to_qdp(gauge: np.ndarray) -> np.ndarray:
    """``[c,c,dir,x,y,z,t]`` -> QDP ``[dir,t,z,y,x,c,c]``."""
    array = _as_array(gauge)
    if array.ndim != 7 or tuple(array.shape[:3]) != (3, 3, 4):
        raise ValueError(f"QCU gauge must be [3,3,4,X,Y,Z,T], got {array.shape}")
    return np.ascontiguousarray(array.transpose(2, 6, 5, 4, 3, 0, 1))


def qdp_gauge_to_qcu(gauge: np.ndarray) -> np.ndarray:
    """QDP ``[dir,t,z,y,x,c,c]`` -> ``[c,c,dir,x,y,z,t]``."""
    array = _as_array(gauge)
    if array.ndim != 7 or array.shape[0] != 4 or array.shape[-2:] != (3, 3):
        raise ValueError(
            f"QDP gauge must be [4,T,Z,Y,X,3,3], got {array.shape}")
    return np.ascontiguousarray(array.transpose(5, 6, 0, 4, 3, 2, 1))


def qcu_fermion_to_qdp(fermion: np.ndarray) -> np.ndarray:
    """Full QCU ``[s,c,x,y,z,t]`` -> full QDP ``[t,z,y,x,s,c]``."""
    array = _as_array(fermion)
    if array.ndim != 6 or tuple(array.shape[:2]) != (4, 3):
        raise ValueError(
            f"QCU fermion must be [4,3,X,Y,Z,T], got {array.shape}")
    return np.ascontiguousarray(array.transpose(5, 4, 3, 2, 0, 1))


def qdp_fermion_to_qcu(fermion: np.ndarray) -> np.ndarray:
    """Full QDP ``[t,z,y,x,s,c]`` -> full QCU ``[s,c,x,y,z,t]``."""
    array = _as_array(fermion)
    if array.ndim != 6 or array.shape[-2:] != (4, 3):
        raise ValueError(
            f"full QDP fermion must be [T,Z,Y,X,4,3], got {array.shape}")
    return np.ascontiguousarray(array.transpose(4, 5, 3, 2, 1, 0))


def qcu_fermion_to_qdp_compressed(fermion: np.ndarray) -> np.ndarray:
    """Full QCU ``[s,c,x,y,z,t]`` -> parity QDP ``[q,t,z,y,x/2,s,c]``."""
    array = _as_array(fermion)
    if array.ndim != 6 or tuple(array.shape[:2]) != (4, 3):
        raise ValueError(
            f"QCU fermion must be [4,3,X,Y,Z,T], got {array.shape}")
    _, _, x, y, z, t = array.shape
    if x % 2:
        raise ValueError("parity-compressed QDP requires even X")
    source = array.transpose(5, 4, 3, 2, 0, 1)  # t,z,y,x,s,c
    rows = np.empty((2, t, z, y, x // 2), dtype=np.int64)
    tt = np.arange(t)[:, None, None, None]
    zz = np.arange(z)[None, :, None, None]
    yy = np.arange(y)[None, None, :, None]
    for q in range(2):
        rows[q] = ((((tt * z + zz) * y + yy) * x)
                   + ((q - (tt + zz + yy)) & 1)
                   + 2 * np.arange(x // 2)[None, None, None, :])
    return np.ascontiguousarray(
        source.reshape(-1, 12)[rows].reshape(2, t, z, y, x // 2, 4, 3))


def qdp_compressed_fermion_to_qcu(fermion: np.ndarray) -> np.ndarray:
    """Parity QDP ``[q,t,z,y,x/2,s,c]`` -> full QCU ``[s,c,x,y,z,t]``."""
    array = _as_array(fermion)
    if (array.ndim != 7 or array.shape[0] != 2
            or array.shape[-2:] != (4, 3)):
        raise ValueError(
            f"parity QDP fermion must be [2,T,Z,Y,X/2,4,3], "
            f"got {array.shape}")
    _, t, z, y, xh, spin, color = array.shape
    x = 2 * xh
    output = np.empty((t, z, y, x, spin, color), dtype=array.dtype)
    tt = np.arange(t)[:, None, None, None]
    zz = np.arange(z)[None, :, None, None]
    yy = np.arange(y)[None, None, :, None]
    for q in range(2):
        rows = ((((tt * z + zz) * y + yy) * x)
                + ((q - (tt + zz + yy)) & 1)
                + 2 * np.arange(xh)[None, None, None, :])
        output.reshape(-1, spin * color)[rows] = array[q].reshape(
            t, z, y, xh, spin * color)
    return np.ascontiguousarray(output.transpose(4, 5, 3, 2, 1, 0))


def qcu_eigenvector_to_qdp(vector: np.ndarray) -> np.ndarray:
    """``[color,x,y,z]`` -> QDP ``[z,y,x,color]``."""
    array = _as_array(vector)
    if array.ndim != 4 or array.shape[0] != 3:
        raise ValueError(
            f"QCU eigenvector must be [3,X,Y,Z], got {array.shape}")
    return np.ascontiguousarray(array.transpose(3, 2, 1, 0))


def qdp_eigenvector_to_qcu(vector: np.ndarray) -> np.ndarray:
    """QDP ``[z,y,x,color]`` -> ``[color,x,y,z]``."""
    array = _as_array(vector)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(
            f"QDP eigenvector must be [Z,Y,X,3], got {array.shape}")
    return np.ascontiguousarray(array.transpose(3, 2, 1, 0))


def canonical_gauge(value: Any) -> np.ndarray:
    """Return ``[3,3,4,X,Y,Z,T]`` from either public convention."""
    array = _as_array(value)
    if array.ndim != 7:
        raise ValueError(f"gauge must have seven axes, got {array.shape}")
    if tuple(array.shape[:3]) == (3, 3, 4):
        return np.ascontiguousarray(array)
    if array.shape[0] == 4 and tuple(array.shape[-2:]) == (3, 3):
        return qdp_gauge_to_qcu(array)
    raise ValueError(f"unrecognized gauge layout: {array.shape}")


def canonical_fermion(
        value: Any, *, compressed: bool | None = None) -> tuple[np.ndarray,
                                                                bool]:
    """Return ``([4,3,X,Y,Z,T], was_compressed)`` from either convention."""
    array = _as_array(value)
    if array.ndim == 6 and tuple(array.shape[:2]) == (4, 3):
        return np.ascontiguousarray(array), False
    if array.ndim == 6 and tuple(array.shape[-2:]) == (4, 3):
        return qdp_fermion_to_qcu(array), False
    if (array.ndim == 7 and array.shape[0] == 2
            and tuple(array.shape[-2:]) == (4, 3)):
        return qdp_compressed_fermion_to_qcu(array), True
    raise ValueError(
        f"unrecognized fermion layout {array.shape}; expected "
        "[4,3,X,Y,Z,T], [T,Z,Y,X,4,3] or [2,T,Z,Y,X/2,4,3]"
        + ("" if compressed is None else f" (compressed={compressed})"))


def _format(path: str | os.PathLike[str], fmt: str | None) -> str:
    suffix = Path(path).suffix.lower()
    aliases = {"h5": "hdf5", "hdf5": "hdf5", "npy": "npy",
               "npz": "npz", "lime": "lime"}
    if fmt:
        name = fmt.lower().lstrip(".")
        return aliases.get(name, name)
    fallback = suffix.lstrip(".")
    return aliases.get(fallback, fallback)


def _read_npz(path: Path, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as handle:
        if key in handle:
            return np.asarray(handle[key])
        keys = list(handle.keys())
        if len(keys) != 1:
            raise KeyError(f"npz {path} has keys {keys}; pass --key")
        return np.asarray(handle[keys[0]])


def _load_array(path: Path, *, fmt: str, key: str) -> tuple[np.ndarray,
                                                            dict[str, Any]]:
    if fmt == "npy":
        return np.load(path, allow_pickle=False), {}
    if fmt == "npz":
        return _read_npz(path, key), {}
    if fmt == "hdf5":
        with h5py.File(path, "r") as handle:
            dataset = handle[key] if key in handle else handle["data"]
            metadata = {name: value for name, value in handle.attrs.items()}
            return np.asarray(dataset[...]), metadata
    if fmt == "lime":
        return read_lime_gauge(path), lime_metadata(path)
    raise ValueError(f"unsupported input format {fmt!r}")


def read_gauge(path: str | os.PathLike[str], *, fmt: str | None = None,
               key: str = "data", layout: str | None = None
               ) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a gauge field and return ``([3,3,4,X,Y,Z,T], metadata)``."""
    resolved = Path(path).expanduser()
    array, metadata = _load_array(resolved, fmt=_format(path, fmt), key=key)
    if layout is not None:
        name = layout.strip().lower().replace("-", "_")
        if name in ("qdp", "quda"):
            array = qdp_gauge_to_qcu(array)
        elif name in ("qcu", "pyqcu"):
            array = canonical_gauge(array)
        else:
            raise ValueError(f"unknown gauge layout {layout!r}")
    return canonical_gauge(array), metadata


def write_gauge(path: str | os.PathLike[str], gauge: Any, *,
                fmt: str | None = None, layout: str = "qcu",
                key: str = "data", metadata: Mapping[str, Any] | None = None,
                csw: float | None = None,
                reference_mass: float | None = None) -> None:
    """Write a gauge field, converting from the canonical QCU layout."""
    array = canonical_gauge(gauge)
    name = layout.strip().lower().replace("-", "_")
    if name in ("qdp", "quda", "lime"):
        output = qcu_gauge_to_qdp(array)
    elif name in ("qcu", "pyqcu"):
        output = array
    else:
        raise ValueError(f"unknown gauge layout {layout!r}")
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    target = _format(destination, fmt)
    if target == "npy":
        np.save(destination, output)
    elif target == "npz":
        np.savez_compressed(destination, data=output,
                            **dict(metadata or {}))
    elif target == "hdf5":
        if name not in ("qcu", "pyqcu"):
            raise ValueError(
                "HDF5 is the PyQCU canonical format; use layout='qcu' "
                "(NPY/NPZ/LIME carry QDP)")
        with h5py.File(destination, "w") as handle:
            handle.create_dataset(key, data=array)
            for name_, value in (metadata or {}).items():
                handle.attrs[name_] = value
    elif target == "lime":
        if name not in ("qdp", "quda", "lime"):
            output = qcu_gauge_to_qdp(array)
        lime_meta = dict(metadata or {})
        if csw is not None:
            lime_meta["csw"] = float(csw)
        if reference_mass is not None:
            lime_meta["reference_mass"] = float(reference_mass)
        write_lime_gauge(destination, output, metadata=lime_meta)
    else:
        raise ValueError(f"unsupported output format {target!r}")


def read_fermion(path: str | os.PathLike[str], *, fmt: str | None = None,
                 key: str = "data", layout: str | None = None,
                 compressed: bool = False
                 ) -> tuple[np.ndarray, dict[str, Any]]:
    """Read source/dest and return canonical ``[4,3,X,Y,Z,T]``."""
    resolved = Path(path).expanduser()
    array, metadata = _load_array(resolved, fmt=_format(path, fmt), key=key)
    name = None if layout is None else layout.strip().lower().replace("-", "_")
    if name in ("qdp_compressed", "qdp_parity", "compressed"):
        array = qdp_compressed_fermion_to_qcu(array)
    elif name in ("qdp", "quda", "qdp_full"):
        array = qdp_fermion_to_qcu(array)
    elif name in ("qcu", "pyqcu"):
        pass
    elif name is not None:
        raise ValueError(f"unknown fermion layout {layout!r}")
    canonical, _ = canonical_fermion(array, compressed=compressed)
    return canonical, metadata


def write_fermion(path: str | os.PathLike[str], fermion: Any, *,
                  fmt: str | None = None, layout: str = "qcu",
                  key: str = "data", metadata: Mapping[str, Any] | None = None,
                  compressed: bool = False) -> None:
    """Write a fermion from canonical ``[4,3,X,Y,Z,T]``."""
    array, _ = canonical_fermion(fermion)
    name = layout.strip().lower().replace("-", "_")
    if name in ("qdp", "quda", "qdp_full"):
        output = qcu_fermion_to_qdp(array)
    elif name in ("qdp_compressed", "qdp_parity", "compressed"):
        output = qcu_fermion_to_qdp_compressed(array)
    elif name in ("qcu", "pyqcu"):
        output = array
    else:
        raise ValueError(f"unknown fermion layout {layout!r}")
    if compressed and name in ("qcu", "pyqcu"):
        raise ValueError("compressed=True requires a QDP output layout")
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    target = _format(destination, fmt)
    if target == "npy":
        np.save(destination, output)
    elif target == "npz":
        np.savez_compressed(destination, data=output, **dict(metadata or {}))
    elif target == "hdf5":
        if name not in ("qcu", "pyqcu"):
            raise ValueError(
                "HDF5 is the PyQCU canonical format; use layout='qcu' "
                "(NPY/NPZ carry QDP)")
        with h5py.File(destination, "w") as handle:
            handle.create_dataset(key, data=array)
            for name_, value in (metadata or {}).items():
                handle.attrs[name_] = value
    elif target == "lime":
        raise ValueError("LIME stores gauge fields only; fermions use HDF5/NPY/NPZ")
    else:
        raise ValueError(f"unsupported output format {target!r}")


def read_laplace_eigen(path: str | os.PathLike[str], *, fmt: str | None = None,
                       key: str = "data", layout: str | None = None
                       ) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a Laplace eigenvector and return ``[color,X,Y,Z]``."""
    resolved = Path(path).expanduser()
    array, metadata = _load_array(resolved, fmt=_format(path, fmt), key=key)
    name = None if layout is None else layout.strip().lower().replace("-", "_")
    if name in ("qdp", "quda"):
        array = qdp_eigenvector_to_qcu(array)
    elif name in ("qcu", "pyqcu"):
        pass
    elif name is not None:
        raise ValueError(f"unknown eigenvector layout {layout!r}")
    else:
        if array.ndim == 4 and array.shape[0] == 3:
            pass
        elif array.ndim == 4 and array.shape[-1] == 3:
            array = qdp_eigenvector_to_qcu(array)
        elif array.ndim == 5 and array.shape[0] == 1:
            array = array[0]
        else:
            raise ValueError(
                f"eigenvector must be [3,X,Y,Z] or [Z,Y,X,3], got {array.shape}")
    if array.ndim != 4 or array.shape[0] != 3:
        raise ValueError(f"eigenvector must be [3,X,Y,Z], got {array.shape}")
    return np.ascontiguousarray(array), metadata


def write_laplace_eigen(path: str | os.PathLike[str], vector: Any, *,
                        fmt: str | None = None, layout: str = "qcu",
                        key: str = "data",
                        metadata: Mapping[str, Any] | None = None) -> None:
    """Write an eigenvector from canonical ``[color,X,Y,Z]``."""
    array = _as_array(vector)
    if array.ndim != 4 or array.shape[0] != 3:
        raise ValueError(f"eigenvector must be [3,X,Y,Z], got {array.shape}")
    name = layout.strip().lower().replace("-", "_")
    if name in ("qdp", "quda"):
        output = qcu_eigenvector_to_qdp(array)
    elif name in ("qcu", "pyqcu"):
        output = array
    else:
        raise ValueError(f"unknown eigenvector layout {layout!r}")
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    target = _format(destination, fmt)
    if target == "npy":
        np.save(destination, output)
    elif target == "npz":
        np.savez_compressed(destination, data=output, **dict(metadata or {}))
    elif target == "hdf5":
        if name not in ("qcu", "pyqcu"):
            raise ValueError(
                "HDF5 is the PyQCU canonical format; use layout='qcu' "
                "(NPY/NPZ carry QDP)")
        with h5py.File(destination, "w") as handle:
            handle.create_dataset(key, data=array)
            for name_, value in (metadata or {}).items():
                handle.attrs[name_] = value
    elif target == "lime":
        raise ValueError("LIME stores gauge fields only; eigenvectors use HDF5/NPY/NPZ")
    else:
        raise ValueError(f"unsupported output format {target!r}")
