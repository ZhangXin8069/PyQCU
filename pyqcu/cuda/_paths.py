"""Filesystem resolution for the native library linked by the CUDA bridge.

The Cython extension ``qcu.cpython-*.so`` declares ``DT_NEEDED: libqcu.so``
and is linked with ``$ORIGIN`` rpath.  Its companion ``pyqcu/cuda/libqcu.so``
is therefore the library the dynamic loader selects, independently of ambient
``PYQCU_CUDA_LIB`` values or unrelated libraries in the environment.
"""

from __future__ import annotations

import os
from pathlib import Path


_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO = _PACKAGE_DIR.parents[1]
_LIBRARY_NAMES = ("libqcu.so",)


def _is_source_checkout() -> bool:
    """Return True when this package is imported from a source checkout."""
    return ((_REPO / "pyproject.toml").is_file()
            and (_REPO / "cpp" / "cuda" / "qcu").is_dir())


def _companion_candidates(origin: str | os.PathLike[str]) -> list[Path]:
    bridge = Path(origin).resolve()
    return [
        bridge.parent / name for name in _LIBRARY_NAMES
    ] + [
        bridge.parent.parent / name for name in _LIBRARY_NAMES
    ]


def cuda_library_candidates(origin: str | os.PathLike[str]) -> list[Path]:
    """Candidates in the order the bridge actually resolves its companion.

    Installed packages always prefer the companion next to the bridge.  A
    source checkout keeps the same order because the extension's ``$ORIGIN``
    rpath -- not ``PYQCU_CUDA_LIB`` -- decides what is loaded; the env override
    is retained only as a last-resort diagnostic fallback when no companion
    exists.
    """
    companion = _companion_candidates(origin)
    requested = os.environ.get("PYQCU_CUDA_LIB")
    override = [Path(requested).expanduser()] if requested else []
    return companion + override


def cuda_library_path(
        origin: str | os.PathLike[str]) -> Path | None:
    for candidate in cuda_library_candidates(origin):
        if candidate.is_file():
            return candidate
    return None


__all__ = [
    "_LIBRARY_NAMES", "_companion_candidates", "_is_source_checkout",
    "cuda_library_candidates", "cuda_library_path",
]
