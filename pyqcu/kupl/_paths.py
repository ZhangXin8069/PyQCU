"""Filesystem resolution for the KUPL native library.

This module deliberately has **no** import-time side effects: it does not load
``libqcu.so`` (no ``ctypes.CDLL``) and does not touch MPI.  ``pyqcu --json``
must be able to report whether the KUPL library is installed on a machine where
the binding cannot be imported, and importing :mod:`pyqcu.kupl.qcu` has both
side effects (map the library, and historically query the MPI rank at import).

Resolution order:

* installed package (``pyqcu/kupl/libqcu.so`` bundled by the sdist build):
  package-local library first, then ``PYQCU_KUPL_LIB`` as a fallback when the
  bundled library is absent.  Ambient libraries on the environment therefore
  cannot hijack a pip-installed package;
* source checkout: explicit ``PYQCU_KUPL_LIB`` first (development overrides
  from ``env.sh``), then the staged package copy and the C++ build tree.
"""

from __future__ import annotations

import os
from pathlib import Path


_PACKAGE_DIR = Path(__file__).resolve().parent
_REPO = Path(__file__).resolve().parents[2]
# Native backends are Linux-only (ELF). PyQCU supports Torch on macOS, but the
# KUPL library is never built or shipped there, so a stray Mach-O file must not
# be picked up as if it were usable.
_LIBRARY_NAMES = ("libqcu.so",)


def _is_source_checkout() -> bool:
    """Return True when this package is imported from a source checkout."""
    return ((_REPO / "pyproject.toml").is_file()
            and (_REPO / "cpp" / "kupl" / "qcu").is_dir())


def _library_candidates() -> list[Path]:
    requested = os.environ.get("PYQCU_KUPL_LIB")
    override = [Path(requested).expanduser()] if requested else []
    package = [
        _PACKAGE_DIR / name for name in _LIBRARY_NAMES
    ] + [
        _PACKAGE_DIR / "build" / name for name in _LIBRARY_NAMES
    ]
    if _is_source_checkout():
        source = [
            _REPO / "cpp" / "kupl" / "qcu" / name
            for name in _LIBRARY_NAMES
        ] + [
            _REPO / "cpp" / "kupl" / "qcu" / "build" / name
            for name in _LIBRARY_NAMES
        ]
        return override + package + source
    return package + override


def library_path() -> Path:
    candidates = _library_candidates()
    for path in candidates:
        if path.is_file():
            return path
    tried = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "KUPL QCU library not found; tried:\n  "
        f"{tried}\n"
        "build it with `bash install.sh kupl` or set PYQCU_KUPL_LIB")


__all__ = [
    "_LIBRARY_NAMES", "_is_source_checkout", "_library_candidates",
    "library_path",
]
