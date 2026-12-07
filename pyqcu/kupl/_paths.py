"""Filesystem resolution for the KUPL native library.

This module deliberately has **no** import-time side effects: it does not load
``libqcu.so`` (no ``ctypes.CDLL``) and does not touch MPI.  ``pyqcu --json``
must be able to report whether the KUPL library is installed on a machine where
the binding cannot be imported, and importing :mod:`pyqcu.kupl.qcu` has both
side effects (map the library, and historically query the MPI rank at import).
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


def _library_candidates() -> list[Path]:
    requested = os.environ.get("PYQCU_KUPL_LIB")
    candidates = [Path(requested).expanduser()] if requested else []
    for name in _LIBRARY_NAMES:
        candidates.append(_PACKAGE_DIR / name)
        candidates.append(_PACKAGE_DIR / "build" / name)
        candidates.append(_REPO / "cpp" / "kupl" / "qcu" / name)
        candidates.append(_REPO / "cpp" / "kupl" / "qcu" / "build" / name)
    return candidates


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


__all__ = ["_LIBRARY_NAMES", "_library_candidates", "library_path"]
