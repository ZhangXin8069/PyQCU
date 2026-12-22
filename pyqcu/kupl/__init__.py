"""KUPL CPU backend: ctypes binding and multigrid wrappers.

The native library is an independent C++17 MPI+OpenMP implementation.  The
binding searches package-local ``pyqcu/kupl/libqcu.so`` before ambient
overrides for installed packages, while a source checkout honors
``PYQCU_KUPL_LIB`` first (then the staged copy and C++ build tree).  Importing
this package is lazy; the library is loaded when :mod:`pyqcu.kupl.qcu` is
imported.

The public entry points are:

* :mod:`pyqcu.kupl.qcu` — the flat ``params``/``argv``/``set_ptrs`` ABI;
* :class:`pyqcu.kupl.multigrid.legacy_multigrid.LegacyMultigrid` — a
  lifecycle-safe wrapper around the Legacy-MG solver;
* :class:`pyqcu.kupl.linear_operator.KuplLinearOperator` — the operator
  adapter used by :class:`pyqcu.solver.Krylov`.

A complete native solve is in ``docs/en/usage.md`` section 3.  For the
low-level ABI, an ordinary transaction is ``applyInitQcu`` → operation and
same-slot getters → ``applyEndQcu``; the index must not advance before
``applyEndQcu``.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS = {}


def __getattr__(name):
    if name in {"qcu", "define", "multigrid"}:
        if name not in _LAZY_EXPORTS:
            value = importlib.import_module(f"{__name__}.{name}")
            _LAZY_EXPORTS[name] = value
        return _LAZY_EXPORTS[name]
    if name in {"LegacyMultigrid", "StrictMultigrid"}:
        if name not in _LAZY_EXPORTS:
            module = importlib.import_module(f"{__name__}.multigrid")
            _LAZY_EXPORTS[name] = getattr(module, name)
        return _LAZY_EXPORTS[name]
    raise AttributeError(f"module 'pyqcu.kupl' has no attribute {name!r}")


__all__ = ["LegacyMultigrid", "StrictMultigrid", "define", "multigrid", "qcu"]
