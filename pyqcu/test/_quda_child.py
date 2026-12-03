"""QUDA child process: the only place in ``pyqcu.test`` that imports ``pyquda``.

``libquda.so`` and ``libqcu.so`` cannot share a process (dev87 F2: cudart
context conflict), so every QUDA case in :mod:`pyqcu.test.quda_qcu` runs here.
The parent writes one HDF5 file holding ``gauge`` and ``source``, this process
runs QUDA on it and writes ``solution`` back, and the parent recomputes the
residual with the PyQCU operator.

Deliberately not part of the ``pyqcu.test`` import graph: it is executed as a
script (``python _quda_child.py --probe``), never imported by the parent, so
neither ``pyquda`` nor ``torch`` is pulled into a process that holds
``libqcu.so``.

Layout conversion is transcribed from ``pyqcu.testing.pyquda.common`` rather
than imported: that tree is not shipped in the wheel, so a packaged install
could not reach it.  The docstrings there are the reference for the two
functions below - PyQUDA is ``[d, q, t, z, y, x/2, c, c]`` /
``[q, t, z, y, x/2, s, c]`` with parity on **x**, PyQCU is
``[c, c, d, x, y, z, t]`` / ``[s, c, x, y, z, t]`` with parity on **t**.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

__all__ = ["main"]


# ---------------------------------------------------------------------------
# verdicts
# ---------------------------------------------------------------------------
def _emit(payload: dict) -> None:
    """Print one JSON verdict.  QUDA banners may precede it; the parent reads
    the last object, so a single line at the end is the contract."""
    print(json.dumps(payload), flush=True)


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# layout: transpose + checkerboard regroup
# ---------------------------------------------------------------------------
def _evenodd_split_x(array, lat, x_axis: int):
    """``arr[.., T, Z, Y, X, ..] -> arr[.., q, T, Z, Y, X/2, ..]``.

    ``q=0`` is ``(x+y+z+t) % 2 == 0``, the convention both PyQUDA's
    ``field.lexico`` and QUDA use.
    """
    import numpy as np
    Lx, Ly, Lz, Lt = lat
    t_axis = x_axis - 3
    prefix = array.shape[:t_axis]
    suffix = array.shape[x_axis + 1:]
    T, Z, Y = array.shape[t_axis], array.shape[t_axis + 1], array.shape[t_axis + 2]
    x = np.arange(Lx)
    even = np.flatnonzero(x % 2 == 0)
    odd = np.flatnonzero(x % 2 == 1)
    out = np.zeros(prefix + (2, T, Z, Y, Lx // 2) + suffix, dtype=array.dtype)
    lead = (slice(None),) * t_axis
    trail = (slice(None),) * len(suffix)
    for t in range(T):
        for z in range(Z):
            for y in range(Y):
                source = array[lead + (t, z, y, slice(None)) + trail]
                # X is axis ``t_axis`` of ``source``, not the last axis: for a
                # gauge field ``source`` is ``[d, X, c, c]``, so an ellipsis
                # form would slice the colour axis and index past its size 3.
                axis = t_axis
                if (y + z + t) % 2 == 0:
                    out[lead + (0, t, z, y, slice(None)) + trail] = np.take(
                        source, even, axis=axis)
                    out[lead + (1, t, z, y, slice(None)) + trail] = np.take(
                        source, odd, axis=axis)
                else:
                    out[lead + (0, t, z, y, slice(None)) + trail] = np.take(
                        source, odd, axis=axis)
                    out[lead + (1, t, z, y, slice(None)) + trail] = np.take(
                        source, even, axis=axis)
    return out


def _evenodd_merge_x(array, lat, x_axis: int):
    """Inverse of :func:`_evenodd_split_x` (``x_axis`` is the restored X axis)."""
    import numpy as np
    Lx, Ly, Lz, Lt = lat
    t_axis = x_axis - 3
    prefix = array.shape[:t_axis]
    suffix = array.shape[t_axis + 5:]
    T, Z, Y = array.shape[t_axis + 1], array.shape[t_axis + 2], array.shape[t_axis + 3]
    x = np.arange(Lx)
    even = np.flatnonzero(x % 2 == 0)
    odd = np.flatnonzero(x % 2 == 1)
    out = np.zeros(prefix + (T, Z, Y, Lx) + suffix, dtype=array.dtype)
    lead = (slice(None),) * t_axis
    trail = (slice(None),) * len(suffix)
    for t in range(T):
        for z in range(Z):
            for y in range(Y):
                if (y + z + t) % 2 == 0:
                    out[lead + (t, z, y, even) + trail] = array[
                        lead + (0, t, z, y, slice(None)) + trail]
                    out[lead + (t, z, y, odd) + trail] = array[
                        lead + (1, t, z, y, slice(None)) + trail]
                else:
                    out[lead + (t, z, y, even) + trail] = array[
                        lead + (1, t, z, y, slice(None)) + trail]
                    out[lead + (t, z, y, odd) + trail] = array[
                        lead + (0, t, z, y, slice(None)) + trail]
    return out


def _gauge_to_quda(pyqcu_gauge, lat):
    """PyQCU ``[3, 3, 4, X, Y, Z, T]`` -> PyQUDA ``[4, 2, T, Z, Y, X/2, 3, 3]``."""
    import numpy as np
    transposed = np.ascontiguousarray(
        np.transpose(pyqcu_gauge, (2, 6, 5, 4, 3, 0, 1)))
    return _evenodd_split_x(transposed, lat, x_axis=4)


def _gauge_from_quda(quda_gauge, lat):
    """PyQUDA ``[4, 2, T, Z, Y, X/2, 3, 3]`` -> PyQCU ``[3, 3, 4, X, Y, Z, T]``."""
    import numpy as np
    merged = _evenodd_merge_x(quda_gauge, lat, x_axis=4)
    return np.ascontiguousarray(np.transpose(merged, (5, 6, 0, 4, 3, 2, 1)))


def _fermion_to_quda(pyqcu_fermion, lat):
    """PyQCU ``[4, 3, X, Y, Z, T]`` -> PyQUDA ``[2, T, Z, Y, X/2, 4, 3]``."""
    import numpy as np
    transposed = np.ascontiguousarray(
        np.transpose(pyqcu_fermion, (5, 4, 3, 2, 0, 1)))
    return _evenodd_split_x(transposed, lat, x_axis=3)


def _fermion_from_quda(quda_fermion, lat):
    """PyQUDA ``[2, T, Z, Y, X/2, 4, 3]`` -> PyQCU ``[4, 3, X, Y, Z, T]``."""
    import numpy as np
    merged = _evenodd_merge_x(quda_fermion, lat, x_axis=3)
    return np.ascontiguousarray(np.transpose(merged, (4, 5, 3, 2, 1, 0)))


# ---------------------------------------------------------------------------
# QUDA objects
# ---------------------------------------------------------------------------
def _array_backend() -> str:
    """Array backend for PyQUDA: ``torch`` unless the caller says otherwise.

    Torch is the only working choice on this DCU stack.  ``cupy-rocm-5-0``
    requires the ``hip_4.3`` symbol version and DTK's ``libamdhip64.so.5``
    exports a ``HIP`` node instead, so the import dies with
    ``version 'hip_4.3' not found``
    (``skills/pyqcu-env-ac9r/SKILL.md`` §6).  The override exists for a machine
    where CuPy does work; it is not a fallback, it fails loudly on a bad value.
    """
    import os
    value = os.environ.get("PYQCU_QUDA_ARRAY_BACKEND", "torch").strip().lower()
    if value not in ("torch", "cupy"):
        raise RuntimeError(
            "PYQCU_QUDA_ARRAY_BACKEND must be 'torch' or 'cupy', "
            f"got {value!r}")
    return value


def _start(grid=None, lattice=None) -> None:
    """Start QUDA with the torch array backend.

    A bare ``pyquda.init()`` picks CuPy on a ROCm build and dies on the
    ``hip_4.3`` ABI; the backend has to be named.
    """
    import pyquda
    kwargs = {
        "backend": _array_backend(),
        "enable_nvshmem": False,
        "enable_p2p": False,
        "enable_tuning": False,
        "enable_device_memory_pool": False,
        "enable_pinned_memory_pool": False,
    }
    if grid is not None:
        kwargs["grid_size"] = [int(item) for item in grid]
    if lattice is not None:
        kwargs["latt_size"] = [int(item) for item in lattice]
    pyquda.init(**kwargs)


def _lattice_info(lat):
    """``LatticeInfo`` with the pyqcu-compatible periodic time boundary.

    ``t_boundary`` stays at its default ``+1``: PyQCU's tier-0 operator is
    periodic in time, and setting an anti-periodic boundary here would make the
    two sides solve different theories.
    """
    from pyquda_utils.core import LatticeInfo
    return LatticeInfo(list(lat))


def _dirac(lattice_info, kappa, tol, max_iter, csw, precision):
    """Build ``WilsonDirac`` or ``CloverWilsonDirac`` with the anchored mass
    normalisation.

    ``QUDA_MASS_NORMALIZATION`` plus a direct ``invertQuda`` call is the
    documented convention: the PyQCU solution is then ``(m + 4)`` times QUDA's
    for a solve and ``-kappa`` times QUDA's for the hop-only dslash.
    """
    from pyquda.dirac import CloverWilsonDirac, WilsonDirac
    from pyquda.enum_quda import QudaMassNormalization, QudaPrecision
    from pyquda.enum_quda import QudaVerbosity
    selected = (QudaPrecision.QUDA_DOUBLE_PRECISION
                if precision == "c128"
                else QudaPrecision.QUDA_SINGLE_PRECISION)
    if csw != 0.0:
        dirac = CloverWilsonDirac(lattice_info, kappa, tol, max_iter,
                                  clover_csw=csw)
    else:
        dirac = WilsonDirac(lattice_info, kappa, tol, max_iter)
    dirac.setVerbosity(QudaVerbosity.QUDA_SUMMARIZE)
    dirac.setPrecision(cuda=selected, sloppy=selected, precondition=selected,
                       refinement_sloppy=selected, eigensolver=selected)
    dirac.invert_param.mass_normalization = (
        QudaMassNormalization.QUDA_MASS_NORMALIZATION)
    dirac.invert_param.compute_true_res = 1
    return dirac


def _scalar(value, default=None):
    """QUDA exposes per-shift arrays; a single solve lives in slot zero."""
    if value is None:
        return default
    try:
        if len(value) and not isinstance(value, (str, bytes)):
            return value[0]
    except TypeError:
        pass
    return value


# ---------------------------------------------------------------------------
# operations
# ---------------------------------------------------------------------------
def _probe() -> int:
    """Answer whether PyQUDA can run here, as one JSON verdict."""
    answer = {
        "ok": False, "available": False, "token": None, "reason": None,
        "quda_version": None, "pyquda_version": None,
    }
    try:
        import pyquda
    except Exception as error:  # noqa: BLE001 - the verdict *is* the report
        answer.update(available=False, token="quda_library",
                      reason=f"import pyquda failed: {type(error).__name__}: {error}")
        _emit(answer)
        return 0
    answer["pyquda_version"] = getattr(pyquda, "__version__", None)
    try:
        import pyquda_utils  # noqa: F401
    except Exception as error:  # noqa: BLE001
        answer.update(available=False, token="quda_library",
                      reason=(f"import pyquda_utils failed: "
                              f"{type(error).__name__}: {error}"))
        _emit(answer)
        return 0
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        answer.update(available=False, token="quda_device",
                      reason=f"import torch failed: {type(error).__name__}: {error}")
        _emit(answer)
        return 0
    if not torch.cuda.is_available():
        answer.update(available=False, token="quda_device",
                      reason="torch.cuda.is_available() is False")
        _emit(answer)
        return 0
    try:
        _start()
    except Exception as error:  # noqa: BLE001
        answer.update(available=False, token="quda_device",
                      reason=(f"pyquda.init() failed: "
                              f"{type(error).__name__}: {error}"))
        _emit(answer)
        return 0
    answer.update(ok=True, available=True)
    _emit(answer)
    return 0


def _solve(request: dict, output: Path) -> dict:
    """Run one even-odd solve and write ``solution`` (parity expanded)."""
    import numpy as np
    import h5py
    import pyquda
    lat = [int(item) for item in request["lattice"]]
    with h5py.File(request["input"], "r") as handle:
        gauge = handle["gauge"][...]
        source = handle["source"][...]
    # ``init`` must precede any lattice object; ``LatticeInfo`` alone does not
    # start QUDA.  The array backend is named because a bare init picks CuPy.
    _start(lattice=lat)
    info = _lattice_info(lat)
    dirac = _dirac(info, float(request["kappa"]), float(request["tol"]),
                   int(request["max_iter"]), float(request["csw"]),
                   str(request["dtype"]))
    from pyquda.field import LatticeFermion, LatticeGauge
    gauge_q = _gauge_to_quda(np.asarray(gauge), lat)
    source_q = _fermion_to_quda(np.asarray(source), lat)
    # ``LatticeGauge``/``LatticeFermion`` take the ``LatticeInfo`` first; a bare
    # array lands in that slot and the field then reports
    # ``'numpy.ndarray' object has no attribute 'Ns'``.
    dirac.loadGauge(LatticeGauge(info, value=gauge_q))
    solution = dirac.invert(LatticeFermion(info, value=source_q))
    expanded = solution.lexico() if hasattr(solution, "lexico") else solution
    field = np.asarray(expanded)
    # ``LatticeFermion.lexico()`` is ``[T, Z, Y, X, s, c]`` (no parity axis);
    # the split layout is ``[q, T, Z, Y, X/2, s, c]``.  Merge whichever we got.
    if field.ndim == 6:
        pyqcu_field = np.ascontiguousarray(
            np.transpose(field, (4, 5, 3, 2, 1, 0)))
    else:
        pyqcu_field = _fermion_from_quda(field, lat)
    with h5py.File(str(output), "w") as handle:
        handle.create_dataset("solution", data=pyqcu_field)
    return {
        "ok": True,
        "iterations": _scalar(dirac.invert_param.iter),
        "true_res": _scalar(dirac.invert_param.true_res),
        "quda_version": getattr(pyquda, "__version__", None),
        "pyquda_version": getattr(pyquda, "__version__", None),
    }


def _dslash(request: dict, output: Path) -> dict:
    """Run one hop-only dslash and write ``solution``."""
    import numpy as np
    import h5py
    import pyquda
    from pyquda.enum_quda import QudaDagType
    lat = [int(item) for item in request["lattice"]]
    with h5py.File(request["input"], "r") as handle:
        gauge = handle["gauge"][...]
        source = handle["source"][...]
    _start(lattice=lat)
    info = _lattice_info(lat)
    dirac = _dirac(info, 0.0, 1e-12, 1, float(request["csw"]),
                   str(request["dtype"]))
    from pyquda.field import LatticeFermion, LatticeGauge
    gauge_q = _gauge_to_quda(np.asarray(gauge), lat)
    source_q = _fermion_to_quda(np.asarray(source), lat)
    dirac.loadGauge(LatticeGauge(info, value=gauge_q))
    # ``QUDA_DAG_NO``: the hop operator without the daggered branch, which is
    # what ``give_wilson(with_I=False)`` builds.
    result = dirac.dslash(LatticeFermion(info, value=source_q),
                          QudaDagType.QUDA_DAG_NO)
    field = np.asarray(result)
    if field.ndim == 6:
        pyqcu_field = np.ascontiguousarray(
            np.transpose(field, (4, 5, 3, 2, 1, 0)))
    else:
        pyqcu_field = _fermion_from_quda(field, lat)
    with h5py.File(str(output), "w") as handle:
        handle.create_dataset("solution", data=pyqcu_field)
    return {
        "ok": True,
        "quda_version": getattr(pyquda, "__version__", None),
        "pyquda_version": getattr(pyquda, "__version__", None),
    }


_OPERATIONS = {"solve": _solve, "dslash": _dslash}


def main(argv: list[str] | None = None) -> int:
    """``--probe`` or ``--run REQUEST RESULT``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--run", nargs=2, metavar=("REQUEST", "RESULT"))
    arguments = parser.parse_args(argv)
    if arguments.probe:
        return _probe()
    if not arguments.run:
        parser.error("either --probe or --run REQUEST RESULT is required")
    request_path, result_path = (Path(item) for item in arguments.run)
    output_key = "output"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    operation = _OPERATIONS.get(str(request.get("op")))
    if operation is None:
        _write(result_path, {"ok": False, "token": "not_implemented",
                             "reason": f"unknown QUDA operation "
                                       f"{request.get('op')!r}"})
        return 0
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            payload = operation(request, Path(str(request[output_key])))
    except Exception as error:  # noqa: BLE001 - the verdict *is* the report
        _write(result_path, {
            "ok": False, "token": "quda_library",
            "reason": f"{type(error).__name__}: {error}"})
        return 0
    _write(result_path, payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
