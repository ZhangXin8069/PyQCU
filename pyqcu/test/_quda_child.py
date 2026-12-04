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
    # ``x_axis=3`` makes _evenodd_merge_x's ``t_axis`` 0, so the leading
    # parity axis is the ``0/1`` selector inside the merge loop and prefix is
    # empty.  (Passing 4 would treat the parity axis as a prefix and the T
    # axis as the selector.)  _gauge_from_quda uses 4 because its parity axis
    # follows the direction axis.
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


def _lattice_info(lat, t_boundary=1.0):
    """``LatticeInfo`` with the requested time boundary.

    Tier-0 operators are periodic (``t_boundary=+1``); the four-direction
    boundary probe passes ``-1`` for the anti-periodic time direction.
    """
    from pyquda_utils.core import LatticeInfo
    return LatticeInfo(list(lat), float(t_boundary), 1.0)


def _device_field(value):
    """Host NumPy field -> torch.cuda complex128 for PyQUDA's field objects.

    PyQUDA decides host versus device storage from ``value.location``.  Passing
    a NumPy array makes the field report CPU storage, and ``loadGauge`` /
    ``dslash`` then hand a host pointer to a device kernel (observed as an HSA
    VMFault).  The host contract is complex128 even when the device precision
    is c64; only ``cuda_prec`` may be single.
    """
    import numpy as np
    import torch

    host = np.ascontiguousarray(value, dtype=np.complex128)
    return torch.from_numpy(host).to("cuda")


def _canonical_solution(field):
    """PyQUDA field -> PyQCU ``[spin, color, X, Y, Z, T]`` complex128.

    ``np.asarray(field)`` does not expose the lexicographic host view; the
    supported path is ``latt_info.lexico(field.getHost(), False)``, whose
    result is ``[T, Z, Y, X, spin, color]``.  This mirrors
    ``benchmark_quda_lime_mpi.py::_local_solution_canonical``.
    """
    import numpy as np

    full = field.latt_info.lexico(field.getHost(), False)
    if full.ndim != 6 or full.shape[-2:] != (4, 3):
        raise ValueError(
            f"unexpected lexicographic solution shape {full.shape}")
    return np.ascontiguousarray(full.transpose(4, 5, 3, 2, 1, 0))


def _dirac(lattice_info, kappa, tol, max_iter, csw, precision):
    """Build ``WilsonDirac`` or ``CloverWilsonDirac`` in the KAPPA convention.

    PyQUDA's constructors take a *mass* and derive ``kappa = 1/(2*(mass+4))``.
    The formal runner and the benchmark both use ``QUDA_KAPPA_NORMALIZATION``,
    so convert the requested kappa to the equivalent mass and keep the same
    normalization on both sides.  Passing kappa as a mass (the old behaviour)
    built a different operator whenever kappa != 1/(2(kappa+4)).

    The time boundary comes from ``lattice_info``: PyQUDA's
    ``newQudaGaugeParam`` copies ``LatticeInfo.t_boundary`` into
    ``QudaGaugeParam`` and ``loadGauge`` applies the anti-periodic sign, so the
    plain constructors support both signs and no ``getDslash`` round trip is
    needed.  (``core.getDslash`` takes a *local* lattice and multiplies it by
    the process grid, which would disagree with the full-lattice fields here.)
    """
    from pyquda.dirac import CloverWilsonDirac, WilsonDirac
    from pyquda.enum_quda import QudaMassNormalization, QudaPrecision
    from pyquda.enum_quda import QudaVerbosity
    selected = (QudaPrecision.QUDA_DOUBLE_PRECISION
                if precision == "c128"
                else QudaPrecision.QUDA_SINGLE_PRECISION)
    if kappa <= 0.0:
        raise ValueError(f"QUDA solve needs a positive kappa, got {kappa}")
    mass = 1.0 / (2.0 * float(kappa)) - 4.0
    if csw != 0.0:
        dirac = CloverWilsonDirac(lattice_info, mass, tol, max_iter,
                                  clover_csw=csw)
    else:
        dirac = WilsonDirac(lattice_info, mass, tol, max_iter)
    expected_t = int(getattr(lattice_info, "t_boundary", 1))
    if int(dirac.gauge_param.t_boundary) != expected_t:
        raise RuntimeError(
            f"QUDA t_boundary={int(dirac.gauge_param.t_boundary)} "
            f"!= LatticeInfo {expected_t}")
    dirac.setVerbosity(QudaVerbosity.QUDA_SUMMARIZE)
    dirac.setPrecision(cuda=selected, sloppy=selected, precondition=selected,
                       refinement_sloppy=selected, eigensolver=selected)
    dirac.invert_param.mass_normalization = (
        QudaMassNormalization.QUDA_KAPPA_NORMALIZATION)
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
    t_boundary = float(request.get("t_boundary", 1.0))
    info = _lattice_info(lat, t_boundary)
    dirac = _dirac(info, float(request["kappa"]), float(request["tol"]),
                   int(request["max_iter"]), float(request["csw"]),
                   str(request["dtype"]))
    from pyquda.field import LatticeFermion, LatticeGauge
    gauge_q = _gauge_to_quda(np.asarray(gauge), lat)
    source_q = _fermion_to_quda(np.asarray(source), lat)
    # ``LatticeGauge``/``LatticeFermion`` take the ``LatticeInfo`` first; a bare
    # array lands in that slot and the field then reports
    # ``'numpy.ndarray' object has no attribute 'Ns'``.
    dirac.loadGauge(LatticeGauge(info, 4, _device_field(gauge_q)))
    solution = dirac.invert(LatticeFermion(info, _device_field(source_q)))
    pyqcu_field = _canonical_solution(solution)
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
    t_boundary = float(request.get("t_boundary", 1.0))
    info = _lattice_info(lat, t_boundary)
    # The hop-only dslash is independent of kappa and of the clover term;
    # build a plain WilsonDirac with the tier-0 default kappa (1/8).
    dirac = _dirac(info, 0.125, 1e-12, 1, 0.0, str(request["dtype"]))
    from pyquda.field import LatticeFermion, LatticeGauge
    gauge_q = _gauge_to_quda(np.asarray(gauge), lat)
    source_q = _fermion_to_quda(np.asarray(source), lat)
    dirac.loadGauge(LatticeGauge(info, 4, _device_field(gauge_q)))
    # PyQUDA's ``dslash(x, parity=...)`` second positional argument is a
    # QudaParity, not a QudaDagType.  ``QUDA_DAG_NO`` is 0, which equals
    # ``QUDA_EVEN_PARITY``, so passing it silently computed only the even
    # half and left the odd half zero.  The dagger choice lives in
    # ``invert_param.dagger`` (QUDA_DAG_NO by default); omit the parity so
    # both halves are computed.
    dirac.invert_param.dagger = QudaDagType.QUDA_DAG_NO
    result = dirac.dslash(LatticeFermion(info, _device_field(source_q)))
    pyqcu_field = _canonical_solution(result)
    with h5py.File(str(output), "w") as handle:
        handle.create_dataset("solution", data=pyqcu_field)
    return {
        "ok": True,
        "quda_version": getattr(pyquda, "__version__", None),
        "pyquda_version": getattr(pyquda, "__version__", None),
    }


_OPERATIONS = {"solve": _solve, "dslash": _dslash}


def _enable_torch_uint16_compat() -> None:
    """Patch the unsigned dtypes missing from torch < 2.3 for PyQUDA.

    ``pyquda_comm.array.arrayDType`` builds a NumPy-to-torch map containing
    ``numpy.uint16/uint32/uint64`` and evaluates it while importing.  The AC9R
    DTK venv ships torch 2.1.0, which has none of those attributes, so the
    import dies before QUDA starts (uint16 first, then uint32).  The map is
    only consulted for array dtypes; these cases use complex64/complex128
    exclusively, so mapping the unused unsigned entries to existing integer
    dtypes is safe.  A real torch >= 2.3 build is left untouched.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001 - the probe reports the real failure
        return
    for name, fallback in (("uint16", torch.int16),
                           ("uint32", torch.int32),
                           ("uint64", torch.int64)):
        if not hasattr(torch, name):
            setattr(torch, name, fallback)


def main(argv: list[str] | None = None) -> int:
    """``--probe`` or ``--run REQUEST RESULT``."""
    _enable_torch_uint16_compat()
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
        import traceback

        traceback.print_exc()
        _write(result_path, {
            "ok": False, "token": "quda_library",
            "reason": f"{type(error).__name__}: {error}"})
        return 0
    _write(result_path, payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
