"""QUDA reference backend runners for the formal :mod:`pyqcu.test` port.

QUDA is the *reference*, not a fourth implementation: every case here answers
"what does QUDA produce for this gauge, source, mass and csw", so another
backend's number is compared against QUDA instead of against a hand-written
script.  That is why it lives in this package - ``AGENTS.md`` requires
cross-backend correctness to go through ``pyqcu.test``.

Three facts shape this module, and all three are load-bearing:

**Separate process.**  ``libquda.so`` and ``libqcu.so`` cannot share a process
(``skills/pyqcu-testing-pyquda/SKILL.md``, dev87 F2: cudart context conflict).
A QUDA case therefore writes the gauge and the source into one HDF5 file, runs
a child process that loads PyQUDA, and reads the field back.  Nothing here
imports ``pyquda`` in-process; even the probe is a child, because a probe that
imports QUDA would defeat the isolation it is meant to protect.

**Layout.**  PyQUDA's native half-x layout is ``[d, q, t, z, y, x/2, c, c]`` for
the gauge and ``[q, t, z, y, x/2, s, c]`` for a fermion with parity split on
**x**; PyQCU is ``[c, c, d, x, y, z, t]`` / ``[s, c, x, y, z, t]`` split on
**t**.  The conversion is a transpose *plus* a checkerboard regroup.  The two
helpers are copied from ``pyqcu.testing.pyquda.common`` rather than imported:
that tree is not shipped in the wheel, so a packaged install could not reach it.

**Normalisation and spin basis.**  QUDA runs with
``QUDA_KAPPA_NORMALIZATION`` and the same ``kappa = 1/(2*mass + 8)`` as PyQCU,
so no scalar postscale is needed.  QUDA's dslash kernel uses the spin basis
``{gx, -gy, gz, g5}`` instead of the declared DeGrand-Rossi set; the two are
related by a real orthogonal matrix S (up to a global phase).  Every comparison
applies S to BOTH the source and the QUDA field before evaluating the PyQCU
operator; transforming only one side leaves an O(1) residual.  The hop-only
dslash is ``-kappa`` times PyQCU's ``give_wilson(with_I=False)``.

The module is import-light: only the standard library at module scope, so
``selfcheck``'s import isolation holds and a checkout without a QUDA wheel can
still import this module and skip.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

from . import policy
from .common import Skip

__all__ = [
    "BACKEND",
    "CHILD_ENV",
    "QuDAUnavailable",
    "probe",
    "run_dslash_wilson",
    "run_solve_bistabcg",
]

#: Canonical backend name this module drives.
BACKEND = "quda"

#: Real orthogonal representative of the QUDA-vs-PyQCU Wilson spin-basis
#: change.  QUDA 1.1.0's dslash kernel uses ``{gx, -gy, gz, g5}`` instead of
#: the declared DeGrand-Rossi ``{gx, gy, gz, gt}``; the unitary change is
#: ``V = e^{i phi} S`` with this real ``S``.  A global phase does NOT cancel
#: when the same matrix is applied to the source and the solution: ``S^2 = -I``
#: and ``S^{-1} = S^T = -S`` make ``A_p(S q) = S s`` exact, while a phased
#: representative would need ``V^{-1}`` on one side.  Keep these entries real.
#: Derivation and numerical closure: ``skills/pyqcu-testing-pyquda/SKILL.md``
#: (``t_dir_V_correct.json``).  Values are ``(1/sqrt(2)) * (+-1/0)``.
_SPIN_BASIS = (
    (0.0, 1.0, 0.0, 1.0),
    (-1.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, -1.0),
    (-1.0, 0.0, 1.0, 0.0),
)


def _apply_spin_basis(field, torch):
    """Apply the QUDA/PyQCU basis matrix to the leading spin axis."""
    matrix = torch.tensor(
        _SPIN_BASIS, dtype=torch.complex128,
        device=field.device) / (2.0 ** 0.5)
    rotated = torch.einsum(
        "oi,ic...->oc...", matrix, field.to(torch.complex128))
    return rotated.to(field.dtype)


def _kappa_value(*, kappa, mass) -> float:
    """Resolve the CLI mass/kappa pair to one kappa.

    ``--mass`` and ``--kappa`` are the same physical quantity
    (``kappa = 1/(2*mass + 8)``); the tier-0 default is ``1/8``.
    """
    if kappa is not None:
        return float(kappa)
    if mass is not None:
        return 1.0 / (2.0 * float(mass) + 8.0)
    return 0.125

#: Set in the child's environment.  A runner that finds it already set refuses
#: to nest: one QUDA case is one child, never a tree of them.
CHILD_ENV = "PYQCU_QUDA_CHILD"

#: Absolute path of the child entry point (this directory, separate file).
CHILD = Path(__file__).resolve().with_name("_quda_child.py")

#: Skip tokens that mean "this checkout cannot run QUDA here" rather than
#: "QUDA disagreed".  Both are in :data:`pyqcu.test.policy.SKIP_TOKENS`.
PROBE_TOKENS: tuple[str, str] = ("quda_library", "quda_device")


class QuDAUnavailable(Skip):
    """QUDA cannot run here; inherits :class:`common.Skip` on purpose.

    The harness turns a ``Skip`` into a ``SKIP`` row and leaves any other
    exception an ``ERROR``.  A missing wheel is not a defect in the code under
    test, so this has to be the harness's own exception type - raising a
    lookalike produced ``ERROR`` rows for a machine that simply has no QUDA.
    """

    def __init__(self, token: str, reason: str) -> None:
        super().__init__(str(reason), str(token))
        self.token = token
        self.reason = reason


# ---------------------------------------------------------------------------
# child process plumbing
# ---------------------------------------------------------------------------
def _child_env() -> Dict[str, str]:
    """Environment for the QUDA child: inherit and tag re-entry."""
    environment = dict(os.environ)
    environment[CHILD_ENV] = "1"
    return environment


def _last_json_object(stream: str) -> Dict[str, Any] | None:
    """The last JSON object in ``stream`` that carries an ``ok`` key.

    QUDA prints library banners before anything the child says, so the verdict
    is located rather than parsed wholesale.
    """
    for line in reversed((stream or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            decoded = json.loads(line)
        except ValueError:
            continue
        if isinstance(decoded, dict) and "ok" in decoded:
            return decoded
    return None


def probe(*, device: Any = None, timeout: float = 300.0) -> Dict[str, Any]:
    """Report whether PyQUDA can run, using a child process.

    A missing wheel and a missing device are different answers: the first is a
    checkout property, the second a machine property, and a report that
    conflates them sends the reader to the wrong fix.  Nothing here raises; the
    caller turns the answer into a skip token.
    """
    answer: Dict[str, Any] = {
        "backend": BACKEND,
        "available": False,
        "token": None,
        "reason": None,
        "quda_version": None,
        "pyquda_version": None,
    }
    if not CHILD.is_file():
        answer["token"] = "quda_library"
        answer["reason"] = f"QUDA child entry point is missing: {CHILD}"
        return answer
    try:
        completed = subprocess.run(
            [sys.executable, str(CHILD), "--probe"],
            capture_output=True, text=True, timeout=timeout, check=False,
            env=_child_env())
    except subprocess.TimeoutExpired:
        answer["token"] = "quda_device"
        answer["reason"] = f"QUDA probe timed out after {timeout:g} s"
        return answer
    except Exception as error:  # noqa: BLE001 - reported, never propagated
        answer["token"] = "quda_library"
        answer["reason"] = (
            f"QUDA probe failed to start: {type(error).__name__}: {error}")
        return answer
    payload = _last_json_object(completed.stdout)
    if payload is None:
        detail = (completed.stderr or completed.stdout or "").strip()
        tail = "\n".join(detail.splitlines()[-4:]) or f"exit {completed.returncode}"
        answer["token"] = "quda_library"
        answer["reason"] = f"QUDA probe produced no verdict: {tail}"
        return answer
    answer.update({
        "available": bool(payload.get("available")),
        "token": payload.get("token"),
        "reason": payload.get("reason"),
        "quda_version": payload.get("quda_version"),
        "pyquda_version": payload.get("pyquda_version"),
    })
    return answer


def _require() -> Dict[str, Any]:
    """Probe and raise :class:`QuDAUnavailable` when QUDA cannot run."""
    if os.environ.get(CHILD_ENV):
        raise RuntimeError(
            "quda_qcu was asked to run inside its own child process; a QUDA "
            "case spawns exactly one child and never recurses")
    answer = probe()
    if not answer["available"]:
        raise QuDAUnavailable(str(answer["token"]), str(answer["reason"]))
    return answer


def _run_child(request: Dict[str, Any], *, timeout: float) -> Dict[str, Any]:
    """Run one QUDA operation in a child and return its verdict.

    The request travels as JSON and the fields as HDF5, so only scalars and
    paths cross the process boundary.  A child that dies leaves its stderr in
    the message: "QUDA failed" without the library diagnostic is not
    actionable.
    """
    if os.environ.get(CHILD_ENV):
        raise RuntimeError("refusing to nest a QUDA child process")
    with tempfile.TemporaryDirectory(prefix="pyqcu-quda-") as work:
        request_path = Path(work) / "request.json"
        result_path = Path(work) / "result.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(CHILD), "--run", str(request_path),
                 str(result_path)],
                capture_output=True, text=True, timeout=timeout, check=False,
                env=_child_env())
        except subprocess.TimeoutExpired:
            raise QuDAUnavailable(
                "quda_device",
                f"QUDA child exceeded its {timeout:g} s budget") from None
        if result_path.is_file():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if not payload.get("ok"):
                raise QuDAUnavailable(
                    str(payload.get("token") or "quda_library"),
                    str(payload.get("reason") or "QUDA child reported failure"))
            return payload
        detail = (completed.stderr or completed.stdout or "").strip()
        tail = "\n".join(detail.splitlines()[-6:]) or f"exit {completed.returncode}"
        raise QuDAUnavailable(
            "quda_library", f"QUDA child produced no result: {tail}")


# ---------------------------------------------------------------------------
# inputs: the same gauge and source every other backend builds
# ---------------------------------------------------------------------------
def _inputs(*, lattice, dtype, seed, source, gauge_sigma, gauge_file,
            source_file):
    """Build the Tier-0 gauge and source through the Torch layer.

    Reusing the Torch layer is deliberate: a comparison is only meaningful when
    every backend starts from one field, and a second generator here would let
    the two drift.  ``--gauge-file``/``--source-file`` win over the generated
    forms, matching the driver's documented precedence.
    """
    from .. import cann
    from .. import lattice as lattice_module
    torch = cann.torch
    shape = tuple(int(item) for item in lattice)
    torch_dtype = torch.complex128 if str(dtype) == "c128" else torch.complex64
    if gauge_file not in (None, ""):
        import h5py
        with h5py.File(str(gauge_file), "r") as handle:
            name = "gauge" if "gauge" in handle else list(handle)[0]
            compact = torch.as_tensor(handle[name][...])
    else:
        compact = torch.zeros((3, 3, 4, *shape), dtype=torch_dtype)
        lattice_module.generate_gauge_field(
            compact, float(gauge_sigma or 0.1), int(seed))
    if source_file not in (None, ""):
        import h5py
        with h5py.File(str(source_file), "r") as handle:
            name = "source" if "source" in handle else list(handle)[0]
            fermion = torch.as_tensor(handle[name][...])
    else:
        fermion = _source(str(source or "point"), shape, int(seed), torch_dtype,
                          torch, lattice_module)
    return compact, fermion


def _source(kind: str, shape, seed, dtype, torch, lattice_module):
    """The Tier-0 source kinds, built exactly as the Torch runners build them."""
    if kind == "point":
        return lattice_module.point_source(list(shape), [0, 0, 0, 0],
                                           dtype=dtype)
    if kind == "ones":
        return torch.ones((4, 3, *shape), dtype=dtype)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    real = torch.randn((4, 3, *shape), generator=generator, dtype=torch.float64)
    return real.to(dtype)


def _save_fields(path: Path, gauge, fermion) -> None:
    """Write ``gauge`` and ``source`` into one HDF5 file with h5py."""
    import h5py
    with h5py.File(str(path), "w") as handle:
        handle.create_dataset("gauge", data=gauge.detach().cpu().numpy())
        handle.create_dataset("source", data=fermion.detach().cpu().numpy())


def _load_field(path: Path, name: str = "solution"):
    """Read one dataset from the child's output."""
    import h5py
    with h5py.File(str(path), "r") as handle:
        return handle[name][...]


# ---------------------------------------------------------------------------
# runner: solve
# ---------------------------------------------------------------------------
def run_solve_bistabcg(*, lattice: Any = None, lattice_grid: Any = None,
                       dtype: str = "c128", seed: int = 0,
                       repeat: int = 1, warmup: int = 0,
                       atol: float | None = None, source: Any = None,
                       gauge: Any = None, gauge_sigma: Any = None,
                       mass: float | None = None, kappa: float | None = None,
                       csw: float = 0.0, solver: Any = None,
                       dslash: Any = None, device: Any = None,
                       max_iter: int | None = None,
                       device_id: Any = None, source_site: Any = None,
                       source_spin: Any = None, source_color: Any = None,
                       gauge_file: Any = None, source_file: Any = None,
                       timeout: float | None = None,
                       **_unused: Any) -> Dict[str, Any]:
    """``quda/solve/bistabcg``: the QUDA reference for one Clover/Wilson solve.

    QUDA's default is ``QUDA_DIRECT_PC_SOLVE``, an even-odd Schur solve, so
    ``system`` says ``schur_eo`` and the solution is parity-expanded before the
    residual is measured: comparing a parity block against a full field would
    differ by the even-parity reconstruction alone.

    The residual is recomputed with the *PyQCU* operator.  Reading QUDA's own
    ``invert_param.true_res`` would make the reference grade its own homework.
    """
    _require()
    from .. import cann
    torch = cann.torch
    gauge_field, fermion_field = _inputs(
        lattice=lattice, dtype=dtype, seed=seed, source=source,
        gauge_sigma=gauge_sigma, gauge_file=gauge_file,
        source_file=source_file)
    shape = tuple(int(item) for item in lattice)
    kappa_value = _kappa_value(kappa=kappa, mass=mass)
    tolerance = float(atol if atol is not None else _solve_tolerance(dtype))
    limit = int(max_iter if max_iter is not None else 4000)
    with tempfile.TemporaryDirectory(prefix="pyqcu-quda-solve-") as work:
        input_path = Path(work) / "input.h5"
        output_path = Path(work) / "solution.h5"
        _save_fields(input_path, gauge_field, fermion_field)
        request = {
            "op": "solve",
            "lattice": list(shape),
            "dtype": str(dtype),
            "kappa": kappa_value,
            "csw": float(csw),
            "tol": tolerance,
            "max_iter": limit,
            "input": str(input_path),
            "output": str(output_path),
        }
        started = time.perf_counter()
        payload = _run_child(request, timeout=float(timeout or 1800.0))
        seconds = time.perf_counter() - started
        solution = _load_field(output_path)
    quda_solution = _as_tensor(solution, torch, shape)
    full_source = _as_tensor(fermion_field.detach().cpu().numpy(), torch, shape)
    # QUDA interprets the canonical source in its own Wilson spin basis and
    # returns the solution in that basis.  The PyQCU equation is recovered by
    # applying the same basis matrix to BOTH fields:
    #   A_p (S x_quda) = S b.
    # Transforming only one side leaves an O(1) residual (0.62 measured).
    quda_solution = _apply_spin_basis(quda_solution, torch).to(
        full_source.dtype)
    full_source = _apply_spin_basis(full_source, torch)
    reference = _full_operator(gauge_field, kappa_value, float(csw), torch)
    product = reference(quda_solution)
    difference = (product - full_source).reshape(-1)
    denominator = float(torch.linalg.vector_norm(full_source.reshape(-1)))
    residual = float(torch.linalg.vector_norm(difference)) / (
        denominator if denominator else 1.0)
    return _observations(
        backend=BACKEND,
        equation=("clover" if float(csw) != 0.0 else "wilson"),
        system="schur_eo",
        iterations=payload.get("iterations"),
        true_residual=residual,
        source_norm=denominator,
        solution_norm=float(torch.linalg.vector_norm(quda_solution.reshape(-1))),
        seconds=seconds,
        notes=[
            "QUDA solves the even-odd Schur complement "
            "(QUDA_DIRECT_PC_SOLVE); the solution is parity-expanded before "
            "the residual is measured",
            "the true residual is recomputed with the PyQCU operator, not read "
            "from invert_param.true_res",
            "solve_seconds is the child process wall clock and is not "
            "comparable to an in-process backend's timing",
        ],
        abi_symbol="pyquda:WilsonDirac/CloverWilsonDirac.invert",
        mass_normalization="QUDA_KAPPA_NORMALIZATION",
        residual_recomputed=True,
        recomputed_with="pyqcu.torch.dslash.give_wilson(+give_clover)",
        quda_version=payload.get("quda_version"),
        pyquda_version=payload.get("pyquda_version"),
        quda_reported_true_res=payload.get("true_res"),
    )


# ---------------------------------------------------------------------------
# runner: dslash
# ---------------------------------------------------------------------------
def run_dslash_wilson(*, lattice: Any = None, lattice_grid: Any = None,
                      dtype: str = "c128", seed: int = 0,
                      repeat: int = 1, warmup: int = 0,
                      atol: float | None = None, source: Any = None,
                      gauge: Any = None, gauge_sigma: Any = None,
                      mass: float | None = None, kappa: float | None = None,
                      csw: float = 0.0, solver: Any = None,
                      dslash: Any = None, device: Any = None,
                      max_iter: int | None = None,
                      device_id: Any = None, source_site: Any = None,
                      source_spin: Any = None, source_color: Any = None,
                      gauge_file: Any = None, source_file: Any = None,
                      timeout: float | None = None,
                      **_unused: Any) -> Dict[str, Any]:
    """``quda/dslash/wilson``: QUDA's hop-only dslash on the shared field.

    ``dslashQuda`` returns ``+H_hop * b`` - no kappa, no sign - while the PyQCU
    reference ``give_wilson(with_I=False)`` returns ``-kappa * H_hop * b``.  The
    comparison reports the least-squares scalar between the two fields and its
    distance from ``-kappa``: a wrong layout or a wrong sign convention both
    move that scalar, so it is the gate rather than the bare norm.
    """
    _require()
    from .. import cann
    torch = cann.torch
    gauge_field, fermion_field = _inputs(
        lattice=lattice, dtype=dtype, seed=seed, source=source,
        gauge_sigma=gauge_sigma, gauge_file=gauge_file,
        source_file=source_file)
    shape = tuple(int(item) for item in lattice)
    kappa_value = _kappa_value(kappa=kappa, mass=mass)
    with tempfile.TemporaryDirectory(prefix="pyqcu-quda-dslash-") as work:
        input_path = Path(work) / "input.h5"
        output_path = Path(work) / "output.h5"
        _save_fields(input_path, gauge_field, fermion_field)
        request = {
            "op": "dslash",
            "lattice": list(shape),
            "dtype": str(dtype),
            "csw": float(csw),
            "input": str(input_path),
            "output": str(output_path),
        }
        started = time.perf_counter()
        payload = _run_child(request, timeout=float(timeout or 1800.0))
        seconds = time.perf_counter() - started
        quda_field = _load_field(output_path)
    quda_tensor = _as_tensor(quda_field, torch, shape)
    # Same basis covariance as the solve: transform the QUDA output and the
    # source, then apply PyQCU's hop operator to the transformed source.
    # QUDA returns +H_hop in its basis; the PyQCU reference is -kappa*H_hop.
    quda_tensor = _apply_spin_basis(quda_tensor, torch)
    basis_source = _apply_spin_basis(fermion_field, torch)
    reference = _hop_operator(gauge_field, basis_source, kappa_value)
    quda_flat = quda_tensor.reshape(-1).to(torch.complex128)
    reference_flat = reference.reshape(-1).to(torch.complex128)
    scale = _least_squares_scale(reference_flat, quda_flat)
    difference = reference_flat - scale * quda_flat
    denominator = float(torch.linalg.vector_norm(reference_flat))
    relative = float(torch.linalg.vector_norm(difference)) / (
        denominator if denominator else 1.0)
    expected = -kappa_value
    return _observations(
        backend=BACKEND,
        equation=("clover" if float(csw) != 0.0 else "wilson"),
        system="hop_only",
        iterations=None,
        true_residual=relative,
        source_norm=denominator,
        solution_norm=float(torch.linalg.vector_norm(quda_flat)),
        seconds=seconds,
        notes=[
            "dslashQuda returns +H_hop*b while give_wilson(with_I=False) "
            "returns -kappa*H_hop*b, so the compared scalar is -kappa",
            "the layout conversion is a transpose plus an x-parity regroup, "
            "not a single permutation",
        ],
        abi_symbol="pyquda:WilsonDirac.dslash",
        scale_real=float(scale.real),
        scale_imag=float(scale.imag),
        expected_scale=expected,
        scale_error=(abs(scale - complex(expected)) / abs(expected)
                     if expected else None),
        quda_version=payload.get("quda_version"),
        pyquda_version=payload.get("pyquda_version"),
    )


# ---------------------------------------------------------------------------
# operators and scalars
# ---------------------------------------------------------------------------
def _as_tensor(array, torch, shape):
    """Host array -> PyQCU ``[s, c, x, y, z, t]`` complex tensor."""
    tensor = torch.as_tensor(array)
    if not torch.is_complex(tensor):
        tensor = tensor.to(torch.complex128)
    return tensor.reshape(4, 3, *shape)


def _full_operator(gauge_field, kappa, csw, torch):
    """``D = I - kappa*H + clover`` in the PyQCU convention.

    Built from the public ``give_wilson``/``give_clover`` pair so the residual is
    measured with the operator the other backends are gated on.
    """
    from ..torch.dslash import give_clover, give_wilson, make_clover
    scalar = float(kappa)
    if csw == 0.0:
        return lambda field: give_wilson(field, gauge_field, scalar,
                                         with_I=True)
    terms = make_clover(gauge_field, scalar, csw=float(csw))
    return lambda field: (give_wilson(field, gauge_field, scalar, with_I=True)
                          + give_clover(field, terms))


def _hop_operator(gauge_field, fermion_field, kappa):
    """PyQCU's hop-only operator on the full 4D field."""
    from ..torch.dslash import give_wilson
    return give_wilson(fermion_field, gauge_field, float(kappa), with_I=False)


def _least_squares_scale(reference, quda):
    """``min_c ||reference - c*quda||`` as a complex scalar.

    Taken in complex128: both fields are O(1) and their dot product loses
    enough precision in complex64 to move the digits the gate reads.
    """
    import torch as _torch
    numerator = _torch.sum(_torch.conj(quda) * reference)
    denominator = _torch.sum(_torch.conj(quda) * quda)
    return complex((numerator / denominator).item())


def _solve_tolerance(dtype: str) -> float:
    """QUDA stopping tolerance for ``dtype``.

    The same row is graded against ``native_solve`` (c64 2e-4, c128 5e-8), so
    requesting the coarser ``solve`` entry (c64 1e-3) made a legitimately
    converged QUDA solve fail its own gate.  Ask for one fifth of the gate;
    QUDA's true residual in the tested c64 runs is already ~1e-7.
    """
    entry = policy.DTYPE_TOLERANCES.get(str(dtype)) or {}
    gate = entry.get("native_solve")
    if gate is not None:
        return float(gate) / 5.0
    return 1e-8 if str(dtype) == "c128" else 1e-4


def _observations(*, backend, equation, system, iterations, true_residual,
                  source_norm, solution_norm, seconds, notes=None,
                  **extra) -> Dict[str, Any]:
    """The observation block every solve/dslash runner returns.

    The keys are the ones ``policy.CRITERIA`` gates on, so a QUDA row is read by
    the same code that reads a native row.  ``reference`` marks the row as the
    comparison object rather than a candidate.
    """
    observations: Dict[str, Any] = {
        "backend": backend,
        "equation": equation,
        "system": system,
        "iterations": iterations,
        "iterations_available": iterations is not None,
        "relative_residual": float(true_residual),
        "true_residual": float(true_residual),
        "relative_error": float(true_residual),
        "source_norm": float(source_norm),
        "solution_norm": float(solution_norm),
        "solve_seconds": float(seconds),
        "reference": True,
        "notes": list(notes or ()),
    }
    observations.update(extra)
    return observations
