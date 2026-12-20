"""Reliable-update mixed-precision BiCGStab (QUDA-style sloppy solve).

The outer solution is accumulated in the high precision; each chunk runs a
sloppy (``low_dtype``) BiCGStab recurrence on a low-precision copy of the same
operator, then refreshes the true residual with the high-precision operator
and restarts the low recurrence from the upcast high solution.  This is the
single-solve pattern QUDA uses for ``cuda_prec``/``sloppy_prec`` BiCGStab:
the expensive Krylov vectors live in the sloppy precision, while the
authoritative residual and solution stay in the high precision.

Unlike the two-stage recipe, this does not require a complete sloppy solve
before the first high-precision correction; the chunk size bounds drift.
"""
# BACKEND-DIVERGENCE (mixed-precision BiCGStab, 2026-12-18):
# This module's "single-solve true mixed precision" approach (c64 sloppy Krylov
# recurrence + c128 solution and reliable true-residual refresh/finalization)
# matches the goals of CUDA standalone G40 (applyCloverBistabCgQcu +
# PYQCU_CLOVER_BISTABCG_MIXED=1) and KUPL `KUPL_CLOVER_MIXED=1`, but the three
# implementations/trigger strategies differ, so iteration counts cannot be
# inferred across backends:
#   * Torch (this file): sloppy runs `chunk` (default 70) iterations, then does
#     one high-precision true-residual refresh and restarts sloppy recurrence;
#     operators are built once per dtype by `build_operator(dtype)`.
#   * CUDA G40: c64 mirror LatticeSet<float> + c128 solution/true residual;
#     refresh interval `PYQCU_CLOVER_BISTABCG_MIXED_INTERVAL` defaults to 48,
#     criterion `PYQCU_CLOVER_BISTABCG_MIXED_DELTA` defaults to 1e-5
#     (lattice_clover_bistabcg.h).
#   * KUPL: separate c64 `LatticeSet<float>` mirror, `KUPL_CLOVER_MIXED_DELTA`
#     defaults to 0.1 (lattice_solver.cpp), with different trigger/finalization
#     logic.
# Measured comparison (docs/mixed_precision.md): 4^3x8 c128 smoke Torch 60 it vs
# KUPL 33 it, solution relative difference 5.545e-6, both sides' independent
# true residual PASS; L24 4-rank CUDA full 25 it vs mixed 32 c64 it, solution
# difference 6.795e-9. Thus "different iteration counts, same physical solution"
# is normal.
# When comparing, always recompute the true residual (relative to ||b||) with
# the final-precision operator and compute the solution-vector relative
# difference; do not judge consistency from sloppy iteration counts or
# per-iteration residual trajectories. This module is distinct from Legacy-MG
# mixed hierarchies (`LatticeCloverMultigrid::run_mixed()` /
# `PYQCU_MG_COARSE_C64` / `--mixed-coarse`) (an I31 severe test-bug correction);
# never conflate them as "mixed-precision BiCGStab".
# See docs/mixed_precision.md and skills/pyqcu-solver/SKILL.md.

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable, Optional

import pyqcu.cann as _torch
from pyqcu import tools

from ._bistabcg import bistabcg

__all__ = ["DEFAULT_MIXED_CHUNK", "mixed_bistabcg"]

#: Low-precision iterations between high-precision true-residual refreshes.
#: Tuned on 8^3x16 and 16^3x32 Clover solves: 70 keeps the sloppy iteration
#: count close to the full c128 count while still cutting the wall time.
#: BACKEND-DIVERGENCE (refresh cadence): Torch uses this fixed iteration chunk
#: (70); CUDA native uses interval 48 / delta 1e-5 (env-overridable) and KUPL
#: uses delta 0.1 trigger; the same chunk changes sloppy/refresh counts without
#: changing the high-precision final tolerance.  Do not align Torch iteration
#: counts with native mixed runs by tuning only this constant.
DEFAULT_MIXED_CHUNK = 70


def _norm(value: Any) -> float:
    return float(tools.norm(value))


def mixed_bistabcg(
    b: Any,
    build_operator: Callable[[Any], Any],
    *,
    low_dtype: Any = None,
    high_dtype: Any = None,
    tol: float = 1e-8,
    if_rtol: bool = True,
    max_iter: int = 2000,
    chunk: int = DEFAULT_MIXED_CHUNK,
    x0: Optional[Any] = None,
    verbose: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Solve ``A x = b`` with a sloppy recurrence + high-precision refresh.

    Parameters
    ----------
    b
        Right-hand side in the high precision.
    build_operator(dtype) -> operator
        Builds the *same* physical operator in the requested dtype; the
        operator must expose ``.matvec``.  Both operators are built once.
    low_dtype / high_dtype
        Default ``torch.complex64`` / the dtype of ``b``.
    tol / if_rtol
        Relative residual target (``if_rtol`` default True):
        ``||b - A x|| / ||b|| <= tol`` evaluated with the high operator.
    chunk
        Sloppy iterations between high-precision residual refreshes.
    x0
        Optional warm start (high precision).

    Returns
    -------
    (x, report)
        ``x`` in the high precision; ``report`` has the high-precision
        residual history, total sloppy iterations, refresh count and the
        wall time split between the sloppy recurrence and the high
        matvec/refresh.
    """
    high = high_dtype if high_dtype is not None else b.dtype
    low = low_dtype if low_dtype is not None else _torch.complex64
    if int(chunk) < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if int(max_iter) < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    op_low = build_operator(low)
    op_high = build_operator(high)
    b_high = b.to(high)
    b_low = b.to(low)
    x_high = (x0.to(high).clone() if x0 is not None
              else _torch.zeros_like(b_high))
    b_norm = _norm(b_high)
    target = (tol * b_norm) if if_rtol else float(tol)

    refresh_start = perf_counter()
    residual = b_high - op_high.matvec(x_high)
    refresh_seconds = perf_counter() - refresh_start
    r_norm = _norm(residual)
    history = [r_norm]
    sloppy_seconds = 0.0
    iterations = 0
    refreshes = 1
    breakdown = None

    if verbose:
        print(f"PYQCU::SOLVER::MIXED_BISTABCG:\n ||b||={b_norm:.6e} "
              f"target={target:.3e} chunk={chunk}", flush=True)

    while r_norm > target and iterations < int(max_iter):
        x_low_start = x_high.to(low)
        run = min(int(chunk), int(max_iter) - iterations)
        sloppy_history: list[float] = []
        sloppy_start = perf_counter()
        try:
            x_low_new = bistabcg(
                b_low, op_low.matvec, tol=0.0, max_iter=run,
                x0=x_low_start, if_rtol=False, verbose=False,
                history=sloppy_history)
        except RuntimeError as error:  # sloppy breakdown: hand over to high
            breakdown = str(error)
            x_low_new = x_low_start
            run = 0
        sloppy_seconds += perf_counter() - sloppy_start
        if run and sloppy_history:
            iterations += len(sloppy_history) - 1
        x_high = x_high + (x_low_new - x_low_start).to(high)

        refresh_start = perf_counter()
        residual = b_high - op_high.matvec(x_high)
        refresh_seconds += perf_counter() - refresh_start
        refreshes += 1
        r_norm = _norm(residual)
        history.append(r_norm)
        if verbose:
            print(f"PYQCU::SOLVER::MIXED_BISTABCG:\n refresh {refreshes}: "
                  f"iters={iterations} residual={r_norm:.6e}", flush=True)
        if breakdown is not None:
            break
        # The sloppy recurrence has a c64 floor; once it stalls (or gets close),
        # finish with the high-precision solver from the current iterate.  This
        # is the reliable-update hand-over QUDA performs near convergence.
        previous = history[-2] if len(history) > 1 else r_norm
        improvement = previous / max(r_norm, 1.0e-300)
        if r_norm > target and (r_norm <= 1.0e-6 * b_norm or improvement < 1.1):
            remaining_history: list[float] = []
            start = perf_counter()
            x_high = bistabcg(
                b_high, op_high.matvec, tol=target,
                max_iter=max(int(max_iter) - iterations, 1), x0=x_high,
                if_rtol=False, verbose=False, history=remaining_history)
            refresh_seconds += perf_counter() - start
            if remaining_history:
                iterations += len(remaining_history) - 1
            residual = b_high - op_high.matvec(x_high)
            r_norm = _norm(residual)
            history.append(r_norm)
            break

    if breakdown is not None:
        # Fall back to a high-precision solve from the current iterate; this
        # keeps the result authoritative instead of returning a broken sloppy
        # state.
        remaining = int(max_iter) - iterations
        remaining_history: list[float] = []
        start = perf_counter()
        x_high = bistabcg(
            b_high, op_high.matvec, tol=target, max_iter=max(remaining, 1),
            x0=x_high, if_rtol=False, verbose=False,
            history=remaining_history)
        refresh_seconds += perf_counter() - start
        if remaining_history:
            iterations += len(remaining_history) - 1
        residual = b_high - op_high.matvec(x_high)
        r_norm = _norm(residual)
        history.append(r_norm)

    report = {
        "solver": "mixed_bistabcg",
        "low_dtype": str(low),
        "high_dtype": str(high),
        "chunk": int(chunk),
        "iterations": int(iterations),
        "refreshes": int(refreshes),
        "residual_history": history,
        "true_residual": r_norm,
        "relative_true_residual": (0.0 if b_norm == 0.0 else r_norm / b_norm),
        "converged": bool(r_norm <= target),
        "sloppy_seconds": sloppy_seconds,
        "refresh_seconds": refresh_seconds,
        "breakdown": breakdown,
    }
    return x_high, report
