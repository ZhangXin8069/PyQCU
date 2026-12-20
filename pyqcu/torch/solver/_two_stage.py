"""Two-stage mixed-precision refinement for Torch operators.

The production recipe validated on CUDA/DCU (2026-12-07, L32 c128) is:

1. one complex64 V-cycle / BiCGStab solve on the smeared gauge, then
2. one complex128 BiCGStab warm-started from the upcast c64 solution.

The c64 stage is only a preconditioner: the final c128 solve and its
independent residual remain authoritative.  On L32 c128 4 ranks the c64 stage
cost 14.7 s and cut the c128 solve from 38.5 s to 16.8 s; on the Torch
backend the equivalent small-lattice validation (8^3x16, mass 0.05) cut 17.0 s
to 14.0 s with a solution difference of 7.3e-9.

This module exposes that composition as a library function so the Torch
backend and its drivers do not re-implement it.  Callers provide a factory
that builds the *same* operator in a requested dtype (the operator depends on
the gauge and Clover term, which must be cast consistently); keeping the
factory explicit avoids silently solving two different operators.
"""
# BACKEND-DIVERGENCE (mixed precision semantics, 2026-12-18):
# Two-stage is a solver-level approximation using "two full solves + warm start"
# (full c64 solve -> upcast -> c128 correction), distinct from:
#   * single-solve true mixed Clover BiCGStab (Torch `mixed_bistabcg` / CUDA G40
#     `PYQCU_CLOVER_BISTABCG_MIXED=1` / KUPL `KUPL_CLOVER_MIXED=1`) -- reliable
#     true-residual refresh within one outer loop;
#   * Legacy-MG mixed hierarchies (`PYQCU_MG_COARSE_C64`+`FINE64` / KUPL
#     `--mixed-coarse`) -- outer c128 FGMRES + c64 V-cycle preconditioner;
#   * native CUDA/KUPL `--two-stage` equivalents (mpi/worker.py,
#     kupl_two_stage.py), implemented inside each native solver with default
#     atol/stage parameters that evolve independently from here.
# The three are not interchangeable, and iteration counts/wall-clock are not
# comparable across them; for cross-backend comparison fix the final-precision
# independent true residual and solution-vector relative difference (see
# docs/mixed_precision.md).
# Note: `stage_atol/atol` is an absolute tolerance under default `if_rtol=False`;
# native drivers usually interpret it as relative to ||b||, so pass
# if_rtol=True explicitly and verify the convention when reproducing across
# backends.
from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import pyqcu.cann as _torch

from ._bistabcg import bistabcg

__all__ = ["solve_two_stage"]

#: c64 stage default: deep enough to reach the c64 floor without chasing it
#: (the c64 solution's c128-equivalent Schur residual plateaus near 2e-5).
DEFAULT_STAGE_ATOL = 1.0e-6


def solve_two_stage(
    build_operator: Callable[[Any], Any],
    b: Any,
    *,
    stage_dtype: Any = None,
    final_dtype: Any = None,
    stage_atol: float = DEFAULT_STAGE_ATOL,
    atol: float = 5.0e-10,
    if_rtol: bool = False,
    max_iter: int = 4000,
    stage_max_iter: int = 4000,
    stage_solve: Callable[[Any, Any], Any] | None = None,
    verbose: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Solve ``A x = b`` with a c64 pre-solve and a c128 correction.

    Parameters
    ----------
    build_operator(dtype) -> operator
        Must return an operator exposing ``.matvec`` for the requested dtype.
        The *same* physical operator (same smeared gauge and Clover term) must
        be returned for ``stage_dtype`` and ``final_dtype``; the two-stage
        correction is only valid for a common operator.
    b
        Right-hand side in the final dtype (canonical ``[4,3,x,y,z,t]`` or
        flattened ``[12,x,y,z,t]``).
    stage_dtype/final_dtype
        Default ``torch.complex64`` / ``torch.complex128``.
    stage_atol/atol
        Absolute residual targets for the two stages.  ``atol`` is the
        production tolerance; ``stage_atol`` only needs to reach the c64 floor.
    if_rtol
        ``True`` interprets both tolerances as relative to ``||b||``.
    stage_solve
        Optional replacement for the c64 stage: ``stage_solve(b_stage,
        operator_stage) -> x_stage``.  Drivers use it to plug in a multigrid
        V-cycle (the CUDA production stage 1) instead of plain BiCGStab.

    Returns
    -------
    (x, report)
        ``x`` in the final dtype; ``report`` records iterations, per-stage
        seconds, the c64 solution's residual measured with the *final*
        operator (the real starting point) and the final true residual.
    """
    if stage_dtype is None:
        stage_dtype = _torch.complex64
    if final_dtype is None:
        final_dtype = _torch.complex128
    if stage_dtype == final_dtype:
        raise ValueError("two-stage refinement needs two different dtypes")

    b = b.to(final_dtype)
    if if_rtol:
        b_norm = float(_torch.norm(b.reshape(-1)))
        stage_tol = float(stage_atol) * b_norm
        final_tol = float(atol) * b_norm
    else:
        stage_tol = float(stage_atol)
        final_tol = float(atol)

    op_stage = build_operator(stage_dtype)
    stage_history: list[float] = []
    stage_started = time.perf_counter()
    if stage_solve is not None:
        x_stage = stage_solve(b.to(stage_dtype), op_stage)
    else:
        x_stage = bistabcg(b.to(stage_dtype), op_stage.matvec, tol=stage_tol,
                           max_iter=stage_max_iter, verbose=verbose,
                           history=stage_history)
    stage_seconds = time.perf_counter() - stage_started
    x0 = x_stage.to(final_dtype)

    op_final = build_operator(final_dtype)
    difference = op_final.matvec(x0) - b
    start_residual = float(_torch.norm(difference.reshape(-1)))

    final_history: list[float] = []
    correction_started = time.perf_counter()
    x = bistabcg(b, op_final.matvec, tol=final_tol, max_iter=max_iter,
                 x0=x0, verbose=verbose, history=final_history)
    correction_seconds = time.perf_counter() - correction_started
    remaining = op_final.matvec(x) - b
    final_residual = float(_torch.norm(remaining.reshape(-1)))

    report: Mapping[str, Any] = {
        "stage_dtype": str(stage_dtype),
        "final_dtype": str(final_dtype),
        "stage_atol": float(stage_atol),
        "atol": float(atol),
        "if_rtol": bool(if_rtol),
        "stage_solver": ("custom" if stage_solve is not None else "bicgstab"),
        "stage_iterations": len(stage_history),
        "stage_seconds": stage_seconds,
        "correction_seconds": correction_seconds,
        "stage_residual_in_final_precision": start_residual,
        "correction_iterations": len(final_history),
        "final_true_residual": final_residual,
    }
    return x, dict(report)
