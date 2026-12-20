"""BiCGStab for a general non-Hermitian Torch operator.

``bistabcg`` iterates until the recurrence residual satisfies
``max(rtol*||b||, atol)`` and returns the solution; ``history`` optionally
collects the residual norms.  The solver never claims a true residual: the
caller must recompute ``||D x - b|| / ||b||`` with the final-precision
operator.  A lucky breakdown is reported, not masked; ``x0`` is an optional
warm start.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu, 2026-12-18):
# Torch `bistabcg` is a **general, matrix-free** BiCGStab (for any supplied
# matvec: full Dirac, Schur, or coarse operator); CUDA/KUPL standalone Clover
# BiCGStab is a hard-coded parity-Schur native solver with different details.
# If iteration counts or residual trajectories disagree on the same problem,
# first align these points:
#   1. Initial guess: Torch defaults to `_torch.randn_like(b)` (global RNG, not
#      reproducible without an explicit seed; `bistabcg_history` uses a zero
#      initial guess). CUDA standalone Clover BiCGStab cold-starts at zero
#      (lattice_clover_bistabcg.h `_run_init`, like QUDA use_init_guess=NO;
#      with `_MG_USE_INIT_GUESS_` x0 is prefilled in the odd half of
#      fermion_out); CUDA Wilson BiCGStab uses a fixed seed=23333 random initial
#      guess (lattice_wilson_bistabcg.h:130); KUPL cold-starts at zero
#      (solve_clover). To reproduce native trajectories pass x0=zeros; to
#      compare iteration counts use the same tolerance and rerun on the same
#      backend; do not reuse Torch iteration counts directly.
#   2. Stopping check: Torch checks `norm(r)` against `_tol` every iteration
#      (absolute tolerance when if_rtol=False! Callers typically pass
#      if_rtol=True to match native relative tolerance); CUDA single-rank checks
#      `dot(r,r)` every 2 iterations and multi-rank stops on the **previous**
#      iteration's residual (one-iteration lag, `convergence_chunk=2`); KUPL
#      computes `global_norm_and_dot(rhat, r)` each cycle and tolerates recurrence
#      residual max(rel_tol,4*eps)*||b||.
#   3. True residual: Torch solvers never recompute the true residual (the
#      caller must); KUPL forces a full true-residual recheck after the loop and
#      throws if it exceeds tolerance; CUDA does not do it inside the solver,
#      relying on the driver/verify.
#   4. Breakdown: Torch raises RuntimeError when |rho|<1e-30 or
#      |<rhat,v>|<1e-30 or |<t,t>|<1e-30 (returns only when t vanishes and
#      ||s||<tol as a lucky breakdown); KUPL throws on non-convergence/breakdown;
#      CUDA has its own restart/fallback.
#   5. Mixed precision lives elsewhere: Torch uses `_mixed_bistabcg.py`; CUDA G40
#      / KUPL `*_CLOVER_MIXED=1` are their own native implementations
#      (different chunk/interval/delta).
# Conclusion: across backends compare only the **independent true residual** and
# solution-vector difference (same tolerance, same final-precision operator); do
# not treat raw iteration counts as equivalent or infer a bug from differing
# counts.
import torch
from time import perf_counter
from typing import Callable, Optional, List
from pyqcu import tools
from pyqcu.torch.tools import norm_many, vdot_many
import pyqcu.cann as _torch


def bistabcg(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor], tol: float = 1e-6, max_iter: int = 1000, x0:  Optional[torch.Tensor] = None, if_rtol: bool = False, verbose: bool = True, history: Optional[List[float]] = None) -> torch.Tensor:
    # BACKEND-DIVERGENCE (initial guess): default is random like CUDA's seed=23333
    # start, but Torch uses the unseeded global RNG; pass x0 explicitly (zeros for
    # KUPL-like cold start, or a seeded generator result) for reproducible tests.
    x = x0.clone() if x0 is not None else _torch.randn_like(b)
    r = b - matvec(x)
    r_norm, b_norm = norm_many((r, b))
    if history is not None:
        history.append(float(r_norm))
    if if_rtol:
        _tol = b_norm*tol
    else:
        _tol = tol
    # BACKEND-DIVERGENCE (tolerance / stopping): if_rtol defaults to False here
    # (absolute tolerance), while native CUDA/KUPL solver tolerances are relative
    # to ||b||.  Callers comparing against native runs must pass if_rtol=True.
    # Torch checks this recurrence residual every iteration; CUDA single-rank checks
    # every 2 iterations and multi-rank uses the previous-iteration residual; KUPL
    # reduces (rhat,r) every iteration and additionally enforces a full true-
    # residual check after the loop.  Never compare raw iteration counts alone.
    if verbose:
        print(f"PYQCU::SOLVER::BISTABCG:\n Norm of b:{b_norm}")
        print(f"PYQCU::SOLVER::BISTABCG:\n Norm of r:{r_norm}")
        print(f"PYQCU::SOLVER::BISTABCG:\n Norm of x0:{tools.norm(x)}")
    if r_norm < _tol:
        print("PYQCU::SOLVER::BISTABCG:\n x0 is just right!")
        return x
    r_tilde = r.clone()
    p = torch.zeros_like(b)
    v = torch.zeros_like(b)
    s = torch.zeros_like(b)
    t = torch.zeros_like(b)
    rho = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    rho_prev = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    start_time = perf_counter()
    # BUGFIX 2026-07-28: always track iter_times to avoid ZeroDivisionError when verbose=False
    iter_times = []
    for i in range(max_iter):
        iter_start_time = perf_counter()
        # BUGFIX 2026-07-28 R2: BiCGStab breakdown detection.
        # rho ≈ 0 means r_tilde ⟂ r (method has lost orthogonality).
        # vdot(r_tilde, v) ≈ 0 is a pivot breakdown (division by zero).
        # vdot(t, t) ≈ 0 means t ≈ 0 (rare lucky breakdown, or stagnation).
        rho = tools.vdot(r_tilde, r)
        if abs(rho) < 1e-30:
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: rho ≈ 0 "
                f"(r_tilde orthogonal to r). The method cannot continue.")
        beta = (rho / rho_prev) * (alpha / omega)
        rho_prev = rho
        p = r + beta * (p - omega * v)
        v = matvec(p)
        rtv = tools.vdot(r_tilde, v)
        if abs(rtv) < 1e-30:
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: vdot(r_tilde, v) ≈ 0 "
                f"(pivot breakdown). The method cannot continue.")
        alpha = rho / rtv
        s = r - alpha * v
        t = matvec(s)
        tts, ts = vdot_many(((t, t), (t, s)))
        if abs(tts) < 1e-30:
            # Lucky breakdown: t = A*s has vanished.  When the shadow residual
            # s is already at or below the target this is convergence, not a
            # failure -- the x + alpha*p update is the solution.  This fires
            # for warm-started solves whose start residual sits just above the
            # target and whose first BiCGStab step overshoots to machine
            # precision; the old unconditional raise turned a converged solve
            # into an exception.
            # BACKEND-DIVERGENCE (breakdown): Torch raises RuntimeError here
            # (unless ||s|| < tol); native CUDA/KUPL breakdown/restart handling
            # differs (KUPL throws; CUDA may restart or return status).  A Torch
            # exception is not evidence of a different operator or bad gauge.
            s_norm = tools.norm(s)
            if s_norm < _tol:
                x = x + alpha * p
                r = s
                r_norm = s_norm
                if history is not None:
                    history.append(float(r_norm))
                if verbose:
                    print(
                        f"PYQCU::SOLVER::BISTABCG:\n Lucky breakdown at "
                        f"iteration {i} with residual {r_norm:.6e}")
                break
            raise RuntimeError(
                f"BiCGStab breakdown at iter {i}: vdot(t, t) ≈ 0 "
                f"(t is zero or near-zero). The method cannot continue.")
        omega = ts / tts
        x = x + alpha * p + omega * s
        r = s - omega * t
        r_norm = tools.norm(r)
        iter_time = perf_counter() - iter_start_time
        iter_times.append(iter_time)
        if history is not None:
            history.append(float(r_norm))
        if verbose:
            # print(f"alpha,beta,omega:{alpha,beta,omega}\n")
            print(
                f"PYQCU::SOLVER::BISTABCG:\n Iteration {i}: Residual = {r_norm:.6e}, Time = {iter_time:.6f} s")
        if r_norm < _tol:
            if verbose:
                print(
                    f"PYQCU::SOLVER::BISTABCG:\n Converged at iteration {i} with residual {r_norm:.6e}")
            break
    else:
        if verbose:
            print("PYQCU::SOLVER::BISTABCG:\n Warning: Maximum iterations reached, may not have converged")
    total_time = perf_counter() - start_time
    # BUGFIX 2026-07-28: guard against empty iter_times and only print stats when verbose
    if verbose and len(iter_times) > 0:
        avg_iter_time = sum(iter_times) / len(iter_times)
        print(f"PYQCU::SOLVER::BISTABCG:\n Performance Statistics:")
        print(f"PYQCU::SOLVER::BISTABCG:\n Total iterations: {len(iter_times)}")
        print(f"PYQCU::SOLVER::BISTABCG:\n Total time: {total_time:.6f} seconds")
        print(
            f"PYQCU::SOLVER::BISTABCG:\n Average time per iteration: {avg_iter_time:.6f} s")
        print(f"PYQCU::SOLVER::BISTABCG:\n Final residual: {r_norm:.2e}")
    return x


def bistabcg_history(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor], tol: float = 1e-6, max_iter: int = 2000, if_rtol: bool = False) -> List[float]:
    """Reproduce BiCGStab per-iteration residual history from zero initial guess
    (returns [||r0||, ||r1||, ...]).

    Consolidated from logs/dev78_2/main.py::_bistabcg_history and
    pyqcu/testing/qcu/multigrid/legacy/reference_benchmark.py::bistabcg_history
    (the legacy suite was deleted on 2026-10-15):
    Provides reference convergence curves for C++ solve paths that output only
    the converged point (same matvec, same BiCGStab algorithm reproduced
    mathematically on torch, zero C++ changes).
    On breakdown, print a notice and return the partial history collected so
    far (no exception, convenient for plotting).
    """
    hist: List[float] = []
    try:
        bistabcg(b, matvec, tol=tol, max_iter=max_iter,
                 x0=_torch.zeros_like(b), if_rtol=if_rtol,
                 verbose=False, history=hist)
    except RuntimeError as e:
        print(f"PYQCU::SOLVER::BISTABCG_HISTORY:\n breakdown: partial history returned ({e})")
    return hist
