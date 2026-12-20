"""Minimal-residual (MR) smoothing.

``mr`` applies fixed-step minimal-residual updates for a Hermitian or
non-Hermitian operator (``matvec_dag`` defaults to ``matvec``).  It is used as
the smoother inside the multigrid hierarchy and is also available as a
standalone iterative solver; ``omega`` overrides the step size.
"""
# BACKEND-DIVERGENCE (smoother, 2026-12-18):
# This function is Torch's general MR smoothing/iteration implementation; native
# CUDA `mr_smooth` in `lattice_clover_multigrid.h` and KUPL MR/Chebyshev
# smoothers in `mg_arithmetic.hpp` implement their own kernel/vectorization
# paths inside the MG loop (different step size/guards/residual update timing).
# `omega` damping and the `matvec_dag=None` self-adjoint assumption are also
# Torch calling conventions: for a non-self-adjoint operator you must pass
# matvec_dag explicitly (e.g. gamma5*A*gamma5 for the full Wilson operator),
# otherwise iterations diverge -- a common cause of numerical "blow-up", not a
# native implementation bug. When comparing Torch and native MG, smoothing
# behavior/count and step size differ, so iteration counts cannot be inferred
# across them; judge by independent true residual and solution difference on
# the same operator.
# See docs/kupl_vs_cuda_algorithms_20261114.md §6 (MR definition consistency
# check).
import torch
from time import perf_counter
from typing import Callable, Optional, List
from pyqcu import tools
import pyqcu.cann as _torch


def mr(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor],
       tol: float = 1e-6, max_iter: int = 1000, x0: Optional[torch.Tensor] = None,
       matvec_dag: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
       omega: float = 1.0, if_rtol: bool = False, verbose: bool = True,
       history: Optional[List[float]] = None) -> torch.Tensor:
    """MR (minimal-residual) solver -- non-Krylov smoothing/solve iteration for
    non-symmetric operators.

    Algorithm follows the idea of QUDA lib/inv_mr_quda.cpp (normal-equation
    direction + step damping):
        r = b - A*x
        p  = A^dag*r                 (matvec_dag=None assumes A self-adjoint, e.g. Schur parity operator)
        Ap = A*p
        alpha = omega * <p,p>/<Ap,Ap>  (minimizes ||r - alpha*A*p||^2; omega<=1 prevents overshoot)
        x += alpha*p ;  r -= alpha*Ap

    Each iteration costs one A and one A^dag; no global orthogonalization and
    O(1) vector storage, suitable as a multigrid smoother or rough pre-solve.

    Args:
        b: right-hand side; matvec: A*v; matvec_dag: A^dag*v (None -> use matvec)
        omega: step damping factor (QUDA mr_parameter, default 1.0)
        tol/if_rtol/verbose/history: same conventions as solver.bistabcg
    Returns:
        solution tensor (same shape as b)

    Breakdown: raises RuntimeError when `<p,p> ~ 0` (residual already zero) or
    `<Ap,Ap> ~ 0`.
    """
    dag = matvec if matvec_dag is None else matvec_dag
    x = x0.clone() if x0 is not None else _torch.zeros_like(b)
    r = b - matvec(x)
    r_norm = tools.norm(r)
    b_norm = tools.norm(b)
    if history is not None:
        history.append(float(r_norm))
    _tol = b_norm * tol if if_rtol else tol
    if verbose:
        print(f"PYQCU::SOLVER::MR:\n Norm of b:{b_norm}")
        print(f"PYQCU::SOLVER::MR:\n Norm of r:{r_norm}")
    if r_norm < _tol:
        print("PYQCU::SOLVER::MR:\n x0 is just right!")
        return x
    start_time = perf_counter()
    converged = False
    for i in range(max_iter):
        p = dag(r)
        pp = tools.vdot(p, p)
        if abs(pp) < 1e-30:
            raise RuntimeError(
                f"MR breakdown at iter {i}: <p,p> ≈ 0 (residual already zero).")
        Ap = matvec(p)
        ApAp = tools.vdot(Ap, Ap)
        if abs(ApAp) < 1e-30:
            raise RuntimeError(
                f"MR breakdown at iter {i}: <Ap,Ap> ≈ 0 (A·p is zero).")
        alpha = omega * (pp / ApAp).real
        x = x + alpha * p
        r = r - alpha * Ap
        r_norm = tools.norm(r)
        if history is not None:
            history.append(float(r_norm))
        if verbose:
            print(f"PYQCU::SOLVER::MR:\n Iteration {i}: Residual = {r_norm:.6e}")
        if r_norm < _tol:
            if verbose:
                print(f"PYQCU::SOLVER::MR:\n Converged at iteration {i} with residual {r_norm:.6e}")
            converged = True
            break
    total_time = perf_counter() - start_time
    if verbose:
        if not converged:
            print("PYQCU::SOLVER::MR:\n Warning: Maximum iterations reached, may not have converged")
        print(f"PYQCU::SOLVER::MR:\n Total time: {total_time:.6f} seconds")
        print(f"PYQCU::SOLVER::MR:\n Final residual: {r_norm:.2e}")
    return x
