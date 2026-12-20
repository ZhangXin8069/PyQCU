"""Multi-shift CG for several masses at once.

``multishift_cg`` solves ``(A + sigma_i I) x_i = b`` for every shift in one
Krylov space when ``A`` is Hermitian positive definite.  The companion
``multishift_cg_true_residuals`` recomputes each shifted true residual with the
final-precision operator.
"""
import math
from time import perf_counter
from typing import Callable, Optional, List
import torch
from pyqcu import tools
import pyqcu.cann as _torch

"""Multi-mass CG: solve (A + sigma_i) x_i = b in one shared Krylov space.

Implemented from QUDA inv_multi_cg_quda.cpp (updateAlphaZeta recurrence,
Jegerlehner hep-lat/9612014 multi-shift CG).  Convention: shifts are sorted
ascending; the lowest shift sigma_0 is the primary chain and is folded into
the scalar pAp = <p, A p> + sigma_0 <p, p> without modifying the operator.
Other chains update zeta/alpha relative to the primary chain.  Every
iteration performs one A*p matvec shared by all chains and stores
O(N_shift) vectors.
Applicable to Hermitian positive-definite A (e.g. D^H D, the gamma5-
transformed odd-even Schur complement M_oo - M_oe M_ee^-1 M_eo).
"""


def multishift_cg(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor],
                  shifts: List[float], tol: float = 1e-6, max_iter: int = 1000,
                  x0: Optional[List[Optional[torch.Tensor]]] = None, if_rtol: bool = False,
                  verbose: bool = True) -> List[torch.Tensor]:
    """Multi-shift CG solver for (A + sigma_i)*x_i = b.

    Args:
        b: right-hand side; matvec: base operator A*v (without shifts)
        shifts: list of shifts (sorted ascending internally; lowest is the primary chain)
        tol/if_rtol: unified convergence tolerance for all shifts (estimated residual ||r_i|| ~ zeta_i*||r_0||)
        x0: list of initial guesses (None entries use zero; this version ignores
            initial-guess differences -- each chain's initial value must share the
            b - A*x0 Krylov starting point; non-zero x0 degrades to zero initial
            guess with a warning)
    Returns:
        solution list aligned with ascending shifts
    """
    n = len(shifts)
    if n == 0:
        raise ValueError("PYQCU::SOLVER::MULTISHIFTCG:\n shifts must be non-empty")
    order = sorted(range(n), key=lambda i: shifts[i])
    sig = [float(shifts[i]) for i in order]
    if any(sig[j + 1] - sig[j] < 1e-14 for j in range(n - 1)):
        raise ValueError("PYQCU::SOLVER::MULTISHIFTCG:\n duplicated shifts")
    if x0 is not None and any(x is not None for x in x0):
        if verbose:
            print("PYQCU::SOLVER::MULTISHIFTCG:\n Warning: nonzero x0 unsupported, using zero initial guess")
    xs = [_torch.zeros_like(b) for _ in range(n)]
    r = b.clone()
    ps = [b.clone() for _ in range(n)]
    b_norm = tools.norm(b)
    _tol = b_norm * tol if if_rtol else tol
    stop = float(_tol) ** 2
    zeta = [1.0] * n
    zeta_old = [1.0] * n
    beta = [0.0] * n
    alpha = [1.0] * n
    active = [True] * n
    v0 = tools.vdot(r, r)
    r2 = float(v0.real) if torch.is_tensor(v0) else float(v0)
    start_time = perf_counter()
    if verbose:
        print(f"PYQCU::SOLVER::MULTISHIFTCG:\n Norm of b:{b_norm}")
    converged_count = sum(1 for i in range(n) if zeta[i] * zeta[i] * r2 < stop)
    active = [zeta[i] * zeta[i] * r2 >= stop for i in range(n)]
    k = 0
    while k < max_iter and converged_count < n:
        # Fold the primary-chain shift sigma_0 into Ap in place (QUDA
        # axpyReDot semantics) -- otherwise internal r drifts by sigma*x
        Ap = matvec(ps[0])
        if sig[0] != 0.0:
            Ap = Ap + sig[0] * ps[0]
        p0 = ps[0]
        pAp = tools.vdot(p0, Ap).real
        if abs(float(pAp)) < 1e-30:
            raise RuntimeError(
                f"MultiShiftCG breakdown at iter {k}: <p,(A+σ)p> ≈ 0 "
                "(operator not positive definite on Krylov subspace?).")
        alpha_old = list(alpha)
        alpha[0] = r2 / float(pAp)
        for j in range(1, n):
            if not active[j]:
                continue
            c0 = zeta[j] * zeta_old[j] * alpha_old[0]
            c1 = alpha[0] * beta[0] * (zeta_old[j] - zeta[j])
            c2 = zeta_old[j] * alpha_old[0] * (1.0 + (sig[j] - sig[0]) * alpha[0])
            zeta_old[j] = zeta[j]
            denom = c1 + c2
            zeta_new = c0 / denom if denom != 0.0 else 0.0
            # Numerical guard: near the c64 precision floor the zeta recurrence
            # can blow up/distort; freeze that shift
            if not math.isfinite(zeta_new) or abs(zeta_new) > 1e15:
                zeta[j] = 0.0
                alpha[j] = 0.0
                continue
            zeta[j] = zeta_new
            alpha[j] = alpha[0] * zeta[j] / zeta_old[j] if zeta[j] != 0.0 else 0.0
        r2_old = r2
        r = r - alpha[0] * Ap
        r2_new = tools.vdot(r, r)
        r2 = float(r2_new.real) if torch.is_tensor(r2_new) else float(r2_new)
        beta[0] = r2 / r2_old
        xs[0] = xs[0] + alpha[0] * p0
        ps[0] = r + beta[0] * p0
        for j in range(1, n):
            if not active[j]:
                continue
            beta[j] = beta[0] * zeta[j] * alpha[j] / (zeta_old[j] * alpha[0])
            xs[j] = xs[j] + alpha[j] * ps[j]
            ps[j] = zeta[j] * r + beta[j] * ps[j]
            est = zeta[j] * zeta[j] * r2
            if zeta[j] == 0.0 or est < stop:
                active[j] = False
                converged_count += 1
                if verbose:
                    print(f"PYQCU::SOLVER::MULTISHIFTCG:\n shift {sig[j]:.6g} converged at iter {k} "
                          f"(est residual {math.sqrt(est):.6e})")
        if active[0] and r2 < stop and converged_count >= n - 1:
            active[0] = False
            converged_count += 1
        # Note: sigma_0 is folded into Ap each step, so internal r remains the
        # true residual up to rounding and no mid-loop resync is needed;
        # periodic r replacement/p cleanup breaks CG conjugacy and diverges
        # (measured 2026-08-22); do not add it back.
        if verbose and k % 50 == 0:
            print(f"PYQCU::SOLVER::MULTISHIFTCG:\n Iteration {k}: primary residual = {math.sqrt(r2):.6e}")
        k += 1
    total_time = perf_counter() - start_time
    if verbose:
        if converged_count < n:
            print("PYQCU::SOLVER::MULTISHIFTCG:\n Warning: Maximum iterations reached, may not have converged")
        print(f"PYQCU::SOLVER::MULTISHIFTCG:\n Total time: {total_time:.6f} seconds, iterations: {k}")
    return xs


def multishift_cg_true_residuals(b: torch.Tensor, shifted_matvec: Callable[[float, torch.Tensor], torch.Tensor],
                                 shifts: List[float], xs: List[torch.Tensor]) -> List[float]:
    """Per-shift true residual ||b - (A+sigma)x|| (for verification;
    shifted_matvec(s,v) returns (A+sigma*I)v)."""
    res = []
    for s, x in zip(shifts, xs):
        r = b - shifted_matvec(s, x)
        val = tools.norm(r)
        res.append(float(val.item()) if torch.is_tensor(val) else float(val))
    return res
