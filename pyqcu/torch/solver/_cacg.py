"""Communication-avoiding / s-step CG.

``cacg`` builds a short Krylov basis per outer step to reduce global
reductions, then solves the small projected system.  It requires a Hermitian
positive-definite operator; the recurrence residual is not the final true
residual, which the caller must recompute.
"""
from time import perf_counter
from typing import Callable, Optional, List
import torch
from pyqcu import tools
import pyqcu.cann as _torch

"""CA-CG (communication-avoiding / s-step CG), inspired by QUDA inv_ca_cg.cpp.

Each outer iteration builds an m-dimensional Krylov basis
{r, Ar, ..., A^(m-1) r} (m matvecs with one synchronization block), MGS
orthonormalizes W and carries the same linear combinations into AW with no
extra matvecs, then advances the whole block via the small residual-minimizing
system (AW^H AW) gamma = AW^H r, x += W gamma.  A reliable update at the end of
the block recomputes the true residual r = b - A x.

Intentional differences from QUDA (settled 2026-08-22):
  1. QUDA's default power basis constructs the Gram matrix directly; without
     normalization the norms of A^i r grow exponentially, making the system
     ill-conditioned and detaching the cheap residual from the true residual
     (measured breakdown already at N=64).  Its Chebyshev alternative needs
     spectral bounds and is disabled in QUDA template instantiations.  This
     implementation uses an MGS-orthonormal basis for numerical robustness.
  2. Cross-block beta alignment is not ported: with an orthonormal basis this
     is equivalent to restarted GMRES(m)/FOM(m), with convergence similar to
     GMRES(m) and monotonic residual decrease guaranteed by the
     residual-minimizing system (the Galerkin/FOM variant can oscillate and is
     not used here).
Applicable to Hermitian positive-definite operators (CG family constraint).
Suggested tolerances: c128 >= 1e-12, c64 >= 1e-5.
"""


def cacg(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor],
         tol: float = 1e-6, max_iter: int = 1000, x0: Optional[torch.Tensor] = None,
         n_krylov: int = 8, if_rtol: bool = False, verbose: bool = True,
         history: Optional[List[float]] = None) -> torch.Tensor:
    """s-step CG solver for A*x = b (A Hermitian positive definite).

    Args:
        b: right-hand side; matvec: A*v; n_krylov: Krylov basis dimension m per
            outer iteration
        tol/if_rtol/verbose/history: same conventions as solver.bistabcg
            (history records the true residual, one entry per outer iteration)
    Returns:
        solution tensor (same shape as b)
    """
    x = x0.clone() if x0 is not None else _torch.zeros_like(b)
    r = b - matvec(x)
    r_norm = tools.norm(r)
    b_norm = tools.norm(b)
    if history is not None:
        history.append(float(r_norm))
    _tol = float(b_norm * tol if if_rtol else tol)
    if verbose:
        print(f"PYQCU::SOLVER::CACG:\n Norm of b:{b_norm}")
        print(f"PYQCU::SOLVER::CACG:\n Norm of r:{r_norm}")
    if r_norm < _tol:
        print("PYQCU::SOLVER::CACG:\n x0 is just right!")
        return x
    start_time = perf_counter()
    m = max(1, int(n_krylov))
    total_outer = 0
    converged = False
    while not converged and total_outer * m < max_iter:
        # 1) Power basis raw=[r, Ar, ...] and images im=[Ar, A^2 r, ...]
        #    (m matvecs)
        raw = [r.clone()]
        im = []
        for _ in range(m):
            nxt = matvec(raw[-1])
            im.append(nxt)
            raw.append(nxt)
        raw = raw[:m]
        # 2) MGS-orthogonalize raw; transform images by the same combination
        #    (zero extra matvecs)
        W: List[torch.Tensor] = []
        AW: List[torch.Tensor] = []
        for i in range(len(raw)):
            w = raw[i].clone()
            aw = im[i].clone()
            for u, uw in zip(W, AW):
                c = _torch.vdot(u, w)
                w = w - c * u
                aw = aw - c * uw
            nrm = float(tools.norm(w))
            if nrm < 1e-13:
                break
            w = w / nrm
            aw = aw / nrm
            for u, uw in zip(W, AW):
                c = _torch.vdot(u, w)
                w = w - c * u
                aw = aw - c * uw
            W.append(w)
            AW.append(aw)
        k = len(W)
        if k == 0:
            break
        # 3) Minimum-residual block solve: batched Gram (one matmul replaces
        #    k^2 independent reductions)
        Wm = torch.stack([w.reshape(-1) for w in W])
        AWm = torch.stack([a.reshape(-1) for a in AW])
        r_flat = r.reshape(-1)
        Gm = _torch.matmul(AWm.conj(), AWm.T)          # G_ij=<AW_i,AW_j>
        gm = _torch.matmul(AWm.conj(), r_flat)         # g_i=<AW_i,r>
        try:
            # Solve in c128 (upcast c64 fields to preserve accuracy), then
            # cast back to field precision
            gamma = torch.linalg.solve(Gm.to(torch.complex128),
                                       gm.to(torch.complex128))
        except Exception as e:
            raise RuntimeError(
                f"CA-CG breakdown at outer iter {total_outer}: Gram system singular "
                f"(basis collapse, m={m}).") from e
        x = x + _torch.matmul(gamma.to(W[0].dtype).unsqueeze(0), Wm).reshape(x.shape).to(x.dtype)
        # 4) Reliable update: true residual
        r = b - matvec(x)
        r_norm = tools.norm(r)
        total_outer += 1
        if history is not None:
            history.append(float(r_norm))
        if verbose and total_outer % 10 == 0:
            print(f"PYQCU::SOLVER::CACG:\n Iteration ~{total_outer * m}: Residual = {float(r_norm):.6e}")
        if float(r_norm) < _tol:
            converged = True
    total_time = perf_counter() - start_time
    if verbose:
        if not converged:
            print("PYQCU::SOLVER::CACG:\n Warning: Maximum iterations reached, may not have converged")
        print(f"PYQCU::SOLVER::CACG:\n Total time: {total_time:.6f} seconds")
        print(f"PYQCU::SOLVER::CACG:\n Final residual: {float(r_norm):.2e}")
    return x
