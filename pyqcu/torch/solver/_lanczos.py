"""Hermitian Lanczos for the lowest eigenpairs.

``tr_lanczos`` builds a tridiagonal projection with full reorthogonalization
and returns Ritz values/vectors.  It is used by the 3D Laplacian eigenvalue
path; the caller should check the Ritz residual rather than assume convergence
from the iteration count.
"""
from time import perf_counter
from typing import Callable, Optional, List, Tuple
import torch
from pyqcu import tools
import pyqcu.cann as _torch

"""Thick-restart Lanczos (TR-Lanczos, Wu & Simon) for lowest Hermitian pairs.

Inspired by QUDA lib/eig_trlm.cpp (TRLM): an orthonormal basis with an
explicit symmetric projected matrix H filled column-by-column via inner
products and full reorthogonalization; after the basis is full, Rayleigh-Ritz
extracts the k lowest Ritz vectors plus residual directions for restart, and
the new H is rebuilt analytically from the Wu-Simon arrowhead formula
(H[i][k] = beta*S[-1,i], diagonal = theta_i).  Subsequent columns and the
arrowhead remain self-consistent.  This is the base for GMRES-DR/eigCG-like
deflation solvers.

Convergence criterion: estimated residual |beta*S[last,i]| < tol*|theta_i|
for every requested pair (all must pass before returning).  When optional atol
is supplied, the mixed criterion max(tol*|theta_i|, atol) is used instead.
Applicable to Hermitian A (e.g. D^H D, gamma5-transformed Schur complement,
Laplacian).
"""


def tr_lanczos(matvec: Callable[[torch.Tensor], torch.Tensor],
               v0: torch.Tensor, ncv: int = 32, k: int = 6,
               tol: float = 1e-8, max_iter: int = 400,
               verbose: bool = True,
               atol: Optional[float] = None) -> Tuple[List[float], List[torch.Tensor]]:
    """Find the k lowest eigenpairs of Hermitian A (algebraically smallest).

    Args:
        matvec: A*v
        v0: initial vector (its shape defines the operator domain; random Z2
            noise suffices; required)
        ncv: basis capacity m (requires >= 2k+2)
        tol/max_iter: relative residual tolerance / matvec step limit
        atol: absolute residual tolerance (default None = pure relative legacy
              behavior, bitwise unchanged). When given, the criterion becomes
              max(tol*|theta_i|, atol); true-residual verification likewise
              becomes max(100*tol*|theta_i|, atol).
    Returns:
        (evals ascending list, corresponding Ritz vector list)

    Breakdown: if an invariant subspace appears too early before reaching the
    criterion, inject a new random direction and continue.

    For zero-mode operators, passing atol is recommended: a periodic 3D
    Laplacian has an exact zero eigenvalue (constant color vector), and the pure
    relative criterion max(|lambda|, 1e-30) degrades to 1e-30 at lambda=0, giving
    threshold tol*1e-30 ~ 1e-38. Measured (2026-12-02, 4^3, ncv=20, k=2,
    tol=1e-8): the original version **can still converge**, returning
    lambda ~ -2.4e-07 -- because tridiagonalization error keeps |theta| around
    ~1e-7, so tol*1e-7 = 1e-15 is reachable -- but lambda carries O(eps) sign
    noise (should be >= 0 physically), and when |theta| is exactly 0 it indeed
    stalls. Passing atol (e.g. 1e-8) adds an absolute floor to the criterion and
    gives a clean zero-mode signal. This is an option the caller chooses based
    on precision requirements, not a hard requirement.
    """
    if v0 is None:
        raise ValueError("PYQCU::SOLVER::TRLANCZOS:\n v0 is required (defines the operator domain shape)")
    if ncv < 2 * k + 2:
        raise ValueError("PYQCU::SOLVER::TRLANCZOS:\n ncv must be >= 2*k+2")
    start_time = perf_counter()
    v0_normed = v0 / tools.norm(v0)
    V: List[torch.Tensor] = [v0_normed]
    Vm = v0_normed.reshape(1, -1)          # stacked basis [n, N] for batched inner products/combinations
    H: List[List[float]] = [[float(_torch.vdot(v0_normed, matvec(v0_normed)).real)]]
    n_mv = 1
    pending = False

    def _ritz():
        T = torch.tensor(H, dtype=torch.float64)
        theta, S = torch.linalg.eigh(T)
        return theta.tolist(), S

    def _form_ritz(S: torch.Tensor, idx: int) -> torch.Tensor:
        coef = S[:len(V), idx].to(V[0].dtype).to(V[0].device).reshape(1, -1)
        return _torch.matmul(coef, Vm).reshape(V[0].shape)

    # ---- Convergence thresholds: pure relative (legacy) vs mixed absolute+relative (atol given) ----
    # Legacy behavior (atol=None): estimate gate = tol*max(|theta|, 1e-30), true-residual gate = 100*tol*max(|lambda|, 1e-30),
    # bitwise identical to before the fix (both expressions kept unchanged).
    # Defect: for zero-mode operators (a periodic 3D Laplacian's lowest eigenvalue is exactly 0, eigenvector is the constant color vector),
    # max(|lambda|, 1e-30) degrades to 1e-30 at lambda=0, giving threshold tol*1e-30 ~ 1e-38.
    # Measured original version still converges (|theta| stays ~1e-7, threshold 1e-15 reachable), but lambda carries O(eps) sign noise;
    # when |theta| is exactly 0 it stalls. Therefore the atol parameter was added: when given, both gates get an absolute floor --
    #   estimate gate : max(tol*max(|theta|,1e-30), atol)
    #   true-residual gate: max(100*tol*max(|lambda|,1e-30), atol)
    # Note the true-residual gate's absolute term is **not** multiplied by 100: atol's caller-facing meaning must be "true residual <= atol",
    # otherwise passing 1e-8 actually allows 1e-6. The relative term keeps the historical 100x slack, so behavior away from zero modes is unchanged.
    if atol is None:
        def _est_tol(lam: float) -> float:
            return tol * max(abs(lam), 1e-30)

        def _true_tol(lam: float) -> float:
            return 100.0 * tol * max(abs(lam), 1e-30)
    else:
        _atol = float(atol)
        if _atol < 0.0:
            raise ValueError("PYQCU::SOLVER::TRLANCZOS:\n atol must be >= 0 (None = pure relative)")

        def _est_tol(lam: float) -> float:
            return max(tol * max(abs(lam), 1e-30), _atol)

        def _true_tol(lam: float) -> float:
            return max(100.0 * tol * max(abs(lam), 1e-30), _atol)

    while n_mv < max_iter:
        j = len(V) - 1
        Av = matvec(V[j])
        n_mv += 1
        col_all = _torch.matmul(Vm, Av.reshape(-1).conj())       # single batched reduction
        col = [float(col_all[l].real) for l in range(j + 1)]
        # Batched elimination: w = Av - Vm^T col. Per-element `w -= col[l]*V[l]` costs O(ncv)
        # tensor calls per step, while a single cann/torch call on Kunpeng has ~30-80 us fixed
        # overhead (measured 2026-12-10), which after ncv steps dominates total solve time: 8^3 ~0.24 s/step,
        # 64^3 on par with the 0.331 s matvec. Reduction semantics unchanged -- both are rank-local
        # inner products, exactly consistent with the `col_all` matmul above (no MPI reduction,
        # no change to replicated/strict semantics).
        w = Av - _torch.matmul(
            col_all[:j + 1].real.to(Vm.dtype), Vm[:j + 1]).reshape(Av.shape)
        for _ in range(2):
            # `Vm @ conj(w)` is conj(vdot(V[l], w)); conjugate it back before
            # the subtraction so the projection is identical to the previous
            # `c = vdot(u, w); w -= c * u` loop.
            c = _torch.matmul(Vm, w.reshape(-1).conj()).conj()
            w = w - _torch.matmul(c, Vm).reshape(w.shape)
        beta = float(tools.norm(w))
        # Fill column j and mirror it symmetrically (eigh reads the lower
        # triangle -- one-sided filling would make H read garbage)
        for l in range(j):
            H[l][j] = col[l]
            H[j][l] = col[l]
        H[j][j] = col[j]
        pending = False
        if len(V) >= k + 2:
            theta, S = _ritz()
            res = [abs(beta * float(S[-1, i])) for i in range(k)]
            if verbose and n_mv % 50 < 3:
                print(f"PYQCU::SOLVER::TRLANCZOS:\n mv={n_mv} theta[:k]={theta[:k]} "
                      f"max_rel_res={max(res[i] / max(abs(theta[i]), 1e-30) for i in range(k)):.3e}")
            if all(r < _est_tol(theta[i]) for i, r in enumerate(res)):
                evals = [theta[i] for i in range(k)]
                evecs = [_form_ritz(S, i) for i in range(k)]
                # True-residual verification (prevents false estimated convergence at low precision)
                verified = True
                for lam, y in zip(evals, evecs):
                    rv = float(tools.norm(matvec(y) - lam * y))
                    n_mv += 1
                    if not (rv <= _true_tol(lam)):
                        verified = False
                        break
                if verified:
                    if verbose:
                        total_time = perf_counter() - start_time
                        print(f"PYQCU::SOLVER::TRLANCZOS:\n Converged {k} pairs, matvecs={n_mv}, "
                              f"time={total_time:.3f}s")
                    return evals, evecs
        if len(V) == ncv:
            # thick restart: keep k lowest Ritz vectors + residual direction; rebuild H as arrowhead
            theta, S = _ritz()
            kept = [_form_ritz(S, i) for i in range(k)]
            V = kept + [w / beta]
            Vm = torch.stack([v.reshape(-1) for v in V])
            H = [[0.0] * (k + 1) for _ in range(k + 1)]
            for i in range(k):
                H[i][i] = theta[i]
                H[i][k] = beta * float(S[-1, i])
                H[k][i] = H[i][k]
            pending = True   # last row/column is a zero placeholder; do not read the spectrum until filled next step
        elif beta < 1e-14:
            # Invariant subspace: inject a random orthogonal direction
            w = _torch.randn_like(V[0])
            for _ in range(2):
                c = _torch.matmul(Vm, w.reshape(-1).conj()).conj()
                w = w - _torch.matmul(c, Vm).reshape(w.shape)
            V.append(w / tools.norm(w))
            Vm = torch.cat([Vm, V[-1].reshape(1, -1)], 0)
            for row in H:
                row.append(0.0)
            H.append([0.0] * len(V))
            pending = True
            pending = True
        else:
            V.append(w / beta)
            Vm = torch.cat([Vm, V[-1].reshape(1, -1)], 0)
            for row in H:
                row.append(0.0)
            H.append([0.0] * len(V))
            pending = True
    if pending:
        # Budget exhausted before the placeholder column is filled: compute the last column (1 matvec) before Ritz to prevent zero-placeholder spectrum pollution
        j = len(V) - 1
        Av = matvec(V[j])
        n_mv += 1
        col_all = _torch.matmul(Vm, Av.reshape(-1).conj()).real   # single batched reduction
        col = [float(col_all[l]) for l in range(j + 1)]
        for l in range(j):
            H[l][j] = col[l]
            H[j][l] = col[l]
        H[j][j] = col[j]
    theta, S = _ritz()
    n_out = min(k, len(V))
    evals = [theta[i] for i in range(n_out)]
    evecs = [_form_ritz(S, i) for i in range(n_out)]
    if verbose:
        print("PYQCU::SOLVER::TRLANCZOS:\n Warning: Maximum iterations reached, may not have converged")
        print(f"PYQCU::SOLVER::TRLANCZOS:\n Total time: {perf_counter() - start_time:.6f} seconds")
    return evals, evecs
