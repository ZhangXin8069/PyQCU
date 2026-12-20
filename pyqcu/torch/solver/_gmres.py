# [PASS-v20261220]
"""Right-preconditioned flexible GMRES (FGMRES).

``fgmres`` keeps an explicit preconditioned basis, so ``precond`` may change
between iterations (an adaptive multigrid cycle is the production use).  The
``restart`` parameter bounds the Krylov dimension; the returned solution must
be validated with an independent full-lattice residual by the caller.
"""
# BACKEND-DIVERGENCE (FGMRES placement):
# ``fgmres`` is an independent callable solver also wired into
# ``LegacyMultigrid(outer_solver="fgmres")`` as a right-preconditioned
# FGMRES(10) with the MR-smoothed V-cycle preconditioner.  The historical
# LegacyMultigrid default remains BiCGStab + periodic coarse correction.
# CUDA/KUPL native production uses FGMRES(10) with MR smoothing as the
# zero-word default; their native kernels, null-vector builder and cached
# coarse assets differ from Torch defaults, so compare independent true
# residuals and solution differences rather than raw iteration counts.
# See docs/mixed_precision.md and docs/kupl_vs_cuda_algorithms_20261114.md.
import torch
from time import perf_counter
from typing import Callable, Optional, List
from pyqcu import tools
import pyqcu.cann as _torch


def _givens_rotation(H: List[List[complex]], g: List[complex],
                     cs: List[complex], sn: List[complex], j: int):
    """Apply complex Givens rotations to reduce Hessenberg column ``j``."""
    for i in range(j):
        temp = cs[i].conjugate() * H[i][j] + sn[i].conjugate() * H[i + 1][j]
        H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j]
        H[i][j] = temp
    # The rotation must be unitary in complex arithmetic.  In particular,
    # ``sqrt(abs(a*a + b*b))`` can spuriously vanish when the two squared
    # phases cancel (for example a=1j, b=1).  QUDA's FlexArnoldiProcedure
    # uses sqrt(norm(a) + norm(b)), i.e. the Euclidean norm of the pair.
    den = (abs(H[j][j]) ** 2 + abs(H[j + 1][j]) ** 2) ** 0.5
    if den == 0.0:
        sn_j, cs_j = 0.0 + 0.0j, 1.0 + 0.0j
        H[j][j] = H[j][j]
        H[j + 1][j] = 0.0
    else:
        sn_j = H[j + 1][j] / den
        cs_j = H[j][j] / den
        H[j][j] = cs_j.conjugate() * H[j][j] + sn_j.conjugate() * H[j + 1][j]
        H[j + 1][j] = 0.0
    sn[j] = sn_j
    cs[j] = cs_j
    g[j + 1] = -sn_j * g[j]
    g[j] = cs_j.conjugate() * g[j]


def _solve_upper_triangular(H: List[List[complex]], g: List[complex],
                            n: int) -> List[complex]:
    """Solve the upper-triangular system by back substitution."""
    eta = [0.0 + 0.0j] * n
    for i in range(n - 1, -1, -1):
        s = g[i]
        for jj in range(i + 1, n):
            s -= H[i][jj] * eta[jj]
        # Arnoldi can break down for a singular/zero coarse operator.  Keep
        # the iterate finite and let the true-residual check decide whether
        # a later restart can make progress; do not divide by an exact zero.
        if abs(H[i][i]) == 0.0:
            eta[i] = 0.0 + 0.0j
        else:
            eta[i] = s / H[i][i]
    return eta


def fgmres(b: torch.Tensor, matvec: Callable[[torch.Tensor], torch.Tensor],
           tol: float = 1e-6, max_iter: int = 1000, restart: int = 30,
           x0: Optional[torch.Tensor] = None,
           precond: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
           if_rtol: bool = False, verbose: bool = True,
           history: Optional[List[float]] = None,
           stats: Optional[dict] = None) -> torch.Tensor:
    """FGMRES(m) -- right-preconditioned flexible GMRES.

    Ported from ``refer/git-rep/DDalphaAMG-SM/{include/fgmres.h,
    src/fgmres.cpp}`` (Arnoldi orthogonalization, complex Givens rotations,
    upper-triangular back substitution, and restart).  The right
    preconditioner may change per iteration (flexible); ``precond=None``
    reduces to standard GMRES(m).

    Args:
        b: Right-hand side (any shape; ``...xyzt`` or flattened both work).
        matvec: Operator application ``matvec(src) -> dest`` (same shape).
        tol: Convergence tolerance; with ``if_rtol=True`` the threshold is
            ``tol * ||b||``.
        max_iter: Total inner-iteration budget across restart cycles.
        restart: Restart length m (Krylov subspace dimension cap).
        x0: Initial guess (``None`` starts from zero).
        precond: Right preconditioner (such as an SAP/MG smoother); may vary
            between iterations.
        if_rtol: Relative-tolerance mode switch.
        verbose: Emit ``PYQCU::SOLVER::FGMRES`` progress lines.
        history: When given a list, append the estimated residual
            ``|g[j+1]|`` per inner iteration and the true residual
            ``||b - A x||`` at the end of each restart cycle.
        stats: Optional dictionary receiving outer iteration count, stop
            reason, true-residual samples, and thresholds.

    Returns:
        Solution tensor with the same shape as ``b``.
    """
    shp = b.shape
    x = x0.clone() if x0 is not None else _torch.zeros_like(b)
    r = (b - matvec(x)).reshape(-1)
    b_norm = tools.norm(b.reshape(-1))
    _tol = b_norm * tol if if_rtol else tol
    err = tools.norm(r)
    initial_err = float(err)
    estimated_residuals: List[float] = []
    true_residuals: List[float] = [initial_err]
    if verbose:
        print(f"PYQCU::SOLVER::FGMRES:\n Norm of b:{b_norm}")
        print(f"PYQCU::SOLVER::FGMRES:\n Norm of r:{err}")
    # A zero coarse residual is a normal event in a V-cycle.  With a
    # relative tolerance its threshold is also zero, so ``err < _tol`` is
    # false and the old code would enter Arnoldi with beta=0 and create NaNs.
    if b_norm == 0.0 or err == 0.0:
        if stats is not None:
            stats.update({
                "iterations": 0,
                "restart_cycles": 0,
                "initial_residual": float(err),
                "final_residual": float(err),
                "tolerance_absolute": float(_tol),
                "stop_reason": "zero_residual",
                "estimated_residual_samples": estimated_residuals,
                "true_residual_samples": true_residuals,
            })
        if verbose:
            print("PYQCU::SOLVER::FGMRES:\n zero right-hand side/residual")
        return x
    if err < _tol:
        if stats is not None:
            stats.update({
                "iterations": 0,
                "restart_cycles": 0,
                "initial_residual": float(err),
                "final_residual": float(err),
                "tolerance_absolute": float(_tol),
                "stop_reason": "initial_residual",
                "estimated_residual_samples": estimated_residuals,
                "true_residual_samples": true_residuals,
            })
        if verbose:
            print("PYQCU::SOLVER::FGMRES:\n x0 is just right!")
        return x
    m = max(1, int(restart))
    V = [_torch.zeros_like(r) for _ in range(m + 1)]
    Z = [_torch.zeros_like(r) for _ in range(m)]
    start_time = perf_counter()
    n_iter = 0
    converged = False
    restart_cycles = 0
    stop_reason = "iteration_limit"
    while n_iter < max_iter and not converged:
        restart_cycles += 1
        beta = err
        V[0] = r / beta
        H = [[0.0 + 0.0j] * m for _ in range(m + 1)]
        g = [0.0 + 0.0j] * (m + 1)
        g[0] = complex(beta)
        sn = [0.0 + 0.0j] * m
        cs = [0.0 + 0.0j] * m
        n_inner = min(m, max_iter - n_iter)
        max_inner = 0
        for j in range(n_inner):
            v_j = V[j]
            z_j = precond(v_j.reshape(shp)).reshape(-1) if precond is not None else v_j
            Z[j] = z_j
            w = matvec(z_j.reshape(shp)).reshape(-1)
            for i in range(j + 1):
                h_ij = tools.vdot(V[i], w).item()
                H[i][j] = h_ij
                w = w - h_ij * V[i]
            h_jp1 = float(tools.norm(w))
            H[j + 1][j] = h_jp1
            if h_jp1 > 0.0:
                V[j + 1] = w / h_jp1
            _givens_rotation(H, g, cs, sn, j)
            n_iter += 1
            max_inner = j + 1
            res_est = abs(g[j + 1])
            estimated_residuals.append(float(res_est))
            if history is not None:
                history.append(float(res_est))
            if verbose:
                print(
                    f"PYQCU::SOLVER::FGMRES:\n Iteration {n_iter}: Residual(est) = {res_est:.6e}")
            if res_est < _tol:
                break
        eta = _solve_upper_triangular(H, g, max_inner)
        for jj in range(max_inner):
            x = x + eta[jj] * Z[jj].reshape(shp)
        r = (b - matvec(x)).reshape(-1)
        err = tools.norm(r)
        true_residuals.append(float(err))
        if history is not None:
            history.append(float(err))
        if verbose:
            print(
                f"PYQCU::SOLVER::FGMRES:\n Restart cycle: Residual(true) = {err:.6e}")
        if err < _tol:
            converged = True
            stop_reason = "native_tolerance"
    total_time = perf_counter() - start_time
    if verbose:
        status = "Converged" if converged else "Warning: Maximum iterations reached, may not have converged"
        print(f"PYQCU::SOLVER::FGMRES:\n {status}")
        print(f"PYQCU::SOLVER::FGMRES:\n Total iterations: {n_iter}")
        print(f"PYQCU::SOLVER::FGMRES:\n Total time: {total_time:.6f} seconds")
        print(f"PYQCU::SOLVER::FGMRES:\n Final residual: {err:.2e}")
    if stats is not None:
        stats.update({
            "iterations": int(n_iter),
            "restart_cycles": int(restart_cycles),
            "initial_residual": initial_err,
            "final_residual": float(err),
            "tolerance_absolute": float(_tol),
            "stop_reason": stop_reason,
            "estimated_residual_samples": estimated_residuals,
            "true_residual_samples": true_residuals,
        })
    return x
