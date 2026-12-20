# [PASS-v20261220]
"""CA-GCR: communication-avoiding block GCR with a right preconditioner.

Port of ``run_ca_gcr()`` in ``cpp/cuda/qcu/include/lattice_clover_multigrid.h``
(2026-12-05, the ``--outer ca-gcr`` arm of the CUDA Legacy ablation).  The
algorithm is *not* CA-CG: it is a block GCR whose block is a power basis of
the current residual, orthogonalised twice so that a variable (multigrid)
right preconditioner stays valid.

One outer block (``block_dim`` directions) does:

1. power basis ``raw[j+1] = A raw[j]`` for ``j < m`` (``m`` fine matvecs);
2. first MGS pass in residual space, carrying the same coefficients into the
   images ``image[j] = A raw[j]`` (no extra matvec);
3. precondition every direction: ``correction[j] = M^-1 raw[j]``, then
   ``image[j] = A correction[j]`` (``m`` fine matvecs + ``m`` preconditioner
   applications);
4. second MGS pass on ``image`` while applying the *same* coefficients to
   ``correction`` -- this is the GCR invariant that keeps the Gram solve
   meaningful when ``M`` changes between applications;
5. small dense Gram solve ``(AW)^H (AW) alpha = (AW)^H r`` with a
   rank-decreasing retry, then ``x += correction @ alpha``;
6. one true residual ``r = b - A x`` per block.

Cost per outer iteration is therefore **8 fine matvecs** at ``block_dim=4``
(4 power-basis + 4 ``A*Z``) plus 4 preconditioner applications, against
BiCGStab's 2.  Measured on the DCU (8^3x16 c128 + stout + t-antiperiodic,
atol 1e-9): 19 outer iterations versus 82 fine-only CA-GCR, but 121 ms per
iteration versus 0.58 ms for BiCGStab, so it wins on iterations and loses on
wall clock.  That single-step cost is a separate optimisation target.

This module is the *torch* reference implementation.  It is deliberately
written against the same ``matvec``/``precond`` callables as ``fgmres`` so a
hierarchy can be swapped in without touching the algorithm.
"""
# BACKEND-DIVERGENCE (CUDA-qcu / KUPL-qcu):
# The algorithm skeleton follows CUDA ``run_ca_gcr()`` in
# ``lattice_clover_multigrid.h`` (power basis, two MGS passes, small Gram solve
# with rank-decreasing retry, and one true residual per block).  Torch is a
# matrix-free reference implementation: the caller provides the preconditioner,
# and reductions use Torch operations.  Native CUDA/KUPL execute their own
# kernel/vector paths with different summation order, so outputs are only
# rounding-equivalent and iteration counts can differ by a step or two.
# ``ca-gcr`` is not the default outer solver (LegacyMultigrid defaults to
# ``bicgstab``; native production defaults to FGMRES(10)); CA-GCR is retained
# as an explicit comparison/ablation arm.  See
# docs/kupl_vs_cuda_algorithms_20261114.md section 6.
from time import perf_counter
from typing import Callable, List, Optional

import pyqcu.cann as _torch
from pyqcu import tools


def _mg_gram_solve(gram: List[List[complex]], rhs: List[complex],
                   n: int) -> Optional[List[complex]]:
    """Solve the ``n x n`` Gram system, dropping one row/column per retry.

    Mirrors ``solve_small_system`` + the ``solve_k`` loop in ``run_ca_gcr``:
    a singular block shrinks by one direction instead of producing NaNs.
    Returns ``None`` when even the 1x1 system is unusable.
    """
    while n > 0:
        matrix = [[gram[i][j] for j in range(n)] for i in range(n)]
        values = list(rhs[:n])
        # Gaussian elimination with partial pivoting in complex arithmetic.
        scale = max((abs(value) for row in matrix for value in row), default=0.0)
        singular = False
        for column in range(n):
            pivot = max(range(column, n), key=lambda r: abs(matrix[r][column]))
            if abs(matrix[pivot][column]) <= 1e-30 * max(scale, 1e-30):
                singular = True
                break
            if pivot != column:
                matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
                values[column], values[pivot] = values[pivot], values[column]
            inv = 1.0 / matrix[column][column]
            for row in range(column + 1, n):
                factor = matrix[row][column] * inv
                if factor == 0:
                    continue
                for k in range(column, n):
                    matrix[row][k] -= factor * matrix[column][k]
                values[row] -= factor * values[column]
        if singular:
            n -= 1
            continue
        solution = [0.0 + 0.0j] * n
        for row in range(n - 1, -1, -1):
            total = values[row]
            for k in range(row + 1, n):
                total -= matrix[row][k] * solution[k]
            diagonal = matrix[row][row]
            solution[row] = 0.0 + 0.0j if diagonal == 0 else total / diagonal
        return solution
    return None


def ca_gcr(b, matvec: Callable, tol: float = 1e-6, max_iter: int = 1000,
           block_dim: int = 4, x0=None,
           precond: Optional[Callable] = None,
           if_rtol: bool = False, verbose: bool = True,
           history: Optional[List[float]] = None,
           stats: Optional[dict] = None):
    """CA-GCR(block_dim) with a right preconditioner.

    Args:
        b: right-hand side (any layout; it is flattened internally).
        matvec: ``A v`` with the same shape as ``b``.
        tol: convergence tolerance; ``if_rtol=True`` means ``tol * ||b||``.
        max_iter: total budget of fine matvec *directions* (each block costs
            ``2 * m`` matvecs, exactly as ``run_ca_gcr`` counts them).
        block_dim: directions per block (CUDA uses 4).
        x0: optional warm start.
        precond: right preconditioner ``M^-1 v``; ``None`` is identity, which
            degrades the algorithm to block GCR on the bare operator.
        if_rtol: relative-tolerance switch.
        verbose: ``PYQCU::SOLVER::CA_GCR`` log output.
        history: list receiving the true residual once per block.
        stats: optional dict receiving iterations, block count, stop reason and
            the per-block true residuals.

    Returns:
        The solution tensor, shaped like ``b``.

    The block is *never* accepted on the estimated residual: ``r = b - A x`` is
    recomputed once per block, so ``history`` is a true-residual sequence.
    """
    if block_dim < 1:
        raise ValueError("block_dim must be >= 1")
    shp = tuple(b.shape)
    x = x0.clone() if x0 is not None else _torch.zeros_like(b)
    r = (b - matvec(x)).reshape(-1)
    b_norm = float(tools.norm(b.reshape(-1)))
    threshold = b_norm * tol if if_rtol else float(tol)
    initial = float(tools.norm(r))
    true_residuals: List[float] = [initial]
    block_residuals: List[float] = []
    if verbose:
        print(f"PYQCU::SOLVER::CA_GCR:\n Norm of b:{b_norm}")
        print(f"PYQCU::SOLVER::CA_GCR:\n Norm of r:{initial}")
    if b_norm == 0.0 or initial == 0.0:
        if stats is not None:
            stats.update({
                "iterations": 0,
                "blocks": 0,
                "initial_residual": initial,
                "final_residual": initial,
                "tolerance_absolute": threshold,
                "stop_reason": "zero_residual",
                "true_residual_samples": true_residuals,
                "block_residual_samples": block_residuals,
            })
        if verbose:
            print("PYQCU::SOLVER::CA_GCR:\n zero right-hand side/residual")
        return x
    if initial < threshold:
        if stats is not None:
            stats.update({
                "iterations": 0,
                "blocks": 0,
                "initial_residual": initial,
                "final_residual": initial,
                "tolerance_absolute": threshold,
                "stop_reason": "initial_residual",
                "true_residual_samples": true_residuals,
                "block_residual_samples": block_residuals,
            })
        if verbose:
            print("PYQCU::SOLVER::CA_GCR:\n x0 is just right!")
        return x

    start = perf_counter()
    total = 0
    blocks = 0
    fallback = False
    stop_reason = "iteration_limit"
    apply_precond = precond if precond is not None else (lambda v: v)
    floor = 1e-12 * max(b_norm, 1e-30)

    while total < max_iter and not fallback:
        m = min(block_dim, max_iter - total)
        blocks += 1
        # ---- 1. power basis -------------------------------------------------
        raw = [r] + [_torch.zeros_like(r) for _ in range(m - 1)]
        image = []
        for j in range(m):
            image.append(matvec(raw[j].reshape(shp)).reshape(-1))
            if j + 1 < m:
                raw[j + 1] = image[j]
        # ---- 2. first MGS pass in residual space ---------------------------
        k = 0
        for j in range(m):
            for i in range(k):
                coefficient = complex(tools.vdot(raw[i], raw[j]).item())
                if not (_is_finite(coefficient)):
                    fallback = True
                    break
                raw[j] = raw[j] - coefficient * raw[i]
            if fallback:
                break
            qnorm = float(tools.norm(raw[j]))
            if not _is_finite(qnorm) or qnorm <= floor:
                break
            raw[j] = raw[j] / qnorm
            image[j] = image[j] / qnorm
            for i in range(k):
                coefficient = complex(tools.vdot(raw[i], raw[j]).item())
                if not _is_finite(coefficient):
                    fallback = True
                    break
                raw[j] = raw[j] - coefficient * raw[i]
                image[j] = image[j] - coefficient * image[i]
            if fallback:
                break
            k += 1
        if fallback:
            break
        if k == 0:
            fallback = True
            break
        raw = raw[:k]
        image = image[:k]
        # ---- 3. right precondition, then its image -------------------------
        correction = [_torch.zeros_like(r) for _ in range(k)]
        for j in range(k):
            correction[j] = apply_precond(raw[j].reshape(shp)).reshape(-1)
            image[j] = matvec(correction[j].reshape(shp)).reshape(-1)
        # ---- 4. second MGS pass on the images ------------------------------
        q = 0
        for j in range(k):
            for i in range(q):
                coefficient = complex(tools.vdot(image[i], image[j]).item())
                if not _is_finite(coefficient):
                    fallback = True
                    break
                image[j] = image[j] - coefficient * image[i]
                correction[j] = correction[j] - coefficient * correction[i]
            if fallback:
                break
            qnorm = float(tools.norm(image[j]))
            if not _is_finite(qnorm):
                fallback = True
                break
            if qnorm <= floor:
                break
            image[j] = image[j] / qnorm
            correction[j] = correction[j] / qnorm
            q += 1
        if fallback:
            break
        if q == 0:
            fallback = True
            break
        image = image[:q]
        correction = correction[:q]
        # ---- 5. small Gram solve ------------------------------------------
        rhs = [complex(tools.vdot(image[i], r).item()) for i in range(q)]
        gram = [[complex(tools.vdot(image[i], image[j]).item())
                 for j in range(q)] for i in range(q)]
        alpha = _mg_gram_solve(gram, rhs, q)
        if alpha is None:
            fallback = True
            break
        for i, coefficient in enumerate(alpha):
            x = x + coefficient * correction[i].reshape(shp)
        # ---- 6. one true residual per block --------------------------------
        r = (b - matvec(x)).reshape(-1)
        rn = float(tools.norm(r))
        true_residuals.append(rn)
        block_residuals.append(rn)
        if history is not None:
            history.append(rn)
        total += m
        if verbose:
            print(f"PYQCU::SOLVER::CA_GCR:\n block {blocks} "
                  f"(dirs {total}) residual={rn:.6e}")
        if not _is_finite(rn):
            fallback = True
            break
        if rn < threshold:
            stop_reason = "native_tolerance"
            break
        if rn > true_residuals[-2] and blocks >= 3:
            # A diverging block sequence is a basis-collapse symptom, not a
            # converged solve. Let the caller switch to the robust FGMRES path.
            fallback = True
            break

    elapsed = perf_counter() - start
    if fallback:
        stop_reason = "breakdown"
    final = float(tools.norm((b - matvec(x)).reshape(-1)))
    if verbose:
        status = ("Converged" if stop_reason == "native_tolerance"
                  else f"stopped: {stop_reason}")
        print(f"PYQCU::SOLVER::CA_GCR:\n {status}")
        print(f"PYQCU::SOLVER::CA_GCR:\n Total directions: {total}")
        print(f"PYQCU::SOLVER::CA_GCR:\n Total time: {elapsed:.6f} seconds")
        print(f"PYQCU::SOLVER::CA_GCR:\n Final residual: {final:.2e}")
    if stats is not None:
        stats.update({
            "iterations": int(total),
            "blocks": int(blocks),
            "block_dim": int(block_dim),
            "initial_residual": initial,
            "final_residual": final,
            "tolerance_absolute": threshold,
            "stop_reason": stop_reason,
            "breakdown": bool(fallback),
            "true_residual_samples": true_residuals,
            "block_residual_samples": block_residuals,
        })
    return x


def _is_finite(value: complex) -> bool:
    return bool(_torch.torch.isfinite(_torch.torch.tensor(value)).item())


__all__ = ["ca_gcr"]
