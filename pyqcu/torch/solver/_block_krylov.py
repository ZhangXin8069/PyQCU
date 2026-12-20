"""Block Krylov solver: ``block_bicgstab`` (true block BiCGStab plus a
conservative block-inner-product locking path).

This module is a **block Krylov upgrade** of ``_bistabcg_batch`` at
``pyqcu/torch/tools/_multigrid.py:417`` (batch-independent: diagonal inner
products ``einsum("Bk,Bk->B")`` via ``_vdot_batch``, per-RHS coefficients
``ones([B])``, joint stopping ``.all()``); it only adds and does not replace:
the old implementation is kept for comparison, and **no call site is switched
in this round** (the only real call site is still the ``give_null_vecs_mt``
inverse-iteration branch at ``_multigrid.py:611``; the only production entry is
``pyqcu/cuda/_multi_gpu.py:173-179``).

Correspondence with QUDA
------------------------
QUDA's true block BiCGStab is in ``lib/inv_bicgstab_quda.cpp:80``
(``BiCGstab::operator()(cvector_ref<ColorSpinorField>&, ...)``), internally
using block BLAS ``blas::norm2(b)`` (``:85``) and ``blas::xmyNorm(b, r)``
(``:122``), processing N fields per kernel. ``block_vdot``
(``pyqcu/torch/tools/_linalg.py:158``) is the torch-side base with the same
semantics: one collective gives the full ``[B, B]`` Gram.

Two paths (``variant``)
-----------------------
``variant="block"`` (default, **true block Krylov**)
    Matrix-coefficient form of block BiCGStab. All scalar coefficients are
    upgraded to ``[a, a]`` matrices (``a`` = number of currently active
    right-hand sides), and scalar division is upgraded to solving an ``[a, a]``
    small system; the search-direction block ``P = [p_1, ..., p_a]``,
    correction-direction block ``S``, ``V = A P``, and ``T = A S`` are all
    **vector blocks**::

        R_0 = B - A X_0,   R~ = R_0                     # shadow block fixed
        rho_k   = R~^H R_k                              # [a,a] Gram (block_vdot)
        beta_k  = rho_{k-1}^{-1} rho_k alpha_{k-1} omega_{k-1}^{-1}
        P_k     = R_k + (P_{k-1} - V_{k-1} omega_{k-1}) beta_k
        V_k     = A P_k                                 # single batched matvec
        alpha_k = (R~^H V_k)^{-1} rho_k                 # [a,a] small system
        S_k     = R_k - V_k alpha_k
        T_k     = A S_k                                 # single batched matvec
        omega_k = (T_k^H T_k)^{-1} (T_k^H S_k)          # [a,a] block least squares
        X_{k+1} = X_k + P_k alpha_k + S_k omega_k
        R_{k+1} = S_k - T_k omega_k

    When ``a = 1`` this reduces term by term to point BiCGStab
    (``rho/rho_prev``, ``alpha/omega``, ``<t,s>/<t,t>``), so B=1 follows the
    same numerical trajectory as ``_bistabcg_batch`` (V1).

``variant="diagonal"`` (**not** true block Krylov, conservative path)
    Keeps per-RHS coefficients and only replaces inner products from
    ``einsum("Bk,Bk->B")`` with the diagonal of ``block_vdot``'s Gram plus
    convergence locking. Its iteration trajectory is **bitwise identical** to
    "B independent single-source BiCGStab" (V2 verifies this); the gain is only
    fewer collective communications (B inner products -> 1) and skipped work
    from locking. This is the task book A.2 "conservative path", explicitly
    marked **not block Krylov**.

Where block coupling comes from
-------------------------------
Not "one batched matvec handling B vectors" (that is only launch amortization),
but the four **``[a, a]`` Grams** ``rho``, ``R~^H V``, ``T^H T``, ``T^H S``
entering the recurrence: ``beta/alpha/omega`` are matrices, and the update of
``x_i`` contains directions from other right-hand sides. This is the boundary
between block Krylov and batch independence.

Where block orthogonalization happens (necessary, not decoration)
------------------------------------------------------------------
1. The ``omega`` step is solved with **Cholesky of the Hermitian Gram**: the
   ``R`` in ``T^H T = R^H R`` is exactly the upper-triangular factor of the
   ``T`` block QR, and ``omega = R^{-1}(R^{-H} T^H S)``. This is equivalent to
   orthogonally projecting ``S`` onto the block space spanned by ``T``
   (``T^H R_{k+1} = 0``), i.e. block least squares.
2. On rank deficiency (two right-hand sides linearly dependent, or a column
   converged to machine precision), Cholesky/LU fails and falls back to a
   **truncated SVD pseudoinverse** (relative threshold ``rcond``) -- equivalent
   to deflating block directions instead of letting ``1/0`` contaminate the
   whole block into NaN.
3. **Do not** explicitly block-MGS-orthogonalize the whole active block: that
   would mix the ``a`` right-hand sides into a new orthogonal basis, breaking
   the definition of "per-RHS convergence locking" (freezing ``x_i`` for a given
   ``b_i``). Inter-block conditioning is reflected by off-diagonal entries of
   ``rho``, and rank deficiency is handled by item 2.

Convergence locking
-------------------
At the start of each iteration one packed Gram gives both ``rho`` and each RHS
residual norm (1 Allreduce); right-hand sides already satisfying the criterion
are immediately removed from the **active set**, their ``x_i`` is never updated
again, subsequent ``[a, a]`` small systems solve only over the remaining active
columns, and batched matvecs run only on the active block. This is standard
active-set block Krylov. ``lock=False`` degrades to joint stopping (same
semantics as ``_bistabcg_batch``), for comparison experiments (V3).

Collective communication
------------------------
Each iteration uses 3 ``block_vdot`` calls -> **3 Allreduces, independent of B**
(O(1) in B): ``(R~^H R, R^H R)`` packed once, ``R~^H V`` once, ``(T^H S, T^H T)``
packed once. A naive per-pair scalar implementation needs ``3*B^2`` calls
(48 for B=4); the old single-source path needs ``5*B`` (20 for B=4). The final
true-residual check adds 1 more.

Conventions
-----------
* Do not ``import torch`` in the library; use ``import pyqcu.cann as _torch``
  uniformly (NPU complex compatibility layer); operators not yet wrapped by
  ``pyqcu.cann`` (``cat``/``where``/SVD/triangular solve, etc.) go through
  ``_torch.torch``, matching existing style in
  ``pyqcu/torch/tools/_linalg.py``.
* **Exported** (2026-12-02): ``pyqcu.torch.solver.__all__`` and
  ``pyqcu.solver.__all__`` both export ``block_bicgstab`` in lexicographic
  order. The backend-agnostic facade is ``solve_mrhs`` in
  ``pyqcu/solver/_mrhs.py`` (backend capability gate + independent true
  residual).
* **MPI**: all scalars go through ``block_vdot`` (global Gram via one Allreduce);
  this module has **no** rank-local inner products, so across ranks the
  coefficients, active sets, and stopping decisions are bitwise identical. This
  is the fundamental difference from ``_bistabcg_batch`` (rank-local scalars).
  2-rank measured ALL PASS: ``OMP_NUM_THREADS=1 prterun -n 2 python3
  data/tmp/quda-pyqcu/test_block_krylov.py``.
* **Known algorithmic limitation**: ``variant="block"`` does not converge on a
  wide spectrum (cond=1e4) (true residual 0.43 after 800 iterations). Block
  BiCGStab has no residual-minimization property, so failure of the block
  ``omega`` step is an **algorithmic property**, not a bug. The production
  default remains ``variant="diagonal"``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pyqcu.cann as _torch
from pyqcu.torch.tools._linalg import block_vdot

__all__ = ["block_bicgstab"]

_TAG = "PYQCU::SOLVER::BLOCK_BICGSTAB"


# ---------------------------------------------------------------------------
# Shapes / small utilities
# ---------------------------------------------------------------------------
def _inner_size(shape: Sequence[int]) -> int:
    size = 1
    for extent in shape:
        size *= int(extent)
    return size


def _apply(coeff: Any, flat: Any) -> Any:
    """Row-form block-vector times column-convention coefficient:
    ``y_i = sum_j coeff[j, i] * x_j``.

    Production block tensors are ``[a, ...]`` (the leading axis is the batch
    dimension, i.e. "rows"). Under the column convention ``X @ coeff``
    generalizes per-RHS scalar multiplication ``x_i * c_i``; the row-form
    implementation is ``coeff^T @ X``. With ``a = 1`` it reduces to scalar
    multiplication.
    """
    return _torch.matmul(coeff.transpose(0, 1), flat)


def _sqrt_diag(gram: Any) -> Any:
    """``[B, B]`` Gram -> per-component 2-norm ``[B]`` (real part of the
    diagonal, clamped non-negative)."""
    diagonal = _torch.torch.diagonal(gram).real.contiguous()
    return _torch.sqrt(diagonal.clamp(min=0.0))


def _finite(value: Any) -> bool:
    return bool(_torch.isfinite(value).all().item())


def _eye_like(matrix: Any) -> Any:
    return _torch.eye(int(matrix.shape[0]), dtype=matrix.dtype,
                      device=matrix.device)


def _cat(blocks: Sequence[Any], dim: int = 0) -> Any:
    """``cat`` (not yet wrapped by ``pyqcu.cann``; goes through ``_torch.torch``)."""
    fn = getattr(_torch, "cat", None)
    if fn is not None:
        return fn(list(blocks), dim=dim)
    return _torch.torch.cat(list(blocks), dim=dim)


def _diag_matrix(values: Any) -> Any:
    """``[a]`` diagonal values -> ``[a, a]`` diagonal matrix (conservative path)."""
    fn = getattr(_torch, "diag", None)
    if fn is not None:
        return fn(values)
    return _torch.torch.diag(values)


def _diagonal_of(matrix: Any) -> Any:
    return _torch.torch.diagonal(matrix).contiguous()


def _on_npu_complex(matrix: Any) -> bool:
    return (matrix.device.type == "npu"
            or bool(getattr(_torch, "force_use_npu", False))) \
        and bool(_torch.torch.is_complex(matrix))


def _svd(matrix: Any) -> Tuple[Any, Any, Any]:
    """``[a, a]`` thin SVD; NPU complex input uses the CPU compatibility path
    (same style as ``pyqcu.cann``)."""
    if _on_npu_complex(matrix):
        u, s, vh = _torch.torch.linalg.svd(matrix.cpu(), full_matrices=False)
        return u.to(matrix.device), s.to(matrix.device), vh.to(matrix.device)
    return _torch.torch.linalg.svd(matrix, full_matrices=False)


def _triangular_solve(matrix: Any, rhs: Any, *, upper: bool) -> Any:
    if _on_npu_complex(matrix):
        return _torch.torch.linalg.solve_triangular(
            matrix.cpu(), rhs.cpu(), upper=upper).to(matrix.device)
    return _torch.torch.linalg.solve_triangular(matrix, rhs, upper=upper)


def _rank_cut(matrix: Any, rcond: float) -> Tuple[int, Any, Any, Any]:
    """Numerical rank determination: returns ``(rank, u, s, vh)``; on SVD
    failure returns ``(-1, None, None, None)``.

    Block coefficient matrices are only ``[a, a]`` (a <= ~16), so SVD cost is
    negligible, but its **relative singular-value cutoff** is the only reliable
    way to recognize "two block directions linearly dependent / a column
    converged to machine precision" as deflation: with direct LU the
    rank-deficient matrix returns a "finite but huge" garbage solution and drags
    the whole block into NaN (measured: inverting ``omega_prev`` with condition
    number 2e18 made the iteration-5 residual jump from 1e-3 to 1e0 and crash
    to 1e10 at iteration 6).
    """
    try:
        u, s, vh = _svd(matrix)
    except RuntimeError:
        return -1, None, None, None
    if s.numel() == 0:
        return 0, u, s, vh
    cutoff = max(float(rcond) * float(s.reshape(-1)[0].real), 0.0)
    rank = int((s.real > cutoff).sum().item())
    return rank, u, s, vh


def _pinv_apply(u: Any, s: Any, vh: Any, rhs: Any, rcond: float) -> Any:
    """Truncated SVD pseudoinverse (minimum-norm solution): on rank deficiency
    equivalent to block-direction deflation."""
    if s is None or s.numel() == 0:
        return _torch.zeros_like(rhs)
    cutoff = max(float(rcond) * float(s.reshape(-1)[0].real), 0.0)
    keep = s.real > cutoff
    if not bool(keep.any().item()):
        return _torch.zeros_like(rhs)
    inv_s = _torch.torch.where(
        keep, _torch.torch.reciprocal(s), _torch.zeros_like(s.real))
    pinv = _torch.matmul(vh.transpose(0, 1).conj() * inv_s.reshape(1, -1),
                         u.transpose(0, 1).conj())
    return _torch.matmul(pinv, rhs)


def _solve_small(matrix: Any, rhs: Any, *, rcond: float = 1e-12,
                 hermitian: bool = False) -> Any:
    """Solve the ``[a, a]`` small system ``matrix @ Y = rhs`` (``rhs`` may be
    ``[a, m]``).

    Path priority:

    1. **Rank deficient (relative singular value < rcond) -> truncated
       pseudoinverse**: a necessary part of block Krylov; equivalent to
       deflating linearly dependent/converged block directions. Without it,
       inverting a rank-deficient ``rho``/``omega`` yields a "finite but huge"
       garbage solution that destroys the whole block.
    2. Full rank + ``hermitian=True``: **Cholesky back-substitution of the
       Gram** -- the ``R`` in ``T^H T = R^H R`` is exactly the upper-triangular
       factor of the ``T`` block QR, and ``Y = R^{-1}(R^{-H} rhs)`` is the
       numerical form of block orthogonal projection. This is where "block
       orthogonalization" actually happens in this implementation.
    3. Full rank: direct LU solve (``pyqcu.cann.linalg_solve``, NPU complex uses
       the CPU compatibility path). At full rank it is more accurate than the
       pseudoinverse -- bitwise same-trajectory agreement between B=1 and
       ``_bistabcg_batch`` depends on this (``alpha = rho / <r~,v>`` must be a
       true division, not a quantity reconstructed by SVD).
    4. Fallback: non-finite input returns 0 (that RHS is then frozen/marked
       unconverged).

    ``a`` is only the number of active right-hand sides (production max ~6-16),
    so dense direct solves have no performance concern; the real cost is two
    batched matvecs and three Allreduces per iteration.
    """
    size = int(matrix.shape[0])
    if size == 0:
        return _torch.zeros_like(rhs)
    if not (_finite(matrix) and _finite(rhs)):
        return _torch.zeros_like(rhs)
    rank, u, s, vh = _rank_cut(matrix, rcond)
    if rank == 0:
        return _torch.zeros_like(rhs)
    if rank < size:
        return _pinv_apply(u, s, vh, rhs, rcond)
    if hermitian:
        try:
            if _on_npu_complex(matrix):
                chol = _torch.torch.linalg.cholesky(matrix.cpu()).to(matrix.device)
            else:
                chol = _torch.torch.linalg.cholesky(matrix)
            # matrix = L L^H (chol is lower-triangular L): first solve L y = rhs, then L^H x = y.
            forward = _triangular_solve(chol, rhs, upper=False)
            solved = _triangular_solve(chol.transpose(0, 1).conj(), forward,
                                       upper=True)
            if _finite(solved):
                return solved
        except RuntimeError:
            pass
    try:
        solved = _torch.linalg_solve(matrix, rhs)
        if _finite(solved):
            return solved
    except RuntimeError:
        pass
    if u is not None:
        return _pinv_apply(u, s, vh, rhs, rcond)
    try:
        return _torch.linalg_solve(matrix + _eye_like(matrix) * float(rcond), rhs)
    except RuntimeError:
        return _torch.zeros_like(rhs)


# ---------------------------------------------------------------------------
# Coefficient construction: block path (true block Krylov)
# ---------------------------------------------------------------------------
def _block_beta(rho: Any, rho_prev: Any, alpha_prev: Any, omega_prev: Any,
                first: bool, rcond: float) -> Any:
    """``beta_k = rho_{k-1}^{-1} rho_k alpha_{k-1} omega_{k-1}^{-1}`` ([a,a]).

    At iteration 0 ``rho_prev = alpha_prev = omega_prev = I`` (aligned with the
    old implementation ``rho_prev/alpha/omega = ones([B])``), so
    ``beta_0 = rho_0``.
    """
    if first:
        return rho
    return _torch.matmul(
        _torch.matmul(
            _torch.matmul(_solve_small(rho_prev, _eye_like(rho_prev),
                                       rcond=rcond), rho),
            alpha_prev),
        _solve_small(omega_prev, _eye_like(omega_prev), rcond=rcond))


def _block_alpha(gram_rv: Any, rho: Any, rcond: float) -> Any:
    """``alpha = (R~^H V)^{-1} rho``: block biorthogonality condition ``R~^H S = 0``."""
    return _solve_small(gram_rv, rho, rcond=rcond)


def _block_omega(gram_tt: Any, gram_ts: Any, rcond: float) -> Any:
    """``omega = (T^H T)^{-1} (T^H S)``: block least squares / orthogonal projection."""
    return _solve_small(gram_tt, gram_ts, rcond=rcond, hermitian=True)


# ---------------------------------------------------------------------------
# Coefficient construction: conservative path (per-RHS coefficients + block inner product + locking) -- not block Krylov
# ---------------------------------------------------------------------------
def _safe_div(numerator: Any, denominator: Any, eps: float = 1e-30) -> Any:
    """Complex-safe division: returns 0 where ``|denominator| < eps`` (that RHS is left to locking/fallback)."""
    magnitude = _torch.abs(denominator)
    safe = _torch.torch.where(magnitude < eps, _torch.torch.ones_like(denominator),
                              denominator)
    return _torch.torch.where(magnitude < eps,
                              _torch.torch.zeros_like(numerator),
                              numerator / safe)


def _diagonal_beta(rho: Any, rho_prev: Any, alpha_prev: Any, omega_prev: Any,
                   first: bool, _rcond: float = 1e-12) -> Any:
    """Per-RHS scalar ``beta = (rho/rho_prev)(alpha/omega)`` assembled as a diagonal matrix.

    Same term-by-term formula as ``_bistabcg_batch:462``: at iteration 0 with
    ``rho_prev=alpha=omega=1``, ``beta_0 = rho_0``, so ``first`` returns
    ``diag(rho_diag)`` directly.
    """
    rho_d = _diagonal_of(rho)
    if first:
        return _diag_matrix(rho_d)
    beta = (_safe_div(rho_d, _diagonal_of(rho_prev))
            * _safe_div(_diagonal_of(alpha_prev), _diagonal_of(omega_prev)))
    return _diag_matrix(beta)


def _diagonal_alpha(gram_rv: Any, rho: Any, _rcond: float = 1e-12) -> Any:
    return _diag_matrix(_safe_div(_diagonal_of(rho), _diagonal_of(gram_rv)))


def _diagonal_omega(gram_tt: Any, gram_ts: Any, _rcond: float = 1e-12) -> Any:
    return _diag_matrix(_safe_div(_diagonal_of(gram_ts), _diagonal_of(gram_tt)))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def block_bicgstab(b: Any,
                   matvec_batch: Callable[[Any], Any],
                   tol: float = 1e-6,
                   max_iter: int = 1000,
                   atol: float = 0.0,
                   *,
                   if_rtol: bool = True,
                   lock: bool = True,
                   variant: str = "block",
                   rcond: float = 1e-12,
                   reliable_update: Optional[int] = None,
                   comm: Any = None,
                   verbose: bool = False,
                   trace: Optional[List[Dict[str, Any]]] = None,
                   ) -> Tuple[Any, List[int], List[bool]]:
    """Block BiCGStab: solve ``B`` right-hand sides of the same operator
    described by ``matvec_batch`` in one call.

    Parameters
    ----------
    b
        ``[B, ...]`` block right-hand sides (leading axis is the batch
        dimension, trailing dimensions arbitrary, e.g. PyQCU production layout
        ``[B, e, X, Y, Z, T/2]``). The initial guess is always ``x_0 = 0``
        (consistent with ``_bistabcg_batch:430``; inverse iterations building
        null vectors rely on this semantics).
    matvec_batch
        Batched matvec ``[a, ...] -> [a, ...]``. **Must support any leading
        batch size a** -- after convergence locking the active block shrinks
        and the passed block is a subset of the original.
    tol, max_iter, atol
        Per-RHS criterion ``||r_i|| <= max(tol*||b_i||, atol)`` (``if_rtol=True``,
        default; production path ``_multigrid.py:612`` also uses relative
        tolerance ``nv_tol``). With ``if_rtol=False`` the criterion is
        ``max(tol, atol)``. ``atol`` is an absolute floor, default 0.
    if_rtol
        Relative/absolute tolerance semantics switch, named consistently with
        ``_bistabcg_batch(if_rtol=...)``.
    lock
        ``True`` (default) -> convergence locking (converged RHS frozen and
        removed from the active block); ``False`` -> joint stopping (all RHS
        run until the last one converges), for comparison.
    variant
        ``"block"`` (default) -> true block Krylov (``[a,a]`` matrix
        coefficients); ``"diagonal"`` -> conservative path: per-RHS
        coefficients + block Gram diagonal + locking, **not** block Krylov
        (iteration trajectory bitwise identical to B independent single-source
        BiCGStab).
    rcond
        Small-system rank-deficiency threshold (relative to the largest
        singular value). Block directions with relative singular value below it
        are deflated (truncated pseudoinverse) instead of being amplified to
        NaN by ``1/eps``.
    reliable_update
        Every N iterations, replace the recurrence residual with the true
        residual ``b - A x`` and reset block coefficient state (Sleijpen-van
        der Vorst residual replacement). **Required for block BiCGStab**: the
        block recurrence residual stalls near 1e-7 while the true residual
        stays at 1e-6 (measured), causing false convergence.
        **Default ``None`` -> 20 for the block path, 0 (disabled) for the
        conservative path**: the conservative path's per-RHS coefficients
        follow the bitwise same trajectory as single-source BiCGStab (V1/V2),
        and adding replacement breaks that equivalence; the block path enables
        it by default because otherwise it stalls at false convergence (V2c
        measured). ``0`` explicitly disables it for comparison experiments.
        Each replacement adds 1 batched matvec.
    comm
        Override communicator for collectives (default falls back per
        ``_linalg._communicator`` rules).
    verbose
        Print per-iteration information (repository style
        ``PYQCU::SOLVER::BLOCK_BICGSTAB:``).
    trace
        When given a list, append per-iteration diagnostic dicts (``iteration``/
        ``active``/``rho``/``res_norm``/``alpha``/``omega``/``r``/``r_tilde``/
        ``s``/``t``), and append at the end ``{"final": True, "true_residual":
        [...], "true_converged": [...]}``.

    Returns
    -------
    (x, iterations_per_rhs, converged_mask)
        ``x``: ``[B, ...]`` solution block; ``iterations_per_rhs[i]``: number
        of iterations in which right-hand side ``i`` **actually participated**
        (stops growing after locking; ``sum`` is total vector matvec effort;
        under joint stopping it equals block iteration count times B);
        ``converged_mask[i]``: convergence flag based on the **true residual**
        ``b - A x`` (recomputed in the final round) -- BiCGStab's recurrence
        residual drifts, so it is not used for the conclusion.
    """
    if b.ndim < 1:
        raise ValueError("block_bicgstab 的 b 必须有批维，形如 [B, ...]")
    if variant not in ("block", "diagonal"):
        raise ValueError(f"未知 variant={variant!r}，只支持 'block' / 'diagonal'")
    batch = int(b.shape[0])
    shape = tuple(int(extent) for extent in b.shape)
    inner = _inner_size(shape[1:])
    dtype = b.dtype
    device = b.device
    iterations: List[int] = [0] * batch
    if batch == 0:
        return (_torch.zeros(shape, dtype=dtype, device=device), iterations, [])

    block = variant == "block"
    # Defaults depend on the path: the block path's recurrence residual drifts
    # to false convergence, so residual replacement is required; the
    # conservative path's per-RHS coefficients share the single-source BiCGStab
    # trajectory, which replacement would break.
    replace_every = (20 if block else 0) if reliable_update is None \
        else max(0, int(reliable_update))

    x = _torch.zeros([batch, inner], dtype=dtype, device=device)
    r = _flat_copy(b, batch, inner)
    r_tilde = _flat_copy(b, batch, inner)
    p = _torch.zeros([batch, inner], dtype=dtype, device=device)
    v = _torch.zeros([batch, inner], dtype=dtype, device=device)
    s = _torch.zeros([batch, inner], dtype=dtype, device=device)
    t = _torch.zeros([batch, inner], dtype=dtype, device=device)

    # Folded state: aligned with _bistabcg_batch's
    # rho_prev/alpha/omega = ones([B]); the matrix version uses identity
    # matrices, ensuring beta = rho_0 at iteration 0 (-> B=1 follows the same
    # trajectory step by step as the old implementation).
    rho_prev = _torch.eye(batch, dtype=dtype, device=device)
    alpha_prev = _torch.eye(batch, dtype=dtype, device=device)
    omega_prev = _torch.eye(batch, dtype=dtype, device=device)

    # Initial residual norm ||r_0|| = ||b||: one block_vdot (global norm, MPI-correct).
    gram_rr = block_vdot(r, r, comm=comm)
    b_norm = [float(value) for value in _sqrt_diag(gram_rr).reshape(-1)]
    if trace is not None:
        trace.append({"iteration": -1, "initial_gram": gram_rr.detach().clone(),
                      "res_norm": list(b_norm)})
    if if_rtol:
        thresholds = [max(float(tol) * value, float(atol)) for value in b_norm]
    else:
        thresholds = [max(float(tol), float(atol)) for _ in range(batch)]
    # Zero right-hand sides (||b||=0 -> threshold 0) are immediately considered
    # converged: x = 0 is the solution.
    converged_flags = [b_norm[i] <= thresholds[i] for i in range(batch)]
    active: List[int] = [i for i in range(batch) if not converged_flags[i]]

    if verbose:
        print(f"{_TAG}:\n batch={batch} n={inner} dtype={dtype} "
              f"variant={variant} lock={lock} tol={tol} atol={atol} "
              f"if_rtol={if_rtol} max_iter={max_iter}", flush=True)

    if block:
        make_beta, make_alpha, make_omega = _block_beta, _block_alpha, _block_omega
    else:
        make_beta, make_alpha, make_omega = (
            _diagonal_beta, _diagonal_alpha, _diagonal_omega)

    first = True
    performed = 0
    for it in range(int(max_iter)):
        if not active:
            break
        a = len(active)
        active_index = _torch.as_tensor(active, dtype=_torch.long, device=device)
        r_tilde_act = r_tilde.index_select(0, active_index)
        r_act = r.index_select(0, active_index)

        # ---- 1. Packed block inner products (1 Allreduce): rho = R~^H R and
        # R^H R (norms)
        packed = block_vdot(_cat([r_tilde_act, r_act], 0),
                           _cat([r_act, r_act], 0), comm=comm)
        rho = packed[:a, :a]
        norm_active = _sqrt_diag(packed[a:, a:])

        # ---- 2. Convergence locking: freeze RHS already satisfying the
        # criterion at the start of this iteration
        keep: List[int] = []
        dropped: List[int] = []
        norm_list = [float(value) for value in norm_active.reshape(-1)]
        # lock=False is **joint stopping**: all RHS iterate together until the
        # last one satisfies the criterion.
        # Early versions only had the `lock and ...` branch, so when lock=False
        # keep was always all rows and dropped always empty, `if a == 0: break`
        # never triggered, and it always ran the full max_iter (measured on the
        # same well-conditioned system: lock=True 7/6 iterations, lock=False 200).
        # Note this likewise **must confirm with the true residual**: the
        # recurrence residual drifts (see the suspect block below).
        if not lock and a and all(
                norm_list[position] <= thresholds[active[position]]
                for position in range(a)):
            x_all = x.reshape(shape)
            true_block = _flat_copy(b, batch, inner) - _flat_result(
                matvec_batch(x_all), batch, inner)
            true_norm_all = [float(value) for value in
                             _sqrt_diag(block_vdot(true_block, true_block,
                                                   comm=comm)).reshape(-1)]
            if all(true_norm_all[rhs] <= thresholds[rhs] for rhs in active):
                for rhs in active:
                    converged_flags[rhs] = True
                active = []
                break
        # The recurrence residual drifts (see 9b below), so the **locking
        # criterion must use the true residual**: pay for one ``b - A x`` only
        # to confirm when the recurrence residual has already passed the gate.
        # Early versions trusted the recurrence residual directly and "converged"
        # at iteration 7 while the true residual stayed at 6e-02 (8 orders above
        # the threshold) -- and with reliable_update defaulting to 20, the first
        # replacement had not even happened.
        suspect = [position for position in range(a)
                   if norm_list[position] <= thresholds[active[position]]]
        if suspect:
            x_all = x.reshape(shape)
            true_block = _flat_copy(b, batch, inner) - _flat_result(
                matvec_batch(x_all), batch, inner)
            true_norm_all = [float(value) for value in
                             _sqrt_diag(block_vdot(true_block, true_block,
                                                   comm=comm)).reshape(-1)]
            confirmed = {active[position] for position in suspect
                         if true_norm_all[active[position]] <= thresholds[active[position]]}
        else:
            confirmed = set()
        for position in range(a):
            rhs = active[position]
            if lock and rhs in confirmed:
                converged_flags[rhs] = True
                dropped.append(rhs)
            else:
                keep.append(position)
        if dropped:
            if verbose:
                print(f"{_TAG}:\n iter {it}: lock {dropped} "
                      f"(residual within tolerance)", flush=True)
            keep_index = _torch.as_tensor(keep, dtype=_torch.long, device=device)
            rho = rho.index_select(0, keep_index).index_select(1, keep_index)
            rho_prev = rho_prev.index_select(0, keep_index).index_select(1, keep_index)
            alpha_prev = alpha_prev.index_select(0, keep_index).index_select(1, keep_index)
            omega_prev = omega_prev.index_select(0, keep_index).index_select(1, keep_index)
            active = [active[position] for position in keep]
            a = len(active)
            if a == 0:
                break
            active_index = _torch.as_tensor(active, dtype=_torch.long, device=device)
            r_tilde_act = r_tilde.index_select(0, active_index)
            r_act = r.index_select(0, active_index)

        # ---- 3. Block coefficient beta ([a,a]; a=1 is (rho/rho_prev)(alpha/omega))
        beta = make_beta(rho, rho_prev, alpha_prev, omega_prev, first, rcond)

        # ---- 4. Search-direction block P = R + (P - omega V) beta
        p_act = p.index_select(0, active_index)
        v_act = v.index_select(0, active_index)
        p_new = r_act + _apply(beta, p_act - _apply(omega_prev, v_act))
        p[active_index] = p_new

        # ---- 5. V = A P (single batched matvec)
        v_new = _flat_result(matvec_batch(p_new.reshape([a] + list(shape[1:]))),
                             a, inner)
        v[active_index] = v_new

        # ---- 6. alpha (1 Allreduce + [a,a] small system)
        gram_rv = block_vdot(r_tilde_act, v_new, comm=comm)
        alpha = make_alpha(gram_rv, rho, rcond)

        # ---- 7. S = R - V alpha; T = A S (single batched matvec)
        s_new = r_act - _apply(alpha, v_new)
        s[active_index] = s_new
        t_new = _flat_result(matvec_batch(s_new.reshape([a] + list(shape[1:]))),
                             a, inner)
        t[active_index] = t_new

        # ---- 8. omega = (T^H T)^{-1}(T^H S): block orthogonal projection
        # (1 Allreduce)
        packed_ts = block_vdot(_cat([t_new, t_new], 0),
                              _cat([s_new, t_new], 0), comm=comm)
        gram_ts = packed_ts[:a, :a]
        gram_tt = packed_ts[:a, a:]
        omega = make_omega(gram_tt, gram_ts, rcond)

        # ---- 9. X += P alpha + S omega；R = S - T omega
        x[active_index] = x[active_index] + _apply(alpha, p_new) \
            + _apply(omega, s_new)
        r_new = s_new - _apply(omega, t_new)
        r[active_index] = r_new

        # ---- 9b. Residual replacement (reliable update): every reliable_update
        # iterations, overwrite the recurrence residual with the true residual
        # ``b - A x`` and reset shadow vectors and block coefficient state. This
        # is Sleijpen & van der Vorst's standard residual replacement -- **without
        # it the block recurrence residual drifts to false convergence** (measured
        # B=4 SPD system: recurrence residual 5e-9 while true residual still
        # 2e-6; recurrence stalls near 1e-7 while true residual stays at 1e-6;
        # after replacement, true residual 7.4e-9 at iteration 36).
        # `reliable_update=0` disables it for comparison experiments.
        if replace_every and (it + 1) % replace_every == 0:
            r_true_block = _flat_copy(b, batch, inner) - _flat_result(
                matvec_batch(x.reshape(shape)), batch, inner)
            r[active_index] = r_true_block[active_index]
            r_tilde[active_index] = r_true_block[active_index]
            p[active_index] = 0
            v[active_index] = 0
            s[active_index] = 0
            t[active_index] = 0
            size = len(active)
            rho_prev = _torch.eye(size, dtype=dtype, device=device)
            alpha_prev = _torch.eye(size, dtype=dtype, device=device)
            omega_prev = _torch.eye(size, dtype=dtype, device=device)
            first = True

        # ---- 10. State advance, counters, diagnostics
        if not (replace_every and (it + 1) % replace_every == 0):
            rho_prev = rho
            alpha_prev = alpha
            omega_prev = omega
            first = False
        performed = it + 1
        for rhs in active:
            iterations[rhs] += 1
        if not (_finite(x.index_select(0, active_index)) and _finite(r_new)):
            # Numerical breakdown (extremely non-normal operator): freeze these
            # right-hand sides, leaving fallback to the caller.
            if verbose:
                print(f"{_TAG}:\n iter {it}: non-finite block update, "
                      f"freeze {active}", flush=True)
            for rhs in active:
                converged_flags[rhs] = False
            break
        if trace is not None:
            trace.append({
                "iteration": it,
                "active": list(active),
                "rho": rho.detach().clone(),
                "alpha": alpha.detach().clone(),
                "omega": omega.detach().clone(),
                "res_norm": norm_list,
                "r": r_act.detach().clone(),
                "r_tilde": r_tilde_act.detach().clone(),
                "s": s_new.detach().clone(),
                "t": t_new.detach().clone(),
            })
        if verbose:
            print(f"{_TAG}:\n iter {it}: active={active} "
                  f"res={['%.3e' % value for value in norm_list]}", flush=True)

    # ---- Final true-residual recheck: the recurrence residual drifts, so
    # converged_mask is based on the true residual.
    r_true = _flat_copy(b, batch, inner) - _flat_result(
        matvec_batch(x.reshape(shape)), batch, inner)
    true_gram = block_vdot(r_true, r_true, comm=comm)
    true_norm = [float(value) for value in _sqrt_diag(true_gram).reshape(-1)]
    converged_mask = [bool(true_norm[i] <= thresholds[i]) for i in range(batch)]
    if trace is not None:
        trace.append({"final": True, "true_residual": true_norm,
                      "true_converged": list(converged_mask),
                      "block_iterations": performed})
    if verbose:
        print(f"{_TAG}:\n done: block_iterations={performed} "
              f"iterations_per_rhs={iterations} true_residual={true_norm}",
              flush=True)
    return (x.reshape(shape), iterations, converged_mask)


# ---------------------------------------------------------------------------
# View helpers (placed at the end to preserve reading order)
# ---------------------------------------------------------------------------
def _flat_copy(block: Any, batch: int, inner: int) -> Any:
    """``[B, ...]`` -> fresh ``[B, n]`` buffer (written in place later)."""
    return block.reshape(batch, inner).clone()


def _flat_result(block: Any, batch: int, inner: int) -> Any:
    """matvec result ``[a, ...]`` -> ``[a, n]`` (reshape view; caller copies if needed)."""
    return block.reshape(batch, inner)
