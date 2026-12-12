"""P2 right-preconditioned **block BiCGStab** on the native CUDA Schur operator.

STATUS (2026-12-12): the *true block* variant implemented here **diverges on
the L24 production operator** — recursive residual 1.26 -> 0.25 (iteration 3)
then back up to 2e2 by iteration 20 and NaN at 13 in the 1e-12 run, with
rcond 1e-10/1e-12 alike (jobs 75509644/75510014, 4 DCU).  The synthetic SPD
cross-check against ``pyqcu/torch/solver/_block_krylov.py::block_bicgstab``
agrees to 4e-7 in x, so the recurrence is right; the failure matches the
reference module's documented wide-spectrum breakdown of the block variant.
Per the P2 task-book rule this path is **not** the production default
(MRHS ``--num-src`` remains the supported multi-source mode).  The module and
the ``--block-solver`` switch stay as an experimental entry point: the
persistent V-cycle ABI, the Schur rhs prepare and the even-field reconstruct
are validated and reusable (P5 deflation / Python-side FGMRES).

The point solver (``applyCloverMultigridQcu``) runs FGMRES + Legacy MG in one
native call.  For the sush-style production pattern -- four Laplace-eigen
spin sources on one time slice -- the four right-hand sides share the same
gauge/Clover hierarchy and a nearly degenerate low-mode spectrum, so a block
Krylov can trade the per-RHS Krylov space for one coupled recursion.

This module keeps the *numerics* (block coefficients, locking, reliable
update) in Python/NumPy and delegates every operator application to callables:

* ``matvec(block) -> block``: the Schur operator ``S = A_oo - k^2 D_oe
  A_ee^-1 D_eo`` on a ``[a, 12, X//2 ...]`` odd-half block, one column per
  native call (``applyCloverBistabCgDslashQcu``);
* ``preconditioner(block) -> block``: one Legacy/mixed MG V-cycle per column
  via the persistent ``applyCloverMultigridPreconditionerQcu`` entry (P2);
* ``gram(a, b) -> np.ndarray[a, b]``: the global Gram ``G[i,j] = <a_i, b_j>``
  (MPI Allreduce over rank-local slabs; one reduction per Gram).

The recurrence is the standard **right-preconditioned** block BiCGStab from
``pyqcu/torch/solver/_block_krylov.py`` (``variant="block"``), extended with
``M^{-1}`` on the two search directions:

    Z = M^{-1} P,  V = A Z     (instead of V = A P)
    Sh = M^{-1} S, T = A Sh
    X += Z alpha + Sh omega,   R = S - T omega

so ``alpha``/``omega``/``beta`` keep the unpreconditioned formulas.  Per-RHS
convergence locking freezes a source once its **true** residual passes the
threshold; a reliable update every ``reliable_update`` iterations replaces the
recursive residual with ``b - A x`` and restarts the block recurrence (the
same Sleijpen-van der Vorst replacement the torch reference needs).

Design rules borrowed from the reference module:

* the small ``[a, a]`` systems are solved on the host with a Cholesky path for
  Hermitian Grams and a truncated SVD pseudo-inverse on rank deficiency;
* ``a = 1`` degenerates to scalar preconditioned BiCGStab, so a one-source
  run is a direct control experiment against ``applyCloverMultigridQcu``.
"""

from __future__ import annotations

import numpy as np
import torch

_TAG = "PYQCU::SOLVER::BLOCK_MG"


# ---------------------------------------------------------------------------
# Small [a, a] systems (host, complex128)
# ---------------------------------------------------------------------------
def _solve_small(matrix: np.ndarray, rhs: np.ndarray, *,
                 rcond: float = 1e-12, hermitian: bool = False) -> np.ndarray:
    """Solve ``matrix @ Y = rhs`` with rank-deficiency deflation.

    Mirrors ``_block_krylov._solve_small``: truncated SVD pseudo-inverse when
    the relative singular value drops below ``rcond``, Cholesky for Hermitian
    Grams, LU otherwise.  ``matrix`` is ``[a, a]``, ``rhs`` is ``[a, m]``.
    """
    size = matrix.shape[0]
    if size == 0:
        return np.zeros_like(rhs)
    if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
        return np.zeros_like(rhs)
    singular = np.linalg.svd(matrix, compute_uv=False)
    cutoff = max(float(rcond) * float(singular[0]), 0.0)
    rank = int((singular > cutoff).sum())
    if rank == 0:
        return np.zeros_like(rhs)
    if rank < size:
        u, s, vh = np.linalg.svd(matrix, full_matrices=False)
        keep = s > cutoff
        inv_s = np.where(keep, np.reciprocal(s), 0.0)
        return vh.conj().T @ (inv_s[:, None] * (u.conj().T @ rhs))
    if hermitian:
        try:
            chol = np.linalg.cholesky(matrix)
            forward = np.linalg.solve(chol, rhs)
            solved = np.linalg.solve(chol.conj().T, forward)
            if np.isfinite(solved).all():
                return solved
        except np.linalg.LinAlgError:
            pass
    try:
        solved = np.linalg.solve(matrix, rhs)
        if np.isfinite(solved).all():
            return solved
    except np.linalg.LinAlgError:
        pass
    return np.zeros_like(rhs)


def _block_beta(rho, rho_prev, alpha_prev, omega_prev, first, rcond):
    """``beta = rho_prev^{-1} rho alpha_prev omega_prev^{-1}`` (identity on the first round)."""
    if first:
        return rho
    eye = np.eye(rho_prev.shape[0], dtype=rho_prev.dtype)
    return (_solve_small(rho_prev, eye, rcond=rcond) @ rho @ alpha_prev
            @ _solve_small(omega_prev, eye, rcond=rcond))


def _apply(coeff: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
    """``y_i = sum_j coeff[j, i] * x_j`` for a ``[a, inner]`` block (reference convention)."""
    return torch.matmul(coeff.transpose(0, 1), block)


def _sqrt_diag(gram: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(np.real(np.diag(gram)), 0.0, None))


# ---------------------------------------------------------------------------
# Block BiCGStab
# ---------------------------------------------------------------------------
def block_bicgstab_native(
        b: torch.Tensor,
        matvec,
        preconditioner,
        gram,
        *,
        tol: float = 1.0e-9,
        max_iter: int = 2000,
        reliable_update: int = 20,
        lock: bool = True,
        rcond: float = 1e-12,
        verbose: bool = False,
        trace: list | None = None):
    """Right-preconditioned block BiCGStab with per-RHS locking.

    Parameters
    ----------
    b
        ``[B, 12, ...]`` odd-half right-hand block on the device (the Schur
        problem lives on one parity).  ``x_0 = 0``.
    matvec, preconditioner
        ``block -> block`` on the same device; may be invoked with any active
        block size ``1 <= a <= B``.  Both must return a fresh tensor.
    gram
        ``(a_flat, b_flat) -> np.ndarray[a, b]`` complex128, global (MPI)
        Gram ``G[i,j] = <a_i, b_j>``.

    Returns
    -------
    dict with ``x`` (``[B, 12, ...]``), ``iterations`` (per RHS),
    ``converged`` (per RHS, judged on the final true residual),
    ``true_norm`` and ``blocks`` (block-iteration count).
    """
    if b.ndim < 2:
        raise ValueError("block_bicgstab_native expects [B, 12, ...]")
    batch = int(b.shape[0])
    shape = tuple(int(extent) for extent in b.shape)
    inner = 1
    for extent in shape[1:]:
        inner *= extent
    dtype = b.dtype
    device = b.device
    iterations = [0] * batch
    flat_shape = (batch, inner)

    x = torch.zeros(flat_shape, dtype=dtype, device=device)
    r = b.reshape(flat_shape).clone()
    r_tilde = b.reshape(flat_shape).clone()
    p = torch.zeros_like(r)
    v = torch.zeros_like(r)
    s = torch.zeros_like(r)
    t = torch.zeros_like(r)

    rho_prev = torch.eye(batch, dtype=dtype, device=device)
    alpha_prev = torch.eye(batch, dtype=dtype, device=device)
    omega_prev = torch.eye(batch, dtype=dtype, device=device)

    gram_rr = gram(r, r)
    b_norm = _sqrt_diag(gram_rr)
    thresholds = [float(tol) * float(value) for value in b_norm]
    converged = [bool(b_norm[i] <= thresholds[i]) for i in range(batch)]
    active = [i for i in range(batch) if not converged[i]]

    def _flat(block):
        return block.reshape(len(block), inner)

    def _true_residual(index):
        x_block = x[index]
        result = matvec(x_block.reshape((len(index),) + shape[1:]))
        return _flat(b[index]) - _flat(result)

    if verbose:
        print(f"{_TAG}:\n batch={batch} inner={inner} tol={tol} "
              f"max_iter={max_iter} reliable_update={reliable_update}",
              flush=True)

    first = True
    blocks = 0
    for it in range(int(max_iter)):
        if not active:
            break
        a = len(active)
        index = torch.as_tensor(active, dtype=torch.long, device=device)
        r_act = r.index_select(0, index)
        rt_act = r_tilde.index_select(0, index)

        # ---- 1. packed Gram: rho = R~^H R and the recursive residual norms.
        packed = gram(torch.cat([rt_act, r_act], 0),
                      torch.cat([r_act, r_act], 0))
        rho = packed[:a, :a]
        norm_active = _sqrt_diag(packed[a:, a:])

        # ---- 2. locking on TRUE residuals only (recursive ones drift).
        suspect = [pos for pos in range(a)
                   if norm_active[pos] <= thresholds[active[pos]]]
        if suspect:
            true_block = _true_residual(index)
            true_gram = gram(true_block, true_block)
            true_active = _sqrt_diag(true_gram)
            confirmed = {active[pos] for pos in suspect
                         if true_active[pos] <= thresholds[active[pos]]}
        else:
            confirmed = set()
        keep, dropped = [], []
        for pos in range(a):
            if lock and active[pos] in confirmed:
                converged[active[pos]] = True
                dropped.append(active[pos])
            else:
                keep.append(pos)
        if not lock and a and all(
                norm_active[pos] <= thresholds[active[pos]]
                for pos in range(a)):
            true_block = _true_residual(index)
            true_gram = gram(true_block, true_block)
            true_active = _sqrt_diag(true_gram)
            if all(true_active[pos] <= thresholds[active[pos]]
                   for pos in range(a)):
                for rhs in active:
                    converged[rhs] = True
                active = []
                break
        if dropped:
            if verbose:
                print(f"{_TAG}:\n iter {it}: lock {dropped}", flush=True)
            keep_index = torch.as_tensor(keep, dtype=torch.long, device=device)
            rho = rho[np.ix_(keep, keep)]
            rho_prev = rho_prev.index_select(0, keep_index).index_select(1, keep_index)
            alpha_prev = alpha_prev.index_select(0, keep_index).index_select(1, keep_index)
            omega_prev = omega_prev.index_select(0, keep_index).index_select(1, keep_index)
            active = [active[pos] for pos in keep]
            a = len(active)
            if a == 0:
                break
            index = torch.as_tensor(active, dtype=torch.long, device=device)
            r_act = r.index_select(0, index)
            rt_act = r_tilde.index_select(0, index)

        # ---- 3. block coefficients (host [a, a], device copies for updates).
        beta = _block_beta(rho, rho_prev.cpu().numpy(),
                           alpha_prev.cpu().numpy(),
                           omega_prev.cpu().numpy(), first, rcond)
        beta_dev = torch.from_numpy(beta).to(device=device, dtype=dtype)
        omega_prev_dev = omega_prev

        # ---- 4. P = R + (P - omega V) beta.
        p_act = p.index_select(0, index)
        v_act = v.index_select(0, index)
        p_new = r_act + _apply(
            beta_dev, p_act - _apply(omega_prev_dev, v_act))
        p[index] = p_new

        # ---- 5. Z = M^{-1} P; V = A Z (native, one column per call).
        z_new = _flat(preconditioner(p_new.reshape((a,) + shape[1:])))
        v_new = _flat(matvec(z_new.reshape((a,) + shape[1:])))
        v[index] = v_new

        # ---- 6. alpha = (R~^H V)^{-1} rho.
        gram_rv = gram(rt_act, v_new)
        eye_a = np.eye(a, dtype=np.complex128)
        alpha = _solve_small(gram_rv, rho, rcond=rcond)
        alpha_dev = torch.from_numpy(alpha).to(device=device, dtype=dtype)

        # ---- 7. S = R - V alpha; Sh = M^{-1} S; T = A Sh.
        s_new = r_act - _apply(alpha_dev, v_new)
        s[index] = s_new
        sh_new = _flat(preconditioner(s_new.reshape((a,) + shape[1:])))
        t_new = _flat(matvec(sh_new.reshape((a,) + shape[1:])))
        t[index] = t_new

        # ---- 8. omega = (T^H T)^{-1} (T^H S).
        packed_ts = gram(torch.cat([t_new, t_new], 0),
                         torch.cat([s_new, t_new], 0))
        gram_ts = packed_ts[:a, :a]
        gram_tt = packed_ts[:a, a:]
        omega = _solve_small(gram_tt, gram_ts, rcond=rcond, hermitian=True)
        omega_dev = torch.from_numpy(omega).to(device=device, dtype=dtype)

        # ---- 9. X += Z alpha + Sh omega; R = S - T omega.
        x[index] = x[index] + _apply(alpha_dev, z_new) + _apply(omega_dev, sh_new)
        r_new = s_new - _apply(omega_dev, t_new)
        r[index] = r_new

        # ---- 10. reliable update: replace the recursive residual by b - A x.
        if reliable_update and (it + 1) % int(reliable_update) == 0:
            r_true = _true_residual(index)
            r[index] = r_true
            r_tilde[index] = r_true
            p[index] = 0
            v[index] = 0
            s[index] = 0
            t[index] = 0
            size = len(active)
            rho_prev = torch.eye(size, dtype=dtype, device=device)
            alpha_prev = torch.eye(size, dtype=dtype, device=device)
            omega_prev = torch.eye(size, dtype=dtype, device=device)
            first = True
        else:
            rho_prev = torch.from_numpy(rho).to(device=device, dtype=dtype)
            alpha_prev = alpha_dev
            omega_prev = omega_dev
            first = False

        blocks = it + 1
        for rhs in active:
            iterations[rhs] += 1
        if not (torch.isfinite(x.index_select(0, index)).all()
                and torch.isfinite(r_new).all()):
            for rhs in active:
                converged[rhs] = False
            if verbose:
                print(f"{_TAG}:\n iter {it}: non-finite update, freeze "
                      f"{active}", flush=True)
            break
        if trace is not None:
            trace.append({
                "iteration": it, "active": list(active),
                "res_norm": [float(value) for value in norm_active],
            })
        if verbose:
            print(f"{_TAG}:\n iter {it}: active={active} "
                  f"res={['%.3e' % float(value) for value in norm_active]}",
                  flush=True)

    # Final true-residual verdict for every RHS.
    true_block = _flat(b.reshape(flat_shape)) - _flat(
        matvec(x.reshape((batch,) + shape[1:])))
    true_gram = gram(true_block, true_block)
    true_norm = [float(value) for value in _sqrt_diag(true_gram)]
    converged = [bool(true_norm[i] <= thresholds[i]) for i in range(batch)]
    return {
        "x": x.reshape(shape),
        "iterations": iterations,
        "converged": converged,
        "true_norm": true_norm,
        "thresholds": thresholds,
        "blocks": blocks,
    }


# ---------------------------------------------------------------------------
# Native operator closures (one QcuSession, per-column ABI calls)
# ---------------------------------------------------------------------------
def make_qcu_ops(session, gauge, clovers, device):
    """Build ``(matvec, preconditioner, reconstruct)`` over a live QCU session.

    ``session`` must be a ``QcuSession`` opened with ``synchronize=False``;
    every closure performs one explicit device synchronization before its
    native batch (torch writes must be visible to the native stream) and one
    after (native writes must be visible to the next torch op, per the
    documented torch/QCU stream-race rule).
    """
    clover_even, clover_odd, clover_even_inv, clover_odd_inv = clovers

    def _sync():
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    def _run(name, *args):
        # Void ABI entries return None; int entries return a status.
        status = session(name, *args)
        if status is not None and int(status) != 0:
            raise RuntimeError(f"QCU {name} returned status {int(status)}")

    def matvec(block):
        source = block.contiguous()
        out = torch.empty_like(source)
        _sync()
        with torch.no_grad():
            for column in range(source.shape[0]):
                _run("applyCloverBistabCgDslashQcu", out[column],
                     source[column], gauge, clover_even, clover_odd,
                     clover_even_inv, clover_odd_inv)
        _sync()
        return out

    def preconditioner(block):
        source = block.contiguous()
        out = torch.empty_like(source)
        _sync()
        with torch.no_grad():
            for column in range(source.shape[0]):
                _run("applyCloverMultigridPreconditionerQcu", out[column],
                     source[column])
        _sync()
        return out

    def reconstruct(full_out, full_rhs, odd_solution):
        _sync()
        with torch.no_grad():
            _run("applyCloverBistabCgReconstructQcu", full_out, full_rhs,
                 odd_solution.contiguous(), gauge, clover_even, clover_odd,
                 clover_even_inv, clover_odd_inv)
        _sync()
        return full_out

    return matvec, preconditioner, reconstruct


def make_gram(comm):
    """Global Gram over rank-local slabs; one MPI Allreduce per call."""
    import torch as _torch

    size = 1 if comm is None else int(comm.Get_size())

    def gram(a_flat, b_flat):
        ar, ai = a_flat.real, a_flat.imag
        br, bi = b_flat.real, b_flat.imag
        real = _torch.matmul(ar, br.transpose(0, 1)) + _torch.matmul(
            ai, bi.transpose(0, 1))
        imag = _torch.matmul(ar, bi.transpose(0, 1)) - _torch.matmul(
            ai, br.transpose(0, 1))
        local = real.cpu().numpy() + 1j * imag.cpu().numpy()
        if size > 1:
            from mpi4py import MPI as _MPI
            return comm.allreduce(local, op=_MPI.SUM)
        return local

    return gram
