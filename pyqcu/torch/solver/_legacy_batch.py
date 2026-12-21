"""Batched Torch Legacy-MG execution over a leading right-hand-side axis.

The Torch backend already exposes batched Wilson/Clover hopping and parity
Schur operators (one Sendrecv per face and one batched contraction per
stencil).  This module adds the matching batched restrict/prolong, coarse
stencil application, batched MR smoothing, and batched outer Krylov recurrences
so ``pyqcu.mrhs`` can solve an entire right-hand-side group in one Torch call
without a per-source Python loop.

All per-RHS reductions go through ``batch_vdot``/``batch_norm2`` (one global
Allreduce regardless of batch size) or the batched elementary kernels.  Each
right-hand side keeps independent recurrence scalars and stopping decisions;
the final reported residual is recomputed with the full operator.

This is a Torch operation-level batch path, not a native CUDA/KUPL fused kernel;
reports distinguish it from the native fused entry points.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pyqcu.cann as _torch
from pyqcu import tools
from pyqcu.torch.tools import (
    batch_norm2, batch_vdot, norm, prolong_batch, restrict_batch, vdot,
)

torch = _torch.torch


def _ones_complex(batch: int, dtype: Any, device: Any) -> Any:
    return torch.ones(int(batch), dtype=dtype, device=device)


def _broadcast(scalar: Any, like: Any) -> Any:
    return scalar.reshape([int(scalar.shape[0])] + [1] * (like.ndim - 1))


def _mask(mask: Any, like: Any) -> Any:
    return mask.reshape([int(mask.shape[0])] + [1] * (like.ndim - 1))


def _finite_complex(value: Any) -> Any:
    return torch.isfinite(value.real) & torch.isfinite(value.imag)


def _norms(value: Any) -> Any:
    return torch.sqrt(torch.clamp(batch_norm2(value), min=0.0))


def _zeros_like(value: Any) -> Any:
    return torch.zeros_like(value)


def _safe_ratio(numer: Any, denom: Any, bad: Any, dtype: Any,
                device: Any) -> Any:
    one = torch.ones_like(denom)
    safe_denom = torch.where(bad, one, denom)
    return torch.where(bad, torch.zeros_like(numer), numer / safe_denom)


def _batched_bicgstab(
        matvec: Callable[[Any], Any], b: Any, tolerance: Any,
        max_iter: int, *, x0: Optional[Any] = None,
) -> Tuple[Any, Any, Any]:
    """Independent per-RHS BiCGStab over a leading batch axis.

    Returns ``(x, iterations, breakdown_count)``.  Columns are locked out as
    soon as their recurrence residual meets the absolute tolerance; the matvec
    callable receives only the currently active block.  Breakdown resets the
    affected recurrence state to the current residual and continues, matching
    the single-source solver's restart behavior.
    """
    batch = int(b.shape[0])
    device = b.device
    dtype = b.dtype
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    breakdowns = torch.zeros(batch, dtype=torch.int64, device=device)
    x_full = (x0.clone() if x0 is not None else torch.zeros_like(b))
    if batch == 0 or max_iter <= 0:
        return x_full, iterations, breakdowns
    r = b - matvec(x_full)
    r_norm = _norms(r)
    active0 = r_norm > tolerance
    if not bool(active0.any().item()):
        return x_full, iterations, breakdowns
    index = torch.arange(batch, device=device)[active0]
    b_act = b[active0]
    tol_act = tolerance[active0]
    x = x_full[active0]
    r = r[active0]
    r_tilde = r.clone()
    p = torch.zeros_like(r)
    v = torch.zeros_like(r)
    s = torch.zeros_like(r)
    t = torch.zeros_like(r)
    a = int(index.numel())
    one = _ones_complex(a, dtype, device)
    rho_prev = one
    alpha = one
    omega = one
    floor = 1e-20
    for _ in range(int(max_iter)):
        if int(index.numel()) == 0:
            break
        a = int(index.numel())
        rho = batch_vdot(r_tilde, r)
        bad = (~_finite_complex(rho) | (rho.abs() <= floor) |
               (rho_prev.abs() <= 1e-30) | (omega.abs() <= 1e-30))
        beta = _safe_ratio(rho * alpha, rho_prev * omega, bad, dtype, device)
        bad = bad | (~_finite_complex(beta))
        skip = bad.clone()
        skip_m = _mask(skip, r)
        p = torch.where(skip_m, torch.zeros_like(p),
                        r + _broadcast(beta, r) * (p - _broadcast(omega, r) * v))
        v = matvec(p)
        rtv = batch_vdot(r_tilde, v)
        bad_rtv = (~_finite_complex(rtv) | (rtv.abs() <= floor))
        skip = skip | bad_rtv
        skip_m = _mask(skip, r)
        alpha_new = _safe_ratio(rho, rtv, skip, dtype, device)
        s_new = r - _broadcast(alpha_new, r) * v
        s = torch.where(skip_m, torch.zeros_like(s), s_new)
        t = matvec(s)
        tts = batch_vdot(t, t)
        ts = batch_vdot(t, s)
        bad_omega = (~_finite_complex(tts) | ~_finite_complex(ts) |
                     (tts.abs() <= floor))
        skip = skip | bad_omega
        skip_m = _mask(skip, r)
        omega_new = _safe_ratio(ts, tts, skip, dtype, device)
        r_old = r
        x = x + _broadcast(alpha_new, x) * p + _broadcast(omega_new, x) * s
        r = torch.where(skip_m, r_old,
                        s - _broadcast(omega_new, r) * t)
        # Reset columns whose recurrence broke down to the single-source
        # restart state (shadow residual = current residual, directions zero,
        # scalars one), leaving their residual/solution unchanged.
        r_tilde = torch.where(skip_m, r, r_tilde)
        p = torch.where(skip_m, torch.zeros_like(p), p)
        v = torch.where(skip_m, torch.zeros_like(v), v)
        s = torch.where(skip_m, torch.zeros_like(s), s)
        t = torch.where(skip_m, torch.zeros_like(t), t)
        rho_prev = torch.where(skip, one, rho)
        alpha = torch.where(skip, one, alpha_new)
        omega = torch.where(skip, one, omega_new)
        iterations[index] += 1
        breakdowns[index] += skip.to(torch.int64)
        r_norm = _norms(r)
        done = r_norm <= tol_act
        if bool(done.any().item()):
            done_idx = index[done]
            x_full[done_idx] = x[done]
            keep = ~done
            if not bool(keep.any().item()):
                index = index[:0]
                break
            index = index[keep]
            b_act = b_act[keep]
            tol_act = tol_act[keep]
            x = x[keep]
            r = r[keep]
            r_tilde = r_tilde[keep]
            p = p[keep]
            v = v[keep]
            s = s[keep]
            t = t[keep]
            rho_prev = rho_prev[keep]
            alpha = alpha[keep]
            omega = omega[keep]
            one = _ones_complex(int(index.numel()), dtype, device)
    if int(index.numel()) > 0:
        x_full[index] = x
    return x_full, iterations, breakdowns


def _batched_mr_steps(
        matvec: Callable[[Any], Any], rhs: Any, start: Any,
        steps: int) -> Any:
    """Batched minimal-residual smoothing matching the single-source path."""
    x = start
    if int(steps) <= 0:
        return x
    residual = rhs - matvec(x)
    for _ in range(int(steps)):
        image = matvec(residual)
        denominator = batch_vdot(image, image).real
        numerator = batch_vdot(image, residual)
        bad = (~torch.isfinite(denominator) |
               (denominator.abs() <= 1e-30) |
               ~_finite_complex(numerator))
        alpha = _safe_ratio(numerator, denominator.to(numerator.dtype),
                            bad, numerator.dtype, numerator.device)
        bad = bad | (~_finite_complex(alpha))
        alpha = torch.where(bad, torch.zeros_like(alpha), alpha)
        x = x + _broadcast(alpha, x) * residual
        residual = residual - _broadcast(alpha, residual) * image
    return x


class _BatchContext:
    def __init__(self, mg: Any, b_origin_flat: Any,
                 b_e: Optional[Any], b_o: Optional[Any]) -> None:
        self.mg = mg
        self.b_origin_flat = b_origin_flat
        self.b_e = b_e
        self.b_o = b_o
        self.op0 = mg.op_list[0]
        if mg.support_parity:
            self.matvec0 = self.op0.matvec_parity_batch
        else:
            self.matvec0 = self.op0.matvec_batch
        self.level_matvecs: Dict[int, Callable[[Any], Any]] = {
            0: self.matvec0}
        self.corrections_total = 0

    def matvec_level(self, level: int) -> Callable[[Any], Any]:
        cached = self.level_matvecs.get(level)
        if cached is not None:
            return cached
        op = self.mg.op_list[level]
        method = getattr(op, "matvec_batch", None)
        if method is None:
            raise RuntimeError(
                f"Torch LegacyMG level {level} operator has no matvec_batch")
        self.level_matvecs[level] = method
        return method


def _split_parity_batch(flat: Any) -> Tuple[Any, Any]:
    eo = tools.oooxyzt2poooxyzt(input_array=flat)
    return eo[0], eo[1]


def _merge_parity_batch(x_e: Any, x_o: Any) -> Any:
    merged = tools.poooxyzt2oooxyzt(
        input_array=torch.stack([x_e, x_o], dim=0))
    return merged


def _full_apply_batch(ctx: _BatchContext, x_flat: Any,
                      x_e: Optional[Any] = None,
                      x_o: Optional[Any] = None) -> Any:
    mg = ctx.mg
    if mg.support_parity:
        if x_e is None or x_o is None:
            x_e, x_o = _split_parity_batch(x_flat)
        op = ctx.op0
        y_e = op.matvec_ee_batch(x_e) + op.matvec_eo_batch(x_o)
        y_o = op.matvec_oe_batch(x_e) + op.matvec_oo_batch(x_o)
        return _merge_parity_batch(y_e, y_o)
    return ctx.op0.matvec_batch(x_flat)


def _full_relative_residual_batch(ctx: _BatchContext, x_rhs: Any,
                                  rhs_parity: Optional[Tuple[Any, Any]] = None
                                  ) -> Tuple[Any, Any]:
    """Recompute per-RHS full-operator relative residuals.

    ``x_rhs`` is either the full flattened field ``[B, 12, X, Y, Z, T]`` or
    the compact odd block ``[B, 12, X, Y, Z, T/2]`` in parity mode (in which
    case the even block is reconstructed through ``give_x_e_batch``).
    Returns ``(relative, absolute)`` float64 tensors of length B.
    """
    mg = ctx.mg
    if mg.support_parity:
        b_e = ctx.b_e if rhs_parity is None else rhs_parity[0]
        b_o = ctx.b_o if rhs_parity is None else rhs_parity[1]
        x_o = x_rhs
        x_e = ctx.op0.give_x_e_batch(b_e=b_e, x_o=x_o)
        y_e = ctx.op0.matvec_ee_batch(x_e) + ctx.op0.matvec_eo_batch(x_o)
        y_o = ctx.op0.matvec_oe_batch(x_e) + ctx.op0.matvec_oo_batch(x_o)
        res2 = batch_norm2(b_e - y_e) + batch_norm2(b_o - y_o)
        b2 = batch_norm2(b_e) + batch_norm2(b_o)
    else:
        x_full = x_rhs
        r = ctx.b_origin_flat - ctx.op0.matvec_batch(x_full)
        res2 = batch_norm2(r)
        b2 = batch_norm2(ctx.b_origin_flat)
    absolute = torch.sqrt(torch.clamp(res2, min=0.0))
    denominator = torch.sqrt(torch.clamp(b2, min=0.0))
    relative = torch.where(
        denominator > 0.0, absolute / torch.clamp(denominator, min=1e-300),
        torch.where(absolute == 0.0, torch.zeros_like(absolute),
                    torch.full_like(absolute, float("inf"))))
    return relative, absolute


def _coarse_correct_batch(
        ctx: _BatchContext, level: int, b: Any, current_x: Any,
        current_r: Any) -> Tuple[Any, Any, Any, int]:
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    pre_norm = _norms(current_r)
    ctx.corrections_total += 1
    restricted = restrict_batch(
        local_ortho_null_vecs=mg.lonv_list[level],
        fine_vec=current_r)
    restricted = restricted.to(
        dtype=mg.dtype_list[level + 1], device=mg.device_list[level + 1])
    coarse_error, _stats = _cycle_batch(ctx, level + 1, restricted, None)
    coarse_error = coarse_error.to(
        dtype=mg.dtype_list[level], device=mg.device_list[level])
    fine_error = prolong_batch(
        local_ortho_null_vecs=mg.lonv_list[level],
        coarse_vec=coarse_error)
    candidate_x = current_x + fine_error
    updated_r = b - matvec(candidate_x)
    post_norm = _norms(updated_r)
    accepted = post_norm < pre_norm
    return candidate_x, updated_r, accepted, int(accepted.sum().item())


def _cycle_batch_fgmres(ctx: _BatchContext, level: int, b: Any,
                        max_iter: int,
                        x0: Optional[Any]) -> Tuple[Any, Dict[str, Any]]:
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    b_norm = _norms(b)
    target = mg.tol * torch.clamp(b_norm, min=1e-30)
    batch = int(b.shape[0])
    device = b.device
    dtype = b.dtype
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    stop_reasons: List[str] = ["iteration_limit"] * batch
    x_full = (x0.clone() if x0 is not None else torch.zeros_like(b))
    r = b - matvec(x_full)
    r_norm = _norms(r)
    active = r_norm > target
    if not bool(active.any().item()):
        for i in range(batch):
            stop_reasons[i] = ("zero_residual" if float(b_norm[i]) == 0.0
                               else "initial_residual")
        return x_full, {"iterations": iterations, "vcycles": torch.zeros_like(iterations),
                        "stop_reasons": stop_reasons, "statistics": {}}
    if mg.num_level <= 1:
        def precond_identity(value: Any) -> Any:
            return value
        precond = precond_identity
    else:
        def precond(value: Any) -> Any:
            return _vcycle_preconditioner_batch(ctx, 0, value)
        precond = precond

    restart = 10
    while int(active.sum().item()) > 0:
        index = torch.arange(batch, device=device)[active]
        a = int(index.numel())
        b_act = b[index]
        tol_act = target[index]
        x = x_full[index]
        # Individual RHS that already used their iteration budget stop.
        budget = int(max_iter) - iterations[index]
        if not bool((budget > 0).any().item()):
            break
        max_budget = int(budget.max().item())
        n_inner = min(restart, max_budget)
        r_act = b_act - matvec(x)
        beta = _norms(r_act)
        zero_beta = beta <= 0.0
        safe_beta = torch.where(zero_beta, torch.ones_like(beta), beta)
        V: List[Any] = [torch.zeros_like(r_act)
                        for _ in range(n_inner + 1)]
        Z: List[Any] = [torch.zeros_like(r_act) for _ in range(n_inner)]
        V[0] = r_act / _broadcast(safe_beta.to(dtype), r_act)
        cdtype = dtype
        H = torch.zeros((a, n_inner + 1, n_inner), dtype=cdtype,
                        device=device)
        g = torch.zeros((a, n_inner + 1), dtype=cdtype, device=device)
        cs = torch.zeros((a, n_inner), dtype=cdtype, device=device)
        sn = torch.zeros((a, n_inner), dtype=cdtype, device=device)
        g[:, 0] = beta.to(cdtype)
        max_inner = 0
        for j in range(n_inner):
            z_j = precond(V[j])
            Z[j] = z_j
            w = matvec(z_j)
            for i in range(j + 1):
                h_ij = batch_vdot(V[i], w)
                H[:, i, j] = h_ij
                w = w - _broadcast(h_ij, w) * V[i]
            h_next = torch.sqrt(torch.clamp(batch_norm2(w), min=0.0))
            H[:, j + 1, j] = h_next.to(cdtype)
            safe_next = torch.where(h_next > 0.0,
                                    h_next, torch.ones_like(h_next))
            V[j + 1] = torch.where(
                _mask(h_next > 0.0, w),
                w / _broadcast(safe_next.to(dtype), w),
                torch.zeros_like(w))
            for i in range(j):
                temp = (cs[:, i].conj() * H[:, i, j] +
                        sn[:, i].conj() * H[:, i + 1, j])
                H[:, i + 1, j] = (-sn[:, i] * H[:, i, j] +
                                  cs[:, i] * H[:, i + 1, j])
                H[:, i, j] = temp
            a_diag = H[:, j, j]
            b_diag = H[:, j + 1, j]
            den = torch.sqrt(torch.clamp(
                a_diag.abs() ** 2 + b_diag.abs() ** 2, min=0.0))
            safe_den = torch.where(den > 0.0, den, torch.ones_like(den))
            sn_j = torch.where(den > 0.0, b_diag / safe_den,
                               torch.zeros_like(b_diag))
            cs_j = torch.where(den > 0.0, a_diag / safe_den,
                               torch.ones_like(a_diag))
            H[:, j, j] = (cs_j.conj() * a_diag + sn_j.conj() * b_diag)
            H[:, j + 1, j] = 0.0
            g_old = g[:, j]
            g[:, j + 1] = -sn_j * g_old
            g[:, j] = cs_j.conj() * g_old
            cs[:, j] = cs_j
            sn[:, j] = sn_j
            max_inner = j + 1
            est = g[:, j + 1].abs()
            if bool((est <= tol_act).all().item()):
                break
        if max_inner == 0:
            max_inner = n_inner
        eta = torch.zeros((a, max_inner), dtype=cdtype, device=device)
        for i in range(max_inner - 1, -1, -1):
            rhs_i = g[:, i].clone()
            for jj in range(i + 1, max_inner):
                rhs_i = rhs_i - H[:, i, jj] * eta[:, jj]
            diag = H[:, i, i]
            safe_diag = torch.where(diag.abs() > 0.0, diag,
                                    torch.ones_like(diag))
            eta[:, i] = torch.where(diag.abs() > 0.0, rhs_i / safe_diag,
                                    torch.zeros_like(rhs_i))
        dx = torch.zeros_like(x)
        for j in range(max_inner):
            dx = dx + _broadcast(eta[:, j], dx) * Z[j]
        x = x + dx
        x_full[index] = x
        iterations[index] += max_inner
        r_act = b_act - matvec(x)
        r_norm_act = _norms(r_act)
        done = r_norm_act <= tol_act
        # Stop columns that exhausted the iteration budget.
        budget_left = iterations[index] < int(max_iter)
        still = ~done & budget_left
        done_idx = index[done]
        for idx_value in done_idx.tolist():
            stop_reasons[int(idx_value)] = "native_tolerance"
        active[index[done]] = False
        active[index[~still & ~done]] = False
        for idx_value in index[~still & ~done].tolist():
            stop_reasons[int(idx_value)] = "iteration_limit"

    # Recompute the full residual through the original (possibly parity)
    # operator.  FGMRES's recurrence residual is not trusted as a convergence
    # gate by ``pyqcu.mrhs``; the returned relative residual is independent.
    return x_full, {
        "iterations": iterations,
        "vcycles": torch.zeros_like(iterations),
        "stop_reasons": stop_reasons,
        "statistics": {},
    }


def _vcycle_preconditioner_batch(ctx: _BatchContext, level: int,
                                 residual: Any) -> Any:
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    x = torch.zeros_like(residual)
    x = _batched_mr_steps(matvec, residual, x, mg.mu_pre)
    if mg.mu_pre:
        residual_for_coarse = residual - matvec(x)
    else:
        residual_for_coarse = residual
    restricted = restrict_batch(
        local_ortho_null_vecs=mg.lonv_list[level],
        fine_vec=residual_for_coarse)
    restricted = restricted.to(
        dtype=mg.dtype_list[level + 1], device=mg.device_list[level + 1])
    coarse_error, _ = _cycle_batch(ctx, level + 1, restricted, None)
    coarse_error = coarse_error.to(
        dtype=mg.dtype_list[level], device=mg.device_list[level])
    x = x + prolong_batch(
        local_ortho_null_vecs=mg.lonv_list[level],
        coarse_vec=coarse_error)
    x = _batched_mr_steps(matvec, residual, x, mg.mu_post)
    return x


def _cycle_batch_bicgstab(ctx: _BatchContext, level: int, b: Any,
                          tol_vec: Any, max_iter: int,
                          x0: Optional[Any]) -> Tuple[Any, Dict[str, Any]]:
    mg = ctx.mg
    matvec = ctx.matvec_level(level)
    corrections_enabled = (level < mg.num_level - 1 and
                           mg.num_restart > 0 and level == 0)
    x = (x0.clone() if x0 is not None else torch.zeros_like(b))
    batch = int(b.shape[0])
    device = b.device
    dtype = b.dtype
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    vcycles = torch.zeros(batch, dtype=torch.int64, device=device)
    stop_reasons = ["iteration_limit"] * batch
    breakdowns = torch.zeros(batch, dtype=torch.int64, device=device)
    r = b - matvec(x)
    r_norm = _norms(r)
    active = r_norm > tol_vec
    if not bool(active.any().item()):
        for i in range(batch):
            stop_reasons[i] = "initial_residual"
        return x, {
            "iterations": iterations, "vcycles": vcycles,
            "stop_reasons": stop_reasons, "breakdown_restarts": breakdowns,
        }
    if level > 0 and bool((r_norm < 1e-4).all().item()):
        for i in range(batch):
            stop_reasons[i] = "initial_residual"
        return x, {
            "iterations": iterations, "vcycles": vcycles,
            "stop_reasons": stop_reasons, "breakdown_restarts": breakdowns,
        }
    one = _ones_complex(batch, dtype, device)
    r_tilde = r.clone()
    p = torch.zeros_like(r)
    v = torch.zeros_like(r)
    s = torch.zeros_like(r)
    t = torch.zeros_like(r)
    rho_prev = one.clone()
    alpha = one.clone()
    omega = one.clone()
    since_correction = torch.zeros(batch, dtype=torch.int64, device=device)
    corr_enabled_col = torch.ones(batch, dtype=torch.bool, device=device)
    calibration_done = not (level == 0 and mg.adaptive_correction)
    floor = 1e-20
    for it in range(int(max_iter)):
        if not bool(active.any().item()):
            break
        active_m = _mask(active, r)
        rho = batch_vdot(r_tilde, r)
        bad = (~_finite_complex(rho) | (rho.abs() <= floor) |
               (rho_prev.abs() <= 1e-30) | (omega.abs() <= 1e-30))
        beta = _safe_ratio(rho * alpha, rho_prev * omega, bad, dtype, device)
        bad = bad | (~_finite_complex(beta))
        skip = (~active) | bad
        skip_m = _mask(skip, r)
        p_candidate = (r + _broadcast(beta, r) *
                       (p - _broadcast(omega, r) * v))
        p = torch.where(skip_m, torch.zeros_like(p), p_candidate)
        v = matvec(p)
        rtv = batch_vdot(r_tilde, v)
        bad_rtv = (~_finite_complex(rtv) | (rtv.abs() <= floor))
        skip = skip | bad_rtv
        skip_m = _mask(skip, r)
        alpha_new = _safe_ratio(rho, rtv, skip, dtype, device)
        s_new = r - _broadcast(alpha_new, r) * v
        s = torch.where(skip_m, torch.zeros_like(s), s_new)
        t = matvec(s)
        tts = batch_vdot(t, t)
        ts = batch_vdot(t, s)
        bad_omega = (~_finite_complex(tts) | ~_finite_complex(ts) |
                     (tts.abs() <= floor))
        skip = skip | bad_omega
        skip_m = _mask(skip, r)
        omega_new = _safe_ratio(ts, tts, skip, dtype, device)
        r_old = r
        x = x + _broadcast(alpha_new, x) * p + _broadcast(omega_new, x) * s
        r = torch.where(skip_m, r_old,
                        s - _broadcast(omega_new, r) * t)
        r_tilde = torch.where(skip_m, r, r_tilde)
        p = torch.where(skip_m, torch.zeros_like(p), p)
        v = torch.where(skip_m, torch.zeros_like(v), v)
        s = torch.where(skip_m, torch.zeros_like(s), s)
        t = torch.where(skip_m, torch.zeros_like(t), t)
        rho_prev = torch.where(skip, one, rho)
        alpha = torch.where(skip, one, alpha_new)
        omega = torch.where(skip, one, omega_new)
        iterations[active] += 1
        breakdowns += (bad & active).to(torch.int64)
        r_norm = _norms(r)
        # Native-style single-rank reliable update every 48 iterations.
        if (level == 0 and (it + 1) % 48 == 0 and
                int(mg.comm.Get_size()) == 1):
            r = b - matvec(x)
            r_tilde = torch.where(active_m, r, r_tilde)
            p = torch.where(active_m, torch.zeros_like(p), p)
            v = torch.where(active_m, torch.zeros_like(v), v)
            s = torch.where(active_m, torch.zeros_like(s), s)
            t = torch.where(active_m, torch.zeros_like(t), t)
            rho_prev = torch.where(active, one, rho_prev)
            alpha = torch.where(active, one, alpha)
            omega = torch.where(active, one, omega)
            since_correction[active] = 0
            r_norm = _norms(r)
        # Convergence check (stride 4 or near threshold, as single-source).
        near = r_norm <= 4.0 * tol_vec
        do_check = bool(near.any().item()) or ((it + 1) % 4 == 0)
        if corrections_enabled and level == 0 and mg.adaptive_correction:
            if (not calibration_done and
                    (it + 1) >= mg.correction_calibration):
                calibration_done = True
        if do_check:
            candidate_done = active & (r_norm <= tol_vec)
            if bool(candidate_done.any().item()):
                if level == 0 and mg.support_parity:
                    rel, _ = _full_relative_residual_batch(ctx, x)
                    gate = candidate_done & (rel <= mg.tol)
                    done_idx = torch.arange(batch, device=device)[gate]
                    for value in done_idx.tolist():
                        stop_reasons[int(value)] = "full_residual"
                    active[done_idx] = False
                else:
                    done_idx = (torch.arange(batch, device=device)
                                [candidate_done])
                    for value in done_idx.tolist():
                        stop_reasons[int(value)] = "native_tolerance"
                    active[done_idx] = False
        # Periodic additive coarse correction (level 0 only).
        if corrections_enabled and level == 0:
            due = (active & corr_enabled_col & calibration_done &
                   (since_correction >= mg.num_restart) &
                   (r_norm > 100.0 * tol_vec))
            if bool(due.any().item()):
                idx = torch.arange(batch, device=device)[due]
                b_sub = b[idx]
                x_sub = x[idx]
                r_sub = r[idx]
                cand_x, cand_r, accepted, _ = _coarse_correct_batch(
                    ctx, level, b_sub, x_sub, r_sub)
                accepted_idx = idx[accepted]
                rejected_idx = idx[~accepted]
                if int(accepted_idx.numel()) > 0:
                    x[accepted_idx] = cand_x[accepted]
                    r[accepted_idx] = cand_r[accepted]
                    r_tilde[accepted_idx] = r[accepted_idx]
                    p[accepted_idx] = 0
                    v[accepted_idx] = 0
                    s[accepted_idx] = 0
                    t[accepted_idx] = 0
                    rho_prev[accepted_idx] = one[accepted_idx]
                    alpha[accepted_idx] = one[accepted_idx]
                    omega[accepted_idx] = one[accepted_idx]
                    vcycles[accepted_idx] += 1
                if int(rejected_idx.numel()) > 0:
                    corr_enabled_col[rejected_idx] = False
                    vcycles[rejected_idx] += 1
                since_correction[idx] = 0
                r_norm[idx] = _norms(r[idx])
                active_m = _mask(active, r)
        since_correction[active] += 1
    remaining = active & (iterations >= int(max_iter))
    for value in torch.arange(batch, device=device)[remaining].tolist():
        stop_reasons[int(value)] = "iteration_limit"
    return x, {
        "iterations": iterations,
        "vcycles": vcycles,
        "stop_reasons": stop_reasons,
        "breakdown_restarts": breakdowns,
    }


def _cycle_batch(ctx: _BatchContext, level: int, b: Any,
                 x0: Optional[Any]) -> Tuple[Any, Dict[str, Any]]:
    mg = ctx.mg
    if level == 0 and mg.outer_solver == "fgmres":
        return _cycle_batch_fgmres(ctx, 0, b, mg.max_iter, x0)
    if level == 0 and mg.outer_solver == "ca-gcr":
        raise NotImplementedError(
            "Torch batched LegacyMG does not implement outer='ca-gcr'; "
            "fall back to per-source solves for this outer")
    if level == 0:
        b_norm = _norms(b)
        tol_vec = mg.tol * torch.clamp(b_norm, min=1e-30)
        max_iter = int(mg.max_iter)
    else:
        b_norm = _norms(b)
        tol_vec = mg.coarse_tol * torch.clamp(b_norm, min=1e-30)
        max_iter = int(mg.coarse_max_iter)
    return _cycle_batch_bicgstab(ctx, level, b, tol_vec, max_iter, x0)


def solve_batch_tensors(mg: Any, b_batch: Any,
                        x0_batch: Optional[Any] = None
                        ) -> Tuple[Any, Dict[str, Any]]:
    """Solve a batch ``[B, 4, 3, X, Y, Z, T]`` through a LegacyMG hierarchy."""
    if b_batch.ndim != 7 or tuple(int(v) for v in b_batch.shape[1:3]) != (4, 3):
        raise ValueError(
            "Torch LegacyMG solve_batch expects [B,4,3,X,Y,Z,T], got "
            f"{tuple(b_batch.shape)}")
    batch = int(b_batch.shape[0])
    lat = tuple(int(v) for v in b_batch.shape[3:])
    if lat != tuple(int(v) for v in mg.lat_size):
        raise ValueError(
            f"batched source lattice {lat} != hierarchy lattice {mg.lat_size}")
    b_flat = b_batch.reshape(batch, 12, *lat)
    x0_flat = (x0_batch.reshape(batch, 12, *lat)
               if x0_batch is not None else None)
    if mg.support_parity:
        b_e, b_o = _split_parity_batch(b_flat)
        b_rhs = mg.op_list[0].give_b_parity_batch(b_e=b_e, b_o=b_o)
        ctx = _BatchContext(mg, b_flat, b_e, b_o)
        x0_rhs = None
        if x0_flat is not None:
            _, x0_o = _split_parity_batch(x0_flat)
            x0_rhs = x0_o
    else:
        b_rhs = b_flat
        ctx = _BatchContext(mg, b_flat, None, None)
        x0_rhs = x0_flat
    x_rhs, stats = _cycle_batch(ctx, 0, b_rhs, x0_rhs)
    if mg.support_parity:
        x_e = mg.op_list[0].give_x_e_batch(b_e=b_e, x_o=x_rhs)
        x_flat = _merge_parity_batch(x_e, x_rhs)
    else:
        x_flat = x_rhs
    x_batch = x_flat.reshape(batch, 4, 3, *lat)
    rel, absolute = _full_relative_residual_batch(
        ctx, x_rhs, (b_e, b_o) if mg.support_parity else None)
    stats = dict(stats)
    stats["relative_residuals"] = [float(v) for v in rel.tolist()]
    stats["absolute_residuals"] = [float(v) for v in absolute.tolist()]
    stats["iterations_list"] = [int(v) for v in
                                stats["iterations"].tolist()]
    stats["vcycles_list"] = [int(v) for v in
                             stats.get("vcycles", torch.zeros_like(
                                 stats["iterations"])).tolist()]
    stats["stop_reasons_list"] = list(stats.get(
        "stop_reasons", ["iteration_limit"] * batch))
    return x_batch, stats


def solve_batch_sources(mg: Any, sources: Sequence[Any],
                        outputs: Sequence[Any], *, source_indices: Sequence[int],
                        batch_index: int, tolerance: float) -> List[Dict[str, Any]]:
    """``pyqcu.mrhs`` adapter entry for batched Torch Legacy-MG."""
    from time import perf_counter
    count = len(sources)
    if len(outputs) != count or len(source_indices) != count:
        raise RuntimeError("solve_batch input/output/index length mismatch")
    if count == 0:
        return []
    b_batch = torch.stack(
        [source.reshape([4, 3, *mg.lat_size]) for source in sources], dim=0)
    started = perf_counter()
    x_batch, stats = solve_batch_tensors(mg, b_batch)
    elapsed = perf_counter() - started
    per_source = elapsed / float(count)
    rel_values = stats["relative_residuals"]
    iterations = stats["iterations_list"]
    vcycles = stats["vcycles_list"]
    stop_reasons = stats["stop_reasons_list"]
    rows: List[Dict[str, Any]] = []
    for offset in range(count):
        output = outputs[offset]
        expected = tuple(int(v) for v in output.shape)
        if expected != tuple(int(v) for v in sources[offset].shape):
            raise RuntimeError("solve_batch output shape mismatch")
        output.copy_(x_batch[offset].reshape(expected))
        relative = float(rel_values[offset])
        row: Dict[str, Any] = {
            "source_index": int(source_indices[offset]),
            "batch_index": int(batch_index),
            "seconds": float(per_source),
            "batch_seconds": float(elapsed),
            "iterations": int(iterations[offset]),
            "vcycles": int(vcycles[offset]),
            "relative_residual": relative,
            "full_relative_residual": relative,
            "independent_relative_residual": relative,
            "native_full_relative_residual": None,
            "native_relative_residual": None,
            "residual_source": "torch_batched_full_operator_residual",
            "preconditioner_gate_events": 0,
            "stop_reason": str(stop_reasons[offset]),
            "native_residual": None,
            "converged": bool(relative <= float(tolerance)),
            "fused_multi_rhs_kernel": True,
            "native_multi_rhs_kernel": False,
            "batch_kernel_granularity": "batched_torch_operator_krylov",
            "fused_rhs_width": int(count),
            "fused_rhs_total": int(count),
            "fused_multi_rhs_scope": (
                "torch_batched_operator_matvec_parity_batch_krylov_"
                "vector_ops;restrict_prolong_batched;mpi_halo_single_"
                "sendrecv_per_face"),
            "native_group_solver": "torch_LegacyMultigrid_batched",
        }
        rows.append(row)
    mg._cycle_stats = dict(stats)
    mg.convergence_history = []
    mg.last_solve_report = {
        "backend": "torch",
        "variant": "legacy_batched",
        "outer_solver": ("FGMRES(10)" if mg.outer_solver == "fgmres"
                         else "BiCGStab"),
        "iterations": max(iterations) if iterations else 0,
        "relative_residual": max(rel_values) if rel_values else 0.0,
        "fused_multi_rhs_kernel": True,
        "native_multi_rhs_kernel": False,
        "batch_kernel_granularity": "batched_torch_operator_krylov",
        "fused_multi_rhs_scope": (
            "torch_batched_operator_matvec_parity_batch_krylov_"
            "vector_ops;restrict_prolong_batched;mpi_halo_single_"
            "sendrecv_per_face"),
        "source_reports": rows,
    }
    return rows


__all__ = ["solve_batch_tensors", "solve_batch_sources"]
