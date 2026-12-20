"""True mixed-precision multigrid preconditioner for the Torch backend.

The production recipe on CUDA/DCU is a QUDA-style composition: a **double
(complex128) outer Krylov** whose preconditioner is a **single (complex64)
V-cycle** (pre-smoothing, restriction, coarse solve, prolongation,
post-smoothing).  The two-stage helper in ``_two_stage.py`` is a *solver-level*
approximation of that idea (two complete solves), not a single solve with a
mixed-precision preconditioner.  This module implements the real
single-solve composition for the Torch hierarchy.

Usage::

    mg64 = LegacyMultigrid(dtype_list=[torch.complex64] * 2, ...,
                           support_parity=False)
    mg64.init()
    vcycle = MixedPrecisionVCycle(mg64, nu_pre=2, nu_post=2,
                                  coarse_iters=8)
    x = fgmres(b128, op128.matvec, tol=1e-6, restart=10,
               precond=vcycle.apply, if_rtol=True)

Why the smoothing lives here and not in ``LegacyMultigrid``:

``LegacyMultigrid._vcycle_preconditioner`` performs *only*
restrict -> coarse solve -> prolong.  It has no pre/post smoothing, and its
coarse solve is the full adaptive Legacy cycle (a Krylov solve with its own
tolerance), which is too expensive to apply once per outer iteration.  This
module keeps the same hierarchy objects (``op_list``, ``lonv_list``) but runs
a fixed-cost V-cycle suitable for use as a flexible preconditioner.

Constraints (measured, not assumptions):

* ``support_parity=True`` combined with ``levels >= 2`` is broken in the
  Torch hierarchy (the Schur residual has half the full-field size and
  ``tools.restrict`` raises a shape error).  Build the hierarchy with
  ``support_parity=False``.
* The coarse operator is not guaranteed positive definite, so smoothing uses
  minimal-residual (MR) steps and the coarse solve uses BiCGStab rather than
  CG.
"""
# BACKEND-DIVERGENCE (mixed MG hierarchy, 2026-12-18):
# This module's `MixedPrecisionVCycle`/`LegacyCyclePreconditioner` are Torch-side
# standalone tools for "c128 outer FGMRES + c64 fixed/adaptive cycle
# preconditioner", not the same workflow as native mixed Legacy-MG:
#   * CUDA: `applyCloverMultigridQcu` with `PYQCU_MG_COARSE_C64=1` (c64 coarse
#     levels) + `PYQCU_MG_FINE64=1` (c64 fine mirror); outer layer is native
#     FGMRES(10) + MR pre/post V-cycle (mg_best default c128 configuration);
#     c64/c128 tensor switches happen inside the C++ solver.
#   * KUPL: c128 fine level + separate c64 `LatticeSet<float>` coarse levels
#     (slots 48/49/50-52, `--mixed-coarse` / `PYQCU_MG_FINE64`), outer FGMRES,
#     registry/slot lookup internally.
#   * Torch (this module): requires `support_parity=False`; `levels>=2` is broken
#     on the parity path (see constraints above); a Legacy V-cycle without
#     pre/post smoothing is unsuitable as a direct preconditioner (see doc), so
#     this module separately implements fixed-cost MR smoothing + coarse
#     BiCGStab and has no native `coarse_c64/fine64` switches.
# Therefore iteration counts, wall time, and setup semantics cannot be inferred
# across the three; when cross-checking against native, fix the final-precision
# operator and independent true residual (docs/mixed_precision.md §2).
# Distinguish: single-solve true mixed Clover BiCGStab is in
# `_mixed_bistabcg.py`; two-stage is in `_two_stage.py`; both are different
# algorithms from MG mixed hierarchies (I31 correction).
from __future__ import annotations

from typing import Any, Optional

import pyqcu.cann as _torch
from pyqcu.torch import tools

__all__ = ["LegacyCyclePreconditioner", "MixedPrecisionVCycle"]


def _vdot(left: Any, right: Any) -> Any:
    """Hermitian inner product ``left^H right`` over all elements."""

    return _torch.vdot(left.reshape(-1), right.reshape(-1))


def _mr_smooth(operator: Any, x: Any, b: Any, steps: int,
               residual: Optional[Any] = None) -> Any:
    """``steps`` minimal-residual smoothing steps on ``A x = b``.

    MR is used instead of a damped Richardson/Jacobi step because the Wilson-
    Clover operator is indefinite: MR minimises ``||b - A x||`` along each
    search direction and cannot amplify the residual when ``<A r, A r>`` is
    positive (it is a squared norm).

    The residual is updated recursively (``r <- r - alpha A r``) instead of
    recomputing ``b - A x`` every step.  That halves the smoothing matvecs:
    a V-cycle with ``nu_pre=nu_post=2`` costs 2 + 1 + 2 = 5 fine matvecs
    instead of 8 (the initial ``b - A*0`` is free).  ``residual`` may be
    supplied by the caller when it already has ``b - A x``.
    """
    count = max(0, int(steps))
    if count == 0:
        return x
    current = (b if residual is None else residual)
    for _ in range(count):
        image = operator.matvec(current)
        denominator = _vdot(image, image)
        magnitude = float(_torch.abs(denominator))
        if magnitude < 1e-30:
            break
        alpha = _vdot(current, image) / denominator
        x = x + alpha * current
        current = current - alpha * image
    return x


def _coarse_mr_solve(operator: Any, b: Any, steps: int) -> Any:
    """Inline MR solve on the tiny coarse space.

    ``bistabcg`` costs ~26 ms per application on a 384-element coarse field
    (measured: 26.3 ms of a 46.4 ms V-cycle at 4^4x8): its generic bookkeeping
    and per-iteration collectives dominate a space this small.  A fixed MR
    sweep has the same stability (it is not restricted to Hermitian operators)
    at a fraction of the overhead, and it is the preconditioner's inner solve,
    not an accuracy-critical solve.
    """
    x = _torch.zeros_like(b)
    residual = b.clone()
    for _ in range(max(0, int(steps))):
        image = operator.matvec(residual)
        denominator = _vdot(image, image)
        magnitude = float(_torch.abs(denominator))
        if magnitude < 1e-30:
            break
        alpha = _vdot(residual, image) / denominator
        x = x + alpha * residual
        residual = residual - alpha * image
    return x


class MixedPrecisionVCycle:
    """A fixed-cost V-cycle on a (usually complex64) Legacy hierarchy.

    ``apply`` accepts a correction residual in the *outer* precision, casts it
    to the hierarchy precision, runs the V-cycle and returns the correction
    cast back to the outer precision.  The outer operator is never touched, so
    the final residual is always measured in the outer precision by the outer
    Krylov solver.
    """

    def __init__(self, multigrid: Any, *, nu_pre: int = 2, nu_post: int = 2,
                 coarse_iters: int = 8, verbose: bool = False):
        if int(getattr(multigrid, "num_level", 0)) < 2:
            raise ValueError(
                "MixedPrecisionVCycle needs a hierarchy with at least two "
                "levels; build LegacyMultigrid with levels>=2 and call init()")
        if bool(getattr(multigrid, "support_parity", False)):
            raise ValueError(
                "MixedPrecisionVCycle requires support_parity=False: the Torch "
                "parity hierarchy is broken for levels>=2 (Schur residual vs "
                "full-field restrict shape)")
        self.multigrid = multigrid
        self.nu_pre = int(nu_pre)
        self.nu_post = int(nu_post)
        self.coarse_iters = int(coarse_iters)
        self.verbose = bool(verbose)
        self.dtype = multigrid.dtype_list[0]
        self.device = multigrid.device_list[0]
        self.fine_operator = multigrid.op_list[0]
        self.coarse_operator = multigrid.op_list[1]
        self.null_vectors = multigrid.lonv_list[0]
        self.applications = 0
        self.seconds = 0.0

    def apply(self, residual: Any) -> Any:
        import time

        started = time.perf_counter()
        outer_dtype = residual.dtype
        b = residual.to(dtype=self.dtype, device=self.device)
        x = _torch.zeros_like(b)

        # Pre-smoothing starts at x=0, so the residual is b itself: no matvec
        # is wasted on A*0.
        x = _mr_smooth(self.fine_operator, x, b, self.nu_pre, residual=b)
        coarse_rhs = tools.restrict(
            local_ortho_null_vecs=self.null_vectors,
            fine_vec=(b - self.fine_operator.matvec(x)).to(dtype=self.dtype))
        coarse_error = _coarse_mr_solve(
            self.coarse_operator, coarse_rhs, self.coarse_iters)
        correct = tools.prolong(
            local_ortho_null_vecs=self.null_vectors,
            coarse_vec=coarse_error).to(dtype=self.dtype)
        # ``prolong`` returns the flattened ``[e, ...]`` layout; the outer
        # Krylov may carry canonical ``[4, 3, ...]`` fields.  Match the
        # caller's layout before adding (a plain broadcast would instead try
        # to align 4/3 against 12).
        x = x + correct.reshape(x.shape)
        if self.nu_post > 0:
            # ``_mr_smooth`` defaults ``residual`` to ``b`` (valid only at
            # x=0); after the coarse correction the true residual must be
            # computed once and then propagated recursively.
            post_residual = b - self.fine_operator.matvec(x)
            x = _mr_smooth(self.fine_operator, x, b, self.nu_post,
                           residual=post_residual)
        self.applications += 1
        self.seconds += time.perf_counter() - started
        return x.to(dtype=outer_dtype, device=residual.device)


class LegacyCyclePreconditioner:
    """The adaptive Legacy cycle used as a flexible preconditioner.

    The fixed ``MixedPrecisionVCycle`` is the literal V-cycle; on the Torch
    Legacy hierarchy it gives no iteration reduction at 8^3x16.  The adaptive
    cycle (``LegacyMultigrid.cycle``) does: measured 8^3x16 c128, mass 0.05,
    levels=2, min_size=4, ``inner_tol=0.6``, ``inner_iter=4``, three paired
    repeats: cold 84 iterations / 7.88 s vs 26 outer / 6.74 s (**1.17x**).

    The preconditioner mutates the hierarchy's ``b_list``/``_cycle_stats`` and
    is therefore **not reentrant**: one instance per concurrent solve.  It
    resets the adaptive state (``convergence_history``/``convergence_tol``)
    on every application so repeated outer iterations start from the same
    control state.
    """

    def __init__(self, multigrid: Any, *, inner_tol: float = 0.6,
                 inner_iter: int = 4):
        if int(getattr(multigrid, "num_level", 0)) < 2:
            raise ValueError(
                "LegacyCyclePreconditioner needs a hierarchy with at least "
                "two levels; build LegacyMultigrid with levels>=2 and init()")
        if bool(getattr(multigrid, "support_parity", False)):
            raise ValueError(
                "LegacyCyclePreconditioner requires support_parity=False "
                "(the Torch parity hierarchy is broken for levels>=2)")
        self.multigrid = multigrid
        self.inner_tol = float(inner_tol)
        self.inner_iter = int(inner_iter)
        self.dtype = multigrid.dtype_list[0]
        self.device = multigrid.device_list[0]
        self.applications = 0
        self.seconds = 0.0

    def apply(self, residual: Any) -> Any:
        import time

        started = time.perf_counter()
        outer_dtype = residual.dtype
        field = residual.to(dtype=self.dtype, device=self.device)
        # ``cycle`` reads b_list[0]; flatten the canonical [4,3,...] layout
        # the same way LegacyMultigrid.solve does.
        flat = (field.reshape([12] + list(field.shape)[2:])
                if field.ndim == 6 and field.shape[0] == 4
                and field.shape[1] == 3 else field)
        self.multigrid.tol = self.inner_tol
        self.multigrid.max_iter = self.inner_iter
        self.multigrid.b_list[0] = flat.contiguous().clone()
        self.multigrid._warm_x0 = None
        self.multigrid.levels_back()
        self.multigrid.convergence_history.clear()
        self.multigrid.convergence_tol = 0
        correction = self.multigrid.cycle()
        self.applications += 1
        self.seconds += time.perf_counter() - started
        return correction.reshape(residual.shape).to(dtype=outer_dtype)
