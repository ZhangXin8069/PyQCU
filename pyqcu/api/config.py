"""Validated, backend-neutral solver and multigrid configurations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

from .models import ResidualScope, _shape4, _token


class CGOperator(str, Enum):
    """Operator contract explicitly selected for a CG solve."""

    HPD = "hpd"
    NORMAL = "normal"
    SCHUR = "schur"


@dataclass(frozen=True)
class SolverControl:
    """Common convergence and true-residual policy.

    Parameters
    ----------
    rtol, atol:
        Stop when the solver's residual norm is at most
        ``max(rtol * ||b||, atol)``.  At least one must be positive.  This is a
        recurrence norm; the caller must recompute the final-precision true
        residual before publishing a result.
    max_iter, min_iter:
        Hard iteration budget and an optional floor (useful for timing
        comparisons that must not stop early).
    true_residual_every:
        If set, recompute the true residual every N iterations.  This is a
        diagnostic; it does not change the stopping rule.
    require_true_residual:
        If true, a solve that could not produce a true-residual check is
        reported as failed rather than converged.
    residual_scope:
        What the residual measures: ``FULL`` for the full lattice, ``SCHUR``
        for the odd-sector Schur complement, ``NORMAL`` for the normal
        equations, ``MATPC`` for the parity-preconditioned operator.  A
        ``SCHUR`` residual is not a full-lattice residual.

    Example
    -------
    >>> from pyqcu.api import BiCGStabControl
    >>> control = BiCGStabControl(rtol=1e-6, max_iter=2000,
    ...                           require_true_residual=True)
    >>> control.max_iter
    2000
    """

    rtol: float = 1e-8
    atol: float = 0.0
    max_iter: int = 1000
    min_iter: int = 0
    true_residual_every: Optional[int] = None
    require_true_residual: bool = False
    residual_scope: ResidualScope = ResidualScope.FULL

    def __post_init__(self) -> None:
        rtol = float(self.rtol)
        atol = float(self.atol)
        if not math.isfinite(rtol) or rtol < 0:
            raise ValueError("rtol must be finite and non-negative")
        if not math.isfinite(atol) or atol < 0:
            raise ValueError("atol must be finite and non-negative")
        if rtol == 0 and atol == 0:
            raise ValueError("rtol and atol must not both be zero")
        max_iter = int(self.max_iter)
        min_iter = int(self.min_iter)
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if min_iter < 0 or min_iter > max_iter:
            raise ValueError("min_iter must be between 0 and max_iter")
        check_every = self.true_residual_every
        if check_every is not None:
            check_every = int(check_every)
            if check_every <= 0:
                raise ValueError("true_residual_every must be positive or None")
        scope = self.residual_scope
        if not isinstance(scope, ResidualScope):
            scope = ResidualScope(_token(scope, "residual_scope"))
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(self, "max_iter", max_iter)
        object.__setattr__(self, "min_iter", min_iter)
        object.__setattr__(self, "true_residual_every", check_every)
        object.__setattr__(self, "residual_scope", scope)

    def convergence_threshold(self, rhs_norm: float) -> float:
        norm = float(rhs_norm)
        if not math.isfinite(norm) or norm < 0:
            raise ValueError("rhs_norm must be finite and non-negative")
        return max(self.rtol * norm, self.atol)


@dataclass(frozen=True)
class BiCGStabControl(SolverControl):
    """BiCGStab controls for a general non-Hermitian operator.

    ``breakdown_restarts`` is the number of times a lucky breakdown (a zero
    inner product that is not convergence) may restart the recurrence from the
    current iterate.  The default 0 reports the breakdown instead of masking
    it.
    """

    breakdown_restarts: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if int(self.breakdown_restarts) < 0:
            raise ValueError("breakdown_restarts must be non-negative")
        object.__setattr__(
            self, "breakdown_restarts", int(self.breakdown_restarts))


@dataclass(frozen=True)
class FGMRESControl(SolverControl):
    """Right-preconditioned FGMRES controls.

    ``restart`` is the Krylov dimension ``m``: every ``m`` iterations the
    basis is restarted from the current solution.  It must satisfy
    ``1 <= restart <= max_iter``.  The Legacy-MG backend uses ``m=10``.
    """

    restart: int = 20

    def __post_init__(self) -> None:
        super().__post_init__()
        restart = int(self.restart)
        if restart <= 0 or restart > self.max_iter:
            raise ValueError("restart must satisfy 1 <= restart <= max_iter")
        object.__setattr__(self, "restart", restart)


@dataclass(frozen=True)
class CGControl(SolverControl):
    """CG controls with an explicit operator assumption.

    ``operator_kind`` records which operator the caller is solving:
    ``HPD`` (Hermitian positive definite), ``NORMAL`` (``A^H A``), or
    ``SCHUR`` (the odd-sector Schur complement).  CG is only valid for the
    declared kind; a backend should reject a mismatch rather than iterate on
    an indefinite operator.
    """

    operator_kind: CGOperator = CGOperator.HPD

    def __post_init__(self) -> None:
        super().__post_init__()
        kind = self.operator_kind
        if not isinstance(kind, CGOperator):
            kind = CGOperator(_token(kind, "operator_kind"))
        object.__setattr__(self, "operator_kind", kind)


@dataclass(frozen=True)
class MRHSControl(SolverControl):
    """Controls for a multi-right-hand-side (block) solve.

    ``block_size`` is the expected leading batch extent of ``b_batch`` (``B``).
    ``None`` means "take it from the array"; a declared value is validated
    against the actual batch so a silently truncated block cannot be solved as
    if it were complete.

    ``convergence_policy`` selects the stopping rule of the block iteration:

    ``"joint"``
        Every right-hand side iterates until the **last** one meets its own
        ``max(rtol*||b_i||, atol)`` threshold.  Identical to the historical
        ``_bistabcg_batch`` (``pyqcu/torch/tools/_multigrid.py:475``) semantics,
        and the only policy a backend without per-RHS locking can offer.

    ``"per_rhs"``
        Per-RHS locking: a right-hand side whose true residual is within
        tolerance is removed from the active set, its ``x_i`` frozen, and the
        remaining block keeps iterating.  Yields the same solution as ``joint``
        (locking changes only when work stops, not the recurrence), but
        ``sum(iterations_per_rhs)`` is strictly smaller whenever the
        right-hand sides converge at different rates.

    A backend that cannot implement ``per_rhs`` must reject it rather than
    silently run ``joint``.
    """

    block_size: Optional[int] = None
    convergence_policy: str = "joint"
    #: ``True`` solves through the odd-sector Schur complement
    #: ``S_o = D_oo - D_oe D_ee^{-1} D_eo`` on the compact half-lattice field,
    #: then recovers ``x_e = D_ee^{-1}(b_e - D_eo x_o)``.  This is the MATPC
    #: preconditioning the tier-0 CG/Schur paths already use, extended to a
    #: block of right-hand sides.  ``False`` (the default) solves the full
    #: operator, which is what every existing caller does.
    #:
    #: The two paths solve the same physical system; a backend that cannot do
    #: the Schur path must reject the request (``MRHSNotSupportedError``) rather
    #: than silently solving the full operator, because the caller asked for the
    #: preconditioned formulation on purpose (half the lattice, better
    #: conditioning) and silently changing it redefines the measurement.
    parity_preconditioned: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(
            self, "parity_preconditioned", bool(self.parity_preconditioned))
        block_size = self.block_size
        if block_size is not None:
            block_size = int(block_size)
            if block_size <= 0:
                raise ValueError("block_size must be positive or None")
        policy = _token(self.convergence_policy, "convergence_policy")
        if policy not in ("joint", "per_rhs"):
            raise ValueError(
                "convergence_policy must be 'joint' or 'per_rhs', "
                f"got {self.convergence_policy!r}")
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "convergence_policy", policy)

    @property
    def locks_per_rhs(self) -> bool:
        """True when the policy requires per-right-hand-side locking."""

        return self.convergence_policy == "per_rhs"


@dataclass(frozen=True)
class CoarsenConfig:
    """Shared block-coarsening geometry for Strict-MultiGrid.

    ``nvec`` is the number of null vectors per level, ``block_size`` the
    four-dimensional aggregation block, and ``levels`` the total hierarchy
    depth (at least 2).  The coarse lattice must keep every extent at least 1.
    """

    nvec: int
    block_size: Sequence[int]
    levels: int

    def __post_init__(self) -> None:
        nvec = int(self.nvec)
        block_size = _shape4(self.block_size, "block_size")
        levels = int(self.levels)
        if nvec <= 0:
            raise ValueError("nvec must be positive")
        if levels < 2:
            raise ValueError("levels must be at least 2")
        object.__setattr__(self, "nvec", nvec)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "levels", levels)


@dataclass(frozen=True)
class MRConfig:
    """Fixed-step MR smoother configuration.

    ``steps`` is the number of minimal-residual smoothing applications before
    and after the coarse correction; 0 disables smoothing on that side.
    """

    steps: int = 2

    def __post_init__(self) -> None:
        steps = int(self.steps)
        if steps < 0:
            raise ValueError("steps must be non-negative")
        object.__setattr__(self, "steps", steps)


@dataclass(frozen=True)
class CycleConfig:
    """Recursive cycle shape and smoothing counts.

    ``kind`` is ``V``, ``W``, ``F``, or ``K``.  ``pre`` and ``post`` are the
    smoothing counts before and after the recursive coarse call; both must be
    non-negative.
    """

    kind: str = "V"
    pre: int = 2
    post: int = 2

    def __post_init__(self) -> None:
        kind = str(self.kind).strip().upper()
        if kind not in {"V", "W", "F", "K"}:
            raise ValueError("kind must be one of V, W, F, K")
        pre = int(self.pre)
        post = int(self.post)
        if pre < 0 or post < 0:
            raise ValueError("pre/post smoother counts must be non-negative")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "pre", pre)
        object.__setattr__(self, "post", post)


@dataclass(frozen=True)
class StrictMultigridConfig:
    """Configuration for explicit Strict-MultiGrid reference/fallback use.

    ``coarsen`` defines the block hierarchy, ``smoother`` the MR steps,
    ``cycle`` the cycle shape, and ``outer`` the right-preconditioned FGMRES
    that wraps the cycle.  Strict is opt-in; Legacy is the production default.
    """

    coarsen: CoarsenConfig
    smoother: MRConfig = field(default_factory=MRConfig)
    cycle: CycleConfig = field(default_factory=CycleConfig)
    outer: FGMRESControl = field(default_factory=FGMRESControl)


def _legacy_outer_control() -> FGMRESControl:
    """Default outer solver of the Legacy-MultiGrid: FGMRES(m=10).

    The backend hardcodes ``m = 10`` (``cpp/kupl/qcu/src/
    lattice_clover_multigrid.cpp``, ``fgmres_solve``) and turns the
    preconditioner off after two 6-step windows whose geometric-mean residual
    ratio is at least 0.9.  There is no periodic correction any more: the old
    ``PeriodicCorrectionConfig`` described an in-loop BiCGStab corrector that
    was deleted together with every knob that fed it, so declaring one here
    would advertise a policy no backend reads.
    """
    return FGMRESControl(restart=10)


@dataclass(frozen=True)
class LegacyMultigridConfig:
    """Default QCU configuration for Legacy-MultiGrid development and use.

    ``coarsen`` describes the block hierarchy, ``outer`` the single Krylov
    solver the Legacy-MG now is: right-preconditioned FGMRES(m=10) whose
    ``M^-1`` is one hierarchy application (``nu_pre`` MR smoothing steps, one
    coarse cycle, prolongation with weight 1, no post-smoothing).
    """

    coarsen: CoarsenConfig
    outer: SolverControl = field(default_factory=_legacy_outer_control)
