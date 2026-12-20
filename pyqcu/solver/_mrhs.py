# [PASS-v20261220]
"""Backend-neutral multi-right-hand-side (MRHS) facade: :func:`solve_mrhs`.

Why this module exists
----------------------
The block Krylov implementation already exists in
:mod:`pyqcu.torch.solver._block_krylov` (``block_bicgstab``), but it is a
Torch-internal primitive: it is not exported, takes a raw batch ``matvec``
callable, and has no backend capability gate.  The historical batched solver
``pyqcu/torch/tools/_multigrid.py:417`` ``_bistabcg_batch`` is *not* a block
Krylov method at all (per-RHS scalars, diagonal ``einsum("Bk,Bk->B")`` inner
products) and, more importantly, **uses rank-local scalars under MPI** — its
Gram and residual norms are local sums, so on more than one rank it solves a
different (per-rank) system.  See the "MPI defect" note in
``skills/pyqcu-solver/SKILL.md``.

This module is the single public entry point for "solve N right-hand sides with
one operator".  It does three things and nothing else:

1. Resolve the backend and **fail closed** when the backend has no batch
   kernel.  CUDA and KUPL expose only single-field ABI symbols
   (``applyCloverBistabCgQcu`` etc. take ``_fermion_out``/``_fermion_in``
   pointers, ``num_src`` does not exist anywhere in the ABI header or the
   Python bindings), so a batched solve there cannot be anything but a loop of
   single-source solves.  That loop is *rejected*, never performed silently:
   silently looping would report a "batched" timing that is really N sequential
   solves, and would hide the fact that the requested capability does not
   exist.
2. Map the backend-neutral :class:`pyqcu.api.config.MRHSControl` onto the
   Torch block solver's knobs (``variant``, ``lock``, ``tol``/``atol``/
   ``max_iter``).
3. Produce an independently verified per-RHS result: the true residual
   ``b_i - A x_i`` is recomputed by the facade (one extra batch matvec plus one
   collective) instead of being copied from the solver's own recurrence.  A
   block Krylov recurrence residual drifts; an independent gate is the only
   honest convergence claim.

Two strategies, one module
--------------------------
``solve_mrhs`` (this module's original entry) is the **batched-matvec**
strategy: it requires a backend block kernel and fails closed where none
exists.  ``solve_mrhs_shared`` is the **shared-setup** strategy: it calls a
caller-provided ``setup()`` exactly once, then one ``solve()`` per right-hand
side, and independently recomputes every residual.  It works for every backend
because the native hierarchies expose a build-once/solve-many lifecycle; it is
also the acceleration mechanism that is real on a CPU, where a batched dslash
contraction costs B times the flops (measured 0.122 s vs 0.031 s for B=4 at
8^3x16 c128).  The Torch real-Dirac measurement is 2.04x at 4^4x8, B=4, with
bit-identical shared/independent solutions; KUPL measures 1.60-1.86x at
8^3x16.

Backend capability matrix (see also :func:`mrhs_backend_matrix`)
----------------------------------------------------------------
===========  =================  ===================  ==========================
backend      batch matvec       per-RHS locking      status
===========  =================  ===================  ==========================
``torch``    yes (``[B, ...]``)  yes (active set)     supported
``cuda``     no                 n/a                  fail-closed
``kupl``     no                 n/a                  fail-closed
===========  =================  ===================  ==========================

The C++ single-field solvers are single *fields*, not single lattice sites:
``batch`` inside ``cpp/*/qcu/src/multigrid.cu`` means lattice blocking, not
right-hand-side blocking, and must not be confused with this capability.

Algorithm variants
------------------
``variant="diagonal"`` (conservative, production default)
    Per-RHS coefficients + the block Gram diagonal + optional per-RHS locking.
    The iteration trajectory is **bit-for-bit** the ``B`` independent
    single-source BiCGStab trajectory; the only gains are collectives (``B``
    outer products collapse into one Allreduce per reduction point) and the
    idle work removed by locking.

``variant="block"`` (true block Krylov)
    ``rho``, ``R~^H V``, ``T^H T``, ``T^H S`` are full ``[a, a]`` Gram matrices,
    so the recurrence mixes directions across right-hand sides.  **Known
    limitation, measured, and not a bug**: block BiCGStab has no residual
    minimisation property, and its block ``omega`` step fails on a wide
    spectrum.  On a cond = 1e4 diagonal system it does not converge at all
    (true residual 0.43 after 800 iterations, see V3f in
    ``data/tmp/quda-pyqcu/test_block_krylov.py``).  Use it on well-conditioned
    operators only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple

from pyqcu.api.config import MRHSControl
from pyqcu.api.models import (
    BackendCapabilities,
    ResidualScope,
    SolveResult,
    SolveStatus,
    _token,
)

__all__ = [
    "BatchCallableOperator",
    "MRHSBackendCapabilities",
    "MRHSNotSupportedError",
    "MRHSSolveResult",
    "mrhs_backend_matrix",
    "mrhs_capabilities",
    "solve_mrhs",
    "solve_mrhs_shared",
]

_TAG = "PYQCU::SOLVER::MRHS"

_KNOWN_BACKENDS = ("torch", "cuda", "kupl")

#: ``backend -> (batch_matvec, per_rhs_locking, parity_preconditioned)``.
#: A backend missing from this table is unknown, and an unknown backend is
#: refused rather than guessed.  ``parity_preconditioned`` means the backend can
#: solve through the odd-sector Schur complement (MATPC) for a block of RHS.
#: Only torch implements it today; the native backends reject it explicitly.
_BACKEND_MATRIX: Mapping[str, Tuple[bool, bool, bool]] = MappingProxyType({
    "torch": (True, True, True),
    "cuda": (False, False, False),
    "kupl": (False, False, False),
})

#: Names accepted on an operator object for "apply the operator to a block".
#: The first one wins; ``apply_batch`` is the public name.
_BATCH_METHODS = ("apply_batch", "matvec_batch", "block_apply")


class MRHSNotSupportedError(NotImplementedError, ValueError):
    """Raised when a backend cannot perform a batched (MRHS) solve.

    Subclasses both :class:`NotImplementedError` (the capability is absent, not
    the arguments wrong) and :class:`ValueError` (``BackendCapabilities.require``
    uses ``ValueError`` for capability failures, and callers that already guard
    capability errors with ``except ValueError`` keep working).  It is never a
    silent fallback trigger: catching this and looping single sources is a
    decision the *caller* must make explicitly, and it redefines the request.
    """


@dataclass(frozen=True)
class MRHSBackendCapabilities:
    """Declared MRHS surface of one backend, derived from :data:`_BACKEND_MATRIX`."""

    backend: str
    batch_matvec: bool
    per_rhs_locking: bool
    block_krylov: bool
    parity_preconditioned: bool = False

    def require(self, capability: str) -> "MRHSBackendCapabilities":
        name = _token(capability, "capability")
        if name not in ("batch_matvec", "per_rhs_locking", "block_krylov",
                        "parity_preconditioned"):
            raise ValueError(f"unknown MRHS capability {name!r}")
        if not bool(getattr(self, name)):
            raise MRHSNotSupportedError(self.explain(name))
        return self

    def explain(self, capability: str) -> str:
        """Return the fail-closed message for a missing capability."""

        name = _token(capability, "capability")
        if name not in ("batch_matvec", "per_rhs_locking", "block_krylov",
                        "parity_preconditioned"):
            raise ValueError(f"unknown MRHS capability {name!r}")
        if name == "parity_preconditioned":
            return (
                f"backend={self.backend!r} 没有奇偶（MATPC）批量求解能力："
                f"原生 ABI 只有全场单源入口，没有 clover Schur 补的批量路径；"
                f"当前后端不支持奇偶 MRHS，请用 backend='torch'"
                f"（不会静默回退成全场求解）。")
        if self.batch_matvec:
            return (f"backend={self.backend!r} 不支持 {name}"
                    f"（支持 batch matvec，但不支持该收敛策略）")
        return (
            f"backend={self.backend!r} 没有批量（block/MRHS）能力：C++ ABI 只有"
            f"单场入口，_fermion_out/_fermion_in 单指针、无 num_src，"
            f"multigrid.cu 里的 batch 是格点分块而非右端项批。"
            f"当前后端不支持批量，请用 backend='torch'"
            f"（不会静默回退成 N 次循环单源）。")

    def to_backend_capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend=self.backend,
            block_krylov=bool(self.block_krylov),
            python_krylov=bool(self.batch_matvec),
            native_krylov=not bool(self.batch_matvec),
        )


def mrhs_capabilities(backend: str) -> MRHSBackendCapabilities:
    """Declare what ``backend`` can do for a multi-right-hand-side solve."""

    name = str(backend).strip().lower()
    if name not in _BACKEND_MATRIX:
        raise ValueError(
            f"backend must be one of {', '.join(_KNOWN_BACKENDS)}, got {backend!r}")
    batch_matvec, per_rhs_locking, parity_ok = _BACKEND_MATRIX[name]
    return MRHSBackendCapabilities(
        backend=name,
        batch_matvec=batch_matvec,
        per_rhs_locking=per_rhs_locking,
        block_krylov=batch_matvec,
        parity_preconditioned=parity_ok,
    )


def mrhs_backend_matrix() -> Tuple[Dict[str, Any], ...]:
    """Return the backend capability matrix as plain rows (for docs and tests)."""

    rows = []
    for name in _KNOWN_BACKENDS:
        declared = mrhs_capabilities(name)
        rows.append({
            "backend": name,
            "batch_matvec": declared.batch_matvec,
            "block_krylov": declared.block_krylov,
            "per_rhs_locking": declared.per_rhs_locking,
            "parity_preconditioned": declared.parity_preconditioned,
            "joint_locking": declared.batch_matvec,
        })
    return tuple(rows)


class BatchCallableOperator:
    """A :class:`pyqcu.api.LinearOperator`-shaped object with a block apply.

    ``batch_apply_fn(x)`` maps ``[B, ...]`` to ``[B, ...]``.  The single-field
    ``apply`` is derived from it as ``batch_apply_fn(x[None])[0]`` — the leading
    axis is the batch axis by convention throughout PyQCU (production layout
    ``[B, e, X, Y, Z, T/2]``).

    Splitting the two is deliberate: a per-site ``apply`` says nothing about
    whether an operator can be applied to a stacked block (and vice versa), so
    the block entry point needs its own explicit declaration instead of
    guessing from ``apply``.  ``geometry`` is optional because a block matvec
    callable frequently has no lattice attached; when it is given it is the
    same :class:`pyqcu.api.models.LatticeGeometry` the rest of the API uses.
    """

    def __init__(
            self, *, batch_apply_fn: Any, backend: str = "torch",
            geometry: Any = None, residual_scope: Optional[ResidualScope] = None,
            capabilities: Optional[Mapping[str, Any]] = None):
        if not callable(batch_apply_fn):
            raise TypeError("batch_apply_fn must be callable")
        self.backend = _token(backend, "backend")
        self.geometry = geometry
        self.residual_scope = residual_scope
        declared = dict(capabilities or {})
        declared.setdefault("block_krylov", True)
        self.capabilities = MappingProxyType(declared)
        self.batch_apply_fn = batch_apply_fn

    def apply_batch(self, block: Any) -> Any:
        """Apply the operator to ``[B, ...]`` in one call."""

        return self.batch_apply_fn(block)

    def apply(self, x: Any, *, parity: Optional[int] = None,
              adjoint: bool = False) -> Any:
        """Single-field apply, derived from the block apply (batch axis added)."""

        del parity
        if adjoint:
            raise NotImplementedError("BatchCallableOperator has no adjoint")
        return self.batch_apply_fn(x.unsqueeze(0))[0]

    def apply_adjoint(self, x: Any, *, parity: Optional[int] = None) -> Any:
        del x, parity
        raise NotImplementedError("BatchCallableOperator has no adjoint")

    def diagonal(self, parity: Optional[int] = None) -> Any:
        del parity
        raise NotImplementedError("BatchCallableOperator has no diagonal")

    def apply_normal(self, x: Any, *, parity: Optional[int] = None) -> Any:
        del x, parity
        raise NotImplementedError("BatchCallableOperator has no normal apply")

    def apply_matpc(self, x: Any, *, parity: Optional[int] = None) -> Any:
        del x, parity
        raise NotImplementedError("BatchCallableOperator has no MATPC apply")


@dataclass(frozen=True)
class MRHSSolveResult:
    """Per-right-hand-side result of :func:`solve_mrhs`.

    Field names follow :class:`pyqcu.api.models.SolveResult` (snake_case,
    backend-neutral); the per-RHS vectors are tuples of length ``B`` in the
    order the right-hand sides were given.  ``iterations[i]`` counts only the
    rounds in which right-hand side ``i`` was still in the active set, so
    ``sum(iterations)`` is the total vector-matvec work performed.
    """

    x: Any
    backend: str
    variant: str
    method: str
    status: SolveStatus
    converged: bool
    iterations: Tuple[int, ...]
    true_residual: Tuple[float, ...]
    relative_true_residual: Tuple[float, ...]
    converged_per_rhs: Tuple[bool, ...]
    thresholds: Tuple[float, ...]
    rhs_norm: Tuple[float, ...]
    residual_scope: ResidualScope
    block_size: int
    convergence_policy: str
    solve_seconds: Optional[float] = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        size = int(self.block_size)
        if size < 0:
            raise ValueError("block_size must be non-negative")
        for name in ("iterations", "true_residual", "relative_true_residual",
                     "converged_per_rhs", "thresholds", "rhs_norm"):
            values = tuple(getattr(self, name))
            if len(values) != size:
                raise ValueError(
                    f"{name} must have block_size={size} entries, got {len(values)}")
            object.__setattr__(self, name, values)
        converged = bool(self.converged)
        status = (self.status if isinstance(self.status, SolveStatus)
                  else SolveStatus(_token(self.status, "status")))
        if status is SolveStatus.CONVERGED and not converged:
            raise ValueError("status and converged disagree")
        if converged and status is not SolveStatus.CONVERGED:
            raise ValueError("status and converged disagree")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "converged", converged)
        object.__setattr__(
            self, "backend", _token(self.backend, "backend"))
        object.__setattr__(
            self, "variant", _token(self.variant, "variant"))
        object.__setattr__(self, "method", _token(self.method, "method"))
        object.__setattr__(
            self, "convergence_policy", _token(
                self.convergence_policy, "convergence_policy"))
        scope = self.residual_scope
        if not isinstance(scope, ResidualScope):
            scope = ResidualScope(_token(scope, "residual_scope"))
        object.__setattr__(self, "residual_scope", scope)
        object.__setattr__(
            self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    @property
    def block_iterations(self) -> int:
        """Number of block rounds actually performed (max over active RHS)."""

        return int(self.diagnostics.get("block_iterations", 0) or 0)

    def per_rhs(self, index: int) -> SolveResult:
        """Project one right-hand side onto the common :class:`SolveResult`."""

        position = int(index)
        if position < 0 or position >= self.block_size:
            raise IndexError(
                f"index {index} out of range for block_size={self.block_size}")
        return SolveResult(
            x=self.x[position],
            backend=self.backend,
            variant=self.variant,
            method=self.method,
            status=(SolveStatus.CONVERGED if self.converged_per_rhs[position]
                    else SolveStatus.NOT_CONVERGED),
            converged=bool(self.converged_per_rhs[position]),
            krylov_iterations=int(self.iterations[position]),
            final_residual=float(self.true_residual[position]),
            residual_scope=self.residual_scope,
            relative_true_residual=float(self.relative_true_residual[position]),
            solve_seconds=self.solve_seconds,
            diagnostics={
                "rhs_index": position,
                "block_size": self.block_size,
                "block_iterations": self.block_iterations,
                "rhs_norm": self.rhs_norm[position],
                "threshold": self.thresholds[position],
                "convergence_policy": self.convergence_policy,
                "variant": self.variant,
            },
        )

    def solve_result(self) -> SolveResult:
        """Aggregate view: converged only if **every** right-hand side is."""

        converged = bool(self.converged)
        return SolveResult(
            x=self.x,
            backend=self.backend,
            variant=self.variant,
            method=self.method,
            status=(SolveStatus.CONVERGED if converged
                    else SolveStatus.NOT_CONVERGED),
            converged=converged,
            krylov_iterations=self.block_iterations,
            final_residual=(max(self.true_residual) if self.true_residual
                            else None),
            residual_scope=self.residual_scope,
            relative_true_residual=(max(self.relative_true_residual)
                                    if self.relative_true_residual else None),
            solve_seconds=self.solve_seconds,
            diagnostics={
                "block_iterations": self.block_iterations,
                "converged_per_rhs": self.converged_per_rhs,
                "iterations_per_rhs": self.iterations,
                "convergence_policy": self.convergence_policy,
                "variant": self.variant,
                **dict(self.diagnostics),
            },
        )


def _resolve_batch_matvec(operator: Any, backend: str) -> Any:
    """Find a ``[B, ...] -> [B, ...]`` entry point on ``operator``."""

    for name in _BATCH_METHODS:
        candidate = getattr(operator, name, None)
        if callable(candidate):
            return candidate
    if callable(operator) and not callable(getattr(operator, "apply", None)):
        # Bare batch matvec callable: documented convenience for tests and for
        # callers that do not want to wrap it.
        return operator
    raise TypeError(
        f"operator must provide one of {', '.join(_BATCH_METHODS)} for a batched "
        "solve (LinearOperator.apply() is single-field by contract); "
        "wrap a batch matvec with pyqcu.solver.BatchCallableOperator")


def solve_mrhs(
        *,
        backend: str,
        operator: Any,
        b_batch: Any,
        control: MRHSControl,
        variant: str = "diagonal",
        lock: Optional[bool] = None,
        comm: Any = None,
        verbose: bool = False,
) -> MRHSSolveResult:
    """Solve ``A x_i = b_i`` for every ``i`` in one block Krylov invocation.

    Parameters
    ----------
    backend
        ``"torch"`` / ``"cuda"`` / ``"kupl"``.  Only ``torch`` has a batch
        kernel; the other two raise :class:`MRHSNotSupportedError` with an
        explicit error message stating that the current backend does not
        support batching and instructing the caller to use ``torch``.  They do
        **not** fall back to looping single-source solves.
    operator
        Object exposing a batch apply (``apply_batch`` / ``matvec_batch`` /
        ``block_apply``, see :class:`BatchCallableOperator`).  A bare callable
        without ``apply`` is also accepted as the batch matvec itself.
    b_batch
        ``[B, ...]`` right-hand sides.  The leading axis is the batch axis;
        the production layout ``[B, e, X, Y, Z, T/2]`` is supported as-is.
    control
        :class:`pyqcu.api.config.MRHSControl`.  ``rtol``/``atol``/``max_iter``
        drive the per-RHS criterion ``max(rtol*||b_i||, atol)``;
        ``block_size`` (when set) is validated against ``b_batch``;
        ``convergence_policy`` selects ``"joint"`` or ``"per_rhs"`` locking.
    variant
        ``"diagonal"`` (conservative, default) or ``"block"`` (true block
        Krylov; see the module docstring for the measured wide-spectrum
        limitation).
    lock
        Explicit override of ``control.convergence_policy``.  Passing a value
        that contradicts the policy is an error, not a silent override.
    comm
        Optional communicator forwarded to the block inner products.  Under MPI
        every reduction goes through ``block_vdot`` → **one** Allreduce, so the
        collective count is O(1) in the block size.
    verbose
        Forward the solver's per-iteration trace to stdout.

    Returns
    -------
    :class:`MRHSSolveResult`
        ``x`` plus per-RHS ``iterations`` / ``true_residual`` /
        ``relative_true_residual`` / ``converged``.  ``per_rhs(i)`` projects one
        right-hand side onto :class:`SolveResult`, ``solve_result()`` gives the
        block aggregate.
    """

    backend_name = str(backend).strip().lower()
    if backend_name not in _KNOWN_BACKENDS:
        raise ValueError(
            f"backend must be one of {', '.join(_KNOWN_BACKENDS)}, got {backend!r}")
    declared = mrhs_capabilities(backend_name)
    if not declared.batch_matvec:
        # Fail closed, loudly, before touching the operator or the data.
        raise MRHSNotSupportedError(declared.explain("batch_matvec"))
    if not isinstance(control, MRHSControl):
        raise TypeError("control must be a MRHSControl")
    variant_name = str(variant).strip().lower().replace("-", "_")
    if variant_name not in ("block", "diagonal"):
        raise ValueError(
            f"variant must be 'block' or 'diagonal', got {variant!r}")

    if lock is None:
        want_lock = control.locks_per_rhs
    else:
        want_lock = bool(lock)
        if want_lock != control.locks_per_rhs:
            raise ValueError(
                "lock contradicts control.convergence_policy: "
                f"lock={want_lock} but convergence_policy="
                f"{control.convergence_policy!r} "
                f"(per_rhs => lock=True, joint => lock=False)")
    if want_lock and not declared.per_rhs_locking:
        raise MRHSNotSupportedError(declared.explain("per_rhs_locking"))
    parity = bool(getattr(control, "parity_preconditioned", False))
    if parity and not declared.parity_preconditioned:
        # Fail closed: the caller asked for the half-lattice Schur formulation
        # on purpose, so solving the full operator instead would redefine the
        # measurement without saying so.
        raise MRHSNotSupportedError(declared.explain("parity_preconditioned"))
    if parity and not control.locks_per_rhs:
        raise MRHSNotSupportedError(
            "parity_preconditioned requires convergence_policy='per_rhs': the "
            "Schur path freezes locked right-hand sides, which joint stopping "
            "cannot express")

    matvec_batch = _resolve_batch_matvec(operator, backend_name)
    shape = tuple(int(extent) for extent in b_batch.shape)
    if not shape:
        raise ValueError("b_batch must have a leading batch axis")
    batch = shape[0]
    if control.block_size is not None and int(control.block_size) != batch:
        raise ValueError(
            f"control.block_size={control.block_size} but b_batch has {batch} "
            "right-hand sides")
    if batch == 0:
        raise ValueError("b_batch must contain at least one right-hand side")

    # Torch is the only backend that reaches this point; import lazily so the
    # capability gate above never pulls the block solver in for cuda/kupl.
    from pyqcu.torch.solver._block_krylov import block_bicgstab
    from pyqcu.torch.tools._linalg import block_vdot

    start = perf_counter()
    if parity:
        # Odd-sector Schur complement on the compact half-lattice field:
        #   S_o = D_oo - D_oe D_ee^{-1} D_eo,   b'_o = b_o - D_oe D_ee^{-1} b_e
        # then x_o from the block solve and x_e = D_ee^{-1}(b_e - D_eo x_o).
        # ``b_batch`` arrives in the caller's full-field layout; the operator
        # must expose the parity helpers (Torch ``dslash.operator`` does).
        schur, schur_rhs, recover_even = _parity_helpers(operator)
        b_o = schur_rhs(b_batch)
        x_o, iterations, solver_mask = block_bicgstab(
            b_o,
            schur,
            tol=float(control.rtol),
            max_iter=int(control.max_iter),
            atol=float(control.atol),
            if_rtol=True,
            lock=want_lock,
            variant=variant_name,
            comm=comm,
            verbose=verbose,
        )
        x = recover_even(b_batch, x_o)
        # The residual below is recomputed on the FULL operator, which is the
        # only residual that means anything physically (the Schur residual is a
        # preconditioned quantity).
        residual = b_batch - matvec_batch(x)
        rhs_gram = block_vdot(b_batch, b_batch, comm=comm)
        res_gram = block_vdot(residual, residual, comm=comm)
        rhs_norm = tuple(_sqrt_diagonal(rhs_gram))
        true_norm = tuple(_sqrt_diagonal(res_gram))
        thresholds = tuple(
            max(float(control.rtol) * value, float(control.atol))
            for value in rhs_norm)
        converged_per_rhs = tuple(
            bool(true_norm[i] <= thresholds[i]) for i in range(batch))
        relative = tuple(
            0.0 if rhs_norm[i] == 0.0 else true_norm[i] / rhs_norm[i]
            for i in range(batch))
        elapsed = perf_counter() - start
        all_converged = all(converged_per_rhs)
        mask_mismatch = [i for i in range(batch)
                         if bool(solver_mask[i]) != converged_per_rhs[i]]
        return MRHSSolveResult(
            x=x,
            backend=backend_name,
            variant=variant_name,
            method="bicgstab",
            status=(SolveStatus.CONVERGED if all_converged
                    else SolveStatus.NOT_CONVERGED),
            converged=all_converged,
            iterations=tuple(int(value) for value in iterations),
            true_residual=true_norm,
            relative_true_residual=relative,
            converged_per_rhs=converged_per_rhs,
            thresholds=thresholds,
            rhs_norm=rhs_norm,
            residual_scope=ResidualScope.FULL,
            block_size=batch,
            convergence_policy=control.convergence_policy,
            solve_seconds=elapsed,
            diagnostics={
                "block_iterations": int(max(iterations) if iterations else 0),
                "iterations_per_rhs": tuple(int(v) for v in iterations),
                "solver_converged_mask": tuple(bool(v) for v in solver_mask),
                "mask_mismatch_rhs": tuple(mask_mismatch),
                "collective_per_reduction": "1 block_vdot Allreduce",
                "true_residual_recomputed": True,
                "parity_preconditioned": True,
                "true_residual_operator": "full (D x - b), not the Schur residual",
                "batch_matvec_calls": None,
            },
        )
    x, iterations, solver_mask = block_bicgstab(
        b_batch,
        matvec_batch,
        tol=float(control.rtol),
        max_iter=int(control.max_iter),
        atol=float(control.atol),
        if_rtol=True,
        lock=want_lock,
        variant=variant_name,
        comm=comm,
        verbose=verbose,
    )

    # Independent true-residual gate: recompute b - A x here instead of trusting
    # the solver's own recurrence residual (block BiCGStab drifts; the solver
    # already refreshes it, but a second, externally computed number is what the
    # convergence claim has to rest on).
    residual = b_batch - matvec_batch(x)
    rhs_gram = block_vdot(b_batch, b_batch, comm=comm)
    res_gram = block_vdot(residual, residual, comm=comm)
    rhs_norm = tuple(_sqrt_diagonal(rhs_gram))
    true_norm = tuple(_sqrt_diagonal(res_gram))
    thresholds = tuple(
        max(float(control.rtol) * value, float(control.atol))
        for value in rhs_norm)
    converged_per_rhs = tuple(
        bool(true_norm[i] <= thresholds[i]) for i in range(batch))
    relative = tuple(
        0.0 if rhs_norm[i] == 0.0 else true_norm[i] / rhs_norm[i]
        for i in range(batch))
    elapsed = perf_counter() - start

    all_converged = all(converged_per_rhs)
    status = SolveStatus.CONVERGED if all_converged else SolveStatus.NOT_CONVERGED
    mask_mismatch = [i for i in range(batch)
                     if bool(solver_mask[i]) != converged_per_rhs[i]]
    return MRHSSolveResult(
        x=x,
        backend=backend_name,
        variant=variant_name,
        method="bicgstab",
        status=status,
        converged=all_converged,
        iterations=tuple(int(value) for value in iterations),
        true_residual=true_norm,
        relative_true_residual=relative,
        converged_per_rhs=converged_per_rhs,
        thresholds=thresholds,
        rhs_norm=rhs_norm,
        residual_scope=ResidualScope.FULL,
        block_size=batch,
        convergence_policy=control.convergence_policy,
        solve_seconds=elapsed,
        diagnostics={
            "block_iterations": int(max(iterations) if iterations else 0),
            "iterations_per_rhs": tuple(int(v) for v in iterations),
            "solver_converged_mask": tuple(bool(v) for v in solver_mask),
            "mask_mismatch_rhs": tuple(mask_mismatch),
            "collective_per_reduction": "1 block_vdot Allreduce",
            "true_residual_recomputed": True,
            "batch_matvec_calls": None,  # measured by the caller's operator; the facade does not instrument
        },
    )


def _default_field_norm(field: Any) -> float:
    """Euclidean norm of a field, for Torch tensors or NumPy arrays.

    This is a *local* norm.  A multi-rank caller must pass its own ``norm``
    callable that performs the global reduction; the shared-setup facade
    cannot assume a Torch communicator because the native backends expose
    NumPy fields.
    """

    reshape = getattr(field, "reshape", None)
    if reshape is not None and hasattr(field, "abs") and hasattr(field, "pow"):
        return float(field.reshape(-1).abs().pow(2).sum().sqrt().item())
    import numpy as np
    array = np.asarray(field)
    return float(np.sqrt(np.sum(np.abs(array) ** 2)))


def solve_mrhs_shared(
    *,
    backend: str,
    setup: Any,
    solve: Any,
    apply: Any,
    b_batch: Any,
    control: MRHSControl,
    iterations: Any = None,
    norm: Any = None,
    verbose: bool = False,
) -> MRHSSolveResult:
    """Solve ``A x_i = b_i`` for every ``i`` through **one shared setup**.

    This is the second, backend-neutral MRHS strategy.  It does not batch the
    Krylov recurrence; it amortizes the expensive part of a production solve -
    the multigrid hierarchy / null-vector / coarse-stencil construction - over
    the whole block, then runs one solve per right-hand side on that shared
    context.  It is the same strategy QUDA exposes as ``invertMultiSrc``.

    Why this is the acceleration mechanism that is real on a CPU: a batched
    dslash contraction performs ``B`` times the flops of ``B`` sequential
    applies (measured 0.122 s vs 0.031 s for ``B=4`` at ``8^3x16`` c128 on the
    login node), so batching alone cannot be faster without a fused kernel
    that reuses the gauge load.  Setup amortisation, by contrast, removes work
    outright.  On the Torch Legacy hierarchy at ``4^4x8`` c128 (mass 0.05,
    levels=2, ``min_size=2``) one setup cost 2.2 s and each solve 0.6-0.8 s:
    ``B=4`` took 4.76 s shared versus 9.70 s with a fresh hierarchy per source
    (**2.04x**), and the shared and independent solutions were bit-identical.

    Parameters
    ----------
    backend
        Backend name, used for reporting/validation only.  The callables are
        caller-provided, so CUDA/KUPL drivers can use this facade without a
        Python batch kernel: the native hierarchy is built by their own setup
        routine and reused by repeated solve calls.
    setup
        ``setup() -> context``, called **exactly once**.  Everything expensive
        (hierarchy build, cache load, native runtime init) belongs here.
    solve
        ``solve(context, b_i) -> x_i``.
    apply
        ``apply(context, x_i) -> A x_i``.  Used only to recompute the true
        residual; it must be the same operator that ``solve`` solves.  The
        facade never trusts the solver's recurrence residual.
    b_batch
        ``[B, ...]`` right-hand sides (any layout; the leading axis is the
        batch axis by convention).
    control
        :class:`pyqcu.api.config.MRHSControl`; ``rtol``/``atol`` set the
        per-RHS threshold ``max(rtol*||b_i||, atol)``.
    iterations
        Optional ``iterations(context, index) -> int``; the solver's own count
        for right-hand side ``index``.  Recorded as evidence, not as the
        convergence gate.
    norm
        Optional ``norm(field) -> float``.  **Multi-rank callers must pass a
        global norm**; the default is the local Euclidean norm.
    verbose
        Print the per-RHS timing/residual summary.

    Returns
    -------
    :class:`MRHSSolveResult`
        ``method="shared_setup"``; ``diagnostics`` carries ``setup_seconds``,
        ``solve_seconds`` (per RHS), ``total_seconds`` and
        ``strategy="shared_setup"``.
    """

    backend_name = str(backend).strip().lower()
    if backend_name not in _KNOWN_BACKENDS:
        raise ValueError(
            f"backend must be one of {', '.join(_KNOWN_BACKENDS)}, got {backend!r}")
    if not isinstance(control, MRHSControl):
        raise TypeError("control must be a MRHSControl")
    for name, callable_ in (("setup", setup), ("solve", solve), ("apply", apply)):
        if not callable(callable_):
            raise TypeError(f"{name} must be callable")
    shape = tuple(int(extent) for extent in b_batch.shape)
    if not shape:
        raise ValueError("b_batch must have a leading batch axis")
    batch = shape[0]
    if batch == 0:
        raise ValueError("b_batch must contain at least one right-hand side")
    if control.block_size is not None and int(control.block_size) != batch:
        raise ValueError(
            f"control.block_size={control.block_size} but b_batch has {batch} "
            "right-hand sides")
    field_norm = _default_field_norm if norm is None else norm

    started = perf_counter()
    context = setup()
    setup_seconds = perf_counter() - started

    solutions = []
    solve_seconds = []
    iteration_counts = []
    true_norm = []
    rhs_norm = []
    for index in range(batch):
        rhs = b_batch[index]
        tick = perf_counter()
        solution = solve(context, rhs)
        solve_seconds.append(perf_counter() - tick)
        solutions.append(solution)
        difference = apply(context, solution) - rhs
        true_norm.append(float(field_norm(difference)))
        rhs_norm.append(float(field_norm(rhs)))
        if iterations is not None:
            iteration_counts.append(int(iterations(context, index)))
        else:
            iteration_counts.append(0)
    total_seconds = perf_counter() - started

    thresholds = tuple(
        max(float(control.rtol) * value, float(control.atol))
        for value in rhs_norm)
    converged_per_rhs = tuple(
        bool(true_norm[i] <= thresholds[i]) for i in range(batch))
    relative = tuple(
        0.0 if rhs_norm[i] == 0.0 else true_norm[i] / rhs_norm[i]
        for i in range(batch))
    all_converged = all(converged_per_rhs)
    status = SolveStatus.CONVERGED if all_converged else SolveStatus.NOT_CONVERGED
    if verbose:
        print(f"{_TAG}:\n shared setup: {setup_seconds:.3f} s for {batch} RHS")
        for index in range(batch):
            print(f"{_TAG}:\n rhs {index}: solve {solve_seconds[index]:.3f} s, "
                  f"||r||/||b|| = {relative[index]:.3e}, "
                  f"threshold = {thresholds[index]:.3e}")
    return MRHSSolveResult(
        x=tuple(solutions),
        backend=backend_name,
        variant="shared_setup",
        method="shared_setup",
        status=status,
        converged=all_converged,
        iterations=tuple(iteration_counts),
        true_residual=tuple(true_norm),
        relative_true_residual=relative,
        converged_per_rhs=converged_per_rhs,
        thresholds=thresholds,
        rhs_norm=tuple(rhs_norm),
        residual_scope=ResidualScope.FULL,
        block_size=batch,
        convergence_policy=control.convergence_policy,
        solve_seconds=total_seconds,
        diagnostics={
            "strategy": "shared_setup",
            "setup_calls": 1,
            "setup_seconds": setup_seconds,
            "solve_seconds": tuple(solve_seconds),
            "total_seconds": total_seconds,
            "true_residual_recomputed": True,
            "acceleration_mechanism": (
                "one hierarchy/setup shared by B solves; no batched recurrence"),
        },
    )


def _parity_helpers(operator: Any) -> Tuple[Any, Any, Any]:
    """Return ``(schur_batch, rhs_batch, recover_even)`` for a Torch operator.

    The operator must provide the parity surface of
    :class:`pyqcu.torch.dslash.operator` (``matvec_parity``, ``give_b_parity``,
    ``give_x_e``) or a ``parity_helpers()`` method returning these three
    callables.  Everything is lifted to the leading batch axis so the same block
    Krylov runs unchanged on the Schur complement.

    ``b_batch`` is a **full-field** batch ``[B, ...]``; the helpers split it into
    the compact even/odd blocks with ``tools.oooxyzt2poooxyzt`` and reassemble
    the solution the same way, so the caller never sees the compact layout.
    """

    custom = getattr(operator, "parity_helpers", None)
    if callable(custom):
        return custom()

    required = ("matvec_parity", "give_b_parity", "give_x_e")
    missing = [name for name in required if not callable(getattr(operator, name, None))]
    if missing:
        raise TypeError(
            "parity_preconditioned needs an operator exposing "
            f"{', '.join(required)} (Torch dslash.operator has them); "
            f"missing: {', '.join(missing)}")

    from pyqcu import tools

    def _flat_any(field: Any) -> Any:
        """Flatten canonical ``[4,3,...]`` / ``[B,4,3,...]`` to ``[12,...]``."""
        if (field.ndim == 6 and field.shape[0] == 4
                and field.shape[1] == 3):
            return field.reshape([12] + list(field.shape[2:]))
        if field.ndim >= 3 and field.shape[1] == 4 and field.shape[2] == 3:
            return field.reshape([field.shape[0], 12]
                                 + list(field.shape[3:]))
        return field

    def _restore_layout(merged: Any, like: Any) -> Any:
        """Restore the caller's canonical layout when it used one."""
        if (like.ndim >= 3 and like.shape[1] == 4 and like.shape[2] == 3):
            return merged.reshape(list(like.shape))
        if like.ndim == 6 and like.shape[0] == 4 and like.shape[1] == 3:
            return merged.reshape(list(like.shape))
        return merged

    def schur_batch(x_o: Any) -> Any:
        # The operator's batched Schur kernel moves each halo face once for the
        # whole block.  Fall back to the per-member path for operators that do
        # not expose it (synthetic test operators).
        batch_fn = getattr(operator, "matvec_parity_batch", None)
        if callable(batch_fn):
            return batch_fn(x_o)
        import pyqcu.cann as _torch
        return _torch.stack(
            [operator.matvec_parity(src_o=_flat_any(item)) for item in x_o],
            dim=0)

    def rhs_batch(b_full: Any) -> Any:
        flat = _flat_any(b_full)
        compact = tools.oooxyzt2poooxyzt(input_array=flat)
        batch_fn = getattr(operator, "give_b_parity_batch", None)
        if callable(batch_fn):
            return batch_fn(compact[0], compact[1])
        import pyqcu.cann as _torch
        out = []
        for item in b_full:
            b_e, b_o = tools.oooxyzt2poooxyzt(input_array=_flat_any(item))
            out.append(operator.give_b_parity(b_e=b_e, b_o=b_o))
        return _torch.stack(out, dim=0)

    def recover_even(b_full: Any, x_o: Any) -> Any:
        import pyqcu.cann as _torch
        flat = _flat_any(b_full)
        compact = tools.oooxyzt2poooxyzt(input_array=flat)
        batch_fn = getattr(operator, "give_x_e_batch", None)
        if callable(batch_fn):
            x_e = batch_fn(compact[0], x_o)
            merged = tools.poooxyzt2oooxyzt(
                input_array=_torch.stack([x_e, x_o], dim=0))
            return _restore_layout(merged, b_full)
        out = []
        for index, item in enumerate(b_full):
            b_e, _ = tools.oooxyzt2poooxyzt(input_array=_flat_any(item))
            x_e = operator.give_x_e(b_e=b_e, x_o=x_o[index])
            merged = tools.poooxyzt2oooxyzt(
                input_array=_torch.stack([x_e, x_o[index]], dim=0))
            out.append(_restore_layout(merged, item))
        return _torch.stack(out, dim=0)

    return schur_batch, rhs_batch, recover_even


def _sqrt_diagonal(gram: Any) -> Tuple[float, ...]:
    """``[B, B]`` Gram → the ``B`` component norms (clamped, real).

    The Gram is Hermitian so the diagonal is real and non-negative up to
    rounding; clamping protects ``0 - eps`` from producing a NaN.  ``.item()``
    on each entry is a synchronisation point on an accelerator — that is
    deliberate: the value crosses into Python and must be exact, and it happens
    once per solve, not per iteration.
    """

    values = []
    for index in range(int(gram.shape[0])):
        magnitude = float(gram[index, index].real.item())
        values.append(math.sqrt(magnitude) if magnitude > 0.0 else 0.0)
    return tuple(values)
