"""Structural protocols for the unified PyQCU control plane.

These Protocols define what a backend object must provide; they are runtime
checkable and deliberately do not depend on a concrete backend.  A backend
that cannot implement an optional operation raises ``NotImplementedError``
instead of silently falling back, so a requested formulation (adjoint, normal
equations, MATPC) is never replaced by another one.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol, runtime_checkable

from .config import SolverControl
from .models import (
    AssetManifest,
    BackendCapabilities,
    LatticeGeometry,
    SolveResult,
)


@runtime_checkable
class LinearOperator(Protocol):
    """A Dirac, normal, Schur, or coarse linear operator."""

    backend: str

    @property
    def residual_scope(self) -> Optional[Any]:
        """What the operator's residual measures, or ``None`` if unspecified.

        Values follow :class:`pyqcu.api.models.ResidualScope` (``FULL``,
        ``SCHUR``, ``NORMAL``, ``MATPC``).  A solver result carries the same
        scope; a ``SCHUR`` number is not a full-lattice residual.
        """

    @property
    def geometry(self) -> LatticeGeometry:
        """Local geometry (shape, process grid, parity, dtype) of the field."""

    @property
    def capabilities(self) -> Mapping[str, Any]:
        """Declared capabilities such as ``adjoint``, ``diagonal``,
        ``matpc``, ``normal_cg``.  A missing entry means unsupported."""

    def apply(self, x: Any, *, parity: Optional[int] = None,
              adjoint: bool = False) -> Any:
        """Apply the operator to ``x``.

        ``parity=None`` applies the full field; ``0``/``1`` selects the even
        or odd block.  ``adjoint=True`` is equivalent to
        :meth:`apply_adjoint`.
        """

    def apply_adjoint(self, x: Any, *, parity: Optional[int] = None) -> Any:
        """Apply the Hermitian adjoint; raises when unsupported."""

    def diagonal(self, parity: Optional[int] = None) -> Any:
        """Return the on-site diagonal for Jacobi/block inverses.

        Raises when the operator does not provide one; a solver must not
        invent a diagonal for a non-diagonal operator.
        """

    def apply_normal(self, x: Any, *, parity: Optional[int] = None) -> Any:
        """Apply ``A^H A`` (explicitly if provided, otherwise composed).

        The result is Hermitian positive semidefinite and is the operator CG
        consumes; the raw non-Hermitian operator must not be passed to CG.
        """

    def apply_matpc(self, x: Any, *, parity: Optional[int] = None) -> Any:
        """Apply the parity-preconditioned (MATPC) operator.

        Raises when unsupported; a backend must not solve the full operator
        under the MATPC name.
        """


@runtime_checkable
class TransferOperator(Protocol):
    """Restriction/prolongation pair between two geometries."""

    @property
    def fine_geometry(self) -> LatticeGeometry:
        """Geometry of the fine field."""

    @property
    def coarse_geometry(self) -> LatticeGeometry:
        """Geometry of the coarse field."""

    def build(self, manifest: Optional[AssetManifest] = None) -> Any:
        """Build or restore the transfer, optionally from an asset manifest.

        The manifest records the identity (gauge, block size, precision) that
        the transfer was built for; a mismatch must be rejected rather than
        reused.
        """

    def restrict(self, fine: Any) -> Any:
        """Map a fine field to the coarse field (``R``)."""

    def prolong(self, coarse: Any) -> Any:
        """Map a coarse correction back to the fine field (``P``)."""

    def restrict_adjoint(self, coarse: Any) -> Any:
        """Apply ``R^H`` (the adjoint restriction), where required."""


@runtime_checkable
class CoarseOperator(LinearOperator, Protocol):
    """Linear operator acting on a coarse-grid field."""


@runtime_checkable
class Smoother(Protocol):
    """A fixed-step smoother used inside a multigrid cycle."""

    def step(self, rhs: Any, solution: Any, steps: int = 1) -> Any:
        """Apply ``steps`` smoothing steps to ``solution`` for ``rhs``.

        Returns the updated solution; the smoother does not iterate to a
        tolerance and does not report a residual.
        """


@runtime_checkable
class KrylovDriver(Protocol):
    """A configured Krylov solver over a LinearOperator."""

    @property
    def control(self) -> SolverControl:
        """Convergence and true-residual policy of this driver."""

    @property
    def capabilities(self) -> BackendCapabilities:
        """Backend capabilities (precision, levels, cache schema)."""

    def solve_result(self, rhs: Any, x0: Any = None) -> SolveResult:
        """Solve ``rhs`` (optionally warm-started from ``x0``).

        The returned :class:`~pyqcu.api.models.SolveResult` records the
        residual scope; the caller must recompute the final-precision true
        residual before publishing a result.
        """


@runtime_checkable
class MultigridHierarchy(Protocol):
    """Uniform lifecycle for Legacy and Strict multigrid hierarchies."""

    backend: str
    variant: str

    def capabilities(self) -> BackendCapabilities:
        """Declared capabilities of this hierarchy."""

    def setup(self) -> Any:
        """Build the hierarchy (null vectors, coarse operators, caches).

        ``setup`` is separate from construction so a caller can reuse the
        context for several right-hand sides.  It must be idempotent or
        explicitly reject a second call, never leak a slot.
        """

    def solve_result(self, rhs: Any, x0: Any = None) -> SolveResult:
        """Solve ``rhs`` with the hierarchy as the preconditioner."""

    def close(self) -> None:
        """Release the hierarchy's native resources.

        Safe to call once; the object must not be used after ``close``.
        """


@runtime_checkable
class PyQCUBackend(Protocol):
    """Long-term canonical backend factory for operators and solvers.

    ``multigrid`` defaults to Legacy-MultiGrid.  Strict-MultiGrid must be
    requested explicitly for comparison, reference, or special fallback use.
    """

    name: str

    def capabilities(self, operator: Optional[LinearOperator] = None,
                     variant: Optional[str] = None) -> BackendCapabilities:
        """Declare capabilities for an operator/variant, or for the backend."""

    def dslash(self, **options: Any) -> LinearOperator:
        """Build a dslash/Clover operator from backend-specific options."""

    def solver(self, method: str, *, operator: LinearOperator,
               control: SolverControl) -> KrylovDriver:
        """Build a Krylov driver for ``method`` and validate the operator.

        A method that contradicts the operator contract (for example CG on a
        non-Hermitian operator) must be rejected, not silently substituted.
        """

    def multigrid(self, *, variant: str = "legacy", operator: LinearOperator,
                  **options: Any) -> MultigridHierarchy:
        """Build a multigrid hierarchy; ``variant`` defaults to Legacy."""
