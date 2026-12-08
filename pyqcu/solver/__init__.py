"""Stable public solver facade shared by all three backends.

The Torch kernels live in :mod:`pyqcu.torch.solver`; this module re-exports
them and adds the backend-neutral selectors :class:`Krylov` and
:class:`Multigrid` so production code does not branch on the backend.

Torch: a complete Clover solve
------------------------------

>>> import torch
>>> from pyqcu import lattice
>>> from pyqcu.torch import dslash
>>> from pyqcu.solver import bistabcg
>>> lat = (4, 4, 4, 4)
>>> U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
>>> _ = lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
>>> kappa = torch.tensor([0.125])
>>> clover = dslash.make_clover(U=U, kappa=kappa)
>>> b = torch.randn((4, 3, *lat), dtype=torch.complex64)
>>> op = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)
>>> x = bistabcg(b=b, matvec=op.matvec, tol=1e-5, max_iter=500,
...              x0=torch.zeros_like(b), if_rtol=True, verbose=False)
>>> bool(torch.isfinite(x).all())
True

Multigrid: use the backend-neutral selector
-------------------------------------------

``Multigrid(variant="legacy", backend="torch"|"kupl"|"cuda", ...)`` calls
``setup()`` on entry and ``close()`` on exit and exposes the backend object as
``.implementation``.  Legacy is the production default; Strict is opt-in with
``variant="strict"``.  A complete example is in ``docs/en/usage.md`` and in
``pyqcu/testing/simple/``.

Multiple right-hand sides
-------------------------

``solve_mrhs_shared`` is the production MRHS route on CPUs: one hierarchy
setup, one solve per right-hand side, and an independently recomputed residual
for each.  ``solve_mrhs`` is the Torch batched-matvec route; it is faster only
when the backend has a real batch kernel and is not a CPU acceleration
mechanism.

Native whole solves
-------------------

``Krylov(backend="kupl"|"cuda", method="bicgstab"|"cg", operator=...,
control=...)`` calls the native whole-solve entry point.  ``QcuRuntime`` owns
the ABI tables and ``KuplLinearOperator``/``CudaLinearOperator`` bind the
operator; see ``docs/en/usage.md`` for the complete verified example.

Mixed precision
---------------

``pyqcu.torch.solver.mixed_bistabcg`` is the Torch reliable-update route: the
Krylov recurrence runs in ``complex64`` while the solution and periodic true
residual stay in the high precision.  It needs a ``build_operator(dtype)``
factory and is exported here for backend-neutral callers.

All public objects are re-exported here for backward compatibility; the
implementation modules remain the place to read the algorithms.
"""

from pyqcu.torch.solver import Checkerboard as Checkerboard
from pyqcu.torch.solver import CompactParityLayout as CompactParityLayout
from pyqcu.torch.solver import CompactParityOperator as CompactParityOperator
from pyqcu.torch.solver import LegacyMultigrid as LegacyMultigrid
from pyqcu.torch.solver import ParitySchurOperator as ParitySchurOperator
from pyqcu.torch.solver import QcuStrictAssetBinding as QcuStrictAssetBinding
from pyqcu.torch.solver import StrictCoarseOperator as StrictCoarseOperator
from pyqcu.torch.solver import StrictMatPCOperator as StrictMatPCOperator
from pyqcu.torch.solver import StrictMultigrid as StrictMultigrid
from pyqcu.torch.solver import StrictTransfer as StrictTransfer
from pyqcu.torch.solver import bistabcg as bistabcg
from pyqcu.torch.solver import bistabcg_history as bistabcg_history
from pyqcu.torch.solver import mixed_bistabcg as mixed_bistabcg
from pyqcu.torch.solver import block_bicgstab as block_bicgstab
from pyqcu.torch.solver import cacg as cacg
from pyqcu.torch.solver import fgmres as fgmres
from pyqcu.torch.solver import laplacian_eigenpairs as laplacian_eigenpairs
from pyqcu.torch.solver import mr as mr
from pyqcu.torch.solver import multishift_cg as multishift_cg
from pyqcu.torch.solver import multishift_cg_true_residuals as multishift_cg_true_residuals
from pyqcu.torch.solver import tr_lanczos as tr_lanczos
from . import _mrhs as _mrhs
from ._mrhs import BatchCallableOperator as BatchCallableOperator
from ._mrhs import MRHSBackendCapabilities as MRHSBackendCapabilities
from ._mrhs import MRHSNotSupportedError as MRHSNotSupportedError
from ._mrhs import MRHSSolveResult as MRHSSolveResult
from ._mrhs import mrhs_backend_matrix as mrhs_backend_matrix
from ._mrhs import mrhs_capabilities as mrhs_capabilities
from ._mrhs import solve_mrhs as solve_mrhs
from ._mrhs import solve_mrhs_shared as solve_mrhs_shared
from .krylov import Krylov as Krylov
from .krylov import Solver as Solver
from .krylov import solve_bicgstab as solve_bicgstab
from .krylov import solve_cg as solve_cg
from .multigrid import LegacyMultigridCache as LegacyMultigridCache
from .multigrid import Multigrid as Multigrid
from .multigrid import MultigridCache as MultigridCache
from .multigrid import StrictMultigridCache as StrictMultigridCache

_MULTI_GPU_CACHE = {}


def __getattr__(name):
    if name in ("MultiGpuMultigrid", "verify_multi_gpu_mg"):
        if name not in _MULTI_GPU_CACHE:
            from pyqcu.cuda._multi_gpu import MultiGpuMultigrid as mg_type
            from pyqcu.cuda._multi_gpu import verify_multi_gpu_mg as verify

            _MULTI_GPU_CACHE["MultiGpuMultigrid"] = mg_type
            _MULTI_GPU_CACHE["verify_multi_gpu_mg"] = verify
        return _MULTI_GPU_CACHE[name]
    raise AttributeError(f"module 'pyqcu.solver' has no attribute {name!r}")

__all__ = [
    "BatchCallableOperator",
    "Checkerboard",
    "CompactParityLayout",
    "CompactParityOperator",
    "LegacyMultigrid",
    "LegacyMultigridCache",
    "Krylov",
    "MRHSBackendCapabilities",
    "MRHSNotSupportedError",
    "MRHSSolveResult",
    "MultiGpuMultigrid",
    "Multigrid",
    "MultigridCache",
    "ParitySchurOperator",
    "QcuStrictAssetBinding",
    "StrictCoarseOperator",
    "StrictMatPCOperator",
    "StrictMultigrid",
    "StrictMultigridCache",
    "StrictTransfer",
    "bistabcg",
    "bistabcg_history",
    "mixed_bistabcg",
    "block_bicgstab",
    "cacg",
    "fgmres",
    "laplacian_eigenpairs",
    "mr",
    "mrhs_backend_matrix",
    "mrhs_capabilities",
    "multishift_cg",
    "multishift_cg_true_residuals",
    "Solver",
    "solve_bicgstab",
    "solve_cg",
    "solve_mrhs",
    "solve_mrhs_shared",
    "tr_lanczos",
    "verify_multi_gpu_mg",
]
