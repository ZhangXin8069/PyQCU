"""Torch/CANN Krylov and multigrid implementations.

Every solver takes a ``matvec`` callable, so the same function works on CPU,
CUDA, and Ascend NPU through :mod:`pyqcu.cann`.  The authoritative residual is
always recomputed by the caller with the final-precision operator.

Quick example
-------------

>>> import torch
>>> from pyqcu import lattice
>>> from pyqcu.torch import dslash, solver
>>> lat = (4, 4, 4, 4)
>>> U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
>>> _ = lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
>>> kappa = torch.tensor([0.125])
>>> clover = dslash.make_clover(U=U, kappa=kappa)
>>> b = torch.randn((4, 3, *lat), dtype=torch.complex64)
>>> op = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)
>>> x = solver.bistabcg(b=b, matvec=op.matvec, tol=1e-5, max_iter=500,
...                     x0=torch.zeros_like(b), if_rtol=True,
...                     verbose=False)

Choosing a solver
-----------------

* :func:`bistabcg` — general non-Hermitian Wilson/Clover; the default.
* :func:`mixed_bistabcg` — reliable-update mixed precision: the Krylov
  recurrence runs in ``complex64`` while the solution and periodic true
  residuals stay in the high precision (QUDA-style sloppy solve).  Requires
  a ``build_operator(dtype)`` factory so the same physical operator exists in
  both precisions; with the default ``chunk=70`` it is 2.34× faster than the
  full ``complex128`` solve at the same 1e-8 true-residual target on 8³×16
  (2.19× on 16³×32).
* :func:`fgmres` — right-preconditioned flexible GMRES; ``precond`` receives
  the current residual and returns a correction.
* :func:`cg` / :func:`cacg` — Hermitian positive-definite operators only.
* :func:`mr` — minimal-residual smoothing, also used inside multigrid.
* :func:`multishift_cg` — several masses at once for an HPD operator.
* :func:`tr_lanczos` — lowest Hermitian eigenpairs.
* :class:`LegacyMultigrid` — production multigrid hierarchy; normally built
  through the backend-neutral :class:`pyqcu.solver.Multigrid` selector.
* :class:`StrictMultigrid` — explicit Strict reference/comparison path.
* :class:`LegacyCyclePreconditioner` / :class:`MixedPrecisionVCycle` — c64
  cycle preconditioners for a c128 outer solve.

For a complex128 field, pass ``kappa`` as a Python float or a ``float64``
tensor: the legacy ``torch.Tensor([kappa])`` is float32 and rounds the Clover
coefficient by about ``2**-27``.
"""

from ._bistabcg import bistabcg as bistabcg
from ._two_stage import solve_two_stage as solve_two_stage
from ._mixed_bistabcg import mixed_bistabcg as mixed_bistabcg
from ._mixed_mg import LegacyCyclePreconditioner as LegacyCyclePreconditioner
from ._mixed_mg import MixedPrecisionVCycle as MixedPrecisionVCycle
from ._bistabcg import bistabcg_history as bistabcg_history
from ._block_krylov import block_bicgstab as block_bicgstab
from ._ca_gcr import ca_gcr as ca_gcr
from ._cacg import cacg as cacg
from ._gmres import fgmres as fgmres
from ._krylov_drivers import TorchBiCGStabDriver as TorchBiCGStabDriver
from ._krylov_drivers import TorchCGDriver as TorchCGDriver
from ._lanczos import tr_lanczos as tr_lanczos
from ._laplacian_eigen import laplacian_eigenpairs as laplacian_eigenpairs
from ._mr import mr as mr
from ._multishift_cg import multishift_cg as multishift_cg
from ._multishift_cg import multishift_cg_true_residuals as multishift_cg_true_residuals
from .multigrid import LegacyMultigrid as LegacyMultigrid
from .multigrid import StrictMultigrid as StrictMultigrid
from .multigrid.strict_multigrid import (
    Checkerboard as Checkerboard,
    CompactParityLayout as CompactParityLayout,
    CompactParityOperator as CompactParityOperator,
    ParitySchurOperator as ParitySchurOperator,
    QcuStrictAssetBinding as QcuStrictAssetBinding,
    StrictCoarseOperator as StrictCoarseOperator,
    StrictMatPCOperator as StrictMatPCOperator,
    StrictTransfer as StrictTransfer,
)


_MULTI_GPU_CACHE = {}


def __getattr__(name):
    if name in ("MultiGpuMultigrid", "verify_multi_gpu_mg"):
        if name not in _MULTI_GPU_CACHE:
            from pyqcu.cuda._multi_gpu import MultiGpuMultigrid as mg_type
            from pyqcu.cuda._multi_gpu import verify_multi_gpu_mg as verify

            _MULTI_GPU_CACHE["MultiGpuMultigrid"] = mg_type
            _MULTI_GPU_CACHE["verify_multi_gpu_mg"] = verify
        return _MULTI_GPU_CACHE[name]
    raise AttributeError(f"module 'pyqcu.torch.solver' has no attribute {name!r}")


__all__ = [
    "Checkerboard",
    "CompactParityLayout",
    "CompactParityOperator",
    "LegacyMultigrid",
    "MultiGpuMultigrid",
    "ParitySchurOperator",
    "QcuStrictAssetBinding",
    "StrictCoarseOperator",
    "StrictMatPCOperator",
    "StrictMultigrid",
    "StrictTransfer",
    "TorchBiCGStabDriver",
    "TorchCGDriver",
    "bistabcg",
    "solve_two_stage",
    "mixed_bistabcg",
    "LegacyCyclePreconditioner",
    "MixedPrecisionVCycle",
    "bistabcg_history",
    "block_bicgstab",
    "ca_gcr",
    "cacg",
    "fgmres",
    "laplacian_eigenpairs",
    "mr",
    "multishift_cg",
    "multishift_cg_true_residuals",
    "tr_lanczos",
    "verify_multi_gpu_mg",
]
