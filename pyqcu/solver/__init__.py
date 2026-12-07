"""Stable public solver facade.

Torch implementations live in :mod:`pyqcu.torch.solver`. Backend-neutral
multigrid and Krylov selectors remain here so all three backends share stable
public entry points.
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
