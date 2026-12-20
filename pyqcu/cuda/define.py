"""CUDA/DCU flat-ABI constants.

Mirrors the ``params`` (int32[58]), ``argv`` (real[8]), and ``set_ptrs``
(int64[101]) slot definitions of the C++ headers.  Any change must be made in
``cpp/cuda/qcu/include/define.h`` and ``pyqcu/cuda/qcu/qcu.pyx`` at the same
time; the ABI gate checks symbol names and counts.
"""
import mpi4py.MPI as MPI
import math
from pyqcu import tools
from pyqcu._launcher import launcher_rank, launcher_size
from pyqcu.cann import real_dtype
import torch
from typing import List, Optional
# Do not query MPI at import time: `python -m pyqcu --selftest` imports the
# CUDA layer on machines where MPI may not have been initialized, and
# MPI_Comm_rank before MPI_Init aborts the process.  A launcher-provided
# geometry is read from the standard environment variables in that case.
if MPI.Is_initialized():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
else:
    comm = None
    rank = launcher_rank() or 0
    size = launcher_size() or max(1, rank + 1)
_SET_PTRS_SIZE_ = 101
_SET_PTRS_BOUNDARY_PHASE_ = 100
_LAT_P_ = 2
# Copy from PyQCU/cpp/cuda/qcu/include/define.h
_LAT_X_ = 0
_LAT_Y_ = 1
_LAT_Z_ = 2
_LAT_T_ = 3
_LAT_XYZT_ = 4
_GRID_X_ = 5
_GRID_Y_ = 6
_GRID_Z_ = 7
_GRID_T_ = 8
_PARITY_ = 9
_NODE_RANK_ = 10
_NODE_SIZE_ = 11
_DAGGER_ = 12
_NO_USE_ = 0
_USE_ = 1
_MAX_ITER_ = 13
_DATA_TYPE_ = 14
_LAT_C16_ = 0
_LAT_C32_ = 1
_LAT_C64_ = 2
_LAT_C128_ = 3
_LAT_C256_ = 4
_LAT_R8_ = 5
_LAT_R16_ = 6
_LAT_R32_ = 7
_LAT_R64_ = 8
_LAT_R128_ = 9
_DATA_TYPE_SIZE_ = 10
_SET_INDEX_ = 15
_SET_PLAN_ = 16
_SET_PLAN_N_2_ = -2  # just for laplacian
_SET_PLAN_N_1_ = -1  # just for gauss gauge
_SET_PLAN0_ = 0     # for wilson dslash
_SET_PLAN1_ = 1     # just for bistabcg and cg and the whole dslash for them
_SET_PLAN2_ = 2     # for clover dslash
_MG_NUM_LEVEL_ = 17
_MG_LEVEL_INDEX_ = 18
_MG_LEVEL1_E_ = 19
_MG_LEVEL1_X_ = 20
_MG_LEVEL1_Y_ = 21
_MG_LEVEL1_Z_ = 22
_MG_LEVEL1_T_ = 23
_MG_LEVEL1_MAX_ITER_ = 24
_MG_LEVEL1_DATA_TYPE_ = 25
_MG_LEVEL1_NUM_RESTART_ = 26
_MG_LEVEL2_E_ = 27
_MG_LEVEL2_X_ = 28
_MG_LEVEL2_Y_ = 29
_MG_LEVEL2_Z_ = 30
_MG_LEVEL2_T_ = 31
_MG_LEVEL2_MAX_ITER_ = 32
_MG_LEVEL2_DATA_TYPE_ = 33
_MG_LEVEL2_NUM_RESTART_ = 34
_MG_LEVEL3_E_ = 35
_MG_LEVEL3_X_ = 36
_MG_LEVEL3_Y_ = 37
_MG_LEVEL3_Z_ = 38
_MG_LEVEL3_T_ = 39
_MG_LEVEL3_MAX_ITER_ = 40
_MG_LEVEL3_DATA_TYPE_ = 41
_MG_LEVEL3_NUM_RESTART_ = 42
_MG_LEVEL4_E_ = 43
_MG_LEVEL4_X_ = 44
_MG_LEVEL4_Y_ = 45
_MG_LEVEL4_Z_ = 46
_MG_LEVEL4_T_ = 47
_MG_LEVEL4_MAX_ITER_ = 48
_MG_LEVEL4_DATA_TYPE_ = 49
_MG_LEVEL4_NUM_RESTART_ = 50
_MG_PARAMS_SIZE_ = 8
_VERBOSE_ = 51
_SEED_ = 52
_TEST_IN_CPU_ = 53
_MG_USE_OUTER_MODE_ = 54
_MG_USE_DEFLATE_ = 55
_MG_MU_PRE_ = 56
_MG_USE_INIT_GUESS_ = 57
_SET_PTRS_COARSE_BASE_ = 30
#: Left null vectors (U) for the Petrov-Galerkin restriction R = U^dag.
#: Keep in sync with define.h; P = V stays in _SET_PTRS_COARSE_BASE_.
_SET_PTRS_COARSE_LEFT_BASE_ = 46
_SET_PTRS_STRICT_COARSE_BASE_ = 60
_SET_PTRS_STRICT_STRIDE_ = 4
_SET_PTRS_STRICT_NULL_ = 0
_SET_PTRS_STRICT_RAW_LINKS_ = 1
_SET_PTRS_STRICT_PRECONDITIONED_LINKS_ = 2
_SET_PTRS_STRICT_ONSITE_PAIR_ = 3
_SET_PTRS_STRICT_HIERARCHY_ = 80
# _MG_USE_OUTER_MODE_ is a backwards-compatible mode bit mask.  Keep these values
# synchronized with cpp/cuda/qcu/include/define.h; the params ABI stays 58.
_MG_MODE_FGMRES_ = 1
_MG_MODE_MR_SMOOTHER_ = 2
# Alternative coarse smoothers / outer solver.
_MG_MODE_CHEBYSHEV_ = 4
_MG_MODE_CA_GCR_ = 8  # De facto deprecated (2026-12-09): interface retained for comparison/ablation only;
# not updated in future batches unless explicitly requested by a developer.
# Recursive cycle selection; zero means the historical V-cycle.
_MG_MODE_W_CYCLE_ = 16
_MG_MODE_F_CYCLE_ = 32
_MG_MODE_K_CYCLE_ = 64
_MG_MODE_BICGSTABL_ = 128  # De facto deprecated (2026-12-09): interface retained for comparison/ablation only;
# not updated in future batches unless explicitly requested by a developer.
#: CG outer solver with multigrid preconditioning.  **UNSUPPORTED, fail-closed.**
#: The Clover Schur complement is only gamma5-Hermitian (S^dag = g5 S g5), and
#: ``g5 S`` is Hermitian but INDEFINITE: dense diagonalisation on 2x2x2x4
#: (odd vector 192-dimensional) gives eig(g5 S) in [-1.244, +1.244].  CG needs
#: a positive-definite operator, so <p, A p> changes sign and the recurrence
#: diverges.  ``run_cg_mg`` in lattice_clover_multigrid.h logs the reason and
#: skips the solve; nothing on the Python side may re-enable it.
#:
#: Use _MG_MODE_FGMRES_ (FGMRES) or _MG_MODE_CA_GCR_ instead.  Measured 2x3
#: ablation (8^3x16, c128, stout, t-antiperiodic, atol 1e-9, job 74933732):
#: fine-only -> MG iteration counts are 107 -> 83 for BiCGStab, 326 -> 36 for
#: FGMRES and 82 -> 19 for CA-GCR.  The outer Krylov's recurrence length, not
#: the hierarchy, decides whether MG reduces the iteration count.
#: De facto deprecated (2026-12-09): explicitly selects the old plain-BiCGStab outer
#: solver, kept for ablation only; not updated in future batches unless explicitly
#: requested by a developer.  FGMRES is the default outer solver when this bit is unset.
_MG_MODE_BICGSTAB_ = 512
_MG_MODE_CG_ = 256  # De facto deprecated (2026-12-09): interface retained for comparison/ablation only;
# not updated in future batches unless explicitly requested by a developer.
_MG_MODE_CYCLE_MASK_ = _MG_MODE_W_CYCLE_ | _MG_MODE_F_CYCLE_ | _MG_MODE_K_CYCLE_
#: Post-smoothing count packed into bits 16..23 of ``_MG_USE_OUTER_MODE_``
#: as ``value + 1`` (0 = unset, which lets the backend fall back to its own
#: default or the PYQCU_MG_MU_POST experiment variable).  Packing keeps the
#: int32[58] params ABI unchanged; keep in sync with define.h.
_MG_MODE_MU_POST_SHIFT_ = 16
_MG_MODE_MU_POST_MASK_ = 0xFF


def encode_mu_post(mu_post: int) -> int:
    """Pack a V-cycle post-smoothing count into the outer-mode word."""
    value = int(mu_post)
    if value < 0:
        return 0
    if value >= _MG_MODE_MU_POST_MASK_:
        raise ValueError(f"mu_post={value} does not fit the 8-bit field")
    return (value + 1) << _MG_MODE_MU_POST_SHIFT_
_PARAMS_SIZE_ = 58
_MASS_ = 0
_ATOL_ = 1
_SIGMA_ = 2
_MG_LEVEL1_ATOL_ = 3
_MG_LEVEL2_ATOL_ = 4
_MG_LEVEL3_ATOL_ = 5
_MG_LEVEL4_ATOL_ = 6
_CSW_ = 7
_ARGV_SIZE_ = 8
_LAT_C64_IN_TENSOR_ = torch.Tensor([_LAT_C64_], device=torch.device('cpu'))


def dtype(_data_type_: Optional[torch.Tensor] = _LAT_C64_IN_TENSOR_) -> torch.dtype:
    if _data_type_ == torch.Tensor([_LAT_C16_], device=torch.device('cpu')):
        raise ValueError(f"Unsupported QCU data type: _LAT_C16_ (complex16) at constant {_data_type_.item()}")
    elif _data_type_ == torch.Tensor([_LAT_C32_], device=torch.device('cpu')):
        complex32 = getattr(torch, "complex32", None)
        if complex32 is None:
            raise ValueError(
                "Unsupported QCU data type: _LAT_C32_ on this PyTorch build")
        return complex32
    elif _data_type_ == torch.Tensor([_LAT_C64_], device=torch.device('cpu')):
        return torch.complex64
    elif _data_type_ == torch.Tensor([_LAT_C128_], device=torch.device('cpu')):
        return torch.complex128
    elif _data_type_ == torch.Tensor([_LAT_C256_], device=torch.device('cpu')):
        raise ValueError(f"Unsupported QCU data type: _LAT_C256_ (complex256)")
    elif _data_type_ == torch.Tensor([_LAT_R8_], device=torch.device('cpu')):
        raise ValueError(f"Unsupported QCU data type: _LAT_R8_ (real8)")
    elif _data_type_ == torch.Tensor([_LAT_R16_], device=torch.device('cpu')):
        return torch.float16
    elif _data_type_ == torch.Tensor([_LAT_R32_], device=torch.device('cpu')):
        return torch.float32
    elif _data_type_ == torch.Tensor([_LAT_R64_], device=torch.device('cpu')):
        return torch.float64
    elif _data_type_ == torch.Tensor([_LAT_R128_], device=torch.device('cpu')):
        raise ValueError(f"Unsupported QCU data type: _LAT_R128_ (real128)")
    raise ValueError(f"Unsupported QCU data type constant: {_data_type_.item()}")


def epytd(torch_dtype: Optional[torch.dtype]) -> torch.Tensor:
    for i in range(_DATA_TYPE_SIZE_):
        _data_type_ = torch.Tensor([i], device=torch.device('cpu'))
        # BUGFIX 2026-08-02: dtype() raises for unsupported constants (e.g.
        # _LAT_C16_ at i=0). Skip those during the reverse-mapping search
        # instead of letting the raise abort the whole loop. Otherwise epytd()
        # can never map complex64/128, which blocks the multigrid with_cuda_qcu
        # path (pyqcu/torch/solver/_legacy_multigrid.py::init calls epytd on dtype_list[0]).
        try:
            if dtype(_data_type_=_data_type_) == torch_dtype:
                return _data_type_
        except ValueError:
            continue
    # BUGFIX 2026-07-28: explicit error with torch dtype that failed mapping.
    raise ValueError(f"No QCU data type constant maps to torch dtype: {torch_dtype}")


def lat_shape(params: torch.Tensor) -> List[int]:
    return [int(params[_LAT_X_]), int(params[_LAT_Y_]), int(params[_LAT_Z_]), int(params[_LAT_T_]//_LAT_P_)]


def make_argv(mass: float, *, atol: float = 1.0e-6, sigma: float = 0.1,
              csw: float = 1.0, mg_atol: Optional[List[float]] = None,
              data_type: int = _LAT_C64_) -> torch.Tensor:
    """Build the canonical eight-slot QCU ``argv`` tensor.

    The first seven slots are unchanged from the legacy ABI.  Slot 7 is the
    additive ``csw`` extension and must remain explicit so that ``csw=0`` is a
    valid request rather than being interpreted as a missing value.
    """
    if not math.isfinite(float(mass)):
        raise ValueError("mass must be finite")
    if not math.isfinite(float(atol)) or float(atol) <= 0.0:
        raise ValueError("atol must be finite and positive")
    if not math.isfinite(float(sigma)):
        raise ValueError("sigma must be finite")
    if not math.isfinite(float(csw)):
        raise ValueError("csw must be finite")
    values = [float(mass), float(atol), float(sigma), 0.0, 0.0, 0.0, 0.0,
              float(csw)]
    if mg_atol is not None:
        for index, value in enumerate(mg_atol[:4]):
            values[_MG_LEVEL1_ATOL_ + index] = float(value)
    argv_dtype = real_dtype(
        dtype(torch.tensor([data_type], dtype=torch.int32)))
    return torch.tensor(values, dtype=argv_dtype, device=torch.device("cpu"))


params = torch.Tensor(
    [0]*_PARAMS_SIZE_).to(dtype=torch.int32, device=torch.device('cpu'))
params[_LAT_X_] = 32
params[_LAT_Y_] = 32
params[_LAT_Z_] = 32
params[_LAT_T_] = 32
params[_LAT_XYZT_] = params[_LAT_X_] * \
    params[_LAT_Y_]*params[_LAT_Z_]*params[_LAT_T_]
params[_GRID_X_], params[_GRID_Y_], params[_GRID_Z_], params[
    _GRID_T_] = tools.give_grid_size()
params[_PARITY_] = 0
params[_NODE_RANK_] = rank
params[_NODE_SIZE_] = size
params[_DAGGER_] = 0
params[_MAX_ITER_] = 1000
params[_DATA_TYPE_] = _LAT_C64_
params[_SET_INDEX_] = 0
params[_SET_PLAN_] = 0
params[_VERBOSE_] = 1
params[_SEED_] = 42
params[_TEST_IN_CPU_] = 0
argv = torch.Tensor([0.0]*_ARGV_SIZE_).to(dtype=real_dtype(dtype(params[_DATA_TYPE_])),
                                          device=torch.device('cpu'))
argv[_MASS_] = -3.5  # make kappa=1.0
argv[_ATOL_] = 1e-9
argv[_SIGMA_] = 0.1
argv[_CSW_] = 1.0
set_ptrs = torch.Tensor([0]*_SET_PTRS_SIZE_).to(dtype=torch.int64,
                                                device=torch.device('cpu'))  # maybe more than 10?
