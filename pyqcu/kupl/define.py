"""Canonical flat-ABI constants shared by the independent KUPL backend."""

from __future__ import annotations

import math
from typing import Any, List, Optional

from mpi4py import MPI
from pyqcu._launcher import launcher_rank, launcher_size
from pyqcu.cann import real_dtype


# Importing this module must not require a live MPI session: the diagnostics
# path imports the KUPL constants look-up helpers on machines where MPI has not
# been initialized (``python -m pyqcu --json`` promises not to initialize it),
# and ``MPI_Comm_rank`` before ``MPI_Init`` aborts the process.  Under a
# launcher the geometry still comes from the standard environment variables.
if MPI.Is_initialized():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
else:
    comm = None
    rank = launcher_rank() or 0
    size = launcher_size() or max(1, rank + 1)

_SET_PTRS_SIZE_ = 101
# G10 mixed hierarchy: the c64 coarse ``LatticeSet<float>`` is referenced by
# its registry key, never by a raw pointer.  KUPL stores the "KUPL" slot token
# in ``set_ptrs[index]`` and resolves the object via ``find_lattice_set``, so
# slots 48/49 carry the c64 set_ptrs/params table addresses and 50/51/52 the
# c64 hop-NN/hop-diagonal/sitting stencils.
_SET_PTRS_COARSE64_SET_PTRS_ = 48
_SET_PTRS_COARSE64_PARAMS_ = 49
_SET_PTRS_COARSE64_HNN_ = 50
_SET_PTRS_COARSE64_HDG_ = 51
_SET_PTRS_COARSE64_SIT_ = 52
_SET_PTRS_BOUNDARY_PHASE_ = 100
_PARAMS_SIZE_ = 58
_ARGV_SIZE_ = 8
_LAT_P_ = 2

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
_MAX_ITER_ = 13
_DATA_TYPE_ = 14
_SET_INDEX_ = 15
_SET_PLAN_ = 16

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
LAT_C64 = _LAT_C64_
LAT_C128 = _LAT_C128_

_SET_PLAN_N_2_ = -2
_SET_PLAN_N_1_ = -1
_SET_PLAN0_ = 0
_SET_PLAN1_ = 1
_SET_PLAN2_ = 2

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
_SET_PTRS_STRICT_COARSE_BASE_ = 60
_SET_PTRS_STRICT_STRIDE_ = 4
_SET_PTRS_STRICT_NULL_ = 0
_SET_PTRS_STRICT_RAW_LINKS_ = 1
_SET_PTRS_STRICT_PRECONDITIONED_LINKS_ = 2
_SET_PTRS_STRICT_ONSITE_PAIR_ = 3
_SET_PTRS_STRICT_HIERARCHY_ = 80
_SET_PTRS_LEGACY_LAYOUT_ = 99
_LEGACY_LAYOUT_FULL_SITE_ = 0
_LEGACY_LAYOUT_ODD_SCHUR_ = 1

# _MG_USE_OUTER_MODE_ (slot 54) is the shared, backwards-compatible outer-solver mode
# mask. The KUPL Legacy-MG accepts the two outer solvers CUDA can select:
#   _MG_MODE_FGMRES_       CUDA's run_fgmres / FGMRES(10) outer solver
#   _MG_MODE_CA_GCR_       CUDA's CA-GCR block outer solver (block size 4)
# plus _MG_MODE_MR_SMOOTHER_, CUDA's MR coarse smoother and KUPL's only one.
# FGMRES and CA-GCR are mutually exclusive, as on CUDA; a word carrying both is
# refused.  Zero selects the backend's default (FGMRES with MR smoothing).
#
# Every other bit names an algorithm KUPL does not implement and is rejected by
# cpp/kupl/qcu/src/lattice_clover_multigrid.cpp (mg_kupl_rejected_mode_bits):
# Chebyshev smoothing, W/F/K cycles, BiCGStabL, and CUDA's CG bit.
# _MG_MODE_CG_ (256) is deliberately absent here: it is not representable as
# "supported" on this backend because CG cannot solve the Clover Schur
# complement (S is only gamma5-Hermitian, eig(gamma5 S) spans -1.244..+1.244).
# Keep these values synchronized with cpp/kupl/qcu/include/kupl/define.h.
_MG_MODE_FGMRES_ = 1
_MG_MODE_MR_SMOOTHER_ = 2
_MG_MODE_CHEBYSHEV_ = 4
_MG_MODE_CA_GCR_ = 8
_MG_MODE_W_CYCLE_ = 16
_MG_MODE_F_CYCLE_ = 32
_MG_MODE_K_CYCLE_ = 64
_MG_MODE_BICGSTABL_ = 128
# The bits a KUPL Legacy-MG call may carry; anything outside this set fails
# closed instead of silently running FGMRES under another algorithm's name.
# The KUPL C++ accepts CA-GCR as a third outer solver (mutually exclusive with
# FGMRES) and the Chebyshev smoother (mutually exclusive with MR); its free
# function mg_kupl_rejected_mode_bits() is the authority.
_MG_MODE_MU_POST_SHIFT_ = 16
_MG_MODE_MU_POST_MASK_ = 0xFF
_MG_KUPL_ACCEPTED_MODE_BITS_ = (
    _MG_MODE_FGMRES_ | _MG_MODE_MR_SMOOTHER_ | _MG_MODE_CHEBYSHEV_
    | _MG_MODE_CA_GCR_ | _MG_MODE_W_CYCLE_ | _MG_MODE_F_CYCLE_
    | _MG_MODE_K_CYCLE_ | _MG_MODE_BICGSTABL_
    | (_MG_MODE_MU_POST_MASK_ << _MG_MODE_MU_POST_SHIFT_))
_MG_MODE_CYCLE_MASK_ = (
    _MG_MODE_W_CYCLE_ | _MG_MODE_F_CYCLE_ | _MG_MODE_K_CYCLE_)

_MASS_ = 0
_ATOL_ = 1
_SIGMA_ = 2
_MG_LEVEL1_ATOL_ = 3
_MG_LEVEL2_ATOL_ = 4
_MG_LEVEL3_ATOL_ = 5
_MG_LEVEL4_ATOL_ = 6
_CSW_ = 7


def _data_type_value(value: Any) -> int:
    return int(value.item()) if hasattr(value, "item") else int(value)


def dtype(_data_type_: Any = _LAT_C64_):
    """Map a QCU dtype constant to the corresponding torch dtype."""
    import torch

    value = _data_type_value(_data_type_)
    mapping = {
        _LAT_C64_: torch.complex64,
        _LAT_C128_: torch.complex128,
        _LAT_R16_: torch.float16,
        _LAT_R32_: torch.float32,
        _LAT_R64_: torch.float64,
    }
    complex32 = getattr(torch, "complex32", None)
    if complex32 is not None:
        mapping[_LAT_C32_] = complex32
    try:
        return mapping[value]
    except KeyError as exc:
        raise ValueError(f"Unsupported QCU data type constant: {value}") from exc


def epytd(torch_dtype: Any):
    """Map a torch dtype to a QCU data-type tensor."""
    import torch

    mapping = {
        torch.complex64: _LAT_C64_,
        torch.complex128: _LAT_C128_,
        torch.float16: _LAT_R16_,
        torch.float32: _LAT_R32_,
        torch.float64: _LAT_R64_,
    }
    try:
        value = mapping[torch_dtype]
    except KeyError as exc:
        raise ValueError(
            f"No QCU data type constant maps to torch dtype: {torch_dtype}"
        ) from exc
    return torch.tensor([value], dtype=torch.int32, device="cpu")


def lat_shape(params: Any) -> List[int]:
    return [
        int(params[_LAT_X_]), int(params[_LAT_Y_]),
        int(params[_LAT_Z_]), int(params[_LAT_T_] // _LAT_P_),
    ]


def make_argv(mass: float, *, atol: float = 1.0e-6, sigma: float = 0.1,
              csw: float = 1.0, mg_atol: Optional[List[float]] = None,
              data_type: int = _LAT_C64_, array_module: str = "torch"):
    """Build the canonical eight-slot QCU ``argv`` tensor."""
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
    if array_module == "numpy":
        import numpy as np

        numpy_dtype = np.float32 if int(data_type) == _LAT_C64_ else np.float64
        return np.asarray(values, dtype=numpy_dtype)
    if array_module != "torch":
        raise ValueError("array_module must be 'torch' or 'numpy'")
    import torch

    argv_dtype = real_dtype(dtype(data_type))
    return torch.tensor(values, dtype=argv_dtype, device="cpu")


__all__ = [name for name in globals() if name.startswith("_") or name in {
    "LAT_C64", "LAT_C128", "comm", "dtype", "epytd", "lat_shape",
    "real_dtype",
    "make_argv", "rank", "size",
}]
