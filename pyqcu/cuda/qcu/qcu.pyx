from qcu_api cimport applyInitQcu as _c_applyInitQcu, applyEndQcu as _c_applyEndQcu, testWilsonDslashQcu as _c_testWilsonDslashQcu, applyWilsonDslashQcu as _c_applyWilsonDslashQcu, testCloverDslashQcu as _c_testCloverDslashQcu, applyCloverDslashQcu as _c_applyCloverDslashQcu, applyWilsonBistabCgQcu as _c_applyWilsonBistabCgQcu, applyWilsonBistabCgDslashQcu as _c_applyWilsonBistabCgDslashQcu, applyWilsonCgQcu as _c_applyWilsonCgQcu, applyWilsonCgDslashQcu as _c_applyWilsonCgDslashQcu, applyLaplacianQcu as _c_applyLaplacianQcu, applyCloverQcu as _c_applyCloverQcu, applyCloversQcu as _c_applyCloversQcu, applyDslashQcu as _c_applyDslashQcu, applyGaussGaugeQcu as _c_applyGaussGaugeQcu, applyCloverBistabCgQcu as _c_applyCloverBistabCgQcu, applyCloverBistabCgMultiRhsQcu as _c_applyCloverBistabCgMultiRhsQcu, getCloverBistabCgIterationsQcu as _c_getCloverBistabCgIterationsQcu, applyCloverBistabCgDslashQcu as _c_applyCloverBistabCgDslashQcu, applyMultigridRestrictQcu as _c_applyMultigridRestrictQcu, applyMultigridProLongQcu as _c_applyMultigridProLongQcu, applyMultigridCoarseDslashQcu as _c_applyMultigridCoarseDslashQcu, applyMultigridCoarseDslashWideQcu as _c_applyMultigridCoarseDslashWideQcu, applyCloverMultigridQcu as _c_applyCloverMultigridQcu, applyCloverMultigridPreconditionerInitQcu as _c_applyCloverMultigridPreconditionerInitQcu, applyCloverMultigridPreconditionerQcu as _c_applyCloverMultigridPreconditionerQcu, applyCloverMultigridPreconditionerEndQcu as _c_applyCloverMultigridPreconditionerEndQcu, applyCloverMultigridGroupSolveQcu as _c_applyCloverMultigridGroupSolveQcu, applyCloverMultigridMultiRhsQcu as _c_applyCloverMultigridMultiRhsQcu, verifyCloverMultigridQcu as _c_verifyCloverMultigridQcu, applyCloverDiracQcu as _c_applyCloverDiracQcu, applyMultigridPhysicalProlongQcu as _c_applyMultigridPhysicalProlongQcu, applyMultigridPhysicalRestrictQcu as _c_applyMultigridPhysicalRestrictQcu, applyMultigridACoarseSolveQcu as _c_applyMultigridACoarseSolveQcu
from qcu_api cimport applyMultigridStrictCoarseQcu as _c_applyMultigridStrictCoarseQcu, applyMultigridStrictMatPCQcu as _c_applyMultigridStrictMatPCQcu, applyMultigridStrictFineMatPCQcu as _c_applyMultigridStrictFineMatPCQcu, applyMultigridStrictPrepareQcu as _c_applyMultigridStrictPrepareQcu, applyMultigridStrictReconstructQcu as _c_applyMultigridStrictReconstructQcu, applyMultigridStrictRestrictQcu as _c_applyMultigridStrictRestrictQcu, applyMultigridStrictProLongQcu as _c_applyMultigridStrictProLongQcu, applyMultigridStrictVCycleQcu as _c_applyMultigridStrictVCycleQcu, applyMultigridStrictInitQcu as _c_applyMultigridStrictInitQcu, applyMultigridStrictEndQcu as _c_applyMultigridStrictEndQcu, applyMultigridStrictFgmresQcu as _c_applyMultigridStrictFgmresQcu
from qcu_api cimport applyCloverBistabCgPrepareQcu as _c_applyCloverBistabCgPrepareQcu, applyCloverBistabCgReconstructQcu as _c_applyCloverBistabCgReconstructQcu
from qcu_api cimport applyMultigridLocalOrthogonalizeQcu as _c_applyMultigridLocalOrthogonalizeQcu
from qcu_api cimport applyMultigridBuildNullVectorsQcu as _c_applyMultigridBuildNullVectorsQcu
from qcu_api cimport applyMultigridBuildStencilLocalQcu as _c_applyMultigridBuildStencilLocalQcu
from qcu_api cimport applyMultigridBuildTransitionStencilQcu as _c_applyMultigridBuildTransitionStencilQcu
from qcu_api cimport applyStoutSmearQcu as _c_applyStoutSmearQcu
import math
import torch
import pyqcu.cuda.define as define


cdef long long _contiguous_pointer(object tensor, object name):
    """Reject implicit copies so native writes never target a temporary."""
    cdef bint is_control
    cdef object expected_device
    if not tensor.is_contiguous():
        raise ValueError(f"QCU {name} must be contiguous")
    is_control = name in ("set_ptrs", "params", "argv")
    expected_device = "cpu" if is_control else "cuda"
    if tensor.device.type != expected_device:
        raise ValueError(f"QCU {name} must be a {expected_device} tensor")
    if name == "set_ptrs" and tensor.dtype != torch.int64:
        raise TypeError("QCU set_ptrs must have dtype torch.int64")
    if name == "set_ptrs" and tensor.numel() != define._SET_PTRS_SIZE_:
        raise ValueError(f"QCU set_ptrs must have {define._SET_PTRS_SIZE_} elements")
    if name == "params" and tensor.dtype != torch.int32:
        raise TypeError("QCU params must have dtype torch.int32")
    if name == "params" and tensor.numel() != define._PARAMS_SIZE_:
        raise ValueError(f"QCU params must have {define._PARAMS_SIZE_} elements")
    if name == "argv" and tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError("QCU argv must have real float32/float64 dtype")
    if name == "argv" and tensor.numel() != define._ARGV_SIZE_:
        raise ValueError(f"QCU argv must have {define._ARGV_SIZE_} elements")
    if not is_control and tensor.dtype not in (torch.complex64, torch.complex128):
        raise TypeError(f"QCU {name} must have complex64/complex128 dtype")
    return tensor.data_ptr()


cdef int _set_index(object params):
    """Return params[_SET_INDEX_] after proving it addresses set_ptrs[int64;101].

    applyInitQcu/applyEndQcu in the native CUDA backend index
    ``static_cast<long long*>(set_ptrs)[params[_SET_INDEX_]]`` without any
    bounds check (cpp/cuda/qcu/src/apply_init.cu, apply_end.cu), so an
    out-of-range cursor is an unchecked out-of-bounds write.  The ABI slot
    table is int64[101]; reject anything else here, before the pointer crosses
    into C++.  Slots >= _SET_PTRS_COARSE_BASE_ stay legal for the ordinary
    lifecycle because this module keeps enforcing only the table bound that the
    CUDA backend itself relies on.
    """
    cdef int index
    if params.numel() != define._PARAMS_SIZE_:
        raise ValueError(f"QCU params must have {define._PARAMS_SIZE_} elements")
    if params.dtype != torch.int32:
        raise TypeError("QCU params must have dtype torch.int32")
    index = int(params[define._SET_INDEX_].item())
    if index < 0 or index >= define._SET_PTRS_SIZE_:
        raise IndexError(
            f"QCU params[{define._SET_INDEX_}] = {index} is outside "
            f"set_ptrs[0,{define._SET_PTRS_SIZE_})")
    return index


# CUDA production topology: one Python process = one MPI rank = one GPU/DCU/GPGPU.
# Single-process multithreaded multi-GPU execution is enabled only explicitly by
# the test-only MultiGpuMultigrid.
#
# One-thread-per-GPU convention used by the test driver:
#   * All bridge functions validate and extract contiguous tensor pointers in the
#     GIL section, then release the GIL with ``with nogil`` to call the C++ backend
#     -- threads can genuinely enter libqcu.so in parallel, each running on its own
#     bound CUDA device.
#   * All pointers are declared as function-local cdef variables (stack variables,
#     thread-safe); module-level shared cdef variables are no longer used (they
#     previously relied on GIL serialization; see the 2026-07-28 note).
#   * The test driver must guarantee independent per-thread params/argv/set_ptrs
#     copies and device binding (see pyqcu/cuda/_multi_gpu.py,
#     pyqcu/cuda/_schur_op.py).  ``nogil`` remains a general bridge invariant and
#     does not imply that production programs should create multi-GPU workers.
def applyInitQcu(_set_ptrs, _params, _argv):
    cdef long long set_ptrs, params, argv
    if _set_ptrs.numel() != define._SET_PTRS_SIZE_:
        raise ValueError(f"set_ptrs must have {define._SET_PTRS_SIZE_} elements")
    if _params.numel() != define._PARAMS_SIZE_:
        raise ValueError(f"params must have {define._PARAMS_SIZE_} elements")
    if _argv.numel() != define._ARGV_SIZE_:
        raise ValueError(f"argv must have {define._ARGV_SIZE_} elements")
    if _set_ptrs.dtype != torch.int64 or _params.dtype != torch.int32:
        raise TypeError("set_ptrs must be int64 and params must be int32")
    if (_set_ptrs.device.type != "cpu" or _params.device.type != "cpu"
            or _argv.device.type != "cpu"):
        raise ValueError("QCU set_ptrs, params and argv must be CPU tensors")
    if not (_set_ptrs.is_contiguous() and _params.is_contiguous()
            and _argv.is_contiguous()):
        raise ValueError("QCU set_ptrs, params and argv must be contiguous")
    cdef int data_type = int(_params[define._DATA_TYPE_].item())
    cdef object expected_dtype
    if data_type == define._LAT_C64_:
        expected_dtype = torch.float32
    elif data_type == define._LAT_C128_:
        expected_dtype = torch.float64
    else:
        raise ValueError(f"unsupported QCU data type: {data_type}")
    if _argv.dtype != expected_dtype:
        raise TypeError(
            f"argv dtype {_argv.dtype} does not match QCU data type {data_type}")
    cdef double mass = float(_argv[define._MASS_].item())
    cdef double atol = float(_argv[define._ATOL_].item())
    cdef double csw = float(_argv[define._CSW_].item())
    if not math.isfinite(mass) or 2.0 * mass + 8.0 == 0.0:
        raise ValueError("mass must be finite and must not make kappa infinite")
    if not math.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol must be finite and positive")
    if not math.isfinite(csw):
        raise ValueError("csw must be finite")
    _set_index(_params)
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    argv = _contiguous_pointer(_argv, "argv")
    with nogil:
        _c_applyInitQcu(set_ptrs, params, argv)
def applyEndQcu(_set_ptrs, _params):
    cdef long long set_ptrs, params
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    _set_index(_params)
    with nogil:
        _c_applyEndQcu(set_ptrs, params)
def testWilsonDslashQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_testWilsonDslashQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyWilsonDslashQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyWilsonDslashQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def testCloverDslashQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_testCloverDslashQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyCloverDslashQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloverDslashQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyWilsonBistabCgQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyWilsonBistabCgQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyWilsonBistabCgDslashQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyWilsonBistabCgDslashQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyWilsonCgQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyWilsonCgQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyWilsonCgDslashQcu(_fermion_out, _fermion_in, _gauge, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyWilsonCgDslashQcu(fermion_out, fermion_in, gauge, set_ptrs, params)
def applyLaplacianQcu(_laplacian_out, _laplacian_in, _gauge, _set_ptrs, _params):
    cdef long long laplacian_out, laplacian_in, gauge, set_ptrs, params
    laplacian_out = _contiguous_pointer(_laplacian_out, "laplacian_out")
    laplacian_in = _contiguous_pointer(_laplacian_in, "laplacian_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyLaplacianQcu(laplacian_out, laplacian_in, gauge, set_ptrs, params)
def applyStoutSmearQcu(_gauge_out, _gauge_in, _set_ptrs, _params, nstep,
                       rho, dir_ignore, staple_convention="quda"):
    """Apply ``nstep`` stout steps to a parity-compressed CUDA gauge field.

    ``_gauge_out``/``_gauge_in`` use the canonical CUDA layout
    ``[2, 3, 3, 4, X, Y, Z, T/2]`` and must not alias.  ``dir_ignore`` follows
    QUDA and :func:`pyqcu.torch.smear.stout_smear`: 0..3 ignore that direction
    (3D mode, the ignored link is copied through unchanged), anything else is
    4D.  ``rho``/``nstep`` are scalar ABI arguments, not ``params``/``argv``
    slots, because both are fully allocated.

    ``staple_convention`` mirrors :func:`pyqcu.torch.smear.stout_smear`:
    ``"quda"`` (default) uses ``U_nu(x+mu)^dagger`` as the forward factor and is
    gauge covariant; ``"legacy"`` uses ``conj(U_nu(x+mu))``, the historical
    behaviour, which is not.

    Multi-rank is not supported yet: the entry point raises when the process
    grid is not 1x1x1x1.
    """
    if staple_convention not in ("quda", "legacy"):
        raise ValueError(
            "staple_convention must be 'quda' or 'legacy', got "
            f"{staple_convention!r}")
    cdef long long gauge_out, gauge_in, set_ptrs, params
    cdef int nstep_c = int(nstep)
    cdef double rho_c = float(rho)
    cdef int dir_ignore_c = int(dir_ignore)
    cdef int convention_c = 0 if staple_convention == "quda" else 1
    if nstep_c < 0:
        raise ValueError("QCU stout smearing requires nstep >= 0")
    gauge_out = _contiguous_pointer(_gauge_out, "gauge_out")
    gauge_in = _contiguous_pointer(_gauge_in, "gauge_in")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyStoutSmearQcu(gauge_out, gauge_in, set_ptrs, params, nstep_c,
                              rho_c, dir_ignore_c, convention_c)
def applyCloverQcu(_clover, _gauge, _set_ptrs, _params):
    cdef long long clover, gauge, set_ptrs, params
    clover = _contiguous_pointer(_clover, "clover")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloverQcu(clover, gauge, set_ptrs, params)
def applyCloversQcu(_clover, _clover_inv, _gauge, _set_ptrs, _params):
    cdef long long clover, clover_inv, gauge, set_ptrs, params
    clover = _contiguous_pointer(_clover, "clover")
    clover_inv = _contiguous_pointer(_clover_inv, "clover_inv")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloversQcu(clover, clover_inv, gauge, set_ptrs, params)
def applyDslashQcu(_fermion_out, _fermion_in, _gauge, _clover, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, clover, gauge, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    clover = _contiguous_pointer(_clover, "clover")
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyDslashQcu(fermion_out, fermion_in, gauge, clover, set_ptrs, params)
def applyGaussGaugeQcu(_gauge, _set_ptrs, _params):
    cdef long long gauge, set_ptrs, params
    gauge = _contiguous_pointer(_gauge, "gauge")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyGaussGaugeQcu(gauge, set_ptrs, params)
def applyCloverBistabCgQcu(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloverBistabCgQcu(fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params)

def applyCloverBistabCgMultiRhsQcu(
        _fermion_out_batch, _fermion_in_batch, _iterations_out,
        _relative_out, _gauge, _clover_ee, _clover_oo, _clover_ee_inv,
        _clover_oo_inv, _set_ptrs, _params, n_rhs, rhs_tile):
    """Fused multi-RHS standalone Clover BiCGStab solve (CUDA c128).

    ``_fermion_in_batch`` / ``_fermion_out_batch`` are CUDA tensors in the
    planar compact [parity0 block][parity1 block] layout, each block holding
    ``n_rhs`` contiguous parity vectors.  ``_iterations_out`` (CPU int32) and
    ``_relative_out`` (CPU float64) each have ``n_rhs`` elements and receive
    per-RHS iteration counts and full-operator relative residuals.
    """
    cdef long long fermion_out, fermion_in, iterations_ptr, relative_ptr
    cdef long long gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv
    cdef long long set_ptrs, params
    cdef int status
    cdef int n_rhs_c = int(n_rhs)
    cdef int rhs_tile_c = int(rhs_tile)
    fermion_out = _contiguous_pointer(_fermion_out_batch, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in_batch, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    if not _iterations_out.is_contiguous() or _iterations_out.device.type != "cpu":
        raise ValueError("iterations_out must be a contiguous CPU tensor")
    if str(_iterations_out.dtype) != "torch.int32":
        raise TypeError("iterations_out must be torch.int32")
    if not _relative_out.is_contiguous() or _relative_out.device.type != "cpu":
        raise ValueError("relative_out must be a contiguous CPU tensor")
    if str(_relative_out.dtype) != "torch.float64":
        raise TypeError("relative_out must be torch.float64")
    iterations_ptr = int(_iterations_out.data_ptr())
    relative_ptr = int(_relative_out.data_ptr())
    with nogil:
        status = _c_applyCloverBistabCgMultiRhsQcu(
            fermion_out, fermion_in, iterations_ptr, relative_ptr, gauge,
            clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs,
            params, n_rhs_c, rhs_tile_c)
    return status


def getCloverBistabCgIterationsQcu(_set_ptrs, _params):
    cdef long long set_ptrs, params
    cdef int iterations
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        iterations = _c_getCloverBistabCgIterationsQcu(set_ptrs, params)
    return iterations

def applyCloverBistabCgDslashQcu(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloverBistabCgDslashQcu(fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params)
def applyCloverDiracQcu(_fermion_out, _fermion_in, _gauge, _clover_ee,
                        _clover_oo, _clover_ee_inv, _clover_oo_inv,
                        _set_ptrs, _params):
    """Full-site Clover-Dirac matvec ``out = A in`` (no solve, no Schur)."""
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo
    cdef long long clover_ee_inv, clover_oo_inv, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloverDiracQcu(fermion_out, fermion_in, gauge, clover_ee,
                               clover_oo, clover_ee_inv, clover_oo_inv,
                               set_ptrs, params)


def applyMultigridPhysicalProlongQcu(_fine_out, _coarse_in, _null_vectors,
                                     _set_ptrs, _params, int E, int e,
                                     int Xf, int Yf, int Zf, int Tf,
                                     int Xc, int Yc, int Zc, int Tc):
    """Physical-coordinate prolong for the full-operator (A) MG."""
    cdef long long fine_out, coarse_in, null_vectors, set_ptrs, params
    fine_out = _contiguous_pointer(_fine_out, "fine_out")
    coarse_in = _contiguous_pointer(_coarse_in, "coarse_in")
    null_vectors = _contiguous_pointer(_null_vectors, "null_vectors")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyMultigridPhysicalProlongQcu(
            fine_out, coarse_in, null_vectors, set_ptrs, params, E, e,
            Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc)


def applyMultigridPhysicalRestrictQcu(_coarse_out, _fine_in, _null_vectors,
                                      _set_ptrs, _params, int E, int e,
                                      int Xf, int Yf, int Zf, int Tf,
                                      int Xc, int Yc, int Zc, int Tc):
    """Physical-coordinate restrict for the full-operator (A) MG."""
    cdef long long coarse_out, fine_in, null_vectors, set_ptrs, params
    coarse_out = _contiguous_pointer(_coarse_out, "coarse_out")
    fine_in = _contiguous_pointer(_fine_in, "fine_in")
    null_vectors = _contiguous_pointer(_null_vectors, "null_vectors")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyMultigridPhysicalRestrictQcu(
            coarse_out, fine_in, null_vectors, set_ptrs, params, E, e,
            Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc)


def applyMultigridACoarseSolveQcu(_x_out, _b_in, _sitting, _hop_nn,
                                 _hop_diag, _set_ptrs, _params,
                                 int max_iter=100, double tol=1.0e-6):
    """Coarse-grid BiCGStab for the full-operator (A) MG (returns iterations)."""
    cdef long long x_out, b_in, sitting, hop_nn, hop_diag, set_ptrs, params
    cdef int iters
    x_out = _contiguous_pointer(_x_out, "x_out")
    b_in = _contiguous_pointer(_b_in, "b_in")
    sitting = _contiguous_pointer(_sitting, "sitting")
    hop_nn = _contiguous_pointer(_hop_nn, "hop_nn")
    if _hop_diag is None:
        # The A basis is single-hop: skip the (zero) diagonal block entirely.
        hop_diag = 0
    else:
        hop_diag = _contiguous_pointer(_hop_diag, "hop_diag")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        iters = _c_applyMultigridACoarseSolveQcu(
            x_out, b_in, sitting, hop_nn, hop_diag, set_ptrs, params,
            max_iter, tol)
    return iters


def applyCloverBistabCgPrepareQcu(_compact_rhs, _full_rhs, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    """Prepare the odd symmetric-Schur rhs from a parity-split full rhs."""
    cdef long long compact_rhs, full_rhs, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    cdef int status
    if int(_compact_rhs.numel()) * 2 != int(_full_rhs.numel()):
        raise ValueError("compact Schur rhs must contain half of full_rhs")
    if not all(value.is_contiguous() for value in
               (_compact_rhs, _full_rhs, _gauge, _clover_ee, _clover_oo,
                _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params)):
        raise ValueError("Clover Schur prepare tensors must be contiguous")
    compact_rhs = _contiguous_pointer(_compact_rhs, "compact_rhs")
    full_rhs = _contiguous_pointer(_full_rhs, "full_rhs")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyCloverBistabCgPrepareQcu(
            compact_rhs, full_rhs, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, set_ptrs, params)
    if status != 0:
        raise RuntimeError("applyCloverBistabCgPrepareQcu failed")
def applyCloverBistabCgReconstructQcu(_full_out, _full_rhs, _target_odd, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    """Reconstruct the even field from an odd Schur solution."""
    cdef long long full_out, full_rhs, target_odd, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    cdef int status
    if tuple(_full_out.shape) != tuple(_full_rhs.shape):
        raise ValueError("Clover reconstruct full fields must share shape")
    if int(_target_odd.numel()) * 2 != int(_full_rhs.numel()):
        raise ValueError("target_odd must contain half of full_rhs")
    if not all(value.is_contiguous() for value in
               (_full_out, _full_rhs, _target_odd, _gauge, _clover_ee,
                _clover_oo, _clover_ee_inv, _clover_oo_inv,
                _set_ptrs, _params)):
        raise ValueError("Clover reconstruct tensors must be contiguous")
    full_out = _contiguous_pointer(_full_out, "full_out")
    full_rhs = _contiguous_pointer(_full_rhs, "full_rhs")
    target_odd = _contiguous_pointer(_target_odd, "target_odd")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyCloverBistabCgReconstructQcu(
            full_out, full_rhs, target_odd, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, set_ptrs, params)
    if status != 0:
        raise RuntimeError("applyCloverBistabCgReconstructQcu failed")
def applyMultigridRestrictQcu(_coarse_out, _fine_in, _null_vecs, _set_ptrs, _params):
    cdef long long coarse_out, fine_in, null_vecs, set_ptrs, params
    coarse_out = _contiguous_pointer(_coarse_out, "coarse_out")
    fine_in = _contiguous_pointer(_fine_in, "fine_in")
    null_vecs = _contiguous_pointer(_null_vecs, "null_vecs")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyMultigridRestrictQcu(coarse_out, fine_in, null_vecs, set_ptrs, params)
def applyMultigridProLongQcu(_fine_out, _coarse_in, _null_vecs, _set_ptrs, _params):
    cdef long long fine_out, coarse_in, null_vecs, set_ptrs, params
    fine_out = _contiguous_pointer(_fine_out, "fine_out")
    coarse_in = _contiguous_pointer(_coarse_in, "coarse_in")
    null_vecs = _contiguous_pointer(_null_vecs, "null_vecs")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyMultigridProLongQcu(fine_out, coarse_in, null_vecs, set_ptrs, params)
def applyMultigridCoarseDslashQcu(_fermion_out, _fermion_in, _hopping, _sitting, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, hopping, sitting, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    hopping = _contiguous_pointer(_hopping, "hopping")
    sitting = _contiguous_pointer(_sitting, "sitting")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyMultigridCoarseDslashQcu(fermion_out, fermion_in, hopping, sitting, set_ptrs, params)
def applyMultigridCoarseDslashWideQcu(_fermion_out, _fermion_in, _sitting, _hop_nn, _hop_diag, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, sitting, hop_nn, hop_diag, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    sitting = _contiguous_pointer(_sitting, "sitting")
    hop_nn = _contiguous_pointer(_hop_nn, "hop_nn")
    hop_diag = _contiguous_pointer(_hop_diag, "hop_diag")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyMultigridCoarseDslashWideQcu(fermion_out, fermion_in, sitting, hop_nn, hop_diag, set_ptrs, params)
def applyMultigridLocalOrthogonalizeQcu(_flat_in, _blocked_out, int E, int e,
                                        int Xf, int Yf, int Zf, int Tf,
                                        int Xc, int Yc, int Zc, int Tc,
                                        int data_type):
    """Orthonormalize each coarse-site null-vector block with CGS2 on CUDA."""
    cdef long long flat_in, blocked_out
    cdef int status
    if tuple(_flat_in.shape) != (E, e, Xf, Yf, Zf, Tf):
        raise ValueError("flat null-vector shape does not match geometry")
    if _flat_in.numel() != _blocked_out.numel():
        raise ValueError("flat input and blocked output sizes differ")
    if min(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc) <= 0:
        raise ValueError("null-vector orthogonalization dimensions must be positive")
    flat_in = _contiguous_pointer(_flat_in, "flat_in")
    blocked_out = _contiguous_pointer(_blocked_out, "blocked_out")
    with nogil:
        status = _c_applyMultigridLocalOrthogonalizeQcu(
            flat_in, blocked_out, E, e, Xf, Yf, Zf, Tf,
            Xc, Yc, Zc, Tc, data_type)
    if status != 0:
        raise RuntimeError(
            f"applyMultigridLocalOrthogonalizeQcu failed with status {status}")


def applyMultigridBuildNullVectorsQcu(
        _blocked_out, _gauge, _clover_even, _clover_odd,
        _clover_even_inv, _clover_odd_inv, _set_ptrs, _params, int E, int e,
        int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
        int nv_iters=1, unsigned long long seed=42, double nv_tol=1.0e-2):
    """Build and locally orthonormalize near-null vectors in CUDA C++."""
    cdef long long blocked_out, gauge, clover_even, clover_odd
    cdef long long clover_even_inv, clover_odd_inv, set_ptrs, params
    cdef int status
    blocked_out = _contiguous_pointer(_blocked_out, "blocked_out")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_even = _contiguous_pointer(_clover_even, "clover_even")
    clover_odd = _contiguous_pointer(_clover_odd, "clover_odd")
    clover_even_inv = _contiguous_pointer(_clover_even_inv, "clover_even_inv")
    clover_odd_inv = _contiguous_pointer(_clover_odd_inv, "clover_odd_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    if E <= 0 or e <= 0 or min(Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc) <= 0:
        raise ValueError("null-vector dimensions must be positive")
    if Xf % Xc or Yf % Yc or Zf % Zc or Tf % Tc:
        raise ValueError("fine null-vector geometry must be block-divisible")
    if nv_iters < 0 or nv_tol <= 0.0:
        raise ValueError("null-vector iteration controls are invalid")
    with nogil:
        status = _c_applyMultigridBuildNullVectorsQcu(
            blocked_out, gauge, clover_even, clover_odd, clover_even_inv,
            clover_odd_inv, set_ptrs, params, E, e, Xf, Yf, Zf, Tf,
            Xc, Yc, Zc, Tc, nv_iters, seed, nv_tol)
    if status != 0:
        raise RuntimeError(
            f"applyMultigridBuildNullVectorsQcu failed with status {status}")
    return status


def applyMultigridBuildTransitionStencilQcu(
        _sitting, _hop_nn, _hop_diag, _null_vectors,
        _parent_sitting, _parent_hop_nn, _parent_hop_diag,
        _set_ptrs, _params, int E, int e, int Xf, int Yf, int Zf, int Tf,
        int Xc, int Yc, int Zc, int Tc, int batch_size=8):
    """Build one transition's 33-tensor stencil in CUDA C++ (2026-12-13).

    The "fine" field of a transition is the parent root's coarse field with
    ``e == E_parent`` components, so this entry takes the parent's stencil
    (sitting/hop_nn/hop_diag) instead of a gauge.  ``_null_vectors`` is the
    child basis in the blocked layout ``[E_child, E_parent, Xc, bx, ...]``.
    """
    cdef long long sitting, hop_nn, hop_diag, null_vectors
    cdef long long parent_sitting, parent_hop_nn, parent_hop_diag
    cdef long long set_ptrs, params
    cdef int status
    expected_sit = (E, E, Xc, Yc, Zc, Tc)
    if tuple(_sitting.shape) != expected_sit:
        raise ValueError("transition sitting shape does not match geometry")
    if tuple(_hop_nn.shape) != (2, 4, *expected_sit):
        raise ValueError("transition nearest stencil shape does not match")
    if tuple(_hop_diag.shape) != (2, 2, 6, *expected_sit):
        raise ValueError("transition diagonal stencil shape does not match")
    expected_null = (
        E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc, Tf // Tc)
    if tuple(_null_vectors.shape) != expected_null:
        raise ValueError("transition null-vector shape does not match")
    expected_parent = (e, e, Xf, Yf, Zf, Tf)
    if tuple(_parent_sitting.shape) != expected_parent:
        raise ValueError("parent sitting shape does not match")
    if tuple(_parent_hop_nn.shape) != (2, 4, *expected_parent):
        raise ValueError("parent nearest stencil shape does not match")
    if tuple(_parent_hop_diag.shape) != (2, 2, 6, *expected_parent):
        raise ValueError("parent diagonal stencil shape does not match")
    if min(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size) <= 0:
        raise ValueError("transition stencil dimensions must be positive")
    if Xf % Xc or Yf % Yc or Zf % Zc or Tf % Tc:
        raise ValueError("transition geometry must be block-divisible")
    sitting = _contiguous_pointer(_sitting, "sitting")
    hop_nn = _contiguous_pointer(_hop_nn, "hop_nn")
    hop_diag = _contiguous_pointer(_hop_diag, "hop_diag")
    null_vectors = _contiguous_pointer(_null_vectors, "null_vectors")
    parent_sitting = _contiguous_pointer(_parent_sitting, "parent_sitting")
    parent_hop_nn = _contiguous_pointer(_parent_hop_nn, "parent_hop_nn")
    parent_hop_diag = _contiguous_pointer(_parent_hop_diag, "parent_hop_diag")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridBuildTransitionStencilQcu(
            sitting, hop_nn, hop_diag, null_vectors, parent_sitting,
            parent_hop_nn, parent_hop_diag, set_ptrs, params,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size)
    if status != 0:
        raise RuntimeError(
            f"applyMultigridBuildTransitionStencilQcu failed with status {status}")
    return status
def applyMultigridBuildStencilLocalQcu(
        _sitting, _hop_nn, _hop_diag, _null_vectors, _gauge,
        _clover_even, _clover_odd, _clover_even_inv, _clover_odd_inv,
        _set_ptrs, _params, int E, int e, int Xf, int Yf, int Zf, int Tf,
        int Xc, int Yc, int Zc, int Tc, int window=8, int batch_size=8,
        _null_vectors_left=None):
    """Build the Legacy 33-tensor Galerkin stencil in CUDA C++.

    When ``_null_vectors_left`` is given, the restriction side of the Galerkin
    block uses it (A_c = U^dag S V, Petrov-Galerkin).  Otherwise the historical
    V^dag S V is built.
    """
    cdef long long sitting, hop_nn, hop_diag, null_vectors, gauge
    cdef long long clover_even, clover_odd, clover_even_inv, clover_odd_inv
    cdef long long set_ptrs, params, null_vectors_left
    cdef int status
    expected_sit = (E, E, Xc, Yc, Zc, Tc)
    if tuple(_sitting.shape) != expected_sit:
        raise ValueError("sitting stencil shape does not match geometry")
    if tuple(_hop_nn.shape) != (2, 4, *expected_sit):
        raise ValueError("nearest stencil shape does not match geometry")
    if tuple(_hop_diag.shape) != (2, 2, 6, *expected_sit):
        raise ValueError("diagonal stencil shape does not match geometry")
    expected_null = (
        E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc, Tf // Tc)
    if tuple(_null_vectors.shape) != expected_null:
        raise ValueError("null-vector stencil shape does not match geometry")
    if _null_vectors_left is not None:
        if tuple(_null_vectors_left.shape) != expected_null:
            raise ValueError(
                "left null-vector stencil shape does not match geometry")
    if min(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window, batch_size) <= 0:
        raise ValueError("stencil dimensions must be positive")
    if Xf % Xc or Yf % Yc or Zf % Zc or Tf % Tc:
        raise ValueError("fine stencil geometry must be block-divisible")
    sitting = _contiguous_pointer(_sitting, "sitting")
    hop_nn = _contiguous_pointer(_hop_nn, "hop_nn")
    hop_diag = _contiguous_pointer(_hop_diag, "hop_diag")
    null_vectors = _contiguous_pointer(_null_vectors, "null_vectors")
    null_vectors_left = (
        0 if _null_vectors_left is None
        else _contiguous_pointer(_null_vectors_left, "null_vectors_left"))
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_even = _contiguous_pointer(_clover_even, "clover_even")
    clover_odd = _contiguous_pointer(_clover_odd, "clover_odd")
    clover_even_inv = _contiguous_pointer(_clover_even_inv, "clover_even_inv")
    clover_odd_inv = _contiguous_pointer(_clover_odd_inv, "clover_odd_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridBuildStencilLocalQcu(
            sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even,
            clover_odd, clover_even_inv, clover_odd_inv, set_ptrs, params,
            E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window, batch_size,
            null_vectors_left)
    if status != 0:
        raise RuntimeError(
            f"applyMultigridBuildStencilLocalQcu failed with status {status}")
    return status
def applyMultigridStrictCoarseQcu(_fermion_out, _fermion_in, _links, _onsite_pair, _set_ptrs, _params, int onsite_index=-1):
    """Apply strict multigrid ``Y``/``Yhat`` links on a full coarse field."""
    cdef long long fermion_out, fermion_in, links, onsite_pair, set_ptrs, params
    cdef int E, X, Y, Z, T, status
    if _fermion_in.ndim != 5 or tuple(_fermion_out.shape) != tuple(_fermion_in.shape):
        raise ValueError("strict coarse fields must share shape [E,X,Y,Z,T]")
    E, X, Y, Z, T = [int(value) for value in _fermion_in.shape]
    if tuple(_links.shape) != (2, 4, E, E, X, Y, Z, T):
        raise ValueError("strict links must have shape [2,4,E,E,X,Y,Z,T]")
    if tuple(_onsite_pair.shape) != (2, E, E, X, Y, Z, T):
        raise ValueError("strict onsite_pair must have shape [2,E,E,X,Y,Z,T]")
    if not all(value.is_contiguous() for value in
               (_fermion_out, _fermion_in, _links, _onsite_pair, _set_ptrs, _params)):
        raise ValueError("strict coarse tensors must be contiguous")
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    links = _contiguous_pointer(_links, "links")
    onsite_pair = _contiguous_pointer(_onsite_pair, "onsite_pair")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictCoarseQcu(fermion_out, fermion_in, links, onsite_pair, set_ptrs, params, E, X, Y, Z, T, onsite_index)
    if status != 0:
        raise RuntimeError("applyMultigridStrictCoarseQcu failed")
def applyMultigridStrictMatPCQcu(_fermion_out, _fermion_in, _links, _scratch, _set_ptrs, _params, int parity):
    """Apply ``I-Hhat_pq Hhat_qp`` in compact checkerboard layout."""
    cdef long long fermion_out, fermion_in, links, scratch, set_ptrs, params
    cdef int E, X, Y, Z, T, status
    if _fermion_in.ndim != 5 or tuple(_fermion_out.shape) != tuple(_fermion_in.shape) or tuple(_scratch.shape) != tuple(_fermion_in.shape):
        raise ValueError("strict MATPC fields must share shape [E,X,Y,Z,T/2]")
    E = int(_fermion_in.shape[0])
    X, Y, Z = [int(value) for value in _fermion_in.shape[1:4]]
    T = 2 * int(_fermion_in.shape[4])
    if tuple(_links.shape) != (2, 4, E, E, X, Y, Z, T):
        raise ValueError("strict MATPC links must have full-lattice shape")
    if not all(value.is_contiguous() for value in
               (_fermion_out, _fermion_in, _links, _scratch, _set_ptrs, _params)):
        raise ValueError("strict MATPC tensors must be contiguous")
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    links = _contiguous_pointer(_links, "links")
    scratch = _contiguous_pointer(_scratch, "scratch")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictMatPCQcu(fermion_out, fermion_in, links, scratch, set_ptrs, params, E, X, Y, Z, T, parity)
    if status != 0:
        raise RuntimeError("applyMultigridStrictMatPCQcu failed")
def applyMultigridStrictFineMatPCQcu(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params, int parity):
    """Apply the normalized fine Clover MATPC action for either target parity."""
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    cdef int X, Y, Z, T, status
    if _fermion_in.ndim != 5 or tuple(_fermion_out.shape) != tuple(_fermion_in.shape):
        raise ValueError("strict fine MATPC fields must share shape [12,X,Y,Z,T/2]")
    if int(_fermion_in.shape[0]) != 12:
        raise ValueError("strict fine MATPC requires 12 fine components")
    if parity not in (0, 1):
        raise ValueError("strict fine MATPC parity must be 0 or 1")
    X, Y, Z = [int(value) for value in _fermion_in.shape[1:4]]
    T = 2 * int(_fermion_in.shape[4])
    expected_gauge = (2, 3, 3, 4, X, Y, Z, T // 2)
    expected_clover = (4, 3, 4, 3, X, Y, Z, T // 2)
    if tuple(_gauge.shape) != expected_gauge:
        raise ValueError("strict fine MATPC gauge must have parity-split shape")
    if any(tuple(value.shape) != expected_clover for value in
           (_clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv)):
        raise ValueError("strict fine MATPC Clover tensors have invalid shape")
    if not all(value.is_contiguous() for value in
               (_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo,
                _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params)):
        raise ValueError("strict fine MATPC tensors must be contiguous")
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictFineMatPCQcu(
            fermion_out, fermion_in, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, set_ptrs, params, parity)
    if status != 0:
        raise RuntimeError("applyMultigridStrictFineMatPCQcu failed")
def applyMultigridStrictPrepareQcu(_fermion_out, _full_rhs, _links, _onsite_pair, _scratch, _set_ptrs, _params, int parity):
    """Prepare ``X_p^-1(b_p-H_pq X_q^-1 b_q)`` from a full rhs."""
    cdef long long fermion_out, full_rhs, links, onsite_pair, scratch, set_ptrs, params
    cdef int E, X, Y, Z, T, status
    if _full_rhs.ndim != 5:
        raise ValueError("strict prepare rhs must have shape [E,X,Y,Z,T]")
    E, X, Y, Z, T = [int(value) for value in _full_rhs.shape]
    expected_compact = (E, X, Y, Z, T // 2)
    if tuple(_fermion_out.shape) != expected_compact or tuple(_scratch.shape) != expected_compact:
        raise ValueError("strict prepare output/scratch must use compact parity shape")
    if tuple(_links.shape) != (2, 4, E, E, X, Y, Z, T):
        raise ValueError("strict prepare links must have full-lattice shape")
    if tuple(_onsite_pair.shape) != (2, E, E, X, Y, Z, T):
        raise ValueError("strict prepare onsite_pair has invalid shape")
    if not all(value.is_contiguous() for value in
               (_fermion_out, _full_rhs, _links, _onsite_pair, _scratch, _set_ptrs, _params)):
        raise ValueError("strict prepare tensors must be contiguous")
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    full_rhs = _contiguous_pointer(_full_rhs, "full_rhs")
    links = _contiguous_pointer(_links, "links")
    onsite_pair = _contiguous_pointer(_onsite_pair, "onsite_pair")
    scratch = _contiguous_pointer(_scratch, "scratch")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictPrepareQcu(fermion_out, full_rhs, links, onsite_pair, scratch, set_ptrs, params, E, X, Y, Z, T, parity)
    if status != 0:
        raise RuntimeError("applyMultigridStrictPrepareQcu failed")
def applyMultigridStrictReconstructQcu(_full_out, _full_rhs, _target_solution, _links, _onsite_pair, _scratch, _set_ptrs, _params, int parity):
    """Reconstruct the eliminated parity from a compact target solution."""
    cdef long long full_out, full_rhs, target_solution, links, onsite_pair, scratch, set_ptrs, params
    cdef int E, X, Y, Z, T, status
    if _full_rhs.ndim != 5 or tuple(_full_out.shape) != tuple(_full_rhs.shape):
        raise ValueError("strict reconstruct full fields must share [E,X,Y,Z,T]")
    E, X, Y, Z, T = [int(value) for value in _full_rhs.shape]
    expected_compact = (E, X, Y, Z, T // 2)
    if tuple(_target_solution.shape) != expected_compact or tuple(_scratch.shape) != expected_compact:
        raise ValueError("strict reconstruct target/scratch must use compact parity shape")
    if tuple(_links.shape) != (2, 4, E, E, X, Y, Z, T):
        raise ValueError("strict reconstruct links must have full-lattice shape")
    if tuple(_onsite_pair.shape) != (2, E, E, X, Y, Z, T):
        raise ValueError("strict reconstruct onsite_pair has invalid shape")
    if not all(value.is_contiguous() for value in
               (_full_out, _full_rhs, _target_solution, _links, _onsite_pair,
                _scratch, _set_ptrs, _params)):
        raise ValueError("strict reconstruct tensors must be contiguous")
    full_out = _contiguous_pointer(_full_out, "full_out")
    full_rhs = _contiguous_pointer(_full_rhs, "full_rhs")
    target_solution = _contiguous_pointer(_target_solution, "target_solution")
    links = _contiguous_pointer(_links, "links")
    onsite_pair = _contiguous_pointer(_onsite_pair, "onsite_pair")
    scratch = _contiguous_pointer(_scratch, "scratch")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictReconstructQcu(full_out, full_rhs, target_solution, links, onsite_pair, scratch, set_ptrs, params, E, X, Y, Z, T, parity)
    if status != 0:
        raise RuntimeError("applyMultigridStrictReconstructQcu failed")
def applyMultigridStrictRestrictQcu(_coarse_out, _fine_in, _null_vectors, _set_ptrs, _params, int parity):
    """Restrict one compact fine parity to a full coarse field."""
    cdef long long coarse_out, fine_in, null_vectors, set_ptrs, params
    cdef int E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, status
    if _null_vectors.ndim != 10:
        raise ValueError("strict null_vectors must use 10-D blocked layout")
    E, e = int(_null_vectors.shape[0]), int(_null_vectors.shape[1])
    Xc, Yc, Zc, Tc = [int(_null_vectors.shape[index]) for index in (2, 4, 6, 8)]
    Xf = Xc * int(_null_vectors.shape[3])
    Yf = Yc * int(_null_vectors.shape[5])
    Zf = Zc * int(_null_vectors.shape[7])
    Tf = Tc * int(_null_vectors.shape[9])
    if tuple(_fine_in.shape) != (e, Xf, Yf, Zf, Tf // 2):
        raise ValueError("strict fine input must have shape [e,Xf,Yf,Zf,Tf/2]")
    if tuple(_coarse_out.shape) != (E, Xc, Yc, Zc, Tc):
        raise ValueError("strict coarse output must have full coarse shape")
    if not all(value.is_contiguous() for value in
               (_coarse_out, _fine_in, _null_vectors, _set_ptrs, _params)):
        raise ValueError("strict restrict tensors must be contiguous")
    coarse_out = _contiguous_pointer(_coarse_out, "coarse_out")
    fine_in = _contiguous_pointer(_fine_in, "fine_in")
    null_vectors = _contiguous_pointer(_null_vectors, "null_vectors")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictRestrictQcu(coarse_out, fine_in, null_vectors, set_ptrs, params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity)
    if status != 0:
        raise RuntimeError("applyMultigridStrictRestrictQcu failed")
def applyMultigridStrictProLongQcu(_fine_out, _coarse_in, _null_vectors, _set_ptrs, _params, int parity):
    """Prolong a full coarse field to one compact fine parity."""
    cdef long long fine_out, coarse_in, null_vectors, set_ptrs, params
    cdef int E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, status
    if _null_vectors.ndim != 10:
        raise ValueError("strict null_vectors must use 10-D blocked layout")
    E, e = int(_null_vectors.shape[0]), int(_null_vectors.shape[1])
    Xc, Yc, Zc, Tc = [int(_null_vectors.shape[index]) for index in (2, 4, 6, 8)]
    Xf = Xc * int(_null_vectors.shape[3])
    Yf = Yc * int(_null_vectors.shape[5])
    Zf = Zc * int(_null_vectors.shape[7])
    Tf = Tc * int(_null_vectors.shape[9])
    if tuple(_fine_out.shape) != (e, Xf, Yf, Zf, Tf // 2):
        raise ValueError("strict fine output must have shape [e,Xf,Yf,Zf,Tf/2]")
    if tuple(_coarse_in.shape) != (E, Xc, Yc, Zc, Tc):
        raise ValueError("strict coarse input must have full coarse shape")
    if not all(value.is_contiguous() for value in
               (_fine_out, _coarse_in, _null_vectors, _set_ptrs, _params)):
        raise ValueError("strict prolong tensors must be contiguous")
    fine_out = _contiguous_pointer(_fine_out, "fine_out")
    coarse_in = _contiguous_pointer(_coarse_in, "coarse_in")
    null_vectors = _contiguous_pointer(_null_vectors, "null_vectors")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictProLongQcu(fine_out, coarse_in, null_vectors, set_ptrs, params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity)
    if status != 0:
        raise RuntimeError("applyMultigridStrictProLongQcu failed")
def applyMultigridStrictVCycleQcu(_full_out, _full_rhs, _set_ptrs, _params, int start_level=1):
    """Run an arena-backed recursive strict coarse V-cycle.

    Returns the exact number of bytes allocated for transient hierarchy state;
    resident ``V/Yhat/(X,Xinv)`` assets are owned by the caller and excluded.
    """
    cdef long long full_out, full_rhs, set_ptrs, params
    cdef unsigned long long allocated_bytes = 0
    cdef int status
    if (_full_rhs.ndim != 5 or
            tuple(_full_out.shape) != tuple(_full_rhs.shape)):
        raise ValueError(
            "strict V-cycle fields must share full shape [E,X,Y,Z,T]")
    if start_level < 1 or start_level > 4:
        raise ValueError("strict V-cycle start_level must be in [1,4]")
    if not all(value.is_contiguous() for value in
               (_full_out, _full_rhs, _set_ptrs, _params)):
        raise ValueError("strict V-cycle tensors must be contiguous")
    full_out = _contiguous_pointer(_full_out, "full_out")
    full_rhs = _contiguous_pointer(_full_rhs, "full_rhs")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictVCycleQcu(
            full_out, full_rhs, set_ptrs, params, start_level,
            &allocated_bytes)
    if status != 0:
        raise RuntimeError("applyMultigridStrictVCycleQcu failed")
    return int(allocated_bytes)
def applyMultigridStrictInitQcu(_set_ptrs, _params, int start_level=1):
    """Allocate one reusable strict coarse hierarchy and return its bytes."""
    cdef long long set_ptrs, params
    cdef unsigned long long allocated_bytes = 0
    cdef int status
    if start_level < 1 or start_level > 4:
        raise ValueError("strict hierarchy start_level must be in [1,4]")
    if not _set_ptrs.is_contiguous() or not _params.is_contiguous():
        raise ValueError("strict hierarchy control tensors must be contiguous")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictInitQcu(
            set_ptrs, params, start_level, &allocated_bytes)
    if status != 0:
        raise RuntimeError("applyMultigridStrictInitQcu failed")
    return int(allocated_bytes)
def applyMultigridStrictEndQcu(_set_ptrs, _params):
    """Release a reusable strict hierarchy; safe when already released."""
    cdef long long set_ptrs, params
    cdef int status
    if not _set_ptrs.is_contiguous() or not _params.is_contiguous():
        raise ValueError("strict hierarchy control tensors must be contiguous")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictEndQcu(set_ptrs, params)
    if status != 0:
        raise RuntimeError("applyMultigridStrictEndQcu failed")
def applyMultigridStrictFgmresQcu(
        _full_out, _full_rhs, _gauge, _clover_ee, _clover_oo,
        _clover_ee_inv, _clover_oo_inv, _fine_null_vectors,
        _set_ptrs, _params, int restart, int max_iter, double tolerance,
        int nu_pre=1, int nu_post=1, max_workspace_bytes=536870912):
    """Run one fused strict fine-grid restarted right-FGMRES solve.

    ``full_out`` and ``full_rhs`` use parity-split
    ``[2,4,3,X,Y,Z,T/2]`` layout.  ``params[9]`` selects the target parity;
    the fine action is the normalized Clover MATPC operator on that parity.
    If ``params[57]`` is one, the selected target-parity half of ``full_out``
    is consumed as the warm initial guess before the complete even/odd
    solution is reconstructed in place.  The slot-80 strict hierarchy must
    already have been initialized.

    The returned mapping contains ``iterations``, ``converged``,
    ``final_true_residual`` and the exact persistent fused-workspace
    ``allocated_bytes``.  The latter is
    ``((2*restart+5)*Nfine + 2*Ncoarse) * element_size`` and excludes the
    separately reported coarse-hierarchy allocation.
    """
    cdef long long full_out, full_rhs, gauge, clover_ee, clover_oo
    cdef long long clover_ee_inv, clover_oo_inv, fine_null_vectors
    cdef long long set_ptrs, params
    cdef int fine_E, fine_X, fine_Y, fine_Z, fine_T
    cdef int coarse_E, coarse_X, coarse_Y, coarse_Z, coarse_T
    cdef int element_bytes, iterations = 0, converged = 0, status
    cdef double final_true_residual = 0.0
    cdef unsigned long long budget, allocated_bytes = 0
    cdef object data_fields, reference_dtype, reference_device
    cdef object expected_gauge, expected_clover, expected_fine
    cdef object budget_value, required_bytes

    if _full_rhs.ndim != 7 or tuple(_full_rhs.shape[:3]) != (2, 4, 3):
        raise ValueError(
            "strict FGMRES full fields must have shape [2,4,3,X,Y,Z,T/2]")
    if tuple(_full_out.shape) != tuple(_full_rhs.shape):
        raise ValueError("strict FGMRES output/rhs shapes must match")
    fine_E = 12
    fine_X = int(_full_rhs.shape[3])
    fine_Y = int(_full_rhs.shape[4])
    fine_Z = int(_full_rhs.shape[5])
    fine_T = 2 * int(_full_rhs.shape[6])
    if (fine_X <= 0 or fine_Y <= 0 or fine_Z <= 0 or fine_T <= 0 or
            fine_X % 2 or fine_Y % 2 or fine_Z % 2 or fine_T % 2):
        raise ValueError("strict FGMRES requires positive even X/Y/Z/T")

    expected_gauge = (2, 3, 3, 4, fine_X, fine_Y, fine_Z, fine_T // 2)
    expected_clover = (4, 3, 4, 3, fine_X, fine_Y, fine_Z, fine_T // 2)
    if tuple(_gauge.shape) != expected_gauge:
        raise ValueError("strict FGMRES gauge shape is invalid")
    if not all(tuple(value.shape) == expected_clover for value in
               (_clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv)):
        raise ValueError("strict FGMRES Clover shapes are invalid")

    if _fine_null_vectors.ndim != 10:
        raise ValueError("strict FGMRES null vectors require 10-D blocked layout")
    coarse_E = int(_fine_null_vectors.shape[0])
    if int(_fine_null_vectors.shape[1]) != fine_E:
        raise ValueError("strict FGMRES null vectors require 12 fine dof")
    coarse_X = int(_fine_null_vectors.shape[2])
    coarse_Y = int(_fine_null_vectors.shape[4])
    coarse_Z = int(_fine_null_vectors.shape[6])
    coarse_T = int(_fine_null_vectors.shape[8])
    expected_fine = (
        coarse_X * int(_fine_null_vectors.shape[3]),
        coarse_Y * int(_fine_null_vectors.shape[5]),
        coarse_Z * int(_fine_null_vectors.shape[7]),
        coarse_T * int(_fine_null_vectors.shape[9]))
    if expected_fine != (fine_X, fine_Y, fine_Z, fine_T):
        raise ValueError("strict FGMRES null-vector geometry mismatches fine field")
    if (coarse_E <= 0 or coarse_X <= 0 or coarse_Y <= 0 or
            coarse_Z <= 0 or coarse_T <= 0):
        raise ValueError("strict FGMRES coarse geometry must be positive")

    data_fields = (_full_out, _full_rhs, _gauge, _clover_ee, _clover_oo,
                   _clover_ee_inv, _clover_oo_inv, _fine_null_vectors)
    if not all(value.is_cuda for value in data_fields):
        raise ValueError("strict FGMRES fields must be CUDA tensors")
    if not all(value.is_contiguous() for value in data_fields):
        raise ValueError("strict FGMRES fields must be contiguous")
    reference_dtype = _full_rhs.dtype
    reference_device = _full_rhs.device
    if reference_dtype not in (torch.complex64, torch.complex128):
        raise ValueError("strict FGMRES supports torch.complex64/complex128")
    if not all(value.dtype == reference_dtype for value in data_fields):
        raise ValueError("strict FGMRES fields must share one complex dtype")
    if not all(value.device == reference_device for value in data_fields):
        raise ValueError("strict FGMRES fields must share one CUDA device")

    if (_set_ptrs.is_cuda or _params.is_cuda or
            not _set_ptrs.is_contiguous() or not _params.is_contiguous()):
        raise ValueError("strict FGMRES controls must be contiguous CPU tensors")
    if (_set_ptrs.dtype != torch.int64 or _set_ptrs.numel() < 101 or
            _params.dtype != torch.int32 or _params.numel() < 58):
        raise ValueError("strict FGMRES requires int64[101]/int32[58] controls")
    if restart < 1 or max_iter < 1 or restart > max_iter:
        raise ValueError("strict FGMRES requires 1 <= restart <= max_iter")
    if not (0.0 < tolerance < 1.0):
        raise ValueError("strict FGMRES tolerance must be finite and in (0,1)")
    if nu_pre < 0 or nu_post < 0:
        raise ValueError("strict FGMRES MR counts must be non-negative")

    element_bytes = int(_full_rhs.element_size())
    required_bytes = (
        ((2 * restart + 5) * (_full_rhs.numel() // 2) +
         2 * coarse_E * coarse_X * coarse_Y * coarse_Z * coarse_T) *
        element_bytes)
    if max_workspace_bytes is None:
        budget = 18446744073709551615
    else:
        budget_value = int(max_workspace_bytes)
        if budget_value <= 0 or budget_value > 18446744073709551615:
            raise ValueError("strict FGMRES workspace budget is out of range")
        if required_bytes > budget_value:
            raise MemoryError(
                "strict FGMRES workspace budget is insufficient: "
                f"required={required_bytes}, budget={budget_value}")
        budget = budget_value

    # LatticeSet owns a non-blocking private CUDA stream.  Make every Torch
    # producer (including a freshly copied warm x0) visible before that stream
    # consumes the raw pointers; the C++ entry synchronizes its stream before
    # returning, so the output side is already safe for Torch consumers.
    torch.cuda.current_stream(reference_device).synchronize()
    full_out = _contiguous_pointer(_full_out, "full_out")
    full_rhs = _contiguous_pointer(_full_rhs, "full_rhs")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    fine_null_vectors = _contiguous_pointer(
        _fine_null_vectors, "fine_null_vectors")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyMultigridStrictFgmresQcu(
            full_out, full_rhs, gauge, clover_ee, clover_oo,
            clover_ee_inv, clover_oo_inv, fine_null_vectors,
            set_ptrs, params, fine_E, fine_X, fine_Y, fine_Z, fine_T,
            coarse_E, coarse_X, coarse_Y, coarse_Z, coarse_T,
            element_bytes, restart, max_iter, tolerance, nu_pre, nu_post,
            budget, &iterations, &converged, &final_true_residual,
            &allocated_bytes)
    if status != 0:
        raise RuntimeError("applyMultigridStrictFgmresQcu failed")
    return {
        "iterations": int(iterations),
        "converged": bool(converged),
        "final_true_residual": float(final_true_residual),
        "allocated_bytes": int(allocated_bytes),
    }
def applyCloverMultigridQcu(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        _c_applyCloverMultigridQcu(fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params)
def applyCloverMultigridPreconditionerInitQcu(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    """P2: build the persistent Legacy/mixed MG preconditioner for one slot.

    Returns 0 on success.  The caller must pair it with
    :func:`applyCloverMultigridPreconditionerEndQcu` (one V-cycle per
    :func:`applyCloverMultigridPreconditionerQcu` call in between).
    """
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    cdef int status
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyCloverMultigridPreconditionerInitQcu(fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params)
    return status
def applyCloverMultigridPreconditionerQcu(_fermion_out, _fermion_in, _set_ptrs, _params):
    """P2: apply ONE Legacy/mixed MG V-cycle (preconditioner) in this slot."""
    cdef long long fermion_out, fermion_in, set_ptrs, params
    cdef int status
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyCloverMultigridPreconditionerQcu(fermion_out, fermion_in, set_ptrs, params)
    return status
def applyCloverMultigridGroupSolveQcu(_fermion_out, _fermion_in,
                                      _set_ptrs, _params):
    """Solve one RHS on the persistent Legacy-MG object (CUDA-only).

    The object is created by ``applyCloverMultigridPreconditionerInitQcu`` and
    released by ``applyCloverMultigridPreconditionerEndQcu``; the hierarchy,
    fine64 mirror and coarse workspace are reused across the source group.
    The outer solver and kernels remain single-RHS per call.
    """
    cdef long long fermion_out, fermion_in, set_ptrs, params
    cdef int status
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyCloverMultigridGroupSolveQcu(
            fermion_out, fermion_in, set_ptrs, params)
    return status


def applyCloverMultigridMultiRhsQcu(_fermion_out_batch, _fermion_in_batch,
                                    _iterations_out, _relative_out,
                                    _set_ptrs, _params, n_rhs, rhs_tile):
    """Fused multi-RHS solve on the persistent two-level mixed Legacy-MG object.

    ``_fermion_in_batch`` / ``_fermion_out_batch`` are CUDA tensors in the
    planar compact layout [even block][odd block], each block holding
    ``n_rhs`` contiguous parity vectors.  ``_iterations_out`` (CPU int32) and
    ``_relative_out`` (CPU float64) each have ``n_rhs`` elements; the C++ path
    writes per-RHS iteration counts and full-operator relative residuals into
    those host buffers.  Returns the native status (0 = success).
    """
    cdef long long fermion_out, fermion_in, iterations_ptr, relative_ptr
    cdef long long set_ptrs, params
    cdef int status
    cdef int n_rhs_c = int(n_rhs)
    cdef int rhs_tile_c = int(rhs_tile)
    fermion_out = _contiguous_pointer(_fermion_out_batch, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in_batch, "fermion_in")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    if not _iterations_out.is_contiguous() or _iterations_out.device.type != "cpu":
        raise ValueError("iterations_out must be a contiguous CPU tensor")
    if str(_iterations_out.dtype) != "torch.int32":
        raise TypeError("iterations_out must be torch.int32")
    if not _relative_out.is_contiguous() or _relative_out.device.type != "cpu":
        raise ValueError("relative_out must be a contiguous CPU tensor")
    if str(_relative_out.dtype) != "torch.float64":
        raise TypeError("relative_out must be torch.float64")
    iterations_ptr = int(_iterations_out.data_ptr())
    relative_ptr = int(_relative_out.data_ptr())
    with nogil:
        status = _c_applyCloverMultigridMultiRhsQcu(
            fermion_out, fermion_in, iterations_ptr, relative_ptr,
            set_ptrs, params, n_rhs_c, rhs_tile_c)
    return status


def applyCloverMultigridPreconditionerEndQcu(_set_ptrs, _params):
    """P2: release the persistent multigrid preconditioner for this slot."""
    cdef long long set_ptrs, params
    cdef int status
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_applyCloverMultigridPreconditionerEndQcu(set_ptrs, params)
    return status
def verifyCloverMultigridQcu(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo, _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params):
    """Run the five C++ multigrid consistency diagnostics.

    Returns 0 when all diagnostics pass, 1 when a diagnostic fails, and 2
    when the C++ bridge rejects the call or catches an exception.  The
    caller must still invoke :func:`applyEndQcu` for the lattice set.
    """
    cdef long long fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params
    cdef int status
    fermion_out = _contiguous_pointer(_fermion_out, "fermion_out")
    fermion_in = _contiguous_pointer(_fermion_in, "fermion_in")
    gauge = _contiguous_pointer(_gauge, "gauge")
    clover_ee = _contiguous_pointer(_clover_ee, "clover_ee")
    clover_oo = _contiguous_pointer(_clover_oo, "clover_oo")
    clover_ee_inv = _contiguous_pointer(_clover_ee_inv, "clover_ee_inv")
    clover_oo_inv = _contiguous_pointer(_clover_oo_inv, "clover_oo_inv")
    set_ptrs = _contiguous_pointer(_set_ptrs, "set_ptrs")
    params = _contiguous_pointer(_params, "params")
    with nogil:
        status = _c_verifyCloverMultigridQcu(fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv, set_ptrs, params)
    return status
