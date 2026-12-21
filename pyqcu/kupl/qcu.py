# [PASS-v20261220]
"""ctypes binding for the independent KUPL CPU QCU implementation.

This module exposes the same flat Python ABI as the CUDA bridge. ``params`` is
int32[58] for geometry, rank-grid, dtype, plan, parity, solver controls, and the
current set slot. ``argv`` is real[8] for mass, tolerances, sigma, and ``csw``.
``set_ptrs`` is int64[101]: ``[0:30)`` is ordinary transaction scratch while
``[30:60)``, ``[60:80)``, and slot 80 hold reserved multigrid coarse/strict
assets, and slot 100 is the shared four-direction boundary-phase word
(``encode_boundary_phase``). Ordinary calls select the current slot before ``applyInitQcu`` and must
keep it unchanged through operations/getters until ``applyEndQcu``. Strict
multigrid keeps one fixed private slot alive across its dedicated setup, solve,
getter, and teardown sequence.

Parity-split fields use ``[X, Y, Z, T/2]`` as their final four axes: fermions
are ``[2, 4, 3, X, Y, Z, T/2]``, gauge links are
``[2, 3, 3, 4, X, Y, Z, T/2]``, and Clover terms are
``[4, 3, 4, 3, X, Y, Z, T/2]``. ``params[_PARITY_]`` selects the even or odd
target where required.

ctypes passes only raw 64-bit addresses. This module rejects non-contiguous or
non-CPU tensors, while callers remain responsible for ABI-compatible shapes,
dtypes, and lifetime retention. CUDA production remains one Python process per
MPI rank and device; KUPL uses the same process/rank partitioning for
CPU/OpenMP work.
"""

from __future__ import annotations

import ctypes
from typing import Any

from pyqcu.kupl import define
from pyqcu.kupl._paths import (
    _LIBRARY_NAMES,
    _library_candidates,
    library_path,
)


def _load_library() -> ctypes.CDLL:
    return ctypes.CDLL(str(library_path()), mode=ctypes.RTLD_LOCAL)


_LIBRARY = _load_library()
_LL = ctypes.c_longlong
_I = ctypes.c_int
_ULL = ctypes.c_ulonglong
_ULL_P = ctypes.POINTER(_ULL)
_I_P = ctypes.POINTER(_I)
_D = ctypes.c_double
_D_P = ctypes.POINTER(_D)

_SIGNATURES = {
    "applyInitQcu": (_LL, _LL, _LL),
    "applyEndQcu": (_LL, _LL),
    "applyWilsonDslashQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyWilsonBistabCgQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyWilsonBistabCgDslashQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyWilsonCgQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyWilsonCgDslashQcu": (_LL, _LL, _LL, _LL, _LL),
    "testWilsonDslashQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyCloverDslashQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyCloverDiracQcu": (_LL,) * 9,
    "testCloverDslashQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyCloverQcu": (_LL, _LL, _LL, _LL),
    "applyCloversQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyDslashQcu": (_LL, _LL, _LL, _LL, _LL, _LL),
    "applyLaplacianQcu": (_LL, _LL, _LL, _LL, _LL),
    "applyStoutSmearQcu": (_LL, _LL, _LL, _LL, _I, _D, _I, _I),
    "applyGaussGaugeQcu": (_LL, _LL, _LL),
    "applyMultigridRestrictQcu": (_LL,) * 5,
    "applyMultigridProLongQcu": (_LL,) * 5,
    "applyMultigridCoarseDslashQcu": (_LL,) * 6,
    "applyMultigridCoarseDslashWideQcu": (_LL,) * 7,
    "applyMultigridPhysicalProlongQcu": (_LL,) * 5 + (_I,) * 10,
    "applyMultigridPhysicalRestrictQcu": (_LL,) * 5 + (_I,) * 10,
    "applyMultigridACoarseSolveQcu": (_LL,) * 7 + (_I, _D),
    "applyMultigridLocalOrthogonalizeQcu": (_LL,) * 2 + (_I,) * 11,
    "applyMultigridBuildNullVectorsQcu": (
        (_LL,) * 8 + (_I,) * 11 + (_ULL, _D)),
    "applyMultigridBuildStencilLocalQcu": (_LL,) * 11 + (_I,) * 12,
    "applyMultigridBuildTransitionStencilQcu": (_LL,) * 9 + (_I,) * 11,
    "applyCloverBistabCgQcu": (_LL,) * 9,
    "getCloverBistabCgIterationsQcu": (_LL, _LL),
    "applyCloverBistabCgDslashQcu": (_LL,) * 9,
    "applyCloverBistabCgPrepareQcu": (_LL,) * 9,
    "applyCloverBistabCgReconstructQcu": (_LL,) * 10,
    "applyMultigridStrictCoarseQcu": (_LL,) * 6 + (_I,) * 6,
    "applyMultigridStrictMatPCQcu": (_LL,) * 6 + (_I,) * 6,
    "applyMultigridStrictFineMatPCQcu": (_LL,) * 9 + (_I,),
    "applyMultigridStrictPrepareQcu": (_LL,) * 7 + (_I,) * 6,
    "applyMultigridStrictReconstructQcu": (_LL,) * 8 + (_I,) * 6,
    "applyMultigridStrictRestrictQcu": (_LL,) * 5 + (_I,) * 11,
    "applyMultigridStrictProLongQcu": (_LL,) * 5 + (_I,) * 11,
    "applyMultigridStrictVCycleQcu": (_LL,) * 4 + (_I, _ULL_P),
    "applyMultigridStrictInitQcu": (_LL,) * 2 + (_I, _ULL_P),
    "applyMultigridStrictEndQcu": (_LL,) * 2,
    "applyMultigridStrictFgmresQcu": (
        (_LL,) * 10 + (_I,) * 13 + (_D,) + (_I,) * 2 +
        (_ULL, _I_P, _I_P, _D_P, _ULL_P)),
    "applyCloverMultigridQcu": (_LL,) * 9,
    "applyCloverBistabCgMultiRhsQcu": (_LL,) * 11 + (_I, _I),
    "applyCloverMultigridPreconditionerInitQcu": (_LL,) * 9,
    "applyCloverMultigridPreconditionerEndQcu": (_LL, _LL),
    "applyCloverMultigridPreconditionerQcu": (_LL,) * 4,
    "applyCloverMultigridMultiRhsQcu": (_LL,) * 6 + (_I, _I),
    "applyCloverMultigridGroupSolveQcu": (_LL,) * 4,
    "verifyCloverMultigridQcu": (_LL,) * 9,
}

_STATUS_FUNCTIONS = {
    "getCloverBistabCgIterationsQcu",
    "applyCloverBistabCgPrepareQcu",
    "applyCloverBistabCgReconstructQcu",
    "applyMultigridLocalOrthogonalizeQcu",
    "applyMultigridBuildNullVectorsQcu",
    "applyMultigridBuildStencilLocalQcu",
    "applyMultigridBuildTransitionStencilQcu",
    "applyMultigridACoarseSolveQcu",
    "applyMultigridStrictCoarseQcu",
    "applyMultigridStrictMatPCQcu",
    "applyMultigridStrictFineMatPCQcu",
    "applyMultigridStrictPrepareQcu",
    "applyMultigridStrictReconstructQcu",
    "applyMultigridStrictRestrictQcu",
    "applyMultigridStrictProLongQcu",
    "applyMultigridStrictVCycleQcu",
    "applyMultigridStrictInitQcu",
    "applyMultigridStrictEndQcu",
    "applyMultigridStrictFgmresQcu",
    "applyCloverBistabCgMultiRhsQcu",
    "applyCloverMultigridPreconditionerInitQcu",
    "applyCloverMultigridPreconditionerEndQcu",
    "applyCloverMultigridPreconditionerQcu",
    "applyCloverMultigridMultiRhsQcu",
    "applyCloverMultigridGroupSolveQcu",
    "verifyCloverMultigridQcu",
}

for _name, _argtypes in _SIGNATURES.items():
    _function = getattr(_LIBRARY, _name)
    _function.argtypes = _argtypes
    _function.restype = ctypes.c_int if _name in _STATUS_FUNCTIONS else None


def _abi_array(value: Any) -> Any:
    """Return the host array behind a torch tensor or a simple adapter."""
    return getattr(value, "array", value)


def _numel(value: Any) -> int:
    numel = getattr(value, "numel", None)
    if callable(numel):
        return int(numel())
    return int(getattr(value, "size"))


def _require_abi_tables(params: Any, set_ptrs: Any) -> None:
    """Reject short/wrong-dtype parameter tables before any native call.

    The C ABI reads ``params[int32[58]]``, ``argv`` (length checked at the
    caller when present) and ``set_ptrs[int64[101]]`` unconditionally.  A
    short ``set_ptrs`` is an out-of-bounds read of slot 100 (the shared
    boundary-phase word), and a wrong dtype reinterprets the bytes.  The
    native side cannot see the Python lengths, so fail here with a clear
    error instead of corrupting memory.
    """
    p = _abi_array(params)
    if _numel(p) != define._PARAMS_SIZE_:
        raise ValueError(
            f"KUPL params must have {define._PARAMS_SIZE_} entries, "
            f"got {_numel(p)}")
    if "int32" not in str(getattr(p, "dtype", "")):
        raise ValueError(f"KUPL params must be int32, got {getattr(p, 'dtype', None)}")
    s = _abi_array(set_ptrs)
    if _numel(s) != define._SET_PTRS_SIZE_:
        raise ValueError(
            f"KUPL set_ptrs must have {define._SET_PTRS_SIZE_} entries "
            f"(slot 100 is the boundary-phase word), got {_numel(s)}")
    if "int64" not in str(getattr(s, "dtype", "")):
        raise ValueError(f"KUPL set_ptrs must be int64, got {getattr(s, 'dtype', None)}")


def _pointer(tensor: Any) -> int:
    """Return a dense tensor's address for a raw ctypes call.

    ``data_ptr()`` does not validate ABI shape/dtype/device and does not keep
    the storage alive. The caller must provide a contiguous torch CPU tensor or
    a host-array adapter of the exact expected ABI type and retain it for the
    duration of the native call.
    """
    if hasattr(tensor, "device"):
        if tensor.device.type != "cpu":
            raise ValueError("KUPL QCU tensors must be CPU tensors")
    else:
        # The simple benchmark adapters wrap host NumPy arrays without
        # exposing a torch.device.  Keep that stable CPU ABI, but do not
        # accept arbitrary pointer-like objects.
        array = getattr(tensor, "array", None)
        flags = getattr(array, "flags", None)
        if flags is None or not bool(flags.c_contiguous):
            raise ValueError(
                "KUPL QCU adapters must wrap a contiguous host array")
    if not tensor.is_contiguous():
        raise ValueError("KUPL QCU tensors must be contiguous")
    return int(tensor.data_ptr())


def _scalar_buffer_pointer(
        tensor: Any, name: str, expected_dtypes: set[str],
        pointer_type: Any) -> Any:
    """Expose one writable tensor element through an exact ctypes pointer."""
    if int(tensor.numel()) != 1:
        raise ValueError(f"KUPL {name} must contain exactly one element")
    dtype_name = str(tensor.dtype).removeprefix("torch.")
    if dtype_name not in expected_dtypes:
        allowed = "/".join(sorted(expected_dtypes))
        raise TypeError(f"KUPL {name} must have dtype {allowed}")
    address = _pointer(tensor)
    return ctypes.cast(ctypes.c_void_p(address), pointer_type)


def _strict_fgmres_geometry(
        full_out: Any, full_rhs: Any, gauge: Any, clover_even: Any,
        fine_null_vectors: Any, fine_dims: Any,
        coarse_dims: Any) -> tuple[int, int]:
    """Derive the two DOF counts omitted from the public Python signature."""
    fine = tuple(int(value) for value in fine_dims)
    coarse = tuple(int(value) for value in coarse_dims)
    if len(fine) != 4 or any(value <= 0 for value in fine):
        raise ValueError("KUPL fine_dims must contain four positive integers")
    if len(coarse) != 4 or any(value <= 0 for value in coarse):
        raise ValueError("KUPL coarse_dims must contain four positive integers")
    if fine[3] % 2:
        raise ValueError("KUPL strict FGMRES fine T extent must be even")

    expected_full = (2, 4, 3, fine[0], fine[1], fine[2], fine[3] // 2)
    if tuple(full_rhs.shape) != expected_full:
        raise ValueError(
            f"KUPL strict FGMRES rhs must have shape {expected_full}")
    if tuple(full_out.shape) != expected_full:
        raise ValueError("KUPL strict FGMRES output/rhs shapes must match")
    if int(full_rhs.shape[1] * full_rhs.shape[2]) != 12:
        raise ValueError("KUPL strict FGMRES requires 12 fine components")
    compact_shape = (*fine[:3], fine[3] // 2)
    expected_gauge = (2, 3, 3, 4, *compact_shape)
    expected_clover = (4, 3, 4, 3, *compact_shape)
    if tuple(gauge.shape) != expected_gauge:
        raise ValueError(
            f"KUPL strict FGMRES gauge must have shape {expected_gauge}")
    if tuple(clover_even.shape) != expected_clover:
        raise ValueError(
            f"KUPL strict FGMRES Clover terms must have shape {expected_clover}")

    if fine_null_vectors.ndim != 10:
        raise ValueError("KUPL strict null vectors require a 10-D blocked layout")
    if int(fine_null_vectors.shape[1]) != 12:
        raise ValueError("KUPL strict null vectors require 12 fine components")
    blocked_coarse = tuple(
        int(fine_null_vectors.shape[2 + 2 * axis]) for axis in range(4))
    expected_fine = tuple(
        int(blocked_coarse[axis] * fine_null_vectors.shape[3 + 2 * axis])
        for axis in range(4))
    if blocked_coarse != coarse:
        raise ValueError(
            "KUPL strict null-vector coarse geometry does not match coarse_dims")
    if expected_fine != fine:
        raise ValueError(
            "KUPL strict null-vector blocking does not match fine_dims")

    reference_dtype = full_rhs.dtype
    data_fields = (
        full_out, full_rhs, fine_null_vectors)
    if any(field.dtype != reference_dtype for field in data_fields):
        raise TypeError("KUPL strict fields and null vectors must share dtype")
    return 12, int(fine_null_vectors.shape[0])


def applyInitQcu(set_ptrs, params, argv) -> None:
    """Allocate the backend resources for the current ``set_ptrs`` slot.

    Select an ordinary slot in ``[0, 30)`` before calling; keep that index fixed
    through the operation and any getters, then release it with
    :func:`applyEndQcu` before selecting the next slot.  The backend writes a slot
    token into ``set_ptrs[index]`` and registers the set; the slot value is not a
    raw pointer.
    """
    _require_abi_tables(params, set_ptrs)
    a = _abi_array(argv)
    if _numel(a) != define._ARGV_SIZE_:
        raise ValueError(
            f"KUPL argv must have {define._ARGV_SIZE_} entries, got {_numel(a)}")
    _LIBRARY.applyInitQcu(_pointer(set_ptrs), _pointer(params), _pointer(argv))


def applyEndQcu(set_ptrs, params) -> None:
    """Release the resource at the current ``set_ptrs`` index.

    The index must still be the one used by :func:`applyInitQcu`; advancing it
    first releases the wrong slot.  Safe to call once per transaction.
    """
    _require_abi_tables(params, set_ptrs)
    _LIBRARY.applyEndQcu(_pointer(set_ptrs), _pointer(params))


def applyWilsonDslashQcu(out, src, gauge, set_ptrs, params) -> None:
    """Apply the bare Wilson hopping sum from the opposite parity.

    No identity and no Clover term are added; the target parity is
    ``params[_PARITY_]`` and the source is the complementary parity block.
    """
    _LIBRARY.applyWilsonDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyWilsonBistabCgQcu(out, src, gauge, set_ptrs, params) -> None:
    """Run one complete Wilson BiCGStab solve.

    Read the native iteration count with
    :func:`getCloverBistabCgIterationsQcu`.  The returned solution must be
    validated with an independently recomputed full-lattice residual.
    """
    _LIBRARY.applyWilsonBistabCgQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyWilsonBistabCgDslashQcu(out, src, gauge, set_ptrs, params) -> None:
    _LIBRARY.applyWilsonBistabCgDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyWilsonCgQcu(out, src, gauge, set_ptrs, params) -> None:
    """Run one complete Wilson CG solve (Hermitian positive-definite case).

    Read the native iteration count with the shared getter and recompute the
    true residual before publishing a result.
    """
    _LIBRARY.applyWilsonCgQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyWilsonCgDslashQcu(out, src, gauge, set_ptrs, params) -> None:
    _LIBRARY.applyWilsonCgDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def testWilsonDslashQcu(out, src, gauge, set_ptrs, params) -> None:
    _LIBRARY.testWilsonDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyCloverDslashQcu(out, src, gauge, set_ptrs, params) -> None:
    """Apply ``A^{-1} D_W`` for the selected parity.

    ``A = I + c_sw T`` is the Clover term and ``D_W`` the bare Wilson hopping
    sum; this is the operator the Clover solver inverts.  The parity-specific
    Clover term and its inverse must already be built with
    :func:`applyCloversQcu`.
    """
    _LIBRARY.applyCloverDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyCloverDiracQcu(out, src, gauge, clover_even, clover_odd,
                        clover_even_inv, clover_odd_inv, set_ptrs,
                        params) -> None:
    """Full-site Clover-Dirac matvec ``out = (A - kappa D_bare) in``.

    ``out`` and ``src`` are full parity-compact fields
    ``[2,4,3,X,Y,Z,T/2]``; ``clover_even``/``clover_odd`` are the completed
    onsite matrices ``A = I + T`` built by :func:`applyCloversQcu` for the two
    parities.  The inverse arguments are accepted for CUDA ABI symmetry.
    """
    _LIBRARY.applyCloverDiracQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(clover_even), _pointer(clover_odd),
        _pointer(clover_even_inv), _pointer(clover_odd_inv),
        _pointer(set_ptrs), _pointer(params))


def testCloverDslashQcu(out, src, gauge, set_ptrs, params) -> None:
    _LIBRARY.testCloverDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyCloverQcu(clover, gauge, set_ptrs, params) -> None:
    """Build the Clover term (without the inverse) for the selected parity.

    Use :func:`applyCloversQcu` when the solver also needs ``A^{-1}``.
    """
    _LIBRARY.applyCloverQcu(
        _pointer(clover), _pointer(gauge), _pointer(set_ptrs), _pointer(params))


def applyCloversQcu(clover, clover_inv, gauge, set_ptrs, params) -> None:
    """Build the Clover term and its inverse for the selected parity.

    ``params[_PARITY_]`` selects even/odd.  The coefficient is
    ``-0.125*kappa*csw/u_0`` times the anti-Hermitian plaquette combination.
    """
    _LIBRARY.applyCloversQcu(
        _pointer(clover), _pointer(clover_inv), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyDslashQcu(out, src, gauge, clover, set_ptrs, params) -> None:
    _LIBRARY.applyDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge), _pointer(clover),
        _pointer(set_ptrs), _pointer(params))


def applyLaplacianQcu(out, src, gauge, set_ptrs, params) -> None:
    """Apply the 3D spatial Laplacian to ``src``.

    The four-direction boundary phase applies to each spatial direction, matching
    the dslash convention.
    """
    _LIBRARY.applyLaplacianQcu(
        _pointer(out), _pointer(src), _pointer(gauge),
        _pointer(set_ptrs), _pointer(params))


def applyStoutSmearQcu(gauge_out, gauge_in, set_ptrs, params, nstep: int,
                       rho: float, dir_ignore: int,
                       staple_convention: str = "quda") -> None:
    """Apply stout smearing to a gauge field.

    ``nstep`` is the number of exponentiated updates, ``rho`` the staple weight,
    and ``dir_ignore`` the number of directions left unsmeared (4 = none).
    """
    if staple_convention not in ("quda", "legacy"):
        raise ValueError(
            "staple_convention must be 'quda' or 'legacy', got "
            f"{staple_convention!r}")
    _LIBRARY.applyStoutSmearQcu(
        _pointer(gauge_out), _pointer(gauge_in), _pointer(set_ptrs),
        _pointer(params), int(nstep), float(rho), int(dir_ignore),
        0 if staple_convention == "quda" else 1)


def applyGaussGaugeQcu(gauge, set_ptrs, params) -> None:
    """Generate a Gaussian SU(3) gauge configuration in place.

    The random seed and sigma are taken from the params/argv protocol.
    """
    _LIBRARY.applyGaussGaugeQcu(
        _pointer(gauge), _pointer(set_ptrs), _pointer(params))


def applyMultigridRestrictQcu(coarse_out, fine_in, null_vectors, set_ptrs,
                              params) -> None:
    """Restrict a fine field to the coarse space with the null vectors."""
    _LIBRARY.applyMultigridRestrictQcu(
        _pointer(coarse_out), _pointer(fine_in), _pointer(null_vectors),
        _pointer(set_ptrs), _pointer(params))


def applyMultigridProLongQcu(fine_out, coarse_in, null_vectors, set_ptrs,
                             params) -> None:
    """Prolong a coarse correction back to the fine field."""
    _LIBRARY.applyMultigridProLongQcu(
        _pointer(fine_out), _pointer(coarse_in), _pointer(null_vectors),
        _pointer(set_ptrs), _pointer(params))


def applyMultigridCoarseDslashQcu(out, src, hopping, sitting, set_ptrs,
                                  params) -> None:
    """Apply the 3D coarse operator (hopping + sitting) on the coarse field."""
    _LIBRARY.applyMultigridCoarseDslashQcu(
        _pointer(out), _pointer(src), _pointer(hopping), _pointer(sitting),
        _pointer(set_ptrs), _pointer(params))


def applyMultigridCoarseDslashWideQcu(out, src, sitting, hop_nn, hop_diag,
                                      set_ptrs, params) -> None:
    """Apply the wide 33-stencil coarse operator on the coarse field."""
    _LIBRARY.applyMultigridCoarseDslashWideQcu(
        _pointer(out), _pointer(src), _pointer(sitting), _pointer(hop_nn),
        _pointer(hop_diag), _pointer(set_ptrs), _pointer(params))


def applyMultigridPhysicalProlongQcu(
        fine_out, coarse_in, null_vectors, set_ptrs, params,
        E: int, e: int, Xf: int, Yf: int, Zf: int, Tf: int,
        Xc: int, Yc: int, Zc: int, Tc: int) -> None:
    """Physical-coordinate prolong for the full-operator (A) MG."""
    _LIBRARY.applyMultigridPhysicalProlongQcu(
        _pointer(fine_out), _pointer(coarse_in), _pointer(null_vectors),
        _pointer(set_ptrs), _pointer(params), E, e, Xf, Yf, Zf, Tf,
        Xc, Yc, Zc, Tc)


def applyMultigridPhysicalRestrictQcu(
        coarse_out, fine_in, null_vectors, set_ptrs, params,
        E: int, e: int, Xf: int, Yf: int, Zf: int, Tf: int,
        Xc: int, Yc: int, Zc: int, Tc: int) -> None:
    """Physical-coordinate restrict for the full-operator (A) MG."""
    _LIBRARY.applyMultigridPhysicalRestrictQcu(
        _pointer(coarse_out), _pointer(fine_in), _pointer(null_vectors),
        _pointer(set_ptrs), _pointer(params), E, e, Xf, Yf, Zf, Tf,
        Xc, Yc, Zc, Tc)


def applyMultigridACoarseSolveQcu(
        x_out, b_in, sitting, hop_nn, hop_diag, set_ptrs, params,
        max_iter: int = 100, tol: float = 1.0e-6) -> int:
    """Coarse-grid BiCGStab for the full-operator (A) MG (iterations)."""
    hop_diag_ptr = 0 if hop_diag is None else _pointer(hop_diag)
    return int(_LIBRARY.applyMultigridACoarseSolveQcu(
        _pointer(x_out), _pointer(b_in), _pointer(sitting), _pointer(hop_nn),
        hop_diag_ptr, _pointer(set_ptrs), _pointer(params), max_iter, tol))


def applyMultigridLocalOrthogonalizeQcu(
        flat_in, blocked_out, E: int, e: int, Xf: int, Yf: int, Zf: int,
        Tf: int, Xc: int, Yc: int, Zc: int, Tc: int, data_type: int) -> int:
    if tuple(flat_in.shape) != (E, e, Xf, Yf, Zf, Tf):
        raise ValueError("flat null-vector shape does not match geometry")
    flat_size = flat_in.numel() if hasattr(flat_in, "numel") else flat_in.size
    blocked_size = (blocked_out.numel() if hasattr(blocked_out, "numel")
                    else blocked_out.size)
    if flat_size != blocked_size:
        raise ValueError("flat input and blocked output sizes differ")
    return int(_LIBRARY.applyMultigridLocalOrthogonalizeQcu(
        _pointer(flat_in), _pointer(blocked_out), E, e, Xf, Yf, Zf, Tf,
        Xc, Yc, Zc, Tc, data_type))


def applyMultigridBuildNullVectorsQcu(
        blocked_out, gauge, clover_even, clover_odd, clover_even_inv,
        clover_odd_inv, set_ptrs, params, E: int, e: int, Xf: int, Yf: int,
        Zf: int, Tf: int, Xc: int, Yc: int, Zc: int, Tc: int,
        nv_iters: int = 1, seed: int = 42, nv_tol: float = 1.0e-2) -> int:
    """Build the null vectors used by the coarse space."""
    expected = (E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc,
                Tf // Tc)
    if tuple(blocked_out.shape) != expected:
        raise ValueError("blocked null-vector shape does not match geometry")
    if E <= 0 or e <= 0 or min(Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc) <= 0:
        raise ValueError("null-vector dimensions must be positive")
    if Xf % Xc or Yf % Yc or Zf % Zc or Tf % Tc:
        raise ValueError("fine null-vector geometry must be block-divisible")
    if nv_iters < 0 or nv_tol <= 0.0:
        raise ValueError("null-vector iteration controls are invalid")
    _require_abi_tables(params, set_ptrs)
    data_type = int(_abi_array(params)[define._DATA_TYPE_])
    expected_dtype = "complex64" if data_type == define.LAT_C64 else "complex128"
    if expected_dtype not in str(getattr(blocked_out, "dtype", "")):
        raise ValueError(
            f"blocked null vectors must be {expected_dtype} to match "
            f"params[_DATA_TYPE_], got {getattr(blocked_out, 'dtype', None)}")
    return int(_LIBRARY.applyMultigridBuildNullVectorsQcu(
        _pointer(blocked_out), _pointer(gauge), _pointer(clover_even),
        _pointer(clover_odd), _pointer(clover_even_inv),
        _pointer(clover_odd_inv), _pointer(set_ptrs), _pointer(params), E, e,
        Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, nv_iters, seed, nv_tol))


def applyMultigridBuildStencilLocalQcu(
        sitting, hop_nn, hop_diag, null_vectors, gauge, clover_even,
        clover_odd, clover_even_inv, clover_odd_inv, set_ptrs, params,
        E: int, e: int, Xf: int, Yf: int, Zf: int, Tf: int, Xc: int,
        Yc: int, Zc: int, Tc: int, window: int = 8,
        batch_size: int = 8) -> int:
    """Build the local 33-stencil coarse operator from the null vectors."""
    coarse_shape = (E, E, Xc, Yc, Zc, Tc)
    if tuple(sitting.shape) != coarse_shape:
        raise ValueError("sitting stencil shape does not match geometry")
    if tuple(hop_nn.shape) != (2, 4, *coarse_shape):
        raise ValueError("nearest stencil shape does not match geometry")
    if tuple(hop_diag.shape) != (2, 2, 6, *coarse_shape):
        raise ValueError("diagonal stencil shape does not match geometry")
    expected_null = (
        E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc, Tf // Tc)
    if tuple(null_vectors.shape) != expected_null:
        raise ValueError("null-vector stencil shape does not match geometry")
    if not (Xf % Xc == Yf % Yc == Zf % Zc == Tf % Tc == 0):
        raise ValueError("fine stencil geometry must be block-divisible")
    if window <= 0 or batch_size <= 0:
        raise ValueError("stencil window and batch size must be positive")
    _require_abi_tables(params, set_ptrs)
    data_type = int(_abi_array(params)[define._DATA_TYPE_])
    expected_dtype = "complex64" if data_type == define.LAT_C64 else "complex128"
    for name, field in (("sitting", sitting), ("hop_nn", hop_nn),
                        ("hop_diag", hop_diag),
                        ("null_vectors", null_vectors)):
        if expected_dtype not in str(getattr(field, "dtype", "")):
            raise ValueError(
                f"{name} must be {expected_dtype} to match "
                f"params[_DATA_TYPE_], got {getattr(field, 'dtype', None)}")
    return int(_LIBRARY.applyMultigridBuildStencilLocalQcu(
        _pointer(sitting), _pointer(hop_nn), _pointer(hop_diag),
        _pointer(null_vectors), _pointer(gauge), _pointer(clover_even),
        _pointer(clover_odd), _pointer(clover_even_inv),
        _pointer(clover_odd_inv), _pointer(set_ptrs), _pointer(params), E, e,
        Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window, batch_size))


def applyMultigridBuildTransitionStencilQcu(
        sitting, hop_nn, hop_diag, null_vectors, parent_sitting,
        parent_hop_nn, parent_hop_diag, set_ptrs, params,
        E: int, e: int, Xf: int, Yf: int, Zf: int, Tf: int,
        Xc: int, Yc: int, Zc: int, Tc: int, batch_size: int = 8) -> int:
    """Build a higher-level transition's 33-tensor stencil on CPU.

    The transition's parent operator is a 33-tensor stencil rather than a
    gauge/Clover pair; ``null_vectors`` uses the blocked layout
    ``[E, e, Xc, bx, Yc, by, Zc, bz, Tc, bt]``.  The assembly reproduces the
    CUDA tagged-Galerkin setup (same deterministic tags, Cholesky fit, and
    output tensor order).  Returns the native status code (0 on success).
    """
    coarse_shape = (E, E, Xc, Yc, Zc, Tc)
    if tuple(sitting.shape) != coarse_shape:
        raise ValueError("transition sitting shape does not match geometry")
    if tuple(hop_nn.shape) != (2, 4, *coarse_shape):
        raise ValueError("transition nearest stencil shape does not match")
    if tuple(hop_diag.shape) != (2, 2, 6, *coarse_shape):
        raise ValueError("transition diagonal stencil shape does not match")
    expected_null = (
        E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc, Tf // Tc)
    if tuple(null_vectors.shape) != expected_null:
        raise ValueError("transition null-vector shape does not match")
    expected_parent = (e, e, Xf, Yf, Zf, Tf)
    if tuple(parent_sitting.shape) != expected_parent:
        raise ValueError("parent sitting shape does not match")
    if tuple(parent_hop_nn.shape) != (2, 4, *expected_parent):
        raise ValueError("parent nearest stencil shape does not match")
    if tuple(parent_hop_diag.shape) != (2, 2, 6, *expected_parent):
        raise ValueError("parent diagonal stencil shape does not match")
    if min(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size) <= 0:
        raise ValueError("transition stencil dimensions must be positive")
    if Xf % Xc or Yf % Yc or Zf % Zc or Tf % Tc:
        raise ValueError("transition geometry must be block-divisible")
    _require_abi_tables(params, set_ptrs)
    data_type = int(_abi_array(params)[define._DATA_TYPE_])
    expected_dtype = "complex64" if data_type == define.LAT_C64 else "complex128"
    for name, field in (("sitting", sitting), ("hop_nn", hop_nn),
                        ("hop_diag", hop_diag), ("null_vectors", null_vectors),
                        ("parent_sitting", parent_sitting),
                        ("parent_hop_nn", parent_hop_nn),
                        ("parent_hop_diag", parent_hop_diag)):
        if expected_dtype not in str(getattr(field, "dtype", "")):
            raise ValueError(
                f"{name} must be {expected_dtype} to match "
                f"params[_DATA_TYPE_], got {getattr(field, 'dtype', None)}")
    return int(_LIBRARY.applyMultigridBuildTransitionStencilQcu(
        _pointer(sitting), _pointer(hop_nn), _pointer(hop_diag),
        _pointer(null_vectors), _pointer(parent_sitting),
        _pointer(parent_hop_nn), _pointer(parent_hop_diag),
        _pointer(set_ptrs), _pointer(params), E, e, Xf, Yf, Zf, Tf,
        Xc, Yc, Zc, Tc, batch_size))


def applyCloverBistabCgQcu(out, src, gauge, ce, coo, cei, coi,
                           set_ptrs, params) -> None:
    """Run one complete Wilson-Clover BiCGStab solve.

    The Clover terms/inverses for both parities are operands; the native
    iteration count is read with :func:`getCloverBistabCgIterationsQcu`.  The
    reported residual is a recurrence norm, not the final true residual.
    """
    _LIBRARY.applyCloverBistabCgQcu(
        _pointer(out), _pointer(src), _pointer(gauge), _pointer(ce),
        _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params))


def getCloverBistabCgIterationsQcu(set_ptrs, params) -> int:
    """Return the native iteration count of the last Clover/Wilson BiCGStab.
    """
    return int(_LIBRARY.getCloverBistabCgIterationsQcu(
        _pointer(set_ptrs), _pointer(params)))


def _cpu_status_buffer(tensor, name: str, dtype_name: str) -> int:
    if tensor.device.type != "cpu":
        raise ValueError(f"KUPL {name} must be a CPU tensor")
    if not tensor.is_contiguous():
        raise ValueError(f"KUPL {name} must be contiguous")
    if str(tensor.dtype) != dtype_name:
        raise TypeError(f"KUPL {name} must have dtype {dtype_name}")
    return int(tensor.data_ptr())


def applyCloverMultigridPreconditionerQcu(fermion_out, fermion_in,
                                         set_ptrs, params) -> int:
    """Apply one persistent KUPL fused Legacy-MG V-cycle (Schur vectors)."""
    return int(_LIBRARY.applyCloverMultigridPreconditionerQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(set_ptrs),
        _pointer(params)))


def applyCloverMultigridGroupSolveQcu(fermion_out, fermion_in, set_ptrs,
                                      params) -> int:
    """Solve one RHS on the persistent KUPL fused Legacy-MG workspace."""
    return int(_LIBRARY.applyCloverMultigridGroupSolveQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(set_ptrs),
        _pointer(params)))


def applyCloverBistabCgMultiRhsQcu(
        fermion_out_batch, fermion_in_batch, iterations_out, relative_out,
        gauge, ce, coo, cei, coi, set_ptrs, params, n_rhs: int,
        rhs_tile: int) -> int:
    _require_abi_tables(params, set_ptrs)
    out_ptr = _pointer(fermion_out_batch)
    in_ptr = _pointer(fermion_in_batch)
    iter_ptr = _cpu_status_buffer(iterations_out, "iterations_out", "torch.int32")
    rel_ptr = _cpu_status_buffer(relative_out, "relative_out", "torch.float64")
    return int(_LIBRARY.applyCloverBistabCgMultiRhsQcu(
        out_ptr, in_ptr, iter_ptr, rel_ptr, _pointer(gauge), _pointer(ce),
        _pointer(coo), _pointer(cei), _pointer(coi), _pointer(set_ptrs),
        _pointer(params), int(n_rhs), int(rhs_tile)))


def applyCloverMultigridPreconditionerInitQcu(
        fermion_out, fermion_in, gauge, ce, coo, cei, coi, set_ptrs,
        params) -> int:
    _require_abi_tables(params, set_ptrs)
    return int(_LIBRARY.applyCloverMultigridPreconditionerInitQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(gauge),
        _pointer(ce), _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params)))


def applyCloverMultigridPreconditionerEndQcu(set_ptrs, params) -> int:
    _require_abi_tables(params, set_ptrs)
    return int(_LIBRARY.applyCloverMultigridPreconditionerEndQcu(
        _pointer(set_ptrs), _pointer(params)))


def applyCloverMultigridMultiRhsQcu(
        fermion_out_batch, fermion_in_batch, iterations_out, relative_out,
        set_ptrs, params, n_rhs: int, rhs_tile: int) -> int:
    _require_abi_tables(params, set_ptrs)
    out_ptr = _pointer(fermion_out_batch)
    in_ptr = _pointer(fermion_in_batch)
    iter_ptr = _cpu_status_buffer(iterations_out, "iterations_out", "torch.int32")
    rel_ptr = _cpu_status_buffer(relative_out, "relative_out", "torch.float64")
    return int(_LIBRARY.applyCloverMultigridMultiRhsQcu(
        out_ptr, in_ptr, iter_ptr, rel_ptr, _pointer(set_ptrs),
        _pointer(params), int(n_rhs), int(rhs_tile)))


def applyCloverBistabCgDslashQcu(out, src, gauge, ce, coo, cei, coi,
                                 set_ptrs, params) -> None:
    _LIBRARY.applyCloverBistabCgDslashQcu(
        _pointer(out), _pointer(src), _pointer(gauge), _pointer(ce),
        _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params))


def applyCloverBistabCgPrepareQcu(compact_rhs, full_rhs, gauge, ce, coo, cei,
                                  coi, set_ptrs, params) -> int:
    return int(_LIBRARY.applyCloverBistabCgPrepareQcu(
        _pointer(compact_rhs), _pointer(full_rhs), _pointer(gauge),
        _pointer(ce), _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params)))


def applyCloverBistabCgReconstructQcu(full_out, full_rhs, target_solution,
                                      gauge, ce, coo, cei, coi, set_ptrs,
                                      params) -> int:
    return int(_LIBRARY.applyCloverBistabCgReconstructQcu(
        _pointer(full_out), _pointer(full_rhs), _pointer(target_solution),
        _pointer(gauge), _pointer(ce), _pointer(coo), _pointer(cei),
        _pointer(coi), _pointer(set_ptrs), _pointer(params)))


def applyMultigridStrictCoarseQcu(fermion_out, fermion_in, links,
                                  onsite_pair, set_ptrs, params, E, X, Y, Z,
                                  T, onsite_index) -> int:
    return int(_LIBRARY.applyMultigridStrictCoarseQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(links),
        _pointer(onsite_pair), _pointer(set_ptrs), _pointer(params),
        E, X, Y, Z, T, onsite_index))


def applyMultigridStrictMatPCQcu(fermion_out, fermion_in, links, scratch,
                                 set_ptrs, params, E, X, Y, Z, T,
                                 parity) -> int:
    return int(_LIBRARY.applyMultigridStrictMatPCQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(links),
        _pointer(scratch), _pointer(set_ptrs), _pointer(params),
        E, X, Y, Z, T, parity))


def applyMultigridStrictFineMatPCQcu(
        fermion_out, fermion_in, gauge, ce, coo, cei, coi, set_ptrs, params,
        parity) -> int:
    return int(_LIBRARY.applyMultigridStrictFineMatPCQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(gauge),
        _pointer(ce), _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params), parity))


def applyMultigridStrictPrepareQcu(
        fermion_out, full_rhs, links, onsite_pair, scratch, set_ptrs, params,
        E, X, Y, Z, T, parity) -> int:
    return int(_LIBRARY.applyMultigridStrictPrepareQcu(
        _pointer(fermion_out), _pointer(full_rhs), _pointer(links),
        _pointer(onsite_pair), _pointer(scratch), _pointer(set_ptrs),
        _pointer(params), E, X, Y, Z, T, parity))


def applyMultigridStrictReconstructQcu(
        full_out, full_rhs, target_solution, links, onsite_pair, scratch,
        set_ptrs, params, E, X, Y, Z, T, parity) -> int:
    return int(_LIBRARY.applyMultigridStrictReconstructQcu(
        _pointer(full_out), _pointer(full_rhs), _pointer(target_solution),
        _pointer(links), _pointer(onsite_pair), _pointer(scratch),
        _pointer(set_ptrs), _pointer(params), E, X, Y, Z, T, parity))


def applyMultigridStrictRestrictQcu(
        coarse_out, fine_in, null_vectors, set_ptrs, params, E, e, Xf, Yf,
        Zf, Tf, Xc, Yc, Zc, Tc, parity) -> int:
    return int(_LIBRARY.applyMultigridStrictRestrictQcu(
        _pointer(coarse_out), _pointer(fine_in), _pointer(null_vectors),
        _pointer(set_ptrs), _pointer(params), E, e, Xf, Yf, Zf, Tf, Xc, Yc,
        Zc, Tc, parity))


def applyMultigridStrictProLongQcu(
        fine_out, coarse_in, null_vectors, set_ptrs, params, E, e, Xf, Yf,
        Zf, Tf, Xc, Yc, Zc, Tc, parity) -> int:
    return int(_LIBRARY.applyMultigridStrictProLongQcu(
        _pointer(fine_out), _pointer(coarse_in), _pointer(null_vectors),
        _pointer(set_ptrs), _pointer(params), E, e, Xf, Yf, Zf, Tf, Xc, Yc,
        Zc, Tc, parity))


def applyMultigridStrictVCycleQcu(full_out, full_rhs, set_ptrs, params,
                                  start_level, allocated_bytes) -> int:
    allocated_pointer = _scalar_buffer_pointer(
        allocated_bytes, "allocated_bytes", {"int64", "uint64"}, _ULL_P)
    return int(_LIBRARY.applyMultigridStrictVCycleQcu(
        _pointer(full_out), _pointer(full_rhs), _pointer(set_ptrs),
        _pointer(params), start_level, allocated_pointer))


def applyMultigridStrictInitQcu(set_ptrs, params, start_level,
                                allocated_bytes) -> int:
    """Initialize the reusable strict hierarchy in its fixed reserved slot.

    Unlike an ordinary transaction, the strict setup remains live across many
    operation/getter calls and ``_SET_INDEX_`` must remain fixed. Tear it down
    with :func:`applyMultigridStrictEndQcu` and then the enclosing
    :func:`applyEndQcu`.
    """
    allocated_pointer = _scalar_buffer_pointer(
        allocated_bytes, "allocated_bytes", {"int64", "uint64"}, _ULL_P)
    return int(_LIBRARY.applyMultigridStrictInitQcu(
        _pointer(set_ptrs), _pointer(params), start_level, allocated_pointer))


def applyMultigridStrictEndQcu(set_ptrs, params) -> int:
    """Release the fixed-slot strict hierarchy before ``applyEndQcu``."""
    return int(_LIBRARY.applyMultigridStrictEndQcu(
        _pointer(set_ptrs), _pointer(params)))


def applyMultigridStrictFgmresQcu(
        full_out, full_rhs, gauge, ce, coo, cei, coi, fine_null_vectors,
        set_ptrs, params, fine_dims, coarse_dims, element_bytes, restart,
        max_iter, tolerance, nu_pre, nu_post, max_workspace_bytes,
        iterations, converged, final_true_residual, allocated_bytes) -> int:
    fine_E, coarse_E = _strict_fgmres_geometry(
        full_out, full_rhs, gauge, ce, fine_null_vectors,
        fine_dims, coarse_dims)
    reference_dtype = full_rhs.dtype
    if any(field.dtype != reference_dtype for field in (gauge, ce, coo, cei, coi)):
        raise TypeError("KUPL strict FGMRES fields must share one complex dtype")
    if any(tuple(field.shape) != tuple(ce.shape) for field in (coo, cei, coi)):
        raise ValueError("KUPL strict FGMRES Clover tensor shapes must match")
    if int(element_bytes) != int(full_rhs.element_size()):
        raise ValueError("KUPL strict FGMRES element_bytes does not match rhs")

    iterations_pointer = _scalar_buffer_pointer(
        iterations, "iterations", {"int32"}, _I_P)
    converged_pointer = _scalar_buffer_pointer(
        converged, "converged", {"int32"}, _I_P)
    residual_pointer = _scalar_buffer_pointer(
        final_true_residual, "final_true_residual", {"float64"}, _D_P)
    allocated_pointer = _scalar_buffer_pointer(
        allocated_bytes, "allocated_bytes", {"int64", "uint64"}, _ULL_P)
    return int(_LIBRARY.applyMultigridStrictFgmresQcu(
        _pointer(full_out), _pointer(full_rhs), _pointer(gauge), _pointer(ce),
        _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(fine_null_vectors), _pointer(set_ptrs), _pointer(params),
        fine_E, *fine_dims, coarse_E, *coarse_dims, element_bytes, restart,
        max_iter, tolerance, nu_pre, nu_post, max_workspace_bytes,
        iterations_pointer, converged_pointer, residual_pointer,
        allocated_pointer))


def applyCloverMultigridQcu(fermion_out, fermion_in, gauge, ce, coo, cei,
                            coi, set_ptrs, params) -> None:
    _LIBRARY.applyCloverMultigridQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(gauge),
        _pointer(ce), _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params))


def verifyCloverMultigridQcu(fermion_out, fermion_in, gauge, ce, coo, cei,
                             coi, set_ptrs, params) -> int:
    return int(_LIBRARY.verifyCloverMultigridQcu(
        _pointer(fermion_out), _pointer(fermion_in), _pointer(gauge),
        _pointer(ce), _pointer(coo), _pointer(cei), _pointer(coi),
        _pointer(set_ptrs), _pointer(params)))


# ---------------------------------------------------------------------------
# High-level stout smearing
# ---------------------------------------------------------------------------

def _torch_module():
    import torch

    return torch


def _kupl_gauge_from_qcu(gauge):
    """PyQCU ``[3,3,4,x,y,z,t]`` -> KUPL ``[2,3,3,4,x,y,z,t/2]``."""
    torch = _torch_module()
    if tuple(gauge.shape[:3]) != (3, 3, 4):
        raise ValueError("KUPL stout gauge must be [3,3,4,x,y,z,t]")
    x, y, z, t = (int(value) for value in gauge.shape[3:])
    if t % 2:
        raise ValueError("KUPL stout gauge requires an even time extent")
    # The index grids must live on the gauge's device: PyQUDA-style sessions
    # set a CUDA default device, and torch.arange() would then build CUDA
    # indices while the gauge stays on CPU (observed as "indices should be
    # either on cpu or on the same device as the indexed tensor (cpu)").
    device = gauge.device
    xs, ys, zs, t2s = torch.meshgrid(
        torch.arange(x, device=device), torch.arange(y, device=device),
        torch.arange(z, device=device),
        torch.arange(t // 2, device=device), indexing="ij")
    output = torch.empty((2, 3, 3, 4, x, y, z, t // 2),
                         dtype=gauge.dtype, device=device)
    for parity in range(2):
        times = 2 * t2s + (((xs + ys + zs) & 1) ^ parity)
        output[parity] = gauge[:, :, :, xs, ys, zs, times]
    return output.contiguous()


def _qcu_gauge_from_kupl(gauge):
    """KUPL ``[2,3,3,4,x,y,z,t/2]`` -> PyQCU ``[3,3,4,x,y,z,t]``."""
    torch = _torch_module()
    if tuple(gauge.shape[:4]) != (2, 3, 3, 4):
        raise ValueError(
            "KUPL stout gauge must be [2,3,3,4,x,y,z,t/2]")
    _, _, _, _, x, y, z, ht = (int(value) for value in gauge.shape)
    device = gauge.device
    xs, ys, zs, t2s = torch.meshgrid(
        torch.arange(x, device=device), torch.arange(y, device=device),
        torch.arange(z, device=device),
        torch.arange(ht, device=device), indexing="ij")
    output = torch.empty((3, 3, 4, x, y, z, 2 * ht),
                         dtype=gauge.dtype, device=device)
    for parity in range(2):
        times = 2 * t2s + (((xs + ys + zs) & 1) ^ parity)
        output[:, :, :, xs, ys, zs, times] = gauge[parity]
    return output.contiguous()


def _stout_params(lattice, data_type: int, grid, rank: int, size: int):
    """Build the flat ``params``/``argv``/``set_ptrs`` triple for a stout call.

    Stout only reads the geometry slots: ``[0:4]`` lattice, ``[5:9]`` process
    grid, ``[10:11]`` rank/size and ``[14]`` data type.  ``_SET_PLAN_`` is set to
    the gauge plan because stout is a gauge-only transaction (see
    ``require_stout_mode()``); ``_PARITY_`` and the solver slots are unused.
    """
    import numpy as np

    params = np.zeros(58, dtype=np.int32)
    params[0:4] = lattice
    params[4] = int(np.prod(lattice))
    params[5:9] = grid
    params[9] = 0             # _PARITY_
    params[10] = int(rank)
    params[11] = int(size)
    params[13] = 0            # _MAX_ITER_
    params[14] = int(data_type)
    params[15] = 0            # _SET_INDEX_
    params[16] = -1           # _SET_PLAN_ = gauge
    params[51] = 0            # _VERBOSE_
    real_dtype = np.float32 if data_type == 2 else np.float64
    argv = np.zeros(8, dtype=real_dtype)
    argv[7] = 1.0             # _CSW_ (stout does not read it)
    return params, argv, np.zeros(define._SET_PTRS_SIZE_, dtype=np.int64)


def stout_smear(U, nstep: int = 1, rho: float = 0.12,
                support_parallel: bool = False, dir_ignore: int = 4,
                staple_convention: str = "quda"):
    """Stout-smear a PyQCU gauge field on the KUPL CPU backend.

    Signature mirrors :func:`pyqcu.torch.smear.stout_smear`:
    ``U`` is ``[3, 3, 4, x, y, z, t]``, the result has the same shape, and
    ``dir_ignore`` selects 3D/4D mode (0..3 ignore that direction, anything else
    is 4D).  ``support_parallel`` is accepted for signature parity and ignored:
    KUPL always exchanges MPI face/corner halos (rebuilt every step) because the
    rank decomposition is owned by the C++ geometry, not by the Python caller.
    """
    torch = _torch_module()
    if not isinstance(U, torch.Tensor):
        raise TypeError("KUPL stout_smear expects a torch.Tensor gauge field")
    if U.device.type != "cpu":
        raise ValueError("KUPL stout_smear requires a CPU tensor")
    if U.dtype not in (torch.complex64, torch.complex128):
        raise TypeError("KUPL stout_smear requires complex64/complex128")
    if tuple(U.shape[:3]) != (3, 3, 4) or U.dim() != 7:
        raise ValueError("KUPL stout_smear gauge must be [3,3,4,x,y,z,t]")
    nstep = int(nstep)
    if nstep < 0:
        raise ValueError("KUPL stout_smear requires nstep >= 0")
    rho = float(rho)
    dir_ignore = int(dir_ignore)
    if nstep == 0:
        return U.clone()

    lattice = tuple(int(value) for value in U.shape[3:])
    if lattice[3] % 2:
        raise ValueError("KUPL stout_smear requires an even time extent")
    contiguous = U if U.is_contiguous() else U.contiguous()
    compressed = _kupl_gauge_from_qcu(contiguous)
    output = torch.empty_like(compressed)

    from mpi4py import MPI

    try:
        from pyqcu.tools import give_grid_size
    except ImportError as exc:  # pragma: no cover - repository guarantee
        raise RuntimeError("pyqcu.tools.give_grid_size is unavailable") from exc
    grid = [int(value) for value in give_grid_size()]
    data_type = 2 if contiguous.dtype == torch.complex64 else 3
    params, argv, set_ptrs = _stout_params(
        lattice, data_type, grid, MPI.COMM_WORLD.Get_rank(),
        MPI.COMM_WORLD.Get_size())

    params_tensor = torch.from_numpy(params)
    argv_tensor = torch.from_numpy(argv)
    set_ptrs_tensor = torch.from_numpy(set_ptrs)
    applyInitQcu(set_ptrs_tensor, params_tensor, argv_tensor)
    try:
        applyStoutSmearQcu(output, compressed, set_ptrs_tensor, params_tensor,
                           nstep, rho, dir_ignore, staple_convention)
    finally:
        applyEndQcu(set_ptrs_tensor, params_tensor)
    return _qcu_gauge_from_kupl(output)


__all__ = [name for name in globals() if name.endswith("Qcu")] + [
    "stout_smear", "library_path"]
