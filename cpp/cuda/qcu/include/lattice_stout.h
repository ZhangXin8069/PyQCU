#ifndef _LATTICE_STOUT_H
#define _LATTICE_STOUT_H
// Stout smearing of the gauge field (CUDA/DCU backend).
//
// The math is the one documented in `docs/stout_smear.md` and implemented on
// the reference backends in `pyqcu/torch/smear/_stout.py` (reference) and
// `cpp/kupl/qcu/src/lattice_stout.cpp` (must match the reference bit for
// bit up to floating-point rounding).
//
// Layout: the entry point consumes the canonical parity-compressed gauge
// buffer `[2, 3, 3, 4, X, Y, Z, T/2]` used by every other CUDA entry point
// (`LatticeSet` divides `_LAT_T_` by two in `give()` and stores
// `_LAT_XYZT_ = X*Y*Z*(T/2)` half sites).  The time extent therefore has to be
// even, exactly as on the KUPL side.
//
// `dir_ignore` follows QUDA and `_stout.py`: 0..3 ignore that direction (3D
// smearing; the ignored link is copied through unchanged), any other value is
// 4D.  `quda_staple` selects the forward/backward conjugate factor:
//   true  -> the full adjoint `U_nu^dagger` (gauge covariant; pass this)
//   false -> the elementwise conjugate `conj(U_nu)` (historical, NOT covariant)
// Both factors must switch together; changing only one leaves the staple split
// between the two conventions (measured 1.6e-01 residual on KUPL).
//
// Multi-rank: NOT implemented.  The kernel wraps every hop inside the local
// lattice, so a decomposed field would smear across rank boundaries with the
// wrong neighbour.  `apply_stout_smear` throws unless the process-grid product
// is 1 (a serial rank inside a larger world is fine, exactly like the
// `serial_local_context` path of `LatticeSet`).
namespace qcu {
template <typename T>
void apply_stout_smear(void *gauge_out, void *gauge_in, void *set_ptr,
                       int nstep, T rho, int dir_ignore, bool quda_staple);
} // namespace qcu
#endif
