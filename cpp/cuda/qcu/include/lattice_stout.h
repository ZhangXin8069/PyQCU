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
// Multi-rank: implemented through the gauge face/corner halos.  On a
// decomposed process grid `apply_stout_smear` calls
// `LatticeCloverDslash::_make_mpi(gauge, compute_clover=false)` before every
// step, which fills `device_u_1dim_recv_vec` / `device_u_2dim_recv_vec` with
// the rank-neighbour faces and corners of the *current* gauge, and the kernel
// reads out-of-rank links from those buffers instead of wrapping locally.
// `LatticeSet` allocates them for the gauge-only plan (-1) when the grid is
// decomposed (`owns_gauge_halo_`).  Local extents must be even (the raw
// neighbour parity uses (x+y+z)&1 on the unwrapped coordinate); the entry
// point throws otherwise.  `PYQCU_CUDA_STOUT_GHOST_PATCH=1` on the Python side
// still selects the padded-patch reference path.
namespace qcu {
template <typename T>
void apply_stout_smear(void *gauge_out, void *gauge_in, void *set_ptr,
                       int nstep, T rho, int dir_ignore, bool quda_staple);
} // namespace qcu
#endif
