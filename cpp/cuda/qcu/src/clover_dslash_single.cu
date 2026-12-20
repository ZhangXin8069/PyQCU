#include "../include/qcu.h"
#pragma optimize(5)
namespace qcu {
// ALGORITHM-NOTE (2026-12-18): This file contains the Clover onsite kernel
// family for single rank (and the single-GPU multi-rank debug fallback). The
// Clover term is defined as
//   A(x) = I + T(x),  T = -kappa*csw/8 * Σ_{μ<ν} σ_{μν} F_{μν}(x)
// (u0=1 convention; host passes kappa*csw, the kernel multiplies by -0.125. F is
// the anti-Hermitian clover field strength, with the 6 μ<ν planes formed from
// gauge plaquettes, see make_clover); this matches the coefficient conventions
// of KUPL `lattice_clover_dslash.cpp`, Torch `_clover.py` (u0=1), and PyQUDA
// (coefficient -κ·csw/8; csw=0 must give exactly the identity matrix).
// This file implements four specializations:
//   1. `make_clover` / `make_clover_all` (multi.cu): build the 6 planes per
//      site; single rank reads gauge directly; multi-rank prefetches face/corner
//      halos in clover_dslash_comm.cu.
//   2. `inverse_clover`: in-place 12x12 [A|I] Gauss-Jordan (no pivoting;
//      too-small/singular pivots are handled numerically by the caller/NaN
//      checks -- unlike KUPL's two 6x6 blocks with partial pivoting, but the
//      mathematical inverse is identical; when comparing inverses c64 rounding
//      can differ by ~1e-7).
//   3. Generic 12x12 `give_clover*` and the 6x6 block specialization `*_block`:
//      `check_clover_block_diagonal` scans each site's off-blocks once at solve
//      init (rows 0..5 x cols 6..11 and rows 6..11 x cols 0..5, 72 complexes/site
//      total); any nonzero/NaN atomically sets a flag and automatically falls
//      back to full 12x12. Never assume `make_clover`'s sparsity structure
//      (externally supplied generic Clover matrices must also work).
//   4. compact 36-complex storage (later in this file): exploits the Hermitian
//      symmetry of the two 6x6 chiral blocks, storing only 6 diagonal reals
//      (packed as 3 complexes) + 15 upper-triangular complexes = 18 complexes/
//      block = 36 complexes/site (full 12x12 is 144, block is 72). Packaging
//      reads the caller's block-diagonal Clover once; afterwards all MatVecs go
//      through `give_clover_compact_block`/`give_clover_compact_subtract` etc.;
//      `PYQCU_CLOVER_COMPACT=0` disables it.
// Modifying any coefficient/sign/plane order directly changes three-backend
// Clover numerical consistency; before comparisons confirm the kappa scalar
// precision (Torch needs float64 scalars to avoid the 2^-27 bias).
template <typename T>
__global__ void make_clover(void *device_U, void *device_clover,
                            void *device_params, T clover_coefficient) {
  // ALGORITHM-NOTE: one thread per parity-compressed site (lat_4dim includes
  // both parities).  Loops over 6 μ<ν planes, each assembling 4 gauge
  // plaquette legs from the parity-split gauge field (`_LAT_CCD_` = [parity]
  // offset), accumulating σ_{μν}⊗F into the 12×12 onsite block; adds I at
  // the end.  The host passes `clover_coefficient = kappa*csw`
  // (LatticeSet::clover_coefficient()); the kernel applies `* -0.125 ≡ / -8`
  // so the total factor is `-kappa*csw/8`.  Do not fold another kappa/csw
  // factor into the host or kernel side (would double-count).
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int parity = idx;
  int *params = static_cast<int *>(device_params);
  int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  if (idx >= lat_xyzt) return;
  int move0;
  int move1;
  move0 = lat_y * lat_z * lat_t;
  int x = parity / move0;
  parity -= x * move0;
  move0 = lat_z * lat_t;
  int y = parity / move0;
  parity -= y * move0;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  parity = params[_PARITY_];
  int move_wards[_WARDS_];
  move_backward(move_wards[_B_X_], x, lat_x);
  move_backward(move_wards[_B_Y_], y, lat_y);
  move_backward(move_wards[_B_Z_], z, lat_z);
  move_backward_t(move_wards[_B_T_], t, lat_t, eo, parity);
  move_forward(move_wards[_F_X_], x, lat_x);
  move_forward(move_wards[_F_Y_], y, lat_y);
  move_forward(move_wards[_F_Z_], z, lat_z);
  move_forward_t(move_wards[_F_T_], t, lat_t, eo, parity);
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> *origin_U =
      ((static_cast<LatticeComplex<T> *>(device_U)) + idx);
  LatticeComplex<T> *origin_clover =
      ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp1[_LAT_CC_];
  LatticeComplex<T> tmp2[_LAT_CC_];
  LatticeComplex<T> tmp3[_LAT_CC_];
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> clover[_LAT_SCSC_];
  // sigmaF
  {
    get_vals(clover, zero, _LAT_SCSC_);
    get_vals(tmp1, zero, _LAT_CC_);
    get_vals(tmp2, zero, _LAT_CC_);
  }
  // XY
  get_vals(U, zero, _LAT_CC_);
  {
    //// x,y,z,t;x
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x+1,y,z,t;y
    move0 = move_wards[_F_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y+1,z,t;x;dag
    move0 = move_wards[_F_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;y;dag
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t;y
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x-1,y+1,z,t;x;dag
    move0 = move_wards[_B_X_];
    move1 = move_wards[_F_Y_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_z * lat_t +
             (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x-1,y,z,t;y;dag
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x-1,y,z,t;x
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x-1,y,z,t;x;dag
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x-1,y-1,z,t;y;dag
    move0 = move_wards[_B_X_];
    move1 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_z * lat_t +
             (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x-1,y-1,z,t;x
    move0 = move_wards[_B_X_];
    move1 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_z * lat_t +
             (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y-1,z,t;y
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y-1,z,t;y;dag
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y-1,z,t;x
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x+1,y-1,z,t;y
    move0 = move_wards[_F_X_];
    move1 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_z * lat_t +
             (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;x;dag
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        clover[c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[39 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_i();
        clover[78 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[117 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_i();
      }
    }
  }
  // XZ
  get_vals(U, zero, _LAT_CC_);
  {
    //// x,y,z,t;x
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x+1,y,z,t;z
    move0 = move_wards[_F_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z+1,t;x;dag
    move0 = move_wards[_F_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;z;dag
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t;z
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x-1,y,z+1,t;x;dag
    move0 = move_wards[_B_X_];
    move1 = move_wards[_F_Z_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_t +
             (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x-1,y,z,t;z;dag
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x-1,y,z,t;x
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x-1,y,z,t;x;dag
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x-1,y,z-1,t;z;dag
    move0 = move_wards[_B_X_];
    move1 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_t +
             (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x-1,y,z-1,t;x
    move0 = move_wards[_B_X_];
    move1 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_t +
             (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z-1,t;z
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z-1,t;z;dag
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z-1,t;x
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x+1,y,z-1,t;z
    move0 = move_wards[_F_X_];
    move1 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 * lat_t +
             (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;x;dag
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        clover[_LAT_C_ + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_minus();
        clover[36 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj());
        clover[81 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_minus();
        clover[114 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj());
      }
    }
  }
  // XT
  get_vals(U, zero, _LAT_CC_);
  {
    //// x,y,z,t;x
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x+1,y,z,t;t
    move0 = move_wards[_F_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z,t+1;x;dag
    move0 = move_wards[_F_T_];
    tmp_U = (origin_U + move0 + (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;t;dag
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t;t
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x-1,y,z,t+1;x;dag
    move0 = move_wards[_B_X_];
    move1 = move_wards[_F_T_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 +
             (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x-1,y,z,t;t;dag
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x-1,y,z,t;x
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x-1,y,z,t;x;dag
    move0 = move_wards[_B_X_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t +
             (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x-1,y,z,t-1;t;dag
    move0 = move_wards[_B_X_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 +
             (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x-1,y,z,t-1;x
    move0 = move_wards[_B_X_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 +
             (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t-1;t
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t-1;t;dag
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z,t-1;x
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x+1,y,z,t-1;t
    move0 = move_wards[_F_X_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_y * lat_z * lat_t + move1 +
             (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;x;dag
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        clover[_LAT_C_ + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_i();
        clover[36 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_i();
        clover[81 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[114 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
      }
    }
  }
  // YZ
  get_vals(U, zero, _LAT_CC_);
  {
    //// x,y,z,t;y
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y+1,z,t;z
    move0 = move_wards[_F_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z+1,t;y;dag
    move0 = move_wards[_F_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;z;dag
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t;z
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y-1,z+1,t;y;dag
    move0 = move_wards[_B_Y_];
    move1 = move_wards[_F_Z_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 * lat_t +
             (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y-1,z,t;z;dag
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y-1,z,t;y
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y-1,z,t;y;dag
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y-1,z-1,t;z;dag
    move0 = move_wards[_B_Y_];
    move1 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 * lat_t +
             (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y-1,z-1,t;y
    move0 = move_wards[_B_Y_];
    move1 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 * lat_t +
             (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z-1,t;z
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z-1,t;z;dag
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z-1,t;y
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y+1,z-1,t;z
    move0 = move_wards[_F_Y_];
    move1 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 * lat_t +
             (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;y;dag
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        clover[_LAT_C_ + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[36 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[81 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[114 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
      }
    }
  }
  // YT
  get_vals(U, zero, _LAT_CC_);
  {
    //// x,y,z,t;y
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y+1,z,t;t
    move0 = move_wards[_F_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z,t+1;y;dag
    move0 = move_wards[_F_T_];
    tmp_U = (origin_U + move0 + (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;t;dag
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t;t
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y-1,z,t+1;y;dag
    move0 = move_wards[_B_Y_];
    move1 = move_wards[_F_T_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 +
             (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y-1,z,t;t;dag
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y-1,z,t;y
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y-1,z,t;y;dag
    move0 = move_wards[_B_Y_];
    tmp_U = (origin_U + move0 * lat_z * lat_t +
             (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y-1,z,t-1;t;dag
    move0 = move_wards[_B_Y_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 +
             (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y-1,z,t-1;y
    move0 = move_wards[_B_Y_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 +
             (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t-1;t
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t-1;t;dag
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z,t-1;y
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y+1,z,t-1;t
    move0 = move_wards[_F_Y_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_z * lat_t + move1 +
             (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;y;dag
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        clover[_LAT_C_ + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_minus();
        clover[36 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj());
        clover[81 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj());
        clover[114 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_minus();
      }
    }
  }
  // ZT
  get_vals(U, zero, _LAT_CC_);
  {
    //// x,y,z,t;z
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z+1,t;t
    move0 = move_wards[_F_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z,t+1;z;dag
    move0 = move_wards[_F_T_];
    tmp_U = (origin_U + move0 + (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;t;dag
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t;t
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z-1,t+1;z;dag
    move0 = move_wards[_B_Z_];
    move1 = move_wards[_F_T_];
    tmp_U = (origin_U + move0 * lat_t + move1 +
             (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z-1,t;t;dag
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z-1,t;z
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z-1,t;z;dag
    move0 = move_wards[_B_Z_];
    tmp_U = (origin_U + move0 * lat_t +
             (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z-1,t-1;t;dag
    move0 = move_wards[_B_Z_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_t + move1 +
             (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_dag(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z-1,t-1;z
    move0 = move_wards[_B_Z_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_t + move1 +
             (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t-1;t
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    //// x,y,z,t-1;t;dag
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    //// x,y,z,t-1;z
    move0 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 + (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
    get_u(tmp2, tmp_U, lat_xyzt);
    mult_u_dag_none(tmp0, tmp1, tmp2, tmp3, zero);
  }
  {
    //// x,y,z+1,t-1;t
    move0 = move_wards[_F_Z_];
    move1 = move_wards[_B_T_];
    tmp_U = (origin_U + move0 * lat_t + move1 +
             (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_none(tmp0, tmp3, tmp1, tmp2, zero);
  }
  {
    //// x,y,z,t;z;dag
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(tmp1, tmp_U, lat_xyzt);
    mult_u_none_dag(tmp0, tmp2, tmp1, tmp3, zero);
  }
  add_vals(U, tmp3, _LAT_CC_);
  {
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        clover[c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_i();
        clover[39 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[78 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj())
                .multi_minus_i();
        clover[117 + c0 * _LAT_SC_ + c1] +=
            (U[c0 * _LAT_C_ + c1] - U[c1 * _LAT_C_ + c0].conj()).multi_i();
      }
    }
  }
  {
    // A = 1 + T, with T proportional to kappa * csw.
    LatticeComplex<T> one(1.0, 0);
    for (int i = 0; i < _LAT_SCSC_; i++) {
      clover[i] *= -clover_coefficient * 0.125;
    }
    for (int i = 0; i < _LAT_SC_; i++) {
      clover[i * 13] += one;
    }
  }
  give_clr(origin_clover, clover, lat_xyzt);
}
template <typename T>
__global__ void inverse_clover(void *device_clover, void *device_params) {
  // SPECIALIZATION-NOTE: in-place 12×12 Gauss-Jordan per site, no pivoting
  // (`_inverse` in clover_dslash.h).  Same mathematical inverse as KUPL's
  // partial-pivot 6×6 block Gauss-Jordan and Torch's batched torch.linalg_inv,
  // but c64 near-singular sites can differ at rounding level.  A failed pivot
  // is not silently masked; callers rely on final-precision true residual.
  LatticeComplex<T> *origin_clover;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
  }
  {
    LatticeComplex<T> pivot;
    LatticeComplex<T> factor;
    LatticeComplex<T> clover[_LAT_SCSC_];
    LatticeComplex<T> augmented_clover[_LAT_SCSC_ * _BF_];
    get_clr(clover, origin_clover, lat_xyzt);
    _inverse(clover, clover, augmented_clover, pivot, factor, _LAT_SC_);
    give_clr(origin_clover, clover, lat_xyzt);
  }
}
template <typename T>
__global__ void check_clover_block_diagonal(const void *device_clover,
                                            void *device_params, int *flag) {
  // SPECIALIZATION-NOTE (runtime block-diagonal gate): scans only the two
  // 6×6 off-diagonal blocks of each parity-compressed site; any nonzero or
  // NaN element sets *flag=1 (atomicExch) so callers fall back to the full
  // 12×12 kernels.  This is the single safety check that lets the 6×6 and
  // compact kernels assume a chiral block structure; do NOT remove it or
  // replace it with a compile-time assumption (external Clover matrices may
  // be dense 12×12).
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int *params = static_cast<const int *>(device_params);
  const int lat_xyzt = params[_LAT_XYZT_];
  const int half_sites = lat_xyzt / 2;
  if (idx >= half_sites) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  bool off_diagonal_nonzero = false;
  for (int row = 0; row < 6 && !off_diagonal_nonzero; ++row) {
    for (int column = 6; column < _LAT_SC_; ++column) {
      const LatticeComplex<T> value =
          clover[(row * _LAT_SC_ + column) * lat_xyzt];
      if (value.real() != T(0) || value.imag() != T(0)) {
        off_diagonal_nonzero = true;
        break;
      }
    }
  }
  for (int row = 6; row < _LAT_SC_ && !off_diagonal_nonzero; ++row) {
    for (int column = 0; column < 6; ++column) {
      const LatticeComplex<T> value =
          clover[(row * _LAT_SC_ + column) * lat_xyzt];
      if (value.real() != T(0) || value.imag() != T(0)) {
        off_diagonal_nonzero = true;
        break;
      }
    }
  }
  if (off_diagonal_nonzero) atomicExch(flag, 1);
}
template <typename T>
__global__ void give_clover(void *device_clover, void *device_dest,
                            void *device_params) {
  LatticeComplex<T> *origin_clover;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> dest[_LAT_SC_];
    get_src(dest, origin_dest, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = 0; column < _LAT_SC_; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 dest[column];
      }
      origin_dest[row * lat_xyzt] = value;
    }
  }
}
template <typename T>
__global__ void give_clover_block(void *device_clover, void *device_dest,
                                  void *device_params) {
  // SPECIALIZATION-NOTE (6×6 block Clover multiply): row r only contracts
  // columns [6*(r/6), 6*(r/6)+6); the other 72 entries are structural zeros
  // guaranteed by the block-diagonal probe.  When the inverse/Clover has been
  // packed compactly, give_clover_compact_block is even smaller (36 complex
  // vs 144/72 per site).  Numerically identical to give_clover up to the
  // skipped zero terms / summation order.
  LatticeComplex<T> *origin_clover;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> dest[_LAT_SC_];
    get_src(dest, origin_dest, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      const int column_base = (row / 6) * 6;
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = column_base; column < column_base + 6; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 dest[column];
      }
      origin_dest[row * lat_xyzt] = value;
    }
  }
}
template <typename T>
__global__ void give_clover_to(void *device_clover, const void *device_src,
                               void *device_dest, void *device_params) {
  LatticeComplex<T> *origin_clover;
  const LatticeComplex<T> *origin_src;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_src =
        ((static_cast<const LatticeComplex<T> *>(device_src)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> src[_LAT_SC_];
    get_src(src, origin_src, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = 0; column < _LAT_SC_; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 src[column];
      }
      origin_dest[row * lat_xyzt] = value;
    }
  }
}
template <typename T>
__global__ void give_clover_to_block(void *device_clover,
                                     const void *device_src,
                                     void *device_dest, void *device_params) {
  LatticeComplex<T> *origin_clover;
  const LatticeComplex<T> *origin_src;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_src =
        ((static_cast<const LatticeComplex<T> *>(device_src)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> src[_LAT_SC_];
    get_src(src, origin_src, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      const int column_base = (row / 6) * 6;
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = column_base; column < column_base + 6; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 src[column];
      }
      origin_dest[row * lat_xyzt] = value;
    }
  }
}
template <typename T>
__global__ void give_clover_subtract(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params) {
  LatticeComplex<T> *origin_clover;
  const LatticeComplex<T> *origin_src;
  const LatticeComplex<T> *origin_subtract;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_src =
        ((static_cast<const LatticeComplex<T> *>(device_src)) + idx);
    origin_subtract =
        ((static_cast<const LatticeComplex<T> *>(device_subtract)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> src[_LAT_SC_];
    get_src(src, origin_src, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = 0; column < _LAT_SC_; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 src[column];
      }
      origin_dest[row * lat_xyzt] =
          value - origin_subtract[row * lat_xyzt] * scale;
    }
  }
}
template <typename T>
__global__ void give_clover_subtract_block(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params) {
  LatticeComplex<T> *origin_clover;
  const LatticeComplex<T> *origin_src;
  const LatticeComplex<T> *origin_subtract;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_src =
        ((static_cast<const LatticeComplex<T> *>(device_src)) + idx);
    origin_subtract =
        ((static_cast<const LatticeComplex<T> *>(device_subtract)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> src[_LAT_SC_];
    get_src(src, origin_src, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      const int column_base = (row / 6) * 6;
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = column_base; column < column_base + 6; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 src[column];
      }
      origin_dest[row * lat_xyzt] =
          value - origin_subtract[row * lat_xyzt] * scale;
    }
  }
}
template <typename T>
__global__ void give_clover_inv_subtract(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params) {
  LatticeComplex<T> *origin_clover;
  const LatticeComplex<T> *origin_src;
  const LatticeComplex<T> *origin_subtract;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_src =
        ((static_cast<const LatticeComplex<T> *>(device_src)) + idx);
    origin_subtract =
        ((static_cast<const LatticeComplex<T> *>(device_subtract)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> subtract[_LAT_SC_];
    get_src(subtract, origin_subtract, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = 0; column < _LAT_SC_; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 subtract[column];
      }
      origin_dest[row * lat_xyzt] =
          origin_src[row * lat_xyzt] - value * scale;
    }
  }
}
template <typename T>
__global__ void give_clover_inv_subtract_block(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params) {
  LatticeComplex<T> *origin_clover;
  const LatticeComplex<T> *origin_src;
  const LatticeComplex<T> *origin_subtract;
  LatticeComplex<T> *origin_dest;
  int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= lat_xyzt) return;
    origin_clover = ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    origin_src =
        ((static_cast<const LatticeComplex<T> *>(device_src)) + idx);
    origin_subtract =
        ((static_cast<const LatticeComplex<T> *>(device_subtract)) + idx);
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  }
  {
    LatticeComplex<T> subtract[_LAT_SC_];
    get_src(subtract, origin_subtract, lat_xyzt);
    for (int row = 0; row < _LAT_SC_; ++row) {
      const int column_base = (row / 6) * 6;
      LatticeComplex<T> value(0.0, 0.0);
      for (int column = column_base; column < column_base + 6; ++column) {
        value += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                 subtract[column];
      }
      origin_dest[row * lat_xyzt] =
          origin_src[row * lat_xyzt] - value * scale;
    }
  }
}
// ---------------------------------------------------------------------------
// Hermitian-compressed block-diagonal Clover support (2026-12-16).
//
// Each 6x6 chiral block is Hermitian for the standard Clover operator and its
// inverse, so only 6 diagonal reals (packed as 3 complex) and the 15 complex
// upper-triangle entries are stored: 18 complex per block, 36 per site.
// Packing reads the caller's full 12x12 block-diagonal field once per solve.
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ LatticeComplex<T> compact_clover_entry(
    const LatticeComplex<T> *base, int lat_xyzt, int block, int r, int c) {
  // SPECIALIZATION-NOTE (compact Hermitian 6×6 blocks): each chiral 6×6
  // block of the Clover operator / inverse is Hermitian, stored as 3 complex
  // diagonal pairs (6 reals) + 15 complex upper-triangle entries = 18 complex
  // per block, 36 complex/site.  Lower triangle entries are conj(upper).
  // Packing (pack_clover_compact) is done once per solve from the caller's
  // full block-diagonal field; the unpacked entry helper is shared by all
  // compact give kernels.  Only valid when the block-diagonal probe passed.
  if (r == c) {
    const LatticeComplex<T> packed = base[(block * 18 + (r >> 1)) * lat_xyzt];
    return LatticeComplex<T>((r & 1) ? packed._data.y : packed._data.x, T(0));
  }
  if (r < c) {
    const int off = 3 + r * 5 - (r * (r - 1)) / 2 + (c - r - 1);
    return base[(block * 18 + off) * lat_xyzt];
  }
  const int off = 3 + c * 5 - (c * (c - 1)) / 2 + (r - c - 1);
  return base[(block * 18 + off) * lat_xyzt].conj();
}
template <typename DstT, typename SrcT>
__global__ void pack_clover_compact(const void *device_src, void *device_dst,
                                    void *device_params) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  if (idx >= lat_xyzt) return;
  const LatticeComplex<SrcT> *src =
      static_cast<const LatticeComplex<SrcT> *>(device_src) + idx;
  LatticeComplex<DstT> *dst =
      static_cast<LatticeComplex<DstT> *>(device_dst) + idx;
#pragma unroll
  for (int block = 0; block < 2; ++block) {
    const int row_base = block * 6;
#pragma unroll
    for (int r = 0; r < 6; r += 2) {
      const SrcT d0 = src[((row_base + r) * _LAT_SC_ + row_base + r) * lat_xyzt]._data.x;
      const SrcT d1 = src[((row_base + r + 1) * _LAT_SC_ + row_base + r + 1) * lat_xyzt]._data.x;
      dst[(block * 18 + (r >> 1)) * lat_xyzt] =
          LatticeComplex<DstT>(static_cast<DstT>(d0), static_cast<DstT>(d1));
    }
    int pos = 3;
#pragma unroll
    for (int r = 0; r < 6; ++r) {
#pragma unroll
      for (int c = r + 1; c < 6; ++c) {
        const LatticeComplex<SrcT> v =
            src[((row_base + r) * _LAT_SC_ + row_base + c) * lat_xyzt];
        dst[(block * 18 + pos) * lat_xyzt] = LatticeComplex<DstT>(
            static_cast<DstT>(v._data.x), static_cast<DstT>(v._data.y));
        ++pos;
      }
    }
  }
}
template <typename T>
__global__ void give_clover_compact_block(void *device_clover,
                                          void *device_dest,
                                          void *device_params) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  if (idx >= lat_xyzt) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  LatticeComplex<T> *dest = static_cast<LatticeComplex<T> *>(device_dest) + idx;
  LatticeComplex<T> vec[_LAT_SC_];
  get_src(vec, dest, lat_xyzt);
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += compact_clover_entry(clover, lat_xyzt, block, r, c) *
               vec[block * 6 + c];
    }
    dest[row * lat_xyzt] = value;
  }
}
template <typename T>
__global__ void give_clover_to_compact_block(void *device_clover,
                                            const void *device_src,
                                            void *device_dest,
                                            void *device_params) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  if (idx >= lat_xyzt) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(device_src) + idx;
  LatticeComplex<T> *dest = static_cast<LatticeComplex<T> *>(device_dest) + idx;
  LatticeComplex<T> vec[_LAT_SC_];
  get_src(vec, src, lat_xyzt);
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += compact_clover_entry(clover, lat_xyzt, block, r, c) *
               vec[block * 6 + c];
    }
    dest[row * lat_xyzt] = value;
  }
}
template <typename T>
__global__ void give_clover_compact_subtract(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  if (idx >= lat_xyzt) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(device_src) + idx;
  const LatticeComplex<T> *subtract =
      static_cast<const LatticeComplex<T> *>(device_subtract) + idx;
  LatticeComplex<T> *dest = static_cast<LatticeComplex<T> *>(device_dest) + idx;
  LatticeComplex<T> vec[_LAT_SC_];
  get_src(vec, subtract, lat_xyzt);
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += compact_clover_entry(clover, lat_xyzt, block, r, c) *
               vec[block * 6 + c];
    }
    dest[row * lat_xyzt] = src[row * lat_xyzt] - value * scale;
  }
}
template <typename T>
__global__ void give_clover_with_subtract_compact(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int lat_xyzt = static_cast<int *>(device_params)[_LAT_XYZT_];
  if (idx >= lat_xyzt) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(device_src) + idx;
  const LatticeComplex<T> *subtract =
      static_cast<const LatticeComplex<T> *>(device_subtract) + idx;
  LatticeComplex<T> *dest = static_cast<LatticeComplex<T> *>(device_dest) + idx;
  LatticeComplex<T> vec[_LAT_SC_];
  get_src(vec, src, lat_xyzt);
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += compact_clover_entry(clover, lat_xyzt, block, r, c) *
               vec[block * 6 + c];
    }
    dest[row * lat_xyzt] = value - subtract[row * lat_xyzt] * scale;
  }
}
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void make_clover<double>(void *device_U,
                                             void *device_clover,
                                             void *device_params, double T);
template __global__ void inverse_clover<double>(void *device_clover,
                                                void *device_params);
template __global__ void check_clover_block_diagonal<double>(
    const void *device_clover, void *device_params, int *flag);
template __global__ void give_clover<double>(void *device_clover,
                                             void *device_dest,
                                             void *device_params);
template __global__ void give_clover_block<double>(void *device_clover,
                                                   void *device_dest,
                                                   void *device_params);
template __global__ void give_clover_to<double>(
    void *device_clover, const void *device_src, void *device_dest,
    void *device_params);
template __global__ void give_clover_to_block<double>(
    void *device_clover, const void *device_src, void *device_dest,
    void *device_params);
template __global__ void give_clover_subtract<double>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, double scale, void *device_params);
template __global__ void give_clover_subtract_block<double>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, double scale, void *device_params);
template __global__ void give_clover_inv_subtract<double>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, double scale, void *device_params);
template __global__ void give_clover_inv_subtract_block<double>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, double scale, void *device_params);
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void make_clover<float>(void *device_U, void *device_clover,
                                            void *device_params, float T);
template __global__ void inverse_clover<float>(void *device_clover,
                                               void *device_params);
template __global__ void check_clover_block_diagonal<float>(
    const void *device_clover, void *device_params, int *flag);
template __global__ void
give_clover<float>(void *device_clover, void *device_dest, void *device_params);
template __global__ void give_clover_block<float>(void *device_clover,
                                                  void *device_dest,
                                                  void *device_params);
template __global__ void give_clover_to<float>(
    void *device_clover, const void *device_src, void *device_dest,
    void *device_params);
template __global__ void give_clover_to_block<float>(
    void *device_clover, const void *device_src, void *device_dest,
    void *device_params);
template __global__ void give_clover_subtract<float>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, float scale, void *device_params);
template __global__ void give_clover_subtract_block<float>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, float scale, void *device_params);
template __global__ void give_clover_inv_subtract<float>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, float scale, void *device_params);
template __global__ void give_clover_inv_subtract_block<float>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, float scale, void *device_params);
template __global__ void pack_clover_compact<double, double>(
    const void *device_src, void *device_dst, void *device_params);
template __global__ void pack_clover_compact<float, double>(
    const void *device_src, void *device_dst, void *device_params);
template __global__ void pack_clover_compact<float, float>(
    const void *device_src, void *device_dst, void *device_params);
template __global__ void give_clover_compact_block<double>(
    void *device_clover, void *device_dest, void *device_params);
template __global__ void give_clover_compact_block<float>(
    void *device_clover, void *device_dest, void *device_params);
template __global__ void give_clover_to_compact_block<double>(
    void *device_clover, const void *device_src, void *device_dest,
    void *device_params);
template __global__ void give_clover_to_compact_block<float>(
    void *device_clover, const void *device_src, void *device_dest,
    void *device_params);
template __global__ void give_clover_compact_subtract<double>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, double scale, void *device_params);
template __global__ void give_clover_compact_subtract<float>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, float scale, void *device_params);
template __global__ void give_clover_with_subtract_compact<double>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, double scale, void *device_params);
template __global__ void give_clover_with_subtract_compact<float>(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, float scale, void *device_params);
} // namespace qcu
