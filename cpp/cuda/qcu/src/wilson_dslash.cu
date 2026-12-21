#include "../include/qcu.h"
#pragma optimize(5)
namespace qcu {
// ALGORITHM-NOTE (2026-12-18): Wilson kernel family (this file implements the
// kernels: compile-time direction macro combinations, fused/split paths, phase
// template switches, and halo send/recv packing).
//   * `wilson_dslash<T, ApplyClover, HopPhase>`: single-rank (or
//     `_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_`) all-site fused kernel; one
//     launch performs all 8 hops (x/y/z/t forward and backward). Each direction
//     applies `(1∓γ_μ)` to the source then multiplies by the gauge; gauge is
//     stored as 6-complex compressed (third row reconstructed by cross product,
//     see `get_u`/`U` layout, saving 1/3 bandwidth at the cost of 6 extra complex
//     multiplies per hop). With `ApplyClover=true`, the Clover onsite term (or
//     already-inverted A_ee^{-1}) is fused into the same thread, saving one full
//     field read/write; `block_diagonal` selects the 6x6 block specialization or
//     the generic 12x12 matrix.
//     `HopPhase` compile-time template: when false, hop sign is always +1 (does
//     not read params 58..65), bit-identical to the old version; when true,
//     global-boundary hops negate the neighbour according to sign (boundary
//     phase in include/boundary_phase.h, position specified by `_HOP_POS_BASE_`;
//     tagged-window boundaries can lie inside the window).
//   * `wilson_dslash_inside`: with multiple ranks, computes all local hops that
//     do not cross ranks on the main stream (including local x/y/z wraps; the t
//     direction uses a separate recv kernel even when grid_t=1);
//     `wilson_dslash_<dir>_send` / `_recv` pack/unpack a single face per
//     direction (transferring only `_LAT_HALF_SC_=6` spinor components, halving
//     bandwidth). The old split path put sends on a separate `stream_dims[dir]`
//     for parallelism; since 2026-12-16 the single-stream fast path puts both
//     send/inside on the main stream, with D2H/H2D overlapped using a dedicated
//     copy stream + events (see run_mpi comments in lattice_wilson_dslash.h).
//     recv is called after MPI completes; the receive kernel is templated on
//     HopPhase and applies the hop sign on boundary hops.
//   * `dagger_val = +1/-1` comes from params[_DAGGER_]: the sign of the γ5
//     Hermitian conjugation Γ5 D Γ5.
//   * gamma matrices come from common `lattice.gamma` (same algorithmic definition
//     as Torch/KUPL); the multiply-add order here differs from Torch einsum/KUPL
//     gamma pre-projection, so the three backends agree only to rounding level
//     (see docs/kupl_vs_cuda_algorithms_20261114.md §3).
// Any modification must re-verify: no-phase instances are bit-identical to the
// old build; with nontrivial phase both `<T, ..., true>` and `<T, ..., false>`
// keep correct instantiations (see run_eo_clover note in
// lattice_wilson_dslash.h).
#define __X__
#define __Y__
#define __Z__
#define __T__
template <typename T, bool ApplyClover, bool HopPhase>
__global__ void wilson_dslash(void *device_U, void *device_src,
                              void *device_dest, void *device_params,
                              void *device_clover, bool block_diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  // NOTE: 'parity' is reused as a temporary coordinate-decomposition variable.
  // The input 'idx' is decomposed into (x,y,z,t) using 'parity' as workspace,
  // then overwritten with params[_PARITY_] for its actual parity semantics.
  // This reuse avoids declaring extra registers.
  int parity = idx;
  int *params = static_cast<int *>(device_params);
  int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  if (parity >= lat_xyzt) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  // Global-boundary hop signs.  +1 means the hop reads the neighbour
  // unchanged; -1 means it wraps a global boundary in an antiperiodic
  // direction.  Under HopPhase == false every value is the literal +1,
  // so the guarded negations below compile away.
  // Hop-phase sign handling stays branchless: the conditional
  // negate_vals(src) here made DTK spill the HopPhase=true instances
  // (256 VGPR + 44 spills at c64, 575 at c128); the per-component select
  // below keeps the identical source negation order with 0 spills.
  //
  const int hop_b_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_BACK_] : 1;
  const int hop_f_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_FORWARD_] : 1;
  const int hop_b_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_BACK_] : 1;
  const int hop_f_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_FORWARD_] : 1;
  const int hop_b_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_BACK_] : 1;
  const int hop_f_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_FORWARD_] : 1;
  const int hop_b_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_BACK_] : 1;
  const int hop_f_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_FORWARD_] : 1;
                               //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *origin_U =
      ((static_cast<LatticeComplex<T> *>(device_U)) + idx);
  LatticeComplex<T> *origin_src =
      ((static_cast<LatticeComplex<T> *>(device_src)) + idx);
  LatticeComplex<T> *origin_dest =
      ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> *tmp_src;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> dest[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  // just wilson(Sum part)
#ifdef __X__
  {   // x part
    { // x-1
      move_backward(move, x, lat_x);
      tmp_U = (origin_U + move * lat_y * lat_z * lat_t +
               (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_b_x < 0) &
          (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_BACK_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp1.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp0.multi_i(dagger_val);
      }
    }
    {
      // x+1
      move_forward(move, x, lat_x);
      tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_f_x < 0) &
          (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
      }
    }
  }
#endif
#ifdef __Y__
  {   // y part
    { // y-1
      move_backward(move, y, lat_y);
      tmp_U = (origin_U + move * lat_z * lat_t +
               (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_b_y < 0) &
          (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp1.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp0.multi_none(dagger_val);
      }
    }
    {
      // y+1
      move_forward(move, y, lat_y);
      tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_f_y < 0) &
          (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
      }
    }
  }
#endif
#ifdef __Z__
  {   // z part
    { // z-1
      move_backward(move, z, lat_z);
      tmp_U = (origin_U + move * lat_t +
               (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_t);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_b_z < 0) &
          (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp0.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] += tmp1.multi_i(dagger_val);
      }
    }
    {
      // z+1
      move_forward(move, z, lat_z);
      tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_t);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_f_z < 0) &
          (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
      }
    }
  }
#endif
#ifdef __T__
  { // t part
    {
      // t-1
      move_backward_t(move, t, lat_t, eo, parity);
      tmp_U = (origin_U + move + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_b_t < 0) &
          ((2 * t + (eo ^ parity)) ==
           params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_BACK_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp0.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] += tmp1.multi_none(dagger_val);
      }
    }
    {
      // t+1
      move_forward_t(move, t, lat_t, eo, parity);
      tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move);
      get_src(src, tmp_src, lat_xyzt);
      const int negate_hop = (hop_f_t < 0) &
          ((2 * t + (eo ^ parity)) ==
           params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_FORWARD_]);
      for (int i = 0; i < _LAT_SC_; i++) {
        src[i] = negate_hop ? -src[i] : src[i];
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
      }
    }
  }
#endif
  if (ApplyClover) {
    LatticeComplex<T> *origin_clover =
        ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    LatticeComplex<T> tmp[_LAT_SC_];
    get_vals(tmp, zero, _LAT_SC_);
    // Stream one full Clover row at a time.  The generic entry point accepts
    // arbitrary caller-supplied Clover matrices, so do not assume the sparse
    // structure produced by make_clover().  Avoid materializing a 144-element
    // local array while preserving the complete 12x12 multiply.
    if (block_diagonal) {
      for (int row = 0; row < _LAT_SC_; ++row) {
        const int column_base = (row / 6) * 6;
        for (int column = column_base; column < column_base + 6; ++column) {
          tmp[row] += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                      dest[column];
        }
      }
    } else {
      for (int row = 0; row < _LAT_SC_; ++row) {
        for (int column = 0; column < _LAT_SC_; ++column) {
          tmp[row] += origin_clover[(row * _LAT_SC_ + column) * lat_xyzt] *
                      dest[column];
        }
      }
    }
    give_dest(origin_dest, tmp, lat_xyzt);
  } else {
    give_dest(origin_dest, dest, lat_xyzt);
  }
}
template <typename T, bool ApplyClover, bool HopPhase>
__global__ __launch_bounds__(256, sizeof(LatticeComplex<T>) <= 8 ? 2 : 1)
void wilson_dslash_dual(void *device_U, void *device_src0,
                                   void *device_dest0, void *device_src1,
                                   void *device_dest1, void *device_params,
                                   void *device_clover, bool block_diagonal) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  // NOTE: 'parity' is reused as a temporary coordinate-decomposition variable.
  // The input 'idx' is decomposed into (x,y,z,t) using 'parity' as workspace,
  // then overwritten with params[_PARITY_] for its actual parity semantics.
  // This reuse avoids declaring extra registers.
  int parity = idx;
  int *params = static_cast<int *>(device_params);
  int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  if (parity >= lat_xyzt) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  // Global-boundary hop signs.  +1 means the hop reads the neighbour
  // unchanged; -1 means it wraps a global boundary in an antiperiodic
  // direction.  Under HopPhase == false every value is the literal +1,
  // so the guarded negations below compile away.
  // Hop-phase sign handling stays branchless: the conditional
  // negate_vals(src) here made DTK spill the HopPhase=true instances
  // (256 VGPR + 44 spills at c64, 575 at c128); the per-component select
  // below keeps the identical source negation order with 0 spills.
  //
  const int hop_b_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_BACK_] : 1;
  const int hop_f_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_FORWARD_] : 1;
  const int hop_b_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_BACK_] : 1;
  const int hop_f_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_FORWARD_] : 1;
  const int hop_b_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_BACK_] : 1;
  const int hop_f_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_FORWARD_] : 1;
  const int hop_b_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_BACK_] : 1;
  const int hop_f_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_FORWARD_] : 1;
                               //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *origin_U =
      ((static_cast<LatticeComplex<T> *>(device_U)) + idx);
  LatticeComplex<T> *origin_src0 =
      ((static_cast<LatticeComplex<T> *>(device_src0)) + idx);
  LatticeComplex<T> *origin_src1 =
      ((static_cast<LatticeComplex<T> *>(device_src1)) + idx);
  LatticeComplex<T> *origin_dest0 =
      ((static_cast<LatticeComplex<T> *>(device_dest0)) + idx);
  LatticeComplex<T> *origin_dest1 =
      ((static_cast<LatticeComplex<T> *>(device_dest1)) + idx);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> *tmp_src;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> dest0[_LAT_SC_];
  LatticeComplex<T> dest1[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest0[i] = zero;
    dest1[i] = zero;
  }
  // just wilson(Sum part)
#ifdef __X__
  {   // x part
    {
      move_backward(move, x, lat_x);
      tmp_U = (origin_U + move * lat_y * lat_z * lat_t +
               (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move * lat_y * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp1.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp0.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move * lat_y * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp1.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp0.multi_i(dagger_val);
        }
      }
    }
    {
      // x+1
      move_forward(move, x, lat_x);
      tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move * lat_y * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move * lat_y * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
        }
      }
    }
  }
#endif
#ifdef __Y__
  {   // y part
    {
      move_backward(move, y, lat_y);
      tmp_U = (origin_U + move * lat_z * lat_t +
               (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp1.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp0.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp1.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp0.multi_none(dagger_val);
        }
      }
    }
    {
      // y+1
      move_forward(move, y, lat_y);
      tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move * lat_z * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
        }
      }
    }
  }
#endif
#ifdef __Z__
  {   // z part
    {
      move_backward(move, z, lat_z);
      tmp_U = (origin_U + move * lat_t +
               (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp0.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp1.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp0.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp1.multi_i(dagger_val);
        }
      }
    }
    {
      // z+1
      move_forward(move, z, lat_z);
      tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move * lat_t);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
        }
      }
    }
  }
#endif
#ifdef __T__
  { // t part
    {
      // t-1
      move_backward_t(move, t, lat_t, eo, parity);
      tmp_U = (origin_U + move + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp0.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp1.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_b_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp0.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp1.multi_none(dagger_val);
        }
      }
    }
    {
      // t+1
      move_forward_t(move, t, lat_t, eo, parity);
      tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src0 + move);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src1 + move);
        get_src(src, tmp_src, lat_xyzt);
        const int negate_hop = (hop_f_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
        }
      }
    }
  }
#endif
  if (ApplyClover) {
    LatticeComplex<T> *origin_clover =
        ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    LatticeComplex<T> tmp0[_LAT_SC_];
    LatticeComplex<T> tmp1[_LAT_SC_];
    get_vals(tmp0, zero, _LAT_SC_);
    get_vals(tmp1, zero, _LAT_SC_);
    // Stream one full Clover row at a time.  The generic entry point accepts
    // arbitrary caller-supplied Clover matrices, so do not assume the sparse
    // structure produced by make_clover().  Avoid materializing a 144-element
    // local array while preserving the complete 12x12 multiply.
    if (block_diagonal) {
      for (int row = 0; row < _LAT_SC_; ++row) {
        const int column_base = (row / 6) * 6;
        for (int column = column_base; column < column_base + 6; ++column) {
          const LatticeComplex<T> clover_entry =
              origin_clover[(row * _LAT_SC_ + column) * lat_xyzt];
          tmp0[row] += clover_entry * dest0[column];
          tmp1[row] += clover_entry * dest1[column];
        }
      }
    } else {
      for (int row = 0; row < _LAT_SC_; ++row) {
        for (int column = 0; column < _LAT_SC_; ++column) {
          const LatticeComplex<T> clover_entry =
              origin_clover[(row * _LAT_SC_ + column) * lat_xyzt];
          tmp0[row] += clover_entry * dest0[column];
          tmp1[row] += clover_entry * dest1[column];
        }
      }
    }
    give_dest(origin_dest0, tmp0, lat_xyzt);
    give_dest(origin_dest1, tmp1, lat_xyzt);
  } else {
    give_dest(origin_dest0, dest0, lat_xyzt);
    give_dest(origin_dest1, dest1, lat_xyzt);
  }
}

template <typename T, bool ApplyClover, bool HopPhase>
// One 256-thread block per SM permits 146/190 VGPR with zero spills;
// capping this kernel at 2 blocks/SM spills the 12-component source stack.
__global__ __launch_bounds__(256, 1)
void wilson_dslash_dual_null(
    void *device_U, void *device_src, void *device_dest0, void *device_dest1,
    void *device_tags0, void *device_tags1, void *device_params,
    void *device_clover, bool block_diagonal, void *device_coarse_params) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  // NOTE: 'parity' is reused as a temporary coordinate-decomposition variable.
  // The input 'idx' is decomposed into (x,y,z,t) using 'parity' as workspace,
  // then overwritten with params[_PARITY_] for its actual parity semantics.
  // This reuse avoids declaring extra registers.
  int parity = idx;
  int *params = static_cast<int *>(device_params);
  int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  if (parity >= lat_xyzt) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  const int *coarse = static_cast<const int *>(device_coarse_params);
  const int bx = coarse[0];
  const int by = coarse[1];
  const int bz = coarse[2];
  const int bt = coarse[3];
  const int Yc = coarse[5];
  const int Zc = coarse[6];
  const int Tc = coarse[7];
  // Global-boundary hop signs.  +1 means the hop reads the neighbour
  // unchanged; -1 means it wraps a global boundary in an antiperiodic
  // direction.  Under HopPhase == false every value is the literal +1,
  // so the guarded negations below compile away.
  // Hop-phase sign handling stays branchless: the conditional
  // negate_vals(src) here made DTK spill the HopPhase=true instances
  // (256 VGPR + 44 spills at c64, 575 at c128); the per-component select
  // below keeps the identical source negation order with 0 spills.
  //
  const int hop_b_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_BACK_] : 1;
  const int hop_f_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_FORWARD_] : 1;
  const int hop_b_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_BACK_] : 1;
  const int hop_f_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_FORWARD_] : 1;
  const int hop_b_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_BACK_] : 1;
  const int hop_f_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_FORWARD_] : 1;
  const int hop_b_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_BACK_] : 1;
  const int hop_f_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_FORWARD_] : 1;
                               //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *origin_U =
      ((static_cast<LatticeComplex<T> *>(device_U)) + idx);
  LatticeComplex<T> *origin_src =
      ((static_cast<LatticeComplex<T> *>(device_src)) + idx);
  LatticeComplex<T> *origin_dest0 =
      ((static_cast<LatticeComplex<T> *>(device_dest0)) + idx);
  LatticeComplex<T> *origin_dest1 =
      ((static_cast<LatticeComplex<T> *>(device_dest1)) + idx);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> *tmp_src;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> dest0[_LAT_SC_];
  LatticeComplex<T> dest1[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest0[i] = zero;
    dest1[i] = zero;
  }
  // just wilson(Sum part)
#ifdef __X__
  {   // x part
    {
      move_backward(move, x, lat_x);
      const int nx_hop = x + move;
      const int ncs =
          (((nx_hop / bx) * Yc + y / by) * Zc + z / bz) * Tc +
          t / bt;
      tmp_U = (origin_U + move * lat_y * lat_z * lat_t +
               (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_b_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp1.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp0.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_b_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp1.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp0.multi_i(dagger_val);
        }
      }
    }
    {
      // x+1
      move_forward(move, x, lat_x);
      const int nx_hop = x + move;
      const int ncs =
          (((nx_hop / bx) * Yc + y / by) * Zc + z / bz) * Tc +
          t / bt;
      tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_f_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_f_x < 0) &
            (x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
        }
      }
    }
  }
#endif
#ifdef __Y__
  {   // y part
    {
      move_backward(move, y, lat_y);
      const int ny_hop = y + move;
      const int ncs =
          (((x / bx) * Yc + (ny_hop / by)) * Zc + z / bz) * Tc +
          t / bt;
      tmp_U = (origin_U + move * lat_z * lat_t +
               (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move * lat_z * lat_t);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_b_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp1.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp0.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move * lat_z * lat_t);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_b_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp1.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp0.multi_none(dagger_val);
        }
      }
    }
    {
      // y+1
      move_forward(move, y, lat_y);
      const int ny_hop = y + move;
      const int ncs =
          (((x / bx) * Yc + (ny_hop / by)) * Zc + z / bz) * Tc +
          t / bt;
      tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move * lat_z * lat_t);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_f_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move * lat_z * lat_t);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_f_y < 0) &
            (y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
        }
      }
    }
  }
#endif
#ifdef __Z__
  {   // z part
    {
      move_backward(move, z, lat_z);
      const int nz_hop = z + move;
      const int ncs =
          (((x / bx) * Yc + y / by) * Zc + (nz_hop / bz)) * Tc +
          t / bt;
      tmp_U = (origin_U + move * lat_t +
               (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move * lat_t);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_b_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp0.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp1.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move * lat_t);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_b_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp0.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp1.multi_i(dagger_val);
        }
      }
    }
    {
      // z+1
      move_forward(move, z, lat_z);
      const int nz_hop = z + move;
      const int ncs =
          (((x / bx) * Yc + y / by) * Zc + (nz_hop / bz)) * Tc +
          t / bt;
      tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move * lat_t);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_f_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move * lat_t);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_f_z < 0) &
            (z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
        }
      }
    }
  }
#endif
#ifdef __T__
  { // t part
    {
      // t-1
      move_backward_t(move, t, lat_t, eo, parity);
      const int nt_hop = t + move;
      const int ncs =
          (((x / bx) * Yc + y / by) * Zc + z / bz) * Tc +
          (nt_hop / bt);
      tmp_U = (origin_U + move + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_b_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] += tmp0.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] += tmp1.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_b_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_BACK_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c1 * _LAT_C_ + c0].conj();
            tmp1 +=
                (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c1 * _LAT_C_ + c0].conj();
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] += tmp0.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] += tmp1.multi_none(dagger_val);
        }
      }
    }
    {
      // t+1
      move_forward_t(move, t, lat_t, eo, parity);
      const int nt_hop = t + move;
      const int ncs =
          (((x / bx) * Yc + y / by) * Zc + z / bz) * Tc +
          (nt_hop / bt);
      tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      {
        tmp_src = (origin_src + move);
        const LatticeComplex<T> tag_a =
            static_cast<const LatticeComplex<T> *>(device_tags0)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_a.real() - raw.imag() * tag_a.imag(),
              raw.real() * tag_a.imag() + raw.imag() * tag_a.real());
        }
        const int negate_hop = (hop_f_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest0[c0] += tmp0;
          dest0[c0 + _LAT_1C_] += tmp1;
          dest0[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
          dest0[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
        }
      }
      {
        tmp_src = (origin_src + move);
        const LatticeComplex<T> tag_b =
            static_cast<const LatticeComplex<T> *>(device_tags1)[ncs];
        for (int i = 0; i < _LAT_SC_; i++) {
          const LatticeComplex<T> raw = tmp_src[i * lat_xyzt];
          src[i] = LatticeComplex<T>(
              raw.real() * tag_b.real() - raw.imag() * tag_b.imag(),
              raw.real() * tag_b.imag() + raw.imag() * tag_b.real());
        }
        const int negate_hop = (hop_f_t < 0) &
            ((2 * t + (eo ^ parity)) ==
             params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_FORWARD_]);
        for (int i = 0; i < _LAT_SC_; i++) {
          src[i] = negate_hop ? -src[i] : src[i];
        }
        for (int c0 = 0; c0 < _LAT_C_; c0++) {
          tmp0 = zero;
          tmp1 = zero;
          for (int c1 = 0; c1 < _LAT_C_; c1++) {
            tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                    U[c0 * _LAT_C_ + c1];
            tmp1 +=
                (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                U[c0 * _LAT_C_ + c1];
          }
          dest1[c0] += tmp0;
          dest1[c0 + _LAT_1C_] += tmp1;
          dest1[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
          dest1[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
        }
      }
    }
  }
#endif
  if (ApplyClover) {
    LatticeComplex<T> *origin_clover =
        ((static_cast<LatticeComplex<T> *>(device_clover)) + idx);
    LatticeComplex<T> tmp0[_LAT_SC_];
    LatticeComplex<T> tmp1[_LAT_SC_];
    get_vals(tmp0, zero, _LAT_SC_);
    get_vals(tmp1, zero, _LAT_SC_);
    // Stream one full Clover row at a time.  The generic entry point accepts
    // arbitrary caller-supplied Clover matrices, so do not assume the sparse
    // structure produced by make_clover().  Avoid materializing a 144-element
    // local array while preserving the complete 12x12 multiply.
    if (block_diagonal) {
      for (int row = 0; row < _LAT_SC_; ++row) {
        const int column_base = (row / 6) * 6;
        for (int column = column_base; column < column_base + 6; ++column) {
          const LatticeComplex<T> clover_entry =
              origin_clover[(row * _LAT_SC_ + column) * lat_xyzt];
          tmp0[row] += clover_entry * dest0[column];
          tmp1[row] += clover_entry * dest1[column];
        }
      }
    } else {
      for (int row = 0; row < _LAT_SC_; ++row) {
        for (int column = 0; column < _LAT_SC_; ++column) {
          const LatticeComplex<T> clover_entry =
              origin_clover[(row * _LAT_SC_ + column) * lat_xyzt];
          tmp0[row] += clover_entry * dest0[column];
          tmp1[row] += clover_entry * dest1[column];
        }
      }
    }
    give_dest(origin_dest0, tmp0, lat_xyzt);
    give_dest(origin_dest1, tmp1, lat_xyzt);
  } else {
    give_dest(origin_dest0, dest0, lat_xyzt);
    give_dest(origin_dest1, dest1, lat_xyzt);
  }
}

template <typename T>
__global__ void wilson_dslash_inside(void *device_U, void *device_src,
                                     void *device_dest, void *device_params) {
  // ALGORITHM-NOTE: multi-rank interior kernel: every thread computes one
  // site's local-origin hops; jumps that would leave the local box along a
  // distributed axis are skipped (the matching `wilson_dslash_<dir>_send`
  // gathered them into halo buffers, and the `<dir>_recv` kernels add their
  // contribution after MPI).  x/y/z local wraps are handled here even when
  // grid[axis]>1; t always uses the split recv path (see lattice_wilson_dslash.h).
  // Keep the guard/bounds split identical to the single-rank fused kernel:
  // changing which hop lives inside vs recv changes floating-point summation
  // order and breaks bit-identical iteration/true-residual acceptance tests.
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  // NOTE: 'parity' is reused as a temporary coordinate-decomposition variable.
  // The input 'idx' is decomposed into (x,y,z,t) using 'parity' as workspace,
  // then overwritten with params[_PARITY_] for its actual parity semantics.
  // This reuse avoids declaring extra registers.
  int parity = idx;
  int *params = static_cast<int *>(device_params);
  int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  if (parity >= lat_xyzt) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  // printf("dagger_val:%f\n", dagger_val);
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  const int hop_b_x = params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_BACK_];
  const int hop_f_x = params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_FORWARD_];
  const int hop_b_y = params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_BACK_];
  const int hop_f_y = params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_FORWARD_];
  const int hop_b_z = params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_BACK_];
  const int hop_f_z = params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_FORWARD_];
  // When a spatial dimension is not decomposed across ranks, its boundary hop
  // wraps locally inside this rank; compute it here instead of launching the
  // separate send/recv pair kernels (cuts 9 kernels per dslash to 3 for
  // t-only decompositions).  force_mpi keeps the split path for tests.
  const bool local_x = (_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_ == 0) &&
                       (params[_GRID_X_] == 1);
  const bool local_y = (_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_ == 0) &&
                       (params[_GRID_Y_] == 1);
  const bool local_z = (_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_ == 0) &&
                       (params[_GRID_Z_] == 1);
                               //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *origin_U =
      ((static_cast<LatticeComplex<T> *>(device_U)) + idx);
  LatticeComplex<T> *origin_src =
      ((static_cast<LatticeComplex<T> *>(device_src)) + idx);
  LatticeComplex<T> *origin_dest =
      ((static_cast<LatticeComplex<T> *>(device_dest)) + idx);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> *tmp_src;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> dest[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  // just wilson(Sum part)
#ifdef __X__
  {   // x part
    { // x-1
      move_backward(move, x, lat_x);
      tmp_U = (origin_U + move * lat_y * lat_z * lat_t +
               (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);

      if (hop_b_x < 0 &&
          x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_BACK_]) {
        negate_vals(src, _LAT_SC_);
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * ((move == -1) || local_x); c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp1.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp0.multi_i(dagger_val);
      }
    }
    {
      // x+1
      move_forward(move, x, lat_x);
      tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_y * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);

      if (hop_f_x < 0 &&
          x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * ((move == 1) || local_x); c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
      }
    }
  }
#endif
#ifdef __Y__
  {   // y part
    { // y-1
      move_backward(move, y, lat_y);
      tmp_U = (origin_U + move * lat_z * lat_t +
               (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);

      if (hop_b_y < 0 &&
          y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]) {
        negate_vals(src, _LAT_SC_);
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * ((move == -1) || local_y); c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp1.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp0.multi_none(dagger_val);
      }
    }
    {
      // y+1
      move_forward(move, y, lat_y);
      tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_z * lat_t);
      get_src(src, tmp_src, lat_xyzt);

      if (hop_f_y < 0 &&
          y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * ((move == 1) || local_y); c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
      }
    }
  }
#endif
#ifdef __Z__
  {   // z part
    { // z-1
      move_backward(move, z, lat_z);
      tmp_U = (origin_U + move * lat_t +
               (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_t);
      get_src(src, tmp_src, lat_xyzt);

      if (hop_b_z < 0 &&
          z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]) {
        negate_vals(src, _LAT_SC_);
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * ((move == -1) || local_z); c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp0.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] += tmp1.multi_i(dagger_val);
      }
    }
    {
      // z+1
      move_forward(move, z, lat_z);
      tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move * lat_t);
      get_src(src, tmp_src, lat_xyzt);

      if (hop_f_z < 0 &&
          z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
      }
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * ((move == 1) || local_z); c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
      }
    }
  }
#endif
#ifdef __T__
  {
    // t part
    {
      // t-1
      move_backward_t(move, t, lat_t, eo, parity);
      tmp_U = (origin_U + move + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move);
      get_src(src, tmp_src, lat_xyzt);
    }
    {
      // NOTE: the gate conditions (move != lat_t-1) and (move != 1-lat_t)
      // assume lat_t >= 2. For lat_t == 1 (single-site time dimension,
      // used only in theoretical limits or tests), the t-direction has no
      // distinct neighbors, so behavior at this limit is undefined by design.
      for (int c0 = 0; c0 < _LAT_C_ * (move != lat_t - 1);
           c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp0.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] += tmp1.multi_none(dagger_val);
      }
    }
    {
      // t+1
      move_forward_t(move, t, lat_t, eo, parity);
      tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
      get_u(U, tmp_U, lat_xyzt);
      tmp_src = (origin_src + move);
      get_src(src, tmp_src, lat_xyzt);
    }
    {
      for (int c0 = 0; c0 < _LAT_C_ * (move != 1 - lat_t);
           c0++) { // just inside
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                  U[c0 * _LAT_C_ + c1];
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
              U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
      }
    }
  }
#endif
  give_dest(origin_dest, dest, lat_xyzt);
}
template <typename T>
__global__ void
wilson_dslash_x_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_x_send_vec, void *device_f_x_send_vec) {
  // SPECIALIZATION-NOTE (direction halo send kernels, 4 directions):
  // Each kernel enumerates ONE face (lat_xyzt / lat_axis sites) and packs two
  // half-spinor messages into `device_{b,f}_<dir>_send_vec`:
  //   * backward/forward sends are already projected by (1 -/+ gamma_mu) and
  //     multiplied by the appropriate gauge link / dagger so the receiving
  //     rank only has to add them; each message is `_LAT_HALF_SC_` = 6
  //     spinor components (2 spin × 3 color) rather than 12.
  //   * Bounds guard `parity >= lat_xyzt / lat_axis` rejects tail threads of
  //     the last block (see 2026-07-28 note: an earlier full-volume guard let
  //     non-multiple face sizes write out of bounds and corrupt halos).
  //   * Matching `<dir>_recv<T, HopPhase>` kernels apply the boundary hop sign
  //     and accumulate into the destination; send/recv stream placement and
  //     shared/dedicated buffer ownership are managed in
  //     LatticeWilsonDslash::run_mpi (lattice_wilson_dslash.h).
  // Any change to the packed component count must be mirrored in run_mpi's
  // MPI counts (`counts[d]`) and in the halo buffer allocation in lattice_set.h.
#ifdef __X__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  int lat_x = 1; // so let x=0 first, then x = lat_x -1
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_X_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> b_x_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_x_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_src;
  LatticeComplex<T> *origin_b_x_send_vec;
  LatticeComplex<T> *origin_f_x_send_vec;
  {
    lat_x = params[_LAT_X_]; // give lat_size back
    x = 0;                   // b_x
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_x_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_x_send_vec)) +
         ((y * lat_z + z) * lat_t + t));
  }
  { // x-1
    // move_backward(move, x, lat_x);
    // send in x+1 way
    get_src(src, origin_src, lat_xyzt);
    { // sigma src
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        b_x_send_vec[c1] = src[c1] - src[c1 + _LAT_3C_].multi_i(dagger_val);
        b_x_send_vec[c1 + _LAT_1C_] =
            src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_i(dagger_val);
      }
      give_send(origin_b_x_send_vec, b_x_send_vec, lat_xyzt / lat_x);
    }
  }
  {
    x = lat_x - 1; // f_x
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_x_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_x_send_vec)) +
         ((y * lat_z + z) * lat_t + t));
  }
  { // x+1
    // move_forward(move, x, lat_x);
    // send in x-1 way
    tmp_U =
        (origin_U + (_X_ + (1 - parity) * _LAT_CCD_) * lat_xyzt); // even-odd
    get_u(U, tmp_U, lat_xyzt);
    get_src(src, origin_src, lat_xyzt);
    { // just tmp
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_3C_].multi_i(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        f_x_send_vec[c0] = tmp0;
        f_x_send_vec[c0 + _LAT_1C_] = tmp1;
      }
      give_send(origin_f_x_send_vec, f_x_send_vec, lat_xyzt / lat_x);
    }
  }
#endif
}
template <typename T, bool HopPhase>
__global__ void
wilson_dslash_x_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_x_recv_vec, void *device_f_x_recv_vec) {
#ifdef __X__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  int lat_x = 1; // so let x=0 first, then x = lat_x -1
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_X_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  const int hop_b_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_BACK_] : 1;
  const int hop_f_x = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _X_ + _HOP_FORWARD_] : 1;
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> dest[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  LatticeComplex<T> b_x_recv_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_x_recv_vec[_LAT_HALF_SC_]; // needed
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_dest;
  LatticeComplex<T> *origin_b_x_recv_vec;
  LatticeComplex<T> *origin_f_x_recv_vec;
  {
    lat_x = params[_LAT_X_]; // give lat_size back
    x = 0;                   // b_x
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_x_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_x_recv_vec)) +
         ((y * lat_z + z) * lat_t + t));
  }
  { // x-1
    // move_backward(move, x, lat_x);
    // recv in x-1 way
    get_recv(b_x_recv_vec, origin_b_x_recv_vec, lat_xyzt / lat_x);
    if (hop_b_x < 0) {
      negate_vals(b_x_recv_vec, _LAT_HALF_SC_);
    }
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      dest[c0] += b_x_recv_vec[c0];
      dest[c0 + _LAT_1C_] += b_x_recv_vec[c0 + _LAT_1C_];
      dest[c0 + _LAT_2C_] -= b_x_recv_vec[c0 + _LAT_1C_].multi_i(dagger_val);
      dest[c0 + _LAT_3C_] -= b_x_recv_vec[c0].multi_i(dagger_val);
    }
  } // just add
  add_dest(origin_dest, dest, lat_xyzt);
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  {
    x = lat_x - 1; // f_x
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_x_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_x_recv_vec)) +
         ((y * lat_z + z) * lat_t + t));
  }
  { // x+1
    // move_forward(move, x, lat_x);
    // recv in x+1 way
    get_recv(f_x_recv_vec, origin_f_x_recv_vec, lat_xyzt / lat_x);
    if (hop_f_x < 0) {
      negate_vals(f_x_recv_vec, _LAT_HALF_SC_);
    }
    tmp_U = (origin_U + (_X_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(U, tmp_U, lat_xyzt);
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += f_x_recv_vec[c1] * U[c0 * _LAT_C_ + c1];
          tmp1 += f_x_recv_vec[c1 + _LAT_1C_] * U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp1.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] += tmp0.multi_i(dagger_val);
      }
    }
  } // just add
  add_dest(origin_dest, dest, lat_xyzt);
#endif
}
template <typename T>
__global__ void
wilson_dslash_y_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_y_send_vec, void *device_f_y_send_vec) {
#ifdef __Y__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  // int lat_y = yyztsc[_y_];
  int lat_y = 1; // so let y=0 first, then y = lat_y -1
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_Y_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> b_y_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_y_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_src;
  LatticeComplex<T> *origin_b_y_send_vec;
  LatticeComplex<T> *origin_f_y_send_vec;
  {
    lat_y = params[_LAT_Y_]; // give lat_size back
    y = 0;                   // b_y
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_y_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_y_send_vec)) +
         (((x * lat_z + z)) * lat_t + t));
  }
  { // y-1
    // move_backward(move, y, lat_y);
    // send in y+1 way
    get_src(src, origin_src, lat_xyzt);
    { // sigma src
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        b_y_send_vec[c1] = src[c1] + src[c1 + _LAT_3C_].multi_none(dagger_val);
        b_y_send_vec[c1 + _LAT_1C_] =
            src[c1 + _LAT_1C_] - src[c1 + _LAT_2C_].multi_none(dagger_val);
      }
      give_send(origin_b_y_send_vec, b_y_send_vec, lat_xyzt / lat_y);
    }
  }
  {
    y = lat_y - 1; // f_y
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_y_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_y_send_vec)) +
         (((x * lat_z + z)) * lat_t + t));
  }
  { // y+1
    // move_forward(move, y, lat_y);
    // send in y-1 way
    tmp_U =
        (origin_U + (_Y_ + (1 - parity) * _LAT_CCD_) * lat_xyzt); // even-odd
    get_u(U, tmp_U, lat_xyzt);
    get_src(src, origin_src, lat_xyzt);
    { // just tmp
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] - src[c1 + _LAT_3C_].multi_none(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        f_y_send_vec[c0] = tmp0;
        f_y_send_vec[c0 + _LAT_1C_] = tmp1;
      }
      give_send(origin_f_y_send_vec, f_y_send_vec, lat_xyzt / lat_y);
    }
  }
#endif
}
template <typename T, bool HopPhase>
__global__ void
wilson_dslash_y_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_y_recv_vec, void *device_f_y_recv_vec) {
#ifdef __Y__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  // int lat_y = yyztsc[_y_];
  int lat_y = 1; // so let y=0 first, then y = lat_y -1
  int lat_z = params[_LAT_Z_];
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_Y_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  const int hop_b_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_BACK_] : 1;
  const int hop_f_y = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Y_ + _HOP_FORWARD_] : 1;
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> dest[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  LatticeComplex<T> b_y_recv_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_y_recv_vec[_LAT_HALF_SC_]; // needed
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_dest;
  LatticeComplex<T> *origin_b_y_recv_vec;
  LatticeComplex<T> *origin_f_y_recv_vec;
  {
    lat_y = params[_LAT_Y_]; // give lat_size back
    y = 0;                   // b_y
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_y_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_y_recv_vec)) +
         (((x * lat_z + z)) * lat_t + t));
  }
  { // y-1
    move_backward(move, y, lat_y);
    // recv in y-1 way
    get_recv(b_y_recv_vec, origin_b_y_recv_vec, lat_xyzt / lat_y);
    if (hop_b_y < 0) {
      negate_vals(b_y_recv_vec, _LAT_HALF_SC_);
    }
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      dest[c0] += b_y_recv_vec[c0];
      dest[c0 + _LAT_1C_] += b_y_recv_vec[c0 + _LAT_1C_];
      dest[c0 + _LAT_2C_] += b_y_recv_vec[c0 + _LAT_1C_].multi_none(dagger_val);
      dest[c0 + _LAT_3C_] -= b_y_recv_vec[c0].multi_none(dagger_val);
    }
  }
  // just add
  add_dest(origin_dest, dest, lat_xyzt);
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  {
    y = lat_y - 1; // f_y
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_y_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_y_recv_vec)) +
         (((x * lat_z + z)) * lat_t + t));
  }
  { // y+1
    // move_forward(move, y, lat_y);
    // recv in y+1 way
    get_recv(f_y_recv_vec, origin_f_y_recv_vec, lat_xyzt / lat_y);
    if (hop_f_y < 0) {
      negate_vals(f_y_recv_vec, _LAT_HALF_SC_);
    }
    tmp_U = (origin_U + (_Y_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(U, tmp_U, lat_xyzt);
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += f_y_recv_vec[c1] * U[c0 * _LAT_C_ + c1];
          tmp1 += f_y_recv_vec[c1 + _LAT_1C_] * U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp1.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] += tmp0.multi_none(dagger_val);
      }
    }
  } // just add
  add_dest(origin_dest, dest, lat_xyzt);
#endif
}
template <typename T>
__global__ void
wilson_dslash_z_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_z_send_vec, void *device_f_z_send_vec) {
#ifdef __Z__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  // int lat_z = zzztsc[_z_];
  int lat_z = 1; // so let z=0 first, then z = lat_z -1
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_Z_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> b_z_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_z_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_src;
  LatticeComplex<T> *origin_b_z_send_vec;
  LatticeComplex<T> *origin_f_z_send_vec;
  {
    lat_z = params[_LAT_Z_]; // give lat_size back
    z = 0;                   // b_z
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_z_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_z_send_vec)) +
         (((x)*lat_y + y) * lat_t + t));
  }
  { // z-1
    // move_backward(move, z, lat_z);
    // send in z+1 way
    get_src(src, origin_src, lat_xyzt);
    { // sigma src
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        b_z_send_vec[c1] = src[c1] - src[c1 + _LAT_2C_].multi_i(dagger_val);
        b_z_send_vec[c1 + _LAT_1C_] =
            src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_i(dagger_val);
      }
      give_send(origin_b_z_send_vec, b_z_send_vec, lat_xyzt / lat_z);
    }
  }
  {
    z = lat_z - 1; // f_z
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_z_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_z_send_vec)) +
         (((x)*lat_y + y) * lat_t + t));
  }
  { // z+1
    // move_forward(move, z, lat_z);
    // send in z-1 way
    tmp_U =
        (origin_U + (_Z_ + (1 - parity) * _LAT_CCD_) * lat_xyzt); // even-odd
    get_u(U, tmp_U, lat_xyzt);
    get_src(src, origin_src, lat_xyzt);
    { // just tmp
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_i(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_i(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        f_z_send_vec[c0] = tmp0;
        f_z_send_vec[c0 + _LAT_1C_] = tmp1;
      }
      give_send(origin_f_z_send_vec, f_z_send_vec, lat_xyzt / lat_z);
    }
  }
#endif
}
template <typename T, bool HopPhase>
__global__ void
wilson_dslash_z_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_z_recv_vec, void *device_f_z_recv_vec) {
#ifdef __Z__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  // int lat_z = zzztsc[_z_];
  int lat_z = 1; // so let z=0 first, then z = lat_z -1
  int lat_t = params[_LAT_T_];
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_Z_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  const int hop_b_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_BACK_] : 1;
  const int hop_f_z = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _Z_ + _HOP_FORWARD_] : 1;
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> dest[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  LatticeComplex<T> b_z_recv_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_z_recv_vec[_LAT_HALF_SC_]; // needed
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_dest;
  LatticeComplex<T> *origin_b_z_recv_vec;
  LatticeComplex<T> *origin_f_z_recv_vec;
  {
    lat_z = params[_LAT_Z_]; // give lat_size back
    z = 0;                   // b_z
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_z_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_z_recv_vec)) +
         (((x)*lat_y + y) * lat_t + t));
  }
  { // z-1
    // move_backward(move, z, lat_z);
    // recv in z-1 way
    get_recv(b_z_recv_vec, origin_b_z_recv_vec, lat_xyzt / lat_z);
    if (hop_b_z < 0) {
      negate_vals(b_z_recv_vec, _LAT_HALF_SC_);
    }
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      dest[c0] += b_z_recv_vec[c0];
      dest[c0 + _LAT_1C_] += b_z_recv_vec[c0 + _LAT_1C_];
      dest[c0 + _LAT_2C_] -= b_z_recv_vec[c0].multi_i(dagger_val);
      dest[c0 + _LAT_3C_] += b_z_recv_vec[c0 + _LAT_1C_].multi_i(dagger_val);
    }
  }
  // just add
  add_dest(origin_dest, dest, lat_xyzt);
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  {
    z = lat_z - 1; // f_z
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_z_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_z_recv_vec)) +
         (((x)*lat_y + y) * lat_t + t));
  }
  { // z+1
    // move_forward(move, z, lat_z);
    // recv in z+1 way
    get_recv(f_z_recv_vec, origin_f_z_recv_vec, lat_xyzt / lat_z);
    if (hop_f_z < 0) {
      negate_vals(f_z_recv_vec, _LAT_HALF_SC_);
    }
    tmp_U = (origin_U + (_Z_ + (parity)*_LAT_CCD_) * lat_xyzt);
    get_u(U, tmp_U, lat_xyzt);
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += f_z_recv_vec[c1] * U[c0 * _LAT_C_ + c1];
          tmp1 += f_z_recv_vec[c1 + _LAT_1C_] * U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] += tmp0.multi_i(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp1.multi_i(dagger_val);
      }
    }
  } // just add
  add_dest(origin_dest, dest, lat_xyzt);
#endif
}
template <typename T>
__global__ void
wilson_dslash_t_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_t_send_vec, void *device_f_t_send_vec) {
#ifdef __T__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  // int lat_t = ttttsc[_t_];
  int lat_t = 1; // so let t=0 first, then t = lat_t -1
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_T_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> src[_LAT_SC_];
  LatticeComplex<T> b_t_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_t_send_vec[_LAT_HALF_SC_];
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_src;
  LatticeComplex<T> *origin_b_t_send_vec;
  LatticeComplex<T> *origin_f_t_send_vec;
  {
    lat_t = params[_LAT_T_]; // give lat_size back
    t = 0;                   // b_t
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_t_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_t_send_vec)) +
         (((x)*lat_y + y) * lat_z + z) / _EVEN_ODD_); // fake edge
  }
  { // t-1
    move_backward_t(move, t, lat_t, eo, parity);
    // even-odd
    // send in t+1 way
    get_src(src, origin_src, lat_xyzt);
    { // sigma src
      for (int c1 = 0; c1 < _LAT_C_; c1++) {
        b_t_send_vec[c1] = src[c1] - src[c1 + _LAT_2C_].multi_none(dagger_val);
        b_t_send_vec[c1 + _LAT_1C_] =
            src[c1 + _LAT_1C_] - src[c1 + _LAT_3C_].multi_none(dagger_val);
      }
      give_send_t(origin_b_t_send_vec, b_t_send_vec,
                  lat_xyzt / lat_t / _EVEN_ODD_, (move == 0)); // fake edge
    }
  }
  {
    t = lat_t - 1; // f_t
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_t_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_t_send_vec)) +
         (((x)*lat_y + y) * lat_z + z) / _EVEN_ODD_); // fake edge
  }
  { // t+1
    move_forward_t(move, t, lat_t, eo, parity);
    // even-odd
    // send in t-1 way
    tmp_U =
        (origin_U + (_T_ + (1 - parity) * _LAT_CCD_) * lat_xyzt); // even-odd
    get_u(U, tmp_U, lat_xyzt);
    get_src(src, origin_src, lat_xyzt);
    { // just tmp
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += (src[c1] + src[c1 + _LAT_2C_].multi_none(dagger_val)) *
                  U[c1 * _LAT_C_ + c0].conj();
          tmp1 +=
              (src[c1 + _LAT_1C_] + src[c1 + _LAT_3C_].multi_none(dagger_val)) *
              U[c1 * _LAT_C_ + c0].conj();
        }
        f_t_send_vec[c0] = tmp0;
        f_t_send_vec[c0 + _LAT_1C_] = tmp1;
      }
      give_send_t(origin_f_t_send_vec, f_t_send_vec,
                  lat_xyzt / lat_t / _EVEN_ODD_,
                  (move == 0)); // fake edge
    }
  }
#endif
}
template <typename T, bool HopPhase>
__global__ void
wilson_dslash_t_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_t_recv_vec, void *device_f_t_recv_vec) {
#ifdef __T__
  int parity = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  // int lat_x = params[_LAT_X_];
  int lat_y = params[_LAT_Y_];
  int lat_z = params[_LAT_Z_];
  // int lat_t = ttttsc[_t_];
  int lat_t = 1; // so let t=0 first, then t = lat_t -1
  int lat_xyzt = params[_LAT_XYZT_];
  // BUGFIX 2026-07-28 R2: bounds guard (using parity = thread linear index).
  // Halo kernels enumerate ONE face (lat_xyzt / lat_axis sites); the
  // launch grid is ceil(face / blockDim), so the tail threads of the
  // last block must be rejected here.  The old guard used the full
  // volume, and a face size that is not a multiple of _BLOCK_SIZE_
  // (e.g. 12^3 = 1728 for an 8-rank 2x2x2 grid) let those threads
  // write out of bounds and corrupted the halo buffers.
  if (parity >= lat_xyzt / params[_LAT_T_]) return;
  int move;
  move = lat_y * lat_z * lat_t;
  int x = parity / move;
  parity -= x * move;
  move = lat_z * lat_t;
  int y = parity / move;
  parity -= y * move;
  int z = parity / lat_t;
  int t = parity - z * lat_t;
  parity = params[_PARITY_];
  T dagger_val = 2.0 * (params[_DAGGER_] == 0) - 1.0;
  const int hop_b_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_BACK_] : 1;
  const int hop_f_t = HopPhase ? params[_HOP_SIGN_BASE_ + 2 * _T_ + _HOP_FORWARD_] : 1;
  int eo = (x + y + z) & 0x01; // (x+y+z)%2
  //  LatticeComplex<T> I(0.0, 1.0);
  LatticeComplex<T> zero(0.0, 0.0);
  LatticeComplex<T> *tmp_U;
  LatticeComplex<T> tmp0(0.0, 0.0);
  LatticeComplex<T> tmp1(0.0, 0.0);
  LatticeComplex<T> U[_LAT_CC_];
  LatticeComplex<T> dest[_LAT_SC_];
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  LatticeComplex<T> b_t_recv_vec[_LAT_HALF_SC_];
  LatticeComplex<T> f_t_recv_vec[_LAT_HALF_SC_]; // needed
  LatticeComplex<T> *origin_U;
  LatticeComplex<T> *origin_dest;
  LatticeComplex<T> *origin_b_t_recv_vec;
  LatticeComplex<T> *origin_f_t_recv_vec;
  {
    lat_t = params[_LAT_T_]; // give lat_size back
    t = 0;                   // b_t
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_t_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_t_recv_vec)) +
         (((x)*lat_y + y) * lat_z + z) / _EVEN_ODD_); // fake edge
  }
  { // t-1
    move_backward_t(move, t, lat_t, eo, parity);
    // even-odd
    // recv in t-1 way
    get_recv(b_t_recv_vec, origin_b_t_recv_vec,
             lat_xyzt / lat_t / _EVEN_ODD_); // fake edge
    // The hop sign negates the whole received half-spinor once, before the
    // colour loop.  Inside the loop it would re-negate on every iteration, so
    // only c0 == 0 saw the intended field: components 0/2/4/7/10 (the second
    // colour of each spin) came out with the wrong sign.  Only reachable with
    // grid_t >= 2, which is why a single-rank run never showed it.
    if (hop_b_t < 0) {
      negate_vals(b_t_recv_vec, _LAT_HALF_SC_);
    }
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      dest[c0] += b_t_recv_vec[c0];
      dest[c0 + _LAT_1C_] += b_t_recv_vec[c0 + _LAT_1C_];
      dest[c0 + _LAT_2C_] += b_t_recv_vec[c0].multi_none(dagger_val);
      dest[c0 + _LAT_3C_] += b_t_recv_vec[c0 + _LAT_1C_].multi_none(dagger_val);
    }
  }
  // just add
  add_dest_t(origin_dest, dest, lat_xyzt, (move == lat_t - 1)); // even-odd
  for (int i = 0; i < _LAT_SC_; i++) {
    dest[i] = zero;
  }
  {
    t = lat_t - 1; // f_t
    origin_U = ((static_cast<LatticeComplex<T> *>(device_U)) +
                (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_t_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_t_recv_vec)) +
         (((x)*lat_y + y) * lat_z + z) / _EVEN_ODD_); // fake edge
  }
  { // t+1
    move_forward_t(move, t, lat_t, eo, parity);
    // even-odd
    // recv in t+1 way
    get_recv(f_t_recv_vec, origin_f_t_recv_vec,
             lat_xyzt / lat_t / _EVEN_ODD_); // fake edge
    tmp_U = (origin_U + (_T_ + (parity)*_LAT_CCD_) * lat_xyzt);
    if (hop_f_t < 0) {
      negate_vals(f_t_recv_vec, _LAT_HALF_SC_);
    }
    get_u(U, tmp_U, lat_xyzt);
    {
      for (int c0 = 0; c0 < _LAT_C_; c0++) {
        tmp0 = zero;
        tmp1 = zero;
        for (int c1 = 0; c1 < _LAT_C_; c1++) {
          tmp0 += f_t_recv_vec[c1] * U[c0 * _LAT_C_ + c1];
          tmp1 += f_t_recv_vec[c1 + _LAT_1C_] * U[c0 * _LAT_C_ + c1];
        }
        dest[c0] += tmp0;
        dest[c0 + _LAT_1C_] += tmp1;
        dest[c0 + _LAT_2C_] -= tmp0.multi_none(dagger_val);
        dest[c0 + _LAT_3C_] -= tmp1.multi_none(dagger_val);
      }
    }
  } // just add
  add_dest_t(origin_dest, dest, lat_xyzt, (move == 1 - lat_t)); // even-odd
#endif
}
// Template instantiations for supported QCU data types.
// LatticeComplex<float>  ↔ _LAT_C64_  (complex64)
// LatticeComplex<double> ↔ _LAT_C128_ (complex128)
// These are the only two precision modes currently used.
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void wilson_dslash_dual<double, false, false>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<double, false, true>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<double, true, false>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<double, true, true>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<float, false, false>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<float, false, true>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<float, true, false>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual<float, true, true>(
    void *device_U, void *device_src0, void *device_dest0, void *device_src1,
    void *device_dest1, void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash_dual_null<float, true, false>(
    void *device_U, void *device_src, void *device_dest0, void *device_dest1,
    void *device_tags0, void *device_tags1, void *device_params,
    void *device_clover, bool block_diagonal, void *device_coarse_params);
template __global__ void wilson_dslash_dual_null<float, true, true>(
    void *device_U, void *device_src, void *device_dest0, void *device_dest1,
    void *device_tags0, void *device_tags1, void *device_params,
    void *device_clover, bool block_diagonal, void *device_coarse_params);
template __global__ void wilson_dslash<double, false, false>(
    void *device_U, void *device_src, void *device_dest, void *device_params,
    void *device_clover, bool block_diagonal);
template __global__ void wilson_dslash<double, true, false>(
    void *device_U, void *device_src, void *device_dest, void *device_params,
    void *device_clover, bool block_diagonal);
template __global__ void wilson_dslash_inside<double>(void *device_U,
                                                     void *device_src,
                                                     void *device_dest,
                                                     void *device_params);
template __global__ void
wilson_dslash_x_send<double>(void *device_U, void *device_src,
                             void *device_params, void *device_b_x_send_vec,
                             void *device_f_x_send_vec);
template __global__ void
wilson_dslash_x_recv<double, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_x_recv_vec,
                             void *device_f_x_recv_vec);
template __global__ void
wilson_dslash_y_send<double>(void *device_U, void *device_src,
                             void *device_params, void *device_b_y_send_vec,
                             void *device_f_y_send_vec);
template __global__ void
wilson_dslash_y_recv<double, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_y_recv_vec,
                             void *device_f_y_recv_vec);
template __global__ void
wilson_dslash_z_send<double>(void *device_U, void *device_src,
                             void *device_params, void *device_b_z_send_vec,
                             void *device_f_z_send_vec);
template __global__ void
wilson_dslash_z_recv<double, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_z_recv_vec,
                             void *device_f_z_recv_vec);
template __global__ void
wilson_dslash_t_send<double>(void *device_U, void *device_src,
                             void *device_params, void *device_b_t_send_vec,
                             void *device_f_t_send_vec);
template __global__ void
wilson_dslash_t_recv<double, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_t_recv_vec,
                             void *device_f_t_recv_vec);
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void wilson_dslash<float, false, false>(
    void *device_U, void *device_src, void *device_dest, void *device_params,
    void *device_clover, bool block_diagonal);
template __global__ void wilson_dslash<float, true, false>(
    void *device_U, void *device_src, void *device_dest, void *device_params,
    void *device_clover, bool block_diagonal);
template __global__ void wilson_dslash_inside<float>(void *device_U,
                                                     void *device_src,
                                                     void *device_dest,
                                                     void *device_params);
template __global__ void wilson_dslash_x_send<float>(void *device_U,
                                                     void *device_src,
                                                     void *device_params,
                                                     void *device_b_x_send_vec,
                                                     void *device_f_x_send_vec);
template __global__ void
wilson_dslash_x_recv<float, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_x_recv_vec,
                             void *device_f_x_recv_vec);
template __global__ void wilson_dslash_y_send<float>(void *device_U,
                                                     void *device_src,
                                                     void *device_params,
                                                     void *device_b_y_send_vec,
                                                     void *device_f_y_send_vec);
template __global__ void
wilson_dslash_y_recv<float, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_y_recv_vec,
                             void *device_f_y_recv_vec);
template __global__ void wilson_dslash_z_send<float>(void *device_U,
                                                     void *device_src,
                                                     void *device_params,
                                                     void *device_b_z_send_vec,
                                                     void *device_f_z_send_vec);
template __global__ void
wilson_dslash_z_recv<float, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_z_recv_vec,
                             void *device_f_z_recv_vec);
template __global__ void wilson_dslash_t_send<float>(void *device_U,
                                                     void *device_src,
                                                     void *device_params,
                                                     void *device_b_t_send_vec,
                                                     void *device_f_t_send_vec);
template __global__ void
wilson_dslash_t_recv<float, false>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_t_recv_vec,
                             void *device_f_t_recv_vec);
// Boundary-phase variants.  Only instantiated for the phase-aware
// kernels; the phase-unaware ones above keep the periodic code path.

template __global__ void wilson_dslash<double, false, true>(
    void *device_U, void *device_src, void *device_dest,
    void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash<double, true, true>(
    void *device_U, void *device_src, void *device_dest,
    void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void
wilson_dslash_x_recv<double, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_x_recv_vec,
                             void *device_f_x_recv_vec);
template __global__ void
wilson_dslash_y_recv<double, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_y_recv_vec,
                             void *device_f_y_recv_vec);
template __global__ void
wilson_dslash_z_recv<double, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_z_recv_vec,
                             void *device_f_z_recv_vec);
template __global__ void
wilson_dslash_t_recv<double, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_t_recv_vec,
                             void *device_f_t_recv_vec);
template __global__ void wilson_dslash<float, false, true>(
    void *device_U, void *device_src, void *device_dest,
    void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void wilson_dslash<float, true, true>(
    void *device_U, void *device_src, void *device_dest,
    void *device_params, void *device_clover,
    bool block_diagonal);
template __global__ void
wilson_dslash_x_recv<float, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_x_recv_vec,
                             void *device_f_x_recv_vec);
template __global__ void
wilson_dslash_y_recv<float, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_y_recv_vec,
                             void *device_f_y_recv_vec);
template __global__ void
wilson_dslash_z_recv<float, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_z_recv_vec,
                             void *device_f_z_recv_vec);
template __global__ void
wilson_dslash_t_recv<float, true>(void *device_U, void *device_dest,
                             void *device_params, void *device_b_t_recv_vec,
                             void *device_f_t_recv_vec);
} // namespace qcu
