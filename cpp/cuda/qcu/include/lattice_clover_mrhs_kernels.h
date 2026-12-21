#ifndef _LATTICE_CLOVER_MRHS_KERNELS_H
#define _LATTICE_CLOVER_MRHS_KERNELS_H
// Fused multi-RHS CUDA kernels for the native Legacy-MG and standalone
// batch paths (applyCloverMultigridMultiRhsQcu /
// applyCloverBistabCgMultiRhsQcu).  Every batch kernel takes a contiguous
// [n_rhs][vector_size] layout and processes all right-hand sides in one
// launch.  The Wilson bodies below are copied from wilson_dslash.cu; a
// block-local (site, RHS) interleaved thread mapping handles one RHS per
// thread and lets lanes at the same site share gauge/Clover cache lines
// while preserving each RHS's per-site arithmetic order.
namespace qcu {
#define __X__
#define __Y__
#define __Z__
#define __T__
template <typename T, bool ApplyClover, bool HopPhase>
__global__ void wilson_dslash_batch(void *__restrict__ device_U,
                                    void *__restrict__ device_src,
                                    void *__restrict__ device_dest,
                                    void *__restrict__ device_params,
                                    void *__restrict__ device_clover,
                                    bool block_diagonal, int n_rhs,
                                    long long rhs_stride) {
  // Interleave (site, RHS) inside each warp so lanes handling the same site
  // share gauge-link loads through warp coalescing/broadcast.  The arithmetic
  // body still processes exactly one RHS per thread, preserving the validated
  // summation order bit-for-bit.
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int rhs_index = static_cast<int>(threadIdx.x) % n_rhs;
  const int site_in_block = static_cast<int>(threadIdx.x) / n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block + site_in_block;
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
  const size_t rhs_base =
      static_cast<size_t>(rhs_index) * static_cast<size_t>(rhs_stride);
  LatticeComplex<T> *origin_src =
      ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base + idx);
  LatticeComplex<T> *origin_dest =
      ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base + idx);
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
      if (hop_f_x < 0 &&
          x == params[_HOP_POS_BASE_ + 2 * _X_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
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
      if (hop_b_y < 0 &&
          y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_BACK_]) {
        negate_vals(src, _LAT_SC_);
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
      if (hop_f_y < 0 &&
          y == params[_HOP_POS_BASE_ + 2 * _Y_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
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
      if (hop_b_z < 0 &&
          z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_BACK_]) {
        negate_vals(src, _LAT_SC_);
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
      if (hop_f_z < 0 &&
          z == params[_HOP_POS_BASE_ + 2 * _Z_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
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
      if (hop_b_t < 0 &&
          (2 * t + (eo ^ parity)) ==
              params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_BACK_]) {
        negate_vals(src, _LAT_SC_);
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
      if (hop_f_t < 0 &&
          (2 * t + (eo ^ parity)) ==
              params[_HOP_POS_BASE_ + 2 * _T_ + _HOP_FORWARD_]) {
        negate_vals(src, _LAT_SC_);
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

template <typename T>
__global__ void wilson_dslash_inside_batch(
    void *__restrict__ device_U, void *__restrict__ device_src,
    void *__restrict__ device_dest, void *__restrict__ device_params,
    int n_rhs, long long rhs_stride) {
  // ALGORITHM-NOTE: multi-rank interior kernel: every thread computes one
  // site's local-origin hops; jumps that would leave the local box along a
  // distributed axis are skipped (the matching `wilson_dslash_<dir>_send`
  // gathered them into halo buffers, and the `<dir>_recv` kernels add their
  // contribution after MPI).  x/y/z local wraps are handled here even when
  // grid[axis]>1; t always uses the split recv path (see lattice_wilson_dslash.h).
  // Keep the guard/bounds split identical to the single-rank fused kernel:
  // changing which hop lives inside vs recv changes floating-point summation
  // order and breaks bit-identical iteration/true-residual acceptance tests.
  // Interleave (site, RHS) inside each warp so lanes handling the same site
  // share gauge-link loads through warp coalescing/broadcast.  The arithmetic
  // body still processes exactly one RHS per thread, preserving the validated
  // summation order bit-for-bit.
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int rhs_index = static_cast<int>(threadIdx.x) % n_rhs;
  const int site_in_block = static_cast<int>(threadIdx.x) / n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block + site_in_block;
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
  const size_t rhs_base =
      static_cast<size_t>(rhs_index) * static_cast<size_t>(rhs_stride);
  LatticeComplex<T> *origin_src =
      ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base + idx);
  LatticeComplex<T> *origin_dest =
      ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base + idx);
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

#undef __X__
#undef __Y__
#undef __Z__
#undef __T__
} // namespace qcu
#endif
