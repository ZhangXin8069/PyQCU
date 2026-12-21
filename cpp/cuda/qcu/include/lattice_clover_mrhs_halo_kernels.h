#ifndef _LATTICE_CLOVER_MRHS_HALO_KERNELS_H
#define _LATTICE_CLOVER_MRHS_HALO_KERNELS_H
// Batched Wilson halo send/recv kernels for the fused multi-RHS MG and
// standalone paths.  Bodies are generated from the validated single-RHS
// kernels in cpp/cuda/qcu/src/wilson_dslash.cu with blockIdx.y selecting the
// right-hand side and per-RHS source/destination/halo base offsets.  All RHS
// are processed in one launch per direction while preserving the exact
// per-thread hop/phase arithmetic and halo buffer layout [rhs][halo stride].
namespace qcu {
#define __X__
#define __Y__
#define __Z__
#define __T__
template <typename T>
__global__ void wilson_dslash_x_send_batch(
    void *device_U, void *device_src, void *device_params,
    void *device_b_x_send_vec, void *device_f_x_send_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_x_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_x_send_vec)) + halo_base +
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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_x_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_x_send_vec)) + halo_base +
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

template <typename T>
__global__ void wilson_dslash_y_send_batch(
    void *device_U, void *device_src, void *device_params,
    void *device_b_y_send_vec, void *device_f_y_send_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_y_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_y_send_vec)) + halo_base +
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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_y_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_y_send_vec)) + halo_base +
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

template <typename T>
__global__ void wilson_dslash_z_send_batch(
    void *device_U, void *device_src, void *device_params,
    void *device_b_z_send_vec, void *device_f_z_send_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_z_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_z_send_vec)) + halo_base +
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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_z_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_z_send_vec)) + halo_base +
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

template <typename T>
__global__ void wilson_dslash_t_send_batch(
    void *device_U, void *device_src, void *device_params,
    void *device_b_t_send_vec, void *device_f_t_send_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_t_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_t_send_vec)) + halo_base +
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
    origin_src = ((static_cast<LatticeComplex<T> *>(device_src)) + rhs_base +
                  (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_t_send_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_t_send_vec)) + halo_base +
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
__global__ void wilson_dslash_x_recv_batch(
    void *device_U, void *device_dest, void *device_params,
    void *device_b_x_recv_vec, void *device_f_x_recv_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_x_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_x_recv_vec)) + halo_base +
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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_x_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_x_recv_vec)) + halo_base +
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

template <typename T, bool HopPhase>
__global__ void wilson_dslash_y_recv_batch(
    void *device_U, void *device_dest, void *device_params,
    void *device_b_y_recv_vec, void *device_f_y_recv_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_y_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_y_recv_vec)) + halo_base +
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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_y_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_y_recv_vec)) + halo_base +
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

template <typename T, bool HopPhase>
__global__ void wilson_dslash_z_recv_batch(
    void *device_U, void *device_dest, void *device_params,
    void *device_b_z_recv_vec, void *device_f_z_recv_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_z_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_z_recv_vec)) + halo_base +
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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_z_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_z_recv_vec)) + halo_base +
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

template <typename T, bool HopPhase>
__global__ void wilson_dslash_t_recv_batch(
    void *device_U, void *device_dest, void *device_params,
    void *device_b_t_recv_vec, void *device_f_t_recv_vec, int n_rhs,
    long long vec_stride, long long halo_stride) {
  const int rhs_index = static_cast<int>(blockIdx.y);
  if (rhs_index < 0 || rhs_index >= n_rhs) return;
  const long long rhs_base = static_cast<long long>(rhs_index) * vec_stride;
  const long long halo_base = static_cast<long long>(rhs_index) * halo_stride;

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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_b_t_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_b_t_recv_vec)) + halo_base +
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
    origin_dest = ((static_cast<LatticeComplex<T> *>(device_dest)) + rhs_base +
                   (((x * lat_y + y) * lat_z + z) * lat_t + t));
    origin_f_t_recv_vec =
        ((static_cast<LatticeComplex<T> *>(device_f_t_recv_vec)) + halo_base +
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

template <typename T, bool HopPhase = false>
inline void launch_wilson_recv_batch(bool phase, int dim, dim3 grid,
                                     dim3 block, cudaStream_t stream,
                                     void *U, void *dest, void *params,
                                     void *backward, void *forward, int n_rhs,
                                     long long vec_stride,
                                     long long halo_stride) {
#define _QCU_LAUNCH_RECV_BATCH_(SUFFIX)                                         \
  do {                                                                          \
    if (phase) {                                                                \
      wilson_dslash_##SUFFIX##_recv_batch<T, true>                              \
          <<<grid, block, 0, stream>>>(U, dest, params, backward, forward,      \
                                       n_rhs, vec_stride, halo_stride);         \
    } else {                                                                    \
      wilson_dslash_##SUFFIX##_recv_batch<T, false>                             \
          <<<grid, block, 0, stream>>>(U, dest, params, backward, forward,      \
                                       n_rhs, vec_stride, halo_stride);         \
    }                                                                           \
  } while (0)
  switch (dim) {
  case 0: _QCU_LAUNCH_RECV_BATCH_(x); break;
  case 1: _QCU_LAUNCH_RECV_BATCH_(y); break;
  case 2: _QCU_LAUNCH_RECV_BATCH_(z); break;
  default: _QCU_LAUNCH_RECV_BATCH_(t); break;
  }
#undef _QCU_LAUNCH_RECV_BATCH_
}
#undef __X__
#undef __Y__
#undef __Z__
#undef __T__
}  // namespace qcu
#endif
