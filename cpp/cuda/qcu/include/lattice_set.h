#ifndef _LATTICE_SET_H
#define _LATTICE_SET_H
#pragma once
#include "./boundary_phase.h"
#include "./define.h"
#include "./lattice_cuda.h"
namespace qcu {
template <typename T>
__global__ void give_param(void *device_param, int vals_index, int val);
// ALGORITHM-NOTE (2026-12-18): LatticeSet is the runtime core of CUDA/DCU QCU:
//   * Geometry/layout: `give()` copies from the public params (int32[58]) into
//     host_params and halves `_LAT_T_` (after global checkerboard parity
//     compression the time axis only has T/2 left) -- so every `lat_t`/`lat_4dim`
//     seen by C++ kernels is the parity-compressed size; callers separately keep
//     places that need physical T (e.g. `_LAT_T_` restoration, Lt_full). The 3D
//     Laplacian plan (-2) does not compress (forces `_LAT_T_` to 1).
//   * There are 5 device_params copies: no_dag/dag x even/odd + a generic
//     version; after copying they only change the `_PARITY_`/`_DAGGER_` two slots
//     so that `run_eo/oe` and dagger variants can select the kernel branch
//     directly, avoiding extra scalars per launch.
//   * The 5 compute streams (main=`stream`, `streams[_a_.._d_]`) support the
//     BiCGStab/MG pipeline:
//       main   : dslash/fine MatVec
//       _a_    : dot(r_tilde,r) -> beta -> p -> s -> r/x updates
//       _b_    : rho_prev -> x update
//       _c_    : dot(t,s), dot(r,r) convergence check
//       _d_    : dot(r_tilde,v) -> alpha -> dot(t,t) -> omega
//     There are also 4 `stream_dims[_DIM_]`: the old multi-rank Wilson path used
//     them for per-direction parallel send/recv; since the 2026-12-16
//     multi-rank single-stream fast path, send/inside are placed back on the
//     main stream, and `stream_dims[0]` is used as a dedicated D2H/H2D copy
//     stream overlapped with the inside kernel/MPI exchange. The
//     `stream_memcpy[_WARDS_]` array is a reserved field not used by the current
//     implementation (do not assume it is allocated).
//   * device_vals: the only place BiCGStab scalars may reside (`_tmp0_/_tmp1_/
//     _rho_` etc., slot indices in define.h); no scalar host memcpy/sync in the
//     loop; stopping decisions use D2H at explicitly chosen iteration points.
//   * device_vec0/1/2: shared scratch for each solver (semantics defined by the
//     caller, e.g. Clover BiCGStab uses vec0/vec1 to hold D_slash results, MG
//     uses vec0..2 for restrict/prolong/fine residual); **buffer aliasing between
//     different callers has caused silent errors** (e.g. MG's MR residual must
//     not use device_vec1); verify ownership before changing.
//   * halo buffers: `device_{send,recv}_vec[_WARDS_]` are the 8-direction face
//     buffers for fermions; `device_u_1dim_*/device_u_2dim_*` are the 4-direction
//     forward/backward gauge buffers needed by Clover construction and stout +
//     the 2D corner gauge buffers for 6 direction pairs x 4 B/F combinations
//     (multi-rank Clover plaquettes may span two directions and need corner
//     links); `owns_gauge_halo_` is allocated only for the decomposed mesh of
//     plan=-1 (stout).
//   * cublas handle: by default uses `qcu_cublas_create_bypass` (lattice_cuda.h);
//     small-vector/scalar operations are performed by qcu_bypass_* kernels to
//     bypass cuBLAS call overhead; whenever `PYQCU_NATIVE_CUBLAS` is set in the
//     environment (any value, conventionally 1) it switches back to a real
//     cuBLAS handle (diagnosis/A-B comparison; `qcu_cublas_bypass_enabled()`
//     tests `getenv(...) == nullptr`, not only "=1").
//   * Device binding: with multi-process MPI (comm_size>1), selects the device by
//     local rank; a single MPI rank does not force `cudaSetDevice(0)` (the
//     multi-thread multi-GPU test driver already binds thread devices
//     externally).
template <typename T> struct LatticeSet {
  int lat_2dim[_2DIM_];
  int lat_3dim[_3DIM_];
  int lat_4dim;
  int lat_3dim_C[_3DIM_];
  int lat_4dim_C;
  int lat_3dim_Half_SC[_3DIM_];
  int lat_3dim_SC[_3DIM_];
  int lat_4dim_SC;
  int lat_4dim_SCSC;
  int lat_4dim_DCC;
  dim3 gridDim_3dim[_3DIM_];
  dim3 gridDim_2dim[_2DIM_];
  dim3 gridDim;
  dim3 blockDim;
  cublasHandle_t cublasH;
  cudaStream_t stream;
  cublasHandle_t cublasHs[_DIM_];
  cudaStream_t streams[_DIM_];
  cudaStream_t stream_dims[_DIM_];
  cudaStream_t stream_memcpy[_WARDS_];
  float time;
  int last_iterations = 0;
  cudaEvent_t start, stop;
  cudaError_t err;
  int move[_BF_];
  int move_wards[_WARDS_ + _WARDS_2DIM_];
  int grid_1dim[_1DIM_];
  int grid_2dim[_2DIM_];
  int grid_3dim[_3DIM_];
  int grid_index_1dim[_1DIM_];
  MPI_Request send_request[_WARDS_];
  MPI_Request recv_request[_WARDS_];
  int host_params[_HOP_PARAMS_SIZE_];
  T host_argv[_ARGV_SIZE_];
  MPI_Comm comm = MPI_COMM_WORLD;
  bool owns_comm = false;
  // The gauge-only plan (-1, gauss gauge / stout) allocates the gauge
  // face/corner halos only when the process grid is decomposed, and only
  // for the native multi-rank stout kernel that reads them directly.
  bool owns_gauge_halo_ = false;
  void *device_send_vec[_WARDS_];
  void *device_recv_vec[_WARDS_];
  void *host_send_vec[_WARDS_];
  void *host_recv_vec[_WARDS_];
  void *device_u_1dim_send_vec[_WARDS_];
  void *device_u_1dim_recv_vec[_WARDS_];
  void *device_u_2dim_send_vec[_2DIM_ * _BF_ * _BF_];
  void *device_u_2dim_recv_vec[_2DIM_ * _BF_ * _BF_];
  void *host_u_1dim_send_vec[_WARDS_];
  void *host_u_1dim_recv_vec[_WARDS_];
  void *host_u_2dim_send_vec[_2DIM_ * _BF_ * _BF_];
  void *host_u_2dim_recv_vec[_2DIM_ * _BF_ * _BF_];
  void *device_params;
  void *device_params_even_no_dag;
  void *device_params_odd_no_dag;
  void *device_params_even_dag;
  void *device_params_odd_dag;
  void *device_vec0;
  void *device_vec1;
  void *device_vec2;
  void *device_vals;
  void give(void *_params, void *_argv, const long long *_set_ptrs = nullptr) {
    set_ptrs_ = _set_ptrs;
    for (int i = 0; i < _PARAMS_SIZE_; i++) {
      host_params[i] = static_cast<int *>(_params)[i];
    }
    // Boundary-phase hop signs live in the device-only extension of the params
    // block (slots _HOP_SIGN_BASE_ .. +7).  Zero first: a caller that never
    // touches QCU_BOUNDARY_PHASE keeps every direction periodic, and any
    // private params buffer that is zero-initialised does the same.
    for (int i = _PARAMS_SIZE_; i < _HOP_PARAMS_SIZE_; i++) {
      host_params[i] = 0;
    }
    if (host_params[_SET_PLAN_] ==
        _SET_PLAN_N_2_) // just for laplacian // no even-odd
    {
      printf("just for laplacian, lat_t = 1, lat_d = 3, no even-odd\n");
      host_params[_LAT_T_] = 1;
    } else {
      // ALGORITHM-NOTE: parity compression turns physical time T into T/2 (under
      // global checkerboard the t parity of each parity half is determined by
      // x+y+z, so only t/2 time slices need to be stored).
      // All kernels' `lat_t` reads the halved value; the 8 boundary phase hop
      // sign slots are recomputed against the physical boundary in
      // fill_hop_signs().
      host_params[_LAT_T_] /= _EVEN_ODD_; // even-odd
    }
    host_params[_LAT_XYZT_] = host_params[_LAT_X_] * host_params[_LAT_Y_] *
                              host_params[_LAT_Z_] * host_params[_LAT_T_];
    if (static_cast<int *>(_params)[_PARITY_] == _EVEN_) {
      host_params[_PARITY_] = _EVEN_;
    } else if (static_cast<int *>(_params)[_PARITY_] == _ODD_) {
      host_params[_PARITY_] = _ODD_;
    } else {
      printf("error in parity\n");
      host_params[_PARITY_] = _EVEN_;
    }
    if (static_cast<int *>(_params)[_DAGGER_] == _NO_USE_) {
      host_params[_DAGGER_] = _NO_USE_;
    } else if (static_cast<int *>(_params)[_DAGGER_] == _USE_) {
      host_params[_DAGGER_] = _USE_;
    } else {
      printf("error in dagger\n");
      host_params[_DAGGER_] = _NO_USE_;
    }
    for (int i = 0; i < _ARGV_SIZE_; i++) {
      host_argv[i] = static_cast<T *>(_argv)[i];
    }
    // Four-direction global boundary phase.  The environment variable
    // QCU_BOUNDARY_PHASE="p_x,p_y,p_z,p_t" is the activation path (mirroring
    // KUPL_BOUNDARY_PHASE); _NODE_RANK_ is refreshed in init() from the real
    // communicator, so the hop signs are recomputed there as well.
    fill_hop_signs();
  }

  // Recompute the eight global-boundary hop signs from the current grid/rank
  // and QCU_BOUNDARY_PHASE.  Safe to call whenever _NODE_RANK_ changes.
  void fill_hop_signs() {
    int local[_HOP_PARAMS_SIZE_];
    for (int i = 0; i < _PARAMS_SIZE_; i++) {
      local[i] = host_params[i];
    }
    for (int i = _PARAMS_SIZE_; i < _HOP_PARAMS_SIZE_; i++) {
      local[i] = 0;
    }
    fill_params_hop_signs(local, set_ptrs_);
    for (int i = _PARAMS_SIZE_; i < _HOP_PARAMS_SIZE_; i++) {
      host_params[i] = local[i];
    }
  }

  void sync_parity(int parity) {
    const int value = parity == _ODD_ ? _ODD_ : _EVEN_;
    if (host_params[_PARITY_] == value) {
      return;
    }
    host_params[_PARITY_] = value;
    if (host_params[_TEST_IN_CPU_] == 1 || device_params == nullptr) {
      return;
    }
    checkCudaErrors(cudaMemcpyAsync(
        static_cast<char *>(device_params) + _PARITY_ * sizeof(int),
        host_params + _PARITY_, sizeof(int), cudaMemcpyHostToDevice, stream));
    give_param<T><<<1, 1, 0, stream>>>(
        device_params_even_no_dag, _PARITY_, _EVEN_);
    give_param<T><<<1, 1, 0, stream>>>(
        device_params_odd_no_dag, _PARITY_, _ODD_);
    give_param<T><<<1, 1, 0, stream>>>(
        device_params_even_dag, _PARITY_, _EVEN_);
    give_param<T><<<1, 1, 0, stream>>>(
        device_params_odd_dag, _PARITY_, _ODD_);
  }
  // Shared pointer table of the transaction that constructed this set.  Only
  // the boundary-phase word is read from it (host side), so the kernels never
  // see it.
  const long long *set_ptrs_ = nullptr;

  void init() {
    refresh_runtime_block_size();
    {   // basic set
      { // give params
        blockDim = runtime_block_size();
        int world_rank = 0;
        int world_size = 1;
        checkMpiErrors(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank));
        checkMpiErrors(MPI_Comm_size(MPI_COMM_WORLD, &world_size));
        const int grid_product = host_params[_GRID_X_] * host_params[_GRID_Y_] *
                                 host_params[_GRID_Z_] * host_params[_GRID_T_];
        const bool serial_local_context =
            host_params[_NODE_SIZE_] == 1 && grid_product == 1 && world_size > 1;
        if (serial_local_context) {
          checkMpiErrors(
              MPI_Comm_split(MPI_COMM_WORLD, world_rank, 0, &comm));
          owns_comm = true;
        }
        checkMpiErrors(MPI_Comm_rank(comm, host_params + _NODE_RANK_));
        checkMpiErrors(MPI_Comm_size(comm, host_params + _NODE_SIZE_));
        // The real rank/communicator is only final here, so the boundary hop
        // signs must be (re)derived after this point, not in give().
        fill_hop_signs();
        grid_1dim[_X_] = host_params[_GRID_X_];
        grid_1dim[_Y_] = host_params[_GRID_Y_];
        grid_1dim[_Z_] = host_params[_GRID_Z_];
        grid_1dim[_T_] = host_params[_GRID_T_];
        grid_2dim[_XY_] = host_params[_GRID_X_] * host_params[_GRID_Y_];
        grid_2dim[_XZ_] = host_params[_GRID_X_] * host_params[_GRID_Z_];
        grid_2dim[_XT_] = host_params[_GRID_X_] * host_params[_GRID_T_];
        grid_2dim[_YZ_] = host_params[_GRID_Y_] * host_params[_GRID_Z_];
        grid_2dim[_YT_] = host_params[_GRID_Y_] * host_params[_GRID_T_];
        grid_2dim[_ZT_] = host_params[_GRID_Z_] * host_params[_GRID_T_];
        grid_3dim[_YZT_] = host_params[_GRID_Y_] * host_params[_GRID_Z_] *
                           host_params[_GRID_T_];
        grid_3dim[_XZT_] = host_params[_GRID_X_] * host_params[_GRID_Z_] *
                           host_params[_GRID_T_];
        grid_3dim[_XYT_] = host_params[_GRID_X_] * host_params[_GRID_Y_] *
                           host_params[_GRID_T_];
        grid_3dim[_XYZ_] = host_params[_GRID_X_] * host_params[_GRID_Y_] *
                           host_params[_GRID_Z_];
        { // splite by [x,y,z,t]
          int tmp;
          tmp = host_params[_NODE_RANK_];
          grid_index_1dim[_X_] = tmp / grid_3dim[_YZT_];
          tmp -= grid_index_1dim[_X_] * grid_3dim[_YZT_];
          grid_index_1dim[_Y_] = tmp / grid_2dim[_ZT_];
          tmp -= grid_index_1dim[_Y_] * grid_2dim[_ZT_];
          grid_index_1dim[_Z_] = tmp / grid_1dim[_T_];
          grid_index_1dim[_T_] = tmp - grid_index_1dim[_Z_] * grid_1dim[_T_];
        }
        lat_2dim[_XY_] = host_params[_LAT_X_] * host_params[_LAT_Y_];
        lat_2dim[_XZ_] = host_params[_LAT_X_] * host_params[_LAT_Z_];
        lat_2dim[_XT_] = host_params[_LAT_X_] * host_params[_LAT_T_];
        lat_2dim[_YZ_] = host_params[_LAT_Y_] * host_params[_LAT_Z_];
        lat_2dim[_YT_] = host_params[_LAT_Y_] * host_params[_LAT_T_];
        lat_2dim[_ZT_] = host_params[_LAT_Z_] * host_params[_LAT_T_];
        // BUGFIX 2026-07-28 R2: use ceiling division to handle cases where
        // lat_*dim is not a multiple of runtime_block_size(). Integer division truncates,
        // silently skipping the remaining sites. The main dslash kernel has
        // a corresponding bounds guard (if idx >= volume, return).
        // For typical lattice dimensions (powers of 2, multiples of BLOCK_SIZE=16),
        // the ceiling form is equivalent to floor division.
        gridDim_2dim[_XY_] = (lat_2dim[_XY_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_2dim[_XZ_] = (lat_2dim[_XZ_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_2dim[_XT_] = (lat_2dim[_XT_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_2dim[_YZ_] = (lat_2dim[_YZ_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_2dim[_YT_] = (lat_2dim[_YT_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_2dim[_ZT_] = (lat_2dim[_ZT_] + runtime_block_size() - 1) / runtime_block_size();
        lat_3dim[_YZT_] =
            host_params[_LAT_Y_] * host_params[_LAT_Z_] * host_params[_LAT_T_];
        lat_3dim[_XZT_] =
            host_params[_LAT_X_] * host_params[_LAT_Z_] * host_params[_LAT_T_];
        lat_3dim[_XYT_] =
            host_params[_LAT_X_] * host_params[_LAT_Y_] * host_params[_LAT_T_];
        lat_3dim[_XYZ_] =
            host_params[_LAT_X_] * host_params[_LAT_Y_] * host_params[_LAT_Z_];
        gridDim_3dim[_YZT_] = (lat_3dim[_YZT_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_3dim[_XZT_] = (lat_3dim[_XZT_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_3dim[_XYT_] = (lat_3dim[_XYT_] + runtime_block_size() - 1) / runtime_block_size();
        gridDim_3dim[_XYZ_] = (lat_3dim[_XYZ_] + runtime_block_size() - 1) / runtime_block_size();
        lat_4dim = host_params[_LAT_XYZT_];
        lat_4dim_C = lat_4dim * _LAT_C_;
        lat_4dim_SC = lat_4dim * _LAT_SC_;
        lat_4dim_SCSC = lat_4dim * _LAT_SCSC_;
        lat_4dim_DCC = lat_4dim * _LAT_CCD_;
        gridDim = (lat_4dim + runtime_block_size() - 1) / runtime_block_size();
        for (int i = 0; i < _DIM_; i++) {
          lat_3dim_C[i] = lat_3dim[i] * _LAT_C_;
          lat_3dim_Half_SC[i] = lat_3dim[i] * _LAT_HALF_SC_;
          lat_3dim_SC[i] = lat_3dim[i] * _LAT_SC_;
        }
      }
      { // give move wards
        move_backward(move_wards[_B_X_], grid_index_1dim[_X_], grid_1dim[_X_]);
        move_backward(move_wards[_B_Y_], grid_index_1dim[_Y_], grid_1dim[_Y_]);
        move_backward(move_wards[_B_Z_], grid_index_1dim[_Z_], grid_1dim[_Z_]);
        move_backward(move_wards[_B_T_], grid_index_1dim[_T_], grid_1dim[_T_]);
        move_forward(move_wards[_F_X_], grid_index_1dim[_X_], grid_1dim[_X_]);
        move_forward(move_wards[_F_Y_], grid_index_1dim[_Y_], grid_1dim[_Y_]);
        move_forward(move_wards[_F_Z_], grid_index_1dim[_Z_], grid_1dim[_Z_]);
        move_forward(move_wards[_F_T_], grid_index_1dim[_T_], grid_1dim[_T_]);
      }
      { // splite by [x,y,z,t]
        move_wards[_B_T_] = host_params[_NODE_RANK_] + move_wards[_B_T_];
        move_wards[_B_Z_] =
            host_params[_NODE_RANK_] + move_wards[_B_Z_] * grid_1dim[_T_];
        move_wards[_B_Y_] =
            host_params[_NODE_RANK_] + move_wards[_B_Y_] * grid_2dim[_ZT_];
        move_wards[_B_X_] =
            host_params[_NODE_RANK_] + move_wards[_B_X_] * grid_3dim[_YZT_];
        move_wards[_F_T_] = host_params[_NODE_RANK_] + move_wards[_F_T_];
        move_wards[_F_Z_] =
            host_params[_NODE_RANK_] + move_wards[_F_Z_] * grid_1dim[_T_];
        move_wards[_F_Y_] =
            host_params[_NODE_RANK_] + move_wards[_F_Y_] * grid_2dim[_ZT_];
        move_wards[_F_X_] =
            host_params[_NODE_RANK_] + move_wards[_F_X_] * grid_3dim[_YZT_];
      }
      {   // give move wards
        { // splite by [x,y,z,t]
          int tmp;
          { // BB
            move_backward(tmp, grid_index_1dim[_Y_], grid_1dim[_Y_]);
            move_wards[_BX_BY_] = move_wards[_B_X_] + tmp * grid_2dim[_ZT_];
            move_backward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_BX_BZ_] = move_wards[_B_X_] + tmp * grid_1dim[_T_];
            move_backward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_BX_BT_] = move_wards[_B_X_] + tmp;
            move_backward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_BY_BZ_] = move_wards[_B_Y_] + tmp * grid_1dim[_T_];
            move_backward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_BY_BT_] = move_wards[_B_Y_] + tmp;
            move_backward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_BZ_BT_] = move_wards[_B_Z_] + tmp;
          }
          { // FB
            move_backward(tmp, grid_index_1dim[_Y_], grid_1dim[_Y_]);
            move_wards[_FX_BY_] = move_wards[_F_X_] + tmp * grid_2dim[_ZT_];
            move_backward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_FX_BZ_] = move_wards[_F_X_] + tmp * grid_1dim[_T_];
            move_backward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_FX_BT_] = move_wards[_F_X_] + tmp;
            move_backward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_FY_BZ_] = move_wards[_F_Y_] + tmp * grid_1dim[_T_];
            move_backward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_FY_BT_] = move_wards[_F_Y_] + tmp;
            move_backward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_FZ_BT_] = move_wards[_F_Z_] + tmp;
          }
          { // FB
            move_forward(tmp, grid_index_1dim[_Y_], grid_1dim[_Y_]);
            move_wards[_BX_FY_] = move_wards[_B_X_] + tmp * grid_2dim[_ZT_];
            move_forward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_BX_FZ_] = move_wards[_B_X_] + tmp * grid_1dim[_T_];
            move_forward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_BX_FT_] = move_wards[_B_X_] + tmp;
            move_forward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_BY_FZ_] = move_wards[_B_Y_] + tmp * grid_1dim[_T_];
            move_forward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_BY_FT_] = move_wards[_B_Y_] + tmp;
            move_forward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_BZ_FT_] = move_wards[_B_Z_] + tmp;
          }
          { // FF
            move_forward(tmp, grid_index_1dim[_Y_], grid_1dim[_Y_]);
            move_wards[_FX_FY_] = move_wards[_F_X_] + tmp * grid_2dim[_ZT_];
            move_forward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_FX_FZ_] = move_wards[_F_X_] + tmp * grid_1dim[_T_];
            move_forward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_FX_FT_] = move_wards[_F_X_] + tmp;
            move_forward(tmp, grid_index_1dim[_Z_], grid_1dim[_Z_]);
            move_wards[_FY_FZ_] = move_wards[_F_Y_] + tmp * grid_1dim[_T_];
            move_forward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_FY_FT_] = move_wards[_F_Y_] + tmp;
            move_forward(tmp, grid_index_1dim[_T_], grid_1dim[_T_]);
            move_wards[_FZ_FT_] = move_wards[_F_Z_] + tmp;
          }
        }
      }
      if (host_params[_TEST_IN_CPU_] != 1) {
        {
          const int gauge_grid_product =
              host_params[_GRID_X_] * host_params[_GRID_Y_] *
              host_params[_GRID_Z_] * host_params[_GRID_T_];
          owns_gauge_halo_ =
              host_params[_SET_PLAN_] == _SET_PLAN_N_1_ &&
              gauge_grid_product != 1;
          if (owns_gauge_halo_) {
            for (int i = 0; i < _DIM_; i++) {
              checkCudaErrors(cudaStreamCreateWithFlags(
                  &stream_dims[i], cudaStreamNonBlocking));
            }
          }
        }
        {
          cudaEventCreate(&start);
          cudaEventCreate(&stop);
          cudaEventRecord(start, 0);
          cudaEventSynchronize(start);
          // checkCudaErrors(cudaSetDevice(host_params[_NODE_RANK_])); // !!!!!!
          // One rank per GPU (local rank within the shared-memory node).
          // _TEST_SINGLE_GPU_MULTI_RANK_ forces device 0 for single-GPU
          // multi-rank MPI tests (see define.h).
          // BUGFIX 2026-08-14 (P100/sm_60 multi-thread multi-GPU): a single MPI
          // rank must not force cudaSetDevice(0) -- in MultiGpuMultigrid's
          // one-thread-per-GPU mode the thread has already bound its device via
          // torch.cuda.set_device(dev_id); switching C++ back to device 0 makes
          // subsequent kernels on V100 write P100 memory -> illegal memory
          // access. Bind the device by local rank only for multi-process
          // distribution (comm_size>1).
          {
            int _comm_size = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &_comm_size);
            if (_comm_size > 1) {
              int _visible_devices = 0;
              checkCudaErrors(cudaGetDeviceCount(&_visible_devices));
              int _device =
                  _TEST_SINGLE_GPU_MULTI_RANK_ ? 0 : getRuntimeDevice();
              if (_device < 0 || _device >= _visible_devices) _device = 0;
              checkCudaErrors(cudaSetDevice(_device));
            }
          } // !!!!!!
        }
        { // give basic cuda setup
          checkCudaErrors(
              cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
          if (qcu_cublas_bypass_enabled()) {
            cublasH = qcu_cublas_create_bypass(stream);
          } else {
            CUBLAS_CHECK(cublasCreate(&cublasH));
            CUBLAS_CHECK(cublasSetStream(cublasH, stream));
          }
        }
        { // give device params
          checkCudaErrors(cudaMallocAsync(&device_params,
                                          _HOP_PARAMS_SIZE_ * sizeof(int), stream));
          checkCudaErrors(cudaMallocAsync(&device_params_even_no_dag,
                                          _HOP_PARAMS_SIZE_ * sizeof(int), stream));
          checkCudaErrors(cudaMallocAsync(&device_params_odd_no_dag,
                                          _HOP_PARAMS_SIZE_ * sizeof(int), stream));
          checkCudaErrors(cudaMallocAsync(&device_params_even_dag,
                                          _HOP_PARAMS_SIZE_ * sizeof(int), stream));
          checkCudaErrors(cudaMallocAsync(&device_params_odd_dag,
                                          _HOP_PARAMS_SIZE_ * sizeof(int), stream));
          checkCudaErrors(cudaMemcpyAsync(device_params, host_params,
                                          _HOP_PARAMS_SIZE_ * sizeof(int),
                                          cudaMemcpyHostToDevice, stream));
          checkCudaErrors(cudaMemcpyAsync(
              device_params_even_no_dag, host_params,
              _HOP_PARAMS_SIZE_ * sizeof(int), cudaMemcpyHostToDevice, stream));
          give_param<T><<<1, 1, 0, stream>>>(device_params_even_no_dag,
                                             _PARITY_, _EVEN_);
          give_param<T><<<1, 1, 0, stream>>>(device_params_even_no_dag,
                                             _DAGGER_, _NO_USE_);
          checkCudaErrors(cudaMemcpyAsync(device_params_odd_no_dag, host_params,
                                          _HOP_PARAMS_SIZE_ * sizeof(int),
                                          cudaMemcpyHostToDevice, stream));
          give_param<T>
              <<<1, 1, 0, stream>>>(device_params_odd_no_dag, _PARITY_, _ODD_);
          give_param<T><<<1, 1, 0, stream>>>(device_params_odd_no_dag, _DAGGER_,
                                             _NO_USE_);
          checkCudaErrors(cudaMemcpyAsync(device_params_even_dag, host_params,
                                          _HOP_PARAMS_SIZE_ * sizeof(int),
                                          cudaMemcpyHostToDevice, stream));
          give_param<T>
              <<<1, 1, 0, stream>>>(device_params_even_dag, _PARITY_, _EVEN_);
          give_param<T>
              <<<1, 1, 0, stream>>>(device_params_even_dag, _DAGGER_, _USE_);
          checkCudaErrors(cudaMemcpyAsync(device_params_odd_dag, host_params,
                                          _HOP_PARAMS_SIZE_ * sizeof(int),
                                          cudaMemcpyHostToDevice, stream));
          give_param<T>
              <<<1, 1, 0, stream>>>(device_params_odd_dag, _PARITY_, _ODD_);
          give_param<T>
              <<<1, 1, 0, stream>>>(device_params_odd_dag, _DAGGER_, _USE_);
        }
      }
      if (host_params[_SET_PLAN_] == _SET_PLAN_N_2_) // just for laplacian
      {
        for (int i = 0; i < _DIM_; i++) { // give cuda setup
          checkCudaErrors(cudaStreamCreateWithFlags(&stream_dims[i],
                                                    cudaStreamNonBlocking));
        }
        for (int i = 0; i < _DIM_; i++) { // give memory malloc
          checkCudaErrors(cudaMallocAsync(
              &device_send_vec[i * _BF_],
              lat_3dim_C[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_send_vec[i * _BF_ + 1],
              lat_3dim_C[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_recv_vec[i * _BF_],
              lat_3dim_C[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_recv_vec[i * _BF_ + 1],
              lat_3dim_C[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(
              cudaMallocHost(&host_send_vec[i * _BF_],
                             lat_3dim_C[i] * sizeof(LatticeComplex<T>)));
          checkCudaErrors(
              cudaMallocHost(&host_send_vec[i * _BF_ + 1],
                             lat_3dim_C[i] * sizeof(LatticeComplex<T>)));
          checkCudaErrors(
              cudaMallocHost(&host_recv_vec[i * _BF_],
                             lat_3dim_C[i] * sizeof(LatticeComplex<T>)));
          checkCudaErrors(
              cudaMallocHost(&host_recv_vec[i * _BF_ + 1],
                             lat_3dim_C[i] * sizeof(LatticeComplex<T>)));
        }
      }
      if (host_params[_SET_PLAN_] >= _SET_PLAN0_) // for wilson dslash
      {
        for (int i = 0; i < _DIM_; i++) { // give cuda setup
          checkCudaErrors(cudaStreamCreateWithFlags(&stream_dims[i],
                                                    cudaStreamNonBlocking));
        }
        for (int i = 0; i < _DIM_; i++) { // give memory malloc
          checkCudaErrors(cudaMallocAsync(
              &device_send_vec[i * _BF_],
              lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_send_vec[i * _BF_ + 1],
              lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_recv_vec[i * _BF_],
              lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_recv_vec[i * _BF_ + 1],
              lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(
              cudaMallocHost(&host_send_vec[i * _BF_],
                             lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>)));
          checkCudaErrors(
              cudaMallocHost(&host_send_vec[i * _BF_ + 1],
                             lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>)));
          checkCudaErrors(
              cudaMallocHost(&host_recv_vec[i * _BF_],
                             lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>)));
          checkCudaErrors(
              cudaMallocHost(&host_recv_vec[i * _BF_ + 1],
                             lat_3dim_Half_SC[i] * sizeof(LatticeComplex<T>)));
        }
      }
      if (host_params[_SET_PLAN_] >=
          _SET_PLAN1_) // just for bistabcg and cg and the whole dslash for them
      {
        for (int i = 0; i < _DIM_; i++) { // give cuda setup
          checkCudaErrors(
              cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
          if (qcu_cublas_bypass_enabled()) {
            cublasHs[i] = qcu_cublas_create_bypass(streams[i]);
          } else {
            CUBLAS_CHECK(cublasCreate(&cublasHs[i]));
            CUBLAS_CHECK(cublasSetStream(cublasHs[i], streams[i]));
          }
        }
        {
          checkCudaErrors(cudaStreamSynchronize(stream));
          checkCudaErrors(cudaMallocAsync(
              &device_vec0, lat_4dim_SC * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_vec1, lat_4dim_SC * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_vec2, lat_4dim_SC * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_vals, _vals_size_ * sizeof(LatticeComplex<T>), stream));
          give_1custom<T>
              <<<1, 1, 0, stream>>>(device_vals, _lat_4dim_, T(lat_4dim), 0.0);
          checkCudaErrors(cudaStreamSynchronize(stream));
        }
      }
      if (host_params[_SET_PLAN_] >= _SET_PLAN2_ || owns_gauge_halo_) // for clover dslash / stout halo
      {
        // give memory malloc
        for (int i = 0; i < _DIM_; i++) { // u in 1dim move
          checkCudaErrors(cudaMallocAsync(
              &device_u_1dim_send_vec[i * _BF_],
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_1dim_send_vec[i * _BF_ + 1],
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_1dim_recv_vec[i * _BF_],
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>), stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_1dim_recv_vec[i * _BF_ + 1],
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>), stream));
          host_u_1dim_send_vec[i * _BF_] = (void *)malloc(
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>));
          host_u_1dim_send_vec[i * _BF_ + 1] = (void *)malloc(
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>));
          host_u_1dim_recv_vec[i * _BF_] = (void *)malloc(
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>));
          host_u_1dim_recv_vec[i * _BF_ + 1] = (void *)malloc(
              lat_3dim[i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>));
        }
        for (int i = 0; i < _2DIM_; i++) { // u in 2dim move
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_send_vec[i * _BF_ * _BF_ + 0],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_recv_vec[i * _BF_ * _BF_ + 0],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_send_vec[i * _BF_ * _BF_ + 1],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_recv_vec[i * _BF_ * _BF_ + 1],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_send_vec[i * _BF_ * _BF_ + 2],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_recv_vec[i * _BF_ * _BF_ + 2],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_send_vec[i * _BF_ * _BF_ + 3],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          checkCudaErrors(cudaMallocAsync(
              &device_u_2dim_recv_vec[i * _BF_ * _BF_ + 3],
              lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ * sizeof(LatticeComplex<T>),
              stream));
          host_u_2dim_send_vec[i * _BF_ * _BF_ + 0] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_recv_vec[i * _BF_ * _BF_ + 0] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_send_vec[i * _BF_ * _BF_ + 1] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_recv_vec[i * _BF_ * _BF_ + 1] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_send_vec[i * _BF_ * _BF_ + 2] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_recv_vec[i * _BF_ * _BF_ + 2] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_send_vec[i * _BF_ * _BF_ + 3] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
          host_u_2dim_recv_vec[i * _BF_ * _BF_ + 3] =
              (void *)malloc(lat_2dim[_2DIM_ - 1 - i] * _LAT_PCCD_ *
                             sizeof(LatticeComplex<T>));
        }
      }
      { // init end
        checkCudaErrors(cudaStreamSynchronize(stream));
      }
    }
  }
  int max_iter() { return host_params[_MAX_ITER_]; }
  T kappa() { return 1 / (2 * host_argv[_MASS_] + 8); }
  T csw() { return host_argv[_CSW_]; }
  T clover_coefficient() { return kappa() * csw(); }
  T atol() { return host_argv[_ATOL_]; }
  T atol2() { return host_argv[_ATOL_] * host_argv[_ATOL_]; }
  T sigma() { return host_argv[_SIGMA_]; }
  float get_time() {
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time, start, stop);
    return time; // ms
  }
  void end() {
    if (host_params[_TEST_IN_CPU_] != 1) {
      checkCudaErrors(cudaStreamSynchronize(stream));
      checkCudaErrors(cudaFreeAsync(device_params, stream));
      checkCudaErrors(cudaFreeAsync(device_params_even_no_dag, stream));
      checkCudaErrors(cudaFreeAsync(device_params_odd_no_dag, stream));
      checkCudaErrors(cudaFreeAsync(device_params_even_dag, stream));
      checkCudaErrors(cudaFreeAsync(device_params_odd_dag, stream));
      if (host_params[_SET_PLAN_] == _SET_PLAN_N_2_) // just for laplacian
      {
        for (int i = 0; i < _DIM_; i++) {
          checkCudaErrors(cudaStreamSynchronize(stream_dims[i]));
          checkCudaErrors(cudaStreamDestroy(stream_dims[i]));
          checkCudaErrors(cudaFreeAsync(device_send_vec[i * _BF_], stream));
          checkCudaErrors(cudaFreeAsync(device_send_vec[i * _BF_ + 1], stream));
          checkCudaErrors(cudaFreeAsync(device_recv_vec[i * _BF_], stream));
          checkCudaErrors(cudaFreeAsync(device_recv_vec[i * _BF_ + 1], stream));
          checkCudaErrors(cudaFreeHost(host_send_vec[i * _BF_]));
          checkCudaErrors(cudaFreeHost(host_send_vec[i * _BF_ + 1]));
          checkCudaErrors(cudaFreeHost(host_recv_vec[i * _BF_]));
          checkCudaErrors(cudaFreeHost(host_recv_vec[i * _BF_ + 1]));
        }
      }
      if (host_params[_SET_PLAN_] >= _SET_PLAN0_) // for wilson dslash
      {
        for (int i = 0; i < _DIM_; i++) {
          checkCudaErrors(cudaStreamSynchronize(stream_dims[i]));
          checkCudaErrors(cudaStreamDestroy(stream_dims[i]));
          checkCudaErrors(cudaFreeAsync(device_send_vec[i * _BF_], stream));
          checkCudaErrors(cudaFreeAsync(device_send_vec[i * _BF_ + 1], stream));
          checkCudaErrors(cudaFreeAsync(device_recv_vec[i * _BF_], stream));
          checkCudaErrors(cudaFreeAsync(device_recv_vec[i * _BF_ + 1], stream));
          checkCudaErrors(cudaFreeHost(host_send_vec[i * _BF_]));
          checkCudaErrors(cudaFreeHost(host_send_vec[i * _BF_ + 1]));
          checkCudaErrors(cudaFreeHost(host_recv_vec[i * _BF_]));
          checkCudaErrors(cudaFreeHost(host_recv_vec[i * _BF_ + 1]));
        }
      }
      if (host_params[_SET_PLAN_] >=
          _SET_PLAN1_) // just for wilson bistabcg and cg
      {
        for (int i = 0; i < _DIM_; i++) {
          checkCudaErrors(cudaStreamSynchronize(streams[i]));
          if (qcu_cublas_bypass_enabled())
            qcu_cublas_destroy_bypass(cublasHs[i]);
          else
            CUBLAS_CHECK(cublasDestroy(cublasHs[i]));
          checkCudaErrors(cudaStreamDestroy(streams[i]));
        }
        {
          checkCudaErrors(cudaFreeAsync(device_vec0, stream));
          checkCudaErrors(cudaFreeAsync(device_vec1, stream));
          checkCudaErrors(cudaFreeAsync(device_vec2, stream));
          checkCudaErrors(cudaFreeAsync(device_vals, stream));
        }
      }
      if (owns_gauge_halo_) {
        for (int i = 0; i < _DIM_; i++) {
          checkCudaErrors(cudaStreamSynchronize(stream_dims[i]));
          checkCudaErrors(cudaStreamDestroy(stream_dims[i]));
        }
      }
      if (host_params[_SET_PLAN_] >= _SET_PLAN2_ || owns_gauge_halo_) // for clover dslash / stout halo
      {
        for (int i = 0; i < _DIM_; i++) {
          checkCudaErrors(
              cudaFreeAsync(device_u_1dim_send_vec[i * _BF_], stream));
          checkCudaErrors(
              cudaFreeAsync(device_u_1dim_send_vec[i * _BF_ + 1], stream));
          checkCudaErrors(
              cudaFreeAsync(device_u_1dim_recv_vec[i * _BF_], stream));
          checkCudaErrors(
              cudaFreeAsync(device_u_1dim_recv_vec[i * _BF_ + 1], stream));
          free(host_u_1dim_send_vec[i * _BF_]);
          free(host_u_1dim_send_vec[i * _BF_ + 1]);
          free(host_u_1dim_recv_vec[i * _BF_]);
          free(host_u_1dim_recv_vec[i * _BF_ + 1]);
        }
        for (int i = 0; i < _2DIM_; i++) {
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_send_vec[i * _BF_ * _BF_ + 0], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_recv_vec[i * _BF_ * _BF_ + 0], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_send_vec[i * _BF_ * _BF_ + 1], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_recv_vec[i * _BF_ * _BF_ + 1], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_send_vec[i * _BF_ * _BF_ + 2], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_recv_vec[i * _BF_ * _BF_ + 2], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_send_vec[i * _BF_ * _BF_ + 3], stream));
          checkCudaErrors(cudaFreeAsync(
              device_u_2dim_recv_vec[i * _BF_ * _BF_ + 3], stream));
          free(host_u_2dim_send_vec[i * _BF_ * _BF_ + 0]);
          free(host_u_2dim_recv_vec[i * _BF_ * _BF_ + 0]);
          free(host_u_2dim_send_vec[i * _BF_ * _BF_ + 1]);
          free(host_u_2dim_recv_vec[i * _BF_ * _BF_ + 1]);
          free(host_u_2dim_send_vec[i * _BF_ * _BF_ + 2]);
          free(host_u_2dim_recv_vec[i * _BF_ * _BF_ + 2]);
          free(host_u_2dim_send_vec[i * _BF_ * _BF_ + 3]);
          free(host_u_2dim_recv_vec[i * _BF_ * _BF_ + 3]);
        }
      }
      // end end
      if (qcu_cublas_bypass_enabled())
        qcu_cublas_destroy_bypass(cublasH);
      else
        CUBLAS_CHECK(cublasDestroy(cublasH));
      checkCudaErrors(cudaStreamSynchronize(stream));
      checkCudaErrors(cudaStreamDestroy(stream));
      printf("lattice set whole time:%.9lf "
             "sec\n",
             get_time() / 1e3);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
    }
    if (owns_comm && comm != MPI_COMM_NULL) {
      checkMpiErrors(MPI_Comm_free(&comm));
      comm = MPI_COMM_NULL;
      owns_comm = false;
    }
  }
  void _print() {
    // clang-format off
    printf("gridDim.x                                    :%d\n", gridDim.x);
    printf("blockDim.x                                   :%d\n", blockDim.x);
    printf("host_params[_LAT_X_]                         :%d\n", host_params[_LAT_X_]);
    printf("host_params[_LAT_Y_]                         :%d\n", host_params[_LAT_Y_]);
    printf("host_params[_LAT_Z_]                         :%d\n", host_params[_LAT_Z_]);
    printf("host_params[_LAT_T_]                         :%d\n", host_params[_LAT_T_]);
    printf("host_params[_LAT_XYZT_]                      :%d\n", host_params[_LAT_XYZT_]);
    printf("host_params[_GRID_X_]                        :%d\n", host_params[_GRID_X_]);
    printf("host_params[_GRID_Y_]                        :%d\n", host_params[_GRID_Y_]);
    printf("host_params[_GRID_Z_]                        :%d\n", host_params[_GRID_Z_]);
    printf("host_params[_GRID_T_]                        :%d\n", host_params[_GRID_T_]);
    printf("host_params[_PARITY_]                        :%d\n", host_params[_PARITY_]);
    printf("host_params[_NODE_RANK_]                     :%d\n", host_params[_NODE_RANK_]);
    printf("host_params[_NODE_SIZE_]                     :%d\n", host_params[_NODE_SIZE_]);
    printf("host_params[_DAGGER_]                        :%d\n", host_params[_DAGGER_]);
    printf("host_params[_MAX_ITER_]                      :%d\n", host_params[_MAX_ITER_]);
    printf("host_params[_DATA_TYPE_]                     :%d\n", host_params[_DATA_TYPE_]);
    printf("host_params[_SET_INDEX_]                     :%d\n", host_params[_SET_INDEX_]);
    printf("host_params[_SET_PLAN_]                      :%d\n", host_params[_SET_PLAN_]);
    printf("host_params[_MG_NUM_LEVEL_]                  :%d\n", host_params[_MG_NUM_LEVEL_]);
    printf("host_params[_MG_LEVEL_INDEX_]                :%d\n", host_params[_MG_LEVEL_INDEX_]);
    printf("host_params[_MG_LEVEL1_E_]                   :%d\n", host_params[_MG_LEVEL1_E_]);
    printf("host_params[_MG_LEVEL1_X_]                   :%d\n", host_params[_MG_LEVEL1_X_]);
    printf("host_params[_MG_LEVEL1_Y_]                   :%d\n", host_params[_MG_LEVEL1_Y_]);
    printf("host_params[_MG_LEVEL1_Z_]                   :%d\n", host_params[_MG_LEVEL1_Z_]);
    printf("host_params[_MG_LEVEL1_T_]                   :%d\n", host_params[_MG_LEVEL1_T_]);
    printf("host_params[_MG_LEVEL1_MAX_ITER_]            :%d\n", host_params[_MG_LEVEL1_MAX_ITER_]);
    printf("host_params[_MG_LEVEL1_DATA_TYPE_]           :%d\n", host_params[_MG_LEVEL1_DATA_TYPE_]);
    printf("host_params[_MG_LEVEL1_NUM_RESTART_]         :%d\n", host_params[_MG_LEVEL1_NUM_RESTART_]);
    printf("host_params[_MG_LEVEL2_E_]                   :%d\n", host_params[_MG_LEVEL2_E_]);
    printf("host_params[_MG_LEVEL2_X_]                   :%d\n", host_params[_MG_LEVEL2_X_]);
    printf("host_params[_MG_LEVEL2_Y_]                   :%d\n", host_params[_MG_LEVEL2_Y_]);
    printf("host_params[_MG_LEVEL2_Z_]                   :%d\n", host_params[_MG_LEVEL2_Z_]);
    printf("host_params[_MG_LEVEL2_T_]                   :%d\n", host_params[_MG_LEVEL2_T_]);
    printf("host_params[_MG_LEVEL2_MAX_ITER_]            :%d\n", host_params[_MG_LEVEL2_MAX_ITER_]);
    printf("host_params[_MG_LEVEL2_DATA_TYPE_]           :%d\n", host_params[_MG_LEVEL2_DATA_TYPE_]);
    printf("host_params[_MG_LEVEL2_NUM_RESTART_]         :%d\n", host_params[_MG_LEVEL2_NUM_RESTART_]);
    printf("host_params[_MG_LEVEL3_E_]                   :%d\n", host_params[_MG_LEVEL3_E_]);
    printf("host_params[_MG_LEVEL3_X_]                   :%d\n", host_params[_MG_LEVEL3_X_]);
    printf("host_params[_MG_LEVEL3_Y_]                   :%d\n", host_params[_MG_LEVEL3_Y_]);
    printf("host_params[_MG_LEVEL3_Z_]                   :%d\n", host_params[_MG_LEVEL3_Z_]);
    printf("host_params[_MG_LEVEL3_T_]                   :%d\n", host_params[_MG_LEVEL3_T_]);
    printf("host_params[_MG_LEVEL3_MAX_ITER_]            :%d\n", host_params[_MG_LEVEL3_MAX_ITER_]);
    printf("host_params[_MG_LEVEL3_DATA_TYPE_]           :%d\n", host_params[_MG_LEVEL3_DATA_TYPE_]);
    printf("host_params[_MG_LEVEL3_NUM_RESTART_]         :%d\n", host_params[_MG_LEVEL3_NUM_RESTART_]);
    printf("host_params[_MG_LEVEL4_E_]                   :%d\n", host_params[_MG_LEVEL4_E_]);
    printf("host_params[_MG_LEVEL4_X_]                   :%d\n", host_params[_MG_LEVEL4_X_]);
    printf("host_params[_MG_LEVEL4_Y_]                   :%d\n", host_params[_MG_LEVEL4_Y_]);
    printf("host_params[_MG_LEVEL4_Z_]                   :%d\n", host_params[_MG_LEVEL4_Z_]);
    printf("host_params[_MG_LEVEL4_T_]                   :%d\n", host_params[_MG_LEVEL4_T_]);
    printf("host_params[_MG_LEVEL4_MAX_ITER_]            :%d\n", host_params[_MG_LEVEL4_MAX_ITER_]);
    printf("host_params[_MG_LEVEL4_DATA_TYPE_]           :%d\n", host_params[_MG_LEVEL4_DATA_TYPE_]);
    printf("host_params[_MG_LEVEL4_NUM_RESTART_]         :%d\n", host_params[_MG_LEVEL4_NUM_RESTART_]);
    printf("host_params[_MG_PARAMS_SIZE_]                :%d\n", host_params[_MG_PARAMS_SIZE_]);
    printf("host_params[_VERBOSE_]                       :%d\n", host_params[_VERBOSE_]);
    printf("host_params[_SEED_]                          :%d\n", host_params[_SEED_]);
    printf("host_params[_TEST_IN_CPU_]                   :%d\n", host_params[_TEST_IN_CPU_]);
    printf("host_argv[_MASS_]                            :%e\n", host_argv[_MASS_]);
    printf("host_argv[_ATOL_]                            :%e\n", host_argv[_ATOL_]);
    printf("host_argv[_SIGMA_]                           :%e\n", host_argv[_SIGMA_]);
    printf("host_argv[_CSW_]                             :%e\n", host_argv[_CSW_]);
    printf("host_argv[_MG_LEVEL1_ATOL_]                  :%e\n", host_argv[_MG_LEVEL1_ATOL_]);
    printf("host_argv[_MG_LEVEL2_ATOL_]                  :%e\n", host_argv[_MG_LEVEL2_ATOL_]);
    printf("host_argv[_MG_LEVEL3_ATOL_]                  :%e\n", host_argv[_MG_LEVEL3_ATOL_]);
    printf("host_argv[_MG_LEVEL4_ATOL_]                  :%e\n", host_argv[_MG_LEVEL4_ATOL_]);
    printf("lat_2dim[_XY_]                               :%d\n", lat_2dim[_XY_]);
    printf("lat_2dim[_XZ_]                               :%d\n", lat_2dim[_XZ_]);
    printf("lat_2dim[_XT_]                               :%d\n", lat_2dim[_XT_]);
    printf("lat_2dim[_YZ_]                               :%d\n", lat_2dim[_YZ_]);
    printf("lat_2dim[_YT_]                               :%d\n", lat_2dim[_YT_]);
    printf("lat_2dim[_ZT_]                               :%d\n", lat_2dim[_ZT_]);
    printf("lat_3dim[_YZT_]                              :%d\n", lat_3dim[_YZT_]);
    printf("lat_3dim[_XZT_]                              :%d\n", lat_3dim[_XZT_]);
    printf("lat_3dim[_XYT_]                              :%d\n", lat_3dim[_XYT_]);
    printf("lat_3dim[_XYZ_]                              :%d\n", lat_3dim[_XYZ_]);
    printf("lat_4dim                                     :%d\n", lat_4dim);
    printf("grid_1dim[_X_]                               :%d\n", grid_1dim[_X_]);
    printf("grid_1dim[_Y_]                               :%d\n", grid_1dim[_Y_]);
    printf("grid_1dim[_Z_]                               :%d\n", grid_1dim[_Z_]);
    printf("grid_1dim[_T_]                               :%d\n", grid_1dim[_T_]);
    printf("grid_2dim[_XY_]                              :%d\n", grid_2dim[_XY_]);
    printf("grid_2dim[_XZ_]                              :%d\n", grid_2dim[_XZ_]);
    printf("grid_2dim[_XT_]                              :%d\n", grid_2dim[_XT_]);
    printf("grid_2dim[_YZ_]                              :%d\n", grid_2dim[_YZ_]);
    printf("grid_2dim[_YT_]                              :%d\n", grid_2dim[_YT_]);
    printf("grid_2dim[_ZT_]                              :%d\n", grid_2dim[_ZT_]);
    printf("grid_3dim[_YZT_]                             :%d\n", grid_3dim[_YZT_]);
    printf("grid_3dim[_XZT_]                             :%d\n", grid_3dim[_XZT_]);
    printf("grid_3dim[_XYT_]                             :%d\n", grid_3dim[_XYT_]);
    printf("grid_3dim[_XYZ_]                             :%d\n", grid_3dim[_XYZ_]);
    printf("grid_index_1dim[_X_]                         :%d\n", grid_index_1dim[_X_]);
    printf("grid_index_1dim[_Y_]                         :%d\n", grid_index_1dim[_Y_]);
    printf("grid_index_1dim[_Z_]                         :%d\n", grid_index_1dim[_Z_]);
    printf("grid_index_1dim[_T_]                         :%d\n", grid_index_1dim[_T_]);
    printf("move_wards[_B_X_]                            :%d\n", move_wards[_B_X_]);
    printf("move_wards[_B_Y_]                            :%d\n", move_wards[_B_Y_]);
    printf("move_wards[_B_Z_]                            :%d\n", move_wards[_B_Z_]);
    printf("move_wards[_B_T_]                            :%d\n", move_wards[_B_T_]);
    printf("move_wards[_F_X_]                            :%d\n", move_wards[_F_X_]);
    printf("move_wards[_F_Y_]                            :%d\n", move_wards[_F_Y_]);
    printf("move_wards[_F_Z_]                            :%d\n", move_wards[_F_Z_]);
    printf("move_wards[_F_T_]                            :%d\n", move_wards[_F_T_]);
    printf("move_wards[_BX_BY_]                          :%d\n", move_wards[_BX_BY_]);
    printf("move_wards[_BX_BZ_]                          :%d\n", move_wards[_BX_BZ_]);
    printf("move_wards[_BX_BT_]                          :%d\n", move_wards[_BX_BT_]);
    printf("move_wards[_BY_BZ_]                          :%d\n", move_wards[_BY_BZ_]);
    printf("move_wards[_BY_BT_]                          :%d\n", move_wards[_BY_BT_]);
    printf("move_wards[_BZ_BT_]                          :%d\n", move_wards[_BZ_BT_]);
    printf("move_wards[_FX_BY_]                          :%d\n", move_wards[_FX_BY_]);
    printf("move_wards[_FX_BZ_]                          :%d\n", move_wards[_FX_BZ_]);
    printf("move_wards[_FX_BT_]                          :%d\n", move_wards[_FX_BT_]);
    printf("move_wards[_FY_BZ_]                          :%d\n", move_wards[_FY_BZ_]);
    printf("move_wards[_FY_BT_]                          :%d\n", move_wards[_FY_BT_]);
    printf("move_wards[_FZ_BT_]                          :%d\n", move_wards[_FZ_BT_]);
    printf("move_wards[_BX_FY_]                          :%d\n", move_wards[_BX_FY_]);
    printf("move_wards[_BX_FZ_]                          :%d\n", move_wards[_BX_FZ_]);
    printf("move_wards[_BX_FT_]                          :%d\n", move_wards[_BX_FT_]);
    printf("move_wards[_BY_FZ_]                          :%d\n", move_wards[_BY_FZ_]);
    printf("move_wards[_BY_FT_]                          :%d\n", move_wards[_BY_FT_]);
    printf("move_wards[_BZ_FT_]                          :%d\n", move_wards[_BZ_FT_]);
    printf("move_wards[_FX_FY_]                          :%d\n", move_wards[_FX_FY_]);
    printf("move_wards[_FX_FZ_]                          :%d\n", move_wards[_FX_FZ_]);
    printf("move_wards[_FX_FT_]                          :%d\n", move_wards[_FX_FT_]);
    printf("move_wards[_FY_FZ_]                          :%d\n", move_wards[_FY_FZ_]);
    printf("move_wards[_FY_FT_]                          :%d\n", move_wards[_FY_FT_]);
    printf("move_wards[_FZ_FT_]                          :%d\n", move_wards[_FZ_FT_]);
  }
};
} // namespace qcu
#endif
