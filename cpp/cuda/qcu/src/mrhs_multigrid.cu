#include "../include/qcu.h"
#include "../include/lattice_clover_mrhs_kernels.h"
#include "../include/lattice_clover_mrhs_kernels_ext.h"
#include "../python/pyqcu.h"
#include <algorithm>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <limits>
#pragma optimize(5)
using namespace qcu;
namespace qcu {
namespace mrhs_detail {

inline void check_mpi(int rc) {
  if (rc != MPI_SUCCESS) throw std::runtime_error("MRHS MPI call failed");
}

template <typename T>
inline void cuda_alloc(void **ptr, size_t bytes) {
  if (bytes == 0) {
    *ptr = nullptr;
    return;
  }
  checkCudaErrors(cudaMalloc(ptr, bytes));
}

template <typename T>
struct HaloWorkspace {
  LatticeSet<T> *set = nullptr;
  int n_rhs = 0;
  int alloc_rhs = 0;
  long long stride_bytes[_DIM_] = {0, 0, 0, 0};
  long long stride_elems[_DIM_] = {0, 0, 0, 0};
  int mpi_count[_DIM_] = {0, 0, 0, 0};
  void *dev_sB[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *dev_sF[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *dev_rB[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *dev_rF[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *host_sB[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *host_sF[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *host_rB[_DIM_] = {nullptr, nullptr, nullptr, nullptr};
  void *host_rF[_DIM_] = {nullptr, nullptr, nullptr, nullptr};

  void ensure(LatticeSet<T> *s, int nr) {
    if (set == s && alloc_rhs >= nr) {
      n_rhs = nr;
      return;
    }
    free();
    set = s;
    n_rhs = nr;
    alloc_rhs = nr;
    for (int d = 0; d < _DIM_; ++d) {
      stride_elems[d] = s->lat_3dim_Half_SC[d];
      stride_bytes[d] =
          static_cast<long long>(stride_elems[d]) *
          static_cast<long long>(sizeof(LatticeComplex<T>));
      mpi_count[d] = (d == _T_) ? (s->lat_3dim_SC[_T_] / _EVEN_ODD_)
                                : s->lat_3dim_SC[d];
      // mpi_count counts T scalars (two per LatticeComplex); the halo send
      // and receive kernels only touch that exact complex range.  Earlier
      // t-direction buffers used lat_3dim_Half_SC[T] (twice the actual
      // message size), which doubled every D2H/H2D staging copy.
      stride_elems[d] = mpi_count[d] / 2;
      stride_bytes[d] =
          static_cast<long long>(stride_elems[d]) *
          static_cast<long long>(sizeof(LatticeComplex<T>));
      size_t bytes = static_cast<size_t>(nr) * static_cast<size_t>(stride_bytes[d]);
      cuda_alloc<T>(&dev_sB[d], bytes);
      cuda_alloc<T>(&dev_sF[d], bytes);
      cuda_alloc<T>(&dev_rB[d], bytes);
      cuda_alloc<T>(&dev_rF[d], bytes);
      checkCudaErrors(cudaMallocHost(&host_sB[d], bytes));
      checkCudaErrors(cudaMallocHost(&host_sF[d], bytes));
      checkCudaErrors(cudaMallocHost(&host_rB[d], bytes));
      checkCudaErrors(cudaMallocHost(&host_rF[d], bytes));
    }
  }

  void free() {
    for (int d = 0; d < _DIM_; ++d) {
      if (dev_sB[d]) cudaFree(dev_sB[d]);
      if (dev_sF[d]) cudaFree(dev_sF[d]);
      if (dev_rB[d]) cudaFree(dev_rB[d]);
      if (dev_rF[d]) cudaFree(dev_rF[d]);
      if (host_sB[d]) cudaFreeHost(host_sB[d]);
      if (host_sF[d]) cudaFreeHost(host_sF[d]);
      if (host_rB[d]) cudaFreeHost(host_rB[d]);
      if (host_rF[d]) cudaFreeHost(host_rF[d]);
      dev_sB[d] = dev_sF[d] = dev_rB[d] = dev_rF[d] = nullptr;
      host_sB[d] = host_sF[d] = host_rB[d] = host_rF[d] = nullptr;
    }
    alloc_rhs = 0;
    n_rhs = 0;
    set = nullptr;
  }

  ~HaloWorkspace() { free(); }
};

template <typename T>
void check_kernel_error() {
  checkCudaErrors(cudaGetLastError());
}

// Single- and multi-rank fused multi-RHS Wilson hopping operator.
template <typename T>
void run_wilson_batch(LatticeSet<T> *set, void *gauge, void *out_batch,
                      const void *in_batch, int n_rhs, void *device_params,
                      cudaStream_t stream, HaloWorkspace<T> &halo) {
  if (n_rhs <= 0) return;
  const int n_vec = set->lat_4dim_SC;
  const int grid[4] = {set->host_params[_GRID_X_],
                       set->host_params[_GRID_Y_],
                       set->host_params[_GRID_Z_],
                       set->host_params[_GRID_T_]};
  const bool multi = !(grid[0] == 1 && grid[1] == 1 && grid[2] == 1 &&
                       grid[3] == 1);
  const bool phase = !qcu::hop_signs_trivial(set->host_params);
  if (!multi) {
    if (phase) {
      wilson_dslash_batch<T, false, true>
          <<<set->gridDim, set->blockDim, 0, stream>>>(
              gauge, const_cast<void *>(in_batch), out_batch, device_params,
              nullptr, false, n_rhs, n_vec);
    } else {
      wilson_dslash_batch<T, false, false>
          <<<set->gridDim, set->blockDim, 0, stream>>>(
              gauge, const_cast<void *>(in_batch), out_batch, device_params,
              nullptr, false, n_rhs, n_vec);
    }
    check_kernel_error<T>();
    return;
  }
  if (grid[_T_] <= 1) {
    throw std::runtime_error(
        "fused multi-RHS distributed Wilson requires grid_t > 1");
  }
  halo.ensure(set, n_rhs);
  const int b_idx[4] = {_B_X_, _B_Y_, _B_Z_, _B_T_};
  const int f_idx[4] = {_F_X_, _F_Y_, _F_Z_, _F_T_};
  const int counts[4] = {set->lat_3dim_SC[_X_], set->lat_3dim_SC[_Y_],
                         set->lat_3dim_SC[_Z_],
                         set->lat_3dim_SC[_T_] / _EVEN_ODD_};
  const bool comm[4] = {grid[_X_] > 1 || set->host_params[_GRID_X_] > 1,
                        grid[_Y_] > 1 || set->host_params[_GRID_Y_] > 1,
                        grid[_Z_] > 1 || set->host_params[_GRID_Z_] > 1,
                        true};
  // Spatial dimensions that are not decomposed are wrapped by the inside
  // kernel itself; only the decomposed spatial axes and the time axis launch
  // halo sends.  Time always uses the split send/recv path.
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    for (int b = 0; b < n_rhs; ++b) {
      const size_t off = static_cast<size_t>(b) *
                         static_cast<size_t>(halo.stride_bytes[d]);
      void *sb = static_cast<char *>(halo.dev_sB[d]) + off;
      void *sf = static_cast<char *>(halo.dev_sF[d]) + off;
      void *src = static_cast<void *>(
          static_cast<char *>(const_cast<void *>(in_batch)) +
          static_cast<size_t>(b) * static_cast<size_t>(n_vec) *
              sizeof(LatticeComplex<T>));
      if (d == _X_)
        wilson_dslash_x_send<T>
            <<<set->gridDim_3dim[_X_], set->blockDim, 0, stream>>>(
                gauge, src, device_params, sb, sf);
      else if (d == _Y_)
        wilson_dslash_y_send<T>
            <<<set->gridDim_3dim[_Y_], set->blockDim, 0, stream>>>(
                gauge, src, device_params, sb, sf);
      else if (d == _Z_)
        wilson_dslash_z_send<T>
            <<<set->gridDim_3dim[_Z_], set->blockDim, 0, stream>>>(
                gauge, src, device_params, sb, sf);
      else
        wilson_dslash_t_send<T>
            <<<set->gridDim_3dim[_T_], set->blockDim, 0, stream>>>(
                gauge, src, device_params, sb, sf);
    }
  }
  wilson_dslash_inside_batch<T>
      <<<set->gridDim, set->blockDim, 0, stream>>>(
          gauge, const_cast<void *>(in_batch), out_batch, device_params,
          n_rhs, n_vec);
  check_kernel_error<T>();
  // Copy the forward/backward send buffers for all active directions.
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    const size_t bytes = static_cast<size_t>(n_rhs) *
                         static_cast<size_t>(halo.stride_bytes[d]);
    checkCudaErrors(cudaMemcpyAsync(halo.host_sB[d], halo.dev_sB[d], bytes,
                                    cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaMemcpyAsync(halo.host_sF[d], halo.dev_sF[d], bytes,
                                    cudaMemcpyDeviceToHost, stream));
  }
  checkCudaErrors(cudaStreamSynchronize(stream));
  std::vector<MPI_Request> requests;
  requests.reserve(16 * n_rhs);
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    const int nb_b = set->move_wards[b_idx[d]];
    const int nb_f = set->move_wards[f_idx[d]];
    for (int b = 0; b < n_rhs; ++b) {
      const size_t off = static_cast<size_t>(b) *
                         static_cast<size_t>(halo.stride_bytes[d]);
      void *send_b = static_cast<char *>(halo.host_sB[d]) + off;
      void *send_f = static_cast<char *>(halo.host_sF[d]) + off;
      void *recv_b = static_cast<char *>(halo.host_rB[d]) + off;
      void *recv_f = static_cast<char *>(halo.host_rF[d]) + off;
      const int tag_b = b_idx[d] + 16 * b;
      const int tag_f = f_idx[d] + 16 * b;
      MPI_Request r0, r1, r2, r3;
      check_mpi(_MPI_Irecv<T>(recv_f, counts[d], nb_f, tag_b,
                              MPI_COMM_WORLD, &r0));
      check_mpi(_MPI_Irecv<T>(recv_b, counts[d], nb_b, tag_f,
                              MPI_COMM_WORLD, &r1));
      check_mpi(_MPI_Isend<T>(send_b, counts[d], nb_b, tag_b,
                              MPI_COMM_WORLD, &r2));
      check_mpi(_MPI_Isend<T>(send_f, counts[d], nb_f, tag_f,
                              MPI_COMM_WORLD, &r3));
      requests.push_back(r0);
      requests.push_back(r1);
      requests.push_back(r2);
      requests.push_back(r3);
    }
  }
  if (!requests.empty()) {
    check_mpi(MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                          MPI_STATUSES_IGNORE));
  }
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    const size_t bytes = static_cast<size_t>(n_rhs) *
                         static_cast<size_t>(halo.stride_bytes[d]);
    checkCudaErrors(cudaMemcpyAsync(halo.dev_rB[d], halo.host_rB[d], bytes,
                                    cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(halo.dev_rF[d], halo.host_rF[d], bytes,
                                    cudaMemcpyHostToDevice, stream));
  }
  checkCudaErrors(cudaStreamSynchronize(stream));
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    for (int b = 0; b < n_rhs; ++b) {
      const size_t off = static_cast<size_t>(b) *
                         static_cast<size_t>(halo.stride_bytes[d]);
      void *rb = static_cast<char *>(halo.dev_rB[d]) + off;
      void *rf = static_cast<char *>(halo.dev_rF[d]) + off;
      void *dest = static_cast<void *>(
          static_cast<char *>(out_batch) +
          static_cast<size_t>(b) * static_cast<size_t>(n_vec) *
              sizeof(LatticeComplex<T>));
      qcu::launch_wilson_recv<T>(
          phase, d, set->gridDim_3dim[d], set->blockDim, stream, gauge, dest,
          device_params, rb, rf);
    }
  }
  check_kernel_error<T>();
}

template <typename T>
void launch_axpy_batch(LatticeComplex<T> *y, const LatticeComplex<T> *x,
                       const LatticeComplex<T> *alpha_dev, int n_rhs,
                       size_t n, cudaStream_t stream) {
  dim3 grid(static_cast<unsigned int>((n + 255) / 256),
            static_cast<unsigned int>(n_rhs));
  mrhs_axpy_batch_kernel<T><<<grid, 256, 0, stream>>>(y, x, alpha_dev, n_rhs,
                                                       n);
  check_kernel_error<T>();
}

template <typename T>
void launch_upload_alpha(LatticeComplex<T> *dst,
                         const std::vector<std::complex<T>> &alpha,
                         cudaStream_t stream) {
  std::vector<LatticeComplex<T>> tmp(alpha.size());
  for (size_t i = 0; i < alpha.size(); ++i)
    tmp[i] = LatticeComplex<T>(alpha[i].real(), alpha[i].imag());
  // Synchronous copy: tmp is a stack-owned host vector and must stay valid
  // until the small scalar transfer completes.
  checkCudaErrors(cudaMemcpy(dst, tmp.data(),
                             tmp.size() * sizeof(LatticeComplex<T>),
                             cudaMemcpyHostToDevice));
  (void)stream;
}

// Compute B local dot products <a_b, b_b> in one kernel launch and one
// MPI_Allreduce of 2*B real values.  This is the fused reduction primitive.
template <typename T>
void batch_dot_host(LatticeComplex<T> *partials0, LatticeComplex<T> *result0,
                    const LatticeComplex<T> *a, const LatticeComplex<T> *b,
                    int n, int n_rhs, int nblocks, cudaStream_t stream,
                    std::vector<std::complex<T> > &out) {
  dim3 grid(nblocks, n_rhs);
  mrhs_dot_batch_kernel<T><<<grid, 256, 0, stream>>>(
      a, b, partials0, n, nblocks, n_rhs);
  mrhs_dot_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, result0, nblocks, n_rhs);
  check_kernel_error<T>();
  std::vector<LatticeComplex<T> > host(n_rhs);
  checkCudaErrors(cudaMemcpyAsync(host.data(), result0,
                                  n_rhs * sizeof(LatticeComplex<T>),
                                  cudaMemcpyDeviceToHost, stream));
  checkCudaErrors(cudaStreamSynchronize(stream));
  out.assign(n_rhs, std::complex<T>(0, 0));
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  if (world_size > 1) {
    std::vector<T> send(2 * n_rhs), recv(2 * n_rhs);
    for (int b = 0; b < n_rhs; ++b) {
      send[2 * b] = host[b].real();
      send[2 * b + 1] = host[b].imag();
    }
    check_mpi(_MPI_Allreduce<T>(send.data(), recv.data(), 2 * n_rhs, MPI_SUM,
                                MPI_COMM_WORLD));
    for (int b = 0; b < n_rhs; ++b)
      out[b] = std::complex<T>(recv[2 * b], recv[2 * b + 1]);
  } else {
    for (int b = 0; b < n_rhs; ++b)
      out[b] = std::complex<T>(host[b].real(), host[b].imag());
  }
}

template <typename T>
void batch_dot_pair_host(LatticeComplex<T> *partials0,
                         LatticeComplex<T> *partials1,
                         LatticeComplex<T> *result0,
                         LatticeComplex<T> *result1, const LatticeComplex<T> *a,
                         const LatticeComplex<T> *b0,
                         const LatticeComplex<T> *b1, int n, int n_rhs,
                         int nblocks, cudaStream_t stream,
                         std::vector<std::complex<T> > &out0,
                         std::vector<std::complex<T> > &out1,
                         bool reduce_mpi = true) {
  dim3 grid(nblocks, n_rhs);
  mrhs_dot_pair_batch_kernel<T><<<grid, 256, 0, stream>>>(
      a, b0, b1, partials0, partials1, n, nblocks, n_rhs);
  mrhs_dot_pair_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, partials1, result0, result1, nblocks, n_rhs);
  check_kernel_error<T>();
  std::vector<LatticeComplex<T> > h0(n_rhs), h1(n_rhs);
  checkCudaErrors(cudaMemcpyAsync(h0.data(), result0,
                                  n_rhs * sizeof(LatticeComplex<T>),
                                  cudaMemcpyDeviceToHost, stream));
  checkCudaErrors(cudaMemcpyAsync(h1.data(), result1,
                                  n_rhs * sizeof(LatticeComplex<T>),
                                  cudaMemcpyDeviceToHost, stream));
  checkCudaErrors(cudaStreamSynchronize(stream));
  out0.assign(n_rhs, std::complex<T>(0, 0));
  out1.assign(n_rhs, std::complex<T>(0, 0));
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  if (reduce_mpi && world_size > 1) {
    std::vector<T> send(4 * n_rhs), recv(4 * n_rhs);
    for (int b = 0; b < n_rhs; ++b) {
      send[4 * b + 0] = h0[b].real();
      send[4 * b + 1] = h0[b].imag();
      send[4 * b + 2] = h1[b].real();
      send[4 * b + 3] = h1[b].imag();
    }
    check_mpi(_MPI_Allreduce<T>(send.data(), recv.data(), 4 * n_rhs, MPI_SUM,
                                MPI_COMM_WORLD));
    for (int b = 0; b < n_rhs; ++b) {
      out0[b] = std::complex<T>(recv[4 * b + 0], recv[4 * b + 1]);
      out1[b] = std::complex<T>(recv[4 * b + 2], recv[4 * b + 3]);
    }
  } else {
    for (int b = 0; b < n_rhs; ++b) {
      out0[b] = std::complex<T>(h0[b].real(), h0[b].imag());
      out1[b] = std::complex<T>(h1[b].real(), h1[b].imag());
    }
  }
}

template <typename T>
void clover_give_batch(const void *clover, const void *src, void *dst,
                       int n_rhs, int n_vec, int lat_xyzt,
                       bool block_diag, cudaStream_t stream) {
  dim3 grid((lat_xyzt + 255) / 256);
  mrhs_clover_give_batch<T><<<grid, 256, 0, stream>>>(
      clover, src, dst, n_rhs, n_vec, lat_xyzt, block_diag);
  check_kernel_error<T>();
}

template <typename T>
void clover_subtract_batch(const void *clover, const void *src,
                           const void *sub, void *dst, T scale, int n_rhs,
                           int n_vec, int lat_xyzt, bool block_diag,
                           cudaStream_t stream) {
  dim3 grid((lat_xyzt + 255) / 256);
  mrhs_clover_subtract_batch<T><<<grid, 256, 0, stream>>>(
      clover, src, sub, dst, scale, n_rhs, n_vec, lat_xyzt, block_diag);
  check_kernel_error<T>();
}

template <typename T>
void cast_batch(LatticeComplex<T> *dst, const LatticeComplex<double> *src,
                size_t total, cudaStream_t stream) {
  int blocks = static_cast<int>((total + 255) / 256);
  if (blocks > 65535) blocks = 65535;
  mrhs_cast_batch_kernel<T, double><<<blocks, 256, 0, stream>>>(dst, src,
                                                                total);
  check_kernel_error<T>();
}

template <typename T>
void cast_batch_to128(LatticeComplex<double> *dst, const LatticeComplex<T> *src,
                      size_t total, cudaStream_t stream) {
  int blocks = static_cast<int>((total + 255) / 256);
  if (blocks > 65535) blocks = 65535;
  mrhs_cast_batch_kernel<double, T><<<blocks, 256, 0, stream>>>(dst, src,
                                                                total);
  check_kernel_error<T>();
}

// Fused multi-RHS fine Schur operator:
//   out = A_oo * in - kappa^2 * H_oe * A_ee^{-1} * H_eo * in.
// The four operator steps are four batch kernels; each launch processes all
// RHS columns together.  ds0/ds1 are caller-owned B*n scratch vectors.
template <typename T>
void fine_dslash_batch_impl(
    LatticeSet<T> *set, void *gauge, const void *clover_ee_inv,
    const void *clover_oo, T kappa2, bool block_diagonal,
    LatticeComplex<T> *out, const LatticeComplex<T> *in,
    LatticeComplex<T> *ds0, LatticeComplex<T> *ds1, int n_rhs, int n_vec,
    int lat_xyzt, cudaStream_t stream, HaloWorkspace<T> &halo) {
  run_wilson_batch<T>(set, gauge, ds0, in, n_rhs,
                      set->device_params_even_no_dag, stream, halo);
  clover_give_batch<T>(clover_ee_inv, ds0, ds0, n_rhs, n_vec, lat_xyzt,
                       block_diagonal, stream);
  run_wilson_batch<T>(set, gauge, ds1, ds0, n_rhs,
                      set->device_params_odd_no_dag, stream, halo);
  clover_subtract_batch<T>(clover_oo, in, ds1, out, kappa2, n_rhs, n_vec,
                           lat_xyzt, block_diagonal, stream);
}

template <typename T>
void batch_dot_pair_device(LatticeComplex<T> *partials0,
                           LatticeComplex<T> *partials1,
                           LatticeComplex<T> *result0,
                           LatticeComplex<T> *result1,
                           const LatticeComplex<T> *a,
                           const LatticeComplex<T> *b0,
                           const LatticeComplex<T> *b1, int n, int n_rhs,
                           int nblocks, cudaStream_t stream) {
  dim3 grid(nblocks, n_rhs);
  mrhs_dot_pair_batch_kernel<T><<<grid, 256, 0, stream>>>(
      a, b0, b1, partials0, partials1, n, nblocks, n_rhs);
  mrhs_dot_pair_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, partials1, result0, result1, nblocks, n_rhs);
  check_kernel_error<T>();
}

// Fixed-step MR smoothing on a batch: one fused dslash, one fused pair dot,
// one fused update per step.  alpha matches mg_mr_give_alpha: complex
// numerator divided by the real part of <v,v>, guarded non-finite/zero.
template <typename T>
void mr_steps_batch_typed(
    LatticeSet<T> *set, void *gauge, const void *clover_ee_inv,
    const void *clover_oo, T kappa2, bool block_diagonal,
    LatticeComplex<T> *x, LatticeComplex<T> *r, LatticeComplex<T> *v,
    LatticeComplex<T> *ds0, LatticeComplex<T> *ds1,
    LatticeComplex<T> *dot_partials0, LatticeComplex<T> *dot_partials1,
    LatticeComplex<T> *dot_result0, LatticeComplex<T> *dot_result1,
    LatticeComplex<T> *alpha_dev, int steps, int n_rhs, int n_vec,
    int lat_xyzt, cudaStream_t stream, HaloWorkspace<T> &halo) {
  for (int k = 0; k < steps; ++k) {
    fine_dslash_batch_impl<T>(set, gauge, clover_ee_inv, clover_oo, kappa2,
                              block_diagonal, v, r, ds0, ds1, n_rhs, n_vec,
                              lat_xyzt, stream, halo);
    // Device-side MR recurrence: local pair dot -> guarded alpha kernel ->
    // fused update.  No host round trip per step, matching the production
    // fine64_mr_inplace/mg_mr_give_alpha synchronization-free path.  The
    // production MR smoother uses rank-local dots (block-Jacobi semantics).
    batch_dot_pair_device<T>(dot_partials0, dot_partials1, dot_result0,
                             dot_result1, v, r, v, n_vec, n_rhs, 256, stream);
    mrhs_mr_give_alpha_batch_kernel<T><<<1, 64, 0, stream>>>(
        dot_result0, dot_result1, alpha_dev, n_rhs);
    dim3 grid(static_cast<unsigned int>((n_vec + 255) / 256),
              static_cast<unsigned int>(n_rhs));
    mrhs_mr_update_batch_kernel<T><<<grid, 256, 0, stream>>>(
        x, r, v, alpha_dev, n_rhs, static_cast<size_t>(n_vec));
    check_kernel_error<T>();
  }
  checkCudaErrors(cudaStreamSynchronize(stream));
}

template <typename T>
struct BatchScratch {
  int n_rhs = 0;
  size_t n = 0;
  cudaStream_t stream = nullptr;
  HaloWorkspace<T> halo;
  HaloWorkspace<float> halo64;
  LatticeComplex<T> *ds0 = nullptr;
  LatticeComplex<T> *ds1 = nullptr;
  LatticeComplex<T> *prec_res = nullptr;
  LatticeComplex<T> *prec_corr = nullptr;
  LatticeComplex<T> *alpha_dev = nullptr;
  LatticeComplex<T> *alpha2_dev = nullptr;
  LatticeComplex<T> *coeff_dev = nullptr;
  LatticeComplex<T> *dot_partials0 = nullptr;
  LatticeComplex<T> *dot_partials1 = nullptr;
  LatticeComplex<T> *dot_result0 = nullptr;
  LatticeComplex<T> *dot_result1 = nullptr;
  LatticeComplex<float> *f64_x = nullptr;
  LatticeComplex<float> *f64_r = nullptr;
  LatticeComplex<float> *f64_v = nullptr;
  LatticeComplex<float> *f64_ds0 = nullptr;
  LatticeComplex<float> *f64_ds1 = nullptr;
  LatticeComplex<float> *f64_alpha_dev = nullptr;
  LatticeComplex<float> *f64_alpha2_dev = nullptr;
  LatticeComplex<float> *f64_partials0 = nullptr;
  LatticeComplex<float> *f64_partials1 = nullptr;
  LatticeComplex<float> *f64_result0 = nullptr;
  LatticeComplex<float> *f64_result1 = nullptr;
  void *c_rhs = nullptr;
  void *c_sol = nullptr;
  void *c_state = nullptr;
  size_t c_bytes = 0;
  int nblocks = 256;

  void alloc(int nr, size_t vec_n, size_t coarse_n, cudaStream_t st) {
    n_rhs = nr;
    n = vec_n;
    stream = st;
    const size_t t_bytes = static_cast<size_t>(nr) * vec_n *
                           sizeof(LatticeComplex<T>);
    cuda_alloc<T>(reinterpret_cast<void **>(&ds0), t_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&ds1), t_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&prec_res), t_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&prec_corr), t_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&alpha_dev),
                  static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    cuda_alloc<T>(reinterpret_cast<void **>(&alpha2_dev),
                  static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    cuda_alloc<T>(reinterpret_cast<void **>(&coeff_dev),
                  static_cast<size_t>(nr) * 16 * sizeof(LatticeComplex<T>));
    const size_t dot_bytes =
        static_cast<size_t>(nr) * nblocks * sizeof(LatticeComplex<T>);
    cuda_alloc<T>(reinterpret_cast<void **>(&dot_partials0), dot_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&dot_partials1), dot_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&dot_result0),
                  static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    cuda_alloc<T>(reinterpret_cast<void **>(&dot_result1),
                  static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    const size_t f_bytes = static_cast<size_t>(nr) * vec_n *
                           sizeof(LatticeComplex<float>);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_x), f_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_r), f_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_v), f_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_ds0), f_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_ds1), f_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_alpha_dev),
                      static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_alpha2_dev),
                      static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));
    const size_t fdot_bytes =
        static_cast<size_t>(nr) * nblocks * sizeof(LatticeComplex<float>);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_partials0), fdot_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_partials1), fdot_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_result0),
                      static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_result1),
                      static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));
    c_bytes = static_cast<size_t>(nr) * coarse_n *
              sizeof(LatticeComplex<double>);
    cuda_alloc<T>(&c_rhs, c_bytes);
    cuda_alloc<T>(&c_sol, c_bytes);
    cuda_alloc<T>(&c_state, 8 * static_cast<size_t>(nr) * coarse_n *
                               sizeof(LatticeComplex<double>));
  }

  template <typename P>
  static void free_one(P *&p) {
    if (p != nullptr) {
      cudaFree(p);
      p = nullptr;
    }
  }
  void free() {
    checkCudaErrors(cudaStreamSynchronize(stream));
    free_one(ds0); free_one(ds1); free_one(prec_res); free_one(prec_corr);
    free_one(alpha_dev); free_one(alpha2_dev); free_one(coeff_dev);
    free_one(dot_partials0); free_one(dot_partials1); free_one(dot_result0);
    free_one(dot_result1);
    free_one(f64_x); free_one(f64_r); free_one(f64_v); free_one(f64_ds0);
    free_one(f64_ds1); free_one(f64_alpha_dev); free_one(f64_alpha2_dev);
    free_one(f64_partials0);
    free_one(f64_partials1); free_one(f64_result0); free_one(f64_result1);
    if (c_rhs != nullptr) { cudaFree(c_rhs); c_rhs = nullptr; }
    if (c_sol != nullptr) { cudaFree(c_sol); c_sol = nullptr; }
    if (c_state != nullptr) { cudaFree(c_state); c_state = nullptr; }
    halo.free();
    halo64.free();
  }
};

template <typename T, typename U>
void restrict_batch_typed(LatticeCloverMultigrid<T> &mg, void *c_rhs,
                          const LatticeComplex<T> *fine, int n_rhs,
                          size_t fine_stride, size_t coarse_stride,
                          cudaStream_t stream) {
  const int E = mg.levels[1].dof;
  const int e = mg.levels[0].dof;
  const int Xf = mg.levels[0].X, Yf = mg.levels[0].Y;
  const int Zf = mg.levels[0].Z, Tf = mg.levels[0].Lt;
  const int Xc = mg.levels[1].X, Yc = mg.levels[1].Y;
  const int Zc = mg.levels[1].Z, Tc = mg.levels[1].Lt;
  const int out_n = E * Xc * Yc * Zc * Tc;
  dim3 grid((out_n + 255) / 256);
  mrhs_restrict_batch_kernel<U, T><<<grid, 256, 0, stream>>>(
      c_rhs, fine, mg.null_vecs[0], E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
      n_rhs, static_cast<long long>(fine_stride),
      static_cast<long long>(coarse_stride));
  check_kernel_error<T>();
}

template <typename T, typename U>
void prolong_batch_typed(LatticeCloverMultigrid<T> &mg,
                         LatticeComplex<T> *fine_corr, const void *c_sol,
                         int n_rhs, size_t fine_stride,
                         size_t coarse_stride, cudaStream_t stream) {
  const int E = mg.levels[1].dof;
  const int e = mg.levels[0].dof;
  const int Xf = mg.levels[0].X, Yf = mg.levels[0].Y;
  const int Zf = mg.levels[0].Z, Tf = mg.levels[0].Lt;
  const int Xc = mg.levels[1].X, Yc = mg.levels[1].Y;
  const int Zc = mg.levels[1].Z, Tc = mg.levels[1].Lt;
  const int out_n = e * Xf * Yf * Zf * Tf;
  dim3 grid((out_n + 255) / 256);
  mrhs_prolong_batch_kernel<T, U><<<grid, 256, 0, stream>>>(
      fine_corr, c_sol, mg.null_vecs[0], E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc,
      Tc, n_rhs, static_cast<long long>(fine_stride),
      static_cast<long long>(coarse_stride));
  check_kernel_error<T>();
}

// Batched fixed-iteration coarse BiCGStab for the two-level mixed hierarchy.
// The production coarse solver runs coarse_max_iter=8 guarded BiCGStab steps
// with a global dot per scalar.  This helper advances all n_rhs columns in
// lockstep: one batched dot reduction per scalar for the whole tile, batched
// vector updates, and existing single-RHS coarse dslash/halo per column (the
// halo layout stay on the validated path).  Returns false on any breakdown or
// unsupported configuration so the caller falls back to the original
// per-RHS mixed_solve_typed loop without changing semantics.
template <typename T, typename U>
bool solve_coarse_batch_typed(LatticeCloverMultigrid<T> &mg,
                              BatchScratch<T> &ws, int n_rhs,
                              cudaStream_t stream) {
  const int max_iter = mg.levels[1].max_iter;
  if (max_iter <= 0 || max_iter > 8) return false;
  if (std::getenv("PYQCU_MG_COARSE_WARM") != nullptr) return false;
  const size_t n_c = static_cast<size_t>(mg.levels[1].vec_sz);
  const size_t elems = static_cast<size_t>(n_rhs) * n_c;
  const size_t state_stride = static_cast<size_t>(ws.n_rhs) * n_c;
  LatticeComplex<U> *base = reinterpret_cast<LatticeComplex<U> *>(ws.c_state);
  LatticeComplex<U> *x = base + 0 * state_stride;
  LatticeComplex<U> *r = base + 1 * state_stride;
  LatticeComplex<U> *r_tilde = base + 2 * state_stride;
  LatticeComplex<U> *p = base + 3 * state_stride;
  LatticeComplex<U> *v = base + 4 * state_stride;
  LatticeComplex<U> *s = base + 5 * state_stride;
  LatticeComplex<U> *t = base + 6 * state_stride;
  LatticeComplex<U> *rhs = reinterpret_cast<LatticeComplex<U> *>(ws.c_rhs);
  LatticeComplex<U> *sol = reinterpret_cast<LatticeComplex<U> *>(ws.c_sol);
  const bool u_is_float = sizeof(U) == sizeof(float);
  LatticeComplex<U> *partials0 = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_partials0)
                 : static_cast<void *>(ws.dot_partials0));
  LatticeComplex<U> *partials1 = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_partials1)
                 : static_cast<void *>(ws.dot_partials1));
  LatticeComplex<U> *result0 = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_result0)
                 : static_cast<void *>(ws.dot_result0));
  LatticeComplex<U> *result1 = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_result1)
                 : static_cast<void *>(ws.dot_result1));
  LatticeComplex<U> *alpha_dev = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_alpha_dev)
                 : static_cast<void *>(ws.alpha_dev));
  LatticeComplex<U> *omega_dev = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_alpha2_dev)
                 : static_cast<void *>(ws.alpha2_dev));
  const size_t copy_bytes = elems * sizeof(LatticeComplex<U>);
  checkCudaErrors(cudaMemsetAsync(x, 0, copy_bytes, stream));
  checkCudaErrors(cudaMemsetAsync(p, 0, copy_bytes, stream));
  checkCudaErrors(cudaMemsetAsync(v, 0, copy_bytes, stream));
  checkCudaErrors(cudaMemsetAsync(s, 0, copy_bytes, stream));
  checkCudaErrors(cudaMemsetAsync(t, 0, copy_bytes, stream));
  checkCudaErrors(cudaMemcpyAsync(r, rhs, copy_bytes,
                                  cudaMemcpyDeviceToDevice, stream));
  checkCudaErrors(cudaMemcpyAsync(r_tilde, rhs, copy_bytes,
                                  cudaMemcpyDeviceToDevice, stream));
  std::vector<std::complex<U> > rhs_dot;
  batch_dot_host<U>(partials0, result0, rhs, rhs, static_cast<int>(n_c),
                    n_rhs, 256, stream, rhs_dot);
  std::vector<U> rhs_norm(n_rhs), target(n_rhs), scale(n_rhs);
  const U tol = mg.levels[1].tol > 0
                    ? static_cast<U>(mg.levels[1].tol)
                    : static_cast<U>(1e-3);
  for (int b = 0; b < n_rhs; ++b) {
    const U rhs2 = rhs_dot[b].real();
    if (!std::isfinite(static_cast<double>(rhs2)) ||
        rhs2 <= static_cast<U>(1e-60))
      return false;
    rhs_norm[b] = std::sqrt(rhs2);
    target[b] = tol * rhs_norm[b];
    scale[b] = rhs2 > static_cast<U>(1) ? rhs2 : static_cast<U>(1);
  }
  std::vector<std::complex<U> > rho_prev(n_rhs, std::complex<U>(1, 0));
  std::vector<std::complex<U> > alpha(n_rhs, std::complex<U>(1, 0));
  std::vector<std::complex<U> > omega(n_rhs, std::complex<U>(1, 0));
  std::vector<std::complex<U> > rho(n_rhs, std::complex<U>(0, 0));
  auto finite_c = [](const std::complex<U> &z) {
    return std::isfinite(static_cast<double>(z.real())) &&
           std::isfinite(static_cast<double>(z.imag()));
  };
  for (int it = 0; it < max_iter; ++it) {
    // rho = <r_tilde, r>
    batch_dot_host<U>(partials0, result0, r_tilde, r,
                      static_cast<int>(n_c), n_rhs, 256, stream, rho);
    std::vector<std::complex<U> > beta(n_rhs), neg_beta_omega(n_rhs);
    for (int b = 0; b < n_rhs; ++b) {
      if (!finite_c(rho[b]) ||
          std::abs(rho[b]) <=
              static_cast<U>(1e-13) * scale[b] ||
          std::abs(rho_prev[b]) <=
              static_cast<U>(1e-13) * scale[b] ||
          std::abs(omega[b]) <= static_cast<U>(1e-30))
        return false;
      beta[b] = (rho[b] / rho_prev[b]) * (alpha[b] / omega[b]);
      neg_beta_omega[b] = -beta[b] * omega[b];
      if (!finite_c(beta[b]) || !finite_c(neg_beta_omega[b])) return false;
    }
    // p_new = r + beta*(p - omega*v)
    checkCudaErrors(cudaMemcpyAsync(t, p, copy_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(p, r, copy_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
    launch_upload_alpha<U>(alpha_dev, beta, stream);
    launch_axpy_batch<U>(p, t, alpha_dev, n_rhs, n_c, stream);
    launch_upload_alpha<U>(omega_dev, neg_beta_omega, stream);
    launch_axpy_batch<U>(p, v, omega_dev, n_rhs, n_c, stream);
    // v = A_c p (validated per-column dslash/halo path)
    for (int b = 0; b < n_rhs; ++b) {
      mg.template mixed_coarse_dslash_typed<U>(
          1, static_cast<void *>(v + static_cast<size_t>(b) * n_c),
          static_cast<void *>(p + static_cast<size_t>(b) * n_c));
    }
    std::vector<std::complex<U> > denom;
    batch_dot_host<U>(partials0, result0, r_tilde, v,
                      static_cast<int>(n_c), n_rhs, 256, stream, denom);
    std::vector<std::complex<U> > neg_alpha(n_rhs);
    for (int b = 0; b < n_rhs; ++b) {
      if (!finite_c(denom[b]) ||
          std::abs(denom[b]) <= static_cast<U>(1e-30))
        return false;
      alpha[b] = rho[b] / denom[b];
      if (!finite_c(alpha[b])) return false;
      neg_alpha[b] = -alpha[b];
    }
    // s = r - alpha*v
    checkCudaErrors(cudaMemcpyAsync(s, r, copy_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
    launch_upload_alpha<U>(omega_dev, neg_alpha, stream);
    launch_axpy_batch<U>(s, v, omega_dev, n_rhs, n_c, stream);
    // t = A_c s (x += alpha*p is combined with omega*s below)
    for (int b = 0; b < n_rhs; ++b) {
      mg.template mixed_coarse_dslash_typed<U>(
          1, static_cast<void *>(t + static_cast<size_t>(b) * n_c),
          static_cast<void *>(s + static_cast<size_t>(b) * n_c));
    }
    std::vector<std::complex<U> > ts, tt;
    batch_dot_pair_host<U>(partials0, partials1, result0, result1, t, s, t,
                           static_cast<int>(n_c), n_rhs, 256, stream, ts,
                           tt, true);
    std::vector<std::complex<U> > next_omega(n_rhs);
    for (int b = 0; b < n_rhs; ++b) {
      if (!finite_c(tt[b]) || std::abs(tt[b]) <= static_cast<U>(1e-30))
        return false;
      next_omega[b] = ts[b] / tt[b];
      if (!finite_c(next_omega[b])) return false;
      omega[b] = next_omega[b];
      rho_prev[b] = rho[b];
    }
    // x += omega*s; r = s - omega*t
    launch_upload_alpha<U>(alpha_dev, alpha, stream);
    launch_upload_alpha<U>(omega_dev, omega, stream);
    dim3 grid(static_cast<unsigned int>((n_c + 255) / 256),
              static_cast<unsigned int>(n_rhs));
    mrhs_coarse_update_batch_kernel<U><<<grid, 256, 0, stream>>>(
        x, r, p, s, t, alpha_dev, omega_dev, n_rhs, n_c);
    check_kernel_error<U>();
  }
  checkCudaErrors(cudaMemcpyAsync(sol, x, copy_bytes,
                                  cudaMemcpyDeviceToDevice, stream));
  return true;
}

// Batched two-level mixed-precision Legacy-MG V-cycle preconditioner for the
// production configuration (PYQCU_MG_COARSE_C64=1 with optional fine64).
// Fine smoothing, residual computations and the final post-smoothing run as
// fused multi-RHS kernels.  The tiny coarsest operator is still solved by the
// existing validated mixed_solve_typed per active RHS on the shared coarse
// state so that its coarse halo layout and guarded BiCGStab semantics remain
// identical; that coarse solve is O(E*Xc*Yc*Zc*Tc) and is not the fine-level
// hot kernel.  The report records this scope explicitly.
template <typename T>
void apply_mg_prec_batch_impl(LatticeCloverMultigrid<T> &mg,
                              BatchScratch<T> &ws, LatticeComplex<T> *out,
                              const LatticeComplex<T> *in, int n_rhs) {
  if (mg.num_levels != 2 || !mg.mixed_precision ||
      mg.mixed_levels == nullptr) {
    throw std::runtime_error(
        "fused multi-RHS MG preconditioner requires two levels and mixed "
        "coarse precision (PYQCU_MG_COARSE_C64=1)");
  }
  const int n_vec = static_cast<int>(mg.levels[0].vec_sz);
  const int n = n_vec;
  const int lat_xyzt = mg.set_ptr->host_params[_LAT_XYZT_];
  cudaStream_t stream = mg.set_ptr->stream;
  const T kappa = mg.kappa_val;
  const T kappa2 = kappa * kappa;
  const size_t total = static_cast<size_t>(n_rhs) * static_cast<size_t>(n);
  int mu_pre = mg.set_ptr->host_params[_MG_MU_PRE_];
  if (mu_pre < 0)
    mu_pre = 0;
  else if (mu_pre == 0)
    mu_pre = 4;
  if (mu_pre > 0 && !mg.use_mr_smoother)
    throw std::runtime_error(
        "fused multi-RHS MG supports MR smoothing only for mu_pre > 0");
  const int mu_post = mg.mg_mu_post();
  if (mu_post > 0 && !mg.use_mr_smoother)
    throw std::runtime_error(
        "fused multi-RHS MG supports MR smoothing only for mu_post > 0");

  checkCudaErrors(cudaMemsetAsync(out, 0, total * sizeof(LatticeComplex<T>),
                                  stream));
  checkCudaErrors(cudaMemcpyAsync(ws.prec_res, in,
                                  total * sizeof(LatticeComplex<T>),
                                  cudaMemcpyDeviceToDevice, stream));
  if (mu_pre > 0) {
    if (mg.fine64_enabled) {
      cast_batch<float>(ws.f64_x, reinterpret_cast<const LatticeComplex<double> *>(out),
                        total, stream);
      cast_batch<float>(ws.f64_r, reinterpret_cast<const LatticeComplex<double> *>(in),
                        total, stream);
      mr_steps_batch_typed<float>(
          mg.fine64_set, mg.fine64_gauge, mg.fine64_ee_inv.clover,
          mg.fine64_oo.clover, static_cast<float>(kappa2), true, ws.f64_x,
          ws.f64_r, ws.f64_v, ws.f64_ds0, ws.f64_ds1, ws.f64_partials0,
          ws.f64_partials1, ws.f64_result0, ws.f64_result1,
          ws.f64_alpha_dev, mu_pre, n_rhs, n_vec, lat_xyzt, stream, ws.halo64);
      cast_batch_to128<float>(out,
                          reinterpret_cast<const LatticeComplex<float> *>(ws.f64_x),
                          total, stream);
      cast_batch_to128<float>(ws.prec_res,
                          reinterpret_cast<const LatticeComplex<float> *>(ws.f64_r),
                          total, stream);
    } else {
      mr_steps_batch_typed<T>(
          mg.set_ptr, mg.gauge, mg.clover_dslash_ee_inv.clover,
          mg.clover_dslash_oo.clover, kappa2,
          mg.fine_clover_block_diagonal_, out, ws.prec_res, ws.prec_corr,
          ws.ds0, ws.ds1, ws.dot_partials0, ws.dot_partials1,
          ws.dot_result0, ws.dot_result1, ws.alpha_dev, mu_pre, n_rhs,
          n_vec, lat_xyzt, stream, ws.halo);
    }
  }

  const size_t n_c = static_cast<size_t>(mg.levels[1].vec_sz);
  const bool mrhs_dbg = std::getenv("PYQCU_MRHS_DEBUG") != nullptr;
  const int mrhs_rank = mg.set_ptr->host_params[_NODE_RANK_];
  const double mrhs_coarse_t0 =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  if (mg.level_data_type[1] == _LAT_C64_) {
    restrict_batch_typed<T, float>(
        mg, ws.c_rhs, ws.prec_res, n_rhs, static_cast<size_t>(n), n_c, stream);
    const bool batch_coarse =
        solve_coarse_batch_typed<T, float>(mg, ws, n_rhs, stream);
    if (!batch_coarse) {
      for (int b = 0; b < n_rhs; ++b) {
        const void *src_b =
            static_cast<const char *>(ws.c_rhs) +
            static_cast<size_t>(b) * n_c * sizeof(LatticeComplex<float>);
        mg.template mixed_copy_typed<float>(mg.mixed_levels[1].rhs, src_b, n_c);
        mg.template mixed_solve_typed<float>(1);
        void *dst_b = static_cast<char *>(ws.c_sol) +
                      static_cast<size_t>(b) * n_c *
                          sizeof(LatticeComplex<float>);
        mg.template mixed_copy_typed<float>(dst_b, mg.mixed_levels[1].x, n_c);
      }
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
    if (mrhs_dbg && mrhs_rank == 0) {
      const double cms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count() - mrhs_coarse_t0;
      std::fprintf(stderr,
                   "PYQCU_MG_MRHS_DEBUG: prec_coarse B=%d ms=%.1f\n",
                   n_rhs, cms);
      std::fflush(stderr);
    }
    prolong_batch_typed<T, float>(mg, ws.prec_corr, ws.c_sol, n_rhs,
                                  static_cast<size_t>(n), n_c, stream);
  } else if (mg.level_data_type[1] == _LAT_C128_) {
    restrict_batch_typed<T, double>(
        mg, ws.c_rhs, ws.prec_res, n_rhs, static_cast<size_t>(n), n_c, stream);
    const bool batch_coarse =
        solve_coarse_batch_typed<T, double>(mg, ws, n_rhs, stream);
    if (!batch_coarse) {
      for (int b = 0; b < n_rhs; ++b) {
        const void *src_b =
            static_cast<const char *>(ws.c_rhs) +
            static_cast<size_t>(b) * n_c * sizeof(LatticeComplex<double>);
        mg.template mixed_copy_typed<double>(mg.mixed_levels[1].rhs, src_b, n_c);
        mg.template mixed_solve_typed<double>(1);
        void *dst_b = static_cast<char *>(ws.c_sol) +
                      static_cast<size_t>(b) * n_c *
                          sizeof(LatticeComplex<double>);
        mg.template mixed_copy_typed<double>(dst_b, mg.mixed_levels[1].x, n_c);
      }
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
    prolong_batch_typed<T, double>(mg, ws.prec_corr, ws.c_sol, n_rhs,
                                  static_cast<size_t>(n), n_c, stream);
  } else {
    throw std::runtime_error("unsupported mixed coarse level precision");
  }
  checkCudaErrors(cudaStreamSynchronize(stream));
  // out += corr
  {
    int blocks = static_cast<int>((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    mrhs_axpy_scalar_batch_kernel<T>
        <<<blocks, 256, 0, stream>>>(
            out, ws.prec_corr, LatticeComplex<T>(1.0, 0.0), total);
    check_kernel_error<T>();
  }
  // r = in - S*out, then post-smooth on out with residual r.
  fine_dslash_batch_impl<T>(
      mg.set_ptr, mg.gauge, mg.clover_dslash_ee_inv.clover,
      mg.clover_dslash_oo.clover, kappa2, mg.fine_clover_block_diagonal_,
      ws.prec_corr, out, ws.ds0, ws.ds1, n_rhs, n_vec, lat_xyzt, stream,
      ws.halo);
  {
    int blocks = static_cast<int>((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    mrhs_axpy_diff_batch_kernel<T>
        <<<blocks, 256, 0, stream>>>(
            ws.prec_res, in, ws.prec_corr, LatticeComplex<T>(1.0, 0.0),
            total);
    check_kernel_error<T>();
  }
  if (mu_post > 0) {
    if (mg.fine64_enabled) {
      cast_batch<float>(ws.f64_x, reinterpret_cast<const LatticeComplex<double> *>(out),
                        total, stream);
      cast_batch<float>(ws.f64_r, reinterpret_cast<const LatticeComplex<double> *>(ws.prec_res),
                        total, stream);
      mr_steps_batch_typed<float>(
          mg.fine64_set, mg.fine64_gauge, mg.fine64_ee_inv.clover,
          mg.fine64_oo.clover, static_cast<float>(kappa2), true, ws.f64_x,
          ws.f64_r, ws.f64_v, ws.f64_ds0, ws.f64_ds1, ws.f64_partials0,
          ws.f64_partials1, ws.f64_result0, ws.f64_result1,
          ws.f64_alpha_dev, mu_post, n_rhs, n_vec, lat_xyzt, stream,
          ws.halo64);
      cast_batch_to128<float>(out,
                          reinterpret_cast<const LatticeComplex<float> *>(ws.f64_x),
                          total, stream);
    } else {
      mr_steps_batch_typed<T>(
          mg.set_ptr, mg.gauge, mg.clover_dslash_ee_inv.clover,
          mg.clover_dslash_oo.clover, kappa2,
          mg.fine_clover_block_diagonal_, out, ws.prec_res, ws.prec_corr,
          ws.ds0, ws.ds1, ws.dot_partials0, ws.dot_partials1,
          ws.dot_result0, ws.dot_result1, ws.alpha_dev, mu_post, n_rhs,
          n_vec, lat_xyzt, stream, ws.halo);
    }
  }
  checkCudaErrors(cudaStreamSynchronize(stream));
}

}  // namespace mrhs_detail
}  // namespace qcu

namespace qcu {
namespace mrhs_detail {

template <typename T>
void launch_linear_combination(LatticeComplex<T> *x,
                               const LatticeComplex<T> *zbasis,
                               const LatticeComplex<T> *coeff, int n_rhs,
                               int cols, int coeff_stride, size_t n,
                               cudaStream_t stream) {
  dim3 grid(static_cast<unsigned int>((n + 255) / 256),
            static_cast<unsigned int>(n_rhs));
  mrhs_linear_combination_batch_kernel<T>
      <<<grid, 256, 0, stream>>>(x, zbasis, coeff, n_rhs, cols, coeff_stride,
                                 n);
  check_kernel_error<T>();
}

template <typename T>
void upload_complex_matrix(LatticeComplex<T> *dst,
                           const std::vector<std::complex<T> > &src,
                           cudaStream_t stream) {
  std::vector<LatticeComplex<T> > tmp(src.size());
  for (size_t i = 0; i < src.size(); ++i)
    tmp[i] = LatticeComplex<T>(src[i].real(), src[i].imag());
  if (!tmp.empty())
    checkCudaErrors(cudaMemcpy(dst, tmp.data(),
                               tmp.size() * sizeof(LatticeComplex<T>),
                               cudaMemcpyHostToDevice));
  (void)stream;
}

}  // namespace mrhs_detail
}  // namespace qcu

template <typename T>
void qcu::LatticeCloverMultigrid<T>::run_multi_rhs(
    int n_rhs, void *out_batch, void *in_batch, int *iterations_out,
    double *relative_out, int rhs_tile) {
  using namespace qcu::mrhs_detail;
  if (n_rhs <= 0) return;
  if (num_levels != 2 || !mixed_precision || mixed_levels == nullptr) {
    throw std::runtime_error(
        "run_multi_rhs requires a two-level mixed-precision hierarchy "
        "(PYQCU_MG_COARSE_C64=1)");
  }
  if (set_ptr->host_params[_MG_USE_INIT_GUESS_] != 0) {
    throw std::runtime_error(
        "run_multi_rhs currently supports cold-start solves only");
  }
  const int n = static_cast<int>(levels[0].vec_sz);
  if (n != set_ptr->lat_4dim_SC) {
    throw std::runtime_error(
        "run_multi_rhs layout mismatch: levels[0].vec_sz != lat_4dim_SC");
  }
  const int lat_xyzt = set_ptr->host_params[_LAT_XYZT_];
  const int n_c = static_cast<int>(levels[1].vec_sz);
  int m = 10;
  if (const char *menv = std::getenv("PYQCU_MRHS_M")) {
    const int mv = std::atoi(menv);
    if (mv > 0 && mv <= 16) m = mv;
  }
  const T kappa = kappa_val;
  const T kappa2 = kappa * kappa;
  const T atol = this->atol;
  const int max_iter = this->max_iter;
  cudaStream_t stream = set_ptr->stream;
  const bool mrhs_dbg = std::getenv("PYQCU_MRHS_DEBUG") != nullptr;
  const bool mrhs_precond_check =
      std::getenv("PYQCU_MRHS_PRECOND_CHECK") != nullptr;
  const int mrhs_rank = set_ptr->host_params[_NODE_RANK_];
  auto mrhs_ms_now = []() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double mrhs_t0 = mrhs_ms_now();
  const int tile = (rhs_tile > 0 && rhs_tile < n_rhs) ? rhs_tile : n_rhs;
  const int Bmax = std::min(tile, n_rhs);
  BatchScratch<T> ws;
  ws.alloc(Bmax, static_cast<size_t>(n), static_cast<size_t>(n_c), stream);
  const size_t bmax_elems = static_cast<size_t>(Bmax) *
                            static_cast<size_t>(n);
  LatticeComplex<T> *rhs_all = nullptr;
  LatticeComplex<T> *x_all = nullptr;
  LatticeComplex<T> *r_all = nullptr;
  LatticeComplex<T> *w_all = nullptr;
  LatticeComplex<T> *V_all = nullptr;
  LatticeComplex<T> *Z_all = nullptr;
  cuda_alloc<T>(reinterpret_cast<void **>(&rhs_all),
                bmax_elems * sizeof(LatticeComplex<T>));
  cuda_alloc<T>(reinterpret_cast<void **>(&x_all),
                bmax_elems * sizeof(LatticeComplex<T>));
  cuda_alloc<T>(reinterpret_cast<void **>(&r_all),
                bmax_elems * sizeof(LatticeComplex<T>));
  cuda_alloc<T>(reinterpret_cast<void **>(&w_all),
                bmax_elems * sizeof(LatticeComplex<T>));
  cuda_alloc<T>(reinterpret_cast<void **>(&V_all),
                static_cast<size_t>(m + 1) * bmax_elems *
                    sizeof(LatticeComplex<T>));
  cuda_alloc<T>(reinterpret_cast<void **>(&Z_all),
                static_cast<size_t>(m) * bmax_elems *
                    sizeof(LatticeComplex<T>));
  struct FgmresState {
    std::vector<std::complex<T> > H;
    std::vector<std::complex<T> > cs;
    std::vector<std::complex<T> > sn;
    std::vector<std::complex<T> > s;
    std::vector<std::complex<T> > y;
    std::vector<std::complex<T> > history;
    std::vector<std::complex<T> > coeff;
    bool active = false;
    bool converged = false;
    bool exhausted = false;
    double bnorm = 0.0;
    int iterations = 0;
  };
  const size_t total_max = bmax_elems;
  const auto ptr_in = static_cast<const LatticeComplex<T> *>(in_batch);
  const auto ptr_out = static_cast<LatticeComplex<T> *>(out_batch);
  for (int tile_start = 0; tile_start < n_rhs; tile_start += tile) {
    const int B = std::min(tile, n_rhs - tile_start);
    const size_t b_elems = static_cast<size_t>(B) * static_cast<size_t>(n);
    const LatticeComplex<T> *be = ptr_in + static_cast<size_t>(tile_start) *
                                               static_cast<size_t>(n);
    const LatticeComplex<T> *bo =
        ptr_in + static_cast<size_t>(n_rhs) * static_cast<size_t>(n) +
        static_cast<size_t>(tile_start) * static_cast<size_t>(n);
    LatticeComplex<T> *oe = ptr_out + static_cast<size_t>(tile_start) *
                                           static_cast<size_t>(n);
    LatticeComplex<T> *oo =
        ptr_out + static_cast<size_t>(n_rhs) * static_cast<size_t>(n) +
        static_cast<size_t>(tile_start) * static_cast<size_t>(n);
    LatticeComplex<T> *rhs = rhs_all;
    LatticeComplex<T> *x = x_all;
    LatticeComplex<T> *r = r_all;
    LatticeComplex<T> *w = w_all;
    LatticeComplex<T> *V = V_all;
    LatticeComplex<T> *Z = Z_all;
    // 1. Schur RHS: rhs = b_o + kappa * H_oe * A_ee^{-1} * b_e.
    clover_give_batch<T>(clover_dslash_ee_inv.clover, be, ws.ds0, B, n,
                         lat_xyzt, fine_clover_block_diagonal_, stream);
    run_wilson_batch<T>(set_ptr, gauge, ws.ds1, ws.ds0, B,
                        set_ptr->device_params_odd_no_dag, stream, ws.halo);
    checkCudaErrors(cudaMemcpyAsync(rhs, bo, b_elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    {
      int blocks = static_cast<int>((b_elems + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      mrhs_axpy_scalar_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          rhs, ws.ds1, LatticeComplex<T>(kappa, 0), b_elems);
      check_kernel_error<T>();
    }
    checkCudaErrors(cudaMemsetAsync(x, 0, b_elems * sizeof(LatticeComplex<T>),
                                    stream));
    checkCudaErrors(cudaMemcpyAsync(r, rhs, b_elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    std::vector<std::complex<T> > rhs_dot;
    batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, rhs, rhs, n, B, 256,
                      stream, rhs_dot);
    std::vector<FgmresState> st(B);
    bool any_active = false;
    for (int b = 0; b < B; ++b) {
      st[b].H.assign((m + 1) * m, std::complex<T>(0, 0));
      st[b].cs.assign(m, std::complex<T>(1, 0));
      st[b].sn.assign(m, std::complex<T>(0, 0));
      st[b].s.assign(m + 1, std::complex<T>(0, 0));
      st[b].y.assign(m, std::complex<T>(0, 0));
      st[b].coeff.assign(m, std::complex<T>(0, 0));
      st[b].history.clear();
      const T rhs_norm2 = rhs_dot[b].real();
      st[b].bnorm = rhs_norm2 > 0 ? std::sqrt(static_cast<double>(rhs_norm2))
                                  : 0.0;
      st[b].iterations = 0;
      st[b].converged = (st[b].bnorm <= 0.0);
      st[b].exhausted = false;
      st[b].active = (st[b].bnorm > 0.0);
      any_active = any_active || st[b].active;
    }
    const int max_restarts = (this->max_iter + m - 1) / m + 1;
    for (int restart = 0; restart < max_restarts && any_active; ++restart) {
      if (mrhs_dbg && mrhs_rank == 0) {
        int max_it = 0, nact = 0;
        for (int b = 0; b < B; ++b) {
          max_it = std::max(max_it, st[b].iterations);
          nact += st[b].active ? 1 : 0;
        }
        std::fprintf(stderr,
                     "PYQCU_MG_MRHS_DEBUG: tile=%d B=%d restart=%d "
                     "elapsed_ms=%.1f active=%d max_iters=%d\n",
                     tile_start, B, restart,
                     mrhs_ms_now() - mrhs_t0, nact, max_it);
        std::fflush(stderr);
      }
      if (restart > 0) {
        // r = rhs - S*x; S is the fine Schur operator.
        fine_dslash_batch_impl<T>(
            set_ptr, gauge, clover_dslash_ee_inv.clover, clover_dslash_oo.clover,
            kappa2, fine_clover_block_diagonal_, ws.prec_corr, x, ws.ds0,
            ws.ds1, B, n, lat_xyzt, stream, ws.halo);
        int blocks = static_cast<int>((b_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
            r, rhs, ws.prec_corr, LatticeComplex<T>(1, 0), b_elems);
        check_kernel_error<T>();
      }
      std::vector<std::complex<T> > r_dot;
      batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, r, r, n, B, 256,
                        stream, r_dot);
      std::vector<T> rnorm(B, static_cast<T>(0));
      if (mrhs_dbg && mrhs_rank == 0 && B > 0) {
        const double rn0 = std::sqrt(std::max(0.0, (double)r_dot[0].real()));
        std::fprintf(stderr,
                     "PYQCU_MG_MRHS_DEBUG: tile=%d restart=%d rnorm0/bnorm0=%.6e\n",
                     tile_start, restart,
                     st[0].bnorm > 0 ? rn0 / st[0].bnorm : rn0);
        std::fflush(stderr);
      }
      any_active = false;
      for (int b = 0; b < B; ++b) {
        if (!st[b].active) continue;
        const T v = r_dot[b].real();
        if (!std::isfinite(v) || v < 0) {
          st[b].active = false;
          st[b].converged = false;
          continue;
        }
        rnorm[b] = std::sqrt(v);
        if (!std::isfinite(rnorm[b]) ||
            static_cast<double>(rnorm[b]) <= atol * st[b].bnorm) {
          st[b].active = false;
          st[b].converged = std::isfinite(rnorm[b]);
          continue;
        }
        any_active = true;
      }
      if (!any_active) break;
      // V0 = r / ||r||; non-active RHS get zero so kernel work is benign.
      std::vector<std::complex<T> > scale(B, std::complex<T>(0, 0));
      for (int b = 0; b < B; ++b) {
        if (st[b].active && rnorm[b] > static_cast<T>(1e-30))
          scale[b] = std::complex<T>(static_cast<T>(1) / rnorm[b], 0);
      }
      checkCudaErrors(cudaMemcpyAsync(V, r, b_elems * sizeof(LatticeComplex<T>),
                                      cudaMemcpyDeviceToDevice, stream));
      launch_upload_alpha<T>(ws.alpha_dev, scale, stream);
      {
        dim3 grid(static_cast<unsigned int>((n + 255) / 256),
                  static_cast<unsigned int>(B));
        mrhs_scale_batch_kernel<T><<<grid, 256, 0, stream>>>(
            V, ws.alpha_dev, B, static_cast<size_t>(n));
        check_kernel_error<T>();
      }
      for (int b = 0; b < B; ++b) {
        for (size_t k = 0; k < st[b].H.size(); ++k)
          st[b].H[k] = std::complex<T>(0, 0);
        // Reset the full s[0..m] vector: s[m] is consumed by the j=m-1
        // Givens rotation and must be zero at every restart, not carry the
        // previous restart residual into the last column.
        for (int k = 0; k <= m; ++k)
          st[b].s[k] = std::complex<T>(0, 0);
        for (int k = 0; k < m; ++k) {
          st[b].cs[k] = std::complex<T>(1, 0);
          st[b].sn[k] = std::complex<T>(0, 0);
          st[b].y[k] = std::complex<T>(0, 0);
        }
        st[b].s[0] = std::complex<T>(rnorm[b], 0);
      }
      for (int j = 0; j < m; ++j) {
        int active_count = 0;
        for (int b = 0; b < B; ++b) active_count += st[b].active ? 1 : 0;
        if (active_count == 0) break;
        LatticeComplex<T> *Vj = V + static_cast<size_t>(j) * b_elems;
        LatticeComplex<T> *Zj = Z + static_cast<size_t>(j) * b_elems;
        apply_mg_prec_batch_impl<T>(*this, ws, Zj, Vj, B);
        if (mrhs_dbg && mrhs_rank == 0) {
          int nact = 0, max_it = 0;
          for (int b = 0; b < B; ++b) {
            nact += st[b].active ? 1 : 0;
            max_it = std::max(max_it, st[b].iterations);
          }
          std::fprintf(stderr,
                       "PYQCU_MG_MRHS_DEBUG: tile=%d j=%d precond_done "
                       "elapsed_ms=%.1f active=%d max_iters=%d\n",
                       tile_start, j, mrhs_ms_now() - mrhs_t0, nact,
                       max_it);
          std::fflush(stderr);
        }
        if (mrhs_precond_check && tile_start == 0 && restart == 0 &&
            j == 0) {
          // Diagnostic: compare the fused preconditioner output for RHS 0
          // against the existing production apply_mg_prec_mixed on the same
          // input V[0].  Runs on every rank (collective) but prints on rank 0.
          apply_mg_prec_mixed(ws.prec_res, Vj);
          checkCudaErrors(cudaStreamSynchronize(stream));
          {
            int blocks = static_cast<int>((n + 255) / 256);
            if (blocks > 65535) blocks = 65535;
            mrhs_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
                ws.prec_corr, Zj, ws.prec_res, static_cast<size_t>(n));
            check_kernel_error<T>();
          }
          std::vector<std::complex<T> > d2, o2, r2;
          batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, ws.prec_corr,
                            ws.prec_corr, n, 1, 256, stream, d2);
          batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, Zj, Zj, n, 1,
                            256, stream, o2);
          batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, ws.prec_res,
                            ws.prec_res, n, 1, 256, stream, r2);
          if (mrhs_rank == 0) {
            const double dn = std::sqrt(std::max(0.0, (double)d2[0].real()));
            const double on = std::sqrt(std::max(0.0, (double)o2[0].real()));
            const double rn = std::sqrt(std::max(0.0, (double)r2[0].real()));
            std::fprintf(stderr,
                         "PYQCU_MG_MRHS_PRECOND_CHECK: diff=%.6e "
                         "our=%.6e ref=%.6e rel=%.6e our/ref=%.6e\n",
                         dn, on, rn, rn > 0 ? dn / rn : dn,
                         rn > 0 ? on / rn : on);
            std::fflush(stderr);
          }
        }
        fine_dslash_batch_impl<T>(
            set_ptr, gauge, clover_dslash_ee_inv.clover, clover_dslash_oo.clover,
            kappa2, fine_clover_block_diagonal_, w, Zj, ws.ds0, ws.ds1, B, n,
            lat_xyzt, stream, ws.halo);
        for (int i = 0; i <= j; ++i) {
          LatticeComplex<T> *Vi = V + static_cast<size_t>(i) * b_elems;
          std::vector<std::complex<T> > h;
          batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, Vi, w, n, B,
                            256, stream, h);
          std::vector<std::complex<T> > neg(B, std::complex<T>(0, 0));
          for (int b = 0; b < B; ++b) {
            if (!st[b].active) continue;
            st[b].H[i * m + j] = h[b];
            neg[b] = -h[b];
          }
          launch_upload_alpha<T>(ws.alpha_dev, neg, stream);
          dim3 grid(static_cast<unsigned int>((n + 255) / 256),
                    static_cast<unsigned int>(B));
          mrhs_axpy_batch_kernel<T><<<grid, 256, 0, stream>>>(
              w, Vi, ws.alpha_dev, B, static_cast<size_t>(n));
          check_kernel_error<T>();
        }
        std::vector<std::complex<T> > w_dot;
        batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, w, w, n, B, 256,
                          stream, w_dot);
        std::vector<std::complex<T> > inv_w(B, std::complex<T>(0, 0));
        std::vector<double> wnorm(B, 0.0);
        for (int b = 0; b < B; ++b) {
          const T v = w_dot[b].real();
          wnorm[b] = (std::isfinite(v) && v > 0) ? std::sqrt((double)v) : 0.0;
          inv_w[b] = (wnorm[b] > 1e-30 && st[b].active)
                         ? std::complex<T>(static_cast<T>(1.0 / wnorm[b]), 0)
                         : std::complex<T>(0, 0);
        }
        LatticeComplex<T> *Vnext = V + static_cast<size_t>(j + 1) * b_elems;
        checkCudaErrors(cudaMemcpyAsync(
            Vnext, w, b_elems * sizeof(LatticeComplex<T>),
            cudaMemcpyDeviceToDevice, stream));
        launch_upload_alpha<T>(ws.alpha_dev, inv_w, stream);
        {
          dim3 grid(static_cast<unsigned int>((n + 255) / 256),
                    static_cast<unsigned int>(B));
          mrhs_scale_batch_kernel<T><<<grid, 256, 0, stream>>>(
              Vnext, ws.alpha_dev, B, static_cast<size_t>(n));
          check_kernel_error<T>();
        }
        std::vector<int> converge_now(B, 0);
        bool any_converged_now = false;
        for (int b = 0; b < B; ++b) {
          if (!st[b].active) continue;
          st[b].H[(j + 1) * m + j] = std::complex<T>(wnorm[b], 0);
          for (int i = 0; i < j; ++i) {
            const std::complex<T> temp =
                st[b].cs[i] * st[b].H[i * m + j] +
                st[b].sn[i] * st[b].H[(i + 1) * m + j];
            st[b].H[(i + 1) * m + j] =
                -std::conj(st[b].sn[i]) * st[b].H[i * m + j] +
                st[b].cs[i] * st[b].H[(i + 1) * m + j];
            st[b].H[i * m + j] = temp;
          }
          const T h_jj_abs = std::abs(st[b].H[j * m + j]);
          const T h_next_abs = std::abs(st[b].H[(j + 1) * m + j]);
          const T r_giv = std::sqrt(h_jj_abs * h_jj_abs +
                                    h_next_abs * h_next_abs);
          T cs_j = 1;
          std::complex<T> sn_j(0, 0);
          if (r_giv > static_cast<T>(1e-30)) {
            cs_j = h_jj_abs / r_giv;
            const std::complex<T> h_jj_norm =
                h_jj_abs > static_cast<T>(1e-30)
                    ? st[b].H[j * m + j] / h_jj_abs
                    : std::complex<T>(1, 0);
            sn_j = std::conj(st[b].H[(j + 1) * m + j]) * h_jj_norm / r_giv;
            st[b].H[j * m + j] = r_giv * h_jj_norm;
            st[b].H[(j + 1) * m + j] = std::complex<T>(0, 0);
          }
          st[b].cs[j] = cs_j;
          st[b].sn[j] = sn_j;
          const std::complex<T> s_j = st[b].s[j];
          st[b].s[j] = cs_j * s_j + sn_j * st[b].s[j + 1];
          st[b].s[j + 1] =
              -std::conj(sn_j) * s_j + cs_j * st[b].s[j + 1];
          st[b].iterations += 1;
          const double ratio =
              st[b].bnorm > 0.0 ? std::abs(st[b].s[j + 1]) / st[b].bnorm : 0.0;
          st[b].history.push_back(std::complex<T>(
              static_cast<T>(ratio * st[b].bnorm), 0));
          if (mrhs_dbg && mrhs_rank == 0 && b == 0) {
            std::fprintf(stderr,
                         "PYQCU_MG_MRHS_DEBUG: tile=%d j=%d ratio0=%.6e "
                         "snext=%.6e\n",
                         tile_start, j, ratio,
                         std::abs(st[b].s[j + 1]));
            std::fflush(stderr);
          }
          if (ratio < atol) {
            converge_now[b] = 1;
            any_converged_now = true;
          }
          if (st[b].iterations >= this->max_iter && !converge_now[b]) {
            st[b].active = false;
            st[b].exhausted = true;
          }
        }
        const bool end_col = (j == m - 1);
        if (any_converged_now || end_col) {
          const int cols = end_col ? m : (j + 1);
          std::vector<std::complex<T> > coeff(static_cast<size_t>(B) * m,
                                              std::complex<T>(0, 0));
          bool any_update = false;
          for (int b = 0; b < B; ++b) {
            const bool selected = converge_now[b] || (end_col && (st[b].active || converge_now[b]));
            if (!selected) continue;
            const int size = cols;
            bool finite_solve = true;
            std::vector<std::complex<T> > y(size, std::complex<T>(0, 0));
            for (int k = size - 1; k >= 0; --k) {
              std::complex<T> sum = st[b].s[k];
              for (int l = k + 1; l < size; ++l)
                sum -= st[b].H[k * m + l] * y[l];
              const std::complex<T> diag = st[b].H[k * m + k];
              if (!std::isfinite(diag.real()) || !std::isfinite(diag.imag()) ||
                  std::abs(diag) <= static_cast<T>(1e-30)) {
                finite_solve = false;
                break;
              }
              y[k] = sum / diag;
              if (!std::isfinite(y[k].real()) || !std::isfinite(y[k].imag())) {
                finite_solve = false;
                break;
              }
            }
            if (!finite_solve) {
              st[b].active = false;
              st[b].converged = false;
              st[b].exhausted = true;
              continue;
            }
            for (int k = 0; k < size; ++k)
              coeff[static_cast<size_t>(b) * m + k] = y[k];
            any_update = true;
            if (converge_now[b]) {
              st[b].active = false;
              st[b].converged = true;
            }
          }
          if (any_update) {
            upload_complex_matrix<T>(ws.coeff_dev, coeff, stream);
            launch_linear_combination<T>(x, Z, ws.coeff_dev, B, cols, m,
                                         static_cast<size_t>(n), stream);
          }
          if (end_col) break;
        }
        any_active = false;
        for (int b = 0; b < B; ++b) any_active = any_active || st[b].active;
        if (!any_active) break;
      }
      any_active = false;
      for (int b = 0; b < B; ++b) any_active = any_active || st[b].active;
    }
    // 2. Reconstruct x_e = A_ee^{-1} (b_e + kappa * H_eo * x_o) and publish
    // the planar output layout.
    run_wilson_batch<T>(set_ptr, gauge, ws.ds1, x, B,
                        set_ptr->device_params_even_no_dag, stream, ws.halo);
    checkCudaErrors(cudaMemcpyAsync(ws.prec_corr, be,
                                    b_elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    {
      int blocks = static_cast<int>((b_elems + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      mrhs_axpy_scalar_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          ws.prec_corr, ws.ds1, LatticeComplex<T>(kappa, 0), b_elems);
      check_kernel_error<T>();
    }
    clover_give_batch<T>(clover_dslash_ee_inv.clover, ws.prec_corr, oe, B, n,
                         lat_xyzt, fine_clover_block_diagonal_, stream);
    checkCudaErrors(cudaMemcpyAsync(oo, x, b_elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    // 3. Full-operator true residual ||b - D x|| / ||b|| for every RHS.
    clover_give_batch<T>(clover_ee, oe, ws.ds0, B, n, lat_xyzt,
                         fine_clover_block_diagonal_, stream);
    run_wilson_batch<T>(set_ptr, gauge, ws.ds1, x, B,
                        set_ptr->device_params_even_no_dag, stream, ws.halo);
    {
      int blocks = static_cast<int>((b_elems + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          ws.prec_res, ws.ds0, ws.ds1, LatticeComplex<T>(kappa, 0), b_elems);
      mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          ws.prec_res, be, ws.prec_res, LatticeComplex<T>(1, 0), b_elems);
      check_kernel_error<T>();
    }
    clover_give_batch<T>(clover_oo, x, ws.prec_corr, B, n, lat_xyzt,
                         fine_clover_block_diagonal_, stream);
    run_wilson_batch<T>(set_ptr, gauge, ws.ds1, oe, B,
                        set_ptr->device_params_odd_no_dag, stream, ws.halo);
    {
      int blocks = static_cast<int>((b_elems + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          w, ws.prec_corr, ws.ds1, LatticeComplex<T>(kappa, 0), b_elems);
      mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          w, bo, w, LatticeComplex<T>(1, 0), b_elems);
      check_kernel_error<T>();
    }
    std::vector<std::complex<T> > de, dodd, be_dot, bo_dot;
    batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, ws.prec_res,
                      ws.prec_res, n, B, 256, stream, de);
    batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, w, w, n, B, 256,
                      stream, dodd);
    batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, be, be, n, B, 256,
                      stream, be_dot);
    batch_dot_host<T>(ws.dot_partials0, ws.dot_result0, bo, bo, n, B, 256,
                      stream, bo_dot);
    for (int b = 0; b < B; ++b) {
      const double res2 =
          static_cast<double>(de[b].real()) +
          static_cast<double>(dodd[b].real());
      const double rhs2 =
          static_cast<double>(be_dot[b].real()) +
          static_cast<double>(bo_dot[b].real());
      double rel = 0.0;
      if (rhs2 > 0.0) {
        rel = std::isfinite(res2) && res2 >= 0.0
                  ? std::sqrt(res2) / std::sqrt(rhs2)
                  : std::numeric_limits<double>::infinity();
      } else if (res2 != 0.0) {
        rel = std::numeric_limits<double>::infinity();
      }
      iterations_out[tile_start + b] = st[b].iterations;
      relative_out[tile_start + b] = rel;
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
  }
  ws.free();
  if (rhs_all) cudaFree(rhs_all);
  if (x_all) cudaFree(x_all);
  if (r_all) cudaFree(r_all);
  if (w_all) cudaFree(w_all);
  if (V_all) cudaFree(V_all);
  if (Z_all) cudaFree(Z_all);
}

template void qcu::LatticeCloverMultigrid<double>::run_multi_rhs(
    int, void *, void *, int *, double *, int);
