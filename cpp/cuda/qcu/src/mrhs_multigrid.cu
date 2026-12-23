#include "../include/qcu.h"
#pragma optimize(5)
#include "../include/lattice_clover_mrhs_kernels.h"
#include "../include/lattice_clover_mrhs_kernels_ext.h"
#include "../include/lattice_clover_mrhs_halo_kernels.h"
#include "../include/lattice_clover_mrhs_standalone.h"
#include "../include/lattice_clover_mrhs_coarse.h"
#include "../python/pyqcu.h"
#include <complex>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <limits>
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
  cudaEvent_t ev_send = nullptr;
  cudaEvent_t ev_d2h = nullptr;
  cudaEvent_t ev_h2d = nullptr;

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
    if (ev_send == nullptr) {
      checkCudaErrors(cudaEventCreateWithFlags(&ev_send,
                                               cudaEventDisableTiming));
      checkCudaErrors(cudaEventCreateWithFlags(&ev_d2h,
                                               cudaEventDisableTiming));
      checkCudaErrors(cudaEventCreateWithFlags(&ev_h2d,
                                               cudaEventDisableTiming));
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
    if (ev_send != nullptr) { cudaEventDestroy(ev_send); ev_send = nullptr; }
    if (ev_d2h != nullptr) { cudaEventDestroy(ev_d2h); ev_d2h = nullptr; }
    if (ev_h2d != nullptr) { cudaEventDestroy(ev_h2d); ev_h2d = nullptr; }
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
  if (n_rhs > 256)
    throw std::runtime_error("fused multi-RHS width exceeds 256");
  unsigned int batch_threads = set->blockDim.x;
  if (batch_threads < static_cast<unsigned int>(n_rhs))
    batch_threads = 256;
  const int sites_per_block =
      static_cast<int>(batch_threads) / n_rhs;
  const dim3 batch_grid(static_cast<unsigned int>(
      (set->lat_4dim + sites_per_block - 1) / sites_per_block));
  if (!multi) {
    if (phase) {
      wilson_dslash_batch<T, false, true>
          <<<batch_grid, batch_threads, 0, stream>>>(
              gauge, const_cast<void *>(in_batch), out_batch, device_params,
              nullptr, false, n_rhs, n_vec);
    } else {
      wilson_dslash_batch<T, false, false>
          <<<batch_grid, batch_threads, 0, stream>>>(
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
  // halo sends.  Time always uses the split send/recv path.  Record the
  // input-ready event on the main stream, launch all halo send kernels on the
  // dedicated copy stream, and immediately queue the interior kernel on the
  // main stream so send computation, D2H staging, blocking MPI exchange and
  // H2D staging overlap with the interior kernel.  The per-thread arithmetic
  // and main-stream kernel order are unchanged.
  cudaStream_t copy_stream = set->stream_dims[0];
  checkCudaErrors(cudaEventRecord(halo.ev_send, stream));
  checkCudaErrors(cudaStreamWaitEvent(copy_stream, halo.ev_send, 0));
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    dim3 sgrid = set->gridDim_3dim[d];
    sgrid.y = static_cast<unsigned int>(n_rhs);
    const long long vec_stride = static_cast<long long>(n_vec);
    const long long halo_stride = halo.stride_elems[d];
    if (d == _X_)
      wilson_dslash_x_send_batch<T>
          <<<sgrid, set->blockDim, 0, copy_stream>>>(
              gauge, const_cast<void *>(in_batch), device_params,
              halo.dev_sB[d], halo.dev_sF[d], n_rhs, vec_stride,
              halo_stride);
    else if (d == _Y_)
      wilson_dslash_y_send_batch<T>
          <<<sgrid, set->blockDim, 0, copy_stream>>>(
              gauge, const_cast<void *>(in_batch), device_params,
              halo.dev_sB[d], halo.dev_sF[d], n_rhs, vec_stride,
              halo_stride);
    else if (d == _Z_)
      wilson_dslash_z_send_batch<T>
          <<<sgrid, set->blockDim, 0, copy_stream>>>(
              gauge, const_cast<void *>(in_batch), device_params,
              halo.dev_sB[d], halo.dev_sF[d], n_rhs, vec_stride,
              halo_stride);
    else
      wilson_dslash_t_send_batch<T>
          <<<sgrid, set->blockDim, 0, copy_stream>>>(
              gauge, const_cast<void *>(in_batch), device_params,
              halo.dev_sB[d], halo.dev_sF[d], n_rhs, vec_stride,
              halo_stride);
  }
  wilson_dslash_inside_batch<T>
      <<<batch_grid, batch_threads, 0, stream>>>(
          gauge, const_cast<void *>(in_batch), out_batch, device_params,
          n_rhs, n_vec);
  check_kernel_error<T>();
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    const size_t bytes = static_cast<size_t>(n_rhs) *
                         static_cast<size_t>(halo.stride_bytes[d]);
    checkCudaErrors(cudaMemcpyAsync(halo.host_sB[d], halo.dev_sB[d], bytes,
                                    cudaMemcpyDeviceToHost, copy_stream));
    checkCudaErrors(cudaMemcpyAsync(halo.host_sF[d], halo.dev_sF[d], bytes,
                                    cudaMemcpyDeviceToHost, copy_stream));
  }
  checkCudaErrors(cudaEventRecord(halo.ev_d2h, copy_stream));
  // Only the D2H staging copies must finish before host MPI reads them; the
  // interior kernel continues concurrently on the main stream.
  checkCudaErrors(cudaEventSynchronize(halo.ev_d2h));
  MPI_Request requests[4 * _DIM_];
  int nreq = 0;
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    const int nb_b = set->move_wards[b_idx[d]];
    const int nb_f = set->move_wards[f_idx[d]];
    const int count_total = n_rhs * counts[d];
    const int tag_b = b_idx[d];
    const int tag_f = f_idx[d];
    check_mpi(_MPI_Irecv<T>(halo.host_rF[d], count_total, nb_f, tag_b,
                            MPI_COMM_WORLD, &requests[nreq++]));
    check_mpi(_MPI_Irecv<T>(halo.host_rB[d], count_total, nb_b, tag_f,
                            MPI_COMM_WORLD, &requests[nreq++]));
    check_mpi(_MPI_Isend<T>(halo.host_sB[d], count_total, nb_b, tag_b,
                            MPI_COMM_WORLD, &requests[nreq++]));
    check_mpi(_MPI_Isend<T>(halo.host_sF[d], count_total, nb_f, tag_f,
                            MPI_COMM_WORLD, &requests[nreq++]));
  }
  if (nreq > 0)
    check_mpi(MPI_Waitall(nreq, requests, MPI_STATUSES_IGNORE));
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    const size_t bytes = static_cast<size_t>(n_rhs) *
                         static_cast<size_t>(halo.stride_bytes[d]);
    checkCudaErrors(cudaMemcpyAsync(halo.dev_rB[d], halo.host_rB[d], bytes,
                                    cudaMemcpyHostToDevice, copy_stream));
    checkCudaErrors(cudaMemcpyAsync(halo.dev_rF[d], halo.host_rF[d], bytes,
                                    cudaMemcpyHostToDevice, copy_stream));
  }
  checkCudaErrors(cudaEventRecord(halo.ev_h2d, copy_stream));
  // Receive kernels on the main stream wait for the H2D copies (and, by
  // main-stream order, for the interior kernel).
  checkCudaErrors(cudaStreamWaitEvent(stream, halo.ev_h2d, 0));
  for (int d = 0; d < _DIM_; ++d) {
    if (!comm[d]) continue;
    dim3 rgrid = set->gridDim_3dim[d];
    rgrid.y = static_cast<unsigned int>(n_rhs);
    qcu::launch_wilson_recv_batch<T>(
        phase, d, rgrid, set->blockDim, stream, gauge, out_batch,
        device_params, halo.dev_rB[d], halo.dev_rF[d], n_rhs,
        static_cast<long long>(n_vec), halo.stride_elems[d]);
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
  const int need_blocks = (n + 255) / 256;
  const int blocks = (nblocks < need_blocks ? nblocks : need_blocks) > 0
                         ? (nblocks < need_blocks ? nblocks : need_blocks)
                         : 1;
  dim3 grid(blocks, n_rhs);
  mrhs_dot_batch_kernel<T><<<grid, 256, 0, stream>>>(
      a, b, partials0, n, blocks, n_rhs);
  mrhs_dot_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, result0, blocks, n_rhs);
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
  const int need_blocks = (n + 255) / 256;
  int blocks = nblocks < need_blocks ? nblocks : need_blocks;
  if (blocks < 1) blocks = 1;
  dim3 grid(blocks, n_rhs);
  if (b1 == a) {
    mrhs_dot_pair_self_batch_kernel<T><<<grid, 256, 0, stream>>>(
        a, b0, partials0, partials1, n, blocks, n_rhs);
  } else {
    mrhs_dot_pair_batch_kernel<T><<<grid, 256, 0, stream>>>(
        a, b0, b1, partials0, partials1, n, blocks, n_rhs);
  }
  mrhs_dot_pair_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, partials1, result0, result1, blocks, n_rhs);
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
void batch_dot_two_host(LatticeComplex<T> *partials0,
                        LatticeComplex<T> *partials1,
                        LatticeComplex<T> *result0,
                        LatticeComplex<T> *result1,
                        const LatticeComplex<T> *left0,
                        const LatticeComplex<T> *right0,
                        const LatticeComplex<T> *left1,
                        const LatticeComplex<T> *right1, int n, int n_rhs,
                        int nblocks, cudaStream_t stream,
                        std::vector<std::complex<T> > &out0,
                        std::vector<std::complex<T> > &out1) {
  const int need_blocks = (n + 255) / 256;
  int blocks = nblocks < need_blocks ? nblocks : need_blocks;
  if (blocks < 1) blocks = 1;
  dim3 grid(blocks, n_rhs);
  if (left1 == right0 && right1 == right0) {
    mrhs_dot_rho_norm_batch_kernel<T><<<grid, 256, 0, stream>>>(
        left0, right0, partials0, partials1, n, blocks, n_rhs);
  } else {
    mrhs_dot_two_batch_kernel<T><<<grid, 256, 0, stream>>>(
        left0, right0, left1, right1, partials0, partials1, n, blocks,
        n_rhs);
  }
  mrhs_dot_pair_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, partials1, result0, result1, blocks, n_rhs);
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
  if (world_size > 1) {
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
dim3 clover_interleaved_grid(int lat_xyzt, int n_rhs) {
  if (n_rhs <= 0 || n_rhs > 256)
    throw std::runtime_error("fused Clover batch width out of range");
  const int sites_per_block = 256 / n_rhs;
  return dim3(static_cast<unsigned int>(
      (lat_xyzt + sites_per_block - 1) / sites_per_block));
}

template <typename T>
void clover_give_batch(const void *clover, const void *src, void *dst,
                       int n_rhs, int n_vec, int lat_xyzt,
                       bool block_diag, cudaStream_t stream) {
  dim3 grid = clover_interleaved_grid<T>(lat_xyzt, n_rhs);
  mrhs_clover_give_batch<T><<<grid, 256, 0, stream>>>(
      clover, src, dst, n_rhs, n_vec, lat_xyzt, block_diag);
  check_kernel_error<T>();
}

template <typename T>
void clover_subtract_batch(const void *clover, const void *src,
                           const void *sub, void *dst, T scale, int n_rhs,
                           int n_vec, int lat_xyzt, bool block_diag,
                           cudaStream_t stream) {
  dim3 grid = clover_interleaved_grid<T>(lat_xyzt, n_rhs);
  mrhs_clover_subtract_batch<T><<<grid, 256, 0, stream>>>(
      clover, src, sub, dst, scale, n_rhs, n_vec, lat_xyzt, block_diag);
  check_kernel_error<T>();
}

template <typename T>
void clover_compact_give_batch(const void *clover, const void *src, void *dst,
                               int n_rhs, int n_vec, int lat_xyzt,
                               cudaStream_t stream) {
  dim3 grid = clover_interleaved_grid<T>(lat_xyzt, n_rhs);
  mrhs_clover_compact_give_batch<T><<<grid, 256, 0, stream>>>(
      static_cast<const LatticeComplex<T> *>(clover),
      static_cast<const LatticeComplex<T> *>(src),
      static_cast<LatticeComplex<T> *>(dst), n_rhs,
      static_cast<long long>(n_vec), lat_xyzt);
  check_kernel_error<T>();
}

template <typename T>
void clover_compact_inv_subtract_batch(
    const void *clover, const void *base_in, const void *subtract, void *dst,
    T scale, int n_rhs, int n_vec, int lat_xyzt, cudaStream_t stream) {
  dim3 grid = clover_interleaved_grid<T>(lat_xyzt, n_rhs);
  mrhs_clover_compact_inv_subtract_batch<T><<<grid, 256, 0, stream>>>(
      static_cast<const LatticeComplex<T> *>(clover),
      static_cast<const LatticeComplex<T> *>(base_in),
      static_cast<const LatticeComplex<T> *>(subtract),
      static_cast<LatticeComplex<T> *>(dst), scale, n_rhs,
      static_cast<long long>(n_vec), lat_xyzt);
  check_kernel_error<T>();
}

template <typename T>
void clover_compact_multiply_subtract_batch(
    const void *clover, const void *src, const void *sub, void *dst, T scale,
    int n_rhs, int n_vec, int lat_xyzt, cudaStream_t stream) {
  dim3 grid = clover_interleaved_grid<T>(lat_xyzt, n_rhs);
  mrhs_clover_compact_multiply_subtract_batch<T><<<grid, 256, 0, stream>>>(
      static_cast<const LatticeComplex<T> *>(clover),
      static_cast<const LatticeComplex<T> *>(src),
      static_cast<const LatticeComplex<T> *>(sub),
      static_cast<LatticeComplex<T> *>(dst), scale, n_rhs,
      static_cast<long long>(n_vec), lat_xyzt);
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
    int lat_xyzt, cudaStream_t stream, HaloWorkspace<T> &halo,
    bool compact_clover = false) {
  run_wilson_batch<T>(set, gauge, ds0, in, n_rhs,
                      set->device_params_even_no_dag, stream, halo);
  if (compact_clover) {
    clover_compact_give_batch<T>(clover_ee_inv, ds0, ds0, n_rhs, n_vec,
                                 lat_xyzt, stream);
  } else {
    clover_give_batch<T>(clover_ee_inv, ds0, ds0, n_rhs, n_vec, lat_xyzt,
                         block_diagonal, stream);
  }
  run_wilson_batch<T>(set, gauge, ds1, ds0, n_rhs,
                      set->device_params_odd_no_dag, stream, halo);
  if (compact_clover) {
    clover_compact_multiply_subtract_batch<T>(
        clover_oo, in, ds1, out, kappa2, n_rhs, n_vec, lat_xyzt, stream);
  } else {
    clover_subtract_batch<T>(clover_oo, in, ds1, out, kappa2, n_rhs, n_vec,
                             lat_xyzt, block_diagonal, stream);
  }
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
  const int need_blocks = (n + 255) / 256;
  int blocks = nblocks < need_blocks ? nblocks : need_blocks;
  if (blocks < 1) blocks = 1;
  dim3 grid(blocks, n_rhs);
  if (b1 == a) {
    mrhs_dot_pair_self_batch_kernel<T><<<grid, 256, 0, stream>>>(
        a, b0, partials0, partials1, n, blocks, n_rhs);
  } else {
    mrhs_dot_pair_batch_kernel<T><<<grid, 256, 0, stream>>>(
        a, b0, b1, partials0, partials1, n, blocks, n_rhs);
  }
  mrhs_dot_pair_reduce_batch_kernel<T><<<n_rhs, 256, 0, stream>>>(
      partials0, partials1, result0, result1, blocks, n_rhs);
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
    int lat_xyzt, cudaStream_t stream, HaloWorkspace<T> &halo,
    bool compact_clover = false) {
  for (int k = 0; k < steps; ++k) {
    fine_dslash_batch_impl<T>(set, gauge, clover_ee_inv, clover_oo, kappa2,
                              block_diagonal, v, r, ds0, ds1, n_rhs, n_vec,
                              lat_xyzt, stream, halo, compact_clover);
    // Device-side MR recurrence: local pair dot -> guarded alpha kernel ->
    // fused update.  No host round trip per step, matching the production
    // fine64_mr_inplace/mg_mr_give_alpha synchronization-free path.  The
    // production MR smoother uses rank-local dots (block-Jacobi semantics).
    batch_dot_pair_device<T>(dot_partials0, dot_partials1, dot_result0,
                             dot_result1, v, r, v, n_vec, n_rhs, 256, stream);
    mrhs_mr_give_alpha_batch_kernel<T><<<1, 64, 0, stream>>>(
        dot_result0, dot_result1, alpha_dev, n_rhs);
    dim3 grid(static_cast<unsigned int>((lat_xyzt + 255) / 256),
              static_cast<unsigned int>(n_rhs));
    mrhs_mr_update_batch_kernel<T><<<grid, 256, 0, stream>>>(
        x, r, v, alpha_dev, n_rhs, static_cast<long long>(n_vec), lat_xyzt);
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
  LatticeComplex<T> *clover_compact_ee_inv = nullptr;
  LatticeComplex<T> *clover_compact_oo = nullptr;
  LatticeComplex<float> *f64_clover_compact_ee_inv = nullptr;
  LatticeComplex<float> *f64_clover_compact_oo = nullptr;
  void *c_rhs = nullptr;
  void *c_sol = nullptr;
  void *c_state = nullptr;
  size_t c_bytes = 0;
  int nblocks = 256;
  CoarseBatchHaloBase *coarse_halo[2] = {nullptr, nullptr};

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
    const size_t compact_t_bytes = static_cast<size_t>(3) * vec_n *
                                   sizeof(LatticeComplex<T>);
    cuda_alloc<T>(reinterpret_cast<void **>(&clover_compact_ee_inv),
                  compact_t_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&clover_compact_oo),
                  compact_t_bytes);
    const size_t compact_f_bytes = static_cast<size_t>(3) * vec_n *
                                   sizeof(LatticeComplex<float>);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_clover_compact_ee_inv),
                      compact_f_bytes);
    cuda_alloc<float>(reinterpret_cast<void **>(&f64_clover_compact_oo),
                      compact_f_bytes);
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
    free_one(clover_compact_ee_inv); free_one(clover_compact_oo);
    free_one(f64_clover_compact_ee_inv); free_one(f64_clover_compact_oo);
    if (c_rhs != nullptr) { cudaFree(c_rhs); c_rhs = nullptr; }
    if (c_sol != nullptr) { cudaFree(c_sol); c_sol = nullptr; }
    if (c_state != nullptr) { cudaFree(c_state); c_state = nullptr; }
    for (int i = 0; i < 2; ++i) {
      delete coarse_halo[i];
      coarse_halo[i] = nullptr;
    }
    halo.free();
    halo64.free();
  }
};

template <typename T>
struct DeepBatchScratch {
  int num_levels = 0;
  int n_rhs = 0;
  cudaStream_t stream = nullptr;
  void *rhs[8] = {};
  void *x[8] = {};
  void *r[8] = {};
  void *v[8] = {};
  void *corr[8] = {};
  size_t vec_n[8] = {};
  bool is_float[8] = {};
  CoarseBatchHaloBase *halo[8][2] = {};

  void alloc(const LatticeCloverMultigrid<T> &mg, int nr, cudaStream_t st) {
    num_levels = mg.num_levels;
    n_rhs = nr;
    stream = st;
    for (int lev = 1; lev < num_levels; ++lev) {
      vec_n[lev] = mg.levels[lev].vec_sz;
      is_float[lev] = (mg.level_data_type[lev] == _LAT_C64_);
      const size_t elem =
          is_float[lev] ? sizeof(LatticeComplex<float>)
                        : sizeof(LatticeComplex<double>);
      const size_t bytes =
          static_cast<size_t>(nr) * vec_n[lev] * elem;
      if (bytes == 0) continue;
      auto alloc_one = [&](void **ptr) { checkCudaErrors(cudaMalloc(ptr, bytes)); };
      alloc_one(&rhs[lev]);
      alloc_one(&x[lev]);
      alloc_one(&r[lev]);
      alloc_one(&v[lev]);
      alloc_one(&corr[lev]);
    }
  }

  static void free_one(void *&ptr) {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }

  void free() {
    if (stream != nullptr) cudaStreamSynchronize(stream);
    for (int lev = 0; lev < 8; ++lev) {
      free_one(rhs[lev]);
      free_one(x[lev]);
      free_one(r[lev]);
      free_one(v[lev]);
      free_one(corr[lev]);
      for (int t = 0; t < 2; ++t) {
        delete halo[lev][t];
        halo[lev][t] = nullptr;
      }
    }
    num_levels = 0;
  }

  ~DeepBatchScratch() { free(); }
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

template <typename T, typename U>
void mixed_coarse_dslash_batch_typed(LatticeCloverMultigrid<T> &mg,
                                     CoarseBatchHalo<U, T> *halo, int lev,
                                     void *out_batch, const void *in_batch,
                                     int n_rhs, size_t vec_stride,
                                     cudaStream_t stream) {
  const int E = mg.levels[lev].dof;
  const int X = mg.levels[lev].X, Y = mg.levels[lev].Y;
  const int Z = mg.levels[lev].Z, Lt = mg.levels[lev].Lt;
  const int vol = X * Y * Z * Lt;
  const int total_output = E * vol;
  const long long vec_stride_ll = static_cast<long long>(vec_stride);
  const long long halo_stride_ll =
      static_cast<long long>(halo->halo_per_rhs);
  const auto p0 = std::chrono::high_resolution_clock::now();
  if (mg.mg_multi) {
    halo->begin(const_cast<void *>(in_batch), n_rhs, stream);
    constexpr int kRhsFused = 4;
    const unsigned int rhs_chunks =
        static_cast<unsigned int>((n_rhs + kRhsFused - 1) / kRhsFused);
    if (qcu_mpi_overlap_enabled()) {
      dim3 g_split(static_cast<unsigned int>((total_output + 63) / 64),
                   rhs_chunks);
      dim3 b_split(64, 8);
      mrhs_coarse_dslash_wide_halo_batch_split4<U, kRhsFused>
          <<<g_split, b_split, 0, stream>>>(
              out_batch, in_batch, halo->device_halo(),
              mg.sit_packed[lev - 1], mg.hop_nn[lev - 1],
              mg.hop_diag[lev - 1], E, X, Y, Z, Lt,
              mg.set_ptr->host_params[_GRID_X_],
              mg.set_ptr->host_params[_GRID_Y_],
              mg.set_ptr->host_params[_GRID_Z_],
              mg.set_ptr->host_params[_GRID_T_], 0, vec_stride_ll,
              halo_stride_ll, n_rhs);
      checkCudaErrors(cudaGetLastError());
      halo->finish(stream);
      mrhs_coarse_dslash_wide_halo_batch_split4<U, kRhsFused>
          <<<g_split, b_split, 0, stream>>>(
              out_batch, in_batch, halo->device_halo(),
              mg.sit_packed[lev - 1], mg.hop_nn[lev - 1],
              mg.hop_diag[lev - 1], E, X, Y, Z, Lt,
              mg.set_ptr->host_params[_GRID_X_],
              mg.set_ptr->host_params[_GRID_Y_],
              mg.set_ptr->host_params[_GRID_Z_],
              mg.set_ptr->host_params[_GRID_T_], 1, vec_stride_ll,
              halo_stride_ll, n_rhs);
      checkCudaErrors(cudaGetLastError());
    } else {
      halo->finish(stream);
      dim3 grid(static_cast<unsigned int>((total_output + 255) / 256),
                rhs_chunks);
      mrhs_coarse_dslash_wide_batch_plain4<U, kRhsFused>
          <<<grid, 256, 0, stream>>>(
              out_batch, in_batch, halo->device_halo(),
              mg.sit_packed[lev - 1], mg.hop_nn[lev - 1],
              mg.hop_diag[lev - 1], E, X, Y, Z, Lt,
              mg.set_ptr->host_params[_GRID_X_],
              mg.set_ptr->host_params[_GRID_Y_],
              mg.set_ptr->host_params[_GRID_Z_],
              mg.set_ptr->host_params[_GRID_T_], vec_stride_ll,
              halo_stride_ll, n_rhs);
      checkCudaErrors(cudaGetLastError());
    }
  } else {
    constexpr int kRhsFused = 4;
    const unsigned int rhs_chunks =
        static_cast<unsigned int>((n_rhs + kRhsFused - 1) / kRhsFused);
    dim3 grid(static_cast<unsigned int>((total_output + 255) / 256),
              rhs_chunks);
    mrhs_coarse_dslash_wide_batch_plain4<U, kRhsFused>
        <<<grid, 256, 0, stream>>>(
            out_batch, in_batch, nullptr, mg.sit_packed[lev - 1],
            mg.hop_nn[lev - 1], mg.hop_diag[lev - 1], E, X, Y, Z, Lt, 1, 1,
            1, 1, vec_stride_ll, halo_stride_ll, n_rhs);
    checkCudaErrors(cudaGetLastError());
  }
  mg.prof_coarse_dslash_ms +=
      std::chrono::duration<double, std::milli>(
          std::chrono::high_resolution_clock::now() - p0)
          .count();
}

// Batched fixed-iteration coarse BiCGStab for the two-level mixed hierarchy.
// The production coarse solver runs coarse_max_iter=8 guarded BiCGStab steps
// with a global dot per scalar.  This helper advances all n_rhs columns in
// lockstep: one batched dot reduction per scalar for the whole tile, batched
// vector/dslash updates, and one batched coarse halo exchange/wire message
// per direction for all RHS columns.  The batched wide-stencil dslash keeps
// the validated E_in summation and boundary filtering.  Returns false on any
// breakdown or unsupported configuration so the caller falls back to the
// original per-RHS mixed_solve_typed loop without changing semantics.
template <typename T, typename U>
bool solve_coarse_batch_typed(LatticeCloverMultigrid<T> &mg,
                              BatchScratch<T> &ws, DeepBatchScratch<T> &dw,
                              int lev, LatticeComplex<U> *sol,
                              const LatticeComplex<U> *rhs, int n_rhs,
                              cudaStream_t stream) {
  const int max_iter = mg.levels[lev].max_iter;
  if (max_iter <= 0) return false;
  if (std::getenv("PYQCU_MG_COARSE_WARM") != nullptr) return false;
  const size_t n_c = static_cast<size_t>(mg.levels[lev].vec_sz);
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
  CoarseBatchHaloBase *&halo_base = dw.halo[lev][u_is_float ? 0 : 1];
  if (halo_base == nullptr) halo_base = new CoarseBatchHalo<U, T>();
  CoarseBatchHalo<U, T> *coarse_halo =
      static_cast<CoarseBatchHalo<U, T> *>(halo_base);
  coarse_halo->ensure(mg.set_ptr, mg.levels[lev].dof, mg.levels[lev].X,
                      mg.levels[lev].Y, mg.levels[lev].Z, mg.levels[lev].Lt,
                      ws.n_rhs);
  coarse_halo->set_profile(&mg.prof_halo_pack_ms, &mg.prof_halo_wait_ms);
  const size_t copy_bytes = elems * sizeof(LatticeComplex<U>);
  const bool coarse_prof = std::getenv("PYQCU_MRHS_DEBUG") != nullptr;
  const bool coarse_rank0 = mg.set_ptr != nullptr &&
                            mg.set_ptr->host_params[_NODE_RANK_] == 0;
  auto coarse_now = []() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double prof_t0 = coarse_now();
  double prof_dslash = 0.0, prof_dots = 0.0, prof_vec = 0.0;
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
  {
    const double q0 = coarse_now();
    batch_dot_host<U>(partials0, result0, rhs, rhs, static_cast<int>(n_c),
                      n_rhs, 256, stream, rhs_dot);
    prof_dots += coarse_now() - q0;
  }
  std::vector<U> scale(n_rhs, static_cast<U>(1));
  std::vector<char> active(n_rhs, 0);
  bool any_initial = false;
  for (int b = 0; b < n_rhs; ++b) {
    const U rhs2 = rhs_dot[b].real();
    if (!std::isfinite(static_cast<double>(rhs2)) ||
        rhs2 < static_cast<U>(0))
      return false;
    if (rhs2 > static_cast<U>(1e-60)) {
      scale[b] = rhs2 > static_cast<U>(1) ? rhs2 : static_cast<U>(1);
      active[b] = 1;
      any_initial = true;
    }
  }
  if (!any_initial) {
    checkCudaErrors(cudaMemcpyAsync(sol, x, copy_bytes,
                                    cudaMemcpyDeviceToDevice, stream));
    return true;
  }
  std::vector<std::complex<U> > rho_prev(n_rhs, std::complex<U>(1, 0));
  std::vector<std::complex<U> > alpha(n_rhs, std::complex<U>(1, 0));
  std::vector<std::complex<U> > omega(n_rhs, std::complex<U>(1, 0));
  std::vector<std::complex<U> > rho(n_rhs, std::complex<U>(0, 0));
  auto finite_c = [](const std::complex<U> &z) {
    return std::isfinite(static_cast<double>(z.real())) &&
           std::isfinite(static_cast<double>(z.imag()));
  };
  int completed_iters = 0;
  for (int it = 0; it < max_iter; ++it) {
    completed_iters = it + 1;
    // rho = <r_tilde, r> and norm2 = <r, r> in one batched reduction: the
    // shadow-residual reset below reuses norm2 instead of an extra host dot.
    std::vector<std::complex<U> > norm2;
    {
      const double q0 = coarse_now();
      batch_dot_two_host<U>(partials0, partials1, result0, result1, r_tilde,
                            r, r, r, static_cast<int>(n_c), n_rhs, 256,
                            stream, rho, norm2);
      prof_dots += coarse_now() - q0;
    }
    std::vector<std::complex<U> > beta(n_rhs, std::complex<U>(0, 0));
    std::vector<std::complex<U> > neg_beta_omega(n_rhs,
                                                 std::complex<U>(0, 0));
    bool any_active = false;
    for (int b = 0; b < n_rhs; ++b) {
      if (!active[b]) {
        beta[b] = std::complex<U>(0, 0);
        neg_beta_omega[b] = std::complex<U>(0, 0);
        alpha[b] = std::complex<U>(0, 0);
        omega[b] = std::complex<U>(0, 0);
        continue;
      }
      const bool need_reset =
          !finite_c(rho[b]) ||
          std::abs(rho[b]) <= static_cast<U>(1e-13) * scale[b] ||
          std::abs(rho_prev[b]) <= static_cast<U>(1e-13) * scale[b] ||
          std::abs(omega[b]) <= static_cast<U>(1e-30);
      if (need_reset) {
        // Mirrors mixed_solve_typed: reset the shadow residual/state and
        // restart from the current residual instead of failing the tile.
        const U n2 = norm2[b].real();
        if (!finite_c(norm2[b]) || n2 <= static_cast<U>(1e-30)) {
          active[b] = 0;
          continue;
        }
        const size_t off = static_cast<size_t>(b) * n_c;
        checkCudaErrors(cudaMemcpyAsync(
            r_tilde + off, r + off,
            n_c * sizeof(LatticeComplex<U>),
            cudaMemcpyDeviceToDevice, stream));
        checkCudaErrors(cudaMemsetAsync(p + off, 0,
                                        n_c * sizeof(LatticeComplex<U>),
                                        stream));
        checkCudaErrors(cudaMemsetAsync(v + off, 0,
                                        n_c * sizeof(LatticeComplex<U>),
                                        stream));
        rho[b] = norm2[b];
        rho_prev[b] = std::complex<U>(1, 0);
        alpha[b] = std::complex<U>(1, 0);
        omega[b] = std::complex<U>(1, 0);
      }
      if (!finite_c(rho[b]) ||
          std::abs(rho[b]) <= static_cast<U>(1e-30) ||
          !finite_c(rho_prev[b]) || !finite_c(alpha[b]) ||
          !finite_c(omega[b])) {
        active[b] = 0;
        continue;
      }
      beta[b] = (rho[b] / rho_prev[b]) * (alpha[b] / omega[b]);
      if (!finite_c(beta[b])) {
        active[b] = 0;
        continue;
      }
      neg_beta_omega[b] = -beta[b] * omega[b];
      if (!finite_c(neg_beta_omega[b])) {
        active[b] = 0;
        beta[b] = std::complex<U>(0, 0);
        neg_beta_omega[b] = std::complex<U>(0, 0);
        continue;
      }
      any_active = true;
    }
    if (!any_active) break;
    {
      const double qv0 = coarse_now();
      checkCudaErrors(cudaMemcpyAsync(t, p, copy_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
      checkCudaErrors(cudaMemcpyAsync(p, r, copy_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
      launch_upload_alpha<U>(alpha_dev, beta, stream);
      launch_axpy_batch<U>(p, t, alpha_dev, n_rhs, n_c, stream);
      launch_upload_alpha<U>(omega_dev, neg_beta_omega, stream);
      launch_axpy_batch<U>(p, v, omega_dev, n_rhs, n_c, stream);
      prof_vec += coarse_now() - qv0;
    }
    {
      const double q0 = coarse_now();
      mixed_coarse_dslash_batch_typed<T, U>(
          mg, coarse_halo, lev, static_cast<void *>(v),
          static_cast<const void *>(p), n_rhs, n_c, stream);
      checkCudaErrors(cudaGetLastError());
      prof_dslash += coarse_now() - q0;
    }
    std::vector<std::complex<U> > denom;
    {
      const double q0 = coarse_now();
      batch_dot_host<U>(partials0, result0, r_tilde, v,
                        static_cast<int>(n_c), n_rhs, 256, stream, denom);
      prof_dots += coarse_now() - q0;
    }
    std::vector<std::complex<U> > neg_alpha(n_rhs, std::complex<U>(0, 0));
    for (int b = 0; b < n_rhs; ++b) {
      if (!active[b]) {
        alpha[b] = std::complex<U>(0, 0);
        neg_alpha[b] = std::complex<U>(0, 0);
        continue;
      }
      if (!finite_c(denom[b]) ||
          std::abs(denom[b]) <= static_cast<U>(1e-30)) {
        active[b] = 0;
        alpha[b] = std::complex<U>(0, 0);
        neg_alpha[b] = std::complex<U>(0, 0);
        continue;
      }
      alpha[b] = rho[b] / denom[b];
      if (!finite_c(alpha[b])) {
        active[b] = 0;
        alpha[b] = std::complex<U>(0, 0);
        neg_alpha[b] = std::complex<U>(0, 0);
        continue;
      }
      neg_alpha[b] = -alpha[b];
    }
    {
      const double qv1 = coarse_now();
      checkCudaErrors(cudaMemcpyAsync(s, r, copy_bytes,
                                      cudaMemcpyDeviceToDevice, stream));
      launch_upload_alpha<U>(omega_dev, neg_alpha, stream);
      launch_axpy_batch<U>(s, v, omega_dev, n_rhs, n_c, stream);
      prof_vec += coarse_now() - qv1;
    }
    {
      const double q0 = coarse_now();
      mixed_coarse_dslash_batch_typed<T, U>(
          mg, coarse_halo, lev, static_cast<void *>(t),
          static_cast<const void *>(s), n_rhs, n_c, stream);
      checkCudaErrors(cudaGetLastError());
      prof_dslash += coarse_now() - q0;
    }
    std::vector<std::complex<U> > ts, tt;
    {
      const double q0 = coarse_now();
      batch_dot_pair_host<U>(partials0, partials1, result0, result1, t, s, t,
                             static_cast<int>(n_c), n_rhs, 256, stream, ts,
                             tt, true);
      prof_dots += coarse_now() - q0;
    }
    std::vector<std::complex<U> > next_omega(n_rhs,
                                              std::complex<U>(0, 0));
    bool any_after = false;
    for (int b = 0; b < n_rhs; ++b) {
      if (!active[b]) {
        omega[b] = std::complex<U>(0, 0);
        continue;
      }
      if (!finite_c(ts[b]) || !finite_c(tt[b]) ||
          std::abs(tt[b]) <= static_cast<U>(1e-30)) {
        // Preserve x += alpha*p (applied below) and stop this column.
        active[b] = 0;
        omega[b] = std::complex<U>(0, 0);
        continue;
      }
      next_omega[b] = ts[b] / tt[b];
      if (!finite_c(next_omega[b])) {
        active[b] = 0;
        omega[b] = std::complex<U>(0, 0);
        continue;
      }
      omega[b] = next_omega[b];
      rho_prev[b] = rho[b];
      any_after = true;
    }
    {
      const double qv2 = coarse_now();
      launch_upload_alpha<U>(alpha_dev, alpha, stream);
      launch_upload_alpha<U>(omega_dev, omega, stream);
      dim3 grid(static_cast<unsigned int>((n_c + 255) / 256),
                static_cast<unsigned int>(n_rhs));
      mrhs_coarse_update_batch_kernel<U><<<grid, 256, 0, stream>>>(
          x, r, p, s, t, alpha_dev, omega_dev, n_rhs, n_c);
      check_kernel_error<U>();
      prof_vec += coarse_now() - qv2;
    }
    if (!any_after) break;
  }
  checkCudaErrors(cudaMemcpyAsync(sol, x, copy_bytes,
                                  cudaMemcpyDeviceToDevice, stream));
  if (coarse_prof && coarse_rank0) {
    const double total = coarse_now() - prof_t0;
    const double other = total - prof_dslash - prof_dots - prof_vec;
    std::fprintf(stderr,
                 "PYQCU_MG_COARSE_PROFILE B=%d iters=%d total=%.1f "
                 "dslash=%.1f dots=%.1f vec=%.1f other=%.1f\n",
                 n_rhs, completed_iters, total, prof_dslash, prof_dots,
                 prof_vec, other);
    std::fflush(stderr);
  }
  return true;
}

// Batched two-level mixed-precision Legacy-MG V-cycle preconditioner for the
// production configuration (PYQCU_MG_COARSE_C64=1 with optional fine64).
// Fine smoothing, residual computations and the final post-smoothing run as
// fused multi-RHS kernels (compact block-diagonal Clover when applicable).
// The coarsest operator is advanced in lockstep by a batched BiCGStab whose
// batched dots/vector updates and wide-stencil dslash with one batched coarse
// halo exchange per direction cover all RHS columns; a scalar breakdown falls
// back to the existing validated mixed_solve_typed loop without changing
// semantics.  The report records this scope explicitly.
template <typename T, typename P, typename C>
void restrict_batch_level(LatticeCloverMultigrid<T> &mg, void *c_rhs,
                          const void *fine, int fl, int n_rhs,
                          size_t fine_stride, size_t coarse_stride,
                          cudaStream_t stream) {
  const int E = mg.levels[fl + 1].dof;
  const int e = mg.levels[fl].dof;
  const int Xf = mg.levels[fl].X, Yf = mg.levels[fl].Y;
  const int Zf = mg.levels[fl].Z, Tf = mg.levels[fl].Lt;
  const int Xc = mg.levels[fl + 1].X, Yc = mg.levels[fl + 1].Y;
  const int Zc = mg.levels[fl + 1].Z, Tc = mg.levels[fl + 1].Lt;
  const int out_n = E * Xc * Yc * Zc * Tc;
  dim3 grid(static_cast<unsigned int>((out_n + 255) / 256));
  mrhs_restrict_batch_kernel<C, P><<<grid, 256, 0, stream>>>(
      c_rhs, fine, mg.null_vecs[fl], E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
      n_rhs, static_cast<long long>(fine_stride),
      static_cast<long long>(coarse_stride));
  check_kernel_error<T>();
}

template <typename T, typename P, typename C>
void prolong_batch_level(LatticeCloverMultigrid<T> &mg, void *fine_corr,
                         const void *c_sol, int fl, int n_rhs,
                         size_t fine_stride, size_t coarse_stride,
                         cudaStream_t stream) {
  const int E = mg.levels[fl + 1].dof;
  const int e = mg.levels[fl].dof;
  const int Xf = mg.levels[fl].X, Yf = mg.levels[fl].Y;
  const int Zf = mg.levels[fl].Z, Tf = mg.levels[fl].Lt;
  const int Xc = mg.levels[fl + 1].X, Yc = mg.levels[fl + 1].Y;
  const int Zc = mg.levels[fl + 1].Z, Tc = mg.levels[fl + 1].Lt;
  const int out_n = e * Xf * Yf * Zf * Tf;
  dim3 grid(static_cast<unsigned int>((out_n + 255) / 256));
  mrhs_prolong_batch_kernel<P, C><<<grid, 256, 0, stream>>>(
      fine_corr, c_sol, mg.null_vecs[fl], E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc,
      Tc, n_rhs, static_cast<long long>(fine_stride),
      static_cast<long long>(coarse_stride));
  check_kernel_error<T>();
}

template <typename T, typename U>
void coarse_mr_steps_batch(LatticeCloverMultigrid<T> &mg,
                           BatchScratch<T> &ws, DeepBatchScratch<T> &dw,
                           int lev, int steps, int n_rhs,
                           cudaStream_t stream) {
  if (steps <= 0 || lev <= 0) return;
  LatticeComplex<U> *x = static_cast<LatticeComplex<U> *>(dw.x[lev]);
  LatticeComplex<U> *r = static_cast<LatticeComplex<U> *>(dw.r[lev]);
  LatticeComplex<U> *v = static_cast<LatticeComplex<U> *>(dw.v[lev]);
  const size_t n_l = dw.vec_n[lev];
  const bool u_is_float = (sizeof(U) == sizeof(float));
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
  LatticeComplex<U> *alpha2_dev = reinterpret_cast<LatticeComplex<U> *>(
      u_is_float ? static_cast<void *>(ws.f64_alpha2_dev)
                 : static_cast<void *>(ws.alpha2_dev));
  CoarseBatchHaloBase *&halo_base = dw.halo[lev][u_is_float ? 0 : 1];
  if (halo_base == nullptr) halo_base = new CoarseBatchHalo<U, T>();
  CoarseBatchHalo<U, T> *halo =
      static_cast<CoarseBatchHalo<U, T> *>(halo_base);
  halo->ensure(mg.set_ptr, mg.levels[lev].dof, mg.levels[lev].X,
               mg.levels[lev].Y, mg.levels[lev].Z, mg.levels[lev].Lt,
               dw.n_rhs);
  halo->set_profile(&mg.prof_halo_pack_ms, &mg.prof_halo_wait_ms);
  for (int step = 0; step < steps; ++step) {
    mixed_coarse_dslash_batch_typed<T, U>(
        mg, halo, lev, static_cast<void *>(v), static_cast<const void *>(r),
        n_rhs, n_l, stream);
    std::vector<std::complex<U> > num, den;
    batch_dot_pair_host<U>(partials0, partials1, result0, result1, v, r, v,
                           static_cast<int>(n_l), n_rhs, 256, stream, num,
                           den, true);
    std::vector<std::complex<U> > alpha(n_rhs, std::complex<U>(0, 0));
    std::vector<std::complex<U> > neg(n_rhs, std::complex<U>(0, 0));
    for (int b = 0; b < n_rhs; ++b) {
      bool bad = !std::isfinite(static_cast<double>(num[b].real())) ||
                 !std::isfinite(static_cast<double>(num[b].imag())) ||
                 !std::isfinite(static_cast<double>(den[b].real())) ||
                 !std::isfinite(static_cast<double>(den[b].imag())) ||
                 den[b].real() <= static_cast<U>(1e-30);
      if (!bad) {
        std::complex<U> a =
            num[b] / std::complex<U>(den[b].real(), static_cast<U>(0));
        if (!std::isfinite(static_cast<double>(a.real())) ||
            !std::isfinite(static_cast<double>(a.imag())))
          bad = true;
        if (!bad) {
          alpha[b] = a;
          neg[b] = -a;
        }
      }
    }
    launch_upload_alpha<U>(alpha_dev, alpha, stream);
    launch_upload_alpha<U>(alpha2_dev, neg, stream);
    dim3 grid(static_cast<unsigned int>((n_l + 255) / 256),
              static_cast<unsigned int>(n_rhs));
    mrhs_axpy_batch_kernel<U><<<grid, 256, 0, stream>>>(
        x, r, alpha_dev, n_rhs, n_l);
    check_kernel_error<T>();
    mrhs_axpy_batch_kernel<U><<<grid, 256, 0, stream>>>(
        r, v, alpha2_dev, n_rhs, n_l);
    check_kernel_error<T>();
  }
}

template <typename T, typename U>
void batch_vcycle_level(LatticeCloverMultigrid<T> &mg,
                        BatchScratch<T> &ws, DeepBatchScratch<T> &dw,
                        int lev, int n_rhs, cudaStream_t stream) {
  LatticeComplex<U> *x = static_cast<LatticeComplex<U> *>(dw.x[lev]);
  LatticeComplex<U> *rhs = static_cast<LatticeComplex<U> *>(dw.rhs[lev]);
  LatticeComplex<U> *r = static_cast<LatticeComplex<U> *>(dw.r[lev]);
  LatticeComplex<U> *v = static_cast<LatticeComplex<U> *>(dw.v[lev]);
  const size_t n_l = dw.vec_n[lev];
  const size_t elems = static_cast<size_t>(n_rhs) * n_l;
  if (lev >= mg.num_levels - 1) {
    const bool ok = solve_coarse_batch_typed<T, U>(
        mg, ws, dw, lev, x, rhs, n_rhs, stream);
    if (!ok) {
      for (int b = 0; b < n_rhs; ++b) {
        const LatticeComplex<U> *src = rhs + static_cast<size_t>(b) * n_l;
        LatticeComplex<U> *dst = x + static_cast<size_t>(b) * n_l;
        mg.template mixed_copy_typed<U>(mg.mixed_levels[lev].rhs, src, n_l);
        mg.template mixed_solve_typed<U>(lev);
        mg.template mixed_copy_typed<U>(dst, mg.mixed_levels[lev].x, n_l);
      }
      checkCudaErrors(cudaStreamSynchronize(stream));
    }
    return;
  }
  checkCudaErrors(cudaMemsetAsync(x, 0, elems * sizeof(LatticeComplex<U>),
                                  stream));
  checkCudaErrors(cudaMemcpyAsync(r, rhs, elems * sizeof(LatticeComplex<U>),
                                  cudaMemcpyDeviceToDevice, stream));
  int mu_pre = mg.set_ptr->host_params[_MG_MU_PRE_];
  if (mu_pre < 0)
    mu_pre = 0;
  else if (mu_pre == 0)
    mu_pre = 4;
  const int mu_post = mg.mg_mu_post();
  int level_mu_pre = mu_pre;
  int level_mu_post = mu_post;
  if (lev >= 1) {
    if (const char *env_pre = std::getenv("PYQCU_MG_COARSE_MU_PRE")) {
      const int value = std::atoi(env_pre);
      level_mu_pre = value > 0 ? value : 0;
    }
    if (const char *env_post = std::getenv("PYQCU_MG_COARSE_MU_POST")) {
      const int value = std::atoi(env_post);
      level_mu_post = value > 0 ? value : 0;
    }
  }
  coarse_mr_steps_batch<T, U>(mg, ws, dw, lev, level_mu_pre, n_rhs, stream);
  const int child = lev + 1;
  const size_t child_n = dw.vec_n[child];
  const int parent_type = mg.level_data_type[lev];
  const int child_type = mg.level_data_type[child];
  if (child_type == _LAT_C64_) {
    if (parent_type == _LAT_C64_)
      restrict_batch_level<T, float, float>(mg, dw.rhs[child], r, lev,
                                            n_rhs, n_l, child_n, stream);
    else
      restrict_batch_level<T, double, float>(mg, dw.rhs[child], r, lev,
                                             n_rhs, n_l, child_n, stream);
    batch_vcycle_level<T, float>(mg, ws, dw, child, n_rhs, stream);
    if (parent_type == _LAT_C64_)
      prolong_batch_level<T, float, float>(mg, dw.corr[lev], dw.x[child],
                                           lev, n_rhs, n_l, child_n, stream);
    else
      prolong_batch_level<T, double, float>(mg, dw.corr[lev], dw.x[child],
                                            lev, n_rhs, n_l, child_n, stream);
  } else if (child_type == _LAT_C128_) {
    if (parent_type == _LAT_C64_)
      restrict_batch_level<T, float, double>(mg, dw.rhs[child], r, lev,
                                             n_rhs, n_l, child_n, stream);
    else
      restrict_batch_level<T, double, double>(mg, dw.rhs[child], r, lev,
                                              n_rhs, n_l, child_n, stream);
    batch_vcycle_level<T, double>(mg, ws, dw, child, n_rhs, stream);
    if (parent_type == _LAT_C64_)
      prolong_batch_level<T, float, double>(mg, dw.corr[lev], dw.x[child],
                                            lev, n_rhs, n_l, child_n, stream);
    else
      prolong_batch_level<T, double, double>(mg, dw.corr[lev], dw.x[child],
                                             lev, n_rhs, n_l, child_n, stream);
  } else {
    throw std::runtime_error("unsupported mixed coarse level precision");
  }
  LatticeComplex<U> *corr = static_cast<LatticeComplex<U> *>(dw.corr[lev]);
  {
    int blocks = static_cast<int>((elems + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    mrhs_axpy_scalar_batch_kernel<U><<<blocks, 256, 0, stream>>>(
        x, corr, LatticeComplex<U>(static_cast<U>(1), static_cast<U>(0)),
        elems);
    check_kernel_error<T>();
  }
  {
    const bool u_is_float = (sizeof(U) == sizeof(float));
    CoarseBatchHaloBase *&halo_base = dw.halo[lev][u_is_float ? 0 : 1];
    if (halo_base == nullptr) halo_base = new CoarseBatchHalo<U, T>();
    CoarseBatchHalo<U, T> *halo =
        static_cast<CoarseBatchHalo<U, T> *>(halo_base);
    halo->ensure(mg.set_ptr, mg.levels[lev].dof, mg.levels[lev].X,
                 mg.levels[lev].Y, mg.levels[lev].Z, mg.levels[lev].Lt,
                 dw.n_rhs);
    halo->set_profile(&mg.prof_halo_pack_ms, &mg.prof_halo_wait_ms);
    mixed_coarse_dslash_batch_typed<T, U>(
        mg, halo, lev, static_cast<void *>(v), static_cast<const void *>(x),
        n_rhs, n_l, stream);
    int blocks = static_cast<int>((elems + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    mrhs_axpy_diff_batch_kernel<U><<<blocks, 256, 0, stream>>>(
        r, rhs, v, LatticeComplex<U>(static_cast<U>(1), static_cast<U>(0)),
        elems);
    check_kernel_error<T>();
  }
  coarse_mr_steps_batch<T, U>(mg, ws, dw, lev, level_mu_post, n_rhs, stream);
}

template <typename T>
void apply_mg_prec_batch_impl(LatticeCloverMultigrid<T> &mg,
                              BatchScratch<T> &ws, DeepBatchScratch<T> &dw,
                              LatticeComplex<T> *out,
                              const LatticeComplex<T> *in, int n_rhs) {
  if (mg.num_levels < 2 || !mg.mixed_precision ||
      mg.mixed_levels == nullptr) {
    throw std::runtime_error(
        "fused multi-RHS MG preconditioner requires at least two levels and "
        "mixed coarse precision (PYQCU_MG_COARSE_C64=1)");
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
          mg.fine64_set, mg.fine64_gauge,
          mg.fine_clover_block_diagonal_ ? ws.f64_clover_compact_ee_inv
                                         : mg.fine64_ee_inv.clover,
          mg.fine_clover_block_diagonal_ ? ws.f64_clover_compact_oo
                                         : mg.fine64_oo.clover,
          static_cast<float>(kappa2), true, ws.f64_x,
          ws.f64_r, ws.f64_v, ws.f64_ds0, ws.f64_ds1, ws.f64_partials0,
          ws.f64_partials1, ws.f64_result0, ws.f64_result1,
          ws.f64_alpha_dev, mu_pre, n_rhs, n_vec, lat_xyzt, stream, ws.halo64,
          mg.fine_clover_block_diagonal_);
      cast_batch_to128<float>(out,
                          reinterpret_cast<const LatticeComplex<float> *>(ws.f64_x),
                          total, stream);
      cast_batch_to128<float>(ws.prec_res,
                          reinterpret_cast<const LatticeComplex<float> *>(ws.f64_r),
                          total, stream);
    } else {
      mr_steps_batch_typed<T>(
          mg.set_ptr, mg.gauge,
          mg.fine_clover_block_diagonal_ ? ws.clover_compact_ee_inv
                                         : mg.clover_dslash_ee_inv.clover,
          mg.fine_clover_block_diagonal_ ? ws.clover_compact_oo
                                         : mg.clover_dslash_oo.clover,
          kappa2, mg.fine_clover_block_diagonal_, out, ws.prec_res,
          ws.prec_corr, ws.ds0, ws.ds1, ws.dot_partials0, ws.dot_partials1,
          ws.dot_result0, ws.dot_result1, ws.alpha_dev, mu_pre, n_rhs,
          n_vec, lat_xyzt, stream, ws.halo, mg.fine_clover_block_diagonal_);
    }
  }

  const size_t n_c = static_cast<size_t>(mg.levels[1].vec_sz);
  const bool mrhs_dbg = std::getenv("PYQCU_MRHS_DEBUG") != nullptr;
  const int mrhs_rank = mg.set_ptr->host_params[_NODE_RANK_];
  const double mrhs_coarse_t0 =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  const int child_type = mg.level_data_type[1];
  if (child_type == _LAT_C64_) {
    restrict_batch_level<T, T, float>(
        mg, dw.rhs[1], ws.prec_res, 0, n_rhs, static_cast<size_t>(n), n_c,
        stream);
    batch_vcycle_level<T, float>(mg, ws, dw, 1, n_rhs, stream);
    prolong_batch_level<T, T, float>(
        mg, ws.prec_corr, dw.x[1], 0, n_rhs, static_cast<size_t>(n), n_c,
        stream);
  } else if (child_type == _LAT_C128_) {
    restrict_batch_level<T, T, double>(
        mg, dw.rhs[1], ws.prec_res, 0, n_rhs, static_cast<size_t>(n), n_c,
        stream);
    batch_vcycle_level<T, double>(mg, ws, dw, 1, n_rhs, stream);
    prolong_batch_level<T, T, double>(
        mg, ws.prec_corr, dw.x[1], 0, n_rhs, static_cast<size_t>(n), n_c,
        stream);
  } else {
    throw std::runtime_error("unsupported mixed coarse level precision");
  }
  checkCudaErrors(cudaStreamSynchronize(stream));
  if (mrhs_dbg && mrhs_rank == 0) {
    const double cms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count() - mrhs_coarse_t0;
    std::fprintf(stderr,
                 "PYQCU_MG_MRHS_DEBUG: prec_coarse B=%d levels=%d ms=%.1f\n",
                 n_rhs, mg.num_levels, cms);
    std::fflush(stderr);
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
      mg.set_ptr, mg.gauge,
      mg.fine_clover_block_diagonal_ ? ws.clover_compact_ee_inv
                                     : mg.clover_dslash_ee_inv.clover,
      mg.fine_clover_block_diagonal_ ? ws.clover_compact_oo
                                     : mg.clover_dslash_oo.clover,
      kappa2, mg.fine_clover_block_diagonal_, ws.prec_corr, out, ws.ds0,
      ws.ds1, n_rhs, n_vec, lat_xyzt, stream, ws.halo,
      mg.fine_clover_block_diagonal_);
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
          mg.fine64_set, mg.fine64_gauge,
          mg.fine_clover_block_diagonal_ ? ws.f64_clover_compact_ee_inv
                                         : mg.fine64_ee_inv.clover,
          mg.fine_clover_block_diagonal_ ? ws.f64_clover_compact_oo
                                         : mg.fine64_oo.clover,
          static_cast<float>(kappa2), true, ws.f64_x,
          ws.f64_r, ws.f64_v, ws.f64_ds0, ws.f64_ds1, ws.f64_partials0,
          ws.f64_partials1, ws.f64_result0, ws.f64_result1,
          ws.f64_alpha_dev, mu_post, n_rhs, n_vec, lat_xyzt, stream,
          ws.halo64, mg.fine_clover_block_diagonal_);
      cast_batch_to128<float>(out,
                          reinterpret_cast<const LatticeComplex<float> *>(ws.f64_x),
                          total, stream);
    } else {
      mr_steps_batch_typed<T>(
          mg.set_ptr, mg.gauge,
          mg.fine_clover_block_diagonal_ ? ws.clover_compact_ee_inv
                                         : mg.clover_dslash_ee_inv.clover,
          mg.fine_clover_block_diagonal_ ? ws.clover_compact_oo
                                         : mg.clover_dslash_oo.clover,
          kappa2, mg.fine_clover_block_diagonal_, out, ws.prec_res,
          ws.prec_corr, ws.ds0, ws.ds1, ws.dot_partials0, ws.dot_partials1,
          ws.dot_result0, ws.dot_result1, ws.alpha_dev, mu_post, n_rhs,
          n_vec, lat_xyzt, stream, ws.halo, mg.fine_clover_block_diagonal_);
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
  if (num_levels < 2 || !mixed_precision || mixed_levels == nullptr) {
    throw std::runtime_error(
        "run_multi_rhs requires a mixed-precision hierarchy with at least two "
        "levels (PYQCU_MG_COARSE_C64=1)");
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
  DeepBatchScratch<T> dw;
  dw.alloc(*this, Bmax, stream);
  if (fine_clover_block_diagonal_) {
    pack_clover_compact<T, T><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                                 stream>>>(
        clover_dslash_ee_inv.clover, ws.clover_compact_ee_inv,
        set_ptr->device_params);
    pack_clover_compact<T, T><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                                 stream>>>(
        clover_dslash_oo.clover, ws.clover_compact_oo,
        set_ptr->device_params);
    if (fine64_enabled) {
      pack_clover_compact<float, float>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
              fine64_ee_inv.clover, ws.f64_clover_compact_ee_inv,
              set_ptr->device_params);
      pack_clover_compact<float, float>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
              fine64_oo.clover, ws.f64_clover_compact_oo,
              set_ptr->device_params);
    }
    check_kernel_error<T>();
  }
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
            set_ptr, gauge,
            fine_clover_block_diagonal_ ? ws.clover_compact_ee_inv
                                        : clover_dslash_ee_inv.clover,
            fine_clover_block_diagonal_ ? ws.clover_compact_oo
                                        : clover_dslash_oo.clover,
            kappa2, fine_clover_block_diagonal_, ws.prec_corr, x, ws.ds0,
            ws.ds1, B, n, lat_xyzt, stream, ws.halo,
            fine_clover_block_diagonal_);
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
        apply_mg_prec_batch_impl<T>(*this, ws, dw, Zj, Vj, B);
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
            set_ptr, gauge,
            fine_clover_block_diagonal_ ? ws.clover_compact_ee_inv
                                        : clover_dslash_ee_inv.clover,
            fine_clover_block_diagonal_ ? ws.clover_compact_oo
                                        : clover_dslash_oo.clover,
            kappa2, fine_clover_block_diagonal_, w, Zj, ws.ds0, ws.ds1, B, n,
            lat_xyzt, stream, ws.halo, fine_clover_block_diagonal_);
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

namespace qcu {
namespace mrhs_detail {

template <typename T>
struct BistabcgBatchScratch {
  int n_rhs = 0;
  size_t n = 0;
  cudaStream_t stream = nullptr;
  int nblocks = 256;
  HaloWorkspace<T> halo;
  LatticeComplex<T> *x = nullptr;
  LatticeComplex<T> *r = nullptr;
  LatticeComplex<T> *r_tilde = nullptr;
  LatticeComplex<T> *p = nullptr;
  LatticeComplex<T> *v = nullptr;
  LatticeComplex<T> *s = nullptr;
  LatticeComplex<T> *t = nullptr;
  LatticeComplex<T> *ds0 = nullptr;
  LatticeComplex<T> *ds1 = nullptr;
  LatticeComplex<T> *coeff = nullptr;
  LatticeComplex<T> *host_coeff = nullptr;
  LatticeComplex<T> *compact0 = nullptr;
  LatticeComplex<T> *compact1 = nullptr;
  LatticeComplex<T> *partials0 = nullptr;
  LatticeComplex<T> *partials1 = nullptr;
  LatticeComplex<T> *result0 = nullptr;
  LatticeComplex<T> *result1 = nullptr;
  bool valid = false;

  void alloc(int nr, size_t vec_n, cudaStream_t st) {
    n_rhs = nr;
    n = vec_n;
    stream = st;
    const size_t total_bytes = static_cast<size_t>(nr) * vec_n *
                               sizeof(LatticeComplex<T>);
    cuda_alloc<T>(reinterpret_cast<void **>(&x), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&r), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&r_tilde), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&p), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&v), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&s), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&t), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&ds0), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&ds1), total_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&coeff),
                  3 * static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    checkCudaErrors(cudaMallocHost(
        reinterpret_cast<void **>(&host_coeff),
        3 * static_cast<size_t>(nr) * sizeof(LatticeComplex<T>)));
    const size_t dot_bytes =
        static_cast<size_t>(nr) * nblocks * sizeof(LatticeComplex<T>);
    // 36 complex/site compact Clover buffer = 3 * vec_n complex (vec_n = 12 * lat_xyzt).
    const size_t compact_bytes =
        3 * vec_n * sizeof(LatticeComplex<T>);
    cuda_alloc<T>(reinterpret_cast<void **>(&compact0), compact_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&compact1), compact_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&partials0), dot_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&partials1), dot_bytes);
    cuda_alloc<T>(reinterpret_cast<void **>(&result0),
                  static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    cuda_alloc<T>(reinterpret_cast<void **>(&result1),
                  static_cast<size_t>(nr) * sizeof(LatticeComplex<T>));
    valid = true;
  }

  template <typename P>
  static void free_one(P *&ptr) {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }

  void free() {
    if (stream != nullptr) cudaStreamSynchronize(stream);
    free_one(x); free_one(r); free_one(r_tilde); free_one(p); free_one(v);
    free_one(s); free_one(t); free_one(ds0); free_one(ds1);
    free_one(coeff);
    if (host_coeff != nullptr) {
      cudaFreeHost(host_coeff);
      host_coeff = nullptr;
    }
    free_one(compact0); free_one(compact1);
    free_one(partials0); free_one(partials1);
    free_one(result0); free_one(result1);
    halo.free();
    valid = false;
  }
  ~BistabcgBatchScratch() { free(); }
};

template <typename T>
void bistabcg_apply_m_batch(
    LatticeSet<T> *set, void *gauge, const void *clover_solved_inv,
    const void *clover_other_inv, T kappa2, bool block_diag,
    bool solved_even, LatticeComplex<T> *out, const LatticeComplex<T> *in,
    LatticeComplex<T> *ds0, LatticeComplex<T> *ds1, int n_rhs, int n_vec,
    int lat_xyzt, cudaStream_t stream, HaloWorkspace<T> &halo) {
  // M_solved = I - kappa^2 A_solved^{-1} D_{s,o} A_other^{-1} D_{o,s}.
  void *hop_s_to_o = solved_even ? set->device_params_odd_no_dag
                                 : set->device_params_even_no_dag;
  void *hop_o_to_s = solved_even ? set->device_params_even_no_dag
                                 : set->device_params_odd_no_dag;
  run_wilson_batch<T>(set, gauge, ds0, in, n_rhs, hop_s_to_o, stream, halo);
  if (block_diag) {
    clover_compact_give_batch<T>(clover_other_inv, ds0, ds0, n_rhs, n_vec,
                                 lat_xyzt, stream);
  } else {
    clover_give_batch<T>(clover_other_inv, ds0, ds0, n_rhs, n_vec, lat_xyzt,
                         false, stream);
  }
  run_wilson_batch<T>(set, gauge, ds1, ds0, n_rhs, hop_o_to_s, stream, halo);
  if (block_diag) {
    clover_compact_inv_subtract_batch<T>(
        clover_solved_inv, in, ds1, out, kappa2, n_rhs, n_vec, lat_xyzt,
        stream);
  } else {
    clover_give_batch<T>(clover_solved_inv, ds1, ds1, n_rhs, n_vec, lat_xyzt,
                         false, stream);
    const size_t total =
        static_cast<size_t>(n_rhs) * static_cast<size_t>(n_vec);
    int blocks = static_cast<int>((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
        out, in, ds1, LatticeComplex<T>(kappa2, static_cast<T>(0)), total);
    check_kernel_error<T>();
  }
}

template <typename T>
void bistabcg_prepare_rhs_batch(
    LatticeSet<T> *set, void *gauge, const void *clover_solved_inv,
    const void *clover_other_inv, T kappa, bool block_diag, bool solved_even,
    LatticeComplex<T> *rhs, const LatticeComplex<T> *be,
    const LatticeComplex<T> *bo, LatticeComplex<T> *ds0,
    LatticeComplex<T> *ds1, int n_rhs, int n_vec, int lat_xyzt,
    cudaStream_t stream, HaloWorkspace<T> &halo) {
  const LatticeComplex<T> *bs = solved_even ? be : bo;
  const LatticeComplex<T> *bother = solved_even ? bo : be;
  void *hop_o_to_s = solved_even ? set->device_params_even_no_dag
                                 : set->device_params_odd_no_dag;
  const size_t total = static_cast<size_t>(n_rhs) * static_cast<size_t>(n_vec);
  // rhs = A_solved^{-1} (b_solved + kappa * D_other->solved A_other^{-1} b_other)
  if (block_diag) {
    clover_compact_give_batch<T>(clover_other_inv, bother, ds0, n_rhs, n_vec,
                                 lat_xyzt, stream);
  } else {
    clover_give_batch<T>(clover_other_inv, bother, ds0, n_rhs, n_vec,
                         lat_xyzt, false, stream);
  }
  run_wilson_batch<T>(set, gauge, ds1, ds0, n_rhs, hop_o_to_s, stream, halo);
  checkCudaErrors(cudaMemcpyAsync(rhs, bs,
                                  total * sizeof(LatticeComplex<T>),
                                  cudaMemcpyDeviceToDevice, stream));
  int blocks = static_cast<int>((total + 255) / 256);
  if (blocks > 65535) blocks = 65535;
  mrhs_axpy_scalar_batch_kernel<T><<<blocks, 256, 0, stream>>>(
      rhs, ds1, LatticeComplex<T>(kappa, static_cast<T>(0)), total);
  check_kernel_error<T>();
  if (block_diag) {
    clover_compact_give_batch<T>(clover_solved_inv, rhs, rhs, n_rhs, n_vec,
                                 lat_xyzt, stream);
  } else {
    clover_give_batch<T>(clover_solved_inv, rhs, rhs, n_rhs, n_vec, lat_xyzt,
                         false, stream);
  }
}

template <typename T>
struct MixedBistabcgBatchWorkspace {
  LatticeSet<float> *set = nullptr;
  cudaStream_t own_stream = nullptr;
  cudaStream_t stream = nullptr;
  void *gauge = nullptr;
  void *clover_ee_inv = nullptr;
  void *clover_oo_inv = nullptr;
  LatticeComplex<float> *r = nullptr;
  LatticeComplex<float> *r_tilde = nullptr;
  LatticeComplex<float> *p = nullptr;
  LatticeComplex<float> *v = nullptr;
  LatticeComplex<float> *s = nullptr;
  LatticeComplex<float> *t = nullptr;
  LatticeComplex<float> *ds0 = nullptr;
  LatticeComplex<float> *ds1 = nullptr;
  LatticeComplex<float> *coeff = nullptr;
  LatticeComplex<float> *host_coeff = nullptr;
  LatticeComplex<float> *partials0 = nullptr;
  LatticeComplex<float> *partials1 = nullptr;
  LatticeComplex<float> *result0 = nullptr;
  LatticeComplex<float> *result1 = nullptr;
  HaloWorkspace<float> halo;
  int n_rhs = 0;
  size_t n = 0;
  bool valid = false;

  template <typename P>
  static void free_ptr(P *&ptr) {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
  }

  void release() {
    if (set != nullptr) {
      cudaDeviceSynchronize();
      if (own_stream != nullptr) set->stream = own_stream;
    }
    free_ptr(gauge);
    free_ptr(clover_ee_inv);
    free_ptr(clover_oo_inv);
    free_ptr(r);
    free_ptr(r_tilde);
    free_ptr(p);
    free_ptr(v);
    free_ptr(s);
    free_ptr(t);
    free_ptr(ds0);
    free_ptr(ds1);
    free_ptr(coeff);
    if (host_coeff != nullptr) {
      cudaFreeHost(host_coeff);
      host_coeff = nullptr;
    }
    free_ptr(partials0);
    free_ptr(partials1);
    free_ptr(result0);
    free_ptr(result1);
    halo.free();
    if (set != nullptr) {
      set->end();
      delete set;
      set = nullptr;
    }
    valid = false;
  }

  ~MixedBistabcgBatchWorkspace() { release(); }

  void alloc(LatticeSet<T> *src, void *gauge128, const void *ee_inv128,
             const void *oo_inv128, bool block_diag, int nr, size_t vec_n,
             int nblocks, cudaStream_t st) {
    n_rhs = nr;
    n = vec_n;
    stream = st;
    int params64[_HOP_PARAMS_SIZE_];
    for (int i = 0; i < _PARAMS_SIZE_; ++i)
      params64[i] = src->host_params[i];
    for (int i = _PARAMS_SIZE_; i < _HOP_PARAMS_SIZE_; ++i) params64[i] = 0;
    params64[_LAT_T_] *= 2;
    params64[_DATA_TYPE_] = _LAT_C64_;
    params64[_SET_PLAN_] = _SET_PLAN1_;
    float argv64[_ARGV_SIZE_];
    for (int i = 0; i < _ARGV_SIZE_; ++i)
      argv64[i] = static_cast<float>(src->host_argv[i]);
    set = new LatticeSet<float>();
    set->give(params64, argv64, src->set_ptrs_);
    set->init();
    checkCudaErrors(cudaStreamSynchronize(set->stream));
    own_stream = set->stream;
    set->stream = st;

    const size_t gauge_n =
        static_cast<size_t>(_LAT_PCCD_) * static_cast<size_t>(src->lat_4dim);
    const size_t clover_n =
        (block_diag ? static_cast<size_t>(_LAT_COMPACT_SCSC_)
                    : static_cast<size_t>(_LAT_SCSC_)) *
        static_cast<size_t>(src->lat_4dim);
    const size_t vec_bytes =
        static_cast<size_t>(nr) * vec_n * sizeof(LatticeComplex<float>);
    auto alloc_one = [&](void **ptr, size_t bytes) {
      checkCudaErrors(cudaMalloc(ptr, bytes));
    };
    alloc_one(&gauge, gauge_n * sizeof(LatticeComplex<float>));
    alloc_one(&clover_ee_inv, clover_n * sizeof(LatticeComplex<float>));
    alloc_one(&clover_oo_inv, clover_n * sizeof(LatticeComplex<float>));
    auto alloc_vec = [&](LatticeComplex<float> **ptr) {
      alloc_one(reinterpret_cast<void **>(ptr), vec_bytes);
    };
    alloc_vec(&r);
    alloc_vec(&r_tilde);
    alloc_vec(&p);
    alloc_vec(&v);
    alloc_vec(&s);
    alloc_vec(&t);
    alloc_vec(&ds0);
    alloc_vec(&ds1);
    alloc_one(reinterpret_cast<void **>(&coeff),
              3 * static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));
    checkCudaErrors(cudaMallocHost(
        reinterpret_cast<void **>(&host_coeff),
        3 * static_cast<size_t>(nr) * sizeof(LatticeComplex<float>)));
    const size_t dot_bytes =
        static_cast<size_t>(nr) * static_cast<size_t>(nblocks) *
        sizeof(LatticeComplex<float>);
    alloc_one(reinterpret_cast<void **>(&partials0), dot_bytes);
    alloc_one(reinterpret_cast<void **>(&partials1), dot_bytes);
    alloc_one(reinterpret_cast<void **>(&result0),
              static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));
    alloc_one(reinterpret_cast<void **>(&result1),
              static_cast<size_t>(nr) * sizeof(LatticeComplex<float>));

    auto launch_cast = [&](LatticeComplex<float> *dst, const void *src_ptr,
                           size_t count) {
      int blocks = static_cast<int>((count + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      if (blocks < 1) blocks = 1;
      mrhs_cast_batch_kernel<float, T><<<blocks, 256, 0, st>>>(
          dst, static_cast<const LatticeComplex<T> *>(src_ptr), count);
      check_kernel_error<T>();
    };
    launch_cast(static_cast<LatticeComplex<float> *>(gauge), gauge128, gauge_n);
    if (block_diag) {
      pack_clover_compact<float, T><<<src->gridDim, src->blockDim, 0, st>>>(
          static_cast<const LatticeComplex<T> *>(ee_inv128),
          static_cast<LatticeComplex<float> *>(clover_ee_inv),
          src->device_params);
      check_kernel_error<T>();
      pack_clover_compact<float, T><<<src->gridDim, src->blockDim, 0, st>>>(
          static_cast<const LatticeComplex<T> *>(oo_inv128),
          static_cast<LatticeComplex<float> *>(clover_oo_inv),
          src->device_params);
      check_kernel_error<T>();
    } else {
      launch_cast(static_cast<LatticeComplex<float> *>(clover_ee_inv),
                  ee_inv128, clover_n);
      launch_cast(static_cast<LatticeComplex<float> *>(clover_oo_inv),
                  oo_inv128, clover_n);
    }
    checkCudaErrors(cudaStreamSynchronize(st));
    valid = true;
  }
};

}  // namespace mrhs_detail

template <typename T>
void run_clover_bistabcg_multi_rhs(
    LatticeSet<T> *set_ptr, void *fermion_out_batch,
    const void *fermion_in_batch, void *gauge, void *clover_ee,
    void *clover_oo, void *clover_ee_inv, void *clover_oo_inv, int n_rhs,
    int rhs_tile, int *iterations_out, double *relative_out) {
  using namespace qcu::mrhs_detail;
  if (n_rhs <= 0 || iterations_out == nullptr || relative_out == nullptr)
    throw std::runtime_error("fused standalone BiCGStab: invalid arguments");
  if (set_ptr == nullptr || gauge == nullptr || clover_ee == nullptr ||
      clover_oo == nullptr || clover_ee_inv == nullptr ||
      clover_oo_inv == nullptr)
    throw std::runtime_error("fused standalone BiCGStab: null pointer");
  if (set_ptr->host_params[_MG_USE_INIT_GUESS_] != 0)
    throw std::runtime_error(
        "fused standalone BiCGStab supports cold-start solves only");
  const T atol = set_ptr->atol();
  const int max_iter = set_ptr->max_iter();
  if (max_iter <= 0)
    throw std::runtime_error("fused standalone BiCGStab: max_iter <= 0");

  const bool symmetric_env = []() {
    const char *env = std::getenv("PYQCU_CLOVER_BISTABCG_SYMMETRIC");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  const bool solver_single_rank =
      set_ptr->host_params[_GRID_X_] == 1 &&
      set_ptr->host_params[_GRID_Y_] == 1 &&
      set_ptr->host_params[_GRID_Z_] == 1 &&
      set_ptr->host_params[_GRID_T_] == 1;
  const char *even_env = std::getenv("PYQCU_CLOVER_BISTABCG_EVEN");
  const bool even_enabled =
      !(even_env != nullptr && even_env[0] == '0' && even_env[1] == '\0');
  bool even_pc = even_enabled && symmetric_env && !solver_single_rank;
  const bool mixed_env = []() {
    const char *env = std::getenv("PYQCU_CLOVER_BISTABCG_MIXED");
    return env != nullptr && env[0] != '\0' &&
           !(env[0] == '0' && env[1] == '\0');
  }();
  if (even_pc && even_env == nullptr && sizeof(T) == sizeof(double) &&
      !mixed_env && set_ptr->lat_4dim >= 600000) {
    even_pc = false;
  }
  if (std::getenv("PYQCU_BISTABCG_ODD_ONLY") != nullptr) even_pc = false;
  bool symmetric_pc = symmetric_env;
  if (symmetric_pc && clover_oo_inv == clover_ee_inv) symmetric_pc = false;
  if (!symmetric_pc)
    throw std::runtime_error(
        "fused standalone BiCGStab requires symmetric Schur preconditioning");
  if (mixed_env && sizeof(T) != sizeof(double))
    throw std::runtime_error(
        "fused standalone mixed BiCGStab requires complex128");
  if (set_ptr->host_params[_SET_PLAN_] != _SET_PLAN1_ &&
      set_ptr->host_params[_SET_PLAN_] != _SET_PLAN2_)
    throw std::runtime_error(
        "fused standalone BiCGStab requires plan 1 or 2");
  const bool solved_even = even_pc;
  const int n = set_ptr->lat_4dim_SC;
  const int lat_xyzt = set_ptr->host_params[_LAT_XYZT_];
  if (n != 12 * lat_xyzt)
    throw std::runtime_error(
        "fused standalone BiCGStab: compact vector size mismatch");
  const int tile = (rhs_tile > 0 && rhs_tile < n_rhs) ? rhs_tile : n_rhs;
  const int Bmax = std::min(tile, n_rhs);
  cudaStream_t stream = set_ptr->stream;
  const bool block_diag = clover_schur_matrices_block_diagonal<T>(
      clover_ee_inv, clover_oo, set_ptr);
  BistabcgBatchScratch<T> ws;
  ws.alloc(Bmax, static_cast<size_t>(n), stream);
  const void *compact_ee_inv = clover_ee_inv;
  const void *compact_oo_inv = clover_oo_inv;
  if (block_diag) {
    pack_clover_compact<T, T><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                                 stream>>>(
        clover_ee_inv, ws.compact0, set_ptr->device_params);
    check_kernel_error<T>();
    pack_clover_compact<T, T><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                                 stream>>>(
        clover_oo_inv, ws.compact1, set_ptr->device_params);
    check_kernel_error<T>();
    compact_ee_inv = ws.compact0;
    compact_oo_inv = ws.compact1;
  }
  MixedBistabcgBatchWorkspace<T> mixed_ws;
  const bool mixed_mode = mixed_env;
  if (mixed_mode) {
    mixed_ws.alloc(set_ptr, gauge, clover_ee_inv, clover_oo_inv, block_diag,
                   Bmax, static_cast<size_t>(n), ws.nblocks, stream);
  }
  LatticeComplex<T> *alpha_dev = ws.coeff;
  LatticeComplex<T> *omega_dev = ws.coeff + ws.n_rhs;
  LatticeComplex<T> *beta_dev = ws.coeff + 2 * ws.n_rhs;
  LatticeComplex<T> *host_alpha = ws.host_coeff;
  LatticeComplex<T> *host_omega = ws.host_coeff + ws.n_rhs;
  LatticeComplex<T> *host_beta = ws.host_coeff + 2 * ws.n_rhs;
  const bool bistabcg_dbg =
      std::getenv("PYQCU_MRHS_DEBUG") != nullptr;
  const int bistabcg_rank =
      set_ptr->host_params[_NODE_RANK_];
  auto upload_scalar_async =
      [&](LatticeComplex<T> *host, LatticeComplex<T> *dev,
          const std::vector<std::complex<T> > &vals, int count) {
        for (int i = 0; i < count; ++i)
          host[i] = LatticeComplex<T>(vals[i].real(), vals[i].imag());
        checkCudaErrors(cudaMemcpyAsync(
            dev, host, static_cast<size_t>(count) *
                           sizeof(LatticeComplex<T>),
            cudaMemcpyHostToDevice, stream));
      };
  const auto ptr_in = static_cast<const LatticeComplex<T> *>(fermion_in_batch);
  auto ptr_out = static_cast<LatticeComplex<T> *>(fermion_out_batch);
  const T kappa = set_ptr->kappa();
  const T kappa2 = kappa * kappa;
  const double roundoff_floor =
      static_cast<double>(std::numeric_limits<T>::epsilon()) * 4.0;
  const double tolerance =
      static_cast<double>(atol) > roundoff_floor ? static_cast<double>(atol)
                                                 : roundoff_floor;
  auto finite_c = [](const std::complex<T> &z) {
    return std::isfinite(static_cast<double>(z.real())) &&
           std::isfinite(static_cast<double>(z.imag()));
  };

  for (int tile_start = 0; tile_start < n_rhs; tile_start += tile) {
    const int B = std::min(tile, n_rhs - tile_start);
    const size_t elems = static_cast<size_t>(B) * static_cast<size_t>(n);
    const LatticeComplex<T> *be =
        ptr_in + static_cast<size_t>(tile_start) * static_cast<size_t>(n);
    const LatticeComplex<T> *bo =
        ptr_in + static_cast<size_t>(n_rhs) * static_cast<size_t>(n) +
        static_cast<size_t>(tile_start) * static_cast<size_t>(n);
    LatticeComplex<T> *oe =
        ptr_out + static_cast<size_t>(tile_start) * static_cast<size_t>(n);
    LatticeComplex<T> *oo =
        ptr_out + static_cast<size_t>(n_rhs) * static_cast<size_t>(n) +
        static_cast<size_t>(tile_start) * static_cast<size_t>(n);

    LatticeComplex<T> *x = ws.x;
    LatticeComplex<T> *r = ws.r;
    LatticeComplex<T> *r_tilde = ws.r_tilde;
    LatticeComplex<T> *p = ws.p;
    LatticeComplex<T> *v = ws.v;
    LatticeComplex<T> *s = ws.s;
    LatticeComplex<T> *t = ws.t;
    LatticeComplex<T> *ds0 = ws.ds0;
    LatticeComplex<T> *ds1 = ws.ds1;

    const void *solved_inv = solved_even ? compact_ee_inv : compact_oo_inv;
    const void *other_inv = solved_even ? compact_oo_inv : compact_ee_inv;

    checkCudaErrors(cudaMemsetAsync(x, 0, elems * sizeof(LatticeComplex<T>),
                                    stream));
    checkCudaErrors(cudaMemsetAsync(p, 0, elems * sizeof(LatticeComplex<T>),
                                    stream));
    checkCudaErrors(cudaMemsetAsync(v, 0, elems * sizeof(LatticeComplex<T>),
                                    stream));
    bistabcg_prepare_rhs_batch<T>(
        set_ptr, gauge, solved_inv, other_inv, kappa, block_diag, solved_even,
        r, be, bo, ds0, ds1, B, n, lat_xyzt, stream, ws.halo);
    checkCudaErrors(cudaMemcpyAsync(r_tilde, r,
                                    elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    std::vector<std::complex<T> > rhs_dot;
    batch_dot_host<T>(ws.partials0, ws.result0, r, r, n, B, ws.nblocks,
                      stream, rhs_dot);
    std::vector<double> stop_tol2(B, 0.0);
    std::vector<int> iterations(B, 0);
    std::vector<char> active(B, 1), converged(B, 0);
    bool any_initial = false;
    for (int b = 0; b < B; ++b) {
      const double rhs2 = static_cast<double>(rhs_dot[b].real());
      if (!std::isfinite(rhs2) || rhs2 < 0.0)
        throw std::runtime_error(
            "fused standalone BiCGStab: invalid initial residual norm");
      if (rhs2 == 0.0) {
        active[b] = 0;
        converged[b] = 1;
        iterations[b] = 0;
        continue;
      }
      stop_tol2[b] = tolerance * tolerance * rhs2;
      any_initial = true;
    }
    std::vector<std::complex<T> > rho_prev(B, std::complex<T>(1, 0));
    std::vector<std::complex<T> > alpha(B, std::complex<T>(1, 0));
    std::vector<std::complex<T> > omega(B, std::complex<T>(1, 0));
    std::vector<std::complex<T> > beta(B, std::complex<T>(0, 0));
    std::vector<std::complex<T> > alpha_up(B, std::complex<T>(0, 0));
    std::vector<std::complex<T> > omega_up(B, std::complex<T>(0, 0));

    if (any_initial) {
      if (mixed_mode) {
        LatticeComplex<float> *m_alpha_dev = mixed_ws.coeff;
        LatticeComplex<float> *m_omega_dev =
            mixed_ws.coeff + mixed_ws.n_rhs;
        LatticeComplex<float> *m_beta_dev =
            mixed_ws.coeff + 2 * mixed_ws.n_rhs;
        LatticeComplex<float> *m_host_alpha = mixed_ws.host_coeff;
        LatticeComplex<float> *m_host_omega =
            mixed_ws.host_coeff + mixed_ws.n_rhs;
        LatticeComplex<float> *m_host_beta =
            mixed_ws.host_coeff + 2 * mixed_ws.n_rhs;
        auto upload64 = [&](LatticeComplex<float> *host,
                            LatticeComplex<float> *dev,
                            const std::vector<std::complex<float>> &vals,
                            int count) {
          for (int i = 0; i < count; ++i)
            host[i] = LatticeComplex<float>(vals[i].real(), vals[i].imag());
          checkCudaErrors(cudaMemcpyAsync(
              dev, host,
              static_cast<size_t>(count) * sizeof(LatticeComplex<float>),
              cudaMemcpyHostToDevice, stream));
        };
        auto cast_to_64 = [&](LatticeComplex<float> *dst,
                              const LatticeComplex<T> *src_ptr,
                              size_t count) {
          int blocks = static_cast<int>((count + 255) / 256);
          if (blocks > 65535) blocks = 65535;
          if (blocks < 1) blocks = 1;
          mrhs_cast_batch_kernel<float, T><<<blocks, 256, 0, stream>>>(
              dst, src_ptr, count);
          check_kernel_error<T>();
        };
        auto finite_f = [](const std::complex<float> &z) {
          return std::isfinite(z.real()) && std::isfinite(z.imag());
        };
        const float kappa_f = mixed_ws.set->kappa();
        const float kappa2_f = kappa_f * kappa_f;
        const bool mixed_solved_even = solved_even;
        const void *m_solved_inv =
            mixed_solved_even ? mixed_ws.clover_ee_inv
                              : mixed_ws.clover_oo_inv;
        const void *m_other_inv =
            mixed_solved_even ? mixed_ws.clover_oo_inv
                              : mixed_ws.clover_ee_inv;
        int interval = 48;
        if (const char *env =
                std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_INTERVAL")) {
          const int val = std::atoi(env);
          if (val >= 2) interval = val;
        }
        double delta = 1.0e-5;
        if (const char *env =
                std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_DELTA")) {
          const double val = std::atof(env);
          if (val > 0.0 && val < 1.0) delta = val;
        }
        const double eps32 = static_cast<double>(
            std::numeric_limits<float>::epsilon());
        double trigger_factor = 1.0;
        if (const char *env =
                std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_TRIGGER")) {
          const double val = std::atof(env);
          if (val > 0.0) trigger_factor = val;
        }
        const double delta_norm2 = delta * delta;
        cast_to_64(mixed_ws.r, r, elems);
        cast_to_64(mixed_ws.r_tilde, r, elems);
        checkCudaErrors(cudaMemsetAsync(
            mixed_ws.p, 0, elems * sizeof(LatticeComplex<float>), stream));
        checkCudaErrors(cudaMemsetAsync(
            mixed_ws.v, 0, elems * sizeof(LatticeComplex<float>), stream));
        std::vector<std::complex<float>> rho_prev_s(
            B, std::complex<float>(1.0f, 0.0f));
        std::vector<std::complex<float>> alpha_s(
            B, std::complex<float>(1.0f, 0.0f));
        std::vector<std::complex<float>> omega_s(
            B, std::complex<float>(1.0f, 0.0f));
        std::vector<std::complex<float>> beta_s(
            B, std::complex<float>(0.0f, 0.0f));
        std::vector<std::complex<float>> alpha_up_s(
            B, std::complex<float>(0.0f, 0.0f));
        std::vector<std::complex<float>> omega_up_s(
            B, std::complex<float>(0.0f, 0.0f));
        std::vector<double> ref_norm2(B, 0.0);
        std::vector<double> last_reliable(B, 0.0);
        std::vector<int> stagnant(B, 0);
        for (int b = 0; b < B; ++b) {
          ref_norm2[b] = static_cast<double>(rhs_dot[b].real());
          last_reliable[b] = ref_norm2[b];
        }
        int total = 0;
        bool first_chunk = true;
        bool mixed_broken = false;
        (void)first_chunk;
        while (total < max_iter && !mixed_broken) {
          bool any_active = false;
          for (int b = 0; b < B; ++b)
            if (active[b]) any_active = true;
          if (!any_active) break;
          int chunk_iters = interval;
          if (chunk_iters > max_iter - total) chunk_iters = max_iter - total;
          checkCudaErrors(cudaMemcpyAsync(
              t, x, elems * sizeof(LatticeComplex<T>),
              cudaMemcpyDeviceToDevice, stream));
          bool chunk_finite = true;
          bool triggered = false;
          for (int inner = 0; inner < chunk_iters; ++inner) {
            ++total;
            std::vector<std::complex<float>> rho, norm2;
            batch_dot_two_host<float>(
                mixed_ws.partials0, mixed_ws.partials1, mixed_ws.result0,
                mixed_ws.result1, mixed_ws.r_tilde, mixed_ws.r, mixed_ws.r,
                mixed_ws.r, n, B, ws.nblocks, stream, rho, norm2);
            for (int b = 0; b < B; ++b) {
              if (!active[b]) {
                beta_s[b] = std::complex<float>(0.0f, 0.0f);
                omega_up_s[b] = std::complex<float>(0.0f, 0.0f);
                continue;
              }
              if (!finite_f(rho[b]) || !finite_f(norm2[b]) ||
                  !finite_f(rho_prev_s[b]) || !finite_f(alpha_s[b]) ||
                  !finite_f(omega_s[b]) ||
                  std::abs(omega_s[b]) <= 1.0e-30f ||
                  std::abs(rho_prev_s[b]) <= 1.0e-30f) {
                chunk_finite = false;
                break;
              }
              beta_s[b] = (rho[b] / rho_prev_s[b]) *
                          (alpha_s[b] / omega_s[b]);
              if (!finite_f(beta_s[b])) {
                chunk_finite = false;
                break;
              }
              rho_prev_s[b] = rho[b];
              omega_up_s[b] = omega_s[b];
            }
            if (!chunk_finite) break;
            upload64(m_host_beta, m_beta_dev, beta_s, B);
            upload64(m_host_omega, m_omega_dev, omega_up_s, B);
            dim3 mgrid(static_cast<unsigned int>((lat_xyzt + 255) / 256),
                       static_cast<unsigned int>(B));
            mrhs_bicgstab_p_batch_kernel<float><<<mgrid, 256, 0, stream>>>(
                mixed_ws.p, mixed_ws.r, mixed_ws.v, m_beta_dev,
                m_omega_dev, B, static_cast<long long>(n), lat_xyzt);
            check_kernel_error<T>();
            bistabcg_apply_m_batch<float>(
                mixed_ws.set, mixed_ws.gauge, m_solved_inv, m_other_inv,
                kappa2_f, block_diag, mixed_solved_even, mixed_ws.v,
                mixed_ws.p, mixed_ws.ds0, mixed_ws.ds1, B, n, lat_xyzt,
                stream, mixed_ws.halo);
            std::vector<std::complex<float>> rtv;
            batch_dot_host<float>(
                mixed_ws.partials0, mixed_ws.result0, mixed_ws.r_tilde,
                mixed_ws.v, n, B, ws.nblocks, stream, rtv);
            for (int b = 0; b < B; ++b) {
              if (!active[b]) {
                alpha_up_s[b] = std::complex<float>(0.0f, 0.0f);
                continue;
              }
              if (!finite_f(rtv[b]) || std::abs(rtv[b]) <= 1.0e-30f) {
                chunk_finite = false;
                break;
              }
              alpha_s[b] = rho[b] / rtv[b];
              if (!finite_f(alpha_s[b])) {
                chunk_finite = false;
                break;
              }
              alpha_up_s[b] = alpha_s[b];
            }
            if (!chunk_finite) break;
            upload64(m_host_alpha, m_alpha_dev, alpha_up_s, B);
            mrhs_bicgstab_s_batch_kernel<float><<<mgrid, 256, 0, stream>>>(
                mixed_ws.s, mixed_ws.r, mixed_ws.v, m_alpha_dev, B,
                static_cast<long long>(n), lat_xyzt);
            check_kernel_error<T>();
            bistabcg_apply_m_batch<float>(
                mixed_ws.set, mixed_ws.gauge, m_solved_inv, m_other_inv,
                kappa2_f, block_diag, mixed_solved_even, mixed_ws.t,
                mixed_ws.s, mixed_ws.ds0, mixed_ws.ds1, B, n, lat_xyzt,
                stream, mixed_ws.halo);
            std::vector<std::complex<float>> ts, tt;
            batch_dot_pair_host<float>(
                mixed_ws.partials0, mixed_ws.partials1, mixed_ws.result0,
                mixed_ws.result1, mixed_ws.t, mixed_ws.s, mixed_ws.t, n, B,
                ws.nblocks, stream, ts, tt, true);
            for (int b = 0; b < B; ++b) {
              if (!active[b]) {
                omega_up_s[b] = std::complex<float>(0.0f, 0.0f);
                continue;
              }
              if (!finite_f(ts[b]) || !finite_f(tt[b]) ||
                  std::abs(tt[b]) <= 1.0e-30f) {
                chunk_finite = false;
                break;
              }
              omega_s[b] = ts[b] / tt[b];
              if (!finite_f(omega_s[b])) {
                chunk_finite = false;
                break;
              }
              omega_up_s[b] = omega_s[b];
            }
            if (!chunk_finite) break;
            upload64(m_host_omega, m_omega_dev, omega_up_s, B);
            mrhs_bicgstab_rx_mixed_batch_kernel<T, float>
                <<<mgrid, 256, 0, stream>>>(
                    mixed_ws.r, x, mixed_ws.p, mixed_ws.s, mixed_ws.t,
                    m_alpha_dev, m_omega_dev, B,
                    static_cast<long long>(n), lat_xyzt);
            check_kernel_error<T>();
            for (int b = 0; b < B; ++b)
              if (active[b]) iterations[b] = total;
            if ((inner & 1) == 1 || inner == chunk_iters - 1) {
              std::vector<std::complex<float>> norm64;
              batch_dot_host<float>(
                  mixed_ws.partials0, mixed_ws.result0, mixed_ws.r,
                  mixed_ws.r, n, B, ws.nblocks, stream, norm64);
              bool trigger = false;
              for (int b = 0; b < B; ++b) {
                if (!active[b]) continue;
                if (!finite_f(norm64[b]) || norm64[b].real() < 0.0f) {
                  chunk_finite = false;
                  break;
                }
                const double n64 = static_cast<double>(norm64[b].real());
                double floor_norm2 = 16.0 * eps32 * eps32 * ref_norm2[b];
                double trigger_norm2 = stop_tol2[b] * trigger_factor;
                if (trigger_norm2 < floor_norm2)
                  trigger_norm2 = floor_norm2;
                if (n64 < trigger_norm2 ||
                    n64 < delta_norm2 * ref_norm2[b])
                  trigger = true;
              }
              if (!chunk_finite) break;
              if (trigger) {
                triggered = true;
                break;
              }
            }
          }
          (void)triggered;
          if (!chunk_finite) {
            checkCudaErrors(cudaMemcpyAsync(
                x, t, elems * sizeof(LatticeComplex<T>),
                cudaMemcpyDeviceToDevice, stream));
            mixed_broken = true;
            break;
          }
          bistabcg_apply_m_batch<T>(
              set_ptr, gauge, solved_inv, other_inv, kappa2, block_diag,
              solved_even, ws.p, x, ds0, ds1, B, n, lat_xyzt, stream,
              ws.halo);
          {
            int blocks = static_cast<int>((elems + 255) / 256);
            if (blocks > 65535) blocks = 65535;
            mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
                r, r_tilde, ws.p,
                LatticeComplex<T>(static_cast<T>(1), static_cast<T>(0)),
                elems);
            check_kernel_error<T>();
          }
          std::vector<std::complex<T>> true_norm;
          batch_dot_host<T>(ws.partials0, ws.result0, r, r, n, B,
                            ws.nblocks, stream, true_norm);
          bool true_finite = true;
          for (int b = 0; b < B; ++b) {
            if (!active[b]) continue;
            const double tn = static_cast<double>(true_norm[b].real());
            if (!std::isfinite(tn) || tn < 0.0) {
              true_finite = false;
              break;
            }
            if (tn < stop_tol2[b]) {
              active[b] = 0;
              converged[b] = 1;
              iterations[b] = total;
              continue;
            }
            if (tn > 0.9 * last_reliable[b])
              ++stagnant[b];
            else
              stagnant[b] = 0;
            last_reliable[b] = tn;
            ref_norm2[b] = tn;
          }
          if (!true_finite) {
            checkCudaErrors(cudaMemcpyAsync(
                x, t, elems * sizeof(LatticeComplex<T>),
                cudaMemcpyDeviceToDevice, stream));
            mixed_broken = true;
            break;
          }
          cast_to_64(mixed_ws.r, r, elems);
          first_chunk = false;
        }
        checkCudaErrors(cudaStreamSynchronize(stream));
      } else {
      for (int loop = 0; loop < max_iter; ++loop) {
        std::vector<std::complex<T> > rho, norm2;
        batch_dot_two_host<T>(ws.partials0, ws.partials1, ws.result0,
                              ws.result1, r_tilde, r, r, r, n, B,
                              ws.nblocks, stream, rho, norm2);
        if (bistabcg_dbg && bistabcg_rank == 0 && (loop % 250) == 0) {
          int nact = 0;
          for (int b = 0; b < B; ++b) nact += active[b] ? 1 : 0;
          std::fprintf(stderr,
                       "PYQCU_BISTABCG_MRHS_DEBUG rank=0 loop=%d B=%d "
                       "active=%d norm2_0=%.6e\n",
                       loop, B, nact,
                       static_cast<double>(norm2[0].real()));
          std::fflush(stderr);
        }
        bool any_active = false;
        for (int b = 0; b < B; ++b) {
          if (!active[b]) continue;
          const double n2 = static_cast<double>(norm2[b].real());
          if (!std::isfinite(n2) || n2 < 0.0)
            throw std::runtime_error(
                "fused standalone BiCGStab: non-finite residual norm");
          if (loop > 0 && n2 < stop_tol2[b]) {
            active[b] = 0;
            converged[b] = 1;
            iterations[b] = loop;
            continue;
          }
          any_active = true;
        }
        if (!any_active) break;
        for (int b = 0; b < B; ++b) {
          if (!active[b]) {
            beta[b] = std::complex<T>(0, 0);
            omega_up[b] = std::complex<T>(1, 0);
            continue;
          }
          if (!finite_c(rho[b]) || !finite_c(rho_prev[b]) ||
              !finite_c(alpha[b]) || !finite_c(omega[b]) ||
              std::abs(omega[b]) <= static_cast<T>(1e-300) ||
              std::abs(rho_prev[b]) <= static_cast<T>(1e-300))
            throw std::runtime_error(
                "fused standalone BiCGStab: scalar breakdown in beta");
          beta[b] = (rho[b] / rho_prev[b]) * (alpha[b] / omega[b]);
          if (!finite_c(beta[b]))
            throw std::runtime_error(
                "fused standalone BiCGStab: non-finite beta");
          rho_prev[b] = rho[b];
          omega_up[b] = omega[b];
        }
        upload_scalar_async(host_beta, beta_dev, beta, B);
        upload_scalar_async(host_omega, omega_dev, omega_up, B);
        {
          dim3 grid(static_cast<unsigned int>((lat_xyzt + 255) / 256),
                    static_cast<unsigned int>(B));
          mrhs_bicgstab_p_batch_kernel<T><<<grid, 256, 0, stream>>>(
              p, r, v, beta_dev, omega_dev, B, static_cast<long long>(n),
              lat_xyzt);
          check_kernel_error<T>();
        }
        bistabcg_apply_m_batch<T>(
            set_ptr, gauge, solved_inv, other_inv, kappa2, block_diag,
            solved_even, v, p, ds0, ds1, B, n, lat_xyzt, stream, ws.halo);
        std::vector<std::complex<T> > rtv;
        batch_dot_host<T>(ws.partials0, ws.result0, r_tilde, v, n, B,
                          ws.nblocks, stream, rtv);
        for (int b = 0; b < B; ++b) {
          if (!active[b]) {
            alpha_up[b] = std::complex<T>(0, 0);
            continue;
          }
          if (!finite_c(rtv[b]) ||
              std::abs(rtv[b]) <= static_cast<T>(1e-300)) {
            if (bistabcg_dbg) {
              std::vector<std::complex<T> > dbg_v, dbg_p, dbg_rt;
              batch_dot_host<T>(ws.partials0, ws.result0, v, v, n, B,
                                ws.nblocks, stream, dbg_v);
              batch_dot_host<T>(ws.partials0, ws.result0, p, p, n, B,
                                ws.nblocks, stream, dbg_p);
              batch_dot_host<T>(ws.partials0, ws.result0, r_tilde, r_tilde,
                                n, B, ws.nblocks, stream, dbg_rt);
              std::fprintf(stderr,
                           "PYQCU_BISTABCG_MRHS_DEBUG rank=%d loop=%d b=%d "
                           "rtv=(%.6e,%.6e) rho=(%.6e,%.6e) norm2=(%.6e,%.6e) "
                           "v2=(%.6e,%.6e) p2=(%.6e,%.6e) rt2=(%.6e,%.6e)\n",
                           bistabcg_rank, loop, b,
                           static_cast<double>(rtv[b].real()),
                           static_cast<double>(rtv[b].imag()),
                           static_cast<double>(rho[b].real()),
                           static_cast<double>(rho[b].imag()),
                           static_cast<double>(norm2[b].real()),
                           static_cast<double>(norm2[b].imag()),
                           static_cast<double>(dbg_v[b].real()),
                           static_cast<double>(dbg_v[b].imag()),
                           static_cast<double>(dbg_p[b].real()),
                           static_cast<double>(dbg_p[b].imag()),
                           static_cast<double>(dbg_rt[b].real()),
                           static_cast<double>(dbg_rt[b].imag()));
              std::fflush(stderr);
            }
            throw std::runtime_error(
                "fused standalone BiCGStab: scalar breakdown in alpha");
          }
          alpha[b] = rho[b] / rtv[b];
          if (!finite_c(alpha[b]))
            throw std::runtime_error(
                "fused standalone BiCGStab: non-finite alpha");
          alpha_up[b] = alpha[b];
        }
        upload_scalar_async(host_alpha, alpha_dev, alpha_up, B);
        {
          dim3 grid(static_cast<unsigned int>((lat_xyzt + 255) / 256),
                    static_cast<unsigned int>(B));
          mrhs_bicgstab_s_batch_kernel<T><<<grid, 256, 0, stream>>>(
              s, r, v, alpha_dev, B, static_cast<long long>(n), lat_xyzt);
          check_kernel_error<T>();
        }
        bistabcg_apply_m_batch<T>(
            set_ptr, gauge, solved_inv, other_inv, kappa2, block_diag,
            solved_even, t, s, ds0, ds1, B, n, lat_xyzt, stream, ws.halo);
        std::vector<std::complex<T> > ts, tt;
        batch_dot_pair_host<T>(ws.partials0, ws.partials1, ws.result0,
                               ws.result1, t, s, t, n, B, ws.nblocks, stream,
                               ts, tt, true);
        for (int b = 0; b < B; ++b) {
          if (!active[b]) {
            omega_up[b] = std::complex<T>(0, 0);
            continue;
          }
          if (!finite_c(ts[b]) || !finite_c(tt[b]) ||
              std::abs(tt[b]) <= static_cast<T>(1e-300))
            throw std::runtime_error(
                "fused standalone BiCGStab: scalar breakdown in omega");
          omega[b] = ts[b] / tt[b];
          if (!finite_c(omega[b]))
            throw std::runtime_error(
                "fused standalone BiCGStab: non-finite omega");
          omega_up[b] = omega[b];
        }
        upload_scalar_async(host_omega, omega_dev, omega_up, B);
        {
          dim3 grid(static_cast<unsigned int>((lat_xyzt + 255) / 256),
                    static_cast<unsigned int>(B));
          mrhs_bicgstab_rx_batch_kernel<T><<<grid, 256, 0, stream>>>(
              r, x, p, s, t, alpha_dev, omega_dev, B,
              static_cast<long long>(n), lat_xyzt);
          check_kernel_error<T>();
        }
        for (int b = 0; b < B; ++b) {
          if (active[b]) iterations[b] = loop + 1;
        }
      }
      }
    }
    // Reconstruct complement half and publish the planar output layout.
    void *hop_s_to_o = solved_even ? set_ptr->device_params_odd_no_dag
                                   : set_ptr->device_params_even_no_dag;
    const LatticeComplex<T> *bother = solved_even ? bo : be;
    run_wilson_batch<T>(set_ptr, gauge, ds1, x, B, hop_s_to_o, stream,
                        ws.halo);
    checkCudaErrors(cudaMemcpyAsync(ds0, bother,
                                    elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    {
      int blocks = static_cast<int>((elems + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      mrhs_axpy_scalar_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          ds0, ds1, LatticeComplex<T>(kappa, static_cast<T>(0)), elems);
      check_kernel_error<T>();
    }
    LatticeComplex<T> *out_solved = solved_even ? oe : oo;
    LatticeComplex<T> *out_other = solved_even ? oo : oe;
    if (block_diag) {
      clover_compact_give_batch<T>(other_inv, ds0, out_other, B, n, lat_xyzt,
                                   stream);
    } else {
      clover_give_batch<T>(other_inv, ds0, out_other, B, n, lat_xyzt, false,
                           stream);
    }
    checkCudaErrors(cudaMemcpyAsync(out_solved, x,
                                    elems * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));

    // Full-operator true residual for every RHS in the tile:
    //   even: A_ee x_e - kappa D_eo x_o; odd: A_oo x_o - kappa D_oe x_e.
    const LatticeComplex<T> *x_even = oe;
    const LatticeComplex<T> *x_odd = oo;
    run_wilson_batch<T>(set_ptr, gauge, ds0, x_odd, B,
                        set_ptr->device_params_even_no_dag, stream, ws.halo);
    clover_subtract_batch<T>(clover_ee, x_even, ds0, r, kappa, B, n,
                             lat_xyzt, block_diag, stream);
    run_wilson_batch<T>(set_ptr, gauge, ds1, x_even, B,
                        set_ptr->device_params_odd_no_dag, stream, ws.halo);
    clover_subtract_batch<T>(clover_oo, x_odd, ds1, p, kappa, B, n,
                             lat_xyzt, block_diag, stream);
    {
      int blocks = static_cast<int>((elems + 255) / 256);
      if (blocks > 65535) blocks = 65535;
      mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          s, be, r, LatticeComplex<T>(1, static_cast<T>(0)), elems);
      mrhs_axpy_diff_batch_kernel<T><<<blocks, 256, 0, stream>>>(
          v, bo, p, LatticeComplex<T>(1, static_cast<T>(0)), elems);
      check_kernel_error<T>();
    }
    std::vector<std::complex<T> > de, dodd, be_dot, bo_dot;
    batch_dot_host<T>(ws.partials0, ws.result0, s, s, n, B, ws.nblocks,
                      stream, de);
    batch_dot_host<T>(ws.partials0, ws.result0, v, v, n, B, ws.nblocks,
                      stream, dodd);
    batch_dot_host<T>(ws.partials0, ws.result0, be, be, n, B, ws.nblocks,
                      stream, be_dot);
    batch_dot_host<T>(ws.partials0, ws.result0, bo, bo, n, B, ws.nblocks,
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
        rel = (std::isfinite(res2) && res2 >= 0.0)
                  ? std::sqrt(res2) / std::sqrt(rhs2)
                  : std::numeric_limits<double>::infinity();
      } else if (rhs2 == 0.0 && res2 == 0.0) {
        rel = 0.0;
      } else {
        rel = std::numeric_limits<double>::infinity();
      }
      iterations_out[tile_start + b] = iterations[b];
      relative_out[tile_start + b] = rel;
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
  }
}

template void run_clover_bistabcg_multi_rhs<double>(
    LatticeSet<double> *, void *, const void *, void *, void *, void *, void *,
    void *, int, int, int *, double *);

}  // namespace qcu
