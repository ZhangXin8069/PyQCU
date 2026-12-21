#include "../include/qcu.h"
#pragma optimize(5)
namespace qcu {
// SPECIALIZATION-NOTE (cuBLAS bypass small-vector kernels, 2026-12-18):
// On AC9R/DCU the first cublasCreate per worker takes ~3.1 s (rocBLAS init),
// and the BiCGStab/MG inner loops make heavy use of copy/axpy/scal/dot. By
// default, `qcu_cublas_bypass_enabled()` (`PYQCU_NATIVE_CUBLAS=1` switches back
// to real cuBLAS) routes these _cublasCopy/_cublasAxpy/_cublasScal/_cublasDot
// entry points directly to the grid-stride kernels in this file:
//   * copy/axpy/scal are element-wise kernels supporting incx/incy (used by
//     tests/layout conversion);
//   * dot uses a block tree reduction + completion ticket (atomicInc only elects
//     the last block, no floating-point atomicAdd); the last block reduces
//     partials in fixed order. This is deterministic and has lower overhead than
//     a cuBLAS handle + API calls for small vectors.
// These bypass kernels are permitted only for numerically strictly equivalent
// BLAS1 operations; do not add any fused/approximate transformations here
// (algorithm optimizations such as Tensor cores belong in dedicated kernels).
// After changes, run an A/B with PYQCU_NATIVE_CUBLAS=1: true residual/solution
// should match the default path to rounding level.
template <typename T>
void device_save(void *d_array, const int size, const std::string &filename) {
  T *h_array;
  h_array = new T[size];
  cudaDeviceSynchronize();
  cudaMemcpy(h_array, d_array, size * sizeof(T), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
  std::ofstream outFile(filename, std::ios::binary);
  if (outFile.is_open()) {
    outFile.write(reinterpret_cast<char *>(h_array), size * sizeof(T));
    outFile.close();
    std::cout << "save to " << filename << std::endl;
  } else {
    std::cerr << "unable to save to " << filename << std::endl;
  }
  delete[] h_array;
}
template <typename T>
void host_save(void *h_array, const int size, const std::string &filename) {
  std::ofstream outFile(filename, std::ios::binary);
  if (outFile.is_open()) {
    outFile.write(reinterpret_cast<char *>(h_array), size * sizeof(T));
    outFile.close();
    std::cout << "save to " << filename << std::endl;
  } else {
    std::cerr << "unable to save to " << filename << std::endl;
  }
}
template <typename T>
void device_load(void *d_array, const int size, const std::string &filename) {
  T *h_array;
  h_array = new T[size];
  std::ifstream inFile(filename, std::ios::binary);
  if (inFile.is_open()) {
    inFile.read(reinterpret_cast<char *>(h_array), size * sizeof(T));
    inFile.close();
    std::cout << "load from " << filename << std::endl;
  } else {
    std::cerr << "unable to load from " << filename << std::endl;
  }
  cudaDeviceSynchronize();
  cudaMemcpy(d_array, h_array, size * sizeof(T), cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();
  delete[] h_array;
}
template <typename T>
void host_load(void *h_array, const int size, const std::string &filename) {
  std::ifstream inFile(filename, std::ios::binary);
  if (inFile.is_open()) {
    inFile.read(reinterpret_cast<char *>(h_array), size * sizeof(T));
    inFile.close();
    std::cout << "load from " << filename << std::endl;
  } else {
    std::cerr << "unable to load from " << filename << std::endl;
  }
}
template <typename T>
__global__ void qcu_bypass_copy_kernel(T *y, const T *x, int n, int incx,
                                       int incy) {
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n;
       i += stride)
    y[static_cast<std::size_t>(i) * incy] =
        x[static_cast<std::size_t>(i) * incx];
}
template <typename T>
__global__ void qcu_bypass_axpy_kernel(LatticeComplex<T> *y,
                                       const LatticeComplex<T> *x, int n,
                                       int incx, int incy,
                                       LatticeComplex<T> alpha) {
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n;
       i += stride) {
    const std::size_t xi = static_cast<std::size_t>(i) * incx;
    const std::size_t yi = static_cast<std::size_t>(i) * incy;
    y[yi] = y[yi] + alpha * x[xi];
  }
}
template <typename T>
__global__ void qcu_bypass_scal_kernel(LatticeComplex<T> *x, int n, int incx,
                                       LatticeComplex<T> alpha) {
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n;
       i += stride) {
    const std::size_t xi = static_cast<std::size_t>(i) * incx;
    x[xi] = alpha * x[xi];
  }
}
template <typename T, int block_size>
__global__ void qcu_bypass_dot_kernel(const LatticeComplex<T> *left,
                                      const LatticeComplex<T> *right, int n,
                                      int block_count,
                                      LatticeComplex<T> *partials,
                                      LatticeComplex<T> *result,
                                      unsigned int *completion_counter) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared[block_size];
  __shared__ int is_last_block;
  const int block = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int stride = block_count * block_size;
  LatticeComplex<T> sum((T)0, (T)0);
  for (int i = block * block_size + thread; i < n; i += stride)
    sum += left[i].conj() * right[i];
  shared[thread].x = sum.real();
  shared[thread].y = sum.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared[thread].x += shared[thread + width].x;
      shared[thread].y += shared[thread + width].y;
    }
    __syncthreads();
  }
  if (thread == 0) {
    partials[block] = LatticeComplex<T>(shared[0].x, shared[0].y);
    __threadfence();
    const unsigned int ticket = atomicInc(
        completion_counter, static_cast<unsigned int>(block_count - 1));
    is_last_block = ticket == static_cast<unsigned int>(block_count - 1);
  }
  __syncthreads();
  if (!is_last_block) return;
  sum = LatticeComplex<T>((T)0, (T)0);
  for (int i = thread; i < block_count; i += block_size) sum += partials[i];
  shared[thread].x = sum.real();
  shared[thread].y = sum.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared[thread].x += shared[thread + width].x;
      shared[thread].y += shared[thread + width].y;
    }
    __syncthreads();
  }
  if (thread == 0) *result = LatticeComplex<T>(shared[0].x, shared[0].y);
}
// Fused pair-dot kernel: computes <left0, right0> and <left1, right1> in
// one launch while preserving the exact per-dot reduction tree and block
// count of qcu_bypass_dot_kernel.  The two solver calls share one vector:
// (a, b) with (b, b) for rho/norm2 and (a, b) with (a, a) for ts/tt; the
// matching pointer patterns avoid reading the shared operand twice.  Any
// other pointer combination falls back to two independent loops.
template <typename T, int block_size>
__global__ void qcu_bypass_dot_pair_kernel(
    const LatticeComplex<T> *left0, const LatticeComplex<T> *right0,
    const LatticeComplex<T> *left1, const LatticeComplex<T> *right1, int n,
    int block_count, LatticeComplex<T> *partials0,
    LatticeComplex<T> *partials1, LatticeComplex<T> *result0,
    LatticeComplex<T> *result1, unsigned int *completion_counter) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[block_size];
  __shared__ complex_data shared1[block_size];
  __shared__ int is_last_block;
  const int block = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int stride = block_count * block_size;
  LatticeComplex<T> sum0((T)0, (T)0);
  LatticeComplex<T> sum1((T)0, (T)0);
  if (left1 == right0 && right1 == right0) {
    // rho = conj(r_tilde) * r, norm2 = conj(r) * r (right0 == left1 == right1)
    for (int i = block * block_size + thread; i < n; i += stride) {
      const LatticeComplex<T> b = right0[i];
      sum0 += left0[i].conj() * b;
      sum1 += b.conj() * b;
    }
  } else if (left0 == left1 && right1 == left0) {
    // tmp0 = conj(t) * s, tmp1 = conj(t) * t (left0 == left1 == right1)
    for (int i = block * block_size + thread; i < n; i += stride) {
      const LatticeComplex<T> a = left0[i];
      sum0 += a.conj() * right0[i];
      sum1 += a.conj() * a;
    }
  } else {
    for (int i = block * block_size + thread; i < n; i += stride) {
      sum0 += left0[i].conj() * right0[i];
      sum1 += left1[i].conj() * right1[i];
    }
  }
  shared0[thread].x = sum0.real();
  shared0[thread].y = sum0.imag();
  shared1[thread].x = sum1.real();
  shared1[thread].y = sum1.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared0[thread].x += shared0[thread + width].x;
      shared0[thread].y += shared0[thread + width].y;
      shared1[thread].x += shared1[thread + width].x;
      shared1[thread].y += shared1[thread + width].y;
    }
    __syncthreads();
  }
  if (thread == 0) {
    partials0[block] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    partials1[block] = LatticeComplex<T>(shared1[0].x, shared1[0].y);
    __threadfence();
    const unsigned int ticket = atomicInc(
        completion_counter, static_cast<unsigned int>(block_count - 1));
    is_last_block = ticket == static_cast<unsigned int>(block_count - 1);
  }
  __syncthreads();
  if (!is_last_block) return;
  sum0 = LatticeComplex<T>((T)0, (T)0);
  sum1 = LatticeComplex<T>((T)0, (T)0);
  for (int i = thread; i < block_count; i += block_size) {
    sum0 += partials0[i];
    sum1 += partials1[i];
  }
  shared0[thread].x = sum0.real();
  shared0[thread].y = sum0.imag();
  shared1[thread].x = sum1.real();
  shared1[thread].y = sum1.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared0[thread].x += shared0[thread + width].x;
      shared0[thread].y += shared0[thread + width].y;
      shared1[thread].x += shared1[thread + width].x;
      shared1[thread].y += shared1[thread + width].y;
    }
    __syncthreads();
  }
  if (thread == 0) {
    *result0 = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    *result1 = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}
inline int qcu_bypass_blocks(int n) {
  if (n <= 0) return 1;
  int blocks = (n + 256 * 8 - 1) / (256 * 8);
  if (blocks > 1024) blocks = 1024;
  if (blocks < 1) blocks = 1;
  return blocks;
}
inline void qcu_bypass_limits(int n, int &grid, int &block) {
  block = 256;
  long long need = (static_cast<long long>(n) + block - 1) / block;
  if (need < 1) need = 1;
  if (need > 65535) need = 65535;
  grid = static_cast<int>(need);
}
template <>
cublasStatus_t _cublasCopy<double>(cublasHandle_t handle, int n,
                                   const double *x, int incx, double *y,
                                   int incy) {
  if (!qcu_cublas_bypass_enabled())
    return cublasDcopy(handle, n, x, incx, y, incy);
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  int grid, block;
  qcu_bypass_limits(n, grid, block);
  qcu_bypass_copy_kernel<double><<<grid, block, 0, h->stream>>>(y, x, n, incx,
                                                                 incy);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasCopy<float>(cublasHandle_t handle, int n, const float *x,
                                  int incx, float *y, int incy) {
  if (!qcu_cublas_bypass_enabled())
    return cublasScopy(handle, n, x, incx, y, incy);
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  int grid, block;
  qcu_bypass_limits(n, grid, block);
  qcu_bypass_copy_kernel<float><<<grid, block, 0, h->stream>>>(y, x, n, incx,
                                                                incy);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasAxpy<double>(cublasHandle_t handle, int n,
                                   const void *alpha, const void *x, int incx,
                                   void *y, int incy) {
  if (!qcu_cublas_bypass_enabled())
    return cublasAxpyEx(handle, n, alpha, CUDA_C_64F, x, CUDA_C_64F, incx, y,
                        CUDA_C_64F, incy, CUDA_C_64F);
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  int grid, block;
  qcu_bypass_limits(n, grid, block);
  const LatticeComplex<double> a =
      *static_cast<const LatticeComplex<double> *>(alpha);
  qcu_bypass_axpy_kernel<double><<<grid, block, 0, h->stream>>>(
      static_cast<LatticeComplex<double> *>(y),
      static_cast<const LatticeComplex<double> *>(x), n, incx, incy, a);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasAxpy<float>(cublasHandle_t handle, int n,
                                  const void *alpha, const void *x, int incx,
                                  void *y, int incy) {
  if (!qcu_cublas_bypass_enabled())
    return cublasAxpyEx(handle, n, alpha, CUDA_C_32F, x, CUDA_C_32F, incx, y,
                        CUDA_C_32F, incy, CUDA_C_32F);
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  int grid, block;
  qcu_bypass_limits(n, grid, block);
  const LatticeComplex<float> a =
      *static_cast<const LatticeComplex<float> *>(alpha);
  qcu_bypass_axpy_kernel<float><<<grid, block, 0, h->stream>>>(
      static_cast<LatticeComplex<float> *>(y),
      static_cast<const LatticeComplex<float> *>(x), n, incx, incy, a);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasDot<double>(cublasHandle_t handle, int n, const void *x,
                                  int incx, const void *y, int incy,
                                  void *result) {
  if (!qcu_cublas_bypass_enabled())
    return cublasDotcEx(handle, n, x, CUDA_C_64F, incx, y, CUDA_C_64F, incy,
                        result, CUDA_C_64F, CUDA_C_64F);
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  LatticeComplex<double> *dev_result =
      static_cast<LatticeComplex<double> *>(result);
  const bool host_result =
      h->pointer_mode == static_cast<int>(CUBLAS_POINTER_MODE_HOST);
  if (host_result) dev_result = static_cast<LatticeComplex<double> *>(h->scalar);
  if (n <= 0) {
    LatticeComplex<double> zero(0.0, 0.0);
    if (host_result)
      *static_cast<LatticeComplex<double> *>(result) = zero;
    else
      cudaMemsetAsync(result, 0, sizeof(zero), h->stream);
    return CUBLAS_STATUS_SUCCESS;
  }
  const int blocks = qcu_bypass_blocks(n);
  qcu_bypass_dot_kernel<double, 256><<<blocks, 256, 0, h->stream>>>(
      static_cast<const LatticeComplex<double> *>(x),
      static_cast<const LatticeComplex<double> *>(y), n, blocks,
      static_cast<LatticeComplex<double> *>(h->partials), dev_result,
      h->counter);
  if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (host_result) {
    cudaMemcpyAsync(result, h->scalar, sizeof(LatticeComplex<double>),
                    cudaMemcpyDeviceToHost, h->stream);
    cudaStreamSynchronize(h->stream);
  }
  return CUBLAS_STATUS_SUCCESS;
}
template <>
cublasStatus_t _cublasDot<float>(cublasHandle_t handle, int n, const void *x,
                                 int incx, const void *y, int incy,
                                 void *result) {
  if (!qcu_cublas_bypass_enabled())
    return cublasDotcEx(handle, n, x, CUDA_C_32F, incx, y, CUDA_C_32F, incy,
                        result, CUDA_C_32F, CUDA_C_32F);
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  LatticeComplex<float> *dev_result =
      static_cast<LatticeComplex<float> *>(result);
  const bool host_result =
      h->pointer_mode == static_cast<int>(CUBLAS_POINTER_MODE_HOST);
  if (host_result) dev_result = static_cast<LatticeComplex<float> *>(h->scalar);
  if (n <= 0) {
    LatticeComplex<float> zero(0.0f, 0.0f);
    if (host_result)
      *static_cast<LatticeComplex<float> *>(result) = zero;
    else
      cudaMemsetAsync(result, 0, sizeof(zero), h->stream);
    return CUBLAS_STATUS_SUCCESS;
  }
  const int blocks = qcu_bypass_blocks(n);
  qcu_bypass_dot_kernel<float, 256><<<blocks, 256, 0, h->stream>>>(
      static_cast<const LatticeComplex<float> *>(x),
      static_cast<const LatticeComplex<float> *>(y), n, blocks,
      static_cast<LatticeComplex<float> *>(h->partials), dev_result,
      h->counter);
  if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
  if (host_result) {
    cudaMemcpyAsync(result, h->scalar, sizeof(LatticeComplex<float>),
                    cudaMemcpyDeviceToHost, h->stream);
    cudaStreamSynchronize(h->stream);
  }
  return CUBLAS_STATUS_SUCCESS;
}
template <>
cublasStatus_t _cublasDotPair<double>(cublasHandle_t handle, int n,
                                      const void *left0, const void *right0,
                                      const void *left1, const void *right1,
                                      void *result0, void *result1) {
  if (!qcu_cublas_bypass_enabled()) {
    cublasStatus_t s =
        _cublasDot<double>(handle, n, left0, 1, right0, 1, result0);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    return _cublasDot<double>(handle, n, left1, 1, right1, 1, result1);
  }
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  const bool host_result =
      h->pointer_mode == static_cast<int>(CUBLAS_POINTER_MODE_HOST);
  if (host_result || n <= 0) {
    cublasStatus_t s =
        _cublasDot<double>(handle, n, left0, 1, right0, 1, result0);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    return _cublasDot<double>(handle, n, left1, 1, right1, 1, result1);
  }
  const int blocks = qcu_bypass_blocks(n);
  auto *partials0 = static_cast<LatticeComplex<double> *>(h->partials);
  auto *partials1 = partials0 + 1024;
  qcu_bypass_dot_pair_kernel<double, 256><<<blocks, 256, 0, h->stream>>>(
      static_cast<const LatticeComplex<double> *>(left0),
      static_cast<const LatticeComplex<double> *>(right0),
      static_cast<const LatticeComplex<double> *>(left1),
      static_cast<const LatticeComplex<double> *>(right1), n, blocks,
      partials0, partials1, static_cast<LatticeComplex<double> *>(result0),
      static_cast<LatticeComplex<double> *>(result1), h->counter);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasDotPair<float>(cublasHandle_t handle, int n,
                                     const void *left0, const void *right0,
                                     const void *left1, const void *right1,
                                     void *result0, void *result1) {
  if (!qcu_cublas_bypass_enabled()) {
    cublasStatus_t s =
        _cublasDot<float>(handle, n, left0, 1, right0, 1, result0);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    return _cublasDot<float>(handle, n, left1, 1, right1, 1, result1);
  }
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  const bool host_result =
      h->pointer_mode == static_cast<int>(CUBLAS_POINTER_MODE_HOST);
  if (host_result || n <= 0) {
    cublasStatus_t s =
        _cublasDot<float>(handle, n, left0, 1, right0, 1, result0);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    return _cublasDot<float>(handle, n, left1, 1, right1, 1, result1);
  }
  const int blocks = qcu_bypass_blocks(n);
  auto *partials0 = static_cast<LatticeComplex<float> *>(h->partials);
  auto *partials1 = partials0 + 1024;
  qcu_bypass_dot_pair_kernel<float, 256><<<blocks, 256, 0, h->stream>>>(
      static_cast<const LatticeComplex<float> *>(left0),
      static_cast<const LatticeComplex<float> *>(right0),
      static_cast<const LatticeComplex<float> *>(left1),
      static_cast<const LatticeComplex<float> *>(right1), n, blocks,
      partials0, partials1, static_cast<LatticeComplex<float> *>(result0),
      static_cast<LatticeComplex<float> *>(result1), h->counter);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasScal<float>(cublasHandle_t handle, int n,
                                  const void *alpha, void *x, int incx) {
  if (!qcu_cublas_bypass_enabled())
    return cublasCscal(handle, n, (const cuComplex *)alpha, (cuComplex *)x,
                       incx);
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  int grid, block;
  qcu_bypass_limits(n, grid, block);
  const LatticeComplex<float> a =
      *static_cast<const LatticeComplex<float> *>(alpha);
  qcu_bypass_scal_kernel<float><<<grid, block, 0, h->stream>>>(
      static_cast<LatticeComplex<float> *>(x), n, incx, a);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <>
cublasStatus_t _cublasScal<double>(cublasHandle_t handle, int n,
                                   const void *alpha, void *x, int incx) {
  if (!qcu_cublas_bypass_enabled())
    return cublasZscal(handle, n, (const cuDoubleComplex *)alpha,
                       (cuDoubleComplex *)x, incx);
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto *h = reinterpret_cast<QcuBypassCublasHandle *>(handle);
  int grid, block;
  qcu_bypass_limits(n, grid, block);
  const LatticeComplex<double> a =
      *static_cast<const LatticeComplex<double> *>(alpha);
  qcu_bypass_scal_kernel<double><<<grid, block, 0, h->stream>>>(
      static_cast<LatticeComplex<double> *>(x), n, incx, a);
  return cudaGetLastError() == cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                           : CUBLAS_STATUS_EXECUTION_FAILED;
}
template <typename T>
__global__ void give_copy_vals(void *device_dest, void *device_src) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *dest = static_cast<LatticeComplex<T> *>(device_dest);
  LatticeComplex<T> *src = static_cast<LatticeComplex<T> *>(device_src);
  for (int i = 0; i < _LAT_SC_; ++i) {
    dest[idx * _LAT_SC_ + i]._data.x = src[idx * _LAT_SC_ + i]._data.x;
    dest[idx * _LAT_SC_ + i]._data.y = src[idx * _LAT_SC_ + i]._data.y;
  }
}
template <typename T>
__global__ void give_random_vals(void *device_random_vals, unsigned long seed) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *random_vals =
      static_cast<LatticeComplex<T> *>(device_random_vals);
  curandState state_real, state_imag;
  curand_init(seed, idx, 0, &state_real);
  curand_init(seed, idx, 1, &state_imag);
  for (int i = 0; i < _LAT_SC_; ++i) {
    random_vals[idx * _LAT_SC_ + i]._data.x = curand_uniform(&state_real);
    random_vals[idx * _LAT_SC_ + i]._data.y = curand_uniform(&state_imag);
  }
}
template <typename T>
__global__ void give_custom_vals(void *device_custom_vals, T real, T imag) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *custom_vals =
      static_cast<LatticeComplex<T> *>(device_custom_vals);
  for (int i = 0; i < _LAT_SC_; ++i) {
    custom_vals[idx * _LAT_SC_ + i]._data.x = real;
    custom_vals[idx * _LAT_SC_ + i]._data.y = imag;
  }
}
template <typename T>
__global__ void give_1zero(void *device_vals, const int vals_index) {
  LatticeComplex<T> *origin_vals =
      static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> _(0.0, 0.0);
  origin_vals[vals_index] = _;
}
template <typename T>
__global__ void give_1one(void *device_vals, const int vals_index) {
  LatticeComplex<T> *origin_vals =
      static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> _(1.0, 0.0);
  origin_vals[vals_index] = _;
}
template <typename T>
__global__ void give_1custom(void *device_vals, const int vals_index, T real,
                             T imag) {
  LatticeComplex<T> *origin_vals =
      static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> _(real, imag);
  origin_vals[vals_index] = _;
}
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template void device_save<double>(void *d_array, const int size,
                                  const std::string &filename);
template void host_save<double>(void *h_array, const int size,
                                const std::string &filename);
template void device_load<double>(void *d_array, const int size,
                                  const std::string &filename);
template void host_load<double>(void *h_array, const int size,
                                const std::string &filename);
template __global__ void give_copy_vals<double>(void *device_dest,
                                                void *device_src);
template __global__ void give_random_vals<double>(void *device_random_vals,
                                                  unsigned long seed);
template __global__ void give_custom_vals<double>(void *device_custom_vals,
                                                  double real, double imag);
template __global__ void give_1zero<double>(void *device_vals,
                                            const int vals_index);
template __global__ void give_1one<double>(void *device_vals,
                                           const int vals_index);
template __global__ void give_1custom<double>(void *device_vals,
                                              const int vals_index, double real,
                                              double imag);
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template void device_save<float>(void *d_array, const int size,
                                 const std::string &filename);
template void host_save<float>(void *h_array, const int size,
                               const std::string &filename);
template void device_load<float>(void *d_array, const int size,
                                 const std::string &filename);
template void host_load<float>(void *h_array, const int size,
                               const std::string &filename);
template __global__ void give_copy_vals<float>(void *device_dest,
                                               void *device_src);
template __global__ void give_random_vals<float>(void *device_random_vals,
                                                 unsigned long seed);
template __global__ void give_custom_vals<float>(void *device_custom_vals,
                                                 float real, float imag);
template __global__ void give_1zero<float>(void *device_vals,
                                           const int vals_index);
template __global__ void give_1one<float>(void *device_vals,
                                          const int vals_index);
template __global__ void give_1custom<float>(void *device_vals,
                                             const int vals_index, float real,
                                             float imag);
} // namespace qcu