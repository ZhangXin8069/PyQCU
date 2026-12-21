#ifndef _LATTICE_CUDA_H
#define _LATTICE_CUDA_H
#include "./include.h"
#include <cstddef>
#include <cstdlib>
namespace qcu {
// Native bypass for rocBLAS/cuBLAS handles (default on; setting
// PYQCU_NATIVE_CUBLAS to any value, conventionally 1, opts back into cuBLAS —
// the predicate is getenv(...) == nullptr, not value == "1").  The first
// cublasCreate in each worker costs ~3.1 s on AC9R (rocBLAS init); these
// helpers replace the handle with a small stream/scratch holder used by the
// native kernels in lattice_cuda.cu.
struct QcuBypassCublasHandle {
  cudaStream_t stream;
  int pointer_mode;
  void *partials;
  void *scalar;
  unsigned int *counter;
};
inline bool qcu_cublas_bypass_enabled() {
  static const bool enabled = std::getenv("PYQCU_NATIVE_CUBLAS") == nullptr;
  return enabled;
}
inline cublasHandle_t qcu_cublas_create_bypass(cudaStream_t stream) {
  QcuBypassCublasHandle *h = new QcuBypassCublasHandle();
  h->stream = stream;
  h->pointer_mode = static_cast<int>(CUBLAS_POINTER_MODE_DEVICE);
  // Two 1024-entry complex<double> partial arrays support the fused
  // paired dot reduction as well as the single-dot kernel.
  const size_t partial_bytes = 2 * 1024 * sizeof(double) * 2;
  const size_t total_bytes = partial_bytes + 32;
  cudaMalloc(&h->partials, total_bytes);
  h->scalar =
      static_cast<unsigned char *>(h->partials) + partial_bytes;
  h->counter = reinterpret_cast<unsigned int *>(
      static_cast<unsigned char *>(h->partials) + partial_bytes + 16);
  cudaMemset(h->counter, 0, sizeof(unsigned int));
  return reinterpret_cast<cublasHandle_t>(h);
}
inline void qcu_cublas_destroy_bypass(cublasHandle_t handle) {
  if (handle == nullptr) return;
  QcuBypassCublasHandle *h =
      reinterpret_cast<QcuBypassCublasHandle *>(handle);
  if (h->partials != nullptr) cudaFree(h->partials);
  delete h;
}
inline cublasStatus_t qcu_cublas_get_pointer_mode(
    cublasHandle_t handle, cublasPointerMode_t *mode) {
  if (!qcu_cublas_bypass_enabled())
    return cublasGetPointerMode(handle, mode);
  *mode = static_cast<cublasPointerMode_t>(
      reinterpret_cast<QcuBypassCublasHandle *>(handle)->pointer_mode);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t qcu_cublas_set_pointer_mode(
    cublasHandle_t handle, cublasPointerMode_t mode) {
  if (!qcu_cublas_bypass_enabled())
    return cublasSetPointerMode(handle, mode);
  reinterpret_cast<QcuBypassCublasHandle *>(handle)->pointer_mode =
      static_cast<int>(mode);
  return CUBLAS_STATUS_SUCCESS;
}
template <typename T>
void device_save(void *d_array, const int size, const std::string &filename);
template <typename T>
void host_save(void *h_array, const int size, const std::string &filename);
template <typename T>
void device_load(void *d_array, const int size, const std::string &filename);
template <typename T>
void host_load(void *h_array, const int size, const std::string &filename);
template <typename T>
cublasStatus_t _cublasCopy(cublasHandle_t handle, int n, const T *x, int incx,
                           T *y, int incy);
template <typename T>
cublasStatus_t _cublasAxpy(cublasHandle_t handle, int n, const void *alpha,
                           const void *x, int incx, void *y, int incy);
template <typename T>
cublasStatus_t _cublasDot(cublasHandle_t handle, int n, const void *x, int incx,
                          const void *y, int incy, void *result);
template <typename T>
cublasStatus_t _cublasDotPair(cublasHandle_t handle, int n,
                              const void *left0, const void *right0,
                              const void *left1, const void *right1,
                              void *result0, void *result1);
template <typename T>
cublasStatus_t _cublasScal(cublasHandle_t handle, int n, const void *alpha,
                           void *x, int incx);
template <typename T>
__global__ void give_copy_vals(void *device_dest, void *device_src);
template <typename T>
__global__ void give_random_vals(void *device_random_vals, unsigned long seed);
template <typename T>
__global__ void give_custom_vals(void *device_custom_vals, T real, T imag);
template <typename T>
__global__ void give_1zero(void *device_vals, const int vals_index);
template <typename T>
__global__ void give_1one(void *device_vals, const int vals_index);
template <typename T>
__global__ void give_1custom(void *device_vals, const int vals_index, T real,
                             T imag);
} // namespace qcu
#endif