#include "../include/qcu.h"
#include "../python/pyqcu.h"
#pragma optimize(5)
using namespace qcu;

// Staged Laplacian execution (2026-12-07).  The multi-rank Laplacian used to
// fault in laplacian_x_send even though every read address was inside the
// caller's tensor: the kernels on the per-dimension non-blocking streams could
// not read the caller's torch-pool tensors (HSA reported a kernel VMFault at a
// legal, already-written address).  Copying gauge/src into plain cudaMalloc
// buffers on the main stream first is exact (verified: 2-rank matvec relative
// error 9.5e-16, 2-rank eigen residual 5.7e-15) and fixes the fault.  On by
// default; PYQCU_LAPLACIAN_STAGING=0 restores the direct path.
template <typename T>
static void run_laplacian_staged(LatticeSet<T> *set_ptr,
                                 LatticeLaplacian<T> &laplacian, void *out,
                                 void *in, void *gauge) {
  const int sites = set_ptr->host_params[_LAT_XYZT_];
  const size_t field_bytes = (size_t)3 * sites * sizeof(LatticeComplex<T>);
  const size_t gauge_bytes = (size_t)27 * sites * sizeof(LatticeComplex<T>);
  void *src_stage = nullptr;
  void *out_stage = nullptr;
  void *gauge_stage = nullptr;
  checkCudaErrors(cudaMalloc(&src_stage, field_bytes));
  checkCudaErrors(cudaMalloc(&out_stage, field_bytes));
  checkCudaErrors(cudaMalloc(&gauge_stage, gauge_bytes));
  checkCudaErrors(cudaMemcpyAsync(src_stage, in, field_bytes,
                                  cudaMemcpyDeviceToDevice, set_ptr->stream));
  checkCudaErrors(cudaMemcpyAsync(gauge_stage, gauge, gauge_bytes,
                                  cudaMemcpyDeviceToDevice, set_ptr->stream));
  checkCudaErrors(cudaMemsetAsync(out_stage, 0, field_bytes, set_ptr->stream));
  checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  laplacian.run(out_stage, src_stage, gauge_stage);
  checkCudaErrors(cudaMemcpyAsync(out, out_stage, field_bytes,
                                  cudaMemcpyDeviceToDevice, set_ptr->stream));
  checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  checkCudaErrors(cudaFree(src_stage));
  checkCudaErrors(cudaFree(out_stage));
  checkCudaErrors(cudaFree(gauge_stage));
}

void applyLaplacianQcu(long long _laplacian_out, long long _laplacian_in,
                       long long _gauge, long long _set_ptrs,
                       long long _params) {
  cudaDeviceSynchronize();
  void *laplacian_out = (void *)_laplacian_out;
  void *laplacian_in = (void *)_laplacian_in;
  void *gauge = (void *)_gauge;
  void *set_ptrs = (void *)_set_ptrs;
  void *params = (void *)_params;
  int set_index = static_cast<int *>(params)[_SET_INDEX_];
  int data_type = static_cast<int *>(params)[_DATA_TYPE_];
  // Staging is ON by default: on the AC9R DCU build the Laplacian kernels
  // launched on the per-dimension non-blocking streams fault when they read
  // the caller's torch-pool tensors directly (measured: legal addresses,
  // kernel VMFault; see skills/pyqcu-cpp-qcu).  Copying the caller tensors
  // into plain cudaMalloc buffers on the main stream first is exact and
  // cheap relative to the halo exchange.  PYQCU_LAPLACIAN_STAGING=0 opts out.
  static const bool lap_staging = []() {
    const char *value = std::getenv("PYQCU_LAPLACIAN_STAGING");
    return value == nullptr || std::atoi(value) != 0;
  }();
  if (data_type == _LAT_C64_) {
    LatticeSet<float> *set_ptr =
        static_cast<LatticeSet<float> *>((void *)(static_cast<long long *>(
            set_ptrs)[set_index])); // define for apply_laplacian
    LatticeLaplacian<float> _laplacian;
    _laplacian.give(set_ptr);
    if (lap_staging) {
      run_laplacian_staged<float>(set_ptr, _laplacian, laplacian_out,
                                  laplacian_in, gauge);
    } else if (set_ptr->host_params[_VERBOSE_]) {
      _laplacian.run_test(laplacian_out, laplacian_in, gauge);
    } else {
      _laplacian.run(laplacian_out, laplacian_in, gauge);
    }
  } else if (data_type == _LAT_C128_) {
    LatticeSet<double> *set_ptr =
        static_cast<LatticeSet<double> *>((void *)(static_cast<long long *>(
            set_ptrs)[set_index])); // define for apply_laplacian
    LatticeLaplacian<double> _laplacian;
    _laplacian.give(set_ptr);
    if (lap_staging) {
      run_laplacian_staged<double>(set_ptr, _laplacian, laplacian_out,
                                   laplacian_in, gauge);
    } else if (set_ptr->host_params[_VERBOSE_]) {
      _laplacian.run_test(laplacian_out, laplacian_in, gauge);
    } else {
      _laplacian.run(laplacian_out, laplacian_in, gauge);
    }
  } else {
    printf("data_type error\n");
  }
  cudaDeviceSynchronize();
}