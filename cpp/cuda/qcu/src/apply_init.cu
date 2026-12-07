#include "../include/qcu.h"
#include "../python/pyqcu.h"
#pragma optimize(5)
using namespace qcu;
void applyInitQcu(long long _set_ptrs, long long _params, long long _argv) {
  cudaDeviceSynchronize();
  void *set_ptrs = (void *)_set_ptrs;
  void *argv = (void *)_argv;
  void *params = (void *)_params;
  int set_index = static_cast<int *>(params)[_SET_INDEX_];
  int data_type = static_cast<int *>(params)[_DATA_TYPE_];
  // Never write a LatticeSet pointer outside the ordinary scratch slots:
  // slots >= 30 are the coarse/strict protocol, and slot 100 is the
  // boundary-phase mask (a raw pointer there is read as a phase word).
  if (set_index < 0 || set_index >= _SET_PTRS_COARSE_BASE_) {
    printf("applyInitQcu: set index %d outside ordinary slots [0,%d)\n",
           set_index, _SET_PTRS_COARSE_BASE_);
    return;
  }
  if (data_type == _LAT_C64_) {
    // init for lattice_set
    LatticeSet<float> *set_ptr = new LatticeSet<float>();
    static_cast<long long *>(set_ptrs)[set_index] = (long long)set_ptr;
    try {
      set_ptr->give(params, argv, static_cast<const long long *>(set_ptrs));
      if (set_ptr->host_params[_VERBOSE_]) {
        printf("set_ptr:%p\n", set_ptr);
        printf("set_ptrs:%p\n", set_ptrs);
        printf("long long set_ptr:%lld\n", (long long)set_ptr);
        auto start = std::chrono::high_resolution_clock::now();
        set_ptr->init();
        set_ptr->_print();
        auto end = std::chrono::high_resolution_clock::now();
        auto duration =
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                .count();
        cudaError_t err = cudaGetLastError();
        checkCudaErrors(err);
        printf("lattice set init total time:%.9lf "
               "sec\n",
               double(duration) / 1e9);
      } else {
        set_ptr->init();
      }
    } catch (...) {
      static_cast<long long *>(set_ptrs)[set_index] = 0;
      delete set_ptr;
      throw;
    }
  } else if (data_type == _LAT_C128_) {
    // init for lattice_set
    LatticeSet<double> *set_ptr = new LatticeSet<double>();
    static_cast<long long *>(set_ptrs)[set_index] = (long long)set_ptr;
    try {
      set_ptr->give(params, argv, static_cast<const long long *>(set_ptrs));
      if (set_ptr->host_params[_VERBOSE_]) {
        printf("set_ptr:%p\n", set_ptr);
        printf("set_ptrs:%p\n", set_ptrs);
        printf("long long set_ptr:%lld\n", (long long)set_ptr);
        auto start = std::chrono::high_resolution_clock::now();
        set_ptr->init();
        set_ptr->_print();
        auto end = std::chrono::high_resolution_clock::now();
        auto duration =
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
                .count();
        cudaError_t err = cudaGetLastError();
        checkCudaErrors(err);
        printf("lattice set init total time:%.9lf "
               "sec\n",
               double(duration) / 1e9);
      } else {
        set_ptr->init();
      }
    } catch (...) {
      static_cast<long long *>(set_ptrs)[set_index] = 0;
      delete set_ptr;
      throw;
    }
  } else {
    printf("data_type error\n");
  }
  cudaDeviceSynchronize();
}
