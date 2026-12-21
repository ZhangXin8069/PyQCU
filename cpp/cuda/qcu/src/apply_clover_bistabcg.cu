#include "../include/qcu.h"
#include "../include/lattice_clover_mrhs_standalone.h"
#include "../python/pyqcu.h"
#include <cstdio>
#include <cstdlib>
#pragma optimize(5)
using namespace qcu;
// ALGORITHM-NOTE (C API entry, 2026-12-18):
// Public entry `applyCloverBistabCgQcu` (params plan 1/2, Clover standalone)
// forwards the C pointers to LatticeCloverBistabCg<T>::init/run/end:
//   init() builds the Schur/preconditioning assets (block-diagonal probe,
//   symmetric/even-even preconditioner selection, optional compact Clover and
//   mixed c64 mirror), run() executes the BiCGStab solve and reconstructs the
//   full solution when if_input==1, end() releases the persistent workspace.
// The `data_type` params slot chooses the float/double instantiation; any
// unsupported type silently prints "data_type error" and returns without
// writing a solution — callers must check status/last_iterations.
// `getCloverBistabCgIterationsQcu` reads set_ptr->last_iterations; do not
// confuse it with MG FGMRES iterations.  See lattice_clover_bistabcg.h header
// for the algorithm/preconditioner variants and fail-closed alias guard.
void applyCloverBistabCgQcu(long long _fermion_out, long long _fermion_in,
                            long long _gauge, long long _clover_ee,
                            long long _clover_oo, long long _clover_ee_inv,
                            long long _clover_oo_inv, long long _set_ptrs,
                            long long _params) {
  if (std::getenv("QCU_DEBUG_BISTABCG") != nullptr) {
    printf("QCU_BISTABCG rank=%d stage=wrapper_start\n",
           static_cast<int *>((void *)_params)[_NODE_RANK_]);
    fflush(stdout);
  }
  cudaDeviceSynchronize();
  void *fermion_out = (void *)_fermion_out;
  void *fermion_in = (void *)_fermion_in;
  void *gauge = (void *)_gauge;
  void *clover_ee = (void *)_clover_ee;
  void *clover_oo = (void *)_clover_oo;
  void *clover_ee_inv = (void *)_clover_ee_inv;
  void *clover_oo_inv = (void *)_clover_oo_inv;
  void *set_ptrs = (void *)_set_ptrs;
  void *params = (void *)_params;
  int set_index = static_cast<int *>(params)[_SET_INDEX_];
  int data_type = static_cast<int *>(params)[_DATA_TYPE_];
  if (data_type == _LAT_C64_) {
    LatticeSet<float> *set_ptr =
        static_cast<LatticeSet<float> *>((void *)(static_cast<long long *>(
            set_ptrs)[set_index])); // define for apply_clover_bistabcg
    LatticeCloverBistabCg<float> _bistabcg;
    _bistabcg.give(set_ptr);
    _bistabcg.init(fermion_out, fermion_in, gauge, clover_ee, clover_oo,
                   clover_ee_inv, clover_oo_inv);
    if (set_ptr->host_params[_VERBOSE_]) {
      printf("long long fermion_out:%lld\n", (long long)fermion_out);
      printf("long long fermion_in:%lld\n", (long long)fermion_in);
      printf("long long gauge:%lld\n", (long long)gauge);
      printf("long long clover_ee:%lld\n", (long long)clover_ee);
      printf("long long clover_oo:%lld\n", (long long)clover_oo);
      printf("long long clover_ee_inv:%lld\n", (long long)clover_ee_inv);
      printf("long long clover_oo_inv:%lld\n", (long long)clover_oo_inv);
      printf("long long set_ptrs:%lld\n", (long long)set_ptrs);
      printf("long long params:%lld\n", (long long)params);
      _bistabcg.run_test();
    } else {
      _bistabcg.run();
    }
    _bistabcg.end();
  } else if (data_type == _LAT_C128_) {
    LatticeSet<double> *set_ptr =
        static_cast<LatticeSet<double> *>((void *)(static_cast<long long *>(
            set_ptrs)[set_index])); // define for apply_clover_bistabcg
    LatticeCloverBistabCg<double> _bistabcg;
    _bistabcg.give(set_ptr);
    _bistabcg.init(fermion_out, fermion_in, gauge, clover_ee, clover_oo,
                   clover_ee_inv, clover_oo_inv);
    if (set_ptr->host_params[_VERBOSE_]) {
      printf("long long fermion_out:%lld\n", (long long)fermion_out);
      printf("long long fermion_in:%lld\n", (long long)fermion_in);
      printf("long long gauge:%lld\n", (long long)gauge);
      printf("long long clover_ee:%lld\n", (long long)clover_ee);
      printf("long long clover_oo:%lld\n", (long long)clover_oo);
      printf("long long clover_ee_inv:%lld\n", (long long)clover_ee_inv);
      printf("long long clover_oo_inv:%lld\n", (long long)clover_oo_inv);
      printf("long long set_ptrs:%lld\n", (long long)set_ptrs);
      printf("long long params:%lld\n", (long long)params);
      _bistabcg.run_test();
    } else {
      _bistabcg.run();
    }
    _bistabcg.end();
  } else {
    printf("data_type error\n");
  }
  cudaDeviceSynchronize();
}

// Fused multi-RHS standalone Clover BiCGStab (c128 cold-start, symmetric
// even-even or odd-Schur preconditioning).  Input/output batch layout is the
// planar compact [parity0 block][parity1 block] used by
// applyCloverMultigridMultiRhsQcu; per-RHS iteration counts and full-operator
// relative residuals are written to the caller-provided host arrays.
int applyCloverBistabCgMultiRhsQcu(
    long long _fermion_out_batch, long long _fermion_in_batch,
    long long _iterations_out, long long _relative_out, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params,
    int n_rhs, int rhs_tile) {
  void *params = reinterpret_cast<void *>(_params);
  void *set_ptrs = reinterpret_cast<void *>(_set_ptrs);
  const int set_index = static_cast<int *>(params)[_SET_INDEX_];
  const int data_type = static_cast<int *>(params)[_DATA_TYPE_];
  if (set_index < 0 || set_index >= _SET_PTRS_COARSE_BASE_) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::BISTABCG_MRHS: invalid set_index %d\n",
                 set_index);
    return 2;
  }
  long long *table = static_cast<long long *>(set_ptrs);
  if (table[set_index] == 0) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::BISTABCG_MRHS: uninitialized slot %d\n",
                 set_index);
    return 2;
  }
  if (data_type != _LAT_C128_) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::BISTABCG_MRHS: fused batch path requires c128\n");
    return 3;
  }
  try {
    LatticeSet<double> *set_ptr =
        static_cast<LatticeSet<double> *>(reinterpret_cast<void *>(table[set_index]));
    qcu::run_clover_bistabcg_multi_rhs<double>(
        set_ptr, reinterpret_cast<void *>(_fermion_out_batch),
        reinterpret_cast<const void *>(_fermion_in_batch),
        reinterpret_cast<void *>(_gauge),
        reinterpret_cast<void *>(_clover_ee),
        reinterpret_cast<void *>(_clover_oo),
        reinterpret_cast<void *>(_clover_ee_inv),
        reinterpret_cast<void *>(_clover_oo_inv), n_rhs, rhs_tile,
        reinterpret_cast<int *>(_iterations_out),
        reinterpret_cast<double *>(_relative_out));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "PYQCU::SOLVER::BISTABCG_MRHS: %s\n", error.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "PYQCU::SOLVER::BISTABCG_MRHS: unknown failure\n");
    return 1;
  }
  return 0;
}

int getCloverBistabCgIterationsQcu(long long _set_ptrs, long long _params) {
  int set_index = static_cast<int *>((void *)_params)[_SET_INDEX_];
  int data_type = static_cast<int *>((void *)_params)[_DATA_TYPE_];
  long long *table = static_cast<long long *>((void *)_set_ptrs);
  // A getter may be called after applyEndQcu (slot zeroed) or with a protocol
  // slot selected; both would dereference a non-LatticeSet pointer.
  if (set_index < 0 || set_index >= _SET_PTRS_COARSE_BASE_) return -1;
  if (table[set_index] == 0) return -1;
  if (data_type == _LAT_C64_)
    return static_cast<LatticeSet<float> *>((void *)table[set_index])
        ->last_iterations;
  if (data_type == _LAT_C128_)
    return static_cast<LatticeSet<double> *>((void *)table[set_index])
        ->last_iterations;
  return -1;
}
