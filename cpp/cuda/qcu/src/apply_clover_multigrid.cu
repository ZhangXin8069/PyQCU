#include "../include/qcu.h"
#include "../include/lattice_clover_multigrid.h"
#include "../python/pyqcu.h"
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#pragma optimize(5)
using namespace qcu;

// ALGORITHM-NOTE (C API entry + persistent preconditioner, 2026-12-18):
// `applyCloverMultigridQcu` is the whole-solve Legacy-MG entry: it looks up
// the LatticeSet handle `set_ptrs[set_index]`, builds LatticeCloverMultigrid<T>,
// wires the per-transition coarse assets from
//   set_ptrs[_SET_PTRS_COARSE_BASE_ + 4*fl + {0:lonv,1:hnn,2:hdg,3:sit}]
//   and optional left null basis set_ptrs[_SET_PTRS_COARSE_LEFT_BASE_ + fl],
// then calls run() (outer mode dispatch: FGMRES by default) and end().
// Coarse levels without supplied pointers are validated in run()/init ->
// fail-closed before kernel launch.  The `coarse`/`strict` pointers are read
// via the params/set_ptrs ABI, never from Python object addresses.
// The P2 entries below keep a persistent LatticeCloverMultigrid alive across
// calls (block-Krylov preconditioner: init once with full fields, then
// repeated `applyCloverMultigridPreconditionerQcu` one-V-cycle calls whose
// buffers are ODD-HALF Schur vectors of lat_4dim_SC complex numbers — NOT
// parity-doubled full fields).  They are CUDA-only sanctioned extensions and
// keyed by (set_ptrs address, set_index); duplicate init replaces/frees the
// old object under a mutex, `end` erases it.  Wrong buffer convention here
// corrupts the Krylov basis silently.

// P2 (2026-12-12): persistent Legacy/mixed multigrid preconditioner for the
// block-Krylov path.  applyCloverMultigridQcu builds a LatticeCloverMultigrid
// per solve; a block Krylov needs "apply ONE V-cycle" many times on the same
// hierarchy, so these entries keep the object alive between calls, keyed by
// (set_ptrs address, set_index).  Reported through the pyqcu.test ABI gate as
// sanctioned CUDA-only entry points (the KUPL backend has no such path yet).
template <typename T>
static void warn_legacy_multigrid_depth(LatticeSet<T> *set_ptr);

namespace {
struct MgPrecondEntry {
  void *object = nullptr;
  int data_type = 0;
};
std::mutex g_mg_precond_mutex;
std::unordered_map<long long, MgPrecondEntry> g_mg_precond;

inline long long mg_precond_key(long long set_ptrs, int set_index) {
  return set_ptrs * 131 + static_cast<long long>(set_index);
}
}  // namespace

template <typename T>
static int mg_precond_init_typed(void *_fermion_out, void *_fermion_in,
                                 void *_gauge, void *_clover_ee,
                                 void *_clover_oo, void *_clover_ee_inv,
                                 void *_clover_oo_inv, void *_set_ptrs,
                                 void *_params, long long key) {
  long long *sp = static_cast<long long *>(_set_ptrs);
  int *params = static_cast<int *>(_params);
  LatticeSet<T> *set_ptr =
      reinterpret_cast<LatticeSet<T> *>(sp[params[_SET_INDEX_]]);
  auto *mg = new LatticeCloverMultigrid<T>();
  mg->give(set_ptr);
  set_ptr->host_params[_MG_USE_INIT_GUESS_] = params[_MG_USE_INIT_GUESS_];
  mg->init(_fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo,
           _clover_ee_inv, _clover_oo_inv);
  const int num_levels = set_ptr->host_params[_MG_NUM_LEVEL_];
  warn_legacy_multigrid_depth(set_ptr);
  for (int fl = 0; fl < num_levels - 1; ++fl) {
    const int base = _SET_PTRS_COARSE_BASE_ + 4 * fl;
    void *nv = reinterpret_cast<void *>(sp[base + 0]);
    void *hnn = reinterpret_cast<void *>(sp[base + 1]);
    void *hdg = reinterpret_cast<void *>(sp[base + 2]);
    void *sit = reinterpret_cast<void *>(sp[base + 3]);
    void *nv_left =
        reinterpret_cast<void *>(sp[_SET_PTRS_COARSE_LEFT_BASE_ + fl]);
    if (nv && hnn && hdg && sit) {
      mg->set_coarse_ops(fl, nv, hnn, hdg, sit, nv_left);
    }
  }
  std::lock_guard<std::mutex> lock(g_mg_precond_mutex);
  auto &entry = g_mg_precond[key];
  if (entry.object != nullptr) {
    if (entry.data_type == _LAT_C64_) {
      static_cast<LatticeCloverMultigrid<float> *>(entry.object)->end();
      delete static_cast<LatticeCloverMultigrid<float> *>(entry.object);
    } else {
      static_cast<LatticeCloverMultigrid<double> *>(entry.object)->end();
      delete static_cast<LatticeCloverMultigrid<double> *>(entry.object);
    }
  }
  entry.object = mg;
  entry.data_type = std::is_same<T, float>::value ? _LAT_C64_ : _LAT_C128_;
  return 0;
}

int applyCloverMultigridPreconditionerInitQcu(
    long long _fermion_out, long long _fermion_in, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params) {
  const int data_type = static_cast<int *>(reinterpret_cast<void *>(_params))
                            [_DATA_TYPE_];
  const long long key_real =
      mg_precond_key(_set_ptrs, static_cast<int *>(reinterpret_cast<void *>(
                                      _params))[_SET_INDEX_]);
  try {
    if (data_type == _LAT_C64_) {
      return mg_precond_init_typed<float>(
          reinterpret_cast<void *>(_fermion_out),
          reinterpret_cast<void *>(_fermion_in),
          reinterpret_cast<void *>(_gauge),
          reinterpret_cast<void *>(_clover_ee),
          reinterpret_cast<void *>(_clover_oo),
          reinterpret_cast<void *>(_clover_ee_inv),
          reinterpret_cast<void *>(_clover_oo_inv),
          reinterpret_cast<void *>(_set_ptrs),
          reinterpret_cast<void *>(_params), key_real);
    }
    if (data_type == _LAT_C128_) {
      return mg_precond_init_typed<double>(
          reinterpret_cast<void *>(_fermion_out),
          reinterpret_cast<void *>(_fermion_in),
          reinterpret_cast<void *>(_gauge),
          reinterpret_cast<void *>(_clover_ee),
          reinterpret_cast<void *>(_clover_oo),
          reinterpret_cast<void *>(_clover_ee_inv),
          reinterpret_cast<void *>(_clover_oo_inv),
          reinterpret_cast<void *>(_set_ptrs),
          reinterpret_cast<void *>(_params), key_real);
    }
    throw std::invalid_argument(
        "Clover Multigrid preconditioner supports complex64/complex128");
  } catch (const std::exception &error) {
    std::fprintf(stderr, "PYQCU::SOLVER::MG_PRECOND_INIT: %s\n",
                 error.what());
    return 1;
  }
}

// One V-cycle of the persistent hierarchy.  Unlike applyCloverMultigridQcu,
// the buffers here are ODD-HALF Schur vectors of lat_4dim_SC complex numbers
// (the same convention as the internal apply_mg_prec(Z, V) calls), not
// parity-doubled full fields: a block Krylov stores its basis as [B, 12, odd]
// and passes one column per call.  Only the init entry takes full fields.
int applyCloverMultigridPreconditionerQcu(long long _fermion_out,
                                          long long _fermion_in,
                                          long long _set_ptrs,
                                          long long _params) {
  void *out = reinterpret_cast<void *>(_fermion_out);
  void *in = reinterpret_cast<void *>(_fermion_in);
  const int set_index = static_cast<int *>(reinterpret_cast<void *>(_params))
                            [_SET_INDEX_];
  const long long key = mg_precond_key(_set_ptrs, set_index);
  std::lock_guard<std::mutex> lock(g_mg_precond_mutex);
  auto it = g_mg_precond.find(key);
  if (it == g_mg_precond.end() || it->second.object == nullptr) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::MG_PRECOND: no preconditioner for slot %d\n",
                 set_index);
    return 2;
  }
  if (it->second.data_type == _LAT_C64_) {
    auto *mg = static_cast<LatticeCloverMultigrid<float> *>(
        it->second.object);
    if (mg->mixed_precision) {
      mg->apply_mg_prec_mixed(out, in);
    } else {
      mg->apply_mg_prec(out, in);
    }
  } else {
    auto *mg = static_cast<LatticeCloverMultigrid<double> *>(
        it->second.object);
    if (mg->mixed_precision) {
      mg->apply_mg_prec_mixed(out, in);
    } else {
      mg->apply_mg_prec(out, in);
    }
  }
  return 0;
}

// Rebind one right-hand side to an already initialized hierarchy so the
// persistent Legacy-MG object can solve a group without re-running init/end.
// All fields of LatticeCloverMultigrid are public (struct); per-RHS state and
// profiling counters are reset explicitly here.
template <typename T>
static void mg_rebind_rhs(LatticeCloverMultigrid<T> *mg, void *fo, void *fi) {
  auto *set_ptr = mg->set_ptr;
  mg->fermion_out_eo = fo;
  mg->fermion_in_eo = fi;
  mg->b_e = fi;
  mg->b_o = static_cast<LatticeComplex<T> *>(fi) + set_ptr->lat_4dim_SC;
  mg->x_o = static_cast<LatticeComplex<T> *>(fo) + set_ptr->lat_4dim_SC;
  if (mg->num_levels > 0) {
    mg->levels[0].x = mg->x_o;
    mg->levels[0].rhs = mg->b__o;
  }
  for (int i = 1; i < mg->num_levels; ++i) {
    mg->levels[i].has_solution = false;
    mg->levels[i].r0_ref = (T)0;
  }
  if (mg->mixed_precision && mg->mixed_levels != nullptr) {
    if (mg->num_levels > 0) {
      mg->mixed_levels[0].x = mg->x_o;
      mg->mixed_levels[0].rhs = mg->b__o;
    }
    for (int i = 1; i < mg->num_levels; ++i)
      mg->mixed_levels[i].has_solution = false;
  }
  mg->conv_history.clear();
  mg->prof_fine_iter_ms = 0;
  mg->prof_vcycle_ms = 0;
  mg->prof_coarse_solve_ms = 0;
  mg->prof_n_vcycles = 0;
  mg->prof_coarse_dslash_ms = 0;
  mg->prof_coarse_halo_ms = 0;
  mg->prof_halo_pack_ms = 0;
  mg->prof_halo_wait_ms = 0;
  mg->prof_coarse_dot_ms = 0;
  mg->prof_coarse_vec_ms = 0;
  mg->prof_n_coarse_iters = 0;
  mg->prof_n_mr_iters = 0;
  mg->prof_check_ms = 0;
  mg->prof_n_checks = 0;
  mg->prof_ck_kernel_ms = 0;
  mg->prof_ck_d2h_ms = 0;
  mg->prof_ck_sync_ms = 0;
  mg->mixed_last_iters = 0;
  mg->fine_dot_single_checks = 0;
  mg->fine_dot_pair_checks = 0;
  mg->n_mpi_logical_complex_reductions = 0;
  mg->n_mpi_pair_reductions = 0;
  mg->n_mpi_scalar_reductions = 0;
  mg->n_mpi_real_reductions = 0;
  mg->n_mpi_allreduce_calls = 0;
  mg->n_mpi_unmodified_pair_reductions = 0;
  mg->n_mpi_candidate_logical_reductions = 0;
  mg->n_mpi_candidate_pair_reductions = 0;
  mg->n_mpi_candidate_scalar_reductions = 0;
  mg->n_mpi_pair_fine_dot_host = 0;
  mg->n_mpi_pair_coarse_dot_slot = 0;
  mg->n_mpi_pair_coarse_dot_host = 0;
  mg->n_mpi_pair_dot_coarse = 0;
  mg->n_mpi_pair_mixed_dot_host = 0;
  mg->n_mpi_fused_dot_pair_reductions = 0;
  mg->n_mpi_explicit_reduction_barriers = 0;
  mg->solve_time_ms = 0;
}

// Solve one RHS on a persistent full Legacy-MG object previously initialized
// by applyCloverMultigridPreconditionerInitQcu.  The hierarchy/workspace is
// initialized once per source group via the Init entry and reused across the
// group's RHS: this is the native grouped-MRHS lifecycle (CUDA-only).  The
// outer solver and kernels remain the production single-RHS solver; no fused
// multi-RHS math kernel is implied.
int applyCloverMultigridGroupSolveQcu(long long _fermion_out,
                                      long long _fermion_in,
                                      long long _set_ptrs,
                                      long long _params) {
  void *out = reinterpret_cast<void *>(_fermion_out);
  void *in = reinterpret_cast<void *>(_fermion_in);
  const int set_index =
      static_cast<int *>(reinterpret_cast<void *>(_params))[_SET_INDEX_];
  const long long key = mg_precond_key(_set_ptrs, set_index);
  std::lock_guard<std::mutex> lock(g_mg_precond_mutex);
  auto it = g_mg_precond.find(key);
  if (it == g_mg_precond.end() || it->second.object == nullptr) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::MG_GROUP: no persistent MG object for slot %d\n",
                 set_index);
    return 2;
  }
  try {
    if (it->second.data_type == _LAT_C64_) {
      auto *mg = static_cast<LatticeCloverMultigrid<float> *>(
          it->second.object);
      mg_rebind_rhs(mg, out, in);
      mg->run();
    } else {
      auto *mg = static_cast<LatticeCloverMultigrid<double> *>(
          it->second.object);
      mg_rebind_rhs(mg, out, in);
      mg->run();
    }
  } catch (const std::exception &error) {
    std::fprintf(stderr, "PYQCU::SOLVER::MG_GROUP: %s\n", error.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "PYQCU::SOLVER::MG_GROUP: unknown failure\n");
    return 1;
  }
  return 0;
}

int applyCloverMultigridPreconditionerEndQcu(long long _set_ptrs,
                                             long long _params) {
  const int set_index = static_cast<int *>(reinterpret_cast<void *>(_params))
                            [_SET_INDEX_];
  const long long key = mg_precond_key(_set_ptrs, set_index);
  std::lock_guard<std::mutex> lock(g_mg_precond_mutex);
  auto it = g_mg_precond.find(key);
  if (it == g_mg_precond.end()) return 0;
  if (it->second.object != nullptr) {
    if (it->second.data_type == _LAT_C64_) {
      auto *mg = static_cast<LatticeCloverMultigrid<float> *>(
          it->second.object);
      mg->end();
      delete mg;
    } else {
      auto *mg = static_cast<LatticeCloverMultigrid<double> *>(
          it->second.object);
      mg->end();
      delete mg;
    }
  }
  g_mg_precond.erase(it);
  return 0;
}

template <typename T>
static void warn_legacy_multigrid_depth(LatticeSet<T> *set_ptr) {
  if (set_ptr == nullptr ||
      set_ptr->host_params[_NODE_RANK_] != 0) {
    return;
  }
  const int num_levels = set_ptr->host_params[_MG_NUM_LEVEL_];
  if (num_levels <= 1) return;
  const int base = _MG_LEVEL1_E_ + 8 * (num_levels - 2);
  const int coarse[4] = {
      set_ptr->host_params[base + 1], set_ptr->host_params[base + 2],
      set_ptr->host_params[base + 3], set_ptr->host_params[base + 4]};
  const int next[4] = {
      coarse[0] / 2 > 0 ? coarse[0] / 2 : 1,
      coarse[1] / 2 > 0 ? coarse[1] / 2 : 1,
      coarse[2] / 2 > 0 ? coarse[2] / 2 : 1,
      coarse[3] / 2 > 0 ? coarse[3] / 2 : 1};
  const long long volume = static_cast<long long>(coarse[0]) * coarse[1] *
                           coarse[2] * coarse[3];
  const bool too_deep = num_levels > 2;
  const bool too_small = coarse[0] < 4 || coarse[1] < 4 ||
                         coarse[2] < 4 || coarse[3] < 4 ||
                         volume < 1024;
  const bool no_next = next[0] < 4 || next[1] < 4 ||
                       next[2] < 4 || next[3] < 4;
  if (too_deep || too_small || no_next) {
    fprintf(stderr,
            "PYQCU::QCU::MULTIGRID::WARNING:\n"
            " Legacy-MultiGrid levels=%d, coarsest=[%d,%d,%d,%d], "
            "next=[%d,%d,%d,%d], volume=%lld. Legacy defaults to 2 levels; "
            "deep or small coarse hierarchies are experimental.\n",
            num_levels, coarse[0], coarse[1], coarse[2], coarse[3],
            next[0], next[1], next[2], next[3], volume);
  }
}

/**
 * @brief C++ CUDA Clover Multigrid solver entry point.
 *
 * The set_ptrs array (int64[100]) is used to pass coarse-grid operator data
 * using the following convention (SCHUR-consistent 33-tensor stencil):
 *   set_ptrs[_SET_PTRS_COARSE_BASE_ + 4*fl + 0] = null_vecs  for fine level fl→fl+1
 *   set_ptrs[_SET_PTRS_COARSE_BASE_ + 4*fl + 1] = hop_nn     for coarse level fl+1
 *   set_ptrs[_SET_PTRS_COARSE_BASE_ + 4*fl + 2] = hop_diag   for coarse level fl+1
 *   set_ptrs[_SET_PTRS_COARSE_BASE_ + 4*fl + 3] = sit_packed for coarse level fl+1
 *
 * where _SET_PTRS_COARSE_BASE_ = 30 (well past the LatticeSet slots; _SET_INDEX_ grows with each applyInitQcu, so the coarse-op slots must not collide with it) in set_ptrs after scratch ptrs).
 */

void applyCloverMultigridQcu(long long _fermion_out, long long _fermion_in,
                              long long _gauge, long long _clover_ee,
                              long long _clover_oo,
                              long long _clover_ee_inv,
                              long long _clover_oo_inv,
                              long long _set_ptrs,
                              long long _params) {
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
  long long *sp = static_cast<long long *>(set_ptrs);

  if (data_type == _LAT_C64_) {
    LatticeSet<float> *set_ptr =
        static_cast<LatticeSet<float> *>((void *)(sp[set_index]));
    LatticeCloverMultigrid<float> _multigrid;
    _multigrid.give(set_ptr);
    // The warm-start flag is chosen per solve (LegacyMultigrid.solve(x0=...)),
    // but LatticeSet::host_params is a snapshot taken by applyInitQcu.  Refresh
    // the one control slot the caller may change after init so a warm start is
    // not silently ignored (the KUPL backend refreshes params on every call).
    set_ptr->host_params[_MG_USE_INIT_GUESS_] =
        static_cast<const int *>(params)[_MG_USE_INIT_GUESS_];
    auto ta = std::chrono::high_resolution_clock::now();
    _multigrid.init(fermion_out, fermion_in, gauge, clover_ee, clover_oo,
                    clover_ee_inv, clover_oo_inv);
    auto tb = std::chrono::high_resolution_clock::now();
    double init_ms = std::chrono::duration<double,std::milli>(tb-ta).count();

    // ---- Wire up coarse-grid operators from set_ptrs ----
    // For each fine level fl, read null_vecs, hop_packed, sit_packed.
    // These must be set by the Python caller before calling this function.
    int num_levels = set_ptr->host_params[_MG_NUM_LEVEL_];
    warn_legacy_multigrid_depth(set_ptr);
    for (int fl = 0; fl < num_levels - 1; fl++) {
      int base = _SET_PTRS_COARSE_BASE_ + 4 * fl;
      void *nv = (void *)sp[base + 0];
      void *hnn = (void *)sp[base + 1];
      void *hdg = (void *)sp[base + 2];
      void *sp_sit = (void *)sp[base + 3];
      // Optional left null vectors for the Petrov-Galerkin coarse pair.
      void *nv_left = (void *)sp[_SET_PTRS_COARSE_LEFT_BASE_ + fl];
      if (nv && hnn && hdg && sp_sit) {
        _multigrid.set_coarse_ops(fl, nv, hnn, hdg, sp_sit, nv_left);
        if (set_ptr->host_params[_VERBOSE_] && set_ptr->host_params[_NODE_RANK_] == 0) {
          printf("MG: set coarse ops level %d→%d: nv=%p, hop_nn=%p, hop_diag=%p, sit=%p\n",
                 fl, fl+1, nv, hnn, hdg, sp_sit);
        }
      }
    }

    if (set_ptr->host_params[_VERBOSE_]) {
      printf("=== MULTIGRID VERBOSE MODE ===\n");
      printf("num_levels: %d\n", num_levels);
      printf("fermion_out: %lld\n", (long long)fermion_out);
      printf("fermion_in: %lld\n", (long long)fermion_in);
      printf("gauge: %lld\n", (long long)gauge);
      printf("clover_ee: %lld\n", (long long)clover_ee);
      printf("clover_oo: %lld\n", (long long)clover_oo);
      printf("clover_ee_inv: %lld\n", (long long)clover_ee_inv);
      printf("clover_oo_inv: %lld\n", (long long)clover_oo_inv);
      _multigrid.run_test();
    } else {
      _multigrid.run();
    }
    auto tc = std::chrono::high_resolution_clock::now();
    _multigrid.end();
    auto td = std::chrono::high_resolution_clock::now();
    double end_ms = std::chrono::duration<double,std::milli>(td-tc).count();
    printf("MG init=%.1fms end=%.1fms solve=%.1fms\n", init_ms, end_ms, _multigrid.solve_time_ms);
  } else if (data_type == _LAT_C128_) {
    LatticeSet<double> *set_ptr =
        static_cast<LatticeSet<double> *>((void *)(sp[set_index]));
    LatticeCloverMultigrid<double> _multigrid;
    _multigrid.give(set_ptr);
    // The warm-start flag is chosen per solve (LegacyMultigrid.solve(x0=...)),
    // but LatticeSet::host_params is a snapshot taken by applyInitQcu.  Refresh
    // the one control slot the caller may change after init so a warm start is
    // not silently ignored (the KUPL backend refreshes params on every call).
    set_ptr->host_params[_MG_USE_INIT_GUESS_] =
        static_cast<const int *>(params)[_MG_USE_INIT_GUESS_];
    _multigrid.init(fermion_out, fermion_in, gauge, clover_ee, clover_oo,
                    clover_ee_inv, clover_oo_inv);

    // ---- Wire up coarse-grid operators from set_ptrs ----
    int num_levels = set_ptr->host_params[_MG_NUM_LEVEL_];
    warn_legacy_multigrid_depth(set_ptr);
    for (int fl = 0; fl < num_levels - 1; fl++) {
      int base = _SET_PTRS_COARSE_BASE_ + 4 * fl;
      void *nv = (void *)sp[base + 0];
      void *hnn = (void *)sp[base + 1];
      void *hdg = (void *)sp[base + 2];
      void *sp_sit = (void *)sp[base + 3];
      // Optional left null vectors for the Petrov-Galerkin coarse pair.
      void *nv_left = (void *)sp[_SET_PTRS_COARSE_LEFT_BASE_ + fl];
      if (nv && hnn && hdg && sp_sit) {
        _multigrid.set_coarse_ops(fl, nv, hnn, hdg, sp_sit, nv_left);
        if (set_ptr->host_params[_VERBOSE_] && set_ptr->host_params[_NODE_RANK_] == 0) {
          printf("MG: set coarse ops level %d→%d (double)\n", fl, fl+1);
        }
      }
    }

    if (set_ptr->host_params[_VERBOSE_]) {
      printf("=== MULTIGRID VERBOSE MODE (double) ===\n");
      _multigrid.run_test();
    } else {
      _multigrid.run();
    }
    _multigrid.end();
  } else {
    printf("applyCloverMultigridQcu: unsupported data_type=%d\n", data_type);
  }
  cudaDeviceSynchronize();
}

// Fused multi-RHS solve on the persistent two-level mixed Legacy-MG object.
// The object is the same one initialized by
// applyCloverMultigridPreconditionerInitQcu; all right-hand sides in the batch
// are solved together by LatticeCloverMultigrid::run_multi_rhs (fused batch
// Wilson/Clover/fine64/vector kernels; see mrhs_multigrid.cu).
int applyCloverMultigridMultiRhsQcu(long long _fermion_out_batch,
                                    long long _fermion_in_batch,
                                    long long _iterations_out,
                                    long long _relative_out,
                                    long long _set_ptrs, long long _params,
                                    int n_rhs, int rhs_tile) {
  const int set_index = static_cast<int *>(
      reinterpret_cast<void *>(_params))[_SET_INDEX_];
  const int data_type = static_cast<int *>(
      reinterpret_cast<void *>(_params))[_DATA_TYPE_];
  const long long key = mg_precond_key(_set_ptrs, set_index);
  std::lock_guard<std::mutex> lock(g_mg_precond_mutex);
  auto it = g_mg_precond.find(key);
  if (it == g_mg_precond.end() || it->second.object == nullptr) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::MG_MRHS: no persistent MG object for slot %d\n",
                 set_index);
    return 2;
  }
  if (data_type != _LAT_C128_) {
    std::fprintf(stderr,
                 "PYQCU::SOLVER::MG_MRHS: fused batch path requires c128\n");
    return 3;
  }
  try {
    auto *mg = static_cast<LatticeCloverMultigrid<double> *>(
        it->second.object);
    mg->run_multi_rhs(n_rhs,
                      reinterpret_cast<void *>(_fermion_out_batch),
                      reinterpret_cast<void *>(_fermion_in_batch),
                      reinterpret_cast<int *>(_iterations_out),
                      reinterpret_cast<double *>(_relative_out), rhs_tile);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "PYQCU::SOLVER::MG_MRHS: %s\n", error.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "PYQCU::SOLVER::MG_MRHS: unknown failure\n");
    return 1;
  }
  return 0;
}
