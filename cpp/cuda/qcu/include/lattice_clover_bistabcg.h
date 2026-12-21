#ifndef _LATTICE_CLOVER_BISTABCG_H
#define _LATTICE_CLOVER_BISTABCG_H
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include "./bistabcg.h"
#include "./define.h"
#include "./lattice_clover_dslash.h"
#include "./lattice_cuda.h"
#include "./lattice_mpi.h"
#include "./lattice_wilson_dslash.h"
namespace qcu {
// #define PRINT_MULTI_GPU_CLOVER_BISTABCG
// ALGORITHM-NOTE (2026-12-18): LatticeCloverBistabCg is the standalone Clover
// BiCGStab backend (the G40/AC9R applyCloverBistabCgQcu backend), centered on
// the odd-even Schur (MATPC) system:
//   1. `prepare()`: constructs the odd-Schur right-hand side b__o from the
//      full-lattice RHS (b_e,b_o) (including A_ee^{-1} and D_eo/D_oe κ factors;
//      see bistabcg_give_b__o);
//   2. `_run()`: runs BiCGStab on the odd half (or its symmetric preconditioned
//      form); every return path writes the iteration count to
//      set_ptr->last_iterations. Preprocessing of b__o/preconditioned RHS is
//      done in `prepare()` called from `init()`, and even-half reconstruction of
//      the solution is done in `run()`.
//   3. `run()`: after solving, reconstructs the conjugate half x_e (or even-PC's
//      x_o) and writes back the full lattice.
// Preconditioning (`_refresh_parity()`, all overridable via environment
// variables for A/B):
//   * Default symmetric odd-Schur: M_sym = I - κ² A_oo^{-1} D_oe A_ee^{-1} D_eo,
//     RHS = A_oo^{-1} b__o (!even_pc_ path, including single rank; single rank
//     uses fused `run_eo_clover`/`run_oe_clover` paths; measured L24 r4 22 vs
//     33 it).
//   * even-even symmetric preconditioning (`PYQCU_CLOVER_BISTABCG_EVEN`): on by
//     default only for non-single-rank (multi-rank) symmetric solves
//     (`!solver_single_rank`); single rank always uses the fused symmetric
//     odd-Schur path; large-lattice c128 full (rank-local parity volume >=6e5,
//     not mixed) automatically falls back to odd-Schur; explicit env=0 disables
//     it; env=1 cannot lift the single-rank restriction.
//     Solves M_even x_e = A_ee^{-1}(b_e + κ D_eo A_oo^{-1} b_o).
//   * `PYQCU_BISTABCG_ODD_ONLY` or when clover_odd_inv == clover_even_inv alias,
//     fail-closed fallback to unconditional odd-Schur (the null-vector builder
//     only provides A_ee^{-1} and A_oo; treating the alias as A_oo^{-1} would
//     destroy the coarse space, a severe measurement error on 2026-12-17). Any
//     new preconditioner variant must keep this fail-closed check.
// Numerical/precision:
//   * `_run()` uses relative tolerance tolerance = max(atol, 4ε), judging the
//     recurrence residual ||r||² <= tolerance² ||b__o||²; the single-rank fast
//     path checks `r,r` every 2 iterations (`convergence_chunk` semantics, see
//     comment), multi-rank performs a global reduction each iteration (with a
//     one-iteration lag); the solver does not enforce a true residual internally,
//     it is computed independently by the driver/verify.
//   * cold start is x=0 (`_run_init`), consistent with QUDA
//     use_init_guess=NO; with `_MG_USE_INIT_GUESS_`, preserves x0 pre-filled in
//     the odd half of fermion_out and first computes r=b-Ax0.
//   * Mixed precision G40 is in the mixed section below (strictly distinct from
//     Legacy-MG mixed hierarchy, corrected in I31); `compact_clover_` is the
//     36-complex Hermitian compressed 6x6 specialization, controlled by
//     `PYQCU_CLOVER_COMPACT`.
template <typename T> struct LatticeCloverBistabCg {
  LatticeSet<T> *set_ptr;
  cudaError_t err;
  LatticeWilsonDslash<T> wilson_dslash;
  LatticeCloverDslash<T> clover_dslash_ee;
  LatticeCloverDslash<T> clover_dslash_oo;
  LatticeCloverDslash<T> clover_dslash_ee_inv;
  LatticeCloverDslash<T> clover_dslash_oo_inv;
  LatticeComplex<T> tmp0;
  LatticeComplex<T> tmp1;
  LatticeComplex<T> rho_prev;
  LatticeComplex<T> rho;
  LatticeComplex<T> alpha;
  LatticeComplex<T> beta;
  LatticeComplex<T> omega;
  void *gauge, *clover_ee, *clover_oo, *clover_ee_inv, *clover_oo_inv, *ans_e,
      *ans_o, *x_e, *x_o, *b_e, *b_o, *b__o, *r, *r_tilde, *p, *v, *s, *t;
  void *dot_pair_partials;
  unsigned int *dot_pair_counter;
  LatticeComplex<T> host_vals[_vals_size_];
  int if_input, if_test;
  enum { kMainStream = -1 };

  // -------------------------------------------------------------------------
  // G40 true mixed precision Clover BiCGStab (opt-in, c128 solves only;
  // standalone CUDA/DCU path, multi-rank supported since 2026-12-16).
  // SEVERE TEST BUG CORRECTION (I31):
  // lattice_clover_multigrid.h::run_mixed() is a Legacy-MG mixed-hierarchy
  // solver (BiCGStab outer), NOT this Clover BiCGStab solver; do not label
  // MG results as QCU mixed-precision BiCGStab.
  //
  // The Krylov recursion (r/p/v/s/t and their scalars) runs in c64 on a
  // dedicated LatticeSet<float> mirror of the gauge/Clover operator, while the
  // solution x and the periodic true residual stay in c128.  Every
  // "reliable interval" the accumulated c64 correction is added to x, the true
  // residual r = b - A x is recomputed with the c128 operator, and the c64
  // BiCGStab recursion is restarted from the cast residual (QUDA
  // sloppy/reliable-update/restart semantics).  Stopping is decided ONLY on the
  // c128 true residual.  With the env unset the mixed path stays disabled and
  // the standard non-mixed solve path runs unchanged.
  // -------------------------------------------------------------------------
  bool mixed_active = false;
  bool mixed_converged = false;
  bool mixed_broken = false;
  int mixed_c64_iterations = 0;
  int mixed_reliable_updates = 0;
  // QUDA-aligned symmetric (even-odd preconditioned) operator:
  //   M_sym = I - kappa^2 A_oo^{-1} D_oe A_ee^{-1} D_eo
  // with RHS = A_oo^{-1} b__o.  This has the same solution as the odd Schur
  // system but clusters the spectrum, matching QUDA's default
  // QUDA_MATPC_EVEN_EVEN symmetric preconditioning (22 vs 33 BiCGStab
  // iterations on L24 r4).  PYQCU_CLOVER_BISTABCG_SYMMETRIC=0 selects the
  // historical unpreconditioned odd-Schur operator for A/B.
  bool symmetric_pc_ = false;
  static bool _symmetric_pc_enabled() {
    const char *env = std::getenv("PYQCU_CLOVER_BISTABCG_SYMMETRIC");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return true;
  }
  // Even-even symmetric preconditioning (matches QUDA QUDA_MATPC_EVEN_EVEN):
  // solve M_even x_e = A_ee^{-1}(b_e + kappa D_eo A_oo^{-1} b_o) with
  // M_even = I - kappa^2 A_ee^{-1} D_eo A_oo^{-1} D_oe, then reconstruct x_o.
  // Controlled by PYQCU_CLOVER_BISTABCG_EVEN: enabled by default only on
  // non-single-rank (multi-rank) symmetric solves (`!solver_single_rank`);
  // single-rank deliberately uses the fused symmetric odd-Schur path
  // (run_eo_clover/run_oe_clover) and even env=1 cannot override that.
  // Large double-precision full solves (rank-local parity volume >= 600000,
  // non-mixed) automatically use the symmetric odd-Schur operator; explicit
  // env 0 disables even-even, env 1 overrides only the large-volume fallback.
  bool even_pc_ = false;
  static bool _even_pc_enabled() {
    const char *env = std::getenv("PYQCU_CLOVER_BISTABCG_EVEN");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return true;
  }
  void _refresh_parity() {
    symmetric_pc_ = _symmetric_pc_enabled();
    const bool solver_single_rank =
        set_ptr != nullptr && set_ptr->host_params[_GRID_X_] == 1 &&
        set_ptr->host_params[_GRID_Y_] == 1 &&
        set_ptr->host_params[_GRID_Z_] == 1 &&
        set_ptr->host_params[_GRID_T_] == 1;
    const char *even_env = std::getenv("PYQCU_CLOVER_BISTABCG_EVEN");
    even_pc_ = _even_pc_enabled() && symmetric_pc_ && !solver_single_rank;
    // For very large rank-local parity volumes (>= 6e5 sites) the double-
    // precision full solve converges in fewer iterations with the symmetric
    // odd-Schur operator than with even-even (AC9R L48 r8 c128: 23 vs 26
    // iterations; L32 r2 with 524288 sites still prefers even-even; mixed
    // path and c64 keep even-even).  Explicit env values (1/0) override.
    if (even_pc_ && even_env == nullptr && sizeof(T) == sizeof(double) &&
        !_mixed_env_on() && set_ptr != nullptr &&
        set_ptr->lat_4dim >= 600000) {
      even_pc_ = false;
    }
    if (std::getenv("PYQCU_BISTABCG_ODD_ONLY") != nullptr) even_pc_ = false;
    // Fail closed: the symmetric odd-Schur preconditioner consumes
    // clover_oo_inv as A_oo^{-1}.  Callers such as null-vector builders may
    // alias clover_oo_inv = clover_ee_inv when they only built A_ee^{-1} and
    // A_oo; treating that alias as A_oo^{-1} silently solves the wrong
    // preconditioned system and destroys the coarse basis (2026-12-17
    // severe measurement error: in-run MG needed ~1900 FGMRES it and
    // triggered FGMRES-GATE while the explicit cache needed 51).  If the odd
    // inverse is aliased, fall back to the unconditional odd-Schur operator,
    // which only needs A_ee^{-1} and A_oo.
    if (symmetric_pc_ && clover_ee_inv != nullptr &&
        clover_oo_inv != nullptr && clover_oo_inv == clover_ee_inv) {
      symmetric_pc_ = false;
      even_pc_ = false;
    }
  }
  // Hermitian-compressed block-diagonal Clover copy (36 complex/site) used
  // by the standalone solver kernels.  Disable with PYQCU_CLOVER_COMPACT=0.
  bool compact_clover_ = false;
  void *compact_clover_ee_inv_ptr = nullptr;
  void *compact_clover_oo_inv_ptr = nullptr;
  void *compact_clover_oo_ptr = nullptr;
  static bool _compact_clover_enabled() {
    const char *env = std::getenv("PYQCU_CLOVER_COMPACT");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return true;
  }
  void _release_compact() {
    if (compact_clover_ee_inv_ptr != nullptr) {
      clover_dslash_ee_inv.clear_compact();
      compact_clover_ee_inv_ptr = nullptr;
    }
    if (compact_clover_oo_inv_ptr != nullptr) {
      clover_dslash_oo_inv.clear_compact();
      compact_clover_oo_inv_ptr = nullptr;
    }
    if (compact_clover_oo_ptr != nullptr) {
      clover_dslash_oo.clear_compact();
      compact_clover_oo_ptr = nullptr;
    }
  }
  // Persistent mixed-precision mirror workspace.  Creating the mirror
  // LatticeSet (cublas handles/streams/halo buffers) and its GPU buffers on
  // every solve cost ~25 ms on multi-rank L48/L24; the workspace is keyed by
  // the mirror configuration and reused across solves.  Gauge and Clover
  // contents are re-packed on every solve, so stale operator data is never
  // reused.
  struct MixedMirrorWorkspace {
    LatticeSet<float> *set = nullptr;
    cudaStream_t own_stream = nullptr;
    void *gauge = nullptr;
    void *clover_ee_inv = nullptr;
    void *clover_oo = nullptr;
    void *clover_oo_inv = nullptr;
    void *r = nullptr;
    void *r_tilde = nullptr;
    void *p = nullptr;
    void *v = nullptr;
    void *s = nullptr;
    void *t = nullptr;
    void *x = nullptr;
    void *dot_partials = nullptr;
    unsigned int *dot_counter = nullptr;
    int dot_blocks = 1;
    int dot128_blocks = 1;
    int device_index = -1;
    int config_params[_HOP_PARAMS_SIZE_];
    float config_argv[_ARGV_SIZE_];
    bool compact_mirror = false;
    long long config_boundary = 0;
    bool valid = false;
  };
  MixedMirrorWorkspace *mixed_workspace_ = nullptr;
  static MixedMirrorWorkspace *&_mixed_workspace() {
    static thread_local MixedMirrorWorkspace *ws = nullptr;
    return ws;
  }
  static bool _mixed_config_matches(MixedMirrorWorkspace *ws,
                                    const int *params64,
                                    const float *argv64, bool compact_mirror,
                                    int device_index,
                                    long long boundary_word) {
    if (ws == nullptr || !ws->valid) return false;
    if (ws->device_index != device_index) return false;
    if (ws->compact_mirror != compact_mirror) return false;
    if (ws->config_boundary != boundary_word) return false;
    return std::memcmp(ws->config_params, params64,
                       sizeof(ws->config_params)) == 0 &&
           std::memcmp(ws->config_argv, argv64,
                       sizeof(ws->config_argv)) == 0;
  }
  static void _mixed_destroy_workspace(MixedMirrorWorkspace *ws) {
    if (ws == nullptr) return;
    if (ws->set != nullptr) {
      checkCudaErrors(cudaDeviceSynchronize());
      if (ws->own_stream != nullptr) ws->set->stream = ws->own_stream;
      auto free_one = [&](void **ptr) {
        if (*ptr != nullptr) {
          cudaFreeAsync(*ptr, ws->set->stream);
          *ptr = nullptr;
        }
      };
      free_one(&ws->gauge);
      free_one(&ws->clover_ee_inv);
      free_one(&ws->clover_oo);
      free_one(&ws->clover_oo_inv);
      free_one(&ws->r);
      free_one(&ws->r_tilde);
      free_one(&ws->p);
      free_one(&ws->v);
      free_one(&ws->s);
      free_one(&ws->t);
      free_one(&ws->x);
      free_one(&ws->dot_partials);
      if (ws->dot_counter != nullptr) {
        cudaFreeAsync(ws->dot_counter, ws->set->stream);
        ws->dot_counter = nullptr;
      }
      ws->set->end();
      delete ws->set;
      ws->set = nullptr;
    }
    ws->valid = false;
  }
  LatticeSet<float> *m64_set = nullptr;
  cudaStream_t m64_own_stream = nullptr;
  LatticeWilsonDslash<float> m64_wilson;
  LatticeCloverDslash<float> m64_clover_ee_inv;
  LatticeCloverDslash<float> m64_clover_oo;
  LatticeCloverDslash<float> m64_clover_oo_inv;
  void *m64_gauge = nullptr;
  void *m64_clover_ee_inv_ptr = nullptr;
  void *m64_clover_oo_ptr = nullptr;
  void *m64_clover_oo_inv_ptr = nullptr;
  void *m64_r = nullptr;
  void *m64_r_tilde = nullptr;
  void *m64_p = nullptr;
  void *m64_v = nullptr;
  void *m64_s = nullptr;
  void *m64_t = nullptr;
  void *m64_x = nullptr;
  void *m64_dot_partials = nullptr;
  unsigned int *m64_dot_counter = nullptr;
  int m64_dot_blocks = 1;

  static bool _mixed_env_on() {
    if (sizeof(T) != sizeof(double)) return false;
    const char *env = std::getenv("PYQCU_CLOVER_BISTABCG_MIXED");
    if (env == nullptr || env[0] == '\0') return false;
    if (env[0] == '0' && env[1] == '\0') return false;
    return true;
  }
  static int _mixed_interval() {
    const char *env =
        std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_INTERVAL");
    if (env != nullptr) {
      const int value = std::atoi(env);
      if (value >= 2) return value;
    }
    return 48; // QUDA-style single-rank reliable refresh scale
  }
  static double _mixed_delta() {
    const char *env =
        std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_DELTA");
    if (env != nullptr) {
      const double value = std::atof(env);
      if (value > 0.0 && value < 1.0) return value;
    }
    return 1.0e-5; // QUDA reliable_delta scale
  }
  static bool _mixed_verbose() {
    const char *env =
        std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }
  bool _mixed_should_run() {
    if (!_mixed_env_on()) return false;
    // The production entry solves the odd Schur system with an input RHS.
    // The random-RHS self test (if_input == 0) keeps the reference path.
    if (if_input != 1) return false;
    // Multi-rank is supported: the c64 mirror LatticeSet inherits the same
    // process grid / set_ptrs, dslash halos go through LatticeWilsonDslash's
    // MPI path, and the dot kernels are allreduced across ranks below.
    // This is standalone Clover BiCGStab (G40), independent of Legacy-MG
    // (lattice_clover_multigrid.h::run_mixed() is a different MG solver).
    return true;
  }

  void _mixed_cast_to_64(void *dst, const void *src, size_t n) {
    if (n == 0) return;
    const int block = 256;
    int grid = static_cast<int>((n + block - 1) / block);
    if (grid > 65535) grid = 65535;
    bistabcg_cast_vec<float, double><<<grid, block, 0, set_ptr->stream>>>(
        static_cast<LatticeComplex<float> *>(dst),
        static_cast<const LatticeComplex<double> *>(src), n);
    checkCudaErrors(cudaGetLastError());
  }
  void _mixed_add_64_to_128(void *dst, const void *src, size_t n) {
    if (n == 0) return;
    const int block = 256;
    int grid = static_cast<int>((n + block - 1) / block);
    if (grid > 65535) grid = 65535;
    bistabcg_add_vec<double, float><<<grid, block, 0, set_ptr->stream>>>(
        static_cast<LatticeComplex<double> *>(dst),
        static_cast<const LatticeComplex<float> *>(src), n);
    checkCudaErrors(cudaGetLastError());
  }
  void _mixed_sub_64_from_128(void *dst, const void *src, size_t n) {
    if (n == 0) return;
    const int block = 256;
    int grid = static_cast<int>((n + block - 1) / block);
    if (grid > 65535) grid = 65535;
    bistabcg_sub_vec<double, float><<<grid, block, 0, set_ptr->stream>>>(
        static_cast<LatticeComplex<double> *>(dst),
        static_cast<const LatticeComplex<float> *>(src), n);
    checkCudaErrors(cudaGetLastError());
  }

  bool _mixed_setup() {
    const size_t gauge_n =
        static_cast<size_t>(_LAT_PCCD_) * set_ptr->lat_4dim;
    const size_t clover_n =
        static_cast<size_t>(_LAT_SCSC_) * set_ptr->lat_4dim;
    const size_t vec_n = static_cast<size_t>(set_ptr->lat_4dim_SC);
    const bool mpi_multi =
        !(set_ptr->host_params[_GRID_X_] == 1 &&
          set_ptr->host_params[_GRID_Y_] == 1 &&
          set_ptr->host_params[_GRID_Z_] == 1 &&
          set_ptr->host_params[_GRID_T_] == 1);
    const bool block_diag_ok = clover_dslash_ee_inv.block_diagonal_ &&
                               clover_dslash_oo.block_diagonal_ &&
                               clover_dslash_oo_inv.block_diagonal_;
    const bool compact_mirror =
        _compact_clover_enabled() && mpi_multi && block_diag_ok;
    const size_t clover_store_n =
        (compact_mirror ? static_cast<size_t>(_LAT_COMPACT_SCSC_)
                        : static_cast<size_t>(_LAT_SCSC_)) *
        set_ptr->lat_4dim;
    int params64[_HOP_PARAMS_SIZE_];
    for (int i = 0; i < _PARAMS_SIZE_; ++i)
      params64[i] = set_ptr->host_params[i];
    for (int i = _PARAMS_SIZE_; i < _HOP_PARAMS_SIZE_; ++i) params64[i] = 0;
    params64[_LAT_T_] *= 2; // give() halves the extents again
    params64[_DATA_TYPE_] = _LAT_C64_;
    params64[_SET_PLAN_] = _SET_PLAN1_;
    float argv64[_ARGV_SIZE_];
    for (int i = 0; i < _ARGV_SIZE_; ++i)
      argv64[i] = static_cast<float>(set_ptr->host_argv[i]);
    // _SET_INDEX_ is the per-sample transaction slot and changes on every
    // call; it must not invalidate the configuration key.
    params64[_SET_INDEX_] = 0;
    int device_index = 0;
    checkCudaErrors(cudaGetDevice(&device_index));
    const long long boundary_word =
        set_ptr->set_ptrs_ == nullptr
            ? 0LL
            : static_cast<long long>(
                  const_cast<const long long *>(set_ptr->set_ptrs_)
                      [_SET_PTRS_BOUNDARY_PHASE_]);
    MixedMirrorWorkspace *&slot = _mixed_workspace();
    MixedMirrorWorkspace *ws = slot;
    const bool reuse = _mixed_config_matches(ws, params64, argv64,
                                             compact_mirror, device_index,
                                             boundary_word);

    if (!reuse) {
      if (ws != nullptr) {
        _mixed_destroy_workspace(ws);
        delete ws;
        slot = nullptr;
        ws = nullptr;
      }
      const size_t need_bytes =
          (gauge_n + 3 * clover_store_n) * sizeof(LatticeComplex<float>) +
          7 * vec_n * sizeof(LatticeComplex<float>) +
          (size_t)768 * 1024 * 1024;
      size_t free_bytes = 0, total_bytes = 0;
      checkCudaErrors(cudaMemGetInfo(&free_bytes, &total_bytes));
      int local_mem_ok = free_bytes >= need_bytes ? 1 : 0;
      int world_size = 1;
      MPI_Comm_size(MPI_COMM_WORLD, &world_size);
      if (world_size > 1) {
        int global_mem_ok = 0;
        checkMpiErrors(MPI_Allreduce(&local_mem_ok, &global_mem_ok, 1,
                                     MPI_INT, MPI_LAND, MPI_COMM_WORLD));
        local_mem_ok = global_mem_ok;
      }
      if (!local_mem_ok) {
        if (_mixed_verbose() && set_ptr->host_params[_NODE_RANK_] == 0) {
          printf("PYQCU::QCU::BISTABCG::\n mixed precision disabled: "
                 "free=%zu MiB need=%zu MiB\n",
                 free_bytes >> 20, need_bytes >> 20);
          fflush(stdout);
        }
        return false;
      }
      ws = new MixedMirrorWorkspace();
      for (int i = 0; i < _HOP_PARAMS_SIZE_; ++i)
        ws->config_params[i] = params64[i];
      for (int i = 0; i < _ARGV_SIZE_; ++i) ws->config_argv[i] = argv64[i];
      ws->compact_mirror = compact_mirror;
      ws->device_index = device_index;
      ws->config_boundary = boundary_word;
      ws->set = new LatticeSet<float>();
      ws->set->give(params64, argv64, set_ptr->set_ptrs_);
      ws->set->init();
      checkCudaErrors(cudaStreamSynchronize(ws->set->stream));
      ws->own_stream = ws->set->stream;
      ws->set->stream = set_ptr->stream;
      bool ok = true;
      auto alloc = [&](void **ptr, size_t bytes) {
        if (!ok) return;
        cudaError_t err = cudaMallocAsync(ptr, bytes, set_ptr->stream);
        if (err != cudaSuccess) {
          ok = false;
          return;
        }
      };
      alloc(&ws->gauge, gauge_n * sizeof(LatticeComplex<float>));
      alloc(&ws->clover_ee_inv,
            clover_store_n * sizeof(LatticeComplex<float>));
      alloc(&ws->clover_oo, clover_store_n * sizeof(LatticeComplex<float>));
      alloc(&ws->clover_oo_inv,
            clover_store_n * sizeof(LatticeComplex<float>));
      alloc(&ws->r, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->r_tilde, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->p, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->v, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->s, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->t, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->x, vec_n * sizeof(LatticeComplex<float>));
      alloc(&ws->dot_partials, 2 * 1024 * sizeof(LatticeComplex<float>));
      alloc(reinterpret_cast<void **>(&ws->dot_counter),
            sizeof(unsigned int));
      if (world_size > 1) {
        int local_ok = ok ? 1 : 0;
        int global_ok = 0;
        checkMpiErrors(MPI_Allreduce(&local_ok, &global_ok, 1, MPI_INT,
                                     MPI_LAND, MPI_COMM_WORLD));
        if (!global_ok) ok = false;
      }
      if (!ok) {
        _mixed_destroy_workspace(ws);
        delete ws;
        slot = nullptr;
        if (_mixed_verbose() && set_ptr->host_params[_NODE_RANK_] == 0) {
          printf("PYQCU::QCU::BISTABCG::\n mixed precision disabled: "
                 "cudaMallocAsync failed\n");
          fflush(stdout);
        }
        return false;
      }
      int sm_count = 0;
      int active_blocks_per_sm = 0;
      checkCudaErrors(cudaDeviceGetAttribute(
          &sm_count, cudaDevAttrMultiProcessorCount, device_index));
      checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks_per_sm, bistabcg_dot_complete<float, 256>, 256, 0));
      int block_cap = sm_count * active_blocks_per_sm;
      if (block_cap > 1024) block_cap = 1024;
      if (block_cap < 1) block_cap = 1;
      int blocks = (static_cast<int>(vec_n) + 256 * 8 - 1) / (256 * 8);
      if (blocks > block_cap) blocks = block_cap;
      if (blocks < 1) blocks = 1;
      ws->dot_blocks = blocks;
      int active128 = 0;
      checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active128, bistabcg_dot_complete<T, 256>, 256, 0));
      int cap128 = sm_count * active128;
      if (cap128 > 1024) cap128 = 1024;
      if (cap128 < 1) cap128 = 1;
      int blocks128 = (static_cast<int>(vec_n) + 256 * 8 - 1) / (256 * 8);
      if (blocks128 > cap128) blocks128 = cap128;
      if (blocks128 < 1) blocks128 = 1;
      ws->dot128_blocks = blocks128;
      ws->valid = true;
      slot = ws;
    }

    // Borrow the cached workspace for this solve and refresh stream bindings.
    m64_set = ws->set;
    m64_own_stream = ws->own_stream;
    m64_gauge = ws->gauge;
    m64_clover_ee_inv_ptr = ws->clover_ee_inv;
    m64_clover_oo_ptr = ws->clover_oo;
    m64_clover_oo_inv_ptr = ws->clover_oo_inv;
    m64_r = ws->r;
    m64_r_tilde = ws->r_tilde;
    m64_p = ws->p;
    m64_v = ws->v;
    m64_s = ws->s;
    m64_t = ws->t;
    m64_x = ws->x;
    m64_dot_partials = ws->dot_partials;
    m64_dot_counter = ws->dot_counter;
    m64_dot_blocks = ws->dot_blocks;
    mixed_workspace_ = ws;
    m64_set->stream = set_ptr->stream;
    checkCudaErrors(cudaMemsetAsync(m64_dot_counter, 0, sizeof(unsigned int),
                                    set_ptr->stream));
    // Downcast/pack the current operator data on every solve.
    _mixed_cast_to_64(m64_gauge, gauge, gauge_n);
    if (compact_mirror) {
      auto pack_compact = [&](void *dst, const void *src) {
        pack_clover_compact<float, double>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
                src, dst, set_ptr->device_params);
        checkCudaErrors(cudaGetLastError());
      };
      pack_compact(m64_clover_ee_inv_ptr, clover_ee_inv);
      pack_compact(m64_clover_oo_ptr, clover_oo);
      pack_compact(m64_clover_oo_inv_ptr, clover_oo_inv);
    } else {
      _mixed_cast_to_64(m64_clover_ee_inv_ptr, clover_ee_inv, clover_n);
      _mixed_cast_to_64(m64_clover_oo_ptr, clover_oo, clover_n);
      _mixed_cast_to_64(m64_clover_oo_inv_ptr, clover_oo_inv, clover_n);
    }
    m64_wilson.give(m64_set);
    m64_wilson.skip_final_sync_ = true;
    m64_clover_ee_inv.give(m64_set);
    m64_clover_oo.give(m64_set);
    m64_clover_oo_inv.give(m64_set);
    m64_clover_ee_inv.skip_stream_sync_ = true;
    m64_clover_oo.skip_stream_sync_ = true;
    m64_clover_oo_inv.skip_stream_sync_ = true;
    m64_clover_ee_inv.init(m64_clover_ee_inv_ptr);
    m64_clover_oo.init(m64_clover_oo_ptr);
    m64_clover_oo_inv.init(m64_clover_oo_inv_ptr);
    m64_clover_ee_inv.block_diagonal_ =
        clover_dslash_ee_inv.block_diagonal_;
    m64_clover_oo.block_diagonal_ = clover_dslash_oo.block_diagonal_;
    m64_clover_oo_inv.block_diagonal_ = clover_dslash_oo_inv.block_diagonal_;
    if (compact_mirror) {
      m64_clover_ee_inv.bind_compact(m64_clover_ee_inv_ptr);
      m64_clover_oo.bind_compact(m64_clover_oo_ptr);
      m64_clover_oo_inv.bind_compact(m64_clover_oo_inv_ptr);
    } else {
      m64_clover_ee_inv.clear_compact();
      m64_clover_oo.clear_compact();
      m64_clover_oo_inv.clear_compact();
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    mixed_active = true;
    return true;
  }

  void _mixed_teardown() {
    if (m64_set == nullptr) return;
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    m64_clover_ee_inv.clear_compact();
    m64_clover_oo.clear_compact();
    m64_clover_oo_inv.clear_compact();
    if (mixed_workspace_ != nullptr) {
      // Borrowed persistent workspace: keep allocations for the next solve.
      mixed_workspace_ = nullptr;
      m64_gauge = nullptr;
      m64_clover_ee_inv_ptr = nullptr;
      m64_clover_oo_ptr = nullptr;
      m64_clover_oo_inv_ptr = nullptr;
      m64_r = nullptr;
      m64_r_tilde = nullptr;
      m64_p = nullptr;
      m64_v = nullptr;
      m64_s = nullptr;
      m64_t = nullptr;
      m64_x = nullptr;
      m64_dot_partials = nullptr;
      m64_dot_counter = nullptr;
      m64_set = nullptr;
      m64_own_stream = nullptr;
      mixed_active = false;
      return;
    }
    // Fallback teardown for a non-cached mirror (kept for defensive cleanup).
  }

  void _mixed_dslash64(void *out, void *in) {
    if (even_pc_) {
      const float kappa = m64_set->kappa();
      m64_wilson.run_oe(m64_set->device_vec0, in, m64_gauge);
      m64_clover_oo_inv.give(m64_set->device_vec0);
      m64_wilson.run_eo(m64_set->device_vec1, m64_set->device_vec0, m64_gauge);
      m64_clover_ee_inv.give_inv_subtract(in, m64_set->device_vec1, out,
                                          kappa * kappa);
      return;
    }
    if (m64_wilson.single_rank()) {
      m64_wilson.run_eo_clover(m64_set->device_vec0, in, m64_gauge,
                               m64_clover_ee_inv_ptr,
                               m64_clover_ee_inv.block_diagonal_);
    } else {
      m64_wilson.run_eo(m64_set->device_vec0, in, m64_gauge);
      m64_clover_ee_inv.give(m64_set->device_vec0);
    }
    const float kappa = m64_set->kappa();
    if (symmetric_pc_) {
      // M_sym in = in - kappa^2 A_oo^{-1} D_oe A_ee^{-1} D_eo in.
      if (m64_wilson.single_rank()) {
        // Fuse D_oe + A_oo^{-1} in the Wilson-Clover kernel (single rank),
        // then subtract kappa^2 * result from in.
        m64_wilson.run_oe_clover(m64_set->device_vec1, m64_set->device_vec0,
                                 m64_gauge, m64_clover_oo_inv_ptr,
                                 m64_clover_oo_inv.block_diagonal_);
        bistabcg_give_dest_o<float>
            <<<m64_set->gridDim, m64_set->blockDim, 0, set_ptr->stream>>>(
                out, in, m64_set->device_vec1, kappa,
                m64_set->device_vals);
        checkCudaErrors(cudaGetLastError());
      } else {
        m64_wilson.run_oe(m64_set->device_vec1, m64_set->device_vec0,
                          m64_gauge);
        m64_clover_oo_inv.give_inv_subtract(in, m64_set->device_vec1, out,
                                           kappa * kappa);
      }
    } else {
      m64_wilson.run_oe(m64_set->device_vec1, m64_set->device_vec0, m64_gauge);
      m64_clover_oo.give_with_subtract(in, m64_set->device_vec1, out,
                                       kappa * kappa);
    }
  }

  // Paired local c64 dots + one MPI_Allreduce for both results.  The mixed
  // path previously left the <t,s>/<t,t> dot pair local to each rank, which
  // turned the multi-rank solve into a block-local asymmetric iteration and
  // roughly doubled the iteration count (L24 r4: 42 vs 22).
  void _mixed_dot_pair64(const void *left, const void *right0,
                         const void *right1, void *result0, void *result1) {
    const int n = static_cast<int>(m64_set->lat_4dim_SC);
    bistabcg_dot_pair_complete<float, 256>
        <<<m64_dot_blocks, 256, 0, set_ptr->stream>>>(
            static_cast<const LatticeComplex<float> *>(left),
            static_cast<const LatticeComplex<float> *>(right0),
            static_cast<const LatticeComplex<float> *>(right1), n,
            m64_dot_blocks,
            static_cast<LatticeComplex<float> *>(m64_dot_partials),
            static_cast<LatticeComplex<float> *>(result0),
            static_cast<LatticeComplex<float> *>(result1), m64_dot_counter);
    checkCudaErrors(cudaGetLastError());
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size == 1) return;
    LatticeComplex<float> send[2], recv[2];
    checkCudaErrors(cudaMemcpyAsync(
        &send[0], result0, sizeof(LatticeComplex<float>),
        cudaMemcpyDeviceToHost, set_ptr->stream));
    checkCudaErrors(cudaMemcpyAsync(
        &send[1], result1, sizeof(LatticeComplex<float>),
        cudaMemcpyDeviceToHost, set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkMpiErrors(_MPI_Allreduce<float>(send, recv, 4, MPI_SUM,
                                         MPI_COMM_WORLD));
    checkCudaErrors(cudaMemcpyAsync(
        result0, &recv[0], sizeof(LatticeComplex<float>),
        cudaMemcpyHostToDevice, set_ptr->stream));
    checkCudaErrors(cudaMemcpyAsync(
        result1, &recv[1], sizeof(LatticeComplex<float>),
        cudaMemcpyHostToDevice, set_ptr->stream));
  }

  void _mixed_dot64(const void *left, const void *right, void *result) {
    const int n = static_cast<int>(m64_set->lat_4dim_SC);
    bistabcg_dot_complete<float, 256>
        <<<m64_dot_blocks, 256, 0, set_ptr->stream>>>(
            static_cast<const LatticeComplex<float> *>(left),
            static_cast<const LatticeComplex<float> *>(right), n,
            m64_dot_blocks,
            static_cast<LatticeComplex<float> *>(m64_dot_partials),
            static_cast<LatticeComplex<float> *>(result), m64_dot_counter);
    checkCudaErrors(cudaGetLastError());
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size == 1) return;
    LatticeComplex<float> local(0.0f, 0.0f), global(0.0f, 0.0f);
    checkCudaErrors(cudaMemcpyAsync(
        &local, result, sizeof(LatticeComplex<float>), cudaMemcpyDeviceToHost,
        set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkMpiErrors(_MPI_Allreduce<float>(&local, &global, 2, MPI_SUM,
                                         MPI_COMM_WORLD));
    checkCudaErrors(cudaMemcpyAsync(
        result, &global, sizeof(LatticeComplex<float>), cudaMemcpyHostToDevice,
        set_ptr->stream));
  }

  void _mixed_dot128(const void *left, const void *right,
                     LatticeComplex<T> *result) {
    const int n = static_cast<int>(set_ptr->lat_4dim_SC);
    int blocks = 1;
    if (mixed_workspace_ != nullptr && mixed_workspace_->valid) {
      blocks = mixed_workspace_->dot128_blocks;
    } else {
      int device_index = 0;
      int sm_count = 0;
      int active_blocks_per_sm = 0;
      checkCudaErrors(cudaGetDevice(&device_index));
      checkCudaErrors(cudaDeviceGetAttribute(
          &sm_count, cudaDevAttrMultiProcessorCount, device_index));
      checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks_per_sm, bistabcg_dot_complete<T, 256>, 256, 0));
      int block_cap = sm_count * active_blocks_per_sm;
      if (block_cap > 1024) block_cap = 1024;
      if (block_cap < 1) block_cap = 1;
      blocks = (n + 256 * 8 - 1) / (256 * 8);
      if (blocks > block_cap) blocks = block_cap;
      if (blocks < 1) blocks = 1;
    }
    bistabcg_dot_complete<T, 256><<<blocks, 256, 0, set_ptr->stream>>>(
        static_cast<const LatticeComplex<T> *>(left),
        static_cast<const LatticeComplex<T> *>(right), n, blocks,
        static_cast<LatticeComplex<T> *>(dot_pair_partials), result,
        dot_pair_counter);
    checkCudaErrors(cudaGetLastError());
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size == 1) return;
    LatticeComplex<T> local((T)0, (T)0), global((T)0, (T)0);
    checkCudaErrors(cudaMemcpyAsync(
        &local, result, sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkMpiErrors(_MPI_Allreduce<T>(&local, &global, 2, MPI_SUM,
                                     MPI_COMM_WORLD));
    checkCudaErrors(cudaMemcpyAsync(
        result, &global, sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice,
        set_ptr->stream));
  }

  void give(LatticeSet<T> *_set_ptr) {
    set_ptr = _set_ptr;
    wilson_dslash.give(set_ptr);
    // All Clover-BiCG dslash launches and their consumers are ordered on the
    // main stream.  Keep synchronization at solver boundaries instead of
    // paying two stream drains per iteration (the MG fast path does the same).
    wilson_dslash.skip_final_sync_ = true;
    clover_dslash_ee.give(set_ptr);
    clover_dslash_oo.give(set_ptr);
    clover_dslash_ee_inv.give(set_ptr);
    clover_dslash_oo_inv.give(set_ptr);
    clover_dslash_ee.skip_stream_sync_ = true;
    clover_dslash_oo.skip_stream_sync_ = true;
    clover_dslash_ee_inv.skip_stream_sync_ = true;
    clover_dslash_oo_inv.skip_stream_sync_ = true;
  }
  // Persistent scratch workspace for the generic c128/c64 solver path.
  // The per-solve vector allocations/free and compact Clover buffer
  // allocations dominate the fixed solve setup (~5 ms) and are reused across
  // solves with the same local geometry/device.  Buffer contents are fully
  // rewritten/repacked by every solve.
  struct SolverWorkspace {
    int device_index = -1;
    int lat_4dim = -1;
    int lat_4dim_SC = -1;
    void *b__o = nullptr;
    void *r = nullptr;
    void *r_tilde = nullptr;
    void *p = nullptr;
    void *v = nullptr;
    void *s = nullptr;
    void *t = nullptr;
    void *dot_pair_partials = nullptr;
    unsigned int *dot_pair_counter = nullptr;
    void *compact_ee_inv = nullptr;
    void *compact_oo_inv = nullptr;
    void *compact_oo = nullptr;
    // Optional operator/warm-start reuse cache (PYQCU_BISTABCG_OP_CACHE=1):
    // the null-vector builder calls the solver once per column with identical
    // operator pointers and a fixed warm-start x0, so the block-diagonal
    // probe, compact Clover packing and A*x0 can be computed once per build.
    void *ax0_cache = nullptr;
    const void *op_set_ptr = nullptr;
    const void *op_clover_ee_inv = nullptr;
    const void *op_clover_oo = nullptr;
    int op_block_diagonal = -1;
    const void *compact_src_ee_inv = nullptr;
    const void *compact_src_oo_inv = nullptr;
    const void *compact_src_oo = nullptr;
    const void *ax0_key_x = nullptr;
    const void *ax0_key_gauge = nullptr;
    const void *ax0_key_set = nullptr;
    const void *ax0_key_ee_inv = nullptr;
    const void *ax0_key_oo = nullptr;
    bool ax0_valid = false;
    bool valid = false;
  };
  SolverWorkspace *solver_workspace_ = nullptr;
  static SolverWorkspace *&_solver_workspace() {
    static thread_local SolverWorkspace *ws = nullptr;
    return ws;
  }
  static bool _op_cache_enabled() {
    const char *env = std::getenv("PYQCU_BISTABCG_OP_CACHE");
    if (env == nullptr || env[0] == '\0') return false;
    if (env[0] == '0' && env[1] == '\0') return false;
    return true;
  }
  static void clear_operator_cache() {
    SolverWorkspace *ws = _solver_workspace();
    if (ws == nullptr) return;
    ws->op_set_ptr = nullptr;
    ws->op_clover_ee_inv = nullptr;
    ws->op_clover_oo = nullptr;
    ws->op_block_diagonal = -1;
    ws->compact_src_ee_inv = nullptr;
    ws->compact_src_oo_inv = nullptr;
    ws->compact_src_oo = nullptr;
    ws->ax0_key_x = nullptr;
    ws->ax0_key_gauge = nullptr;
    ws->ax0_key_set = nullptr;
    ws->ax0_key_ee_inv = nullptr;
    ws->ax0_key_oo = nullptr;
    ws->ax0_valid = false;
  }
  static void _solver_destroy_workspace(SolverWorkspace *ws) {
    if (ws == nullptr) return;
    checkCudaErrors(cudaDeviceSynchronize());
    auto free_one = [](void **ptr) {
      if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
      }
    };
    free_one(&ws->b__o);
    free_one(&ws->r);
    free_one(&ws->r_tilde);
    free_one(&ws->p);
    free_one(&ws->v);
    free_one(&ws->s);
    free_one(&ws->t);
    free_one(&ws->dot_pair_partials);
    if (ws->dot_pair_counter != nullptr) {
      cudaFree(ws->dot_pair_counter);
      ws->dot_pair_counter = nullptr;
    }
    free_one(&ws->compact_ee_inv);
    free_one(&ws->compact_oo_inv);
    free_one(&ws->compact_oo);
    free_one(&ws->ax0_cache);
    ws->valid = false;
  }
  void _init() {
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=alloc_start\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    int device_index = 0;
    checkCudaErrors(cudaGetDevice(&device_index));
    SolverWorkspace *ws = _solver_workspace();
    if (ws == nullptr || !ws->valid || ws->device_index != device_index ||
        ws->lat_4dim != set_ptr->lat_4dim ||
        ws->lat_4dim_SC != set_ptr->lat_4dim_SC) {
      if (ws != nullptr) {
        _solver_destroy_workspace(ws);
        delete ws;
        ws = nullptr;
      }
      ws = new SolverWorkspace();
      ws->device_index = device_index;
      ws->lat_4dim = set_ptr->lat_4dim;
      ws->lat_4dim_SC = set_ptr->lat_4dim_SC;
      bool ok = true;
      auto alloc = [&](void **ptr, size_t bytes) {
        if (!ok) {
          *ptr = nullptr;
          return;
        }
        if (cudaMalloc(ptr, bytes) != cudaSuccess) {
          (void)cudaGetLastError();
          *ptr = nullptr;
          ok = false;
        }
      };
      const size_t vec_bytes =
          static_cast<size_t>(set_ptr->lat_4dim_SC) * sizeof(LatticeComplex<T>);
      alloc(&ws->b__o, vec_bytes);
      alloc(&ws->r, vec_bytes);
      alloc(&ws->r_tilde, vec_bytes);
      alloc(&ws->p, vec_bytes);
      alloc(&ws->v, vec_bytes);
      alloc(&ws->s, vec_bytes);
      alloc(&ws->t, vec_bytes);
      alloc(&ws->dot_pair_partials,
            2 * 1024 * sizeof(LatticeComplex<T>));
      if (ok) {
        if (cudaMalloc(reinterpret_cast<void **>(&ws->dot_pair_counter),
                       sizeof(unsigned int)) != cudaSuccess) {
          (void)cudaGetLastError();
          ws->dot_pair_counter = nullptr;
          ok = false;
        }
      }
      if (!ok) {
        _solver_destroy_workspace(ws);
        delete ws;
        checkCudaErrors(cudaErrorMemoryAllocation);
      }
      ws->valid = true;
      _solver_workspace() = ws;
    }
    solver_workspace_ = ws;
    b__o = ws->b__o;
    r = ws->r;
    r_tilde = ws->r_tilde;
    p = ws->p;
    v = ws->v;
    s = ws->s;
    t = ws->t;
    dot_pair_partials = ws->dot_pair_partials;
    dot_pair_counter = ws->dot_pair_counter;
    checkCudaErrors(cudaMemsetAsync(
        dot_pair_counter, 0, sizeof(unsigned int), set_ptr->stream));
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=alloc_end\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
  }
  void __init() {
    _refresh_parity();
    compact_clover_ = _compact_clover_enabled();
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=prepare_start if_input=%d\n",
             set_ptr->host_params[_NODE_RANK_], if_input);
      fflush(stdout);
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    if (if_input == 0) {
      checkCudaErrors(cudaMallocAsync(
          &x_o, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          set_ptr->stream));
      checkCudaErrors(cudaMallocAsync(
          &ans_e, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          set_ptr->stream));
      checkCudaErrors(cudaMallocAsync(
          &ans_o, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          set_ptr->stream));
      give_random_vals<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(ans_e,
                                                                        12138);
      give_random_vals<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(ans_o,
                                                                        83121);
      checkCudaErrors(cudaMallocAsync(
          &b_e, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          set_ptr->stream));
      checkCudaErrors(cudaMallocAsync(
          &b_o, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          set_ptr->stream));
      wilson_dslash.run_eo(set_ptr->device_vec0, ans_o, gauge);
      clover_dslash_ee.give(ans_e, set_ptr->device_vec2);
      bistabcg_give_b_e<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
              b_e, set_ptr->device_vec2, set_ptr->device_vec0, set_ptr->kappa(),
              set_ptr->device_vals);
      wilson_dslash.run_oe(set_ptr->device_vec1, ans_e, gauge);
      bistabcg_give_b_o<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
              b_o, ans_o, set_ptr->device_vec1, set_ptr->kappa(),
              set_ptr->device_vals);
    }
    if (if_input == 1 && compact_clover_) {
      // Pack the block-diagonal Clover matrices once per solve; every
      // give()/give_inv_subtract() then reads half the Clover bytes.  With
      // PYQCU_BISTABCG_OP_CACHE=1 and unchanged operator pointers the packed
      // workspace buffers from a previous solve are reused directly.
      const size_t compact_n =
          static_cast<size_t>(_LAT_COMPACT_SCSC_) * set_ptr->lat_4dim;
      const bool op_cache = _op_cache_enabled() && solver_workspace_ != nullptr;
      auto bind_compact = [&](LatticeCloverDslash<T> &wrapper,
                              const void *source, void **class_slot,
                              void **workspace_slot,
                              const void **cached_source) {
        if (!wrapper.block_diagonal_ || solver_workspace_ == nullptr) return;
        if (*workspace_slot == nullptr) {
          if (cudaMalloc(workspace_slot,
                         compact_n * sizeof(LatticeComplex<T>)) != cudaSuccess) {
            (void)cudaGetLastError();
            wrapper.clear_compact();
            return;
          }
          *cached_source = nullptr;
        }
        *class_slot = *workspace_slot;
        const bool reuse = op_cache && *cached_source != nullptr &&
                           *cached_source == source;
        if (!reuse) {
          pack_clover_compact<T, T>
              <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
                  source, *workspace_slot, set_ptr->device_params);
          checkCudaErrors(cudaGetLastError());
          *cached_source = op_cache ? source : nullptr;
        }
        wrapper.bind_compact(*workspace_slot);
      };
      bind_compact(clover_dslash_ee_inv, clover_ee_inv,
                   &compact_clover_ee_inv_ptr,
                   &solver_workspace_->compact_ee_inv,
                   &solver_workspace_->compact_src_ee_inv);
      if (symmetric_pc_) {
        bind_compact(clover_dslash_oo_inv, clover_oo_inv,
                     &compact_clover_oo_inv_ptr,
                     &solver_workspace_->compact_oo_inv,
                     &solver_workspace_->compact_src_oo_inv);
      } else {
        bind_compact(clover_dslash_oo, clover_oo, &compact_clover_oo_ptr,
                     &solver_workspace_->compact_oo,
                     &solver_workspace_->compact_src_oo);
      }
    }
    { // give b__o, x_o, rr
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      if (std::getenv("PYQCU_BISTABCG_ODD_ONLY") != nullptr) {
        // Null-builder inner solves supply an odd-only RHS (b_e == 0), so
        // b__o = b_o - kappa D_oe A_ee^{-1} b_e = b_o.  Skip the zero
        // even-half Clover/Gauge passes and copy b_o directly.
        checkCudaErrors(cudaMemcpyAsync(
            b__o, b_o, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
            cudaMemcpyDeviceToDevice, set_ptr->stream));
      } else {
        if (!even_pc_) {
          clover_dslash_ee_inv.give(b_e, set_ptr->device_vec2);
          if (debug) {
            printf("QCU_BISTABCG rank=%d stage=prepare_oe_start\n",
                   set_ptr->host_params[_NODE_RANK_]);
            fflush(stdout);
          }
          wilson_dslash.run_oe(set_ptr->device_vec0, set_ptr->device_vec2,
                               gauge);
        } else {
          // b__e = b_e + kappa D_eo (A_oo^{-1} b_o); b_e is the physical odd
          // RHS, b_o the physical even RHS in even-PC mode.
          clover_dslash_oo_inv.give(b_e, set_ptr->device_vec2);
          wilson_dslash.run_eo(set_ptr->device_vec0, set_ptr->device_vec2,
                               gauge);
        }
        if (debug) {
          printf("QCU_BISTABCG rank=%d stage=prepare_oe_end\n",
                 set_ptr->host_params[_NODE_RANK_]);
          fflush(stdout);
        }
        bistabcg_give_b__o<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
                b__o, b_o, set_ptr->device_vec0, set_ptr->kappa(),
                set_ptr->device_vals);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    }
    if (symmetric_pc_) {
      // Preconditioned RHS: odd mode A_oo^{-1} b__o; even mode A_ee^{-1} b__e.
      if (even_pc_) {
        clover_dslash_ee_inv.give(b__o, set_ptr->device_vec2);
      } else {
        clover_dslash_oo_inv.give(b__o, set_ptr->device_vec2);
      }
      checkCudaErrors(cudaMemcpyAsync(
          b__o, set_ptr->device_vec2,
          set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToDevice, set_ptr->stream));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    }
    if (if_input == 0) {
      checkCudaErrors(cudaFreeAsync(b_e, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(b_o, set_ptr->stream));
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=prepare_end\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
  }
  // Full-site Clover-Dirac matvec of the operator run() solves (A, not the
  // Schur complement):
  //   out_e = A_ee v_e - kappa D_eo v_o
  //   out_o = A_oo v_o - kappa D_oe v_e
  // A is a single-hop operator in 4D; this entry is the fine operator of the
  // full-operator Legacy MG (U1 option 4, 9-block Galerkin assembly).
  void dirac_full(void *fermion_out, void *fermion_in) {
    const T kappa = set_ptr->kappa();
    LatticeComplex<T> *in = static_cast<LatticeComplex<T> *>(fermion_in);
    LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(fermion_out);
    const size_t n = static_cast<size_t>(set_ptr->lat_4dim_SC);
    void *in_e = in;
    void *in_o = in + n;
    void *out_e = out;
    void *out_o = out + n;
    // Even row: A_ee v_e - kappa D_eo v_o.
    wilson_dslash.run_eo(set_ptr->device_vec0, in_o, gauge);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    clover_dslash_ee.give_with_subtract(in_e, set_ptr->device_vec0, out_e,
                                        kappa);
    // Odd row: A_oo v_o - kappa D_oe v_e.
    wilson_dslash.run_oe(set_ptr->device_vec1, in_e, gauge);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    clover_dslash_oo.give_with_subtract(in_o, set_ptr->device_vec1, out_o,
                                        kappa);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    err = cudaGetLastError();
    checkCudaErrors(err);
  }
  void dslash(void *fermion_out, void *fermion_in) {
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=dslash_start\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
    const T kappa = set_ptr->kappa();
    if (even_pc_) {
      // M_even = I - kappa^2 A_ee^{-1} D_eo A_oo^{-1} D_oe.
      wilson_dslash.run_oe(set_ptr->device_vec0, fermion_in, gauge);
      clover_dslash_oo_inv.give(set_ptr->device_vec0);
      wilson_dslash.run_eo(set_ptr->device_vec1, set_ptr->device_vec0, gauge);
      clover_dslash_ee_inv.give_inv_subtract(
          fermion_in, set_ptr->device_vec1, fermion_out, kappa * kappa);
      if (debug) {
        printf("QCU_BISTABCG rank=%d stage=dslash_end\n",
               set_ptr->host_params[_NODE_RANK_]);
        fflush(stdout);
      }
      return;
    }
    // A_oo*src_o-set_ptr->kappa()**2*dslash_oe*A_ee^-1*(dslash_eo(src_o))
    if (wilson_dslash.single_rank() && symmetric_pc_) {
      // Single-rank complete kernels fuse D_eo/A_ee^{-1} and D_oe/A_oo^{-1};
      // one element-wise subtract kernel finishes M_sym (3 kernels instead of
      // 4, same arithmetic).
      wilson_dslash.run_eo_clover(set_ptr->device_vec0, fermion_in, gauge,
                                  clover_dslash_ee_inv.clover,
                                  clover_dslash_ee_inv.block_diagonal_);
      wilson_dslash.run_oe_clover(set_ptr->device_vec1, set_ptr->device_vec0,
                                  gauge, clover_dslash_oo_inv.clover,
                                  clover_dslash_oo_inv.block_diagonal_);
      bistabcg_give_dest_o<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
              fermion_out, fermion_in, set_ptr->device_vec1, kappa,
              set_ptr->device_vals);
      checkCudaErrors(cudaGetLastError());
    } else {
      if (wilson_dslash.single_rank() && sizeof(T) == sizeof(float)) {
        wilson_dslash.run_eo_clover(set_ptr->device_vec0, fermion_in, gauge,
                                    clover_dslash_ee_inv.clover,
                                    clover_dslash_ee_inv.block_diagonal_);
      } else {
        wilson_dslash.run_eo(set_ptr->device_vec0, fermion_in, gauge);
        clover_dslash_ee_inv.give(set_ptr->device_vec0);
      }
      wilson_dslash.run_oe(set_ptr->device_vec1, set_ptr->device_vec0, gauge);
      if (symmetric_pc_) {
        // M_sym in = in - kappa^2 A_oo^{-1} D_oe A_ee^{-1} D_eo in.
        clover_dslash_oo_inv.give_inv_subtract(
            fermion_in, set_ptr->device_vec1, fermion_out, kappa * kappa);
      } else {
        clover_dslash_oo.give_with_subtract(
            fermion_in, set_ptr->device_vec1, fermion_out, kappa * kappa);
      }
    }
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=dslash_end\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
  }
  void prepare(void *compact_rhs, const void *full_rhs) {
    const size_t n = static_cast<size_t>(set_ptr->lat_4dim_SC);
    const LatticeComplex<T> *rhs =
        static_cast<const LatticeComplex<T> *>(full_rhs);
    const void *rhs_even = rhs;
    const void *rhs_odd = rhs + n;
    clover_dslash_ee_inv.give(rhs_even, set_ptr->device_vec2);
    wilson_dslash.run_oe(set_ptr->device_vec0, set_ptr->device_vec2, gauge);
    bistabcg_give_b__o<T>
        <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
            compact_rhs, const_cast<void *>(rhs_odd), set_ptr->device_vec0,
            set_ptr->kappa(), set_ptr->device_vals);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void reconstruct(void *full_out, const void *full_rhs,
                   const void *target_odd) {
    const size_t n = static_cast<size_t>(set_ptr->lat_4dim_SC);
    LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(full_out);
    const LatticeComplex<T> *rhs =
        static_cast<const LatticeComplex<T> *>(full_rhs);
    checkCudaErrors(cudaMemcpyAsync(
        out + n, target_odd, n * sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToDevice, set_ptr->stream));
    checkCudaErrors(cudaMemcpyAsync(
        set_ptr->device_vec0, rhs, n * sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToDevice, set_ptr->stream));
    wilson_dslash.run_eo(set_ptr->device_vec1,
                         const_cast<void *>(target_odd), gauge);
    LatticeComplex<T> kappa(set_ptr->kappa(), (T)0);
    CUBLAS_CHECK(_cublasAxpy<T>(
        set_ptr->cublasH, static_cast<int>(n), &kappa,
        set_ptr->device_vec1, 1, set_ptr->device_vec0, 1));
    clover_dslash_ee_inv.give(set_ptr->device_vec0);
    checkCudaErrors(cudaMemcpyAsync(
        out, set_ptr->device_vec0, n * sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToDevice, set_ptr->stream));
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  void _run_init() {
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=run_init_start\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    give_1zero<T><<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _tmp0_);
    give_1zero<T><<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _tmp1_);
    give_1one<T>
        <<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _rho_prev_);
    give_1zero<T><<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _rho_);
    give_1one<T><<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _alpha_);
    give_1one<T><<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _omega_);
    give_1zero<T>
        <<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _send_tmp_);
    give_1zero<T>
        <<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _norm2_tmp_);
    give_1zero<T>
        <<<1, 1, 0, set_ptr->stream>>>(set_ptr->device_vals, _diff2_tmp_);
    give_custom_vals<T>
        <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(v, 0.0,
                                                                      0.0);
    give_custom_vals<T>
        <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(p, 0.0,
                                                                      0.0);
    if(set_ptr->host_params[_MG_USE_INIT_GUESS_]){
      // dev87 S3: warm start -- preserve the x0 pre-filled by the caller in the
      // odd half of fermion_out (matching QUDA use_init_guess; r is computed
      // honestly by dslash+give_rr below).  With PYQCU_BISTABCG_OP_CACHE=1
      // and a fixed operator/x0 the A*x0 product is cached across columns.
      const bool op_cache = _op_cache_enabled() && solver_workspace_ != nullptr;
      const size_t vec_bytes =
          static_cast<size_t>(set_ptr->lat_4dim_SC) * sizeof(LatticeComplex<T>);
      bool ax0_hit = false;
      if (op_cache) {
        SolverWorkspace *ws = solver_workspace_;
        if (ws->ax0_valid && ws->ax0_cache != nullptr &&
            ws->ax0_key_x == x_o && ws->ax0_key_gauge == gauge &&
            ws->ax0_key_set == static_cast<const void *>(set_ptr) &&
            ws->ax0_key_ee_inv == clover_ee_inv &&
            ws->ax0_key_oo == clover_oo) {
          checkCudaErrors(cudaMemcpyAsync(r, ws->ax0_cache, vec_bytes,
                                          cudaMemcpyDeviceToDevice,
                                          set_ptr->stream));
          ax0_hit = true;
        }
      }
      if (!ax0_hit) {
        dslash(r, x_o);
        if (op_cache) {
          SolverWorkspace *ws = solver_workspace_;
          if (ws->ax0_cache == nullptr) {
            if (cudaMalloc(&ws->ax0_cache, vec_bytes) != cudaSuccess) {
              (void)cudaGetLastError();
              ws->ax0_cache = nullptr;
            }
          }
          if (ws->ax0_cache != nullptr) {
            checkCudaErrors(cudaMemcpyAsync(ws->ax0_cache, r, vec_bytes,
                                            cudaMemcpyDeviceToDevice,
                                            set_ptr->stream));
            ws->ax0_key_x = x_o;
            ws->ax0_key_gauge = gauge;
            ws->ax0_key_set = static_cast<const void *>(set_ptr);
            ws->ax0_key_ee_inv = clover_ee_inv;
            ws->ax0_key_oo = clover_oo;
            ws->ax0_valid = true;
          }
        }
      }
      if (debug) {
        printf("QCU_BISTABCG rank=%d stage=run_init_after_dslash\n",
               set_ptr->host_params[_NODE_RANK_]);
        fflush(stdout);
      }
      bistabcg_give_rr<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
              r, b__o, r_tilde, set_ptr->device_vals);
    } else {
      // Match QUDA's zero initial guess (use_init_guess=NO).  A zero x0 makes
      // A*x0 identically zero (linear homogeneous hopping/Clover operator), so
      // r = b__o - 0 = b__o without spending a full c128 dslash on a zero
      // field.  Keep both r and the shadow residual identical to b__o.
      give_custom_vals<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->stream>>>(
              x_o, 0.0, 0.0);
      const size_t bytes = static_cast<size_t>(set_ptr->lat_4dim_SC) *
                           sizeof(LatticeComplex<T>);
      checkCudaErrors(cudaMemcpyAsync(
          r, b__o, bytes, cudaMemcpyDeviceToDevice, set_ptr->stream));
      checkCudaErrors(cudaMemcpyAsync(
          r_tilde, b__o, bytes, cudaMemcpyDeviceToDevice, set_ptr->stream));
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=run_init_end\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
  }
  void init(void *_x, void *_b, void *_gauge, void *_clover_ee,
            void *_clover_oo, void *_clover_ee_inv, void *_clover_oo_inv) {
    _init();
    if_input = 1;
    gauge = _gauge;
    clover_ee = _clover_ee;
    clover_oo = _clover_oo;
    clover_ee_inv = _clover_ee_inv;
    clover_oo_inv = _clover_oo_inv;
    clover_dslash_ee.init(clover_ee);
    clover_dslash_oo.init(clover_oo);
    clover_dslash_ee_inv.init(clover_ee_inv);
    clover_dslash_oo_inv.init(clover_oo_inv);
    bool clover_block_diagonal = false;
    const bool op_cache = _op_cache_enabled() && solver_workspace_ != nullptr;
    if (op_cache && solver_workspace_->op_block_diagonal >= 0 &&
        solver_workspace_->op_set_ptr == static_cast<const void *>(set_ptr) &&
        solver_workspace_->op_clover_ee_inv == clover_ee_inv &&
        solver_workspace_->op_clover_oo == clover_oo) {
      clover_block_diagonal = solver_workspace_->op_block_diagonal != 0;
    } else {
      clover_block_diagonal = clover_schur_matrices_block_diagonal(
          clover_ee_inv, clover_oo, set_ptr);
      if (op_cache) {
        solver_workspace_->op_set_ptr = static_cast<const void *>(set_ptr);
        solver_workspace_->op_clover_ee_inv = clover_ee_inv;
        solver_workspace_->op_clover_oo = clover_oo;
        solver_workspace_->op_block_diagonal = clover_block_diagonal ? 1 : 0;
      }
    }
    clover_dslash_ee_inv.block_diagonal_ = clover_block_diagonal;
    clover_dslash_oo.block_diagonal_ = clover_block_diagonal;
    clover_dslash_oo_inv.block_diagonal_ = clover_block_diagonal;
    _refresh_parity();
    if (even_pc_) {
      // x_o/r/p/v/s/t always denote the solver-parity fields; x_e/b_e denote
      // the complementary parity used for reconstruction / Schur elimination.
      x_e = ((static_cast<LatticeComplex<T> *>(_x)) + set_ptr->lat_4dim_SC);
      x_o = _x;
      b_e = ((static_cast<LatticeComplex<T> *>(_b)) + set_ptr->lat_4dim_SC);
      b_o = _b;
    } else {
      x_e = _x;
      x_o = ((static_cast<LatticeComplex<T> *>(_x)) + set_ptr->lat_4dim_SC);
      b_e = _b;
      b_o = ((static_cast<LatticeComplex<T> *>(_b)) + set_ptr->lat_4dim_SC);
    }
    __init();
    _run_init();
  }
  void init(void *_gauge, void *_clover_ee, void *_clover_oo,
            void *_clover_ee_inv, void *_clover_oo_inv) {
    gauge = _gauge;
    clover_ee = _clover_ee;
    clover_oo = _clover_oo;
    clover_ee_inv = _clover_ee_inv;
    clover_oo_inv = _clover_oo_inv;
    clover_dslash_ee.init(clover_ee);
    clover_dslash_oo.init(clover_oo);
    clover_dslash_ee_inv.init(clover_ee_inv);
    clover_dslash_oo_inv.init(clover_oo_inv);
  }
  void _dot_mpi(void *vec0, void *vec1, const int vals_index,
                const int stream_index) {
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=dot_start vals=%d stream=%d\n",
             set_ptr->host_params[_NODE_RANK_], vals_index, stream_index);
      fflush(stdout);
    }
    // dest(val) = _dot(A,B)
    cudaStream_t stream = stream_index == kMainStream
                              ? set_ptr->stream
                              : set_ptr->streams[stream_index];
    cublasHandle_t cublas_handle = stream_index == kMainStream
                                       ? set_ptr->cublasH
                                       : set_ptr->cublasHs[stream_index];
    CUBLAS_CHECK(_cublasDot<T>(
        cublas_handle, set_ptr->lat_4dim_SC, vec0, 1, vec1, 1,
        ((static_cast<LatticeComplex<T> *>(set_ptr->device_vals)) +
         _send_tmp_)));
    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (comm_size == 1) {
      // A local reduction is not an MPI collective.  Keep the scalar on the
      // device for subsequent kernels and only mirror the values consumed by
      // the host-side stopping check (or verbose diagnostics).
      checkCudaErrors(cudaMemcpyAsync(
          ((static_cast<LatticeComplex<T> *>(set_ptr->device_vals)) +
           vals_index),
          ((static_cast<LatticeComplex<T> *>(set_ptr->device_vals)) +
           _send_tmp_),
          sizeof(LatticeComplex<T>), cudaMemcpyDeviceToDevice, stream));
      if (vals_index == _norm2_tmp_ || vals_index == _diff2_tmp_ ||
          set_ptr->host_params[_VERBOSE_]) {
        checkCudaErrors(cudaMemcpyAsync(
            ((static_cast<LatticeComplex<T> *>(host_vals)) + vals_index),
            ((static_cast<LatticeComplex<T> *>(set_ptr->device_vals)) +
             vals_index),
            sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, stream));
        checkCudaErrors(cudaStreamSynchronize(stream));
      }
      return;
    }
    checkCudaErrors(cudaMemcpyAsync(
        ((static_cast<LatticeComplex<T> *>(host_vals)) + _send_tmp_),
        ((static_cast<LatticeComplex<T> *>(set_ptr->device_vals)) + _send_tmp_),
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=dot_allreduce vals=%d\n",
             set_ptr->host_params[_NODE_RANK_], vals_index);
      fflush(stdout);
    }
    _MPI_Allreduce<T>(
        ((static_cast<LatticeComplex<T> *>(host_vals)) + _send_tmp_),
        ((static_cast<LatticeComplex<T> *>(host_vals)) + vals_index), 2,
        MPI_SUM, MPI_COMM_WORLD);
    checkCudaErrors(cudaMemcpyAsync(
        ((static_cast<LatticeComplex<T> *>(set_ptr->device_vals)) + vals_index),
        ((static_cast<LatticeComplex<T> *>(host_vals)) + vals_index),
        sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice,
        stream));
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=dot_end vals=%d\n",
             set_ptr->host_params[_NODE_RANK_], vals_index);
      fflush(stdout);
    }
  }
  void _dot(void *vec0, void *vec1, const int vals_index,
            const int stream_index) {
    _dot_mpi(vec0, vec1, vals_index, stream_index);
  }
  // Two local dots (left0^H right0 and left1^H right1) followed by one host
  // round trip and one merged MPI_Allreduce of both complex scalars.  The
  // local dots use the same cuBLAS calls as _dot_mpi (same operands and
  // summation order), so the merged reduction preserves the single-dot
  // numerical results while halving the synchronisation/allreduce round trips.
  void _dot_pair_mpi(const void *left0, const void *right0,
                     const int vals_index0, const void *left1,
                     const void *right1, const int vals_index1,
                     const int stream_index) {
    cudaStream_t stream = stream_index == kMainStream
                              ? set_ptr->stream
                              : set_ptr->streams[stream_index];
    cublasHandle_t cublas_handle = stream_index == kMainStream
                                       ? set_ptr->cublasH
                                       : set_ptr->cublasHs[stream_index];
    LatticeComplex<T> *vals =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    CUBLAS_CHECK(_cublasDot<T>(
        cublas_handle, set_ptr->lat_4dim_SC, left0, 1,
        right0, 1, vals + vals_index0));
    CUBLAS_CHECK(_cublasDot<T>(
        cublas_handle, set_ptr->lat_4dim_SC, left1, 1,
        right1, 1, vals + vals_index1));
    LatticeComplex<T> reduce_send[2];
    LatticeComplex<T> reduce_recv[2];
    checkCudaErrors(cudaMemcpyAsync(
        &reduce_send[0], vals + vals_index0, sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaMemcpyAsync(
        &reduce_send[1], vals + vals_index1, sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaStreamSynchronize(stream));
    _MPI_Allreduce<T>(reduce_send, reduce_recv, 4, MPI_SUM, MPI_COMM_WORLD);
    LatticeComplex<T> *host =
        static_cast<LatticeComplex<T> *>(host_vals);
    host[vals_index0] = reduce_recv[0];
    host[vals_index1] = reduce_recv[1];
    checkCudaErrors(cudaMemcpyAsync(
        vals + vals_index0, host + vals_index0, sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, stream));
    checkCudaErrors(cudaMemcpyAsync(
        vals + vals_index1, host + vals_index1, sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, stream));
  }
  void _diff2(void *x, void *ans) { // there is a bug
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    _dot(ans, ans, _norm2_tmp_, _a_);
    bistabcg_give_diff2<T>
        <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->streams[_a_]>>>(
            x, ans, set_ptr->device_vec0, set_ptr->device_vals);
    _dot(set_ptr->device_vec0, set_ptr->device_vec0, _diff2_tmp_, _a_);
    bistabcg_give_1diff2<T>
        <<<1, 1, 0, set_ptr->streams[_a_]>>>(set_ptr->device_vals);
    print_vals(0);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
  }
  void print_vals(int loop = 0) {
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    checkCudaErrors(cudaMemcpyAsync(
        (static_cast<LatticeComplex<T> *>(host_vals)),
        (static_cast<LatticeComplex<T> *>(set_ptr->device_vals)),
        _vals_size_ * sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    std::cout << "######TIME  :" << set_ptr->get_time() << "######" << std::endl
              << "##RANK      :" << set_ptr->host_params[_NODE_RANK_]
              << std::endl
              << "##LOOP      :" << loop << std::endl
              << "##tmp0      :" << host_vals[_tmp0_] << std::endl
              << "##tmp1      :" << host_vals[_tmp1_] << std::endl
              << "##rho_prev  :" << host_vals[_rho_prev_] << std::endl
              << "##rho       :" << host_vals[_rho_] << std::endl
              << "##alpha     :" << host_vals[_alpha_] << std::endl
              << "##beta      :" << host_vals[_beta_] << std::endl
              << "##omega     :" << host_vals[_omega_] << std::endl
              << "##send_tmp  :" << host_vals[_send_tmp_] << std::endl
              << "##norm2_tmp :" << host_vals[_norm2_tmp_] << std::endl
              << "##diff2_tmp  :" << host_vals[_diff2_tmp_] << std::endl
              << "##lat_4dim  :" << host_vals[_lat_4dim_] << std::endl;
    // exit(1);
  }
  // Single-rank c128 BiCGStab loop shared by the default path and the mixed
  // precision c128 polish.  Expects r/r_tilde to hold the current residual,
  // p/v = 0 and the scalar slots at their restart values; returns the number
  // of iterations actually executed.
  int _fast_loop(int iteration_budget, T rhs_norm2, T stop_tolerance2) {
    // The reference iteration below uses five CUDA streams and several
    // host drains per iteration.  Single-rank solves do not need those
    // cross-stream synchronization points: queue reductions, scalar
    // updates, dslash applications and vector updates on the main stream.
    // Check the stopping norm every two iterations; this halves host
    // synchronizations while preserving the BiCGStab trajectory.
    cudaStream_t stream = set_ptr->stream;
    LatticeComplex<T> *vals =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    const int vector_count = static_cast<int>(set_ptr->lat_4dim_SC);
    int device_index = 0;
    int sm_count = 0;
    int active_blocks_per_sm = 0;
    checkCudaErrors(cudaGetDevice(&device_index));
    checkCudaErrors(cudaDeviceGetAttribute(
        &sm_count, cudaDevAttrMultiProcessorCount, device_index));
    checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm,
        bistabcg_dot_pair_complete<T, 256>, 256, 0));
    int block_cap = sm_count * active_blocks_per_sm;
    if (block_cap > 1024) block_cap = 1024;
    if (block_cap < 1) block_cap = 1;
    int dot_pair_blocks =
        (vector_count + 256 * 8 - 1) / (256 * 8);
    if (dot_pair_blocks > block_cap) dot_pair_blocks = block_cap;
    if (dot_pair_blocks < 1) dot_pair_blocks = 1;
    auto dot_complete = [&](const void *left, const void *right,
                            LatticeComplex<T> *result) {
      bistabcg_dot_complete<T, 256>
          <<<dot_pair_blocks, 256, 0, stream>>>(
              static_cast<const LatticeComplex<T> *>(left),
              static_cast<const LatticeComplex<T> *>(right), vector_count,
              dot_pair_blocks,
              static_cast<LatticeComplex<T> *>(dot_pair_partials), result,
              dot_pair_counter);
      checkCudaErrors(cudaGetLastError());
    };
    constexpr int convergence_chunk = 2;
    int completed = 0;
    for (int loop = 0; loop < iteration_budget;) {
      const int remaining = iteration_budget - loop;
      const int chunk =
          remaining < convergence_chunk ? remaining : convergence_chunk;
      for (int inner = 0; inner < chunk; ++inner) {
        completed = loop + inner + 1;
        dot_complete(r_tilde, r, vals + _rho_);
        bistabcg_give_1beta_rp<T><<<1, 1, 0, stream>>>(vals);
        bistabcg_give_p<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
                p, r, v, vals);
        dslash(v, p);
        dot_complete(r_tilde, v, vals + _tmp0_);
        bistabcg_give_1alpha<T><<<1, 1, 0, stream>>>(vals);
        bistabcg_give_s<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
                s, r, v, vals);
        dslash(t, s);
        bistabcg_dot_pair_complete<T, 256>
            <<<dot_pair_blocks, 256, 0, stream>>>(
                static_cast<const LatticeComplex<T> *>(t),
                static_cast<const LatticeComplex<T> *>(s),
                static_cast<const LatticeComplex<T> *>(t), vector_count,
                dot_pair_blocks,
                static_cast<LatticeComplex<T> *>(dot_pair_partials),
                vals + _tmp0_, vals + _tmp1_, dot_pair_counter);
        checkCudaErrors(cudaGetLastError());
        bistabcg_give_1omega<T><<<1, 1, 0, stream>>>(vals);
        bistabcg_give_r_x<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
                r, x_o, p, s, t, vals);
        if (inner == chunk - 1) {
          dot_complete(r, r, vals + _norm2_tmp_);
        }
      }
      loop += chunk;
      checkCudaErrors(cudaMemcpyAsync(
          host_vals + _norm2_tmp_, vals + _norm2_tmp_,
          sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, stream));
      checkCudaErrors(cudaStreamSynchronize(stream));

      if (host_vals[_norm2_tmp_]._data.x < stop_tolerance2 ||
          loop == iteration_budget) {
        std::cout << "##RANK:" << set_ptr->host_params[_NODE_RANK_]
                  << "##LOOP:" << loop - 1
                  << "##Residual(norm2):" << host_vals[_norm2_tmp_]
                  << "##Relative(norm2):"
                  << host_vals[_norm2_tmp_]._data.x / rhs_norm2
                  << std::endl;
        break;
      }
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
    return completed;
  }

  // c64 Krylov recursion + c128 solution / true-residual reliable updates.
  // Returns the number of c64 iterations executed; mixed_converged /
  // mixed_broken report how the loop ended (x_o and r = b - A x_o are always
  // left in a consistent state for the caller / c128 polish).
  int _run_mixed(int iteration_budget, double stop_tolerance2,
                 double rhs_norm2) {
    cudaStream_t stream = set_ptr->stream;
    const size_t vec_n = static_cast<size_t>(set_ptr->lat_4dim_SC);
    LatticeComplex<float> *vals64 =
        static_cast<LatticeComplex<float> *>(m64_set->device_vals);
    LatticeComplex<T> *vals =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    const int interval = _mixed_interval();
    const double delta = _mixed_delta();
    const double delta_norm2 = delta * delta;
    // c64 representational floor, relative to the Schur RHS: once the sloppy
    // residual reaches it, another c64 iteration cannot buy anything and a
    // reliable update (true residual + restart) is due.
    const double eps32 =
        static_cast<double>(std::numeric_limits<float>::epsilon());
    const bool legacy_floor =
        std::getenv("PYQCU_CLOVER_BISTABCG_FLOOR_LEGACY") != nullptr;
    double trigger_factor = 1.0;
    if (const char *env = std::getenv("PYQCU_CLOVER_BISTABCG_MIXED_TRIGGER")) {
      const double value = std::atof(env);
      if (value > 0.0) trigger_factor = value;
    }
    const double inner_stop_tolerance2 = stop_tolerance2 * trigger_factor;
    // _run_init() left the c128 residual (and r_tilde) of the starting x_o.
    // With QUDA's zero initial guess r == b__o, whose norm is rhs_norm2: avoid
    // re-reducing it with a dot+MPI round trip.  Warm starts still measure
    // ||r||^2 explicitly.
    double initial_norm2 = static_cast<double>(rhs_norm2);
    if (set_ptr->host_params[_MG_USE_INIT_GUESS_] != 0 || !std::isfinite(initial_norm2)) {
      _mixed_dot128(r, r, vals + _norm2_tmp_);
      checkCudaErrors(cudaMemcpyAsync(
          host_vals + _norm2_tmp_, vals + _norm2_tmp_,
          sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, stream));
      checkCudaErrors(cudaStreamSynchronize(stream));
      initial_norm2 = static_cast<double>(host_vals[_norm2_tmp_]._data.x);
    }
    if (std::isfinite(initial_norm2) && initial_norm2 < stop_tolerance2) {
      mixed_converged = true;
      return 0;
    }
    double ref_norm2 = std::isfinite(initial_norm2) ? initial_norm2 : 0.0;
    double last_reliable_norm2 = initial_norm2;
    int stagnant_updates = 0;
    _mixed_cast_to_64(m64_r, r, vec_n);
    checkCudaErrors(cudaMemcpyAsync(
        m64_r_tilde, m64_r, vec_n * sizeof(LatticeComplex<float>),
        cudaMemcpyDeviceToDevice, stream));
    int total = 0;
    bool first_chunk = true;
    while (total < iteration_budget && !mixed_converged && !mixed_broken) {
      if (!first_chunk) {
        // Reliable update: replace the sloppy residual by the newly cast true
        // residual, but keep the Krylov directions p/v, the fixed shadow
        // r_tilde and the BiCGStab scalars.  QUDA's reliable update continues
        // the BiCGStab recurrence after refreshing r; restarting p=v=0 and
        // resetting rho/alpha/omega every chunk costs ~2x iterations (L24 r4:
        // 42 c64 iterations vs QUDA's 22).
        _mixed_cast_to_64(m64_r, r, vec_n);
      }
      if (first_chunk) {
        give_custom_vals<float>
            <<<m64_set->gridDim, m64_set->blockDim, 0, stream>>>(m64_p, 0.0,
                                                                 0.0);
        give_custom_vals<float>
            <<<m64_set->gridDim, m64_set->blockDim, 0, stream>>>(m64_v, 0.0,
                                                                 0.0);
        give_1one<float><<<1, 1, 0, stream>>>(vals64, _rho_prev_);
        give_1zero<float><<<1, 1, 0, stream>>>(vals64, _rho_);
        give_1one<float><<<1, 1, 0, stream>>>(vals64, _alpha_);
        give_1one<float><<<1, 1, 0, stream>>>(vals64, _omega_);
        first_chunk = false;
      }
      const int chunk_iters = interval < iteration_budget - total
                                  ? interval
                                  : iteration_budget - total;
      // Relative c64 floor uses the current chunk's residual magnitude
      // (ref_norm2) rather than the original RHS norm; the old constant floor
      // forced a reliable update every 2-4 iterations after the first restart.
      const double floor_base = legacy_floor ? rhs_norm2 : ref_norm2;
      const double floor_norm2 = 16.0 * eps32 * eps32 * floor_base;
      const double trigger_norm2 = inner_stop_tolerance2 > floor_norm2
                                       ? inner_stop_tolerance2
                                       : floor_norm2;
      // Snapshot the c128 solution at the chunk start so a non-finite chunk
      // can roll back.  T t is scratch for the c128 polish (_fast_loop and
      // _run_distributed_c128 overwrite it with dslash(t, s) before reading),
      // so T p/v and the T scalars stay in their post-_run_init restart state.
      checkCudaErrors(cudaMemcpyAsync(
          t, x_o, vec_n * sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToDevice, stream));
      bool chunk_finite = true;
      for (int inner = 0; inner < chunk_iters; ++inner) {
        ++total;
        _mixed_dot64(m64_r_tilde, m64_r, vals64 + _rho_);
        bistabcg_give_1beta_rp<float><<<1, 1, 0, stream>>>(vals64);
        bistabcg_give_p<float>
            <<<m64_set->gridDim, m64_set->blockDim, 0, stream>>>(
                m64_p, m64_r, m64_v, vals64);
        _mixed_dslash64(m64_v, m64_p);
        _mixed_dot64(m64_r_tilde, m64_v, vals64 + _tmp0_);
        bistabcg_give_1alpha<float><<<1, 1, 0, stream>>>(vals64);
        bistabcg_give_s<float>
            <<<m64_set->gridDim, m64_set->blockDim, 0, stream>>>(
                m64_s, m64_r, m64_v, vals64);
        _mixed_dslash64(m64_t, m64_s);
        _mixed_dot_pair64(m64_t, m64_s, m64_t,
                          vals64 + _tmp0_, vals64 + _tmp1_);
        bistabcg_give_1omega<float><<<1, 1, 0, stream>>>(vals64);
        // Update the single-precision residual and directions, but accumulate
        // the solution correction directly in c128 (matches QUDA's double
        // solution accumulator and avoids float chunk-sum rounding).
        bistabcg_give_r_x_mixed<double, float>
            <<<m64_set->gridDim, m64_set->blockDim, 0, stream>>>(
                m64_r, x_o, m64_p, m64_s, m64_t, vals64);
        if ((inner & 1) == 1 || inner == chunk_iters - 1) {
          _mixed_dot64(m64_r, m64_r, vals64 + _norm2_tmp_);
          // QUDA reliable_delta semantics: refresh the true residual as soon
          // as the sloppy residual has dropped by delta since the last
          // restart, or has reached the c64 floor / the c128 target.
          LatticeComplex<float> host_norm64(0.0f, 0.0f);
          checkCudaErrors(cudaMemcpyAsync(
              &host_norm64, vals64 + _norm2_tmp_,
              sizeof(LatticeComplex<float>), cudaMemcpyDeviceToHost,
              stream));
          checkCudaErrors(cudaStreamSynchronize(stream));
          const double norm64 = static_cast<double>(host_norm64._data.x);
          if (!std::isfinite(norm64)) {
            chunk_finite = false;
            break;
          }
          if (norm64 < trigger_norm2 || norm64 < delta_norm2 * ref_norm2)
            break;
        }
      }
      if (!chunk_finite) {
        // Reject the chunk: restore the chunk-start c128 solution from T t
        // (x_o now accumulates every c64 iteration directly in c128) and
        // rebuild the consistent residual for the c128 polish.
        checkCudaErrors(cudaMemcpyAsync(
            x_o, t, vec_n * sizeof(LatticeComplex<T>),
            cudaMemcpyDeviceToDevice, stream));
        dslash(r, x_o);
        bistabcg_give_rr<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
                r, b__o, r_tilde, vals);
        mixed_broken = true;
        break;
      }
      // Reliable update: x_o already contains every accepted single-precision
      // correction in double; recompute the true residual with the c128
      // operator.  Stopping is decided only here.
      dslash(r, x_o);
      bistabcg_give_rr<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
              r, b__o, r_tilde, vals);
      _mixed_dot128(r, r, vals + _norm2_tmp_);
      checkCudaErrors(cudaMemcpyAsync(
          host_vals + _norm2_tmp_, vals + _norm2_tmp_,
          sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, stream));
      checkCudaErrors(cudaStreamSynchronize(stream));
      ++mixed_reliable_updates;
      const double true_norm2 =
          static_cast<double>(host_vals[_norm2_tmp_]._data.x);
      if (_mixed_verbose() && set_ptr->host_params[_NODE_RANK_] == 0) {
        printf("PYQCU::QCU::BISTABCG::\n mixed_update iters=%d updates=%d "
               "true_norm2=%.9e rel=%.6e\n",
               total, mixed_reliable_updates, true_norm2,
               rhs_norm2 > 0.0 ? true_norm2 / rhs_norm2 : true_norm2);
        fflush(stdout);
      }
      if (!std::isfinite(true_norm2)) {
        // Roll the correction back to the chunk-start snapshot (T t) and let
        // the c128 polish finish from the last good solution.
        checkCudaErrors(cudaMemcpyAsync(
            x_o, t, vec_n * sizeof(LatticeComplex<T>),
            cudaMemcpyDeviceToDevice, stream));
        dslash(r, x_o);
        bistabcg_give_rr<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
                r, b__o, r_tilde, vals);
        checkCudaErrors(cudaStreamSynchronize(stream));
        mixed_broken = true;
        break;
      }
      if (true_norm2 < stop_tolerance2) {
        mixed_converged = true;
        break;
      }
      // Two consecutive reliable updates that buy <10% mean the sloppy inner
      // solve can no longer refine x: hand the rest to the c128 polish.
      if (true_norm2 > 0.9 * last_reliable_norm2) {
        ++stagnant_updates;
      } else {
        stagnant_updates = 0;
      }
      last_reliable_norm2 = true_norm2;
      ref_norm2 = true_norm2;
      if (stagnant_updates >= 2) {
        mixed_broken = true;
        break;
      }
    }
    return total;
  }

  // NOTE (2026-12-16): verifying/refreshing the true residual before accepting
  // convergence (including precheck factors 4/16/64) does not reduce iterations
  // on L24/L32/L48 and only adds one dslash+dot; recursive-residual stopping is
  // retained (logs/v202612162330.txt).
  // Single-stream variant of the distributed c128 BiCGStab loop: every
  // kernel and copy runs on set_ptr->stream in the same dependency order as
  // the legacy five-stream loop, while the reductions keep their host
  // synchronization points.  This removes the six explicit side-stream
  // synchronizations per iteration that the legacy loop needs to join its
  // four side streams.  Enabled with PYQCU_BISTABCG_SINGLE_STREAM=1 (the
  // in-run c64 null builder defaults it on); arithmetic is unchanged.
  int _run_distributed_c128_single(int iteration_budget, T rhs_norm2,
                                   T stop_tolerance2) {
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    cudaStream_t stream = set_ptr->stream;
    int completed_iterations = 0;
    for (int loop = 0; loop < iteration_budget; ++loop) {
      if (debug && loop < 2) {
        printf("QCU_BISTABCG rank=%d stage=loop_start loop=%d\n",
               set_ptr->host_params[_NODE_RANK_], loop);
        fflush(stdout);
      }
      _dot_pair_mpi(r_tilde, r, _rho_, r, r, _norm2_tmp_, kMainStream);
      if (loop > 0 && host_vals[_norm2_tmp_]._data.x < stop_tolerance2) {
        completed_iterations = loop;
        std::cout << "##RANK:" << set_ptr->host_params[_NODE_RANK_]
                  << "##LOOP:" << (loop - 1)
                  << "##Residual(norm2):" << host_vals[_norm2_tmp_]
                  << "##Relative(norm2):"
                  << host_vals[_norm2_tmp_]._data.x / rhs_norm2
                  << std::endl;
        break;
      }
      completed_iterations = loop + 1;
      bistabcg_give_1beta_rp<T><<<1, 1, 0, stream>>>(set_ptr->device_vals);
      bistabcg_give_p<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
          p, r, v, set_ptr->device_vals);
      dslash(v, p);
      _dot(r_tilde, v, _tmp0_, kMainStream);
      bistabcg_give_1alpha<T><<<1, 1, 0, stream>>>(set_ptr->device_vals);
      bistabcg_give_s<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
          s, r, v, set_ptr->device_vals);
      dslash(t, s);
      _dot_pair_mpi(t, s, _tmp0_, t, t, _tmp1_, kMainStream);
      bistabcg_give_1omega<T><<<1, 1, 0, stream>>>(set_ptr->device_vals);
      bistabcg_give_r_x<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, stream>>>(
          r, x_o, p, s, t, set_ptr->device_vals);
      if (debug && loop < 2) {
        printf("QCU_BISTABCG rank=%d stage=loop_end loop=%d\n",
               set_ptr->host_params[_NODE_RANK_], loop);
        fflush(stdout);
      }
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    return completed_iterations;
  }

  // Distributed c128 default BiCGStab loop and mixed-path fallback.  Starts
  // from the current consistent (x_o, r, r_tilde) state; after _run_mixed()
  // the T p/v/scalars are still in their post-_run_init restart state.
  int _run_distributed_c128(int iteration_budget, T rhs_norm2,
                            T stop_tolerance2) {
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    int completed_iterations = 0;
    for (int loop = 0; loop < iteration_budget; ++loop) {
      if (debug && loop < 2) {
        printf("QCU_BISTABCG rank=%d stage=loop_start loop=%d\n",
               set_ptr->host_params[_NODE_RANK_], loop);
        fflush(stdout);
      }
      // One paired reduction yields rho = r_tilde^H r and norm2 = r^H r
      // instead of two serialised host/MPI round trips.
      _dot_pair_mpi(r_tilde, r, _rho_, r, r, _norm2_tmp_, _a_);
      // _norm2_tmp_ is the residual norm of the current r (after `loop`
      // completed updates).  Check it BEFORE applying another update; the old
      // post-update check used this same stale norm and performed/reported one
      // unnecessary BiCGStab iteration.
      if (loop > 0 &&
          host_vals[_norm2_tmp_]._data.x < stop_tolerance2) {
        completed_iterations = loop;
        std::cout << "##RANK:" << set_ptr->host_params[_NODE_RANK_]
                  << "##LOOP:" << (loop - 1)
                  << "##Residual(norm2):" << host_vals[_norm2_tmp_]
                  << "##Relative(norm2):"
                  << host_vals[_norm2_tmp_]._data.x / rhs_norm2
                  << std::endl;
        break;
      }
      completed_iterations = loop + 1;
      {
        // beta = (rho / rho_prev) * (alpha / omega);
        bistabcg_give_1beta_rp<T>
            <<<1, 1, 0, set_ptr->streams[_a_]>>>(set_ptr->device_vals);
      }
      {
        // p[i] = r[i] + (p[i] - v[i] * omega) * beta;
        bistabcg_give_p<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->streams[_a_]>>>(
                p, r, v, set_ptr->device_vals);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      {
        // v = A * p;
        dslash(v, p);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      _dot(r_tilde, v, _tmp0_, _d_);
      {
        // alpha = rho / tmp0;
        bistabcg_give_1alpha<T>
            <<<1, 1, 0, set_ptr->streams[_d_]>>>(set_ptr->device_vals);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
      {
        // s[i] = r[i] - v[i] * alpha;
        bistabcg_give_s<T>
            <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->streams[_a_]>>>(
                s, r, v, set_ptr->device_vals);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      {
        // t = A * s;
        dslash(t, s);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      // Paired local dot: <t,s> and <t,t> in one merged allreduce; the H2D
      // copies are queued on stream d before give_1omega (stream ordered).
      _dot_pair_mpi(t, s, _tmp0_, t, t, _tmp1_, _d_);
      {
        // omega = tmp0 / tmp1;
        bistabcg_give_1omega<T>
            <<<1, 1, 0, set_ptr->streams[_d_]>>>(set_ptr->device_vals);
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
      // Fuse both final vector updates: one pass over p/s/t writes r and x.
      bistabcg_give_r_x<T>
          <<<set_ptr->gridDim, set_ptr->blockDim, 0, set_ptr->streams[_a_]>>>(
              r, x_o, p, s, t, set_ptr->device_vals);
      if (debug && loop < 2) {
        printf("QCU_BISTABCG rank=%d stage=loop_end loop=%d\n",
               set_ptr->host_params[_NODE_RANK_], loop);
        fflush(stdout);
      }
      {
#ifdef PRINT_MULTI_GPU_CLOVER_BISTABCG
        std::cout << "##RANK:" << set_ptr->host_params[_NODE_RANK_]
                  << "##LOOP:" << loop
                  << "##Residual(norm2):" << host_vals[_norm2_tmp_]._data.x
                  << "##Relative(norm2):"
                  << host_vals[_norm2_tmp_]._data.x / rhs_norm2
                  << std::endl;
#endif
      }
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    return completed_iterations;
  }

  void _run() {
    // ALGORITHM-NOTE (stopping/tolerance): argv[_ATOL_] is interpreted as a
    // relative Schur residual target (same convention as QUDA/KUPL):
    // tolerance = max(atol, 4*eps) and stopping is ||r||^2 <= tolerance^2 *
    // ||b__o||^2.  `rhs_norm2` is computed once per solve; b__o == 0 short-
    // circuits to the zero solution.  The recurrence check is NOT a true
    // residual: callers must recompute ||b - A x|| with the final operator.
    // SPECIALIZATION-NOTE: single rank uses the 5-stream `_fast_loop` (c64
    // single-rank fuses A_ee^{-1} into the Wilson kernel; c128 does not);
    // multi-rank uses `_run_distributed_c128` with per-iteration MPI
    // reductions.  `_mixed_should_run()` (env PYQCU_CLOVER_BISTABCG_MIXED=1,
    // c128 only) first runs the c64 mirror recursion `_run_mixed`; if it
    // stalls/breaks down the remaining budget is finished by the c128 loop
    // from the last reliable update state.  All return paths set
    // set_ptr->last_iterations.
    const bool debug = std::getenv("QCU_DEBUG_BISTABCG") != nullptr;
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=run_start\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));

    // argv[_ATOL_] is a relative tolerance for the Schur-system solve, matching
    // QUDA and the KUPL backend.  Convert the source norm once per solve.
    _dot(b__o, b__o, _tmp1_, _d_);
    checkCudaErrors(cudaMemcpyAsync(
        host_vals + _tmp1_,
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals) + _tmp1_,
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        set_ptr->streams[_d_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    const T rhs_norm2 = host_vals[_tmp1_]._data.x;
    const T roundoff_floor = std::numeric_limits<T>::epsilon() * (T)4;
    const T tolerance = set_ptr->atol() > roundoff_floor
                            ? set_ptr->atol()
                            : roundoff_floor;
    const T stop_tolerance2 = tolerance * tolerance * rhs_norm2;
    if (!std::isfinite(rhs_norm2) || rhs_norm2 < (T)0 ||
        !std::isfinite(stop_tolerance2)) {
      throw std::runtime_error(
          "Clover BiStabCG: invalid relative-tolerance source norm");
    }
    if (rhs_norm2 == (T)0) {
      checkCudaErrors(cudaMemsetAsync(
          x_o, 0, set_ptr->lat_4dim_SC * sizeof(LatticeComplex<T>),
          set_ptr->stream));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      set_ptr->last_iterations = 0;
      return;
    }

    int comm_size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
    if (_mixed_should_run() && _mixed_setup()) {
      mixed_converged = false;
      mixed_broken = false;
      mixed_c64_iterations = 0;
      mixed_reliable_updates = 0;
      mixed_c64_iterations = _run_mixed(
          set_ptr->max_iter(), static_cast<double>(stop_tolerance2),
          static_cast<double>(rhs_norm2));
      int completed = mixed_c64_iterations;
      if (!mixed_converged) {
        // The c64 recursion stagnated or broke down before the c128 target:
        // finish from the last reliable-update state (x_o, r = b - A x_o).
        const int remaining = set_ptr->max_iter() - mixed_c64_iterations;
        if (remaining > 0) {
          if (comm_size == 1)
            completed += _fast_loop(remaining, rhs_norm2, stop_tolerance2);
          else
            completed += _run_distributed_c128(remaining, rhs_norm2,
                                               stop_tolerance2);
        }
      }
      set_ptr->last_iterations = completed;
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      if (_mixed_verbose() && set_ptr->host_params[_NODE_RANK_] == 0) {
        printf("PYQCU::QCU::BISTABCG:\n mixed c64_iters=%d c128_polish=%d "
               "reliable_updates=%d converged=%d broken=%d\n",
               mixed_c64_iterations, completed - mixed_c64_iterations,
               mixed_reliable_updates, mixed_converged ? 1 : 0,
               mixed_broken ? 1 : 0);
        fflush(stdout);
      }
      _mixed_teardown();
      if (debug) {
        printf("QCU_BISTABCG rank=%d stage=run_end_mixed\n",
               set_ptr->host_params[_NODE_RANK_]);
        fflush(stdout);
      }
      return;
    }
    if (comm_size == 1) {
      int completed =
          _fast_loop(set_ptr->max_iter(), rhs_norm2, stop_tolerance2);
      set_ptr->last_iterations = completed;
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      if (debug) {
        printf("QCU_BISTABCG rank=%d stage=run_end_fast\n",
               set_ptr->host_params[_NODE_RANK_]);
        fflush(stdout);
      }
      return;
    }
    const char *single_env = std::getenv("PYQCU_BISTABCG_SINGLE_STREAM");
    const bool single_stream =
        single_env != nullptr && single_env[0] != '\0' &&
        !(single_env[0] == '0' && single_env[1] == '\0');
    int completed_iterations =
        single_stream
            ? _run_distributed_c128_single(set_ptr->max_iter(), rhs_norm2,
                                            stop_tolerance2)
            : _run_distributed_c128(set_ptr->max_iter(), rhs_norm2,
                                    stop_tolerance2);
    set_ptr->last_iterations = completed_iterations;
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    if (debug) {
      printf("QCU_BISTABCG rank=%d stage=run_end\n",
             set_ptr->host_params[_NODE_RANK_]);
      fflush(stdout);
    }
  }
  void run() {
    _run();
    if (if_input) {
      if (std::getenv("PYQCU_BISTABCG_ODD_ONLY") == nullptr) {
        // ALGORITHM-NOTE (reconstruction): after the odd-Schur (or even-PC)
        // solve, rebuild the eliminated half from the stored inverse and the
        // original RHS:
        //   !even_pc_: vec0 = b_e + kappa * run_eo(x_o);  x_e = A_ee^{-1} vec0
        //   even_pc_ : vec0 = b_o + kappa * run_oe(x_e);  x_o = A_oo^{-1} vec0
        // (`run_eo`/`run_oe` return hopping-only contributions with the
        // -kappa/u0 factor already applied, so the explicit cublasAxpy kappa
        // is part of the Schur block algebra; see kernel comments in
        // bistabcg.cu for the exact sign/kappa convention in b_e/b_o.
        // Keep the ODD_ONLY short-circuit for null-vector builds: the even
        // half is not needed there and the extra dslash + clover apply would
        // dominate setup.
        CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,
                                    set_ptr->lat_4dim_SC * _REAL_IMAG_,
                                    (T *)b_e, 1, (T *)set_ptr->device_vec0,
                                    1));
        if (!even_pc_) {
          wilson_dslash.run_eo(set_ptr->device_vec1, x_o, gauge);
          checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
          LatticeComplex<T> _(set_ptr->kappa(), 0.0);
          // dest(B) = B + alpha*A
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &_,
                                      set_ptr->device_vec1, 1,
                                      set_ptr->device_vec0, 1));
          clover_dslash_ee_inv.give(set_ptr->device_vec0);
        } else {
          wilson_dslash.run_oe(set_ptr->device_vec1, x_o, gauge);
          checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
          LatticeComplex<T> _(set_ptr->kappa(), 0.0);
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &_,
                                      set_ptr->device_vec1, 1,
                                      set_ptr->device_vec0, 1));
          clover_dslash_oo_inv.give(set_ptr->device_vec0);
        }
        CUBLAS_CHECK(_cublasCopy<T>(
            set_ptr->cublasH, set_ptr->lat_4dim_SC * _REAL_IMAG_,
            (T *)set_ptr->device_vec0, 1, (T *)x_e, 1));
      }
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    }
    set_ptr->err = cudaGetLastError();
    checkCudaErrors(set_ptr->err);
  }
  void run_test() {
    auto start = std::chrono::high_resolution_clock::now();
    run();
    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    printf("multi-gpu clover bistabcg total time: (without malloc free memcpy) "
           ":%.9lf "
           "sec\n",
           T(duration) / 1e9);
    if (if_input == 0) {
      _diff2(x_o, even_pc_ ? ans_e : ans_o);
    } else {
      dslash(set_ptr->device_vec1, x_o);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      _diff2(set_ptr->device_vec1, b__o);
    }
  }
  void end() {
    // Safe no-op unless the opt-in mixed path was entered and its explicit
    // teardown did not run (e.g. an exception escaped the solve loop).
    _mixed_teardown();
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
    if (if_input == 0) {
      checkCudaErrors(cudaFreeAsync(ans_e, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(ans_o, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(x_o, set_ptr->stream));
    }
    if (solver_workspace_ != nullptr) {
      // Buffers belong to the persistent workspace; only detach this solve.
      b__o = nullptr;
      r = nullptr;
      r_tilde = nullptr;
      p = nullptr;
      v = nullptr;
      s = nullptr;
      t = nullptr;
      dot_pair_partials = nullptr;
      dot_pair_counter = nullptr;
      _release_compact();
      solver_workspace_ = nullptr;
    } else {
      checkCudaErrors(cudaFreeAsync(b__o, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(r, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(r_tilde, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(p, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(v, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(s, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(t, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(dot_pair_partials, set_ptr->stream));
      checkCudaErrors(cudaFreeAsync(dot_pair_counter, set_ptr->stream));
      _release_compact();
    }
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
  }
};
} // namespace qcu
#endif
