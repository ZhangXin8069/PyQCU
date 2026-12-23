#include "kupl/lattice_clover_multigrid.h"
#include "kupl/lattice_linalg.h"
#include "kupl/lattice_set.h"
#include "kupl/mg_arithmetic.hpp"

#include "api_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL Legacy-MG, 2026-12-18; menu aligned with CUDA since
// 2026-12-15):
//   * outer: right-preconditioned FGMRES(m=10) with Givens QR (CUDA's
//     run_fgmres) is the default; CA-GCR (block GCR, kMgModeCaGcr) and
//     BiCGStabL(2) (kMgModeBicgstabL) are also implemented, mirroring CUDA.
//     The mode-bit menu mirrors CUDA (FGMRES|CA-GCR|BiCGStabL + MR/Chebyshev +
//     W/F/K cycle + mu_post bits; CG and unknown/mutually-exclusive
//     combinations are rejected fail-closed via mg_kupl_rejected_mode_bits()).
//     Zero word -> FGMRES(10)|MR|post20 and _MG_MU_PRE_=-1 like CUDA.
//   * M^-1: `apply_mg_preconditioner` = zero-initialised out + nu_pre MR (or
//     Chebyshev) smoothing -> residual -> restrict -> recursive coarse cycle /
//     guarded coarse BiCGStab -> prolong + add -> mu_post smoothing.  Unlike
//     a plain V-cycle implementation, this file's FGMRES preconditioner MUST
//     NOT zero the shared level-0 solution vector (that silently discarded
//     accumulated FGMRES updates; fixed 2026-12-15 — see comments inside).
//   * coarse operator: 33-point stencil (sitting + 8 NN + 24 diagonal) in the
//     same c64/c128 blocked layout as CUDA; built by lattice_multigrid.cpp's
//     overlap-patch builder (1-coarse-block halo, `--reuse-lonv` etc.).
//   * null vectors: default `block-subspace/1` (per-round S x = v then
//     per-block two-pass MGS CGS2, nv_iters rounds) aligned with CUDA
//     2026-12-16; legacy `KUPL_NV_BUILDER=inverse` remains for history.
//   * mixed precision: two-level c128 fine + independent c64 coarse
//     `LatticeSet<float>`; `PYQCU_MG_FINE64=1` c64 fine mirror; registry/slot
//     lookup (`find_lattice_set`, "KUPL" tokens) instead of raw pointers.
//   * true residuals: fine residual checked in final precision; the KUPL
//     solve throws when the independent full true residual exceeds tolerance
//     (see fgmres_solve and solve entry), unlike CUDA's driver-level verify.
//   * experimental CUDA coarse switches (warm coarse / Jacobi / warm) are
//     ported with identical env predicate `mg_env_atoi_enabled` but default
//     off; production keeps cold-start/plain coarse.
//   * differences from CUDA remain in floating-point reduction order,
//     shared-memory halo vs CUDA device-aware/pinned MPI, kernel fusion, and
//     some experimental knobs; never compare iteration counts directly across
//     backends, use independent true residuals + solution difference.
namespace {

using MgProfileClock = std::chrono::steady_clock;

bool mg_env_enabled(const char *name) {
  const char *value = std::getenv(name);
  return value != nullptr && *value != '\0' &&
         std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
         std::strcmp(value, "no") != 0 && std::strcmp(value, "off") != 0;
}

// CUDA's experimental coarse switches all parse with atoi(value) != 0
// (lattice_clover_multigrid.h coarse_jacobi_enabled / warm_coarse); mirror
// that exact predicate so "0" disables and any other non-empty integer value
// keeps the same meaning on both backends.
bool mg_env_atoi_enabled(const char *name) {
  const char *value = std::getenv(name);
  return value != nullptr && std::atoi(value) != 0;
}

// The Legacy-MG solves with the SAME structure as CUDA, so the two backends can
// be compared: right-preconditioned FGMRES(m) (default) / CA-GCR / BiCGStabL(2)
// with one hierarchy application as the preconditioner.
//
//   M^-1 v = nu_pre MR (or Chebyshev) smoothing steps on v -> residual ->
//            restrict -> recursive coarse cycle (guarded coarse BiCGStab) ->
//            prolong + add -> mu_post MR/Chebyshev smoothing.
//            The zero mode word selects FGMRES(10)|MR|post20 and mu_pre=-1
//            (0 pre-smoothing), matching CUDA's parse_params() default; do not
//            zero the shared level-0 x inside M^-1 (FGMRES accumulates x).
//
//   outer:  z_j = M^-1 v_j; w = A z_j; Arnoldi with j+1 projections in one
//           collective; x += Z y; restart at m = 10 on a true residual;
//           FGMRES-GATE watches 6-step residual-factor windows and disables the
//           preconditioner after two bad windows (PYQCU_MG_GATE=0 ablation).
//
//   coarse: cycle() is CUDA's W/F/K-recursive V-cycle body (fixed-step
//           smoothing, restrict, recurse, prolong, post-smoothing) and the
//           coarsest level solves to its tolerance.  At two levels the entry
//           level IS the coarsest, so the body does not run; that is a property
//           of the hierarchy depth, identical on both backends.
//
// This replaced an in-loop corrector that applied one damped coarse correction to
// a running BiCGStab residual on a fixed fine-iteration schedule.  That was a
// different method, so a CUDA-vs-KUPL measurement could not attribute a
// difference to the hardware.  It is deleted rather than kept behind a switch:
// two solvers selected by an environment variable is exactly how an A/B ends up
// measuring the same arm twice.
//
// `num_levels_ == 1` has no coarse space at all and runs
// set_.clover_bistabcg directly - that is the underlying solver, not a second
// multigrid.  `restart <= 0` defaults to 3 (CUDA parse_params defaults 3/5 when
// the slot is unset; it is not a hierarchy off-switch).  `_MG_USE_DEFLATE_` is
// CUDA's optional one-time deflated start in the legacy BiCGStab/mixed paths;
// the FGMRES/CA-GCR/BiCGStabL outers supported here do not read it on CUDA, so
// parity requires ignoring it here too (A6a, 2026-12-15).
//
// _MG_USE_OUTER_MODE_ is a mode bit mask on CUDA that picks between BiCGStab,
// FGMRES, CA-GCR, BiCGStabL and CG outer solvers.  This backend implements
// FGMRES(10), CA-GCR (kMgModeCaGcr) and BiCGStabL(2) (kMgModeBicgstabL) and
// accepts the same MR/Chebyshev + W/F/K cycle + mu_post bits as CUDA; CG and
// unknown/mutually-exclusive combinations are rejected by
// mg_kupl_rejected_mode_bits()/the constructor rather than silently downgraded.
// The measured reason the outer solver matters at all: MG lowers the iteration
// count only under a long-recurrence Krylov, and FGMRES is the portable one.

struct MgProfileTimer {
  MgProfileTimer(bool enabled, double &target)
      : enabled_(enabled), target_(target),
        start_(enabled ? MgProfileClock::now() : MgProfileClock::time_point{}) {}

  ~MgProfileTimer() {
    if (enabled_) {
      target_ += std::chrono::duration<double>(MgProfileClock::now() - start_)
                     .count();
    }
  }

  bool enabled_;
  double &target_;
  MgProfileClock::time_point start_;
};

template <typename Real>
Complex<Real> mg_dot(const std::vector<Complex<Real>> &left,
                     const std::vector<Complex<Real>> &right,
                     bool distributed) {
  if (left.size() != right.size()) {
    throw std::runtime_error("legacy MG dot size mismatch");
  }
  Real real_sum = 0;
  Real imag_sum = 0;
  const int64_t count = static_cast<int64_t>(left.size());
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : real_sum, imag_sum)
  for (int64_t index = 0; index < count; ++index) {
    const Complex<Real> &a = left[static_cast<std::size_t>(index)];
    const Complex<Real> &b = right[static_cast<std::size_t>(index)];
    real_sum += a.real() * b.real() + a.imag() * b.imag();
    imag_sum += a.real() * b.imag() - a.imag() * b.real();
  }
  const Real local[2] = {real_sum, imag_sum};
  if (!distributed) {
    return Complex<Real>(local[0], local[1]);
  }
  Real global[2] = {0, 0};
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Allreduce(local, global, 2, type, MPI_SUM, MPI_COMM_WORLD);
  return Complex<Real>(global[0], global[1]);
}

template <typename Real>
std::array<Complex<Real>, 2> mg_dot_pair(
    const std::vector<Complex<Real>> &left,
    const std::vector<Complex<Real>> &right, bool distributed) {
  if (left.size() != right.size()) {
    throw std::runtime_error("legacy MG paired dot size mismatch");
  }
  Real left_real_sum = 0;
  Real left_imag_sum = 0;
  Real mixed_real_sum = 0;
  Real mixed_imag_sum = 0;
  const int64_t count = static_cast<int64_t>(left.size());
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : left_real_sum, left_imag_sum, mixed_real_sum, mixed_imag_sum)
  for (int64_t index = 0; index < count; ++index) {
    const Complex<Real> &a = left[static_cast<std::size_t>(index)];
    const Complex<Real> &b = right[static_cast<std::size_t>(index)];
    left_real_sum += a.real() * a.real() + a.imag() * a.imag();
    left_imag_sum += a.real() * a.imag() - a.imag() * a.real();
    mixed_real_sum += a.real() * b.real() + a.imag() * b.imag();
    mixed_imag_sum += a.real() * b.imag() - a.imag() * b.real();
  }
  const Real local[4] = {
      left_real_sum, left_imag_sum, mixed_real_sum, mixed_imag_sum};
  if (!distributed) {
    return {Complex<Real>(local[0], local[1]),
            Complex<Real>(local[2], local[3])};
  }
  Real global[4] = {0, 0, 0, 0};
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Allreduce(local, global, 4, type, MPI_SUM, MPI_COMM_WORLD);
  return {Complex<Real>(global[0], global[1]),
          Complex<Real>(global[2], global[3])};
}

// Batched inner products sharing the left vector, in one collective.
//
// FGMRES needs j+1 projections at Arnoldi step j.  One at a time they cost j+1
// blocking MPI_Allreduce, and at the measured 0.45-1.02 ms per reduction on eight
// ranks the recurrence would dominate the solve.  One reduction of 2n doubles
// replaces them, which is this backend's equivalent of CUDA keeping every dot
// device-side (cpp/cuda/qcu/include/lattice_clover_multigrid.h:5830-5845).
template <typename Real>
void mg_dot_many(const std::vector<std::vector<Complex<Real>>> &lefts,
                 const std::vector<Complex<Real>> &right, int n,
                 bool distributed, std::vector<Complex<Real>> &out) {
  out.assign(static_cast<std::size_t>(n), Complex<Real>(0));
  if (n <= 0) {
    return;
  }
  const int64_t count = static_cast<int64_t>(right.size());
  const int64_t chunk = omp_chunk<Real>(count);
  std::vector<Real> local(static_cast<std::size_t>(2 * n), Real(0));
  // Single pass over right and all n left vectors: the old slot-by-slot loop
  // re-read the 10 MB right vector n times and forked/exited an OpenMP team
  // for every slot.  Per-element arithmetic per slot is unchanged (each
  // partial accumulates in ascending index order before the final merge).
  const int threads = std::max(1, omp_get_max_threads());
  std::vector<std::vector<Real>> partial(
      static_cast<std::size_t>(threads),
      std::vector<Real>(static_cast<std::size_t>(2 * n), Real(0)));
#pragma omp parallel num_threads(threads)
  {
    const int tid = omp_get_thread_num();
    std::vector<Real> &mine = partial[static_cast<std::size_t>(tid)];
#pragma omp for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      const auto k = static_cast<std::size_t>(index);
      const Complex<Real> b = right[k];
      for (int slot = 0; slot < n; ++slot) {
        const Complex<Real> &a =
            lefts[static_cast<std::size_t>(slot)][k];
        mine[static_cast<std::size_t>(2 * slot)] +=
            a.real() * b.real() + a.imag() * b.imag();
        mine[static_cast<std::size_t>(2 * slot + 1)] +=
            a.real() * b.imag() - a.imag() * b.real();
      }
    }
  }
  for (int tid = 0; tid < threads; ++tid) {
    const std::vector<Real> &part = partial[static_cast<std::size_t>(tid)];
    for (int slot = 0; slot < 2 * n; ++slot) {
      local[static_cast<std::size_t>(slot)] +=
          part[static_cast<std::size_t>(slot)];
    }
  }
  if (distributed) {
    std::vector<Real> global(static_cast<std::size_t>(2 * n), Real(0));
    const MPI_Datatype type =
        sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
    MPI_Allreduce(local.data(), global.data(), 2 * n, type, MPI_SUM,
                  MPI_COMM_WORLD);
    local.swap(global);
  }
  for (int slot = 0; slot < n; ++slot) {
    out[static_cast<std::size_t>(slot)] =
        Complex<Real>(local[static_cast<std::size_t>(2 * slot)],
                      local[static_cast<std::size_t>(2 * slot + 1)]);
  }
}

template <typename Real>
Real mg_norm2(const std::vector<Complex<Real>> &field, bool distributed) {
  Real local = 0;
  const int64_t count = static_cast<int64_t>(field.size());
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : local)
  for (int64_t index = 0; index < count; ++index) {
    local += std::norm(field[static_cast<std::size_t>(index)]);
  }
  if (!distributed) {
    return local;
  }
  Real global = 0;
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Allreduce(&local, &global, 1, type, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

template <typename Real>
Real mg_norm2(const Complex<Real> *field, int64_t count, bool distributed) {
  Real local = 0;
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : local)
  for (int64_t index = 0; index < count; ++index) {
    local += std::norm(field[index]);
  }
  if (!distributed) {
    return local;
  }
  Real global = 0;
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Allreduce(&local, &global, 1, type, MPI_SUM, MPI_COMM_WORLD);
  return global;
}

inline int64_t mg_volume(const std::array<int, kDim> &dims) {
  return static_cast<int64_t>(dims[0]) * dims[1] * dims[2] * dims[3];
}

template <typename Real> struct LegacyMgLevel {
  int E = 0;
  std::array<int, kDim> dims{};
  int max_iter = 100;
  // BiCGStab restart length for this level, in iterations; `<= 0` means one
  // unbroken BiCGStab.  Only the coarse levels use it: the fine level's outer
  // solver is FGMRES, which restarts on its own m = 10.
  int restart = 0;
  // Iterations since this level's last BiCGStab restart.  It lives in the level,
  // not in the chunk, so a chunk boundary is not a restart boundary unless this
  // counter says so.
  int since_restart = 0;
  Real tolerance = Real(0);
  Real target = Real(0);
  const Complex<Real> *null_vectors = nullptr;
  const Complex<Real> *hop_nn = nullptr;
  const Complex<Real> *hop_diag = nullptr;
  const Complex<Real> *sitting = nullptr;
  std::vector<Complex<Real>> x;
  std::vector<Complex<Real>> rhs;
  std::vector<Complex<Real>> r;
  std::vector<Complex<Real>> rhat;
  std::vector<Complex<Real>> correction;
  std::vector<Complex<Real>> p;
  std::vector<Complex<Real>> v;
  std::vector<Complex<Real>> s;
  std::vector<Complex<Real>> t;
  // CUDA's warm-coarse experiment (PYQCU_MG_WARM_COARSE=1): the coarsest
  // unknown and its anchored ||r0|| survive across V-cycle applications.
  // The default (cold) path resets both every application.
  bool has_solution = false;
  Real r0_ref = Real(0);
  // Block-Jacobi coarse preconditioner (PYQCU_MG_COARSE_JACOBI=1): inverse of
  // the sitting E x E block per coarse site and the z = M^-1 r workspace.
  std::vector<Complex<Real>> sit_inv;
  std::vector<Complex<Real>> jacobi_z;
};

template <typename Real> class LegacyCloverMultigrid {
public:
  LegacyCloverMultigrid(
      LatticeSetBase &set, const void *gauge, const void *clover_even,
      const void *clover_odd, const void *clover_even_inv,
      const void *clover_odd_inv, const void *fermion_in, void *set_ptrs,
      const int32_t *params)
      : set_(set), gauge_(gauge), clover_even_(clover_even),
        clover_odd_(clover_odd), clover_even_inv_(clover_even_inv),
        clover_odd_inv_(clover_odd_inv), fermion_in_(fermion_in),
        set_ptrs_(static_cast<long long *>(set_ptrs)), params_(params) {
    if (gauge_ == nullptr || clover_even_ == nullptr ||
        clover_odd_ == nullptr || clover_even_inv_ == nullptr ||
        clover_odd_inv_ == nullptr || fermion_in_ == nullptr ||
        set_ptrs_ == nullptr || params_ == nullptr) {
      throw std::runtime_error("legacy Clover-MG received a null pointer");
    }
    // The solver cannot bind itself and the caller's environment dominates
    // every timing it produces: the identical L48 c64 16-rank solve measured
    // 196.00 s without KUPL_NUMA_BIND=1 KUPL_MEMORY_NODE=local+16
    // KUPL_HUGEPAGE=1 and 2.06 s with them (jobs 2236451 vs 2236485, 95x).
    // The fine operator streams the gauge slab plus four Clover terms, so the
    // OpenMP threads and first-touch pages scatter over 8 NUMA domains unbound.
    num_levels_ = params_[kMgNumLevel];
    distributed_ = params_[kNodeSize] > 1;
    // 5 is an ABI-layout limit, not an algorithmic one (define.h:41,49,61,76):
    // per-level params at 19 + 8*(level-1) (E,X,Y,Z,T,max_iter,dtype,restart),
    // per-level set_ptrs quartets at 30 + 4*(level-1) (lonv,hnn,hdg,sit) and
    // per-level argv tolerances at 3 + (level-1).  Raising the cap needs a
    // layout change on both the C++ and the Python side, not just this check.
    if (num_levels_ < 1 || num_levels_ > 5) {
      throw std::runtime_error("legacy Clover-MG level count must be 1..5");
    }
    // _MG_USE_OUTER_MODE_ selects the outer solver on CUDA (run_fgmres / run_ca_gcr /
    // run_bicgstab_l / run_cg_mg). This backend has one outer solver, FGMRES(10)
    // with MR smoothing and a coarse cycle as M^-1, so the two bits that describe
    // exactly that (kMgModeFgmres, kMgModeMrSmoother) are accepted instead of
    // rejected: writing the CUDA FGMRES arm's params[54] = 1 and getting a
    // refusal made "same outer solver on both backends" impossible to express
    // through the shared protocol. Every other bit names a different algorithm
    // (see kMgKuplAcceptedModeBits) and still fails closed.
    solver_mode_ = params_[kMgUseOuterMode];
    if (solver_mode_ == 0) {
      // CUDA parse_params(): an untouched zero word means right-preconditioned
      // FGMRES(10) with MR and 20 post-smoothing steps, and _MG_MU_PRE_ = -1
      // (zero pre-smoothing unless explicitly set).  Mirror both so the same
      // zero-word params select the same algorithm on either backend.
      zero_word_default_ = true;
      solver_mode_ = kMgModeFgmres | kMgModeMrSmoother |
                     ((20 + 1) << kMgModeMuPostShift);
    }
    const int rejected_mode_bits = mg_kupl_rejected_mode_bits(solver_mode_);
    if (rejected_mode_bits != 0) {
      throw std::runtime_error(
          "KUPL legacy MG rejects _MG_USE_OUTER_MODE_ mode bits=" +
          std::to_string(solver_mode_) +
          ": FGMRES(10) (kMgModeFgmres=1), CA-GCR (kMgModeCaGcr=8), MR "
          "smoothing (kMgModeMrSmoother=2), Chebyshev smoothing "
          "(kMgModeChebyshev=4), W/F/K cycles (16/32/64), BiCGStabL (128) "
          "and the post-smoothing count in bits 16..23 (value+1) are "
          "accepted; no other bit is (CG is rejected); FGMRES and CA-GCR "
          "are mutually exclusive, as are MR and Chebyshev, and BiCGStabL "
          "with FGMRES/CA-GCR");
    }
    const int cycle_bits =
        solver_mode_ & (kMgModeWCycle | kMgModeFCycle | kMgModeKCycle);
    if (cycle_bits == kMgModeWCycle) {
      cycle_kind_ = MgCycleKind::W;
    } else if (cycle_bits == kMgModeFCycle) {
      cycle_kind_ = MgCycleKind::F;
    } else if (cycle_bits == kMgModeKCycle) {
      cycle_kind_ = MgCycleKind::K;
    } else {
      cycle_kind_ = MgCycleKind::V;
    }
    num_restart_ = params_[kMgLevel1NumRestart];
    if (num_restart_ <= 0) {
      num_restart_ = 3;
    }
    warm_coarse_ = mg_env_atoi_enabled("PYQCU_MG_WARM_COARSE");
    coarse_jacobi_ = mg_env_atoi_enabled("PYQCU_MG_COARSE_JACOBI");
    mixed_warm_ = [] {
      const char *value = std::getenv("PYQCU_MG_COARSE_WARM");
      return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    compact_fine_ =
        set_ptrs_[kSetPtrsLegacyLayout] == kLegacyLayoutOddSchur;
    levels_[0].E = kVector;
    levels_[0].dims = {
        params_[kLatX], params_[kLatY], params_[kLatZ], params_[kLatT]};
    if (compact_fine_) {
      if (levels_[0].dims[3] % 2 != 0) {
        throw std::runtime_error(
            "odd-Schur Legacy MG requires an even time extent");
      }
      levels_[0].dims[3] /= 2;
    }
    levels_[0].max_iter = params_[kMaxIter];
    if (levels_[0].max_iter <= 0) {
      throw std::runtime_error(
          "legacy Clover-MG max iterations must be positive");
    }
    const double fine_tolerance = set_.real_parameter(kAtol);
    if (!std::isfinite(fine_tolerance) || fine_tolerance <= 0) {
      throw std::runtime_error(
          "legacy Clover-MG fine tolerance must be finite and positive");
    }
    levels_[0].tolerance = static_cast<Real>(fine_tolerance);
    allocate_level(levels_[0]);
    for (int level = 1; level < num_levels_; ++level) {
      const int base = kMgLevel1E + (level - 1) * kMgParamsSize;
      const int slot = kSetPtrsCoarseBase + 4 * (level - 1);
      levels_[level].E = params_[base];
      levels_[level].dims = {
          params_[base + 1], params_[base + 2], params_[base + 3],
          params_[base + 4]};
      for (int dim = 0; dim < kDim; ++dim) {
        if (levels_[level].dims[dim] <= 0 ||
            levels_[level - 1].dims[dim] % levels_[level].dims[dim] != 0) {
          throw std::runtime_error(
              "legacy Clover-MG coarse dimensions must divide the parent");
        }
      }
      levels_[level].max_iter =
          params_[base + 5] > 0 ? params_[base + 5] : 50;
      const int arg_index = kMgLevel1Atol + level - 1;
      // CUDA guards the same index (lattice_clover_multigrid.h:2983).  Without it a
      // sixth level would read argv[7], which is csw, and silently use 1.0 as a
      // tolerance.  The 1..5 check above is currently the only thing preventing it.
      if (arg_index >= kArgvSize) {
        throw std::runtime_error(
            "legacy Clover-MG level tolerance index " +
            std::to_string(arg_index) + " is outside argv (size " +
            std::to_string(static_cast<int>(kArgvSize)) + ")");
      }
      const double level_tolerance = set_.real_parameter(arg_index);
      // CUDA's unset-tolerance default (lattice_clover_multigrid.h:4618-4619):
      // 1e-3 at the coarsest level, 1e-2 at intermediate coarse levels.  The
      // drivers always write argv[3..6], so this only affects raw-ABI callers
      // that leave the level tolerances at zero.
      const double unset_tolerance =
          level == num_levels_ - 1 ? 1.0e-3 : 1.0e-2;
      levels_[level].tolerance = static_cast<Real>(
          level_tolerance > 0 ? level_tolerance : unset_tolerance);
      levels_[level - 1].null_vectors =
          reinterpret_cast<const Complex<Real> *>(set_ptrs_[slot + 0]);
      levels_[level].hop_nn =
          reinterpret_cast<const Complex<Real> *>(set_ptrs_[slot + 1]);
      levels_[level].hop_diag =
          reinterpret_cast<const Complex<Real> *>(set_ptrs_[slot + 2]);
      levels_[level].sitting =
          reinterpret_cast<const Complex<Real> *>(set_ptrs_[slot + 3]);
      const int level_type = params_[base + 6];
      if (level_type != params_[kDataType]) {
        const bool supported_mixed =
            level == 1 &&
            params_[kDataType] == kLatC128 && level_type == kLatC64;
        if (!supported_mixed) {
          throw std::runtime_error(
              "KUPL legacy MG supports only a c128-fine/c64-coarse-first-level "
              "mixed hierarchy (deeper levels must match the c128 fine "
              "precision); other per-level dtype combinations are rejected");
        }
        mixed_coarse_ = true;
      }
      if (levels_[level - 1].null_vectors == nullptr ||
          levels_[level].hop_nn == nullptr ||
          levels_[level].hop_diag == nullptr ||
          levels_[level].sitting == nullptr) {
        throw std::runtime_error(
            "legacy Clover-MG coarse transition assets are incomplete");
      }
      allocate_level(levels_[level]);
    }
    if (mixed_coarse_) {
      coarse64_hnn_ = reinterpret_cast<const Complex<float> *>(
          set_ptrs_[kSetPtrsCoarse64Hnn]);
      coarse64_hdg_ = reinterpret_cast<const Complex<float> *>(
          set_ptrs_[kSetPtrsCoarse64Hdg]);
      coarse64_sit_ = reinterpret_cast<const Complex<float> *>(
          set_ptrs_[kSetPtrsCoarse64Sit]);
      coarse64_set_ptrs_addr_ = set_ptrs_[kSetPtrsCoarse64SetPtrs];
      coarse64_params_addr_ = set_ptrs_[kSetPtrsCoarse64Params];
      if (coarse64_set_ptrs_addr_ == 0 || coarse64_params_addr_ == 0) {
        throw std::runtime_error(
            "legacy Clover-MG mixed coarse set addresses are missing "
            "(set_ptrs slots 48/49)");
      }
      const auto c64_params = kupl::qcu::api::params_pointer(
          coarse64_params_addr_);
      if (c64_params[kupl::qcu::kDataType] != kupl::qcu::kLatC64) {
        throw std::runtime_error(
            "legacy Clover-MG mixed coarse set is not complex64");
      }
      coarse64_set_ = static_cast<LatticeSet<float> *>(
          kupl::qcu::api::lattice_set(coarse64_set_ptrs_addr_,
                                      coarse64_params_addr_).get());
      if (coarse64_hnn_ == nullptr || coarse64_hdg_ == nullptr ||
          coarse64_sit_ == nullptr || coarse64_set_ == nullptr) {
        throw std::runtime_error(
            "legacy Clover-MG mixed coarse assets are incomplete "
            "(set_ptrs slots 48..52)");
      }
      int64_t n64 = levels_[1].E;
      for (int dim = 0; dim < kDim; ++dim) {
        n64 *= levels_[1].dims[dim];
      }
      x64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
      r64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
      rhat64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
      p64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
      v64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
      s64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
      t64_.assign(static_cast<std::size_t>(n64), Complex<float>(0));
    }
    if (num_levels_ > 1 && params_[kNodeRank] == 0) {
      const auto &coarse = levels_[num_levels_ - 1].dims;
      const auto &parent = levels_[num_levels_ - 2].dims;
      int block[kDim] = {1, 1, 1, 1};
      int next[kDim] = {1, 1, 1, 1};
      long long volume = 1;
      bool too_small = false;
      bool no_next = false;
      for (int dim = 0; dim < kDim; ++dim) {
        block[dim] = std::max(1, parent[dim] / coarse[dim]);
        next[dim] = std::max(1, coarse[dim] / block[dim]);
        volume *= coarse[dim];
        too_small = too_small || coarse[dim] < 4;
        no_next = no_next || next[dim] < 4;
      }
      too_small = too_small || volume < 1024;
      if (num_levels_ > 2 || too_small || no_next) {
        std::fprintf(
            stderr,
            "PYQCU::KUPL::MULTIGRID::WARNING:\n"
            " Legacy-MultiGrid levels=%d, coarsest=[%d,%d,%d,%d], "
            "next=[%d,%d,%d,%d], volume=%lld. Legacy defaults to 2 levels; "
            "deep or small coarse hierarchies are experimental.\n",
            num_levels_, coarse[0], coarse[1], coarse[2], coarse[3],
            next[0], next[1], next[2], next[3], volume);
      }
    }
    canonical_input_.resize(
        static_cast<std::size_t>(2 * kVector * params_[kLatX] *
                                 params_[kLatY] * params_[kLatZ] *
                                 (params_[kLatT] / 2)));
    canonical_output_.resize(canonical_input_.size());
    profile_ = mg_env_enabled("PYQCU_KUPL_MG_PROFILE");
    // KUPL_MG_DEBUG is accepted and ignored: the per-correction trace it used to
    // enable belonged to the deleted corrector, and the FGMRES path prints one
    // MG_FGMRES_TRACE line per restart unconditionally (rank 0, to stderr) because
    // the one time that diagnostic was needed it was behind a flag nobody set.
    // Saying so here is better than a knob that silently does nothing.
    require_correction_ = mg_env_enabled("KUPL_REQUIRE_MG_CORRECTION");
    level_iterations_.assign(static_cast<std::size_t>(num_levels_), 0);
    if constexpr (std::is_same<Real, double>::value) {
      const bool profile_setup =
          profile_ && params_[kNodeRank] == 0;
      const auto setup_clock = [] { return std::chrono::steady_clock::now(); };
      if (compact_fine_ && num_levels_ > 1 &&
          mg_env_enabled("PYQCU_MG_FINE64")) {
        const auto start = setup_clock();
        setup_fine64_dispatch(std::true_type{});
        if (profile_setup) {
          const double elapsed =
              std::chrono::duration<double>(setup_clock() - start).count();
          std::fprintf(stderr,
                       "PYQCU::KUPL::MG_SETUP_PROFILE:\n fine64_setup=%.6f\n",
                       elapsed);
        }
      }
      if (mixed_coarse_ && num_levels_ > 1) {
        const auto start = setup_clock();
        setup_mixed_null64_dispatch(std::true_type{});
        if (profile_setup) {
          const double elapsed =
              std::chrono::duration<double>(setup_clock() - start).count();
          std::fprintf(stderr,
                       "PYQCU::KUPL::MG_SETUP_PROFILE:\n mixed_null64=%.6f\n",
                       elapsed);
        }
      }
    }
  }

  void solve(void *fermion_out, bool keep_initial) {
    const auto profile_start = MgProfileClock::now();
    if (fermion_out == nullptr) {
      throw std::runtime_error("legacy Clover-MG output is null");
    }
    if (compact_fine_) {
      {
        MgProfileTimer timer(profile_, prof_prepare_seconds_);
        prepare_target_rhs(levels_[0].rhs, fermion_in_);
      }
      if (keep_initial) {
        load_target_solution(
            levels_[0].x, static_cast<const Complex<Real> *>(fermion_out));
      } else {
        std::fill(levels_[0].x.begin(), levels_[0].x.end(), Complex<Real>(0));
      }
    } else {
      canonical_to_full(levels_[0].rhs,
                        static_cast<const Complex<Real> *>(fermion_in_));
      if (keep_initial) {
        canonical_to_full(levels_[0].x,
                          static_cast<const Complex<Real> *>(fermion_out));
      } else {
        std::fill(levels_[0].x.begin(), levels_[0].x.end(), Complex<Real>(0));
      }
    }
    apply_level(0, levels_[0].v, levels_[0].x);
    for (std::size_t i = 0; i < levels_[0].r.size(); ++i) {
      levels_[0].r[i] = levels_[0].rhs[i] - levels_[0].v[i];
    }
    const Real rhs_norm = std::sqrt(mg_norm2(levels_[0].rhs, distributed_));
    Real residual = std::sqrt(mg_norm2(levels_[0].r, distributed_));
    if (rhs_norm == Real(0)) {
      std::fill(levels_[0].x.begin(), levels_[0].x.end(), Complex<Real>(0));
      store_solution(fermion_out);
      last_total_iterations_ = 0;
      last_accepted_corrections_ = 0;
      set_.set_iterations(0);
      print_level_iterations();
      print_profile(profile_start);
      return;
    }
    const Real target = levels_[0].tolerance * rhs_norm;
    levels_[0].target = target;
    int total_iterations = 0;
    int accepted_corrections = 0;
    if (num_levels_ <= 1) {
      // No coarse space.  This is the underlying parity-Schur BiCGStab, not a
      // second multigrid, and it writes the solution itself, so it returns here.
      set_.clover_bistabcg(
          fermion_out, fermion_in_, gauge_, clover_even_, clover_odd_,
          clover_even_inv_, clover_odd_inv_);
      total_iterations = set_.iterations();
      last_total_iterations_ = total_iterations;
      last_accepted_corrections_ = 0;
      if (require_correction_) {
        throw std::runtime_error(
            "KUPL_REQUIRE_MG_CORRECTION=1 needs a coarse space, but levels=" +
            std::to_string(num_levels_));
      }
      if (params_[kVerbose] != 0) {
        std::fprintf(stdout,
                     "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                     "no coarse space: iterations=%d\n",
                     total_iterations);
      }
      print_level_iterations();
      print_profile(profile_start);
      return;
    }
    // Outer-solver dispatch. Both arms share the same preconditioner
    // (apply_mg_preconditioner) and the same true-residual contract; they differ
    // in the Krylov space they build around it. `kMgModeFgmres` (FGMRES) and
    // `kMgModeCaGcr` (block GCR) are mutually exclusive and already validated by
    // mg_kupl_rejected_mode_bits() in the constructor.
    if ((solver_mode_ & kMgModeBicgstabL) != 0) {
      bicgstab_l_solve(total_iterations, accepted_corrections, residual, target);
    } else if ((solver_mode_ & kMgModeCaGcr) != 0) {
      ca_gcr_solve(total_iterations, accepted_corrections, residual, target);
    } else {
      fgmres_solve(total_iterations, accepted_corrections, residual, target);
    }
    if (!std::isfinite(static_cast<double>(residual)) ||
        residual > target) {
      throw std::runtime_error(
          "legacy Clover-MG did not reach the full true residual");
    }
    last_total_iterations_ = total_iterations;
    last_accepted_corrections_ = accepted_corrections;
    // Publish the total outer iteration count through the common getter
    // (getCloverBistabCgIterationsQcu), so KUPL MG reports carry the same
    // iteration evidence as CUDA/Torch instead of leaving it unrecoverable.
    set_.set_iterations(total_iterations);
    if (require_correction_ && accepted_corrections == 0) {
      throw std::runtime_error(
          "KUPL_REQUIRE_MG_CORRECTION=1 completed without an accepted coarse "
          "correction");
    }
    {
      MgProfileTimer timer(profile_, prof_store_seconds_);
      store_solution(fermion_out);
    }
    if (compact_fine_) {
      Real full_residual = 0;
      {
        MgProfileTimer timer(profile_, prof_full_residual_seconds_);
        full_residual = checked_full_residual(fermion_out);
      }
      const Real full_rhs_norm = std::sqrt(mg_norm2(
          static_cast<const Complex<Real> *>(fermion_in_),
          static_cast<int64_t>(canonical_input_.size()), distributed_));
      // 2026-12-10: the solver stops at levels_[0].target =
      // levels_[0].tolerance * |rhs_odd| (the parity-Schur norm), but this
      // check used |input_full| which includes both parities, making it
      // ~1.27x stricter than the stopping criterion -- a solve that met its
      // own target always failed here.  Compare against the same target the
      // solver used.
      const Real full_target = levels_[0].target;
      if (params_[kVerbose] != 0) {
        std::fprintf(
            stdout,
            "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
            "full true residual=%g target=%g relative=%g\n",
            static_cast<double>(full_residual),
            static_cast<double>(full_target),
            static_cast<double>(full_residual /
                                std::max(full_rhs_norm, Real(1))));
      }
      if (!std::isfinite(static_cast<double>(full_residual)) ||
          full_residual > full_target) {
        throw std::runtime_error(
            "legacy Clover-MG full true residual exceeds tolerance");
      }
    }
    print_level_iterations();
    print_profile(profile_start);
  }

  bool verify() {
    // CUDA's verify_tolerance / verify_galerkin_tolerance
    // (lattice_clover_multigrid.h:3761-3769): a c64 child level uses 2e-3
    // for the transfer pair and 5e-2 for the assembled Galerkin stencil; a
    // c128 child uses 1e-8 and 1e-6.  KUPL's mixed hierarchy stores its
    // coarse level in c64, so it takes the c64 thresholds.
    for (int parent = 0; parent + 1 < num_levels_; ++parent) {
      LegacyMgLevel<Real> &fine = levels_[parent];
      LegacyMgLevel<Real> &coarse = levels_[parent + 1];
      const bool child_c64 =
          sizeof(Real) == sizeof(float) || mixed_coarse_;
      const Real tolerance = child_c64 ? Real(2e-3) : Real(1e-8);
      const Real galerkin_tolerance = child_c64 ? Real(5e-2) : Real(1e-6);
      // The dof-level mapping audit used to be reached only from the corrector's
      // diagnostic.  It is a gate on the transfer pair, not part of any solver, so
      // it runs here instead - once per level, guarded inside.
      audit_transfer_mapping(parent,
                             std::max(1, fine.dims[0] / coarse.dims[0]),
                             std::max(1, fine.dims[1] / coarse.dims[1]),
                             std::max(1, fine.dims[2] / coarse.dims[2]),
                             std::max(1, fine.dims[3] / coarse.dims[3]));
      std::vector<Complex<Real>> coarse_seed(coarse.x.size());
      std::vector<Complex<Real>> fine_image(fine.x.size());
      std::vector<Complex<Real>> coarse_back(coarse.x.size());
      std::vector<Complex<Real>> parent_image(fine.x.size());
      std::vector<Complex<Real>> coarse_direct(coarse.x.size());
      std::vector<Complex<Real>> coarse_galerkin(coarse.x.size());
      for (std::size_t i = 0; i < coarse_seed.size(); ++i) {
        const Real phase =
            Real(0.013) * static_cast<Real>((i * 17 + parent * 31) % 101);
        coarse_seed[i] =
            Complex<Real>(std::cos(phase), Real(0.7) * std::sin(phase));
      }
      prolong(parent, fine_image, coarse_seed);
      restrict(parent, coarse_back, fine_image);
      apply_level(parent, parent_image, fine_image);
      restrict(parent, coarse_galerkin, parent_image);
      apply_level(parent + 1, coarse_direct, coarse_seed);
      const Real seed_norm = std::sqrt(mg_norm2(coarse_seed, distributed_));
      std::vector<Complex<Real>> projection_difference(coarse.x.size());
      for (std::size_t i = 0; i < projection_difference.size(); ++i) {
        projection_difference[i] = coarse_back[i] - coarse_seed[i];
      }
      const Real projection_error =
          std::sqrt(mg_norm2(projection_difference, distributed_)) / seed_norm;
      if (std::getenv("KUPL_VERIFY_DUMP") != nullptr) {
        const LegacyMgLevel<Real> &level_state = levels_[parent + 1];
        const int64_t level_volume =
            static_cast<int64_t>(level_state.dims[0]) * level_state.dims[1] *
            level_state.dims[2] * level_state.dims[3];
        const int64_t E_state = level_state.E;
        const Complex<Real> *nn7 =
            level_state.hop_nn + (7 * E_state * E_state) * level_volume;
        std::fprintf(stderr,
                     "VT rank=%d parent=%d dims=%d,%d,%d,%d E=%lld "
                     "sit0=(%.17g,%.17g) nn7_00_0=(%.17g,%.17g)\n",
                     params_[kNodeRank], parent, level_state.dims[0],
                     level_state.dims[1], level_state.dims[2],
                     level_state.dims[3], static_cast<long long>(E_state),
                     static_cast<double>(level_state.sitting[0].real()),
                     static_cast<double>(level_state.sitting[0].imag()),
                     static_cast<double>(nn7[0].real()),
                     static_cast<double>(nn7[0].imag()));
        std::fprintf(stderr,
                     "VERIFY_DUMP transition=%d rank=%d size=%zu\n", parent,
                     params_[kNodeRank], coarse.x.size());
        for (std::size_t i = 0; i < coarse.x.size(); ++i) {
          std::fprintf(stderr, "VD %d %zu %.17g %.17g %.17g %.17g\n",
                       params_[kNodeRank], i,
                       static_cast<double>(coarse_galerkin[i].real()),
                       static_cast<double>(coarse_galerkin[i].imag()),
                       static_cast<double>(coarse_direct[i].real()),
                       static_cast<double>(coarse_direct[i].imag()));
        }
      }
      std::vector<Complex<Real>> difference(coarse.x.size());
      for (std::size_t i = 0; i < difference.size(); ++i) {
        difference[i] = coarse_galerkin[i] - coarse_direct[i];
      }
      const Real galerkin_error =
          std::sqrt(mg_norm2(difference, distributed_)) /
          std::max(std::sqrt(mg_norm2(coarse_direct, distributed_)), Real(1));
      if (projection_error > tolerance ||
          galerkin_error > galerkin_tolerance) {
        const auto nonzero_count = [](const auto &field) {
          std::size_t count = 0;
          for (const auto &value : field) {
            if (std::abs(value) != 0) {
              ++count;
            }
          }
          return count;
        };
        std::fprintf(
            stderr,
            "PYQCU::KUPL::CLOVER_MULTIGRID_VERIFY:\n "
            "transition=%d projection=%g galerkin=%g tolerance=%g "
            "galerkin_tolerance=%g fine_nonzero=%zu "
            "coarse_back_nonzero=%zu\n",
            parent, static_cast<double>(projection_error),
            static_cast<double>(galerkin_error),
            static_cast<double>(tolerance),
            static_cast<double>(galerkin_tolerance),
            nonzero_count(fine_image), nonzero_count(coarse_back));
        return false;
      }
    }
    return true;
  }

private:
  void load_target_solution(std::vector<Complex<Real>> &compact,
                            const Complex<Real> *canonical) const {
    if (canonical == nullptr) {
      throw std::runtime_error("legacy Clover-MG received a null field");
    }
    const int parity = params_[kParity];
    if (parity != 0 && parity != 1) {
      throw std::runtime_error("legacy Clover-MG parity must be 0 or 1");
    }
    const int64_t vectors = static_cast<int64_t>(compact.size());
    const Complex<Real> *source =
        canonical + static_cast<int64_t>(parity) * vectors;
    std::copy(source, source + vectors, compact.begin());
  }

  void prepare_target_rhs(std::vector<Complex<Real>> &compact,
                          const void *full_rhs) {
    set_.clover_bistabcg_prepare(
        compact.data(), full_rhs, gauge_, clover_even_, clover_odd_,
        clover_even_inv_, clover_odd_inv_);
  }

  void store_solution(void *fermion_out) {
    if (!compact_fine_) {
      full_to_canonical(static_cast<Complex<Real> *>(fermion_out),
                        levels_[0].x);
      return;
    }
    set_.clover_bistabcg_reconstruct(
        fermion_out, fermion_in_, levels_[0].x.data(), gauge_, clover_even_,
        clover_odd_, clover_even_inv_, clover_odd_inv_);
  }

  Real checked_full_residual(void *fermion_out) {
    set_.clover_full_apply(canonical_output_.data(), fermion_out, gauge_,
                          clover_even_, clover_odd_, clover_even_inv_,
                          clover_odd_inv_);
    const auto *rhs = static_cast<const Complex<Real> *>(fermion_in_);
    const int64_t count = static_cast<int64_t>(canonical_input_.size());
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      canonical_input_[static_cast<std::size_t>(index)] =
          rhs[index] - canonical_output_[static_cast<std::size_t>(index)];
    }
    return std::sqrt(mg_norm2(canonical_input_, distributed_));
  }

  void allocate_level(LegacyMgLevel<Real> &level) {
    if (level.E <= 0 ||
        std::any_of(level.dims.begin(), level.dims.end(),
                    [](int value) { return value <= 0; })) {
      throw std::runtime_error("legacy Clover-MG level geometry is invalid");
    }
    const std::size_t size =
        static_cast<std::size_t>(level.E) * mg_volume(level.dims);
    for (auto *field :
         {&level.x, &level.rhs, &level.r, &level.rhat, &level.correction,
          &level.p, &level.v, &level.s, &level.t}) {
      field->assign(size, Complex<Real>(0));
    }
  }

  void canonical_to_full(std::vector<Complex<Real>> &full,
                         const Complex<Real> *canonical) const {
    const int X = params_[kLatX];
    const int Y = params_[kLatY];
    const int Z = params_[kLatZ];
    const int T = params_[kLatT];
    const int half_time = T / 2;
    const int64_t half_sites =
        static_cast<int64_t>(X) * Y * Z * half_time;
    const int64_t plane = static_cast<int64_t>(X) * Y * Z * T;
    const int64_t chunk = omp_chunk<Real>(half_sites);
    // Walk canonical half-sites once and emit both time parities.  The
    // component-major full layout used to require a 4-D division for every
    // component of every site on each legacy-MG fine application.
#pragma omp parallel for schedule(static, chunk)
    for (int64_t half_site = 0; half_site < half_sites; ++half_site) {
      int64_t remainder = half_site;
      const int t2 = static_cast<int>(remainder % half_time);
      remainder /= half_time;
      const int z = static_cast<int>(remainder % Z);
      remainder /= Z;
      const int y = static_cast<int>(remainder % Y);
      const int x = static_cast<int>(remainder / Y);
      const int even_parity = (x + y + z) & 1;
      const int64_t site =
          ((static_cast<int64_t>(x) * Y + y) * Z + z) * T;
      for (int component = 0; component < kVector; ++component) {
        const int64_t source =
            static_cast<int64_t>(component) * plane + site;
        full[static_cast<std::size_t>(source + 2 * t2 + even_parity)] =
            canonical[(static_cast<int64_t>(0) * kVector + component) *
                          half_sites +
                      half_site];
        full[static_cast<std::size_t>(
            source + 2 * t2 + (even_parity ^ 1))] =
            canonical[(static_cast<int64_t>(1) * kVector + component) *
                          half_sites +
                      half_site];
      }
    }
  }

  void full_to_canonical(Complex<Real> *canonical,
                         const std::vector<Complex<Real>> &full) const {
    const int X = params_[kLatX];
    const int Y = params_[kLatY];
    const int Z = params_[kLatZ];
    const int T = params_[kLatT];
    const int half_time = T / 2;
    const int64_t half_sites =
        static_cast<int64_t>(X) * Y * Z * half_time;
    const int64_t plane = static_cast<int64_t>(X) * Y * Z * T;
    const int64_t chunk = omp_chunk<Real>(half_sites);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t half_site = 0; half_site < half_sites; ++half_site) {
      int64_t remainder = half_site;
      const int t2 = static_cast<int>(remainder % half_time);
      remainder /= half_time;
      const int z = static_cast<int>(remainder % Z);
      remainder /= Z;
      const int y = static_cast<int>(remainder % Y);
      const int x = static_cast<int>(remainder / Y);
      const int even_parity = (x + y + z) & 1;
      const int64_t site =
          ((static_cast<int64_t>(x) * Y + y) * Z + z) * T;
      for (int component = 0; component < kVector; ++component) {
        const int64_t source =
            static_cast<int64_t>(component) * plane + site;
        canonical[(static_cast<int64_t>(0) * kVector + component) *
                      half_sites +
                  half_site] =
            full[static_cast<std::size_t>(source + 2 * t2 + even_parity)];
        canonical[(static_cast<int64_t>(1) * kVector + component) *
                      half_sites +
                  half_site] =
            full[static_cast<std::size_t>(
                source + 2 * t2 + (even_parity ^ 1))];
      }
    }
  }

  void apply_level(int level, std::vector<Complex<Real>> &out,
                   const std::vector<Complex<Real>> &in) {
    MgProfileTimer timer(profile_, level == 0 ? prof_fine_apply_seconds_
                                              : prof_coarse_apply_seconds_);
    ++(level == 0 ? prof_fine_apply_calls_ : prof_coarse_apply_calls_);
    if (level == 0) {
      if (compact_fine_) {
        set_.clover_bistabcg_dslash(
            out.data(), in.data(), gauge_, clover_even_, clover_odd_,
            clover_even_inv_, clover_odd_inv_);
        return;
      }
      // Legacy MG stores full-site vectors; the QCU full operator consumes
      // parity-compressed canonical vectors.
      full_to_canonical(canonical_input_.data(), in);
      set_.clover_full_apply(
          canonical_output_.data(), canonical_input_.data(), gauge_, clover_even_,
          clover_odd_, clover_even_inv_, clover_odd_inv_);
      canonical_to_full(out, canonical_output_.data());
      return;
    }
    if constexpr (std::is_same<Real, double>::value) {
      if (mixed_coarse_ && level == 1) {
        using F = Complex<float>;
        const int E = levels_[1].E;
        const int X = levels_[1].dims[0], Y = levels_[1].dims[1];
        const int Z = levels_[1].dims[2], T = levels_[1].dims[3];
        const std::size_t count = static_cast<std::size_t>(E) * X * Y * Z * T;
        std::vector<F> in64(count), out64(count);
        for (std::size_t i = 0; i < count; ++i) {
          in64[i] = F(static_cast<float>(in[i].real()),
                      static_cast<float>(in[i].imag()));
        }
        apply_coarse64(out64, in64);
        for (std::size_t i = 0; i < count; ++i) {
          out[i] = Complex<Real>(static_cast<Real>(out64[i].real()),
                                 static_cast<Real>(out64[i].imag()));
        }
        return;
      }
    }
    LegacyMgLevel<Real> &state = levels_[level];
    set_.multigrid_coarse_dslash_wide(
        out.data(), in.data(), state.sitting, state.hop_nn, state.hop_diag,
        state.E, state.dims[0], state.dims[1], state.dims[2], state.dims[3]);
  }

  void restrict(int parent, std::vector<Complex<Real>> &coarse,
                const std::vector<Complex<Real>> &fine) {
    MgProfileTimer timer(profile_, prof_restrict_seconds_);
    ++prof_restrict_calls_;
    if constexpr (std::is_same<Real, double>::value) {
      if (mixed_coarse_ && parent == 0) {
        mixed_restrict64(fine, coarse);
        return;
      }
    }
    LegacyMgLevel<Real> &p = levels_[parent];
    LegacyMgLevel<Real> &c = levels_[parent + 1];
    set_.multigrid_restrict(
        coarse.data(), fine.data(), p.null_vectors, c.E, p.E, p.dims[0],
        p.dims[1], p.dims[2], p.dims[3], c.dims[0], c.dims[1], c.dims[2],
        c.dims[3]);
  }

  void prolong(int parent, std::vector<Complex<Real>> &fine,
               const std::vector<Complex<Real>> &coarse) {
    MgProfileTimer timer(profile_, prof_prolong_seconds_);
    ++prof_prolong_calls_;
    if constexpr (std::is_same<Real, double>::value) {
      if (mixed_coarse_ && parent == 0) {
        mixed_prolong64(coarse, fine);
        return;
      }
    }
    LegacyMgLevel<Real> &p = levels_[parent];
    LegacyMgLevel<Real> &c = levels_[parent + 1];
    set_.multigrid_prolong(
        fine.data(), coarse.data(), p.null_vectors, c.E, p.E, p.dims[0],
        p.dims[1], p.dims[2], p.dims[3], c.dims[0], c.dims[1], c.dims[2],
        c.dims[3]);
  }

  // One Krylov chunk: up to `iterations` BiCGStab iterations on `level`.
  //
  // A chunk is NOT necessarily a BiCGStab run.  `state.restart` is the restart
  // length, counted in absolute iterations through `state.since_restart`.  Under
  // the FGMRES outer solver NOTHING sets it: the fine level restarts on FGMRES's
  // own m = 10 and every coarse level keeps the default 0, so each coarse chunk is
  // one uninterrupted BiCGStab segment.  The old note here claimed level 0 carried
  // the --restart value; that was true of the deleted corrector and is not true
  // now.  A restart, when a level does have one, re-initialises
  // rhat = r, p = v = 0, rho_old = alpha = omega = 1 and touches nothing else:
  // x and the true residual r are continuous across it.
  //
  // `state.restart <= 0` keeps the pre-decoupling behaviour (one unbroken
  // BiCGStab for the whole chunk).  The coarse levels use it: their solves are
  // 2-iteration smoothers plus one coarsest-level solve, and changing them would
  // move level1 counts for no measurement in hand.
  // ---------------------------------------------------------------------
  // CUDA-parity outer solver.
  //
  // CUDA runs the MG as a RIGHT PRECONDITIONER inside FGMRES(m=10) / CA-GCR
  // (cpp/cuda/qcu/include/lattice_clover_multigrid.h:5749-5825): z_j = M^-1 v_j,
  // w = A z_j, Arnoldi, then x += Z y.  M^-1 is one fine pre-smoothing pass
  // (nu_pre steps of MR, CG or Chebyshev, :5292-5345) followed by one coarse
  // cycle and a prolongation added with weight 1; post-smoothing is omitted on
  // purpose (:5378 "nu_post smoothing omitted (v1): outer FGMRES handles the
  // remaining high-frequency error").
  //
  // This backend used to run the OPPOSITE structure - the MG corrected a running
  // BiCGStab residual in place, with analytic optimal damping - which is why no
  // measurement could attribute a difference to the hardware.  That path is gone.
  // ---------------------------------------------------------------------

  // Mixed hierarchy (c128 fine + c64 coarse): CUDA stores the null vectors in
  // the child/coarse precision and its mixed_restrict_typed<float,double> /
  // mixed_prolong_typed<double,float> cast to/from c64.  Keep a c64 copy of
  // the child-precision basis here (halves the 212 MB/rank transfer stream and
  // matches CUDA's coarse restrict rounding: parent fine cast to c64, float
  // multiply/accumulate, output exact c64).  Prolongation casts the c64 basis
  // and c64 coarse vector back to double and accumulates in double, matching
  // CUDA's Out=double path.
  void setup_mixed_null64_dispatch(std::true_type) {
    const int64_t fine_volume =
        static_cast<int64_t>(levels_[0].dims[0]) * levels_[0].dims[1] *
        levels_[0].dims[2] * levels_[0].dims[3];
    const int64_t count = static_cast<int64_t>(levels_[1].E) *
                          static_cast<int64_t>(levels_[0].E) * fine_volume;
    mixed_null64_.resize(static_cast<std::size_t>(count));
    // Mixed hierarchies store the coarse null basis in the child (c64)
    // precision, matching the CUDA mixed layout and pyqcu.mrhs assets.
    const Complex<float> *source =
        reinterpret_cast<const Complex<float> *>(levels_[0].null_vectors);
    for (int64_t i = 0; i < count; ++i) {
      mixed_null64_[static_cast<std::size_t>(i)] = source[i];
    }
  }
  void setup_mixed_null64_dispatch(std::false_type) {}

  void mixed_restrict64(const std::vector<Complex<Real>> &fine,
                        std::vector<Complex<Real>> &coarse) {
    using C = Complex<Real>;
    using F = Complex<float>;
    LegacyMgLevel<Real> &p = levels_[0];
    LegacyMgLevel<Real> &c = levels_[1];
    const int E = c.E;
    const int e = p.E;
    const int Xf = p.dims[0];
    const int Yf = p.dims[1];
    const int Zf = p.dims[2];
    const int Tf = p.dims[3];
    const int Xc = c.dims[0];
    const int Yc = c.dims[1];
    const int Zc = c.dims[2];
    const int Tc = c.dims[3];
    const int bx = Xf / Xc;
    const int by = Yf / Yc;
    const int bz = Zf / Zc;
    const int bt = Tf / Tc;
    const int64_t fine_volume =
        static_cast<int64_t>(Xf) * Yf * Zf * Tf;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    coarse.assign(static_cast<std::size_t>(E) * coarse_volume, C(0));
    const F *null_data = mixed_null64_.data();
#pragma omp parallel for schedule(static)
    for (int E_idx = 0; E_idx < E; ++E_idx) {
      std::vector<F> sum(static_cast<std::size_t>(coarse_volume), F(0));
      for (int e_idx = 0; e_idx < e; ++e_idx) {
        const F *null_slice =
            null_data +
            (static_cast<int64_t>(E_idx) * e + e_idx) * fine_volume;
        const C *fine_slice =
            fine.data() + static_cast<int64_t>(e_idx) * fine_volume;
        int64_t cursor = 0;
        for (int xc = 0; xc < Xc; ++xc) {
          for (int dx = 0; dx < bx; ++dx) {
            const int x = xc * bx + dx;
            for (int yc = 0; yc < Yc; ++yc) {
              for (int dy = 0; dy < by; ++dy) {
                const int y = yc * by + dy;
                for (int zc = 0; zc < Zc; ++zc) {
                  for (int dz = 0; dz < bz; ++dz) {
                    const int z = zc * bz + dz;
                    for (int tc = 0; tc < Tc; ++tc) {
                      for (int dt = 0; dt < bt; ++dt) {
                        const int t = tc * bt + dt;
                        const int64_t fine_site =
                            ((static_cast<int64_t>(x) * Yf + y) * Zf + z) *
                                Tf +
                            t;
                        const int64_t coarse_site =
                            ((static_cast<int64_t>(xc) * Yc + yc) * Zc +
                             zc) *
                                Tc +
                            tc;
                        const F &projector = null_slice[cursor++];
                        const C &vin = fine_slice[fine_site];
                        const F v(static_cast<float>(vin.real()),
                                  static_cast<float>(vin.imag()));
                        sum[static_cast<std::size_t>(coarse_site)] += F(
                            projector.real() * v.real() +
                                projector.imag() * v.imag(),
                            projector.real() * v.imag() -
                                projector.imag() * v.real());
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      C *out_E = coarse.data() + static_cast<int64_t>(E_idx) * coarse_volume;
      for (int64_t site = 0; site < coarse_volume; ++site) {
        const F &value = sum[static_cast<std::size_t>(site)];
        out_E[site] = C(static_cast<Real>(value.real()),
                        static_cast<Real>(value.imag()));
      }
    }
  }

  void mixed_prolong64(const std::vector<Complex<Real>> &coarse,
                       std::vector<Complex<Real>> &fine) {
    using C = Complex<Real>;
    using F = Complex<float>;
    LegacyMgLevel<Real> &p = levels_[0];
    LegacyMgLevel<Real> &c = levels_[1];
    const int E = c.E;
    const int e = p.E;
    const int Xf = p.dims[0];
    const int Yf = p.dims[1];
    const int Zf = p.dims[2];
    const int Tf = p.dims[3];
    const int Xc = c.dims[0];
    const int Yc = c.dims[1];
    const int Zc = c.dims[2];
    const int Tc = c.dims[3];
    const int bx = Xf / Xc;
    const int by = Yf / Yc;
    const int bz = Zf / Zc;
    const int bt = Tf / Tc;
    const int64_t fine_volume =
        static_cast<int64_t>(Xf) * Yf * Zf * Tf;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    fine.assign(static_cast<std::size_t>(e) * fine_volume, C(0));
    const F *null_data = mixed_null64_.data();
#pragma omp parallel for schedule(static)
    for (int e_idx = 0; e_idx < e; ++e_idx) {
      C *out_col = fine.data() + static_cast<int64_t>(e_idx) * fine_volume;
      for (int E_idx = 0; E_idx < E; ++E_idx) {
        const F *null_slice =
            null_data +
            (static_cast<int64_t>(E_idx) * e + e_idx) * fine_volume;
        const C *coarse_slice =
            coarse.data() + static_cast<int64_t>(E_idx) * coarse_volume;
        int64_t cursor = 0;
        for (int xc = 0; xc < Xc; ++xc) {
          for (int dx = 0; dx < bx; ++dx) {
            const int x = xc * bx + dx;
            for (int yc = 0; yc < Yc; ++yc) {
              for (int dy = 0; dy < by; ++dy) {
                const int y = yc * by + dy;
                for (int zc = 0; zc < Zc; ++zc) {
                  for (int dz = 0; dz < bz; ++dz) {
                    const int z = zc * bz + dz;
                    for (int tc = 0; tc < Tc; ++tc) {
                      for (int dt = 0; dt < bt; ++dt) {
                        const int t = tc * bt + dt;
                        const int64_t fine_site =
                            ((static_cast<int64_t>(x) * Yf + y) * Zf + z) *
                                Tf +
                            t;
                        const int64_t coarse_site =
                            ((static_cast<int64_t>(xc) * Yc + yc) * Zc +
                             zc) *
                                Tc +
                            tc;
                        const F &value = null_slice[cursor++];
                        const C projector(static_cast<Real>(value.real()),
                                          static_cast<Real>(value.imag()));
                        out_col[fine_site] += multiply_complex(
                            projector, coarse_slice[coarse_site]);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // nu_pre steps, same parameter and same default as CUDA
  // (_MG_MU_PRE_, default 4 at lattice_clover_multigrid.h:5293).
  int mu_pre_steps() const {
    // CUDA's parameter semantics (apply_mg_prec / v_cycle): a negative slot is
    // an explicit zero pre-smoothing (parse_params() writes -1 for the
    // zero-word default), 0 is "unset" and takes the default of four, and a
    // positive value is the step count as written (no upper clamp on CUDA).
    // A zero-step (coarse-only) preconditioner was once tried behind an
    // environment override and removed because three compute-node jobs died
    // with SIGTERM inside that arm; the zero-word default reaches zero steps
    // through the ordinary parameter decode and has run stably at L8 and L16.
    if (zero_word_default_ && params_[kMgMuPre] == 0) {
      // CUDA's zero-word default stores _MG_MU_PRE_ = -1, which decodes to
      // 0 pre-smoothing steps (unlike an explicit 0, which defaults to 4).
      return 0;
    }
    return mg_mu_pre_steps(params_[kMgMuPre]);
  }

  // Post-smoothing count.  CUDA's encoding: bits 16..23 of the outer-mode
  // word carry value+1 (0 = unset), so params[58] is unchanged.  The
  // environment variable remains the experiment fallback, read once.
  int mg_mu_post() const {
    const int packed =
        (solver_mode_ >> kMgModeMuPostShift) & kMgModeMuPostMask;
    if (packed > 0) {
      return packed - 1;
    }
    static const int from_env = []() {
      const char *value = std::getenv("PYQCU_MG_MU_POST");
      return value != nullptr ? std::atoi(value) : 0;
    }();
    return from_env;
  }

  // One MR smoothing pass on level's (x, r), matching CUDA's MR branch
  // (:5319-5336): alpha = <A r, r> / <A r, A r>, x += alpha r, r -= alpha A r.
  // mg_dot_pair returns {<a,a>, <a,b>}, so both scalars arrive in ONE collective
  // - that is what makes four steps affordable on this backend.
  void mr_smooth(int level, int steps) {
    using C = Complex<Real>;
    LegacyMgLevel<Real> &state = levels_[level];
    const int64_t count = static_cast<int64_t>(state.x.size());
    const int64_t chunk = omp_chunk<Real>(count);
    for (int step = 0; step < steps; ++step) {
      apply_level(level, state.v, state.r);
      const auto pair = mg_dot_pair(state.v, state.r, distributed_);
      const Real denominator = pair[0].real();
      const bool bad =
          !std::isfinite(static_cast<double>(pair[0].real())) ||
          !std::isfinite(static_cast<double>(pair[0].imag())) ||
          !std::isfinite(static_cast<double>(pair[1].real())) ||
          !std::isfinite(static_cast<double>(pair[1].imag())) ||
          denominator <= Real(1e-30);
      // CUDA's mg_mr_give_alpha (lattice_clover_multigrid.h:255-271) clamps a
      // zero/invalid alpha to 0 and STILL performs the step (a no-op); it does
      // not abort the remaining steps.  Matching that keeps the smoother's
      // step count identical when a direction is exhausted.
      C alpha(0);
      if (!bad) {
        alpha = pair[1] / C(denominator, 0);
        if (!std::isfinite(static_cast<double>(alpha.real())) ||
            !std::isfinite(static_cast<double>(alpha.imag()))) {
          alpha = C(0);
        }
      }
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        state.x[i] += alpha * state.r[i];
        state.r[i] -= alpha * state.v[i];
      }
    }
  }

  // Chebyshev polynomial smoother on level's (x, r, p), ported from CUDA's
  // chebyshev_smooth_fine/coarse (lattice_clover_multigrid.h:2597-2750):
  // one sample matvec fixes (lambda_min, lambda_max); each step is
  //   p_n = alpha*r + beta*p_prev; x += p_n; r -= A p_n
  // with the CUDA recurrence beta=(delta*alpha/2)^2, alpha=1/(theta-beta).
  void chebyshev_smooth(int level, int n_iter) {
    if (n_iter <= 0) {
      return;
    }
    LegacyMgLevel<Real> &state = levels_[level];
    using C = Complex<Real>;
    const int64_t count = static_cast<int64_t>(state.x.size());
    const int64_t chunk = omp_chunk<Real>(count);
    apply_level(level, state.v, state.r);
    const Real rr2 = mg_norm2(state.r, distributed_);
    const Real ar2 = mg_norm2(state.v, distributed_);
    const Real ratio =
        (rr2 > Real(0) && ar2 >= Real(0)) ? std::sqrt(ar2 / rr2) : Real(1);
    Real lambda_min = Real(0);
    Real lambda_max = Real(0);
    mg_chebyshev_bounds<Real>(ratio, lambda_min, lambda_max);
    const Real theta = (lambda_max + lambda_min) * Real(0.5);
    const Real delta = (lambda_max - lambda_min) * Real(0.5);
    Real alpha = (theta > Real(0)) ? Real(1) / theta : Real(0);
    Real beta = Real(0);
    if (!std::isfinite(static_cast<double>(alpha)) || alpha <= Real(0)) {
      alpha = Real(1) / lambda_max;
      beta = Real(0);
    }
    std::fill(state.p.begin(), state.p.end(), C(0));
    for (int k = 0; k < n_iter; ++k) {
      // CUDA mg_cheb_update_p_x: pn = r*alpha + p*beta; x += pn.
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        const C pn = state.r[i] * alpha + state.p[i] * beta;
        state.p[i] = pn;
        state.x[i] += pn;
      }
      apply_level(level, state.v, state.p);
      // CUDA mg_cheb_update_r: r -= A p.
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        state.r[i] -= state.v[i];
      }
      const Real next_beta =
          (delta * alpha * Real(0.5)) * (delta * alpha * Real(0.5));
      const Real denom = theta - next_beta;
      if (!std::isfinite(static_cast<double>(next_beta)) ||
          !std::isfinite(static_cast<double>(denom)) || denom <= Real(0)) {
        beta = Real(0);
        alpha = Real(0.8) / lambda_max;
      } else {
        beta = next_beta;
        alpha = Real(1) / denom;
      }
    }
  }

  // ---------------------------------------------------------------------
  // CUDA's G9 fine64 mirror: a c64 copy of the fine Schur operator used only
  // inside the preconditioner (pre/post MR smoothing and the residual that the
  // coarse restriction sees).  The outer Krylov space, the coarse levels and
  // the true residuals stay in the caller's precision.  Built only for
  // T = double and the compact odd-Schur layout; the tag-dispatched overload
  // keeps the float instantiation free of double->float casts.
  // ---------------------------------------------------------------------
  template <typename OtherReal>
  static void cast_field(const std::vector<Complex<Real>> &source,
                         std::vector<Complex<OtherReal>> &target) {
    const int64_t count = static_cast<int64_t>(source.size());
    target.resize(source.size());
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      const auto i = static_cast<std::size_t>(index);
      target[i] = Complex<OtherReal>(
          static_cast<OtherReal>(source[i].real()),
          static_cast<OtherReal>(source[i].imag()));
    }
  }

  template <typename OtherReal>
  static void cast_field(const std::vector<Complex<OtherReal>> &source,
                         std::vector<Complex<Real>> &target) {
    const int64_t count = static_cast<int64_t>(source.size());
    target.resize(source.size());
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      const auto i = static_cast<std::size_t>(index);
      target[i] = Complex<Real>(
          static_cast<Real>(source[i].real()),
          static_cast<Real>(source[i].imag()));
    }
  }

  void fine64_dslash(std::vector<Complex<float>> &out,
                     const std::vector<Complex<float>> &in) {
    MgProfileTimer timer(profile_, prof_fine64_dslash_seconds_);
    ++prof_fine64_dslash_calls_;
    fine64_set_->clover_bistabcg_dslash(
        out.data(), in.data(), fine64_gauge_.data(), fine64_even_.data(),
        fine64_odd_.data(), fine64_even_inv_.data(), fine64_odd_inv_.data());
  }

  // MR steps in c64 on (fine64_x_, fine64_r_), the float counterpart of
  // mr_smooth(): same alpha guard as CUDA's mg_mr_give_alpha<float>.
  void mr_smooth_fine64(int steps) {
    using F = Complex<float>;
    const int64_t count = static_cast<int64_t>(fine64_x_.size());
    const int64_t chunk = omp_chunk<float>(count);
    for (int step = 0; step < steps; ++step) {
      fine64_dslash(fine64_v_, fine64_r_);
      const auto pair = mg_dot_pair(fine64_v_, fine64_r_, distributed_);
      const float denominator = pair[0].real();
      const bool bad =
          !std::isfinite(static_cast<double>(pair[0].real())) ||
          !std::isfinite(static_cast<double>(pair[0].imag())) ||
          !std::isfinite(static_cast<double>(pair[1].real())) ||
          !std::isfinite(static_cast<double>(pair[1].imag())) ||
          denominator <= 1e-30f;
      F alpha(0);
      if (!bad) {
        alpha = pair[1] / F(denominator, 0);
        if (!std::isfinite(static_cast<double>(alpha.real())) ||
            !std::isfinite(static_cast<double>(alpha.imag()))) {
          alpha = F(0);
        }
      }
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        fine64_x_[i] += alpha * fine64_r_[i];
        fine64_r_[i] -= alpha * fine64_v_[i];
      }
    }
  }

  void setup_fine64() {
    setup_fine64_dispatch(std::is_same<Real, double>{});
  }
  void setup_fine64_dispatch(std::false_type) {}
  void setup_fine64_dispatch(std::true_type) {
    const int64_t half_sites =
        static_cast<int64_t>(params_[kLatX]) * params_[kLatY] *
        params_[kLatZ] * (params_[kLatT] / 2);
    const int64_t gauge_count = 72 * half_sites;   // 2 parities * 3*3*4
    const int64_t clover_count = 144 * half_sites; // 4*3*4*3 per parity
    const int64_t vector_count = static_cast<int64_t>(levels_[0].x.size());
    std::array<int32_t, kParamsSize> params64;
    for (int i = 0; i < kParamsSize; ++i) {
      params64[i] = params_[i];
    }
    params64[kDataType] = kLatC64;
    params64[kSetPlan] = kSetPlanSolver;
    std::array<float, kArgvSize> argv64;
    for (int i = 0; i < kArgvSize; ++i) {
      argv64[i] = static_cast<float>(set_.real_parameter(i));
    }
    fine64_set_.reset(
        new LatticeSet<float>(params64.data(), argv64.data(), set_ptrs_));
    const auto *gauge_in = static_cast<const Complex<Real> *>(gauge_);
    fine64_gauge_.resize(static_cast<std::size_t>(gauge_count));
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < gauge_count; ++i) {
      fine64_gauge_[static_cast<std::size_t>(i)] = Complex<float>(
          static_cast<float>(gauge_in[i].real()),
          static_cast<float>(gauge_in[i].imag()));
    }
    // CUDA's setup_fine64 (lattice_clover_multigrid.h:1409-1420) builds only
    // the parity the odd-Schur preconditioner reads: the target-parity Clover
    // term and the other-parity inverse.  Calling clovers() for both parities
    // computed the target-parity inverse too (unused) and cost ~0.6 s at L24;
    // keep the same production arrays and skip that inversion.
    const int target = params_[kParity] & 1;
    const int other = 1 - target;
    auto &term_target = target == 0 ? fine64_even_ : fine64_odd_;
    auto &term_other = other == 0 ? fine64_even_ : fine64_odd_;
    auto &inv_other = other == 0 ? fine64_even_inv_ : fine64_odd_inv_;
    auto &inv_target = target == 0 ? fine64_even_inv_ : fine64_odd_inv_;
    term_target.assign(static_cast<std::size_t>(clover_count), Complex<float>(0));
    inv_other.assign(static_cast<std::size_t>(clover_count), Complex<float>(0));
    term_other.clear();
    inv_target.clear();
    // The caller already built the c128 Clover terms for both parities.  The
    // mirror only reads clover[target] and inverse[other]; casting those two
    // arrays to c64 is ~0.5 s cheaper at L24 than recomputing Clover + inverse
    // in float, and differs from the float recomputation only by c64 rounding
    // of the preconditioner.  Fall back to the float recomputation if the
    // caller left either pointer null.
    const auto *term_source = static_cast<const Complex<Real> *>(
        target == 0 ? clover_even_ : clover_odd_);
    const auto *inv_source = static_cast<const Complex<Real> *>(
        other == 0 ? clover_even_inv_ : clover_odd_inv_);
    // Default path casts the caller's c128 Clover term/inverse to c64
    // (setup 0.60 -> 0.115 s at L24).  Set PYQCU_MG_FINE64_RECOMPUTE_CLOVER=1
    // to rebuild them in float from the c64 gauge (CUDA G9 original path;
    // L8 cast-vs-recompute solution relative difference 9.3e-8,
    // logs/v202612151416.txt).
    static const bool force_float_recompute = [] {
      const char *value = std::getenv("PYQCU_MG_FINE64_RECOMPUTE_CLOVER");
      return value != nullptr && std::atoi(value) != 0;
    }();
    if (!force_float_recompute && term_source != nullptr &&
        inv_source != nullptr) {
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < clover_count; ++i) {
        const auto index = static_cast<std::size_t>(i);
        term_target[index] = Complex<float>(
            static_cast<float>(term_source[i].real()),
            static_cast<float>(term_source[i].imag()));
        inv_other[index] = Complex<float>(
            static_cast<float>(inv_source[i].real()),
            static_cast<float>(inv_source[i].imag()));
      }
    } else {
      term_other.assign(static_cast<std::size_t>(clover_count), Complex<float>(0));
      params64[kParity] = other;
      fine64_set_->update_params(params64.data());
      fine64_set_->clovers(term_other.data(), inv_other.data(),
                           fine64_gauge_.data());
      params64[kParity] = target;
      fine64_set_->update_params(params64.data());
      fine64_set_->clover(term_target.data(), fine64_gauge_.data());
    }
    params64[kParity] = params_[kParity];
    fine64_set_->update_params(params64.data());
    fine64_x_.assign(static_cast<std::size_t>(vector_count), Complex<float>(0));
    fine64_r_.assign(static_cast<std::size_t>(vector_count), Complex<float>(0));
    fine64_v_.assign(static_cast<std::size_t>(vector_count), Complex<float>(0));
    fine64_enabled_ = true;
    if (params_[kVerbose] != 0 && params_[kNodeRank] == 0) {
      std::fprintf(stdout,
                   "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                   "MG_FINE64: c64 fine smoother enabled\n");
    }
  }

  // M^-1 v: exactly CUDA's apply_mg_prec.  Zero, nu_pre MR steps on the incoming
  // vector, one coarse cycle on the residual that remains, then prolong and add
  // with weight 1 (CUDA takes t=1; the analytic damping belongs to the corrector
  // path and is deliberately not used here, because the outer FGMRES absorbs a
  // badly scaled direction).
  void apply_mg_preconditioner(std::vector<Complex<Real>> &out,
                               const std::vector<Complex<Real>> &in) {
    using C = Complex<Real>;
    MgProfileTimer timer(profile_, prof_coarse_correction_seconds_);
    ++prof_coarse_correction_calls_;
    LegacyMgLevel<Real> &fine = levels_[0];
    // levels_[0].x IS the FGMRES solution vector.  The preconditioner needs a
    // zeroed buffer of its own, so save and restore instead of borrowing it:
    // zeroing it here silently discarded every update FGMRES had accumulated,
    // which is exactly why the true residual grew across restarts (0.497 ->
    // 5.74) while the Givens estimate kept falling to 1e-3.  The basis probe
    // excluded the other explanations first: z_j were not parallel (overlap with
    // z_0 was 0.14-0.17), h_{j+1,j} was not degenerate (0.09-0.41) and h_jj was
    // ~1.0, i.e. M^-1 ~ A^-1, so one iteration should almost solve it.
    const std::vector<C> saved_solution = fine.x;
    std::fill(fine.x.begin(), fine.x.end(), C(0));
    fine.r = in;
    const bool use_chebyshev = (solver_mode_ & kMgModeChebyshev) != 0;
    auto fine_pre_smooth = [&]() {
      if (use_chebyshev) {
        // CUDA apply_mg_prec: Chebyshev replaces the MR pre-smoother (the
        // fine64 mirror is MR-only and is not used on this branch).
        chebyshev_smooth(0, mu_pre_steps());
      } else {
        mr_smooth(0, mu_pre_steps());
      }
    };
    if constexpr (std::is_same<Real, double>::value) {
      if (fine64_enabled_ && !use_chebyshev) {
        // CUDA apply_mg_prec with G9: precast the input once, run mu_pre MR
        // steps in c64 (x starts at zero), then form the restricted residual
        // as cast(in) - S64 x in c64 and cast both back to T.  With mu_pre=0
        // this still rounds the residual through c64, exactly like CUDA's
        // fine64_pre_smooth + fine64_residual pair.
        std::fill(fine64_x_.begin(), fine64_x_.end(), Complex<float>(0));
        const int pre_steps = mu_pre_steps();
        if (pre_steps > 0) {
          cast_field(in, fine64_rhs_);
          fine64_r_ = fine64_rhs_;
          mr_smooth_fine64(pre_steps);
          fine64_dslash(fine64_v_, fine64_x_);
          for (std::size_t i = 0; i < fine64_r_.size(); ++i) {
            fine64_r_[i] = fine64_rhs_[i] - fine64_v_[i];
          }
          cast_field(fine64_x_, fine.x);
          cast_field(fine64_r_, fine.r);
        }
        // With zero pre-smoothing fine.x/fine.r are already zero/in and
        // S*0 == 0, so no fine64 dslash or cast round trip is needed.
      } else {
        fine_pre_smooth();
      }
    } else {
      fine_pre_smooth();
    }
    if (num_levels_ > 1) {
      LegacyMgLevel<Real> &child = levels_[1];
      restrict(0, child.rhs, fine.r);
      std::vector<C> coarse_correction(child.x.size(), C(0));
      // Deflation control experiment, CUDA/QUDA parity
      // (cpp/cuda/qcu/include/lattice_clover_multigrid.h "coarse_projection"):
      // the Galerkin correction P A_c^-1 P^dag r only removes a few percent per
      // application here because the coarse Schur operator A_c is indefinite,
      // while the orthogonal projection P P^dag r always reduces ||r|| when the
      // null vectors are block-orthonormal.  PYQCU_MG_COARSE_PROJECT=1 replaces
      // the coarse solve with x_c = P^dag r; the default 0 path stays exactly
      // the Galerkin solve so existing measurements reproduce bit for bit.
      static const bool coarse_projection = []() {
        const char *value = std::getenv("PYQCU_MG_COARSE_PROJECT");
        return value != nullptr && std::atoi(value) != 0;
      }();
      if (coarse_projection) {
        coarse_correction = child.rhs;
      } else {
        MgProfileTimer cycle_timer(profile_, prof_coarse_solve_seconds_);
        ++prof_coarse_solve_calls_;
        // The preconditioner entry is the only place CUDA's warm-coarse
        // experiment preserves level 1 across calls; recursive and BiCGStabL
        // coarse corrections stay cold (coarse_correction resets the child).
        cycle(1, child.rhs, coarse_correction, cycle_kind_, true);
      }
      prolong(0, fine.correction, coarse_correction);
      const int64_t count = static_cast<int64_t>(fine.x.size());
      const int64_t chunk = omp_chunk<Real>(count);
      // Adaptive acceptance (legacy KUPL behaviour, cpp/kupl AGENTS.md
      // 2026-10-21): when the coarse Schur operator is indefinite the Galerkin
      // correction can increase the residual.  Take the optimal step along the
      // correction direction, alpha = <in, S c> / <S c, S c>, clamped to
      // [0, 1]; a non-finite or non-positive alpha means "no correction".
      // FGMRES is flexible, so a data-dependent preconditioner is allowed.
      static const bool adaptive_accept = []() {
        const char *value = std::getenv("PYQCU_MG_ADAPTIVE_ACCEPT");
        return value != nullptr && std::atoi(value) != 0;
      }();
      static const bool trace_vcycle = []() {
        const char *value = std::getenv("PYQCU_MG_TRACE_VCYCLE");
        return value != nullptr && std::atoi(value) != 0;
      }();
      Real applied_scale = Real(1);
      std::vector<C> image;
      if (adaptive_accept || trace_vcycle) {
        image.assign(static_cast<std::size_t>(count), C(0));
        apply_level(0, image, fine.correction);
      }
      if (adaptive_accept) {
        const auto pair = mg_dot_pair(in, image, distributed_);
        const Real image_norm2 = mg_norm2(image, distributed_);
        const Real dot = pair[1].real();
        if (std::isfinite(static_cast<double>(dot)) && dot > Real(0) &&
            image_norm2 > Real(0)) {
          Real alpha = dot / image_norm2;
          // EXPERIMENT 2026-12-10: negative alpha is allowed (clamped to
          // [-1, 1]) so a sign error in the coarse operator shows up as a
          // residual decrease under the flipped direction instead of being
          // hidden behind the "skip" branch.
          if (alpha > Real(1)) {
            alpha = Real(1);
          }
          if (alpha < Real(-1)) {
            alpha = Real(-1);
          }
          applied_scale = alpha;
        } else {
          applied_scale = Real(0);
        }
      }
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        fine.x[i] += applied_scale * fine.correction[i];
      }
      // V-cycle trace, CUDA parity (PYQCU_MG_TRACE_VCYCLE): how much of the
      // RESIDUAL does the coarse correction remove before post-smoothing?
      // The correction lives in solution space, so the residual must be
      // recomputed as in - S c; comparing |in - c| directly mixes the spaces.
      if (trace_vcycle && !image.empty()) {
        std::vector<C> residual_after(count, C(0));
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const auto i = static_cast<std::size_t>(index);
          residual_after[i] = in[i] - applied_scale * image[i];
        }
        const Real in_norm = std::sqrt(mg_norm2(in, distributed_));
        const Real correction_norm =
            std::sqrt(mg_norm2(fine.correction, distributed_));
        const Real image_norm = std::sqrt(mg_norm2(image, distributed_));
        const Real after_norm =
            std::sqrt(mg_norm2(residual_after, distributed_));
        if (params_[kNodeRank] == 0) {
          std::fprintf(stderr,
                       "PYQCU::KUPL::MG_VCYCLE_TRACE:\n "
                       "in=%g xc=%g Sxc=%g in_minus_Sxc=%g reduction=%g "
                       "projection=%d alpha=%g\n",
                       static_cast<double>(in_norm),
                       static_cast<double>(correction_norm),
                       static_cast<double>(image_norm),
                       static_cast<double>(after_norm),
                       static_cast<double>(after_norm) /
                           std::max(static_cast<double>(in_norm), 1e-30),
                       coarse_projection ? 1 : 0,
                       static_cast<double>(applied_scale));
          std::fflush(stderr);
        }
      }
    }
    const int mu_post = mg_mu_post();
    if (mu_post > 0) {
      // CUDA's post-smoothing (lattice_clover_multigrid.h:5997-6019):
      // r = in - A x after the coarse correction, then mu_post MR steps.
      if constexpr (std::is_same<Real, double>::value) {
        if (fine64_enabled_) {
          // CUDA apply_mg_prec: S*out through the c64 mirror, r = in - S x in
          // T, then mu_post MR steps in c64 (fine64_post_smooth).
          cast_field(fine.x, fine64_x_);
          fine64_dslash(fine64_v_, fine64_x_);
          const int64_t count = static_cast<int64_t>(fine.x.size());
          const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
          for (int64_t index = 0; index < count; ++index) {
            const auto i = static_cast<std::size_t>(index);
            const Complex<float> &v = fine64_v_[i];
            const Complex<Real> residual = in[i] - Complex<Real>(
                                                       static_cast<Real>(v.real()),
                                                       static_cast<Real>(v.imag()));
            fine64_r_[i] = Complex<float>(
                static_cast<float>(residual.real()),
                static_cast<float>(residual.imag()));
          }
          mr_smooth_fine64(mu_post);
          cast_field(fine64_x_, fine.x);
        } else {
          apply_level(0, fine.v, fine.x);
          const int64_t count = static_cast<int64_t>(fine.x.size());
          const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
          for (int64_t index = 0; index < count; ++index) {
            const auto i = static_cast<std::size_t>(index);
            fine.r[i] = in[i] - fine.v[i];
          }
          mr_smooth(0, mu_post);
        }
      } else {
        apply_level(0, fine.v, fine.x);
        const int64_t count = static_cast<int64_t>(fine.x.size());
        const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const auto i = static_cast<std::size_t>(index);
          fine.r[i] = in[i] - fine.v[i];
        }
        mr_smooth(0, mu_post);
      }
    }
    out = fine.x;
    fine.x = saved_solution;
  }

  // BiCGStab(2) ported from CUDA run_bicgstab_l()
  // (lattice_clover_multigrid.h:5236-5608): L=2 block recurrence with the
  // MR(2) polynomial, periodic true-residual reliable updates (every 8
  // cycles), breakdown restarts (up to 4, then fallback to FGMRES on the same
  // hierarchy; CUDA falls back to its plain BiCGStab arm), and a coarse
  // correction every num_restart_ iterations when a hierarchy is present.
  void bicgstab_l_solve(int &total_iterations, int &applications,
                        Real &residual, Real target) {
    using C = Complex<Real>;
    LegacyMgLevel<Real> &fine = levels_[0];
    const int64_t count = static_cast<int64_t>(fine.x.size());
    const int64_t chunk = omp_chunk<Real>(count);
    const int L = 2;
    const int max_iter = levels_[0].max_iter;
    std::vector<std::vector<C>> r(static_cast<std::size_t>(L + 1),
                                  std::vector<C>(count, C(0)));
    std::vector<std::vector<C>> u(static_cast<std::size_t>(L + 1),
                                  std::vector<C>(count, C(0)));
    r[0] = fine.r;
    std::vector<C> shadow = r[0];
    const Real bnorm = std::sqrt(mg_norm2(fine.rhs, distributed_));
    Real dot_scale = bnorm * bnorm;
    if (!std::isfinite(static_cast<double>(dot_scale)) ||
        dot_scale <= std::numeric_limits<Real>::min()) {
      dot_scale = Real(1);
    }
    auto near_zero = [&](const C &z) {
      const Real scale = dot_scale > std::numeric_limits<Real>::min()
                             ? dot_scale
                             : std::numeric_limits<Real>::min();
      return std::abs(z) <= Real(1e-13) * scale;
    };
    auto finite_complex = [](const C &z) {
      return std::isfinite(static_cast<double>(z.real())) &&
             std::isfinite(static_cast<double>(z.imag()));
    };
    Real rn = residual;
    total_iterations = 0;
    applications = 0;
    if (!(rn > target)) {
      return;
    }
    auto reset_basis_from_true_residual = [&]() {
      apply_level(0, fine.v, fine.x);
      for (int64_t i = 0; i < count; ++i) {
        const auto k = static_cast<std::size_t>(i);
        fine.r[k] = fine.rhs[k] - fine.v[k];
        r[0][k] = fine.r[k];
        shadow[k] = fine.r[k];
      }
      for (int i = 1; i <= L; ++i) {
        std::fill(r[static_cast<std::size_t>(i)].begin(),
                  r[static_cast<std::size_t>(i)].end(), C(0));
      }
      for (int i = 0; i <= L; ++i) {
        std::fill(u[static_cast<std::size_t>(i)].begin(),
                  u[static_cast<std::size_t>(i)].end(), C(0));
      }
      rn = std::sqrt(mg_norm2(r[0], distributed_));
    };
    C rho0(1, 0), alpha(1, 0), omega(1, 0);
    int total = 0;
    int since_correction = 0;
    bool breakdown = false;
    int consecutive_breakdowns = 0;
    const int max_breakdown_restarts = 4;
    int cycle_index = 0;
    while (total < max_iter && rn > target) {
      rho0 *= -omega;
      bool cycle_bad = !finite_complex(rho0);
      int cycle_steps = 0;
      const int block_L = std::min(L, max_iter - total);
      for (int j = 0; j < block_L && !cycle_bad; ++j) {
        cycle_steps = j + 1;
        const C rho1 =
            mg_dot(shadow, r[static_cast<std::size_t>(j)], distributed_);
        if (!finite_complex(rho1) || near_zero(rho1) || near_zero(rho0)) {
          cycle_bad = true;
          break;
        }
        const C beta = alpha * rho1 / rho0;
        if (!finite_complex(beta)) {
          cycle_bad = true;
          break;
        }
#pragma omp parallel for schedule(static, chunk)
        for (int64_t i = 0; i < count; ++i) {
          const auto k = static_cast<std::size_t>(i);
          for (int ii = 0; ii <= j; ++ii) {
            u[static_cast<std::size_t>(ii)][k] =
                r[static_cast<std::size_t>(ii)][k] -
                beta * u[static_cast<std::size_t>(ii)][k];
          }
        }
        apply_level(0, u[static_cast<std::size_t>(j + 1)],
                    u[static_cast<std::size_t>(j)]);
        const C denom =
            mg_dot(shadow, u[static_cast<std::size_t>(j + 1)], distributed_);
        if (!finite_complex(denom) || near_zero(denom)) {
          cycle_bad = true;
          break;
        }
        alpha = rho1 / denom;
        if (!finite_complex(alpha)) {
          cycle_bad = true;
          break;
        }
#pragma omp parallel for schedule(static, chunk)
        for (int64_t i = 0; i < count; ++i) {
          const auto k = static_cast<std::size_t>(i);
          fine.x[k] += alpha * u[0][k];
          for (int ii = 0; ii <= j; ++ii) {
            r[static_cast<std::size_t>(ii)][k] -=
                alpha * u[static_cast<std::size_t>(ii + 1)][k];
          }
        }
        apply_level(0, r[static_cast<std::size_t>(j + 1)],
                    r[static_cast<std::size_t>(j)]);
        rho0 = rho1;
      }
      if (!cycle_bad) {
        std::vector<C> gram(static_cast<std::size_t>(block_L * block_L),
                            C(0));
        std::vector<C> rhs_mr(static_cast<std::size_t>(block_L), C(0));
        for (int i = 0; i < block_L; ++i) {
          rhs_mr[static_cast<std::size_t>(i)] =
              mg_dot(r[static_cast<std::size_t>(i + 1)], r[0], distributed_);
          for (int j = 0; j < block_L; ++j) {
            gram[static_cast<std::size_t>(i * block_L + j)] =
                mg_dot(r[static_cast<std::size_t>(i + 1)],
                       r[static_cast<std::size_t>(j + 1)], distributed_);
          }
        }
        std::vector<C> gamma;
        if (!mg_solve_small_system<Real>(gram, rhs_mr, block_L, gamma)) {
          cycle_bad = true;
        } else if (static_cast<int>(gamma.size()) != block_L ||
                   !finite_complex(gamma[static_cast<std::size_t>(block_L - 1)])) {
          cycle_bad = true;
        } else {
          omega = gamma[static_cast<std::size_t>(block_L - 1)];
          for (int i = 0; i < block_L; ++i) {
            const C gi = gamma[static_cast<std::size_t>(i)];
            const C minus_gi(-gi.real(), -gi.imag());
#pragma omp parallel for schedule(static, chunk)
            for (int64_t kk = 0; kk < count; ++kk) {
              const auto k = static_cast<std::size_t>(kk);
              fine.x[k] += gi * r[static_cast<std::size_t>(i)][k];
              r[0][k] += minus_gi * r[static_cast<std::size_t>(i + 1)][k];
              u[0][k] += minus_gi * u[static_cast<std::size_t>(i + 1)][k];
            }
          }
          fine.r = r[0];
          rn = std::sqrt(mg_norm2(r[0], distributed_));
          total += block_L;
          since_correction += block_L;
          if (!std::isfinite(static_cast<double>(rn))) {
            cycle_bad = true;
          }
        }
      }
      if (cycle_bad) {
        ++consecutive_breakdowns;
        const int consumed = cycle_steps > 0 ? cycle_steps : 1;
        total += consumed;
        reset_basis_from_true_residual();
        if (!std::isfinite(static_cast<double>(rn))) {
          breakdown = true;
          break;
        }
        if (rn <= target) {
          break;
        }
        if (consecutive_breakdowns >= max_breakdown_restarts) {
          breakdown = true;
          break;
        }
        ++cycle_index;
        continue;
      }
      consecutive_breakdowns = 0;
      if (num_levels_ > 1 && num_restart_ > 0 &&
          since_correction >= num_restart_ && rn > target) {
        LegacyMgLevel<Real> &child = levels_[1];
        restrict(0, child.rhs, fine.r);
        std::vector<C> correction_vec(child.x.size(), C(0));
        cycle(1, child.rhs, correction_vec, cycle_kind_);
        prolong(0, fine.correction, correction_vec);
        for (int64_t i = 0; i < count; ++i) {
          fine.x[static_cast<std::size_t>(i)] +=
              fine.correction[static_cast<std::size_t>(i)];
        }
        apply_level(0, fine.v, fine.x);
        for (int64_t i = 0; i < count; ++i) {
          const auto k = static_cast<std::size_t>(i);
          fine.r[k] = fine.rhs[k] - fine.v[k];
          r[0][k] = fine.r[k];
          shadow[k] = fine.r[k];
        }
        for (int i = 1; i <= L; ++i) {
          std::fill(r[static_cast<std::size_t>(i)].begin(),
                    r[static_cast<std::size_t>(i)].end(), C(0));
        }
        for (int i = 0; i <= L; ++i) {
          std::fill(u[static_cast<std::size_t>(i)].begin(),
                    u[static_cast<std::size_t>(i)].end(), C(0));
        }
        rn = std::sqrt(mg_norm2(r[0], distributed_));
        ++applications;
        since_correction = 0;
        rho0 = C(1, 0);
        alpha = C(1, 0);
        omega = C(1, 0);
      }
      if ((cycle_index + 1) % 8 == 0 && total < max_iter && rn > target) {
        reset_basis_from_true_residual();
        rho0 = C(1, 0);
        alpha = C(1, 0);
        omega = C(1, 0);
      }
      ++cycle_index;
    }
    fine.r = r[0];
    level_iterations_[0] += static_cast<long long>(total);
    if (breakdown) {
      if (params_[kVerbose] != 0) {
        std::fprintf(stdout,
                     "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                     "BiCGStabL(2) breakdown; falling back to FGMRES\n");
      }
      int fgmres_iterations = 0;
      Real fgmres_residual = rn;
      // The true residual at the current x was just refreshed by
      // reset_basis_from_true_residual() before the breakdown test.
      fgmres_solve(fgmres_iterations, applications, fgmres_residual, target);
      total_iterations = total + fgmres_iterations;
      residual = fgmres_residual;
      return;
    }
    total_iterations = total;
    residual = rn;
    if (params_[kVerbose] != 0) {
      std::fprintf(stdout,
                   "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                   "BiCGStabL(2) iterations=%d residual=%g target=%g\n",
                   total, static_cast<double>(residual),
                   static_cast<double>(target));
    }
  }

  // Right-preconditioned FGMRES(m), structured after
  // cpp/cuda/qcu/include/lattice_clover_multigrid.h:5755-5900.
  void fgmres_solve(int &total_iterations, int &applications, Real &residual,
                    Real target) {
    using C = Complex<Real>;
    LegacyMgLevel<Real> &fine = levels_[0];
    const int m = 10;  // CUDA hardcodes 10 (lattice_clover_multigrid.h:5749)
    const int64_t count = static_cast<int64_t>(fine.x.size());
    const int64_t chunk = omp_chunk<Real>(count);
    std::vector<std::vector<C>> V(
        static_cast<std::size_t>(m + 1), std::vector<C>(static_cast<std::size_t>(count), C(0)));
    std::vector<std::vector<C>> Z(
        static_cast<std::size_t>(m), std::vector<C>(static_cast<std::size_t>(count), C(0)));
    std::vector<C> image(static_cast<std::size_t>(count), C(0));
    std::vector<C> hessenberg(static_cast<std::size_t>((m + 1) * m), C(0));
    std::vector<C> cosine(static_cast<std::size_t>(m), C(0));
    std::vector<C> sine(static_cast<std::size_t>(m), C(0));
    std::vector<C> givens(static_cast<std::size_t>(m + 1), C(0));
    std::vector<C> y(static_cast<std::size_t>(m), C(0));
    const auto hindex = [m](int row, int column) {
      return static_cast<std::size_t>(row * m + column);
    };

    // CUDA's preconditioner gate (:5767-5772): a six-step window, geometric mean
    // of the residual ratios, and two consecutive windows at or above 0.9 turn
    // the preconditioner off for the rest of the solve so a weak coarse space
    // stops burning cycles.  Z[j] = V[j] is exactly its "no preconditioner"
    // branch.
    // The window is CUDA's: six samples, and the statistic is the geometric mean of
    // the FIVE ratios between them, i.e. (r_6/r_1)^(1/6) anchored on the first
    // sample.  Dividing six ratios by six instead - which this did at first -
    // measures (r_6/r_0)^(1/6) and, at the same 0.9 threshold, tolerates a per-step
    // contraction of 0.900 instead of CUDA's 0.9^(6/5) = 0.8812.  Both are
    // permanent latches that change the whole Krylov basis, so a 2% difference in
    // where they fire is a real behavioural difference, not a rounding one.
    // The window state deliberately spans restarts, as CUDA's does.
    // Both constants live in kupl/mg_arithmetic.hpp so tests/test_mg_arithmetic.cpp
    // can pin where the latch fires; see there for why 0.9 is the per-window value
    // and 0.8812 the per-step equivalent.
    const int gate_window = kMgGateWindow;
    const Real gate_threshold = Real(kMgGateThreshold);
    int gate_count = 0;
    int gate_failures = 0;
    Real gate_anchor_log = Real(0);
    bool precondition = num_levels_ > 1;
    // CUDA's switch is PYQCU_MG_GATE=0 (lattice_clover_multigrid.h:7169-7175).
    // KUPL's older spelling PYQCU_MG_GATE_OFF=1 is still honoured so existing
    // ablation scripts keep working; both disable the latch identically.
    static const bool gate_enabled = []() {
      const char *value = std::getenv("PYQCU_MG_GATE");
      if (value != nullptr && std::atoi(value) == 0) {
        return false;
      }
      const char *off = std::getenv("PYQCU_MG_GATE_OFF");
      if (off != nullptr && std::atoi(off) != 0) {
        return false;
      }
      return true;
    }();

    total_iterations = 0;
    applications = 0;
    const int restarts = (levels_[0].max_iter + m - 1) / m;
    for (int restart = 0; restart < restarts; ++restart) {
      if (restart > 0) {
        residual = true_residual(0);
      }
      if (!std::isfinite(static_cast<double>(residual)) || residual <= target) {
        break;
      }
      const Real beta = residual;
      if (!(beta > Real(0))) {
        break;
      }
      const Real inverse_beta = Real(1) / beta;
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        V[0][static_cast<std::size_t>(index)] =
            fine.r[static_cast<std::size_t>(index)] * inverse_beta;
      }
      std::fill(hessenberg.begin(), hessenberg.end(), C(0));
      std::fill(givens.begin(), givens.end(), C(0));
      givens[0] = C(beta, 0);
      int used = 0;
      for (int j = 0; j < m; ++j) {
        if (precondition) {
          apply_mg_preconditioner(Z[static_cast<std::size_t>(j)],
                                  V[static_cast<std::size_t>(j)]);
          ++applications;
        } else {
          Z[static_cast<std::size_t>(j)] = V[static_cast<std::size_t>(j)];
        }
        apply_level(0, image, Z[static_cast<std::size_t>(j)]);
        std::vector<C> projections;
        mg_dot_many(V, image, j + 1, distributed_, projections);
        for (int i = 0; i <= j; ++i) {
          hessenberg[hindex(i, j)] = projections[static_cast<std::size_t>(i)];
        }
        // Fuse the j+1 modified-Gram-Schmidt updates into one image pass.
        // Subtracting V[0..j] in ascending order per element is identical to
        // the per-basis loops, while avoiding j+1 read/write sweeps of the
        // 10 MB image vector.
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const auto k = static_cast<std::size_t>(index);
          C value = image[k];
          for (int i = 0; i <= j; ++i) {
            value -= projections[static_cast<std::size_t>(i)] *
                     V[static_cast<std::size_t>(i)][k];
          }
          image[k] = value;
        }
        const Real next = std::sqrt(mg_norm2(image, distributed_));
        hessenberg[hindex(j + 1, j)] = C(next, 0);
        // First-restart probe: if the preconditioned directions are nearly
        // parallel the Hessenberg collapses, y explodes and x walks away from the
        // solution while the Givens estimate still looks converged.  Print the
        // norm of z_j, the new Arnoldi length and the overlap with z_0 so that
        // "degenerate basis" can be confirmed or excluded from the data.
        if (restart == 0 && j < 3) {
          // The three reductions run on EVERY rank and only the print is guarded:
          // mg_norm2/mg_dot are MPI_Allreduce, so a rank-subset guard on the call
          // deadlocks every multi-rank run.  That is the same defect this file
          // already records for the old diagnose_correction (jobs 2247200 and
          // 2247255 hung right after the banner); it hung this probe too.
          const Real z_norm = std::sqrt(mg_norm2(Z[static_cast<std::size_t>(j)],
                                                 distributed_));
          const C z0_dot =
              mg_dot(Z[0], Z[static_cast<std::size_t>(j)], distributed_);
          const Real z0_norm = std::sqrt(mg_norm2(Z[0], distributed_));
          if (params_[kNodeRank] == 0) {
            std::fprintf(stderr,
                         "PYQCU::KUPL::MG_FGMRES_BASIS:\n "
                         "j=%d z_norm=%g next=%g h_diag=(%g,%g) "
                         "overlap_z0=%g\n",
                         j, static_cast<double>(z_norm),
                         static_cast<double>(next),
                         static_cast<double>(
                             hessenberg[hindex(j, j)].real()),
                         static_cast<double>(
                             hessenberg[hindex(j, j)].imag()),
                         static_cast<double>(z0_norm > Real(0)
                                                 ? std::abs(z0_dot) /
                                                       (z0_norm * z_norm)
                                                 : Real(0)));
            std::fflush(stderr);
          }
        }
        used = j + 1;
        if (next > Real(0)) {
          const Real inverse = Real(1) / next;
#pragma omp parallel for schedule(static, chunk)
          for (int64_t index = 0; index < count; ++index) {
            const auto k = static_cast<std::size_t>(index);
            V[static_cast<std::size_t>(j + 1)][k] = image[k] * inverse;
          }
        }
        for (int i = 0; i < j; ++i) {
          const C a = hessenberg[hindex(i, j)];
          const C b = hessenberg[hindex(i + 1, j)];
          hessenberg[hindex(i, j)] = cosine[static_cast<std::size_t>(i)] * a +
                                     sine[static_cast<std::size_t>(i)] * b;
          hessenberg[hindex(i + 1, j)] =
              -std::conj(sine[static_cast<std::size_t>(i)]) * a +
              cosine[static_cast<std::size_t>(i)] * b;
        }
        const C a = hessenberg[hindex(j, j)];
        const C b = hessenberg[hindex(j + 1, j)];
        const Real radius = std::sqrt(std::norm(a) + std::norm(b));
        if (!(radius > Real(0))) {
          break;
        }
        // The rotation [[c, s], [-conj(s), c]] is unitary only when c is REAL.
        // With c = conj(a)/radius the second row does not annihilate b -
        // -conj(s)a + c b = b(conj(a) - a)/radius - it only looked annihilated
        // because the next line overwrites that entry with 0.  CUDA gets this
        // right (lattice_clover_multigrid.h:5862-5866): c = |a|/radius is real,
        // s = (a/|a|)conj(b)/radius, and the diagonal keeps r*a/|a|.  The error
        // here scaled with Im(a); h_jj measured (1.0155, -0.0001), i.e. almost
        // real, which is why the solve still converged to 4e-5 and why this was
        // invisible in the results while remaining wrong for a complex diagonal.
        // The construction itself lives in kupl/mg_arithmetic.hpp so that
        // tests/test_mg_arithmetic.cpp can assert its unitarity; see the comment
        // above for why no residual comparison can see this defect.
        MgGivensRotation<Real> rotation;
        mg_givens_rotation(a, b, rotation);
        cosine[static_cast<std::size_t>(j)] = C(rotation.cosine, 0);
        sine[static_cast<std::size_t>(j)] = rotation.sine;
        hessenberg[hindex(j, j)] = rotation.diagonal;
        hessenberg[hindex(j + 1, j)] = C(0, 0);
        const C g0 = givens[static_cast<std::size_t>(j)];
        const C g1 = givens[static_cast<std::size_t>(j + 1)];
        givens[static_cast<std::size_t>(j)] =
            cosine[static_cast<std::size_t>(j)] * g0 +
            sine[static_cast<std::size_t>(j)] * g1;
        givens[static_cast<std::size_t>(j + 1)] =
            -std::conj(sine[static_cast<std::size_t>(j)]) * g0 +
            cosine[static_cast<std::size_t>(j)] * g1;
        ++total_iterations;
        const Real estimate = std::abs(givens[static_cast<std::size_t>(j + 1)]);
        {
          // CUDA's gate (:7285-7301): every Arnoldi step samples the floored
          // residual estimate max(estimate, 1e-30); six samples form a window
          // whose statistic is (r_6/r_1)^(1/6).  The window is evaluated even
          // after the latch fired and even when PYQCU_MG_GATE=0 (CUDA keeps
          // counting there and resets g_fail on every window).
          const Real residual_floor =
              estimate > Real(1e-30) ? estimate : Real(1e-30);
          const Real log_estimate = std::log(residual_floor);
          if (gate_count == 0) {
            // first sample of a window: it is the anchor, not a ratio
            gate_anchor_log = log_estimate;
            gate_count = 1;
          } else {
            ++gate_count;
            if (gate_count >= gate_window) {
              // (r_6/r_1)^(1/6): five ratios, divided by the window length,
              // exactly as CUDA's gfac at lattice_clover_multigrid.h:5886.
              const Real mean = mg_contraction_mean(
                  residual_floor, std::exp(gate_anchor_log), gate_window);
              gate_count = 0;
              if (gate_enabled && mean >= gate_threshold) {
                ++gate_failures;
                if (gate_failures >= 2 && precondition) {
                  precondition = false;
                  if (params_[kVerbose] != 0) {
                    std::fprintf(stdout,
                                 "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                                 "FGMRES-GATE: preconditioner disabled at "
                                 "iteration %d (window mean %g)\n",
                                 total_iterations, static_cast<double>(mean));
                  }
                }
              } else {
                gate_failures = 0;
              }
            }
          }
        }
        if (estimate <= target) {
          break;
        }
      }
      if (used <= 0) {
        break;
      }
      // Back substitution on the triangular factor, then x += Z y.
      std::fill(y.begin(), y.end(), C(0));
      for (int i = used - 1; i >= 0; --i) {
        C sum = givens[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < used; ++k) {
          sum -= hessenberg[hindex(i, k)] * y[static_cast<std::size_t>(k)];
        }
        const C diagonal = hessenberg[hindex(i, i)];
        // 1e-30, not numeric_limits<Real>::min(): the latter is ~2e-308, so a
        // tiny-but-representable pivot would still divide and y could overflow.
        // CUDA floors the same quantity at 1e-30 (:5880 for its window factor).
        y[static_cast<std::size_t>(i)] = mg_guarded_divide(sum, diagonal);
      }
      for (int i = 0; i < used; ++i) {
        const C coefficient = y[static_cast<std::size_t>(i)];
        if (std::abs(coefficient) == Real(0)) {
          continue;
        }
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const auto k = static_cast<std::size_t>(index);
          fine.x[k] += coefficient * Z[static_cast<std::size_t>(i)][k];
        }
      }
      // Unconditional, rank 0 only: when FGMRES misses its target the sequence of
      // restart residuals is the only thing that separates "stagnating", "slowly
      // converging" and "diverging", and a diagnostic behind kVerbose is exactly
      // the kind that is absent when it is needed.
      if (params_[kNodeRank] == 0) {
        std::fprintf(stderr,
                     "PYQCU::KUPL::MG_FGMRES_TRACE:\n "
                     "restart=%d iterations=%d before=%g estimate=%g "
                     "applications=%d preconditioner=%d\n",
                     restart, total_iterations, static_cast<double>(beta),
                     static_cast<double>(std::abs(
                         givens[static_cast<std::size_t>(used)])),
                     applications, precondition ? 1 : 0);
        std::fflush(stderr);
      }
    }
    residual = true_residual(0);
    // The fine level's count belongs to this solver: FGMRES does not go through
    // bicgstab_chunk(0, ...), so without this the row would report level0=0 while
    // level1/level2 showed real work - the most misleading possible output.
    level_iterations_[0] += static_cast<long long>(total_iterations);
    if (params_[kVerbose] != 0) {
      std::fprintf(stdout,
                   "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                   "fgmres final iterations=%d residual=%g target=%g "
                   "applications=%d preconditioner=%d solver_mode=%d\n",
                   total_iterations, static_cast<double>(residual),
                   static_cast<double>(target), applications,
                   precondition ? 1 : 0, solver_mode_);
    }
  }

  // ---------------------------------------------------------------------
  // Communication-avoiding block GCR, ported from CUDA's run_ca_gcr()
  // (cpp/cuda/qcu/include/lattice_clover_multigrid.h:5870-6124).
  //
  // One outer iteration is one BLOCK:
  //   1. build a power basis of the current residual, raw[j+1] = A raw[j];
  //   2. two-pass MGS on raw[] alone (that basis seeds the block);
  //   3. z_j = M^-1 raw_j, image_j = A z_j;
  //   4. a second MGS pass orthogonalizes image[] AND applies the SAME
  //      coefficients to z[] - this is the GCR invariant: each image stays the
  //      image of its own correction, so the small Gram solve is a genuine
  //      block update and not an unpreconditioned power iteration;
  //   5. solve the q x q Gram system and update x += sum alpha_j z_j;
  //   6. recompute the TRUE residual once per block.
  //
  // Cost, measured on CUDA at block_dim = 4: 4 fine dslash for the power basis,
  // 4 for A*Z, and 4 hierarchy applications - 8 dslash per outer iteration
  // against BiCGStab's 2. It buys the smallest iteration count of the three
  // arms (82 -> 19 fine-only -> MG in the 2x3 ablation), but on CUDA one
  // iteration also cost 121 ms against BiCGStab's 0.58 ms, so the iteration
  // count must never be quoted without that per-iteration cost. block_dim stays
  // a compile-time constant for the same reason it is hard-coded on CUDA: the
  // block update and the Gram solve are sized by it.
  //
  // Differences from the CUDA implementation, all forced by this backend:
  //   * the reductions go through mg_dot_many(), one collective per MGS stage
  //     instead of one blocking reduction per coefficient pair;
  //   * there is no mixed-precision branch (KUPL requires homogeneous c64/c128);
  //   * a breakdown falls back to FGMRES on the same hierarchy instead of
  //     re-entering another run_* method on device buffers.
  void ca_gcr_solve(int &total_iterations, int &applications, Real &residual,
                    Real target) {
    using C = Complex<Real>;
    LegacyMgLevel<Real> &fine = levels_[0];
    const int block_dim = kMgCaGcrBlockDim;
    const int64_t count = static_cast<int64_t>(fine.x.size());
    const int64_t chunk = omp_chunk<Real>(count);
    const C zero(0);

    // block_dim + 1 power-basis buffers, block_dim images, corrections and one
    // work vector. Sized once; the vectors live for the whole solve.
    std::vector<std::vector<C>> raw(
        static_cast<std::size_t>(block_dim + 1),
        std::vector<C>(static_cast<std::size_t>(count), zero));
    std::vector<std::vector<C>> image(
        static_cast<std::size_t>(block_dim),
        std::vector<C>(static_cast<std::size_t>(count), zero));
    std::vector<std::vector<C>> correction(
        static_cast<std::size_t>(block_dim),
        std::vector<C>(static_cast<std::size_t>(count), zero));
    std::vector<C> work(static_cast<std::size_t>(count), zero);

    total_iterations = 0;
    applications = 0;
    const Real bnorm = std::sqrt(mg_norm2(fine.rhs, distributed_));
    if (!std::isfinite(static_cast<double>(bnorm)) || bnorm <= Real(1e-30)) {
      residual = true_residual(0);
      level_iterations_[0] += 0;
      return;
    }
    residual = std::sqrt(mg_norm2(fine.r, distributed_));
    bool fallback = false;
    while (total_iterations < levels_[0].max_iter &&
           std::isfinite(static_cast<double>(residual)) &&
           residual > target &&
           residual / bnorm >= levels_[0].tolerance) {
      const int remaining = levels_[0].max_iter - total_iterations;
      const int m = block_dim < remaining ? block_dim : remaining;
      // Snapshot the block's right-hand side BEFORE any preconditioner call.
      // apply_mg_preconditioner() borrows levels_[0].r as its own residual
      // (fine.r = in, then MR smoothing), so reading fine.r after step 3
      // yields the tail of the last smoothing step, not the block residual -
      // which makes every Gram right-hand side wrong and leaves the true
      // residual constant across blocks. FGMRES never hits this because it
      // only reads fine.r once, at the top of a restart.
      const std::vector<C> block_residual = fine.r;
      // 1. Power basis. Generate it BEFORE any MGS changes a vector in the
      // block: raw[0] = r, raw[j+1] = A raw[j].
      std::copy(block_residual.begin(), block_residual.end(), raw[0].begin());
      for (int j = 0; j < m; ++j) {
        apply_level(0, image[static_cast<std::size_t>(j)],
                    raw[static_cast<std::size_t>(j)]);
        if (j + 1 < m) {
          raw[static_cast<std::size_t>(j + 1)] =
              image[static_cast<std::size_t>(j)];
        }
      }

      // 2. First MGS pass in residual space. image[j] is deliberately NOT
      // updated here - before preconditioning it is A raw_j, while the vector
      // that becomes the correction is M^-1 raw_j.
      int k = 0;
      for (int j = 0; j < m; ++j) {
        if (k > 0) {
          // One collective for all k projections onto the accepted basis.
          std::vector<C> projections;
          mg_dot_many(raw, raw[static_cast<std::size_t>(j)], k, distributed_,
                      projections);
          for (int i = 0; i < k; ++i) {
            const C h = projections[static_cast<std::size_t>(i)];
            if (!std::isfinite(static_cast<double>(h.real())) ||
                !std::isfinite(static_cast<double>(h.imag()))) {
              fallback = true;
              break;
            }
            const C negated(-h.real(), -h.imag());
#pragma omp parallel for schedule(static, chunk)
            for (int64_t index = 0; index < count; ++index) {
              raw[static_cast<std::size_t>(j)]
                  [static_cast<std::size_t>(index)] +=
                  negated * raw[static_cast<std::size_t>(i)]
                              [static_cast<std::size_t>(index)];
            }
          }
          if (fallback) {
            break;
          }
        }
        const Real qnorm =
            std::sqrt(mg_norm2(raw[static_cast<std::size_t>(j)], distributed_));
        if (!std::isfinite(static_cast<double>(qnorm)) ||
            qnorm <= Real(1e-12) * bnorm) {
          // A direction at the noise floor adds nothing; stop growing the block
          // rather than normalizing round-off. CUDA does the same.
          break;
        }
        const Real inverse_q = Real(1) / qnorm;
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const auto i = static_cast<std::size_t>(index);
          raw[static_cast<std::size_t>(j)][i] *= inverse_q;
          image[static_cast<std::size_t>(j)][i] *= inverse_q;
        }
        // Reorthogonalize the normalized direction and carry the same
        // coefficients into its image.
        if (k > 0) {
          std::vector<C> projections;
          mg_dot_many(raw, raw[static_cast<std::size_t>(j)], k, distributed_,
                      projections);
          for (int i = 0; i < k; ++i) {
            const C h = projections[static_cast<std::size_t>(i)];
            if (!std::isfinite(static_cast<double>(h.real())) ||
                !std::isfinite(static_cast<double>(h.imag()))) {
              fallback = true;
              break;
            }
            const C negated(-h.real(), -h.imag());
#pragma omp parallel for schedule(static, chunk)
            for (int64_t index = 0; index < count; ++index) {
              const auto idx = static_cast<std::size_t>(index);
              raw[static_cast<std::size_t>(j)][idx] +=
                  negated * raw[static_cast<std::size_t>(i)][idx];
              image[static_cast<std::size_t>(j)][idx] +=
                  negated * image[static_cast<std::size_t>(i)][idx];
            }
          }
          if (fallback) {
            break;
          }
        }
        ++k;
      }
      if (fallback) {
        break;
      }
      if (k == 0) {
        // The residual power block has no usable direction. Treat it as a
        // numerical breakdown, not as a converged solve.
        fallback = true;
        break;
      }

      // 3. Right-precondition every stable direction, then image = A z.
      for (int j = 0; j < k; ++j) {
        apply_mg_preconditioner(correction[static_cast<std::size_t>(j)],
                                raw[static_cast<std::size_t>(j)]);
        ++applications;
        apply_level(0, image[static_cast<std::size_t>(j)],
                    correction[static_cast<std::size_t>(j)]);
      }

      // 4. Second MGS pass: orthogonalize A z and apply the SAME coefficients to
      // z. This is what keeps image_j = A z_j for every j.
      //
      // The projections are taken against the ALREADY ACCEPTED directions
      // image[0..q), so the batch has to grow with q; mg_dot_many takes the
      // whole prefix and returns one value per entry, which is why the loop
      // below asks for q of them and indexes [0, q).
      int q = 0;
      for (int j = 0; j < k; ++j) {
        if (q > 0) {
          std::vector<C> projections;
          mg_dot_many(image, image[static_cast<std::size_t>(j)], q, distributed_,
                      projections);
          for (int i = 0; i < q; ++i) {
            const C h = projections[static_cast<std::size_t>(i)];
            if (!std::isfinite(static_cast<double>(h.real())) ||
                !std::isfinite(static_cast<double>(h.imag()))) {
              fallback = true;
              break;
            }
            const C negated(-h.real(), -h.imag());
#pragma omp parallel for schedule(static, chunk)
            for (int64_t index = 0; index < count; ++index) {
              const auto idx = static_cast<std::size_t>(index);
              image[static_cast<std::size_t>(j)][idx] +=
                  negated * image[static_cast<std::size_t>(i)][idx];
              correction[static_cast<std::size_t>(j)][idx] +=
                  negated * correction[static_cast<std::size_t>(i)][idx];
            }
          }
          if (fallback) {
            break;
          }
        }
        const Real qnorm =
            std::sqrt(mg_norm2(image[static_cast<std::size_t>(j)], distributed_));
        if (!std::isfinite(static_cast<double>(qnorm))) {
          fallback = true;
          break;
        }
        if (qnorm <= Real(1e-12) * bnorm) {
          break;
        }
        const Real inverse_q = Real(1) / qnorm;
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const auto i = static_cast<std::size_t>(index);
          image[static_cast<std::size_t>(j)][i] *= inverse_q;
          correction[static_cast<std::size_t>(j)][i] *= inverse_q;
        }
        ++q;
      }
      if (fallback) {
        break;
      }
      if (q == 0) {
        fallback = true;
        break;
      }

      // 5. Gram solve on the (already orthonormal) image block. rhs_i = <Az_i, r>.
      // One batched reduction for the whole right-hand side, then the dense q x q
      // solve. A singular block shrinks by one direction and retries: the
      // smallest directions are the ones most likely to be numerically
      // dependent, and dropping them leaves a valid smaller GCR update.
      std::vector<C> rhs_values;
      // The Gram right-hand side is <A z_i, r> against the residual this block
      // started from, not against whatever levels_[0].r holds now (see the
      // snapshot at the top of the loop).
      mg_dot_many(image, block_residual, q, distributed_, rhs_values);
      std::vector<C> gram(static_cast<std::size_t>(q * q), zero);
      // Row i of the Gram matrix is <image_i, image_j> for every j, i.e. one
      // batched reduction per row instead of q^2 blocking ones. The images are
      // orthonormal to working precision, so this is close to the identity; it
      // is computed rather than assumed because the second MGS pass above only
      // guarantees orthogonality up to round-off and the pivot guard needs the
      // real numbers.
      for (int i = 0; i < q; ++i) {
        std::vector<C> row;
        mg_dot_many(image, image[static_cast<std::size_t>(i)], q, distributed_,
                    row);
        for (int j = 0; j < q; ++j) {
          // mg_dot_many conjugates its LEFT argument, so passing `image` as
          // lefts and image[i] as the right operand returns entry j =
          // <image_j, image_i>. The Gram matrix this solve needs is
          // G[i][j] = <image_i, image_j>, hence the conjugate. (mg_dot's own
          // comment records the same trap: the reversed orientation makes the
          // least-squares update wrong while still producing plausible
          // numbers.)
          gram[static_cast<std::size_t>(i * q + j)] =
              std::conj(row[static_cast<std::size_t>(j)]);
        }
      }
      std::vector<C> alpha;
      int solve_k = q;
      bool solved = false;
      while (solve_k > 0) {
        std::vector<C> submatrix(static_cast<std::size_t>(solve_k * solve_k));
        std::vector<C> subrhs(static_cast<std::size_t>(solve_k));
        for (int i = 0; i < solve_k; ++i) {
          subrhs[static_cast<std::size_t>(i)] =
              rhs_values[static_cast<std::size_t>(i)];
          for (int j = 0; j < solve_k; ++j) {
            submatrix[static_cast<std::size_t>(i * solve_k + j)] =
                gram[static_cast<std::size_t>(i * q + j)];
          }
        }
        if (mg_solve_small_system(submatrix, subrhs, solve_k, alpha)) {
          solved = true;
          break;
        }
        --solve_k;
      }
      if (!solved) {
        fallback = true;
        break;
      }

      // 6. Update x and recompute the TRUE residual once for the block.
      for (int i = 0; i < solve_k; ++i) {
        const C coefficient = alpha[static_cast<std::size_t>(i)];
        if (std::abs(coefficient) == Real(0)) {
          continue;
        }
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          fine.x[static_cast<std::size_t>(index)] +=
              coefficient *
              correction[static_cast<std::size_t>(i)]
                        [static_cast<std::size_t>(index)];
        }
      }
      residual = true_residual(0);
      // Count the block's actual Krylov steps, not the requested block size:
      // when the basis collapsed at q < m the block did q < m dslash-pairs of
      // work. CUDA reports `total` as multiples of block_dim; reporting the real
      // count here is the same rule this file already applies to
      // bicgstab_chunk ("record the iterations actually performed").
      total_iterations += solve_k;
      if (!std::isfinite(static_cast<double>(residual))) {
        fallback = true;
        break;
      }
      if (params_[kNodeRank] == 0 && params_[kVerbose] != 0) {
        std::fprintf(stdout,
                     "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                     "ca-gcr block=%d q=%d residual=%g target=%g\n",
                     total_iterations / (block_dim > 0 ? block_dim : 1),
                     solve_k, static_cast<double>(residual),
                     static_cast<double>(target));
      }
    }

    if (fallback) {
      // A collapsed block is a numerical event, not a reason to return a
      // contaminated solution: restart the solve on the already validated
      // FGMRES path with the SAME hierarchy and the current x as the initial
      // guess. CUDA clears its convergence history and calls run_fgmres() from a
      // zeroed x; here x is not zeroed, so the remaining work is correct.
      if (params_[kNodeRank] == 0 && params_[kVerbose] != 0) {
        std::fprintf(stdout,
                     "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                     "ca-gcr block breakdown; falling back to FGMRES\n");
      }
      int fgmres_iterations = 0;
      int fgmres_applications = 0;
      fgmres_solve(fgmres_iterations, fgmres_applications, residual, target);
      total_iterations += fgmres_iterations;
      applications += fgmres_applications;
      return;
    }

    level_iterations_[0] += static_cast<long long>(total_iterations);
    if (params_[kVerbose] != 0) {
      std::fprintf(stdout,
                   "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                   "ca-gcr final iterations=%d residual=%g target=%g "
                   "applications=%d block_dim=%d solver_mode=%d\n",
                   total_iterations, static_cast<double>(residual),
                   static_cast<double>(target), applications, block_dim,
                   solver_mode_);
    }
  }

  // Build the block-Jacobi inverse M^-1 of the coarse sitting block when
  // PYQCU_MG_COARSE_JACOBI=1 (CUDA ensure_coarse_jacobi, lattice_clover_
  // multigrid.h:913-943).  The inverse is built once per level and kept for
  // the lifetime of the solver; the default (env unset/0) does no work and
  // keeps the unpreconditioned coarse BiCGStab.  Each site's E x E block is
  // inverted by Gauss-Jordan with partial pivoting exactly like CUDA's
  // mg_coarse_sit_inverse kernel (same L1 pivot metric, same 1e-13 singular
  // fallback to the identity row).
  void ensure_coarse_jacobi(int level) {
    if (!coarse_jacobi_ || level <= 0 || level >= num_levels_) {
      return;
    }
    LegacyMgLevel<Real> &state = levels_[level];
    if (!state.sit_inv.empty() || state.sitting == nullptr) {
      return;
    }
    const int E = state.E;
    const int64_t volume = mg_volume(state.dims);
    const int64_t elements = static_cast<int64_t>(E) * E * volume;
    state.sit_inv.assign(static_cast<std::size_t>(elements), Complex<Real>(0));
    state.jacobi_z.assign(static_cast<std::size_t>(E) * volume,
                          Complex<Real>(0));
    const int width = 2 * E;
    std::vector<std::vector<Complex<Real>>> workspace(
        static_cast<std::size_t>(std::max(1, omp_get_max_threads())));
    for (auto &buffer : workspace) {
      buffer.resize(static_cast<std::size_t>(E) * width);
    }
    const int64_t chunk = omp_chunk<Real>(volume);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t site = 0; site < volume; ++site) {
      std::vector<Complex<Real>> &a =
          workspace[static_cast<std::size_t>(omp_get_thread_num())];
      for (int row = 0; row < E; ++row) {
        for (int column = 0; column < width; ++column) {
          a[static_cast<std::size_t>(row * width + column)] =
              column < E
                  ? state.sitting[(static_cast<int64_t>(row) * E + column) *
                                      volume +
                                  site]
                  : Complex<Real>(column - E == row ? Real(1) : Real(0),
                                  Real(0));
        }
      }
      for (int column = 0; column < E; ++column) {
        int pivot_row = column;
        Real pivot_value = Real(-1);
        for (int row = column; row < E; ++row) {
          const Complex<Real> &entry =
              a[static_cast<std::size_t>(row * width + column)];
          const Real magnitude =
              std::fabs(static_cast<double>(entry.real())) +
              std::fabs(static_cast<double>(entry.imag()));
          if (magnitude > pivot_value) {
            pivot_value = magnitude;
            pivot_row = row;
          }
        }
        if (pivot_row != column) {
          for (int j = 0; j < width; ++j) {
            std::swap(a[static_cast<std::size_t>(column * width + j)],
                      a[static_cast<std::size_t>(pivot_row * width + j)]);
          }
        }
        Complex<Real> pivot =
            a[static_cast<std::size_t>(column * width + column)];
        const Real pivot_mag =
            std::fabs(static_cast<double>(pivot.real())) +
            std::fabs(static_cast<double>(pivot.imag()));
        if (!std::isfinite(static_cast<double>(pivot_mag)) ||
            pivot_mag < Real(1e-13)) {
          // Singular block: identity fallback, matching CUDA's kernel.
          for (int j = 0; j < width; ++j) {
            a[static_cast<std::size_t>(column * width + j)] =
                Complex<Real>(0);
          }
          a[static_cast<std::size_t>(column * width + column)] =
              Complex<Real>(1, 0);
          pivot = Complex<Real>(1, 0);
        }
        const Complex<Real> inverse_pivot =
            Complex<Real>(1, 0) / pivot;
        for (int j = 0; j < width; ++j) {
          a[static_cast<std::size_t>(column * width + j)] *= inverse_pivot;
        }
        for (int row = 0; row < E; ++row) {
          if (row == column) {
            continue;
          }
          const Complex<Real> factor =
              a[static_cast<std::size_t>(row * width + column)];
          if (factor.real() == Real(0) && factor.imag() == Real(0)) {
            continue;
          }
          for (int j = 0; j < width; ++j) {
            a[static_cast<std::size_t>(row * width + j)] -=
                factor * a[static_cast<std::size_t>(column * width + j)];
          }
        }
      }
      for (int row = 0; row < E; ++row) {
        for (int column = 0; column < E; ++column) {
          state.sit_inv[(static_cast<int64_t>(row) * E + column) * volume +
                        site] =
              a[static_cast<std::size_t>(row * width + E + column)];
        }
      }
    }
  }

  void apply_coarse_jacobi(LegacyMgLevel<Real> &state,
                           std::vector<Complex<Real>> &z,
                           const std::vector<Complex<Real>> &r) {
    const int E = state.E;
    const int64_t volume = mg_volume(state.dims);
    const int64_t count = static_cast<int64_t>(E) * volume;
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      const int out = static_cast<int>(index / volume);
      const int64_t site = index % volume;
      Complex<Real> sum(0);
      for (int in = 0; in < E; ++in) {
        sum += state.sit_inv[(static_cast<int64_t>(out) * E + in) * volume +
                             site] *
               r[static_cast<std::size_t>(static_cast<int64_t>(in) * volume +
                                          site)];
      }
      z[static_cast<std::size_t>(index)] = sum;
    }
  }

  bool bicgstab_chunk(int level, int iterations, bool force_convergence,
                      bool check_target = true,
                      bool explosion_guard = false,
                      Real guard_reference_override = Real(0)) {
    using C = Complex<Real>;
    LegacyMgLevel<Real> &state = levels_[level];
    last_chunk_iterations_ = 0;
    last_chunk_converged_ = false;
    last_chunk_discarded_ = false;
    struct IterationRecorder {
      std::vector<long long> &counts;
      int level;
      int &iterations;
      ~IterationRecorder() {
        if (level >= 0 && static_cast<std::size_t>(level) < counts.size()) {
          counts[static_cast<std::size_t>(level)] += iterations;
        }
      }
    } iteration_recorder{level_iterations_, level, last_chunk_iterations_};
    const int64_t count = static_cast<int64_t>(state.x.size());
    const int64_t chunk = omp_chunk<Real>(count);
    const C zero(0);
    const Real target = state.target;
    const int restart = state.restart;
    int performed = 0;
    // CUDA's coarsest-level guard (v_cycle, lattice_clover_multigrid.h:4683-
    // 4703): the residual norm is checked only after each 8-iteration graph
    // segment (and at the end of a shorter budget), not every iteration.  A
    // non-finite norm or one more than 1e4x the previous check discards the
    // coarse unknown instead of letting the explosion poison the fine solve.
    // The same boundary checks also carry the convergence test for this path,
    // which is CUDA's segment replay semantics.
    Real guard_reference = Real(0);
    if (explosion_guard) {
      guard_reference = guard_reference_override > Real(0)
                            ? guard_reference_override
                            : std::sqrt(mg_norm2(state.r, distributed_));
    }
    // CUDA's coarse BiCGStab left-preconditioner: with PYQCU_MG_COARSE_JACOBI=1
    // the sitting block inverse replaces r in rho and in the p recurrence
    // (mg_coarse_block_solve in bistabcg_iter_coarse), while residual/s/x
    // updates stay unpreconditioned.
    ensure_coarse_jacobi(level);
    const bool jacobi = coarse_jacobi_ && level > 0 && !state.sit_inv.empty() &&
                        static_cast<int64_t>(state.jacobi_z.size()) == count;
    while (performed < iterations) {
      // Length of this Krylov segment: to the chunk end, or to the next restart
      // boundary, whichever comes first.  `state.since_restart` is carried
      // across chunks, so a segment boundary falls inside a chunk when the
      // correction interval is shorter than the restart length - which is the
      // case the decoupling exists for.
      const int segment =
          restart > 0
              ? std::min(iterations - performed,
                         std::max(1, restart - state.since_restart))
              : iterations - performed;
      // The restart: rhat = r, p = v = 0, rho_old = alpha = omega = 1.  x and r
      // are deliberately untouched.
#pragma omp parallel for schedule(static, chunk)
      for (int64_t i = 0; i < count; ++i) {
        state.rhat[static_cast<std::size_t>(i)] =
            state.r[static_cast<std::size_t>(i)];
        state.p[static_cast<std::size_t>(i)] = zero;
        state.v[static_cast<std::size_t>(i)] = zero;
      }
      C rho_old(1);
      C alpha(1);
      C omega(1);
      for (int iteration = 0; iteration < segment; ++iteration) {
        if (check_target &&
            std::sqrt(mg_norm2(state.r, distributed_)) <= target) {
          last_chunk_iterations_ = performed + iteration;
          last_chunk_converged_ = true;
          return true;
        }
        if (jacobi) {
          apply_coarse_jacobi(state, state.jacobi_z, state.r);
        }
        const C rho =
            jacobi ? mg_dot(state.rhat, state.jacobi_z, distributed_)
                   : mg_dot(state.rhat, state.r, distributed_);
        if (std::abs(rho) <= std::numeric_limits<Real>::min() ||
            std::abs(omega) <= std::numeric_limits<Real>::min()) {
          if (params_[kVerbose] != 0) {
            std::fprintf(stderr,
                         "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                         "level=%d iteration=%d rho-breakdown rho=(%g,%g) "
                         "omega=(%g,%g)\n",
                         level, iteration,
                         static_cast<double>(rho.real()),
                         static_cast<double>(rho.imag()),
                         static_cast<double>(omega.real()),
                         static_cast<double>(omega.imag()));
          }
          last_chunk_iterations_ = performed + iteration;
          return false;
        }
        const C beta = (rho / rho_old) * (alpha / omega);
        const C *p_source = jacobi ? state.jacobi_z.data() : state.r.data();
#pragma omp parallel for schedule(static, chunk)
        for (int64_t i = 0; i < count; ++i) {
          state.p[static_cast<std::size_t>(i)] =
              p_source[i] +
              multiply_complex(
                  beta, state.p[static_cast<std::size_t>(i)] -
                            multiply_complex(
                                omega, state.v[static_cast<std::size_t>(i)]));
        }
        apply_level(level, state.v, state.p);
        const C denominator = mg_dot(state.rhat, state.v, distributed_);
        if (std::abs(denominator) <= std::numeric_limits<Real>::min()) {
          if (params_[kVerbose] != 0) {
            std::fprintf(stderr,
                         "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                         "level=%d iteration=%d alpha-breakdown\n",
                         level, iteration);
          }
          last_chunk_iterations_ = performed + iteration;
          return false;
        }
        alpha = rho / denominator;
#pragma omp parallel for schedule(static, chunk)
        for (int64_t i = 0; i < count; ++i) {
          state.s[static_cast<std::size_t>(i)] =
              state.r[static_cast<std::size_t>(i)] -
              multiply_complex(
                  alpha, state.v[static_cast<std::size_t>(i)]);
        }
        if (check_target &&
            std::sqrt(mg_norm2(state.s, distributed_)) <= target) {
#pragma omp parallel for schedule(static, chunk)
          for (int64_t i = 0; i < count; ++i) {
            state.x[static_cast<std::size_t>(i)] +=
                multiply_complex(alpha, state.p[static_cast<std::size_t>(i)]);
            state.r[static_cast<std::size_t>(i)] =
                state.s[static_cast<std::size_t>(i)];
          }
          last_chunk_iterations_ = performed + iteration + 1;
          last_chunk_converged_ = true;
          return true;
        }
        apply_level(level, state.v, state.s);
        C tt(0);
        C v_s(0);
        if (fused_bicg_dots_enabled()) {
          const auto pair = mg_dot_pair(state.v, state.s, distributed_);
          tt = pair[0];
          v_s = pair[1];
        } else {
          tt = mg_dot(state.v, state.v, distributed_);
          v_s = mg_dot(state.v, state.s, distributed_);
        }
        if (std::abs(tt) <= std::numeric_limits<Real>::min()) {
          if (params_[kVerbose] != 0) {
            std::fprintf(stderr,
                         "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                         "level=%d iteration=%d tt-breakdown\n",
                         level, iteration);
          }
          last_chunk_iterations_ = performed + iteration;
          return false;
        }
        omega = v_s / tt;
        if (std::abs(omega) <= std::numeric_limits<Real>::min()) {
          if (params_[kVerbose] != 0) {
            std::fprintf(stderr,
                         "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
                         "level=%d iteration=%d omega-breakdown\n",
                         level, iteration);
          }
          last_chunk_iterations_ = performed + iteration;
          return false;
        }
#pragma omp parallel for schedule(static, chunk)
        for (int64_t i = 0; i < count; ++i) {
          state.x[static_cast<std::size_t>(i)] +=
              multiply_complex(alpha, state.p[static_cast<std::size_t>(i)]) +
              multiply_complex(omega,
                               state.s[static_cast<std::size_t>(i)]);
          state.r[static_cast<std::size_t>(i)] =
              state.s[static_cast<std::size_t>(i)] -
              multiply_complex(omega,
                               state.v[static_cast<std::size_t>(i)]);
        }
        rho_old = rho;
        const int done = performed + iteration + 1;
        if (explosion_guard && (done % 8 == 0 || done == iterations)) {
          const Real r_norm = std::sqrt(mg_norm2(state.r, distributed_));
          if (!std::isfinite(static_cast<double>(r_norm)) ||
              r_norm > Real(1e4) * guard_reference) {
            std::fill(state.x.begin(), state.x.end(), zero);
            last_chunk_discarded_ = true;
            last_chunk_converged_ = false;
            last_chunk_iterations_ = done;
            return false;
          }
          guard_reference = r_norm;
          if (r_norm <= target) {
            last_chunk_iterations_ = done;
            last_chunk_converged_ = true;
            return true;
          }
        }
      }
      performed += segment;
      if (restart > 0) {
        state.since_restart += segment;
        if (state.since_restart >= restart) {
          // A restart is due at the next segment start; keep the counter in
          // [0, restart) and let the loop re-initialise the recurrence.
          state.since_restart = 0;
        }
      }
    }
    const bool converged = std::sqrt(mg_norm2(state.r, distributed_)) <= target;
    last_chunk_iterations_ = iterations;
    last_chunk_converged_ = converged;
    if (force_convergence && !converged) {
      return false;
    }
    return true;
  }

  // Apply the c64 coarse operator through the caller-created LatticeSet<float>.
  void apply_coarse64(std::vector<Complex<float>> &out,
                      const std::vector<Complex<float>> &in) {
    coarse64_set_->multigrid_coarse_dslash_wide(
        out.data(), in.data(), coarse64_sit_, coarse64_hnn_, coarse64_hdg_,
        levels_[1].E, levels_[1].dims[0], levels_[1].dims[1],
        levels_[1].dims[2], levels_[1].dims[3]);
  }

  // Float coarse BiCGStab for the mixed hierarchy, ported from CUDA's
  // mixed_solve_typed() (lattice_clover_multigrid.h:2157-2274): continuous
  // BiCGStab that always runs min(max_iter, 8) iterations before honouring the
  // tolerance, restarts cleanly from the current residual on a breakdown, and
  // guards rho against the rhs scale (|rho| <= 1e-13 * max(||rhs||^2, 1)).
  // The outer FGMRES and the caller's independent true residual stay
  // authoritative; a non-finite iterate is replaced by a zero correction
  // instead of aborting the process (KUPL safety guard).
  bool bicgstab_coarse64(const std::vector<Complex<Real>> &rhs,
                         std::vector<Complex<Real>> &out, Real tolerance) {
    using F = Complex<float>;
    const int64_t count = static_cast<int64_t>(rhs.size());
    if (static_cast<int64_t>(x64_.size()) != count) {
      x64_.assign(static_cast<std::size_t>(count), F(0));
      r64_.assign(static_cast<std::size_t>(count), F(0));
      rhat64_.assign(static_cast<std::size_t>(count), F(0));
      p64_.assign(static_cast<std::size_t>(count), F(0));
      v64_.assign(static_cast<std::size_t>(count), F(0));
      s64_.assign(static_cast<std::size_t>(count), F(0));
      t64_.assign(static_cast<std::size_t>(count), F(0));
    }
    for (int64_t index = 0; index < count; ++index) {
      r64_[static_cast<std::size_t>(index)] =
          F(static_cast<float>(rhs[static_cast<std::size_t>(index)].real()),
            static_cast<float>(rhs[static_cast<std::size_t>(index)].imag()));
    }
    const float b_norm = std::sqrt(mg_norm2(r64_, distributed_));
    // CUDA's mixed_solve_typed warm start (PYQCU_MG_COARSE_WARM=1): reuse
    // the previous V-cycle's coarse solution with r = rhs - A_c x; the cold
    // default resets x to zero every call.
    const bool warm = mixed_warm_ && levels_[1].has_solution;
    if (!std::isfinite(b_norm) || b_norm <= 1e-30f) {
      last_coarse64_iterations_ = 0;
      // CUDA's mixed_solve_typed returns before touching st.x here; return
      // the existing coarse unknown on a warm call, while the cold path
      // keeps the historical zero correction.
      if (!warm) {
        std::fill(x64_.begin(), x64_.end(), F(0));
      }
      out.resize(static_cast<std::size_t>(count));
      for (int64_t index = 0; index < count; ++index) {
        const F &value = x64_[static_cast<std::size_t>(index)];
        out[static_cast<std::size_t>(index)] =
            Complex<Real>(static_cast<Real>(value.real()),
                          static_cast<Real>(value.imag()));
      }
      return true;
    }
    if (warm) {
      apply_coarse64(t64_, x64_);
      const int64_t warm_chunk = omp_chunk<float>(count);
#pragma omp parallel for schedule(static, warm_chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        r64_[i] = r64_[i] - t64_[i];
      }
    } else {
      std::fill(x64_.begin(), x64_.end(), F(0));
    }
    rhat64_ = r64_;
    std::fill(p64_.begin(), p64_.end(), F(0));
    std::fill(v64_.begin(), v64_.end(), F(0));
    std::fill(s64_.begin(), s64_.end(), F(0));
    std::fill(t64_.begin(), t64_.end(), F(0));
    const float target = static_cast<float>(tolerance) * b_norm;
    float r_norm =
        warm ? std::sqrt(mg_norm2(r64_, distributed_)) : b_norm;
    F rho_prev(1, 0);
    F alpha(1, 0);
    F omega(1, 0);
    const float scale =
        b_norm * b_norm > 1.0f ? b_norm * b_norm : 1.0f;
    const int limit = std::max(1, levels_[1].max_iter);
    // CUDA always executes at least one 8-step segment before the tolerance is
    // honoured: with a loose coarse_tol_factor the target can exceed the
    // initial residual and a zero-iteration "solution" would make the mixed
    // preconditioner return zero.
    const int min_iters = limit < 8 ? limit : 8;
    const int64_t chunk = omp_chunk<float>(count);
    int performed = 0;
    bool converged = r_norm <= target;
    for (int iteration = 0;
         iteration < limit && (iteration < min_iters || r_norm > target);
         ++iteration) {
      performed = iteration + 1;
      F rho = mg_dot_pair(rhat64_, r64_, distributed_)[1];
      if (!std::isfinite(rho.real()) || !std::isfinite(rho.imag()) ||
          std::abs(rho) <= 1e-13f * scale ||
          std::abs(rho_prev) <= 1e-13f * scale ||
          std::abs(omega) <= 1e-30f) {
        // Clean restart from the current residual (CUDA mixed_solve_typed).
        rhat64_ = r64_;
        rho_prev = F(1, 0);
        alpha = F(1, 0);
        omega = F(1, 0);
        std::fill(p64_.begin(), p64_.end(), F(0));
        std::fill(v64_.begin(), v64_.end(), F(0));
        rho = mg_dot_pair(rhat64_, r64_, distributed_)[1];
        if (std::abs(rho) <= 1e-30f) {
          break;
        }
      }
      const F beta = (rho / rho_prev) * (alpha / omega);
      // p = r + beta*p - (beta*omega)*v, same accumulation order as CUDA.
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        t64_[i] = p64_[i];
        p64_[i] = r64_[i] + beta * t64_[i];
        p64_[i] -= (beta * omega) * v64_[i];
      }
      apply_coarse64(v64_, p64_);
      const F denominator = mg_dot_pair(rhat64_, v64_, distributed_)[1];
      if (std::abs(denominator) <= 1e-30f ||
          !std::isfinite(denominator.real()) ||
          !std::isfinite(denominator.imag())) {
        break;
      }
      alpha = rho / denominator;
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        s64_[i] = r64_[i] - alpha * v64_[i];
      }
      const float s_norm = std::sqrt(mg_norm2(s64_, distributed_));
      // CUDA adds alpha*p to x before the convergence test so the accepted
      // half-step iterate is always part of x.
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        x64_[i] += alpha * p64_[i];
      }
      if (iteration + 1 >= min_iters && s_norm <= target) {
        r64_ = s64_;
        r_norm = s_norm;
        converged = true;
        break;
      }
      apply_coarse64(t64_, s64_);
      const auto tt_ts = mg_dot_pair(t64_, s64_, distributed_);
      if (std::abs(tt_ts[0]) <= 1e-30f ||
          !std::isfinite(tt_ts[0].real()) ||
          !std::isfinite(tt_ts[0].imag()) ||
          !std::isfinite(tt_ts[1].real()) ||
          !std::isfinite(tt_ts[1].imag())) {
        break;
      }
      omega = tt_ts[1] / tt_ts[0];
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const auto i = static_cast<std::size_t>(index);
        x64_[i] += omega * s64_[i];
        r64_[i] = s64_[i] - omega * t64_[i];
      }
      r_norm = std::sqrt(mg_norm2(r64_, distributed_));
      if (!std::isfinite(r_norm)) {
        break;
      }
      converged = r_norm <= target;
      rho_prev = rho;
    }
    if (!std::isfinite(r_norm)) {
      std::fill(x64_.begin(), x64_.end(), F(0));
      converged = false;
    }
    levels_[1].has_solution = true;
    last_coarse64_iterations_ = performed;
    out.resize(static_cast<std::size_t>(count));
    for (int64_t index = 0; index < count; ++index) {
      out[static_cast<std::size_t>(index)] =
          Complex<Real>(static_cast<Real>(
                            x64_[static_cast<std::size_t>(index)].real()),
                        static_cast<Real>(
                            x64_[static_cast<std::size_t>(index)].imag()));
    }
    return converged;
  }

  // CUDA k_cycle_correction() (lattice_clover_multigrid.h:4254-4378): solve
  // the child equation with a right-preconditioned FGMRES(m=2) whose
  // preconditioner is one recursive K-cycle.  The parent is updated and its
  // residual recomputed exactly as in coarse_correction().
  void k_cycle_correction(int level) {
    using C = Complex<Real>;
    LegacyMgLevel<Real> &parent = levels_[level];
    LegacyMgLevel<Real> &child = levels_[level + 1];
    const int m = 2;
    const std::size_t n = child.x.size();
    std::vector<std::vector<C>> V(static_cast<std::size_t>(m + 1),
                                  std::vector<C>(n, C(0)));
    std::vector<std::vector<C>> Z(static_cast<std::size_t>(m),
                                  std::vector<C>(n, C(0)));
    std::vector<C> W(n, C(0));
    const std::vector<C> rhs_saved = child.rhs;
    std::fill(child.x.begin(), child.x.end(), C(0));
    const Real beta = std::sqrt(mg_norm2(child.rhs, distributed_));
    if (!std::isfinite(static_cast<double>(beta)) || beta <= Real(1e-30)) {
      std::fill(child.x.begin(), child.x.end(), C(0));
      child.rhs = rhs_saved;
      return;
    }
    const Real inverse_beta = Real(1) / beta;
    for (std::size_t i = 0; i < n; ++i) {
      V[0][i] = child.rhs[i] * inverse_beta;
    }
    std::vector<C> H(static_cast<std::size_t>((m + 1) * m), C(0));
    std::vector<C> cs(static_cast<std::size_t>(m), C(0));
    std::vector<C> sn(static_cast<std::size_t>(m), C(0));
    std::vector<C> g(static_cast<std::size_t>(m + 1), C(0));
    std::vector<C> y(static_cast<std::size_t>(m), C(0));
    const auto hindex = [m](int row, int column) {
      return static_cast<std::size_t>(row * m + column);
    };
    g[0] = C(beta, 0);
    int inner = 0;
    bool breakdown = false;
    for (int j = 0; j < m; ++j) {
      child.rhs = V[static_cast<std::size_t>(j)];
      std::fill(child.x.begin(), child.x.end(), C(0));
      cycle(level + 1, child.rhs, Z[static_cast<std::size_t>(j)],
            MgCycleKind::K);
      apply_level(level + 1, W, Z[static_cast<std::size_t>(j)]);
      for (int i = 0; i <= j; ++i) {
        const C h = mg_dot(V[static_cast<std::size_t>(i)], W, distributed_);
        H[hindex(i, j)] = h;
        const C negated(-h.real(), -h.imag());
        for (std::size_t idx = 0; idx < n; ++idx) {
          W[idx] += negated * V[static_cast<std::size_t>(i)][idx];
        }
      }
      const Real wnorm = std::sqrt(mg_norm2(W, distributed_));
      H[hindex(j + 1, j)] = C(wnorm, 0);
      inner = j + 1;
      if (!std::isfinite(static_cast<double>(wnorm)) ||
          wnorm <= Real(1e-30)) {
        breakdown = true;
        break;
      }
      for (std::size_t idx = 0; idx < n; ++idx) {
        V[static_cast<std::size_t>(j + 1)][idx] = W[idx] / wnorm;
      }
      for (int i = 0; i < j; ++i) {
        const C a = H[hindex(i, j)];
        const C b = H[hindex(i + 1, j)];
        H[hindex(i, j)] = cs[static_cast<std::size_t>(i)] * a +
                          sn[static_cast<std::size_t>(i)] * b;
        H[hindex(i + 1, j)] =
            -std::conj(sn[static_cast<std::size_t>(i)]) * a +
            cs[static_cast<std::size_t>(i)] * b;
      }
      const C a = H[hindex(j, j)];
      const C b = H[hindex(j + 1, j)];
      const Real radius = std::sqrt(std::norm(a) + std::norm(b));
      if (!std::isfinite(static_cast<double>(radius)) ||
          radius <= Real(1e-30)) {
        breakdown = true;
        break;
      }
      MgGivensRotation<Real> rotation;
      mg_givens_rotation(a, b, rotation);
      cs[static_cast<std::size_t>(j)] = C(rotation.cosine, 0);
      sn[static_cast<std::size_t>(j)] = rotation.sine;
      H[hindex(j, j)] = rotation.diagonal;
      H[hindex(j + 1, j)] = C(0, 0);
      const C gj = g[static_cast<std::size_t>(j)];
      g[static_cast<std::size_t>(j)] =
          cs[static_cast<std::size_t>(j)] * gj +
          sn[static_cast<std::size_t>(j)] * g[static_cast<std::size_t>(j + 1)];
      g[static_cast<std::size_t>(j + 1)] =
          -std::conj(sn[static_cast<std::size_t>(j)]) * gj +
          cs[static_cast<std::size_t>(j)] * g[static_cast<std::size_t>(j + 1)];
    }
    if (!breakdown && inner > 0) {
      std::vector<C> upper(static_cast<std::size_t>(inner * inner), C(0));
      std::vector<C> rhs_vec(static_cast<std::size_t>(inner), C(0));
      for (int i = 0; i < inner; ++i) {
        rhs_vec[static_cast<std::size_t>(i)] = g[static_cast<std::size_t>(i)];
        for (int jj = 0; jj < inner; ++jj) {
          upper[static_cast<std::size_t>(i * inner + jj)] =
              H[hindex(i, jj)];
        }
      }
      if (!mg_solve_small_system<Real>(upper, rhs_vec, inner, y)) {
        breakdown = true;
      }
    }
    if (!breakdown) {
      std::fill(child.x.begin(), child.x.end(), C(0));
      for (int i = 0; i < inner; ++i) {
        const C coefficient = y[static_cast<std::size_t>(i)];
        for (std::size_t idx = 0; idx < n; ++idx) {
          child.x[idx] += coefficient * Z[static_cast<std::size_t>(i)][idx];
        }
      }
    } else {
      std::fill(child.x.begin(), child.x.end(), C(0));
    }
    child.rhs = rhs_saved;
    prolong(level, parent.correction, child.x);
    for (std::size_t i = 0; i < parent.x.size(); ++i) {
      parent.x[i] += parent.correction[i];
    }
    apply_level(level, parent.v, parent.x);
    for (std::size_t i = 0; i < parent.r.size(); ++i) {
      parent.r[i] = parent.rhs[i] - parent.v[i];
    }
  }

  void cycle(int level, const std::vector<Complex<Real>> &rhs,
             std::vector<Complex<Real>> &out,
             MgCycleKind requested_kind = MgCycleKind::V,
             bool warm_entry = false) {
    LegacyMgLevel<Real> &state = levels_[level];
    // CUDA's PYQCU_MG_WARM_COARSE=1 experiment (lattice_clover_multigrid.h:
    // 6500-6545): apply_mg_prec keeps levels[1].x, has_solution and r0_ref
    // across V-cycle applications for a two-level non-mixed V cycle, while
    // every other caller (recursive cycle, coarse corrections, W/F/K, mixed)
    // stays cold.  The default remains cold, byte-for-byte unchanged.
    const bool warm = warm_entry && warm_coarse_ &&
                      requested_kind == MgCycleKind::V && level == 1 &&
                      level == num_levels_ - 1 && !mixed_coarse_;
    Real rhs_norm = Real(0);
    Real guard_reference_override = Real(0);
    if (warm) {
      state.rhs = rhs;
      rhs_norm = std::sqrt(mg_norm2(rhs, distributed_));
      const bool first_solve = !(state.r0_ref > Real(0));
      const Real r0 =
          (first_solve || !state.has_solution) ? rhs_norm : state.r0_ref;
      if (!(state.r0_ref > Real(0))) {
        state.r0_ref = r0;
      }
      state.target = state.tolerance * state.r0_ref;
      guard_reference_override = r0;
      if (r0 < Real(1e-4)) {
        // CUDA clears the unknown when the anchored coarse residual is below
        // the skip floor instead of prolonging a stale correction.
        std::fill(state.x.begin(), state.x.end(), Complex<Real>(0));
        state.has_solution = true;
        out.assign(rhs.size(), Complex<Real>(0));
        return;
      }
      if (!state.has_solution) {
        std::fill(state.x.begin(), state.x.end(), Complex<Real>(0));
        state.r = rhs;
      } else {
        apply_level(level, state.v, state.x);
        const int64_t reset_count = static_cast<int64_t>(state.r.size());
        const int64_t reset_chunk = omp_chunk<Real>(reset_count);
#pragma omp parallel for schedule(static, reset_chunk)
        for (int64_t index = 0; index < reset_count; ++index) {
          const auto i = static_cast<std::size_t>(index);
          state.r[i] = rhs[i] - state.v[i];
        }
      }
    } else {
      std::fill(state.x.begin(), state.x.end(), Complex<Real>(0));
      if (!(num_levels_ == 2 && level == num_levels_ - 1 &&
            mixed_coarse_)) {
        state.has_solution = false;
        state.r0_ref = Real(0);
      }
      state.rhs = rhs;
      state.r = rhs;
      rhs_norm = std::sqrt(mg_norm2(state.rhs, distributed_));
      state.target = state.tolerance * rhs_norm;
    }
    if (num_levels_ == 2 && level == num_levels_ - 1 && mixed_coarse_) {
      std::vector<Complex<Real>> correction;
      const bool coarse_ok = bicgstab_coarse64(rhs, correction,
                                               state.tolerance);
      prof_coarse64_iterations_ += last_coarse64_iterations_;
      out = std::move(correction);
      if (params_[kVerbose] != 0) {
        std::fprintf(
            stdout,
            "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
            "mixed c64 coarse converged=%d iterations=%d\n",
            coarse_ok ? 1 : 0, last_coarse64_iterations_);
      }
      return;
    }
    // CUDA v_cycle() skips a coarse solve whose right-hand side norm is below
    // 1e-4 and returns a zero correction (lattice_clover_multigrid.h:4586-
    // 4604): in fp32/under the target the coarse BiCGStab would run against a
    // bar below the achievable precision and can produce NaN.  Written as
    // `rhs_norm < 1e-4` so a non-finite norm falls through into the solve,
    // exactly like CUDA's `r0 < 1e-4`.  In the warm path the skip floor was
    // applied above to CUDA's r0 (anchored r0_ref after the first solve).
    if (!warm && rhs_norm < Real(1e-4)) {
      out.assign(rhs.size(), Complex<Real>(0));
      return;
    }
    if (level == num_levels_ - 1) {
      // Coarsest solve: CUDA's fixed-segment guarded BiCGStab semantics --
      // convergence and explosion are checked only after each 8-iteration
      // segment (or at the end of a shorter budget), not every iteration, so
      // the per-iteration collectives shrink from five to three.
      const bool converged =
          bicgstab_chunk(level, state.max_iter, true, false, true,
                         guard_reference_override);
      state.has_solution = true;
      // The reduction is computed unconditionally: a collective behind a flag
      // that a caller could set per rank is the deadlock shape this file already
      // records twice.
      const Real coarsest_residual_norm =
          std::sqrt(mg_norm2(state.r, distributed_));
      if (params_[kVerbose] != 0) {
        const Real residual_norm = coarsest_residual_norm;
        std::fprintf(
            stdout,
            "PYQCU::KUPL::CLOVER_MULTIGRID_DEBUG:\n "
            "coarsest level=%d iterations=%d residual=%g target=%g\n",
            level, last_chunk_iterations_, static_cast<double>(residual_norm),
            static_cast<double>(state.target));
      }
      if (!converged) {
        const Real residual_norm = std::sqrt(mg_norm2(state.r, distributed_));
        // A coarsest failure must not abort the whole solve: the coarse
        // correction is a preconditioner ingredient, and the outer FGMRES
        // plus the caller's independent true-residual gate decide the
        // outcome.  CUDA keeps a finite under-target correction; a non-finite
        // state or one that exploded past 1e4x the previous check is discarded
        // (zero correction) -- the explosion case is zeroed inside
        // bicgstab_chunk and flagged in last_chunk_discarded_.
        const bool finite = std::isfinite(static_cast<double>(rhs_norm)) &&
                            std::isfinite(static_cast<double>(residual_norm));
        if (!finite) {
          std::fill(state.x.begin(), state.x.end(), Complex<Real>(0));
        }
        std::fprintf(
            stdout,
            "PYQCU::KUPL::CLOVER_MULTIGRID::WARNING:\n "
            "coarsest BiCGStab did not converge (rhs=%g residual=%g); %s\n",
            static_cast<double>(rhs_norm),
            static_cast<double>(residual_norm),
            (last_chunk_discarded_ || !finite)
                ? "using a zero correction"
                : "keeping the partial correction");
      }
    } else {
      // CUDA's inner-level smoother (v_cycle, lattice_clover_multigrid.h:4710-
      // 4744): mu_pre steps before and after the coarse correction.  With the
      // MR bit the smoother is MR, otherwise fixed-step BiCGStab; the zero-word
      // default decodes to mu_pre = 0, making the inner level a pure coarse
      // grid correction (the old hardcoded 2+2 BiCGStab chunk was a KUPL-only
      // divergence).
      const int smooth_steps = mu_pre_steps();
      const bool use_mr = (solver_mode_ & kMgModeMrSmoother) != 0;
      const bool use_cheb = (solver_mode_ & kMgModeChebyshev) != 0;
      auto inner_smooth = [&](int steps) {
        if (steps <= 0) {
          return;
        }
        if (use_cheb) {
          chebyshev_smooth(level, steps);
        } else if (use_mr) {
          mr_smooth(level, steps);
        } else {
          bicgstab_chunk(level, steps, false, false, false);
        }
      };
      inner_smooth(smooth_steps);
      state.r = state.rhs;
      apply_level(level, state.v, state.x);
      for (std::size_t i = 0; i < state.r.size(); ++i) {
        state.r[i] = state.rhs[i] - state.v[i];
      }
      LegacyMgLevel<Real> &child = levels_[level + 1];
      // CUDA coarse_correction(lev, child_kind) (lattice_clover_multigrid.h:
      // 4246-4279): restrict the current residual, run one child cycle of
      // child_kind cold, prolong and add, then recompute the parent residual.
      // The parent residual must be fresh before a second W/F correction.
      auto apply_coarse_correction = [&](MgCycleKind child_kind) {
        restrict(level, child.rhs, state.r);
        std::vector<Complex<Real>> correction_vec(child.x.size(), Complex<Real>(0));
        cycle(level + 1, child.rhs, correction_vec, child_kind);
        prolong(level, state.correction, correction_vec);
        for (std::size_t i = 0; i < state.x.size(); ++i) {
          state.x[i] += state.correction[i];
        }
        apply_level(level, state.v, state.x);
        for (std::size_t i = 0; i < state.r.size(); ++i) {
          state.r[i] = state.rhs[i] - state.v[i];
        }
      };
      if (requested_kind == MgCycleKind::K) {
        k_cycle_correction(level);
      } else if (requested_kind == MgCycleKind::W) {
        apply_coarse_correction(MgCycleKind::W);
        apply_coarse_correction(MgCycleKind::W);
      } else if (requested_kind == MgCycleKind::F) {
        apply_coarse_correction(MgCycleKind::F);
        apply_coarse_correction(MgCycleKind::V);
      } else {
        apply_coarse_correction(MgCycleKind::V);
      }
      inner_smooth(smooth_steps);
    }
    out = state.x;
  }

  // KUPL_MG_DEBUG dof-level audit of the coarse<->fine mapping, run once per
  // transition.  It answers the only question a mapping bug can hide behind:
  // for a chosen coarse site, which fine dofs does restrict() gather and which
  // fine dofs does prolong() scatter to, and are they the same set?
  //
  // prolong() of a unit coarse dof (E_idx, c) must be supported on exactly
  //   { (e_idx, x, y, z, t) : e_idx in [0,e), x in [bx*xc, bx*xc+bx),
  //     y in [by*yc, ...), z in [bz*zc, ...), t in [bt*tc, ...) }
  // and restrict() of that image must return the same unit coarse dof and
  // nothing else.  A permuted axis, an off-by-one block origin, a swapped
  // (x<->t) fastest index, a prolong-only parity shift or a wrong component
  // stride all break one of the two.
  //
  // restrict()/prolong() are pure local loops (no MPI, no halo), so this runs
  // on every rank without a collective; only rank 0 prints.
  void audit_transfer_mapping(int level, int bx, int by, int bz, int bt) {
    // Once per (level, block), not once per process: pyqcu.test runs rows
    // in-process, so a function-local static made the audit silent for every
    // rank's second and later solve while still looking "already done".
    if (level < 0 ||
        static_cast<std::size_t>(level) >= audited_levels_.size()) {
      return;
    }
    if (audited_levels_[static_cast<std::size_t>(level)]) {
      return;
    }
    audited_levels_[static_cast<std::size_t>(level)] = true;
    // A debug-only audit must never be able to take a production solve down.
    try {
      audit_transfer_mapping_body(level, bx, by, bz, bt);
    } catch (const std::exception &error) {
      if (params_[kNodeRank] == 0) {
        std::fprintf(stderr,
                     "PYQCU::KUPL::MG_MAP_AUDIT:\n level=%d audit failed: %s\n",
                     level, error.what());
        std::fflush(stderr);
      }
    }
  }

  void audit_transfer_mapping_body(int level, int bx, int by, int bz, int bt) {
    LegacyMgLevel<Real> &p = levels_[level];
    LegacyMgLevel<Real> &c = levels_[level + 1];
    const int64_t fine_volume = mg_volume(p.dims);
    const int64_t coarse_volume = mg_volume(c.dims);
    const int64_t block_sites =
        static_cast<int64_t>(bx) * by * bz * bt;
    const auto coarse_site = [&](int xc, int yc, int zc, int tc) {
      return ((static_cast<int64_t>(xc) * c.dims[1] + yc) * c.dims[2] + zc) *
                 c.dims[3] +
             tc;
    };
    // Two centres: the local origin block (exercises the wrap of the first
    // block) and a block whose global fine indices are strictly interior.
    std::array<std::array<int, kDim>, 2> centres{};
    centres[0] = {0, 0, 0, 0};
    for (int dim = 0; dim < kDim; ++dim) {
      centres[1][dim] = c.dims[dim] > 2 ? c.dims[dim] / 2 : 0;
    }
    std::vector<Complex<Real>> seed(c.x.size());
    std::vector<Complex<Real>> image(p.x.size());
    std::vector<Complex<Real>> back(c.x.size());
    Real max_roundtrip = 0;
    Real max_outside = 0;
    int mismatches = 0;
    for (const auto &centre : centres) {
      const int64_t site = coarse_site(centre[0], centre[1], centre[2],
                                       centre[3]);
      if (params_[kNodeRank] == 0) {
        std::fprintf(
            stdout,
            "PYQCU::KUPL::MG_MAP_AUDIT:\n "
            "level=%d coarse_site=(%d,%d,%d,%d) linear=%lld block=(%d,%d,%d,%d) "
            "block_sites=%lld gathers=%lld dofs\n",
            level, centre[0], centre[1], centre[2], centre[3],
            static_cast<long long>(site), bx, by, bz, bt,
            static_cast<long long>(block_sites),
            static_cast<long long>(block_sites * p.E));
      }
      for (int E_idx = 0; E_idx < c.E; ++E_idx) {
        std::fill(seed.begin(), seed.end(), Complex<Real>(0));
        seed[static_cast<std::size_t>(
            static_cast<int64_t>(E_idx) * coarse_volume + site)] =
            Complex<Real>(1);
        std::fill(image.begin(), image.end(), Complex<Real>(0));
        prolong(level, image, seed);
        // support scan: which (e_idx, x, y, z, t) are non-zero
        int64_t support = 0;
        int64_t in_block = 0;
        int64_t outside = 0;
        int first_component = -1;
        int last_component = -1;
        int64_t first_site = -1;
        int64_t last_site = -1;
        for (int e_idx = 0; e_idx < p.E; ++e_idx) {
          const Complex<Real> *plane =
              image.data() + static_cast<int64_t>(e_idx) * fine_volume;
          for (int64_t s = 0; s < fine_volume; ++s) {
            if (std::abs(plane[s]) == Real(0)) {
              continue;
            }
            ++support;
            if (first_component < 0) {
              first_component = e_idx;
              first_site = s;
            }
            last_component = e_idx;
            last_site = s;
            // decode the fine site (t fastest, then z, y, x)
            int64_t remainder = s;
            const int t = static_cast<int>(remainder % p.dims[3]);
            remainder /= p.dims[3];
            const int z = static_cast<int>(remainder % p.dims[2]);
            remainder /= p.dims[2];
            const int y = static_cast<int>(remainder % p.dims[1]);
            const int x = static_cast<int>(remainder / p.dims[1]);
            const bool inside =
                x / bx == centre[0] && y / by == centre[1] &&
                z / bz == centre[2] && t / bt == centre[3];
            if (inside) {
              ++in_block;
            } else {
              ++outside;
            }
          }
        }
        std::fill(back.begin(), back.end(), Complex<Real>(0));
        restrict(level, back, image);
        Real roundtrip = 0;
        Real leak = 0;
        for (int64_t i = 0; i < coarse_volume * c.E; ++i) {
          const Real expected =
              i == static_cast<int64_t>(E_idx) * coarse_volume + site
                  ? Real(1)
                  : Real(0);
          const Real error = std::abs(back[static_cast<std::size_t>(i)] -
                                      Complex<Real>(expected));
          if (expected == Real(1)) {
            roundtrip = std::max(roundtrip, error);
          } else {
            leak = std::max(leak, error);
          }
        }
        max_roundtrip = std::max(max_roundtrip, roundtrip);
        max_outside = std::max(max_outside, leak);
        // A correct transfer must pass all three checks, and each is stated in
        // units that a correct transfer can actually satisfy:
        //  (1) the image is supported on exactly the block: every one of the
        //      block_sites * p.E (component, site) pairs and nothing else;
        //  (2) no mass outside the block (fp32 round-off is tolerated);
        //  (3) restrict(prolong(unit)) returns the unit - the pair is adjoint.
        // `first_component/last_component` are printed for diagnosis only: a
        // non-diagonal null-vector basis legitimately spreads one coarse dof
        // over all p.E components, so requiring a single component would fail
        // on every correct implementation (that was the old assertion's defect).
        const bool ok = support == block_sites * p.E && outside == 0 &&
                        roundtrip < Real(1e-4) && leak < Real(1e-4);
        if (!ok) {
          ++mismatches;
        }
        if (params_[kNodeRank] == 0) {
          std::fprintf(
              stdout,
              "PYQCU::KUPL::MG_MAP_AUDIT:\n "
              "level=%d E_idx=%d scatter=%lld in_block=%lld outside_block=%lld "
              "components=[%d,%d] first_fine=%lld last_fine=%lld "
              "roundtrip_err=%g leak=%g ok=%d\n",
              level, E_idx, static_cast<long long>(support),
              static_cast<long long>(in_block),
              static_cast<long long>(outside), first_component, last_component,
              static_cast<long long>(first_site),
              static_cast<long long>(last_site),
              static_cast<double>(roundtrip), static_cast<double>(leak),
              ok ? 1 : 0);
        }
      }
    }
    if (params_[kNodeRank] == 0) {
      std::fprintf(
          stdout,
          "PYQCU::KUPL::MG_MAP_AUDIT:\n "
          "level=%d checked_coarse_sites=%zu block_sites=%lld "
          "max_roundtrip_err=%g max_leak=%g mismatches=%d "
          "gather_set_equals_scatter_set=%d\n",
          level, centres.size(), static_cast<long long>(block_sites),
          static_cast<double>(max_roundtrip), static_cast<double>(max_outside),
          mismatches, mismatches == 0 ? 1 : 0);
      std::fflush(stdout);
    }
  }

  Real true_residual(int level) {
    LegacyMgLevel<Real> &state = levels_[level];
    apply_level(level, state.v, state.x);
    const int64_t count = static_cast<int64_t>(state.r.size());
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t i = 0; i < count; ++i) {
      const auto index = static_cast<std::size_t>(i);
      state.r[index] = state.rhs[index] - state.v[index];
    }
    return std::sqrt(mg_norm2(state.r, distributed_));
  }

  void print_level_iterations() const {
    if (params_[kNodeRank] != 0) {
      return;
    }
    std::fprintf(stderr, "PYQCU::KUPL::MG_LEVEL_ITERS:\n");
    for (std::size_t level = 0; level < level_iterations_.size(); ++level) {
      std::fprintf(stderr, " level%zu=%lld", level,
                   static_cast<long long>(level_iterations_[level]));
    }
    std::fprintf(stderr, " total=%lld accepted_corrections=%d\n",
                 static_cast<long long>(last_total_iterations_),
                 last_accepted_corrections_);
  }

  void print_profile(MgProfileClock::time_point start) const {
    if (!profile_ || params_[kNodeRank] != 0) {
      return;
    }
    const double total =
        std::chrono::duration<double>(MgProfileClock::now() - start).count();
    std::fprintf(
        stderr,
        "PYQCU::KUPL::MG_PROFILE:\n total=%.6f fine_apply=%.6f "
        "fine_calls=%lld coarse_apply=%.6f coarse_calls=%lld "
        "restrict=%.6f restrict_calls=%lld prolong=%.6f prolong_calls=%lld "
        "coarse_correction=%.6f coarse_correction_calls=%lld "
        "prepare=%.6f store=%.6f full_residual=%.6f\n",
        total, prof_fine_apply_seconds_,
        static_cast<long long>(prof_fine_apply_calls_),
        prof_coarse_apply_seconds_,
        static_cast<long long>(prof_coarse_apply_calls_),
        prof_restrict_seconds_, static_cast<long long>(prof_restrict_calls_),
        prof_prolong_seconds_, static_cast<long long>(prof_prolong_calls_),
        prof_coarse_correction_seconds_,
        static_cast<long long>(prof_coarse_correction_calls_),
        prof_prepare_seconds_, prof_store_seconds_,
        prof_full_residual_seconds_);
    std::fprintf(
        stderr,
        "PYQCU::KUPL::MG_PROFILE_FINE64:\n fine64_dslash=%.6f "
        "fine64_calls=%lld coarse_solve=%.6f coarse_solve_calls=%lld\n",
        prof_fine64_dslash_seconds_,
        static_cast<long long>(prof_fine64_dslash_calls_),
        prof_coarse_solve_seconds_,
        static_cast<long long>(prof_coarse_solve_calls_));
    if (fine64_enabled_ && fine64_set_ != nullptr) {
      const auto counters = fine64_set_->dslash_profile_counters();
      std::fprintf(
          stderr,
          "PYQCU::KUPL::MG_PROFILE_FINE64_DSLASH:\n halo=%.6f interior=%.6f "
          "wait=%.6f boundary=%.6f calls=%lld opt_dslash=%.6f/%lld "
          "opt_clover=%.6f/%lld coarse64_iters=%lld\n",
          counters.halo, counters.interior, counters.wait, counters.boundary,
          counters.calls, counters.opt_dslash, counters.opt_dslash_calls,
          counters.opt_clover, counters.opt_clover_calls,
          static_cast<long long>(prof_coarse64_iterations_));
    }
  }

  LatticeSetBase &set_;
  // Mixed-precision coarse level (G10).  Only a two-level hierarchy with a
  // complex128 fine level and a complex64 coarse level is accepted; the c64
  // coarse operator lives on a caller-created LatticeSet<float> (slots
  // 48..52), and the coarse Krylov runs in float before the correction is
  // converted back to the fine precision.
  bool mixed_coarse_ = false;
  LatticeSet<float> *coarse64_set_ = nullptr;
  // G9 fine64 mirror (PYQCU_MG_FINE64=1, Real=double only): c64 fine Schur
  // operator used for fine pre/post smoothing inside the preconditioner.
  bool fine64_enabled_ = false;
  std::unique_ptr<LatticeSet<float>> fine64_set_;
  std::vector<Complex<float>> fine64_gauge_;
  std::vector<Complex<float>> fine64_even_;
  std::vector<Complex<float>> fine64_odd_;
  std::vector<Complex<float>> fine64_even_inv_;
  std::vector<Complex<float>> fine64_odd_inv_;
  std::vector<Complex<float>> fine64_rhs_;
  std::vector<Complex<float>> fine64_x_;
  std::vector<Complex<float>> fine64_r_;
  std::vector<Complex<float>> fine64_v_;
  std::vector<Complex<float>> mixed_null64_;
  long long coarse64_set_ptrs_addr_ = 0;
  long long coarse64_params_addr_ = 0;
  int last_coarse64_iterations_ = 0;
  const Complex<float> *coarse64_hnn_ = nullptr;
  const Complex<float> *coarse64_hdg_ = nullptr;
  const Complex<float> *coarse64_sit_ = nullptr;
  std::vector<Complex<float>> x64_;
  std::vector<Complex<float>> r64_;
  std::vector<Complex<float>> rhat64_;
  std::vector<Complex<float>> p64_;
  std::vector<Complex<float>> v64_;
  std::vector<Complex<float>> s64_;
  std::vector<Complex<float>> t64_;
  int last_chunk_iterations_ = 0;
  bool last_chunk_converged_ = false;
  bool last_chunk_discarded_ = false;
  std::vector<long long> level_iterations_;
  long long last_total_iterations_ = 0;
  int last_accepted_corrections_ = 0;
  const void *gauge_ = nullptr;
  const void *clover_even_ = nullptr;
  const void *clover_odd_ = nullptr;
  const void *clover_even_inv_ = nullptr;
  const void *clover_odd_inv_ = nullptr;
  const void *fermion_in_ = nullptr;
  long long *set_ptrs_ = nullptr;
  const int32_t *params_ = nullptr;
  int num_levels_ = 1;
  bool distributed_ = false;
  bool warm_coarse_ = false;
  bool coarse_jacobi_ = false;
  bool mixed_warm_ = false;
  bool compact_fine_ = false;
  bool profile_ = false;
  bool require_correction_ = false;
  // Validated _MG_USE_OUTER_MODE_ word. It selects no branch here - the outer solver is
  // always FGMRES(10) + MR - but it is kept so diagnostics report what the caller
  // asked for, and so a future outer solver has one place to read it from.
  int solver_mode_ = 0;
  bool zero_word_default_ = false;
  MgCycleKind cycle_kind_ = MgCycleKind::V;
  int num_restart_ = 3;
  double prof_fine_apply_seconds_ = 0;
  double prof_coarse_apply_seconds_ = 0;
  double prof_restrict_seconds_ = 0;
  double prof_prolong_seconds_ = 0;
  double prof_coarse_correction_seconds_ = 0;
  double prof_prepare_seconds_ = 0;
  double prof_store_seconds_ = 0;
  double prof_full_residual_seconds_ = 0;
  double prof_fine64_dslash_seconds_ = 0;
  double prof_coarse_solve_seconds_ = 0;
  long long prof_coarse64_iterations_ = 0;
  int64_t prof_fine64_dslash_calls_ = 0;
  int64_t prof_coarse_solve_calls_ = 0;
  int64_t prof_fine_apply_calls_ = 0;
  int64_t prof_coarse_apply_calls_ = 0;
  int64_t prof_restrict_calls_ = 0;
  int64_t prof_prolong_calls_ = 0;
  int64_t prof_coarse_correction_calls_ = 0;
  std::array<LegacyMgLevel<Real>, 5> levels_{};
  //: Which levels have already had the dof-level transfer audit printed.
  std::array<bool, 5> audited_levels_{};
  std::vector<Complex<Real>> canonical_input_;
  std::vector<Complex<Real>> canonical_output_;
};

} // namespace

template <typename Real>
void clover_multigrid_solve(
    LatticeSetBase &set, void *fermion_out, const void *fermion_in,
    const void *gauge, const void *clover_even, const void *clover_odd,
    const void *clover_even_inv, const void *clover_odd_inv, void *set_ptrs,
    const int32_t *params) {
  if (gauge == nullptr || clover_even == nullptr ||
      clover_odd == nullptr || clover_even_inv == nullptr ||
      clover_odd_inv == nullptr || fermion_in == nullptr ||
      set_ptrs == nullptr || params == nullptr) {
    throw std::runtime_error("legacy Clover-MG received a null pointer");
  }
  // Same decision as the LegacyCloverMultigrid constructor, repeated here
  // because this entry point reaches the parity-Schur BiCGStab fallback below
  // without constructing the solver. A rejected word must fail on EVERY path,
  // including a levels=1 call, or the refusal would depend on the hierarchy
  // depth. Accepted bits (kMgModeFgmres / kMgModeMrSmoother) describe the fixed
  // FGMRES + MR outer solver and need no separate branch.
  const int rejected_mode_bits = mg_kupl_rejected_mode_bits(params[kMgUseOuterMode]);
  if (rejected_mode_bits != 0) {
    throw std::runtime_error(
        "KUPL legacy MG rejects _MG_USE_OUTER_MODE_ mode bits=" +
        std::to_string(params[kMgUseOuterMode]) +
        ": FGMRES(10) (kMgModeFgmres=1), CA-GCR (kMgModeCaGcr=8), MR "
        "smoothing (kMgModeMrSmoother=2), Chebyshev smoothing "
        "(kMgModeChebyshev=4), W/F/K cycles (16/32/64), BiCGStabL (128) "
        "and the post-smoothing count in bits 16..23 (value+1) are "
        "accepted; no other bit is (CG is rejected); FGMRES and CA-GCR "
        "are mutually exclusive, as are MR and Chebyshev, and BiCGStabL "
        "with FGMRES/CA-GCR");
  }
  if (mg_env_enabled("KUPL_REQUIRE_MG_CORRECTION") &&
      params[kMgNumLevel] <= 1) {
    throw std::runtime_error(
        "KUPL_REQUIRE_MG_CORRECTION=1 requires levels>1 (restart<=0 defaults "
        "to 3 like CUDA)");
  }
  // Hierarchy enablement is levels>1, matching CUDA: `restart <= 0` defaults
  // the BiCGStab correction cadence to 3 (CUDA parse_params defaults 3/5), and
  // `_MG_USE_DEFLATE_` is only CUDA's optional one-time deflated start in the
  // legacy BiCGStab/mixed paths (not read by FGMRES/CA-GCR/BiCGStabL).
  // A disabled hierarchy must use the optimized parity-Schur solver rather
  // than the much slower unpreconditioned full-site Krylov loop.
  if (params[kMgNumLevel] <= 1) {
    if (params[kVerbose] != 0) {
      std::fprintf(stdout,
                   "PYQCU::KUPL::CLOVER_MULTIGRID:\n "
                   "hierarchy disabled; using parity-Schur BiCGStab\n");
    }
    set.clover_bistabcg(fermion_out, fermion_in, gauge, clover_even,
                        clover_odd, clover_even_inv, clover_odd_inv);
    return;
  }
  const auto construct_start = std::chrono::steady_clock::now();
  LegacyCloverMultigrid<Real> solver(
      set, gauge, clover_even, clover_odd, clover_even_inv, clover_odd_inv,
      fermion_in, set_ptrs, params);
  if (std::getenv("PYQCU_KUPL_MG_PROFILE") != nullptr &&
      params[kNodeRank] == 0) {
    const double construct_seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - construct_start).count();
    std::fprintf(stderr,
                 "PYQCU::KUPL::MG_SETUP_PROFILE:\n construct=%.6f\n",
                 construct_seconds);
  }
  solver.solve(fermion_out, params[kUseInitialGuess] != 0);
}

template <typename Real>
int clover_multigrid_verify(
    LatticeSetBase &set, void *fermion_out, const void *fermion_in,
    const void *gauge, const void *clover_even, const void *clover_odd,
    const void *clover_even_inv, const void *clover_odd_inv, void *set_ptrs,
    const int32_t *params) {
  (void)fermion_out;
  (void)fermion_in;
  if (set_ptrs == nullptr || params == nullptr) {
    return 2;
  }
  // A one-level "hierarchy" has no transition to verify, so verify() would loop
  // zero times and return true after allocating nine fine-level vectors - a pass
  // that says nothing.  Say so instead of passing.
  if (params[kMgNumLevel] < 2) {
    std::fprintf(stderr,
                 "PYQCU::KUPL::CLOVER_MULTIGRID_VERIFY:\n "
                 "levels=%d: nothing to verify (a hierarchy needs at least two "
                 "levels; this is not a pass)\n",
                 params[kMgNumLevel]);
    return 2;
  }
  auto *table = static_cast<long long *>(set_ptrs);
  // _MG_NUM_LEVEL_ is only validated inside LegacyCloverMultigrid, but the
  // coarse-asset probe below reads table[kSetPtrsCoarseBase + 4*transition + 0
  // ..3] before that constructor runs.  Clamp the level count to what the
  // 100-entry set_ptrs table can describe first (same rule as the CUDA
  // verifier in apply_clover_multigrid_verify.cu): _MG_NUM_LEVEL_ = 21 used to
  // read table[109], nine slots past the ABI table, before failing.
  const int num_levels = params[kMgNumLevel];
  if (num_levels < 1 ||
      num_levels > 1 + (kSetPtrsSize - kSetPtrsCoarseBase) / 4) {
    return 2;
  }
  for (int transition = 0; transition + 1 < num_levels; ++transition) {
    const int base = kSetPtrsCoarseBase + 4 * transition;
    if (table[base + 0] == 0 || table[base + 1] == 0 ||
        table[base + 2] == 0 || table[base + 3] == 0) {
      return 1;
    }
  }
  LegacyCloverMultigrid<Real> verifier(
      set, gauge, clover_even, clover_odd, clover_even_inv, clover_odd_inv,
      fermion_in, set_ptrs, params);
  return verifier.verify() ? 0 : 1;
}

template void clover_multigrid_solve<float>(
    LatticeSetBase &, void *, const void *, const void *, const void *,
    const void *, const void *, const void *, void *, const int32_t *);
template void clover_multigrid_solve<double>(
    LatticeSetBase &, void *, const void *, const void *, const void *,
    const void *, const void *, const void *, void *, const int32_t *);
template int clover_multigrid_verify<float>(
    LatticeSetBase &, void *, const void *, const void *, const void *,
    const void *, const void *, const void *, void *, const int32_t *);
template int clover_multigrid_verify<double>(
    LatticeSetBase &, void *, const void *, const void *, const void *,
    const void *, const void *, const void *, void *, const int32_t *);

} // namespace kupl::qcu
