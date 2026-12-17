#include "kupl/lattice_set.h"
#include "kupl/lattice_linalg.h"

#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL standalone solvers, 2026-12-18):
// * Clover standalone solve (`solve_clover` / `solve_compact_bistabcg`):
//   parity-Schur (MATPC) system S = A_oo - kappa^2 D_oe A_ee^{-1} D_eo; the
//   RHS is formed by prepare_clover_schur, solved with BiCGStab on the compact
//   odd field, then reconstruct_clover_schur rebuilds the even half.
//   `acceptance_tolerance = max(relative_tolerance, residual_floor()) * ||b||`
//   (floor: c64 2048*eps, c128 128*eps) and after the loop this backend ALWAYS
//   recomputes the full-field true residual and throws if it exceeds the
//   acceptance tolerance — unlike CUDA, where the driver/verify enforces it.
//   Recurrence stops at max(relative_tol, 4*eps)*||b|| each iteration.
// * `solve_clover_mixed` (KUPL_CLOVER_MIXED=1): true single-solve mixed
//   precision — c64 `LatticeSet<float>` mirror for the Krylov recursion
//   (sloppy vectors), c128 solution + true residual reliable updates every
//   `KUPL_CLOVER_MIXED_DELTA` (default 0.1) improvement/trigger; stopping is
//   on the c128 true residual only.  Distinct from Legacy-MG mixed hierarchy
//   (`lattice_clover_multigrid.cpp`) and from two-stage refinement.
// * Wilson solve paths (solve_compact_bistabcg on Wilson Schur, Wilson CG)
//   share the ABI/dispatch; WG.7/CG note: KUPL Wilson CG solves normal
//   equations A A† while CUDA CG applies directly to the Schur system, so
//   iteration trajectories are not comparable.
// * Entry dispatch checks the reconstructed full-field true residual before
//   returning success; fail-closed, never returns a plausible buffer on failure.
namespace {

uint64_t mix64(uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

template <typename Real>
Real deterministic_uniform(uint64_t seed, uint64_t index, uint64_t channel) {
  const uint64_t bits = mix64(seed ^ mix64(index + channel * 0x9e3779b9ULL));
  return static_cast<Real>(bits >> 11) /
         static_cast<Real>(uint64_t(1) << 53);
}

template <typename Real>
Real deterministic_normal(uint64_t seed, uint64_t index, uint64_t channel) {
  const Real tiny = std::numeric_limits<Real>::min();
  const Real u1 = std::max(
      deterministic_uniform<Real>(seed, index, channel), tiny);
  const Real u2 = deterministic_uniform<Real>(seed, index, channel + 1);
  constexpr Real two_pi =
      static_cast<Real>(6.283185307179586476925286766559);
  return std::sqrt(static_cast<Real>(-2) * std::log(u1)) *
         std::cos(two_pi * u2);
}

// Benchmark runs may disable the post-solve full-field true-residual check.
// Default (unset or "0") keeps the existing fail-closed behavior.
bool skip_final_residual() {
  const char *value = std::getenv("KUPL_SKIP_FINAL_RESIDUAL");
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

double positive_env_double(const char *name, double fallback) {
  const char *text = std::getenv(name);
  if (text == nullptr || *text == '\0') {
    return fallback;
  }
  char *end = nullptr;
  const double value = std::strtod(text, &end);
  return end != text && *end == '\0' && value > 0.0 ? value : fallback;
}

bool env_enabled(const char *name) {
  const char *value = std::getenv(name);
  return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0 &&
         std::strcmp(value, "false") != 0 && std::strcmp(value, "no") != 0 &&
         std::strcmp(value, "off") != 0;
}

// Which null-vector loop the builder runs.
//
// The old loop was
//     application(v) -> rhs;  solve S u = rhs;  v -= u
// i.e. v -= S^-1(S v) = v - v, which stores only the inner solver's residual -
// white noise with no near-null content.  The current loop is a real inverse
// iteration v <- S^-1 v with per-pass renormalisation (S^-1 amplifies the
// smallest eigenvalue by 1/lambda_min per pass, so c64 overflows after a few).
//
// Both live in multigrid_build_null_vectors() so the two bases can be measured
// on ONE library, ONE lattice and ONE allocation, which is the only way an
// old-basis/new-basis A/B can be attributed to the basis.  Selection is an
// environment variable rather than a params slot because the flat params ABI has
// no free word: kParamsSize is 58 (define.h:8), 19..50 are the level blocks and
// 51..57 are kVerbose/kSeed/_TEST_IN_CPU_/kMgUseOuterMode/kMgUseDeflate/kMgMuPre/
// kUseInitialGuess, and backend.cpp:36,69 copy exactly 58 entries.
//
//   KUPL_NV_BUILDER   unset/empty -> "block" (CUDA-aligned block-subspace rounds)
//                     "block"     -> E columns random, each round solve S x=v for
//                                    all columns then local block CGS2, nv_iters
//                                    rounds (CUDA launch_multigrid_build_null_vectors)
//                     "inverse"   -> v <- S^-1 v, renormalised per pass (old KUPL)
//                     "legacy"    -> v -= S^-1(S v), no renormalisation (historical)
//                     anything else -> error, never a silent fallback
//
// The revision string is what the cache identity records, from the SAME
// environment variable on the Python side (pyqcu/test/cache.py
// null_vector_builder(), pyqcu/tools/_legacy_mg_cache.py), so an artifact built
// by one loop cannot satisfy a case that asks for the other.  The value must be
// identical on every rank: nv_builder_code_global() reduces it over
// MPI_COMM_WORLD and refuses to build rather than normalise two different bases
// into one artifact.  Under KUPL_MG_DEBUG=1 rank 0 prints the effective choice
// and its revision, so a run proves which loop produced the basis it used
// instead of trusting the flag.
constexpr const char *kNvBuilderEnv = "KUPL_NV_BUILDER";
constexpr const char *kNvBuilderBlock = "block";
constexpr const char *kNvBuilderInverse = "inverse";
constexpr const char *kNvBuilderLegacy = "legacy";
constexpr const char *kNvBuilderRevisionBlock = "block-subspace/1";
constexpr const char *kNvBuilderRevisionInverse = "inverse-iteration/2";
constexpr const char *kNvBuilderRevisionLegacy = "legacy-residual/1";

// The switch as this rank read it, with no MPI: 0 inverse, 1 legacy,
// 2 block-subspace (default; CUDA-aligned nv_iters rounds).
constexpr int kNvBuilderInverseCode = 0;
constexpr int kNvBuilderLegacyCode = 1;
constexpr int kNvBuilderBlockCode = 2;

const char *nv_builder_spelling(int code) {
  if (code == kNvBuilderBlockCode) {
    return kNvBuilderBlock;
  }
  return code == kNvBuilderLegacyCode ? kNvBuilderLegacy : kNvBuilderInverse;
}

const char *nv_builder_revision(int code) {
  if (code == kNvBuilderBlockCode) {
    return kNvBuilderRevisionBlock;
  }
  return code == kNvBuilderLegacyCode ? kNvBuilderRevisionLegacy
                                      : kNvBuilderRevisionInverse;
}

int nv_builder_code() {
  const char *value = std::getenv(kNvBuilderEnv);
  if (value == nullptr || *value == '\0') {
    return kNvBuilderBlockCode;
  }
  if (std::strcmp(value, kNvBuilderBlock) == 0) {
    return kNvBuilderBlockCode;
  }
  if (std::strcmp(value, kNvBuilderLegacy) == 0) {
    return kNvBuilderLegacyCode;
  }
  if (std::strcmp(value, kNvBuilderInverse) == 0) {
    return kNvBuilderInverseCode;
  }
  throw std::runtime_error(
      "KUPL_NV_BUILDER must be \"block\", \"inverse\" or \"legacy\" "
      "(unset means \"block\"); refusing to guess which basis to build");
}

// A rank that reads a different switch than its peers builds a different basis,
// and both get normalised into the same artifact, so the choice has to be
// world-uniform: one int, one MPI_Allreduce of the bit naming this rank's loop,
// entered by every rank.  More than one bit set means the ranks disagreed.
// Nothing is reduced when no peer could disagree: a single-rank world, or a
// private one-rank communicator (an overlap patch built as a serial LatticeSet
// while MPI_COMM_WORLD is bigger), where entering MPI_COMM_WORLD would be a
// collective no other rank joins.
int nv_builder_code_global(int lattice_size) {
  const int local = nv_builder_code();
  int world_size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  if (world_size > 1 && lattice_size > 1) {
    const int mine = 1 << local;
    int seen = mine;
    MPI_Allreduce(&mine, &seen, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
    if (seen != mine) {
      std::string witnessed;
      for (int code = kNvBuilderInverseCode; code <= kNvBuilderBlockCode;
           ++code) {
        if ((seen & (1 << code)) == 0) {
          continue;
        }
        if (!witnessed.empty()) {
          witnessed += ", ";
        }
        witnessed += nv_builder_spelling(code);
      }
      throw std::runtime_error(
          "KUPL_NV_BUILDER must be identical on every MPI rank; the ranks read "
          "different values (" + witnessed +
          ") and would normalise two different null-vector bases into one "
          "artifact");
    }
  }
  return local;
}

// In-place per-coarse-block two-pass MGS used by the block-subspace null-vector
// rounds.  Identical arithmetic and index order to
// local_orthogonalize_cgs2_impl() in apply_multigrid.cpp, which is still the
// final flat->blocked conversion after the last round; intermediate rounds need
// the orthonormal columns back in the flat [column][e][x][y][z][t] layout.
template <typename Real>
void local_orthogonalize_cgs2_in_place(
    Complex<Real> *flat, int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc) {
  if (flat == nullptr || E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 ||
      Tf <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 || Xf % Xc ||
      Yf % Yc || Zf % Zc || Tf % Tc) {
    throw std::invalid_argument("invalid block-subspace CGS2 geometry");
  }
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int local_dim = e * bx * by * bz * bt;
  if (E > local_dim) {
    throw std::runtime_error(
        "block-subspace null-vector E exceeds local coarse block dimension");
  }
  const int n_blocks = Xc * Yc * Zc * Tc;
  auto block_coord = [&](int block) {
    std::array<int, 4> coordinate{};
    coordinate[3] = block % Tc;
    block /= Tc;
    coordinate[2] = block % Zc;
    block /= Zc;
    coordinate[1] = block % Yc;
    coordinate[0] = block / Yc;
    return coordinate;
  };
  auto local_coord = [&](int local) {
    std::array<int, 5> coordinate{};
    coordinate[4] = local % bt;
    local /= bt;
    coordinate[3] = local % bz;
    local /= bz;
    coordinate[2] = local % by;
    local /= by;
    coordinate[1] = local % bx;
    coordinate[0] = local / bx;
    return coordinate;
  };
  auto flat_index = [&](int vector, int block, int local) {
    const auto block_xyz = block_coord(block);
    const auto local_exyzt = local_coord(local);
    std::size_t index = static_cast<std::size_t>(vector);
    index = index * e + local_exyzt[0];
    index = index * Xf + (block_xyz[0] * bx + local_exyzt[1]);
    index = index * Yf + (block_xyz[1] * by + local_exyzt[2]);
    index = index * Zf + (block_xyz[2] * bz + local_exyzt[3]);
    return index * Tf + (block_xyz[3] * bt + local_exyzt[4]);
  };
  std::atomic<int> failed{0};
  const Real threshold =
      std::numeric_limits<Real>::epsilon() *
      static_cast<Real>(local_dim > E ? local_dim : E);
#pragma omp parallel
  {
    std::vector<Complex<Real>> work(static_cast<std::size_t>(local_dim));
    std::vector<Complex<Real>> orthonormal(
        static_cast<std::size_t>(E) * local_dim);
#pragma omp for schedule(static)
    for (int block = 0; block < n_blocks; ++block) {
      for (int column = 0; column < E; ++column) {
        for (int local = 0; local < local_dim; ++local) {
          work[static_cast<std::size_t>(local)] =
              flat[flat_index(column, block, local)];
        }
        for (int pass = 0; pass < 2; ++pass) {
          for (int previous = 0; previous < column; ++previous) {
            Complex<Real> coefficient(0, 0);
            for (int local = 0; local < local_dim; ++local) {
              coefficient += std::conj(
                  orthonormal[static_cast<std::size_t>(previous) * local_dim +
                              local]) *
                  work[static_cast<std::size_t>(local)];
            }
            for (int local = 0; local < local_dim; ++local) {
              work[static_cast<std::size_t>(local)] -=
                  coefficient *
                  orthonormal[static_cast<std::size_t>(previous) * local_dim +
                              local];
            }
          }
        }
        Real norm2 = 0;
        for (const auto &value : work) {
          norm2 += std::norm(value);
        }
        if (!std::isfinite(norm2) || norm2 <= threshold * threshold) {
          failed.store(1);
          for (int local = 0; local < local_dim; ++local) {
            orthonormal[static_cast<std::size_t>(column) * local_dim + local] =
                Complex<Real>(0, 0);
          }
          continue;
        }
        const Real norm = std::sqrt(norm2);
        for (int local = 0; local < local_dim; ++local) {
          orthonormal[static_cast<std::size_t>(column) * local_dim + local] =
              work[static_cast<std::size_t>(local)] / norm;
        }
      }
      for (int column = 0; column < E; ++column) {
        for (int local = 0; local < local_dim; ++local) {
          flat[flat_index(column, block, local)] =
              orthonormal[static_cast<std::size_t>(column) * local_dim + local];
        }
      }
    }
  }
  if (failed.load() != 0) {
    throw std::runtime_error(
        "block-subspace local orthogonalization lost a column norm");
  }
}

template <typename Real>
std::array<Complex<Real>, 2>
global_norm_dot_pair(const Complex<Real> *left, const Complex<Real> *right,
                     int64_t count, MPI_Comm comm, bool distributed) {
  Real left_sum = 0;
  Real mixed_real_sum = 0;
  Real mixed_imag_sum = 0;
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : left_sum, mixed_real_sum, mixed_imag_sum)
  for (int64_t index = 0; index < count; ++index) {
    const Complex<Real> &a = left[index];
    const Complex<Real> &b = right[index];
    left_sum += a.real() * a.real() + a.imag() * a.imag();
    mixed_real_sum += a.real() * b.real() + a.imag() * b.imag();
    mixed_imag_sum += a.real() * b.imag() - a.imag() * b.real();
  }
  const Real local[3] = {left_sum, mixed_real_sum, mixed_imag_sum};
  if (!distributed) {
    return {Complex<Real>(local[0], 0),
            Complex<Real>(local[1], local[2])};
  }
  Real global[3] = {0, 0, 0};
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Allreduce(local, global, 3, type, MPI_SUM, comm);
  return {Complex<Real>(global[0], 0), Complex<Real>(global[1], global[2])};
}

// One fused reduction for the c64 Krylov vectors of the mixed-precision
// Clover BiCGStab: norms of both operands plus (left, right).  The vectors are
// single precision but every accumulator and the returned scalars are double:
// the reduction cost is negligible next to the c64 matvec, and the recurrence
// scalars must not inherit float rounding on top of the sloppy residual.  This
// mirrors QUDA's BiCGstab, whose scalar type is double even when
// precision_sloppy is single.  Three such calls per iteration reproduce QUDA's
// (r0,v), (t, t)+(t, r) and (r0, r)+(r, r) reductions.
struct MixedPair {
  double left_norm2 = 0;
  double right_norm2 = 0;
  double dot_real = 0;
  double dot_imag = 0;
};

template <typename SloppyReal>
MixedPair mixed_norm_dot_pair(const Complex<SloppyReal> *left,
                              const Complex<SloppyReal> *right, int64_t count,
                              MPI_Comm comm, bool distributed) {
  double left_sum = 0;
  double right_sum = 0;
  double real_sum = 0;
  double imag_sum = 0;
  const int64_t chunk = omp_chunk<SloppyReal>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : left_sum, right_sum, real_sum, imag_sum)
  for (int64_t index = 0; index < count; ++index) {
    const Complex<SloppyReal> &a = left[index];
    const Complex<SloppyReal> &b = right[index];
    const double ar = static_cast<double>(a.real());
    const double ai = static_cast<double>(a.imag());
    const double br = static_cast<double>(b.real());
    const double bi = static_cast<double>(b.imag());
    left_sum += ar * ar + ai * ai;
    right_sum += br * br + bi * bi;
    real_sum += ar * br + ai * bi;
    imag_sum += ar * bi - ai * br;
  }
  if (!distributed) {
    return {left_sum, right_sum, real_sum, imag_sum};
  }
  const double local[4] = {left_sum, right_sum, real_sum, imag_sum};
  double global[4] = {0, 0, 0, 0};
  MPI_Allreduce(local, global, 4, MPI_DOUBLE, MPI_SUM, comm);
  return {global[0], global[1], global[2], global[3]};
}

} // namespace

template <typename Real>
Complex<Real> LatticeSet<Real>::global_dot(const Complex<Real> *left,
                                           const Complex<Real> *right,
                                           int64_t count) const {
  static const bool profile_opt = std::getenv("KUPL_PROFILE_OPT") != nullptr;
  const auto profile_start = std::chrono::steady_clock::now();
  auto profile_finish = [&](Complex<Real> value) {
    if (profile_opt) {
      prof_opt_reduce_seconds_ +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        profile_start)
              .count();
      ++prof_opt_reduce_calls_;
    }
    return value;
  };
  Real real_sum = 0;
  Real imag_sum = 0;
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : real_sum, imag_sum)
  for (int64_t index = 0; index < count; ++index) {
    const Complex<Real> &a = left[index];
    const Complex<Real> &b = right[index];
    real_sum += a.real() * b.real() + a.imag() * b.imag();
    imag_sum += a.real() * b.imag() - a.imag() * b.real();
  }
  const Real local[2] = {real_sum, imag_sum};
  if (geometry_.size == 1) {
    return profile_finish(Complex<Real>(local[0], local[1]));
  }
  Real global[2] = {0, 0};
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  MPI_Allreduce(local, global, 2, type, MPI_SUM, geometry_.comm);
  return profile_finish(Complex<Real>(global[0], global[1]));
}

template <typename Real>
Real LatticeSet<Real>::global_norm2(const Complex<Real> *field,
                                    int64_t count) const {
  static const bool profile_opt = std::getenv("KUPL_PROFILE_OPT") != nullptr;
  const auto profile_start = std::chrono::steady_clock::now();
  auto profile_finish = [&](Real value) {
    if (profile_opt) {
      prof_opt_reduce_seconds_ +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        profile_start)
              .count();
      ++prof_opt_reduce_calls_;
    }
    return value;
  };
  Real local = 0;
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : local)
  for (int64_t index = 0; index < count; ++index) {
    local += std::norm(field[index]);
  }
  if (geometry_.size == 1) {
    return profile_finish(local);
  }
  Real global = 0;
  const MPI_Datatype type =
      sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
  const int mpi_rc =
      MPI_Allreduce(&local, &global, 1, type, MPI_SUM, geometry_.comm);
  if (mpi_rc != MPI_SUCCESS) {
    // A failed global reduction must never read as a converged solve; report
    // it with the rank and the library error string instead of silently
    // returning the zero-initialised output buffer.
    char message[MPI_MAX_ERROR_STRING] = {0};
    int length = 0;
    MPI_Error_string(mpi_rc, message, &length);
    std::fprintf(stderr,
                 "PYQCU::KUPL::MPI_ERROR:\n rank=%d call=Allreduce rc=%d "
                 "%.*s local=%.9g comm=%p\n",
                 geometry_.rank, mpi_rc, length, message,
                 static_cast<double>(local),
                 static_cast<const void *>(geometry_.comm));
    std::fflush(stderr);
  }
  return profile_finish(global);
}

template <typename Real>
void LatticeSet<Real>::global_norm_and_dot(const Complex<Real> *left,
                                           const Complex<Real> *right,
                                           int64_t count, Real *norm2,
                                           Complex<Real> *dot) const {
  static const bool profile_opt = std::getenv("KUPL_PROFILE_OPT") != nullptr;
  const auto profile_start = std::chrono::steady_clock::now();
  Real norm_local = 0;
  Real real_sum = 0;
  Real imag_sum = 0;
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk) reduction(+ : norm_local, real_sum, imag_sum)
  for (int64_t index = 0; index < count; ++index) {
    const Complex<Real> &a = left[index];
    const Complex<Real> &b = right[index];
    norm_local += std::norm(b);
    real_sum += a.real() * b.real() + a.imag() * b.imag();
    imag_sum += a.real() * b.imag() - a.imag() * b.real();
  }
  if (geometry_.size > 1) {
    const Real local[3] = {norm_local, real_sum, imag_sum};
    Real global[3] = {0, 0, 0};
    const MPI_Datatype type =
        sizeof(Real) == sizeof(float) ? MPI_FLOAT : MPI_DOUBLE;
    MPI_Allreduce(local, global, 3, type, MPI_SUM, geometry_.comm);
    norm_local = global[0];
    real_sum = global[1];
    imag_sum = global[2];
  }
  *norm2 = norm_local;
  *dot = Complex<Real>(real_sum, imag_sum);
  if (profile_opt) {
    prof_opt_reduce_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      profile_start)
            .count();
    ++prof_opt_reduce_calls_;
  }
}

template <typename Real>
void LatticeSet<Real>::apply_full_operator(
    const Complex<Real> *input, Complex<Real> *output,
    const std::array<const Complex<Real> *, 2> &clover,
    Complex<Real> *scratch) {
  const int64_t vectors = geometry_.parity_vectors;
  for (int parity = 0; parity < 2; ++parity) {
    const int other = 1 - parity;
    const Complex<Real> *source =
        input + static_cast<std::size_t>(other) * vectors;
    Complex<Real> *destination =
        output + static_cast<std::size_t>(parity) * vectors;
    bare_dslash(scratch, source, parity);
    const Complex<Real> *onsite =
        input + static_cast<std::size_t>(parity) * vectors;
    apply_clover_onsite(onsite, clover[static_cast<std::size_t>(parity)],
                        destination, scratch, kappa(), false);
    if (parity == 0 && std::getenv("KUPL_DEBUG_OPERATOR") != nullptr) {
      log("OPERATOR", "source=(%g,%g) dslash=(%g,%g) result=(%g,%g)",
          static_cast<double>(source[0].real()),
          static_cast<double>(source[0].imag()),
          static_cast<double>(scratch[0].real()),
          static_cast<double>(scratch[0].imag()),
          static_cast<double>(destination[0].real()),
          static_cast<double>(destination[0].imag()));
    }
  }
}

template <typename Real>
template <typename Operator>
void LatticeSet<Real>::solve_compact_bistabcg(
    Complex<Real> *solution, const Complex<Real> *rhs, int64_t count,
    Operator &&apply_operator, const char *label,
    Real relative_tolerance, int max_iter_override) {
  using C = Complex<Real>;
  ensure_solver_scratch();
  const int64_t chunk = omp_chunk<Real>(count);
  const Real solve_tolerance =
      relative_tolerance > Real(0) ? relative_tolerance : atol();
  const Real rhs_norm = std::sqrt(global_norm2(rhs, count));
  const Real recurrence_tolerance =
      std::max(solve_tolerance,
               std::numeric_limits<Real>::epsilon() * Real(4)) *
      rhs_norm;
  const Real acceptance_tolerance =
      std::max(solve_tolerance, residual_floor()) * rhs_norm;
  static const bool solve_debug =
      std::getenv("KUPL_DEBUG_SOLVE") != nullptr;
  if (solve_debug) {
    std::fprintf(stderr,
                 "PYQCU::KUPL::SOLVE_DEBUG:\n label=%s count=%lld "
                 "rhs_norm=%.9g tol=%.9g rec=%.9g acc=%.9g\n",
                 label, static_cast<long long>(count),
                 static_cast<double>(rhs_norm), static_cast<double>(solve_tolerance),
                 static_cast<double>(recurrence_tolerance),
                 static_cast<double>(acceptance_tolerance));
    std::fflush(stderr);
  }
  if (rhs_norm == Real(0)) {
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      solution[index] = C(0);
    }
    last_iterations_ = 0;
    return;
  }
  // An explicit override lets setup-time probes (null-vector inverse
  // iteration) carry their own iteration budget instead of inheriting the
  // outer solve's --max-iter (H3: L32 probes starved at 20).
  const int max_iterations =
      max_iter_override > 0 ? max_iter_override
                            : parameters_.get(kMaxIter);
  if (solve_tolerance <= Real(0) || max_iterations <= 0) {
    throw std::runtime_error(std::string(label) +
                             ": invalid atol/max_iter configuration");
  }

  apply_operator(solution, v_.data());
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    r_[static_cast<std::size_t>(index)] =
        rhs[index] - v_[static_cast<std::size_t>(index)];
    rhat_[static_cast<std::size_t>(index)] =
        r_[static_cast<std::size_t>(index)];
    p_[static_cast<std::size_t>(index)] = C(0);
    v_[static_cast<std::size_t>(index)] = C(0);
  }

  C rho_old(1);
  C alpha(1);
  C omega(1);
  last_iterations_ = 0;
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    Real residual_norm2 = 0;
    C rho;
    global_norm_and_dot(rhat_.data(), r_.data(), count, &residual_norm2, &rho);
    const Real residual = std::sqrt(residual_norm2);
    if (solve_debug && iteration == 0) {
      std::fprintf(stderr,
                   "PYQCU::KUPL::SOLVE_DEBUG:\n label=%s iter=0 residual=%.9g "
                   "rec_tol=%.9g\n",
                   label, static_cast<double>(residual),
                   static_cast<double>(recurrence_tolerance));
      std::fflush(stderr);
    }
    if (residual <= recurrence_tolerance) {
      last_iterations_ = iteration;
      break;
    }
    if (std::abs(rho) <= std::numeric_limits<Real>::min() ||
        std::abs(omega) <= std::numeric_limits<Real>::min()) {
      throw std::runtime_error(std::string(label) +
                               ": BiStabCG scalar breakdown");
    }
    const C beta = (rho / rho_old) * (alpha / omega);
#pragma omp parallel for simd schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      p_[static_cast<std::size_t>(index)] =
          r_[static_cast<std::size_t>(index)] +
          multiply_complex(
              beta, p_[static_cast<std::size_t>(index)] -
                        multiply_complex(
                            omega, v_[static_cast<std::size_t>(index)]));
    }

    apply_operator(p_.data(), v_.data());
    const C rhat_v = global_dot(rhat_.data(), v_.data(), count);
    if (std::abs(rhat_v) <= std::numeric_limits<Real>::min()) {
      throw std::runtime_error(std::string(label) +
                               ": BiStabCG alpha breakdown");
    }
    alpha = rho / rhat_v;
#pragma omp parallel for simd schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      s_[static_cast<std::size_t>(index)] =
          r_[static_cast<std::size_t>(index)] -
          multiply_complex(alpha,
                           v_[static_cast<std::size_t>(index)]);
    }
    if (std::sqrt(global_norm2(s_.data(), count)) <=
        recurrence_tolerance) {
#pragma omp parallel for simd schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        solution[index] += multiply_complex(
            alpha, p_[static_cast<std::size_t>(index)]);
        r_[static_cast<std::size_t>(index)] =
            s_[static_cast<std::size_t>(index)];
      }
      last_iterations_ = iteration + 1;
      break;
    }

    apply_operator(s_.data(), t_.data());
    C tt(0);
    C t_s(0);
    if (fused_bicg_dots_enabled()) {
      const auto pair = global_norm_dot_pair(
          t_.data(), s_.data(), count, geometry_.comm, geometry_.size > 1);
      tt = pair[0];
      t_s = pair[1];
    } else {
      tt = global_dot(t_.data(), t_.data(), count);
      t_s = global_dot(t_.data(), s_.data(), count);
    }
    if (std::abs(tt) <= std::numeric_limits<Real>::min()) {
      throw std::runtime_error(std::string(label) +
                               ": BiStabCG omega breakdown");
    }
    omega = t_s / tt;
#pragma omp parallel for simd schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      solution[index] +=
          multiply_complex(alpha,
                           p_[static_cast<std::size_t>(index)]) +
          multiply_complex(omega,
                           s_[static_cast<std::size_t>(index)]);
      r_[static_cast<std::size_t>(index)] =
          s_[static_cast<std::size_t>(index)] -
          multiply_complex(omega,
                           t_[static_cast<std::size_t>(index)]);
    }
    rho_old = rho;
    last_iterations_ = iteration + 1;
  }

  apply_operator(solution, v_.data());
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    r_[static_cast<std::size_t>(index)] =
        rhs[index] - v_[static_cast<std::size_t>(index)];
  }
  const Real true_residual =
      std::sqrt(global_norm2(r_.data(), count));
  log(label,
      "iterations=%d residual=%g recurrence_tolerance=%g "
      "acceptance_tolerance=%g relative=%g",
      last_iterations_, static_cast<double>(true_residual),
      static_cast<double>(recurrence_tolerance),
      static_cast<double>(acceptance_tolerance),
      static_cast<double>(true_residual / rhs_norm));
  if (!std::isfinite(true_residual) ||
      true_residual > acceptance_tolerance) {
    throw std::runtime_error(std::string(label) +
                             ": non-finite or out-of-tolerance true residual");
  }
}

template <typename Real>
template <typename Operator>
void LatticeSet<Real>::solve_compact_cg(
    Complex<Real> *solution, const Complex<Real> *rhs, int64_t count,
    Operator &&apply_operator, const char *label, Real relative_tolerance) {
  using C = Complex<Real>;
  ensure_solver_scratch();
  const int64_t chunk = omp_chunk<Real>(count);
  const Real rhs_norm = std::sqrt(global_norm2(rhs, count));
  const Real recurrence_tolerance =
      std::max(relative_tolerance,
               std::numeric_limits<Real>::epsilon() * Real(4)) *
      rhs_norm;
  const Real acceptance_tolerance =
      std::max(relative_tolerance, residual_floor()) * rhs_norm;
  if (rhs_norm == Real(0)) {
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      solution[index] = C(0);
    }
    last_iterations_ = 0;
    return;
  }
  if (atol() <= Real(0) || parameters_.get(kMaxIter) <= 0) {
    throw std::runtime_error(std::string(label) +
                             ": invalid atol/max_iter configuration");
  }

  apply_operator(solution, v_.data());
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    r_[static_cast<std::size_t>(index)] =
        rhs[index] - v_[static_cast<std::size_t>(index)];
    p_[static_cast<std::size_t>(index)] =
        r_[static_cast<std::size_t>(index)];
  }
  Real rho = global_norm2(r_.data(), count);
  last_iterations_ = 0;
  const int max_iterations = parameters_.get(kMaxIter);
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    if (std::sqrt(rho) <= recurrence_tolerance) {
      last_iterations_ = iteration;
      break;
    }
    apply_operator(p_.data(), v_.data());
    const C denominator = global_dot(p_.data(), v_.data(), count);
    if (std::abs(denominator) <= std::numeric_limits<Real>::min()) {
      throw std::runtime_error(std::string(label) +
                               ": CG alpha breakdown");
    }
    const C alpha = C(rho, 0) / denominator;
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      solution[index] += multiply_complex(
          alpha, p_[static_cast<std::size_t>(index)]);
      r_[static_cast<std::size_t>(index)] -=
          multiply_complex(alpha,
                           v_[static_cast<std::size_t>(index)]);
    }
    const Real rho_next = global_norm2(r_.data(), count);
    if (rho <= std::numeric_limits<Real>::min()) {
      throw std::runtime_error(std::string(label) +
                               ": CG beta breakdown");
    }
    const Real beta = rho_next / rho;
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < count; ++index) {
      p_[static_cast<std::size_t>(index)] =
          r_[static_cast<std::size_t>(index)] +
          beta * p_[static_cast<std::size_t>(index)];
    }
    rho = rho_next;
    last_iterations_ = iteration + 1;
  }

  apply_operator(solution, v_.data());
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    r_[static_cast<std::size_t>(index)] =
        rhs[index] - v_[static_cast<std::size_t>(index)];
  }
  const Real true_residual =
      std::sqrt(global_norm2(r_.data(), count));
  log(label,
      "iterations=%d residual=%g recurrence_tolerance=%g "
      "acceptance_tolerance=%g relative=%g",
      last_iterations_, static_cast<double>(true_residual),
      static_cast<double>(recurrence_tolerance),
      static_cast<double>(acceptance_tolerance),
      static_cast<double>(true_residual / rhs_norm));
  if (!std::isfinite(true_residual) ||
      true_residual > acceptance_tolerance) {
    throw std::runtime_error(std::string(label) +
                             ": non-finite or out-of-tolerance true residual");
  }
}

template <typename Real>
void LatticeSet<Real>::prepare_clover_schur(
    Complex<Real> *compact_rhs, const Complex<Real> *full_rhs, int parity,
    const std::array<const Complex<Real> *, 2> &inverse) {
  const int other = 1 - parity;
  ensure_solver_scratch();
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
  const Complex<Real> *rhs_other =
      full_rhs + static_cast<std::size_t>(other) * vectors;
  const Complex<Real> *rhs_target =
      full_rhs + static_cast<std::size_t>(parity) * vectors;
  apply_clover_onsite(rhs_other, inverse[static_cast<std::size_t>(other)],
                      work_b_.data(), nullptr, Real(0), false);
  bare_dslash(work_c_.data(), work_b_.data(), parity);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    compact_rhs[index] =
        rhs_target[index] + kappa() * work_c_[static_cast<std::size_t>(index)];
  }
}

template <typename Real>
void LatticeSet<Real>::reconstruct_clover_schur(
    Complex<Real> *full_out, const Complex<Real> *full_rhs,
    const Complex<Real> *target_solution, int parity,
    const std::array<const Complex<Real> *, 2> &inverse) {
  const int other = 1 - parity;
  ensure_solver_scratch();
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
  Complex<Real> *out_target =
      full_out + static_cast<std::size_t>(parity) * vectors;
  Complex<Real> *out_other =
      full_out + static_cast<std::size_t>(other) * vectors;
  const Complex<Real> *rhs_other =
      full_rhs + static_cast<std::size_t>(other) * vectors;
  if (out_target != target_solution) {
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < vectors; ++index) {
      out_target[index] = target_solution[index];
    }
  }
  bare_dslash(work_a_.data(), target_solution, other);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    work_b_[static_cast<std::size_t>(index)] =
        rhs_other[index] + kappa() * work_a_[static_cast<std::size_t>(index)];
  }
  apply_clover_onsite(
      work_b_.data(), inverse[static_cast<std::size_t>(other)], out_other,
      nullptr, Real(0), false);
}

template <typename Real>
void LatticeSet<Real>::reconstruct_wilson(Complex<Real> *full_output,
                                          const Complex<Real> *full_input,
                                          int parity) {
  const int other = 1 - parity;
  ensure_solver_scratch();
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
  Complex<Real> *target =
      full_output + static_cast<std::size_t>(parity) * vectors;
  Complex<Real> *other_output =
      full_output + static_cast<std::size_t>(other) * vectors;
  const Complex<Real> *other_rhs =
      full_input + static_cast<std::size_t>(other) * vectors;
  bare_dslash(work_a_.data(), target, other);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    other_output[index] =
        other_rhs[index] + kappa() * work_a_[static_cast<std::size_t>(index)];
  }
}

template <typename Real>
Real LatticeSet<Real>::check_wilson_full_residual(
    Complex<Real> *full_output, const Complex<Real> *full_input,
    const char *label) {
  ensure_solver_scratch();
  const int64_t full_vectors = geometry_.parity_vectors * 2;
  const int64_t chunk = omp_chunk<Real>(full_vectors);
  apply_full_wilson_operator(full_output, tmp_b_.data(), tmp_a_.data());
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < full_vectors; ++index) {
    bp_[static_cast<std::size_t>(index)] =
        full_input[index] - tmp_b_[static_cast<std::size_t>(index)];
  }
  const Real rhs_norm = std::sqrt(global_norm2(full_input, full_vectors));
  const Real residual = std::sqrt(global_norm2(bp_.data(), full_vectors));
  const Real tolerance =
      std::max(atol(), residual_floor()) * rhs_norm;
  log(label, "full_true_residual=%g rhs_norm=%g relative=%g",
      static_cast<double>(residual), static_cast<double>(rhs_norm),
      static_cast<double>(residual / std::max(rhs_norm, Real(1))));
  if (residual > tolerance) {
    throw std::runtime_error(std::string(label) +
                             ": full true residual exceeds tolerance");
  }
  return residual;
}

template <typename Real>
void LatticeSet<Real>::solve_wilson_bistabcg(
    Complex<Real> *full_output, const Complex<Real> *full_input) {
  ensure_solver_scratch();
  const int parity = target_parity();
  const int other = 1 - parity;
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
  const Complex<Real> *rhs_target =
      full_input + static_cast<std::size_t>(parity) * vectors;
  const Complex<Real> *rhs_other =
      full_input + static_cast<std::size_t>(other) * vectors;
  Complex<Real> *target =
      full_output + static_cast<std::size_t>(parity) * vectors;
  // KUPL_DEBUG_SOLVE stage probes (local, serial norms, no collectives):
  // they separate a wrong source pointer / empty slab from a failed global
  // reduction.  Used to root-cause the 2-node iterations=0 failure; inert
  // in production because the env flag defaults off.
  const bool solve_debug = std::getenv("KUPL_DEBUG_SOLVE") != nullptr;
  auto serial_norm2 = [](const Complex<Real> *field, int64_t count) {
    Real sum = 0;
    for (int64_t index = 0; index < count; ++index) {
      sum += std::norm(field[index]);
    }
    return sum;
  };
  if (solve_debug) {
    std::fprintf(stderr,
                 "PYQCU::KUPL::STAGE_DEBUG:\n rank=%d stage=pre-fill "
                 "rhs_other=%.9g work_a=%.9g\n",
                 geometry_.rank,
                 static_cast<double>(serial_norm2(rhs_other, vectors)),
                 static_cast<double>(serial_norm2(work_a_.data(), vectors)));
    std::fflush(stderr);
  }
  if (parameters_.get(kUseInitialGuess) == 0) {
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < vectors; ++index) {
      target[index] = Complex<Real>(0);
    }
  }

#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    work_a_[static_cast<std::size_t>(index)] = rhs_other[index];
  }
  if (solve_debug) {
    std::fprintf(stderr,
                 "PYQCU::KUPL::STAGE_DEBUG:\n rank=%d stage=post-fill "
                 "work_a=%.9g\n",
                 geometry_.rank,
                 static_cast<double>(serial_norm2(work_a_.data(), vectors)));
    std::fflush(stderr);
  }
  bare_dslash(work_b_.data(), work_a_.data(), parity);
  if (solve_debug) {
    std::fprintf(stderr,
                 "PYQCU::KUPL::STAGE_DEBUG:\n rank=%d stage=post-dslash "
                 "work_a=%.9g work_b=%.9g global_src=%.9g\n",
                 geometry_.rank,
                 static_cast<double>(serial_norm2(work_a_.data(), vectors)),
                 static_cast<double>(serial_norm2(work_b_.data(), vectors)),
                 static_cast<double>(global_norm2(work_a_.data(), vectors)));
    std::fflush(stderr);
  }
  if (std::getenv("KUPL_DEBUG_SOLVE") != nullptr) {
    const Real source_norm = std::sqrt(global_norm2(work_a_.data(), vectors));
    const Real target_norm = std::sqrt(global_norm2(rhs_target, vectors));
    const Real dslash_norm = std::sqrt(global_norm2(work_b_.data(), vectors));
    std::fprintf(stderr,
                 "PYQCU::KUPL::SOLVE_DEBUG:\n source_norm=%.9g "
                 "rhs_target_norm=%.9g dslash_norm=%.9g\n",
                 static_cast<double>(source_norm),
                 static_cast<double>(target_norm),
                 static_cast<double>(dslash_norm));
    std::fflush(stderr);
  }
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    bp_[static_cast<std::size_t>(index)] =
        rhs_target[index] + kappa() * work_b_[static_cast<std::size_t>(index)];
  }
  solve_compact_bistabcg(
      target, bp_.data(), vectors,
      [this, parity](const Complex<Real> *input, Complex<Real> *output) {
        apply_wilson_schur(input, output, parity, work_b_.data(),
                           work_c_.data());
      },
      "WILSON_BISTABCG", Real(0.1) * atol());
  reconstruct_wilson(full_output, full_input, parity);
  (void)check_wilson_full_residual(full_output, full_input,
                                   "WILSON_BISTABCG");
}

template <typename Real>
void LatticeSet<Real>::solve_wilson_cg(Complex<Real> *full_output,
                                       const Complex<Real> *full_input) {
  ensure_solver_scratch();
  const int parity = target_parity();
  const int other = 1 - parity;
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
  const Complex<Real> *rhs_target =
      full_input + static_cast<std::size_t>(parity) * vectors;
  const Complex<Real> *rhs_other =
      full_input + static_cast<std::size_t>(other) * vectors;
  Complex<Real> *target =
      full_output + static_cast<std::size_t>(parity) * vectors;
  if (parameters_.get(kUseInitialGuess) == 0) {
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < vectors; ++index) {
      target[index] = Complex<Real>(0);
    }
  }

#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    work_a_[static_cast<std::size_t>(index)] = rhs_other[index];
  }
  bare_dslash(work_b_.data(), work_a_.data(), parity);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    bp_[static_cast<std::size_t>(index)] =
        rhs_target[index] + kappa() * work_b_[static_cast<std::size_t>(index)];
  }
  apply_wilson_schur_dagger(bp_.data(), tmp_a_.data(), parity,
                            work_b_.data(), work_c_.data());
  solve_compact_cg(
      target, tmp_a_.data(), vectors,
      [this, parity](const Complex<Real> *input, Complex<Real> *output) {
        apply_wilson_cg_dslash(input, output, parity);
      },
      "WILSON_CG_NORMAL", Real(0.01) * atol());
  reconstruct_wilson(full_output, full_input, parity);
  (void)check_wilson_full_residual(full_output, full_input, "WILSON_CG");
}

template <typename Real>
bool LatticeSet<Real>::mixed_clover_enabled() const {
  if constexpr (sizeof(Real) != sizeof(double)) {
    // c64 is already the sloppy precision; there is nothing to mix down to.
    return false;
  } else {
    // Read on every solve instead of caching in a static: the Python driver
    // toggles the mode between timed samples in one process, and the default
    // (unset) must keep the c128 path bit-identical.
    return env_enabled("KUPL_CLOVER_MIXED");
  }
}

template <typename Real>
void LatticeSet<Real>::ensure_mixed_precision_state(
    const Complex<Real> *gauge,
    const std::array<const Complex<Real> *, 2> &clover,
    const std::array<const Complex<Real> *, 2> &inverse, int parity) {
  if constexpr (sizeof(Real) == sizeof(double)) {
    using S = Complex<float>;
    if (gauge == nullptr) {
      throw std::runtime_error("mixed Clover solve received a null gauge");
    }
    const int64_t half_sites = geometry_.half_sites;
    const int64_t gauge_count =
        static_cast<int64_t>(2 * kColor * kColor * kDim) * half_sites;
    const int64_t onsite_count = static_cast<int64_t>(kOnsite) * half_sites;
    sloppy_gauge_.resize(static_cast<std::size_t>(gauge_count));
    sloppy_clover_.resize(static_cast<std::size_t>(onsite_count));
    sloppy_inverse_.resize(static_cast<std::size_t>(onsite_count));
    // Only clover[parity] and inverse[1-parity] are read by apply_schur();
    // converting the other two would double the mirror for nothing.
    const Complex<Real> *source_clover =
        clover[static_cast<std::size_t>(parity)];
    const Complex<Real> *source_inverse =
        inverse[static_cast<std::size_t>(1 - parity)];
    if (source_clover == nullptr || source_inverse == nullptr) {
      throw std::runtime_error("mixed Clover solve received a null onsite");
    }
    const int64_t gauge_chunk = omp_chunk<float>(gauge_count);
    const int64_t onsite_chunk = omp_chunk<float>(onsite_count);
#pragma omp parallel for schedule(static, gauge_chunk)
    for (int64_t index = 0; index < gauge_count; ++index) {
      const Complex<Real> &value = gauge[index];
      sloppy_gauge_[static_cast<std::size_t>(index)] = S(
          static_cast<float>(value.real()), static_cast<float>(value.imag()));
    }
#pragma omp parallel for schedule(static, onsite_chunk)
    for (int64_t index = 0; index < onsite_count; ++index) {
      const Complex<Real> &term = source_clover[index];
      const Complex<Real> &inv = source_inverse[index];
      sloppy_clover_[static_cast<std::size_t>(index)] = S(
          static_cast<float>(term.real()), static_cast<float>(term.imag()));
      sloppy_inverse_[static_cast<std::size_t>(index)] = S(
          static_cast<float>(inv.real()), static_cast<float>(inv.imag()));
    }
    if (mixed_r_.size() != static_cast<std::size_t>(geometry_.parity_vectors)) {
      for (auto *field :
           {&mixed_r_, &mixed_rhat_, &mixed_p_, &mixed_v_, &mixed_t_}) {
        field->resize(static_cast<std::size_t>(geometry_.parity_vectors));
      }
    }
    if (!sloppy_set_) {
      std::array<int32_t, kParamsSize> params = parameters_.ints;
      params[kDataType] = kLatC64;
      std::array<float, kArgvSize> argv{};
      for (int index = 0; index < kArgvSize; ++index) {
        argv[static_cast<std::size_t>(index)] =
            static_cast<float>(parameters_.reals[static_cast<std::size_t>(index)]);
      }
      // c64 kappa must match the c128 operator: choose the float mass whose
      // kappa is nearest the double one instead of rounding mass directly.
      const double kappa64 =
          1.0 / (2.0 * static_cast<double>(parameters_.reals[kMass]) + 8.0);
      argv[kMass] = static_cast<float>((1.0 / kappa64 - 8.0) / 2.0);
      sloppy_set_ = make_lattice_set(
          params.data(), static_cast<const void *>(argv.data()),
          set_ptrs_table_.data());
      log("CLOVER_MIXED",
          "sloppy_set_ready=1 c64_gauge=%lld c64_onsite=%lld c64_vectors=%lld",
          static_cast<long long>(gauge_count),
          static_cast<long long>(onsite_count),
          static_cast<long long>(geometry_.parity_vectors));
    }
  }
}

template <typename Real>
void LatticeSet<Real>::solve_clover_mixed(
    Complex<Real> *target, const Complex<Real> *compact_rhs, int parity,
    const std::array<const Complex<Real> *, 2> &clover,
    const std::array<const Complex<Real> *, 2> &inverse,
    Real relative_tolerance) {
  using C = Complex<Real>;
  using S = Complex<float>;
  using Scalar = std::complex<double>;
  if constexpr (sizeof(Real) == sizeof(double)) {
    const int64_t count = geometry_.parity_vectors;
    const int64_t chunk = omp_chunk<float>(count);
    const int64_t chunk_double = omp_chunk<Real>(count);
    const bool distributed = geometry_.size > 1;
    if (sloppy_set_ == nullptr || sloppy_gauge_.empty() ||
        sloppy_clover_.empty() || sloppy_inverse_.empty()) {
      throw std::runtime_error(
          "mixed Clover solve used before ensure_mixed_precision_state");
    }
    const Real rhs_norm = std::sqrt(global_norm2(compact_rhs, count));
    if (rhs_norm == Real(0)) {
#pragma omp parallel for schedule(static, chunk_double)
      for (int64_t index = 0; index < count; ++index) {
        target[index] = C(0);
      }
      last_iterations_ = 0;
      return;
    }
    const Real recurrence_tolerance =
        std::max(relative_tolerance,
                 std::numeric_limits<Real>::epsilon() * Real(4)) *
        rhs_norm;
    const Real acceptance_tolerance =
        std::max(relative_tolerance, residual_floor()) * rhs_norm;
    const double delta = positive_env_double("KUPL_CLOVER_MIXED_DELTA", 1.0e-1);

    // The Schur operator on the c64 mirror.  The two unused clover slots point
    // at the converted arrays; apply_schur() reads clover[parity] and
    // inverse[1-parity] only.
    const std::array<const S *, 2> sloppy_clover_ptrs = {
        parity == 0 ? sloppy_clover_.data() : sloppy_inverse_.data(),
        parity == 1 ? sloppy_clover_.data() : sloppy_inverse_.data()};
    const std::array<const S *, 2> sloppy_inverse_ptrs = {
        (1 - parity) == 0 ? sloppy_inverse_.data() : sloppy_clover_.data(),
        (1 - parity) == 1 ? sloppy_inverse_.data() : sloppy_clover_.data()};
    const auto apply_sloppy = [&](const S *input, S *output) {
      sloppy_set_->clover_bistabcg_dslash(
          output, input, sloppy_gauge_.data(),
          sloppy_clover_ptrs[0], sloppy_clover_ptrs[1],
          sloppy_inverse_ptrs[0], sloppy_inverse_ptrs[1]);
    };

    const bool warm = parameters_.get(kUseInitialGuess) != 0;
    if (warm) {
      apply_schur(target, work_a_.data(), parity, clover, inverse,
                  tmp_a_.data(), tmp_b_.data());
#pragma omp parallel for schedule(static, chunk_double)
      for (int64_t index = 0; index < count; ++index) {
        work_b_[static_cast<std::size_t>(index)] =
            compact_rhs[index] - work_a_[static_cast<std::size_t>(index)];
      }
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const C &value = work_b_[static_cast<std::size_t>(index)];
        mixed_r_[static_cast<std::size_t>(index)] = S(
            static_cast<float>(value.real()), static_cast<float>(value.imag()));
      }
    } else {
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const C &value = compact_rhs[index];
        mixed_r_[static_cast<std::size_t>(index)] = S(
            static_cast<float>(value.real()), static_cast<float>(value.imag()));
      }
    }
    std::copy(mixed_r_.begin(), mixed_r_.begin() + count,
              mixed_rhat_.begin());
    std::copy(mixed_r_.begin(), mixed_r_.begin() + count, mixed_p_.begin());

    const MixedPair initial = mixed_norm_dot_pair(
        mixed_r_.data(), mixed_r_.data(), count, geometry_.comm, distributed);
    double residual_norm2 = initial.right_norm2;
    Real rNorm = static_cast<Real>(std::sqrt(residual_norm2));
    Scalar rho(residual_norm2, 0);
    Scalar rho_old(1, 0);
    Scalar alpha(1, 0);
    Scalar omega(1, 0);
    Real maxrr = rNorm;
    Real maxrx = rNorm;
    const Real scalar_floor = std::numeric_limits<Real>::min();
    int reliable_updates = 0;
    last_iterations_ = 0;
    bool converged = rNorm <= recurrence_tolerance;
    const int max_iterations = parameters_.get(kMaxIter);
    int iteration = 0;
    while (!converged && iteration < max_iterations) {
      apply_sloppy(mixed_p_.data(), mixed_v_.data());
      const MixedPair r0v = mixed_norm_dot_pair(
          mixed_rhat_.data(), mixed_v_.data(), count, geometry_.comm,
          distributed);
      const Scalar r0v_dot(r0v.dot_real, r0v.dot_imag);
      if (std::abs(r0v_dot) <= scalar_floor) {
        throw std::runtime_error(
            "CLOVER_BISTABCG_SCHUR: mixed BiCGStab alpha breakdown");
      }
      alpha = rho / r0v_dot;
      const S alpha_s(static_cast<float>(alpha.real()),
                      static_cast<float>(alpha.imag()));
#pragma omp parallel for simd schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        mixed_r_[static_cast<std::size_t>(index)] -=
            alpha_s * mixed_v_[static_cast<std::size_t>(index)];
      }

      apply_sloppy(mixed_r_.data(), mixed_t_.data());
      const MixedPair tr = mixed_norm_dot_pair(
          mixed_t_.data(), mixed_r_.data(), count, geometry_.comm,
          distributed);
      if (!(tr.left_norm2 > 0.0) ||
          !std::isfinite(tr.left_norm2) || !std::isfinite(tr.dot_real) ||
          !std::isfinite(tr.dot_imag)) {
        throw std::runtime_error(
            "CLOVER_BISTABCG_SCHUR: mixed BiCGStab omega breakdown");
      }
      omega = Scalar(tr.dot_real, tr.dot_imag) / tr.left_norm2;

      // x += alpha p + omega r, with x in c128 and p/r in c64.  The product is
      // formed in double from the float components, matching QUDA's
      // mixed-precision caxpbypz (scalars double, vectors sloppy).
      const double ar = alpha.real();
      const double ai = alpha.imag();
      const double wr = omega.real();
      const double wi = omega.imag();
#pragma omp parallel for schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        const S &p = mixed_p_[static_cast<std::size_t>(index)];
        const S &r = mixed_r_[static_cast<std::size_t>(index)];
        const double pr = static_cast<double>(p.real());
        const double pi = static_cast<double>(p.imag());
        const double rr = static_cast<double>(r.real());
        const double ri = static_cast<double>(r.imag());
        target[index] += C(static_cast<Real>(ar * pr - ai * pi + wr * rr -
                                            wi * ri),
                           static_cast<Real>(ar * pi + ai * pr + wr * ri +
                                            wi * rr));
      }
      const S omega_s(static_cast<float>(omega.real()),
                      static_cast<float>(omega.imag()));
#pragma omp parallel for simd schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        mixed_r_[static_cast<std::size_t>(index)] -=
            omega_s * mixed_t_[static_cast<std::size_t>(index)];
      }

      const MixedPair rr = mixed_norm_dot_pair(
          mixed_rhat_.data(), mixed_r_.data(), count, geometry_.comm,
          distributed);
      rho_old = rho;
      rho = Scalar(rr.dot_real, rr.dot_imag);
      residual_norm2 = rr.right_norm2;
      rNorm = static_cast<Real>(std::sqrt(residual_norm2));
      ++iteration;
      last_iterations_ = iteration;
      if (!std::isfinite(rNorm)) {
        throw std::runtime_error(
            "CLOVER_BISTABCG_SCHUR: mixed BiCGStab non-finite residual");
      }
      if (rNorm < static_cast<Real>(delta) * maxrr) {
        // Reliable update: rebuild the residual from the c128 solution with
        // the c128 operator, then continue the c64 recurrence from it.  This
        // is QUDA's reliable-update semantics (x stays c128 throughout, so
        // nothing has to be folded into an accumulator).
        apply_schur(target, work_a_.data(), parity, clover, inverse,
                    tmp_a_.data(), tmp_b_.data());
#pragma omp parallel for schedule(static, chunk_double)
        for (int64_t index = 0; index < count; ++index) {
          work_b_[static_cast<std::size_t>(index)] =
              compact_rhs[index] - work_a_[static_cast<std::size_t>(index)];
        }
        const Real true_norm2 = global_norm2(work_b_.data(), count);
        residual_norm2 = static_cast<double>(true_norm2);
        rNorm = static_cast<Real>(std::sqrt(residual_norm2));
#pragma omp parallel for schedule(static, chunk)
        for (int64_t index = 0; index < count; ++index) {
          const C &value = work_b_[static_cast<std::size_t>(index)];
          mixed_r_[static_cast<std::size_t>(index)] = S(
              static_cast<float>(value.real()),
              static_cast<float>(value.imag()));
        }
        maxrr = rNorm;
        maxrx = rNorm;
        ++reliable_updates;
      } else if (rNorm > maxrr) {
        maxrr = rNorm;
      }
      converged = rNorm <= recurrence_tolerance;
      if (converged) {
        break;
      }
      if (std::abs(rho_old) <= scalar_floor ||
          std::abs(omega) <= scalar_floor) {
        throw std::runtime_error(
            "CLOVER_BISTABCG_SCHUR: mixed BiCGStab beta breakdown");
      }
      const Scalar beta = (rho / rho_old) * (alpha / omega);
      const S beta_s(static_cast<float>(beta.real()),
                     static_cast<float>(beta.imag()));
#pragma omp parallel for simd schedule(static, chunk)
      for (int64_t index = 0; index < count; ++index) {
        mixed_p_[static_cast<std::size_t>(index)] =
            mixed_r_[static_cast<std::size_t>(index)] +
            beta_s * (mixed_p_[static_cast<std::size_t>(index)] -
                      omega_s * mixed_v_[static_cast<std::size_t>(index)]);
      }
    }
    (void)maxrx;

    // Fail-closed final check in c128, independent of the c64 recurrence.
    apply_schur(target, work_a_.data(), parity, clover, inverse, tmp_a_.data(),
                tmp_b_.data());
#pragma omp parallel for schedule(static, chunk_double)
    for (int64_t index = 0; index < count; ++index) {
      work_b_[static_cast<std::size_t>(index)] =
          compact_rhs[index] - work_a_[static_cast<std::size_t>(index)];
    }
    const Real true_residual = std::sqrt(global_norm2(work_b_.data(), count));
    log("CLOVER_BISTABCG_SCHUR",
        "mixed=1 iterations=%d residual=%g recurrence_tolerance=%g "
        "acceptance_tolerance=%g relative=%g reliable_updates=%d delta=%g",
        last_iterations_, static_cast<double>(true_residual),
        static_cast<double>(recurrence_tolerance),
        static_cast<double>(acceptance_tolerance),
        static_cast<double>(true_residual / rhs_norm), reliable_updates, delta);
    if (!std::isfinite(true_residual) ||
        true_residual > acceptance_tolerance) {
      throw std::runtime_error(
          "CLOVER_BISTABCG_SCHUR: mixed precision true residual exceeds "
          "tolerance");
    }
  }
}

template <typename Real>
void LatticeSet<Real>::solve_clover(
    Complex<Real> *full_output, const Complex<Real> *full_input, int parity,
    const std::array<const Complex<Real> *, 2> &clover,
    const std::array<const Complex<Real> *, 2> &inverse,
    const Complex<Real> *gauge) {
  using C = Complex<Real>;
  ensure_solver_scratch();
  static const bool profile_dslash =
      std::getenv("KUPL_PROFILE_DSLASH") != nullptr;
  static const bool profile_opt =
      std::getenv("KUPL_PROFILE_OPT") != nullptr;
  if (profile_dslash) {
    prof_dslash_halo_seconds_ = 0;
    prof_dslash_interior_seconds_ = 0;
    prof_dslash_wait_seconds_ = 0;
    prof_dslash_boundary_seconds_ = 0;
    prof_dslash_calls_ = 0;
  }
  if (profile_opt) {
    prof_arrival_seconds_ = 0;
    prof_wait_sum_seconds_ = 0;
    prof_wait_calls_ = 0;
    prof_opt_dslash_seconds_ = 0;
    prof_opt_clover_seconds_ = 0;
    prof_opt_dslash_bytes_ = 0;
    prof_opt_clover_bytes_ = 0;
    prof_opt_halo_pack_seconds_ = 0;
    prof_opt_halo_sync_seconds_ = 0;
    prof_opt_halo_copy_seconds_ = 0;
    prof_opt_reduce_seconds_ = 0;
    prof_opt_dslash_calls_ = 0;
    prof_opt_clover_calls_ = 0;
    prof_opt_reduce_calls_ = 0;
  }
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t full_vectors = vectors * 2;
  const bool warm = parameters_.get(kUseInitialGuess) != 0;
  Complex<Real> *target =
      full_output + static_cast<std::size_t>(parity) * vectors;
  if (!warm) {
    const int64_t chunk = omp_chunk<Real>(vectors);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < vectors; ++index) {
      target[index] = C(0);
    }
  }

  const auto phase_start = std::chrono::steady_clock::now();
  prepare_clover_schur(bp_.data(), full_input, parity, inverse);
  const auto phase_prepare = std::chrono::steady_clock::now();
  const Real clover_relative_tolerance = [&] {
    if constexpr (sizeof(Real) != sizeof(float)) {
      return Real(0.1) * atol();
    } else {
      const Real factor =
          static_cast<Real>(positive_env_double("KUPL_CLOVER_TOL_FACTOR", 1.0));
      return std::min(atol() * factor, std::max(atol(), residual_floor()));
    }
  }();
  const bool mixed = mixed_clover_enabled();
  log("CLOVER_BISTABCG_SCHUR", "relative_tolerance=%g mixed=%d",
      static_cast<double>(clover_relative_tolerance), mixed ? 1 : 0);
  if (mixed) {
    ensure_mixed_precision_state(gauge, clover, inverse, parity);
    solve_clover_mixed(target, bp_.data(), parity, clover, inverse,
                       clover_relative_tolerance);
  } else {
    solve_compact_bistabcg(
        target, bp_.data(), vectors,
        [this, parity, &clover, &inverse](const Complex<Real> *input,
                                          Complex<Real> *output) {
          apply_schur(input, output, parity, clover, inverse, tmp_a_.data(),
                      tmp_b_.data());
        },
        "CLOVER_BISTABCG_SCHUR", clover_relative_tolerance);
  }
  const auto phase_solve = std::chrono::steady_clock::now();
  reconstruct_clover_schur(full_output, full_input, target, parity, inverse);
  const auto phase_reconstruct = std::chrono::steady_clock::now();

  if (skip_final_residual()) {
    // The strict residual gate is still applied independently by the Python
    // caller; benchmark runs only skip this redundant in-solver recheck.
    log("CLOVER_BISTABCG_SCHUR", "%s", "final_residual=skipped");
  } else {
    apply_full_operator(full_output, tmp_b_.data(), clover, tmp_a_.data());
    const int64_t chunk = omp_chunk<Real>(full_vectors);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < full_vectors; ++index) {
      bp_[static_cast<std::size_t>(index)] =
          full_input[index] - tmp_b_[static_cast<std::size_t>(index)];
    }
    const Real rhs_norm = std::sqrt(global_norm2(full_input, full_vectors));
    const Real final_residual =
        std::sqrt(global_norm2(bp_.data(), full_vectors));
    const Real tolerance =
        std::max(atol(), residual_floor()) * std::max(rhs_norm, Real(1));
    log("CLOVER_BISTABCG_SCHUR",
        "recomputed_residual=%g rhs_norm=%g tolerance=%g relative=%g",
        static_cast<double>(final_residual), static_cast<double>(rhs_norm),
        static_cast<double>(tolerance),
        static_cast<double>(final_residual / std::max(rhs_norm, Real(1))));
    if (!std::isfinite(final_residual) || final_residual > tolerance) {
      throw std::runtime_error(
          "Clover BiStabCG: full true residual exceeds tolerance");
    }
  }
  if (profile_dslash && geometry_.rank == 0) {
    std::fprintf(
        stderr,
        "PYQCU::KUPL::DSLASH_PROFILE:\nhalo=%.6f interior=%.6f "
        "wait=%.6f boundary=%.6f total=%.6f calls=%lld\n",
        prof_dslash_halo_seconds_, prof_dslash_interior_seconds_,
        prof_dslash_wait_seconds_, prof_dslash_boundary_seconds_,
        prof_dslash_halo_seconds_ + prof_dslash_interior_seconds_ +
            prof_dslash_wait_seconds_ + prof_dslash_boundary_seconds_,
        static_cast<long long>(prof_dslash_calls_));
  }
  if (profile_opt) {
    const double dslash_gbps =
        prof_opt_dslash_seconds_ > 0
            ? prof_opt_dslash_bytes_ / prof_opt_dslash_seconds_ / 1e9
            : 0.0;
    const double clover_gbps =
        prof_opt_clover_seconds_ > 0
            ? prof_opt_clover_bytes_ / prof_opt_clover_seconds_ / 1e9
            : 0.0;
    const double ranks = static_cast<double>(geometry_.size);
    const auto seconds = [](const auto &begin, const auto &end) {
      return std::chrono::duration<double>(end - begin).count();
    };
    const double arrival_mean =
        prof_wait_calls_ > 0
            ? prof_arrival_seconds_ / static_cast<double>(prof_wait_calls_)
            : 0.0;
    const double wait_mean =
        prof_wait_calls_ > 0
            ? prof_wait_sum_seconds_ / static_cast<double>(prof_wait_calls_)
            : 0.0;
    std::fprintf(
        stderr,
        "PYQCU::KUPL::SKEW:rank=%d arrival=%.6f wait=%.6f calls=%lld\n",
        geometry_.rank, arrival_mean, wait_mean,
        static_cast<long long>(prof_wait_calls_));
    std::fprintf(
        stderr,
        "PYQCU::KUPL::OPT_PROFILE:rank=%d rank_of=%d\ndslash=%.6f/%lld bytes=%.3fMB "
        "gbps_rank=%.2f gbps_total=%.2f\n"
        "clover=%.6f/%lld bytes=%.3fMB gbps_rank=%.2f gbps_total=%.2f\n"
        "reduce=%.6f/%lld\n"
        "halo_pack=%.6f halo_sync=%.6f halo_copy=%.6f\n"
        "phases prepare=%.6f solve=%.6f reconstruct=%.6f\n",
        geometry_.rank, geometry_.size,
        prof_opt_dslash_seconds_, static_cast<long long>(prof_opt_dslash_calls_),
        prof_opt_dslash_bytes_ / 1e6, dslash_gbps, dslash_gbps * ranks,
        prof_opt_clover_seconds_, static_cast<long long>(prof_opt_clover_calls_),
        prof_opt_clover_bytes_ / 1e6, clover_gbps, clover_gbps * ranks,
        prof_opt_reduce_seconds_, static_cast<long long>(prof_opt_reduce_calls_),
        prof_opt_halo_pack_seconds_, prof_opt_halo_sync_seconds_,
        prof_opt_halo_copy_seconds_,
        seconds(phase_start, phase_prepare), seconds(phase_prepare, phase_solve),
        seconds(phase_solve, phase_reconstruct));
  }
}

template <typename Real>
void LatticeSet<Real>::multigrid_build_null_vectors(
    void *flat_out, const void *gauge, const void *clover_even,
    const void *clover_odd, const void *clover_even_inv,
    const void *clover_odd_inv, int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int nv_iters, uint64_t seed,
    double nv_tol) {
  using C = Complex<Real>;
  if (flat_out == nullptr || gauge == nullptr || clover_even == nullptr ||
      clover_odd == nullptr || clover_even_inv == nullptr ||
      clover_odd_inv == nullptr) {
    throw std::runtime_error("null-vector setup received a null pointer");
  }
  if (E <= 0 || e != kVectorSize || Xf <= 0 || Yf <= 0 || Zf <= 0 ||
      Tf <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
      Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
      Xf != geometry_.local[0] || Yf != geometry_.local[1] ||
      Zf != geometry_.local[2] || Tf != geometry_.local[3] / 2 ||
      nv_iters < 0 || !(nv_tol > 0.0) || !std::isfinite(nv_tol)) {
    throw std::invalid_argument(
        "invalid null-vector setup: E=" + std::to_string(E) +
        " e=" + std::to_string(e) + " requested=(" + std::to_string(Xf) +
        "," + std::to_string(Yf) + "," + std::to_string(Zf) + "," +
        std::to_string(Tf) + ") local=(" +
        std::to_string(geometry_.local[0]) + "," +
        std::to_string(geometry_.local[1]) + "," +
        std::to_string(geometry_.local[2]) + "," +
        std::to_string(geometry_.local[3] / 2) + ") nv_iters=" +
        std::to_string(nv_iters) + " nv_tol=" + std::to_string(nv_tol));
  }
  validate_parity();
  ensure_solver_scratch();
  ensure_gauge_halo(static_cast<const C *>(gauge));
  const int parity = target_parity();
  const std::array<const C *, 2> clover = {
      static_cast<const C *>(clover_even),
      static_cast<const C *>(clover_odd)};
  const std::array<const C *, 2> inverse = {
      static_cast<const C *>(clover_even_inv),
      static_cast<const C *>(clover_odd_inv)};
  const int64_t count = geometry_.parity_vectors;
  auto *output = static_cast<C *>(flat_out);
  std::vector<C> vector(static_cast<std::size_t>(count));
  std::vector<C> rhs(static_cast<std::size_t>(count));
  std::vector<C> correction(static_cast<std::size_t>(count));
  std::vector<C> scratch_a(static_cast<std::size_t>(count));
  std::vector<C> scratch_b(static_cast<std::size_t>(count));
  const auto application = [this, parity, &clover, &inverse, &scratch_a,
                            &scratch_b](const C *input, C *out) {
    apply_schur(input, out, parity, clover, inverse, scratch_a.data(),
                scratch_b.data());
  };
  const bool progress =
      std::getenv("PYQCU_MG_BUILD_PROGRESS") != nullptr;
  const auto progress_start = std::chrono::steady_clock::now();
  // Decided once, before the first column, and agreed across the ranks that
  // build this basis: nv_builder_code_global() reduces the switch and throws
  // when the ranks disagree, so a half-set environment cannot mix two bases
  // into one artifact.  Only the print below is rank-gated.
  const int builder_code = nv_builder_code_global(geometry_.size);
  const bool legacy_builder = builder_code == kNvBuilderLegacyCode;
  const bool block_builder = builder_code == kNvBuilderBlockCode;
  // Setup probes size their inner solves independently of the outer solve's
  // --max-iter: a production coarse level needs more iterations than a small
  // benchmark, and a stray small cap used to abort the L32 build (H3).
  //
  // The value changes the inner solve's iteration count and therefore its
  // number of MPI reductions, so every rank must agree.  Parse locally, then
  // reduce before any builder collective: a malformed value on one rank must
  // fail on all of them instead of hanging the others in global_norm2.
  int nv_max_iter = -1;
  int nv_max_iter_valid = 1;
  if (const char *text = std::getenv("KUPL_MG_NV_MAX_ITER");
      text != nullptr && *text != '\0') {
    char *end = nullptr;
    errno = 0;
    const long requested = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || requested < 1 ||
        errno == ERANGE ||
        requested > static_cast<long>(std::numeric_limits<int>::max())) {
      nv_max_iter_valid = 0;
    } else {
      nv_max_iter = static_cast<int>(requested);
    }
  }
  if (geometry_.size > 1) {
    int value_min = 0;
    int value_max = 0;
    int valid_min = 0;
    MPI_Allreduce(&nv_max_iter, &value_min, 1, MPI_INT, MPI_MIN,
                  geometry_.comm);
    MPI_Allreduce(&nv_max_iter, &value_max, 1, MPI_INT, MPI_MAX,
                  geometry_.comm);
    MPI_Allreduce(&nv_max_iter_valid, &valid_min, 1, MPI_INT, MPI_MIN,
                  geometry_.comm);
    if (valid_min == 0) {
      throw std::invalid_argument(
          "KUPL_MG_NV_MAX_ITER must be a positive integer on every rank");
    }
    if (value_min != value_max) {
      throw std::invalid_argument(
          "KUPL_MG_NV_MAX_ITER must agree across ranks");
    }
  } else if (nv_max_iter_valid == 0) {
    throw std::invalid_argument(
        "KUPL_MG_NV_MAX_ITER must be a positive integer");
  }
  if (geometry_.rank == 0 && env_enabled("KUPL_MG_DEBUG")) {
    const char *raw = std::getenv(kNvBuilderEnv);
    std::fprintf(
        stdout,
        "PYQCU::KUPL::NULL_VECTOR_BUILDER_DEBUG:\n"
        " builder=%s revision=%s source=%s env=%s nv_iters=%d E=%d "
        "renormalise_per_pass=%d rhs=%s\n",
        nv_builder_spelling(builder_code),
        nv_builder_revision(builder_code),
        (raw == nullptr || *raw == '\0') ? "default" : "env",
        raw == nullptr ? "(unset)" : raw, nv_iters, E,
        block_builder ? 0 : (legacy_builder ? 0 : 1),
        block_builder ? "round-v" : (legacy_builder ? "S*v" : "v"));
    std::fflush(stdout);
  }

  // Orthonormalise the just-stored column against every earlier one (two
  // Gram-Schmidt passes).  Shared by the generated path and the pre-filled
  // injection path below.
  const auto orthonormalise_column = [&](int column) {
    if (column <= 0) {
      return;
    }
    C *current = output + static_cast<int64_t>(column) * count;
    for (int pass = 0; pass < 2; ++pass) {
      for (int prev = 0; prev < column; ++prev) {
        const C *previous = output + static_cast<int64_t>(prev) * count;
        const C overlap = global_dot(previous, current, count);
#pragma omp parallel for schedule(static)
        for (int64_t index = 0; index < count; ++index) {
          current[index] -= overlap * previous[static_cast<std::size_t>(index)];
        }
      }
    }
    const Real after = global_norm2(current, count);
    if (!std::isfinite(after) || after <= std::numeric_limits<Real>::min()) {
      throw std::runtime_error("null-vector orthogonalisation lost its norm");
    }
    const Real inverse_after = Real(1) / std::sqrt(after);
#pragma omp parallel for schedule(static)
    for (int64_t index = 0; index < count; ++index) {
      current[index] *= inverse_after;
    }
  };

  // Deterministic random start shared by the inverse-iteration path and the
  // Lanczos setup below.
  const auto fill_random = [&](std::vector<C> &target, uint64_t attempt_seed) {
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t local_index = 0; local_index < count; ++local_index) {
      const int64_t component = local_index / geometry_.half_sites;
      const int64_t site = local_index % geometry_.half_sites;
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      geometry_.decode_half(site, x, y, z, t2);
      const int64_t global_x = geometry_.coord[0] * geometry_.local[0] + x;
      const int64_t global_y = geometry_.coord[1] * geometry_.local[1] + y;
      const int64_t global_z = geometry_.coord[2] * geometry_.local[2] + z;
      const int global_t = geometry_.time_for_parity(x, y, z, t2, parity) +
                           geometry_.coord[3] * geometry_.local[3];
      const uint64_t site_key =
          (((global_x * geometry_.grid[1] * geometry_.local[1] + global_y) *
                 geometry_.grid[2] * geometry_.local[2] +
             global_z) *
                geometry_.grid[3] * geometry_.local[3] +
            global_t) *
               kVector +
           component;
      target[static_cast<std::size_t>(local_index)] = C(
          deterministic_normal<Real>(attempt_seed, site_key, 0),
          deterministic_normal<Real>(attempt_seed, site_key, 2));
    }
  };

  // ---- Block-subspace iteration (CUDA launch_multigrid_build_null_vectors) ----
  // nv_iters is the number of block subspace rounds: E random columns are
  // solved column-by-column with S x = v (same inner BiCGStab tolerance), then
  // all E columns are orthonormalized per coarse block (CGS2), and the next
  // round starts from those orthonormal columns.  The final round's CGS2 is the
  // wrapper's local_orthogonalize_cgs2_impl (flat -> blocked layout), exactly
  // as in the existing builder pipeline; intermediate rounds use the in-place
  // flat-layout helper so the next solve sees flat columns.  nv_iters == 0
  // produces random columns and lets the wrapper CGS2 orthonormalize them.
  if (block_builder) {
    auto fill_column = [&](int column) {
      const uint64_t column_seed = mix64(
          seed ^ (static_cast<uint64_t>(column) << 32) ^
          static_cast<uint64_t>(0xB10C5EEDULL));
      fill_random(vector, column_seed);
      std::copy(vector.begin(), vector.end(),
                output + static_cast<int64_t>(column) * count);
    };
    for (int column = 0; column < E; ++column) {
      fill_column(column);
    }
    for (int round = 0; round < nv_iters; ++round) {
      if (progress) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - progress_start).count();
        std::fprintf(
            stderr,
            "PYQCU::KUPL::NULL_VECTOR:\n round=%d/%d elapsed=%.3fs\n",
            round + 1, nv_iters, elapsed);
        std::fflush(stderr);
      }
      for (int column = 0; column < E; ++column) {
        C *column_ptr = output + static_cast<int64_t>(column) * count;
        std::copy(column_ptr, column_ptr + count, rhs.begin());
        std::fill(correction.begin(), correction.end(), C(0));
        solve_compact_bistabcg(
            correction.data(), rhs.data(), count, application,
            "NULL_VECTOR_BLOCK_SUBSPACE", static_cast<Real>(nv_tol),
            nv_max_iter);
        std::copy(correction.begin(), correction.end(), column_ptr);
      }
      if (round + 1 < nv_iters) {
        local_orthogonalize_cgs2_in_place<Real>(
            output, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
      }
    }
    if (geometry_.rank == 0) {
      std::fprintf(
          stdout,
          "PYQCU::KUPL::NULL_VECTOR:\n block_subspace nv_iters=%d E=%d "
          "local_vectors=%lld\n",
          nv_iters, E, static_cast<long long>(count));
      std::fflush(stdout);
    }
    return;
  }

  // ---- Lanczos setup on the gamma5-Hermitian operator (route 1) ----------
  // H = gamma5 * S is Hermitian because the Wilson-Clover Schur operator
  // satisfies S^dag = gamma5 S gamma5.  We run m Lanczos steps with full
  // reorthogonalisation, Jacobi-diagonalise the real tridiagonal and store the
  // E Ritz vectors with the smallest |theta|.  This mirrors QUDA's
  // MG::generateEigenVectors (lib/multigrid.cpp:1646) with the A^dag A choice
  // replaced by gamma5*A for the non-Hermitian Schur complement.
  // Env-gated: PYQCU_MG_EIG_SETUP=1, Krylov dimension PYQCU_MG_EIG_M (32).
  const bool eig_setup = []() {
    const char *value = std::getenv("PYQCU_MG_EIG_SETUP");
    return value != nullptr && std::atoi(value) != 0;
  }();
  if (eig_setup && nv_iters > 0 && !legacy_builder && !block_builder && E > 0) {
    int m = 32;
    if (const char *mv = std::getenv("PYQCU_MG_EIG_M")) {
      m = std::atoi(mv);
    }
    m = std::max(m, E + 4);
    m = std::min(m, 96);
    const uint64_t attempt_seed = mix64(seed ^ 0x5EED5EEDULL);
    std::vector<std::vector<C>> krylov(
        static_cast<std::size_t>(m) + 1,
        std::vector<C>(static_cast<std::size_t>(count)));
    std::vector<C> work(static_cast<std::size_t>(count));
    std::vector<Real> alpha(static_cast<std::size_t>(m), Real(0));
    std::vector<Real> beta(static_cast<std::size_t>(m), Real(0));
    fill_random(krylov[0], attempt_seed);
    {
      const Real start_norm = std::sqrt(global_norm2(krylov[0].data(), count));
      if (!std::isfinite(start_norm) || start_norm <= Real(0)) {
        throw std::runtime_error("Lanczos setup start vector is zero");
      }
      const Real inverse_start = Real(1) / start_norm;
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < count; ++index) {
        krylov[0][static_cast<std::size_t>(index)] *= inverse_start;
      }
    }
    // A^dag A = S^dag S with S^dag = gamma5 S gamma5 (gamma5-Hermitian
    // Schur operator): (S^dag S) x = gamma5 S (gamma5 (S x)).  Lanczos on
    // this Hermitian positive-semidefinite operator yields the small-singular-
    // value directions of S, which is what a coarse basis must span (QUDA
    // DiagonalMdagM choice, lib/multigrid.cpp:1646).  The previous
    // gamma5*S variant was wrong: for a non-normal S its smallest |theta|
    // modes are not the low modes of S (measured: 465 iterations vs 164).
    const auto apply_h = [&](const std::vector<C> &in, std::vector<C> &out) {
      // rhs = S in;  correction = S (gamma5 rhs);  out = gamma5 correction.
      application(in.data(), rhs.data());
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < count; ++index) {
        const int64_t component = index / geometry_.half_sites;
        if (component >= 6) {
          rhs[static_cast<std::size_t>(index)] =
              -rhs[static_cast<std::size_t>(index)];
        }
      }
      application(rhs.data(), correction.data());
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < count; ++index) {
        const int64_t component = index / geometry_.half_sites;
        out[static_cast<std::size_t>(index)] =
            component >= 6 ? -correction[static_cast<std::size_t>(index)]
                           : correction[static_cast<std::size_t>(index)];
      }
    };
    int steps = 0;
    for (int j = 0; j < m; ++j) {
      apply_h(krylov[static_cast<std::size_t>(j)], work);
      const C projection = global_dot(krylov[j].data(), work.data(), count);
      alpha[j] = projection.real();
      const C alpha_c = C(alpha[j], Real(0));
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < count; ++index) {
        work[static_cast<std::size_t>(index)] -=
            alpha_c * krylov[static_cast<std::size_t>(j)]
                            [static_cast<std::size_t>(index)];
      }
      if (j > 0) {
        const C beta_c = C(beta[j - 1], Real(0));
#pragma omp parallel for schedule(static)
        for (int64_t index = 0; index < count; ++index) {
          work[static_cast<std::size_t>(index)] -=
              beta_c * krylov[static_cast<std::size_t>(j) - 1]
                             [static_cast<std::size_t>(index)];
        }
      }
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i <= j; ++i) {
          const C overlap = global_dot(krylov[i].data(), work.data(), count);
#pragma omp parallel for schedule(static)
          for (int64_t index = 0; index < count; ++index) {
            work[static_cast<std::size_t>(index)] -=
                overlap * krylov[static_cast<std::size_t>(i)]
                                [static_cast<std::size_t>(index)];
          }
        }
      }
      const Real remaining = std::sqrt(global_norm2(work.data(), count));
      steps = j + 1;
      if (!std::isfinite(remaining) || remaining <= Real(1e-14)) {
        break;
      }
      if (j + 1 < m) {
        beta[j] = remaining;
        const Real inverse_remaining = Real(1) / remaining;
#pragma omp parallel for schedule(static)
        for (int64_t index = 0; index < count; ++index) {
          krylov[static_cast<std::size_t>(j) + 1]
                [static_cast<std::size_t>(index)] =
              work[static_cast<std::size_t>(index)] * inverse_remaining;
        }
      }
    }
    if (steps < E) {
      throw std::runtime_error(
          "Lanczos setup produced fewer Ritz steps than E");
    }
    const int n = steps;
    std::vector<std::vector<Real>> t(
        static_cast<std::size_t>(n),
        std::vector<Real>(static_cast<std::size_t>(n), Real(0)));
    std::vector<std::vector<Real>> vec(
        static_cast<std::size_t>(n),
        std::vector<Real>(static_cast<std::size_t>(n), Real(0)));
    for (int i = 0; i < n; ++i) {
      t[i][i] = alpha[i];
      vec[i][i] = Real(1);
      if (i + 1 < n) {
        t[i][i + 1] = beta[i];
        t[i + 1][i] = beta[i];
      }
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
      Real off = Real(0);
      for (int i = 0; i < n; ++i) {
        for (int k = i + 1; k < n; ++k) {
          off += t[i][k] * t[i][k];
        }
      }
      if (off <= Real(1e-30)) {
        break;
      }
      for (int p = 0; p + 1 < n; ++p) {
        for (int q = p + 1; q < n; ++q) {
          if (t[p][q] == Real(0)) {
            continue;
          }
          const Real theta = (t[q][q] - t[p][p]) / (Real(2) * t[p][q]);
          const Real sign = theta >= Real(0) ? Real(1) : Real(-1);
          const Real tan_v =
              sign / (std::abs(theta) + std::sqrt(theta * theta + Real(1)));
          const Real cos_v = Real(1) / std::sqrt(tan_v * tan_v + Real(1));
          const Real sin_v = tan_v * cos_v;
          for (int k = 0; k < n; ++k) {
            if (k != p && k != q) {
              const Real tpk = t[p][k];
              const Real tqk = t[q][k];
              t[p][k] = cos_v * tpk - sin_v * tqk;
              t[q][k] = sin_v * tpk + cos_v * tqk;
              t[k][p] = t[p][k];
              t[k][q] = t[q][k];
            }
          }
          const Real tpp = t[p][p];
          const Real tqq = t[q][q];
          const Real tpq = t[p][q];
          t[p][p] = cos_v * cos_v * tpp - Real(2) * sin_v * cos_v * tpq +
                    sin_v * sin_v * tqq;
          t[q][q] = sin_v * sin_v * tpp + Real(2) * sin_v * cos_v * tpq +
                    cos_v * cos_v * tqq;
          t[p][q] = Real(0);
          t[q][p] = Real(0);
          for (int k = 0; k < n; ++k) {
            const Real vkp = vec[k][p];
            const Real vkq = vec[k][q];
            vec[k][p] = cos_v * vkp - sin_v * vkq;
            vec[k][q] = sin_v * vkp + cos_v * vkq;
          }
        }
      }
    }
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      order[static_cast<std::size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](int left, int right) {
      return std::abs(t[left][left]) < std::abs(t[right][right]);
    });
    for (int column = 0; column < E; ++column) {
      const int which = order[static_cast<std::size_t>(column % n)];
      C *target = output + static_cast<int64_t>(column) * count;
      std::fill(target, target + count, C(0));
      for (int i = 0; i < n; ++i) {
        const Real weight = vec[i][which];
        const std::vector<C> &basis = krylov[static_cast<std::size_t>(i)];
#pragma omp parallel for schedule(static)
        for (int64_t index = 0; index < count; ++index) {
          target[index] += weight * basis[static_cast<std::size_t>(index)];
        }
      }
      const Real norm = std::sqrt(global_norm2(target, count));
      if (!std::isfinite(norm) || norm <= Real(0)) {
        throw std::runtime_error("Lanczos Ritz vector lost its norm");
      }
      const Real inverse_norm = Real(1) / norm;
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < count; ++index) {
        target[index] *= inverse_norm;
      }
    }
    for (int column = 1; column < E; ++column) {
      orthonormalise_column(column);
    }
    log("NULL_VECTOR", "lanczos_setup m=%d steps=%d E=%d local_vectors=%lld",
        m, steps, E, static_cast<long long>(count));
    return;
  }

  for (int column = 0; column < E; ++column) {
    if (progress) {
      const double elapsed = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - progress_start).count();
      std::fprintf(
          stderr,
          "PYQCU::KUPL::NULL_VECTOR:\n column=%d/%d elapsed=%.3fs\n",
          column + 1, E, elapsed);
      std::fflush(stderr);
    }
    bool accepted = false;
    std::string last_error;
    if (nv_iters == 0 && !legacy_builder) {
      // Injection path (QUDA loadVectors/generateEigenVectors analogue): the
      // caller pre-filled flat_out with the columns, so use them as the basis
      // instead of generating random starts and inverse-iterating.  Each
      // column is normalised and orthonormalised against the earlier ones.
      std::copy(output + static_cast<int64_t>(column) * count,
                output + static_cast<int64_t>(column + 1) * count,
                vector.begin());
      const Real norm2_pre =
          global_norm2(vector.data(), count);
      if (!std::isfinite(norm2_pre) ||
          norm2_pre <= std::numeric_limits<Real>::min()) {
        throw std::runtime_error(
            "pre-filled null-vector column is zero or non-finite");
      }
      const Real inverse_pre = Real(1) / std::sqrt(norm2_pre);
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < count; ++index) {
        output[static_cast<int64_t>(column) * count + index] =
            vector[static_cast<std::size_t>(index)] * inverse_pre;
      }
      orthonormalise_column(column);
      accepted = true;
      log("NULL_VECTOR", "column=%d nv_iters=0 (pre-filled) E=%d local_vectors=%lld",
          column, E, static_cast<long long>(count));
      continue;
    }
    const auto log_column_iterations = [&](int attempt_index, int pass) {
      if (geometry_.rank == 0 &&
          std::getenv("KUPL_MG_DEBUG") != nullptr) {
        std::fprintf(stdout,
                     "PYQCU::KUPL::NV_COLUMN:\n column=%d attempt=%d "
                     "pass=%d inner_iters=%d\n",
                     column, attempt_index, pass, last_iterations_);
        std::fflush(stdout);
      }
    };
    for (int attempt = 0; attempt < 5 && !accepted; ++attempt) {
      const uint64_t attempt_seed =
          mix64(seed ^ (static_cast<uint64_t>(column) << 32) ^
                static_cast<uint64_t>(attempt));
      fill_random(vector, attempt_seed);
      try {
        for (int iteration = 0; iteration < nv_iters; ++iteration) {
          if (legacy_builder) {
            // The historical loop, verbatim: rhs = S v, u = S^-1 rhs, v -= u.
            // Since S^-1(S v) == v exactly, this stores v - v, i.e. the inner
            // solver's residual, and it does NOT renormalise per pass - both are
            // what KUPL_NV_BUILDER=legacy reproduces and what the cache revision
            // "legacy-residual/1" records.  History: this loop was replaced by
            // the inverse iteration in 0c4b62a6; 97508c6a only added the
            // per-pass renormalisation below, so "pre-97508c6a" is the wrong
            // boundary for it.  No line below changes in the default branch, so
            // an unset switch stays bit-identical.
            application(vector.data(), rhs.data());
            std::fill(correction.begin(), correction.end(), C(0));
            solve_compact_bistabcg(
                correction.data(), rhs.data(), count, application,
                "NULL_VECTOR_INVERSE_ITERATION", static_cast<Real>(nv_tol),
                nv_max_iter);
            log_column_iterations(attempt, iteration);
#pragma omp parallel for schedule(static)
            for (int64_t index = 0; index < count; ++index) {
              vector[static_cast<std::size_t>(index)] -=
                  correction[static_cast<std::size_t>(index)];
            }
            continue;
          }
          // Genuine inverse iteration: v <- S^{-1} v, so the right-hand side
          // is v itself.  It used to be S v followed by `vector -= correction`:
          // S^{-1}(S v) == v exactly, so that loop stored v - v, i.e. only the
          // inner solver's residual - white noise with no near-null content.
          // Applying S^{-1} to v amplifies the low eigenmodes, which is what a
          // coarse basis must span.
          //
          // This changes what the artifact contains, so the cache identity
          // carries the builder revision (pyqcu/test/cache.py
          // NULL_VECTOR_BUILDER): an artifact written by the old loop must not
          // satisfy the identity of a case that asks for this one.
          std::copy(vector.begin(), vector.end(), rhs.begin());
          std::fill(correction.begin(), correction.end(), C(0));
          solve_compact_bistabcg(
              correction.data(), rhs.data(), count, application,
              "NULL_VECTOR_INVERSE_ITERATION", static_cast<Real>(nv_tol),
              nv_max_iter);
          log_column_iterations(attempt, iteration);
#pragma omp parallel for schedule(static)
          for (int64_t index = 0; index < count; ++index) {
            vector[static_cast<std::size_t>(index)] =
                correction[static_cast<std::size_t>(index)];
          }
          // Renormalise inside the loop: S^-1 amplifies the smallest eigenvalue
          // by 1/lambda_min each pass, so with several iterations in c64 the
          // vector overflows and every later norm is non-finite, which the retry
          // path reports as a builder failure rather than as the overflow it is.
          // The CUDA builder normalises per iteration for the same reason.
          const Real pass_norm2 = global_norm2(vector.data(), count);
          if (!std::isfinite(pass_norm2) ||
              pass_norm2 <= std::numeric_limits<Real>::min()) {
            throw std::runtime_error(
                "null-vector inverse iteration lost its norm");
          }
          const Real pass_inverse = Real(1) / std::sqrt(pass_norm2);
#pragma omp parallel for schedule(static)
          for (int64_t index = 0; index < count; ++index) {
            vector[static_cast<std::size_t>(index)] *= pass_inverse;
          }
        }
        const Real norm2 = global_norm2(vector.data(), count);
        const Real threshold = std::numeric_limits<Real>::min();
        if (std::isfinite(norm2) && norm2 > threshold * threshold) {
          const Real inverse_norm = Real(1) / std::sqrt(norm2);
#pragma omp parallel for schedule(static)
          for (int64_t index = 0; index < count; ++index) {
            output[static_cast<int64_t>(column) * count + index] =
                vector[static_cast<std::size_t>(index)] * inverse_norm;
          }
          // Block Gram-Schmidt (QUDA block_orthogonalize parity).
          orthonormalise_column(column);
          accepted = true;
        }
      } catch (const std::runtime_error &error) {
        // A random right-hand side can hit a Krylov breakdown.  Retry with a
        // deterministic new sample; persistent failures remain fail-closed.
        last_error = error.what();
      }
    }
    if (!accepted) {
      throw std::runtime_error(
          std::string("null-vector ") +
          (legacy_builder ? "legacy residual" : "inverse iteration") +
          " failed after five deterministic retries: " + last_error);
    }
    log("NULL_VECTOR", "column=%d nv_iters=%d E=%d local_vectors=%lld",
        column, nv_iters, E, static_cast<long long>(count));
  }
}

template <typename Real>
void LatticeSet<Real>::clover_full_apply(
    void *out, const void *in, const void *gauge, const void *clover_even,
    const void *clover_odd, const void *clover_even_inv,
    const void *clover_odd_inv) {
  (void)clover_even_inv;
  (void)clover_odd_inv;
  ensure_solver_scratch();
  if (out == nullptr || in == nullptr || gauge == nullptr ||
      clover_even == nullptr || clover_odd == nullptr) {
    throw std::runtime_error("full Clover apply received a null pointer");
  }
  require_solver_mode();
  ensure_gauge_halo(static_cast<const Complex<Real> *>(gauge));
  const std::array<const Complex<Real> *, 2> clover = {
      static_cast<const Complex<Real> *>(clover_even),
      static_cast<const Complex<Real> *>(clover_odd)};
  apply_full_operator(static_cast<const Complex<Real> *>(in),
                      static_cast<Complex<Real> *>(out), clover,
                      tmp_a_.data());
}

template class LatticeSet<float>;
template class LatticeSet<double>;

} // namespace kupl::qcu
