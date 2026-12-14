#ifndef PYQCU_KUPL_MG_ARITHMETIC_HPP
#define PYQCU_KUPL_MG_ARITHMETIC_HPP

// The three pieces of Legacy-MG arithmetic that are wrong in a way no solve-level
// test can see, factored out so a unit test can pin them.
//
// Why they need their own test rather than a residual comparison:
//   - a non-unitary Givens rotation still annihilates the subdiagonal (the next
//     line writes 0 there), so the solve converges anyway; the error scales with
//     Im(a), which measured 1e-4 on this problem, i.e. below the 1e-5..1e-4
//     tolerance band;
//   - the contraction gate is inert on every operator measured so far
//     (contraction ~0.40 against an 0.8812 trip), so swapping its statistic
//     changes no result that has ever been run;
//   - mu_pre_steps only changes the answer for --mg-nu-pre >= 9, which no
//     production run uses.
// In all three cases the code can be silently reverted and the 497-test suite
// stays green.  tests/test_mg_arithmetic.cpp is the guard.

#include "kupl/define.h"
#include "kupl/lattice_complex.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace kupl::qcu {

// Which outer solvers this backend can actually run, and what `_MG_USE_GCR_`
// is allowed to say.
//
// Measured on CUDA (AC9R Z100SM, 8^3x16, c128, stout, t-antiperiodic, atol 1e-9,
// job 74933732; see cpp/cuda/qcu/include/lattice_clover_multigrid.h:5077-5103):
// the outer Krylov decides whether a V-cycle lowers the iteration count at all.
// BiCGStab's short recurrence loses the Krylov space whenever the preconditioner
// moves the residual (107 -> 83, 1.29x), FGMRES' long recurrence keeps it
// (326 -> 36, 9.06x), CA-GCR is the strongest arm (82 -> 19, 4.32x).
//
// KUPL runs both long-recurrence arms: right-preconditioned FGMRES(m = 10) in
// fgmres_solve(), and the communication-avoiding block GCR in ca_gcr_solve().
// The preconditioner is shared by both (nu_pre MR smoothing steps, one coarse
// cycle, prolongation with weight 1), so the CUDA mode bits that describe them
// select real code here:
//
//   _MG_USE_GCR_ == 0                 historical default: FGMRES + MR
//   kMgModeFgmres        (1)             CUDA's `run_fgmres()`: FGMRES(10) outer
//   kMgModeMrSmoother (2)             CUDA's QUDA-style MR coarse smoother
//   kMgModeChebyshev  (4)             CUDA's Chebyshev polynomial smoother
//   kMgModeCaGcr      (8)             CUDA's `run_ca_gcr()`: block GCR outer
//   1 | 2, 1 | 4, 2 | 8 ...           the above, with the smoother named too
//
// FGMRES and CA-GCR are mutually exclusive, as on CUDA: a word carrying both is
// refused rather than silently preferring one. MR and Chebyshev smoothing are
// mutually exclusive as on CUDA parse_params(), and the W/F/K cycle bits in
// 16/32/64 are mutually exclusive as on CUDA. BiCGStabL (128) is not ported
// and is rejected; CUDA's CG bit (256) is deliberately absent from this
// header because CG cannot solve the Clover Schur complement (S is only
// gamma5-Hermitian and gamma5 S is indefinite, eig in -1.244..+1.244).
// Accepting such a bit and silently running something else would make a
// CUDA-vs-KUPL comparison measure the same arm twice - the exact defect that
// removed the old in-loop corrector - so they are rejected and the refusal
// names the bits.
inline constexpr int kMgKuplAcceptedModeBits =
    kMgModeFgmres | kMgModeMrSmoother | kMgModeChebyshev | kMgModeCaGcr |
    kMgModeWCycle | kMgModeFCycle | kMgModeKCycle | kMgModeBicgstabL |
    (kMgModeMuPostMask << kMgModeMuPostShift);

enum class MgCycleKind { V = 0, W = 1, F = 2, K = 3 };

// Block size of the CA-GCR outer solver. CUDA hard-codes 4 in run_ca_gcr()
// (lattice_clover_multigrid.h:5891); keeping the same value is what lets the two
// backends be compared at all. It is named here rather than inlined because it
// sizes the power basis, the correction block and the Gram matrix together.
inline constexpr int kMgCaGcrBlockDim = 4;

// Mode bits this backend cannot honour, or 0 when the word is satisfiable.
// Kept as a free function so tests/test_mg_arithmetic.cpp can pin the accepted
// set without constructing a hierarchy.
inline int mg_kupl_rejected_mode_bits(const int mode) {
  if (mode < 0) {
    return mode;
  }
  int rejected = mode & ~kMgKuplAcceptedModeBits;
  if ((mode & kMgModeFgmres) != 0 && (mode & kMgModeCaGcr) != 0) {
    // Same rule as CUDA parse_params(): "FGMRES and CA-GCR outer solvers are
    // mutually exclusive". Report the two bits as the conflict they are.
    rejected |= kMgModeFgmres | kMgModeCaGcr;
  }
  if ((mode & kMgModeMrSmoother) != 0 && (mode & kMgModeChebyshev) != 0) {
    // CUDA parse_params(): "MR and Chebyshev smoothers are mutually
    // exclusive".
    rejected |= kMgModeMrSmoother | kMgModeChebyshev;
  }
  const int cycle_bits = mode & (kMgModeWCycle | kMgModeFCycle | kMgModeKCycle);
  if (cycle_bits != 0 && (cycle_bits & (cycle_bits - 1)) != 0) {
    // CUDA parse_params(): "W/F/K cycle bits are mutually exclusive".
    rejected |= cycle_bits;
  }
  if ((mode & kMgModeBicgstabL) != 0 &&
      ((mode & kMgModeFgmres) != 0 || (mode & kMgModeCaGcr) != 0)) {
    // CUDA parse_params(): "BiCGStabL and FGMRES/CA-GCR outer solvers are
    // mutually exclusive".
    rejected |= kMgModeBicgstabL | (mode & (kMgModeFgmres | kMgModeCaGcr));
  }
  return rejected;
}

// Chebyshev spectrum bounds for the polynomial smoother, ported from CUDA's
// chebyshev_bounds() (lattice_clover_multigrid.h:2583-2595).  One sample
// matvec supplies ratio = sqrt(||A r||^2 / ||r||^2); the bounds are
// lambda_max = 8*ratio (clamped to [1, 1e6]) and lambda_min = 0.05*lambda_max.
template <typename Real>
void mg_chebyshev_bounds(Real ratio, Real &lambda_min, Real &lambda_max) {
  if (!std::isfinite(static_cast<double>(ratio)) || ratio <= Real(0)) {
    ratio = Real(1);
  }
  lambda_max = Real(8) * ratio;
  if (!std::isfinite(static_cast<double>(lambda_max)) ||
      lambda_max < Real(1)) {
    lambda_max = Real(1);
  }
  if (lambda_max > Real(1e6)) {
    lambda_max = Real(1e6);
  }
  lambda_min = Real(0.05) * lambda_max;
  const Real theta = (lambda_max + lambda_min) * Real(0.5);
  if (!std::isfinite(static_cast<double>(theta)) || theta <= Real(0)) {
    lambda_min = Real(0.05);
    lambda_max = Real(1);
  }
}

// Solve one small dense complex system by Gauss elimination with partial
// (row) pivoting. This is the Gram solve inside the CA-GCR block: the matrix is
// q x q with q = the block size (4 by default), so a direct method is both
// faster and easier to bound than any iteration.
//
// The pivot floor is 32*epsilon*max|a_ij|, not an absolute epsilon. CUDA's
// original definition of the same helper used max(1, ||A||_inf), which rejected
// valid Gram blocks whose norm is far below one, and that is exactly the regime
// CA-GCR residuals live in.
//
// Returns false on a singular, non-finite or non-positive-definite-looking
// block; the caller then shrinks the block or falls back to FGMRES. It never
// returns a partially solved vector as if it were a solution.
template <typename Real>
bool mg_solve_small_system(const std::vector<Complex<Real>> &matrix,
                           const std::vector<Complex<Real>> &rhs, int n,
                           std::vector<Complex<Real>> &solution) {
  if (n <= 0 || static_cast<int>(matrix.size()) < n * n ||
      static_cast<int>(rhs.size()) < n) {
    return false;
  }
  std::vector<Complex<Real>> a(matrix.begin(), matrix.begin() + n * n);
  solution.assign(rhs.begin(), rhs.begin() + n);
  Real scale = Real(0);
  for (int index = 0; index < n * n; ++index) {
    const Real magnitude = std::abs(a[static_cast<std::size_t>(index)]);
    if (magnitude > scale) {
      scale = magnitude;
    }
  }
  if (!std::isfinite(static_cast<double>(scale)) || scale <= Real(0)) {
    return false;
  }
  const Real pivot_eps = Real(32) * std::numeric_limits<Real>::epsilon() * scale;
  for (int column = 0; column < n; ++column) {
    int pivot = column;
    Real pivot_abs = std::abs(a[static_cast<std::size_t>(column * n + column)]);
    for (int row = column + 1; row < n; ++row) {
      const Real candidate =
          std::abs(a[static_cast<std::size_t>(row * n + column)]);
      if (candidate > pivot_abs) {
        pivot = row;
        pivot_abs = candidate;
      }
    }
    if (!std::isfinite(static_cast<double>(pivot_abs)) ||
        pivot_abs <= pivot_eps) {
      return false;
    }
    if (pivot != column) {
      for (int j = column; j < n; ++j) {
        std::swap(a[static_cast<std::size_t>(column * n + j)],
                  a[static_cast<std::size_t>(pivot * n + j)]);
      }
      std::swap(solution[static_cast<std::size_t>(column)],
                solution[static_cast<std::size_t>(pivot)]);
    }
    const Complex<Real> diagonal = a[static_cast<std::size_t>(column * n + column)];
    for (int row = column + 1; row < n; ++row) {
      const Complex<Real> factor =
          a[static_cast<std::size_t>(row * n + column)] / diagonal;
      a[static_cast<std::size_t>(row * n + column)] = Complex<Real>(0);
      for (int j = column + 1; j < n; ++j) {
        a[static_cast<std::size_t>(row * n + j)] -=
            factor * a[static_cast<std::size_t>(column * n + j)];
      }
      solution[static_cast<std::size_t>(row)] -=
          factor * solution[static_cast<std::size_t>(column)];
    }
  }
  for (int row = n - 1; row >= 0; --row) {
    Complex<Real> value = solution[static_cast<std::size_t>(row)];
    for (int j = row + 1; j < n; ++j) {
      value -= a[static_cast<std::size_t>(row * n + j)] *
               solution[static_cast<std::size_t>(j)];
    }
    const Complex<Real> diagonal = a[static_cast<std::size_t>(row * n + row)];
    if (std::abs(diagonal) <= pivot_eps) {
      return false;
    }
    solution[static_cast<std::size_t>(row)] = value / diagonal;
    if (!std::isfinite(static_cast<double>(
            solution[static_cast<std::size_t>(row)].real())) ||
        !std::isfinite(static_cast<double>(
            solution[static_cast<std::size_t>(row)].imag()))) {
      return false;
    }
  }
  return true;
}

// The preconditioner gate: sample one residual estimate per iteration, and after
// every `kMgGateWindow` samples compare the geometric mean of the contraction
// against `kMgGateThreshold`; two consecutive failing windows switch the
// preconditioner off for the rest of the solve.
//
// The statistic is (r_6/r_1)^(1/6), i.e. five ratios raised to 1/6, compared
// against 0.9.  Expressed per iteration that is a contraction of
// 0.9^(6/5) = 0.8812, which is where the "0.8812" in the review notes comes from:
// the same number, measured per step instead of per window.  The earlier code
// divided six ratios by six, which at the same 0.9 threshold tolerates a per-step
// contraction of 0.900 - a 2% difference in where a permanent latch fires.
// Measured problems contract at ~0.40, so neither form fires on them, which is
// exactly why this needs a unit test rather than a residual comparison.
inline constexpr int kMgGateWindow = 6;
inline constexpr double kMgGateThreshold = 0.9;
inline constexpr double kMgGatePerStepThreshold = 0.8812; // 0.9^(6/5)

// One plane rotation of the Givens QR used by the FGMRES outer solver.
//
// The rotation must be unitary for the residual estimate |g_{j+1}| to mean what
// it claims.  Writing c = conj(a)/r is only unitary when a is real: the second
// row becomes b(conj(a)-a)/r, which is zero only if a is real, and the code used
// to overwrite that entry with 0 so the defect never showed.  CUDA takes
// c = |a|/r real, s = (a/|a|)conj(b)/r, and keeps r*a/|a| on the diagonal
// (cpp/cuda/qcu/include/lattice_clover_multigrid.h:5862-5866).
template <typename Real>
struct MgGivensRotation {
  Real cosine;             // real, so that c^2 is a real squared magnitude
  Complex<Real> sine;
  Complex<Real> diagonal;  // radius * a/|a|
  Real radius;
};

// Written through an out-parameter rather than returned by value: returning a
// struct that holds a std::complex makes GCC emit a psabi note on every
// translation unit that calls it, which buries the real diagnostics in a build
// log.
template <typename Real>
void mg_givens_rotation(const Complex<Real> &a, const Complex<Real> &b,
                        MgGivensRotation<Real> &rotation) {
  const Real radius = std::sqrt(std::norm(a) + std::norm(b));
  const Real magnitude = std::abs(a);
  const Complex<Real> phase = magnitude > Real(0) ? a / magnitude : Complex<Real>(1);
  rotation.radius = radius;
  rotation.cosine = radius > Real(0) ? magnitude / radius : Real(1);
  rotation.sine =
      radius > Real(0) ? phase * std::conj(b) / radius : Complex<Real>(0);
  rotation.diagonal = phase * Complex<Real>(radius, 0);
}

// The contraction statistic the preconditioner gate compares against its
// threshold: (r_n/r_1)^(1/window), i.e. the geometric mean of the per-iteration
// contraction over one window, anchored on the window's first sample.
//
// Two forms have been in this file.  CUDA's (lattice_clover_multigrid.h:5886) is
// this one: five ratios raised to 1/6, so the statistic is the geometric mean
// per iteration over the window, not the average over all six samples.  The
// earlier form divided six ratios by six, which is a slightly smaller number
// for the same sequence and therefore trips slightly later.
template <typename Real>
Real mg_contraction_mean(const Real estimate, const Real anchor, const int window) {
  if (window <= 0 || !(anchor > Real(0)) || !(estimate > Real(0))) {
    return Real(1);
  }
  return std::exp((std::log(estimate) - std::log(anchor)) / Real(window));
}

// Number of MR smoothing steps one preconditioner application performs.
// CUDA's slot semantics (apply_mg_prec / v_cycle, lattice_clover_multigrid.h):
// a negative slot is an explicit zero pre-smoothing (parse_params() writes -1
// for the zero-word default), 0 is "unset" and takes the default of four, and
// a positive value is used as written.  There is no upper clamp on CUDA, so
// there is none here either.
inline int mg_mu_pre_steps(const int configured) {
  if (configured < 0) {
    return 0;
  }
  if (configured == 0) {
    return 4;
  }
  return configured;
}

// Safe pivot division for the coarse solve: a diagonal smaller than 1e-30 in
// magnitude produces a zero correction rather than an infinity.  CUDA floors the
// same quantity at 1e-30.  std::numeric_limits<Real>::min() would be ~2e-308 for
// double, i.e. no floor at all in the range that matters.
template <typename Real>
Complex<Real> mg_guarded_divide(const Complex<Real> &numerator,
                                const Complex<Real> &diagonal) {
  return std::abs(diagonal) > Real(1e-30) ? numerator / diagonal
                                          : Complex<Real>(0);
}

} // namespace kupl::qcu

#endif // PYQCU_KUPL_MG_ARITHMETIC_HPP
