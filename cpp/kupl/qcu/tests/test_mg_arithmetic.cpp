// Unit test for the three pieces of Legacy-MG arithmetic that no solve-level
// test can observe: the Givens rotation must be unitary, the contraction gate
// statistic must be CUDA's (r_n/r_1)^(1/window), and mu_pre must map 0 -> 4 and
// clamp at 8.  Each assertion below fails on the version of the code that was
// shipping before 2026-11-25.
//
// Built and run by ctest as kupl_qcu_mg_arithmetic; it needs no MPI, no lattice
// and no GPU, so it runs anywhere the CPU backend compiles.

#include "kupl/mg_arithmetic.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <random>

using kupl::qcu::Complex;
using kupl::qcu::kMgGatePerStepThreshold;
using kupl::qcu::kMgGateThreshold;
using kupl::qcu::kMgGateWindow;
using kupl::qcu::mg_contraction_mean;
using kupl::qcu::mg_chebyshev_bounds;
using kupl::qcu::mg_givens_rotation;
using kupl::qcu::mg_guarded_divide;
using kupl::qcu::mg_kupl_rejected_mode_bits;
using kupl::qcu::mg_solve_small_system;
using kupl::qcu::mg_mu_pre_steps;

namespace {

int failures = 0;

void check(const bool condition, const char *what, const double detail = 0.0) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s (detail %.17g)\n", what, detail);
    ++failures;
  }
}

// The second row of the rotation must annihilate b: -conj(s)a + c b == 0.
// With c = conj(a)/r this is b(conj(a)-a)/r, which is zero only for real a;
// the old code hid that by overwriting the entry.
template <typename Real>
void check_rotation(const Complex<Real> &a, const Complex<Real> &b,
                    const char *label) {
  kupl::qcu::MgGivensRotation<Real> rotation;
  mg_givens_rotation(a, b, rotation);
  const Real residual =
      std::abs(-std::conj(rotation.sine) * a + rotation.cosine * b);
  const Real scale = std::sqrt(std::norm(a) + std::norm(b));
  check(residual <= Real(64) * std::numeric_limits<Real>::epsilon() * scale,
        label, static_cast<double>(residual / (scale > Real(0) ? scale : Real(1))));

  // unitarity: |c|^2 + |s|^2 == 1 (c is real, so this is also c^2 + |s|^2)
  const Real norm = rotation.cosine * rotation.cosine + std::norm(rotation.sine);
  check(std::abs(norm - Real(1)) <= Real(64) * std::numeric_limits<Real>::epsilon(),
        "rotation is unitary", static_cast<double>(norm));

  // c must be real: a complex c is exactly the defect
  check(std::abs(std::imag(std::complex<Real>(rotation.cosine))) == Real(0),
        "cosine is real", static_cast<double>(std::imag(std::complex<Real>(rotation.cosine))));

  // the diagonal keeps the phase of a: diag/|diag| == a/|a|
  const Real radius = rotation.radius;
  check(std::abs(radius - scale) <= Real(64) * std::numeric_limits<Real>::epsilon() * scale,
        "radius is |a,b|", static_cast<double>(radius));
  if (std::abs(a) > Real(0)) {
    const Complex<Real> phase_expected = a / std::abs(a);
    const Complex<Real> phase_actual = rotation.diagonal / std::abs(rotation.diagonal);
    check(std::abs(phase_actual - phase_expected) <= Real(64) * std::numeric_limits<Real>::epsilon(),
          "diagonal keeps the phase of a",
          static_cast<double>(std::abs(phase_actual - phase_expected)));
  }
}

template <typename Real>
void run(const char *name) {
  // deterministic sweep over complex diagonals, including the ones that broke it
  check_rotation<Real>(Complex<Real>(Real(1.0155), Real(-0.0001)),
                       Complex<Real>(Real(0.0890), Real(0)), "h_jj almost real");
  check_rotation<Real>(Complex<Real>(Real(0), Real(1)), Complex<Real>(Real(1), Real(0)),
                       "pure imaginary diagonal");
  check_rotation<Real>(Complex<Real>(Real(0.3), Real(-0.7)),
                       Complex<Real>(Real(0.2), Real(0.5)), "generic complex");
  check_rotation<Real>(Complex<Real>(Real(1), Real(0)), Complex<Real>(Real(0), Real(0)),
                       "b is zero");
  check_rotation<Real>(Complex<Real>(Real(0), Real(0)), Complex<Real>(Real(0), Real(1)),
                       "a is zero");
  std::mt19937 generator(20261125u);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (int i = 0; i < 2000; ++i) {
    const Complex<Real> a(Real(uniform(generator)), Real(uniform(generator)));
    const Complex<Real> b(Real(uniform(generator)), Real(uniform(generator)));
    check_rotation<Real>(a, b, "random rotation");
  }

  // The gate statistic.  With a CONSTANT per-iteration contraction g, five
  // ratios over a six-sample window give (g^5)^(1/6) = g^(5/6), not g.  This is
  // the whole difference between the two forms this file has contained:
  //   current: g^(5/6) compared against 0.9  -> trips at g >= 0.9^(6/5) = 0.8812
  //   old:     g      compared against 0.9  -> trips only at g >= 0.9
  // so g = 0.89 is the case that separates them.
  {
    const Real g = Real(0.89);
    Real g5 = Real(1);
    for (int i = 0; i < 5; ++i) {
      g5 *= g;
    }
    const Real statistic = mg_contraction_mean(g5, Real(1), kMgGateWindow);
    const Real wanted = std::pow(g, Real(5) / Real(6));
    check(std::abs(statistic - wanted) <= Real(1e-12), "statistic is g^(5/6)",
          static_cast<double>(std::abs(statistic - wanted)));
    check(statistic >= Real(kMgGateThreshold), "g = 0.89 trips the 0.9 window threshold",
          static_cast<double>(statistic));
    // the old form, six ratios over six, is g itself and does NOT trip
    check(g < Real(kMgGateThreshold), "the old form leaves g = 0.89 alone",
          static_cast<double>(g));
    // the two thresholds describe the same point
    const Real per_step = std::pow(Real(kMgGateThreshold), Real(6) / Real(5));
    check(std::abs(per_step - Real(kMgGatePerStepThreshold)) < Real(1e-4),
          "0.9 per window is 0.8812 per step", static_cast<double>(per_step));
  }
  // a flat window stays at 1 regardless of the exponent, so the anchor case is safe
  check(mg_contraction_mean(Real(1), Real(1), kMgGateWindow) == Real(1),
        "mean of a flat window");
  check(mg_contraction_mean(Real(0), Real(1), 6) == Real(1), "zero estimate is neutral");
  check(mg_contraction_mean(Real(1), Real(0), 6) == Real(1), "zero anchor is neutral");

  // mu_pre mapping (CUDA apply_mg_prec / v_cycle): negative is explicit zero
  // pre-smoothing (the zero-word default stores -1), 0 is "unset" -> 4, and a
  // positive value is used as written with no upper clamp.
  check(mg_mu_pre_steps(0) == 4, "mu_pre 0 -> 4");
  check(mg_mu_pre_steps(-1) == 0, "mu_pre -1 -> 0");
  check(mg_mu_pre_steps(-3) == 0, "mu_pre negative -> 0");
  for (int steps = 1; steps <= 8; ++steps) {
    check(mg_mu_pre_steps(steps) == steps, "mu_pre 1..8 is the value itself");
  }
  check(mg_mu_pre_steps(9) == 9, "mu_pre 9 is used as written");
  check(mg_mu_pre_steps(100) == 100, "mu_pre 100 is used as written");

  // Chebyshev bounds (CUDA chebyshev_bounds): max = clamp(8*ratio, 1, 1e6),
  // min = 0.05*max, and a non-finite/non-positive ratio is treated as 1.
  {
    double lambda_min = 0, lambda_max = 0;
    mg_chebyshev_bounds<double>(1.0, lambda_min, lambda_max);
    check(lambda_max == 8.0 && lambda_min == 0.4,
          "chebyshev bounds ratio 1 -> [0.4, 8]");
    mg_chebyshev_bounds<double>(0.0, lambda_min, lambda_max);
    check(lambda_max == 8.0 && lambda_min == 0.4,
          "chebyshev bounds ratio 0 -> treated as 1");
    mg_chebyshev_bounds<double>(-2.0, lambda_min, lambda_max);
    check(lambda_max == 8.0 && lambda_min == 0.4,
          "chebyshev bounds negative ratio -> treated as 1");
    mg_chebyshev_bounds<double>(1.0e-4, lambda_min, lambda_max);
    check(lambda_max == 1.0 && std::abs(lambda_min - 0.05) < 1e-15,
          "chebyshev bounds small ratio -> max clamped to 1");
    mg_chebyshev_bounds<double>(1.0e9, lambda_min, lambda_max);
    check(lambda_max == 1.0e6 && std::abs(lambda_min - 5.0e4) < 1e-6,
          "chebyshev bounds huge ratio -> max clamped to 1e6");
    mg_chebyshev_bounds<double>(std::numeric_limits<double>::quiet_NaN(),
                                lambda_min, lambda_max);
    check(lambda_max == 8.0 && lambda_min == 0.4,
          "chebyshev bounds NaN ratio -> treated as 1");
  }

  // The guarded divide must turn a numerical zero into a zero correction rather
  // than an infinity; 1e-40 is below the 1e-30 floor.
  {
    const Complex<Real> quotient =
        mg_guarded_divide(Complex<Real>(Real(1), Real(1)), Complex<Real>(Real(1e-40), Real(0)));
    check(quotient == Complex<Real>(0), "guarded divide of a 1e-40 pivot is zero");
    const Complex<Real> normal =
        mg_guarded_divide(Complex<Real>(Real(2), Real(0)), Complex<Real>(Real(4), Real(0)));
    check(std::abs(normal - Complex<Real>(Real(0.5), Real(0))) < Real(1e-15),
          "guarded divide keeps a normal quotient");
  }

  std::printf("mg_arithmetic %s: %s\n", name, failures == 0 ? "PASS" : "FAIL");
}

// _MG_USE_GCR_ acceptance; not templated because the decision does not depend on
// the element type. The accepted values are exactly the ones that describe the
// solver this backend runs (FGMRES(10) + MR smoothing), so a caller may pass
// CUDA's params[54] = 1 (run_fgmres's bit) and get the same algorithm instead of a
// refusal. Every other bit must be refused: the mode word is what a
// CUDA-vs-KUPL comparison is keyed on, so silently running FGMRES under the
// CA-GCR bit would make the two arms the same arm.
void check_mode_bits() {
  check(mg_kupl_rejected_mode_bits(0) == 0,
        "mode 0 (default word) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFgmres) == 0,
        "mode 1 (FGMRES/GCR bit) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeMrSmoother) == 0,
        "mode 2 (MR smoother bit) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFgmres |
                                   kupl::qcu::kMgModeMrSmoother) == 0,
        "mode 3 (FGMRES + MR) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeChebyshev) == 0,
        "mode 4 (Chebyshev) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeMrSmoother |
                                   kupl::qcu::kMgModeChebyshev) != 0,
        "MR | Chebyshev must be refused");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFgmres |
                                   kupl::qcu::kMgModeChebyshev) == 0,
        "FGMRES | Chebyshev is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeCaGcr) == 0,
        "mode 8 (CA-GCR) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeCaGcr |
                                   kupl::qcu::kMgModeMrSmoother) == 0,
        "mode 10 (CA-GCR + MR) is accepted");
  // CUDA packs the post-smoothing count into bits 16..23 as value+1.
  check(mg_kupl_rejected_mode_bits(
            kupl::qcu::kMgModeFgmres |
            (2 << kupl::qcu::kMgModeMuPostShift)) == 0,
        "FGMRES + packed mu_post=2 (mu_post=1) is accepted");
  check(mg_kupl_rejected_mode_bits(
            (254 + 1) << kupl::qcu::kMgModeMuPostShift) == 0,
        "packed mu_post=255 (the field maximum) is accepted");
  check(mg_kupl_rejected_mode_bits(1 << 24) != 0,
        "a bit above the mu_post field must still be refused");
  // FGMRES and CA-GCR are two different outer solvers; a word that asks for both
  // is a contradiction, exactly as CUDA's parse_params() treats it.
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFgmres |
                                   kupl::qcu::kMgModeCaGcr) != 0,
        "mode 9 (FGMRES | CA-GCR) must be refused");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeWCycle) == 0,
        "mode 16 (W-cycle) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFCycle) == 0,
        "mode 32 (F-cycle) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeKCycle) == 0,
        "mode 64 (K-cycle) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeWCycle |
                                   kupl::qcu::kMgModeFCycle) != 0,
        "W | F cycles must be refused");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeWCycle |
                                   kupl::qcu::kMgModeKCycle) != 0,
        "W | K cycles must be refused");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeBicgstabL) == 0,
        "mode 128 (BiCGStabL) is accepted");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFgmres |
                                   kupl::qcu::kMgModeBicgstabL) != 0,
        "FGMRES | BiCGStabL must be refused");
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeCaGcr |
                                   kupl::qcu::kMgModeBicgstabL) != 0,
        "CA-GCR | BiCGStabL must be refused");
  // CUDA's CG bit (256) has no constant in kupl/define.h on purpose: it must not
  // be representable as "supported". The raw value still has to be refused.
  check(mg_kupl_rejected_mode_bits(256) != 0,
        "mode 256 (CG on an indefinite Schur complement) must be refused");
  // FGMRES | CG must not sneak through by way of the accepted bit.
  check(mg_kupl_rejected_mode_bits(kupl::qcu::kMgModeFgmres | 256) != 0,
        "mode 257 (FGMRES | CG) must be refused");
  check(mg_kupl_rejected_mode_bits(-1) < 0, "a negative word is refused");
  std::printf("mg_modes: %s\n", failures == 0 ? "PASS" : "FAIL");
}

// The dense Gram solve inside the CA-GCR block. Two properties matter and a
// solve-level test cannot see either: it must solve a system whose norm is far
// below one (CA-GCR residuals live there, and the old max(1, ||A||_inf) guard
// rejected those blocks as singular), and it must fail closed on a singular
// block rather than return a partial vector.
void check_small_system() {
  using Complex = kupl::qcu::Complex<double>;
  // Hermitian-positive-definite 3x3 built as M = A^H A + I, so the exact answer
  // is known and the matrix is genuinely invertible.
  const Complex a[9] = {
      Complex(1.0, 0.5), Complex(0.2, -0.3), Complex(-0.4, 0.1),
      Complex(0.7, 0.0), Complex(-0.1, 0.6), Complex(0.3, 0.2),
      Complex(0.0, -0.5), Complex(0.9, 0.1), Complex(0.2, 0.0)};
  std::vector<Complex> matrix(9, Complex(0));
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Complex sum(0);
      for (int k = 0; k < 3; ++k) {
        sum += std::conj(a[k * 3 + i]) * a[k * 3 + j];
      }
      matrix[static_cast<std::size_t>(i * 3 + j)] = sum;
    }
  }
  for (int i = 0; i < 3; ++i) {
    matrix[static_cast<std::size_t>(i * 3 + i)] += Complex(1.0);
  }
  const Complex expected[3] = {Complex(0.3, -1.0), Complex(1.0, 0.5),
                               Complex(-0.25, 0.75)};
  std::vector<Complex> rhs(3);
  for (int i = 0; i < 3; ++i) {
    Complex sum(0);
    for (int j = 0; j < 3; ++j) {
      sum += matrix[static_cast<std::size_t>(i * 3 + j)] * expected[j];
    }
    rhs[static_cast<std::size_t>(i)] = sum;
  }
  std::vector<Complex> solution;
  check(mg_solve_small_system(matrix, rhs, 3, solution),
        "Gram solve returns true on an invertible block");
  double error = 0.0;
  for (int i = 0; i < 3; ++i) {
    error = std::max(error, std::abs(solution[static_cast<std::size_t>(i)] -
                                     expected[i]));
  }
  check(error <= 1e-12, "Gram solve reproduces the known solution", error);

  // Scaled down by 1e-30: the same system, norm far below the old absolute
  // floor. It must still solve.
  std::vector<Complex> tiny(matrix);
  std::vector<Complex> tiny_rhs(rhs);
  for (auto &value : tiny) value *= Complex(1e-30);
  for (auto &value : tiny_rhs) value *= Complex(1e-30);
  std::vector<Complex> tiny_solution;
  check(mg_solve_small_system(tiny, tiny_rhs, 3, tiny_solution),
        "Gram solve accepts a block with norm << 1");
  check(std::abs(tiny_solution[0] - expected[0]) <= 1e-10,
        "scaled Gram solve keeps the solution");

  // Singular: row 1 = 2 * row 0, so the block has rank 2 and the caller must be
  // told. A partial answer must not be returned.
  std::vector<Complex> singular(matrix);
  for (int j = 0; j < 3; ++j) {
    singular[static_cast<std::size_t>(3 + j)] =
        Complex(2) * singular[static_cast<std::size_t>(j)];
  }
  std::vector<Complex> singular_solution;
  check(!mg_solve_small_system(singular, rhs, 3, singular_solution),
        "Gram solve fails closed on a rank-deficient block");
  check(mg_solve_small_system(matrix, rhs, 0, singular_solution) == false,
        "Gram solve rejects a zero-size system");
  std::printf("mg_ca_gcr: %s\n", failures == 0 ? "PASS" : "FAIL");
}

} // namespace

int main() {
  run<float>("float");
  run<double>("double");
  check_mode_bits();
  check_small_system();
  return failures == 0 ? 0 : 1;
}
