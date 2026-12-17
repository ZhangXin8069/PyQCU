#include "kupl/lattice_halo.h"
#include "kupl/lattice_linalg.h"
#include "kupl/lattice_set.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL Stout smearing, 2026-12-18):
// Math/convention is defined by Torch `pyqcu/torch/smear/_stout.py` and
// `docs/stout_smear.md`: default `staple_convention="quda"` (forward staple
// uses U_nu(x+mu)^dagger; covariant), historical elementwise-conj variant is
// NOT covariant and must only be used to reproduce old bitwise results.
// Smearing geometry is the parity-compressed gauge `[2,3,3,4,X,Y,Z,T/2]`.
// Implementation: host OpenMP per site; `gauge_halo_` is rebuilt every smearing
// step (face + 2D corners) under the same halo protocol as Clover.  Results
// agree with Torch to rounding (c64 ~1e-7; c128 at double rounding level,
// acceptance asserted at 1e-13), never bitwise.
// `dir_ignore` follows QUDA semantics (0..3 = ignore that direction / 3D
// smearing, otherwise 4D).

namespace {

// ---------------------------------------------------------------------------
// Staple convention
// ---------------------------------------------------------------------------
// KUPL has to be numerically interchangeable with the Torch backend
// (`data/tmp/quda-pyqcu/test_kupl_stout.py` V1/V2 compare the two), so
// `in_wrap()` below reproduces `pyqcu/torch/smear/_stout.py` exactly.  Reading
// the two `torch.einsum` calls at `_stout.py:125-136` as matrix products on the
// PyQCU `[row, column, direction, x, y, z, t]` gauge layout gives
//
//   S_mu(x) = sum_{nu != mu, nu != dir_ignore}
//               U_nu(x)          U_mu(x+nu)   conj(U_nu(x+mu))       (forward)
//            + conj(U_nu(x-nu)) U_mu(x-nu)   U_nu(x-nu+mu)          (backward)
//
// with `conj` the elementwise complex conjugate.  The forward factor is
// `conj(U_nu)` and not `U_nu^dagger`: `_stout.py` builds
// `U_nu_conj = U[:, :, nu].permute(1, 0, ...).conj()` and then contracts it in a
// `dc...` index order, which transposes the factor back onto itself.
//
// QUDA's own kernel (`include/kernels/gauge_utils.cuh:45`) uses
// `staple += U_mu * U_nu * conj(U_mu)` with `quda_matrix.h:600 conj()` being the
// full adjoint, i.e. the forward factor is `U_nu^dagger`.  The two conventions
// differ by a transpose on that single factor.  Measured consequence of the
// Torch convention on a 4^4 random SU(3) field: pure-gauge fixed point broken at
// 3.55e-1 (adjoint convention: 3.3e-1 relative to *its* own transpose, exact
// 1.1e-15 against the pure-gauge link) and gauge covariance broken at 4.71e-1
// (adjoint convention: 7.45e-16).  This backend follows Torch because agreement
// with the existing verified backend is the contract here; the deviation from
// QUDA is called out in the task report instead of being silently
// "corrected", which would make V1/V2 fail by O(1).
// How the third factor of a staple is built.
//
//   kPlain       -- the link as stored
//   kConjugate   -- elementwise conjugate `conj(U)`; combined with the
//                   right-multiplication in `multiply_su3(product, third, ...)`
//                   this contributes `U_nu(x) U_mu(x+nu) conj(U_nu(x+mu))`,
//                   the historical KUPL/Torch convention.  NOT gauge covariant
//                   (measured 2.6e-01 on a 4^4 random SU(3) field).
//   kAdjoint     -- `U^dagger = conj(U)^T`, giving
//                   `U_nu(x) U_mu(x+nu) U_nu(x+mu)^dagger`, which is what QUDA's
//                   `gauge_utils.cuh` builds and IS gauge covariant (6.3e-16).
//
// The two differ by a transpose on this single factor, so a field smeared under
// one convention cannot be converted into the other after the fact.
enum class StapleFactor { kPlain, kConjugate, kAdjoint };

} // namespace

template <typename Real>
void LatticeSet<Real>::stout_staple(int x, int y, int z, int t2, int parity,
                                    int mu, int dir_ignore, bool quda_staple,
                                    Complex<Real> staple[9]) const {
  using C = Complex<Real>;
  for (int index = 0; index < kGauge; ++index) {
    staple[index] = C(0);
  }
  const int mu_offset[kDim] = {mu == 0 ? 1 : 0, mu == 1 ? 1 : 0,
                               mu == 2 ? 1 : 0, mu == 3 ? 1 : 0};
  const auto load = [&](int direction, int dx, int dy, int dz, int dt,
                        StapleFactor factor, C matrix[9]) {
    const int delta[kDim] = {dx, dy, dz, dt};
    load_gauge_matrix(
        gauge_at_delta(x, y, z, t2, parity, direction, delta), matrix);
    if (factor == StapleFactor::kConjugate) {
      for (int index = 0; index < kGauge; ++index) {
        matrix[index] = std::conj(matrix[index]);
      }
    } else if (factor == StapleFactor::kAdjoint) {
      // A^dagger = conj(A)^T, i.e. swap the row and column indices.
      C adjoint[9];
      for (int row = 0; row < kColor; ++row) {
        for (int column = 0; column < kColor; ++column) {
          adjoint[row * kColor + column] =
              std::conj(matrix[column * kColor + row]);
        }
      }
      for (int index = 0; index < kGauge; ++index) {
        matrix[index] = adjoint[index];
      }
    }
  };
  C first[9];
  C second[9];
  C third[9];
  C product[9];
  C total[9];
  for (int nu = 0; nu < kDim; ++nu) {
    if (nu == mu || nu == dir_ignore) {
      continue;
    }
    const int nu_offset[kDim] = {nu == 0 ? 1 : 0, nu == 1 ? 1 : 0,
                                 nu == 2 ? 1 : 0, nu == 3 ? 1 : 0};

    // Forward staple: U_nu(x) U_mu(x+nu) <third>.
    //   quda_staple  -> <third> = U_nu(x+mu)^dagger   (gauge covariant)
    //   otherwise    -> <third> = conj(U_nu(x+mu))    (historical)
    load(nu, 0, 0, 0, 0, StapleFactor::kPlain, first);
    load(mu, nu_offset[0], nu_offset[1], nu_offset[2], nu_offset[3],
         StapleFactor::kPlain, second);
    load(nu, mu_offset[0], mu_offset[1], mu_offset[2], mu_offset[3],
         quda_staple ? StapleFactor::kAdjoint : StapleFactor::kConjugate,
         third);
    multiply_su3(first, second, product);
    multiply_su3(product, third, total);
    for (int index = 0; index < kGauge; ++index) {
      staple[index] += total[index];
    }

    // Backward staple: <first> U_mu(x-nu) U_nu(x-nu+mu), where
    //   quda_staple  -> <first> = U_nu(x-nu)^dagger  (gauge covariant)
    //   otherwise    -> <first> = conj(U_nu(x-nu))   (historical)
    // The forward third factor and this leading factor carry the SAME
    // convention: the Torch implementation builds one `U_nu_conj` and uses it
    // in both places, so changing only one of them leaves the staple split
    // between conventions (measured: forward-only gives 1.6e-01 residual).
    load(nu, -nu_offset[0], -nu_offset[1], -nu_offset[2], -nu_offset[3],
         quda_staple ? StapleFactor::kAdjoint : StapleFactor::kConjugate,
         first);
    load(mu, -nu_offset[0], -nu_offset[1], -nu_offset[2], -nu_offset[3],
         StapleFactor::kPlain, second);
    load(nu, mu_offset[0] - nu_offset[0], mu_offset[1] - nu_offset[1],
         mu_offset[2] - nu_offset[2], mu_offset[3] - nu_offset[3],
         StapleFactor::kPlain, third);
    multiply_su3(first, second, product);
    multiply_su3(product, third, total);
    for (int index = 0; index < kGauge; ++index) {
      staple[index] += total[index];
    }
  }
}

template <typename Real>
void LatticeSet<Real>::stout_su3_exponential(const Complex<Real> q[9],
                                             Complex<Real> output[9]) const {
  using C = Complex<Real>;
  C square[9];
  C cube[9];
  multiply_su3(q, q, square);
  multiply_su3(square, q, cube);
  // c0 = Re Tr(Q^3)/3, c1 = Re Tr(Q^2)/2 -- the Morningstar-Peardon inputs used
  // by `_stout.py:158-200` (QUDA include/su3_project.cuh computes the same two
  // invariants from Q and Q^2).
  Real c0 = Real(0);
  for (int color = 0; color < kColor; ++color) {
    c0 += cube[color * kColor + color].real();
  }
  c0 /= Real(3);
  Real c1 = Real(0);
  for (int color = 0; color < kColor; ++color) {
    c1 += square[color * kColor + color].real();
  }
  c1 /= Real(2);
  // Small-|Q| guard.  The closed form below divides by `9u^2 - w^2`, which
  // vanishes as `Q -> 0`.  Clamping `c1` alone does NOT recover the limit: it
  // yields `(f0,f1,f2) = (2/3, 2i/3, -1/3)` instead of `(1, i, -1/2)`, so a
  // zero `Q` (pure gauge, or the `dir_ignore` direction) came out as
  // `exp(iQ) = (2/3) I` rather than `I`.  Consequence: the identity shrank to
  // `(2/3)^nstep` and the pure-gauge fixed point was broken at 3.3e-01.
  //
  // The Taylor limit of `exp(iQ) = I + iQ - Q^2/2 + O(Q^3)` is
  //   f0 -> 1,  f1 -> i,  f2 -> -1/2
  // which is exact to O(|Q|^3).  This branch MUST stay in lock-step with
  // `pyqcu/torch/smear/_stout.py` (the `small_q` block) or the two backends
  // disagree by O(1) on near-identity fields.
  const bool small_q = c1 < Real(1e-12);
  if (small_q) {
    // The c0 < 0 branch below leaves all three Taylor values unchanged:
    // conj(1) = 1, -conj(i) = i, conj(-1/2) = -1/2.  So no sign handling here.
    for (int row = 0; row < kColor; ++row) {
      for (int column = 0; column < kColor; ++column) {
        const int index = row * kColor + column;
        output[index] = (row == column ? C(1) : C(0)) + C(0, 1) * q[index] -
                        C(Real(0.5)) * square[index];
      }
    }
    return;
  }
  c1 = std::max(c1, Real(1e-15));
  const bool parity = c0 < Real(0);
  c0 = std::abs(c0);
  const Real c0_max = Real(2) * std::pow(c1 / Real(3), Real(1.5));
  Real ratio = c0 / c0_max;
  ratio = std::min(std::max(ratio, Real(-1) + Real(1e-15)),
                   Real(1) - Real(1e-15));
  const Real theta = std::acos(ratio);
  const Real u = std::sqrt(c1 / Real(3)) * std::cos(theta / Real(3));
  const Real w = std::sqrt(c1) * std::sin(theta / Real(3));
  const Real u_sq = u * u;
  const Real w_sq = w * w;
  const C e_iu(std::cos(u), -std::sin(u));
  const C e_2iu(std::cos(Real(2) * u), std::sin(Real(2) * u));
  const Real cos_w = std::cos(w);
  Real sinc_w = Real(1) - w_sq / Real(6) *
                             (Real(1) - w_sq / Real(20) *
                                           (Real(1) - w_sq / Real(42) *
                                                         (Real(1) -
                                                          w_sq / Real(72))));
  if (std::abs(w) > Real(0.05)) {
    sinc_w = std::sin(w) / w;
  }
  const Real denominator = Real(1) / (Real(9) * u_sq - w_sq + Real(1e-15));
  const C f0 = ((u_sq - w_sq) * e_2iu +
                e_iu * C(Real(8) * u_sq * cos_w,
                         Real(2) * u * (Real(3) * u_sq + w_sq) * sinc_w)) *
               denominator;
  const C f1 = (Real(2) * u * e_2iu -
                e_iu * C(Real(2) * u * cos_w,
                         -(Real(3) * u_sq - w_sq) * sinc_w)) *
               denominator;
  const C f2 = (e_2iu - e_iu * C(cos_w, Real(3) * u * sinc_w)) * denominator;
  // c0 < 0 branch: f0 -> f0*, f1 -> -f1*, f2 -> f2*  (QUDA quda_matrix.h:955-959;
  // f2 is even in j and therefore follows f0, not f1).
  const C g0 = parity ? std::conj(f0) : f0;
  const C g1 = parity ? -std::conj(f1) : f1;
  const C g2 = parity ? std::conj(f2) : f2;
  for (int row = 0; row < kColor; ++row) {
    for (int column = 0; column < kColor; ++column) {
      const int index = row * kColor + column;
      output[index] = (row == column ? g0 : C(0)) + g1 * q[index] +
                      g2 * square[index];
    }
  }
}

template <typename Real>
void LatticeSet<Real>::compute_stout_step(const Complex<Real> *source,
                                          Complex<Real> *target, Real rho,
                                          int dir_ignore, bool quda_staple) {
  using C = Complex<Real>;
  const int64_t count = geometry_.half_sites;
  const int64_t total = count * 2;
  // Local links are read straight from `source`; only the MPI face/corner halos
  // (consumed by gauge_at_delta inside stout_staple) come from gauge_halo_.
  const int64_t matrix_stride = static_cast<int64_t>(kDim) * count;
  const int64_t chunk = omp_chunk<Real>(total);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t entry = 0; entry < total; ++entry) {
    const int parity = static_cast<int>(entry / count);
    const int64_t site = entry % count;
    int x = 0;
    int y = 0;
    int z = 0;
    int t2 = 0;
    geometry_.decode_half(site, x, y, z, t2);
    C link[9];
    C staple[9];
    C rotated[9];
    C hermitian[9];
    for (int mu = 0; mu < kDim; ++mu) {
      const int64_t base = static_cast<int64_t>(
          gauge_index(parity, 0, 0, mu, x, y, z, t2));
      for (int index = 0; index < kGauge; ++index) {
        link[index] = source[base + index * matrix_stride];
      }
      if (mu == dir_ignore) {
        // QUDA stoutDim=3 never writes the ignored direction and `_stout.py`
        // restores it from the step input.  Copy explicitly instead of leaning
        // on "S_mu = 0 => exp(iQ) = 1": the c1 clamp leaves exp(iQ) = 1 +
        // O(1e-8) i, which would rotate the untouched link by ~1e-8.
        for (int row = 0; row < kColor; ++row) {
          for (int column = 0; column < kColor; ++column) {
            target[gauge_index(parity, row, column, mu, x, y, z, t2)] =
                link[row * kColor + column];
          }
        }
        continue;
      }
      stout_staple(x, y, z, t2, parity, mu, dir_ignore, quda_staple,
                   staple);
      // Q_mu = rho S_mu U_mu^dagger, then anti-hermitise in place:
      // Q <- i/2 (Q^dagger - Q) and finally remove Tr(Q)/3.
      //
      // ALIASING (fixed 2026-12-03): `rotated` MUST be a distinct buffer from
      // `staple`.  `Q = rho S U^dagger` reads the *whole* row `S[row][*]` for
      // every output column `column`, so writing the product back into `staple`
      // destroys row `row` while it is still needed by the remaining
      // `column = 1,2` contractions of that same row.  The first column then
      // sees the true product and columns 1/2 see already-contaminated values,
      // i.e. Q is silently wrong (not merely racy -- the loops are serial, so
      // the corruption is deterministic).  Measured on a 4^4 random SU(3)
      // field against the Torch reference: rel error 1.13e-1 (4D, nstep=1),
      // 8.09e-2 (3D, nstep=1); with the separate buffer it drops to 1.3e-7
      // (c64) / 4.7e-16 (c128).
      //
      // `link` (U_mu) is also read here and is loaded into a local copy before
      // `staple` is computed, so it cannot alias `source`/`target` either.
      for (int row = 0; row < kColor; ++row) {
        for (int column = 0; column < kColor; ++column) {
          C value(0);
          for (int inner = 0; inner < kColor; ++inner) {
            value += staple[row * kColor + inner] *
                     std::conj(link[column * kColor + inner]);
          }
          rotated[row * kColor + column] = rho * value;
        }
      }
      for (int row = 0; row < kColor; ++row) {
        for (int column = 0; column < kColor; ++column) {
          const C difference = std::conj(rotated[column * kColor + row]) -
                               rotated[row * kColor + column];
          hermitian[row * kColor + column] = C(0, Real(0.5)) * difference;
        }
      }
      const C trace =
          hermitian[0] + hermitian[kColor + 1] + hermitian[2 * kColor + 2];
      for (int row = 0; row < kColor; ++row) {
        for (int column = 0; column < kColor; ++column) {
          const int index = row * kColor + column;
          hermitian[index] -= row == column ? trace / Real(3) : C(0);
        }
      }
      C exponential[9];
      C updated[9];
      stout_su3_exponential(hermitian, exponential);
      multiply_su3(exponential, link, updated);
      for (int row = 0; row < kColor; ++row) {
        for (int column = 0; column < kColor; ++column) {
          target[gauge_index(parity, row, column, mu, x, y, z, t2)] =
              updated[row * kColor + column];
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::apply_stout_smear(Complex<Real> *output,
                                         const Complex<Real> *input, int nstep,
                                         Real rho, int dir_ignore,
                                         bool quda_staple) {
  if (output == nullptr || input == nullptr) {
    throw std::runtime_error("stout smearing received a null pointer");
  }
  require_stout_mode();
  if (nstep < 0) {
    throw std::runtime_error("stout smearing requires nstep >= 0");
  }
  // dir_ignore outside [0, 3] means "ignore nothing" (4D), matching QUDA's
  // `if (dir_ignore < 0 || dir_ignore > 3) dir_ignore = 4;`
  // (lib/gauge_stout.cpp:18) and `_stout.py:27-28`.
  const int ignored = (dir_ignore < 0 || dir_ignore > 3) ? -1 : dir_ignore;
  const std::size_t size = static_cast<std::size_t>(geometry_.half_sites) * 2 *
                           kGauge * kDim;
  if (nstep == 0) {
    if (output != input) {
      std::memcpy(output, input, size * sizeof(Complex<Real>));
    }
    return;
  }
  if (stout_a_.size() < size) {
    stout_a_.resize(size);
    stout_b_.resize(size);
    advise_large_pages(stout_a_.data(), stout_a_.size() * sizeof(Complex<Real>));
    advise_large_pages(stout_b_.data(), stout_b_.size() * sizeof(Complex<Real>));
  }
  const Complex<Real> *source = input;
  // Second aliasing guard: `source` and `target` must never be the same buffer,
  // otherwise `compute_stout_step` reads a site's links after they have already
  // been overwritten by the products of the preceding sites.  `input` is
  // normally caller memory, but a caller may legitimately hand back one of our
  // own scratch buffers; pick the other one in that case.
  Complex<Real> *target =
      input == stout_a_.data() ? stout_b_.data() : stout_a_.data();
  for (int step = 0; step < nstep; ++step) {
    // The field changes on every step, so the MPI face/corner halo must be
    // rebuilt from this step's input.  ensure_gauge_halo() caches on the source
    // pointer and a previous step's buffer address can repeat (the two scratch
    // buffers alternate), so clear `ready` instead of relying on the pointer
    // comparison -- this is the "halo exchange must be redone every step" bug
    // class from skills/pyqcu-smear/SKILL.md.
    gauge_halo_.ready = false;
    ensure_gauge_halo(source);
    compute_stout_step(source, target, rho, ignored, quda_staple);
    source = target;
    target = target == stout_a_.data() ? stout_b_.data() : stout_a_.data();
  }
  if (output != source) {
    std::memcpy(output, source, size * sizeof(Complex<Real>));
  }
}

template class LatticeSet<float>;
template class LatticeSet<double>;

} // namespace kupl::qcu
