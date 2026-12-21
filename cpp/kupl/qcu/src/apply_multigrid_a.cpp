#include "kupl/qcu.h"

#include "api_common.hpp"
#include "kupl/lattice_complex.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using kupl::qcu::Complex;

inline std::size_t physical_null_index(
    int E_idx, int e_idx, int ix_f, int iy_f, int iz_f, int it_f, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int ix_c = ix_f / bx;
  const int iy_c = iy_f / by;
  const int iz_c = iz_f / bz;
  const int it_c = it_f / bt;
  const int dx = ix_f - ix_c * bx;
  const int dy = iy_f - iy_c * by;
  const int dz = iz_f - iz_c * bz;
  const int dt = it_f - it_c * bt;
  std::size_t idx = static_cast<std::size_t>(E_idx);
  idx = idx * e + e_idx;
  idx = idx * Xc + ix_c;
  idx = idx * bx + dx;
  idx = idx * Yc + iy_c;
  idx = idx * by + dy;
  idx = idx * Zc + iz_c;
  idx = idx * bz + dz;
  idx = idx * Tc + it_c;
  idx = idx * bt + dt;
  return idx;
}

inline void validate_physical_geometry(int E, int e, int Xf, int Yf, int Zf,
                                       int Tf, int Xc, int Yc, int Zc,
                                       int Tc) {
  if (E <= 0 || e <= 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
      Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0) {
    throw std::runtime_error(
        "physical multigrid transfer dimensions must be positive");
  }
  if (Xf % Xc != 0 || Yf % Yc != 0 || Zf % Zc != 0 || Tf % Tc != 0) {
    throw std::runtime_error(
        "physical multigrid fine dimensions must be block-divisible");
  }
  if (Tf % 2 != 0) {
    throw std::runtime_error(
        "physical multigrid fine time extent must be even");
  }
}

template <typename Real>
void physical_prolong_impl(void *fine_out_v, const void *coarse_in_v,
                           const void *null_vectors_v, int E, int e, int Xf,
                           int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
                           int Tc) {
  if (fine_out_v == nullptr || coarse_in_v == nullptr ||
      null_vectors_v == nullptr) {
    throw std::runtime_error(
        "physical prolong received a null pointer");
  }
  validate_physical_geometry(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  auto *fine_out = static_cast<Complex<Real> *>(fine_out_v);
  const auto *coarse_in =
      static_cast<const Complex<Real> *>(coarse_in_v);
  const auto *null_vectors =
      static_cast<const Complex<Real> *>(null_vectors_v);
  const int half_t = Tf / 2;
  const int64_t sites32 = static_cast<int64_t>(Xf) * Yf * Zf * half_t;
  const int64_t physical_sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
#pragma omp parallel for schedule(static)
  for (int64_t index = 0; index < physical_sites * e; ++index) {
    const int component = static_cast<int>(index % e);
    const int64_t physical = index / e;
    const int tprime = static_cast<int>(physical % Tf);
    int64_t rest = physical / Tf;
    const int z = static_cast<int>(rest % Zf);
    rest /= Zf;
    const int y = static_cast<int>(rest % Yf);
    const int x = static_cast<int>(rest / Yf);
    const int eo = (x + y + z) & 1;
    const int slot = eo ^ (tprime & 1);
    const int tc = tprime / 2;
    const int64_t coarse_site =
        ((static_cast<int64_t>(x / bx) * Yc + y / by) * Zc + z / bz) * Tc +
        tprime / bt;
    Complex<Real> sum(0, 0);
    for (int i = 0; i < E; ++i) {
      const std::size_t null_index = physical_null_index(
          i, component, x, y, z, tprime, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
      sum += null_vectors[null_index] *
             coarse_in[static_cast<int64_t>(i) * coarse_volume + coarse_site];
    }
    const int64_t destination =
        (static_cast<int64_t>(slot) * e + component) * sites32 +
        ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * half_t + tc;
    fine_out[destination] = sum;
  }
}

template <typename Real>
void physical_restrict_impl(void *coarse_out_v, const void *fine_in_v,
                            const void *null_vectors_v, int E, int e, int Xf,
                            int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
                            int Tc) {
  if (coarse_out_v == nullptr || fine_in_v == nullptr ||
      null_vectors_v == nullptr) {
    throw std::runtime_error(
        "physical restrict received a null pointer");
  }
  validate_physical_geometry(E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  auto *coarse_out = static_cast<Complex<Real> *>(coarse_out_v);
  const auto *fine_in = static_cast<const Complex<Real> *>(fine_in_v);
  const auto *null_vectors =
      static_cast<const Complex<Real> *>(null_vectors_v);
  const int half_t = Tf / 2;
  const int64_t sites32 = static_cast<int64_t>(Xf) * Yf * Zf * half_t;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
#pragma omp parallel for schedule(static)
  for (int64_t coarse_site = 0; coarse_site < coarse_volume; ++coarse_site) {
    int64_t value = coarse_site;
    const int ct = static_cast<int>(value % Tc);
    value /= Tc;
    const int cz = static_cast<int>(value % Zc);
    value /= Zc;
    const int cy = static_cast<int>(value % Yc);
    const int cx = static_cast<int>(value / Yc);
    for (int out = 0; out < E; ++out) {
      Complex<Real> total(0, 0);
      for (int component = 0; component < e; ++component) {
        Complex<Real> sum(0, 0);
        for (int dt = 0; dt < bt; ++dt) {
          const int tprime = ct * bt + dt;
          const int tc = tprime / 2;
          for (int dz = 0; dz < bz; ++dz) {
            for (int dy = 0; dy < by; ++dy) {
              for (int dx = 0; dx < bx; ++dx) {
                const int gx = cx * bx + dx;
                const int gy = cy * by + dy;
                const int gz = cz * bz + dz;
                const int eo = (gx + gy + gz) & 1;
                const int slot = eo ^ (tprime & 1);
                const std::size_t null_index = physical_null_index(
                    out, component, gx, gy, gz, tprime, e, Xf, Yf, Zf, Tf,
                    Xc, Yc, Zc, Tc);
                const int64_t site32 =
                    ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) *
                        half_t +
                    tc;
                sum += std::conj(null_vectors[null_index]) *
                       fine_in[(static_cast<int64_t>(slot) * e + component) *
                                   sites32 +
                               site32];
              }
            }
          }
        }
        total += sum;
      }
      coarse_out[static_cast<int64_t>(out) * coarse_volume + coarse_site] =
          total;
    }
  }
}

template <typename Real>
int a_coarse_solve_impl(long long _x_out, long long _b_in,
                        long long _sitting, long long _hop_nn,
                        long long _hop_diag, long long _set_ptrs,
                        long long _params, int max_iter, double tol) {
  const auto *params = kupl::qcu::api::params_pointer(_params);
  const int E = params[kupl::qcu::kMgLevel1E];
  const int X = params[kupl::qcu::kMgLevel1X];
  const int Y = params[kupl::qcu::kMgLevel1Y];
  const int Z = params[kupl::qcu::kMgLevel1Z];
  const int Lt = params[kupl::qcu::kMgLevel1T];
  if (E <= 0 || X <= 0 || Y <= 0 || Z <= 0 || Lt <= 0) {
    throw std::runtime_error("coarse A-solve dimensions must be positive");
  }
  auto set = kupl::qcu::api::lattice_set(_set_ptrs, _params);
  Complex<Real> *x =
      static_cast<Complex<Real> *>(kupl::qcu::api::mutable_pointer(_x_out));
  const Complex<Real> *b =
      static_cast<const Complex<Real> *>(kupl::qcu::api::pointer(_b_in));
  if (x == nullptr || b == nullptr) {
    throw std::runtime_error("coarse A-solve received a null pointer");
  }
  const void *sit = kupl::qcu::api::pointer(_sitting);
  const void *hnn = kupl::qcu::api::pointer(_hop_nn);
  if (sit == nullptr || hnn == nullptr) {
    throw std::runtime_error("coarse A-solve received a null stencil");
  }
  const int64_t n = static_cast<int64_t>(E) * X * Y * Z * Lt;
  std::vector<Complex<Real>> zero_diag;
  const void *hdg = nullptr;
  if (_hop_diag != 0) {
    hdg = kupl::qcu::api::pointer(_hop_diag);
  } else {
    // The A basis is single-hop; a zero diagonal block matches the CUDA
    // behaviour of passing hop_diag == nullptr.
    zero_diag.assign(static_cast<std::size_t>(24) * E * E *
                         static_cast<int64_t>(X) * Y * Z * Lt,
                     Complex<Real>(0, 0));
    hdg = zero_diag.data();
  }
  std::vector<Complex<Real>> r(n), rhat(n), p(n), v(n), s(n), t(n), w(n);
  const auto copy = [&](const Complex<Real> *a, Complex<Real> *c) {
    std::copy(a, a + n, c);
  };
  const auto axpy = [&](Complex<Real> alpha, const Complex<Real> *a,
                        Complex<Real> *c) {
    for (int64_t i = 0; i < n; ++i) {
      c[i] += alpha * a[i];
    }
  };
  const auto dot = [&](const Complex<Real> *a,
                       const Complex<Real> *c) -> Complex<Real> {
    Complex<Real> acc(0, 0);
    for (int64_t i = 0; i < n; ++i) {
      acc += std::conj(a[i]) * c[i];
    }
    return acc;
  };
  const auto norm = [&](const Complex<Real> *a) -> double {
    const Complex<Real> value = dot(a, a);
    return std::sqrt(static_cast<double>(value.real()));
  };
  const auto apply = [&](Complex<Real> *out, const Complex<Real> *in) {
    set->multigrid_coarse_dslash_wide(out, in, sit, hnn, hdg, E, X, Y, Z,
                                      Lt);
  };
  std::fill(x, x + n, Complex<Real>(0, 0));
  std::fill(v.begin(), v.end(), Complex<Real>(0, 0));
  std::fill(p.begin(), p.end(), Complex<Real>(0, 0));
  copy(b, r.data());
  copy(b, rhat.data());
  const double bnorm = norm(b);
  if (bnorm == 0.0) {
    return 0;
  }
  Complex<Real> rho(1, 0), alpha(1, 0), omega(1, 0);
  int it = 0;
  for (; it < max_iter; ++it) {
    const Complex<Real> rho_new = dot(rhat.data(), r.data());
    if (std::abs(rho_new) < 1.0e-300) {
      break;
    }
    const Complex<Real> beta = (rho_new / rho) * (alpha / omega);
    copy(p.data(), w.data());
    axpy(-omega, v.data(), w.data());
    copy(r.data(), p.data());
    axpy(beta, w.data(), p.data());
    apply(v.data(), p.data());
    alpha = rho_new / dot(rhat.data(), v.data());
    copy(r.data(), s.data());
    axpy(-alpha, v.data(), s.data());
    apply(t.data(), s.data());
    const Complex<Real> tt = dot(t.data(), t.data());
    if (std::abs(tt) < 1.0e-300) {
      break;
    }
    omega = dot(t.data(), s.data()) / tt;
    axpy(alpha, p.data(), x);
    axpy(omega, s.data(), x);
    copy(s.data(), r.data());
    axpy(-omega, t.data(), r.data());
    rho = rho_new;
    if (norm(r.data()) / bnorm < tol) {
      ++it;
      break;
    }
  }
  return it;
}

} // namespace

extern "C" {

void applyMultigridPhysicalProlongQcu(
    long long _fine_out, long long _coarse_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  kupl::qcu::api::guarded("MULTIGRID_PHYSICAL_PROLONG", [&] {
    (void)_set_ptrs;
    const auto *params = kupl::qcu::api::params_pointer(_params);
    const int data_type = params[kupl::qcu::kDataType];
    if (data_type == kupl::qcu::kLatC64) {
      physical_prolong_impl<float>(
          kupl::qcu::api::mutable_pointer(_fine_out),
          kupl::qcu::api::pointer(_coarse_in),
          kupl::qcu::api::pointer(_null_vectors), E, e, Xf, Yf, Zf, Tf, Xc,
          Yc, Zc, Tc);
      return;
    }
    if (data_type == kupl::qcu::kLatC128) {
      physical_prolong_impl<double>(
          kupl::qcu::api::mutable_pointer(_fine_out),
          kupl::qcu::api::pointer(_coarse_in),
          kupl::qcu::api::pointer(_null_vectors), E, e, Xf, Yf, Zf, Tf, Xc,
          Yc, Zc, Tc);
      return;
    }
    throw std::runtime_error("unsupported data type");
  });
}

void applyMultigridPhysicalRestrictQcu(
    long long _coarse_out, long long _fine_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  kupl::qcu::api::guarded("MULTIGRID_PHYSICAL_RESTRICT", [&] {
    (void)_set_ptrs;
    const auto *params = kupl::qcu::api::params_pointer(_params);
    const int data_type = params[kupl::qcu::kDataType];
    if (data_type == kupl::qcu::kLatC64) {
      physical_restrict_impl<float>(
          kupl::qcu::api::mutable_pointer(_coarse_out),
          kupl::qcu::api::pointer(_fine_in),
          kupl::qcu::api::pointer(_null_vectors), E, e, Xf, Yf, Zf, Tf, Xc,
          Yc, Zc, Tc);
      return;
    }
    if (data_type == kupl::qcu::kLatC128) {
      physical_restrict_impl<double>(
          kupl::qcu::api::mutable_pointer(_coarse_out),
          kupl::qcu::api::pointer(_fine_in),
          kupl::qcu::api::pointer(_null_vectors), E, e, Xf, Yf, Zf, Tf, Xc,
          Yc, Zc, Tc);
      return;
    }
    throw std::runtime_error("unsupported data type");
  });
}

int applyMultigridACoarseSolveQcu(
    long long _x_out, long long _b_in, long long _sitting,
    long long _hop_nn, long long _hop_diag, long long _set_ptrs,
    long long _params, int max_iter, double tol) {
  return kupl::qcu::api::status_guarded(
      "MULTIGRID_A_COARSE_SOLVE", [&] {
        const auto *params = kupl::qcu::api::params_pointer(_params);
        const int data_type = params[kupl::qcu::kDataType];
        if (data_type == kupl::qcu::kLatC64) {
          return a_coarse_solve_impl<float>(
              _x_out, _b_in, _sitting, _hop_nn, _hop_diag, _set_ptrs,
              _params, max_iter, tol);
        }
        if (data_type == kupl::qcu::kLatC128) {
          return a_coarse_solve_impl<double>(
              _x_out, _b_in, _sitting, _hop_nn, _hop_diag, _set_ptrs,
              _params, max_iter, tol);
        }
        throw std::runtime_error("unsupported data type");
      });
}

} // extern "C"
