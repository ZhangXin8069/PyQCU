#include "kupl/qcu.h"

#include "api_common.hpp"
#include "kupl/lattice_complex.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using kupl::qcu::Complex;

constexpr int kSetupRuns = 33;
constexpr int kSetupShifts[kSetupRuns][4] = {
    {0, 0, 0, 0}, {1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0},
    {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}, {0, 0, 0, -1},
    {1, 1, 0, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {-1, 1, 0, 0},
    {1, 0, 1, 0}, {-1, 0, -1, 0}, {1, 0, -1, 0}, {-1, 0, 1, 0},
    {1, 0, 0, 1}, {-1, 0, 0, -1}, {1, 0, 0, -1}, {-1, 0, 0, 1},
    {0, 1, 1, 0}, {0, -1, -1, 0}, {0, 1, -1, 0}, {0, -1, 1, 0},
    {0, 1, 0, 1}, {0, -1, 0, -1}, {0, 1, 0, -1}, {0, -1, 0, 1},
    {0, 0, 1, 1}, {0, 0, -1, -1}, {0, 0, 1, -1}, {0, 0, -1, 1}};

inline std::size_t transition_null_index(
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

inline bool transition_cholesky(std::complex<double> *a, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      std::complex<double> sum = a[i * n + j];
      for (int k = 0; k < j; ++k) {
        sum -= a[i * n + k] * std::conj(a[j * n + k]);
      }
      if (i == j) {
        if (sum.real() <= 0.0 || !std::isfinite(sum.real())) {
          return false;
        }
        a[i * n + i] = std::sqrt(sum.real());
      } else {
        a[i * n + j] = sum / a[j * n + j];
      }
    }
  }
  return true;
}

inline void transition_cholesky_solve(const std::complex<double> *l, int n,
                                      std::complex<double> *x) {
  for (int i = 0; i < n; ++i) {
    std::complex<double> sum = x[i];
    for (int k = 0; k < i; ++k) {
      sum -= l[i * n + k] * x[k];
    }
    x[i] = sum / l[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    std::complex<double> sum = x[i];
    for (int k = i + 1; k < n; ++k) {
      sum -= std::conj(l[k * n + i]) * x[k];
    }
    x[i] = sum / l[i * n + i];
  }
}

struct ShiftTables {
  std::array<std::array<int, 4>, 8> nearest{};
  std::array<std::array<int, 4>, 24> diagonal{};
};

ShiftTables build_shift_tables() {
  ShiftTables tables;
  for (int dim = 0; dim < 4; ++dim) {
    for (int sign_index = 0; sign_index < 2; ++sign_index) {
      tables.nearest[sign_index * 4 + dim][dim] =
          sign_index == 0 ? 1 : -1;
    }
  }
  static constexpr int pair_first[6] = {0, 0, 0, 1, 1, 2};
  static constexpr int pair_second[6] = {1, 2, 3, 2, 3, 3};
  for (int pair = 0; pair < 6; ++pair) {
    for (int first = 0; first < 2; ++first) {
      for (int second = 0; second < 2; ++second) {
        std::array<int, 4> shift{};
        shift[pair_first[pair]] = first == 0 ? 1 : -1;
        shift[pair_second[pair]] = second == 0 ? 1 : -1;
        tables.diagonal[(first * 2 + second) * 6 + pair] = shift;
      }
    }
  }
  return tables;
}

template <typename Real>
void apply_parent_stencil(Complex<Real> *out, const Complex<Real> *in,
                          const Complex<Real> *sitting,
                          const Complex<Real> *hop_nn,
                          const Complex<Real> *hop_diag, int e, int Xf,
                          int Yf, int Zf, int Tf,
                          const std::vector<int64_t> &nn_site,
                          const std::vector<int64_t> &diag_site) {
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  for (int out_c = 0; out_c < e; ++out_c) {
    Complex<Real> *dst = out + static_cast<int64_t>(out_c) * sites;
    for (int64_t site = 0; site < sites; ++site) {
      Complex<Real> sum(0, 0);
      for (int in_c = 0; in_c < e; ++in_c) {
        const std::size_t coeff =
            (static_cast<std::size_t>(out_c) * e + in_c) * sites + site;
        sum += sitting[coeff] *
               in[static_cast<std::int64_t>(in_c) * sites + site];
      }
      for (int direction = 0; direction < 8; ++direction) {
        const int64_t nbr = nn_site[static_cast<std::size_t>(direction) * sites + site];
        for (int in_c = 0; in_c < e; ++in_c) {
          const std::size_t coeff =
              (static_cast<std::size_t>(direction) * e * e +
               static_cast<std::size_t>(out_c) * e + in_c) *
                  sites +
              site;
          sum += hop_nn[coeff] *
                 in[static_cast<std::int64_t>(in_c) * sites + nbr];
        }
      }
      for (int direction = 0; direction < 24; ++direction) {
        const int64_t nbr =
            diag_site[static_cast<std::size_t>(direction) * sites + site];
        for (int in_c = 0; in_c < e; ++in_c) {
          const std::size_t coeff =
              (static_cast<std::size_t>(direction) * e * e +
               static_cast<std::size_t>(out_c) * e + in_c) *
                  sites +
              site;
          sum += hop_diag[coeff] *
                 in[static_cast<std::int64_t>(in_c) * sites + nbr];
        }
      }
      dst[site] = sum;
    }
  }
}

template <typename Real>
int transition_setup_impl(void *sitting_v, void *hop_nn_v, void *hop_diag_v,
                          long long null_vectors_ptr,
                          long long parent_sitting_ptr,
                          long long parent_hop_nn_ptr,
                          long long parent_hop_diag_ptr,
                          long long set_ptrs_ptr, long long params_ptr,
                          int E, int e, int Xf, int Yf, int Zf, int Tf,
                          int Xc, int Yc, int Zc, int Tc, int batch_size) {
  if (sitting_v == nullptr || hop_nn_v == nullptr || hop_diag_v == nullptr ||
      null_vectors_ptr == 0 || parent_sitting_ptr == 0 ||
      parent_hop_nn_ptr == 0 || parent_hop_diag_ptr == 0 ||
      set_ptrs_ptr == 0 || params_ptr == 0 || E <= 0 || e <= 0 ||
      Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 || Xc <= 0 || Yc <= 0 ||
      Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
      batch_size <= 0 || batch_size > 64) {
    return 1;
  }
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  if (bx < 2 || by < 2 || bz < 2 || bt < 2) {
    return 7;
  }
  auto *sitting = static_cast<Complex<Real> *>(sitting_v);
  auto *hop_nn = static_cast<Complex<Real> *>(hop_nn_v);
  auto *hop_diag = static_cast<Complex<Real> *>(hop_diag_v);
  const auto *null_vectors =
      reinterpret_cast<const Complex<Real> *>(null_vectors_ptr);
  const auto *parent_sitting =
      reinterpret_cast<const Complex<Real> *>(parent_sitting_ptr);
  const auto *parent_hop_nn =
      reinterpret_cast<const Complex<Real> *>(parent_hop_nn_ptr);
  const auto *parent_hop_diag =
      reinterpret_cast<const Complex<Real> *>(parent_hop_diag_ptr);

  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume =
      static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t coarse = coarse_volume;
  const int64_t field = static_cast<int64_t>(e) * sites;

  std::vector<std::complex<double>> tags_host(
      static_cast<std::size_t>(kSetupRuns) * coarse_volume);
  std::vector<Complex<Real>> tags_real(tags_host.size());
  uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
  const auto next_uniform = [&rng_state]() {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(rng_state >> 11) *
           (1.0 / 9007199254740992.0);
  };
  const auto next_gauss = [&next_uniform]() {
    const double u1 = std::max(next_uniform(), 1e-300);
    const double u2 = next_uniform();
    return std::sqrt(-2.0 * std::log(u1)) *
           std::cos(2.0 * 3.14159265358979323846 * u2);
  };
  for (std::size_t i = 0; i < tags_host.size(); ++i) {
    tags_host[i] = std::complex<double>(next_gauss(), next_gauss());
    tags_real[i] = Complex<Real>(static_cast<Real>(tags_host[i].real()),
                                 static_cast<Real>(tags_host[i].imag()));
  }

  // Precompute wrapped neighbour site indices for the parent coarse box.
  const int dims[4] = {Xf, Yf, Zf, Tf};
  const ShiftTables tables = build_shift_tables();
  std::vector<int64_t> nn_site(8 * static_cast<std::size_t>(sites));
  std::vector<int64_t> diag_site(24 * static_cast<std::size_t>(sites));
#pragma omp parallel for schedule(static) if(sites >= 4096)
  for (int64_t site = 0; site < sites; ++site) {
    int coordinate[4];
    int64_t rest = site;
    coordinate[3] = static_cast<int>(rest % Tf);
    rest /= Tf;
    coordinate[2] = static_cast<int>(rest % Zf);
    rest /= Zf;
    coordinate[1] = static_cast<int>(rest % Yf);
    coordinate[0] = static_cast<int>(rest / Yf);
    for (int direction = 0; direction < 8; ++direction) {
      int64_t target = 0;
      for (int dim = 0; dim < 4; ++dim) {
        int value = (coordinate[dim] + tables.nearest[direction][dim] +
                     dims[dim]) %
                    dims[dim];
        target = target * dims[dim] + value;
      }
      nn_site[static_cast<std::size_t>(direction) * sites + site] = target;
    }
    for (int direction = 0; direction < 24; ++direction) {
      int64_t target = 0;
      for (int dim = 0; dim < 4; ++dim) {
        int value = (coordinate[dim] + tables.diagonal[direction][dim] +
                     dims[dim]) %
                    dims[dim];
        target = target * dims[dim] + value;
      }
      diag_site[static_cast<std::size_t>(direction) * sites + site] = target;
    }
  }

  const int64_t q_entries =
      static_cast<int64_t>(kSetupRuns) * E * E * coarse_volume;
  std::vector<Complex<Real>> q(static_cast<std::size_t>(q_entries), Complex<Real>(0, 0));

  const int64_t coarse_site_count = coarse_volume;
  for (int probe = 0; probe < E; ++probe) {
#pragma omp parallel for schedule(static)
    for (int run = 0; run < kSetupRuns; ++run) {
      std::vector<Complex<Real>> src(static_cast<std::size_t>(field));
      std::vector<Complex<Real>> schur(static_cast<std::size_t>(field));
      // Tagged probe fill over the parent coarse lattice.
      for (int64_t index = 0; index < field; ++index) {
          const int component = static_cast<int>(index % e);
          const int64_t site = index / e;
          int64_t rest = site;
          const int t = static_cast<int>(rest % Tf);
          rest /= Tf;
          const int z = static_cast<int>(rest % Zf);
          rest /= Zf;
          const int y = static_cast<int>(rest % Yf);
          const int x = static_cast<int>(rest / Yf);
          const int64_t coarse_site =
              ((static_cast<int64_t>(x / bx) * Yc + y / by) * Zc +
               z / bz) *
                  Tc +
              t / bt;
          const std::size_t null_index = transition_null_index(
              probe, component, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc,
              Tc);
          src[static_cast<std::size_t>(component) * sites + site] =
              null_vectors[null_index] *
              tags_real[static_cast<std::size_t>(run) * coarse_volume +
                        coarse_site];
        }
        apply_parent_stencil<Real>(
            schur.data(), src.data(), parent_sitting,
            parent_hop_nn, parent_hop_diag, e, Xf, Yf, Zf, Tf,
            nn_site, diag_site);
        const int64_t q_base =
            ((static_cast<int64_t>(run) * E) * E + probe) * coarse_volume;
        for (int out = 0; out < E; ++out) {
          const int64_t q_out =
              ((static_cast<int64_t>(run) * E + out) * E + probe) *
              coarse_volume;
          for (int64_t c = 0; c < coarse_site_count; ++c) {
            int64_t rest = c;
            const int ct = static_cast<int>(rest % Tc);
            rest /= Tc;
            const int cz = static_cast<int>(rest % Zc);
            rest /= Zc;
            const int cy = static_cast<int>(rest % Yc);
            rest /= Yc;
            const int cx = static_cast<int>(rest);
            Complex<Real> total(0, 0);
            for (int component = 0; component < e; ++component) {
              for (int dt = 0; dt < bt; ++dt) {
                for (int dz = 0; dz < bz; ++dz) {
                  for (int dy = 0; dy < by; ++dy) {
                    for (int dx = 0; dx < bx; ++dx) {
                      const int gx = cx * bx + dx;
                      const int gy = cy * by + dy;
                      const int gz = cz * bz + dz;
                      const int gt = ct * bt + dt;
                      const int64_t local_site =
                          ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) *
                              Tf +
                          gt;
                      const std::size_t null_index = transition_null_index(
                          out, component, gx, gy, gz, gt, e, Xf, Yf, Zf, Tf,
                          Xc, Yc, Zc, Tc);
                      total += std::conj(null_vectors[null_index]) *
                               schur[static_cast<std::size_t>(
                                   static_cast<int64_t>(component) * sites +
                                   local_site)];
                    }
                  }
                }
              }
            }
            q[static_cast<std::size_t>(q_out + c)] = total;
          }
        }
        (void)q_base;
    }
  }

  std::vector<Complex<Real>> w_sit(static_cast<std::size_t>(E) * E * coarse,
                                    Complex<Real>(0, 0));
  std::vector<Complex<Real>> w_nn(
      static_cast<std::size_t>(8) * E * E * coarse, Complex<Real>(0, 0));
  std::vector<Complex<Real>> w_dg(
      static_cast<std::size_t>(24) * E * E * coarse, Complex<Real>(0, 0));
  const int coarse_dims[4] = {Xc, Yc, Zc, Tc};
  std::atomic<int> assembly_error{0};
#pragma omp parallel for schedule(static) if(coarse_volume >= 64)
  for (int64_t c = 0; c < coarse_volume; ++c) {
    if (assembly_error.load() != 0) {
      continue;
    }
    std::vector<int> target_index(kSetupRuns);
    std::vector<int64_t> targets;
    std::vector<int> multiplicity;
    int center[4];
    int64_t rest = c;
    center[3] = static_cast<int>(rest % Tc);
    rest /= Tc;
    center[2] = static_cast<int>(rest % Zc);
    rest /= Zc;
    center[1] = static_cast<int>(rest % Yc);
    center[0] = static_cast<int>(rest / Yc);
    for (int s = 0; s < kSetupRuns; ++s) {
      int64_t target = 0;
      for (int dim = 0; dim < 4; ++dim) {
        const int coord = (center[dim] + kSetupShifts[s][dim] +
                           coarse_dims[dim]) %
                          coarse_dims[dim];
        target = target * coarse_dims[dim] + coord;
      }
      int slot = -1;
      for (std::size_t k = 0; k < targets.size(); ++k) {
        if (targets[k] == target) {
          slot = static_cast<int>(k);
          break;
        }
      }
      if (slot < 0) {
        slot = static_cast<int>(targets.size());
        targets.push_back(target);
        multiplicity.push_back(0);
      }
      target_index[static_cast<std::size_t>(s)] = slot;
      multiplicity[static_cast<std::size_t>(slot)] += 1;
    }
    const int nb = static_cast<int>(targets.size());
    std::vector<std::complex<double>> normal(
        static_cast<std::size_t>(nb) * nb, 0.0);
    for (int r = 0; r < kSetupRuns; ++r) {
      for (int a = 0; a < nb; ++a) {
        const std::complex<double> ra =
            tags_host[static_cast<std::size_t>(r) * coarse_volume +
                      targets[static_cast<std::size_t>(a)]];
        for (int b = 0; b < nb; ++b) {
          const std::complex<double> rb =
              tags_host[static_cast<std::size_t>(r) * coarse_volume +
                        targets[static_cast<std::size_t>(b)]];
          normal[static_cast<std::size_t>(a) * nb + b] +=
              std::conj(ra) * rb;
        }
      }
    }
    if (!transition_cholesky(normal.data(), nb)) {
      assembly_error.store(8);
      continue;
    }
    std::vector<std::complex<double>> rhs(
        static_cast<std::size_t>(nb) * E * E, 0.0);
    for (int r = 0; r < kSetupRuns; ++r) {
      for (int out = 0; out < E; ++out) {
        for (int in = 0; in < E; ++in) {
          const std::size_t q_index =
              ((static_cast<std::size_t>(r) * E + out) * E + in) *
                  coarse_volume +
              c;
          const Complex<Real> qv = q[q_index];
          const std::complex<double> qd(qv.real(), qv.imag());
          for (int a = 0; a < nb; ++a) {
            const std::complex<double> ra =
                tags_host[static_cast<std::size_t>(r) * coarse_volume +
                          targets[static_cast<std::size_t>(a)]];
            rhs[static_cast<std::size_t>(a) * E * E + out * E + in] +=
                std::conj(ra) * qd;
          }
        }
      }
    }
    std::vector<std::complex<double>> column(static_cast<std::size_t>(nb));
    for (int out = 0; out < E; ++out) {
      for (int in = 0; in < E; ++in) {
        for (int a = 0; a < nb; ++a) {
          column[static_cast<std::size_t>(a)] =
              rhs[static_cast<std::size_t>(a) * E * E + out * E + in];
        }
        transition_cholesky_solve(normal.data(), nb, column.data());
        for (int s = 0; s < kSetupRuns; ++s) {
          const int slot = target_index[static_cast<std::size_t>(s)];
          const double share =
              1.0 / multiplicity[static_cast<std::size_t>(slot)];
          const std::complex<double> yv =
              column[static_cast<std::size_t>(slot)] * share;
          const Complex<Real> value(static_cast<Real>(yv.real()),
                                    static_cast<Real>(yv.imag()));
          if (s == 0) {
            w_sit[(static_cast<std::size_t>(out) * E + in) * coarse + c] =
                value;
          } else if (s <= 8) {
            const int raw = s - 1;
            const int dim = raw / 2;
            const int negative = raw % 2;
            const std::size_t direction =
                static_cast<std::size_t>((negative == 0 ? 0 : 1) * 4 + dim);
            w_nn[(direction * E * E + static_cast<std::size_t>(out) * E +
                  in) *
                     coarse +
                 c] = value;
          } else {
            const int raw = s - 9;
            const int pair = raw / 4;
            const int encoding = raw % 4;
            const int combination = encoding == 0 ? 0
                                    : encoding == 1 ? 3
                                    : encoding == 2 ? 1 : 2;
            const std::size_t direction =
                static_cast<std::size_t>(combination * 6 + pair);
            w_dg[(direction * E * E + static_cast<std::size_t>(out) * E +
                  in) *
                     coarse +
                 c] = value;
          }
        }
      }
    }
  }
  if (assembly_error.load() != 0) {
    return 8;
  }
  std::copy(w_sit.begin(), w_sit.end(), sitting);
  std::copy(w_nn.begin(), w_nn.end(), hop_nn);
  std::copy(w_dg.begin(), w_dg.end(), hop_diag);
  return 0;
}

} // namespace

extern "C" int applyMultigridBuildTransitionStencilQcu(
    long long _sitting, long long _hop_nn, long long _hop_diag,
    long long _null_vectors, long long _parent_sitting,
    long long _parent_hop_nn, long long _parent_hop_diag,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int batch_size) {
  try {
    if (_params == 0) {
      return 1;
    }
    const auto *params = kupl::qcu::api::params_pointer(_params);
    const int data_type = params[kupl::qcu::kDataType];
    if (data_type == kupl::qcu::kLatC64) {
      return transition_setup_impl<float>(
          kupl::qcu::api::mutable_pointer(_sitting),
          kupl::qcu::api::mutable_pointer(_hop_nn),
          kupl::qcu::api::mutable_pointer(_hop_diag), _null_vectors,
          _parent_sitting, _parent_hop_nn, _parent_hop_diag, _set_ptrs,
          _params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size);
    }
    if (data_type == kupl::qcu::kLatC128) {
      return transition_setup_impl<double>(
          kupl::qcu::api::mutable_pointer(_sitting),
          kupl::qcu::api::mutable_pointer(_hop_nn),
          kupl::qcu::api::mutable_pointer(_hop_diag), _null_vectors,
          _parent_sitting, _parent_hop_nn, _parent_hop_diag, _set_ptrs,
          _params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size);
    }
    return 5;
  } catch (...) {
    return 2;
  }
}
