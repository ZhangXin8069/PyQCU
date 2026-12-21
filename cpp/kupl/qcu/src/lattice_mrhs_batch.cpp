#include "kupl/qcu.h"
#include "kupl/lattice_clover_multigrid.h"
#include "kupl/lattice_halo.h"
#include "kupl/lattice_linalg.h"
#include "kupl/lattice_set.h"
#include "kupl/mg_arithmetic.hpp"

#include "api_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace kupl::qcu {
namespace {

bool mrhs_env_truthy(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return false;
  }
  return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
         std::strcmp(value, "no") != 0 && std::strcmp(value, "off") != 0;
}

double mrhs_positive_env_double(const char *name, double fallback) {
  const char *text = std::getenv(name);
  if (text == nullptr || *text == '\0') {
    return fallback;
  }
  char *end = nullptr;
  const double value = std::strtod(text, &end);
  return end != text && *end == '\0' && value > 0.0 ? value : fallback;
}

template <typename Real>
inline bool mrhs_finite(const Complex<Real> &z) {
  return std::isfinite(static_cast<double>(z.real())) &&
         std::isfinite(static_cast<double>(z.imag()));
}

template <typename Real, int Direction, int GammaSign>
inline void mrhs_transform_gamma(const Complex<Real> &v0,
                                const Complex<Real> &v1,
                                const Complex<Real> &v2,
                                const Complex<Real> &v3,
                                Complex<Real> &h0, Complex<Real> &h1,
                                Complex<Real> &h2, Complex<Real> &h3) {
  using C = Complex<Real>;
  if constexpr (Direction == 0) {
    h0 = C(v0.real() + GammaSign * v3.imag(),
           v0.imag() - GammaSign * v3.real());
    h1 = C(v1.real() + GammaSign * v2.imag(),
           v1.imag() - GammaSign * v2.real());
    h2 = C(v2.real() - GammaSign * v1.imag(),
           v2.imag() + GammaSign * v1.real());
    h3 = C(v3.real() - GammaSign * v0.imag(),
           v3.imag() + GammaSign * v0.real());
  } else if constexpr (Direction == 1) {
    h0 = C(v0.real() + GammaSign * v3.real(),
           v0.imag() + GammaSign * v3.imag());
    h1 = C(v1.real() - GammaSign * v2.real(),
           v1.imag() - GammaSign * v2.imag());
    h2 = C(v2.real() - GammaSign * v1.real(),
           v2.imag() - GammaSign * v1.imag());
    h3 = C(v3.real() + GammaSign * v0.real(),
           v3.imag() + GammaSign * v0.imag());
  } else if constexpr (Direction == 2) {
    h0 = C(v0.real() + GammaSign * v2.imag(),
           v0.imag() - GammaSign * v2.real());
    h1 = C(v1.real() - GammaSign * v3.imag(),
           v1.imag() + GammaSign * v3.real());
    h2 = C(v2.real() - GammaSign * v0.imag(),
           v2.imag() + GammaSign * v0.real());
    h3 = C(v3.real() + GammaSign * v1.imag(),
           v3.imag() - GammaSign * v1.real());
  } else {
    h0 = C(v0.real() - GammaSign * v2.real(),
           v0.imag() - GammaSign * v2.imag());
    h1 = C(v1.real() - GammaSign * v3.real(),
           v1.imag() - GammaSign * v3.imag());
    h2 = C(v2.real() - GammaSign * v0.real(),
           v2.imag() - GammaSign * v0.imag());
    h3 = C(v3.real() - GammaSign * v1.real(),
           v3.imag() - GammaSign * v1.imag());
  }
}

template <typename Real, int Direction, bool Dagger, int GammaSign>
inline void mrhs_accumulate_hop_dir(const Complex<Real> src[kVector],
                                   const Complex<Real> gauge[kGauge],
                                   Complex<Real> result[kVector]) {
  using C = Complex<Real>;
  Real re[kVector] = {};
  Real im[kVector] = {};
  for (int s = 0; s < kSpin; ++s) {
    for (int r = 0; r < kColor; ++r) {
      Real rsum = 0;
      Real isum = 0;
      for (int co = 0; co < kColor; ++co) {
        const C &e = gauge[Dagger ? co * kColor + r : r * kColor + co];
        const C &v = src[s * kColor + co];
        const Real ei = Dagger ? -e.imag() : e.imag();
        rsum += e.real() * v.real() - ei * v.imag();
        isum += e.real() * v.imag() + ei * v.real();
      }
      re[s * kColor + r] = rsum;
      im[s * kColor + r] = isum;
    }
  }
  for (int color = 0; color < kColor; ++color) {
    const C v0(re[color], im[color]);
    const C v1(re[kColor + color], im[kColor + color]);
    const C v2(re[2 * kColor + color], im[2 * kColor + color]);
    const C v3(re[3 * kColor + color], im[3 * kColor + color]);
    C h0;
    C h1;
    C h2;
    C h3;
    mrhs_transform_gamma<Real, Direction, GammaSign>(
        v0, v1, v2, v3, h0, h1, h2, h3);
    result[color] += h0;
    result[kColor + color] += h1;
    result[2 * kColor + color] += h2;
    result[3 * kColor + color] += h3;
  }
}

template <typename Real>
inline void mrhs_apply_hop(int dim, bool forward,
                           const Complex<Real> src[kVector],
                           const Complex<Real> gauge[kGauge],
                           Complex<Real> result[kVector]) {
  if (forward) {
    switch (dim) {
    case 0:
      mrhs_accumulate_hop_dir<Real, 0, false, 1>(src, gauge, result);
      break;
    case 1:
      mrhs_accumulate_hop_dir<Real, 1, false, 1>(src, gauge, result);
      break;
    case 2:
      mrhs_accumulate_hop_dir<Real, 2, false, 1>(src, gauge, result);
      break;
    default:
      mrhs_accumulate_hop_dir<Real, 3, false, 1>(src, gauge, result);
      break;
    }
  } else {
    switch (dim) {
    case 0:
      mrhs_accumulate_hop_dir<Real, 0, true, -1>(src, gauge, result);
      break;
    case 1:
      mrhs_accumulate_hop_dir<Real, 1, true, -1>(src, gauge, result);
      break;
    case 2:
      mrhs_accumulate_hop_dir<Real, 2, true, -1>(src, gauge, result);
      break;
    default:
      mrhs_accumulate_hop_dir<Real, 3, true, -1>(src, gauge, result);
      break;
    }
  }
}

} // namespace

template <typename Real> struct MrhsBatchWorkspace {
  using C = Complex<Real>;
  using Set = LatticeSet<Real>;
  Set &set;

  explicit MrhsBatchWorkspace(Set &lattice_set) : set(lattice_set) {}
  MrhsBatchWorkspace(const MrhsBatchWorkspace &) = delete;
  MrhsBatchWorkspace &operator=(const MrhsBatchWorkspace &) = delete;
  ~MrhsBatchWorkspace() {
    if constexpr (std::is_same_v<Real, double>) {
      delete c64_ws_;
      delete c64_set_;
    }
  }

  bool multi_rank() const { return set.geometry_.size > 1; }

  // Mixed-precision (c128 fine + c64 coarse) hierarchy state.  Only the
  // double specialization carries a live c64 mirror set; the c64 batch
  // workspace reuses the same multi-rank reductions and coarse dslash path.
  bool mixed_enabled_ = false;
  bool fine64_enabled_ = false;
  LatticeSet<float> *c64_set_ = nullptr;
  MrhsBatchWorkspace<float> *c64_ws_ = nullptr;
  const Complex<float> *mixed_null64_ = nullptr;
  const Complex<float> *mixed_sit64_ = nullptr;
  const Complex<float> *mixed_hnn64_ = nullptr;
  const Complex<float> *mixed_hdg64_ = nullptr;
  std::vector<Complex<float>> fine64_gauge_storage_;
  std::array<std::vector<Complex<float>>, 2> fine64_clover_storage_;
  std::array<std::vector<Complex<float>>, 2> fine64_inverse_storage_;
  std::array<const Complex<float> *, 2> fine64_clover_{{nullptr, nullptr}};
  std::array<const Complex<float> *, 2> fine64_inverse_{{nullptr, nullptr}};

  void configure_mixed(const int32_t *params, const long long *set_ptrs_table,
                       const void *gauge, const void *clover_even,
                       const void *clover_odd, const void *clover_even_inv,
                       const void *clover_odd_inv) {
    if constexpr (!std::is_same_v<Real, double>) {
      (void)params;
      (void)set_ptrs_table;
      (void)gauge;
      (void)clover_even;
      (void)clover_odd;
      (void)clover_even_inv;
      (void)clover_odd_inv;
      return;
    } else {
      if (params == nullptr || set_ptrs_table == nullptr) {
        throw std::runtime_error(
            "KUPL fused multi-RHS MG init: null params/set_ptrs");
      }
      if (params[kMgNumLevel] != 2) {
        return;
      }
      const int fine_type = params[kDataType];
      const int coarse_type = params[kMgLevel1DataType];
      if (fine_type == coarse_type) {
        return;
      } else if (fine_type != kLatC128 || coarse_type != kLatC64) {
        throw std::runtime_error(
            "KUPL fused multi-RHS MG supports only c128-fine/c64-coarse "
            "mixed hierarchies");
      }
      std::array<int32_t, kParamsSize> p64 = set.parameters_.ints;
      p64[kDataType] = kLatC64;
      p64[kSetPlan] = kSetPlanSolver;
      std::array<float, kArgvSize> a64{};
      for (int i = 0; i < kArgvSize; ++i) {
        a64[static_cast<std::size_t>(i)] =
            static_cast<float>(set.parameters_.reals[static_cast<std::size_t>(i)]);
      }
      std::array<long long, kSetPtrsSize> table = set.set_ptrs_table_;
      c64_set_ = new LatticeSet<float>(p64.data(), a64.data(), table.data());
      c64_ws_ = new MrhsBatchWorkspace<float>(*c64_set_);
      if (coarse_type == kLatC64) {
        mixed_null64_ = reinterpret_cast<const Complex<float> *>(
            set_ptrs_table[kSetPtrsCoarseBase + 0]);
        mixed_hnn64_ = reinterpret_cast<const Complex<float> *>(
            set_ptrs_table[kSetPtrsCoarseBase + 1]);
        mixed_hdg64_ = reinterpret_cast<const Complex<float> *>(
            set_ptrs_table[kSetPtrsCoarseBase + 2]);
        mixed_sit64_ = reinterpret_cast<const Complex<float> *>(
            set_ptrs_table[kSetPtrsCoarseBase + 3]);
        if (mixed_null64_ == nullptr || mixed_hnn64_ == nullptr ||
            mixed_hdg64_ == nullptr || mixed_sit64_ == nullptr) {
          throw std::runtime_error(
              "KUPL fused multi-RHS MG mixed coarse assets are incomplete");
        }
        mixed_enabled_ = true;
      }
      if (mrhs_env_truthy("PYQCU_MG_FINE64")) {
        const int64_t half_sites = set.geometry_.half_sites;
        const int64_t gauge_count = 72 * half_sites;
        const int64_t clover_count = 144 * half_sites;
        const auto *g128 = static_cast<const C *>(gauge);
        if (g128 == nullptr) {
          throw std::runtime_error(
              "KUPL fine64 mirror requires a non-null gauge");
        }
        fine64_gauge_storage_.resize(static_cast<std::size_t>(gauge_count));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < gauge_count; ++i) {
          const C &v = g128[i];
          fine64_gauge_storage_[static_cast<std::size_t>(i)] =
              Complex<float>(static_cast<float>(v.real()),
                             static_cast<float>(v.imag()));
        }
        const int parity = set.target_parity();
        const int other = 1 - parity;
        const C *clover_arr[2] = {static_cast<const C *>(clover_even),
                                  static_cast<const C *>(clover_odd)};
        const C *inverse_arr[2] = {static_cast<const C *>(clover_even_inv),
                                   static_cast<const C *>(clover_odd_inv)};
        if (clover_arr[parity] == nullptr || inverse_arr[other] == nullptr) {
          throw std::runtime_error(
              "KUPL fine64 mirror requires target Clover and other inverse");
        }
        auto &clover_target = fine64_clover_storage_[parity];
        auto &inverse_other = fine64_inverse_storage_[other];
        clover_target.resize(static_cast<std::size_t>(clover_count));
        inverse_other.resize(static_cast<std::size_t>(clover_count));
        const C *ct = clover_arr[parity];
        const C *io = inverse_arr[other];
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < clover_count; ++i) {
          const std::size_t idx = static_cast<std::size_t>(i);
          clover_target[idx] = Complex<float>(
              static_cast<float>(ct[i].real()),
              static_cast<float>(ct[i].imag()));
          inverse_other[idx] = Complex<float>(
              static_cast<float>(io[i].real()),
              static_cast<float>(io[i].imag()));
        }
        fine64_clover_[parity] = clover_target.data();
        fine64_inverse_[other] = inverse_other.data();
        c64_ws_->ensure_gauge(fine64_gauge_storage_.data());
        fine64_enabled_ = true;
      }
    }
  }

  void allreduce_real(std::vector<Real> &values) const {
    if (!multi_rank() || values.empty()) {
      return;
    }
    const MPI_Datatype dtype =
        std::is_same<Real, double>::value ? MPI_DOUBLE : MPI_FLOAT;
    MPI_Allreduce(MPI_IN_PLACE, values.data(),
                  static_cast<int>(values.size()), dtype, MPI_SUM,
                  set.geometry_.comm);
  }

  void allreduce_complex(std::vector<C> &values) const {
    if (!multi_rank() || values.empty()) {
      return;
    }
    static_assert(sizeof(C) == 2 * sizeof(Real),
                  "Complex must have contiguous real/imag layout");
    const MPI_Datatype dtype =
        std::is_same<Real, double>::value ? MPI_DOUBLE : MPI_FLOAT;
    MPI_Allreduce(MPI_IN_PLACE, reinterpret_cast<Real *>(values.data()),
                  static_cast<int>(2 * values.size()), dtype, MPI_SUM,
                  set.geometry_.comm);
  }

  void ensure_gauge(const void *gauge) const {
    if (gauge == nullptr) {
      throw std::runtime_error("KUPL fused multi-RHS path received null gauge");
    }
    set.ensure_gauge_halo(static_cast<const C *>(gauge));
  }

  void batch_dot(const C *a, const C *b, int n_rhs, int64_t n,
                 std::vector<C> &out) const {
    out.assign(static_cast<std::size_t>(n_rhs), C(0));
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rhs; ++r) {
      const C *pa = a + static_cast<int64_t>(r) * n;
      const C *pb = b + static_cast<int64_t>(r) * n;
      Real rr = 0;
      Real ri = 0;
      for (int64_t i = 0; i < n; ++i) {
        const C &x = pa[i];
        const C &y = pb[i];
        rr += x.real() * y.real() + x.imag() * y.imag();
        ri += x.real() * y.imag() - x.imag() * y.real();
      }
      out[static_cast<std::size_t>(r)] = C(rr, ri);
    }
    allreduce_complex(out);
  }

  void batch_dot_rhs(const C *a, const C *b, int n_rhs, int64_t n,
                     std::vector<Real> &norm2_b,
                     std::vector<C> &dot_ab) const {
    norm2_b.assign(static_cast<std::size_t>(n_rhs), Real(0));
    dot_ab.assign(static_cast<std::size_t>(n_rhs), C(0));
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rhs; ++r) {
      const C *pa = a + static_cast<int64_t>(r) * n;
      const C *pb = b + static_cast<int64_t>(r) * n;
      Real rr = 0;
      Real ri = 0;
      Real n2 = 0;
      for (int64_t i = 0; i < n; ++i) {
        const C &x = pa[i];
        const C &y = pb[i];
        rr += x.real() * y.real() + x.imag() * y.imag();
        ri += x.real() * y.imag() - x.imag() * y.real();
        n2 += y.real() * y.real() + y.imag() * y.imag();
      }
      norm2_b[static_cast<std::size_t>(r)] = n2;
      dot_ab[static_cast<std::size_t>(r)] = C(rr, ri);
    }
    allreduce_real(norm2_b);
    allreduce_complex(dot_ab);
  }

  void batch_dot_pair(const C *a, const C *b, int n_rhs, int64_t n,
                      std::vector<Real> &norm2_a,
                      std::vector<C> &dot_ab) const {
    norm2_a.assign(static_cast<std::size_t>(n_rhs), Real(0));
    dot_ab.assign(static_cast<std::size_t>(n_rhs), C(0));
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rhs; ++r) {
      const C *pa = a + static_cast<int64_t>(r) * n;
      const C *pb = b + static_cast<int64_t>(r) * n;
      Real n2 = 0;
      Real rr = 0;
      Real ri = 0;
      for (int64_t i = 0; i < n; ++i) {
        const C &x = pa[i];
        const C &y = pb[i];
        n2 += x.real() * x.real() + x.imag() * x.imag();
        rr += x.real() * y.real() + x.imag() * y.imag();
        ri += x.real() * y.imag() - x.imag() * y.real();
      }
      norm2_a[static_cast<std::size_t>(r)] = n2;
      dot_ab[static_cast<std::size_t>(r)] = C(rr, ri);
    }
    allreduce_real(norm2_a);
    allreduce_complex(dot_ab);
  }

  void batch_norm2(const C *a, int n_rhs, int64_t n,
                   std::vector<Real> &norm2) const {
    norm2.assign(static_cast<std::size_t>(n_rhs), Real(0));
#pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rhs; ++r) {
      const C *pa = a + static_cast<int64_t>(r) * n;
      Real n2 = 0;
      for (int64_t i = 0; i < n; ++i) {
        n2 += pa[i].real() * pa[i].real() + pa[i].imag() * pa[i].imag();
      }
      norm2[static_cast<std::size_t>(r)] = n2;
    }
    allreduce_real(norm2);
  }

  void onsite_batch(const C *input, const C *matrix, C *output, int n_rhs,
                    const C *subtract = nullptr,
                    Real subtract_scale = Real(0)) const {
    if (n_rhs <= 0 || input == nullptr || matrix == nullptr ||
        output == nullptr) {
      throw std::runtime_error("KUPL MRHS onsite batch: invalid arguments");
    }
    const int64_t half_sites = set.geometry_.half_sites;
#pragma omp parallel
    {
      std::vector<C> src(static_cast<std::size_t>(n_rhs) * kVector);
      std::vector<C> sum(static_cast<std::size_t>(n_rhs));
#pragma omp for schedule(static)
      for (int64_t site = 0; site < half_sites; ++site) {
        for (int r = 0; r < n_rhs; ++r) {
          const int64_t base =
              (static_cast<int64_t>(r) * kVector) * half_sites + site;
          for (int c = 0; c < kVector; ++c) {
            src[static_cast<std::size_t>(r * kVector + c)] =
                input[base + static_cast<int64_t>(c) * half_sites];
          }
        }
        for (int row = 0; row < kVector; ++row) {
          std::fill(sum.begin(), sum.end(), C(0));
          for (int col = 0; col < kVector; ++col) {
            const C &entry =
                matrix[(static_cast<int64_t>(row) * kVector + col) *
                           half_sites +
                       site];
            for (int r = 0; r < n_rhs; ++r) {
              sum[static_cast<std::size_t>(r)] +=
                  entry * src[static_cast<std::size_t>(r * kVector + col)];
            }
          }
          for (int r = 0; r < n_rhs; ++r) {
            C value = sum[static_cast<std::size_t>(r)];
            const int64_t index =
                (static_cast<int64_t>(r) * kVector + row) * half_sites + site;
            if (subtract != nullptr) {
              value -= subtract_scale * subtract[index];
            }
            output[index] = value;
          }
        }
      }
    }
  }

  int mrhs_boundary_sign(int dim, int sign) const {
    const auto &g = set.geometry_;
    const int last = g.grid[dim] - 1;
    const bool at_edge = g.grid[dim] == 1 ||
                         (sign > 0 ? g.coord[dim] == last
                                   : g.coord[dim] == 0);
    return at_edge ? g.phase_sign(dim) : 1;
  }

  void local_neighbor(int x, int y, int z, int t2, int dim, int sign,
                      int target, int64_t &site, int &hop_sign) const {
    const auto &g = set.geometry_;
    int coordinate[kDim] = {x, y, z, t2};
    hop_sign = 1;
    if (g.hop_position_active) {
      const int site_coordinate =
          dim == 3 ? g.time_for_parity(x, y, z, t2, target)
                   : (dim == 0 ? x : (dim == 1 ? y : z));
      if (site_coordinate == g.hop_position[sign > 0 ? 1 : 0][dim]) {
        hop_sign = g.phase_sign(dim);
      }
    }
    if (dim == 3) {
      const int target_time = g.time_for_parity(x, y, z, t2, target);
      int moved = target_time + sign;
      if (moved < 0 || moved >= g.local[3]) {
        if (!g.hop_position_active) {
          hop_sign = mrhs_boundary_sign(3, sign);
        }
        if (g.grid[3] == 1) {
          moved = moved < 0 ? g.local[3] - 1 : 0;
        } else {
          throw std::runtime_error(
              "KUPL fused multi-RHS dslash requires single rank");
        }
      }
      coordinate[3] = moved / 2;
    } else {
      coordinate[dim] += sign;
      if (coordinate[dim] < 0 || coordinate[dim] >= g.local[dim]) {
        if (!g.hop_position_active) {
          hop_sign = mrhs_boundary_sign(dim, sign);
        }
        if (g.grid[dim] == 1) {
          coordinate[dim] =
              coordinate[dim] < 0 ? g.local[dim] - 1 : 0;
        } else {
          throw std::runtime_error(
              "KUPL fused multi-RHS dslash requires single rank");
        }
      }
    }
    site = g.site_linear(coordinate[0], coordinate[1], coordinate[2],
                         coordinate[3]);
  }

  void dslash_batch(const C *source, C *output, int n_rhs, int target) {
    if (n_rhs <= 0 || source == nullptr || output == nullptr) {
      throw std::runtime_error("KUPL MRHS dslash batch: invalid arguments");
    }
    const int64_t vectors = set.geometry_.parity_vectors;
    if (multi_rank()) {
      for (int r = 0; r < n_rhs; ++r) {
        set.bare_dslash(output + static_cast<int64_t>(r) * vectors,
                        source + static_cast<int64_t>(r) * vectors, target);
      }
      return;
    }
    const int64_t half_sites = set.geometry_.half_sites;
#pragma omp parallel
    {
      std::vector<C> result(static_cast<std::size_t>(n_rhs) * kVector);
      C fwd_src[kVector];
      C bwd_src[kVector];
      C gauge_fwd[kDim][kGauge];
      C gauge_bwd[kDim][kGauge];
      int64_t plus_site[kDim];
      int64_t minus_site[kDim];
      int plus_sign[kDim];
      int minus_sign[kDim];
#pragma omp for schedule(static)
      for (int64_t linear = 0; linear < half_sites; ++linear) {
        int x = 0;
        int y = 0;
        int z = 0;
        int t2 = 0;
        set.geometry_.decode_half(linear, x, y, z, t2);
        for (int d = 0; d < kDim; ++d) {
          const GaugeView<Real> fwd =
              set.local_gauge(target, d, x, y, z, t2);
          const GaugeView<Real> bwd =
              set.backward_gauge(x, y, z, t2, d, target);
          set.load_gauge_matrix(fwd, gauge_fwd[d]);
          set.load_gauge_matrix(bwd, gauge_bwd[d]);
          local_neighbor(x, y, z, t2, d, 1, target, plus_site[d],
                         plus_sign[d]);
          local_neighbor(x, y, z, t2, d, -1, target, minus_site[d],
                         minus_sign[d]);
        }
        std::fill(result.begin(), result.end(), C(0));
        for (int r = 0; r < n_rhs; ++r) {
          const C *field = source + static_cast<int64_t>(r) * vectors;
          C *res = result.data() + static_cast<std::size_t>(r) * kVector;
          for (int d = 0; d < kDim; ++d) {
            const C *fbase = field + plus_site[d];
            for (int c = 0; c < kVector; ++c) {
              const C value = fbase[static_cast<int64_t>(c) * half_sites];
              fwd_src[c] = plus_sign[d] < 0 ? -value : value;
            }
            mrhs_apply_hop<Real>(d, true, fwd_src, gauge_fwd[d], res);
            const C *bbase = field + minus_site[d];
            for (int c = 0; c < kVector; ++c) {
              const C value = bbase[static_cast<int64_t>(c) * half_sites];
              bwd_src[c] = minus_sign[d] < 0 ? -value : value;
            }
            mrhs_apply_hop<Real>(d, false, bwd_src, gauge_bwd[d], res);
          }
          for (int c = 0; c < kVector; ++c) {
            output[(static_cast<int64_t>(r) * kVector + c) * half_sites +
                   linear] =
                res[c];
          }
        }
      }
    }
  }

  void prepare_schur_batch(C *compact_rhs, const C *full_rhs, int n_rhs,
                           int parity, const C *const *inverse, C *scratch_a,
                           C *scratch_b) {
    const int64_t vectors = set.geometry_.parity_vectors;
    const int64_t block = static_cast<int64_t>(n_rhs) * vectors;
    const int other = 1 - parity;
    const C *rhs_target = full_rhs + static_cast<int64_t>(parity) * block;
    const C *rhs_other = full_rhs + static_cast<int64_t>(other) * block;
    const int64_t count = block;
    onsite_batch(rhs_other, inverse[other], scratch_b, n_rhs);
    dslash_batch(scratch_b, scratch_a, n_rhs, parity);
    const Real kappa = set.kappa();
#pragma omp parallel for schedule(static)
    for (int64_t index = 0; index < count; ++index) {
      compact_rhs[index] = rhs_target[index] + kappa * scratch_a[index];
    }
  }

  void reconstruct_schur_batch(C *full_out, const C *full_rhs,
                               const C *target_solution, int n_rhs, int parity,
                               const C *const *inverse, C *scratch_a,
                               C *scratch_b) {
    const int64_t vectors = set.geometry_.parity_vectors;
    const int64_t block = static_cast<int64_t>(n_rhs) * vectors;
    const int other = 1 - parity;
    C *out_target = full_out + static_cast<int64_t>(parity) * block;
    C *out_other = full_out + static_cast<int64_t>(other) * block;
    const C *rhs_other = full_rhs + static_cast<int64_t>(other) * block;
    if (out_target != target_solution) {
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < block; ++index) {
        out_target[index] = target_solution[index];
      }
    }
    dslash_batch(target_solution, scratch_a, n_rhs, other);
    const Real kappa = set.kappa();
#pragma omp parallel for schedule(static)
    for (int64_t index = 0; index < block; ++index) {
      scratch_b[index] = rhs_other[index] + kappa * scratch_a[index];
    }
    onsite_batch(scratch_b, inverse[other], out_other, n_rhs);
  }

  void apply_schur_batch(const C *input, C *output, int n_rhs, int parity,
                         const C *const *clover, const C *const *inverse,
                         C *scratch_a, C *scratch_b) {
    const int other = 1 - parity;
    dslash_batch(input, scratch_a, n_rhs, other);
    onsite_batch(scratch_a, inverse[other], scratch_b, n_rhs);
    dslash_batch(scratch_b, scratch_a, n_rhs, parity);
    const Real kappa = set.kappa();
    onsite_batch(input, clover[parity], output, n_rhs, scratch_a,
                 kappa * kappa);
  }

  void full_operator_batch(const C *input, C *output, int n_rhs,
                           const C *const *clover, C *scratch) {
    const int64_t vectors = set.geometry_.parity_vectors;
    const int64_t block = static_cast<int64_t>(n_rhs) * vectors;
    const Real kappa = set.kappa();
    for (int parity = 0; parity < 2; ++parity) {
      const int other = 1 - parity;
      const C *source_other =
          input + static_cast<int64_t>(other) * block;
      const C *onsite = input + static_cast<int64_t>(parity) * block;
      C *dest = output + static_cast<int64_t>(parity) * block;
      dslash_batch(source_other, scratch, n_rhs, parity);
      onsite_batch(onsite, clover[parity], dest, n_rhs, scratch, kappa);
    }
  }

  void restrict_batch(C *coarse_out, const C *fine_in, int n_rhs, int E,
                      int e, int Xf, int Yf, int Zf, int Tf, int Xc,
                      int Yc, int Zc, int Tc, const C *null_vectors) const {
    if (coarse_out == nullptr || fine_in == nullptr ||
        null_vectors == nullptr) {
      throw std::runtime_error("KUPL MRHS restrict received null pointer");
    }
    const int bx = Xf / Xc;
    const int by = Yf / Yc;
    const int bz = Zf / Zc;
    const int bt = Tf / Tc;
    const int64_t fine_volume =
        static_cast<int64_t>(Xf) * Yf * Zf * Tf;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    const int64_t fine_batch = static_cast<int64_t>(e) * fine_volume;
    const int64_t coarse_batch = static_cast<int64_t>(E) * coarse_volume;
    std::fill(coarse_out, coarse_out + static_cast<int64_t>(n_rhs) *
                                              coarse_batch,
              C(0));
#pragma omp parallel for schedule(static)
    for (int o = 0; o < E; ++o) {
      for (int p = 0; p < e; ++p) {
        const C *null_slice =
            null_vectors + static_cast<int64_t>(o * e + p) * fine_volume;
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
                            ((static_cast<int64_t>(xc) * Yc + yc) * Zc + zc) *
                                Tc +
                            tc;
                        const C projector =
                            std::conj(null_slice[cursor++]);
                        const int64_t fine_index =
                            static_cast<int64_t>(p) * fine_volume +
                            fine_site;
                        const int64_t out_index =
                            static_cast<int64_t>(o) * coarse_volume +
                            coarse_site;
                        for (int r = 0; r < n_rhs; ++r) {
                          coarse_out[static_cast<int64_t>(r) * coarse_batch +
                                     out_index] +=
                              projector *
                              fine_in[static_cast<int64_t>(r) * fine_batch +
                                      fine_index];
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
  }

  void prolong_batch(C *fine_out, const C *coarse_in, int n_rhs, int E,
                     int e, int Xf, int Yf, int Zf, int Tf, int Xc,
                     int Yc, int Zc, int Tc, const C *null_vectors) const {
    if (fine_out == nullptr || coarse_in == nullptr ||
        null_vectors == nullptr) {
      throw std::runtime_error("KUPL MRHS prolong received null pointer");
    }
    const int bx = Xf / Xc;
    const int by = Yf / Yc;
    const int bz = Zf / Zc;
    const int bt = Tf / Tc;
    const int64_t fine_volume =
        static_cast<int64_t>(Xf) * Yf * Zf * Tf;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    const int64_t fine_batch = static_cast<int64_t>(e) * fine_volume;
    const int64_t coarse_batch = static_cast<int64_t>(E) * coarse_volume;
    std::fill(fine_out, fine_out + static_cast<int64_t>(n_rhs) * fine_batch,
              C(0));
#pragma omp parallel for schedule(static)
    for (int p = 0; p < e; ++p) {
      for (int o = 0; o < E; ++o) {
        const C *null_slice =
            null_vectors + static_cast<int64_t>(o * e + p) * fine_volume;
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
                            ((static_cast<int64_t>(xc) * Yc + yc) * Zc + zc) *
                                Tc +
                            tc;
                        const C projector = null_slice[cursor++];
                        const int64_t fine_index =
                            static_cast<int64_t>(p) * fine_volume +
                            fine_site;
                        const int64_t in_index =
                            static_cast<int64_t>(o) * coarse_volume +
                            coarse_site;
                        for (int r = 0; r < n_rhs; ++r) {
                          fine_out[static_cast<int64_t>(r) * fine_batch +
                                   fine_index] +=
                              projector *
                              coarse_in[static_cast<int64_t>(r) *
                                            coarse_batch +
                                        in_index];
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
  }

  // Mixed c128-fine/c64-coarse transfer kernels: the c64 null basis is
  // cast to float for the restriction and back to double for prolongation,
  // matching the CUDA mixed hierarchy rounding.
  void mixed_restrict_batch(Complex<float> *coarse_out, const C *fine_in,
                            int n_rhs, int E, int e, int Xf, int Yf, int Zf,
                            int Tf, int Xc, int Yc, int Zc, int Tc,
                            const Complex<float> *null_vectors) const {
    if (coarse_out == nullptr || fine_in == nullptr ||
        null_vectors == nullptr) {
      throw std::runtime_error(
          "KUPL mixed MRHS restrict received null pointer");
    }
    const int bx = Xf / Xc;
    const int by = Yf / Yc;
    const int bz = Zf / Zc;
    const int bt = Tf / Tc;
    const int64_t fine_volume =
        static_cast<int64_t>(Xf) * Yf * Zf * Tf;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    const int64_t fine_batch = static_cast<int64_t>(e) * fine_volume;
    const int64_t coarse_batch = static_cast<int64_t>(E) * coarse_volume;
    std::fill(coarse_out,
              coarse_out + static_cast<int64_t>(n_rhs) * coarse_batch,
              Complex<float>(0, 0));
#pragma omp parallel for schedule(static)
    for (int E_idx = 0; E_idx < E; ++E_idx) {
      std::vector<Complex<float>> acc(
          static_cast<std::size_t>(n_rhs) * coarse_volume,
          Complex<float>(0, 0));
      for (int e_idx = 0; e_idx < e; ++e_idx) {
        const Complex<float> *null_slice =
            null_vectors +
            static_cast<int64_t>(E_idx * e + e_idx) * fine_volume;
        const C *fine_slice = fine_in +
                              static_cast<int64_t>(e_idx) * fine_volume;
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
                        const Complex<float> projector =
                            std::conj(null_slice[cursor++]);
                        for (int r = 0; r < n_rhs; ++r) {
                          const C &vin =
                              fine_slice[static_cast<int64_t>(r) * fine_batch +
                                         fine_site];
                          const Complex<float> vf(
                              static_cast<float>(vin.real()),
                              static_cast<float>(vin.imag()));
                          acc[static_cast<std::size_t>(r) * coarse_volume +
                              coarse_site] += projector * vf;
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
      for (int r = 0; r < n_rhs; ++r) {
        Complex<float> *dst =
            coarse_out + static_cast<int64_t>(r) * coarse_batch +
            static_cast<int64_t>(E_idx) * coarse_volume;
        for (int64_t site = 0; site < coarse_volume; ++site) {
          dst[site] = acc[static_cast<std::size_t>(r) * coarse_volume + site];
        }
      }
    }
  }

  void mixed_prolong_batch(C *fine_out, const Complex<float> *coarse_in,
                           int n_rhs, int E, int e, int Xf, int Yf, int Zf,
                           int Tf, int Xc, int Yc, int Zc, int Tc,
                           const Complex<float> *null_vectors) const {
    if (fine_out == nullptr || coarse_in == nullptr ||
        null_vectors == nullptr) {
      throw std::runtime_error(
          "KUPL mixed MRHS prolong received null pointer");
    }
    const int bx = Xf / Xc;
    const int by = Yf / Yc;
    const int bz = Zf / Zc;
    const int bt = Tf / Tc;
    const int64_t fine_volume =
        static_cast<int64_t>(Xf) * Yf * Zf * Tf;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    const int64_t fine_batch = static_cast<int64_t>(e) * fine_volume;
    const int64_t coarse_batch = static_cast<int64_t>(E) * coarse_volume;
    std::fill(fine_out,
              fine_out + static_cast<int64_t>(n_rhs) * fine_batch, C(0));
#pragma omp parallel for schedule(static)
    for (int e_idx = 0; e_idx < e; ++e_idx) {
      C *out_col = fine_out + static_cast<int64_t>(e_idx) * fine_volume;
      for (int E_idx = 0; E_idx < E; ++E_idx) {
        const Complex<float> *null_slice =
            null_vectors +
            static_cast<int64_t>(E_idx * e + e_idx) * fine_volume;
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
                        const Complex<float> coeff = null_slice[cursor++];
                        const Real cr = static_cast<Real>(coeff.real());
                        const Real ci = static_cast<Real>(coeff.imag());
                        for (int r = 0; r < n_rhs; ++r) {
                          const Complex<float> &cin =
                              coarse_in[
                                  static_cast<int64_t>(r) * coarse_batch +
                                  static_cast<int64_t>(E_idx) *
                                      coarse_volume +
                                  coarse_site];
                          const Real vr = static_cast<Real>(cin.real());
                          const Real vi = static_cast<Real>(cin.imag());
                          out_col[static_cast<int64_t>(r) * fine_batch +
                                  fine_site] +=
                              C(cr * vr - ci * vi, cr * vi + ci * vr);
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
  }

  template <typename Apply128>
  void mixed_mr_smooth(const Apply128 &apply128, C *x, C *r, int n_rhs,
                       int64_t vectors, int steps, bool sync_r,
                       int parity) {
    if constexpr (!std::is_same_v<Real, double>) {
      (void)apply128;
      (void)x;
      (void)r;
      (void)n_rhs;
      (void)vectors;
      (void)steps;
      (void)sync_r;
      (void)parity;
      return;
    } else {
      if (steps <= 0) {
        return;
      }
      if (!fine64_enabled_) {
        mr_smooth_batch(apply128, x, r, n_rhs, vectors, steps);
        return;
      }
      const int64_t total = static_cast<int64_t>(n_rhs) * vectors;
      std::vector<Complex<float>> fx(static_cast<std::size_t>(total));
      std::vector<Complex<float>> fr(static_cast<std::size_t>(total));
      std::vector<Complex<float>> sa(static_cast<std::size_t>(total));
      std::vector<Complex<float>> sb(static_cast<std::size_t>(total));
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < total; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        fx[idx] = Complex<float>(static_cast<float>(x[i].real()),
                                 static_cast<float>(x[i].imag()));
        fr[idx] = Complex<float>(static_cast<float>(r[i].real()),
                                 static_cast<float>(r[i].imag()));
      }
      const auto apply64 = [&](const Complex<float> *in_ptr,
                               Complex<float> *out_ptr) {
        c64_ws_->apply_schur_batch(in_ptr, out_ptr, n_rhs, parity,
                                   fine64_clover_.data(),
                                   fine64_inverse_.data(), sa.data(),
                                   sb.data());
      };
      c64_ws_->mr_smooth_batch(apply64, fx.data(), fr.data(), n_rhs,
                               vectors, steps);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < total; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        x[i] = C(static_cast<Real>(fx[idx].real()),
                 static_cast<Real>(fx[idx].imag()));
        if (sync_r) {
          r[i] = C(static_cast<Real>(fr[idx].real()),
                   static_cast<Real>(fr[idx].imag()));
        }
      }
    }
  }

  void mixed_vcycle_batch(
      C *out_vec, const C *in_vec, int n_rhs, int E, int Xf, int Yf, int Zf,
      int Tf, int Xc, int Yc, int Zc, int Tc, int parity, int mu_pre,
      int mu_post, Real coarse_tol, int coarse_max_iter,
      const Complex<float> *lonv, const Complex<float> *hop_nn,
      const Complex<float> *hop_diag, const Complex<float> *sitting,
      const std::array<const C *, 2> &clover,
      const std::array<const C *, 2> &inverse) {
    if constexpr (!std::is_same_v<Real, double>) {
      (void)out_vec; (void)in_vec; (void)n_rhs; (void)E;
      (void)Xf; (void)Yf; (void)Zf; (void)Tf;
      (void)Xc; (void)Yc; (void)Zc; (void)Tc; (void)parity;
      (void)mu_pre; (void)mu_post; (void)coarse_tol; (void)coarse_max_iter;
      (void)lonv; (void)hop_nn; (void)hop_diag; (void)sitting;
      (void)clover; (void)inverse;
      return;
    } else {
      const int e = kVector;
      const int64_t vectors = set.geometry_.parity_vectors;
      const int64_t block = static_cast<int64_t>(n_rhs) * vectors;
      const int64_t coarse_volume =
          static_cast<int64_t>(Xc) * Yc * Zc * Tc;
      const int64_t coarse_block = static_cast<int64_t>(E) * coarse_volume;
      const int64_t coarse_total =
          static_cast<int64_t>(n_rhs) * coarse_block;
      std::vector<C> p_r(static_cast<std::size_t>(block));
      std::vector<C> p_v(static_cast<std::size_t>(block));
      std::vector<C> p_corr(static_cast<std::size_t>(block));
      std::vector<C> scratch_a(static_cast<std::size_t>(block));
      std::vector<C> scratch_b(static_cast<std::size_t>(block));
      const auto apply_fine = [&](const C *in_ptr, C *out_ptr) {
        apply_schur_batch(in_ptr, out_ptr, n_rhs, parity, clover.data(),
                          inverse.data(), scratch_a.data(),
                          scratch_b.data());
      };
      std::fill(out_vec, out_vec + block, C(0));
      std::copy(in_vec, in_vec + block, p_r.begin());
      mixed_mr_smooth(apply_fine, out_vec, p_r.data(), n_rhs, vectors,
                      mu_pre, true, parity);
      std::vector<Complex<float>> c_rhs(
          static_cast<std::size_t>(coarse_total));
      std::vector<Complex<float>> c_x(
          static_cast<std::size_t>(coarse_total), Complex<float>(0, 0));
      mixed_restrict_batch(c_rhs.data(), p_r.data(), n_rhs, E, e, Xf, Yf,
                           Zf, Tf, Xc, Yc, Zc, Tc, lonv);
      const auto coarse_apply = [&](const Complex<float> *in_ptr,
                                    Complex<float> *out_ptr) {
        c64_ws_->coarse_dslash_batch(out_ptr, in_ptr, n_rhs, E, Xc, Yc, Zc,
                                     Tc, sitting, hop_nn, hop_diag);
      };
      std::vector<float> coarse_rel(static_cast<std::size_t>(n_rhs),
                                    static_cast<float>(coarse_tol));
      std::vector<int> c_iters;
      c64_ws_->bicgstab_batch(coarse_apply, c_x.data(), c_rhs.data(),
                              n_rhs, coarse_block, coarse_rel,
                              coarse_max_iter, c_iters);
      mixed_prolong_batch(p_corr.data(), c_x.data(), n_rhs, E, e, Xf, Yf,
                          Zf, Tf, Xc, Yc, Zc, Tc, lonv);
      for (int64_t i = 0; i < block; ++i) {
        out_vec[i] += p_corr[static_cast<std::size_t>(i)];
      }
      if (mu_post > 0) {
        apply_fine(out_vec, p_v.data());
        for (int64_t i = 0; i < block; ++i) {
          p_r[static_cast<std::size_t>(i)] =
              in_vec[i] - p_v[static_cast<std::size_t>(i)];
        }
        mixed_mr_smooth(apply_fine, out_vec, p_r.data(), n_rhs, vectors,
                        mu_post, false, parity);
      }
    }
  }

  void coarse_dslash_batch(C *out, const C *in, int n_rhs, int E, int X,
                           int Y, int Z, int T, const C *sitting,
                           const C *hop_nn, const C *hop_diag) const {
    if (out == nullptr || in == nullptr || sitting == nullptr ||
        hop_nn == nullptr || hop_diag == nullptr) {
      throw std::runtime_error("KUPL MRHS coarse dslash null pointer");
    }
    const int64_t volume = static_cast<int64_t>(X) * Y * Z * T;
    if (multi_rank()) {
      const int64_t coarse_block = static_cast<int64_t>(E) * volume;
      for (int r = 0; r < n_rhs; ++r) {
        set.multigrid_coarse_dslash_wide(
            out + static_cast<int64_t>(r) * coarse_block,
            in + static_cast<int64_t>(r) * coarse_block, sitting, hop_nn,
            hop_diag, E, X, Y, Z, T);
      }
      return;
    }
    const int dims[kDim] = {X, Y, Z, T};
    std::array<std::array<int, kDim>, 8> nearest_shift{};
    for (int dim = 0; dim < kDim; ++dim) {
      for (int sign_index = 0; sign_index < 2; ++sign_index) {
        nearest_shift[sign_index * kDim + dim][dim] =
            sign_index == 0 ? 1 : -1;
      }
    }
    std::array<std::array<int, kDim>, 24> diagonal_shift{};
    static constexpr int pair_first[6] = {0, 0, 0, 1, 1, 2};
    static constexpr int pair_second[6] = {1, 2, 3, 2, 3, 3};
    for (int pair = 0; pair < 6; ++pair) {
      for (int first = 0; first < 2; ++first) {
        for (int second = 0; second < 2; ++second) {
          std::array<int, kDim> shift{};
          shift[pair_first[pair]] = first == 0 ? 1 : -1;
          shift[pair_second[pair]] = second == 0 ? 1 : -1;
          const int combination = first * 2 + second;
          diagonal_shift[combination * 6 + pair] = shift;
        }
      }
    }
#pragma omp parallel
    {
      std::vector<C> sums(static_cast<std::size_t>(n_rhs));
#pragma omp for schedule(static)
      for (int64_t site = 0; site < volume; ++site) {
        int x = 0;
        int y = 0;
        int z = 0;
        int t = 0;
        int64_t rem = site;
        t = static_cast<int>(rem % T);
        rem /= T;
        z = static_cast<int>(rem % Z);
        rem /= Z;
        y = static_cast<int>(rem % Y);
        rem /= Y;
        x = static_cast<int>(rem);
        int64_t nbr_nearest[8];
        int64_t nbr_diag[24];
        for (int direction = 0; direction < 8; ++direction) {
          int coord[kDim] = {x, y, z, t};
          for (int dim = 0; dim < kDim; ++dim) {
            int value = coord[dim] + nearest_shift[direction][dim];
            value %= dims[dim];
            if (value < 0) {
              value += dims[dim];
            }
            coord[dim] = value;
          }
          nbr_nearest[direction] =
              ((static_cast<int64_t>(coord[0]) * Y + coord[1]) * Z +
               coord[2]) *
                  T +
              coord[3];
        }
        for (int direction = 0; direction < 24; ++direction) {
          int coord[kDim] = {x, y, z, t};
          for (int dim = 0; dim < kDim; ++dim) {
            int value = coord[dim] + diagonal_shift[direction][dim];
            value %= dims[dim];
            if (value < 0) {
              value += dims[dim];
            }
            coord[dim] = value;
          }
          nbr_diag[direction] =
              ((static_cast<int64_t>(coord[0]) * Y + coord[1]) * Z +
               coord[2]) *
                  T +
              coord[3];
        }
        for (int e_out = 0; e_out < E; ++e_out) {
          std::fill(sums.begin(), sums.end(), C(0));
          for (int e = 0; e < E; ++e) {
            const C &coeff =
                sitting[(static_cast<int64_t>(e_out) * E + e) * volume +
                        site];
            for (int r = 0; r < n_rhs; ++r) {
              sums[static_cast<std::size_t>(r)] +=
                  coeff * in[(static_cast<int64_t>(r) * E + e) * volume +
                             site];
            }
          }
          for (int direction = 0; direction < 8; ++direction) {
            const int64_t nbr = nbr_nearest[direction];
            for (int e = 0; e < E; ++e) {
              const C &coeff =
                  hop_nn[(static_cast<int64_t>(direction) * E * E +
                          static_cast<int64_t>(e_out) * E + e) *
                             volume +
                         site];
              for (int r = 0; r < n_rhs; ++r) {
                sums[static_cast<std::size_t>(r)] +=
                    coeff *
                    in[(static_cast<int64_t>(r) * E + e) * volume + nbr];
              }
            }
          }
          for (int direction = 0; direction < 24; ++direction) {
            const int64_t nbr = nbr_diag[direction];
            for (int e = 0; e < E; ++e) {
              const C &coeff =
                  hop_diag[(static_cast<int64_t>(direction) * E * E +
                            static_cast<int64_t>(e_out) * E + e) *
                               volume +
                           site];
              for (int r = 0; r < n_rhs; ++r) {
                sums[static_cast<std::size_t>(r)] +=
                    coeff *
                    in[(static_cast<int64_t>(r) * E + e) * volume + nbr];
              }
            }
          }
          for (int r = 0; r < n_rhs; ++r) {
            out[(static_cast<int64_t>(r) * E + e_out) * volume + site] =
                sums[static_cast<std::size_t>(r)];
          }
        }
      }
    }
  }

  template <typename Apply>
  void mr_smooth_batch(const Apply &apply, C *x, C *r, int n_rhs,
                       int64_t n, int steps) {
    if (steps <= 0) {
      return;
    }
    const int64_t total = static_cast<int64_t>(n_rhs) * n;
    std::vector<C> v(static_cast<std::size_t>(total));
    std::vector<Real> norm2_v;
    std::vector<C> dot_vr;
    std::vector<C> alpha(static_cast<std::size_t>(n_rhs));
    for (int step = 0; step < steps; ++step) {
      apply(r, v.data());
      batch_dot_pair(v.data(), r, n_rhs, n, norm2_v, dot_vr);
      for (int b = 0; b < n_rhs; ++b) {
        const std::size_t i = static_cast<std::size_t>(b);
        const Real denominator = norm2_v[i];
        const bool bad = !mrhs_finite(dot_vr[i]) ||
                         !std::isfinite(static_cast<double>(denominator)) ||
                         denominator <= Real(1e-30);
        C value(0);
        if (!bad) {
          value = dot_vr[i] / C(denominator, 0);
          if (!mrhs_finite(value)) {
            value = C(0);
          }
        }
        alpha[i] = value;
      }
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < total; ++index) {
        const int b = static_cast<int>(index / n);
        const C a = alpha[static_cast<std::size_t>(b)];
        x[index] += a * r[index];
        r[index] -= a * v[static_cast<std::size_t>(index)];
      }
    }
  }

  template <typename Apply>
  void bicgstab_batch(const Apply &apply, C *x, const C *rhs, int n_rhs,
                      int64_t n, const std::vector<Real> &rel_tol,
                      int max_iter, std::vector<int> &iterations) const {
    if (n_rhs <= 0 || n <= 0 || x == nullptr || rhs == nullptr) {
      throw std::runtime_error("KUPL MRHS BiCGStab: invalid arguments");
    }
    if (static_cast<int>(rel_tol.size()) != n_rhs) {
      throw std::runtime_error("KUPL MRHS BiCGStab: tolerance size mismatch");
    }
    const int64_t total = static_cast<int64_t>(n_rhs) * n;
    std::vector<C> r(static_cast<std::size_t>(total));
    std::vector<C> r_tilde(static_cast<std::size_t>(total));
    std::vector<C> p(static_cast<std::size_t>(total), C(0));
    std::vector<C> v(static_cast<std::size_t>(total));
    std::vector<C> s(static_cast<std::size_t>(total));
    std::vector<C> t(static_cast<std::size_t>(total));
    std::fill(x, x + total, C(0));
    apply(x, v.data());
    for (int64_t i = 0; i < total; ++i) {
      r[static_cast<std::size_t>(i)] =
          rhs[i] - v[static_cast<std::size_t>(i)];
    }
    std::vector<Real> rhs_norm2;
    batch_norm2(rhs, n_rhs, n, rhs_norm2);
    std::vector<Real> norm2;
    std::vector<C> rho;
    std::vector<char> active(static_cast<std::size_t>(n_rhs), 0);
    std::vector<Real> target2(static_cast<std::size_t>(n_rhs), 0);
    const Real eps4 = std::numeric_limits<Real>::epsilon() * Real(4);
    for (int b = 0; b < n_rhs; ++b) {
      const std::size_t i = static_cast<std::size_t>(b);
      if (rhs_norm2[i] > Real(0) && std::isfinite(
              static_cast<double>(rhs_norm2[i]))) {
        active[i] = 1;
        const Real tolerance =
            std::max(rel_tol[i], eps4) * std::sqrt(rhs_norm2[i]);
        target2[i] = tolerance * tolerance;
      }
    }
    r_tilde = r;
    std::vector<C> rho_prev(static_cast<std::size_t>(n_rhs), C(1, 0));
    std::vector<C> alpha(static_cast<std::size_t>(n_rhs), C(1, 0));
    std::vector<C> omega(static_cast<std::size_t>(n_rhs), C(1, 0));
    std::vector<C> beta(static_cast<std::size_t>(n_rhs), C(0, 0));
    std::vector<char> skip(static_cast<std::size_t>(n_rhs));
    std::vector<char> reset(static_cast<std::size_t>(n_rhs));
    std::vector<Real> norm2_t;
    std::vector<Real> norm2_r;
    std::vector<C> ts;
    std::vector<C> rtv;
    iterations.assign(static_cast<std::size_t>(n_rhs), 0);
    const Real tiny = std::numeric_limits<Real>::min();
    for (int loop = 0; loop < max_iter; ++loop) {
      bool any = false;
      for (int b = 0; b < n_rhs; ++b) {
        any = any || (active[static_cast<std::size_t>(b)] != 0);
      }
      if (!any) {
        break;
      }
      batch_dot_rhs(r_tilde.data(), r.data(), n_rhs, n, norm2_r, rho);
      std::fill(skip.begin(), skip.end(), 0);
      std::fill(reset.begin(), reset.end(), 0);
      for (int b = 0; b < n_rhs; ++b) {
        const std::size_t i = static_cast<std::size_t>(b);
        if (!active[i]) {
          continue;
        }
        if (!std::isfinite(static_cast<double>(norm2_r[i])) ||
            norm2_r[i] < Real(0)) {
          throw std::runtime_error(
              "KUPL MRHS BiCGStab: non-finite residual norm");
        }
        if (norm2_r[i] <= target2[i]) {
          active[i] = 0;
          continue;
        }
        if (!mrhs_finite(rho[i]) || std::abs(rho[i]) <= tiny ||
            std::abs(rho_prev[i]) <= tiny || std::abs(omega[i]) <= tiny ||
            std::abs(alpha[i]) <= tiny) {
          skip[i] = 1;
          reset[i] = 1;
          beta[i] = C(0);
          continue;
        }
        beta[i] = (rho[i] / rho_prev[i]) * (alpha[i] / omega[i]);
        if (!mrhs_finite(beta[i])) {
          skip[i] = 1;
          reset[i] = 1;
          beta[i] = C(0);
        }
      }
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < total; ++index) {
        const int b = static_cast<int>(index / n);
        if (active[static_cast<std::size_t>(b)] != 0 &&
            skip[static_cast<std::size_t>(b)] == 0) {
          p[static_cast<std::size_t>(index)] =
              r[static_cast<std::size_t>(index)] +
              beta[static_cast<std::size_t>(b)] *
                  (p[static_cast<std::size_t>(index)] -
                   omega[static_cast<std::size_t>(b)] *
                       v[static_cast<std::size_t>(index)]);
        } else {
          p[static_cast<std::size_t>(index)] = C(0);
        }
      }
      apply(p.data(), v.data());
      batch_dot(r_tilde.data(), v.data(), n_rhs, n, rtv);
      for (int b = 0; b < n_rhs; ++b) {
        const std::size_t i = static_cast<std::size_t>(b);
        if (!active[i] || skip[i]) {
          continue;
        }
        if (!mrhs_finite(rtv[i]) || std::abs(rtv[i]) <= tiny) {
          skip[i] = 1;
          reset[i] = 1;
          alpha[i] = C(0);
          continue;
        }
        alpha[i] = rho[i] / rtv[i];
        if (!mrhs_finite(alpha[i])) {
          skip[i] = 1;
          reset[i] = 1;
          alpha[i] = C(0);
        }
      }
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < total; ++index) {
        const int b = static_cast<int>(index / n);
        const std::size_t bi = static_cast<std::size_t>(b);
        if (active[bi] == 0) {
          s[static_cast<std::size_t>(index)] = C(0);
        } else if (skip[bi] != 0) {
          alpha[bi] = C(0);
          s[static_cast<std::size_t>(index)] =
              r[static_cast<std::size_t>(index)];
        } else {
          s[static_cast<std::size_t>(index)] =
              r[static_cast<std::size_t>(index)] -
              alpha[bi] * v[static_cast<std::size_t>(index)];
        }
      }
      apply(s.data(), t.data());
      batch_dot_pair(t.data(), s.data(), n_rhs, n, norm2_t, ts);
      for (int b = 0; b < n_rhs; ++b) {
        const std::size_t i = static_cast<std::size_t>(b);
        if (!active[i]) {
          continue;
        }
        if (skip[i]) {
          omega[i] = C(0);
          continue;
        }
        if (!std::isfinite(static_cast<double>(norm2_t[i])) ||
            norm2_t[i] <= tiny || !mrhs_finite(ts[i])) {
          skip[i] = 1;
          reset[i] = 1;
          alpha[i] = C(0);
          omega[i] = C(0);
          continue;
        }
        omega[i] = ts[i] / C(norm2_t[i], 0);
        if (!mrhs_finite(omega[i])) {
          skip[i] = 1;
          reset[i] = 1;
          alpha[i] = C(0);
          omega[i] = C(0);
        }
      }
#pragma omp parallel for schedule(static)
      for (int64_t index = 0; index < total; ++index) {
        const int b = static_cast<int>(index / n);
        const std::size_t bi = static_cast<std::size_t>(b);
        if (active[bi] == 0 || skip[bi]) {
          continue;
        }
        x[index] += alpha[bi] * p[static_cast<std::size_t>(index)] +
                    omega[bi] * s[static_cast<std::size_t>(index)];
        r[static_cast<std::size_t>(index)] =
            s[static_cast<std::size_t>(index)] -
            omega[bi] * t[static_cast<std::size_t>(index)];
      }
      for (int b = 0; b < n_rhs; ++b) {
        const std::size_t bi = static_cast<std::size_t>(b);
        if (!active[bi]) {
          continue;
        }
        const int64_t offset = static_cast<int64_t>(bi) * n;
        if (skip[bi]) {
          for (int64_t k = 0; k < n; ++k) {
            r_tilde[static_cast<std::size_t>(offset + k)] =
                r[static_cast<std::size_t>(offset + k)];
            p[static_cast<std::size_t>(offset + k)] = C(0);
            v[static_cast<std::size_t>(offset + k)] = C(0);
            s[static_cast<std::size_t>(offset + k)] = C(0);
            t[static_cast<std::size_t>(offset + k)] = C(0);
          }
          rho_prev[bi] = C(1, 0);
          alpha[bi] = C(1, 0);
          omega[bi] = C(1, 0);
        } else {
          rho_prev[bi] = rho[bi];
          iterations[bi] += 1;
        }
      }
    }
  }

  void standalone_solve(void *out_batch, const void *in_batch, int n_rhs,
                        int *iterations_out, double *relative_out,
                        const void *gauge, const void *clover_even,
                        const void *clover_odd, const void *clover_even_inv,
                        const void *clover_odd_inv) {
    if (n_rhs <= 0 || iterations_out == nullptr || relative_out == nullptr ||
        out_batch == nullptr || in_batch == nullptr || gauge == nullptr ||
        clover_even == nullptr || clover_odd == nullptr ||
        clover_even_inv == nullptr || clover_odd_inv == nullptr) {
      throw std::runtime_error(
          "KUPL fused standalone BiCGStab: invalid arguments");
    }
    if (set.parameters_.get(kUseInitialGuess) != 0) {
      throw std::runtime_error(
          "KUPL fused standalone BiCGStab supports cold-start solves only");
    }
    if (mrhs_env_truthy("KUPL_CLOVER_MIXED")) {
      throw std::runtime_error(
          "KUPL fused standalone BiCGStab does not support mixed precision");
    }
    ensure_gauge(gauge);
    const int parity = set.target_parity();
    const int64_t vectors = set.geometry_.parity_vectors;
    const int64_t block = static_cast<int64_t>(n_rhs) * vectors;
    const int max_iter = set.parameters_.get(kMaxIter);
    if (max_iter <= 0) {
      throw std::runtime_error(
          "KUPL fused standalone BiCGStab: max_iter must be positive");
    }
    const int32_t data_type = set.parameters_.get(kDataType);
    Real clover_relative_tolerance;
    if (data_type == kLatC64) {
      const double factor =
          mrhs_positive_env_double("KUPL_CLOVER_TOL_FACTOR", 1.0);
      clover_relative_tolerance = static_cast<Real>(
          std::min(static_cast<double>(set.atol()) * factor,
                   static_cast<double>(
                       std::max(set.atol(), set.residual_floor()))));
    } else {
      clover_relative_tolerance = static_cast<Real>(0.1) * set.atol();
    }
    const std::array<const C *, 2> clover = {
        static_cast<const C *>(clover_even),
        static_cast<const C *>(clover_odd)};
    const std::array<const C *, 2> inverse = {
        static_cast<const C *>(clover_even_inv),
        static_cast<const C *>(clover_odd_inv)};
    std::vector<C> compact_rhs(static_cast<std::size_t>(block));
    std::vector<C> solution(static_cast<std::size_t>(block));
    std::vector<C> scratch_a(static_cast<std::size_t>(block));
    std::vector<C> scratch_b(static_cast<std::size_t>(block));
    const auto *full_in = static_cast<const C *>(in_batch);
    auto *full_out = static_cast<C *>(out_batch);
    prepare_schur_batch(compact_rhs.data(), full_in, n_rhs, parity,
                        inverse.data(), scratch_a.data(), scratch_b.data());
    const auto apply_schur = [&](const C *in_ptr, C *out_ptr) {
      apply_schur_batch(in_ptr, out_ptr, n_rhs, parity, clover.data(),
                        inverse.data(), scratch_a.data(), scratch_b.data());
    };
    std::vector<Real> rel_tol(static_cast<std::size_t>(n_rhs),
                              clover_relative_tolerance);
    std::vector<int> iterations;
    bicgstab_batch(apply_schur, solution.data(), compact_rhs.data(), n_rhs,
                   vectors, rel_tol, max_iter, iterations);
    reconstruct_schur_batch(full_out, full_in, solution.data(), n_rhs,
                            parity, inverse.data(), scratch_a.data(),
                            scratch_b.data());
    std::vector<C> ax(static_cast<std::size_t>(2 * block));
    std::vector<C> residual(static_cast<std::size_t>(2 * block));
    full_operator_batch(full_out, ax.data(), n_rhs, clover.data(),
                        scratch_a.data());
    for (int64_t i = 0; i < 2 * block; ++i) {
      residual[static_cast<std::size_t>(i)] =
          full_in[i] - ax[static_cast<std::size_t>(i)];
    }
    std::vector<Real> res2[2];
    std::vector<Real> rhs2[2];
    for (int parity_index = 0; parity_index < 2; ++parity_index) {
      const int64_t offset = static_cast<int64_t>(parity_index) * block;
      batch_norm2(residual.data() + offset, n_rhs, vectors,
                  res2[parity_index]);
      batch_norm2(full_in + offset, n_rhs, vectors, rhs2[parity_index]);
    }
    for (int b = 0; b < n_rhs; ++b) {
      const std::size_t i = static_cast<std::size_t>(b);
      const Real rhs_norm =
          std::sqrt(std::max(rhs2[0][i] + rhs2[1][i], Real(0)));
      const Real absolute =
          std::sqrt(std::max(res2[0][i] + res2[1][i], Real(0)));
      double relative = 0.0;
      if (std::isfinite(static_cast<double>(rhs_norm)) &&
          std::isfinite(static_cast<double>(absolute)) && rhs_norm > Real(0)) {
        relative = static_cast<double>(absolute / rhs_norm);
      } else if (rhs_norm == Real(0) && absolute == Real(0)) {
        relative = 0.0;
      } else {
        relative = std::numeric_limits<double>::infinity();
      }
      iterations_out[b] = iterations[i];
      relative_out[b] = relative;
    }
    int max_iterations = 0;
    for (int value : iterations) {
      max_iterations = std::max(max_iterations, value);
    }
    set.set_iterations(max_iterations);
  }

  void solve_multigrid_batch(void *out_batch, const void *in_batch, int n_rhs,
                             int *iterations_out, double *relative_out,
                             const void *gauge, const C *const *clover,
                             const C *const *inverse, const long long *set_ptrs,
                             const int32_t *params) {
    if (n_rhs <= 0 || out_batch == nullptr || in_batch == nullptr ||
        iterations_out == nullptr || relative_out == nullptr ||
        gauge == nullptr || clover == nullptr || inverse == nullptr ||
        set_ptrs == nullptr || params == nullptr) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG: invalid arguments");
    }
    if (clover[0] == nullptr || clover[1] == nullptr ||
        inverse[0] == nullptr || inverse[1] == nullptr) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG: null Clover term");
    }
    if (params[kMgNumLevel] != 2) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG supports two-level hierarchies only");
    }
    if (std::getenv("PYQCU_MG_COARSE_WARM") != nullptr &&
        mrhs_env_truthy("PYQCU_MG_COARSE_WARM")) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG does not support warm coarse state");
    }
    if (mrhs_env_truthy("PYQCU_MG_ADAPTIVE_ACCEPT") ||
        mrhs_env_truthy("PYQCU_MG_COARSE_PROJECT") ||
        mrhs_env_truthy("PYQCU_MG_WARM_COARSE")) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG does not support this experiment env");
    }
    const int raw_mode = params[kMgUseOuterMode];
    const bool zero_word = raw_mode == 0;
    const int solver_mode =
        zero_word
            ? (kMgModeFgmres | kMgModeMrSmoother |
               ((20 + 1) << kMgModeMuPostShift))
            : raw_mode;
    if (mg_kupl_rejected_mode_bits(solver_mode) != 0) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG rejects the outer-mode word");
    }
    if ((solver_mode & kMgModeCaGcr) != 0 ||
        (solver_mode & kMgModeBicgstabL) != 0) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG currently supports FGMRES/MR only");
    }
    if ((solver_mode & kMgModeChebyshev) != 0) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG does not support Chebyshev smoothing");
    }
    const int mu_pre =
        (zero_word && params[kMgMuPre] == 0)
            ? 0
            : mg_mu_pre_steps(params[kMgMuPre]);
    const int packed_post =
        (solver_mode >> kMgModeMuPostShift) & kMgModeMuPostMask;
    int mu_post = 0;
    if (packed_post > 0) {
      mu_post = packed_post - 1;
    } else {
      const char *text = std::getenv("PYQCU_MG_MU_POST");
      mu_post = text != nullptr ? std::atoi(text) : 0;
    }
    const int base = kMgLevel1E;
    const int E = params[base + 0];
    const int Xc = params[base + 1];
    const int Yc = params[base + 2];
    const int Zc = params[base + 3];
    const int Tc = params[base + 4];
    const int coarse_max_iter = params[base + 5];
    const int level_type = params[base + 6];
    const bool mixed =
        std::is_same_v<Real, double> && params[kDataType] == kLatC128 &&
        level_type == kLatC64;
    if (level_type != params[kDataType] && !mixed) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG supports only c128-fine/c64-coarse "
          "mixed coarse dtype");
    }
    if (mixed && !mixed_enabled_) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG mixed hierarchy was not configured");
    }
    if (E <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        coarse_max_iter <= 0) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG has invalid coarse level params");
    }
    const auto &g = set.geometry_;
    const int Xf = g.local[0];
    const int Yf = g.local[1];
    const int Zf = g.local[2];
    const int Tf = g.local[3] / 2;
    if ((g.local[3] & 1) != 0 || Xf % Xc != 0 || Yf % Yc != 0 ||
        Zf % Zc != 0 || Tf % Tc != 0) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG coarse geometry does not divide fine");
    }
    const int parity = set.target_parity();
    const int other = 1 - parity;
    const int64_t vectors = g.parity_vectors;
    const int64_t block = static_cast<int64_t>(n_rhs) * vectors;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    const int64_t coarse_block =
        static_cast<int64_t>(E) * coarse_volume;
    const int64_t coarse_total = static_cast<int64_t>(n_rhs) * coarse_block;
    const int64_t half_sites = g.half_sites;
    if (vectors != static_cast<int64_t>(kVector) * half_sites) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG compact vector size mismatch");
    }
    const int max_iter = set.parameters_.get(kMaxIter);
    const Real fine_tol = set.atol();
    if (max_iter <= 0 || !(fine_tol > Real(0))) {
      throw std::runtime_error(
          "KUPL fused multi-RHS MG requires max_iter/atol > 0");
    }
    const Real coarse_tol_configured =
        set.real_parameter(kMgLevel1Atol);
    const Real coarse_tol =
        coarse_tol_configured > Real(0) ? coarse_tol_configured : Real(1e-3);
    const C *lonv = nullptr;
    const C *hop_nn = nullptr;
    const C *hop_diag = nullptr;
    const C *sitting = nullptr;
    if (!mixed) {
      lonv = reinterpret_cast<const C *>(set_ptrs[30]);
      hop_nn = reinterpret_cast<const C *>(set_ptrs[31]);
      hop_diag = reinterpret_cast<const C *>(set_ptrs[32]);
      sitting = reinterpret_cast<const C *>(set_ptrs[33]);
      if (lonv == nullptr || hop_nn == nullptr || hop_diag == nullptr ||
          sitting == nullptr) {
        throw std::runtime_error(
            "KUPL fused multi-RHS MG coarse assets are incomplete");
      }
    } else {
      mixed_null64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[30]);
      mixed_hnn64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[31]);
      mixed_hdg64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[32]);
      mixed_sit64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[33]);
      if (mixed_null64_ == nullptr || mixed_hnn64_ == nullptr ||
          mixed_hdg64_ == nullptr || mixed_sit64_ == nullptr) {
        throw std::runtime_error(
            "KUPL fused multi-RHS MG mixed coarse assets are incomplete");
      }
    }
    ensure_gauge(gauge);
    std::vector<C> frhs(static_cast<std::size_t>(block));
    std::vector<C> fx(static_cast<std::size_t>(block), C(0));
    std::vector<C> scratch_a(static_cast<std::size_t>(block));
    std::vector<C> scratch_b(static_cast<std::size_t>(block));
    const auto *full_in = static_cast<const C *>(in_batch);
    auto *full_out = static_cast<C *>(out_batch);
    prepare_schur_batch(frhs.data(), full_in, n_rhs, parity, inverse,
                        scratch_a.data(), scratch_b.data());
    const auto apply_fine = [&](const C *in_ptr, C *out_ptr) {
      apply_schur_batch(in_ptr, out_ptr, n_rhs, parity, clover, inverse,
                        scratch_a.data(), scratch_b.data());
    };
    const auto coarse_apply = [&](const C *in_ptr, C *out_ptr) {
      coarse_dslash_batch(out_ptr, in_ptr, n_rhs, E, Xc, Yc, Zc, Tc,
                          sitting, hop_nn, hop_diag);
    };
    std::vector<C> p_r(static_cast<std::size_t>(block));
    std::vector<C> p_v(static_cast<std::size_t>(block));
    std::vector<C> p_corr(static_cast<std::size_t>(block));
    std::vector<C> c_rhs(static_cast<std::size_t>(coarse_total));
    std::vector<C> c_x(static_cast<std::size_t>(coarse_total));
    const auto precond = [&](const C *in_vec, C *out_vec) {
      if (mixed) {
        mixed_vcycle_batch(
            out_vec, in_vec, n_rhs, E, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
            parity, mu_pre, mu_post, coarse_tol, coarse_max_iter,
            mixed_null64_, mixed_hnn64_, mixed_hdg64_, mixed_sit64_,
            std::array<const C *, 2>{clover[0], clover[1]},
            std::array<const C *, 2>{inverse[0], inverse[1]});
        return;
      }
      std::fill(out_vec, out_vec + block, C(0));
      std::copy(in_vec, in_vec + block, p_r.begin());
      mr_smooth_batch(apply_fine, out_vec, p_r.data(), n_rhs, vectors,
                      mu_pre);
      restrict_batch(c_rhs.data(), p_r.data(), n_rhs, E, kVector, Xf, Yf,
                     Zf, Tf, Xc, Yc, Zc, Tc, lonv);
      std::vector<Real> coarse_rel(static_cast<std::size_t>(n_rhs),
                                   coarse_tol);
      std::vector<int> c_iters;
      bicgstab_batch(coarse_apply, c_x.data(), c_rhs.data(), n_rhs,
                     coarse_block, coarse_rel, coarse_max_iter, c_iters);
      prolong_batch(p_corr.data(), c_x.data(), n_rhs, E, kVector, Xf, Yf,
                    Zf, Tf, Xc, Yc, Zc, Tc, lonv);
      for (int64_t index = 0; index < block; ++index) {
        out_vec[index] += p_corr[static_cast<std::size_t>(index)];
      }
      if (mu_post > 0) {
        apply_fine(out_vec, p_v.data());
        for (int64_t index = 0; index < block; ++index) {
          p_r[static_cast<std::size_t>(index)] =
              in_vec[index] - p_v[static_cast<std::size_t>(index)];
        }
        mr_smooth_batch(apply_fine, out_vec, p_r.data(), n_rhs, vectors,
                        mu_post);
      }
    };
    std::vector<Real> full_rhs2[2];
    for (int p = 0; p < 2; ++p) {
      batch_norm2(full_in + static_cast<int64_t>(p) * block, n_rhs, vectors,
                  full_rhs2[p]);
    }
    std::vector<Real> schur_rhs2;
    batch_norm2(frhs.data(), n_rhs, vectors, schur_rhs2);
    std::vector<Real> target(static_cast<std::size_t>(n_rhs), Real(0));
    for (int b = 0; b < n_rhs; ++b) {
      const std::size_t i = static_cast<std::size_t>(b);
      const Real full_norm =
          std::sqrt(std::max(full_rhs2[0][i] + full_rhs2[1][i], Real(0)));
      const Real schur_norm =
          std::sqrt(std::max(schur_rhs2[i], Real(0)));
      target[i] = fine_tol * std::min(full_norm, schur_norm);
    }
    struct FgmresState {
      std::vector<C> H;
      std::vector<C> cs;
      std::vector<C> sn;
      std::vector<C> g;
      std::vector<C> y;
      bool active = false;
      bool converged = false;
    };
    const int m = 10;
    std::vector<std::vector<C>> V(
        static_cast<std::size_t>(m + 1),
        std::vector<C>(static_cast<std::size_t>(block), C(0)));
    std::vector<std::vector<C>> Z(
        static_cast<std::size_t>(m), std::vector<C>(
            static_cast<std::size_t>(block), C(0)));
    std::vector<C> image(static_cast<std::size_t>(block), C(0));
    std::vector<FgmresState> st(static_cast<std::size_t>(n_rhs));
    for (int b = 0; b < n_rhs; ++b) {
      auto &state = st[static_cast<std::size_t>(b)];
      state.H.assign(static_cast<std::size_t>((m + 1) * m), C(0));
      state.cs.assign(static_cast<std::size_t>(m), C(1, 0));
      state.sn.assign(static_cast<std::size_t>(m), C(0));
      state.g.assign(static_cast<std::size_t>(m + 1), C(0));
      state.y.assign(static_cast<std::size_t>(m), C(0));
      const Real res0 =
          std::sqrt(std::max(schur_rhs2[static_cast<std::size_t>(b)], Real(0)));
      state.active = res0 > target[static_cast<std::size_t>(b)];
      state.converged = !state.active;
    }
    std::vector<int> iterations(static_cast<std::size_t>(n_rhs), 0);
    std::vector<Real> image_norm2;
    std::vector<C> proj;
    std::vector<Real> next_norm2;
    const int restarts = (max_iter + m - 1) / m;
    for (int restart = 0; restart < restarts; ++restart) {
      if (restart == 0) {
        std::copy(frhs.begin(), frhs.end(), image.begin());
        image_norm2 = schur_rhs2;
      } else {
        apply_fine(fx.data(), image.data());
        for (int64_t index = 0; index < block; ++index) {
          image[static_cast<std::size_t>(index)] =
              frhs[static_cast<std::size_t>(index)] -
              image[static_cast<std::size_t>(index)];
        }
        batch_norm2(image.data(), n_rhs, vectors, image_norm2);
      }
      bool any_active = false;
      for (int b = 0; b < n_rhs; ++b) {
        auto &state = st[static_cast<std::size_t>(b)];
        if (!state.active) {
          continue;
        }
        const Real resn =
            std::sqrt(std::max(image_norm2[static_cast<std::size_t>(b)],
                               Real(0)));
        if (!std::isfinite(static_cast<double>(resn))) {
          state.active = false;
          state.converged = false;
          continue;
        }
        if (resn <= target[static_cast<std::size_t>(b)]) {
          state.active = false;
          state.converged = true;
          continue;
        }
        any_active = true;
      }
      if (!any_active) {
        break;
      }
      for (int b = 0; b < n_rhs; ++b) {
        auto &state = st[static_cast<std::size_t>(b)];
        C *v0 = V[0].data() + static_cast<int64_t>(b) * vectors;
        if (!state.active) {
          std::fill(v0, v0 + vectors, C(0));
          continue;
        }
        const Real resn =
            std::sqrt(std::max(image_norm2[static_cast<std::size_t>(b)],
                               Real(0)));
        const Real inv = resn > Real(0) ? Real(1) / resn : Real(0);
        const C *rrow = image.data() + static_cast<int64_t>(b) * vectors;
        for (int64_t k = 0; k < vectors; ++k) {
          v0[k] = rrow[k] * inv;
        }
        std::fill(state.H.begin(), state.H.end(), C(0));
        std::fill(state.cs.begin(), state.cs.end(), C(1, 0));
        std::fill(state.sn.begin(), state.sn.end(), C(0));
        std::fill(state.g.begin(), state.g.end(), C(0));
        std::fill(state.y.begin(), state.y.end(), C(0));
        state.g[0] = C(resn, 0);
      }
      int used = 0;
      for (int j = 0; j < m; ++j) {
        bool any = false;
        for (int b = 0; b < n_rhs; ++b) {
          any = any || st[static_cast<std::size_t>(b)].active;
        }
        if (!any) {
          break;
        }
        precond(V[static_cast<std::size_t>(j)].data(),
                Z[static_cast<std::size_t>(j)].data());
        apply_fine(Z[static_cast<std::size_t>(j)].data(), image.data());
        proj.assign(static_cast<std::size_t>((j + 1) * n_rhs), C(0));
#pragma omp parallel
        {
          std::vector<Real> lr(
              static_cast<std::size_t>((j + 1) * n_rhs), Real(0));
          std::vector<Real> li(
              static_cast<std::size_t>((j + 1) * n_rhs), Real(0));
#pragma omp for schedule(static)
          for (int64_t k = 0; k < block; ++k) {
            const int b = static_cast<int>(k / vectors);
            if (!st[static_cast<std::size_t>(b)].active) {
              continue;
            }
            const C &y = image[static_cast<std::size_t>(k)];
            for (int i = 0; i <= j; ++i) {
              const C &x =
                  V[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
              const std::size_t slot =
                  static_cast<std::size_t>(i * n_rhs + b);
              lr[slot] += x.real() * y.real() + x.imag() * y.imag();
              li[slot] += x.real() * y.imag() - x.imag() * y.real();
            }
          }
#pragma omp critical
          {
            for (int i = 0; i <= j; ++i) {
              for (int b = 0; b < n_rhs; ++b) {
                const std::size_t slot =
                    static_cast<std::size_t>(i * n_rhs + b);
                proj[slot] += C(lr[slot], li[slot]);
              }
            }
          }
        }
        allreduce_complex(proj);
        for (int i = 0; i <= j; ++i) {
          for (int b = 0; b < n_rhs; ++b) {
            st[static_cast<std::size_t>(b)].H
                [static_cast<std::size_t>(i * m + j)] =
                proj[static_cast<std::size_t>(i * n_rhs + b)];
          }
        }
#pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < block; ++k) {
          const int b = static_cast<int>(k / vectors);
          if (!st[static_cast<std::size_t>(b)].active) {
            continue;
          }
          C value = image[static_cast<std::size_t>(k)];
          for (int i = 0; i <= j; ++i) {
            value -= proj[static_cast<std::size_t>(i * n_rhs + b)] *
                     V[static_cast<std::size_t>(i)]
                      [static_cast<std::size_t>(k)];
          }
          image[static_cast<std::size_t>(k)] = value;
        }
        batch_norm2(image.data(), n_rhs, vectors, next_norm2);
        for (int b = 0; b < n_rhs; ++b) {
          auto &state = st[static_cast<std::size_t>(b)];
          if (!state.active) {
            continue;
          }
          const Real next =
              std::sqrt(std::max(next_norm2[static_cast<std::size_t>(b)],
                                 Real(0)));
          state.H[static_cast<std::size_t>((j + 1) * m + j)] = C(next, 0);
        }
        C *vnext = V[static_cast<std::size_t>(j + 1)].data();
#pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < block; ++k) {
          const int b = static_cast<int>(k / vectors);
          if (!st[static_cast<std::size_t>(b)].active) {
            vnext[k] = C(0);
            continue;
          }
          const Real next =
              std::sqrt(std::max(next_norm2[static_cast<std::size_t>(b)],
                                 Real(0)));
          vnext[k] = next > Real(0)
                         ? image[static_cast<std::size_t>(k)] / next
                         : C(0);
        }
        for (int b = 0; b < n_rhs; ++b) {
          auto &state = st[static_cast<std::size_t>(b)];
          if (!state.active) {
            continue;
          }
          auto &H = state.H;
          for (int i = 0; i < j; ++i) {
            const C a = H[static_cast<std::size_t>(i * m + j)];
            const C bval = H[static_cast<std::size_t>((i + 1) * m + j)];
            H[static_cast<std::size_t>(i * m + j)] =
                state.cs[static_cast<std::size_t>(i)] * a +
                state.sn[static_cast<std::size_t>(i)] * bval;
            H[static_cast<std::size_t>((i + 1) * m + j)] =
                -std::conj(state.sn[static_cast<std::size_t>(i)]) * a +
                state.cs[static_cast<std::size_t>(i)] * bval;
          }
          const C a = H[static_cast<std::size_t>(j * m + j)];
          const C bval = H[static_cast<std::size_t>((j + 1) * m + j)];
          MgGivensRotation<Real> rotation;
          mg_givens_rotation<Real>(a, bval, rotation);
          state.cs[static_cast<std::size_t>(j)] =
              C(rotation.cosine, 0);
          state.sn[static_cast<std::size_t>(j)] = rotation.sine;
          H[static_cast<std::size_t>(j * m + j)] = rotation.diagonal;
          H[static_cast<std::size_t>((j + 1) * m + j)] = C(0);
          const C g0 = state.g[static_cast<std::size_t>(j)];
          const C g1 = state.g[static_cast<std::size_t>(j + 1)];
          state.g[static_cast<std::size_t>(j)] =
              state.cs[static_cast<std::size_t>(j)] * g0 +
              state.sn[static_cast<std::size_t>(j)] * g1;
          state.g[static_cast<std::size_t>(j + 1)] =
              -std::conj(state.sn[static_cast<std::size_t>(j)]) * g0 +
              state.cs[static_cast<std::size_t>(j)] * g1;
        }
        used = j + 1;
        bool all_converged = true;
        for (int b = 0; b < n_rhs; ++b) {
          const auto &state = st[static_cast<std::size_t>(b)];
          if (!state.active) {
            continue;
          }
          if (!(std::abs(state.g[static_cast<std::size_t>(j + 1)]) <=
                target[static_cast<std::size_t>(b)])) {
            all_converged = false;
            break;
          }
        }
        if (all_converged) {
          break;
        }
      }
      if (used <= 0) {
        break;
      }
      for (int b = 0; b < n_rhs; ++b) {
        auto &state = st[static_cast<std::size_t>(b)];
        if (!state.active) {
          continue;
        }
        for (int i = used - 1; i >= 0; --i) {
          C sum = state.g[static_cast<std::size_t>(i)];
          for (int k = i + 1; k < used; ++k) {
            sum -= state.H[static_cast<std::size_t>(i * m + k)] *
                   state.y[static_cast<std::size_t>(k)];
          }
          state.y[static_cast<std::size_t>(i)] = mg_guarded_divide<Real>(
              sum, state.H[static_cast<std::size_t>(i * m + i)]);
        }
        C *xrow = fx.data() + static_cast<int64_t>(b) * vectors;
        for (int i = 0; i < used; ++i) {
          const C coeff = state.y[static_cast<std::size_t>(i)];
          if (coeff == C(0)) {
            continue;
          }
          const C *zrow =
              Z[static_cast<std::size_t>(i)].data() +
              static_cast<int64_t>(b) * vectors;
#pragma omp parallel for schedule(static)
          for (int64_t k = 0; k < vectors; ++k) {
            xrow[k] += coeff * zrow[k];
          }
        }
        iterations[static_cast<std::size_t>(b)] += used;
      }
    }
    reconstruct_schur_batch(full_out, full_in, fx.data(), n_rhs, parity,
                            inverse, scratch_a.data(), scratch_b.data());
    std::vector<C> full_ax(static_cast<std::size_t>(2 * block));
    std::vector<C> full_res(static_cast<std::size_t>(2 * block));
    full_operator_batch(full_out, full_ax.data(), n_rhs, clover,
                        scratch_a.data());
    for (int64_t i = 0; i < 2 * block; ++i) {
      full_res[static_cast<std::size_t>(i)] =
          full_in[i] - full_ax[static_cast<std::size_t>(i)];
    }
    std::vector<Real> res2[2];
    for (int p = 0; p < 2; ++p) {
      batch_norm2(full_res.data() + static_cast<int64_t>(p) * block, n_rhs,
                  vectors, res2[p]);
    }
    for (int b = 0; b < n_rhs; ++b) {
      const std::size_t i = static_cast<std::size_t>(b);
      const Real resnorm =
          std::sqrt(std::max(res2[0][i] + res2[1][i], Real(0)));
      const Real rhsnorm =
          std::sqrt(std::max(full_rhs2[0][i] + full_rhs2[1][i], Real(0)));
      double relative = 0.0;
      if (rhsnorm > Real(0)) {
        relative = std::isfinite(static_cast<double>(resnorm))
                       ? static_cast<double>(resnorm / rhsnorm)
                       : std::numeric_limits<double>::infinity();
      } else if (resnorm != Real(0)) {
        relative = std::numeric_limits<double>::infinity();
      }
      iterations_out[b] = iterations[i];
      relative_out[b] = relative;
    }
    int max_iterations = 0;
    for (int value : iterations) {
      max_iterations = std::max(max_iterations, value);
    }
    set.set_iterations(max_iterations);
    (void)other;
  }

  void apply_preconditioner_single(void *out_vec, const void *in_vec,
                                   const void *gauge, const C *const *clover,
                                   const C *const *inverse,
                                   const long long *set_ptrs,
                                   const int32_t *params) {
    if (out_vec == nullptr || in_vec == nullptr || gauge == nullptr ||
        clover == nullptr || inverse == nullptr || set_ptrs == nullptr ||
        params == nullptr) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner: invalid arguments");
    }
    if (clover[0] == nullptr || clover[1] == nullptr ||
        inverse[0] == nullptr || inverse[1] == nullptr) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner: null Clover term");
    }
    if (params[kMgNumLevel] != 2) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner supports two-level hierarchies only");
    }
    if (std::getenv("PYQCU_MG_COARSE_WARM") != nullptr &&
        mrhs_env_truthy("PYQCU_MG_COARSE_WARM")) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner does not support warm coarse state");
    }
    if (mrhs_env_truthy("PYQCU_MG_ADAPTIVE_ACCEPT") ||
        mrhs_env_truthy("PYQCU_MG_COARSE_PROJECT") ||
        mrhs_env_truthy("PYQCU_MG_WARM_COARSE")) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner does not support this experiment env");
    }
    const int raw_mode = params[kMgUseOuterMode];
    const bool zero_word = raw_mode == 0;
    const int solver_mode =
        zero_word
            ? (kMgModeFgmres | kMgModeMrSmoother |
               ((20 + 1) << kMgModeMuPostShift))
            : raw_mode;
    if (mg_kupl_rejected_mode_bits(solver_mode) != 0) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner rejects the outer-mode word");
    }
    if ((solver_mode & kMgModeCaGcr) != 0 ||
        (solver_mode & kMgModeBicgstabL) != 0) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner supports FGMRES/MR only");
    }
    if ((solver_mode & kMgModeChebyshev) != 0) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner does not support Chebyshev smoothing");
    }
    const int mu_pre =
        (zero_word && params[kMgMuPre] == 0)
            ? 0
            : mg_mu_pre_steps(params[kMgMuPre]);
    const int packed_post =
        (solver_mode >> kMgModeMuPostShift) & kMgModeMuPostMask;
    int mu_post = 0;
    if (packed_post > 0) {
      mu_post = packed_post - 1;
    } else {
      const char *text = std::getenv("PYQCU_MG_MU_POST");
      mu_post = text != nullptr ? std::atoi(text) : 0;
    }
    const int base = kMgLevel1E;
    const int E = params[base + 0];
    const int Xc = params[base + 1];
    const int Yc = params[base + 2];
    const int Zc = params[base + 3];
    const int Tc = params[base + 4];
    const int coarse_max_iter = params[base + 5];
    const int level_type = params[base + 6];
    const bool mixed =
        std::is_same_v<Real, double> && params[kDataType] == kLatC128 &&
        level_type == kLatC64;
    if (level_type != params[kDataType] && !mixed) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner supports only c128-fine/c64-coarse "
          "mixed coarse dtype");
    }
    if (mixed && !mixed_enabled_) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner mixed hierarchy was not configured");
    }
    if (E <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 ||
        coarse_max_iter <= 0) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner has invalid coarse level params");
    }
    const auto &g = set.geometry_;
    const int Xf = g.local[0];
    const int Yf = g.local[1];
    const int Zf = g.local[2];
    const int Tf = g.local[3] / 2;
    if ((g.local[3] & 1) != 0 || Xf % Xc != 0 || Yf % Yc != 0 ||
        Zf % Zc != 0 || Tf % Tc != 0) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner coarse geometry does not divide fine");
    }
    const int parity = set.target_parity();
    const int64_t vectors = g.parity_vectors;
    const int64_t block = vectors;
    const int64_t coarse_volume =
        static_cast<int64_t>(Xc) * Yc * Zc * Tc;
    const int64_t coarse_block = static_cast<int64_t>(E) * coarse_volume;
    const int64_t half_sites = g.half_sites;
    if (vectors != static_cast<int64_t>(kVector) * half_sites) {
      throw std::runtime_error(
          "KUPL fused MG preconditioner compact vector size mismatch");
    }
    const Real coarse_tol_configured =
        set.real_parameter(kMgLevel1Atol);
    const Real coarse_tol =
        coarse_tol_configured > Real(0) ? coarse_tol_configured : Real(1e-3);
    const C *lonv = nullptr;
    const C *hop_nn = nullptr;
    const C *hop_diag = nullptr;
    const C *sitting = nullptr;
    if (!mixed) {
      lonv = reinterpret_cast<const C *>(set_ptrs[30]);
      hop_nn = reinterpret_cast<const C *>(set_ptrs[31]);
      hop_diag = reinterpret_cast<const C *>(set_ptrs[32]);
      sitting = reinterpret_cast<const C *>(set_ptrs[33]);
      if (lonv == nullptr || hop_nn == nullptr || hop_diag == nullptr ||
          sitting == nullptr) {
        throw std::runtime_error(
            "KUPL fused MG preconditioner coarse assets are incomplete");
      }
    } else {
      mixed_null64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[30]);
      mixed_hnn64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[31]);
      mixed_hdg64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[32]);
      mixed_sit64_ = reinterpret_cast<const Complex<float> *>(set_ptrs[33]);
      if (mixed_null64_ == nullptr || mixed_hnn64_ == nullptr ||
          mixed_hdg64_ == nullptr || mixed_sit64_ == nullptr) {
        throw std::runtime_error(
            "KUPL fused MG preconditioner mixed coarse assets are incomplete");
      }
    }
    ensure_gauge(gauge);
    const C *in_ptr = static_cast<const C *>(in_vec);
    C *out_ptr = static_cast<C *>(out_vec);
    if (mixed) {
      mixed_vcycle_batch(
          out_ptr, in_ptr, 1, E, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, parity,
          mu_pre, mu_post, coarse_tol, coarse_max_iter, mixed_null64_,
          mixed_hnn64_, mixed_hdg64_, mixed_sit64_,
          std::array<const C *, 2>{clover[0], clover[1]},
          std::array<const C *, 2>{inverse[0], inverse[1]});
      return;
    }
    std::vector<C> scratch_a(static_cast<std::size_t>(block));
    std::vector<C> scratch_b(static_cast<std::size_t>(block));
    const auto apply_fine = [&](const C *in, C *out) {
      apply_schur_batch(in, out, 1, parity, clover, inverse,
                        scratch_a.data(), scratch_b.data());
    };
    const auto coarse_apply = [&](const C *in, C *out) {
      coarse_dslash_batch(out, in, 1, E, Xc, Yc, Zc, Tc, sitting, hop_nn,
                          hop_diag);
    };
    std::vector<C> p_r(static_cast<std::size_t>(block));
    std::vector<C> p_v(static_cast<std::size_t>(block));
    std::vector<C> p_corr(static_cast<std::size_t>(block));
    std::vector<C> c_rhs(static_cast<std::size_t>(coarse_block));
    std::vector<C> c_x(static_cast<std::size_t>(coarse_block));
    std::fill(out_ptr, out_ptr + block, C(0));
    std::copy(in_ptr, in_ptr + block, p_r.begin());
    mr_smooth_batch(apply_fine, out_ptr, p_r.data(), 1, vectors, mu_pre);
    restrict_batch(c_rhs.data(), p_r.data(), 1, E, kVector, Xf, Yf, Zf, Tf,
                   Xc, Yc, Zc, Tc, lonv);
    std::vector<Real> coarse_rel(1, coarse_tol);
    std::vector<int> c_iters;
    bicgstab_batch(coarse_apply, c_x.data(), c_rhs.data(), 1, coarse_block,
                   coarse_rel, coarse_max_iter, c_iters);
    prolong_batch(p_corr.data(), c_x.data(), 1, E, kVector, Xf, Yf, Zf, Tf,
                  Xc, Yc, Zc, Tc, lonv);
    for (int64_t i = 0; i < block; ++i) {
      out_ptr[i] += p_corr[static_cast<std::size_t>(i)];
    }
    if (mu_post > 0) {
      apply_fine(out_ptr, p_v.data());
      for (int64_t i = 0; i < block; ++i) {
        p_r[static_cast<std::size_t>(i)] =
            in_ptr[i] - p_v[static_cast<std::size_t>(i)];
      }
      mr_smooth_batch(apply_fine, out_ptr, p_r.data(), 1, vectors, mu_post);
    }
  }
};

namespace {

struct MrhsMultigridJobBase {
  virtual ~MrhsMultigridJobBase() = default;
  virtual void run(void *out_batch, const void *in_batch, int n_rhs,
                   int *iterations_out, double *relative_out,
                   const long long *set_ptrs, const int32_t *params) = 0;
  virtual void run_preconditioner(void *out_vec, const void *in_vec,
                                  const long long *set_ptrs,
                                  const int32_t *params) = 0;
};

template <typename Real>
struct MrhsMultigridJob final : MrhsMultigridJobBase {
  using C = Complex<Real>;
  std::shared_ptr<LatticeSetBase> owner;
  LatticeSet<Real> *set;
  MrhsBatchWorkspace<Real> workspace;
  const void *gauge;
  const C *clover_storage[2];
  const C *inverse_storage[2];

  MrhsMultigridJob(std::shared_ptr<LatticeSetBase> owner_,
                   LatticeSet<Real> *set_, const void *gauge_,
                   const void *ce, const void *co, const void *cei,
                   const void *coi, const int32_t *params,
                   const long long *set_ptrs_table)
      : owner(std::move(owner_)), set(set_), workspace(*set_),
        gauge(gauge_) {
    clover_storage[0] = static_cast<const C *>(ce);
    clover_storage[1] = static_cast<const C *>(co);
    inverse_storage[0] = static_cast<const C *>(cei);
    inverse_storage[1] = static_cast<const C *>(coi);
    workspace.configure_mixed(params, set_ptrs_table, gauge_, ce, co, cei,
                              coi);
  }

  void run(void *out_batch, const void *in_batch, int n_rhs,
           int *iterations_out, double *relative_out,
           const long long *set_ptrs, const int32_t *params) override {
    workspace.solve_multigrid_batch(out_batch, in_batch, n_rhs,
                                    iterations_out, relative_out, gauge,
                                    clover_storage, inverse_storage, set_ptrs,
                                    params);
  }

  void run_preconditioner(void *out_vec, const void *in_vec,
                          const long long *set_ptrs,
                          const int32_t *params) override {
    workspace.apply_preconditioner_single(
        out_vec, in_vec, gauge, clover_storage, inverse_storage, set_ptrs,
        params);
  }
};

std::mutex g_mrhs_mg_mutex;
std::map<std::pair<long long, int>, std::unique_ptr<MrhsMultigridJobBase>>
    g_mrhs_jobs;

template <typename Real>
int mrhs_mg_init_impl(long long _fermion_out, long long _fermion_in,
                      long long _gauge, long long _clover_ee,
                      long long _clover_oo, long long _clover_ee_inv,
                      long long _clover_oo_inv, long long _set_ptrs,
                      long long _params) {
  if (_fermion_out == 0 || _fermion_in == 0 || _gauge == 0 ||
      _clover_ee == 0 || _clover_oo == 0 || _clover_ee_inv == 0 ||
      _clover_oo_inv == 0 || _set_ptrs == 0 || _params == 0) {
    throw std::runtime_error(
        "KUPL fused multi-RHS MG init received a null pointer");
  }
  const auto *params = api::params_pointer(_params);
  auto base = api::lattice_set(_set_ptrs, _params);
  auto *set = dynamic_cast<LatticeSet<Real> *>(base.get());
  if (set == nullptr) {
    throw std::runtime_error(
        "KUPL fused multi-RHS MG init type mismatch");
  }
  auto job = std::make_unique<MrhsMultigridJob<Real>>(
      base, set, reinterpret_cast<const void *>(_gauge),
      reinterpret_cast<const void *>(_clover_ee),
      reinterpret_cast<const void *>(_clover_oo),
      reinterpret_cast<const void *>(_clover_ee_inv),
      reinterpret_cast<const void *>(_clover_oo_inv), params,
      reinterpret_cast<const long long *>(_set_ptrs));
  const std::pair<long long, int> key{_set_ptrs, params[kSetIndex]};
  std::lock_guard<std::mutex> lock(g_mrhs_mg_mutex);
  g_mrhs_jobs[key] = std::move(job);
  return 0;
}

} // namespace

} // namespace kupl::qcu

extern "C" {

int applyCloverMultigridPreconditionerInitQcu(
    long long _fermion_out, long long _fermion_in, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params) {
  return kupl::qcu::api::status_guarded(
      "CLOVER_MULTIGRID_MRHS_INIT", [&] {
        const auto *params = kupl::qcu::api::params_pointer(_params);
        if (params[kupl::qcu::kDataType] == kupl::qcu::kLatC64) {
          return kupl::qcu::mrhs_mg_init_impl<float>(
              _fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo,
              _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params);
        }
        if (params[kupl::qcu::kDataType] == kupl::qcu::kLatC128) {
          return kupl::qcu::mrhs_mg_init_impl<double>(
              _fermion_out, _fermion_in, _gauge, _clover_ee, _clover_oo,
              _clover_ee_inv, _clover_oo_inv, _set_ptrs, _params);
        }
        throw std::runtime_error("unsupported data type");
      });
}

int applyCloverMultigridMultiRhsQcu(long long _fermion_out_batch,
                                    long long _fermion_in_batch,
                                    long long _iterations_out,
                                    long long _relative_out,
                                    long long _set_ptrs, long long _params,
                                    int n_rhs, int rhs_tile) {
  (void)rhs_tile;
  return kupl::qcu::api::status_guarded(
      "CLOVER_MULTIGRID_MRHS", [&] {
        if (n_rhs <= 0 || _fermion_out_batch == 0 ||
            _fermion_in_batch == 0 || _iterations_out == 0 ||
            _relative_out == 0) {
          throw std::runtime_error("invalid arguments");
        }
        const auto *params = kupl::qcu::api::params_pointer(_params);
        const std::pair<long long, int> key{_set_ptrs,
                                            params[kupl::qcu::kSetIndex]};
        std::lock_guard<std::mutex> lock(kupl::qcu::g_mrhs_mg_mutex);
        auto it = kupl::qcu::g_mrhs_jobs.find(key);
        if (it == kupl::qcu::g_mrhs_jobs.end() || !it->second) {
          return 2;
        }
        it->second->run(
            reinterpret_cast<void *>(_fermion_out_batch),
            reinterpret_cast<const void *>(_fermion_in_batch), n_rhs,
            reinterpret_cast<int *>(_iterations_out),
            reinterpret_cast<double *>(_relative_out),
            reinterpret_cast<const long long *>(_set_ptrs), params);
        return 0;
      });
}

int applyCloverMultigridPreconditionerQcu(long long _fermion_out,
                                          long long _fermion_in,
                                          long long _set_ptrs,
                                          long long _params) {
  return kupl::qcu::api::status_guarded(
      "CLOVER_MULTIGRID_PRECONDITIONER", [&] {
        if (_fermion_out == 0 || _fermion_in == 0) {
          throw std::runtime_error("invalid arguments");
        }
        const auto *params = kupl::qcu::api::params_pointer(_params);
        const std::pair<long long, int> key{_set_ptrs,
                                            params[kupl::qcu::kSetIndex]};
        std::lock_guard<std::mutex> lock(kupl::qcu::g_mrhs_mg_mutex);
        auto it = kupl::qcu::g_mrhs_jobs.find(key);
        if (it == kupl::qcu::g_mrhs_jobs.end() || !it->second) {
          return 2;
        }
        it->second->run_preconditioner(
            reinterpret_cast<void *>(_fermion_out),
            reinterpret_cast<const void *>(_fermion_in),
            reinterpret_cast<const long long *>(_set_ptrs), params);
        return 0;
      });
}

int applyCloverMultigridGroupSolveQcu(long long _fermion_out,
                                       long long _fermion_in,
                                       long long _set_ptrs,
                                       long long _params) {
  return kupl::qcu::api::status_guarded(
      "CLOVER_MULTIGRID_GROUP_SOLVE", [&] {
        if (_fermion_out == 0 || _fermion_in == 0) {
          throw std::runtime_error("invalid arguments");
        }
        const auto *params = kupl::qcu::api::params_pointer(_params);
        const std::pair<long long, int> key{_set_ptrs,
                                            params[kupl::qcu::kSetIndex]};
        std::lock_guard<std::mutex> lock(kupl::qcu::g_mrhs_mg_mutex);
        auto it = kupl::qcu::g_mrhs_jobs.find(key);
        if (it == kupl::qcu::g_mrhs_jobs.end() || !it->second) {
          return 2;
        }
        int iterations = 0;
        double relative = 0.0;
        it->second->run(
            reinterpret_cast<void *>(_fermion_out),
            reinterpret_cast<const void *>(_fermion_in), 1, &iterations,
            &relative, reinterpret_cast<const long long *>(_set_ptrs), params);
        return 0;
      });
}

int applyCloverMultigridPreconditionerEndQcu(long long _set_ptrs,
                                             long long _params) {
  return kupl::qcu::api::status_guarded(
      "CLOVER_MULTIGRID_MRHS_END", [&] {
        const auto *params = kupl::qcu::api::params_pointer(_params);
        const std::pair<long long, int> key{_set_ptrs,
                                            params[kupl::qcu::kSetIndex]};
        std::lock_guard<std::mutex> lock(kupl::qcu::g_mrhs_mg_mutex);
        kupl::qcu::g_mrhs_jobs.erase(key);
        return 0;
      });
}

int applyCloverBistabCgMultiRhsQcu(
    long long _fermion_out_batch, long long _fermion_in_batch,
    long long _iterations_out, long long _relative_out, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params,
    int n_rhs, int rhs_tile) {
  (void)rhs_tile;
  return kupl::qcu::api::status_guarded(
      "CLOVER_BISTABCG_MRHS", [&] {
        if (_fermion_out_batch == 0 || _fermion_in_batch == 0 ||
            _iterations_out == 0 || _relative_out == 0 || _gauge == 0 ||
            _clover_ee == 0 || _clover_oo == 0 || _clover_ee_inv == 0 ||
            _clover_oo_inv == 0 || n_rhs <= 0) {
          throw std::runtime_error("invalid arguments");
        }
        const auto *params = kupl::qcu::api::params_pointer(_params);
        auto base = kupl::qcu::api::lattice_set(_set_ptrs, _params);
        const int data_type = params[kupl::qcu::kDataType];
        if (data_type == kupl::qcu::kLatC64) {
          auto *set =
              dynamic_cast<kupl::qcu::LatticeSet<float> *>(base.get());
          if (set == nullptr) {
            throw std::runtime_error("type mismatch");
          }
          kupl::qcu::MrhsBatchWorkspace<float> workspace(*set);
          workspace.standalone_solve(
              reinterpret_cast<void *>(_fermion_out_batch),
              reinterpret_cast<const void *>(_fermion_in_batch), n_rhs,
              reinterpret_cast<int *>(_iterations_out),
              reinterpret_cast<double *>(_relative_out),
              reinterpret_cast<const void *>(_gauge),
              reinterpret_cast<const void *>(_clover_ee),
              reinterpret_cast<const void *>(_clover_oo),
              reinterpret_cast<const void *>(_clover_ee_inv),
              reinterpret_cast<const void *>(_clover_oo_inv));
          return 0;
        }
        if (data_type == kupl::qcu::kLatC128) {
          auto *set =
              dynamic_cast<kupl::qcu::LatticeSet<double> *>(base.get());
          if (set == nullptr) {
            throw std::runtime_error("type mismatch");
          }
          kupl::qcu::MrhsBatchWorkspace<double> workspace(*set);
          workspace.standalone_solve(
              reinterpret_cast<void *>(_fermion_out_batch),
              reinterpret_cast<const void *>(_fermion_in_batch), n_rhs,
              reinterpret_cast<int *>(_iterations_out),
              reinterpret_cast<double *>(_relative_out),
              reinterpret_cast<const void *>(_gauge),
              reinterpret_cast<const void *>(_clover_ee),
              reinterpret_cast<const void *>(_clover_oo),
              reinterpret_cast<const void *>(_clover_ee_inv),
              reinterpret_cast<const void *>(_clover_oo_inv));
          return 0;
        }
        throw std::runtime_error("unsupported data type");
      });
}

} // extern "C"
