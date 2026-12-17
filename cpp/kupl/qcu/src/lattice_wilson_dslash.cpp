#include "kupl/lattice_halo.h"
#include "kupl/lattice_linalg.h"
#include "kupl/lattice_set.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace kupl::qcu {
// ALGORITHM-NOTE (KUPL Wilson dslash / CPU specialization, 2026-12-18):
// Same discrete Wilson/Clover operator as CUDA (gamma basis, -kappa/u_0
// hopping, hop-sign boundary phase), but engineered for bandwidth-bound
// Kunpeng CPUs (docs/kupl_vs_cuda_algorithms_20261114.md §3):
//   * gamma algebra is pre-projected into two 2x3 complex vectors per
//     direction (two linear combinations) so each direction needs 12 complex
//     adds + 6 complex 3x3 multiplies (=18 MAC) instead of 36;
//   * spinors are component-major `field[component*half_sites + site]` and
//     vectorized over contiguous sites (site-lane SIMD: 16 c64 / 8 c128
//     lanes), not thread-per-site;
//   * parity-compressed full checkerboard with folded time `t = 2*t2 +
//     ((x+y+z)&1)^parity`; t2 is the innermost contiguous axis;
//   * kernels split into interior blocks (OpenMP collapse + lane), boundary
//     blocks, periodic faces, and distributed face blocks;
//     `KUPL_BLOCK_DSLASH_MIN_HALF_SITES` (default 32768) gates the block/lane
//     path — changing it changes both performance and which kernel runs, so
//     performance A/Bs must report it;
//   * halo: single-node default is MPI_Win_allocate_shared shared-memory
//     window with publish/consume sequence + double buffering (face only);
//     multi-node falls back to Irecv/Isend + Waitall; split-boundary posts
//     halo before computing the local part (order-overlap, bitwise identical
//     results per the project acceptance rule).
//   * float summation order differs from CUDA/Torch by design; results agree
//     to roundoff (~1e-7 c64 / ~1e-15 c128), never assert bitwise equality.
// `boundary_hop_sign`/`source_at_delta` carry the global phase into multi-rank
// stellar/face terms (see skills/pyqcu-multigrid for the distributed stencil
// phase support).

// Set while a stencil builder is running (debug phase tag).
bool kupl_stencil_build_active = false;
thread_local int kupl_stencil_debug_center = -1;
namespace {

// Bounded spin used by the node-local shared halo.  A mismatch means the
// neighbour is not following the same dslash call sequence, so fail loudly
// instead of hanging the whole job.
inline void shm_halo_spin(const uint64_t *address, uint64_t target,
                          bool at_least, const char *label) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  for (;;) {
    const uint64_t value = __atomic_load_n(address, __ATOMIC_ACQUIRE);
    if (at_least ? (value >= target) : (value == target)) {
      return;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      throw std::runtime_error(
          std::string("KUPL shared halo handshake timeout: ") + label);
    }
  }
}

inline bool use_block_dslash(int64_t half_sites) {
  static const bool allowed =
      std::getenv("KUPL_DISABLE_BLOCK_DSLASH") == nullptr;
  static const int64_t minimum_half_sites = [] {
    const char *text = std::getenv("KUPL_BLOCK_DSLASH_MIN_HALF_SITES");
    if (text == nullptr || *text == '\0') {
      // 32768: the L24 production 8-rank 2x2x2x1 local slab is
      // 12x12x12x64 / 2 = 55296 half-sites.  With the old 65536 floor it
      // fell into the scalar per-site path; the block/lane kernel measured
      // 29.89 -> 26.08 s MG solve wall (-12.8%, 49 cycles, residual
      // 3.969e-10 PASS) on the same fixed inputs.  32-rank t-only volumes
      // (half-sites 13824) stay on the scalar path.
      return int64_t{32768};
    }
    char *end = nullptr;
    const long long value = std::strtoll(text, &end, 10);
    return end != text && *end == '\0' && value >= 0
               ? static_cast<int64_t>(value)
               : int64_t{65536};
  }();
  return allowed && half_sites >= minimum_half_sites;
}

inline bool use_t2_zblock_dslash() {
  static const bool enabled = [] {
    const char *text = std::getenv("KUPL_ENABLE_T2_ZBLOCK_DSLASH");
    return text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0 &&
           std::strcmp(text, "false") != 0 &&
           std::strcmp(text, "no") != 0 &&
           std::strcmp(text, "off") != 0;
  }();
  return enabled;
}

inline bool use_ht2_tboundary_split() {
  static const bool enabled = [] {
    const char *text = std::getenv("KUPL_ENABLE_HT2_TBOUNDARY_SPLIT");
    return text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0 &&
           std::strcmp(text, "false") != 0 &&
           std::strcmp(text, "no") != 0 &&
           std::strcmp(text, "off") != 0;
  }();
  return enabled;
}

// Opt-in cross-site lane kernel for the boundary sites. Disabled by default so
// the scalar boundary path stays byte-for-byte unchanged.
inline bool use_boundary_lanes() {
  static const bool enabled = [] {
    const char *text = std::getenv("KUPL_ENABLE_BOUNDARY_LANES");
    return text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0 &&
           std::strcmp(text, "false") != 0 &&
           std::strcmp(text, "no") != 0 &&
           std::strcmp(text, "off") != 0;
  }();
  return enabled;
}

// Opt-in specialized local_t==2 kernel. Keep it separate from the existing
// boundary-lane path until a full production A/B has passed.
inline bool use_t2_lanes() {
  static const bool enabled = [] {
    const char *text = std::getenv("KUPL_ENABLE_T2_LANES");
    return text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0 &&
           std::strcmp(text, "false") != 0 &&
           std::strcmp(text, "no") != 0 &&
           std::strcmp(text, "off") != 0;
  }();
  return enabled;
}

// Opt-in zero-copy shared-halo pack: pack directly into this rank's shm slot
// after the consume handshake instead of packing into a local buffer first.
inline bool shm_halo_zerocopy_enabled() {
  static const bool enabled = [] {
    const char *text = std::getenv("KUPL_SHM_HALO_ZEROCOPY");
    return text != nullptr && *text != '\0' && std::strcmp(text, "0") != 0 &&
           std::strcmp(text, "false") != 0 &&
           std::strcmp(text, "no") != 0 &&
           std::strcmp(text, "off") != 0;
  }();
  return enabled;
}

template <typename Real, int Direction, int GammaSign>
inline void transform_gamma(const Complex<Real> &v0,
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

// The halo pack needs to know whether the current operator is the daggered one,
// because the receiver's gamma sign (and hence the half-spinor projection the
// sender must transmit) flips for the daggered hop.  post_fermion_halo has no
// distinct signature for the two operators, so bare_dslash/bare_dslash_dagger
// set this per-thread flag before posting.
thread_local bool g_halo_pack_dagger = false;

// Forward projection used by KUPL_HALO_PACK6.  Only the two independent spin
// components of transform_gamma's rank-2 output are kept; the receiver feeds
// them to the same transform_gamma with spins 2/3 zero, which reproduces all
// four output spins exactly (h3/h2 are the known multiples of h0/h1).  `half`
// is laid out as plane = spin * kColor + color, matching the plane-major halo
// buffer.
template <typename Real, int Direction, int GammaSign>
inline void project_half_spinor(const Complex<Real> source[kVector],
                                Complex<Real> half[2 * kColor]) {
  using C = Complex<Real>;
  for (int color = 0; color < kColor; ++color) {
    C h0;
    C h1;
    C h2;
    C h3;
    transform_gamma<Real, Direction, GammaSign>(
        source[0 * kColor + color], source[1 * kColor + color],
        source[2 * kColor + color], source[3 * kColor + color], h0, h1, h2,
        h3);
    half[0 * kColor + color] = h0;
    half[1 * kColor + color] = h1;
  }
}

template <typename Real>
inline void project_half_spinor_dispatch(const Complex<Real> source[kVector],
                                         Complex<Real> half[2 * kColor],
                                         int dim, int gamma_sign) {
  if (dim == 0) {
    if (gamma_sign > 0) {
      project_half_spinor<Real, 0, 1>(source, half);
    } else {
      project_half_spinor<Real, 0, -1>(source, half);
    }
  } else if (dim == 1) {
    if (gamma_sign > 0) {
      project_half_spinor<Real, 1, 1>(source, half);
    } else {
      project_half_spinor<Real, 1, -1>(source, half);
    }
  } else if (dim == 2) {
    if (gamma_sign > 0) {
      project_half_spinor<Real, 2, 1>(source, half);
    } else {
      project_half_spinor<Real, 2, -1>(source, half);
    }
  } else {
    if (gamma_sign > 0) {
      project_half_spinor<Real, 3, 1>(source, half);
    } else {
      project_half_spinor<Real, 3, -1>(source, half);
    }
  }
}

template <typename Real, int Direction, bool Dagger, int GammaSign>
void accumulate_hopping(const VectorView<Real> &source,
                        const GaugeView<Real> &gauge,
                        Complex<Real> result[kVector]) {
  using C = Complex<Real>;
  C transported[kVector];
#define KUPL_ACC(S, R, CO)                                                  \
  {                                                                         \
    const C &e = gauge.data[static_cast<int64_t>(                           \
        Dagger ? (CO) * kColor + (R) : (R) * kColor + (CO)) *               \
        gauge.matrix_stride];                                               \
    const C &v = source[(S) * kColor + (CO)];                               \
    const Real ei = Dagger ? -e.imag() : e.imag();                          \
    r##S##R += e.real() * v.real() - ei * v.imag();                         \
    i##S##R += e.real() * v.imag() + ei * v.real();                         \
  }
  Real r00 = 0, r01 = 0, r02 = 0, r10 = 0, r11 = 0, r12 = 0;
  Real r20 = 0, r21 = 0, r22 = 0, r30 = 0, r31 = 0, r32 = 0;
  Real i00 = 0, i01 = 0, i02 = 0, i10 = 0, i11 = 0, i12 = 0;
  Real i20 = 0, i21 = 0, i22 = 0, i30 = 0, i31 = 0, i32 = 0;
  KUPL_ACC(0, 0, 0) KUPL_ACC(0, 0, 1) KUPL_ACC(0, 0, 2)
  KUPL_ACC(0, 1, 0) KUPL_ACC(0, 1, 1) KUPL_ACC(0, 1, 2)
  KUPL_ACC(0, 2, 0) KUPL_ACC(0, 2, 1) KUPL_ACC(0, 2, 2)
  KUPL_ACC(1, 0, 0) KUPL_ACC(1, 0, 1) KUPL_ACC(1, 0, 2)
  KUPL_ACC(1, 1, 0) KUPL_ACC(1, 1, 1) KUPL_ACC(1, 1, 2)
  KUPL_ACC(1, 2, 0) KUPL_ACC(1, 2, 1) KUPL_ACC(1, 2, 2)
  KUPL_ACC(2, 0, 0) KUPL_ACC(2, 0, 1) KUPL_ACC(2, 0, 2)
  KUPL_ACC(2, 1, 0) KUPL_ACC(2, 1, 1) KUPL_ACC(2, 1, 2)
  KUPL_ACC(2, 2, 0) KUPL_ACC(2, 2, 1) KUPL_ACC(2, 2, 2)
  KUPL_ACC(3, 0, 0) KUPL_ACC(3, 0, 1) KUPL_ACC(3, 0, 2)
  KUPL_ACC(3, 1, 0) KUPL_ACC(3, 1, 1) KUPL_ACC(3, 1, 2)
  KUPL_ACC(3, 2, 0) KUPL_ACC(3, 2, 1) KUPL_ACC(3, 2, 2)
#undef KUPL_ACC
  transported[0] = C(r00, i00);
  transported[1] = C(r01, i01);
  transported[2] = C(r02, i02);
  transported[3] = C(r10, i10);
  transported[4] = C(r11, i11);
  transported[5] = C(r12, i12);
  transported[6] = C(r20, i20);
  transported[7] = C(r21, i21);
  transported[8] = C(r22, i22);
  transported[9] = C(r30, i30);
  transported[10] = C(r31, i31);
  transported[11] = C(r32, i32);

  for (int color = 0; color < kColor; ++color) {
    const C v0 = transported[color];
    const C v1 = transported[kColor + color];
    const C v2 = transported[2 * kColor + color];
    const C v3 = transported[3 * kColor + color];
    C h0;
    C h1;
    C h2;
    C h3;
    transform_gamma<Real, Direction, GammaSign>(
        v0, v1, v2, v3, h0, h1, h2, h3);
    result[color] += h0;
    result[kColor + color] += h1;
    result[2 * kColor + color] += h2;
    result[3 * kColor + color] += h3;
  }
}

template <typename Real, int Direction, bool Dagger, int GammaSign>
void accumulate_hopping_block(const Complex<Real> *source,
                              const Complex<Real> *gauge,
                              int64_t source_stride,
                              int64_t gauge_stride, int lanes,
                              Complex<Real> result[kVector][64 / sizeof(Real)],
                              int dest_offset = 0) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  Real projected0_real[kColor][kSiteLanes];
  Real projected0_imag[kColor][kSiteLanes];
  Real projected1_real[kColor][kSiteLanes];
  Real projected1_imag[kColor][kSiteLanes];
#pragma omp simd
  for (int lane = 0; lane < lanes; ++lane) {
    for (int color = 0; color < kColor; ++color) {
      const C &v0 = source[(0 * kColor + color) * source_stride + lane];
      const C &v1 = source[(1 * kColor + color) * source_stride + lane];
      const C &v2 = source[(2 * kColor + color) * source_stride + lane];
      const C &v3 = source[(3 * kColor + color) * source_stride + lane];
      if constexpr (Direction == 0) {
        projected0_real[color][lane] =
            v0.real() + (GammaSign < 0 ? -v3.imag() : v3.imag());
        projected0_imag[color][lane] =
            v0.imag() + (GammaSign < 0 ? v3.real() : -v3.real());
        projected1_real[color][lane] =
            v1.real() + (GammaSign < 0 ? -v2.imag() : v2.imag());
        projected1_imag[color][lane] =
            v1.imag() + (GammaSign < 0 ? v2.real() : -v2.real());
      } else if constexpr (Direction == 1) {
        projected0_real[color][lane] =
            GammaSign < 0 ? v0.real() - v3.real() : v0.real() + v3.real();
        projected0_imag[color][lane] =
            GammaSign < 0 ? v0.imag() - v3.imag() : v0.imag() + v3.imag();
        projected1_real[color][lane] =
            GammaSign < 0 ? v1.real() + v2.real() : v1.real() - v2.real();
        projected1_imag[color][lane] =
            GammaSign < 0 ? v1.imag() + v2.imag() : v1.imag() - v2.imag();
      } else if constexpr (Direction == 2) {
        projected0_real[color][lane] =
            v0.real() + (GammaSign < 0 ? -v2.imag() : v2.imag());
        projected0_imag[color][lane] =
            v0.imag() + (GammaSign < 0 ? v2.real() : -v2.real());
        projected1_real[color][lane] =
            v1.real() + (GammaSign < 0 ? v3.imag() : -v3.imag());
        projected1_imag[color][lane] =
            v1.imag() + (GammaSign < 0 ? -v3.real() : v3.real());
      } else {
        projected0_real[color][lane] =
            GammaSign < 0 ? v0.real() + v2.real() : v0.real() - v2.real();
        projected0_imag[color][lane] =
            GammaSign < 0 ? v0.imag() + v2.imag() : v0.imag() - v2.imag();
        projected1_real[color][lane] =
            GammaSign < 0 ? v1.real() + v3.real() : v1.real() - v3.real();
        projected1_imag[color][lane] =
            GammaSign < 0 ? v1.imag() + v3.imag() : v1.imag() - v3.imag();
      }
    }
  }

  for (int row = 0; row < kColor; ++row) {
    Real transported0_real[kSiteLanes] = {};
    Real transported0_imag[kSiteLanes] = {};
    Real transported1_real[kSiteLanes] = {};
    Real transported1_imag[kSiteLanes] = {};
#pragma omp simd
    for (int lane = 0; lane < lanes; ++lane) {
      Real sum0_real = 0;
      Real sum0_imag = 0;
      Real sum1_real = 0;
      Real sum1_imag = 0;
      for (int column = 0; column < kColor; ++column) {
        const int entry =
            Dagger ? column * kColor + row : row * kColor + column;
        const C &u = gauge[entry * gauge_stride + lane];
        const Real entry_real = u.real();
        const Real entry_imag = Dagger ? -u.imag() : u.imag();
        const Real p0_real = projected0_real[column][lane];
        const Real p0_imag = projected0_imag[column][lane];
        const Real p1_real = projected1_real[column][lane];
        const Real p1_imag = projected1_imag[column][lane];
        sum0_real += p0_real * entry_real - p0_imag * entry_imag;
        sum0_imag += p0_real * entry_imag + p0_imag * entry_real;
        sum1_real += p1_real * entry_real - p1_imag * entry_imag;
        sum1_imag += p1_real * entry_imag + p1_imag * entry_real;
      }
      transported0_real[lane] = sum0_real;
      transported0_imag[lane] = sum0_imag;
      transported1_real[lane] = sum1_real;
      transported1_imag[lane] = sum1_imag;
    }
#pragma omp simd
    for (int lane = 0; lane < lanes; ++lane) {
      const Real t0_real = transported0_real[lane];
      const Real t0_imag = transported0_imag[lane];
      const Real t1_real = transported1_real[lane];
      const Real t1_imag = transported1_imag[lane];
      const int dest = dest_offset + lane;
      result[0 * kColor + row][dest] += C(t0_real, t0_imag);
      result[1 * kColor + row][dest] += C(t1_real, t1_imag);
      if constexpr (Direction == 0) {
        result[2 * kColor + row][dest] +=
            GammaSign < 0 ? C(t1_imag, -t1_real) : C(-t1_imag, t1_real);
        result[3 * kColor + row][dest] +=
            GammaSign < 0 ? C(t0_imag, -t0_real) : C(-t0_imag, t0_real);
      } else if constexpr (Direction == 1) {
        result[2 * kColor + row][dest] +=
            GammaSign < 0 ? C(t1_real, t1_imag) : C(-t1_real, -t1_imag);
        result[3 * kColor + row][dest] +=
            GammaSign < 0 ? C(-t0_real, -t0_imag) : C(t0_real, t0_imag);
      } else if constexpr (Direction == 2) {
        result[2 * kColor + row][dest] +=
            GammaSign < 0 ? C(t0_imag, -t0_real) : C(-t0_imag, t0_real);
        result[3 * kColor + row][dest] +=
            GammaSign < 0 ? C(-t1_imag, t1_real) : C(t1_imag, -t1_real);
      } else {
        result[2 * kColor + row][dest] +=
            GammaSign < 0 ? C(t0_real, t0_imag) : C(-t0_real, -t0_imag);
        result[3 * kColor + row][dest] +=
            GammaSign < 0 ? C(t1_real, t1_imag) : C(-t1_real, -t1_imag);
      }
    }
  }
}

template <typename Real, int Direction>
void accumulate_direction_block(
    const Complex<Real> *forward_source, const Complex<Real> *forward_gauge,
    const Complex<Real> *backward_source, const Complex<Real> *backward_gauge,
    int64_t source_stride, int64_t gauge_stride, int lanes,
    Complex<Real> result[kVector][64 / sizeof(Real)]) {
  accumulate_hopping_block<Real, Direction, false, 1>(
      forward_source, forward_gauge, source_stride, gauge_stride, lanes,
      result);
  accumulate_hopping_block<Real, Direction, true, -1>(
      backward_source, backward_gauge, source_stride, gauge_stride, lanes,
      result);
}

template <typename Real, int Direction>
void accumulate_direction(const VectorView<Real> &forward_source,
                          const GaugeView<Real> &forward_gauge,
                          const VectorView<Real> &backward_source,
                          const GaugeView<Real> &backward_gauge,
                          Complex<Real> result[kVector]) {
  accumulate_hopping<Real, Direction, false, 1>(forward_source,
                                                forward_gauge, result);
  accumulate_hopping<Real, Direction, true, -1>(backward_source,
                                                backward_gauge, result);
}

template <typename Real, int Direction, bool Adjoint>
void accumulate_site_block_direction(
    const Complex<Real> *local_source, const Complex<Real> *gauge,
    int64_t site, int64_t forward_offset, int64_t backward_offset,
    int target, int source_parity, int64_t half_sites, int lanes,
    Complex<Real> result[kVector][64 / sizeof(Real)]) {
  const int64_t source_stride = half_sites;
  const int64_t gauge_stride = static_cast<int64_t>(kDim) * half_sites;
  const Complex<Real> *forward_source = local_source + site + forward_offset;
  const Complex<Real> *backward_source =
      local_source + site - backward_offset;
  const Complex<Real> *forward_gauge =
      gauge + (static_cast<int64_t>(target) * kColor * kColor * kDim +
               Direction) * half_sites + site;
  const Complex<Real> *backward_gauge =
      gauge + (static_cast<int64_t>(source_parity) * kColor * kColor * kDim +
               Direction) * half_sites + site - backward_offset;
  if constexpr (Adjoint) {
    accumulate_hopping_block<Real, Direction, true, 1>(
        backward_source, backward_gauge, source_stride, gauge_stride, lanes,
        result);
    accumulate_hopping_block<Real, Direction, false, -1>(
        forward_source, forward_gauge, source_stride, gauge_stride, lanes,
        result);
  } else {
    accumulate_hopping_block<Real, Direction, false, 1>(
        forward_source, forward_gauge, source_stride, gauge_stride, lanes,
        result);
    accumulate_hopping_block<Real, Direction, true, -1>(
        backward_source, backward_gauge, source_stride, gauge_stride, lanes,
        result);
  }
}

template <typename Real, int Direction, bool Adjoint>
void accumulate_explicit_direction_block(
    const Complex<Real> *local_source, const Complex<Real> *gauge,
    int64_t site, int64_t forward_site, int64_t backward_site, int target,
    int source_parity, int64_t half_sites, int lanes,
    Complex<Real> result[kVector][64 / sizeof(Real)]) {
  const int64_t source_stride = half_sites;
  const int64_t gauge_stride = static_cast<int64_t>(kDim) * half_sites;
  const Complex<Real> *forward_source = local_source + forward_site;
  const Complex<Real> *backward_source = local_source + backward_site;
  const Complex<Real> *forward_gauge =
      gauge + (static_cast<int64_t>(target) * kColor * kColor * kDim +
               Direction) * half_sites + site;
  const Complex<Real> *backward_gauge =
      gauge + (static_cast<int64_t>(source_parity) * kColor * kColor * kDim +
               Direction) * half_sites + backward_site;
  if constexpr (Adjoint) {
    accumulate_hopping_block<Real, Direction, true, 1>(
        backward_source, backward_gauge, source_stride, gauge_stride, lanes,
        result);
    accumulate_hopping_block<Real, Direction, false, -1>(
        forward_source, forward_gauge, source_stride, gauge_stride, lanes,
        result);
  } else {
    accumulate_hopping_block<Real, Direction, false, 1>(
        forward_source, forward_gauge, source_stride, gauge_stride, lanes,
        result);
    accumulate_hopping_block<Real, Direction, true, -1>(
        backward_source, backward_gauge, source_stride, gauge_stride, lanes,
        result);
  }
}

template <typename Real, bool Adjoint>
void compute_interior_blocks(const Complex<Real> *local_source,
                             Complex<Real> *output,
                             const Complex<Real> *gauge,
                             const std::array<int, kDim> &local, int target) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int x_dim = local[0];
  const int y_dim = local[1];
  const int z_dim = local[2];
  const int ht = local[3] / 2;
  if (x_dim < 3 || y_dim < 3 || z_dim < 3 || ht < 3) {
    return;
  }
  const int64_t half_sites = static_cast<int64_t>(x_dim) * y_dim * z_dim * ht;
  const int64_t x_stride = static_cast<int64_t>(y_dim) * z_dim * ht;
  const int64_t y_stride = static_cast<int64_t>(z_dim) * ht;
  const int source_parity = 1 - target;

#pragma omp parallel for collapse(3) schedule(static)
  for (int x = 1; x < x_dim - 1; ++x) {
    for (int y = 1; y < y_dim - 1; ++y) {
      for (int z = 1; z < z_dim - 1; ++z) {
        for (int t2 = 1; t2 < ht - 1; t2 += kSiteLanes) {
          const int lanes = std::min(kSiteLanes, ht - 1 - t2);
          const int64_t site = ((static_cast<int64_t>(x) * y_dim + y) *
                                    z_dim + z) * ht + t2;
          C result[kVector][kSiteLanes];
          for (int component = 0; component < kVector; ++component) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              result[component][lane] = C(0);
            }
          }
          accumulate_site_block_direction<Real, 0, Adjoint>(
              local_source, gauge, site, x_stride, x_stride, target,
              source_parity, half_sites, lanes, result);
          accumulate_site_block_direction<Real, 1, Adjoint>(
              local_source, gauge, site, y_stride, y_stride, target,
              source_parity, half_sites, lanes, result);
          accumulate_site_block_direction<Real, 2, Adjoint>(
              local_source, gauge, site, ht, ht, target, source_parity,
              half_sites, lanes, result);
          accumulate_site_block_direction<Real, 3, Adjoint>(
              local_source, gauge, site,
              ((x + y + z) & 1) ^ target,
              1 - (((x + y + z) & 1) ^ target), target, source_parity,
              half_sites, lanes, result);
          for (int component = 0; component < kVector; ++component) {
            C *destination = output + static_cast<int64_t>(component) *
                                         half_sites + site;
#pragma omp simd
            for (int lane = 0; lane < lanes; ++lane) {
              destination[lane] = result[component][lane];
            }
          }
        }
      }
    }
  }
}

template <typename Real, bool Adjoint>
void compute_periodic_face_blocks(
    const Complex<Real> *local_source, Complex<Real> *output,
    const Complex<Real> *gauge, const std::array<int, kDim> &local,
    const std::array<int, kDim> &grid, int target) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int x_dim = local[0];
  const int y_dim = local[1];
  const int z_dim = local[2];
  const int ht = local[3] / 2;
  if (x_dim < 3 || y_dim < 3 || z_dim < 3 || ht < 3) {
    return;
  }
  const int64_t half_sites = static_cast<int64_t>(x_dim) * y_dim * z_dim * ht;
  const int source_parity = 1 - target;
  const int64_t x_face_sites = static_cast<int64_t>(y_dim - 2) * (z_dim - 2);
  const int64_t y_face_sites = static_cast<int64_t>(x_dim - 2) * (z_dim - 2);
  const int64_t z_face_sites = static_cast<int64_t>(x_dim - 2) * (y_dim - 2);
  const int64_t face_tasks = 2 * (x_face_sites + y_face_sites + z_face_sites);

  auto decode_task = [&](int64_t task, int64_t &face, int &x, int &y,
                         int &z) {
    int64_t offset = task;
    int64_t face_sites = 2 * x_face_sites;
    face = 0;
    if (offset >= face_sites) {
      offset -= face_sites;
      face = 1;
      face_sites = 2 * y_face_sites;
    }
    if (offset >= face_sites) {
      offset -= face_sites;
      face = 2;
      face_sites = 2 * z_face_sites;
    }
    face_sites /= 2;
    const int side = offset >= face_sites ? 1 : 0;
    offset %= face_sites;
    if (face == 0) {
      x = side ? x_dim - 1 : 0;
      y = 1 + static_cast<int>(offset / (z_dim - 2));
      z = 1 + static_cast<int>(offset % (z_dim - 2));
    } else if (face == 1) {
      y = side ? y_dim - 1 : 0;
      x = 1 + static_cast<int>(offset / (z_dim - 2));
      z = 1 + static_cast<int>(offset % (z_dim - 2));
    } else {
      z = side ? z_dim - 1 : 0;
      x = 1 + static_cast<int>(offset / (y_dim - 2));
      y = 1 + static_cast<int>(offset % (y_dim - 2));
    }
  };

#pragma omp parallel for schedule(static)
  for (int64_t task = 0; task < face_tasks; ++task) {
    int64_t face = 0;
    int x = 0;
    int y = 0;
    int z = 0;
    decode_task(task, face, x, y, z);
    if (grid[face] != 1) {
      continue;
    }
    const int extent = local[face];
    const int coordinate[kDim] = {x, y, z, 0};
    int forward_coordinate[kDim] = {x, y, z, 0};
    int backward_coordinate[kDim] = {x, y, z, 0};
    forward_coordinate[face] =
        (coordinate[face] + 1 + extent) % extent;
    backward_coordinate[face] =
        (coordinate[face] - 1 + extent) % extent;
    const int64_t spatial_site =
        (static_cast<int64_t>(x) * y_dim + y) * z_dim + z;
    const int64_t forward_spatial =
        (static_cast<int64_t>(forward_coordinate[0]) * y_dim +
         forward_coordinate[1]) * z_dim + forward_coordinate[2];
    const int64_t backward_spatial =
        (static_cast<int64_t>(backward_coordinate[0]) * y_dim +
         backward_coordinate[1]) * z_dim + backward_coordinate[2];

    for (int t2 = 1; t2 < ht - 1; t2 += kSiteLanes) {
      const int lanes = std::min(kSiteLanes, ht - 1 - t2);
      const int64_t site = spatial_site * ht + t2;
      const int64_t forward_site = forward_spatial * ht + t2;
      const int64_t backward_site = backward_spatial * ht + t2;
      C result[kVector][kSiteLanes];
      for (int component = 0; component < kVector; ++component) {
#pragma omp simd
        for (int lane = 0; lane < kSiteLanes; ++lane) {
          result[component][lane] = C(0);
        }
      }
      const int64_t offsets[kDim] = {
          static_cast<int64_t>(y_dim) * z_dim * ht,
          static_cast<int64_t>(z_dim) * ht, ht, 1};
      const int64_t forward_time = ((x + y + z) & 1) ^ target;
      const int64_t backward_time = 1 - forward_time;
      auto accumulate = [&](auto direction_constant) {
        constexpr int Direction = decltype(direction_constant)::value;
        if (Direction == face) {
          accumulate_explicit_direction_block<Real, Direction, Adjoint>(
              local_source, gauge, site, forward_site, backward_site, target,
              source_parity, half_sites, lanes, result);
        } else {
          const int64_t forward_offset =
              Direction == 3 ? forward_time : offsets[Direction];
          const int64_t backward_offset =
              Direction == 3 ? backward_time : offsets[Direction];
          accumulate_site_block_direction<Real, Direction, Adjoint>(
              local_source, gauge, site, forward_offset, backward_offset,
              target, source_parity, half_sites, lanes, result);
        }
      };
      accumulate(std::integral_constant<int, 0>{});
      accumulate(std::integral_constant<int, 1>{});
      accumulate(std::integral_constant<int, 2>{});
      accumulate(std::integral_constant<int, 3>{});
      for (int component = 0; component < kVector; ++component) {
        C *destination = output + static_cast<int64_t>(component) *
                                     half_sites + site;
#pragma omp simd
        for (int lane = 0; lane < lanes; ++lane) {
          destination[lane] = result[component][lane];
        }
      }
    }
  }
}

inline bool is_periodic_face_site(const std::array<int, kDim> &local,
                                  const std::array<int, kDim> &grid, int x,
                                  int y, int z, int t2) {
  const bool yz_interior = y > 0 && y < local[1] - 1 && z > 0 &&
                           z < local[2] - 1 && t2 > 0 &&
                           t2 < local[3] / 2 - 1;
  const bool xz_interior = x > 0 && x < local[0] - 1 && z > 0 &&
                           z < local[2] - 1 && t2 > 0 &&
                           t2 < local[3] / 2 - 1;
  const bool xy_interior = x > 0 && x < local[0] - 1 && y > 0 &&
                           y < local[1] - 1 && t2 > 0 &&
                           t2 < local[3] / 2 - 1;
  return (grid[0] == 1 &&
          (x == 0 || x == local[0] - 1) && yz_interior) ||
         (grid[1] == 1 &&
          (y == 0 || y == local[1] - 1) && xz_interior) ||
         (grid[2] == 1 &&
          (z == 0 || z == local[2] - 1) && xy_interior);
}

// Fold the gamma matrix into two spin projections, then apply SU(3) to the two
// projected vectors.  This mirrors the CUDA kernel (wilson_dslash.cu): two
// 3x3 complex multiplies (18 MACs) instead of 12 components times 3 columns
// (36 MACs), followed by the cheap +/-1 / +/-i post-combination that the gamma
// transform reduces to.  The lanes are consecutive boundary sites.
template <typename Real, int Direction, bool Dagger, int GammaSign>
void accumulate_hop_lanes(const Complex<Real> source[kVector][64 / sizeof(Real)],
                          const Complex<Real> gauge[kGauge][64 / sizeof(Real)],
                          Complex<Real> result[kVector][64 / sizeof(Real)]) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  constexpr bool kNegative = GammaSign < 0;

  Real projected0_real[kColor][kSiteLanes];
  Real projected0_imag[kColor][kSiteLanes];
  Real projected1_real[kColor][kSiteLanes];
  Real projected1_imag[kColor][kSiteLanes];
#pragma omp simd
  for (int lane = 0; lane < kSiteLanes; ++lane) {
    for (int color = 0; color < kColor; ++color) {
      const C &v0 = source[0 * kColor + color][lane];
      const C &v1 = source[1 * kColor + color][lane];
      const C &v2 = source[2 * kColor + color][lane];
      const C &v3 = source[3 * kColor + color][lane];
      if constexpr (Direction == 0) {
        projected0_real[color][lane] =
            v0.real() + (kNegative ? -v3.imag() : v3.imag());
        projected0_imag[color][lane] =
            v0.imag() + (kNegative ? v3.real() : -v3.real());
        projected1_real[color][lane] =
            v1.real() + (kNegative ? -v2.imag() : v2.imag());
        projected1_imag[color][lane] =
            v1.imag() + (kNegative ? v2.real() : -v2.real());
      } else if constexpr (Direction == 1) {
        projected0_real[color][lane] =
            kNegative ? v0.real() - v3.real() : v0.real() + v3.real();
        projected0_imag[color][lane] =
            kNegative ? v0.imag() - v3.imag() : v0.imag() + v3.imag();
        projected1_real[color][lane] =
            kNegative ? v1.real() + v2.real() : v1.real() - v2.real();
        projected1_imag[color][lane] =
            kNegative ? v1.imag() + v2.imag() : v1.imag() - v2.imag();
      } else if constexpr (Direction == 2) {
        projected0_real[color][lane] =
            v0.real() + (kNegative ? -v2.imag() : v2.imag());
        projected0_imag[color][lane] =
            v0.imag() + (kNegative ? v2.real() : -v2.real());
        projected1_real[color][lane] =
            v1.real() + (kNegative ? v3.imag() : -v3.imag());
        projected1_imag[color][lane] =
            v1.imag() + (kNegative ? -v3.real() : v3.real());
      } else {
        projected0_real[color][lane] =
            kNegative ? v0.real() + v2.real() : v0.real() - v2.real();
        projected0_imag[color][lane] =
            kNegative ? v0.imag() + v2.imag() : v0.imag() - v2.imag();
        projected1_real[color][lane] =
            kNegative ? v1.real() + v3.real() : v1.real() - v3.real();
        projected1_imag[color][lane] =
            kNegative ? v1.imag() + v3.imag() : v1.imag() - v3.imag();
      }
    }
  }

  for (int row = 0; row < kColor; ++row) {
    Real transported0_real[kSiteLanes] = {};
    Real transported0_imag[kSiteLanes] = {};
    Real transported1_real[kSiteLanes] = {};
    Real transported1_imag[kSiteLanes] = {};
    // Explicit real/imaginary arithmetic so the lane loop vectorises; a
    // std::complex multiply here defeats the OpenMP simd pragma.
#pragma omp simd
    for (int lane = 0; lane < kSiteLanes; ++lane) {
      Real sum0_real = 0;
      Real sum0_imag = 0;
      Real sum1_real = 0;
      Real sum1_imag = 0;
      for (int column = 0; column < kColor; ++column) {
        const int entry =
            Dagger ? column * kColor + row : row * kColor + column;
        const C &u = gauge[entry][lane];
        const Real entry_real = u.real();
        const Real entry_imag = Dagger ? -u.imag() : u.imag();
        const Real p0_real = projected0_real[column][lane];
        const Real p0_imag = projected0_imag[column][lane];
        const Real p1_real = projected1_real[column][lane];
        const Real p1_imag = projected1_imag[column][lane];
        sum0_real += p0_real * entry_real - p0_imag * entry_imag;
        sum0_imag += p0_real * entry_imag + p0_imag * entry_real;
        sum1_real += p1_real * entry_real - p1_imag * entry_imag;
        sum1_imag += p1_real * entry_imag + p1_imag * entry_real;
      }
      transported0_real[lane] = sum0_real;
      transported0_imag[lane] = sum0_imag;
      transported1_real[lane] = sum1_real;
      transported1_imag[lane] = sum1_imag;
    }
#pragma omp simd
    for (int lane = 0; lane < kSiteLanes; ++lane) {
      const Real t0_real = transported0_real[lane];
      const Real t0_imag = transported0_imag[lane];
      const Real t1_real = transported1_real[lane];
      const Real t1_imag = transported1_imag[lane];
      result[0 * kColor + row][lane] += C(t0_real, t0_imag);
      result[1 * kColor + row][lane] += C(t1_real, t1_imag);
      if constexpr (Direction == 0) {
        result[2 * kColor + row][lane] +=
            kNegative ? C(t1_imag, -t1_real) : C(-t1_imag, t1_real);
        result[3 * kColor + row][lane] +=
            kNegative ? C(t0_imag, -t0_real) : C(-t0_imag, t0_real);
      } else if constexpr (Direction == 1) {
        result[2 * kColor + row][lane] +=
            kNegative ? C(t1_real, t1_imag) : C(-t1_real, -t1_imag);
        result[3 * kColor + row][lane] +=
            kNegative ? C(-t0_real, -t0_imag) : C(t0_real, t0_imag);
      } else if constexpr (Direction == 2) {
        result[2 * kColor + row][lane] +=
            kNegative ? C(t0_imag, -t0_real) : C(-t0_imag, t0_real);
        result[3 * kColor + row][lane] +=
            kNegative ? C(-t1_imag, t1_real) : C(t1_imag, -t1_real);
      } else {
        result[2 * kColor + row][lane] +=
            kNegative ? C(t0_real, t0_imag) : C(-t0_real, -t0_imag);
        result[3 * kColor + row][lane] +=
            kNegative ? C(t1_real, t1_imag) : C(-t1_real, -t1_imag);
      }
    }
  }
}

// Lane kernel for the boundary sites.  Every lane resolves its source / gauge
// through the same accessors the scalar site kernel uses, so the parity and
// t2-boundary (including time wrap and remote halo) logic is identical.  The
// sites are grouped in boundary_sites_ order, which is linear ascending; at
// ht == 1 (the production configuration) each group is a run of consecutive
// linear sites.
template <typename Real, bool Dagger, int Part, typename SourceAtDeltaFn,
          typename LocalGaugeFn, typename BackwardGaugeFn>
void compute_dslash_boundary_lanes(
    const int64_t *sites, int64_t count, const LatticeGeometry &geometry,
    bool block_dslash, SourceAtDeltaFn source_at_delta,
    LocalGaugeFn local_gauge, BackwardGaugeFn backward_gauge,
    Complex<Real> *output) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int64_t half_sites = geometry.half_sites;
  const int64_t groups = (count + kSiteLanes - 1) / kSiteLanes;

#pragma omp parallel for schedule(static)
  for (int64_t group = 0; group < groups; ++group) {
    const int64_t base = group * kSiteLanes;
    const int lanes = static_cast<int>(
        std::min<int64_t>(kSiteLanes, count - base));
    C result[kVector][kSiteLanes];
    for (int component = 0; component < kVector; ++component) {
#pragma omp simd
      for (int lane = 0; lane < kSiteLanes; ++lane) {
        result[component][lane] = C(0);
      }
    }

    bool active[kSiteLanes];
    int coordinates[kSiteLanes][kDim];
    for (int lane = 0; lane < lanes; ++lane) {
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      geometry.decode_half(sites[base + lane], x, y, z, t2);
      coordinates[lane][0] = x;
      coordinates[lane][1] = y;
      coordinates[lane][2] = z;
      coordinates[lane][3] = t2;
      active[lane] =
          !(block_dslash && is_periodic_face_site(geometry.local, geometry.grid,
                                                  x, y, z, t2));
    }

    auto run_direction = [&](auto direction_tag) {
      constexpr int Direction = decltype(direction_tag)::value;
      if constexpr ((Part == 1 && Direction == 3) ||
                    (Part == 2 && Direction != 3)) {
        return;
      }
      C forward_source[kVector][kSiteLanes];
      C backward_source[kVector][kSiteLanes];
      C forward_gauge_lanes[kGauge][kSiteLanes];
      C backward_gauge_lanes[kGauge][kSiteLanes];
      // Zero-pad the tail lanes so the fixed-width SIMD loops only ever read
      // initialised data; the tail results are discarded after the scatter.
      for (int component = 0; component < kVector; ++component) {
#pragma omp simd
        for (int lane = 0; lane < kSiteLanes; ++lane) {
          forward_source[component][lane] = C(0);
          backward_source[component][lane] = C(0);
        }
      }
      for (int entry = 0; entry < kGauge; ++entry) {
#pragma omp simd
        for (int lane = 0; lane < kSiteLanes; ++lane) {
          forward_gauge_lanes[entry][lane] = C(0);
          backward_gauge_lanes[entry][lane] = C(0);
        }
      }
      for (int lane = 0; lane < lanes; ++lane) {
        const int x = coordinates[lane][0];
        const int y = coordinates[lane][1];
        const int z = coordinates[lane][2];
        const int t2 = coordinates[lane][3];
        const VectorView<Real> forward = source_at_delta(
            Direction, x, y, z, t2, 1);
        const VectorView<Real> backward = source_at_delta(
            Direction, x, y, z, t2, -1);
        const GaugeView<Real> gauge_forward =
            local_gauge(Direction, x, y, z, t2);
        const GaugeView<Real> gauge_backward =
            backward_gauge(Direction, x, y, z, t2);
        for (int component = 0; component < kVector; ++component) {
          forward_source[component][lane] = forward[component];
          backward_source[component][lane] = backward[component];
        }
        for (int entry = 0; entry < kGauge; ++entry) {
          forward_gauge_lanes[entry][lane] =
              gauge_forward.data[entry * gauge_forward.matrix_stride];
          backward_gauge_lanes[entry][lane] =
              gauge_backward.data[entry * gauge_backward.matrix_stride];
        }
      }
      if constexpr (Dagger) {
        accumulate_hop_lanes<Real, Direction, true, 1>(
            backward_source, backward_gauge_lanes, result);
        accumulate_hop_lanes<Real, Direction, false, -1>(
            forward_source, forward_gauge_lanes, result);
      } else {
        accumulate_hop_lanes<Real, Direction, false, 1>(
            forward_source, forward_gauge_lanes, result);
        accumulate_hop_lanes<Real, Direction, true, -1>(
            backward_source, backward_gauge_lanes, result);
      }
    };
    run_direction(std::integral_constant<int, 0>{});
    run_direction(std::integral_constant<int, 1>{});
    run_direction(std::integral_constant<int, 2>{});
    run_direction(std::integral_constant<int, 3>{});

    for (int lane = 0; lane < lanes; ++lane) {
      if (!active[lane]) {
        continue;
      }
      const int64_t site = sites[base + lane];
      for (int component = 0; component < kVector; ++component) {
        C *destination =
            output + static_cast<int64_t>(component) * half_sites + site;
        if constexpr (Part == 2) {
          destination[0] += result[component][lane];
        } else {
          destination[0] = result[component][lane];
        }
      }
    }
  }
}

} // namespace

template <typename Real>
void LatticeSet<Real>::pack_fermion_face(const Complex<Real> *source,
                                         int parity, int dim, int boundary,
                                         Complex<Real> *buffer,
                                         bool plus_face) {
  const int64_t count = geometry_.half_sites / surface_extent(dim);
  if (!halo_pack6_enabled()) {
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t face_site = 0; face_site < count; ++face_site) {
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      decode_face(face_site, dim, boundary, x, y, z, t2);
      const int64_t target = face_site * kVector;
      const int64_t site = site_linear(x, y, z, t2);
      for (int component = 0; component < kVector; ++component) {
        buffer[target + component] =
            source[static_cast<int64_t>(component) * geometry_.half_sites +
                   site];
      }
    }
    (void)parity;
    return;
  }

  // KUPL_HALO_PACK6.  `plus_face` identifies which face is being packed: the
  // plus buffer feeds the +dim neighbour, which consumes it in its backward
  // hop, and vice versa.  The gamma sign follows the consumer's hop sign and
  // flips for the daggered operator.
  const int receiver_sign = plus_face ? -1 : 1;
  const int gamma_sign = g_halo_pack_dagger ? -receiver_sign : receiver_sign;
  const bool half_face =
      halo_pack6_half_face(dim, geometry_.local[0], geometry_.local[1],
                           geometry_.local[2]);
  const int64_t face_count = half_face ? count / 2 : count;
  // The t face is read only on its even-odd half; because the compact field is
  // already one parity, that half is selected by the (x + y + z) parity.
  const int select_parity = plus_face ? (1 - parity) : parity;
  const int64_t half_sites = geometry_.half_sites;
  const int ly = geometry_.local[1];
  const int lz = geometry_.local[2];
  const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t face_site = 0; face_site < count; ++face_site) {
    int x = 0;
    int y = 0;
    int z = 0;
    int t2 = 0;
    decode_face(face_site, dim, boundary, x, y, z, t2);
    if (half_face && (((x + y + z) & 1) != select_parity)) {
      continue;
    }
    const int64_t rank = half_face ? halo_t_half_rank(x, y, z, select_parity,
                                                      ly, lz)
                                   : face_site;
    const int64_t site = site_linear(x, y, z, t2);
    Complex<Real> vector[kVector];
    for (int component = 0; component < kVector; ++component) {
      vector[component] =
          source[static_cast<int64_t>(component) * half_sites + site];
    }
    Complex<Real> half[2 * kColor];
    project_half_spinor_dispatch<Real>(vector, half, dim, gamma_sign);
    for (int component = 0; component < 2 * kColor; ++component) {
      buffer[static_cast<int64_t>(component) * face_count + rank] =
          half[component];
    }
  }
}

template <typename Real>
int64_t LatticeSet<Real>::halo_face_elements(int dim) const {
  const bool pack6 = halo_pack6_enabled();
  const int64_t face_count =
      pack6 ? halo_pack6_face_count(dim, geometry_.face_sites[dim],
                                    geometry_.local[0], geometry_.local[1],
                                    geometry_.local[2])
            : geometry_.face_sites[dim];
  return pack6 ? 6 * face_count
               : face_count * static_cast<int64_t>(kVector);
}

// Shared slot layout: 8 faces x 2 buffers of publish/consume counters,
// followed by 8 faces x 2 buffers of packed data.
template <typename Real>
uint64_t *LatticeSet<Real>::shm_published(Complex<Real> *base, int face,
                                          int buffer) const {
  return reinterpret_cast<uint64_t *>(base) + face * 2 + buffer;
}

template <typename Real>
uint64_t *LatticeSet<Real>::shm_consumed(Complex<Real> *base, int face,
                                         int buffer) const {
  return reinterpret_cast<uint64_t *>(base) + 16 + face * 2 + buffer;
}

template <typename Real>
Complex<Real> *LatticeSet<Real>::shm_data(Complex<Real> *base, int face,
                                          int buffer) const {
  Complex<Real> *data = reinterpret_cast<Complex<Real> *>(
      reinterpret_cast<uint64_t *>(base) + 32);
  return data + static_cast<int64_t>(face * 2 + buffer) * shm_halo_stride_;
}

template <typename Real>
void LatticeSet<Real>::ensure_shm_halo() {
  // Single-node runs use the shared window by default; an explicit
  // KUPL_SHM_HALO=0/false/no/off restores the MPI exchange.
  const char *flag = std::getenv("KUPL_SHM_HALO");
  const bool disabled =
      flag != nullptr &&
      (*flag == '\0' || std::strcmp(flag, "0") == 0 ||
       std::strcmp(flag, "false") == 0 || std::strcmp(flag, "no") == 0 ||
       std::strcmp(flag, "off") == 0);
  if (disabled || geometry_.size == 1) {
    return;
  }
  MPI_Comm shared = MPI_COMM_NULL;
  MPI_Comm_split_type(geometry_.comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                      &shared);
  int shared_size = 0;
  MPI_Comm_size(shared, &shared_size);
  if (shared_size != geometry_.size) {
    MPI_Comm_free(&shared);
    return;
  }
  int64_t stride = 0;
  for (int dim = 0; dim < kDim; ++dim) {
    if (geometry_.grid[dim] == 1) {
      continue;
    }
    stride = std::max(stride, halo_face_elements(dim));
  }
  if (stride <= 0) {
    MPI_Comm_free(&shared);
    return;
  }
  shm_halo_comm_ = shared;
  shm_halo_stride_ = stride;
  const int64_t slot_bytes =
      32 * static_cast<int64_t>(sizeof(uint64_t)) +
      16 * stride * static_cast<int64_t>(sizeof(Complex<Real>));
  MPI_Win_allocate_shared(static_cast<MPI_Aint>(slot_bytes), 64, MPI_INFO_NULL,
                          shm_halo_comm_, &shm_halo_self_,
                          &shm_halo_window_);
  shm_halo_peer_.assign(static_cast<std::size_t>(geometry_.size), nullptr);
  for (int peer = 0; peer < geometry_.size; ++peer) {
    MPI_Aint size = 0;
    int displacement = 0;
    void *base = nullptr;
    MPI_Win_shared_query(shm_halo_window_, peer, &size, &displacement, &base);
    shm_halo_peer_[static_cast<std::size_t>(peer)] =
        static_cast<Complex<Real> *>(base);
  }
  // Only the counters need zeroing; the data region is published before any
  // reader can observe it, and it is not trivially copyable.
  uint64_t *counters = reinterpret_cast<uint64_t *>(shm_halo_self_);
  for (int index = 0; index < 32; ++index) {
    __atomic_store_n(counters + index, uint64_t{0}, __ATOMIC_RELAXED);
  }
  MPI_Barrier(shm_halo_comm_);
  shm_halo_ = true;
  log("SHM_HALO", "enabled rank=%d ranks=%d stride=%lld slot_bytes=%lld",
      geometry_.rank, geometry_.size, static_cast<long long>(stride),
      static_cast<long long>(slot_bytes));
}

template <typename Real>
void LatticeSet<Real>::wait_fermion_halo() {
  if (shm_halo_pending_) {
    const std::size_t element_bytes = sizeof(Complex<Real>);
    for (int dim = 0; dim < kDim; ++dim) {
      if (geometry_.grid[dim] == 1) {
        continue;
      }
      const std::size_t bytes =
          static_cast<std::size_t>(halo_face_elements(dim)) * element_bytes;
      for (int side_index = 0; side_index < 2; ++side_index) {
        const int side = side_index == 0 ? -1 : 1;
        const int my_face = face_offset(dim, side);
        const int peer_face = face_offset(dim, -side);
        const int peer = side < 0 ? geometry_.neighbor_minus[dim]
                                  : geometry_.neighbor_plus[dim];
        Complex<Real> *base = shm_halo_peer_[static_cast<std::size_t>(peer)];
        const uint64_t seq = ++shm_recv_seq_[my_face];
        const int buffer = static_cast<int>(seq & 1);
        uint64_t *published = shm_published(base, peer_face, buffer);
        const auto sync_start = std::chrono::steady_clock::now();
        shm_halo_spin(published, seq, false, "publish");
        prof_opt_halo_sync_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          sync_start)
                .count();
        const auto copy_start = std::chrono::steady_clock::now();
        std::memcpy(fermion_recv_[my_face].data(),
                    shm_data(base, peer_face, buffer), bytes);
        prof_opt_halo_copy_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          copy_start)
                .count();
        __atomic_store_n(shm_consumed(base, peer_face, buffer), seq,
                         __ATOMIC_RELEASE);
      }
    }
    shm_halo_pending_ = false;
    return;
  }
  if (!fermion_requests_.empty()) {
    MPI_Waitall(static_cast<int>(fermion_requests_.size()),
                fermion_requests_.data(), MPI_STATUSES_IGNORE);
    fermion_requests_.clear();
  }
}

template <typename Real>
void LatticeSet<Real>::post_fermion_halo(const Complex<Real> *source,
                                         int parity) {
  fermion_requests_.clear();
  fermion_requests_.reserve(16);
  if (shm_halo_) {
    const bool zerocopy = shm_halo_zerocopy_enabled();
    for (int dim = 0; dim < kDim; ++dim) {
      if (geometry_.grid[dim] == 1) {
        continue;
      }
      auto &send_minus = fermion_send_[face_offset(dim, -1)];
      auto &send_plus = fermion_send_[face_offset(dim, 1)];
      const bool dedup_pack =
          !halo_pack6_enabled() && halo_dedup_pack_enabled() &&
          geometry_.last_half_coordinate(dim) == 0;
      if (!zerocopy) {
        pack_fermion_face(source, parity, dim, 0, send_minus.data(), false);
        if (!dedup_pack) {
          pack_fermion_face(source, parity, dim,
                            geometry_.last_half_coordinate(dim),
                            send_plus.data(), true);
        }
      }
      const std::size_t bytes =
          static_cast<std::size_t>(halo_face_elements(dim)) *
          sizeof(Complex<Real>);
      for (int side_index = 0; side_index < 2; ++side_index) {
        const int side = side_index == 0 ? -1 : 1;
        const int face = face_offset(dim, side);
        const uint64_t seq = ++shm_send_seq_[face];
        const int buffer = static_cast<int>(seq & 1);
        const auto sync_start = std::chrono::steady_clock::now();
        if (seq > 2) {
          const uint64_t need = seq - 2;
          shm_halo_spin(shm_consumed(shm_halo_self_, face, buffer), need,
                        true, "consume");
        }
        prof_opt_halo_sync_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          sync_start)
                .count();
        Complex<Real> *slot = shm_data(shm_halo_self_, face, buffer);
        if (zerocopy) {
          if (side < 0) {
            const auto pack_start = std::chrono::steady_clock::now();
            pack_fermion_face(source, parity, dim, 0, slot, false);
            prof_opt_halo_pack_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              pack_start)
                    .count();
          } else if (dedup_pack) {
            const int minus_face = face_offset(dim, -1);
            const int minus_buffer =
                static_cast<int>(shm_send_seq_[minus_face] & 1);
            const auto copy_start = std::chrono::steady_clock::now();
            std::memcpy(slot,
                        shm_data(shm_halo_self_, minus_face, minus_buffer),
                        bytes);
            prof_opt_halo_copy_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              copy_start)
                    .count();
          } else {
            const auto pack_start = std::chrono::steady_clock::now();
            pack_fermion_face(source, parity, dim,
                              geometry_.last_half_coordinate(dim), slot, true);
            prof_opt_halo_pack_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              pack_start)
                    .count();
          }
        } else {
          const Complex<Real> *source_buffer =
              (side < 0 || dedup_pack) ? send_minus.data() : send_plus.data();
          const auto copy_start = std::chrono::steady_clock::now();
          std::memcpy(slot, source_buffer, bytes);
          prof_opt_halo_copy_seconds_ +=
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            copy_start)
                  .count();
        }
        __atomic_store_n(shm_published(shm_halo_self_, face, buffer), seq,
                         __ATOMIC_RELEASE);
      }
    }
    shm_halo_pending_ = true;
    return;
  }
  for (int dim = 0; dim < kDim; ++dim) {
    if (geometry_.grid[dim] == 1) {
      continue;
    }
    auto &send_minus = fermion_send_[face_offset(dim, -1)];
    auto &send_plus = fermion_send_[face_offset(dim, 1)];
    auto &recv_minus = fermion_recv_[face_offset(dim, -1)];
    auto &recv_plus = fermion_recv_[face_offset(dim, 1)];
    const bool pack6 = halo_pack6_enabled();
    const int64_t face_count =
        pack6 ? halo_pack6_face_count(
                    dim, geometry_.face_sites[dim], geometry_.local[0],
                    geometry_.local[1], geometry_.local[2])
              : geometry_.face_sites[dim];
    const std::size_t wire_components =
        pack6 ? static_cast<std::size_t>(6 * face_count)
              : static_cast<std::size_t>(face_count * kVector);
    const int wire_bytes =
        static_cast<int>(wire_components * sizeof(Complex<Real>));
    // ht == 1 makes the two t faces byte-identical (both are t2 == 0).  A full
    // 12-component pack may then be shared by both Isend calls.  PACK6 cannot
    // share: the two neighbours consume opposite gamma projections.
    const bool dedup_pack =
        !pack6 && halo_dedup_pack_enabled() &&
        geometry_.last_half_coordinate(dim) == 0;
    pack_fermion_face(source, parity, dim, 0, send_minus.data(), false);
    if (!dedup_pack) {
      pack_fermion_face(source, parity, dim,
                        geometry_.last_half_coordinate(dim),
                        send_plus.data(), true);
    }
    const Complex<Real> *plus_source =
        dedup_pack ? send_minus.data() : send_plus.data();
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Irecv(recv_plus.data(), wire_bytes, MPI_BYTE,
              geometry_.neighbor_plus[dim], fermion_face_tag(dim, -1),
              geometry_.comm, &request);
    fermion_requests_.push_back(request);
    MPI_Irecv(recv_minus.data(), wire_bytes, MPI_BYTE,
              geometry_.neighbor_minus[dim], fermion_face_tag(dim, 1),
              geometry_.comm, &request);
    fermion_requests_.push_back(request);
    MPI_Isend(plus_source, wire_bytes, MPI_BYTE,
              geometry_.neighbor_plus[dim], fermion_face_tag(dim, 1),
              geometry_.comm, &request);
    fermion_requests_.push_back(request);
    MPI_Isend(send_minus.data(), wire_bytes, MPI_BYTE,
              geometry_.neighbor_minus[dim], fermion_face_tag(dim, -1),
              geometry_.comm, &request);
    fermion_requests_.push_back(request);
  }
}

// Sign that multiplies a hop of `sign` along `dim` when that hop wraps the
// *global* periodic boundary.  A hop that leaves the local extent only wraps
// the global boundary when this rank already sits on the global edge in that
// direction; with grid[dim] == 1 every local wrap is a global wrap.
inline int boundary_hop_sign(const LatticeGeometry &geometry, int dim,
                            int sign) {
  const int last = geometry.grid[dim] - 1;
  const bool at_global_edge =
      geometry.grid[dim] == 1 ||
      (sign > 0 ? geometry.coord[dim] == last : geometry.coord[dim] == 0);
  return at_global_edge ? geometry.phase_sign(dim) : 1;
}

template <typename Real>
VectorView<Real> LatticeSet<Real>::source_at_delta(
    const Complex<Real> *local_source, int x, int y, int z, int t2, int dim,
    int sign, int target) const {
  int coordinate[kDim] = {x, y, z, t2};
  bool remote = false;
  int hop_sign = 1;
  // With explicit hop-sign positions the phase follows the tagged site
  // instead of the geometry edge: a cyclic overlap patch can hold the twisted
  // global boundary in its interior, where its own wrap is untwisted and the
  // twisted hop does not wrap at all, so the sign is keyed on the site rather
  // than on the wrap.
  if (geometry_.hop_position_active) {
    const int site_coordinate =
        dim == 3 ? geometry_.time_for_parity(x, y, z, t2, target)
                 : coordinate[dim];
    if (site_coordinate == geometry_.hop_position[sign > 0 ? 1 : 0][dim]) {
      hop_sign = geometry_.phase_sign(dim);
    }
  }
  if (dim == 3) {
    const int target_time =
        geometry_.time_for_parity(x, y, z, t2, target);
    int moved_time = target_time + sign;
    if (moved_time < 0 || moved_time >= geometry_.local[3]) {
      if (!geometry_.hop_position_active) {
        hop_sign = boundary_hop_sign(geometry_, 3, sign);
      }
      if (geometry_.grid[3] == 1) {
        moved_time =
            moved_time < 0 ? geometry_.local[3] - 1 : 0;
      } else {
        remote = true;
      }
    }
    if (!remote) {
      coordinate[3] = moved_time / 2;
    }
  } else {
    coordinate[dim] += sign;
    if (coordinate[dim] < 0 ||
        coordinate[dim] >= geometry_.local[dim]) {
      if (!geometry_.hop_position_active) {
        hop_sign = boundary_hop_sign(geometry_, dim, sign);
      }
      if (geometry_.grid[dim] == 1) {
        coordinate[dim] =
            coordinate[dim] < 0 ? geometry_.local[dim] - 1 : 0;
      } else {
        remote = true;
      }
    }
  }
  if (!remote) {
    VectorView<Real> view = compact_view(
        local_source,
        site_linear(coordinate[0], coordinate[1], coordinate[2],
                    coordinate[3]));
    view.sign = hop_sign;
    return view;
  }
  const auto &halo = fermion_recv_[face_offset(dim, sign)];
  if (halo_pack6_enabled()) {
    const bool half_face =
        halo_pack6_half_face(dim, geometry_.local[0], geometry_.local[1],
                             geometry_.local[2]);
    // A +sign hop off the high t face reaches the upper neighbour's backward
    // hop, which reads the (x + y + z) == 1 - target half; a -sign hop off the
    // low face reaches the lower neighbour's forward hop (== target half).
    const int read_parity = sign > 0 ? (1 - target) : target;
    const int64_t face_count =
        halo_pack6_face_count(dim, geometry_.face_sites[dim],
                              geometry_.local[0], geometry_.local[1],
                              geometry_.local[2]);
    const int64_t rank =
        half_face ? halo_t_half_rank(x, y, z, read_parity,
                                     geometry_.local[1], geometry_.local[2])
                  : geometry_.face_index(dim, x, y, z, t2);
    return {halo.data() + rank, face_count, hop_sign};
  }
  const int64_t index = geometry_.face_index(dim, x, y, z, t2);
  VectorView<Real> view = halo_view(halo, index);
  view.sign = hop_sign;
  return view;
}

// Distributed face-interior sites: exactly one spatial coordinate lies on a
// rank face whose process-grid extent is > 1, the other two spatial
// coordinates and the compact time coordinate are interior.  This is the set
// accelerated by compute_distributed_face_blocks; edges/corners/t faces stay
// on the generic boundary kernel.
inline bool is_distributed_face_interior(const std::array<int, kDim> &local,
                                         const std::array<int, kDim> &grid,
                                         int x, int y, int z, int t2) {
  const int ht = local[3] / 2;
  if (t2 <= 0 || t2 >= ht - 1) {
    return false;
  }
  const int coord[3] = {x, y, z};
  int boundary_dim = -1;
  int boundary_count = 0;
  for (int d = 0; d < 3; ++d) {
    if (coord[d] == 0 || coord[d] == local[d] - 1) {
      ++boundary_count;
      boundary_dim = d;
    }
  }
  return boundary_count == 1 && grid[boundary_dim] > 1;
}

// Block/lane kernel for the distributed spatial faces (grid[face] > 1).
// Every site in the face interior has seven local hops (the three tangential
// spatial directions including t, plus the inward face hop) evaluated with
// direct contiguous-t2 lane pointers exactly like compute_periodic_face_blocks;
// only the single outward face hop stages source/gauge through the lane
// accessors (halo view / accessor semantics identical to the scalar boundary
// kernel).  Requires spatial_phase_trivial and !hop_position_active; callers
// guard those conditions and keep edges/corners/t faces on the scalar path.
template <typename Real>
template <bool Adjoint>
void LatticeSet<Real>::compute_distributed_face_blocks(
    const Complex<Real> *local_source, Complex<Real> *output, int target) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int x_dim = geometry_.local[0];
  const int y_dim = geometry_.local[1];
  const int z_dim = geometry_.local[2];
  const int ht = geometry_.local[3] / 2;
  if (x_dim < 3 || y_dim < 3 || z_dim < 3 || ht < 3) {
    return;
  }
  const int64_t half_sites = geometry_.half_sites;
  const int source_parity = 1 - target;
  const C *gauge = gauge_halo_.source;
  const int64_t gauge_stride = static_cast<int64_t>(kDim) * half_sites;
  const int64_t x_stride = static_cast<int64_t>(y_dim) * z_dim * ht;
  const int64_t y_stride = static_cast<int64_t>(z_dim) * ht;
  const int64_t z_stride = ht;

  for (int face = 0; face < 3; ++face) {
    if (geometry_.grid[face] <= 1) {
      continue;
    }
    const int n1 = (face == 0) ? (y_dim - 2)
                               : (face == 1 ? (x_dim - 2) : (x_dim - 2));
    const int n2 = (face == 0) ? (z_dim - 2)
                               : (face == 1 ? (z_dim - 2) : (y_dim - 2));
    if (n1 <= 0 || n2 <= 0) {
      continue;
    }
    const int64_t per_side = static_cast<int64_t>(n1) * n2;
    const int64_t tasks = 2 * per_side;
#pragma omp parallel for schedule(static)
    for (int64_t task = 0; task < tasks; ++task) {
      const int side = static_cast<int>(task >= per_side ? 1 : 0);
      const int64_t rem0 = task - (side ? per_side : 0);
      const int u = static_cast<int>(rem0 / n2);
      const int v = static_cast<int>(rem0 % n2);
      int x = 0;
      int y = 0;
      int z = 0;
      if (face == 0) {
        x = side ? x_dim - 1 : 0;
        y = 1 + u;
        z = 1 + v;
      } else if (face == 1) {
        x = 1 + u;
        y = side ? y_dim - 1 : 0;
        z = 1 + v;
      } else {
        x = 1 + u;
        y = 1 + v;
        z = side ? z_dim - 1 : 0;
      }
      const int64_t spatial = (static_cast<int64_t>(x) * y_dim + y) * z_dim + z;

      for (int t2 = 1; t2 < ht - 1; t2 += kSiteLanes) {
        const int lanes = std::min(kSiteLanes, ht - 1 - t2);
        const int64_t site = spatial * ht + t2;
        C result[kVector][kSiteLanes];
        for (int component = 0; component < kVector; ++component) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            result[component][lane] = C(0);
          }
        }
        auto add_local_pair = [&](auto direction_constant, int64_t forward_offset,
                                  int64_t backward_offset) {
          constexpr int Direction = decltype(direction_constant)::value;
          accumulate_site_block_direction<Real, Direction, Adjoint>(
              local_source, gauge, site, forward_offset, backward_offset,
              target, source_parity, half_sites, lanes, result);
        };
        auto add_local_forward = [&](auto direction_constant,
                                     int64_t forward_offset) {
          constexpr int Direction = decltype(direction_constant)::value;
          const C *src = local_source + site + forward_offset;
          const C *g = gauge +
              (static_cast<int64_t>(target) * kColor * kColor * kDim +
               Direction) * half_sites + site;
          if constexpr (Adjoint) {
            accumulate_hopping_block<Real, Direction, false, -1>(
                src, g, half_sites, gauge_stride, lanes, result);
          } else {
            accumulate_hopping_block<Real, Direction, false, 1>(
                src, g, half_sites, gauge_stride, lanes, result);
          }
        };
        auto add_local_backward = [&](auto direction_constant,
                                      int64_t backward_offset) {
          constexpr int Direction = decltype(direction_constant)::value;
          const C *src = local_source + site - backward_offset;
          const C *g = gauge +
              (static_cast<int64_t>(source_parity) * kColor * kColor * kDim +
               Direction) * half_sites + site - backward_offset;
          if constexpr (Adjoint) {
            accumulate_hopping_block<Real, Direction, true, 1>(
                src, g, half_sites, gauge_stride, lanes, result);
          } else {
            accumulate_hopping_block<Real, Direction, true, -1>(
                src, g, half_sites, gauge_stride, lanes, result);
          }
        };
        auto add_remote_forward = [&](auto direction_constant) {
          constexpr int Direction = decltype(direction_constant)::value;
          C src_lanes[kVector][kSiteLanes];
          C gauge_lanes[kGauge][kSiteLanes];
          for (int component = 0; component < kVector; ++component) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              src_lanes[component][lane] = C(0);
            }
          }
          for (int entry = 0; entry < kGauge; ++entry) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              gauge_lanes[entry][lane] = C(0);
            }
          }
          for (int lane = 0; lane < lanes; ++lane) {
            const int lt2 = t2 + lane;
            const VectorView<Real> view =
                source_at_delta(local_source, x, y, z, lt2, face, 1, target);
            const GaugeView<Real> gv =
                local_gauge(target, face, x, y, z, lt2);
            for (int component = 0; component < kVector; ++component) {
              src_lanes[component][lane] = view[component];
            }
            for (int entry = 0; entry < kGauge; ++entry) {
              gauge_lanes[entry][lane] =
                  gv.data[static_cast<int64_t>(entry) * gv.matrix_stride];
            }
          }
          if constexpr (Adjoint) {
            accumulate_hop_lanes<Real, Direction, false, -1>(
                src_lanes, gauge_lanes, result);
          } else {
            accumulate_hop_lanes<Real, Direction, false, 1>(
                src_lanes, gauge_lanes, result);
          }
        };
        auto add_remote_backward = [&](auto direction_constant) {
          constexpr int Direction = decltype(direction_constant)::value;
          C src_lanes[kVector][kSiteLanes];
          C gauge_lanes[kGauge][kSiteLanes];
          for (int component = 0; component < kVector; ++component) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              src_lanes[component][lane] = C(0);
            }
          }
          for (int entry = 0; entry < kGauge; ++entry) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              gauge_lanes[entry][lane] = C(0);
            }
          }
          for (int lane = 0; lane < lanes; ++lane) {
            const int lt2 = t2 + lane;
            const VectorView<Real> view =
                source_at_delta(local_source, x, y, z, lt2, face, -1, target);
            const GaugeView<Real> gv =
                backward_gauge(x, y, z, lt2, face, target);
            for (int component = 0; component < kVector; ++component) {
              src_lanes[component][lane] = view[component];
            }
            for (int entry = 0; entry < kGauge; ++entry) {
              gauge_lanes[entry][lane] =
                  gv.data[static_cast<int64_t>(entry) * gv.matrix_stride];
            }
          }
          if constexpr (Adjoint) {
            accumulate_hop_lanes<Real, Direction, true, 1>(
                src_lanes, gauge_lanes, result);
          } else {
            accumulate_hop_lanes<Real, Direction, true, -1>(
                src_lanes, gauge_lanes, result);
          }
        };

        const int64_t forward_time = ((x + y + z) & 1) ^ target;
        const int64_t backward_time = 1 - forward_time;
        auto add_spatial_and_tangent = [&](int skip_face) {
          const auto add_other_spatial = [&](auto dir0, auto dir1,
                                             int64_t off0, int64_t off1) {
            constexpr int D0 = decltype(dir0)::value;
            constexpr int D1 = decltype(dir1)::value;
            if (D0 != skip_face) {
              add_local_pair(dir0, off0, off0);
            }
            if (D1 != skip_face) {
              add_local_pair(dir1, off1, off1);
            }
          };
          if (skip_face == 0) {
            add_other_spatial(std::integral_constant<int, 1>{},
                              std::integral_constant<int, 2>{}, y_stride,
                              z_stride);
          } else if (skip_face == 1) {
            add_other_spatial(std::integral_constant<int, 0>{},
                              std::integral_constant<int, 2>{}, x_stride,
                              z_stride);
          } else {
            add_other_spatial(std::integral_constant<int, 0>{},
                              std::integral_constant<int, 1>{}, x_stride,
                              y_stride);
          }
          add_local_pair(std::integral_constant<int, 3>{}, forward_time,
                         backward_time);
        };

        if (face == 0) {
          if (side == 0) {
            add_local_forward(std::integral_constant<int, 0>{}, x_stride);
            add_remote_backward(std::integral_constant<int, 0>{});
          } else {
            add_local_backward(std::integral_constant<int, 0>{}, x_stride);
            add_remote_forward(std::integral_constant<int, 0>{});
          }
        } else if (face == 1) {
          if (side == 0) {
            add_local_forward(std::integral_constant<int, 1>{}, y_stride);
            add_remote_backward(std::integral_constant<int, 1>{});
          } else {
            add_local_backward(std::integral_constant<int, 1>{}, y_stride);
            add_remote_forward(std::integral_constant<int, 1>{});
          }
        } else {
          if (side == 0) {
            add_local_forward(std::integral_constant<int, 2>{}, z_stride);
            add_remote_backward(std::integral_constant<int, 2>{});
          } else {
            add_local_backward(std::integral_constant<int, 2>{}, z_stride);
            add_remote_forward(std::integral_constant<int, 2>{});
          }
        }
        add_spatial_and_tangent(face);
        for (int component = 0; component < kVector; ++component) {
          C *destination =
              output + static_cast<int64_t>(component) * half_sites + site;
#pragma omp simd
          for (int lane = 0; lane < lanes; ++lane) {
            destination[lane] = result[component][lane];
          }
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_interior(const Complex<Real> *source,
                                               Complex<Real> *output,
                                               int target) {
  const bool block_dslash =
      use_block_dslash(geometry_.half_sites) &&
      geometry_.spatial_phase_trivial();
  if (!block_dslash) {
    const int64_t count = geometry_.half_sites;
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t linear = 0; linear < count; ++linear) {
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      geometry_.decode_half(linear, x, y, z, t2);
      if (x == 0 || y == 0 || z == 0 || t2 == 0 ||
          x == geometry_.local[0] - 1 || y == geometry_.local[1] - 1 ||
          z == geometry_.local[2] - 1 ||
          t2 == geometry_.local[3] / 2 - 1) {
        continue;
      }
      compute_dslash_site(source, output, x, y, z, t2, target);
    }
    return;
  }
  compute_interior_blocks<Real, false>(
      source, output, gauge_halo_.source, geometry_.local, target);
  compute_periodic_face_blocks<Real, false>(
      source, output, gauge_halo_.source, geometry_.local, geometry_.grid,
      target);
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_boundary(
    const Complex<Real> *local_source, Complex<Real> *output, int target) {
  const int64_t count = static_cast<int64_t>(boundary_sites_.size());
  const int64_t chunk = omp_chunk<Real>(count);
  const bool block_dslash =
      use_block_dslash(geometry_.half_sites) &&
      geometry_.spatial_phase_trivial();
  const bool distributed_face_blocks =
      block_dslash && !geometry_.hop_position_active &&
      !use_boundary_lanes();
  if (distributed_face_blocks) {
    compute_distributed_face_blocks<false>(local_source, output, target);
  }
  if (use_boundary_lanes()) {
    auto source_fn = [&](int direction, int x, int y, int z, int t2,
                         int sign) {
      return source_at_delta(local_source, x, y, z, t2, direction, sign,
                             target);
    };
    auto gauge_fn = [&](int direction, int x, int y, int z, int t2) {
      return local_gauge(target, direction, x, y, z, t2);
    };
    auto backward_gauge_fn = [&](int direction, int x, int y, int z,
                                 int t2) {
      return backward_gauge(x, y, z, t2, direction, target);
    };
    compute_dslash_boundary_lanes<Real, false, 0>(
        boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
        gauge_fn, backward_gauge_fn, output);
    return;
  }
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    const int64_t linear = boundary_sites_[static_cast<std::size_t>(index)];
    int x = 0;
    int y = 0;
    int z = 0;
    int t2 = 0;
    geometry_.decode_half(linear, x, y, z, t2);
    if (block_dslash &&
        is_periodic_face_site(geometry_.local, geometry_.grid, x, y, z,
                              t2)) {
      continue;
    }
    if (distributed_face_blocks &&
        is_distributed_face_interior(geometry_.local, geometry_.grid, x, y, z,
                                     t2)) {
      continue;
    }
    compute_dslash_site(local_source, output, x, y, z, t2, target);
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_boundary_part(
    const Complex<Real> *local_source, Complex<Real> *output, int target,
    int part) {
  const int64_t count = static_cast<int64_t>(boundary_sites_.size());
  const int64_t chunk = omp_chunk<Real>(count);
  const bool block_dslash =
      use_block_dslash(geometry_.half_sites) &&
      geometry_.spatial_phase_trivial();
  if (use_t2_lanes() && use_boundary_lanes() && t_local_part1_enabled() &&
      geometry_.boundary_phase_trivial() && geometry_.local[3] == 2 &&
      geometry_.grid[0] == 1 && geometry_.grid[1] == 1 &&
      geometry_.grid[2] == 1) {
    compute_dslash_t2_lanes(local_source, output, target, part);
    return;
  }
  if (use_boundary_lanes()) {
    auto source_fn = [&](int direction, int x, int y, int z, int t2,
                         int sign) {
      return source_at_delta(local_source, x, y, z, t2, direction, sign,
                             target);
    };
    auto gauge_fn = [&](int direction, int x, int y, int z, int t2) {
      return local_gauge(target, direction, x, y, z, t2);
    };
    auto backward_gauge_fn = [&](int direction, int x, int y, int z,
                                 int t2) {
      return backward_gauge(x, y, z, t2, direction, target);
    };
    if (part == 2) {
      compute_dslash_boundary_lanes<Real, false, 2>(
          boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
          gauge_fn, backward_gauge_fn, output);
    } else if (part == 1) {
      compute_dslash_boundary_lanes<Real, false, 1>(
          boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
          gauge_fn, backward_gauge_fn, output);
    } else {
      compute_dslash_boundary_lanes<Real, false, 0>(
          boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
          gauge_fn, backward_gauge_fn, output);
    }
    return;
  }
  // KUPL_T_LOCAL_IN_PART1: with local_t == 2 exactly one t hop per site stays
  // on-rank.  part 1 computes directions 0..2 plus that local t hop, so part 2
  // only has to add the remote t hop after the halo wait.  The scalar
  // site-kernel boundary path (block dslash disables the split) keeps the same
  // per-direction accumulation order; only the association of the t pair moves.
  const bool t_split = t_local_part1_enabled() &&
                       geometry_.local[3] == 2 && !block_dslash &&
                       (part == 1 || part == 2);
  auto compute_t_split = [&](int x, int y, int z, int t2) {
    using C = Complex<Real>;
    const int64_t site = site_linear(x, y, z, t2);
    const int target_time =
        geometry_.time_for_parity(x, y, z, t2, target);
    C result[kVector];
    std::fill(std::begin(result), std::end(result), C(0));
    if (part == 1) {
      accumulate_direction<Real, 0>(
          source_at_delta(local_source, x, y, z, t2, 0, 1, target),
          local_gauge(target, 0, x, y, z, t2),
          source_at_delta(local_source, x, y, z, t2, 0, -1, target),
          backward_gauge(x, y, z, t2, 0, target), result);
      accumulate_direction<Real, 1>(
          source_at_delta(local_source, x, y, z, t2, 1, 1, target),
          local_gauge(target, 1, x, y, z, t2),
          source_at_delta(local_source, x, y, z, t2, 1, -1, target),
          backward_gauge(x, y, z, t2, 1, target), result);
      accumulate_direction<Real, 2>(
          source_at_delta(local_source, x, y, z, t2, 2, 1, target),
          local_gauge(target, 2, x, y, z, t2),
          source_at_delta(local_source, x, y, z, t2, 2, -1, target),
          backward_gauge(x, y, z, t2, 2, target), result);
      if (target_time == 0) {
        accumulate_hopping<Real, 3, false, 1>(
            source_at_delta(local_source, x, y, z, t2, 3, 1, target),
            local_gauge(target, 3, x, y, z, t2), result);
      } else {
        accumulate_hopping<Real, 3, true, -1>(
            source_at_delta(local_source, x, y, z, t2, 3, -1, target),
            backward_gauge(x, y, z, t2, 3, target), result);
      }
      scatter_vector(result, output, site);
    } else {
      if (target_time == 0) {
        accumulate_hopping<Real, 3, true, -1>(
            source_at_delta(local_source, x, y, z, t2, 3, -1, target),
            backward_gauge(x, y, z, t2, 3, target), result);
      } else {
        accumulate_hopping<Real, 3, false, 1>(
            source_at_delta(local_source, x, y, z, t2, 3, 1, target),
            local_gauge(target, 3, x, y, z, t2), result);
      }
      C existing[kVector];
      gather_vector(compact_view(output, site), existing);
      for (int i = 0; i < kVector; ++i) {
        existing[i] += result[i];
      }
      scatter_vector(existing, output, site);
    }
  };
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    const int64_t linear = boundary_sites_[static_cast<std::size_t>(index)];
    int x = 0;
    int y = 0;
    int z = 0;
    int t2 = 0;
    geometry_.decode_half(linear, x, y, z, t2);
    if (block_dslash &&
        is_periodic_face_site(geometry_.local, geometry_.grid, x, y, z,
                              t2)) {
      continue;
    }
    if (t_split) {
      compute_t_split(x, y, z, t2);
    } else {
      compute_dslash_site(local_source, output, x, y, z, t2, target, part);
    }
  }
}

// Specialized t-only kernel for the production geometry grid=(1,1,1,N) and
// local_t=2.  It keeps the four spin projections folded through the SU(3)
// multiply and resolves the t axis without the generic coordinate/gauge
// accessors used by the scalar fallback.
template <typename Real>
void LatticeSet<Real>::compute_dslash_t2_lanes(
    const Complex<Real> *local_source, Complex<Real> *output, int target,
    int part, bool dagger, bool accumulate, Real scale) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int x_dim = geometry_.local[0];
  const int y_dim = geometry_.local[1];
  const int z_dim = geometry_.local[2];
  const int64_t half_sites = geometry_.half_sites;
  const int source_parity = 1 - target;
  const bool pack6 = halo_pack6_enabled();
  const bool half_face =
      halo_pack6_half_face(3, x_dim, y_dim, z_dim);
  const int64_t face_count = halo_pack6_face_count(
      3, geometry_.face_sites[3], x_dim, y_dim, z_dim);
  const auto &forward_halo = fermion_recv_[face_offset(3, 1)];
  const auto &backward_halo = fermion_recv_[face_offset(3, -1)];
  const auto &backward_gauge_halo =
      gauge_halo_.faces[face_offset(3, -1)];
  const C *gauge = gauge_halo_.source;

  auto gauge_entry = [&](int parity, int entry, int direction, int64_t site) {
    return gauge + (static_cast<int64_t>(parity) * kGauge + entry) *
                           kDim * half_sites +
                   static_cast<int64_t>(direction) * half_sites + site;
  };

  auto halo_entry = [&](const std::vector<C> &halo, int component,
                        int64_t face_site, int64_t face_rank) {
    return halo[pack6 ? static_cast<int64_t>(component) * face_count +
                            face_rank
                      : face_site * kVector + component];
  };

#pragma omp parallel for collapse(2) schedule(static)
  for (int x = 0; x < x_dim; ++x) {
    for (int y = 0; y < y_dim; ++y) {
      for (int z0 = 0; z0 < z_dim; z0 += kSiteLanes) {
        const int lanes = std::min(kSiteLanes, z_dim - z0);
        C result[kVector][kSiteLanes];
        for (int component = 0; component < kVector; ++component) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            result[component][lane] = C(0);
          }
        }

        auto add_spatial = [&](auto direction_tag) {
          constexpr int Direction = decltype(direction_tag)::value;
          C forward_source[kVector][kSiteLanes];
          C backward_source[kVector][kSiteLanes];
          C forward_gauge[kGauge][kSiteLanes];
          C backward_gauge[kGauge][kSiteLanes];
          for (int component = 0; component < kVector; ++component) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              forward_source[component][lane] = C(0);
              backward_source[component][lane] = C(0);
            }
          }
          for (int entry = 0; entry < kGauge; ++entry) {
#pragma omp simd
            for (int lane = 0; lane < kSiteLanes; ++lane) {
              forward_gauge[entry][lane] = C(0);
              backward_gauge[entry][lane] = C(0);
            }
          }

          const int64_t x_forward =
              static_cast<int64_t>(x + 1 < x_dim ? x + 1 : 0) *
              y_dim * z_dim;
          const int64_t x_backward =
              static_cast<int64_t>(x > 0 ? x - 1 : x_dim - 1) *
              y_dim * z_dim;
          const int64_t y_forward =
              static_cast<int64_t>(x) * y_dim * z_dim +
              static_cast<int64_t>(y + 1 < y_dim ? y + 1 : 0) * z_dim;
          const int64_t y_backward =
              static_cast<int64_t>(x) * y_dim * z_dim +
              static_cast<int64_t>(y > 0 ? y - 1 : y_dim - 1) * z_dim;
          if constexpr (Direction == 0 || Direction == 1) {
            const int64_t current_site =
                (static_cast<int64_t>(x) * y_dim + y) * z_dim + z0;
            const int64_t forward_base =
                Direction == 0
                    ? x_forward + static_cast<int64_t>(y) * z_dim + z0
                    : y_forward + z0;
            const int64_t backward_base =
                Direction == 0
                    ? x_backward + static_cast<int64_t>(y) * z_dim + z0
                    : y_backward + z0;
            for (int component = 0; component < kVector; ++component) {
#pragma omp simd
              for (int lane = 0; lane < lanes; ++lane) {
                const int64_t source_base =
                    static_cast<int64_t>(component) * half_sites;
                forward_source[component][lane] =
                    local_source[source_base + forward_base + lane];
                backward_source[component][lane] =
                    local_source[source_base + backward_base + lane];
              }
            }
            for (int entry = 0; entry < kGauge; ++entry) {
              const C *forward_link =
                  gauge_entry(target, entry, Direction, current_site);
              const C *backward_link =
                  gauge_entry(source_parity, entry, Direction, backward_base);
#pragma omp simd
              for (int lane = 0; lane < lanes; ++lane) {
                forward_gauge[entry][lane] = forward_link[lane];
                backward_gauge[entry][lane] = backward_link[lane];
              }
            }
          } else {
            for (int lane = 0; lane < lanes; ++lane) {
              const int z = z0 + lane;
              const int64_t site =
                  (static_cast<int64_t>(x) * y_dim + y) * z_dim + z;
              const int64_t forward_site =
                  static_cast<int64_t>(x) * y_dim * z_dim +
                  static_cast<int64_t>(y) * z_dim +
                  (z + 1 < z_dim ? z + 1 : 0);
              const int64_t backward_site =
                  static_cast<int64_t>(x) * y_dim * z_dim +
                  static_cast<int64_t>(y) * z_dim +
                  (z > 0 ? z - 1 : z_dim - 1);
              for (int component = 0; component < kVector; ++component) {
                forward_source[component][lane] =
                    local_source[static_cast<int64_t>(component) * half_sites +
                                 forward_site];
                backward_source[component][lane] =
                    local_source[static_cast<int64_t>(component) * half_sites +
                                 backward_site];
              }
              for (int entry = 0; entry < kGauge; ++entry) {
                forward_gauge[entry][lane] =
                    *gauge_entry(target, entry, Direction, site);
                backward_gauge[entry][lane] =
                    *gauge_entry(source_parity, entry, Direction,
                                 backward_site);
              }
            }
          }
          if (dagger) {
            accumulate_hop_lanes<Real, Direction, true, 1>(
                backward_source, backward_gauge, result);
            accumulate_hop_lanes<Real, Direction, false, -1>(
                forward_source, forward_gauge, result);
          } else {
            accumulate_hop_lanes<Real, Direction, false, 1>(
                forward_source, forward_gauge, result);
            accumulate_hop_lanes<Real, Direction, true, -1>(
                backward_source, backward_gauge, result);
          }
        };

        if (part != 2) {
          add_spatial(std::integral_constant<int, 0>{});
          add_spatial(std::integral_constant<int, 1>{});
          add_spatial(std::integral_constant<int, 2>{});
        }

        C forward_source[kVector][kSiteLanes];
        C backward_source[kVector][kSiteLanes];
        C forward_gauge[kGauge][kSiteLanes];
        C backward_gauge[kGauge][kSiteLanes];
        for (int component = 0; component < kVector; ++component) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            forward_source[component][lane] = C(0);
            backward_source[component][lane] = C(0);
          }
        }
        for (int entry = 0; entry < kGauge; ++entry) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            forward_gauge[entry][lane] = C(0);
            backward_gauge[entry][lane] = C(0);
          }
        }
        for (int lane = 0; lane < lanes; ++lane) {
          const int z = z0 + lane;
          const int64_t site = (static_cast<int64_t>(x) * y_dim + y) *
                                   z_dim +
                               z;
          const int target_time = ((x + y + z) & 1) ^ target;
          const int64_t face_site = site;
          const int64_t forward_rank =
              half_face
                  ? halo_t_half_rank(x, y, z, 1 - target, y_dim, z_dim)
                  : face_site;
          const int64_t backward_rank =
              half_face
                  ? halo_t_half_rank(x, y, z, target, y_dim, z_dim)
                  : face_site;
          const bool local_forward = target_time == 0;
          const bool local_backward = target_time == 1;
          if ((part == 0 || part == 1) &&
              (local_forward || local_backward)) {
            for (int component = 0; component < kVector; ++component) {
              const C value =
                  local_source[static_cast<int64_t>(component) * half_sites +
                               site];
              if (local_forward) {
                forward_source[component][lane] = value;
              } else {
                backward_source[component][lane] = value;
              }
            }
            for (int entry = 0; entry < kGauge; ++entry) {
              if (local_forward) {
                forward_gauge[entry][lane] =
                    *gauge_entry(target, entry, 3, site);
              } else {
                backward_gauge[entry][lane] =
                    *gauge_entry(source_parity, entry, 3, site);
              }
            }
          }
          if (part == 0 || part == 2) {
            if (local_forward) {
              for (int component = 0; component < kVector; ++component) {
                backward_source[component][lane] =
                    halo_entry(backward_halo, component, face_site,
                               backward_rank);
              }
              for (int entry = 0; entry < kGauge; ++entry) {
                const int64_t face_base =
                    face_site * 2 * kGauge * kDim;
                const int64_t parity_base =
                    static_cast<int64_t>(source_parity) * kGauge * kDim;
                backward_gauge[entry][lane] =
                    backward_gauge_halo[face_base + parity_base +
                                        entry * kDim + 3];
              }
            } else {
              for (int component = 0; component < kVector; ++component) {
                forward_source[component][lane] =
                    halo_entry(forward_halo, component, face_site,
                               forward_rank);
              }
              for (int entry = 0; entry < kGauge; ++entry) {
                forward_gauge[entry][lane] =
                    *gauge_entry(target, entry, 3, site);
              }
            }
          }
        }
          if (dagger) {
            accumulate_hop_lanes<Real, 3, true, 1>(
                backward_source, backward_gauge, result);
            accumulate_hop_lanes<Real, 3, false, -1>(
                forward_source, forward_gauge, result);
          } else {
            accumulate_hop_lanes<Real, 3, false, 1>(
                forward_source, forward_gauge, result);
            accumulate_hop_lanes<Real, 3, true, -1>(
                backward_source, backward_gauge, result);
          }

        for (int lane = 0; lane < lanes; ++lane) {
          const int64_t site = (static_cast<int64_t>(x) * y_dim + y) *
                                   z_dim +
                               z0 + lane;
          for (int component = 0; component < kVector; ++component) {
            C *destination =
                output + static_cast<int64_t>(component) * half_sites + site;
            if (part == 2 || accumulate) {
              *destination += scale * result[component][lane];
            } else {
              *destination = result[component][lane];
            }
          }
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::bare_dslash_t2_scaled(
    Complex<Real> *output, const Complex<Real> *input, int target,
    Real scale) {
  g_halo_pack_dagger = false;
  const int source_parity = 1 - target;
  post_fermion_halo(input, source_parity);
  compute_dslash_t2_lanes(input, output, target, 1, false, true, scale);
  wait_fermion_halo();
  compute_dslash_t2_lanes(input, output, target, 2, false, true, scale);
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_t2_spatial_zblocks(
    const Complex<Real> *local_source, Complex<Real> *output, int target) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int x_dim = geometry_.local[0];
  const int y_dim = geometry_.local[1];
  const int z_dim = geometry_.local[2];
  const int source_parity = 1 - target;
  const int64_t half_sites = geometry_.half_sites;
  const int64_t gauge_stride = static_cast<int64_t>(kDim) * half_sites;

#pragma omp parallel for collapse(2) schedule(static)
  for (int x = 0; x < x_dim; ++x) {
    for (int y = 0; y < y_dim; ++y) {
      const int x_forward = x + 1 < x_dim ? x + 1 : 0;
      const int x_backward = x > 0 ? x - 1 : x_dim - 1;
      const int y_forward = y + 1 < y_dim ? y + 1 : 0;
      const int y_backward = y > 0 ? y - 1 : y_dim - 1;
      for (int z0 = 0; z0 < z_dim; z0 += kSiteLanes) {
        const int lanes = std::min(kSiteLanes, z_dim - z0);
        const int64_t site =
            (static_cast<int64_t>(x) * y_dim + y) * z_dim + z0;
        C result[kVector][kSiteLanes];
        for (int component = 0; component < kVector; ++component) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            result[component][lane] = C(0);
          }
        }

        const int64_t x_forward_site =
            (static_cast<int64_t>(x_forward) * y_dim + y) * z_dim + z0;
        const int64_t x_backward_site =
            (static_cast<int64_t>(x_backward) * y_dim + y) * z_dim + z0;
        const int64_t y_forward_site =
            (static_cast<int64_t>(x) * y_dim + y_forward) * z_dim + z0;
        const int64_t y_backward_site =
            (static_cast<int64_t>(x) * y_dim + y_backward) * z_dim + z0;
        accumulate_hopping_block<Real, 0, false, 1>(
            local_source + x_forward_site,
            local_gauge(target, 0, x, y, z0, 0).data, half_sites,
            gauge_stride, lanes, result);
        accumulate_hopping_block<Real, 0, true, -1>(
            local_source + x_backward_site,
            local_gauge(source_parity, 0, x_backward, y, z0, 0).data,
            half_sites, gauge_stride, lanes, result);
        accumulate_hopping_block<Real, 1, false, 1>(
            local_source + y_forward_site,
            local_gauge(target, 1, x, y, z0, 0).data, half_sites,
            gauge_stride, lanes, result);
        accumulate_hopping_block<Real, 1, true, -1>(
            local_source + y_backward_site,
            local_gauge(source_parity, 1, x, y_backward, z0, 0).data,
            half_sites, gauge_stride, lanes, result);

        const int z_interior_begin = std::max(z0, 1);
        const int z_interior_end = std::min(z0 + lanes, z_dim - 1);
        if (z_interior_begin < z_interior_end) {
          const int interior_lanes = z_interior_end - z_interior_begin;
          const int interior_offset = z_interior_begin - z0;
          const int64_t interior_site = site + interior_offset;
          accumulate_hopping_block<Real, 2, false, 1>(
              local_source + interior_site + 1,
              local_gauge(target, 2, x, y, z_interior_begin, 0).data,
              half_sites, gauge_stride, interior_lanes, result,
              interior_offset);
          accumulate_hopping_block<Real, 2, true, -1>(
              local_source + interior_site - 1,
              local_gauge(source_parity, 2, x, y,
                          z_interior_begin - 1, 0).data,
              half_sites, gauge_stride, interior_lanes, result,
              interior_offset);
        }

        if (z0 == 0) {
          const int64_t lower_site = site;
          accumulate_hopping_block<Real, 2, false, 1>(
              local_source + lower_site + 1,
              local_gauge(target, 2, x, y, 0, 0).data, half_sites,
              gauge_stride, 1, result);
          const int64_t upper_site = site + z_dim - 1;
          accumulate_hopping_block<Real, 2, true, -1>(
              local_source + upper_site,
              local_gauge(source_parity, 2, x, y, z_dim - 1, 0).data,
              half_sites, gauge_stride, 1, result);
        }
        if (z0 + lanes == z_dim) {
          const int64_t upper_site = site + lanes - 1;
          // +z from the last site wraps to z == 0, not to this block start.
          const int64_t wrapped_site = site - z0;
          accumulate_hopping_block<Real, 2, false, 1>(
              local_source + wrapped_site,
              local_gauge(target, 2, x, y, z_dim - 1, 0).data,
              half_sites, gauge_stride, 1, result, lanes - 1);
          accumulate_hopping_block<Real, 2, true, -1>(
              local_source + upper_site - 1,
              local_gauge(source_parity, 2, x, y, z_dim - 2, 0).data,
              half_sites, gauge_stride, 1, result, lanes - 1);
        }

        for (int component = 0; component < kVector; ++component) {
          C *destination = output + static_cast<int64_t>(component) *
                                       half_sites + site;
#pragma omp simd
          for (int lane = 0; lane < lanes; ++lane) {
            destination[lane] = result[component][lane];
          }
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_t2_time_zblocks(
    const Complex<Real> *local_source, Complex<Real> *output, int target) {
  using C = Complex<Real>;
  constexpr int kSiteLanes = 64 / sizeof(Real);
  const int x_dim = geometry_.local[0];
  const int y_dim = geometry_.local[1];
  const int z_dim = geometry_.local[2];
  const int source_parity = 1 - target;
  const int64_t half_sites = geometry_.half_sites;
  const int64_t gauge_stride = static_cast<int64_t>(kDim) * half_sites;
  const bool pack6 = halo_pack6_enabled();
  const bool half_face = halo_pack6_half_face(3, x_dim, y_dim, z_dim);
  const int64_t t_face_count = halo_pack6_face_count(
      3, geometry_.face_sites[3], x_dim, y_dim, z_dim);

#pragma omp parallel for collapse(2) schedule(static)
  for (int x = 0; x < x_dim; ++x) {
    for (int y = 0; y < y_dim; ++y) {
      for (int z0 = 0; z0 < z_dim; z0 += kSiteLanes) {
        const int lanes = std::min(kSiteLanes, z_dim - z0);
        const int64_t site =
            (static_cast<int64_t>(x) * y_dim + y) * z_dim + z0;
        C result[kVector][kSiteLanes];
        C forward_source[kVector][kSiteLanes];
        C backward_source[kVector][kSiteLanes];
        C backward_gauge[kGauge][kSiteLanes];
        for (int component = 0; component < kVector; ++component) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            result[component][lane] = C(0);
            forward_source[component][lane] = C(0);
            backward_source[component][lane] = C(0);
          }
        }
        for (int component = 0; component < kGauge; ++component) {
#pragma omp simd
          for (int lane = 0; lane < kSiteLanes; ++lane) {
            backward_gauge[component][lane] = C(0);
          }
        }

        const auto &forward_halo =
            fermion_recv_[face_offset(3, 1)];
        const auto &backward_halo =
            fermion_recv_[face_offset(3, -1)];
        const auto &backward_gauge_halo =
            gauge_halo_.faces[face_offset(3, -1)];
        const C *local_backward_gauge =
            local_gauge(source_parity, 3, x, y, z0, 0).data;
        for (int lane = 0; lane < lanes; ++lane) {
          const int z = z0 + lane;
          const int64_t lane_site = site + lane;
          const int target_time = ((x + y + z) & 1) ^ target;
          const int64_t face_site =
              (static_cast<int64_t>(x) * y_dim + y) * z_dim + z;
          const bool forward_remote = target_time != 0;
          int64_t forward_rank = face_site;
          int64_t backward_rank = face_site;
          if (pack6 && half_face) {
            // +t reads the (x+y+z) == 1 - target half (upper neighbour's
            // backward hop); -t reads the == target half.
            forward_rank =
                halo_t_half_rank(x, y, z, 1 - target, y_dim, z_dim);
            backward_rank =
                halo_t_half_rank(x, y, z, target, y_dim, z_dim);
          }
          for (int component = 0; component < kVector; ++component) {
            const int64_t local_index =
                static_cast<int64_t>(component) * half_sites + lane_site;
            const int64_t halo_index =
                pack6 ? static_cast<int64_t>(component) * t_face_count +
                            (forward_remote ? forward_rank : backward_rank)
                      : face_site * kVector + component;
            forward_source[component][lane] =
                forward_remote ? forward_halo[halo_index]
                               : local_source[local_index];
            backward_source[component][lane] =
                forward_remote
                    ? local_source[local_index]
                    : backward_halo[halo_index];
          }
          // The backward hop is remote exactly when the forward hop is local;
          // its gauge link therefore lives in the halo in that case.
          if (!forward_remote) {
            const int64_t face_base =
                face_site * 2 * kGauge * kDim;
            const int64_t parity_base =
                static_cast<int64_t>(source_parity) * kGauge * kDim;
            for (int row = 0; row < kColor; ++row) {
              for (int column = 0; column < kColor; ++column) {
                const int component = row * kColor + column;
                backward_gauge[component][lane] =
                    backward_gauge_halo[face_base + parity_base +
                                        component * kDim + 3];
              }
            }
          } else {
            for (int row = 0; row < kColor; ++row) {
              for (int column = 0; column < kColor; ++column) {
                const int component = row * kColor + column;
                backward_gauge[component][lane] =
                    local_backward_gauge[
                        static_cast<int64_t>(component) * gauge_stride +
                        lane];
              }
            }
          }
        }

        accumulate_hopping_block<Real, 3, false, 1>(
            &forward_source[0][0],
            local_gauge(target, 3, x, y, z0, 0).data, kSiteLanes,
            gauge_stride, lanes, result);
        accumulate_hopping_block<Real, 3, true, -1>(
            &backward_source[0][0], &backward_gauge[0][0], kSiteLanes,
            kSiteLanes, lanes, result);
        for (int component = 0; component < kVector; ++component) {
          C *destination = output + static_cast<int64_t>(component) *
                                       half_sites + site;
#pragma omp simd
          for (int lane = 0; lane < lanes; ++lane) {
            destination[lane] += result[component][lane];
          }
        }
      }
    }
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_site(
    const Complex<Real> *local_source, Complex<Real> *output, int x, int y,
    int z, int t2, int target, int part) {
  using C = Complex<Real>;
  C result[kVector];
  std::fill(std::begin(result), std::end(result), C(0));
  if (part != 2) {
  accumulate_direction<Real, 0>(
      source_at_delta(local_source, x, y, z, t2, 0, 1, target),
      local_gauge(target, 0, x, y, z, t2),
      source_at_delta(local_source, x, y, z, t2, 0, -1, target),
      backward_gauge(x, y, z, t2, 0, target), result);
  accumulate_direction<Real, 1>(
      source_at_delta(local_source, x, y, z, t2, 1, 1, target),
      local_gauge(target, 1, x, y, z, t2),
      source_at_delta(local_source, x, y, z, t2, 1, -1, target),
      backward_gauge(x, y, z, t2, 1, target), result);
  accumulate_direction<Real, 2>(
      source_at_delta(local_source, x, y, z, t2, 2, 1, target),
      local_gauge(target, 2, x, y, z, t2),
      source_at_delta(local_source, x, y, z, t2, 2, -1, target),
      backward_gauge(x, y, z, t2, 2, target), result);
  }
  if (part != 1) {
  accumulate_direction<Real, 3>(
      source_at_delta(local_source, x, y, z, t2, 3, 1, target),
      local_gauge(target, 3, x, y, z, t2),
      source_at_delta(local_source, x, y, z, t2, 3, -1, target),
      backward_gauge(x, y, z, t2, 3, target), result);
  }
  // The debug switch is constant for the process; resolving it once avoids a
  // getenv() environment scan on every site of the stencil/builder loops.
  static const bool debug_site =
      std::getenv("KUPL_DSLASH_DEBUG_SITE") != nullptr;
  if (debug_site && x == 0 && y == 0 && z == 0 && t2 == 7) {
    const VectorView<Real> f0 =
        source_at_delta(local_source, x, y, z, t2, 3, 1, target);
    const VectorView<Real> b0 =
        source_at_delta(local_source, x, y, z, t2, 3, -1, target);
    std::fprintf(stderr,
                 "DSLASH_DEBUG build=%d center=%d site=(0,0,0,7) target=%d "
                 "fwd[0]=(%.9g,%.9g) fsign=%d bwd[0]=(%.9g,%.9g) bsign=%d\n",
                 static_cast<int>(kupl_stencil_build_active),
                 kupl_stencil_debug_center, target,
                 static_cast<double>(f0[0].real()),
                 static_cast<double>(f0[0].imag()), f0.sign,
                 static_cast<double>(b0[0].real()),
                 static_cast<double>(b0[0].imag()), b0.sign);
  }
  const int64_t site = site_linear(x, y, z, t2);
  if (part == 2) {
    C existing[kVector];
    gather_vector(compact_view(output, site), existing);
    for (int i = 0; i < kVector; ++i) {
      existing[i] += result[i];
    }
    scatter_vector(existing, output, site);
  } else {
    scatter_vector(result, output, site);
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_dagger_interior(
    const Complex<Real> *source, Complex<Real> *output, int target) {
  const bool block_dslash =
      use_block_dslash(geometry_.half_sites) &&
      geometry_.spatial_phase_trivial();
  if (!block_dslash) {
    const int64_t count = geometry_.half_sites;
    const int64_t chunk = omp_chunk<Real>(count);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t linear = 0; linear < count; ++linear) {
      int x = 0;
      int y = 0;
      int z = 0;
      int t2 = 0;
      geometry_.decode_half(linear, x, y, z, t2);
      if (x == 0 || y == 0 || z == 0 || t2 == 0 ||
          x == geometry_.local[0] - 1 || y == geometry_.local[1] - 1 ||
          z == geometry_.local[2] - 1 ||
          t2 == geometry_.local[3] / 2 - 1) {
        continue;
      }
      compute_dslash_dagger_site(source, output, x, y, z, t2, target);
    }
    return;
  }
  compute_interior_blocks<Real, true>(
      source, output, gauge_halo_.source, geometry_.local, target);
  compute_periodic_face_blocks<Real, true>(
      source, output, gauge_halo_.source, geometry_.local, geometry_.grid,
      target);
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_dagger_boundary(
    const Complex<Real> *local_source, Complex<Real> *output, int target) {
  const int64_t count = static_cast<int64_t>(boundary_sites_.size());
  const int64_t chunk = omp_chunk<Real>(count);
  const bool block_dslash =
      use_block_dslash(geometry_.half_sites) &&
      geometry_.spatial_phase_trivial();
  const bool distributed_face_blocks =
      block_dslash && !geometry_.hop_position_active &&
      !use_boundary_lanes();
  if (distributed_face_blocks) {
    compute_distributed_face_blocks<true>(local_source, output, target);
  }
  if (use_boundary_lanes()) {
    auto source_fn = [&](int direction, int x, int y, int z, int t2,
                         int sign) {
      return source_at_delta(local_source, x, y, z, t2, direction, sign,
                             target);
    };
    auto gauge_fn = [&](int direction, int x, int y, int z, int t2) {
      return local_gauge(target, direction, x, y, z, t2);
    };
    auto backward_gauge_fn = [&](int direction, int x, int y, int z,
                                 int t2) {
      return backward_gauge(x, y, z, t2, direction, target);
    };
    compute_dslash_boundary_lanes<Real, true, 0>(
        boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
        gauge_fn, backward_gauge_fn, output);
    return;
  }
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    const int64_t linear = boundary_sites_[static_cast<std::size_t>(index)];
    int x = 0;
    int y = 0;
    int z = 0;
    int t2 = 0;
    geometry_.decode_half(linear, x, y, z, t2);
    if (block_dslash &&
        is_periodic_face_site(geometry_.local, geometry_.grid, x, y, z,
                              t2)) {
      continue;
    }
    if (distributed_face_blocks &&
        is_distributed_face_interior(geometry_.local, geometry_.grid, x, y, z,
                                     t2)) {
      continue;
    }
    compute_dslash_dagger_site(local_source, output, x, y, z, t2, target);
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_dagger_boundary_part(
    const Complex<Real> *local_source, Complex<Real> *output, int target,
    int part) {
  const int64_t count = static_cast<int64_t>(boundary_sites_.size());
  const int64_t chunk = omp_chunk<Real>(count);
  const bool block_dslash =
      use_block_dslash(geometry_.half_sites) &&
      geometry_.spatial_phase_trivial();
  if (use_t2_lanes() && use_boundary_lanes() && t_local_part1_enabled() &&
      geometry_.boundary_phase_trivial() && geometry_.local[3] == 2 &&
      geometry_.grid[0] == 1 && geometry_.grid[1] == 1 &&
      geometry_.grid[2] == 1) {
    compute_dslash_t2_lanes(local_source, output, target, part, true);
    return;
  }
  if (use_boundary_lanes()) {
    auto source_fn = [&](int direction, int x, int y, int z, int t2,
                         int sign) {
      return source_at_delta(local_source, x, y, z, t2, direction, sign,
                             target);
    };
    auto gauge_fn = [&](int direction, int x, int y, int z, int t2) {
      return local_gauge(target, direction, x, y, z, t2);
    };
    auto backward_gauge_fn = [&](int direction, int x, int y, int z,
                                 int t2) {
      return backward_gauge(x, y, z, t2, direction, target);
    };
    if (part == 2) {
      compute_dslash_boundary_lanes<Real, true, 2>(
          boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
          gauge_fn, backward_gauge_fn, output);
    } else if (part == 1) {
      compute_dslash_boundary_lanes<Real, true, 1>(
          boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
          gauge_fn, backward_gauge_fn, output);
    } else {
      compute_dslash_boundary_lanes<Real, true, 0>(
          boundary_sites_.data(), count, geometry_, block_dslash, source_fn,
          gauge_fn, backward_gauge_fn, output);
    }
    return;
  }
  // KUPL_T_LOCAL_IN_PART1 for the daggered operator (see the non-daggered
  // compute_dslash_boundary_part for the rationale).
  const bool t_split = t_local_part1_enabled() &&
                       geometry_.local[3] == 2 && !block_dslash &&
                       (part == 1 || part == 2);
  auto compute_t_split = [&](int x, int y, int z, int t2) {
    using C = Complex<Real>;
    const int64_t site = site_linear(x, y, z, t2);
    const int target_time =
        geometry_.time_for_parity(x, y, z, t2, target);
    C result[kVector];
    std::fill(std::begin(result), std::end(result), C(0));
    if (part == 1) {
      accumulate_hopping<Real, 0, true, 1>(
          source_at_delta(local_source, x, y, z, t2, 0, -1, target),
          backward_gauge(x, y, z, t2, 0, target), result);
      accumulate_hopping<Real, 0, false, -1>(
          source_at_delta(local_source, x, y, z, t2, 0, 1, target),
          local_gauge(target, 0, x, y, z, t2), result);
      accumulate_hopping<Real, 1, true, 1>(
          source_at_delta(local_source, x, y, z, t2, 1, -1, target),
          backward_gauge(x, y, z, t2, 1, target), result);
      accumulate_hopping<Real, 1, false, -1>(
          source_at_delta(local_source, x, y, z, t2, 1, 1, target),
          local_gauge(target, 1, x, y, z, t2), result);
      accumulate_hopping<Real, 2, true, 1>(
          source_at_delta(local_source, x, y, z, t2, 2, -1, target),
          backward_gauge(x, y, z, t2, 2, target), result);
      accumulate_hopping<Real, 2, false, -1>(
          source_at_delta(local_source, x, y, z, t2, 2, 1, target),
          local_gauge(target, 2, x, y, z, t2), result);
      if (target_time == 0) {
        accumulate_hopping<Real, 3, false, -1>(
            source_at_delta(local_source, x, y, z, t2, 3, 1, target),
            local_gauge(target, 3, x, y, z, t2), result);
      } else {
        accumulate_hopping<Real, 3, true, 1>(
            source_at_delta(local_source, x, y, z, t2, 3, -1, target),
            backward_gauge(x, y, z, t2, 3, target), result);
      }
      scatter_vector(result, output, site);
    } else {
      if (target_time == 0) {
        accumulate_hopping<Real, 3, true, 1>(
            source_at_delta(local_source, x, y, z, t2, 3, -1, target),
            backward_gauge(x, y, z, t2, 3, target), result);
      } else {
        accumulate_hopping<Real, 3, false, -1>(
            source_at_delta(local_source, x, y, z, t2, 3, 1, target),
            local_gauge(target, 3, x, y, z, t2), result);
      }
      C existing[kVector];
      gather_vector(compact_view(output, site), existing);
      for (int i = 0; i < kVector; ++i) {
        existing[i] += result[i];
      }
      scatter_vector(existing, output, site);
    }
  };
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < count; ++index) {
    const int64_t linear = boundary_sites_[static_cast<std::size_t>(index)];
    int x = 0;
    int y = 0;
    int z = 0;
    int t2 = 0;
    geometry_.decode_half(linear, x, y, z, t2);
    if (block_dslash &&
        is_periodic_face_site(geometry_.local, geometry_.grid, x, y, z,
                              t2)) {
      continue;
    }
    if (t_split) {
      compute_t_split(x, y, z, t2);
    } else {
      compute_dslash_dagger_site(local_source, output, x, y, z, t2, target,
                                 part);
    }
  }
}

template <typename Real>
void LatticeSet<Real>::compute_dslash_dagger_site(
    const Complex<Real> *local_source, Complex<Real> *output, int x, int y,
    int z, int t2, int target, int part) {
  using C = Complex<Real>;
  C result[kVector];
  std::fill(std::begin(result), std::end(result), C(0));
  if (part != 2) {
  accumulate_hopping<Real, 0, true, 1>(
      source_at_delta(local_source, x, y, z, t2, 0, -1, target),
      backward_gauge(x, y, z, t2, 0, target), result);
  accumulate_hopping<Real, 0, false, -1>(
      source_at_delta(local_source, x, y, z, t2, 0, 1, target),
      local_gauge(target, 0, x, y, z, t2), result);
  accumulate_hopping<Real, 1, true, 1>(
      source_at_delta(local_source, x, y, z, t2, 1, -1, target),
      backward_gauge(x, y, z, t2, 1, target), result);
  accumulate_hopping<Real, 1, false, -1>(
      source_at_delta(local_source, x, y, z, t2, 1, 1, target),
      local_gauge(target, 1, x, y, z, t2), result);
  accumulate_hopping<Real, 2, true, 1>(
      source_at_delta(local_source, x, y, z, t2, 2, -1, target),
      backward_gauge(x, y, z, t2, 2, target), result);
  accumulate_hopping<Real, 2, false, -1>(
      source_at_delta(local_source, x, y, z, t2, 2, 1, target),
      local_gauge(target, 2, x, y, z, t2), result);
  }
  if (part != 1) {
  accumulate_hopping<Real, 3, true, 1>(
      source_at_delta(local_source, x, y, z, t2, 3, -1, target),
      backward_gauge(x, y, z, t2, 3, target), result);
  accumulate_hopping<Real, 3, false, -1>(
      source_at_delta(local_source, x, y, z, t2, 3, 1, target),
      local_gauge(target, 3, x, y, z, t2), result);
  }
  const int64_t site = site_linear(x, y, z, t2);
  if (part == 2) {
    C existing[kVector];
    gather_vector(compact_view(output, site), existing);
    for (int i = 0; i < kVector; ++i) {
      existing[i] += result[i];
    }
    scatter_vector(existing, output, site);
  } else {
    scatter_vector(result, output, site);
  }
}

template <typename Real>
void LatticeSet<Real>::bare_dslash(Complex<Real> *output,
                                   const Complex<Real> *input, int target) {
  g_halo_pack_dagger = false;
  static const bool profile =
      std::getenv("KUPL_PROFILE_DSLASH") != nullptr;
  static const bool profile_opt =
      std::getenv("KUPL_PROFILE_OPT") != nullptr;
  const auto tick = [] { return std::chrono::steady_clock::now(); };
  const auto span = [](const auto &begin, const auto &end) {
    return std::chrono::duration<double>(end - begin).count();
  };
  const int source_parity = 1 - target;
  // The t2 z-block path is the production dslash for a pure time grid with
  // two local slices.  Profile it in place so KUPL_PROFILE_DSLASH does not
  // silently switch to the generic interior/boundary path.
  // The specialized kernels below index the neighbour spinor directly instead
  // of going through source_at_delta(), so they cannot express a global
  // boundary phase.  Fall back to the generic path when one is requested.
  if (use_t2_zblock_dslash() && geometry_.boundary_phase_trivial() &&
      geometry_.grid[0] == 1 && geometry_.grid[1] == 1 &&
      geometry_.grid[2] == 1 && geometry_.grid[3] > 1 &&
      geometry_.local[3] == 2) {
    const auto start = tick();
    post_fermion_halo(input, source_parity);
    const auto halo_done = tick();
    compute_dslash_t2_spatial_zblocks(input, output, target);
    const auto interior_done = tick();
    wait_fermion_halo();
    const auto wait_done = tick();
    compute_dslash_t2_time_zblocks(input, output, target);
    const auto boundary_done = tick();
    if (profile || profile_opt) {
      prof_arrival_seconds_ += span(start, interior_done);
      prof_wait_sum_seconds_ += span(interior_done, wait_done);
      ++prof_wait_calls_;
      prof_dslash_halo_seconds_ += span(start, halo_done);
      prof_dslash_interior_seconds_ += span(halo_done, interior_done);
      prof_dslash_wait_seconds_ += span(interior_done, wait_done);
      prof_dslash_boundary_seconds_ += span(wait_done, boundary_done);
      ++prof_dslash_calls_;
    }
    return;
  }
  // Pure time grids below the block-dslash threshold use the split boundary
  // path in production.  Instrument it in place for the same reason as the
  // t2 z-block path above.
  const bool split_t_boundary =
      geometry_.grid[0] == 1 && geometry_.grid[1] == 1 &&
      geometry_.grid[2] == 1 && !use_block_dslash(geometry_.half_sites) &&
      (geometry_.local[3] == 2 ||
       (geometry_.local[3] == 4 && use_ht2_tboundary_split()));
  if (split_t_boundary) {
    const auto start = tick();
    post_fermion_halo(input, source_parity);
    const auto halo_done = tick();
    compute_dslash_boundary_part(input, output, target, 1);
    const auto interior_done = tick();
    wait_fermion_halo();
    const auto wait_done = tick();
    compute_dslash_boundary_part(input, output, target, 2);
    const auto boundary_done = tick();
    if (profile || profile_opt) {
      prof_arrival_seconds_ += span(start, interior_done);
      prof_wait_sum_seconds_ += span(interior_done, wait_done);
      ++prof_wait_calls_;
      prof_dslash_halo_seconds_ += span(start, halo_done);
      prof_dslash_interior_seconds_ += span(halo_done, interior_done);
      prof_dslash_wait_seconds_ += span(interior_done, wait_done);
      prof_dslash_boundary_seconds_ += span(wait_done, boundary_done);
      ++prof_dslash_calls_;
    }
    return;
  }
  if (!profile) {
    post_fermion_halo(input, source_parity);
    compute_dslash_interior(input, output, target);
    wait_fermion_halo();
    compute_dslash_boundary(input, output, target);
    return;
  }
  const auto start = std::chrono::steady_clock::now();
  post_fermion_halo(input, source_parity);
  const auto halo_done = std::chrono::steady_clock::now();
  compute_dslash_interior(input, output, target);
  const auto interior_done = std::chrono::steady_clock::now();
  wait_fermion_halo();
  const auto wait_done = std::chrono::steady_clock::now();
  compute_dslash_boundary(input, output, target);
  const auto boundary_done = std::chrono::steady_clock::now();
  const auto elapsed = [](const auto &begin, const auto &end) {
    return std::chrono::duration<double>(end - begin).count();
  };
  prof_arrival_seconds_ += elapsed(start, interior_done);
  prof_wait_sum_seconds_ += elapsed(interior_done, wait_done);
  ++prof_wait_calls_;
  prof_dslash_halo_seconds_ += elapsed(start, halo_done);
  prof_dslash_interior_seconds_ += elapsed(halo_done, interior_done);
  prof_dslash_wait_seconds_ += elapsed(interior_done, wait_done);
  prof_dslash_boundary_seconds_ += elapsed(wait_done, boundary_done);
  ++prof_dslash_calls_;
}

template <typename Real>
void LatticeSet<Real>::bare_dslash_dagger(Complex<Real> *output,
                                          const Complex<Real> *input,
                                          int target) {
  g_halo_pack_dagger = true;
  const int source_parity = 1 - target;
  if (geometry_.grid[0] == 1 && geometry_.grid[1] == 1 &&
      geometry_.grid[2] == 1 && !use_block_dslash(geometry_.half_sites) &&
      (geometry_.local[3] == 2 ||
       (geometry_.local[3] == 4 && use_ht2_tboundary_split()))) {
    post_fermion_halo(input, source_parity);
    compute_dslash_dagger_boundary_part(input, output, target, 1);
    wait_fermion_halo();
    compute_dslash_dagger_boundary_part(input, output, target, 2);
    return;
  }
  post_fermion_halo(input, source_parity);
  compute_dslash_dagger_interior(input, output, target);
  wait_fermion_halo();
  compute_dslash_dagger_boundary(input, output, target);
}

template <typename Real>
void LatticeSet<Real>::apply_schur(
    const Complex<Real> *input, Complex<Real> *output, int parity,
    const std::array<const Complex<Real> *, 2> &clover,
    const std::array<const Complex<Real> *, 2> &inverse,
    Complex<Real> *scratch_a, Complex<Real> *scratch_b) {
  static const bool profile_opt = std::getenv("KUPL_PROFILE_OPT") != nullptr;
  const auto tick = [] { return std::chrono::steady_clock::now(); };
  const auto span = [](const auto &begin, const auto &end) {
    return std::chrono::duration<double>(end - begin).count();
  };
  const double half_sites = static_cast<double>(geometry_.half_sites);
  const double vector_bytes_per_site =
      static_cast<double>(kVector) * sizeof(Complex<Real>);
  const double t_slices =
      static_cast<double>(geometry_.local[3] / 2 > 0 ? geometry_.local[3] / 2
                                                    : 1);
  const double dslash_bytes =
      2.0 * ((2.0 * kDim * kGauge + 2.0 * kVector) * half_sites *
                 sizeof(Complex<Real>) +
             4.0 * half_sites / t_slices * vector_bytes_per_site);
  const double clover_bytes =
      2.0 * ((2.0 * 6.0 * 6.0 + 2.0 * kVector) * half_sites *
             sizeof(Complex<Real>));
  const int other = 1 - parity;
  auto t0 = tick();
  bare_dslash(scratch_a, input, other);
  auto t1 = tick();
  apply_clover_onsite(
      scratch_a, inverse[static_cast<std::size_t>(other)], scratch_b, nullptr,
      Real(0), false);
  auto t2 = tick();
  const Real k = kappa();
  if (use_t2_lanes() && use_boundary_lanes() && t_local_part1_enabled() &&
      geometry_.boundary_phase_trivial() && geometry_.local[3] == 2 &&
      geometry_.grid[0] == 1 && geometry_.grid[1] == 1 &&
      geometry_.grid[2] == 1 && !use_block_dslash(geometry_.half_sites)) {
    apply_clover_onsite(
        input, clover[static_cast<std::size_t>(parity)], output, nullptr,
        Real(0), false);
    auto t3 = tick();
    bare_dslash_t2_scaled(output, scratch_b, parity, -(k * k));
    auto t4 = tick();
    if (profile_opt) {
      prof_opt_dslash_seconds_ += span(t0, t1) + span(t3, t4);
      prof_opt_dslash_calls_ += 2;
      prof_opt_clover_seconds_ += span(t1, t2) + span(t2, t3);
      prof_opt_clover_calls_ += 2;
      prof_opt_dslash_bytes_ += dslash_bytes;
      prof_opt_clover_bytes_ += clover_bytes;
    }
    return;
  }
  bare_dslash(scratch_a, scratch_b, parity);
  auto t3 = tick();
  apply_clover_onsite(
      input, clover[static_cast<std::size_t>(parity)], output, scratch_a,
      k * k, false);
  auto t4 = tick();
  if (profile_opt) {
    prof_opt_dslash_seconds_ += span(t0, t1) + span(t2, t3);
    prof_opt_dslash_calls_ += 2;
    prof_opt_clover_seconds_ += span(t1, t2) + span(t3, t4);
    prof_opt_clover_calls_ += 2;
    prof_opt_dslash_bytes_ += dslash_bytes;
    prof_opt_clover_bytes_ += clover_bytes;
  }
}

template <typename Real>
void LatticeSet<Real>::apply_wilson_schur(const Complex<Real> *input,
                                          Complex<Real> *output, int parity,
                                          Complex<Real> *scratch_a,
                                          Complex<Real> *scratch_b) {
  const int other = 1 - parity;
  bare_dslash(scratch_a, input, other);
  bare_dslash(scratch_b, scratch_a, parity);
  const Real coefficient = kappa() * kappa();
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    output[index] = input[index] - coefficient * scratch_b[index];
  }
}

template <typename Real>
void LatticeSet<Real>::apply_wilson_schur_dagger(
    const Complex<Real> *input, Complex<Real> *output, int parity,
    Complex<Real> *scratch_a, Complex<Real> *scratch_b) {
  const int other = 1 - parity;
  bare_dslash_dagger(scratch_a, input, other);
  bare_dslash_dagger(scratch_b, scratch_a, parity);
  const Real coefficient = kappa() * kappa();
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
#pragma omp parallel for schedule(static, chunk)
  for (int64_t index = 0; index < vectors; ++index) {
    output[index] = input[index] - coefficient * scratch_b[index];
  }
}

template <typename Real>
void LatticeSet<Real>::apply_wilson_cg_dslash(
    const Complex<Real> *input, Complex<Real> *output, int parity) {
  apply_wilson_schur(input, work_a_.data(), parity, work_b_.data(),
                     work_c_.data());
  apply_wilson_schur_dagger(work_a_.data(), output, parity, work_b_.data(),
                            work_c_.data());
}

template <typename Real>
void LatticeSet<Real>::apply_full_wilson_operator(
    const Complex<Real> *input, Complex<Real> *output,
    Complex<Real> *scratch) {
  const int64_t vectors = geometry_.parity_vectors;
  const int64_t chunk = omp_chunk<Real>(vectors);
  for (int parity = 0; parity < 2; ++parity) {
    const int other = 1 - parity;
    const Complex<Real> *source =
        input + static_cast<std::size_t>(other) * vectors;
    Complex<Real> *destination =
        output + static_cast<std::size_t>(parity) * vectors;
    bare_dslash(scratch, source, parity);
#pragma omp parallel for schedule(static, chunk)
    for (int64_t index = 0; index < vectors; ++index) {
      destination[index] =
          input[static_cast<std::size_t>(parity) * vectors + index] -
          kappa() * scratch[index];
    }
  }
}

template class LatticeSet<float>;
template class LatticeSet<double>;

} // namespace kupl::qcu
