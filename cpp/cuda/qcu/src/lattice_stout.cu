#include "../include/lattice_stout.h"
#include "../include/lattice_clover_dslash.h"
#include "../include/qcu.h"
#pragma optimize(5)
namespace qcu {
// ALGORITHM-NOTE (Stout smearing, 2026-12-18): CUDA/DCU Stout implementation;
// the convention follows Torch `pyqcu/torch/smear/_stout.py` (docs/stout_smear.md §8):
//   * Each step builds 4 directional staples per link (forward/backward x μ≠ν),
//     mixes them with the old link weighted by rho, then performs the SU(3)
//     projection/exponential update (`stout_smear_step` kernel).
//   * `quda_staple` must match Torch `staple_convention="quda"`: the forward
//     staple uses U_nu(x+μ)^dagger (gauge covariant); `false` is the historical
//     conj(U) convention, which is not covariant and is only for bitwise
//     reproduction of historical data. Both factor sites must be switched together.
//   * Geometry matches the other CUDA entry points: the input gauge is already
//     parity-compressed `[2,3,3,4,X,Y,Z,T/2]` (T must be even); the time axis is
//     stored halved by parity, and `dir_ignore` 0..3 ignores that direction
//     (3D smearing), other values = 4D.
//   * SPECIALIZATION-NOTE (halo): with multiple ranks `apply_stout_smear` uses
//     `StoutHalo` face/edge buffers (recv1[8] faces + recv2[24] 2D corners),
//     read directly by native kernels via `stout_load_at`; it shares the
//     LatticeSet gauge halo allocation with Clover/stout (owns_gauge_halo_ when
//     plan=-1). Every local spatial extent on the decomposition grid must be
//     even (otherwise neighbour coordinates for t parity are computed wrongly).
//   * Floating-point accumulation order differs from KUPL/Torch -> output agrees
//     only to rounding level (c64 ~1e-7, c128 near double machine precision);
//     if c128 errors reach 1e-2, check conventions/axis order/rho first rather
//     than attributing it to parallel rounding. DCU and CUDA share this source
//     (build-dcu.sh).
// ---------------------------------------------------------------------------
// Scalar transcendentals
//
// Explicit per-precision helpers: `cos(x)` on a `float` argument picks the
// double overload under some host/device header combinations, which would make
// the c64 path slower and needlessly differ from the reference.  The c128 path
// must use the *double* functions, because `lattice_stout.cpp` and `_stout.py`
// both work in the caller's precision and the c128 agreement is asserted at
// 1e-13.
// ---------------------------------------------------------------------------
template <typename T> struct StoutHalo {
  LatticeComplex<T> *recv1[8];
  LatticeComplex<T> *recv2[24];
  int face[4];
  int edge[6];
  int active;
};

template <typename T> struct StoutMath;
template <> struct StoutMath<float> {
  __device__ __host__ static float cos_(float x) { return cosf(x); }
  __device__ __host__ static float sin_(float x) { return sinf(x); }
  __device__ __host__ static float acos_(float x) { return acosf(x); }
  __device__ __host__ static float sqrt_(float x) { return sqrtf(x); }
  __device__ __host__ static float pow_(float x, float y) { return powf(x, y); }
};
template <> struct StoutMath<double> {
  __device__ __host__ static double cos_(double x) { return cos(x); }
  __device__ __host__ static double sin_(double x) { return sin(x); }
  __device__ __host__ static double acos_(double x) { return acos(x); }
  __device__ __host__ static double sqrt_(double x) { return sqrt(x); }
  __device__ __host__ static double pow_(double x, double y) { return pow(x, y); }
};

// Row-major 3x3 product, identical summation order to `multiply_su3` in
// cpp/kupl/qcu/include/kupl/lattice_linalg.h.
template <typename T>
__device__ __forceinline__ void stout_mul(const LatticeComplex<T> left[9],
                                          const LatticeComplex<T> right[9],
                                          LatticeComplex<T> out[9]) {
  for (int row = 0; row < _LAT_C_; ++row) {
    for (int column = 0; column < _LAT_C_; ++column) {
      T real = T(0);
      T imag = T(0);
      for (int inner = 0; inner < _LAT_C_; ++inner) {
        const LatticeComplex<T> &a = left[row * _LAT_C_ + inner];
        const LatticeComplex<T> &b = right[inner * _LAT_C_ + column];
        real += a.real() * b.real() - a.imag() * b.imag();
        imag += a.real() * b.imag() + a.imag() * b.real();
      }
      out[row * _LAT_C_ + column] = LatticeComplex<T>(real, imag);
    }
  }
}

// ---------------------------------------------------------------------------
// Gauge layout.
//
// Every CUDA kernel in this backend reads the parity-compressed gauge field as
//
//   U[parity][colour_row*3+colour_column][direction][x][y][z][t/2]
//
// i.e. flat index ((parity*36 + cc*4 + mu) * lat_xyzt + site) with
// cc = row*3+column (see `get_u`/`give_u_naive` in include/define.h).  That is
// exactly the canonical `[2,3,3,4,X,Y,Z,T/2]` buffer the Python side owns.
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ LatticeComplex<T> *
stout_link(LatticeComplex<T> *base, int parity, int mu, int site,
           int lat_xyzt) {
  return base + (parity * _LAT_CCD_ + mu) * lat_xyzt + site;
}

template <typename T>
__device__ __forceinline__ void stout_load(LatticeComplex<T> matrix[9],
                                           LatticeComplex<T> *base, int parity,
                                           int mu, int site, int lat_xyzt) {
  LatticeComplex<T> *origin = stout_link(base, parity, mu, site, lat_xyzt);
  for (int index = 0; index < _LAT_CC_; ++index) {
    matrix[index] = origin[index * _LAT_D_ * lat_xyzt];
  }
}

template <typename T>
__device__ __forceinline__ void stout_store(LatticeComplex<T> *base,
                                            int parity, int mu, int site,
                                            int lat_xyzt,
                                            const LatticeComplex<T> matrix[9]) {
  LatticeComplex<T> *origin = stout_link(base, parity, mu, site, lat_xyzt);
  for (int index = 0; index < _LAT_CC_; ++index) {
    origin[index * _LAT_D_ * lat_xyzt] = matrix[index];
  }
}

// A^dagger = conj(A)^T -- QUDA's `conj()` in quda_matrix.h, the covariant
// choice (`staple_convention="quda"`).
template <typename T>
__device__ __forceinline__ void stout_adjoint(const LatticeComplex<T> in[9],
                                              LatticeComplex<T> out[9]) {
  for (int row = 0; row < _LAT_C_; ++row) {
    for (int column = 0; column < _LAT_C_; ++column) {
      out[row * _LAT_C_ + column] =
          in[column * _LAT_C_ + row].conj();
    }
  }
}

// Elementwise conj(A) -- the historical KUPL/Torch "legacy" factor.  NOT gauge
// covariant; only produced when the caller asks for it.
template <typename T>
__device__ __forceinline__ void stout_conjugate(const LatticeComplex<T> in[9],
                                                LatticeComplex<T> out[9]) {
  for (int index = 0; index < _LAT_CC_; ++index) {
    out[index] = in[index].conj();
  }
}

// Neighbour site and parity after one hop of `step` (+1 / -1) in `dim`.
//
// Spatial hops flip the parity and keep t/2.  A time hop keeps (x,y,z), so it
// flips the parity and the half-time index moves by the parity of the *full*
// time coordinate:  t = 2*t2 + ((x+y+z)&1 ^ parity), hence
//   +1  ->  t2' = t2 + e,       -1  ->  t2' = t2 + e - 1,   e = ((x+y+z)&1)^parity
// modulo T/2.  This is the same arithmetic as move_forward_t/move_backward_t.
//
// ``raw == 1`` returns the neighbour **without** the local modulo wrap: a
// coordinate of -1 or lat means the link lives on the previous/next rank (or,
// on a non-decomposed axis, is the global periodic image), and
// ``stout_load_at`` decides between the local wrap, the face halo and the
// corner halo.  The parity arithmetic for t uses ``(x + y + z) & 1`` on these
// raw coordinates; that equals the parity of the wrapped site because every
// local extent is even (checked in ``apply_stout_smear``).
template <typename T>
__device__ __forceinline__ void stout_neighbour(int x, int y, int z, int t2,
                                                int parity, int dim, int step,
                                                int lat_x, int lat_y, int lat_z,
                                                int lat_ht, int raw,
                                                int &nx, int &ny,
                                                int &nz, int &nt2, int &np) {
  nx = x;
  ny = y;
  nz = z;
  nt2 = t2;
  np = 1 - parity;
  // ``raw == 0`` (single rank) keeps the historical local modulo wrap, so the
  // single-rank result is bit-identical to the pre-halo kernel even for odd
  // extents.  ``raw == 1`` (decomposed grid) leaves the coordinate at -1/lat
  // so ``stout_load_at`` can pick the face/corner halo; that path requires
  // every local extent to be even (checked in ``apply_stout_smear``).
  if (dim == _X_) {
    nx = x + step;
    if (!raw) {
      if (nx < 0) nx += lat_x;
      if (nx >= lat_x) nx -= lat_x;
    }
  } else if (dim == _Y_) {
    ny = y + step;
    if (!raw) {
      if (ny < 0) ny += lat_y;
      if (ny >= lat_y) ny -= lat_y;
    }
  } else if (dim == _Z_) {
    nz = z + step;
    if (!raw) {
      if (nz < 0) nz += lat_z;
      if (nz >= lat_z) nz -= lat_z;
    }
  } else {
    const int e = ((x + y + z) & 0x01) ^ parity;
    nt2 = t2 + (step > 0 ? e : e - 1);
    if (!raw) {
      if (nt2 < 0) nt2 += lat_ht;
      if (nt2 >= lat_ht) nt2 -= lat_ht;
    }
  }
}

// Link at an arbitrary (possibly out-of-rank) site.  Coordinates are in the
// local parity-compressed frame: ``x,y,z,t2``; an out-of-range coordinate is
// serviced from the 1D/2D halo buffers filled by
// ``LatticeCloverDslash::_make_mpi``.  ``halo.active == 0`` keeps the old
// local-only path for a single rank.
template <typename T>
__device__ __forceinline__ void stout_load_at(
    LatticeComplex<T> matrix[9], LatticeComplex<T> *base,
    const StoutHalo<T> &halo, int x, int y, int z, int t2, int parity,
    int dir, int lat_x, int lat_y, int lat_z, int lat_ht,
    int lat_xyzt) {
  int coord[4] = {x, y, z, t2};
  const int lat[4] = {lat_x, lat_y, lat_z, lat_ht};
  int axis[4];
  int side[4];
  int wrapped = 0;
  for (int a = 0; a < 4; ++a) {
    if (coord[a] < 0) {
      axis[wrapped] = a;
      side[wrapped] = 0;
      coord[a] += lat[a];
      ++wrapped;
    } else if (coord[a] >= lat[a]) {
      axis[wrapped] = a;
      side[wrapped] = 1;
      coord[a] -= lat[a];
      ++wrapped;
    }
  }
  if (wrapped == 0 || !halo.active) {
    const int site = ((coord[0] * lat_y + coord[1]) * lat_z + coord[2])
                         * lat_ht + coord[3];
    stout_load(matrix, base, parity, dir, site, lat_xyzt);
    return;
  }
  if (wrapped == 1) {
    const int a = axis[0];
    const int face_sites = halo.face[a];
    int index = 0;
    if (a == _X_) {
      index = (coord[1] * lat_z + coord[2]) * lat_ht + coord[3];
    } else if (a == _Y_) {
      index = (coord[0] * lat_z + coord[2]) * lat_ht + coord[3];
    } else if (a == _Z_) {
      index = (coord[0] * lat_y + coord[1]) * lat_ht + coord[3];
    } else {
      index = (coord[0] * lat_y + coord[1]) * lat_z + coord[2];
    }
    LatticeComplex<T> *link = halo.recv1[a * 2 + side[0]];
    for (int cc = 0; cc < _LAT_CC_; ++cc) {
      const int component = parity * _LAT_CCD_ + cc * _LAT_D_ + dir;
      matrix[cc] = link[component * face_sites + index];
    }
    return;
  }
  if (wrapped == 2) {
    const int a = axis[0];
    const int b = axis[1];
    int pair = 0;
    if (a == _X_ && b == _Y_) pair = _B_X_B_Y_;
    else if (a == _X_ && b == _Z_) pair = _B_X_B_Z_;
    else if (a == _X_ && b == _T_) pair = _B_X_B_T_;
    else if (a == _Y_ && b == _Z_) pair = _B_Y_B_Z_;
    else if (a == _Y_ && b == _T_) pair = _B_Y_B_T_;
    else if (a == _Z_ && b == _T_) pair = _B_Z_B_T_;
    else {
      pair = -1;
    }
    if (pair >= 0) {
      const int slot = pair + (side[0] ? 1 : 0) + (side[1] ? 2 : 0);
      const int edge_sites = halo.edge[pair / 4];
      int index = 0;
      if (a == _X_ && b == _Y_) index = coord[2] * lat_ht + coord[3];
      else if (a == _X_ && b == _Z_) index = coord[1] * lat_ht + coord[3];
      else if (a == _X_ && b == _T_) index = coord[1] * lat_z + coord[2];
      else if (a == _Y_ && b == _Z_) index = coord[0] * lat_ht + coord[3];
      else if (a == _Y_ && b == _T_) index = coord[0] * lat_z + coord[2];
      else index = coord[0] * lat_y + coord[1];
      LatticeComplex<T> *link = halo.recv2[slot];
      for (int cc = 0; cc < _LAT_CC_; ++cc) {
        const int component = parity * _LAT_CCD_ + cc * _LAT_D_ + dir;
        matrix[cc] = link[component * edge_sites + index];
      }
      return;
    }
  }
  // Three/four simultaneous wraps need a 3D/4D halo; the stout staple never
  // needs one for a single hop, so this is a defensive local fallback.
  const int site = ((coord[0] * lat_y + coord[1]) * lat_z + coord[2])
                       * lat_ht + coord[3];
  stout_load(matrix, base, parity, dir, site, lat_xyzt);
}

// ---------------------------------------------------------------------------
// exp of a traceless Hermitian Q via the Cayley-Hamilton closed form of
// docs/stout_smear.md section 4.  The three coefficients of the polynomial are
// f0/f1/f2 from section 4.3, with:
//   * c1 clamped to >= 1e-15 before c0_max is formed (section 5),
//   * the arccos argument clamped to +-(1-1e-15),
//   * the 9u^2 - w^2 denominator carrying an explicit 1e-15,
//   * the c0 < 0 branch (f0 -> f0*, f1 -> -f1*, f2 -> f2*) -- note f2 follows
//     f0, not f1 (QUDA quda_matrix.h:955-959),
//   * and the small_q Taylor limit (1, i, -1/2) for c1 < 1e-12, which the
//     clamped closed form does NOT reproduce (it returns (2/3, 2i/3, -1/3)
//     and would scale a pure-gauge link by 2/3).
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void
stout_su3_exponential(const LatticeComplex<T> q[9], LatticeComplex<T> out[9]) {
  LatticeComplex<T> square[9];
  LatticeComplex<T> cube[9];
  stout_mul(q, q, square);
  stout_mul(square, q, cube);
  T c0 = T(0);
  for (int color = 0; color < _LAT_C_; ++color) {
    c0 += cube[color * _LAT_C_ + color].real();
  }
  c0 /= T(3);
  T c1 = T(0);
  for (int color = 0; color < _LAT_C_; ++color) {
    c1 += square[color * _LAT_C_ + color].real();
  }
  c1 /= T(2);
  // Torch evaluates `small_q = c1 < 1e-12` on the *unclamped* c1 and applies
  // the Taylor limit before the c0<0 conjugation.
  const bool small_q = c1 < T(1e-12);
  if (c1 < T(1e-15)) c1 = T(1e-15);
  bool negative = c0 < T(0);
  if (negative) c0 = -c0;
  const T c0_max = T(2) * StoutMath<T>::pow_(c1 / T(3), T(1.5));
  T ratio = c0 / c0_max;
  if (ratio < T(-1) + T(1e-15)) ratio = T(-1) + T(1e-15);
  if (ratio > T(1) - T(1e-15)) ratio = T(1) - T(1e-15);
  const T theta = StoutMath<T>::acos_(ratio);
  const T u =
      StoutMath<T>::sqrt_(c1 / T(3)) * StoutMath<T>::cos_(theta / T(3));
  const T w = StoutMath<T>::sqrt_(c1) * StoutMath<T>::sin_(theta / T(3));
  const T u_sq = u * u;
  const T w_sq = w * w;
  const LatticeComplex<T> e_iu(StoutMath<T>::cos_(u), -StoutMath<T>::sin_(u));
  const LatticeComplex<T> e_2iu(StoutMath<T>::cos_(T(2) * u),
                                StoutMath<T>::sin_(T(2) * u));
  const T cos_w = StoutMath<T>::cos_(w);
  T sinc_w = T(1) - w_sq / T(6) *
                        (T(1) - w_sq / T(20) *
                                    (T(1) - w_sq / T(42) * (T(1) - w_sq / T(72))));
  if (w > T(0.05) || w < T(-0.05)) {
    sinc_w = StoutMath<T>::sin_(w) / w;
  }
  const T denominator = T(1) / (T(9) * u_sq - w_sq + T(1e-15));
  // `LatticeComplex<T>` only defines `matrix * scalar`, not `scalar * matrix`,
  // so every product below is written in that order.
  LatticeComplex<T> f0 = (e_2iu * (u_sq - w_sq) +
                          e_iu * LatticeComplex<T>(
                                     T(8) * u_sq * cos_w,
                                     T(2) * u * (T(3) * u_sq + w_sq) * sinc_w)) *
                         denominator;
  LatticeComplex<T> f1 = (e_2iu * (T(2) * u) -
                          e_iu * LatticeComplex<T>(
                                     T(2) * u * cos_w,
                                     -(T(3) * u_sq - w_sq) * sinc_w)) *
                         denominator;
  LatticeComplex<T> f2 =
      (e_2iu - e_iu * LatticeComplex<T>(cos_w, T(3) * u * sinc_w)) *
      denominator;
  if (small_q) {
    f0 = LatticeComplex<T>(T(1), T(0));
    f1 = LatticeComplex<T>(T(0), T(1));
    f2 = LatticeComplex<T>(T(-0.5), T(0));
    // The limit already carries the right sign; the c0<0 map must not touch it
    // (`f1 -> -conj(f1)` would flip it).
    negative = false;
  }
  LatticeComplex<T> g0 = negative ? f0.conj() : f0;
  LatticeComplex<T> g1 = negative ? -f1.conj() : f1;
  LatticeComplex<T> g2 = negative ? f2.conj() : f2;
  for (int row = 0; row < _LAT_C_; ++row) {
    for (int column = 0; column < _LAT_C_; ++column) {
      const int index = row * _LAT_C_ + column;
      out[index] = (row == column ? g0 : LatticeComplex<T>(T(0), T(0))) +
                   g1 * q[index] + g2 * square[index];
    }
  }
}

// ---------------------------------------------------------------------------
// One stout step: U' = exp(iQ) U with Q built from the staple sum.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void stout_smear_step(void *device_out, void *device_in,
                                 void *device_params, StoutHalo<T> halo,
                                 T rho, int dir_ignore, int quda_staple) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int *params = static_cast<int *>(device_params);
  const int lat_x = params[_LAT_X_];
  const int lat_y = params[_LAT_Y_];
  const int lat_z = params[_LAT_Z_];
  const int lat_ht = params[_LAT_T_]; // half extent: LatticeSet::give() halves it
  const int lat_xyzt = params[_LAT_XYZT_]; // half sites
  if (idx >= lat_xyzt * 2) {
    return;
  }
  const int parity = idx / lat_xyzt;
  int site = idx - parity * lat_xyzt;
  int move = lat_y * lat_z * lat_ht;
  const int x = site / move;
  site -= x * move;
  move = lat_z * lat_ht;
  const int y = site / move;
  site -= y * move;
  const int z = site / lat_ht;
  const int t2 = site - z * lat_ht;
  const int site_index = ((x * lat_y + y) * lat_z + z) * lat_ht + t2;

  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(device_out);
  LatticeComplex<T> *in = static_cast<LatticeComplex<T> *>(device_in);

  for (int mu = 0; mu < _LAT_D_; ++mu) {
    LatticeComplex<T> link[9];
    stout_load(link, in, parity, mu, site_index, lat_xyzt);
    if (mu == dir_ignore) {
      // QUDA stoutDim=3 never writes the ignored direction and `_stout.py`
      // restores it from the step input.  Copy explicitly: the c1 clamp makes
      // S_mu = 0 come out as exp(iQ) = 1 + O(1e-8) i, i.e. "S=0 => exp=1" is
      // false at the 1e-8 level and would rotate a link that must be preserved
      // bit for bit.
      stout_store(out, parity, mu, site_index, lat_xyzt, link);
      continue;
    }
    LatticeComplex<T> staple[9];
    for (int index = 0; index < _LAT_CC_; ++index) {
      staple[index] = LatticeComplex<T>(T(0), T(0));
    }
    for (int nu = 0; nu < _LAT_D_; ++nu) {
      if (nu == mu || nu == dir_ignore) {
        continue;
      }
      LatticeComplex<T> first[9];
      LatticeComplex<T> second[9];
      LatticeComplex<T> third[9];
      LatticeComplex<T> product[9];
      LatticeComplex<T> total[9];
      int nx, ny, nz, nt2, np;
      // ---- forward:  U_nu(x) U_mu(x+nu) <third>(x+mu) ----
      {
        stout_load(first, in, parity, nu, site_index, lat_xyzt);
        stout_neighbour<T>(x, y, z, t2, parity, nu, +1, lat_x, lat_y, lat_z,
                           lat_ht, halo.active, nx, ny, nz, nt2, np);
        stout_load_at(second, in, halo, nx, ny, nz, nt2, np, mu,
                      lat_x, lat_y, lat_z, lat_ht, lat_xyzt);
        stout_neighbour<T>(x, y, z, t2, parity, mu, +1, lat_x, lat_y, lat_z,
                           lat_ht, halo.active, nx, ny, nz, nt2, np);
        stout_load_at(third, in, halo, nx, ny, nz, nt2, np, nu,
                      lat_x, lat_y, lat_z, lat_ht, lat_xyzt);
        if (quda_staple) {
          LatticeComplex<T> adjoint[9];
          stout_adjoint(third, adjoint);
          for (int index = 0; index < _LAT_CC_; ++index) {
            third[index] = adjoint[index];
          }
        } else {
          LatticeComplex<T> conjugate[9];
          stout_conjugate(third, conjugate);
          for (int index = 0; index < _LAT_CC_; ++index) {
            third[index] = conjugate[index];
          }
        }
        stout_mul(first, second, product);
        stout_mul(product, third, total);
        for (int index = 0; index < _LAT_CC_; ++index) {
          staple[index] += total[index];
        }
      }
      // ---- backward:  <first>(x-nu) U_mu(x-nu) U_nu(x-nu+mu) ----
      // The leading factor carries the SAME convention as the forward third
      // factor.  Switching only one of them leaves the staple split between
      // conventions (measured 1.6e-01 residual on KUPL).
      {
        stout_neighbour<T>(x, y, z, t2, parity, nu, -1, lat_x, lat_y, lat_z,
                           lat_ht, halo.active, nx, ny, nz, nt2, np);
        stout_load_at(first, in, halo, nx, ny, nz, nt2, np, nu,
                      lat_x, lat_y, lat_z, lat_ht, lat_xyzt);
        if (quda_staple) {
          LatticeComplex<T> adjoint[9];
          stout_adjoint(first, adjoint);
          for (int index = 0; index < _LAT_CC_; ++index) {
            first[index] = adjoint[index];
          }
        } else {
          LatticeComplex<T> conjugate[9];
          stout_conjugate(first, conjugate);
          for (int index = 0; index < _LAT_CC_; ++index) {
            first[index] = conjugate[index];
          }
        }
        stout_load_at(second, in, halo, nx, ny, nz, nt2, np, mu,
                      lat_x, lat_y, lat_z, lat_ht, lat_xyzt);
        int mx, my, mz, mt2, mp;
        stout_neighbour<T>(nx, ny, nz, nt2, np, mu, +1, lat_x, lat_y, lat_z,
                           lat_ht, halo.active, mx, my, mz, mt2, mp);
        stout_load_at(third, in, halo, mx, my, mz, mt2, mp, nu,
                      lat_x, lat_y, lat_z, lat_ht, lat_xyzt);
        stout_mul(first, second, product);
        stout_mul(product, third, total);
        for (int index = 0; index < _LAT_CC_; ++index) {
          staple[index] += total[index];
        }
      }
    }
    // Q = rho * S * U^dagger.  `rotated` must be a DISTINCT buffer from
    // `staple`: every output column reads the whole row S[row][*], so writing
    // the product back into `staple` destroys row `row` while columns 1/2 of
    // that same row are still to be contracted (docs/stout_smear.md 3.3;
    // measured 1.13e-1 on KUPL).
    LatticeComplex<T> rotated[9];
    for (int row = 0; row < _LAT_C_; ++row) {
      for (int column = 0; column < _LAT_C_; ++column) {
        LatticeComplex<T> value(T(0), T(0));
        for (int inner = 0; inner < _LAT_C_; ++inner) {
          value += staple[row * _LAT_C_ + inner] *
                   link[column * _LAT_C_ + inner].conj();
        }
        rotated[row * _LAT_C_ + column] = value * rho;
      }
    }
    // Q <- i/2 (Q^dagger - Q), then remove Tr(Q)/3.
    LatticeComplex<T> traceless[9];
    for (int row = 0; row < _LAT_C_; ++row) {
      for (int column = 0; column < _LAT_C_; ++column) {
        const LatticeComplex<T> difference =
            rotated[column * _LAT_C_ + row].conj() -
            rotated[row * _LAT_C_ + column];
        traceless[row * _LAT_C_ + column] =
            LatticeComplex<T>(T(0), T(0.5)) * difference;
      }
    }
    const LatticeComplex<T> trace = traceless[0] + traceless[_LAT_C_ + 1] +
                                    traceless[2 * _LAT_C_ + 2];
    for (int row = 0; row < _LAT_C_; ++row) {
      for (int column = 0; column < _LAT_C_; ++column) {
        const int index = row * _LAT_C_ + column;
        if (row == column) {
          traceless[index] -= trace / T(3);
        }
      }
    }
    LatticeComplex<T> exponential[9];
    LatticeComplex<T> updated[9];
    stout_su3_exponential(traceless, exponential);
    stout_mul(exponential, link, updated);
    stout_store(out, parity, mu, site_index, lat_xyzt, updated);
  }
}

// ---------------------------------------------------------------------------
// Host side driver.
// ---------------------------------------------------------------------------
template <typename T>
void apply_stout_smear(void *gauge_out, void *gauge_in, void *set_ptr,
                       int nstep, T rho, int dir_ignore, bool quda_staple) {
  LatticeSet<T> *set_ptr_ = static_cast<LatticeSet<T> *>(set_ptr);
  if (gauge_out == nullptr || gauge_in == nullptr || set_ptr_ == nullptr) {
    throw std::runtime_error("stout smearing received a null pointer");
  }
  if (nstep < 0) {
    throw std::runtime_error("stout smearing requires nstep >= 0");
  }
  const int grid_product = set_ptr_->host_params[_GRID_X_] *
                           set_ptr_->host_params[_GRID_Y_] *
                           set_ptr_->host_params[_GRID_Z_] *
                           set_ptr_->host_params[_GRID_T_];
  const bool multi_rank = grid_product != 1;
  if (multi_rank && (set_ptr_->host_params[_LAT_X_] % 2 ||
                     set_ptr_->host_params[_LAT_Y_] % 2 ||
                     set_ptr_->host_params[_LAT_Z_] % 2)) {
    // The halo path leaves a wrapped coordinate at -1/lat and derives the
    // time parity from (x+y+z)&1 on that raw value; both are only valid when
    // every local extent is even (the parity-compressed layout already
    // assumes this).  Refuse instead of silently smearing the wrong links.
    throw std::runtime_error(
        "CUDA stout multi-rank requires even local spatial extents; got "
        "local lattice x/y/z with an odd axis");
  }
  StoutHalo<T> halo{};
  if (multi_rank) {
    for (int i = 0; i < 8; ++i) {
      halo.recv1[i] = static_cast<LatticeComplex<T> *>(
          set_ptr_->device_u_1dim_recv_vec[i]);
    }
    for (int i = 0; i < 24; ++i) {
      halo.recv2[i] = static_cast<LatticeComplex<T> *>(
          set_ptr_->device_u_2dim_recv_vec[i]);
    }
    const int lat_x = set_ptr_->host_params[_LAT_X_];
    const int lat_y = set_ptr_->host_params[_LAT_Y_];
    const int lat_z = set_ptr_->host_params[_LAT_Z_];
    const int lat_ht = set_ptr_->host_params[_LAT_T_];
    halo.face[0] = lat_y * lat_z * lat_ht;
    halo.face[1] = lat_x * lat_z * lat_ht;
    halo.face[2] = lat_x * lat_y * lat_ht;
    halo.face[3] = lat_x * lat_y * lat_z;
    halo.edge[0] = lat_z * lat_ht;  // xy
    halo.edge[1] = lat_y * lat_ht;  // xz
    halo.edge[2] = lat_y * lat_z;   // xt
    halo.edge[3] = lat_x * lat_ht;  // yz
    halo.edge[4] = lat_x * lat_z;   // yt
    halo.edge[5] = lat_x * lat_y;   // zt
    halo.active = 1;
  }
  // dir_ignore outside [0,3] means "ignore nothing" (4D); mirrors QUDA
  // lib/gauge_stout.cpp:18 and _stout.py:27-28.
  const int ignored = (dir_ignore < 0 || dir_ignore > 3) ? -1 : dir_ignore;
  const int lat_xyzt = set_ptr_->host_params[_LAT_XYZT_];
  const size_t elements =
      static_cast<size_t>(lat_xyzt) * 2 * _LAT_CC_ * _LAT_D_;
  if (nstep == 0) {
    if (gauge_out != gauge_in) {
      checkCudaErrors(cudaMemcpyAsync(gauge_out, gauge_in,
                                      elements * sizeof(LatticeComplex<T>),
                                      cudaMemcpyDeviceToDevice,
                                      set_ptr_->stream));
      checkCudaErrors(cudaStreamSynchronize(set_ptr_->stream));
    }
    return;
  }
  checkCudaErrors(cudaStreamSynchronize(set_ptr_->stream));
  // Ping-pong buffer.  `gauge_in` and `gauge_out` may be the same buffer, and
  // even when they are not, the step must not read links it has already
  // overwritten.  With one scratch buffer the sequence is
  //   step 0: in -> scratch, step 1: scratch -> out, step 2: out -> scratch, ...
  // which needs at most one extra copy at the end for an even nstep.
  void *scratch = nullptr;
  checkCudaErrors(cudaMallocAsync(&scratch, elements * sizeof(LatticeComplex<T>),
                                  set_ptr_->stream));
  const int total = lat_xyzt * 2;
  dim3 gridDim((total + set_ptr_->blockDim.x - 1) / set_ptr_->blockDim.x);
  // `gauge_out` and `gauge_in` may legitimately be the same buffer, and even
  // when they are not, a step must not read links it has already overwritten.
  // One scratch buffer is enough: alternate scratch <-> out so that the final
  // step lands in `gauge_out` whenever nstep is odd, and start on `scratch`
  // when the caller passed an aliased pair or an even nstep.
  const bool in_place = (gauge_out == gauge_in);
  void *source = gauge_in;
  void *target = (in_place || (nstep % 2 == 0)) ? scratch : gauge_out;
  LatticeCloverDslash<T> halo_maker;
  if (multi_rank) {
    halo_maker.give(set_ptr_);
  }
  for (int step = 0; step < nstep; ++step) {
    if (multi_rank) {
      // Fill the same u_1dim/u_2dim gauge halos dslash uses, without paying
      // for a Clover term: the kernel reads the face/corner links directly.
      halo_maker._make_mpi(source, false);
    }
    stout_smear_step<T><<<gridDim, set_ptr_->blockDim, 0, set_ptr_->stream>>>(
        target, source, set_ptr_->device_params, halo, rho, ignored,
        quda_staple ? 1 : 0);
    checkCudaErrors(cudaGetLastError());
    source = target;
    target = (target == scratch) ? gauge_out : scratch;
  }
  if (source != gauge_out) {
    checkCudaErrors(cudaMemcpyAsync(gauge_out, source,
                                    elements * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice,
                                    set_ptr_->stream));
  }
  checkCudaErrors(cudaStreamSynchronize(set_ptr_->stream));
  checkCudaErrors(cudaFreeAsync(scratch, set_ptr_->stream));
  checkCudaErrors(cudaStreamSynchronize(set_ptr_->stream));
  checkCudaErrors(cudaGetLastError());
}

//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void stout_smear_step<double>(void *device_out,
                                                  void *device_in,
                                                  void *device_params,
                                                  StoutHalo<double> halo,
                                                  double rho, int dir_ignore,
                                                  int quda_staple);
template void apply_stout_smear<double>(void *gauge_out, void *gauge_in,
                                        void *set_ptr, int nstep, double rho,
                                        int dir_ignore, bool quda_staple);
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void stout_smear_step<float>(void *device_out,
                                                 void *device_in,
                                                 void *device_params,
                                                 StoutHalo<float> halo,
                                                 float rho, int dir_ignore,
                                                 int quda_staple);
template void apply_stout_smear<float>(void *gauge_out, void *gauge_in,
                                       void *set_ptr, int nstep, float rho,
                                       int dir_ignore, bool quda_staple);
} // namespace qcu
