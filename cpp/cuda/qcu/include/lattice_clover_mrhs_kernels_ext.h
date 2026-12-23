#ifndef _LATTICE_CLOVER_MRHS_KERNELS_EXT_H
#define _LATTICE_CLOVER_MRHS_KERNELS_EXT_H
// Batch Clover, vector, dot, and mixed-grid transfer kernels (2026-12-21).
// Layout for every batch vector is [n_rhs][vec_size] contiguous.  Channel
// layout inside one vector remains the native [12, lat_xyzt] order used by
// wilson_dslash.cu and clover_dslash_single.cu so no host transpose is needed.
namespace qcu {
template <typename T>
__global__ void mrhs_clover_give_batch(
    const void *__restrict__ device_clover, const void *device_src,
    void *device_dest, int n_rhs, long long vec_stride, int lat_xyzt,
    bool block_diagonal) {
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int b = static_cast<int>(threadIdx.x) % n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block +
                  static_cast<int>(threadIdx.x) / n_rhs;
  if (idx >= lat_xyzt) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride);
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(device_src) + base;
  LatticeComplex<T> *dst = static_cast<LatticeComplex<T> *>(device_dest) + base;
  LatticeComplex<T> s[_LAT_SC_];
#pragma unroll
  for (int i = 0; i < _LAT_SC_; ++i) s[i] = src[i * lat_xyzt + idx];
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int begin = block_diagonal ? (row / 6) * 6 : 0;
    const int end = block_diagonal ? begin + 6 : _LAT_SC_;
    LatticeComplex<T> value(0.0, 0.0);
    for (int col = begin; col < end; ++col) {
      value += clover[(row * _LAT_SC_ + col) * lat_xyzt] * s[col];
    }
    dst[row * lat_xyzt + idx] = value;
  }
}

// dst = A_clover * src - scale * subtract (same arithmetic as
// give_clover_with_subtract / give_clover_subtract_block).
template <typename T>
__global__ void mrhs_clover_subtract_batch(
    const void *device_clover, const void *device_src,
    const void *device_subtract, void *device_dest, T scale, int n_rhs,
    long long vec_stride, int lat_xyzt, bool block_diagonal) {
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int b = static_cast<int>(threadIdx.x) % n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block +
                  static_cast<int>(threadIdx.x) / n_rhs;
  if (idx >= lat_xyzt) return;
  const LatticeComplex<T> *clover =
      static_cast<const LatticeComplex<T> *>(device_clover) + idx;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride);
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(device_src) + base;
  const LatticeComplex<T> *sub =
      static_cast<const LatticeComplex<T> *>(device_subtract) + base;
  LatticeComplex<T> *dst = static_cast<LatticeComplex<T> *>(device_dest) + base;
  LatticeComplex<T> s[_LAT_SC_];
#pragma unroll
  for (int i = 0; i < _LAT_SC_; ++i) s[i] = src[i * lat_xyzt + idx];
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int begin = block_diagonal ? (row / 6) * 6 : 0;
    const int end = block_diagonal ? begin + 6 : _LAT_SC_;
    LatticeComplex<T> value(0.0, 0.0);
    for (int col = begin; col < end; ++col) {
      value += clover[(row * _LAT_SC_ + col) * lat_xyzt] * s[col];
    }
    dst[row * lat_xyzt + idx] = value - sub[row * lat_xyzt + idx] * scale;
  }
}

template <typename T>
__global__ void mrhs_axpy_batch_kernel(LatticeComplex<T> *y,
                                       const LatticeComplex<T> *x,
                                       const LatticeComplex<T> *alpha,
                                       int n_rhs, size_t n) {
  const int b = blockIdx.y;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_rhs || i >= n) return;
  const size_t idx = static_cast<size_t>(b) * n + i;
  y[idx] += alpha[b] * x[idx];
}

template <typename T>
__global__ void mrhs_axpy_scalar_batch_kernel(LatticeComplex<T> *y,
                                              const LatticeComplex<T> *x,
                                              LatticeComplex<T> alpha,
                                              size_t total) {
  const size_t stride =
      static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    y[i] += alpha * x[i];
  }
}

template <typename T>
__global__ void mrhs_scale_batch_kernel(LatticeComplex<T> *y,
                                        const LatticeComplex<T> *scale,
                                        int n_rhs, size_t n) {
  const int b = blockIdx.y;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_rhs || i >= n) return;
  const size_t idx = static_cast<size_t>(b) * n + i;
  y[idx] = y[idx] * scale[b];
}

template <typename T>
__global__ void mrhs_scale_scalar_kernel(LatticeComplex<T> *y, T scale,
                                         size_t total) {
  const size_t stride =
      static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    y[i] = y[i] * scale;
  }
}

template <typename T>
__global__ void mrhs_diff_batch_kernel(LatticeComplex<T> *dst,
                                       const LatticeComplex<T> *a,
                                       const LatticeComplex<T> *b,
                                       size_t total) {
  const size_t stride =
      static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    dst[i] = a[i] - b[i];
  }
}

template <typename T>
__global__ void mrhs_axpy_diff_batch_kernel(LatticeComplex<T> *dst,
                                            const LatticeComplex<T> *base,
                                            const LatticeComplex<T> *other,
                                            LatticeComplex<T> alpha,
                                            size_t total) {
  const size_t stride =
      static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    dst[i] = base[i] - alpha * other[i];
  }
}

// x[b] += sum_{k < cols} coeff[b * coeff_stride + k] * zbasis[k][b].
template <typename T>
__global__ void mrhs_linear_combination_batch_kernel(
    LatticeComplex<T> *x, const LatticeComplex<T> *zbasis,
    const LatticeComplex<T> *coeff, int n_rhs, int cols, int coeff_stride,
    size_t n) {
  const int b = blockIdx.y;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_rhs || i >= n) return;
  LatticeComplex<T> sum(0.0, 0.0);
  for (int k = 0; k < cols; ++k) {
    const size_t zidx =
        (static_cast<size_t>(k) * static_cast<size_t>(n_rhs) +
         static_cast<size_t>(b)) * n + i;
    sum += coeff[b * coeff_stride + k] * zbasis[zidx];
  }
  x[static_cast<size_t>(b) * n + i] += sum;
}

template <typename T>
__global__ void mrhs_coarse_update_batch_kernel(
    LatticeComplex<T> *x, LatticeComplex<T> *r,
    const LatticeComplex<T> *p, const LatticeComplex<T> *s,
    const LatticeComplex<T> *t, const LatticeComplex<T> *alpha,
    const LatticeComplex<T> *omega, int n_rhs, size_t n) {
  const int b = blockIdx.y;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_rhs || i >= n) return;
  const size_t idx = static_cast<size_t>(b) * n + i;
  const LatticeComplex<T> a = alpha[b];
  const LatticeComplex<T> o = omega[b];
  x[idx] += a * p[idx];
  x[idx] += o * s[idx];
  r[idx] = s[idx] - o * t[idx];
}

// Compact Hermitian 6x6 block-diagonal Clover (36 complex/site) batch
// kernels.  The entry decoding matches compact_clover_entry in
// clover_dslash_single.cu exactly; these kernels halve the per-site Clover
// matrix traffic relative to the raw block-diagonal layout in the hot
// standalone BiCGStab iteration.
template <typename T>
__device__ __forceinline__ LatticeComplex<T> mrhs_compact_clover_entry(
    const LatticeComplex<T> *base, int lat_xyzt, int block, int r, int c) {
  if (r == c) {
    const LatticeComplex<T> packed = base[(block * 18 + (r >> 1)) * lat_xyzt];
    return LatticeComplex<T>((r & 1) ? packed._data.y : packed._data.x,
                             static_cast<T>(0));
  }
  if (r < c) {
    const int off = 3 + r * 5 - (r * (r - 1)) / 2 + (c - r - 1);
    return base[(block * 18 + off) * lat_xyzt];
  }
  const int off = 3 + c * 5 - (c * (c - 1)) / 2 + (r - c - 1);
  return base[(block * 18 + off) * lat_xyzt].conj();
}

template <typename T>
__global__ void mrhs_clover_compact_give_batch(
    const LatticeComplex<T> *__restrict__ clover,
    const LatticeComplex<T> *src, LatticeComplex<T> *dst, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int b = static_cast<int>(threadIdx.x) % n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block +
                  static_cast<int>(threadIdx.x) / n_rhs;
  if (idx >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride);
  const LatticeComplex<T> *sb = src + base;
  LatticeComplex<T> *db = dst + base;
  LatticeComplex<T> s[_LAT_SC_];
#pragma unroll
  for (int i = 0; i < _LAT_SC_; ++i) s[i] = sb[i * lat_xyzt + idx];
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += mrhs_compact_clover_entry<T>(clover + idx, lat_xyzt, block, r, c) *
               s[block * 6 + c];
    }
    db[row * lat_xyzt + idx] = value;
  }
}

// dest = base_in - scale * (A^{-1} * subtract) in one pass.
template <typename T>
__global__ void mrhs_clover_compact_inv_subtract_batch(
    const LatticeComplex<T> *__restrict__ clover,
    const LatticeComplex<T> *__restrict__ base_in,
    const LatticeComplex<T> *__restrict__ subtract,
    LatticeComplex<T> *__restrict__ dst, T scale, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int b = static_cast<int>(threadIdx.x) % n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block +
                  static_cast<int>(threadIdx.x) / n_rhs;
  if (idx >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride);
  const LatticeComplex<T> *bb = base_in + base;
  const LatticeComplex<T> *sub = subtract + base;
  LatticeComplex<T> *db = dst + base;
  LatticeComplex<T> s[_LAT_SC_];
#pragma unroll
  for (int i = 0; i < _LAT_SC_; ++i) s[i] = sub[i * lat_xyzt + idx];
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += mrhs_compact_clover_entry<T>(clover + idx, lat_xyzt, block, r, c) *
               s[block * 6 + c];
    }
    db[row * lat_xyzt + idx] = bb[row * lat_xyzt + idx] - value * scale;
  }
}

// dst = A_clover * src - scale * subtract using the compact Hermitian 6x6
// block-diagonal layout (same arithmetic order as mrhs_clover_subtract_batch).
template <typename T>
__global__ void mrhs_clover_compact_multiply_subtract_batch(
    const LatticeComplex<T> *__restrict__ clover,
    const LatticeComplex<T> *__restrict__ src,
    const LatticeComplex<T> *__restrict__ subtract,
    LatticeComplex<T> *__restrict__ dst, T scale, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  if (n_rhs <= 0 || static_cast<int>(blockDim.x) < n_rhs) return;
  const int sites_per_block = static_cast<int>(blockDim.x) / n_rhs;
  if (sites_per_block <= 0 ||
      static_cast<int>(threadIdx.x) >= sites_per_block * n_rhs)
    return;
  const int b = static_cast<int>(threadIdx.x) % n_rhs;
  const int idx = static_cast<int>(blockIdx.x) * sites_per_block +
                  static_cast<int>(threadIdx.x) / n_rhs;
  if (idx >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride);
  const LatticeComplex<T> *sb = src + base;
  const LatticeComplex<T> *sub = subtract + base;
  LatticeComplex<T> *db = dst + base;
  LatticeComplex<T> s[_LAT_SC_];
#pragma unroll
  for (int i = 0; i < _LAT_SC_; ++i) s[i] = sb[i * lat_xyzt + idx];
#pragma unroll
  for (int row = 0; row < _LAT_SC_; ++row) {
    const int block = row / 6;
    const int r = row - block * 6;
    LatticeComplex<T> value(0.0, 0.0);
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      value += mrhs_compact_clover_entry<T>(clover + idx, lat_xyzt, block, r, c) *
               s[block * 6 + c];
    }
    db[row * lat_xyzt + idx] =
        value - sub[row * lat_xyzt + idx] * scale;
  }
}

// Standalone Clover BiCGStab batch recurrence kernels.  Per-RHS scalar
// coefficients live in device arrays [n_rhs]; arithmetic order mirrors
// bistabcg_give_p/s/r_x as closely as a batched kernel allows.
template <typename T>
__global__ void mrhs_bicgstab_p_batch_kernel(
    LatticeComplex<T> *__restrict__ p, const LatticeComplex<T> *__restrict__ r,
    const LatticeComplex<T> *__restrict__ v,
    const LatticeComplex<T> *__restrict__ beta,
    const LatticeComplex<T> *__restrict__ omega, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  const int b = blockIdx.y;
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_rhs || site >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride) +
                      static_cast<size_t>(site);
  LatticeComplex<T> *pp = p + base;
  const LatticeComplex<T> *rr = r + base;
  const LatticeComplex<T> *vv = v + base;
  const LatticeComplex<T> beta_v = beta[b];
  const LatticeComplex<T> omega_v = omega[b];
  for (int i = 0; i < _LAT_SC_ * lat_xyzt; i += lat_xyzt)
    pp[i] = rr[i] + (pp[i] - vv[i] * omega_v) * beta_v;
}

template <typename T>
__global__ void mrhs_bicgstab_s_batch_kernel(
    LatticeComplex<T> *__restrict__ s, const LatticeComplex<T> *__restrict__ r,
    const LatticeComplex<T> *__restrict__ v,
    const LatticeComplex<T> *__restrict__ alpha, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  const int b = blockIdx.y;
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_rhs || site >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride) +
                      static_cast<size_t>(site);
  LatticeComplex<T> *ss = s + base;
  const LatticeComplex<T> *rr = r + base;
  const LatticeComplex<T> *vv = v + base;
  const LatticeComplex<T> alpha_v = alpha[b];
  for (int i = 0; i < _LAT_SC_ * lat_xyzt; i += lat_xyzt)
    ss[i] = rr[i] - vv[i] * alpha_v;
}

template <typename T>
__global__ void mrhs_bicgstab_rx_batch_kernel(
    LatticeComplex<T> *__restrict__ r, LatticeComplex<T> *__restrict__ x,
    const LatticeComplex<T> *__restrict__ p,
    const LatticeComplex<T> *__restrict__ s,
    const LatticeComplex<T> *__restrict__ t,
    const LatticeComplex<T> *__restrict__ alpha,
    const LatticeComplex<T> *__restrict__ omega, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  const int b = blockIdx.y;
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_rhs || site >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride) +
                      static_cast<size_t>(site);
  LatticeComplex<T> *rr = r + base;
  LatticeComplex<T> *xx = x + base;
  const LatticeComplex<T> *pp = p + base;
  const LatticeComplex<T> *ss = s + base;
  const LatticeComplex<T> *tt = t + base;
  const LatticeComplex<T> alpha_v = alpha[b];
  const LatticeComplex<T> omega_v = omega[b];
  for (int i = 0; i < _LAT_SC_ * lat_xyzt; i += lat_xyzt) {
    rr[i] = ss[i] - tt[i] * omega_v;
    xx[i] = xx[i] + pp[i] * alpha_v + ss[i] * omega_v;
  }
}

// Mixed-precision fused BiCGStab update: c64 residual/direction vectors with
// the c128 solution accumulator, matching bistabcg_give_r_x_mixed arithmetic.
template <typename T, typename ScalarT>
__global__ void mrhs_bicgstab_rx_mixed_batch_kernel(
    LatticeComplex<ScalarT> *__restrict__ r,
    LatticeComplex<T> *__restrict__ x,
    const LatticeComplex<ScalarT> *__restrict__ p,
    const LatticeComplex<ScalarT> *__restrict__ s,
    const LatticeComplex<ScalarT> *__restrict__ t,
    const LatticeComplex<ScalarT> *__restrict__ alpha,
    const LatticeComplex<ScalarT> *__restrict__ omega, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  const int b = blockIdx.y;
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_rhs || site >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride) +
                      static_cast<size_t>(site);
  LatticeComplex<ScalarT> *rr = r + base;
  LatticeComplex<T> *xx = x + base;
  const LatticeComplex<ScalarT> *pp = p + base;
  const LatticeComplex<ScalarT> *ss = s + base;
  const LatticeComplex<ScalarT> *tt = t + base;
  const LatticeComplex<ScalarT> alpha_s = alpha[b];
  const LatticeComplex<ScalarT> omega_s = omega[b];
  const LatticeComplex<T> alpha_v(static_cast<T>(alpha_s._data.x),
                                  static_cast<T>(alpha_s._data.y));
  const LatticeComplex<T> omega_v(static_cast<T>(omega_s._data.x),
                                  static_cast<T>(omega_s._data.y));
  for (int i = 0; i < _LAT_SC_ * lat_xyzt; i += lat_xyzt) {
    rr[i] = ss[i] - tt[i] * omega_s;
    const LatticeComplex<T> p_v(static_cast<T>(pp[i]._data.x),
                                static_cast<T>(pp[i]._data.y));
    const LatticeComplex<T> s_v(static_cast<T>(ss[i]._data.x),
                                static_cast<T>(ss[i]._data.y));
    xx[i] = xx[i] + p_v * alpha_v + s_v * omega_v;
  }
}

template <typename T>
__global__ void mrhs_mr_give_alpha_batch_kernel(
    const LatticeComplex<T> *num, const LatticeComplex<T> *den,
    LatticeComplex<T> *alpha, int n_rhs) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_rhs) return;
  const T d = den[b].real();
  LatticeComplex<T> a(0.0, 0.0);
  const bool bad = mg_bad<T>(num[b].real(), num[b].imag()) ||
                   mg_bad<T>(den[b].real(), den[b].imag()) ||
                   d <= static_cast<T>(1e-30);
  if (!bad) {
    a = num[b] / LatticeComplex<T>(d, static_cast<T>(0));
    if (mg_bad<T>(a.real(), a.imag()))
      a = LatticeComplex<T>(0.0, 0.0);
  }
  alpha[b] = a;
}

// MR update: x += alpha * r; r -= alpha * v, with per-RHS alpha.
template <typename T>
__global__ void mrhs_mr_update_batch_kernel(
    LatticeComplex<T> *__restrict__ x, LatticeComplex<T> *__restrict__ r,
    const LatticeComplex<T> *__restrict__ v,
    const LatticeComplex<T> *__restrict__ alpha, int n_rhs,
    long long vec_stride, int lat_xyzt) {
  const int b = blockIdx.y;
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= n_rhs || site >= lat_xyzt) return;
  const size_t base = static_cast<size_t>(b) *
                      static_cast<size_t>(vec_stride) +
                      static_cast<size_t>(site);
  LatticeComplex<T> *xx = x + base;
  LatticeComplex<T> *rr = r + base;
  const LatticeComplex<T> *vv = v + base;
  const LatticeComplex<T> a = alpha[b];
  for (int i = 0; i < _LAT_SC_ * lat_xyzt; i += lat_xyzt) {
    xx[i] += a * rr[i];
    rr[i] -= a * vv[i];
  }
}

template <typename T>
__global__ void mrhs_dot_batch_kernel(const LatticeComplex<T> *a,
                                      const LatticeComplex<T> *b,
                                      LatticeComplex<T> *partials, int n,
                                      int nblocks, int n_rhs) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared[256];
  const int b_idx = blockIdx.y;
  const int tid = threadIdx.x;
  const LatticeComplex<T> *av =
      a + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  const LatticeComplex<T> *bv =
      b + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  LatticeComplex<T> sum(0.0, 0.0);
  for (int i = blockIdx.x * blockDim.x + tid; i < n;
       i += nblocks * blockDim.x) {
    sum += av[i].conj() * bv[i];
  }
  shared[tid].x = sum.real();
  shared[tid].y = sum.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared[tid].x += shared[tid + s].x;
      shared[tid].y += shared[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0)
    partials[static_cast<size_t>(b_idx) * nblocks + blockIdx.x] =
        LatticeComplex<T>(shared[0].x, shared[0].y);
}

template <typename T>
__global__ void mrhs_dot_pair_batch_kernel(
    const LatticeComplex<T> *left, const LatticeComplex<T> *right0,
    const LatticeComplex<T> *right1, LatticeComplex<T> *partials0,
    LatticeComplex<T> *partials1, int n, int nblocks, int n_rhs) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[256];
  __shared__ complex_data shared1[256];
  const int b_idx = blockIdx.y;
  const int tid = threadIdx.x;
  const LatticeComplex<T> *lv =
      left + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  const LatticeComplex<T> *r0 =
      right0 + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  const LatticeComplex<T> *r1 =
      right1 + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  LatticeComplex<T> sum0(0.0, 0.0), sum1(0.0, 0.0);
  for (int i = blockIdx.x * blockDim.x + tid; i < n;
       i += nblocks * blockDim.x) {
    const LatticeComplex<T> c = lv[i].conj();
    sum0 += c * r0[i];
    sum1 += c * r1[i];
  }
  shared0[tid].x = sum0.real();
  shared0[tid].y = sum0.imag();
  shared1[tid].x = sum1.real();
  shared1[tid].y = sum1.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared0[tid].x += shared0[tid + s].x;
      shared0[tid].y += shared0[tid + s].y;
      shared1[tid].x += shared1[tid + s].x;
      shared1[tid].y += shared1[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const size_t off = static_cast<size_t>(b_idx) * nblocks + blockIdx.x;
    partials0[off] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    partials1[off] = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}

// Pair dot specialized for right1 == left (the production <t,s>/<t,t> and
// <v,r>/<v,v> patterns): loads left once and reuses it for both products,
// avoiding a redundant full-vector read while keeping the accumulation order.
template <typename T>
__global__ void mrhs_dot_pair_self_batch_kernel(
    const LatticeComplex<T> *left, const LatticeComplex<T> *right0,
    LatticeComplex<T> *partials0, LatticeComplex<T> *partials1, int n,
    int nblocks, int n_rhs) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[256];
  __shared__ complex_data shared1[256];
  const int b_idx = blockIdx.y;
  const int tid = threadIdx.x;
  const LatticeComplex<T> *lv =
      left + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  const LatticeComplex<T> *r0 =
      right0 + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  LatticeComplex<T> sum0(0.0, 0.0), sum1(0.0, 0.0);
  for (int i = blockIdx.x * blockDim.x + tid; i < n;
       i += nblocks * blockDim.x) {
    const LatticeComplex<T> lv_val = lv[i];
    const LatticeComplex<T> c = lv_val.conj();
    sum0 += c * r0[i];
    sum1 += c * lv_val;
  }
  shared0[tid].x = sum0.real();
  shared0[tid].y = sum0.imag();
  shared1[tid].x = sum1.real();
  shared1[tid].y = sum1.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared0[tid].x += shared0[tid + s].x;
      shared0[tid].y += shared0[tid + s].y;
      shared1[tid].x += shared1[tid + s].x;
      shared1[tid].y += shared1[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const size_t poff = static_cast<size_t>(b_idx) * nblocks + blockIdx.x;
    partials0[poff] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    partials1[poff] = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}

// Specialized rho/norm pair: <left0, right> and <right, right>, reading
// right once instead of twice.
template <typename T>
__global__ void mrhs_dot_rho_norm_batch_kernel(
    const LatticeComplex<T> *left0, const LatticeComplex<T> *right,
    LatticeComplex<T> *partials0, LatticeComplex<T> *partials1, int n,
    int nblocks, int n_rhs) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[256];
  __shared__ complex_data shared1[256];
  const int b_idx = blockIdx.y;
  const int tid = threadIdx.x;
  const LatticeComplex<T> *l0 =
      left0 + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  const LatticeComplex<T> *rv =
      right + static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  LatticeComplex<T> sum0(0.0, 0.0), sum1(0.0, 0.0);
  for (int i = blockIdx.x * blockDim.x + tid; i < n;
       i += nblocks * blockDim.x) {
    const LatticeComplex<T> r = rv[i];
    sum0 += l0[i].conj() * r;
    sum1 += r.conj() * r;
  }
  shared0[tid].x = sum0.real();
  shared0[tid].y = sum0.imag();
  shared1[tid].x = sum1.real();
  shared1[tid].y = sum1.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared0[tid].x += shared0[tid + s].x;
      shared0[tid].y += shared0[tid + s].y;
      shared1[tid].x += shared1[tid + s].x;
      shared1[tid].y += shared1[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const size_t poff = static_cast<size_t>(b_idx) * nblocks + blockIdx.x;
    partials0[poff] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    partials1[poff] = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}

// Two independent batched dots (different left and right operands) with a
// single block reduction; used for rho=<r_tilde,r> and norm2=<r,r>.
template <typename T>
__global__ void mrhs_dot_two_batch_kernel(
    const LatticeComplex<T> *left0, const LatticeComplex<T> *right0,
    const LatticeComplex<T> *left1, const LatticeComplex<T> *right1,
    LatticeComplex<T> *partials0, LatticeComplex<T> *partials1, int n,
    int nblocks, int n_rhs) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[256];
  __shared__ complex_data shared1[256];
  const int b_idx = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t off = static_cast<size_t>(b_idx) * static_cast<size_t>(n);
  const LatticeComplex<T> *l0 = left0 + off;
  const LatticeComplex<T> *r0 = right0 + off;
  const LatticeComplex<T> *l1 = left1 + off;
  const LatticeComplex<T> *r1 = right1 + off;
  LatticeComplex<T> sum0(0.0, 0.0), sum1(0.0, 0.0);
  for (int i = blockIdx.x * blockDim.x + tid; i < n;
       i += nblocks * blockDim.x) {
    sum0 += l0[i].conj() * r0[i];
    sum1 += l1[i].conj() * r1[i];
  }
  shared0[tid].x = sum0.real();
  shared0[tid].y = sum0.imag();
  shared1[tid].x = sum1.real();
  shared1[tid].y = sum1.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared0[tid].x += shared0[tid + s].x;
      shared0[tid].y += shared0[tid + s].y;
      shared1[tid].x += shared1[tid + s].x;
      shared1[tid].y += shared1[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const size_t poff = static_cast<size_t>(b_idx) * nblocks + blockIdx.x;
    partials0[poff] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    partials1[poff] = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}

template <typename T>
__global__ void mrhs_dot_reduce_batch_kernel(
    const LatticeComplex<T> *partials, LatticeComplex<T> *result, int nblocks,
    int n_rhs) {
  const int b = blockIdx.x;
  if (b >= n_rhs) return;
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared[256];
  const int tid = threadIdx.x;
  LatticeComplex<T> sum(0.0, 0.0);
  const LatticeComplex<T> *src =
      partials + static_cast<size_t>(b) * nblocks;
  for (int i = tid; i < nblocks; i += blockDim.x) sum += src[i];
  shared[tid].x = sum.real();
  shared[tid].y = sum.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared[tid].x += shared[tid + s].x;
      shared[tid].y += shared[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0) result[b] = LatticeComplex<T>(shared[0].x, shared[0].y);
}

template <typename T>
__global__ void mrhs_dot_pair_reduce_batch_kernel(
    const LatticeComplex<T> *partials0, const LatticeComplex<T> *partials1,
    LatticeComplex<T> *result0, LatticeComplex<T> *result1, int nblocks,
    int n_rhs) {
  const int b = blockIdx.x;
  if (b >= n_rhs) return;
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[256];
  __shared__ complex_data shared1[256];
  const int tid = threadIdx.x;
  LatticeComplex<T> sum0(0.0, 0.0), sum1(0.0, 0.0);
  const size_t off = static_cast<size_t>(b) * nblocks;
  for (int i = tid; i < nblocks; i += blockDim.x) {
    sum0 += partials0[off + i];
    sum1 += partials1[off + i];
  }
  shared0[tid].x = sum0.real();
  shared0[tid].y = sum0.imag();
  shared1[tid].x = sum1.real();
  shared1[tid].y = sum1.imag();
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared0[tid].x += shared0[tid + s].x;
      shared0[tid].y += shared0[tid + s].y;
      shared1[tid].x += shared1[tid + s].x;
      shared1[tid].y += shared1[tid + s].y;
    }
    __syncthreads();
  }
  if (tid == 0) {
    result0[b] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    result1[b] = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}

template <typename Dst, typename Src>
__global__ void mrhs_cast_batch_kernel(LatticeComplex<Dst> *dst,
                                       const LatticeComplex<Src> *src,
                                       size_t total) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    dst[i] = LatticeComplex<Dst>(static_cast<Dst>(src[i].real()),
                                 static_cast<Dst>(src[i].imag()));
  }
}

__device__ inline size_t mrhs_null_index(
    int E_idx, int e_idx, int ix_f, int iy_f, int iz_f, int it_f, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
  const int ix_c = ix_f / bx, iy_c = iy_f / by;
  const int iz_c = iz_f / bz, it_c = it_f / bt;
  const int dx = ix_f - ix_c * bx, dy = iy_f - iy_c * by;
  const int dz = iz_f - iz_c * bz, dt = it_f - it_c * bt;
  size_t idx = static_cast<size_t>(E_idx);
  idx = idx * static_cast<size_t>(e) + static_cast<size_t>(e_idx);
  idx = idx * static_cast<size_t>(Xc) + static_cast<size_t>(ix_c);
  idx = idx * static_cast<size_t>(bx) + static_cast<size_t>(dx);
  idx = idx * static_cast<size_t>(Yc) + static_cast<size_t>(iy_c);
  idx = idx * static_cast<size_t>(by) + static_cast<size_t>(dy);
  idx = idx * static_cast<size_t>(Zc) + static_cast<size_t>(iz_c);
  idx = idx * static_cast<size_t>(bz) + static_cast<size_t>(dz);
  idx = idx * static_cast<size_t>(Tc) + static_cast<size_t>(it_c);
  idx = idx * static_cast<size_t>(bt) + static_cast<size_t>(dt);
  return idx;
}

template <typename Out, typename In>
__device__ inline LatticeComplex<Out> mrhs_cast_complex(
    const LatticeComplex<In> &value) {
  return LatticeComplex<Out>(static_cast<Out>(value.real()),
                             static_cast<Out>(value.imag()));
}

template <typename Out, typename In>
__global__ void mrhs_restrict_batch_kernel(
    void *coarse_out, const void *fine_in, const void *null_vecs, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int n_rhs, long long fine_stride, long long coarse_stride) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int coarse_vol = Xc * Yc * Zc * Tc;
  const int total_output = E * coarse_vol;
  if (global_idx >= total_output) return;
  const int E_idx = global_idx / coarse_vol;
  int rest = global_idx - E_idx * coarse_vol;
  const int ix_c = rest / (Yc * Zc * Tc);
  rest -= ix_c * (Yc * Zc * Tc);
  const int iy_c = rest / (Zc * Tc);
  rest -= iy_c * (Zc * Tc);
  const int iz_c = rest / Tc;
  const int it_c = rest - iz_c * Tc;
  const int x = Xf / Xc, y = Yf / Yc, z = Zf / Zc, t = Tf / Tc;
  const int fine_vol = Xf * Yf * Zf * Tf;
  const int stride_YfZfTf = Yf * Zf * Tf;
  const int stride_ZfTf = Zf * Tf;
  const int fine_start = ix_c * x * stride_YfZfTf + iy_c * y * stride_ZfTf +
                         iz_c * z * Tf + it_c * t;
  const LatticeComplex<Out> *nv =
      static_cast<const LatticeComplex<Out> *>(null_vecs);
  const LatticeComplex<In> *fine_base =
      static_cast<const LatticeComplex<In> *>(fine_in);
  LatticeComplex<Out> *coarse_base =
      static_cast<LatticeComplex<Out> *>(coarse_out);
  // Affine null-vector index strides matching mrhs_null_index; replacing the
  // per-site division-heavy helper inside the 4D block loop removes ~53M
  // integer index evaluations per tile while preserving the exact element map.
  const size_t nv_bt = 1;
  const size_t nv_tc = static_cast<size_t>(t) * nv_bt;
  const size_t nv_bz = static_cast<size_t>(Tc) * nv_tc;
  const size_t nv_zc = static_cast<size_t>(z) * nv_bz;
  const size_t nv_by = static_cast<size_t>(Zc) * nv_zc;
  const size_t nv_yc = static_cast<size_t>(y) * nv_by;
  const size_t nv_bx = static_cast<size_t>(Yc) * nv_yc;
  const size_t nv_xc = static_cast<size_t>(x) * nv_bx;
  const size_t nv_e = static_cast<size_t>(Xc) * nv_xc;
  const size_t nv_E = static_cast<size_t>(e) * nv_e;
  const size_t nv_block_base = static_cast<size_t>(E_idx) * nv_E +
                               static_cast<size_t>(ix_c) * nv_xc +
                               static_cast<size_t>(iy_c) * nv_yc +
                               static_cast<size_t>(iz_c) * nv_zc +
                               static_cast<size_t>(it_c) * nv_tc;
  constexpr int kMaxChunk = 16;
  for (int b0 = 0; b0 < n_rhs; b0 += kMaxChunk) {
    const int chunk = (n_rhs - b0 < kMaxChunk) ? (n_rhs - b0) : kMaxChunk;
    LatticeComplex<Out> sums[kMaxChunk];
    for (int bb = 0; bb < chunk; ++bb)
      sums[bb] = LatticeComplex<Out>(static_cast<Out>(0), static_cast<Out>(0));
    for (int dx = 0; dx < x; ++dx) {
      for (int dy = 0; dy < y; ++dy) {
        for (int dz = 0; dz < z; ++dz) {
          for (int dt = 0; dt < t; ++dt) {
            const int fine_site = fine_start + dx * stride_YfZfTf +
                                  dy * stride_ZfTf + dz * Tf + dt;
            const size_t nv_block = nv_block_base +
                                    static_cast<size_t>(dx) * nv_bx +
                                    static_cast<size_t>(dy) * nv_by +
                                    static_cast<size_t>(dz) * nv_bz +
                                    static_cast<size_t>(dt) * nv_bt;
            for (int e_idx = 0; e_idx < e; ++e_idx) {
              const int fine_idx = e_idx * fine_vol + fine_site;
              const size_t nv_idx =
                  nv_block + static_cast<size_t>(e_idx) * nv_e;
              const LatticeComplex<Out> coeff = nv[nv_idx].conj();
              for (int bb = 0; bb < chunk; ++bb) {
                const LatticeComplex<In> *in =
                    fine_base + static_cast<size_t>(b0 + bb) *
                                    static_cast<size_t>(fine_stride);
                sums[bb] += coeff * mrhs_cast_complex<Out>(in[fine_idx]);
              }
            }
          }
        }
      }
    }
    for (int bb = 0; bb < chunk; ++bb) {
      LatticeComplex<Out> *out =
          coarse_base + static_cast<size_t>(b0 + bb) *
                            static_cast<size_t>(coarse_stride);
      out[global_idx] = sums[bb];
    }
  }
}

template <typename Out, typename In>
__global__ void mrhs_prolong_batch_kernel(
    void *fine_out, const void *coarse_in, const void *null_vecs, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int n_rhs, long long fine_stride, long long coarse_stride) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int fine_vol = Xf * Yf * Zf * Tf;
  const int total_output = e * fine_vol;
  if (global_idx >= total_output) return;
  const int e_idx = global_idx / fine_vol;
  const int fine_site = global_idx - e_idx * fine_vol;
  const int stride_YfZfTf = Yf * Zf * Tf;
  const int stride_ZfTf = Zf * Tf;
  const int ix_f = fine_site / stride_YfZfTf;
  int rest = fine_site - ix_f * stride_YfZfTf;
  const int iy_f = rest / stride_ZfTf;
  rest -= iy_f * stride_ZfTf;
  const int iz_f = rest / Tf;
  const int it_f = rest - iz_f * Tf;
  const int x = Xf / Xc, y = Yf / Yc, z = Zf / Zc, t = Tf / Tc;
  const int ix_c = ix_f / x, iy_c = iy_f / y;
  const int iz_c = iz_f / z, it_c = it_f / t;
  const int dx = ix_f - ix_c * x, dy = iy_f - iy_c * y;
  const int dz = iz_f - iz_c * z, dt = it_f - it_c * t;
  const int coarse_vol = Xc * Yc * Zc * Tc;
  const int coarse_stride_YZT = Yc * Zc * Tc;
  const int coarse_stride_ZT = Zc * Tc;
  const int coarse_site = ix_c * coarse_stride_YZT + iy_c * coarse_stride_ZT +
                          iz_c * Tc + it_c;
  const LatticeComplex<In> *nv =
      static_cast<const LatticeComplex<In> *>(null_vecs);
  const LatticeComplex<In> *coarse_base =
      static_cast<const LatticeComplex<In> *>(coarse_in);
  LatticeComplex<Out> *fine_base =
      static_cast<LatticeComplex<Out> *>(fine_out);
  // Affine index of E_idx=0 matching mrhs_null_index; E_idx steps by nv_E.
  const size_t nv_bt = 1;
  const size_t nv_tc = static_cast<size_t>(t) * nv_bt;
  const size_t nv_bz = static_cast<size_t>(Tc) * nv_tc;
  const size_t nv_zc = static_cast<size_t>(z) * nv_bz;
  const size_t nv_by = static_cast<size_t>(Zc) * nv_zc;
  const size_t nv_yc = static_cast<size_t>(y) * nv_by;
  const size_t nv_bx = static_cast<size_t>(Yc) * nv_yc;
  const size_t nv_xc = static_cast<size_t>(x) * nv_bx;
  const size_t nv_e = static_cast<size_t>(Xc) * nv_xc;
  const size_t nv_E = static_cast<size_t>(e) * nv_e;
  const size_t nv_idx0 =
      static_cast<size_t>(e_idx) * nv_e +
      static_cast<size_t>(ix_c) * nv_xc +
      static_cast<size_t>(dx) * nv_bx +
      static_cast<size_t>(iy_c) * nv_yc +
      static_cast<size_t>(dy) * nv_by +
      static_cast<size_t>(iz_c) * nv_zc +
      static_cast<size_t>(dz) * nv_bz +
      static_cast<size_t>(it_c) * nv_tc +
      static_cast<size_t>(dt) * nv_bt;
  constexpr int kMaxChunk = 16;
  for (int b0 = 0; b0 < n_rhs; b0 += kMaxChunk) {
    const int chunk = (n_rhs - b0 < kMaxChunk) ? (n_rhs - b0) : kMaxChunk;
    LatticeComplex<Out> sums[kMaxChunk];
    for (int bb = 0; bb < chunk; ++bb)
      sums[bb] = LatticeComplex<Out>(static_cast<Out>(0), static_cast<Out>(0));
    size_t nv_idx = nv_idx0;
    for (int E_idx = 0; E_idx < E; ++E_idx, nv_idx += nv_E) {
      const LatticeComplex<Out> coeff = mrhs_cast_complex<Out>(nv[nv_idx]);
      for (int bb = 0; bb < chunk; ++bb) {
        const LatticeComplex<In> *cin =
            coarse_base + static_cast<size_t>(b0 + bb) *
                              static_cast<size_t>(coarse_stride);
        const int coarse_idx = E_idx * coarse_vol + coarse_site;
        sums[bb] += coeff * mrhs_cast_complex<Out>(cin[coarse_idx]);
      }
    }
    for (int bb = 0; bb < chunk; ++bb) {
      LatticeComplex<Out> *out =
          fine_base + static_cast<size_t>(b0 + bb) *
                          static_cast<size_t>(fine_stride);
      out[global_idx] = sums[bb];
    }
  }
}
} // namespace qcu
#endif
