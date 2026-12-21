#ifndef _LATTICE_CLOVER_MRHS_COARSE_H
#define _LATTICE_CLOVER_MRHS_COARSE_H
// Batched coarsest-level wide-stencil kernels and halo transport for the
// native fused multi-RHS Legacy-MG path.  The fine-level kernels live in
// lattice_clover_mrhs_kernels*.h; this header keeps the coarse 33-tensor
// operator's multi-RHS pack/unpack/wide-dslash complete and launch-fused
// without recompiling the single-RHS multigrid translation unit.
#include "./define.h"
#include "./lattice_complex.h"
#include "./lattice_mpi.h"
#include "./lattice_set.h"
#include <climits>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qcu {
namespace mrhs_detail {

__device__ inline int mrhs_coarse_shift_component(int direction,
                                                  int component) {
  int pair = direction >> 1;
  int value = 0;
  if (pair == 0 && component == 0) value = 1;
  if (pair == 1 && component == 1) value = 1;
  if (pair == 2 && component == 2) value = 1;
  if (pair == 3 && component == 3) value = 1;
  if (pair == 4 && (component == 0 || component == 1)) value = 1;
  if (pair == 5 && (component == 0 || component == 1))
    value = component == 0 ? 1 : -1;
  if (pair == 6 && (component == 0 || component == 2)) value = 1;
  if (pair == 7 && (component == 0 || component == 2))
    value = component == 0 ? 1 : -1;
  if (pair == 8 && (component == 0 || component == 3)) value = 1;
  if (pair == 9 && (component == 0 || component == 3))
    value = component == 0 ? 1 : -1;
  if (pair == 10 && (component == 1 || component == 2)) value = 1;
  if (pair == 11 && (component == 1 || component == 2))
    value = component == 1 ? 1 : -1;
  if (pair == 12 && (component == 1 || component == 3)) value = 1;
  if (pair == 13 && (component == 1 || component == 3))
    value = component == 1 ? 1 : -1;
  if (pair == 14 && (component == 2 || component == 3)) value = 1;
  if (pair == 15 && (component == 2 || component == 3))
    value = component == 2 ? 1 : -1;
  return (direction & 1) == 0 ? value : -value;
}

__device__ inline int mrhs_coarse_face_sites(int direction, int X, int Y,
                                             int Z, int Lt, int grid_x,
                                             int grid_y, int grid_z,
                                             int grid_t) {
  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  bool distributed = false;
  for (int d = 0; d < 4; ++d) {
    if (mrhs_coarse_shift_component(direction, d) != 0 && grid[d] > 1)
      distributed = true;
  }
  if (!distributed) return 0;
  int result = 1;
  for (int d = 0; d < 4; ++d)
    if (mrhs_coarse_shift_component(direction, d) == 0 || grid[d] == 1)
      result *= dims[d];
  return result;
}

// Shared accumulation core copied from multigrid.cu's wide halo kernel.  The
// caller decomposes (rhs, E_out, site) and filters interior/boundary sites;
// the per-output summation order is unchanged, so the batched coarse dslash
// is numerically identical to the validated single-RHS split kernel.
template <typename U>
__device__ inline LatticeComplex<U> mrhs_coarse_wide_halo_sum(
    const LatticeComplex<U> *in, const LatticeComplex<U> *h,
    const LatticeComplex<U> *sit, const LatticeComplex<U> *nn,
    const LatticeComplex<U> *dg, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int E_out, int site,
    int x, int y, int z, int t, int e_begin, int e_end) {
  int vol = X * Y * Z * Lt;
  int str_Ein = vol;
  int str_Eout = E * str_Ein;
  int str_dir = E * str_Eout;
  int str_pm = 4 * str_dir;
  int dg_str_s2 = 6 * E * str_Eout;
  int dg_str_s1 = 2 * dg_str_s2;
  int dg_str_pair = E * str_Eout;

  auto resolve_site = [&](int dx, int dy, int dz, int dt,
                          const LatticeComplex<U> **ptr, int *stride) {
    int nx = x + dx, ny = y + dy, nz = z + dz, nt = t + dt;
    int coords[4] = {nx, ny, nz, nt};
    int dims[4] = {X, Y, Z, Lt};
    int grid[4] = {grid_x, grid_y, grid_z, grid_t};
    bool remote = false;
    for (int d = 0; d < 4; ++d) {
      if (coords[d] >= 0 && coords[d] < dims[d]) continue;
      if (grid[d] == 1) {
        coords[d] %= dims[d];
        if (coords[d] < 0) coords[d] += dims[d];
      } else {
        remote = true;
      }
    }
    if (!remote) {
      *ptr = in;
      *stride = vol;
      return ((coords[0] * Y + coords[1]) * Z + coords[2]) * Lt + coords[3];
    }
    *ptr = h;
    *stride = (X + 2) * (Y + 2) * (Z + 2) * (Lt + 2);
    return ((((coords[0] + 1) * (Y + 2) + (coords[1] + 1)) * (Z + 2) +
             (coords[2] + 1)) * (Lt + 2) + (coords[3] + 1));
  };

  LatticeComplex<U> sum(0.0, 0.0);
  const int sit_base = E_out * str_Eout + site;
  for (int e = e_begin; e < e_end; ++e)
    sum += sit[sit_base + e * str_Ein] * in[e * vol + site];

  int dir_dx[4] = {1, 0, 0, 0};
  int dir_dy[4] = {0, 1, 0, 0};
  int dir_dz[4] = {0, 0, 1, 0};
  int dir_dt[4] = {0, 0, 0, 1};
  for (int d = 0; d < 4; ++d) {
    int sx = dir_dx[d], sy = dir_dy[d], sz = dir_dz[d], st = dir_dt[d];
    int plus_base = d * str_dir + E_out * str_Eout + site;
    int minus_base = str_pm + d * str_dir + E_out * str_Eout + site;
    const LatticeComplex<U> *pp, *pm;
    int sp, sm;
    int plus_site = resolve_site(sx, sy, sz, st, &pp, &sp);
    int minus_site = resolve_site(-sx, -sy, -sz, -st, &pm, &sm);
    for (int e = e_begin; e < e_end; ++e) {
      sum += nn[plus_base + e * str_Ein] * pp[plus_site + e * sp];
      sum += nn[minus_base + e * str_Ein] * pm[minus_site + e * sm];
    }
  }

  int pair_d1[6] = {0, 0, 0, 1, 1, 2};
  int pair_d2[6] = {1, 2, 3, 2, 3, 3};
  for (int pi = 0; pi < 6; ++pi) {
    int d1 = pair_d1[pi], d2 = pair_d2[pi];
    for (int s1i = 0; s1i < 2; ++s1i) {
      for (int s2i = 0; s2i < 2; ++s2i) {
        int s1 = s1i == 0 ? 1 : -1;
        int s2 = s2i == 0 ? 1 : -1;
        int dx = 0, dy = 0, dz = 0, dt = 0;
        if (d1 == 0) dx = s1;
        else if (d1 == 1) dy = s1;
        else if (d1 == 2) dz = s1;
        else dt = s1;
        if (d2 == 0) dx = s2;
        else if (d2 == 1) dy = s2;
        else if (d2 == 2) dz = s2;
        else dt = s2;
        int dg_base = s1i * dg_str_s1 + s2i * dg_str_s2 + pi * dg_str_pair +
                      E_out * str_Eout + site;
        const LatticeComplex<U> *pd;
        int sd;
        int diag_site = resolve_site(dx, dy, dz, dt, &pd, &sd);
        for (int e = e_begin; e < e_end; ++e)
          sum += dg[dg_base + e * str_Ein] * pd[diag_site + e * sd];
      }
    }
  }
  return sum;
}

// 8-lane E_in split of the batched wide halo stencil.  blockDim=(64,8), one
// coarse output per threadIdx.x, blockIdx.y selects the RHS column; the
// interior/boundary split overlaps the batch MPI halo exchange with interior
// work in exactly one launch per region for the whole RHS tile.
template <typename U>
__global__ void __launch_bounds__(512)
mrhs_coarse_dslash_wide_halo_batch_split(
    const void *out_batch, const void *in_batch, const void *halo_batch,
    const void *sitting, const void *hop_nn, const void *hop_diag, int E,
    int X, int Y, int Z, int Lt, int grid_x, int grid_y, int grid_z,
    int grid_t, int boundary_only, long long vec_stride,
    long long halo_stride) {
  constexpr int kLanes = 8;
  __shared__ U sh[kLanes][64][2];
  int vol = X * Y * Z * Lt;
  int total_output = E * vol;
  if (E <= 0 || vol <= 0) return;
  const int out_idx = blockIdx.x * 64 + threadIdx.x;
  const int lane = threadIdx.y;
  const long long rhs = blockIdx.y;
  if (out_idx >= total_output) {
    sh[lane][threadIdx.x][0] = (U)0;
    sh[lane][threadIdx.x][1] = (U)0;
    __syncthreads();
    return;
  }

  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(in_batch) +
      rhs * vec_stride;
  const LatticeComplex<U> *h =
      halo_batch == nullptr
          ? nullptr
          : static_cast<const LatticeComplex<U> *>(halo_batch) +
                rhs * halo_stride;
  const LatticeComplex<U> *sit =
      static_cast<const LatticeComplex<U> *>(sitting);
  const LatticeComplex<U> *nn =
      static_cast<const LatticeComplex<U> *>(hop_nn);
  const LatticeComplex<U> *dg =
      static_cast<const LatticeComplex<U> *>(hop_diag);

  int E_out = out_idx / vol;
  int site = out_idx - E_out * vol;
  int stride_YZT = Y * Z * Lt;
  int stride_ZT = Z * Lt;
  int x = site / stride_YZT;
  int rest = site - x * stride_YZT;
  int y = rest / stride_ZT;
  rest -= y * stride_ZT;
  int z = rest / Lt;
  int t = rest - z * Lt;

  const bool is_boundary =
      (grid_x > 1 && (x == 0 || x == X - 1)) ||
      (grid_y > 1 && (y == 0 || y == Y - 1)) ||
      (grid_z > 1 && (z == 0 || z == Z - 1)) ||
      (grid_t > 1 && (t == 0 || t == Lt - 1));
  const bool active =
      boundary_only < 0 || (is_boundary ? 1 : 0) == boundary_only;
  LatticeComplex<U> part(0.0, 0.0);
  if (active) {
    const int e_begin = (lane * E) / kLanes;
    const int e_end = ((lane + 1) * E) / kLanes;
    part = mrhs_coarse_wide_halo_sum<U>(
        in, h, sit, nn, dg, E, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t,
        E_out, site, x, y, z, t, e_begin, e_end);
  }
  sh[lane][threadIdx.x][0] = part.real();
  sh[lane][threadIdx.x][1] = part.imag();
  __syncthreads();
  if (lane == 0 && out_idx < total_output && active) {
    LatticeComplex<U> sum(sh[0][threadIdx.x][0], sh[0][threadIdx.x][1]);
    for (int l = 1; l < kLanes; ++l)
      sum += LatticeComplex<U>(sh[l][threadIdx.x][0],
                               sh[l][threadIdx.x][1]);
    LatticeComplex<U> *out =
        static_cast<LatticeComplex<U> *>(const_cast<void *>(out_batch)) +
        rhs * vec_stride;
    out[out_idx] = sum;
  }
}

// Thread-per-output batched wide dslash used for single-rank grids and for
// the non-overlap diagnostic mode; it keeps the sequential E_in summation
// order of multigrid_coarse_dslash_wide.
template <typename U>
__global__ void mrhs_coarse_dslash_wide_batch_plain(
    const void *out_batch, const void *in_batch, const void *halo_batch,
    const void *sitting, const void *hop_nn, const void *hop_diag, int E,
    int X, int Y, int Z, int Lt, int grid_x, int grid_y, int grid_z,
    int grid_t, long long vec_stride, long long halo_stride) {
  int vol = X * Y * Z * Lt;
  if (E <= 0 || vol <= 0) return;
  const int rhs = static_cast<int>(blockIdx.y);
  const int local = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (local >= E * vol) return;
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(in_batch) + rhs * vec_stride;
  const LatticeComplex<U> *h =
      halo_batch == nullptr
          ? nullptr
          : static_cast<const LatticeComplex<U> *>(halo_batch) +
                rhs * halo_stride;
  const LatticeComplex<U> *sit =
      static_cast<const LatticeComplex<U> *>(sitting);
  const LatticeComplex<U> *nn =
      static_cast<const LatticeComplex<U> *>(hop_nn);
  const LatticeComplex<U> *dg =
      static_cast<const LatticeComplex<U> *>(hop_diag);
  int E_out = local / vol;
  int site = local - E_out * vol;
  int stride_YZT = Y * Z * Lt;
  int stride_ZT = Z * Lt;
  int x = site / stride_YZT;
  int rest = site - x * stride_YZT;
  int y = rest / stride_ZT;
  rest -= y * stride_ZT;
  int z = rest / Lt;
  int t = rest - z * Lt;
  LatticeComplex<U> sum = mrhs_coarse_wide_halo_sum<U>(
      in, h, sit, nn, dg, E, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t,
      E_out, site, x, y, z, t, 0, E);
  LatticeComplex<U> *out =
      static_cast<LatticeComplex<U> *>(const_cast<void *>(out_batch)) +
      rhs * vec_stride;
  out[local] = sum;
}

// Four-RHS fused wide-stencil contraction: the 33-tensor coarse matrix
// coefficient is loaded once and applied to up to NR input vectors in
// registers, cutting the dominant coarse HBM matrix traffic by ~NR while
// preserving each RHS column's original accumulation order.
template <typename U, int NR>
__device__ inline void mrhs_coarse_wide_halo_sum_batch4(
    const LatticeComplex<U> *in, const LatticeComplex<U> *h,
    const LatticeComplex<U> *sit, const LatticeComplex<U> *nn,
    const LatticeComplex<U> *dg, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int E_out, int site,
    int x, int y, int z, int t, int e_begin, int e_end, int rhs_base,
    int n_rhs, long long vec_stride, long long halo_stride,
    LatticeComplex<U> sums[NR]) {
  const int vol = X * Y * Z * Lt;
  const int str_Ein = vol;
  const int str_Eout = E * str_Ein;
  const int str_dir = E * str_Eout;
  const int str_pm = 4 * str_dir;
  const int dg_str_s2 = 6 * E * str_Eout;
  const int dg_str_s1 = 2 * dg_str_s2;
  const int dg_str_pair = E * str_Eout;
  const int hvol = (X + 2) * (Y + 2) * (Z + 2) * (Lt + 2);
  const int nvalid = (n_rhs - rhs_base) < NR ? (n_rhs - rhs_base) : NR;
  if (nvalid <= 0) return;
  const LatticeComplex<U> *inb[NR];
  const LatticeComplex<U> *hb[NR];
#pragma unroll
  for (int b = 0; b < NR; ++b) {
    int bi = rhs_base + b;
    if (bi >= n_rhs) bi = n_rhs - 1;
    inb[b] = in + static_cast<long long>(bi) * vec_stride;
    hb[b] = h == nullptr ? nullptr
                         : h + static_cast<long long>(bi) * halo_stride;
  }
  auto resolve_site = [&](int dx, int dy, int dz, int dt, int *index) {
    int nx = x + dx, ny = y + dy, nz = z + dz, nt = t + dt;
    int coords[4] = {nx, ny, nz, nt};
    int dims[4] = {X, Y, Z, Lt};
    int grid[4] = {grid_x, grid_y, grid_z, grid_t};
    bool remote = false;
    for (int d = 0; d < 4; ++d) {
      if (coords[d] >= 0 && coords[d] < dims[d]) continue;
      if (grid[d] == 1) {
        coords[d] %= dims[d];
        if (coords[d] < 0) coords[d] += dims[d];
      } else {
        remote = true;
      }
    }
    if (!remote) {
      *index = ((coords[0] * Y + coords[1]) * Z + coords[2]) * Lt + coords[3];
      return false;
    }
    *index = ((((coords[0] + 1) * (Y + 2) + (coords[1] + 1)) * (Z + 2) +
               (coords[2] + 1)) * (Lt + 2) + (coords[3] + 1));
    return true;
  };

  const int sit_base = E_out * str_Eout + site;
  for (int e = e_begin; e < e_end; ++e) {
    const LatticeComplex<U> coeff = sit[sit_base + e * str_Ein];
#pragma unroll
    for (int b = 0; b < NR; ++b)
      if (b < nvalid) sums[b] += coeff * inb[b][e * vol + site];
  }

  int dir_dx[4] = {1, 0, 0, 0};
  int dir_dy[4] = {0, 1, 0, 0};
  int dir_dz[4] = {0, 0, 1, 0};
  int dir_dt[4] = {0, 0, 0, 1};
  for (int d = 0; d < 4; ++d) {
    const int sx = dir_dx[d], sy = dir_dy[d], sz = dir_dz[d], st = dir_dt[d];
    int plus_idx, minus_idx;
    const bool plus_rem = resolve_site(sx, sy, sz, st, &plus_idx);
    const bool minus_rem = resolve_site(-sx, -sy, -sz, -st, &minus_idx);
    const int plus_base = d * str_dir + E_out * str_Eout + site;
    const int minus_base = str_pm + d * str_dir + E_out * str_Eout + site;
    const int plus_step = plus_rem ? hvol : vol;
    const int minus_step = minus_rem ? hvol : vol;
    for (int e = e_begin; e < e_end; ++e) {
      const LatticeComplex<U> coeff_p = nn[plus_base + e * str_Ein];
#pragma unroll
      for (int b = 0; b < NR; ++b)
        if (b < nvalid) {
          const LatticeComplex<U> *pp = plus_rem ? hb[b] : inb[b];
          sums[b] += coeff_p * pp[plus_idx + e * plus_step];
        }
      const LatticeComplex<U> coeff_m = nn[minus_base + e * str_Ein];
#pragma unroll
      for (int b = 0; b < NR; ++b)
        if (b < nvalid) {
          const LatticeComplex<U> *pm = minus_rem ? hb[b] : inb[b];
          sums[b] += coeff_m * pm[minus_idx + e * minus_step];
        }
    }
  }

  int pair_d1[6] = {0, 0, 0, 1, 1, 2};
  int pair_d2[6] = {1, 2, 3, 2, 3, 3};
  for (int pi = 0; pi < 6; ++pi) {
    const int d1 = pair_d1[pi], d2 = pair_d2[pi];
    for (int s1i = 0; s1i < 2; ++s1i) {
      for (int s2i = 0; s2i < 2; ++s2i) {
        const int s1 = s1i == 0 ? 1 : -1;
        const int s2 = s2i == 0 ? 1 : -1;
        int dx = 0, dy = 0, dz = 0, dt = 0;
        if (d1 == 0) dx = s1;
        else if (d1 == 1) dy = s1;
        else if (d1 == 2) dz = s1;
        else dt = s1;
        if (d2 == 0) dx = s2;
        else if (d2 == 1) dy = s2;
        else if (d2 == 2) dz = s2;
        else dt = s2;
        int diag_idx;
        const bool diag_rem = resolve_site(dx, dy, dz, dt, &diag_idx);
        const int dg_base = s1i * dg_str_s1 + s2i * dg_str_s2 +
                            pi * dg_str_pair + E_out * str_Eout + site;
        const int diag_step = diag_rem ? hvol : vol;
        for (int e = e_begin; e < e_end; ++e) {
          const LatticeComplex<U> coeff = dg[dg_base + e * str_Ein];
#pragma unroll
          for (int b = 0; b < NR; ++b)
            if (b < nvalid) {
              const LatticeComplex<U> *pd = diag_rem ? hb[b] : inb[b];
              sums[b] += coeff * pd[diag_idx + e * diag_step];
            }
        }
      }
    }
  }
}

template <typename U, int NR>
__global__ void __launch_bounds__(512)
mrhs_coarse_dslash_wide_halo_batch_split4(
    const void *out_batch, const void *in_batch, const void *halo_batch,
    const void *sitting, const void *hop_nn, const void *hop_diag, int E,
    int X, int Y, int Z, int Lt, int grid_x, int grid_y, int grid_z,
    int grid_t, int boundary_only, long long vec_stride,
    long long halo_stride, int n_rhs) {
  constexpr int kLanes = 8;
  __shared__ U sh[kLanes][64][NR][2];
  const int vol = X * Y * Z * Lt;
  const int total_output = E * vol;
  if (E <= 0 || vol <= 0) return;
  const int out_idx = blockIdx.x * 64 + threadIdx.x;
  const int lane = threadIdx.y;
  const int rhs_base = static_cast<int>(blockIdx.y) * NR;
  if (out_idx >= total_output) {
#pragma unroll
    for (int b = 0; b < NR; ++b) {
      sh[lane][threadIdx.x][b][0] = (U)0;
      sh[lane][threadIdx.x][b][1] = (U)0;
    }
    __syncthreads();
    return;
  }
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(in_batch);
  const LatticeComplex<U> *h =
      halo_batch == nullptr
          ? nullptr
          : static_cast<const LatticeComplex<U> *>(halo_batch);
  const LatticeComplex<U> *sit =
      static_cast<const LatticeComplex<U> *>(sitting);
  const LatticeComplex<U> *nn =
      static_cast<const LatticeComplex<U> *>(hop_nn);
  const LatticeComplex<U> *dg =
      static_cast<const LatticeComplex<U> *>(hop_diag);
  const int E_out = out_idx / vol;
  const int site = out_idx - E_out * vol;
  const int stride_YZT = Y * Z * Lt;
  const int stride_ZT = Z * Lt;
  const int x = site / stride_YZT;
  int rest = site - x * stride_YZT;
  const int y = rest / stride_ZT;
  rest -= y * stride_ZT;
  const int z = rest / Lt;
  const int t = rest - z * Lt;
  const bool is_boundary =
      (grid_x > 1 && (x == 0 || x == X - 1)) ||
      (grid_y > 1 && (y == 0 || y == Y - 1)) ||
      (grid_z > 1 && (z == 0 || z == Z - 1)) ||
      (grid_t > 1 && (t == 0 || t == Lt - 1));
  const bool active =
      boundary_only < 0 || (is_boundary ? 1 : 0) == boundary_only;
  LatticeComplex<U> sums[NR];
#pragma unroll
  for (int b = 0; b < NR; ++b) sums[b] = LatticeComplex<U>(0.0, 0.0);
  if (active) {
    const int e_begin = (lane * E) / kLanes;
    const int e_end = ((lane + 1) * E) / kLanes;
    mrhs_coarse_wide_halo_sum_batch4<U, NR>(
        in, h, sit, nn, dg, E, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t,
        E_out, site, x, y, z, t, e_begin, e_end, rhs_base, n_rhs,
        vec_stride, halo_stride, sums);
  }
#pragma unroll
  for (int b = 0; b < NR; ++b) {
    sh[lane][threadIdx.x][b][0] = sums[b].real();
    sh[lane][threadIdx.x][b][1] = sums[b].imag();
  }
  __syncthreads();
  if (lane == 0 && out_idx < total_output && active) {
    LatticeComplex<U> *out =
        static_cast<LatticeComplex<U> *>(const_cast<void *>(out_batch));
#pragma unroll
    for (int b = 0; b < NR; ++b) {
      if (rhs_base + b >= n_rhs) continue;
      LatticeComplex<U> sum(sh[0][threadIdx.x][b][0],
                            sh[0][threadIdx.x][b][1]);
      for (int l = 1; l < kLanes; ++l)
        sum += LatticeComplex<U>(sh[l][threadIdx.x][b][0],
                                 sh[l][threadIdx.x][b][1]);
      out[static_cast<long long>(rhs_base + b) * vec_stride + out_idx] = sum;
    }
  }
}

template <typename U, int NR>
__global__ void mrhs_coarse_dslash_wide_batch_plain4(
    const void *out_batch, const void *in_batch, const void *halo_batch,
    const void *sitting, const void *hop_nn, const void *hop_diag, int E,
    int X, int Y, int Z, int Lt, int grid_x, int grid_y, int grid_z,
    int grid_t, long long vec_stride, long long halo_stride, int n_rhs) {
  const int vol = X * Y * Z * Lt;
  if (E <= 0 || vol <= 0) return;
  const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int rhs_base = static_cast<int>(blockIdx.y) * NR;
  if (out_idx >= E * vol || rhs_base >= n_rhs) return;
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(in_batch);
  const LatticeComplex<U> *h =
      halo_batch == nullptr
          ? nullptr
          : static_cast<const LatticeComplex<U> *>(halo_batch);
  const LatticeComplex<U> *sit =
      static_cast<const LatticeComplex<U> *>(sitting);
  const LatticeComplex<U> *nn =
      static_cast<const LatticeComplex<U> *>(hop_nn);
  const LatticeComplex<U> *dg =
      static_cast<const LatticeComplex<U> *>(hop_diag);
  const int E_out = out_idx / vol;
  const int site = out_idx - E_out * vol;
  const int stride_YZT = Y * Z * Lt;
  const int stride_ZT = Z * Lt;
  const int x = site / stride_YZT;
  int rest = site - x * stride_YZT;
  const int y = rest / stride_ZT;
  rest -= y * stride_ZT;
  const int z = rest / Lt;
  const int t = rest - z * Lt;
  const int nvalid = (n_rhs - rhs_base) < NR ? (n_rhs - rhs_base) : NR;
  LatticeComplex<U> sums[NR];
#pragma unroll
  for (int b = 0; b < NR; ++b) sums[b] = LatticeComplex<U>(0.0, 0.0);
  mrhs_coarse_wide_halo_sum_batch4<U, NR>(
      in, h, sit, nn, dg, E, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t,
      E_out, site, x, y, z, t, 0, E, rhs_base, n_rhs, vec_stride,
      halo_stride, sums);
  LatticeComplex<U> *out =
      static_cast<LatticeComplex<U> *>(const_cast<void *>(out_batch));
#pragma unroll
  for (int b = 0; b < NR; ++b)
    if (b < nvalid)
      out[static_cast<long long>(rhs_base + b) * vec_stride + out_idx] =
          sums[b];
}

// ---------------------------------------------------------------------------
// Batched coarse halo pack/unpack.  Wire layout per batch:
//   compact single distributed axis: [side 0/1][rhs][E][plane_sites]
//   generic multi-axis:              [direction 0..31][rhs][E][max_face]
// This is the single-RHS layout with an extra contiguous rhs dimension inside
// each direction block, so one MPI message per direction carries all RHS.
// ---------------------------------------------------------------------------
template <typename U>
__global__ void mrhs_coarse_pack_axis_halo_batch(
    void *packed, const void *fermion_in, int E, int X, int Y, int Z, int Lt,
    int axis, int n_rhs) {
  const int dims[4] = {X, Y, Z, Lt};
  if (E <= 0 || axis < 0 || axis >= 4 || n_rhs <= 0) return;
  int plane_sites = 1;
  for (int d = 0; d < 4; ++d)
    if (d != axis) plane_sites *= dims[d];
  if (plane_sites <= 0) return;
  const long long slot = static_cast<long long>(E) * plane_sites;
  const long long total = 2LL * n_rhs * slot;
  const long long global_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_idx >= total) return;

  const int side = static_cast<int>(global_idx /
                                    (static_cast<long long>(n_rhs) * slot));
  const long long rem0 =
      global_idx - static_cast<long long>(side) * n_rhs * slot;
  const int rhs = static_cast<int>(rem0 / slot);
  const long long local = rem0 - static_cast<long long>(rhs) * slot;
  const int e = static_cast<int>(local / plane_sites);
  int q = static_cast<int>(local - static_cast<long long>(e) * plane_sites);
  int coordinate[4] = {0, 0, 0, 0};
  for (int d = 3; d >= 0; --d) {
    if (d == axis) continue;
    coordinate[d] = q % dims[d];
    q /= dims[d];
  }
  coordinate[axis] = side == 0 ? 0 : dims[axis] - 1;
  const int vol = X * Y * Z * Lt;
  const int site = ((coordinate[0] * Y + coordinate[1]) * Z +
                    coordinate[2]) * Lt + coordinate[3];
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(fermion_in);
  LatticeComplex<U> *out = static_cast<LatticeComplex<U> *>(packed);
  out[global_idx] = in[static_cast<long long>(rhs) * E * vol +
                       static_cast<long long>(e) * vol + site];
}

template <typename U>
__global__ void mrhs_coarse_unpack_axis_halo_batch(
    void *halo, const void *packed, int E, int X, int Y, int Z, int Lt,
    int axis, int n_rhs) {
  const int dims[4] = {X, Y, Z, Lt};
  if (E <= 0 || axis < 0 || axis >= 4 || n_rhs <= 0) return;
  int plane_sites = 1;
  for (int d = 0; d < 4; ++d)
    if (d != axis) plane_sites *= dims[d];
  if (plane_sites <= 0) return;
  const long long slot = static_cast<long long>(E) * plane_sites;
  const long long total = 2LL * n_rhs * slot;
  const long long global_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_idx >= total) return;

  const int side = static_cast<int>(global_idx /
                                    (static_cast<long long>(n_rhs) * slot));
  const long long rem0 =
      global_idx - static_cast<long long>(side) * n_rhs * slot;
  const int rhs = static_cast<int>(rem0 / slot);
  const long long local = rem0 - static_cast<long long>(rhs) * slot;
  const int e = static_cast<int>(local / plane_sites);
  int q = static_cast<int>(local - static_cast<long long>(e) * plane_sites);
  int coordinate[4] = {1, 1, 1, 1};
  for (int d = 3; d >= 0; --d) {
    if (d == axis) continue;
    coordinate[d] = q % dims[d] + 1;
    q /= dims[d];
  }
  coordinate[axis] = side == 0 ? 0 : dims[axis] + 1;
  const long long hvol = static_cast<long long>(X + 2) * (Y + 2) *
                         (Z + 2) * (Lt + 2);
  const int hsite = ((coordinate[0] * (Y + 2) + coordinate[1]) * (Z + 2) +
                     coordinate[2]) * (Lt + 2) + coordinate[3];
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(packed);
  LatticeComplex<U> *out = static_cast<LatticeComplex<U> *>(halo);
  out[static_cast<long long>(rhs) * E * hvol +
      static_cast<long long>(e) * hvol + hsite] = in[global_idx];
}

template <typename U>
__global__ void mrhs_coarse_pack_halo_batch(
    void *packed, const void *fermion_in, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int max_face,
    int n_rhs) {
  const int vol = X * Y * Z * Lt;
  if (E <= 0 || vol <= 0 || max_face <= 0 || n_rhs <= 0) return;
  const long long slot = static_cast<long long>(E) * max_face;
  const long long total = 32LL * n_rhs * slot;
  const long long global_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_idx >= total) return;

  const int direction = static_cast<int>(
      global_idx / (static_cast<long long>(n_rhs) * slot));
  const long long rem_dir =
      global_idx - static_cast<long long>(direction) * n_rhs * slot;
  const int rhs = static_cast<int>(rem_dir / slot);
  const long long local = rem_dir - static_cast<long long>(rhs) * slot;
  const int face_sites = mrhs_coarse_face_sites(
      direction, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t);
  if (face_sites <= 0) return;
  const int e = static_cast<int>(local / max_face);
  const int k = static_cast<int>(local - static_cast<long long>(e) * max_face);
  if (e >= E || k >= face_sites) return;

  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  int free_dims[4];
  int nfree = 0;
  for (int d = 0; d < 4; ++d)
    if (mrhs_coarse_shift_component(direction, d) == 0 || grid[d] == 1)
      free_dims[nfree++] = d;

  int coordinate[4] = {0, 0, 0, 0};
  int q = k;
  for (int i = nfree - 1; i >= 0; --i) {
    const int d = free_dims[i];
    coordinate[d] = q % dims[d];
    q /= dims[d];
  }
  for (int d = 0; d < 4; ++d) {
    const int shift = mrhs_coarse_shift_component(direction, d);
    if (shift != 0 && grid[d] > 1)
      coordinate[d] = shift > 0 ? dims[d] - 1 : 0;
  }
  const int site = ((coordinate[0] * Y + coordinate[1]) * Z +
                    coordinate[2]) * Lt + coordinate[3];
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(fermion_in);
  LatticeComplex<U> *out = static_cast<LatticeComplex<U> *>(packed);
  out[global_idx] = in[static_cast<long long>(rhs) * E * vol +
                       static_cast<long long>(e) * vol + site];
}

template <typename U>
__global__ void mrhs_coarse_unpack_halo_batch(
    void *halo, const void *packed, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int max_face,
    int n_rhs) {
  if (E <= 0 || max_face <= 0 || n_rhs <= 0) return;
  const long long slot = static_cast<long long>(E) * max_face;
  const long long total = 32LL * n_rhs * slot;
  const long long global_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_idx >= total) return;

  const int direction = static_cast<int>(
      global_idx / (static_cast<long long>(n_rhs) * slot));
  const long long rem_dir =
      global_idx - static_cast<long long>(direction) * n_rhs * slot;
  const int rhs = static_cast<int>(rem_dir / slot);
  const long long local = rem_dir - static_cast<long long>(rhs) * slot;
  const int face_sites = mrhs_coarse_face_sites(
      direction, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t);
  if (face_sites <= 0) return;
  const int e = static_cast<int>(local / max_face);
  const int k = static_cast<int>(local - static_cast<long long>(e) * max_face);
  if (e >= E || k >= face_sites) return;

  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  int free_dims[4];
  int nfree = 0;
  for (int d = 0; d < 4; ++d)
    if (mrhs_coarse_shift_component(direction, d) == 0 || grid[d] == 1)
      free_dims[nfree++] = d;

  int coordinate[4] = {1, 1, 1, 1};
  int q = k;
  for (int i = nfree - 1; i >= 0; --i) {
    const int d = free_dims[i];
    coordinate[d] = q % dims[d] + 1;
    q /= dims[d];
  }
  for (int d = 0; d < 4; ++d) {
    const int shift = mrhs_coarse_shift_component(direction, d);
    if (shift != 0 && grid[d] > 1)
      coordinate[d] = shift > 0 ? dims[d] + 1 : 0;
  }
  const long long hvol = static_cast<long long>(X + 2) * (Y + 2) *
                         (Z + 2) * (Lt + 2);
  const int hsite = ((coordinate[0] * (Y + 2) + coordinate[1]) * (Z + 2) +
                     coordinate[2]) * (Lt + 2) + coordinate[3];
  const LatticeComplex<U> *in =
      static_cast<const LatticeComplex<U> *>(packed);
  LatticeComplex<U> *out = static_cast<LatticeComplex<U> *>(halo);
  out[static_cast<long long>(rhs) * E * hvol +
      static_cast<long long>(e) * hvol + hsite] = in[global_idx];
}

// ---------------------------------------------------------------------------
// Type-erased holder so BatchScratch can own one batch halo workspace per
// coarse precision without inspecting the level data type in its allocator.
// ---------------------------------------------------------------------------
struct CoarseBatchHaloBase {
  virtual ~CoarseBatchHaloBase() {}
  virtual void release() = 0;
};

template <typename U, typename SetT>
struct CoarseBatchHalo : public CoarseBatchHaloBase {
  LatticeSet<SetT> *set_ptr = nullptr;
  int E = 0, X = 0, Y = 0, Z = 0, Lt = 0;
  int rank = 0;
  int grid[4] = {1, 1, 1, 1};
  int coord[4] = {0, 0, 0, 0};
  int distributed_axes = 0;
  int compact_axis = -1;
  int dir_count = 0;
  int compact_peer[2] = {-1, -1};
  int peer[32] = {};
  int real_count[32] = {};
  int request_count = 0;
  size_t plane_sites = 0;
  size_t max_face = 0;
  size_t slot_complex = 0;      // complex elements per (direction, rhs)
  size_t packed_per_rhs = 0;    // complex elements per RHS across directions
  size_t halo_per_rhs = 0;      // complex elements per RHS padded halo
  size_t capacity_rhs = 0;
  size_t capacity_packed = 0;   // complex elements for current capacity
  size_t capacity_halo = 0;     // complex elements for current capacity
  bool multi = false;
  bool active = false;
  bool use_device_mpi = false;
  int active_n_rhs = 0;
  cudaStream_t exchange_stream = nullptr;
  cudaEvent_t input_ready = nullptr;
  cudaEvent_t halo_ready = nullptr;
  void *device_send = nullptr;
  void *device_recv = nullptr;
  void *host_send = nullptr;
  void *host_recv = nullptr;
  void *device_halo_buf = nullptr;
  MPI_Request send_request[32];
  MPI_Request recv_request[32];
  double *prof_pack_ms = nullptr;
  double *prof_wait_ms = nullptr;

  bool initialized() const { return set_ptr != nullptr; }

  ~CoarseBatchHalo() override { release(); }

  void release() override {
    if (request_active()) {
      MPI_Waitall(request_count, recv_request, MPI_STATUSES_IGNORE);
      MPI_Waitall(request_count, send_request, MPI_STATUSES_IGNORE);
    }
    if (exchange_stream != nullptr) {
      cudaStreamSynchronize(exchange_stream);
      cudaStreamDestroy(exchange_stream);
      exchange_stream = nullptr;
    }
    if (input_ready != nullptr) {
      cudaEventDestroy(input_ready);
      input_ready = nullptr;
    }
    if (halo_ready != nullptr) {
      cudaEventDestroy(halo_ready);
      halo_ready = nullptr;
    }
    if (device_send != nullptr) {
      cudaFree(device_send);
      device_send = nullptr;
    }
    if (device_recv != nullptr) {
      cudaFree(device_recv);
      device_recv = nullptr;
    }
    if (device_halo_buf != nullptr) {
      cudaFree(device_halo_buf);
      device_halo_buf = nullptr;
    }
    if (host_send != nullptr) {
      cudaFreeHost(host_send);
      host_send = nullptr;
    }
    if (host_recv != nullptr) {
      cudaFreeHost(host_recv);
      host_recv = nullptr;
    }
    capacity_rhs = capacity_packed = capacity_halo = 0;
    set_ptr = nullptr;
    active = false;
  }

  bool request_active() const { return active; }

  void set_profile(double *pack, double *wait) {
    prof_pack_ms = pack;
    prof_wait_ms = wait;
  }

  void initialize(LatticeSet<SetT> *set, int e, int x, int y, int z, int lt) {
    if (set == nullptr)
      throw std::invalid_argument("invalid coarse batch halo set");
    set_ptr = set;
    E = e;
    X = x;
    Y = y;
    Z = z;
    Lt = lt;
    rank = set_ptr->host_params[_NODE_RANK_];
    grid[0] = set_ptr->host_params[_GRID_X_];
    grid[1] = set_ptr->host_params[_GRID_Y_];
    grid[2] = set_ptr->host_params[_GRID_Z_];
    grid[3] = set_ptr->host_params[_GRID_T_];
    coord[0] = set_ptr->grid_index_1dim[_X_];
    coord[1] = set_ptr->grid_index_1dim[_Y_];
    coord[2] = set_ptr->grid_index_1dim[_Z_];
    coord[3] = set_ptr->grid_index_1dim[_T_];
    distributed_axes = 0;
    multi = false;
    for (int d = 0; d < 4; ++d) {
      if (grid[d] < 1) throw std::invalid_argument("invalid MPI grid");
      if (grid[d] > 1) ++distributed_axes;
    }
    multi = distributed_axes > 0;
    compact_axis = -1;
    if (distributed_axes == 1) {
      for (int d = 0; d < 4; ++d)
        if (grid[d] > 1) compact_axis = d;
    }
    const int dims[4] = {X, Y, Z, Lt};
    const long long hvol = static_cast<long long>(X + 2) * (Y + 2) *
                           (Z + 2) * (Lt + 2);
    halo_per_rhs = static_cast<size_t>(E) * static_cast<size_t>(hvol);
    if (!multi) {
      dir_count = 0;
      slot_complex = 0;
      packed_per_rhs = 0;
      request_count = 0;
      return;
    }
    if (compact_axis >= 0) {
      plane_sites = 1;
      for (int d = 0; d < 4; ++d)
        if (d != compact_axis)
          plane_sites *= static_cast<size_t>(dims[d]);
      slot_complex = static_cast<size_t>(E) * plane_sites;
      packed_per_rhs = 2 * slot_complex;
      dir_count = 2;
      request_count = 2;
      const int count = static_cast<int>(2 * slot_complex);
      real_count[0] = real_count[1] = count;
      auto peer_at_offset = [&](int offset) {
        int shifted[4] = {coord[0], coord[1], coord[2], coord[3]};
        shifted[compact_axis] += offset;
        if (shifted[compact_axis] < 0)
          shifted[compact_axis] += grid[compact_axis];
        if (shifted[compact_axis] >= grid[compact_axis])
          shifted[compact_axis] -= grid[compact_axis];
        return ((shifted[0] * grid[1] + shifted[1]) * grid[2] + shifted[2]) *
                   grid[3] +
               shifted[3];
      };
      compact_peer[0] = peer_at_offset(-1);
      compact_peer[1] = peer_at_offset(1);
    } else {
      dir_count = 32;
      max_face = 0;
      for (int d = 0; d < 32; ++d) {
        int shift[4];
        for (int k = 0; k < 4; ++k)
          shift[k] = multigrid_coarse_shift_component_host(d, k);
        peer[d] = multigrid_coarse_rank_shift(set_ptr, shift);
        const size_t face = multigrid_coarse_face_sites_host(
            d, X, Y, Z, Lt, grid);
        if (face > max_face) max_face = face;
      }
      slot_complex = static_cast<size_t>(E) * max_face;
      packed_per_rhs = 32 * slot_complex;
      request_count = 32;
      for (int d = 0; d < 32; ++d) {
        const size_t face = multigrid_coarse_face_sites_host(
            d, X, Y, Z, Lt, grid);
        const size_t count =
            face == 0 ? 0 : static_cast<size_t>(2) * slot_complex;
        if (count > static_cast<size_t>(INT_MAX))
          throw std::invalid_argument("coarse batch MPI halo is too large");
        real_count[d] = static_cast<int>(count);
      }
    }
    if (exchange_stream == nullptr) {
      checkCudaErrors(
          cudaStreamCreateWithFlags(&exchange_stream, cudaStreamNonBlocking));
    }
    if (input_ready == nullptr) {
      checkCudaErrors(
          cudaEventCreateWithFlags(&input_ready, cudaEventDisableTiming));
    }
    if (halo_ready == nullptr) {
      checkCudaErrors(
          cudaEventCreateWithFlags(&halo_ready, cudaEventDisableTiming));
    }
  }

  void ensure_buffers(int n_rhs) {
    if (!multi || n_rhs <= 0) return;
    if (static_cast<size_t>(n_rhs) <= capacity_rhs) return;
    if (active) throw std::logic_error("resizing active coarse batch halo");
    if (device_send != nullptr) cudaFree(device_send);
    if (device_recv != nullptr) cudaFree(device_recv);
    if (device_halo_buf != nullptr) cudaFree(device_halo_buf);
    if (host_send != nullptr) cudaFreeHost(host_send);
    if (host_recv != nullptr) cudaFreeHost(host_recv);
    device_send = device_recv = device_halo_buf = nullptr;
    host_send = host_recv = nullptr;
    capacity_rhs = static_cast<size_t>(n_rhs);
    capacity_packed = capacity_rhs * packed_per_rhs;
    capacity_halo = capacity_rhs * halo_per_rhs;
    const size_t packed_bytes =
        capacity_packed * sizeof(LatticeComplex<U>);
    const size_t halo_bytes = capacity_halo * sizeof(LatticeComplex<U>);
    checkCudaErrors(cudaMalloc(&device_send, packed_bytes));
    checkCudaErrors(cudaMalloc(&device_recv, packed_bytes));
    checkCudaErrors(cudaMalloc(&device_halo_buf, halo_bytes));
    checkCudaErrors(cudaMallocHost(&host_send, packed_bytes));
    checkCudaErrors(cudaMallocHost(&host_recv, packed_bytes));
    for (int d = 0; d < 32; ++d) {
      send_request[d] = MPI_REQUEST_NULL;
      recv_request[d] = MPI_REQUEST_NULL;
    }
  }

  void ensure(LatticeSet<SetT> *set, int e, int x, int y, int z, int lt,
              int n_rhs) {
    if (!initialized() || set_ptr != set || E != e || X != x || Y != y ||
        Z != z || Lt != lt) {
      release();
      initialize(set, e, x, y, z, lt);
    }
    ensure_buffers(n_rhs);
  }

  void *device_halo() { return device_halo_buf; }

  // Packed layout helper: direction block carries n_rhs contiguous slots.
  U *packed_scalars(void *base, int direction, int n_rhs) const {
    const size_t offset =
        static_cast<size_t>(direction) * static_cast<size_t>(n_rhs) *
        slot_complex * 2;
    return reinterpret_cast<U *>(base) + offset;
  }

  void begin(void *device_in, int n_rhs, cudaStream_t compute_stream) {
    if (!multi) return;
    if (active) throw std::logic_error("coarse batch halo already active");
    if (device_in == nullptr || compute_stream == nullptr)
      throw std::invalid_argument("invalid coarse batch halo input");
    ensure_buffers(n_rhs);
    active_n_rhs = n_rhs;
    const auto prof_t0 = std::chrono::high_resolution_clock::now();
    use_device_mpi = qcu_mpi_can_use_buffer<U>(device_send);

    if (compact_axis >= 0) {
      checkCudaErrors(cudaEventRecord(input_ready, compute_stream));
      checkCudaErrors(cudaStreamWaitEvent(exchange_stream, input_ready, 0));
      const long long total =
          2LL * n_rhs * static_cast<long long>(slot_complex);
      const int blocks = static_cast<int>((total + 255) / 256);
      mrhs_coarse_pack_axis_halo_batch<U>
          <<<blocks, 256, 0, exchange_stream>>>(
              device_send, device_in, E, X, Y, Z, Lt, compact_axis, n_rhs);
      checkCudaErrors(cudaGetLastError());
      if (!use_device_mpi) {
        const size_t bytes_side =
            static_cast<size_t>(n_rhs) * slot_complex *
            sizeof(LatticeComplex<U>);
        for (int side = 0; side < 2; ++side) {
          if (compact_peer[side] == rank) continue;
          const size_t byte_offset =
              static_cast<size_t>(side) * bytes_side;
          checkCudaErrors(cudaMemcpyAsync(
              static_cast<char *>(host_send) + byte_offset,
              static_cast<const char *>(device_send) + byte_offset,
              bytes_side, cudaMemcpyDeviceToHost, exchange_stream));
        }
      }
      if (compact_peer[0] == rank || compact_peer[1] == rank) {
        for (int side = 0; side < 2; ++side) {
          if (compact_peer[side] != rank) continue;
          const size_t bytes_side =
              static_cast<size_t>(n_rhs) * slot_complex *
              sizeof(LatticeComplex<U>);
          checkCudaErrors(cudaMemcpyAsync(
              static_cast<char *>(device_recv) +
                  static_cast<size_t>(side) * bytes_side,
              static_cast<const char *>(device_send) +
                  static_cast<size_t>(side) * bytes_side,
              bytes_side, cudaMemcpyDeviceToDevice, exchange_stream));
        }
      }
      checkCudaErrors(cudaStreamSynchronize(exchange_stream));
      if (prof_pack_ms != nullptr) {
        *prof_pack_ms += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - prof_t0).count();
      }
      for (int side = 0; side < 2; ++side) {
        recv_request[side] = MPI_REQUEST_NULL;
        send_request[side] = MPI_REQUEST_NULL;
        if (compact_peer[side] == rank) continue;
        const int count = n_rhs * real_count[side];
        void *rbuf = use_device_mpi
                         ? static_cast<void *>(packed_scalars(device_recv, side, n_rhs))
                         : static_cast<void *>(packed_scalars(host_recv, side, n_rhs));
        const int rtag = 800 + (side == 0 ? 1 : 0);
        checkMpiErrors(_MPI_Irecv<U>(rbuf, count, compact_peer[side], rtag,
                                set_ptr->comm, &recv_request[side]));
      }
      for (int side = 0; side < 2; ++side) {
        if (compact_peer[side] == rank) continue;
        const void *sbuf = use_device_mpi
                               ? static_cast<const void *>(
                                     packed_scalars(device_send, side, n_rhs))
                               : static_cast<const void *>(
                                     packed_scalars(host_send, side, n_rhs));
        const int count = n_rhs * real_count[side];
        checkMpiErrors(_MPI_Isend<U>(sbuf, count, compact_peer[side], 800 + side,
                                set_ptr->comm, &send_request[side]));
      }
      active = true;
      return;
    }

    // Generic 32-direction path.  Post receives before packing, matching the
    // validated single-RHS exchange handshake order.
    checkCudaErrors(cudaStreamSynchronize(exchange_stream));
    for (int d = 0; d < 32; ++d) {
      recv_request[d] = MPI_REQUEST_NULL;
      send_request[d] = MPI_REQUEST_NULL;
      if (peer[d] == rank || real_count[d] == 0) continue;
      const int count = n_rhs * real_count[d];
      void *rbuf = use_device_mpi
                       ? static_cast<void *>(packed_scalars(device_recv, d, n_rhs))
                       : static_cast<void *>(packed_scalars(host_recv, d, n_rhs));
      const int source_direction = d ^ 1;
      checkMpiErrors(_MPI_Irecv<U>(rbuf, count, peer[d], 700 + source_direction,
                              set_ptr->comm, &recv_request[d]));
    }
    checkCudaErrors(cudaEventRecord(input_ready, compute_stream));
    checkCudaErrors(cudaStreamWaitEvent(exchange_stream, input_ready, 0));
    const long long total =
        32LL * n_rhs * static_cast<long long>(slot_complex);
    const int blocks = static_cast<int>((total + 255) / 256);
    mrhs_coarse_pack_halo_batch<U><<<blocks, 256, 0, exchange_stream>>>(
        device_send, device_in, E, X, Y, Z, Lt, grid[0], grid[1], grid[2],
        grid[3], static_cast<int>(max_face), n_rhs);
    checkCudaErrors(cudaGetLastError());
    for (int h = 0; h < 32; ++h) {
      if (peer[h] != rank || real_count[h] == 0) continue;
      const int source_direction = h ^ 1;
      const size_t bytes_rhs =
          slot_complex * sizeof(LatticeComplex<U>);
      const size_t bytes = static_cast<size_t>(n_rhs) * bytes_rhs;
      const size_t dst_offset =
          static_cast<size_t>(h) * static_cast<size_t>(n_rhs) * bytes_rhs;
      const size_t src_offset = static_cast<size_t>(source_direction) *
                                static_cast<size_t>(n_rhs) * bytes_rhs;
      checkCudaErrors(cudaMemcpyAsync(
          static_cast<char *>(device_recv) + dst_offset,
          static_cast<const char *>(device_send) + src_offset, bytes,
          cudaMemcpyDeviceToDevice, exchange_stream));
    }
    if (!use_device_mpi) {
      for (int d = 0; d < 32; ++d) {
        if (peer[d] == rank || real_count[d] == 0) continue;
        const size_t bytes = static_cast<size_t>(n_rhs) *
                             slot_complex * sizeof(LatticeComplex<U>);
        const size_t offset =
            static_cast<size_t>(d) * static_cast<size_t>(n_rhs) *
            slot_complex * sizeof(LatticeComplex<U>);
        checkCudaErrors(cudaMemcpyAsync(
            static_cast<char *>(host_send) + offset,
            static_cast<const char *>(device_send) + offset, bytes,
            cudaMemcpyDeviceToHost, exchange_stream));
      }
    }
    checkCudaErrors(cudaStreamSynchronize(exchange_stream));
    if (prof_pack_ms != nullptr) {
      *prof_pack_ms += std::chrono::duration<double, std::milli>(
          std::chrono::high_resolution_clock::now() - prof_t0).count();
    }
    for (int d = 0; d < 32; ++d) {
      if (peer[d] == rank || real_count[d] == 0) continue;
      const int count = n_rhs * real_count[d];
      const void *sbuf = use_device_mpi
                             ? static_cast<const void *>(
                                   packed_scalars(device_send, d, n_rhs))
                             : static_cast<const void *>(
                                   packed_scalars(host_send, d, n_rhs));
      checkMpiErrors(_MPI_Isend<U>(sbuf, count, peer[d], 700 + d,
                              set_ptr->comm, &send_request[d]));
    }
    active = true;
  }

  void finish(cudaStream_t compute_stream) {
    if (!multi || !active) return;
    const auto wait_t0 = std::chrono::high_resolution_clock::now();
    checkMpiErrors(MPI_Waitall(request_count, recv_request, MPI_STATUSES_IGNORE));
    checkMpiErrors(MPI_Waitall(request_count, send_request, MPI_STATUSES_IGNORE));
    if (prof_wait_ms != nullptr) {
      *prof_wait_ms += std::chrono::duration<double, std::milli>(
          std::chrono::high_resolution_clock::now() - wait_t0).count();
    }
    const int n_rhs = active_n_rhs;
    if (!use_device_mpi) {
      if (compact_axis >= 0) {
        const size_t bytes_side =
            static_cast<size_t>(n_rhs) * slot_complex *
            sizeof(LatticeComplex<U>);
        for (int side = 0; side < 2; ++side) {
          if (compact_peer[side] == rank) continue;
          const size_t byte_offset = static_cast<size_t>(side) * bytes_side;
          checkCudaErrors(cudaMemcpyAsync(
              static_cast<char *>(device_recv) + byte_offset,
              static_cast<const char *>(host_recv) + byte_offset,
              bytes_side, cudaMemcpyHostToDevice, exchange_stream));
        }
      } else {
        for (int d = 0; d < 32; ++d) {
          if (peer[d] == rank || real_count[d] == 0) continue;
          const size_t bytes = static_cast<size_t>(n_rhs) *
                               slot_complex * sizeof(LatticeComplex<U>);
          const size_t offset = static_cast<size_t>(d) *
                                static_cast<size_t>(n_rhs) * slot_complex *
                                sizeof(LatticeComplex<U>);
          checkCudaErrors(cudaMemcpyAsync(
              static_cast<char *>(device_recv) + offset,
              static_cast<const char *>(host_recv) + offset, bytes,
              cudaMemcpyHostToDevice, exchange_stream));
        }
      }
    }
    const long long total = (compact_axis >= 0)
                                ? 2LL * n_rhs *
                                      static_cast<long long>(slot_complex)
                                : 32LL * n_rhs *
                                      static_cast<long long>(slot_complex);
    const int blocks = static_cast<int>((total + 255) / 256);
    if (compact_axis >= 0) {
      mrhs_coarse_unpack_axis_halo_batch<U>
          <<<blocks, 256, 0, exchange_stream>>>(
              device_halo_buf, device_recv, E, X, Y, Z, Lt, compact_axis, n_rhs);
    } else {
      mrhs_coarse_unpack_halo_batch<U>
          <<<blocks, 256, 0, exchange_stream>>>(
              device_halo_buf, device_recv, E, X, Y, Z, Lt, grid[0], grid[1],
              grid[2], grid[3], static_cast<int>(max_face), n_rhs);
    }
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaEventRecord(halo_ready, exchange_stream));
    checkCudaErrors(cudaStreamWaitEvent(compute_stream, halo_ready, 0));
    active = false;
  }

  // The unpack layout uses the tile width passed to begin(); store it so
  // finish() stages the same width even if a later tile is narrower.
};

}  // namespace mrhs_detail
}  // namespace qcu
#endif
