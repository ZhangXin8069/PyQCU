#ifndef _MULTIGRID_QUDA_DEMUX_H
#define _MULTIGRID_QUDA_DEMUX_H
#include "./lattice_complex.h"

namespace qcu {

// ---------------------------------------------------------------------------
// Device demux for the tagged 33-run setup.
//
// The host demux builds, per coarse site, the normal equations of the 33
// shift targets, Cholesky-factors them and solves for every (out,in) pair,
// then distributes the coefficients onto the stencil tensors.  That is the
// only host-side part of the tagged setup (L24 block-4 ~1.8 s, L32 block-2
// ~5 s, compute bound: 33^2 x E^2 complex MACs per site).
//
// This kernel does the same work with one block per coarse site:
//   shared: tagc[33*kMaxNb] (conjugated tags at the site's targets),
//           work[kMaxNb*kMaxNb] (normal matrix, Cholesky in place)
//   threads: one per (out,in) pair for the rhs, solve and distribution.
// The arithmetic mirrors the host code (double precision, r ascending for
// every accumulation); the only expected difference is the final bits of
// the Cholesky solve.
// ---------------------------------------------------------------------------

// Shift components of the 33-point star (same table as the host demux).
__device__ inline void quda_demux_shift(int s, int &dx, int &dy, int &dz,
                                        int &dt) {
  if (s == 0) {
    dx = dy = dz = dt = 0;
    return;
  }
  if (s <= 8) {
    const int raw = s - 1;
    const int dim = raw / 2;
    const int sign = (raw % 2 == 0) ? 1 : -1;
    dx = (dim == 0) ? sign : 0;
    dy = (dim == 1) ? sign : 0;
    dz = (dim == 2) ? sign : 0;
    dt = (dim == 3) ? sign : 0;
    return;
  }
  const int raw = s - 9;
  const int pair = raw / 4;
  const int encoding = raw % 4;
  // pair: 0=(x,y) 1=(x,z) 2=(x,t) 3=(y,z) 4=(y,t) 5=(z,t)
  const int d1 = (pair == 0 || pair == 1 || pair == 2) ? 0
                 : (pair == 3 || pair == 4) ? 1 : 2;
  const int d2 = (pair == 0) ? 1
                 : (pair == 1 || pair == 3) ? 2 : 3;
  // encoding: 0=(+,+) 1=(-,-) 2=(+,-) 3=(-,+)
  const int s1 = (encoding == 1 || encoding == 3) ? -1 : 1;
  const int s2 = (encoding == 1 || encoding == 2) ? -1 : 1;
  dx = dy = dz = dt = 0;
  if (d1 == 0) dx = s1; else if (d1 == 1) dy = s1;
  else if (d1 == 2) dz = s1; else dt = s1;
  if (d2 == 0) dx = s2; else if (d2 == 1) dy = s2;
  else if (d2 == 2) dz = s2; else dt = s2;
}

__device__ inline double2 quda_demux_mul(double2 a, double2 b) {
  return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ inline double2 quda_demux_conj(double2 a) {
  return make_double2(a.x, -a.y);
}

template <typename T>
__global__ void multigrid_quda_demux(
    void *w_sit, void *w_nn, void *w_dg, const void *q_dev,
    const void *tags_dev, int *status, int E, int Xc, int Yc, int Zc,
    int Tc, int write_diag) {
  constexpr int kMaxNb = 33;
  const int64_t coarse_volume =
      static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t c = blockIdx.x;
  if (c >= coarse_volume) return;

  extern __shared__ unsigned char shared_raw[];
  int *targets = reinterpret_cast<int *>(shared_raw);
  int *multiplicity = targets + 33;
  int *target_index = multiplicity + 33;
  // double2 needs 16-byte alignment: 3*33 ints = 396 B, so round the int
  // block up to 400 B before the vector arrays (264-byte offsets are
  // misaligned and silently corrupt the staging).
  constexpr int kIntBlock = ((3 * 33 * static_cast<int>(sizeof(int)) + 15) /
                             16) * 16;
  double2 *tagc = reinterpret_cast<double2 *>(shared_raw + kIntBlock);
  double2 *work = tagc + 33 * kMaxNb;  // normal matrix / Cholesky factor

  const LatticeComplex<T> *q =
      static_cast<const LatticeComplex<T> *>(q_dev);
  const LatticeComplex<T> *tags =
      static_cast<const LatticeComplex<T> *>(tags_dev);
  const int tid = static_cast<int>(threadIdx.x);

  // ---- targets, multiplicity and shift->slot map (thread 0) ----
  if (tid == 0) {
    int center[4];
    int64_t rest = c;
    center[3] = static_cast<int>(rest % Tc);
    rest /= Tc;
    center[2] = static_cast<int>(rest % Zc);
    rest /= Zc;
    center[1] = static_cast<int>(rest % Yc);
    center[0] = static_cast<int>(rest / Yc);
    int nb = 0;
    for (int s = 0; s < 33; ++s) {
      int dx, dy, dz, dt;
      quda_demux_shift(s, dx, dy, dz, dt);
      const int coord[4] = {(center[0] + dx + Xc) % Xc,
                            (center[1] + dy + Yc) % Yc,
                            (center[2] + dz + Zc) % Zc,
                            (center[3] + dt + Tc) % Tc};
      const int64_t target =
          ((static_cast<int64_t>(coord[0]) * Yc + coord[1]) * Zc +
           coord[2]) * Tc + coord[3];
      int slot = -1;
      for (int k = 0; k < nb; ++k) {
        if (targets[k] == target) { slot = k; break; }
      }
      if (slot < 0) {
        slot = nb++;
        targets[slot] = static_cast<int>(target);
        multiplicity[slot] = 0;
      }
      target_index[s] = slot;
      multiplicity[slot] += 1;
    }
  }
  __syncthreads();
  // nb is only needed by thread 0 for the loops below; recompute it cheaply
  // as the number of distinct slots (target_index max + 1).
  int nb = 0;
  for (int s = 0; s < 33; ++s) {
    const int candidate = target_index[s] + 1;
    if (candidate > nb) nb = candidate;
  }
  __syncthreads();

  // ---- conjugated tags at this site's targets ----
  for (int idx = tid; idx < 33 * nb; idx += blockDim.x) {
    const int r = idx / nb;
    const int a = idx - r * nb;
    const LatticeComplex<T> tv =
        tags[static_cast<int64_t>(r) * coarse_volume + targets[a]];
    tagc[idx] = make_double2(tv.real(), -tv.imag());
  }
  __syncthreads();

  // ---- normal equations normal[a][b] = sum_r conj(t_a) t_b ----
  for (int idx = tid; idx < nb * nb; idx += blockDim.x) {
    const int a = idx / nb;
    const int b = idx - a * nb;
    double2 sum = make_double2(0.0, 0.0);
    for (int r = 0; r < 33; ++r) {
      const LatticeComplex<T> tv =
          tags[static_cast<int64_t>(r) * coarse_volume + targets[b]];
      sum.x += tagc[r * nb + a].x * tv.real() -
               tagc[r * nb + a].y * tv.imag();
      sum.y += tagc[r * nb + a].x * tv.imag() +
               tagc[r * nb + a].y * tv.real();
    }
    work[idx] = sum;
  }
  __syncthreads();

  // ---- Cholesky (thread 0; nb <= 33) ----
  __shared__ int chol_ok;
  if (tid == 0) {
    chol_ok = 1;
    for (int i = 0; i < nb && chol_ok; ++i) {
      for (int j = 0; j <= i; ++j) {
        double2 sum = work[i * nb + j];
        for (int k = 0; k < j; ++k) {
          const double2 lik = work[i * nb + k];
          const double2 ljk = work[j * nb + k];
          const double2 prod = quda_demux_mul(lik, quda_demux_conj(ljk));
          sum.x -= prod.x;
          sum.y -= prod.y;
        }
        if (i == j) {
          if (sum.x <= 0.0 || !isfinite(sum.x)) { chol_ok = 0; break; }
          work[i * nb + i] = make_double2(sqrt(sum.x), 0.0);
        } else {
          const double2 ljj = work[j * nb + j];
          work[i * nb + j] = make_double2(sum.x / ljj.x, sum.y / ljj.x);
        }
      }
    }
  }
  __syncthreads();
  if (!chol_ok) {
    atomicOr(status, 1);
    return;
  }

  // ---- per-(out,in) rhs, solve and distribution ----
  LatticeComplex<T> *sit = static_cast<LatticeComplex<T> *>(w_sit);
  LatticeComplex<T> *nn = static_cast<LatticeComplex<T> *>(w_nn);
  LatticeComplex<T> *dg = static_cast<LatticeComplex<T> *>(w_dg);
  const int64_t field = static_cast<int64_t>(E) * E * coarse_volume;
  // Precompute M = N^{-1} T^H in place in tagc (row r holds the solution
  // for the r-th right-hand side).  Each of the nb columns is solved once
  // by one thread instead of repeating forward/back substitution for every
  // (out,in) pair.
  double2 xbuf[kMaxNb];
  if (tid < 33) {
    for (int a = 0; a < nb; ++a) xbuf[a] = tagc[tid * nb + a];
    for (int i = 0; i < nb; ++i) {
      double2 sum = xbuf[i];
      for (int k = 0; k < i; ++k) {
        const double2 lik = work[i * nb + k];
        sum.x -= lik.x * xbuf[k].x - lik.y * xbuf[k].y;
        sum.y -= lik.x * xbuf[k].y + lik.y * xbuf[k].x;
      }
      const double2 lii = work[i * nb + i];
      xbuf[i] = make_double2(sum.x / lii.x, sum.y / lii.x);
    }
    for (int i = nb - 1; i >= 0; --i) {
      double2 sum = xbuf[i];
      for (int k = i + 1; k < nb; ++k) {
        const double2 lki = quda_demux_conj(work[k * nb + i]);
        sum.x -= lki.x * xbuf[k].x - lki.y * xbuf[k].y;
        sum.y -= lki.x * xbuf[k].y + lki.y * xbuf[k].x;
      }
      const double2 lii = work[i * nb + i];
      xbuf[i] = make_double2(sum.x / lii.x, sum.y / lii.x);
    }
    for (int a = 0; a < nb; ++a) tagc[tid * nb + a] = xbuf[a];
  }
  __syncthreads();
  for (int oi = tid; oi < E * E; oi += blockDim.x) {
    for (int a = 0; a < nb; ++a) {
      double2 sum = make_double2(0.0, 0.0);
      for (int r = 0; r < 33; ++r) {
        const LatticeComplex<T> qv =
            q[static_cast<int64_t>(r) * field +
              static_cast<int64_t>(oi) * coarse_volume + c];
        const double2 tc = tagc[r * nb + a];
        sum.x += tc.x * qv.real() - tc.y * qv.imag();
        sum.y += tc.x * qv.imag() + tc.y * qv.real();
      }
      xbuf[a] = sum;
    }
    // distribute: s=0 sit, s=1..8 nn, s=9..32 diag
    const int out = oi / E;
    const int in = oi - out * E;
    for (int s = 0; s < 33; ++s) {
      const int slot = target_index[s];
      const double share = 1.0 / static_cast<double>(multiplicity[slot]);
      const double2 yv = xbuf[slot];
      const LatticeComplex<T> value(
          static_cast<T>(yv.x * share), static_cast<T>(yv.y * share));
      // The stencil is stored at the CENTRE site: hnn[dir][c] multiplies the
      // field at c + shift.  Writing at the target instead misplaced every
      // shifted coefficient (sit stayed correct because its target IS the
      // centre -- 2026-12-13).
      const int64_t site = c;
      if (s == 0) {
        sit[static_cast<int64_t>(oi) * coarse_volume + site] = value;
      } else if (s <= 8) {
        const int raw = s - 1;
        const int dim = raw / 2;
        const int negative = raw % 2;
        const int direction = (negative == 0 ? 0 : 1) * 4 + dim;
        nn[static_cast<int64_t>(direction) * field +
           static_cast<int64_t>(oi) * coarse_volume + site] = value;
      } else if (write_diag) {
        const int raw = s - 9;
        const int pair = raw / 4;
        const int encoding = raw % 4;
        const int combination =
            encoding == 0 ? 0 : encoding == 1 ? 3 : encoding == 2 ? 1 : 2;
        const int direction = combination * 6 + pair;
        dg[static_cast<int64_t>(direction) * field +
           static_cast<int64_t>(oi) * coarse_volume + site] = value;
      }
    }
  }
}

} // namespace qcu
#endif
