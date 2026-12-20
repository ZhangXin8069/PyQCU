#ifndef _LATTICE_CLOVER_MULTIGRID_H
#define _LATTICE_CLOVER_MULTIGRID_H
/**
 * @file lattice_clover_multigrid.h
 * @brief Multi-threaded, multi-precision CUDA C++ Multigrid solver with BiStabCG
 *        smoothing and V-cycle coarse-grid correction.
 *
 * @note HISTORICAL header (2026-08-01 era, written when the algorithm was a
 * Python-mirroring parity BiCGStab+V-cycle).  The current architecture (outer
 * FGMRES(10)+MR default, CA-GCR/BiCGStabL arms, 33-tensor coarse stencil,
 * block-subspace null vectors, FGMRES-GATE, mixed coarse/fine64) is described
 * by the ALGORITHM-NOTE block immediately after `namespace qcu {` below.
 * Several statements in this old comment (e.g. "BiStabCG smoothing", full-site
 * V-cycle residual) describe the legacy `run()` path, not the default; read the
 * ALGORITHM-NOTE first.
 *
 * Algorithm: mirrors pyqcu/solver/_multigrid.py.
 * Target API:  applyCloverBistabCgDslashQcu (parity-preconditioned Clover dslash).
 *
 * KEY FIXES (2026-08-01):
 *   1. V-cycle restriction now uses FULL-SITE residual (even=0, odd=r_o_full)
 *      computed by reconstructing x_e and applying the full Dirac operator components.
 *   2. Prolongation result is converted from full-site to parity-split odd before
 *      adding to x_o (matching the Python code's e_fine = e_fine_eo[1]).
 *   3. BiStabCG state (p, v, s, t, rho_prev, alpha, omega) is fully reset after
 *      each V-cycle correction, preventing stale-state divergence.
 *   4. num_restart is read from params[_MG_LEVEL1_NUM_RESTART_] instead of hardcoded.
 *   5. Coarse-level smoothing uses tolerance-based convergence instead of fixed
 *      iteration counts.
 *   6. Full 5-stream synchronization at the bottom of each BiStabCG iteration.
 *   7. Parity-split ↔ full-site layout conversion kernels for MG inter-grid transfers.
 *
 * Sync pattern: matches LatticeCloverBistabCg::_run() exactly for maximum performance.
 * Stream architecture (5 streams, same as reference):
 *   main (strm):   dslash operations
 *   _a_:           dot(r_tilde,r) → give_1beta → give_p → give_s → give_r
 *   _b_:           give_1rho_prev → give_x_o
 *   _c_:           dot(t,s), dot(r,r) convergence check
 *   _d_:           dot(r_tilde,v) → give_1alpha → dot(t,t) → give_1omega
 */
#include "./bistabcg.h"
#include "./define.h"
#include "./lattice_clover_dslash.h"
#include "./lattice_cuda.h"
#include "./lattice_mpi.h"
#include "./lattice_multigrid.h"
#include "./lattice_wilson_dslash.h"
#include "./multigrid.h"
#include "./lattice_sap.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <vector>
#include <complex>

namespace qcu {
// ALGORITHM-NOTE (2026-12-18): LatticeCloverMultigrid is the main
// Legacy-MultiGrid implementation of CUDA/DCU QCU (the applyCloverMultigridQcu
// backend). Full data flow:
//   1. Fine-level system: odd-even Schur operator S = A_oo - κ² D_oe A_ee^{-1} D_eo,
//      acting on the `[12, X, Y, Z, T/2]` odd half-field; `prepare_b__o()`
//      constructs b__o from the full-lattice RHS (same Schur definition as
//      standalone Clover BiCGStab).
//   2. Outer Krylov (`run()` dispatch; zero word defaults to FGMRES(10)|MR|post20):
//        - `run_fgmres()`: right-preconditioned FGMRES(m=10) + Givens QR (restart
//          fixed at m=10; `_MG_MODE_FGMRES_` bit 1), optionally with `FGMRES-GATE`
//          gating;
//        - `run_ca_gcr()`: communication-avoiding block GCR with block_dim=4
//          (bit 8, effectively deprecated/comparison only);
//        - `run_bicgstab_l()` (bit 128), old plain BiCGStab (bit 512), CG
//          (bit 256 fail-closed: γ5S indefinite) are comparison only;
//        - each outer iteration computes `fine_dslash_op` (S·v); FGMRES uses
//          `apply_mg_prec` / `apply_mg_prec_mixed` as right preconditioner.
//   3. V-cycle preconditioner `apply_mg_prec(out, in)` (`apply_mg_prec_mixed`
//      is the mixed hierarchy version):
//        pre-smooth (MR / Chebyshev / fixed-step CG; `_MG_MU_PRE_` <0 -> 0 steps,
//        0 (unset) -> default 4, >0 -> step count)
//        -> fine residual r = in - S·out -> restrict(P^H) -> recursive coarse
//        level (`coarse_correction`/`k_cycle_correction` + `coarse_solver`)
//        -> prolong(P) -> post-smooth (mu_post steps of MR/Chebyshev)
//      The coarse-level operator is the materialized 33-point 33-tensor stencil
//      `A_c = P^H S P` (sit + 8 NN hop_nn + 24 diag hop_diag), called by
//      `coarse_dslash_op` via `multigrid_coarse_dslash_wide*`; coarse correction
//      supports V/W/F/K recursion (W/F differ from V only for >2 levels; K uses
//      m=2 FGMRES recursive preconditioning).
//   4. Coarse solve/smoothing: `coarse_smoother_run` dispatches MR/Chebyshev/
//      fixed-step CG (guarded scalar updates all in device_vals, fixed step count
//      without host sync); `coarse_solver` uses guarded BiCGStab
//      (`multigrid_coarse_solve` single-CTA cooperative kernel or multi-rank host
//      coordinated version) -- the coarse Schur operator is non-Hermitian, CG is
//      historical comparison only.
//   5. Hierarchy/assets: `init()` reads levels[0..4] from params, parses outer
//      mode bits (`parse_params`), sets up `MgLevelState`, and queries
//      block-diagonal Clover; external coarse pointers are bound via
//      `set_coarse_ops(fl, nv, hnn, hdg, sit, nv_left)` (especially Galerkin
//      transition >=2 / left null basis). Null vectors and stencils are generated
//      by `multigrid.cu` builders (block-subspace + CGS2, tagged 33-run, local
//      patch builder, tagged transition builder).
//   6. Mixed precision:
//        - mixed coarse hierarchy (when the driver/worker sets
//          `PYQCU_MG_COARSE_C64=1` and `_MG_LEVEL1_DATA_TYPE_` to c64): outer
//          level 0 remains T(c128), coarse levels use the c64
//          `LatticeSet<float>` / cast kernels per `level_data_type[]`;
//          `parse_params()` sets `mixed_precision=true` whenever any coarse
//          level's data type differs from fine; `run_mixed()` is the old
//          Legacy-MG mixed hierarchy (BiCGStab outer + mixed V-cycle), not
//          standalone Clover BiCGStab (I31 correction; the log line
//          "Mixed-precision BiCGStab: N fine iterations" is a historical
//          misnomer).
//        - `PYQCU_MG_FINE64=1` (G9): `setup_fine64()` builds a c64 fine mirror
//          (smoothing/dslash/residual done in <float>, outer layer c128), and can
//          be combined with mixed_coarse.
//   7. Gating/logging: FGMRES-GATE (see the note inside run_fgmres) permanently
//      disables MG preconditioning under a weak preconditioner and prints native
//      verbose logs (worker reports preconditioner_gate_events/disabled); this is
//      not a math error but protection. `_MG_USE_INIT_GUESS_` warm start must be
//      respected in run_fgmres/run_ca_gcr/run_bicgstab_l/run; `set_ptr->
//      last_iterations` records the true outer iteration count.
// Maintenance hint: this file and src/multigrid.cu have many stale comments
// (historical fix records); when changing core steps update this overview, the
// corresponding function comments, `AGENTS.md`, and
// `docs/kupl_vs_cuda_algorithms_20261114.md` (KUPL alignment matrix/menu)
// together.

// Recursive cycle selected by the _MG_USE_OUTER_MODE_ mode bits.  V is the
// backwards-compatible default (no cycle bit set).
enum class MgCycleKind { V = 0, W = 1, F = 2, K = 3 };

// G9: fine-layer c64 mirror.  These casts are only used when
// PYQCU_MG_FINE64=1 and T = complex<double>; the c64 fine dslash then runs on
// a dedicated LatticeSet<float> while the outer Krylov stays in T.
static __global__ void mg_cast_128_to_64_kernel(
    LatticeComplex<float> *dst, const LatticeComplex<double> *src, size_t n) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; index < n; index += stride) {
    dst[index] = LatticeComplex<float>(
        static_cast<float>(src[index]._data.x),
        static_cast<float>(src[index]._data.y));
  }
}
static __global__ void mg_cast_64_to_128_kernel(
    LatticeComplex<double> *dst, const LatticeComplex<float> *src, size_t n) {
  size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; index < n; index += stride) {
    dst[index] = LatticeComplex<double>(
        static_cast<double>(src[index]._data.x),
        static_cast<double>(src[index]._data.y));
  }
}
inline void mg_cast_128_to_64(
    LatticeComplex<float> *dst, const LatticeComplex<double> *src, size_t n,
    cudaStream_t stream) {
  if (n == 0) return;
  const int block = 256;
  int grid = static_cast<int>((n + block - 1) / block);
  if (grid > 65535) grid = 65535;
  mg_cast_128_to_64_kernel<<<grid, block, 0, stream>>>(dst, src, n);
}
inline void mg_cast_64_to_128(
    LatticeComplex<double> *dst, const LatticeComplex<float> *src, size_t n,
    cudaStream_t stream) {
  if (n == 0) return;
  const int block = 256;
  int grid = static_cast<int>((n + block - 1) / block);
  if (grid > 65535) grid = 65535;
  mg_cast_64_to_128_kernel<<<grid, block, 0, stream>>>(dst, src, n);
}

/**
 * @brief Single-block reduction dot product for tiny coarse-level vectors.
 * Computes <a,b> = Σ conj(a[i])·b[i] into *out (device_vals[vals_idx]).
 * Coarse vectors are a few thousand complex elements, so this avoids the
 * cublasDot launch + D2H/H2D memcpy overhead that dominated coarse solves
 * (416 ms of a 1.9 s solve before this kernel was introduced).
 *
 * 2026-08-15 dev76: large-lattice coarse levels (16x16x16x32 lv1 has
 * E=48 × 8x8x8x8 = 196608 elements) made the single-block version the
 * dominant coarse-solve cost (~768 serial adds per thread).  The new
 * multi-block path coarse_dot_kernel_multi + coarse_dot_reduce_kernel
 * (grid-stride, then a 1-block second reduction) restores parallelism.
 */
template <typename T, int NT>
__global__ void coarse_dot_kernel(const LatticeComplex<T> *a,
                                  const LatticeComplex<T> *b, int n,
                                  LatticeComplex<T> *out) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data sdata[NT];
  int idx = threadIdx.x;
  LatticeComplex<T> sum(0, 0);
  for (int i = idx; i < n; i += NT) sum += a[i].conj() * b[i];
  sdata[idx].x = sum.real();
  sdata[idx].y = sum.imag();
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (idx < s) {
      sdata[idx].x += sdata[idx + s].x;
      sdata[idx].y += sdata[idx + s].y;
    }
    __syncthreads();
  }
  if (idx == 0)
    out[0] = LatticeComplex<T>(sdata[0].x, sdata[0].y);
}

// Multi-block grid-stride reduction: partials[bid] = block-local <a,b> slice.
template <typename T, int NT>
__global__ void coarse_dot_kernel_multi(const LatticeComplex<T> *a,
                                        const LatticeComplex<T> *b, int n,
                                        LatticeComplex<T> *partials) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data sdata[NT];
  int idx = threadIdx.x, bid = blockIdx.x, nblk = gridDim.x;
  int stride = nblk * NT;
  LatticeComplex<T> sum(0, 0);
  for (int i = bid * NT + idx; i < n; i += stride) sum += a[i].conj() * b[i];
  sdata[idx].x = sum.real();
  sdata[idx].y = sum.imag();
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (idx < s) {
      sdata[idx].x += sdata[idx + s].x;
      sdata[idx].y += sdata[idx + s].y;
    }
    __syncthreads();
  }
  if (idx == 0)
    partials[bid] = LatticeComplex<T>(sdata[0].x, sdata[0].y);
}

// Second reduction over nblk partials (1 block).
template <typename T, int NT>
__global__ void coarse_dot_reduce_kernel(const LatticeComplex<T> *partials,
                                         int nblk, LatticeComplex<T> *out) {
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data sdata[NT];
  int idx = threadIdx.x;
  LatticeComplex<T> sum(0, 0);
  for (int i = idx; i < nblk; i += NT) sum += partials[i];
  sdata[idx].x = sum.real();
  sdata[idx].y = sum.imag();
  __syncthreads();
  for (int s = NT / 2; s > 0; s >>= 1) {
    if (idx < s) {
      sdata[idx].x += sdata[idx + s].x;
      sdata[idx].y += sdata[idx + s].y;
    }
    __syncthreads();
  }
  if (idx == 0)
    out[0] = LatticeComplex<T>(sdata[0].x, sdata[0].y);
}

// ====================================================================
// dev84: DEVICE-SIDE CG scalars for the MG smoother (apply_mg_prec).
// --------------------------------------------------------------------
// The previous smoother read rr/pv to the host once per CG step (2 host
// syncs × μ_pre steps per V-cycle ≈ several ms of pure latency).  These
// kernels keep α/β/rr entirely in device_vals — the smoother loop then
// runs with ZERO host syncs (fixed step count, quda Nsteps semantics).
//   _tmp0_     : rr        (<r,r>, real)
//   _tmp1_     : pv        (<p,Ap>, real)
//   _rho_prev_ : rr_prev   (for β, free in the smoother context)
//   _alpha_    : α = rr/pv
//   _beta_     : β = rr_new/rr
// ====================================================================
template <typename T>
__global__ void mg_cg_give_alpha(LatticeComplex<T> *dv) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    T pv = dv[_tmp1_].real();
    if (pv < (T)0) pv = -pv;
    if (pv < (T)1e-30) { LatticeComplex<T> z((T)0, (T)0); dv[_alpha_] = z; }
    else {
      LatticeComplex<T> a(dv[_tmp0_].real() / pv, (T)0);
      dv[_alpha_] = a;
    }
  }
}

template <typename T>
__global__ void mg_cg_update_xr(LatticeComplex<T> *x, const LatticeComplex<T> *p,
                                LatticeComplex<T> *r, const LatticeComplex<T> *ap,
                                const LatticeComplex<T> *dv, int n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)n) return;
  LatticeComplex<T> al = dv[_alpha_];
  x[i] = x[i] + al * p[i];
  r[i] = r[i] - al * ap[i];
}

template <typename T>
__global__ void mg_cg_give_beta(LatticeComplex<T> *dv) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> rrn = dv[_tmp0_], rrp = dv[_rho_prev_];
    T denom = rrp.real();
    LatticeComplex<T> b((T)0, (T)0);
    if (denom > (T)1e-30) b = LatticeComplex<T>(rrn.real() / denom, (T)0);
    dv[_beta_] = b;
    dv[_rho_prev_] = rrn;   // rr_prev <- rr_new
  }
}

template <typename T>
__global__ void mg_cg_update_p(LatticeComplex<T> *p, const LatticeComplex<T> *r,
                               const LatticeComplex<T> *dv, int n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)n) return;
  p[i] = r[i] + dv[_beta_] * p[i];
}

template <typename T> __device__ inline bool mg_bad(T re, T im);

// QUDA-style minimal-residual smoother.  For a non-Hermitian coarse
// operator, MR uses the current residual itself as the correction direction:
//   Ar = A r,  alpha = <Ar,r>/<Ar,Ar>,
//   x <- x + alpha r,  r <- r - alpha Ar.
// The two dots and alpha stay on the device so this remains a fixed-step,
// synchronization-free smoother just like the existing CG path.  A zero or
// invalid denominator is treated as a no-op; this is the smoother analogue of
// the guarded BiCGStab scalar updates and prevents a singular coarse stencil
// from poisoning the enclosing solve with NaNs.
template <typename T>
__global__ void mg_mr_give_alpha(LatticeComplex<T> *dv) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> num = dv[_tmp0_];  // <Ar,r>
    LatticeComplex<T> den = dv[_tmp1_];  // <Ar,Ar>
    T d = den.real();
    bool bad = mg_bad<T>(num.real(), num.imag()) ||
               mg_bad<T>(den.real(), den.imag()) || d <= (T)1e-30;
    if (bad) {
      dv[_alpha_] = LatticeComplex<T>((T)0, (T)0);
    } else {
      LatticeComplex<T> alpha = num / LatticeComplex<T>(d, (T)0);
      if (mg_bad<T>(alpha.real(), alpha.imag()))
        alpha = LatticeComplex<T>((T)0, (T)0);
      dv[_alpha_] = alpha;
    }
  }
}

template <typename T>
__global__ void mg_mr_update_xr(LatticeComplex<T> *x, LatticeComplex<T> *r,
                                const LatticeComplex<T> *ar,
                                const LatticeComplex<T> *dv, int n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)n) return;
  LatticeComplex<T> alpha = dv[_alpha_];
  x[i] = x[i] + alpha * r[i];
  r[i] = r[i] - alpha * ar[i];
}

// ====================================================================
// Fixed-step Chebyshev semi-iteration for smoothing.
// --------------------------------------------------------------------
// The usual Chebyshev smoother assumes a positive-real spectrum.  The
// coarse Schur operator used by this backend is only gamma5-Hermitian, so
// this is intentionally an explicit, approximate smoother rather than a
// replacement for BiCGStab.  The host supplies conservative bounds and the
// kernels reject non-finite updates.  A rejected update leaves the previous
// finite vector untouched; this is important because a bad polynomial step
// must not poison the enclosing Krylov solve.
// ====================================================================
template <typename T>
__device__ inline bool mg_cheb_bad(const LatticeComplex<T> &z) {
  return !((z.real() == z.real()) && (z.imag() == z.imag()) &&
           fabs(z.real()) != INFINITY && fabs(z.imag()) != INFINITY);
}

template <typename T>
__global__ void mg_cheb_update_p_x(LatticeComplex<T> *p, LatticeComplex<T> *x,
                                   const LatticeComplex<T> *r, T alpha, T beta,
                                   int n, int *bad) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)n) return;
  LatticeComplex<T> pi = p[i];
  LatticeComplex<T> ri = r[i];
  LatticeComplex<T> xi = x[i];
  if (mg_cheb_bad(pi) || mg_cheb_bad(ri) || mg_cheb_bad(xi)) {
    if (bad != nullptr) atomicExch(bad, 1);
    return;
  }
  LatticeComplex<T> pn = ri * alpha + pi * beta;
  LatticeComplex<T> xn = xi + pn;
  if (mg_cheb_bad(pn) || mg_cheb_bad(xn)) {
    if (bad != nullptr) atomicExch(bad, 1);
    return;
  }
  p[i] = pn;
  x[i] = xn;
}

template <typename T>
__global__ void mg_cheb_update_r(LatticeComplex<T> *r,
                                 const LatticeComplex<T> *ap, int n,
                                 int *bad) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= (size_t)n) return;
  LatticeComplex<T> ri = r[i];
  LatticeComplex<T> ai = ap[i];
  if (mg_cheb_bad(ri) || mg_cheb_bad(ai)) {
    if (bad != nullptr) atomicExch(bad, 1);
    return;
  }
  LatticeComplex<T> rn = ri - ai;
  if (mg_cheb_bad(rn)) {
    if (bad != nullptr) atomicExch(bad, 1);
    return;
  }
  r[i] = rn;
}

// ====================================================================
// dev84: GUARDED BiCGStab scalar updates for the SYNC-FREE coarse solve.
// --------------------------------------------------------------------
// The coarse Schur operator A_c = Pᵀ S P of a Clover-Wilson Dirac is only
// γ5-Hermitian (S† = γ5 S γ5), NOT Hermitian — measured on 16x32x32x48:
// plain CG DIVERGES there (residual 6084 after 200 steps vs ‖rhs‖≈878),
// so BiCGStab remains the right algorithm class.  But a FIXED-STEP
// sync-free BiCGStab iterates far past convergence where ρ→0 breaks down
// (β = ρ/ρ_prev · α/ω → 0/0 NaN poisoning x_c).  These variants clamp
// every scalar against the stored problem scale (‖b‖² stashed in
// _diff2_tmp_) and against NaN/Inf, turning post-convergence iterations
// into harmless no-ops — the host never reads anything mid-solve.
//   scale units: dots entering these kernels are all ⟨·,·⟩ ~ ‖b‖².
//   thresholds : 1e-13·scale (double) — well below useful signal, far
//                above the fp64 denormal floor.
// ====================================================================
template <typename T> __device__ inline bool mg_bad(T re, T im) {
  return !((re == re) && (im == im) && fabs(re) != INFINITY &&
           fabs(im) != INFINITY);
}

template <typename T>
__device__ inline T mg_abs1(const LatticeComplex<T> &z) {
  return fabs(z.real()) + fabs(z.imag());
}

// Fine-level Krylov updates are not fixed-step smoothing: a small but valid
// denominator can carry useful spectral information.  Keep the fine guard at
// an absolute zero-neighbourhood, so it only handles true breakdowns and
// does not perturb ordinary BiCGStab coefficients through a coarse-style
// relative threshold.
template <typename T>
__device__ inline bool mg_fine_near_zero(const LatticeComplex<T> &z) {
  return mg_bad<T>(z.real(), z.imag()) || mg_abs1(z) <= (T)1e-30;
}

template <typename T>
__global__ void mg_fine_give_1beta_rp(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> rho = vals[_rho_], rp = vals[_rho_prev_];
    LatticeComplex<T> al = vals[_alpha_], om = vals[_omega_];
    bool initial = rp.real() == (T)1 && rp.imag() == (T)0 &&
                   al.real() == (T)1 && al.imag() == (T)0 &&
                   om.real() == (T)1 && om.imag() == (T)0;
    bool bad = mg_fine_near_zero<T>(rho) ||
               mg_bad<T>(rp.real(), rp.imag()) ||
               mg_bad<T>(al.real(), al.imag()) ||
               mg_bad<T>(om.real(), om.imag()) ||
               (!initial && mg_fine_near_zero<T>(rp)) ||
               mg_fine_near_zero<T>(om);
    LatticeComplex<T> beta((T)0, (T)0);
    if (!bad) {
      beta = (rho / rp) * (al / om);
      if (mg_bad<T>(beta.real(), beta.imag()))
        beta = LatticeComplex<T>((T)0, (T)0);
    }
    vals[_beta_] = beta;
    vals[_rho_prev_] = bad ? LatticeComplex<T>((T)1, (T)0) : rho;
  }
}

template <typename T>
__global__ void mg_fine_give_1alpha(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> rho = vals[_rho_], d = vals[_tmp0_];
    LatticeComplex<T> alpha((T)0, (T)0);
    if (!mg_fine_near_zero<T>(rho) && !mg_fine_near_zero<T>(d)) {
      alpha = rho / d;
      if (mg_bad<T>(alpha.real(), alpha.imag()))
        alpha = LatticeComplex<T>((T)0, (T)0);
    }
    vals[_alpha_] = alpha;
  }
}

template <typename T>
__global__ void mg_fine_give_1omega(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> num = vals[_tmp0_], den = vals[_tmp1_];
    LatticeComplex<T> omega((T)0, (T)0);
    if (!mg_fine_near_zero<T>(den) &&
        !mg_bad<T>(num.real(), num.imag())) {
      omega = num / den;
      if (mg_bad<T>(omega.real(), omega.imag()))
        omega = LatticeComplex<T>((T)0, (T)0);
    }
    vals[_omega_] = omega;
  }
}

// Dot products have units of ||rhs||^2.  Use the first-solve norm as their
// scale, while scalar recurrence coefficients (omega, in particular) use an
// absolute floor because they are dimensionless.
template <typename T>
__device__ inline bool mg_near_zero(const LatticeComplex<T> &z, T scale) {
  return mg_bad<T>(scale, (T)0) || scale <= (T)0 ||
         mg_abs1(z) <= (T)1e-13 * scale;
}

template <typename T>
__device__ inline bool mg_small_scalar(const LatticeComplex<T> &z) {
  return mg_bad<T>(z.real(), z.imag()) || mg_abs1(z) <= (T)1e-13;
}

template <typename T>
__device__ inline bool mg_bad_scale(const LatticeComplex<T> &scale) {
  return mg_bad<T>(scale.real(), scale.imag()) || scale.real() <= (T)0;
}

template <typename T>
__global__ void mg_give_1beta(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> scale = vals[_diff2_tmp_];
    T sc = scale.real();
    LatticeComplex<T> rho = vals[_rho_], rp = vals[_rho_prev_];
    LatticeComplex<T> al = vals[_alpha_], om = vals[_omega_];
    bool initial = rp.real() == (T)1 && rp.imag() == (T)0 &&
                   al.real() == (T)1 && al.imag() == (T)0 &&
                   om.real() == (T)1 && om.imag() == (T)0;
    bool bad = mg_bad_scale<T>(scale) || mg_bad<T>(rho.real(), rho.imag()) ||
               mg_bad<T>(rp.real(), rp.imag()) ||
               mg_bad<T>(al.real(), al.imag()) ||
               mg_bad<T>(om.real(), om.imag()) ||
               mg_near_zero<T>(rho, sc) ||
               (!initial && mg_near_zero<T>(rp, sc)) ||
               mg_small_scalar<T>(om);
    LatticeComplex<T> beta((T)0, (T)0);
    if (!bad) {
      beta = (rho / rp) * (al / om);
      if (mg_bad<T>(beta.real(), beta.imag()))
        beta = LatticeComplex<T>((T)0, (T)0);
    }
    vals[_beta_] = beta;
  }
}

template <typename T>
__global__ void mg_give_1alpha(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> scale = vals[_diff2_tmp_];
    T sc = scale.real();
    LatticeComplex<T> rho = vals[_rho_];
    LatticeComplex<T> d = vals[_tmp0_];   // <r_tilde, v>
    bool bad = mg_bad_scale<T>(scale) || mg_bad<T>(rho.real(), rho.imag()) ||
               mg_bad<T>(d.real(), d.imag()) || mg_near_zero<T>(rho, sc) ||
               mg_near_zero<T>(d, sc);
    LatticeComplex<T> alpha((T)0, (T)0);
    if (!bad) {
      alpha = rho / d;
      if (mg_bad<T>(alpha.real(), alpha.imag()))
        alpha = LatticeComplex<T>((T)0, (T)0);
    }
    vals[_alpha_] = alpha;
  }
}

template <typename T>
__global__ void mg_give_1omega(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> scale = vals[_diff2_tmp_];
    T sc = scale.real();
    LatticeComplex<T> num = vals[_tmp0_];   // <t,s>
    LatticeComplex<T> den = vals[_tmp1_];   // <t,t>
    bool bad = mg_bad_scale<T>(scale) || mg_bad<T>(num.real(), num.imag()) ||
               mg_bad<T>(den.real(), den.imag()) || mg_near_zero<T>(den, sc);
    LatticeComplex<T> omega((T)0, (T)0);
    if (!bad) {
      omega = num / den;
      if (mg_bad<T>(omega.real(), omega.imag()))
        omega = LatticeComplex<T>((T)0, (T)0);
    }
    vals[_omega_] = omega;
  }
}

// Coarse-level BiCGStab p/s updates.  The fine-level bistabcg_give_p/give_s
// kernels walk _LAT_SC_ components at the device_vals site stride, which is
// only correct when the coarse dof equals _LAT_SC_ (12).  For E != 12 the
// stride becomes vec_sz/12 and scrambles the components, so every E != 12
// hierarchy had silently wrong coarse Krylov directions.
template <typename T>
__global__ void mg_give_p_dof(void *device_p, void *device_z, void *device_v,
                              void *device_vals, int dof, int vol) {
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (site >= vol) return;
  auto *p = static_cast<LatticeComplex<T> *>(device_p);
  auto *z = static_cast<LatticeComplex<T> *>(device_z);
  auto *v = static_cast<LatticeComplex<T> *>(device_v);
  auto *vals = static_cast<LatticeComplex<T> *>(device_vals);
  const LatticeComplex<T> beta = vals[_beta_];
  const LatticeComplex<T> omega = vals[_omega_];
  for (int k = 0; k < dof; ++k) {
    const int i = k * vol + site;
    p[i] = z[i] + (p[i] - v[i] * omega) * beta;
  }
}

template <typename T>
__global__ void mg_give_s_dof(void *device_s, void *device_r, void *device_v,
                              void *device_vals, int dof, int vol) {
  const int site = blockIdx.x * blockDim.x + threadIdx.x;
  if (site >= vol) return;
  auto *s = static_cast<LatticeComplex<T> *>(device_s);
  auto *r = static_cast<LatticeComplex<T> *>(device_r);
  auto *v = static_cast<LatticeComplex<T> *>(device_v);
  auto *vals = static_cast<LatticeComplex<T> *>(device_vals);
  const LatticeComplex<T> alpha = vals[_alpha_];
  for (int k = 0; k < dof; ++k) {
    const int i = k * vol + site;
    s[i] = r[i] - v[i] * alpha;
  }
}

// Block-Jacobi coarse preconditioner: invert the diagonal (sitting) block of
// the Galerkin operator per coarse site, then apply M^-1 inside the coarse
// BiCGStab (PYQCU_MG_COARSE_JACOBI=1).  The sit block dominates the coarse
// operator (sample norms 4.89 vs 0.45/0.10 for the hopping blocks), so this is
// the natural preconditioner for the indefinite Schur coarse operator.
template <typename T>
__global__ void mg_coarse_sit_inverse(const void *sit_ptr, void *inv_ptr,
                                      int E, int vol) {
  extern __shared__ unsigned char smem[];
  LatticeComplex<T> *A = reinterpret_cast<LatticeComplex<T> *>(smem);
  const int c = blockIdx.x;
  if (c >= vol) return;
  const LatticeComplex<T> *sit =
      static_cast<const LatticeComplex<T> *>(sit_ptr);
  LatticeComplex<T> *inv = static_cast<LatticeComplex<T> *>(inv_ptr);
  const int W = 2 * E;
  for (int idx = threadIdx.x; idx < E * W; idx += blockDim.x) {
    const int r = idx / W;
    const int col = idx - r * W;
    A[idx] = col < E
                 ? sit[(r * E + col) * vol + c]
                 : LatticeComplex<T>((col - E) == r ? (T)1 : (T)0, (T)0);
  }
  __syncthreads();
  for (int col = 0; col < E; ++col) {
    __shared__ int prow;
    if (threadIdx.x == 0) {
      int best = col;
      T bestv = (T)-1;
      for (int r = col; r < E; ++r) {
        const T v = fabs(A[r * W + col].real()) +
                    fabs(A[r * W + col].imag());
        if (v > bestv) { bestv = v; best = r; }
      }
      prow = best;
      if (best != col) {
        for (int j = 0; j < W; ++j) {
          const LatticeComplex<T> tmp = A[col * W + j];
          A[col * W + j] = A[best * W + j];
          A[best * W + j] = tmp;
        }
      }
    }
    __syncthreads();
    const LatticeComplex<T> pivot = A[col * W + col];
    const T pmag = fabs(pivot.real()) + fabs(pivot.imag());
    if (threadIdx.x == 0 && pmag < (T)1e-13) {
      // singular block: fall back to the identity so z == r for this site
      for (int j = 0; j < W; ++j)
        A[col * W + j] = LatticeComplex<T>(0.0, 0.0);
      A[col * W + col] = LatticeComplex<T>(1.0, 0.0);
    }
    __syncthreads();
    const LatticeComplex<T> inv_pivot =
        LatticeComplex<T>((T)1, (T)0) / A[col * W + col];
    for (int j = threadIdx.x; j < W; j += blockDim.x)
      A[col * W + j] = A[col * W + j] * inv_pivot;
    __syncthreads();
    if (threadIdx.x < E) {
      const int r = threadIdx.x;
      if (r != col) {
        const LatticeComplex<T> f = A[r * W + col];
        for (int j = 0; j < W; ++j)
          A[r * W + j] = A[r * W + j] - f * A[col * W + j];
      }
    }
    __syncthreads();
  }
  for (int idx = threadIdx.x; idx < E * E; idx += blockDim.x) {
    const int r = idx / E;
    const int col = idx - r * E;
    inv[(r * E + col) * vol + c] = A[r * W + E + col];
  }
}

template <typename T>
__global__ void mg_coarse_block_solve(void *z_ptr, const void *r_ptr,
                                      const void *inv_ptr, int E, int vol) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = E * vol;
  if (idx >= total) return;
  const int out = idx / vol;
  const int site = idx - out * vol;
  auto *z = static_cast<LatticeComplex<T> *>(z_ptr);
  const auto *r = static_cast<const LatticeComplex<T> *>(r_ptr);
  const auto *inv = static_cast<const LatticeComplex<T> *>(inv_ptr);
  LatticeComplex<T> sum((T)0, (T)0);
  for (int in = 0; in < E; ++in)
    sum += inv[(out * E + in) * vol + site] * r[in * vol + site];
  z[out * vol + site] = sum;
}

// dev84 kernel-count diet: β-update + ρ_prev←ρ fused (was 2 launches).
template <typename T>
__global__ void mg_give_1beta_rp(LatticeComplex<T> *vals) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    LatticeComplex<T> scale = vals[_diff2_tmp_];
    T sc = scale.real();
    LatticeComplex<T> rho = vals[_rho_], rp = vals[_rho_prev_];
    LatticeComplex<T> al = vals[_alpha_], om = vals[_omega_];
    bool initial = rp.real() == (T)1 && rp.imag() == (T)0 &&
                   al.real() == (T)1 && al.imag() == (T)0 &&
                   om.real() == (T)1 && om.imag() == (T)0;
    bool bad = mg_bad_scale<T>(scale) || mg_bad<T>(rho.real(), rho.imag()) ||
               mg_bad<T>(rp.real(), rp.imag()) ||
               mg_bad<T>(al.real(), al.imag()) ||
               mg_bad<T>(om.real(), om.imag()) ||
               mg_near_zero<T>(rho, sc) ||
               (!initial && mg_near_zero<T>(rp, sc)) ||
               mg_small_scalar<T>(om);
    LatticeComplex<T> beta((T)0, (T)0);
    if (!bad) {
      beta = (rho / rp) * (al / om);
      if (mg_bad<T>(beta.real(), beta.imag()))
        beta = LatticeComplex<T>((T)0, (T)0);
    } else {
      vals[_rho_prev_] = LatticeComplex<T>((T)1, (T)0);
      vals[_beta_] = beta;
      return;
    }
    vals[_beta_] = beta;
    if (mg_bad<T>(beta.real(), beta.imag())) {
      vals[_rho_prev_] = LatticeComplex<T>((T)1, (T)0);
    } else {
      vals[_rho_prev_] = rho;
    }
  }
}

// dev84 kernel-count diet: r = s − ω·t  and  x += α·p + ω·s  fused (was 2
// launches over the same index space).
template <typename T>
__global__ void mg_give_rx(LatticeComplex<T> *r, const LatticeComplex<T> *s,
                           const LatticeComplex<T> *t, LatticeComplex<T> *x,
                           const LatticeComplex<T> *p,
                           const LatticeComplex<T> *dv, int n4) {
  // n4 counts _LAT_SC_-element sites.  Map one thread to one complex element
  // instead of making each thread walk a site's 12-element stride; the latter
  // turns every warp access into a 96-byte stride and leaves this bandwidth-
  // bound update at only a few GB/s on V100.
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n = static_cast<size_t>(n4) * _LAT_SC_;
  if (i >= n) return;
  LatticeComplex<T> om = dv[_omega_], al = dv[_alpha_];
  r[i] = s[i] - om * t[i];
  x[i] = x[i] + al * p[i] + om * s[i];
}

// ---- gamma5 in the spinor space ----
// The parity-split Schur vector is laid out as [spin, colour, ...] with
// _LAT_SC_ = _LAT_S_ * _LAT_C_ = 12 complex numbers per site, so the flat
// component index within a site is s*3 + c.  gamma5 = diag(+1,+1,-1,-1) in
// spin space, i.e. the upper two spinor components keep their sign and the
// lower two are negated.
//
// This exists because the level-0 Schur complement S is only gamma5-Hermitian
// (S^dag = gamma5 S gamma5), NOT Hermitian: plain CG diverges on it (measured
// on 16x32x32x48: residual 6084 vs ||rhs||~878 after 200 steps, see the
// guarded-BiCGStab note below).  Preconditioned CG must therefore run on
// A = gamma5*S, which IS Hermitian, and map the vectors back at the boundary:
//     S x = b   <=>   A (gamma5 x) = gamma5 b
// with gamma5^2 = 1.
template <typename T>
__global__ void mg_apply_gamma5(LatticeComplex<T> *out,
                                const LatticeComplex<T> *in, int n4) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n = static_cast<size_t>(n4) * _LAT_SC_;
  if (i >= n) return;
  const int comp = static_cast<int>(i % _LAT_SC_);
  const int spin = comp / _LAT_C_;
  out[i] = (spin < 2) ? in[i] : -in[i];
}

// In-place variant: out == in is a valid alias for this element-wise map, so
// this is the same kernel body rather than a second kernel invocation (a
// __global__ function cannot call another one).
template <typename T>
__global__ void mg_apply_gamma5_inplace(LatticeComplex<T> *vec, int n4) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n = static_cast<size_t>(n4) * _LAT_SC_;
  if (i >= n) return;
  const int comp = static_cast<int>(i % _LAT_SC_);
  const int spin = comp / _LAT_C_;
  if (spin >= 2) vec[i] = -vec[i];
}

// ---- Logging infrastructure ----
inline void ensure_log_dir() {
  struct stat st;
  const char* qdir = std::getenv("QCU_LOG_DIR");
  const char* dir = qdir ? qdir : "logs";
  if (stat(dir, &st) != 0) mkdir(dir, 0755);
}

template <typename T>
inline void log_write(const std::string &msg, int rank, bool to_stdout = true) {
  ensure_log_dir();
  const char* qdir = std::getenv("QCU_LOG_DIR");
  std::string log_path = std::string(qdir ? qdir : "logs") + "/clover_multigrid.log";
  std::ofstream f(log_path, std::ios_base::app);
  if (f.is_open()) {
    auto now = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(now);
    f << std::put_time(std::localtime(&tt), "%Y-%m-%d %H:%M:%S")
      << " | " << msg << std::endl;
    f.close();
  }
  if (to_stdout && rank == 0) printf("%s\n", msg.c_str());
}

template <typename T> inline MPI_Datatype mpi_real_type() { return MPI_FLOAT; }
template <> inline MPI_Datatype mpi_real_type<double>() { return MPI_DOUBLE; }

// ---- Per-level state container ----
template <typename T> struct MgLevelState {
  void *x = nullptr, *rhs = nullptr, *r = nullptr, *r_tilde = nullptr;
  void *p = nullptr, *v = nullptr, *s = nullptr, *t = nullptr;
  int dof = 0, X = 0, Y = 0, Z = 0, Lt = 0, vol = 0;
  size_t vec_sz = 0;
  bool owned = false; // true = buffers allocated by us, false = external (level 0)
  bool is_fullsite = false; // true = this level operates on FULL-site vectors
  bool has_solution = false; // true = x holds a usable previous solution
  T r0_ref = 0;      // dev84: ||r|| of the FIRST solve at this level — the
                     // absolute anchor for the relative tolerance (warm-start
                     // cycles would otherwise chase an ever-shrinking target)
  int max_iter;      // per-level max iterations
  T tol;             // per-level tolerance
  int num_restart;   // per-level restart interval for coarse correction
  void alloc(int _dof, int _X, int _Y, int _Z, int _Lt, cudaStream_t stream) {
    dof=_dof; X=_X; Y=_Y; Z=_Z; Lt=_Lt; vol=X*Y*Z*Lt; vec_sz=(size_t)dof*vol;
    is_fullsite=false;
    size_t nbytes = vec_sz*sizeof(LatticeComplex<T>);
    checkCudaErrors(cudaMallocAsync(&x,      nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&rhs,    nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&r,      nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&r_tilde,nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&p,      nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&v,      nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&s,      nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&t,      nbytes, stream));
    owned=true;
    checkCudaErrors(cudaMemsetAsync(x,  0, nbytes, stream));
    checkCudaErrors(cudaMemsetAsync(rhs,0, nbytes, stream));
    has_solution=false;
  }
  void free_all(cudaStream_t stream) {
    if(!owned) return;
    auto F=[&](void*&p){if(p){cudaFreeAsync(p,stream);p=nullptr;}};
    F(x);F(rhs);F(r);F(r_tilde);F(p);F(v);F(s);F(t); owned=false;
  }
};

// Type-erased storage for a coarse level.  The level's data_type determines
// how every pointer is allocated and later dispatched; no mixed buffer is ever
// reinterpreted as the enclosing fine-level T.  This is deliberately separate
// from MgLevelState<T>, preserving the old homogeneous fast path and its ABI.
struct MgLevelStateAny {
  void *x = nullptr, *rhs = nullptr, *r = nullptr, *r_tilde = nullptr;
  void *p = nullptr, *v = nullptr, *s = nullptr, *t = nullptr;
  void *dot_tmp = nullptr, *dot_partials = nullptr;
  int data_type = _LAT_C64_;
  int dof = 0, X = 0, Y = 0, Z = 0, Lt = 0, vol = 0;
  size_t vec_sz = 0;
  size_t elem_bytes = 0;
  bool owned = false;
  bool has_solution = false;
  int max_iter = 0, num_restart = 0;
  double tol = 0.0;

  template <typename U>
  void alloc(int _dof, int _X, int _Y, int _Z, int _Lt,
             cudaStream_t stream) {
    dof = _dof; X = _X; Y = _Y; Z = _Z; Lt = _Lt;
    vol = X * Y * Z * Lt;
    vec_sz = static_cast<size_t>(dof) * static_cast<size_t>(vol);
    elem_bytes = sizeof(LatticeComplex<U>);
    data_type = std::is_same<U, double>::value ? _LAT_C128_ : _LAT_C64_;
    size_t nbytes = vec_sz * elem_bytes;
    checkCudaErrors(cudaMallocAsync(&x, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&rhs, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&r, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&r_tilde, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&p, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&v, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&s, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&t, nbytes, stream));
    checkCudaErrors(cudaMallocAsync(&dot_tmp, elem_bytes, stream));
    checkCudaErrors(cudaMallocAsync(&dot_partials,
                                    1024 * elem_bytes, stream));
    owned = true;
    checkCudaErrors(cudaMemsetAsync(x, 0, nbytes, stream));
    checkCudaErrors(cudaMemsetAsync(rhs, 0, nbytes, stream));
    has_solution = false;
  }

  void free_all(cudaStream_t stream) {
    auto F = [&](void *&p) {
      if (p != nullptr) {
        checkCudaErrors(cudaFreeAsync(p, stream));
        p = nullptr;
      }
    };
    F(x); F(rhs); F(r); F(r_tilde); F(p); F(v); F(s); F(t);
    F(dot_tmp); F(dot_partials);
    owned = false;
  }
};

// ====================================================================
// Main solver class
// ====================================================================
template <typename T> struct LatticeCloverMultigrid {
  LatticeSet<T> *set_ptr;
  LatticeWilsonDslash<T> wilson_dslash;
  LatticeCloverDslash<T> clover_dslash_ee, clover_dslash_oo;
  LatticeCloverDslash<T> clover_dslash_ee_inv, clover_dslash_oo_inv;
  bool fine_clover_block_diagonal_ = false;

  void *gauge, *clover_ee, *clover_oo, *clover_ee_inv, *clover_oo_inv;
  void *fermion_out_eo, *fermion_in_eo;
  void *b_e, *b_o, *x_o;
  void *b__o, *r0, *rt0, *p0, *v0, *s0, *t0;
  LatticeSap<T> sap;

  // ---- Multigrid hierarchy ----
  int num_levels, mg_grid_size[4];
  MgLevelState<T> *levels = nullptr;
  // One typed-erased exchange object per coarse level.  The object owns the
  // private exchange stream/events and chooses NVSHMEM, CUDA-aware MPI or
  // pinned-host staging at runtime without changing the vector ABI.
  CoarseHaloExchangeAny<T> coarse_exchange[8];
  MgLevelStateAny *mixed_levels = nullptr;
  int level_data_type[8] = {};
  bool mixed_precision = false;

  // ---- Optional fine-layer c64 mirror (G9, PYQCU_MG_FINE64=1) ----
  // Only instantiated when T = complex<double>.  The mirror owns a private
  // LatticeSet<float> (face buffers included), a c64 gauge copy, and the two
  // Clover blocks used by the odd Schur dslash.  The outer solver keeps all
  // level-0 vectors in T; only the fine smoothing sweep runs here.
  bool fine64_enabled = false;
  LatticeSet<float> *fine64_set = nullptr;
  LatticeWilsonDslash<float> fine64_wilson;
  LatticeCloverDslash<float> fine64_ee_inv, fine64_oo;
  void *fine64_gauge = nullptr;
  void *fine64_vec0 = nullptr, *fine64_vec1 = nullptr;
  void *fine64_x = nullptr, *fine64_r = nullptr, *fine64_tmp = nullptr;
  void *fine64_dot_pair_partials = nullptr;
  unsigned int *fine64_dot_pair_counter = nullptr;
  int fine64_dot_pair_blocks = 0;
  // SCHUR-consistent coarse operators (33-tensor stencil):
  //   null_vecs[fl]  — odd-lattice null vectors [E_{l+1}, 12, X_l, Y_l, Z_l, T_l/2]
  //   hop_nn[fl]     — nearest-neighbour hopping [2, 4, E, E, X_c, Y_c, Z_c, T_c]
  //   hop_diag[fl]   — diagonal hopping [2, 2, 6, E, E, X_c, Y_c, Z_c, T_c]
  //   sit_packed[fl] — on-site block [E, E, X_c, Y_c, Z_c, T_c]
  void **null_vecs, **hop_nn, **hop_diag, **sit_packed;
  // Block-Jacobi coarse preconditioner state (PYQCU_MG_COARSE_JACOBI=1).
  void *sit_inv[8] = {};
  void *coarse_z[8] = {};
  static bool coarse_jacobi_enabled() {
    static const bool enabled = []() {
      const char *value = std::getenv("PYQCU_MG_COARSE_JACOBI");
      return value != nullptr && std::atoi(value) != 0;
    }();
    return enabled;
  }
  void ensure_coarse_jacobi(int lev) {
    if (!coarse_jacobi_enabled() || lev <= 0) return;
    const int slot = lev - 1;
    if (sit_inv[slot] != nullptr) return;
    if (sit_packed[slot] == nullptr) return;
    const int E = levels[lev].dof;
    const int vol = levels[lev].vol;
    const size_t nbytes = static_cast<size_t>(E) * E * vol *
                          sizeof(LatticeComplex<T>);
    checkCudaErrors(cudaMallocAsync(&sit_inv[slot], nbytes, set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&coarse_z[slot],
                                    static_cast<size_t>(E) * vol *
                                        sizeof(LatticeComplex<T>),
                                    set_ptr->stream));
    const int threads = 128;
    const size_t shared = static_cast<size_t>(2) * E * E *
                          sizeof(LatticeComplex<T>);
    mg_coarse_sit_inverse<T><<<vol, threads, shared, set_ptr->stream>>>(
        sit_packed[slot], sit_inv[slot], E, vol);
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
  // Left null vectors U for the Petrov-Galerkin restriction R = U^dag.  When
  // set, A_c was built as U^dag S V and the V-cycle restricts with U; nullptr
  // keeps the historical V^dag S V Galerkin pair.
  void **null_vecs_left = nullptr;

  // ---- Solver parameters ----
  int max_iter;
  T atol;
  int num_restart, rank;
  int solver_mode = 0;
  bool use_mr_smoother = false;
  bool use_chebyshev_smoother = false;
  bool use_bicgstab_l = false;
  MgCycleKind cycle_kind = MgCycleKind::V;
  bool verbose;
  T kappa_val;

  // ---- Full-site residual buffer for V-cycle ----
  // Parity-split buffers have size lat_4dim_SC = _LAT_SC_ * X * Y * Z * (Lt/2).
  // Full-site buffers have size 2*lat_4dim_SC = _LAT_SC_ * X * Y * Z * Lt_full.
  void *r_full = nullptr; // lazy full-site residual [sc, X, Y, Z, Lt_full]
  int Lt_full;            // un-halved t-dimension (2 × levels[0].Lt)

  // ---- Dedicated buffer for the parity-split ODD correction ----
  // Keep the coarse-grid correction isolated from the parity matvec scratch.
  // This makes the r_before/r_after and coarse-correction paths independent
  // of future changes to device_vec* internal alias contracts.
  void *e_odd_buf = nullptr; // lazy parity-split odd correction

  void *parity_tmp = nullptr; // lazy full-to-parity scratch
  void *parity_dst = nullptr; // lazy parity-to-full scratch
  void *coarse_partials;  // [1024] LatticeComplex scratch for cooperative
                          // fused coarse-solve cross-block dot reductions
  int *coarse_breakdown = nullptr; // cooperative coarse-solve abort flag
  void *fine_dot_pair_partials = nullptr;
  unsigned int *fine_dot_pair_counter = nullptr;
  int fine_dot_pair_blocks = 0;
  int fine_dot_pair_checks = 0;
  int fine_dot_single_checks = 0;

  // ---- Host mirror for convergence check ----
  LatticeComplex<T> host_vals[_vals_size_];
  std::vector<T> conv_history;
  double level_times[8];
  double solve_time_ms;

  // ---- Multi-rank (multi-GPU) support ----
  // Fine fields are rank-local and all scalar products are globally reduced.
  // Each coarse level is rank-local as well; its 33-point stencil obtains the
  // one-site remote halo through the common host-staging exchange in
  // lattice_multigrid.h.  Single-rank runs retain the no-MPI fast path.
  bool mg_multi = false;          // true when the 4D process grid != 1x1x1x1

  // ---- Section timing (2026-08-02) ----
  double prof_fine_iter_ms = 0;   // total fine-level iteration time
  double prof_vcycle_ms = 0;      // total V-cycle correction overhead
  double prof_coarse_solve_ms = 0;// total coarse-solve time inside v_cycle
  int    prof_n_vcycles = 0;
  // Coarse-iteration cost breakdown (accumulated for profiling)
  double prof_coarse_dslash_ms = 0;   // wide coarse dslash (kernels + halo)
  double prof_coarse_halo_ms = 0;     // coarse MPI halo begin/finish inside it
  double prof_halo_pack_ms = 0;       // halo pack + staging + stream sync
  double prof_halo_wait_ms = 0;       // halo MPI_Waitall
  double prof_coarse_dot_ms = 0;      // coarse dot products
  double prof_coarse_vec_ms = 0;      // coarse vector kernels

  // Direct MPI reduction accounting. A complex scalar uses one two-element
  // Allreduce; adjacent scalar pairs use one four-element Allreduce. Defining
  // QCU_MPI_PAIR_REDUCTION_BASELINE restores the historical two independent
  // scalar calls for one complex scalar in an instrumented A/B build.
  // QCU_MPI_DUAL_DOT_BASELINE keeps the two adjacent (t,s)/(t,t) reductions
  // separate. QCU_MPI_SKIP_REDUCTION_BARRIERS is an explicit diagnostic mode:
  // the default keeps cross-rank barriers and the coarse H2D wait because a
  // 4-rank A100 ABBA profile showed the fully unsynchronized pair path 6.10%
  // slower than pair fusion with those synchronization points retained.
  long long n_mpi_logical_complex_reductions = 0;
  long long n_mpi_pair_reductions = 0;
  long long n_mpi_scalar_reductions = 0;
  long long n_mpi_real_reductions = 0;
  long long n_mpi_allreduce_calls = 0;
  long long n_mpi_unmodified_pair_reductions = 0;
  long long n_mpi_candidate_logical_reductions = 0;
  long long n_mpi_candidate_pair_reductions = 0;
  long long n_mpi_candidate_scalar_reductions = 0;
  long long n_mpi_pair_fine_dot_host = 0;
  long long n_mpi_pair_coarse_dot_slot = 0;
  long long n_mpi_pair_coarse_dot_host = 0;
  long long n_mpi_pair_dot_coarse = 0;
  long long n_mpi_pair_mixed_dot_host = 0;
  long long n_mpi_fused_dot_pair_reductions = 0;
  long long n_mpi_explicit_reduction_barriers = 0;

  // dev84 CUDA-GRAPH segment replay: on this WSL2 box a kernel launch costs
  // ~75 µs host-side and a stream sync flushes the WHOLE queued backlog
  // (nvprof: sync cost grew from 38 ms to 531 ms as queue depth grew).  We
  // capture SEG=8 coarse BiCGStab iterations into a graph once per level and
  // REPLAY it between host residual checks — launch overhead collapses ~100×
  // and each check sees a shallow queue.  Single-rank only (multi-rank dslash
  // contains blocking MPI, not capturable).
  static const int GRAPH_SEG = 8;
  bool graph_ready[8] = {};
  cudaGraph_t graph[8] = {};
  cudaGraphExec_t graph_exec[8] = {};

  void coarse_graph_ensure(int lev) {
    if (mg_multi || graph_ready[lev]) return;
    cudaStream_t S = set_ptr->stream;
    checkCudaErrors(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < GRAPH_SEG; i++) bistabcg_iter_coarse(lev, false);
    cudaGraph_t g = nullptr;
    checkCudaErrors(cudaStreamEndCapture(S, &g));
    checkCudaErrors(cudaGraphInstantiate(&graph_exec[lev], g, nullptr, nullptr, 0));
    graph[lev] = g;
    graph_ready[lev] = true;
  }

  void coarse_graph_run(int lev, int n_iter) {
    if (mg_multi || !graph_ready[lev]) {
      for (int i = 0; i < n_iter; i++) bistabcg_iter_coarse(lev, false);
      return;
    }
    for (int r = 0; r < n_iter / GRAPH_SEG; r++)
      checkCudaErrors(cudaGraphLaunch(graph_exec[lev], set_ptr->stream));
    for (int r = 0; r < n_iter % GRAPH_SEG; r++) bistabcg_iter_coarse(lev, false);
  }

  int prof_n_coarse_iters = 0;   // dev84: total coarse BiStabCG iterations
  int mixed_last_iters = 0;      // iterations of the last mixed_solve call
  int prof_n_mr_iters = 0;       // fixed MR smoother steps
  double prof_check_ms = 0;      // dev84: time inside block residual checks
  int prof_n_checks = 0;         // dev84: number of block residual checks
  double prof_ck_kernel_ms = 0;  // dev84: check breakdown — dot-kernel launch
  double prof_ck_d2h_ms = 0;     // dev84: check breakdown — memcpy enqueue
  double prof_ck_sync_ms = 0;    // dev84: check breakdown — stream sync
  // dev84 zero-copy staging: dot results land directly in host-visible pinned
  // memory (cudaHostAllocMapped) — no cudaMemcpyAsync D2H anywhere in the
  // coarse path.  [0]=residual norm²  [1]=cold-solve ‖rhs‖²
  LatticeComplex<T> *check_host = nullptr;   // host-visible
  void *check_dev = nullptr;                 // device alias of the same pages


  void give(LatticeSet<T> *_s) {
    set_ptr=_s; wilson_dslash.give(_s);
    clover_dslash_ee.give(_s); clover_dslash_oo.give(_s);
    clover_dslash_ee_inv.give(_s); clover_dslash_oo_inv.give(_s);
    // All MG fine/coarse dslash launches and their consumers are ordered on
    // set_ptr->stream; skip the two multi-rank stream drains per Clover give.
    clover_dslash_ee.skip_stream_sync_ = true;
    clover_dslash_oo.skip_stream_sync_ = true;
    clover_dslash_ee_inv.skip_stream_sync_ = true;
    clover_dslash_oo_inv.skip_stream_sync_ = true;
    rank=set_ptr->host_params[_NODE_RANK_];
    verbose=(set_ptr->host_params[_VERBOSE_]!=0);
  }

  template <typename U>
  std::complex<U> mpi_reduce_complex(std::complex<U> value,
                                     long long &site_pair_count) {
    if (!mg_multi) return value;
    ++n_mpi_logical_complex_reductions;
    ++n_mpi_candidate_logical_reductions;
#if defined(QCU_MPI_PAIR_REDUCTION_BASELINE)
    (void)site_pair_count;
    U re = value.real();
    U im = value.imag();
    MPI_Allreduce(MPI_IN_PLACE, &re, 1, mpi_real_type<U>(), MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &im, 1, mpi_real_type<U>(), MPI_SUM,
                  MPI_COMM_WORLD);
    n_mpi_scalar_reductions += 2;
    n_mpi_candidate_scalar_reductions += 2;
    n_mpi_allreduce_calls += 2;
    return std::complex<U>(re, im);
#else
    U pair[2] = {value.real(), value.imag()};
    MPI_Allreduce(MPI_IN_PLACE, pair, 2, mpi_real_type<U>(), MPI_SUM,
                  MPI_COMM_WORLD);
    ++n_mpi_pair_reductions;
    ++n_mpi_candidate_pair_reductions;
    ++n_mpi_allreduce_calls;
    ++site_pair_count;
    return std::complex<U>(pair[0], pair[1]);
#endif
  }

  template <typename U>
  void mpi_reduce_complex_pair(std::complex<U> value0,
                               std::complex<U> value1,
                               std::complex<U> &result0,
                               std::complex<U> &result1) {
    if (!mg_multi) {
      result0 = value0;
      result1 = value1;
      return;
    }
    U values[4] = {
        value0.real(), value0.imag(), value1.real(), value1.imag()};
    checkMpiErrors(MPI_Allreduce(
        MPI_IN_PLACE, values, 4, mpi_real_type<U>(), MPI_SUM,
        MPI_COMM_WORLD));
    n_mpi_logical_complex_reductions += 2;
    n_mpi_candidate_logical_reductions += 2;
    n_mpi_pair_reductions += 1;
    n_mpi_candidate_pair_reductions += 1;
    n_mpi_allreduce_calls += 1;
    n_mpi_fused_dot_pair_reductions += 1;
    result0 = std::complex<U>(values[0], values[1]);
    result1 = std::complex<U>(values[2], values[3]);
  }

  template <typename U>
  U mpi_reduce_real(U value) {
    if (!mg_multi) return value;
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, mpi_real_type<U>(), MPI_SUM,
                  MPI_COMM_WORLD);
    ++n_mpi_real_reductions;
    ++n_mpi_allreduce_calls;
    return value;
  }

  void count_unmodified_pair_reduction() {
    if (!mg_multi) return;
    ++n_mpi_logical_complex_reductions;
    ++n_mpi_pair_reductions;
    ++n_mpi_allreduce_calls;
    ++n_mpi_unmodified_pair_reductions;
  }

  void mpi_reduction_barrier() {
#if !defined(QCU_MPI_SKIP_REDUCTION_BARRIERS)
    checkMpiErrors(MPI_Barrier(MPI_COMM_WORLD));
    ++n_mpi_explicit_reduction_barriers;
#endif
  }

  // ==================================================================
  // Dslash operators
  // ==================================================================

  /**
   * @brief Fine-level even-odd preconditioned Clover dslash.
   *
   * Computes out = D_oo*in - κ² * H_oe * D_ee^{-1} * H_eo * in
   * where H_eo, H_oe are the Wilson hopping terms (no kappa factor).
   * The κ² factor in bistabcg_give_dest_o is correct for the even-odd
   * preconditioned Clover-Wilson system.
   *
   * Both input and output are parity-split ODD-site vectors
   * (size = lat_4dim_SC = _LAT_SC_ * X * Y * Z * Lt_half).
   */
  void fine_dslash_op(void *out, void *in) {
    if (wilson_dslash.single_rank() && sizeof(T) == sizeof(float)) {
      wilson_dslash.run_eo_clover(set_ptr->device_vec0, in, gauge,
                                  clover_dslash_ee_inv.clover,
                                  fine_clover_block_diagonal_);
    } else {
      wilson_dslash.run_eo(set_ptr->device_vec0, in, gauge);
      clover_dslash_ee_inv.give(set_ptr->device_vec0);
    }
    wilson_dslash.run_oe(set_ptr->device_vec1,set_ptr->device_vec0,gauge);
    clover_dslash_oo.give_with_subtract(
        in, set_ptr->device_vec1, out, kappa_val * kappa_val);
  }

  // c64 counterpart of fine_dslash_op() used only by the G9 mirror.  All
  // pointers are c64 (float) buffers owned by fine64_set.
  void fine_dslash_op64(void *out, void *in) {
    if (fine64_wilson.single_rank()) {
      fine64_wilson.run_eo_clover(fine64_vec0, in, fine64_gauge,
                                  fine64_ee_inv.clover, true);
    } else {
      fine64_wilson.run_eo(fine64_vec0, in, fine64_gauge);
      fine64_ee_inv.give(fine64_vec0);
    }
    fine64_wilson.run_oe(fine64_vec1, fine64_vec0, fine64_gauge);
    fine64_oo.give_with_subtract(
        in, fine64_vec1, out,
        static_cast<float>(kappa_val * kappa_val));
  }

  // x += MR steps on S x = r, all in c64.  Mirrors the T-typed loop in
  // apply_mg_prec()/apply_mg_prec_mixed(): one dslash and two dots per step.
  void fine64_mr_inplace(void *x, const void *r, int steps) {
    const int n = static_cast<int>(levels[0].vec_sz);
    cudaStream_t stream = fine64_set->stream;
    if (r != fine64_r) {
      checkCudaErrors(cudaMemcpyAsync(
          fine64_r, r, (size_t)n * sizeof(LatticeComplex<float>),
          cudaMemcpyDeviceToDevice, stream));
    }
    LatticeComplex<float> *dv =
        static_cast<LatticeComplex<float> *>(fine64_set->device_vals);
    const int bs = runtime_block_size();
    const int blocks = (n + bs - 1) / bs;
    for (int k = 0; k < steps; ++k) {
      fine_dslash_op64(fine64_vec1, fine64_r);
      // R3: one fused pass for both MR dots.  The old pair of cuBLAS dots
      // read fine64_vec1 twice; bistabcg_dot_pair_complete reads it once and
      // writes both results into the alpha slots the next kernel consumes.
      checkCudaErrors(cudaMemsetAsync(
          fine64_dot_pair_counter, 0, sizeof(unsigned int), stream));
      bistabcg_dot_pair_complete<float, 256>
          <<<fine64_dot_pair_blocks, 256, 0, stream>>>(
              static_cast<const LatticeComplex<float> *>(fine64_vec1),
              static_cast<const LatticeComplex<float> *>(fine64_r),
              static_cast<const LatticeComplex<float> *>(fine64_vec1),
              n, fine64_dot_pair_blocks,
              static_cast<LatticeComplex<float> *>(fine64_dot_pair_partials),
              &dv[_tmp0_], &dv[_tmp1_], fine64_dot_pair_counter);
      checkCudaErrors(cudaGetLastError());
      mg_mr_give_alpha<float><<<1, 1, 0, stream>>>(dv);
      mg_mr_update_xr<float><<<blocks, bs, 0, stream>>>(
          static_cast<LatticeComplex<float> *>(x),
          static_cast<LatticeComplex<float> *>(fine64_r),
          static_cast<const LatticeComplex<float> *>(fine64_vec1), dv, n);
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
  }

  // Apply the fine Schur operator to a T vector through the c64 mirror.
  // Returns false when the mirror is disabled so the caller keeps the T path.
  bool fine64_dslash_apply(void *out, const void *in) {
    if (!fine64_enabled) return false;
    const size_t n = static_cast<size_t>(levels[0].vec_sz);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    mg_cast_128_to_64(
        static_cast<LatticeComplex<float> *>(fine64_x),
        static_cast<const LatticeComplex<double> *>(in), n,
        fine64_set->stream);
    fine_dslash_op64(fine64_r, fine64_x);
    mg_cast_64_to_128(
        static_cast<LatticeComplex<double> *>(out),
        static_cast<const LatticeComplex<float> *>(fine64_r), n,
        fine64_set->stream);
    checkCudaErrors(cudaStreamSynchronize(fine64_set->stream));
    return true;
  }

  // residual = in - S x, evaluated in c64 and returned as a T vector.  The
  // T-typed MR loop updates its residual implicitly; the c64 sweep must form
  // it explicitly before the coarse restriction.
  bool fine64_residual(void *residual, const void *in, const void *x) {
    if (!fine64_enabled) return false;
    const size_t n = static_cast<size_t>(levels[0].vec_sz);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    mg_cast_128_to_64(
        static_cast<LatticeComplex<float> *>(fine64_x),
        static_cast<const LatticeComplex<double> *>(in), n,
        fine64_set->stream);
    mg_cast_128_to_64(
        static_cast<LatticeComplex<float> *>(fine64_r),
        static_cast<const LatticeComplex<double> *>(x), n,
        fine64_set->stream);
    fine_dslash_op64(fine64_tmp, fine64_r);
    LatticeComplex<float> mone(-1.0f, 0.0f);
    CUBLAS_CHECK(_cublasAxpy<float>(
        fine64_set->cublasH, static_cast<int>(n), &mone,
        static_cast<float *>(fine64_tmp), 1,
        static_cast<float *>(fine64_x), 1));
    mg_cast_64_to_128(
        static_cast<LatticeComplex<double> *>(residual),
        static_cast<const LatticeComplex<float> *>(fine64_x), n,
        fine64_set->stream);
    checkCudaErrors(cudaStreamSynchronize(fine64_set->stream));
    return true;
  }

  // out = mu MR steps applied to S x = in, starting from x = 0, in c64.
  // Returns false when the mirror is disabled so the caller keeps the
  // T-typed loop.
  bool fine64_pre_smooth(void *out, const void *in, int steps,
                         void *residual_out = nullptr) {
    if (!fine64_enabled) return false;
    const size_t n = static_cast<size_t>(levels[0].vec_sz);
    cudaStream_t outer = set_ptr->stream;
    cudaStream_t stream = fine64_set->stream;
    // All mirror casts and kernels must run on the mirror stream.  Mixing
    // outer-stream casts with fine64_mr_inplace on fine64_set->stream raced
    // with the MR copy/dslash and could leave the preconditioner output zero,
    // making FGMRES report spurious one-iteration convergence.
    checkCudaErrors(cudaStreamSynchronize(outer));
    checkCudaErrors(cudaMemsetAsync(
        fine64_x, 0, n * sizeof(LatticeComplex<float>), stream));
    mg_cast_128_to_64(
        static_cast<LatticeComplex<float> *>(fine64_r),
        static_cast<const LatticeComplex<double> *>(in), n, stream);
    fine64_mr_inplace(fine64_x, fine64_r, steps);
    mg_cast_64_to_128(
        static_cast<LatticeComplex<double> *>(out),
        static_cast<const LatticeComplex<float> *>(fine64_x), n, stream);
    if (residual_out != nullptr) {
      // The T-typed MR loop updates the residual in place; the mixed
      // preconditioner restricts that updated residual, so the mirror must
      // publish it too (fine64_r already holds it after the last step).
      mg_cast_64_to_128(
          static_cast<LatticeComplex<double> *>(residual_out),
          static_cast<const LatticeComplex<float> *>(fine64_r), n, stream);
    }
    checkCudaErrors(cudaStreamSynchronize(stream));
    return true;
  }

  // out += mu MR steps applied to S x = residual, starting from the current
  // out, in c64.  This mirrors the post-smoothing loop of apply_mg_prec().
  bool fine64_post_smooth(void *out, const void *residual, int steps) {
    if (!fine64_enabled) return false;
    const size_t n = static_cast<size_t>(levels[0].vec_sz);
    cudaStream_t outer = set_ptr->stream;
    cudaStream_t stream = fine64_set->stream;
    checkCudaErrors(cudaStreamSynchronize(outer));
    mg_cast_128_to_64(
        static_cast<LatticeComplex<float> *>(fine64_x),
        static_cast<const LatticeComplex<double> *>(out), n, stream);
    mg_cast_128_to_64(
        static_cast<LatticeComplex<float> *>(fine64_r),
        static_cast<const LatticeComplex<double> *>(residual), n, stream);
    fine64_mr_inplace(fine64_x, fine64_r, steps);
    mg_cast_64_to_128(
        static_cast<LatticeComplex<double> *>(out),
        static_cast<const LatticeComplex<float> *>(fine64_x), n, stream);
    checkCudaErrors(cudaStreamSynchronize(stream));
    return true;
  }

  // Build the c64 mirror when PYQCU_MG_FINE64=1 (T = double only).  The
  // tag-dispatch overload is only instantiated for T = double, so the float
  // instantiation never references the c128 cast helpers.
  // SPECIALIZATION-NOTE (G9 fine64 mirror, 2026-12-18):
  // When PYQCU_MG_FINE64=1 and T=double, build a dedicated
  // `LatticeSet<float>` mirror of the fine operator: the c64 gauge/Clover
  // (derived by casting and rebuilding or mirroring A_ee/A_oo), c64 Wilson
  // dslash, and c64 scratch vectors.  Pre/post smoothing and fine residual
  // run on this <float> set while the outer Krylov (FGMRES) and solution
  // accumulator stay in T.  It can be combined with mixed_coarse (the old
  // guard that disabled fine64 on mixed runs was removed: mixed path's
  // post-smoothing explicitly uses the c64 mirror).  `params64[_LAT_T_] *= 2`
  // restores the physical T before give() halves it again, and plan is forced
  // to _SET_PLAN2_ so Clover gauge face/corner buffers exist.  This is not the
  // same switch as standalone mixed Clover BiCGStab (G40); keep both names
  // distinct in reports.
  void setup_fine64() {
    setup_fine64_dispatch(std::is_same<T, double>{});
  }
  void setup_fine64_dispatch(std::false_type) {}
  void setup_fine64_dispatch(std::true_type) {
      const char *env = std::getenv("PYQCU_MG_FINE64");
      if (env == nullptr || env[0] == '\0' ||
          std::string(env) == "0" || std::string(env) == "false") {
        return;
      }
      if (fine64_enabled) return;
      // mixed_precision + fine64 is allowed: the fine mirror is a separate
      // LatticeSet and the mixed path's post-smoothing explicitly uses it
      // (logs/v202612120330 R1).  The old guard made every mixed run fall
      // back to the c128 fine smoother, which is slower than S+fine64.
      // set_ptr->host_params[_LAT_T_] is already the parity-halved extent;
      // give() halves it again, so restore the full extent for the mirror.
      int params64[_PARAMS_SIZE_];
      for (int i = 0; i < _PARAMS_SIZE_; ++i)
        params64[i] = set_ptr->host_params[i];
      params64[_LAT_T_] *= 2;
      params64[_DATA_TYPE_] = _LAT_C64_;
      // The mirror builds Clover blocks, which need the plan-2 gauge face
      // buffers; inheriting the outer plan-1 set leaves them null.
      params64[_SET_PLAN_] = _SET_PLAN2_;
      float argv64[_ARGV_SIZE_];
      for (int i = 0; i < _ARGV_SIZE_; ++i)
        argv64[i] = static_cast<float>(set_ptr->host_argv[i]);
      fine64_set = new LatticeSet<float>();
      fine64_set->give(params64, argv64, set_ptr->set_ptrs_);
      fine64_set->init();
      fine64_wilson.give(fine64_set);
      const size_t gauge_n =
          static_cast<size_t>(_LAT_PCCD_) * fine64_set->lat_4dim;
      checkCudaErrors(cudaMallocAsync(
          &fine64_gauge, gauge_n * sizeof(LatticeComplex<float>),
          fine64_set->stream));
      mg_cast_128_to_64(
          static_cast<LatticeComplex<float> *>(fine64_gauge),
          static_cast<const LatticeComplex<double> *>(gauge), gauge_n,
          fine64_set->stream);
      // make_clover() reads _PARITY_ from the device params to choose the
      // even/odd time layout, so each block must be built with its own parity.
      // The block pointers themselves are parity-specific afterwards.
      fine64_set->sync_parity(_EVEN_);
      fine64_ee_inv.give(fine64_set);
      fine64_ee_inv.skip_stream_sync_ = true;
      fine64_ee_inv.init();
      fine64_ee_inv.make(fine64_gauge);
      fine64_ee_inv.inverse();
      fine64_set->sync_parity(_ODD_);
      fine64_oo.give(fine64_set);
      fine64_oo.skip_stream_sync_ = true;
      fine64_oo.init();
      fine64_oo.make(fine64_gauge);
      fine64_set->sync_parity(set_ptr->host_params[_PARITY_]);
      const size_t n = static_cast<size_t>(levels[0].vec_sz);
      for (void **slot : {&fine64_vec0, &fine64_vec1, &fine64_x, &fine64_r,
                          &fine64_tmp}) {
        checkCudaErrors(cudaMallocAsync(
            slot, n * sizeof(LatticeComplex<float>), fine64_set->stream));
      }
      // R3: fused pair-dot staging for the c64 MR smoother.  Two dots
      // (<v,r> and <v,v>) share v; one pass halves v's traffic and removes
      // one cuBLAS call per MR step.
      checkCudaErrors(cudaMallocAsync(
          &fine64_dot_pair_partials,
          2 * 1024 * sizeof(LatticeComplex<float>), fine64_set->stream));
      checkCudaErrors(cudaMallocAsync(
          reinterpret_cast<void **>(&fine64_dot_pair_counter),
          sizeof(unsigned int), fine64_set->stream));
      checkCudaErrors(cudaMemsetAsync(
          fine64_dot_pair_counter, 0, sizeof(unsigned int),
          fine64_set->stream));
      {
        int device_index = 0, sm_count = 0, active_blocks_per_sm = 0;
        checkCudaErrors(cudaGetDevice(&device_index));
        checkCudaErrors(cudaDeviceGetAttribute(
            &sm_count, cudaDevAttrMultiProcessorCount, device_index));
        checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, bistabcg_dot_pair_complete<float, 256>,
            256, 0));
        int block_cap = sm_count * active_blocks_per_sm;
        if (block_cap > 1024) block_cap = 1024;
        if (block_cap < 1) block_cap = 1;
        int blocks = static_cast<int>((n + 256 * 8 - 1) / (256 * 8));
        if (blocks > block_cap) blocks = block_cap;
        if (blocks < 1) blocks = 1;
        fine64_dot_pair_blocks = blocks;
      }
      checkCudaErrors(cudaStreamSynchronize(fine64_set->stream));
      fine64_enabled = true;
      if (verbose && rank == 0)
        log_write<T>("PYQCU::QCU::MULTIGRID::\n MG_FINE64: c64 fine smoother enabled",
                     rank, true);
  }

  /**
   * @brief Apply the adjoint of the odd Schur complement.
   *
   * The Wilson hopping kernels expose both dagger choices and the Clover
   * blocks are Hermitian.  Therefore
   *
   *   S^\dagger = D_{oo}^\dagger
   *                - \kappa^2 H_{eo}^\dagger D_{ee}^{-\dagger} H_{oe}^\dagger
   *
   * can use the same inverse even block and the dagger Wilson kernels.  This
   * helper is kept next to fine_dslash_op() so the normal-operator verifier
   * exercises exactly the production Schur layout rather than a host-side
   * reconstruction.
   */
  void fine_dslash_dag_op(void *out, void *in) {
    // The parity argument of the Wilson kernel denotes the OUTPUT parity.
    // Therefore run_eo_dag is the adjoint of the normal odd->even block
    // (H_oe^dag: odd -> even), and run_oe_dag is the adjoint of the normal
    // even->odd block (H_eo^dag: even -> odd).  This is the same ordering as
    // LatticeWilsonCg::_wilson_dslash_dag().
    if (wilson_dslash.single_rank() && sizeof(T) == sizeof(float)) {
      wilson_dslash.run_eo_dag_clover(
          set_ptr->device_vec0, in, gauge, clover_dslash_ee_inv.clover,
          fine_clover_block_diagonal_);
    } else {
      wilson_dslash.run_eo_dag(set_ptr->device_vec0, in, gauge);
      clover_dslash_ee_inv.give(set_ptr->device_vec0);
    }
    wilson_dslash.run_oe_dag(set_ptr->device_vec1, set_ptr->device_vec0,
                             gauge);
    clover_dslash_oo.give_with_subtract(
        in, set_ptr->device_vec1, out, kappa_val * kappa_val);
  }

  // Exchange one local coarse vector into the one-site padded halo shared by
  // all coarse dslash paths.  The implementation lives in
  // lattice_multigrid.h so homogeneous and mixed-precision trees cannot drift
  // apart in their MPI boundary conventions.
  template <typename U>
  void exchange_coarse_halo_typed(int lev, void *in) {
    // The precision dispatch is checked by the caller; the type-erased
    // exchange owns a matching U-typed pack/unpack implementation.
    coarse_exchange[lev].begin(in, set_ptr->stream);
  }

  void init_coarse_exchange(int lev, int data_type, int E, int X, int Y,
                            int Z, int Lt) {
    coarse_exchange[lev].init(set_ptr, data_type, E, X, Y, Z, Lt);
    coarse_exchange[lev].set_profile(&prof_halo_pack_ms, &prof_halo_wait_ms);
  }

  /**
   * @brief Coarse-grid Schur-consistent dslash (wide 33-tensor stencil).
   *
   * Applies A_c = P^T S P for the SCHUR-consistent coarse operator.  The Schur
   * operator S = D_oo - k^2 H_oe D_ee^{-1} H_eo couples odd sites x to x±2μ
   * (nearest in the coarse grid) AND x±μ±ν (diagonal), so the Galerkin coarse
   * operator needs the WIDE stencil (on-site + 8 nearest + 24 diagonal).
   * Operates on coarse-lattice vectors [E, Xc, Yc, Zc, Tc].
   */
  void coarse_dslash_op(void *out, void *in, int lev) {
    int E=levels[lev].dof, Xc=levels[lev].X, Yc=levels[lev].Y,
        Zc=levels[lev].Z, Ltc=levels[lev].Lt;
    int t=E*Xc*Yc*Zc*Ltc;
    dim3 g((t+runtime_block_size()-1)/runtime_block_size());
    auto p0=std::chrono::high_resolution_clock::now();
    if (mg_multi) {
      auto h0=std::chrono::high_resolution_clock::now();
      exchange_coarse_halo_typed<T>(lev, in);
      prof_coarse_halo_ms += std::chrono::duration<double,std::milli>(
          std::chrono::high_resolution_clock::now()-h0).count();
      if (qcu_mpi_overlap_enabled()) {
        multigrid_coarse_dslash_wide_halo_region<T>
            <<<g, runtime_block_size(), 0, set_ptr->stream>>>(
                out, in, coarse_exchange[lev].device_halo(),
                sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E,
                Xc, Yc, Zc, Ltc, set_ptr->host_params[_GRID_X_],
                set_ptr->host_params[_GRID_Y_], set_ptr->host_params[_GRID_Z_],
                set_ptr->host_params[_GRID_T_], 0);
        auto f0=std::chrono::high_resolution_clock::now();
        coarse_exchange[lev].finish(set_ptr->stream);
        prof_coarse_halo_ms += std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now()-f0).count();
        multigrid_coarse_dslash_wide_halo_region<T>
            <<<g, runtime_block_size(), 0, set_ptr->stream>>>(
                out, in, coarse_exchange[lev].device_halo(),
                sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E,
                Xc, Yc, Zc, Ltc, set_ptr->host_params[_GRID_X_],
                set_ptr->host_params[_GRID_Y_], set_ptr->host_params[_GRID_Z_],
                set_ptr->host_params[_GRID_T_], 1);
      } else {
        auto f0=std::chrono::high_resolution_clock::now();
        coarse_exchange[lev].finish(set_ptr->stream);
        prof_coarse_halo_ms += std::chrono::duration<double,std::milli>(
            std::chrono::high_resolution_clock::now()-f0).count();
        multigrid_coarse_dslash_wide_halo<T>
            <<<g, runtime_block_size(), 0, set_ptr->stream>>>(
                out, in, coarse_exchange[lev].device_halo(),
                sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E,
                Xc, Yc, Zc, Ltc, set_ptr->host_params[_GRID_X_],
                set_ptr->host_params[_GRID_Y_], set_ptr->host_params[_GRID_Z_],
                set_ptr->host_params[_GRID_T_]);
      }
    } else {
      multigrid_coarse_dslash_wide<T><<<g,runtime_block_size(),0,set_ptr->stream>>>(
          out,in,sit_packed[lev-1],hop_nn[lev-1],hop_diag[lev-1],E,Xc,Yc,Zc,Ltc);
    }
    auto p1=std::chrono::high_resolution_clock::now();
    prof_coarse_dslash_ms += std::chrono::duration<double,std::milli>(p1-p0).count();
  }

  /**
   * @brief FUSED single-kernel coarse solve for the COARSEST level.
   *
   * Replaces the per-iteration coarse BiStabCG loop with ONE kernel launch.
   * This is critical on this GPU: the coarse solve's many tiny kernels ran at
   * the idle clock (210 MHz, ~107 µs per kernel — the GPU never boosts for such
   * short bursts), so ~30 iterations × 13 launches cost ~0.5 s.  The fused
   * kernel does all BiStabCG iterations internally with block reductions and
   * costs ONE launch.
   */
  bool coarse_solve_fused(int lev) {
    auto &st=levels[lev];
    int E=st.dof, Xc=st.X, Yc=st.Y, Zc=st.Z, Ltc=st.Lt;
    T tol_factor = levels[lev].tol;
    if (tol_factor <= 0) tol_factor = (T)1e-3;
    auto q0=std::chrono::high_resolution_clock::now();
    const int NT = 256;
    const int n = E * Xc * Yc * Zc * Ltc;
    int grid_sz = (n + NT - 1) / NT;
    // Cap the grid to what can be co-resident on this device (cooperative
    // launch requires the whole grid resident at once).
    // BUGFIX 2026-08-14 (P100/sm_60 multi-thread multi-GPU): query SM count and
    // occupancy from the **currently thread-bound device** -- hard-coding
    // device 0 (V100, 80 SM) exceeds the grid limit on P100 threads (56 SM);
    // and the static cache must be per-device, otherwise multiple threads share
    // one value and contaminate each other.
    static int max_blocks_per_sm[16], sm_count[16];
    static bool occ_init[16] = {false};
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    if (cur_dev < 0 || cur_dev >= 16) cur_dev = 0;
    if (!occ_init[cur_dev]) {
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks_per_sm[cur_dev],
          (const void*)multigrid_coarse_solve_cg<T,NT>, NT, 0);
      cudaDeviceProp prop;
      cudaGetDeviceProperties(&prop, cur_dev);
      sm_count[cur_dev] = prop.multiProcessorCount;
      occ_init[cur_dev] = true;
    }
    int max_blocks = max_blocks_per_sm[cur_dev] * sm_count[cur_dev];
    if (grid_sz > max_blocks) grid_sz = max_blocks;
    if (rank==0 && verbose)
      printf("MG: fused grid=%d (cap=%d, sm=%d, occ=%d/block) n=%d\n",
             grid_sz, max_blocks, sm_count[cur_dev], max_blocks_per_sm[cur_dev], n);
    checkCudaErrors(cudaMemsetAsync(coarse_breakdown, 0, sizeof(int),
                                    set_ptr->stream));
    void *args[] = {
        (void*)&st.x, (void*)&st.rhs, (void*)&st.r_tilde, (void*)&st.r,
        (void*)&st.p, (void*)&st.v, (void*)&st.s, (void*)&st.t,
        (void*)&sit_packed[lev-1], (void*)&hop_nn[lev-1],
        (void*)&hop_diag[lev-1],
        (void*)&E, (void*)&Xc, (void*)&Yc, (void*)&Zc, (void*)&Ltc,
        (void*)&st.max_iter, (void*)&tol_factor, (void*)&coarse_partials,
        (void*)&coarse_breakdown};
    checkCudaErrors(cudaLaunchCooperativeKernel(
        (const void*)multigrid_coarse_solve_cg<T,NT>,
        dim3(grid_sz), dim3(NT), args, 0, set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    int breakdown = 0;
    checkCudaErrors(cudaMemcpy(&breakdown, coarse_breakdown, sizeof(int),
                               cudaMemcpyDeviceToHost));
    if (breakdown != 0) {
      // A breakdown means that the coarse operator supplied by the caller is
      // singular (or numerically unusable).  Discard the partial correction;
      // the fine-level Krylov solve remains a valid fallback.
      zero_c(st.x, lev);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      if (rank == 0) {
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n " +
                         std::to_string(lev) +
                         ": fused coarse solve breakdown; correction dropped",
                     rank, true);
      }
    }
    auto q1=std::chrono::high_resolution_clock::now();
    if (rank==0)
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n "+std::to_string(lev)+
        ": FUSED-PARALLEL coarse solve ("+std::to_string(E)+" dof, "+
        std::to_string(Xc)+"x"+std::to_string(Yc)+"x"+std::to_string(Zc)+
        "x"+std::to_string(Ltc)+", grid="+std::to_string(grid_sz)+") in "+
        std::to_string(std::chrono::duration<double,std::milli>(q1-q0).count())+" ms",rank,true);
    return breakdown == 0;
  }

  // ==================================================================
  // FULL-site fine-level dslash (used for the level-0 solve).
  //
  // The level-0 solve matches pyqcu/solver/_multigrid.py with
  // support_parity=False: we solve the FULL Clover-Wilson operator
  //   D = [D_ee, -κ·H_eo]
  //       [-κ·H_oe, D_oo]
  // on full-site vectors [sc, X, Y, Z, T], NOT the even-odd preconditioned
  // Schur complement.  This is what makes the V-cycle coarse correction
  // effective (the coarse space captures the low modes of the full operator).
  // ==================================================================

  /**
   * @brief Convert a full-site vector to parity-split [2, sc, X, Y, Z, T/2].
   * dst must be a scratch buffer of size 2*lat_4dim_SC.
   */
  void full_to_parity(void *dst, void *src) {
    cudaStream_t S=set_ptr->stream;
    int sc=_LAT_SC_, total=(int)levels[0].vol;
    int X=levels[0].X, Y=levels[0].Y, Z=levels[0].Z;
    int Lt_full=2*levels[0].Lt;
    dim3 g((sc*total+runtime_block_size()-1)/runtime_block_size());
    multigrid_full_to_even<T><<<g,runtime_block_size(),0,S>>>(dst, src, sc, X, Y, Z, Lt_full);
    // NOTE: cast to LatticeComplex<T>* so the offset is in COMPLEX elements.
    // Using (T*)src + N (T=float) would advance N FLOATS = half the channel.
    multigrid_full_to_odd<T><<<g,runtime_block_size(),0,S>>>(
        (LatticeComplex<T>*)dst+(size_t)(_LAT_SC_*levels[0].vol), src, sc, X, Y, Z, Lt_full);
  }

  /**
   * @brief Convert parity-split [2, sc, X, Y, Z, T/2] to a full-site vector.
   * dst has size 2*lat_4dim_SC.
   */
  void parity_to_full(void *dst, void *src) {
    cudaStream_t S=set_ptr->stream;
    size_t nbytes=2*(size_t)(_LAT_SC_*levels[0].vol)*sizeof(LatticeComplex<T>);
    checkCudaErrors(cudaMemsetAsync(dst, 0, nbytes, S));
    int sc=_LAT_SC_, total=(int)levels[0].vol;
    int X=levels[0].X, Y=levels[0].Y, Z=levels[0].Z;
    int Lt_full=2*levels[0].Lt;
    dim3 g((sc*total+runtime_block_size()-1)/runtime_block_size());
    multigrid_even_to_full<T><<<g,runtime_block_size(),0,S>>>(dst, src, sc, X, Y, Z, Lt_full);
    // NOTE: cast to LatticeComplex<T>* so the offset is in COMPLEX elements.
    multigrid_odd_to_full<T><<<g,runtime_block_size(),0,S>>>(
        dst,(LatticeComplex<T>*)src+(size_t)(_LAT_SC_*levels[0].vol), sc, X, Y, Z, Lt_full);
  }

  void ensure_parity_workspace() {
    if (parity_tmp != nullptr) return;
    const size_t bytes = 2 * static_cast<size_t>(_LAT_SC_) *
                         static_cast<size_t>(levels[0].vol) *
                         sizeof(LatticeComplex<T>);
    checkCudaErrors(cudaMallocAsync(&parity_tmp, bytes, set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&parity_dst, bytes, set_ptr->stream));
  }

  void ensure_r_full_workspace() {
    if (r_full != nullptr) return;
    const size_t count = static_cast<size_t>(_LAT_SC_) * levels[0].X *
                         levels[0].Y * levels[0].Z * Lt_full;
    checkCudaErrors(cudaMallocAsync(
        &r_full, count * sizeof(LatticeComplex<T>), set_ptr->stream));
  }

  void ensure_e_odd_workspace() {
    if (e_odd_buf != nullptr) return;
    const size_t bytes = static_cast<size_t>(_LAT_SC_) *
                         static_cast<size_t>(levels[0].vol) *
                         sizeof(LatticeComplex<T>);
    checkCudaErrors(cudaMallocAsync(&e_odd_buf, bytes, set_ptr->stream));
  }

  /**
   * @brief Full-site Clover-Wilson dslash: out = D·in.
   *
   * Decomposes in into even/odd parity, applies the block operator
   *   (D·in)_e = D_ee·in_e - κ·H_eo·in_o
   *   (D·in)_o = D_oo·in_o - κ·H_oe·in_e
   * using the C++ parity-split dslash components, then recombines.
   * Both in/out are full-site vectors [sc, X, Y, Z, T] (2*lat_4dim_SC).
   */
  void fine_full_dslash_op(void *out, void *in) {
    ensure_parity_workspace();
    cudaStream_t S=set_ptr->stream;
    dim3 gv=set_ptr->gridDim, bv=set_ptr->blockDim;
    size_t ch=(size_t)(_LAT_SC_*levels[0].vol);   // one parity channel size (complex elems)

    // Split input into parity channels: even at parity_tmp[0], odd at +ch.
    full_to_parity(parity_tmp, in);
    checkCudaErrors(cudaStreamSynchronize(S));
    void *xe=parity_tmp;
    void *xo=(LatticeComplex<T>*)parity_tmp+ch;

    // (D·in)_e = D_ee·x_e - κ·H_eo·x_o
    give_copy_vals<T><<<gv,bv,0,S>>>(set_ptr->device_vec0, xe);
    clover_dslash_ee.give(set_ptr->device_vec0);              // vec0 = D_ee·x_e
    wilson_dslash.run_eo(set_ptr->device_vec1, xo, gauge);    // vec1 = H_eo·x_o
    checkCudaErrors(cudaStreamSynchronize(S));
    LatticeComplex<T> neg_kap(-kappa_val,0);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,(int)ch,&neg_kap,
        set_ptr->device_vec1,1,set_ptr->device_vec0,1));      // vec0 -= κ·vec1
    checkCudaErrors(cudaStreamSynchronize(S));
    give_copy_vals<T><<<gv,bv,0,S>>>(parity_dst, set_ptr->device_vec0);

    // (D·in)_o = D_oo·x_o - κ·H_oe·x_e
    give_copy_vals<T><<<gv,bv,0,S>>>(set_ptr->device_vec2, xo);
    clover_dslash_oo.give(set_ptr->device_vec2);              // vec2 = D_oo·x_o
    wilson_dslash.run_oe(set_ptr->device_vec0, xe, gauge);    // vec0 = H_oe·x_e
    checkCudaErrors(cudaStreamSynchronize(S));
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,(int)ch,&neg_kap,
        set_ptr->device_vec0,1,set_ptr->device_vec2,1));      // vec2 -= κ·vec0
    checkCudaErrors(cudaStreamSynchronize(S));
    give_copy_vals<T><<<gv,bv,0,S>>>((LatticeComplex<T>*)parity_dst+ch, set_ptr->device_vec2);

    // Combine parity → full-site output
    parity_to_full(out, parity_dst);
    checkCudaErrors(cudaStreamSynchronize(S));
  }

  /**
   * @brief Restrict fine full-site → coarse full-site.
   * Both vectors are full-site (non-parity-split).
   */
  void restrict_op(void *co, void *fi, int fl) {
    int l=fl+1, E=levels[l].dof, e=levels[fl].dof;
    int Xf=levels[fl].X,Yf=levels[fl].Y,Zf=levels[fl].Z,Ltf=levels[fl].Lt;
    int Xc=levels[l].X,Yc=levels[l].Y,Zc=levels[l].Z,Ltc=levels[l].Lt;
    int t=E*Xc*Yc*Zc*Ltc; dim3 g((t+runtime_block_size()-1)/runtime_block_size());
    // Petrov-Galerkin restriction: R = U^dag when the left set is wired, so
    // the coarse operator A_c = U^dag S V is consistent with the correction
    // P A_c^{-1} U^dag r.  Without it the historical V^dag is used.
    void *restrict_vecs = (null_vecs_left != nullptr &&
                           null_vecs_left[fl] != nullptr)
                              ? null_vecs_left[fl]
                              : null_vecs[fl];
    multigrid_restrict<T><<<g,runtime_block_size(),0,set_ptr->stream>>>(
        co,fi,restrict_vecs,E,e,Xf,Yf,Zf,Ltf,Xc,Yc,Zc,Ltc);
  }

  /**
   * @brief Prolong coarse full-site → fine full-site.
   */
  void prolong_op(void *fo, void *ci, int fl) {
    int l=fl+1, E=levels[l].dof, e=levels[fl].dof;
    int Xf=levels[fl].X,Yf=levels[fl].Y,Zf=levels[fl].Z,Ltf=levels[fl].Lt;
    int Xc=levels[l].X,Yc=levels[l].Y,Zc=levels[l].Z,Ltc=levels[l].Lt;
    int t=e*Xf*Yf*Zf*Ltf; dim3 g((t+runtime_block_size()-1)/runtime_block_size());
    multigrid_prolong<T><<<g,runtime_block_size(),0,set_ptr->stream>>>(
        fo,ci,null_vecs[fl],E,e,Xf,Yf,Zf,Ltf,Xc,Yc,Zc,Ltc);
  }

  int mixed_dof(int lev) const {
    return lev == 0 ? levels[0].dof : mixed_levels[lev].dof;
  }
  int mixed_X(int lev) const {
    return lev == 0 ? levels[0].X : mixed_levels[lev].X;
  }
  int mixed_Y(int lev) const {
    return lev == 0 ? levels[0].Y : mixed_levels[lev].Y;
  }
  int mixed_Z(int lev) const {
    return lev == 0 ? levels[0].Z : mixed_levels[lev].Z;
  }
  int mixed_Lt(int lev) const {
    return lev == 0 ? levels[0].Lt : mixed_levels[lev].Lt;
  }
  size_t mixed_vec_sz(int lev) const {
    // Homogeneous hierarchies deliberately keep the legacy typed
    // MgLevelState allocation and never create mixed_levels.  Verification
    // still uses this helper for type-erased vector sizes, so dispatch to the
    // typed storage unless a heterogeneous hierarchy is actually active.
    return (lev == 0 || !mixed_precision) ? levels[lev].vec_sz
                                          : mixed_levels[lev].vec_sz;
  }

  template <typename Out, typename In>
  void mixed_restrict_typed(void *co, void *fi, int fl) {
    const int l = fl + 1;
    const int E = mixed_dof(l), e = mixed_dof(fl);
    const int Xf = mixed_X(fl), Yf = mixed_Y(fl), Zf = mixed_Z(fl);
    const int Tf = mixed_Lt(fl);
    const int Xc = mixed_X(l), Yc = mixed_Y(l), Zc = mixed_Z(l);
    const int Tc = mixed_Lt(l);
    const int n = E * Xc * Yc * Zc * Tc;
    dim3 g((n + runtime_block_size() - 1) / runtime_block_size());
    multigrid_restrict_cast<Out, In><<<g, runtime_block_size(), 0, set_ptr->stream>>>(
        co, fi, null_vecs[fl], E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  }

  // Restriction is parent precision -> child precision.  Null vectors are
  // stored in the child precision, so the four explicit combinations are
  // selected from the params record rather than inferred from pointer size.
  void mixed_restrict_op(void *co, void *fi, int fl) {
    const int parent_type = level_data_type[fl];
    const int child_type = level_data_type[fl + 1];
    if (child_type == _LAT_C64_ && parent_type == _LAT_C64_)
      mixed_restrict_typed<float, float>(co, fi, fl);
    else if (child_type == _LAT_C64_ && parent_type == _LAT_C128_)
      mixed_restrict_typed<float, double>(co, fi, fl);
    else if (child_type == _LAT_C128_ && parent_type == _LAT_C64_)
      mixed_restrict_typed<double, float>(co, fi, fl);
    else if (child_type == _LAT_C128_ && parent_type == _LAT_C128_)
      mixed_restrict_typed<double, double>(co, fi, fl);
    else
      throw std::invalid_argument("Clover Multigrid: invalid restriction precision pair");
  }

  template <typename Out, typename In>
  void mixed_prolong_typed(void *fo, void *ci, int fl) {
    const int l = fl + 1;
    const int E = mixed_dof(l), e = mixed_dof(fl);
    const int Xf = mixed_X(fl), Yf = mixed_Y(fl), Zf = mixed_Z(fl);
    const int Tf = mixed_Lt(fl);
    const int Xc = mixed_X(l), Yc = mixed_Y(l), Zc = mixed_Z(l);
    const int Tc = mixed_Lt(l);
    const int n = e * Xf * Yf * Zf * Tf;
    dim3 g((n + runtime_block_size() - 1) / runtime_block_size());
    multigrid_prolong_cast<Out, In><<<g, runtime_block_size(), 0, set_ptr->stream>>>(
        fo, ci, null_vecs[fl], E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  }

  // Prolongation is child precision -> parent precision.  The null vectors
  // remain in the child precision (the In template argument); only the
  // accumulated correction is cast to the parent output type.
  void mixed_prolong_op(void *fo, void *ci, int fl) {
    const int parent_type = level_data_type[fl];
    const int child_type = level_data_type[fl + 1];
    if (parent_type == _LAT_C64_ && child_type == _LAT_C64_)
      mixed_prolong_typed<float, float>(fo, ci, fl);
    else if (parent_type == _LAT_C64_ && child_type == _LAT_C128_)
      mixed_prolong_typed<float, double>(fo, ci, fl);
    else if (parent_type == _LAT_C128_ && child_type == _LAT_C64_)
      mixed_prolong_typed<double, float>(fo, ci, fl);
    else if (parent_type == _LAT_C128_ && child_type == _LAT_C128_)
      mixed_prolong_typed<double, double>(fo, ci, fl);
    else
      throw std::invalid_argument("Clover Multigrid: invalid prolongation precision pair");
  }

  template <typename U>
  void mixed_zero_typed(void *v, size_t n) {
    checkCudaErrors(cudaMemsetAsync(v, 0, n * sizeof(LatticeComplex<U>),
                                    set_ptr->stream));
  }

  template <typename U>
  void mixed_copy_typed(void *dst, const void *src, size_t n) {
    checkCudaErrors(cudaMemcpyAsync(dst, src, n * sizeof(LatticeComplex<U>),
                                    cudaMemcpyDeviceToDevice,
                                    set_ptr->stream));
  }

  template <typename U>
  void mixed_axpy_typed(void *y, const void *x, size_t n,
                        const std::complex<U> &alpha) {
    LatticeComplex<U> a(static_cast<U>(alpha.real()),
                        static_cast<U>(alpha.imag()));
    CUBLAS_CHECK(_cublasAxpy<U>(set_ptr->cublasH, static_cast<int>(n), &a,
                                x, 1, y, 1));
  }

  template <typename U>
  std::complex<U> mixed_dot_host_typed(int lev, const void *a,
                                       const void *b) {
    MgLevelStateAny &st = mixed_levels[lev];
    const int n = static_cast<int>(st.vec_sz);
    LatticeComplex<U> *tmp = static_cast<LatticeComplex<U> *>(st.dot_tmp);
    if (n >= 65536) {
      int nblk = (n + 255) / 256;
      if (nblk > 1024) nblk = 1024;
      coarse_dot_kernel_multi<U, 256><<<nblk, 256, 0, set_ptr->stream>>>(
          static_cast<const LatticeComplex<U> *>(a),
          static_cast<const LatticeComplex<U> *>(b), n,
          static_cast<LatticeComplex<U> *>(st.dot_partials));
      coarse_dot_reduce_kernel<U, 256><<<1, 256, 0, set_ptr->stream>>>(
          static_cast<const LatticeComplex<U> *>(st.dot_partials), nblk,
          tmp);
    } else {
      coarse_dot_kernel<U, 256><<<1, 256, 0, set_ptr->stream>>>(
          static_cast<const LatticeComplex<U> *>(a),
          static_cast<const LatticeComplex<U> *>(b), n, tmp);
    }
    LatticeComplex<U> host(0, 0);
    checkCudaErrors(cudaMemcpyAsync(&host, tmp, sizeof(host),
                                    cudaMemcpyDeviceToHost,
                                    set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    return mpi_reduce_complex<U>(
        std::complex<U>(host.real(), host.imag()), n_mpi_pair_mixed_dot_host);
  }

  template <typename U>
  T mixed_norm_as_fine_typed(int lev, const void *v) {
    std::complex<U> z = mixed_dot_host_typed<U>(lev, v, v);
    U value = z.real();
    return static_cast<T>(sqrt(value > (U)0 && std::isfinite(value)
                                    ? value : (U)0));
  }

  template <typename U>
  void mixed_coarse_dslash_typed(int lev, void *out, void *in) {
    MgLevelStateAny &st = mixed_levels[lev];
    const int E = st.dof, X = st.X, Y = st.Y, Z = st.Z, Lt = st.Lt;
    const int n = E * X * Y * Z * Lt;
    dim3 g((n + runtime_block_size() - 1) / runtime_block_size());
    // R3: the thread-per-output kernel launches only E*vol/256 blocks; on the
    // L24 grid4 coarse volume that is 34 blocks for a 60-CU DCU, so most of
    // the device idles.  The 8-lane split spreads the E_in loop and reduces
    // in shared memory.  PYQCU_MG_COARSE_SPLIT=0 restores the old kernel.
    static const bool coarse_split = [] {
      const char *env = std::getenv("PYQCU_MG_COARSE_SPLIT");
      return env == nullptr || std::string(env) != "0";
    }();
    // R3-C experiment: the worker transposes sit/hop_nn/hop_diag to the
    // site-major layout ([.., x,y,z,t, E_out, E_in]) when this is set.
    // Measured 2026-12-12: 9% slower (4.149 vs 3.800 s; coarse +24%) --
    // site-major breaks the coalesced warp access; off by default.
    static const bool site_major = [] {
      const char *env = std::getenv("PYQCU_MG_SITE_MAJOR");
      return env != nullptr && std::string(env) == "1";
    }();
    dim3 g_split((n + 63) / 64);
    dim3 b_split(64, 8);
    if (mg_multi) {
      exchange_coarse_halo_typed<U>(lev, in);
      if (qcu_mpi_overlap_enabled()) {
        if (coarse_split) {
          multigrid_coarse_dslash_wide_halo_region_split<U>
              <<<g_split, b_split, 0, set_ptr->stream>>>(
                  out, in, coarse_exchange[lev].device_halo(),
                  sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E,
                  X, Y, Z, Lt, set_ptr->host_params[_GRID_X_],
                  set_ptr->host_params[_GRID_Y_],
                  set_ptr->host_params[_GRID_Z_],
                  set_ptr->host_params[_GRID_T_], 0, site_major);
          coarse_exchange[lev].finish(set_ptr->stream);
          multigrid_coarse_dslash_wide_halo_region_split<U>
              <<<g_split, b_split, 0, set_ptr->stream>>>(
                  out, in, coarse_exchange[lev].device_halo(),
                  sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E,
                  X, Y, Z, Lt, set_ptr->host_params[_GRID_X_],
                  set_ptr->host_params[_GRID_Y_],
                  set_ptr->host_params[_GRID_Z_],
                  set_ptr->host_params[_GRID_T_], 1, site_major);
        } else {
        multigrid_coarse_dslash_wide_halo_region<U>
            <<<g, runtime_block_size(), 0, set_ptr->stream>>>(
                out, in, coarse_exchange[lev].device_halo(),
                sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E, X,
                Y, Z, Lt, set_ptr->host_params[_GRID_X_],
                set_ptr->host_params[_GRID_Y_], set_ptr->host_params[_GRID_Z_],
                set_ptr->host_params[_GRID_T_], 0);
        coarse_exchange[lev].finish(set_ptr->stream);
        multigrid_coarse_dslash_wide_halo_region<U>
            <<<g, runtime_block_size(), 0, set_ptr->stream>>>(
                out, in, coarse_exchange[lev].device_halo(),
                sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E, X,
                Y, Z, Lt, set_ptr->host_params[_GRID_X_],
                set_ptr->host_params[_GRID_Y_], set_ptr->host_params[_GRID_Z_],
                set_ptr->host_params[_GRID_T_], 1);
        }
      } else {
        coarse_exchange[lev].finish(set_ptr->stream);
        multigrid_coarse_dslash_wide_halo<U>
            <<<g, runtime_block_size(), 0, set_ptr->stream>>>(
                out, in, coarse_exchange[lev].device_halo(),
                sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1], E, X,
                Y, Z, Lt, set_ptr->host_params[_GRID_X_],
                set_ptr->host_params[_GRID_Y_], set_ptr->host_params[_GRID_Z_],
                set_ptr->host_params[_GRID_T_]);
      }
    } else {
      multigrid_coarse_dslash_wide<U><<<g, runtime_block_size(), 0,
                                        set_ptr->stream>>>(
          out, in, sit_packed[lev - 1], hop_nn[lev - 1], hop_diag[lev - 1],
          E, X, Y, Z, Lt);
    }
  }

  void mixed_coarse_dslash_op(void *out, void *in, int lev) {
    if (level_data_type[lev] == _LAT_C64_)
      mixed_coarse_dslash_typed<float>(lev, out, in);
    else if (level_data_type[lev] == _LAT_C128_)
      mixed_coarse_dslash_typed<double>(lev, out, in);
    else
      throw std::invalid_argument("Clover Multigrid: invalid coarse dslash precision");
  }

  template <typename U>
  void mixed_compute_residual_typed(int lev) {
    MgLevelStateAny &st = mixed_levels[lev];
    mixed_coarse_dslash_typed<U>(lev, st.v, st.x);
    mixed_copy_typed<U>(st.r, st.rhs, st.vec_sz);
    mixed_axpy_typed<U>(st.r, st.v, st.vec_sz,
                        std::complex<U>(static_cast<U>(-1), 0));
  }

  // Level 0 is the physical fine Schur operator and is owned by the
  // enclosing LatticeCloverMultigrid<T>, not by a type-erased coarse state.
  // Keep this separate from mixed_compute_residual_typed(): the latter uses
  // the Galerkin stencil indexed by (lev - 1), which does not exist at lev=0.
  void mixed_compute_fine_residual() {
    MgLevelState<T> &st = levels[0];
    fine_dslash_op(set_ptr->device_vec0, st.x);
    bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0,
                              set_ptr->stream>>>(
        st.rhs, set_ptr->device_vec0, st.r,
        static_cast<void *>(set_ptr->device_vals));
  }

  template <typename U>
  void mixed_smooth_typed(int lev, int n_iter) {
    MgLevelStateAny &st = mixed_levels[lev];
    for (int k = 0; k < n_iter; ++k) {
      mixed_coarse_dslash_typed<U>(lev, st.v, st.r);
      std::complex<U> num = mixed_dot_host_typed<U>(lev, st.v, st.r);
      std::complex<U> den = mixed_dot_host_typed<U>(lev, st.v, st.v);
      U den_abs = static_cast<U>(std::abs(den));
      if (!std::isfinite(den_abs) || den_abs <= (U)1e-30) break;
      std::complex<U> alpha = num / den;
      if (!std::isfinite(alpha.real()) || !std::isfinite(alpha.imag())) break;
      mixed_axpy_typed<U>(st.x, st.r, st.vec_sz, alpha);
      mixed_axpy_typed<U>(st.r, st.v, st.vec_sz, -alpha);
    }
  }

  template <typename U>
  void mixed_smooth_cg_typed(int lev, int n_iter) {
    MgLevelStateAny &st = mixed_levels[lev];
    mixed_copy_typed<U>(st.p, st.r, st.vec_sz);
    std::complex<U> rr = mixed_dot_host_typed<U>(lev, st.r, st.r);
    for (int k = 0; k < n_iter; ++k) {
      if (!std::isfinite(rr.real()) || !std::isfinite(rr.imag()) ||
          rr.real() <= (U)1e-30)
        break;
      mixed_coarse_dslash_typed<U>(lev, st.v, st.p);
      std::complex<U> pap = mixed_dot_host_typed<U>(lev, st.p, st.v);
      if (!std::isfinite(pap.real()) || !std::isfinite(pap.imag()) ||
          std::abs(pap) <= (U)1e-30)
        break;
      std::complex<U> alpha = rr / pap;
      if (!std::isfinite(alpha.real()) || !std::isfinite(alpha.imag()))
        break;
      mixed_axpy_typed<U>(st.x, st.p, st.vec_sz, alpha);
      mixed_axpy_typed<U>(st.r, st.v, st.vec_sz, -alpha);
      std::complex<U> rr_new = mixed_dot_host_typed<U>(lev, st.r, st.r);
      if (!std::isfinite(rr_new.real()) || !std::isfinite(rr_new.imag()) ||
          rr_new.real() < (U)0)
        break;
      std::complex<U> beta = rr_new / rr;
      mixed_copy_typed<U>(st.t, st.p, st.vec_sz);
      mixed_copy_typed<U>(st.p, st.r, st.vec_sz);
      mixed_axpy_typed<U>(st.p, st.t, st.vec_sz, beta);
      rr = rr_new;
    }
  }

  template <typename U>
  void mixed_smooth_chebyshev_typed(int lev, int n_iter) {
    if (n_iter <= 0) return;
    MgLevelStateAny &st = mixed_levels[lev];
    mixed_coarse_dslash_typed<U>(lev, st.v, st.r);
    std::complex<U> rr = mixed_dot_host_typed<U>(lev, st.r, st.r);
    std::complex<U> ar = mixed_dot_host_typed<U>(lev, st.v, st.v);
    U rr_real = rr.real(), ar_real = ar.real();
    U ratio = rr_real > (U)0 && ar_real >= (U)0
                  ? static_cast<U>(sqrt(ar_real / rr_real))
                  : (U)1;
    if (!std::isfinite(ratio) || ratio <= (U)0) ratio = (U)1;
    U lambda_max = (U)8 * ratio;
    if (!std::isfinite(lambda_max) || lambda_max < (U)1)
      lambda_max = (U)1;
    if (lambda_max > (U)1e6) lambda_max = (U)1e6;
    U lambda_min = (U)0.05 * lambda_max;
    U theta = (lambda_max + lambda_min) * (U)0.5;
    U delta = (lambda_max - lambda_min) * (U)0.5;
    if (!std::isfinite(theta) || theta <= (U)0) return;
    U alpha = (U)1 / theta, beta = (U)0;
    mixed_zero_typed<U>(st.p, st.vec_sz);
    for (int k = 0; k < n_iter; ++k) {
      mixed_copy_typed<U>(st.t, st.p, st.vec_sz);
      mixed_zero_typed<U>(st.p, st.vec_sz);
      mixed_axpy_typed<U>(st.p, st.r, st.vec_sz,
                          std::complex<U>(alpha, 0));
      if (beta != (U)0)
        mixed_axpy_typed<U>(st.p, st.t, st.vec_sz,
                            std::complex<U>(beta, 0));
      mixed_axpy_typed<U>(st.x, st.p, st.vec_sz,
                          std::complex<U>(1, 0));
      mixed_coarse_dslash_typed<U>(lev, st.v, st.p);
      mixed_axpy_typed<U>(st.r, st.v, st.vec_sz,
                          std::complex<U>(-1, 0));
      U next_beta = (delta * alpha * (U)0.5) *
                    (delta * alpha * (U)0.5);
      U denom = theta - next_beta;
      if (!std::isfinite(next_beta) || !std::isfinite(denom) ||
          denom <= (U)0) {
        beta = (U)0;
        alpha = (U)0.8 / lambda_max;
      } else {
        beta = next_beta;
        alpha = (U)1 / denom;
      }
    }
  }

  template <typename U>
  void mixed_solve_typed(int lev) {
    MgLevelStateAny &st = mixed_levels[lev];
    const size_t n = st.vec_sz;
    mixed_last_iters = 0;
    // R3/M1: optional warm start from the previous V-cycle's coarse solution.
    // The coarse RHS is the restricted fine residual and changes slowly, so
    // the previous correction is a good initial guess; the loop still uses
    // the true residual and the same tolerance contract.  Enabled only via
    // PYQCU_MG_COARSE_WARM=1 so the cold baseline stays reproducible.
    static const bool mixed_warm =
        std::getenv("PYQCU_MG_COARSE_WARM") != nullptr &&
        std::string(std::getenv("PYQCU_MG_COARSE_WARM")) != "0";
    const bool warm = mixed_warm && st.has_solution;
    if (warm) {
      mixed_coarse_dslash_typed<U>(lev, st.v, st.x);
      mixed_copy_typed<U>(st.r, st.rhs, n);
      mixed_axpy_typed<U>(st.r, st.v, n, std::complex<U>(-1, 0));
    } else {
      mixed_zero_typed<U>(st.x, n);
      mixed_copy_typed<U>(st.r, st.rhs, n);
    }
    mixed_copy_typed<U>(st.r_tilde, st.r, n);
    mixed_zero_typed<U>(st.p, n);
    mixed_zero_typed<U>(st.v, n);
    mixed_zero_typed<U>(st.s, n);
    mixed_zero_typed<U>(st.t, n);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

    U rhs_norm = mixed_norm_as_fine_typed<U>(lev, st.rhs);
    if (!std::isfinite(rhs_norm) || rhs_norm <= (U)1e-30) return;
    U tol = static_cast<U>(st.tol > 0.0 ? st.tol : 1e-3);
    U target = tol * rhs_norm;
    U rn = mixed_norm_as_fine_typed<U>(lev, st.r);
    std::complex<U> rho_prev(1, 0), alpha(1, 0), omega(1, 0);
    const U scale = rhs_norm * rhs_norm > (U)1 ? rhs_norm * rhs_norm : (U)1;
    // Always execute at least one coarse segment (8 BiCGStab steps, the same
    // minimum the iterative coarse path gets from GRAPH_SEG) before honouring
    // the tolerance.  With a loose coarse_tol_factor the target can exceed the
    // initial residual; the old loop then ran ZERO iterations, produced x=0,
    // and with mu_pre=0 made the mixed preconditioner return zero (spurious
    // FGMRES "convergence").
    const int min_iters = st.max_iter < 8 ? st.max_iter : 8;
    for (int it = 0; it < st.max_iter && (it < min_iters || rn > target);
         ++it) {
      mixed_last_iters = it + 1;
      std::complex<U> rho = mixed_dot_host_typed<U>(lev, st.r_tilde, st.r);
      if (!std::isfinite(rho.real()) || !std::isfinite(rho.imag()) ||
          std::abs(rho) <= (U)1e-13 * scale ||
          std::abs(rho_prev) <= (U)1e-13 * scale ||
          std::abs(omega) <= (U)1e-30) {
        // A clean restart from the current residual is preferable to writing
        // NaNs into a lower-precision coarse level.
        mixed_copy_typed<U>(st.r_tilde, st.r, n);
        rho_prev = std::complex<U>(1, 0);
        alpha = std::complex<U>(1, 0);
        omega = std::complex<U>(1, 0);
        mixed_zero_typed<U>(st.p, n);
        mixed_zero_typed<U>(st.v, n);
        rho = mixed_dot_host_typed<U>(lev, st.r_tilde, st.r);
        if (std::abs(rho) <= (U)1e-30) break;
      }
      std::complex<U> beta = (rho / rho_prev) * (alpha / omega);
      // Preserve the previous search direction before replacing p.  The
      // BiCGStab recurrence is p = r + beta * (p - omega*v); using p itself
      // as both the source and destination after copying r would silently
      // turn this into (1 + beta)r and discard the Krylov history.
      mixed_copy_typed<U>(st.t, st.p, n);
      mixed_copy_typed<U>(st.p, st.r, n);
      mixed_axpy_typed<U>(st.p, st.t, n, beta);
      mixed_axpy_typed<U>(st.p, st.v, n, -beta * omega);
      mixed_coarse_dslash_typed<U>(lev, st.v, st.p);
      std::complex<U> denom =
          mixed_dot_host_typed<U>(lev, st.r_tilde, st.v);
      if (std::abs(denom) <= (U)1e-30 || !std::isfinite(denom.real()) ||
          !std::isfinite(denom.imag())) break;
      alpha = rho / denom;
      mixed_copy_typed<U>(st.s, st.r, n);
      mixed_axpy_typed<U>(st.s, st.v, n, -alpha);
      U sn = mixed_norm_as_fine_typed<U>(lev, st.s);
      mixed_axpy_typed<U>(st.x, st.p, n, alpha);
      if (it + 1 >= min_iters && sn <= target) {
        mixed_copy_typed<U>(st.r, st.s, n);
        rn = sn;
        break;
      }
      mixed_coarse_dslash_typed<U>(lev, st.t, st.s);
      std::complex<U> ts = mixed_dot_host_typed<U>(lev, st.t, st.s);
      std::complex<U> tt = mixed_dot_host_typed<U>(lev, st.t, st.t);
      if (std::abs(tt) <= (U)1e-30 || !std::isfinite(tt.real()) ||
          !std::isfinite(tt.imag())) break;
      omega = ts / tt;
      mixed_axpy_typed<U>(st.x, st.s, n, omega);
      mixed_copy_typed<U>(st.r, st.s, n);
      mixed_axpy_typed<U>(st.r, st.t, n, -omega);
      mixed_copy_typed<U>(st.p, st.p, n);
      rn = mixed_norm_as_fine_typed<U>(lev, st.r);
      rho_prev = rho;
      if (!std::isfinite(rn)) break;
    }
    st.has_solution = true;
  }

  void mixed_smooth(int lev, int n_iter) {
    if (use_chebyshev_smoother) {
      if (level_data_type[lev] == _LAT_C64_)
        mixed_smooth_chebyshev_typed<float>(lev, n_iter);
      else
        mixed_smooth_chebyshev_typed<double>(lev, n_iter);
    } else if (use_mr_smoother) {
      if (level_data_type[lev] == _LAT_C64_)
        mixed_smooth_typed<float>(lev, n_iter);
      else
        mixed_smooth_typed<double>(lev, n_iter);
    } else if (level_data_type[lev] == _LAT_C64_) {
      mixed_smooth_cg_typed<float>(lev, n_iter);
    } else {
      mixed_smooth_cg_typed<double>(lev, n_iter);
    }
  }

  void mixed_solve(int lev) {
    if (level_data_type[lev] == _LAT_C64_)
      mixed_solve_typed<float>(lev);
    else
      mixed_solve_typed<double>(lev);
  }

  void mixed_coarse_correction(int lev, MgCycleKind child_kind) {
    const int parent_type = level_data_type[lev];
    const size_t parent_n = mixed_vec_sz(lev);
    const size_t parent_bytes = parent_n *
        (parent_type == _LAT_C64_ ? sizeof(LatticeComplex<float>)
                                  : sizeof(LatticeComplex<double>));
    void *corr = nullptr;
    checkCudaErrors(cudaMallocAsync(&corr, parent_bytes, set_ptr->stream));
    mixed_restrict_op(mixed_levels[lev + 1].rhs, mixed_levels[lev].r, lev);
    if (level_data_type[lev + 1] == _LAT_C64_)
      mixed_zero_typed<float>(mixed_levels[lev + 1].x,
                              mixed_levels[lev + 1].vec_sz);
    else
      mixed_zero_typed<double>(mixed_levels[lev + 1].x,
                               mixed_levels[lev + 1].vec_sz);
    mixed_v_cycle(lev + 1, child_kind);
    mixed_prolong_op(corr, mixed_levels[lev + 1].x, lev);
    if (parent_type == _LAT_C64_)
      mixed_axpy_typed<float>(mixed_levels[lev].x, corr, parent_n,
                              std::complex<float>(1, 0));
    else
      mixed_axpy_typed<double>(mixed_levels[lev].x, corr, parent_n,
                               std::complex<double>(1, 0));
    if (lev == 0) {
      mixed_compute_fine_residual();
    } else if (parent_type == _LAT_C64_) {
      mixed_compute_residual_typed<float>(lev);
    } else {
      mixed_compute_residual_typed<double>(lev);
    }
    checkCudaErrors(cudaFreeAsync(corr, set_ptr->stream));
  }

  void mixed_v_cycle(int lev, MgCycleKind requested_kind) {
    if (lev >= num_levels - 1) {
      auto ms0 = std::chrono::high_resolution_clock::now();
      mixed_solve(lev);
      auto ms1 = std::chrono::high_resolution_clock::now();
      prof_coarse_solve_ms +=
          std::chrono::duration<double, std::milli>(ms1 - ms0).count();
      prof_n_coarse_iters += mixed_last_iters;
      return;
    }
    MgLevelStateAny &st = mixed_levels[lev];
    if (level_data_type[lev] == _LAT_C64_) {
      mixed_zero_typed<float>(st.x, st.vec_sz);
      mixed_copy_typed<float>(st.r, st.rhs, st.vec_sz);
    } else {
      mixed_zero_typed<double>(st.x, st.vec_sz);
      mixed_copy_typed<double>(st.r, st.rhs, st.vec_sz);
    }
    // Smoothing counts must follow the same mu_pre/mu_post contract as the
    // homogeneous S path.  The old hardcoded 2 pre + 1 post made the mixed
    // preconditioner far weaker than the production 0 + 10, which is the
    // most likely reason the FGMRES gate rejected every mixed coarse
    // correction (logs/v202612120024 §4.19).
    int mu_pre = set_ptr->host_params[_MG_MU_PRE_];
    if (mu_pre < 0) mu_pre = 0;
    else if (mu_pre == 0) mu_pre = 4;
    const int mu_post = mg_mu_post();
    mixed_smooth(lev, mu_pre);
    if (requested_kind == MgCycleKind::W) {
      mixed_coarse_correction(lev, MgCycleKind::W);
      mixed_coarse_correction(lev, MgCycleKind::W);
    } else if (requested_kind == MgCycleKind::F) {
      mixed_coarse_correction(lev, MgCycleKind::F);
      mixed_coarse_correction(lev, MgCycleKind::V);
    } else if (requested_kind == MgCycleKind::K) {
      mixed_coarse_correction(lev, MgCycleKind::K);
    } else {
      mixed_coarse_correction(lev, MgCycleKind::V);
    }
    mixed_smooth(lev, mu_post);
  }

  // ==================================================================
  // Dot products — matching LatticeCloverBistabCg::_dot_mpi EXACTLY
  // ==================================================================

  /**
   * @brief MPI-parallel dot product for fine-level (level 0) vectors.
   *
   * Computes dot = sum_i conj(a[i]) * b[i] across all MPI ranks.
   * Writes cublasDot result to device_vals[_send_tmp_], copies D→H,
   * runs MPI_Allreduce, then copies H→D to device_vals[vals_idx].
   *
   * CRITICAL: The result is in BOTH host_vals[vals_idx] AND
   * device_vals[vals_idx] after this call returns.
   */
  void dot_mpi(void *a, void *b, int vals_idx, int si) {
    LatticeComplex<T> *dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[si],set_ptr->lat_4dim_SC,
        a,1,b,1,&dv[_send_tmp_]));
    checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_],&dv[_send_tmp_],
        sizeof(LatticeComplex<T>),cudaMemcpyDeviceToHost,set_ptr->streams[si]));
    mpi_reduction_barrier();
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[si]));
    _MPI_Allreduce<T>(&host_vals[_send_tmp_],&host_vals[vals_idx],_REAL_IMAG_,
        MPI_SUM,MPI_COMM_WORLD);
    count_unmodified_pair_reduction();
    mpi_reduction_barrier();
    checkCudaErrors(cudaMemcpyAsync(&dv[vals_idx],&host_vals[vals_idx],
        sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,set_ptr->streams[si]));
  }

  /**
   * @brief MPI-parallel dot product for FULL-site level-0 vectors.
   * Same protocol as dot_mpi but sums over 2*lat_4dim_SC elements
   * (the full-site level-0 vectors have size [sc, X, Y, Z, T]).
   */
  void dot_full_mpi(void *a, void *b, int vals_idx, int si) {
    LatticeComplex<T> *dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    int n = 2 * set_ptr->lat_4dim_SC;
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[si],n,
        a,1,b,1,&dv[_send_tmp_]));
    checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_],&dv[_send_tmp_],
        sizeof(LatticeComplex<T>),cudaMemcpyDeviceToHost,set_ptr->streams[si]));
    mpi_reduction_barrier();
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[si]));
    _MPI_Allreduce<T>(&host_vals[_send_tmp_],&host_vals[vals_idx],_REAL_IMAG_,
        MPI_SUM,MPI_COMM_WORLD);
    count_unmodified_pair_reduction();
    mpi_reduction_barrier();
    checkCudaErrors(cudaMemcpyAsync(&dv[vals_idx],&host_vals[vals_idx],
        sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,set_ptr->streams[si]));
  }

  /**
   * @brief Fuse two adjacent fine-level complex dot products into one
   *        four-scalar Allreduce.
   *
   * The two local dots run on their independent cuBLAS streams. Each stream is
   * synchronized once so the host partials are valid, then MPI performs one
   * deterministic count=4 reduction. Both global results are published on the
   * second stream before the caller launches the scalar consumer there.
   */
  void dot_mpi_pair(void *left, void *right0, void *right1, int n,
                    int vals_idx0, int vals_idx1, int si0, int si1) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    CUBLAS_CHECK(_cublasDot<T>(
        set_ptr->cublasHs[si0], n, left, 1, right0, 1,
        &dv[vals_idx0]));
    CUBLAS_CHECK(_cublasDot<T>(
        set_ptr->cublasHs[si1], n, left, 1, right1, 1,
        &dv[vals_idx1]));
    checkCudaErrors(cudaMemcpyAsync(
        &host_vals[vals_idx0], &dv[vals_idx0],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        set_ptr->streams[si0]));
    checkCudaErrors(cudaMemcpyAsync(
        &host_vals[vals_idx1], &dv[vals_idx1],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        set_ptr->streams[si1]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[si0]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[si1]));

    std::complex<T> result0(
        host_vals[vals_idx0].real(), host_vals[vals_idx0].imag());
    std::complex<T> result1(
        host_vals[vals_idx1].real(), host_vals[vals_idx1].imag());
    mpi_reduce_complex_pair<T>(result0, result1, result0, result1);
    host_vals[vals_idx0] =
        LatticeComplex<T>(result0.real(), result0.imag());
    host_vals[vals_idx1] =
        LatticeComplex<T>(result1.real(), result1.imag());
    checkCudaErrors(cudaMemcpyAsync(
        &dv[vals_idx0], &host_vals[vals_idx0],
        sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice,
        set_ptr->streams[si1]));
    checkCudaErrors(cudaMemcpyAsync(
        &dv[vals_idx1], &host_vals[vals_idx1],
        sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice,
        set_ptr->streams[si1]));
  }

  /**
   * @brief Dot product for coarse-level vectors (single GPU, no MPI).
   *
   * Uses the single-block reduction kernel coarse_dot_kernel (see above)
   * instead of cublasDot — profiling showed the cublas launch + memcpy
   * overhead dominated coarse solves.  Writes device_vals[vals_idx] on-device
   * and mirrors to host_vals only for the convergence check.
   *
   * Multi-rank: the local partial sum is reduced across ranks with
   * MPI_Allreduce (real/imag separately) so every rank sees the global dot.
   */
  void dot_coarse(void *a, void *b, int lv, int vals_idx, int si) {
    auto d0=std::chrono::high_resolution_clock::now();
    LatticeComplex<T> *dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    // 2026-08-15 dev76: large coarse vectors (>= 64K elements) use the
    // multi-block grid-stride reduction (single-block serialized ~768 adds
    // per thread at 196608 elements dominated the coarse solve).
    int n = (int)levels[lv].vec_sz;
    if (n >= 65536) {
      int nblk = (n + 255) / 256; if (nblk > 256) nblk = 256;
      coarse_dot_kernel_multi<T, 256><<<nblk, 256, 0, set_ptr->streams[si]>>>(
          static_cast<const LatticeComplex<T>*>(a),
          static_cast<const LatticeComplex<T>*>(b), n,
          static_cast<LatticeComplex<T>*>(coarse_partials));
      coarse_dot_reduce_kernel<T, 256><<<1, 256, 0, set_ptr->streams[si]>>>(
          static_cast<const LatticeComplex<T>*>(coarse_partials), nblk, &dv[vals_idx]);
    } else {
      coarse_dot_kernel<T, 256><<<1, 256, 0, set_ptr->streams[si]>>>(
          static_cast<const LatticeComplex<T>*>(a), static_cast<const LatticeComplex<T>*>(b),
          n, &dv[vals_idx]);
    }
    // Mirror to host ONLY for the convergence check (host_vals[_norm2_tmp_]).
    checkCudaErrors(cudaMemcpyAsync(&host_vals[vals_idx], &dv[vals_idx],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, set_ptr->streams[si]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[si]));
    if (mg_multi) {
      const std::complex<T> reduced = mpi_reduce_complex<T>(
          std::complex<T>(host_vals[vals_idx].real(),
                          host_vals[vals_idx].imag()), n_mpi_pair_dot_coarse);
      host_vals[vals_idx] = LatticeComplex<T>(reduced.real(), reduced.imag());
      // Mirror the reduced value back to device_vals — the BiStabCG kernels
      // read the scalars from device memory.
      checkCudaErrors(cudaMemcpyAsync(&dv[vals_idx], &host_vals[vals_idx],
          sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice,
          set_ptr->streams[si]));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[si]));
    }
    auto d1=std::chrono::high_resolution_clock::now();
    prof_coarse_dot_ms += std::chrono::duration<double,std::milli>(d1-d0).count();
  }

  // ---- Vector helpers ----
  void zero_c(void *v,int l) {
    checkCudaErrors(cudaMemsetAsync(v,0,levels[l].vec_sz*sizeof(LatticeComplex<T>),set_ptr->stream));
  }
  // Helper: grid dimensions for site-processing kernels (each thread = 1 site × all DOF).
  // The BiStabCG kernels (give_copy_vals, bistabcg_give_*) process _LAT_SC_ elements
  // per thread, so the number of threads must be (effective vec_sz)/_LAT_SC_
  // (NOT levels[lev].vol, which is the site count for 12-DOF vectors only).  This makes
  // the infrastructure correct for coarse levels with E != 12 (e.g. dof_list=[12,24,...])
  // and for the full-site level 0 (whose vectors are 2× the per-channel vec_sz).
  dim3 site_grid(int lev) {
    size_t eff = levels[lev].is_fullsite ? 2*levels[lev].vec_sz : levels[lev].vec_sz;
    int t=(int)(eff / _LAT_SC_);
    return dim3((t+runtime_block_size()-1)/runtime_block_size());
  }
  dim3 vector_grid(size_t n) {
    return dim3((int)((n + runtime_block_size() - 1) / runtime_block_size()));
  }
  void copy_c(void *d,void *s,int l) {
    give_copy_vals<T><<<site_grid(l),runtime_block_size(),0,set_ptr->stream>>>(d,s);
  }

  // Host-visible norm helpers used only once per Chebyshev smoother call.
  // Keeping the estimate outside the fixed-step recurrence preserves the
  // usual Nsteps semantics while avoiding a host round-trip for every
  // polynomial step.
  T fine_norm2_host(void *v, int n) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    cudaStream_t S = set_ptr->stream;
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n, v, 1, v, 1,
                               &dv[_send_tmp_]));
    checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_], &dv[_send_tmp_],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, S));
    checkCudaErrors(cudaStreamSynchronize(S));
    T value = host_vals[_send_tmp_].real();
    value = mpi_reduce_real(value);
    return value > (T)0 && std::isfinite(value) ? value : (T)0;
  }

  std::complex<T> fine_dot_host(void *a, void *b, int n) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    cudaStream_t S = set_ptr->stream;
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n, a, 1, b, 1,
                               &dv[_send_tmp_]));
    checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_], &dv[_send_tmp_],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, S));
    checkCudaErrors(cudaStreamSynchronize(S));
    return mpi_reduce_complex<T>(
        std::complex<T>(host_vals[_send_tmp_].real(),
                        host_vals[_send_tmp_].imag()),
        n_mpi_pair_fine_dot_host);
  }

  T coarse_norm2_host(int lev, void *v) {
    LatticeComplex<T> *dest =
        check_dev == nullptr
            ? static_cast<LatticeComplex<T> *>(set_ptr->device_vals) +
                  _send_tmp_
            : static_cast<LatticeComplex<T> *>(check_dev);
    coarse_dot_dest(lev, static_cast<const LatticeComplex<T> *>(v),
                    static_cast<const LatticeComplex<T> *>(v), dest);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    T value = check_host == nullptr ? (T)0 : check_host[0].real();
    value = mpi_reduce_real(value);
    return value > (T)0 && std::isfinite(value) ? value : (T)0;
  }

  // Estimate a deliberately conservative interval for the polynomial.  The
  // ratio ||A r||/||r|| is only a sample of the spectrum, hence the factor 8;
  // the lower endpoint is a smoothing cutoff rather than an assertion that
  // the non-Hermitian Schur operator is positive definite.
  void chebyshev_bounds(T ratio, T &lambda_min, T &lambda_max) {
    if (!std::isfinite(ratio) || ratio <= (T)0) ratio = (T)1;
    lambda_max = (T)8 * ratio;
    if (!std::isfinite(lambda_max) || lambda_max < (T)1)
      lambda_max = (T)1;
    if (lambda_max > (T)1e6) lambda_max = (T)1e6;
    lambda_min = (T)0.05 * lambda_max;
    T theta = (lambda_max + lambda_min) * (T)0.5;
    if (!std::isfinite(theta) || theta <= (T)0) {
      lambda_min = (T)0.05;
      lambda_max = (T)1;
    }
  }

  void chebyshev_smooth_coarse(int lev, int n_iter) {
    if (n_iter <= 0) return;
    auto &st = levels[lev];
    cudaStream_t S = set_ptr->stream;

    // One sample matvec supplies a scale for this level.  This is intentionally
    // performed once per call, not once per iteration.
    coarse_dslash_op(st.v, st.r, lev);
    T rr2 = coarse_norm2_host(lev, st.r);
    T ar2 = coarse_norm2_host(lev, st.v);
    T ratio = (rr2 > (T)0 && ar2 >= (T)0) ? sqrt(ar2 / rr2) : (T)1;
    T lambda_min, lambda_max;
    chebyshev_bounds(ratio, lambda_min, lambda_max);
    T theta = (lambda_max + lambda_min) * (T)0.5;
    T delta = (lambda_max - lambda_min) * (T)0.5;
    T alpha = (theta > (T)0) ? (T)1 / theta : (T)0;
    T beta = (T)0;
    if (!std::isfinite(alpha) || alpha <= (T)0) {
      alpha = (T)1 / lambda_max;
      beta = (T)0;
    }

    zero_c(st.p, lev);
    checkCudaErrors(cudaMemsetAsync(coarse_breakdown, 0, sizeof(int), S));
    int n = static_cast<int>(st.vec_sz);
    dim3 g = vector_grid(st.vec_sz);
    for (int k = 0; k < n_iter; ++k) {
      mg_cheb_update_p_x<T><<<g, runtime_block_size(), 0, S>>>(
          static_cast<LatticeComplex<T> *>(st.p),
          static_cast<LatticeComplex<T> *>(st.x),
          static_cast<const LatticeComplex<T> *>(st.r), alpha, beta, n,
          coarse_breakdown);
      coarse_dslash_op(st.v, st.p, lev);
      mg_cheb_update_r<T><<<g, runtime_block_size(), 0, S>>>(
          static_cast<LatticeComplex<T> *>(st.r),
          static_cast<const LatticeComplex<T> *>(st.v), n, coarse_breakdown);

      // Chebyshev recurrence: beta_{k+1}=(delta*alpha_k/2)^2,
      // alpha_{k+1}=1/(theta-beta_{k+1}).  Fall back to damped Richardson
      // coefficients if roundoff or a bad estimate makes the recurrence
      // unusable.
      T next_beta = (delta * alpha * (T)0.5) *
                    (delta * alpha * (T)0.5);
      T denom = theta - next_beta;
      if (!std::isfinite(next_beta) || !std::isfinite(denom) ||
          denom <= (T)0) {
        beta = (T)0;
        alpha = (T)0.8 / lambda_max;
      } else {
        beta = next_beta;
        alpha = (T)1 / denom;
      }
    }
    checkCudaErrors(cudaStreamSynchronize(S));
    int bad = 0;
    checkCudaErrors(cudaMemcpy(&bad, coarse_breakdown, sizeof(int),
                               cudaMemcpyDeviceToHost));
    if (bad && rank == 0 && verbose) {
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n Chebyshev smoother "
                   "rejected a non-finite update at level " +
                   std::to_string(lev), rank, true);
    }
  }

  void chebyshev_smooth_fine(void *out, void *in, int n_iter) {
    if (n_iter <= 0) return;
    cudaStream_t S = set_ptr->stream;
    const int n = static_cast<int>(set_ptr->lat_4dim_SC);

    // The input residual is already in rt0.  Use device_vec1 only for the
    // one-time scale sample, then reuse it as A p in the recurrence.
    fine_dslash_op(set_ptr->device_vec1, in);
    T rr2 = fine_norm2_host(in, n);
    T ar2 = fine_norm2_host(set_ptr->device_vec1, n);
    T ratio = (rr2 > (T)0 && ar2 >= (T)0) ? sqrt(ar2 / rr2) : (T)1;
    T lambda_min, lambda_max;
    chebyshev_bounds(ratio, lambda_min, lambda_max);
    T theta = (lambda_max + lambda_min) * (T)0.5;
    T delta = (lambda_max - lambda_min) * (T)0.5;
    T alpha = (theta > (T)0) ? (T)1 / theta : (T)0;
    T beta = (T)0;
    if (!std::isfinite(alpha) || alpha <= (T)0) {
      alpha = (T)1 / lambda_max;
      beta = (T)0;
    }

    checkCudaErrors(cudaMemsetAsync(p0, 0,
        (size_t)n * sizeof(LatticeComplex<T>), S));
    checkCudaErrors(cudaMemsetAsync(coarse_breakdown, 0, sizeof(int), S));
    dim3 g = vector_grid(n);
    for (int k = 0; k < n_iter; ++k) {
      mg_cheb_update_p_x<T><<<g, runtime_block_size(), 0, S>>>(
          static_cast<LatticeComplex<T> *>(p0),
          static_cast<LatticeComplex<T> *>(out),
          static_cast<const LatticeComplex<T> *>(in), alpha, beta, n,
          coarse_breakdown);
      fine_dslash_op(set_ptr->device_vec1, p0);
      mg_cheb_update_r<T><<<g, runtime_block_size(), 0, S>>>(
          static_cast<LatticeComplex<T> *>(in),
          static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1), n,
          coarse_breakdown);

      T next_beta = (delta * alpha * (T)0.5) *
                    (delta * alpha * (T)0.5);
      T denom = theta - next_beta;
      if (!std::isfinite(next_beta) || !std::isfinite(denom) ||
          denom <= (T)0) {
        beta = (T)0;
        alpha = (T)0.8 / lambda_max;
      } else {
        beta = next_beta;
        alpha = (T)1 / denom;
      }
    }
    checkCudaErrors(cudaStreamSynchronize(S));
    int bad = 0;
    checkCudaErrors(cudaMemcpy(&bad, coarse_breakdown, sizeof(int),
                               cudaMemcpyDeviceToHost));
    if (bad && rank == 0 && verbose) {
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n Chebyshev smoother "
                   "rejected a non-finite fine update", rank, true);
    }
  }

  // ==================================================================
  // Coarse-level dot into a device_vals slot.  Single-rank retains the
  // original device-only path.  In a genuinely distributed coarse solve the
  // scalar must be globally reduced before the following vector kernel reads
  // it; a local dot is not equivalent to a replicated-global implementation
  // once each rank owns only one coarse block.
  // ==================================================================
  void coarse_dot_slot(int lev, const LatticeComplex<T>* a,
                       const LatticeComplex<T>* b, int slot) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    coarse_dot_dest(lev, a, b, &dv[slot]);
    if (!mg_multi) return;

    // coarse_dot_dest() is asynchronous and writes only the local scalar.
    // Complete that stream work, reduce real/imag together (MPI has no
    // portable complex<T> datatype here), and publish the global value back
    // to device_vals. The next consumer is ordered on this same stream.
    checkCudaErrors(cudaMemcpyAsync(&host_vals[slot], &dv[slot],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost,
        set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    const std::complex<T> reduced = mpi_reduce_complex<T>(
        std::complex<T>(host_vals[slot].real(), host_vals[slot].imag()),
        n_mpi_pair_coarse_dot_slot);
    host_vals[slot] = LatticeComplex<T>(reduced.real(), reduced.imag());
    checkCudaErrors(cudaMemcpyAsync(&dv[slot], &host_vals[slot],
        sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice,
        set_ptr->stream));
#if !defined(QCU_MPI_SKIP_REDUCTION_BARRIERS)
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
#endif
    // Keep the default wait for the A100 pair-fusion profile. The explicit
    // no-wait diagnostic mode relies on same-stream ordering instead.
  }

  void coarse_dot_slot_pair(int lev,
                            const LatticeComplex<T>* left0,
                            const LatticeComplex<T>* right0,
                            const LatticeComplex<T>* left1,
                            const LatticeComplex<T>* right1,
                            int slot0, int slot1) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    coarse_dot_dest(lev, left0, right0, &dv[slot0]);
    coarse_dot_dest(lev, left1, right1, &dv[slot1]);
    if (!mg_multi) return;

    checkCudaErrors(cudaMemcpyAsync(
        &host_vals[slot0], &dv[slot0], sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost, set_ptr->stream));
    checkCudaErrors(cudaMemcpyAsync(
        &host_vals[slot1], &dv[slot1], sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost, set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

    std::complex<T> result0(
        host_vals[slot0].real(), host_vals[slot0].imag());
    std::complex<T> result1(
        host_vals[slot1].real(), host_vals[slot1].imag());
    mpi_reduce_complex_pair<T>(result0, result1, result0, result1);
    host_vals[slot0] = LatticeComplex<T>(result0.real(), result0.imag());
    host_vals[slot1] = LatticeComplex<T>(result1.real(), result1.imag());
    // Both scalar consumers in the coarse iteration are on this same stream.
    checkCudaErrors(cudaMemcpyAsync(
        &dv[slot0], &host_vals[slot0], sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, set_ptr->stream));
    checkCudaErrors(cudaMemcpyAsync(
        &dv[slot1], &host_vals[slot1], sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, set_ptr->stream));
  }

  // dev84: same dot with an EXPLICIT destination — used to write results into
  // zero-copy mapped host memory (bypasses cudaMemcpyAsync D2H entirely; on
  // this WSL2 box each D2H memcpyAsync enqueue costs ~40 ms!).
  void coarse_dot_dest(int lev, const LatticeComplex<T>* a,
                       const LatticeComplex<T>* b, LatticeComplex<T>* dest) {
    cudaStream_t S = set_ptr->stream;
    const int n = (int)levels[lev].vec_sz;
    // dev84: SINGLE-BLOCK dot for everything below ~1M elements.  On this box
    // each kernel execution costs ~300 µs GPU-side regardless of work, so the
    // 2-kernel multi-block path (partials + reduce) always loses to one
    // 1-block grid-stride kernel (~125 µs of memory traffic at n=294912).
    if (n >= 1048576) {
      int nblk = (n + 255) / 256; if (nblk > 256) nblk = 256;
      coarse_dot_kernel_multi<T, 256><<<nblk, 256, 0, S>>>(
          a, b, n, static_cast<LatticeComplex<T>*>(coarse_partials));
      coarse_dot_reduce_kernel<T, 256><<<1, 256, 0, S>>>(
          static_cast<const LatticeComplex<T>*>(coarse_partials), nblk, dest);
    } else {
      coarse_dot_kernel<T, 256><<<1, 256, 0, S>>>(a, b, n, dest);
    }
  }

  // Host-visible ||r|| at a coarse level: ONE dot + ONE D2H + ONE sync.
  // Used by the block-checked coarse solve loop (every check_every iters).
  T coarse_resid_norm(int lev) {
    auto &st = levels[lev];
    cudaStream_t S = set_ptr->stream;
    auto k0=std::chrono::high_resolution_clock::now();
    coarse_dot_dest(lev, static_cast<const LatticeComplex<T>*>(st.r),
                    static_cast<const LatticeComplex<T>*>(st.r),
                    static_cast<LatticeComplex<T>*>(check_dev));
    auto k1=std::chrono::high_resolution_clock::now();
    checkCudaErrors(cudaStreamSynchronize(S));
    auto k2=std::chrono::high_resolution_clock::now();
    prof_ck_kernel_ms += std::chrono::duration<double,std::milli>(k1-k0).count();
    prof_ck_sync_ms += std::chrono::duration<double,std::milli>(k2-k1).count();
    T g = check_host[0].real();
    // The coarse vector is rank-local in a distributed hierarchy.  The
    // segment-check norm must therefore use the same global reduction as the
    // BiCGStab scalar products; otherwise a rank with a small local residual
    // can terminate the coarse solve while the global error is still large.
    g = mpi_reduce_real(g);
    return sqrt(g < (T)0 ? (T)0 : g);
  }


  // ==================================================================
  // BiStabCG iteration — EXACT sync pattern of BistabCg::_run()
  //
  // Convergence residual (||r||²) is written to host_vals[_norm2_tmp_]
  // during step 3.5 (before dslash). The caller checks it after the
  // iteration to decide convergence. This is intentionally lagged by
  // one iteration, matching the reference BiStabCG behavior.
  //
  // FIX: Full stream sync at end of iteration to ensure all device_vals
  // updates are visible before the next iteration reads them.
  // ==================================================================
  /**
   * @brief Single-stream, overhead-light BiStabCG iteration for COARSE levels.
   *
   * Coarse vectors are tiny (a few thousand complex elements), so the 5-stream
   * parallel dot architecture used at the fine level is pure overhead: it
   * performs ~4 cublasDot + 4 memcpy + ~10 stream syncs per iteration, which
   * dominated the coarse solve (profiling: dots = 416 ms, vector kernels =
   * ~445 ms of a 2 s solve).  This version:
   *   - uses a single stream (serialised kernels — tiny anyway),
   *   - computes every dot with the single-block reduction kernel writing
   *     directly into device_vals (no cublas, no per-dot memcpy),
   *   - mirrors the convergence norm to host only ONCE per iteration.
   * Semantics match the standard BiStabCG exactly (r_tilde, p/v/s/t, scalars).
   *
   * dev84: with_norm=false skips step 10 entirely (no ||r||² dot, no D2H, no
   * sync) — the caller then checks the residual every `check_every` iterations
   * via coarse_resid_norm() instead of every iteration.  On 16x32x32x48 the
   * coarse solve is ~100 iterations × ~1.3 ms of pure host-sync latency; block
   * checking removes ≥7/8 of that sync cost while keeping the breakdown guard.
   */
  void bistabcg_iter_coarse(int lev, bool with_norm = true) {
    auto &st=levels[lev]; cudaStream_t S=set_ptr->stream;
    LatticeComplex<T> *dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    dim3 gv=site_grid(lev), bv=dim3(runtime_block_size());
    const LatticeComplex<T>* rt = static_cast<const LatticeComplex<T>*>(st.r_tilde);
    const LatticeComplex<T>* r  = static_cast<const LatticeComplex<T>*>(st.r);
    auto tc0=std::chrono::high_resolution_clock::now();
    // 2026-08-15 dev76: multi-block dot for large coarse vectors
    // (single-block serial reduction dominated the coarse solve on
    //  16x16x16x32 lv1 = 196608 elements).
    // dev84: shared by coarse_resid_norm() via coarse_dot_slot().
    auto cdot = [&](const LatticeComplex<T>* a, const LatticeComplex<T>* b,
                    int slot) { coarse_dot_slot(lev, a, b, slot); };

    // 1. rho = <r_tilde, r>; with the block-Jacobi preconditioner the
    //    left-preconditioned residual z = M^-1 r enters instead of r.
    const bool jacobi = coarse_jacobi_enabled() && sit_inv[lev - 1] != nullptr;
    void *p_source = st.r;
    if (jacobi) {
      const int jtotal = static_cast<int>(st.dof) * st.vol;
      const int jblocks = (jtotal + runtime_block_size() - 1) / runtime_block_size();
      mg_coarse_block_solve<T><<<jblocks, runtime_block_size(), 0, S>>>(
          coarse_z[lev - 1], st.r, sit_inv[lev - 1], st.dof, st.vol);
      p_source = coarse_z[lev - 1];
      cdot(rt, static_cast<const LatticeComplex<T> *>(p_source), _rho_);
    } else {
      cdot(rt, r, _rho_);
    }
    // 2. beta = (rho/rho_prev)*(alpha/omega);  rho_prev = rho
    //    dev84: GUARDED variants — post-convergence ρ→0 breakdown clamped to
    //    β=0 instead of 0/0 NaN (fixed-step sync-free loop never checks host).
    //    dev84 kernel-count diet: β+ρ_prev fused into one launch.
    mg_give_1beta_rp<T><<<1,1,0,S>>>(dv);
    // 3. p = r + beta*(p - omega*v)
    mg_give_p_dof<T><<<gv,bv,0,S>>>(st.p, p_source, st.v, dv, st.dof, st.vol);
    // 4. v = A_c·p
    coarse_dslash_op(st.v, st.p, lev);
    // 5. alpha = rho / <r_tilde, v>
    cdot(rt, static_cast<const LatticeComplex<T>*>(st.v), _tmp0_);
    mg_give_1alpha<T><<<1,1,0,S>>>(dv);
    // 6. s = r - alpha*v
    mg_give_s_dof<T><<<gv,bv,0,S>>>(st.s, st.r, st.v, dv, st.dof, st.vol);
    // 7. t = A_c·s
    coarse_dslash_op(st.t, st.s, lev);
    // 8. omega = <t,s>/<t,t>
    coarse_dot_slot_pair(
        lev, static_cast<const LatticeComplex<T>*>(st.t),
        static_cast<const LatticeComplex<T>*>(st.s),
        static_cast<const LatticeComplex<T>*>(st.t),
        static_cast<const LatticeComplex<T>*>(st.t), _tmp0_, _tmp1_);
    mg_give_1omega<T><<<1,1,0,S>>>(dv);
    // 9. r = s - omega*t;  x = x + alpha*p + omega*s
    //    dev84 kernel-count diet: both elementwise updates fused (one launch).
    {
      size_t eff = st.vec_sz;   // coarse levels: vec_sz/_LAT_SC_ site groups
      int t4 = (int)(eff / _LAT_SC_);
      const size_t update_count = static_cast<size_t>(t4) * _LAT_SC_;
      mg_give_rx<T><<<(update_count+runtime_block_size()-1)/runtime_block_size(),
                      runtime_block_size(),0,S>>>(
          static_cast<LatticeComplex<T>*>(st.r),
          static_cast<const LatticeComplex<T>*>(st.s),
          static_cast<const LatticeComplex<T>*>(st.t),
          static_cast<LatticeComplex<T>*>(st.x),
          static_cast<const LatticeComplex<T>*>(st.p), dv, t4);
    }
    // 10. convergence norm ||r||² -> host (once per iteration, or never when
    //     with_norm=false — the caller block-checks via coarse_resid_norm())
    if (with_norm) {
      cdot(static_cast<const LatticeComplex<T>*>(st.r),
           static_cast<const LatticeComplex<T>*>(st.r), _norm2_tmp_);
      checkCudaErrors(cudaMemcpyAsync(&host_vals[_norm2_tmp_], &dv[_norm2_tmp_],
          sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, S));
      checkCudaErrors(cudaStreamSynchronize(S));
    }
    // NOTE: the per-iteration cost here is dominated by the host sync above
    // (~170 us) plus the ~14 tiny kernel launches — NOT by the wide dslash
    // (prof_coarse_dslash_ms stays < 1 ms across the whole solve).
    auto tc1=std::chrono::high_resolution_clock::now();
    prof_coarse_vec_ms += std::chrono::duration<double,std::milli>(tc1-tc0).count();
  }

  // One fixed-step MR smoothing update on a coarse level.  The caller has
  // already initialized st.r = st.rhs - A_c st.x (or st.r = st.rhs for a
  // cold solve).  Unlike BiStabCG this needs no Krylov shadow/search state,
  // which makes it suitable for both pre- and post-smoothing.
  void mr_iter_coarse(int lev) {
    auto &st = levels[lev];
    cudaStream_t S = set_ptr->stream;
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    coarse_dslash_op(st.v, st.r, lev);  // Ar
    coarse_dot_slot_pair(
        lev, static_cast<const LatticeComplex<T> *>(st.v),
        static_cast<const LatticeComplex<T> *>(st.r),
        static_cast<const LatticeComplex<T> *>(st.v),
        static_cast<const LatticeComplex<T> *>(st.v), _tmp0_, _tmp1_);
    mg_mr_give_alpha<T><<<1, 1, 0, S>>>(dv);
    mg_mr_update_xr<T><<<site_grid(lev), runtime_block_size(), 0, S>>>(
        static_cast<LatticeComplex<T> *>(st.x),
        static_cast<LatticeComplex<T> *>(st.r),
        static_cast<const LatticeComplex<T> *>(st.v), dv,
        static_cast<int>(st.vec_sz));
    ++prof_n_mr_iters;
  }

  // ALGORITHM-NOTE (coarse smoothing): unified fixed-step smoother dispatch
  // on the coarse level operator (`coarse_dslash_op`).  Order of preference:
  // Chebyshev (bit 4, needs host conservative spectral bounds), else MR
  // (bit 2, QUDA inv_mr-style alpha=<Ar,r>/<Ar,Ar>), else the historical
  // fixed-step CG (device-resident guarded scalars).  All are fixed-step
  // (no inner tolerance check / host sync); MR is the production smoother and
  // is safe for the non-Hermitian coarse Schur operator, while CG is only
  // kept as the old default.  Do not introduce a convergence check here:
  // the preconditioner must be linear/deterministic for FGMRES, and a
  // data-dependent early exit turns M^-1 into a nonlinear map.
  void coarse_smoother_run(int lev, int n_iter) {
    if (use_chebyshev_smoother) {
      chebyshev_smooth_coarse(lev, n_iter);
    } else if (use_mr_smoother) {
      for (int i = 0; i < n_iter; ++i) mr_iter_coarse(lev);
    } else {
      coarse_graph_run(lev, n_iter);
    }
  }

  // Main-stream fine-level dot helpers for the multi-rank fast iteration.
  // They reuse the single-rank reduction kernels (fine_dot_complete /
  // fine_dot_pair_complete) and perform one global MPI_Allreduce per scalar
  // or pair, with all launches ordered on set_ptr->stream.
  void fine_dot_mpi_main(void *left, void *right, int vals_idx) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    cudaStream_t S = set_ptr->stream;
    fine_dot_complete(left, right, &dv[vals_idx]);
    checkCudaErrors(cudaMemcpyAsync(
        &host_vals[_send_tmp_], &dv[vals_idx],
        sizeof(LatticeComplex<T>), cudaMemcpyDeviceToHost, S));
    checkCudaErrors(cudaStreamSynchronize(S));
    checkMpiErrors(_MPI_Allreduce<T>(
        &host_vals[_send_tmp_], &host_vals[vals_idx], _REAL_IMAG_, MPI_SUM,
        MPI_COMM_WORLD));
    checkCudaErrors(cudaMemcpyAsync(
        &dv[vals_idx], &host_vals[vals_idx], sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, S));
  }

  void fine_dot_pair_mpi_main(void *left, void *right0, void *right1,
                              int vals_idx0, int vals_idx1) {
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    cudaStream_t S = set_ptr->stream;
    fine_dot_pair_complete(left, right0, right1, vals_idx0, vals_idx1);
    LatticeComplex<T> send[2], recv[2];
    checkCudaErrors(cudaMemcpyAsync(
        &send[0], &dv[vals_idx0], sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost, S));
    checkCudaErrors(cudaMemcpyAsync(
        &send[1], &dv[vals_idx1], sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost, S));
    checkCudaErrors(cudaStreamSynchronize(S));
    checkMpiErrors(_MPI_Allreduce<T>(send, recv, 4, MPI_SUM, MPI_COMM_WORLD));
    host_vals[vals_idx0] = recv[0];
    host_vals[vals_idx1] = recv[1];
    checkCudaErrors(cudaMemcpyAsync(
        &dv[vals_idx0], &host_vals[vals_idx0], sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(
        &dv[vals_idx1], &host_vals[vals_idx1], sizeof(LatticeComplex<T>),
        cudaMemcpyHostToDevice, S));
  }

  // Multi-rank counterpart of bistabcg_iter_fine_fast: every kernel/dot is
  // ordered on the main stream and each dot/scalar pair performs a single
  // blocking host sync + MPI_Allreduce (instead of the legacy 5-stream loop
  // with ~10 stream drains per iteration).  Stopping checks use the same
  // host_vals[_norm2_tmp_] mirror and host_sync cadence as the reference loop.
  void bistabcg_iter_fine_fast_mpi(bool host_sync=true) {
    auto &st=levels[0]; cudaStream_t S=set_ptr->stream;
    LatticeComplex<T>* dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    dim3 gv=set_ptr->gridDim, bv=set_ptr->blockDim;
    const int n=(int)st.vec_sz;
    wilson_dslash.skip_final_sync_ = true;
    fine_dot_mpi_main(st.r_tilde, st.r, _rho_);
    mg_fine_give_1beta_rp<T><<<1,1,0,S>>>(dv);
    bistabcg_give_p<T><<<gv,bv,0,S>>>(st.p, st.r, st.v, dv);
    if (host_sync) fine_dot_mpi_main(st.r, st.r, _norm2_tmp_);
    fine_dslash_op(st.v, st.p);
    fine_dot_mpi_main(st.r_tilde, st.v, _tmp0_);
    mg_fine_give_1alpha<T><<<1,1,0,S>>>(dv);
    bistabcg_give_s<T><<<gv,bv,0,S>>>(st.s, st.r, st.v, dv);
    fine_dslash_op(st.t, st.s);
    fine_dot_pair_mpi_main(st.t, st.s, st.t, _tmp0_, _tmp1_);
    mg_fine_give_1omega<T><<<1,1,0,S>>>(dv);
    {
      int n4=(int)(n/_LAT_SC_);
      const size_t update_count = static_cast<size_t>(n4) * _LAT_SC_;
      const dim3 update_grid(
          (update_count + runtime_block_size() - 1) / runtime_block_size());
      mg_give_rx<T><<<update_grid,bv,0,S>>>(
          static_cast<LatticeComplex<T>*>(st.r),
          static_cast<const LatticeComplex<T>*>(st.s),
          static_cast<const LatticeComplex<T>*>(st.t),
          static_cast<LatticeComplex<T>*>(st.x),
          static_cast<const LatticeComplex<T>*>(st.p), dv, n4);
    }
    if(host_sync)
      checkCudaErrors(cudaStreamSynchronize(S));
  }

  void bistabcg_iter(int lev, bool host_sync=true) {
    // Coarse levels use the single-stream overhead-light path.
    if (lev >= 1) { bistabcg_iter_coarse(lev); return; }
    // Single-rank fine level: use the sync-light single-stream path
    // (cublasDot directly into device_vals on the main stream, ONE sync per
    // iteration instead of ~20).  Multi-rank fine levels use the matching
    // main-stream fast iteration when not in full-site mode.
    if (set_ptr->host_params[_GRID_X_] == 1 &&
        set_ptr->host_params[_GRID_Y_] == 1 &&
        set_ptr->host_params[_GRID_Z_] == 1 &&
        set_ptr->host_params[_GRID_T_] == 1 &&
        !_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_) {
      bistabcg_iter_fine_fast(host_sync);
      return;
    }
    if (mg_multi && lev == 0 && !levels[0].is_fullsite) {
      bistabcg_iter_fine_fast_mpi(host_sync);
      return;
    }
    auto &st=levels[lev];
    bool fine=(lev==0); cudaStream_t S=set_ptr->stream;
    // fullsite: level 0 solved on FULL-site vectors (support_parity=False style).
    // In this mode the vectors have size 2*lat_4dim_SC and _lat_4dim_ must be
    // patched (by the caller) to the full-site volume 2*st.vol.
    bool fullsite=(fine && st.is_fullsite);
    dim3 gv,bv;
    // Grid dimension: number of SITES (vol), not total elements (vec_sz = dof*vol).
    // Each thread processes one site × all DOF components.
    // Using vec_sz would launch vol*dof threads, causing OOB writes.
    if(fine && !fullsite){gv=set_ptr->gridDim;bv=set_ptr->blockDim;}
    else{
      // Number of threads = (effective vec_sz)/_LAT_SC_ so that the kernels
      // (which process _LAT_SC_ elements per thread) cover the ENTIRE vector.
      // The full-site level 0 has 2*st.vec_sz elements; coarse levels may have
      // E != 12 (e.g. dof_list=[12,24,...]) so their vec_sz/12 is used.
      size_t eff = fullsite ? 2*st.vec_sz : st.vec_sz;
      int t=(int)(eff / _LAT_SC_);
      gv=dim3((t+runtime_block_size()-1)/runtime_block_size());bv=dim3(runtime_block_size());
    }

    // Step 1: ρ = (r_tilde, r)           [stream _a_]
    auto tp0=std::chrono::high_resolution_clock::now();
    if(fine){
      if(fullsite) dot_full_mpi(st.r_tilde,st.r,_rho_,_a_);
      else         dot_mpi(st.r_tilde,st.r,_rho_,_a_);
    }
    else dot_coarse(st.r_tilde,st.r,lev,_rho_,_a_);
    auto tp1=std::chrono::high_resolution_clock::now();
    double dt_dot1=std::chrono::duration<double,std::micro>(tp1-tp0).count();

    // Step 2: β=(ρ/ρ_prev)*(α/ω); rho_prev is updated on the scalar stream.
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    if (fine) {
      // The generic scalar kernels form 0/0 after an exact Krylov
      // convergence (or after a coarse correction breakdown).  The guarded
      // update keeps beta and rho_prev finite without adding a host round
      // trip while preserving ordinary small, nonzero coefficients.
      mg_fine_give_1beta_rp<T><<<1,1,0,set_ptr->streams[_a_]>>>(
          static_cast<LatticeComplex<T> *>(set_ptr->device_vals));
    } else {
      bistabcg_give_1beta<T><<<1,1,0,set_ptr->streams[_a_]>>>(
          set_ptr->device_vals);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      bistabcg_give_1rho_prev<T><<<1,1,0,set_ptr->streams[_b_]>>>(
          set_ptr->device_vals);
    }

    // Step 3: p = r + β·(p−ω·v)          [_a_]
    bistabcg_give_p<T><<<gv,bv,0,set_ptr->streams[_a_]>>>(st.p,st.r,st.v,set_ptr->device_vals);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));

    // Step 3.5: convergence check — ||r||² → host_vals[_norm2_tmp_]  [_c_]
    // Placed here (before dslash) matching the reference BiStabCG exactly.
    if(fine){ if(fullsite) dot_full_mpi(st.r,st.r,_norm2_tmp_,_c_);
              else         dot_mpi(st.r,st.r,_norm2_tmp_,_c_); }
    else     dot_coarse(st.r,st.r,lev,_norm2_tmp_,_c_);

    // Step 4: v = A·p                      [main stream]
    checkCudaErrors(cudaStreamSynchronize(S));
    if(fine){ if(fullsite) fine_full_dslash_op(st.v,st.p); else fine_dslash_op(st.v,st.p); }
    else     coarse_dslash_op(st.v,st.p,lev);
    checkCudaErrors(cudaStreamSynchronize(S));

    // Step 5: τ₀=(r_tilde,v); α=ρ/τ₀     [_d_]
    if(fine){ if(fullsite) dot_full_mpi(st.r_tilde,st.v,_tmp0_,_d_);
              else         dot_mpi(st.r_tilde,st.v,_tmp0_,_d_); }
    else     dot_coarse(st.r_tilde,st.v,lev,_tmp0_,_d_);
    if (fine)
      mg_fine_give_1alpha<T><<<1,1,0,set_ptr->streams[_d_]>>>(
          static_cast<LatticeComplex<T> *>(set_ptr->device_vals));
    else
      bistabcg_give_1alpha<T><<<1,1,0,set_ptr->streams[_d_]>>>(set_ptr->device_vals);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));

    // Step 6: s = r − α·v                  [_a_]
    bistabcg_give_s<T><<<gv,bv,0,set_ptr->streams[_a_]>>>(st.s,st.r,st.v,set_ptr->device_vals);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));

    // Step 7: t = A·s                      [main stream]
    checkCudaErrors(cudaStreamSynchronize(S));
    if(fine){ if(fullsite) fine_full_dslash_op(st.t,st.s); else fine_dslash_op(st.t,st.s); }
    else     coarse_dslash_op(st.t,st.s,lev);
    checkCudaErrors(cudaStreamSynchronize(S));

    // Step 8: τ₀=(t,s); τ₁=(t,t)          [_c_],[_d_]
#if defined(QCU_MPI_DUAL_DOT_BASELINE)
    if(fine){ if(fullsite){dot_full_mpi(st.t,st.s,_tmp0_,_c_);dot_full_mpi(st.t,st.t,_tmp1_,_d_);}
              else        {dot_mpi(st.t,st.s,_tmp0_,_c_);dot_mpi(st.t,st.t,_tmp1_,_d_);} }
    else    {dot_coarse(st.t,st.s,lev,_tmp0_,_c_);dot_coarse(st.t,st.t,lev,_tmp1_,_d_);}
#else
    const int pair_n = fullsite
        ? 2 * static_cast<int>(set_ptr->lat_4dim_SC)
        : static_cast<int>(set_ptr->lat_4dim_SC);
    dot_mpi_pair(st.t, st.s, st.t, pair_n, _tmp0_, _tmp1_, _c_, _d_);
#endif

    // Step 9: ω = τ₀/τ₁                   [_d_]
    if (fine)
      mg_fine_give_1omega<T><<<1,1,0,set_ptr->streams[_d_]>>>(
          static_cast<LatticeComplex<T> *>(set_ptr->device_vals));
    else
      bistabcg_give_1omega<T><<<1,1,0,set_ptr->streams[_d_]>>>(set_ptr->device_vals);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));

    // Step 10: r=s−ω·t [_a_];  x=x+α·p+ω·s [_b_]
    bistabcg_give_r<T><<<gv,bv,0,set_ptr->streams[_a_]>>>(st.r,st.s,st.t,set_ptr->device_vals);
    bistabcg_give_x_o<T><<<gv,bv,0,set_ptr->streams[_b_]>>>(st.x,st.p,st.s,set_ptr->device_vals);

    // Full 5-stream sync at bottom of iteration — REQUIRED for deterministic
    // convergence.  Reducing to only _a_/_c_ kept a race (iteration count
    // 70, 70, 78 across runs vs a stable 63-68 with the full sync).
    checkCudaErrors(cudaStreamSynchronize(S));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));
  }

  // ==================================================================
  // Single-rank, single-stream, sync-light BiStabCG iteration (level 0).
  //
  // WHY (2026-08-02): the reference 5-stream iteration (bistabcg_iter)
  // costs ~6 ms/iter on this WSL2/V100 box because every dot performs
  //   cublasDot -> D2H memcpy -> MPI_Barrier -> cudaStreamSynchronize
  //   (~170 us each) -> MPI_Allreduce -> H2D memcpy,
  // and there are ~20 such syncs per iteration.  For a 1x1x1x1 process
  // grid MPI_Allreduce is the identity, so we write each dot straight into
  // device_vals on the MAIN stream (cublasH is bound to set_ptr->stream).
  // In-stream ordering makes every consumer kernel see the result; we sync
  // ONCE at the end so host_vals[_norm2_tmp_] holds the convergence
  // residual.  Mathematically identical to bistabcg_iter, ~20x fewer syncs.
  //
  // This is only valid for single-rank runs (no MPI reduction needed).
  // ==================================================================
  void ensure_fine_dot_pair_blocks() {
    if (fine_dot_pair_blocks == 0) {
      int device_index = 0;
      int sm_count = 0;
      int active_blocks_per_sm = 0;
      checkCudaErrors(cudaGetDevice(&device_index));
      checkCudaErrors(cudaDeviceGetAttribute(
          &sm_count, cudaDevAttrMultiProcessorCount, device_index));
      checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks_per_sm, bistabcg_dot_pair_complete<T, 256>, 256, 0));
      int block_cap = sm_count * active_blocks_per_sm;
      if (block_cap > 1024) block_cap = 1024;
      if (block_cap < 1) block_cap = 1;
      fine_dot_pair_blocks = static_cast<int>(
          (levels[0].vec_sz + 256 * 8 - 1) / (256 * 8));
      if (fine_dot_pair_blocks > block_cap)
        fine_dot_pair_blocks = block_cap;
      if (fine_dot_pair_blocks < 1) fine_dot_pair_blocks = 1;
    }
  }

  void fine_dot_complete(void *left, void *right,
                         LatticeComplex<T> *result) {
    ensure_fine_dot_pair_blocks();
    checkCudaErrors(cudaMemsetAsync(
        fine_dot_pair_counter, 0, sizeof(unsigned int), set_ptr->stream));
    bistabcg_dot_complete<T, 256>
        <<<fine_dot_pair_blocks, 256, 0, set_ptr->stream>>>(
            static_cast<const LatticeComplex<T> *>(left),
            static_cast<const LatticeComplex<T> *>(right),
            static_cast<int>(levels[0].vec_sz), fine_dot_pair_blocks,
            static_cast<LatticeComplex<T> *>(fine_dot_pair_partials), result,
            fine_dot_pair_counter);
    ++fine_dot_single_checks;
  }

  void fine_dot_pair_complete(void *left, void *right0, void *right1,
                              int vals_idx0, int vals_idx1) {
    ensure_fine_dot_pair_blocks();
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    checkCudaErrors(cudaMemsetAsync(
        fine_dot_pair_counter, 0, sizeof(unsigned int), set_ptr->stream));
    bistabcg_dot_pair_complete<T, 256>
        <<<fine_dot_pair_blocks, 256, 0, set_ptr->stream>>>(
            static_cast<const LatticeComplex<T> *>(left),
            static_cast<const LatticeComplex<T> *>(right0),
            static_cast<const LatticeComplex<T> *>(right1),
            static_cast<int>(levels[0].vec_sz), fine_dot_pair_blocks,
            static_cast<LatticeComplex<T> *>(fine_dot_pair_partials),
            &dv[vals_idx0], &dv[vals_idx1], fine_dot_pair_counter);
    ++fine_dot_pair_checks;
  }

  void bistabcg_iter_fine_fast(bool host_sync=true) {
    auto &st=levels[0]; cudaStream_t S=set_ptr->stream;
    LatticeComplex<T>* dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    dim3 gv=set_ptr->gridDim, bv=set_ptr->blockDim;
    const int n=(int)st.vec_sz;  // = lat_4dim_SC elements (odd-site vector)
    // The dslash outputs (st.v / st.t) are consumed by the NEXT kernel on the
    // same main stream, so run_mpi's final sync is redundant — save ~340 us/iter.
    wilson_dslash.skip_final_sync_ = true;
    // 1. rho = <r_tilde, r>                       (on-device, no host round-trip)
    fine_dot_complete(st.r_tilde, st.r, &dv[_rho_]);
    // 2. beta = (rho/rho_prev)*(alpha/omega); rho_prev = rho
    // Use a finite-value guard for the fine-level scalar path.  A fine-level
    // RHS can be an exact (or nearly exact) eigenvector, so a check-stride
    // iteration may enter with rho=0 before the host observes convergence.
    // The unguarded generic kernels would then form 0/0 and poison the next
    // dslash.  The fine-specific guard only treats an absolute zero-neighbourhood
    // as breakdown, preserving the normal BiCGStab coefficients.
    mg_fine_give_1beta_rp<T><<<1,1,0,S>>>(dv);
    // 3. p = r + beta*(p - omega*v)
    bistabcg_give_p<T><<<gv,bv,0,S>>>(st.p, st.r, st.v, dv);
    // 3.5 convergence residual ||r||^2 -> ZERO-COPY mapped page only at a
    //     check point.  Non-check iterations never consume this value, so
    //     skipping the dot removes one full-vector reduction from 3/4 of the
    //     fine iterations while preserving the observed stopping semantics.
    if (host_sync) {
      fine_dot_complete(
          st.r, st.r, static_cast<LatticeComplex<T> *>(check_dev) + 1);
    }
    // 4. v = S·p
    fine_dslash_op(st.v, st.p);
    // 5. alpha = rho / <r_tilde, v>
    fine_dot_complete(st.r_tilde, st.v, &dv[_tmp0_]);
    mg_fine_give_1alpha<T><<<1,1,0,S>>>(dv);
    // 6. s = r - alpha*v
    bistabcg_give_s<T><<<gv,bv,0,S>>>(st.s, st.r, st.v, dv);
    // 7. t = S·s
    fine_dslash_op(st.t, st.s);
    // 8. omega = <t,s> / <t,t>
    fine_dot_pair_complete(st.t, st.s, st.t, _tmp0_, _tmp1_);
    mg_fine_give_1omega<T><<<1,1,0,S>>>(dv);
    // 9. r = s - omega*t ;  x = x + alpha*p + omega*s
    //    dev84 kernel-count diet: fuse the two element-wise updates into one launch (mg_give_rx)
    {
      int n4=(int)(n/_LAT_SC_);
      const size_t update_count = static_cast<size_t>(n4) * _LAT_SC_;
      const dim3 update_grid(
          (update_count + runtime_block_size() - 1) / runtime_block_size());
      mg_give_rx<T><<<update_grid,bv,0,S>>>(
          static_cast<LatticeComplex<T>*>(st.r),
          static_cast<const LatticeComplex<T>*>(st.s),
          static_cast<const LatticeComplex<T>*>(st.t),
          static_cast<LatticeComplex<T>*>(st.x),
          static_cast<const LatticeComplex<T>*>(st.p), dv, n4);
    }
    // 10. single sync so check_host[1] (mapped) is valid for the caller
    // dev87 SYNC-DIET: non-checkpoint iterations skip the trailing sync (caller reads uniformly at checkpoints)
    if(host_sync)
      checkCudaErrors(cudaStreamSynchronize(S));
  }

  // ==================================================================
  // Parity helper: b__o = b_o + κ · H_oe · D_ee^{-1} · b_e
  // (Schur complement RHS for the even-odd preconditioned system)
  // ==================================================================
  void setup_b__o() {
    clover_dslash_ee_inv.give(b_e, set_ptr->device_vec2);
    wilson_dslash.run_oe(set_ptr->device_vec0,set_ptr->device_vec2,gauge);
    bistabcg_give_b__o<T><<<set_ptr->gridDim,set_ptr->blockDim,0,set_ptr->stream>>>(
        b__o,b_o,set_ptr->device_vec0,kappa_val,set_ptr->device_vals);
  }

  // ==================================================================
  // Parity helper: x_e = D_ee^{-1} · (b_e + κ · H_eo · x_o)
  //
  // Reconstructs the even-site solution from the odd-site solution
  // using the even-odd Schur complement relationship.
  // Writes result to fermion_out_eo (the even part of the output buffer).
  // ==================================================================
  void recover_x_e() {
    CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC*_REAL_IMAG_,
        (T*)b_e,1,(T*)set_ptr->device_vec0,1));
    wilson_dslash.run_eo(set_ptr->device_vec1,x_o,gauge);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    LatticeComplex<T> kap(kappa_val,0.0);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC,&kap,
        set_ptr->device_vec1,1,set_ptr->device_vec0,1));
    clover_dslash_ee_inv.give(set_ptr->device_vec0);
    CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC*_REAL_IMAG_,
        (T*)set_ptr->device_vec0,1,(T*)fermion_out_eo,1));
  }

  // ==================================================================
  // Full-site residual computation for V-cycle correction.
  //
  // Computes the FULL (non-preconditioned) residual r_full = b - D*x
  // where D is the full Clover-Wilson Dirac operator:
  //   D = [D_ee        , -κ·H_eo]
  //       [-κ·H_oe     ,  D_oo   ]
  //
  // Steps:
  //   1. Reconstruct x_e = D_ee^{-1} · (b_e + κ · H_eo · x_o)
  //      By construction, this makes r_e = 0 always.
  //   2. Compute r_o_full = b_o + κ · H_oe · x_e - D_oo · x_o
  //      This is the odd-site full residual (in parity-split layout).
  //   3. Convert r_o_full from parity-split odd to full-site odd t-slices,
  //      leaving even t-slices as zero.
  //
  // Output: r_full — full-site residual [sc, X, Y, Z, Lt_full]
  //         with r_even_sites = 0, r_odd_sites = r_o_full.
  // ==================================================================
  void compute_full_residual() {
    ensure_r_full_workspace();
    cudaStream_t S=set_ptr->stream;
    dim3 gf=set_ptr->gridDim, bf=set_ptr->blockDim;

    // Step 1: Reconstruct x_e into vec0
    //   vec0 = b_e + κ · H_eo · x_o → D_ee^{-1} → x_e
    checkCudaErrors(cudaStreamSynchronize(S));
    CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC*_REAL_IMAG_,
        (T*)b_e,1,(T*)set_ptr->device_vec0,1));
    wilson_dslash.run_eo(set_ptr->device_vec1,x_o,gauge);
    checkCudaErrors(cudaStreamSynchronize(S));
    LatticeComplex<T> kap(kappa_val,0.0);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC,&kap,
        set_ptr->device_vec1,1,set_ptr->device_vec0,1));
    clover_dslash_ee_inv.give(set_ptr->device_vec0);
    checkCudaErrors(cudaStreamSynchronize(S));
    // device_vec0 now holds x_e (parity-split even layout)

    // Step 2: Compute r_o_full = b_o + κ · H_oe · x_e - D_oo · x_o
    //   vec1 = D_oo · x_o
    clover_dslash_oo.give(x_o, set_ptr->device_vec1); // vec1 = D_oo · x_o
    checkCudaErrors(cudaStreamSynchronize(S));

    //   vec2 = H_oe · x_e (result on odd sites)
    wilson_dslash.run_oe(set_ptr->device_vec2, set_ptr->device_vec0, gauge);
    checkCudaErrors(cudaStreamSynchronize(S));

    //   vec1 = D_oo·x_o - κ·H_oe·x_e = vec1 - κ · vec2
    LatticeComplex<T> neg_kap(-kappa_val,0.0);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC,
        &neg_kap,set_ptr->device_vec2,1,set_ptr->device_vec1,1));
    checkCudaErrors(cudaStreamSynchronize(S));

    //   vec2 = b_o - vec1 = b_o - D_oo·x_o + κ·H_oe·x_e = r_o_full
    //   (vec2 now holds r_o_full in parity-split odd layout)
    bistabcg_give_diff2<T><<<gf,bf,0,S>>>(b_o,set_ptr->device_vec1,
        set_ptr->device_vec2,set_ptr->device_vals);
    checkCudaErrors(cudaStreamSynchronize(S));

    // Step 3: Convert r_o_full (parity-split odd) → full-site r_full
    //   Zero the full-site buffer first, then fill odd t-slices.
    size_t r_full_size = (size_t)_LAT_SC_ * set_ptr->lat_4dim * 2 * sizeof(LatticeComplex<T>);
    // Note: levels[0].Lt is HALVED (parity-split), so Lt_full = 2 * levels[0].Lt
    // And levels[0].vol = X * Y * Z * Lt_half, so full vol = 2 * levels[0].vol
    checkCudaErrors(cudaMemsetAsync(r_full, 0, r_full_size, S));
    int Lt_full_local = 2 * levels[0].Lt; // un-halved t-dimension
    int total_odd_sites = _LAT_SC_ * levels[0].X * levels[0].Y * levels[0].Z * levels[0].Lt;
    dim3 g_conv((total_odd_sites + runtime_block_size() - 1) / runtime_block_size());
    multigrid_odd_to_full<T><<<g_conv, runtime_block_size(), 0, S>>>(
        r_full, set_ptr->device_vec2,
        _LAT_SC_, levels[0].X, levels[0].Y, levels[0].Z, Lt_full_local);
    checkCudaErrors(cudaStreamSynchronize(S));
    // r_full now has the full-site residual: even sites = 0, odd sites = r_o_full
  }

  // Recompute the full-operator residual from the current x_o and return its
  // norm relative to the full-site right-hand side.  Both the residual norm
  // and compute_full_residual()'s Wilson applications are collective, so every
  // rank must call this helper.
  T compute_full_relative_residual(T full_rhs_norm2,
                                   T &absolute_residual) {
    compute_full_residual();
    const int n = static_cast<int>(2 * levels[0].vec_sz);
    const std::complex<T> residual_dot = fine_dot_host(r_full, r_full, n);
    const T residual_norm2 = residual_dot.real();
    if (!std::isfinite(residual_norm2) || residual_norm2 < (T)0 ||
        !std::isfinite(full_rhs_norm2) || full_rhs_norm2 <= (T)0) {
      absolute_residual = std::numeric_limits<T>::infinity();
      return std::numeric_limits<T>::infinity();
    }
    absolute_residual = std::sqrt(residual_norm2);
    return absolute_residual / std::sqrt(full_rhs_norm2);
  }

  // ==================================================================
  // Extract odd-site correction from full-site prolonged vector.
  //
  // Takes a full-site prolonged correction and converts it to
  // parity-split odd layout for adding to x_o.
  //
  // Input:  full_in — full-site vector [sc, X, Y, Z, Lt_full]
  // Output: odd_out — parity-split odd vector [sc, X, Y, Z, Lt_half]
  // ==================================================================
  void extract_odd_from_full(void *odd_out, void *full_in) {
    cudaStream_t S=set_ptr->stream;
    int Lt_full_local = 2 * levels[0].Lt;
    int total_odd_sites = _LAT_SC_ * levels[0].X * levels[0].Y * levels[0].Z * levels[0].Lt;
    dim3 g_conv((total_odd_sites + runtime_block_size() - 1) / runtime_block_size());
    multigrid_full_to_odd<T><<<g_conv, runtime_block_size(), 0, S>>>(
        odd_out, full_in,
        _LAT_SC_, levels[0].X, levels[0].Y, levels[0].Z, Lt_full_local);
    checkCudaErrors(cudaStreamSynchronize(S));
  }

  // ==================================================================
  // BiStabCG state reset for level 0.
  //
  // After a V-cycle correction, x_o has changed, so all BiStabCG state
  // (p, v, s, t, rho_prev, alpha, omega) must be reinitialized.
  // Without this, the next BiStabCG iteration would use stale values
  // from before the correction, causing convergence degradation.
  // ==================================================================
  void reset_bistabcg_state_l0() {
    cudaStream_t S=set_ptr->stream;
    dim3 gf=set_ptr->gridDim, bf=set_ptr->blockDim;
    LatticeComplex<T> *dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);

    // Zero search direction vectors
    checkCudaErrors(cudaMemsetAsync(p0, 0, set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>), S));
    checkCudaErrors(cudaMemsetAsync(v0, 0, set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>), S));
    checkCudaErrors(cudaMemsetAsync(s0, 0, set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>), S));
    checkCudaErrors(cudaMemsetAsync(t0, 0, set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>), S));

    // Reset scalar state for first iteration
    LatticeComplex<T> one(1,0), z(0,0);
    checkCudaErrors(cudaMemcpyAsync(&dv[_rho_],     &z, sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(&dv[_rho_prev_],&one,sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(&dv[_alpha_],   &one,sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(&dv[_omega_],   &one,sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaStreamSynchronize(S));
  }

  // ==================================================================
  // BiStabCG state reset for coarse levels.
  // ==================================================================
  void reset_bistabcg_state(int lev) {
    auto &st=levels[lev];
    cudaStream_t S=set_ptr->stream;
    LatticeComplex<T> *dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);

    zero_c(st.p, lev); zero_c(st.v, lev);
    zero_c(st.s, lev); zero_c(st.t, lev);

    LatticeComplex<T> one(1,0), z(0,0);
    checkCudaErrors(cudaMemcpyAsync(&dv[_rho_],     &z, sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(&dv[_rho_prev_],&one,sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(&dv[_alpha_],   &one,sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaMemcpyAsync(&dv[_omega_],   &one,sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    checkCudaErrors(cudaStreamSynchronize(S));
  }

  // ==================================================================
  // Params parsing — reads MG configuration from host_params.
  // ==================================================================
  void parse_params() {
    int raw_mode = set_ptr->host_params[_MG_USE_OUTER_MODE_];
    const int known_modes = _MG_MODE_FGMRES_ | _MG_MODE_MR_SMOOTHER_ |
                            _MG_MODE_CHEBYSHEV_ | _MG_MODE_CA_GCR_ |
                            _MG_MODE_CYCLE_MASK_ | _MG_MODE_BICGSTABL_ |
                            _MG_MODE_BICGSTAB_ | _MG_MODE_CG_;
    // Production default (2026-12-09): an untouched zero word means
    // right-preconditioned FGMRES(10) with MR and 20 post-smoothing steps,
    // matching every Python entry.  Requesting the historical plain-BiCGStab
    // outer now requires the explicit deprecated _MG_MODE_BICGSTAB_ bit.
    if (raw_mode == 0) {
      raw_mode = _MG_MODE_FGMRES_ | _MG_MODE_MR_SMOOTHER_ |
                 ((20 + 1) << _MG_MODE_MU_POST_SHIFT_);
      set_ptr->host_params[_MG_USE_OUTER_MODE_] = raw_mode;
      if (set_ptr->host_params[_MG_MU_PRE_] == 0) {
        // Zero pre-smoothing: the historical fixed-step CG pre-smoother is
        // invalid on the indefinite Schur operator and inflates iterations.
        set_ptr->host_params[_MG_MU_PRE_] = -1;
      }
    }
    // Bits 16..23 carry the packed post-smoothing count; they are not mode
    // bits and must not trip this validation.  mg_mu_post() reads them from
    // host_params directly.
    solver_mode = raw_mode &
                  ~(_MG_MODE_MU_POST_MASK_ << _MG_MODE_MU_POST_SHIFT_);
    if (raw_mode < 0 || (solver_mode & ~known_modes) != 0) {
      throw std::invalid_argument(
          "Clover Multigrid: unsupported _MG_USE_OUTER_MODE_ mode bits=" +
          std::to_string(raw_mode));
    }
    use_mr_smoother = (solver_mode & _MG_MODE_MR_SMOOTHER_) != 0;
    use_chebyshev_smoother = (solver_mode & _MG_MODE_CHEBYSHEV_) != 0;
    use_bicgstab_l = (solver_mode & _MG_MODE_BICGSTABL_) != 0;
    if (use_mr_smoother && use_chebyshev_smoother) {
      throw std::invalid_argument(
          "Clover Multigrid: MR and Chebyshev smoothers are mutually exclusive");
    }
    if ((solver_mode & _MG_MODE_FGMRES_) && (solver_mode & _MG_MODE_CA_GCR_)) {
      throw std::invalid_argument(
          "Clover Multigrid: FGMRES and CA-GCR outer solvers are mutually exclusive");
    }
    if (use_bicgstab_l &&
        ((solver_mode & _MG_MODE_FGMRES_) || (solver_mode & _MG_MODE_CA_GCR_))) {
      throw std::invalid_argument(
          "Clover Multigrid: BiCGStabL and FGMRES/CA-GCR outer solvers are mutually exclusive");
    }
    if ((solver_mode & _MG_MODE_BICGSTAB_) &&
        ((solver_mode & _MG_MODE_FGMRES_) || (solver_mode & _MG_MODE_CA_GCR_) ||
         use_bicgstab_l || (solver_mode & _MG_MODE_CG_))) {
      throw std::invalid_argument(
          "Clover Multigrid: the deprecated BiCGStab bit is mutually exclusive "
          "with FGMRES/CA-GCR/BiCGStabL/CG");
    }
    const int cycle_bits = solver_mode & _MG_MODE_CYCLE_MASK_;
    if (__builtin_popcount(static_cast<unsigned int>(cycle_bits)) > 1) {
      throw std::invalid_argument(
          "Clover Multigrid: W/F/K cycle bits are mutually exclusive");
    }
    if (cycle_bits == _MG_MODE_W_CYCLE_)
      cycle_kind = MgCycleKind::W;
    else if (cycle_bits == _MG_MODE_F_CYCLE_)
      cycle_kind = MgCycleKind::F;
    else if (cycle_bits == _MG_MODE_K_CYCLE_)
      cycle_kind = MgCycleKind::K;
    else
      cycle_kind = MgCycleKind::V;
    const int requested_levels = set_ptr->host_params[_MG_NUM_LEVEL_];
    // The flat params protocol contains four coarse-level records
    // (LEVEL1..LEVEL4), hence level 0 plus at most four coarse levels.
    const int max_levels = 1 +
        (_PARAMS_SIZE_ - _MG_LEVEL1_E_) / _MG_PARAMS_SIZE_;
    if (requested_levels < 1 || requested_levels > max_levels) {
      throw std::invalid_argument(
          "Clover Multigrid: _MG_NUM_LEVEL_=" +
          std::to_string(requested_levels) + " is outside [1," +
          std::to_string(max_levels) + "] supported by the params protocol");
    }
    num_levels = requested_levels;

    max_iter = set_ptr->host_params[_MAX_ITER_];
    // Fine-level V-cycle frequency.  The header comment (line 18) has always
    // said this comes from _MG_LEVEL1_NUM_RESTART_, but the member was only
    // ever initialised to 0 and never read, so `can_correct = num_levels > 1 &&
    // num_restart > 0` was false and the main BiCGStab loop NEVER applied a
    // coarse correction: a 59-iteration solve produced exactly one V-cycle
    // (the deflation one) regardless of --restart.  Measured 2026-12-05 on
    // 8^3x16 with --restart 1/2/5/10/20: n_vcycles stayed 1 for every value.
    num_restart = set_ptr->host_params[_MG_LEVEL1_NUM_RESTART_];
    if (num_restart <= 0) {
      num_restart = 5;  // historical default when the slot is unset
    }
    atol = set_ptr->host_argv[_ATOL_];
    kappa_val = set_ptr->kappa();
    if (max_iter <= 0) {
      throw std::invalid_argument(
          "Clover Multigrid: _MAX_ITER_ must be positive");
    }
    if (!std::isfinite(atol) || atol <= (T)0) {
      throw std::invalid_argument(
          "Clover Multigrid: fine tolerance must be finite and positive");
    }
    if (!std::isfinite(kappa_val)) {
      throw std::invalid_argument(
          "Clover Multigrid: kappa computed from mass is not finite");
    }

    // Level 0: parity-split layout (Lt is halved by LatticeSet::give)
    const int fine_dims[4] = {
        set_ptr->host_params[_LAT_X_], set_ptr->host_params[_LAT_Y_],
        set_ptr->host_params[_LAT_Z_], set_ptr->host_params[_LAT_T_]};
    for (int d = 0; d < 4; ++d) {
      if (fine_dims[d] <= 0) {
        throw std::invalid_argument(
            "Clover Multigrid: fine lattice dimensions must be positive");
      }
    }

    // Validate every configured coarse record before allocating any device
    // state.  In particular, never walk past params[57] when a stale caller
    // supplies an oversized level count, and never silently fabricate a
    // non-dividing hierarchy from a zero dimension.
    const int fine_data_type = set_ptr->host_params[_DATA_TYPE_];
    if (fine_data_type != _LAT_C64_ && fine_data_type != _LAT_C128_) {
      throw std::invalid_argument(
          "Clover Multigrid: only complex64/complex128 are supported");
    }
    level_data_type[0] = fine_data_type;
    mixed_precision = false;
    int prev_dims[4] = {fine_dims[0], fine_dims[1], fine_dims[2], fine_dims[3]};
    for (int i = 1; i < num_levels; ++i) {
      const int b = (i - 1) * _MG_PARAMS_SIZE_;
      const int coarse_data_type =
          set_ptr->host_params[_MG_LEVEL1_DATA_TYPE_ + b];
      if (coarse_data_type != _LAT_C64_ && coarse_data_type != _LAT_C128_) {
        throw std::invalid_argument(
            "Clover Multigrid: unsupported coarse data type at level "
            "(level " + std::to_string(i) + ")");
      }
      level_data_type[i] = coarse_data_type;
      if (coarse_data_type != fine_data_type) mixed_precision = true;
      const int dims[4] = {
          set_ptr->host_params[_MG_LEVEL1_X_ + b],
          set_ptr->host_params[_MG_LEVEL1_Y_ + b],
          set_ptr->host_params[_MG_LEVEL1_Z_ + b],
          set_ptr->host_params[_MG_LEVEL1_T_ + b]};
      const int dof = set_ptr->host_params[_MG_LEVEL1_E_ + b];
      if (dof <= 0) {
        throw std::invalid_argument(
            "Clover Multigrid: coarse E must be positive at level " +
            std::to_string(i));
      }
      for (int d = 0; d < 4; ++d) {
        if (dims[d] <= 0 || prev_dims[d] % dims[d] != 0) {
          throw std::invalid_argument(
              "Clover Multigrid: coarse dimensions must be positive and "
              "divide the previous level at level " + std::to_string(i));
        }
        prev_dims[d] = dims[d];
      }
    }

    levels=new MgLevelState<T>[num_levels];
    levels[0].dof=_LAT_SC_;
    levels[0].X=fine_dims[0];
    levels[0].Y=fine_dims[1];
    levels[0].Z=fine_dims[2];
    levels[0].Lt=fine_dims[3]; // already halved (parity-split)
    levels[0].vol=levels[0].X*levels[0].Y*levels[0].Z*levels[0].Lt;
    levels[0].vec_sz=(size_t)levels[0].dof*levels[0].vol;

    // Full-site Lt (un-halved) for restrict/prolong compatibility
    Lt_full = 2 * levels[0].Lt;

    // Parse coarse levels from params
    // param layout: [E, X, Y, Z, T, max_iter, data_type, num_restart] per level
    static const int oE=_MG_LEVEL1_E_,oX=_MG_LEVEL1_X_,oY=_MG_LEVEL1_Y_;
    static const int oZ=_MG_LEVEL1_Z_,oL=_MG_LEVEL1_T_;
    static const int oMI=_MG_LEVEL1_MAX_ITER_;
    static const int oNR=_MG_LEVEL1_NUM_RESTART_;
    for(int i=1;i<num_levels;i++){
      int b=(i-1)*_MG_PARAMS_SIZE_;
      levels[i].dof=set_ptr->host_params[oE+b];
      levels[i].X=set_ptr->host_params[oX+b];
      levels[i].Y=set_ptr->host_params[oY+b];
      levels[i].Z=set_ptr->host_params[oZ+b];
      levels[i].Lt=set_ptr->host_params[oL+b];
      // SCHUR mode: level 0 Lt is the HALVED (odd-lattice) T = T_full/2;
      // the coarse level is the coarsened odd-lattice, so Lt is coarsened
      // again by 2 (T_full/4).  (For the full-site mode this used the same Lt.)
      levels[i].vol=levels[i].X*levels[i].Y*levels[i].Z*levels[i].Lt;
      levels[i].vec_sz=(size_t)levels[i].dof*levels[i].vol;

      // Read per-level max_iter from params; num_restart for coarse level i
      // comes from the NEXT level's restart slot (_MG_LEVEL(i+1)_NUM_RESTART_)
      // because _MG_LEVEL1_NUM_RESTART_ is used for the FINE level-0 frequency.
      levels[i].max_iter=set_ptr->host_params[oMI+b];
      int nr_slot = oNR + b + _MG_PARAMS_SIZE_;   // next level's restart slot
      levels[i].num_restart = (nr_slot < _PARAMS_SIZE_) ? set_ptr->host_params[nr_slot] : 0;
      if(levels[i].max_iter<=0) levels[i].max_iter=50;
      if(levels[i].num_restart<=0) levels[i].num_restart=3;

      // Per-level tolerance from argv
      int tol_idx = _MG_LEVEL1_ATOL_ + (i-1);
      if(tol_idx <= _MG_LEVEL4_ATOL_) levels[i].tol = set_ptr->host_argv[tol_idx];
      else levels[i].tol = atol * (T)0.1; // default: 0.1 × fine tolerance
      if (!std::isfinite(levels[i].tol)) {
        throw std::invalid_argument(
            "Clover Multigrid: coarse tolerance must be finite at level " +
            std::to_string(i));
      }
      if (levels[i].tol <= (T)0) levels[i].tol = atol * (T)0.1;

      if (!mixed_precision) {
        levels[i].alloc(levels[i].dof, levels[i].X, levels[i].Y,
                        levels[i].Z, levels[i].Lt, set_ptr->stream);
      }
    }

    // Read num_restart from params (FIX: was hardcoded to 3)
    num_restart=set_ptr->host_params[_MG_LEVEL1_NUM_RESTART_];
    if(num_restart<=0) num_restart=3;

    for(int d=0;d<4;d++)mg_grid_size[d]=2;
    if(num_levels>1){
      if(levels[0].X>0&&levels[1].X>0)mg_grid_size[0]=levels[0].X/levels[1].X;
      if(levels[0].Y>0&&levels[1].Y>0)mg_grid_size[1]=levels[0].Y/levels[1].Y;
      if(levels[0].Z>0&&levels[1].Z>0)mg_grid_size[2]=levels[0].Z/levels[1].Z;
      // For coarse level, use full Lt. Level 0 Lt is halved, level 1 Lt is full.
      // Coarsening factor in t: if level 1 has same Lt as level 0 (which is halved),
      // then the effective coarsening in full-site is 2 (parity restore).
      if(levels[0].Lt>0&&levels[1].Lt>0)mg_grid_size[3]=levels[0].Lt/levels[1].Lt;
    }
    null_vecs=new void*[num_levels]; hop_nn=new void*[num_levels];
    hop_diag=new void*[num_levels]; sit_packed=new void*[num_levels];
    delete[] null_vecs_left;
    null_vecs_left=new void*[num_levels];
    for(int i=0;i<num_levels;i++){
      null_vecs[i]=hop_nn[i]=hop_diag[i]=sit_packed[i]=nullptr;
      null_vecs_left[i]=nullptr;
    }

    if(rank==0){
      std::ostringstream oss;
      oss<<"PYQCU::SOLVER::MULTIGRID::\n self.dof_list:[";
      for(int i=0;i<num_levels;i++){if(i>0)oss<<", ";oss<<levels[i].dof;}
      oss<<"]\n self.lat_size_list:[";
      for(int i=0;i<num_levels;i++){
        if(i>0)oss<<", ";
        oss<<"["<<levels[i].X<<", "<<levels[i].Y<<", "<<levels[i].Z<<", "<<levels[i].Lt<<"]";
      }
      oss<<"]\n num_restart:"<<num_restart<<"\n tol:"<<std::scientific<<atol
         <<"\n max_iter:"<<max_iter<<"\n Lt_full:"<<Lt_full
         <<"\n mg_grid_size:["<<mg_grid_size[0]<<","<<mg_grid_size[1]<<","
         <<mg_grid_size[2]<<","<<mg_grid_size[3]<<"]"
         <<"\n smoother:"<<(use_chebyshev_smoother ? "Chebyshev" :
                            (use_mr_smoother ? "MR" : "CG"))
         <<"\n cycle:"<<(cycle_kind == MgCycleKind::W ? "W" :
                           (cycle_kind == MgCycleKind::F ? "F" :
                            (cycle_kind == MgCycleKind::K ? "K" : "V")));
      log_write<T>(oss.str(),rank,true);
    }
    solve_time_ms=0; for(int i=0;i<8;i++)level_times[i]=0;
  }

  /**
   * @brief Set coarse-grid operators for a given fine level transition.
   *
   * Called from the C API bridge after init() but before run().
   * @param fl   Fine level index (0 = level 0→1, 1 = level 1→2, etc.)
   * @param nv   Null vectors for restrict/prolong [E_{l+1}, 12, X_l, Y_l, Z_l, T_l/2]
   * @param hnn  Nearest-neighbour hopping [2, 4, E, E, X_c, Y_c, Z_c, T_c]
   * @param hdg  Diagonal hopping [2, 2, 6, E, E, X_c, Y_c, Z_c, T_c]
   * @param sp   On-site block [E, E, X_c, Y_c, Z_c, T_c]
   */
  void set_coarse_ops(int fl,void*nv,void*hnn,void*hdg,void*sp,
                      void*nv_left=nullptr){
    if(fl>=0&&fl<num_levels-1){
      null_vecs[fl]=nv;hop_nn[fl]=hnn;hop_diag[fl]=hdg;sit_packed[fl]=sp;
      null_vecs_left[fl]=nv_left;
    }
  }

  void validate_coarse_ops() const {
    for (int fl = 0; fl < num_levels - 1; ++fl) {
      if (null_vecs[fl] == nullptr || hop_nn[fl] == nullptr ||
          hop_diag[fl] == nullptr || sit_packed[fl] == nullptr) {
        throw std::invalid_argument(
            "Clover Multigrid: coarse operator pointers are incomplete at "
            "level transition " + std::to_string(fl) +
            " (need null_vecs, hop_nn, hop_diag and sitting)");
      }
    }
  }

  // ==================================================================
  // C++ verification interface
  // ==================================================================
  //
  // The public verify* methods below intentionally operate on the same
  // device kernels and typed dispatch used by the solver.  A host-side
  // reimplementation would only test a second algorithm and would miss the
  // layout/precision/halo errors that matter here.  Every metric is a
  // globally reduced norm or inner product when the process grid is
  // distributed.

  int verify_type(int lev) const {
    return level_data_type[lev];
  }

  size_t verify_elements(int lev) const {
    return mixed_vec_sz(lev);
  }

  size_t verify_element_bytes(int lev) const {
    return verify_type(lev) == _LAT_C64_ ? sizeof(LatticeComplex<float>)
                                         : sizeof(LatticeComplex<double>);
  }

  double verify_tolerance(int lev) const {
    return verify_type(lev) == _LAT_C64_ ? 2.0e-3 : 1.0e-8;
  }

  double verify_galerkin_tolerance(int lev) const {
    // The wide stencil is assembled from a finite-precision probing pass;
    // allow its construction error to be larger than a pure transfer check.
    return verify_type(lev) == _LAT_C64_ ? 5.0e-2 : 1.0e-6;
  }

  bool verify_is_ready() const {
    if (set_ptr == nullptr || levels == nullptr || num_levels < 1)
      return false;
    if (num_levels > 1 &&
        (null_vecs == nullptr || hop_nn == nullptr || hop_diag == nullptr ||
         sit_packed == nullptr))
      return false;
    for (int fl = 0; fl < num_levels - 1; ++fl) {
      if (null_vecs[fl] == nullptr || hop_nn[fl] == nullptr ||
          hop_diag[fl] == nullptr || sit_packed[fl] == nullptr)
        return false;
    }
    return true;
  }

  bool verify_ready_or_log(const char *name) const {
    if (verify_is_ready()) return true;
    std::ostringstream oss;
    oss << "PYQCU::VERIFY::MULTIGRID::\n " << name
        << ": unavailable (solver is not initialized or coarse operators are incomplete)";
    log_write<T>(oss.str(), rank, true);
    return false;
  }

  void verify_alloc_any(int lev, void **ptr) {
    if (ptr == nullptr) throw std::invalid_argument("null verify allocation slot");
    *ptr = nullptr;
    const size_t bytes = verify_elements(lev) * verify_element_bytes(lev);
    if (bytes == 0) throw std::invalid_argument("zero-sized verify vector");
    checkCudaErrors(cudaMallocAsync(ptr, bytes, set_ptr->stream));
  }

  void verify_free_any(void *&ptr) {
    if (ptr != nullptr) {
      checkCudaErrors(cudaFreeAsync(ptr, set_ptr->stream));
      ptr = nullptr;
    }
  }

  void verify_fill_any(int lev, void *out, unsigned long seed) {
    const int n = static_cast<int>(verify_elements(lev));
    dim3 g((n + runtime_block_size() - 1) / runtime_block_size());
    if (verify_type(lev) == _LAT_C64_)
      multigrid_fill_test_vector<float><<<g, runtime_block_size(), 0,
                                          set_ptr->stream>>>(out, n, seed);
    else
      multigrid_fill_test_vector<double><<<g, runtime_block_size(), 0,
                                           set_ptr->stream>>>(out, n, seed);
    checkCudaErrors(cudaGetLastError());
  }

  void verify_zero_any(int lev, void *out) {
    checkCudaErrors(cudaMemsetAsync(
        out, 0, verify_elements(lev) * verify_element_bytes(lev),
        set_ptr->stream));
  }

  void verify_copy_any(int lev, void *out, const void *in) {
    checkCudaErrors(cudaMemcpyAsync(
        out, in, verify_elements(lev) * verify_element_bytes(lev),
        cudaMemcpyDeviceToDevice, set_ptr->stream));
  }

  void verify_axpy_any(int lev, void *y, const void *x,
                       const std::complex<double> &alpha) {
    const int n = static_cast<int>(verify_elements(lev));
    if (verify_type(lev) == _LAT_C64_) {
      LatticeComplex<float> a(static_cast<float>(alpha.real()),
                              static_cast<float>(alpha.imag()));
      CUBLAS_CHECK(_cublasAxpy<float>(set_ptr->cublasH, n, &a, x, 1, y, 1));
    } else {
      LatticeComplex<double> a(alpha.real(), alpha.imag());
      CUBLAS_CHECK(_cublasAxpy<double>(set_ptr->cublasH, n, &a, x, 1, y, 1));
    }
  }

  void verify_difference_any(int lev, void *out, const void *a,
                             const void *b) {
    verify_copy_any(lev, out, a);
    verify_axpy_any(lev, out, b, std::complex<double>(-1.0, 0.0));
  }

  std::complex<double> verify_dot_any(int lev, const void *a,
                                      const void *b) {
    if (lev == 0) {
      std::complex<T> z = fine_dot_host(const_cast<void *>(a),
                                        const_cast<void *>(b),
                                        static_cast<int>(verify_elements(lev)));
      return std::complex<double>(static_cast<double>(z.real()),
                                  static_cast<double>(z.imag()));
    }
    if (mixed_precision) {
      if (verify_type(lev) == _LAT_C64_) {
        std::complex<float> z = mixed_dot_host_typed<float>(
            lev, a, b);
        return std::complex<double>(static_cast<double>(z.real()),
                                    static_cast<double>(z.imag()));
      }
      std::complex<double> z = mixed_dot_host_typed<double>(lev, a, b);
      return z;
    }
    std::complex<T> z = coarse_dot_host(lev, const_cast<void *>(a),
                                        const_cast<void *>(b));
    return std::complex<double>(static_cast<double>(z.real()),
                                static_cast<double>(z.imag()));
  }

  double verify_norm_any(int lev, const void *v) {
    std::complex<double> z = verify_dot_any(lev, v, v);
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag()) ||
        z.real() < 0.0)
      return std::numeric_limits<double>::infinity();
    return std::sqrt(z.real());
  }

  double verify_relative_error_any(int lev, const void *difference,
                                   const void *reference) {
    const double numerator = verify_norm_any(lev, difference);
    const double denominator = verify_norm_any(lev, reference);
    if (!std::isfinite(numerator) || !std::isfinite(denominator))
      return std::numeric_limits<double>::infinity();
    if (denominator <= 1.0e-30)
      return numerator <= 1.0e-30 ? 0.0
                                  : std::numeric_limits<double>::infinity();
    return numerator / denominator;
  }

  void verify_restrict_any(void *coarse, const void *fine, int fl) {
    if (mixed_precision)
      mixed_restrict_op(coarse, const_cast<void *>(fine), fl);
    else
      restrict_op(coarse, const_cast<void *>(fine), fl);
  }

  void verify_prolong_any(void *fine, const void *coarse, int fl) {
    if (mixed_precision)
      mixed_prolong_op(fine, const_cast<void *>(coarse), fl);
    else
      prolong_op(fine, const_cast<void *>(coarse), fl);
  }

  void verify_apply_any(void *out, const void *in, int lev) {
    if (lev == 0)
      fine_dslash_op(out, const_cast<void *>(in));
    else if (mixed_precision)
      mixed_coarse_dslash_op(out, const_cast<void *>(in), lev);
    else
      coarse_dslash_op(out, const_cast<void *>(in), lev);
  }

  bool verify_report(const std::string &name, double error,
                     double threshold) const {
    const bool pass = std::isfinite(error) && error <= threshold;
    std::ostringstream oss;
    oss << "PYQCU::VERIFY::MULTIGRID::\n " << name
        << ": error=" << std::scientific << std::setprecision(8) << error
        << " threshold=" << threshold << " " << (pass ? "PASS" : "FAIL");
    log_write<T>(oss.str(), rank, true);
    return pass;
  }

  /** Verify the coarse-space projection R P eta_c ~= eta_c. */
  bool verify_projection() {
    if (!verify_ready_or_log("projection")) return false;
    if (num_levels == 1)
      return verify_report("projection", 0.0, verify_tolerance(0));

    bool ok = true;
    for (int fl = 0; fl < num_levels - 1; ++fl) {
      const int child = fl + 1;
      void *eta = nullptr, *peta = nullptr, *rpeta = nullptr;
      verify_alloc_any(child, &eta);
      verify_alloc_any(fl, &peta);
      verify_alloc_any(child, &rpeta);
      verify_fill_any(child, eta, 0x5100UL + static_cast<unsigned long>(fl));
      verify_prolong_any(peta, eta, fl);
      verify_restrict_any(rpeta, peta, fl);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

      void *difference = nullptr;
      verify_alloc_any(child, &difference);
      verify_difference_any(child, difference, rpeta, eta);
      const double error = verify_relative_error_any(child, difference, eta);
      verify_free_any(difference);
      verify_free_any(eta);
      verify_free_any(peta);
      verify_free_any(rpeta);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

      std::ostringstream label;
      label << "projection[level=" << fl << "->" << child << "]";
      ok = verify_report(label.str(), error, verify_tolerance(child)) && ok;
    }
    return ok;
  }

  /** Verify that restriction and prolongation are adjoints in their layouts. */
  bool verify_restriction_prolongation() {
    if (!verify_ready_or_log("restriction_prolongation")) return false;
    if (num_levels == 1)
      return verify_report("restriction_prolongation", 0.0,
                           verify_tolerance(0));

    bool ok = true;
    for (int fl = 0; fl < num_levels - 1; ++fl) {
      const int child = fl + 1;
      void *fine = nullptr, *coarse = nullptr, *restricted = nullptr,
           *prolonged = nullptr;
      verify_alloc_any(fl, &fine);
      verify_alloc_any(child, &coarse);
      verify_alloc_any(child, &restricted);
      verify_alloc_any(fl, &prolonged);
      verify_fill_any(fl, fine, 0x5200UL + static_cast<unsigned long>(fl));
      verify_fill_any(child, coarse, 0x5300UL + static_cast<unsigned long>(fl));
      verify_restrict_any(restricted, fine, fl);
      verify_prolong_any(prolonged, coarse, fl);

      const std::complex<double> lhs =
          verify_dot_any(fl, prolonged, fine);  // <P c, v>
      const std::complex<double> rhs =
          verify_dot_any(child, coarse, restricted);  // <c, R v>
      const double scale = std::max(
          1.0e-30, std::max(std::abs(lhs), std::abs(rhs)));
      const double error = std::abs(lhs - rhs) / scale;

      verify_free_any(fine);
      verify_free_any(coarse);
      verify_free_any(restricted);
      verify_free_any(prolonged);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

      std::ostringstream label;
      label << "restriction_prolongation[level=" << fl << "->" << child
            << "]";
      ok = verify_report(label.str(), error,
                         std::max(verify_tolerance(fl), verify_tolerance(child))) &&
           ok;
    }
    return ok;
  }

  /** Verify the explicitly stored coarse stencil against R S P. */
  bool verify_galerkin() {
    if (!verify_ready_or_log("galerkin")) return false;
    if (num_levels == 1)
      return verify_report("galerkin", 0.0, verify_tolerance(0));

    bool ok = true;
    for (int fl = 0; fl < num_levels - 1; ++fl) {
      const int child = fl + 1;
      void *eta = nullptr, *peta = nullptr, *sp = nullptr, *rsp = nullptr,
           *ac = nullptr, *difference = nullptr;
      verify_alloc_any(child, &eta);
      verify_alloc_any(fl, &peta);
      verify_alloc_any(fl, &sp);
      verify_alloc_any(child, &rsp);
      verify_alloc_any(child, &ac);
      verify_alloc_any(child, &difference);
      verify_fill_any(child, eta, 0x5400UL + static_cast<unsigned long>(fl));
      verify_prolong_any(peta, eta, fl);
      verify_apply_any(sp, peta, fl);
      verify_restrict_any(rsp, sp, fl);
      verify_apply_any(ac, eta, child);
      verify_difference_any(child, difference, rsp, ac);
      const double error = verify_relative_error_any(child, difference, ac);

      verify_free_any(eta);
      verify_free_any(peta);
      verify_free_any(sp);
      verify_free_any(rsp);
      verify_free_any(ac);
      verify_free_any(difference);
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

      std::ostringstream label;
      label << "galerkin[level=" << fl << "->" << child << "]";
      ok = verify_report(label.str(), error,
                         verify_galerkin_tolerance(child)) && ok;
    }
    return ok;
  }

  /**
   * Verify the odd Schur complement directly in its two parity blocks.
   *
   * For x_e = kappa D_ee^{-1} H_eo x_o, the even block residual
   * D_ee x_e - kappa H_eo x_o must vanish, while the odd block
   * D_oo x_o - kappa H_oe x_e must equal S x_o.  Keeping the check in the
   * parity-split layout avoids making the full-site conversion itself part of
   * this operator diagnostic.
   */
  bool verify_preconditioned_operator() {
    if (!verify_ready_or_log("preconditioned_operator")) return false;
    const int n = static_cast<int>(levels[0].vec_sz);
    void *odd = nullptr, *schur = nullptr, *difference = nullptr;
    verify_alloc_any(0, &odd);
    verify_alloc_any(0, &schur);
    verify_alloc_any(0, &difference);
    verify_fill_any(0, odd, 0x5500UL);
    verify_apply_any(schur, odd, 0);

    // even_tmp = kappa D_ee^{-1} H_eo odd
    wilson_dslash.run_eo(set_ptr->device_vec0, odd, gauge);
    clover_dslash_ee_inv.give(set_ptr->device_vec0);
    LatticeComplex<T> kappa(kappa_val, 0);
    CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &kappa,
                                set_ptr->device_vec0, 1));

    // even_residual = D_ee x_e - kappa H_eo x_o.  device_vec0 retains x_e
    // and device_vec2 is reused for the residual; this is exactly the same
    // sequence as the production Schur application, without a full-site
    // scratch-buffer round trip.
    clover_dslash_ee.give(set_ptr->device_vec0, set_ptr->device_vec2);
    wilson_dslash.run_eo(set_ptr->device_vec1, odd, gauge);
    LatticeComplex<T> neg_kappa(-kappa_val, 0);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_kappa,
                                set_ptr->device_vec1, 1,
                                set_ptr->device_vec2, 1));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    const double odd_norm = verify_norm_any(0, odd);
    const double even_norm = verify_norm_any(0, set_ptr->device_vec2);
    const double even_error =
        std::isfinite(odd_norm) && odd_norm > 1.0e-30
            ? even_norm / odd_norm
            : (even_norm <= 1.0e-30 ? 0.0
                                    : std::numeric_limits<double>::infinity());

    // odd_residual = D_oo x_o - kappa H_oe x_e.  x_e is still in vec0.
    clover_dslash_oo.give(odd, set_ptr->device_vec2);
    wilson_dslash.run_oe(set_ptr->device_vec1, set_ptr->device_vec0, gauge);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_kappa,
                                set_ptr->device_vec1, 1,
                                set_ptr->device_vec2, 1));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    verify_difference_any(0, difference, set_ptr->device_vec2, schur);
    const double odd_error = verify_relative_error_any(0, difference, schur);
    const double error = std::max(odd_error, even_error);

    std::ostringstream detail;
    detail << "PYQCU::VERIFY::MULTIGRID::\n preconditioned_operator_detail: "
            << "even_block_error=" << std::scientific << std::setprecision(8)
            << even_error << " odd_block_error=" << odd_error;
    log_write<T>(detail.str(), rank, true);

    verify_free_any(odd);
    verify_free_any(schur);
    verify_free_any(difference);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    return verify_report("preconditioned_operator", error,
                         verify_tolerance(0));
  }

  /** Verify positivity and adjoint consistency of S^\dagger S. */
  bool verify_normal_operator() {
    if (!verify_ready_or_log("normal_operator")) return false;
    void *odd = nullptr, *image = nullptr, *normal = nullptr;
    verify_alloc_any(0, &odd);
    verify_alloc_any(0, &image);
    verify_alloc_any(0, &normal);
    verify_fill_any(0, odd, 0x5600UL);
    fine_dslash_op(image, odd);
    fine_dslash_dag_op(normal, image);
    const std::complex<double> lhs = verify_dot_any(0, odd, normal);
    const std::complex<double> rhs = verify_dot_any(0, image, image);
    const double scale = std::max(1.0e-30, std::abs(rhs.real()));
    const double energy_error = std::abs(lhs.real() - rhs.real()) / scale;
    const double imaginary_error = std::abs(lhs.imag()) / scale;
    double error = std::max(energy_error, imaginary_error);
    if (lhs.real() < -verify_tolerance(0) * scale) error = 1.0;

    verify_free_any(odd);
    verify_free_any(image);
    verify_free_any(normal);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    return verify_report("normal_operator", error, verify_tolerance(0));
  }

  /** Run all five diagnostics and emit a single aggregate status line. */
  bool verify() {
    const bool projection = verify_projection();
    const bool transfer = verify_restriction_prolongation();
    const bool galerkin = verify_galerkin();
    const bool preconditioned = verify_preconditioned_operator();
    const bool normal = verify_normal_operator();
    const bool ok = projection && transfer && galerkin && preconditioned && normal;
    std::ostringstream oss;
    oss << "PYQCU::VERIFY::MULTIGRID::\n verify(): projection="
        << (projection ? "PASS" : "FAIL")
        << " restriction_prolongation=" << (transfer ? "PASS" : "FAIL")
        << " galerkin=" << (galerkin ? "PASS" : "FAIL")
        << " preconditioned_operator=" << (preconditioned ? "PASS" : "FAIL")
        << " normal_operator=" << (normal ? "PASS" : "FAIL")
        << " overall=" << (ok ? "PASS" : "FAIL");
    log_write<T>(oss.str(), rank, true);
    return ok;
  }

  std::complex<T> coarse_dot_host(int lev, void *a, void *b) {
    LatticeComplex<T> *dest =
        check_dev == nullptr
            ? static_cast<LatticeComplex<T> *>(set_ptr->device_vals) +
                  _send_tmp_
            : static_cast<LatticeComplex<T> *>(check_dev);
    coarse_dot_dest(lev, static_cast<const LatticeComplex<T> *>(a),
                    static_cast<const LatticeComplex<T> *>(b), dest);
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    const std::complex<T> local(
        check_host == nullptr ? (T)0 : check_host[0].real(),
        check_host == nullptr ? (T)0 : check_host[0].imag());
    return mpi_reduce_complex<T>(local, n_mpi_pair_coarse_dot_host);
  }

  // Dense solves here are only for the tiny Hessenberg/Gram systems generated
  // by K-cycle and CA-GCR.  Partial pivoting is enough at this size and keeps
  // the CUDA build independent of Eigen.  The scale-relative pivot guard
  // turns a collapsed Krylov block into a clean restart/fallback.
  bool solve_small_system(const std::vector<std::complex<T>> &matrix,
                          const std::vector<std::complex<T>> &rhs, int n,
                          std::vector<std::complex<T>> &solution) {
    if (n <= 0 || static_cast<int>(matrix.size()) < n * n ||
        static_cast<int>(rhs.size()) < n)
      return false;
    std::vector<std::complex<T>> a(matrix.begin(), matrix.begin() + n * n);
    solution.assign(rhs.begin(), rhs.begin() + n);
    T scale = (T)0;
    for (int i = 0; i < n * n; ++i) {
      T entry_abs = static_cast<T>(std::abs(a[i]));
      if (entry_abs > scale) scale = entry_abs;
    }
    if (!std::isfinite(scale) || scale <= (T)0) return false;
    // The previous guard used ``max(1, ||A||_inf)`` implicitly by starting
    // scale at one.  A perfectly valid Gram block with ||A|| << 1 was then
    // rejected as singular (the usual BiCGStabL residuals are often in that
    // range).  Use a relative machine-precision guard instead; the caller
    // still has a bounded restart path for genuinely rank-deficient blocks.
    const T pivot_eps = (T)32 * std::numeric_limits<T>::epsilon() * scale;
    for (int col = 0; col < n; ++col) {
      int pivot = col;
      T pivot_abs = static_cast<T>(std::abs(a[col * n + col]));
      for (int row = col + 1; row < n; ++row) {
        T candidate = static_cast<T>(std::abs(a[row * n + col]));
        if (candidate > pivot_abs) {
          pivot = row;
          pivot_abs = candidate;
        }
      }
      if (!std::isfinite(pivot_abs) || pivot_abs <= pivot_eps) return false;
      if (pivot != col) {
        for (int j = col; j < n; ++j) {
          std::complex<T> tmp = a[col * n + j];
          a[col * n + j] = a[pivot * n + j];
          a[pivot * n + j] = tmp;
        }
        std::complex<T> tmp = solution[col];
        solution[col] = solution[pivot];
        solution[pivot] = tmp;
      }
      for (int row = col + 1; row < n; ++row) {
        std::complex<T> factor = a[row * n + col] / a[col * n + col];
        a[row * n + col] = std::complex<T>(0, 0);
        for (int j = col + 1; j < n; ++j)
          a[row * n + j] -= factor * a[col * n + j];
        solution[row] -= factor * solution[col];
      }
    }
    for (int row = n - 1; row >= 0; --row) {
      std::complex<T> value = solution[row];
      for (int j = row + 1; j < n; ++j)
        value -= a[row * n + j] * solution[j];
      T diagonal = static_cast<T>(std::abs(a[row * n + row]));
      if (!std::isfinite(diagonal) || diagonal <= pivot_eps) return false;
      solution[row] = value / a[row * n + row];
      if (!std::isfinite(solution[row].real()) ||
          !std::isfinite(solution[row].imag()))
        return false;
    }
    return true;
  }

  // One recursive coarse correction.  child_kind is explicit so the same
  // helper implements V, W, F and the K-cycle's recursively preconditioned
  // solve without duplicating restriction/prolongation state handling.
  // ALGORITHM-NOTE: coarse correction step (distinct from V-cycle
  // preconditioner):
  //   restrict child.rhs = R·st.r -> zero child.x -> v_cycle(child, kind)
  //   -> prolong + add into st.x -> recompute st.r with fine/coarse dslash
  //   -> copy r_tilde = r -> reset_bistabcg_state(lev).
  // Resetting coarse/fine BiCGStab state (p/v/s/t/rho_prev/alpha/omega) at every
  // step is the R3 fix: after coarse correction changes x, old recurrence
  // variables are invalid and must be reset before the next round. V/W/F are
  // the same for 2 levels; K-cycle goes through k_cycle_correction's m=2
  // recursive FGMRES.
  // This function is shared by the coarse_correction outer layer
  // (smooth+coarse of run_fgmres/V-cycle) and the old BiCGStab+periodic coarse
  // correction path of `run()`.
  void coarse_correction(int lev, MgCycleKind child_kind) {
    auto &st = levels[lev];
    auto &child = levels[lev + 1];
    cudaStream_t S = set_ptr->stream;
    LatticeComplex<T> one(1, 0);

    restrict_op(child.rhs, st.r, lev);
    zero_c(child.x, lev + 1);
    child.has_solution = false;
    child.r0_ref = (T)0;
    v_cycle(lev + 1, child_kind);
    prolong_op(set_ptr->device_vec1, child.x, lev);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, (int)st.vec_sz, &one,
                                set_ptr->device_vec1, 1, st.x, 1));

    // Recompute the parent residual before a second W/F correction or post
    // smoothing.  Level 0 is the fine Schur operator and has no coarse
    // stencil at index -1; only levels >= 1 use coarse_dslash_op().
    if (lev == 0)
      fine_dslash_op(set_ptr->device_vec0, st.x);
    else
      coarse_dslash_op(set_ptr->device_vec0, st.x, lev);
    bistabcg_give_diff2<T><<<site_grid(lev), runtime_block_size(), 0, S>>>(
        st.rhs, set_ptr->device_vec0, st.r,
        static_cast<void *>(set_ptr->device_vals));
    copy_c(st.r_tilde, st.r, lev);
    reset_bistabcg_state(lev);
  }

  // K-cycle coarse correction: solve the next-level equation with a short
  // right-preconditioned FGMRES.  Each preconditioner application is one
  // recursive K-cycle.  m=2 is deliberate: it captures the dominant
  // non-normal component while bounding recursion and device storage.
  void k_cycle_correction(int lev) {
    auto &parent = levels[lev];
    auto &child = levels[lev + 1];
    cudaStream_t S = set_ptr->stream;
    const int m = 2;
    const size_t bytes = child.vec_sz * sizeof(LatticeComplex<T>);
    std::vector<void *> V(m + 1, nullptr), Z(m, nullptr);
    void *W = nullptr;
    void *Xsol = nullptr;
    void *rhs_saved = nullptr;
    auto cleanup = [&]() {
      for (void *&p : V) mg_release_scratch(p, S);
      for (void *&p : Z) mg_release_scratch(p, S);
      mg_release_scratch(W, S);
      mg_release_scratch(Xsol, S);
      mg_release_scratch(rhs_saved, S);
    };
    for (size_t i = 0; i < V.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&V[i], bytes, S));
    for (size_t i = 0; i < Z.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&Z[i], bytes, S));
    checkCudaErrors(cudaMallocAsync(&W, bytes, S));
    checkCudaErrors(cudaMallocAsync(&Xsol, bytes, S));
    checkCudaErrors(cudaMallocAsync(&rhs_saved, bytes, S));
    checkCudaErrors(cudaMemcpyAsync(rhs_saved, child.rhs, bytes,
                                    cudaMemcpyDeviceToDevice, S));
    checkCudaErrors(cudaMemsetAsync(Xsol, 0, bytes, S));
    checkCudaErrors(cudaMemsetAsync(child.x, 0, bytes, S));
    child.has_solution = false;
    child.r0_ref = (T)0;
    checkCudaErrors(cudaStreamSynchronize(S));

    auto real_norm = [&](void *v) {
      std::complex<T> z = coarse_dot_host(lev + 1, v, v);
      T value = z.real();
      // Propagate NaN/Inf instead of clamping it to zero: the breakdown
      // guards test isfinite(rn), and a clamped NaN would masquerade as a
      // perfectly converged residual (final residual 0.0, poisoned x).
      if (!std::isfinite(value))
        return std::numeric_limits<T>::quiet_NaN();
      return sqrt(value > (T)0 ? value : (T)0);
    };
    T beta = real_norm(rhs_saved);
    if (!std::isfinite(beta) || beta <= (T)1e-30) {
      checkCudaErrors(cudaMemsetAsync(child.x, 0, bytes, S));
      checkCudaErrors(cudaMemcpyAsync(child.rhs, rhs_saved, bytes,
                                      cudaMemcpyDeviceToDevice, S));
      cleanup();
      checkCudaErrors(cudaStreamSynchronize(S));
      return;
    }

    checkCudaErrors(cudaMemcpyAsync(V[0], rhs_saved, bytes,
                                    cudaMemcpyDeviceToDevice, S));
    LatticeComplex<T> inv_beta((T)1 / beta, 0);
    CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, (int)child.vec_sz,
                                &inv_beta, V[0], 1));
    checkCudaErrors(cudaStreamSynchronize(S));

    std::vector<std::complex<T>> H((m + 1) * m, std::complex<T>(0, 0));
    std::vector<std::complex<T>> cs(m, std::complex<T>(0, 0));
    std::vector<std::complex<T>> sn(m, std::complex<T>(0, 0));
    std::vector<std::complex<T>> g(m + 1, std::complex<T>(0, 0));
    std::vector<std::complex<T>> y(m, std::complex<T>(0, 0));
    g[0] = std::complex<T>(beta, 0);
    auto Hidx = [m](int row, int col) { return row * m + col; };
    int inner = 0;
    bool breakdown = false;

    for (int j = 0; j < m; ++j) {
      // M^{-1} v_j: use the child level's K-cycle as a fresh correction.
      checkCudaErrors(cudaMemcpyAsync(child.rhs, V[j], bytes,
                                      cudaMemcpyDeviceToDevice, S));
      checkCudaErrors(cudaMemsetAsync(child.x, 0, bytes, S));
      child.has_solution = false;
      child.r0_ref = (T)0;
      v_cycle(lev + 1, MgCycleKind::K);
      checkCudaErrors(cudaMemcpyAsync(Z[j], child.x, bytes,
                                      cudaMemcpyDeviceToDevice, S));

      coarse_dslash_op(W, Z[j], lev + 1);
      for (int i = 0; i <= j; ++i) {
        std::complex<T> hij = coarse_dot_host(lev + 1, V[i], W);
        H[Hidx(i, j)] = hij;
        LatticeComplex<T> neg_h((T)-hij.real(), (T)-hij.imag());
        CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, (int)child.vec_sz,
                                    &neg_h, V[i], 1, W, 1));
        checkCudaErrors(cudaStreamSynchronize(S));
      }
      T wnorm = real_norm(W);
      H[Hidx(j + 1, j)] = std::complex<T>(wnorm, 0);
      inner = j + 1;
      if (!std::isfinite(wnorm) || wnorm <= (T)1e-30) {
        breakdown = true;
        break;
      }
      LatticeComplex<T> inv_wnorm((T)1 / wnorm, 0);
      checkCudaErrors(cudaMemcpyAsync(V[j + 1], W, bytes,
                                      cudaMemcpyDeviceToDevice, S));
      CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, (int)child.vec_sz,
                                  &inv_wnorm, V[j + 1], 1));
      checkCudaErrors(cudaStreamSynchronize(S));

      for (int i = 0; i < j; ++i) {
        std::complex<T> temp = cs[i] * H[Hidx(i, j)] +
                               sn[i] * H[Hidx(i + 1, j)];
        H[Hidx(i + 1, j)] = -std::conj(sn[i]) * H[Hidx(i, j)] +
                            cs[i] * H[Hidx(i + 1, j)];
        H[Hidx(i, j)] = temp;
      }
      T h0 = static_cast<T>(std::abs(H[Hidx(j, j)]));
      T h1 = static_cast<T>(std::abs(H[Hidx(j + 1, j)]));
      T denom = sqrt(h0 * h0 + h1 * h1);
      if (!std::isfinite(denom) || denom <= (T)1e-30) {
        breakdown = true;
        break;
      }
      T c = h0 / denom;
      std::complex<T> phase =
          h0 > (T)1e-30 ? H[Hidx(j, j)] / h0 : std::complex<T>(1, 0);
      sn[j] = std::conj(H[Hidx(j + 1, j)]) * phase / denom;
      cs[j] = std::complex<T>(c, 0);
      H[Hidx(j, j)] = std::complex<T>(denom, 0) * phase;
      H[Hidx(j + 1, j)] = std::complex<T>(0, 0);
      std::complex<T> gj = g[j];
      g[j] = cs[j] * gj + sn[j] * g[j + 1];
      g[j + 1] = -std::conj(sn[j]) * gj + cs[j] * g[j + 1];
    }

    if (!breakdown && inner > 0) {
      std::vector<std::complex<T>> upper(inner * inner,
                                         std::complex<T>(0, 0));
      std::vector<std::complex<T>> rhs(inner);
      for (int i = 0; i < inner; ++i) {
        rhs[i] = g[i];
        for (int j = 0; j < inner; ++j)
          upper[i * inner + j] = H[Hidx(i, j)];
      }
      if (!solve_small_system(upper, rhs, inner, y)) breakdown = true;
    }
    if (!breakdown) {
      for (int i = 0; i < inner; ++i) {
        LatticeComplex<T> yi((T)y[i].real(), (T)y[i].imag());
        CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, (int)child.vec_sz,
                                    &yi, Z[i], 1, Xsol, 1));
      }
      checkCudaErrors(cudaMemcpyAsync(child.x, Xsol, bytes,
                                      cudaMemcpyDeviceToDevice, S));
    } else {
      checkCudaErrors(cudaMemsetAsync(child.x, 0, bytes, S));
      if (rank == 0 && verbose)
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n K-cycle inner FGMRES "
                     "breakdown; correction dropped", rank, true);
    }
    checkCudaErrors(cudaMemcpyAsync(child.rhs, rhs_saved, bytes,
                                    cudaMemcpyDeviceToDevice, S));
    child.has_solution = !breakdown;
    child.r0_ref = (T)0;
    cleanup();
    checkCudaErrors(cudaStreamSynchronize(S));

    // The parent must see a freshly computed residual before post-smoothing.
    LatticeComplex<T> one(1, 0);
    prolong_op(set_ptr->device_vec1, child.x, lev);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, (int)parent.vec_sz, &one,
                                set_ptr->device_vec1, 1, parent.x, 1));
    // As above, the parent of the first transition is the fine Schur
    // operator, not a coarse level.  Calling coarse_dslash_op(0) would index
    // sit_packed[-1] and feed an invalid pointer to the wide-stencil kernel.
    if (lev == 0)
      fine_dslash_op(set_ptr->device_vec0, parent.x);
    else
      coarse_dslash_op(set_ptr->device_vec0, parent.x, lev);
    bistabcg_give_diff2<T><<<site_grid(lev), runtime_block_size(), 0, S>>>(
        parent.rhs, set_ptr->device_vec0, parent.r, set_ptr->device_vals);
    copy_c(parent.r_tilde, parent.r, lev);
    reset_bistabcg_state(lev);
  }

  // ==================================================================
  // V-cycle for coarse levels (level ≥ 1).
  //
  // Uses fixed iteration counts (ns pre-smoothing steps + np post-smoothing
  // steps) rather than trying to converge. This is the standard multigrid
  // pattern: the smoother eliminates high-frequency error, and the coarse
  // correction handles the low-frequency components.
  //
  // For coarse levels: ns=5 pre + np=3 post smoothing steps.
  // For coarsest level: ns=10 steps (no coarse correction).
  // ==================================================================
  // ==================================================================
  // Recursive V-cycle for the SCHUR-consistent multigrid.
  //
  // For levels >= 1 (coarse), solve A_lev·x = rhs by BiStabCG converging to
  // a RELATIVE tolerance (matching pyqcu/solver/_multigrid.py cycle()):
  //   * coarsest level:   0.1 × ||rhs||
  //   * inner levels:     0.5 × ||rhs||
  // with a coarse-grid correction (recursive V-cycle) every num_restart
  // iterations.  The coarse operator is the 33-tensor Schur Galerkin
  // A_c = P^T S P (on-site + nearest + diagonal couplings).
  // ==================================================================
  T v_cycle(int lev, MgCycleKind requested_kind = MgCycleKind::V) {
    auto &st=levels[lev]; cudaStream_t S=set_ptr->stream;
    T rn = 0;
    LatticeComplex<T>*dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);

    // ====================================================================
    // COARSEST LEVEL: COOPERATIVE PARALLEL FUSED BiStabCG SOLVE (2026-08-02)
    // --------------------------------------------------------------------
    // The per-iteration coarse path below costs ~1.3 ms/iter on this
    // WSL2/V100 box (~14 tiny kernel launches + 1 host sync per iteration;
    // the wide dslash is only ~2 us).  multigrid_coarse_solve_cg() fuses the
    // ENTIRE BiStabCG solve into ONE cooperative kernel with grid.sync()
    // barriers — no host syncs inside.  Valid at the coarsest level only.
    //
    // 2026-08-15 dev76: for LARGE coarsest levels (vec_sz >= 64K, e.g.
    // 16x16x16x16 2L coarse [8,8,8,4] = 98304 elements) the fused kernel
    // is NOT faster: its per-iteration grid.sync() barriers × many
    // iterations cost more than the ordinary multi-block path (measured
    // 92 ms vs 7 ms per V-cycle).  Fall back to the ordinary iterative
    // path below (which now uses the multi-block reduction kernels).
    // ====================================================================
    // dev84 EXPERIMENT RESULT: fused cooperative solve at vec_sz=294912 ran
    // 85–112 ms/coarse-solve HERE (grid.sync() × ~100 internal iterations are
    // as expensive as any other sync on this box) — SLOWER than graph-replay
    // segments (~50 ms).  Threshold restored to 262144; graphs win at sizes
    // beyond the fused sweet spot.
    // PYQCU_MG_FUSED_COARSE=0 forces the ordinary iterative coarse solve
    // instead of the fused cooperative kernel.  The fused kernel restarts its
    // BiCGStab from x=0 on every V-cycle; the ordinary path warm-starts from
    // the previous coarse solution (st.has_solution).  At the production
    // 16^3x32 c64 coarsest size (vec_sz=98304) the fused kernel costs ~52 ms
    // per V-cycle (88% of the V-cycle), so the warm-started path is worth
    // measuring.
    static const bool fused_coarse_disabled = []() {
      const char *value = std::getenv("PYQCU_MG_FUSED_COARSE");
      return value != nullptr && std::atoi(value) == 0;
    }();
    if (!fused_coarse_disabled && lev == num_levels - 1 &&
        st.vec_sz < 262144 && !mg_multi) {
      // Fused single-launch coarse solve.  dev87: with multiple ranks,
      // cooperative grid.sync combined with MPI triggers illegal access on this
      // platform (measured np=2 crash), so fall back to the normal iterative
      // path; single-rank semantics unchanged.
      st.has_solution = coarse_solve_fused(lev);
      // On breakdown coarse_solve_fused() has already dropped x to zero;
      // forcing a cold solve on the next V-cycle avoids warm-starting from a
      // state whose Krylov recurrence was interrupted.
      return rn;
    }

    // ---- Patch _lat_4dim_ for this level ----
    // The BiStabCG kernels use device_vals[_lat_4dim_] as the site-count
    // stride.  For coarse levels the volume differs, so patch it.
    // Restore the immediate parent, not a cached fine-level volume: recursive
    // V-cycles enter this function with the parent's patch already installed.
    // Restoring the fine volume after a child solve makes the parent's post
    // smoother iterate with the wrong site count and overrun its vectors.
    T parent_lat_4dim = (T)levels[lev - 1].vol;
    LatticeComplex<T> coarse_vol_val((T)(st.vec_sz / _LAT_SC_), 0.0);
    // dev84 SYNC DIET: async H2D on S orders before all later S work — no sync
    checkCudaErrors(cudaMemcpyAsync(&dv[_lat_4dim_], &coarse_vol_val,
        sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));

    // Block-Jacobi coarse preconditioner: build M^-1 before any graph
    // capture so the captured iteration sees a stable device pointer.
    ensure_coarse_jacobi(lev);
    // dev84: capture the SEG-iteration graph BEFORE any other ops this entry
    // (capture scope must contain only the iteration kernels).  MR uses a
    // different recurrence and therefore bypasses the BiStabCG graph.
    if (!use_mr_smoother && !use_chebyshev_smoother)
      coarse_graph_ensure(lev);

    // ---- Init ----
    // 2026-08-22 dev84 WARM START: intermediate/coarse levels reuse the previous
    // solution between consecutive V-cycles as the initial guess (same A_c,
    // different RHS). The coarse residual changes slowly between adjacent
    // corrections; starting from zero requires ~100 coarse iterations per round
    // (dev84 measured 19 V-cycles totaling 2665ms coarse iteration overhead);
    // warm start cuts the per-round coarse solve cost to tens of iterations.
    // The first round (has_solution=false) keeps the original x=0 semantics.
    // dev84 SYNC DIET: all launches execute in order on S, no sync needed midway.
    bool first_solve = !(st.r0_ref > (T)0);

    // Initial residual norm — dev84: only computed on this level's first solve
    // (host needs it to scale target=r0_ref·tol and the guard scalar
    // _diff2_tmp_); warm-start cycles reuse r0_ref directly, saving one D2H +
    // MPI_Barrier x2 (~3 syncs/V-cycle). Each sync on WSL2 is ~1ms.
    // Here take the norm of rhs (cold start x=0 => r=rhs).
    T r0 = 0;
    if (first_solve || !st.has_solution) {
      LatticeComplex<T> hc0;
      CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[_a_],(int)st.vec_sz,
          st.rhs,1,st.rhs,1,&dv[_send_tmp_]));
      checkCudaErrors(cudaMemcpyAsync(&hc0,&dv[_send_tmp_],sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToHost,set_ptr->streams[_a_]));
      mpi_reduction_barrier();
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      T g0=mpi_reduce_real(hc0.real());
      mpi_reduction_barrier(); r0 = sqrt(g0<0?0:g0);
    } else {
      r0 = st.r0_ref;
    }

    // Skip the coarse solve when the coarse RHS is already tiny: in fp32 the
    // target tol*r0 then falls below the achievable precision, the BiStabCG
    // scalars hit 0/0 and the solve returns NaN, poisoning the fine residual
    // (observed with coarse max_iter=200 at fine residual ~6e-6).  The fine
    // BiStabCG tail converges by itself from ~1e-5 down to atol.
    if (r0 < (T)1e-4) {
      // No usable coarse right-hand side.  CLEAR the coarse unknown as well:
      // the V-cycle always prolongs st.x, so leaving the previous (warm-start)
      // solution here injects a stale, arbitrarily large correction -- with the
      // Petrov-Galerkin pair that turned a skipped solve into a 5x residual
      // increase per V-cycle.
      zero_c(st.x, lev);
      st.has_solution = true;
      LatticeComplex<T> restore_vol(parent_lat_4dim, 0.0);
      checkCudaErrors(cudaMemcpyAsync(&dv[_lat_4dim_], &restore_vol,
          sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
      checkCudaErrors(cudaStreamSynchronize(S));
      return rn;
    }

    if(rank==0&&verbose){
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n "+std::to_string(lev)+":Norm of b:"+std::to_string(r0),rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n "+std::to_string(lev)+":Norm of r:"+std::to_string(r0),rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n "+std::to_string(lev)+":Norm of x0:0.000000",rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n "+std::to_string(lev)+":Starting Iterations",rank,true);
    }

    // ---- ONE-TIME TOP sync ----
    // dev84 SYNC DIET: all coarse-level work is launched on main stream S
    // (cublasH bound to S, cdot kernel also on S). The D2H of r0 has already
    // synchronized streams[_a_] in its branch. Only one S sync is kept here,
    // replacing the previous 5-stream full sync (WSL2 ~1ms each).
    checkCudaErrors(cudaStreamSynchronize(S));
    bool is_coarsest = (lev == num_levels-1);
    T tol_factor = levels[lev].tol;
    if (tol_factor <= 0) tol_factor = is_coarsest ? (T)1e-3 : (T)1e-2;
    // ==================================================================
    // dev84 ABSOLUTE-REFERENCED TARGET: with warm starts the incoming ||r||
    // shrinks cycle over cycle, so a purely relative target chases an
    // ever-smaller bar and nearly every solve ran to max_iter (measured:
    // ~200/200 coarse iters on most V-cycles even after warm starting).
    // Anchor the bar to the FIRST solve's ||r||: later (warm) cycles exit as
    // soon as they are as accurate as the first one was required to be.
    // ==================================================================
    if (!(st.r0_ref > (T)0)) st.r0_ref = r0;
    T target = tol_factor * st.r0_ref;
    int idx = 0;
    LatticeComplex<T> one(1,0);
    // rn tracks the PREVIOUS check's residual for the explosion guard.
    rn = r0;

    // ==================================================================
    // dev84 SYNC-FREE GUARDED-BiCGStab COARSE SOLVE: nvprof on this box shows
    // EVERY host↔device round-trip costs ~0.5–40 ms (WSL2 hypervisor thunk;
    // 4248 cudaStreamSynchronize = 6.1 s, 3266 cudaMemcpyAsync = 2.1 s in one
    // solve), while a coarse iteration is only ~75 µs of launches.  We run a
    // FIXED step count with ZERO host reads, relying on
    //   a) guarded scalar kernels (mg_give_1beta/1alpha/1omega): the coarse
    //      operator is γ5-Hermitian — plain CG DIVERGES there (measured:
    //      residual 6084 vs ‖rhs‖≈878 after 200 steps) — BiCGStab stays, but
    //      its ρ→0 breakdown past convergence must be clamped to β=0/α=0/ω=0
    //      instead of NaN,
    //   b) the outer fine-level true-residual restart guard,
    //   c) one block-level residual check after each fixed segment.
    // ==================================================================
    {
      // problem-scale stash for the guards: ‖b‖² (units of every ⟨·,·⟩)
      LatticeComplex<T> sc(st.r0_ref * st.r0_ref, 0.0);
      checkCudaErrors(cudaMemcpyAsync(&dv[_diff2_tmp_], &sc,
          sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));
    }
    // warm start: r = rhs − A_c·x with CURRENT x; cold: x=0 ⇒ r=rhs
    if (!st.has_solution) {
      zero_c(st.x, lev);
      copy_c(st.r, st.rhs, lev);
    } else {
      copy_c(st.r, st.rhs, lev);
      coarse_dslash_op(set_ptr->device_vec0, st.x, lev);
      LatticeComplex<T> mone_ws(-1.0, 0.0);
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, (int)st.vec_sz, &mone_ws,
          set_ptr->device_vec0, 1, st.r, 1));
    }
    copy_c(st.r_tilde, st.r, lev);
    zero_c(st.p, lev); zero_c(st.v, lev); zero_c(st.s, lev); zero_c(st.t, lev);
    {
      LatticeComplex<T> z(0,0);
      checkCudaErrors(cudaMemcpyAsync(&dv[_rho_],&z,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
      checkCudaErrors(cudaMemcpyAsync(&dv[_rho_prev_],&one,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
      checkCudaErrors(cudaMemcpyAsync(&dv[_alpha_],&one,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
      checkCudaErrors(cudaMemcpyAsync(&dv[_omega_],&one,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
    }

    const bool warm = st.has_solution;

    auto ci0=std::chrono::high_resolution_clock::now();
    if (is_coarsest) {
      // ---- segment-replay solve: GRAPH_SEG iterations per host check ----
      // dev84: one check per segment — graph replay compresses 8 iterations into
      // 1 launch, keeping the queue shallow; check sync drops from ~40-500ms to
      // millisecond level on this box; convergence semantics match r5
      // (target=r0_ref·tol, discard x_c on blow-up).
      int done = 0;
      while (done < st.max_iter) {
        // Honor per-level max_iter even when it is smaller than the graph
        // segment.  The old code always ran a full GRAPH_SEG=8 before the
        // first check, so --coarse-max-iter 5 still did 8 iterations per
        // V-cycle (measured: coarse_iters=256 with 32 V-cycles).
        const int segment = std::min(GRAPH_SEG, st.max_iter - done);
        coarse_graph_run(lev, segment);
        done += segment; idx = done;
        auto ck0=std::chrono::high_resolution_clock::now();
        T rn_new = coarse_resid_norm(lev);
        auto ck1=std::chrono::high_resolution_clock::now();
        prof_check_ms += std::chrono::duration<double,std::milli>(ck1-ck0).count();
        prof_n_checks++;
        if (!std::isfinite(rn_new) || rn_new > (T)1e4 * rn) {
          rn = rn_new; st.has_solution = false; zero_c(st.x, lev); break;
        }
        rn = rn_new;
        if (rn < target) break;
      }
      if(rank==0&&verbose){
        std::ostringstream bm;
        bm<<"PYQCU::SOLVER::MULTIGRID::\n B-"<<lev<<"-bicg it "<<idx
          <<": Residual = "<<std::scientific<<rn<<" (target "<<target<<")";
        log_write<T>(bm.str(),rank,true);
      }
    } else {
      // ---- Inner level: pre-smooth → recursive cycle(s) → post-smooth ----
      // The requested cycle controls only the coarse correction pattern.
      // Every correction helper recomputes the parent residual and resets its
      // BiStabCG state, so W/F can safely apply more than one correction.
      // The inner level is a SMOOTHER, not a standalone solve: a small fixed
      // number of pre/post steps is what a V-cycle wants (QUDA nu_pre/nu_post
      // is 2-4).  The historical ``warm ? 64 : max_iter`` step counts made
      // one 3-level V-cycle apply 64 (warm) or 200 (cold) coarse dslash
      // operators at level 1 -- more than the fused coarsest solve it was
      // meant to replace, so 3-level MG could never win.
      // slot semantics: <0 = explicitly zero pre-smoothing (QUDA nu_pre=0),
      // 0 = unset/legacy default of 4, >0 = that many steps.
      int mu_pre = set_ptr->host_params[_MG_MU_PRE_];
      if (mu_pre < 0) mu_pre = 0;
      else if (mu_pre == 0) mu_pre = 4;
      const int steps = 2 * mu_pre;
      const int pre = steps / 2, post = steps - pre;
      idx = steps;
      coarse_smoother_run(lev, pre);
      if (requested_kind == MgCycleKind::K) {
        k_cycle_correction(lev);
      } else if (requested_kind == MgCycleKind::W) {
        coarse_correction(lev, MgCycleKind::W);
        coarse_correction(lev, MgCycleKind::W);
      } else if (requested_kind == MgCycleKind::F) {
        coarse_correction(lev, MgCycleKind::F);
        coarse_correction(lev, MgCycleKind::V);
      } else {
        coarse_correction(lev, MgCycleKind::V);
      }
      coarse_smoother_run(lev, post);
    }
    auto ci1=std::chrono::high_resolution_clock::now();
    prof_coarse_solve_ms += std::chrono::duration<double,std::milli>(ci1-ci0).count();

    // dev84: record that this level has a solution, warm-start next V-cycle
    st.has_solution = true;
    prof_n_coarse_iters += idx;

    // ---- Restore _lat_4dim_ ----
    // dev84 SYNC DIET: async H2D on S -- subsequent kernels are ordered on the same stream, no sync needed
    LatticeComplex<T> restore_vol(parent_lat_4dim, 0.0);
    checkCudaErrors(cudaMemcpyAsync(&dv[_lat_4dim_], &restore_vol,
        sizeof(LatticeComplex<T>), cudaMemcpyHostToDevice, S));

    return rn;
  }

  // ==================================================================
  // Initialize solver with fine-level data.
  // ==================================================================
  void init(void*_fo,void*_fi,void*_g,void*_ce,void*_co,void*_cei,void*_coi){
    fermion_out_eo=_fo;fermion_in_eo=_fi;gauge=_g;
    clover_ee=_ce;clover_oo=_co;clover_ee_inv=_cei;clover_oo_inv=_coi;
    clover_dslash_ee.init(clover_ee);clover_dslash_oo.init(clover_oo);
    clover_dslash_ee_inv.init(clover_ee_inv);clover_dslash_oo_inv.init(clover_oo_inv);

    // The physical Clover term is block diagonal in the two six-spin sectors,
    // but callers may also supply arbitrary 12x12 matrices.  Probe the two
    // matrices used by the fine Schur dslash once per solve and only select
    // the six-by-six kernels after every off-block entry has been proven zero.
    // NOTE (2026-12-16): binding compact 36-complex fine Clover copies here
    // gave only -2%..+0.3% (noise) with c64 residual drift and +764 MB at L48;
    // kept the full block-diagonal buffers.  Persistent MG workspace reuse is
    // the recommended memory-pool follow-up (logs/v202612162330.txt).
    fine_clover_block_diagonal_ = clover_schur_matrices_block_diagonal(
        clover_ee_inv, clover_oo, set_ptr);
    clover_dslash_ee_inv.block_diagonal_ = fine_clover_block_diagonal_;
    clover_dslash_oo.block_diagonal_ = fine_clover_block_diagonal_;
    if (verbose && rank == 0) {
      std::cout << "PYQCU::QCU::MULTIGRID::\n fine Clover 6x6 layout: "
                << (fine_clover_block_diagonal_ ? "enabled" : "generic")
                << std::endl;
    }
    parse_params();
    sap.give(set_ptr);

    // Multi-rank (multi-GPU) mode: 4D process grid != 1x1x1x1.  Coarse dslash
    // and coarse dots then dispatch to the MPI paths (Allgather + Allreduce).
    mg_multi = !(set_ptr->host_params[_GRID_X_] == 1 &&
                 set_ptr->host_params[_GRID_Y_] == 1 &&
                 set_ptr->host_params[_GRID_Z_] == 1 &&
                 set_ptr->host_params[_GRID_T_] == 1);

    // A heterogeneous hierarchy owns its coarse vectors in their declared
    // precision.  The enclosing T still owns the physical fine operator and
    // all level-0 buffers; transitions perform explicit casts at their API
    // boundary.  Keeping this allocation separate prevents the old
    // MgLevelState<T> helpers from accidentally treating float storage as
    // double (or vice versa).
    if (mixed_precision) {
      mixed_levels = new MgLevelStateAny[num_levels];
      for (int lev = 1; lev < num_levels; ++lev) {
        mixed_levels[lev].max_iter = levels[lev].max_iter;
        mixed_levels[lev].num_restart = levels[lev].num_restart;
        mixed_levels[lev].tol = static_cast<double>(levels[lev].tol);
        if (level_data_type[lev] == _LAT_C64_) {
          mixed_levels[lev].alloc<float>(levels[lev].dof, levels[lev].X,
              levels[lev].Y, levels[lev].Z, levels[lev].Lt, set_ptr->stream);
        } else {
          mixed_levels[lev].alloc<double>(levels[lev].dof, levels[lev].X,
              levels[lev].Y, levels[lev].Z, levels[lev].Lt, set_ptr->stream);
        }
      }
    }
    if (mg_multi) {
      for (int lev = 1; lev < num_levels; ++lev)
        init_coarse_exchange(lev, level_data_type[lev], levels[lev].dof,
                             levels[lev].X, levels[lev].Y, levels[lev].Z,
                             levels[lev].Lt);
    }
    if (mg_multi && rank == 0 && verbose) {
      log_write<T>("PYQCU::QCU::MULTIGRID::\n MG_MULTI_RANK: process grid ["+
        std::to_string(set_ptr->host_params[_GRID_X_])+","+
        std::to_string(set_ptr->host_params[_GRID_Y_])+","+
        std::to_string(set_ptr->host_params[_GRID_Z_])+","+
        std::to_string(set_ptr->host_params[_GRID_T_])+"] — coarse MPI paths active",
        rank, true);
    }

    // Set up parity-split pointers (even/odd parts of fermion buffers)
    b_e=fermion_in_eo;
    b_o=static_cast<LatticeComplex<T>*>(fermion_in_eo)+set_ptr->lat_4dim_SC;
    x_o=static_cast<LatticeComplex<T>*>(fermion_out_eo)+set_ptr->lat_4dim_SC;
    // dev87 S3: warm start -- when params[_MG_USE_INIT_GUESS_]!=0 skip zeroing
    // and use the solution pre-filled by the caller in the odd half of
    // fermion_out as x0 (matching QUDA use_init_guess).
    if(set_ptr->host_params[_MG_USE_INIT_GUESS_]){
      if(rank==0&&verbose)
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n INIT_GUESS: x_o seeded from fermion_out",rank,true);
    } else {
      checkCudaErrors(cudaMemsetAsync(x_o,0,set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>),set_ptr->stream));
    }

    // Allocate level-0 BiStabCG working vectors (parity-split layout)
    size_t sc=set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>);
    checkCudaErrors(cudaMallocAsync(&b__o,sc,set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&r0,sc,set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&rt0,sc,set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&p0,sc,set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&v0,sc,set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&s0,sc,set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&t0,sc,set_ptr->stream));

    // dev84: zero-copy staging for scalar host reads (see coarse_resid_norm)
    checkCudaErrors(cudaHostAlloc(&check_host, 4*sizeof(LatticeComplex<T>),
        cudaHostAllocMapped));
    checkCudaErrors(cudaHostGetDevicePointer(&check_dev, check_host, 0));

    // Full-site residual, parity staging and odd correction are lazy: the
    // ordinary parity-Schur path never touches them unless a 50-iteration
    // reliable update or a coarse correction actually runs.
    checkCudaErrors(cudaMallocAsync(&coarse_partials,
        1024 * sizeof(LatticeComplex<T>), set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(&coarse_breakdown, sizeof(int),
                                    set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(
        &fine_dot_pair_partials,
        2 * 1024 * sizeof(LatticeComplex<T>), set_ptr->stream));
    checkCudaErrors(cudaMallocAsync(
        reinterpret_cast<void **>(&fine_dot_pair_counter),
        sizeof(unsigned int), set_ptr->stream));
    checkCudaErrors(cudaMemsetAsync(
        fine_dot_pair_counter, 0, sizeof(unsigned int), set_ptr->stream));

    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));

    // Wire level 0 to the ODD-site (Schur) working vectors — this matches
    // pyqcu/solver/_multigrid.py with support_parity=True and is consistent
    // with applyCloverBistabCgDslashQcu (the parity-preconditioned Clover dslash
    // S·v = D_oo·v - k^2·H_oe·D_ee^{-1}·H_eo·v).
    // x_o is the odd part of the output buffer (fermion_out_eo + lat_4dim_SC).
    levels[0].x=x_o; levels[0].rhs=b__o; levels[0].r=r0; levels[0].r_tilde=rt0;
    levels[0].p=p0; levels[0].v=v0; levels[0].s=s0; levels[0].t=t0;
    levels[0].owned=false;
    levels[0].is_fullsite=false;
    // Level 0 Lt is HALVED in parse_params (parity odd-lattice T/2).
    // Coarse levels are the coarsened odd-lattice (is_fullsite=false).

    // The mixed-precision path uses one type-erased accessor for every level.
    // Level 0 still lives in the enclosing T-typed buffers, so install a
    // non-owning alias rather than allocating a second fine Krylov state (or
    // allowing mixed_levels[0] to remain a null placeholder).
    if (mixed_precision) {
      MgLevelStateAny &fine_any = mixed_levels[0];
      fine_any.x = levels[0].x;
      fine_any.rhs = levels[0].rhs;
      fine_any.r = levels[0].r;
      fine_any.r_tilde = levels[0].r_tilde;
      fine_any.p = levels[0].p;
      fine_any.v = levels[0].v;
      fine_any.s = levels[0].s;
      fine_any.t = levels[0].t;
      fine_any.data_type = level_data_type[0];
      fine_any.dof = levels[0].dof;
      fine_any.X = levels[0].X;
      fine_any.Y = levels[0].Y;
      fine_any.Z = levels[0].Z;
      fine_any.Lt = levels[0].Lt;
      fine_any.vol = levels[0].vol;
      fine_any.vec_sz = levels[0].vec_sz;
      fine_any.elem_bytes = sizeof(LatticeComplex<T>);
      fine_any.max_iter = max_iter;
      fine_any.num_restart = num_restart;
      fine_any.tol = static_cast<double>(atol);
      fine_any.owned = false;
    }

    setup_fine64();

    if(rank==0){
      std::ostringstream oss;
      oss<<"PYQCU::QCU::MULTIGRID::\n MG_INIT_COMPLETE: "<<num_levels
         <<" levels, Lt_full="<<Lt_full
         <<", num_restart="<<num_restart
         <<", smoother="<<(use_chebyshev_smoother ? "Chebyshev" :
                           (use_mr_smoother ? "MR" : "CG"))
         <<", cycle="<<(cycle_kind == MgCycleKind::W ? "W" :
                        (cycle_kind == MgCycleKind::F ? "F" :
                         (cycle_kind == MgCycleKind::K ? "K" : "V")));
      log_write<T>(oss.str(),rank,true);
    }
  }

  // ==================================================================
  // Main solve — FULL-operator BiStabCG at level 0 with V-cycle corrections.
  //
  // This matches pyqcu/solver/_multigrid.py with support_parity=False:
  //   * level 0 solves the FULL Clover-Wilson operator D·x = b on full-site
  //     vectors [sc, X, Y, Z, T]  (NOT the even-odd preconditioned Schur
  //     complement — the coarse space captures the low modes of D much better
  //     than those of the Schur-complement operator, so the V-cycle correction
  //     actually reduces the iteration count).
  //   * input/output is parity-split (consistent with applyCloverBistabCgQcu):
  //     b_eo is first combined into a full-site RHS, and the final full-site
  //     solution is split back into parity-split output.
  // ==================================================================
  // ==================================================================
  // Main solve — SCHUR (parity-preconditioned) level-0 BiStabCG with
  // recursive V-cycle coarse corrections.
  //
  // Solves  S·x_o = b__o  where  S = D_oo - k^2·H_oe·D_ee^{-1}·H_eo
  // and     b__o = b_o + k·H_oe·D_ee^{-1}·b_e.
  // The level-0 dslash (fine_dslash_op) is exactly applyCloverBistabCgDslashQcu,
  // so the solver is consistent with the Clover BiStabCG reference.
  //
  // The coarse space is built from the Schur operator's own null vectors
  // (capturing S's low modes, which differ from the full operator D's low
  // modes — this is why the previous full-D-based coarse space was ineffective).
  // V-cycle: restrict the SCHUR residual directly, solve the coarse operator
  // A_c = P^T S P (33-tensor stencil), prolong, add to x_o, recompute the
  // Schur residual, and reset the BiStabCG state.
  // ==================================================================
  // ==================================================================
  // BiCGStab(L) on the fine Schur complement.
  //
  // This is the Sleijpen--Fokkema recurrence with a fixed L=2 MR
  // polynomial.  The BiCG part constructs r_0,r_1,r_2 and u_0,u_1,u_2;
  // the MR part solves (R^H R) gamma = R^H r_0, R=[r_1,r_2], then applies
  // x <- x + gamma_0 r_0 + gamma_1 r_1 and
  // r_0 <- r_0 - gamma_0 r_1 - gamma_1 r_2.
  //
  // The short recurrence uses the same Schur operator and MPI-aware dot
  // product as run().  Every eighth cycle recomputes the true residual and
  // restarts the polynomial, bounding fp32 cancellation drift.  A singular
  // Gram block is a numerical breakdown, so the partial state is discarded
  // and the validated BiCGStab implementation is used as a fallback.
  // ==================================================================
  // ------------------------------------------------------------------
  // CG with multigrid preconditioning (QUDA's default pairing).
  //
  // Why CG and not BiCGStab: CG on the gamma5-Hermitian Clover operator keeps
  // its search direction valid when the preconditioner changes, so a V-cycle
  // inserted between iterations only moves the residual.  BiCGStab is a short
  // non-symmetric recurrence and has to reset its Krylov space after every
  // correction, which cost more than the correction gained (measured on
  // 8^3x16 c128 + stout + 1e-9: BiCGStab+MG 93 iterations vs fine-only 72,
  // while QUDA's CG+MG converges in 28).
  //
  // Preconditioned CG: solve S x = b, M^-1 approximated by one V-cycle.
  //   r = b - S x; z = M^-1 r; p = z
  //   loop: q = S p; alpha = <r,z>/<p,q>; x += alpha p; r -= alpha q
  //         z = M^-1 r; beta = <r_new,z_new>/<r,z>; p = z + beta p
  // The preconditioner application needs three scratch vectors, which the odd
  // level already owns (device_vec0/1/2 are the fine dslash temporaries).
  void run_cg_mg() {
    // ==================================================================
    // FAIL-CLOSED: do not run CG on this operator.
    //
    // Dense spectrum measured on 2x2x2x4 (2026-12-05, job 74931034):
    //
    //     |S - g5 S^dag g5| / |S|  = 4.24e-08   (S IS gamma5-Hermitian)
    //     |S - S^dag|     / |S|   = 3.87e-01   (but NOT Hermitian)
    //     eig(g5 S):  min = -1.243731,  max = +1.244085
    //
    // g5*S is therefore Hermitian but INDEFINITE -- its spectrum straddles
    // zero.  CG requires positive definiteness: <p, A p> must stay > 0.
    // On this operator the CG scalars invert sign, and the measured
    // behaviour is exactly that (job 74929470):
    //
    //     it=0  rz=-369.4  pq=-59.5   |r|^2 122046
    //     it=1  rz=-425.8  pq=-1229   |r|^2 679732   (grew 5.6x)
    //
    // so the iteration never converges.  Refusing the request is the only
    // correct outcome; a silently-wrong solve is worse than an error.
    //
    // The correct algorithm classes are:
    //   Hermitian indefinite  -> MINRES / GCR
    //   non-Hermitian         -> BiCGStab / FGMRES / GCR
    // Both are already available: run_fgmres(), run_ca_gcr(), run_bicgstab_l().
    // Measured on 8^3x16 c64 atol=1e-6 (job 74931419), outer iterations:
    //   fine-only BiCGStab 63 | BiCGStab+MG 58 | FGMRES+MG 24 | CA-GCR+MG 12
    // ==================================================================
    if (rank == 0) {
      log_write<T>(
          "PYQCU::SOLVER::MULTIGRID::\n _MG_MODE_CG_ is not supported: the "
          "Clover Schur complement is gamma5-Hermitian but INDEFINITE "
          "(eig(g5 S) in [-1.244, +1.244]), so CG cannot converge. "
          "Use _MG_MODE_FGMRES_ (FGMRES) or _MG_MODE_CA_GCR_ instead. "
          "The solve is being skipped; the output holds the initial guess.",
          rank, true);
    }
    // No exception: this runs inside a C ABI entry point that has no
    // try/catch, so throwing here would cross the boundary and terminate the
    // process instead of reaching Python.  Returning without iterating leaves
    // the caller's x untouched; the independent true-residual check then
    // reports a genuine FAIL, which is the honest outcome for an unsupported
    // configuration.
    solve_time_ms = 0;
    return;

    // ---- Unreachable below: kept as the record of what was tried. ----
    // If a positive-definite Hermitian form of S is ever found (e.g. by
    // solving the normal equations S^dag S x = S^dag b, at the cost of
    // squaring the condition number), this body is the starting point.
    auto t0 = std::chrono::high_resolution_clock::now();
    auto &st = levels[0];
    cudaStream_t S = set_ptr->stream;
    auto n = static_cast<int>(st.vec_sz);
    const int n_sites = static_cast<int>(st.vec_sz / _LAT_SC_);
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);

    setup_b__o();
    checkCudaErrors(cudaStreamSynchronize(S));

    // ------------------------------------------------------------------
    // gamma5-Hermitian CG.
    //
    // The level-0 Schur complement S = D_oo - k^2 H_oe D_ee^-1 H_eo is only
    // gamma5-Hermitian:
    //
    //       S^dag = gamma5 S gamma5 ,        gamma5 = diag(+1,+1,-1,-1)
    //
    // with gamma5^2 = 1 and gamma5^dag = gamma5 (Euclidean gamma matrices in
    // the DeGrand-Rossi basis used by pyqcu/lattice; verified: gamma5 is
    // exactly the spin-diagonal sign matrix).  The guarded-BiCGStab note at the
    // top of this class records what happens if CG is applied to S directly:
    // it DIVERGES (measured 16x32x32x48: residual 6084 vs ||rhs||~878 after
    // 200 steps), because <p, S p> is not real-positive.
    //
    // Left-multiplying S x = b by gamma5 gives the Hermitian system
    //
    //       A x = g ,   A := gamma5 S ,   g := gamma5 b ,
    //
    // and A^dag = S^dag gamma5 = gamma5 S gamma5 gamma5 = gamma5 S = A, so A
    // is Hermitian.  **The unknown is unchanged** -- CG iterates directly on
    // the physical x; only the operator and the right-hand side carry gamma5.
    // (An earlier revision wrapped x in y = gamma5 x; that was wrong algebra:
    // it solves gamma5 S gamma5 y = gamma5 b, i.e. S^dag y = gamma5 b, not
    // S x = b.)
    // ------------------------------------------------------------------
    const dim3 g5_grid(vector_grid(static_cast<size_t>(n_sites) * _LAT_SC_));

    if (!set_ptr->host_params[_MG_USE_INIT_GUESS_]) {
      checkCudaErrors(cudaMemsetAsync(st.x, 0, st.vec_sz * sizeof(LatticeComplex<T>), S));
    }
    // r = g - A x = gamma5 (b - S x)
    fine_dslash_op(set_ptr->device_vec0, st.x);
    checkCudaErrors(cudaStreamSynchronize(S));
    bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
        st.rhs, set_ptr->device_vec0, st.r, dv);
    checkCudaErrors(cudaStreamSynchronize(S));
    const T bnorm2 = fine_dot_host(st.rhs, st.rhs, n).real();
    const T bnorm = std::sqrt(bnorm2 > (T)0 ? bnorm2 : (T)1);
    const T target = atol * bnorm;
    // gamma5 is an exact sign flip, so ||r|| is identical before and after.
    mg_apply_gamma5_inplace<T><<<g5_grid, runtime_block_size(), 0, S>>>(
        static_cast<LatticeComplex<T> *>(st.r), n_sites);

    // z = M^-1 r via one V-cycle, wrapped so that it approximates A^-1.
    //
    // The V-cycle hierarchy approximates S^-1: its coarse operator is the
    // Galerkin projection of the *Schur* operator and its smoother iterates
    // with S.  CG runs on A = gamma5 S, and
    //       A^-1 = (gamma5 S)^-1 = S^-1 gamma5 ,
    // so the preconditioner is  M_A^-1 v = V-cycle(gamma5 v): one gamma5 on
    // the INPUT, none on the output.
    //
    // M_A^-1 must be Hermitian for PCG:
    //       (S^-1 gamma5)^dag = gamma5 (S^dag)^-1
    //                         = gamma5 (gamma5 S^-1 gamma5)   [S^dag = g5 S g5]
    //                         = S^-1 gamma5 .
    //
    // r_in must survive (the CG loop still needs it), so the flipped vector
    // goes through device_vec2 rather than in place.
    auto precondition = [&](void *z_out, void *r_in) {
      mg_apply_gamma5<T><<<g5_grid, runtime_block_size(), 0, S>>>(
          static_cast<LatticeComplex<T> *>(set_ptr->device_vec2),
          static_cast<const LatticeComplex<T> *>(r_in), n_sites);
      restrict_op(levels[1].rhs, set_ptr->device_vec2, 0);
      zero_c(levels[1].x, 1);
      levels[1].has_solution = false;
      levels[1].r0_ref = (T)0;
      v_cycle(1, cycle_kind);
      // prolong_op writes straight into z_out; the parity-split e_odd_buf is
      // only needed by run()'s in-loop correction, which reconstructs the even
      // half before adding.  Do not allocate it here.
      prolong_op(z_out, levels[1].x, 0);
      checkCudaErrors(cudaStreamSynchronize(S));
      if (rank == 0 && std::getenv("PYQCU_CG_DEBUG") != nullptr) {
        const T nx = fine_dot_host(levels[1].x, levels[1].x,
                                   static_cast<int>(levels[1].vec_sz)).real();
        const T nz = fine_dot_host(z_out, z_out,
                                   static_cast<int>(st.vec_sz)).real();
        const T nr = fine_dot_host(r_in, r_in,
                                   static_cast<int>(st.vec_sz)).real();
        const T ncr = fine_dot_host(levels[1].rhs, levels[1].rhs,
                                    static_cast<int>(levels[1].vec_sz)).real();
        log_write<T>(std::string("CG_PRECOND |x_c|^2=") +
                     std::to_string((double)nx) + " |z|^2=" +
                     std::to_string((double)nz) + " |r_in|^2=" +
                     std::to_string((double)nr) + " |rhs_c|^2=" +
                     std::to_string((double)ncr) + " has_sol=" +
                     std::to_string((int)levels[1].has_solution) +
                     " cmi=" + std::to_string(levels[1].max_iter) +
                     " ctol=" + std::to_string((double)levels[1].tol) +
                     " cvec=" + std::to_string((long long)levels[1].vec_sz) +
                     " dof=" + std::to_string(levels[1].dof), rank, true);
      }
    };

    const LatticeComplex<T> one(1, 0);
    precondition(st.v, st.r);
    copy_c(st.p, st.v, 0);
    T rz = fine_dot_host(st.r, st.v, n).real();

    int it = 0;
    T rnorm = std::sqrt(fine_dot_host(st.r, st.r, n).real());
    conv_history.clear();
    conv_history.push_back(rnorm);
    while (it < max_iter && rnorm > target) {
      // q = A p = gamma5 * (S p): the gamma5 multiply is what makes <p,q>
      // positive for a positive-definite S.
      fine_dslash_op(set_ptr->device_vec0, st.p);
      checkCudaErrors(cudaStreamSynchronize(S));
      mg_apply_gamma5_inplace<T><<<g5_grid, runtime_block_size(), 0, S>>>(
          static_cast<LatticeComplex<T> *>(set_ptr->device_vec0), n_sites);
      checkCudaErrors(cudaStreamSynchronize(S));
      const T pq = fine_dot_host(st.p, set_ptr->device_vec0, n).real();
      if (rank == 0 && it < 3 && std::getenv("PYQCU_CG_DEBUG") != nullptr) {
        const T rn2 = fine_dot_host(st.r, st.r, n).real();
        const T pn2 = fine_dot_host(st.p, st.p, n).real();
        const T qn2 = fine_dot_host(set_ptr->device_vec0,
                                    set_ptr->device_vec0, n).real();
        log_write<T>(std::string("CG_ITER it=") + std::to_string(it) +
                     " rz=" + std::to_string((double)rz) +
                     " pq=" + std::to_string((double)pq) +
                     " alpha=" + std::to_string((double)(rz / pq)) +
                     " |r|^2=" + std::to_string((double)rn2) +
                     " |p|^2=" + std::to_string((double)pn2) +
                     " |q|^2=" + std::to_string((double)qn2), rank, true);
      }
      if (!(std::isfinite((double)pq)) || std::fabs((double)pq) < 1e-300) {
        if (rank == 0)
          log_write<T>(std::string("CG+MG break: pq=") +
                       std::to_string((double)pq) + " rz=" +
                       std::to_string((double)rz), rank, true);
        break;
      }
      const LatticeComplex<T> alpha(rz / pq, 0);
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &alpha, st.p, 1, st.x, 1));
      const LatticeComplex<T> neg_alpha(-rz / pq, 0);
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_alpha,
                                  set_ptr->device_vec0, 1, st.r, 1));
      checkCudaErrors(cudaStreamSynchronize(S));

      precondition(st.v, st.r);
      const T rz_new = fine_dot_host(st.r, st.v, n).real();
      const LatticeComplex<T> beta(
          (std::fabs((double)rz) > 1e-300) ? rz_new / rz : (T)0, 0);
      CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &beta, st.p, 1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &one, st.v, 1, st.p, 1));
      rz = rz_new;
      ++it;
      rnorm = std::sqrt(fine_dot_host(st.r, st.r, n).real());
      conv_history.push_back(rnorm);
    }

    // st.x already holds the physical odd solution x: the CG system is
    // A x = gamma5 b with the SAME unknown as S x = b, so no transform back.
    recover_x_e();
    checkCudaErrors(cudaStreamSynchronize(S));

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
    solve_time_ms = elapsed_ms;
    // There is no per-solve iteration member on this class; the caller reads
    // the count through getCloverBistabCgIterationsQcu, which reports the
    // kernel-side counter.  Record it in the log so the value is visible.
    if (rank == 0 && verbose) {
      std::ostringstream msg;
      msg << "PYQCU::SOLVER::MULTIGRID::\n CG+MG stop: it=" << it
          << " |r|=" << std::scientific << rnorm << " target=" << target
          << " max_iter=" << max_iter << " levels=" << num_levels
          << " solver_mode=" << solver_mode;
      log_write<T>(msg.str(), rank, true);
    }
  }

  // BiCGStab(L) on the fine Schur complement WITHOUT an MG outer loop.
  //
  // Do not expect this path to benefit much from the V-cycle.  Measured
  // 8^3x16 c128 + stout + t-antiperiodic at atol=1e-9 (job 74933732):
  // fine-only 107 iterations, with MG 83 -- a 1.29x gain, versus 9.06x for
  // FGMRES+MG and 4.32x for CA-GCR+MG on the same configuration.  The reason
  // is structural, not a bug: BiCGStab's short recurrence has to reset its
  // Krylov space every time the preconditioner moves the residual, so most
  // of the correction is spent re-building directions it already had.
  // Use _MG_MODE_FGMRES_ or _MG_MODE_CA_GCR_ when the goal is fewer iterations.
  void run_bicgstab_l() {
    auto t0 = std::chrono::high_resolution_clock::now();
    auto &st = levels[0];
    cudaStream_t S = set_ptr->stream;
    const int n = static_cast<int>(st.vec_sz);
    const size_t bytes = st.vec_sz * sizeof(LatticeComplex<T>);
    const int L = 2;

    setup_b__o();
    checkCudaErrors(cudaStreamSynchronize(S));
    if (set_ptr->host_params[_MG_USE_INIT_GUESS_]) {
      fine_dslash_op(set_ptr->device_vec0, st.x);
      checkCudaErrors(cudaStreamSynchronize(S));
      bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
          st.rhs, set_ptr->device_vec0, st.r, set_ptr->device_vals);
    } else {
      checkCudaErrors(cudaMemsetAsync(st.x, 0, bytes, S));
      copy_c(st.r, st.rhs, 0);
    }
    checkCudaErrors(cudaStreamSynchronize(S));

    std::vector<void *> r(L + 1, nullptr), u(L + 1, nullptr);
    auto cleanup = [&]() {
      for (void *&p : r) mg_release_scratch(p, S);
      for (void *&p : u) mg_release_scratch(p, S);
    };
    for (size_t i = 0; i < r.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&r[i], bytes, S));
    for (size_t i = 0; i < u.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&u[i], bytes, S));
    checkCudaErrors(cudaMemcpyAsync(r[0], st.r, bytes,
                                    cudaMemcpyDeviceToDevice, S));
    for (int i = 1; i <= L; ++i) {
      checkCudaErrors(cudaMemsetAsync(r[i], 0, bytes, S));
      checkCudaErrors(cudaMemsetAsync(u[i], 0, bytes, S));
    }
    checkCudaErrors(cudaMemsetAsync(u[0], 0, bytes, S));
    checkCudaErrors(cudaStreamSynchronize(S));

    auto finite_complex = [](const std::complex<T> &z) {
      return std::isfinite(z.real()) && std::isfinite(z.imag());
    };
    auto near_zero = [](const std::complex<T> &z, T scale) {
      T s = scale > std::numeric_limits<T>::min()
                ? scale
                : std::numeric_limits<T>::min();
      return std::abs(z) <= (T)1e-13 * s;
    };
    auto norm = [&](void *v) {
      T value = fine_norm2_host(v, n);
      // Propagate NaN/Inf instead of clamping it to zero: the breakdown
      // guards test isfinite(rn), and a clamped NaN would masquerade as a
      // perfectly converged residual (final residual 0.0, poisoned x).
      if (!std::isfinite(value))
        return std::numeric_limits<T>::quiet_NaN();
      return sqrt(value > (T)0 ? value : (T)0);
    };

    T bnorm = norm(st.rhs);
    if (!std::isfinite(bnorm) || bnorm <= (T)1e-30) bnorm = (T)1;
    T dot_scale = bnorm * bnorm;
    if (!std::isfinite(dot_scale) ||
        dot_scale <= std::numeric_limits<T>::min())
      dot_scale = (T)1;
    T rn = norm(st.r);
    conv_history.clear();
    conv_history.push_back(rn);
    if (rn / bnorm < atol) {
      cleanup();
      checkCudaErrors(cudaStreamSynchronize(S));
      recover_x_e();
      checkCudaErrors(cudaStreamSynchronize(S));
      solve_time_ms = std::chrono::duration<double, std::milli>(
          std::chrono::high_resolution_clock::now() - t0).count();
      return;
    }

    // rho0 <- -omega*rho0 at the beginning of every L-step cycle.
    checkCudaErrors(cudaMemcpyAsync(st.r_tilde, r[0], bytes,
                                    cudaMemcpyDeviceToDevice, S));
    std::complex<T> rho0(1, 0), alpha(1, 0), omega(1, 0);
    int total = 0;
    int since_correction = 0;
    bool breakdown = false;
    std::string breakdown_detail;
    int consecutive_breakdowns = 0;
    // A bad shadow product or an ill-conditioned MR block can be transient in
    // finite precision.  Recompute the true residual and restart the short
    // recurrence a few times before resorting to the slower BiCGStab path.
    const int max_breakdown_restarts = 4;

    auto restart_from_true_residual = [&](const std::string &reason) {
      fine_dslash_op(set_ptr->device_vec0, st.x);
      checkCudaErrors(cudaStreamSynchronize(S));
      bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
          st.rhs, set_ptr->device_vec0, st.r, set_ptr->device_vals);
      checkCudaErrors(cudaStreamSynchronize(S));
      checkCudaErrors(cudaMemcpyAsync(r[0], st.r, bytes,
                                      cudaMemcpyDeviceToDevice, S));
      checkCudaErrors(cudaMemcpyAsync(st.r_tilde, st.r, bytes,
                                      cudaMemcpyDeviceToDevice, S));
      for (int i = 1; i <= L; ++i) {
        checkCudaErrors(cudaMemsetAsync(r[i], 0, bytes, S));
        checkCudaErrors(cudaMemsetAsync(u[i], 0, bytes, S));
      }
      checkCudaErrors(cudaMemsetAsync(u[0], 0, bytes, S));
      reset_bistabcg_state_l0();
      checkCudaErrors(cudaStreamSynchronize(S));
      rn = norm(r[0]);
      conv_history.push_back(rn);
      rho0 = std::complex<T>(1, 0);
      alpha = std::complex<T>(1, 0);
      omega = std::complex<T>(1, 0);
      if (rank == 0 && verbose) {
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n BiCGStabL reliable "
                     "restart (" + reason + "), residual=" +
                     std::to_string(static_cast<double>(rn)),
                     rank, true);
      }
    };

    for (int cycle = 0; total < max_iter && rn / bnorm >= atol; ++cycle) {
      rho0 *= -omega;
      std::string cycle_reason;
      bool cycle_bad = !finite_complex(rho0);
      if (cycle_bad) cycle_reason = "non-finite rho0";
      int cycle_steps = 0;
      // A final partial block is legal when max_iter is not a multiple of L.
      // The MR projection below must use exactly the vectors generated here;
      // using the fixed L=2 size would read an uninitialised r[2]/u[2] and
      // could also report more iterations than the caller allowed.
      const int block_L = std::min(L, max_iter - total);

      for (int j = 0; j < block_L && !cycle_bad; ++j) {
        cycle_steps = j + 1;
        std::complex<T> rho1 = fine_dot_host(st.r_tilde, r[j], n);
        if (!finite_complex(rho1) || near_zero(rho1, dot_scale) ||
            near_zero(rho0, dot_scale)) {
          cycle_bad = true;
          cycle_reason = !finite_complex(rho1) ? "non-finite rho1" :
                         (near_zero(rho0, dot_scale) ? "rho0 near zero" :
                                                        "rho1 near zero");
          break;
        }
        std::complex<T> beta = alpha * rho1 / rho0;
        if (!finite_complex(beta)) {
          cycle_bad = true;
          cycle_reason = "non-finite beta";
          break;
        }

        // u_i <- r_i - beta*u_i, i=0..j.
        for (int i = 0; i <= j; ++i) {
          LatticeComplex<T> minus_beta((T)-beta.real(), (T)-beta.imag());
          LatticeComplex<T> one(1, 0);
          CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &minus_beta,
                                      u[i], 1));
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &one, r[i], 1,
                                      u[i], 1));
        }
        fine_dslash_op(u[j + 1], u[j]);
        checkCudaErrors(cudaStreamSynchronize(S));

        std::complex<T> denom = fine_dot_host(st.r_tilde, u[j + 1], n);
        if (!finite_complex(denom) || near_zero(denom, dot_scale)) {
          cycle_bad = true;
          cycle_reason = !finite_complex(denom) ? "non-finite alpha denominator" :
                                                  "alpha denominator near zero";
          break;
        }
        alpha = rho1 / denom;
        if (!finite_complex(alpha)) {
          cycle_bad = true;
          cycle_reason = "non-finite alpha";
          break;
        }
        // BiCGStab(L) accumulates the BiCG component in x during each inner
        // step.  The short recurrence updates u[0] in every inner step, so
        // the current solution increment is alpha*u[0] (not alpha*u[j]).
        // Using u[j] here breaks the Sleijpen--Fokkema state relation between
        // the stored r/u sequences and the solution, and the following MR
        // polynomial is then applied to the wrong x.
        LatticeComplex<T> alpha_c((T)alpha.real(), (T)alpha.imag());
        CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &alpha_c,
                                    u[0], 1, st.x, 1));
        LatticeComplex<T> minus_alpha((T)-alpha.real(), (T)-alpha.imag());
        for (int i = 0; i <= j; ++i)
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &minus_alpha,
                                      u[i + 1], 1, r[i], 1));

        fine_dslash_op(r[j + 1], r[j]);
        checkCudaErrors(cudaStreamSynchronize(S));
        rho0 = rho1;
      }

      if (!cycle_bad) {
        // MR(block_L): Gram matrix of r_1..r_block_L and projection on r_0.
        std::vector<std::complex<T>> gram(block_L * block_L,
                                          std::complex<T>(0, 0));
        std::vector<std::complex<T>> rhs(block_L, std::complex<T>(0, 0));
        for (int i = 0; i < block_L; ++i) {
          rhs[i] = fine_dot_host(r[i + 1], r[0], n);
          for (int j = 0; j < block_L; ++j)
            gram[i * block_L + j] = fine_dot_host(r[i + 1], r[j + 1], n);
        }
        std::vector<std::complex<T>> gamma;
        if (!solve_small_system(gram, rhs, block_L, gamma)) {
          cycle_bad = true;
          cycle_reason = "singular MR Gram block";
        } else {
          if (gamma.size() != static_cast<size_t>(block_L) ||
              !finite_complex(gamma[block_L - 1])) {
            cycle_bad = true;
            cycle_reason = "non-finite MR coefficient";
          }
          if (!cycle_bad) {
            omega = gamma[block_L - 1];
            for (int i = 0; i < block_L; ++i) {
              LatticeComplex<T> gi((T)gamma[i].real(), (T)gamma[i].imag());
              LatticeComplex<T> minus_gi((T)-gamma[i].real(),
                                         (T)-gamma[i].imag());
              CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &gi,
                                          r[i], 1, st.x, 1));
              CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &minus_gi,
                                          r[i + 1], 1, r[0], 1));
              CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &minus_gi,
                                          u[i + 1], 1, u[0], 1));
            }
            checkCudaErrors(cudaMemcpyAsync(st.r, r[0], bytes,
                                            cudaMemcpyDeviceToDevice, S));
            checkCudaErrors(cudaStreamSynchronize(S));
            rn = norm(r[0]);
            total += block_L;
            since_correction += block_L;
            conv_history.push_back(rn);
            if (!std::isfinite(rn)) {
              cycle_bad = true;
              cycle_reason = "non-finite MR residual";
            }
          }
        }
      }

      if (cycle_bad) {
        ++consecutive_breakdowns;
        const int consumed = cycle_steps > 0 ? cycle_steps : 1;
        total += consumed;
        std::ostringstream detail;
        detail << (cycle_reason.empty() ? "unknown breakdown" : cycle_reason)
               << ", cycle=" << cycle << ", total=" << total
               << ", rn=" << std::scientific << rn
               << ", rho0=" << rho0 << ", alpha=" << alpha
               << ", omega=" << omega;
        breakdown_detail = detail.str();

        // Do not carry a partially updated Krylov polynomial across a
        // breakdown.  The true residual is recomputed from the current x;
        // this is both the reliable-update step and the only mathematically
        // valid way to resume after an incomplete inner block.
        restart_from_true_residual(breakdown_detail);
        if (!std::isfinite(rn)) {
          breakdown = true;
          break;
        }
        if (rn / bnorm < atol) break;
        if (consecutive_breakdowns >= max_breakdown_restarts) {
          breakdown = true;
          break;
        }
        continue;
      }

      consecutive_breakdowns = 0;

      // A BiCGStabL polynomial changes the fine solution just like an
      // ordinary Krylov step.  If the caller requested a multigrid interval,
      // apply the same recursive coarse correction used by BiCGStab and then
      // restart the short polynomial basis: after x changes, the old
      // shadow/search vectors are no longer a valid Krylov state.  This also
      // makes the mixed-precision path a real BiCGStabL+MG solve instead of
      // silently ignoring all child levels.
      if (getenv("PYQCU_MG_VC_GATE") != nullptr && rank == 0) {
        printf("VC_GATE total=%d since=%d nr=%d nl=%d rn=%.6e bnorm=%.6e "
               "atol=%.3e\n", total, since_correction, num_restart, num_levels,
               (double)rn, (double)bnorm, (double)atol);
      }
      if (num_levels > 1 && num_restart > 0 &&
          since_correction >= num_restart &&
          rn / bnorm >= atol) {
        auto vc0 = std::chrono::high_resolution_clock::now();
        ++prof_n_vcycles;
        if (mixed_precision)
          mixed_coarse_correction(0, cycle_kind);
        else
          coarse_correction(0, cycle_kind);
        copy_c(st.r_tilde, st.r, 0);
        checkCudaErrors(cudaMemcpyAsync(r[0], st.r, bytes,
                                        cudaMemcpyDeviceToDevice, S));
        for (int i = 1; i <= L; ++i) {
          checkCudaErrors(cudaMemsetAsync(r[i], 0, bytes, S));
          checkCudaErrors(cudaMemsetAsync(u[i], 0, bytes, S));
        }
        checkCudaErrors(cudaMemsetAsync(u[0], 0, bytes, S));
        reset_bistabcg_state_l0();
        checkCudaErrors(cudaStreamSynchronize(S));
        rn = norm(r[0]);
        conv_history.push_back(rn);
        since_correction = 0;
        rho0 = std::complex<T>(1, 0);
        alpha = std::complex<T>(1, 0);
        omega = std::complex<T>(1, 0);
        prof_vcycle_ms += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - vc0).count();
      }

      // Reliable restart: recompute b__o - S*x and reset the short basis.
      if ((cycle + 1) % 8 == 0 && total < max_iter && rn / bnorm >= atol) {
        fine_dslash_op(set_ptr->device_vec0, st.x);
        checkCudaErrors(cudaStreamSynchronize(S));
        bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
            st.rhs, set_ptr->device_vec0, st.r, set_ptr->device_vals);
        checkCudaErrors(cudaStreamSynchronize(S));
        checkCudaErrors(cudaMemcpyAsync(r[0], st.r, bytes,
                                        cudaMemcpyDeviceToDevice, S));
        checkCudaErrors(cudaMemcpyAsync(st.r_tilde, st.r, bytes,
                                        cudaMemcpyDeviceToDevice, S));
        for (int i = 1; i <= L; ++i) {
          checkCudaErrors(cudaMemsetAsync(r[i], 0, bytes, S));
          checkCudaErrors(cudaMemsetAsync(u[i], 0, bytes, S));
        }
        checkCudaErrors(cudaMemsetAsync(u[0], 0, bytes, S));
        checkCudaErrors(cudaStreamSynchronize(S));
        rn = norm(r[0]);
        conv_history.back() = rn;
        rho0 = std::complex<T>(1, 0);
        alpha = std::complex<T>(1, 0);
        omega = std::complex<T>(1, 0);
      }
    }

    cleanup();
    checkCudaErrors(cudaStreamSynchronize(S));
    if (breakdown) {
      if (rank == 0 && verbose)
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n BiCGStabL(2) breakdown (" +
                     breakdown_detail + "); falling back to BiCGStab", rank,
                     true);
      int saved_mode = solver_mode;
      solver_mode &= ~_MG_MODE_BICGSTABL_;
      use_bicgstab_l = false;
      conv_history.clear();
      run();
      solver_mode = saved_mode;
      use_bicgstab_l = true;
      return;
    }

    recover_x_e();
    checkCudaErrors(cudaStreamSynchronize(S));
    solve_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();
    if (rank == 0) {
      std::ostringstream msg;
      msg << "PYQCU::SOLVER::MULTIGRID::\n BiCGStabL(2) iterations: "
          << total << ", final residual: " << std::scientific << rn;
      log_write<T>(msg.str(), rank, true);
      std::ostringstream ch;
      ch << "CONVERGENCE_HISTORY: [";
      for (size_t j = 0; j < conv_history.size(); ++j) {
        if (j > 0) ch << ",";
        ch << std::scientific << conv_history[j];
      }
      ch << "]";
      log_write<T>(ch.str(), rank, false);
    }
  }

  // ==================================================================
  // Mixed-precision outer solve (multi-rank capable: distributed
  // bistabcg_iter / MPI reductions and halos; only the fast fine iteration
  // is single-rank).  This is a Legacy-MG mixed-hierarchy solver (BiCGStab
  // outer), NOT the standalone Clover BiCGStab solver applyCloverBistabCgQcu
  // (SEVERE TEST BUG correction I31: never label these results as QCU
  // mixed-precision BiCGStab).  Level 0 remains the physical T-typed Schur solve;
  // coarse vectors/operators are dispatched by level_data_type[] (c64 coarse
  // for PYQCU_MG_COARSE_C64=1), transfers cast explicitly, and a coarse
  // correction restarts the fine BiCGStab state (same invariant as the
  // homogeneous path).  Log: "Mixed-precision BiCGStab: N fine iterations".
  // ==================================================================
  void run_mixed() {
    auto t0 = std::chrono::high_resolution_clock::now();
    MgLevelState<T> &st = levels[0];
    cudaStream_t S = set_ptr->stream;
    const int n = static_cast<int>(st.vec_sz);
    const size_t bytes = st.vec_sz * sizeof(LatticeComplex<T>);

    setup_b__o();
    checkCudaErrors(cudaStreamSynchronize(S));

    // init() has already honored the warm-start flag, but make the initial
    // vector choice explicit here so a repeated call cannot inherit stale x0.
    if (!set_ptr->host_params[_MG_USE_INIT_GUESS_])
      checkCudaErrors(cudaMemsetAsync(st.x, 0, bytes, S));
    mixed_compute_fine_residual();
    checkCudaErrors(cudaStreamSynchronize(S));
    copy_c(st.r_tilde, st.r, 0);
    reset_bistabcg_state_l0();

    auto norm = [&](void *v) {
      T value = fine_norm2_host(v, n);
      // Propagate NaN/Inf instead of clamping it to zero: the breakdown
      // guards test isfinite(rn), and a clamped NaN would masquerade as a
      // perfectly converged residual (final residual 0.0, poisoned x).
      if (!std::isfinite(value))
        return std::numeric_limits<T>::quiet_NaN();
      return sqrt(value > (T)0 ? value : (T)0);
    };
    T bnorm = norm(st.rhs);
    if (!std::isfinite(bnorm) || bnorm <= (T)1e-30) bnorm = (T)1;
    T rn = norm(st.r);
    const T target = atol * bnorm;
    conv_history.clear();
    conv_history.push_back(rn);

    int total = 0;
    int since_correction = 0;
    const bool can_correct = num_levels > 1 && num_restart > 0;

    // Optional one-time deflation uses the same mixed V-cycle as the
    // periodic correction, then starts BiCGStab from the true residual.
    if (can_correct && set_ptr->host_params[_MG_USE_DEFLATE_] != 0 &&
        rn > target) {
      auto vc0 = std::chrono::high_resolution_clock::now();
      ++prof_n_vcycles;
      mixed_coarse_correction(0, cycle_kind);
      copy_c(st.r_tilde, st.r, 0);
      reset_bistabcg_state_l0();
      rn = norm(st.r);
      conv_history.push_back(rn);
      prof_vcycle_ms += std::chrono::duration<double, std::milli>(
          std::chrono::high_resolution_clock::now() - vc0).count();
    }

    const bool single_rank =
        set_ptr->host_params[_GRID_X_] == 1 &&
        set_ptr->host_params[_GRID_Y_] == 1 &&
        set_ptr->host_params[_GRID_Z_] == 1 &&
        set_ptr->host_params[_GRID_T_] == 1;

    while (total < max_iter && rn > target) {
      auto it0 = std::chrono::high_resolution_clock::now();
      // The fast fine path is valid only without MPI.  In a distributed run
      // bistabcg_iter() performs the global scalar reductions and full halo
      // exchange through the ordinary five-stream path.
      if (single_rank && !_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_)
        bistabcg_iter_fine_fast(true);
      else
        bistabcg_iter(0, true);
      auto it1 = std::chrono::high_resolution_clock::now();
      prof_fine_iter_ms += std::chrono::duration<double, std::milli>(it1 - it0).count();
      ++total;
      ++since_correction;

      // fine_norm2_host reads the post-update residual.  This is deliberately
      // explicit for the mixed path: the fast BiCGStab iteration's mapped
      // check value is the pre-update (lagged) norm.
      rn = norm(st.r);
      conv_history.push_back(rn);
      if (!std::isfinite(rn)) break;
      if (rn <= target) break;

      if (can_correct && since_correction >= num_restart) {
        auto vc0 = std::chrono::high_resolution_clock::now();
        ++prof_n_vcycles;
        mixed_coarse_correction(0, cycle_kind);
        // x_o changed, therefore the old shadow/search directions are no
        // longer a valid Krylov state.  Rebuild the shadow residual and reset
        // all recurrence scalars before the next fine iteration.
        copy_c(st.r_tilde, st.r, 0);
        reset_bistabcg_state_l0();
        rn = norm(st.r);
        conv_history.push_back(rn);
        since_correction = 0;
        prof_vcycle_ms += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - vc0).count();
      }
    }

    checkCudaErrors(cudaStreamSynchronize(S));
    recover_x_e();
    checkCudaErrors(cudaStreamSynchronize(S));
    solve_time_ms = std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now() - t0).count();

    if (rank == 0) {
      std::ostringstream msg;
      msg << "PYQCU::SOLVER::MULTIGRID::\n Mixed-precision BiCGStab: "
          << total << " fine iterations, final residual: "
          << std::scientific << rn;
      log_write<T>(msg.str(), rank, true);
      std::ostringstream ch;
      ch << "CONVERGENCE_HISTORY: [";
      for (size_t i = 0; i < conv_history.size(); ++i) {
        if (i != 0) ch << ",";
        ch << std::scientific << conv_history[i];
      }
      ch << "]";
      log_write<T>(ch.str(), rank, false);
    }
  }

  // Stale-last-error tracing.  A CUDA/HIP call can set the thread's last
  // error without the caller checking it; the final cudaGetLastError() at the
  // end of run() would then abort a solve that already converged.  Enabled
  // only by PYQCU_MG_TRACE_STALE_ERROR=1 so production paths pay nothing.
  void report_stale_cuda_error(const char *tag) {
    static const bool enabled = []() {
      const char *value = std::getenv("PYQCU_MG_TRACE_STALE_ERROR");
      return value != nullptr && std::atoi(value) != 0;
    }();
    if (!enabled) return;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
      printf("MG_STALE_CUDA_ERROR: %s: %s\n", tag, cudaGetErrorString(e));
      cudaGetLastError();
    }
  }

  // Release a scratch allocation outside the timed solve path.
  //
  // This DTK build returns cudaErrorNotSupported from cudaFreeAsync while the
  // stream still has queued work that references the allocation.  The CA-GCR
  // and FGMRES cleanup blocks used to free asynchronously and ignore the
  // return value, which left a stale last-error that a later
  // cudaGetLastError() reported as a solve failure after a converged run.
  // Drain first and free synchronously: the cost is one stream sync per
  // solve, and every failure is surfaced at the call that caused it.
  void mg_release_scratch(void *&p, cudaStream_t S) {
    if (p == nullptr) return;
    checkCudaErrors(cudaStreamSynchronize(S));
    checkCudaErrors(cudaFree(p));
    p = nullptr;
  }

  // Fused multi-RHS solve entry (2026-12-21).  The persistent hierarchy must
  // already be initialized.  Input/output batches use a planar compact layout:
  // the first n_rhs*n elements hold the even-parity channels and the next
  // n_rhs*n elements hold the odd-parity channels (each b occupies n elements,
  // n == levels[0].vec_sz == set_ptr->lat_4dim_SC).  It returns one fused
  // batched FGMRES solve over all right-hand sides in the batch; per-RHS
  // iteration counts and true full-operator relative residuals are written to
  // the caller-provided host arrays.  Implemented in mrhs_multigrid.cu.
  void run_multi_rhs(int n_rhs, void *out_batch, void *in_batch,
                     int *iterations_out, double *relative_out,
                     int rhs_tile);

  void run() {
    // applyCloverMultigridQcu wires the external coarse assets immediately
    // after init(); fail before launching any kernel if one transition is
    // incomplete instead of dereferencing a null device pointer.
    validate_coarse_ops();
    report_stale_cuda_error("run-entry");
    // ------------------------------------------------------------------
    // Outer-solver dispatch.
    //
    // WHICH OUTER SOLVER IS CHOSEN DECIDES WHETHER THE V-CYCLE HELPS AT ALL.
    // Measured on AC9R Z100SM, 8^3x16, c128, stout rho=0.125, t-antiperiodic,
    // atol=1e-9, single DCU (job 74933732).  This is a fine-only x MG x outer
    // ablation: without the fine-only column the numbers below would not show
    // whether MG or the solver change caused the drop.
    //
    //   outer      fine-only   + MG    MG-only gain
    //   BiCGStab      107        83        1.29x
    //   FGMRES        326        36        9.06x
    //   CA-GCR         82        19        4.32x
    //
    // All four residuals land in 5.22e-09 .. 5.30e-09, so the cells solve the
    // same system.  The V-cycle genuinely accelerates convergence; BiCGStab
    // just cannot exploit it, because its short recurrence loses the Krylov
    // space whenever the preconditioner moves the residual.
    //
    // Iteration count is only half the story: run_ca_gcr's block_dim=4 makes
    // one outer iteration cost 8 fine dslash applications (4 power-basis +
    // 4 A*Z) against BiCGStab's 2, plus 4 V-cycles -- 121 ms/iteration vs
    // 0.58 ms.  mg-ca-gcr therefore needs 2.298 s wall to reach 19 iterations
    // where fine-bistabcg needs 0.062 s for 107.  Closing that gap is
    // single-step performance work, tracked separately; do not read it as the
    // MG algorithm being useless.
    // ------------------------------------------------------------------
    if ((solver_mode & _MG_MODE_CA_GCR_) != 0) { run_ca_gcr(); return; }
    if ((solver_mode & _MG_MODE_FGMRES_) != 0) { run_fgmres(); return; }
    if ((solver_mode & _MG_MODE_BICGSTABL_) != 0) {
      run_bicgstab_l();
      return;
    }
    if ((solver_mode & _MG_MODE_CG_) != 0) {
      run_cg_mg();
      return;
    }
    if (mixed_precision) {
      run_mixed();
      return;
    }
    auto t0=std::chrono::high_resolution_clock::now();
    auto &st=levels[0]; cudaStream_t S=set_ptr->stream;
    LatticeComplex<T>*dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);

    // 1. Build the Schur RHS: b__o = b_o + k·H_oe·D_ee^{-1}·b_e
    setup_b__o();
    checkCudaErrors(cudaStreamSynchronize(S));

    // 2. Initialise BiStabCG state on the ODD vectors (x=0, r=b__o, ...)
    // dev87 S3: on warm start preserve the x0 pre-filled by the caller via
    // fermion_out (st.x≡x_o), and compute the initial residual r = b__o − S·x0
    // honestly.
    if(set_ptr->host_params[_MG_USE_INIT_GUESS_]){
      fine_dslash_op(set_ptr->device_vec0, st.x);
      checkCudaErrors(cudaStreamSynchronize(S));
      bistabcg_give_diff2<T><<<set_ptr->gridDim,set_ptr->blockDim,0,S>>>(
          st.rhs, set_ptr->device_vec0, st.r, dv);
      checkCudaErrors(cudaStreamSynchronize(S));
    } else {
      checkCudaErrors(cudaMemsetAsync(st.x, 0, st.vec_sz*sizeof(LatticeComplex<T>), S));
      copy_c(st.r, st.rhs, 0);
    }
    int corrections_accepted=0;
    int corrections_rejected=0;
    bool corrections_enabled=num_levels>1 && num_restart>0;

    // ---- dev84 R5 DEFLATED START ----------------------------------------
    // quda/DDalphaAMG coarse space's main value is "low-mode elimination". Taking
    // one V-cycle correction as initial guess (x₀ = P·A_c⁻¹·Pᵀ·b): after
    // near-zero modes are absorbed by the coarse solution the remaining spectrum
    // concentrates in the high-frequency band, greatly accelerating Krylov
    // convergence. Unlike in-loop correction: done only once and **touches no
    // BiCGStab state** (r̂₀ directly takes the contracted true residual).
    // In-loop corrections are still independently controlled by num_restart
    // (rs=0 => pure deflated BiCGStab).
    if(corrections_enabled && set_ptr->host_params[_MG_USE_DEFLATE_]!=0){
      auto df_t0=std::chrono::high_resolution_clock::now();
      prof_n_vcycles++;
      copy_c(set_ptr->device_vec2, st.r, 0);
      checkCudaErrors(cudaStreamSynchronize(S));
      const T pre_correction_norm2=fine_dot_host(
          st.r, st.r, static_cast<int>(st.vec_sz)).real();
      restrict_op(levels[1].rhs, st.r, 0);
      zero_c(levels[1].x, 1);
      levels[1].has_solution = false;
      levels[1].r0_ref = (T)0;
      checkCudaErrors(cudaStreamSynchronize(S));
      v_cycle(1, cycle_kind);
      ensure_e_odd_workspace();
      prolong_op(e_odd_buf, levels[1].x, 0);
      checkCudaErrors(cudaStreamSynchronize(S));
      {
        LatticeComplex<T> one_df(1,0);
        CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,(int)set_ptr->lat_4dim_SC,
            &one_df, e_odd_buf, 1, x_o, 1));
      }
      fine_dslash_op(set_ptr->device_vec0, x_o);
      checkCudaErrors(cudaStreamSynchronize(S));
      bistabcg_give_diff2<T><<<set_ptr->gridDim,set_ptr->blockDim,0,S>>>(
          st.rhs, set_ptr->device_vec0, st.r, dv);
      checkCudaErrors(cudaStreamSynchronize(S));
      const T post_correction_norm2=fine_dot_host(
          st.r, st.r, static_cast<int>(st.vec_sz)).real();
      if(std::isfinite(post_correction_norm2) &&
         post_correction_norm2<pre_correction_norm2){
        ++corrections_accepted;
      }else{
        ++corrections_rejected;
        corrections_enabled=false;
        {
          LatticeComplex<T> minus_one(-1,0);
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,
              (int)set_ptr->lat_4dim_SC, &minus_one, e_odd_buf, 1, x_o, 1));
        }
        copy_c(st.r, set_ptr->device_vec2, 0);
      }
      prof_vcycle_ms += std::chrono::duration<double,std::milli>(
          std::chrono::high_resolution_clock::now()-df_t0).count();
      if(rank==0&&verbose)
        log_write<T>(std::string("PYQCU::SOLVER::MULTIGRID::\n DEFLATE start ")
          +(corrections_accepted?"accepted":"rejected and rolled back"),rank,true);
    }
    copy_c(st.r_tilde, st.r, 0);
    zero_c(st.p, 0); zero_c(st.v, 0); zero_c(st.s, 0); zero_c(st.t, 0);
    {
      LatticeComplex<T> one(1,0), z(0,0);
      checkCudaErrors(cudaMemcpyAsync(&dv[_rho_],&z,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
      checkCudaErrors(cudaMemcpyAsync(&dv[_rho_prev_],&one,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
      checkCudaErrors(cudaMemcpyAsync(&dv[_alpha_],&one,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
      checkCudaErrors(cudaMemcpyAsync(&dv[_omega_],&one,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
    }
    checkCudaErrors(cudaStreamSynchronize(S));

    // 3. Compute the initial Schur residual norm ||b__o||.  The reduction is
    // collective: every rank must enter it even though only rank 0 emits the
    // human-readable log.  Keeping the rank guard around this block deadlocks
    // a distributed solve before its first Krylov iteration.
    LatticeComplex<T> ht;
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[_a_], set_ptr->lat_4dim_SC,
        st.rhs,1,st.rhs,1, &dv[_send_tmp_]));
    checkCudaErrors(cudaMemcpyAsync(&ht,&dv[_send_tmp_],sizeof(LatticeComplex<T>),
        cudaMemcpyDeviceToHost,set_ptr->streams[_a_]));
    mpi_reduction_barrier();
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    T g=mpi_reduce_real(ht.real());
    mpi_reduction_barrier();
    T nb=sqrt(g<0?0:g);
    if(rank==0){
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n 0:Norm of b:"+std::to_string(nb),rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n 0:Norm of r:"+std::to_string(nb),rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n 0:Norm of x0:0.000000",rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n 0:Starting Iterations",rank,true);
    }

    // ---- ONE-TIME initial sync ----
    checkCudaErrors(cudaStreamSynchronize(S));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));

    // 4. Main BiStabCG loop (level-0 Schur)
    T atol2=atol*atol;
    // dev87: relative stopping -- atol normalized by ‖b__o‖ (aligned with
    // run_fgmres's r_norm/b_norm semantics). fp32 true residual can reach
    // ~1e-7 relative level; an absolute criterion is distorted when ||b|| is
    // large.
    T bnorm2=(T)1;
    if(mg_multi){
      // dev87: with multiple ranks ‖b__o‖² must be globally reduced (distributed odd sublattice)
      dot_mpi(b__o,b__o,_norm2_tmp_,0);
      bnorm2=host_vals[_norm2_tmp_].real();
    } else {
      LatticeComplex<T>* dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
      CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH,(int)set_ptr->lat_4dim_SC,
          (T*)b__o,1,(T*)b__o,1,&dv[_norm2_tmp_]));
      LatticeComplex<T> hbn;
      checkCudaErrors(cudaMemcpyAsync(&hbn,&dv[_norm2_tmp_],
          sizeof(LatticeComplex<T>),cudaMemcpyDeviceToHost,set_ptr->stream));
      checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
      bnorm2=hbn.real();
    }
    // The acceptance criterion is the full Wilson/Clover residual, so its
    // denominator must also use the full-site source, not the Schur RHS.
    const std::complex<T> full_rhs_dot = fine_dot_host(
        fermion_in_eo, fermion_in_eo,
        static_cast<int>(2 * levels[0].vec_sz));
    const T full_bnorm2 = full_rhs_dot.real();
    int total=0; double tti=0;
    int count_restart=0;
    int full_gate_checks=0;
    bool full_gate_passed=false;
    bool final_residual_cached=false;
    T cached_full_abs=std::numeric_limits<T>::infinity();
    T cached_full_rel=std::numeric_limits<T>::infinity();
    bool near_tolerance=false;
    std::string stop_reason="iteration_limit";
    LatticeComplex<T> one(1,0);

    // Keep the historical 30-step calibration delay, then accept corrections
    // only when the post-correction residual improves.  A rejected correction
    // is rolled back and disables further corrections for this solve.  This is
    // deterministic across reduction orders and matches KUPL's fail-safe gate.
    const int mg_calib_iters = 30;
    int mg_calib_done = 0;

    for(int it=0; it<max_iter; it++){
      auto ti0=std::chrono::high_resolution_clock::now();
      // dev87 SYNC-DIET: only every CHECK_STRIDE iterations do a host sync +
      // convergence check; non-checkpoint iterations skip the trailing sync
      // (arithmetic unchanged, only observation frequency reduced, at most K-1
      // extra iterations).
      const int CHECK_STRIDE = 4;
      // Once the residual is within 4x tolerance, a coarse-grained check can
      // overshoot the Torch stop by a whole Krylov window.  Keep the cheap
      // stride before that band, then check every iteration so the Schur and
      // full-residual gates observe the same iterate as the reference path.
      bool do_check = near_tolerance ||
          (total % CHECK_STRIDE == CHECK_STRIDE - 1);
      bistabcg_iter(0, do_check);
      auto ti1=std::chrono::high_resolution_clock::now();
      double sec=std::chrono::duration<double>(ti1-ti0).count(); tti+=sec; total++;
      prof_fine_iter_ms += std::chrono::duration<double,std::milli>(ti1-ti0).count();
      count_restart++;
      if(!do_check){ continue; }

      // The single-rank fast path writes the checked norm to the mapped
      // zero-copy slot.  The MPI path must use dot_mpi()'s reduced host mirror;
      // check_host[1] is not populated by the five-stream MPI iteration.
      T rn2 = mg_multi ? host_vals[_norm2_tmp_].real()
                       : check_host[1].real();
      T rn=sqrt(rn2<0?0:rn2);
      near_tolerance = near_tolerance ||
          rn2 <= (T)16 * atol2 * bnorm2;

      // ---- dev87 RELIABLE-RESIDUAL REFRESH (quda-style reliable update) ----
      // fp32 recurrence drift: tracked rn decouples from the true residual
      // (measured 16^3x48: tracked 9.2e-7 while true value 62.9). Every 50
      // iterations, use compute_full_residual()'s true Schur residual
      // (r_o_full ≡ b__o − S·x_o) to overwrite the recurrence vector and reset
      // Krylov scalars, then map the convergence quantity with the true value.
      // Single rank only (multi-rank requires a global reduction; MPI path
      // unchanged).
      if(set_ptr->host_params[_GRID_X_] == 1 &&
         set_ptr->host_params[_GRID_Y_] == 1 &&
         set_ptr->host_params[_GRID_Z_] == 1 &&
         set_ptr->host_params[_GRID_T_] == 1 &&
         total > 0 && total % 48 == 0){  // 48 aligned with CHECK_STRIDE=4 check grid
        compute_full_residual();
        auto &stR=levels[0];
        CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,set_ptr->lat_4dim_SC*_REAL_IMAG_,
            (T*)set_ptr->device_vec2,1,(T*)stR.r,1));
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH,(int)stR.vec_sz,
            (T*)stR.r,1,(T*)stR.r,1,
            static_cast<LatticeComplex<T>*>(check_dev)+1));
        reset_bistabcg_state_l0();
        count_restart=0;
        checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
        rn2=check_host[1].real(); rn=sqrt(rn2<0?0:rn2);
        conv_history.back()=rn;
      }
      conv_history.push_back(rn);

      if(corrections_enabled && !mg_calib_done && total>=mg_calib_iters){
        mg_calib_done=1;
        if(rank==0&&verbose)
          log_write<T>("PYQCU::SOLVER::MULTIGRID::\n GATE: correction calibration complete",rank,true);
      }

      if(rank==0&&verbose){
        std::ostringstream bm,fm;
        bm<<"PYQCU::SOLVER::MULTIGRID::\n B-0-bistabcg-Iteration "<<it
          <<": Residual = "<<std::scientific<<rn;
        log_write<T>(bm.str(),rank,true);
        fm<<"PYQCU::SOLVER::MULTIGRID::\n F-0-bistabcg-Iteration "<<it
          <<": Residual = "<<std::scientific<<rn<<", Time = "<<std::fixed<<std::setprecision(6)<<sec<<" s";
        log_write<T>(fm.str(),rank,true);
      }

      // Divergence safeguard — BiStabCG can break down (rho≈0) on the
      // ill-conditioned Schur operator; restart from the CURRENT x_o.
      if(!std::isfinite(rn)||rn>(T)1e10){
        if(rank==0&&verbose)log_write<T>("PYQCU::SOLVER::MULTIGRID::\n Restart at "+std::to_string(it),rank,true);
        fine_dslash_op(set_ptr->device_vec0, x_o);          // S·x_o
        checkCudaErrors(cudaStreamSynchronize(S));
        bistabcg_give_diff2<T><<<set_ptr->gridDim,set_ptr->blockDim,0,S>>>(
            st.rhs, set_ptr->device_vec0, st.r, dv);        // st.r = b__o - S·x_o
        copy_c(st.r_tilde, st.r, 0);
        reset_bistabcg_state_l0();
        count_restart=0;
        continue;
      }

      // A small Schur residual is only a candidate stop.  Accept convergence
      // only after the collective full Wilson/Clover residual passes the same
      // relative tolerance.  This call is outside all rank guards: the Wilson
      // halo exchange and residual dot product are MPI collectives.
      if(rn2<=atol2*bnorm2){
        T full_abs=std::numeric_limits<T>::infinity();
        const T full_rel=compute_full_relative_residual(
            full_bnorm2,full_abs);
        cached_full_abs=full_abs;
        cached_full_rel=full_rel;
        final_residual_cached=true;
        ++full_gate_checks;
        if(rank==0&&verbose){
          std::ostringstream gate;
          gate<<"PYQCU::SOLVER::MULTIGRID::\n FULL residual gate at iteration "
              <<it<<": schur="<<std::scientific<<rn
              <<" full="<<full_abs<<" relative="<<full_rel
              <<" tol="<<atol;
          log_write<T>(gate.str(),rank,true);
        }
        if(std::isfinite(full_rel)&&full_rel<=atol){
          full_gate_passed=true;
          stop_reason="full_residual";
          if(rank==0&&verbose){
            std::ostringstream conv;
            conv<<"PYQCU::SOLVER::MULTIGRID::\n Converged at iteration "
                <<it<<" with Schur residual "<<std::scientific<<rn
                <<", full residual "<<full_abs
                <<", full relative "<<full_rel;
            log_write<T>(conv.str(),rank,true);
          }
          break;
        }
        if(rank==0&&verbose){
          std::ostringstream reject;
          reject<<"PYQCU::SOLVER::MULTIGRID::\n FULL residual gate rejected"
                <<" iteration "<<it<<": relative="<<std::scientific
                <<full_rel<<"> tol="<<atol<<"; continuing";
          log_write<T>(reject.str(),rank,true);
        }
      }

      // ---- V-cycle coarse correction ----
      // Skip once the fine Schur residual is small: the coarse solve cannot
      // deliver corrections below its fp32 precision floor (~1e-5·||P^T·r||),
      // and an empty/noisy correction only resets the BiStabCG Krylov space,
      // bouncing the residual back to ~1e-5 (observed: 500 full iterations).
      if(corrections_enabled && mg_calib_done
         && count_restart>=num_restart && rn2 > (T)10000 * atol2 * bnorm2){

        auto vc_t0=std::chrono::high_resolution_clock::now();
        prof_n_vcycles++;
        copy_c(set_ptr->device_vec2, st.r, 0);
        checkCudaErrors(cudaStreamSynchronize(S));
        if(rank==0&&verbose)
          log_write<T>("PYQCU::SOLVER::MULTIGRID::\n V-cycle correction at iteration "+std::to_string(it),rank,true);
        if(getenv("PYQCU_MG_VC_GATE")!=nullptr&&rank==0){
          const T r2=fine_dot_host(st.r,st.r,static_cast<int>(st.vec_sz)).real();
          const T b2=fine_dot_host(st.rhs,st.rhs,static_cast<int>(st.vec_sz)).real();
          const T p2=fine_dot_host(st.p,st.p,static_cast<int>(st.vec_sz)).real();
          log_write<T>(std::string("VC_ENTRY it=")+std::to_string(it)
                       +" rn2="+std::to_string((double)rn2)
                       +" r2="+std::to_string((double)r2)
                       +" rhs2="+std::to_string((double)b2)
                       +" p2="+std::to_string((double)p2),rank,true);
        }

        // 0. SAP pre-smoothing: 16-color 1h coding tested 0.746× (1.688→2.261, 6vc534ms vs 159ms)
        //    16×0.12ms=1.9ms + 12ms dslash =14ms per VC, 6×14=84ms extra, but 534-159=375ms extra (4×), 137 vs 147 iters (-10) not enough, 0.746× <0.88× baseline, revert to disabled.
        //    True 16-color MINRES (5-step block) diverged 0.12x (1000it 10), left for next 1h FGMRES refinement.
        // 1. Restrict the SCHUR residual (odd-site) -> coarse RHS
        // dev84 SYNC DIET: all work is launched in order on main stream S; all intermediate syncs removed
        // (WSL2 each host↔device round trip ~1-40ms, see comment in v_cycle).
        restrict_op(levels[1].rhs, st.r, 0);
        zero_c(levels[1].x, 1);
        levels[1].has_solution = false;
        levels[1].r0_ref = (T)0;

        // 2. Solve the coarse problem A_c·e_c = P^T·r using the selected
        // recursive cycle.
        v_cycle(1, cycle_kind);

        // 3. Prolong the coarse correction -> odd-site e_fine
        ensure_e_odd_workspace();
        prolong_op(e_odd_buf, levels[1].x, 0);

        // 4. x_o += e_fine
        CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &one,
            e_odd_buf, 1, x_o, 1));

        // 5. Recompute the Schur residual: st.r = b__o - S·x_o
        fine_dslash_op(set_ptr->device_vec0, x_o);
        bistabcg_give_diff2<T><<<set_ptr->gridDim,set_ptr->blockDim,0,S>>>(
            st.rhs, set_ptr->device_vec0, st.r, dv);
        checkCudaErrors(cudaStreamSynchronize(S));

        const T post_correction_norm2=fine_dot_host(
            st.r, st.r, static_cast<int>(st.vec_sz)).real();
        if (getenv("PYQCU_MG_VC_GATE") != nullptr && rank == 0) {
          const T rhs2 = fine_dot_host(st.rhs, st.rhs,
                                       static_cast<int>(st.vec_sz)).real();
          const T xo2 = fine_dot_host(x_o, x_o,
                                      static_cast<int>(st.vec_sz)).real();
          const T eb2 = fine_dot_host(e_odd_buf, e_odd_buf,
                                      static_cast<int>(st.vec_sz)).real();
          log_write<T>(std::string("VC_DETAIL rn2=") + std::to_string((double)rn2)
                       + " rhs2=" + std::to_string((double)rhs2)
                       + " post=" + std::to_string((double)post_correction_norm2)
                       + " xo2=" + std::to_string((double)xo2)
                       + " eb2=" + std::to_string((double)eb2),
                       rank, true);
        }
        // Compare against the residual measured *here*, not the cached rn2.
        // rn2 is the value from before this V-cycle entry and goes stale while
        // the Krylov step advances st.r; measured 2026-12-05 it read 0.001886
        // while the live ||st.r||^2 was 0.009912.  With post=0.004483 the stale
        // baseline rejected a correction that actually cut the residual by 55%,
        // and the rejection permanently disabled every later correction
        // (corrections_accepted stayed 0 for every tol/E/nv setting).
        // device_vec2 holds the residual saved BEFORE the correction (copy_c
        // at the top of this block); st.r already holds the post-correction
        // residual here.  Reading st.r twice would compare the correction with
        // itself and reject every single one.
        const T vc_pre_norm2=fine_dot_host(
            set_ptr->device_vec2, set_ptr->device_vec2,
            static_cast<int>(st.vec_sz)).real();
        const bool accepted=std::isfinite(post_correction_norm2) &&
                            post_correction_norm2<vc_pre_norm2;

        // 6. Keep improving corrections and roll back harmful ones.  A
        // rejected correction leaves the BiCGStab recurrence untouched and
        // disables further corrections, avoiding reduction-order-dependent
        // retry loops.
        if(accepted){
          ++corrections_accepted;
          copy_c(st.r_tilde, st.r, 0);
          reset_bistabcg_state_l0();
        }else{
          ++corrections_rejected;
          corrections_enabled=false;
          {
            LatticeComplex<T> minus_one(-1,0);
            CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,
                (int)set_ptr->lat_4dim_SC, &minus_one, e_odd_buf, 1, x_o, 1));
          }
          copy_c(st.r, set_ptr->device_vec2, 0);
          checkCudaErrors(cudaStreamSynchronize(S));
        }
        count_restart=0;

        if(rank==0&&verbose){
          std::ostringstream correction;
          correction<<"PYQCU::SOLVER::MULTIGRID::\n V-cycle correction "
                    <<(accepted?"accepted":"rejected and rolled back")
                    <<": before="<<std::scientific<<rn
                    <<" candidate="<<std::sqrt(std::max((T)0,post_correction_norm2))
                    <<" corrections_enabled="<<(corrections_enabled?"true":"false");
          log_write<T>(correction.str(),rank,true);
        }

        auto vc_t1=std::chrono::high_resolution_clock::now();
        prof_vcycle_ms += std::chrono::duration<double,std::milli>(vc_t1-vc_t0).count();
      }
    }

    // ---- Final sync ----
    checkCudaErrors(cudaStreamSynchronize(S));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));

    // 5. Recover the even part of the solution and write the parity-split output.
    //    recover_x_e() writes x_e = D_ee^{-1}(b_e + k·H_eo·x_o) to the EVEN part
    //    of fermion_out_eo; x_o is already in the ODD part.  This matches the
    //    applyCloverBistabCgQcu output layout exactly.
    recover_x_e();
    checkCudaErrors(cudaStreamSynchronize(S));

    auto t1=std::chrono::high_resolution_clock::now();
    solve_time_ms=std::chrono::duration<double,std::milli>(t1-t0).count();

    // The full-operator residual is collective in a distributed solve, so
    // every rank must compute it before rank 0 emits the report.  This final
    // recomputation also prevents a stale gate result from being reported as
    // convergence when the iteration budget was exhausted.
    T final_true_residual=std::numeric_limits<T>::infinity();
    T final_full_relative=std::numeric_limits<T>::infinity();
    if (full_gate_passed && final_residual_cached) {
      // The accepted full-residual gate is evaluated on the exact final x_o:
      // a passing gate breaks the loop immediately, with no vector update in
      // between.  Reuse that collective result instead of recomputing the
      // same full Wilson-Clover residual and MPI halos a second time.
      final_true_residual=cached_full_abs;
      final_full_relative=cached_full_rel;
    } else {
      final_full_relative=compute_full_relative_residual(
          full_bnorm2,final_true_residual);
    }
    const bool converged=std::isfinite(final_full_relative) &&
                         final_full_relative<=atol;
    if(converged&&full_gate_passed) stop_reason="full_residual";
    else if(converged) stop_reason="iteration_limit_full_residual";
    else if(full_gate_passed) stop_reason="final_full_residual_rejected";
    else if(full_gate_checks>0) stop_reason="full_residual_gate_failed";
    else stop_reason="iteration_limit";

    // ---- Performance report ----
    if(rank==0){
      double avg=total>0?tti/total:0;
      T fn=conv_history.empty()?0:conv_history.back();
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n Performance Statistics:",rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n Total iterations: "+std::to_string(total),rank,true);
      std::ostringstream tm;tm<<"PYQCU::SOLVER::MULTIGRID::\n Total time: "<<std::fixed<<std::setprecision(6)<<(solve_time_ms/1000.0)<<" seconds";
      log_write<T>(tm.str(),rank,true);
      std::ostringstream am;am<<"PYQCU::SOLVER::MULTIGRID::\n Average time per iteration: "<<std::fixed<<std::setprecision(6)<<avg<<" s";
      log_write<T>(am.str(),rank,true);
      std::ostringstream fm;fm<<"PYQCU::SOLVER::MULTIGRID::\n Final Schur residual: "<<std::scientific<<fn;
      log_write<T>(fm.str(),rank,true);
      // ---- dev87 S6-lite: final true residual (full-operator definition, quda verify() spirit) ----
      {
        std::ostringstream tr;tr<<"PYQCU::SOLVER::MULTIGRID::\n FINAL TRUE residual (full-op) = "
          <<std::scientific<<final_true_residual<<"  relative = "<<std::scientific
          <<final_full_relative;
        log_write<T>(tr.str(),rank,true);
      }
      std::ostringstream stop;
      stop<<"PYQCU::SOLVER::MULTIGRID::\n FINAL STOP: reason="<<stop_reason
          <<" converged="<<(converged?"true":"false")
          <<" full_gate_checks="<<full_gate_checks
          <<" correction_attempts="<<prof_n_vcycles
          <<" corrections_accepted="<<corrections_accepted
          <<" corrections_rejected="<<corrections_rejected
          <<" full_relative="<<std::scientific<<final_full_relative
          <<" tol="<<atol;
      log_write<T>(stop.str(),rank,true);
      if(!converged){
        std::ostringstream fail;
        fail<<"PYQCU::SOLVER::MULTIGRID::\n NOT CONVERGED: reason="
            <<stop_reason<<" after "<<total<<" iterations; full relative residual "
            <<std::scientific<<final_full_relative<<" exceeds tol "<<atol;
        log_write<T>(fail.str(),rank,true);
      }
      std::ostringstream ch;ch<<"CONVERGENCE_HISTORY: [";
      for(size_t j=0;j<conv_history.size();j++){if(j>0)ch<<",";ch<<std::scientific<<conv_history[j];}
      ch<<"]";log_write<T>(ch.str(),rank,false);
      std::ostringstream prof;
      prof<<"PROF_COARSE: dslash="<<std::fixed<<std::setprecision(1)<<prof_coarse_dslash_ms
          <<"ms dot="<<prof_coarse_dot_ms<<"ms";
      log_write<T>(prof.str(),rank,false);
      // ---- Section timing report (2026-08-02) ----
      std::ostringstream sect;
      sect<<"PROF_SECTIONS: fine_iter="<<std::fixed<<std::setprecision(1)
          <<prof_fine_iter_ms<<"ms vcycle="<<prof_vcycle_ms
          <<"ms n_vcycles="<<prof_n_vcycles
          <<" coarse_solve="<<prof_coarse_solve_ms
          <<"ms coarse_vec="<<prof_coarse_vec_ms
          <<"ms coarse_dslash="<<prof_coarse_dslash_ms
          <<"ms coarse_iters="<<prof_n_coarse_iters
          <<" single_checks="<<fine_dot_single_checks
          <<" pair_checks="<<fine_dot_pair_checks
          <<" mpi_logical_complex_reductions="
          <<n_mpi_logical_complex_reductions
          <<" mpi_pair_reductions="<<n_mpi_pair_reductions
          <<" mpi_scalar_reductions="<<n_mpi_scalar_reductions
          <<" mpi_real_reductions="<<n_mpi_real_reductions
          <<" mpi_allreduce_calls="<<n_mpi_allreduce_calls
          <<" mpi_unmodified_pair_reductions="
          <<n_mpi_unmodified_pair_reductions
          <<" mpi_candidate_logical_reductions="
          <<n_mpi_candidate_logical_reductions
          <<" mpi_candidate_pair_reductions="
          <<n_mpi_candidate_pair_reductions
          <<" mpi_candidate_scalar_reductions="
          <<n_mpi_candidate_scalar_reductions
          <<" mpi_pair_fine_dot_host="<<n_mpi_pair_fine_dot_host
          <<" mpi_pair_coarse_dot_slot="<<n_mpi_pair_coarse_dot_slot
          <<" mpi_pair_coarse_dot_host="<<n_mpi_pair_coarse_dot_host
          <<" mpi_pair_dot_coarse="<<n_mpi_pair_dot_coarse
          <<" mpi_pair_mixed_dot_host="<<n_mpi_pair_mixed_dot_host
          <<" mpi_fused_dot_pair_reductions="
          <<n_mpi_fused_dot_pair_reductions
          <<" mpi_explicit_reduction_barriers="
          <<n_mpi_explicit_reduction_barriers
          <<" checks="<<prof_n_checks<<" check_ms="<<prof_check_ms
          <<" ck(k/d/s)=" <<prof_ck_kernel_ms<<"/"<<prof_ck_d2h_ms
          <<"/"<<prof_ck_sync_ms;
      log_write<T>(sect.str(),rank,true);
    }
  }

  // ==================================================================
  // MG preconditioner: one V-cycle (restrict + coarse solve + prolong)
  // Input:  in  (fine residual, odd)
  // Output: out (preconditioned vector, odd)
  //
  // 2026-08-22 dev84 -- aligned with quda MG::operator() (lib/multigrid.cpp:1131):
  //   pre-smoothing (μ_pre fixed-step CG) → R → coarse → P.
  //   The previous "pure coarse correction" preconditioner had two fatal
  //   problems:
  //   a) no smoothing → all high-frequency error left to outer FGMRES, ρ≈0.5+
  //      no acceleration;
  //   b) when coarse RHS < 1e-4, v_cycle skips solving → returns zero vector →
  //      Arnoldi breaks down (measured dev84 GCR round: 1100 iters stuck at
  //      residual 0.77).
  //   Smoother chooses fixed-step CG. Note: CG here holds only in the sense of
  //   "fixed step count, no convergence check" (quda smoother_tol/Nsteps
  //   semantics, exactly 1 matvec per step) -- **must not** infer S is positive
  //   definite from this. Dense spectrum measurement (2x2x2x4, odd 192
  //   dimensions, 2026-12-05): S is only γ5-Hermitian, γ5S is Hermitian but
  //   indefinite (eig spans −1.244..+1.244), so finite-step CG is an
  //   approximate smoothing step absorbed by outer Krylov, not a convergent
  //   iteration. Expecting CG to actually converge to the solution of S is
  //   wrong; see the fail-closed note for _MG_MODE_CG_.
  //   Reuses idle BiCGStab buffers of levels[0]:
  //   rt0(r_s)/p0(p_s)/device_vec1(Ap_s) -- in GCR mode the run() main loop is
  //   not running, so no conflict.
  // ==================================================================
  // Post-smoothing count.  Bits 16..23 of the outer-mode word carry the
  // value + 1 (0 = unset), so the params[58] ABI stays unchanged.  The
  // environment variable remains the fallback for experiment scripts.
  int mg_mu_post() const {
    const int packed =
        (set_ptr->host_params[_MG_USE_OUTER_MODE_] >>
         _MG_MODE_MU_POST_SHIFT_) & _MG_MODE_MU_POST_MASK_;
    if (packed > 0) return packed - 1;
    static const int from_env = []() {
      const char *value = std::getenv("PYQCU_MG_MU_POST");
      return value != nullptr ? std::atoi(value) : 0;
    }();
    return from_env;
  }

  // ALGORITHM-NOTE (Legacy-MG V-cycle preconditioner, homogeneous:
  // `apply_mg_prec(out, in)` computes one right-preconditioned V-cycle
  // M^-1·in:
  //   0) num_levels<=1: identity (or smoothing-only when mu_post>0, the
  //      control experiment isolating smoother vs coarse correction);
  //   1) pre-smooth out=0 from in using MR/Chebyshev/CG for mu_pre steps
  //      (`_MG_MU_PRE_`: <0 = 0 steps, 0 = historical default 4);
  //   2) residual rt0 = in - S·out (fine_dslash_op) — note fine_dslash_op
  //      uses device_vec0/1 as scratch, so the MR residual MUST live in rt0
  //      (using device_vec1 aliases the oe-hop output and silently destroys
  //      it — an already-fixed bug);
  //   3) for levels>1: restrict child.rhs = P^H·rt0, zero child.x, recurse
  //      coarse correction (V/W/F/K via coarse_correction), prolong+add;
  //   4) post-smooth mu_post steps (MR / Chebyshev); `mg_mu_post()` from
  //      packed bits 16..23, default 20;
  //   5) fine64: if the c64 mirror is active, pre/post smoothing and residual
  //      run on <float> (see fine64_* helpers).
  // The preconditioner must be a deterministic linear operator for FGMRES:
  // no data-dependent early exits (the old `r_norm < 1e-4` early return made
  // M^-1 inhomogeneous and broke GMRES theory; see docs/AGENTS history).
  // For mixed coarse levels use apply_mg_prec_mixed(), which dispatches
  // restrict/prolong through level_data_type[] cast kernels instead of the
  // homogeneous void* helpers.
  void apply_mg_prec(void *out, void *in) {
    cudaStream_t S=set_ptr->stream;
    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    if (num_levels <= 1) {
      // No coarse level.  With an explicit post-smoothing count this becomes a
      // smoothing-only preconditioner (identity + mu_post MR steps), which is
      // the control experiment that isolates the coarse correction's
      // contribution from the smoother's.
      const int mu_only = mg_mu_post();
      if (mu_only <= 0) {
        checkCudaErrors(cudaMemcpyAsync(out, in, set_ptr->lat_4dim_SC*sizeof(LatticeComplex<T>), cudaMemcpyDeviceToDevice, S));
        checkCudaErrors(cudaStreamSynchronize(S));
        return;
      }
      const int n0 = (int)set_ptr->lat_4dim_SC;
      // G9: with PYQCU_MG_FINE64=1 the smoothing sweep runs in c64; the
      // mirror owns its own zero-initialised x, so no T buffer is touched.
      if (fine64_pre_smooth(out, in, mu_only)) return;
      // fine_dslash_op uses set_ptr->device_vec0 AND device_vec1 as internal
      // scratch, so the MR residual must live in rt0 (the same buffers the
      // V-cycle post-smoothing uses).  Keeping r in device_vec1 aliased the
      // internal oe-hop output and silently destroyed the residual.
      checkCudaErrors(cudaMemsetAsync(out, 0, n0 * sizeof(LatticeComplex<T>), S));
      copy_c(rt0, const_cast<void *>(in), 0);
      const int bs0 = runtime_block_size();
      const int blocks0 = (n0 + bs0 - 1) / bs0;
      for (int k = 0; k < mu_only; ++k) {
        fine_dslash_op(set_ptr->device_vec1, rt0);
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n0,
            set_ptr->device_vec1, 1, rt0, 1,
            &dv[_tmp0_]));
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n0,
            set_ptr->device_vec1, 1, set_ptr->device_vec1, 1,
            &dv[_tmp1_]));
        mg_mr_give_alpha<T><<<1, 1, 0, S>>>(dv);
        mg_mr_update_xr<T><<<blocks0, bs0, 0, S>>>(
            static_cast<LatticeComplex<T> *>(out),
            static_cast<LatticeComplex<T> *>(rt0),
            static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1),
            dv, n0);
      }
      checkCudaErrors(cudaStreamSynchronize(S));
      return;
    }
    const int n=(int)set_ptr->lat_4dim_SC;
    // dev84 default is 4 steps (quda smoother Nsteps semantics).  A
    // negative slot requests zero pre-smoothing explicitly.
    int mu_pre = set_ptr->host_params[_MG_MU_PRE_];
    if (mu_pre < 0) mu_pre = 0;
    else if (mu_pre == 0) mu_pre = 4;

    // ---- init: out=0, r_s=rt0←in, p_s=p0←r, rr=<r,r>, ω slots cleared ----
    // dev84: rr/rr_prev reside on device (_tmp0_/_rho_prev_), zero host sync in loop.
    checkCudaErrors(cudaMemsetAsync(out, 0, n*sizeof(LatticeComplex<T>), S));
    CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,n*_REAL_IMAG_,(T*)in,1,(T*)rt0,1));
    CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,n*_REAL_IMAG_,(T*)rt0,1,(T*)p0,1));
    {
      LatticeComplex<T> z(0,0);
      checkCudaErrors(cudaMemcpyAsync(&dv[_omega_],&z,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
    }
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH,n,rt0,1,rt0,1,&dv[_tmp0_]));
    checkCudaErrors(cudaMemcpyAsync(&dv[_rho_prev_],&dv[_tmp0_],
        sizeof(LatticeComplex<T>),cudaMemcpyDeviceToDevice,S));

    const int smoother_bs = runtime_block_size();
    const int smoother_blocks = (n + smoother_bs - 1) / smoother_bs;

    if (use_chebyshev_smoother) {
      // Chebyshev is an explicitly selected approximate polynomial smoother;
      // its scale sample is computed once and the recurrence is fixed-step.
      chebyshev_smooth_fine(out, rt0, mu_pre);
    } else if (use_mr_smoother) {
      // ---- μ_pre fixed MR steps (matching the core update in quda inv_mr_quda.cpp) ----
      // Per step: Ar=S·r → α=<Ar,r>/<Ar,Ar> → x+=αr, r-=αAr.
      // MR does not require S to be Hermitian; this is exactly why it is more
      // robust than CG for the Schur coarse operator. Both dots and scalar
      // updates run device-side on the main stream.
      // G9: with PYQCU_MG_FINE64=1 this whole section switches to the c64 mirror.
      if (!fine64_pre_smooth(out, in, mu_pre)) {
      for (int k = 0; k < mu_pre; ++k) {
        fine_dslash_op(set_ptr->device_vec1, rt0);  // Ar = S·r
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
            set_ptr->device_vec1, 1, rt0, 1, &dv[_tmp0_]));
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
            set_ptr->device_vec1, 1, set_ptr->device_vec1, 1,
            &dv[_tmp1_]));
        mg_mr_give_alpha<T><<<1, 1, 0, S>>>(dv);
        mg_mr_update_xr<T><<<smoother_blocks, smoother_bs, 0, S>>>(
            static_cast<LatticeComplex<T> *>(out),
            static_cast<LatticeComplex<T> *>(rt0),
            static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1),
            dv, n);
      }
      }
      if (fine64_enabled) fine64_residual(rt0, in, out);
    } else {
      // ---- μ_pre fixed CG steps (no convergence check; α/β computed device-side, quda Nsteps semantics) ----
      // Per step: Ap=S·p → pv=<p,Ap> → α=rr/pv → x+=αp, r-=αAp → rr=<r,r>
      //       → β=rr_new/rr_prev → p=r+βp. Entirely single stream S, no sync/D2H.
      for (int k=0;k<mu_pre;k++) {
        fine_dslash_op(set_ptr->device_vec1, p0);            // Ap = S·p
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH,n,p0,1,set_ptr->device_vec1,1,&dv[_tmp1_]));
        mg_cg_give_alpha<T><<<1,1,0,S>>>(dv);
        mg_cg_update_xr<T><<<smoother_blocks,smoother_bs,0,S>>>(
            static_cast<LatticeComplex<T>*>(out),
            static_cast<const LatticeComplex<T>*>(p0),
            static_cast<LatticeComplex<T>*>(rt0),
            static_cast<const LatticeComplex<T>*>(set_ptr->device_vec1), dv, n);
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH,n,rt0,1,rt0,1,&dv[_tmp0_]));
        mg_cg_give_beta<T><<<1,1,0,S>>>(dv);
        mg_cg_update_p<T><<<smoother_blocks,smoother_bs,0,S>>>(
            static_cast<LatticeComplex<T>*>(p0),
            static_cast<const LatticeComplex<T>*>(rt0), dv, n);
      }
    }
    checkCudaErrors(cudaStreamSynchronize(S));

    // ---- R: restrict current residual to coarse level ----
    restrict_op(levels[1].rhs, rt0, 0);
    // dev84: no longer zero levels[1].x -- the normal coarse_solve_cg path
    // with has_solution warm start can reuse the coarse solution across
    // V-cycles; the fused path kernel starts from zero and overwrites x
    // entirely, so both paths have correct semantics.
    checkCudaErrors(cudaStreamSynchronize(S));
    // ---- coarse solve ----
    static const bool warm_coarse = []() {
      const char *value = std::getenv("PYQCU_MG_WARM_COARSE");
      return value != nullptr && std::atoi(value) != 0;
    }();
    if (cycle_kind != MgCycleKind::V || !warm_coarse) {
      // W/F/K are recursive cycle operators, not persistent coarse solves.
      // For V this used to warm-start from the previous application's coarse
      // solution, which is wrong in a preconditioner: every FGMRES/GCR
      // application receives a fresh unit-norm Arnoldi vector, so the coarse
      // RHS changes completely while a <=cap-iteration solve cannot track it.
      // The stale x_c was prolonged again and again -- V-cycle trace showed
      // |x_c| = 0.30, 0.71, 3.47, 161 ... and |in - S P x_c| growing 1.0 ->
      // 1.2 -> 3.6 -> 161.  Every other v_cycle(1) call site already starts
      // cold; PYQCU_MG_WARM_COARSE=1 restores the historical behaviour.
      zero_c(levels[1].x, 1);
      levels[1].has_solution = false;
      levels[1].r0_ref = (T)0;
    }
    static const bool coarse_projection = []() {
      const char *value = std::getenv("PYQCU_MG_COARSE_PROJECT");
      return value != nullptr && std::atoi(value) != 0;
    }();
    if (coarse_projection) {
      // Deflation control experiment: use the orthogonal projection of the
      // residual onto the coarse space instead of the Galerkin solve.  With
      // block-orthonormal null vectors P^dag P = I, so x_c = P^dag r gives
      // c = P P^dag r, which always reduces ||r||.  The Galerkin correction
      // P A_c^{-1} P^dag r only manages 3-7% here because A_c is indefinite.
      checkCudaErrors(cudaMemcpyAsync(
          levels[1].x, levels[1].rhs,
          levels[1].vec_sz * sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToDevice, S));
      levels[1].has_solution = true;
      checkCudaErrors(cudaStreamSynchronize(S));
    } else {
      v_cycle(1, cycle_kind);
    }
    // ---- P: prolong correction back to fine level and accumulate ----
    prolong_op(set_ptr->device_vec1, levels[1].x, 0);
    checkCudaErrors(cudaStreamSynchronize(S));
    static const bool trace_vcycle = []() {
      const char *value = std::getenv("PYQCU_MG_TRACE_VCYCLE");
      return value != nullptr && std::atoi(value) != 0;
    }();
    if (trace_vcycle) {
      // Diagnostic only: how much of the RESIDUAL does the coarse correction
      // remove before any post-smoothing runs?  The correction c = P x_c lives
      // in solution space, so the residual must be recomputed as in - S c.
      // (Comparing |in - c| directly is meaningless: it mixes the two spaces
      // and always looks orthogonal.)
      const T in_norm = fine_dot_host(
          const_cast<void *>(in), const_cast<void *>(in), n).real();
      const T xc_norm = coarse_dot_host(1, levels[1].x, levels[1].x).real();
      // fine_dslash_op clobbers device_vec0 AND device_vec1 internally, so
      // stage the correction in rt0 before applying S to it.
      // Stage the correction in device_vec2: fine_dslash_op clobbers BOTH
      // device_vec0 and device_vec1, and device_vec1 must survive intact for
      // the axpy that adds the coarse correction to `out` below.
      CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH, n * _REAL_IMAG_,
          (T *)set_ptr->device_vec1, 1, (T *)set_ptr->device_vec2, 1));
      if (!fine64_dslash_apply(set_ptr->device_vec0, set_ptr->device_vec2))
        fine_dslash_op(set_ptr->device_vec0, set_ptr->device_vec2);  // S·c
      LatticeComplex<T> mone_trace(-1, 0);
      CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH, n * _REAL_IMAG_,
          (T *)in, 1, (T *)rt0, 1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &mone_trace,
          set_ptr->device_vec0, 1, rt0, 1));
      const T after_norm = fine_dot_host(rt0, rt0, n).real();
      const T sc_norm = fine_dot_host(
          set_ptr->device_vec0, set_ptr->device_vec0, n).real();
      if (rank == 0) {
        log_write<T>(
            "PYQCU::SOLVER::MULTIGRID::\n V-cycle coarse correction: "
            "|in|=" + std::to_string(std::sqrt(std::max((T)0, in_norm))) +
            " |x_c|=" + std::to_string(std::sqrt(std::max((T)0, xc_norm))) +
            " |S P x_c|=" + std::to_string(std::sqrt(std::max((T)0, sc_norm))) +
            " |in-SPxc|=" + std::to_string(std::sqrt(std::max((T)0, after_norm))) +
            " rel_reduction=" +
            std::to_string(std::sqrt(std::max((T)0, after_norm) /
                                      std::max((T)1e-30, in_norm))),
            rank, true);
      }
      // Restore the correction that fine_dslash_op clobbered so the trace
      // does not change the solve itself.
      CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH, n * _REAL_IMAG_,
          (T *)set_ptr->device_vec2, 1, (T *)set_ptr->device_vec1, 1));
    }
    LatticeComplex<T> one(1,0);
    CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &one,
        set_ptr->device_vec1, 1, out, 1));
    checkCudaErrors(cudaStreamSynchronize(S));
    // ν_post smoothing: v1 relies on outer Krylov to absorb high-frequency
    // error, while QUDA fixes nu_post=2-4.
    // Enable MR post-smoothing via PYQCU_MG_MU_POST>0 (Schur operator is
    // non-Hermitian, CG not applicable), used for direction-count/per-step cost
    // ablation; default 0 keeps the original behavior.
    const int mu_post = mg_mu_post();
    if (mu_post > 0) {
      if (!fine64_dslash_apply(set_ptr->device_vec1, out))  // S·out
        fine_dslash_op(set_ptr->device_vec1, out);
      LatticeComplex<T> mone(-1, 0);
      CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH, n * _REAL_IMAG_,
          (T *)in, 1, (T *)rt0, 1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &mone,
          set_ptr->device_vec1, 1, rt0, 1));       // r = in - S·out
      // G9: c64 post-smoothing when the fine mirror is enabled.
      if (!fine64_post_smooth(out, rt0, mu_post)) {
      for (int k = 0; k < mu_post; ++k) {
        fine_dslash_op(set_ptr->device_vec1, rt0); // Ar = S·r
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
            set_ptr->device_vec1, 1, rt0, 1, &dv[_tmp0_]));
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
            set_ptr->device_vec1, 1, set_ptr->device_vec1, 1, &dv[_tmp1_]));
        mg_mr_give_alpha<T><<<1, 1, 0, S>>>(dv);
        mg_mr_update_xr<T><<<smoother_blocks, smoother_bs, 0, S>>>(
            static_cast<LatticeComplex<T> *>(out),
            static_cast<LatticeComplex<T> *>(rt0),
            static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1),
            dv, n);
      }
      }
      checkCudaErrors(cudaStreamSynchronize(S));
    }
  }

  // Mixed-precision counterpart of apply_mg_prec().  The outer FGMRES still
  // lives in the physical level-0 type T, while restriction, recursive coarse
  // solves and prolongation dispatch through level_data_type[].  In
  // particular, do not call the homogeneous restrict_op/prolong_op here:
  // their void* arguments would make a c64 child look like c128 (or vice
  // versa) and corrupt the vector by an element-size mismatch.
  void apply_mg_prec_mixed(void *out, void *in) {
    cudaStream_t S = set_ptr->stream;
    const int n = static_cast<int>(levels[0].vec_sz);
    if (num_levels <= 1) {
      checkCudaErrors(cudaMemcpyAsync(
          out, in, levels[0].vec_sz * sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToDevice, S));
      checkCudaErrors(cudaStreamSynchronize(S));
      return;
    }

    LatticeComplex<T> *dv =
        static_cast<LatticeComplex<T> *>(set_ptr->device_vals);
    int mu_pre = set_ptr->host_params[_MG_MU_PRE_];
    if (mu_pre < 0) mu_pre = 0;
    else if (mu_pre == 0) mu_pre = 4;
    checkCudaErrors(cudaMemsetAsync(
        out, 0, levels[0].vec_sz * sizeof(LatticeComplex<T>), S));
    mixed_copy_typed<T>(rt0, in, levels[0].vec_sz);
    mixed_copy_typed<T>(p0, rt0, levels[0].vec_sz);
    LatticeComplex<T> zero(0, 0);
    checkCudaErrors(cudaMemcpyAsync(&dv[_omega_], &zero, sizeof(zero),
                                    cudaMemcpyHostToDevice, S));
    CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n, rt0, 1, rt0, 1,
                               &dv[_tmp0_]));
    checkCudaErrors(cudaMemcpyAsync(&dv[_rho_prev_], &dv[_tmp0_],
                                    sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToDevice, S));

    const int mixed_bs = runtime_block_size();
    const int blocks = (n + mixed_bs - 1) / mixed_bs;
    if (use_chebyshev_smoother) {
      // This routine operates exclusively on level-0 T-typed buffers, so it
      // is already safe for a heterogeneous child hierarchy.
      chebyshev_smooth_fine(out, rt0, mu_pre);
    } else if (use_mr_smoother) {
      // R3/M1: run the pre-smoothing sweep on the c64 mirror when it is
      // enabled.  The post-smoothing already runs there; the T-typed loop
      // here cost 7.36 ms/step against 3.76 ms in c64 (4 steps per cycle,
      // mu_pre=0 maps to 4, so ~0.7 s over 49 cycles).  The MR step is the
      // same recurrence, only the precision changes; the outer FGMRES gate
      // and the independent true residual remain the acceptance test.
      if (!fine64_pre_smooth(out, rt0, mu_pre, rt0)) {
        for (int k = 0; k < mu_pre; ++k) {
          fine_dslash_op(set_ptr->device_vec1, rt0);
          CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
              set_ptr->device_vec1, 1, rt0, 1, &dv[_tmp0_]));
          CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
              set_ptr->device_vec1, 1, set_ptr->device_vec1, 1,
              &dv[_tmp1_]));
          mg_mr_give_alpha<T><<<1, 1, 0, S>>>(dv);
          mg_mr_update_xr<T><<<blocks, mixed_bs, 0, S>>>(
              static_cast<LatticeComplex<T> *>(out),
              static_cast<LatticeComplex<T> *>(rt0),
              static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1),
              dv, n);
        }
      }
    } else {
      for (int k = 0; k < mu_pre; ++k) {
        fine_dslash_op(set_ptr->device_vec1, p0);
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n, p0, 1,
            set_ptr->device_vec1, 1, &dv[_tmp1_]));
        mg_cg_give_alpha<T><<<1, 1, 0, S>>>(dv);
        mg_cg_update_xr<T><<<blocks, mixed_bs, 0, S>>>(
            static_cast<LatticeComplex<T> *>(out),
            static_cast<const LatticeComplex<T> *>(p0),
            static_cast<LatticeComplex<T> *>(rt0),
            static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1),
            dv, n);
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n, rt0, 1, rt0, 1,
                                   &dv[_tmp0_]));
        mg_cg_give_beta<T><<<1, 1, 0, S>>>(dv);
        mg_cg_update_p<T><<<blocks, mixed_bs, 0, S>>>(
            static_cast<LatticeComplex<T> *>(p0),
            static_cast<const LatticeComplex<T> *>(rt0), dv, n);
      }
    }
    checkCudaErrors(cudaStreamSynchronize(S));

    // R -> recursive mixed-precision coarse solve -> P.  The child state is
    // reset by mixed_v_cycle(), and its result is explicitly cast back into
    // the fine scratch buffer before it is accumulated into out.
    mixed_restrict_op(mixed_levels[1].rhs, rt0, 0);
    mixed_v_cycle(1, cycle_kind);
    mixed_prolong_op(set_ptr->device_vec1, mixed_levels[1].x, 0);
    mixed_axpy_typed<T>(out, set_ptr->device_vec1, levels[0].vec_sz,
                        std::complex<T>(1, 0));
    checkCudaErrors(cudaStreamSynchronize(S));
    // mu_post fine smoothing.  Without it the mixed preconditioner is a pure
    // coarse correction (mu_pre=0 in production): the FGMRES gate rejected
    // every correction at ~g>=0.9 (logs/v202612120330 R1).  Mirror the S
    // path's apply_mg_prec(): r = in - A*out, then mu_post MR steps, using
    // the c64 fine mirror when it is enabled (mixed+fine64).
    const int mu_post = mg_mu_post();
    if (mu_post > 0) {
      if (!fine64_dslash_apply(set_ptr->device_vec1, out))
        fine_dslash_op(set_ptr->device_vec1, out);
      LatticeComplex<T> mone(-1, 0);
      CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH, n * _REAL_IMAG_,
          (T *)in, 1, (T *)rt0, 1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &mone,
          set_ptr->device_vec1, 1, rt0, 1));       // r = in - A*out
      if (!fine64_post_smooth(out, rt0, mu_post)) {
        for (int k = 0; k < mu_post; ++k) {
          fine_dslash_op(set_ptr->device_vec1, rt0);
          CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
              set_ptr->device_vec1, 1, rt0, 1, &dv[_tmp0_]));
          CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, n,
              set_ptr->device_vec1, 1, set_ptr->device_vec1, 1,
              &dv[_tmp1_]));
          mg_mr_give_alpha<T><<<1, 1, 0, S>>>(dv);
          mg_mr_update_xr<T><<<blocks, mixed_bs, 0, S>>>(
              static_cast<LatticeComplex<T> *>(out),
              static_cast<LatticeComplex<T> *>(rt0),
              static_cast<const LatticeComplex<T> *>(set_ptr->device_vec1),
              dv, n);
        }
      }
      checkCudaErrors(cudaStreamSynchronize(S));
    }
    if (std::getenv("PYQCU_MG_MIXED_DEBUG") != nullptr) {
      const int ndbg = static_cast<int>(levels[0].vec_sz);
      const std::complex<T> ni = fine_dot_host(in, in, ndbg);
      const std::complex<T> no = fine_dot_host(out, out, ndbg);
      // Check how well the preconditioner approximates A^-1: A*out vs in.
      fine_dslash_op(set_ptr->device_vec0, out);
      checkCudaErrors(cudaStreamSynchronize(S));
      copy_c(rt0, in, 0);
      std::complex<T> mone(-1.0, 0.0);
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, ndbg, &mone,
                                  set_ptr->device_vec0, 1, rt0, 1));
      const std::complex<T> nres = fine_dot_host(rt0, rt0, ndbg);
      const std::complex<T> naout =
          fine_dot_host(set_ptr->device_vec0, set_ptr->device_vec0, ndbg);
      const std::complex<T> cross = fine_dot_host(in, set_ptr->device_vec0, ndbg);
      if (rank == 0) {
        const T in_n = std::sqrt(std::max(ni.real(), (T)0));
        const T out_n = std::sqrt(std::max(no.real(), (T)0));
        const T aout_n = std::sqrt(std::max(naout.real(), (T)0));
        const T res_n = std::sqrt(std::max(nres.real(), (T)0));
        std::fprintf(stderr,
                     "PYQCU::MG::MIXED_DEBUG: ||in||=%.3e ||out||=%.3e "
                     "||Aout||=%.3e ||in-Aout||=%.3e cos=%.3f\n",
                     in_n, out_n, aout_n, res_n,
                     cross.real() / std::max(in_n * aout_n, (T)1e-30));
        std::fflush(stderr);
      }
    }
  }

  // ==================================================================
  // FGMRES(m) with MG preconditioning — DDalphaAMG C7 / QUDA FGMRES(10)
  // Selected by _MG_MODE_FGMRES_ (bit 1).  This is FGMRES, not GCR: the
  // block GCR arm is run_ca_gcr() (bit 8) and is a separate algorithm.
  // m=10, max_iter from params, restart outer loop, Givens QR on host.
  // ==================================================================
  // Communication-avoiding GCR.
  //
  // A block contains four powers of the current residual.  The powers are
  // first orthogonalized in residual space, then every block direction is
  // passed through the selected right preconditioner (possibly a
  // heterogeneous, distributed MG hierarchy).  The images A*Z are
  // orthogonalized by a second MGS pass while applying exactly the same
  // coefficients to Z.  Consequently each image remains the image of its
  // correction direction, and the small Gram solve is a genuine block GCR
  // update rather than an unpreconditioned power iteration.  The true
  // residual is recomputed once per block, which bounds recurrence drift.
  // ALGORITHM-NOTE (CA-GCR arm, effectively deprecated/comparison): block GCR
  // with communication-
  // avoiding power basis (block_dim=4): per outer block build raw[j+1]=A raw[j]
  // (m fine matvecs), MGS-orthogonalize residual space carrying coefficients
  // into images, precondition each direction via apply_mg_prec (m V-cycles),
  // image[j]=A correction[j] (m fine matvecs), second MGS pass on images with
  // same coefficients applied to corrections, dense Gram solve with rank-retry,
  // x += correction*alpha, one true residual per block.  Cost ~8 fine matvecs
  // + 4 V-cycles per outer iteration (wall expensive; see dispatch comment in
  // run()).  Uses host Hessenberg/Gram (complex<T>) + device vectors; keep
  // `PYQCU_MG_USE_INIT_GUESS_` semantics identical to run_fgmres.  On Gram
  // breakdown it falls back to run_fgmres() (line below); this is the only
  // outer arm with such fallback.
  void run_ca_gcr() {
    auto t0 = std::chrono::high_resolution_clock::now();
    auto &st = levels[0];
    cudaStream_t S = set_ptr->stream;
    const int n = static_cast<int>(st.vec_sz);
    setup_b__o();
    checkCudaErrors(cudaStreamSynchronize(S));

    // Respect the same initial-guess flag as the BiStabCG path.
    if (set_ptr->host_params[_MG_USE_INIT_GUESS_]) {
      fine_dslash_op(set_ptr->device_vec0, st.x);
      checkCudaErrors(cudaStreamSynchronize(S));
      bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
          st.rhs, set_ptr->device_vec0, st.r, set_ptr->device_vals);
    } else {
      checkCudaErrors(cudaMemsetAsync(st.x, 0,
          st.vec_sz * sizeof(LatticeComplex<T>), S));
      copy_c(st.r, st.rhs, 0);
    }
    checkCudaErrors(cudaStreamSynchronize(S));

    const int block_dim = 4;
    std::vector<void *> raw(block_dim + 1, nullptr);
    std::vector<void *> image(block_dim, nullptr);
    std::vector<void *> correction(block_dim, nullptr);
    void *work = nullptr;
    const size_t bytes = st.vec_sz * sizeof(LatticeComplex<T>);
    auto cleanup = [&]() {
      for (void *&p : raw) mg_release_scratch(p, S);
      for (void *&p : image) mg_release_scratch(p, S);
      for (void *&p : correction) mg_release_scratch(p, S);
      mg_release_scratch(work, S);
    };
    for (size_t i = 0; i < raw.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&raw[i], bytes, S));
    for (size_t i = 0; i < image.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&image[i], bytes, S));
    for (size_t i = 0; i < correction.size(); ++i)
      checkCudaErrors(cudaMallocAsync(&correction[i], bytes, S));
    checkCudaErrors(cudaMallocAsync(&work, bytes, S));
    checkCudaErrors(cudaStreamSynchronize(S));

    auto norm = [&](void *v) {
      std::complex<T> z = fine_dot_host(v, v, n);
      T value = z.real();
      // Propagate NaN/Inf instead of clamping it to zero: the breakdown
      // guards test isfinite(rn), and a clamped NaN would masquerade as a
      // perfectly converged residual (final residual 0.0, poisoned x).
      if (!std::isfinite(value))
        return std::numeric_limits<T>::quiet_NaN();
      return sqrt(value > (T)0 ? value : (T)0);
    };
    T bnorm = norm(st.rhs);
    if (!std::isfinite(bnorm) || bnorm <= (T)1e-30) bnorm = (T)1;
    T rn = norm(st.r);
    conv_history.push_back(rn);
    int total = 0;
    bool fallback = false;
    while (total < max_iter && std::isfinite(rn) && rn / bnorm >= atol) {
      const int remaining = max_iter - total;
      const int m = block_dim < remaining ? block_dim : remaining;
      checkCudaErrors(cudaMemcpyAsync(raw[0], st.r, bytes,
                                      cudaMemcpyDeviceToDevice, S));
      // Generate the power basis before MGS changes any vector in the block.
      for (int j = 0; j < m; ++j) {
        fine_dslash_op(image[j], raw[j]);
        if (j + 1 < m)
          checkCudaErrors(cudaMemcpyAsync(raw[j + 1], image[j], bytes,
                                          cudaMemcpyDeviceToDevice, S));
      }

      // First MGS pass: build a stable block in residual space.  Do not
      // update image[j] here: before preconditioning it is A*raw[j], while
      // the correction used below is M^{-1}*raw[j].
      int k = 0;
      for (int j = 0; j < m; ++j) {
        for (int i = 0; i < k; ++i) {
          std::complex<T> hij = fine_dot_host(raw[i], raw[j], n);
          if (!std::isfinite(hij.real()) || !std::isfinite(hij.imag())) {
            fallback = true;
            break;
          }
          LatticeComplex<T> neg_h((T)-hij.real(), (T)-hij.imag());
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_h,
                                      raw[i], 1, raw[j], 1));
          checkCudaErrors(cudaStreamSynchronize(S));
        }
        if (fallback) break;
        T qnorm = norm(raw[j]);
        if (!std::isfinite(qnorm) || qnorm <= (T)1e-12 * bnorm) break;
        LatticeComplex<T> inv_q((T)1 / qnorm, 0);
        CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &inv_q, raw[j], 1));
        CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &inv_q, image[j], 1));
        checkCudaErrors(cudaStreamSynchronize(S));

        // Reorthogonalize the normalized vector and carry the same
        // coefficients into its image.
        for (int i = 0; i < k; ++i) {
          std::complex<T> hij = fine_dot_host(raw[i], raw[j], n);
          if (!std::isfinite(hij.real()) || !std::isfinite(hij.imag())) {
            fallback = true;
            break;
          }
          LatticeComplex<T> neg_h((T)-hij.real(), (T)-hij.imag());
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_h,
                                      raw[i], 1, raw[j], 1));
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_h,
                                      image[i], 1, image[j], 1));
          checkCudaErrors(cudaStreamSynchronize(S));
        }
        if (fallback) break;
        ++k;
      }
      if (k == 0) {
        // The residual power block has no usable direction.  Treat this as a
        // numerical block breakdown rather than silently returning the
        // current, generally unconverged iterate.  The caller will restart
        // through the validated FGMRES implementation below.
        fallback = true;
        break;
      }
      if (fallback) break;

      // Right-precondition every stable residual-space direction.  A
      // preconditioner application is deliberately outside the power-basis
      // generation above, so a mixed-precision child is never reinterpreted
      // as the fine precision T.
      for (int j = 0; j < k; ++j) {
        // Time the preconditioner so a ca-gcr run reports where its per-block
        // cost goes.  run_fgmres/run_bicgstab_l already fill the same counters
        // (prof_n_vcycles, prof_vcycle_ms); ca-gcr used to leave profile_ms
        // empty, which made its 121 ms/iteration impossible to attribute.
        const auto prec_t0 = std::chrono::high_resolution_clock::now();
        if (mixed_precision)
          apply_mg_prec_mixed(correction[j], raw[j]);
        else
          apply_mg_prec(correction[j], raw[j]);
        prof_vcycle_ms += std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - prec_t0).count();
        ++prof_n_vcycles;
        fine_dslash_op(image[j], correction[j]);
      }

      // Second MGS pass: orthogonalize A*Z and carry the same coefficients
      // into Z.  This is the GCR invariant that makes the later Gram solve
      // valid even when M is variable across hierarchy levels.
      int q = 0;
      for (int j = 0; j < k; ++j) {
        for (int i = 0; i < q; ++i) {
          std::complex<T> hij = fine_dot_host(image[i], image[j], n);
          if (!std::isfinite(hij.real()) || !std::isfinite(hij.imag())) {
            fallback = true;
            break;
          }
          LatticeComplex<T> neg_h((T)-hij.real(), (T)-hij.imag());
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_h,
                                      image[i], 1, image[j], 1));
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &neg_h,
                                      correction[i], 1, correction[j], 1));
          checkCudaErrors(cudaStreamSynchronize(S));
        }
        if (fallback) break;
        T qnorm = norm(image[j]);
        if (!std::isfinite(qnorm)) {
          fallback = true;
          break;
        }
        if (qnorm <= (T)1e-12 * bnorm) break;
        LatticeComplex<T> inv_q((T)1 / qnorm, 0);
        CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &inv_q,
                                    image[j], 1));
        CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, n, &inv_q,
                                    correction[j], 1));
        checkCudaErrors(cudaStreamSynchronize(S));
        ++q;
      }
      if (q == 0) {
        // Every preconditioned image collapsed (or was rejected by the
        // finite-value guard).  A zero-size Gram system has no correction;
        // use the robust outer fallback instead of reporting a false success.
        fallback = true;
        break;
      }
      if (fallback) break;

      std::vector<std::complex<T>> gram(q * q, std::complex<T>(0, 0));
      std::vector<std::complex<T>> rhs(q, std::complex<T>(0, 0));
      for (int i = 0; i < q; ++i) {
        rhs[i] = fine_dot_host(image[i], st.r, n);
        for (int j = 0; j < q; ++j)
          gram[i * q + j] = fine_dot_host(image[i], image[j], n);
      }
      std::vector<std::complex<T>> alpha;
      int solve_k = q;
      while (solve_k > 0) {
        std::vector<std::complex<T>> submat(solve_k * solve_k);
        std::vector<std::complex<T>> subrhs(solve_k);
        for (int i = 0; i < solve_k; ++i) {
          subrhs[i] = rhs[i];
          for (int j = 0; j < solve_k; ++j)
            submat[i * solve_k + j] = gram[i * q + j];
        }
        if (solve_small_system(submat, subrhs, solve_k, alpha)) break;
        --solve_k;
      }
      if (solve_k == 0) {
        fallback = true;
        break;
      }
      for (int i = 0; i < solve_k; ++i) {
        LatticeComplex<T> ai((T)alpha[i].real(), (T)alpha[i].imag());
        CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, n, &ai,
                                    correction[i], 1, st.x, 1));
      }
      fine_dslash_op(work, st.x);
      bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
          st.rhs, work, st.r, set_ptr->device_vals);
      checkCudaErrors(cudaStreamSynchronize(S));
      rn = norm(st.r);
      conv_history.push_back(rn);
      total += m;
      if (!std::isfinite(rn)) {
        fallback = true;
        break;
      }
      if (rank == 0 && verbose)
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n CA-GCR block " +
                     std::to_string(total / block_dim) + " residual=" +
                     std::to_string(rn), rank, true);
    }
    cleanup();
    checkCudaErrors(cudaStreamSynchronize(S));

    if (fallback) {
      // A singular Gram block is a numerical basis-collapse event, not a
      // reason to return a contaminated solution.  Re-enter the already
      // validated FGMRES path from a clean state.
      conv_history.clear();
      if (rank == 0 && verbose)
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n CA-GCR block "
                     "breakdown; falling back to FGMRES", rank, true);
      run_fgmres();
      return;
    }

    recover_x_e();
    checkCudaErrors(cudaStreamSynchronize(S));
    // Report the full-operator relative residual next to the internal Schur
    // norm.  The Schur norm can differ from the driver's acceptance metric by
    // orders of magnitude (measured 1.1e-3 vs 5.2e-2 while the c64 fused path
    // ignored the boundary phase), so the log must carry both quantities.
    T full_relative_residual = std::numeric_limits<T>::infinity();
    {
      T full_absolute_residual = std::numeric_limits<T>::infinity();
      const std::complex<T> full_dot = fine_dot_host(
          fermion_in_eo, fermion_in_eo, static_cast<int>(2 * st.vec_sz));
      full_relative_residual =
          compute_full_relative_residual(full_dot.real(), full_absolute_residual);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    solve_time_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (rank == 0) {
      std::ostringstream msg;
      msg << "PYQCU::SOLVER::MULTIGRID::\n CA-GCR iterations: " << total
          << ", final residual: " << std::scientific << rn
          << ", full relative residual: " << full_relative_residual;
      log_write<T>(msg.str(), rank, true);
      std::ostringstream ch;
      ch << "CONVERGENCE_HISTORY: [";
      for (size_t j = 0; j < conv_history.size(); ++j) {
        if (j > 0) ch << ",";
        ch << std::scientific << conv_history[j];
      }
      ch << "]";
      log_write<T>(ch.str(), rank, false);
      // CA-GCR previously left profile_ms empty, which made its 121 ms per
      // direction impossible to attribute.  Emit the same counters the other
      // outer paths write so the worker report and the task-book ablations see
      // vcycle/coarse_solve/coarse_iters for this solver too.
      std::ostringstream sect;
      sect << "PROF_SECTIONS: fine_iter=" << std::fixed << std::setprecision(1)
           << prof_fine_iter_ms << "ms vcycle=" << prof_vcycle_ms
           << "ms n_vcycles=" << prof_n_vcycles
           << " coarse_solve=" << prof_coarse_solve_ms
           << "ms coarse_vec=" << prof_coarse_vec_ms
           << "ms coarse_dslash=" << prof_coarse_dslash_ms
           << "ms coarse_iters=" << prof_n_coarse_iters
           << " single_checks=" << fine_dot_single_checks
           << " pair_checks=" << fine_dot_pair_checks
           << " mpi_logical_complex_reductions="
           << n_mpi_logical_complex_reductions
           << " mpi_pair_reductions=" << n_mpi_pair_reductions
           << " mpi_scalar_reductions=" << n_mpi_scalar_reductions
           << " mpi_real_reductions=" << n_mpi_real_reductions
           << " mpi_allreduce_calls=" << n_mpi_allreduce_calls
           << " mpi_explicit_reduction_barriers="
           << n_mpi_explicit_reduction_barriers;
      log_write<T>(sect.str(), rank, true);
    }
    report_stale_cuda_error("ca-gcr-end");
  }

  // ALGORITHM-NOTE (default outer solver, 2026-12-18):
  // Right-preconditioned FGMRES(m=10) with Givens QR (m hardcoded; `--restart`
  // does not change m for this arm).  Steps: per outer restart recompute true
  // residual r = b - A x (respecting `_MG_USE_INIT_GUESS_`); each inner j:
  //   Z[j] = M^-1 V[j]  (apply_mg_prec / apply_mg_prec_mixed; one V-cycle)
  //   w = A Z[j]        (fine_dslash_op)
  //   MGS orthogonalize w against V[0..j] -> H[j+1][j]
  //   apply previous Givens rotations, new rotation, update s; convergence
  //   when |s_{j+1}| / ||b|| < atol (relative Schur residual; dev87 uses
  //   rn² < atol²||b__o||² semantics); on m columns solve H y = s and
  //   x += Z y, restart.
  // FGMRES-GATE: every window of W=6 residual-estimate factors, if the
  // geometric mean factor gfac >= 0.9 for two consecutive windows, the MG
  // preconditioner is permanently disabled for the rest of this solve
  // (unpreconditioned FGMRES) and a verbose log "FGMRES-GATE: preconditioner
  // disabled" is written; workers parse that into `preconditioner_gate_events`/
  // `gate_disabled`.  `PYQCU_MG_GATE=0` disables the guard for ablations only;
  // production keeps it on.  A weak coarse space (e.g. broken in-run null
  // basis) necessarily triggers this gate rather than silently burning V-cycles.
  // Warm start: `_MG_USE_INIT_GUESS_` keeps caller x0 and computes r=b-Ax0;
  // zeroing x unconditionally was a real bug (silent cold start).
  void run_fgmres() {
    auto t0=std::chrono::high_resolution_clock::now();
    auto &st=levels[0]; cudaStream_t S=set_ptr->stream;
    LatticeComplex<T>*dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    setup_b__o();
    checkCudaErrors(cudaStreamSynchronize(S));
    // Production default outer solver (FGMRES).  It must honour the same
    // initial-guess flag as run_ca_gcr/BiStabCG: zeroing st.x unconditionally
    // made LegacyMultigrid.solve(x0=...) a silent cold start on the default
    // path (observed: identical 9 V-cycles for cold and warm on a 1-level MG).
    if (set_ptr->host_params[_MG_USE_INIT_GUESS_]) {
      fine_dslash_op(set_ptr->device_vec0, st.x);
      checkCudaErrors(cudaStreamSynchronize(S));
      bistabcg_give_diff2<T><<<set_ptr->gridDim, set_ptr->blockDim, 0, S>>>(
          st.rhs, set_ptr->device_vec0, st.r, dv);
    } else {
      checkCudaErrors(cudaMemsetAsync(st.x, 0, st.vec_sz*sizeof(LatticeComplex<T>), S));
      copy_c(st.r, st.rhs, 0);
    }
    checkCudaErrors(cudaStreamSynchronize(S));
    const int m = 10;
    std::vector<void*> V(m+1), Z(m);
    for(int i=0;i<=m;i++){ checkCudaErrors(cudaMallocAsync(&V[i], st.vec_sz*sizeof(LatticeComplex<T>), S)); checkCudaErrors(cudaMemsetAsync(V[i],0,st.vec_sz*sizeof(LatticeComplex<T>),S)); }
    for(int i=0;i<m;i++){ checkCudaErrors(cudaMallocAsync(&Z[i], st.vec_sz*sizeof(LatticeComplex<T>), S)); checkCudaErrors(cudaMemsetAsync(Z[i],0,st.vec_sz*sizeof(LatticeComplex<T>),S)); }
    void *w; checkCudaErrors(cudaMallocAsync(&w, st.vec_sz*sizeof(LatticeComplex<T>), S));
    checkCudaErrors(cudaStreamSynchronize(S));
    // Host Hessenberg and Givens
    std::vector<std::complex<T>> H((m+1)*m, 0), cs(m,0), sn(m,0), s(m+1,0), y(m,0);
    // Precompute b norm
    T b_norm2=0;
    {
      CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, st.rhs,1,st.rhs,1,&dv[_send_tmp_]));
      checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_],&dv[_send_tmp_],sizeof(LatticeComplex<T>),cudaMemcpyDeviceToHost,S));
      checkCudaErrors(cudaStreamSynchronize(S));
      b_norm2 = mpi_reduce_real(host_vals[_send_tmp_].real());
    }
    T b_norm = sqrt(b_norm2<0?0:b_norm2);
    if(b_norm < 1e-30) b_norm=1;
    int total=0;
    double tti=0;
    // Outer restart loop
    // dev84 GATE: adaptive preconditioner gate -- over a window (W=6 steps),
    // geometric-mean residual factor g; if g>=0.9 for 2 consecutive windows,
    // permanently disable the MG preconditioner (degrades to unpreconditioned
    // FGMRES), preventing a weak preconditioner from burning V-cycles. When the
    // coarse space is effective the gate never triggers.
    //
    // 2026-12-05 AC9R measurement note (job 74933732): on the c128 + stout +
    // antiperiodic-t production case, with FGMRES outer the gate
    // **did not trigger**, i.e. all 36 iterations used the V-cycle (same
    // operator without MG took 326 iterations). Therefore the old record
    // "FGMRES+MG still 20 iterations, MG ineffective" was rooted in using a
    // BiCGStab outer (107→83, only 1.29×), not the gate disabling MG. When
    // diagnosing whether MG works, first check whether the outer is GCR/FGMRES,
    // then check the gate logs.
    const int gW = 6; const double gTH = 0.9;
    int g_win_n=0, g_fail=0; double g_win_ln=0; bool g_prec_off=false;
    // PYQCU_MG_GATE=0 keeps the preconditioner enabled for the whole solve.
    // Ablation switch for cheap-V-cycle sweeps (mu_post small): the adaptive
    // gate would otherwise disable a weak-but-cheap V-cycle after two windows
    // and silently turn the run into unpreconditioned FGMRES.  Default stays
    // 1 so production behaviour is unchanged.
    static const bool g_gate_enabled = []() {
      const char *value = std::getenv("PYQCU_MG_GATE");
      return !(value != nullptr && std::atoi(value) == 0);
    }();
    for(int restart=0; restart < (max_iter + m -1)/m; restart++){
      // Compute r = b - A x (true residual for restart)
      if(restart>0){
        fine_dslash_op(w, st.x);
        checkCudaErrors(cudaStreamSynchronize(S));
        bistabcg_give_diff2<T><<<set_ptr->gridDim,set_ptr->blockDim,0,S>>>(st.rhs, w, st.r, dv);
        checkCudaErrors(cudaStreamSynchronize(S));
      }
      // beta = ||r||, v0 = r / beta
      T r_norm2=0;
      {
        CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, st.r,1,st.r,1,&dv[_send_tmp_]));
        checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_],&dv[_send_tmp_],sizeof(LatticeComplex<T>),cudaMemcpyDeviceToHost,S));
        checkCudaErrors(cudaStreamSynchronize(S));
        r_norm2 = mpi_reduce_real(host_vals[_send_tmp_].real());
      }
      T r_norm = sqrt(r_norm2<0?0:r_norm2);
      conv_history.push_back(r_norm);
      // A non-finite residual must stop the restart loop: the atol comparison
      // is false for NaN, so without this guard the Arnoldi recurrence would
      // keep running on NaN vectors and eventually return a poisoned x.
      if (!std::isfinite(r_norm)) break;
      if(r_norm / b_norm < atol) break;
      T beta = r_norm;
      // v0 = r / beta
      LatticeComplex<T> inv_beta( (beta>1e-30)? (T)1/beta : 0, 0);
      checkCudaErrors(cudaMemcpyAsync(V[0], st.r, st.vec_sz*sizeof(LatticeComplex<T>), cudaMemcpyDeviceToDevice, S));
      CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &inv_beta, V[0],1));
      checkCudaErrors(cudaStreamSynchronize(S));
      // s[0]=beta, s[1..]=0
      for(int i=0;i<=m;i++) s[i]=0;
      s[0]=std::complex<T>(beta,0);
      for(int i=0;i<m;i++) for(int j=0;j<m;j++) H[i*m+j]=0; // actually H is (m+1)*m, H[i*m+j] is row i col j
      // Use H as H[row*m + col] where row 0..m, col 0..m-1
      auto Hidx = [&](int row,int col){ return row*m + col; };
      for(int j=0;j<m;j++){
        auto j_t0=std::chrono::high_resolution_clock::now();
        // z_j = M^{-1} v_j   (dev84 GATE: when disabled M=identity)
        auto prec_t0=std::chrono::high_resolution_clock::now();
        if(!g_prec_off) {
          if (mixed_precision) apply_mg_prec_mixed(Z[j], V[j]);
          else                apply_mg_prec(Z[j], V[j]);
        }
        else checkCudaErrors(cudaMemcpyAsync(Z[j], V[j],
                 st.vec_sz*sizeof(LatticeComplex<T>), cudaMemcpyDeviceToDevice, S));
        auto prec_t1=std::chrono::high_resolution_clock::now();
        prof_vcycle_ms += std::chrono::duration<double,std::milli>(prec_t1-prec_t0).count();
        prof_n_vcycles++;
        // w = A z_j
        fine_dslash_op(w, Z[j]);
        checkCudaErrors(cudaStreamSynchronize(S));
        // Arnoldi: for i=0..j, h_ij = (w, v_i), w -= h_ij * v_i
        for(int i=0;i<=j;i++){
          dot_mpi(w, V[i], _tmp0_, _a_);
          checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
          // dot_mpi(w, V[i]) is cublasDotc = w^dag V[i]; modified Gram-Schmidt
          // needs h_ij = V[i]^dag w, i.e. the conjugate.  Without this the
          // Arnoldi update w -= h_ij V[i] projected on the wrong phase and the
          // V basis was not orthogonal (v_i^dag w' = 2i Im h != 0).
          std::complex<T> h_ij = std::conj(std::complex<T>(
              host_vals[_tmp0_].real(), host_vals[_tmp0_].imag()));
          H[Hidx(i,j)] = h_ij;
          LatticeComplex<T> neg_h(-h_ij.real(), -h_ij.imag());
          CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &neg_h, V[i],1,w,1));
          checkCudaErrors(cudaStreamSynchronize(S));
        }
        // h_{j+1,j} = ||w||
        T w_norm2=0;
        {
          CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, w,1,w,1,&dv[_send_tmp_]));
          checkCudaErrors(cudaMemcpyAsync(&host_vals[_send_tmp_],&dv[_send_tmp_],sizeof(LatticeComplex<T>),cudaMemcpyDeviceToHost,S));
          checkCudaErrors(cudaStreamSynchronize(S));
          w_norm2 = mpi_reduce_real(host_vals[_send_tmp_].real());
        }
        T w_norm = sqrt(w_norm2<0?0:w_norm2);
        H[Hidx(j+1,j)] = std::complex<T>(w_norm,0);
        if(w_norm > 1e-30){
          LatticeComplex<T> inv_w(w_norm>1e-30? (T)1/w_norm:0,0);
          checkCudaErrors(cudaMemcpyAsync(V[j+1], w, st.vec_sz*sizeof(LatticeComplex<T>), cudaMemcpyDeviceToDevice, S));
          CUBLAS_CHECK(_cublasScal<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &inv_w, V[j+1],1));
          checkCudaErrors(cudaStreamSynchronize(S));
        } else {
          checkCudaErrors(cudaMemsetAsync(V[j+1],0,st.vec_sz*sizeof(LatticeComplex<T>),S));
        }
        // Apply previous Givens to new column
        for(int i=0;i<j;i++){
          std::complex<T> temp = cs[i]*H[Hidx(i,j)] + sn[i]*H[Hidx(i+1,j)];
          H[Hidx(i+1,j)] = -std::conj(sn[i])*H[Hidx(i,j)] + cs[i]*H[Hidx(i+1,j)];
          H[Hidx(i,j)] = temp;
        }
        // New Givens for H[j][j] and H[j+1][j]
        T h_jj_abs = std::abs(H[Hidx(j,j)]);
        T h_next_abs = std::abs(H[Hidx(j+1,j)]);
        T r_giv = std::sqrt(h_jj_abs*h_jj_abs + h_next_abs*h_next_abs);
        T cs_j=1; std::complex<T> sn_j(0,0);
        if(r_giv > 1e-30){
          cs_j = h_jj_abs / r_giv;
          std::complex<T> h_jj_norm = (h_jj_abs>1e-30)? H[Hidx(j,j)]/h_jj_abs : std::complex<T>(1,0);
          sn_j = std::conj(H[Hidx(j+1,j)]) * h_jj_norm / r_giv;
          H[Hidx(j,j)] = r_giv * h_jj_norm;
          H[Hidx(j+1,j)] = 0;
        } else {
          cs_j=1; sn_j=0;
        }
        cs[j]=cs_j; sn[j]=sn_j;
        // Apply to s
        std::complex<T> s_j = s[j];
        s[j] = cs_j*s_j + sn_j*s[j+1];
        s[j+1] = -std::conj(sn_j)*s_j + cs_j*s[j+1];
        // Check convergence: |s_{j+1}|/beta < tol ?
        T s_next_abs = std::abs(s[j+1]);
        conv_history.push_back(s_next_abs);
        // dev84 GATE window evaluation
        {
          T residual_floor = s_next_abs > (T)1e-30 ? s_next_abs : (T)1e-30;
          double ln_r=std::log((double)residual_floor);
          if(g_win_n==0){ g_win_ln=ln_r; g_win_n=1; }
          else {
            g_win_n++;
            if(g_win_n>=gW){
              double gfac=std::exp((ln_r-g_win_ln)/g_win_n);
              if(g_gate_enabled && gfac>=gTH){ if(++g_fail>=2 && !g_prec_off){
                  g_prec_off=true;
                  if(rank==0&&verbose)
                    log_write<T>("PYQCU::SOLVER::MULTIGRID::\n FGMRES-GATE: preconditioner disabled"
                      " (window factor "+std::to_string(gfac)+" >= "+std::to_string(gTH)+")",rank,true);
                } }
              else g_fail=0;
              g_win_n=0;
            }
          }
        }
        auto j_t1=std::chrono::high_resolution_clock::now();
        tti += std::chrono::duration<double>(j_t1-j_t0).count();
        prof_fine_iter_ms += std::chrono::duration<double,std::milli>(j_t1-j_t0).count();
        if(s_next_abs / b_norm < atol){
          // Solve H*y = s (upper triangular, j+1 cols)
          for(int k=j;k>=0;k--){
            std::complex<T> sum_c = s[k];
            for(int l=k+1;l<=j;l++) sum_c -= H[Hidx(k,l)] * y[l];
            y[k] = sum_c / H[Hidx(k,k)];
          }
          // x += Z*y
          for(int k=0;k<=j;k++){
            LatticeComplex<T> yk(y[k].real(), y[k].imag());
            CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &yk, Z[k],1,st.x,1));
          }
          checkCudaErrors(cudaStreamSynchronize(S));
          total += j+1;
          goto fgmres_done;
        }
        if(j==m-1){
          // Restart: solve and update x, break to outer restart
          for(int k=m-1;k>=0;k--){
            std::complex<T> sum_c = s[k];
            for(int l=k+1;l<m;l++) sum_c -= H[Hidx(k,l)] * y[l];
            y[k] = sum_c / H[Hidx(k,k)];
          }
          for(int k=0;k<m;k++){
            LatticeComplex<T> yk(y[k].real(), y[k].imag());
            CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH, set_ptr->lat_4dim_SC, &yk, Z[k],1,st.x,1));
          }
          checkCudaErrors(cudaStreamSynchronize(S));
          total += m;
          break;
        }
      }
    }
    fgmres_done:
    // Cleanup (drains the stream before each synchronous free; see
    // mg_release_scratch for why cudaFreeAsync cannot be used here on DTK)
    for(int i=0;i<=m;i++) mg_release_scratch(V[i],S);
    for(int i=0;i<m;i++) mg_release_scratch(Z[i],S);
    mg_release_scratch(w,S);
    recover_x_e();
    checkCudaErrors(cudaStreamSynchronize(S));
    // Same diagnostic as run_ca_gcr: the internal Schur norm alone is not the
    // driver's acceptance metric, so log the full-operator relative residual.
    T full_relative_residual = std::numeric_limits<T>::infinity();
    {
      T full_absolute_residual = std::numeric_limits<T>::infinity();
      const std::complex<T> full_dot = fine_dot_host(
          fermion_in_eo, fermion_in_eo, static_cast<int>(2 * st.vec_sz));
      full_relative_residual =
          compute_full_relative_residual(full_dot.real(), full_absolute_residual);
    }
    auto t1=std::chrono::high_resolution_clock::now();
    solve_time_ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    if(rank==0){
      double avg=total>0?tti/total:0;
      T fn=conv_history.empty()?0:conv_history.back();
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n FGMRES Performance:",rank,true);
      log_write<T>("PYQCU::SOLVER::MULTIGRID::\n Total FGMRES iters: "+std::to_string(total),rank,true);
      std::ostringstream tm;tm<<"PYQCU::SOLVER::MULTIGRID::\n Total time: "<<std::fixed<<std::setprecision(6)<<(solve_time_ms/1000.0)<<" s";
      log_write<T>(tm.str(),rank,true);
      std::ostringstream am;am<<"PYQCU::SOLVER::MULTIGRID::\n Avg per iter: "<<std::fixed<<std::setprecision(6)<<avg<<" s";
      log_write<T>(am.str(),rank,true);
      std::ostringstream fm;fm<<"PYQCU::SOLVER::MULTIGRID::\n Final res: "<<std::scientific<<fn
          <<" full relative: "<<full_relative_residual;
      log_write<T>(fm.str(),rank,true);
      std::ostringstream ch;ch<<"CONVERGENCE_HISTORY: ["; for(size_t j=0;j<conv_history.size();j++){if(j>0)ch<<",";ch<<std::scientific<<conv_history[j];} ch<<"]"; log_write<T>(ch.str(),rank,false);
      std::ostringstream sect;
      sect<<"PROF_SECTIONS: fine_iter="<<std::fixed<<std::setprecision(1)
          <<prof_fine_iter_ms<<"ms vcycle="<<prof_vcycle_ms
          <<"ms n_vcycles="<<prof_n_vcycles
          // FGMRES used to drop the coarse breakdown here; the production
          // outer solver is FGMRES, so without these fields the V0 profiling
          // (logs/v202612120024.txt §7) could not attribute the V-cycle cost.
          <<" coarse_solve="<<prof_coarse_solve_ms
          <<"ms coarse_vec="<<prof_coarse_vec_ms
          <<"ms coarse_dslash="<<prof_coarse_dslash_ms
          <<"ms coarse_halo="<<prof_coarse_halo_ms
          <<"ms halo_pack="<<prof_halo_pack_ms
          <<"ms halo_wait="<<prof_halo_wait_ms
          <<"ms coarse_iters="<<prof_n_coarse_iters
          <<" single_checks="<<fine_dot_single_checks
          <<" pair_checks="<<fine_dot_pair_checks
          <<" mpi_logical_complex_reductions="
          <<n_mpi_logical_complex_reductions
          <<" mpi_pair_reductions="<<n_mpi_pair_reductions
          <<" mpi_scalar_reductions="<<n_mpi_scalar_reductions
          <<" mpi_real_reductions="<<n_mpi_real_reductions
          <<" mpi_allreduce_calls="<<n_mpi_allreduce_calls
          <<" mpi_unmodified_pair_reductions="
          <<n_mpi_unmodified_pair_reductions
          <<" mpi_candidate_logical_reductions="
          <<n_mpi_candidate_logical_reductions
          <<" mpi_candidate_pair_reductions="
          <<n_mpi_candidate_pair_reductions
          <<" mpi_candidate_scalar_reductions="
          <<n_mpi_candidate_scalar_reductions
          <<" mpi_pair_fine_dot_host="<<n_mpi_pair_fine_dot_host
          <<" mpi_pair_coarse_dot_slot="<<n_mpi_pair_coarse_dot_slot
          <<" mpi_pair_coarse_dot_host="<<n_mpi_pair_coarse_dot_host
          <<" mpi_pair_dot_coarse="<<n_mpi_pair_dot_coarse
          <<" mpi_pair_mixed_dot_host="<<n_mpi_pair_mixed_dot_host
          <<" mpi_fused_dot_pair_reductions="
          <<n_mpi_fused_dot_pair_reductions
          <<" mpi_explicit_reduction_barriers="
          <<n_mpi_explicit_reduction_barriers;
      log_write<T>(sect.str(),rank,true);
    }
  }



  // ==================================================================
  // Test wrapper — same as run() but also validates the FULL residual.
  // Rebuilds the full-site solution from the parity-split output and
  // computes |b - D·x|/|b| using the full-site fine dslash.
  // ==================================================================
  void run_test() {
    ensure_parity_workspace();
    auto t0=std::chrono::high_resolution_clock::now();run();
    auto t1=std::chrono::high_resolution_clock::now();
    report_stale_cuda_error("run-return");
    double tm=std::chrono::duration<double,std::milli>(t1-t0).count();
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    cudaStream_t S=set_ptr->stream;
    int full_vol=2*levels[0].vol;
    dim3 gf=dim3((full_vol+runtime_block_size()-1)/runtime_block_size()), bf=dim3(runtime_block_size());
    LatticeComplex<T>*dv=static_cast<LatticeComplex<T>*>(set_ptr->device_vals);
    // Patch _lat_4dim_ (in case a coarse solve left it small)
    LatticeComplex<T> fv((T)full_vol,0.0);
    checkCudaErrors(cudaMemcpyAsync(&dv[_lat_4dim_],&fv,sizeof(LatticeComplex<T>),cudaMemcpyHostToDevice,S));
    checkCudaErrors(cudaStreamSynchronize(S));
    // ---- Full-site residual on the MASKED [12,X,Y,Z,T] layout ----
    // b_e/b_o are checkerboard-masked channels (size lat_4dim_SC): b_e holds
    // the even sites with odd sites zero and vice versa, so b_full = b_e+b_o.
    // The old parity_to_full/full_to_parity kernels assumed a [..., T/2]-
    // compressed channel layout, silently dropped the even channel
    // (|b_full| measured 313 vs the true |b| = 444, giving |D*x-b|/|b|~1.16),
    // so we assemble b and D·x from the masked components directly.
    {
      cudaStream_t S=set_ptr->stream;
      const int n=(int)set_ptr->lat_4dim_SC;               // one masked channel
      LatticeComplex<T> *xe=static_cast<LatticeComplex<T>*>(fermion_out_eo);
      LatticeComplex<T> *xo=static_cast<LatticeComplex<T>*>(fermion_out_eo)+n;
      // vec0 = D_ee·x_e - κ·H_eo·x_o = (D·x)_e
      clover_dslash_ee.give(xe, set_ptr->device_vec0);
      wilson_dslash.run_eo(set_ptr->device_vec1,xo,gauge);
      checkCudaErrors(cudaStreamSynchronize(S));
      LatticeComplex<T> neg_kap(-kappa_val,0.0);
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,n,&neg_kap,
          set_ptr->device_vec1,1,set_ptr->device_vec0,1));
      checkCudaErrors(cudaStreamSynchronize(S));
      // vec2 = D_oo·x_o - κ·H_oe·x_e = (D·x)_o
      clover_dslash_oo.give(xo, set_ptr->device_vec2);
      wilson_dslash.run_oe(set_ptr->device_vec1,xe,gauge);
      checkCudaErrors(cudaStreamSynchronize(S));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,n,&neg_kap,
          set_ptr->device_vec1,1,set_ptr->device_vec2,1));
      checkCudaErrors(cudaStreamSynchronize(S));
      // parity_dst = b_e + b_o - (D·x)_e - (D·x)_o = b - D·x (masked full-site)
      LatticeComplex<T> one(1,0), mone(-1,0);
      CUBLAS_CHECK(_cublasCopy<T>(set_ptr->cublasH,n*_REAL_IMAG_,
          (T*)b_e,1,(T*)parity_dst,1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,n,&one,(T*)b_o,1,(T*)parity_dst,1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,n,&mone,
          (T*)set_ptr->device_vec0,1,(T*)parity_dst,1));
      CUBLAS_CHECK(_cublasAxpy<T>(set_ptr->cublasH,n,&mone,
          (T*)set_ptr->device_vec2,1,(T*)parity_dst,1));
      checkCudaErrors(cudaStreamSynchronize(S));
      // |b|² = |b_e|² + |b_o|² (masked channels are disjoint site sets)
      LatticeComplex<T> ht;
      CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[_a_],n,parity_dst,1,parity_dst,1,&dv[_send_tmp_]));
      checkCudaErrors(cudaMemcpyAsync(&ht,&dv[_send_tmp_],sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToHost,set_ptr->streams[_a_]));
      mpi_reduction_barrier();
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      T gn=mpi_reduce_real(ht.real());mpi_reduction_barrier();
      T dn=sqrt(gn<0?0:gn);
      CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[_a_],n,b_e,1,b_e,1,&dv[_send_tmp_]));
      checkCudaErrors(cudaMemcpyAsync(&ht,&dv[_send_tmp_],sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToHost,set_ptr->streams[_a_]));
      mpi_reduction_barrier();
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      T gbe=mpi_reduce_real(ht.real());mpi_reduction_barrier();
      CUBLAS_CHECK(_cublasDot<T>(set_ptr->cublasHs[_a_],n,b_o,1,b_o,1,&dv[_send_tmp_]));
      checkCudaErrors(cudaMemcpyAsync(&ht,&dv[_send_tmp_],sizeof(LatticeComplex<T>),
          cudaMemcpyDeviceToHost,set_ptr->streams[_a_]));
      mpi_reduction_barrier();
      checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
      T gbo=mpi_reduce_real(ht.real());mpi_reduction_barrier();
      T nb=sqrt(gbe+gbo);
      T rd=(nb>(T)1e-30)?dn/nb:dn;
      report_stale_cuda_error("before-report");
      if(rank==0){
        printf("=== MULTIGRID SOLVER REPORT ===\nTotal time: %.3f ms (%.3f s)\n",tm,tm/1000.);
        printf("Solve time: %.3f ms\n",solve_time_ms);
        printf("Levels: %d, Restart: %d\n",num_levels,num_restart);
        printf("Convergence history entries: %zu\n",conv_history.size());
        if(!conv_history.empty()){printf("Initial residual: %.6e\n",conv_history[0]);
          printf("Final residual:   %.6e\n",conv_history.back());}
        printf("Relative residual |D*x - b|/|b|: %.6e\n",rd);
        printf("VERIFY: |b_full|=%.6e |Dx-b|=%.6e (|b_e|^2=%.4e |b_o|^2=%.4e)\n",nb,dn,gbe,gbo);
      }
    }
    // DTK returns cudaErrorNotSupported (801) from cudaFreeAsync while the
    // stream still has queued work.  A free issued by a scratch path can leave
    // that code as the sticky last error and turn a converged solve into a
    // spurious failure at this final check (observed on L24x64 2 rank with
    // coarse_max_iter=0).  Only that specific code is cleared; every other
    // sticky error still propagates.
    set_ptr->err = cudaGetLastError();
    if (set_ptr->err == cudaErrorNotSupported) {
      if (rank == 0)
        log_write<T>("PYQCU::SOLVER::MULTIGRID::\n cleared stale "
                     "cudaErrorNotSupported (801) after a converged solve",
                     rank, true);
      set_ptr->err = cudaSuccess;
      cudaGetLastError();
    }
    checkCudaErrors(set_ptr->err);
  }

  // ==================================================================
  // Cleanup
  // ==================================================================
  void end() {
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_a_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_b_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_c_]));
    checkCudaErrors(cudaStreamSynchronize(set_ptr->streams[_d_]));

    auto F=[&](void*&p){if(p){cudaFreeAsync(p,set_ptr->stream);p=nullptr;}};
    F(b__o);F(r0);F(rt0);F(p0);F(v0);F(s0);F(t0);
    F(r_full);F(e_odd_buf);
    F(parity_tmp);F(parity_dst);F(coarse_partials);
    F(fine_dot_pair_partials);
    if (fine_dot_pair_counter != nullptr) {
      checkCudaErrors(cudaFreeAsync(fine_dot_pair_counter, set_ptr->stream));
      fine_dot_pair_counter = nullptr;
    }
    if (coarse_breakdown != nullptr) {
      checkCudaErrors(cudaFreeAsync(coarse_breakdown, set_ptr->stream));
      coarse_breakdown = nullptr;
    }
    if(check_host!=nullptr){cudaFreeHost(check_host);check_host=nullptr;check_dev=nullptr;}
    for (int i = 0; i < 8; ++i) { F(sit_inv[i]); F(coarse_z[i]); }
    for (int i = 1; i < num_levels; ++i) {
      levels[i].free_all(set_ptr->stream);
      coarse_exchange[i].release();
    }
    if (mixed_levels != nullptr) {
      for (int i = 1; i < num_levels; ++i)
        mixed_levels[i].free_all(set_ptr->stream);
      delete[] mixed_levels;
      mixed_levels = nullptr;
    }
    // dev84: free captured coarse-solve graphs
    for(int l=0;l<8;l++){
      if(graph_exec[l]!=nullptr){cudaGraphExecDestroy(graph_exec[l]);graph_exec[l]=nullptr;}
      if(graph[l]!=nullptr){cudaGraphDestroy(graph[l]);graph[l]=nullptr;}
      graph_ready[l]=false;
    }
    if (fine64_set != nullptr) {
      fine64_ee_inv.end();
      fine64_oo.end();
      auto F64 = [&](void *&p) {
        if (p != nullptr) {
          checkCudaErrors(cudaFreeAsync(p, fine64_set->stream));
          p = nullptr;
        }
      };
      F64(fine64_gauge);
      F64(fine64_vec0); F64(fine64_vec1); F64(fine64_x); F64(fine64_r);
      F64(fine64_tmp);
      F64(fine64_dot_pair_partials);
      if (fine64_dot_pair_counter != nullptr) {
        checkCudaErrors(cudaFreeAsync(fine64_dot_pair_counter,
                                      fine64_set->stream));
        fine64_dot_pair_counter = nullptr;
      }
      fine64_dot_pair_blocks = 0;
      checkCudaErrors(cudaStreamSynchronize(fine64_set->stream));
      fine64_set->end();
      delete fine64_set;
      fine64_set = nullptr;
      fine64_enabled = false;
    }
    delete[] levels;levels=nullptr;delete[] null_vecs;null_vecs=nullptr;
    delete[] hop_nn;hop_nn=nullptr;delete[] hop_diag;hop_diag=nullptr;
    delete[] sit_packed;sit_packed=nullptr;
    delete[] null_vecs_left;null_vecs_left=nullptr;
    checkCudaErrors(cudaStreamSynchronize(set_ptr->stream));
  }
};

} // namespace qcu
#endif
