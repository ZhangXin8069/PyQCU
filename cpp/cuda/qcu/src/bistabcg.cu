#include "../include/qcu.h"
#pragma optimize(5)
namespace qcu {
// ALGORITHM-NOTE (2026-12-18): BiCGStab scalar/vector updates and specialized
// reduction kernels.
// Common conventions:
//   * All scalars (rho, rho_prev, alpha, beta, omega, tmp0/1, send_tmp,
//     norm2_tmp, diff2_tmp) reside in `device_vals` (a LatticeComplex<T> array;
//     slot indices in define.h); kernels do not pass scalars via host, and the
//     iteration loop performs no D2H synchronization except for explicit
//     stopping checks.
//   * `bistabcg_give_*` are device-side scalar updates (1 thread): 1beta/1beta_rp,
//     1rho_prev, 1alpha, 1omega, 1diff2 correspond to the BiCGStab scalar
//     recurrences.
//   * `bistabcg_give_b_e/b_o/b__o/dest_o` construct/reconstruct the odd-even
//     Schur half-field combinations (including the kappa factor; `_LAT_SC_=12`
//     components/site, `_lat_4dim_` reads the halved parity-compressed length).
//   * `bistabcg_give_rr/p/s/x_o/r` and `give_r_x` are vector updates; `give_r_x`
//     fuses r=s-omega*t and x+=alpha*p+omega*s into a single traversal;
//     `give_r_x_mixed` is the fused update specialization for the c128 solution
//     vector and c64 Krylov vectors (mixed G40 / MG mixed).
//   * Dot-product specialization: `bistabcg_dot_complete` /
//     `bistabcg_dot_pair_complete` use a two-pass block tree reduction + an
//     `atomicInc` completion ticket (used only to elect the last block, not
//     non-deterministic floating-point atomicAdd); the last block sums partials
//     in **fixed partial order** and writes the result; the pair version reads
//     `left/right0/right1` once to obtain both `<left,right0>` and
//     `<left,right1>` (typically `<t,s>` and `<t,t>`), saving one global read
//     and one synchronization. It is better suited than cublasDot to small/medium
//     vectors and high-frequency single-rank loops (see AGENTS.md pair/single
//     dot records).
//   * `bistabcg_cast/add/sub_vec` are cross-precision mirror copy/accumulate
//     operations for mixed precision.
// Changing any scalar update order or reduction partial order changes rounding
// and iteration counts; cross-backend/cross-version comparisons must use
// independent true residual and solution differences
// (see docs/kupl_vs_cuda_algorithms_20261114.md §5).
template <typename T> __global__ void bistabcg_give_1beta(void *device_vals) {
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  vals[_beta_] =
      (vals[_rho_] / vals[_rho_prev_]) * (vals[_alpha_] / vals[_omega_]);
}
template <typename T>
__global__ void bistabcg_give_1beta_rp(void *device_vals) {
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  vals[_beta_] =
      (vals[_rho_] / vals[_rho_prev_]) * (vals[_alpha_] / vals[_omega_]);
  vals[_rho_prev_] = vals[_rho_];
}
template <typename T>
__global__ void bistabcg_give_1rho_prev(void *device_vals) {
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  vals[_rho_prev_] = vals[_rho_];
}
template <typename T> __global__ void bistabcg_give_1alpha(void *device_vals) {
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  vals[_alpha_] = vals[_rho_] / vals[_tmp0_];
}
template <typename T> __global__ void bistabcg_give_1omega(void *device_vals) {
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  vals[_omega_] = vals[_tmp0_] / vals[_tmp1_];
}
template <typename T> __global__ void bistabcg_give_1diff2(void *device_vals) {
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  vals[_diff2_tmp_] = vals[_diff2_tmp_] / vals[_norm2_tmp_];
}
template <typename T>
__global__ void bistabcg_give_b_e(void *device_b_e, void *device_ans_e,
                                  void *device_vec0, T kappa,
                                  void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *b_e = (static_cast<LatticeComplex<T> *>(device_b_e) + idx);
  LatticeComplex<T> *ans_e =
      (static_cast<LatticeComplex<T> *>(device_ans_e) + idx);
  LatticeComplex<T> *vec0 =
      (static_cast<LatticeComplex<T> *>(device_vec0) + idx);
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    b_e[i] = ans_e[i] - vec0[i] * kappa; // b_e=ans_e-kappa*D_eo(ans_o)
  }
}
template <typename T>
__global__ void bistabcg_give_b_o(void *device_b_o, void *device_ans_o,
                                  void *device_vec1, T kappa,
                                  void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *b_o = (static_cast<LatticeComplex<T> *>(device_b_o) + idx);
  LatticeComplex<T> *ans_o =
      (static_cast<LatticeComplex<T> *>(device_ans_o) + idx);
  LatticeComplex<T> *vec1 =
      (static_cast<LatticeComplex<T> *>(device_vec1) + idx);
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    b_o[i] = ans_o[i] - vec1[i] * kappa; // b_o=ans_o-kappa*D_oe(ans_e)
  }
}
template <typename T>
__global__ void bistabcg_give_b__o(void *device_b__o, void *device_b_o,
                                   void *device_vec0, T kappa,
                                   void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *b__o =
      (static_cast<LatticeComplex<T> *>(device_b__o) + idx);
  LatticeComplex<T> *b_o = (static_cast<LatticeComplex<T> *>(device_b_o) + idx);
  LatticeComplex<T> *vec0 =
      (static_cast<LatticeComplex<T> *>(device_vec0) + idx);
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    b__o[i] = b_o[i] + vec0[i] * kappa; // b__o=b_o+kappa*D_oe(b_e)
  }
}
template <typename T>
__global__ void bistabcg_give_dest_o(void *device_dest_o, void *device_src_o,
                                     void *device_vec1, T kappa,
                                     void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *dest_o =
      (static_cast<LatticeComplex<T> *>(device_dest_o) + idx);
  LatticeComplex<T> *src_o =
      (static_cast<LatticeComplex<T> *>(device_src_o) + idx);
  LatticeComplex<T> *vec1 =
      (static_cast<LatticeComplex<T> *>(device_vec1) + idx);
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    // NOTE: kappa^2 is correct for odd-preconditioned Clover-Wilson system.
    // The preconditioned system is M_oo - kappa^2 * M_oe * M_ee^{-1} * M_eo.
    // After solving for x_o, the even-site solution is:
    //   x_e = M_ee^{-1} (b_e - kappa * M_eo * x_o)
    //   dest_o = ans_o - kappa^2 * tmp1   (where tmp1 = M_oe * x_e / kappa)
    // The extra kappa comes from the Wilson hopping term's kappa factor.
    dest_o[i] = src_o[i] - vec1[i] * kappa * kappa; // kappa^2 in odd-preconditioned system
  }
}
template <typename T>
__global__ void bistabcg_give_rr(void *device_r, void *device_b__o,
                                 void *device_r_tilde, void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *r = (static_cast<LatticeComplex<T> *>(device_r) + idx);
  LatticeComplex<T> *b__o =
      (static_cast<LatticeComplex<T> *>(device_b__o) + idx);
  LatticeComplex<T> *r_tilde =
      (static_cast<LatticeComplex<T> *>(device_r_tilde) + idx);
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    r[i] = b__o[i] - r[i];
    r_tilde[i] = r[i];
  }
}
template <typename T>
__global__ void bistabcg_give_p(void *device_p, void *device_r, void *device_v,
                                void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *p = (static_cast<LatticeComplex<T> *>(device_p) + idx);
  LatticeComplex<T> *r = (static_cast<LatticeComplex<T> *>(device_r) + idx);
  LatticeComplex<T> *v = (static_cast<LatticeComplex<T> *>(device_v) + idx);
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> beta;
  beta = vals[_beta_];
  LatticeComplex<T> omega;
  omega = vals[_omega_];
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    p[i] = r[i] + (p[i] - v[i] * omega) * beta;
  }
}
template <typename T>
__global__ void bistabcg_give_s(void *device_s, void *device_r, void *device_v,
                                void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *s = (static_cast<LatticeComplex<T> *>(device_s) + idx);
  LatticeComplex<T> *r = (static_cast<LatticeComplex<T> *>(device_r) + idx);
  LatticeComplex<T> *v = (static_cast<LatticeComplex<T> *>(device_v) + idx);
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> alpha;
  alpha = vals[_alpha_];
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    s[i] = r[i] - v[i] * alpha;
  }
}
template <typename T>
__global__ void bistabcg_give_x_o(void *device_x_o, void *device_p,
                                  void *device_s, void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *x_o = (static_cast<LatticeComplex<T> *>(device_x_o) + idx);
  LatticeComplex<T> *p = (static_cast<LatticeComplex<T> *>(device_p) + idx);
  LatticeComplex<T> *s = (static_cast<LatticeComplex<T> *>(device_s) + idx);
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> alpha;
  alpha = vals[_alpha_];
  LatticeComplex<T> omega;
  omega = vals[_omega_];
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    x_o[i] = x_o[i] + p[i] * alpha + s[i] * omega;
  }
}
template <typename T>
__global__ void bistabcg_give_r_x(void *device_r, void *device_x_o,
                                  void *device_p, void *device_s,
                                  void *device_tt, void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *r = (static_cast<LatticeComplex<T> *>(device_r) + idx);
  LatticeComplex<T> *x_o =
      (static_cast<LatticeComplex<T> *>(device_x_o) + idx);
  LatticeComplex<T> *p = (static_cast<LatticeComplex<T> *>(device_p) + idx);
  LatticeComplex<T> *s = (static_cast<LatticeComplex<T> *>(device_s) + idx);
  LatticeComplex<T> *t = (static_cast<LatticeComplex<T> *>(device_tt) + idx);
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  const LatticeComplex<T> alpha = vals[_alpha_];
  const LatticeComplex<T> omega = vals[_omega_];
  int _ = int(vals[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    r[i] = s[i] - t[i] * omega;
    x_o[i] = x_o[i] + p[i] * alpha + s[i] * omega;
  }
}
template <typename T, typename ScalarT>
__global__ void bistabcg_give_r_x_mixed(
    void *device_r, void *device_x_o, void *device_p, void *device_s,
    void *device_tt, void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<ScalarT> *r =
      static_cast<LatticeComplex<ScalarT> *>(device_r) + idx;
  LatticeComplex<T> *x_o =
      static_cast<LatticeComplex<T> *>(device_x_o) + idx;
  LatticeComplex<ScalarT> *p =
      static_cast<LatticeComplex<ScalarT> *>(device_p) + idx;
  LatticeComplex<ScalarT> *s =
      static_cast<LatticeComplex<ScalarT> *>(device_s) + idx;
  LatticeComplex<ScalarT> *t =
      static_cast<LatticeComplex<ScalarT> *>(device_tt) + idx;
  LatticeComplex<ScalarT> *vals =
      static_cast<LatticeComplex<ScalarT> *>(device_vals);
  const LatticeComplex<ScalarT> alpha_s = vals[_alpha_];
  const LatticeComplex<ScalarT> omega_s = vals[_omega_];
  const LatticeComplex<T> alpha(static_cast<T>(alpha_s._data.x),
                                static_cast<T>(alpha_s._data.y));
  const LatticeComplex<T> omega(static_cast<T>(omega_s._data.x),
                                static_cast<T>(omega_s._data.y));
  int _ = int(vals[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    r[i] = s[i] - t[i] * omega_s;
    const LatticeComplex<T> p_t(static_cast<T>(p[i]._data.x),
                                static_cast<T>(p[i]._data.y));
    const LatticeComplex<T> s_t(static_cast<T>(s[i]._data.x),
                                static_cast<T>(s[i]._data.y));
    x_o[i] = x_o[i] + p_t * alpha + s_t * omega;
  }
}
template <typename T>
__global__ void bistabcg_give_r(void *device_r, void *device_s, void *device_tt,
                                void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *r = (static_cast<LatticeComplex<T> *>(device_r) + idx);
  LatticeComplex<T> *s = (static_cast<LatticeComplex<T> *>(device_s) + idx);
  LatticeComplex<T> *t = (static_cast<LatticeComplex<T> *>(device_tt) + idx);
  LatticeComplex<T> *vals = static_cast<LatticeComplex<T> *>(device_vals);
  LatticeComplex<T> omega;
  omega = vals[_omega_];
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    r[i] = s[i] - t[i] * omega;
  }
}
template <typename T, int block_size>
__global__ void bistabcg_dot_complete(
    const LatticeComplex<T> *left, const LatticeComplex<T> *right, int n,
    int block_count, LatticeComplex<T> *partials, LatticeComplex<T> *result,
    unsigned int *completion_counter) {
  // SPECIALIZATION-NOTE (single-pass deterministic dot):
  // Grid-stride over n, block-shared tree reduction into partials[block],
  // then the LAST block (selected by atomicInc on completion_counter, reset
  // asynchronously before launch by the caller) performs a second tree
  // reduction over partials in fixed block order.  No floating-point atomicAdd
  // is used anywhere, so the result is deterministic for a fixed launch grid;
  // `__threadfence()` is required before the counter increment.  Caller
  // resets completion_counter with cudaMemsetAsync each launch.
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared[block_size];
  __shared__ int is_last_block;

  const int block = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int index = block * block_size + thread;
  const int stride = block_count * block_size;
  LatticeComplex<T> sum((T)0, (T)0);
  for (int i = index; i < n; i += stride)
    sum += left[i].conj() * right[i];

  shared[thread].x = sum.real();
  shared[thread].y = sum.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared[thread].x += shared[thread + width].x;
      shared[thread].y += shared[thread + width].y;
    }
    __syncthreads();
  }

  if (thread == 0) {
    partials[block] = LatticeComplex<T>(shared[0].x, shared[0].y);
    __threadfence();
    const unsigned int ticket = atomicInc(
        completion_counter, static_cast<unsigned int>(block_count - 1));
    is_last_block = ticket == static_cast<unsigned int>(block_count - 1);
  }
  __syncthreads();
  if (!is_last_block) return;

  sum = LatticeComplex<T>((T)0, (T)0);
  for (int i = thread; i < block_count; i += block_size)
    sum += partials[i];
  shared[thread].x = sum.real();
  shared[thread].y = sum.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared[thread].x += shared[thread + width].x;
      shared[thread].y += shared[thread + width].y;
    }
    __syncthreads();
  }
  if (thread == 0)
    *result = LatticeComplex<T>(shared[0].x, shared[0].y);
}
template <typename T, int block_size>
__global__ void bistabcg_dot_pair_complete(
    const LatticeComplex<T> *left, const LatticeComplex<T> *right0,
    const LatticeComplex<T> *right1, int n, int block_count,
    LatticeComplex<T> *partials, LatticeComplex<T> *result0,
    LatticeComplex<T> *result1, unsigned int *completion_counter) {
  // SPECIALIZATION-NOTE (fused pair dot): reads `left` once and accumulates
  // <left,right0> and <left,right1> in the same block-stride loop, then uses
  // one shared completion ticket to reduce both.  Used by the single-rank
  // Clover BiCGStab/MG fast path for (<t,s>, <t,t>) at each iteration
  // (replaces two cuBLAS calls + host round-trips).  Determinism rules are
  // identical to bistabcg_dot_complete: fixed partial order, no float atomics,
  // `__threadfence()` before ticket, asynchronous counter reset by caller.
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data shared0[block_size];
  __shared__ complex_data shared1[block_size];
  __shared__ int is_last_block;

  const int block = static_cast<int>(blockIdx.x);
  const int thread = static_cast<int>(threadIdx.x);
  const int index = block * block_size + thread;
  const int stride = block_count * block_size;
  LatticeComplex<T> sum0((T)0, (T)0);
  LatticeComplex<T> sum1((T)0, (T)0);
  for (int i = index; i < n; i += stride) {
    const LatticeComplex<T> conjugate_left = left[i].conj();
    sum0 += conjugate_left * right0[i];
    sum1 += conjugate_left * right1[i];
  }
  shared0[thread].x = sum0.real();
  shared0[thread].y = sum0.imag();
  shared1[thread].x = sum1.real();
  shared1[thread].y = sum1.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared0[thread].x += shared0[thread + width].x;
      shared0[thread].y += shared0[thread + width].y;
      shared1[thread].x += shared1[thread + width].x;
      shared1[thread].y += shared1[thread + width].y;
    }
    __syncthreads();
  }

  if (thread == 0) {
    partials[block] = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    partials[block_count + block] =
        LatticeComplex<T>(shared1[0].x, shared1[0].y);
    __threadfence();
    const unsigned int ticket = atomicInc(
        completion_counter, static_cast<unsigned int>(block_count - 1));
    is_last_block = ticket == static_cast<unsigned int>(block_count - 1);
  }
  __syncthreads();
  if (!is_last_block) return;

  sum0 = LatticeComplex<T>((T)0, (T)0);
  sum1 = LatticeComplex<T>((T)0, (T)0);
  for (int i = thread; i < block_count; i += block_size) {
    sum0 += partials[i];
    sum1 += partials[block_count + i];
  }
  shared0[thread].x = sum0.real();
  shared0[thread].y = sum0.imag();
  shared1[thread].x = sum1.real();
  shared1[thread].y = sum1.imag();
  __syncthreads();
  for (int width = block_size / 2; width > 0; width >>= 1) {
    if (thread < width) {
      shared0[thread].x += shared0[thread + width].x;
      shared0[thread].y += shared0[thread + width].y;
      shared1[thread].x += shared1[thread + width].x;
      shared1[thread].y += shared1[thread + width].y;
    }
    __syncthreads();
  }
  if (thread == 0) {
    *result0 = LatticeComplex<T>(shared0[0].x, shared0[0].y);
    *result1 = LatticeComplex<T>(shared1[0].x, shared1[0].y);
  }
}
template <typename T>
__global__ void bistabcg_give_diff2(void *device_x, void *device_ans,
                                    void *device_vec, void *device_vals) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  LatticeComplex<T> *x = (static_cast<LatticeComplex<T> *>(device_x) + idx);
  LatticeComplex<T> *ans = (static_cast<LatticeComplex<T> *>(device_ans) + idx);
  LatticeComplex<T> *vec = (static_cast<LatticeComplex<T> *>(device_vec) + idx);
  int _ = int(((LatticeComplex<T> *)device_vals)[_lat_4dim_]._data.x);
  for (int i = 0; i < _LAT_SC_ * _; i += _) {
    vec[i] = x[i] - ans[i];
  }
}
// ---------------------------------------------------------------------------
// G40 precision bridges.  A grid-stride loop keeps every launch within the
// 65535-block limit on large lattices (L24/L48); the arithmetic is a plain
// element-wise conversion so it is bit-exact for c64 -> c128 and correctly
// rounded for c128 -> c64.
// ---------------------------------------------------------------------------
template <typename Dst, typename Src>
__global__ void bistabcg_cast_vec(LatticeComplex<Dst> *dst,
                                  const LatticeComplex<Src> *src, size_t n) {
  // SPECIALIZATION-NOTE (mixed-precision mirror kernels):
  // G40 mixed Clover BiCGStab / MG mixed precision keep a c64 Krylov vector
  // mirror.  cast_vec is a bit-exact c64->c128 widen / correctly-rounded
  // c128->c64 narrow; add_vec/sub_vec update the c128 accumulator from a c64
  // vector element-wise.  Keep explicit casts inside the kernel (never pass a
  // void* mirror with a mismatched element size).
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; index < n; index += stride) {
    dst[index] = LatticeComplex<Dst>(static_cast<Dst>(src[index]._data.x),
                                     static_cast<Dst>(src[index]._data.y));
  }
}
template <typename Dst, typename Src>
__global__ void bistabcg_add_vec(LatticeComplex<Dst> *dst,
                                 const LatticeComplex<Src> *src, size_t n) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; index < n; index += stride) {
    dst[index] = LatticeComplex<Dst>(
        dst[index]._data.x + static_cast<Dst>(src[index]._data.x),
        dst[index]._data.y + static_cast<Dst>(src[index]._data.y));
  }
}
template <typename Dst, typename Src>
__global__ void bistabcg_sub_vec(LatticeComplex<Dst> *dst,
                                 const LatticeComplex<Src> *src, size_t n) {
  size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; index < n; index += stride) {
    dst[index] = LatticeComplex<Dst>(
        dst[index]._data.x - static_cast<Dst>(src[index]._data.x),
        dst[index]._data.y - static_cast<Dst>(src[index]._data.y));
  }
}
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void bistabcg_give_1beta<double>(void *device_vals);
template __global__ void bistabcg_give_1beta_rp<double>(void *device_vals);
template __global__ void bistabcg_give_1rho_prev<double>(void *device_vals);
template __global__ void bistabcg_give_1alpha<double>(void *device_vals);
template __global__ void bistabcg_give_1omega<double>(void *device_vals);
template __global__ void bistabcg_give_1diff2<double>(void *device_vals);
template __global__ void
bistabcg_give_b_e<double>(void *device_b_e, void *device_ans_e,
                          void *device_vec0, double kappa, void *device_vals);
template __global__ void
bistabcg_give_b_o<double>(void *device_b_o, void *device_ans_o,
                          void *device_vec1, double kappa, void *device_vals);
template __global__ void
bistabcg_give_b__o<double>(void *device_b__o, void *device_b_o,
                           void *device_vec0, double kappa, void *device_vals);
template __global__ void bistabcg_give_dest_o<double>(void *device_dest_o,
                                                      void *device_src_o,
                                                      void *device_vec1,
                                                      double kappa,
                                                      void *device_vals);
template __global__ void bistabcg_give_rr<double>(void *device_r,
                                                  void *device_b__o,
                                                  void *device_r_tilde,
                                                  void *device_vals);
template __global__ void bistabcg_give_p<double>(void *device_p, void *device_r,
                                                 void *device_v,
                                                 void *device_vals);
template __global__ void bistabcg_give_s<double>(void *device_s, void *device_r,
                                                 void *device_v,
                                                 void *device_vals);
template __global__ void bistabcg_give_x_o<double>(void *device_x_o,
                                                   void *device_p,
                                                   void *device_s,
                                                   void *device_vals);
template __global__ void bistabcg_give_r_x<double>(
    void *device_r, void *device_x_o, void *device_p, void *device_s,
    void *device_tt, void *device_vals);
template __global__ void bistabcg_give_r_x_mixed<double, float>(
    void *device_r, void *device_x_o, void *device_p, void *device_s,
    void *device_tt, void *device_vals);
template __global__ void bistabcg_give_r<double>(void *device_r, void *device_s,
                                                 void *device_tt,
                                                 void *device_vals);
template __global__ void bistabcg_dot_complete<double, 256>(
    const LatticeComplex<double> *left, const LatticeComplex<double> *right,
    int n, int block_count, LatticeComplex<double> *partials,
    LatticeComplex<double> *result, unsigned int *completion_counter);
template __global__ void bistabcg_dot_pair_complete<double, 256>(
    const LatticeComplex<double> *left, const LatticeComplex<double> *right0,
    const LatticeComplex<double> *right1, int n, int block_count,
    LatticeComplex<double> *partials, LatticeComplex<double> *result0,
    LatticeComplex<double> *result1, unsigned int *completion_counter);
template __global__ void bistabcg_give_diff2<double>(void *device_x,
                                                     void *device_ans,
                                                     void *device_vec,
                                                     void *device_vals);
template __global__ void bistabcg_cast_vec<float, double>(
    LatticeComplex<float> *dst, const LatticeComplex<double> *src, size_t n);
template __global__ void bistabcg_cast_vec<double, float>(
    LatticeComplex<double> *dst, const LatticeComplex<float> *src, size_t n);
template __global__ void bistabcg_add_vec<double, float>(
    LatticeComplex<double> *dst, const LatticeComplex<float> *src, size_t n);
template __global__ void bistabcg_sub_vec<double, float>(
    LatticeComplex<double> *dst, const LatticeComplex<float> *src, size_t n);
//@@@CUDA_TEMPLATE_FOR_DEVICE@@@
template __global__ void bistabcg_give_1beta<float>(void *device_vals);
template __global__ void bistabcg_give_1beta_rp<float>(void *device_vals);
template __global__ void bistabcg_give_1rho_prev<float>(void *device_vals);
template __global__ void bistabcg_give_1alpha<float>(void *device_vals);
template __global__ void bistabcg_give_1omega<float>(void *device_vals);
template __global__ void bistabcg_give_1diff2<float>(void *device_vals);
template __global__ void
bistabcg_give_b_e<float>(void *device_b_e, void *device_ans_e,
                         void *device_vec0, float kappa, void *device_vals);
template __global__ void
bistabcg_give_b_o<float>(void *device_b_o, void *device_ans_o,
                         void *device_vec1, float kappa, void *device_vals);
template __global__ void
bistabcg_give_b__o<float>(void *device_b__o, void *device_b_o,
                          void *device_vec0, float kappa, void *device_vals);
template __global__ void
bistabcg_give_dest_o<float>(void *device_dest_o, void *device_src_o,
                            void *device_vec1, float kappa, void *device_vals);
template __global__ void bistabcg_give_rr<float>(void *device_r,
                                                 void *device_b__o,
                                                 void *device_r_tilde,
                                                 void *device_vals);
template __global__ void bistabcg_give_p<float>(void *device_p, void *device_r,
                                                void *device_v,
                                                void *device_vals);
template __global__ void bistabcg_give_s<float>(void *device_s, void *device_r,
                                                void *device_v,
                                                void *device_vals);
template __global__ void bistabcg_give_x_o<float>(void *device_x_o,
                                                  void *device_p,
                                                  void *device_s,
                                                  void *device_vals);
template __global__ void bistabcg_give_r_x<float>(
    void *device_r, void *device_x_o, void *device_p, void *device_s,
    void *device_tt, void *device_vals);
template __global__ void bistabcg_give_r<float>(void *device_r, void *device_s,
                                                void *device_tt,
                                                void *device_vals);
template __global__ void bistabcg_dot_complete<float, 256>(
    const LatticeComplex<float> *left, const LatticeComplex<float> *right,
    int n, int block_count, LatticeComplex<float> *partials,
    LatticeComplex<float> *result, unsigned int *completion_counter);
template __global__ void bistabcg_dot_pair_complete<float, 256>(
    const LatticeComplex<float> *left, const LatticeComplex<float> *right0,
    const LatticeComplex<float> *right1, int n, int block_count,
    LatticeComplex<float> *partials, LatticeComplex<float> *result0,
    LatticeComplex<float> *result1, unsigned int *completion_counter);
template __global__ void bistabcg_give_diff2<float>(void *device_x,
                                                    void *device_ans,
                                                    void *device_vec,
                                                    void *device_vals);
} // namespace qcu
