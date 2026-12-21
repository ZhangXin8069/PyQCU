#include "../include/qcu.h"
#include "../include/multigrid_quda_setup.h"
#include "../python/pyqcu.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#pragma optimize(5)
namespace qcu {
namespace cg = cooperative_groups;
// ALGORITHM-NOTE (2026-12-18): multigrid.cu is the kernel implementation library
// for Legacy-MG, paired with the host-side flow in
// include/lattice_clover_multigrid.h. Reading order (also the sections in this
// file):
//   1. Geometry/layout: all coarse vectors are C-order `[E, X, Y, Z, Lt]`; the
//      blocked layout of `sitting`/`hop_nn`/`hop_diag` matches the
//      `multigrid_coarse_dslash_wide` documentation (the 32 signed shift table
//      `multigrid_coarse_shift_component_host` is in lattice_multigrid.h;
//      33-tensor = on-site + 8 NN + 24 diagonal). The blocked layout of
//      null-vectors `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]` and plain
//      `[E,e,Xf,Yf,Zf,Tf]` are shape aliases of the same memory address (the
//      mixed-radix identity of `multigrid_null_index` holds; transpose is
//      forbidden; see the 2026-12-13 note above that function).
//   2. null-vector block orthogonalization
//      `multigrid_local_orthogonalize_cgs2`, and the local stencil builder
//      kernel chain (gather_gauge -> fill_source -> onsite_inverse ->
//      onsite_subtract -> restrict_stencil / patch_restrict_stencil): first
//      compute S·V on the patch, then do block contraction over 33 coarse
//      shifts; tagged/QUDA setup is implemented in multigrid_quda_setup.h.
//   3. Transfers: `multigrid_restrict/prolong` and mixed-precision `*_cast`
//      (explicit element-wise c64/c128 movement); per-coarse-block local
//      orthogonalization/normalization of blocked lonv is in
//      `multigrid_local_orthogonalize_cgs2`.
//   4. Coarse operator: `multigrid_coarse_dslash_wide` (single rank/full-lattice
//      33-tensor), `multigrid_coarse_dslash_wide_halo` (multi-rank padded halo
//      [E,X+2,...]), `_region`/`_split` (8-lane E_in split, see the R3 note above
//      the function; must keep the boundary/patch filter bit-identical to the
//      thread-per-output version).
//   5. Coarse solve: `multigrid_coarse_solve` (cooperative single-block guarded
//      BiCGStab, with device-side scalars and no host synchronization) and
//      `multigrid_coarse_solve_cg`; since the Schur coarse operator is
//      non-Hermitian, the main path is BiCGStab, CG is historical/comparison
//      only.
//   6. null vectors: `launch_multigrid_build_null_vectors` implements
//      block-subspace inverse iteration (each round solves S x=v column by
//      column + two-pass MGS CGS2 per coarse block, for nv_iters rounds;
//      nv_iters=0 directly uses random-column CGS2). During construction it
//      forces `PYQCU_CLOVER_BISTABCG_SYMMETRIC=0/EVEN=0`, because the builder
//      provides only A_ee^{-1} and raw A_oo (clover_odd_inv is an alias of
//      A_ee^{-1} and must never be used as A_oo^{-1} -- root cause of the severe
//      2026-12-17 measurement error).
//   7. 33-tensor construction: `launch_multigrid_quda_setup` (tagged 33-run
//      scheme: fill tag*V -> apply S -> center-block contraction -> host/device
//      Cholesky fit of the 33 shifts; `PYQCU_MG_QUDA_SETUP` branch) and
//      `launch_multigrid_build_stencil_local` (production local patch builder:
//      full-span patch S·V + 33-slot block contraction, batch_size halved and
//      retried when memory-limited); `launch_multigrid_transition_setup` is the
//      Galerkin bridge for levels>=3 (same tagged 33-run fit on the parent-level
//      33-tensor stencil).
//   8. Helpers: odd<->full parity layout conversion (gamma5 magnetic-moment
//      reconstruction, QDP-like conversion semantics) and optional NVSHMEM
//      coarse-halo transfer (`QCU_HAVE_NVSHMEM` and `qcu_nvshmem_init_for_mpi`
//      succeeds enables it, otherwise falls back to MPI; `multigrid_nvshmem_put_halo`);
//      the Wilson dslash production path does not enable NVSHMEM.
// Run the corresponding unit tests and cross-backend numerical gates before and
// after modifying any layout/slot/accumulation order; `AGENTS.md` records many
// measured performance/numerical pitfalls.
template <typename T>
__device__ inline bool multigrid_cg_bad(const LatticeComplex<T> &z) {
  return !((z.real() == z.real()) && (z.imag() == z.imag()) &&
           fabs(z.real()) != INFINITY && fabs(z.imag()) != INFINITY);
}

template <typename T>
__global__ void multigrid_vector_subtract(void *destination,
                                          const void *source,
                                          const void *subtract, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  auto *out = static_cast<LatticeComplex<T> *>(destination);
  const auto *in = static_cast<const LatticeComplex<T> *>(source);
  const auto *correction = static_cast<const LatticeComplex<T> *>(subtract);
  out[index] = in[index] - correction[index];
}

// local_orthogonalize stores null vectors in the blocked layout
// [E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt].  That tuple is a SHAPE alias of the plain
// [E,e,Xf,Yf,Zf,Tf] memory: the mixed-radix index below equals
// ((x*Yf+y)*Zf+z)*Tf+t exactly (x = X*bx+dx, ...), so no permutation is
// needed when a consumer wants the plain field.  A transpose here is wrong
// and breaks the per-block orthonormality (measured 2026-12-13: plain
// Gram 8.9e-16 vs permuted 0.31).  Keep the address calculation shared by
// homogeneous and mixed-precision transfer kernels.
__device__ inline size_t multigrid_null_index(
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

template <typename T>
__device__ inline LatticeComplex<T> multigrid_block_reduce_sum_complex(
    T *real_scratch, T *imag_scratch, LatticeComplex<T> value) {
  const int tid = threadIdx.x;
  real_scratch[tid] = value.real();
  imag_scratch[tid] = value.imag();
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      real_scratch[tid] += real_scratch[tid + stride];
      imag_scratch[tid] += imag_scratch[tid + stride];
    }
    __syncthreads();
  }
  return LatticeComplex<T>(real_scratch[0], imag_scratch[0]);
}

template <typename T>
__device__ inline T multigrid_block_reduce_sum_real(T *scratch, T value) {
  const int tid = threadIdx.x;
  scratch[tid] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    __syncthreads();
  }
  return scratch[0];
}

struct MultigridOrthoWalker {
  int64_t sites, sx, sy, sz, block_base;
  int bx, by, bz, bt;
  int tid, stride;
  bool linear;
  int64_t linear_start, linear_delta, linear_cur;
  int s_dt, s_dz, s_dy, s_dx, s_e;
  int i_e, i_dx, i_dy, i_dz, i_dt;
  int e_idx, dx, dy, dz, dt;
  __device__ void init(int tid_, int stride_, int bx_, int by_, int bz_,
                       int bt_, int64_t sites_, int64_t sx_, int64_t sy_,
                       int64_t sz_, int64_t block_base_) {
    tid = tid_;
    stride = stride_;
    bx = bx_; by = by_; bz = bz_; bt = bt_;
    sites = sites_; sx = sx_; sy = sy_; sz = sz_;
    block_base = block_base_;
    int rem = tid;
    const int dt0 = rem % bt; rem /= bt;
    const int dz0 = rem % bz; rem /= bz;
    const int dy0 = rem % by; rem /= by;
    const int dx0 = rem % bx;
    const int e0 = rem / bx;
    i_e = e0; i_dx = dx0; i_dy = dy0; i_dz = dz0; i_dt = dt0;
    const int64_t m = static_cast<int64_t>(bx) * by * bz * bt;
    linear = stride > 0 && m > 0 && (stride % m) == 0;
    if (linear) {
      linear_start = static_cast<int64_t>(e0) * sites + block_base +
                     static_cast<int64_t>(dx0) * sx +
                     static_cast<int64_t>(dy0) * sy +
                     static_cast<int64_t>(dz0) * sz + dt0;
      linear_delta = static_cast<int64_t>(stride / m) * sites;
    } else {
      linear_start = 0;
      linear_delta = 0;
    }
    int sr = stride;
    s_dt = sr % bt; sr /= bt;
    s_dz = sr % bz; sr /= bz;
    s_dy = sr % by; sr /= by;
    s_dx = sr % bx; sr /= bx;
    s_e = sr;
    reset();
  }
  __device__ void reset() {
    if (linear) {
      linear_cur = linear_start;
    } else {
      e_idx = i_e; dx = i_dx; dy = i_dy; dz = i_dz; dt = i_dt;
    }
  }
  __device__ int64_t base() const {
    if (linear) return linear_cur;
    return static_cast<int64_t>(e_idx) * sites + block_base +
           static_cast<int64_t>(dx) * sx + static_cast<int64_t>(dy) * sy +
           static_cast<int64_t>(dz) * sz + dt;
  }
  __device__ void advance() {
    if (linear) {
      linear_cur += linear_delta;
      return;
    }
    int carry = 0;
    int v = dt + s_dt;
    if (v >= bt) { v -= bt; carry = 1; }
    dt = v;
    v = dz + s_dz + carry; carry = 0;
    while (v >= bz) { v -= bz; ++carry; }
    dz = v;
    v = dy + s_dy + carry; carry = 0;
    while (v >= by) { v -= by; ++carry; }
    dy = v;
    v = dx + s_dx + carry; carry = 0;
    while (v >= bx) { v -= bx; ++carry; }
    dx = v;
    e_idx += s_e + carry;
  }
};

// ALGORITHM-NOTE (block-local CGS2 orthonormalization, 2026-12-18):
// One CUDA block per coarse site; the E null-vector columns restricted to
// that coarse block are orthonormalized with two-pass MGS (CGS2) and written
// in the blocked layout `[E,e,Xc,bx,...]` (plain-layout memory alias, see
// multigrid_null_index).  `status` is set on a linearly dependent / non-finite
// block; callers fail closed instead of publishing a degenerate basis.  This
// matches KUPL/Torch local_orthogonalize's CGS2 definition and the native
// block-subspace revision `block-subspace/1`; Torch's give_null_vecs does
// per-column inverse iteration instead (see pyqcu/torch/AGENTS.md).
template <typename T>
__global__ void multigrid_local_orthogonalize_cgs2(
    const void *flat_in, void *blocked_out, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int *status) {
  extern __shared__ unsigned char dynamic_shared[];
  __shared__ T dot_real_scratch[256];
  __shared__ T dot_imag_scratch[256];
  __shared__ T norm_scratch[256];
  __shared__ int block_failure;

  LatticeComplex<T> *work =
      reinterpret_cast<LatticeComplex<T> *>(dynamic_shared);
  const LatticeComplex<T> *input =
      static_cast<const LatticeComplex<T> *>(flat_in);
  LatticeComplex<T> *output = static_cast<LatticeComplex<T> *>(blocked_out);

  const int tid = threadIdx.x;
  int coarse_site = blockIdx.x;
  const int it_c = coarse_site % Tc;
  coarse_site /= Tc;
  const int iz_c = coarse_site % Zc;
  coarse_site /= Zc;
  const int iy_c = coarse_site % Yc;
  const int ix_c = coarse_site / Yc;

  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int local_dim = e * bx * by * bz * bt;
  // The blocked [Xc][bx][Yc][by][Zc][bz][Tc][bt] flatten equals the plain
  // physical [Xf][Yf][Zf][Tf] order, so every element's array offset is
  // row * (e * sites) + out_base(local) with affine strides.  Precomputing
  // these strides removes the per-element multigrid_null_index divisions
  // from all dot/axpy/write loops (bitwise identical).
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t col_stride = static_cast<int64_t>(e) * sites;
  const int64_t sx = static_cast<int64_t>(Yf) * Zf * Tf;
  const int64_t sy = static_cast<int64_t>(Zf) * Tf;
  const int64_t sz = Tf;
  const int64_t block_base =
      static_cast<int64_t>(ix_c) * bx * sx +
      static_cast<int64_t>(iy_c) * by * sy +
      static_cast<int64_t>(iz_c) * bz * sz +
      static_cast<int64_t>(it_c) * bt;
  if (tid == 0) block_failure = 0;
  __syncthreads();
  MultigridOrthoWalker walker;
  walker.init(tid, static_cast<int>(blockDim.x), bx, by, bz, bt, sites, sx,
              sy, sz, block_base);

  for (int column = 0; column < E; ++column) {
    walker.reset();
    for (int local = tid; local < local_dim; local += blockDim.x) {
      work[local] = input[
          static_cast<int64_t>(column) * col_stride + walker.base()];
      walker.advance();
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
      for (int previous_index = 0; previous_index < column;
           ++previous_index) {
        LatticeComplex<T> dot(0, 0);
        walker.reset();
        for (int local = tid; local < local_dim; local += blockDim.x) {
          const int64_t out_idx =
              static_cast<int64_t>(previous_index) * col_stride + walker.base();
          dot += output[out_idx].conj() * work[local];
          walker.advance();
        }
        dot = multigrid_block_reduce_sum_complex(
            dot_real_scratch, dot_imag_scratch, dot);
        const LatticeComplex<T> coefficient = dot;
        walker.reset();
        for (int local = tid; local < local_dim; local += blockDim.x) {
          const int64_t out_idx =
              static_cast<int64_t>(previous_index) * col_stride + walker.base();
          work[local] -= coefficient * output[out_idx];
          walker.advance();
        }
        __syncthreads();
      }
    }

    T norm2 = 0;
    for (int local = tid; local < local_dim; local += blockDim.x) {
      const T real = work[local].real();
      const T imag = work[local].imag();
      norm2 += real * real + imag * imag;
    }
    norm2 = multigrid_block_reduce_sum_real(norm_scratch, norm2);
    if (tid == 0) {
      const T threshold = std::numeric_limits<T>::epsilon() *
                          static_cast<T>(local_dim > E ? local_dim : E);
      if (!isfinite(norm2) || norm2 <= threshold * threshold) {
        block_failure = 1;
        atomicExch(status, 1);
        norm_scratch[0] = 0;
      } else {
        norm_scratch[0] = sqrt(norm2);
      }
    }
    __syncthreads();
    const T column_norm = norm_scratch[0];
    walker.reset();
    for (int local = tid; local < local_dim; local += blockDim.x) {
      output[static_cast<int64_t>(column) * col_stride + walker.base()] =
          block_failure ? LatticeComplex<T>(0, 0)
                        : work[local] / column_norm;
      walker.advance();
    }
    __syncthreads();
  }
}

// SPECIALIZATION-NOTE (local stencil builder chain, 2026-12-18):
// The local stencil builder runs a probe V inside a periodic local patch that
// spans the full local extent in every direction.  Chain:
//   gather gauge (this kernel) -> fill probe source from the null basis
//   (multigrid_local_fill_source / patch_fill_source) -> Schur onsite inverse
//   (multigrid_local_onsite_inverse, 6×6/12×12) -> subtract
//   (local_onsite_subtract[_batched]) -> restrict/project onto the 33 coarse
//   shifts (local_restrict_stencil / patch_restrict_stencil).
// `patch_fill_source`/`patch_restrict_stencil` are the full-extent patch
// variants used when the window crosses a global boundary/phase; the
// per-block variants assume a small (3*block+2) window.  Do not mix the two
// window conventions without rechecking gauge gather and phase signs (the
// old overlapping per-site windows cost ~187 s at L24; production uses one
// patch-wide S*V per probe).  For phased directions the window is anchored at
// 0 and spans the full local extent so the global boundary coincides with
// the patch wrap.
template <typename T>
__global__ void multigrid_local_gather_gauge(
    const void *global_gauge, void *local_gauge, const int *centers,
    int batch, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
    int Tc, int W0, int W1, int W2, int W3, int bx, int by, int bz,
    int bt) {
  const int64_t local_sites =
      static_cast<int64_t>(W0) * W1 * W2 * W3;
  const int64_t stride = 2 * 3 * 3 * 4 * local_sites;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<int64_t>(batch) * stride) return;
  int64_t value = index;
  const int site = value % local_sites;
  value /= local_sites;
  const int direction = value % 4;
  value /= 4;
  const int column = value % 3;
  value /= 3;
  const int row = value % 3;
  value /= 3;
  const int parity = value % 2;
  const int example = value / 2;
  const int t2 = site % W3;
  int rest = site / W3;
  const int z = rest % W2;
  rest /= W2;
  const int y = rest % W1;
  const int x = rest / W1;
  // When the window spans a full local axis (3*block+3 >= extent, or a
  // boundary-phase axis forced to the full extent) anchor it at 0: the
  // window's local wrap then coincides with the global boundary, which is
  // what the HopPhase kernel needs to apply the antiperiodic sign.
  const int start[4] = {
      (W0 == Xf) ? 0 : centers[example * 4] * bx - bx - 2,
      (W1 == Yf) ? 0 : centers[example * 4 + 1] * by - by - 2,
      (W2 == Zf) ? 0 : centers[example * 4 + 2] * bz - bz - 2,
      (W3 == Tf) ? 0 : centers[example * 4 + 3] * bt - bt - 1};
  const int gx = (start[0] + x + Xf) % Xf;
  const int gy = (start[1] + y + Yf) % Yf;
  const int gz = (start[2] + z + Zf) % Zf;
  const int gt = (start[3] + t2 + Tf) % Tf;
  int64_t source = parity;
  source = source * 3 + row;
  source = source * 3 + column;
  source = source * 4 + direction;
  source = source * Xf + gx;
  source = source * Yf + gy;
  source = source * Zf + gz;
  source = source * Tf + gt;
  static_cast<LatticeComplex<T> *>(local_gauge)[index] =
      static_cast<const LatticeComplex<T> *>(global_gauge)[source];
}

template <typename T>
__global__ void multigrid_local_fill_source(
    void *local_source, const void *null_vectors, const int *centers,
    int E, int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
    int Tc, int W0, int W1, int W2, int W3, int bx, int by, int bz,
    int bt, int parity, int probe, int batch) {
  const int64_t local_sites =
      static_cast<int64_t>(W0) * W1 * W2 * W3;
  const int64_t block_sites =
      static_cast<int64_t>(bx) * by * bz * bt;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<int64_t>(batch) * block_sites * e) return;
  int64_t value = index;
  const int component = value % e;
  value /= e;
  const int local = value % block_sites;
  const int example = value / block_sites;
  const int dt = local % bt;
  int rem = local / bt;
  const int dz = rem % bz;
  rem /= bz;
  const int dy = rem % by;
  const int dx = rem / by;
  const int x = centers[example * 4] * bx + dx;
  const int y = centers[example * 4 + 1] * by + dy;
  const int z = centers[example * 4 + 2] * bz + dz;
  const int t = centers[example * 4 + 3] * bt + dt;
  // Same convention as multigrid_local_gather_gauge: a full-extent window is
  // anchored at 0, so the global coordinate IS the window coordinate.
  const int lx = (W0 == Xf) ? (x % W0) : ((bx + 2 + dx) % W0);
  const int ly = (W1 == Yf) ? (y % W1) : ((by + 2 + dy) % W1);
  const int lz = (W2 == Zf) ? (z % W2) : ((bz + 2 + dz) % W2);
  const int lt = (W3 == Tf) ? (t % W3) : ((bt + 1 + dt) % W3);
  const int64_t local_site = ((static_cast<int64_t>(lx) * W1 + ly) * W2 + lz) * W3 + lt;
  const std::size_t null_index = multigrid_null_index(
      probe, component, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const int64_t destination =
      (static_cast<int64_t>(example) * 2 + parity) * e * local_sites +
      static_cast<int64_t>(component) * local_sites + local_site;
  static_cast<LatticeComplex<T> *>(local_source)[destination] =
      static_cast<const LatticeComplex<T> *>(null_vectors)[null_index];
}

// Patch-wide source fill: unlike multigrid_local_fill_source (one coarse block
// per example), this fills every odd site of the patch with the probe column
// of the blocked null-vector tensor.  The patch is the whole periodic box the
// builder owns, so local coordinates are the null-vector coordinates.
template <typename T>
__global__ void multigrid_patch_fill_source(
    void *patch_source, const void *null_vectors, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int parity, int probe) {
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= sites * e) return;
  const int component = index % e;
  const int64_t local_site = index / e;
  int64_t rest = local_site;
  const int t = rest % Tf;
  rest /= Tf;
  const int z = rest % Zf;
  rest /= Zf;
  const int y = rest % Yf;
  const int x = rest / Yf;
  const std::size_t null_index = multigrid_null_index(
      probe, component, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const int64_t destination =
      (static_cast<int64_t>(parity) * e + component) * sites + local_site;
  static_cast<LatticeComplex<T> *>(patch_source)[destination] =
      static_cast<const LatticeComplex<T> *>(null_vectors)[null_index];
}

template <typename T, bool BlockDiagonal = false>
__global__ void multigrid_local_onsite_inverse(
    const void *input, void *output, const void *inverse, const int *centers,
    int parity, int Xf, int Yf, int Zf, int Tf, int W0, int W1, int W2,
    int W3, int bx, int by, int bz, int bt, int batch) {
  const int64_t local_sites =
      static_cast<int64_t>(W0) * W1 * W2 * W3;
  const int64_t global_sites =
      static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<int64_t>(batch) * local_sites * 12) return;
  // Site-fastest mapping: consecutive threads own consecutive sites of the
  // same row/example, so the Clover-inverse slab, input field and output
  // writes are all coalesced.  (The historical row-fastest mapping made the
  // 12 rows of one site stride across 12 separate matrix planes.)  Each
  // element's arithmetic is unchanged, hence bit-identical.
  int64_t value = index;
  const int local_site = value % local_sites;
  value /= local_sites;
  const int row = value % 12;
  const int example = value / 12;
  int rest = local_site;
  const int lt = rest % W3;
  rest /= W3;
  const int lz = rest % W2;
  rest /= W2;
  const int ly = rest % W1;
  const int lx = rest / W1;
  // Full-extent windows are anchored at 0 (see gather_gauge).
  const int start_x =
      (W0 == Xf) ? 0 : centers[example * 4] * bx - bx - 2;
  const int start_y =
      (W1 == Yf) ? 0 : centers[example * 4 + 1] * by - by - 2;
  const int start_z =
      (W2 == Zf) ? 0 : centers[example * 4 + 2] * bz - bz - 2;
  const int start_t =
      (W3 == Tf) ? 0 : centers[example * 4 + 3] * bt - bt - 1;
  const int gx = (start_x + lx + Xf) % Xf;
  const int gy = (start_y + ly + Yf) % Yf;
  const int gz = (start_z + lz + Zf) % Zf;
  const int gt = (start_t + lt + Tf) % Tf;
  const int64_t global_site = ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * Tf + gt;
  LatticeComplex<T> sum(0, 0);
  // BlockDiagonal: the production Clover matrices are 6x6 block diagonal
  // (the same structure clover_schur_matrices_block_diagonal gates for the
  // solver), so a row only touches the six columns of its own spin block:
  // half the matrix traffic and half the complex MACs (2026-12-14).
  const int block_begin = (BlockDiagonal && row >= 6) ? 6 : 0;
  const int block_end = BlockDiagonal ? block_begin + 6 : 12;
  for (int column = block_begin; column < block_end; ++column) {
    const int64_t matrix_index =
        (static_cast<int64_t>(row) * 12 + column) * global_sites + global_site;
    const int64_t input_index =
        (static_cast<int64_t>(example) * 2 + parity) * 12 * local_sites +
        static_cast<int64_t>(column) * local_sites + local_site;
    sum += static_cast<const LatticeComplex<T> *>(inverse)[matrix_index] *
           static_cast<const LatticeComplex<T> *>(input)[input_index];
  }
  const int64_t output_index =
      (static_cast<int64_t>(example) * 2 + parity) * 12 * local_sites +
      static_cast<int64_t>(row) * local_sites + local_site;
  static_cast<LatticeComplex<T> *>(output)[output_index] = sum;
}

template <typename T>
__global__ void multigrid_local_onsite_subtract(
    const void *source, const void *odd_term, void *schur, const int *centers,
    int parity, T kappa2, int Xf, int Yf, int Zf, int Tf, int W0, int W1,
    int W2, int W3, int bx, int by, int bz, int bt, int batch) {
  const int64_t local_sites =
      static_cast<int64_t>(W0) * W1 * W2 * W3;
  const int64_t global_sites =
      static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<int64_t>(batch) * local_sites * 12) return;
  int64_t value = index;
  const int row = value % 12;
  value /= 12;
  const int local_site = value % local_sites;
  const int example = value / local_sites;
  int rest = local_site;
  const int lt = rest % W3;
  rest /= W3;
  const int lz = rest % W2;
  rest /= W2;
  const int ly = rest % W1;
  const int lx = rest / W1;
  // Full-extent windows are anchored at 0 (see gather_gauge).
  const int start_x =
      (W0 == Xf) ? 0 : centers[example * 4] * bx - bx - 2;
  const int start_y =
      (W1 == Yf) ? 0 : centers[example * 4 + 1] * by - by - 2;
  const int start_z =
      (W2 == Zf) ? 0 : centers[example * 4 + 2] * bz - bz - 2;
  const int start_t =
      (W3 == Tf) ? 0 : centers[example * 4 + 3] * bt - bt - 1;
  const int gx = (start_x + lx + Xf) % Xf;
  const int gy = (start_y + ly + Yf) % Yf;
  const int gz = (start_z + lz + Zf) % Zf;
  const int gt = (start_t + lt + Tf) % Tf;
  const int64_t global_site = ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * Tf + gt;
  LatticeComplex<T> onsite(0, 0);
  for (int column = 0; column < 12; ++column) {
    const int64_t matrix_index =
        (static_cast<int64_t>(row) * 12 + column) * global_sites + global_site;
    const int64_t source_index =
        (static_cast<int64_t>(example) * 2 + parity) * 12 * local_sites +
        static_cast<int64_t>(column) * local_sites + local_site;
    onsite += static_cast<const LatticeComplex<T> *>(odd_term)[matrix_index] *
              static_cast<const LatticeComplex<T> *>(source)[source_index];
  }
  auto *output = static_cast<LatticeComplex<T> *>(schur);
  const int64_t output_index =
      (static_cast<int64_t>(example) * 2 + parity) * 12 * local_sites +
      static_cast<int64_t>(row) * local_sites + local_site;
  output[output_index] =
      onsite - LatticeComplex<T>(kappa2, 0) * output[output_index];
}

// Batched Schur subtract with tile staging (2026-12-13/14).
//
// The per-run subtract reads the onsite Clover block once per tagged run:
// 33 runs x 144 complexes is ~640 GB of Clover traffic at L32, the largest
// single phase of the stencil build (2.9-3.3 s).  This kernel amortises the
// read over the whole group: one block owns `tile` CONSECUTIVE sites, stages
// their 144 Clover complexes and the group's source vectors into shared
// memory and computes every (example, row) from the staged copy.
//
// The tile must be a contiguous SITE range, not one site per block: the
// Clover entries of one site are `sites` complexes apart, so a block-per-
// site mapping makes every staged load its own cache line (measured 8.1 s
// at L32, worse than the per-run 3.3 s).  With a site tile the staged loads
// are contiguous and coalesced.
//
// The arithmetic of every row (ascending column sum, then -kappa2*dslash2)
// is identical to multigrid_local_onsite_subtract.  Source and schur use
// the [example][2][12][sites] layout of the tagged setup (e == _LAT_SC_).
template <typename T, bool BlockDiagonal = false>
__global__ void multigrid_local_onsite_subtract_batched(
    const void *source, const void *odd_term, void *schur, T kappa2,
    int Xf, int Yf, int Zf, int Tf, int examples, int parity, int tile) {
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t site0 = static_cast<int64_t>(blockIdx.x) * tile;
  if (site0 >= sites) return;
  const int64_t remaining = sites - site0;
  const int width = static_cast<int>(remaining < tile ? remaining : tile);
  extern __shared__ unsigned char shared_raw[];
  LatticeComplex<T> *clover = reinterpret_cast<LatticeComplex<T> *>(shared_raw);
  LatticeComplex<T> *src_s = clover + 144 * tile;
  const int tid = static_cast<int>(threadIdx.x);
  const LatticeComplex<T> *odd =
      static_cast<const LatticeComplex<T> *>(odd_term);
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(source);
  // Staging: consecutive threads walk consecutive sites of the tile, so the
  // loads of one (row,col) are contiguous.
  for (int idx = tid; idx < 144 * tile; idx += blockDim.x) {
    const int b = idx % tile;
    const int rc = idx / tile;
    if (b >= width) continue;
    // BlockDiagonal mode skips the off-block entries; they are exactly
    // zero, so the skipped columns would contribute nothing to the row
    // sums anyway (and adding exact zeros is exact).
    if (BlockDiagonal && (rc / 12) / 6 != (rc % 12) / 6) continue;
    clover[rc * tile + b] = odd[static_cast<int64_t>(rc) * sites + site0 + b];
  }
  // Stage the source in chunks of 4 examples.  The old kernel kept all
  // examples in src_s (c128 tile4: 33.8 KB shared, one block/SM); chunking
  // cuts it to 12.3 KB (higher occupancy) and keeps the per-example arithmetic
  // order unchanged (bitwise-identical results).  Keep kExampleChunk in sync
  // with subtract_examples in launch_multigrid_quda_setup.
  constexpr int kExampleChunk = 4;
  auto *output = static_cast<LatticeComplex<T> *>(schur);
  for (int example0 = 0; example0 < examples; example0 += kExampleChunk) {
    const int chunk = (examples - example0 < kExampleChunk)
                          ? (examples - example0)
                          : kExampleChunk;
    __syncthreads();
    for (int idx = tid; idx < chunk * 12 * tile; idx += blockDim.x) {
      const int b = idx % tile;
      const int v = idx / tile;
      if (b >= width) continue;
      const int column = v % 12;
      const int local_example = v / 12;
      const int example = example0 + local_example;
      src_s[(local_example * 12 + column) * tile + b] =
          src[(static_cast<int64_t>(example) * 2 + parity) * 12 * sites +
              static_cast<int64_t>(column) * sites + site0 + b];
    }
    __syncthreads();
    for (int idx = tid; idx < chunk * 12 * tile; idx += blockDim.x) {
      const int b = idx % tile;
      const int v = idx / tile;
      if (b >= width) continue;
      const int row = v % 12;
      const int local_example = v / 12;
      const int example = example0 + local_example;
      LatticeComplex<T> onsite(0, 0);
      const int block_begin = (BlockDiagonal && row >= 6) ? 6 : 0;
      const int block_end = BlockDiagonal ? block_begin + 6 : 12;
      for (int column = block_begin; column < block_end; ++column) {
        onsite += clover[(row * 12 + column) * tile + b] *
                  src_s[(local_example * 12 + column) * tile + b];
      }
      const int64_t offset =
          (static_cast<int64_t>(example) * 2 + parity) * 12 * sites +
          static_cast<int64_t>(row) * sites + site0 + b;
      output[offset] = onsite - LatticeComplex<T>(kappa2, 0) * output[offset];
    }
  }
}

__device__ __constant__ int multigrid_local_stencil_shifts[33][4] = {
    {0, 0, 0, 0},
    {1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0},
    {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}, {0, 0, 0, -1},
    {1, 1, 0, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {-1, 1, 0, 0},
    {1, 0, 1, 0}, {-1, 0, -1, 0}, {1, 0, -1, 0}, {-1, 0, 1, 0},
    {1, 0, 0, 1}, {-1, 0, 0, -1}, {1, 0, 0, -1}, {-1, 0, 0, 1},
    {0, 1, 1, 0}, {0, -1, -1, 0}, {0, 1, -1, 0}, {0, -1, 1, 0},
    {0, 1, 0, 1}, {0, -1, 0, -1}, {0, 1, 0, -1}, {0, -1, 0, 1},
    {0, 0, 1, 1}, {0, 0, -1, -1}, {0, 0, 1, -1}, {0, 0, -1, 1}};

template <typename T>
__global__ void multigrid_local_restrict_stencil(
    void *sitting, void *hop_nn, void *hop_diag, const void *schur,
    const void *null_vectors, const void *null_vectors_left,
    const int *centers, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int W0, int W1,
    int W2, int W3, int bx, int by, int bz, int bt, int parity, int probe) {
  const int example = blockIdx.x;
  const int coarse_dims[4] = {Xc, Yc, Zc, Tc};
  const int64_t coarse_volume =
      static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t local_sites =
      static_cast<int64_t>(W0) * W1 * W2 * W3;
  const int64_t block_sites =
      static_cast<int64_t>(bx) * by * bz * bt;
  for (int task = threadIdx.x; task < 33 * E; task += blockDim.x) {
    const int slot = task / E;
    const int out = task % E;
    int target[4];
    for (int dim = 0; dim < 4; ++dim) {
      target[dim] = (centers[example * 4 + dim] +
                     multigrid_local_stencil_shifts[slot][dim] +
                     coarse_dims[dim]) % coarse_dims[dim];
    }
    int multiplicity = 0;
    for (int other = 0; other < 33; ++other) {
      int other_target[4];
      bool same = true;
      for (int dim = 0; dim < 4; ++dim) {
        other_target[dim] =
            (centers[example * 4 + dim] +
             multigrid_local_stencil_shifts[other][dim] + coarse_dims[dim]) %
            coarse_dims[dim];
        same = same && other_target[dim] == target[dim];
      }
      multiplicity += same ? 1 : 0;
    }
    LatticeComplex<T> sum(0, 0);
    for (int dt = 0; dt < bt; ++dt) {
      for (int dz = 0; dz < bz; ++dz) {
        for (int dy = 0; dy < by; ++dy) {
          for (int dx = 0; dx < bx; ++dx) {
            const int gx = target[0] * bx + dx;
            const int gy = target[1] * by + dy;
            const int gz = target[2] * bz + dz;
            const int gt = target[3] * bt + dt;
            // Full-extent windows are anchored at 0 (see gather_gauge);
            // the global coordinate is then the window coordinate.
            const int lx = (W0 == Xf)
                               ? (gx % W0)
                               : ((gx - (centers[example * 4] * bx - bx - 2) +
                                   Xf) % Xf);
            const int ly = (W1 == Yf)
                               ? (gy % W1)
                               : ((gy - (centers[example * 4 + 1] * by - by - 2) +
                                   Yf) % Yf);
            const int lz = (W2 == Zf)
                               ? (gz % W2)
                               : ((gz - (centers[example * 4 + 2] * bz - bz - 2) +
                                   Zf) % Zf);
            const int lt = (W3 == Tf)
                               ? (gt % W3)
                               : ((gt - (centers[example * 4 + 3] * bt - bt - 1) +
                                   Tf) % Tf);
            const int64_t local_site = ((static_cast<int64_t>(lx) * W1 + ly) * W2 + lz) * W3 + lt;
            for (int component = 0; component < e; ++component) {
              const std::size_t null_index = multigrid_null_index(
                  out, component, gx, gy, gz, gt, e, Xf, Yf, Zf, Tf, Xc, Yc,
                  Zc, Tc);
              const int64_t field_index =
                  (static_cast<int64_t>(example) * 2 + parity) * e *
                      local_sites +
                  static_cast<int64_t>(component) * local_sites + local_site;
              // Petrov-Galerkin: conjugate with the LEFT vectors U when the
              // caller supplies them (A_c = U^dag S V), otherwise fall back to
              // the historical V^dag S V.
              const LatticeComplex<T> *restrictor =
                  null_vectors_left != nullptr
                      ? static_cast<const LatticeComplex<T> *>(null_vectors_left)
                      : static_cast<const LatticeComplex<T> *>(null_vectors);
              sum += restrictor[null_index].conj() *
                     static_cast<const LatticeComplex<T> *>(schur)[field_index];
            }
          }
        }
      }
    }
    sum = sum / static_cast<T>(multiplicity);
    const int64_t coarse_site =
        ((static_cast<int64_t>(target[0]) * Yc + target[1]) * Zc + target[2]) *
            Tc +
        target[3];
    if (slot == 0) {
      static_cast<LatticeComplex<T> *>(sitting)
          [(static_cast<int64_t>(out) * E + probe) * coarse_volume +
           coarse_site] = sum;
    } else if (slot <= 8) {
      // The coefficient at target=n is consumed by the coarse kernel as
      // input[n + encoded_shift].  Store n=center+shift under the opposite
      // encoded sign so that it reads input[center].
      const int raw = slot - 1;
      const int dim = raw / 2;
      const int shift_is_negative = raw % 2;
      const int direction = (1 - shift_is_negative) * 4 + dim;
      static_cast<LatticeComplex<T> *>(hop_nn)
          [((static_cast<int64_t>(direction) * E + out) * E + probe) *
               coarse_volume +
           coarse_site] = sum;
    } else {
      // hop_diag is [sign1,sign2,pair].  The shift table is pair-major, so
      // decode the target shift, invert both signs, then flatten in the
      // kernel's sign-major layout.
      const int raw = slot - 9;
      const int pair = raw / 4;
      const int shift_encoding = raw % 4;
      // The table order is (++), (--), (+-), (-+).  Flipping both
      // signs therefore swaps 0<->1 and 2<->3; a numeric 3-x map
      // would leave (++/--) unchanged and would only swap mixed signs.
      const int opposite_encoding = shift_encoding ^ 1;
      // Table order is (++), (--), (+-), (-+), while the kernel's
      // combination order is (++), (+-), (-+), (--).  The two orders are
      // not the same two-bit encoding.
      const int kernel_combination =
          opposite_encoding == 0 ? 0 :
          opposite_encoding == 1 ? 3 :
          opposite_encoding == 2 ? 1 : 2;
      const int direction = kernel_combination * 6 + pair;
      static_cast<LatticeComplex<T> *>(hop_diag)
          [((static_cast<int64_t>(direction) * E + out) * E + probe) *
               coarse_volume +
           coarse_site] = sum;
    }
  }
}

// Patch-wide restriction: blockIdx.x is the coarse site, so the same kernel
// serves every center without re-applying the fine operator.  `schur` holds
// S(V_probe) over the whole patch ([parity][e][sites]); `null_vectors` and the
// stencil outputs keep the historical layouts, so the cache files are
// byte-identical to the window builder for every published local block.
template <typename T>
__global__ void multigrid_patch_restrict_stencil(
    void *sitting, void *hop_nn, void *hop_diag, const void *schur,
    const void *null_vectors, const void *null_vectors_left, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int bx,
    int by, int bz, int bt, int parity, int probe) {
  const int64_t coarse_volume =
      static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_site = blockIdx.x;
  if (coarse_site >= coarse_volume) return;
  int64_t value = coarse_site;
  const int ct = value % Tc;
  value /= Tc;
  const int cz = value % Zc;
  value /= Zc;
  const int cy = value % Yc;
  const int cx = value / Yc;
  const int center[4] = {cx, cy, cz, ct};
  const int coarse_dims[4] = {Xc, Yc, Zc, Tc};
  const int block[4] = {bx, by, bz, bt};
  for (int task = threadIdx.x; task < 33 * E; task += blockDim.x) {
    const int slot = task / E;
    const int out = task % E;
    int target[4];
    for (int dim = 0; dim < 4; ++dim) {
      target[dim] = (center[dim] + multigrid_local_stencil_shifts[slot][dim] +
                     coarse_dims[dim]) % coarse_dims[dim];
    }
    int multiplicity = 0;
    for (int other = 0; other < 33; ++other) {
      bool same = true;
      for (int dim = 0; dim < 4; ++dim) {
        const int other_target =
            (center[dim] + multigrid_local_stencil_shifts[other][dim] +
             coarse_dims[dim]) % coarse_dims[dim];
        same = same && other_target == target[dim];
      }
      multiplicity += same ? 1 : 0;
    }
    LatticeComplex<T> sum(0, 0);
    for (int dt = 0; dt < bt; ++dt) {
      for (int dz = 0; dz < bz; ++dz) {
        for (int dy = 0; dy < by; ++dy) {
          for (int dx = 0; dx < bx; ++dx) {
            const int gx = target[0] * bx + dx;
            const int gy = target[1] * by + dy;
            const int gz = target[2] * bz + dz;
            const int gt = target[3] * bt + dt;
            const int64_t local_site =
                ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * Tf + gt;
            for (int component = 0; component < e; ++component) {
              const std::size_t null_index = multigrid_null_index(
                  out, component, gx, gy, gz, gt, e, Xf, Yf, Zf, Tf, Xc, Yc,
                  Zc, Tc);
              const int64_t field_index =
                  (static_cast<int64_t>(parity) * e + component) * sites +
                  local_site;
              const LatticeComplex<T> *restrictor =
                  null_vectors_left != nullptr
                      ? static_cast<const LatticeComplex<T> *>(null_vectors_left)
                      : static_cast<const LatticeComplex<T> *>(null_vectors);
              sum += restrictor[null_index].conj() *
                     static_cast<const LatticeComplex<T> *>(schur)[field_index];
            }
          }
        }
      }
    }
    sum = sum / static_cast<T>(multiplicity);
    if (slot == 0) {
      static_cast<LatticeComplex<T> *>(sitting)
          [(static_cast<int64_t>(out) * E + probe) * coarse_volume +
           coarse_site] = sum;
    } else if (slot <= 8) {
      const int raw = slot - 1;
      const int dim = raw / 2;
      const int shift_is_negative = raw % 2;
      const int direction = (1 - shift_is_negative) * 4 + dim;
      static_cast<LatticeComplex<T> *>(hop_nn)
          [((static_cast<int64_t>(direction) * E + out) * E + probe) *
               coarse_volume +
           coarse_site] = sum;
    } else {
      const int raw = slot - 9;
      const int pair = raw / 4;
      const int shift_encoding = raw % 4;
      const int opposite_encoding = shift_encoding ^ 1;
      const int kernel_combination =
          opposite_encoding == 0 ? 0 :
          opposite_encoding == 1 ? 3 :
          opposite_encoding == 2 ? 1 : 2;
      const int direction = kernel_combination * 6 + pair;
      static_cast<LatticeComplex<T> *>(hop_diag)
          [((static_cast<int64_t>(direction) * E + out) * E + probe) *
               coarse_volume +
           coarse_site] = sum;
    }
  }
}

template <typename T>
__device__ inline T multigrid_cg_abs1(const LatticeComplex<T> &z) {
  return fabs(z.real()) + fabs(z.imag());
}

template <typename T>
__device__ inline bool multigrid_cg_near_zero(const LatticeComplex<T> &z,
                                              T scale) {
  return multigrid_cg_bad(z) ||
         multigrid_cg_abs1(z) <= (T)1e-13 * scale;
}

// Every thread in the cooperative grid calls this helper.  A single global
// flag records the first invalid recurrence scalar, and grid.sync() makes the
// decision uniform before any thread can leave the iteration loop.  This is
// essential: an early return by only one block would deadlock later grid.sync
// calls, while allowing the recurrence to continue would poison x with NaN.
template <typename T>
__device__ inline bool multigrid_cg_abort(cg::grid_group &grid, int tid,
                                          int *breakdown, bool bad) {
  if (bad && tid == 0) atomicExch(breakdown, 1);
  grid.sync();
  return *breakdown != 0;
}

template <typename T>
__global__ void multigrid_restrict(void *coarse_out, void *fine_in,
                                   void *null_vecs, int E, int e, int Xf, int Yf,
                                   int Zf, int Tf, int Xc, int Yc, int Zc,
                                   int Tc) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int coarse_vol = Xc * Yc * Zc * Tc;
  int total_output = E * coarse_vol;
  if (global_idx >= total_output)
    return;

  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(coarse_out);
  LatticeComplex<T> *in = static_cast<LatticeComplex<T> *>(fine_in);
  LatticeComplex<T> *nv = static_cast<LatticeComplex<T> *>(null_vecs);

  // Decompose global_idx into (E_idx, coarse_site)
  int E_idx = global_idx / coarse_vol;
  int rest = global_idx - E_idx * coarse_vol;
  int ix_c = rest / (Yc * Zc * Tc);
  rest -= ix_c * (Yc * Zc * Tc);
  int iy_c = rest / (Zc * Tc);
  rest -= iy_c * (Zc * Tc);
  int iz_c = rest / Tc;
  int it_c = rest - iz_c * Tc;

  // Coarsening factors
  int x = Xf / Xc;
  int y = Yf / Yc;
  int z = Zf / Zc;
  int t = Tf / Tc;

  // Pre-compute strides
  int fine_vol = Xf * Yf * Zf * Tf;
  int stride_YfZfTf = Yf * Zf * Tf;
  int stride_ZfTf = Zf * Tf;

  LatticeComplex<T> sum(0.0, 0.0);
  int fine_start = ix_c * x * stride_YfZfTf + iy_c * y * stride_ZfTf +
                   iz_c * z * Tf + it_c * t;

  for (int dx = 0; dx < x; dx++) {
    int ix_f_offset = dx * stride_YfZfTf;
    for (int dy = 0; dy < y; dy++) {
      int iy_f_offset = dy * stride_ZfTf;
      for (int dz = 0; dz < z; dz++) {
        int iz_f_offset = dz * Tf;
        for (int dt = 0; dt < t; dt++) {
          int fine_site = fine_start + ix_f_offset + iy_f_offset +
                          iz_f_offset + dt;
          int ix_f = fine_site / stride_YfZfTf;
          int rem = fine_site - ix_f * stride_YfZfTf;
          int iy_f = rem / stride_ZfTf;
          rem -= iy_f * stride_ZfTf;
          int iz_f = rem / Tf;
          int it_f = rem - iz_f * Tf;
          for (int e_idx = 0; e_idx < e; e_idx++) {
            int fine_idx = e_idx * fine_vol + fine_site;
            size_t nv_idx = multigrid_null_index(
                E_idx, e_idx, ix_f, iy_f, iz_f, it_f, e, Xf, Yf, Zf, Tf,
                Xc, Yc, Zc, Tc);
            sum += nv[nv_idx].conj() * in[fine_idx];
          }
        }
      }
    }
  }
  out[global_idx] = sum;
}
template <typename T>
__global__ void multigrid_prolong(void *fine_out, void *coarse_in,
                                  void *null_vecs, int E, int e, int Xf, int Yf,
                                  int Zf, int Tf, int Xc, int Yc, int Zc,
                                  int Tc) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int fine_vol = Xf * Yf * Zf * Tf;
  int total_output = e * fine_vol;
  if (global_idx >= total_output)
    return;

  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(fine_out);
  LatticeComplex<T> *cin = static_cast<LatticeComplex<T> *>(coarse_in);
  LatticeComplex<T> *nv = static_cast<LatticeComplex<T> *>(null_vecs);

  // Decompose global_idx into (e_idx, fine_site)
  int e_idx = global_idx / fine_vol;
  int fine_site = global_idx - e_idx * fine_vol;

  // Compute fine coordinates
  int stride_YfZfTf = Yf * Zf * Tf;
  int stride_ZfTf = Zf * Tf;
  int ix_f = fine_site / stride_YfZfTf;
  int rest = fine_site - ix_f * stride_YfZfTf;
  int iy_f = rest / stride_ZfTf;
  rest -= iy_f * stride_ZfTf;
  int iz_f = rest / Tf;
  int it_f = rest - iz_f * Tf;

  // Coarse coordinates
  int x = Xf / Xc;
  int y = Yf / Yc;
  int z = Zf / Zc;
  int t = Tf / Tc;
  int ix_c = ix_f / x;
  int iy_c = iy_f / y;
  int iz_c = iz_f / z;
  int it_c = it_f / t;

  // The coarse vector is C-order [E,Xc,Yc,Zc,Tc].  Null vectors use the
  // blocked 10-D layout; their physical fine-site index is not contiguous.
  int coarse_stride_E = Xc * Yc * Zc * Tc;
  int coarse_stride_YZT = Yc * Zc * Tc;
  int coarse_stride_ZT = Zc * Tc;
  // C-order coarse-site index (t fastest):
  int coarse_site = ix_c * coarse_stride_YZT + iy_c * coarse_stride_ZT +
                    iz_c * Tc + it_c;

  LatticeComplex<T> sum(0.0, 0.0);
  for (int E_idx = 0; E_idx < E; E_idx++) {
    size_t nv_idx = multigrid_null_index(
        E_idx, e_idx, ix_f, iy_f, iz_f, it_f, e, Xf, Yf, Zf, Tf, Xc, Yc,
        Zc, Tc);
    int coarse_idx = E_idx * coarse_stride_E + coarse_site;
    sum += nv[nv_idx] * cin[coarse_idx];
  }
  out[global_idx] = sum;
}

// ---------------------------------------------------------------------------
// Explicit cross-precision transfer kernels.
//
// A transition owns its null vectors in the child precision.  The old
// same-type kernels are intentionally kept for the homogeneous fast path;
// these variants make the conversion part of the memory access rather than
// relying on a reinterpret_cast<void*> at the call site.
// ---------------------------------------------------------------------------
template <typename Out, typename In>
__device__ inline LatticeComplex<Out>
multigrid_cast_complex(const LatticeComplex<In> &value) {
  return LatticeComplex<Out>((Out)value.real(), (Out)value.imag());
}

template <typename Out, typename In>
__global__ void multigrid_restrict_cast(void *coarse_out, void *fine_in,
                                        void *null_vecs, int E, int e, int Xf,
                                        int Yf, int Zf, int Tf, int Xc, int Yc,
                                        int Zc, int Tc) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int coarse_vol = Xc * Yc * Zc * Tc;
  int total_output = E * coarse_vol;
  if (global_idx >= total_output) return;

  LatticeComplex<Out> *out = static_cast<LatticeComplex<Out> *>(coarse_out);
  const LatticeComplex<In> *in =
      static_cast<const LatticeComplex<In> *>(fine_in);
  // Restriction writes the child/coarse precision (Out), so the null vectors
  // used for the local projection are in that same child precision.  ``In``
  // is only the parent/fine input type.
  const LatticeComplex<Out> *nv =
      static_cast<const LatticeComplex<Out> *>(null_vecs);

  int E_idx = global_idx / coarse_vol;
  int rest = global_idx - E_idx * coarse_vol;
  int ix_c = rest / (Yc * Zc * Tc);
  rest -= ix_c * (Yc * Zc * Tc);
  int iy_c = rest / (Zc * Tc);
  rest -= iy_c * (Zc * Tc);
  int iz_c = rest / Tc;
  int it_c = rest - iz_c * Tc;

  int x = Xf / Xc;
  int y = Yf / Yc;
  int z = Zf / Zc;
  int t = Tf / Tc;
  int fine_vol = Xf * Yf * Zf * Tf;
  int stride_YfZfTf = Yf * Zf * Tf;
  int stride_ZfTf = Zf * Tf;
  int fine_start = ix_c * x * stride_YfZfTf + iy_c * y * stride_ZfTf +
                   iz_c * z * Tf + it_c * t;

  LatticeComplex<Out> sum((Out)0, (Out)0);
  for (int dx = 0; dx < x; ++dx) {
    for (int dy = 0; dy < y; ++dy) {
      for (int dz = 0; dz < z; ++dz) {
        for (int dt = 0; dt < t; ++dt) {
          int fine_site = fine_start + dx * stride_YfZfTf +
                          dy * stride_ZfTf + dz * Tf + dt;
          int ix_f = fine_site / stride_YfZfTf;
          int rem = fine_site - ix_f * stride_YfZfTf;
          int iy_f = rem / stride_ZfTf;
          rem -= iy_f * stride_ZfTf;
          int iz_f = rem / Tf;
          int it_f = rem - iz_f * Tf;
          for (int e_idx = 0; e_idx < e; ++e_idx) {
            int fine_idx = e_idx * fine_vol + fine_site;
            size_t nv_idx = multigrid_null_index(
                E_idx, e_idx, ix_f, iy_f, iz_f, it_f, e, Xf, Yf, Zf, Tf,
                Xc, Yc, Zc, Tc);
            sum += nv[nv_idx].conj() *
                   multigrid_cast_complex<Out>(in[fine_idx]);
          }
        }
      }
    }
  }
  out[global_idx] = sum;
}

template <typename Out, typename In>
__global__ void multigrid_prolong_cast(void *fine_out, void *coarse_in,
                                       void *null_vecs, int E, int e, int Xf,
                                       int Yf, int Zf, int Tf, int Xc, int Yc,
                                       int Zc, int Tc) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int fine_vol = Xf * Yf * Zf * Tf;
  int total_output = e * fine_vol;
  if (global_idx >= total_output) return;

  LatticeComplex<Out> *out = static_cast<LatticeComplex<Out> *>(fine_out);
  const LatticeComplex<In> *cin =
      static_cast<const LatticeComplex<In> *>(coarse_in);
  // Prolongation consumes the child/coarse vector (In) and writes the parent
  // vector (Out); null vectors are stored with the child level as well.
  const LatticeComplex<In> *nv =
      static_cast<const LatticeComplex<In> *>(null_vecs);

  int e_idx = global_idx / fine_vol;
  int fine_site = global_idx - e_idx * fine_vol;
  int stride_YfZfTf = Yf * Zf * Tf;
  int stride_ZfTf = Zf * Tf;
  int ix_f = fine_site / stride_YfZfTf;
  int rest = fine_site - ix_f * stride_YfZfTf;
  int iy_f = rest / stride_ZfTf;
  rest -= iy_f * stride_ZfTf;
  int iz_f = rest / Tf;
  int it_f = rest - iz_f * Tf;

  int x = Xf / Xc;
  int y = Yf / Yc;
  int z = Zf / Zc;
  int t = Tf / Tc;
  int ix_c = ix_f / x;
  int iy_c = iy_f / y;
  int iz_c = iz_f / z;
  int it_c = it_f / t;
  int coarse_vol = Xc * Yc * Zc * Tc;
  int coarse_stride_YZT = Yc * Zc * Tc;
  int coarse_stride_ZT = Zc * Tc;
  int coarse_site = ix_c * coarse_stride_YZT + iy_c * coarse_stride_ZT +
                    iz_c * Tc + it_c;

  LatticeComplex<Out> sum((Out)0, (Out)0);
  for (int E_idx = 0; E_idx < E; ++E_idx) {
    size_t nv_idx = multigrid_null_index(
        E_idx, e_idx, ix_f, iy_f, iz_f, it_f, e, Xf, Yf, Zf, Tf, Xc, Yc,
        Zc, Tc);
    int coarse_idx = E_idx * coarse_vol + coarse_site;
    sum += multigrid_cast_complex<Out>(nv[nv_idx]) *
           multigrid_cast_complex<Out>(cin[coarse_idx]);
  }
  out[global_idx] = sum;
}

// ---------------------------------------------------------------------------
// Device-side coarse halo packing/unpacking.
// ---------------------------------------------------------------------------
// The 16 canonical shifts are
//   x, y, z, t, x+y, x-y, x+z, x-z, x+t, x-t, y+z, y-z, y+t, y-t, z+t, z-t
// followed by their opposites.  Keeping this table in a small device helper
// avoids a per-level device allocation for metadata and gives both transport
// paths exactly the same wire order.
__device__ inline int multigrid_coarse_shift_component(int direction,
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

__device__ inline int multigrid_coarse_face_sites(int direction, int X, int Y,
                                                  int Z, int Lt, int grid_x,
                                                  int grid_y, int grid_z,
                                                  int grid_t) {
  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  bool distributed = false;
  for (int d = 0; d < 4; ++d) {
    if (multigrid_coarse_shift_component(direction, d) != 0 &&
        grid[d] > 1)
      distributed = true;
  }
  if (!distributed) return 0;
  int result = 1;
  for (int d = 0; d < 4; ++d)
    if (multigrid_coarse_shift_component(direction, d) == 0 ||
        grid[d] == 1)
      result *= dims[d];
  return result;
}

template <typename T>
__global__ void multigrid_coarse_pack_halo(
    void *packed, const void *fermion_in, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int max_face) {
  const int vol = X * Y * Z * Lt;
  const long long direction_stride = (long long)E * max_face;
  const long long total = 32LL * direction_stride;
  const long long global_idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (global_idx >= total || E <= 0 || vol <= 0 || max_face <= 0) return;

  const int direction = (int)(global_idx / direction_stride);
  const long long local = global_idx - (long long)direction * direction_stride;
  const int face_sites = multigrid_coarse_face_sites(
      direction, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t);
  const int e = (int)(local / max_face);
  const int k = (int)(local - (long long)e * max_face);
  if (e >= E || k >= face_sites) return;

  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  int free_dims[4];
  int nfree = 0;
  for (int d = 0; d < 4; ++d)
    if (multigrid_coarse_shift_component(direction, d) == 0 || grid[d] == 1)
      free_dims[nfree++] = d;

  int coordinate[4] = {0, 0, 0, 0};
  int q = k;
  for (int i = nfree - 1; i >= 0; --i) {
    const int d = free_dims[i];
    coordinate[d] = q % dims[d];
    q /= dims[d];
  }
  for (int d = 0; d < 4; ++d) {
    const int shift = multigrid_coarse_shift_component(direction, d);
    if (shift != 0 && grid[d] > 1)
      coordinate[d] = shift > 0 ? dims[d] - 1 : 0;
  }

  const int site = ((coordinate[0] * Y + coordinate[1]) * Z +
                    coordinate[2]) * Lt + coordinate[3];
  const LatticeComplex<T> *in =
      static_cast<const LatticeComplex<T> *>(fermion_in);
  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(packed);
  out[(long long)direction * direction_stride + (long long)e * max_face + k] =
      in[(long long)e * vol + site];
}

template <typename T>
__global__ void multigrid_coarse_unpack_halo(
    void *halo, const void *packed, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int max_face) {
  const long long hvol = (long long)(X + 2) * (Y + 2) * (Z + 2) * (Lt + 2);
  const long long direction_stride = (long long)E * max_face;
  const long long total = 32LL * direction_stride;
  const long long global_idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (global_idx >= total || E <= 0 || max_face <= 0) return;

  const int direction = (int)(global_idx / direction_stride);
  const long long local = global_idx - (long long)direction * direction_stride;
  const int face_sites = multigrid_coarse_face_sites(
      direction, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t);
  const int e = (int)(local / max_face);
  const int k = (int)(local - (long long)e * max_face);
  if (e >= E || k >= face_sites) return;

  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  int free_dims[4];
  int nfree = 0;
  for (int d = 0; d < 4; ++d)
    if (multigrid_coarse_shift_component(direction, d) == 0 || grid[d] == 1)
      free_dims[nfree++] = d;

  int coordinate[4] = {1, 1, 1, 1};
  int q = k;
  for (int i = nfree - 1; i >= 0; --i) {
    const int d = free_dims[i];
    coordinate[d] = q % dims[d] + 1;
    q /= dims[d];
  }
  for (int d = 0; d < 4; ++d) {
    const int shift = multigrid_coarse_shift_component(direction, d);
    if (shift != 0 && grid[d] > 1)
      coordinate[d] = shift > 0 ? dims[d] + 1 : 0;
  }
  const int hsite = (((coordinate[0] * (Y + 2) + coordinate[1]) * (Z + 2) +
                      coordinate[2]) * (Lt + 2) + coordinate[3]);
  const LatticeComplex<T> *in = static_cast<const LatticeComplex<T> *>(packed);
  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(halo);
  out[(long long)e * hvol + hsite] =
      in[(long long)direction * direction_stride + (long long)e * max_face + k];
}

template <typename T>
__global__ void multigrid_coarse_pack_axis_halo(
    void *packed, const void *fermion_in, int E, int X, int Y, int Z, int Lt,
    int axis) {
  const int dims[4] = {X, Y, Z, Lt};
  if (E <= 0 || axis < 0 || axis >= 4) return;
  int plane_sites = 1;
  for (int d = 0; d < 4; ++d)
    if (d != axis) plane_sites *= dims[d];
  const long long stride = static_cast<long long>(E) * plane_sites;
  const long long total = 2 * stride;
  const long long global_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_idx >= total || plane_sites <= 0) return;

  const int side = static_cast<int>(global_idx / stride);
  const long long local = global_idx - side * stride;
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
  static_cast<LatticeComplex<T> *>(packed)[global_idx] =
      static_cast<const LatticeComplex<T> *>(fermion_in)[e * vol + site];
}

template <typename T>
__global__ void multigrid_coarse_unpack_axis_halo(
    void *halo, const void *packed, int E, int X, int Y, int Z, int Lt,
    int axis) {
  const int dims[4] = {X, Y, Z, Lt};
  if (E <= 0 || axis < 0 || axis >= 4) return;
  int plane_sites = 1;
  for (int d = 0; d < 4; ++d)
    if (d != axis) plane_sites *= dims[d];
  const long long stride = static_cast<long long>(E) * plane_sites;
  const long long total = 2 * stride;
  const long long global_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (global_idx >= total || plane_sites <= 0) return;

  const int side = static_cast<int>(global_idx / stride);
  const long long local = global_idx - side * stride;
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
  static_cast<LatticeComplex<T> *>(halo)[e * hvol + hsite] =
      static_cast<const LatticeComplex<T> *>(packed)[global_idx];
}

template <typename T>
__global__ void multigrid_fill_test_vector(void *out, int n,
                                           unsigned long seed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || n <= 0) return;
  // Deterministic, non-degenerate complex data.  The irrational-looking
  // phase prevents a periodic zero pattern for common lattice volumes while
  // keeping verification independent of curand state and global RNG state.
  const T phase = (T)(0.17320508075688773) * (T)(i + 1) +
                  (T)(0.011131) * (T)(seed & 0xffffUL);
  LatticeComplex<T> *values = static_cast<LatticeComplex<T> *>(out);
  values[i] = LatticeComplex<T>(sin(phase) + (T)0.25 * cos((T)0.37 * phase),
                               cos(phase) - (T)0.15 * sin((T)0.61 * phase));
}

template <typename T>
__global__ void multigrid_difference(void *out, const void *a, const void *b,
                                      int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || n <= 0) return;
  const LatticeComplex<T> *av = static_cast<const LatticeComplex<T> *>(a);
  const LatticeComplex<T> *bv = static_cast<const LatticeComplex<T> *>(b);
  LatticeComplex<T> *ov = static_cast<LatticeComplex<T> *>(out);
  ov[i] = av[i] - bv[i];
}

template <typename T>
__global__ void multigrid_extract_null_vector(
    void *out, const void *null_vecs, int vector_index, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  const int fine_vol = Xf * Yf * Zf * Tf;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = e * fine_vol;
  if (idx >= total || vector_index < 0 || vector_index >= E || e <= 0 ||
      fine_vol <= 0)
    return;

  const int e_idx = idx / fine_vol;
  const int site = idx - e_idx * fine_vol;
  const int stride_yzt = Yf * Zf * Tf;
  const int stride_zt = Zf * Tf;
  const int x = site / stride_yzt;
  int rest = site - x * stride_yzt;
  const int y = rest / stride_zt;
  rest -= y * stride_zt;
  const int z = rest / Tf;
  const int t = rest - z * Tf;
  const size_t nv_idx = multigrid_null_index(
      vector_index, e_idx, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const LatticeComplex<T> *nv =
      static_cast<const LatticeComplex<T> *>(null_vecs);
  LatticeComplex<T> *dst = static_cast<LatticeComplex<T> *>(out);
  dst[idx] = nv[nv_idx];
}

#if defined(QCU_HAVE_NVSHMEM)
__device__ inline int multigrid_nvshmem_rank_shift(
    int direction, int grid_x, int grid_y, int grid_z, int grid_t,
    int coord_x, int coord_y, int coord_z, int coord_t) {
  const int dims[4] = {grid_x, grid_y, grid_z, grid_t};
  int coord[4] = {coord_x, coord_y, coord_z, coord_t};
  for (int d = 0; d < 4; ++d) {
    const int shift = multigrid_coarse_shift_component(direction, d);
    if (dims[d] > 1) {
      coord[d] += shift;
      if (coord[d] < 0) coord[d] += dims[d];
      if (coord[d] >= dims[d]) coord[d] -= dims[d];
    }
  }
  return ((coord[0] * dims[1] + coord[1]) * dims[2] + coord[2]) * dims[3] +
         coord[3];
}

template <typename T>
__global__ void multigrid_nvshmem_put_halo(
    void *device_recv, const void *device_send, int E, int X, int Y, int Z,
    int Lt, int max_face, int grid_x, int grid_y, int grid_z, int grid_t,
    int coord_x, int coord_y, int coord_z, int coord_t, int rank) {
  const int direction = blockIdx.x * blockDim.x + threadIdx.x;
  if (direction >= 32 || E <= 0 || max_face <= 0) return;
  const int target = multigrid_nvshmem_rank_shift(
      direction, grid_x, grid_y, grid_z, grid_t, coord_x, coord_y, coord_z,
      coord_t);
  if (target != rank) {
    const size_t face_sites = static_cast<size_t>(
        multigrid_coarse_face_sites(direction, X, Y, Z, Lt, grid_x, grid_y,
                                    grid_z, grid_t));
    if (face_sites > 0) {
      // device_send/device_recv use a fixed [E,max_face] slot.  Transfer the
      // complete slot so every E channel keeps the same offset on the remote
      // PE when face_sites is smaller than max_face.
      const size_t bytes = static_cast<size_t>(2) * static_cast<size_t>(E) *
                           static_cast<size_t>(max_face) * sizeof(T);
      const size_t stride_bytes = static_cast<size_t>(E) *
                                  static_cast<size_t>(max_face) *
                                  sizeof(LatticeComplex<T>);
      const int receive_direction = direction ^ 1;
      char *remote_receive = static_cast<char *>(device_recv) +
                             static_cast<size_t>(receive_direction) *
                                 stride_bytes;
      const char *local_send = static_cast<const char *>(device_send) +
                               static_cast<size_t>(direction) * stride_bytes;
      nvshmem_putmem_nbi(remote_receive, local_send, bytes, target);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && blockIdx.x == 0) nvshmem_quiet();
}
#endif

// ---------------------------------------------------------------------------
// Distributed wide-stencil kernel.
//
// The ordinary wide kernel uses periodic modulo indexing because its input is
// a complete coarse lattice.  In an MPI run each rank owns only a local block.
// The host-side MG driver fills ``halo`` with the 32 remote neighbour blocks;
// this kernel reads the local vector for an interior neighbour and the padded
// halo for a coordinate outside the local block.  The halo layout is
// [E, X+2, Y+2, Z+2, Lt+2], with one layer on every side.
// ---------------------------------------------------------------------------
template <typename T>
__device__ inline LatticeComplex<T> multigrid_halo_read(
    const LatticeComplex<T> *in, const LatticeComplex<T> *halo, int E,
    int X, int Y, int Z, int Lt, int e, int x, int y, int z, int t,
    int dx, int dy, int dz, int dt, int grid_x, int grid_y, int grid_z,
    int grid_t) {
  int nx = x + dx, ny = y + dy, nz = z + dz, nt = t + dt;
  int coordinates[4] = {nx, ny, nz, nt};
  int dims[4] = {X, Y, Z, Lt};
  int grid[4] = {grid_x, grid_y, grid_z, grid_t};
  bool remote = false;
  for (int d = 0; d < 4; ++d) {
    if (coordinates[d] >= 0 && coordinates[d] < dims[d]) continue;
    if (grid[d] == 1) {
      // A non-distributed axis wraps inside this rank.  Keeping it in the
      // local coordinate range is what lets an x+y remote hop use the x
      // face while applying y periodicity locally.
      coordinates[d] %= dims[d];
      if (coordinates[d] < 0) coordinates[d] += dims[d];
    } else {
      remote = true;
    }
  }
  if (!remote) {
    int vol = X * Y * Z * Lt;
    int site = ((coordinates[0] * Y + coordinates[1]) * Z +
                coordinates[2]) * Lt + coordinates[3];
    return in[e * vol + site];
  }
  int hvol = (X + 2) * (Y + 2) * (Z + 2) * (Lt + 2);
  int hsite = ((((coordinates[0] + 1) * (Y + 2) +
                 (coordinates[1] + 1)) * (Z + 2) +
                (coordinates[2] + 1)) * (Lt + 2) +
               (coordinates[3] + 1));
  return halo[e * hvol + hsite];
}

// R3: shared accumulation core for the wide halo stencil.  The caller has
// already decomposed ``global_idx`` and applied the boundary filter; this
// function sums only the e range [e_begin, e_end) so the same code serves the
// thread-per-output kernel and the 8-lane split kernel (more blocks, better
// occupancy on the small coarse volume).
template <typename T>
__device__ inline LatticeComplex<T> multigrid_coarse_wide_halo_sum(
    const LatticeComplex<T> *in, const LatticeComplex<T> *h,
    const LatticeComplex<T> *sit, const LatticeComplex<T> *nn,
    const LatticeComplex<T> *dg, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int E_out, int site,
    int x, int y, int z, int t, int e_begin, int e_end, bool site_major) {
  int vol = X * Y * Z * Lt;
  int str_Ein = vol;
  int str_Eout = E * str_Ein;
  int str_dir = E * str_Eout;
  int str_pm = 4 * str_dir;
  int dg_str_s2 = 6 * E * str_Eout;
  int dg_str_s1 = 2 * dg_str_s2;
  int dg_str_pair = E * str_Eout;

  auto resolve_site = [&](int dx, int dy, int dz, int dt,
                          const LatticeComplex<T> **ptr, int *stride) {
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

  LatticeComplex<T> sum(0.0, 0.0);
  // R3-C: site-major assets store each site's E x E block contiguously
  // ([.., x,y,z,t, E_out, E_in]); the e index then steps by one element.
  // Measured 2026-12-12: the naive site-major variant was 9% slower overall
  // (4.149 vs 3.800 s; coarse +24%) because warp threads then read different
  // sites' blocks (non-coalesced); the branch stays env-gated and off by
  // default.  A warp-cooperative redesign would be needed to revisit it.
  const int sit_base = site_major ? (site * E * E + E_out * E)
                                  : (E_out * str_Eout + site);
  const int sit_step = site_major ? 1 : str_Ein;
  const int mat_step = site_major ? 1 : str_Ein;
  for (int e = e_begin; e < e_end; ++e)
    sum += sit[sit_base + e * sit_step] * in[e * vol + site];

  int dir_dx[4] = {1, 0, 0, 0};
  int dir_dy[4] = {0, 1, 0, 0};
  int dir_dz[4] = {0, 0, 1, 0};
  int dir_dt[4] = {0, 0, 0, 1};
  for (int d = 0; d < 4; ++d) {
    int sx = dir_dx[d], sy = dir_dy[d], sz = dir_dz[d], st = dir_dt[d];
    int plus_base = site_major
        ? ((d * vol + site) * E * E + E_out * E)
        : (d * str_dir + E_out * str_Eout + site);
    int minus_base = site_major
        ? (((4 + d) * vol + site) * E * E + E_out * E)
        : (str_pm + d * str_dir + E_out * str_Eout + site);
    const LatticeComplex<T> *pp, *pm;
    int sp, sm;
    int plus_site = resolve_site(sx, sy, sz, st, &pp, &sp);
    int minus_site = resolve_site(-sx, -sy, -sz, -st, &pm, &sm);
    for (int e = e_begin; e < e_end; ++e) {
      sum += nn[plus_base + e * mat_step] * pp[plus_site + e * sp];
      sum += nn[minus_base + e * mat_step] * pm[minus_site + e * sm];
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
        const int dg_lead = (s1i * 2 + s2i) * 6 + pi;
        int dg_base = site_major
            ? (dg_lead * vol * E * E + site * E * E + E_out * E)
            : (s1i * dg_str_s1 + s2i * dg_str_s2 + pi * dg_str_pair +
               E_out * str_Eout + site);
        const LatticeComplex<T> *pd;
        int sd;
        int diag_site = resolve_site(dx, dy, dz, dt, &pd, &sd);
        for (int e = e_begin; e < e_end; ++e)
          sum += dg[dg_base + e * mat_step] * pd[diag_site + e * sd];
      }
    }
  }
  return sum;
}

template <typename T>
__device__ inline void multigrid_coarse_dslash_wide_halo_impl(
    void *fermion_out, void *fermion_in, void *halo, void *sitting,
    void *hop_nn, void *hop_diag, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int boundary_only,
    int global_idx) {  int vol = X * Y * Z * Lt;
  int total_output = E * vol;
  if (global_idx >= total_output || E <= 0 || vol <= 0) return;

  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(fermion_out);
  const LatticeComplex<T> *in =
      static_cast<const LatticeComplex<T> *>(fermion_in);
  const LatticeComplex<T> *h = static_cast<const LatticeComplex<T> *>(halo);
  const LatticeComplex<T> *sit =
      static_cast<const LatticeComplex<T> *>(sitting);
  const LatticeComplex<T> *nn =
      static_cast<const LatticeComplex<T> *>(hop_nn);
  const LatticeComplex<T> *dg =
      static_cast<const LatticeComplex<T> *>(hop_diag);

  int E_out = global_idx / vol;
  int site = global_idx - E_out * vol;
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
  if (boundary_only >= 0 && (is_boundary ? 1 : 0) != boundary_only) return;

  out[global_idx] = multigrid_coarse_wide_halo_sum<T>(
      in, h, sit, nn, dg, E, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t,
      E_out, site, x, y, z, t, 0, E, false);
}

// R3: 8-lane split of the same stencil.  The thread-per-output kernel launches
// only E*vol/256 blocks (34 at L24 grid4, i.e. under one block per CU on a
// 60-CU DCU), which leaves the device mostly idle; this kernel splits the
// E_in loop across lanes and reduces the partials in shared memory.
// Measured (2026-12-12): 8 lanes cut the L24 coarse solve 1.66 -> 1.53 s
// (-3.7% wall in the same-job A/B); 16 lanes were 5% slower, so 8 is the
// optimum.  The kernel carries __launch_bounds__(512) because DTK's default
// 256-thread assumption otherwise makes every launch warn and codegen for
// the wrong block size.
template <typename T>
__global__ void __launch_bounds__(512)
multigrid_coarse_dslash_wide_halo_region_split(
    void *fermion_out, void *fermion_in, void *halo, void *sitting,
    void *hop_nn, void *hop_diag, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int boundary_only,
    bool site_major) {
  // SPECIALIZATION-NOTE (R3 8-lane E_in split): the plain wide dslash has
  // only E*vol/256 blocks (too few to fill a 60-CU DCU).  Each (64,8) block
  // computes one output with 8 lanes splitting the E_in contraction, then
  // reduces in shared memory; 8 lanes measured -3.7% coarse-solve wall while
  // 16 lanes was 5% slower.  `__launch_bounds__(512)` is required for DTK's
  // default 256-thread codegen assumptions.  The boundary filter must return
  // without storing for filtered-out sites (the boundary launch runs after
  // the interior launch and an unconditional zero store would overwrite it).
  // Same stencil algebra as multigrid_coarse_dslash_wide_halo_impl; only the
  // output partition differs.
  constexpr int kLanes = 8;
  // LatticeComplex has a constructor, which __shared__ cannot initialize;
  // stage the partials as raw real/imag pairs instead.
  __shared__ T sh[kLanes][64][2];
  int vol = X * Y * Z * Lt;
  int total_output = E * vol;
  if (E <= 0 || vol <= 0) return;
  const int out_idx = blockIdx.x * 64 + threadIdx.x;
  const int lane = threadIdx.y;
  if (out_idx >= total_output) {
    sh[lane][threadIdx.x][0] = (T)0;
    sh[lane][threadIdx.x][1] = (T)0;
    __syncthreads();
    return;
  }

  const LatticeComplex<T> *in =
      static_cast<const LatticeComplex<T> *>(fermion_in);
  const LatticeComplex<T> *h = static_cast<const LatticeComplex<T> *>(halo);
  const LatticeComplex<T> *sit =
      static_cast<const LatticeComplex<T> *>(sitting);
  const LatticeComplex<T> *nn =
      static_cast<const LatticeComplex<T> *>(hop_nn);
  const LatticeComplex<T> *dg =
      static_cast<const LatticeComplex<T> *>(hop_diag);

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
  // A filtered-out site must not store at all: the boundary launch runs after
  // the interior launch and an unconditional zero store would overwrite the
  // interior result (the thread-per-output kernel returns early instead).
  const bool active =
      boundary_only < 0 || (is_boundary ? 1 : 0) == boundary_only;
  LatticeComplex<T> part(0.0, 0.0);
  if (active) {
    const int e_begin = (lane * E) / kLanes;
    const int e_end = ((lane + 1) * E) / kLanes;
    part = multigrid_coarse_wide_halo_sum<T>(
        in, h, sit, nn, dg, E, X, Y, Z, Lt, grid_x, grid_y, grid_z, grid_t,
        E_out, site, x, y, z, t, e_begin, e_end, site_major);
  }
  sh[lane][threadIdx.x][0] = part.real();
  sh[lane][threadIdx.x][1] = part.imag();
  __syncthreads();
  if (lane == 0 && out_idx < total_output && active) {
    LatticeComplex<T> sum(sh[0][threadIdx.x][0], sh[0][threadIdx.x][1]);
    for (int l = 1; l < kLanes; ++l)
      sum += LatticeComplex<T>(sh[l][threadIdx.x][0],
                               sh[l][threadIdx.x][1]);
    static_cast<LatticeComplex<T> *>(fermion_out)[out_idx] = sum;
  }
}

template <typename T>
__global__ void multigrid_coarse_dslash_wide_halo(
    void *fermion_out, void *fermion_in, void *halo, void *sitting,
    void *hop_nn, void *hop_diag, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  multigrid_coarse_dslash_wide_halo_impl<T>(
      fermion_out, fermion_in, halo, sitting, hop_nn, hop_diag, E, X, Y, Z,
      Lt, grid_x, grid_y, grid_z, grid_t, -1, global_idx);
}

template <typename T>
__global__ void multigrid_coarse_dslash_wide_halo_region(
    void *fermion_out, void *fermion_in, void *halo, void *sitting,
    void *hop_nn, void *hop_diag, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t, int boundary_only) {
  const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  multigrid_coarse_dslash_wide_halo_impl<T>(
      fermion_out, fermion_in, halo, sitting, hop_nn, hop_diag, E, X, Y, Z,
      Lt, grid_x, grid_y, grid_z, grid_t, boundary_only, global_idx);
}

template <typename T>
__global__ void multigrid_coarse_dslash(void *fermion_out, void *fermion_in,
                                         void *hopping, void *sitting,
                                         int E, int X, int Y, int Z, int Lt) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int vol = X * Y * Z * Lt;
  int total_output = E * vol;
  if (global_idx >= total_output)
    return;
  // Early exit for invalid parameters
  if (E <= 0 || vol <= 0)
    return;

  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(fermion_out);
  LatticeComplex<T> *in = static_cast<LatticeComplex<T> *>(fermion_in);
  LatticeComplex<T> *hop = static_cast<LatticeComplex<T> *>(hopping);
  LatticeComplex<T> *sit = static_cast<LatticeComplex<T> *>(sitting);

  // Decompose global_idx into (E_out, site)
  int E_out = global_idx / vol;
  int site = global_idx - E_out * vol;

  // Decompose site into (x, y, z, t) — row-major (C-order) layout
  int stride_YZT = Y * Z * Lt;
  int stride_ZT = Z * Lt;
  int x = site / stride_YZT;
  int rest = site - x * stride_YZT;
  int y = rest / stride_ZT;
  rest -= y * stride_ZT;
  int z = rest / Lt;
  int t = rest - z * Lt;

  // Strides for hopping: shape [2, 4, E, E, X, Y, Z, T] in C-order
  // dim order: pm(2) × dir(4) × Eout(E) × Ein(E) × X × Y × Z × T
  int hop_vol = vol;
  int hop_stride_Ein = hop_vol;
  int hop_stride_Eout = E * hop_stride_Ein;
  int hop_stride_dir = E * hop_stride_Eout;
  int hop_stride_pm = 4 * hop_stride_dir;

  // Strides for sitting: shape [E, E, X, Y, Z, T] in C-order
  int sit_stride_Ein = hop_vol;
  int sit_stride_Eout = E * sit_stride_Ein;

  // Strides for fermion: shape [E, X, Y, Z, T] in C-order
  int ferm_stride_E = hop_vol;

  LatticeComplex<T> sum(0.0, 0.0);

  // --- Sitting term ---
  // out[E_out, x,y,z,t] = sum_e sitting[E_out, e, x,y,z,t] * in[e, x,y,z,t]
  int sit_base = E_out * sit_stride_Eout + site;
  for (int e = 0; e < E; e++) {
    sum += sit[sit_base + e * sit_stride_Ein] * in[e * ferm_stride_E + site];
  }

  // --- Hopping term: 4 directions × plus/minus ---
  // Direction data: offset (stride in flattened index), dim size, coordinate
  int dir_offsets[4] = {stride_YZT, stride_ZT, Lt, 1};
  int dir_dims[4] = {X, Y, Z, Lt};
  int dir_coords[4] = {x, y, z, t};

  for (int d = 0; d < 4; d++) {
    int offset = dir_offsets[d];
    int dim = dir_dims[d];
    int coord = dir_coords[d];

    // Forward neighbor: site + e_d (periodic)
    int fwd_coord = (coord + 1) % dim;
    int fwd_site = site - coord * offset + fwd_coord * offset;

    // Backward neighbor: site - e_d (periodic)
    int bwd_coord = (coord - 1 + dim) % dim;
    int bwd_site = site - coord * offset + bwd_coord * offset;

    // Base offsets for plus/minus hopping at this site, direction, E_out
    int hop_plus_base = 0 * hop_stride_pm + d * hop_stride_dir +
                        E_out * hop_stride_Eout + site;
    int hop_minus_base = 1 * hop_stride_pm + d * hop_stride_dir +
                         E_out * hop_stride_Eout + site;

    for (int e = 0; e < E; e++) {
      int e_offset = e * hop_stride_Ein;
      sum += hop[hop_plus_base + e_offset] * in[e * ferm_stride_E + fwd_site];
      sum += hop[hop_minus_base + e_offset] * in[e * ferm_stride_E + bwd_site];
    }
  }

  out[global_idx] = sum;
}
/**
 * @brief Wide-stencil coarse-grid dslash for the SCHUR-consistent coarse operator
 *        A_c = P^T S P (on-site + nearest-neighbour + diagonal couplings).
 *
 * The Schur operator S = D_oo - k^2 H_oe D_ee^{-1} H_eo couples odd sites x to
 * x, x±2μ (nearest in the coarse grid) AND x±μ±ν (diagonal), so its Galerkin
 * projection A_c = P^T S P has a 33-tensor stencil:
 *   sit      [E, E, X, Y, Z, T]            on-site
 *   hop_nn   [2, 4, E, E, X, Y, Z, T]      nearest (pm × dir)
 *   hop_diag [2, 2, 6, E, E, X, Y, Z, T]   diagonal (s1 × s2 × pair)
 *      pair: 0=(x,y) 1=(x,z) 2=(x,t) 3=(y,z) 4=(y,t) 5=(z,t); sign 0=+1 1=-1
 *
 * Kernel convention:
 *   out[j,c] += sit[j,e,c]·in[e,c]
 *             + hop_nn[pm,d,j,e,c]·in[e, c + pm?(+1):(-1) e_d]
 *             + hop_diag[s1,s2,pair,j,e,c]·in[e, c + s1 e_d1 + s2 e_d2]
 *
 * Layout is C-order (t fastest) everywhere, matching multigrid_coarse_dslash.
 */
template <typename T>
__global__ void multigrid_coarse_dslash_wide(void *fermion_out, void *fermion_in,
                                             void *sitting, void *hop_nn,
                                             void *hop_diag, int E, int X, int Y,
                                             int Z, int Lt) {
  int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int vol = X * Y * Z * Lt;
  int total_output = E * vol;
  if (global_idx >= total_output) return;
  if (E <= 0 || vol <= 0) return;

  LatticeComplex<T> *out = static_cast<LatticeComplex<T>*>(fermion_out);
  LatticeComplex<T> *in  = static_cast<LatticeComplex<T>*>(fermion_in);
  LatticeComplex<T> *sit = static_cast<LatticeComplex<T>*>(sitting);
  LatticeComplex<T> *nn  = static_cast<LatticeComplex<T>*>(hop_nn);
  LatticeComplex<T> *dg  = static_cast<LatticeComplex<T>*>(hop_diag);

  int E_out = global_idx / vol;
  int site  = global_idx - E_out * vol;

  // Decompose site into (x, y, z, t) — C-order layout
  int stride_YZT = Y * Z * Lt;
  int stride_ZT  = Z * Lt;
  int x = site / stride_YZT;
  int rest = site - x * stride_YZT;
  int y = rest / stride_ZT;
  rest -= y * stride_ZT;
  int z = rest / Lt;
  int t = rest - z * Lt;

  // Strides: [.., E, E, X, Y, Z, T] C-order
  int hop_vol = vol;
  int str_Ein  = hop_vol;
  int str_Eout = E * str_Ein;
  int str_dir  = E * str_Eout;
  int str_pm   = 4 * str_dir;
  // hop_diag dims: [2(s1), 2(s2), 6(pair), E, E, X, Y, Z, T]
  int dg_str_s2   = 6 * E * str_Eout;   // s2 stride
  int dg_str_s1   = 2 * dg_str_s2;      // s1 stride
  // (pair stride is E*str_Eout)
  int dg_str_pair = E * str_Eout;

  int sit_str_Ein  = hop_vol;
  int sit_str_Eout = E * sit_str_Ein;
  int ferm_str_E   = hop_vol;

  LatticeComplex<T> sum(0.0, 0.0);

  // --- Sitting (on-site) ---
  int sit_base = E_out * sit_str_Eout + site;
  for (int e = 0; e < E; e++) {
    sum += sit[sit_base + e * sit_str_Ein] * in[e * ferm_str_E + site];
  }

  // --- Nearest neighbours: 4 directions × plus/minus ---
  int dir_offsets[4] = {stride_YZT, stride_ZT, Lt, 1};
  int dir_dims[4]    = {X, Y, Z, Lt};
  int dir_coords[4]  = {x, y, z, t};
  for (int d = 0; d < 4; d++) {
    int offset = dir_offsets[d];
    int dim    = dir_dims[d];
    int coord  = dir_coords[d];
    int fwd_coord = (coord + 1) % dim;
    int bwd_coord = (coord - 1 + dim) % dim;
    int fwd_site  = site - coord * offset + fwd_coord * offset;
    int bwd_site  = site - coord * offset + bwd_coord * offset;
    int nn_plus_base  = 0 * str_pm + d * str_dir + E_out * str_Eout + site;
    int nn_minus_base = 1 * str_pm + d * str_dir + E_out * str_Eout + site;
    for (int e = 0; e < E; e++) {
      int e_off = e * str_Ein;
      sum += nn[nn_plus_base  + e_off] * in[e * ferm_str_E + fwd_site];
      sum += nn[nn_minus_base + e_off] * in[e * ferm_str_E + bwd_site];
    }
  }

  // The A basis is a single-hop operator: hop_diag is identically zero and
  // the caller may pass a null pointer to skip the 3 GB diagonal read.
  if (hop_diag != nullptr) {
  // --- Diagonal couplings: 6 pairs × 4 sign combos ---
  // hop_diag [s1,s2,pair,E,E,X,Y,Z,T]: neighbour = c + s1*e_d1 + s2*e_d2
  int pair_d1[6] = {0, 0, 0, 1, 1, 2};  // (x,y),(x,z),(x,t),(y,z),(y,t),(z,t)
  int pair_d2[6] = {1, 2, 3, 2, 3, 3};
  for (int pi = 0; pi < 6; pi++) {
    int d1 = pair_d1[pi], d2 = pair_d2[pi];
    for (int s1i = 0; s1i < 2; s1i++) {      // 0 → +1, 1 → -1
      for (int s2i = 0; s2i < 2; s2i++) {
        int s1 = (s1i == 0) ? 1 : -1;
        int s2 = (s2i == 0) ? 1 : -1;
        // neighbour coordinate along d1, d2
        int n1 = (dir_coords[d1] + s1 + dir_dims[d1]) % dir_dims[d1];
        int n2 = (dir_coords[d2] + s2 + dir_dims[d2]) % dir_dims[d2];
        int ns = site;
        if (d1 == 0)      ns = ns - x * stride_YZT + n1 * stride_YZT;
        else if (d1 == 1) ns = ns - y * stride_ZT + n1 * stride_ZT;
        else if (d1 == 2) ns = ns - z * Lt + n1 * Lt;
        else              ns = ns - t + n1;      // d1 == 3
        // apply d2 on the (possibly d1-shifted) coordinates
        int cur = (d2 == 0) ? (ns / stride_YZT) :
                  (d2 == 1) ? ((ns % stride_YZT) / stride_ZT) :
                  (d2 == 2) ? ((ns % stride_ZT) / Lt) :
                              (ns % Lt);
        int delta = n2 - cur;
        ns += delta * dir_offsets[d2];
        int dg_base = s1i * dg_str_s1 + s2i * dg_str_s2 + pi * dg_str_pair +
                      E_out * str_Eout + site;
        for (int e = 0; e < E; e++) {
          sum += dg[dg_base + e * str_Ein] * in[e * ferm_str_E + ns];
        }
      }
    }
  }
  }  // hop_diag != nullptr
  out[global_idx] = sum;
}
/**
 * @brief FUSED coarse-level BiStabCG solver — the ENTIRE coarse solve runs in
 *        ONE kernel launch.
 *
 * Motivation: the GPU runs at idle clock (210 MHz) for the many tiny kernels of
 * a per-iteration coarse solve (~13 launches/iter × 30-90 iters ≈ 400-1200
 * launches per V-cycle at ~107 µs each).  This single kernel does all BiStabCG
 * iterations internally with block reductions, costing ONE launch per solve.
 *
 * Coarse vectors are [E, X, Y, Z, Lt] C-order (n = E·X·Y·Z·Lt elements).  Each
 * of 256 threads owns elements at stride 256.  The 33-tensor coarse operator
 * A_c = P^T S P (sit + hop_nn + hop_diag) is applied in-kernel.  All vectors
 * live in global memory (the coarse grid is tiny, ~49 KB, so L2 serves the
 * neighbour reads).
 *
 * @param x,r_tilde,r,p,v,s,t  BiStabCG vectors [n] (x and p/v/s/t zeroed here)
 * @param rhs    RHS [n]
 * @param sitting,hop_nn,hop_diag  33-tensor coarse operator
 * @param E,X,Y,Z,Lt  coarse dims
 * @param max_iter  max BiStabCG iterations
 * @param tol    relative convergence target (||r|| < tol·||rhs||)
 */
#define _CS_REDUCE(sum)                                                     \
  sred[tid].x = (sum).real(); sred[tid].y = (sum).imag(); __syncthreads();   \
  for (int k = NT/2; k > 0; k >>= 1) {                                      \
    if (tid < k) {                                                           \
      sred[tid].x += sred[tid + k].x;                                        \
      sred[tid].y += sred[tid + k].y;                                        \
    }                                                                        \
    __syncthreads();                                                         \
  }

template <typename T>
__global__ void multigrid_coarse_solve(void *x, void *rhs, void *r_tilde,
                                       void *r, void *p, void *v, void *s,
                                       void *t, void *sitting, void *hop_nn,
                                       void *hop_diag, int E, int X, int Y,
                                       int Z, int Lt, int max_iter, T tol) {
  // ALGORITHM-NOTE (coarse guarded BiCGStab, single cooperative block):
  // This is the legacy single-CTA coarse solve: all scalars and reductions
  // stay in shared memory/registers with grid.sync()-style synchronization,
  // no host round trip.  The coarse Schur operator A_c is not Hermitian
  // (only gamma5-Hermitian / indefinite), so BiCGStab is used with guarded
  // scalar updates (see coarse_solve guards / AGENTS.md) to survive
  // post-convergence breakdown.  `multigrid_coarse_solve_cg` is retained for
  // diagnostics only; the production coarse path is guarded BiCGStab (the
  // function name "cg" in older code/docs is historical).  Multi-rank uses
  // the host-coordinated guarded BiCGStab instead (no cooperative launch).
  const int NT = 256;
  int n = E * X * Y * Z * Lt;
  int tid = threadIdx.x;
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data sred[NT];
  __shared__ complex_data s_rho, s_rtv, s_ts, s_tt, s_norm2;
  __shared__ complex_data s_beta, s_alpha, s_omega;
  __shared__ T s_r0;

  LatticeComplex<T> *xr = static_cast<LatticeComplex<T>*>(x);
  LatticeComplex<T> *br = static_cast<LatticeComplex<T>*>(rhs);
  LatticeComplex<T> *rtr = static_cast<LatticeComplex<T>*>(r_tilde);
  LatticeComplex<T> *rr = static_cast<LatticeComplex<T>*>(r);
  LatticeComplex<T> *pr = static_cast<LatticeComplex<T>*>(p);
  LatticeComplex<T> *vr = static_cast<LatticeComplex<T>*>(v);
  LatticeComplex<T> *sr = static_cast<LatticeComplex<T>*>(s);
  LatticeComplex<T> *tr = static_cast<LatticeComplex<T>*>(t);
  const LatticeComplex<T> *sit = static_cast<const LatticeComplex<T>*>(sitting);
  const LatticeComplex<T> *nn  = static_cast<const LatticeComplex<T>*>(hop_nn);
  const LatticeComplex<T> *dg  = static_cast<const LatticeComplex<T>*>(hop_diag);

  // ---- Init ----
  for (int i = tid; i < n; i += NT) {
    xr[i] = LatticeComplex<T>(0,0);
    rr[i] = br[i];
    rtr[i] = br[i];
    pr[i] = LatticeComplex<T>(0,0);
    vr[i] = LatticeComplex<T>(0,0);
    sr[i] = LatticeComplex<T>(0,0);
    tr[i] = LatticeComplex<T>(0,0);
  }
  __syncthreads();

  // ---- ||rhs|| ----
  {
    LatticeComplex<T> sum(0,0);
    for (int i = tid; i < n; i += NT) sum += br[i].conj() * br[i];
    _CS_REDUCE(sum);
    if (tid == 0) s_r0 = sqrt(sred[0].x > 0 ? sred[0].x : 0);
    __syncthreads();
    if (s_r0 < (T)1e-30) return;
  }

  // ---- Wide 33-stencil coarse dslash (out = A_c·in) ----
  // Thread computes output elements tid, tid+NT, ...
  auto dslash = [&](LatticeComplex<T> *out, const LatticeComplex<T> *in) {
    int vol = X*Y*Z*Lt;
    int stride_YZT = Y*Z*Lt, stride_ZT = Z*Lt;
    int str_Ein = vol, str_Eout = E*vol, str_dir = E*str_Eout, str_pm = 4*str_dir;
    int dg_str_s1 = 2*6*E*str_Eout, dg_str_s2 = 6*E*str_Eout, dg_str_pair = E*str_Eout;
    int d1s[6] = {0,0,0,1,1,2}, d2s[6] = {1,2,3,2,3,3};
    int offs[4] = {stride_YZT, stride_ZT, Lt, 1}, dims[4] = {X,Y,Z,Lt};
    for (int idx = tid; idx < n; idx += NT) {
      int E_out = idx / (X*Y*Z*Lt);
      int site  = idx - E_out * (X*Y*Z*Lt);
      int xc = site / stride_YZT; int rem = site % stride_YZT;
      int yc = rem / stride_ZT;   rem %= stride_ZT;
      int zc = rem / Lt;          int tc = rem % Lt;
      int coords[4] = {xc,yc,zc,tc};
      LatticeComplex<T> sum(0,0);
      int sb = E_out*str_Eout + site;
      for (int e=0; e<E; e++) sum += sit[sb + e*str_Ein] * in[e*str_Ein + site];
      for (int d=0; d<4; d++) {
        int fwd=(coords[d]+1)%dims[d], bwd=(coords[d]-1+dims[d])%dims[d];
        int fs = site - coords[d]*offs[d] + fwd*offs[d];
        int bs = site - coords[d]*offs[d] + bwd*offs[d];
        int nb = E_out*str_Eout + site;
        for (int e=0; e<E; e++) {
          sum += nn[0*str_pm + d*str_dir + nb + e*str_Ein] * in[e*str_Ein + fs];
          sum += nn[1*str_pm + d*str_dir + nb + e*str_Ein] * in[e*str_Ein + bs];
        }
      }
      for (int pi=0; pi<6; pi++) {
        int d1=d1s[pi], d2=d2s[pi];
        for (int s1i=0; s1i<2; s1i++) for (int s2i=0; s2i<2; s2i++) {
          int sgn1 = s1i==0?1:-1, sgn2 = s2i==0?1:-1;
          int n1 = (coords[d1]+sgn1+dims[d1])%dims[d1];
          int n2 = (coords[d2]+sgn2+dims[d2])%dims[d2];
          int ns = site;
          if (d1==0) ns = ns - xc*stride_YZT + n1*stride_YZT;
          else if (d1==1) ns = ns - yc*stride_ZT + n1*stride_ZT;
          else if (d1==2) ns = ns - zc*Lt + n1*Lt;
          else ns = ns - tc + n1;
          int cur = (d2==0)?(ns/stride_YZT):(d2==1)?((ns%stride_YZT)/stride_ZT):(d2==2)?((ns%stride_ZT)/Lt):(ns%Lt);
          ns += (n2-cur)*offs[d2];
          int db = s1i*dg_str_s1 + s2i*dg_str_s2 + pi*dg_str_pair + E_out*str_Eout + site;
          for (int e=0; e<E; e++) sum += dg[db + e*str_Ein] * in[e*str_Ein + ns];
        }
      }
      out[idx] = sum;
    }
  };

  LatticeComplex<T> rho(1,0), rho_prev(1,0), alpha(1,0), omega(1,0), rtv, ts, tt;
  T target = tol * s_r0;

  for (int it = 0; it < max_iter; ++it) {
    // 1. rho = <r_tilde, r>
    {
      LatticeComplex<T> sum(0,0);
      for (int i = tid; i < n; i += NT) sum += rtr[i].conj() * rr[i];
      _CS_REDUCE(sum);
      if (tid == 0) {
        s_rho = sred[0];
        rho = LatticeComplex<T>(sred[0].x, sred[0].y);
      }
      __syncthreads();
    }
    // 2. beta = (rho/rho_prev)*(alpha/omega); rho_prev = rho
    if (tid == 0) {
      LatticeComplex<T> beta = (rho / rho_prev) * (alpha / omega);
      s_beta.x = beta.real();
      s_beta.y = beta.imag();
      rho_prev = rho;
    }
    __syncthreads();
    // 3. p = r + beta*(p - omega*v)
    LatticeComplex<T> beta(s_beta.x, s_beta.y);
    for (int i = tid; i < n; i += NT) pr[i] = rr[i] + beta * (pr[i] - omega * vr[i]);
    __syncthreads();
    // 4. v = A_c·p
    dslash(vr, pr);
    __syncthreads();
    // 5. rtv = <r_tilde, v>; alpha = rho/rtv
    {
      LatticeComplex<T> sum(0,0);
      for (int i = tid; i < n; i += NT) sum += rtr[i].conj() * vr[i];
      _CS_REDUCE(sum);
      if (tid == 0) {
        rtv = LatticeComplex<T>(sred[0].x, sred[0].y);
        LatticeComplex<T> alpha_value = rho / rtv;
        s_alpha.x = alpha_value.real();
        s_alpha.y = alpha_value.imag();
        alpha = alpha_value;
      }
      __syncthreads();
    }
    // 6. s = r - alpha*v
    for (int i = tid; i < n; i += NT) sr[i] = rr[i] - alpha * vr[i];
    __syncthreads();
    // 7. t = A_c·s
    dslash(tr, sr);
    __syncthreads();
    // 8. ts = <t,s>, tt = <t,t>; omega = ts/tt
    {
      LatticeComplex<T> sum(0,0), sum2(0,0);
      for (int i = tid; i < n; i += NT) {
        sum  += tr[i].conj() * sr[i];
        sum2 += tr[i].conj() * tr[i];
      }
      sred[tid].x = sum.real();
      sred[tid].y = sum.imag();
      __syncthreads();
      for (int k = NT/2; k > 0; k >>= 1) {
        if (tid < k) {
          sred[tid].x += sred[tid+k].x;
          sred[tid].y += sred[tid+k].y;
        }
        __syncthreads();
      }
      if (tid == 0)
        ts = LatticeComplex<T>(sred[0].x, sred[0].y);
      __syncthreads();
      sred[tid].x = sum2.real();
      sred[tid].y = sum2.imag();
      __syncthreads();
      for (int k = NT/2; k > 0; k >>= 1) {
        if (tid < k) {
          sred[tid].x += sred[tid+k].x;
          sred[tid].y += sred[tid+k].y;
        }
        __syncthreads();
      }
      if (tid == 0) {
        tt = LatticeComplex<T>(sred[0].x, sred[0].y);
        LatticeComplex<T> omega_value = ts / tt;
        s_omega.x = omega_value.real();
        s_omega.y = omega_value.imag();
        omega = omega_value;
      }
      __syncthreads();
    }
    // 9. r = s - omega*t ; x = x + alpha*p + omega*s
    for (int i = tid; i < n; i += NT) {
      rr[i] = sr[i] - omega * tr[i];
      xr[i] = xr[i] + alpha * pr[i] + omega * sr[i];
    }
    __syncthreads();
    // 10. ||r||² and convergence
    {
      LatticeComplex<T> sum(0,0);
      for (int i = tid; i < n; i += NT) sum += rr[i].conj() * rr[i];
      _CS_REDUCE(sum);
      if (tid == 0) {
        s_norm2 = sred[0];
      }
      __syncthreads();
      if (s_norm2.x < target * target) break;
    }
  }
}
#undef _CS_REDUCE

// ====================================================================
// COOPERATIVE-GROUPS PARALLEL FUSED COARSE BiStabCG SOLVE (2026-08-02)
// --------------------------------------------------------------------
// Replaces the per-iteration coarse path (bistabcg_iter_coarse: ~14 tiny
// kernel launches + 1 host sync per iteration, ~1.3 ms/iter on this
// WSL2/V100 box — the launch/execution overhead, NOT compute) with ONE
// cooperative kernel that runs the ENTIRE BiStabCG solve in-kernel.
//
// grid.sync() is the only "barrier" (~2-5 us each); per iteration there
// are 4 cross-block reductions (rho, rtv, [ts,tt], norm2) = 8 grid.syncs,
// plus the wide 33-tensor dslash, all grid-strided across n elements.
//
// Launch: cudaLaunchCooperativeKernel with grid = ceil(n/NT) blocks.
// Requires the grid to be co-resident (n <= ~50k elements for NT=256 on a
// V100) — always true for the coarsest level of our lattices.
//
// @param partials  scratch [gridDim.x] LatticeComplex — per-block dot sums
// @param target    convergence target (||r|| < target), target = tol*||rhs||
// ====================================================================
template <typename T, int NT>
__global__ void multigrid_coarse_solve_cg(
    void *x, void *rhs, void *r_tilde, void *r, void *p, void *v, void *s,
    void *t, void *sitting, void *hop_nn, void *hop_diag,
    int E, int X, int Y, int Z, int Lt, int max_iter, T tol,
    void *partials, void *breakdown_ptr) {
  cg::grid_group grid = cg::this_grid();
  const int n = E * X * Y * Z * Lt;
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int nblocks = gridDim.x;
  const int NT_local = NT;
  using complex_data = typename LatticeComplex<T>::_data_type;
  __shared__ complex_data sred[NT];

  LatticeComplex<T> *xr  = static_cast<LatticeComplex<T>*>(x);
  LatticeComplex<T> *br  = static_cast<LatticeComplex<T>*>(rhs);
  LatticeComplex<T> *rtr = static_cast<LatticeComplex<T>*>(r_tilde);
  LatticeComplex<T> *rr  = static_cast<LatticeComplex<T>*>(r);
  LatticeComplex<T> *pr  = static_cast<LatticeComplex<T>*>(p);
  LatticeComplex<T> *vr  = static_cast<LatticeComplex<T>*>(v);
  LatticeComplex<T> *sr  = static_cast<LatticeComplex<T>*>(s);
  LatticeComplex<T> *tr  = static_cast<LatticeComplex<T>*>(t);
  const LatticeComplex<T> *sit = static_cast<const LatticeComplex<T>*>(sitting);
  const LatticeComplex<T> *nn  = static_cast<const LatticeComplex<T>*>(hop_nn);
  const LatticeComplex<T> *dg  = static_cast<const LatticeComplex<T>*>(hop_diag);
  LatticeComplex<T> *prt = static_cast<LatticeComplex<T>*>(partials);
  int *breakdown = static_cast<int*>(breakdown_ptr);

  // ---- Init vectors (grid-stride) ----
  for (int i = bid * NT_local + tid; i < n; i += nblocks * NT_local) {
    xr[i] = LatticeComplex<T>(0,0);
    rr[i] = br[i];
    rtr[i] = br[i];
    pr[i] = LatticeComplex<T>(0,0);
    vr[i] = LatticeComplex<T>(0,0);
    sr[i] = LatticeComplex<T>(0,0);
    tr[i] = LatticeComplex<T>(0,0);
  }
  grid.sync();

  // ---- ||rhs|| (r0) via block reduction ----
  {
    LatticeComplex<T> sum(0,0);
    for (int i = bid * NT_local + tid; i < n; i += nblocks * NT_local)
      sum += br[i].conj() * br[i];
    sred[tid].x = sum.real();
    sred[tid].y = sum.imag();
    __syncthreads();
    for (int k = NT_local/2; k > 0; k >>= 1) {
      if (tid < k) {
        sred[tid].x += sred[tid+k].x;
        sred[tid].y += sred[tid+k].y;
      }
      __syncthreads();
    }
    if (tid == 0)
      prt[bid] = LatticeComplex<T>(sred[0].x, sred[0].y);
    grid.sync();
    // every block sums the partials locally
    LatticeComplex<T> tot(0,0);
    for (int b = 0; b < nblocks; b++) tot += prt[b];
    bool bad_norm = multigrid_cg_bad(tot) || tot.real() < (T)0;
    if (multigrid_cg_abort<T>(grid, tid, breakdown, bad_norm)) return;
    T r0 = sqrt(tot.real() > 0 ? tot.real() : 0);
    T target = tol * r0;
    bool bad_target = (tol != tol) || fabs(tol) == INFINITY || tol < (T)0 ||
                      (target != target) || fabs(target) == INFINITY;
    if (multigrid_cg_abort<T>(grid, tid, breakdown, bad_target)) return;
    grid.sync();  // before next block-partial overwrites prt[]

    if (r0 < (T)1e-4) return;
    const T scale = tot.real();

    // ---- Wide 33-tensor coarse dslash (out = A_c·in), grid-stride ----
    auto dslash = [&](LatticeComplex<T> *out, const LatticeComplex<T> *in) {
      int vol = X*Y*Z*Lt;
      int stride_YZT = Y*Z*Lt, stride_ZT = Z*Lt;
      int str_Ein = vol, str_Eout = E*vol, str_dir = E*str_Eout, str_pm = 4*str_dir;
      int dg_str_s1 = 2*6*E*str_Eout, dg_str_s2 = 6*E*str_Eout, dg_str_pair = E*str_Eout;
      int d1s[6] = {0,0,0,1,1,2}, d2s[6] = {1,2,3,2,3,3};
      int offs[4] = {stride_YZT, stride_ZT, Lt, 1}, dims[4] = {X,Y,Z,Lt};
      for (int idx = bid*NT_local + tid; idx < n; idx += nblocks*NT_local) {
        int E_out = idx / (X*Y*Z*Lt);
        int site  = idx - E_out * (X*Y*Z*Lt);
        int xc = site / stride_YZT; int rem = site % stride_YZT;
        int yc = rem / stride_ZT;   rem %= stride_ZT;
        int zc = rem / Lt;          int tc = rem % Lt;
        int coords[4] = {xc,yc,zc,tc};
        LatticeComplex<T> sum(0,0);
        int sb = E_out*str_Eout + site;
        for (int e=0; e<E; e++) sum += sit[sb + e*str_Ein] * in[e*str_Ein + site];
        for (int d=0; d<4; d++) {
          int fwd=(coords[d]+1)%dims[d], bwd=(coords[d]-1+dims[d])%dims[d];
          int fs = site - coords[d]*offs[d] + fwd*offs[d];
          int bs = site - coords[d]*offs[d] + bwd*offs[d];
          int nb = E_out*str_Eout + site;
          for (int e=0; e<E; e++) {
            sum += nn[0*str_pm + d*str_dir + nb + e*str_Ein] * in[e*str_Ein + fs];
            sum += nn[1*str_pm + d*str_dir + nb + e*str_Ein] * in[e*str_Ein + bs];
          }
        }
        for (int pi=0; pi<6; pi++) {
          int d1=d1s[pi], d2=d2s[pi];
          for (int s1i=0; s1i<2; s1i++) for (int s2i=0; s2i<2; s2i++) {
            int sgn1 = s1i==0?1:-1, sgn2 = s2i==0?1:-1;
            int n1 = (coords[d1]+sgn1+dims[d1])%dims[d1];
            int n2 = (coords[d2]+sgn2+dims[d2])%dims[d2];
            int ns = site;
            if (d1==0) ns = ns - xc*stride_YZT + n1*stride_YZT;
            else if (d1==1) ns = ns - yc*stride_ZT + n1*stride_ZT;
            else if (d1==2) ns = ns - zc*Lt + n1*Lt;
            else ns = ns - tc + n1;
            int cur = (d2==0)?(ns/stride_YZT):(d2==1)?((ns%stride_YZT)/stride_ZT):(d2==2)?((ns%stride_ZT)/Lt):(ns%Lt);
            ns += (n2-cur)*offs[d2];
            int db = s1i*dg_str_s1 + s2i*dg_str_s2 + pi*dg_str_pair + E_out*str_Eout + site;
            for (int e=0; e<E; e++) sum += dg[db + e*str_Ein] * in[e*str_Ein + ns];
          }
        }
        out[idx] = sum;
      }
    };

    // ---- Block dot: computes <a,b> partial into prt[bid] ----
    auto block_dot = [&](const LatticeComplex<T>* a, const LatticeComplex<T>* b) {
      LatticeComplex<T> sum(0,0);
      for (int i = bid*NT_local + tid; i < n; i += nblocks*NT_local)
        sum += a[i].conj() * b[i];
      sred[tid].x = sum.real();
      sred[tid].y = sum.imag();
      __syncthreads();
      for (int k = NT_local/2; k > 0; k >>= 1) {
        if (tid < k) {
          sred[tid].x += sred[tid+k].x;
          sred[tid].y += sred[tid+k].y;
        }
        __syncthreads();
      }
      if (tid == 0)
        prt[bid] = LatticeComplex<T>(sred[0].x, sred[0].y);
      grid.sync();
      LatticeComplex<T> tot(0,0);
      for (int b = 0; b < nblocks; b++) tot += prt[b];
      grid.sync();  // protect prt[] before next block_dot overwrites
      return tot;
    };

    LatticeComplex<T> rho(1,0), rho_prev(1,0), alpha(1,0), omega(1,0);
    for (int it = 0; it < max_iter; ++it) {
      // 1. rho = <rt, r>
      rho = block_dot(rtr, rr);
      if (multigrid_cg_abort<T>(
              grid, tid, breakdown,
              multigrid_cg_bad(rho) ||
                  multigrid_cg_near_zero(rho, scale)))
        break;
      // 2. beta; rho_prev = rho
      bool bad_recurrence = multigrid_cg_bad(rho_prev) ||
                            multigrid_cg_bad(alpha) ||
                            multigrid_cg_bad(omega) ||
                            multigrid_cg_abs1(omega) <= (T)1e-13 ||
                            (it > 0 && multigrid_cg_near_zero(rho_prev, scale));
      if (multigrid_cg_abort<T>(grid, tid, breakdown, bad_recurrence))
        break;
      LatticeComplex<T> beta = (rho / rho_prev) * (alpha / omega);
      if (multigrid_cg_abort<T>(grid, tid, breakdown,
                                multigrid_cg_bad(beta)))
        break;
      rho_prev = rho;
      // 3. p = r + beta*(p - omega*v)
      for (int i = bid*NT_local + tid; i < n; i += nblocks*NT_local)
        pr[i] = rr[i] + beta * (pr[i] - omega * vr[i]);
      __syncthreads();
      // 4. v = A_c·p
      dslash(vr, pr);
      __syncthreads();
      // 5. rtv; alpha = rho/rtv
      LatticeComplex<T> rtv = block_dot(rtr, vr);
      if (multigrid_cg_abort<T>(
              grid, tid, breakdown,
              multigrid_cg_bad(rtv) ||
                  multigrid_cg_near_zero(rtv, scale)))
        break;
      alpha = rho / rtv;
      if (multigrid_cg_abort<T>(grid, tid, breakdown,
                                multigrid_cg_bad(alpha)))
        break;
      // 6. s = r - alpha*v
      for (int i = bid*NT_local + tid; i < n; i += nblocks*NT_local)
        sr[i] = rr[i] - alpha * vr[i];
      __syncthreads();
      // 7. t = A_c·s
      dslash(tr, sr);
      __syncthreads();
      // 8. ts = <t,s>, tt = <t,t>  (one pass)
      {
        LatticeComplex<T> s1(0,0), s2(0,0);
        for (int i = bid*NT_local + tid; i < n; i += nblocks*NT_local) {
          s1 += tr[i].conj() * sr[i];
          s2 += tr[i].conj() * tr[i];
        }
        sred[tid].x = s1.real();
        sred[tid].y = s1.imag();
        __syncthreads();
        for (int k = NT_local/2; k > 0; k >>= 1) {
          if (tid < k) {
            sred[tid].x += sred[tid+k].x;
            sred[tid].y += sred[tid+k].y;
          }
          __syncthreads();
        }
        if (tid == 0)
          prt[bid] = LatticeComplex<T>(sred[0].x, sred[0].y);
        grid.sync();
        LatticeComplex<T> ts(0,0);
        for (int b = 0; b < nblocks; b++) ts += prt[b];
        grid.sync();
        sred[tid].x = s2.real();
        sred[tid].y = s2.imag();
        __syncthreads();
        for (int k = NT_local/2; k > 0; k >>= 1) {
          if (tid < k) {
            sred[tid].x += sred[tid+k].x;
            sred[tid].y += sred[tid+k].y;
          }
          __syncthreads();
        }
        if (tid == 0)
          prt[bid] = LatticeComplex<T>(sred[0].x, sred[0].y);
        grid.sync();
        LatticeComplex<T> tt(0,0);
        for (int b = 0; b < nblocks; b++) tt += prt[b];
        grid.sync();
        if (multigrid_cg_abort<T>(
                grid, tid, breakdown,
                multigrid_cg_bad(ts) || multigrid_cg_bad(tt) ||
                    multigrid_cg_near_zero(tt, scale)))
          break;
        omega = ts / tt;
        if (multigrid_cg_abort<T>(
                grid, tid, breakdown,
                multigrid_cg_bad(omega) ||
                    multigrid_cg_abs1(omega) <= (T)1e-13))
          break;
      }
      // 9. r = s - omega*t ; x += alpha*p + omega*s
      for (int i = bid*NT_local + tid; i < n; i += nblocks*NT_local) {
        rr[i] = sr[i] - omega * tr[i];
        xr[i] = xr[i] + alpha * pr[i] + omega * sr[i];
      }
      __syncthreads();
      // 10. ||r||^2 and convergence
      LatticeComplex<T> nr = block_dot(rr, rr);
      if (multigrid_cg_abort<T>(
              grid, tid, breakdown,
              multigrid_cg_bad(nr) || nr.real() < (T)0))
        break;
      if (nr.real() < target * target) break;
    }
  }
}

// Explicit template instantiations
template __global__ void multigrid_restrict<float>(
    void *coarse_out, void *fine_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_restrict<double>(
    void *coarse_out, void *fine_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_prolong<float>(
    void *fine_out, void *coarse_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_prolong<double>(
    void *fine_out, void *coarse_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_restrict_cast<float, float>(
    void *coarse_out, void *fine_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_restrict_cast<float, double>(
    void *coarse_out, void *fine_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_restrict_cast<double, float>(
    void *coarse_out, void *fine_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_restrict_cast<double, double>(
    void *coarse_out, void *fine_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_prolong_cast<float, float>(
    void *fine_out, void *coarse_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_prolong_cast<float, double>(
    void *fine_out, void *coarse_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_prolong_cast<double, float>(
    void *fine_out, void *coarse_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_prolong_cast<double, double>(
    void *fine_out, void *coarse_in, void *null_vecs, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
template __global__ void multigrid_coarse_dslash<float>(
    void *fermion_out, void *fermion_in, void *hopping, void *sitting,
    int E, int X, int Y, int Z, int Lt);
template __global__ void multigrid_coarse_dslash<double>(
    void *fermion_out, void *fermion_in, void *hopping, void *sitting,
    int E, int X, int Y, int Z, int Lt);
template __global__ void multigrid_coarse_dslash_wide<float>(
    void *fermion_out, void *fermion_in, void *sitting, void *hop_nn,
    void *hop_diag, int E, int X, int Y, int Z, int Lt);
template __global__ void multigrid_coarse_dslash_wide<double>(
    void *fermion_out, void *fermion_in, void *sitting, void *hop_nn,
    void *hop_diag, int E, int X, int Y, int Z, int Lt);
template __global__ void multigrid_coarse_dslash_wide_halo<float>(
    void *fermion_out, void *fermion_in, void *halo, void *sitting,
    void *hop_nn, void *hop_diag, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t);
template __global__ void multigrid_coarse_dslash_wide_halo<double>(
    void *fermion_out, void *fermion_in, void *halo, void *sitting,
    void *hop_nn, void *hop_diag, int E, int X, int Y, int Z, int Lt,
    int grid_x, int grid_y, int grid_z, int grid_t);
template __global__ void multigrid_coarse_solve<float>(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    void*, int, int, int, int, int, int, float);
template __global__ void multigrid_coarse_solve<double>(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    void*, int, int, int, int, int, int, double);
template __global__ void multigrid_coarse_solve_cg<float, 256>(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    void*, int, int, int, int, int, int, float, void*, void*);
template __global__ void multigrid_coarse_solve_cg<double, 256>(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
    void*, int, int, int, int, int, int, double, void*, void*);
// ---- Parity-split ↔ full-site layout conversion kernels ----
// Layouts:
//   Full-site:   [sc, X, Y, Z, Lt]       — all sites, contiguous t
//   Parity-split:[2, sc, X, Y, Z, Lt/2]  — channel 0 = even, channel 1 = odd
//
// CRITICAL — parity convention (checkerboard, matches tools.oooxyzt2poooxyzt):
//   A full site (x,y,z,t) belongs to parity p = (x+y+z+t) % 2.
//   Let eo = (x+y+z) % 2 (spatial parity).  For a given spatial site:
//     * even parity (p=0): t_full = 2*t_half + eo
//     * odd  parity (p=1): t_full = 2*t_half + (1 - eo)
//   So t_half is NOT simply "even/odd t"; the t-offset depends on (x+y+z)%2.
//   (Historical bug: these kernels used t_full = 2*t_half+1 unconditionally,
//   which is only correct when (x+y+z) is even.  For (x+y+z) odd the odd
//   channel lives on EVEN t-slices, so the mapping was scrambled and every
//   V-cycle correction blew up the residual.)
template <typename T>
__global__ void multigrid_odd_to_full(void *full_out, void *odd_in,
                                       int sc, int X, int Y, int Z, int Lt_full) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int Lt_half = Lt_full / 2;
  int vol_half = X * Y * Z * Lt_half;
  int total_output = sc * vol_half;
  if (idx >= total_output) return;

  // --- Decompose idx into (sc, x, y, z, t_half) for parity-split layout ---
  int sc_idx = idx / vol_half;
  int site = idx - sc_idx * vol_half;
  int stride_YZT_half = Y * Z * Lt_half;
  int stride_ZT_half = Z * Lt_half;
  int x = site / stride_YZT_half;
  int rem = site - x * stride_YZT_half;
  int y = rem / stride_ZT_half;
  rem -= y * stride_ZT_half;
  int z = rem / Lt_half;
  int t_half = rem - z * Lt_half;

  // --- Map odd-channel → full-site t: t_full = 2*t_half + (1 - eo) ---
  int eo = (x + y + z) & 1;        // spatial parity
  int t_full = 2 * t_half + (1 - eo);
  int vol_full = X * Y * Z * Lt_full;
  int stride_YZT_full = Y * Z * Lt_full;
  int stride_ZT_full = Z * Lt_full;
  int dest_idx = sc_idx * vol_full
               + x * stride_YZT_full
               + y * stride_ZT_full
               + z * Lt_full
               + t_full;

  LatticeComplex<T> *d = static_cast<LatticeComplex<T>*>(full_out);
  LatticeComplex<T> *s = static_cast<LatticeComplex<T>*>(odd_in);
  d[dest_idx] = s[idx];
}

template <typename T>
__global__ void multigrid_even_to_full(void *full_out, void *even_in,
                                       int sc, int X, int Y, int Z, int Lt_full) {
  // Even channel → full-site.  Same checkerboard convention as the odd kernel:
  //   even parity (p=0): t_full = 2*t_half + eo,  eo = (x+y+z)%2.
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int Lt_half = Lt_full / 2;
  int vol_half = X * Y * Z * Lt_half;
  int total_output = sc * vol_half;
  if (idx >= total_output) return;

  int sc_idx = idx / vol_half;
  int site = idx - sc_idx * vol_half;
  int stride_YZT_half = Y * Z * Lt_half;
  int stride_ZT_half = Z * Lt_half;
  int x = site / stride_YZT_half;
  int rem = site - x * stride_YZT_half;
  int y = rem / stride_ZT_half;
  rem -= y * stride_ZT_half;
  int z = rem / Lt_half;
  int t_half = rem - z * Lt_half;

  int eo = (x + y + z) & 1;
  int t_full = 2 * t_half + eo;
  int vol_full = X * Y * Z * Lt_full;
  int stride_YZT_full = Y * Z * Lt_full;
  int stride_ZT_full = Z * Lt_full;
  int dest_idx = sc_idx * vol_full
               + x * stride_YZT_full
               + y * stride_ZT_full
               + z * Lt_full
               + t_full;

  LatticeComplex<T> *d = static_cast<LatticeComplex<T>*>(full_out);
  LatticeComplex<T> *s = static_cast<LatticeComplex<T>*>(even_in);
  d[dest_idx] = s[idx];
}

template <typename T>
__global__ void multigrid_full_to_even(void *even_out, void *full_in,
                                       int sc, int X, int Y, int Z, int Lt_full) {
  // Full-site even-parity site → even channel.
  // even channel: t_full = 2*t_half + eo  ⇒  t_half = (t_full - eo)/2.
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int Lt_half = Lt_full / 2;
  int vol_half = X * Y * Z * Lt_half;
  int total_output = sc * vol_half;
  if (idx >= total_output) return;

  int sc_idx = idx / vol_half;
  int site = idx - sc_idx * vol_half;
  int stride_YZT_half = Y * Z * Lt_half;
  int stride_ZT_half = Z * Lt_half;
  int x = site / stride_YZT_half;
  int rem = site - x * stride_YZT_half;
  int y = rem / stride_ZT_half;
  rem -= y * stride_ZT_half;
  int z = rem / Lt_half;
  int t_half = rem - z * Lt_half;

  int eo = (x + y + z) & 1;
  int t_full = 2 * t_half + eo;
  int vol_full = X * Y * Z * Lt_full;
  int stride_YZT_full = Y * Z * Lt_full;
  int stride_ZT_full = Z * Lt_full;
  int src_idx = sc_idx * vol_full
              + x * stride_YZT_full
              + y * stride_ZT_full
              + z * Lt_full
              + t_full;

  LatticeComplex<T> *d = static_cast<LatticeComplex<T>*>(even_out);
  LatticeComplex<T> *s = static_cast<LatticeComplex<T>*>(full_in);
  d[idx] = s[src_idx];
}

template <typename T>
__global__ void multigrid_full_to_odd(void *odd_out, void *full_in,
                                       int sc, int X, int Y, int Z, int Lt_full) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int Lt_half = Lt_full / 2;
  int vol_half = X * Y * Z * Lt_half;
  int total_output = sc * vol_half;
  if (idx >= total_output) return;

  // --- Decompose idx into (sc, x, y, z, t_half) for parity-split layout ---
  int sc_idx = idx / vol_half;
  int site = idx - sc_idx * vol_half;
  int stride_YZT_half = Y * Z * Lt_half;
  int stride_ZT_half = Z * Lt_half;
  int x = site / stride_YZT_half;
  int rem = site - x * stride_YZT_half;
  int y = rem / stride_ZT_half;
  rem -= y * stride_ZT_half;
  int z = rem / Lt_half;
  int t_half = rem - z * Lt_half;

  // --- Map full-site odd-parity site → odd-channel t_half ---
  // odd channel: t_full = 2*t_half + (1-eo)  ⇒  t_half = (t_full + eo - 1)/2
  int eo = (x + y + z) & 1;        // spatial parity
  int t_full = 2 * t_half + (1 - eo);
  int vol_full = X * Y * Z * Lt_full;
  int stride_YZT_full = Y * Z * Lt_full;
  int stride_ZT_full = Z * Lt_full;
  int src_idx = sc_idx * vol_full
              + x * stride_YZT_full
              + y * stride_ZT_full
              + z * Lt_full
              + t_full;

  LatticeComplex<T> *d = static_cast<LatticeComplex<T>*>(odd_out);
  LatticeComplex<T> *s = static_cast<LatticeComplex<T>*>(full_in);
  d[idx] = s[src_idx];
}
// Template instantiations for coarse communication and verification kernels.
template __global__ void multigrid_coarse_pack_halo<float>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int);
template __global__ void multigrid_coarse_pack_halo<double>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int);
template __global__ void multigrid_coarse_unpack_halo<float>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int);
template __global__ void multigrid_coarse_unpack_halo<double>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int);
template __global__ void multigrid_coarse_pack_axis_halo<float>(
    void*, const void*, int, int, int, int, int, int);
template __global__ void multigrid_coarse_pack_axis_halo<double>(
    void*, const void*, int, int, int, int, int, int);
template __global__ void multigrid_coarse_unpack_axis_halo<float>(
    void*, const void*, int, int, int, int, int, int);
template __global__ void multigrid_coarse_unpack_axis_halo<double>(
    void*, const void*, int, int, int, int, int, int);
template __global__ void multigrid_coarse_dslash_wide_halo_region<float>(
    void*, void*, void*, void*, void*, void*, int, int, int, int, int, int,
    int, int, int, int);
template __global__ void multigrid_coarse_dslash_wide_halo_region<double>(
    void*, void*, void*, void*, void*, void*, int, int, int, int, int, int,
    int, int, int, int);
template __global__ void multigrid_coarse_dslash_wide_halo_region_split<float>(
    void*, void*, void*, void*, void*, void*, int, int, int, int, int, int,
    int, int, int, int, bool);
template __global__ void multigrid_coarse_dslash_wide_halo_region_split<double>(
    void*, void*, void*, void*, void*, void*, int, int, int, int, int, int,
    int, int, int, int, bool);
template __global__ void multigrid_fill_test_vector<float>(
    void*, int, unsigned long);
template __global__ void multigrid_fill_test_vector<double>(
    void*, int, unsigned long);
template __global__ void multigrid_vector_subtract<float>(
    void*, const void*, const void*, int);
template __global__ void multigrid_vector_subtract<double>(
    void*, const void*, const void*, int);
template __global__ void multigrid_difference<float>(
    void*, const void*, const void*, int);
template __global__ void multigrid_difference<double>(
    void*, const void*, const void*, int);
template __global__ void multigrid_extract_null_vector<float>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int, int);
template __global__ void multigrid_extract_null_vector<double>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int, int);

// Template instantiations for conversion kernels
template __global__ void multigrid_odd_to_full<float>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_odd_to_full<double>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_even_to_full<float>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_even_to_full<double>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_full_to_odd<float>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_full_to_odd<double>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_full_to_even<float>(
    void*, void*, int, int, int, int, int);
template __global__ void multigrid_full_to_even<double>(
    void*, void*, int, int, int, int, int);
#if defined(QCU_HAVE_NVSHMEM)
template __global__ void multigrid_nvshmem_put_halo<float>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int, int,
    int, int, int, int, int);
template __global__ void multigrid_nvshmem_put_halo<double>(
    void*, const void*, int, int, int, int, int, int, int, int, int, int, int,
    int, int, int, int, int);
#endif

template <typename T>
int launch_multigrid_local_orthogonalize_cgs2(
    void *flat_in, void *blocked_out, int E, int e, int Xf, int Yf, int Zf,
    int Tf, int Xc, int Yc, int Zc, int Tc) {
  if (flat_in == nullptr || blocked_out == nullptr || E <= 0 || e <= 0 ||
      Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 || Xc <= 0 || Yc <= 0 ||
      Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc) {
    return 1;
  }
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int local_dim = e * bx * by * bz * bt;
  if (E > local_dim) return 3;
  const size_t shared_bytes =
      static_cast<size_t>(local_dim) * sizeof(LatticeComplex<T>);
  int device = 0;
  cudaGetDevice(&device);
  cudaDeviceProp properties{};
  cudaGetDeviceProperties(&properties, device);
  if (shared_bytes > properties.sharedMemPerBlock) return 4;
  int threads = 32;
  while (threads < local_dim && threads < 256) threads <<= 1;

  int *device_status = nullptr;
  if (cudaMalloc(&device_status, sizeof(int)) != cudaSuccess) return 2;
  if (cudaMemset(device_status, 0, sizeof(int)) != cudaSuccess) {
    cudaFree(device_status);
    return 2;
  }
  const int coarse_volume = Xc * Yc * Zc * Tc;
  multigrid_local_orthogonalize_cgs2<T>
      <<<coarse_volume, threads, shared_bytes>>>(
          flat_in, blocked_out, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
          device_status);
  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess) {
    cudaFree(device_status);
    return 2;
  }
  int status = 0;
  if (cudaMemcpy(&status, device_status, sizeof(int), cudaMemcpyDeviceToHost) !=
      cudaSuccess) {
    status = 2;
  }
  cudaFree(device_status);
  return status;
}

// Expand one blocked null-vector column back to the flat fine-odd layout.
// multigrid_extract_null_vector is the exact inverse of the coordinate map used
// by multigrid_local_orthogonalize_cgs2, so a blocked orthonormalization can be
// followed by another inverse-iteration round without changing the basis.
// Apply gamma5 on an odd-site vector.  The DeGrand-Rossi basis has
// gamma5 = diag(+1,+1,-1,-1) on spin, so the flattened [spin,colour] index
// pattern is six + components followed by six - components.
template <typename T>
__global__ void multigrid_gamma5_flip(void *vec, int n) {
  // n is the number of LatticeComplex elements (sites x _LAT_SC_).
  LatticeComplex<T> *v = static_cast<LatticeComplex<T> *>(vec);
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if ((idx % _LAT_SC_) >= 6) {
    v[idx]._data.x = -v[idx]._data.x;
    v[idx]._data.y = -v[idx]._data.y;
  }
}

template <typename T>
int launch_multigrid_gamma5_flip(void *vec, int n, cudaStream_t stream) {
  if (vec == nullptr || n <= 0) return 1;
  const int threads = 256;
  multigrid_gamma5_flip<T>
      <<<(n + threads - 1) / threads, threads, 0, stream>>>(vec, n);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

template <typename T>
int launch_multigrid_extract_null_vector(
    void *flat_out, const void *blocked_in, int vector_index, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    cudaStream_t stream) {
  if (flat_out == nullptr || blocked_in == nullptr || E <= 0 || e <= 0 ||
      Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 || Xc <= 0 || Yc <= 0 ||
      Zc <= 0 || Tc <= 0 || vector_index < 0 || vector_index >= E) {
    return 1;
  }
  const int total = e * Xf * Yf * Zf * Tf;
  const int threads = 256;
  multigrid_extract_null_vector<T>
      <<<(total + threads - 1) / threads, threads, 0, stream>>>(
          flat_out, blocked_in, vector_index, E, e, Xf, Yf, Zf, Tf, Xc, Yc,
          Zc, Tc);
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

// Native <-> plain permutation for the A transfer basis.
//
// The native field is [slot][e][X][Y][Z][T/2] with physical time
// t' = 2*t + (eo ^ slot).  The null-vector ortho/extract kernels index the
// flat buffer as plain [e][X][Y][Z][T]; storing the basis in the plain layout
// makes those kernels correct and keeps P a physical-time field.  The solver
// still consumes/produces native vectors, so every solve is bracketed by a
// permutation pair.
template <typename T>
__global__ void multigrid_plain_to_native(const void *plain, void *native,
                                          int e, int Xf, int Yf, int Zf,
                                          int Tf) {
  const int half_t = Tf / 2;
  const int64_t sites32 =
      static_cast<int64_t>(Xf) * Yf * Zf * half_t;
  const int64_t total = static_cast<int64_t>(Xf) * Yf * Zf * Tf * e;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (idx >= total) return;
  const int comp = static_cast<int>(idx % e);
  const int64_t p = idx / e;
  const int t = static_cast<int>(p % Tf);
  int64_t rest = p / Tf;
  const int z = static_cast<int>(rest % Zf);
  rest /= Zf;
  const int y = static_cast<int>(rest % Yf);
  const int x = static_cast<int>(rest / Yf);
  const int eo = (x + y + z) & 1;
  const int slot = eo ^ (t & 1);
  const int tc = t / 2;
  const int64_t site32 =
      ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * half_t + tc;
  const int64_t src =
      static_cast<int64_t>(comp) *
          static_cast<int64_t>(Xf) * Yf * Zf * Tf +
      ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * Tf + t;
  const int64_t dst = (static_cast<int64_t>(slot) * e + comp) * sites32 +
                      site32;
  static_cast<LatticeComplex<T> *>(native)[dst] =
      static_cast<const LatticeComplex<T> *>(plain)[src];
}

template <typename T>
__global__ void multigrid_native_to_plain(const void *native, void *plain,
                                          int e, int Xf, int Yf, int Zf,
                                          int Tf) {
  const int half_t = Tf / 2;
  const int64_t sites32 =
      static_cast<int64_t>(Xf) * Yf * Zf * half_t;
  const int64_t total = static_cast<int64_t>(Xf) * Yf * Zf * Tf * e;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (idx >= total) return;
  const int comp = static_cast<int>(idx % e);
  const int64_t p = idx / e;
  const int t = static_cast<int>(p % Tf);
  int64_t rest = p / Tf;
  const int z = static_cast<int>(rest % Zf);
  rest /= Zf;
  const int y = static_cast<int>(rest % Yf);
  const int x = static_cast<int>(rest / Yf);
  const int eo = (x + y + z) & 1;
  const int slot = eo ^ (t & 1);
  const int tc = t / 2;
  const int64_t site32 =
      ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * half_t + tc;
  const int64_t src = (static_cast<int64_t>(slot) * e + comp) * sites32 +
                      site32;
  const int64_t dst =
      static_cast<int64_t>(comp) *
          static_cast<int64_t>(Xf) * Yf * Zf * Tf +
      ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * Tf + t;
  static_cast<LatticeComplex<T> *>(plain)[dst] =
      static_cast<const LatticeComplex<T> *>(native)[src];
}

// ALGORITHM-NOTE (null-vector builder, 2026-12-18):
// Default `block-subspace/1` algorithm (aligned with KUPL and native cache
// identity `nv_builder`):
//   1. Start from E random columns (seeded RNG; deterministic per build for a
//      fixed seed) on the compact odd-Schur space;
//   2. For each of `nv_iters` rounds: solve S x = v per column to relative
//      tolerance `nv_tol` (inner Clover BiCGStab on the same gauge/Clover;
//      `a_basis` env expands to the A transfer full-site lattice with the
//      plain-time permutation);
//   3. Orthonormalize all E columns per coarse block with two-pass MGS (CGS2),
//      then wrap the final round into the blocked layout
//      `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]` (shape alias of plain layout);
//   4. `nv_iters=0` skips inverse iteration and just orthonormalizes random
//      columns.
// The builder only receives A_ee^{-1} and raw A_oo; `clover_odd_inv` is an
// alias of `clover_ee_inv` in this path.  Therefore it forces
// `PYQCU_CLOVER_BISTABCG_SYMMETRIC=0/EVEN=0` around inner solves and restores
// environment/atol/init-guess afterwards; consuming the alias as A_oo^{-1}
// silently corrupted the coarse basis (2026-12-17 severe measurement error,
// FGMRES-GATE disabled preconditioner, ~1900 iterations).  Do not remove those
// setenv/restore pairs; `PYQCU_BISTABCG_ODD_ONLY=1` is also set for non-A
// bases to skip unused even-half reconstruction.  The returned status codes
// are fail-closed (1 invalid args, 2+ CUDA/MPI/build failure).
template <typename T>
int launch_multigrid_build_null_vectors(
    void *blocked_out, long long gauge_ptr, long long clover_even_ptr,
    long long clover_odd_ptr, long long clover_even_inv_ptr,
    long long clover_odd_inv_ptr, long long set_ptrs_ptr,
    long long params_ptr, int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int nv_iters, unsigned long long seed,
    double nv_tol) {
  if (blocked_out == nullptr || gauge_ptr == 0 || clover_even_ptr == 0 ||
      clover_odd_ptr == 0 || clover_even_inv_ptr == 0 ||
      clover_odd_inv_ptr == 0 || set_ptrs_ptr == 0 || params_ptr == 0 ||
      E <= 0 || e != _LAT_SC_ || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
      Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc ||
      Zf % Zc || Tf % Tc || nv_iters < 0 || !(nv_tol > 0.0) ||
      !std::isfinite(nv_tol)) {
    return 1;
  }
  auto *params = reinterpret_cast<int *>(params_ptr);
  auto *set_ptrs = reinterpret_cast<long long *>(set_ptrs_ptr);
  auto *set = reinterpret_cast<LatticeSet<T> *>(set_ptrs[params[_SET_INDEX_]]);
  if (set == nullptr || set->host_params[_LAT_X_] != Xf ||
      set->host_params[_LAT_Y_] != Yf || set->host_params[_LAT_Z_] != Zf ||
      set->host_params[_LAT_T_] != Tf) {
    return 1;
  }
  const int count = set->lat_4dim_SC;
  const size_t parity_bytes =
      static_cast<size_t>(count) * sizeof(LatticeComplex<T>);
  // PYQCU_MG_NULL_A: the null vectors live on the FULL lattice (both
  // parities, uncompressed time).  One column is then 2*lat_4dim_SC elements
  // and the inverse iteration solves A x = v on the full-site vector.
  const bool a_basis = std::getenv("PYQCU_MG_NULL_A") != nullptr;
  const int Tfull = a_basis ? 2 * Tf : Tf;
  const size_t bytes = a_basis ? 2 * parity_bytes : parity_bytes;
  const size_t full_bytes = 2 * parity_bytes;
  // PYQCU_MG_NULL_A_PROBE: after the last inverse-iteration solve of each
  // column, report |b|/|x|.  The solve is A x = b, so |b|/|x| is
  // ||A v||/||v|| for the normalized v = x/|x| up to the solver tolerance.
  // Host buffer: one B column plus one X column (full-site vectors).
  const bool a_probe =
      a_basis && std::getenv("PYQCU_MG_NULL_A_PROBE") != nullptr;
  std::vector<unsigned char> a_probe_host;
  if (a_probe) a_probe_host.resize(2 * full_bytes);
  const bool progress = std::getenv("PYQCU_MG_BUILD_PROGRESS") != nullptr;
  const auto progress_start = std::chrono::steady_clock::now();
  void *flat = nullptr;
  void *blocked_tmp = nullptr;
  void *work = nullptr;
  void *full_rhs = nullptr;
  void *full_solution = nullptr;
  void *cached_x0 = nullptr;
  const bool singular_basis =
      std::getenv("PYQCU_MG_NV_SINGULAR") != nullptr &&
      std::atoi(std::getenv("PYQCU_MG_NV_SINGULAR")) != 0;
  // Reset the optional operator/warm-start cache used by the column solves
  // below (the operator and cached warm start are constant within one build).
  LatticeCloverBistabCg<T>::clear_operator_cache();
  if (a_basis && singular_basis) return 1;
  const T saved_atol = set->host_argv[_ATOL_];
  const int saved_guess = set->host_params[_MG_USE_INIT_GUESS_];
  const char *saved_odd_only = std::getenv("PYQCU_BISTABCG_ODD_ONLY");
  const std::string saved_odd_only_value =
      saved_odd_only != nullptr ? saved_odd_only : "";
  const char *saved_symmetric = std::getenv("PYQCU_CLOVER_BISTABCG_SYMMETRIC");
  const std::string saved_symmetric_value =
      saved_symmetric != nullptr ? saved_symmetric : "";
  const char *saved_even = std::getenv("PYQCU_CLOVER_BISTABCG_EVEN");
  const std::string saved_even_value =
      saved_even != nullptr ? saved_even : "";
  // The non-A null-vector inner solves pass an odd-only RHS (even half zero):
  // let the solver skip the unused even-half setup and reconstruction passes.
  if (!a_basis) setenv("PYQCU_BISTABCG_ODD_ONLY", "1", 1);
  // 2026-12-17 severe measurement error: the null builder supplies only
  // A_ee^{-1} and the raw A_oo (clover_odd_inv is an alias of clover_ee_inv
  // in the CUDA builder to save memory).  The QUDA-aligned symmetric
  // preconditioner (default since 92b889cb) consumed the aliased buffer as
  // A_oo^{-1}, silently solving the wrong system and producing a garbage
  // coarse basis: in-run MG collapsed to a smoothing-only preconditioner,
  // FGMRES-GATE disabled it (window factor ~0.90) and the solve needed
  // ~1900 FGMRES iterations / 9.3 s instead of ~50 / 1.9 s.  Force the
  // unconditional odd-Schur operator for every inner solve; it uses exactly
  // the two matrices the builder guarantees.  Restore the environment in
  // restore_solver_controls().
  setenv("PYQCU_CLOVER_BISTABCG_SYMMETRIC", "0", 1);
  setenv("PYQCU_CLOVER_BISTABCG_EVEN", "0", 1);
  const auto restore_solver_controls = [&]() {
    set->host_argv[_ATOL_] = saved_atol;
    set->host_params[_MG_USE_INIT_GUESS_] = saved_guess;
    if (!a_basis) {
      if (saved_odd_only != nullptr)
        setenv("PYQCU_BISTABCG_ODD_ONLY", saved_odd_only_value.c_str(), 1);
      else
        unsetenv("PYQCU_BISTABCG_ODD_ONLY");
    }
    if (saved_symmetric != nullptr)
      setenv("PYQCU_CLOVER_BISTABCG_SYMMETRIC",
             saved_symmetric_value.c_str(), 1);
    else
      unsetenv("PYQCU_CLOVER_BISTABCG_SYMMETRIC");
    if (saved_even != nullptr)
      setenv("PYQCU_CLOVER_BISTABCG_EVEN", saved_even_value.c_str(), 1);
    else
      unsetenv("PYQCU_CLOVER_BISTABCG_EVEN");
  };
  const auto release_buffers = [&]() noexcept {
    if (cached_x0 != nullptr) cudaFreeAsync(cached_x0, set->stream);
    if (full_solution != nullptr) cudaFreeAsync(full_solution, set->stream);
    if (full_rhs != nullptr) cudaFreeAsync(full_rhs, set->stream);
    if (blocked_tmp != nullptr) cudaFreeAsync(blocked_tmp, set->stream);
    if (work != nullptr) cudaFreeAsync(work, set->stream);
    if (flat != nullptr) cudaFreeAsync(flat, set->stream);
  };
  int status = 2;
  try {
    checkCudaErrors(cudaMallocAsync(&flat, static_cast<size_t>(E) * bytes,
                                    set->stream));
    // The intermediate ortho destination is only consumed by the
    // extract-between-rounds path; a single-round build writes the final ortho
    // straight into the caller's buffer.  Skipping the temporary halves the
    // builder's peak for the full-site (A) basis, where one column is
    // 2*lat_4dim_SC elements (OOM at E=16, L24, c128).
    if (nv_iters > 1) {
      checkCudaErrors(cudaMallocAsync(&blocked_tmp,
                                      static_cast<size_t>(E) * bytes,
                                      set->stream));
    }
    checkCudaErrors(cudaMallocAsync(&full_rhs, full_bytes, set->stream));
    checkCudaErrors(cudaMallocAsync(&full_solution, full_bytes, set->stream));
    const bool use_cached_x0 = !a_basis;
    if (use_cached_x0) {
      // The inner BiCGStab solver initialises x_o with give_random_vals(seed
      // 23333) on every solve; the values are identical across all solves of
      // this builder.  Generate the field once and reuse it through the
      // solver's init-guess path (bitwise identical x0, no repeated curand).
      const size_t x0_elems = static_cast<size_t>(set->gridDim.x) *
                              set->blockDim.x * _LAT_SC_;
      checkCudaErrors(cudaMallocAsync(
          &cached_x0, x0_elems * sizeof(LatticeComplex<T>), set->stream));
      give_random_vals<T><<<set->gridDim, set->blockDim, 0, set->stream>>>(
          cached_x0, 23333);
      checkCudaErrors(cudaGetLastError());
      checkCudaErrors(cudaStreamSynchronize(set->stream));
    }
    // MG-setup optimization (2026-12-12): the inner S^-1 solves historically
    // shared the outer null-vector gate tolerance.  PYQCU_MG_NV_INNER_ATOL
    // separates them so the coarse space can be built with cheaper inner
    // solves while the gate stays strict (or vice versa).  Unset keeps the
    // historical coupling bit for bit.
    {
      const char *inner_atol_env = std::getenv("PYQCU_MG_NV_INNER_ATOL");
      set->host_argv[_ATOL_] = static_cast<T>(
          inner_atol_env != nullptr ? std::atof(inner_atol_env)
                                    : static_cast<double>(nv_tol));
    }
    set->host_params[_MG_USE_INIT_GUESS_] = use_cached_x0 ? 1 : 0;
    status = 0;
    // ---- Block subspace iteration on the odd Schur complement ----
    // Each round solves S x_i = v_i for all E columns and then re-orthonormal-
    // izes the set per aggregation block.  The single-pass builder used to
    // solve and normalize each column independently and orthonormalize only
    // once at the end; every column then collapsed onto the same lowest mode
    // and the orthonormalized tail became high-frequency noise (measured block
    // coherence of columns 3..11 ~ 0.007-0.02, i.e. the 1/N floor).  Repeating
    // "solve then orthogonalize" turns that into a proper subspace iteration:
    // the low-mode content is redistributed over the columns instead of being
    // lost, which is what a coarse basis needs.
    for (int column = 0; column < E && status == 0; ++column) {
      if (a_basis) {
        dim3 full_grid(2 * set->gridDim.x, set->gridDim.y, set->gridDim.z);
        give_random_vals<T><<<full_grid, set->blockDim, 0, set->stream>>>(
            reinterpret_cast<unsigned char *>(flat) +
                static_cast<size_t>(column) * bytes,
            static_cast<unsigned long>(seed + 10007ULL * column));
      } else {
        give_random_vals<T><<<set->gridDim, set->blockDim, 0, set->stream>>>(
            reinterpret_cast<unsigned char *>(flat) +
                static_cast<size_t>(column) * bytes,
            static_cast<unsigned long>(seed + 10007ULL * column));
      }
    }
    checkCudaErrors(cudaStreamSynchronize(set->stream));
    for (int round = 0; round < nv_iters && status == 0; ++round) {
      if (progress) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - progress_start).count();
        std::fprintf(stderr,
                     "PYQCU::CUDA::MG_SETUP: null round=%d/%d elapsed=%.3fs\n",
                     round + 1, nv_iters, elapsed);
        std::fflush(stderr);
      }
      for (int column = 0; column < E && status == 0; ++column) {
        unsigned char *column_ptr =
            static_cast<unsigned char *>(flat) +
            static_cast<size_t>(column) * bytes;
        // Real inverse iteration on the odd Schur complement: solve S x = v
        // and use x as the next vector.  The historical loop computed
        // v -= S^{-1}(S v), which is identically zero for an exact solve and
        // therefore only accumulated solver noise -- the coarse basis was
        // effectively random, so CUDA MG could not reduce the outer iteration
        // count.  This mirrors KUPL's legacy-residual/1 fix.
        //
        // PYQCU_MG_NV_SINGULAR selects inverse iteration on the NORMAL
        // operator instead: x <- (S S^dag)^{-1} x, implemented as
        //   y = gamma5 x;  z = S^{-1} y;  w = gamma5 z = (S^dag)^{-1} x;
        //   x = S^{-1} w.
        // The Schur complement is only gamma5-Hermitian (S^dag = g5 S g5), so
        // its eigenvectors are not orthogonal and the Galerkin operator built
        // from them is indefinite: the coarse correction then rotates instead
        // of reducing the fine residual (measured |r - P x_c|/|r| = 0.93-0.97
        // per V-cycle).  The low SINGULAR vectors make P^dag S P approximately
        // diag(sigma) > 0, which is what CGNR-based setups (QUDA) exploit.
        const int solves = singular_basis ? 2 : 1;
        for (int stage = 0; stage < solves && status == 0; ++stage) {
          if (singular_basis) {
            // x -> gamma5 x (stage 0);  z -> gamma5 z (stage 1).
            status = launch_multigrid_gamma5_flip<T>(
                column_ptr, count, set->stream);
            if (status != 0) break;
            checkCudaErrors(cudaStreamSynchronize(set->stream));
          }
          const bool probe_this = a_probe && round + 1 == nv_iters;
          const int64_t perm_total =
              static_cast<int64_t>(e) * Xf * Yf * Zf * Tfull;
          const int perm_blocks = static_cast<int>(
              (perm_total + 255) / 256);
          if (a_basis) {
            multigrid_plain_to_native<T><<<perm_blocks, 256, 0, set->stream>>>(
                column_ptr, full_rhs, e, Xf, Yf, Zf, Tfull);
            if (probe_this) {
              checkCudaErrors(cudaMemcpyAsync(
                  a_probe_host.data(), full_rhs, bytes,
                  cudaMemcpyDeviceToHost, set->stream));
            }
          } else {
            checkCudaErrors(cudaMemsetAsync(full_rhs, 0, full_bytes,
                                            set->stream));
            checkCudaErrors(cudaMemcpyAsync(
                static_cast<unsigned char *>(full_rhs) + bytes,
                column_ptr, bytes, cudaMemcpyDeviceToDevice, set->stream));
            checkCudaErrors(cudaMemcpyAsync(
                static_cast<unsigned char *>(full_solution) + bytes,
                cached_x0, bytes, cudaMemcpyDeviceToDevice, set->stream));
          }
          applyCloverBistabCgQcu(
              reinterpret_cast<long long>(full_solution),
              reinterpret_cast<long long>(full_rhs), gauge_ptr,
              clover_even_ptr, clover_odd_ptr, clover_even_inv_ptr,
              clover_odd_inv_ptr, set_ptrs_ptr, params_ptr);
          if (a_basis) {
            multigrid_native_to_plain<T><<<perm_blocks, 256, 0, set->stream>>>(
                full_solution, column_ptr, e, Xf, Yf, Zf, Tfull);
            if (probe_this) {
              checkCudaErrors(cudaMemcpyAsync(
                  a_probe_host.data() + bytes, full_solution, bytes,
                  cudaMemcpyDeviceToHost, set->stream));
              checkCudaErrors(cudaStreamSynchronize(set->stream));
              const size_t entries = bytes / sizeof(LatticeComplex<T>);
              const LatticeComplex<T> *pb =
                  reinterpret_cast<const LatticeComplex<T> *>(
                      a_probe_host.data());
              const LatticeComplex<T> *px =
                  reinterpret_cast<const LatticeComplex<T> *>(
                      a_probe_host.data() + bytes);
              double nb2 = 0.0;
              double nx2 = 0.0;
              for (size_t i = 0; i < entries; ++i) {
                nb2 += static_cast<double>(pb[i].norm2());
                nx2 += static_cast<double>(px[i].norm2());
              }
              const double ratio =
                  nx2 > 0.0 ? std::sqrt(nb2 / nx2) : 0.0;
              std::fprintf(stderr,
                           "PYQCU::CUDA::MG_SETUP: A-basis column=%d "
                           "|b|=%.6e |x|=%.6e ||A v||/||v||=%.6e\n",
                           column, std::sqrt(nb2), std::sqrt(nx2), ratio);
              std::fflush(stderr);
            }
          } else {
            checkCudaErrors(cudaMemcpyAsync(
                column_ptr,
                static_cast<unsigned char *>(full_solution) + bytes, bytes,
                cudaMemcpyDeviceToDevice, set->stream));
          }
          checkCudaErrors(cudaGetLastError());
        }
        if (std::getenv("PYQCU_MG_BUILD_PROGRESS") != nullptr) {
          checkCudaErrors(cudaStreamSynchronize(set->stream));
        }
      }
      if (status != 0) break;
      checkCudaErrors(cudaStreamSynchronize(set->stream));
      void *ortho_dest = (round + 1 < nv_iters) ? blocked_tmp : blocked_out;
      status = launch_multigrid_local_orthogonalize_cgs2<T>(
          flat, ortho_dest, E, e, Xf, Yf, Zf, Tfull, Xc, Yc, Zc, Tc);
      if (status != 0 || round + 1 >= nv_iters) break;
      for (int column = 0; column < E && status == 0; ++column) {
        status = launch_multigrid_extract_null_vector<T>(
            static_cast<unsigned char *>(flat) +
                static_cast<size_t>(column) * bytes,
            blocked_tmp, column, E, e, Xf, Yf, Zf, Tfull, Xc, Yc, Zc, Tc,
            set->stream);
      }
      checkCudaErrors(cudaStreamSynchronize(set->stream));
    }
    if (status == 0 && nv_iters == 0) {
      // Preserve the legacy random-basis fallback for an explicit zero round
      // count; the Schur contraction above should normally be positive.
      status = launch_multigrid_local_orthogonalize_cgs2<T>(
          flat, blocked_out, E, e, Xf, Yf, Zf, Tfull, Xc, Yc, Zc, Tc);
    }
  } catch (...) {
    status = 2;
  }
  restore_solver_controls();
  release_buffers();
  return status;
}

// Exact Galerkin assembly of the Schur-complement coarse operator
// (PYQCU_MG_QUDA_SETUP=1).  See include/multigrid_quda_setup.h for the
// derivation; the tagged ensemble costs 33 * E global S applications and is
// independent of the coarse volume.
//
// The current C++ reduction (multigrid_patch_restrict_stencil) restricts the
// applied field over the *target* block of each shift; on 4^4 that is 0.478
// away from P^dag S P, while restricting over the centre block is exact.  The
// four probes in data/tmp/legacy_scheme_probe.py:
//   legacy target-block reduction   4.78e-1
//   exact centre-block reduction    4.4e-16
//   tagged multiplex (this file)    1.7e-15
//   wide-layout direction encoding  1.7e-15
namespace {

constexpr int kQudaSetupRuns = 33;
constexpr int kQudaSetupShifts[33][4] = {
    {0, 0, 0, 0}, {1, 0, 0, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0, -1, 0, 0},
    {0, 0, 1, 0}, {0, 0, -1, 0}, {0, 0, 0, 1}, {0, 0, 0, -1},
    {1, 1, 0, 0}, {-1, -1, 0, 0}, {1, -1, 0, 0}, {-1, 1, 0, 0},
    {1, 0, 1, 0}, {-1, 0, -1, 0}, {1, 0, -1, 0}, {-1, 0, 1, 0},
    {1, 0, 0, 1}, {-1, 0, 0, -1}, {1, 0, 0, -1}, {-1, 0, 0, 1},
    {0, 1, 1, 0}, {0, -1, -1, 0}, {0, 1, -1, 0}, {0, -1, 1, 0},
    {0, 1, 0, 1}, {0, -1, 0, -1}, {0, 1, 0, -1}, {0, -1, 0, 1},
    {0, 0, 1, 1}, {0, 0, -1, -1}, {0, 0, 1, -1}, {0, 0, -1, 1}};
constexpr int kQudaSetupPairD1[6] = {0, 0, 0, 1, 1, 2};
constexpr int kQudaSetupPairD2[6] = {1, 2, 3, 2, 3, 3};

// Cholesky of a small Hermitian positive-definite matrix (row-major, lower
// triangle stored on exit).  Returns false on a non-positive pivot.
inline bool quda_setup_cholesky(std::complex<double> *a, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      std::complex<double> sum = a[i * n + j];
      for (int k = 0; k < j; ++k) {
        sum -= a[i * n + k] * std::conj(a[j * n + k]);
      }
      if (i == j) {
        if (sum.real() <= 0.0 || !std::isfinite(sum.real())) return false;
        a[i * n + i] = std::sqrt(sum.real());
      } else {
        a[i * n + j] = sum / a[j * n + j];
      }
    }
  }
  return true;
}

inline void quda_setup_cholesky_solve(const std::complex<double> *l, int n,
                                      std::complex<double> *x) {
  for (int i = 0; i < n; ++i) {
    std::complex<double> sum = x[i];
    for (int k = 0; k < i; ++k) sum -= l[i * n + k] * x[k];
    x[i] = sum / l[i * n + i];
  }
  for (int i = n - 1; i >= 0; --i) {
    std::complex<double> sum = x[i];
    for (int k = i + 1; k < n; ++k) sum -= std::conj(l[k * n + i]) * x[k];
    x[i] = sum / l[i * n + i];
  }
}

} // namespace


template <typename T, int Tile, int Chunk, bool FromProbe>
static void launch_fused_contract_subtract(
    void *q_out, const void *schur_batch, const void *src_batch,
    const void *clover_odd, const void *null_vectors, T kappa2, int E, int e,
    int runs, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity, int probe, const void *probe_source, const void *run_tags,
    int shared_bytes, int64_t coarse_volume, int threads,
    cudaStream_t stream) {
  static int capacity = 0;
  if (shared_bytes > capacity) {
    checkCudaErrors(cudaFuncSetAttribute(
        multigrid_quda_center_contract_runs_subtract<T, Tile, Chunk,
                                                    FromProbe>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    capacity = shared_bytes;
  }
  multigrid_quda_center_contract_runs_subtract<T, Tile, Chunk, FromProbe>
      <<<static_cast<unsigned int>(coarse_volume), threads, shared_bytes,
         stream>>>(q_out, schur_batch, src_batch, clover_odd, null_vectors,
                   kappa2, E, e, runs, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                   parity, probe, probe_source, run_tags);
}

// ALGORITHM-NOTE (tagged 33-run Galerkin setup, 2026-12-18):
// Implements the exact Galerkin assembly described in
// multigrid_quda_setup.h: for each probe j and run r, fill source
// tag_r(block)*V_j, apply the fine Schur operator (batched window kernels
// assembled in this function), contract the result with V_i per centre block
// (fused center_contract_runs_subtract), demux the 33 coarse shifts on host
// (host Cholesky fit, or opt-in device demux in multigrid_quda_demux.h via
// `PYQCU_MG_DEMUX_GPU`) and write `sit/hop_nn/hop_diag`.  Number of global
// S applications is RUNS*E,
// independent of coarse volume (tags are per coarse block).  When a coarse
// axis has extent 2 both shift signs hit the same block; coefficients are
// split/halved so the wide stencil sums back to Y_b.  `PYQCU_MG_QUDA_SETUP`
// selects this path from `launch_multigrid_build_stencil_local`.
template <typename T>
int launch_multigrid_quda_setup(
    void *sitting, void *hop_nn, void *hop_diag, long long null_vectors_ptr,
    long long null_vectors_left_ptr, long long gauge_ptr,
    long long clover_even_ptr, long long clover_odd_ptr,
    long long clover_even_inv_ptr, long long clover_odd_inv_ptr,
    long long set_ptrs_ptr, long long params_ptr, int E, int e, int Xf,
    int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int batch_size) {
  auto *params = reinterpret_cast<int *>(params_ptr);
  auto *set_ptrs = reinterpret_cast<long long *>(set_ptrs_ptr);
  auto *set = reinterpret_cast<LatticeSet<T> *>(set_ptrs[params[_SET_INDEX_]]);
  // PYQCU_MG_NULL_A: the A transfer basis lives on the full physical lattice,
  // so Tf is the full time extent while the set stores the t-compressed value.
  const bool a_basis = std::getenv("PYQCU_MG_NULL_A") != nullptr;
  if (set == nullptr || E <= 0 || e != _LAT_SC_ || sitting == nullptr ||
      hop_nn == nullptr || hop_diag == nullptr || null_vectors_ptr == 0 ||
      gauge_ptr == 0 || clover_odd_ptr == 0 || clover_even_ptr == 0 ||
      clover_even_inv_ptr == 0 || clover_odd_inv_ptr == 0 ||
      set_ptrs_ptr == 0 || params_ptr == 0 || Xf <= 0 || Yf <= 0 || Zf <= 0 ||
      Tf <= 0 || Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 || Xf % Xc ||
      Yf % Yc || Zf % Zc || Tf % Tc) {
    return 1;
  }
  const int expected_t = a_basis ? 2 * set->host_params[_LAT_T_]
                                 : set->host_params[_LAT_T_];
  if (set->host_params[_GRID_X_] != 1 || set->host_params[_GRID_Y_] != 1 ||
      set->host_params[_GRID_Z_] != 1 || set->host_params[_GRID_T_] != 1 ||
      set->host_params[_LAT_X_] != Xf || set->host_params[_LAT_Y_] != Yf ||
      set->host_params[_LAT_Z_] != Zf || Tf != expected_t) {
    return 6;
  }
  // The 33-shift stencil can only represent every two-hop path when a single
  // fine step changes the coarse block index by at most one, i.e. block
  // extent >= 2 on every axis.
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  if (bx < 2 || by < 2 || bz < 2 || bt < 2) return 7;

  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t parity_field = static_cast<int64_t>(e) * sites;
  // The S pipeline scatters each parity's compact vector into its own
  // full-site slot (2*e*sites).  The A-basis buffers hold the native folded
  // field instead: two slots of e*sites/2, i.e. e*sites in total.
  const int64_t field = a_basis ? parity_field : 2 * parity_field;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t q_entries =
      static_cast<int64_t>(kQudaSetupRuns) * E * E * coarse_volume;

  void *src = nullptr;
  void *even_dslash = nullptr;
  void *even_inverse = nullptr;
  void *schur = nullptr;
  // One filled field per tagged run of the current group: the batched
  // subtract stages the Clover once per site for the whole group, so the
  // per-run filled fields must stay alive until the group's dslash2s are
  // done (2026-12-13).
  void *src_batch = nullptr;
  void *null_aos = nullptr;
  void *clover_aos = nullptr;
  void *tags_dev = nullptr;
  void *q_dev = nullptr;
  int *device_centers = nullptr;
  int *device_coarse_params = nullptr;
  int *device_params_other = nullptr;
  int *device_params_target = nullptr;
  // PYQCU_MG_SETUP_SYNC_ALLOC: allocate/free the tagged-setup buffers with
  // the synchronous API.  The async pool is stream-ordered on CUDA, but the
  // DTK runtime has known ordering gaps (see the pageable-H2D note below);
  // a nondeterministic rank-dependent stencil magnitude (L32 c128, 2026-12-13)
  // is consistent with a pool block being reused while a setup kernel still
  // writes it.  Synchronous allocation removes that possibility at the cost
  // of one device sync per buffer.
  const bool sync_alloc = std::getenv("PYQCU_MG_SETUP_SYNC_ALLOC") != nullptr;
  const auto release = [&]() noexcept {
    if (sync_alloc) cudaDeviceSynchronize();
    const auto drop = [&](void *ptr) {
      if (ptr == nullptr) return;
      if (sync_alloc) cudaFree(ptr);
      else cudaFreeAsync(ptr, set->stream);
    };
    drop(src);
    drop(even_dslash);
    drop(even_inverse);
    drop(schur);
    drop(src_batch);
    drop(null_aos);
    drop(clover_aos);
    drop(tags_dev);
    drop(q_dev);
    drop(device_centers);
    drop(device_coarse_params);
    drop(device_params_other);
    drop(device_params_target);
  };
  int status = 2;
  const auto alloc = [&](void **ptr, size_t bytes) {
    if (sync_alloc)
      checkCudaErrors(cudaMalloc(ptr, bytes));
    else
      checkCudaErrors(cudaMallocAsync(ptr, bytes, set->stream));
  };
  try {
    alloc(&src, field * sizeof(LatticeComplex<T>));
    alloc(&even_dslash, field * sizeof(LatticeComplex<T>));
    alloc(&even_inverse, field * sizeof(LatticeComplex<T>));
    alloc(&schur, field * sizeof(LatticeComplex<T>));
    alloc(&tags_dev, static_cast<size_t>(kQudaSetupRuns) * coarse_volume *
                         sizeof(LatticeComplex<T>));
    alloc(&q_dev, static_cast<size_t>(q_entries) * sizeof(LatticeComplex<T>));
    alloc(reinterpret_cast<void **>(&device_centers), 4 * sizeof(int));
    alloc(reinterpret_cast<void **>(&device_coarse_params), 8 * sizeof(int));
    alloc(reinterpret_cast<void **>(&device_params_other),
          _HOP_PARAMS_SIZE_ * sizeof(int));
    alloc(reinterpret_cast<void **>(&device_params_target),
          _HOP_PARAMS_SIZE_ * sizeof(int));
    if (std::getenv("PYQCU_MG_SETUP_ZERO_BUFFERS") != nullptr) {
      // Uninitialized-read probe: a rank-dependent 10-100x stencil magnitude
      // whose value changes between processes is the signature of a buffer
      // being read before it is written.  Zeroing the work buffers makes the
      // build deterministic if (and only if) such a read exists.
      const size_t field_bytes = field * sizeof(LatticeComplex<T>);
      checkCudaErrors(cudaMemsetAsync(src, 0, field_bytes, set->stream));
      checkCudaErrors(cudaMemsetAsync(even_dslash, 0, field_bytes, set->stream));
      checkCudaErrors(cudaMemsetAsync(even_inverse, 0, field_bytes, set->stream));
      checkCudaErrors(cudaMemsetAsync(schur, 0, field_bytes, set->stream));
      checkCudaErrors(cudaMemsetAsync(
          q_dev, 0,
          static_cast<size_t>(q_entries) * sizeof(LatticeComplex<T>),
          set->stream));
      checkCudaErrors(cudaStreamSynchronize(set->stream));
    }

    // Deterministic Gaussian tags, one per (run, coarse block).  The host copy
    // is used for the demultiplexing in double precision.
    std::vector<std::complex<double>> tags_host(
        static_cast<size_t>(kQudaSetupRuns) * coarse_volume);
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    const auto next_uniform = [&rng_state]() {
      rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
      return static_cast<double>(rng_state >> 11) *
             (1.0 / 9007199254740992.0);
    };
    const auto next_gauss = [&next_uniform]() {
      const double u1 = std::max(next_uniform(), 1e-300);
      const double u2 = next_uniform();
      return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    };
    std::vector<LatticeComplex<T>> tags_dev_host(tags_host.size());
    for (size_t i = 0; i < tags_host.size(); ++i) {
      tags_host[i] = std::complex<double>(next_gauss(), next_gauss());
      tags_dev_host[i] =
          LatticeComplex<T>(static_cast<T>(tags_host[i].real()),
                            static_cast<T>(tags_host[i].imag()));
    }

    int local_params[_HOP_PARAMS_SIZE_];
    std::copy(set->host_params, set->host_params + _HOP_PARAMS_SIZE_,
              local_params);
    local_params[_LAT_X_] = Xf;
    local_params[_LAT_Y_] = Yf;
    local_params[_LAT_Z_] = Zf;
    local_params[_LAT_T_] = Tf;
    local_params[_LAT_XYZT_] = static_cast<int>(sites);
    local_params[_GRID_X_] = 1;
    local_params[_GRID_Y_] = 1;
    local_params[_GRID_Z_] = 1;
    local_params[_GRID_T_] = 1;
    local_params[_NODE_RANK_] = 0;
    local_params[_NODE_SIZE_] = 1;
    local_params[_DAGGER_] = _NO_USE_;
    // Patch-local hop-sign positions (2026-12-13): a cyclic stencil patch may
    // contain the global boundary in its interior, so the builder passes the
    // exact site positions (back/fwd per direction, -1 = no sign).  Unset
    // keeps the patch-edge defaults from fill_params_hop_signs().
    if (const char *pos_env = std::getenv("PYQCU_MG_BOUNDARY_POS")) {
      int values[8];
      if (std::sscanf(pos_env, "%d,%d,%d,%d,%d,%d,%d,%d",
                      &values[0], &values[1], &values[2], &values[3],
                      &values[4], &values[5], &values[6], &values[7]) == 8) {
        for (int i = 0; i < _HOP_POS_COUNT_; ++i) {
          local_params[_HOP_POS_BASE_ + i] = values[i];
        }
      }
    }
    constexpr int source_parity = _EVEN_;
    constexpr int target_parity = _ODD_;
    int parity_params[_HOP_PARAMS_SIZE_];
    std::copy(local_params, local_params + _HOP_PARAMS_SIZE_, parity_params);
    parity_params[_PARITY_] = source_parity;
    local_params[_PARITY_] = target_parity;
    const bool build_phase = !hop_signs_trivial(set->host_params);
    const int zero_centers[4] = {0, 0, 0, 0};
    checkCudaErrors(cudaMemcpyAsync(device_centers, zero_centers,
                                    4 * sizeof(int), cudaMemcpyHostToDevice,
                                    set->stream));
    const int coarse_host[8] = {bx, by, bz, bt, Xc, Yc, Zc, Tc};
    checkCudaErrors(cudaMemcpyAsync(device_coarse_params, coarse_host,
                                    8 * sizeof(int), cudaMemcpyHostToDevice,
                                    set->stream));
    checkCudaErrors(cudaMemcpyAsync(device_params_other, parity_params,
                                    _HOP_PARAMS_SIZE_ * sizeof(int),
                                    cudaMemcpyHostToDevice, set->stream));
    checkCudaErrors(cudaMemcpyAsync(device_params_target, local_params,
                                    _HOP_PARAMS_SIZE_ * sizeof(int),
                                    cudaMemcpyHostToDevice, set->stream));
    checkCudaErrors(cudaMemcpyAsync(tags_dev, tags_dev_host.data(),
                                    tags_dev_host.size() *
                                        sizeof(LatticeComplex<T>),
                                    cudaMemcpyHostToDevice, set->stream));
    // The DTK runtime does not reliably order small pageable H2D copies with
    // subsequent kernel launches on a non-default stream; force completion
    // before the run loop consumes the tags and parameter images.
    checkCudaErrors(cudaStreamSynchronize(set->stream));

    const int threads = 256;
    const int fill_blocks =
        static_cast<int>((sites * e + threads - 1) / threads);
    const int fill_blocks_sites =
        static_cast<int>((sites + threads - 1) / threads);
    const int dslash_blocks =
        static_cast<int>((sites + threads - 1) / threads);
    const int onsite_values = static_cast<int>(sites) * 12;
    const int onsite_blocks = (onsite_values + threads - 1) / threads;
    const int contract_shared =
        static_cast<int>(E * e * sizeof(LatticeComplex<T>));
    const T kappa2 = set->kappa() * set->kappa();
    void *left = null_vectors_left_ptr != 0
                     ? reinterpret_cast<void *>(null_vectors_left_ptr)
                     : reinterpret_cast<void *>(null_vectors_ptr);
    auto *source_slot =
        static_cast<LatticeComplex<T> *>(src) + source_parity * parity_field;
    auto *even_dslash_slot = static_cast<LatticeComplex<T> *>(even_dslash) +
                             source_parity * parity_field;
    // A-basis fine operator: the same Clover-Dirac operator the solver
    // solves, applied to the tagged full-site source in one call.  Building
    // it outside the (run, probe) loops keeps the one-time Clover
    // block-diagonal scan out of the 33*E applications.
    LatticeCloverBistabCg<T> a_op;
    if (a_basis) {
      a_op.give(set);
      a_op.init(reinterpret_cast<void *>(gauge_ptr),
                reinterpret_cast<void *>(clover_even_ptr),
                reinterpret_cast<void *>(clover_odd_ptr),
                reinterpret_cast<void *>(clover_even_inv_ptr),
                reinterpret_cast<void *>(clover_odd_inv_ptr));
    }

    // Optional per-phase timing (PYQCU_MG_STENCIL_PROF): the tagged build is
    // memory bound and the five kernels have very different static traffic,
    // so measure before optimizing.  The syncs serialize the pipeline; the
    // breakdown is indicative, not the production wall.
    const bool stencil_prof =
        std::getenv("PYQCU_MG_STENCIL_PROF") != nullptr;
    // Fuse the patch dslash1 with the even-site Clover inverse using the
    // existing ApplyClover wilson_dslash specialization.  The fused kernel
    // writes even_inverse directly, removing one field roundtrip and kernel
    // launch per (probe, run) while keeping the per-row arithmetic order
    // identical to multigrid_local_onsite_inverse.  Disable for A/B with
    // PYQCU_MG_STENCIL_NO_FUSE_INVERSE=1.
    const bool fuse_inverse =
        std::getenv("PYQCU_MG_STENCIL_NO_FUSE_INVERSE") == nullptr;
    double prof_phases[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    auto prof_now = []() { return std::chrono::steady_clock::now(); };
    auto prof_acc = [&](int slot,
                        std::chrono::steady_clock::time_point start) {
      checkCudaErrors(cudaStreamSynchronize(set->stream));
      prof_phases[slot] += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count();
    };

    if (a_basis) {
      for (int run = 0; run < kQudaSetupRuns; ++run) {
        for (int probe = 0; probe < E; ++probe) {
          multigrid_quda_tagged_fill_physical<T>
              <<<fill_blocks, threads, 0, set->stream>>>(
                  src, reinterpret_cast<void *>(null_vectors_ptr),
                  static_cast<LatticeComplex<T> *>(tags_dev) +
                      static_cast<int64_t>(run) * coarse_volume,
                  E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, probe);
          a_op.dirac_full(schur, src);
          multigrid_quda_center_contract_physical<T>
              <<<static_cast<unsigned int>(coarse_volume), threads,
                 contract_shared, set->stream>>>(
                  q_dev, schur, left, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                  run, probe);
        }
      }
    } else {
      // Batched S-basis build (2026-12-13): the applied field of every
      // tagged run of one probe is written into a contiguous schur batch and
      // one contraction reads the null vectors once per probe.  The
      // single-run contraction re-read the null vectors for every
      // (run, probe) — measured 548 GB of traffic and 77% of the stencil
      // wall at L24.
      // The schur batch holds one applied field per tagged run.  A full
      // 33-run batch is ~20 GB for the c128 L32 patch and does not fit a
      // 16 GB DCU, so `batch_size` (the --build-batch-size knob, validated
      // to 1..64 by the caller) caps the group: the runs are processed in
      // groups of `run_group`, and each group's contraction writes its own
      // per-run q blocks.  The contraction sums over the group's runs only,
      // so the result is bit-identical to the 33-run batch.
      const int run_group = std::min(std::max(batch_size, 1),
                                     kQudaSetupRuns);
      void *schur_batch = nullptr;
      alloc(&schur_batch,
            static_cast<size_t>(run_group) * field *
                sizeof(LatticeComplex<T>));
      // Per-run filled fields for the batched subtract: the Clover onsite
      // block is staged once per site and shared by every run of the group
      // (2026-12-13).  Same layout as `schur_batch`.
      alloc(&src_batch, static_cast<size_t>(run_group) * field *
                            sizeof(LatticeComplex<T>));
      if (std::getenv("PYQCU_MG_SETUP_ZERO_BUFFERS") != nullptr) {
        checkCudaErrors(cudaMemsetAsync(
            schur_batch, 0,
            static_cast<size_t>(run_group) * field *
                sizeof(LatticeComplex<T>),
            set->stream));
        checkCudaErrors(cudaMemsetAsync(
            src_batch, 0,
            static_cast<size_t>(run_group) * field *
                sizeof(LatticeComplex<T>),
            set->stream));
        checkCudaErrors(cudaStreamSynchronize(set->stream));
      }
      // Site-tiled contraction shared layout: kTile applied-field sites +
      // kTile null-vector sites + the per-out component reduction buffer.
      // kTile must match multigrid_quda_center_contract_runs: 8 sites for
      // c64, 4 for c128 (c128 with 8 sites would request 87.7 KB and fail
      // the 48 KB launch limit).  Above 48 KB the opt-in attribute is set
      // once per instantiation.
      constexpr int kContractTile = (sizeof(LatticeComplex<T>) <= 8) ? 8 : 4;
      // Size the shared request by the ACTUAL group (`run_group`), not the
      // full 33-run batch: the kernel's layout uses `runs`, so the old
      // 33-run request (47,040 B at c128 E20) only wasted headroom against
      // the device's default dynamic-shared limit.  The attribute is set
      // unconditionally (once per instantiation) because DTK can otherwise
      // accept the launch while serving less shared memory than requested,
      // which corrupts the contraction buffers (rank-dependent 10-100x
      // stencil magnitudes, L32 c128, 2026-12-13).
      // The contraction processes the group in run chunks of
      // kContractRunChunk (keep kRunChunk in sync with
      // multigrid_quda_center_contract_runs).  Its shared layout is fixed at
      // that chunk size at compile time, so the request must be the same
      // size even when the last chunk is shorter.
      constexpr int kContractRunChunk = 16;  // sync with the kernel
      const int contract_runs_shared = static_cast<int>(
          (kContractTile * kContractRunChunk * e + kContractTile * E * e +
           e * kContractRunChunk) * sizeof(LatticeComplex<T>));
      {
        // The attribute is the per-kernel MAXIMUM; the launch still requests
        // only contract_runs_shared.  Set it to the full 33-run size so any
        // later group size stays valid.
        const int shared_capacity = static_cast<int>(
            (kContractTile * kQudaSetupRuns * e + kContractTile * E * e +
             e * kQudaSetupRuns) * sizeof(LatticeComplex<T>));
        static bool shared_limit_set = false;
        if (!shared_limit_set) {
          checkCudaErrors(cudaFuncSetAttribute(
              multigrid_quda_center_contract_runs<T>,
              cudaFuncAttributeMaxDynamicSharedMemorySize,
              shared_capacity));
          shared_limit_set = true;
        }
      }
      // 6x6 structure gate (2026-12-14): production Clover blocks are block
      // diagonal, so the inverse and the subtract can read half the matrix
      // and do half the complex MACs per row.  This scans the SAME buffers
      // the solver's gate scans (clover_ee_inv and clover_oo), so the setup
      // and the solve agree on the structure; any dense/imported Clover
      // falls back to the full 12x12 kernels.
      const bool clover6 = clover_schur_matrices_block_diagonal<T>(
          reinterpret_cast<void *>(clover_even_inv_ptr),
          reinterpret_cast<void *>(clover_odd_ptr), set);
      // Fused subtract+contract (block-diagonal Clover only): stage source in
      // shared, compute the onsite subtract in place, then contract in the
      // same kernel.  c64 uses tile 8 / chunk 17 (33 runs = 17+16, two null
      // staging passes instead of three); c128 uses tile 4 / chunk 16.
      // Falls back to the two-kernel path when the shared request exceeds
      // the 48 KB launch budget or env opts out.
      constexpr int fused_tile = (sizeof(LatticeComplex<T>) <= 8) ? 8 : 4;
      constexpr int fused_chunk = (sizeof(LatticeComplex<T>) <= 8) ? 17 : 16;
      const int fused_s_stride = qcu::mg_contract_pad8(fused_chunk * e);
      const int fused_v_stride = qcu::mg_contract_pad8(E * e);
      const int fused_subtract_shared = static_cast<int>(
          (fused_tile * fused_s_stride + fused_tile * fused_v_stride +
           72 * fused_tile) *
          sizeof(LatticeComplex<T>));
      const int fused_subtract_shared_probe = static_cast<int>(
          (fused_tile * fused_s_stride + fused_tile * fused_v_stride +
           72 * fused_tile + fused_tile * e + fused_chunk) *
          sizeof(LatticeComplex<T>));
      const bool fuse_subtract =
          clover6 && fused_subtract_shared <= 48 * 1024 &&
          std::getenv("PYQCU_MG_STENCIL_NO_FUSE_SUBTRACT") == nullptr;
      const bool dual_batch =
          sizeof(LatticeComplex<T>) <= 8 && fuse_inverse && clover6 &&
          fused_subtract_shared_probe <= 48 * 1024 &&
          std::getenv("PYQCU_MG_STENCIL_NO_FUSE_SUBTRACT") == nullptr &&
          std::getenv("PYQCU_MG_STENCIL_NO_DUAL_BATCH") == nullptr;
      if (dual_batch) {
        alloc(&null_aos,
              static_cast<size_t>(E) * e * sites *
                  sizeof(LatticeComplex<T>));
        const int nmid = E * e;
        const dim3 transpose_grid(
            static_cast<unsigned int>((sites + 31) / 32),
            static_cast<unsigned int>((nmid + 31) / 32));
        multigrid_quda_null_to_aos<T>
            <<<transpose_grid, dim3(32, 32), 0, set->stream>>>(
                reinterpret_cast<const void *>(left), null_aos, nmid,
                static_cast<int>(sites));
        alloc(&clover_aos,
              static_cast<size_t>(72) * sites * sizeof(LatticeComplex<T>));
        const int64_t clover_elems = 72 * sites;
        multigrid_quda_clover_to_aos<T>
            <<<static_cast<unsigned int>((clover_elems + 255) / 256), 256, 0,
               set->stream>>>(
                reinterpret_cast<const void *>(clover_odd_ptr), clover_aos,
                sites);
      }
      if (stencil_prof) {
        std::fprintf(stderr, "PYQCU::CUDA::MG_SETUP: clover6=%d\n",
                     clover6 ? 1 : 0);
        std::fflush(stderr);
      }
      for (int probe = 0; probe < E; ++probe) {
        if (dual_batch) {
          multigrid_quda_probe_fill<T>
              <<<fill_blocks_sites, threads, 0, set->stream>>>(
                  src, reinterpret_cast<void *>(null_vectors_ptr), e, Xf, Yf,
                  Zf, Tf, Xc, Yc, Zc, Tc, source_parity, probe);
        }
        for (int run0 = 0; run0 < kQudaSetupRuns; run0 += run_group) {
          const int group_runs =
              std::min(run_group, kQudaSetupRuns - run0);
          int group_index = 0;
          while (group_index < group_runs) {
            if (dual_batch && group_index + 1 < group_runs) {
              // Pair two tagged runs through the fused dual-run Wilson kernel:
              // the gauge links and Clover inverse are read once for both
              // runs, while the untagged probe source is loaded once per hop
              // and multiplied by each run's per-coarse-block tag (the two
              // runs share the raw source through raw_shared).  Each run keeps
              // the exact hop and Clover accumulation order of the single-run
              // kernel.  Dslash1 writes into the unused opposite-parity half
              // of each run's source batch slot.
              const int gi0 = group_index;
              const int gi1 = group_index + 1;
              const int run_a = run0 + gi0;
              const int run_b = run0 + gi1;
              auto *inv_slot_a =
                  static_cast<LatticeComplex<T> *>(src_batch) +
                  static_cast<int64_t>(gi0) * field +
                  (1 - source_parity) * parity_field;
              auto *inv_slot_b =
                  static_cast<LatticeComplex<T> *>(src_batch) +
                  static_cast<int64_t>(gi1) * field +
                  (1 - source_parity) * parity_field;
              auto *schur_a = static_cast<LatticeComplex<T> *>(schur_batch) +
                              static_cast<int64_t>(gi0) * field;
              auto *schur_b = static_cast<LatticeComplex<T> *>(schur_batch) +
                              static_cast<int64_t>(gi1) * field;
              auto *tags_a =
                  static_cast<LatticeComplex<T> *>(tags_dev) +
                  static_cast<int64_t>(run_a) * coarse_volume;
              auto *tags_b =
                  static_cast<LatticeComplex<T> *>(tags_dev) +
                  static_cast<int64_t>(run_b) * coarse_volume;
              auto *probe_source =
                  static_cast<LatticeComplex<T> *>(src) +
                  source_parity * parity_field;
              auto prof_t0 = prof_now();
              if (build_phase) {
                if (clover6) {
                  wilson_dslash_dual_null<T, true, true>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr), probe_source,
                          inv_slot_a, inv_slot_b, tags_a, tags_b,
                          device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), true,
                          device_coarse_params);
                } else {
                  wilson_dslash_dual_null<T, true, true>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr), probe_source,
                          inv_slot_a, inv_slot_b, tags_a, tags_b,
                          device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), false,
                          device_coarse_params);
                }
              } else {
                if (clover6) {
                  wilson_dslash_dual_null<T, true, false>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr), probe_source,
                          inv_slot_a, inv_slot_b, tags_a, tags_b,
                          device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), true,
                          device_coarse_params);
                } else {
                  wilson_dslash_dual_null<T, true, false>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr), probe_source,
                          inv_slot_a, inv_slot_b, tags_a, tags_b,
                          device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), false,
                          device_coarse_params);
                }
              }
              if (stencil_prof) prof_acc(1, prof_t0);
              prof_t0 = prof_now();
              if (build_phase) {
                wilson_dslash_dual<T, false, true>
                    <<<dslash_blocks, threads, 0, set->stream>>>(
                        reinterpret_cast<void *>(gauge_ptr), inv_slot_a,
                        schur_a + source_parity * parity_field, inv_slot_b,
                        schur_b + source_parity * parity_field,
                        device_params_target, nullptr, false);
              } else {
                wilson_dslash_dual<T, false, false>
                    <<<dslash_blocks, threads, 0, set->stream>>>(
                        reinterpret_cast<void *>(gauge_ptr), inv_slot_a,
                        schur_a + source_parity * parity_field, inv_slot_b,
                        schur_b + source_parity * parity_field,
                        device_params_target, nullptr, false);
              }
              if (stencil_prof) prof_acc(3, prof_t0);
              group_index += 2;
              continue;
            }
            const int run = run0 + group_index;
            auto *schur_run =
                static_cast<LatticeComplex<T> *>(schur_batch) +
                static_cast<int64_t>(group_index) * field;
            auto *src_run = static_cast<LatticeComplex<T> *>(src_batch) +
                            static_cast<int64_t>(group_index) * field;
            auto prof_t0 = prof_now();
            multigrid_quda_tagged_fill<T>
                <<<fill_blocks_sites, threads, 0, set->stream>>>(
                    src_run, reinterpret_cast<void *>(null_vectors_ptr),
                    static_cast<LatticeComplex<T> *>(tags_dev) +
                        static_cast<int64_t>(run) * coarse_volume,
                    E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, source_parity, probe);
            if (stencil_prof) prof_acc(0, prof_t0);
            prof_t0 = prof_now();
            if (fuse_inverse) {
              auto *even_inverse_slot =
                  static_cast<LatticeComplex<T> *>(even_inverse) +
                  source_parity * parity_field;
              if (build_phase) {
                if (clover6) {
                  wilson_dslash<T, true, true>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr),
                          src_run + source_parity * parity_field,
                          even_inverse_slot, device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), true);
                } else {
                  wilson_dslash<T, true, true>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr),
                          src_run + source_parity * parity_field,
                          even_inverse_slot, device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), false);
                }
              } else {
                if (clover6) {
                  wilson_dslash<T, true, false>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr),
                          src_run + source_parity * parity_field,
                          even_inverse_slot, device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), true);
                } else {
                  wilson_dslash<T, true, false>
                      <<<dslash_blocks, threads, 0, set->stream>>>(
                          reinterpret_cast<void *>(gauge_ptr),
                          src_run + source_parity * parity_field,
                          even_inverse_slot, device_params_other,
                          reinterpret_cast<void *>(clover_even_inv_ptr), false);
                }
              }
              if (stencil_prof) prof_acc(1, prof_t0);
            } else {
              if (build_phase) {
                wilson_dslash<T, false, true>
                    <<<dslash_blocks, threads, 0, set->stream>>>(
                        reinterpret_cast<void *>(gauge_ptr),
                        src_run + source_parity * parity_field,
                        even_dslash_slot, device_params_other, nullptr, false);
              } else {
                wilson_dslash<T, false, false>
                    <<<dslash_blocks, threads, 0, set->stream>>>(
                        reinterpret_cast<void *>(gauge_ptr),
                        src_run + source_parity * parity_field,
                        even_dslash_slot, device_params_other, nullptr, false);
              }
              if (stencil_prof) prof_acc(1, prof_t0);
              prof_t0 = prof_now();
              if (clover6) {
                multigrid_local_onsite_inverse<T, true>
                    <<<onsite_blocks, threads, 0, set->stream>>>(
                        even_dslash, even_inverse,
                        reinterpret_cast<void *>(clover_even_inv_ptr),
                        device_centers, source_parity, Xf, Yf, Zf, Tf, Xf, Yf,
                        Zf, Tf, bx, by, bz, bt, 1);
              } else {
                multigrid_local_onsite_inverse<T, false>
                    <<<onsite_blocks, threads, 0, set->stream>>>(
                        even_dslash, even_inverse,
                        reinterpret_cast<void *>(clover_even_inv_ptr),
                        device_centers, source_parity, Xf, Yf, Zf, Tf, Xf, Yf,
                        Zf, Tf, bx, by, bz, bt, 1);
              }
              if (stencil_prof) prof_acc(2, prof_t0);
            }
            prof_t0 = prof_now();
            if (build_phase) {
              wilson_dslash<T, false, true>
                  <<<dslash_blocks, threads, 0, set->stream>>>(
                      reinterpret_cast<void *>(gauge_ptr),
                      static_cast<LatticeComplex<T> *>(even_inverse) +
                          source_parity * parity_field,
                      schur_run + source_parity * parity_field,
                      device_params_target, nullptr, false);
            } else {
              wilson_dslash<T, false, false>
                  <<<dslash_blocks, threads, 0, set->stream>>>(
                      reinterpret_cast<void *>(gauge_ptr),
                      static_cast<LatticeComplex<T> *>(even_inverse) +
                          source_parity * parity_field,
                      schur_run + source_parity * parity_field,
                      device_params_target, nullptr, false);
            }
            if (stencil_prof) prof_acc(3, prof_t0);
            ++group_index;
          }
          // One batched subtract per group (2026-12-13/14): a block owns a
          // tile of consecutive sites, stages their 144 Clover complexes
          // once and loops the group's runs, so the Clover traffic drops by
          // the group size.  The per-run arithmetic is unchanged.  The tile
          // shrinks when the shared request would exceed the 48 KB launch
          // limit (c128 + 32 runs needs tile 4).
          auto prof_sub_start = prof_now();
          if (!fuse_subtract) {
            int subtract_tile = 4;
            const int subtract_examples = (group_runs < 4) ? group_runs : 4;
            while (subtract_tile > 1 &&
                   (144 + subtract_examples * 12) * subtract_tile *
                           sizeof(LatticeComplex<T>) >
                       40 * 1024) {
              subtract_tile /= 2;
            }
            const int subtract_shared = static_cast<int>(
                (144 + subtract_examples * 12) * subtract_tile *
                sizeof(LatticeComplex<T>));
            if (clover6) {
              multigrid_local_onsite_subtract_batched<T, true>
                  <<<static_cast<unsigned int>((sites + subtract_tile - 1) /
                                               subtract_tile),
                     128, subtract_shared, set->stream>>>(
                      src_batch, reinterpret_cast<void *>(clover_odd_ptr),
                      schur_batch, kappa2, Xf, Yf, Zf, Tf, group_runs,
                      source_parity, subtract_tile);
            } else {
              multigrid_local_onsite_subtract_batched<T, false>
                  <<<static_cast<unsigned int>((sites + subtract_tile - 1) /
                                               subtract_tile),
                     128, subtract_shared, set->stream>>>(
                      src_batch, reinterpret_cast<void *>(clover_odd_ptr),
                      schur_batch, kappa2, Xf, Yf, Zf, Tf, group_runs,
                      source_parity, subtract_tile);
            }
            if (stencil_prof) prof_acc(4, prof_sub_start);
          }
          auto prof_contract_start = prof_now();
          if (fuse_subtract) {
            if (dual_batch) {
              launch_fused_contract_subtract<T, fused_tile, fused_chunk, true>(
                  static_cast<LatticeComplex<T> *>(q_dev) +
                      static_cast<int64_t>(run0) * E * E * coarse_volume,
                  schur_batch, src_batch, clover_aos, null_aos, kappa2, E, e,
                  group_runs, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, source_parity,
                  probe,
                  static_cast<const void *>(
                      static_cast<LatticeComplex<T> *>(src) +
                      source_parity * parity_field),
                  static_cast<const void *>(
                      static_cast<LatticeComplex<T> *>(tags_dev) +
                      static_cast<int64_t>(run0) * coarse_volume),
                  fused_subtract_shared_probe, coarse_volume, threads,
                  set->stream);
            } else {
              launch_fused_contract_subtract<T, fused_tile, fused_chunk,
                                             false>(
                  static_cast<LatticeComplex<T> *>(q_dev) +
                      static_cast<int64_t>(run0) * E * E * coarse_volume,
                  schur_batch, src_batch,
                  reinterpret_cast<void *>(clover_odd_ptr), left, kappa2, E, e,
                  group_runs, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, source_parity,
                  probe, nullptr, nullptr, fused_subtract_shared,
                  coarse_volume, threads, set->stream);
            }
          } else {
            multigrid_quda_center_contract_runs<T>
                <<<static_cast<unsigned int>(coarse_volume), threads,
                   contract_runs_shared, set->stream>>>(
                    static_cast<LatticeComplex<T> *>(q_dev) +
                        static_cast<int64_t>(run0) * E * E * coarse_volume,
                    schur_batch, left, E, e, group_runs, Xf, Yf, Zf, Tf, Xc,
                    Yc, Zc, Tc, source_parity, probe);
          }
          if (stencil_prof) prof_acc(5, prof_contract_start);
        }
      }
      if (sync_alloc) checkCudaErrors(cudaFree(schur_batch));
      else checkCudaErrors(cudaFreeAsync(schur_batch, set->stream));
    }
    if (stencil_prof) {
      std::fprintf(stderr,
                   "PYQCU::CUDA::MG_SETUP: stencil phases fill=%.3f "
                   "dslash1=%.3f inverse=%.3f dslash2=%.3f subtract=%.3f "
                   "contract=%.3f (serialized by per-phase syncs)\n",
                   prof_phases[0], prof_phases[1], prof_phases[2],
                   prof_phases[3], prof_phases[4], prof_phases[5]);
      std::fflush(stderr);
    }
    checkCudaErrors(cudaStreamSynchronize(set->stream));

    // ---- device demultiplexing (opt-in, PYQCU_MG_DEMUX_GPU=1) ----
    // One block per coarse site: normal equations from the tags, Cholesky,
    // E^2 rhs solves and the 33-shift multiplicity split, all on the device
    // (q never leaves the GPU; the host demux below stays the default).
    if (std::getenv("PYQCU_MG_DEMUX_GPU") != nullptr) {
      int *demux_status = nullptr;
      checkCudaErrors(cudaMallocAsync(&demux_status, sizeof(int), set->stream));
      checkCudaErrors(cudaMemsetAsync(demux_status, 0, sizeof(int), set->stream));
      if (a_basis) {
        checkCudaErrors(cudaMemsetAsync(
            hop_diag, 0,
            static_cast<size_t>(24) * E * E * coarse_volume *
                sizeof(LatticeComplex<T>),
            set->stream));
      }
      const size_t demux_shared =
          ((3 * 33 * sizeof(int) + 15) / 16) * 16 +
          33 * 33 * sizeof(double2) + 33 * 33 * sizeof(double2);
      const int demux_threads = std::min(1024, std::max(1, E * E));
      multigrid_quda_demux<T>
          <<<static_cast<unsigned int>(coarse_volume), demux_threads,
             demux_shared, set->stream>>>(
              sitting, hop_nn, hop_diag, q_dev, tags_dev, demux_status, E,
              Xc, Yc, Zc, Tc, a_basis ? 0 : 1);
      checkCudaErrors(cudaGetLastError());
      int host_status = 0;
      checkCudaErrors(cudaMemcpyAsync(&host_status, demux_status, sizeof(int),
                                      cudaMemcpyDeviceToHost, set->stream));
      checkCudaErrors(cudaStreamSynchronize(set->stream));
      checkCudaErrors(cudaFreeAsync(demux_status, set->stream));
      status = host_status == 0 ? 0 : 8;
      release();
      return status;
    }

    // ---- host demultiplexing of the (tiny) coarse data ----
    std::vector<LatticeComplex<T>> q_host(static_cast<size_t>(q_entries));
    checkCudaErrors(cudaMemcpyAsync(q_host.data(), q_dev,
                                    q_host.size() * sizeof(LatticeComplex<T>),
                                    cudaMemcpyDeviceToHost, set->stream));
    checkCudaErrors(cudaStreamSynchronize(set->stream));

    const size_t coarse = static_cast<size_t>(coarse_volume);
    std::vector<LatticeComplex<T>> w_sit(static_cast<size_t>(E) * E * coarse);
    std::vector<LatticeComplex<T>> w_nn(static_cast<size_t>(8) * E * E * coarse);
    // The A basis is single-hop: its diagonal/corner block is identically
    // zero, so do not materialise the (24*E^2*Vc) host array at all.
    std::vector<LatticeComplex<T>> w_dg;
    if (!a_basis) {
      w_dg.assign(static_cast<size_t>(24) * E * E * coarse,
                  LatticeComplex<T>(0, 0));
    }
    const int coarse_dims[4] = {Xc, Yc, Zc, Tc};
    // Host demultiplexing is embarrassingly parallel over coarse sites and
    // was ~2.5 s of the L24 4-rank stencil wall (single-threaded Cholesky
    // solves for every (out,in) pair at every site).  The C++ backend has no
    // OpenMP dependency, so split the range with std::thread; the worker
    // count follows PYQCU_MG_STENCIL_HOST_THREADS, capped at 8.
    std::atomic<int> assembly_error{0};
    auto assemble_sites = [&](int64_t begin, int64_t end) {
      std::vector<int> target_index(33);
      std::vector<int64_t> targets;
      std::vector<int> multiplicity;
    for (int64_t c = begin; c < end; ++c) {
      if (assembly_error.load() != 0) return;
      int center[4];
      int64_t rest = c;
      center[3] = static_cast<int>(rest % Tc);
      rest /= Tc;
      center[2] = static_cast<int>(rest % Zc);
      rest /= Zc;
      center[1] = static_cast<int>(rest % Yc);
      center[0] = static_cast<int>(rest / Yc);
      targets.clear();
      multiplicity.clear();
      for (int s = 0; s < 33; ++s) {
        int64_t target = 0;
        for (int dim = 0; dim < 4; ++dim) {
          const int coord = (center[dim] + kQudaSetupShifts[s][dim] +
                             coarse_dims[dim]) %
                            coarse_dims[dim];
          target = target * coarse_dims[dim] + coord;
        }
        int slot = -1;
        for (size_t k = 0; k < targets.size(); ++k) {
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
        target_index[s] = slot;
        multiplicity[slot] += 1;
      }
      const int nb = static_cast<int>(targets.size());
      std::vector<std::complex<double>> normal(
          static_cast<size_t>(nb) * nb, 0.0);
      for (int r = 0; r < kQudaSetupRuns; ++r) {
        for (int a = 0; a < nb; ++a) {
          const std::complex<double> ra =
              tags_host[static_cast<size_t>(r) * coarse_volume + targets[a]];
          for (int b = 0; b < nb; ++b) {
            const std::complex<double> rb =
                tags_host[static_cast<size_t>(r) * coarse_volume + targets[b]];
            normal[static_cast<size_t>(a) * nb + b] += std::conj(ra) * rb;
          }
        }
      }
      if (!quda_setup_cholesky(normal.data(), nb)) {
        assembly_error.store(8);
        return;
      }
      std::vector<std::complex<double>> rhs(
          static_cast<size_t>(nb) * E * E);
      for (int r = 0; r < kQudaSetupRuns; ++r) {
        for (int out = 0; out < E; ++out) {
          for (int in = 0; in < E; ++in) {
            const size_t q_index =
                ((static_cast<size_t>(r) * E + out) * E + in) * coarse_volume +
                c;
            const LatticeComplex<T> qv = q_host[q_index];
            const std::complex<double> qd(qv.real(), qv.imag());
            for (int a = 0; a < nb; ++a) {
              const std::complex<double> ra =
                  tags_host[static_cast<size_t>(r) * coarse_volume +
                            targets[a]];
              rhs[static_cast<size_t>(a) * E * E + out * E + in] +=
                  std::conj(ra) * qd;
            }
          }
        }
      }
      std::vector<std::complex<double>> column(static_cast<size_t>(nb));
      for (int out = 0; out < E; ++out) {
        for (int in = 0; in < E; ++in) {
          for (int a = 0; a < nb; ++a)
            column[a] = rhs[static_cast<size_t>(a) * E * E + out * E + in];
          quda_setup_cholesky_solve(normal.data(), nb, column.data());
          for (int s = 0; s < 33; ++s) {
            const int slot = target_index[s];
            const double share = 1.0 / multiplicity[slot];
            const std::complex<double> yv = column[slot] * share;
            const LatticeComplex<T> value(static_cast<T>(yv.real()),
                                          static_cast<T>(yv.imag()));
            const int64_t site_index = c;
            if (s == 0) {
              w_sit[(static_cast<size_t>(out) * E + in) * coarse_volume +
                    site_index] = value;
            } else if (s <= 8) {
              const int raw = s - 1;
              const int dim = raw / 2;
              const int negative = raw % 2;
              const size_t direction =
                  static_cast<size_t>((negative == 0 ? 0 : 1) * 4 + dim);
              w_nn[(direction * E * E + static_cast<size_t>(out) * E + in) *
                       coarse_volume +
                   site_index] = value;
            } else if (!a_basis) {
              const int raw = s - 9;
              const int pair = raw / 4;
              const int encoding = raw % 4;
              const int combination =
                  encoding == 0 ? 0 : encoding == 1 ? 3 : encoding == 2 ? 1 : 2;
              const size_t direction =
                  static_cast<size_t>(combination * 6 + pair);
              w_dg[(direction * E * E + static_cast<size_t>(out) * E + in) *
                       coarse_volume +
                   site_index] = value;
            }
          }
        }
      }
    }
    };
    {
      unsigned int workers = std::thread::hardware_concurrency();
      if (const char *env = std::getenv("PYQCU_MG_STENCIL_HOST_THREADS")) {
        const int parsed = std::atoi(env);
        workers = parsed > 0 ? static_cast<unsigned int>(parsed) : 1u;
      }
      workers = std::min<unsigned int>(std::max<unsigned int>(workers, 1u), 8u);
      const int64_t chunk =
          (static_cast<int64_t>(coarse_volume) + workers - 1) / workers;
      std::vector<std::thread> pool;
      for (unsigned int w = 1; w < workers; ++w) {
        const int64_t begin = std::min<int64_t>(coarse_volume, chunk * w);
        const int64_t end = std::min<int64_t>(coarse_volume, chunk * (w + 1));
        if (begin < end) pool.emplace_back(assemble_sites, begin, end);
      }
      assemble_sites(0, std::min<int64_t>(coarse_volume, chunk));
      for (auto &worker : pool) worker.join();
    }
    if (assembly_error.load() != 0) {
      release();
      return 8;
    }
    if (std::getenv("PYQCU_MG_SETUP_DEBUG") != nullptr) {
      // Per-rank magnitude probe for the tagged setup: separates a bad kernel
      // pipeline (q_host garbage) from an ill-conditioned host demux
      // (q_host fine, stencil blocks huge).
      double q_max = 0.0, sit_max = 0.0, nn_max = 0.0, dg_max = 0.0;
      for (const auto &v : q_host) {
        const double a = std::hypot(static_cast<double>(v.real()),
                                    static_cast<double>(v.imag()));
        if (a > q_max) q_max = a;
      }
      for (const auto &v : w_sit) {
        const double a = std::hypot(static_cast<double>(v.real()),
                                    static_cast<double>(v.imag()));
        if (a > sit_max) sit_max = a;
      }
      for (const auto &v : w_nn) {
        const double a = std::hypot(static_cast<double>(v.real()),
                                    static_cast<double>(v.imag()));
        if (a > nn_max) nn_max = a;
      }
      for (const auto &v : w_dg) {
        const double a = std::hypot(static_cast<double>(v.real()),
                                    static_cast<double>(v.imag()));
        if (a > dg_max) dg_max = a;
      }
      std::fprintf(stderr,
                   "PYQCU::CUDA::MG_SETUP_DEBUG: rank=%d E=%d coarse=%lld "
                   "q_max=%.3e sit_max=%.3e nn_max=%.3e dg_max=%.3e\n",
                   set->host_params[_NODE_RANK_], E,
                   static_cast<long long>(coarse_volume), q_max, sit_max,
                   nn_max, dg_max);
      std::fflush(stderr);
    }
    checkCudaErrors(cudaMemcpyAsync(sitting, w_sit.data(),
                                    w_sit.size() * sizeof(LatticeComplex<T>),
                                    cudaMemcpyHostToDevice, set->stream));
    checkCudaErrors(cudaMemcpyAsync(hop_nn, w_nn.data(),
                                    w_nn.size() * sizeof(LatticeComplex<T>),
                                    cudaMemcpyHostToDevice, set->stream));
    if (a_basis) {
      // cudaMemsetAsync(ptr, value, count, stream): the arguments were
      // historically (ptr, bytes, 0), i.e. a zero-byte no-op that left the
      // A-basis diagonal buffer uninitialised (2026-12-13).
      checkCudaErrors(cudaMemsetAsync(
          hop_diag, 0,
          static_cast<size_t>(24) * E * E * coarse_volume *
              sizeof(LatticeComplex<T>),
          set->stream));
    } else {
      checkCudaErrors(cudaMemcpyAsync(hop_diag, w_dg.data(),
                                      w_dg.size() *
                                          sizeof(LatticeComplex<T>),
                                      cudaMemcpyHostToDevice, set->stream));
    }
    checkCudaErrors(cudaStreamSynchronize(set->stream));
    status = 0;
  } catch (...) {
    status = 2;
  }
  release();
  return status;
}

// ---------------------------------------------------------------------------
// Transition (level >= 2) tagged stencil build (2026-12-13).
//
// The Galerkin bridge builds A_c2 = V2^dag A_1 V2 where A_1 is the PARENT
// root's 33-tensor coarse operator.  The historical implementation probes one
// coarse site at a time in Python (2150.9 s for 4096 parent sites at L32);
// this entry reuses the gauge-built root's 33-run tagged scheme:
//   fill V2[probe] * tag over the parent's coarse lattice
//   -> apply A_1 with the wide coarse dslash
//   -> contract with V2 (centre-block restriction)
//   -> fit the 33 shift blocks on the host (same demux as the tagged setup).
// Xf..Tf are the parent root's coarse extents (the "fine" field of this
// transition), Xc..Tc the child root's coarse extents, e == E_parent.
// ---------------------------------------------------------------------------
// SPECIALIZATION-NOTE (Galerkin transition builder, levels>=3, 2026-12-18):
// The parent of transitions >= 2 is a 33-tensor coarse stencil (not a
// gauge+Clover pair), so the native gauge builder cannot be reused.  This
// entry applies the parent's wide coarse dslash to tagged null-vector probes
// on the parent coarse lattice (`Xf..Tf`) and contracts with the child basis
// V2 to fit the 33 shift blocks on the host (same demux/Cholesky as the
// tagged setup).  Requires coarsening factor >=2 on every axis, returns code
// 7 otherwise.  Allocations are synchronous cudaMalloc (one-off build; DTK
// async-pool ordering gaps avoided here).  See docs/mg_transition_builder_20261213.md
// for the L8/L24/L32 validation and the ABI `applyMultigridBuildTransitionStencilQcu`.
template <typename T>
int launch_multigrid_transition_setup(
    void *sitting, void *hop_nn, void *hop_diag, long long null_vectors_ptr,
    long long parent_sitting_ptr, long long parent_hop_nn_ptr,
    long long parent_hop_diag_ptr, long long set_ptrs_ptr,
    long long params_ptr, int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int batch_size) {
  auto *params = reinterpret_cast<int *>(params_ptr);
  auto *set_ptrs = reinterpret_cast<long long *>(set_ptrs_ptr);
  auto *set = reinterpret_cast<LatticeSet<T> *>(set_ptrs[params[_SET_INDEX_]]);
  if (set == nullptr || E <= 0 || e <= 0 || sitting == nullptr ||
      hop_nn == nullptr || hop_diag == nullptr || null_vectors_ptr == 0 ||
      parent_sitting_ptr == 0 || parent_hop_nn_ptr == 0 ||
      parent_hop_diag_ptr == 0 || set_ptrs_ptr == 0 || params_ptr == 0 ||
      Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 || Xc <= 0 || Yc <= 0 ||
      Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc || Zf % Zc || Tf % Tc ||
      batch_size <= 0 || batch_size > 64) {
    return 1;
  }
  const int bx = Xf / Xc, by = Yf / Yc, bz = Zf / Zc, bt = Tf / Tc;
  if (bx < 2 || by < 2 || bz < 2 || bt < 2) return 7;
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t field = static_cast<int64_t>(e) * sites;
  const int64_t q_entries =
      static_cast<int64_t>(kQudaSetupRuns) * E * E * coarse_volume;
  const int run_group = std::min(std::max(batch_size, 1), kQudaSetupRuns);

  void *src = nullptr;
  void *schur = nullptr;
  void *tags_dev = nullptr;
  void *q_dev = nullptr;
  // Synchronous allocation: a one-off build, and the async pool's DTK
  // ordering gaps are not worth the risk here (2026-12-13).
  const auto release = [&]() noexcept {
    cudaDeviceSynchronize();
    if (src != nullptr) cudaFree(src);
    if (schur != nullptr) cudaFree(schur);
    if (tags_dev != nullptr) cudaFree(tags_dev);
    if (q_dev != nullptr) cudaFree(q_dev);
  };
  int status = 2;
  try {
    checkCudaErrors(cudaMalloc(&src, field * sizeof(LatticeComplex<T>)));
    checkCudaErrors(cudaMalloc(
        &schur, static_cast<size_t>(run_group) * 2 * field *
                    sizeof(LatticeComplex<T>)));
    checkCudaErrors(cudaMalloc(
        &tags_dev, static_cast<size_t>(kQudaSetupRuns) * coarse_volume *
                       sizeof(LatticeComplex<T>)));
    checkCudaErrors(cudaMalloc(
        &q_dev, static_cast<size_t>(q_entries) * sizeof(LatticeComplex<T>)));

    // Deterministic Gaussian tags, one per (run, child coarse block).
    std::vector<std::complex<double>> tags_host(
        static_cast<size_t>(kQudaSetupRuns) * coarse_volume);
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    const auto next_uniform = [&rng_state]() {
      rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
      return static_cast<double>(rng_state >> 11) *
             (1.0 / 9007199254740992.0);
    };
    const auto next_gauss = [&next_uniform]() {
      const double u1 = std::max(next_uniform(), 1e-300);
      const double u2 = next_uniform();
      return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
    };
    std::vector<LatticeComplex<T>> tags_dev_host(tags_host.size());
    for (size_t i = 0; i < tags_host.size(); ++i) {
      tags_host[i] = std::complex<double>(next_gauss(), next_gauss());
      tags_dev_host[i] =
          LatticeComplex<T>(static_cast<T>(tags_host[i].real()),
                            static_cast<T>(tags_host[i].imag()));
    }
    checkCudaErrors(cudaMemcpyAsync(tags_dev, tags_dev_host.data(),
                                    tags_dev_host.size() *
                                        sizeof(LatticeComplex<T>),
                                    cudaMemcpyHostToDevice, set->stream));
    checkCudaErrors(cudaStreamSynchronize(set->stream));

    const int threads = 256;
    const int fill_blocks =
        static_cast<int>((sites * e + threads - 1) / threads);
    // multigrid_coarse_dslash_wide writes E * vol outputs (one per coarse
    // component), not vol: sizing this grid by `sites` alone launched only
    // the first `sites` global indices, i.e. component 0 of every applied
    // field; components 1..e-1 kept uninitialized cudaMalloc memory, and
    // the contraction over all e components then produced randomized
    // ~1/e-magnitude q values (L8 A/B galerkin 8.079e-01, 2026-12-13).
    const int dslash_blocks =
        static_cast<int>((sites * e + threads - 1) / threads);
    constexpr int kContractTile = (sizeof(LatticeComplex<T>) <= 8) ? 8 : 4;
    const int contract_runs_shared = static_cast<int>(
        (kContractTile * kQudaSetupRuns * e + kContractTile * E * e +
         e * kQudaSetupRuns) * sizeof(LatticeComplex<T>));
    // The contraction's shared layout is fixed at its compile-time run
    // chunk (keep kRunChunk in sync with multigrid_quda_center_contract_runs),
    // so the request does not depend on the group size.
    constexpr int kContractRunChunk = 16;  // sync with the kernel
    const int contract_shared = static_cast<int>(
        (kContractTile * kContractRunChunk * e + kContractTile * E * e +
         e * kContractRunChunk) * sizeof(LatticeComplex<T>));
    if (contract_runs_shared > 48 * 1024) {
      static bool shared_limit_set = false;
      if (!shared_limit_set) {
        checkCudaErrors(cudaFuncSetAttribute(
            multigrid_quda_center_contract_runs<T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            contract_runs_shared));
        shared_limit_set = true;
      }
    }

    for (int probe = 0; probe < E; ++probe) {
      for (int run0 = 0; run0 < kQudaSetupRuns; run0 += run_group) {
        const int group_runs = std::min(run_group, kQudaSetupRuns - run0);
        for (int group_index = 0; group_index < group_runs; ++group_index) {
          const int run = run0 + group_index;
          auto *schur_run =
              static_cast<LatticeComplex<T> *>(schur) +
              static_cast<int64_t>(group_index) * 2 * field;
          multigrid_transition_tagged_fill<T>
              <<<fill_blocks, threads, 0, set->stream>>>(
                  src, reinterpret_cast<void *>(null_vectors_ptr),
                  static_cast<LatticeComplex<T> *>(tags_dev) +
                      static_cast<int64_t>(run) * coarse_volume,
                  E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, probe);
          multigrid_coarse_dslash_wide<T>
              <<<dslash_blocks, threads, 0, set->stream>>>(
                  schur_run, src,
                  reinterpret_cast<void *>(parent_sitting_ptr),
                  reinterpret_cast<void *>(parent_hop_nn_ptr),
                  reinterpret_cast<void *>(parent_hop_diag_ptr), e, Xf, Yf,
                  Zf, Tf);
          if (probe == 0 && run == 0 &&
              std::getenv("PYQCU_MG_TRANSITION_DEBUG") != nullptr) {
            LatticeComplex<T> probe_host[10];
            checkCudaErrors(cudaStreamSynchronize(set->stream));
            checkCudaErrors(cudaMemcpy(probe_host, src, 4 * sizeof(LatticeComplex<T>),
                                       cudaMemcpyDeviceToHost));
            checkCudaErrors(cudaMemcpy(probe_host + 4, schur_run,
                                       4 * sizeof(LatticeComplex<T>),
                                       cudaMemcpyDeviceToHost));
            // Component 1 of the applied field: the coarse wide dslash writes
            // E*vol outputs, so a grid sized by `sites` alone leaves every
            // component above 0 uninitialized (2026-12-13).
            checkCudaErrors(cudaMemcpy(probe_host + 8,
                                       static_cast<LatticeComplex<T> *>(schur_run) +
                                           static_cast<int64_t>(e) * sites,
                                       2 * sizeof(LatticeComplex<T>),
                                       cudaMemcpyDeviceToHost));
            std::fprintf(stderr,
                         "PYQCU::CUDA::MG_TRANSITION_DEBUG: src0=(%.6f,%.6f) "
                         "src1=(%.6f,%.6f) schur0=(%.6f,%.6f) schur1=(%.6f,%.6f) "
                         "schur_c1_0=(%.6f,%.6f) schur_c1_1=(%.6f,%.6f)\n",
                         (double)probe_host[0].real(), (double)probe_host[0].imag(),
                         (double)probe_host[1].real(), (double)probe_host[1].imag(),
                         (double)probe_host[4].real(), (double)probe_host[4].imag(),
                         (double)probe_host[5].real(), (double)probe_host[5].imag(),
                         (double)probe_host[8].real(), (double)probe_host[8].imag(),
                         (double)probe_host[9].real(), (double)probe_host[9].imag());
            std::fflush(stderr);
          }
        }
        multigrid_quda_center_contract_runs<T>
            <<<static_cast<unsigned int>(coarse_volume), threads,
               contract_shared, set->stream>>>(
                static_cast<LatticeComplex<T> *>(q_dev) +
                    static_cast<int64_t>(run0) * E * E * coarse_volume,
                schur, reinterpret_cast<void *>(null_vectors_ptr), E, e,
                group_runs, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, 0, probe);
      }
    }
    checkCudaErrors(cudaStreamSynchronize(set->stream));

    // ---- device demultiplexing (opt-in, PYQCU_MG_DEMUX_GPU=1) ----
    if (std::getenv("PYQCU_MG_DEMUX_GPU") != nullptr) {
      int *demux_status = nullptr;
      checkCudaErrors(cudaMallocAsync(&demux_status, sizeof(int), set->stream));
      checkCudaErrors(cudaMemsetAsync(demux_status, 0, sizeof(int), set->stream));
      const size_t demux_shared =
          ((3 * 33 * sizeof(int) + 15) / 16) * 16 +
          33 * 33 * sizeof(double2) + 33 * 33 * sizeof(double2);
      const int demux_threads = std::min(1024, std::max(1, E * E));
      multigrid_quda_demux<T>
          <<<static_cast<unsigned int>(coarse_volume), demux_threads,
             demux_shared, set->stream>>>(
              sitting, hop_nn, hop_diag, q_dev, tags_dev, demux_status, E,
              Xc, Yc, Zc, Tc, 1);
      checkCudaErrors(cudaGetLastError());
      int host_status = 0;
      checkCudaErrors(cudaMemcpyAsync(&host_status, demux_status, sizeof(int),
                                      cudaMemcpyDeviceToHost, set->stream));
      checkCudaErrors(cudaStreamSynchronize(set->stream));
      checkCudaErrors(cudaFreeAsync(demux_status, set->stream));
      status = host_status == 0 ? 0 : 8;
      release();
      return status;
    }

    // ---- host demultiplexing (same 33-shift fit as the tagged setup) ----
    std::vector<LatticeComplex<T>> q_host(static_cast<size_t>(q_entries));
    checkCudaErrors(cudaMemcpy(q_host.data(), q_dev,
                               q_host.size() * sizeof(LatticeComplex<T>),
                               cudaMemcpyDeviceToHost));
    if (std::getenv("PYQCU_MG_TRANSITION_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "PYQCU::CUDA::MG_TRANSITION_DEBUG: E=%d e=%d Xf=%d Yf=%d "
                   "Zf=%d Tf=%d Xc=%d Yc=%d Zc=%d Tc=%d q0=(%.6f,%.6f) "
                   "q1=(%.6f,%.6f) tags0=(%.6f,%.6f)\n",
                   E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc,
                   (double)q_host[0].real(), (double)q_host[0].imag(),
                   (double)q_host[1].real(), (double)q_host[1].imag(),
                   tags_host[0].real(), tags_host[0].imag());
      // q layout is ((run*E + out)*E + in)*coarse_volume + site, so the
      // in/out strides are coarse_volume and E*coarse_volume.  The earlier
      // print used E*coarse_volume / E*E*coarse_volume, which selects
      // (out=1,in=0) and run=1 -- the "q01/q10/q11" labels were wrong and
      // made a correct contraction look transposed (2026-12-13).
      std::fprintf(stderr,
                   "PYQCU::CUDA::MG_TRANSITION_DEBUG: q00=(%.6f,%.6f) "
                   "q01=(%.6f,%.6f) q10=(%.6f,%.6f) q11=(%.6f,%.6f)\n",
                   (double)q_host[0].real(), (double)q_host[0].imag(),
                   (double)q_host[(size_t)coarse_volume].real(),
                   (double)q_host[(size_t)coarse_volume].imag(),
                   (double)q_host[(size_t)E * coarse_volume].real(),
                   (double)q_host[(size_t)E * coarse_volume].imag(),
                   (double)q_host[(size_t)(E + 1) * coarse_volume].real(),
                   (double)q_host[(size_t)(E + 1) * coarse_volume].imag());
      std::fflush(stderr);
    }
    const size_t coarse = static_cast<size_t>(coarse_volume);
    std::vector<LatticeComplex<T>> w_sit(static_cast<size_t>(E) * E * coarse);
    std::vector<LatticeComplex<T>> w_nn(static_cast<size_t>(8) * E * E * coarse);
    std::vector<LatticeComplex<T>> w_dg(static_cast<size_t>(24) * E * E * coarse,
                                        LatticeComplex<T>(0, 0));
    const int coarse_dims[4] = {Xc, Yc, Zc, Tc};
    std::atomic<int> assembly_error{0};
    auto assemble_sites = [&](int64_t begin, int64_t end) {
      std::vector<int> target_index(33);
      std::vector<int64_t> targets;
      std::vector<int> multiplicity;
      for (int64_t c = begin; c < end; ++c) {
        if (assembly_error.load() != 0) return;
        int center[4];
        int64_t rest = c;
        center[3] = static_cast<int>(rest % Tc);
        rest /= Tc;
        center[2] = static_cast<int>(rest % Zc);
        rest /= Zc;
        center[1] = static_cast<int>(rest % Yc);
        center[0] = static_cast<int>(rest / Yc);
        targets.clear();
        multiplicity.clear();
        for (int s = 0; s < 33; ++s) {
          int64_t target = 0;
          for (int dim = 0; dim < 4; ++dim) {
            const int coord = (center[dim] + kQudaSetupShifts[s][dim] +
                               coarse_dims[dim]) %
                              coarse_dims[dim];
            target = target * coarse_dims[dim] + coord;
          }
          int slot = -1;
          for (size_t k = 0; k < targets.size(); ++k) {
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
          target_index[s] = slot;
          multiplicity[slot] += 1;
        }
        const int nb = static_cast<int>(targets.size());
        std::vector<std::complex<double>> normal(
            static_cast<size_t>(nb) * nb, 0.0);
        for (int r = 0; r < kQudaSetupRuns; ++r) {
          for (int a = 0; a < nb; ++a) {
            const std::complex<double> ra =
                tags_host[static_cast<size_t>(r) * coarse_volume + targets[a]];
            for (int b = 0; b < nb; ++b) {
              const std::complex<double> rb =
                  tags_host[static_cast<size_t>(r) * coarse_volume + targets[b]];
              normal[static_cast<size_t>(a) * nb + b] += std::conj(ra) * rb;
            }
          }
        }
        if (!quda_setup_cholesky(normal.data(), nb)) {
          assembly_error.store(8);
          return;
        }
        std::vector<std::complex<double>> rhs(
            static_cast<size_t>(nb) * E * E);
        for (int r = 0; r < kQudaSetupRuns; ++r) {
          for (int out = 0; out < E; ++out) {
            for (int in = 0; in < E; ++in) {
              const size_t q_index =
                  ((static_cast<size_t>(r) * E + out) * E + in) *
                      coarse_volume + c;
              const LatticeComplex<T> qv = q_host[q_index];
              const std::complex<double> qd(qv.real(), qv.imag());
              for (int a = 0; a < nb; ++a) {
                const std::complex<double> ra =
                    tags_host[static_cast<size_t>(r) * coarse_volume +
                              targets[a]];
                rhs[static_cast<size_t>(a) * E * E + out * E + in] +=
                    std::conj(ra) * qd;
              }
            }
          }
        }
        std::vector<std::complex<double>> column(static_cast<size_t>(nb));
        for (int out = 0; out < E; ++out) {
          for (int in = 0; in < E; ++in) {
            for (int a = 0; a < nb; ++a)
              column[a] = rhs[static_cast<size_t>(a) * E * E + out * E + in];
            quda_setup_cholesky_solve(normal.data(), nb, column.data());
            for (int s = 0; s < 33; ++s) {
              const int slot = target_index[s];
              const double share = 1.0 / multiplicity[slot];
              const std::complex<double> yv = column[slot] * share;
              const LatticeComplex<T> value(static_cast<T>(yv.real()),
                                            static_cast<T>(yv.imag()));
              if (s == 0) {
                w_sit[(static_cast<size_t>(out) * E + in) * coarse + c] =
                    value;
              } else if (s <= 8) {
                const int raw = s - 1;
                const int dim = raw / 2;
                const int negative = raw % 2;
                const size_t direction =
                    static_cast<size_t>((negative == 0 ? 0 : 1) * 4 + dim);
                w_nn[(direction * E * E + static_cast<size_t>(out) * E + in) *
                         coarse + c] = value;
              } else {
                const int raw = s - 9;
                const int pair = raw / 4;
                const int encoding = raw % 4;
                const int combination = encoding == 0 ? 0
                                       : encoding == 1 ? 3
                                       : encoding == 2 ? 1 : 2;
                const size_t direction =
                    static_cast<size_t>(combination * 6 + pair);
                w_dg[(direction * E * E + static_cast<size_t>(out) * E + in) *
                         coarse + c] = value;
              }
            }
          }
        }
      }
    };
    {
      unsigned int workers = std::thread::hardware_concurrency();
      if (const char *env = std::getenv("PYQCU_MG_STENCIL_HOST_THREADS")) {
        const int parsed = std::atoi(env);
        workers = parsed > 0 ? static_cast<unsigned int>(parsed) : 1u;
      }
      workers = std::min<unsigned int>(std::max<unsigned int>(workers, 1u), 8u);
      const int64_t chunk =
          (static_cast<int64_t>(coarse_volume) + workers - 1) / workers;
      std::vector<std::thread> pool;
      for (unsigned int w = 1; w < workers; ++w) {
        const int64_t begin = std::min<int64_t>(coarse_volume, chunk * w);
        const int64_t end = std::min<int64_t>(coarse_volume, chunk * (w + 1));
        if (begin < end) pool.emplace_back(assemble_sites, begin, end);
      }
      assemble_sites(0, std::min<int64_t>(coarse_volume, chunk));
      for (auto &worker : pool) worker.join();
    }
    if (assembly_error.load() != 0) {
      status = 8;
    } else {
      checkCudaErrors(cudaMemcpyAsync(sitting, w_sit.data(),
                                      w_sit.size() * sizeof(LatticeComplex<T>),
                                      cudaMemcpyHostToDevice, set->stream));
      checkCudaErrors(cudaMemcpyAsync(hop_nn, w_nn.data(),
                                      w_nn.size() * sizeof(LatticeComplex<T>),
                                      cudaMemcpyHostToDevice, set->stream));
      checkCudaErrors(cudaMemcpyAsync(hop_diag, w_dg.data(),
                                      w_dg.size() * sizeof(LatticeComplex<T>),
                                      cudaMemcpyHostToDevice, set->stream));
      checkCudaErrors(cudaStreamSynchronize(set->stream));
      status = 0;
    }
  } catch (...) {
    status = 2;
  }
  release();
  return status;
}

// SPECIALIZATION-NOTE (production local stencil builder, 2026-12-18):
// This is the in-run/cache stencil builder used by qcu-mg.  It splits into
// two implementations:
//   * `PYQCU_MG_QUDA_SETUP` set: delegates to launch_multigrid_quda_setup
//     (tagged 33-run exact Galerkin scheme; checked before the window checks
//     because the tagged path does not need the 3*b+2 probe window);
//   * default: full-extent periodic local patch builder.  The patch spans the
//     full local extent in every phased direction, so one patch-wide S*V per
//     probe is exact for every local block; the 33-slot block reduction stays
//     per coarse site.  It requires process-grid 1x1x1x1 (independent per-rank
//     patches allowed; returns 6 otherwise), coarse extents dividing fine
//     extents, `window >= max(3*b+2)` and `batch_size` in [1,64].  The host
//     batches `batch_size` probes, retrying with smaller K on device OOM;
//     L48 16 GB DCU needs batch 1-4 to avoid ~21 GiB src/schur batches
//     (see AGENTS.md / docs/kunshan... benchmark notes).  `E=20` mg_best
//     default uses the same layout/values as the tagged builder up to
//     roundoff; both write `sit/hop_nn/hop_diag` in the wide-stencil layout.
template <typename T>
int launch_multigrid_build_stencil_local(
    void *sitting, void *hop_nn, void *hop_diag, long long null_vectors_ptr,
    long long gauge_ptr, long long clover_even_ptr,
    long long clover_odd_ptr, long long clover_even_inv_ptr,
    long long clover_odd_inv_ptr, long long set_ptrs_ptr,
    long long params_ptr, int E, int e, int Xf, int Yf, int Zf, int Tf,
    int Xc, int Yc, int Zc, int Tc, int window, int batch_size,
    long long null_vectors_left_ptr = 0) {
  if (sitting == nullptr || hop_nn == nullptr || hop_diag == nullptr ||
      null_vectors_ptr == 0 || gauge_ptr == 0 || clover_even_ptr == 0 ||
      clover_odd_ptr == 0 || clover_even_inv_ptr == 0 ||
      clover_odd_inv_ptr == 0 || set_ptrs_ptr == 0 || params_ptr == 0 ||
      E <= 0 || e != _LAT_SC_ || Xf <= 0 || Yf <= 0 || Zf <= 0 || Tf <= 0 ||
      Xc <= 0 || Yc <= 0 || Zc <= 0 || Tc <= 0 || Xf % Xc || Yf % Yc ||
      Zf % Zc || Tf % Tc || batch_size <= 0 || batch_size > 64) {
    return 1;
  }
  // The tagged-source Galerkin path does not use the probe window, so it must
  // branch before the window-size checks below (a 4^4 lattice with block
  // extent 2 fails 3*b+2 <= L and would otherwise return 1).
  if (std::getenv("PYQCU_MG_QUDA_SETUP") != nullptr) {
    return launch_multigrid_quda_setup<T>(
        sitting, hop_nn, hop_diag, null_vectors_ptr, null_vectors_left_ptr,
        gauge_ptr, clover_even_ptr, clover_odd_ptr, clover_even_inv_ptr,
        clover_odd_inv_ptr, set_ptrs_ptr, params_ptr, E, e, Xf, Yf, Zf, Tf,
        Xc, Yc, Zc, Tc, batch_size);
  }
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  // Legacy MG uses parity-compressed time, so a valid production hierarchy
  // commonly has bt == 1 while the spatial block extents are still two.
  if (bx < 1 || by < 1 || bz < 1 || bt < 1) return 1;
  const int required_window = std::max(
      std::max(3 * bx + 2, 3 * by + 2),
      std::max(3 * bz + 2, 3 * bt + 2));
  if (window < required_window) return 1;
  if (3 * bx + 2 > Xf || 3 * by + 2 > Yf || 3 * bz + 2 > Zf ||
      3 * bt + 2 > Tf) {
    return 1;
  }
  auto *params = reinterpret_cast<int *>(params_ptr);
  auto *set_ptrs = reinterpret_cast<long long *>(set_ptrs_ptr);
  auto *set = reinterpret_cast<LatticeSet<T> *>(set_ptrs[params[_SET_INDEX_]]);
  // The local stencil operates on an explicitly gathered periodic patch and
  // never enters a distributed halo path. A process-grid of 1x1x1x1 is the
  // actual safety condition; MPI_COMM_WORLD may still contain multiple ranks
  // when each rank owns an independent patch.
  if (set == nullptr || set->host_params[_GRID_X_] != 1 ||
      set->host_params[_GRID_Y_] != 1 ||
      set->host_params[_GRID_Z_] != 1 || set->host_params[_GRID_T_] != 1 ||
      set->host_params[_LAT_X_] != Xf || set->host_params[_LAT_Y_] != Yf ||
      set->host_params[_LAT_Z_] != Zf || set->host_params[_LAT_T_] != Tf) {
    return 6;
  }
  // ---- Patch-wide S*V + 33-slot block reduction -----------------------
  // The historical builder gathered a (3*block+3)^3 x Tf window around every
  // coarse site and re-applied the two-hop Schur operator to each window.
  // Adjacent windows overlap almost completely, so that path did roughly
  // (3*block/2)^3 times the necessary fine dslash work and dominated the L24
  // setup (187 s for 12 probes).  The patch is itself a periodic box that
  // spans the full extent in every phased direction, so one patch-wide S*V
  // per probe is exact for every published local block: patch-edge blocks
  // live only in the halo, and the distributed writer publishes the local
  // slab (see _asset_patch_view in _distributed_mg_cache.py).  Only the
  // 33-slot block reduction stays per coarse site.
  const bool build_phase = !hop_signs_trivial(set->host_params);
  const int W0 = Xf;
  const int W1 = Yf;
  const int W2 = Zf;
  const int W3 = Tf;
  const int64_t local_sites =
      static_cast<int64_t>(W0) * W1 * W2 * W3;
  const int64_t field_stride = 2 * e * local_sites;
  const int64_t coarse_count = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const bool progress = std::getenv("PYQCU_MG_BUILD_PROGRESS") != nullptr;
  const auto progress_start = std::chrono::steady_clock::now();
  auto last_progress = progress_start;

  int local_params[_HOP_PARAMS_SIZE_];
  std::copy(set->host_params, set->host_params + _HOP_PARAMS_SIZE_,
            local_params);
  local_params[_LAT_X_] = W0;
  local_params[_LAT_Y_] = W1;
  local_params[_LAT_Z_] = W2;
  // wilson_dslash consumes the already parity-compressed time extent in
  // LatticeSet::host_params; the patch W3 is that extent, not a full
  // physical time dimension that should be halved again.
  local_params[_LAT_T_] = W3;
  local_params[_LAT_XYZT_] = W0 * W1 * W2 * W3;
  local_params[_GRID_X_] = local_params[_GRID_Y_] = 1;
  local_params[_GRID_Z_] = local_params[_GRID_T_] = 1;
  local_params[_NODE_RANK_] = 0;
  local_params[_NODE_SIZE_] = 1;
  local_params[_DAGGER_] = _NO_USE_;
  constexpr int source_parity = _EVEN_;
  constexpr int target_parity = _ODD_;
  const int64_t parity_field = static_cast<int64_t>(e) * local_sites;
  int parity_params[_HOP_PARAMS_SIZE_];
  std::copy(local_params, local_params + _HOP_PARAMS_SIZE_, parity_params);
  // LatticeCloverBistabCg::dslash performs the first compact hop with the
  // even (0) Wilson parameters and the second with odd (1) parameters.
  parity_params[_PARITY_] = source_parity;
  local_params[_PARITY_] = target_parity;

  void *source = nullptr;
  void *even_dslash = nullptr;
  void *even_inverse = nullptr;
  void *schur = nullptr;
  void *device_centers = nullptr;
  int *device_params_other = nullptr;
  int *device_params_target = nullptr;
  checkCudaErrors(cudaMallocAsync(
      &source, static_cast<size_t>(field_stride) * sizeof(LatticeComplex<T>),
      set->stream));
  checkCudaErrors(cudaMallocAsync(
      &even_dslash, static_cast<size_t>(field_stride) *
                        sizeof(LatticeComplex<T>), set->stream));
  checkCudaErrors(cudaMallocAsync(
      &even_inverse, static_cast<size_t>(field_stride) *
                         sizeof(LatticeComplex<T>), set->stream));
  checkCudaErrors(cudaMallocAsync(
      &schur, static_cast<size_t>(field_stride) * sizeof(LatticeComplex<T>),
      set->stream));
  checkCudaErrors(cudaMallocAsync(
      &device_centers, 4 * sizeof(int), set->stream));
  checkCudaErrors(cudaMallocAsync(
      &device_params_other, _HOP_PARAMS_SIZE_ * sizeof(int), set->stream));
  checkCudaErrors(cudaMallocAsync(
      &device_params_target, _HOP_PARAMS_SIZE_ * sizeof(int), set->stream));
  const int zero_centers[4] = {0, 0, 0, 0};
  checkCudaErrors(cudaMemcpyAsync(device_centers, zero_centers,
                                  4 * sizeof(int), cudaMemcpyHostToDevice,
                                  set->stream));
  checkCudaErrors(cudaMemcpyAsync(device_params_other, parity_params,
                                  _HOP_PARAMS_SIZE_ * sizeof(int),
                                  cudaMemcpyHostToDevice, set->stream));
  checkCudaErrors(cudaMemcpyAsync(device_params_target, local_params,
                                  _HOP_PARAMS_SIZE_ * sizeof(int),
                                  cudaMemcpyHostToDevice, set->stream));

  const int threads = set->blockDim.x;
  const int dslash_blocks =
      static_cast<int>((local_sites + threads - 1) / threads);
  const int fill_blocks =
      static_cast<int>((local_sites * e + threads - 1) / threads);
  const T kappa2 = set->kappa() * set->kappa();
  for (int probe = 0; probe < E; ++probe) {
    if (progress) {
      const auto now = std::chrono::steady_clock::now();
      if (probe == 0 || now - last_progress >= std::chrono::seconds(30)) {
        const double elapsed = std::chrono::duration<double>(
            now - progress_start).count();
        std::fprintf(stderr,
                     "PYQCU::CUDA::MG_SETUP: stencil probe=%d/%d elapsed=%.3fs "
                     "patch=%lld\n",
                     probe, E, elapsed,
                     static_cast<long long>(local_sites));
        std::fflush(stderr);
        last_progress = now;
      }
    }
    multigrid_patch_fill_source<T>
        <<<fill_blocks, threads, 0, set->stream>>>(
            source, reinterpret_cast<void *>(null_vectors_ptr), E, e,
            Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, source_parity, probe);
    if (build_phase) {
      wilson_dslash<T, false, true><<<dslash_blocks, threads, 0, set->stream>>>(
          reinterpret_cast<void *>(gauge_ptr),
          static_cast<LatticeComplex<T> *>(source) +
              source_parity * parity_field,
          static_cast<LatticeComplex<T> *>(even_dslash) +
              source_parity * parity_field,
          device_params_other, nullptr, false);
    } else {
      wilson_dslash<T, false, false><<<dslash_blocks, threads, 0, set->stream>>>(
          reinterpret_cast<void *>(gauge_ptr),
          static_cast<LatticeComplex<T> *>(source) +
              source_parity * parity_field,
          static_cast<LatticeComplex<T> *>(even_dslash) +
              source_parity * parity_field,
          device_params_other, nullptr, false);
    }
    const int64_t onsite_values = local_sites * 12;
    multigrid_local_onsite_inverse<T>
        <<<(onsite_values + threads - 1) / threads, threads, 0,
            set->stream>>>(
            even_dslash, even_inverse,
            reinterpret_cast<void *>(clover_even_inv_ptr),
            static_cast<int *>(device_centers), source_parity,
            Xf, Yf, Zf, Tf, W0, W1, W2, W3, bx, by, bz, bt, 1);
    if (build_phase) {
      wilson_dslash<T, false, true><<<dslash_blocks, threads, 0, set->stream>>>(
          reinterpret_cast<void *>(gauge_ptr),
          static_cast<LatticeComplex<T> *>(even_inverse) +
              source_parity * parity_field,
          static_cast<LatticeComplex<T> *>(schur) +
              source_parity * parity_field,
          device_params_target, nullptr, false);
    } else {
      wilson_dslash<T, false, false><<<dslash_blocks, threads, 0, set->stream>>>(
          reinterpret_cast<void *>(gauge_ptr),
          static_cast<LatticeComplex<T> *>(even_inverse) +
              source_parity * parity_field,
          static_cast<LatticeComplex<T> *>(schur) +
              source_parity * parity_field,
          device_params_target, nullptr, false);
    }
    multigrid_local_onsite_subtract<T>
        <<<(onsite_values + threads - 1) / threads, threads, 0,
            set->stream>>>(
            source, reinterpret_cast<void *>(clover_odd_ptr), schur,
            static_cast<int *>(device_centers), source_parity, kappa2,
            Xf, Yf, Zf, Tf, W0, W1, W2, W3, bx, by, bz, bt, 1);
    multigrid_patch_restrict_stencil<T>
        <<<static_cast<unsigned int>(coarse_count), threads, 0,
            set->stream>>>(
            sitting, hop_nn, hop_diag, schur,
            reinterpret_cast<void *>(null_vectors_ptr),
            reinterpret_cast<void *>(null_vectors_left_ptr), E, e,
            Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, bx, by, bz, bt,
            source_parity, probe);
    checkCudaErrors(cudaGetLastError());
  }
  checkCudaErrors(cudaStreamSynchronize(set->stream));
  checkCudaErrors(cudaFreeAsync(device_params_target, set->stream));
  checkCudaErrors(cudaFreeAsync(device_params_other, set->stream));
  checkCudaErrors(cudaFreeAsync(device_centers, set->stream));
  checkCudaErrors(cudaFreeAsync(schur, set->stream));
  checkCudaErrors(cudaFreeAsync(even_inverse, set->stream));
  checkCudaErrors(cudaFreeAsync(even_dslash, set->stream));
  checkCudaErrors(cudaFreeAsync(source, set->stream));
  return 0;
}
} // namespace qcu

extern "C" int applyMultigridLocalOrthogonalizeQcu(
    long long _flat_in, long long _blocked_out, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int data_type) {
  try {
    cudaDeviceSynchronize();
    int status = 5;
    if (data_type == _LAT_C64_) {
      status = qcu::launch_multigrid_local_orthogonalize_cgs2<float>(
          reinterpret_cast<void *>(_flat_in),
          reinterpret_cast<void *>(_blocked_out), E, e, Xf, Yf, Zf, Tf,
          Xc, Yc, Zc, Tc);
    } else if (data_type == _LAT_C128_) {
      status = qcu::launch_multigrid_local_orthogonalize_cgs2<double>(
          reinterpret_cast<void *>(_flat_in),
          reinterpret_cast<void *>(_blocked_out), E, e, Xf, Yf, Zf, Tf,
          Xc, Yc, Zc, Tc);
    }
    cudaDeviceSynchronize();
    return status;
  } catch (...) {
    cudaDeviceSynchronize();
    return 2;
  }
}

extern "C" int applyMultigridBuildNullVectorsQcu(
    long long _blocked_out, long long _gauge, long long _clover_even,
    long long _clover_odd, long long _clover_even_inv,
    long long _clover_odd_inv, long long _set_ptrs, long long _params, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int nv_iters, unsigned long long seed, double nv_tol) {
  try {
    cudaDeviceSynchronize();
    const int *params = reinterpret_cast<const int *>(_params);
    if (params == nullptr) return 1;
    int status = 5;
    if (params[_DATA_TYPE_] == _LAT_C64_) {
      status = qcu::launch_multigrid_build_null_vectors<float>(
          reinterpret_cast<void *>(_blocked_out), _gauge, _clover_even,
          _clover_odd, _clover_even_inv, _clover_odd_inv, _set_ptrs, _params,
          E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, nv_iters, seed, nv_tol);
    } else if (params[_DATA_TYPE_] == _LAT_C128_) {
      status = qcu::launch_multigrid_build_null_vectors<double>(
          reinterpret_cast<void *>(_blocked_out), _gauge, _clover_even,
          _clover_odd, _clover_even_inv, _clover_odd_inv, _set_ptrs, _params,
          E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, nv_iters, seed, nv_tol);
    }
    cudaDeviceSynchronize();
    return status;
  } catch (...) {
    cudaDeviceSynchronize();
    return 2;
  }
}

extern "C" int applyMultigridBuildTransitionStencilQcu(
    long long _sitting, long long _hop_nn, long long _hop_diag,
    long long _null_vectors, long long _parent_sitting,
    long long _parent_hop_nn, long long _parent_hop_diag,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int batch_size) {
  try {
    cudaDeviceSynchronize();
    const int *params = reinterpret_cast<const int *>(_params);
    if (params == nullptr) return 1;
    int status = 5;
    if (params[_DATA_TYPE_] == _LAT_C64_) {
      status = qcu::launch_multigrid_transition_setup<float>(
          reinterpret_cast<void *>(_sitting),
          reinterpret_cast<void *>(_hop_nn),
          reinterpret_cast<void *>(_hop_diag), _null_vectors, _parent_sitting,
          _parent_hop_nn, _parent_hop_diag, _set_ptrs, _params, E, e, Xf, Yf,
          Zf, Tf, Xc, Yc, Zc, Tc, batch_size);
    } else if (params[_DATA_TYPE_] == _LAT_C128_) {
      status = qcu::launch_multigrid_transition_setup<double>(
          reinterpret_cast<void *>(_sitting),
          reinterpret_cast<void *>(_hop_nn),
          reinterpret_cast<void *>(_hop_diag), _null_vectors, _parent_sitting,
          _parent_hop_nn, _parent_hop_diag, _set_ptrs, _params, E, e, Xf, Yf,
          Zf, Tf, Xc, Yc, Zc, Tc, batch_size);
    }
    cudaDeviceSynchronize();
    return status;
  } catch (...) {
    cudaDeviceSynchronize();
    return 2;
  }
}

extern "C" int applyMultigridBuildStencilLocalQcu(
    long long _sitting, long long _hop_nn, long long _hop_diag,
    long long _null_vectors, long long _gauge, long long _clover_even,
    long long _clover_odd, long long _clover_even_inv,
    long long _clover_odd_inv, long long _set_ptrs, long long _params, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int window, int batch_size, long long _null_vectors_left) {
  try {
    cudaDeviceSynchronize();
    const int *params = reinterpret_cast<const int *>(_params);
    if (params == nullptr) return 1;
    int status = 5;
    if (params[_DATA_TYPE_] == _LAT_C64_) {
      status = qcu::launch_multigrid_build_stencil_local<float>(
          reinterpret_cast<void *>(_sitting), reinterpret_cast<void *>(_hop_nn),
          reinterpret_cast<void *>(_hop_diag), _null_vectors, _gauge,
          _clover_even, _clover_odd, _clover_even_inv, _clover_odd_inv,
          _set_ptrs, _params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window,
          batch_size, _null_vectors_left);
    } else if (params[_DATA_TYPE_] == _LAT_C128_) {
      status = qcu::launch_multigrid_build_stencil_local<double>(
          reinterpret_cast<void *>(_sitting), reinterpret_cast<void *>(_hop_nn),
          reinterpret_cast<void *>(_hop_diag), _null_vectors, _gauge,
          _clover_even, _clover_odd, _clover_even_inv, _clover_odd_inv,
          _set_ptrs, _params, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, window,
          batch_size, _null_vectors_left);
    }
    cudaDeviceSynchronize();
    return status;
  } catch (...) {
    cudaDeviceSynchronize();
    return 2;
  }
}
