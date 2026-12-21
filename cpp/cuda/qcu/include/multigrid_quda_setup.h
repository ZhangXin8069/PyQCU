#ifndef _MULTIGRID_QUDA_SETUP_H
#define _MULTIGRID_QUDA_SETUP_H

// Exact Galerkin assembly for the CUDA/DCU Legacy-MG coarse operator
// (PYQCU_MG_QUDA_SETUP=1).
//
// The fine MG operator is the even-odd Schur complement of the clover Wilson
// matrix,
//     S = A_oo - kappa^2 D_oe A_ee^{-1} D_eo,
// acting on one parity-compressed 12-component field (see
// LatticeCloverBistabCg::dslash and LatticeCloverMultigrid).  The coarse
// operator used by multigrid_coarse_dslash_wide is the exact Galerkin product
//
//   W_s(c)[i,j] = sum_{x in block(c)} P_i^dag(x) [S (P_j 1_{block(c+s)})](x)
//
// for the 33 coarse shifts s (0, +-e_d, and the 24 two-axis corners).  This
// file only provides the two vector-level kernels; the S application itself
// reuses the verified wilson_dslash / onsite pipeline.
//
// The 33 shifts are read back from a tagged ensemble instead of one masked
// source per block:
//   R_r(x) = sum_b tag_r(b) (S P_j 1_b)(x),
//   Q_r(c) = sum_{x in block c} P_i^dag(x) R_r(x),
//   Y_b(c) = sum_r pinv(N_c)[b,r] Q_r(c),        N_c[r,b] = tag_r(b).
// Contracting over the centre block before demultiplexing keeps the number of
// global S applications at RUNS * E, independent of the coarse volume.
//
// The caller stores the assembled tensors in the layout read by
// multigrid_coarse_dslash_wide (verified on 4^4 against P^dag A P at 1.7e-15):
//   sitting [out][in][c]
//   hop_nn  [pm][dir][out][in][c], pm=0 multiplies v[c+e_d], pm=1 v[c-e_d]
//   hop_diag[s1i][s2i][pair][out][in][c], s1i=0 -> +1, pairs
//   (x,y),(x,z),(x,t),(y,z),(y,t),(z,t).
// When a coarse axis has extent 2 both signs of a shift reach the same block;
// every slot of that target then carries Y_b / multiplicity so the applied sum
// recovers Y_b (the legacy builder used the same split).

#include <cuda_runtime.h>
#include <cstdint>

namespace qcu {

// Explicitly rounded complex tag product (no FMA contraction) so the contract
// stage reproduces the tagged fill kernel's float rounding bit for bit.
// DTK/AMDGPU needs the inline asm to pin the rounding order (its __fmul_rn
// wrappers were inlined as operator* by the toolchain); NVIDIA nvcc rejects
// the "v" constraint and uses standard CUDA rounding intrinsics instead.
__device__ __forceinline__ float qcu_mul_rn(float a, float b) {
#if defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)
  float r;
  asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#else
  return __fmul_rn(a, b);
#endif
}
__device__ __forceinline__ double qcu_mul_rn(double a, double b) {
  return __dmul_rn(a, b);
}
__device__ __forceinline__ float qcu_add_rn(float a, float b) {
#if defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)
  float r;
  asm("v_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#else
  return __fadd_rn(a, b);
#endif
}
__device__ __forceinline__ double qcu_add_rn(double a, double b) {
  return __dadd_rn(a, b);
}
__device__ __forceinline__ float qcu_sub_rn(float a, float b) {
#if defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)
  float r;
  asm("v_sub_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
#else
  return __fsub_rn(a, b);
#endif
}
__device__ __forceinline__ double qcu_sub_rn(double a, double b) {
  return __dsub_rn(a, b);
}
__device__ __forceinline__ float qcu_fma_rn(float a, float b, float c) {
#if defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)
  float r;
  asm("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
  return r;
#else
  return __fmaf_rn(a, b, c);
#endif
}
__device__ __forceinline__ double qcu_fma_rn(double a, double b, double c) {
  return __fma_rn(a, b, c);
}
template <typename T>
__device__ __forceinline__ LatticeComplex<T>
qcu_tag_product(const LatticeComplex<T> &a, const LatticeComplex<T> &b) {
  const T ayby = qcu_mul_rn(a.imag(), b.imag());
  const T aybx = qcu_mul_rn(a.imag(), b.real());
  const T real = qcu_fma_rn(a.real(), b.real(), -ayby);
  const T imag = qcu_fma_rn(a.real(), b.imag(), aybx);
  return LatticeComplex<T>(real, imag);
}

// Same blocked layout as multigrid_null_index in multigrid.cu:
// [E][e][Xc][bx][Yc][by][Zc][bz][Tc][bt].  Duplicated here because this header
// is included before that helper is defined.
__device__ inline std::size_t quda_setup_null_index(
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

// ---------------------------------------------------------------------------
// Source fill: null vector column `probe`, weighted by the complex tag of the
// coarse block that contains each site.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void multigrid_quda_tagged_fill(
    void *patch_source, const void *null_vectors, const void *tags,
    int E, int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
    int Tc, int parity, int probe) {
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t local_site = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
  if (local_site >= sites) return;
  int64_t rest = local_site;
  const int t = static_cast<int>(rest % Tf);
  rest /= Tf;
  const int z = static_cast<int>(rest % Zf);
  rest /= Zf;
  const int y = static_cast<int>(rest % Yf);
  const int x = static_cast<int>(rest / Yf);
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int64_t coarse_site =
      ((static_cast<int64_t>(x / bx) * Yc + y / by) * Zc + z / bz) * Tc +
      t / bt;
  const LatticeComplex<T> tag =
      static_cast<const LatticeComplex<T> *>(tags)[coarse_site];
  // One thread per site decodes the geometry once and loops over the e
  // components.  quda_setup_null_index places component c at offset
  // c * sites from component 0, so compute the base once.  Consecutive
  // threads then write consecutive sites of each (parity, component) plane
  // (coalesced) instead of striding by `sites` across components.
  const std::size_t base_index = quda_setup_null_index(
      probe, 0, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  for (int component = 0; component < e; ++component) {
    const std::size_t null_index =
        base_index + static_cast<std::size_t>(component) * sites;
    const int64_t destination =
        (static_cast<int64_t>(parity) * e + component) * sites + local_site;
    static_cast<LatticeComplex<T> *>(patch_source)[destination] =
        static_cast<const LatticeComplex<T> *>(null_vectors)[null_index] * tag;
  }
}

// ---------------------------------------------------------------------------
// Untagged probe source fill: copy null-vector column `probe` into the
// standard [component][site] layout of one parity slot.  The tagged Wilson
// dslash multiplies this field by the per-coarse-block tag on the fly, so the
// 33 tagged copies of the source do not have to be materialised.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void multigrid_quda_probe_fill(
    void *src_field, const void *null_vectors, int e, int Xf, int Yf, int Zf,
    int Tf, int Xc, int Yc, int Zc, int Tc, int parity, int probe) {
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t local_site = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
  if (local_site >= sites) return;
  int64_t rest = local_site;
  const int t = static_cast<int>(rest % Tf);
  rest /= Tf;
  const int z = static_cast<int>(rest % Zf);
  rest /= Zf;
  const int y = static_cast<int>(rest % Yf);
  const int x = static_cast<int>(rest / Yf);
  const std::size_t base_index = quda_setup_null_index(
      probe, 0, x, y, z, t, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const int64_t destination =
      static_cast<int64_t>(parity) * e * sites + local_site;
  for (int component = 0; component < e; ++component) {
    const std::size_t null_index =
        base_index + static_cast<std::size_t>(component) * sites;
    static_cast<LatticeComplex<T> *>(src_field)
        [destination + static_cast<int64_t>(component) * sites] =
            static_cast<const LatticeComplex<T> *>(null_vectors)[null_index];
  }
}

// ---------------------------------------------------------------------------
// Transpose the left null vectors from plain [out][component][site] to
// site-major [site][out][component] so the contract stage can load one
// coarse-block tile with fully coalesced 128-byte transactions.  A 32x32
// shared tile performs both the read and the write coalesced.
// ---------------------------------------------------------------------------
template <typename T>
__global__ __launch_bounds__(1024, 1)
void multigrid_quda_null_to_aos(const void *soa, void *aos, int nmid, int sites) {
  __shared__ unsigned char tile_bytes[32 * 33 * sizeof(LatticeComplex<T>)];
  LatticeComplex<T> *tile = reinterpret_cast<LatticeComplex<T> *>(tile_bytes);
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int site_l = static_cast<int>(blockIdx.x) * 32 + tx;
  const int oe_l = static_cast<int>(blockIdx.y) * 32 + ty;
  const LatticeComplex<T> *in =
      static_cast<const LatticeComplex<T> *>(soa);
  LatticeComplex<T> *out = static_cast<LatticeComplex<T> *>(aos);
  if (site_l < sites && oe_l < nmid) {
    tile[ty * 33 + tx] = in[static_cast<int64_t>(oe_l) * sites + site_l];
  }
  __syncthreads();
  const int site_w = static_cast<int>(blockIdx.x) * 32 + ty;
  const int oe_w = static_cast<int>(blockIdx.y) * 32 + tx;
  if (site_w < sites && oe_w < nmid) {
    out[static_cast<int64_t>(site_w) * nmid + oe_w] = tile[tx * 33 + ty];
  }
}

// ---------------------------------------------------------------------------
// Pack the block-diagonal odd Clover (72 entries per site) from SoA
// [row][col][site] to site-major [site][72] so the contract stage can stage a
// tile with contiguous 128-byte transactions.
// ---------------------------------------------------------------------------
template <typename T>
__global__ __launch_bounds__(256, 2)
void multigrid_quda_clover_to_aos(const void *soa, void *aos, int64_t sites) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= sites * 72) return;
  const int64_t site = index / 72;
  const int cidx = static_cast<int>(index - site * 72);
  const int blk = cidx / 36;
  const int rem = cidx - blk * 36;
  const int r6 = rem / 6;
  const int c6 = rem - r6 * 6;
  const int row = blk * 6 + r6;
  const int col = blk * 6 + c6;
  static_cast<LatticeComplex<T> *>(aos)[index] =
      static_cast<const LatticeComplex<T> *>(soa)
          [static_cast<int64_t>(row * 12 + col) * sites + site];
}

// ---------------------------------------------------------------------------
// Transition source fill: the child basis column `probe` weighted by the tag
// of the coarse block that contains each site.  Unlike the gauge-built
// tagged fill there is no parity slot: the "fine" field of a transition is
// the PARENT root's coarse field with E_parent components.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void multigrid_transition_tagged_fill(
    void *field, const void *null_vectors, const void *tags, int E_child,
    int E_parent, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
    int Tc, int probe) {
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (index >= sites * E_parent) return;
  const int component = static_cast<int>(index % E_parent);
  const int64_t local_site = index / E_parent;
  int64_t rest = local_site;
  const int t = static_cast<int>(rest % Tf);
  rest /= Tf;
  const int z = static_cast<int>(rest % Zf);
  rest /= Zf;
  const int y = static_cast<int>(rest % Yf);
  const int x = static_cast<int>(rest / Yf);
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int64_t coarse_site =
      ((static_cast<int64_t>(x / bx) * Yc + y / by) * Zc + z / bz) * Tc +
      t / bt;
  const std::size_t null_index = quda_setup_null_index(
      probe, component, x, y, z, t, E_parent, Xf, Yf, Zf, Tf, Xc, Yc, Zc,
      Tc);
  static_cast<LatticeComplex<T> *>(field)
      [static_cast<int64_t>(component) * sites + local_site] =
          static_cast<const LatticeComplex<T> *>(null_vectors)[null_index] *
          static_cast<const LatticeComplex<T> *>(tags)[coarse_site];
}

// ---------------------------------------------------------------------------
// Centre-block restriction: Q[run][out][probe][c]
//   = sum_{x in block c} P_out^dag(x) schur(x).
// ---------------------------------------------------------------------------
template <typename T>
__global__ void multigrid_quda_center_contract(
    void *q_out, const void *schur, const void *null_vectors, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity, int run, int probe) {
  extern __shared__ unsigned char shared_raw[];
  LatticeComplex<T> *partial =
      reinterpret_cast<LatticeComplex<T> *>(shared_raw);
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t coarse_site = blockIdx.x;
  if (coarse_site >= coarse_volume) return;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  int64_t value = coarse_site;
  const int ct = static_cast<int>(value % Tc);
  value /= Tc;
  const int cz = static_cast<int>(value % Zc);
  value /= Zc;
  const int cy = static_cast<int>(value % Yc);
  const int cx = static_cast<int>(value / Yc);

  for (int task = threadIdx.x; task < E * e; task += blockDim.x) {
    const int out = task / e;
    const int component = task - out * e;
    LatticeComplex<T> sum(0.0, 0.0);
    for (int dt = 0; dt < bt; ++dt) {
      for (int dz = 0; dz < bz; ++dz) {
        for (int dy = 0; dy < by; ++dy) {
          for (int dx = 0; dx < bx; ++dx) {
            const int gx = cx * bx + dx;
            const int gy = cy * by + dy;
            const int gz = cz * bz + dz;
            const int gt = ct * bt + dt;
            const int64_t local_site =
                ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * Tf + gt;
            const std::size_t null_index = quda_setup_null_index(
                out, component, gx, gy, gz, gt, e, Xf, Yf, Zf, Tf, Xc, Yc,
                Zc, Tc);
            sum += static_cast<const LatticeComplex<T> *>(null_vectors)
                       [null_index]
                       .conj() *
                   static_cast<const LatticeComplex<T> *>(schur)
                       [(static_cast<int64_t>(parity) * e + component) *
                            sites +
                        local_site];
          }
        }
      }
    }
    partial[task] = sum;
  }
  __syncthreads();
  for (int out = threadIdx.x; out < E; out += blockDim.x) {
    LatticeComplex<T> total(0.0, 0.0);
    for (int component = 0; component < e; ++component) {
      total += partial[out * e + component];
    }
    static_cast<LatticeComplex<T> *>(q_out)
        [((static_cast<int64_t>(run) * E + out) * E + probe) *
             coarse_volume +
         coarse_site] = total;
  }
}

// ---------------------------------------------------------------------------
// Batched centre-block restriction over all tagged runs of one probe.
//
// The single-run kernel above re-reads the null-vector block for every
// (run, probe): at L24 that was ~548 GB of null-vector traffic and 77% of
// the stencil wall (measured with PYQCU_MG_STENCIL_PROF).  This variant reads
// each null-vector element once per probe and contracts the `runs` applied
// fields into q[run][out][probe][c].  The out index is chunked so the shared
// partials stay small; each thread keeps `runs` accumulators in registers.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void multigrid_quda_center_contract_runs(
    void *q_out, const void *schur_batch, const void *null_vectors, int E,
    int e, int runs, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc,
    int Tc, int parity, int probe) {
  // Site-tiled contraction: both the null-vector block and the `runs`
  // applied fields are staged through shared memory tile by tile, so each
  // global value is read exactly once per probe.  (The historical single-run
  // kernel re-read the null vectors for every (run, probe): 548 GB at L24,
  // 77% of the stencil wall.  Chunking only the out index would merely trade
  // null-vector re-reads for applied-field re-reads.)
  extern __shared__ unsigned char shared_raw[];
  LatticeComplex<T> *s_shared =
      reinterpret_cast<LatticeComplex<T> *>(shared_raw);
  constexpr int kMaxRuns = 33;  // keep in sync with kQudaSetupRuns
  // c64 keeps the shared staging under 48 KB with 8 sites per tile; c128
  // halves it.  The predicate must test the COMPLEX size: sizeof(T) is 8
  // for double too, so the old `sizeof(T) <= 8` always took the 8 branch
  // and the c128 tile was silently 8 (52 KB shared, 1 block/SM) instead of
  // 4 (27.6 KB, 2 blocks/SM).  Measured at L32: both give the same 2.126 s
  // contract phase, so the tile is not what limits this kernel.
  constexpr int kTile = (sizeof(LatticeComplex<T>) <= 8) ? 8 : 4;
  // Runs per chunk.  Keeping all 33 runs in registers means 33 complex
  // accumulators per thread (66 doubles at c128), which spills to local
  // memory and turns every update into a local load/store pair: the phase
  // measured 2.34 s while its arithmetic is only ~0.05 s of MACs.
  // Chunking keeps the accumulators in registers (16 complex = 32 doubles,
  // comfortably inside the register budget).  A larger chunk also matters
  // because the null-vector staging repeats once per chunk: 16 gives 33 ->
  // 3 chunk passes instead of 5 at chunk 8.  For a given run the
  // site-summation order is unchanged, so the result is bit-identical to
  // the all-runs kernel.
  constexpr int kRunChunk = 16;
  if (runs <= 0 || runs > kMaxRuns) return;
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t coarse_site = blockIdx.x;
  if (coarse_site >= coarse_volume) return;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  int64_t value = coarse_site;
  const int ct = static_cast<int>(value % Tc);
  value /= Tc;
  const int cz = static_cast<int>(value % Zc);
  value /= Zc;
  const int cy = static_cast<int>(value % Yc);
  const int cx = static_cast<int>(value / Yc);
  const int block_volume = bx * by * bz * bt;
  const int64_t field = static_cast<int64_t>(2) * e * sites;
  LatticeComplex<T> *v_shared = s_shared + kTile * kRunChunk * e;
  LatticeComplex<T> *red_shared = v_shared + kTile * E * e;
  const int task = static_cast<int>(threadIdx.x);
  const bool active = task < E * e;
  const int out = active ? task / e : 0;
  const int component = active ? task - out * e : 0;

  // The tile is enumerated time-fastest: the fine layout has t as the
  // fastest axis, so four consecutive sites are one contiguous 32-byte run
  // and the global reads coalesce (the x-fastest enumeration used to read
  // each site as a separate 128-byte transaction).  The summation order
  // over the block changes, which only perturbs the last bits of the
  // stencil; the MG quality gate is the outer iteration count.
  const auto decode_site = [&](int site_linear, int &gx, int &gy, int &gz,
                               int &gt, int64_t &local_site) {
    const int ddt = site_linear % bt;
    int rest = site_linear / bt;
    const int ddz = rest % bz;
    rest /= bz;
    const int ddy = rest % by;
    const int ddx = rest / by;
    gx = cx * bx + ddx;
    gy = cy * by + ddy;
    gz = cz * bz + ddz;
    gt = ct * bt + ddt;
    local_site = ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * Tf + gt;
  };

  for (int run0 = 0; run0 < runs; run0 += kRunChunk) {
    const int chunk = (runs - run0 < kRunChunk) ? (runs - run0) : kRunChunk;
    // Keep every sums[] index compile-time constant (unrolled guarded
    // loops) so DTK keeps the accumulators in VGPRs instead of a private
    // stack array; the summation order is unchanged.
    LatticeComplex<T> sums[kRunChunk];
#pragma unroll
    for (int r = 0; r < kRunChunk; ++r)
      sums[r] = LatticeComplex<T>(0.0, 0.0);
    for (int tile_base = 0; tile_base < block_volume; tile_base += kTile) {
      const int tile = (block_volume - tile_base < kTile)
                           ? (block_volume - tile_base)
                           : kTile;
      __syncthreads();
      for (int idx = static_cast<int>(threadIdx.x); idx < tile * chunk * e;
           idx += static_cast<int>(blockDim.x)) {
        const int tt = idx % tile;
        const int rem = idx / tile;
        const int r = rem / e;
        const int comp = rem - r * e;
        int gx, gy, gz, gt;
        int64_t local_site;
        decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
        s_shared[(tt * chunk + r) * e + comp] =
            static_cast<const LatticeComplex<T> *>(schur_batch)
                [static_cast<int64_t>(run0 + r) * field +
                 (static_cast<int64_t>(parity) * e + comp) * sites +
                 local_site];
      }
      for (int idx = static_cast<int>(threadIdx.x); idx < tile * E * e;
           idx += static_cast<int>(blockDim.x)) {
        const int tt = idx % tile;
        const int rem = idx / tile;
        const int o = rem / e;
        const int comp = rem - o * e;
        int gx, gy, gz, gt;
        int64_t local_site;
        decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
        // The blocked layout [E][e][Xc][bx][Yc][by][Zc][bz][Tc][bt]
        // flattens to [E][e][Xf][Yf][Zf][Tf] (fine x = xc*bx + dx), so the
        // null vector is a plain fine-lattice field and its address is
        // (o*e+comp)*sites + local_site.  The old quda_setup_null_index
        // call recomputed that identity with ten integer divisions per
        // staged element (2026-12-14).
        const std::size_t null_index =
            (static_cast<std::size_t>(o) * e + comp) * sites + local_site;
        v_shared[(tt * E + o) * e + comp] =
            static_cast<const LatticeComplex<T> *>(null_vectors)[null_index];
      }
      __syncthreads();
      if (active) {
        if (chunk == kRunChunk) {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[(tt * E + out) * e + component].conj();
            const LatticeComplex<T> *s_tile =
                s_shared + tt * chunk * e + component;
#pragma unroll
            for (int r = 0; r < kRunChunk; ++r) {
              sums[r] += v * s_tile[r * e];
            }
          }
        } else if (chunk == 1) {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[(tt * E + out) * e + component].conj();
            sums[0] += v * s_shared[tt * chunk * e + component];
          }
        } else {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[(tt * E + out) * e + component].conj();
            const LatticeComplex<T> *s_tile =
                s_shared + tt * chunk * e + component;
#pragma unroll
            for (int r = 0; r < kRunChunk; ++r) {
              if (r < chunk) sums[r] += v * s_tile[r * e];
            }
          }
        }
      }
    }
    for (int o = 0; o < E; ++o) {
      __syncthreads();
      if (active && out == o) {
#pragma unroll
        for (int r = 0; r < kRunChunk; ++r) {
          if (r < chunk) red_shared[component * chunk + r] = sums[r];
        }
      }
      __syncthreads();
      // One thread per run does that run's component reduction: the old
      // single-thread loop was chunk*e sequential adds per out component,
      // i.e. the kernel's largest serial section (2026-12-14).  The
      // reduction order over comp is unchanged.
      if (static_cast<int>(threadIdx.x) < chunk) {
        const int r = static_cast<int>(threadIdx.x);
        LatticeComplex<T> total(0.0, 0.0);
        for (int comp = 0; comp < e; ++comp) {
          total += red_shared[comp * chunk + r];
        }
        static_cast<LatticeComplex<T> *>(q_out)
            [((static_cast<int64_t>(run0 + r) * E + o) * E + probe) *
                 coarse_volume +
             coarse_site] = total;
      }
    }
  }
}

// Pad a tile-row stride to 8 (mod 16) complex elements so the tt-fast
// staging/transform access (8 lanes stepping by tt) spreads over all 16
// complex64 bank pairs four lanes each instead of hitting half the banks.
__host__ __device__ __forceinline__ int mg_contract_pad8(int value) {
  return value + ((8 - (value & 15) + 16) & 15);
}

// ---------------------------------------------------------------------------
// Fused batched subtract + centre-block contraction (block-diagonal Clover
// only).  multigrid_local_onsite_subtract_batched wrote the subtract result
// back to global memory and the contracting kernel read it again; here the
// subtract result stays in shared memory: per tile the source is staged in
// shared, transformed in-place into out = A_oo src - kappa2 d using the same
// per-row ascending-column arithmetic order as the subtract kernel, and then
// contracted against the null vectors exactly like
// multigrid_quda_center_contract_runs.  Shared footprint:
// Padded strides and chunk-reduction reuse of s_shared are applied below;
// c64 tile 8 / chunk 17 fits 2 blocks/SM, c128 tile 4 / chunk 16 fits 2.
// ---------------------------------------------------------------------------
template <typename T, int kTile, int kRunChunk, bool FromProbe>
__global__ void multigrid_quda_center_contract_runs_subtract(
    void *q_out, const void *schur_batch, const void *src_batch,
    const void *clover_odd, const void *null_vectors, T kappa2, int E, int e,
    int runs, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity, int probe, const void *probe_source, const void *run_tags) {
  extern __shared__ unsigned char shared_raw[];
  LatticeComplex<T> *s_shared =
      reinterpret_cast<LatticeComplex<T> *>(shared_raw);
  constexpr int kMaxRuns = 33;  // keep in sync with kQudaSetupRuns
  constexpr int kMaxTasks = (kTile * kRunChunk * 4 + 255) / 256;
  if (runs <= 0 || runs > kMaxRuns) return;
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t coarse_site = blockIdx.x;
  if (coarse_site >= coarse_volume) return;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  int64_t value = coarse_site;
  const int ct = static_cast<int>(value % Tc);
  value /= Tc;
  const int cz = static_cast<int>(value % Zc);
  value /= Zc;
  const int cy = static_cast<int>(value % Yc);
  const int cx = static_cast<int>(value / Yc);
  const int block_volume = bx * by * bz * bt;
  const int64_t field = static_cast<int64_t>(2) * e * sites;
  const int v_stride = mg_contract_pad8(E * e);
  const int s_max_stride = mg_contract_pad8(kRunChunk * e);
  LatticeComplex<T> *v_shared = s_shared + kTile * s_max_stride;
  LatticeComplex<T> *c_shared = v_shared + kTile * v_stride;
  LatticeComplex<T> *probe_shared = c_shared + kTile * 72;
  LatticeComplex<T> *tag_shared = probe_shared + kTile * e;
  // s_shared is dead when the chunk reduction runs, so reuse it for the
  // per-component reduction buffer instead of reserving extra shared memory.
  LatticeComplex<T> *red_shared = s_shared;
  const int task = static_cast<int>(threadIdx.x);
  const bool active = task < E * e;
  const int out = active ? task / e : 0;
  const int component = active ? task - out * e : 0;
  const LatticeComplex<T> *schur =
      static_cast<const LatticeComplex<T> *>(schur_batch);
  const LatticeComplex<T> *src =
      static_cast<const LatticeComplex<T> *>(src_batch);
  const LatticeComplex<T> *odd =
      static_cast<const LatticeComplex<T> *>(clover_odd);
  const LatticeComplex<T> *nullv =
      static_cast<const LatticeComplex<T> *>(null_vectors);
  const LatticeComplex<T> *probe_src =
      static_cast<const LatticeComplex<T> *>(probe_source);
  const LatticeComplex<T> *tags =
      static_cast<const LatticeComplex<T> *>(run_tags);

  const auto decode_site = [&](int site_linear, int &gx, int &gy, int &gz,
                               int &gt, int64_t &local_site) {
    const int ddt = site_linear % bt;
    int rest = site_linear / bt;
    const int ddz = rest % bz;
    rest /= bz;
    const int ddy = rest % by;
    const int ddx = rest / by;
    gx = cx * bx + ddx;
    gy = cy * by + ddy;
    gz = cz * bz + ddz;
    gt = ct * bt + ddt;
    local_site = ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * Tf + gt;
  };

  for (int run0 = 0; run0 < runs; run0 += kRunChunk) {
    const int chunk = (runs - run0 < kRunChunk) ? (runs - run0) : kRunChunk;
    const int s_stride = mg_contract_pad8(chunk * e);
    if (FromProbe) {
      if (static_cast<int>(threadIdx.x) < chunk) {
        const int r = static_cast<int>(threadIdx.x);
        tag_shared[r] =
            tags[static_cast<int64_t>(run0 + r) * coarse_volume +
                 coarse_site];
      }
      __syncthreads();
    }
    // Keep every sums[] index compile-time constant (unrolled guarded
    // loops) so DTK keeps the accumulators in VGPRs instead of a private
    // stack array; the summation order is unchanged.
    LatticeComplex<T> sums[kRunChunk];
#pragma unroll
    for (int r = 0; r < kRunChunk; ++r)
      sums[r] = LatticeComplex<T>(0.0, 0.0);
    for (int tile_base = 0; tile_base < block_volume; tile_base += kTile) {
      const int tile = (block_volume - tile_base < kTile)
                           ? (block_volume - tile_base)
                           : kTile;
      if (FromProbe) {
        for (int idx = static_cast<int>(threadIdx.x); idx < tile * e;
             idx += static_cast<int>(blockDim.x)) {
          const int tt = idx % tile;
          const int comp = idx / tile;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          probe_shared[tt * e + comp] =
              probe_src[static_cast<int64_t>(comp) * sites + local_site];
        }
        __syncthreads();
        for (int idx = static_cast<int>(threadIdx.x);
             idx < tile * chunk * e; idx += static_cast<int>(blockDim.x)) {
          const int tt = idx % tile;
          const int rem = idx / tile;
          const int r = rem / e;
          const int comp = rem - r * e;
          s_shared[tt * s_stride + r * e + comp] =
              qcu_tag_product(probe_shared[tt * e + comp], tag_shared[r]);
        }
      } else {
        for (int idx = static_cast<int>(threadIdx.x);
             idx < tile * chunk * e; idx += static_cast<int>(blockDim.x)) {
          const int tt = idx % tile;
          const int rem = idx / tile;
          const int r = rem / e;
          const int comp = rem - r * e;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          s_shared[tt * s_stride + r * e + comp] =
              src[(static_cast<int64_t>(run0 + r) * field +
                   (static_cast<int64_t>(parity) * e + comp) * sites +
                   local_site)];
        }
      }
      if (FromProbe) {
        for (int idx = static_cast<int>(threadIdx.x); idx < tile * 72;
             idx += static_cast<int>(blockDim.x)) {
          const int tt = idx / 72;
          const int cidx = idx - tt * 72;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          c_shared[tt * 72 + cidx] =
              odd[local_site * 72 + cidx];
        }
      } else {
        for (int idx = static_cast<int>(threadIdx.x); idx < 72 * tile;
             idx += static_cast<int>(blockDim.x)) {
          const int tt = idx % tile;
          const int cidx = idx / tile;
          const int blk = cidx / 36;
          const int rem = cidx - blk * 36;
          const int r6 = rem / 6;
          const int c6 = rem - r6 * 6;
          const int row = blk * 6 + r6;
          const int col = blk * 6 + c6;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          c_shared[tt * 72 + cidx] =
              odd[static_cast<int64_t>(row * 12 + col) * sites + local_site];
        }
      }
      if (FromProbe) {
        for (int idx = static_cast<int>(threadIdx.x); idx < tile * E * e;
             idx += static_cast<int>(blockDim.x)) {
          const int tt = idx / (E * e);
          const int rem = idx - tt * (E * e);
          const int o = rem / e;
          const int comp = rem - o * e;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          v_shared[tt * v_stride + o * e + comp] =
              nullv[local_site * (E * e) + o * e + comp];
        }
      } else {
        for (int idx = static_cast<int>(threadIdx.x); idx < tile * E * e;
             idx += static_cast<int>(blockDim.x)) {
          const int tt = idx % tile;
          const int rem = idx / tile;
          const int o = rem / e;
          const int comp = rem - o * e;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          v_shared[tt * v_stride + o * e + comp] =
              nullv[(static_cast<int64_t>(o) * e + comp) * sites + local_site];
        }
      }
      __syncthreads();
      const int task_count = tile * chunk * 4;
      LatticeComplex<T> src_reg[kMaxTasks][6];
      int task_id[kMaxTasks];
#pragma unroll
      for (int q = 0; q < kMaxTasks; ++q) {
        const int tid_task = static_cast<int>(threadIdx.x) +
                             q * static_cast<int>(blockDim.x);
        task_id[q] = tid_task;
        if (tid_task < task_count) {
          const int tt = tid_task % tile;
          const int rem = tid_task / tile;
          const int qu = rem - (rem / 4) * 4;
          const int r = rem / 4;
          const int blk = qu >> 1;
          const int src_base = tt * s_stride + r * e + blk * 6;
#pragma unroll
          for (int c = 0; c < 6; ++c) src_reg[q][c] = s_shared[src_base + c];
        }
      }
      __syncthreads();
#pragma unroll
      for (int q = 0; q < kMaxTasks; ++q) {
        const int tid_task = task_id[q];
        if (tid_task < task_count) {
          const int tt = tid_task % tile;
          const int rem = tid_task / tile;
          const int qu = rem - (rem / 4) * 4;
          const int r = rem / 4;
          const int blk = qu >> 1;
          const int row0 = (qu & 1) * 3;
          int gx, gy, gz, gt;
          int64_t local_site;
          decode_site(tile_base + tt, gx, gy, gz, gt, local_site);
          const int out_base = tt * s_stride + r * e;
#pragma unroll
          for (int ri = 0; ri < 3; ++ri) {
            const int row_in_block = row0 + ri;
            const int row = blk * 6 + row_in_block;
            LatticeComplex<T> onsite(0.0, 0.0);
            const LatticeComplex<T> *cl_row =
                c_shared + tt * 72 + blk * 36 + row_in_block * 6;
#pragma unroll
            for (int c = 0; c < 6; ++c) onsite += cl_row[c] * src_reg[q][c];
            const LatticeComplex<T> d_val =
                schur[static_cast<int64_t>(run0 + r) * field +
                      (static_cast<int64_t>(parity) * e + row) * sites +
                      local_site];
            s_shared[out_base + row] =
                onsite - LatticeComplex<T>(kappa2, 0.0) * d_val;
          }
        }
      }
      __syncthreads();
      if (active) {
        if (chunk == kRunChunk) {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[tt * v_stride + out * e + component].conj();
            const LatticeComplex<T> *s_tile =
                s_shared + tt * s_stride + component;
#pragma unroll
            for (int r = 0; r < kRunChunk; ++r) sums[r] += v * s_tile[r * e];
          }
        } else if (chunk == 16) {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[tt * v_stride + out * e + component].conj();
            const LatticeComplex<T> *s_tile =
                s_shared + tt * s_stride + component;
#pragma unroll
            for (int r = 0; r < 16; ++r) sums[r] += v * s_tile[r * e];
          }
        } else if (chunk == 1) {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[tt * v_stride + out * e + component].conj();
            sums[0] += v * s_shared[tt * s_stride + component];
          }
        } else {
          for (int tt = 0; tt < tile; ++tt) {
            const LatticeComplex<T> v =
                v_shared[tt * v_stride + out * e + component].conj();
            const LatticeComplex<T> *s_tile =
                s_shared + tt * s_stride + component;
#pragma unroll
            for (int r = 0; r < kRunChunk; ++r) {
              if (r < chunk) sums[r] += v * s_tile[r * e];
            }
          }
        }
      }
      __syncthreads();
    }
    for (int o = 0; o < E; ++o) {
      __syncthreads();
      if (active && out == o) {
#pragma unroll
        for (int r = 0; r < kRunChunk; ++r) {
          if (r < chunk) red_shared[component * chunk + r] = sums[r];
        }
      }
      __syncthreads();
      if (static_cast<int>(threadIdx.x) < chunk) {
        const int r = static_cast<int>(threadIdx.x);
        LatticeComplex<T> total(0.0, 0.0);
        for (int comp = 0; comp < e; ++comp) {
          total += red_shared[comp * chunk + r];
        }
        static_cast<LatticeComplex<T> *>(q_out)
            [((static_cast<int64_t>(run0 + r) * E + o) * E + probe) *
                 coarse_volume +
             coarse_site] = total;
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// A-basis (full-operator) variants.
//
// The fine field is the *native* QCU representation: two parity slots,
// `[slot][e][X][Y][Z][Tf/2]`, with physical time `t' = 2*t + (eo ^ slot)`,
// `eo = (x+y+z)&1` (authoritative map: simple/_layouts.py qcu_gauge_to_kupl).
// The stored null-vector blocked layout is addressed with
// The stored null-vector blocked layout is the *plain* physical-time layout:
// the A-basis builder permutes every native solve back to
// `[e][X][Y][Z][T]` before the ortho/extract, so P is a physical-time field
// and the blocked t axis here is the physical t'.
//
// The fill enumerates *physical* sites (x,y,z,t'), so block membership and the
// tags are physical; only the storage index is folded.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void multigrid_quda_tagged_fill_physical(
    void *patch_source, const void *null_vectors, const void *tags, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int probe) {
  const int half_t = Tf / 2;
  const int64_t sites = static_cast<int64_t>(Xf) * Yf * Zf * half_t;
  const int64_t physical_sites = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= physical_sites * e) return;
  const int component = static_cast<int>(index % e);
  const int64_t physical = index / e;
  const int tprime = static_cast<int>(physical % Tf);
  int64_t rest = physical / Tf;
  const int z = static_cast<int>(rest % Zf);
  rest /= Zf;
  const int y = static_cast<int>(rest % Yf);
  const int x = static_cast<int>(rest / Yf);
  const int eo = (x + y + z) & 1;
  const int slot = eo ^ (tprime & 1);
  const int tc = tprime / 2;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  const int64_t coarse_site =
      ((static_cast<int64_t>(x / bx) * Yc + y / by) * Zc + z / bz) * Tc +
      tprime / bt;
  const std::size_t null_index = quda_setup_null_index(
      probe, component, x, y, z, tprime, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
  const int64_t destination =
      (static_cast<int64_t>(slot) * e + component) * sites +
      ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * half_t + tc;
  static_cast<LatticeComplex<T> *>(patch_source)[destination] =
      static_cast<const LatticeComplex<T> *>(null_vectors)[null_index] *
      static_cast<const LatticeComplex<T> *>(tags)[coarse_site];
}

template <typename T>
__global__ void multigrid_quda_center_contract_physical(
    void *q_out, const void *schur, const void *null_vectors, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int run, int probe) {
  extern __shared__ unsigned char shared_raw[];
  LatticeComplex<T> *partial =
      reinterpret_cast<LatticeComplex<T> *>(shared_raw);
  const int half_t = Tf / 2;
  const int64_t sites32 = static_cast<int64_t>(Xf) * Yf * Zf * half_t;
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  const int64_t coarse_site = blockIdx.x;
  if (coarse_site >= coarse_volume) return;
  const int bx = Xf / Xc;
  const int by = Yf / Yc;
  const int bz = Zf / Zc;
  const int bt = Tf / Tc;
  int64_t value = coarse_site;
  const int ct = static_cast<int>(value % Tc);
  value /= Tc;
  const int cz = static_cast<int>(value % Zc);
  value /= Zc;
  const int cy = static_cast<int>(value % Yc);
  const int cx = static_cast<int>(value / Yc);

  for (int task = threadIdx.x; task < E * e; task += blockDim.x) {
    const int out = task / e;
    const int component = task - out * e;
    LatticeComplex<T> sum(0.0, 0.0);
    for (int dt = 0; dt < bt; ++dt) {
      const int tprime = ct * bt + dt;
      const int tc = tprime / 2;
      for (int dz = 0; dz < bz; ++dz) {
        for (int dy = 0; dy < by; ++dy) {
          for (int dx = 0; dx < bx; ++dx) {
            const int gx = cx * bx + dx;
            const int gy = cy * by + dy;
            const int gz = cz * bz + dz;
            const int eo = (gx + gy + gz) & 1;
            const int slot = eo ^ (tprime & 1);
            const std::size_t null_index = quda_setup_null_index(
                out, component, gx, gy, gz, tprime, e, Xf, Yf, Zf, Tf, Xc, Yc,
                Zc, Tc);
            const int64_t site32 =
                ((static_cast<int64_t>(gx) * Yf + gy) * Zf + gz) * half_t +
                tc;
            sum += static_cast<const LatticeComplex<T> *>(null_vectors)
                       [null_index]
                       .conj() *
                   static_cast<const LatticeComplex<T> *>(schur)
                       [(static_cast<int64_t>(slot) * e + component) *
                            sites32 +
                        site32];
          }
        }
      }
    }
    partial[task] = sum;
  }
  __syncthreads();
  for (int out = threadIdx.x; out < E; out += blockDim.x) {
    LatticeComplex<T> total(0.0, 0.0);
    for (int component = 0; component < e; ++component) {
      total += partial[out * e + component];
    }
    static_cast<LatticeComplex<T> *>(q_out)
        [((static_cast<int64_t>(run) * E + out) * E + probe) *
             coarse_volume +
         coarse_site] = total;
  }
}

} // namespace qcu

#endif
