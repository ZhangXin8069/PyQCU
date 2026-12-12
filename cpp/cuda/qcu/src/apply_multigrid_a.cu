#include "../include/qcu.h"
#include "../include/multigrid_quda_setup.h"
#include "../python/pyqcu.h"
using namespace qcu;
// S4c: physical-coordinate prolong/restrict for the full-operator (A) MG.
//
// The fine field is the native folded layout [slot][e][X][Y][Z][T/2] with
// t' = 2*t + (eo ^ slot).  The stored A null vectors are a plain
// physical-time blocked tensor, addressed with quda_setup_null_index at the
// physical t'.  Both routines are exact adjoints of each other (up to the
// block orthonormality of P).

template <typename T>
__global__ void multigrid_a_prolong_physical(
    void *fine_out, const void *coarse_in, const void *null_vectors, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  const int half_t = Tf / 2;
  const int64_t sites32 = static_cast<int64_t>(Xf) * Yf * Zf * half_t;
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
  const int64_t coarse_volume = static_cast<int64_t>(Xc) * Yc * Zc * Tc;
  LatticeComplex<T> sum(0.0, 0.0);
  for (int i = 0; i < E; ++i) {
    const std::size_t null_index = quda_setup_null_index(
        i, component, x, y, z, tprime, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc);
    sum += static_cast<const LatticeComplex<T> *>(null_vectors)[null_index] *
           static_cast<const LatticeComplex<T> *>(coarse_in)
               [static_cast<int64_t>(i) * coarse_volume + coarse_site];
  }
  const int64_t destination =
      (static_cast<int64_t>(slot) * e + component) * sites32 +
      ((static_cast<int64_t>(x) * Yf + y) * Zf + z) * half_t + tc;
  static_cast<LatticeComplex<T> *>(fine_out)[destination] = sum;
}

template <typename T>
__global__ void multigrid_a_restrict_physical(
    void *coarse_out, const void *fine_in, const void *null_vectors, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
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
                   static_cast<const LatticeComplex<T> *>(fine_in)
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
    static_cast<LatticeComplex<T> *>(coarse_out)
        [static_cast<int64_t>(out) * coarse_volume + coarse_site] = total;
  }
}

extern "C" void applyMultigridPhysicalProlongQcu(
    long long _fine_out, long long _coarse_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  auto *params = reinterpret_cast<int *>(_params);
  auto *set_ptrs = reinterpret_cast<long long *>(_set_ptrs);
  const int data_type = params[_DATA_TYPE_];
  const int64_t physical = static_cast<int64_t>(Xf) * Yf * Zf * Tf;
  const int blocks = static_cast<int>((physical * e + 255) / 256);
  if (data_type == _LAT_C64_) {
    auto *set = reinterpret_cast<LatticeSet<float> *>(set_ptrs[params[_SET_INDEX_]]);
    multigrid_a_prolong_physical<float><<<blocks, 256, 0, set->stream>>>(
        reinterpret_cast<void *>(_fine_out),
        reinterpret_cast<void *>(_coarse_in),
        reinterpret_cast<void *>(_null_vectors), E, e, Xf, Yf, Zf, Tf, Xc,
        Yc, Zc, Tc);
    checkCudaErrors(cudaStreamSynchronize(set->stream));
  } else if (data_type == _LAT_C128_) {
    auto *set = reinterpret_cast<LatticeSet<double> *>(set_ptrs[params[_SET_INDEX_]]);
    multigrid_a_prolong_physical<double><<<blocks, 256, 0, set->stream>>>(
        reinterpret_cast<void *>(_fine_out),
        reinterpret_cast<void *>(_coarse_in),
        reinterpret_cast<void *>(_null_vectors), E, e, Xf, Yf, Zf, Tf, Xc,
        Yc, Zc, Tc);
    checkCudaErrors(cudaStreamSynchronize(set->stream));
  }
}

extern "C" void applyMultigridPhysicalRestrictQcu(
    long long _coarse_out, long long _fine_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc) {
  auto *params = reinterpret_cast<int *>(_params);
  auto *set_ptrs = reinterpret_cast<long long *>(_set_ptrs);
  const int data_type = params[_DATA_TYPE_];
  const int coarse_volume = Xc * Yc * Zc * Tc;
  const int shared = static_cast<int>(E * e * sizeof(LatticeComplex<float>));
  const int shared128 = static_cast<int>(E * e * sizeof(LatticeComplex<double>));
  if (data_type == _LAT_C64_) {
    auto *set = reinterpret_cast<LatticeSet<float> *>(set_ptrs[params[_SET_INDEX_]]);
    multigrid_a_restrict_physical<float>
        <<<coarse_volume, 256, shared, set->stream>>>(
            reinterpret_cast<void *>(_coarse_out),
            reinterpret_cast<void *>(_fine_in),
            reinterpret_cast<void *>(_null_vectors), E, e, Xf, Yf, Zf, Tf,
            Xc, Yc, Zc, Tc);
    checkCudaErrors(cudaStreamSynchronize(set->stream));
  } else if (data_type == _LAT_C128_) {
    auto *set = reinterpret_cast<LatticeSet<double> *>(set_ptrs[params[_SET_INDEX_]]);
    multigrid_a_restrict_physical<double>
        <<<coarse_volume, 256, shared128, set->stream>>>(
            reinterpret_cast<void *>(_coarse_out),
            reinterpret_cast<void *>(_fine_in),
            reinterpret_cast<void *>(_null_vectors), E, e, Xf, Yf, Zf, Tf,
            Xc, Yc, Zc, Tc);
    checkCudaErrors(cudaStreamSynchronize(set->stream));
  }
}
