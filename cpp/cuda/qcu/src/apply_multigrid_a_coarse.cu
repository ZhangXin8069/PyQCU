#include "../include/qcu.h"
#include "../python/pyqcu.h"
#include <complex>
using namespace qcu;
// S4c: coarse-grid BiCGStab for the full-operator (A) MG.
//
// Solves A_c x = b on the coarse grid with the wide 9-block stencil
// (`multigrid_coarse_dslash_wide`, the same kernel the S-version CG uses),
// using cublas conjugated dots.  The Python harness previously ran this loop
// with torch einsums, which dominated the per-iteration cost.
//
// A_c for the A basis is single-hop, so `hop_diag` is numerically zero; the
// caller may pass 0 to skip the diagonal block entirely.

template <typename T>
static int coarse_bicgstab_typed(
    long long x_out_ptr, long long b_in_ptr, long long sitting_ptr,
    long long hop_nn_ptr, long long hop_diag_ptr, LatticeSet<T> *set,
    int E, int X, int Y, int Z, int Lt, int max_iter, double tol) {
  const int64_t n64 = static_cast<int64_t>(E) * X * Y * Z * Lt;
  const int n = static_cast<int>(n64);
  const size_t bytes = static_cast<size_t>(n64) * sizeof(LatticeComplex<T>);
  cudaStream_t stream = set->stream;
  cublasHandle_t handle = set->cublasH;
  void *x = reinterpret_cast<void *>(x_out_ptr);
  const void *b = reinterpret_cast<const void *>(b_in_ptr);
  void *sit = reinterpret_cast<void *>(sitting_ptr);
  void *hnn = reinterpret_cast<void *>(hop_nn_ptr);
  void *hdg = reinterpret_cast<void *>(hop_diag_ptr);

  void *r = nullptr, *rhat = nullptr, *p = nullptr, *v = nullptr,
       *s = nullptr, *t = nullptr, *w = nullptr, *scalar = nullptr;
  auto release = [&]() noexcept {
    if (r) cudaFreeAsync(r, stream);
    if (rhat) cudaFreeAsync(rhat, stream);
    if (p) cudaFreeAsync(p, stream);
    if (v) cudaFreeAsync(v, stream);
    if (s) cudaFreeAsync(s, stream);
    if (t) cudaFreeAsync(t, stream);
    if (w) cudaFreeAsync(w, stream);
    if (scalar) cudaFreeAsync(scalar, stream);
  };
  int status = 0;
  try {
    checkCudaErrors(cudaMallocAsync(&r, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&rhat, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&p, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&v, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&s, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&t, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&w, bytes, stream));
    checkCudaErrors(cudaMallocAsync(&scalar, sizeof(LatticeComplex<T>),
                                    stream));

    const dim3 grid((n + runtime_block_size() - 1) / runtime_block_size());
    // The kernel skips the diagonal block when hop_diag is null; the A basis
    // is single-hop, so hop_diag ~ 0 by construction.
    auto apply = [&](void *out, void *in) {
      multigrid_coarse_dslash_wide<T><<<grid, runtime_block_size(), 0, stream>>>(
          out, in, sit, hnn, hdg, E, X, Y, Z, Lt);
    };
    auto dot = [&](const void *a, const void *c) -> std::complex<T> {
      LatticeComplex<T> host(0, 0);
      CUBLAS_CHECK(_cublasDot<T>(handle, n, a, 1, c, 1, scalar));
      checkCudaErrors(cudaMemcpyAsync(&host, scalar, sizeof(host),
                                      cudaMemcpyDeviceToHost, stream));
      checkCudaErrors(cudaStreamSynchronize(stream));
      return std::complex<T>(host.real(), host.imag());
    };
    auto axpy = [&](std::complex<T> alpha, const void *a, void *c) {
      LatticeComplex<T> host(alpha.real(), alpha.imag());
      CUBLAS_CHECK(_cublasAxpy<T>(handle, n, &host, a, 1, c, 1));
    };
    auto copy = [&](const void *a, void *c) {
      CUBLAS_CHECK(_cublasCopy<T>(handle, n * _REAL_IMAG_,
                                  static_cast<const T *>(a), 1,
                                  static_cast<T *>(c), 1));
    };
    auto norm = [&](const void *a) -> double {
      const std::complex<T> d = dot(a, a);
      return std::sqrt(static_cast<double>(d.real()));
    };

    checkCudaErrors(cudaMemsetAsync(x, 0, bytes, stream));
    checkCudaErrors(cudaMemsetAsync(v, 0, bytes, stream));
    checkCudaErrors(cudaMemsetAsync(p, 0, bytes, stream));
    copy(b, r);
    copy(b, rhat);
    const double bnorm = norm(b);
    if (bnorm == 0.0) {
      release();
      return 0;
    }
    std::complex<T> rho(1, 0), alpha(1, 0), omega(1, 0);
    int it = 0;
    for (; it < max_iter; ++it) {
      const std::complex<T> rho_new = dot(rhat, r);
      if (std::abs(rho_new) < 1.0e-300) break;
      const std::complex<T> beta = (rho_new / rho) * (alpha / omega);
      // p = r + beta * (p - omega * v)
      copy(p, w);
      axpy(-omega, v, w);
      copy(r, p);
      axpy(beta, w, p);
      apply(v, p);
      alpha = rho_new / dot(rhat, v);
      // s = r - alpha * v
      copy(r, s);
      axpy(-alpha, v, s);
      apply(t, s);
      const std::complex<T> tt = dot(t, t);
      if (std::abs(tt) < 1.0e-300) break;
      omega = dot(t, s) / tt;
      // x += alpha * p + omega * s
      axpy(alpha, p, x);
      axpy(omega, s, x);
      // r = s - omega * t
      copy(s, r);
      axpy(-omega, t, r);
      rho = rho_new;
      if (norm(r) / bnorm < tol) {
        ++it;
        break;
      }
    }
    status = it;
  } catch (...) {
    status = -1;
  }
  release();
  return status;
}

extern "C" int applyMultigridACoarseSolveQcu(
    long long _x_out, long long _b_in, long long _sitting, long long _hop_nn,
    long long _hop_diag, long long _set_ptrs, long long _params,
    int max_iter, double tol) {
  auto *params = reinterpret_cast<int *>(_params);
  auto *set_ptrs = reinterpret_cast<long long *>(_set_ptrs);
  const int E = params[_MG_LEVEL1_E_];
  const int X = params[_MG_LEVEL1_X_];
  const int Y = params[_MG_LEVEL1_Y_];
  const int Z = params[_MG_LEVEL1_Z_];
  const int Lt = params[_MG_LEVEL1_T_];
  const int set_index = params[_SET_INDEX_];
  const int data_type = params[_DATA_TYPE_];
  if (data_type == _LAT_C64_) {
    auto *set = reinterpret_cast<LatticeSet<float> *>(set_ptrs[set_index]);
    return coarse_bicgstab_typed<float>(
        _x_out, _b_in, _sitting, _hop_nn, _hop_diag, set, E, X, Y, Z, Lt,
        max_iter, tol);
  }
  if (data_type == _LAT_C128_) {
    auto *set = reinterpret_cast<LatticeSet<double> *>(set_ptrs[set_index]);
    return coarse_bicgstab_typed<double>(
        _x_out, _b_in, _sitting, _hop_nn, _hop_diag, set, E, X, Y, Z, Lt,
        max_iter, tol);
  }
  return -2;
}
