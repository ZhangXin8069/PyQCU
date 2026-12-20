#ifndef _BISTABCG_H
#define _BISTABCG_H
#include <cstddef>
#include "./lattice_complex.h"
namespace qcu {
// ALGORITHM-NOTE (2026-12-18): Declares BiCGStab device-side scalar/vector
// updates and deterministic dot-product kernels (implementation and detailed
// algorithm notes are at the top of src/bistabcg.cu).
// All scalars are passed through `device_vals` (slot indices in define.h) with
// no host synchronization between kernels; the two-level tree reductions in
// `bistabcg_dot_complete`/`bistabcg_dot_pair_complete` use a completion ticket
// to elect the last block and reduce partials in fixed order (no floating-point
// atomicAdd); the caller must zero the counter with cudaMemsetAsync before each
// launch. The mixed-precision bridge instantiations
// `bistabcg_cast/add/sub_vec` are used only for <float,double>/<double,float>.
template <typename T> __global__ void bistabcg_give_1beta(void *device_vals);
template <typename T>
__global__ void bistabcg_give_1beta_rp(void *device_vals);
template <typename T>
__global__ void bistabcg_give_1rho_prev(void *device_vals);
template <typename T> __global__ void bistabcg_give_1alpha(void *device_vals);
template <typename T> __global__ void bistabcg_give_1omega(void *device_vals);
template <typename T> __global__ void bistabcg_give_1diff2(void *device_vals);
template <typename T>
__global__ void bistabcg_give_b_e(void *device_b_e, void *device_ans_e,
                                  void *device_vec0, T kappa,
                                  void *device_vals);
template <typename T>
__global__ void bistabcg_give_b_o(void *device_b_o, void *device_ans_o,
                                  void *device_vec1, T kappa,
                                  void *device_vals);
template <typename T>
__global__ void bistabcg_give_b__o(void *device_b__o, void *device_b_o,
                                   void *device_vec0, T kappa,
                                   void *device_vals);
template <typename T>
__global__ void bistabcg_give_dest_o(void *device_dest_o, void *device_src_o,
                                     void *device_vec1, T kappa,
                                     void *device_vals);
template <typename T>
__global__ void bistabcg_give_rr(void *device_r, void *device_b__o,
                                 void *device_r_tilde, void *device_vals);
template <typename T>
__global__ void bistabcg_give_p(void *device_p, void *device_r, void *device_v,
                                void *device_vals);
template <typename T>
__global__ void bistabcg_give_s(void *device_s, void *device_r, void *device_v,
                                void *device_vals);
template <typename T>
__global__ void bistabcg_give_x_o(void *device_x_o, void *device_p,
                                  void *device_s, void *device_vals);
template <typename T>
__global__ void bistabcg_give_r_x(void *device_r, void *device_x_o,
                                  void *device_p, void *device_s,
                                  void *device_tt, void *device_vals);
// Mixed-precision BiCGStab vector update: float r and direction updates
// with the solution x accumulated directly in double (no float chunk sum).
template <typename T, typename ScalarT>
__global__ void bistabcg_give_r_x_mixed(
    void *device_r, void *device_x_o, void *device_p, void *device_s,
    void *device_tt, void *device_vals);
template <typename T>
__global__ void bistabcg_give_r(void *device_r, void *device_s, void *device_tt,
                                void *device_vals);
template <typename T, int block_size>
__global__ void bistabcg_dot_complete(
    const LatticeComplex<T> *left, const LatticeComplex<T> *right, int n,
    int block_count, LatticeComplex<T> *partials, LatticeComplex<T> *result,
    unsigned int *completion_counter);
template <typename T, int block_size>
__global__ void bistabcg_dot_pair_complete(
    const LatticeComplex<T> *left, const LatticeComplex<T> *right0,
    const LatticeComplex<T> *right1, int n, int block_count,
    LatticeComplex<T> *partials, LatticeComplex<T> *result0,
    LatticeComplex<T> *result1, unsigned int *completion_counter);
template <typename T>
__global__ void bistabcg_give_diff2(void *device_x, void *device_ans,
                                    void *device_vec, void *device_vals);
// ---------------------------------------------------------------------------
// True mixed precision (G40): element-wise precision bridges between the c128
// solution/true-residual vectors and the c64 Krylov vectors.  These are
// compiled only for the <float,double> / <double,float> pairs used by
// LatticeCloverBistabCg<double>'s opt-in mixed mode; the c64-only solver never
// calls them.
// ---------------------------------------------------------------------------
template <typename Dst, typename Src>
__global__ void bistabcg_cast_vec(LatticeComplex<Dst> *dst,
                                  const LatticeComplex<Src> *src, size_t n);
template <typename Dst, typename Src>
__global__ void bistabcg_add_vec(LatticeComplex<Dst> *dst,
                                 const LatticeComplex<Src> *src, size_t n);
template <typename Dst, typename Src>
__global__ void bistabcg_sub_vec(LatticeComplex<Dst> *dst,
                                 const LatticeComplex<Src> *src, size_t n);
} // namespace qcu
#endif
