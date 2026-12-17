#ifndef _BISTABCG_H
#define _BISTABCG_H
#include <cstddef>
#include "./lattice_complex.h"
namespace qcu {
// ALGORITHM-NOTE (2026-12-18): 声明 BiCGStab 的 device 端标量/向量更新与
// 确定性点积 kernel（实现与详细算法说明见 src/bistabcg.cu 文件头）。
// 所有标量通过 `device_vals`（槽号 define.h）传递，kernel 之间不做 host 同步；
// `bistabcg_dot_complete`/`bistabcg_dot_pair_complete` 的两级树形归约用
// completion ticket 选最后 block、按固定 partial 顺序汇总（非浮点 atomicAdd），
// 调用方需在每次 launch 前 cudaMemsetAsync 清零 counter。混合精度桥
// `bistabcg_cast/add/sub_vec` 的实例仅用于 <float,double>/<double,float>。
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
