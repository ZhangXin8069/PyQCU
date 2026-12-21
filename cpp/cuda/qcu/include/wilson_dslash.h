#ifndef _WILSON_DSLASH_H
#define _WILSON_DSLASH_H
#include "./define.h"
#include "./lattice_complex.h"
namespace qcu {
template <typename T, bool ApplyClover, bool HopPhase = false>
__global__ void wilson_dslash(void *device_U, void *device_src,
                              void *device_dest, void *device_params,
                              void *device_clover, bool block_diagonal);
template <typename T, bool ApplyClover, bool HopPhase = false>
__global__ void wilson_dslash_dual(void *device_U, void *device_src0,
                                   void *device_dest0, void *device_src1,
                                   void *device_dest1, void *device_params,
                                   void *device_clover, bool block_diagonal);
template <typename T, bool ApplyClover, bool HopPhase = false>
__global__ void wilson_dslash_dual_null(
    void *device_U, void *device_src, void *device_dest0, void *device_dest1,
    void *device_tags0, void *device_tags1, void *device_params,
    void *device_clover, bool block_diagonal, void *device_coarse_params);
template <typename T>
__global__ void wilson_dslash_inside(void *device_U, void *device_src,
                                     void *device_dest, void *device_params);
template <typename T>
__global__ void
wilson_dslash_x_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_x_send_vec, void *device_f_x_send_vec);
template <typename T, bool HopPhase = false>
__global__ void
wilson_dslash_x_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_x_recv_vec, void *device_f_x_recv_vec);
template <typename T>
__global__ void
wilson_dslash_y_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_y_send_vec, void *device_f_y_send_vec);
template <typename T, bool HopPhase = false>
__global__ void
wilson_dslash_y_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_y_recv_vec, void *device_f_y_recv_vec);
template <typename T>
__global__ void
wilson_dslash_z_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_z_send_vec, void *device_f_z_send_vec);
template <typename T, bool HopPhase = false>
__global__ void
wilson_dslash_z_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_z_recv_vec, void *device_f_z_recv_vec);
template <typename T>
__global__ void
wilson_dslash_t_send(void *device_U, void *device_src, void *device_params,
                     void *device_b_t_send_vec, void *device_f_t_send_vec);
template <typename T, bool HopPhase = false>
__global__ void
wilson_dslash_t_recv(void *device_U, void *device_dest, void *device_params,
                     void *device_b_t_recv_vec, void *device_f_t_recv_vec);

// ---------------------------------------------------------------------------
// Runtime dispatch between the periodic (HopPhase == false) and the
// boundary-phase (HopPhase == true) instantiation.
//
// `phase` must be false whenever this params block describes a fully periodic
// operator, including every *local window* launch whose wrap is not a global
// wrap.  Under HopPhase == false the hop constants are literal +1, so the
// periodic operator compiles to exactly the pre-boundary-phase kernel.
// ---------------------------------------------------------------------------
template <typename T, bool ApplyClover>
inline void launch_wilson_dslash(bool phase, dim3 grid, dim3 block,
                                 size_t shared, cudaStream_t stream, void *U,
                                 void *src, void *dest, void *params,
                                 void *clover, bool block_diagonal) {
  if (phase) {
    wilson_dslash<T, ApplyClover, true>
        <<<grid, block, shared, stream>>>(U, src, dest, params, clover,
                                         block_diagonal);
  } else {
    wilson_dslash<T, ApplyClover, false>
        <<<grid, block, shared, stream>>>(U, src, dest, params, clover,
                                         block_diagonal);
  }
}

// dim: 0 = x, 1 = y, 2 = z, 3 = t (matching LatticeSet::stream_dims order).
template <typename T>
inline void launch_wilson_recv(bool phase, int dim, dim3 grid, dim3 block,
                               cudaStream_t stream, void *U, void *dest,
                               void *params, void *backward, void *forward) {
#define _QCU_LAUNCH_RECV_(SUFFIX)                                              \
  do {                                                                         \
    if (phase) {                                                               \
      wilson_dslash_##SUFFIX##_recv<T, true>                                   \
          <<<grid, block, 0, stream>>>(U, dest, params, backward, forward);     \
    } else {                                                                   \
      wilson_dslash_##SUFFIX##_recv<T, false>                                  \
          <<<grid, block, 0, stream>>>(U, dest, params, backward, forward);     \
    }                                                                          \
  } while (0)
  switch (dim) {
  case 0:
    _QCU_LAUNCH_RECV_(x);
    break;
  case 1:
    _QCU_LAUNCH_RECV_(y);
    break;
  case 2:
    _QCU_LAUNCH_RECV_(z);
    break;
  default:
    _QCU_LAUNCH_RECV_(t);
    break;
  }
#undef _QCU_LAUNCH_RECV_
}
} // namespace qcu
#endif
