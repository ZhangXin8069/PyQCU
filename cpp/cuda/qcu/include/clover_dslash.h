#ifndef _CLOVER_DSLASH_H
#define _CLOVER_DSLASH_H
#include "./lattice_complex.h"
namespace qcu {
template <typename T>
__global__ void make_clover(void *device_U, void *device_clover,
                            void *device_params, T clover_coefficient);
template <typename T>
__global__ void inverse_clover(void *device_clover, void *device_params);
template <typename T>
__global__ void check_clover_block_diagonal(const void *device_clover,
                                            void *device_params, int *flag);
template <typename T>
__global__ void give_clover(void *device_clover, void *device_dest,
                            void *device_params);
template <typename T>
__global__ void give_clover_block(void *device_clover, void *device_dest,
                                  void *device_params);
template <typename T>
__global__ void give_clover_to(void *device_clover, const void *device_src,
                               void *device_dest, void *device_params);
template <typename T>
__global__ void give_clover_to_block(void *device_clover,
                                     const void *device_src,
                                     void *device_dest, void *device_params);
template <typename T>
__global__ void give_clover_subtract(void *device_clover, const void *device_src,
                                     const void *device_subtract,
                                     void *device_dest, T scale,
                                     void *device_params);
template <typename T>
__global__ void give_clover_subtract_block(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params);
// Symmetric preconditioning form: dest = src - scale * (clover * subtract),
// where clover is the inverse Clover block (A_oo^-1).  Fuses the inverse
// matvec and the kappa^2 subtraction into one vector pass.
template <typename T>
__global__ void give_clover_inv_subtract(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params);
template <typename T>
__global__ void give_clover_inv_subtract_block(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params);
// Hermitian-compressed block-diagonal Clover (6x6 blocks, 36 complex/site).
template <typename DstT, typename SrcT>
__global__ void pack_clover_compact(const void *device_src, void *device_dst,
                                    void *device_params);
template <typename T>
__global__ void give_clover_compact_block(void *device_clover, void *device_dest,
                                          void *device_params);
template <typename T>
__global__ void give_clover_to_compact_block(void *device_clover,
                                             const void *device_src,
                                             void *device_dest,
                                             void *device_params);
// dest = src - scale * (C * subtract)
template <typename T>
__global__ void give_clover_compact_subtract(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params);
// dest = C * src - scale * subtract  (matches give_clover_subtract_block)
template <typename T>
__global__ void give_clover_with_subtract_compact(
    void *device_clover, const void *device_src, const void *device_subtract,
    void *device_dest, T scale, void *device_params);
template <typename T>
__global__ void pick_up_u_x(void *device_U, void *device_params,
                            void *device_u_b_x_send_vec,
                            void *device_u_f_x_send_vec);
template <typename T>
__global__ void pick_up_u_y(void *device_U, void *device_params,
                            void *device_u_b_y_send_vec,
                            void *device_u_f_y_send_vec);
template <typename T>
__global__ void pick_up_u_z(void *device_U, void *device_params,
                            void *device_u_b_z_send_vec,
                            void *device_u_f_z_send_vec);
template <typename T>
__global__ void pick_up_u_t(void *device_U, void *device_params,
                            void *device_u_b_t_send_vec,
                            void *device_u_f_t_send_vec);
template <typename T>
__global__ void
pick_up_u_xy(void *device_U, void *device_params,
             void *device_u_b_x_b_y_send_vec, void *device_u_f_x_b_y_send_vec,
             void *device_u_b_x_f_y_send_vec, void *device_u_f_x_f_y_send_vec);
template <typename T>
__global__ void
pick_up_u_xz(void *device_U, void *device_params,
             void *device_u_b_x_b_z_send_vec, void *device_u_f_x_b_z_send_vec,
             void *device_u_b_x_f_z_send_vec, void *device_u_f_x_f_z_send_vec);
template <typename T>
__global__ void
pick_up_u_xt(void *device_U, void *device_params,
             void *device_u_b_x_b_t_send_vec, void *device_u_f_x_b_t_send_vec,
             void *device_u_b_x_f_t_send_vec, void *device_u_f_x_f_t_send_vec);
template <typename T>
__global__ void
pick_up_u_yz(void *device_U, void *device_params,
             void *device_u_b_y_b_z_send_vec, void *device_u_f_y_b_z_send_vec,
             void *device_u_b_y_f_z_send_vec, void *device_u_f_y_f_z_send_vec);
template <typename T>
__global__ void
pick_up_u_yt(void *device_U, void *device_params,
             void *device_u_b_y_b_t_send_vec, void *device_u_f_y_b_t_send_vec,
             void *device_u_b_y_f_t_send_vec, void *device_u_f_y_f_t_send_vec);
template <typename T>
__global__ void
pick_up_u_zt(void *device_U, void *device_params,
             void *device_u_b_z_b_t_send_vec, void *device_u_f_z_b_t_send_vec,
             void *device_u_b_z_f_t_send_vec, void *device_u_f_z_f_t_send_vec);
template <typename T>
__global__ void make_clover_all(
    void *device_U, void *device_clover, void *device_params,
    T clover_coefficient,
    void *device_u_b_x_recv_vec, void *device_u_f_x_recv_vec,
    void *device_u_b_y_recv_vec, void *device_u_f_y_recv_vec,
    void *device_u_b_z_recv_vec, void *device_u_f_z_recv_vec,
    void *device_u_b_t_recv_vec, void *device_u_f_t_recv_vec,
    void *device_u_b_x_b_y_recv_vec, void *device_u_f_x_b_y_recv_vec,
    void *device_u_b_x_f_y_recv_vec, void *device_u_f_x_f_y_recv_vec,
    void *device_u_b_x_b_z_recv_vec, void *device_u_f_x_b_z_recv_vec,
    void *device_u_b_x_f_z_recv_vec, void *device_u_f_x_f_z_recv_vec,
    void *device_u_b_x_b_t_recv_vec, void *device_u_f_x_b_t_recv_vec,
    void *device_u_b_x_f_t_recv_vec, void *device_u_f_x_f_t_recv_vec,
    void *device_u_b_y_b_z_recv_vec, void *device_u_f_y_b_z_recv_vec,
    void *device_u_b_y_f_z_recv_vec, void *device_u_f_y_f_z_recv_vec,
    void *device_u_b_y_b_t_recv_vec, void *device_u_f_y_b_t_recv_vec,
    void *device_u_b_y_f_t_recv_vec, void *device_u_f_y_f_t_recv_vec,
    void *device_u_b_z_b_t_recv_vec, void *device_u_f_z_b_t_recv_vec,
    void *device_u_b_z_f_t_recv_vec, void *device_u_f_z_f_t_recv_vec);
} // namespace qcu
#endif
