#ifndef _PYQCU_H
#define _PYQCU_H
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void applyInitQcu(long long _set_ptrs, long long _params, long long _argv);
void applyEndQcu(long long _set_ptrs, long long _params);
void testWilsonDslashQcu(long long _fermion_out, long long _fermion_in,
                         long long _gauge, long long _set_ptrs,
                         long long _params);
void applyWilsonDslashQcu(long long _fermion_out, long long _fermion_in,
                          long long _gauge, long long _set_ptrs,
                          long long _params);
void testCloverDslashQcu(long long _fermion_out, long long _fermion_in,
                         long long _gauge, long long _set_ptrs,
                         long long _params);
void applyCloverDslashQcu(long long _fermion_out, long long _fermion_in,
                          long long _gauge, long long _set_ptrs,
                          long long _params);
void applyCloverDiracQcu(long long _fermion_out, long long _fermion_in,
                         long long _gauge, long long _clover_ee,
                         long long _clover_oo, long long _clover_ee_inv,
                         long long _clover_oo_inv, long long _set_ptrs,
                         long long _params);
void applyMultigridPhysicalProlongQcu(
    long long _fine_out, long long _coarse_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
void applyMultigridPhysicalRestrictQcu(
    long long _coarse_out, long long _fine_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc);
int applyMultigridACoarseSolveQcu(long long _x_out, long long _b_in,
                                  long long _sitting, long long _hop_nn,
                                  long long _hop_diag, long long _set_ptrs,
                                  long long _params, int max_iter, double tol);
void applyWilsonBistabCgQcu(long long _fermion_out, long long _fermion_in,
                            long long _gauge, long long _set_ptrs,
                            long long _params);
void applyWilsonBistabCgDslashQcu(long long _fermion_out, long long _fermion_in,
                                  long long _gauge, long long _set_ptrs,
                                  long long _params);
void applyWilsonCgQcu(long long _fermion_out, long long _fermion_in,
                      long long _gauge, long long _set_ptrs, long long _params);
void applyWilsonCgDslashQcu(long long _fermion_out, long long _fermion_in,
                            long long _gauge, long long _set_ptrs,
                            long long _params);
void applyLaplacianQcu(long long _laplacian_out, long long _laplacian_in,
                       long long _gauge, long long _set_ptrs,
                       long long _params);
// Stout smearing of the gauge field.  `_nstep`/`_rho`/`_dir_ignore`/
// `_staple_convention` are scalar arguments because `params int32[58]` and
// `argv real[8]` are fully allocated; this mirrors `applyStoutSmearQcu` in
// cpp/kupl/qcu/include/kupl/qcu.h:72-76.
//   `_dir_ignore`: 0..3 ignore that direction (3D; that link is copied
//                  through unchanged), anything else is 4D.
//   `_staple_convention`: 0 = QUDA `U_nu^dagger` (covariant), 1 = legacy
//                  elementwise `conj(U_nu)` (not covariant).
// `_gauge_out` must not alias `_gauge_in`.  Multi-rank is not supported yet:
// the kernel wraps every hop inside the local lattice and the entry point
// throws when the process grid is not 1x1x1x1.
void applyStoutSmearQcu(long long _gauge_out, long long _gauge_in,
                        long long _set_ptrs, long long _params, int _nstep,
                        double _rho, int _dir_ignore, int _staple_convention);
void applyCloverQcu(long long _clover, long long _gauge, long long _set_ptrs,
                    long long _params);
void applyCloversQcu(long long _clover, long long _clover_inv, long long _gauge,
                     long long _set_ptrs, long long _params);
void applyDslashQcu(long long _fermion_out, long long _fermion_in,
                    long long _gauge, long long _clover, long long _set_ptrs,
                    long long _params);
void applyGaussGaugeQcu(long long _gauge, long long _set_ptrs,
                        long long _params);
void applyCloverBistabCgQcu(long long _fermion_out, long long _fermion_in,
                            long long _gauge, long long _clover_ee,
                            long long _clover_oo, long long _clover_ee_inv,
                            long long _clover_oo_inv, long long _set_ptrs,
                            long long _params);
int getCloverBistabCgIterationsQcu(long long _set_ptrs, long long _params);
int applyCloverBistabCgMultiRhsQcu(
    long long _fermion_out_batch, long long _fermion_in_batch,
    long long _iterations_out, long long _relative_out, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params,
    int n_rhs, int rhs_tile);
void applyCloverBistabCgDslashQcu(long long _fermion_out, long long _fermion_in,
                                  long long _gauge, long long _clover_ee,
                                  long long _clover_oo,
                                  long long _clover_ee_inv,
                                  long long _clover_oo_inv, long long _set_ptrs,
                                  long long _params);
int applyCloverBistabCgPrepareQcu(
    long long _compact_rhs, long long _full_rhs, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params);
int applyCloverBistabCgReconstructQcu(
    long long _full_out, long long _full_rhs, long long _target_odd,
    long long _gauge, long long _clover_ee, long long _clover_oo,
    long long _clover_ee_inv, long long _clover_oo_inv,
    long long _set_ptrs, long long _params);
void applyMultigridRestrictQcu(long long _coarse_out, long long _fine_in,
                                long long _null_vecs, long long _set_ptrs,
                                long long _params);
void applyMultigridProLongQcu(long long _fine_out, long long _coarse_in,
                               long long _null_vecs, long long _set_ptrs,
                               long long _params);
void applyMultigridCoarseDslashQcu(long long _fermion_out, long long _fermion_in,
                                    long long _hopping, long long _sitting,
                                    long long _set_ptrs, long long _params);
void applyMultigridCoarseDslashWideQcu(long long _fermion_out,
                                       long long _fermion_in,
                                       long long _sitting, long long _hop_nn,
                                       long long _hop_diag, long long _set_ptrs,
                                       long long _params);
int applyMultigridLocalOrthogonalizeQcu(
    long long _flat_in, long long _blocked_out, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int data_type);
int applyMultigridBuildNullVectorsQcu(
    long long _blocked_out, long long _gauge, long long _clover_even,
    long long _clover_odd, long long _clover_even_inv,
    long long _clover_odd_inv, long long _set_ptrs, long long _params, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int nv_iters, unsigned long long seed, double nv_tol);
int applyMultigridBuildTransitionStencilQcu(
    long long _sitting, long long _hop_nn, long long _hop_diag,
    long long _null_vectors, long long _parent_sitting,
    long long _parent_hop_nn, long long _parent_hop_diag,
    long long _set_ptrs, long long _params, int E, int e, int Xf, int Yf,
    int Zf, int Tf, int Xc, int Yc, int Zc, int Tc, int batch_size);
int applyMultigridBuildStencilLocalQcu(
    long long _sitting, long long _hop_nn, long long _hop_diag,
    long long _null_vectors, long long _gauge, long long _clover_even,
    long long _clover_odd, long long _clover_even_inv,
    long long _clover_odd_inv, long long _set_ptrs, long long _params, int E,
    int e, int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int window, int batch_size, long long _null_vectors_left);
int applyMultigridStrictCoarseQcu(
    long long _fermion_out, long long _fermion_in, long long _links,
    long long _onsite_pair, long long _set_ptrs, long long _params,
    int E, int X, int Y, int Z, int T, int onsite_index);
int applyMultigridStrictMatPCQcu(
    long long _fermion_out, long long _fermion_in, long long _links,
    long long _scratch, long long _set_ptrs, long long _params,
    int E, int X, int Y, int Z, int T, int parity);
int applyMultigridStrictFineMatPCQcu(
    long long _fermion_out, long long _fermion_in, long long _gauge,
    long long _clover_ee, long long _clover_oo,
    long long _clover_ee_inv, long long _clover_oo_inv,
    long long _set_ptrs, long long _params, int parity);
int applyMultigridStrictPrepareQcu(
    long long _fermion_out, long long _full_rhs, long long _links,
    long long _onsite_pair, long long _scratch, long long _set_ptrs,
    long long _params, int E, int X, int Y, int Z, int T, int parity);
int applyMultigridStrictReconstructQcu(
    long long _full_out, long long _full_rhs, long long _target_solution,
    long long _links, long long _onsite_pair, long long _scratch,
    long long _set_ptrs, long long _params,
    int E, int X, int Y, int Z, int T, int parity);
int applyMultigridStrictRestrictQcu(
    long long _coarse_out, long long _fine_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity);
int applyMultigridStrictProLongQcu(
    long long _fine_out, long long _coarse_in, long long _null_vectors,
    long long _set_ptrs, long long _params, int E, int e,
    int Xf, int Yf, int Zf, int Tf, int Xc, int Yc, int Zc, int Tc,
    int parity);
int applyMultigridStrictVCycleQcu(
    long long _full_out, long long _full_rhs, long long _set_ptrs,
    long long _params, int start_level,
    unsigned long long *_allocated_bytes);
int applyMultigridStrictInitQcu(
    long long _set_ptrs, long long _params, int start_level,
    unsigned long long *_allocated_bytes);
int applyMultigridStrictEndQcu(long long _set_ptrs, long long _params);
int applyMultigridStrictFgmresQcu(
    long long _full_out, long long _full_rhs, long long _gauge,
    long long _clover_ee, long long _clover_oo,
    long long _clover_ee_inv, long long _clover_oo_inv,
    long long _fine_null_vectors, long long _set_ptrs, long long _params,
    int fine_E, int fine_X, int fine_Y, int fine_Z, int fine_T,
    int coarse_E, int coarse_X, int coarse_Y, int coarse_Z, int coarse_T,
    int element_bytes, int restart, int max_iter, double tolerance,
    int nu_pre, int nu_post, unsigned long long max_workspace_bytes,
    int *_iterations, int *_converged, double *_final_true_residual,
    unsigned long long *_allocated_bytes);
void applyCloverMultigridQcu(long long _fermion_out, long long _fermion_in,
                              long long _gauge, long long _clover_ee,
                              long long _clover_oo,
                              long long _clover_ee_inv,
                              long long _clover_oo_inv,
                              long long _set_ptrs,
                              long long _params);
int applyCloverMultigridPreconditionerInitQcu(
    long long _fermion_out, long long _fermion_in, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params);
int applyCloverMultigridPreconditionerQcu(long long _fermion_out,
                                          long long _fermion_in,
                                          long long _set_ptrs,
                                          long long _params);
int applyCloverMultigridGroupSolveQcu(long long _fermion_out,
                                      long long _fermion_in,
                                      long long _set_ptrs,
                                      long long _params);
int applyCloverMultigridMultiRhsQcu(long long _fermion_out_batch,
                                    long long _fermion_in_batch,
                                    long long _iterations_out,
                                    long long _relative_out,
                                    long long _set_ptrs, long long _params,
                                    int n_rhs, int rhs_tile);
int applyCloverMultigridPreconditionerEndQcu(long long _set_ptrs,
                                             long long _params);
int verifyCloverMultigridQcu(
    long long _fermion_out, long long _fermion_in, long long _gauge,
    long long _clover_ee, long long _clover_oo, long long _clover_ee_inv,
    long long _clover_oo_inv, long long _set_ptrs, long long _params);
#ifdef __cplusplus
}
#endif
#endif
