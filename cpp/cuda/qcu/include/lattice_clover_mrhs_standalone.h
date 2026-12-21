#ifndef _LATTICE_CLOVER_MRHS_STANDALONE_H
#define _LATTICE_CLOVER_MRHS_STANDALONE_H
#include "./lattice_set.h"
namespace qcu {
// Fused multi-RHS standalone Clover BiCGStab (even-even or symmetric
// odd-Schur preconditioning selected from the same environment/config rules
// as LatticeCloverBistabCg).  Input/output batch layout is the planar compact
// [parity0 block][parity1 block], each block holding n_rhs contiguous
// 12-component parity vectors of length set->lat_4dim_SC.
template <typename T>
void run_clover_bistabcg_multi_rhs(
    LatticeSet<T> *set_ptr, void *fermion_out_batch,
    const void *fermion_in_batch, void *gauge, void *clover_ee,
    void *clover_oo, void *clover_ee_inv, void *clover_oo_inv, int n_rhs,
    int rhs_tile, int *iterations_out, double *relative_out);
}  // namespace qcu
#endif
