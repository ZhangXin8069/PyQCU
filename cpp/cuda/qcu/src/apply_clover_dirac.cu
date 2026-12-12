#include "../include/qcu.h"
#include "../python/pyqcu.h"
#pragma optimize(5)
using namespace qcu;
// Full-site Clover-Dirac matvec (no solve, no Schur preconditioning):
//   out_e = A_ee v_e - kappa D_eo v_o
//   out_o = A_oo v_o - kappa D_oe v_e
// The operator is the same one applyCloverBistabCgQcu solves; the U1
// full-operator Legacy MG uses it as its fine operator and in the 9-block
// tagged Galerkin probe.
void applyCloverDiracQcu(long long _fermion_out, long long _fermion_in,
                         long long _gauge, long long _clover_ee,
                         long long _clover_oo, long long _clover_ee_inv,
                         long long _clover_oo_inv, long long _set_ptrs,
                         long long _params) {
  void *fermion_out = (void *)_fermion_out;
  void *fermion_in = (void *)_fermion_in;
  void *gauge = (void *)_gauge;
  void *clover_ee = (void *)_clover_ee;
  void *clover_oo = (void *)_clover_oo;
  void *clover_ee_inv = (void *)_clover_ee_inv;
  void *clover_oo_inv = (void *)_clover_oo_inv;
  void *set_ptrs = (void *)_set_ptrs;
  void *params = (void *)_params;
  int set_index = static_cast<int *>(params)[_SET_INDEX_];
  int data_type = static_cast<int *>(params)[_DATA_TYPE_];
  if (data_type == _LAT_C64_) {
    LatticeSet<float> *set_ptr = static_cast<LatticeSet<float> *>(
        (void *)(static_cast<long long *>(set_ptrs)[set_index]));
    LatticeCloverBistabCg<float> _op;
    _op.give(set_ptr);
    _op.init(gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv);
    _op.dirac_full(fermion_out, fermion_in);
  } else if (data_type == _LAT_C128_) {
    LatticeSet<double> *set_ptr = static_cast<LatticeSet<double> *>(
        (void *)(static_cast<long long *>(set_ptrs)[set_index]));
    LatticeCloverBistabCg<double> _op;
    _op.give(set_ptr);
    _op.init(gauge, clover_ee, clover_oo, clover_ee_inv, clover_oo_inv);
    _op.dirac_full(fermion_out, fermion_in);
  } else {
    printf("data_type error\n");
  }
  cudaDeviceSynchronize();
}
