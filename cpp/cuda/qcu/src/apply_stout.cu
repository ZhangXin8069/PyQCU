#include "../include/lattice_stout.h"
#include "../include/qcu.h"
#include "../python/pyqcu.h"
#pragma optimize(5)
using namespace qcu;

// Stout smearing of the gauge field.
//
// `_nstep`, `_rho`, `_dir_ignore` and `_staple_convention` are scalar ABI
// arguments rather than `params`/`argv` slots: `params int32[58]` is fully
// allocated (slot 57 is the last public one and `params[58..65]` already carries
// the boundary hop signs), and `argv real[8]` is full as well.  This mirrors the
// KUPL signature (`cpp/kupl/qcu/include/kupl/qcu.h:72-76`) so the two backends
// stay call-compatible.
//
// `_dir_ignore`: 0..3 ignore that direction (3D smearing, the ignored link is
// copied through unchanged), anything else is 4D.
// `_staple_convention`: 0 = QUDA (`U_nu^dagger`, gauge covariant), 1 = legacy
// (elementwise `conj(U_nu)`, not covariant).
void applyStoutSmearQcu(long long _gauge_out, long long _gauge_in,
                        long long _set_ptrs, long long _params, int _nstep,
                        double _rho, int _dir_ignore, int _staple_convention) {
  cudaDeviceSynchronize();
  void *gauge_out = (void *)_gauge_out;
  void *gauge_in = (void *)_gauge_in;
  void *set_ptrs = (void *)_set_ptrs;
  void *params = (void *)_params;
  int set_index = static_cast<int *>(params)[_SET_INDEX_];
  int data_type = static_cast<int *>(params)[_DATA_TYPE_];
  if (data_type == _LAT_C64_) {
    LatticeSet<float> *set_ptr =
        static_cast<LatticeSet<float> *>((void *)(static_cast<long long *>(
            set_ptrs)[set_index])); // define for apply_stout
    apply_stout_smear<float>(gauge_out, gauge_in, set_ptr, _nstep,
                             static_cast<float>(_rho), _dir_ignore,
                             _staple_convention == 0);
  } else if (data_type == _LAT_C128_) {
    LatticeSet<double> *set_ptr =
        static_cast<LatticeSet<double> *>((void *)(static_cast<long long *>(
            set_ptrs)[set_index])); // define for apply_stout
    apply_stout_smear<double>(gauge_out, gauge_in, set_ptr, _nstep, _rho,
                              _dir_ignore, _staple_convention == 0);
  } else {
    printf("data_type error\n");
  }
  cudaDeviceSynchronize();
}
