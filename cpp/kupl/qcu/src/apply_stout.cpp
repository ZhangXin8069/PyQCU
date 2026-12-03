#include "kupl/qcu.h"

#include "api_common.hpp"

extern "C" {

void applyStoutSmearQcu(long long _gauge_out, long long _gauge_in,
                        long long _set_ptrs, long long _params, int _nstep,
                        double _rho, int _dir_ignore, int _staple_convention) {
  kupl::qcu::api::guarded("STOUT_SMEAR", [&] {
    kupl::qcu::api::lattice_set(_set_ptrs, _params)
        ->stout_smear(kupl::qcu::api::mutable_pointer(_gauge_out),
                      kupl::qcu::api::pointer(_gauge_in), _nstep, _rho,
                      _dir_ignore, _staple_convention == 0);
  });
}

} // extern "C"
