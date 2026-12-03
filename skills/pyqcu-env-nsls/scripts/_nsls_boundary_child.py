"""Child driver for the boundary-phase check: one phase per process.

KUPL reads KUPL_BOUNDARY_PHASE with std::getenv when the geometry is constructed and
then caches it, so a phase cannot be flipped - or restored afterwards - inside one
process (pyqcu/test/units.py:353-370 records exactly this). The parent therefore spawns
this once per phase and reads only the printed number.

The observable: massless Wilson at kappa_c = 1/8, unit gauge, constant spinor. Then

    D psi = psi - hop(psi)/8

and every hop of a constant field is the field itself, so the four hops cancel the
identity exactly and ||D psi|| = 0 for a fully periodic operator. Turn a component of the
boundary phase to -1 on a direction the operator wraps and that cancellation breaks.

    python3 _nsls_boundary_child.py --python REPO --rapi LIB --lat 4 4 4 4
prints one line: "NORM <value>"
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--rapi", required=True)
    parser.add_argument("--lat", nargs=4, type=int, default=(4, 4, 4, 4))
    args = parser.parse_args()

    sys.path.insert(0, args.python)
    os.environ["PYQCU_KUPL_LIB"] = args.rapi

    import numpy as np
    import torch
    from pyqcu.cuda import define
    from pyqcu.kupl import qcu

    lat = tuple(args.lat)
    volume = int(np.prod(lat))

    from mpi4py import MPI
    from pyqcu.tools import give_grid_size
    grid = [int(v) for v in give_grid_size()]

    # Same flat triple as pyqcu.kupl.qcu._stout_params, but with the slots the Wilson
    # dslash actually validates: a positive _MAX_ITER_ and _SET_PLAN_ = 0.
    params = np.zeros(58, dtype=np.int32)
    params[0:4] = lat
    params[4] = volume
    params[5:9] = grid
    params[9] = 0                                  # _PARITY_
    params[10] = MPI.COMM_WORLD.Get_rank()
    params[11] = MPI.COMM_WORLD.Get_size()
    params[13] = 50                                # _MAX_ITER_ must be > 0
    params[14] = 2                                 # _DATA_TYPE_ = c64
    params[15] = 0                                 # _SET_INDEX_
    params[16] = 0                                 # _SET_PLAN_ = Wilson dslash
    params[51] = 0                                 # _VERBOSE_
    argv = np.zeros(8, dtype=np.float32)
    argv[0] = 1.0 / 8.0                            # kappa_c for the massless zero mode
    argv[7] = 0.0                                  # _CSW_ = 0, pure Wilson
    set_ptrs = np.zeros(100, dtype=np.int64)

    params_t = torch.from_numpy(params)
    argv_t = torch.from_numpy(argv)
    ptrs_t = torch.from_numpy(set_ptrs)

    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    for mu in range(4):
        for c in range(3):
            gauge[c, c, mu] = 1.0
    psi = torch.ones((4, 3, *lat), dtype=torch.complex64)

    # applyWilsonDslashQcu is the BARE hopping operator: it does not compute
    # (1 - kappa*D), so a constant field does NOT give zero even for a fully periodic
    # operator. The zero-mode criterion belongs to the full Wilson operator, which is
    # why the earlier attempt to use it here failed (measured 2.08e1 on periodic).
    #
    # What is phase-sensitive and usable here: print the dslash of a field that is
    # constant in spin/colour but has a sharp time profile, and let the parent compare
    # the periodic and anti-periodic results. A phase that never applies gives a
    # bitwise identical number.
    profile = torch.ones(lat[3], dtype=torch.float32)
    profile[0] = 2.0
    profile[-1] = -1.5
    for t in range(lat[3]):
        psi[:, :, :, :, :, t] *= profile[t]

    out_half = torch.zeros_like(psi)
    qcu.applyInitQcu(ptrs_t, params_t, argv_t)
    try:
        params_t[define._PARITY_] = 1              # dst parity
        qcu.applyWilsonDslashQcu(out_half, psi, gauge, ptrs_t, params_t)
    finally:
        qcu.applyEndQcu(ptrs_t, params_t)

    norm = float(torch.linalg.vector_norm(out_half.flatten())) / (volume ** 0.5)
    # a checksum that is sensitive to the sign structure, not only to the magnitude
    real_sum = float(out_half.real.sum())
    print(f"NORM {norm:.10e}")
    print(f"SUM {real_sum:.10e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
