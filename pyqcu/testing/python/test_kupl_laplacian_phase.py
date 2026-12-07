#!/usr/bin/env python3
"""KUPL 3D Laplacian boundary-phase contract (G22).

The native Laplacian now applies the four-direction boundary phase on the
global wrap: the forward hop at the global last site and the backward hop at
the global first site carry ``phase_sign(dim)``.  On a single rank this is the
local last/first site; on a decomposed axis only the rank owning the global
boundary applies the sign, which is what the deferred halo path checks.

The reference is ``laplacian_reference_matvec`` (torch), whose phase semantics
are documented in ``pyqcu/torch/tools/_laplacian.py``.
"""
from __future__ import annotations

import os

try:
    import pytest
except ImportError:  # clean login-node environment without pytest
    class _PytestShim:
        @staticmethod
        def skip(reason, allow_module_level=False):
            raise SystemExit(reason)

    pytest = _PytestShim()

try:
    import torch
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.kupl import qcu
    from pyqcu.torch.tools._laplacian import laplacian_reference_matvec
except Exception as exc:  # pragma: no cover - environment-dependent
    if hasattr(pytest, "skip"):
        pytest.skip(f"KUPL Laplacian imports failed: {exc}",
                    allow_module_level=True)
    raise

SHAPE = (4, 4, 4)
PHASES = ((1, 1, 1, 1), (-1, 1, 1, 1), (1, -1, 1, 1), (1, 1, -1, 1),
          (-1, -1, -1, 1))


def _phase_error(phase):
    os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
        str(int(value)) for value in phase)
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_] = SHAPE[0]
    params[define._LAT_Y_] = SHAPE[1]
    params[define._LAT_Z_] = SHAPE[2]
    params[define._LAT_T_] = 1
    params[define._LAT_XYZT_] = int(torch.tensor(SHAPE).prod())
    params[define._GRID_X_] = 1
    params[define._GRID_Y_] = 1
    params[define._GRID_Z_] = 1
    params[define._GRID_T_] = 1
    params[define._NODE_RANK_] = 0
    params[define._NODE_SIZE_] = 1
    params[define._DATA_TYPE_] = define._LAT_C64_
    params[define._SET_PLAN_] = define._SET_PLAN_N_2_
    argv = define.make_argv(0.1, csw=1.0)
    runtime = QcuRuntime(
        params=params, argv=argv,
        set_ptrs=torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64),
        device=torch.device("cpu"), lattice=(*SHAPE, 1), mass=0.1, csw=1.0,
        qcu_module=qcu)
    gauge = torch.zeros((3, 3, 3, *SHAPE), dtype=torch.complex64)
    gauge[:, :, :] = torch.eye(3, dtype=torch.complex64).reshape(
        3, 3, 1, 1, 1, 1)
    generator = torch.Generator().manual_seed(59)
    source = torch.complex(
        torch.randn((3, *SHAPE), generator=generator),
        torch.randn((3, *SHAPE), generator=generator))
    output = torch.empty_like(source)
    runtime.call("applyLaplacianQcu", output, source, gauge)
    expected = laplacian_reference_matvec(source, boundary_phase=phase)
    scale = float(expected.abs().max())
    return float((output - expected).abs().max()) / max(scale, 1e-30)


def test_all_four_direction_phase_combinations():
    for phase in PHASES:
        assert _phase_error(phase) <= 1e-6, phase


if __name__ == "__main__":
    test_all_four_direction_phase_combinations()
    print("KUPL_LAPLACIAN_PHASE_CONTRACTS PASS")
