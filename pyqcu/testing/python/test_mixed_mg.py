#!/usr/bin/env python3
"""Contract tests for ``pyqcu.torch.solver._mixed_mg.MixedPrecisionVCycle``.

The synthetic hierarchy is a real two-level Torch Legacy hierarchy on a
4^4x8 lattice (build ~1 s).  The tests fix the composition contract:

* ``apply`` accepts a complex128 residual and returns a complex128 correction
  of the same shape (the hierarchy itself is complex64);
* one V-cycle is finite and actually reduces the residual norm of the
  complex128 operator;
* the application counter advances once per call;
* a one-level hierarchy and a parity hierarchy are rejected.
"""
from __future__ import annotations

import math

try:
    import pytest
except ImportError:  # clean login-node environment without pytest
    class _PytestShim:
        @staticmethod
        def raises(exc_type):
            class _Raises:
                def __enter__(self):
                    return self

                def __exit__(self, exc, value, traceback):
                    if exc is None:
                        raise AssertionError(f"expected {exc_type.__name__}")
                    return issubclass(exc, exc_type)
            return _Raises()

    pytest = _PytestShim()

import torch

from pyqcu import lattice
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import (
    LegacyCyclePreconditioner, LegacyMultigrid, MixedPrecisionVCycle,
)

LAT = (4, 4, 4, 8)
MASS = 0.05
CSW = 1.160920226
KAPPA = 1.0 / (2.0 * MASS + 8.0)
PHASE = (1, 1, 1, -1)


def _fixture(support_parity: bool = False, levels: int = 2):
    torch.manual_seed(11)
    U = torch.zeros([3, 3, 4, *LAT], dtype=torch.complex128)
    lattice.generate_gauge_field(U, sigma=0.12, seed=11, verbose=False)
    U = smear.stout_smear(U, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4)
    clover = dslash.make_clover(U, kappa=torch.Tensor([KAPPA]), csw=CSW)
    operator128 = dslash.operator(
        U=U, clover_term=clover, kappa=torch.Tensor([KAPPA]),
        u_0=torch.Tensor([1.0]), support_parity=False,
        boundary_phase=PHASE, verbose=False)
    mg = LegacyMultigrid(
        dtype_list=[torch.complex64] * levels,
        device_list=[torch.device("cpu")] * levels,
        U=U.to(torch.complex64), clover_term=clover.to(torch.complex64),
        kappa=torch.Tensor([KAPPA]), min_size=2, max_level=levels,
        mg_grid_size=(2, 2, 2, 2), dof_list=[12, 4][:levels],
        tol=1e-6, max_iter=100, support_parity=support_parity,
        verbose=False, process_grid=(1, 1, 1, 1), boundary_phase=PHASE)
    mg.init()
    return mg, operator128


def _norm(field):
    return math.sqrt(float((field.real ** 2 + field.imag ** 2).sum()))


def test_vcycle_preserves_layout_and_reduces_the_true_residual():
    mg, operator128 = _fixture()
    vcycle = MixedPrecisionVCycle(mg, nu_pre=1, nu_post=1, coarse_iters=4)
    generator = torch.Generator().manual_seed(5)
    residual = torch.randn([4, 3, *LAT], dtype=torch.complex128,
                           generator=generator)

    correction = vcycle.apply(residual)
    assert correction.dtype == torch.complex128
    assert tuple(correction.shape) == tuple(residual.shape)
    assert bool(torch.isfinite(correction).all())
    assert vcycle.applications == 1

    before = _norm(residual)
    after = _norm(residual - operator128.matvec(correction))
    assert after < before, (before, after)
    assert vcycle.seconds >= 0.0
    mg.end()


def test_cycle_preconditioner_reduces_the_residual():
    mg, operator128 = _fixture()
    preconditioner = LegacyCyclePreconditioner(
        mg, inner_tol=0.6, inner_iter=4)
    generator = torch.Generator().manual_seed(13)
    residual = torch.randn([4, 3, *LAT], dtype=torch.complex128,
                           generator=generator)
    correction = preconditioner.apply(residual)
    assert correction.dtype == torch.complex128
    assert tuple(correction.shape) == tuple(residual.shape)
    assert bool(torch.isfinite(correction).all())
    assert preconditioner.applications == 1
    before = _norm(residual)
    after = _norm(residual - operator128.matvec(correction))
    assert after < before, (before, after)
    mg.end()


def test_vcycle_accepts_a_complex64_residual():
    mg, _ = _fixture()
    vcycle = MixedPrecisionVCycle(mg, nu_pre=1, nu_post=1, coarse_iters=4)
    generator = torch.Generator().manual_seed(7)
    residual = torch.randn([4, 3, *LAT], dtype=torch.complex64,
                           generator=generator)
    correction = vcycle.apply(residual)
    assert correction.dtype == torch.complex64
    assert tuple(correction.shape) == tuple(residual.shape)
    assert bool(torch.isfinite(correction).all())
    mg.end()


def test_one_level_and_parity_hierarchies_are_rejected():
    mg_one, _ = _fixture(levels=1)
    with pytest.raises(ValueError):
        MixedPrecisionVCycle(mg_one)
    mg_one.end()

    mg_parity, _ = _fixture(support_parity=True)
    with pytest.raises(ValueError):
        MixedPrecisionVCycle(mg_parity)
    mg_parity.end()


if __name__ == "__main__":
    if hasattr(pytest, "main"):
        raise SystemExit(pytest.main([__file__, "-v"]))
    test_vcycle_preserves_layout_and_reduces_the_true_residual()
    test_cycle_preconditioner_reduces_the_residual()
    test_vcycle_accepts_a_complex64_residual()
    test_one_level_and_parity_hierarchies_are_rejected()
    print("MIXED_MG_CONTRACTS PASS")
