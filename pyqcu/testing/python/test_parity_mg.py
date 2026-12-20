#!/usr/bin/env python3
# [PASS-v20261220]
"""Contract tests for the Torch parity (Schur) two-level Legacy hierarchy.

The hierarchy is built on the compact odd field ``[12, Lx, Ly, Lz, Lt//2]``
with a Schur-based null vector and a lazy ``R S P`` coarse operator.  The
solve still returns the full field (the even block is recovered with
``give_x_e``), so the acceptance gate is the true residual of the **full**
operator, plus agreement with the full-field hierarchy and a warm start.
"""
from __future__ import annotations

import math

import torch

from pyqcu import lattice, tools
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import LegacyMultigrid

LAT = (4, 4, 4, 8)
MASS = 0.05
CSW = 1.160920226
KAPPA = 1.0 / (2.0 * MASS + 8.0)
PHASE = (1, 1, 1, -1)


def _build(support_parity: bool, coarse_assets=None,
           outer_solver: str = "bicgstab", **kwargs):
    torch.manual_seed(21)
    U = torch.zeros([3, 3, 4, *LAT], dtype=torch.complex128)
    lattice.generate_gauge_field(U, sigma=0.12, seed=21, verbose=False)
    U = smear.stout_smear(U, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4)
    clover = dslash.make_clover(U, kappa=torch.Tensor([KAPPA]), csw=CSW)
    operator = dslash.operator(
        U=U, clover_term=clover, kappa=torch.Tensor([KAPPA]),
        u_0=torch.Tensor([1.0]), support_parity=False,
        boundary_phase=PHASE, verbose=False)
    mg = LegacyMultigrid(
        dtype_list=[torch.complex128, torch.complex128],
        device_list=[torch.device("cpu"), torch.device("cpu")],
        U=U, clover_term=clover, kappa=torch.Tensor([KAPPA]),
        min_size=2, max_level=2, mg_grid_size=(2, 2, 2, 2),
        dof_list=[12, 4], tol=1e-6, max_iter=2000,
        support_parity=support_parity, verbose=False,
        coarse_assets=coarse_assets, outer_solver=outer_solver,
        process_grid=(1, 1, 1, 1), boundary_phase=PHASE, **kwargs)
    mg.init()
    return mg, operator


def _rel_residual(operator, x, b):
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2
                            + difference.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1e-300)


def test_parity_two_level_solve_matches_the_full_operator():
    parity, operator = _build(support_parity=True)
    full, _ = _build(support_parity=False)
    generator = torch.Generator().manual_seed(5)
    b = torch.randn([4, 3, *LAT], dtype=torch.complex128, generator=generator)

    x_parity = parity.solve(b)
    assert tuple(x_parity.shape) == tuple(b.shape)
    assert bool(torch.isfinite(x_parity).all())
    parity_residual = _rel_residual(operator, x_parity, b)
    assert parity_residual <= 1e-5, parity_residual

    x_full = full.solve(b)
    full_residual = _rel_residual(operator, x_full, b)
    assert full_residual <= 1e-5, full_residual
    difference = x_parity - x_full
    relative = math.sqrt(float((difference.real ** 2
                                + difference.imag ** 2).sum())) / max(
        math.sqrt(float((x_full.real ** 2 + x_full.imag ** 2).sum())), 1e-300)
    assert relative <= 1e-3, relative

    # Warm start: the full-field x0 must be split to the odd block internally.
    x_warm = parity.solve(b, x0=x_parity)
    warm_residual = _rel_residual(operator, x_warm, b)
    assert warm_residual <= max(parity_residual * 10.0, 1e-6)

    parity.end()
    full.end()


def test_parity_deflated_coarse_correction_accepts_dof24():
    """G39: 8^3x16 + dof 24 must reach coarse_correct without shape error.

    The level-0 null vectors live on the compact odd field
    ``[12, Lx, Ly, Lz, Lt//2]``, so ``tools.prolong`` already returns that
    compact shape.  A second full-field ``oooxyzt2poooxyzt`` split here used
    to halve the time axis again and crash ``current_x + fine_error``
    (8 vs 4 at dim 4).  ``max_iter=1`` keeps the test fast; the deflated
    correction still runs before the first iteration.
    """
    lat = (8, 8, 8, 16)
    kappa = torch.tensor([KAPPA], dtype=torch.float32)
    U = torch.zeros([3, 3, 4, *lat], dtype=torch.complex64)
    lattice.generate_gauge_field(U, sigma=0.12, seed=39, verbose=False)
    clover = dslash.make_clover(U, kappa=kappa)
    generator = torch.Generator().manual_seed(39)
    b = torch.randn([4, 3, *lat], dtype=torch.complex64, generator=generator)
    mg = LegacyMultigrid(
        dtype_list=[torch.complex64, torch.complex64],
        device_list=[torch.device("cpu"), torch.device("cpu")],
        U=U, clover_term=clover, kappa=kappa,
        min_size=4, max_level=2, mg_grid_size=(2, 2, 2, 2),
        dof_list=[12, 24], tol=1e-6, max_iter=1, num_restart=1,
        support_parity=True, verbose=False, deflate=True,
        process_grid=(1, 1, 1, 1), boundary_phase=PHASE)
    mg.init()
    try:
        x = mg.solve(b)
        assert tuple(x.shape) == tuple(b.shape)
        assert bool(torch.isfinite(x).all())
        report = mg.last_solve_report
        corrections = report.get("corrections") or []
        assert corrections, "the deflated coarse correction did not run"
        assert corrections[0].get("applied") is True
    finally:
        mg.end()


def test_parity_cached_coarse_assets_match_lazy_galerkin():
    """Parity hierarchies consume the shared 33-tensor coarse cache format."""
    parity, operator = _build(support_parity=True)
    lonv = parity.lonv_list[0]
    hop_nn, hop_diag, sitting = tools.build_stencil(
        parity.op_list[0].matvec_parity, lonv, 4, 12,
        (4, 4, 4, 4), (2, 2, 2, 2), torch.complex128,
        torch.device("cpu"), verbose=False)
    cached, _ = _build(
        support_parity=True,
        coarse_assets=[{"lonv": lonv, "hnn": hop_nn,
                        "hdg": hop_diag, "sit": sitting}])
    try:
        generator = torch.Generator().manual_seed(77)
        coarse_vector = torch.randn(
            [4, 2, 2, 2, 2], dtype=torch.complex128,
            generator=generator)
        cached_action = cached.op_list[1].matvec(coarse_vector)
        lazy_action = parity.op_list[1].matvec(coarse_vector)
        difference = cached_action - lazy_action
        relative = math.sqrt(float((difference.real ** 2
                                    + difference.imag ** 2).sum())) / max(
            math.sqrt(float((lazy_action.real ** 2
                             + lazy_action.imag ** 2).sum())), 1e-300)
        assert relative <= 1e-12, relative
        assert len(cached.asset_identities) == 1

        rhs = torch.randn(
            [4, 3, *LAT], dtype=torch.complex128, generator=generator)
        solution = cached.solve(rhs)
        residual = _rel_residual(operator, solution, rhs)
        assert residual <= 1e-5, residual
    finally:
        parity.end()
        cached.end()


def test_fgmres_outer_with_mr_smoothing():
    """FGMRES(10) + MR-smoothed V-cycle reaches the full-operator gate."""
    parity, operator = _build(
        support_parity=True, outer_solver="fgmres")
    try:
        generator = torch.Generator().manual_seed(91)
        rhs = torch.randn(
            [4, 3, *LAT], dtype=torch.complex128, generator=generator)
        solution = parity.solve(rhs)
        residual = _rel_residual(operator, solution, rhs)
        report = parity.last_solve_report
        assert residual <= 1e-5, residual
        assert report["outer_solver"] == "FGMRES(10)"
        assert report["preconditioner"] == "v-cycle"
        assert parity.mu_pre == 0 and parity.mu_post == 20
        assert report["iterations"] >= 1
    finally:
        parity.end()


if __name__ == "__main__":
    test_parity_two_level_solve_matches_the_full_operator()
    test_parity_deflated_coarse_correction_accepts_dof24()
    test_parity_cached_coarse_assets_match_lazy_galerkin()
    test_fgmres_outer_with_mr_smoothing()
    print("PARITY_MG_CONTRACTS PASS")
