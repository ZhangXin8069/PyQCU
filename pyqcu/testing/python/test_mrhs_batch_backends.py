# [PASS-v20261221]
"""Consistency gates for batched Torch and KUPL MRHS paths.

Small-lattice tests compare the fused/batched group solve against the
single-source path with the same gauge, sources, and solver settings.  The
solution residual is recomputed independently with the Torch full Clover
operator so a backend cannot pass by only reporting its own residual.
"""
from __future__ import annotations

import math

import pytest
import torch

import pyqcu
from pyqcu import lattice
from pyqcu.torch import dslash

LAT = (4, 4, 4, 8)
MASS = 0.05
CSW = 1.0
KAPPA = 1.0 / (2.0 * MASS + 8.0)


def _inputs(seed: int = 17):
    gauge = torch.zeros((3, 3, 4, *LAT), dtype=torch.complex128)
    lattice.generate_gauge_field(gauge, sigma=0.15, seed=seed, verbose=False)
    generator = torch.Generator().manual_seed(seed + 1)
    sources = [
        torch.randn((4, 3, *LAT), dtype=torch.complex128, generator=generator)
        for _ in range(2)
    ]
    return gauge, sources


def _solve(gauge, sources, *, backend: str, mode: str, batch: int):
    outputs = [torch.zeros_like(source) for source in sources]
    kwargs = dict(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=sources,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=LAT,
        grid_size=(1, 1, 1, 1),
        qcu_verbose=0,
        mrhs_verbose=0,
        mrhs_batch=batch,
        backend=backend,
        mass=MASS,
        csw=CSW,
        atol=1e-6,
        max_iter=500,
        min_size=2,
        mg_grid=(2, 2, 2, 2),
        restart=5,
        seed=42,
    )
    if mode == "mg":
        kwargs.update(
            solver="multigrid", levels=2, dof=(12, 12),
            outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
            coarse_max_iter=8, coarse_tol_factor=1e5,
        )
    else:
        kwargs.update(solver="bicgstab", levels=1, outer="fgmres")
    solver = pyqcu.mrhs().give(**kwargs)
    solver.init()
    solver.run()
    report = solver.last_report
    solutions = [output.clone() for output in outputs]
    solver.end()
    return solutions, report


def _relative_difference(left, right) -> float:
    diff = left - right
    denominator = max(
        math.sqrt(float((right.real ** 2 + right.imag ** 2).sum())),
        1e-300)
    return math.sqrt(float((diff.real ** 2 + diff.imag ** 2).sum())) / denominator


def _independent_residual(gauge, solution, source) -> float:
    clover = dslash.make_clover(
        gauge, kappa=KAPPA, u_0=1.0, csw=CSW)
    operator = dslash.operator(
        U=gauge, clover_term=clover, kappa=KAPPA, u_0=1.0,
        boundary_phase=(1, 1, 1, 1), verbose=False)
    residual = operator.matvec(solution) - source
    denominator = max(
        math.sqrt(float((source.real ** 2 + source.imag ** 2).sum())),
        1e-300)
    return math.sqrt(
        float((residual.real ** 2 + residual.imag ** 2).sum())) / denominator


def _skip_if_kupl_unavailable(backend: str) -> None:
    if backend != "kupl":
        return
    try:
        from pyqcu.kupl import qcu as _qcu  # noqa: F401
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("backend", ["torch", "kupl"])
@pytest.mark.parametrize("mode", ["standalone", "mg"])
def test_batched_mrhs_matches_single_source(backend: str, mode: str):
    _skip_if_kupl_unavailable(backend)
    gauge, sources = _inputs()
    batched, batched_report = _solve(
        gauge, sources, backend=backend, mode=mode, batch=2)
    singles = []
    for source in sources:
        single, _ = _solve(
            gauge, [source], backend=backend, mode=mode, batch=1)
        singles.append(single[0])
    assert batched_report["fused_multi_rhs_kernel"] is True
    assert batched_report["native_multi_rhs_kernel"] is (backend == "kupl")
    assert batched_report["mode"] == "mrhs_shared_setup"
    assert len(batched_report["sources"]) == 2
    for index, (solution, single, source) in enumerate(
            zip(batched, singles, sources)):
        assert bool(torch.isfinite(solution).all())
        relative = _independent_residual(gauge, solution, source)
        assert relative <= 5e-6, (backend, mode, index, relative)
        difference = _relative_difference(solution, single)
        limit = 2e-4 if mode == "mg" else 2e-5
        assert difference <= limit, (backend, mode, index, difference)
        row = batched_report["sources"][index]
        assert row["converged"] is True
        assert row["relative_residual"] <= 1e-6
