# [PASS-v20261222]
"""KUPL coverage for the physical (A-version) prolong/restrict and coarse solve."""
from __future__ import annotations

import ctypes
import math

import pytest
import torch

from pyqcu.cuda import QcuRuntime
from pyqcu.kupl import define
from pyqcu.kupl import qcu as _kupl_qcu


def _qcu():
    return _kupl_qcu


def _pointer(value):
    return 0 if value is None else value.data_ptr()


def test_kupl_physical_prolong_restrict_are_adjoint() -> None:
    qcu = _qcu()
    if define.size != 1:
        pytest.skip("Python binding smoke uses one MPI rank")
    E, e = 2, 3
    Xf, Yf, Zf, Tf = 4, 4, 4, 4
    Xc, Yc, Zc, Tc = 2, 2, 2, 1
    generator = torch.Generator().manual_seed(7)
    shape = (E, e, Xc, Xf // Xc, Yc, Yf // Yc, Zc, Zf // Zc, Tc, Tf // Tc)
    coarse_shape = (E, Xc, Yc, Zc, Tc)
    fine_shape = (2, e, Xf, Yf, Zf, Tf // 2)
    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._DATA_TYPE_] = define._LAT_C128_
    params[define._LAT_X_] = Xf
    params[define._LAT_Y_] = Yf
    params[define._LAT_Z_] = Zf
    params[define._LAT_T_] = Tf
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    for dtype, tolerance in ((torch.complex128, 1.0e-12),
                             (torch.complex64, 2.0e-5)):
        params[define._DATA_TYPE_] = (
            define._LAT_C128_ if dtype == torch.complex128
            else define._LAT_C64_)
        null = torch.randn(shape, dtype=dtype, generator=generator)
        coarse = torch.randn(coarse_shape, dtype=dtype, generator=generator)
        fine = torch.randn(fine_shape, dtype=dtype, generator=generator)
        fine_out = torch.zeros_like(fine)
        coarse_out = torch.zeros_like(coarse)
        qcu.applyMultigridPhysicalProlongQcu(
            fine_out, coarse, null, set_ptrs, params, E, e, Xf, Yf, Zf, Tf,
            Xc, Yc, Zc, Tc)
        qcu.applyMultigridPhysicalRestrictQcu(
            coarse_out, fine, null, set_ptrs, params, E, e, Xf, Yf, Zf, Tf,
            Xc, Yc, Zc, Tc)
        left = torch.sum(torch.conj(coarse_out) * coarse)
        right = torch.sum(torch.conj(fine) * fine_out)
        scale = max(float(torch.abs(left)), float(torch.abs(right)), 1.0)
        assert abs(complex(left - right)) <= tolerance * scale


@pytest.mark.skipif(define.size != 1, reason="Python binding smoke uses one MPI rank")
def test_kupl_a_coarse_solve_reduces_residual() -> None:
    qcu = _qcu()
    X, Y, Z, T = 2, 2, 2, 2
    E = 2
    generator = torch.Generator().manual_seed(11)
    runtime = QcuRuntime.from_lattice(
        (X, Y, Z, T), mass=0.17, csw=0.8, device="cpu", plan=0,
        grid=(1, 1, 1, 1), qcu_module=qcu)
    runtime.params[define._MG_LEVEL1_E_] = E
    runtime.params[define._MG_LEVEL1_X_] = X
    runtime.params[define._MG_LEVEL1_Y_] = Y
    runtime.params[define._MG_LEVEL1_Z_] = Z
    runtime.params[define._MG_LEVEL1_T_] = T
    runtime.params[define._DATA_TYPE_] = define._LAT_C128_
    sitting = torch.zeros((E, E, X, Y, Z, T), dtype=torch.complex128)
    for out in range(E):
        sitting[out, out] = torch.randn(
            (X, Y, Z, T), dtype=torch.complex128, generator=generator)
        sitting[out, out] += 2.0
    hop_nn = 0.05 * torch.randn(
        (2, 4, E, E, X, Y, Z, T), dtype=torch.complex128,
        generator=generator)
    hop_diag = 0.05 * torch.randn(
        (2, 2, 6, E, E, X, Y, Z, T), dtype=torch.complex128,
        generator=generator)
    b = torch.randn((E, X, Y, Z, T), dtype=torch.complex128,
                    generator=generator)
    x = torch.zeros_like(b)
    qcu.applyInitQcu(runtime.set_ptrs, runtime.params, runtime.argv)
    try:
        iterations = qcu.applyMultigridACoarseSolveQcu(
            x, b, sitting, hop_nn, hop_diag, runtime.set_ptrs,
            runtime.params, 100, 1.0e-8)
        assert iterations >= 0
        ax = torch.zeros_like(x)
        qcu.applyMultigridCoarseDslashWideQcu(
            ax, x, sitting, hop_nn, hop_diag, runtime.set_ptrs,
            runtime.params)
        residual = torch.linalg.vector_norm(ax - b).item()
        scale = torch.linalg.vector_norm(b).item()
        assert math.isfinite(residual)
        assert residual / max(scale, 1.0e-30) < 1.0e-5
    finally:
        qcu.applyEndQcu(runtime.set_ptrs, runtime.params)


def test_kupl_a_coarse_solve_accepts_null_diagonal() -> None:
    qcu = _qcu()
    if define.size != 1:
        pytest.skip("Python binding smoke uses one MPI rank")
    X, Y, Z, T = 2, 2, 2, 2
    E = 2
    generator = torch.Generator().manual_seed(13)
    runtime = QcuRuntime.from_lattice(
        (X, Y, Z, T), mass=0.17, csw=0.8, device="cpu", plan=0,
        grid=(1, 1, 1, 1), qcu_module=qcu)
    runtime.params[define._MG_LEVEL1_E_] = E
    runtime.params[define._MG_LEVEL1_X_] = X
    runtime.params[define._MG_LEVEL1_Y_] = Y
    runtime.params[define._MG_LEVEL1_Z_] = Z
    runtime.params[define._MG_LEVEL1_T_] = T
    runtime.params[define._DATA_TYPE_] = define._LAT_C128_
    sitting = torch.zeros((E, E, X, Y, Z, T), dtype=torch.complex128)
    for out in range(E):
        sitting[out, out] = 2.0
    hop_nn = 0.03 * torch.randn(
        (2, 4, E, E, X, Y, Z, T), dtype=torch.complex128,
        generator=generator)
    b = torch.randn((E, X, Y, Z, T), dtype=torch.complex128,
                    generator=generator)
    x = torch.zeros_like(b)
    qcu.applyInitQcu(runtime.set_ptrs, runtime.params, runtime.argv)
    try:
        iterations = qcu.applyMultigridACoarseSolveQcu(
            x, b, sitting, hop_nn, None, runtime.set_ptrs, runtime.params,
            50, 1.0e-8)
        assert iterations >= 0
        ax = torch.zeros_like(x)
        hop_diag = torch.zeros((2, 2, 6, E, E, X, Y, Z, T),
                               dtype=torch.complex128)
        qcu.applyMultigridCoarseDslashWideQcu(
            ax, x, sitting, hop_nn, hop_diag, runtime.set_ptrs,
            runtime.params)
        residual = torch.linalg.vector_norm(ax - b).item()
        assert residual / max(torch.linalg.vector_norm(b).item(),
                              1.0e-30) < 1.0e-5
    finally:
        qcu.applyEndQcu(runtime.set_ptrs, runtime.params)


@pytest.mark.skipif(define.size != 1, reason="Python binding smoke uses one MPI rank")
def test_kupl_group_solve_qcu_uses_persistent_workspace() -> None:
    import pyqcu
    from pyqcu import lattice, tools

    qcu = _qcu()
    lat = (4, 4, 4, 8)
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
    lattice.generate_gauge_field(gauge, sigma=0.15, seed=17, verbose=False)
    generator = torch.Generator().manual_seed(18)
    source = torch.randn((4, 3, *lat), dtype=torch.complex128,
                         generator=generator)
    output = torch.zeros_like(source)
    solver = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=[output],
        local_fermion_in_list_in_SCxyzt=[source],
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        qcu_verbose=0, mrhs_verbose=0, mrhs_batch=1, backend="kupl",
        mass=0.05, csw=1.0, atol=1e-6, max_iter=500, solver="multigrid",
        levels=2, dof=(12, 12), mg_grid=(2, 2, 2, 2), min_size=2,
        outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
        coarse_max_iter=8, coarse_tol_factor=1e5, restart=5, seed=42)
    solver.init()
    adapter = solver._solver
    adapter.begin_batch(grouped=True)
    try:
        tools.oooxyzt2poooxyzt(source, out=adapter._compact_rhs)
        adapter._compact_out.zero_()
        ce, co, cei, coi = adapter.clover
        session = adapter._batch_session
        status = session(
            "applyCloverMultigridPreconditionerInitQcu",
            adapter._compact_out, adapter._compact_rhs,
            adapter.gauge_compact, ce, co, cei, coi)
        assert status is None or int(status) == 0
        adapter._group_started = True
        status = qcu.applyCloverMultigridPreconditionerQcu(
            adapter._compact_out[0], adapter._compact_rhs[0],
            adapter.runtime.set_ptrs, adapter.runtime.params)
        assert status == 0
        assert torch.isfinite(adapter._compact_out[0]).all()
        adapter._compact_out.zero_()
        status = qcu.applyCloverMultigridGroupSolveQcu(
            adapter._compact_out, adapter._compact_rhs,
            adapter.runtime.set_ptrs, adapter.runtime.params)
        assert status == 0
        adapter._has_solution = True
        report = adapter.verify_solution(tolerance=1e-6)
        assert float(report["relative_residual"]) < 1.0e-5
    finally:
        adapter.end_batch()
        solver.end()
