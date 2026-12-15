#!/usr/bin/env python3
"""Direct production calls for the three PyQCU backends.

No command-line parsing or test harness: each function below is the actual
call sequence used by production code (Torch operator/solver, native
``QcuRuntime`` + ``Krylov`` operator adapter).  Import the functions in your
own driver or run this file for the Torch CPU example.
"""
from __future__ import annotations

import os

import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.cuda.linear_operator import CudaLinearOperator
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash, solver

DEFAULT_MASS = 0.05
DEFAULT_CSW = 1.160920226
DEFAULT_PHASE = (1, 1, 1, -1)


def make_torch_operator(U, mass=DEFAULT_MASS, csw=DEFAULT_CSW,
                        phase=DEFAULT_PHASE):
    kappa = 1.0 / (2.0 * float(mass) + 8.0)
    clover = dslash.make_clover(U=U, kappa=float(kappa), csw=float(csw))
    return dslash.operator(
        U=U, clover_term=clover, kappa=float(kappa),
        boundary_phase=tuple(phase), verbose=False)


def solve_torch(U, b, *, mass=DEFAULT_MASS, csw=DEFAULT_CSW,
                phase=DEFAULT_PHASE, atol=1e-8):
    operator = make_torch_operator(U, mass, csw, phase)
    x = solver.bistabcg(
        b=b, matvec=operator.matvec, tol=atol, max_iter=2000,
        x0=torch.zeros_like(b), if_rtol=True, verbose=False)
    residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
    return x, residual


def prepare_native_fields(runtime, U, b, phase):
    runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
        tools.encode_boundary_phase(phase))
    compact = define.lat_shape(runtime.params)
    gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=U.dtype,
                        device=runtime.device)
    gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()).to(runtime.device))
    rhs = torch.zeros((2, 4, 3, *compact), dtype=U.dtype,
                      device=runtime.device)
    rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()).to(runtime.device))
    runtime.configure(plan=define._SET_PLAN2_)
    clover_even, even_inv = runtime.make_clover(gauge, with_inverse=True, parity=0)
    clover_odd, odd_inv = runtime.make_clover(gauge, with_inverse=True, parity=1)
    return gauge, rhs, (clover_even, clover_odd, even_inv, odd_inv)


def solve_native(backend, U, b, *, mass=DEFAULT_MASS, csw=DEFAULT_CSW,
                 phase=DEFAULT_PHASE, atol=1e-8, mixed=False,
                 device=None, grid=None):
    """Direct standalone Clover BiCGStab call on KUPL or CUDA.

    ``mixed=True`` enables the genuine G40 mixed-precision Clover BiCGStab
    (c64 Krylov recurrence + c128 solution/reliable residual), which is
    independent of Legacy-MG.
    """
    if backend not in ("kupl", "cuda"):
        raise ValueError("backend must be 'kupl' or 'cuda'")
    if device is None:
        device = "cpu" if backend == "kupl" else "cuda:0"
    qcu_module = None
    if backend == "kupl":
        from pyqcu.kupl import qcu as qcu_module
    runtime = QcuRuntime.from_lattice(
        tuple(U.shape[-4:]), mass=mass, csw=csw, atol=atol,
        dtype=U.dtype, device=device, plan=1, max_iter=2000,
        grid=grid, qcu_module=qcu_module)
    gauge, rhs, clover = prepare_native_fields(runtime, U, b, phase)
    if mixed:
        key = ("KUPL_CLOVER_MIXED" if backend == "kupl"
               else "PYQCU_CLOVER_BISTABCG_MIXED")
        os.environ[key] = "1"
    operator_type = KuplLinearOperator if backend == "kupl" else CudaLinearOperator
    operator = operator_type(runtime=runtime, gauge=gauge, parity=1,
                             clover=clover)
    result = Krylov(
        backend=backend, method="bicgstab", operator=operator,
        control=BiCGStabControl(rtol=atol, max_iter=2000)).solve_result(rhs)
    x = tools.poooxyzt2oooxyzt(result.x.contiguous())
    reference = make_torch_operator(U, mass, csw, phase)
    residual = float(tools.norm(reference.matvec(x) - b) / tools.norm(b))
    return x, result.krylov_iterations, residual


if __name__ == "__main__":
    lat = (4, 4, 4, 8)
    device = torch.device("cpu")
    U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
    lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
    b = torch.randn((4, 3, *lat), dtype=torch.complex64, device=device)
    x, residual = solve_torch(U, b, atol=1e-5)
    print(f"torch Clover BiCGStab: residual={residual:.3e}")
    # Native calls use the same direct API (KUPL on CPU, CUDA on one DCU/rank):
    # x, iterations, residual = solve_native("kupl", U, b, atol=1e-5)
    # x, iterations, residual = solve_native("kupl", U, b, atol=1e-8, mixed=True)
    # x, iterations, residual = solve_native("cuda", U.to("cuda:0"),
    #                                        b.to("cuda:0"), atol=1e-8, mixed=True)
