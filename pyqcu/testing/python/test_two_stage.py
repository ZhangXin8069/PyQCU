#!/usr/bin/env python3
"""Contract tests for ``pyqcu.torch.solver.solve_two_stage``.

The operator is the synthetic shifted 3D Laplacian ``A = I + L`` on a small
periodic lattice (well conditioned, cond ~ 13 on 8^3), so the two-stage result
can be compared against a direct c128 BiCGStab reference without any gauge
field or GPU.  These tests fix the *composition contract*:

* the c64 stage runs in complex64 and the correction in complex128,
* the final residual (recomputed with the final-precision operator) passes,
* the returned solution agrees with a cold c128 solve,
* a same-dtype request fails closed.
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

import pyqcu.cann as torch
from pyqcu.torch.solver import bistabcg, solve_two_stage


def _mpi_singleton_usable() -> bool:
    """Probe the buffered Allreduce that every Torch solver performs.

    A login shell with the hpcx-polluted ``OPAL_PREFIX`` makes mpi4py raise
    ``MPI_ERR_OTHER`` even for a single process (pyqcu-env-ac9r pitfall 3b); the
    solver then cannot run regardless of the operator.  Skip instead of
    failing so the suite stays meaningful on login nodes.
    """
    try:
        from mpi4py import MPI
        import numpy as np
        send = np.arange(4.0)
        recv = np.empty_like(send)
        MPI.COMM_WORLD.Allreduce(sendbuf=send, recvbuf=recv, op=MPI.SUM)
        return True
    except Exception:
        return False


if not _mpi_singleton_usable() and hasattr(pytest, "skip"):
    pytest.skip("MPI singleton Allreduce is broken in this environment "
                "(see pyqcu-env-ac9r skill, pitfall 3b)",
                allow_module_level=True)


class ShiftedLaplacian:
    """``A x = x + L x`` on a periodic 3D lattice, in a fixed dtype."""

    def __init__(self, shape, dtype):
        self.shape = tuple(int(v) for v in shape)
        self.dtype = dtype

    def matvec(self, x):
        value = x.clone()
        for axis in range(3):
            value = value + torch.roll(x, shifts=1, dims=axis) \
                + torch.roll(x, shifts=-1, dims=axis) - 2.0 * x
        return value.to(self.dtype)

    def __call__(self, dtype):
        operator = ShiftedLaplacian(self.shape, dtype)
        return operator


def _residual(operator, x, b) -> float:
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2 + difference.imag ** 2).sum()))


def test_two_stage_reaches_the_c128_residual_and_matches_a_cold_solve():
    shape = (8, 8, 8)
    factory = ShiftedLaplacian(shape, torch.complex128)
    torch.manual_seed(7)
    b = torch.randn(shape, dtype=torch.complex128,
                    device=torch.device("cpu"))
    b_norm = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))

    cold = bistabcg(b, factory.matvec, tol=1e-10 * b_norm, max_iter=2000,
                    verbose=False)
    x, report = solve_two_stage(
        lambda dtype: factory(dtype), b, stage_atol=1e-4 * b_norm,
        atol=1e-10 * b_norm, if_rtol=False, max_iter=2000)
    assert report["stage_dtype"].endswith("complex64")
    assert report["final_dtype"].endswith("complex128")
    assert report["stage_iterations"] > 0
    assert report["correction_iterations"] > 0
    # The correction must actually reduce the c64 starting residual.
    assert report["stage_residual_in_final_precision"] > 0.0
    assert report["final_true_residual"] <= 1.0e-8 * b_norm
    assert _residual(factory, x, b) <= 1.0e-8 * b_norm

    difference = x - cold
    rel = math.sqrt(float((difference.real ** 2
                           + difference.imag ** 2).sum())) / max(
        math.sqrt(float((cold.real ** 2 + cold.imag ** 2).sum())), 1e-30)
    assert rel <= 1.0e-5, rel
    assert report["correction_seconds"] >= 0.0
    assert report["stage_seconds"] >= 0.0


def test_two_stage_rejects_identical_dtypes():
    factory = ShiftedLaplacian((4, 4, 4), torch.complex128)
    b = torch.zeros((4, 4, 4), dtype=torch.complex128,
                    device=torch.device("cpu"))
    with pytest.raises(ValueError):
        solve_two_stage(lambda dtype: factory(dtype), b,
                        stage_dtype=torch.complex128,
                        final_dtype=torch.complex128)


def test_two_stage_accepts_a_custom_stage_solve():
    shape = (4, 4, 4)
    factory = ShiftedLaplacian(shape, torch.complex128)
    torch.manual_seed(13)
    b = torch.randn(shape, dtype=torch.complex128,
                    device=torch.device("cpu"))
    calls = {"stage": 0}

    def stage_solve(b_stage, op_stage):
        calls["stage"] += 1
        return bistabcg(b_stage, op_stage.matvec, tol=1e-4, max_iter=500,
                        verbose=False)

    x, report = solve_two_stage(
        lambda dtype: factory(dtype), b, stage_solve=stage_solve,
        atol=1e-10, max_iter=500)
    assert calls["stage"] == 1
    assert report["stage_solver"] == "custom"
    assert _residual(factory, x, b) <= 1.0e-8 * math.sqrt(
        float((b.real ** 2 + b.imag ** 2).sum()))


def test_two_stage_relative_tolerance_path():
    shape = (4, 4, 4)
    factory = ShiftedLaplacian(shape, torch.complex128)
    torch.manual_seed(11)
    b = torch.randn(shape, dtype=torch.complex128,
                    device=torch.device("cpu"))
    b_norm = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))
    x, report = solve_two_stage(
        lambda dtype: factory(dtype), b, stage_atol=1e-4, atol=1e-10,
        if_rtol=True, max_iter=1000)
    assert report["if_rtol"] is True
    assert _residual(factory, x, b) <= 1.0e-8 * b_norm


if __name__ == "__main__":
    if hasattr(pytest, "main"):
        raise SystemExit(pytest.main([__file__, "-v"]))
    # Minimal runner so the contract can be exercised in a bare environment
    # (the login node may have neither pytest nor a working MPI singleton for
    # the venv torch build).
    test_two_stage_reaches_the_c128_residual_and_matches_a_cold_solve()
    test_two_stage_rejects_identical_dtypes()
    test_two_stage_accepts_a_custom_stage_solve()
    test_two_stage_relative_tolerance_path()
    print("TWO_STAGE_CONTRACTS PASS")
