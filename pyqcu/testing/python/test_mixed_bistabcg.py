#!/usr/bin/env python3
"""Contract tests for ``pyqcu.torch.solver.mixed_bistabcg``.

The operator is the synthetic shifted 3D Laplacian ``A = I + L`` on a small
periodic lattice, so the reliable-update result can be compared against a
direct c128 BiCGStab reference without a gauge field or a GPU.  The tests fix
the contract that matters for G40:

* the sloppy recurrence runs in complex64 while the solution and the
  authoritative residual stay in complex128;
* the c128 true residual reaches the requested target;
* the returned solution agrees with a cold c128 solve;
* chunk and max_iter are validated.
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
from pyqcu.torch.solver import bistabcg, mixed_bistabcg


def _mpi_singleton_usable() -> bool:
    """Probe the buffered Allreduce that every Torch solver performs."""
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


def _residual(operator, x, b) -> float:
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2 + difference.imag ** 2).sum()))


def test_mixed_bistabcg_reaches_c128_residual_and_matches_cold_solve():
    shape = (8, 8, 8)
    factory = ShiftedLaplacian(shape, torch.complex128)
    torch.manual_seed(7)
    b = torch.randn(shape, dtype=torch.complex128,
                    device=torch.device("cpu"))
    b_norm = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))

    cold = bistabcg(b, factory.matvec, tol=1e-10 * b_norm, max_iter=2000,
                    verbose=False)
    x, report = mixed_bistabcg(
        b, lambda dtype: ShiftedLaplacian(shape, dtype),
        low_dtype=torch.complex64, high_dtype=torch.complex128,
        tol=1e-10, if_rtol=True, max_iter=2000, chunk=20)
    assert report["low_dtype"].endswith("complex64")
    assert report["high_dtype"].endswith("complex128")
    assert report["refreshes"] >= 2
    assert report["iterations"] > 0
    assert report["sloppy_seconds"] >= 0.0
    assert report["refresh_seconds"] >= 0.0
    assert report["converged"] is True
    assert report["relative_true_residual"] <= 1.0e-8
    assert _residual(factory, x, b) <= 1.0e-8 * b_norm

    difference = x - cold
    rel = math.sqrt(float((difference.real ** 2
                           + difference.imag ** 2).sum())) / max(
        math.sqrt(float((cold.real ** 2 + cold.imag ** 2).sum())), 1e-30)
    assert rel <= 1.0e-5, rel


def test_mixed_bistabcg_absolute_tolerance_path():
    shape = (4, 4, 4)
    factory = ShiftedLaplacian(shape, torch.complex128)
    torch.manual_seed(11)
    b = torch.randn(shape, dtype=torch.complex128,
                    device=torch.device("cpu"))
    target = 1.0e-10
    x, report = mixed_bistabcg(
        b, lambda dtype: ShiftedLaplacian(shape, dtype),
        low_dtype=torch.complex64, high_dtype=torch.complex128,
        tol=target, if_rtol=False, max_iter=1000, chunk=10)
    assert report["converged"] is True
    assert report["true_residual"] <= target
    assert _residual(factory, x, b) <= target * 1.01


def test_mixed_bistabcg_validates_controls():
    shape = (4, 4, 4)
    b = torch.zeros(shape, dtype=torch.complex128,
                    device=torch.device("cpu"))
    factory = lambda dtype: ShiftedLaplacian(shape, dtype)
    with pytest.raises(ValueError):
        mixed_bistabcg(b, factory, chunk=0)
    with pytest.raises(ValueError):
        mixed_bistabcg(b, factory, max_iter=0)


if __name__ == "__main__":
    if hasattr(pytest, "main"):
        raise SystemExit(pytest.main([__file__, "-v"]))
    test_mixed_bistabcg_reaches_c128_residual_and_matches_cold_solve()
    test_mixed_bistabcg_absolute_tolerance_path()
    test_mixed_bistabcg_validates_controls()
    print("MIXED_BISTABCG_CONTRACTS PASS")
