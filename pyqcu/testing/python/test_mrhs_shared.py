#!/usr/bin/env python3
"""Contract tests for ``pyqcu.solver.solve_mrhs_shared``.

The synthetic operator is the SPD shifted Laplacian ``A = I - L`` on a small
periodic lattice (cond ~ 7 on 6^3), so a plain c128 BiCGStab per right-hand
side is an independent reference.  These tests fix the *shared-setup*
contract:

* ``setup`` is called exactly once for the whole block,
* every residual is recomputed by the facade with ``apply`` (not copied from
  the solver),
* per-RHS thresholds are ``max(rtol*||b_i||, atol)``,
* a caller-provided iteration counter is recorded per RHS,
* wrong backends / block sizes fail closed.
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
from pyqcu.api.config import MRHSControl
from pyqcu.solver import solve_mrhs_shared
from pyqcu.torch.solver import bistabcg


def _mpi_singleton_usable() -> bool:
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
    """``A = I - L`` (SPD): eigenvalues ``3 - 2 cos(theta) >= 1``.

    ``I + L`` is indefinite (eigenvalues down to -11) and BiCGStab breaks
    down on it at some volumes (measured: 6^3 diverges, 8^3 happens to
    converge).  The contract under test is the shared-setup facade, not
    BiCGStab's behaviour on an indefinite operator, so use the SPD sign.
    """

    def __init__(self, shape):
        self.shape = tuple(int(v) for v in shape)

    def matvec(self, x):
        value = x.clone()
        for axis in range(3):
            value = value - torch.roll(x, shifts=1, dims=axis) \
                - torch.roll(x, shifts=-1, dims=axis) + 2.0 * x
        return value


def _norm(value) -> float:
    return math.sqrt(float((value.real ** 2 + value.imag ** 2).sum()))


def _block(shape, batch, seed):
    # ``pyqcu.cann.randn`` does not forward a Generator; use the wrapped torch
    # module directly so the block is reproducible.
    generator = torch.Generator().manual_seed(seed)
    return torch.torch.randn((batch, *shape), dtype=torch.complex128,
                             generator=generator)


def test_shared_setup_is_called_once_and_residuals_are_independent():
    shape = (6, 6, 6)
    operator = ShiftedLaplacian(shape)
    block = _block(shape, 3, seed=11)
    calls = {"setup": 0, "iterations": []}

    def setup():
        calls["setup"] += 1
        return operator

    def solve(context, rhs):
        history = []
        solution = bistabcg(rhs, context.matvec, tol=1e-10, max_iter=2000,
                            verbose=False, history=history)
        calls["iterations"].append(len(history))
        return solution

    control = MRHSControl(rtol=1e-8, atol=1e-12, max_iter=2000,
                          block_size=3, convergence_policy="per_rhs")
    result = solve_mrhs_shared(
        backend="torch", setup=setup, solve=solve,
        apply=lambda context, field: context.matvec(field),
        iterations=lambda context, index: calls["iterations"][index],
        b_batch=block, control=control)

    assert calls["setup"] == 1
    assert result.converged is True
    assert result.method == "shared_setup"
    assert result.variant == "shared_setup"
    assert result.diagnostics["setup_calls"] == 1
    assert len(result.diagnostics["solve_seconds"]) == 3
    assert all(iteration > 0 for iteration in result.iterations)
    for index in range(3):
        # The facade's residual must equal an external recomputation.
        difference = operator.matvec(result.x[index]) - block[index]
        assert abs(result.true_residual[index] - _norm(difference)) <= 1e-12
        threshold = max(1e-8 * _norm(block[index]), 1e-12)
        assert result.true_residual[index] <= threshold
        assert abs(result.thresholds[index] - threshold) <= 1e-20
        # ... and the solution must match a cold reference solve.
        reference = bistabcg(block[index], operator.matvec,
                             tol=1e-10, max_iter=2000, verbose=False)
        assert _norm(result.x[index] - reference) <= 1e-7 * _norm(reference)


def test_wrong_backend_and_block_size_fail_closed():
    operator = ShiftedLaplacian((4, 4, 4))
    block = _block((4, 4, 4), 2, seed=5)
    control = MRHSControl(rtol=1e-8, atol=0.0, max_iter=100,
                          block_size=3, convergence_policy="per_rhs")
    with pytest.raises(ValueError):
        solve_mrhs_shared(
            backend="nope", setup=lambda: operator,
            solve=lambda context, rhs: rhs,
            apply=lambda context, field: field,
            b_batch=block, control=control)
    with pytest.raises(ValueError):
        solve_mrhs_shared(
            backend="torch", setup=lambda: operator,
            solve=lambda context, rhs: rhs,
            apply=lambda context, field: field,
            b_batch=block, control=control)


def test_non_callable_hooks_fail_closed():
    operator = ShiftedLaplacian((4, 4, 4))
    block = _block((4, 4, 4), 1, seed=7)
    control = MRHSControl(rtol=1e-8, atol=0.0, max_iter=10,
                          convergence_policy="per_rhs")
    with pytest.raises(TypeError):
        solve_mrhs_shared(
            backend="torch", setup=None,
            solve=lambda context, rhs: rhs,
            apply=lambda context, field: field,
            b_batch=block, control=control)
    with pytest.raises(TypeError):
        solve_mrhs_shared(
            backend="torch", setup=lambda: operator,
            solve=lambda context, rhs: rhs,
            apply="not callable",
            b_batch=block, control=control)


if __name__ == "__main__":
    if hasattr(pytest, "main"):
        raise SystemExit(pytest.main([__file__, "-v"]))
    test_shared_setup_is_called_once_and_residuals_are_independent()
    test_wrong_backend_and_block_size_fail_closed()
    test_non_callable_hooks_fail_closed()
    print("MRHS_SHARED_CONTRACTS PASS")
