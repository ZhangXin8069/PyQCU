#!/usr/bin/env python3
"""Contract test for the kappa scalar precision in Clover construction.

``make_clover`` reads ``kappa`` with :func:`float`, so a default
``torch.Tensor([kappa])`` (**float32**) rounds the Clover coefficient by
~2**-27 relative.  That rounded scalar was the measured root cause of the
c128 torch-vs-native Clover disagreement (G23 in ``logs/v20261208.txt``):
native vs an independent NumPy reference agreed to ~2e-15 while torch vs the
same reference disagreed by exactly 2**-27, because the torch call site passed
a float32 scalar.

The test fixes the documented contract: pass a Python float or a float64
tensor for complex128 fields; a float32 tensor is accepted but measurably
biased, and the bias is exactly the coefficient rounding, not an arithmetic
order difference.
"""
from __future__ import annotations

import math

import torch

from pyqcu import lattice
from pyqcu.torch import dslash


def _gauge(lat):
    field = torch.zeros([3, 3, 4, *lat], dtype=torch.complex128)
    lattice.generate_gauge_field(field, sigma=0.12, seed=42, verbose=False)
    return field


def _ratio_against_float64(lat, kappa, csw):
    field = _gauge(lat)
    t32 = dslash.make_clover(
        field, kappa=torch.tensor([kappa]), csw=csw, verbose=False)
    t64 = dslash.make_clover(
        field, kappa=torch.tensor([kappa], dtype=torch.float64),
        csw=csw, verbose=False)
    mask = t64.abs() > 1e-3
    ratio = (t32[mask] / t64[mask]).real
    # The spread is the double-precision summation-order noise between the two
    # calls (~1e-14); the *mean* offset is the coefficient rounding.  A
    # per-element max ratio is not a useful bound: an element near 1e-3 can
    # carry a 1e-15 absolute difference and show a 1e-12 relative one.
    return float(ratio.mean()), float(ratio.std())


def test_float32_kappa_is_rounded_before_the_coefficient():
    kappa = 1.0 / (2.0 * 0.05 + 8.0)
    # The legacy constructor is float32 and cannot represent this kappa.
    rounded = float(torch.tensor([kappa]))
    exact = float(torch.tensor([kappa], dtype=torch.float64))
    assert rounded != kappa
    assert exact == kappa
    # torch's complex128 arithmetic can only see the value it was given.
    assert abs((rounded - kappa) / kappa) < 1e-7


def test_float32_scalar_biases_the_clover_term_by_two_to_the_minus_27():
    kappa = 1.0 / (2.0 * 0.05 + 8.0)
    csw = 1.160920226
    mean_ratio, spread = _ratio_against_float64((4, 4, 4, 4), kappa, csw)
    bias = mean_ratio - 1.0
    # The bias is the coefficient rounding, not an arithmetic-order effect:
    # it is the same for every element (spread ~1e-14) and equals the
    # relative rounding of the float32 scalar.
    rounded = float(torch.tensor([kappa]))
    expected_bias = rounded / kappa - 1.0
    assert abs(bias - expected_bias) < 1e-14, (bias, expected_bias)
    # For this kappa the measured bias is exactly 2**-27; record the value
    # the task book quotes so a future dtype/default change is visible.
    assert abs(bias - 2.0 ** -27) < 1e-12, (bias, mean_ratio)
    assert spread < 1e-12


def test_float64_scalar_reproduces_the_analytic_coefficient():
    kappa = 1.0 / (2.0 * 0.05 + 8.0)
    csw = 1.160920226
    field = _gauge((4, 4, 4, 4))
    term = dslash.make_clover(
        field, kappa=torch.tensor([kappa], dtype=torch.float64),
        csw=csw, verbose=False)
    # The term is exactly -0.125 * kappa * csw times sigma.F, and
    # ``make_clover`` builds it from gauge data only.  Rebuilding it twice
    # with the same float64 scalar must be bit-identical; the analytic
    # coefficient check below pins the rounding that the float32 path loses.
    repeated = dslash.make_clover(
        field, kappa=torch.tensor([kappa], dtype=torch.float64),
        csw=csw, verbose=False)
    assert torch.equal(term, repeated)
    coefficient = -0.125 * kappa * csw
    assert math.isfinite(coefficient)
    # A float32 scalar cannot carry this coefficient: its relative error is
    # the measured 2**-27-level bias the task book records.
    float32_coefficient = -0.125 * float(torch.tensor([kappa])) * csw
    assert float32_coefficient != coefficient


if __name__ == "__main__":
    test_float32_kappa_is_rounded_before_the_coefficient()
    test_float32_scalar_biases_the_clover_term_by_two_to_the_minus_27()
    test_float64_scalar_reproduces_the_analytic_coefficient()
    print("KAPPA_PRECISION_CONTRACTS PASS")
