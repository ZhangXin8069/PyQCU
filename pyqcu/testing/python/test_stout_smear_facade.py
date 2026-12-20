#!/usr/bin/env python3
# [PASS-v20261220]
"""Contract and real-kernel tests for the ``pyqcu.stout_smear`` facade."""
from __future__ import annotations

import pytest
import torch

import pyqcu


def _random_gauge(lat, *, dtype=torch.complex64, seed=17):
    from pyqcu import lattice
    gauge = torch.zeros((3, 3, 4, *lat), dtype=dtype)
    lattice.generate_gauge_field(gauge, sigma=0.12, seed=seed, verbose=False)
    return gauge


def _kupl_available():
    try:
        from pyqcu.kupl import qcu
        qcu._LIBRARY
        return qcu
    except (FileNotFoundError, OSError, ImportError):
        return None


def test_stout_smear_lazy_exports_and_hard_validation():
    assert pyqcu.StoutSmear is pyqcu.stout_smear
    assert pyqcu.stout_smear is not None
    import pyqcu as package
    assert package.stout_smear is pyqcu.stout_smear
    lat = (4, 4, 4, 4)
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    output = torch.zeros_like(gauge)
    good = dict(
        local_gauge_out_list_in_CCDxyzt=[output],
        local_gauge_in_list_in_CCDxyzt=[gauge],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1))
    m = pyqcu.stout_smear()
    with pytest.raises(ValueError):
        m.give(**{**good, "whole_lat_size": None})
    with pytest.raises(TypeError):
        m.give(**{**good, "local_gauge_in_list_in_CCDxyzt": gauge})
    with pytest.raises(ValueError):
        m.give(**{**good, "stout_smear_batch": 2})
    with pytest.raises(ValueError):
        m.give(**{**good, "dir_ignore": 4, "backend": "bogus"})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "cuda"})
    with pytest.raises(ValueError):
        m.give(**{**good,
                  "local_gauge_out_list_in_CCDxyzt": [gauge]})
    with pytest.raises(ValueError):
        m.give(**{**good, "staple_convention": "bogus"})
    with pytest.raises(ValueError):
        m.give(**{**good, "nstep": -1})
    # Native backends require an even local time extent.
    odd = torch.zeros((3, 3, 4, 4, 4, 3), dtype=torch.complex64)
    with pytest.raises(ValueError):
        m.give(local_gauge_out_list_in_CCDxyzt=[torch.zeros_like(odd)],
               local_gauge_in_list_in_CCDxyzt=[odd],
               whole_lat_size=(4, 4, 4, 3), grid_size=(1, 1, 1, 1),
               backend="kupl")


def test_stout_smear_torch_lifecycle_batch_and_replacement():
    lat = (4, 4, 4, 4)
    gauge_a = _random_gauge(lat, seed=11)
    gauge_b = _random_gauge(lat, seed=12)
    inputs = [gauge_a, gauge_b]
    outputs = [torch.zeros_like(gauge_a), torch.zeros_like(gauge_b)]
    clones = [item.clone() for item in inputs]
    m = pyqcu.stout_smear()
    assert m.give(
        local_gauge_out_list_in_CCDxyzt=outputs,
        local_gauge_in_list_in_CCDxyzt=inputs,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        qcu_verbose=0, stout_smear_verbose=0, stout_smear_batch=2,
        backend="torch", nstep=1, rho=0.125, dir_ignore=4) is m
    assert m.local_gauge_in_list_in_CCDxyzt is inputs
    assert m.local_gauge_out_list_in_CCDxyzt is outputs
    m.init()
    assert m.initialized and m.init_seconds is not None
    returned = m.run()
    assert returned is outputs
    assert m.last_report["mode"] == "stout_smear_batch"
    assert m.last_report["stout_smear_batch"] == 2
    assert m.last_report["batch_count"] == 1
    assert m.last_report["source_count"] == 2
    assert m.last_report["staple_convention"] == "quda"
    from pyqcu.torch.smear import stout_smear as direct
    for source, output, saved in zip(inputs, outputs, clones):
        expected = direct(source, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4, staple_convention="quda")
        assert torch.allclose(output, expected, rtol=0.0, atol=2e-6)
        assert torch.equal(source, saved)

    # Replace both lists after init: run reads current attributes, leaves old
    # outputs untouched, and never modifies inputs.
    new_inputs = [_random_gauge(lat, seed=21)]
    new_outputs = [torch.zeros_like(new_inputs[0])]
    old_outputs = [item.clone() for item in outputs]
    m.local_gauge_in_list_in_CCDxyzt = new_inputs
    m.local_gauge_out_list_in_CCDxyzt = new_outputs
    m.stout_smear_batch = 1
    assert m.run() is new_outputs
    assert m.last_report["mode"] == "single_field_fallback"
    expected = direct(new_inputs[0], nstep=1, rho=0.125,
                      support_parallel=False, dir_ignore=4)
    assert torch.allclose(new_outputs[0], expected, rtol=0.0, atol=2e-6)
    for old, saved in zip(outputs, old_outputs):
        assert torch.equal(old, saved)
    m.end()
    assert not m.initialized
    assert m.local_gauge_in_list_in_CCDxyzt is new_inputs
    assert m.local_gauge_out_list_in_CCDxyzt is new_outputs
    m.end()  # idempotent
    with pytest.raises(RuntimeError):
        m.init()

    # nstep=0 copies the input identity through to a distinct output tensor.
    source = _random_gauge(lat, seed=31)
    output = torch.zeros_like(source)
    zero = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[output],
        local_gauge_in_list_in_CCDxyzt=[source],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        nstep=0, backend="torch").init()
    try:
        zero.run()
        assert torch.equal(output, source)
        assert output is not source
    finally:
        zero.end()


def test_stout_smear_kupl_matches_torch_and_dir_ignore():
    qcu = _kupl_available()
    if qcu is None:
        pytest.skip("KUPL native library is unavailable")
    lat = (4, 4, 4, 4)
    gauge = _random_gauge(lat, seed=23)
    torch_out = torch.zeros_like(gauge)
    kupl_out = torch.zeros_like(gauge)
    t = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[torch_out],
        local_gauge_in_list_in_CCDxyzt=[gauge],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        backend="torch", nstep=1, rho=0.125, dir_ignore=3).init()
    k = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[kupl_out],
        local_gauge_in_list_in_CCDxyzt=[gauge],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        backend="kupl", nstep=1, rho=0.125, dir_ignore=3).init()
    try:
        t.run()
        k.run()
        assert k.last_report["mode"] == "single_field_fallback"
        assert torch.allclose(kupl_out, torch_out, rtol=2e-4, atol=2e-5)
        # dir_ignore=3 passes the t links through exactly unchanged.
        assert torch.equal(kupl_out[:, :, 3], gauge[:, :, 3])
    finally:
        t.end()
        k.end()


def test_stout_smear_cuda_matches_torch_when_device_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/DCU device is unavailable")
    lat = (4, 4, 4, 4)
    gauge_cpu = _random_gauge(lat, seed=29)
    torch_out = torch.zeros_like(gauge_cpu)
    cuda_out = torch.zeros_like(gauge_cpu).to("cuda")
    t = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[torch_out],
        local_gauge_in_list_in_CCDxyzt=[gauge_cpu],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        backend="torch", nstep=1, rho=0.125, dir_ignore=4).init()
    c = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[cuda_out],
        local_gauge_in_list_in_CCDxyzt=[gauge_cpu.to("cuda")],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        backend="cuda", nstep=1, rho=0.125, dir_ignore=4).init()
    try:
        t.run()
        c.run()
        assert torch.allclose(cuda_out.cpu(), torch_out, rtol=2e-4, atol=2e-5)
    finally:
        t.end()
        c.end()
