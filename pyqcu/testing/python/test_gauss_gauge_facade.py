# [PASS-v20261222]
"""Contract and real-kernel tests for the ``pyqcu.gauss_gauge`` facade."""
from __future__ import annotations

import pytest
import torch

import pyqcu


def _su3_errors(gauge):
    matrices = gauge.permute(3, 4, 5, 6, 2, 0, 1).reshape(-1, 3, 3)
    identity = torch.eye(3, dtype=gauge.dtype, device=gauge.device).expand_as(
        matrices)
    unitarity = float(
        torch.linalg.vector_norm(
            matrices.conj().transpose(-1, -2) @ matrices - identity)
        / torch.linalg.vector_norm(identity))
    determinant = float(torch.max(torch.abs(torch.linalg.det(matrices) - 1)))
    return unitarity, determinant


def _kupl_available():
    try:
        from pyqcu.kupl import qcu
        qcu._LIBRARY
        return qcu
    except (FileNotFoundError, OSError, ImportError):
        return None


def test_gauss_gauge_lazy_exports_and_hard_validation():
    assert pyqcu.GaussGauge is pyqcu.gauss_gauge
    assert pyqcu.gauss_gauge is not None
    lat = (4, 4, 4, 4)
    output = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    good = dict(
        local_gauge_out_list_in_CCDxyzt=[output],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1))
    m = pyqcu.gauss_gauge()
    with pytest.raises(ValueError):
        m.give(**{**good, "whole_lat_size": None})
    with pytest.raises(TypeError):
        m.give(**{**good, "local_gauge_out_list_in_CCDxyzt": output})
    with pytest.raises(ValueError):
        m.give(**{**good, "local_gauge_out_list_in_CCDxyzt": []})
    with pytest.raises(ValueError):
        m.give(**{**good, "gauss_gauge_batch": 2})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "bogus"})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "cuda"})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "kupl", "sigma": -0.1})
    with pytest.raises(TypeError):
        m.give(**{**good, "dtype": "complex128"})
    odd = torch.zeros((3, 3, 4, 4, 4, 4, 3), dtype=torch.complex64)
    with pytest.raises(ValueError):
        m.give(local_gauge_out_list_in_CCDxyzt=[odd],
               whole_lat_size=(4, 4, 4, 3), grid_size=(1, 1, 1, 1),
               backend="kupl")
    with pytest.raises(ValueError):
        m.give(local_gauge_out_list_in_CCDxyzt=[
            torch.zeros((3, 3, 4, 4, 4, 4, 2), dtype=torch.complex64)],
            whole_lat_size=(4, 4, 4, 4), grid_size=(1, 1, 1, 1))


def test_gauss_gauge_torch_lifecycle_batch_and_replacement():
    lat = (4, 4, 4, 8)
    outputs = [
        torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
        for _ in range(2)
    ]
    m = pyqcu.gauss_gauge()
    assert m.give(
        local_gauge_out_list_in_CCDxyzt=outputs,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        qcu_verbose=0, gauss_gauge_verbose=0, gauss_gauge_batch=2,
        backend="torch", seed=17, sigma=0.12,
        dtype="complex128", device="cpu") is m
    assert m.local_gauge_out_list_in_CCDxyzt is outputs
    m.init()
    assert m.initialized and m.init_seconds is not None
    returned = m.run()
    assert returned is outputs
    report = m.last_report
    assert report["backend"] == "torch"
    assert report["operator"] == "gauss_gauge"
    assert report["mode"] == "gauss_gauge_batch"
    assert report["gauss_gauge_batch"] == 2
    assert report["batch_count"] == 1
    assert report["source_count"] == 2
    assert [row["seed"] for row in report["sources"]] == [17, 18]
    for field, row in zip(outputs, report["sources"]):
        assert bool(torch.isfinite(field.real).all())
        assert bool(torch.isfinite(field.imag).all())
        unitarity, determinant = _su3_errors(field)
        assert unitarity < 2.0e-5
        assert determinant < 2.0e-5
        assert row["seconds"] >= 0.0
    assert not torch.equal(outputs[0], outputs[1])

    saved = [item.clone() for item in outputs]
    m.run()
    for field, previous in zip(outputs, saved):
        assert torch.equal(field, previous)

    new_output = [torch.zeros_like(outputs[0])]
    m.local_gauge_out_list_in_CCDxyzt = new_output
    m.gauss_gauge_batch = 1
    assert m.run() is new_output
    assert m.last_report["mode"] == "single_field_fallback"
    assert m.last_report["sources"][0]["seed"] == 17
    assert torch.equal(new_output[0], saved[0])
    m.end()
    assert not m.initialized
    m.end()
    with pytest.raises(RuntimeError):
        m.init()


def test_gauss_gauge_kupl_matches_direct_parity_conversion():
    qcu = _kupl_available()
    if qcu is None:
        pytest.skip("KUPL native library is unavailable")
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu import tools
    lat = (4, 4, 4, 4)
    output = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    m = pyqcu.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=[output],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        backend="kupl", seed=61, sigma=0.12).init()
    try:
        m.run()
        assert m.last_report["backend"] == "kupl"
        unitarity, determinant = _su3_errors(output)
        assert unitarity < 2.0e-5
        assert determinant < 2.0e-5
        repeated = output.clone()
        m.run()
        assert torch.equal(output, repeated)
    finally:
        m.end()
    runtime = QcuRuntime.from_lattice(
        lat, mass=0.05, csw=1.0, sigma=0.12, dtype=torch.complex64,
        device="cpu", plan=define._SET_PLAN_N_1_, seed=61,
        grid=(1, 1, 1, 1), qcu_module=qcu)
    gauge_eo = torch.empty((2, 3, 3, 4, 4, 4, 4, 2),
                           dtype=torch.complex64)
    runtime.call("applyGaussGaugeQcu", gauge_eo)
    expected = tools.poooxyzt2oooxyzt(gauge_eo)
    assert torch.equal(output, expected)
