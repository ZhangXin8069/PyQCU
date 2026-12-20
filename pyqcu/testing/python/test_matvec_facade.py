#!/usr/bin/env python3
# [PASS-v20261220]
"""Contract and real-operator tests for the ``pyqcu.matvec`` facade."""
from __future__ import annotations

import pytest
import torch

import pyqcu


def _reference_clover_matvec(gauge, source, *, mass, csw):
    from pyqcu.torch import dslash
    kappa = 1.0 / (2.0 * mass + 8.0)
    clover = dslash.make_clover(
        gauge, kappa=kappa, u_0=1.0, csw=csw,
        support_parallel=False)
    op = dslash.operator(
        U=gauge, clover_term=clover, kappa=kappa, u_0=1.0, verbose=False)
    return op.matvec(source)


def _small_fields(lat, count, *, dtype=torch.complex64, seed=5):
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.complex(
            torch.randn((4, 3, *lat), generator=generator),
            torch.randn((4, 3, *lat), generator=generator)).to(dtype)
        for _ in range(count)
    ]


def test_matvec_lazy_exports():
    assert pyqcu.matvec is not None
    assert pyqcu.Matvec is pyqcu.matvec
    import pyqcu as package
    assert package.matvec is pyqcu.matvec


def test_matvec_hard_requires_lists_shapes_and_backend():
    lat = (4, 4, 4, 4)
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    field = torch.zeros((4, 3, *lat), dtype=torch.complex64)
    output = torch.zeros_like(field)
    good = dict(
        local_fermion_out_list_in_SCxyzt=[output],
        local_fermion_in_list_in_SCxyzt=[field],
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1))
    m = pyqcu.matvec()
    with pytest.raises(ValueError):
        m.give(**{**good, "whole_lat_size": None})
    with pytest.raises(TypeError):
        m.give(**{**good, "local_fermion_in_list_in_SCxyzt": field})
    with pytest.raises(ValueError):
        m.give(**{**good, "local_fermion_out_list_in_SCxyzt": [
            torch.zeros((4, 3, *lat[:-1]), dtype=torch.complex64)]})
    with pytest.raises(ValueError):
        m.give(**{**good, "matvec_batch": 2})
    with pytest.raises(TypeError):
        m.give(**{**good, "local_fermion_in_list_in_SCxyzt": [
            torch.zeros((4, 3, *lat), dtype=torch.complex128)]})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "bogus"})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "cuda"})
    with pytest.raises(NotImplementedError):
        m.give(**{**good, "backend": "kupl", "u_0": 2.0})


def test_matvec_torch_single_batch_lifecycle_and_mutation():
    lat = (4, 4, 4, 4)
    from pyqcu import lattice
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    lattice.generate_gauge_field(gauge, sigma=0.12, seed=17, verbose=False)
    inputs = _small_fields(lat, 4, seed=11)
    outputs = [torch.zeros_like(value) for value in inputs]
    m = pyqcu.matvec()
    assert m.give(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), qcu_verbose=0, matvec_verbose=0,
        matvec_batch=2, backend="torch", mass=0.1, csw=1.0) is m
    # Reference list and tensors are held by reference.
    assert m.local_fermion_in_list_in_SCxyzt is inputs
    assert m.local_fermion_out_list_in_SCxyzt is outputs
    assert m.local_gauge_in_CCDxyzt is gauge
    m.init()
    assert m.initialized and m.init_seconds is not None
    returned = m.run()
    assert returned is outputs
    assert m.last_report["mode"] == "matvec_batch"
    assert m.last_report["matvec_batch"] == 2
    assert m.last_report["batch_count"] == 2
    assert m.last_report["source_count"] == 4
    assert m.last_report["batched_kernel"] is True
    for source, output in zip(inputs, outputs):
        expected = _reference_clover_matvec(
            gauge, source, mass=0.1, csw=1.0)
        assert torch.allclose(output, expected, rtol=0.0, atol=2e-5)
    # Replace lists after init, switch to single-field fallback, and verify
    # old output tensors are untouched and input tensors are never modified.
    new_inputs = _small_fields(lat, 2, seed=29)
    new_outputs = [torch.zeros_like(value) for value in new_inputs]
    old_outputs = [value.clone() for value in outputs]
    input_clones = [value.clone() for value in new_inputs]
    m.local_fermion_in_list_in_SCxyzt = new_inputs
    m.local_fermion_out_list_in_SCxyzt = new_outputs
    m.matvec_batch = 1
    assert m.run() is new_outputs
    assert m.last_report["mode"] == "single_field_fallback"
    assert m.last_report["batched_kernel"] is False
    for source, output in zip(new_inputs, new_outputs):
        expected = _reference_clover_matvec(
            gauge, source, mass=0.1, csw=1.0)
        assert torch.allclose(output, expected, rtol=0.0, atol=2e-5)
    for old, saved in zip(outputs, old_outputs):
        assert torch.equal(old, saved)
    for value, saved in zip(new_inputs, input_clones):
        assert torch.equal(value, saved)
    m.end()
    assert not m.initialized
    # Inputs/outputs/gauge stay alive and are not cleared.
    assert m.local_fermion_in_list_in_SCxyzt is new_inputs
    assert m.local_fermion_out_list_in_SCxyzt is new_outputs
    assert m.local_gauge_in_CCDxyzt is gauge
    m.end()  # idempotent
    with pytest.raises(RuntimeError):
        m.init()
    # A new give() re-arms the instance.
    m2 = pyqcu.matvec()
    m2.give(**{
        "local_fermion_out_list_in_SCxyzt": [torch.zeros_like(inputs[0])],
        "local_fermion_in_list_in_SCxyzt": [inputs[0]],
        "local_gauge_in_CCDxyzt": gauge, "whole_lat_size": lat,
        "grid_size": (1, 1, 1, 1), "matvec_batch": 1,
        "backend": "torch", "mass": 0.1})
    m2.init()
    m2.run()
    m2.end()


def test_matvec_batch_torch_matches_single_and_tantiperiodic():
    lat = (4, 4, 4, 4)
    from pyqcu import lattice
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
    lattice.generate_gauge_field(gauge, sigma=0.1, seed=19, verbose=False)
    inputs = _small_fields(lat, 4, dtype=torch.complex128, seed=13)
    single_out = [torch.zeros_like(value) for value in inputs]
    batch_out = [torch.zeros_like(value) for value in inputs]
    single = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=single_out,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=1, backend="torch",
        mass=-0.277, csw=1.160920226, t_boundary=-1).init()
    batch = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=batch_out,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=4, backend="torch",
        mass=-0.277, csw=1.160920226, t_boundary=-1).init()
    try:
        single.run()
        batch.run()
        for a, b in zip(single_out, batch_out):
            assert torch.allclose(a, b, rtol=0.0, atol=1e-11)
        expected = _reference_clover_matvec(
            gauge, inputs[0], mass=-0.277, csw=1.160920226)
        # Reference above is periodic; compare t_boundary=-1 using direct
        # operator instance.
        from pyqcu.torch import dslash
        kappa = 1.0 / (2.0 * -0.277 + 8.0)
        clover = dslash.make_clover(
            gauge, kappa=kappa, u_0=1.0, csw=1.160920226)
        op = dslash.operator(
            U=gauge, clover_term=clover, kappa=kappa, u_0=1.0,
            verbose=False, t_boundary=-1)
        assert torch.allclose(single_out[0], op.matvec(inputs[0]),
                              rtol=0.0, atol=1e-11)
        assert not torch.allclose(single_out[0], expected, rtol=0.0, atol=1e-8)
    finally:
        single.end()
        batch.end()


def _kupl_available():
    try:
        from pyqcu.kupl import qcu
        qcu._LIBRARY
        return qcu
    except (FileNotFoundError, OSError, ImportError):
        return None


def test_matvec_kupl_native_matches_torch_for_multiple_fields():
    qcu = _kupl_available()
    if qcu is None:
        pytest.skip("KUPL native library is unavailable")
    lat = (4, 4, 4, 4)
    from pyqcu import lattice
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    lattice.generate_gauge_field(gauge, sigma=0.12, seed=23, verbose=False)
    inputs = _small_fields(lat, 4, seed=37)
    torch_out = [torch.zeros_like(value) for value in inputs]
    kupl_out = [torch.zeros_like(value) for value in inputs]
    t = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=torch_out,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=4, backend="torch",
        mass=0.17, csw=0.8, t_boundary=-1).init()
    k = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=kupl_out,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=2, backend="kupl",
        mass=0.17, csw=0.8, t_boundary=-1).init()
    try:
        t.run()
        k.run()
        assert k.last_report["mode"] == "matvec_batch"
        assert k.last_report["batched_kernel"] is False
        for ref, got in zip(torch_out, kupl_out):
            assert torch.allclose(got, ref, rtol=2e-4, atol=2e-5)
    finally:
        t.end()
        k.end()


def test_matvec_cuda_native_matches_torch_when_device_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/DCU device is unavailable")
    lat = (4, 4, 4, 4)
    from pyqcu import lattice
    gauge_cpu = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
    lattice.generate_gauge_field(gauge_cpu, sigma=0.12, seed=31, verbose=False)
    gauge = gauge_cpu.to("cuda")
    inputs_cpu = _small_fields(lat, 2, seed=41)
    inputs = [value.to("cuda") for value in inputs_cpu]
    torch_out = [torch.zeros_like(value) for value in inputs_cpu]
    cuda_out = [torch.zeros_like(value) for value in inputs]
    t = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=torch_out,
        local_fermion_in_list_in_SCxyzt=inputs_cpu,
        local_gauge_in_CCDxyzt=gauge_cpu, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=2, backend="torch",
        mass=0.17, csw=0.8, t_boundary=-1).init()
    c = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=cuda_out,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), matvec_batch=2, backend="cuda",
        mass=0.17, csw=0.8, t_boundary=-1).init()
    try:
        t.run()
        c.run()
        for ref, got in zip(torch_out, cuda_out):
            assert torch.allclose(
                got.detach().cpu(), ref, rtol=2e-4, atol=2e-5)
    finally:
        t.end()
        c.end()
