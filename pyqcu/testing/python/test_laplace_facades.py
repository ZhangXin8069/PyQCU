#!/usr/bin/env python3
# [PASS-v20261220]
"""Real-operator tests for pyqcu.laplace_matvec and pyqcu.laplace_eigen."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import pyqcu


def _identity_gauge(lat, dtype=torch.complex64):
    gauge = torch.zeros((3, 3, 3, *lat), dtype=dtype)
    eye = torch.eye(3, dtype=dtype)
    # Axes are [colour_out, colour_in, direction, x, y, z].
    gauge[...] = eye.view(3, 3, 1, 1, 1, 1)
    return gauge


def _random_gauge(lat, dtype=torch.complex64, seed=13):
    from pyqcu import lattice
    # Build a 4D gauge [3,3,4,x,y,z,t] and take the spatial slice at t=0,
    # directions x,y,z.
    gauge4 = torch.zeros((3, 3, 4, *lat, 4), dtype=dtype)
    lattice.generate_gauge_field(gauge4, sigma=0.12, seed=seed, verbose=False)
    return gauge4[:, :, :3, :, :, :, 0].contiguous()


def _reference_unit_gauge(field):
    return pyqcu.torch.tools._laplacian.laplacian_reference_matvec(field) \
        if hasattr(pyqcu, "torch") else None


def _unit_gauge_reference(field):
    out = 6.0 * field
    for axis in (-3, -2, -1):
        out = out - torch.roll(field, -1, axis) - torch.roll(field, 1, axis)
    return out


def test_lazy_aliases_and_hard_validation():
    assert pyqcu.dirac_mrhs is pyqcu.mrhs
    assert pyqcu.dirac_matvec is pyqcu.matvec
    assert pyqcu.laplace_eigen is not None
    assert pyqcu.LaplaceEigen is pyqcu.laplace_eigen
    assert pyqcu.LaplaceMatvec is pyqcu.laplace_matvec
    lat = (4, 4, 4)
    gauge = _identity_gauge(lat)
    field = torch.zeros((3, *lat), dtype=torch.complex64)
    out = torch.zeros_like(field)
    m = pyqcu.laplace_matvec()
    with pytest.raises(ValueError):
        m.give(local_fermion_out_list_in_Cxyz=[out],
               local_fermion_in_list_in_Cxyz=[field],
               local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
               grid_size=(1, 1, 1), matvec_batch=2)
    with pytest.raises(NotImplementedError):
        m.give(local_fermion_out_list_in_Cxyz=[out],
               local_fermion_in_list_in_Cxyz=[field],
               local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
               grid_size=(1, 1, 1), backend="kupl",
               boundary_phase=(-1, 1, 1, 1))
    with pytest.raises(TypeError):
        m.give(local_fermion_out_list_in_Cxyz=out,
               local_fermion_in_list_in_Cxyz=[field],
               local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
               grid_size=(1, 1, 1))


def test_laplace_matvec_torch_unit_and_gauge_batch_lifecycle():
    lat = (4, 4, 4)
    gauge = _random_gauge(lat, seed=17)
    generator = torch.Generator().manual_seed(5)
    inputs = [
        torch.complex(torch.randn((3, *lat), generator=generator),
                      torch.randn((3, *lat), generator=generator))
        for _ in range(4)
    ]
    outputs = [torch.zeros_like(value) for value in inputs]
    single_out = [torch.zeros_like(value) for value in inputs]
    m = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=outputs,
        local_fermion_in_list_in_Cxyz=inputs,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), matvec_batch=2, backend="torch").init()
    one = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=single_out,
        local_fermion_in_list_in_Cxyz=inputs,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), matvec_batch=1, backend="torch").init()
    try:
        m.run()
        one.run()
        assert m.last_report["mode"] == "matvec_batch"
        assert m.last_report["batched_kernel"] is True
        for a, b in zip(outputs, single_out):
            assert torch.allclose(a, b, rtol=0.0, atol=2e-5)
    finally:
        m.end()
        one.end()

    # Unit-gauge reference and arbitrary-gauge formula check.
    unit = _identity_gauge(lat)
    fields = [inputs[0], inputs[1]]
    unit_out = [torch.zeros_like(value) for value in fields]
    u = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=unit_out,
        local_fermion_in_list_in_Cxyz=fields,
        local_gauge_in_CCDxyz=unit, whole_lat_size=lat,
        grid_size=(1, 1, 1), matvec_batch=1, backend="torch").init()
    try:
        u.run()
        for value, got in zip(fields, unit_out):
            assert torch.allclose(got, _unit_gauge_reference(value),
                                  rtol=0.0, atol=2e-5)
    finally:
        u.end()

    # Arbitrary-gauge explicit stencil with roll.
    expected = 6.0 * inputs[0]
    for axis in range(3):
        u_mu = gauge[:, :, axis]
        x = inputs[0]
        fwd = torch.roll(x, -1, dims=axis + 1)
        bwd = torch.roll(x, 1, dims=axis + 1)
        expected = expected - torch.einsum("ocxyz,cxyz->oxyz", u_mu, fwd)
        g_bwd = torch.roll(u_mu, 1, dims=axis + 2)
        expected = expected - torch.einsum(
            "ocxyz,cxyz->oxyz", g_bwd.conj().transpose(0, 1), bwd)
    assert torch.allclose(outputs[0], expected, rtol=0.0, atol=2e-5)


def test_laplace_matvec_replace_lists_and_preserve_after_end():
    lat = (4, 4, 4)
    gauge = _identity_gauge(lat)
    inputs = [torch.randn((3, *lat), dtype=torch.complex64) for _ in range(2)]
    outputs = [torch.zeros_like(value) for value in inputs]
    m = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=outputs,
        local_fermion_in_list_in_Cxyz=inputs,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), matvec_batch=1, backend="torch").init()
    m.run()
    old = [value.clone() for value in outputs]
    new_in = [torch.randn((3, *lat), dtype=torch.complex64) for _ in range(2)]
    new_out = [torch.zeros_like(value) for value in new_in]
    new_in_copy = [value.clone() for value in new_in]
    m.local_fermion_in_list_in_Cxyz = new_in
    m.local_fermion_out_list_in_Cxyz = new_out
    assert m.run() is new_out
    for a, b in zip(outputs, old):
        assert torch.equal(a, b)
    for a, b in zip(new_in, new_in_copy):
        assert torch.equal(a, b)
    m.end()
    assert m.local_fermion_in_list_in_Cxyz is new_in
    assert m.local_fermion_out_list_in_Cxyz is new_out
    assert m.local_gauge_in_CCDxyz is gauge
    with pytest.raises(RuntimeError):
        m.init()


def test_laplace_matvec_kupl_matches_torch_on_gauge():
    try:
        from pyqcu.kupl import qcu
        qcu._LIBRARY
    except (FileNotFoundError, OSError, ImportError):
        pytest.skip("KUPL native library is unavailable")
    lat = (4, 4, 4)
    gauge = _random_gauge(lat, seed=23)
    inputs = [torch.randn((3, *lat), dtype=torch.complex64) for _ in range(2)]
    torch_out = [torch.zeros_like(v) for v in inputs]
    kupl_out = [torch.zeros_like(v) for v in inputs]
    t = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=torch_out,
        local_fermion_in_list_in_Cxyz=inputs,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), matvec_batch=2, backend="torch").init()
    k = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=kupl_out,
        local_fermion_in_list_in_Cxyz=inputs,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), matvec_batch=2, backend="kupl").init()
    try:
        t.run()
        k.run()
        for a, b in zip(torch_out, kupl_out):
            assert torch.allclose(a, b, rtol=2e-4, atol=2e-5)
    finally:
        t.end()
        k.end()


def test_laplace_eigen_torch_batches_and_def_lation():
    lat = (4, 4, 4)
    gauge = _identity_gauge(lat)
    # Two batches, n_conv=2 each; per-batch output tensor [n_conv,3,x,y,z].
    outputs = [
        torch.zeros((2, 3, *lat), dtype=torch.complex64),
        torch.zeros((2, 3, *lat), dtype=torch.complex64),
    ]
    m = pyqcu.laplace_eigen().give(
        local_laplace_eigen_out_list_in_ECxyz=outputs,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), laplace_eigen_batch=2, backend="torch",
        n_conv=2, ncv=32, tol=1e-6, atol=5e-6, max_iter=100, seed=11).init()
    try:
        ret = m.run()
        assert ret is outputs
        assert m.last_report["mode"] == "eigen_batch"
        assert m.last_report["batch_count"] == 2
        assert m.last_report["eigen_count"] == 4
        assert m.last_report["converged"] is True
        # Unit-gauge periodic has a colour-degenerate zero mode; the first
        # two Ritz values of each batch are ~0 and orthonormal.
        for out in outputs:
            for e in range(2):
                value = out[e]
                img = _unit_gauge_reference(value)
                residual = torch.linalg.vector_norm(img)
                assert float(residual) <= 1e-5
            gram = torch.stack([torch.stack([
                torch.vdot(out[i].reshape(-1), out[j].reshape(-1))
                for j in range(2)]) for i in range(2)])
            assert torch.allclose(
                gram, torch.eye(2, dtype=torch.complex64), atol=1e-5)
        # batches are independent: different seeds/start fields -> distinct
        assert not torch.allclose(outputs[0], outputs[1])
    finally:
        m.end()
    # A clean per-field two-batch test (n_conv=1).
    fields = [torch.zeros((3, *lat), dtype=torch.complex64) for _ in range(2)]
    starts = [torch.randn((3, *lat), dtype=torch.complex64) for _ in range(2)]
    m2 = pyqcu.laplace_eigen().give(
        local_laplace_eigen_out_list_in_ECxyz=fields,
        local_laplace_eigen_in_list_in_Cxyz=starts,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), laplace_eigen_batch=1, backend="torch",
        n_conv=1, ncv=24, tol=1e-6, atol=1e-6, max_iter=80, seed=5).init()
    try:
        m2.run()
        assert m2.last_report["batch_count"] == 2
        assert m2.last_report["mode"] == "single_batch_fallback"
        for out in fields:
            assert float(torch.linalg.vector_norm(
                _unit_gauge_reference(out))) <= 1e-5
    finally:
        m2.end()


def test_laplace_eigen_kupl_matches_torch():
    try:
        from pyqcu.kupl import qcu
        qcu._LIBRARY
    except (FileNotFoundError, OSError, ImportError):
        pytest.skip("KUPL native library is unavailable")
    lat = (4, 4, 4)
    gauge = _random_gauge(lat, seed=31)
    out_t = [torch.zeros((1, 3, *lat), dtype=torch.complex64)]
    out_k = [torch.zeros((1, 3, *lat), dtype=torch.complex64)]
    start = [torch.randn((3, *lat), dtype=torch.complex64)]
    t = pyqcu.laplace_eigen().give(
        local_laplace_eigen_out_list_in_ECxyz=out_t,
        local_laplace_eigen_in_list_in_Cxyz=start,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), backend="torch", n_conv=1, ncv=24,
        tol=1e-6, atol=1e-6, max_iter=80, seed=7).init()
    k = pyqcu.laplace_eigen().give(
        local_laplace_eigen_out_list_in_ECxyz=out_k,
        local_laplace_eigen_in_list_in_Cxyz=start,
        local_gauge_in_CCDxyz=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1), backend="kupl", n_conv=1, ncv=24,
        tol=2e-5, atol=2e-5, max_iter=80, seed=7).init()
    try:
        t.run()
        k.run()
        eval_t = t.last_report["results"][0]["evals"][0]
        eval_k = k.last_report["results"][0]["evals"][0]
        assert abs(eval_t - eval_k) <= 1e-4 * max(1.0, abs(eval_t))
        assert torch.allclose(out_t[0][0], out_k[0][0],
                              rtol=0.0, atol=2e-4)
    finally:
        t.end()
        k.end()
