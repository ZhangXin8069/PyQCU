#!/usr/bin/env python3
# [PASS-v20261220]
"""Contract tests for ``pyqcu.mrhs`` and the production layout helpers.

Pure Torch/NumPy (no GPU or external MPI ranks).  The mrhs solver backend is
replaced with a recording stand-in so the four-stage lifecycle, reference
semantics and mutable input/output lists are tested deterministically.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import pyqcu


def _complex_array(shape, dtype=np.complex128, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return np.ascontiguousarray(values.astype(dtype))


def test_top_level_lazy_exports_include_mrhs_and_helpers():
    assert pyqcu.mrhs is not None
    assert pyqcu.MRHS is pyqcu.mrhs
    for name in (
            "get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC",
            "get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT",
            "get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt",
            "get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX",
            "get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt",
            "save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN",
            "save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN",
            "get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt",
            "save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE",
            "get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt",
            "save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT",
            "save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT"):
        assert callable(getattr(pyqcu, name))


def test_local_gauge_from_lime_and_hdf5_and_torch(tmp_path):
    t_dim, z_dim, y_dim, x_dim = 8, 4, 4, 4
    raw = _complex_array((t_dim, z_dim, y_dim, x_dim, 4, 3, 3))
    whole = (x_dim, y_dim, z_dim, t_dim)
    grid = (2, 1, 1, 1)
    rank = 1
    expected = np.ascontiguousarray(
        raw[:, :, :, x_dim // 2:, :, :, :].transpose(5, 6, 4, 3, 2, 1, 0))
    got = pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
        raw, whole_lat_size=whole, grid_size=grid, rank=rank)
    assert np.array_equal(got, expected)
    # HDF5 array branch.
    canonical_global = np.ascontiguousarray(raw.transpose(5, 6, 4, 3, 2, 1, 0))
    got_h5 = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
        canonical_global, whole_lat_size=whole, grid_size=grid, rank=rank)
    assert np.array_equal(got_h5, expected)
    # HDF5 file branch reads the same local block.
    import h5py
    path = tmp_path / "gauge.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("data", data=canonical_global)
    got_file = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
        path, whole_lat_size=whole, grid_size=grid, rank=rank)
    assert np.array_equal(got_file, expected)
    # Torch input preserves type/device and values.
    got_torch = pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
        torch.from_numpy(raw), whole_lat_size=whole, grid_size=grid, rank=rank)
    assert isinstance(got_torch, torch.Tensor)
    assert torch.equal(got_torch, torch.from_numpy(expected))
    # Hard-form rejection.
    with pytest.raises(ValueError):
        pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
            raw[..., 0, :, :], whole_lat_size=whole, grid_size=grid)


def test_fermion_whole_local_and_laplace_eigen_helpers():
    shapes = (4, 3, 4, 4, 4, 8)
    field = _complex_array(shapes)
    # Single rank: whole == local, returned unchanged.
    same = pyqcu.get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
        field, whole_lat_size=(4, 4, 4, 8), grid_size=(1, 1, 1, 1))
    assert same is field
    # Global -> local slice with a non-trivial grid.
    local = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
        field, whole_lat_size=(4, 4, 4, 8), grid_size=(2, 1, 1, 1), rank=1)
    assert local.shape == (4, 3, 2, 4, 4, 8)
    assert np.array_equal(local, field[..., 2:, :, :, :])
    # Laplace eigen [N,C,Z,Y,X] -> local [N,C,x,y,z].
    eig = _complex_array((2, 3, 4, 4, 4), seed=3)
    local_eig = pyqcu.get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX(
        eig, whole_lat_size=(4, 4, 4), grid_size=(2, 1, 1), rank=1)
    expected = np.ascontiguousarray(eig[..., 2:].transpose(0, 1, 4, 3, 2))
    assert np.array_equal(local_eig, expected)
    # Legacy [N,Z,Y,X,C] and unbatched [C,Z,Y,X] forms.
    legacy = np.ascontiguousarray(eig.transpose(0, 2, 3, 4, 1))
    got_legacy = pyqcu.get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX(
        legacy, whole_lat_size=(4, 4, 4), grid_size=(2, 1, 1), rank=1)
    assert np.array_equal(got_legacy, expected)
    got_one = pyqcu.get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX(
        eig[0], whole_lat_size=(4, 4, 4), grid_size=(2, 1, 1), rank=1)
    assert got_one.shape == (3, 2, 4, 4)
    assert np.array_equal(got_one, expected[0])
    # Torch input preserves Torch type.
    got_torch = pyqcu.get_local_laplace_eigen_list_in_Cxyz_from_npy_laplace_eigen_list_in_CZYX(
        torch.from_numpy(eig), whole_lat_size=(4, 4, 4), grid_size=(2, 1, 1),
        rank=1)
    assert isinstance(got_torch, torch.Tensor)
    assert torch.equal(got_torch, torch.from_numpy(expected))


def test_perambulator_contraction_reduction_and_file_writers(tmp_path):
    rng = np.random.default_rng(11)
    lx, ly, lz, lt = 2, 4, 4, 3
    ne = 2
    spin = 4
    phi = (rng.normal(size=(ne, 3, lx, ly, lz))
           + 1j * rng.normal(size=(ne, 3, lx, ly, lz))).astype(np.complex128)
    phi = np.ascontiguousarray(phi)
    fields = [
        (rng.normal(size=(spin, 3, lx, ly, lz, lt))
         + 1j * rng.normal(size=(spin, 3, lx, ly, lz, lt))).astype(np.complex128)
        for _ in range(ne * spin)
    ]
    local_np = pyqcu.get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt(
        fields, phi, source_time=1)
    assert local_np.shape == (spin, spin, ne, 1)
    ref = np.zeros_like(local_np)
    for eigen in range(ne):
        for slot in range(spin):
            ref[:, slot, eigen, 0] = np.einsum(
                "cxyz,scxyz->s", np.conj(phi[eigen]),
                fields[eigen * spin + slot][..., 1], optimize=True)
    assert np.array_equal(local_np, ref)
    # Torch path on CPU (no CuPy) preserves Torch output.
    torch_fields = [torch.from_numpy(item) for item in fields]
    local_torch = pyqcu.get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt(
        torch_fields, torch.from_numpy(phi), source_time=1)
    assert isinstance(local_torch, torch.Tensor)
    assert torch.allclose(local_torch, torch.from_numpy(ref),
                          rtol=0.0, atol=1e-12)
    # Single-rank global reduction and writers.
    whole_np = pyqcu.get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN(local_np)
    assert np.array_equal(whole_np, ref)
    whole_torch = pyqcu.get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN(local_torch)
    assert isinstance(whole_torch, torch.Tensor)
    assert torch.allclose(whole_torch, torch.from_numpy(ref),
                          rtol=0.0, atol=1e-12)
    npy_path = tmp_path / "perambulator.npy"
    h5_path = tmp_path / "perambulator.h5"
    assert pyqcu.save_local_perambulator_in_SSEN_to_npy_whole_perambulator_in_SSEN(
        local_np, npy_path) == str(npy_path)
    assert np.array_equal(np.load(npy_path), ref)
    assert pyqcu.save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN(
        local_torch, h5_path) == str(h5_path)
    import h5py
    with h5py.File(h5_path, "r") as handle:
        assert np.allclose(handle["data"][...], ref, rtol=0.0, atol=1e-12)
        assert handle.attrs["layout"] == "[spin,spin,eigen,source]"
        assert handle.attrs["format"] == "pyqcu.perambulator.v1"


def test_sush_full_tSSEE_perambulator_cross_eigen_and_time(tmp_path):
    """refer/sush form keeps sink time and both eigen axes, unlike 12SC/SSEN."""
    lx, ly, lz, lt = 2, 4, 4, 3
    ne_sink, ne_source = 2, 2
    rng = np.random.default_rng(31)
    # Per-time sink eigenvectors: list[t][e][C,x,y,z].
    eigs_by_t = [
        [
            (rng.normal(size=(3, lx, ly, lz))
             + 1j * rng.normal(size=(3, lx, ly, lz))).astype(np.complex128)
            for _ in range(ne_sink)
        ]
        for _ in range(lt)
    ]
    fields = [
        (rng.normal(size=(4, 3, lx, ly, lz, lt))
         + 1j * rng.normal(size=(4, 3, lx, ly, lz, lt))).astype(np.complex128)
        for _ in range(ne_source * 4)
    ]
    local_np = (
        pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt(
            fields, eigs_by_t))
    assert local_np.shape == (lt, 4, 4, ne_sink, ne_source)
    ref = np.zeros_like(local_np)
    for t in range(lt):
        for src in range(ne_source):
            for sink_e in range(ne_sink):
                for slot in range(4):
                    field = fields[src * 4 + slot][..., t]
                    ref[t, :, slot, sink_e, src] = np.einsum(
                        "cxyz,scxyz->s", np.conj(eigs_by_t[t][sink_e]),
                        field, optimize=True)
    assert np.allclose(local_np, ref, rtol=0.0, atol=1e-12)
    # Torch path matches and preserves Torch container (CPU here).
    local_torch = (
        pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt(
            [torch.from_numpy(item) for item in fields],
            torch.from_numpy(np.stack([
                np.stack(eigs_by_t[t], axis=0) for t in range(lt)], axis=0))))
    assert isinstance(local_torch, torch.Tensor)
    assert torch.allclose(local_torch, torch.from_numpy(ref),
                          rtol=0.0, atol=1e-12)
    # Stacked [t, Ne, C, x, y, z] input and single-rank writers.
    stacked = np.stack([np.stack(eigs_by_t[t], axis=0)
                        for t in range(lt)], axis=0)
    assert np.array_equal(
        pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt(
            fields, stacked), local_np)
    whole = pyqcu.get_whole_perambulator_in_TSSEE_from_local_perambulator_in_tSSEE(
        local_np, whole_lat_size=(lx, ly, lz, lt), grid_size=(1, 1, 1, 1))
    assert np.allclose(whole, ref, rtol=0.0, atol=1e-12)
    npy_path = tmp_path / "sush_perambulator.npy"
    h5_path = tmp_path / "sush_perambulator.h5"
    assert pyqcu.save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE(
        local_np, npy_path, whole_lat_size=(lx, ly, lz, lt),
        grid_size=(1, 1, 1, 1)) == str(npy_path)
    assert np.allclose(np.load(npy_path), ref, rtol=0.0, atol=1e-12)
    assert pyqcu.save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE(
        local_np, h5_path, whole_lat_size=(lx, ly, lz, lt),
        grid_size=(1, 1, 1, 1)) == str(h5_path)
    import h5py
    with h5py.File(h5_path, "r") as handle:
        assert np.allclose(handle["data"][...], ref, rtol=0.0, atol=1e-12)
        assert handle.attrs["layout"] == (
            "[T,spin,spin,eigen_sink,eigen_source]")
    # Per-time nested list must have exactly local_t entries.
    with pytest.raises(ValueError):
        pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt(
            fields, eigs_by_t[:-1])


def test_huzc_12sc_point_propagator_is_distinct_from_sush_perambulator(tmp_path):
    """refer/huzc prop stacks 12 point-source fields; sush contracts eigenvectors."""
    lat = (2, 4, 4, 3)
    rng = np.random.default_rng(23)
    # 12 source spin/color point-source solutions, each [4,3,x,y,z,t].
    fields = [
        (rng.normal(size=(4, 3, *lat))
         + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
        for _ in range(12)
    ]
    local_np = (
        pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt(
            fields))
    assert local_np.shape == (12, 4, 3, *lat)
    assert all(np.array_equal(local_np[i], fields[i]) for i in range(12))
    # Torch input preserves Torch output/device/dtype (CPU here).
    torch_fields = [torch.from_numpy(item) for item in fields]
    local_torch = (
        pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt(
            torch_fields))
    assert isinstance(local_torch, torch.Tensor)
    assert torch.equal(local_torch, torch.from_numpy(local_np))
    # Single-rank gather and atomic npy/hdf5 writers.
    whole = pyqcu.get_whole_propagator_in_12SCXYZT_from_local_propagator_in_12SCxyzt(
        local_np, whole_lat_size=lat, grid_size=(1, 1, 1, 1))
    assert np.array_equal(whole, local_np)
    npy_path = tmp_path / "propagator.npy"
    h5_path = tmp_path / "propagator.h5"
    assert pyqcu.save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT(
        local_torch, npy_path, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1)) == str(npy_path)
    assert np.array_equal(np.load(npy_path), local_np)
    assert pyqcu.save_local_propagator_in_12SCxyzt_to_hdf5_whole_propagator_in_12SCXYZT(
        local_np, h5_path, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1)) == str(h5_path)
    import h5py
    with h5py.File(h5_path, "r") as handle:
        assert np.array_equal(handle["data"][...], local_np)
        assert handle.attrs["layout"] == (
            "[source_component,spin,color,x,y,z,t]")
        assert handle.attrs["format"] == "pyqcu.propagator.v1"
    # Hard form gates: exactly 12 homogeneous fields, no mixing.
    with pytest.raises(ValueError):
        pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt(
            fields[:-1])
    with pytest.raises(TypeError):
        pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt(
            [torch.from_numpy(item) for item in fields[:11]] + [fields[11]])


class _FakeLegacyMultigrid:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.init_called = 0
        self.close_called = 0
        self.solved = []
        self.last_solve_report = {"iterations": 7, "vcycles": 1,
                                  "full_relative_residual": 2.0e-9}
        type(self).instances.append(self)

    def init(self):
        self.init_called += 1
        return self

    def solve(self, source):
        self.solved.append(id(source))
        return source * 2

    def close(self):
        self.close_called += 1


def test_mrhs_four_stage_lifecycle_references_and_batch(monkeypatch):
    import pyqcu.torch.solver as solver_mod
    _FakeLegacyMultigrid.instances = []
    monkeypatch.setattr(solver_mod, "LegacyMultigrid", _FakeLegacyMultigrid)
    lat = (4, 4, 4, 8)
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
    inputs = [torch.ones((4, 3, *lat), dtype=torch.complex128)
              for _ in range(2)]
    outputs = [torch.zeros_like(value) for value in inputs]
    m = pyqcu.mrhs()
    with pytest.raises(ValueError):
        m.give(local_fermion_out_list_in_SCxyzt=outputs,
               local_fermion_in_list_in_SCxyzt=inputs,
               local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
               grid_size=(1, 1, 1, 1), mrhs_batch=3)
    returned = m.give(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        qcu_verbose=0, mrhs_verbose=0, mrhs_batch=2, backend="torch",
        mass=0.05, csw=1.0, atol=1e-6, max_iter=5, levels=1)
    assert returned is m
    # Stored by reference (no tensor/list copying).
    assert m.local_fermion_in_list_in_SCxyzt is inputs
    assert m.local_fermion_out_list_in_SCxyzt is outputs
    assert m.local_gauge_in_CCDxyzt is gauge
    m.init()
    fake = _FakeLegacyMultigrid.instances[-1]
    assert fake.init_called == 1
    assert fake.kwargs["U"] is gauge
    assert fake.kwargs["kappa"] == pytest.approx(1.0 / (2 * 0.05 + 8.0))
    first = m.run()
    assert first is outputs
    assert fake.solved == [id(inputs[0]), id(inputs[1])]
    assert torch.equal(outputs[0], inputs[0] * 2)
    assert m.last_report["mode"] == "mrhs_shared_setup"
    assert m.last_report["batch_count"] == 1
    # Replace both list attributes after init and run again: run must read the
    # current attributes and never touch the old output objects.
    new_inputs = [torch.full((4, 3, *lat), float(i + 3), dtype=torch.complex128)
                  for i in range(4)]
    new_outputs = [torch.zeros_like(value) for value in new_inputs]
    old_output_values = [value.clone() for value in outputs]
    m.local_fermion_in_list_in_SCxyzt = new_inputs
    m.local_fermion_out_list_in_SCxyzt = new_outputs
    m.mrhs_batch = 1
    second = m.run()
    import os
    assert os.environ.get("PYQCU_PROCESS_GRID") == "1,1,1,1"
    os.environ["PYQCU_PROCESS_GRID"] = "1,1,2,1"
    with pytest.raises(RuntimeError):
        m.run()
    os.environ["PYQCU_PROCESS_GRID"] = "1,1,1,1"
    assert second is new_outputs
    assert fake.solved[2:] == [id(value) for value in new_inputs]
    assert m.last_report["mode"] == "single_source_fallback"
    assert m.last_report["batch_count"] == 4
    assert torch.equal(new_outputs[2], new_inputs[2] * 2)
    for old, saved in zip(outputs, old_output_values):
        assert torch.equal(old, saved)
    m.end()
    assert fake.close_called == 1
    assert m.initialized is False
    # Inputs/outputs/gauge given to mrhs remain alive and untouched.
    assert m.local_fermion_in_list_in_SCxyzt is new_inputs
    assert m.local_fermion_out_list_in_SCxyzt is new_outputs
    assert m.local_gauge_in_CCDxyzt is gauge
    assert torch.equal(new_inputs[0], torch.full_like(new_inputs[0], 3.0))
    # A second end() is harmless.
    m.end()
    assert fake.close_called == 1
    # After end(), init() without a fresh give() fails closed.
    with pytest.raises(RuntimeError):
        m.init()


def test_mrhs_give_hard_requires_input_form_and_types():
    lat = (4, 4, 4, 8)
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
    input_field = torch.zeros((4, 3, *lat), dtype=torch.complex128)
    output_field = torch.zeros_like(input_field)
    good = dict(
        local_fermion_out_list_in_SCxyzt=[output_field],
        local_fermion_in_list_in_SCxyzt=[input_field],
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), mrhs_batch=1)
    m = pyqcu.mrhs()
    with pytest.raises(ValueError):
        m.give(**{**good, "whole_lat_size": None})
    with pytest.raises(ValueError):
        m.give(**{**good, "local_gauge_in_CCDxyzt": gauge[..., :2]})
    with pytest.raises(TypeError):
        m.give(**{**good, "local_fermion_in_list_in_SCxyzt": input_field})
    with pytest.raises(ValueError):
        m.give(**{**good,
                  "local_fermion_in_list_in_SCxyzt": [
                      torch.zeros((4, 3, *lat[:-1]),
                                  dtype=torch.complex128)]})
    with pytest.raises(TypeError):
        m.give(**{**good, "local_fermion_in_list_in_SCxyzt": [
            torch.zeros((4, 3, *lat), dtype=torch.complex64)]})
    with pytest.raises(ValueError):
        m.give(**{**good, "backend": "invalid-backend"})
    # fgmres and mixed_precision are accepted by the root facade parser.
    m.give(**{**good, "outer": "fgmres", "support_parity": True,
              "mixed_precision": False})
    with pytest.raises(ValueError):
        m.give(**{**good, "mu_post": -1})


def test_mrhs_non_divisor_batch_uses_final_tail_group(monkeypatch):
    import pyqcu.torch.solver as solver_mod
    _FakeLegacyMultigrid.instances = []
    monkeypatch.setattr(solver_mod, "LegacyMultigrid", _FakeLegacyMultigrid)
    lat = (4, 4, 4, 8)
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
    inputs = [
        torch.full((4, 3, *lat), float(index + 1),
                   dtype=torch.complex128)
        for index in range(5)
    ]
    outputs = [torch.zeros_like(value) for value in inputs]
    m = pyqcu.mrhs()
    m.give(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        qcu_verbose=0, mrhs_verbose=0, mrhs_batch=3, backend="torch",
        mass=0.05, csw=1.0, atol=1e-6, max_iter=5, levels=1)
    m.init()
    m.run()
    assert m.last_report["mode"] == "mrhs_shared_setup"
    assert m.last_report["batch_count"] == 2
    assert m.last_report["batch_sizes"] == [3, 2]
    assert len(m.last_report["sources"]) == 5
    for index, (source, output) in enumerate(zip(inputs, outputs)):
        assert torch.equal(output, source * 2)
        assert m.last_report["sources"][index]["source_index"] == index
    # A batch larger than the current input list remains fail-closed.
    m.mrhs_batch = 6
    with pytest.raises(ValueError):
        m.run()
    m.end()
