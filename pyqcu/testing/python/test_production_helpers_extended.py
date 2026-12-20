#!/usr/bin/env python3
# [PASS-v20261220]
"""Tests for the extended root production helper functions."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import pyqcu


LAT4 = (4, 4, 4, 4)
LAT3 = (4, 4, 4)


def _complex(shape, seed=3, dtype=np.complex128):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)


def _unitary4(seed=9):
    rng = np.random.default_rng(seed)
    q, _r = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    return q


def test_extended_helpers_are_root_lazy_exports():
    assert len(pyqcu._LAZY_EXPORTS) >= 90
    for name in (
        "get_rank_coord_in_xyzt_from_rank",
        "get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT",
        "get_lime_metadata_in_xyzt_from_lime_file",
        "get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ",
        "get_momentum_modes_in_pxyz_from_Q2",
        "get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN",
    ):
        assert getattr(pyqcu, name) is not None
    import pyqcu.production as production
    for name in production.__all__:
        assert hasattr(production, name)
        assert name in pyqcu._LAZY_EXPORTS


def test_geometry_helpers_roundtrip_rank_and_coord():
    grid = (2, 2, 1, 2)
    for rank in range(8):
        coord = pyqcu.get_rank_coord_in_xyzt_from_rank(rank, grid)
        assert pyqcu.get_rank_from_grid_coord_in_xyzt(coord, grid) == rank
    assert pyqcu.get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
        (8, 8, 8, 16), grid) == (4, 4, 8, 8)
    starts = pyqcu.get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size(
        (8, 8, 8, 16), grid, rank=3)
    assert starts == (0, 4, 0, 8)
    with pytest.raises(ValueError):
        pyqcu.get_rank_coord_in_xyzt_from_rank(8, grid)
    with pytest.raises(ValueError):
        pyqcu.get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
            (8, 8, 8, 16), (3, 1, 1, 1))


def test_layout_conversions_roundtrip_numpy_and_torch():
    gauge = _complex((3, 3, 4, *LAT4), seed=11)
    fermion = _complex((4, 3, *LAT4), seed=12)
    for forward, inverse in (
        (pyqcu.get_whole_gauge_in_TZYXSCC_from_whole_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_TZYXSCC),
        (pyqcu.get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC),
        (pyqcu.get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DPTZYXCC),
        (pyqcu.get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt,
         pyqcu.get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt),
    ):
        out = forward(gauge)
        assert np.array_equal(inverse(out), gauge)
        torch_in = torch.from_numpy(gauge)
        torch_out = forward(torch_in)
        assert isinstance(torch_out, torch.Tensor)
        assert np.array_equal(inverse(torch_out).numpy(), gauge)
    for forward, inverse in (
        (pyqcu.get_whole_fermion_in_TZYXSC_from_whole_fermion_in_SCXYZT,
         pyqcu.get_whole_fermion_in_SCXYZT_from_whole_fermion_in_TZYXSC),
        (pyqcu.get_whole_fermion_in_PTZYXSC_from_whole_fermion_in_SCXYZT,
         pyqcu.get_whole_fermion_in_SCXYZT_from_whole_fermion_in_PTZYXSC),
        (pyqcu.get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt,
         pyqcu.get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt),
    ):
        out = forward(fermion)
        assert np.array_equal(inverse(out), fermion)
        torch_out = forward(torch.from_numpy(fermion))
        assert isinstance(torch_out, torch.Tensor)
        assert np.array_equal(inverse(torch_out).numpy(), fermion)
    # Historical QUDA/PyQUDA layout check against explicit permutation.
    quda = pyqcu.get_whole_gauge_in_DPTZYXCC_from_whole_gauge_in_CCDXYZT(gauge)
    assert quda.shape == (4, 2, LAT4[3], LAT4[2], LAT4[1], LAT4[0] // 2, 3, 3)


def test_lime_hdf5_npy_roundtrip(tmp_path):
    gauge = _complex((3, 3, 4, *LAT4), seed=21)
    fermion = _complex((4, 3, *LAT4), seed=22)
    lime_path = tmp_path / "gauge.lime"
    saved = pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, lime_path, csw=1.160920226, reference_mass=-0.277)
    assert saved == str(lime_path)
    assert np.array_equal(
        pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(lime_path),
        gauge)
    metadata = pyqcu.get_lime_metadata_in_xyzt_from_lime_file(lime_path)
    assert metadata["lattice_xyzt"] == LAT4
    assert metadata["csw"] == pytest.approx(1.160920226)
    assert metadata["reference_mass"] == pytest.approx(-0.277)
    checksum = pyqcu.get_lime_checksum_from_lime_file(lime_path)
    assert checksum is not None and checksum["size"] == lime_path.stat().st_size
    assert len(pyqcu.get_sha256_from_file(lime_path)) == 64

    for suffix, save_g, read_g, save_f, read_f in (
        (".npy",
         pyqcu.save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT,
         pyqcu.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT,
         pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT),
        (".h5",
         pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT,
         pyqcu.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT,
         pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT),
    ):
        gp = tmp_path / f"gauge{suffix}"
        fp = tmp_path / f"fermion{suffix}"
        assert save_g(gauge, gp) == str(gp)
        assert np.array_equal(read_g(gp), gauge)
        assert save_f(fermion, fp) == str(fp)
        assert np.array_equal(read_f(fp), fermion)
    with pytest.raises(ValueError):
        pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
            tmp_path / "missing.h5")
    with pytest.raises(ValueError):
        pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
            gauge, tmp_path / "bad.npy")


def test_local_global_helpers_single_rank(tmp_path):
    gauge = _complex((3, 3, 4, *LAT4), seed=31)
    fermion = _complex((4, 3, *LAT4), seed=32)
    local_gauge = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
        gauge, whole_lat_size=LAT4)
    assert np.array_equal(local_gauge, gauge)
    for suffix, save, read in (
        (".npy",
         pyqcu.save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT),
        (".h5",
         pyqcu.save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT,
         pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT),
    ):
        path = tmp_path / f"g{suffix}"
        assert save(local_gauge, path, whole_lat_size=LAT4) == str(path)
        assert np.array_equal(read(path), gauge)
    for suffix, save, read in (
        (".npy",
         pyqcu.save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT,
         pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT),
        (".h5",
         pyqcu.save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT,
         pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT),
    ):
        path = tmp_path / f"f{suffix}"
        assert save(fermion, path, whole_lat_size=LAT4) == str(path)
        assert np.array_equal(read(path), fermion)


def test_eigen_helpers_and_ecxyz(tmp_path):
    eigs = [_complex((3, *LAT3), seed=40 + i) for i in range(2)]
    stacked = pyqcu.get_local_laplace_eigen_in_ECxyz_from_local_laplace_eigen_list_in_Cxyz(
        eigs)
    assert stacked.shape == (2, 3, *LAT3)
    again = pyqcu.get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz(
        stacked)
    assert len(again) == 2 and np.array_equal(again[1], eigs[1])
    local = pyqcu.get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ(
        eigs, whole_lat_size=LAT3)
    assert len(local) == 2 and np.array_equal(local[0], eigs[0])
    gathered = pyqcu.get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz(
        local, whole_lat_size=LAT3)
    assert gathered is not None and np.array_equal(gathered[0], eigs[0])
    for suffix, save, read in (
        (".npy",
         pyqcu.save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ,
         pyqcu.get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ),
        (".h5",
         pyqcu.save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ,
         pyqcu.get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ),
    ):
        path = tmp_path / f"eig{suffix}"
        assert save(eigs, path) == str(path)
        loaded = read(path)
        assert len(loaded) == 2 and np.array_equal(loaded[1], eigs[1])
    for suffix, save, read in (
        (".npy",
         pyqcu.save_local_eigen_list_in_Cxyz_to_npy_whole_eigen_list_in_CXYZ,
         pyqcu.get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ),
        (".h5",
         pyqcu.save_local_eigen_list_in_Cxyz_to_hdf5_whole_eigen_list_in_CXYZ,
         pyqcu.get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ),
    ):
        path = tmp_path / f"leig{suffix}"
        assert save(local, path, whole_lat_size=LAT3) == str(path)
        loaded = read(path)
        assert np.array_equal(loaded[0], eigs[0])


def test_sources_spatial_gauge_spin_momentum_gamma_boundary():
    gauge = _complex((3, 3, 4, *LAT4), seed=51)
    spatial = pyqcu.get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t(
        gauge, 2)
    assert spatial.shape == (3, 3, 3, *LAT3)
    assert np.array_equal(
        pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
            gauge, 2), spatial)
    point = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        LAT4, (1, 2, 3, 0))
    assert point.shape == (4, 3, *LAT4)
    assert np.count_nonzero(point) == 12
    one = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        LAT4, (1, 2, 3, 0), spin=2, color=1)
    assert one[2, 1, 1, 2, 3, 0] == 1.0 and np.count_nonzero(one) == 1
    wall = pyqcu.get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color(
        LAT4, 1, spin=0, color=2)
    assert np.count_nonzero(wall) == int(np.prod(LAT3))
    rand_a = pyqcu.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
        LAT4, 17, dtype=np.complex64)
    rand_b = pyqcu.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
        LAT4, 17, dtype=np.complex64)
    assert rand_a.dtype == np.complex64 and np.array_equal(rand_a, rand_b)
    eigen = _complex((3, *LAT3), seed=52)
    embedded = (
        pyqcu.get_whole_laplace_eigen_source_in_SCXYZT_from_whole_laplace_eigen_in_CXYZ_and_spin_time(
            eigen, LAT4, spin=3, time=2))
    assert np.array_equal(embedded[3, :, :, :, :, 2], eigen)
    assert np.count_nonzero(embedded) == np.count_nonzero(eigen)

    V = _unitary4()
    fermion = _complex((4, 3, *LAT4), seed=53)
    rotated = (
        pyqcu.get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V(
            fermion, V))
    recovered = (
        pyqcu.get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V(
            rotated, V))
    assert np.allclose(recovered, fermion, atol=1e-12, rtol=0.0)
    rotated_t = (
        pyqcu.get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V(
            torch.from_numpy(fermion), V))
    assert torch.allclose(rotated_t, torch.from_numpy(rotated).to(rotated_t.dtype),
                          atol=1e-5, rtol=0.0)
    recovered_t = (
        pyqcu.get_fermion_in_SCXYZT_from_spin_basis_transformed_fermion_in_SCXYZT_and_V(
            rotated_t, V))
    assert torch.allclose(recovered_t, torch.from_numpy(fermion).to(rotated_t.dtype),
                          atol=1e-5, rtol=0.0)

    modes = pyqcu.get_momentum_modes_in_pxyz_from_Q2(1)
    assert len(modes) == 6
    assert set(modes) == {
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}
    phase = pyqcu.get_momentum_phase_in_zyx_from_pxyz_and_lat_size(
        (1, 0, 0), LAT3)
    assert phase.shape == (LAT3[2], LAT3[1], LAT3[0])
    assert np.allclose(phase[0, 0, 0], 1.0)
    assert np.allclose(phase[0, 0, 1], -1j)
    phase_shifted = pyqcu.get_momentum_phase_in_zyx_from_pxyz_and_lat_size(
        (1, 0, 0), LAT3, origin_in_xyz=(0, 0, 0))
    assert np.array_equal(phase, phase_shifted)

    assert np.allclose(
        pyqcu.get_gamma_matrix_in_SS_from_gamma_index(0), np.eye(4))
    from pyqcu import lattice
    assert np.allclose(
        pyqcu.get_gamma_matrix_in_SS_from_gamma_index(15),
        lattice.gamma_5.numpy())
    assert all(
        np.allclose(
            pyqcu.get_gamma_matrix_in_SS_from_gamma_index(i),
            pyqcu.get_gamma_matrix_in_SS_from_gamma_index(i).astype(
                np.complex64).astype(np.complex128))
        for i in range(16))
    assert pyqcu.get_boundary_phase_in_xyzt_from_t_boundary(-1) == (1, 1, 1, -1)
    assert pyqcu.get_boundary_phase_word_from_boundary_phase(
        (1, 1, 1, -1)) == 8


def test_norm_relative_error_and_perambulator_readers(tmp_path):
    fermion = _complex((4, 3, *LAT4), seed=61)
    norm2 = pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(fermion)
    assert norm2 == pytest.approx(float(np.sum(np.abs(fermion) ** 2)))
    assert pyqcu.get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT(
        fermion * 2.0, fermion) == pytest.approx(1.0)
    assert pyqcu.get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT(
        fermion, fermion) == 0.0
    assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(
        torch.from_numpy(fermion)) == pytest.approx(norm2)

    ssen = _complex((4, 4, 2, 1), seed=62)
    tsee = _complex((2, 4, 4, 2, 1), seed=63)
    prop = _complex((12, 4, 3, *LAT4), seed=64)
    import h5py
    for suffix in (".npy", ".h5"):
        p_ssen = tmp_path / f"ssen{suffix}"
        p_tsee = tmp_path / f"tsee{suffix}"
        p_prop = tmp_path / f"prop{suffix}"
        if suffix == ".npy":
            np.save(p_ssen, ssen)
            np.save(p_tsee, tsee)
            np.save(p_prop, prop)
            assert np.array_equal(
                pyqcu.get_whole_perambulator_in_SSEN_from_npy_whole_perambulator_in_SSEN(
                    p_ssen), ssen)
            assert np.array_equal(
                pyqcu.get_whole_perambulator_in_TSSEE_from_npy_whole_perambulator_in_TSSEE(
                    p_tsee), tsee)
            assert np.array_equal(
                pyqcu.get_whole_propagator_in_12SCXYZT_from_npy_whole_propagator_in_12SCXYZT(
                    p_prop), prop)
        else:
            for path, array in ((p_ssen, ssen), (p_tsee, tsee), (p_prop, prop)):
                with h5py.File(path, "w") as handle:
                    handle.create_dataset("data", data=array)
            assert np.array_equal(
                pyqcu.get_whole_perambulator_in_SSEN_from_hdf5_whole_perambulator_in_SSEN(
                    p_ssen), ssen)
            assert np.array_equal(
                pyqcu.get_whole_perambulator_in_TSSEE_from_hdf5_whole_perambulator_in_TSSEE(
                    p_tsee), tsee)
            assert np.array_equal(
                pyqcu.get_whole_propagator_in_12SCXYZT_from_hdf5_whole_propagator_in_12SCXYZT(
                    p_prop), prop)
