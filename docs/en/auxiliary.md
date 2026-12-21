# Auxiliary Features

## Root production helpers

PyQCU exports its production data and layout helpers directly on `pyqcu`
(`pyqcu.get_*` / `pyqcu.save_*`, 87 lazy root shortcuts). They complement the
five root facades without importing native bindings:

| Category | Representative root helpers |
|---|---|
| Rank grid and local/global slicing | `get_rank_coord_in_xyzt_from_rank`, `get_rank_from_grid_coord_in_xyzt`, `get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size`, `get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT`, `get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt`, `get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT` |
| LIME / HDF5 / NPY / parity layout I/O | `get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC`, `save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT`, `get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT`, `get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT`, `save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT`, `get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt` |
| Sources, windows and eigen vectors | `get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color`, `get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color`, `get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype`, `get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t`, `get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz` |
| Spin basis, momentum, gamma and phases | `get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V`, `get_momentum_modes_in_pxyz_from_Q2`, `get_momentum_phase_in_zyx_from_pxyz_and_lat_size`, `get_gamma_matrix_in_SS_from_gamma_index`, `get_boundary_phase_word_from_boundary_phase` |
| Contractions and propagators | `get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt`, `get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN`, `save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN`, `get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`, `save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT` |
| Norms, errors and digests | `get_norm2_in_SCXYZT_from_fermion_in_SCXYZT`, `get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT`, `get_sha256_from_file` |

Example: canonical HDF5/LIME/NPY round-trips (runs on CPU without native
libraries):

```python
import tempfile
from pathlib import Path

import numpy as np
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(11)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        gauge, directory / "gauge.h5")
    pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, directory / "gauge.lime", csw=1.160920226,
        reference_mass=-0.277)
    pyqcu.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
        source, directory / "source.h5")
    pyqcu.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        source, directory / "source.npy")
    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    source_h5 = pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    source_npy = pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        directory / "source.npy")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(source_h5, source)
    assert np.array_equal(source_npy, source)
```

## Portable auxiliary smoke check

The same root facades (`pyqcu.stout_smear`, `pyqcu.laplace_matvec`) can be
validated on the CPU reference backend without a native library:

```python
# Portable root-API exercise of the auxiliary facades (CPU reference backend).
import torch
import pyqcu

lat = (4, 4, 4, 8)
gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
for direction in range(4):
    for color in range(3):
        gauge[color, color, direction] = 1.0
smeared = [torch.zeros_like(gauge)]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=[gauge],
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    stout_smear_batch=1, backend="torch",
    nstep=1, rho=0.125, dir_ignore=4,
)
smear.init()
smear.run()
smear.end()
assert bool(torch.isfinite(smeared[0]).all())

lat3 = (4, 4, 4)
gauge3 = torch.zeros((3, 3, 3, *lat3), dtype=torch.complex64)
for direction in range(3):
    for color in range(3):
        gauge3[color, color, direction] = 1.0
color_field = torch.randn((3, *lat3), dtype=torch.complex64)
lap_out = [torch.zeros_like(color_field)]
lap = pyqcu.laplace_matvec().give(
    local_fermion_out_list_in_Cxyz=lap_out,
    local_fermion_in_list_in_Cxyz=[color_field],
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    boundary_phase=(1, 1, 1, 1),
)
lap.init()
lap.run()
lap.end()
assert bool(torch.isfinite(lap_out[0]).all())
```

## Diagnostic commands

These operational commands inspect the installed package and run the shipped
tier-0 correctness gate; they are not performance claims:

```bash
python -m pyqcu --json          # package path, version, native backend status
python -m pyqcu --selftest      # small solve per available backend
python -m pyqcu.test --quick    # 30-case tier-0 cross-backend quick gate
```

## Torch fallback

`backend="torch"` remains available in all root facades for CPU-only,
no-native-library, reference and compatibility checks (including Ascend NPU
via the bundled CANN compatibility layer). It is not the production target
for large lattices; production runs use `cuda-qcu` or `kupl-qcu`.
