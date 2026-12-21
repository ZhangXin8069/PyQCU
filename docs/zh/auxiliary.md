# 辅助功能

## 根生产辅助函数

PyQCU 将生产数据与布局辅助函数直接导出在 `pyqcu` 根上（`pyqcu.get_*` /
`pyqcu.save_*`，87 个 lazy root 快捷名）。它们与五个根门面配套，无需导入原生
绑定：

| 类别 | 代表根辅助函数 |
|---|---|
| rank 网格与本地/全局切分 | `get_rank_coord_in_xyzt_from_rank`、`get_rank_from_grid_coord_in_xyzt`、`get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size`、`get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT`、`get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt`、`get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT` |
| LIME / HDF5 / NPY / 奇偶布局读写 | `get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC`、`save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT`、`get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT`、`get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT`、`save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT`、`get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt` |
| 源、窗口与本征矢量 | `get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color`、`get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color`、`get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype`、`get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t`、`get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz` |
| 自旋基、动量、γ 矩阵与相位 | `get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V`、`get_momentum_modes_in_pxyz_from_Q2`、`get_momentum_phase_in_zyx_from_pxyz_and_lat_size`、`get_gamma_matrix_in_SS_from_gamma_index`、`get_boundary_phase_word_from_boundary_phase` |
| 收缩与 propagator | `get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt`、`get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN`、`save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN`、`get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`、`save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT` |
| 范数、误差与摘要 | `get_norm2_in_SCXYZT_from_fermion_in_SCXYZT`、`get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT`、`get_sha256_from_file` |

示例：规范 HDF5/LIME/NPY 往返读写（CPU 可运行，不依赖原生库）：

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

## 可移植辅助功能检查

同一根门面（`pyqcu.stout_smear`、`pyqcu.laplace_matvec`）也可在无原生库时
用 CPU 参考后端验证：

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

## 诊断命令

以下运维命令检查已安装包并运行随包发行的 tier-0 正确性快速门；它们不代表
性能结论：

```bash
python -m pyqcu --json          # package path, version, native backend status
python -m pyqcu --selftest      # small solve per available backend
python -m pyqcu.test --quick    # 30-case tier-0 cross-backend quick gate
```

## Torch 回退

所有根门面保留 `backend="torch"`，用于纯 CPU、无原生库、参考对照与兼容性
检查（含通过内置 CANN 兼容层的昇腾 NPU）。它不是大格点的生产目标；生产运行
使用 `cuda-qcu` 或 `kupl-qcu`。
