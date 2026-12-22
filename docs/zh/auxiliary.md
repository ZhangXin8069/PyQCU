# 辅助功能

## 根生产辅助函数

PyQCU 将生产数据与布局辅助函数直接导出在 `pyqcu` 根上（`pyqcu.get_*` /
`pyqcu.save_*`，87 个 lazy root 快捷名）。它们与六个根门面配套，无需导入原生
绑定：

| 类别 | 代表根辅助函数 |
|---|---|
| 规范场生成与涂抹（根门面） | `pyqcu.gauss_gauge`、`pyqcu.stout_smear` |
| rank 网格与本地/全局切分 | `get_rank_coord_in_xyzt_from_rank`、`get_rank_from_grid_coord_in_xyzt`、`get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size`、`get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT`、`get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt`、`get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT` |
| LIME / HDF5 / NPY / 奇偶布局读写 | `get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC`、`save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT`、`get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT`、`get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT`、`save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT`、`get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt` |
| 源、窗口与本征矢量 | `get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color`、`get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color`、`get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype`、`get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t`、`get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t`、`get_local_laplace_eigen_list_in_Cxyz_from_local_laplace_eigen_in_ECxyz` |
| 自旋基、动量、γ 矩阵与相位 | `get_spin_basis_transformed_fermion_in_SCXYZT_from_fermion_in_SCXYZT_and_V`、`get_momentum_modes_in_pxyz_from_Q2`、`get_momentum_phase_in_zyx_from_pxyz_and_lat_size`、`get_gamma_matrix_in_SS_from_gamma_index`、`get_boundary_phase_word_from_boundary_phase` |
| 收缩与 propagator | `get_local_perambulator_in_SSEN_from_local_fermion_out_list_in_SCxyzt`、`get_whole_perambulator_in_SSEN_from_local_perambulator_in_SSEN`、`save_local_perambulator_in_SSEN_to_hdf5_whole_perambulator_in_SSEN`、`get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt`、`save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT` |
| 范数、误差与摘要 | `get_norm2_in_SCXYZT_from_fermion_in_SCXYZT`、`get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT`、`get_sha256_from_file` |

示例：规范 HDF5/LIME/NPY 往返读写。完整脚本开头预设参数，先用
`pyqcu.gauss_gauge` 生成规范场并经过 `pyqcu.stout_smear` 涂抹后再保存/使用；
当 `backend="torch"` 时可在无原生库的 CPU 上运行：

```python
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "torch"             # "torch" is enough for I/O; "kupl"/"cuda" also work
device = "cpu"
dtype = "complex128"          # "complex128" or "complex64"
lat_size = (4, 4, 4, 8)
grid_size = (1, 1, 1, 1)
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
csw = 1.160920226
reference_mass = -0.277

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
np_dtype = np.complex64 if dtype in ("complex64", "c64") else np.complex128
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

# Generate gauge with gauss_gauge and smear it before using/saving it.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0].detach().cpu().numpy()
source = pyqcu.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
    lat_size, seed + 1, dtype=np_dtype)

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        gauge, directory / "gauge.h5")
    pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, directory / "gauge.lime", csw=csw,
        reference_mass=reference_mass)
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
print("I/O round-trip OK", gauge.shape, source.shape)
```

对于由 LIME 或 HDF5 导入的生产规范场，先通过根 `get_*` 辅助函数读取，再经过
`pyqcu.stout_smear` 后方可作为 `gauge` 使用；“快速开始”脚本给出了完整的
`gauge_source="lime"/"hdf5"` 路径。

## 可移植辅助功能检查

同一根门面（`pyqcu.gauss_gauge`、`pyqcu.stout_smear`、
`pyqcu.laplace_matvec`）也可在无原生库时用 CPU 参考后端验证。下面完整脚本
使用按 rank 切分的本地张量与开头集中预设：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "torch"             # portable reference; use "kupl" or "cuda" for production
device = "cpu"
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # T must be 1 on the grid for the 3D Laplacian
grid_size = (1, 1, 1, 1)
local_t = 0
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)
matvec_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert grid_size[3] == 1
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
lat3 = tuple(lat_size[:3])
local3 = tuple(local_shape[:3])

# Generate the gauge with gauss_gauge and smear it with stout_smear.
raw = [torch.zeros((3, 3, 4, *local_shape),
                   dtype=torch_dtype, device=device_obj)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
    dtype=dtype, device=device)
generator.init()
generator.run()
generator.end()
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]
assert bool(torch.isfinite(gauge.real).all()) and bool(torch.isfinite(gauge.imag).all())

gauge3 = pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
    gauge, local_t)
gauge3 = torch.as_tensor(gauge3, device=device_obj).to(torch_dtype).contiguous()
gen = torch.Generator().manual_seed(seed + 100)
color_field = (torch.randn((3, *local3), dtype=torch.float32, generator=gen)
               + 1j * torch.randn((3, *local3), dtype=torch.float32, generator=gen))
color_field = color_field.to(dtype=torch_dtype, device=device_obj).contiguous()
lap_out = [torch.zeros_like(color_field)]
lap = pyqcu.laplace_matvec().give(
    local_fermion_out_list_in_Cxyz=lap_out,
    local_fermion_in_list_in_Cxyz=[color_field],
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    boundary_phase=boundary_phase, dtype=dtype, device=device)
lap.init()
lap.run()
lap.end()
assert bool(torch.isfinite(lap_out[0]).all())
print("portable laplace_matvec maxabs =", float(torch.abs(lap_out[0]).max()))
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
