# 快速开始

## 安装与检查

```bash
pip install pyqcu
python -m pyqcu --json
```

`python -m pyqcu --json` 报告包版本以及是否找到可选的 `kupl-qcu` 与
`cuda-qcu` 原生库；原生构建选择与排错见 {doc}`install`。

## 第一次生产求解：`pyqcu.mrhs`

一个进程对应一个 MPI rank 与一张设备。下面是完整脚本，开头集中预设所有
可调参数（`backend`、`device`、`dtype`、`lat_size`、`grid_size`、`seed`、
`sigma`、`stout_*`、求解器参数等）；只修改一个预设即可测试不同的后端、
精度、格点或求解器场景。所有规范场都由 `pyqcu.gauss_gauge` 生成（当
`gauge_source` 为 `"lime"`/`"hdf5"` 时由 LIME/HDF5 导入），随后统一经过
`pyqcu.stout_smear`；涂抹后的张量才是 `pyqcu.mrhs` 与独立 `pyqcu.matvec`
残差检查实际使用的 `gauge`：

```python
import math
import torch
import pyqcu
from mpi4py import MPI

backend = "kupl"              # "kupl", "cuda", or "torch"
device = "cpu"                # e.g. "cuda:0" for cuda-qcu
dtype = "complex64"           # "complex128" or "complex64"
lat_size = (4, 4, 4, 8)       # production L32 example: (32, 32, 32, 64)
grid_size = (1, 1, 1, 1)      # e.g. (1, 1, 1, 4) with 4 MPI ranks
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
gauge_source = "gauss"        # "gauss", "lime", or "hdf5"
gauge_file = "gauge.lime"     # path used when gauge_source is "lime"/"hdf5"
source_site = (0, 0, 0, 0)
source_spin = 0
source_color = 0
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
solver = "multigrid"          # "multigrid" (levels=2) or "bicgstab" (levels=1)
levels = 2 if solver == "multigrid" else 1
dof = (12, 12)
mg_grid = (2, 2, 2, 2)
outer = "fgmres"
smoother = "mr"
mu_pre = 0
mu_post = 20
restart = 5
coarse_max_iter = 8
coarse_tol_factor = 1e5
atol = 1e-5
acceptance_atol = 1e-4
max_iter = 500

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

if gauge_source == "gauss":
    raw_out = [torch.zeros((3, 3, 4, *local_shape),
                           dtype=torch_dtype, device=device_obj)]
    generator = pyqcu.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw_out,
        whole_lat_size=lat_size, grid_size=grid_size,
        gauss_gauge_batch=1, backend=backend, seed=seed, sigma=sigma,
        dtype=dtype, device=device)
    generator.init()
    generator.run()
    generator.end()
    gauge_raw = raw_out[0]
elif gauge_source == "lime":
    whole = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        gauge_file)
    local = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
        whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
    gauge_raw = torch.as_tensor(local, device=device_obj).to(torch_dtype).contiguous()
elif gauge_source == "hdf5":
    whole = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        gauge_file)
    local = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
        whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
    gauge_raw = torch.as_tensor(local, device=device_obj).to(torch_dtype).contiguous()
else:
    raise ValueError("gauge_source must be 'gauss', 'lime', or 'hdf5'")

smeared = [torch.zeros_like(gauge_raw)]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=[gauge_raw],
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend, nstep=stout_nstep,
    rho=stout_rho, dir_ignore=stout_dir_ignore, dtype=dtype, device=device)
smear.init()
smear.run()
smear.end()
gauge = smeared[0]

source_whole = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
    lat_size, source_site, spin=source_spin, color=source_color, dtype=dtype)
source_local = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
    source_whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
source = torch.as_tensor(source_local, device=device_obj).to(torch_dtype).contiguous()
output = [torch.zeros_like(source)]

problem = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=output,
    local_fermion_in_list_in_SCxyzt=[source],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    mrhs_batch=1, backend=backend,
    solver=solver, levels=levels, dof=dof, mg_grid=mg_grid,
    outer=outer, smoother=smoother, mu_pre=mu_pre, mu_post=mu_post,
    restart=restart, coarse_max_iter=coarse_max_iter,
    coarse_tol_factor=coarse_tol_factor,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    atol=atol, max_iter=max_iter, seed=seed,
    dtype=dtype, device=device)
problem.init()
problem.run()
report = dict(problem.last_report)
problem.end()
row = report["sources"][0]
if backend != "torch":
    assert row["converged"] is True, row
if solver == "multigrid" and row.get("preconditioner_gate_events") is not None:
    assert row["preconditioner_gate_events"] == 0, row

image = [torch.zeros_like(source)]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=image,
    local_fermion_in_list_in_SCxyzt=output,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=1, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
residual = comm.allreduce(float(((image[0] - source).abs() ** 2).sum().item()))
source_norm = comm.allreduce(float((source.abs() ** 2).sum().item()))
relative = math.sqrt(residual / max(source_norm, 1e-300))
assert relative <= acceptance_atol, relative
print(backend, "iterations=", row["iterations"], "residual=", relative)
```

原生求解器在 `last_report["sources"][i]["relative_residual"]` 中已报告独立
全算符残差门；脚本还会用根 `pyqcu.matvec` 再独立重算一次真残差，并断言其
小于 `acceptance_atol`。

## 可移植根 API 检查

若当前环境没有原生库或设备，可用同一根 API 的 CPU 参考后端
（`backend="torch"`）验证生命周期。下面脚本同样先用 `pyqcu.gauss_gauge`
生成规范场并用 `pyqcu.stout_smear` 涂抹；这只是接口/生命周期检查，生产运行
仍使用 `backend="cuda"` 或 `"kupl"`：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "torch"             # portable reference; use "kupl" or "cuda" for production
device = "cpu"
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)
grid_size = (1, 1, 1, 1)
seed = 7
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
solver = "bicgstab"           # "bicgstab" (levels=1) or "multigrid" (levels=2)
levels = 1
atol = 1e-5
acceptance_atol = 1e-4
max_iter = 500

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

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

source_whole = pyqcu.get_whole_random_source_in_SCXYZT_from_whole_lat_size_seed_and_dtype(
    lat_size, seed, dtype=dtype)
source_local = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
    source_whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
source = torch.as_tensor(source_local, device=device_obj).to(torch_dtype).contiguous()
output = [torch.zeros_like(source)]

problem = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=output,
    local_fermion_in_list_in_SCxyzt=[source],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    mrhs_batch=1, backend=backend,
    solver=solver, levels=levels, outer="fgmres",
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    atol=atol, max_iter=max_iter, seed=seed,
    dtype=dtype, device=device)
problem.init()
problem.run()
problem.end()

image = [torch.zeros_like(source)]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=image,
    local_fermion_in_list_in_SCxyzt=output,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=1, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
num = comm.allreduce(float(((image[0] - source).abs() ** 2).sum().item()))
den = comm.allreduce(float((source.abs() ** 2).sum().item()))
relative = math.sqrt(num / max(den, 1e-300))
assert relative <= acceptance_atol, relative
print(f"portable root-API residual = {relative:.3e}")
```

## 下一步

- {doc}`core` — 生产门面、参数与多 rank 配方。
- {doc}`auxiliary` — 根辅助函数与运维命令。
- {doc}`install` — 原生构建、运行时变量与排错。
- {doc}`supplement` — 布局、ABI 对等性与验证细节。
