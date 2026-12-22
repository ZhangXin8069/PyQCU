# 核心功能

PyQCU 的生产主体是根快捷入口背后的原生 `cuda-qcu`（NVIDIA GPU / 海光
DCU）与 `kupl-qcu`（x86_64/aarch64 CPU）实现。所有示例均使用按 rank 切分的
本地张量与统一的 `give -> init -> run -> end` 生命周期。每个完整脚本开头都
集中预设可调参数（`backend`、`device`、`dtype`、`lat_size`、`grid_size`、
`seed`、`sigma`、`stout_*`、算符/求解器选项等）；所有规范场由
`pyqcu.gauss_gauge` 生成（或由 LIME/HDF5 导入），并且在使用前统一经过
`pyqcu.stout_smear` 成为实际的 `gauge`。

## `pyqcu.mrhs` — 生产求解器

`pyqcu.mrhs`（别名 `pyqcu.dirac_mrhs`）在四维格点上求解 Clover Dirac 方程。
必需输入：

- `local_fermion_out_list_in_SCxyzt`、`local_fermion_in_list_in_SCxyzt`：
  非空的本地 `[4,3,x,y,z,t]` 张量列表（complex64 或 complex128，与后端
  设备一致）；
- `local_gauge_in_CCDxyzt`：本地规范场 `[3,3,4,x,y,z,t]`（使用
  `pyqcu.stout_smear` 的输出）；
- `whole_lat_size`、`grid_size`：全局格点尺寸与 MPI 进程网格。

主要生产参数：

| 参数 | 含义 |
|---|---|
| `backend` | `"cuda"`（别名 `"dcu"`）或 `"kupl"`（生产）；`"torch"` 为参考后端 |
| `solver` / `levels` | `"multigrid"` + `levels=2` 为真实 Legacy-MG；`"bicgstab"` + `levels=1` 为独立 Clover BiCGStab |
| `mass` / `kappa`、`csw`、`u_0` | Dirac 算符参数（省略 `kappa` 时按 `1/(2 mass + 8)`） |
| `boundary_phase` 或 `t_boundary` | 四方向 ±1 相位或时间边界符号 |
| `atol`、`acceptance_atol`、`max_iter` | 求解目标与独立验收门 |
| `mrhs_batch` | 列表长度因子；`>1` 时每组共享一次 setup，并在支持时启用原生融合多右端 |
| `dof`、`mg_grid`、`min_size`、`nv_iters`、`nv_tol`、`seed` | Legacy-MG null space 与层级几何 |
| `outer`、`smoother`、`mu_pre`、`mu_post`、`restart`、`coarse_max_iter`、`coarse_tol_factor` | 外层 Krylov 与平滑/粗层控制 |
| `mixed_precision` | `levels=1` 时选择 c128/c64 混合精度 BiCGStab |

生产 MG 配置：

- 真实 Legacy-MG：`solver="multigrid", levels=2, dof=(12, 12),
  mg_grid=(2, 2, 2, 2), outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
  restart=5, coarse_max_iter=8, coarse_tol_factor=1e5`；
- 混合粗层层级：设置 `PYQCU_MG_COARSE_C64=1`（c128 细层 + c64 粗层）；
  追加 `PYQCU_MG_FINE64=1` 启用 c64 细层平滑镜像；
- 共享 setup 多右端：传入 `mrhs_batch=B` 与 `B` 对本地源/输出；`last_report`
  记录 `native_multi_rhs_kernel`、`fused_multi_rhs_kernel`、
  `native_multi_rhs_scope` 及逐源 `iterations`、`relative_residual` 与
  `converged`；
- 多 rank：每个 MPI rank/设备一个进程，满足 `prod(grid_size) == MPI size`；
  `cuda-qcu` 每 rank 一张设备；两个原生后端均支持多 rank 融合多右端。

“快速开始”页给出完整的单源生产脚本；下面是完整的共享 setup 多右端脚本
（`mrhs_batch=2`），同样用 `pyqcu.gauss_gauge` 生成规范场并经
`pyqcu.stout_smear` 涂抹：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # production L32 example: (32, 32, 32, 64)
grid_size = (1, 1, 1, 1)      # e.g. (1, 1, 1, 4) with 4 MPI ranks
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
source_site = (0, 0, 0, 0)
source_spin_colors = ((0, 0), (1, 1))   # two point sources, shared setup
mrhs_batch = 2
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

sources = []
for spin, color in source_spin_colors:
    whole = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
        lat_size, source_site, spin=spin, color=color, dtype=dtype)
    local = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
        whole, whole_lat_size=lat_size, grid_size=grid_size, comm=comm)
    sources.append(
        torch.as_tensor(local, device=device_obj).to(torch_dtype).contiguous())
outputs = [torch.zeros_like(source) for source in sources]

problem = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=outputs,
    local_fermion_in_list_in_SCxyzt=sources,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    mrhs_batch=mrhs_batch, backend=backend,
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
assert len(report["sources"]) == len(sources)
for row in report["sources"]:
    if backend != "torch":
        assert row["converged"] is True, row
    if solver == "multigrid" and row.get("preconditioner_gate_events") is not None:
        assert row["preconditioner_gate_events"] == 0, row

images = [torch.zeros_like(output) for output in outputs]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=outputs,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=mrhs_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
for index, source in enumerate(sources):
    num = comm.allreduce(float(((images[index] - source).abs() ** 2).sum().item()))
    den = comm.allreduce(float((source.abs() ** 2).sum().item()))
    relative = math.sqrt(num / max(den, 1e-300))
    assert relative <= acceptance_atol, (index, relative)
print(backend, "sources=", len(sources),
      "iterations=", [row["iterations"] for row in report["sources"]])
```

`pyqcu.mrhs` 生产路径不使用隐式 MG cache：除非显式传入
`coarse_assets`/`coarse_cache`，两层资产在运行内构建。发布解前应检查
`report["sources"][i]["converged"]` 并用 `pyqcu.matvec` 独立重算真残差；
上面的脚本已对每个源完成这两项检查。

## 规范场准备：`pyqcu.gauss_gauge` 与 `pyqcu.stout_smear`

`pyqcu.gauss_gauge`（别名 `pyqcu.GaussGauge`）通过同一四段生命周期生成确定
性的 Gaussian SU(3) 规范场。输出张量是规范的本 rank 本地布局
`[3,3,4,x,y,z,t]`；`gauss_gauge_batch` 整除输出列表长度，第 `i` 个场使用
`seed + i`，`sigma` 控制 Lie 代数高斯宽度。后端可选 `"torch"`、`"kupl"`
与 `"cuda"`（别名 `"dcu"`）。原生后端内部使用奇偶压缩布局，返回前恢复为
规范完整布局；其要求本地各向长度均为偶数。同一 seed 在同一后端下生成相同
场；CUDA 与 KUPL 使用不同的随机数与舍入实现。

`pyqcu.stout_smear` 对本地 `[3,3,4,x,y,z,t]` 规范场列表做 stout smearing：
`nstep`、`rho`、`dir_ignore`（4 表示四维，0..3 表示忽略该方向）与
`staple_convention`（默认 `"quda"`，或 `"legacy"`）；`stout_smear_batch`
整除列表长度。涂抹后的张量才是传给其他门面的实际 `gauge`。下面是完整的
双场生成 + 涂抹脚本：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]
grid_size = (1, 1, 1, 1)      # must satisfy prod(grid_size) == MPI size
n_fields = 2                  # number of gauge fields generated and smeared
seed = 42
sigma = 0.12
gauss_gauge_batch = 2
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
stout_smear_batch = 2

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
assert n_fields % gauss_gauge_batch == 0 and n_fields % stout_smear_batch == 0
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
gauge_shape = (3, 3, 4, *local_shape)

raw = [torch.zeros(gauge_shape, dtype=torch_dtype, device=device_obj)
       for _ in range(n_fields)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=gauss_gauge_batch, backend=backend,
    seed=seed, sigma=sigma, dtype=dtype, device=device)
generator.init()
generator.run()
gauss_report = dict(generator.last_report)
generator.end()
assert gauss_report["operator"] == "gauss_gauge"
assert gauss_report["source_count"] == n_fields
assert all(bool(torch.isfinite(field.real).all()) and
           bool(torch.isfinite(field.imag).all()) for field in raw)

smeared = [torch.zeros_like(field) for field in raw]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=stout_smear_batch, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device)
smear.init()
smear.run()
smear_report = dict(smear.last_report)
smear.end()
gauge = smeared[0]
assert smear_report["operator"] == "stout_smear"
assert all(bool(torch.isfinite(field.real).all()) and
           bool(torch.isfinite(field.imag).all()) for field in smeared)
print(backend, "fields=", n_fields,
      "gauss_seconds=", gauss_report["seconds"],
      "stout_seconds=", smear_report["seconds"])
```

## `pyqcu.matvec` — 完整 Wilson-Clover dslash

`pyqcu.matvec` 对本地 `[4,3,x,y,z,t]` 张量列表应用完整 Clover Dirac 算符
`(I + T) - (kappa / u_0) D`。`cuda-qcu` 使用设备张量，`kupl-qcu` 使用 CPU
张量；`matvec_batch` 必须整除列表长度。`mass`/`kappa`、`csw`、`u_0`、
`boundary_phase`/`t_boundary`、`whole_lat_size` 与 `grid_size` 共同定义算符
身份：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)
grid_size = (1, 1, 1, 1)
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
matvec_batch = 1

comm = MPI.COMM_WORLD
torch_dtype = {"complex64": torch.complex64, "c64": torch.complex64,
               "complex128": torch.complex128, "c128": torch.complex128}[dtype]
device_obj = torch.device(device)
if device_obj.type == "cuda":
    torch.cuda.set_device(device_obj)
assert len(grid_size) == 4 and math.prod(grid_size) == comm.Get_size()
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))

# Generate the gauge with gauss_gauge, then smear it with stout_smear.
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

# A rank-local fermion field [4, 3, x, y, z, t].
gen = torch.Generator().manual_seed(seed + 100)
field = (torch.randn((4, 3, *local_shape), dtype=torch.float32, generator=gen)
         + 1j * torch.randn((4, 3, *local_shape), dtype=torch.float32, generator=gen))
field = field.to(dtype=torch_dtype, device=device_obj).contiguous()
images = [torch.zeros_like(field)]

operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=[field],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device)
operator.init()
operator.run()
operator.end()
assert bool(torch.isfinite(images[0]).all())
assert float(torch.abs(images[0]).max()) > 0.0
print(backend, "matvec maxabs=", float(torch.abs(images[0]).max()))
```

## `pyqcu.laplace_matvec` — 三维规范协变 Laplacian

`pyqcu.laplace_matvec` 对本地 `[3,x,y,z]` 颜色场应用三维规范协变 Laplacian，
空间规范场为 `[3,3,3,x,y,z]`；`whole_lat_size` 为三维（或四维且
`grid_size[3] == 1`）。边界相位语义相同（接受四项边界相位，使用空间三向）：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex64"           # "complex64" or "complex128"
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]; T must be 1 on the grid
grid_size = (1, 1, 1, 1)      # grid_size[3] must be 1 for the 3D Laplacian
local_t = 0                   # local time slice used for the spatial gauge
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)  # four boundary phases; spatial three used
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

# Extract the local 3D spatial gauge [3, 3, 3, x, y, z] at local_t.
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
assert float(torch.abs(lap_out[0]).max()) > 0.0
print(backend, "laplace maxabs=", float(torch.abs(lap_out[0]).max()))
```

## `pyqcu.laplace_eigen` — Laplacian 本征对

`pyqcu.laplace_eigen` 计算同一三维协变 Laplacian 的最低（或指定谱段）
本征对。输出是预先分配的本地 `[n_conv,3,x,y,z]`（或 `[3,x,y,z]`）张量列表
`local_laplace_eigen_out_list_in_ECxyz`；可选初始向量放入
`local_laplace_eigen_in_list_in_Cxyz`。控制参数包括 `n_conv`、`ncv`、`tol`、
`atol`、`spectrum`、`max_iter`、`deflation_shift`、`seed` 与
`boundary_phase`；`last_report` 给出各批本征值、真残差与 `converged`。
`ncv` 是 Lanczos 子空间深度（同时限制步数）；小格点 c64 需要放宽容差
（脚本中的 `tol` 随 `dtype` 预设），更大格点需要更大的 `ncv`：

```python
import math

import torch
import pyqcu
from mpi4py import MPI

# ---- user-configurable presets ----
backend = "kupl"              # "kupl" (CPU), "cuda" (GPU/DCU), or "torch" (reference)
device = "cpu"                # "cpu" for kupl/torch; "cuda:0" for cuda
dtype = "complex128"          # complex128 for tight tol; complex64 needs tol ~1e-4
lat_size = (4, 4, 4, 8)       # global [X, Y, Z, T]; T must be 1 on the grid
grid_size = (1, 1, 1, 1)      # grid_size[3] must be 1 for the 3D Laplacian
local_t = 0                   # local time slice used for the spatial gauge
seed = 42
sigma = 0.12
stout_nstep = 1
stout_rho = 0.125
stout_dir_ignore = 4
boundary_phase = (1, 1, 1, 1)
n_conv = 2                    # eigenpairs per batch
ncv = 64                      # Lanczos subspace depth; too small may not converge
tol = 1e-8 if dtype == "complex128" else 1e-4
atol = tol
spectrum = "lowest"
max_iter = 300
laplace_eigen_batch = 1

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

gauge3 = pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
    gauge, local_t)
gauge3 = torch.as_tensor(gauge3, device=device_obj).to(torch_dtype).contiguous()

eigen_out = [torch.zeros((n_conv, 3, *local3),
                         dtype=torch_dtype, device=device_obj)]
eigen = pyqcu.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=eigen_out,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=grid_size,
    laplace_eigen_batch=laplace_eigen_batch, backend=backend,
    n_conv=n_conv, ncv=ncv, tol=tol, atol=atol,
    spectrum=spectrum, max_iter=max_iter, seed=seed,
    boundary_phase=boundary_phase, dtype=dtype, device=device)
eigen.init()
eigen.run()
report = dict(eigen.last_report)
eigen.end()
assert report["converged"] is True, report
assert bool(torch.isfinite(eigen_out[0]).all())
print(backend, "eigenvalues=", report["results"][0]["evals"])
```

## 生产拓扑与混合精度

- **一进程一 rank 一设备**：多 rank 通过 MPI 表达；单次求解不得在一个
  Python 进程内创建多个 GPU/DCU worker。
- **cuda-qcu**：通过 C++ CUDA/DCU kernel 运行在 NVIDIA GPU 或海光 DCU；
  设备选择 `torch.device("cuda", local_rank)`，配合 `SLURM_LOCALID` 等调度
  变量。
- **kupl-qcu**：通过独立 C++17 MPI+OpenMP 代码运行在 CPU；用
  `OMP_NUM_THREADS` / `KUPL_OMP_THREADS` 控制线程，避免超订。
- **混合精度**为显式选项：`mixed_precision=True` 在 `levels=1` 选择 c128/c64
  混合精度 BiCGStab；`PYQCU_MG_COARSE_C64=1` 选择 c128 细层/c64 粗层
  Legacy-MG，`PYQCU_MG_FINE64=1` 启用 c64 细层平滑镜像。两个原生后端对多
  rank 混合/fine64 MG 实现同一融合多右端路径。
- **fail-closed**：dtype/device 不匹配、奇偶布局本地 L 向长度为奇数（包括
  `gauss_gauge` 与全部原生算符）、`*_batch` 不能整除列表或
  `prod(grid_size) != MPI size` 均直接报错，不静默回退到其他精度或设备。
