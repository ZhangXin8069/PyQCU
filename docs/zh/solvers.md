# 求解器

PyQCU 的生产 API 是根快捷层（`pyqcu.mrhs`、`pyqcu.matvec`、
`pyqcu.laplace_matvec`、`pyqcu.laplace_eigen`、`pyqcu.stout_smear`）。
更低层选择器继续供自定义线性算符协议使用。

| 任务 | 统一公共调用 | 运行内容 |
|---|---|---|
| 独立 Clover BiCGStab / CG | 根 `pyqcu.mrhs(solver="bicgstab", levels=1, ...)` 或 `pyqcu.solver.Krylov(...)` | rank 局部场共享 setup |
| 真实 Legacy 多重网格（level >= 2） | 根 `pyqcu.mrhs(solver="multigrid", levels=2, ...)`（Torch/KUPL/CUDA）或原生源码驱动 | FGMRES(10) + MR 平滑 V-cycle |
| 多右端项 | 根 `pyqcu.mrhs(mrhs_batch=..., ...)` | 一次 setup 共享给列表源；CUDA `batch>1` 复用组内持久 `QcuSession` 与持久原生 `LatticeCloverMultigrid`，c128 两层混合层级走 `applyCloverMultigridMultiRhsQcu` 融合多右端内核（融合 fine Wilson/Clover/fine64-MR/FGMRES/向量 kernel、批量 Wilson halo send/recv、compact 块对角 Clover 与批量带保护粗层 BiCGStab（批量点积/向量/宽 stencil dslash/halo）），standalone c128 Clover BiCGStab 使用 `applyCloverBistabCgMultiRhsQcu` 的 compact Clover/halo-overlap 批量内核/send-recv；Torch `batch>1` 走批量 Torch 算子/Krylov（full/parity、BiCGStab/FGMRES、`mixed_bistabcg_batch`；`native_multi_rhs_kernel=False`）；KUPL 配置走原生融合 `applyCloverBistabCgMultiRhsQcu` / `applyCloverMultigridMultiRhsQcu`（支持多 rank、同精度或 c128/c64 混合粗层两层 FGMRES/MR 与可选 fine64；`native_multi_rhs_kernel=True`），其余配置逐源单 RHS 回退；每源报告迭代数与全算符残差 |
| Torch 混合精度 BiCGStab | 根 `pyqcu.mrhs(solver="bicgstab", mixed_precision=True, levels=1, ...)` | 独立 G40 c64 递推 + c128 真残差 |
| 最低本征值 | 根 `pyqcu.laplace_eigen(backend="torch"|"kupl"|"cuda", ...)` | 多 batch 三维 Laplacian Lanczos |

生产环境中自动选择按 dtype 匹配的 Clover BiCGStab（c128 混合精度、c64
全精度）或 Legacy 多重网格配置、并行网格、
CUDA 启动 block size 与 KUPL 线程数，请使用源码 checkout 中的调优器
`python -m pyqcu.tools.solver_tune`；CLI、超时/min-wall 剪枝与 profile/record
CSV 契约见 {doc}`production`。下列手动调用展示固定配置下的求解方式。

Legacy 多重网格是生产层级（level >= 2）。原生独立 Clover BiCGStab
（`applyCloverBistabCgQcu`）是独立求解器，不能与 Legacy-MG 混合层级
（`LatticeCloverMultigrid::run_mixed()`）混淆。原生独立混合精度 BiCGStab 在
`Krylov` 调用前用 `KUPL_CLOVER_MIXED=1` 或 `PYQCU_CLOVER_BISTABCG_MIXED=1`
选择；详见 {doc}`mixed_precision`。

原生 KUPL/CUDA 算符的 `Krylov(operator=...)` 是 `KuplLinearOperator` 或
`CudaLinearOperator`（基于 `QcuRuntime`）；Torch 算符使用
`pyqcu.torch.dslash.TorchLinearOperator(operator, mode="full")`。三个后端返回
相同的 `SolveResult` 封装（`converged`、`krylov_iterations`、残差字段与计时）。

## 用根 `pyqcu.mrhs` 调用 Torch 细层求解

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(b)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - b)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert relative < 1e-4, relative
```

预分配输出列表被就地填写；打印/断言的数字是根 `pyqcu.matvec` 独立重算的残差
`||D x - b||/||b||`。

## 通过根 `pyqcu.matvec` 调用三端算符

```python
import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
out = [torch.zeros_like(b)]
facade = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=out,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=0.1, csw=1.160920226, t_boundary=-1,
)
facade.init()
facade.run()
facade.end()
image = out[0]
assert tuple(image.shape) == tuple(b.shape)
assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(image) > 0.0
assert facade.last_report["backend"] == "torch"
```

## 通过根 `pyqcu.mrhs` 调用 Torch 混合精度 BiCGStab

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, mixed_precision=True,
    t_boundary=-1, seed=7,
)
solver.init()
solver.run()
rows = solver.last_report["sources"]
solver.end()
residual = torch.zeros_like(b)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - b)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert rows and rows[0]["stop_reason"] == "converged"
assert relative < 1e-5, relative
```

`mixed_precision=True` 选择独立 G40 Clover BiCGStab（c64 松弛递推 + c128
解/可靠真残差）。在原生 KUPL/CUDA 上同一根选项内部启用
`KUPL_CLOVER_MIXED=1` / `PYQCU_CLOVER_BISTABCG_MIXED=1`；三端均支持多 rank MPI。

## 原生独立求解（KUPL / CUDA）

根门面在 `backend="kupl"` 或 `backend="cuda"` 且 `levels=1` 时封装完整原生调用
序列（`QcuRuntime.from_lattice` → `make_clover` → `KuplLinearOperator` /
`CudaLinearOperator` → `Krylov`）：

```python
# docs-skip: requires the native KUPL/CUDA library (and a device for cuda)
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
backend = "kupl"                 # "cuda" for CUDA/DCU
device = torch.device("cpu")     # "cuda:0" or rank device for CUDA/DCU
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend=backend,
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(b)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend=backend,
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - b)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert relative < 1e-4, relative
```

CUDA 使用 `backend="cuda"` 且每个 MPI rank 一张卡。门面会展开奇偶紧凑解并
汇报完整格点残差。混合精度使用 `mixed_precision=True`；不要把独立 G40 路线与
Legacy-MG `run_mixed()` 混淆。

## 通过根 `pyqcu.mrhs` 调用真实 Legacy 多重网格（level >= 2）

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
src = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(src)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[src],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2), min_size=2,
    support_parity=True, outer="fgmres", mu_pre=0, mu_post=20,
    t_boundary=-1, seed=11,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(src)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - src)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(src))
assert relative < 1e-4, relative
```

根门面暴露 `levels`、`dof`、`mg_grid`、`min_size`、`support_parity`、
`outer`（`bicgstab`/`ca-gcr`/`fgmres`）、`mu_pre`/`mu_post`、
`coarse_assets`/`coarse_cache`、`restart`、`seed` 与 `t_boundary`。Torch
FGMRES(10) 默认 `mu_pre=0, mu_post=20` 加原生风格 MR 平滑，并支持奇偶 cached
33-tensor 资产。原生 level-2 Legacy 多重网格构建见 {doc}`true_mg` 与
[`guide/native_mg.py`](guide/native_mg.py)。

## 通过根 `pyqcu.laplace_eigen` 求本征值

```python
import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

device = torch.device("cpu")
lat4 = (4, 4, 4, 4)
lat3 = (4, 4, 4)
gauge4 = torch.zeros((3, 3, 4, *lat4), dtype=torch.complex64, device=device)
lattice.generate_gauge_field(gauge4, sigma=0.1, seed=7, verbose=False)
gauge3 = pyqcu.get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t(
    gauge4, 0)
outputs = [torch.zeros((1, 3, *lat3), dtype=torch.complex64, device=device)]
solver = pyqcu.laplace_eigen().give(
    local_laplace_eigen_out_list_in_ECxyz=outputs,
    local_gauge_in_CCDxyz=gauge3,
    whole_lat_size=lat3, grid_size=(1, 1, 1),
    laplace_eigen_batch=1, backend="torch",
    n_conv=1, ncv=64, tol=1e-5, atol=1e-5, max_iter=300, seed=7,
)
solver.init()
solver.run()
solver.end()
report = solver.last_report
assert tuple(outputs[0].shape) == (1, 3, *lat3)
assert report["backend"] == "torch" and report["batches"][0]["converged"]
assert report["batches"][0]["true_residuals"][0] < 1e-4
```

门面支持一个或多个 batch，带全局 MPI 归约、显式 deflation 与独立真残差。
`spectrum` 接受 `lowest`/`highest` 及 `SM`/`LM` 别名；实谱 Laplacian 拒绝
`LI`/`SI`。

## 容差选择

* 递推容差不是最终答案：始终报告独立重算的真残差。
* complex64 的可表示下限约为 `max(atol, 2048*eps32)`（`2.44e-4`）；生产
  容差使用 complex128（`1e-8` 或更紧）。
* 同时写明最终精度、算符、源、残差范围与层级深度；`SCHUR` 残差与完整格点
  残差是不同数字。
