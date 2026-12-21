# 用户 API 用法

本页是公开根门面与生产辅助函数的使用参考：统一求解器调用、文件读写与布局转换、
多 rank 执行。带命令行选项的完整生产驱动见 {doc}`production`。

## 1. 统一求解器调用

三个执行层暴露相同的公共选择器：

| 任务 | 公共调用 |
|---|---|
| 独立 Clover BiCGStab / CG | 根门面 `pyqcu.mrhs(solver="bicgstab", levels=1, backend="torch"|"kupl"|"cuda", ...)` 或 `pyqcu.solver.Krylov(...)` |
| 真实 Legacy 多重网格（level >= 2） | 根门面 `pyqcu.mrhs(solver="multigrid", levels=2, backend="torch"|"cuda", outer="fgmres", ...)` 或 `pyqcu.solver.Multigrid(...)` |
| 多右端项 | 根门面 `pyqcu.mrhs(mrhs_batch=..., ...)` 或 `pyqcu.solver.solve_mrhs_shared(...)` |
| Torch 混合精度 BiCGStab | 根门面 `pyqcu.mrhs(solver="bicgstab", mixed_precision=True, levels=1, ...)` |

根四段式门面（`give -> init -> run -> end`）封装统一低层选择器（`Krylov`、
`Multigrid`、`solve_mrhs_shared`）。输入/输出张量由调用方持有并按引用传递；
`*_batch` 必须整除当前列表长度；`PYQCU_PROCESS_GRID` 在 init 时固定并校验。

### Torch：通过根 `pyqcu.mrhs` 细层求解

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

解就地写入预分配输出列表；随后用根 `pyqcu.matvec` 独立重算残差。

### 原生 KUPL / CUDA 独立求解

同一根门面在 `backend="kupl"` 或 `backend="cuda"` 且 `levels=1` 时在内部按
奇偶紧凑布局运行原生独立 Clover BiCGStab，并把展开后的完整格点解写入调用方
输出张量。原生混合精度可传 `mixed_precision=True`（或设置原生环境开关）：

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

独立混合精度 Clover BiCGStab 在根门面上通过 `mixed_precision=True` 选择
（原生后端内部设置同一 `KUPL_CLOVER_MIXED` / `PYQCU_CLOVER_BISTABCG_MIXED`
环境开关；见 {doc}`mixed_precision`）。真实原生 level-2 Legacy 多重网格 setup
见 {doc}`true_mg` 与 {doc}`production`。

## 2. 数据与输入/输出

规范 HDF5 数据集 `data` 布局（四个时空维永远在最后）：

| 对象 | 形状 | dtype |
|---|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` | complex64 / complex128 |
| 源 / 解 | `[4, 3, X, Y, Z, T]` | 与求解精度一致 |
| 批量源 / 解 | `[B, 4, 3, X, Y, Z, T]` | 与求解精度一致 |
| Laplace 本征矢 | `[3, X, Y, Z]` | complex64 / complex128 |

使用根生产辅助函数的完整读写/转换示例：

```python
import tempfile
from pathlib import Path

import numpy as np
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(13)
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
    pyqcu.save_whole_gauge_in_CCDXYZT_to_npy_gauge_in_CCDXYZT(
        gauge, directory / "gauge.npy")
    pyqcu.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
        source, directory / "source.h5")
    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    gauge_npy = pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
        directory / "gauge.npy")
    source_h5 = pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(gauge_npy, gauge)
    assert np.array_equal(source_h5, source)
```

根辅助函数还支持 LIME 规范场、本征列表以及 perambulator/propagator 数据集；
低层 `pyqcu.tools` 转换函数继续用于自定义布局。转换细节与 CLI 见
{doc}`conversion`。

原生奇偶布局把完整场拆成 `[2, ..., X, Y, Z, T/2]`；请使用根
`get_parity_split_*_from_*` / `get_*_from_parity_split_*` 辅助函数，不要手工
reshape 数组；求解与残差必须使用同一边界相位。

## 3. 多 rank 执行（MPI 区域分解）

* 一个 Python 进程 == 一个 MPI rank；对 `cuda-qcu`，一个 rank == 一张卡。
* 生产驱动用 `--grid` 指定进程网格，或在导入 PyQCU 前设置
  `PYQCU_PROCESS_GRID=Gx,Gy,Gz,Gt`。
* 网格乘积等于 MPI world size 且整除全局格点；每个局部维度必须为偶数。
* 在 rank 0 读取/构造全局场，用 `tools.whole_xyzt2local_xyzt` 分发局部块；
  用 `tools.local_xyzt2whole_xyzt` 收集。HDF5 MPI-IO 局部块用
  `tools.hdf5oooxyzt2gridoooxyzt` / `tools.gridoooxyzt2hdf5oooxyzt`。
* `tools.norm` 与 `tools.vdot` 是 MPI 全局归约。

完整多 rank 根辅助函数示例（单进程也能运行；`mpirun -np 4` 时网格为
`2 2 1 1`）：

```python
import numpy as np
from mpi4py import MPI
import pyqcu

comm = MPI.COMM_WORLD
size = comm.Get_size()
lat = (4, 4, 4, 8)
grid = (2, 2, 1, 1) if size == 4 else (1, 1, 1, 1)
rng = np.random.default_rng(31)
whole = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
local_shape = pyqcu.get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
    lat, grid)
local = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
    whole, whole_lat_size=lat, grid_size=grid, comm=comm)
assert tuple(local.shape) == (3, 3, 4, *local_shape)
gathered = pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
    local, whole_lat_size=lat, grid_size=grid, comm=comm, root=0)
if comm.Get_rank() == 0:
    assert np.array_equal(gathered, whole)
fermion = (rng.normal(size=(4, 3, *lat))
           + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
local_fermion = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
    fermion, whole_lat_size=lat, grid_size=grid, comm=comm)
assert tuple(local_fermion.shape) == (4, 3, *local_shape)
gathered_fermion = pyqcu.get_whole_fermion_in_SCXYZT_from_local_fermion_in_SCxyzt(
    local_fermion, whole_lat_size=lat, grid_size=grid, comm=comm, root=0)
if comm.Get_rank() == 0:
    assert np.array_equal(gathered_fermion, fermion)
```

用完整生产驱动启动多 rank 原生求解：

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --source point --output solution.h5 --report report.json

mpirun -np 4 python docs/en/guide/production.py \
  --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \
  --gauge gauge.h5 --lat 24 24 24 64 --grid 1 1 1 4 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source point --output solution.h5 --report report.json
```

用 Slurm `srun` 时使用 `srun --mpi=pmix`；部分站点的裸 `srun` 会启动互相
独立的单例 MPI 进程。

## 4. 多右端项（MRHS）

根 `pyqcu.mrhs` 对多个源共享一次 setup，并支持在两次运行之间替换输入/输出
列表属性。根 `pyqcu.mrhs` 的 `mrhs_batch` 在全部后端默认 `4`；`mrhs_batch=1` 对每个源使用独立 runtime 事务
（`mode="single_source_fallback"`，
`batch_grouping="independent_single_source_transactions"`）；`mrhs_batch>1`
对每组源打开一个持久 `QcuSession`（`mode="mrhs_shared_setup"`，
`batch_grouping="shared_qcu_session_per_group"`）。CUDA 组还通过
`applyCloverMultigridPreconditionerInitQcu` 初始化一个持久原生
`LatticeCloverMultigrid` 对象，组结束用
`applyCloverMultigridPreconditionerEndQcu` 释放。c128 两层混合层级
（`PYQCU_MG_COARSE_C64=1`，可选 `PYQCU_MG_FINE64=1`）的组走融合多右端入口
`applyCloverMultigridMultiRhsQcu`：批量融合 Wilson/Clover/fine64-MR/FGMRES/
向量 kernel 在一个 tile 内处理多个 RHS 列（默认 tile 4，`PYQCU_MRHS_TILE`），
并融合批量 Wilson halo send/recv、compact 块对角 Clover 矩阵和批量带保护粗层
BiCGStab（批量点积/向量、宽 stencil dslash 与每方向一次粗 halo 交换）；
`last_report` 记录
`native_multi_rhs_kernel=True`、`batch_kernel_granularity="fused_multi_rhs_kernel"`、
`native_multi_rhs_scope` 与 `native_rhs_tile`。KUPL 两层 FGMRES/MR 配置
（单 rank 或多 rank、同精度或 c128/c64 混合粗层、可选 fine64）同样走原生融合
`applyCloverMultigridPreconditionerInitQcu` / `applyCloverMultigridMultiRhsQcu` /
`applyCloverMultigridPreconditionerEndQcu`（`native_multi_rhs_kernel=True`）；非
FGMRES/MR、未混合粗层的 `fine64`、实验开关等不支持配置（或
`PYQCU_MRHS_FUSED=0`）保持逐源持久组路径
（CUDA `applyCloverMultigridGroupSolveQcu`，KUPL `applyCloverMultigridQcu`，单
RHS，`native_multi_rhs_kernel=False`）。Torch `batch>1` 使用批量 Torch 算子/
Krylov（full/parity Legacy-MG 的 BiCGStab/FGMRES 与混合精度
`mixed_bistabcg_batch`，`fused_multi_rhs_kernel=True`、
`native_multi_rhs_kernel=False`、`batch_kernel_granularity="batched_torch_operator_krylov"`）。
standalone c128 Clover BiCGStab（`solver="bicgstab"`，`levels=1`）在 CUDA/KUPL
`batch>1` 时走 `applyCloverBistabCgMultiRhsQcu` 融合路径（CUDA scope
前缀 `standalone_clover_bicgstab_evenpc_fused_`；KUPL `kupl_standalone_clover_bicgstab_fused_`），混合/不支持配置
保留逐源路径。
原生 MG 每源 `last_report` 包含 `iterations`、`relative_residual`
（优先解析原生 `clover_multigrid.log` 的 full-operator residual gate，
`residual_source="native_full_residual_gate"`；日志缺 full residual 的
BiCGStab mixed outer 才回退 `applyCloverDiracQcu` 独立残差，
`residual_source="independent_applyCloverDiracQcu"`）、
`native_full_relative_residual` 与 `preconditioner_gate_events`；`m.tune_solver(source)`
可在当前层级上实测调优 outer/mu_pre/mu_post。下面完整示例求解两个右端项并用根
`pyqcu.matvec` 校验两个残差：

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
inputs = [torch.randn((4, 3, *lat), dtype=dtype, device=device)
          for _ in range(2)]
outputs = [torch.zeros_like(item) for item in inputs]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=outputs,
    local_fermion_in_list_in_SCxyzt=inputs,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=2, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=42,
)
solver.init()
returned = solver.run()
assert returned is outputs
assert solver.last_report["mode"] == "mrhs_shared_setup"
assert solver.last_report["batch_count"] == 1
solver.end()
residuals = [torch.zeros_like(item) for item in inputs]
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=residuals,
    local_fermion_in_list_in_SCxyzt=outputs,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=2, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
for residual, source in zip(residuals, inputs):
    relative = math.sqrt(
        pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - source)
        / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(source))
    assert relative < 1e-4, relative
```

原生 `levels=1` 独立 MRHS 与 `levels >= 2` 真实原生 Legacy 多重网格 MRHS 同样
受根 `pyqcu.mrhs` 支持（CUDA 2–4 层/多 rank，KUPL 2 层）；批量 HDF5 输出与可选
`--compare-sequential` 计时由完整源码程序 [`guide/mrhs.py`](guide/mrhs.py) 实现。

## 5. 完整直接调用指南

* [`guide/production.py`](guide/production.py) —— 原生/Torch 生产求解 CLI，
  含 HDF5/LIME 读写、stout 涂抹、level-2 MG 与多 rank。
* [`guide/mrhs.py`](guide/mrhs.py) —— 共享 setup 的 MRHS 生产 CLI。
* [`guide/native_mg.py`](guide/native_mg.py) —— 最小完整原生 level-2 Legacy
  多重网格程序。
