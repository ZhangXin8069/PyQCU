# 用户 API 用法

本页是公共 Python API 的精简参考：统一求解器调用、文件读写与转换、多 rank
执行。带命令行选项的完整生产驱动见 {doc}`production`。

## 1. 统一求解器调用

三个执行层暴露相同的公共选择器：

| 任务 | 公共调用 |
|---|---|
| 独立 Clover BiCGStab / CG | `pyqcu.solver.Krylov(backend="torch"|"kupl"|"cuda", method=..., operator=..., control=...).solve_result(rhs)` |
| 真实 Legacy 多重网格（level >= 2） | `pyqcu.solver.Multigrid(variant="legacy", backend=..., ...)` |
| 多右端项 | `pyqcu.solver.solve_mrhs_shared(...)` |
| Torch 混合精度 BiCGStab | `pyqcu.solver.mixed_bistabcg(...)` |

Torch 算符通过 `pyqcu.torch.dslash.TorchLinearOperator` 适配；原生 KUPL/CUDA
算符由 `QcuRuntime` 与 `KuplLinearOperator` / `CudaLinearOperator` 构造。控制
对象（`BiCGStabControl`、`CGControl`、`MRHSControl`）与结果封装
（`SolveResult`、`MRHSSolveResult`）在所有后端之间通用。

### Torch：通过 `Krylov` 独立求解

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov
from pyqcu.torch import dslash
from pyqcu.torch.dslash import TorchLinearOperator

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
kappa = 1.0 / (2.0 * mass + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=float(csw))
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=phase, verbose=False)
result = Krylov(
    backend="torch", method="bicgstab",
    operator=TorchLinearOperator(operator, mode="full"),
    control=BiCGStabControl(rtol=1e-5, max_iter=500)).solve_result(b)
relative = float(tools.norm(operator.matvec(result.x) - b) / tools.norm(b))
assert result.converged and relative < 1e-4, (result, relative)
```

Torch 便捷封装 `pyqcu.torch.solver.bistabcg(b, ...)` 直接返回解张量；
`Krylov` 提供与原生后端一致的控制/结果契约。

### 原生 KUPL / CUDA 独立求解

原生生产代码构造一个 `QcuRuntime`、一套奇偶规范场/Clover 场、一个算符适配
器，然后调用 `Krylov`。`rhs` 与 `result.x` 采用奇偶布局
`[2, 4, 3, X, Y, Z, T/2]`；用 `tools.poooxyzt2oooxyzt` 还原完整场，并在发布
前重算完整格点残差。本代码块对 KUPL 完整；CUDA/DCU 把 `backend` 改为
`"cuda"`、`device` 改为本 rank 设备、`qcu_module` 改为 `pyqcu.cuda.qcu`、
适配器改为 `CudaLinearOperator`：

```python
# docs-skip: requires the native KUPL/CUDA library (and a device for cuda)
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
mass, csw, phase, tol = 0.1, 1.160920226, (1, 1, 1, -1), 1e-6
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=tol, dtype=dtype, device=device,
    plan=1, max_iter=500, qcu_module=kupl_qcu)
runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
    tools.encode_boundary_phase(phase))
compact = define.lat_shape(runtime.params)
gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=dtype, device=device)
gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()))
rhs = torch.zeros((2, 4, 3, *compact), dtype=dtype, device=device)
rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()))
runtime.configure(plan=define._SET_PLAN2_)
ce, cei = runtime.make_clover(gauge, with_inverse=True, parity=0)
co, coi = runtime.make_clover(gauge, with_inverse=True, parity=1)
operator = KuplLinearOperator(
    runtime=runtime, gauge=gauge, parity=1, clover=(ce, co, cei, coi))
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=tol, max_iter=500)).solve_result(rhs)
assert result.converged
x = tools.poooxyzt2oooxyzt(result.x.contiguous()).to(device=device, dtype=dtype)
kappa = 1.0 / (2.0 * mass + 8.0)
reference = dslash.operator(
    U=U, clover_term=dslash.make_clover(
        U=U, kappa=float(kappa), csw=float(csw)),
    kappa=float(kappa), boundary_phase=phase, verbose=False)
relative = float(tools.norm(reference.matvec(x) - b) / tools.norm(b))
assert relative < 1e-4, relative
```

`result.residual_scope` 是 `SCHUR`；Schur 递推残差不是完整格点验收数字。
独立混合精度 Clover BiCGStab 在求解前设置 `KUPL_CLOVER_MIXED=1` 或
`PYQCU_CLOVER_BISTABCG_MIXED=1`（见 {doc}`mixed_precision`）。真实 level-2
Legacy 多重网格见 {doc}`true_mg` 与 {doc}`production`。

## 2. 数据与输入/输出

规范 HDF5 数据集 `data` 布局（四个时空维永远在最后）：

| 对象 | 形状 | dtype |
|---|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` | complex64 / complex128 |
| 源 / 解 | `[4, 3, X, Y, Z, T]` | 与求解精度一致 |
| 批量源 / 解 | `[B, 4, 3, X, Y, Z, T]` | 与求解精度一致 |
| Laplace 本征矢 | `[3, X, Y, Z]` | complex64 / complex128 |

使用公共 `pyqcu.tools` 函数的完整读写/转换示例：

```python
import tempfile
from pathlib import Path

import numpy as np
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(13)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    tools.write_gauge(directory / "gauge.h5", gauge,
                      metadata={"csw": 1.160920226,
                                "reference_mass": -0.277})
    tools.write_gauge(directory / "gauge_qdp.npy", gauge, layout="qdp")
    tools.write_fermion(directory / "source.h5", source)
    tools.write_fermion(directory / "source_parity.npz", source,
                        layout="qdp_compressed")
    gauge_canon, meta = tools.read_gauge(directory / "gauge.h5")
    gauge_qdp, _ = tools.read_gauge(directory / "gauge_qdp.npy", layout="qdp")
    source_canon, _ = tools.read_fermion(directory / "source.h5")
    source_comp, _ = tools.read_fermion(
        directory / "source_parity.npz", layout="qdp_compressed")
    assert np.array_equal(gauge_canon, gauge)
    assert abs(float(meta["csw"]) - 1.160920226) < 1e-12
    assert np.array_equal(gauge_qdp, gauge)
    assert np.array_equal(source_canon, source)
    assert np.array_equal(source_comp, source)
```

`tools.read_gauge`/`read_fermion` 也能读取 LIME 规范场并返回规范布局；
`tools.read_laplace_eigen`/`write_laplace_eigen` 处理 `[3,X,Y,Z]` 本征矢。
`tools.save_tensor_h5`/`load_tensor_h5` 把任意张量按原形状保存到 HDF5
`data`。转换细节与 CLI 见 {doc}`conversion`。

原生奇偶布局把完整场拆为 `[2, ..., X, Y, Z, T/2]`；请使用
`tools.oooxyzt2poooxyzt` 与 `tools.poooxyzt2oooxyzt`，不要手工 reshape
QDP/QDP 压缩数组。边界相位通过 `tools.encode_boundary_phase(phase)` 打包到
`set_ptrs[100]`；求解与残差必须使用相同相位。

## 3. 多 rank 执行（MPI 区域分解）

* 一个 Python 进程 == 一个 MPI rank；对 `cuda-qcu`，一个 rank == 一张卡。
* 生产驱动用 `--grid` 指定进程网格，或在导入 PyQCU 前设置
  `PYQCU_PROCESS_GRID=Gx,Gy,Gz,Gt`。
* 网格乘积等于 MPI world size 且整除全局格点；每个局部维度必须为偶数。
* 在 rank 0 读取/构造全局场，用 `tools.whole_xyzt2local_xyzt` 分发局部块；
  用 `tools.local_xyzt2whole_xyzt` 收集。HDF5 MPI-IO 局部块用
  `tools.hdf5oooxyzt2gridoooxyzt` / `tools.gridoooxyzt2hdf5oooxyzt`。
* `tools.norm` 与 `tools.vdot` 是 MPI 全局归约。

完整多 rank 局部块示例（单进程也能运行；`mpirun -np 4` 时使用网格
`2 2 1 1`）：

```python
import os
from mpi4py import MPI

comm = MPI.COMM_WORLD
size = comm.Get_size()
grid = (2, 2, 1, 1) if size == 4 else (1, 1, 1, 1)
os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)

import pyqcu.cann as torch
from pyqcu import lattice, tools

global_lat = (4, 4, 4, 8)
local_lat = tuple(global_lat[i] // grid[i] for i in range(4))
if comm.Get_rank() == 0:
    whole = torch.zeros((3, 3, 4, *global_lat), dtype=torch.complex64,
                        device=torch.device("cpu"))
    lattice.generate_gauge_field(whole, sigma=0.1, seed=7, verbose=False)
else:
    whole = None
local = tools.whole_xyzt2local_xyzt(
    torch.complex64, torch.device("cpu"), list(global_lat), whole, root=0)
assert tuple(local.shape[-4:]) == local_lat
gathered = tools.local_xyzt2whole_xyzt(local, root=0)
if comm.Get_rank() == 0:
    assert tools.norm(gathered - whole) == 0.0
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

`solve_mrhs_shared` 执行一次共享 setup，并对每个右端项求解一次，通过
`apply` 回调独立重算每个残差。下面完整 Torch 示例在同一算符上解两个右端项：

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import MRHSControl
from pyqcu.solver import bistabcg, solve_mrhs_shared
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
batch = torch.randn((2, 4, 3, *lat), dtype=dtype, device=device)
result = solve_mrhs_shared(
    backend="torch",
    setup=lambda: operator,
    solve=lambda op, rhs: bistabcg(
        b=rhs, matvec=op.matvec, tol=1e-5, max_iter=500,
        x0=torch.zeros_like(rhs), if_rtol=True, verbose=False),
    apply=lambda op, field: op.matvec(field),
    b_batch=batch,
    control=MRHSControl(rtol=1e-5, max_iter=500,
                        block_size=int(batch.shape[0])),
    norm=tools.norm,
)
assert result.converged and len(result.x) == 2, result
assert all(value < 1e-4 for value in result.relative_true_residual), result
```

原生 KUPL/CUDA 共享 setup 实现（含真实多重网格上下文复用、批量 HDF5 输出与
可选的 `--compare-sequential` 计时）是完整程序
[`guide/mrhs.py`](guide/mrhs.py)。原生后端没有批量 block-Krylov ABI；
`solve_mrhs(backend="kupl"/"cuda")` 显式报错，`solve_mrhs_shared` 对三个后端
统一支持。

## 5. 完整直接调用指南

* [`guide/production.py`](guide/production.py) —— 原生/Torch 生产求解 CLI，
  含 HDF5/LIME 读写、stout 涂抹、level-2 MG 与多 rank。
* [`guide/mrhs.py`](guide/mrhs.py) —— 共享 setup 的 MRHS 生产 CLI。
* [`guide/native_mg.py`](guide/native_mg.py) —— 最小完整原生 level-2 Legacy
  多重网格程序。
