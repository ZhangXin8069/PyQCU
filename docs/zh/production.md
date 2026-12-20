# 生产指南：原生 QCU、真实多重网格与 MRHS

PyQCU 的生产求解主体包括四部分：

| 主体 | 主路径 | 实现 |
|---|---|---|
| `cuda-qcu` | GPU/DCU，一个进程对应一个 rank 与一张卡 | C++ CUDA/DCU 库，经 Cython 桥调用 |
| `kupl-qcu` | CPU x86_64 / aarch64 | 独立 C++17 MPI+OpenMP 库 |
| 真实多重网格 | Legacy 层级，**level >= 2** | 原生 C++ 近零空间向量 + 33-tensor Galerkin 粗算符 |
| MRHS | 一次 setup 共享给 `B` 个右端项 | `pyqcu.solver.solve_mrhs_shared` |

`torch-qcu` 仍是参考/原型内核，适合 CPU、NVIDIA GPU、昇腾 NPU 以及小规模
正确性检查；当原生 KUPL 或 CUDA 库可用时，它不是主要生产后端。

三个后端的求解器调用入口完全统一：

* `pyqcu.solver.Krylov(backend=..., method=..., operator=..., control=...)`
  —— 单右端项 Clover BiCGStab / CG；
* `pyqcu.solver.Multigrid(variant="legacy", backend=..., ...)`
  —— 真实多级层级（`levels >= 2`）；
* `pyqcu.solver.solve_mrhs_shared(...)`
  —— 多个右端项共享一次 setup。

原生独立 Clover BiCGStab（`applyCloverBistabCgQcu`）**不是**多重网格：它只
做一次算符 setup 的单右端项求解。真实多重网格是下面的 Legacy 层级；混合
精度 Legacy MG（`run_mixed`）也绝不能称作独立混合精度 BiCGStab。

## 完整生产程序

文档附带三个完整、可直接复制运行的程序：

* [`guide/production.py`](guide/production.py) —— 单右端项：读取 HDF5/LIME/
  NPY 规范场，可选 stout 涂抹，point/wall/random/file 源，独立求解或真实
  level-2 多重网格求解，独立真残差，输出 HDF5 解与 JSON 报告。
* [`guide/mrhs.py`](guide/mrhs.py) —— `B` 个右端项共享一次 setup，逐右端项
  独立真残差，批量 HDF5 输出 `[B, 4, 3, X, Y, Z, T]`。
* [`guide/native_mg.py`](guide/native_mg.py) —— 最小完整的原生 level-2
  Legacy 多重网格构建示例（KUPL 或 CUDA）。

完整选项见各脚本 `--help`。典型命令：

```bash
# 4 MPI ranks, native CPU KUPL standalone Clover BiCGStab
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --gauge gauge_32x32x32x64.h5 --lat 32 32 32 64 --grid 2 2 1 1 \
  --source point --max-iter 2000 --output solution.h5 --report report.json

# 4 MPI ranks, 4 DCUs: real Legacy multigrid, one process per device
mpirun -np 4 python docs/en/guide/production.py \
  --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \
  --gauge gauge_32x32x32x64.h5 --lat 32 32 32 64 --grid 1 1 1 4 \
  --mass -0.277 --csw 1.160920226 --tol 1e-8 \
  --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source wall --output solution.h5 --report report.json

# MRHS: one setup shared by 4 sources
mpirun -np 4 python docs/en/guide/mrhs.py \
  --kernel kupl-qcu --dtype c128 --gauge gauge_32x32x32x64.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --batch 4 --source point --output solutions.h5 --report mrhs.json
```

程序退出码：PASS 返回 `0`；FAIL 返回 `1`（独立残差未过门，不发布解文件）；
请求的原生库或设备不可用时 SKIP 返回 `2`。验收线为所选精度的
`max(10*tol, 2048*eps)`，与 `pyqcu.test` 一致。

HDF5 规范场/费米子使用规范布局（`[3,3,4,X,Y,Z,T]` 与 `[4,3,X,Y,Z,T]`）。
LIME/QDP 文件可直接传给 `--gauge`，读取器自动识别 LIME 并转为规范布局；
NPY/NPZ 的 QDP 数组需传 `--gauge-layout qdp`。

## 求解器自动调优

使用 `pyqcu.tools.solver_tune` 在选定的单一后端上，把按 dtype 匹配的 Clover
BiCGStab（c128 混合精度、c64 全精度）与 Legacy-Multigrid 参数预设，同固定
rank 数下的所有合法进程网格分解一起测量。CUDA/DCU 通过 `PYQCU_CUDA_BLOCK_SIZE`（16 到 256 的 2 的幂）搜索运行时
发射 block-size；KUPL 搜索每个 rank 的 OpenMP 线程数。每个候选在隔离进程中运行，
带硬超时与 `min_wall_ms` 剪枝；完整参数、独立真残差、收敛门控字段与计时写入
JSON 缓存以及 `pyqcu.solver.profile.csv`、`pyqcu.solver.record.csv`。CUDA 多重网格
候选必须满足 `preconditioner_gate_events == 0` 且
`preconditioner_gate_disabled == False`，否则 fail-closed。`--dry-run` 查看计划；
生产默认 `--strategy staged`，完整笛卡尔积用 `--strategy full`。

**需要源码 checkout**：调优器执行的求解驱动位于 `pyqcu.testing.simple.mpi`，
只随 PyQCU 源码 checkout 发行（安装的 wheel/sdist 不含 `pyqcu.testing`）；
CLI 启动时即检查并给出明确错误，不会等到某候选内部才失败。其他边界：KUPL
BiCGStab 按原样使用输入的规范场，因此 `--backend kupl` 配
`--stout-nstep > 0` 时必须提供已经 stout 涂抹的规范场并加
`--stout-already-applied`；Torch 独立混合 BiCGStab 只支持单 rank 与 HDF5
输入，Torch Legacy-Multigrid 只提供 `bicgstab`/`ca-gcr` 外层（没有 FGMRES
外层）。每个目录只放一个 JSON 缓存：profile/record CSV 文件名固定在其旁
（沿用 PyQCD einsum 的 profile-dir 约定；`PYQCU_TUNE_CACHE` 缺省为同一份
累积所有后端的缓存）。共享节点噪声较大或最终确认时，传 `--repeat 3`（每个
候选取 3 次计时的 median/MAD）并可加 `--min-wall-factor 1.05`，避免近优候选
被单次噪声剪枝。

```bash
# CUDA/DCU: fixed rank count, automatic legal grid x block-size x solver preset
python -m pyqcu.tools.solver_tune --backend cuda \
  --lat 24 24 24 64 --ranks 4 --dtype c128 \
  --gauge conf.lime --source source.h5 --mass -0.277 --csw 1.160920226 \
  --t-boundary -1 --timeout 900 --budget 7200 --strategy staged

# KUPL: fixed rank count, automatic grid x per-rank threads x solver preset
python -m pyqcu.tools.solver_tune --backend kupl \
  --lat 24 24 24 64 --ranks 16 --dtype c128 \
  --gauge conf.lime --source source.h5 --threads 18 9 36 --timeout 900

# Torch: one rank, HDF5 or LIME input
python -m pyqcu.tools.solver_tune --backend torch --lat 8 8 8 16 --ranks 1 \
  --dtype c128 --gauge gauge.h5 --source source.h5 --quick --timeout 300
```

## 文件读写与数据格式转换

规范布局与转换函数位于 `pyqcu.tools`，不依赖原生后端或 MPI：

| 对象 | PyQCU 规范 / HDF5 `data` | QDP / PyQUDA |
|---|---|---|
| 规范场 | `[3,3,4,X,Y,Z,T]` | `[dir,T,Z,Y,X,3,3]` |
| 费米子（完整） | `[4,3,X,Y,Z,T]` | `[T,Z,Y,X,4,3]` |
| 费米子（奇偶压缩） | — | `[2,T,Z,Y,X/2,4,3]` |
| Laplace 本征矢 | `[3,X,Y,Z]` | `[Z,Y,X,3]` |

`tools.read_gauge` / `write_gauge`、`read_fermion` / `write_fermion` 与
`read_laplace_eigen` / `write_laplace_eigen` 按后缀选择 HDF5/NPY/NPZ/LIME
并显式转换布局。下面的完整示例读写 HDF5、LIME、QDP NPY 与奇偶压缩 NPZ，
并断言往返一致：

```python
import tempfile
from pathlib import Path

import numpy as np
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(7)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
eigen = (rng.normal(size=(3, 4, 4, 4))
         + 1j * rng.normal(size=(3, 4, 4, 4))).astype(np.complex128)

with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)

    # Canonical HDF5 with physics metadata.
    tools.write_gauge(directory / "gauge.h5", gauge,
                      metadata={"csw": 1.160920226,
                                "reference_mass": -0.277})
    gauge_h5, meta = tools.read_gauge(directory / "gauge.h5")
    assert np.array_equal(gauge_h5, gauge)
    assert abs(float(meta["csw"]) - 1.160920226) < 1e-12

    # LIME/QDP gauge round trip (LIME stores double precision).
    tools.write_gauge(directory / "gauge.lime", gauge,
                      csw=1.160920226, reference_mass=-0.277)
    gauge_lime, lime_meta = tools.read_gauge(directory / "gauge.lime")
    assert tuple(lime_meta["lattice_xyzt"]) == lat
    assert np.allclose(gauge_lime, gauge)

    # QDP NPY gauge round trip.
    tools.write_gauge(directory / "gauge_qdp.npy", gauge, layout="qdp")
    gauge_qdp, _ = tools.read_gauge(directory / "gauge_qdp.npy", layout="qdp")
    assert np.array_equal(gauge_qdp, gauge)

    # Fermion HDF5 and parity-compressed QDP NPZ round trips.
    tools.write_fermion(directory / "source.h5", source)
    source_h5, _ = tools.read_fermion(directory / "source.h5")
    assert np.array_equal(source_h5, source)
    tools.write_fermion(directory / "source_qdp_parity.npz", source,
                        layout="qdp_compressed")
    source_parity, _ = tools.read_fermion(
        directory / "source_qdp_parity.npz", layout="qdp_compressed")
    assert np.array_equal(source_parity, source)

    # Laplace eigenvector QDP NPZ round trip.
    tools.write_laplace_eigen(directory / "eig.npz", eigen, layout="qdp")
    eigen_out, _ = tools.read_laplace_eigen(
        directory / "eig.npz", layout="qdp")
    assert np.array_equal(eigen_out, eigen)
```

命令行同样可用：

```bash
python -m pyqcu.tools.convert --kind gauge \
  --input conf.lime --output conf.h5
python -m pyqcu.tools.convert --kind source \
  --input src_qdp.npy --input-layout qdp --output src.h5
python -m pyqcu.tools.convert --kind laplace-eigen \
  --input eig_qdp.npz --input-layout qdp --output eig.h5
```

原生奇偶算符使用布局辅助函数：`oooxyzt2poooxyzt` 把完整场拆成
`[2, ..., X, Y, Z, T/2]`（时间轴压缩），`poooxyzt2oooxyzt` 恢复为完整
`[..., X, Y, Z, T]`：

```python
import pyqcu.cann as torch
from pyqcu import tools

device = torch.device("cpu")
field = torch.randn((4, 3, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
parity = tools.oooxyzt2poooxyzt(field)
assert tuple(parity.shape) == (2, 4, 3, 4, 4, 4, 4)
restored = tools.poooxyzt2oooxyzt(parity)
assert tools.norm(restored - field) == 0.0
```

`tools.save_tensor_h5`/`load_tensor_h5` 把任意张量按原形状保存到 HDF5
`data`；`tools.gridoooxyzt2hdf5oooxyzt` / `hdf5oooxyzt2gridoooxyzt` 通过
MPI-IO 读写全局 HDF5 的各 rank 局部块，避免每个 rank 读取完整文件。

## 多 rank 执行

一个 Python 进程对应一个 MPI rank；对 `cuda-qcu`，一个 rank 拥有一张 GPU/DCU
（不得在一个进程内启动多个 GPU worker）。四维进程网格为 `Gx,Gy,Gz,Gt`：

* 生产驱动传 `--grid Gx Gy Gz Gt`，或在导入 PyQCU 前设置
  `PYQCU_PROCESS_GRID=Gx,Gy,Gz,Gt`；
* `Gx*Gy*Gz*Gt` 必须等于 MPI world size；
* 每个网格因子必须整除全局格点，且每个**局部**维度必须为偶数（奇偶布局压缩
  `T/2`）；
* 使用 `mpirun -np N ...` 或 `srun --mpi=pmix ...` 启动（部分站点裸 `srun`
  会启动互相独立的单例 MPI 进程）。

原生内核与 Torch 算符都要求**本 rank 的局部块**；可在 rank 0 读取全局
HDF5/LIME/NPY 后用 `tools.whole_xyzt2local_xyzt` 分发，HDF5 也可用
`tools.hdf5oooxyzt2gridoooxyzt` 走 MPI-IO。反向用
`tools.local_xyzt2whole_xyzt` 收集到 rank 0。下面完整示例在单进程下直接运行，
在 `mpirun -np 4` 下自动使用 `2,2,1,1` 网格：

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

4 rank 运行完整生产驱动：

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

## 统一求解器调用

### Torch：通过 `Krylov` 调用独立 BiCGStab

`TorchLinearOperator(op, mode="full")` 把 Torch Clover 算符接到与原生后端
相同的 `Krylov` 选择器：

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov
from pyqcu.torch import dslash
from pyqcu.torch.dslash import TorchLinearOperator

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")
dtype = torch.complex64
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

### 原生 `kupl-qcu` / `cuda-qcu`：完整独立 Clover 求解

原生生产路径构造一个 `QcuRuntime`、奇偶规范场/Clover 场、一个线性算符适配
器并调用一次 `Krylov`。原生 `result.x` 在奇偶布局下返回，残差范围是
`SCHUR`；发布前用 `tools.poooxyzt2oooxyzt` 还原完整场，并用最终精度算符独立
重算完整格点残差。下面是完整 KUPL 示例；CUDA/DCU 把 `backend` 改为
`"cuda"`、`device` 改为本 rank 设备，并替换为 `CudaLinearOperator` 与
`pyqcu.cuda.qcu`：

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
device = torch.device("cpu")                      # "cuda:0" for CUDA/DCU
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

`cuda-qcu` 使用 `CudaLinearOperator` 与 `from pyqcu.cuda import qcu as
qcu_module`。独立混合精度 Clover BiCGStab 在创建算符前设置
`KUPL_CLOVER_MIXED=1` 或 `PYQCU_CLOVER_BISTABCG_MIXED=1`（见
{doc}`mixed_precision`）。

## 真实 Legacy 多重网格（level >= 2）

单层调用（`--levels 1`）只是细层 Krylov 求解器，不能当作多重网格结果。
真实 Legacy 层级至少两级：原生 C++ 构建器在每个过渡层构造近零空间向量与
33-tensor Galerkin 粗算符，求解器在层级外运行右预条件 FGMRES + MR 平滑。

生产命令为 [`guide/production.py`](guide/production.py) 的
`--solver mg --levels 2 ...` 以及 [`guide/mrhs.py`](guide/mrhs.py) 的
`--solver mg`。原生层级在共享 `params`/`argv` 表中配置：

* `_MG_NUM_LEVEL_ = 2`；
* `_MG_LEVEL1_E_ = E`（由 `--dof 12 E` 给出粗空间大小），几何字段
  `_MG_LEVEL1_X_/Y_/Z_/T_` = `fine_odd / mg_grid`，其中
  `fine_odd = (X, Y, Z, T/2)`；
* `_MG_USE_OUTER_MODE_ = FGMRES | MR | encode_mu_post(12)`，`_MG_MU_PRE_ = 2`；
* 粗资产按 `(null_vectors, hop_nn, hop_diag, sitting)` 写入
  `set_ptrs[30:34]`，并在层级生命周期内保持张量存活；
* 在构建 stencil 前用 `applyMultigridLocalOrthogonalizeQcu` 对 null-vector
  块正交归一（KUPL 构建器必需，CUDA 上安全）。

[`guide/native_mg.py`](guide/native_mg.py) 是完整独立的原生 level-2 程序：
在 KUPL 上用上述四组 ABI 调用构建资产，经
`Multigrid(variant="legacy", backend=...)` 求解，并断言独立完整格点残差。
CUDA/DCU 传 `--backend cuda --device cuda:0`（一进程一卡）。

```{literalinclude} guide/native_mg.py
:language: python
:caption: guide/native_mg.py — complete native level-2 Legacy multigrid
```

同一公开选择器的 Torch Legacy 层级（适合小格点正确性检查；性能路径是原生
C++ 层级）：

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
source = torch.randn((4, 3, *lat), dtype=dtype, device=device)
with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[dtype] * 2, device_list=[device] * 2,
    U=U, clover_term=clover, kappa=float(kappa),
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as solver:
    solution = solver.solve(source)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=phase, verbose=False)
relative = float(tools.norm(operator.matvec(solution) - source)
                 / tools.norm(source))
assert relative < 1e-4, relative
```

## 多右端项（MRHS）

生产 MRHS 路线是**共享 setup**：只构建一次运行时/算符/Clover（或一套多重
网格层级），所有右端项复用同一 setup 求解；每个右端项仍独立重算最终精度的
真残差。原生后端没有批量 block Krylov ABI；`solve_mrhs(backend="cuda"/"kupl")`
会显式报错（fail-closed）而不是静默循环，`solve_mrhs_shared` 是三个后端统一
支持的共享 setup API。

完整 Torch 共享 setup 示例：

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

原生 KUPL/CUDA 以及真实多重网格 MRHS 使用 [`guide/mrhs.py`](guide/mrhs.py)：
其上下文构建函数只构造一次原生 runtime、Clover 资产以及可选的 level-2 层级；
`solve` 回调对每个源执行原生 Krylov 或 MG 求解；`apply` 回调重算每个完整
格点残差。批量解原子写入 HDF5 `data`，形状 `[B, 4, 3, X, Y, Z, T]`。传
`--compare-sequential` 可额外计时 `B` 次独立 setup 以比较 setup 摊销收益。
