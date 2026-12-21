# 生产指南：原生 QCU、真实多重网格与 MRHS

PyQCU 的生产求解主体包括四部分：

| 主体 | 主路径 | 实现 |
|---|---|---|
| `cuda-qcu` | GPU/DCU，一个进程对应一个 rank 与一张卡 | C++ CUDA/DCU 库，经 Cython 桥调用 |
| `kupl-qcu` | CPU x86_64 / aarch64 | 独立 C++17 MPI+OpenMP 库 |
| 真实多重网格 | Legacy 层级，**level >= 2** | 原生 C++ 近零空间向量 + 33-tensor Galerkin 粗算符 |
| MRHS | 一次 setup 共享给 `B` 个右端项 | `pyqcu.mrhs` / `pyqcu.solver.solve_mrhs_shared` |

`torch-qcu` 仍是参考/原型内核，适合 CPU、NVIDIA GPU、昇腾 NPU 与小规模
正确性检查；原生 KUPL 或 CUDA 库可用时它是主要生产后端。

本页所有示例使用公开根快捷入口：

* `pyqcu.mrhs` / `pyqcu.dirac_mrhs` —— 四段式共享 setup 求解门面
  （`give -> init -> run -> end`）；
* `pyqcu.matvec` / `pyqcu.dirac_matvec` —— 三端完整 Wilson-Clover dslash；
* `pyqcu.laplace_matvec`、`pyqcu.laplace_eigen`、`pyqcu.stout_smear` ——
  三端 Laplacian、本征对与 stout 涂抹门面；
* `pyqcu.solver.Krylov`、`pyqcu.solver.Multigrid` 与
  `pyqcu.solver.solve_mrhs_shared` 仍作为自定义线性算符协议的低层封装保留。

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
* [`guide/root_facades.py`](guide/root_facades.py) —— 五个根快捷入口与根辅助函数
  读写的完整可执行示例。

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
输入，Torch Legacy-Multigrid 与 `pyqcu.mrhs` 提供 `bicgstab`、`ca-gcr` 与
`fgmres` 外层（`fgmres` 默认 FGMRES(10) 加原生风格 MR pre/post 平滑）。
每个目录只放一个 JSON 缓存：profile/record CSV 文件名固定在其旁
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

规范布局与公开转换函数以根辅助函数形式由 `pyqcu` 暴露（底层由
`pyqcu.tools` 实现），不依赖原生后端或 MPI：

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
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(7)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
eigen_list = [
    (rng.normal(size=(3, 4, 4, 4))
     + 1j * rng.normal(size=(3, 4, 4, 4))).astype(np.complex128)
    for _ in range(2)
]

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
    pyqcu.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        source, directory / "source.npy")
    pyqcu.save_whole_eigen_list_in_CXYZ_to_npy_eigen_list_in_CXYZ(
        eigen_list, directory / "eigen.npy")
    pyqcu.save_whole_eigen_list_in_CXYZ_to_hdf5_eigen_list_in_CXYZ(
        eigen_list, directory / "eigen.h5")

    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    gauge_npy = pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
        directory / "gauge.npy")
    source_h5 = pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    source_npy = pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        directory / "source.npy")
    eigen_npy = pyqcu.get_whole_eigen_list_in_CXYZ_from_npy_eigen_list_in_CXYZ(
        directory / "eigen.npy")
    eigen_hdf5 = pyqcu.get_whole_eigen_list_in_CXYZ_from_hdf5_eigen_list_in_CXYZ(
        directory / "eigen.h5")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(gauge_npy, gauge)
    assert np.array_equal(source_h5, source)
    assert np.array_equal(source_npy, source)
    assert len(eigen_npy) == len(eigen_hdf5) == 2
    assert all(np.array_equal(saved, read)
               for saved, read in zip(eigen_list, eigen_npy))
    assert all(np.array_equal(saved, read)
               for saved, read in zip(eigen_list, eigen_hdf5))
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
import pyqcu
import pyqcu.cann as torch

device = torch.device("cpu")
field = torch.randn((4, 3, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
parity = pyqcu.get_parity_split_fermion_in_PSCxyzt_from_fermion_in_SCxyzt(
    field)
assert tuple(parity.shape) == (2, 4, 3, 4, 4, 4, 4)
restored = pyqcu.get_fermion_in_SCxyzt_from_parity_split_fermion_in_PSCxyzt(
    parity)
assert pyqcu.get_relative_error_in_SCXYZT_from_fermion_a_in_SCXYZT_and_fermion_b_in_SCXYZT(
    restored, field) == 0.0

gauge = torch.randn((3, 3, 4, 4, 4, 4, 8), dtype=torch.complex64,
                    device=device)
gauge_parity = pyqcu.get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt(
    gauge)
assert tuple(gauge_parity.shape) == (2, 3, 3, 4, 4, 4, 4, 4)
gauge_restored = pyqcu.get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt(
    gauge_parity)
assert float((gauge_restored - gauge).abs().max()) == 0.0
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

coord = pyqcu.get_rank_coord_in_xyzt_from_rank(comm.Get_rank(), grid)
assert pyqcu.get_rank_from_grid_coord_in_xyzt(coord, grid) == comm.Get_rank()
```

4 rank 运行完整生产驱动：

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

## 统一求解器调用

### Torch：根 `pyqcu.mrhs` 细层生产求解

根四段式门面按引用接收预分配输出列表，一次共享层级 setup 后把解就地写入输出；
随后用根 `pyqcu.matvec` 独立校验完整格点残差：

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
    levels=1, dof=(12,), mg_grid=(2, 2, 2, 2), min_size=2,
    outer="bicgstab", t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solved_iterations = solver.last_report["sources"][0]["iterations"]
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
assert solved_iterations is not None and solved_iterations > 0
assert relative < 1e-4, relative
print(f"root mrhs fine-level solve residual = {relative:.3e}")
```

### 原生 `kupl-qcu` / `cuda-qcu`：根独立 Clover 求解

`pyqcu.mrhs` 在 `solver="bicgstab"`（`levels=1`）时封装原生 `QcuRuntime`、奇偶规范场/Clover 资产与
共享原生 Clover BiCGStab 求解（KUPL 或 CUDA/DCU）。门面内部转换到紧凑奇偶
布局，并把完整格点解写入调用方输出张量。下面代码块使用 KUPL；CUDA/DCU 把
`backend` 改为 `"cuda"`、`device` 改为本 rank 设备。真实原生 `levels >= 2`
Legacy 多重网格也已由根 `pyqcu.mrhs` 内置支持（原生 null-vector / 33-tensor
stencil 构建与 `applyCloverMultigridQcu`；CUDA 支持 2–4 层与多 rank，KUPL 支持
2 层）；上方仅源码 checkout 可运行的驱动配方保留用于完整参数扫描：

```python
# docs-skip: requires the native KUPL/CUDA library (and a device for cuda)
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.1, 1.160920226
backend = "kupl"                 # switch to "cuda" for CUDA/DCU
device = torch.device("cpu")     # "cuda:0" or the rank device for CUDA/DCU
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

`cuda-qcu` 使用同一根代码块并设 `backend="cuda"`，每个 MPI rank 一张卡。
**KUPL / CUDA 原生后端**的独立混合精度 Clover BiCGStab 在创建门面之前设置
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

同一 level-2 层级通过根 `pyqcu.mrhs` 可选择奇偶 cached 资产与原生风格
FGMRES(10)+MR 外层（适合小格点正确性检查与 Torch 数值基准）：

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
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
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
report = solver.last_report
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
assert report["backend"] == "torch" and report["source_count"] == 1
```

## 多右端项（MRHS）

生产 MRHS 路线通过根 `pyqcu.mrhs` 实现**共享 setup**：Torch 层级或原生独立
算符只构造一次，在 `init()`/`end()` 之间替换输入/输出列表属性，在同一 setup 上
逐个求解右端项；每个源仍独立重算完整格点真残差。原生 `pyqcu.mrhs` 支持
`levels=1` 独立 Clover BiCGStab；原生 `levels >= 2` 真实多重网格由根
`pyqcu.mrhs` 支持（共享原生 MG 资产构建器随包发行；CUDA 多 rank 使用分布式
overlap-patch setup，CUDA 2-4 层 / KUPL 2 层单 rank；支持 `PYQCU_MG_COARSE_C64=1`
与 `PYQCU_MG_FINE64=1`）。原生后端 `mrhs_batch>1` 使用组内持久 `QcuSession`
（`mode="mrhs_shared_setup"`，`batch_grouping="shared_qcu_session_per_group"`）；
CUDA 组另外只初始化一次持久原生 `LatticeCloverMultigrid` 对象并在组末释放。
c128 两层混合层级的组走融合多右端入口 `applyCloverMultigridMultiRhsQcu`：每个
原生 tile（默认 4 RHS，`PYQCU_MRHS_TILE`）用融合批量 Wilson/Clover/fine64-MR/
FGMRES/向量 kernel 一起求解，并包含批量 Wilson halo send/recv、compact 块对角
Clover 与批量带保护粗层 BiCGStab（批量点积/向量/宽 stencil dslash/批量 halo）；
`last_report` 如实记录 `native_multi_rhs_kernel=True`、
`batch_kernel_granularity="fused_multi_rhs_kernel"`、`native_multi_rhs_scope`
与 `native_rhs_tile`。KUPL 配置（单/多 rank、同精度或 c128/c64 混合粗层、可选 fine64 的两层
FGMRES/MR）通过
`applyCloverMultigridPreconditionerInitQcu` / `applyCloverMultigridMultiRhsQcu` /
`applyCloverMultigridPreconditionerEndQcu` 走同一原生融合批量口径
（`native_multi_rhs_kernel=True`）；非 FGMRES/MR、未混合粗层的 fine64、实验开关等
不支持配置或 `PYQCU_MRHS_FUSED=0` 保持逐源持久组路径（CUDA
`applyCloverMultigridGroupSolveQcu`、KUPL `applyCloverMultigridQcu`，
`native_multi_rhs_kernel=False`）。Torch `batch>1` 走批量 Torch 算子/Krylov
（full/parity Legacy-MG 的 BiCGStab/FGMRES 与混合精度 `mixed_bistabcg_batch`，
`fused_multi_rhs_kernel=True`、`native_multi_rhs_kernel=False`、
`batch_kernel_granularity="batched_torch_operator_krylov"`）并逐源重算全算符残差。
standalone c128 Clover BiCGStab（`solver="bicgstab"`，`levels=1`）在 CUDA/KUPL
`batch>1` 走 `applyCloverBistabCgMultiRhsQcu`（compact Clover、
halo-overlap/批量内核与独立 scope），混合/不支持配置保留逐源求解。
每源报告迭代数与全算符残差，并支持
`m.tune_solver(source)` 调优 outer/mu_pre/mu_post。带批量 HDF5 输出与
`--compare-sequential` 计时的完整源码程序 `guide/mrhs.py` 仍保留。历史
`shared setup vs fresh-per-source` 数字只表示 setup 摊销，不是批量内核加速。
下面是带可变输入/输出列表的完整根共享 setup 示例：

完整 Torch 共享 setup 示例：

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
first = solver.run()
assert first is outputs
assert solver.last_report["mode"] == "mrhs_shared_setup"
assert solver.last_report["batch_count"] == 1

new_inputs = [torch.randn((4, 3, *lat), dtype=dtype, device=device)
              for _ in range(4)]
new_outputs = [torch.zeros_like(item) for item in new_inputs]
solver.local_fermion_in_list_in_SCxyzt = new_inputs
solver.local_fermion_out_list_in_SCxyzt = new_outputs
second = solver.run()
assert second is new_outputs
assert solver.last_report["batch_count"] == 2

residuals = [torch.zeros((4, 3, *lat), dtype=dtype, device=device)
             for _ in range(2)]
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=residuals,
    local_fermion_in_list_in_SCxyzt=new_outputs[:2],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=2, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
solver.end()
for residual, image, source in zip(residuals, new_outputs[:2], new_inputs[:2]):
    assert image is not source
    relative = math.sqrt(
        pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - source)
        / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(source))
    assert relative < 1e-4, relative
```

原生 KUPL/CUDA 以及真实多重网格 MRHS 使用 [`guide/mrhs.py`](guide/mrhs.py)：
其上下文构建函数只构造一次原生 runtime、Clover 资产以及可选的 level-2 层级；
`solve` 回调对每个源执行原生 Krylov 或 MG 求解；`apply` 回调重算每个完整
格点残差。批量解原子写入 HDF5 `data`，形状 `[B, 4, 3, X, Y, Z, T]`。传
`--compare-sequential` 可额外计时 `B` 次独立 setup 以比较 setup 摊销收益。
