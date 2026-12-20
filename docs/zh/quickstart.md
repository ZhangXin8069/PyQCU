# 快速开始

本页在三个执行层级上各跑通一个小规模生产求解。每个 Python 代码块都上下文完整，
并且使用公开的根快捷类/函数；可直接复制到文件或交互式解释器运行。

## 安装

```bash
pip install pyqcu
python -m pyqcu --json     # package location and backend availability
```

KUPL 或 CUDA 显示 `SKIP` 表示该可选原生库未构建（或没有可见设备）；真实
求解中的 `FAIL` 表示独立重算残差未过验收门。原生库构建见 {doc}`install`。

## 第一个生产求解：`pyqcu.mrhs`

`pyqcu.mrhs` 是顶层四段式生产求解门面（`give -> init -> run -> end`）。
下面的代码块同时使用根 `pyqcu.matvec` 算子与根范数辅助函数独立重算残差：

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
    levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2),
    min_size=2, t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()

residual = torch.zeros_like(b)
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
operator.init()
operator.run()
operator.end()
difference = residual - b
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(difference)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert relative < 1e-4, relative
print(f"root mrhs + matvec residual = {relative:.3e}")
```

残差由返回解独立重算，绝不使用求解器递推残差作为验收数字。

五个根门面遵循统一生命周期——`give(...)`、`init()`、`run()`、`end()`——
并按引用持有可变的输入/输出列表：

| 根快捷入口 | 生产用途 |
|---|---|
| `pyqcu.mrhs` / `pyqcu.dirac_mrhs` | 共享 setup 的多右端项 Legacy 多重网格求解 |
| `pyqcu.matvec` / `pyqcu.dirac_matvec` | 完整 Wilson-Clover dslash，`torch`/`kupl`/`cuda` |
| `pyqcu.laplace_matvec` | 三维规范协变 Laplacian，三端可选 |
| `pyqcu.laplace_eigen` | 多 batch 三维 Laplacian 本征对，三端可选 |
| `pyqcu.stout_smear` | 多规范场列表 stout 涂抹，三端可选 |

## 三端 dslash 与 `pyqcu.matvec`

同一个根门面通过 `backend="torch"`、`"kupl"` 或 `"cuda"` 选择 Torch 或原生
KUPL/CUDA 内核；数组必须位于匹配设备。下面的完整代码块在 Torch 上运行并校验输出：

```python
import math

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
    mass=0.05, csw=1.160920226, t_boundary=-1,
)
facade.init()
facade.run()
facade.end()
image = out[0]
assert tuple(image.shape) == tuple(b.shape)
assert bool(torch.isfinite(image).all())
assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(image) > 0.0
print("pyqcu.matvec backend=", facade.last_report["backend"])
```

`backend="kupl"` 使用 CPU 张量；`backend="cuda"` 按 MPI rank 各用一张 CUDA/DCU
设备（例如 `device=torch.device("cuda", int(os.environ["SLURM_LOCALID"]))`）。
相同模式驱动 `pyqcu.laplace_matvec`、`pyqcu.laplace_eigen` 与 `pyqcu.stout_smear`。

## 文件读写与根生产辅助函数

PyQCU HDF5 数据集时空维永远在后四轴：规范场 `[3,3,4,X,Y,Z,T]`、费米子
`[4,3,X,Y,Z,T]`。87 个根生产辅助函数覆盖 LIME/QDP/HDF5/NPY 读写、布局互转、
奇偶压缩、源构造、规范场切片、本征列表、perambulator 与 propagator，不依赖后端：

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

更多格式与布局互转见 {doc}`conversion`；完整读写步骤与辅助函数索引见
{doc}`production`。

## 多 rank 运行

一个 Python 进程对应一个 MPI rank、一张设备。根辅助函数可直接从全局规范场/
费米子布局切出 rank 局部块并收集；用 `mpirun -np 4` 运行同一程序时网格为
`2 2 1 1`：

```python
import numpy as np
from mpi4py import MPI
import pyqcu

comm = MPI.COMM_WORLD
size = comm.Get_size()
lat = (4, 4, 4, 8)
grid = (2, 2, 1, 1) if size == 4 else (1, 1, 1, 1)
rng = np.random.default_rng(23)
whole = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
local = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
    whole, whole_lat_size=lat, grid_size=grid, comm=comm)
local_shape = tuple(lat[axis] // grid[axis] for axis in range(4))
assert tuple(local.shape) == (3, 3, 4, *local_shape)
gathered = pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
    local, whole_lat_size=lat, grid_size=grid, comm=comm, root=0)
if comm.Get_rank() == 0:
    assert np.array_equal(gathered, whole)
coordinate = pyqcu.get_rank_coord_in_xyzt_from_rank(
    comm.Get_rank(), grid)
assert pyqcu.get_rank_from_grid_coord_in_xyzt(coordinate, grid) == comm.Get_rank()
```

4 个 rank 在 `24 x 24 x 24 x 64` 全局格点上使用 `--grid 2 2 1 1`
（局部格点 `12 x 12 x 24 x 64`）：

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge_24x24x24x64.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

CUDA/DCU 每个 rank 拥有一张卡并传 `--device cuda:$SLURM_LOCALID`；rank 局部
块分发/收集模式与 MPI-IO 辅助函数见 {doc}`production` 与 {doc}`usage`。

## 下一步

* {doc}`production` —— 完整生产程序、根辅助函数索引、真实多重网格与 MRHS。
* {doc}`usage` —— 根门面参考、布局转换与 I/O。
* {doc}`solvers` —— 求解器选择、控制对象与容差。
* {doc}`conversion` —— 规范场/源/本征矢格式转换。
* {doc}`mixed_precision` —— 混合精度配方。
* {doc}`true_mg` —— 真实 Legacy 多重网格层级（level >= 2）。
* {doc}`install` —— 原生库构建与环境变量。
