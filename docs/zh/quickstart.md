# 快速开始

本页在三个执行层级上各跑通一个小规模求解。每个 Python 代码块都上下文完整：
可直接复制到文件或交互式解释器运行。

## 安装

```bash
pip install pyqcu
python -m pyqcu --json     # package location and backend availability
```

KUPL 或 CUDA 显示 `SKIP` 表示该可选原生库未构建（或没有可见设备）；真实
求解中的 `FAIL` 表示独立重算残差未过验收门。原生库构建见 {doc}`install`。

## 第一个求解：Torch Clover BiCGStab

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-5, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4, residual
print(f"Torch BiCGStab residual = {residual:.3e}")
```

残差由返回解独立重算，绝不使用求解器递推残差作为验收数字。

## 统一求解器调用

同一个 `Krylov` 选择器驱动 Torch 与原生后端。Torch 使用
`TorchLinearOperator`；原生 KUPL/CUDA 构造 `QcuRuntime`、奇偶 Clover 场以及
`KuplLinearOperator` / `CudaLinearOperator`。下面完整 KUPL 代码块就是生产
调用模式（CUDA/DCU 把 `backend="cuda"`、`device="cuda:0"` 改为
`CudaLinearOperator` 与 `pyqcu.cuda.qcu`）：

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

`cuda-qcu` / `kupl-qcu` 的完整生产驱动（含 stout 涂抹、真实 level-2 Legacy
多重网格、MRHS、多 rank MPI）是 [`guide/production.py`](guide/production.py)
与 [`guide/mrhs.py`](guide/mrhs.py)；完整命令见 {doc}`production`。

## 文件读写与格式转换

PyQCU HDF5 数据集时空维永远在后四轴：规范场 `[3,3,4,X,Y,Z,T]`、费米子
`[4,3,X,Y,Z,T]`。LIME/QDP 的 `.lime`、`.npy`、`.npz` 文件通过 `pyqcu.tools`
转换，不依赖任何后端：

```python
import tempfile
from pathlib import Path

import numpy as np
from pyqcu import tools

lat = (4, 4, 4, 8)
rng = np.random.default_rng(11)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    tools.write_gauge(directory / "gauge.h5", gauge)
    tools.write_gauge(directory / "gauge.lime", gauge)
    tools.write_fermion(directory / "source.h5", source)
    tools.write_fermion(directory / "source_qdp.npy", source, layout="qdp")
    gauge_h5, _ = tools.read_gauge(directory / "gauge.h5")
    gauge_lime, meta = tools.read_gauge(directory / "gauge.lime")
    source_qdp, _ = tools.read_fermion(
        directory / "source_qdp.npy", layout="qdp")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert tuple(meta["lattice_xyzt"]) == lat
    assert np.array_equal(source_qdp, source)
```

更多格式、奇偶布局与转换 CLI 见 {doc}`conversion`；完整生产读写步骤见
{doc}`production`。

## 多 rank 运行

一个 Python 进程对应一个 MPI rank。4 个 rank 在 `24 x 24 x 24 x 64` 全局
格点上使用 `--grid 2 2 1 1`（局部格点 `12 x 12 x 24 x 64`）：

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge_24x24x24x64.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

CUDA/DCU 每个 rank 拥有一张卡并传 `--device cuda:$SLURM_LOCALID`；rank 局部
块分发/收集模式与 MPI-IO 辅助函数见 {doc}`production` 与 {doc}`usage`。

## 下一步

* {doc}`production` —— cuda-qcu / kupl-qcu、真实多重网格、MRHS、文件读写
  与多 rank 的完整生产程序。
* {doc}`usage` —— 统一求解器 API、rank 局部块与 I/O 参考。
* {doc}`solvers` —— 求解器选择、控制对象与容差。
* {doc}`conversion` —— 规范场/源/本征矢格式转换。
* {doc}`mixed_precision` —— 独立混合精度 BiCGStab 与两阶段精化。
* {doc}`true_mg` —— 真实 Legacy 多重网格层级（level >= 2）。
* {doc}`install` —— 原生库构建与环境变量。
