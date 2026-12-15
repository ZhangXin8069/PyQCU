# 生产用法

本页给出 PyQCU 生产驱动的直接 Python 调用方式；不需要命令行参数层，直接
import 下面的求解器对象并在自己的程序中调用。[`guide/production.py`](guide/production.py)
（`solve_torch` / `solve_native`）与 [`guide/mrhs.py`](guide/mrhs.py)
（`solve_shared`）是同样调用的可运行集合。

## 1. Torch Clover 直接求解

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
b = torch.randn((4, 3, *lat), dtype=torch.complex64, device=device)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4, residual
```

多 rank Torch 与 multigrid 使用同一套 operator 对象配合 `process_grid` 和
`pyqcu.solver.Multigrid`；求解层与后端无关。

## 2. 原生 KUPL / CUDA Clover BiCGStab

原生生产代码创建一个 `QcuRuntime` 和一个线性算子适配器，然后直接调用
`Krylov`：

```python
# docs-skip: requires native KUPL/CUDA library (and DCU for CUDA)
import pyqcu.cann as torch
from pyqcu import tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")                    # "cuda:0" for CUDA/DCU
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=1e-8, dtype=U.dtype, device=device,
    plan=1, max_iter=2000, qcu_module=kupl_qcu)
runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
    tools.encode_boundary_phase(phase))
compact = define.lat_shape(runtime.params)
gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=U.dtype, device=device)
gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()))
rhs = torch.zeros((2, 4, 3, *compact), dtype=U.dtype, device=device)
rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()))
runtime.configure(plan=define._SET_PLAN2_)
ce, cei = runtime.make_clover(gauge, with_inverse=True, parity=0)
co, coi = runtime.make_clover(gauge, with_inverse=True, parity=1)
operator = KuplLinearOperator(
    runtime=runtime, gauge=gauge, parity=1, clover=(ce, co, cei, coi))
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-8, max_iter=2000)).solve_result(rhs)
x = tools.poooxyzt2oooxyzt(result.x.contiguous())
assert result.converged
```

CUDA 后端改用 `CudaLinearOperator` 和 `device=torch.device("cuda:0")`
（一个进程一张卡/一个 rank，多卡用 MPI）。compact 求解的
`result.residual_scope` 为 `SCHUR`；发布物理结果前用 `tools.poooxyzt2oooxyzt`
展开并重算整格真残差。独立混合精度 Clover BiCGStab 在调用 `Krylov` 前设
`KUPL_CLOVER_MIXED=1` 或 `PYQCU_CLOVER_BISTABCG_MIXED=1`（支持多 rank；
不是 Legacy-MG `run_mixed()`）。

## 3. 数据与输入输出

规范 HDF5 排布（时空维永远在最后四轴）：

| 对象 | 形状 | dtype |
|---|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` | complex64/128 |
| 源 | `[4, 3, X, Y, Z, T]` | complex64/128 |
| 解 | `[4, 3, X, Y, Z, T]` | 与求解精度一致 |

直接用 `pyqcu.tools` 读写：

```python
# docs-skip: reads external gauge/source files supplied by the user
from pyqcu import tools

gauge, meta = tools.read_gauge("conf.h5")
source, source_meta = tools.read_fermion("source.h5")
tools.write_fermion("solution.h5", x)
```

`tools.read_gauge`/`read_fermion` 按 `layout=` 接受规范 HDF5 或 QDP/LIME
排布。原生奇偶算符使用 `tools.oooxyzt2poooxyzt` /
`tools.poooxyzt2oooxyzt` 转换，边界相位字用 `tools.encode_boundary_phase`。

验收残差必须由最终精度算子重算：

```python
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4
```

## 4. 多右端项（MRHS）

算子/setup 只构造一次，逐源直接求解：

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import MRHSControl
from pyqcu.solver import bistabcg, solve_mrhs_shared
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
batch = torch.randn((2, 4, 3, *lat), dtype=torch.complex64, device=device)
result = solve_mrhs_shared(
    backend="torch", setup=lambda: operator,
    solve=lambda op, rhs: bistabcg(
        b=rhs, matvec=op.matvec, tol=1e-5, max_iter=2000,
        x0=torch.zeros_like(rhs), if_rtol=True, verbose=False),
    apply=lambda op, field: op.matvec(field),
    b_batch=batch,
    control=MRHSControl(rtol=1e-5, max_iter=2000,
                        block_size=int(batch.shape[0])),
    norm=lambda field: float(tools.norm(field)))
assert result.converged
solutions = result.x                  # [B, 4, 3, X, Y, Z, T]
```

`pyqcu.solver.solve_mrhs` 是 Torch 批量递推备选；`solve_mrhs_shared` 是
setup 摊销的生产路线，也用于原生层级。每个 RHS 的残差均由 `apply` 独立重算。

## 5. 完整直接调用实例

下面文件不包含任何 CLI 参数解析器：

```{literalinclude} guide/production.py
:language: python
```

```{literalinclude} guide/mrhs.py
:language: python
```
