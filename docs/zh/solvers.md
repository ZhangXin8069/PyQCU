# 求解器

PyQCU 在三个执行层上使用同一个公共求解器控制面。生产代码应调用统一选择器；
底层便捷函数仍可用于小脚本。

| 任务 | 统一公共调用 | 运行内容 |
|---|---|---|
| 独立 Clover BiCGStab / CG | `pyqcu.solver.Krylov(backend="torch"|"kupl"|"cuda", method="bicgstab"|"cg", operator=..., control=...).solve_result(rhs)` | Torch Python 迭代或一次原生 C++ 整体求解 |
| 真实 Legacy 多重网格（level >= 2） | `pyqcu.solver.Multigrid(variant="legacy", backend="torch"|"kupl"|"cuda", ...)` | 围绕 Legacy V-cycle 预条件的层级 setup/solve/close |
| 多右端项 | `pyqcu.solver.solve_mrhs_shared(backend=..., setup=..., solve=..., apply=..., b_batch=..., control=...)` | 一次 setup 共享给 `B` 次求解；逐右端项真残差 |
| Torch 混合精度 BiCGStab | `pyqcu.solver.mixed_bistabcg(b, build_operator, ...)` | 独立 G40 Clover BiCGStab：c64 递推 + c128 真残差 |
| 最低本征值 | `pyqcu.torch.solver.laplacian_eigenpairs(...)` | 3D Laplacian Lanczos |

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

## Torch 独立 BiCGStab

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
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
relative = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert relative < 1e-5, relative
```

`bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False,
verbose=True, history=None)` 返回解张量。报告的数字必须是独立重算的
`||D x - b|| / ||b||`；传入 `history` 列表可记录递推残差历史。

## 统一 `Krylov` 选择器（示例为 Torch；原生使用同一调用）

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
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
kappa = 1.0 / (2.0 * 0.1 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa),
    boundary_phase=(1, 1, 1, -1), verbose=False)
result = Krylov(
    backend="torch", method="bicgstab",
    operator=TorchLinearOperator(operator, mode="full"),
    control=BiCGStabControl(rtol=1e-5, max_iter=500)).solve_result(b)
relative = float(tools.norm(operator.matvec(result.x) - b) / tools.norm(b))
assert result.converged and relative < 1e-4, (result, relative)
```

## Torch 混合精度 BiCGStab（G40）

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import mixed_bistabcg
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=(1, 1, 1, -1), verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-6, max_iter=2000, chunk=70)
high = build_operator(torch.complex128)
relative = float(tools.norm(high.matvec(x) - b) / tools.norm(b))
assert report["converged"] and relative < 1e-5, (report, relative)
```

这是真正的独立 Clover BiCGStab 混合求解器（c64 粗递推 + c128 解与可靠真残差）。
KUPL/CUDA 上的同一求解器通过 `KUPL_CLOVER_MIXED=1` /
`PYQCU_CLOVER_BISTABCG_MIXED=1` 开启，并用 `Krylov` 直接调用（见下）；两个
原生实现都支持多 rank MPI。

## 原生整体求解（KUPL / CUDA 直接调用）

完整原生调用序列是 `QcuRuntime.from_lattice` → `make_clover` →
`KuplLinearOperator` / `CudaLinearOperator` → `Krylov`。下面代码块对 KUPL
完整（CUDA 需替换 `backend`/`device`/适配器/模块）：

```python
# docs-skip: requires a native KUPL/CUDA library (and DCU/GPU for backend="cuda")
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")                   # "cuda:0" for backend="cuda"
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=1e-8, dtype=dtype,
    device=device, plan=1, max_iter=2000, qcu_module=kupl_qcu)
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
    control=BiCGStabControl(rtol=1e-6, max_iter=2000)).solve_result(rhs)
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

CUDA 使用 `from pyqcu.cuda import qcu as qcu_module`、`CudaLinearOperator`、
`device=torch.device("cuda:0")`（一个进程对应一个设备/rank；多 rank 通过 MPI）。
此紧凑求解的 `result.residual_scope` 为 `SCHUR`；发布前用
`tools.poooxyzt2oooxyzt` 还原并用最终精度算符重算完整格点残差。独立混合精度
Clover BiCGStab 在调用 `Krylov` 前设置 `KUPL_CLOVER_MIXED=1`（KUPL）或
`PYQCU_CLOVER_BISTABCG_MIXED=1`（CUDA）；不要为此使用 `run_mixed()`
（Legacy-MG）。

## 真实 Legacy 多重网格（level >= 2）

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
src = torch.randn((4, 3, *lat), dtype=dtype, device=device)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[dtype] * 2,
    device_list=[device] * 2,
    U=U, clover_term=clover, kappa=float(kappa),
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)

operator = dslash.operator(
    U=U, clover_term=clover, kappa=float(kappa), boundary_phase=phase,
    verbose=False)
relative = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert relative < 1e-4, relative
```

构造参数分组：几何（`max_level`、`min_size`、`mg_grid_size`、`dof_list`）、
求解（`tol`、`max_iter`、`num_restart`、`coarse_tol`、`coarse_max_iter`）、
放置（`dtype_list`、`device_list`、`process_grid`）、资产
（`coarse_assets`、`clover_ee_inv`、`clover_oo_inv`）以及行为
（`support_parity`、`deflate`、`seed`、`verbose`）。原生 level-2 Legacy
多重网格构建（KUPL/CUDA）见 {doc}`true_mg` 与
[`guide/native_mg.py`](guide/native_mg.py)；生产驱动见 {doc}`production`。

## 本征值

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
assert info["status"] in ("converged", "not_converged")
```

`spectrum` 接受 `lowest`/`highest`（以及 QUDA 别名 `SM`/`LM`）；3D Laplacian
谱为实数，因此 `LI`/`SI` 被拒绝。

## 容差选择

* 递推容差不是最终答案：始终报告独立重算的真残差。
* complex64 的可表示下限约为 `max(atol, 2048*eps32)`（`2.44e-4`）；生产
  容差使用 complex128（`1e-8` 或更紧）。
* 同时写明最终精度、算符、源、残差范围与层级深度；`SCHUR` 残差与完整格点
  残差是不同数字。
