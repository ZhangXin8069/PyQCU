# 求解器

PyQCU 有三层求解器接口；直接调用与任务匹配的最小一层即可：

| 任务 | 直接调用 | 实际运行 |
|---|---|---|
| 原型 / 小系统 | `pyqcu.torch.solver.bistabcg(b, operator.matvec, ...)` | Python BiCGStab 迭代 |
| 混合精度 Clover BiCGStab | Torch：`pyqcu.solver.mixed_bistabcg(b, build_operator, ...)`；原生：`KUPL_CLOVER_MIXED=1` / `PYQCU_CLOVER_BISTABCG_MIXED=1` + `applyCloverBistabCgQcu` | 独立 G40 Clover BiCGStab，与 multigrid 无关 |
| Torch 生产 Clover | `pyqcu.solver.Multigrid(variant="legacy", backend="torch", ...)` | Legacy 层级 + V-cycle 预条件 |
| 原生整次求解 | `pyqcu.solver.Krylov(backend="kupl"/"cuda", method="bicgstab", operator=..., control=...)` | 一次原生 C++ Clover BiCGStab 调用 |
| 原生 multigrid | `Multigrid(variant="legacy", backend="cuda"/"kupl", ...)` | 已完成层级上的生命周期封装 |
| 最低本征值 | `pyqcu.torch.solver.laplacian_eigenpairs(...)` | 3D Laplacian Lanczos |

Legacy multigrid 是生产层级（level >= 2）。独立的原生 Clover BiCGStab
（`applyCloverBistabCgQcu`）是另一个求解器，不得与 Legacy-MG 混合层级
（`LatticeCloverMultigrid::run_mixed()`，I31 更正）混淆。

## Torch BiCGStab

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
relative = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert relative < 1e-5, relative
```

`bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False,
verbose=True, history=None)` 返回解。报告数字必须是用最终精度算子独立重算的
`||D x - b|| / ||b||`；`history` 列表记录递推残差历史。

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

这是真正的独立 Clover BiCGStab 混合求解器（c64 sloppy 递推 + c128
解/可靠残差）。KUPL/CUDA 上同一求解器用 `KUPL_CLOVER_MIXED=1` /
`PYQCU_CLOVER_BISTABCG_MIXED=1` 开启并以 `Krylov` 直接调用（见下）；两套
原生实现都支持多 rank MPI。

## Torch Legacy multigrid（level >= 2）

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = 1.0 / (2.0 * 0.05 + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=1.160920226)
src = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex128] * 2,
    device_list=[device] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=500, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
relative = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert relative < 1e-4, relative
```

构造参数分组：几何（`max_level`、`min_size`、`mg_grid_size`、`dof_list`）、
求解器（`tol`、`max_iter`、`num_restart`、`coarse_tol`、
`coarse_max_iter`）、放置（`dtype_list`、`device_list`、`process_grid`）、
资产（`coarse_assets`、`clover_ee_inv`、`clover_oo_inv`）与行为
（`support_parity`、`deflate`、`seed`、`verbose`）。

## 原生整次求解（KUPL / CUDA 直接调用）

```python
# docs-skip: requires a native KUPL/CUDA library (and DCU for backend="cuda")
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.cuda.linear_operator import CudaLinearOperator
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov

lat = (4, 4, 4, 8)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
device = torch.device("cpu")                   # "cuda:0" for backend="cuda"
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=1e-8, dtype=U.dtype,
    device=device, plan=1, max_iter=2000, qcu_module=kupl_qcu)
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

CUDA 后端改 `from pyqcu.cuda import qcu` 与 `CudaLinearOperator`，并使用
`device=torch.device("cuda:0")`（一个进程一张卡/一个 rank，多 rank 用 MPI）。
这个 compact 求解的 `result.residual_scope` 是 `SCHUR`；发布前用
`tools.poooxyzt2oooxyzt` 展开并重算整格真残差。独立混合精度 Clover BiCGStab
在调用 `Krylov` 前设 `KUPL_CLOVER_MIXED=1`（KUPL）或
`PYQCU_CLOVER_BISTABCG_MIXED=1`（CUDA）；不得用 `run_mixed()`（Legacy-MG）
冒充该求解器。

## 本征值

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
```

`spectrum` 接受 `lowest`/`highest`（以及 QUDA 别名 `SM`/`LM`）；3D Laplacian
谱为实数，`LI`/`SI` 被拒绝。

## 容差选择

* 递推容差不是报告答案：始终报告独立重算的真残差。
* complex64 的可表示地板约为 `max(atol, 2048*eps32)`；要求 `1e-10` 只会停在
  地板。
* complex128 生产用 `1e-8`–`1e-10`。
* 必须同时写明最终精度、算子、源与残差范围；`SCHUR` 残差与整格残差不是同一个
  数字。
