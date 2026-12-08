# 求解器

PyQCU 有三层求解入口，按任务选最小的一层：

| 任务 | 入口 | 实际运行 |
|---|---|---|
| 原型 / 小系统 | `pyqcu.torch.solver.bistabcg` | Python 迭代，显式 `matvec` |
| Torch 生产 Clover | `pyqcu.solver.Multigrid(backend="torch", variant="legacy", ...)` | Legacy 层级 + V-cycle 预条件 |
| 原生 whole solve | `pyqcu.solver.Krylov` + `CudaLinearOperator` / `KuplLinearOperator` | 一次 C++ BiCGStab 调用 |
| 原生多重网格 | `pyqcu.solver.Multigrid(backend="cuda"/"kupl", ...)` | 围绕预构建层级的生命周期 |
| 最低本征对 | `pyqcu.torch.solver.laplacian_eigenpairs` | 3D Laplacian Lanczos |

Legacy 多重网格是生产层级。qcu-mg 的生产外层求解器是 FGMRES；本指南不接受
已弃用的外层模式。独立的原生 BiCGStab whole solve 是另一条受支持的路径。

## Torch 迭代求解

`bistabcg` 是 Wilson/Clover 的通用非 Hermitian 选择，接受 `matvec` 可调用
对象与右端：

```python
import torch
from pyqcu import lattice
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
kappa = torch.tensor([0.125])
clover = dslash.make_clover(U=U, kappa=kappa)
operator = dslash.operator(U=U, clover_term=clover, kappa=kappa, verbose=False)

b = torch.randn((4, 3, *lat), dtype=torch.complex64)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
relative = float(torch.linalg.vector_norm(operator.matvec(x) - b)
                 / torch.linalg.vector_norm(b))
assert relative < 1e-5
```

`bistabcg` 签名：

```text
bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None,
         if_rtol=False, verbose=True, history=None)
```

求解器返回解向量；要报告的是**独立重算**的 `||D x - b|| / ||b||`。传入一个
列表作为 `history` 可记录残差历史。

## Torch Legacy 多重网格

```python
import torch
from pyqcu import lattice
from pyqcu.solver import Multigrid
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
phase = (1, 1, 1, -1)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
kappa = torch.tensor([0.125], dtype=torch.float64)
clover = dslash.make_clover(U=U, kappa=kappa)
src = torch.randn((4, 3, *lat), dtype=torch.complex128)

with Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[torch.complex128] * 2,
    device_list=[torch.device("cpu")] * 2,
    U=U, clover_term=clover, kappa=kappa,
    max_level=2, min_size=2, mg_grid_size=[2, 2, 2, 2],
    dof_list=[12, 4], tol=1e-6, max_iter=500, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)
    report = mg.implementation.last_solve_report

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
relative = float(torch.linalg.vector_norm(operator.matvec(x) - src)
                 / torch.linalg.vector_norm(src))
print(f"iterations={report.get('iterations')} residual={relative:.3e}")
assert relative < 1e-4
```

构造参数分组：

| 分组 | 参数 | 含义 |
|---|---|---|
| 几何 | `max_level`、`min_size`、`mg_grid_size`、`dof_list` | 粗化深度、最小局部维度、块大小、零矢量个数 |
| 求解 | `tol`、`max_iter`、`num_restart`、`coarse_tol`、`coarse_max_iter` | 外层容差与粗层预算 |
| 放置 | `dtype_list`、`device_list`、`process_grid` | 逐层 dtype/设备与 MPI 网格 |
| 资产 | `coarse_assets`、`clover_ee_inv`、`clover_oo_inv` | 复用 33-stencil cache 或相同 Clover 逆 |
| 行为 | `support_parity`、`deflate`、`seed`、`verbose` | 奇偶布局、确定性、日志 |

`Multigrid.solve_result()` 是兼容封装；Torch Legacy 的权威数字是
`mg.implementation.last_solve_report` 与独立重算残差。

## 原生 whole solve

原生路径是一次 C++ 求解调用，Python 侧只构建奇偶算符并检查返回证据：

```python
# docs-skip: requires a native KUPL/CUDA library and prepared parity fields
from pyqcu import tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime
from pyqcu.kupl import qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov

runtime = QcuRuntime.from_lattice(
    local_lattice, mass=0.17, atol=1e-7, max_iter=200,
    device="cpu", plan=1, grid=grid, qcu_module=qcu)
gauge = tools.oooxyzt2poooxyzt(full_gauge).contiguous()
source = tools.oooxyzt2poooxyzt(full_source).contiguous()
operator = KuplLinearOperator(runtime=runtime, gauge=gauge, parity=1)
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-6, max_iter=200),
).solve_result(source)
```

该紧凑求解的 `result.residual_scope` 是 `SCHUR`。发布物理结果前，用
`tools.poooxyzt2oooxyzt` 展开解并重算全场残差。{doc}`usage` 的完整程序
就是这样做的。

## 本征值

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
```

`spectrum` 接受 `lowest`/`highest`（以及 QUDA 别名 `SM`/`LM`）；`LI`/`SI`
因 3D Laplacian 谱为实数而被拒绝。

## 容差选择

* 求解器容差是递推范数；独立重算的真残差通常是它的小倍数。
* complex64 的可表示地板约为 `max(atol, 2048*eps32)`。在 complex64 中请求
  `1e-10` 会停在地板，而不是 `1e-10`。
* complex128 生产求解用 `1e-8`–`1e-10`。
* 报告时要同时写最终精度、算符、源与残差 scope；`SCHUR` 残差与全场残差
  不是同一个数。
