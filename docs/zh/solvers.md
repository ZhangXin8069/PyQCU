# 求解器

PyQCU 有三层求解器。选择与任务匹配的最小一层：

| 任务 | 入口 | 运行内容 |
|---|---|---|
| 原型/小系统 | `pyqcu.torch.solver.bistabcg` | Python 迭代，显式 `matvec` |
| Torch 生产 Clover | `pyqcu.solver.Multigrid(backend="torch", variant="legacy", ...)` | Legacy 层级 + V-cycle 预条件 |
| 原生整体求解 | `pyqcu.solver.Krylov` + `CudaLinearOperator`/`KuplLinearOperator` | 一次 C++ BiCGStab/CG |
| 原生多重网格 | `pyqcu.solver.Multigrid(backend="cuda"/"kupl", ...)` | 围绕预构建层级生命周期 |
| 最低本征值 | `pyqcu.torch.solver.laplacian_eigen` | 3D Laplacian Lanczos |
| Strict 对照 | `Multigrid(variant="strict", ...)` | 显式 Strict 层级 |

Legacy 是默认与生产目标；Strict 只按名选择，是对照/算法参考路径，不是隐式
回退。

## Torch 迭代求解器

Torch 求解器接收 `matvec` 可调用与右端项。`bistabcg` 是 Wilson/Clover
通用非厄米选择；`cg`/`cacg` 要求厄米正定；`fgmres` 接收预条件器。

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

函数签名（Torch）：

| 函数 | 调用 | 用途 |
|---|---|---|
| `bistabcg` | `(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False, verbose=True, history=None)` | 通用非厄米 |
| `fgmres` | `(b, matvec, tol=1e-6, max_iter=1000, restart=30, precond=None, ...)` | 右预条件灵活 GMRES |
| `cg` / `cacg` | `(b, matvec, tol=..., max_iter=...)` | 厄米正定 |
| `mr` | `(b, matvec, tol=..., omega=1.0, ...)` | 最小残差平滑 |
| `multishift_cg` | `(b, matvec, shifts, ...)` | 一次多质量（HPD） |
| `tr_lanczos` | `(matvec, v0, ncv=32, k=6, tol=1e-8, ...)` | 最低厄米本征对 |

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
assert relative < 1e-4
```

构造参数分组：

| 组 | 参数 | 含义 |
|---|---|---|
| 几何 | `max_level`、`min_size`、`mg_grid_size`、`dof_list` | 粗化深度、最小局域维度、块大小、null 向量数 |
| 求解 | `tol`、`max_iter`、`num_restart`、`coarse_tol`、`coarse_max_iter` | 外层容差与粗层预算 |
| 放置 | `dtype_list`、`device_list`、`process_grid` | 逐层 dtype/device 与 MPI 网格 |
| 资产 | `coarse_assets`、`clover_ee_inv`、`clover_oo_inv` | 复用 33-stencil 缓存或相同 Clover 逆 |
| 行为 | `support_parity`、`adaptive_correction`、`deflate`、`seed`、`verbose` | 奇偶布局、自适应修正、确定性、日志 |

`Multigrid.solve_result()` 是兼容封装；Torch Legacy 的权威数字是
`mg.implementation.last_solve_report` 与独立重算残差。

## Strict 多重网格

Strict 是对照与算法参考的显式替代。按名选择（`variant="strict"` 或
`StrictMultigrid`），并传完整 Strict 配置：`CoarsenConfig(levels>=2)`、
`MRConfig`、`CycleConfig(kind in V/W/F/K)`、`FGMRESControl` 是主要分组。

```python
# docs-skip: requires a complete Strict hierarchy and backend assets
from pyqcu.solver import Multigrid
strict = Multigrid(variant="strict", backend="torch", **strict_options)
```

当前 Strict runtime 要求 spin-2 Wilson/Clover 算子；标准 staggered 或
Kahler-Dirac 细层会被显式拒绝。Legacy 仍是生产默认。

## 原生 CUDA/KUPL 整体求解

原生路径是一次 C++ 求解调用；Python 只构建算子并检查证据。完整 KUPL 示例
见 {doc}`usage`。

```python
# docs-skip: requires a native backend library
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov
result = Krylov(
    backend="kupl", method="bicgstab", operator=kupl_operator,
    control=BiCGStabControl(rtol=1e-6, max_iter=200),
).solve_result(parity_source)
```

原生 Clover 求解的 `result.residual_scope` 是 `SCHUR`；发布物理结果前请重算
全场残差。CUDA/DCU worker 命令见 {doc}`usage` 第 4 节。

## 本征值

```python
from pyqcu.torch.solver import laplacian_eigenpairs

values, vectors, info = laplacian_eigenpairs(
    n_conv=4, spectrum="lowest", lattice=(6, 6, 6),
    backend="reference", max_iter=200, verbose=False)
assert len(values) == 4
assert all(value == value for value in values)
```

`which` 接受 `lowest`/`highest`（及 QUDA 别名 `SM`/`LM`）；`LI`/`SI` 因
3D Laplacian 谱为实而被拒绝。

## 容差选择

* 求解器容差是递推范数；独立重算的真残差通常是它的小倍数。
* complex64 的可表示地板约为 `max(atol, 2048*eps32)`。在 complex64 里请求
  `1e-10` 会在该地板停下，而不是到 `1e-10`。
* complex128 生产求解用 `1e-8`–`1e-10`。
* 报告时同时给出最终精度、算子、源与残差作用域；`SCHUR` 残差与全场残差
  不是同一个数。
