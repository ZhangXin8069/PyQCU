# 真正的 multigrid（level >= 2）

只有 level-1 的“MG”调用只是细层 Krylov 求解器，没有粗空间，不是 multigrid
实例。真正的 multigrid 必须构造至少两层的层级，并通过公共 API 直接调用。

## Torch：两级 Legacy 层级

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
    dof_list=[12, 4], tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase, verbose=False,
) as mg:
    x = mg.solve(src)

operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, boundary_phase=phase, verbose=False)
residual = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert residual < 1e-4, residual
```

## KUPL / CUDA：原生 level-2 层级

原生 Legacy-MG 入口是 `LegacyMultigrid`，其 `params`、`argv`、`set_ptrs`、
奇偶 gauge 与 Clover 场由与 {doc}`usage` 直接原生求解相同的 `QcuRuntime`
准备；生产 cache loader 把 33 点粗层 stencil 指针写入 `set_ptrs`。之后直接
调用为：

```python
# docs-skip: requires native KUPL/CUDA library, prepared runtime and coarse slots
from pyqcu.kupl.multigrid import LegacyMultigrid   # or pyqcu.cuda.multigrid
from pyqcu.kupl import qcu as kupl_qcu             # or pyqcu.cuda.qcu

# runtime, gauge, clover_* and coarse stencil slots prepared as in usage.md
mg = LegacyMultigrid(
    runtime.params, runtime.argv, runtime.set_ptrs,
    gauge, clover_even, clover_odd, clover_even_inv, clover_odd_inv,
    cache_layout="full-site-wilson-clover-33-stencil")
mg.setup()
solution = mg.solve(fermion)
mg.close()
```

`LegacyMultigrid` 校验 outer-mode 字（`FGMRES`、`MR`、`Chebyshev`、
`CA-GCR`、W/F/K、`BiCGStabL`）与 cache layout；粗层 stencil 指针必须在层级
生命周期内保持存活。生产脚本使用同一对象与生命周期
（`setup() -> solve() -> close()`），cache identity 校验 lattice、dtype、
mass、csw、dof、`mg_grid`、seed、stout 与 boundary phase。

AC9R 原生 level-2 验证行（8³×16，c128，单 DCU，cache identity 校验）独立
残差 3.16e-8 PASS。level-1 调用没有粗算子，不得标注为 multigrid。
