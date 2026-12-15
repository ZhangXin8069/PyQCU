# 快速开始

本页直接给出 PyQCU 生产 API 的 Python 调用实例；不需要命令行测试模式，
把代码复制到驱动脚本中即可调用与生产求解器相同的函数。

## 安装

```bash
pip install pyqcu
python -m pyqcu --json     # 后端可用性与库路径
```

KUPL/CUDA 显示 `SKIP` 表示可选原生库未安装；真实求解中的 `FAIL` 表示独立
重算残差未通过判据。

## Torch Clover 直接求解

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
    b=b, matvec=operator.matvec, tol=1e-5, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(tools.norm(operator.matvec(x) - b) / tools.norm(b))
assert residual < 1e-4, residual
print(f"Torch BiCGStab residual = {residual:.3e}")
```

残差必须用返回解独立重算，不能把求解器递推残差作为验收数字。

## 原生 KUPL / CUDA 直接求解

三端原生后端同一个调用形状：创建一个 `QcuRuntime`，用
`runtime.make_clover` 准备奇偶场和 Clover 项，再通过 `Krylov` 直接调用算子。
完整可运行 helper 见 [`guide/production.py`](guide/production.py) 的
`solve_native`，调用点为：

```python
from guide.production import solve_native

x, iterations, residual = solve_native(
    "kupl", U, b, atol=1e-8)              # CPU KUPL
# x, iterations, residual = solve_native("cuda", U.to("cuda:0"), b.to("cuda:0"))
# x, iterations, residual = solve_native("kupl", U, b, atol=1e-8, mixed=True)
```

`mixed=True` 启用真正的混合精度 Clover BiCGStab（c64 Krylov 递推 + c128
解/可靠残差），走独立求解器，不是 multigrid。

## 混合精度 BiCGStab 直接调用

```python
from pyqcu.solver import mixed_bistabcg

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=(1, 1, 1, -1), verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-8, max_iter=2000, chunk=70)
assert report["converged"]
```

## 下一步

* {doc}`usage` — Torch、原生 KUPL/CUDA、HDF5 I/O 与 MRHS 的直接调用。
* {doc}`solvers` — 求解器选择器、容差与原生整次求解。
* {doc}`mixed_precision` — 独立混合精度 BiCGStab 与两段式精化。
* {doc}`true_mg` — 真正多级层级（level >= 2）。
* {doc}`install` — 原生库构建与环境变量。
