# 快速开始

本页是从 `pip install` 到一次可验证的 Clover 求解的最短路径。每个代码块
都是完整程序：复制到文件里运行，并检查打印出的残差。更大的生产用法见
{doc}`usage`。

## 1. 安装与自检

```bash
pip install pyqcu
pyqcu --selftest        # Torch always runs; missing KUPL/CUDA shows SKIP
```

`pyqcu --selftest` 会在每个可用后端上解一个小系统，`--json` 输出机器可读
报告。KUPL 或 CUDA 的 `SKIP` 只表示可选原生后端未构建，不是安装失败。

## 2. 生成规范场

PyQCU 张量把四个时空轴放在最后：

```python
import torch
from pyqcu import lattice

lattice_shape = (8, 8, 8, 8)
U = torch.zeros((3, 3, 4, *lattice_shape), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
assert lattice.check_su3(U, tol=1e-3)
```

规范场 `[3, 3, 4, X, Y, Z, T]`；费米子 `[4, 3, X, Y, Z, T]`；
Clover 项 `[4, 3, 4, 3, X, Y, Z, T]`。

## 3. 构建 Clover 算子

`kappa = 1 / (2 * mass + 8)`，与 Clover 系数 `csw` 相互独立。complex128
场请把 `kappa` 传成 Python float（或 float64 张量）；默认的
`torch.Tensor([...])` 是 float32，会把 Clover 系数舍入。

```python
from pyqcu.torch import dslash

kappa = torch.tensor([0.125])
clover = dslash.make_clover(U=U, kappa=kappa, csw=1.0, verbose=False)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, u_0=torch.tensor([1.0]),
    support_parity=False, verbose=False)
```

`operator.matvec(x)` 作用完整 Wilson+Clover 算子
`D = I + T_clover - (kappa/u_0) * hopping`。

## 4. 求解并复核真残差

```python
from pyqcu.torch import solver

b = torch.randn((4, 3, *lattice_shape), dtype=torch.complex64)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-5, max_iter=300,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)

residual = torch.linalg.vector_norm(operator.matvec(x) - b) \
    / torch.linalg.vector_norm(b)
print(f"true residual = {float(residual):.3e}")
assert residual < 1e-3
```

求解器返回解；**独立重算**的 `||D x - b|| / ||b||` 才是应报告的数。不要把
求解器内部的递推残差当成最终结果。

## 5. 下一步

* {doc}`usage` — 生产用法：多重网格、KUPL/CUDA 原生求解、多右端项、混合
  精度、涂抹与 HDF5。
* {doc}`solvers` — 求解器选择与精确调用签名。
* {doc}`install` — 原生后端构建与环境变量。
* {doc}`troubleshooting` — 安装与求解器故障。
