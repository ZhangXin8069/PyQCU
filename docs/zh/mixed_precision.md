# 混合精度

PyQCU 有三种相互独立的混合精度路线，测量报告必须写明使用的是哪一种。

## 1. 独立混合精度 Clover BiCGStab（G40）

这是 **Clover BiCGStab** 求解器，独立于 multigrid：Krylov 向量与递推在
complex64 的 sloppy 镜像算子上迭代，解与周期真残差保持 complex128；每个
reliable-update 间隔用 c128 重算真残差并从其重启 c64 递推。三端（CUDA、
Torch、KUPL）都有同一个独立求解器。

### Torch 直接调用

```python
import pyqcu.cann as torch
from pyqcu import tools
from pyqcu.solver import mixed_bistabcg
from pyqcu.torch import dslash

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=(1, 1, 1, -1), verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-8, max_iter=2000, chunk=70)
assert report["converged"]
```

### 原生 KUPL / CUDA 直接调用

原生后端运行同一个独立 `applyCloverBistabCgQcu`；开关在求解时读取：

```python
import os
from pyqcu.api import BiCGStabControl
from pyqcu.solver import Krylov

# operator 由 QcuRuntime 与 parity gauge/Clover 场构造
# （见 guide/production.py: solve_native）
os.environ["KUPL_CLOVER_MIXED"] = "1"              # KUPL
# os.environ["PYQCU_CLOVER_BISTABCG_MIXED"] = "1"  # CUDA / DCU
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-8, max_iter=2000)).solve_result(rhs)
```

该独立 G40 求解器在两套原生库都支持多 rank MPI。CUDA 驱动开关为
`benchmark_qcu_lime_mpi.py --mixed-precision`；KUPL 为
`benchmark_kupl_lime_mpi.py --mixed-precision`（`KUPL_CLOVER_MIXED_DELTA`
控制 reliable-update 阈值，默认 0.1）。解用 `tools.poooxyzt2oooxyzt` 展开，
残差必须用最终精度算子独立重算。

实测：KUPL L24 c128 31.795 s vs 42.080 s（1.32×，31 vs 31 迭代）；CUDA
L24 c128 1.34×（原生迭代数 914→1094 上升，不得宣称迭代不劣化）；AC9R CUDA
4-rank L8×16 c128 full 25 it / 1.979e-9 vs mixed 32 c64 it / 1.588e-9，解差
6.795e-9（PASS，作业 75876799）。小格点上 c64 镜像建立开销占主导
（8³×16 CUDA 混合更慢），性能结论以 L24 为准，小格点只作正确性门。

### 不要与 Legacy-MG 混合层级混淆（I31 更正）

`LatticeCloverMultigrid::run_mixed()` / `mg_mixed_hierarchy` 是
**Legacy-MG 混合层级求解器**（c128 fine + c64 coarse/fine64，BiCGStab 外层），
不是 Clover BiCGStab。历史配置名 `bicg_c128_mixed_mg` 是严重测试 bug（I31），
绝不能当作混合精度 BiCGStab 标注或比较。

## 2. 两段式精化

先完成一次 complex64 求解，把解升为 complex128，再以它为初值做 c128 修正。
c64 阶段只是预条件；最终 c128 求解及独立重算残差才是权威结果。阶段容差最优
区间 `1e-3`–`1e-4`。

## 3. 逐层混合层级（multigrid）

这是 **multigrid** 选项而非 BiCGStab：c128 外层求解 + c64 粗层（QUDA
`cuda_prec`/`sloppy` 组合）。KUPL 支持两级 c128-fine/c64-coarse Legacy 层级；
Torch 提供 `LegacyCyclePreconditioner` 与 `MixedPrecisionVCycle`。外层算符与
所有报告残差保持 c128。

## 验收

* 最终残差始终是用最终精度算子重算的 `||D x - b|| / ||b||`。
* c64 结果不得与 c128 迭代数比较。
* 写明路线（独立混合 BiCGStab / 两段式 / 逐层 MG）、外层与粗细精度、
  层级深度（若有）以及墙钟采样策略；单样本不算加速。
