# 混合精度

PyQCU 有三条不同的混合精度路线。任何测量都必须写明使用的路线。

## 1. 独立混合精度 Clover BiCGStab（G40）

这是 **Clover BiCGStab** 求解器，与多重网格无关：Krylov 向量与递推在
complex64 粗算符镜像上运行，解与周期真残差保持 complex128；可靠更新间隔
刷新真残差并重启粗递推。三个后端（CUDA、Torch、KUPL）都有同一独立求解器。

### Torch 直接调用（完整示例）

```python
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.solver import mixed_bistabcg
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
device = torch.device("cpu")
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
mass, csw, phase = 0.1, 1.160920226, (1, 1, 1, -1)
kappa = 1.0 / (2.0 * mass + 8.0)
clover = dslash.make_clover(U=U, kappa=float(kappa), csw=float(csw))
b = torch.randn((4, 3, *lat), dtype=torch.complex128, device=device)

def build_operator(dtype):
    return dslash.operator(
        U=U.to(dtype), clover_term=clover.to(dtype),
        kappa=float(kappa), boundary_phase=phase, verbose=False)

x, report = mixed_bistabcg(
    b, build_operator, low_dtype=torch.complex64,
    high_dtype=torch.complex128, tol=1e-8, max_iter=2000, chunk=70)
assert report["converged"], report
residual = float(tools.norm(build_operator(torch.complex128).matvec(x) - b)
                 / tools.norm(b))
assert residual < 1e-5, residual
```

### 原生 KUPL / CUDA 直接调用（完整示例）

原生后端运行同一个独立 `applyCloverBistabCgQcu` 求解器；开关在求解时读取
（KUPL 为 `KUPL_CLOVER_MIXED=1`，CUDA 为
`PYQCU_CLOVER_BISTABCG_MIXED=1`）。下面代码块对 KUPL 完整；CUDA 按
{doc}`usage` 替换导入/设备/后端：

```python
# docs-skip: requires the native KUPL/CUDA library (and device for cuda)
import os
import pyqcu.cann as torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl
from pyqcu.cuda import QcuRuntime, define
from pyqcu.kupl import qcu as kupl_qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (4, 4, 4, 8)
mass, csw, phase, tol = 0.1, 1.160920226, (1, 1, 1, -1), 1e-8
device = torch.device("cpu")
dtype = torch.complex128
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)

runtime = QcuRuntime.from_lattice(
    lat, mass=mass, csw=csw, atol=tol, dtype=dtype, device=device,
    plan=1, max_iter=2000, qcu_module=kupl_qcu)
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

os.environ["KUPL_CLOVER_MIXED"] = "1"
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=tol, max_iter=2000)).solve_result(rhs)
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

两个原生库都支持该独立 G40 求解器的多 rank MPI。CUDA 驱动开关是
`benchmark_qcu_lime_mpi.py --mixed-precision`；KUPL 是
`benchmark_kupl_lime_mpi.py --mixed-precision`（`KUPL_CLOVER_MIXED_DELTA`
调整可靠更新阈值，默认 0.1）。解用 `tools.poooxyzt2oooxyzt` 还原，并用最终
精度算符重算残差。

实测示例：KUPL L24 c128 31.795 s vs 42.080 s full c128（1.32×，31 vs 31
次迭代）；CUDA L24 c128 1.34×（原生迭代数增加：914 full vs 1094 mixed，不能
声称迭代数一致）；AC9R CUDA 4-rank L8×16 c128 full 25 it / 1.979e-9 vs
mixed 32 c64 it / 1.588e-9，解差 6.795e-9（PASS，作业 75876799）。非常小的
格点上固定 c64 镜像 setup 占主导（8³×16 CUDA mixed 比 full 慢）；性能结论用
L24，小格点只做正确性检查。

### 不要与 Legacy-MG 混合层级混淆（I31 修正）

`LatticeCloverMultigrid::run_mixed()` / `mg_mixed_hierarchy` 是 **Legacy-MG
混合层级求解器**（c128 细层 + c64 粗层/fine64，BiCGStab 外层），不是 Clover
BiCGStab。其历史配置名 `bicg_c128_mixed_mg` 是严重测试缺陷（I31），绝不能
标注或比较为混合精度 BiCGStab。

## 2. 两阶段精化

完整 complex64 求解 → 提升为 complex128 解 → 以其为热启动做 complex128
修正：

1. 在 complex64 下求解 `D x0 = b` 到接近 c64 下限的阶段容差；
2. 设 `x = cast(x0, complex128)`；
3. 求解 complex128 修正到生产容差。

c64 阶段只是预条件子；最终 c128 求解与独立重算残差才是权威。阶段容差最优
区间为 `1e-3`–`1e-4`；继续追 c64 下限是浪费工作。

## 3. 逐层混合层级（多重网格）

这是**多重网格**选项，不是 BiCGStab：外层 complex128 求解，粗层用
complex64（对应 QUDA `cuda_prec`/`sloppy` 组合）。KUPL 支持两级
complex128 细/c64 粗 Legacy 层级；Torch 提供 `LegacyCyclePreconditioner` 与
`MixedPrecisionVCycle`。外层算符与每个报告的残差保持 complex128。

## 验收

* 最终残差始终是用最终精度算符重算的 `||D x - b|| / ||b||`。
* c64 结果不得与 c128 迭代数比较；c64 精度下限会让阶段提前停止，这是设计
  行为。
* 写明路线（独立混合 BiCGStab / 两阶段 / 逐层 MG）、外层精度、粗/细精度、
  层级深度（如有）以及墙钟采样策略。单次样本不构成加速结论。
