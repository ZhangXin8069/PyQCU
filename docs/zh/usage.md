# 生产用法

本页给出 PyQCU 生产工作流的完整可运行配方。每个 Python 块都是自包含的；
复制到文件即可运行。需要原生后端或站点数据的块标为 `# docs-skip:` 并给出
完整命令。

## 约定

| 对象 | 布局 |
|---|---|
| 规范场 | `[3, 3, 4, X, Y, Z, T]` |
| 费米子场 | `[4, 3, X, Y, Z, T]` |
| Clover 项 | `[4, 3, 4, 3, X, Y, Z, T]` |
| 奇偶分离场 | `[2, 4, 3, X, Y, Z, T/2]`（时间轴压缩） |

`kappa = 1 / (2 * mass + 8)` 与 `csw` 独立。complex128 场请把 `kappa` 传成
Python float 或 float64 张量：默认 `torch.Tensor([...])` 是 float32，会把
Clover 系数舍入约 `2**-27`。

权威残差始终用最终精度算子重算：`||D x - b|| / ||b||`。求解器内部递推
残差只是停机诊断，不是结果。

## 1. Torch：Clover 求解与独立残差

```python
import torch
from pyqcu import lattice
from pyqcu.torch import dslash, solver

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)

kappa_value = 1.0 / (2.0 * 0.05 + 8.0)
kappa = torch.tensor([kappa_value])          # c64 field: float32 is exact enough
clover = dslash.make_clover(U=U, kappa=kappa, csw=1.160920226, verbose=False)
operator = dslash.operator(
    U=U, clover_term=clover, kappa=kappa, u_0=torch.tensor([1.0]),
    support_parity=False, verbose=False)

b = torch.randn((4, 3, *lat), dtype=torch.complex64)
x = solver.bistabcg(
    b=b, matvec=operator.matvec, tol=1e-6, max_iter=2000,
    x0=torch.zeros_like(b), if_rtol=True, verbose=False)
residual = float(torch.linalg.vector_norm(operator.matvec(x) - b)
                 / torch.linalg.vector_norm(b))
print(f"true residual = {residual:.3e}")
assert residual < 1e-5
```

complex128 求解请把 `U`、`clover`、`b` 设为 `torch.complex128`，并传
Python float 的 `kappa`（原因见 {doc}`mixed_precision`）。

## 2. Torch：经后端无关门面使用 Legacy 多重网格

`pyqcu.solver.Multigrid` 选择后端，进入时 `setup()`、退出时 `close()`。
Legacy 是默认与生产目标；Strict 需显式 `variant="strict"`。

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
residual = float(torch.linalg.vector_norm(operator.matvec(x) - src)
                 / torch.linalg.vector_norm(src))
print(f"iterations={report.get('iterations')} residual={residual:.3e}")
assert residual < 1e-4
```

`support_parity=True` 在 compact 场上运行 Schur（奇）层级，返回全场解。
粗层 33-stencil 资产可用 `coarse_assets=[...]` 复用；否则每次 `setup()`
都会重建。

## 3. KUPL 原生：整体求解与统一 Krylov 门面

KUPL 后端是一次原生求解调用。`QcuRuntime` 拥有 ABI 表，
`KuplLinearOperator` 绑定奇偶-Schur 算子。

```python
# docs-skip: requires a KUPL libqcu.so built for this machine
import torch
from pyqcu import lattice, tools
from pyqcu.api import BiCGStabControl, ResidualScope
from pyqcu.cuda import QcuRuntime
from pyqcu.kupl import qcu
from pyqcu.kupl.linear_operator import KuplLinearOperator
from pyqcu.solver import Krylov
from pyqcu.torch import dslash

lat = (8, 8, 8, 16)
compact = (*lat[:3], lat[3] // 2)
full_gauge = torch.empty((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(full_gauge, sigma=0.1, seed=59, verbose=False)
gauge = tools.oooxyzt2poooxyzt(full_gauge).contiguous()
g = torch.Generator().manual_seed(61)
source = torch.complex(
    torch.randn((2, 4, 3, *compact), generator=g),
    torch.randn((2, 4, 3, *compact), generator=g))

runtime = QcuRuntime.from_lattice(
    lat, mass=0.17, atol=1e-7, max_iter=200,
    device="cpu", plan=1, grid=(1, 1, 1, 1), qcu_module=qcu)
operator = KuplLinearOperator(runtime=runtime, gauge=gauge, parity=1)
result = Krylov(
    backend="kupl", method="bicgstab", operator=operator,
    control=BiCGStabControl(rtol=1e-6, max_iter=200),
).solve_result(source)

full_source = tools.poooxyzt2oooxyzt(source)
full_solution = tools.poooxyzt2oooxyzt(result.x)
residual = dslash.give_wilson(
    full_solution, full_gauge, runtime.kappa, with_I=True) - full_source
relative = float(torch.linalg.vector_norm(residual)
                 / torch.linalg.vector_norm(full_source))
print(f"converged={result.converged} iters={result.krylov_iterations} "
      f"residual={relative:.3e}")
assert result.converged and relative < 2e-4
```

KUPL 库搜索顺序：`PYQCU_KUPL_LIB`、安装包内 `pyqcu/kupl/libqcu.so`、
源码 checkout。`python -m pyqcu --json` 报告实际加载的库。

## 4. CUDA/DCU 原生：调度器生产 worker

生产拓扑是**一个 Python 进程 = 一个 MPI rank = 一张设备**。worker 读取
LIME/HDF5 规范场与源，做 stout 涂抹、构建 Clover 层级，原子写 HDF5 解与
JSON 报告。

```bash
# docs-skip: requires a DCU/GPU node and a built pyqcu.cuda bridge
mpirun -np 4 python -m pyqcu.testing.simple.mpi.worker \
  --backend cuda --torch-device cuda \
  --gauge beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime \
  --source laplace_e0_L32x64_c128.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --boundary-phase 1 1 1 -1 --atol 5e-10 --acceptance-atol 1e-9 \
  --max-iter 4000 --dtype c128 --levels 1 --dof 12 --mg-grid 2 2 2 2 \
  --restart 5 --outer bicgstab --smoother mr --nv-iters 1 \
  --stout-nstep 1 --stout-rho 0.125 --seed 42 \
  --output out.h5 --report report.json
```

报告中的 `final_true_residual` 是独立的 NumPy 全场 Wilson-Clover 重算，
不是原生递推残差。`--two-stage` 增加 c64 预热两段式；`--num-src N` 在
一次 setup 上解 HDF5 batch `[N,4,3,X,Y,Z,T]`（Torch/KUPL worker 路径；
CUDA 路径 fail-closed）。

## 5. 多右端项（真正的共享 setup）

一次 setup、B 个 RHS、逐 RHS 独立残差。CPU 生产机制是共享层级；对 matvec
做批量**不是** CPU 加速路线。

```bash
# Torch
python pyqcu/testing/simple/torch_mrhs.py --lat 4 4 4 8 --batch 4 --levels 2

# KUPL (native hierarchy built once)
python pyqcu/testing/simple/kupl_mrhs.py --lat 8 8 8 16 --batch 4 \
  --levels 2 --dof 12 24 --mg-grid 2 2 2 2 --dtype c128
```

两个驱动都会打印逐 RHS 残差、共享 vs 逐源墙钟与解差。同输入交叉验证见
`pyqcu/testing/simple/mrhs_cross_check.py`。

## 6. 混合精度

支持两种形式：

**两段式精化**——c64 解为 c128 解提供初值：

```bash
python pyqcu/testing/simple/kupl_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --stage-atol 1e-5 --atol 1e-8
python pyqcu/testing/simple/torch_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226
```

**原生逐层混合层级**——c128 细层 + c64 粗层（KUPL）：

```bash
python pyqcu/testing/simple/kupl_mixed_mg.py --lat 8 8 8 16 \
  --dof 12 24 --mg-grid 2 2 2 2 --atol 1e-6
```

驱动会同时报告同构 c128 与混合求解及独立残差。KUPL worker 的
`--mixed-coarse` 在生产 worker 路径中启用同一层级（单 rank、levels=2）。
详见 {doc}`mixed_precision`。

## 7. 涂抹与 HDF5

```python
import os, tempfile
import torch
from pyqcu import lattice
from pyqcu.torch import smear
from pyqcu.tools import load_tensor_h5, save_tensor_h5

lat = (8, 8, 8, 16)
U = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
lattice.generate_gauge_field(U, seed=7, sigma=0.1, verbose=False)
U_smeared = smear.stout_smear(U=U, nstep=1, rho=0.125)
assert U_smeared.shape == U.shape
assert lattice.check_su3(U_smeared, tol=1e-2)

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "gauge.h5")
    save_tensor_h5(U_smeared, path)
    assert torch.equal(load_tensor_h5(path), U_smeared)
```

`save_tensor_h5`/`load_tensor_h5` 保留张量布局；PyQCU 写出的 HDF5 内部使用
`zyxt`，在边界处转换。

## 8. MPI 与设备规则

* 一个 Python 进程 = 一个 MPI rank = 一张 GPU/DCU。跨设备用 MPI 格点分域
  （`--grid X Y Z T`），不要在一个进程内创建多设备 worker。
* 原生奇偶压缩布局要求每个 rank-local 维度为偶数，且 rank 网格整除格点。
* `pyqcu/cuda/_multi_gpu.py` 是测试专用驱动，不是生产路径。
* 共享集群请走调度器，并遵守站点资源上限；上面的示例按一进程一设备使用。
