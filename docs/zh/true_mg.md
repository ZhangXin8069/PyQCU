# 真正的多重网格（level >= 2）

单层 "MG" 调用（`--levels 1`）只是没有粗空间的细层 Krylov 求解器，**不是**
多重网格示例，绝不能报告为多重网格。真实 Legacy 多重网格至少构建两级层级：
在每个过渡层构造近零空间向量与 33-tensor Galerkin 粗算符，求解器把层级作为
预条件子使用。

生产层级是 `cuda-qcu` 与 `kupl-qcu` 内部的原生 C++ Legacy 层级；Torch
Legacy 层级通过同一公共选择器提供，用于小规模正确性检查与 CPU/NPU 原型。
两者都用 `pyqcu.solver.Multigrid(variant="legacy", backend=...)` 调用。

## 原生 `cuda-qcu` / `kupl-qcu`：完整 level-2 程序

[`guide/native_mg.py`](guide/native_mg.py) 是完整独立程序：在原生后端构建
真实两级 Legacy 层级并检查独立重算的完整格点残差。其配置与
[`guide/production.py`](guide/production.py) 的 `--solver mg --levels 2`
一致：

1. 构造一个 `QcuRuntime`、奇偶规范场、奇偶 Clover 项与奇偶右端项。
2. 配置 `_MG_NUM_LEVEL_ = 2`、`_MG_LEVEL1_E_ = E`、
   `_MG_LEVEL1_X_/Y_/Z_/T_` = `fine_odd / mg_grid`（
   `fine_odd = (X, Y, Z, T/2)`）、`_MG_LEVEL1_MAX_ITER_`、
   `_MG_LEVEL1_DATA_TYPE_`、`_MG_LEVEL1_NUM_RESTART_`、
   `argv[_MG_LEVEL1_ATOL_]`、外层模式
   `FGMRES | MR | encode_mu_post(12)`、`_MG_MU_PRE_ = 2`、
   `_MG_USE_DEFLATE_ = 1`。
3. 在一个 `runtime.session()` 内（`_SET_PLAN_ = _SET_PLAN1_`、
   `_PARITY_ = 1`）：调用 `applyMultigridBuildNullVectorsQcu`，用
   `applyMultigridLocalOrthogonalizeQcu` 正交归一 null vectors，再调用
   `applyMultigridBuildStencilLocalQcu`。
4. 把 `(null_vectors, hop_nn, hop_diag, sitting)` 写入 `set_ptrs[30:34]`，
   并在层级生命周期内保持张量存活。
5. 用 `Multigrid(variant="legacy", backend="kupl"|"cuda", ...)` 求解，用
   `tools.poooxyzt2oooxyzt` 还原奇偶解，并在完整最终精度算符上重算残差。

```{literalinclude} guide/native_mg.py
:language: python
:caption: guide/native_mg.py — complete native level-2 Legacy multigrid
```

直接运行（默认 KUPL CPU；在 CUDA/DCU 设备上切到
`--backend cuda --device cuda:0`）：

```bash
python docs/en/guide/native_mg.py
python docs/en/guide/native_mg.py --backend cuda --device cuda:0 \
  --lat 24 24 24 64 --dtype c128 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --mg-grid 4 4 4 4 --dof 12 4
```

生产多 rank 运行使用完整驱动：

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c128 --gauge gauge.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-8 --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \
  --source point --output solution.h5 --report report.json
```

粗空间大小 `E = --dof[1]` 与块网格 `--mg-grid` 是 setup/成本的主要旋钮。较小
的 `E` 降低 setup 时间与内存；对每个新规范场/格点都要实测迭代数与独立残差，
因为最佳 `E` 取决于格点大小与精度。null-vector 构建器、stencil 构建器与求解
必须在**同一后端**运行（CUDA 求解必须使用 CUDA 构建的资产）；
`LegacyMultigrid` 与生产脚本会强制这一点。生产驱动的 cache identity 覆盖
格点、dtype、mass、csw、dof、`mg_grid`、seed、stout 与边界相位，陈旧粗资产
会被拒绝而不是静默复用。

## Torch：两级 Legacy 层级

同一个 `Multigrid` 选择器也暴露 Torch Legacy 层级。下面代码块完整且可在
CPU 运行，残差独立重算：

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
residual = float(tools.norm(operator.matvec(x) - src) / tools.norm(src))
assert residual < 1e-4, residual
```

构造参数分组：几何（`max_level`、`min_size`、`mg_grid_size`、`dof_list`）、
求解（`tol`、`max_iter`、`num_restart`、`coarse_tol`、`coarse_max_iter`）、
放置（`dtype_list`、`device_list`、`process_grid`）、资产
（`coarse_assets`、`clover_ee_inv`、`clover_oo_inv`）以及行为
（`support_parity`、`deflate`、`seed`、`verbose`）。大格点上原生层级的构建
与求解显著快于 Torch 层级；生产计时用原生层级，Torch 层级用于交叉检查。

## 有效性规则

* Level 1（`--levels 1`、`max_level=1`）没有粗算符，不得报告为多重网格。
* Clover Schur 补是 gamma5-Hermitian 但不定的（`eig(gamma5 S)` 跨越正负值），
  多重网格外层拒绝 CG；默认外层是右预条件 FGMRES + MR 平滑。
* setup 墙钟与求解墙钟分开报告；`production.py` 与 `mrhs.py` 分别给出
  `setup_seconds` 与求解时间。
* 每个报告的残差都必须在最终精度完整算符上独立重算；预条件残差不是验收
  数字。
