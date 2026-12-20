# 真正的多重网格（level >= 2）

单层 "MG" 调用（`--levels 1`）只是没有粗空间的细层 Krylov 求解器，**不是**
多重网格示例，绝不能报告为多重网格。真实 Legacy 多重网格至少构建两级层级：
在每个过渡层构造近零空间向量与 33-tensor Galerkin 粗算符，求解器把层级作为
预条件子使用。

原生生产层级由源码 checkout 的 `cuda-qcu`/`kupl-qcu` 原生 Legacy 驱动构建并
求解。根 `pyqcu.mrhs` 门面暴露 Torch Legacy 层级（含奇偶 cached 33-tensor 资产
与原生风格 FGMRES(10)+MR 外层），用于小规模正确性检查、CPU/NPU 原型与三端数值
一致性基准。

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

## Torch：通过根 `pyqcu.mrhs` 构建两级 Legacy 层级

下面的完整代码块在奇偶场上构建 level-2 Torch Legacy 层级并启用 FGMRES(10)+MR
平滑，随后独立校验完整格点残差：

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.12, seed=42, verbose=False)
src = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(src)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[src],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2), min_size=2,
    support_parity=True, outer="fgmres", mu_pre=0, mu_post=20,
    t_boundary=-1, seed=11,
)
solver.init()
solver.run()
solver.end()
residual = torch.zeros_like(src)
matvec = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
matvec.init()
matvec.run()
matvec.end()
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual - src)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(src))
assert relative < 1e-4, relative
```

根门面暴露 `levels`、`dof`、`mg_grid`、`min_size`、`support_parity`、
`outer`（`bicgstab`/`ca-gcr`/`fgmres`）、`mu_pre`/`mu_post`、
`coarse_assets`/`coarse_cache`、`restart`、`seed` 与 `t_boundary`。Torch
FGMRES(10) 默认 `mu_pre=0, mu_post=20`，使用原生风格 MR 平滑，并可消费原生风格
共享 33-tensor `lonv/hnn/hdg/sit` 缓存。大格点生产计时用原生层级，Torch 用于
交叉检查。

## 有效性规则

* Level 1（`--levels 1`、`max_level=1`）没有粗算符，不得报告为多重网格。
* Clover Schur 补是 gamma5-Hermitian 但不定的（`eig(gamma5 S)` 跨越正负值），
  多重网格外层拒绝 CG；默认外层是右预条件 FGMRES + MR 平滑。
* setup 墙钟与求解墙钟分开报告；`production.py` 与 `mrhs.py` 分别给出
  `setup_seconds` 与求解时间。
* 每个报告的残差都必须在最终精度完整算符上独立重算；预条件残差不是验收
  数字。
