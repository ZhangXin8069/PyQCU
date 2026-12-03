---
name: pyqcu-testing-cpu
description: 当任务涉及 pyqcu/testing/cpu 或纯 Python CPU 测试时使用。
---
# pyqcu/testing/cpu

CPU-only tests for the pure-Python backend.

## Test Files

| File | What it tests |
|------|---------------|
| `conftest.py` | Main entry — imports from `pyqcu.testing` |
| `conftest.bistabcg.py` | BiStabCG solver on CPU |
| `conftest.mpi.py` | MPI-distributed solver on CPU |

## Usage

```bash
mpirun -np 4 python pyqcu/testing/cpu/conftest.py
```

若在本机执行 KUPL CTest，`kupl_qcu_kunpeng_profile_contract` 需要单一 NUMA
cpuset 的进程 affinity；宽 affinity 跨两个 NUMA 节点时，生产代码必须按设计
fail-closed。验证时应先 `taskset -c <node-cpulist>`，不得为通过测试删除该检查。

## KUPL Strict-MG 性能门

KUPL Strict-MG 的 1/2/4 MPI 测速使用真实 gauge/RHS、c64、2 levels、block
`2x2x2x2`、`nvec=12`、`coarse_spin=2`、target parity 1，并记录每 rank
threads、NUMA/cpuset、cache load、setup、warmup/steady、外层 iterations 和每层
V-cycle。4-rank 不能在 `1x4x1x1` 使用 `8x8x8x16`：local coarse y 会变成 1 并被
Strict 几何 fail-closed；应改用 `2x2x1x1`，使 local fine/coarse 在每个维度保持
偶数。

测后独立 full Wilson/Clover residual 必须在 MPI solve 退出后的独立进程计算。
在仍持有同一 `COMM_WORLD` 的 rank 0 上重入 distributed dslash 会形成 busy-wait
死锁；该失败不计入性能样本。

共享登录节点必须记录 load average 和用户数。近期 `load average≈91/48 CPUs`、
106 用户的窗口只能作为功能/容量参考，不能据此声明鲲鹏强扩展。当前真实
`8x8x8x16` Strict 数据为 1/2/4 rank median
`1.222731/1.101605/1.658620 s`，对应 speedup
`1.000/1.110/0.737x`，所有独立残差低于 `1e-6`。

## Cache 兼容

KUPL odd-Schur Legacy solve 应直接加载统一 CUDA/Torch/KUPL cache，不重建 payload。
回归入口为 `pyqcu/testing/kupl/test_legacy_mg_cache_compat.py`：同一 gauge、同一
CUDA `lonv` 下检查 `hnn/hdg/sit` 相对误差 `<2e-5`。当前实测均低于 `3e-7`。

## Torch 后端五功能 × c64/c128 完整矩阵（2026-12-03 实测）

覆盖 `pyqcu/torch/{smear/_stout,tools/_laplacian,solver/_laplacian_eigen}` 的
`dir_ignore`、`laplacian_matvec`、`laplacian_eigenpairs`，4D dslash 的四方向边界相位
（`_wilson.give_wilson` 的 5 项判据 + `_laplacian._apply_boundary_sign`），以及
`pyqcu/solver/_mrhs.solve_mrhs`（真块 Krylov 在 `pyqcu/torch/solver/_block_krylov.py`）。

复现命令（登录节点，`OMP_NUM_THREADS=2`，单条 <20 s）：

```bash
# 三个已随包的功能（tier-0，tier-0 默认格点锁 c64，故 c128 必须显式 --dtype）
python -m pyqcu.test --tier 0 --only torch/smear/stout-dir-ignore \
  --lattice-size 4 4 4 8 --dtype c64 --repeat 1 --json -
python -m pyqcu.test --tier 0 --only torch/tools/laplacian-matvec   --lattice-size 4 4 4 8 --dtype c128 --repeat 1 --json -
python -m pyqcu.test --tier 0 --only torch/solver/laplacian-eigen   --lattice-size 4 4 4 8 --dtype c128 --repeat 1 --json -
# 边界相位与 MRHS 没有随包 casualty；测量脚本在 data/tmp/torch_matrix/
python data/tmp/torch_matrix/torch_matrix_case.py --case boundary --dtype c128 --device cpu --lattice 4 4 4 8
python data/tmp/torch_matrix/torch_matrix_case.py --case mrhs     --dtype c128 --device cpu --lattice 4 4 4 8
```

### 10 组合矩阵（`4x4x4x8`，torch 2.6.0+cu124，CPU）

| # | 功能 | dtype | 状态 | 关键量（实测） |
|---|---|---|---|---|
| 1 | stout `dir_ignore=3` | c64 | PASS | `ignored_direction_dev=0.0`（逐位）、`active_direction_delta=0.3440`、`three_vs_four=0.1232`、`su3=True` |
| 2 | 同左 | c128 | PASS | `ignored_direction_dev=0.0`、`active_delta=0.3254`、`three_vs_four=0.1214`、`max_abs_error=0.3326` |
| 3 | Laplacian matvec | c64 | PASS | `periodic_relative=0.0`、`anti_relative=1.414214`、`analytic_relative=7.73e-07`（`measured=0.585785985` vs 解析 `0.585786438`） |
| 4 | 同左 | c128 | PASS | `analytic_relative=7.58e-16`、`wrapper_relative=0.0` |
| 5 | Laplacian eigen | c64 | PASS | `eigen_relative=6.58e-07`、`orthonormality=1.19e-07`、`periodic_zero=3.84e-07`、`recomputed_residual=1.13e-06`、`converged=True` |
| 6 | 同左 | c128 | PASS | `1.39e-15 / 4.44e-16 / 1.55e-15 / 3.24e-15` |
| 7 | 四方向边界相位 | c64 | PASS | `V1=0.0`（默认==`t_boundary=+1`==`[1,1,1,1]` 逐位）、`V2=0.2767`、`V3=0.0`、`V4_min=0.2767`、`V5` 周期 `0.0` / 反周期 t `0.17678` / 反周期 x `0.25`、`L1` 周期 `0.0` / 反周期 `1.4142`、`L2=3.15e-06` |
| 8 | 同左 | c128 | PASS | `V2=0.2767`、`V4_min=0.2767`、`L2=2.92e-15` |
| 9 | MRHS `solve_mrhs` | c64 | PASS | `diagonal_vs_single=1.04e-06`、`diagonal_residual=2.76e-07`、`block_residual=8.79e-07`、`facade_vs_independent=3.87e-07`、`dense_lu=5.78e-07`、iters `[7,7,7,7]`、block rounds `45` |
| 10 | 同左 | c128 | PASS | `diagonal_vs_single=1.58e-15`、`block_residual=8.88e-11`、`facade_vs_independent=2.29e-16`、`dense_lu=0.0`、block rounds `81` |

**是否达到预期精度：是。** 以已实测下限为基准（c64 `8.8e-08`、c128 `5.56e-16`）：

| 量 | c64 实测 / 下限 | c128 实测 / 下限 |
|---|---|---|
| Laplacian matvec `analytic_relative` | `7.73e-07` / 8.8× | `7.58e-16` / 1.4× |
| Laplacian eigen `recomputed_residual` | `1.13e-06` / 13× | `3.24e-15` / 5.8× |
| 边界相位 `L2_analytic_relative` | `3.15e-06` / 36× | `2.92e-15` / 5.3× |
| MRHS `diagonal_vs_single` | `1.04e-06` / 12×（实由 `rtol=1e-6` 主导） | `1.58e-15` / 2.8× |

c64 上 `1e-06` 量级不是缺陷：`analytic_relative` 是 roll+乘法序列的累积舍入
（`eps32=1.19e-07` 的 ~8 倍），而 MRHS 的 1e-6 是**求解器容差**而不是舍入地板。
因此任何"c64 也应该到 1e-10"的判据都是错的（tier-0 曾在
`laplacian-matvec` 上犯过一次，见 `skills/pyqcu-testing/SKILL.md`）。

### GPU/DCU 对比（`8x8x8x16`、c128、`--gres=dcu:1`、ntasks=1）

设备身份：`torch.cuda.get_device_name(0) = "Z100SM"`，
`torch 2.1.0` + `hip 5.7.24164`，`capability=[9,0]`，`device_count=1`
（`data/tmp/torch_matrix/*_c128_dcu.json`，作业 `74786000`）。

| 功能 | CPU | DCU | CPU↔DCU |
|---|---|---|---|
| 边界相位（12 个观测量） | 全 PASS | 全 PASS | **逐位一致**（最大相对差 `1.44e-15`，仅来自 fp64 累加序；`V1/V3/V5_periodic` 全部精确 `0.0`） |
| Laplacian matvec | `analytic_relative=6.746e-15` | 同值 | **逐位一致** |
| Laplacian eigen | `eigen_relative=7.171e-15`、`periodic_zero=1.3896588740847093e-11` | 同值 | **逐位一致**（含 `periodic_zero`） |
| stout `dir_ignore` | `ignored_dev=0.0`、`active_delta=0.3556`、`three_vs_four=0.1210` | `0.0`、`0.3738`、`0.1208` | 结构不变量**逐位一致**；幅度量差 `5.1e-02`(active) / `1.3e-03`(3v4) / `0.7%`(`max_abs_error`) |
| MRHS | `diagonal_residual=7.859653551e-11`、`block_residual=6.05e-11`、rounds `101` | `7.859653447e-11`、`9.80e-11`、rounds `161` | 残差相对差 `1.3e-08`；**迭代数不同（101 vs 161）** |

结论与纪律：

- **解析参考类（边界相位、Laplacian matvec/eigen）在 CPU 与 DCU 上逐位相同**——它们只由
  fp64 四则运算与 `roll` 构成，没有不可复现的归约顺序。这是"同精度下应接近"的最强形式。
- **stout 的幅度量不逐位相同，且这是预期的**。两个 torch 版本的 gauge 生成本身就不逐位相同
  （`gauge_norm` CPU `313.5346870762459` vs DCU `313.53468707624677`，相对 `2.8e-15`）；
  而 stout 的 `exp(iQ)` 经由 `arccos(c0/c0_max)` 与 `1/(9u²-w²+1e-15)`，在判别式近零的
  格点上条件数极高，再加上 `max_abs_error`/`active_direction_delta` 都是**逐格点取 max**，
  于是 `5e-02` 的幅度差异是"最坏单点"统计，不是实现分歧。判据因此**只能门住结构与不变量**
  （`su3`、`ignored_direction_dev==0.0`、`default_bitwise`、`normalized_bitwise`），
  不能拿幅度量做 CPU/GPU 等值门。
- **迭代数禁止跨设备比较**。MRHS 的 block rounds `101` vs `161`（c128、同一 `rtol=1e-10`）
  是 FMA/ILP 差异造成的轨迹漂移；只有残差门可以跨设备读。

### AC9R 上的 DCU 启动前置条件（重要，先于任何测试）

在计算节点上，**`torch` 先于 `mpi4py` 被 import 会让 `MPI_Init` SIGSEGV**：

```
MPI_Init_thread -> ompi_osc_base_find_available -> ompi_mpi_instance_init
  -> mca_bml_r2_component_init -> mca_btl_base_select
  -> /opt/hpc/.../hpcx/v2.11.0/.../mca_btl_vader.so -> asprintf -> SIGSEGV (rc=139)
```

崩溃发生在**任何 PyQCU 代码执行之前**，因此 `OMPI_MCA_*`、`UCX_*`、
`OMPI_MCA_mca_base_component_path` 全都救不了（实测 6 种候选启动方式在
`mpi4py`-first 探针下全 PASS，同一作业里的真实用例仍全 rc=139）。唯一有效做法是
保证 `import mpi4py.MPI` 早于 `import torch`——用
`data/tmp/torch_matrix/dcu_run.py` 这样的 wrapper：

```bash
$PYQUDA_VENV/bin/python data/tmp/torch_matrix/dcu_run.py -m pyqcu.test --tier 0 \
  --only torch/smear/stout-dir-ignore --lattice-size 8 8 8 16 --dtype c128 --device dcu
```

作业模板：`data/tmp/slurm/torch-matrix-dcu3.sbatch`（失败的两版
`torch-matrix-dcu{,.2}.sbatch` 记录在案，不要复用）。

### NPU 静态检查结论（未实测，用户明示）

- **"所有 `import torch` 都改成 cann"这一条并不成立**：`pyqcu/torch/` 下仍有 16 个模块
  直接 `import torch`（`dslash/{_clover,_operator,_wilson}.py`、
  `smear/{_stout,_wuppertal}.py`、`solver/{_bistabcg,_cacg,_gmres,_lanczos,_laplacian_eigen,_mr,_multishift_cg}.py`、
  `tools/{_einsum,_hierarchical,_multigrid}.py`）。只有 `_laplacian_eigen.py` 带
  文档化豁免注释（`torch.Generator`/`randn(generator=)`）。
- **cann 覆盖不全**：`pyqcu/cann/__init__.py` 导出 37 个名字，五功能里用到的这些**没有**
  对应实现：`arccos`、`cos`、`sin`、`exp`、`clamp`、`is_complex`、`from_numpy`、
  `cat`、`where`、`diagonal`、`diag`、`reciprocal`、`ones_like`、`arange`、`gather`、
  `finfo`、`empty`、`empty_like`、`full_like`、`ones`、`complex`、`linalg`。
  另有两处签名/结构缺口：`cann.zeros`/`randn` 的 `dtype` 与 `device` 是**必填关键字**
  （`cann.zeros(3)` 直接 `TypeError`，与 `torch.zeros(3)` 不兼容）；`cann.linalg`
  命名空间不存在（只有 `linalg_inv`/`linalg_qr`/`linalg_solve` 三个自由函数）。
- **`_torch.torch.<x>` 是绕过兼容层的后门**：`pyqcu/cann/__init__.py:1` 的
  `import torch` 使 `pyqcu.cann` 同时暴露原始 `torch` 模块，于是
  `_torch.torch.linalg.svd/cholesky/solve_triangular`、`_torch.torch.where/cat/diagonal`
  等完全不走复数分解。`pyqcu/torch/` 下共 27 处，其中
  `solver/_block_krylov.py` 16 处、`solver/_krylov_drivers.py` 4 处、
  `tools/_linalg.py` 3 处、`dslash/_adapter.py` 2 处。
- **五功能各自的 NPU 风险点**（只报告，未修）：
  `smear/_stout.py` 的 `torch.exp(-1j*u)`、`torch.clamp/arccos/cos/sin/abs` 直接在设备上
  构造/处理复数（NPU 分支只处理了 `f0/f1/f2` 的 parity 符号，没覆盖这段）；
  `dslash/_wilson.py` 的 `torch.zeros_like(src)`；`solver/_laplacian_eigen.py` 已豁免且
  只用 CPU 起点，安全；`tools/_laplacian.py` 与 `solver/_mrhs.py` 完全走 `_torch.*`，
  静态上干净。

### 判据合理性（实测量级 + 2 个数量级余量）

| 功能 | 现有判据 | 实测 | 判定 | 建议 |
|---|---|---|---|---|
| stout `dir_ignore` | `active_direction_delta > 0.0` | `0.3253`–`0.3738` | **过松**（"几乎不 smearing"也能过） | `> 1e-2`（1.5 个数量级余量，仍能捕获 no-op） |
| stout `dir_ignore` | `three_vs_four_relative > 1e-2` | `0.1208`–`0.1232` | 合适（12×） | 保留 |
| stout `dir_ignore` | `ignored_direction_dev == 0.0` | 精确 `0.0`（c64/c128/DCU） | 合适（必须精确，阈值会漏假旋转） | 保留 |
| Laplacian matvec | `anti_relative > 0.0` | `1.0`–`1.4142` | **过松**（`1e-30` 也过） | `> 0.1`（1 个数量级上方仍留 10×） |
| Laplacian matvec | `analytic_relative <= compare` | c64 `7.73e-07` / c128 `7.58e-16` | 合适（c64 13×、c128 5.5 个数量级） | 保留；**不要**收紧到固定 `1e-10` |
| Laplacian eigen | 四个量硬编码 `<= 1e-4` | c64 最大 `1.13e-06`；c128 最大 `3.24e-15` | **c64 合适（88×）、c128 过松（11 个数量级）** | 随 dtype 走：c64 `1e-4`、c128 `1e-10`（`periodic_zero` 用 `1e-9`，实测 `1.39e-11`，70×） |
| 边界相位 | （未随包） | `V2/V4_min = 0.188`–`0.277` | — | 等值门写 `== 0.0`（实测精确 0）；生效门 `> 1e-2`；`V5` 周期 `<= 1e-12`(c128)/`1e-5`(c64)；`L2` `<= 1e-12`(c128)/`1e-4`(c64) |
| MRHS `block_residual` | `<= solve`（c128 `1e-6`） | tier-0 c128 **`9.14e-07`** | **过严：只有 1.09× 余量** | 根因是 runner 把 `tol` 写死 `1e-6`，与 dtype 地板无关。要么 `tol` 随 dtype（`1e-3` c64 / `1e-8` c128），要么门写 `10*tol` |
| MRHS `block_iterations_max` | `> 0` | `61`/`64` | **过松**（不收敛也可能 >0） | `< max_iter`（`< 800`），同时保留 `block_converged` |
| MRHS `diagonal_relative` | `<= 1e-4` | c64 `7.84e-07` / c128 `1.33e-15` | c64 合适、c128 过松 | 随 dtype：c64 `1e-4` / c128 `1e-8` |
| MRHS 跨实现对照 | `_measure` 里未门 | `diagonal_vs_single` c128 `2.76e-10`（`rtol=1e-10`） | — | 两个**独立收敛**的解只能比到 `~rtol`（× 条件数），门必须是 `100*rtol`，**不能**拿 `eps` 当门 |
| MRHS 跨设备 | — | 迭代数 `101` vs `161` | — | 只允许残差跨设备比较，**迭代数不得门等** |
