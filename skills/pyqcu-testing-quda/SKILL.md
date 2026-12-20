---
name: pyqcu-testing-quda
description: 当需要在 AC9R 上把 PyQCU 与 QUDA 的真实基准 JSON 报告汇总成数值对照表、判定一致性、或核对 L24×64 c128/c64 Clover BiCGStab 基线时使用。
---

# pyqcu/testing/quda — PyQCU vs QUDA 真实数值对照

本技能记录 `pyqcu/testing/quda/` 下 **PyQCU 与 QUDA 双实现对同一物理问题**的基准
口径与已实测基线。与 [`pyqcu-testing-pyquda`](../pyqcu-testing-pyquda/SKILL.md)
（维度排布转换、双进程隔离）互补：那边讲"怎么对齐布局"，这边讲"对齐后数值是否一致，
以及证据在哪个 JSON 里"。

**所有数字都来自真实报告 JSON，不是推断。** 缺失字段一律写"未提供"。

## 硬约束

1. **只报告 JSON 里真实存在的字段**。汇总脚本
   [`summarize_comparison.py`](../../pyqcu/testing/quda/summarize_comparison.py)
   对缺失值输出"未提供"，并且 SKIP/FAIL 行**必须**带原因（`Table.add` 里 fail-closed
   兜底：无原因的 SKIP/FAIL 会被改写成 FAIL 并标注内部错误）。
2. **对照前先核验前提**：同一 gauge（lime sha256）、同一 RHS（sha256）、同一
   mass/csw/κ、同一精度。任一不成立就判 `INVALID`，不能照样声称"一致"。
3. **"收敛"不等于"解相同"**。两侧各自把真残差压到 tol 以下，只证明各自在自己算符
   下自洽（`A_side x_side ≈ b`）；要证明"解一致"还必须逐元素比对解向量。
4. **DCU 一律 `sbatch`**。登录节点无 `/dev/kfd`；汇总脚本是纯 JSON + 标准库，
   可以在登录节点跑（不 import torch/pyquda）。
5. **计时口径不同不能当加速比**：PyQCU 侧的 `wall_seconds` 是 `solver.bistabcg`
   调用（不含 clover 构建），QUDA 侧的 `quda_solver_seconds` 是 `invert` 本身
   （不含 `loadGauge`）。表格里这两行标 `N/A`（不设阈值）而不是 PASS。

## L24×64 真实配置对照基线（2026-12-02）

### 物理参数（两侧同源，均取自 QUDA 报告）

```text
lime        ~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime
lime_sha256 a49773fa3742d310f4ea162a932cf559253aeab708bac08a8dd1f6847df4294b
lat         24 24 24 64          (global, process grid 1 1 1 1)
mass        -0.277               (from LIME)
csw         1.160920226          (from LIME)
kappa       1/(2*(mass+4))                     = 0.13430029546065003
quda_clover_coeff   kappa*csw                  = 0.1559119293580446
onsite coefficient  -kappa*csw/8
pyquda_solution_postscale  2*kappa           = 0.26860059092130006
libquda_sha256  099eb5fbabfad9e42bae13cba9ae5ebb5a57bbe3aabc7c48058926bb24d4af95
seed        2026   tol 1e-08   max_iter 2000   warmups 1   repeats 2
```

### 两份 PASS 报告

| 侧 | 路径 | status | 关键字段 |
|---|---|---|---|
| QUDA | `data/tmp/quda-lime/quda_bicgstab_1r_c128.json` | PASS | `phases.*`、`fairness`、`solution` |
| PyQCU | `data/tmp/quda-lime/pyqcu_bicgstab_c128.json` | PASS | `true_residual_independent`、`solution_vs_quda` |

QUDA 报告的 `fairness` 段 **五项全 True**，对照前提成立：

```json
{"same_lime_sha256": true, "same_rhs_sha256": true,
 "same_libquda_sha256": true, "same_mass_csw_and_normalization": true,
 "all_reported_solves_converged": true}
```

两侧 RHS **确实是同一个**（`seeded-global`, seed 2026, complex128），sha256 相同：

```text
456acd7285ac3046308bdc259c0012f67e9973676f850f2b8b9ebc34659d04e5
```

### 对照表（c128，1 rank，真实输出）

| 项 | PyQCU | QUDA | 相对差 | 判据 | 状态 |
|---|---|---|---|---|---|
| 真残差 ‖Ax-b‖/‖b‖ | 7.6259e-09 | 6.0050e-09 | 0.2699 | 各自 < 1e-08 | PASS |
| 迭代数 | 47 | 23 | 1.043 | 数量级 ∈[1/3,3] | PASS |
| setup 时间 (s) | 4.477 | 0.1132 | 38.55 | 无阈值（口径不同） | N/A |
| solve 时间 (s) | 26.26 | 0.6343 | 40.4 | 无阈值（口径不同） | N/A |
| 解向量相对差 ‖x_p-x_q‖/‖x_q‖ | 0.7316 | 0 | 0.7316 | < 1e-06 | 见下注 |
| 最优标度后相对差 | 0.6809 | 0 | 0.6809 | < 1e-06 | 见下注 |
| **换基+换源后** ‖A_q(V x_p)−V b‖/‖V b‖ | — | — | **7.625932e-09** | < 1e-06 | **PASS** |

> 前两行的 FAIL 是**判据选错**，不是实现错误（已闭环）。根因是自旋基差异：
> 存在酉 `V` 使 `A_quda = V A_pyqcu V⁻¹`，实测 `‖A_q(V x_p) − V b‖/‖V b‖`
> = `7.625932e-09`，与 PyQCU 自身真残差 `7.625931887662035e-09` 一致
> （DCU 作业 74787050，真实 L24×64 LIME）。所以**正确的解向量判据**是第三行。
> 细节见 `skills/pyqcu-testing-pyquda/SKILL.md` 的「✅ 最终根因」一节。

- `setup 时间` 的 PyQCU 值是**派生**的：报告没有合并字段，等于
  `gauge_read_seconds(3.558) + clover_build_seconds(0.9192)`。
- `solve 时间` 的两侧口径见「硬约束 5」；`26.26 / 0.6343 = 41.4×` 只是量级参考。
- **解向量未对照通过**：`solution_vs_quda.rel_diff = 0.7316`，
  `best_scale = 0.7324`（|α| = ‖x_p‖/‖x_q‖ = 1.000028），标度后仍 0.6809。
  范数比 ≈ 1 而夹角余弦 ≈ 0.732 → **不是**整体归一化（2κ）问题。
- **归因已闭环，见 `skills/pyqcu-testing-pyquda/SKILL.md`
  的「✅ 最终根因（2026-12-03 收官）：**是**自旋基差异」一节**（取代下面这段旧归因）：
  - **根因是解向量所在的自旋基不同**，且差异已定量闭合：存在酉 `V`（`cond=1`，
    `‖VV†−I‖=6.7e-16`）使 `A_quda = V A_pyqcu V⁻¹`；实测在真实 L24×64 LIME 上
    `‖A_q(V x_p) − V b‖/‖V b‖ = 7.625932e-09`，**正好等于 PyQCU 自己的真残差
    `7.625931887662035e-09`**（DCU 作业 74787050）。对照：identity 5.72e-01、
    随机 4×4 5.94e-01、`V†` 6.38e-01。
  - 机制：QUDA 的 Wilson dslash 用 `include/color_spinor.h` 里**手写的** `project/reconstruct`
    表，**不读** `invert_param.gamma_basis`。该表是 Dirac-Pauli / 手征投影，
    等价于 `A = {γ_x, γ_y, γ_z, −γ5}`，与它**声明**的 DeGrand-Rossi 在 **y 和 t** 上不同。
    （`pyquda.gamma.DeGrandRossiMatrix` 与 `pyqcu.lattice.gamma` 仍逐元素 `0.0`——
    两者都对，只是 QUDA 内核没用那张表。）
  - `{A_μ}` 是**合法 Clifford 集**（`{A_a,A_b}=2δ_ab` 残差 `0.00`、厄米、`A²=I`），
    故两算符**谱完全相同、物理等价**。这**不是** PyQCU 的 bug，**也不是** QUDA 算错，
    只是「哪个 γ 配哪个方向」的约定差异。**不需要修 PyQCU**。
  - 上一版写的「任何 4×4 / 12×12 逐点映射最好只能到 0.6758」**没错但没用**：那个下界
    只对**解向量**套映射。正确比较必须**同时变换源**（`A_q(V x_p)` 对 `V b`），
    否则任何映射都不可能奏效，因为 `V⁻¹x_q = A_p⁻¹(V⁻¹b) ≠ A_p⁻¹b`。
  - 上一版提到的「QUDA t 方向 `-2κ` 单分量异常」是**探针缺陷**：`(1∓γ_μ)e_s` 对任何方向
    都恰好只有 **2** 个非零分量（投影把 4 维投到 2 维），x/y/z 的 2 分量**正常**；
    而旧探针把 `X+μ` 处系数写成 `−κ(1−γ_μ)χ`（应为 `−κ(1+γ_μ)χ`），
    「textbook 4 分量」那一列实为 `−κ·diag(1−γ_μ)`（矩阵对角线，非任何 spinor 的像）。
  - **判据建议（更新）**：跨实现比解向量时，必须**用 `V` 并且同时变换源**：
    `A_q(V x_p) vs V b`（判据 `< 1e-6`，实测 7.6e-9 PASS）。`V` 存在
    `data/tmp/quda-pyqcu/t_dir_V_correct.json`。若只想要基无关判据，仍用本征值谱、
    `Tr(A^n)`、真残差、迭代数。**不要**直接对 `x_p` / `x_q` 套映射。

### 结论（不要过度外推）

- **收敛性一致**：两侧真残差都在 1e-8 以下，相对差 0.27（同数量级）。
- **迭代数量级一致**，但绝对值 47 vs 23（2.04×），**不能说"迭代数一致"**。
- **解向量已闭环**：0.73 的相对差**不是舍入误差，也不是判据之外的巧合**——
  它是酉自旋基变换 `V`（`A_quda = V A_pyqcu V⁻¹`）造成的。把 `V` **同时**用在解和源上，
  残差降到 `7.625932e-09`（= PyQCU 自身真残差），PASS。
- 旁证（`data/tmp/slurm/cross_residual.json`，CPU-only 交叉验证）：用 **PyQCU 的算符**
  去作用 QUDA 的解，残差 **0.623**；作用自己的解只有 1.0e-07。这与
  `x_q = V A_p⁻¹ V⁻¹ b` 完全一致：`V⁻¹x_q = A_p⁻¹(V⁻¹b) ≠ A_p⁻¹b`，
  所以不解基就必然对不上。**不是**收敛性缺陷。
- 因此本基线的正确表述是：
  **「L24×64 c128 BiCGStab：两侧都能在 1e-8 下收敛、迭代数量级一致；
  解向量在酉自旋基变换 `V` 下逐位一致（`‖A_q(V x_p)−V b‖/‖V b‖ = 7.6e-9`）。
  未经 `V` 的朴素逐点比较给出的 0.7316 是自旋基约定差异，两算符谱相同、物理等价。」**

### c64 路径：需要 host complex128

c64 报告 `quda_bicgstab_1r_c64.json` 曾以
`stage='gauge_load_setup'` 失败：

```text
ValueError: _NDArray: untyped ndarray has unexpected dtype=<c8
```

**这是真缺陷（在基准脚本一侧），不是 PyQUDA 的 bug。** 依据：

- `pyquda_comm/src/pointer.pyx` 的 `_NDArray.__cinit__` 只接受 `<i4` / `<f8` / `<c16`；
- PyQUDA 把 `QudaGaugeParam.cpu_prec` / `QudaInvertParam.cpu_prec` 钉死为
  `QUDA_DOUBLE_PRECISION`（`pyquda/dirac/general.py: precision_cpu`）；
- 即 **c64 只是 device precision（`cuda_prec`），绝不能进 host 存储 dtype**。

修复方式（已在 `benchmark_quda_lime_mpi.py` 落地）：`_build_fields` 里 parity
gauge/rhs 一律保持 `complex128`，只让 `cuda_prec` 跟随 `--dtype`；并把
`cpu_prec` 断言回 `QUDA_DOUBLE_PRECISION`。修复后 c64 能跑出 PASS（tol 1e-5，
`cuda_precision = QUDA_SINGLE_PRECISION`）。**c64 与 c128 的 tol 不同（1e-5 vs 1e-8），
两者的残差不能直接比大小。**

### 可复现命令

```bash
# 1) QUDA 侧（DCU 节点，必须 sbatch；1 rank c128）
sbatch data/tmp/slurm/quda-lime-mpi.sbatch        # -> quda_bicgstab_1r_c128.json

# 2) PyQCU 侧（同一 LIME、同一 seed、同一 matvec 约定）
sbatch data/tmp/slurm/quda-lime-cmp.sbatch        # -> pyqcu_bicgstab_c128.json

# 3) 汇总（登录节点即可，纯 JSON）
python pyqcu/testing/quda/summarize_comparison.py \
    --pyqcu data/tmp/quda-lime/pyqcu_bicgstab_c128.json \
    --quda  data/tmp/quda-lime/quda_bicgstab_1r_c128.json \
    --out   data/tmp/quda-lime/comparison_c128.md

# 自动按 c128/c64 配对（成对输出）
python pyqcu/testing/quda/summarize_comparison.py --dir data/tmp/quda-lime \
    --out data/tmp/quda-lime/comparison_all.md
```

退出码：`0` = 全部判定项 PASS；`1` = 有 FAIL 或前提不成立（`INVALID`）；
`2` = 找不到可配对的报告。**脚本不会把 SKIP 当 PASS。**

## 多人并行时的注意事项

`data/tmp/quda-lime/` 下的报告可能被其他会话重写。**核对数字前先取 sha256 快照**，
并在报告里写明用的是哪一版：

```bash
sha256sum data/tmp/quda-lime/*.json
```

## 2026-12-04：`pyquda.init` 之后重建随机规范场会换场

`generate_gauge_field(seed=...)` 在 `pyquda.init` 前后对同一 seed 产生的 SU(3)
场**不同**（4^4×8、seed 2026、sigma 0.12：checksum `5908.670314 / 16.119799`
→ `5907.752114 / -5.108246`，maxabs `0.763`）；DTK torch 2.1 的全局 CPU RNG
在 init 后不再复现 init 前的流。若 QCU 侧（不 init PyQUDA）与 QUDA 侧（init 后
建场）各自 `--gauge random`，两侧实际解的是**不同规范场**：perambulator 解差
25%、P 差 0.75%，而两侧自报残差都 <1e-9。

修复（2026-12-04，worktree `peramb-direct-src`）：
1. `pyqcu.lattice.generate_gauge_field` 用专用
   `torch.Generator(device=U.device).manual_seed(seed)` 抽高斯系数；它与 init
   前的全局流逐位相同，现有 seed 的场不变。
2. `perambulator_case.run_quda` / `perambulator_quda_bench` 仍在
   `pyquda.init` **之前**建全局 gauge（双保险）。

修复后同一 4^4×8 配置解差 25%→4e-9、P `1.27e-2`→`1.36e-10`；8^3 参考配置
（stout 10/0.12/dir3、t_boundary=-1）P fro `4.3e-3`→`7.3e-11`、trace
`2.7e-3`→`4.6e-11`。

判据：跨后端使用 `--gauge random` 时，先打印/比对 gauge checksum，再比较解。

## 读取分支

- QUDA 基准脚本本体（fairness / phases / parameter_contract 字段定义） →
  `pyqcu/testing/quda/benchmark_quda_lime_mpi.py`
- 汇总脚本与判据常量（`TOL_ITER_RATIO` / `TOL_SOLUTION_REL`） →
  [`summarize_comparison.py`](../../pyqcu/testing/quda/summarize_comparison.py)
- 环境（DTK、QUDA 构建、sbatch 模板） → [`pyqcu-env-ac9r`](../pyqcu-env-ac9r/SKILL.md)
- 布局/维度转换 → [`pyqcu-testing-pyquda`](../pyqcu-testing-pyquda/SKILL.md)

## 维护约定

新增基线（rank 数、精度、格子）时追加到「对照基线」一节，**不要**覆盖历史结论；
算符约定对齐后必须重跑两侧并更新上面的解向量结论与 `cross_residual.json` 旁证。
修改本技能后运行：

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py
git diff --check
```

## 2026-12-07 四方向边界相位：t 已闭环，空间方向未闭合

QCU 与 QUDA 都支持 `--boundary-phase PX PY PZ PT`；QCU 用 hop sign，QUDA 侧对
空间方向采用「最后一片 link 取负」，`--t-boundary` 只是 QUDA 风格别名。

实测（L24×64 真实 LIME、c64、2 rank、grid 1×2×1×1、t=−1 加一个空间 −1；
两侧独立残差均 ≈4e-7、QUDA MG nvec6 均 4 outer it）：

| 相位 | 解向量 rel（spin-transform 后） | 算符 matvec rel |
|---|---:|---:|
| t=−1 only | **8.649e-07 PASS** | **1.12e-07** |
| x=−1,t=−1 | 2.155e-01 | 1.73e-01 |
| y=−1,t=−1 | 2.040e-01 | — |
| z=−1,t=−1 | 2.039e-01 | — |

xneg 的算符差**只出现在 x=0,22,23 三个面**（其余面 <1e-3），说明是边界
hopping 的 twist 表示问题，不是全局归一化/换基问题（tneg 的 matvec 一致
排除了 spin 基与质量口径）。

已排除：

1. 「hop sign」与「最后一片 link 取负」在 NumPy 上**逐位等价**（4^4×8 随机
   gauge、x 方向 rel=0.0）。整平面 link 取负等价于 Ω(x)=−1 的规范变换，
   因此 Clover 严格不变（`make_clover` maxabs diff 0.0）。
2. QUDA 默认 12/8-link reconstruction 假设 det=+1，−U 的 det=−1 会被重建
   破坏；空间相位时已强制 `QUDA_RECONSTRUCT_NO`（parameter_contract
   `reconstruct_spatial_twist=18`），但 xneg 仍差 0.215——**必要非充分**。
3. 单个平面错位（x=21/22/23）与两种棋盘格 parity 混合 twist 都不匹配
   QUDA matvec（rel 0.17–0.22）。

下一步（需要 GPU 作业）：identity gauge + 单个 link 的 −1，dump PyQUDA
`evenodd`/`loadGauge` 后 QUDA 实际使用的 gauge，逐 link 比对；或换用
`QUDA_RECONSTRUCT_NO` + 显式 full-site `LatticeGauge` 构造路径。

**报告口径**：t 方向相位可以写「QCU/QUDA 已闭环」；空间 x/y/z 相位不得写成
「已与 QUDA 一致」，只能写「两侧各自收敛但解/算符不一致，原因未定位」。

## 2026-12-20 新门面 vs QUDA 实测（`compare_new_facades.py`）

`pyqcu/testing/quda/compare_new_facades.py` 是独立角色 runner（`prepare` / `qcu` / `quda` /
`compare`，PyQCU 与 PyQUDA 分进程）：输入为确定性 SU(3) gauge + 规范场/fermion/色场
HDF5；`qcu` 角色在单 rank 跑 `pyqcu.stout_smear`（torch/cuda/kupl）、`pyqcu.matvec`
（torch/cuda/kupl）、`pyqcu.laplace_matvec`（三端）、`pyqcu.laplace_eigen`（三端）与
`pyqcu.mrhs`（torch Legacy-MG）；`quda` 角色用 PyQUDA 0.10.54（`backend="torch",
backend_target="hip"`，`QUDA_PATH=$HOME/quda-build/quda-install-full`）跑同输入
`GaugeField.stoutSmear`、`MatQuda`、`GaugeDirac.laplace`、`pyquda_utils.eigensolve.laplace3d`
与 `dirac.invert`。运行该角色必须经 `srun --mpi=pmix --ntasks=1`（直接 batch-step
python 不进入 Slurm task cgroup 会挂起）；`qcu` 侧同样用 srun。

**对齐口径（实测锚定）**：
- Wilson/Clover 算符：QUDA 自旋基 `{g_x,-g_y,g_z,g_5}` 与 PyQCU 不同；输入源与输出解
  必须同时乘/逆乘 4×4 `V`（`$MAIN/data/tmp/quda-pyqcu/t_dir_V_correct.json`），否则
  逐点比较会给出 O(0.6) 假阴性（本次 `matvec`/`mrhs` 已使用 `--spin-basis`）。
- `QUDA_KAPPA_NORMALIZATION` 与 PyQCU `I - kappa D` **直接同标度**；本次同输入 8³×16
  c128 实测 `matvec` 三端相对差 `5.9e-16…6.1e-16`（不乘 `(m+4)`）；`mrhs` 解差
  `9.5e-9…1.3e-8`（两侧 solver tol 1e-8，容差取 `4*solve_tol`）——旧套件
  `x_pyqcu=(m+4)x_quda` 只适用于 asymmetric normalization 历史路径，勿照搬。
- Laplacian：QUDA `M = 1 - (1/6)Σ`，PyQCU `L = 6M`；`laplace_matvec` 三端 `rel(L_p, 6L_q)`
  为 `1.0e-16…1.6e-16`。
- `laplace_eigen`：PyQCU 8³×16 c128 `n_conv=2,ncv=192,tol=1e-9` 收敛（本征值
  `1.510155416610, 1.542407628567`）；QUDA `laplace3d` 返回的 `M` 本征值乘 6 后与 PyQCU
  相对差 `2.24e-13`；QUDA 算子作用在原算符真残差 `4.4e-16`；三端结果一致
  （`kupl` `radiation` 差同量级）。`ncv=96` 时 8³×16 不收敛（残差 1e-5…3e-4），不能
  发布为 PASS。
- `stout_smear`：QUDA `stoutSmear(1,0.125,dir_ignore=4)` 与三端相对差
  `1.07e-14`（c128，8³×16）；SU(3) 协变/单位性保持通过。

**本次结果**（作业 `76188417` qcu/quda + 本地重跑 compare 角色；8³×16 c128）：
`comparison.json` 所有已执行组合 `status=PASS`：stout×3、matvec×3、laplace×3、
laplace_eigen×3、mrhs×3（2026-12-20 更新：根 `pyqcu.mrhs` 原生 `levels=1` 已接入，24/24 行全 PASS、0 SKIP；eig 门需 `--eig-tol 1e-11`；旧记录中 mrhs 仅 torch 时 kupl/cuda 登记 `skipped`，
不是 PASS）。对照入口与产物：
- runner：`pyqcu/testing/quda/compare_new_facades.py`
- 输入/输出/报告：`/work/home/ac9rhm6bgh/PyQCU/data/tmp/new-facades-compare/`
  （`inputs.h5`, `qcu/*.h5`, `quda/*.h5`, `comparison.json`, `compare.log`）
- 旧骨架 `compare_quda_reference.py` 的 CAPABILITY 表为历史记录；实际对照以本 runner 为准。

## 2026-12-20 CUDA 生产实测与性能非回退

- `pyqcu/testing/quda/production_cuda_l24.py`（真实 L24x64 LIME cfg 9950，4 rank
  grid 2x2x1x1，local 12x12x24x64，c128）：作业 76190548 **PASS**（16 s）：
  `stout_smear(cuda)` 0.0963 s、`matvec(cuda,batch=2)` 0.01338 s、
  `laplace_matvec(cuda,batch=2)` 0.000932 s（vs torch 同配置 rel 1.45e-16）、
  `laplace_eigen(cuda,n_conv=1,ncv=384,tol=atol=1e-5,max_iter=384)` 收敛
  λ=0.4128544801、true residual 8.08e-6、ortho 0.0、~0.93–1.06 s。
  过程 76190415（脚本形状错误）/76190533（ncv256 残差 2.22e-5 未过 1e-5 门）如实保留。
- `benchmark_new_facades.py` 最终 8³×16 c128 1 DCU 作业 76190534 **全 PASS**：
  facade/direct ratio stout 1.011/1.022/1.031（torch/kupl/cuda）、matvec
  1.024/1.089/1.018（native kernel-only 8.40/2.16 ms 仅参考）、laplace_matvec
  1.112/1.289/1.061；laplace_eigen torch facade 284.8 ms vs 同 gauge `tr_lanczos`
  737.3 ms（ratio 0.386）；kupl 702.2 ms、cuda 164.3 ms；mrhs 5.58 s vs 12.80 s
  （0.436）。同转换生产路径是 native direct 公平基线，kernel-only 单列不用于门控。
- 4-rank 小格综合门 76190161（grid4 2x2x1x1 / grid3 2x2x1）全部 PASS（含 7 项新根
  helper 多 rank 检查）；CUDA matvec 对 torch ~2e-16。
- 注意：L24 Torch `mrhs` 4 自旋源长作业 76188507 首源 1139.883 s/residual 4.82e-9，
  按用户算力额度指示取消，不写成完成；AC9R 上 torch/kupl 以多 rank 小格正确性+性能
  合理为准，CUDA 做生产实测。
