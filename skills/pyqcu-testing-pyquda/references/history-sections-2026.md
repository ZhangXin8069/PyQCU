## ⚠️ 2026-12-15 更正：现行昆山生产入口解向量同基，可直接逐点比对

针对 `pyqcu/testing/simple/mpi/solve_case.py`（PyQCU 原生 DCU）与
`pyqcu/testing/quda/benchmark_quda_lime_mpi.py`（PyQUDA 0.10.51 /
pyquda_utils 0.10.51.post26 + QUDA 1.1.0，Kunshan，`QUDA_KAPPA_NORMALIZATION`）
的真实 L24x64 LIME、raw point `[0,0,0,0]`、mass=-0.277、csw=1.160920226、
t=-1 实测，**默认（不加 `--spin-transform`）两侧 canonical
`[spin,color,x,y,z,t]` 解直接逐点一致**：

| dtype | rel L2 | rel max-abs | norm ratio (PyQCU/QUDA) | 两侧真残差 |
|---|---:|---:|---:|---|
| c64 | `2.6011805e-6` | `1.5028657e-7` | `0.9999999711` | `2.046e-7` / `8.206e-7` |
| c128 | `2.6883304e-8` | `5.2644594e-10` | `1.00000000005` | `3.272e-9` / `7.970e-9` |

证据：`data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c64_raw.json`、
`compare_c128_raw.json`（脚本 `refer/huzc/compare_solutions.py`；QUDA 解由
`benchmark_quda_lime_mpi.py --solution-output <path>.npy` 写出，因 PyQUDA venv
无 h5py；该 `.npy` 分支为 2026-12-15 新增）。**不要**对该入口加 `--spin-transform V`：实测会把解旋转成
`rel_l2=0.7118`（`V`）或 `1.4142`（离线对 QUDA 解应用旧 `S`），因为它已经同基。

因此，本页以下历史章节中的「必须用 V 同时变换源」「mass=-0.277 不能用于解向量
对照」「不要逐点比解向量 / 任何线性换基压不到 1e-6」「0.7316 差异是自旋基差异」
等结论**只适用于当时的历史套件/接口，已被当前路径的直接测量推翻**；下文保留
作为历史记录与反例，不得直接当作现行规则。当前验收口径：
`refer/huzc/bench_pyqcu_pyquda.py --solution-compare` +
`refer/huzc/compare_solutions.py`（默认阈值 c64 `relative_l2 <= 1e-4`、
c128 `<= 1e-6`，同时要求两侧严格真残差门通过）。旧
`pyqcu/test/quda_qcu.py::_SPIN_BASIS` 只属于旧/另一条 PyQUDA 接口路径，
不要套到 `benchmark_quda_lime_mpi.py` 输出上。
本轮验收（2026-12-15）验证作业脚本：`refer/huzc/run_kunshan_solution_verify.sh`
（core24/core32/r2/matrix24_{raw,stout}/matrix32_{raw,stout}，支持 `CELLS`/`QCONFIG`/
`DCONFIG` 定向补跑）与 `_l48.sh`（L48 8-rank grid [2,1,1,4]，bicg/mg 分组）；逐组
结果、严格门失败/缺失臂与磁盘迁移见 `docs/kunshan_pyquda_pyqucu_benchmark.md`
§6.7 和 `logs/kunshan-v20261215.txt`。
最终验收汇总（2026-12-15）：累计 103 对逐点达标 99/103，主验收 best 对 **36/36 PASS**；4 个 stout 非 best 诊断对超阈，严格门未通过/缺失臂见任务书 §6.7。

## c64/c128 精度极限与 tol 选取（2026-12-03 实测）

**先读这一段，否则会设错 tol**：c64 的 QUDA BiCGStab **达不到 1e-8**。把 c128 的
`--tol 1e-8` 直接套给 c64，结果不是"精度高一点"，而是**打满 2000 次迭代后判 FAIL**。

### 一句话结论

| dtype | 可达地板（相对真残差） | tol 硬下限 | 推荐 tol | 设错 tol 的后果 |
|---|---|---|---|---|
| c64 | **8.11e-08**（0.68 ε） | **≥ 1e-7** | **1e-6**（脚本默认） | `tol<1e-7` → 打满 max-iter、FAIL |
| c128 | **1.43e-16**（0.64 ε），最深见 5.10e-17（0.23 ε） | ≥ 1e-15 | 1e-10 ~ 1e-12 | `tol<1e-15` → 打满 max-iter、FAIL |

**c64 不要设 tol < 1e-7。** 这不是保守，是 `QUDA_SINGLE_PRECISION` 的 ε 地板。

### 口径前提：`true_res` 是相对量，不是绝对量

读源码前最容易搞错的一条。`lib/inv_bicgstab_quda.cpp:376`：

```cpp
param.true_res[i] = sqrt(r2[i] / b2[i]);   // = ||r|| / ||b||
```

`single` 模式下 `r2 = ||b-Ax||`、`b2 = ||b||`。所以报告里的 `true_res` /
`true_res_max` 已经是**归一化过的相对残差**，可直接和 `tol`、和 `eps` 比。

由此，任务书里"真残差 ≈ 常数 × eps × ||b||"与下文"rel_res ≈ 常数 × eps"
是**同一件事**（同乘 `||b||`，常数相同）。本页所有地板数字都是相对量。

本配置的 RHS 是 seed 2026 的全局高斯源，`||b|| = 4608.96`（`4*3*24³*64` 个
复分量，每分量 `E|x|²=2`），供需要绝对量时换算：

| 量 | c64 | c128 |
|---|---|---|
| `eps` | 1.1920929e-07 | 2.220446e-16 |
| `eps*‖b‖` | 5.494e-04 | 1.023e-12 |
| 相对地板 | 8.1073e-08 | 1.4299e-16 |
| 换算绝对地板 | 3.737e-04 | 6.591e-13 |

### A. c64 tol 扫描（作业 74775366）

真实 LIME `beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`（sha256 `a49773fa…`）、
`--lat 24 24 24 64 --grid 1 1 1 1 --solver bicgstab --max-iter 2000 --warmups 0
--repeats 1 --seed 2026`，一个作业内串行跑完：

| tol | 收敛 | 迭代 | 实际真残差（相对） | 残差/eps32 | wall |
|---|---|---|---|---|---|
| 1e-4 | PASS | 11 | 6.806e-05 | 570.9 | 0.133 s |
| 1e-5 | PASS | 14 | 8.214e-06 | 68.9 | 0.160 s |
| 1e-6 | PASS | 18 | 3.916e-07 | 3.29 | 0.193 s |
| 5e-7 | PASS | 18 | 3.916e-07 | 3.29 | 0.191 s |
| **1e-7** | **PASS** | **22** | **8.845e-08** | **0.74** | 0.228 s |
| 1e-8 | **FAIL** | 2000（打满） | **8.107e-08**（停住） | 0.68 | 18.09 s |

- `tol=1e-6` 与 `tol=5e-7` 的迭代数**和**真残差**逐位相同**
  （`3.915899856794827e-07`），这是 BiCGStab reliable-update 的量化粒度
  （`inv_bicgstab_quda.cpp:73-77` 的 `reliable()`），不是巧合。所以"把 tol 从
  1e-6 收紧到 5e-7"**不产生任何精度收益**。
- `tol=1e-8` 打满 2000 迭代后残差停在 `8.107e-08`，比 1e-7 那行的 `8.845e-08`
  **只低了 8%**——已经压到地板，再收紧 tol 只烧时间（18 s vs 0.23 s，**79×**）。

### B. c128 tol 扫描（作业 74775366 + 74775644）

| tol | 收敛 | 迭代 | 实际真残差（相对） | 残差/eps64 |
|---|---|---|---|---|
| 1e-8 | PASS | 23 | 6.005e-09 | 2.70e+07 |
| 1e-9 | PASS | 26 | 7.210e-10 | 3.25e+06 |
| 1e-10 | PASS | 29 | 6.527e-11 | 2.94e+05 |
| 1e-11 | PASS | 32 | 9.799e-12 | 4.41e+04 |
| 1e-12 | PASS | 35 | 9.781e-13 | 4.40e+03 |
| 1e-13 | PASS | 38 | 6.062e-14 | 2.73e+02 |
| 1e-14 | PASS | 41 | 6.432e-15 | 28.97 |
| **1e-15** | **PASS** | **44** | **5.564e-16** | **2.51** |
| 1e-16 | **FAIL** | 2000（打满） | **1.430e-16**（停住） | 0.64 |
| 1e-17 | FAIL | 2000（打满） | 5.103e-17 | 0.23 |

- 每收紧一个数量级**稳定 +3 迭代**（23→26→29→32→35→38→41→44），
  `(44-23)/7 = 3.0`，非常规整。
- `1e-13` / `1e-14` / `1e-15` 三档**全部 PASS**，但 `1e-16` / `1e-17` 打满 2000 迭代。
  地板落在 `1e-15` 与 `1e-16` 之间，`tol=1e-16` 时停在 `1.43e-16`。
- c128 不存在 c64 那种"收紧 10× 零收益"的平台——直到 1e-15 都还在跟 tol 走。

### C. 地板 vs 理论量级：两个精度的常数**一致**，属正常精度极限

判据是同一条：`rel_res_floor ≈ C · eps`。

| dtype | 实测地板 | `eps` | **C = 地板/eps** |
|---|---|---|---|
| c64 | 8.1073e-08 | 1.1920929e-07 | **0.680** |
| c128 | 1.4299e-16（tol=1e-16 打满） | 2.220446e-16 | **0.644** |
| c128 | 5.1032e-17（tol=1e-17 打满） | 2.220446e-16 | 0.230 |

**c64 的 C=0.68 与 c128 的 C=0.64 几乎相同**（c128 更深的 1e-17 档到 0.23，
因为此时残差已接近 `||b||` 双精度表示的绝对下限，继续收紧只是噪声）。

这正是"真残差由**一次**舍入决定"的签名：算符作用一遍 + 相减一次的相对误差
就是 ~ε，所以残差不可能低于 ~ε。两个独立精度落点一致（0.68 / 0.64），说明
这条地板是**浮点本身的性质，不是实现缺陷**。

任务书的判据：*"若 c64 下限 ≈ 8e-08，而 eps32*||b|| 量级相当，则属正常精度极限"*
——**满足**。相对口径下 `eps32 = 1.19e-7`，实测 `8.11e-08` 是它的 0.68 倍，
即**低于**一个 ε；换成绝对口径 `3.74e-04` 对 `eps32*||b|| = 5.49e-04`，比值同为 0.68。

- 若实现有问题，C 会是 10²~10⁴ 量级（例如残差只用单精度算、或真残差探针
  本身有 bug）。实测 C<1 且两精度一致 → **判定为正常精度极限**。
- 旁证：PyQCU 侧同配置 c64 真残差 `3.98e-07`、c128 `7.63e-09`，与 QUDA 的
  `3.92e-07` / `6.01e-09` 同量级，没有"某一侧明显更差"的迹象。

### D. 推荐 tol 选取规则

**硬性规则（照抄即可）**

1. **c64：`tol` 必须 ≥ 1e-7，推荐 1e-6。** `tol ≤ 1e-8` 是**必然 FAIL**，不是"可能不收敛"。
2. **c128：`tol` 必须 ≥ 1e-15，推荐 1e-10 ~ 1e-12。**
3. **不要把 c128 的 tol 套给 c64。** 这是本页存在的唯一原因。
4. 收紧 tol 前先问"有没有收益"：c64 从 1e-6 收到 5e-7 收益**为零**（逐位相同）；
   从 1e-6 收到 1e-7 只赚 4.4×（3.92e-07 → 8.85e-08），代价是迭代 18→22。
5. 配置侧的对应项是 `pyqcu/test/policy.py::RESIDUAL_GATES`，不是这里的 `--tol`。

**推荐工作点**

| 用途 | dtype | tol | 依据 |
|---|---|---|---|
| 日常 / 默认 | c64 | 1e-6 | 18 it，离地板 4.8×，稳健 |
| 要尽量准（仍单精度） | c64 | 1e-7 | 22 it，离地板仅 1.09×，**贴地板跑，不稳健** |
| 性能对照 | c64 | 1e-5 | 14 it，与历史基线对齐 |
| 日常 / 默认 | c128 | 1e-10 | 29 it，离地板 7.0e5× |
| 要接近机器精度 | c128 | 1e-13 | 38 it，离地板 7.0e2× |

注意 `tol=1e-7` 那次 PASS 是**单次实测**，achieved `8.845e-08` 只比 tol 低 13%，
离地板 `8.107e-08` 也只有 9% 余量。它是"能过但没余量"的工作点，不宜作默认。

### E. 与 `2048*eps32` 验收门（`2.4414e-4`）的关系

两者是**不同东西**，混用是本页要防的第二个坑：

- **`tol`** = 求解器的**停止准则**（传给 `QudaInvertParam.tol`）。
- **`2048*eps32 ≈ 2.4414e-4`** = 验收门的**上限**（`max(atol, 2048*eps32)`），
  出现在 `README`、`docs/{en,zh}/{performance,solvers,troubleshooting}.md`、
  `pyqcu/testing/simple/mpi/test_cuda_quda_matrix.py:28` 的 `ACCEPTANCE`。
  它是"能接受的最差结果"，**不是**你该设的 tol。

**数量关系（c64，本配置实测）**：

```
验收门 2048*eps32      = 2.4414e-04
c64 实测地板            = 8.1073e-08
门 / 地板               = 3011×          <- 门只在"地板之上 3 个数量级"处兜底
c64 实测地板 / 门       = 3.32e-04
```

所以：

- 门**非常宽松**：任何正常收敛的 c64 solve 都轻松过门（1e-6 → `3.92e-07`，
  比门低 623×）。门防的是"根本没收敛 / 残差口径算错"，不防"精度不够"。
- **门不能当 tol 用**。门是"最差可接受"，不是"目标"。实测 `tol=1e-4` 已只需
  11 it（真残差 `6.81e-05`，仍低于门 3.6×）；按此单调趋势，`tol=2.4414e-4`
  会在 **≤11 it** 停下（该档未实测，属外推）。解会明显更糙，且"PASS 毫无信息量"。
- **门的 2048 是"累积舍入步数"的经验放大系数，不是实测地板**。实测 C≈0.68
  说明单次舍入已到 ~ε，2048 是给它留的保守余量（`2048/0.68 ≈ 3011`）。
  这与 `docs/qcu_l24_solver_timing_20261111.md` 的"`2.44140625e-4` 不是经验常数，
  而是 `eps(float32) × 2048`"一致，**本次测量为它补上了实测地板这一端**。
- **`RESIDUAL_GATES`（`pyqcu/test/policy.py`）与 tol 的对应**：c64
  `solve=1e-3` / `native_solve=2e-4`；c128 `solve=1e-6` / `native_solve=1e-8`。
  c64 的 `2e-4` 与 `2048*eps32=2.4414e-4` 同量级，是刻意的；c128 的 `1e-8`
  比 c128 地板（1.4e-16）高 7 个数量级，同样只是兜底。

⚠️ **绝对量口径的陷阱**：c64 地板换算成绝对量是 `3.74e-04`，**大于**门
`2.4414e-04`。如果谁把绝对残差直接和 `2.4414e-4` 比，会得到"明明收敛了却超门"
的假警报。门与 `true_res` 都是**相对量**，必须同口径比（见上面的源码行）。

### 复现

```bash
sbatch data/tmp/slurm/quda-lime-precision-limit.sbatch     # c64 六档 + c128 1e-8..1e-12
sbatch data/tmp/slurm/quda-lime-precision-c128-deep.sbatch # c128 1e-13..1e-17
```

两个脚本都是**一个作业内串行**跑完所有 tol（`--warmups 0 --repeats 1`），
每个 tol 单独写 `data/tmp/quda-lime/precision-limit/quda_<dtype>_tol<tol>.json`。
作业 74775366 的全部 12 个 tol 都是 rc=0；该作业 `sacct` 显示 FAILED 是因为脚本
末尾一句 `grep "$SLURM_JOB_LOG"` 在 `set -u` 下踩了未定义变量（**在 12 个 run 全部
成功之后**才触发），已修掉，与数值无关。

⚠️ **DTK 环境下的 MPI 启动坑**（首次提交作业 74775296 **全军覆没**得到 rc=134）：
OpenMPI 的 UCX cuda transport 在 `MPI_Init` 里 abort——

```
libuct_cuda.so -> cuDeviceGetAttribute(124)
[ERROR] The enumeration passed in is invalid ... Fun: CUdevice_attributeTohipDeviceAttribute, para: 124
```

连 `python -c "import pyquda"`（含 mpi4py）都会挂，**和本次数值无关**。规避见
`cuda-only3.sbatch`，两个脚本都已带：

```bash
export UCX_TLS=self,tcp UCX_MEMTYPE_CACHE=n
export OMPI_MCA_pml=ob1 OMPI_MCA_osc=pt2pt
```

单 rank 下 transport 不影响数值（同 CLI 的地板与历史作业 74770676 逐位一致）。


## ✅✅ 严格可比 QUDA 基线（2026-12-03 17:09–17:2x，**一节定音**）

> 作业 `74810860`（-cuda 口径，6 组）、`74811149`（CPU 配额判别）、
> `74811188`（UCX 判别，4 档）、`74811254`（精细口径，6 组）。
> 全部 `PASS`、`rc=0`；脚本
> `data/tmp/slurm/{quda-baseline-strict,quda-baseline-fine,quda-strict-cpu4,quda-strict-ucx}.sbatch`，
> 报告 `data/tmp/quda-lime/strict/quda_{strict,fine}_<N>r_tol<tol>_c128.json`。

### 为什么要有这一节

本节之前，一卡一 rank 在**同一个 skill 里有两套互相矛盾的数字**（0.630/0.400/0.348 与
0.630/0.383/0.238），差异被归因为"节点不同 / 负载不同"。**本轮实测证明了两者都不是主因**：
差异来自 `UCX_MODULES` 的取值——`-cuda`（env.sh 的默认值）会让 UCX 的**全部可选模块**
都不加载，包括单节点最关键的 `cma`（共享内存传输）。详见下面「UCX 才是 0.348 vs 0.238 的真因」。

### 固定条件（6 组共用，全部实测）

| 项 | 值 |
|---|---|
| 节点 | **`c10r4n10`**（`--nodelist` 固定；`TRES=cpu=8,mem=28000M,node=1,billing=8,gres/dcu=4`） |
| gauge | `~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`（sha256 `a49773fa…df4294b`） |
| CLI | `--dtype c128 --solver bicgstab --max-iter 2000 --warmups 2 --repeats 3 --seed 2026` |
| 并行 | `--gres=dcu:4 --ntasks=4 --cpus-per-task=2`，`srun --mpi=pmix --ntasks=N --cpus-per-task=2 --kill-on-bad-exit=1` |
| 绑定 | **不加 `--gpu-bind`、不设 `CUDA_VISIBLE_DEVICES`**（每 rank 看到 4 张卡，`device = local_rank`） |
| tol | 同时测 **1e-6（PyQCU 口径）与 1e-8（QUDA 历史口径）** |

### A. 主表（`UCX_MODULES=-cuda`，= `~/env.sh` 默认值，复现历史 0.630/0.400/0.348）

| ranks | tol | iters | true_res | setup (s) | solve (s) | 强扩展 | s/iter |
|---|---|---|---|---|---|---|---|
| 1 | 1e-6 | 18 | 3.000783228e-07 | 0.1158 | 0.4961 | 1.00× | 0.02756 |
| 2 | 1e-6 | 18 / 18 | 3.000783223e-07 | 0.2420 | 0.3161 | 1.57× | 0.01756 |
| 4 | 1e-6 | 18 × 4 | 3.000783224e-07 | 0.2336 | 0.2784 | 1.78× | 0.01547 |
| 1 | 1e-8 | 23 | 6.005009196e-09 | 0.1157 | **0.6307** | 1.00× | 0.02742 |
| 2 | 1e-8 | 23 / 23 | 6.005009182e-09 | 0.2438 | **0.4011** | 1.57× | 0.01744 |
| 4 | 1e-8 | 23 × 4 | 6.005009142e-09 | 0.2332 | **0.3521** | 1.79× | 0.01531 |

solve 样本（max-rank，warmups 已排除）：1e-8 档 1r `[0.6317, 0.6307, 0.6305]`、
2r `[0.4011, 0.4010, 0.4037]`、4r `[0.3515, 0.3623, 0.3521]`。

设备内存（QUDA `endQuda` 自报，**每 rank**）/ pinned host：
1r `2713.0 / 45.6 MiB`、2r `1605.3 / 216.0 MiB`、4r `940.5 / 216.0 MiB`（与 tol 无关）。

### B. 推荐生产评据表（`UCX_MODULES=cma,ib,rdmacm`，复现历史 0.630/0.383/0.238）

| ranks | tol | iters | true_res | setup (s) | solve (s) | 强扩展 | s/iter |
|---|---|---|---|---|---|---|---|
| 1 | 1e-6 | 18 | 3.000783228e-07 | 0.1157 | 0.4960 | 1.00× | 0.02756 |
| 2 | 1e-6 | 18 / 18 | 3.000783223e-07 | 0.2284 | 0.3022 | 1.64× | 0.01679 |
| 4 | 1e-6 | 18 × 4 | 3.000783224e-07 | 0.1658 | **0.1861** | **2.67×** | 0.01034 |
| 1 | 1e-8 | 23 | 6.005009196e-09 | 0.1155 | 0.6310 | 1.00× | 0.02743 |
| 2 | 1e-8 | 23 / 23 | 6.005009182e-09 | 0.2144 | 0.3848 | 1.64× | 0.01673 |
| 4 | 1e-8 | 23 × 4 | 6.005009142e-09 | 0.1683 | **0.2370** | **2.66×** | 0.01031 |

设备内存与 A 表逐位相同（`2713.0 / 1605.3 / 940.5 MiB`）；`gflops` 也相同
（1e-8 档 `103.86 / 104.26 / 104.65`，1e-6 档 `81.22 / 81.52 / 81.83`）。

**两组 tol 的区别只在迭代数与残差，不在每迭代耗时**：1e-8 档 18→23 it
（+27.8% 迭代），solve 0.4961→0.6307（+27.1%），`s/iter` 差异 < 1%。

### UCX 才是 0.348 vs 0.238 的真因（作业 `74811188`，同节点同 CLI 串行 4 档）

| 档 | `UCX_MODULES` | LD 去 DTK cuda | 4r solve (s) | s/iter |
|---|---|---|---|---|
| D1 | **`-cuda`**（env.sh 默认） | 否 | 0.3514 | 0.01528 |
| D2 | **`cma,ib,rdmacm`** | 否 | **0.2363** | **0.01027** |
| D3 | `all` | 是 | **0.2363** | 0.01027 |
| D4 | `all` | 否（负对照） | **`rc=134` abort** `para: 124` | — |

- **D2 与 D3 逐位相同（0.2363）**，D1 慢 **1.49×**。三档 `iterations` 都是 23、
  `true_res` 都是 `6.005009142e-09`，所以慢的是**通信**，不是数值。
- 根因是 `UCX_MODULES` 的语法：**只有负项时正项列表为空 → 所有可选模块都不加载**
  （见 `pyqcu-env-ac9r` 的「解法 A」表）。对 1 rank 无影响（1r 两组都是 0.630 s），
  对 2/4 rank 因为丢了 `cma`（单节点共享内存）而显著变慢。
- D4 同时证明 abort 根因仍在：`libuct_cuda.so.0` → `cuDeviceGetAttribute(para: 124)`。

**结论（写作业时的取舍）**：

| 用途 | `UCX_MODULES` |
|---|---|
| 跨节点 / 要最高多 rank 性能 | **`cma,ib,rdmacm`**（正项列表，禁 cuda 的最优写法） |
| 只求单节点能跑通、与历史 0.400/0.348 对齐 | `-cuda`（env.sh 默认，无需改动） |

⚠️ **写进作业里只需一行**（`${VAR:-default}` 保留调用方设置，覆盖 `env.sh` 的默认）：
`export UCX_MODULES=cma,ib,rdmacm`。

### CPU 配额不是原因（作业 `74811149`，负结果也要记）

历史 0.239 s 那组（`quda-multicard4` / `74774013`）用 `--cpus-per-task=4`（16 核），
本次严格基线用 `2`（8 核）。同节点同 CLI 只改配额实测：
2r `0.4013`（vs 0.4011）、4r `0.3497`（vs 0.3521）——**CPU 配额对 solve 无可测量影响**，
所以 0.239 vs 0.352 的差异不能归给 CPU 核数。

### 与历史数据的逐项对账

| 历史值 | 来源 | 本次 | 判定 |
|---|---|---|---|
| 1r `0.630` s | 两套历史共有 | `0.6307`（-cuda）/ `0.6310`（fine） | ✅ 一致（+0.1% / +0.2%） |
| 2r `0.400` s | `quda_bicgstab_2r_ucx`（`74783590`，`-cuda`） | `0.4011` | ✅ 一致（+0.3%） |
| 4r `0.348` s | `quda_bicgstab_4r_ucx`（`74783590`，`-cuda`） | `0.3521` | ✅ 一致（+1.2%） |
| 2r `0.383` s | `quda_bicgstab_2r_fin`（`74774013`，UCX 全模块） | `0.3848` | ✅ 一致（+0.5%） |
| 4r `0.238` s | `quda_bicgstab_4r_fin`（`74774013`，UCX 全模块） | `0.2370` | ✅ 一致（−0.4%） |

**五组历史数字全部复现到 ≤1.2%**，且差异方向可用 `UCX_MODULES` 单独解释。
即：**没有"节点不同 / 负载不同"的成分**——两套历史数据的差异 100% 来自 UCX 配置。
`setup` 列跨会话波动较大（0.168~0.282 s，读 509 MB LIME + 建 clover，受 page cache 影响），
**不要用 setup 做判据**。

### 关键判据

1. **4 rank 仍然比 1 rank 快，两种口径都是。** `-cuda` 口径 1.79×、精细口径 **2.66×**
   （tol=1e-8；tol=1e-6 分别是 1.78× / 2.67×）。→ **机器本身没有问题**，
   多卡强扩展在同一节点上正常工作，PyQCU 的多 rank 劣化不能归咎于机器。
2. **每迭代耗时（`solve / iters`）是与 PyQCU 对比最公平的指标**（消掉迭代数差异）：

   | ranks | QUDA `-cuda` | QUDA 精细 | PyQCU（`atol=1e-6`，调用方提供） |
   |---|---|---|---|
   | 1 | 0.02756 s | 0.02756 s | **0.01560 s**（0.2807 / 18 it） |
   | 2 | 0.01756 s | 0.01679 s | **1.20 s**（21.6 / 18 it） |
   | 4 | 0.01547 s | **0.01034 s** | **1.64 s**（29.6 / 18 it） |

   → **PyQCU 1 rank 每迭代比 QUDA 快 1.77×**（0.02756 / 0.01560），但 2 rank
   慢 **68.3×**、4 rank 慢 **106.3×**（精细口径下更差：4r 1.644 / 0.01034 = 159×）。
   这说明退化是**PyQCU 的 MPI 路径**引入的，不是硬件的、也不是算符的。
   （PyQCU 的 2r/4r 数字来自调用方，本页**未**复测，标注为未验证。）
   ⚠️ 注意 4 rank 的劣化比 2 rank 更重（68× → 106×），即**随 rank 数单调恶化**，
   这与"通信量/同步次数随 rank 增长"一致，与"固定开销"不一致。

### 复现

```bash
sbatch data/tmp/slurm/quda-baseline-strict.sbatch   # 74810860  A 表（-cuda）
sbatch data/tmp/slurm/quda-baseline-fine.sbatch     # 74811254  B 表（cma,ib,rdmacm）
sbatch data/tmp/slurm/quda-strict-ucx.sbatch        # 74811188  D1–D4 判别
sbatch data/tmp/slurm/quda-strict-cpu4.sbatch       # 74811149  CPU 配额负结果
```

## ✅ 一卡一 rank 强扩展实测（2026-12-03，历史数据，口径已由上节解释）

> ⚠️ 下述条件里的 `srun --gpu-bind=per_task:1` **不是推荐做法**
> （它让每 rank `device_count=1`，靠 local_rank 命中唯一卡；见本页
> 「⚠️ 判据陷阱」）。上节的严格基线用**不加 `--gpu-bind`** 的标准做法重测过，
> 数字与本节一致（0.630 / 0.3848 / 0.2370 vs 0.630 / 0.383 / 0.238），
> 差异来自 `UCX_MODULES` 而不是 `--gpu-bind`。

条件：L24×64 真实 LIME、c128、QUDA Clover BiCGStab、`--tol 1e-8`、
`--gres=dcu:N --ntasks=N`、`srun --gpu-bind=per_task:1`、
**不设** `QUDA_ENABLE_MPS`、**不传** `--allow-shared-device`。

| rank | grid | 迭代 | 真残差 | solve wall | 强扩展比 |
|---|---|---|---|---|---|
| 1 | `1 1 1 1` | 23 | 6.005e-09 | 0.630 s | 1.00× |
| 2 | `2 1 1 1` | 23 | 6.005e-09 | 0.383 s | **1.65×** |
| 4 | `4 1 1 1` | 23 | 6.005e-09 | **0.238 s** | **2.65×** |

**正确性**：1/2/4 rank 的**迭代数与真残差完全相同**（23、6.005e-09），
说明 MPI 格点分域正确、结果与分区无关。

**设备绑定证据**（4 rank，`--gres=dcu:4`）：

```
TRES=cpu=16,mem=56000M,node=1,billing=16,gres/dcu=4
PROBE rank=0 pci=0000:04:00.0  rank=1 pci=0000:26:00.0
PROBE rank=2 pci=0000:43:00.0  rank=3 pci=0000:63:00.0
```

每个 rank `visible_device_count=1`，**PCI 总线各不相同** → 确实 4 张物理卡。

**⚠️ 判据陷阱**：`srun --gpu-bind=per_task:1` 会把每个 rank 的
`CUDA_VISIBLE_DEVICES` 都写成 `"0"`（相对编号），所以**不能靠这个字符串
是否相同来判断绑定成败**，必须看 PCI 地址
（`torch.cuda.get_device_properties(i).pci_bus_id` 或 hip 等价）。

**与"单卡多 rank"的口径区分**：此前用 `QUDA_ENABLE_MPS=1` + 折叠 device 得到的
1/2/4 rank 结果（解一致到 4.03e-16）验证的是**共享设备**，是测试便利；
上面这张表才是**生产拓扑**。

### PyQCU CUDA 侧对照（同输入）

| 项 | PyQCU CUDA | QUDA |
|---|---|---|
| 迭代 | 18 | 23 |
| solve | 0.281 s | 0.630 s |

**不可直接比**：PyQCU 侧无真残差门（报告自述 `convergence is conservatively
inferred from iterations < max_iter`），QUDA 侧是 `compute_true_res=1` 实测。
公平比较需先给 PyQCU 侧加独立真残差核算。


## 🔍 解向量 rel_diff=0.73 的根因：已定位到 Wilson 项（2026-12-03 诊断）

三轮排除后的决定性证据（`data/tmp/quda-pyqcu/diag_operator_gates.json`、
`diag_is_permutation.json`）：

### 已排除的假说

| 假说 | 检验 | 结果 |
|---|---|---|
| 归一化（2κ） | 解范数比 | 1.000028 → **排除** |
| 置换 / 布局 | T1：400 个抽样置换 | `best_cos_max = 0.881`、`frac_gt_090 = 0.0` → **无任何置换能降到 0.1 以下** |
| parity 重排 | T2 | identity 0.7316，parity-major 反而 1.414 → **排除** |
| 近奇异 | `mass=+0.1`（κ=0.1219 < κ_c） | 仍不一致 → **不充分** |
| clover 项 | `801_clover_norm_unit_gauge = 0.0`<br>`803_clover_g5_symmetry = 0.0`<br>`803_clover_hermiticity = 0.0` | **clover 三项全部正确** |

### 已定位的缺陷

| 检验 | 数值 | 判定 |
|---|---|---|
| `802_gamma5_hermiticity` | **0.6645** | γ5 厄米性**不成立** |
| `802_wilson_piece` | **0.6694** | **Wilson 项**是缺陷来源 |

**结论：PyQCU 的 CUDA/C++ 侧 Wilson dslash 与 QUDA 不一致，clover 项一致。**

### 这解释了先前所有现象

- 两侧都"收敛"（因为 clover 主导近对角部分，求解器能收敛到各自算符的解）
- 解范数几乎相同（Wilson 项的差异是**方向性**的，不改变范数）
- 时空剖面吻合（差异在每个格点的自旋结构里，不在幅度上）
- `A_pyqcu · x_quda` 残差 0.623（Wilson 项不同，所以互相不是解）

### 下一步

1. 在**单位 gauge** 下逐项比对 Wilson dslash：`A_pyqcu · v` vs `A_quda · v`，
   对同一个 `v`，看差在哪个自旋分量、哪个方向。
2. 重点查：γ 矩阵符号约定、前向/后向 hop 的系数、`(1±γμ)/2` 投影符号。
3. **注意**：`HopPhase` 接线改动刚完成且未实测，先确认它的周期路径
   （`hop_signs_trivial` → `<T,false,false>`）与改动前逐位相同，排除新引入的问题。


## 🕰️ 历史结论（2026-12-03，旧对比路径）：`S = V ≠ I`；**已被 2026-12-15 当前生产入口直接测量推翻，见本页顶部更正**

<details open><summary>本节是 0.7316 的最终结论，<b>取代</b>下面「不是自旋基差异」那一节</summary>

下面那一节的推理有一处关键漏洞：它拿 `pyquda.gamma.DeGrandRossiMatrix` **常量表**去对
`pyqcu.lattice.gamma`，两者确实逐元素差 `0.0`。但 **QUDA 的 Wilson dslash 根本不查这张表**。

### 决定性测量（公式无关，不再猜 hop 系数）

`data/tmp/quda-pyqcu/t_dir_full_matrix.py`（DCU 作业 **74786637**，单位规范，
lat=`(4,6,8,10)` 四个方向长度互不相同，`csw=0`，字段往返 `rel = 0.0`）：

对每个方向 μ、每个自旋基矢 `e_s`，施加 QUDA 的 `mat()` 到 delta 源，读回 `X±μ` 处
的**完整 4×4 矩阵**（不是单个分量）：

```
D[X+μ]/(−κ) = 1 + A_μ        D[X−μ]/(−κ) = 1 − A_μ

A_x = γ_x^DR    A_y = −γ_y^DR    A_z = γ_z^DR    A_t = γ5 = diag(+1,+1,−1,−1)
```

（符号约定：探针按 `F[s_in, s_out]` 存（行=源自旋），故 `A = F̂ᵀ − I`，
后向读回 `A = 1 − B̂ᵀ`；两条读法逐位一致，`|F-read − B-read| = 0.00e+00`，
`F + B + 2κ·I` 最大元 `0.00e+00`。）

`{A_μ}` 是**合法 Clifford 集**：`max‖{A_a,A_b} − 2δ_ab‖ = 0.00`、厄米 `0.00`、`A²=I` `0.00`。

### 为什么 γ_y / γ_t 会不同——QUDA 源码

`/work/home/ac9rhm6bgh/quda`：

* `include/gamma.cuh` 的 `Gamma<basis,dir>` **确实**按 `QUDA_DEGRAND_ROSSI_GAMMA_BASIS`
  返回 DR 矩阵（和 PyQCU 一致）。所以「声明 DR 基」这条没错。
* **但 Wilson dslash 不用它**。`include/kernels/dslash_wilson.cuh::applyWilson` 调的是
  `include/color_spinor.h` 里手写的 `ColorSpinor<Nc,4>::project(dim,sign)` /
  `reconstruct(dim,sign)`，**完全不读 `gamma_basis`**。把这两个函数转录成 numpy
  （`t_dir_internal_gamma.py`），算 `reconstruct∘project`：

```
d=0,1,2: 1 + γ^DR_d          （max|diff| = 0.0）
d=3:     1 + diag(1,1,−1,−1) （= 1 + γ5，max|diff| = 0.0）  ← 用 γ5，不是 DR 的 γ_t
```

> 注：上表的 d 是 `color_spinor.h` 的 `dim` 参数。**直接**转录用 d 轴对齐时得到的是
> `{γ_x, γ_y, γ_z, γ5}`，而实测（`t_dir_full_matrix.py`）给出 `{γ_x, −γ_y, γ_z, γ5}`
> ——即 **y 还多一个负号**。两者都是合法 Clifford 集，差别只在约化约定；
> **实测的 `{γ_x, −γ_y, γ_z, γ5}` 才是与真实求解数据一致的集合**
> （`t_dir_candidates.py`：只有它使残差塌到 7.6e-9，其它两个候选停在 6.4e-1）。
> 所以以**实测集**为准，源码读数作为机制佐证。

> `dslash_wilson.cuh` 里的 `fwd_coeff_3 / bwd_coeff_3`（`d<3 ? 1 : fwd_coeff_3`）
> 只是 distance preconditioning（`Arg::distance_pc` 为假时恒为 1.0），**与 t 方向约定无关**，
> 已排除。`DSLASH_4D/DSLASH_3D` 宏在本仓库不存在。
> 也已确认 `Dirac::checkParitySpinor`（`lib/dirac.cpp:105`）只对 `QUDA_UKQCD_GAMMA_BASIS`
> 报错，**不做任何基转换**——所以 DR 声明的字段是原样进内核的。

### 定量闭环：`A_quda = V A_pyqcu V⁻¹`（残差 = PyQCU 自身残差）

`{A_μ}` 是合法 Clifford 集 ⇒ 存在 `V` 使 `V γ_μ^DR V⁻¹ = A_μ`。`t_dir_V_correct.json`：

```
64×16 SVD：零空间 1 维        残差 max|V γ_DR − A V| = 4.2e-16
cond(V) = 1.000000            ‖V V† − I‖ = 6.7e-16   （酉）

√2 · V = [[ 0, +1,  0, +1],
          [-1,  0, -1,  0],
          [ 0, +1,  0, -1],
          [-1,  0, +1,  0]]        （元素全为 0 或 ±1；V 是实正交 × 1/√2）
```

（`V` 只定义到一个复标量 —— 零空间 1 维，归一化不唯一；上式是除掉全局相位后的代表。）
落盘文件是 `data/tmp/quda-pyqcu/t_dir_V_correct.json` 的 `V`（含一个全局相位
`(0.6821+0.1863i)·√2`，同样有效）。

`data/tmp/quda-pyqcu/t_dir_candidates.py`（DCU 作业 **74787050**，真实 L24x64 LIME，
`csw=1.160920226`，`QUDA_CLOVER_WILSON_DSLASH`，c128——**不是**单位规范玩具）：

| 候选 | `‖A_q(T x_p) − T b‖/‖T b‖` |
|---|---|
| identity | 5.723859e-01 |
| **`V`（本结论）** | **7.625932e-09** ✅ |
| `V†` | 6.380905e-01 |
| 随机 4×4（对照） | 5.939932e-01 |
| QUDA 自解 yardstick `A_q(x_quda) vs b` | 4.611494e-09 |

`7.625932e-09` **就是 PyQCU 自己的真残差 `7.625931887662035e-09`**（`comparison_c128.json`）。
即

```
A_quda (V x_pyqcu) ≡ V b        到 PyQCU 的收敛精度
⇒ A_quda = V A_pyqcu V⁻¹        精确成立（含 clover、含真实规范场、全 L24x64）
```

### 是否近简并 / 解选取问题？（D，已排除）

`data/tmp/quda-pyqcu/t_dir_degeneracy.json`（CPU，4^4 单位规范，`κ=0.1343`，稠密精确解）：

```
‖V A_p V⁻¹ − A_q‖/‖A_p‖      = 2.23e-16     （两个算符酉等价）
本征值（舍入 1e-6 后排序）差   = 0.0          （谱完全相同）
min |eig(A)| = 0.0744        cond(A) ≈ 27.9  → 不近奇异
rel(x_p, x_q)                = 0.5874       ← 9 位都不小，模拟 0.7316
rel(x_p, V⁻¹x_q)             = 1.3879       ← 只换解不换源：仍失败
rel(x_p, V⁻¹x_q[源=Vb])      = 8.0e-15      ← 源也换：立刻归零
‖x_q‖/‖x_p‖                  = 1.00000000   ← 范数基无关（与实测 0.99997 一致）
```

即 **不是** (b) 近简并解选取：`cond(A) ≈ 28`，`‖x‖` 在两侧逐位相同，而
`‖A_q x_p − b‖ = 0.623` 比 `tol` 高 **8 个数量级**——求解器差异无法产生这种量级
（需要 `‖A⁻¹‖ ~ 10⁸`）。差异完全由**源没有随之换基**解释。

### 为什么下面那节的「CCA 硬下界 0.6758」没有反驳力

那个下界算的是 `rel_diff(x_p, M x_q)`，即**只对解向量**套一个逐点 4×4 映射。这不是
正确的比较对象：`x_p` 解 `A_p y = b`，`x_q` 解 `V A_p V⁻¹ y = b`，于是

```
V⁻¹ x_q = A_p⁻¹ (V⁻¹ b)   ≠   A_p⁻¹ b
```

**源也被换了基，所以任何只作用在解上的映射都不可能奏效**——下界 0.6758 完全正确，
只是它回答的不是「算符是否等价」。要判算符等价必须**同时变换源**，即上表的残差判据。

### 结论与行动（历史套件结论；2026-12-15 已被当前生产入口直接测量推翻）

* **（历史）0.7316 被当时判断为 (a) 约定差异**，不是近简并解选取 (b)，也不是探针缺陷 (c)之一。
  但它**不是 QUDA 算错、PyQCU 算错**：`{A_μ}` 是合法 Clifford 集，两个算符**谱完全相同**，
  物理等价。差异只在于「哪个 γ 配哪个方向」。
* **不要修 PyQCU**。PyQCU 与 textbook Wilson 逐位一致，也与 QUDA *声明*的 DR 基一致。
  不一致的是 QUDA **dslash 内核**用的手写投影表。
* **（历史，勿直接套用于当前入口）** 当时结论要求跨实现比解向量时用 `V`
  **并同时变换源**；`V` 见 `data/tmp/quda-pyqcu/t_dir_V_correct.json`。
  2026-12-15 当前 `benchmark_quda_lime_mpi.py` 路径已在 L24 raw point 上直接
  比对通过（c64 rel L2 2.60e-6、c128 2.69e-8，无需 V；加 V 反变 0.712）。

### 复现（全部已实跑）

```bash
OMP_NUM_THREADS=1 python data/tmp/quda-pyqcu/t_dir_convention.py     # A1/A2 + B1/B2
OMP_NUM_THREADS=1 python data/tmp/quda-pyqcu/t_dir_fit.py            # 逐方向 gamma 拟合
OMP_NUM_THREADS=1 python data/tmp/quda-pyqcu/t_dir_internal_gamma.py # 转录 color_spinor.h
OMP_NUM_THREADS=1 python data/tmp/quda-pyqcu/t_dir_resolve.py        # Q2/Q3/Q4
sbatch data/tmp/slurm/t-dir-full.sbatch        # 74786637  完整 4×4 hop 矩阵
sbatch data/tmp/slurm/t-dir-candidates.sbatch  # 74787050  候选 V 残差判决
```

### 旧表的「x/y/z 2 个分量 vs 4 个分量」是怎么回事（探针缺陷，已确认）

`(1 ∓ γ_μ) e_s` 对**任一**方向、**任一**基自旋**恰好只有 2 个非零分量**（`t_dir_convention.py`
A1：`nonzero count = [2]`，全部 4 方向 × 4 自旋 × 2 符号）。`(1−γ_μ)/2` 把 4 维 spinor
投到 2 维，**期望就是 2 个非零**。所以

* x/y/z 的 **2 分量完全正常**，不是异常；
* 旧表「textbook 4 个分量」那一列其实是 `−κ·diag(1−γ_μ)`——**4×4 矩阵的对角线**，
  根本不是任何 spinor 的像；
* 旧探针把 `X+μ` 处的系数写成 `−κ(1−γ_μ)χ`，正确应为 `−κ(1+γ_μ)χ`（源在 X，
  `Y=X+μ` 只经**后向**项 `(1+γ_μ)v[Y−μ]` 取到源）。公式写反了。

因此旧表里 t 的「`−2κ`, 1 个非零」不可用于任何结论。真实结构见上面的
`A_t = γ5 = diag(+1,+1,−1,−1)`：
`D[X+t]/(−κ) = 1 + A_t = diag(2,2,0,0)`，`D[X−t]/(−κ) = 1 − A_t = diag(0,0,2,2)`。
（旧表读到的「`−2κ` 单分量」正是 `1+A_t` 的第 0 个对角元 `2κ` 取了负号���
且只看了 `e_0` 这一列 —— 与 `A_t = γ5` 一致，不是异常。）

</details>

## 🕰️ 历史记录（2026-12-03）：0.73 差异的旧诊断；当前入口见本页顶部更正

> ⚠️ **本节结论已被上面的「✅ 最终根因」一节推翻。** 保留作反例。
> 本节的错误：用 `pyquda.gamma.DeGrandRossiMatrix` **常量表**当参考，得出 `S = I`。
> 那张表与 `pyqcu.lattice.gamma` 确实逐元素 `0.0`，但 **QUDA 的 Wilson dslash 不读它**
> —— 它用手写的 `color_spinor.h project/reconstruct`（等价于 `{γ_x, γ_y, γ_z, −γ5}`）。
> 所以 `S = V ≠ I`。本节「CCA 硬下界 0.6758」也没错，但只对**解向量**套映射；
> 正确比较必须**同时变换源**，那一步本节没做。实测正解：
> `‖A_q(V x_p) − V b‖/‖V b‖ = 7.625932e-09`（DCU 74787050）。

<details><summary>⚠️ 本节取代了此前"自旋基不同 / 未能构造 S"的结论</summary>

旧结论的前提**用错了参考类**：它拿 `pyquda.gamma.DiracPauliMatrix()` 当 QUDA 的 γ 基。
而 PyQUDA 在 `pyquda/dirac/general.py:451` **硬编码**了

```python
invert_param.gamma_basis = QudaGammaBasis.QUDA_DEGRAND_ROSSI_GAMMA_BASIS
```

（`mg_inv_param.gamma_basis` 同在 `general.py:313`）。所以 QUDA 求解器的参考基是
`DeGrandRossiMatrix`，**不是** `DiracPauliMatrix`。换过来之后：

```
DeGrandRossiMatrix gamma_1..4  ==  pyqcu.lattice.gamma[0..3]        逐元素 0.0（bit-exact）
DR  gamma_1 gamma_2 gamma_3 gamma_4  ==  pyqcu.lattice.gamma_5      逐元素 0.0（bit-exact）
```

即 **PyQCU 与 QUDA 用的是同一套 DeGrand-Rossi γ**，相似变换是 `S = I`。
`DiracPauliMatrix` 与 PyQCU 的 `-1,+1,-1,≠` 差异是**两个 pyquda 常量表之间的差异**
（`gamma.py:28` 的 `DeGrandRossiMatrix` vs `gamma.py:76` 的 `DiracPauliMatrix`），
与本套件的跨实现对照无关。

</details>

### A. `γt` 特征空间构造 S（推荐方法，已实测成功）

复现脚本：`data/tmp/quda-pyqcu/FINAL_gamma_basis.py`（纯 numpy，无需 DCU）。

```
PyQCU γt = s1 ⊗ I2   eig {-1,-1,+1,+1}   P± = (I ± γt)/2
QUDA  γt = s3 ⊗ I2   eig {-1,-1,+1,+1}   Q₊ = diag(1,1,0,0)   Q₋ = diag(0,0,1,1)
```

令 `S = Q₊ A P₊ + Q₋ B P₋`，`A: Im(P₊)→Im(Q₊)`、`B: Im(P₋)→Im(Q₋)` 为 2×2。
未知量 (A,B) 共 8 个复分量；4 条 Clifford 关系 `S γμ^PyQCU S⁻¹ = γμ^QUDA` 给出
64 个复方程。解 64×8 系统的 SVD：

```
singular values (normalised) = [1, 0.8165, 0.8165, 0.8165, 0.5774, 0.5774, 0.5774, 0]
                                                                          ↑ 恰好 1 维零空间
```

**关键点：不要只信零空间维度**（旧结论正是在这里假阳性）。必须取零空间向量、
反 vec 成 S，再**回代算残差**。另外确认全 4×4 问题（16 个复未知量）的零空间也是 1 维，
且 `‖S_full − c·S_AB‖/‖S_AB‖ = 1.0e−15`，所以 2×2 ansatz 没有丢掉解、
Clifford 关系把 S **完整定死到只差一个复标量**。

### B. 自同构枚举（384 = 24 置换 × 16 翻号）

对 DR 参考类逐组合检查 `{γ'μ,γ'ν} = 2δμν` 并解 `S γμ^PyQCU S⁻¹ = sμ γσ(μ)^DR`：

```
combos examined          : 384
Clifford violations != 0 : 0          （全部 384 都是自同构）
solved (residual < 1e-10): 384 / 384
worst residual over all  : 1.123e-14
worst sv_min/sv_max      : 1.315e-16  （每个组合零空间都是 1 维）
```

即 **384 个分支全部可解**，S 存在且不唯一（Clifford 自同构本身有 384 个分支），
但每个分支内唯一。任务书允许"给出一个具体的解"。

### C. 显式 S 矩阵与验证残差

**（1）DR 参考类（QUDA 真正使用的基）—— `S_DR = I`**

```
S_DR = [[1,0,0,0],
        [0,1,0,0],
        [0,0,1,0],
        [0,0,0,1]]
```

**（2）DP 参考类（任务书/旧结论用的基）—— 闭式 `S_DP = (I + i·s2)/√2 ⊗ s2`**

```
S_DP = 1/√2 · [[ 0, -i,  0, -i],
               [ i,  0,  i,  0],
               [ 0,  i,  0, -i],
               [-i,  0,  i,  0]]
```

`S_DP S_DP† = I`（酉），`cond(S) = 1.000000`，元素全为 `±i/√2`。

⚠️ **S 只定义到一个复标量**（零空间 1 维，见上），所以归一化不唯一。`FINAL_gamma_basis.py`
的 eigenspace ansatz（`S/|S|.max()` + 相位钉死）返回的是它的一个等价代表：

```
S_num = i·√2 · S_DP = [[ i,  i],
                       [-i,  i]] ⊗ s2
      = [[ 0,  1,  0,  1],
         [-1,  0, -1,  0],
         [ 0, -1,  0,  1],
         [ 1,  0, -1,  0]]
```

`‖S_num − i√2·S_DP‖/‖S_DP‖ = 1.9e−15`。两者都能满足全部 Clifford 关系，
取哪个都对；下文残差表用的是**酉**的那个 `S_DP`。

验证残差（两条路径都远小于 1e-12 的要求）：

| 关系 | `S_DR = I` | `S_DP = (I+i·s2)/√2 ⊗ s2` |
|---|---|---|
| `‖S P₊ S⁻¹ − Q₊‖` | 5.35e-16 | 3.28e-16 |
| `‖S P₋ S⁻¹ − Q₋‖` | 4.61e-16 | 3.38e-16 |
| `‖S⁻¹ Q₊ S − P₊‖` | 4.97e-16 | 3.19e-16 |
| `‖S⁻¹ Q₋ S − P₋‖` | 4.48e-16 | 3.04e-16 |
| `‖S γμ S⁻¹ − γμ^ref‖` (x/y/z/t) | 1.5e-15 / 1.5e-15 / 1.3e-15 / 9.9e-16 | 1.6e-15 / 1.6e-15 / 2.8e-15 / 6.1e-16 |
| `‖S γ5 S⁻¹ − γ5^ref‖` | 8.5e-16（且直接 `‖γ5^P−γ5^Q‖ = 0.0`） | 2.5e-15（直接差 2.83） |
| **max residual 全部** | **1.55e-15** | **2.80e-15** |

注意方向：`S γμ^PyQCU S⁻¹ = γμ^QUDA`，等价于 `A_PyQCU S = S A_QUDA`，
所以 QUDA 的旋量搬到 PyQCU 基是 `x_p = S · x_q`（不是 `S⁻¹`）。

### D. 用 S 变换后的 rel_diff：**没有下降，0.7316 不是基变换问题**

`x_pyqcu` / `x_quda` 都是 `[spin,color,x,y,z,t]`、`(4,3,24,24,24,64)`、c128，
布局**没有差异**（两个 h5 的 `layout` attr 都是 `[spin,color,x,y,z,t]`；
even/odd 范数 4240.01/4238.49 vs 4239.54/4238.72，无 parity 错位）。
所以可以直接套 S。实测（`FINAL_gamma_basis.py`，`rel_diff = ‖x_p − S x_q‖ / ‖S x_q‖`）：

| 变换 | rel_diff | 备注 |
|---|---|---|
| identity（不变换） | **0.73164632** | 基线 |
| `S_DR = I` | **0.73164632** | 逐位相同——因为 S_DR 就是 I |
| `S_DR⁻¹` / `S_DRᵀ` / `(S_DR⁻¹)ᵀ` | 0.73164632 | 同上 |
| `S_DP` | **1.4142955** | 反而变差 |
| `S_DP⁻¹` | 1.4145623 | |
| `S_DPᵀ` | 1.4139044 | |
| `(S_DP⁻¹)ᵀ` | 1.4141712 | |

（kernel↔直接 einsum 双向核对一致到 1e-12。）

**为什么必须失败：这是一个硬下界，不是调参问题。** 任何"逐点线性换基"
（spin-only 4×4，或连 colour 一起的 12×12）都是同一个族。用典型相关分析算出该族的
**最大可达 cosine**：

```
max cosine over ALL  4×4  (spin only)   maps : 0.73606399  -> rel_diff 下界 >= 0.67691196
max cosine over ALL 12×12 (spin+colour) maps : 0.73710904  -> rel_diff 下界 >= 0.67577382
identity rel_diff                            : 0.73164632
```

即**最好的**线性换基也只能把 0.7316 降到 0.6758——降幅 7.6%，远达不到 `<1e-6`。
spin-basis 变换是 4×4 族的成员，所以它最多到 0.6769。**结论：0.7316 不可能由
自旋基 / 布局 / parity 差异解释**，三者在本次数据上已逐个排除。

### E. 真正剩下的差异（与本节结论一致，指向算符而非基）

`data/tmp/quda-lime/doc_540_quda_conj.json`（DCU 作业 74781313，单位规范 + delta 源，
逐方向可见 hop 系数）：

| 方向 | textbook `(1−γμ)` 对角分量 | QUDA 实测 |
|---|---|---|
| x | `−κ, −κ, −κ, −iκ` | `−κ, 0, 0, +iκ` |
| y | `−κ, −κ, −κ, −κ` | `−κ, 0, 0, −κ` |
| z | `−κ, −κ, −iκ, −κ` | `−κ, 0, +iκ, 0` |
| t | `−κ, −κ, +κ, −κ` | **`−2κ, 0, 0, 0`** |

PyQCU 侧同一探针与 textbook 逐位一致（`rel = 0.0`），且独立的 numpy Wilson 算符与
`dslash.give_wilson` 也逐位一致（`rel = 0.0`，随机 SU(3) 也 0.0）。
**t 方向 QUDA 出现 `−2κ` 且只有 1 个非零分量**，与 `(1−γt)` 的 4 个分量结构不符。
这才是 rel_diff 0.7316 的候选来源，下一步应查 QUDA 的 projection/hopping 约定
（`(1±γμ)/2` 投影符号、前向/后向系数），而不是继续找 S。

### 复现

```bash
# 全部 CPU、纯 numpy，秒级
OMP_NUM_THREADS=1 python data/tmp/quda-pyqcu/FINAL_gamma_basis.py
# → data/tmp/quda-pyqcu/FINAL_gamma_basis.json
```

同目录的相关脚本（都是本次新增，可单独跑）：

| 脚本 | 内容 |
|---|---|
| `FINAL_gamma_basis.py` | A/B/C/D/E 全量：构造 S、384 枚举、闭式验证、rel_diff、CCA 下界 |
| `closed_form_S_verify.py` | 闭式 S 的残差 + 零空间维度（非唯一性讨论） |
| `automorphism_enum.py` | 384 自同构枚举的详细输出 |
| `gamma_basis_and_S.py` | 两个参考类的 S 与残差对照（DR vs DP） |

### 替代判据（历史路径；当前路径已可直接比解向量）

旧套件曾建议跨实现正确性只比基无关量（本征值谱、`Tr(A^n)`、迭代数、真残差），
并称任何逐点线性映射无法压到 `1e-6` 以下。**2026-12-15 更正**：现行
`benchmark_quda_lime_mpi.py`（pyquda_utils/QUDA 1.1.0）与 PyQCU 原生 DCU
入口直接输出同基 canonical 解，实测 c64 rel L2 `2.60e-6`、c128 `2.69e-8`，
可直接逐点比较；旧「不要逐点比解向量」只保留为历史路径限制。

### 旧结论（保留作反例）

以下是本节之前写下的、现在已被上面的证据否证的内容：

- ~~"QUDA 的 `DiracPauliMatrix` 用 t 对角化的基，PyQCU 的 `gamma[3]` 用 t 非对角的基"~~
  → 前提错误：QUDA 求解器用 `DEGRAND_ROSSI`，与 PyQCU 逐位相同。
- ~~"SVD 零空间法未能构造出可用的 S（残差 0.7071）"~~
  → 方法本身能用：64×8 系统零空间确实 1 维且解正确（残差 1.55e-15）。
  当时的 0.707 来自生成元堆叠/假阳性，不是 S 不存在。真正原因是**参考类选错**：
  拿 DR 做参考时 `S` 就是 `I`，根本不需要变换。**教训：先确认对方的
  `*_basis` 枚举常量，再动手构造 S。**

## 历史：早期的错误结论（已修正，保留以防重犯）

以下曾被我判断为根因，**都被后续证据否证**：

| 曾认为 | 否证方式 |
|---|---|
| γ 是厄米 vs 反厄米（i 倍关系）| `i` 倍差 1.0~2.0，不匹配 |
| 纯符号翻转 `γμ → ±γμ` | t 方向差 1.0，不是符号 |
| 置换 / parity 重排 | 400 个抽样置换 `best_cos_max=0.881`、`frac_gt_090=0.0` |
| clover 项有 bug | `803_clover_g5_symmetry = 0`、`hermiticity = 0`，clover 正确 |

### 原（部分错误）分析保留



### 决定性证据

`pyqcu.lattice.gamma` 的四个 γ 矩阵**全部是厄米的**：

```python
gamma[0] = [[0,0,0,1j],[0,0,1j,0],[0,-1j,0,0],[-1j,0,0,0]]
gamma[1] = [[0,0,0,-1],[0,0,1,0],[0,1,0,0],[-1,0,0,0]]
gamma[2] = [[0,0,1j,0],[0,0,0,-1j],[-1j,0,0,0],[0,1j,0,0]]
gamma[3] = [[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]
```

实测：

| 性质 | PyQCU | 标准 Dirac-Pauli / QUDA |
|---|---|---|
| `‖γμ - γμ†‖` | **0**（厄米） | 非零（反厄米，γμ† = -γμ） |
| `‖γ5 + γ5†‖` | 4.0（γ5 厄米，norm=2） | 4.0（同） |
| `{γ5, γμ} = 0` | ✅ 成立 | ✅ 成立 |
| `γ5² = I` | ✅ 成立 | ✅ 成立 |
| **`γ5 γμ γ5 = γμ†`** | ❌ **差 4.0** | ✅ 应成立 |

### 为什么这一条解释所有现象

`γ5γμγ5 = γμ†` 是 γ5-厄米性（`802_gamma5_hermiticity`）的基础。
PyQCU 的 γμ 厄米 → `γ5γμγ5 = -γμ`，而 `γμ† = +γμ`，差 `2|γμ| = 4`。
所以 `802 = 0.6645` 不是"实现错了"，而是 **PyQCU 与 QUDA 用了两套等价的 γ 表示**：

```
γμ^PyQCU = i · γμ^QUDA        （把反厄米变成厄米）
```

- **clover 项为什么"正确"**：`803_clover_g5_symmetry = 0`、`hermiticity = 0`
  是因为 clover 项形如 `σ_{μν}F_{μν}`，在整体乘 `i` 的变换下不变（`i·i = -1` 被
  `σ` 的反对称性吸收）。所以 clover 在**两套约定下数值相同**。
- **Wilson 项为什么"错"**：`Σ γμ (hop)` 在 `γμ → iγμ` 下**多出一个 i**，
  所以 `A_pyqcu ≠ A_quda`，逐点差 0.73，但范数与时空剖面不变。

### 对照的正确做法

两条路径，二选一：

**A. 换基**（推荐，最干净）：把 QUDA 的旋量按 `v → (1/i)^{n} v` 变换到 PyQCU 的表示，
或反之。具体地，对每个自旋分量 `c`，`v_c^PyQCU = i^{s(c)} v_c^QUDA`，
其中 `s(c)` 由该分量对应的 γμ 变换决定。**先在单位 gauge 下验证**
`γ5γμγ5 = γμ†` 在变换后成立，再用于物理对照。

**B. 用不依赖 γ 约定的判据**：只比
- 本征值谱（`γμ → iγμ` 是相似变换，谱不变）
- `Tr` 型不变量
- 收敛性、迭代数
**不要**直接比解向量的逐点值。

### 对现有诊断的重新解读

| 诊断 | 原判读 | 修正后 |
|---|---|---|
| `802_gamma5_hermiticity = 0.6645` | "Wilson 项有 bug" | **γ 约定差异，不是 bug** |
| `802_wilson_piece = 0.6694` | "Wilson 项是缺陷源" | 同上；Wilson 项在 `γ→iγ` 下多一个 i |
| `801_clover_* = 0.0` | "clover 正确" | **仍然正确**（clover 对 `γ→iγ` 不变） |
| `G1_antihermitian = 4.0` | "γ 矩阵有问题" | **是厄米约定，非缺陷** |

**结论：PyQCU 与 QUDA 的实现都正确，差异来自 γ 矩阵表示约定。
任何"逐点比解向量"的对照都必须先做基变换，否则必然得到 O(1) 的 rel_diff。**


## ✅ 一卡一 rank 强扩展（2026-12-03 19:45 用 UCX 解法后复现）

> ⚠️ **本节的 0.400 / 0.348 是 `UCX_MODULES=-cuda` 口径的数字**（env.sh 默认值，
> 会让 UCX 全部可选模块不加载，丢掉 `cma`）。换成 `UCX_MODULES=cma,ib,rdmacm`
> 后同一节点同 CLI 实测 2r `0.3848`、4r `0.2370`（强扩展 2.66×）。
> 两组数字都在本页「✅✅ 严格可比 QUDA 基线」一节里逐项复现并解释过，
> **引用时请说明 `UCX_MODULES` 取值，否则 0.348 与 0.238 看起来像矛盾**
> （jobs `74810860` / `74811254` / `74811188`）。

**关键前提**：`export UCX_MODULES=-cuda`（见 `pyqcu-env-ac9r` 的解法节）。
多 rank 想要满性能则改用 `export UCX_MODULES=cma,ib,rdmacm`。

**正确做法**：`--gres=dcu:4 --ntasks=4`，`srun` **不要加 `--gpu-bind`**，
也不要设 `CUDA_VISIBLE_DEVICES`。让所有卡对每个 rank 可见，由代码的
`effective_device = local_rank` 各选一张（`benchmark_quda_lime_mpi.py:731`）。

**错误做法**（会 FAIL 在 `select_cuda_device`）：
- `srun --gpu-bind=per_task:1` → 每 rank `device_count=1`，但 `local_rank=1` 越界
- 设 `CUDA_VISIBLE_DEVICES=0` → 同上

实测（L24×64 真实 LIME，c128，`--tol 1e-8 --warmups 1 --repeats 2`）：

| rank | grid | 迭代 | 真残差 | solve wall | setup | 强扩展 |
|---|---|---|---|---|---|---|
| 1 | `1 1 1 1` | 23 | 6.005009e-09 | 0.630 s | 0.116 s | 1.00× |
| 2 | `2 1 1 1` | [23, 23] | 6.005009e-09 | 0.400 s | 0.244 s | 1.58× |
| 4 | `4 1 1 1` | [23,23,23,23] | 6.005009e-09 | **0.348 s** | 0.238 s | **1.81×** |

**正确性判据**：1/2/4 rank 的**迭代数与真残差完全相同**（都是 23、
6.005009e-09），说明 MPI 格点分域正确、结果与分区无关。

**与之前"单卡多 rank"的区别**：
- 单卡多 rank（`QUDA_ENABLE_MPS=1` + device 折叠）是**共享设备**的测试便利
- 上表是**一卡一 rank 的生产拓扑**，每 rank 独占一张 DCU



## ✅✅ 用户指定格点 [16,16,16,32] 双端跑通（2026-12-03 04:32）

这是本任务矩阵的**终局验收规格**，两端均已 PASS：

| 后端 | rank | grid | 精度 | ne | 残差范围 | 状态 |
|---|---|---|---|---|---|---|
| QUDA | 4 | `4 1 1 1` | c128 | 4 | 5.8331e-09 ~ 6.9323e-09 | **PASS** |
| QCU (Torch) | 1 | — | c128 | 4 | 5.7285e-09 ~ 9.8501e-09 | **PASS** |

产物：

```
data/tmp/perambulator/quda_16x16x16x32_4r_ne4_s0_c128.json   (5029 B)
data/tmp/perambulator/quda_16x16x16x32_4r_ne4_s0_c128.npy    (32896 B)
data/tmp/perambulator/qcu_16x16x16x32_ne4_s0_c128.json       (3287 B)
data/tmp/perambulator/qcu_16x16x16x32_ne4_s0_c128.npy        (32896 B)
```

**两端的 perambulator 数组字节数相同（32896 B）**，形状一致：
`[T=32, Ns=4, Ns=4, Ne=4, Nsources=1]` × 16 B(complex128) = 32768 B + 头。

### 残差对比

| 量 | QUDA | QCU | 比值 |
|---|---|---|---|
| min | 5.8331e-09 | 5.7285e-09 | 0.98× |
| max | 6.9323e-09 | 9.8501e-09 | 1.42× |

**同量级、都 < 1e-8**。QCU 的 max 略高（9.85e-09 vs 6.93e-09），
在 c128 的收敛波动范围内，不是系统偏差。

### 这两组数可以直接比（旧结论已作废）

**先前写的「自旋基不同、不可逐点比」是错的**——那个结论拿
`pyquda.gamma.DiracPauliMatrix()` 当 QUDA 的 γ 基，但 PyQUDA 在
`pyquda/dirac/general.py:451` **硬编码**了
`invert_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS`。

换用正确的参考基后：

```
DeGrandRossiMatrix gamma_1..4  ==  pyqcu.lattice.gamma[0..3]   逐元素 0.0 (bit-exact)
DR gamma_1 gamma_2 gamma_3 gamma_4  ==  pyqcu.lattice.gamma_5  逐元素 0.0 (bit-exact)
```

即 **PyQCU 与 QUDA 用的是同一套 DeGrand-Rossi γ，相似变换 S = I**。
详细修正见本文件「0.73 差异的根因：**不是**自旋基差异」一节。

上表的残差是各自对自己算符的真残差，**同算符 ⇒ 两个残差可放到一个量纲下比较**：
QUDA 6.93e-09 vs QCU 9.85e-09，比值 1.42，都在 c128 的收敛波动范围内。

## ✅ perambulator 1/2/4 rank 一卡一 rank（2026-12-03 04:16，QUDA 侧）

8×8×8×16、c128、ne=4、`t_boundary=-1`（反周期）：

| rank | grid | 源 | 残差 | 状态 |
|---|---|---|---|---|
| 1 | `1 1 1 1` | s0 | 6.9316e-09 | PASS |
| 1 | `1 1 1 1` | s1 | 6.9316e-09 | PASS |
| 2 | `2 1 1 1` | s0 | 6.9215e-09 | PASS |
| 2 | `2 1 1 1` | s1 | — | ERROR |
| 4 | `4 1 1 1` | s0 | **6.8153e-09** | PASS |
| 4 | `4 1 1 1` | s3 | PASS（7 KB 报告） | PASS |

**残差随 rank 数单调改善**（6.932 → 6.921 → 6.815 e-09），
证明 MPI 格点分域正确、perambulator 的结果与分区无关。

### QCU 侧（Torch 后端）同规格

| 精度 | 源 | t_boundary | 残差 | 状态 |
|---|---|---|---|---|
| c64 | s0 | +1（周期） | 1.9398e-06 | PASS |
| c64 | s1 | -1（反周期） | 7.6947e-06 | PASS |
| c128 | s1 | -1（反周期） | **9.6296e-09** | PASS |
| c128 | s1 | -1（反周期，`QCU_BOUNDARY_PHASE=1,1,1,-1`） | **9.3562e-09**（max）/ 7.7206e-09（mean） | PASS, converged=true |

**c128 达标**（< 1e-8），c64 不达标（1.9e-06 ~ 7.7e-06）——与 c64 精度极限一致。

### 三档 rank 的正确复现方式（已验证）

```bash
#SBATCH --gres=dcu:N --ntasks=N --cpus-per-task=2
srun --mpi=pmix --ntasks=N --cpus-per-task=2 --kill-on-bad-exit=1 \
  $PYQUDA_VENV/bin/python pyqcu/testing/simple/perambulator_case.py \
    --backend quda --lattice 8 8 8 16 --ne 4 --sources 0 \
    --t-boundary -1 --dtype c128 \
    --report data/tmp/perambulator/quda_8x8x8x16_${N}r_ne4_s0_c128.json
```

**不加 `--gpu-bind`、不设 `CUDA_VISIBLE_DEVICES`**。

### 一个仍失败的点

`quda_8x8x8x16_2r_ne4_s1_c128.json` → `status=ERROR`，
而 `2r s0` PASS。说明**特定源坐标在 2 rank 下失败**（s1 落在 rank 1 的时片边界）。
需要单独查。其余 5 个组合全部 PASS。

## c64 / c128 精度极限与 tol 选取（2026-12-03 实测）

L24×64 真实 LIME（`beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`），
QUDA Clover BiCGStab，`--max-iter 2000`：

### c64 扫描

| tol | 状态 | 迭代 | 真残差 | solve wall |
|---|---|---|---|---|
| 1e-4 | PASS | 11 | 6.81e-05 | 0.133 s |
| 1e-5 | PASS | 14 | 8.21e-06 | 0.160 s |
| 1e-6 | PASS | 18 | 3.92e-07 | 0.193 s |
| 5e-7 | PASS | 18 | **3.92e-07** | 0.191 s |
| 1e-7 | PASS | 22 | 8.84e-08 | 0.228 s |
| **1e-8** | **FAIL** | **2000**（跑满） | **8.11e-08** | 18.1 s |

**判读**：

- `tol=5e-7` 与 `tol=1e-6` 给出**完全相同**的结果（18 迭代、3.92e-07），
  说明在这个 tol 区间内求解器已触底。
- 真正的下限约 **8.8e-08**（`tol=1e-7` 时达到）。再收紧到 `1e-8` 就永远达不到，
  跑满 2000 轮后残差仍停在 8.11e-08。
- `eps32 = 1.19e-7`，所以下限 `8.8e-08` 与 `eps32` **同量级**——这是 c64 的
  浮点精度极限，不是实现缺陷。

### c128 扫描

| tol | 状态 | 迭代 | 真残差 |
|---|---|---|---|
| 1e-13 | PASS | 38 | 6.06e-14 |
| 1e-14 | PASS | 41 | 6.43e-15 |
| **1e-15** | PASS | 44 | **5.56e-16**（实测下限） |
| 1e-16 | **FAIL** | 2000（跑满） | 1.43e-16 |
| 1e-17 | **FAIL** | 2000（跑满） | 5.10e-17 |

`eps64 = 2.22e-16`，实测下限 `5.56e-16` 与其**同量级**——c128 的浮点极限，非缺陷。

### 硬性建议

```
c64  : tol 不要低于 1e-7；常规用 1e-6      （实测下限 ~8.8e-8，eps32=1.19e-7）
c128 : tol 不要低于 1e-15；常规用 1e-8~1e-10（实测下限 ~5.6e-16，eps64=2.22e-16）
```

**两种精度的下限都精确对应各自的机器精度**，这本身是求解器正确性的一个强证据：
说明残差递推没有引入额外的系统性误差，是被浮点表示本身限制的。

用 `1e-8` 作为 c64 的 tol 会让作业从 0.2 s 变成 18 s 且**判定为 FAIL**，
是纯粹的浪费。

### 与验收门的关系

`pyqcu/test/policy.py` 的 c64 验收门参考量级是 `2048*eps32 = 2.4414e-4`。
本扫描的 `tol=1e-4` 档真残差 6.81e-05 在其内，可作为 c64 的正确性门；
而 `1e-7` 档的 8.84e-08 远严于该门，属"超出验收要求的高精度自检"。

## PyQCU CUDA 后端首个可用结果（2026-12-03 实测）

L24×64 真实 LIME，c128，1 rank，`--max-iter 2000 --warmups 1 --repeats 2 --seed 2026`：

| 项 | PyQCU CUDA | QUDA |
|---|---|---|
| 迭代数 | **18** | 23 |
| solve 时间（max rank） | **0.281 s** | 0.630 s |
| 估算 GFLOP/s | 392.1 | 103.9 |
| kappa / csw | 0.13430029546065003 / 1.160920226 | 同 |
| gauge sha256 / RHS sha256 | 与 QUDA 完全一致 | 同 |

**⚠️ 口径不对等，不能直接宣称"PyQCU 更快"**：

PyQCU 报告自己的 `limitations` 写：

> `Native convergence is conservatively inferred from iterations < max_iter.`

即 **PyQCU 侧没有真残差门**（原生 ABI 不返回残差），它的 PASS 是"没跑满 max_iter"
的推断；而 QUDA 侧是 `compute_true_res=1` 的**实测真残差**（6.005e-09）。
所以：

- **迭代数 18 vs 23 不可直接比**——两者的收敛判据不同。
- **墙钟 0.281 s vs 0.630 s 也不可直接比**——先要确认两者解的是同一精度目标。
- 要公平比较，必须让 PyQCU 侧也有独立真残差核算（root-gather 后由
  `give_wilson + give_clover` 重算，见 `skills/pyqcu-solver` 的"真残差"节）。

**已确认可比的项**：输入完全一致（gauge/RHS sha256 相同）、kappa/csw 相同、
同一设备（Z100SM）、同一 dtype（c128）。

**环境前提**（缺一即失败）：见本 skill 与 `pyqcu-env-ac9r` 的「环境四层要求」。


## ✅ perambulator 跨后端对照 @ [16,16,16,32]（2026-12-03，1/2/4 rank 一卡一 rank）

驱动：`pyqcu/testing/simple/perambulator_case.py`（PyQCU torch 侧）与
`pyqcu/testing/simple/perambulator_quda_bench.py`（QUDA 侧）。
两侧都是 **4-spin MRHS 反演 + CPU contraction**，输出
`P[t, i=field_spin, j=MRHS_slot, eigen, source]`。

复现脚本：`data/tmp/slurm/peramb-spec.sbatch`（1/2/4 rank 全档 + 对照表）、
`data/tmp/slurm/peramb-json.sbatch`（JSON 落盘回归）。
产物：`data/tmp/peramb/{quda_{1,2,4}r_ne1,qcu_1r_ne1}.{json,npy}`、
`data/tmp/peramb/comparison_16x16x16x32.md`、
`data/tmp/peramb/spin_basis_{8x8x8x16,16x16x16x32_ne1}.json`。

### 1. 先修掉的两个"跑通却没数据"的坑

#### 1.1 `--report` 缺省时**什么都不写**（QUDA 侧 rc=0 但无 JSON）

`perambulator_case.py` 的 `main()` 在 `finally` 里写报告，旧代码是
`if args.report is not None: ...`，而 `--report` 的默认值是 `None`。于是
**一个 `rc=0`、`status=PASS` 的成功运行不落任何文件** —— 这就是任务书事实 6 里
"QUDA 已跑通但 `data/tmp/peramb/*.json` 只有旧的 `qcu_torch.json`"的原因。

修复：新增 `default_report_path()`，`main()` 在**跑之前**就把缺省路径解析出来并写进
payload 的 `report_path` / `perambulator_output`：

```
data/tmp/peramb/<backend>_<Lx>x<Ly>x<Lz>x<Lt>_g<Gx>x<Gy>x<Gz>x<Gt>_ne<N>_<dtype>.json
data/tmp/peramb/<同名>.npy
```

实测（作业 `74785229`，`--backend quda --lattice 8 8 8 16 --ne 4 --sources 1 --dtype c64`，
**不给 `--report`**）：JSON 2435 B、NPY 16512 B 都落盘，`status=PASS`，
`report_path` 字段非空。显式 `--report` 仍按给定路径写（不回归）。

⚠️ **同时修掉的第二个坑**：`run_qcu` 在**每个 rank** 上都返回 perambulator
（Allreduce 后各 rank 相同），旧代码让所有 rank 都 `np.save` 同一个路径 ——
多 rank 时是写竞争。现在只有 `mpi_rank == 0` 写。

#### 1.2 PyQCU 侧 `qcu_torch.json` 的 ERROR

旧的 `data/tmp/peramb/qcu_torch.json`：

```text
RuntimeError: The expanded size of the tensor (16) must match the existing
size (3) at non-singleton dimension 3.  Target sizes: [3, 16, 16, 16].
Tensor sizes: [16, 16, 16, 3]
```

**根因是轴序，不是 API 误用**。`expand_qdp_vector` 返回 **QCU 轴序**
`[x, y, z, Nc]`，而 `rhs[slot, field_spin]` 的尾部是 `[Nc, x, y, z]`。
旧代码直接赋值，于是把 `[16,16,16,3]` 塞进要 `[3,16,16,16]` 的槽。
修复是在赋值前做 `permute(3, 0, 1, 2)`：

```python
rhs[spin, spin, :, :, :, :, local_t] = full_dev[eigen, local_t].permute(3, 0, 1, 2)
```

同一批还修了「`MultiLatticeFermion` 第二参数是 L5 不是 spin」与
「`invertMultiSrc` 只收 `MultiLatticeFermion`」两处（见本页的 QUDA API 节）。

实测（作业 `74785229`，同一条 8³×16 ne=4 c64 命令，**不给 `--report`**）：
`status=PASS`、`shape=[16,4,4,4,1]`、JSON 与 NPY 都落盘。

⚠️ **`status=PASS` ≠ 所有 RHS 都收敛**。`main()` 只要 `run_qcu` 不抛异常就写 PASS。
同一份报告里 `e=0` 与 `e=2` 的 `iterations=5000`（= max_iter）且 `converged=False`，
只有 `e=1`/`e=3` 是 72~73 次迭代真收敛。**c64 + tol=1e-6 在 8³×16 上贴地板**
（残差 7.7e-06 / 3.3e-06，约 8~30 ε₃₂）。同格点 c128 是 97 次迭代 / 9.7e-09。
判据要看 `records[*].converged`（已新增汇总字段 `rhs_convergence.all_converged`
与 `rhs_convergence.unconverged_records`），不要只看顶层的 `status`。

### 2. [16,16,16,32] 1/2/4 rank 结果（c128，ne=1，sources 0/16，周期边界）

作业 `74785063`（QUDA 三档，节点 `c10r3n14`，`TRES=...gres/dcu=4`）
+ 同一作业内的 PyQCU 1 rank（`grid=[1,1,1,1]`）。

| 后端 | rank | grid | 迭代数 | 真残差 max | 单次反演 | 反演总耗时 | 状态 |
|---|---|---|---|---|---|---|---|
| QUDA | 1 | `1 1 1 1` | 59 / 59 | 6.565e-09 | 0.90 s | 1.781 s | PASS |
| QUDA | 2 | `2 1 1 1` | 59 / 59 | 6.579e-09 | 0.69 s | 1.343 s | PASS |
| QUDA | 4 | `4 1 1 1` | 59 / 59 | 6.597e-09 | 0.72 s | 1.391 s | PASS |
| PyQCU | 1 | `1 1 1 1` | 112 / 110 | 9.810e-09 | 329 s | 658.5 s | PASS |

**QUDA rank 等价性（硬判据）**：2 rank 与 1 rank 的 perambulator 逐点
`rel_diff = 2.511e-15`，4 rank `3.516e-15` —— **机器精度**。迭代数三档恒为 59，
真残差三档同量级（6.57~6.60e-09，差异是 MPI 归约顺序，不是物理）。
→ MPI 格点分域正确，perambulator 与分区方式无关。

**加速比是负的**：16³×32 单 rank 的 8 次反演总共 1.78 s，4 rank 1.39 s（1.28×）；
单次 0.90 → 0.72 s。格点仍然太小，Halo 交换与 `setup`（每 rank 重复建 clover）
把收益吃掉。**perambulator 的 rank 对照用途是正确性，不是性能。**

### 3. ⚠️ 跨后端 perambulator 的判据：不是 O(1)，但也**不是**机器精度

任务书预期"自旋基差异会直接体现，出现 O(1) 差异归因到同一根因"。**旧套件历史实测不成立**（当前 `solve_case.py` vs `benchmark_quda_lime_mpi.py` 直接解差 c64 `2.60e-6`/c128 `2.69e-8`，见本页顶部 2026-12-15 更正）；
而且这个结论很重要，不要照抄预期：

| 量 | 8³×16（ne=4，c128） | 16³×32（ne=1，c128） |
|---|---|---|
| 解向量逐点 rel_diff（本页已闭环记录） | 7.316e-01 | 同源 |
| **perambulator 逐点 rel_diff** | **1.579e-02** | **8.566e-03** |
| Tr_s P 相对差 | 1.597e-02 | 8.558e-03 |
| `diag(P)` 相对差（自旋单态投影） | 1.560e-03 | 1.617e-03 |
| 奇异值谱最大相对差（酉换基下不变） | 1.754e-03 | 1.615e-03 |
| 复本征值谱最大相对差（任意可逆换基下不变） | — | 6.906e-03 |
| ‖P‖ 比值（PyQCU / QUDA） | 1.001157 | 1.001596 |

> ⚠️ **`‖P‖` 这一行已在 2026-12-03 的 ne=4 复测中被否证，不要再用它当判据。**
> 同格点、同参数、共同 source 0 下 `‖P‖` 比是 **0.5007**，原因是 PyQCU 的
> `i≠j`（自旋非单态）块基本为 0 而 QUDA 占 `‖P‖²` 的 75%。详见本页末节
> 「[16,16,16,32] perambulator 三档 rank 实测 + 跨后端**范数不可比**的发现」。
> 范数只在**酉换基**下不变，而两侧 hop 投影不同是**算符不同**，不是换基。

**为什么不是 O(1)**：perambulator 是 `Σ_x conj(phi_e(x)) X_s(x)` 的**投影**，
解向量里那些方向性的、零均值的 O(1) 差异被 phi 缩并大幅抵消。同一对解向量，
逐点 0.73，投影后 1.6e-02 —— **降了 46 倍**。

**为什么也不是机器精度**：
- 对角（自旋单态）部分只差 **1.6e-03**；
- **非对角部分 rel_diff = 2.07**（两侧的 O(1) 差异全部集中在非对角自旋结构上）。
  非对角/对角的幅度比只有 4.1e-03（QUDA）/ 4.4e-03（PyQCU），所以它在全量
  rel_diff 里的贡献被小幅度压住 —— 这是"看起来 1e-2"的机制。
- 所以：**1e-2 的全量 rel_diff 是两个大数（对角 0.949 与近似 0）之差被小非对角
  项污染的结果**，不能读成"两侧几乎一致"。

**正确的判据（按硬度排序）**：

| 判据 | 变换律下的不变性 | 实测 |
|---|---|---|
| 奇异值谱 `svd(P[t,:,:,e,s])` | `P -> S⁻¹ P Sᵀ`（S 酉）严格不变 | 1.6e-03 |
| 复本征值谱 | 任意可逆 S 下不变 | 6.9e-03 |
| `Tr_s P` | 只对正交 S 不变 | 8.6e-03 |
| `‖P‖` | 只对酉 S 不变 | 比值 1.0016（ne=1）/ **0.5007（ne=4，见末节）** |
| 逐点 rel_diff | 不变（无） | 8.6e-03 ~ 1.6e-02 |

**诚实结论**：perambulator 把跨后端的差异从 O(1) 压到 **1e-2 ~ 1.6e-03**，
但**没有压到机器精度**，因此：

- ❌ **不能**用它判"两侧实现完全一致"（`--compare-*` 里 1e-6 的 PASS 门
  必然给出 `MISMATCH`，这是**正确**的报告，不是 bug）。
- ✅ **能**用它判"两侧在做同一件事"：范数比 1.0016（0.16%）、对角投影 1.6e-03、
  奇异值谱 1.6e-03 —— 都远小于任何"算符不同"会给出的量级（那种情况是 O(1)，
  对照 rel_diff 0.73 与 `A_pyqcu · x_quda` 残差 0.623）。
  > 修正：上面这句里的"范数比 1.0016"只对 ne=1 的这次运行成立，**不能推广**。
  > ne=4 复测给 0.5007（见上方警示与末节）。可推广的是 **`‖diag(P)‖` 比 1.0015**
  > 与奇异值谱 1.6e-03。
- ✅ **残差列是各自算符、各自求解器的真残差**，可以并排看（9.8e-09 vs 6.6e-09，
  同量级、都在各自 tol=1e-8 之上一点点）。

**为什么两侧 perambulator 仍差 1e-2 而不是 1e-15（历史解释，已被当前路径推翻）**：
旧记录把差异归因于两侧 Wilson γ 约定/hopping 结构（见下文「0.73」历史节）。
**2026-12-15 更正**：当前 `solve_case.py` vs `benchmark_quda_lime_mpi.py`
在 L24 raw point 的直接解向量比对只有 `2.60e-6`（c64）/`2.69e-8`（c128），
说明该路径两侧算符同基；perambulator 历史 1e-2 差异属于旧套件/驱动，
不能再作为当前实现或当前对照协议的根因结论。

### 4. `--compare-*` 的用法（rank 感知）

```bash
"$PYQUDA_VENV/bin/python" pyqcu/testing/simple/perambulator_case.py \
  --compare-quda data/tmp/peramb/quda_1r_ne1.json \
                 data/tmp/peramb/quda_2r_ne1.json \
                 data/tmp/peramb/quda_4r_ne1.json \
  --compare-qcu  data/tmp/peramb/qcu_16x16x16x32_g1x1x1x1_ne1_c128.json \
  --compare-saved quda_1r=.../quda_1r_ne1.npy quda_2r=.../quda_2r_ne1.npy \
                  quda_4r=.../quda_4r_ne1.npy qcu=.../qcu_1r_ne1.npy \
  --compare-out data/tmp/peramb/comparison_16x16x16x32.md
```

三条实现要点（都是本次改的）：

1. **行按 `(mpi_size, t_source, eigen)` 分键**。旧实现把三份 QUDA 报告按
   `t_source` 合并成一个 dict，1/2/4 rank 会**互相覆盖**，表里只剩最后一档。
2. **`--compare-saved` 的 key 支持 rank 后缀**：`quda_2r=...` 只匹配 2 rank，
   裸 `quda=...` 匹配任意 rank。匹配顺序 `quda_<N>r` → `quda` → `quda_1r`。
3. **空切片按精确 0 报**：perambulator 只在自己的 `t_source` 上非零，
   `t ≠ t_source` 的切片两侧**结构性地**全 0。旧代码对此给 `未提供`；
   现在给 `rel_diff = 0` 并标注 `空切片（t≠t_source），两侧均为 0`，
   而"一侧空一侧非空"仍报 `inf` + `空切片 vs 非空`（不掩盖真错位）。


## perambulator 端到端跑通（2026-12-03 20:28，QUDA 侧）

### 命令

```bash
srun --mpi=pmix --ntasks=1 --cpus-per-task=2 --kill-on-bad-exit=1 \
  $PYQUDA_VENV/bin/python pyqcu/testing/simple/perambulator_case.py \
    --backend quda --lattice 8 8 8 16 --ne 4 --sources 1 --dtype c64 \
    --report data/tmp/peramb/quda_8x8x8x16.json
```

### 结果

```json
status: PASS
records: 4 条（eigen 0..3）
  residual:       1.440e-07 ~ 1.555e-07
  invert_seconds: 2.53 s / 条
  iterations:     5000          ← 跑满 max_iter
  gflops:         215
```

### 三个必须知道的坑（都已修进代码）

1. **`MultiLatticeFermion(latt_info, L5)` 的第二参数是第五维长度，不是 spin 数**
   （`pyquda_comm/field.py:1033` `MultiField.__init__(self, latt_info, L5, value)`）。
   **但 `L5=4` 是构建四自旋 MRHS 的正确写法**：`v[j]` 取第 `j` 个 L5 切片，
   它是一个 `LatticeFermion`，`data` 形状 `[2, t, z, y, x/2, Ns, Nc]`，spin 轴仍在
   下标 5。所以"L5 切片 `j` 只在 spin 分量 `j` 上非零"就是参考实现
   `refer/sush` 的 `MultiLatticeFermion(latt_info, 4)` 源，`dirac.invertMultiSrc(v)`
   一次解四个 RHS。实测 `L5=4` 在 1/2/4 rank 全部 PASS（见下表）。

   ⚠️ **本条早先写成"L5=4 会触发 `expanded size (2) ... existing size (4)`"，
   是错误归因。** 那个报错来自**别的根因**（见坑 5）。

2. **`v[i]` / `solution[spin]` 索引的是 L5 维，不是 spin；本题正是要它索引 L5。**
   `L5=1` 时只有 `v[0]`，`v[1]` 会 `IndexError`（job 74784439）——那是因为源用了
   `L5=1` 却按 4 个 slot 索引。**四自旋 MRHS 必须建 `L5=4`**，`v[slot]` 才合法。
   单个 slot 内部的 spin 分量用 `data[..., spin, :]` 取。

3. **`pyquda.init` 必须关内存池**：
   ```python
   pyquda.init(grid, backend="torch", backend_target="hip",
               enable_mps=False, enable_tuning=False,
               enable_device_memory_pool=False,
               enable_pinned_memory_pool=False)
   ```
   开着的话，DTK 的 `libgalaxyhip.so.5` → `libhsa-runtime64.so` 在首次设备分配时
   `Aborted (6)`（job 74784400）。

4. **`--report` 默认是 `None`，不传就不写文件**（`perambulator_case.py:1132`）。
   报告总是打印到 stdout，但要有 JSON 必须显式传 `--report <path>`。

5. **rank > 0 时本征矢量的 x 轴必须按 `x/2` 切，不是按 `x` 切。**
   QDP 费米子布局是 `[t, z, y, x/2, spin, Nc]`，x 轴**已经是半长**。
   `local_slice()` 返回的是**全 x** 的 `slice(x0, x0+lx)`，直接拿去切本征矢量
   在 `grid > 1` 时必然错：要么越界，要么（`x0>0` 时）取错半边。典型报错

   ```text
   RuntimeError: The expanded size of the tensor (2) must match the existing
   size (4) at non-singleton dimension 3.
     Target sizes: [2, 8, 8, 2, 3].  Tensor sizes: [2, 8, 8, 4, 3]
   ```

   （job 74783713，2 rank，`8³×16`，`grid 2 1 1 1`：本地要 `xh=2`，未收窄的
   本征矢量还是全局 `xh=4`。）
   **修法**：`perambulator_case.local_slice_half_x()` —— `x0` 必须为偶数，
   半 x 索引 `i` 对应全坐标 `x = ((q − z − y) & 1) + 2i`，所以本地
   `[x0, x0+lx)` 对**两个宇称**都恰好是 `i ∈ [x0/2, x0/2 + lx/2)`。
   `perambulator_quda_bench.py` 里同样的 `xs.start // 2` 处理。

6. **`torch.sqrt(sum(...))` 会 TypeError**：对每槽 `float(...)` 求和得到的是
   Python `float`，不是 Tensor：

   ```text
   TypeError: sqrt(): argument 'input' (position 1) must be Tensor, not float
   ```

   （job 74783702，真残差核算那一步。）用 `math.sqrt(sum(...))`。
   已修进 `perambulator_case.py` 与 `perambulator_quda_bench.py`。

7. **QUDA 侧走 `benchmark_quda_lime_mpi._build_fields` 时 T 边界被硬编码成周期。**
   `_build_fields` 造 `core.LatticeInfo(latt_size, 1, 1.0)`（`t_boundary=1`），
   `_build_dirac` 传 `anti_periodic_t=False`。所以
   `perambulator_quda_bench.py` 只接受 `--t-boundary 1`，**QCU 侧必须同时传
   `--t-boundary 1`**。QCU 侧默认是 `-1`（`:676` 把 `U[:,:,3,:,:,:,-1] *= -1`），
   不统一就两侧解的不是同一个算符。

## ✅ perambulator 端到端实测（2026-12-03 20:0x–20:3x，两侧都跑通）

作业 `74783898`（QCU，`--gres=dcu:1`）、`74783962`（QUDA 1/2/4 rank 一卡一 rank，
`--gres=dcu:4`）、`74784838`（关掉 smearing 的隔离诊断）。
**两侧统一**：`--lattice 8 8 8 16`（对照档）/ `16 16 16 32`（目标档）、`--ne 4`、
`--sources 0`、`--t-boundary 1`、`--mass 0.1`、`--csw 1.160587196`、`--seed 2026`、
`--dtype c128`、`--tol 1e-8`、`--stout-steps 1 --stout-rho 0.125`。

### A. PyQCU（`--backend qcu`，torch，单进程整格点）

| 格点 | dtype | tol | 迭代（e0..e3） | 真残差（max） | solve 合计 | status |
|---|---|---|---|---|---|---|
| 8³×16 | c128 | 1e-8 | 97 / 98 / 97 / 98 | 9.70e-09 | 70.0 s | PASS |
| 8³×16 | c64 | 1e-6 | **5000** / 78 / 78 / **5000** | 1.94e-06 | 337.5 s | PASS（2/4 未收敛） |
| 16³×32 | c128 | 1e-8 | 114 / 111 / 110 / 112 | 9.85e-09 | 1319 s | PASS |

c64 档 `iterations=5000`（= `--max-iter`）且 `converged=false`：**c64 地板**（见本
skill 精度节，可达下限 ~8.8e-08），不是 perambulator 缺陷。**要真收敛用 c128。**

### B. QUDA（`perambulator_quda_bench.py`，`dirac.invertMultiSrc` 真 MRHS）

判据：`--gres=dcu:N --ntasks=N`、`srun` **不加 `--gpu-bind`**、不设
`CUDA_VISIBLE_DEVICES`。6 档全部 `rc=0` / `status=PASS`。

| 档 | rank | grid | 迭代（e0..e3） | 真残差（max） | solve 合计 |
|---|---|---|---|---|---|
| 8³×16 | 1 | `1 1 1 1` | 57 / 58 / 57 / 58 | 6.93e-09 | 0.29 s |
| 8³×16 | 2 | `2 1 1 1` | 57 / 58 / 57 / 58 | 6.92e-09 | 0.52 s |
| 8³×16 | 4 | `4 1 1 1` | 57 / 58 / 57 / 58 | 6.82e-09 | 0.54 s |
| 8³×16, 3 src | 4 | `4 1 1 1` | 57–58（12 条） | 6.99e-09 | 1.52 s |
| **16³×32** | 4 | `4 1 1 1` | 57 / 57 / 57 / 59 | 6.93e-09 | 2.68 s |
| 8³×16, `--per-spin` | 1 | `1 1 1 1` | 55 / 58 / 57 / 58 | 7.36e-09 | 0.62 s |

**MPI 分域正确**：1/2/4 rank 的迭代数与真残差完全相同；perambulator 的
rank 不变性 `rel_diff` = **1.71e-15（2 rank）/ 1.24e-15（4 rank）** —— 机器精度。
**MRHS 内部自洽**：`invertMultiSrc` 与「四次单独 `dirac.invert`」的 perambulator
`rel_diff = 2.95e-10`，所以 `L5=4` 的四自旋源接法正确。

> ⚠️ 上表显存/耗时都是 `Z100SM` 单卡口径；`setup`（smear + `loadGauge`）不在
> `invert_seconds_total` 里。

### C. 对照表（`8³×16` c128，`t_source=0`，ne=4）

| t_source | PyQCU 残差 | QUDA 残差 | perambulator 相对差 | 状态 |
|---|---|---|---|---|
| 0 | 9.70e-09 | 6.93e-09 | **1.58e-02** | 两侧各自 PASS；perambulator 差 1.6% |
| 5 | 9.84e-09 | 6.99e-09 | 2.07e-02 | 两侧 PASS；差 2.1% |
| 10 | 9.84e-09 | 6.99e-09 | 2.83e-02 | 两侧 PASS；差 2.8% |

三行的残差取该 source time 下 **4 个本征矢的最大值**（PyQCU
`max_residual`、QUDA `max_residual`）。PyQCU 侧 12 条 record 的迭代数
`97/98/97/98`（t=0）、`102/98/99/102`（t=5）、`99/92/100/99`（t=10），
全部 `converged=true`，`solve` 合计 212.2 s。QUDA 侧对应
`qcu/quda_8x8x8x16_*_s3_c128.json`。

目标格点 `16³×32`（c128，4 rank）：PyQCU 残差 9.85e-09、QUDA 6.93e-09，
**perambulator 相对差 6.31e-03**（diagonal 1.30e-03；格点变大后非对角块的相对
权重下降，所以整幅比 8³×16 的 1.58e-02 略小）。

### D. 这 1e-2 级差异是什么（不是新 bug）

按 (i=field spin, j=MRHS slot) 分块看相对差，结构非常干净：

| 块 | |P_quda| | |P_pyqcu| | 比值 | rel_diff |
|---|---|---|---|---|---|
| **i==j（对角 4 块）** | 1.909 (每块) | 1.911 | 1.0006–1.0016 | **9.3e-04 ~ 2.1e-03** |
| i≠j（12 块） | 1.1e-03 ~ 1.3e-02 | 1.4e-03 ~ 1.5e-02 | 0.82–1.72 | **1.7 ~ 2.2（O(1)）** |

- **对角块（占比 99.9995%）只差 1.3e-03（16³）/ 1.6e-03（8³）**，量级与解向量的
  归一化/收敛容差差异一致。
- **非对角块小 3 个数量级（1e-3 对 1.9），O(1) 相对差只出现在那里**。
- **排除了 smearing**：`--stout-steps 0` 的隔离作业（`74784838`）给出
  full `1.52e-02` / diagonal `2.96e-03`，与带 1 步 stout 的 `1.58e-02` / `1.8e-03`
  同量级 —— **不是 stout 实现差异**。

**归因（与任务书 D 的主体一致，但根因已在本 skill 更精确地定位过）**：
这是 PyQCU 与 QUDA 的 **Wilson dslash 自旋结构差异**，本 skill 前面
「🎯 0.73 差异的根因」与「E. 真正剩下的差异」两节已给出实测证据：
`data/tmp/quda-lime/doc_540_quda_conj.json` 在单位规范 + delta 源下显示 QUDA 的
t 方向 hop 只有 1 个非零分量（`−2κ, 0, 0, 0`），而 textbook / PyQCU 侧是
`−κ,−κ,+κ,−κ`。perambulator 的**非对角块**正是这种"spin a 的源 → spin b 的解"
的通道，所以它对自旋结构差异最敏感；对角块由 clover 主导（clover 在
`γ→iγ` 与 hop 重排下都更稳），因此只差 1e-3。

**判据（历史；当前生产对照请直接用 `compare_solutions.py`）**：
1. 旧套件建议不逐点比解向量或 perambulator 非对角块；当前
   `benchmark_quda_lime_mpi.py` 输出与 PyQCU 同基，L24 raw point 已直接
   比对到 `2.60e-6`（c64）/`2.69e-8`（c128），应以现行
   `refer/huzc/compare_solutions.py` 与 `--solution-compare` 验收为准。
2. 跨实现做 perambulator **正确性**门时，用**范数比**（实测 1.0013–1.0020）、
   **对角块 rel_diff**（1e-3 量级）、**迭代数与真残差**、以及**每侧的
   MPI rank 不变性**（1e-15）。这些都与自旋基/算符写法无关或弱相关。
3. 若要求非对角块也一致，必须先修 PyQCU 侧 Wilson 项的 hop 接线（t 方向），
   那是**另一个任务**，不是 perambulator 驱动的问题。

### E. 复现

```bash
sbatch data/tmp/slurm/peramb-qcu.sbatch          # A 档：1 rank QCU，4 个形态
sbatch data/tmp/slurm/peramb-quda.sbatch         # B/C 档：1/2/4 rank QUDA + 16³×32 + 3 源 + per-spin 对照
sbatch data/tmp/slurm/peramb-nosmear.sbatch      # D 档隔离诊断：--stout-steps 0
```

驱动：`pyqcu/testing/simple/perambulator_case.py`（`--backend qcu|quda`）与
`pyqcu/testing/simple/perambulator_quda_bench.py`（QUDA 侧走
`benchmark_quda_lime_mpi` 的 `_configure_cuda_device` / `_load_pyquda_modules` /
`_activate_pyquda` / `read_lime_metadata` / `_build_fields` / `_build_dirac`，
不重新实现 gauge/fermion 构造）。

产物：`data/tmp/perambulator/{qcu,quda}_<lat>_<ranks>r_ne4_s*.{json,npy}`。


## ✅ [16,16,16,32] perambulator 三档 rank 实测 + 跨后端**范数不可比**的发现（2026-12-03）

用户明确要求的最终验证。**每个 run 都传了 `--report --save-perambulator`。**

复现脚本：`data/tmp/slurm/peramb-16x16x16x32-ranks.sbatch`（QUDA 1/2/4 rank）、
`data/tmp/slurm/qcu1632-s0.sbatch`（PyQCU 1 rank）、
`data/tmp/slurm/qcu1632-watch.sh`（等待器）。
对照脚本：`pyqcu/testing/simple/peramb_compare_basis_free.py` → 产物
`data/tmp/peramb-1632/comparison_basis_free.md`。

### 参数（两侧完全一致）

```
--lattice 16 16 16 32 --ne 4 --dtype c128 --tol 1e-8 --max-iter 2000
--mass 0.1 --csw 1.160587196 --t-boundary 1 --seed 2026
--gauge random --gauge-sigma 0.12
--stout-steps 1 --stout-rho 0.125 --stout-dir-ignore 4
QUDA: --sources 0 16（8 条记录/档）   PyQCU: --sources 0（4 条记录）
```

`mass=+0.1` → `kappa=0.121951 < kappa_c=0.125`，**非奇异**算子（不用 historical `-0.277`）。

### 1. 三档 rank 实测（作业 74785040，节点 `c10r4n05`，`TRES=...gres/dcu=4`）

一卡一 rank：`--gres=dcu:N --ntasks=N`，**不加 `--gpu-bind`、不设 `CUDA_VISIBLE_DEVICES`**。
`UCX_MODULES=-cuda` 来自 `~/env.sh:208`。

| rank | grid | 残差 max（8 条） | 迭代（8 条） | 单次反演 | 反演总耗时 | GFLOP/s | 设备内存（QUDA 自报） | 状态 |
|---|---|---|---|---|---|---|---|---|
| 1 | `1 1 1 1` | 7.3698e-09 | 56~59 | 0.235 s | 1.876 s | 33.8~36.0 | 412.4 MiB | **PASS** |
| 2 | `2 1 1 1` | 7.3627e-09 | 56~59 | 0.192 s | 1.540 s | 33.9~36.2 | 210.8 MiB | **PASS** |
| 4 | `4 1 1 1` | 7.3727e-09 | 56~59 | 0.188 s | 1.505 s | 34.1~36.4 | 112.0 MiB | **PASS** |

- **迭代数三档逐条相同**（`[57,56,57,59,58,58,57,58]`），真残差三档同量级
  （7.3627~7.3727e-09，差异是 MPI 归约顺序，不是物理）。
- **rank 等价性（硬判据）**：2 rank vs 1 rank 的 perambulator 逐点
  `rel_diff = 3.7213e-15`、`maxabs = 6.8834e-15`；4 rank `3.2330e-15` / `6.8834e-15`。
  `‖P‖` 比值 1.0000000000000000 / 0.9999999999999996 → **机器精度**。
  MPI 格点分域正确，perambulator 与分区方式无关。
- **设备内存是本页新增的实测列**：QUDA 自报 `Device memory used` 随 rank 数近似
  线性下降（412.4 → 210.8 → 112.0 MiB），因为 gauge/clover 场按 x 分域。
  torch 侧 `max_memory_allocated` 给出 1223.994 MiB（1/2/4 rank 完全相同），
  它是**整个 rank 0 进程**的峰值（含 PyQUDA host staging + pinned），与 QUDA 自己
  统计的 device 字段口径不同，不要混用。

**加速比仍是负收益**：单次 0.235 → 0.192 → 0.188 s（1.25×），总 1.876 → 1.505 s
（1.25×）。16³×32 对 4 张卡还是太小，`stout` 的 setup 成本（0.041 → 0.392 → 0.265 s）
把收益吃掉。**perambulator 的 rank 对照用途是正确性，不是性能。**

### 2. PyQCU 侧状态：**PASS**（作业 74787176，节点 `c06r2n07`）

| 后端 | rank | grid | 残差 max | 迭代 | 单次反演 | 反演总 | 设备内存 | 状态 |
|---|---|---|---|---|---|---|---|---|
| PyQCU torch | 1 | `1 1 1 1` | 9.8501e-09 | 110~114 | 329.3 s | 1317.3 s | 5568.0 MiB | **PASS** |

`records[*].converged` 全部 `true`，`per_rhs` 迭代 106~114，`tol=1e-8` 真达标。
`operator_build_seconds=0.180`、`stout.seconds=2.834`。

#### 2.1 前两次提交是被**外部 scancel**，不是数值失败（重要，别误判）

| 作业 | 段 | Elapsed | sacct State |
|---|---|---|---|
| 74785040 | PyQCU 段（2 源） | 00:18:40 | `CANCELLED by 253821` |
| 74785795 | PyQCU 1 rank（2 源） | 00:39:39 | `CANCELLED by 253821` |

`CANCELLED by 253821` 是**同一个 uid 的另一个会话**发的 `scancel`（253821 就是本账号），
`--time` 当时还差 2 小时以上，作业日志里也没有任何 Python 异常。
**判据：`sacct` 的 State 要看清是 `TIMEOUT` 还是 `CANCELLED by <uid>`。**
最终用**单源**（4 次反演 ≈ 22 min）跑完，避开被外部打断的窗口。

#### 2.2 `--ne` 不能为了省时间而改小

`build_global_eigenvectors` 的 RNG 种子里带 `ne`：
`default_rng([seed, 0x9E3779B9, ne])`。把 `ne` 从 4 降到 2 会得到**不同**的本征矢基，
两侧就不再是同一组 `phi_e`，范数也不能比。**要减成本只能减 `--sources`。**

#### 2.3 耗时对照（同格点、同 ne、同 c128）

| 后端 | 单次 MRHS 反演（4 RHS） | 相对 |
|---|---|---|
| QUDA 1 rank | 0.235 s | 1× |
| QUDA 4 rank | 0.188 s | 1.25× |
| PyQCU torch 1 rank | **329.3 s** | **1400×** |

PyQCU 是纯 `torch.einsum` 实现（`solve_mrhs(backend='torch', variant='diagonal')`），
不是公平基线；但迭代数 110~114 vs QUDA 56~59 是**算符/预条件不同**，可直接比。

### 3. ⚠️ 关键诚实声明：`‖P‖` **不是**基无关判据（本轮实测推翻了上一节的预期）

上一节（ne=1，16³×32）曾把 `‖P‖` 比值 1.0016 当作"两侧在做同一件事"的判据。
**本轮 ne=4、共同 source 0 的实测否证了它**：

| tag | ‖P‖（source 0） | 与 QUDA 1r 的比 |
|---|---|---|
| quda_1r / 2r / 4r | 7.5951474156e+00 | 1.00000000 |
| qcu_1r_s0 | 3.8031434407e+00 | **0.50073333** |

不是小的归一化偏差，而是**差 2 倍**。拆成自旋对角/非对角两块后原因很清楚：

| tag | ‖diag‖² | ‖offdiag‖² | 非对角占比 | ‖diag‖ | ‖offdiag‖ |
|---|---|---|---|---|---|
| quda_1r | 14.421566 | 43.264698 | **0.7500** | 3.79757371 | 6.57759061 |
| qcu_1r_s0 | 14.463766 | **0.000134** | **0.0000** | 3.80312579 | **0.01158796** |

| tag | ‖diag‖ 比 | ‖offdiag‖ 比 |
|---|---|---|
| quda_2r | 1.00000000 | 1.00000000 |
| quda_4r | 1.00000000 | 1.00000000 |
| qcu_1r_s0 | **1.00146201** | **0.00176173** |

**读法（这是本页最重要的结论）**：

- **自旋单态（`i==j`）部分两侧一致到 1.5e-3**（1.00146）—— 说明两侧在算同一件事、
  归一化没有错、κ/csw/stout/本征矢都对齐。
- **自旋非单态（`i≠j`）部分 PyQCU 基本为 0**（`‖offdiag‖=0.0116`），而 QUDA 占
  `‖P‖²` 的 **75%**（`‖offdiag‖=6.58`）。差 **568 倍**。
- 所以 `‖P‖` 的比值 **0.5007** 完全是**非对角块的有无**造成的，不是 2 倍归一化。
  **`‖P‖` 只在自旋空间做酉换基时不变；两侧的 hop 投影不同 ⇒ 算符本身不同 ⇒
  范数不可比。**上一节"‖P‖ 比值 1.0016 可作判据"的用法**在本轮被否证**，
  不要再照抄。

### 4. 为什么非对角块会差这么多（与已有根因一致）

本页「🎯 0.73 差异的根因」§E 已实测：单位规范 + delta 源下 QUDA 的 hop 对角系数是

| 方向 | textbook `(1−γμ)` | QUDA 实测 |
|---|---|---|
| x | `−κ, −κ, −κ, −iκ` | `−κ, 0, 0, +iκ` |
| t | `−κ, −κ, +κ, −κ` | **`−2κ, 0, 0, 0`** |

PyQCU 侧该探针与 textbook 逐位一致（`rel = 0.0`）。QUDA 的 hop 把**非对角自旋分量
置零**（x/y/z 各只剩 2 个分量、t 只剩 1 个）。这正好解释了本轮：

- perambulator 的 **`i≠j` 块就是 hop 的非对角自旋分量**的投影 ⇒ QUDA 有（75%），
  PyQCU 没有。
- 对角的 `i==j` 两侧都非零且同量级 ⇒ 很难分辨，只差 1.5e-3。

**结论：这不是新的 bug，是同一个 hop 投影/前后向系数差异在 perambulator 上的显式
表现。** 在根因修好之前：

- ❌ **不能**把 `‖P‖` 比值当跨后端判据（本轮 0.50）。
- ❌ **不能**逐点比 `P`（rel_diff 8.66e-01）。
- ✅ **可以**比：`‖diag(P)‖`（1.5e-3）、各自对自己的真残差、迭代数、耗时、
  `diag(P)` 的逐点值。
- ✅ QUDA **各 rank 之间**的逐点 `rel_diff`（3.2~3.7e-15）与 `‖P‖` 比（1.0000000）
  仍然是硬判据 —— 那对照的是**同一个算符**，不存在基差异。

### 5. 复现

```bash
sbatch data/tmp/slurm/peramb-16x16x16x32-ranks.sbatch   # QUDA 1/2/4 rank + 汇总
sbatch data/tmp/slurm/qcu1632-s0.sbatch                 # PyQCU 1 rank（单源）
python3 pyqcu/testing/simple/peramb_compare_basis_free.py \
  --report data/tmp/peramb-1632/{quda_1r,quda_2r,quda_4r,qcu_1r_s0}.json \
  --quda data/tmp/peramb-1632/quda_{1,2,4}r.npy \
  --qcu  data/tmp/peramb-1632/qcu_1r_s0.npy \
  --out  data/tmp/peramb-1632/comparison_basis_free.md
```

## perambulator 16³×32 验收矩阵（2026-12-04，c128）

配置：mass 0.1、csw 1.160587196、随机 SU(3)（σ=0.12、seed 2026，init 前 CPU 生成）、
stout 0、tol 1e-8、max-iter 2000、源时间 0。

**ne=2，双本征向量，六档全 PASS**：

| 档 | 网格 | qcu 真残差 | QUDA 真残差 | qcu 迭代 | QUDA 迭代 |
|---|---|---|---|---|---|
| 1 rank | [1,1,1,1] | 9.76e-09 | 6.29e-09 | 154 | 79 |
| 2 rank | [2,1,1,1] | 9.76e-09 | 6.37e-09 | 154 | 79 |
| 4 rank | [2,1,2,1] | 9.76e-09 | 6.38e-09 | 154 | 79 |

判据：
- **qcu vs QUDA：1/2/4 rank 都是 4.961e-10**（逐本征 6.217e-10 / 3.253e-10）。
  三个 rank 数给出同一个值，说明残差来自后端差异而不是分区。
- qcu 分区：2vs1 3.125e-15、4vs1 3.189e-15；QUDA 分区：4.599e-15 / 3.684e-15。
- 4⁴×8 小格双源（t=0 与 t=3）交叉验证：qcu vs QUDA **1.23e-11**，
  源 t=3 同时证明 t 相关 QDP parity 正确。

**规模上限（硬约束）**：16³×32 + `--ne 4` 的 qcu 侧超出 30 min 作业预算
（1 rank 单 RHS 16 分钟未完成；QUDA 侧已完成，残差 6.46e-11 / 405 it）。
ne=4 的跨后端结论不成立，不要引用；要覆盖 4 个本征向量需拆成多个短作业或缩小格点。

**合并版本的一个遗留缺陷**：分支同步过来的 `perambulator_case.py` 里
`check = dirac.matMultiSrc(solution)` 仍直接作用于解。该调用原地覆写输入，
于是保存与收缩的是被 matvec 破坏的场。必须
`check_input.data[...] = solution.data.clone()` 后对副本调用；两个驱动都已修。

## perambulator 跨后端验收矩阵（2026-12-04，最终代码）

采用「gauge 在 `pyquda.init` 前生成 + 直接旋转源 `S e_slot` + 逐 slot
`dirac.invert` + `matMultiSrc` 作用于克隆」之后，16³×32、c128 的验收矩阵：

### ne=2、双源时间（`--sources 0`，tol 1e-8，mass 0.1，csw 1.160587196）

| 档 | 网格 | 状态 | 真残差 | 迭代 |
|---|---|---|---|---|
| qcu 1/2/4 rank | [1,1,1,1] / [2,1,1,1] / [2,1,2,1] | PASS | 9.762e-9 | 154 |
| QUDA 1/2/4 rank | 同上 | PASS | 6.29–6.38e-9 | 79 |

| 对比 | 相对差 |
|---|---|
| qcu vs QUDA（1 / 2 / 4 rank） | **4.961e-10**（三档同值） |
| qcu 2 vs 1 / 4 vs 1 | 3.1e-15 / 3.2e-15 |
| QUDA 2 vs 1 / 4 vs 1 | 4.6e-15 / 3.7e-15 |

三档跨后端给出同一个 4.961e-10，说明这是两侧算子/精度的固有差异（c128、tol 1e-8，
两侧内部残差同量级），不是分区产物。

### 小格双源（4⁴×8，t=0 与 t=3）
qcu vs QUDA **1.230e-11**（t=0 1.55e-11、t=3 8.21e-12），两侧残差 9.15e-11 /
6.47e-11。t=3 一档同时证明时间相关 parity 映射正确。

### 规模边界（重要）
`--ne 4` 的 16³×32 在**纯 torch 后端不可行**：单 rank 单槽 solve 需 12–16 分钟
以上，超 900 s timeout 与 30 min 作业上限。QUDA 侧 ne=4 单独可完成
（6.46e-11、405 it、形状 [32,4,4,4,2]），但没有 qcu 对侧数据时**不得**给出
ne=4 的跨后端结论。要补这一档只能降格点（如 8³×16）或拆分多次短作业。

### ne=2 六档矩阵（2026-12-04，作业 74859176 / 74859318，最终数据）

配置：`[16,16,16,32]`、c128、mass 0.1、csw 1.160587196、`t_boundary=1`、
`--tol 1e-8`、`--max-iter 2000`、随机 SU(3) seed 2026、`--sources 0`、`--ne 2`、stout=0。

| 档 | 网格 | 真残差 | 迭代 | 形状 |
|---|---|---|---|---|
| qcu 1/2/4 rank | [1,1,1,1] / [2,1,1,1] / [2,1,2,1] | 9.76e-09 | 154 | `[32,4,4,2,1]` |
| QUDA 1/2/4 rank | 同上 | 6.29/6.37/6.38e-09 | 79 | `[32,4,4,2,1]` |

| 判据 | 相对差 |
|---|---|
| qcu 2r vs 1r / 4r vs 1r | 3.125e-15 / 3.189e-15 |
| QUDA 2r vs 1r / 4r vs 1r | 4.599e-15 / 3.684e-15 |
| **qcu vs QUDA（1/2/4 rank）** | **4.961e-10**（三档一致） |
| `Tr_s P` qcu vs QUDA | 3.369e-10 |
| 逐本征向量（4 rank） | 6.217e-10 / 3.253e-10 |

qcu 三档与 QUDA 三档的迭代数、真残差各自完全一致，说明分区方式不改变求解轨迹。
这组数字是「perambulator 与分区方式无关、且与 QUDA 一致」的最终证据；判据用
`P` 本身（两侧已统一到 PyQCU 自旋基），不需要再做基变换。

### ne=4（四个本征向量）闭环：8³×16、2 rank
把格点降到 8³×16 后纯 torch 侧落入预算（34 s 求解）：

| 后端 | 状态 | 真残差 | 迭代 |
|---|---|---|---|
| qcu | PASS | 9.790e-9 | 279 |
| QUDA | PASS | 7.366e-9 | 141 |

perambulator 相对差 **4.259e-10**（eigen 0/1/2/3：2.82e-10 / 5.06e-10 /
4.13e-10 / 4.68e-10）。结论：ne=4 的算法路径正确；16³×32 的 ne=4 只是**机时**
边界，不是缺陷——需要时拆多次短作业或降格点。

### 四方向相位：CUDA 五档全 PASS
`--tier 0 --only cuda/dslash/wilson --backend cuda`、c64、8×8×8×16、1 rank，
`QCU_BOUNDARY_PHASE` 分别取 `1,1,1,1`、`-1,1,1,1`、`1,-1,1,1`、`1,1,-1,1`、
`1,1,1,-1`：五档全 PASS，`relative_error` 均 3.326e-07，`boundary_phase` 正确
记录。配合 KUPL 侧的同类矩阵（`KUPL_BOUNDARY_PHASE`），后端环境变量入口在两个
原生后端上都有实测覆盖。

### 16³×32 ne=4 闭环（2026-12-04）
之前判为「机时边界」的 ne=4 其实是 **tol/max-iter 过严**：`1e-10 / 4000` 让单次
求解工作量翻倍才超 30 min。改用 ne=2 成功档的 `tol=1e-8 / max-iter 2000`，
4 rank 在 314 s 内完成：

| 后端 | 状态 | 真残差 | 迭代 |
|---|---|---|---|
| qcu 4 rank | PASS | 9.753e-9 | 306 |
| QUDA 4 rank | PASS | 6.118e-9 | 156 |

perambulator 相对差 **3.878e-10**（eigen 0/1/2/3：5.61e-11 / 1.52e-10 /
1.61e-10 / 7.41e-10）。教训：判定「超出机时预算」前先确认容差是否与已成功的
档位一致，不要直接把更严的 tol 当作同一问题的配置。
