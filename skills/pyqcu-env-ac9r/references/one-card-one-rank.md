# AC9R 一卡一 rank（1 MPI rank = 1 DCU）：绑定矩阵 + 映射表 + 口径差异

本文件承载 SKILL.md「并行策略：一卡一 rank」节的**全部细节**：那里只留结论与定稿模板。

判据说明：`torch.cuda.device_count()` 与 device **index** 在 `srun` 绑定后都会被
重新编号，**只有 PCI 总线号（`hipDeviceGetPCIBusId`）能证明落在哪张物理卡上**。
节点 `c10r3n14` 的 4 张 Z100SM：`0000:04:00.0` / `0000:26:00.0` / `0000:43:00.0` / `0000:63:00.0`。

## A. 三种绑定方式的探针矩阵

作业 `74773751`（`--gres=dcu:4 --ntasks=4`，7 个探针全部 `rc=0`、全部 4/4 rank 出结果）：

| # | srun 写法 | 每 rank `device_count` | rank 内 `CUDA_VISIBLE_DEVICES` | rank→PCI bus | 判定 |
|---|---|---|---|---|---|
| A0 | 无绑定量（默认） | 4 | `'0,1,2,3'` | 4 rank 都看到全部 4 张 | ✅ **生产推荐** |
| A1 | `--gpu-bind=none` | 4 | `'0,1,2,3'` | 4 rank 都看到全部 4 张 | ✅ 等价 A0 |
| A2 | `--gpu-bind=per_task:1` | 1 | `'0'`（4 rank 全同） | `04`/`26`/`43`/`63`（4 张不同卡） | ⚠️ 卡绑对了，但压垮基准脚本断言 |
| A3 | `--gpu-bind=per_task:1 --gres-flags=enforce-binding` | 1 | `'0'` | 同 A2 | ⚠️ 同 A2，`enforce-binding` 无增量 |
| A4 | `--dcu-bind=per_task:1` | 1 | `'0'` | 同 A2 | ⚠️ 同 A2 |
| A5 | `--dcus-per-task=1` | 1 | `'0'` | 同 A2 | ⚠️ 同 A2 |
| A6 | `--gpu-bind=none` + 程序内 `set_device(local_rank)` | 4 | `'0,1,2,3'` | `r0→04` `r1→26` `r2→43` `r3→63` | ✅ 方式 (c)，等价 A0 |

### 三种方式的结论

- **(a) `--gpu-bind=per_task:1`**：绑定**真的生效**（4 张不同卡，PCI 总线号互不相同），
  但会把每 rank 的 `device_count` 压成 **1** 并把 `CUDA_VISIBLE_DEVICES` 重写成 `'0'`。
  于是 `benchmark_quda_lime_mpi.py::_configure_cuda_device()` 的强扩展断言
  （`local_rank < device_count`）在 rank 1/2/3 上必然失败。
  **`--gpu-bind=none` 反而可用** —— 它等于放弃绑定，回到全卡可见。
- **(b) `--gres-flags=enforce-binding`**：在 `per_task:1` 之上**逐项无差异**（A2≡A3）；
  单独使用不改变可见性。**不要指望它**。
- **(c) 全卡可见 + `set_device(local_rank)`**：**这才是生产路径**，也是基准脚本的既有行为。
  它同时是 A0/A1 的默认结果 —— 所以**默认写法（不加任何绑定量）就已经是一卡一 rank**。

### 负对照：`per_task:1` 与强扩展断言互斥

2 rank + `--gpu-bind=per_task:1` → `status=FAIL`、`stage=select_cuda_device`、`rc=1`
（作业 `74773000`）。因为 `device_count == 1`，rank 1 触发
`local rank 1 exceeds 1 visible CUDA devices`。

要两种兼得只能改基准脚本的断言（不推荐，产品代码不该为测试便利让步）。
**结论：走 A0/A1/A6，不要用 `per_task` 系选项。**

## B. `CUDA_VISIBLE_DEVICES` 为什么会被 srun 覆盖

**它是每进程变量，不是作业级变量。** SLURM 在 fork 每个 task 时按该 task 的 GRES
绑定结果**重写**它，父 shell 里的 `export` 对 task 无效。上表 A0/A2 两行就是对照：

- A0（无绑定量）：srun 写入全部 4 个索引 `'0,1,2,3'` → `device_count=4`
- A2（`per_task:1`）：srun 写入 `'0'`（**4 个 rank 字符串完全相同**）→ `device_count=1`
  但物理卡不同 —— 索引在各自可见集合内重新编号

这正是上一轮 `--gres=dcu:4` 却看到 `device_count == 1` 并报
`local rank 1 exceeds 1 visible CUDA devices` 的直接机制。

## C. rank → device 映射表（作业 `74774013` 实跑，`--gres=dcu:4`）

`device_selection` 原文（全部 `mps_enabled=False`、`cuda_visible_devices='0,1,2,3'`、
`visible_device_count=4`，**无 `--gpu-bind`、无 `--allow-shared-device`**）：

| rank 数 | `--grid` | rank → `device_selection.device` | 互不相同 | 物理卡 PCI bus |
|---|---|---|---|---|
| 1 | `1 1 1 1` | `r0 → 0` | ①（单值） | `0000:04:00.0` |
| 2 | `2 1 1 1` | `r0 → 0`, `r1 → 1` | ✅ | `04` / `26` |
| 4 | `4 1 1 1` | `r0 → 0`, `r1 → 1`, `r2 → 2`, `r3 → 3` | ✅ | `04` / `26` / `43` / `63` |

同结论在作业 `74773751`（节点 `c10r3n14`）逐项复现。

硬件侧证据（`rocm-smi --showuse`，同一作业同一窗口）：

| 档 | 有利用率的卡 | 峰值 `HCU use (%)` |
|---|---|---|
| 2 rank（`74773566`，78 采样点） | **仅 `HCU[0]`、`HCU[1]`** | 100 / 100 / **0** / **0** |
| 4 rank（`74774013`，141 采样点） | `HCU[0..3]` 全部 | 100 / 100 / 100 / 100 |
| 4 rank（`74773000`，83 采样点） | `HCU[0..3]` 全部 | 100 / 100 / 99 / 100 |

2 rank 档那行是**独占性证据**：另两张卡在整个求解窗口内利用率恒为 0，
说明两个 rank 没有跑在同一张卡上（更不是 MPS 分时复用）。

## D. 与"单卡多 rank"的口径差异（两套数字不能混用）

| 口径 | 作业 | `--gres` | `CVD` | MPS / `--allow-shared-device` | 2 rank solve wall | 4 rank solve wall | 性质 |
|---|---|---|---|---|---|---|---|
| **一卡一 rank（生产）** | `74774013` | `dcu:4` | `0,1,2,3` | 否 / 否 | **0.3832 s** | **0.2390 s** | 真实加速 2.63×，每 rank 独占卡 |
| 单卡多 rank（测试便利） | `74769238`/`74769480` | `dcu:1` | `0` | 是 / 是 | 0.7595 s | 0.7064 s | 反而变慢，验证的是共享设备 |

两套的**迭代数（23）与残差（`6.005e-09`）完全相同**、`rel_diff` 也都是 `~3-4e-16` ——
这说明 MPI 格点分域的正确性与"卡怎么分配"无关。
但**只有上表第一行是生产拓扑**；第二行验证的是共享设备，报告里必须标注"非生产拓扑"。

### 1/2/4 rank 性能（两作业互证）

| 作业 | 1 rank solve | 2 rank solve | 4 rank solve | 4 rank 加速比 |
|---|---|---|---|---|
| `74774013`（定稿，干净 `LD_LIBRARY_PATH`，默认 UCX PML） | 0.6297 s | 0.3832 s | 0.2390 s | 2.63× |
| `74773751`（`pml=ob1`） | 0.6299 s | 0.3829 s | 0.2378 s | 2.65× |

`setup`（`phases.gauge_load_setup`，每 rank 的量）：
`74774013` 为 `0.1167 / 0.2729 / 0.2269 s`，`74773751` 为 `0.1158 / 0.1856 / 0.1682 s`。

**关于加速的诚实说明**：4 rank 效率只有 **66%**（2.63–2.65× 而非 4×）。
24³×64 太小压不满 4 卡（每 rank 仅 221184 sites），Halo 交换与 BiCGStab 每迭代 2 次
全局点积的占比偏高；且 `setup` 每 rank 都要重复读 LIME + 建 clover，
**不随 rank 数下降**（反而比 1 rank 高 45%~135%）。
拓扑正确性（`device` 互不相同、`rocm-smi --showuse` 4 卡同时 ~100%）是功能性的，
加速比是规模相关的 —— 要接近线性扩展需要更大的格点。

`rel_diff`（以 1 rank 解为基准）：2 rank `2.97e-16`、4 rank `4.03e-16`
（`maxabs` 3.6e-15 / 4.4e-15）。1 rank 的 `true_res` / `iterations` / 解 `sha256`
（`e3298ff7…730e7`）与历史单卡报告逐位一致。

## E. 复现脚本

| 脚本 | 作用 | 实测结果 |
|---|---|---|
| `data/tmp/slurm/quda-multicard4.sbatch` | **定稿**：干净 `LD_LIBRARY_PATH` + 默认 UCX PML，1/2/4 rank 串行 + `rocm-smi` 采样 + `rel_diff` | `74774013`，三档全 `PASS`，elapsed 00:01:22 |
| `data/tmp/slurm/dcu-1r1card.sbatch` | 三种绑定方式探针矩阵（A0–A6）+ 1/2/4 rank 求解 + 性能表 | `74773751`，7 探针全 `rc=0`，三档全 `PASS` |
| `data/tmp/quda-pyqcu/dcu_bind_probe.py` | 单 rank 探针：`SLURM_PROCID`/`LOCALID`、4 个可见变量、`device_count`、每张卡 PCI 总线号；`setdevice` 模式验证方式 (c) | 被上表调用 |
| `data/tmp/slurm/quda-mc3b.sbatch` | 2 rank `setup` 复核 + 2 卡独占性采样 | `74773566`，2 档 `PASS`，仅 `HCU[0]/[1]` 有利用率 |
| `data/tmp/slurm/quda-mc-mpi-probe2.sbatch` | 定性 `para: 124` 真因（`LD_LIBRARY_PATH` vs `pml=ob1`） | `74773790`，摘掉 DTK cuda 段即 `rc=0` |
| `data/tmp/slurm/quda-mc-mpi-probe.sbatch` | 证伪"多卡才崩"（`CVD=0` 也崩） | `74773744`，3 档全 `rc=134` |
| `data/tmp/slurm/quda-multicard2.sbatch` | MPI 传输层矩阵 + rank→PCI 映射 + 负对照 | `74773000`，筛出 `pml=ob1`；映射 4/4 不同 PCI |
| `data/tmp/slurm/quda-multicard.sbatch` | 第一轮绑定探针（默认 / `per_task:1` / `single:1` / `enforce-binding`） | `74772688`，绑定生效，求解被 UCX abort 打断 |

## F. 踩坑记录（一卡一 rank 专属）

| 症状 | 原因 | 修法 |
|---|---|---|
| `export CUDA_VISIBLE_DEVICES=0,1,2,3` 后仍 `device_count == 1` | srun 按 task 的 GRES 绑定重写该变量 | 不 export；靠默认全卡可见 + `set_device(local_rank)` |
| `per_task:1` 下 `local rank N exceeds 1 visible CUDA devices` | 绑定量把 `device_count` 压成 1，基准脚本强扩展断言触发 | 不要与 `per_task` 系选项混用；用默认（无绑定量） |
| 以为 `--gres-flags=enforce-binding` 能改变可见性 | 在 `per_task:1` 之上无额外效果（A2≡A3） | 绑定正确性一律用 PCI 总线号验证 |
| 用 device index 判断"是否独占一张卡" | 绑定后每进程 index 从 0 重编号，4 个 rank 可能都是 index 0 | 用 `hipDeviceGetPCIBusId` 或 `rocm-smi --showuse` 的 `HCU[n]` |
| `MPI_Init` 阶段 `abort(6)` + `CUdevice_attributeTohipDeviceAttribute, para: 124` | `LD_LIBRARY_PATH` 含 DTK CUDA 兼容层，UCX 加载到 `libcuda.so.1` 桩并问它不认识的枚举 124。**与卡数无关** | 摘掉 `*/dtk-25.04.2/cuda*`（推荐）或 `OMPI_MCA_pml=ob1`；`UCX_TLS` 无效 |
| `rocm-smi --showmemuse` 无输出 | 该 DTK 下的现象 | 用 `--showuse` 的 `HCU[n] : HCU use (%)` 做独占证据 |
