---
name: pyqcu-env-nsls
description: |
  当在 NSLS 鲲鹏集群（`10.44.9.4` / `q_hpcapp` / Kunpeng-920 aarch64）上运行、构建或
  基准 PyQCU 时使用；覆盖 LX2 `dsub` 提交、NUMA 与内存绑定的三层配置（调度器 / MPI /
  KUPL 库）、HBM 片上内存与该机器的特有陷阱。
metadata:
  openclaw:
    emoji: 🖥️
---

# pyqcu-env-nsls — NSLS 鲲鹏集群的 PyQCU 环境

本技能把 NSLS 集群（`10.44.9.4`、队列 `q_hpcapp`、Kunpeng-920 aarch64）上已经
**实测验证**的配置完整记录：**既能直接套用**（照抄 `#DSUB` 头与绑定环境变量），
**也能据此重新配置出完全一致的环境**（按 `references/` 逐层核对，用
`scripts/nsls_probe.sh` 复测）。

所有数字都是 2026-12-02 在该集群上实测，不是推断。凡是本文件与仓库里更早的文档冲突，
**以这里为准**并以实测输出为准。

## 生产默认配置（硬性，2026-12-10 用户指令）

NSLS 每个计算节点的**默认优先配置**，所有生产与性能测试以此为基准：

- **rank=16、thread=18**：`mpirun --oversubscribe -np 16 --map-by ppr:1:numa
  --bind-to none`，`KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=18`
  （每 rank 一个 NUMA 域、18 线程；37 线程/rank 的单步迭代明显更慢）。
- **强制使用 HBM**：`KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind
  KUPL_REQUIRE_MEMORY_BIND=1`（16 rank ↔ 16 个 4 GiB HBM 域一一对应）。
  严格绑定要求**每 rank 峰值 ≤4 GiB**：BiCGStab 实测 869 MB 可行；
  KUPL MG 当前超域会 SIGKILL（需内存瘦身，见仓库 logs/v20261210.txt §13.8）。
- 作业头：`#DSUB -N 1 -rpn 1 -R "cpu=288;mem=96G"`，或
  `#DSUB --mpi hmpi -N 16 -rpn 16 -R "cpu=18;mem=8G"`。
- **大页必须开启**：`KUPL_HUGEPAGE=1`（C++ 对分配 `madvise(MADV_HUGEPAGE)`；
  无大页历史实测慢至 95×，当前 16×18 下实测单步 0.145 s vs 0.023 s）。
- **4/8 rank 全面禁止**。
- **多节点扩展**：以上是**每节点**默认配置；N 个节点 = **16N rank × 18 线程**，
  每个节点各自强制 HBM（`local+16` 逐节点映射到该节点的 16 个 HBM 域）。
  启动 `mpirun --oversubscribe -np $((16*N)) --map-by ppr:1:numa --bind-to none`；
  作业头 `#DSUB -N N -rpn 1 -R "cpu=288;mem=96G"`（single）或
  `#DSUB --mpi hmpi -N $((16*N)) -rpn 16 -R "cpu=18;mem=8G"`（mpi）。
  网格随节点数扩展（如 t 切分 `grid=[1,1,1,16N]`）。

## 先看这里：十条硬约束

1. **登录节点不是计算节点，两者的 NUMA 拓扑完全不同**。`login05` 是 128 CPU / 4 个
   NUMA 域 / 每域 32 CPU；`cn120xx` 是 608 `CPU(s)`（`nproc` 报 **592**）/ **16 个
   CPU 域** / 每域 **38** CPU / 另有 **16 个只有内存的 HBM 域（16–31，各 4 GiB）**。
   在登录节点上验证绑定会得到完全不同的结论，**绑定相关的一切必须在计算节点上测**。
   见 [`references/environment-facts.md`](references/environment-facts.md) §2。
2. **`source /work_ssd/software/HPCKit/25.2.1/setvars.sh` 不可省**。不 source 则计算
   节点没有 `mpirun`（`RC=127`，十几秒结束）、`cmake` 报
   `Could not find CMAKE_ROOT`。`dsub --mpi hmpi` 只是调度器声明，**不会**把 MPI
   加进 `PATH`。**但它不能直接在作业脚本里 `source`**：`dsub -s` 以 `bash job.sh`
   执行，`$0 == $BASH_SOURCE`，`setvars.sh` 会判定"未被 source"并 `exit`，作业静默
   结束（见 [`references/traps.md`](references/traps.md) §19）。必须在子 shell 里
   用 `.` 载入，或改成 `bash -lc 'source ...; ...'`。
3. **提交必须 `dsub -s job.sh`**。直接 `dsub job.sh` 会丢掉整个 `#DSUB` 资源块，
   作业按 1 CPU / 128 MB 启动。
4. **`-R cpu=N` 不缩小 cpuset**。实测申请 `cpu=4` 的文件仍然能看到整节点 592 个
   CPU。想限制只能靠 MPI 的 `--bind-to` 或 KUPL 的 `KUPL_NUMA_BIND`。
   见 [`references/node-binding.md`](references/node-binding.md) §1.1。
5. **只写 `--map-by` 不写 `--bind-to`，MPI 绑定完全不生效**。实测
   `--bind-to none` 与 `--map-by ppr:1:numa --bind-to none` 输出**逐字相同**，
   两个 rank 都拿到 592 个 CPU。这是本技能最重要的一条。
6. **`KUPL_NUMA_BIND=1` 与 `OMP_PROC_BIND`/`OMP_PLACES`/`GOMP_CPU_AFFINITY`/
   `KMP_AFFINITY` 互斥**，设了就抛错。作业脚本里先 `unset` 这四个变量——从登录
   节点继承下来的值会被带进作业。
7. **`KUPL_OMP_THREADS` 的上限是该 rank 分到的 NUMA 切片大小**，不是域的 38、更不是
   节点的 608。2 rank 时每 rank 得整个 37-CPU 域（上限 37）；32 rank 时得 18；
   **单 rank 时切片只有约 2**，`TH=18` 会被直接拒绝。
   见 [`references/node-binding.md`](references/node-binding.md) §3.2。
8. **`/tmp` 是节点本地的**。登录节点写的 `/tmp/foo.py` 在计算节点上不存在
   （`can't open file`）。作业要用的脚本一律放 `/home/share/nsls_yangyb/`。
9. **本集群没有 GPU**。只有 KUPL（CPU）与 Torch 后端；`build-nv.sh` 不适用。
   `python -m pyqcu --selftest` 在此应为 `torch PASS / kupl PASS / cuda SKIP`。
10. **同步源码后必须重编 KUPL，否则 `import pyqcu.kupl.qcu` 直接失败**。绑定在
   import 时校验每个导出符号；KUPL 应有 **41** 个，缺任何一个（实测旧库缺
   `applyStoutSmearQcu`，只有 40 个）就抛 `undefined symbol`。见
   [`references/traps.md`](references/traps.md) §21。

## 快速套用（已配置好的机器）

```bash
ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
source /work_ssd/software/HPCKit/25.2.1/setvars.sh
export PATH=/work_ssd/software/HPCKit/25.2.1/hmpi/bisheng/release/hmpi/bin:$PATH
export PATH=/work_ssd/software/soft/tool/anaconda3/2023.3/bin:$PATH
export OMPI_MCA_rmaps_base_oversubscribe=1
cd /home/share/nsls_yangyb/PyQCU-main && source ./env.sh
python3 -m pyqcu --selftest          # 期望 torch PASS / kupl PASS / cuda SKIP
EOS
```

注意两点：`bash -ls` 是必需的（非登录 shell 没有上述 `PATH`）；SSH banner 会打印
三行，`2>/dev/null` 或 `grep -v` 过滤掉，否则会把 banner 当成命令输出。

## 绑定配置速查（三种，按调度器给了什么选）

| 场景 | 环境变量 | `mpirun` | 实测结果 |
|---|---|---|---|
| **A** 调度器已给 NUMA cpuset | `KUPL_NUMA_BIND=0 KUPL_OMP_THREADS=37` | `--map-by ppr:1:numa --bind-to numa` | `cpuset=0-36` / `38-74`，`bound_threads=0`（**正常**） |
| **B** 库内绑定（`single` 模型默认） | `KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=18` | `--map-by ppr:1:numa --bind-to none` | `cpuset=0-17` / `38-55`，`bound_threads=18` |
| **C** HBM 片上内存 | `KUPL_NUMA_BIND=1 KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind KUPL_REQUIRE_MEMORY_BIND=1 KUPL_OMP_THREADS=18` | `--map-by ppr:1:numa --bind-to none` | `memory_node=16`/`17`，`memory_policy=bind` |

完整语义、分配公式与验证方法见
[`references/node-binding.md`](references/node-binding.md)。**绑定是配置项不是调优
旋钮**：同题 A/B 在未绑定与绑定之间差两个数量级（16 rank `196.00 s` vs `2.06 s`）。

## 作业模板

见 [`references/scheduler.md`](references/scheduler.md) §6，或直接用
[`scripts/nsls_job_template.sh`](scripts/nsls_job_template.sh)：改 `-J` 名称与；拼写检查：`scripts/check-nsls-spelling.sh`
`run_payload()` 即可。

```bash
#DSUB -n pyqcu-run
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=38;mem=48G"
#DSUB -T 900
#DSUB -oo /home/share/nsls_yangyb/run.out
```

`-N 1 -rpn 1` 是 `single` task model：整节点给一个 task，`mpirun` 在作业**内部**
拉起。一个 dsub 作业 = 一个 task = 整个驱动，**外层不能再包 `mpirun`**（递归 MPI）。

## 从零重建（新账号 / 新机器）

| 步骤 | 动作 | 验收 |
|---|---|---|
| 1 | `ssh` 到 `10.44.9.4`，确认仓库在 `/home/share/nsls_yangyb/PyQCU-main` | `ls $REPO/pyqcu` |
| 2 | `source /opt/batch/cli/envs/profile.env`，确认 `dsub` 可用 | `command -v dsub` |
| 3 | `source HPCKit/25.2.1/setvars.sh` + conda `2023.3` 进 `PATH` | `mpirun --version` 是 4.1.6rc4 |
| 4 | 在登录节点核对 Python 栈 | torch **1.12.1**、numpy 1.23.5、h5py 3.7.0（`mpi=False`） |
| 5 | 提交 `scripts/nsls_probe.sh`，核对拓扑与绑定 | `nproc=592`、16 个 CPU 域、16 个 4096 MB 域 |
| 6 | 构建 KUPL（**每次同步源码后都要重做**） | `bash cpp/kupl/qcu/make.sh`，再 `nm -D ... \| grep -c ' T '` 应为 **41**（少于 41 = 过期库） |
| 7 | 在计算节点跑 `python -m pyqcu --selftest` | `torch PASS / kupl PASS / cuda SKIP` |

## 实测基线（判断"是否复现成功"）

`cn12089`，2 rank，`ppr:1:numa`，`KUPL_NUMA_BIND=1`，`KUPL_OMP_THREADS=18`：

```text
PYQCU::KUPL::TOPOLOGY:
 local_rank=0 local_size=2 numa_nodes=16 cpu_node=0 cpuset=0-17  memory_node=0
 memory_policy=preferred memory_bound=true threads=18 bound_threads=18 source=sysfs
PYQCU::KUPL::TOPOLOGY:
 local_rank=1 local_size=2 numa_nodes=16 cpu_node=1 cpuset=38-55 memory_node=1
 memory_policy=preferred memory_bound=true threads=18 bound_threads=18 source=sysfs
```

`numa_nodes=16`、`source=sysfs`、`bound_threads == threads` 三条同时成立才算绑定
生效。`source=affinity-fallback` 表示读不到 sysfs，此时**不可信**。

单 rank、`KUPL_NUMA_BIND=0` 时看到的是

```text
local_rank=0 local_size=1 numa_nodes=16 cpu_node=-1 cpuset=none
memory_node=-1 memory_policy=default memory_bound=false threads=18 bound_threads=0 source=sysfs
```

`cpu_node=-1` / `cpuset=none` / `bound_threads=0` 在**这个配置下是正常的**：库不接管
CPU 放置。不要把它当失败去改配置。

`python -m pyqcu --selftest` 的实测基线（单 rank，`cn12089` / `cn12042` 两次一致）：

```text
  torch : PASS iterations=77 residual=1.541e-06 cpu
  kupl  : PASS iterations=17 residual=2.499e-07 cpu   （12-03 复测 2.418e-07）
  cuda  : SKIP torch.cuda.is_available() is False
overall: PASS
```

多 rank 下 kupl/cuda 两层会静默 SKIP——见
[`references/traps.md`](references/traps.md) §17。

## 探针（`scripts/nsls_probe.sh`）的用法与验收

```bash
scp skills/pyqcu-env-nsls/scripts/nsls_probe.sh nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/
ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
source /opt/batch/cli/envs/profile.env
cd /home/share/nsls_yangyb
PYQCU_KUPL_LIB=/home/share/nsls_yangyb/PyQCU-main/cpp/kupl/qcu/build-<tag>/libqcu.so \
  dsub -s nsls_probe.sh
EOS
```

读 `nsls_probe.out`，**验收是 10 个 section 都有内容**：

```bash
grep -cE '^=== [0-9]' "$SHARE/nsls_probe.out"    # 10
```

2026-12-03 在 `cn12042` 上的完整闭环实测（`PYQCU_KUPL_LIB` 指向重编的 41 符号库）：

| section | 结果 |
|---|---|
| 1 host | `cn12042`，`nproc 592`，`CPU(s) 608`，32 NUMA |
| 2 cpuset | 整节点 592 个 CPU（`-R cpu=38` 没裁剪） |
| 3 NUMA | 16 个 CPU 域（每个 38）+ 16 个 4096 MB 域，`offset +16`，distance 61 |
| 4 sysctl | `numa_balancing=0`，THP `[always]` |
| 5 toolchain | `mpirun 4.1.6rc4`、`cmake 3.22.0`、`gcc 10.3.1`、Python 3.10.9 |
| 6 stack | numpy 1.23.5 / h5py 3.7.0 (`mpi=False`) / torch **1.12.1** |
| 7 MPI 绑定 | `--bind-to none` → 两 rank 各 **592**；`ppr:1:numa --bind-to numa` → 各 **37** |
| 8 KUPL 绑定 | 库 41 符号；B `0-17`/`38-55`、A `0-36`/`38-74`（`bound_threads=0`）、C `memory_node=16`/`17` `policy=bind` |
| 9 调度器 | 计算节点无 `djob`——按设计显式报告，不在作业里伪造 |
| 10 DONE | — |

## 生产路径上的绑定实测（不只是探针）

探针证明"绑定生效"，下面的数字证明"绑定值得"——同一次分配、同一 gauge/source、
8 rank × 9 thread、L24、`2x2x2x1`，六个臂背靠背：

| 臂 | iterations | final_true_residual | wall (s) | 相对 |
|---|---:|---:|---:|---:|
| 库内绑定 `KUPL_NUMA_BIND=1` | 18 | 6.862e-07 | 0.5906 / 0.5865 | 1.00 |
| + HBM `local+16` `policy=bind` | 18 | 6.862e-07 | 0.5824 | 0.99 |
| 不绑定 `KUPL_NUMA_BIND=0` | 18 | 6.862e-07 | 0.9076 / 0.9069 | **1.54** |
| 不绑定 1 线程 | 18 | 6.862e-07 | 0.8534 | 1.45 |

**迭代数与真残差逐位相同**，所以绑定没有改变数值路径；不绑定慢 **1.54×**，两轮组内
离散 <1%。**HBM 没有收益**（差 1.4%，在离散内），不要沿用这一条去宣称片上内存有用。

驱动：[`scripts/nsls_binding_bench.sh`](scripts/nsls_binding_bench.sh)；实验设计与
判读顺序见 [`references/binding-benchmark.md`](references/binding-benchmark.md)。
注意 `solve_case.py` 内部硬编码 `--bind-to none` 并自己拉起 `mpirun`，所以这条入口
只能测"库内绑定 vs 不绑定"；配置 A（调度器绑定）要直接调 `kupl_multigrid.py`。

## 四个特性的正确性实测（stout / laplace / boundary phase / MRHS）

`cn12040`，41 符号库，L4⁴ c64，[`scripts/nsls_feature_correctness.py`](scripts/nsls_feature_correctness.py)：
驱动：`scripts/nsls_feature_correctness.py`（主）、`scripts/_nsls_boundary_child.py`（边界相位子进程）、`scripts/nsls_feature_job.sh`（作业外壳）。
**22 项全部 PASS**。

| 特性 | 判据 | 实测 |
|---|---|---|
| stout | 组合律 `1+1 == 2` 与 **`1+2 == 3`**（nstep=3 才触发 ping-pong 指针重复） | 都是 `0.000e+00` |
| stout | 酉性 / 与 Torch 参考 | `4.771e-07` / `3.014e-07` |
| stout | **单位场 → 2/3**（Torch 约定，不是不动点） | `U'_00 = 0.666667` |
| laplace | 常数色矢量精确零模 / 厄米性 | `0.000e+00` / `0.000e+00` |
| laplace | 平面波本征值 vs 解析 `6−2Σcos` | `λ=2.000000`，`rel=2.76e-16` |
| boundary | 时间/空间相位都改变算子且彼此不同 | `5.0e-02` / `1.25e-01` / 差 `1.75e-01` |
| mhrs | KUPL fail closed 且**算子零调用** | `MRHSNotSupportedError`，`calls=0` |

三条容易写错的地方，都在 [`references/feature-correctness.md`](references/feature-correctness.md)：

- **不要断言单位场是 stout 不动点**：KUPL 跟随 Torch 的 `conj(U_ν)` 约定而非 QUDA 的
  伴随约定，单位场被旋转到 **2/3**；断言不动点会合法地失败。
- **`applyWilsonDslashQcu` 是裸 hop 算子**，没有 `(1−κD)`，所以常数场不是零模；
  边界相位要用"相位差"而不是零模来判。
- **`import torch` 需要 `GLIBCXX_3.4.29`**，只有 conda 的 `libstdc++` 有；作业脚本必须
  `export LD_LIBRARY_PATH="$CONDA/lib:..."`，否则登录节点和计算节点都会失败。

## 读取分支

- **下一大阶段任务书（L64 真实生产实测）→ [`logs/v20261210.txt`](../../logs/v20261210.txt)**
  （预任务书；执行时按本技能先复测环境）
- 硬件 / 拓扑 / 工具链 / 版本 / 路径 → [`references/environment-facts.md`](references/environment-facts.md)
- 调度器提交、查询、task model、作业模板 → [`references/scheduler.md`](references/scheduler.md)
- 节点绑定 / 内存绑定 / HBM / 线程上限 → [`references/node-binding.md`](references/node-binding.md)
- 会让人误判的 24 个陷阱 → [`references/traps.md`](references/traps.md)
- 复测脚本 → [`scripts/nsls_probe.sh`](scripts/nsls_probe.sh)、[`scripts/nsls_binding_bench.sh`](scripts/nsls_binding_bench.sh)、[`scripts/nsls_feature_correctness.py`](scripts/nsls_feature_correctness.py)
- 绑定实测的设计与判读 → [`references/binding-benchmark.md`](references/binding-benchmark.md)
- 四特性正确性实测 → [`references/feature-correctness.md`](references/feature-correctness.md)
- 作业骨架 → [`scripts/nsls_job_template.sh`](scripts/nsls_job_template.sh)

## 看门狗阈值速查

| 任务类型 | 健康检查 | 硬终止 | `-T` |
|---|---|---|---|
| 拓扑/绑定探针（实测 20–60 s） | 2 min | 5 min | 300 |
| `python -m pyqcu --selftest`（实测 ~1 min） | 2 min | 5 min | 300 |
| `pyqcu.test --quick` 单节点（实测 ~110 s） | 3 min | 8 min | 600 |
| KUPL 构建（登录节点，实测数分钟） | 5 min | 20 min | — |
| L24 全局 cache 构建（历史 493.6 s） | 10 min | 20 min | 1200 |
| L32 cache 构建（历史触发 600 s 硬超时） | 10 min | 25 min | 1800 |

放宽只在有实测依据时进行，并在作业脚本注释里写明来源与余量倍数；收紧不需依据。

## 本技能不覆盖

- KUPL 的并行语义、内核与性能调优：见 [`pyqcu-kupl`](../pyqcu-kupl/SKILL.md)。
  **本技能只负责"这台机器怎么配"，不重复它的绑定理论。**
- 仓库构建与测试入口规则：见 [`pyqcu-testing`](../pyqcu-testing/SKILL.md) 与根 `AGENTS.md`。
- 其它集群：BSCC（A100）见 [`pyqcu-env-bscc`](../pyqcu-env-bscc/SKILL.md)，
  AC9R（DCU）见 [`pyqcu-env-ac9r`](../pyqcu-env-ac9r/SKILL.md)。

## 维护约定

本集群软件栈变化（HPCKit 版本、节点型号、NUMA 布局、Python/torch 版本）后必须：

1. 提交 `scripts/nsls_probe.sh` 重测；
2. 把新值写进 `references/environment-facts.md` 并按需同步本文件的「实测基线」；
3. 重跑门禁：

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py
bash skills/pyqcu-form/form-audit.sh
git diff --check
```

否则技能会把过期数字当成当前契约——本集群的登录节点与计算节点拓扑不同，最容易
在这里留下错误结论。

## 多节点（跨节点）启动：`drun -mpi pmix`，禁用 mpirun/plm_rsh

**已验证配方（2026-11-17 作业 2155536，cn[19544,19546]，2 节点 32 rank
PASS；见 `docs/pyqcu_test_l48_remote.md` §0.1.6）**：

```bash
# 作业内从调度分配生成 32 行 rankfile（每 rank 18 core）
export CCS_DRUN_RANK_FILE=$OUT/logs/$JOBTAG-rankfile
/opt/batch/agent/tools/drun -mpi pmix -nn 2 -rpn 16 -R core=18 -v -- \
  python3 -B pyqcu/testing/simple/kupl_multigrid.py --lat 48 48 48 96 \
  --grid 2 2 2 4 ...
```

- `drun` 只在**计算节点**存在（`/opt/batch/agent/tools/drun`）；登录节点没有。
- 设置 `CCS_DRUN_RANK_FILE` 后 `-nn/-rpn/-R/-N/--cpu-bind` 会被忽略，实际按
  rankfile 启动；不要因告警误判 rank 数，必须用报告里的 `mpi_size`/`grid`/
  `local_lattice` 复核。
- rankfile 由 `CCS_ALLOC_FILE`（每行 `host total_cores rank_count`）生成；
  `CCS_ALLOC_FILE`/`CCS_RG_0_NODES`/`CCS_JOB_EXEC_NODES` 是 dsub 的分配事实。
- `-rpn` 与 `-R core=` 必须满足 `rank数 × core ≤ 节点可用核`；8 rank/节点 ×
  18 core 超出容量时 `drun` 直接拒绝（改成 `core=9` 即 `rc=0`）。
- 每 NUMA 域有保留核（每域 37 可用、核 37 被保留），连续 `local*width` 会跨过
  保留核，rankfile 的物理槽位要按域拼接（如 `0-35,38-73,...`）。

**不要用 `mpirun` / `plm_rsh` 做跨节点**（2026-12-10 复核）：
- dsub 节点间 ssh 被计算节点 `sshd` 接受后仍 `Connection closed`（不允许 shell），
  `plm_rsh_agent=ssh` 的 mpirun 在 ORTE daemon 阶段失败（"no route"）；
- `plm_donau` 的 `query()` 被拒绝，不得恢复；
- 计算节点没有 `srun`（Slurm 只作为 dsub 后端，`SLURM_CONF` 存在但 slurm 客户端
  不在 PATH）。

**2026-12-10 当前状态**：历史 L48 两节点数据目录已不在本账号（
`PyQCU-main/data/l48_2node_20261117` 不存在）；跨节点生产需按上面的
`drun + CCS_ALLOC_FILE → rankfile` 重新接线（正式端口/`solve_case` 的
hostfile/rankfile 仍为 TODO）。单节点 16 rank 是当前唯一可直接复现的配置。

**2026-12-10 `drun` 实测补充（作业 2475121）**：
- `drun` 存在于计算节点 `/opt/batch/agent/tools/drun`（18 MB，ccs_agent）。
- `drun -mpi pmix -nn 2 -rpn 2 -R core=4 -- hostname` 报
  `drun -R/--cpu-bind/--distribution option is not allowed if dsub -R
  affinity parameters [core|numa|socket] is not specified`
  ⇒ **dsub 作业提交时必须在本作业的 `-R` 里给出 affinity**（如
  `-R "cpu=...;mem=...;core=18"` 或 `numa`），drun 才能设置 rank 资源。
- `CCS_ALLOC_FILE` 实测存在：`.../2475121_allocfile`，内容
  `cn12047 16 2`（host 总核 可跑 rank 数），是 rankfile 的权威输入。
- dsub `-N 2 -rpn 2` 只分到 1 节点（`CCS_NUM_NODES=1`）——`-rpn` 允许
  同节点打包；要强制多节点需 `-rpn 1` 或让资源超出单节点。

## 用户名与直连（2026-12-10 教训）

- 账号名是 **`nsls_yangyb`**（n-s-l-s）。拼成 `nls_yangyb` 时 sshd 报
  `Permission denied (publickey,gssapi-keyex,gssapi-with-mic,password)`，
  与"密码错误/密钥未授权/账号锁定"完全同形——**遇到认证被拒先核对用户名**。
- 本机公钥（`~/.ssh/id_ed25519.pub`）已于 2026-12-10 按用户授权装入远端
  `~/.ssh/authorized_keys`，`ssh -o BatchMode=yes nsls_yangyb@10.44.9.4`
  公钥直连可用；密码认证仍可用（`LINGSHENG_PASSWORD` + askpass）。
- 既有 `screen -S nsls` 会话可作为认证通道失效时的备用（`screen -S nsls
  -X stuff "<cmd>"` + `screen -S nsls -X hardcopy /tmp/dump.txt`），但只是
  权宜手段，直连仍是首选。

## 多 rank MPI：禁用 RoCE，限定 UCX_TLS（2026-12-10 实测）

单节点多 rank 作业出现**静默 RC=1 或 SIGABRT（134）**时，先看 stderr
（dsub `-oo` 只收 stdout，必须 `2>&1`）：典型错误是

```
UCX WARN  ep timeout with send ...
Fatal: UD endpoint ... unhandled timeout error with local dev name:roceroh0
```

即 UCX 选中 RoCE 设备且 UD endpoint 超时，`libuct_ib` 在 `PMPI_Waitall`
中 abort。**单节点多 rank 不需要 RDMA**，在作业里加：

```bash
export UCX_TLS=shm,self,tcp
export UCX_NET_DEVICES=      # 清空，避免再选 RoCE
```

后再用 `mpirun --bind-to numa --map-by ppr:1:numa` 启动即可稳定运行。
跨节点若只能走 TCP，带宽显著低于 RoCE/IB，需与集群确认 fabric 状态。

## 节点选择与大页池：`-nl cn1204x` 是硬性前置（2026-12-10 实测）

- `dnode` 的 HUGE_PAGES 列区分两类节点：cn12040/42/43/45/46 有 4.5–4.6 万
  预留大页；**cn00017 与 cn12044/48/49 的 HUGE_PAGES=0**。
- 同一份代码、同一 16 rank×18 线程配置：cn12042 的 stencil 探针约
  **100 点/s**，cn00017 只有 **~9.4 点/s（~10× 慢）**。`q_hpcapp` 队列同时
  包含 cn000xx 与 cn120xx，默认 SEQUENCE 策略会连续把作业排到 cn00017。
- 结论与做法：
  1. **所有性能/构建作业显式固定节点**：`dsub -q q_hpcapp -nl cn12042 -s ...`；
     `-nl cn12005` 等 idle 节点不属于 q_hpcapp，会被拒
     （`prefer_nodes ... does not overlap the available nodes in the queue`）。
  2. 不写 `-q q_hpcapp` 会被 hook 拒绝（`job was refused by hook`），必须显式给队列。
  3. `-R "cpu=288;mem=96G"` 在节点只剩 <288 空闲 CPU 时会长期 PENDING；
     纯正确性/比对作业改用 `cpu=64;mem=32G` 可立即排上。
  4. 报告必须写 EXEC_NODES 与 HUGE_PAGES 状态；**跨节点绝对时间不可比**，
     只允许同一 allocation 内 A/B。

## KUPL MG 构建的两个作业级陷阱（2026-12-10）

1. **null 向量构建复用 `kMaxIter`**：`--max-iter` 设成 1/2 等小值时，内层
   BiCGStab 达不到验收容差，构建器抛异常（`KUPL null-vector setup failed: 1`
   或 `null-vector inverse iteration failed after five deterministic retries`）。
   任何要构建 MG 粗空间的运行都必须给 **`--max-iter ≥ 600`**。
2. **构建走的是串行构建器**：`kupl_multigrid.py` 的 `CXX_NULL_STENCIL` 路径
   每个 rank 用加垫子格点调用 `build_local_stencil_serial`
   （日志 `fine_odd=(14,14,24,32) coarse=(7,7,12,16)`、进度
   `stencil coarse=.../9408 ... window=8`），**不是** `build_local_stencil_distributed`。
   调优/剖析必须针对前者；后者仅供单 rank 强制分布式路径使用。
   串行构建器自带剖析：`KUPL_MG_STENCIL_PROFILE=1`、
   `KUPL_MG_STENCIL_LIMIT=N`（限制粗点数，快速出 9 段耗时）。

## 新版 KUPL-QCU 同步与存储监督（2026-12-17 实测）

- **同步最新仓库后必须重建 KUPL**：本地 0.1.35 通过
  `rsync -az --delete --exclude .git --exclude data --exclude logs ...` 同步到
  `/home/share/nsls_yangyb/PyQCU-main`（旧树先改名备份）；登录节点（login01）
  上 `/usr/local/bin/cmake` 缺 CMAKE_ROOT，须把
  `/work_ssd/software/soft/tool/cmake/3.28.2/bin` 放到 PATH 前，然后
  `PYQCU_BUILD_JOBS=8 bash cpp/kupl/qcu/make.sh` → SUCCESS；`nm -D build/libqcu.so
  | grep -c ' T '` = **41**。
- **小资源 dsub 作业的 affinity 坑**：`-R "cpu=8;mem=16G"` 下直接跑单进程
  `python3 -m pyqcu --selftest` 且设 `KUPL_OMP_THREADS=2` 会报
  `KUPL_OMP_THREADS exceeds the process affinity CPU set`（MPI_ABORT rc=2）——
  不是库缺陷，正式测量继续使用 `-R "cpu=288;mem=96G"` +
  `KUPL_ALLOW_OVERSUBSCRIBE=1` 与 `mpirun -np 16 --map-by ppr:1:numa --bind-to none`。
- **存储容量监督**：`/home/share/nsls_yangyb/disk_guard_check.sh` 为只读巡检
  （写 `disk_guard.log`，`<80%` 记 OK，`80–90%` 打印 `NSLS_DISK_WARN`，`≥90%`
  打印 `NSLS_DISK_ALERT` 并列出清理候选：旧仓库快照 `PyQCU-main-0.1.21-20261209`
  126G、`PyQCU-main-0.1.30-20261217` 4G、`data/pyqcu_l64_phase/l24_ab/*.d`
  61 个旧缓存各 3–4.8G、`*.partial*`）。已用 Monitor 工具按 5 min 轮询布防
  （30 min 到期续期）；当前 `/home/share` 用量 71%，用户目录 278G。自动删除
  需用户点名具体路径/授权后启用。

## NSLS 生产实测纠错教训（2026-12-17，用户纠正后强制遵守）

- **HBM 必须严格绑定，不得用 preferred 代替**：生产/基准脚本环境必须是
  `KUPL_NUMA_BIND=1 KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind
  KUPL_REQUIRE_MEMORY_BIND=1 KUPL_HUGEPAGE=1`，作业报错时先查配置，不得把
  `preferred`/`REQUIRE=0` 的结果当作“最佳配置”。
- **严格绑定必须配独占节点**：`-R cpu=288;mem=96G` 只是资源请求，不等于独占；
  用 `-x job` 独占整节点后再开 `bind`（非独占节点 + bind 历史会出现 OOM
  SIGKILL）；提交后核对 `execNodes`/`djob -ll`。若请求 `-x job` 一直 PENDING，
  先换有空闲整节点的 `cn120xx`，不要擅自退回共享 + preferred。
- **大页节点必须核对**：提交前 `dnode <node>` 看 `HUGE_PAGES_FREE > 0`；实测
  cn12041 的 `HUGE_PAGES=0`（`CLOSE_FULL`），不能把 `KUPL_HUGEPAGE=1` 环境变量
  当作大页生效证据；作业日志记录 `/proc/meminfo` HugePages 与 THP 状态。
- **驱动输入必须预绑定**：`pyqcu/testing/simple/kupl_bistabcg.py` 生产路径要在
  加载 gauge/source/Clover 前调用 `prebind_kupl_inputs`（`KUPL_NUMA_BIND=1` 时
  自动触发），否则输入数组在 `set_mempolicy(bind)` 前首次触碰会落在 DDR，
  即使外层设了 `bind` 也不是真正 HBM 最优配置；与
  `benchmark_kupl_lime_mpi.py` 保持一致。
- **输入与判据必须对齐参考**：对比 stab74/stab77 时用 raw LIME + point
  `[0,0,0,0]` 全自旋/色源、mass=-0.2770、csw=1.160920226（L48 1.160920225783）、
  c128 atol=1e-8 / c64 atol=1e-6、boundary phase `1 1 1 -1`；不得拿平滑场 +
  eigen 源的长迭代去算参考墙钟倍数或触发止损。
- **日志必须完整留证**：不要用 `| tail -12` 截断 `mpirun` 输出；用 `tee` 保存
  完整 stdout/stderr 到结果目录，并设 `KUPL_VERBOSE=1` 捕获 C++ 的
  `CLOVER_BISTABCG_SCHUR ... mixed=1 iterations=... reliable_updates=...`
  与全部 16 rank 的 `memory_policy=bind` 拓扑行。

### 2026-12-17 纠错补充：节点 HBM 普通内存与预绑定参数

- 仅看 `dnode` 的 `HUGE_PAGES_FREE>0` 不能保证严格 HBM bind 可用：实测
  cn12257 的 HBM NUMA 节点 16–31 `MemTotal=4096 MB` 但 `MemFree` 仅 2–5 MB，
  会在 `LatticeSet` scratch 分配阶段 SIGKILL；cn12042 的 HBM 节点
  `MemFree≈2.3 GB` 正常。基准作业按 skill 固定 `cn1204x` 大页节点
  （cn12040/42/43），严格 bind 前确认目标节点 HBM 普通内存可用。
- `prebind_kupl_inputs` 的 `lattice` 参数必须是 **rank-local** extent；传全局
  lattice 会按 grid 倍分配每 rank scratch 并触发 OOM。`kupl_bistabcg.py` 与
  `benchmark_kupl_lime_mpi.py` 已改为 `local_lattice`/`local` 并写入 docstring。
- 生产复测订单：`-x job` 独占 + `KUPL_MEMORY_POLICY=bind` + `KUPL_REQUIRE_MEMORY_BIND=1` + `KUPL_HUGEPAGE=1` + `KUPL_VERBOSE=1` + `tee` 全量日志；禁止 `preferred` 走捷径，禁止 `tail -12` 截断证据。

### 2026-12-17 严格 HBM 重测状态与节点陷阱（补充）

- cn12043（共享，16r×18t，严格 bind/HugePages 23121/THP always）L24 raw point
  c128 mixed：28 it / wall 13.5171 s / 真残差 4.313e-10 PASS，日志
  `mixed=1 ... reliable_updates=8`；cn12040（共享）L32 同配置：29 it /
  7.3192 s / 4.627e-10 PASS，`reliable_updates=7`。共享节点邻居负载高，只作
  配置/混合路径/实例验证，不作独占性能结论。
- **cn145xx 不是 cn120xx 同构节点**：探针 cn14530 显示作业亲和力仅 16 CPU
  （每 NUMA 域末核：37,75,...,607），`HugePages_Total=0`；mpirun 分给每 rank
  1 CPU，不能用于 18 线程/rank 最优配置（cn14598 作业 2604640 因此不计入
  最优结果）。
- 只有 cn12040/42/43 当前开放且 HBM 普通内存尚有 1.3–2.3 GB/域；其整节点
  长期被占时 `-x job` 会 PENDING。L48/L64 单节点 16 rank 峰值（8.46/24.2 GB）
  超 HBM 域，严格 bind 必须多节点 16N（drun + CCS_ALLOC_FILE rankfile）或按
  规则终止子项并记录，不能用 preferred 冒充最优配置。
- **2026-12-18 L24 生产 MG 有效加速**：stout1+random seed42、grid 2 2 2 2 + mg-grid 4 4 4 4、dof 12 20、outer default/pre0/post6/ctol1e9、mixed-coarse+fine64、`--skip-export-galerkin`、preferred+HUGEPAGE=1（MG 峰值 6.97 GiB/rank）→ build 412.9 s、solve 12.6279 s、残差 6.571e-10 PASS；vs BiCGStab mixed 51.1406 s / full 60.3204 s = **4.050× / 4.777×**（参考 5.813×）。详见 [`references/l24-mg-success-20261218.md`](references/l24-mg-success-20261218.md)。
- **2026-12-17 严重错误警告**：严禁用错配 MG 配置/共享争用结果否定已知 L24 39 s 与 MG 5.81× 证据；先核对 report 配置与输入/构建/绑定，详见 [`references/errors-20261217.md`](references/errors-20261217.md) 与 `docs/kupl_kunpeng_guide.md` §12.4。
