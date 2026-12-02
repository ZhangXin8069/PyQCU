# 调度器（LX2 / CCScheduler）：提交、查询、纪律

本集群的调度器不是 Slurm。命令是 `dsub`/`djob`/`dkill`/`dqueue`，位于
`/opt/batch/cli/bin/`，必须先 `source /opt/batch/cli/envs/profile.env`。

## 1. 提交只有一种正确写法

```bash
dsub -s job.sh
```

**`-s` 不可省**。`dsub job.sh` 会提交，但 `#DSUB` 资源块被丢弃，作业按默认资源
（1 CPU / 128 MB）启动，表现为"什么都没配好"。这是本集群最常踩的第一个坑。

## 2. `#DSUB` 头（实测可用的字段）

```text
#DSUB -n <作业名>
#DSUB -q q_hpcapp
#DSUB -N 1                    # replica 数
#DSUB -rpn 1                  # 每节点 replica 上限
#DSUB -R "cpu=38;mem=48G"     # 每个 replica 的资源
#DSUB -T 900                  # 墙钟秒数
#DSUB -oo /home/share/nsls_yangyb/out.txt
```

字段语义（`dsub --help` 原文 + 实测）：

| 字段 | 含义 | 陷阱 |
|---|---|---|
| `-N/--replica` | replica 数（≈ rank 数） | `mpi` model 下等于 rank 数；`single` model 下保持 1 |
| `-rpn/--replica-per-node` | 每节点最多几个 replica | 超上限作业会 PENDING |
| `-R/--resource` | 每 replica 的 `cpu=`/`mem=` | **`cpu=N` 不缩小 cpuset**（见 [`node-binding.md`](node-binding.md) §1.1） |
| `-T/--timeout` | **墙钟秒数**，不是单步超时 | `RC=124` 是作业级超时，不等于死锁 |
| `-oo/--output-override` | 覆盖写 stdout | `-o` 是追加 |
| `-x/--exclusive` | `-x job` 整节点独占 | 节点被部分占用时只能等，**不会降级** |
| `-nl/--node-list` | 节点偏好 | 满足不了就挂起，报 `No node is available to meet node preferences` |
| `-a/--affinity` | `numa[count=1,distribution=pack]` | 本集群实测**常态 PENDING**（§4） |

## 3. 两种 task model，选错就白跑

| | `mpi` model | `single` model（**生产默认**） |
|---|---|---|
| 资源块 | `--mpi hmpi -N <ranks> -rpn <ranks> -R "cpu=<th>;mem=8G"` | `-N 1 -rpn 1 -R "cpu=<ranks*threads>;mem=400G"` |
| `mpirun` | 调度器拉起，每 rank 一个 task | **作业脚本内部**由驱动拉起 |
| cpuset | 调度器按 rank 切 | 整个 task 一个 cpuset（`-R cpu=` 不裁剪，见上） |
| 适用 | 简单 MPI 程序 | PyQCU 驱动（自己管 rank 与绑定） |

`single` model 下 **`mpirun` 只能在作业里写一次**。外层再包一层 `mpirun` 会形成
递归 MPI 并直接失败：一个 dsub 作业 = 一个 task = 整个驱动。

`single` model 的 `mpirun` 参数固定为：

```bash
mpirun -np <ranks> --map-by ppr:<ranks_per_numa>:numa --bind-to none <program>
```

`--bind-to none` 是刻意的：CPU 绑定交给 `KUPL_NUMA_BIND`（见
[`node-binding.md`](node-binding.md) §3）。

## 4. `-a numa[...]` 与 `-x job`：什么时候不值得等

实测两次 `#DSUB -a numa[count=1,distribution=pack]`：

```text
mainStateReasonMsg: The number of available nodes can't satisfy job placement requirement
```

分别等了 8 分钟以上仍在 PENDING，`dkill` 收场。`q_hpcapp` 实测 185 running /
46 pending，是全集群共享队列，亲和性约束很容易凑不齐。

判据：

- 需要**稳定独占 cpuset 做同题 A/B** → 值得等，用 `-x job` 并把它记进台账；
- 只是补一条样本 → 用默认（共享），**不要**加 `-a`/`-x`；
- 任何情况下都在台账的 `notes` 里写明独占/共享，否则 1.4× 量级的邻居噪声会被
  误读成代码差异。

**`-R cpu=N` 不是用来关进程的**（见 [`node-binding.md`](node-binding.md) §1.1）。
想限制 cpuset 只有两条路：MPI 的 `--bind-to`，或 KUPL 的 `KUPL_NUMA_BIND`。

## 5. 查询与终止

```bash
source /opt/batch/cli/envs/profile.env

djob -l  <id>          # 一行状态
djob -ll <id>          # 全量详情
dqueue                 # 队列概况
dkill    <id>          # 终止
```

`djob -ll` 里最该看的字段：

| 字段 | 用途 |
|---|---|
| `state` | `PENDING` / `RUNNING` / `SUCCEEDED` / `FAILED` |
| `mainStateReasonMsg` | **PENDING 时唯一有用的信息** |
| `reqAffinity` / `allocAffinity` | 确认亲和性到底有没有被满足 |
| `execNode` | 实际落在哪个节点（不要假设是你写的 `-nl`） |
| `timeout` | 确认 `-T` 真的生效 |

**没有 `dstat`**。`djob -c` / `dsub -c` 在此客户端不存在，取消只能用 `dkill`。

## 6. 作业模板

```bash
#!/bin/bash
#DSUB -n pyqcu-run
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=38;mem=48G"
#DSUB -T 900
#DSUB -oo /home/share/nsls_yangyb/run.out

set -u
cd /home/share/nsls_yangyb/PyQCU-main || exit 2

# 1) 工具链：不 source 就没有 mpirun / 没有 cmake
source /work_ssd/software/HPCKit/25.2.1/setvars.sh
export PATH=/work_ssd/software/HPCKit/25.2.1/hmpi/bisheng/release/hmpi/bin:$PATH
export PATH=/work_ssd/software/soft/tool/anaconda3/2023.3/bin:$PATH
export OMPI_MCA_rmaps_base_oversubscribe=1

# 2) 仓库环境
source ./env.sh

# 3) 清掉可能残留的绑定/线程变量，避免继承登录节点的设置
unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY

# 4) 一次 mpirun，绑定按 node-binding.md 选配置 A/B/C
KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=18 \
  mpirun -np 2 --map-by ppr:1:numa --bind-to none \
  python3 -m pyqcu.test --quick

echo "RC=$?"
```

要点：

- `set -u` 但**不要** `set -e`：KUPL 抛错时作业要以非零码退出并留下日志，而不是
  静默停在第一行；
- `cd` 到仓库再 `source ./env.sh`，否则 `PYQCU_ROOT` 指向别处；
- 所有输出写到 `/home/share/nsls_yangyb/*.out`，`/tmp` **在计算节点上是本地的**
  （见 [`traps.md`](traps.md) §2）；
- 脚本里不要留占位符（`<ranks>` 之类），`bash -n` 会通过但运行时才炸。

## 7. 常见错误对照

| 现象 | 根因 | 处理 |
|---|---|---|
| `RC=127`，十几秒结束 | 没 source `setvars.sh`，找不到 `mpirun` | §6 第 1 步 |
| `cmake: Could not find CMAKE_ROOT` | 同上 | 同上 |
| `#DSUB` 里的资源都没生效 | 用了 `dsub job.sh` 而不是 `dsub -s job.sh` | §1 |
| 作业一直 PENDING | `-a`/`-x`/`-nl` 约束凑不齐 | §4；或看 `mainStateReasonMsg` |
| 提交被拒 `The limit <testusers_rebuild> has been exceeded` | 账号 task 上限 | 降 `-N`/`-rpn` |
| `python3: can't open file` | 用了登录节点的 `/tmp` 路径 | 脚本放 `/home/share` |
| `RC=124` 且无 `report.json` | 撞 `-T` 墙钟 | 提高 `-T` 或拆小批次；**不要写成死锁** |
| 同配置单次 11 s / 6 s / 20 s | 单样本 + 页缓存/邻居噪声 | 每单元 ≥3 样本，记 min/median |
