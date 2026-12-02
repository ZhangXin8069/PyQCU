# NSLS 环境事实表（2026-12-02 实测）

本文件只记录**可核对的事实**：硬件、拓扑、调度器、工具链、路径与版本。任何一项
变化都必须重新核对，不得沿用旧值当作当前契约。每条都标了证据来源。

采集命令见 [`scripts/nsls_probe.sh`](../scripts/nsls_probe.sh)：它在计算节点上把所有
这些值重新打印一遍，用于确认"环境是否仍然一致"。

## 1. 接入与路径

| 项 | 值 | 证据 |
|---|---|---|
| 登录主机 | `10.44.9.4`，用户 `nsls_yangyb` | 本次 `ssh` |
| 登录节点 | `login05`（也见过 `login02`/`login06`） | `hostname` |
| 架构 | `aarch64`（Kunpeng-920） | `uname -m` |
| 仓库位置 | `/home/share/nsls_yangyb/PyQCU-main`（**不是**家目录） | `ls` |
| 共享盘 | `/home/share/nsls_yangyb`，作业产物放这里 | 作业 `-oo` 路径 |
| 远端软件根 | `/work_ssd/software`（HPCKit、anaconda） | `ls` |
| 调度器 CLI | `/opt/batch/cli/bin/{dsub,djob,dkill,dqueue}` | `command -v` |
| 调度器 profile | `source /opt/batch/cli/envs/profile.env` | 文件内容 |

**登录与传输的形态**（本会话一直可用）：

```bash
ssh -o BatchMode=yes nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
...命令...
EOS

scp -q <local> nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/
```

两点判据：

- `bash -ls` 是必需的。直接用 `ssh host 'cmd'` 会走非登录 shell，`/work_ssd` 与
  conda 都不在 `PATH`，表现为命令找不到。
- SSH banner 会打印三行（post-quantum 警告 + `Authorized users only`）。
  用 `2>/dev/null` 或 `grep -v` 过滤，否则会把 banner 当成命令输出的一部分。
  本次 `ssh ... 'hostname; uname -m; nproc'` 曾因 banner 与输出混排而"看起来失败"。

## 2. 登录节点 vs 计算节点：**两套完全不同的拓扑**

这是本集群最容易出错的地方，因为两者都是 aarch64、都叫 Kunpeng-920。

| 项 | 登录节点 `login05` | 计算节点 `cn12039` / `cn12116` / `cn12089` |
|---|---|---|
| 逻辑 CPU | **128** | **608**（`nproc` 报 592，见下） |
| 物理核 | 2 socket × 64 core | 2 socket × 304 core |
| 超线程 | 无（1 thread/core） | 无 |
| **`nproc`** | 128 | **592** |
| **`lscpu` 的 `CPU(s)`** | 128 | **608** |
| **带 CPU 的 NUMA 节点** | **4** 个（0–3） | **16** 个（0–15） |
| 每节点 CPU | 32 | **38**（`0-37`、`38-75`…`570-607`） |
| **只有内存的 NUMA 节点** | 无 | **16** 个（**16–31**，每个 **4096 MB**） |
| 内存 | 502 GiB | 565 GiB |
| `numa_balancing` | **1** | **0** |
| THP | `[always] madvise never` | `[always] madvise never` |
| L1d / L2 / L3 | 8 MiB / 64 MiB / 128 MiB（4 实例） | 同左（按 128 实例计） |

### 2.1 `nproc`=592 与 `CPU(s)`=608 的差额：16 个 CPU 不可用

608 = 16 × 38 个可用 CPU + 16 个**被屏蔽的 CPU**。日志里 `Cpus_allowed_list` 的形状
说明了一切（注意每段都少一个号）：

```text
0-36,38-74,76-112,114-150,152-188,190-226,228-264,266-302,304-340,342-378,
380-416,418-454,456-492,494-530,532-568,570-606
```

每 38 个 CPU 里挖掉最后一个（37、75、113 … 607），共 16 个。**不要把 608 当成可用
核数**，也不要用 `lscpu` 的 `CPU(s)` 算 `threads*ranks` 上限——用 `nproc` 或直接
读 `Cpus_allowed_list`。

### 2.2 16 个只有内存的节点就是 HBM

`node16`–`node31` 的 `cpulist` 为空、`MemTotal` 各 4096 MB。这就是
`KUPL_MEMORY_NODE=local+16` 的**物理来源**：CPU 在 node *k*（0–15），片上内存在
node *k+16*。

距离矩阵实测（`node0/distance`，共 32 个数）：

```text
node0 :  10 20 20 20 30 30 30 30 40 40 40 40 40 40 40 40 | 61 71 71 71 81 81 81 81 91 91 91 91 91 91 91 91
node16:  61 71 71 71 81 81 81 81 91 91 91 91 91 91 91 91 | 10 255 ...
```

读法：

- 同 socket 的 4 个 CPU 节点距离 10/20；跨 socket 30–40；**跨 socket 且跨 HBM 组 91**。
- `node k → node k+16` 的距离是 **61**（本地 HBM）或 71（同 socket 邻居的 HBM），
  不是 10。也就是说 `local+16` 是**远端但同封装**的内存，比本地 DDR 慢。
- `node16` 到 `node17..31` 是 **255**，即 HBM 节点之间没有直连，别指望跨 HBM 组。
- 因此 `local+N` 的 N **必须按 distance 唯一映射推导**，不能假定恒等于 +16：
  在这台机器上恰好是 +16，换型号可能不是。`kupl_env.py` 就是按 distance 推的。

### 2.3 调度器给的 cpuset **不等于** 申请的 cpu 数

作业写 `#DSUB -R "cpu=4;mem=8G"`，实测得到的 cpuset 仍是

```text
Cpus_allowed_list: 0-36,38-74,...,570-606     # 592 个 CPU
Mems_allowed_list: 0-31                        # 全部 32 个节点
```

也就是说 `-R cpu=N` 只影响**计费/调度配额**，不缩小 cpuset。想让进程真的只看到
一个 NUMA 域，必须靠 MPI 的 `--bind-to`（见
[`node-binding.md`](node-binding.md) §2）或 KUPL 库自身的绑定。

## 3. 调度器

只有一个队列：`q_hpcapp`（`OPEN,ACTIVE`，priority 1）。实测同一时刻 185 running /
46 pending，说明它是全集群共享队列。

### 3.1 提交与查询

```bash
source /opt/batch/cli/envs/profile.env
dsub -s job.sh          # 必须带 -s，否则 #DSUB 资源块被忽略
djob -l  <jobid>        # 状态
djob -ll <jobid>        # 全量详情（含 reqAffinity / allocAffinity / rusage）
dkill    <jobid>        # 终止
dqueue                  # 队列概况
```

**没有 `dstat`**（`command -v dstat` 为空）。状态字只有
`PENDING / RUNNING / SUCCEEDED / FAILED`（外加 `WAITING`/`SSTOPPED` 用于排队与挂起）。
`djob -c` / `dsub -c` 在本客户端**不存在**，取消只能用 `dkill`。

### 3.2 `#DSUB` 资源块（实测可用的写法）

```text
#DSUB -n <name>
#DSUB -q q_hpcapp
#DSUB -N 1                  # replica 数（= rank 数，task model 见 §3.3）
#DSUB -rpn 1                # 每节点 replica 上限
#DSUB -R "cpu=76;mem=120G"
#DSUB -T 900                # 墙钟秒数（不是单步超时）
#DSUB -oo <stdout 文件>
#DSUB -o  <stdout>          # 或 -e 分别指定
```

补充（`dsub --help` 原文）：

- `-a/--affinity` 形如 `numa[count=1,distribution=pack]`；
- `-x job` = 整节点独占；
- `-nl/--node-list` 只是**偏好**，满足不了就挂起；
- `-T` 上限 31536000 秒，默认 0（不限）。

### 3.3 两种 task model

| 模型 | 资源块 | `mpirun` 的位置 |
|---|---|---|
| `mpi` | `--mpi hmpi -N <ranks> -rpn <ranks> -R "cpu=<th>;mem=8G"` | 调度器为每 rank 起一个 task，cpuset 由它切 |
| `single`（**生产默认**） | `-N 1 -rpn 1 -R "cpu=<ranks*threads>;mem=400G"` | **作业内部**由 Python/驱动拉起 |

`single` 模型下 `mpirun` 必须写 `--bind-to none --map-by ppr:<n>:numa`，CPU 绑定交给
`KUPL_NUMA_BIND`（见 [`node-binding.md`](node-binding.md)）。**外层再包一层
`mpirun` 会形成递归 MPI 并直接失败**：一个 dsub 作业 = 一个 task = 整个驱动。

## 4. 工具链

```bash
source /work_ssd/software/HPCKit/25.2.1/setvars.sh
export PATH=/work_ssd/software/HPCKit/25.2.1/hmpi/bisheng/release/hmpi/bin:$PATH
export PATH=/work_ssd/software/soft/tool/anaconda3/2023.3/bin:$PATH
export OMPI_MCA_rmaps_base_oversubscribe=1
```

| 项 | 值 |
|---|---|
| `mpirun` / `mpicc` | `/work_ssd/software/HPCKit/25.2.1/hmpi/bisheng/release/hmpi/bin/` |
| MPI 版本 | `mpirun (Open MPI) 4.1.6rc4`（HMPI 包装，bisheng 后端） |
| `gcc` / `g++` | 10.3.1（`/usr/bin`，经 HPCKit `setvars.sh` 后可被 bisheng 版覆盖） |
| `cmake` | `/usr/local/bin/cmake`；**不 source `setvars.sh` 会报 `Could not find CMAKE_ROOT`** |
| Python | `/work_ssd/software/soft/tool/anaconda3/2023.3/bin/python3` → **3.10.9** |
| 可选 HPCKit | `25.1.0`、`25.1.0.SPC001`、`25.2.0`、`25.2.1`、`26.0.RC1`、`26.1.RC1`、`26.1.RC1-kuplomp`、`BishengCompiler-5.2.0.2`、`latest` |
| 可选 anaconda | `2021.11`、`2023.3`、`2024.06` |

**计算节点默认没有 `mpirun`**。不 `source setvars.sh` 就是 `RC=127`
（历史上 12 秒结束、无产物的作业基本都是这个原因）。

`dsub --mpi hmpi` 只是**调度器声明**，不会把 MPI 加进 `PATH`。

### 4.1 Python 栈（anaconda 2023.3，实测）

| 包 | 版本 | 备注 |
|---|---|---|
| numpy | 1.23.5 | |
| h5py | **3.7.0**，HDF5 **1.10.6**，**`get_config().mpi = False`** | 无 `mpio` driver |
| mpi4py | 4.1.2 | |
| Cython | 3.3.0 | |
| pytest | 7.1.2 | |
| torch | **1.12.1** | **`torch.vdot` 对复数静默返回 0**（见 [`traps.md`](traps.md) §1） |
| psutil | 5.9.0 | |

`h5py` 无 MPI 的直接后果：ranked builder 不可用，多 rank 时回落 global cache
（日志里的 `ranked cache unavailable; using global cache`）。这不是缺陷，也不要把
"编译 MPI 版 h5py"列为下一步。

## 5. 构建

```bash
source ./env.sh                                  # 仓库环境（PYTHONPATH/PYQCU_* 以本树优先）
bash cpp/kupl/qcu/make.sh --check                # 看 build dir / native / LTO / tests / jobs
KUPL_ENABLE_NATIVE=ON KUPL_ENABLE_LTO=ON bash ./install.sh kupl
```

`make.sh` 认的开关（实测 `grep` 得到）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `PYQCU_KUPL_BUILD_DIR` | `$SCRIPT_DIR/build` | 构建目录 |
| `KUPL_ENABLE_NATIVE` | `OFF` | `-march=native` |
| `KUPL_ENABLE_LTO` | `OFF` | LTO |
| `KUPL_BUILD_TESTS` | `ON` | 构建 CTest 目标；**从 sdist 安装时必须 OFF**（sdist 已 prune 测试源） |

**没有 GPU**：本集群无 CUDA/DCU 设备，`build-nv.sh` 不适用；只有 KUPL（CPU）后端
与 Torch 后端可用。`python -m pyqcu --selftest` 在此应为
`torch PASS / kupl PASS / cuda SKIP`。

## 6. 关键路径

| 用途 | 路径 |
|---|---|
| 仓库 | `/home/share/nsls_yangyb/PyQCU-main` |
| 仓库环境 | `./env.sh` |
| 作业脚本 | `/home/share/nsls_yangyb/*.sh`（我自己的探针都在这里） |
| 作业输出 | `/home/share/nsls_yangyb/*.out`（用 `#DSUB -oo` 指定） |
| 调度器 CLI | `/opt/batch/cli/bin/` |
| 调度器环境 | `/opt/batch/cli/envs/profile.env` |

`data/**` 与 `logs/**` 的跟踪规则见根 `AGENTS.md`：作业产物落在 `data/` 下不会进
Git，但也**不会被备份**；要长期保留的结果必须显式归档到 `logs/**` 或 `docs/**`。

## 7. 维护检查清单

改过环境后逐条核对：

```bash
# 1) 登录节点拓扑
ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
nproc; lscpu | grep -E "NUMA node\(s\)|Model name"
EOS

# 2) 计算节点拓扑 + HBM 节点（提交 probe 作业）
#    期望：608 CPU(s) / 592 nproc / 16 个 CPU 节点 / 16 个 4096MB 空 cpulist 节点
bash skills/pyqcu-env-nsls/scripts/nsls_probe.sh

# 3) MPI 与工具链
source /work_ssd/software/HPCKit/25.2.1/setvars.sh
mpirun --version        # 4.1.6rc4
cmake --version         # 不能报 CMAKE_ROOT

# 4) Python 栈
python3 -c "import torch,numpy,h5py;print(torch.__version__,numpy.__version__,h5py.__version__,h5py.get_config().mpi)"

# 5) 调度器
source /opt/batch/cli/envs/profile.env
dqueue                  # q_hpcapp OPEN,ACTIVE
```

任一项不符就在本文件记录新值，并同步 `SKILL.md` 的「实测基线」。
