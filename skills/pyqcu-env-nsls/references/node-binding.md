# 节点绑定与内存绑定：三层，必须一起配

绑定在这台机器上**不是调优旋钮**。同一份 KUPL 代码，未绑定与绑定差两个数量级
（16 rank `196.00 s` vs `2.06 s`；32 rank `102.47 s` vs `3.04 s`，见
[`pyqcu-kupl`](../../pyqcu-kupl/SKILL.md)）。三层配置必须一致，任何一层写错都会
静默退化成"什么都没绑"。

| 层 | 由谁执行 | 决定什么 | 出错表现 |
|---|---|---|---|
| 1. 调度器 | `dsub` 的 `-R`/`-a`/`-x` | 作业能看见哪些节点与内存 | **`-R cpu=N` 不缩小 cpuset**（实测） |
| 2. MPI 启动器 | `mpirun --map-by/--bind-to` | 每个 rank 的初始 cpuset | 只写 `--map-by` 等于没绑（实测） |
| 3. KUPL 库 | `KUPL_NUMA_BIND` 等环境变量 | OpenMP team 的每线程亲和与内存策略 | 与 `OMP_PROC_BIND` 冲突时抛错 |

## 1. 调度器层

### 1.1 `-R cpu=N` 只计费，不限制 cpuset（实测）

作业写 `#DSUB -R "cpu=4;mem=8G"`，任务启动后 `/proc/self/status` 仍然是：

```text
Cpus_allowed_list: 0-36,38-74,...,570-606     # 592 个 CPU，整节点
Mems_allowed_list: 0-31                        # 全部 32 个 NUMA 节点
```

所以在 `single` task model 下，**不要指望用 `-R cpu=` 把进程关进一个 NUMA 域**。
它影响的是调度器给你分配多少配额，而不是内核的亲和掩码。

### 1.2 `-a numa[...]` 在本集群常态 PENDING（实测）

```text
#DSUB -a numa[count=1,distribution=pack]
```

两次提交都是长时间 `PENDING`，`djob -ll` 给出：

```text
mainStateReasonMsg: The number of available nodes can't satisfy job placement requirement
```

`-x job`（整节点独占）同理：节点被部分占用时只能等，不会降级。**A/B 对比需要
稳定独占 cpuset 时**才值得付出这个等待成本；只是补一条样本就用默认（共享），
并在台账里记下共享状态，否则邻居噪声会被误读成代码差异。

### 1.3 队列只有 `q_hpcapp`

实测 185 running / 46 pending。`-nl/--node-list` 只是**偏好**，满足不了就挂起并报
`No node is available to meet node preferences`。

## 2. MPI 层：`--bind-to` 才是开关（实测）

在 `cn12089` 上用 2/4 rank 实测，`bt2` 打印每个 rank 的 `sched_getaffinity`。
`KUPL_NUMA_BIND` 置 0 以排除库内绑定的干扰：

| 组合 | rank 得到的 cpuset |
|---|---|
| `--bind-to none` | rank0 = **592 cpus** `[0-606]`，rank1 = **592 cpus** `[0-606]` |
| `--map-by ppr:1:numa --bind-to none` | rank0 = **592**，rank1 = **592** ← **与上一行完全相同** |
| `--map-by ppr:1:numa --bind-to numa` | rank0 = **37 cpus** `[0-36]`，rank1 = **37 cpus** `[38-74]` |
| `--map-by ppr:2:numa --bind-to numa`（4 rank） | rank0 = `[0-36]`，rank1 = **`[0-36]`**，rank2/3 = `[38-74]` |

三条结论：

1. **只写 `--map-by` 不写 `--bind-to`，绑定完全不生效**。第 1、2 行输出逐字相同，
   这是本技能最重要的一条实测。
2. `--bind-to numa` 在 38 CPU 的节点上给每个 rank **37** 个 CPU（38 里挖掉 1 个），
   这与 §2.1 的 592/608 差额同源。
3. **`ppr:2:numa` + `--bind-to numa` 会让两个 rank 共享同一个 cpuset**
   （rank0 与 rank1 都是 `[0-36]`）。这正是
   `pyqcu/testing/kupl/kunpeng_runtime.py:309-313` 拒绝 `binding="scheduler"` +
   多 rank/NUMA 且无 rankfile 的原因：

   ```text
   scheduler binding with multiple ranks per NUMA requires --rankfile;
   --bind-to numa otherwise gives every rank the full NUMA cpuset
   ```

   要在一个 NUMA 域里放多个 rank，必须写 **rankfile**，或改用库内绑定。

4. **库内绑定会把每个 rank 分到不同的 NUMA 域，即使 `ppr:2:numa` 让两个 rank
   落在同一域**。实测 4 rank + `ppr:2:numa` + `KUPL_NUMA_BIND=1`：

   ```text
   local_rank=0 local_size=4 cpu_node=0 cpuset=0-17
   local_rank=1 local_size=4 cpu_node=1 cpuset=38-55
   local_rank=2 local_size=4 cpu_node=2 cpuset=76-93
   local_rank=3 local_size=4 cpu_node=3 cpuset=114-131   （同一批实测）
   ```

   也就是说 `--map-by ppr:2:numa` 在这里**没有**把两个 rank 挤进一个域：库按
   `local_rank % local_nodes.size()` 自己重新分配，把 4 个 rank 摊到 4 个 NUMA 域、
   每 rank 分到该域的 18 个 CPU（`38 / 2 = 19 → 取 18`，见 §3.3）。这与
   `--bind-to numa` 的 2 rank 挤一处形成对照：**两者不是同一套分配规则**，
   不要假设 `--map-by` 的意图会被库尊重。

## 3. 库层：三个环境变量决定一切

来源：`cpp/kupl/qcu/src/lattice_cpu.cpp` 的 `bind_logical_numa()`
（入口在 `applyInitQcu`，见 `pyqcu/kupl/qcu.py`）。

| 变量 | 取值 | 语义 |
|---|---|---|
| `KUPL_OMP_THREADS` | 正整数 | OpenMP 线程数。**显式给出就精确采用**，不再向 2 的幂取整；不给出时裁到进程亲和集大小 |
| `KUPL_NUMA_BIND` | `1`/`0` | `1` = 库接管 CPU 放置（按 sysfs cpulist 把每个 rank 分到一个 NUMA 域，再逐线程 `sched_setaffinity`） |
| `KUPL_MEMORY_NODE` | `local` / `local+N` / 整数 | 内存 NUMA 节点。`local` = 本 rank 的 CPU 节点；`local+N` = 本 rank 节点号 + N |
| `KUPL_MEMORY_POLICY` | `preferred`（默认）/ `bind` | `set_mempolicy` 模式 |
| `KUPL_REQUIRE_MEMORY_BIND` | `1`/`0` | `1` = 内存策略失败即 fatal，否则只警告 |
| `KUPL_CPU_NODE` | 整数 | 显式指定该 rank 用哪个 NUMA 节点（必须是所有 local rank 同时设或同时不设） |
| `KUPL_ALLOW_OVERSUBSCRIBE` | `1`/`0` | 允许线程数超过 cpuset 大小 |
| `KUPL_TOPOLOGY_REPORT` | `1`/`0` | 每个 rank 打印最终 cpuset / node / threads 证据 |
| `KUPL_REQUIRE_TOPOLOGY` | `1`/`0` | 拿不到拓扑就 fatal |
| `KUPL_HUGEPAGE` | `1`/`0` | 对大型内部 scratch 发 `MADV_HUGEPAGE` |
| `PYQCU_KUPL_PROFILE` | `generic`/`kunpeng`/`kunpeng-2numa` | 校验平台；`kunpeng-2numa` 要求恰好 2 个 NUMA 节点 |

### 3.1 三种生产配置（按调度器给了什么来选）

下面的 cpuset 与 `bound_threads` 都是 2026-12-02 在计算节点 `cn12089` 上
`KUPL_TOPOLOGY_REPORT=1` 的实测输出，不是推算。

**配置 A — 调度器已给 NUMA-local cpuset（推荐给 `scheduler` 绑定）**

```bash
KUPL_NUMA_BIND=0 KUPL_OMP_THREADS=37 \
mpirun -np 2 --map-by ppr:1:numa --bind-to numa  <program>
```

实测：

```text
local_rank=0 cpu_node=0 cpuset=0-36  memory_node=-1 memory_policy=default threads=18 bound_threads=0
local_rank=1 cpu_node=1 cpuset=38-74 memory_node=-1 memory_policy=default threads=18 bound_threads=0
```

库不碰亲和（`bound_threads=0` 是**正常**的，不是失败），`--bind-to numa` 已把每个
rank 关进 **37** 个 CPU。线程上限是本 NUMA 域的 CPU 数（37），不是节点的 38。

**配置 B — 库内绑定（`single` task model 的默认）**

```bash
KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=18 KUPL_TOPOLOGY_REPORT=1 \
mpirun -np 2 --map-by ppr:1:numa --bind-to none  <program>
```

实测（2 rank）：

```text
local_rank=0 cpu_node=0 cpuset=0-17  memory_node=0 memory_policy=preferred threads=18 bound_threads=18 source=sysfs
local_rank=1 cpu_node=1 cpuset=38-55 memory_node=1 memory_policy=preferred threads=18 bound_threads=18 source=sysfs
```

注意每 rank 只拿到 **18** 个 CPU，而该域有 37 个。原因是源码
`lattice_cpu.cpp:674-676`：`state.threads < state.cpus.size()` 时把 cpuset 裁到
线程数。所以 `cpuset=0-17` 是"**先分到整个域 0-36，再被裁剪到 18**"，不是
"只分到 18 个"。分配公式（`lattice_cpu.cpp:605-618`，无 `KUPL_CPU_NODE` 时）：

```text
node_slot     = local_rank % local_nodes.size()          # 16 个域
ranks_on_node = ceil((local_size - node_slot) / local_nodes.size())
rank_on_node  = local_rank / local_nodes.size()
cpuset        = 该域的 cpus 平分成 ranks_on_node 份，取第 rank_on_node 份
```

`local_size=2` 时两 rank 的 `ranks_on_node` 都算成 **1**，各得整个 37-CPU 域，
再按 `TH` 裁剪。`local_size=32` 时 `ranks_on_node=2`，每 rank 得 18（37/2 向下取整），
这正是历史记录里"32 rank × 18 thread"的来历。

`--bind-to none` 让每个 rank 看到整节点的 592 个 CPU，库再把 rank 分到某个 NUMA
域并逐线程绑定。此时**禁止**设置 `OMP_PROC_BIND`/`OMP_PLACES`/`GOMP_CPU_AFFINITY`/
`KMP_AFFINITY`——设了就直接抛错（源码 `lattice_cpu.cpp:639-647`），实测：

```text
PYQCU::KUPL::INIT:
 KUPL_NUMA_BIND=1 owns CPU placement; unset OMP_PROC_BIND (use mpirun --bind-to none)
```

**配置 C — HBM / 片上内存**

```bash
KUPL_NUMA_BIND=1 KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind \
KUPL_REQUIRE_MEMORY_BIND=1 KUPL_OMP_THREADS=18 \
mpirun -np 2 --map-by ppr:1:numa --bind-to none  <program>
```

实测（`cn12089`，2 rank，`ppr:1:numa`，`bind-to none`，`KUPL_OMP_THREADS=18`）：

```text
local_rank=0 cpu_node=0 cpuset=0-17  memory_node=16 memory_policy=bind memory_bound=true threads=18 bound_threads=18
local_rank=1 cpu_node=1 cpuset=38-55 memory_node=17 memory_policy=bind memory_bound=true threads=18 bound_threads=18
```

`cpu_node + 16` 正好落在 HBM 节点上，`set_mempolicy` 在计算节点上**成功**
（在登录节点上会 `EINVAL`，见 [`traps.md`](traps.md) §8——所以内存策略只能在这里验）。
`+16` 的来历见 [`environment-facts.md`](environment-facts.md) §2.2：CPU 在 node 0–15，
HBM 在 node 16–31，`node k → node k+16` 距离 61。**不要硬编码 16**，按 distance 唯一映射
推导（`kupl_env.py` 会给出建议）。

`memory_bound=true` 只证明 `set_mempolicy` 返回成功，**不证明页真的落在 HBM**。
要页级证据得读 `/proc/<pid>/numa_maps` 的 `N16=<pages>`；而且分配必须发生在
`applyInitQcu` 之后（§4）。

### 3.1b 复测结果（2026-12-03，`cn12042`，新构建的 41 符号库）

四组配置一次作业内全部复现，这是"环境是否仍一致"的判据：

```text
B  2 rank, NUMA_BIND=1, bind-to none
   rank0 cpu_node=0  cpuset=0-17   memory_node=0  bound_threads=18
   rank1 cpu_node=1  cpuset=38-55  memory_node=1  bound_threads=18

A  2 rank, NUMA_BIND=0, bind-to numa, TH=36
   rank0 cpu_node=0  cpuset=0-36   memory_node=-1 memory_policy=default bound_threads=0
   rank1 cpu_node=1  cpuset=38-74  memory_node=-1 memory_policy=default bound_threads=0

C  2 rank, NUMA_BIND=1 + MEMORY_NODE=local+16 policy=bind
   rank0 cpu_node=0  cpuset=0-17   memory_node=16 memory_policy=bind memory_bound=true
   rank1 cpu_node=1  cpuset=38-55  memory_node=17 memory_policy=bind memory_bound=true

E  32 rank, NUMA_BIND=1, ppr:2:numa, TH=18
   16 distinct cpu_node values; rank0 cpuset=0-17, rank1 38-55, rank10 380-397,
   rank15 570-587 ... 每域两个 rank，各 18 个 CPU，bound_threads=18
```

E 组是历史生产形态（32 rank × 18 thread），它同时证明了 §3.2 的 `ranks_on_node=2`
分支：32 rank 分到 16 个域，每域 2 个 rank，切片 `37/2 = 18`。

### 3.2 线程上限的准确判据

三个不同的数，别混：

| 数 | 值 | 含义 |
|---|---|---|
| 节点逻辑 CPU | 608（含 16 个被屏蔽，`nproc` 报 592） | 永远不是合法上限 |
| 进程亲和集 | 592（`--bind-to none`）/ 37（`--bind-to numa`） | `KUPL_NUMA_BIND=0` 时的上限 |
| **该 rank 分到的 NUMA 域 CPU** | **37**（2 rank）/ **18**（32 rank） | `KUPL_NUMA_BIND=1` 时的真实上限 |

上限就是"该 rank 分到的那个域切片的大小"，由 §3.1 的分配公式决定；切片比线程数
大时会被 `resize(threads)` 裁掉（`lattice_cpu.cpp:674-676`），所以日志里的
`cpuset` 可能比切片小——**看到 `cpuset=0-17` 不能推断"只分到 18 个"**。

实测（2 rank、`ppr:1:numa`、16 个域，故每 rank 得整个 37-CPU 域）：

| `KUPL_OMP_THREADS` | 结果 |
|---|---|
| 18 | PASS，`bound_threads=18`，`cpuset=0-17`（37 裁到 18） |
| 36 | PASS，`bound_threads=36`，`cpuset=38-73`（37 裁到 36） |
| 38 | **拒绝**（38 > 37） |

所以 2 rank 时的真实上限是 **37**，不是 18。32 rank 时 `ranks_on_node=2`，切片变
18，上限才是 18——历史记录里"32 rank × 18 thread"正是这个。

超过时抛：

```text
KUPL_OMP_THREADS exceeds the NUMA-local CPU set; reduce threads, increase ranks,
or set KUPL_ALLOW_OVERSUBSCRIBE=1
```

## 4. 顺序要求：绑定必须发生在任何大分配之前

`bind_logical_numa()` 在 `applyInitQcu` 里执行。在此之前已经触碰的页**不会**被
迁移到新策略下。所以：

- 生产驱动（LIME benchmark / MG driver）内部有私有 prebind 生命周期；
- **自定义调用方必须自己保证**：先 `applyInitQcu`，再分配 NumPy/Torch 大张量；
- 否则即使 `KUPL_MEMORY_POLICY=bind` 显示 `memory_bound=true`，实际页分布仍是
  `Mems_allowed` 全集。验证方法是 `numastat -p <pid>` 或 `/proc/<pid>/numa_maps`，
  不是看日志里的 `memory_bound`。

`kunpeng_runtime.py` 在 `binding="library"` 时把这条写进 `notes`：
"All Python/NumPy tensors must be allocated after applyInitQcu, or before it with an
equivalent NUMA-local cpuset."

## 5. 自检命令

```bash
# 每 rank 的最终拓扑（这是唯一可信的绑定证据）
KUPL_TOPOLOGY_REPORT=1 ... 2>&1 | grep 'PYQCU::KUPL::TOPOLOGY'

# 期望输出形状：
#  local_rank=0 local_size=2 numa_nodes=16 cpu_node=0 cpuset=[0-36]
#  memory_node=16 memory_policy=bind memory_bound=true threads=18
#  bound_threads=18 source=sysfs
```

判据：`bound_threads` 必须等于 `threads`（库里有硬检查，不等就抛），`cpuset` 的
长度必须 ≥ `threads`，且**不同 rank 的 `cpu_node` 必须不同**（同一 NUMA 域里放
多个 rank 时 `ranks_on_node` 会把该域的 CPU 均分，此时看 `cpuset` 是否互不重叠）。

`source=` 字段的含义：`sysfs` = 从 `/sys/devices/system/node/*/cpulist` 读到；
`affinity-fallback` = 读不到拓扑，退回按进程亲和集均分（此时**不可信**，说明
sysfs 不可用或容器限制）。
