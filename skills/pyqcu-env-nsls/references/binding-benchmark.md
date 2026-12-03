# 在生产路径上验证绑定，而不是只在探针里

探针（`scripts/nsls_probe.sh`）只证明**绑定配置生效**：`cpuset`、`bound_threads`、
`memory_node`。它**不证明**绑定会改变求解行为。两者要分开验，本文件记录后者。

## 1. 为什么要单独验

绑定是配置项，不是调优旋钮，但"生效"与"有影响"是两件事：

- 探针的 payload 只做 `applyInitQcu` + `applyEndQcu`，不分配大张量、不做 halo 交换；
- 一个 `cpuset` 正确的进程完全可能因为页落在错误的 NUMA 域而变慢；
- 反过来，一个 `bound_threads=0`（配置 A，由 MPI 绑定）也可能和库内绑定一样快。

所以判断"绑定是否值得"必须跑**真实求解**，并且比的是**机器无关量**（迭代数、
独立真残差），墙钟只作为同机同配置的辅助列。

## 2. 一次合格的对照实验（四个臂，同一分配内背靠背）

| 臂 | 环境变量 | `mpirun` | 它回答什么 |
|---|---|---|---|
| **B** 库内绑定 | `KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=TH` | `--map-by ppr:1:numa --bind-to none` | 库接管放置时的基线 |
| **A** 调度器绑定 | `KUPL_NUMA_BIND=0 KUPL_OMP_THREADS=36` | `--map-by ppr:1:numa --bind-to numa` | MPI 接管放置是否等效 |
| **C** HBM | B + `KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind KUPL_REQUIRE_MEMORY_BIND=1` | 同 B | 片上内存有没有收益 |
| **D** 未绑定对照 | `KUPL_NUMA_BIND=0 KUPL_OMP_THREADS=TH` | `--bind-to none` | 不绑定时差多少（这是最有信息量的一臂） |

四个臂必须：

1. **同一个分配内背靠背**（同一节点、同一邻居状态），否则跨分配比较无意义；
2. **同一 gauge / source / 质量 / 容差**——用 `solve_case.py` 的同一 `--out-dir`
   派生目录，不要各自 `prepare`;
3. **先过库校验**：导出符号 < 41 直接拒绝测量（见
   [`traps.md`](traps.md) §21），否则测到的是过期库；
4. **记录 `cpuset` 与 `ops`/`threads`**：墙钟没有这两项就不可比。

`#DSUB -T` 要按四个臂的总时间给，不要按单臂：一个臂撞墙钟会让整批作废。

## 2b. 实测结果（2026-12-03，`cn12040`，L24，8 rank × 9 thread，2×2×2×1）

同一次分配内背靠背，六个臂（B 与 D 各跑两轮）：

| 臂 | 环境变量 | iterations | final_true_residual | wall (s) | 相对 B |
|---|---|---:|---:|---:|---:|
| **B** 库内绑定 | `KUPL_NUMA_BIND=1`，TH=9 | 18 | 6.862e-07 | 0.5906 / 0.5865 | 1.00 |
| **C** HBM | B + `MEMORY_NODE=local+16` `policy=bind` `REQUIRE=1` | 18 | 6.862e-07 | 0.5824 | 0.99 |
| **D** 不绑定 | `KUPL_NUMA_BIND=0`，TH=9 | 18 | 6.862e-07 | 0.9076 / 0.9069 | **1.54** |
| **E** 不绑定 1 线程 | `KUPL_NUMA_BIND=0`，TH=1 | 18 | 6.862e-07 | 0.8534 | 1.45 |

读法：

- **迭代数与真残差逐位相同**（18 / 6.862e-07），所以绑定没有改变数值路径，只改变了
  执行效率。这是这条对照成立的**前提**，比墙钟更重要。
- 不绑定比库内绑定慢 **1.54×**，两轮分别是 0.5906/0.5865 与 0.9076/0.9069，
  组内离散 <1%，组间差距远大于离散。
- **HBM 没有收益**（0.5824 vs 0.5906，差 1.4%，在离散范围内）。`local+16` 是
  *同一封装内但不同 NUMA 域* 的内存，distance 61，不是本地 DDR；对这个工作集来说
  容量（每节点 4 GiB）与延迟都不构成优势。要宣称 HBM 有用必须先在**能装进 4 GiB
  且真的受带宽限制**的工作负载上测，不能沿用这一条。
- `TH=1` 比 `TH=9` 只慢 1.45×，说明这个规模下 dslash 已经是访存受限而非线程受限；
  线程数不是主要矛盾，**绑定才是**。

## 3. 驱动

`scripts/nsls_binding_bench.sh`。它做的事：

```text
校验库符号（<41 拒绝）
→ 单进程 prepare_case.py 生成 gauge/source（输入不可由多 rank 并发生成）
→ 各臂依次运行 solve_case.py --backend kupl（驱动自己拉起 mpirun）
→ 每个臂落 report.json
→ 打印 SUMMARY：status / iterations / wall / final_true_residual / converged
```

两个必须写在脚本里的坑（都实测踩过）：

- `prepare_gauge`/`prepare_source` **没有 rank 保护**，8 rank 同时写会得到
  `BlockingIOError: Unable to create file (unable to lock file, errno = 11)`；
- `solve_case.py` **自己在内部拉起 `mpirun`**，外面再包一层就是
  `mpirun does not support recursive calls`。

读结果时按这个顺序看：

1. **`status` 全 PASS 且 `residual_verified=true`** —— 否则先修，不要比墙钟；
2. **迭代数**是否相同 —— 绑定不应改变迭代数；若变了，说明某臂的算子在数值上不同
   （例如线程数导致的归约顺序差异），必须指出；
3. **`relative_residual`** 是否在同一量级 —— 迭代数相同而残差差很多，说明某臂没收敛到
   同一容差；
4. 只有前三条都平，才看**墙钟**，并且要写出 `threads`、`ranks`、`cpuset`、
   是否独占（`-x job`）。

## 4. 已知的陷阱（都在本技能其它文件里）

- 只写 `--map-by` 不写 `--bind-to` 等于没绑（[`node-binding.md`](node-binding.md) §2）；
- 配置 A 的 `bound_threads=0` 是**正常**的，不是失败（[`traps.md`](traps.md) §9）；
- 单 rank 跑 `KUPL_NUMA_BIND=1` 会被切片上限拒绝（[`traps.md`](traps.md) §15）；
- `setvars.sh` 与 `LD_LIBRARY_PATH` 的子 shell 问题（[`traps.md`](traps.md) §19/§20）；
- 判据行用 `grep` 抓不用 `tail`（[`traps.md`](traps.md) §22）。

## 5. 结果怎么记

每个臂至少记：

```text
arm  status  iterations  wall_seconds  relative_residual  residual_verified
     ranks  threads  cpuset  bound_threads  memory_node  memory_policy
     lib sha256  node name  whether -x job
```

**硬件身份缺失的墙钟不可比**，只能标"不可比"，不得据此宣称加速或回退。迭代数与
真残差是机器无关判据，任何机器之间都必须逐项核对。
