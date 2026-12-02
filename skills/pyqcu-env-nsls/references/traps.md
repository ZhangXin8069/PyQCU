# 会让人误判的陷阱（都是实测踩过的）

每条都写清"看到什么 → 真实原因 → 怎么判"。顺序按被误判的代价从高到低。

## 1. `torch.vdot` 在 1.12.1 上对复数静默返回 0

本集群 torch 是 **1.12.1**（[`environment-facts.md`](environment-facts.md) §4.1）。这个版本里：

```python
import torch
torch.vdot(torch.tensor([1+2j, 3-1j]), torch.tensor([2+0j, 1+1j]))
# 返回 tensor(0.)，正确答案是 4+0j
```

后果：**所有基于 torch 的复数求解器在这台机器上都是坏的**，但症状伪装成

```text
BiCGStab breakdown at iter 0: rho ≈ 0
```

如果按"内积为零 → 基退化"去查，会浪费很久。判据：在登录节点直接跑上面两行，
返回 0 就是中招。仓库已在 `pyqcu/cann/__init__.py` 的 `vdot` 里绕过（复数走
`sum(conj(a)*b)`，与 torch 版本无关），并有回归测试把 `torch.vdot` 打桩成返回 0
来确认绕过生效。**不要在作业脚本里直接调 `torch.vdot`。**

## 2. `/tmp` 在计算节点上是节点本地的

登录节点写 `/tmp/tl3.py`，作业里 `python3 /tmp/tl3.py` 得到：

```text
python3: can't open file '/tmp/tl3.py': [Errno 2] No such file or directory
```

`/tmp` 没有跨节点共享。**所有作业要用的脚本必须放在 `/home/share/nsls_yangyb/`
下**，或在作业脚本里用 heredoc 现场生成。本次探针连续失败三次都是这个原因。

## 3. `python -m pyqcu` / `python3` 在计算节点默认是错的解释器

不 source `setvars.sh` 并用 anaconda 的绝对路径，作业里 `python3` 可能没有
numpy/h5py/torch，或者根本没有 `mpirun`（`RC=127`，十几秒结束）。

固定写法：

```bash
source /work_ssd/software/HPCKit/25.2.1/setvars.sh
export PATH=/work_ssd/software/HPCKit/25.2.1/hmpi/bisheng/release/hmpi/bin:$PATH
export PATH=/work_ssd/software/soft/tool/anaconda3/2023.3/bin:$PATH
```

`cmake` 不 source 会报 `Could not find CMAKE_ROOT`——同样一条根因。

## 4. `-R cpu=N` 不缩小 cpuset

见 [`node-binding.md`](node-binding.md) §1.1。写 `#DSUB -R "cpu=4"` 得到的
`Cpus_allowed_list` 仍是整节点 592 个 CPU。想限制只能靠 `--bind-to` 或
`KUPL_NUMA_BIND`。

## 5. 只写 `--map-by` 不写 `--bind-to`，MPI 绑定完全不生效

见 [`node-binding.md`](node-binding.md) §2。实测 `--bind-to none` 与
`--map-by ppr:1:numa --bind-to none` 的输出逐字相同，两个 rank 都拿到 592 个 CPU。

## 6. `KUPL_NUMA_BIND=1` 与 `OMP_PROC_BIND` 互斥，直接抛错

```text
PYQCU::KUPL::INIT:
 KUPL_NUMA_BIND=1 owns CPU placement; unset OMP_PROC_BIND (use mpirun --bind-to none)
```

作业脚本里要先 `unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY`。
从登录节点继承下来的变量会带进作业。

## 7. `KUPL_OMP_THREADS` 的上限是"该 rank 分到的切片"，不是域的 CPU 数

2 rank 时每 rank 得整个 37-CPU 域（上限 37），32 rank 时得 18（上限 18）。
单 rank 时分配公式把 16 个域都算进去，切片只有 `37/16 ≈ 2`——**单 rank 跑
`KUPL_NUMA_BIND=1` 会意外被拒**：

```text
KUPL_OMP_THREADS exceeds the NUMA-local CPU set
```

判据与公式见 [`node-binding.md`](node-binding.md) §3.1–§3.2。单 rank 调试时
要么给 `TH` 一个很小的值，要么直接 `KUPL_NUMA_BIND=0`。

## 8. `set_mempolicy` 在部分节点/环境返回 `EINVAL`

实测在登录节点上：

```text
PYQCU::KUPL::INIT:
 KUPL NUMA memory policy: set_mempolicy failed: Invalid argument
```

此时 `KUPL_REQUIRE_MEMORY_BIND=1` 会让进程直接 abort。**先用不带 `REQUIRE` 的
形式探一次**，确认 `KUPL_TOPOLOGY_REPORT` 里 `memory_bound=true` 再加固。
`memory_bound=true` 只说明 `set_mempolicy` 返回成功，**不代表页真的落在目标节点**
——要读 `/proc/<pid>/numa_maps` 的 `N<k>=<pages>` 才算证据。

## 9. `binding=FALSE` / `bound_threads=0` 不是失败

配置 A（`KUPL_NUMA_BIND=0` + `--bind-to numa`）的日志里 `bound_threads=0`、
`memory_policy=default` 是**正确状态**：库不接管放置，由 MPI 负责。不要把它当
"绑定没生效"去改配置。

## 10. `nproc`=592 与 `lscpu` 的 `CPU(s)`=608

608 里有 16 个 CPU 被屏蔽（每个 NUMA 节点挖掉最后一个）。用 608 算
`threads × ranks` 会高估 2.7%。判据：用 `nproc`，或直接读 `/proc/self/status`
的 `Cpus_allowed_list`。

## 11. 数据类型的默认值不是"合理值"

`params[14]`（`kDataType`）合法值是 `2`（c64）与 `3`（c128），**默认 0 会抛**
`unsupported data type`。写最小探针时很容易忘，看到这个错误先查 `p[14]`，
不要去查绑定。

## 12. h5py 无 MPI 是环境事实，不是缺陷

`h5py 3.7.0` 的 `get_config().mpi` 实测为 **False**，HDF5 是 1.10.6，没有 `mpio`
driver。多 rank 时日志会出现：

```text
ranked cache unavailable; using global cache
```

这是**预期回退**。不要把"编译 MPI 版 h5py"当成修复步骤——那会引入新的版本冲突，
而且 ranked 路径的收益在这个规模上未经验证。

## 13. 单样本墙钟不可比

同配置实测出现过 11 s / 6 s / 20 s。任何 A/B 都必须：

- 每单元 ≥3 样本，记 min/median；
- 固定节点（`-nl` 只是偏好，要事后用 `djob -ll` 的 `execNode` 核对）；
- 记录独占还是共享（`-x job`）；
- 迭代数与真残差是机器无关判据，**优先比这两个**。

## 14. `set -u` 会让 `setvars.sh` 直接退出

作业脚本写 `set -u` 后 source HPCKit：

```text
/work_ssd/software/HPCKit/25.2.1/setvars.sh: line 130: comp_names[$comp_name]: unbound variable
```

`setvars.sh` 内部用了未绑定数组，在 `set -u` 下立刻中止，脚本停在 source 那一行，
后面的 `mpirun` 全部没跑。**作业脚本不要开 `set -u`**；要检查变量就显式
`[ -n "${VAR:-}" ]` 并在需要时自己报错。

## 15. 单 rank 跑 `KUPL_NUMA_BIND=1` 会被拒

分配公式把 `local_nodes.size()`（16 个域）也算进去，单 rank 时切片只有
`37 / 16 ≈ 2` 个 CPU，`KUPL_OMP_THREADS=18` 直接触发

```text
KUPL_OMP_THREADS exceeds the NUMA-local CPU set
```

单 rank 调试要么给很小的 `TH`，要么 `KUPL_NUMA_BIND=0`。多 rank 才是这套绑定的
设计场景。

## 16. 最小探针的 `params` 必须自洽，否则报的是别的错

`process-grid product does not equal MPI_COMM_WORLD size`、`unsupported data type`、
`fine tolerance must be finite and positive` 这些都不是绑定问题，而是探针把
`params` 写错了：

| 槽 | 必须 |
|---|---|
| `params[0:4]` | 格点，且四维乘积 / parity 要等于 `MPI_COMM_WORLD` 的 size |
| `params[13]` | `max_iter > 0` |
| `params[14]` | `2`（c64）或 `3`（c128），**0 会被拒** |
| `argv[1]` | `atol`，必须有限且为正 |

看到绑定相关的报错前先确认这三条，否则会把参数错误误读成绑定失败。

## 17. `python -m pyqcu --selftest` 在多 rank 下静默降级

2 rank 实测：

```text
pyqcu 0.1.18 self-test
  torch : PASS iterations=78 residual=1.549e-06 cpu
  kupl  : SKIP native self-test requires one MPI rank, got size=2
  cuda  : SKIP native self-test requires one MPI rank, got size=2
overall: PASS
```

`overall: PASS` 会让人以为 KUPL 验过了，其实两层都 SKIP 了。**自检必须单 rank 跑**
（`RANKS=1`，且此时 `KUPL_NUMA_BIND=0`）。单 rank 的正确输出是

```text
  torch : PASS iterations=77 residual=1.541e-06 cpu
  kupl  : PASS iterations=17 residual=2.499e-07 cpu
  cuda  : SKIP torch.cuda.is_available() is False
overall: PASS
```

## 18. `python -m pyqcu.test --quick` 不是 2 rank 的形态

2 rank 跑 `--quick`：Torch 各层全 PASS，但 native 行失败、最终 `RC=1`，并在 900 s
墙钟附近被截断。`--quick` 的 19 个 tier-0 用例是为单 rank、`8x8x8x16`、c64 设计的。
要跑多 rank 的矩阵用 `pyqcu.test` 的 `--mode full` 台账，不要用 `--quick`。
（该次实测 `torch/mg/legacy` 单层墙钟 144.3 s，是 `--quick` 里最慢的一项。）
