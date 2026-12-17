---
name: pyqcu-tune
description: 当任务涉及 PyQCU 的 autotune（运行时选择最优求解器/内核配置并缓存）、审查或扩展 pyqcu/tools/tune.py、或要把新的调优维接入某个后端时使用。
---
# pyqcu.tools.tune — 后端中立 autotune

## 它解决什么

同一份代码在不同格点、rank 数、精度和后端上最优配置不同。2026-12-07 的
L32 c128 实测矩阵就是例子：4 rank 最优是**纯 fine BiCGStab**（1340 次 /
38.46 s），mu35 V-cycle 110 次却要 54.61 s；8³×16 生产档最优却是一层
V-cycle post20。手工扫参无法进生产流程，`pyqcu.tools.tune` 把“按身份缓存
最优配置”做成公共能力。

## 模块契约（`pyqcu/tools/tune.py`）

- `TuneKey(backend, operation, geometry, dtype, device, aux)`：一次调优的
  身份。`geometry` 放格点与进程网格，`aux` 放剩余的稳定身份（mass/csw/
  stout/边界相位/levels/两阶段开关等）。**不得**把指针、时间戳或随机值
  放进键，否则缓存永不命中。
- `TuneSample` / `TuneResult`：每个候选的全部计时样本、median/MAD、
  后端返回的 details（迭代数、真残差）以及 `skipped` 原因都写进表，
  审计时不需要重跑。
- `search(key, candidates, measure, warmup=0, repeat=1, budget=None,
  cache=None, use_cache=True)`：
  - 命中缓存直接返回（`cached=True`），**不调用 measure**；
  - 未命中按候选顺序测，平局保留更早候选（生产默认不被噪声挤掉）；
  - 预算耗尽后剩余候选记 `skipped`，不静默丢弃；
  - 写回是原子写 + merge-on-write：只覆盖本进程 `put/remove/clear` 过的行，
    陈旧内存不会覆盖别的顺序调优作业刚写入的行。并发写同一文件不支持。
  - `use_cache=False` 强制重测（worker `--tune-force`）。
- `TuneCache`：JSON schema `pyqcu.tune.v1`，行键是 `TuneKey.row_id()`
  （`backend|operation|geometry|dtype|device|aux`）。坏文件只记
  `load_error`，绝不阻断搜索。

## 环境与 CLI

| 变量 | 语义 |
|---|---|
| `PYQCU_TUNE=0/false/off/no` | 关闭 autotune（缺省开启）；解析走同一词表，禁止 `bool("0")` |
| `PYQCU_TUNE_CACHE` | 表路径；缺省 `$PYQCU_ROOT/data/tune/pyqcu-tune.json`，无 ROOT 时 `~/.cache/pyqcu/tune.json` |
| `PYQCU_TUNE_BUDGET_MS` | 单次搜索预算（毫秒），缺省不限制 |

```bash
python -m pyqcu.tools.tune --list                 # 每行：row_id / best / seconds
python -m pyqcu.tools.tune --show '<row_id>'      # 完整行（含全部样本）
python -m pyqcu.tools.tune --clear '<row_id>'     # 删一行；--clear '*' 清空
```

## 已接入的调优维

### CUDA/DCU worker：`--tune-solver`

```bash
python -m pyqcu.testing.simple.mpi.worker ... --tune-solver \
    [--tune-cache PATH] [--tune-budget 600] [--tune-repeat 1] [--tune-force]
```

候选：生产默认 `fgmres-mu20` 起，`fgmres-mu35/24/16/10/8/6/0`、
`fgmres-mu6-pre4`、`fgmres-mu8-pre4` 与 `bicgstab`（levels=1 下 BiCGStab
忽略 mu）；每个候选可带 `mu_pre`，`_apply_candidate` 同时设置
`_MG_USE_OUTER_MODE_` 与 `_MG_MU_PRE_`。每个候选在**同一 runtime** 上用
真实求解计时；胜者写表并用于随后的正式计时解，报告的
`outer`/`mu_pre`/`mu_post` 字段改成胜者值，完整搜索结果在
`report["tuning"]`。键含 lattice/grid/dtype/device 名与算符/层级身份
（mass/csw/stout/相位/levels/two_stage/dof/mg_grid/nv_iters/
`PYQCU_MG_COARSE_C64`/`PYQCU_MG_FINE64`），换格点或换卡不会误命中。
worker 报告同时给出每解外层迭代数 `iterations`、
`iterations_per_solve`、`iterations_total`（FGMRES 与 BiCGStab outer
都从 native 日志解析）。

注意：worker 的 `--tune-solver` 只调外层（FGMRES/BiCGStab）和
`mu_pre`/`mu_post`（c64/c128 均可）；层级（mg-grid/dof/nv-iters/
coarse-c64/fine64）不在候选内，属于构建期选择。两段式（c64 预解）是
结构性分支，不在候选内；需要比较它时用两个作业。
FGMRES-GATE（历史名 GCR-GATE）会在弱 V-cycle 上触发退化，tuner 测到的就是真实生产行为，
不要为了“用上 V-cycle”而关闭门控（`PYQCU_MG_GATE=0` 仅作消融，
L32 实测 mu4 全程预条件 90 s，比退化后的 50 s 更差）。

**⚠ 2026-12-17 晚第三次严重实测错误（tuner 判读）**：若 tuner 在 MG 上选
`mu_post>=20`（尤其 `fgmres-mu35`）而历史候选 mu8/mu10 出现数千迭代，几乎
一定是粗空间/层级坏了，不是“大 mu 最优”。实例：CUDA in-run null builder
把 `clover_odd_inv` 别名为 `clover_even_inv`，默认 symmetric BiCGStab 用它
当 A_oo^{-1} → 垃圾层级 → FGMRES-GATE 关闭预条件（window factor ~0.90），
mu10 = 1934 it/9.34 s；同库显式历史 cache = 51 it/1.943 s；tuner 于是被迫
选 mu35（4.28 s）。发布 MG tune 结果前必须检查
report `preconditioner_gate_events==0`/`gate_disabled==False`，
并与显式 cache 同配置 A/B 一致；证据 `logs/v202612172050.txt`。

## 设计来源（照抄与移植的依据）

- QUDA（`~/quda/include/tune_quda.h`、`tune_key.h`、`lib/tune.cpp`）：
  `TuneKey=(volume, kernel, aux) → TuneParam(block/grid/shared/carve-out/
  aux)`；内核继承 `Tunable` 提供候选推进与资源约束；`tuneLaunch()` 计时
  取最快并持久化；`min_tune_time/iterations` 控制每档采样。
- PyQCD（`~/PyQCD/pyqcd/einsum/_autotune.py`、`_tune_axes.py`、
  `_cache.py`）：**首调即调**；环境开关按文档词表解析；每键每进程只尝试
  一次（失败也记账）；线程本地 + 按键集合的双重防重入；候选按实测价值
  排序并用 `min_wall_ms` 剪枝。

PyQCU 的键比 QUDA 多 lattice/grid/dtype/device/lib 身份，避免换机器或
换规模复用旧结果；这是有意的差异，不要“简化”回 QUDA 的三元组。

## 新增一个调优维的步骤

1. 定义候选清单：**第一个候选必须是生产默认**（平局时它赢）。
2. measure 必须能重复执行同一操作且不改动后续状态；需要重置的状态在
   measure 内重置。
3. 键里写全“结果只在该身份下有效”的字段；新增字段放 `aux`，
   用稳定的文本格式。
4. 给 `search` 传 `budget`，否则一次首调可能在慢候选上花很久。
5. 契约测试：在 `pyqcu/testing/python/test_tune.py` 加策略层测试
   （用合成 measure，不需要 GPU），并至少做一次真实后端的
   `cached=False → cached=True` 复跑。

## 已知边界

- 原生 CUDA kernel 的 `_BLOCK_SIZE_` 是**编译期常量**（define.h 当前默认
  256，面向 DCU/ROCm；128 为 NVIDIA 生产候选注释值，8/16 为小格点测试）。
  运行时调 block size 需要扩 ABI 并让内核按运行时分派，
  属第三阶段，不要在调优层假设它可调。
- Torch 后端的 einsum 路径/实现调优价值低于求解器调优（本切片张量小），
  列为第二优先。
- 表的并发写不支持；一次只跑一个调优作业。
