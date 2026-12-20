---
name: pyqcu-tune
description: 当任务涉及 PyQCU 的 autotune（运行时选择最优求解器/内核配置并缓存）、审查或扩展 pyqcu/tools/tune.py 或 pyqcu/tools/solver_tune.py、或要把新的调优维接入 CUDA/KUPL/Torch 某个后端时使用。
---
# pyqcu.tools.tune / pyqcu.tools.solver_tune — 自动调优

## 它解决什么

同一份代码在不同格点、rank 数、精度、后端和硬件上最优配置不同。2026-12-07
的 L32 c128 矩阵显示 4 rank 最优点是纯 fine BiCGStab，而 8³×16 生产档最优点是
一层 V-cycle post20；2026-12-17 对齐复测显示 CUDA 的最佳 MG 配置为 `mg_best`
（E20 / grid 4⁴ / nv3 / FGMRES+MR / mu-pre 0 / mu-post 20 / cmi 8 / ctol 1e9 /
restart 5 / in-run），NSLS KUPL 的最佳 L24 配方为 test50（mu-post 6 / nv-tol
0.05 / mixed-coarse+fine64 / skip-export-galerkin）。手工扫参无法进生产流程。
`pyqcu.tools.tune` 提供后端中立的搜索/缓存/超时/剪枝与 profile/record 记录，
`pyqcu.tools.solver_tune` 提供三端 QCU 求解器的生产自动调优 CLI。

## 模块契约（`pyqcu/tools/tune.py`）

- `TuneKey(backend, operation, geometry, dtype, device, aux)`：一次调优的身份；
  `solver_tune` 的 `aux` 放 mass/csw/stout/相位/ranks/min_local/min_size/atol/
  gate/max_iter/repeat/seed/chunk/metric、库 SHA、候选计划摘要（presets/
  quick/strategy/top_k/block_sizes/threads/min_local/min_size/max_grids/
  max_candidates）；host **不**进 key（只写 CSV 行，同硬件节点可复用缓存）。
  **不得**放指针、时间戳、随机值；换格点、换卡、换库、换求解目标或候选计划
  都不能误命中。
- `TuneSample` / `TuneResult`：记录每个候选的 `seconds`、median/MAD、`details`
  （迭代数、独立真残差、setup 分项等）、`status`（`ok` / `timeout` / `error` /
  `pruned` / `skipped`）与 `reason`。
- `search(key, candidates, measure, *, warmup=0, repeat=1, budget=None,
  cache=None, use_cache=True, log=None, timeout=None, min_wall_ms=None,
  min_wall_factor=1.0, time_key=None)`：
  - 命中缓存直接返回（`cached=True`），**不调用 measure**；
  - 按候选顺序测量，平局保留更早候选（第一个候选必须是生产默认）；
  - `timeout`：每次调用超时，超时记 `status=timeout`；`measure` 抛
    `TuneTimeout` 也会被记录并继续扫下一个候选；普通异常记 `status=error`；
  - `min_wall_ms` 剪枝：初值取显式 `min_wall_ms` 或 `timeout*1000`；每个成功
    候选把上界降到其最快单次调用，后续候选单次调用超过
    `min_wall_ms*min_wall_factor` 即记 `status=pruned`，原因固定为
    `耗时大于min_wall_ms,此组被终止  wall_ms=...  min_wall_ms=...`（PyQCD
    einsum 口径；`solver_tune --min-wall-factor` 默认 1.0）；`min_wall_ms=0`/None 且无 timeout 时不剪枝；
  - `budget`：整轮预算耗尽后剩余候选记 `status=skipped`；
  - `time_key`：当后端报告自己的受测时间（如 `metric_seconds`）时，用它覆盖
    Python 外层墙钟作为 sample 时间，详情里仍保留整个 runner 墙钟；
  - `repeat`/`warmup` 语义保持不变；`search` 内的 `timeout` 是进程内软超时
    （Python 线程无法打断阻塞的原生 CUDA/KUPL 调用）；生产 runner 用子进程 +
    `os.killpg` 做真正的硬超时。
- `TuneCache(path, save_enabled=True)`：
  - JSON schema `pyqcu.tune.v1`，行键是 `TuneKey.row_id()`；原子写 +
    merge-on-write；坏文件只记 `load_error`，不阻断搜索；
  - 同时写出与 JSON 同目录的 `pyqcu.solver.profile.csv`（每个 key 一行 winner）
    与 `pyqcu.solver.record.csv`（全部候选、全部样本、status/reason、details）；
    参考 `~/PyQCD/pyqcd/einsum/_profile_cache.py` 的 profile/record 分层；
  - `read_records(path)` 供报告/工具读取 record.csv；命中查找由 JSON 表承载
    （JSON 同时保存 winner 与全部 samples），profile.csv 是每 key 胜者的
    PyQCD 风格导出 sidecar，record.csv 是全量审计 sidecar。
- 环境/CLI：
  - `PYQCU_TUNE=1/true/on/yes` 开启 autotune，未设置或 `0/false/off/no`
    为**默认关闭**（未知值按关闭，禁止 `bool("0")`）；显式
    `solver_tune` CLI 不受该开关限制；
  - `PYQCU_TUNE_CACHE`、`PYQCU_TUNE_BUDGET_MS`、`PYQCU_TUNE_TIMEOUT_S`；
  - `python -m pyqcu.tools.tune --list|--show '<row>'|--clear '<row>'`

## 生产求解器自动调优：`pyqcu.tools.solver_tune`

```bash
# 先指定后端（每次只 tune 一端；rank 总数由 --ranks 固定）
python -m pyqcu.tools.solver_tune --backend cuda --lat 24 24 24 64 --ranks 4 \
  --dtype c128 --gauge conf.lime --source source.h5 \
  --mass -0.277 --csw 1.160920226 --t-boundary -1 \
  --timeout 900 --budget 7200 --strategy staged --metric solve \
  --mpirun "$REPO/refer/huzc/srun_mpi_wrapper.sh"
python -m pyqcu.tools.solver_tune --backend kupl --lat 24 24 24 64 --ranks 16 \
  --dtype c128 --gauge conf.lime --source source.h5 --threads 18 9 36 \
  --timeout 900 --budget 7200 --mpirun mpirun
python -m pyqcu.tools.solver_tune --backend torch --lat 8 8 8 16 --ranks 1 \
  --dtype c128 --gauge gauge.h5 --source source.h5 --timeout 300 --quick
```

- **候选空间**：
  - 求解器族：按 dtype 只生成一个 BiCGStab 预设以节约 tune 时间——c128 用
    `bistabcg-mixed`（真混合精度 BiCGStab：CUDA G40 / KUPL
    `KUPL_CLOVER_MIXED=1` / Torch `mixed_bistabcg`），c64 用 `bistabcg-full`；
    另含 Legacy-Multigrid 参数预设。CUDA 以 `mg_best` 为首，变体覆盖 mu_post /
    mu_pre / smoother / cmi / ctol / restart / mg-grid / dof / nv_iters /
    coarse-c64 / fine64 / two-stage；KUPL 以 test50 配方为首并覆盖对应变体；
    Torch 以 Legacy-Multigrid `bicgstab` 为首并含 `ca-gcr`、dof/restart/
    cmi/ctol/mg-grid 变体。不同后端/精度不支持的组合不生成（例如 c64 不测
    mixed BiCGStab、c128 不测 full BiCGStab；Torch standalone mixed BiCGStab
    只支持单 rank HDF5 输入）。
  - 并行分割：`--ranks` 固定；自动枚举所有合法 4D grid（`prod(grid)==ranks`、
    每轴整除格点、局部格点每轴偶数且 `>= --min-local`（默认 4）、MG 的
    odd-Schur 局部格点 `(lx,ly,lz,lt/2)` 被 `mg_grid` 整除；CUDA 另要求局部
    parity 体积 `>= max(block_sizes)`，避免格点小于一个 block）。排序先按局部
    各向同性（aspect ratio），再看 grid 轴向。
  - CUDA 运行时 block-size：候选 `--block-sizes`（默认 `256 128 64`，必须为
    `[16,256]` 内 2 的幂），由环境变量 `PYQCU_CUDA_BLOCK_SIZE` 传入
    `LatticeSet::init()`；每个候选是独立进程，环境变量与 `gridDim` 一致。
  - KUPL 线程：`--threads` 显式给出每个 rank 的 `KUPL_OMP_THREADS` 候选
    （保持顺序）；未给时用 `SLURM_CPUS_PER_TASK` 或 affinity/ranks 推导，首个
    为全量可用线程，再列 2 的幂降序。值必须各 rank 相同且不超过该 rank 的
    affinity。
  - 搜索策略：`--strategy staged`（默认）先在全预设上用默认 grid/layout 测
    solver 配置，再对胜出（`--top-k`）配置展开全部 grid × block-size/threads
    组合；`--strategy full` 直接展开完整笛卡尔积；`--quick` 只保留生产默认 +
    少量变体（冒烟/CI）；`--dry-run` / `--dump-candidates` 只打印计划；
    `--max-candidates` 可截断完整矩阵。
- **执行与安全**：
  - 每个候选独立子进程（新 MPI/本地进程），父进程 `Popen` +
    `start_new_session=True`，超时用 `os.killpg(SIGTERM→SIGKILL)` 硬杀并记
    `status=timeout`；stdout/stderr 存 `cand_*/run.log`，报告存
    `cand_*/report.json`。
  - 默认复用 `pyqcu.testing.simple.mpi.solve_case`（三端 MG，
    `--no-tune-solver` 防止嵌套 tune）与 `mpi/qcu_bistabcg.py`、
    `mpi/kupl_bistabcg.py`、`torch_mixed_bistabcg.py`（BiCGStab）；需要
    checkout 中的 `pyqcu.testing`，`main()` 在启动时即检查并清晰报错（安装态
    无 `pyqcu.testing`），`--dry-run` 不需要驱动。
  - 后端边界（fail-closed）：KUPL BiCGStab 驱动按原样消费规范场，因此
    `--backend kupl` 配 `--stout-nstep > 0` 必须提供预涂抹规范场并加
    `--stout-already-applied`，否则参数解析直接拒绝（避免 MG 用涂抹后算子而
    BiCGStab 用未涂抹算子）；CUDA/`torch_mixed_bistabcg` 会透传
    `--stout-already-applied`；Torch standalone 混合 BiCGStab 仅单 rank HDF5，
    Torch MG 外层支持 `bicgstab`/`ca-gcr`/`fgmres`（FGMRES(10)+MR 平滑）。
  - CUDA 预设包含 `mg_mu8`/`mg_mu10`/`mg_mu12` 等（bug50 实测最优在
    mu8/mu10 区间，L24 stout_laplace c128 应复现 mu8/mu10 胜出、E20/grid 4⁴）。
  - 缓存目录：profile/record 文件名固定为 `pyqcu.solver.profile.csv` /
    `pyqcu.solver.record.csv`（与 PyQCD einsum profile-dir 约定一致），每个目录
    只放一个 JSON 缓存（默认 `PYQCU_TUNE_CACHE` 统一累积三端 key）。
  - `--metric solve`（默认，solve-only）或 `total`（setup+solve）；记录中同时
    保留 `solve_seconds`/`setup_seconds`/`total_seconds` 与原始 report 字段，
    profile/record CSV 与 summary JSON 都含中间参数。CUDA `--two-stage` 的
    c64 stage 单独记在 `two_stage_seconds`，`solve_seconds` 必须加上它（生产
    一次求解两段都付费）；KUPL 不生成 `mg_two_stage`（worker 不支持，避免
    静默退化成普通 MG）。
  - **发布/验收门（强制）**：候选必须 `status=PASS`、独立真残差
    `<= max(--acceptance-atol, report.residual_acceptance)`、迭代数存在且
    > 0（CUDA/KUPL/Torch 报告字段逐端提取：`iterations`/`final_iterations`/
    `iterations_per_source`/样本 `iterations`；缺失即拒绝）；CUDA
    MG 报告必须带 `preconditioner_gate_events==0` 且
    `preconditioner_gate_disabled==False`（缺字段、门控触发或预条件子被禁用
    直接拒绝，防 2026-12-17 的粗空间损坏假“大 mu 最优”；实测 mu_post=0 在
    L24 stout_laplace 触发 gate 被拒并继续下一候选）。不生成也不使用
    已被剔除的 small-E 假 MG 配置；MG 报告仍含 `mu_post`/`dof`/`mg_grid`/
    `nv_iters`/`coarse_tol_factor` 等完整字段。
  - `--min-wall-factor` 可调 `min_wall_ms` 剪枝倍率（默认 1.0 为 PyQCD 口径；
    共享节点噪声大或需要稳健近优竞争时可设 >1，或对决赛用 `--repeat 3`）。
    注意子进程 runner 的剪枝是测完后判定（真实被测时间仍已取得并记入
    record.csv 的 details），硬超时才真正 kill 进程组。
- **缓存/记录**：每个阶段写 `TuneCache`（JSON + profile/record CSV），最终
  winner 写入稳定 primary key；`--summary`（默认 `work_dir/tune_summary.json`）
  汇总各阶段全部 samples、候选配置、耗时、缓存路径与工作目录。

## 已有 worker `--tune-solver`（向后兼容）

`simple/mpi/worker.py --tune-solver` 仍只在该 CUDA worker 内对已有层级做 11 个
outer/mu_pre/mu_post 候选搜索（`fgmres-mu20` 起，含 `fgmres-mu35/...`,
`bicgstab`），并在同一 runtime 内复用层级；它现在同样享有 `tune.py` 的 CSV
profile/record 与状态记录。它**不**调层级（dof/mg-grid/nv-iters/coarse-c64/
fine64）、block-size 或 grid/threads；要全空间生产调优请用 `solver_tune`，或
在 `solve_case` 中显式传 `--no-tune-solver` 由外层 tuner 控制候选。

## FGMRES-GATE 与历史严重错误（必须遵守）

- 不要在 tuner 里关闭 `PYQCU_MG_GATE`/`PYQCU_MG_GATE_OFF` 来“让 V-cycle 生效”；
  门控是生产行为，关掉它会让弱 V-cycle 持续付出高代价（L32 mu4 90 s vs 退化后
  50 s）。
- 若 tuner 选 `mu_post>=20` 而 mu8/10 出现数千迭代并触发门控，几乎一定是粗空间/
  层级损坏而非“大 mu 最优”。先检查 `preconditioner_gate_events==0` /
  `preconditioner_gate_disabled==False`、`null_vector_seconds` 与
  `null_vector_total_seconds` 同量级，并做 in-run 与显式历史 cache 同配置 A/B
  （L24 stout_laplace c128 应 ~51–60 it / ~2 s）后才可发布；
  `logs/v202612172050.txt` 是第三次严重错误证据。
- 不得用 `qcu_mg_smallE_*`、错配 grid/mg-grid、QUDA tune-off 行或未核对
  `mass/csw/stout/phase/dtype` 的结果作为最佳配置对照。验收最佳性能时按端点/
  环境分别与各自参考（AC9R CUDA 对齐 v3 `bug50`、NSLS KUPL `test50`、同输入
  满血 tuned QUDA `QUDA_ENABLE_TUNING=1`）比较，不要求三端共享同一配置。

## 2026-12-21 shipped `pyqcu.mrhs.tune_solver`

- `m.tune_solver(source, repeat=, budget=, cache=, use_cache=, log=)` 在已建好的
  原生 CUDA Legacy-MG 层级上用真实 solve 扫 11 候选（fgmres-mu20/35/24/16/10/
  8/6/mu6-pre4/mu8-pre4/mu0/bicgstab），候选计时取 MPI MAX（跨 rank 同 winner），
  rank0 写 `TuneCache` JSON + profile/record CSV；`use_cache=False` 先 pop 当前
  key 仍以 `use_cache=True` 搜索并保存；候选在计时外做独立
  `applyCloverDiracQcu` 残差校验，缺迭代/残差、gate 事件非 0 或超验收容差记
  error fail-closed。微格 76247971 已验证 `tune_rank0.json` 写出与 winner 应用。

## 设计来源与新增调优维步骤

- QUDA `tune_quda.h`/`tune_key.h`/`lib/tune.cpp`：`TuneKey→TuneParam`、按身份
  缓存、计时取最优；PyQCD `pyqcd/einsum/_autotune.py`、`_tune_axes.py`、
  `_profile_cache.py`、`_tune_runner.py`：环境开关词表、首调即调、线程本地+
  按键防重入、`min_wall_ms` 剪枝、子进程组级超时、CSV profile/record 分层
  （本库以 JSON 表作为命中源，CSV 作导出台账）。
- 新调优维接入：第一个候选必须是生产默认；measure 须可重复且不改后续状态；
  键里写全稳定身份字段（含库与硬件指纹）；measure 用 `time_key` 报告真实
  受测时间；给 `search` 传 `timeout`/`budget`/`min_wall_ms`；在
  `pyqcu/testing/python/test_tune.py`/`test_solver_tune.py` 加纯策略测试，并做
  一次真实后端 `cached=False → cached=True` 复跑。
- 已知边界：CUDA 运行时 block-size 只覆盖常规生产 kernel（`lattice_set`/
  dslash/BiCGStab/MG 路径），Strict/file 中硬编码 `__launch_bounds__(512)`
  宽 coarse 8-lane kernel 与 `64×8` split 保持固定；`PYQCU_CUDA_BLOCK_SIZE`
  是进程级环境变量，必须在 `LatticeSet::init()` 前设置（tuner 每候选新进程）；
  KUPL 线程改变了 OpenMP/NUMA 绑定需重开进程；Torch standalone mixed BiCGStab
  仅单 rank、HDF5 输入；表的并发写不支持（一次一个调优作业）。
