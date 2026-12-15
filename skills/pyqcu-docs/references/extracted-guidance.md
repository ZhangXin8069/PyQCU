# 从 `docs/**` 提取的工程参考

本文件只保存跨目录、会改变 agent 行为的稳定知识。完整公式、长表和历史记录回到
[`project-docs-map.md`](project-docs-map.md) 指向的原文。

## 1. 环境、构建与布局

```bash
source ./env.sh
bash ./install.sh cuda
bash ./install.sh dcu
bash ./install.sh kupl
```

- 基础运行要求 Python ≥ 3.9（`requires-python`，实测 3.11/3.12）；`PYTHONPATH` 必须
  包含仓库根。
- `install.sh cuda` 构建 CUDA 后端和 Cython 扩展；`install.sh kupl` 只构建独立
  KUPL 后端，不查找 `nvcc` 或创建 `pyqcu.cuda.qcu`。
- `install.sh dcu` 使用 `PYQCU_BUILD_BACKEND=dcu`、`make-dcu.sh` 和 DTK
  nvcc-compatible compiler；运行时仍使用 ROCm PyTorch 的 `cuda` API，不得把
  `cpp/dtk`/`pyqcu/dtk` 占位目录写成已实现后端。
- 纯 KUPL 后端不依赖 CUDA。`PYQCU_BUILD_BACKEND=kupl` 是 `setup.py` 的强制选路，
  旧版 PyTorch 使用 `pyqcu.cann.real_dtype()` 而不得调用 `dtype.to_real()`：

```bash
KUPL_ENABLE_NATIVE=OFF KUPL_ENABLE_LTO=OFF bash ./install.sh kupl
ctest --test-dir cpp/kupl/qcu/build --output-on-failure
python -m pytest -q pyqcu/testing/kupl
```

KUPL 的动态库稳定入口是 `cpp/kupl/qcu/libqcu.so`，由构建更新为指向实际 build
目录；需要隔离自定义构建时显式设置 `PYQCU_KUPL_LIB=/absolute/path/libqcu.so`。
`env.sh` 始终设置 `LD_LIBRARY_PATH` 和 `PYTHONPATH`，仅当仓库内 QUDA 库存在时
设置 `QUDA_PATH`；`QUDA_INSTALL` 可显式覆盖安装树。库架构和 ABI 必须与当前设备
及 PyQUDA 扩展一致。来源：`docs/env.md`、`docs/install.md`。

规范数据轴为 `s=spin`、`c=color`、`d=direction`、`p=parity`，时空维固定为最后
四轴 `x,y,z,t`。核心布局：

```text
splited_rank = [x,y,z,t]
gauge       = [c,c,d,x,y,z,t]
gauge_eo    = [p,c,c,d,x,y,z,t]
fermion     = [s,c,x,y,z,t]
fermion_eo  = [p,s,c,x,y,z,t]
wilson_term = [s,c,s,c,x,y,z,t]
wilson_term_eo = [p,s,c,s,c,x,y,z,t]
clover_term = [s,c,s,c,x,y,z,t]
clover_term_eo = [p,s,c,s,c,x,y,z,t]
```

来源：`docs/dims.md:1-24`。

## 2. 测试与示例入口

正式快速端口是 `pyqcu.test`（`python -m pyqcu.test`，随 sdist/wheel 发行，安装态可跑，
stdlib-only 导入）；`pyqcu/testing/**` 是非正式套件，只在源码 checkout 中（`MANIFEST.in`
prune、`setup.py` 排除，安装用户没有该包）。旧顶层 `examples/` 已删除，其内容按迁移规则
进入 `pyqcu/testing/**`。来源：`docs/examples.md`、`docs/ORGANIZATION.md`。

```bash
source ./env.sh
python -m pyqcu.test --list                               # 正式：30 个默认 tier 0 用例，不 import 后端
python -m pyqcu.test --quick                              # 正式：tier 0，8 8 8 16，c64
python -m pyqcu.test --mode list --json -                 # 正式：full-mode 台账行，不执行
python -m pyqcu.test --backend cpu --dtype complex128 --solver cg
(cd pyqcu/testing && pytest .)                            # 非正式全树
mpirun -np 4 python pyqcu/testing/python/conftest.py
python pyqcu/testing/qcu/single_qcu_api.py
pytest pyqcu/testing/quda
```

正式端口不 import `pytest`、不含 `test_*.py`，SKIP 必须带非空 reason（8 个 token：
`kupl_library`/`cuda_bridge`/`cuda_device`/`mpi_single_rank`/`h5py_mpi`/`mpi_grid`/
`shm_unavailable`/`device_unavailable`；CUDA 桥缺失时 `SKIP(cuda_bridge)` 是预期结果）；
`--quick` 不得用于性能结论。展开选项（`--lattice-size`/`--lattice-grid`/`--mg-grid`、`--gauge`/`--gauge-sigma`/
`--source`、`--mass`/`--kappa`/`--csw`、`--solver`/`--dslash`、`--device`/`--backend` 的
`cpu`/`dcu`/`npu` 别名）只改运行参数与用例筛选，权威清单是 `python -m pyqcu.test --list`。
`--mode list/prepare/prewarm/solve/merge/run/validate` 是 full-mode 工作台账
（`rows/reports/solutions/caches`、`--resume`/`--skip-failed`/`--run-label`、
`--gauge-file`/`--source-file`）；`--threads` 只在 torch runner 应用，KUPL/CUDA runner
仅记录。
`pyqcu/testing` 各子目录 `conftest.py` 是手动选择性入口；运行前检查被取消注释的测试集合，
避免把“pytest 启动成功”误认为目标测试已执行。

## 3. CUDA 生产执行拓扑

默认不变量：

```text
one Python process = one MPI rank = one GPU/DCU/GPGPU
```

跨设备并行通过 MPI rank 与四维格点分域；halo 和全局归约也走 MPI。设备选择必须在
PyTorch CUDA 与 native QCU 库初始化前完成。rank 数超过设备数只能作正确性冒烟，
不能报告为多卡加速。来源：`docs/cuda_execution_topology.md:7-53`。

每个进程只构造一个 rank-local `LatticeSet`/solver 上下文；`CUDA_VISIBLE_DEVICES`
等设备隔离变量必须在 PyTorch、Cython 桥或 native QCU 初始化前生效。MPI rank 数
默认应与参与设备数一致。

`MultiGpuMultigrid` 是单进程多线程、每线程跑完整 Legacy MG 的显式测试例外，
不是一次 solve 的跨设备分域，也不是生产模板。只有调用方显式导入并构造才启用。
来源：`docs/cuda_execution_topology.md:56-103`。

## 4. QCU、Strict 与 QUDA MultiGrid

### 4.1 先区分路径

- **QCU legacy** 指 `applyCloverMultigridQcu`，fine 系统为 odd-site Schur，粗层直接
  保存 33-tensor `A_c`，默认外层是 BiCGStab + 周期 additive coarse correction。
  **KUPL 侧同一 ABI 自 2026-11-25 起不同**：外层是右预条件 FGMRES(m=10)，周期
  additive coarse correction 已删除（原因与清单见 `logs/v20261126.txt`）。
- **KUPL BiStabCG** 是独立原生求解器，不是 MG 的占位别名：
  `lattice_solver.cpp::solve_compact_bistabcg()`/`solve_clover()` 由 OpenMP+MPI 实现，
  `applyCloverBistabCgQcu` 直接调用 `clover_bistabcg()`；共享 MG ABI 在没有粗空间
  （`_MG_USE_DEFLATE_==0` 或一层）时只转发到同一核心。当前缺独立多 rank CLI，
  不缺算法实现。
- **QCU Strict** 指 `applyMultigridStrictFgmresQcu`，使用 full-coarse、MATPC、
  `X/Y/Yhat` 持久层级和 fused right-FGMRES。
- **QUDA/PyQUDA** simple 默认使用 even-even MATPC、外层 GCR(8)、MG 右预条件、
  CA-GCR smoother 和 recursive coarse cycle。

来源：`docs/qcu_quda_multigrid_algorithms.md:18-43,272-418,437-467`。

### 4.2 Legacy 默认不是 QUDA-style MG

`simple/qcu_multigrid.py` 的默认路径是：

```text
Schur BiCGStab
+ 周期性 coarse correction
+ guarded coarse BiCGStab
+ adaptive correction gate
```

默认不是外层 FGMRES 或 CA-GCR。只有显式选择相应模式并配置 `_MG_MU_PRE_`、smoother、
cycle 位时才进入 MG 右预条件路径。`_MG_MU_PRE_=0` 在预条件路径回退为 4 步。
来源：`docs/qcu_quda_multigrid_algorithms.md:123-270,437-451`。

自适应门先跑 30 次纯 BiCGStab 标定；之后每 12 次比较窗口斜率，连续两个窗口改善
不足 15% 就永久关闭该 solve 的粗校正。单 rank 默认每 48 次用真 Schur 残差刷新；
旧注释中的“50 次”与实现不一致。来源：
`docs/qcu_quda_multigrid_algorithms.md:152-201`、
`docs/qcu_quda_multigrid_subalgorithms.md:822-868`。

### 4.3 粗算子的数据表示

| 路径 | 粗格几何 | 粗算子表示 | 邻接 |
|---|---|---|---|
| QCU legacy | compact odd coarse | 1 onsite + 8 nearest + 24 diagonal 的 33-tensor | 两跳支撑 |
| QCU Strict / QUDA | full coarse | onsite `X` + link `Y`；运行期常存 `X^-1`、`Yhat` | 一跳 |

33-tensor 不是“33 个邻居”；每个 block 是粗自由度之间的矩阵。Strict/QUDA 的
`X/Y` 是 Galerkin 有效量，不是原始物理 gauge/clover 的简单分块平均。两种 cache
的 geometry、槽序和 kernel 不兼容。来源：
`docs/qcu_quda_multigrid_coarse_operator.md:11-180`。

### 4.4 报告迭代数前的检查

只有以下条件一致时才能比较 MG 迭代数或倍率：

- fine system（Schur vs MATPC）一致；
- 外层 Krylov 与 MG 是 additive correction 还是 right preconditioner 一致
  （2026-11-25 起 KUPL Legacy 也是 right preconditioner，与 CUDA 同构）；
- smoother、cycle、terminal solver 一致；
- coarse space、block、null-vector 数和容差一致；
- 计时边界和冷/热启动一致。

不同路径的“iteration”不是同一工作量单位。

### 4.5 当前 QUDA/PyQUDA 默认快照

以下默认值只绑定仓库当前 `QUDA 1.1.0-sm70` 与 `PyQUDA 0.10.54`；升级安装树或
修改 `QudaMultigridParam` 构造后必须重审，不能当作跨版本常量：

- setup 使用 CGNR，`setup_tol=1e-6`、`setup_maxiter=1000`、refresh 100、
  `n_vec_batch=1`、`num_setup_iter=1`、aggregate transfer；
- 默认 `nvec=24`，coarse spin 2，coarse color 48，transition block `2^4`，
  terminal block `4^4`；
- 外层 GCR(8)；每层 CA-GCR smoother，`nu_pre=0`、`nu_post=8`、
  `smoother_tol=0.25`；
- 非终端 coarse solver 为 GCR wrapper，terminal 为 CA-GCR，
  `coarse_solver_maxiter=16`、`coarse_solver_tol=0.25`；
- `reliable_delta=1e-5`，`tol_restart=5000*tol`，simple 驱动强制
  `QUDA_KAPPA_NORMALIZATION` 和 `use_init_guess=NO`。

来源：`docs/qcu_quda_multigrid_algorithms.md`、`docs/qcu_quda_multigrid_subalgorithms.md`。

2026-10-22 弃用审计固定于 `9e678901` 且未包含当时并发重构。当前树中的
TileLang no-op 仍可直接复核；旧 QUDA 风格别名、历史 harness 和占位目录则在每次
删除或改名任务中重新检查当前导出。若兼容别名仍然公开，应先给 deprecation
notice 和迁移周期，不能把历史审计表当成永久删除指令。

### 4.6 六实现统一架构方向

Torch/CUDA/KUPL 各有 Legacy/Strict，共六条路径。当前架构建议不是删掉后端差异，
而是把公共控制面、物理语义和结果协议放在 `pyqcu.api`，三套后端继续拥有数据面、
kernel、halo、stream/OpenMP/MPI 和 workspace 特化。Strict 作为通用语义骨架，
Legacy 作为显式 compact/cache 特化；公共 `SolveResult` 必须记录实际 Krylov、
correction、cycle 次数和 `residual_scope`，禁止把 MATPC/Schur/full residual
互相冒充。P0 的数据模型、配置、能力和 Protocol 已落地到 `pyqcu.api`；
`create_backend()`、完整后端工厂和逐后端原生结果对象仍未实现。当前
`pyqcu.solver.multigrid.Multigrid` 是兼容选择器。来源：
[`docs/qcu_unified_backend_strategy_20261023.md`](../../../docs/qcu_unified_backend_strategy_20261023.md)。

### 4.7 统一 API P0 契约

`pyqcu.api` 是后端无关控制面，不包含 kernel 或第四套算法：

- `LatticeGeometry` 区分 full/parity view，parity view 要求局部 T 为偶数；
- `SolveResult` 统一状态、计数和 `ResidualScope`，未知字段必须保持 `None`；
- `BackendCapabilities.require()` fail-closed，不根据名称或配置推断未声明能力；
- `AssetManifest.identity` 对 canonical JSON 做 SHA256，metadata 顺序不影响摘要；
- Protocol 约束语义，不允许 CUDA/KUPL 生产热循环逐迭代穿过 Python；
- `Multigrid.solve()` 保持原返回，`solve_result()` 只映射后端已暴露字段；
- `create_backend()` 与完整后端工厂尚未实现，不得写成现行入口。

来源：`docs/api_contract.md`、`pyqcu/api/AGENTS.md`。

## 5. 性能与证据解释

`docs/three_way_benchmark_20261022.md` 是时点证据，不是永久性能承诺。摘要中的
`24³×64`、c64、V100 同窗主结果：

| 路径 | solve 中位 | 迭代 | 真残差 |
|---|---:|---:|---:|
| CUDA QCU standalone BiCGStab | 0.147801 s | 18 | 6.709e-7 |
| QUDA Clover BiCGStab | 0.156680 s | 19 | 4.207e-7 |
| KUPL `restart=0`，8 ranks × 2 threads | 7.532 s | 19 | 4.011e-7 |

来源：`docs/three_way_benchmark_20261022.md:5-120`。

必须保留的口径：

- CUDA/QUDA 是单 V100 solver-only；KUPL 是 18 核 Xeon CPU、不同硬件类别。
- `24³×64` 适合同窗比较；小体积受 QUDA 26–43 ms 固定开销影响，不能外推 kernel
  吞吐。
- 共享机窗口漂移可使同一 CUDA solve 从约 `0.12 s` 变到 `0.15 s`；不混合窗口。
- 子体积是真实 LIME 的非周期裁剪，只能作尺寸/并行研究。
- 当前证据没有生产多卡 CUDA 扩展；`MultiGpuMultigrid` 数据不得混入。
- 同一 V100/L24 窗口内，`sm_60+PTX` 为 `0.146966 s`、原生 `sm_70` 为
  `0.147531 s`，差异 `0.38%`，小于样本散布；不要宣称原生 SASS 有可测计算收益。
  架构选择的价值是消除 PTX JIT、固定 SASS 和保证设备兼容。
- KUPL LTO 的单点 A/B 为 `7.556 -> 7.196 s`（`4.8%`），解逐位一致、CTest
  `29/29`；该结果只覆盖 `24^3x64`、8 ranks × 2 threads，且 LTO 不是默认库。
- Legacy/Strict status 报告是对指定 JSON/stdout 目录的静态审计；其中“KUPL 无
  记录”只限该目录，跨工作区性能判断以后续同窗三方记录为准。
- KUPL `restart=5/10/20` 在当前 E12 组态上为负收益，但“2.8–3.0x”混用了不同
  窗口；同窗 `restart=0` 为 `7.842 s` 对 coarse 约 `15.6 s`，只能保守写成约
  `2.0x`，且主要是 47 对 19 次迭代的差异。
- P100 16 GiB 的大格 c64 六单元曾因 `15.9/16.0 GiB` 门限和 `570 s` staging
  超时被替换；单 P100 `16^3x32` 峰值 `16045/16384 MiB`，双卡 `16^3x48`
  `1800 s` 超时。这些只是容量证据，不是正式性能结论。
- Legacy CUDA MG 历史收益随尺寸非单调：小格点可超过 `2x`，大格大量路径低于
  `1x`；当前 L24 E12 实际 fine-only。旧小格倍率不得外推。
- 当前 33-tensor 精确 shape 下 E24 cache 约 `5.22 GB`、E48 约 `18.86 GB`，
  E12 local-stencil setup 峰值约 `29.75 GB`；32 GiB V100 扩 E 前必须先降低
  coarse/setup 内存。
- 工作区 benchmark 数字不足以单独承担长期复现证据。归档前必须固定并保存输入、
  RHS、库、配置和 cache identity；`data/` 中 gitignored 的原始 JSON 需随 tag
  归档，否则后续只剩摘要而无法复核。

来源：`docs/three_way_benchmark_20261022.md:41-75,103-120,281-385,386-412,536-555`。

当前工作区还表明：CUDA E12 单 null-vector 粗空间未在真实 LIME 上产生 V-cycle 净收益，
fine-only `n_vcycles=0` 是现点时点选择；KUPL 同一组态上 `restart=0` 优于 coarse
correction。该结论状态为 `userinterlude`，不能脱离当前 cache/算法条件外推。来源：
`docs/progress_until_20261022_worktree.md:20-33,90-164,192-210`。

### 5.1 Legacy/Strict 运行时显存

同一输入、c64、两级、`nvec=12` 的设备级 A/B 中，Legacy-MG 的实际
fine-only solve 峰值低于 Strict-MG：

| 格点 | Legacy | Strict | Strict / Legacy |
|---|---:|---:|---:|
| `8x8x8x16` | 0.596 GiB | 0.789 GiB | 1.3246 |
| `12x12x12x24` | 1.533 GiB | 2.326 GiB | 1.5172 |
| `16x16x16x32` | 4.113 GiB | 6.715 GiB | 1.6325 |

必须保留两个边界：Legacy 记录均为 `n_vcycles=0`，并未执行 coarse V-cycle；
`24x24x24x64` 没有 Strict solve JSON。Strict 峰值还包含 hierarchy setup 与首次
fused FGMRES workspace，不能把该表解释成单一常驻集大小。来源：
[`docs/legacy_vs_strict_mg_memory_20261023.md`](../../../docs/legacy_vs_strict_mg_memory_20261023.md)。

复现入口：

```bash
python pyqcu/testing/simple/prepare_case.py --lat 24 24 24 64 \
  --out-dir data/production_L24
python pyqcu/testing/simple/solve_case.py --backend cuda \
  --lat 24 24 24 64 --device cuda:2 --out-dir data/production_L24
python pyqcu/testing/simple/compare_three_way.py \
  --lat 24 24 24 64 --device cuda:2 --kupl-ranks 4 --kupl-threads 4
```

来源：`docs/three_way_benchmark_20261022.md:413-491`。

### 5.2 24x24x24x64 MG cache 尺寸

真实 L24、c64、两级、`block=2x2x2x2`、`nvec=12` 下，Legacy cache 使用
`E_L=12`、compact odd 粗格点与 33-tensor；Strict cache 使用
`E_S=2*nvec=24`、full-coarse `V/Yhat/(X,X^-1)`。逻辑 payload 分别为
`1,560,674,304 B` 与 `4,586,471,424 B`。Legacy 实际 HDF5 文件为
`1,560,678,400 B`；该大格尚无实测 Strict cache 文件。

QUDA 没有对应的持久粗算子 cache，仅在配置允许时加载 canonical null vectors。
nvec12 的 null-vector 逻辑大小为 `1,019,215,872 B`；历史 L24 生产 MG 的 nvec24
记录为 `2,038,431,744 B`，但该粗空间与 Legacy `E_L=12` 不等价。文件大小、HDF5
dataset payload 与运行期驻留资产必须分开报告。来源：
[`docs/mg_cache_sizes_24x24x24x64_20261023.md`](../../../docs/mg_cache_sizes_24x24x24x64_20261023.md)。

## 6. Profiler

```bash
cd pyqcu/testing/profiler
mpirun -np 1 python -u conftest.py
```

将生成的 `trace_*.json` 载入 Perfetto。profiler 仍遵守一进程一 rank 一设备；
多设备 profile 只有显式测试目的才使用测试专用驱动。来源：`docs/profiler.md:1-15`、
`docs/cuda_execution_topology.md:42-103`。

历史性能汇总 `docs/profiler_solver_performance_history.md` 适合查记录 ID、失败/撤回项和证据路径，
不适合把不同标签、计时边界、算法和硬件的绝对值重新汇总成加速比。其明确要求先看
计时边界、算法、组态/精度、硬件/窗口。来源：
`docs/profiler_solver_performance_history.md:5-79,697-732`。

## 7. 文档生命周期

- 正式独立文档写 `docs/**`；当前任务日志和未归档阶段报告写 `logs/**`。
- 阶段报告先提交并打 tag；后续清理提交再删除工作区副本，历史通过 tag 读取。
- 数据/构建实体写 `data/**`；非正式测试和可维护脚本写 `pyqcu/testing/**`，随包发行的
  正式快速测试端口写 `pyqcu/test/**`，不得互相搬移。
- 面向用户的发布站点是 `docs/en`、`docs/zh` 两套 Read the Docs 源；配置布局、构建门
  （双站 `-W`、围栏块一致、`docs_examples` 断言）与版本同步点见
  [`readthedocs-release.md`](readthedocs-release.md)，不要把站点命令写进本文件重复维护。
- 技能新增内容前先判断它是否只是 `docs/**` 的完整副本；若是，改为来源映射。

来源：`docs/ORGANIZATION.md:7-53`、`docs/AGENTS.md:8-80`。

## 8. 全部正式文档的结论覆盖索引

本表是 `docs/**` 覆盖检查的可执行摘要。详细公式、长表和历史数字回到对应文档；
同一技术规则若已在域技能展开，本表只保留选路与验收要点。带日期的耗时和倍率是
时点证据，不得因出现在索引中而升级为永久承诺。

| 文档 | 有参考价值的稳定结论 | 落点 |
|---|---|---|
| `docs/AGENTS.md` | `docs/**` 是正式文档规范源；新增/迁移文档必须同步索引，tag 前报告只在工作区暂存。 | `pyqcu-docs`, `pyqcu-form` |
| `docs/ORGANIZATION.md` | 文档、日志、数据、测试各只有一个规范目录；测试按发行属性二分（正式 `pyqcu/test`、非正式 `pyqcu/testing`）；tag 报告先提交打标，再在后续提交清理工作区副本。 | `pyqcu-form` |
| `docs/dims.md` | `s/c/d/p/x/y/z/t` 轴语义固定，时空维永远是最后四轴；gauge/fermion/Clover 使用 canonical 顺序。 | `pyqcu-tools`, `pyqcu-lattice`, `pyqcu-dslash` |
| `docs/env.md` | Python ≥ 3.9（`requires-python`；实测 3.11/3.12），环境入口为 `env.sh`；当前仓库优先进入 `PYTHONPATH`，并导出 `PYQCU_ROOT`、`PYQCU_CUDA_LIB`、`PYQCU_DCU_LIB`、`PYQCU_KUPL_LIB` 与保守 KUPL 默认值。 | `pyqcu-tools`, `pyqcu-testing` |
| `docs/install.md` | CUDA/DCU/KUPL 通过 `install.sh` 显式选路；KUPL 独立 CMake/CTest；QUDA/PyQUDA 必须匹配当前架构与 ABI。 | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-testing-dcu`, `pyqcu-testing-pyquda` |
| `docs/dcu_build_backend.md` | DCU 构建使用 `install.sh dcu`、`CMakeLists-dcu.txt` 和显式 DTK compiler；运行层仍是 `backend="cuda"`，实际数值 smoke 必须在 ROCm DCU 上重跑。 | `pyqcu-cuda`, `pyqcu-testing-dcu` |
| `docs/kupl_only_deployment.md` | 纯 KUPL 使用 `install.sh kupl`/`PYQCU_BUILD_BACKEND=kupl`，不要求 CUDA/Cython 扩展；`kupl_env.py` 生成 MPI-free 环境报告；真实 MG 必须 `levels=2,restart>0` 且有 verified cache，生产 BiStabCG 使用 `levels=1,restart=0`，两类 `solve_case.py` 外层不得再嵌套 `mpirun`。 | `pyqcu-kupl`, `pyqcu-testing-cpu`, `pyqcu-benchmark`, `pyqcu-tools` |
| `docs/examples.md` | 顶层 `examples/` 已删除，现行测试/示例入口统一为 `pyqcu/testing/**`；conftest 是手动选择入口。 | `pyqcu-testing` |
| `docs/kupl_kunpeng_guide.md` | KUPL 保底为通用 C++17/MPI/OpenMP；鲲鹏优先由调度器/HMPI 在 Python 分配前绑定，库内 NUMA/片上内存策略是回退；HBM 只在唯一 memory-only NUMA offset 下用 `bind+require`，并以实际页分布证明；性能证据必须记录 cpuset、策略和独立真残差。 | `pyqcu-kupl`, `pyqcu-testing-cpu`, `pyqcu-benchmark` |
| `docs/kupl_kunpeng_progress_20261110.md` | 时点证据：计算节点 `cn10579` 实测 16 CPU NUMA + 16 片上 NUMA（编号 `+16`，cpuset 上界 577，域步长 38）；登录节点 `Kunpeng-920` 实测 4 NUMA、无 SVE、无片上内存域；计算节点历史最低可信求解 `0.4346 s / 16 it / PASS`（32×12、`grid=1 1 1 32`；已被 `0.154883 s` 取代），利用率仅约 2.8–3.4% HBM、0.4–0.5% FP32 SVE，瓶颈为 scalar boundary + MPI wait；true-MG 仅登录节点有正向信号，计算节点正式 A/B 仍 BLOCKED；`set_mempolicy` 的 `maxnode` 必须按 64 位字对齐（`words*bits`），否则 HBM 静默失效。未打 tag。 | `pyqcu-benchmark`, `pyqcu-kupl`, `pyqcu-testing-cpu` |
| `docs/kupl_kunpeng_hpc_config_20261112.md` | 2026-11-12 鲲鹏 HBM 节点时点证据：`cn19699` 上 32r×12t `0.8410 s` 为同节点最优，32r×18t `1.5979 s`、16r×8t `1.1442 s`、8r×16t `2.0595 s`；`cn19698` 上 16r×8t `1.0946 s`、4r×8t `4.7462 s`；全部 16 it、真残差 ≈`3.541e-6`、PASS。95 s 逐用例超时过短（16 秩端到端 108–117 s、32 秩约 233 s），用 400–600 s；`levels=1,restart=0` 是 parity-Schur BiCGStab 不是 MG；同配方复现 `y76r32t12` 为 `0.5193 s`：相对 x_case_dbg `0.8410 s` 为 1.62× 标志开销，相对历史 `cn10579` `0.4346 s` 为 1.20× 节点差异；不得只用 `0.8410` 跨节点比较。未打 tag。 | `pyqcu-benchmark`, `pyqcu-kupl` |
| `docs/kupl_opt_handover_20261112.md` | KUPL 优化接手：先读本文再继续。补丁 md5/备份与 5 文件指纹；全部门控默认关闭；16 秩 `preferred` 策略 A/B（`0.6814 s / 12 it / PASS`）；非独占 + HBM 硬绑会 SIGKILL（`preferred` 或独占可避免）；Wilson 容差保持 `0.1*atol`；32 task 需整节点。 | `pyqcu-kupl`, `pyqcu-benchmark` |

| `docs/kupl_l24_perf_20261113.md` | 2026-11-13 单 Kunpeng 节点 KUPL L24 时点证据：32r×12t PASSIVE 0.281166 s、ACTIVE 0.207077 s、32r×16t 0.188526 s、32r×18t 0.183044 s；共享 halo 8 样本中位 `0.154883 s`（当前最优，dev141），全部 12 it 与独立 FULL 真残差 PASS；cn19650 同节点 PASSIVE→ACTIVE 0.319600→0.249223 s（1.28×，reduce 1.02→0.45 ms/次）；分项 dslash 7.96 GB/s·rank（集群 254.56 GB/s）、clover 40.24 GB/s·rank（缓存复用，不得当峰值）、STREAM triad 18.3–20.1 GB/s·rank（聚合约 600 GB/s）；`KUPL_PROFILE_OPT` 仅诊断；MG 全局 cache 多 rank 导出未实现、1-rank L24 构建 25 min 未产出。未打 tag。 | `pyqcu-benchmark`, `pyqcu-kupl` || `docs/kupl_kunpeng_figures_20261110.tex` | 同一批鲲鹏数据的 9 页图表集；作图硬规则：(i) log 轴柱标签必须 `point meta=explicit symbolic` + `meta` 列，否则打印 log10；(ii) 误差条只可表示 min–max 半幅并写明 n；(iii) 计算节点与登录节点不得跨类比较；(iv) 几何不可比性必须给出弱扩展外推基准；(v) `logs/kupl_hbm_opt_20261106.md` 与 `data/kupl_roofline_20261106.json` 均被 `.gitignore` 忽略，B 级证据只在工作区。 | `pyqcu-benchmark`, `pyqcu-kupl`, `pyqcu-docs` |
| `docs/qcu_l24_solver_timing_20261111.md` | L24 无单一耗时：需同时给后端/硬件/精度/路径/ranks×threads/grid/计时边界。最强可信单值曾为鲲鹏计算节点 `0.4346 s`（32×12，BiCGStab，独立残差 PASS，n=1），该值已被 2026-11-13 的 `0.154883 s`（32r×18t、共享 halo、n=8、dev141）取代，只作历史基线；计算节点 true-MG 仍 BLOCKED；`24³×64` 是 smoke 格点，不得进正式大格加速比。 | `pyqcu-benchmark`, `pyqcu-kupl` |
| `docs/qcu_l24_environment_bandwidth_20261111.md` | 只有 `cn10579` 有带宽实测；引用 y76 利用率的分母必须说明用 16×t24（384 线程乐观上限）还是 576 线程实测；利用率区间 2.20%–4.10%；STREAM 单域 t24 1.55 GHz **仅 n=1**；HBM 全节点 8.87×/11.04× DDR 来自 16 域并行而非单域提升。3 处源码抄录把 Add 列当 Triad。 | `pyqcu-benchmark`, `pyqcu-kupl`, `pyqcu-cuda` |
| `docs/profiler.md` | 使用 `torch.profiler` 生成 Chrome trace，再用 Perfetto 分析；继续遵守一进程一 rank 一设备。 | `pyqcu-testing-profiler` |
| `docs/cuda_execution_topology.md` | 生产拓扑固定为一 Python 进程 = 一 MPI rank = 一设备；`MultiGpuMultigrid` 仅测试专用。 | `pyqcu-cuda`, `pyqcu-benchmark` |
| `docs/torch_backend_layout.md` | Torch/CANN 实现统一位于 `pyqcu/torch/**`；顶层旧导入保留兼容门面，`pyqcu.solver.multigrid` 是三后端公共选择器的例外。 | `pyqcu-solver`, `pyqcu-dslash`, `pyqcu-smear`, `pyqcu-tools` |
| `docs/api_contract.md` | P0 公共数据模型、配置、能力、资产 manifest 和 Protocol 已实现；`create_backend()` 与完整后端工厂未实现。 | `pyqcu-api`, `pyqcu-solver` |
| `docs/qcu_unified_backend_strategy_20261023.md` | 六实现共享控制面和数学契约，但保留后端数据面；P0 API 已落地，完整 backend factory 仍属设计提案。 | `pyqcu-api`, `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` |
| `docs/multigrid_setup_cpp_migration.md` | Legacy near-null-vector、局部正交化和 33-tensor stencil 已由 CUDA/KUPL C++ 拥有并接入 MPI builder；Python 仍负责 HDF5 MPI-IO、manifest 与认证，cache 发布和 setup/solve 计时分栏。 | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` |
| `docs/qcu_quda_multigrid_algorithms.md` | QCU legacy 默认是 Schur BiCGStab + 周期 additive correction，不是 QUDA GCR+CA-GCR；自适应门为 30/12/15%，单 rank 真 Schur refresh 条件为 48 步。 | `pyqcu-solver`, `pyqcu-cpp-qcu` |
| `docs/qcu_quda_multigrid_subalgorithms.md` | QCU 使用 inverse iteration、local QR、33-tensor Galerkin、guarded coarse BiCGStab；QUDA 当前使用 CGNR setup、aggregate transfer、CA-GCR smoother、GCR(8) 与 recursive cycle。 | `pyqcu-solver` |
| `docs/qcu_quda_multigrid_coarse_operator.md` | Legacy 保存 compact odd `P†SP` 33-tensor；Strict/QUDA 保存 full-coarse `X/Y/Yhat`。粗层量是有效 Galerkin 算符，不是物理 gauge/clover。 | `pyqcu-solver`, `pyqcu-tools` |
| `docs/mg_cache_sizes_24x24x24x64_20261023.md` | L24 c64 两级 nvec12 的 Legacy 与 Strict 逻辑 payload 分别为 `1,560,674,304 B`、`4,586,471,424 B`；Legacy 文件为 `1,560,678,400 B`。QUDA 无对应持久粗算子 cache，nvec12 null-vector 为 `1,019,215,872 B`。 | `pyqcu-solver`, `pyqcu-benchmark`, `pyqcu-cuda` |
| `docs/progress_kupl_cuda_mg_20261021.md` | `dev99..1640349d` 时点证据：KUPL 6×6 Clover 与 512-site coarse tile、CUDA `run_reference`、完整 33-tensor cache 已落地；仍有双 rank/CUDA-aware MPI 与 QUDA MG 缺口。 | `pyqcu-kupl`, `pyqcu-cuda` |
| `docs/progress_until_20261022_worktree.md` | `userinterlude` 证据：CUDA E12 粗空间不足，生产选择 fine-only；W=8 经边界验证；若干双流/Graph/Allreduce/SIMD 候选已撤销。 | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-benchmark` |
| `docs/three_way_benchmark_20261022.md` | V100 L24 c64 同窗主表中 CUDA BiCGStab `0.147801 s`、QUDA `0.156680 s`；CUDA fine-only MG 不应替代 BiCGStab；KUPL 最优为 `restart=0`。跨窗口和 CPU/GPU 绝对值不可混算。 | `pyqcu-benchmark`, `pyqcu-kupl`, `pyqcu-cuda` |
| `docs/kunshan_pyquda_pyqucu_benchmark.md` | 昆山超算 PyQCU 与 PyQUDA/QUDA 的同输入生产对照：PyQUDA venv（py3.9，无 torch/h5py）与 PyQCU venv（py3.8，DTK torch）必须隔离；QUDA c128 MG 只能走混合精度；PyQCU 侧 `solve_case.py` 与 QUDA 侧 `benchmark_quda_lime_mpi.py` 读同一 LIME/源，按独立真残差和 steady median 判 PASS。时点证据，数字回到文档/作业日志。 |
| `docs/kunshan_pyquda_pyqucu_measurements-xlsx.md` | 昆山对照全量实测数据工作簿（真实 Excel `docs/kunshan_pyquda_pyqucu_measurements.xlsx`，28 工作表：00_README + 27 数据表，含 648 列逐列表头批注/说明注释行/冻结/筛选/状态着色；同源 Markdown 镜像 `-xlsx.md`；由 `refer/huzc/make_measurements_workbook.py` + `workbook_xlsx.py` 从 JSON/TSV 生成，无手填耗时/残差）：严格门只看独立真残差 `<=1.05*tol`（报告 `residual_acceptance` 的 dtype-floor 放宽值不是门槛）；解向量级验收要求 canonical 解 relative_l2 ≤1e-4(c64)/1e-6(c128)，当前生产入口同 spin 基，**不要**加历史 `--spin-transform V`（raw 实测 c64 2.60e-6/c128 2.69e-8；V 反变 0.712）；setup 表 `fine_odd`/`coarse` 是重叠 patch 几何而非 rank local；L48 grid214 c128 MG 无 fine64；stout 1×0.125 近奇异，FAIL 档原样保留。时点证据。 | `pyqcu-env-kunshan`, `pyqcu-benchmark`, `pyqcu-testing-quda`, `pyqcu-multigrid` |
| `docs/qcu_six_way_benchmark_20261023.md` | 真实 `8^3×16` LIME 前缀上六版本均完成；CUDA Strict 与 QUDA aligned MG 为 `0.021693 s` 对 `0.144755 s`，Torch Strict 为 `1.670798 s`。CUDA Legacy 初始 deflation 实际执行但比 fine-only 慢；KUPL Legacy correction 7/7 被拒绝。QUDA 未加载同一 QIO null basis，CPU/GPU 不得混算。 | `pyqcu-benchmark`, `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` |
| `docs/qcu_mg_benchmark_decisions_20261023.md` | 大格 Strict setup 超过阶段预算时只记 `strict_initialization_time_unacceptable` 和未完成下界；这是项目 benchmark skip，不是数值 FAIL，也不外推到显式小格 Strict 正确性检查。 | `pyqcu-benchmark`, `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` |
| `docs/qcu_mg_refactor_validation_20261023.md` | 16⁴ 六项矩阵全部通过；Strict 三实现均 23 次，Legacy 为 79/87/73 次且解差 `<1e-5`。L24 单/多 rank 2/3/4 层均通过 full residual；3/4 层无迭代收益。Legacy 默认仍为 2 层，大格 Strict benchmark 继续 skip。 | `pyqcu-benchmark`, `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-api` |
| `docs/qcu_mg_unified_interfaces_and_reuse_20261029.md` | 统一 `Solver`/`Multigrid`/`MultigridCache`；Legacy odd-Schur 33-tensor 与 Strict v2 runtime cache 可直接跨 CUDA/Torch/KUPL 复用；L24 只作 smoke，L32 起为正式大格；MG 与 native BiCGStab 分栏对照。当前未打 tag。 | `pyqcu-benchmark`, `pyqcu-api`, `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-report` |
| `docs/qcu_mg_mpi_cache_builder_20261029.md` | Legacy-MG cache 必须由 native MPI 全 rank 构建；四个 tensor 均经 HDF5 MPI-IO 写 owned slab；CUDA/KUPL serial patch 使用 private singleton communicator；`lonv` coarse/time 轴分别为 `(2,4,6,8)` 和 `2*mg_grid[t]`；L8 GPU+KUPL 门已过，L48 root 汇总 OOM 已由全 MPI-IO 路径修正。Torch 只用 `8x8x8x16` CPU 正确性。当前未打 tag。 | `pyqcu-benchmark`, `pyqcu-kupl`, `pyqcu-cuda`, `pyqcu-solver` |
| `docs/qcu_mg_performance_ledger_20261029.md` | 用户要求的实时性能账本；完整记录 L32 BiCG、L32 Legacy-MG、Strict smoke、CUDA A/B、QUDA 构建和 Slurm 审计。失败或取消作业不产生性能数据；未打 tag。 | `pyqcu-benchmark`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-solver`, `pyqcu-report` |
| `docs/qcu_quda_solver_dcu_20261029.md` | DCU 总报告只把 L24 CUDA QCU Legacy-MG 作为正式性能证据；L32 因认证 cache 未发布保持 `BLOCKED-CACHE`，QUDA 因 HIP runtime 保持 `BLOCKED-RUNTIME`，L48 为用户暂停，历史结果不得回填。 | `pyqcu-benchmark`, `pyqcu-cuda`, `pyqcu-testing-dcu`, `pyqcu-testing-pyquda` |
| `docs/qcu_quda_solver_dcu_l24_20261029.md` | L24 CUDA QCU Legacy-MG 在 1/2/4 rank 均为 20 iterations、`n_vcycles=1`、8 coarse iterations，正式 median 为 `0.301689520/0.461907550/1.024669448 s`；只有 native full residual，且短 solve 扩展差不外推大格。 | `pyqcu-benchmark`, `pyqcu-testing-dcu` |
| `docs/qcu_quda_solver_dcu_l32_20261029.md` | L32 的 4/16/32-rank cache 恢复均未通过认证，失败边界包括 timeout、`batch_size>64` native 参数拒绝和共享 HDF5 切片 I/O 的 `D` 状态；没有可发布 MG/BiCG 性能。 | `pyqcu-benchmark`, `pyqcu-testing-dcu`, `pyqcu-solver` |
| `docs/qcu_quda_solver_dcu_l48_20261029.md` | L48 当前为 `BLOCKED-BY-USER`；按 `legacy_mg_cache_shapes()`，Legacy cache 四个 complex64 tensor 的逻辑 payload 合计 `18,728,091,648 B`，不是旧版错误表中的 `812.2 MB`。 | `pyqcu-benchmark`, `pyqcu-testing-dcu`, `pyqcu-solver` |
| `docs/legacy_vs_strict_mg_status_20261022.md` | Legacy build/solve 4/4 PASS，但 solve 均 `n_vcycles=0`；Strict 3/4 PASS，24³×64 缺失；KUPL 无对应记录，不能计算跨后端 MG 倍率。 | `pyqcu-benchmark`, `pyqcu-solver` |
| `docs/legacy_vs_strict_mg_memory_20261023.md` | 同输入 c64 两级 `nvec=12` 中 Legacy 峰值更低；Strict 高 32.46%–63.25%。Legacy 未执行 coarse V-cycle，24³×64 Strict 缺失。 | `pyqcu-benchmark`, `pyqcu-solver`, `pyqcu-cuda` |
| `docs/multigrid_legacy_strict_comparison_20261022.md` | 统一公开名称为 `Multigrid` / `LegacyMultigrid` / `StrictMultigrid`；Torch/CUDA/KUPL 共用 setup/solve/close，但内部算法、槽序和生命周期不可互换。 | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` |
| `docs/multigrid_deprecation_audit_20261022.md` | 稳定基线审计中 TileLang `conftest.py` 是 no-op 假阳性；历史 CUDA harness 是删除候选；占位后端目录不是死代码；源码重构后必须重审。 | `pyqcu-testing-tilelang`, `pyqcu-solver`, `pyqcu-form` |
| `docs/profiler_solver_performance_history.md` | 409 条历史记录只能按求解器、输入、精度、硬件、窗口和计时边界解释；`4.3817x` 已撤回，不得恢复为正式结果。 | `pyqcu-benchmark`, `pyqcu-testing-profiler` |
| `docs/form_pyqcu_20261020.md` | 记录 form 托管块、历史例外和标签交付门的演进；当前操作规则以根 `AGENTS.md` 和 `pyqcu-form` 为准。 | `pyqcu-form` |
| `docs/form_pyqcu_20261022.md` | 记录 tag 名路径整改、索引补齐与恢复方法；历史路径只用于追溯，不作为现行命名模板。 | `pyqcu-form` |
| `docs/kupl_kunpeng_node_survey_20261114.md` | 18 个鲲鹏计算节点：592 CPU、16 CPU NUMA + 16 内存 NUMA、565 GiB、运行 1.55 GHz / 上限 2.0 GHz / `userspace`；跨节点同配置差可达 1.45×（单样本），比较必须锁同一 `node` 并记录 `freq_khz`/`freq_max_khz`/`governor`。 | `pyqcu-benchmark`, `pyqcu-kupl` |
| `docs/kupl_mpi_scaling_20261114.md` | 多 rank/多线程扩展性看 halo/计算比与带宽 roofline；`TH_max` 与静默超订阅、t 方向 32 rank 几何上限、`half_sites<65536` 关 block SIMD 都是断崖候选；LScal cache 一次性 493.638 s、32 rank 复用 `restart=1` 0.135579 s 属 fine-BiCGStab 回退，不是 MG。 | `pyqcu-kupl`, `pyqcu-benchmark` |
| `docs/kupl_vs_cuda_algorithms_20261114.md` | 鲲鹏是"高带宽、低单核算力、高同步延迟"，因此 site-lane、gamma 预投影、shm halo、双容差真残差都是有意选择；不得照搬 CUDA 的 thread-per-site、阻塞 MPI halo 或随机冷启动口径。 | `pyqcu-kupl`, `pyqcu-cuda`, `pyqcu-docs` |
| `docs/kupl_kunpeng_matrix_20261115.md` | 矩阵可枚举（7,680 行 / 5,760 去重）但远未跑完；42 行快照 31 PASS/6 FAIL、全 n=1；L24 c64 2×2 受控格 t-finest+shm 0.2405 s、balanced 0.3497 s（grid 1.41×，机制是带宽局部性）；L32 0 PASS 是输入坏不是算法；`wall`/`builder`/`build_mg_cache`/`elapsed` 四段不可混算。 | `pyqcu-kupl`, `pyqcu-benchmark` |
| `docs/kupl_hdf5_source_gauge_rootcause_20261115.md` | `bad object header version number` 出现在 source 读取，不是 gauge、不是 MPI、不是 dtype；"全尺寸"不能证明写完，复用必须 open 校验；写侧 `temp+fsync+rename`+shape/dtype 回读、读侧 `h5_readable`+结构化 `failure_reason`；坏文件改名保留，补跑用新 `run_id`。 | `pyqcu-testing-data`, `pyqcu-kupl`, `pyqcu-tools` |
| `docs/kupl_performance_20261115.md` | 跨版本对照只在同口径下成立：`atol`/`strict-acceptance`、源、grid/shm、节点、cache 任一项不同即不可相除；c128 无鲲鹏 c128 墙钟时不得用 x86 历史值补齐；单样本差 <5% 不判快慢。 | `pyqcu-benchmark`, `pyqcu-kupl` |
| `docs/kupl_matrix_scope_20261115.md` | MPI h5py 只做接口检查（`h5py 3.7.0`/`HDF5 1.10.6`、`get_config().mpi=False`、无 `mpio`、无一行 `hdf5_mpio_read=true`、不重编译/安装、ranked cache 不列入计划）；thread 9/seed24/random gauge/random 源/point 源/r50 六轴放弃；`source_..._c64.h5` 是 random seed42、`ones`/`ones_v2` 同为 `9cdcfc82…f55a`；6 条 L32 FAIL 属首次有效运行；cache 只重签不重跑；`djob -c`/`dsub -c` 不可用。 | `pyqcu-kupl`, `pyqcu-benchmark`, `pyqcu-testing-data` |
| `docs/kupl_l24_c64_mg2_shm1_boundary_20261115.md` | MG2+shm1 的单个 `shared halo handshake timeout: publish`（`b3267714a641ea60`）**不是稳定失败**：同 config 复测 2/2 PASS、真残差与 shm0 逐位相同 → 1 FAIL / 2 PASS；不写 `known_skips.json`（只留 candidate，默认 disabled），不得整体禁 `balanced+mg2+shm1`、不得静默回退 shm0；`--resume` 判重读 `rows/<run_id>.json` 而非 CSV，重测必须换 outdir。 | `pyqcu-kupl`, `pyqcu-benchmark`, `pyqcu-testing-qcu` |
| `docs/pyqcu_test_l48_remote.md` | `pyqcu.test` 的 L48 状态以 §0 与 §0.1 为准：`login02` 访问、0.1.15 非 git 快照 + 0.1.17 Python 覆盖、`--check` 18/18、HMPI 单 rank、L48 转换 41 s 已验证；§0.1 首批结果：c64 BiCGStab 32 rank 独占节点 `1.6646 s`/11 it/`7.126e-5`（`2152757`）、16 rank 共享节点 `183.0 s` 属病态不作基线、c64 Legacy-MG 16 rank wall `110.35 s`+builder `1741.88 s`/cache `1.276 GiB`；c128 `2153005` 与两节点 `2153008` PENDING、32r dslash/clover UNVERIFIED、CG 组退役、Strict-MG 排除；cache 只认同 identity（只有 16 rank cache，32r 不重建）、CSV/Excel parity 仍在验证。设计仍是 P 级、未实现；并发未提交实现不算修复。 | `pyqcu-testing`, `pyqcu-kupl`, `pyqcu-benchmark` |
| `docs/pyqcu_test_l48_two_node_matrix.md` | L48 两节点 tier-1 矩阵只有定义：5 个正式 case 全部 `UNVERIFIED`，`2x2x2x4`/32 ranks/2 nodes；CG 退役、Strict-MG 排除；`launch_plan()` 只返回数据结构，不启动进程。 | `pyqcu-testing`, `pyqcu-kupl`, `pyqcu-testing-data` |
| `docs/pyqcu_test_audit_risk_20261117.md` | `pyqcu.test`/L48 的 P0/P1 **全部未修复**：无文件驱动原生 solve、无 `driver.run_row`、无跨节点 launcher、CUDA rank-grid 仅 SKIP、MPI abort/死锁与 `_SET_INDEX_` 游标风险、KUPL 驱动无 L48、`submit_kunpeng_all.sh` 写死 `-nn 1`/`mem=8G`、CSV/Excel parity 未验证。不得据此声称 L48 solve 或两节点 PASS。 | `pyqcu-testing`, `pyqcu-kupl`, `pyqcu-testing-data`, `pyqcu-benchmark` |
| `docs/kupl_remote_l48_experience_20261117.md` | L48 远端的判定纪律：0.1.17 覆盖树 18/18 ≠ 本机 20/20（17:55；17:47 为 19/19）≠ `--quick` 19 case；PEP 646 `source[*tuple]` 要结构性扫描；文件名不是 dtype；384 B hyperslab/3.56× 放大与 `dtfs` 33–36 s 停顿；`wall`/`mpirun`/`elapsed` 三分；183 s 是共享病态节点、不作基线；16r “MG” 110.35 s 实际回退 fine BiCGStab；cache 只认同 identity、32r 无 cache 不重建；`2152277` 只是 placement probe，两节点 MPI 需 rankfile/`CCS_DRUN_RANK_FILE`。 | `pyqcu-testing`, `pyqcu-kupl`, `pyqcu-testing-data`, `pyqcu-benchmark` |
| `docs/kupl_l48_mg_cliff_20261123.md` | Legacy-MG 两节点断崖的判定：16r/32r/64r 的 `MG_LEVEL_ITERS` 都是 `level0=18 level1=4 accepted=4 fallback=0`，所以迭代数和 fine fallback 不是原因；先拿 `MG_PROFILE` 的 fine/coarse/restrict/prolong 分项再改代码；当天 4 rank 纯 MPI 探针即挂住（2 rank `PROBE_OK`）说明 fabric 失效时任何 A/B 都无效，不能把失败写成回退。 | `pyqcu-kupl`, `pyqcu-solver`, `pyqcu-benchmark`, `pyqcu-testing` |
| `docs/l64_matrix_cells_20261125-csv.md` | L64x128 矩阵 19 行的 CSV 明细（`-csv.md` 只为绕过渲染，内容是纯 CSV，14 列）：`{c64,c128} x {bistabcg,mg-2} x {16,32,64,128}` 全部 `status=PASS` 且 `residual_verified=true`，残差由独立 torch 全 Wilson-Clover 算符给出。三点不可省：16-rank 的放置只有四个 `*_16dual` 格在作业日志里有 `nnodes 2`，32/64/128 的节点数**未记录**（`launcher.nodes=None`）；MG 行 `iterations_available=False`（MG 不暴露迭代数），不能与 bistabcg 列比速率；`seconds` 只在同一分配内可比（同脚本跨分配 2.1x 摆幅）。`c128 bistabcg @16 单节点` 缺格。 | `pyqcu-testing`, `pyqcu-benchmark`, `pyqcu-solver` |
| `docs/l48_cliff_fixed_20261125-csv.md` | L48 「两节点断崖」修复前/后的 CSV 明细（`-csv.md` 只是文件名，内容是纯 CSV）：16r 未绑定 186.08/196.00 s vs 绑定 2.0628 s，32r 未绑定 102.4651 s vs 绑定 3.0406 s，并列出 `us/site` 2.93 vs 3.13 —— 每站点成本本来就平坦，所以**不存在扩展性突变**，这是启动器漏掉 `KUPL_NUMA_BIND`/`KUPL_MEMORY_NODE`/`KUPL_HUGEPAGE` 的配置缺陷。`seconds` 只在同一分配内可比（同脚本跨分配 2.1x），且不得当作并行扩展曲线。 | `pyqcu-kupl`, `pyqcu-testing`, `pyqcu-benchmark` |
| `docs/pyqcu_test_l48_review.md` | 发布前必须十轮（R1–R10）全 PASS；当前快照 R1/R2/R6/R7/R9 FAIL、R3/R4/R5 部分 PASS、R8 的 docs 计数已修复（PASS）、R10 UNVERIFIED；`0.1.17`/`test37` 已发布不可覆盖，下一版只能是 `0.1.18`/`test38`；`bug45` 是唯一历史 tag-chain `[BLOCK]`，不重写、不声称 tag gate 全绿。 | `pyqcu-testing`, `pyqcu-docs`, `pyqcu-tag` |

## 形式化参考与完成度台账

| 文档 | 要点 |
|---|---|
| `docs/boundary_phase.md` | 四方向 hop sign 的数学定义与槽 100 位掩码；相位接线先读。 |
| `docs/boundary_phase_tier0_design.md` | 边界相位并入正式端口的时点设计（C 级）。 |
| `docs/laplacian_eigen.md` | 3D Laplacian/特征向量的三端实现与生产源口径。 |
| `docs/mrhs.md` | MRHS 块 BiCGStab 的形式化语义与批量 ABI 边界。 |
| `docs/mrhs_shared_setup.md` | 共享 setup 多 RHS：契约、2.04×/1.86× 实测、交叉验证。 |
| `docs/mixed_precision.md` | 两段式与真混合精度：配方、实测 1.17×、验收与边界。 |
| `docs/mrhs_parity.md` | MRHS×奇偶能力矩阵与 fail-closed 契约。 |
| `docs/quda_pyqcu_completion_ledger_20261202.md` | 2026-12-02 完成度台账（C 级）。 |
| `docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md` | QUDA 源码对照（C 级）。 |
| `docs/stout_smear.md` | stout 数学定义、指数化与 `dir_ignore` 语义。 |
| `docs/mg_transition_builder_20261213.md` | levels=3 的 C++ tagged transition builder：CUDA 默认、L8 c128 A/B ≤1.9e-13、L32 探针 5.72 s（376×）、条件门；剩余成本是 null 逆迭代。 |
| `docs/mg_legacy_tune_20261212.md` | S 版 Legacy-MG 全参数 tune（C 级）：grid4/fine64/c64-cache 最佳 set、t-only 2.367 s、跨格子规律；日期化耗时不得升级为永久承诺。 |
| `docs/mg_full_operator_a.md` | 全算符 A 版 MG 研究原型：已打通但仅参考保留、优先级顺延、不立项。 |

| `docs/testing_workflow.md` | 测试全流程（`python -m pyqcu.test` 判据、`pyqcu/testing`、MPI、生产驱动、失败复现与资源纪律）。 |
