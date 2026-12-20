# PyQCU `docs/**` 来源映射

本表覆盖当前 `docs/` 顶层的 77 份 Markdown 文档。`docs/AGENTS.md` 是文件索引；
需要判断“原文应保留在哪里”时先读该文件和 `docs/ORGANIZATION.md`。

## 权威级别

| 级别 | 含义 | 在技能中的使用方式 |
|---|---|---|
| A 规范 | 当前项目约定或操作指南 | 可提炼为硬约束与执行命令 |
| B 技术参考 | 当前实现、算法、布局的系统说明 | 提炼不变量，并保留源码回读入口 |
| P 设计提案 | 面向未来但尚未实现的接口、架构或迁移方案 | 只提炼目标与约束，引用时必须标注“尚未实现” |
| C 时点证据 | 有明确日期、窗口和状态的测试/性能结果 | 连同口径与状态引用，不作永久承诺 |
| D 历史记录 | 已完成的整理或阶段归档 | 仅用于追溯决策与恢复方法 |

每份文档只有一个 `Primary` 技术裁决技能；`Consumers` 只建立最小交叉指针，不复制完整规则。
跨域证据的 Primary 由最终解释权决定，而不是由参与生产的后端数量决定。

## 文件映射

| 文档 | 级别 | Primary | Consumers | 提取内容与边界 |
|---|---|---|---|---|
| [`docs/AGENTS.md`](../../../docs/AGENTS.md) | A | `pyqcu-docs` | `pyqcu-form` | 文件索引、正式文档边界、tag 生命周期；新增/迁移文档时先更新此索引。 |
| [`docs/en/`](../../../docs/en/) / [`docs/zh/`](../../../docs/zh/) | A | `pyqcu-docs` | `pyqcu-form` | Read the Docs 双语源文：用户指南十一页（acknowledgements/overview/quickstart/production/usage/conversion/true_mg/solvers/mixed_precision/install/troubleshooting）+ 开发者指南四页（dev/index、backends、performance、testing）+ `.readthedocs.yaml`/`conf.py`/`index.rst`；`production.md` 与 `true_mg.md` 以 MyST literalinclude 嵌入 `guide/native_mg.py`，完整驱动为 `guide/production.py` 与 `guide/mrhs.py`。从 `pip install pyqcu` 视角撰写，不把仓库内 `pyqcu/testing` 写成用户入口。站点约定、构建门与发布检查单见 `readthedocs-release.md`。 |
| [`docs/ORGANIZATION.md`](../../../docs/ORGANIZATION.md) | A | `pyqcu-form` | — | `docs/data/logs/testing` 的规范位置、跨目录提升、tag 报告两提交生命周期和语义例外。 |
| [`docs/dims.md`](../../../docs/dims.md) | A | `pyqcu-tools` | `pyqcu-lattice`, `pyqcu-dslash` | `s/c/d/p/x/y/z/t` 轴含义、规范场/费米子/奇偶布局；空间时间始终是最后四轴。 |
| [`docs/env.md`](../../../docs/env.md) | A | `pyqcu-tools` | `pyqcu-testing` | Python 依赖、当前仓库优先的 `PYTHONPATH`、CUDA/DCU/KUPL 库路径、KUPL 默认变量与环境入口。 |
| [`docs/testing_workflow.md`](../../../docs/testing_workflow.md) | A | `pyqcu-testing` | `pyqcu-docs` | 测试全流程：环境准备与原生构建、`python -m pyqcu.test` 的 quick/list/check/json 与筛选、PASS/FAIL/SKIP/ERROR/TIMEOUT 判据、`pyqcu/testing` pytest 与 MPI、生产驱动、失败复现、资源纪律、新增测试位置。 |
| [`docs/install.md`](../../../docs/install.md) | A | `pyqcu-cuda` | `pyqcu-kupl`, `pyqcu-testing-dcu`, `pyqcu-testing-pyquda` | CUDA/DCU/KUPL `install.sh` 选路、KUPL CMake/CTest、`PYQCU_KUPL_LIB`、QUDA/PyQUDA 安装选择与 ABI 对齐。 |
| [`docs/dcu_build_backend.md`](../../../docs/dcu_build_backend.md) | A | `pyqcu-cuda` | `pyqcu-testing-dcu`, `pyqcu-docs` | DCU 使用 `PYQCU_BUILD_BACKEND=dcu`/`install.sh dcu`、DTK compiler 预检、ROCm/HIP 验证、CUDA-compatible 运行时命名和当前占位边界。 |
| [`docs/kupl_only_deployment.md`](../../../docs/kupl_only_deployment.md) | A | `pyqcu-kupl` | `pyqcu-testing-cpu`, `pyqcu-benchmark`, `pyqcu-tools` | 纯 KUPL 无 CUDA 构建、旧版 PyTorch dtype、CTest/Python 测试、环境检测、生产 BiStabCG/真实 Legacy-MG、HBM 放置、升级和排错。 |
| [`docs/examples.md`](../../../docs/examples.md) | A | `pyqcu-testing` | — | 旧 `examples/` 到 `pyqcu/testing/` 的迁移映射、目录分类和常用入口。 |
| [`docs/kupl_kunpeng_guide.md`](../../../docs/kupl_kunpeng_guide.md) | A | `pyqcu-kupl` | `pyqcu-testing-cpu`, `pyqcu-benchmark`, `pyqcu-docs` | KUPL 通用 C++17 兼容边界、鲲鹏 HMPI/MPI/OpenMP 放置、NUMA/片上内存/大页策略、环境检测、生产 MG/BiStabCG 选路、专项测试和性能证据模板。 |
| [`docs/kupl_kunpeng_progress_20261110.md`](../../../docs/kupl_kunpeng_progress_20261110.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-testing-cpu`, `pyqcu-docs` | 2026-11-05 至 11-10 鲲鹏真实环境时点证据：计算节点（`cn10579`，16 CPU NUMA + 16 片上 NUMA）与登录节点（`Kunpeng-920`，4 NUMA、无 SVE）实测拓扑、LX2 STREAM 带宽、HBM `set_mempolicy` 早期失败与后期成功、计算节点 `0.4346 s` 基线、登录节点 true-MG 筛选、dev108 以来代码改动与已否决路线。未打 tag，不得升级为永久承诺；证据实体多在远端未入库。 |
| [`docs/kupl_kunpeng_hpc_config_20261112.md`](../../../docs/kupl_kunpeng_hpc_config_20261112.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-docs` | 2026-11-12 鲲鹏 HBM 节点实测：`cn19699`/`cn19698` 独占 `-x job` 的 6 条 L24 用例（32r×12t `0.8410 s` 最优，16r×8t `1.1442 s`，32r×18t `1.5979 s`，8r×16t `2.0595 s`；`cn19698` 16r×8t `1.0946 s`、4r×8t `4.7462 s`），全部 16 it、真残差 ≈`3.541e-6`、PASS；含 `KUPL_MEMORY_NODE=local+16` 与 `--map-by ppr:P:numa` 配方、`dsub` 调度与 `execNodes` 核对、400–600 s 超时协议。跨节点与标志已分离：y76 原配方复现 `0.5193 s`（相对 x_case_dbg 1.62× 标志开销，相对 `cn10579` 1.20× 节点差异）；grid 变体、多样本与 `KUPL_ENABLE_T2_ZBLOCK_DSLASH` 语义待补。未打 tag。 |
| [`docs/kupl_l24_perf_20261113.md`](../../../docs/kupl_l24_perf_20261113.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-docs` | 2026-11-13 单 Kunpeng 节点 KUPL L24（24^3x64, c64）实测：32r×12t PASSIVE 0.281166 s → ACTIVE 0.207077 s（t2 lane），32r×16t 0.188526 s，32r×18t 0.183044 s，全部 12 it 且独立 FULL 真残差 PASS；cn19650 同节点 PASSIVE/ACTIVE A/B 0.319600 → 0.249223 s（1.28×）；分项 dslash 7.96 GB/s·rank、clover 40.24 GB/s·rank、reduce 0.45 ms/次；STREAM triad 峰值 18.3–20.1 GB/s·rank（聚合约 600 GB/s）；含 `KUPL_PROFILE_OPT` 方法学、MG 缓存工具链阻塞与待补项。未打 tag。 |
| [`docs/kupl_vs_cuda_algorithms_20261114.md`](../../../docs/kupl_vs_cuda_algorithms_20261114.md) | B | `pyqcu-kupl` | `pyqcu-cuda`, `pyqcu-docs` | KUPL-QCU 与 CUDA-QCU 的算法级差异：数据布局、gamma 代数、site-lane vs thread-per-site、halo 协议、求解器停机、Legacy/Strict MG 菜单、Laplacian 与 Gauss gauge；明确“高带宽/低算力”如何驱动实现选择，并给出不可照搬清单与跨后端比较口径。 |
| [`docs/kupl_mpi_scaling_20261114.md`](../../../docs/kupl_mpi_scaling_20261114.md) | B | `pyqcu-kupl` | `pyqcu-benchmark`, `pyqcu-docs` | KUPL 多 rank/多线程扩展性巡查：L24 的 halo/计算比与 dslash 带宽 roofline、每迭代 2 次 Allreduce 的固定成本、`TH_max` 与静默超订阅、t 方向 32 rank 几何上限、t2/split-boundary/block-SIMD 路径门限。 |
| [`docs/kupl_kunpeng_node_survey_20261114.md`](../../../docs/kupl_kunpeng_node_survey_20261114.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-docs` | 2026-11-14 18 个鲲鹏节点轻量核验：592 CPU、16 CPU NUMA + 16 内存 NUMA、565 GiB、当前 1.55 GHz / 上限 2.0 GHz、userspace governor；逐节点表、采样方法与 1.55↔2.0 判定规则。 |
| [`docs/kupl_opt_handover_20261112.md`](../../../docs/kupl_opt_handover_20261112.md) | C | `pyqcu-kupl` | `pyqcu-benchmark`, `pyqcu-docs` | 2026-11-12 KUPL 极致优化接手文档：环境入口、已应用补丁/md5/备份、10 项优化门控（默认关闭）、审计结论、基准现状（`opt16p_base 0.6814 s / 12 it / PASS`）、已知坑与复现命令、待办。未打 tag。 |
| [`docs/kupl_kunpeng_matrix_20261115.md`](../../../docs/kupl_kunpeng_matrix_20261115.md) | C | `pyqcu-kupl` | `pyqcu-benchmark`, `pyqcu-testing-qcu`, `pyqcu-docs` | 2026-11-15 KUPL 鲲鹏全矩阵驱动口径：7,680 行展开与 5,760 个去重组合、七种模式、`--resume/--skip-failed`、94 列 CSV 判读、`dsub -s`/单任务内层 `mpirun`/`-x job` 边界、42 行快照（37 solve：31 PASS / 6 FAIL；L24 c64 t-finest `0.2405 s`、balanced `0.3497 s`、c128 `0.4756 s`、L32 0 PASS）与失败清单。未打 tag。 |
| [`docs/kupl_hdf5_source_gauge_rootcause_20261115.md`](../../../docs/kupl_hdf5_source_gauge_rootcause_20261115.md) | C | `pyqcu-testing-data` | `pyqcu-kupl`, `pyqcu-tools`, `pyqcu-docs` | 2026-11-15 生产 HDF5 输入不可读根因：`bad object header version number` 出现在 source 读取（不是 gauge）、"全尺寸≠写完"的尺寸复算、按存在性复用放大损害、写侧 `temp+fsync+rename` 与 shape/dtype 回读、读侧 `h5_readable` 闸门、四道验收门与 L32/L24 cache identity 处置。未打 tag。 |
| [`docs/kupl_performance_20261115.md`](../../../docs/kupl_performance_20261115.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-docs` | 2026-11-15 KUPL 跨版本对照（stab64 `2c07cf94` 对 dev143 `4f60e348`）：字段口径与可比性红线、L24/L32 的 BiCGStab 与真实 MG、cache 构建、带宽对照、c128 缺口与"不得做的比较"清单；数值为已提交文档与 `logs/**` 的只读转抄。未打 tag。 |
| [`docs/kupl_matrix_scope_20261115.md`](../../../docs/kupl_matrix_scope_20261115.md) | C | `pyqcu-kupl` | `pyqcu-benchmark`, `pyqcu-testing-data`, `pyqcu-testing-qcu`, `pyqcu-docs` | 2026-11-15 矩阵本轮范围裁定：MPI h5py 只做接口检查（`h5py 3.7.0`/`HDF5 1.10.6`、`get_config().mpi=False`、无 `mpio`、无一行 `hdf5_mpio_read=true`、不重编译/安装、ranked cache 不列入计划）、6 个放弃轴与保留项、L32 source 语义（`source_..._c64.h5` 是 random seed42；`ones`/`ones_v2` 同为 `9cdcfc82…f55a`）、6 条 FAIL 属首次有效运行、cache 重签（L32 c64 `70bbe621…`、L24 c64 `8a482d6a…`）、不重测判据与队列状态。未打 tag。 |
| [`docs/kupl_l24_c64_mg2_shm1_boundary_20261115.md`](../../../docs/kupl_l24_c64_mg2_shm1_boundary_20261115.md) | B | `pyqcu-kupl` | `pyqcu-benchmark`, `pyqcu-testing-qcu`, `pyqcu-docs` | 2026-11-15 L24 c64 MG2+shm1 边界测量：8 格矩阵 7 PASS / 1 FAIL（`32×18 balanced 2 2 2 4 r5 shm1` 的 `KUPL shared halo handshake timeout: publish` → `MPI_ABORT` rank 30、`elapsed=271.437 s`、无 report），同 config 独立 outdir 复测 2/2 PASS（同真残差 `7.923186435088777e-07`）→ **1 FAIL / 2 PASS 属不稳定**；`known_skips.json` 不写、只留 `known_skips.candidate.json`（默认 disabled），不得整体禁 `balanced` 或 `shm1`、不得静默回退 shm0；`--resume` 判重读 `rows/<run_id>.json` 而非 `--csv`。未打 tag。 |
| [`docs/kupl_kunpeng_figures_20261110.tex`](../../../docs/kupl_kunpeng_figures_20261110.tex) / [`.pdf`](../../../docs/kupl_kunpeng_figures_20261110.pdf) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-docs` | 与 `kupl_kunpeng_progress_20261110.md` 同源的 9 页图表集（13 图 2 表）：对数轴柱标签必须用 `point meta=explicit symbolic` 输出真实值；误差条只表示 min–max 半幅；含作业台账、几何不可比性外推、HBM 绑定统计与 NUMA→片上内存映射。两遍 `xelatex` 实测 `Overfull=0`/`Float too large=0`/`Missing character=0`。未打 tag。 |
| [`docs/qcu_l24_solver_timing_20261111.md`](../../../docs/qcu_l24_solver_timing_20261111.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-cuda`, `pyqcu-testing-dcu`, `pyqcu-docs` | L24 全配置耗时台账；7 环境 × 3 路径 × 2 精度；每行带 ranks/threads/grid/迭代/残差/样本数/证据等级；含弱扩展外推与 0.1 s 目标差距。未打 tag，K 系列来源含被 gitignore 的工作区文件。 |
| [`docs/qcu_l24_environment_bandwidth_20261111.md`](../../../docs/qcu_l24_environment_bandwidth_20261111.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-cuda`, `pyqcu-testing-dcu`, `pyqcu-docs` | 7 环境硬件字段 + 带宽实测对照；**只有 `cn10579` 有 STREAM 实测分母**；DDR↔HBM 实测比 8.87×/11.04×（全节点）与 1.85×/2.17×（单域）；`16×t24` 语义分用途（容量下界 / 384 线程乐观上限），利用率区间 2.20%–4.10%；3 处 Add/Triad 抄录更正；`modeled_global_bytes` 有 1000 倍量纲错误但不影响结论。 |
| [`docs/profiler.md`](../../../docs/profiler.md) | A | `pyqcu-testing-profiler` | — | `torch.profiler` 入口、Chrome trace 与 Perfetto 使用。 |
| [`docs/cuda_execution_topology.md`](../../../docs/cuda_execution_topology.md) | A | `pyqcu-cuda` | `pyqcu-testing`, `pyqcu-benchmark` | 一进程一 rank 一设备、MPI 跨设备分域、`MultiGpuMultigrid` 测试专用例外与检查清单。 |
| [`docs/torch_backend_layout.md`](../../../docs/torch_backend_layout.md) | A | `pyqcu-solver` | `pyqcu-dslash`, `pyqcu-smear`, `pyqcu-tools` | Torch 实现位于 `pyqcu/torch`；公共 lattice/tools/selector 与兼容门面的边界。 |
| [`docs/api_contract.md`](../../../docs/api_contract.md) | A | `pyqcu-api` | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` | P0 数据模型/Protocol 与 P1 `LinearOperator`、统一 `Krylov`、Torch 迭代和 CUDA/KUPL 原生整次 solve 语义。 |
| [`docs/qcu_unified_backend_strategy_20261023.md`](../../../docs/qcu_unified_backend_strategy_20261023.md) | P | `pyqcu-api` | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` | 六实现比较属于现状；P0 契约已落地，完整 backend factory 与组件迁移仍属于设计提案。 |
| [`docs/multigrid_setup_cpp_migration.md`](../../../docs/multigrid_setup_cpp_migration.md) | B/C | `pyqcu-solver` | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-testing` | Legacy setup 的 C++ kernel 已完成并接入 MPI builder；当前是 C++ 数值 kernel + Python HDF5 MPI-IO 编排，保留 ABI、认证和超时门。 |
| [`docs/mg_transition_builder_20261213.md`](../../../docs/mg_transition_builder_20261213.md) | C | `pyqcu-solver` | `pyqcu-cuda`, `pyqcu-multigrid`, `pyqcu-null-vec` | levels=3 Galerkin 桥的 C++ tagged transition builder：ABI/管线、dslash grid 少乘 E 的缺陷与修复、L8/L24/L32 验收、条件门与 CUDA 默认切换；剩余成本是两条路径共用的 null 逆迭代。 |
| [`docs/mg_legacy_tune_20261212.md`](../../../docs/mg_legacy_tune_20261212.md) | C | `pyqcu-benchmark` | `pyqcu-solver`, `pyqcu-multigrid`, `pyqcu-testing` | S 版 Legacy-MG 全参数 tune（cap=最佳一半）、grid4/fine64/c64-cache 最佳 set（t-only 2.367 s/4.98e-10）、强扩展矩阵与跨格子规律；带日期的耗时是时点证据。 |
| [`docs/mg_full_operator_a.md`](../../../docs/mg_full_operator_a.md) | C | `pyqcu-solver` | `pyqcu-cuda`, `pyqcu-multigrid` | 全算符 A 版多重网格（U1 迁移）研究原型：已全链打通，但按用户指示仅参考保留、优先级始终顺延，不立项。 |
| [`docs/qcu_quda_multigrid_algorithms.md`](../../../docs/qcu_quda_multigrid_algorithms.md) | B | `pyqcu-solver` | `pyqcu-cpp-qcu`, `pyqcu-cuda` | QCU legacy 与 QUDA/PyQUDA MG 的组成、默认算法、flow、版本边界和源码依据。 |
| [`docs/qcu_quda_multigrid_subalgorithms.md`](../../../docs/qcu_quda_multigrid_subalgorithms.md) | B | `pyqcu-solver` | — | Schur、null vector、transfer、smoother、Krylov、cycle、reliable update 的公式与优劣。 |
| [`docs/qcu_quda_multigrid_coarse_operator.md`](../../../docs/qcu_quda_multigrid_coarse_operator.md) | B | `pyqcu-solver` | `pyqcu-tools`, `pyqcu-cpp-qcu` | legacy 33-tensor 与 Strict/QUDA `X/Y/Yhat` 粗算子的表示差异；禁止把有效粗量解释成物理 gauge/clover。 |
| [`docs/mg_cache_sizes_24x24x24x64_20261023.md`](../../../docs/mg_cache_sizes_24x24x24x64_20261023.md) | B | `pyqcu-solver` | `pyqcu-benchmark`, `pyqcu-cuda` | L24 c64 两级 `nvec=12` 下 Legacy 33-tensor、Strict schema-v2 cache 与 QUDA null-vector 的公式、逻辑 payload 和文件边界。 |
| [`docs/progress_kupl_cuda_mg_20261021.md`](../../../docs/progress_kupl_cuda_mg_20261021.md) | C/D | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-cuda` | `dev99..1640349d` 的静态阶段归档；只作历史证据，未持久化测试明确视为未验证。 |
| [`docs/progress_until_20261022_worktree.md`](../../../docs/progress_until_20261022_worktree.md) | C | `pyqcu-benchmark` | `pyqcu-cuda`, `pyqcu-kupl` | 已提交的时点工作区快照；状态为 `userinterlude`，不得写成 tag 后永久结论。 |
| [`docs/three_way_benchmark_20261022.md`](../../../docs/three_way_benchmark_20261022.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-cuda` | CUDA/KUPL/QUDA 同窗测量、正确性门、复现脚本、原始数据入口和限制。 |
| [`docs/kunshan_pyquda_pyqucu_benchmark.md`](../../../docs/kunshan_pyquda_pyqucu_benchmark.md) | C | `pyqcu-env-kunshan` | `pyqcu-testing-quda`, `pyqcu-multigrid`, `pyqcu-benchmark` | 昆山超算 PyQCU vs PyQUDA/QUDA 同输入生产对照：双解释器、DCU 构建、c64/c128 候选、PASS 门与作业结果；时点证据，不升级为永久性能承诺。 |
| [`docs/kunshan_pyquda_pyqucu_measurements-xlsx.md`](../../../docs/kunshan_pyquda_pyqucu_measurements-xlsx.md) | C | `pyqcu-env-kunshan` | `pyqcu-benchmark`, `pyqcu-testing-quda`, `pyqcu-multigrid` | 上述对照的全量实测数据工作簿 Markdown 镜像（28 工作表）；真实 Excel 为同目录 `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（28 sheets，含逐列表头批注 648 列、说明/注释行、冻结/筛选/状态着色与 00_README）：逐档 run、tune 候选、setup 分项、ABBA/2-rank、L48、sacct 台账、事故与源文件索引、解向量直接比对与自旋基诊断；由脚本从 JSON 生成，时点证据。 |
| [`docs/qcu_six_way_benchmark_20261023.md`](../../../docs/qcu_six_way_benchmark_20261023.md) | C | `pyqcu-benchmark` | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` | 六版本与 QUDA 的真实 LIME 前缀同窗结果；严格区分 fine-only、实际 correction/V-cycle、CPU/GPU 和不可比边界。 |
| [`docs/qcu_mg_benchmark_decisions_20261023.md`](../../../docs/qcu_mg_benchmark_decisions_20261023.md) | C | `pyqcu-benchmark` | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` | 大格 Strict setup 不可接受的 benchmark skip 决策；只说明未完成下界和项目范围，不写成数值 FAIL。 |
| [`docs/qcu_mg_refactor_validation_20261023.md`](../../../docs/qcu_mg_refactor_validation_20261023.md) | B/C | `pyqcu-benchmark` | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-api` | 16⁴ 六项矩阵、QUDA/BiCG 对照、跨实现解差、L24 单/多 rank 2/3/4 层回归、非 root 边界与已知未验证项。 |
| [`docs/qcu_mg_unified_interfaces_and_reuse_20261029.md`](../../../docs/qcu_mg_unified_interfaces_and_reuse_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-api`, `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-report` | 当前工作树统一接口、Legacy odd-Schur/Strict v2 cache、identity-safe reuse、L24 smoke 与 L32 正式入口、QUDA 构建经验、BiCG/MG 分栏及作图规则；未打 tag。 |
| [`docs/qcu_mg_mpi_cache_builder_20261029.md`](../../../docs/qcu_mg_mpi_cache_builder_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-kupl`, `pyqcu-cuda`, `pyqcu-solver` | 多 MPI Legacy cache builder 的分布式 null-vector、四张量 HDF5 MPI-IO、private singleton communicator、GPU patch、1/2/4-rank slab 验证、KUPL 直用与 L48 主机 OOM 边界；未打 tag。 |
| [`docs/qcu_mg_performance_ledger_20261029.md`](../../../docs/qcu_mg_performance_ledger_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-solver`, `pyqcu-report` | 用户要求的实时性能账本；逐批记录完整配方、输入/库 identity、耗时、迭代、真残差、cache、Slurm 审计、失败和主动取消；未打 tag。 |
| [`docs/qcu_mg_performance_report_20261029.tex`](../../../docs/qcu_mg_performance_report_20261029.tex) | C | `pyqcu-report` | `pyqcu-benchmark`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-solver` | 当前工作的 LaTeX 主报告源码；包含结果表、失败边界和证据路径，尚未完成 PDF 编译；未打 tag。 |
| [`docs/qcu_quda_solver_dcu_20261029.md`](../../../docs/qcu_quda_solver_dcu_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-cuda`, `pyqcu-testing-dcu`, `pyqcu-testing-pyquda` | DCU QCU/QUDA 总报告；只把 L24 的 native residual 结果作为正式证据，L32 cache 与 QUDA runtime 均为阻塞，L48 为用户暂停。 |
| [`docs/qcu_quda_solver_dcu_l24_20261029.md`](../../../docs/qcu_quda_solver_dcu_l24_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-testing-dcu` | L24 CUDA QCU Legacy-MG 1/2/4-rank 的 cache 认证、1+5 采样、实际 coarse V-cycle 和短 solve 扩展边界；不得声称 independent residual PASS。 |
| [`docs/qcu_quda_solver_dcu_l32_20261029.md`](../../../docs/qcu_quda_solver_dcu_l32_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-testing-dcu`, `pyqcu-solver` | L32 cache 从 4 到 32 rank 的恢复尝试均未发布认证 cache；timeout、batch 参数门、共享 HDF5 I/O 和用户取消必须保持 BLOCKED-CACHE。 |
| [`docs/qcu_quda_solver_dcu_l48_20261029.md`](../../../docs/qcu_quda_solver_dcu_l48_20261029.md) | C | `pyqcu-benchmark` | `pyqcu-testing-dcu`, `pyqcu-solver` | L48 用户暂停；当前 Legacy cache 逻辑 payload 为 18,728,091,648 B，任何历史 A100 cache/solve 数字都不得替代本轮 blocked 结果。 |
| [`docs/pyqcu_test_l48_remote.md`](../../../docs/pyqcu_test_l48_remote.md) | P | `pyqcu-testing` | `pyqcu-kupl`, `pyqcu-testing-data`, `pyqcu-benchmark`, `pyqcu-docs` | `pyqcu.test` 的 L48 双节点正式端口设计与远端基线：§0 状态表区分已验证/TODO（`login02` 访问、0.1.15 非 git 快照 + 0.1.17 Python 覆盖、`--check` 18/18、HMPI 单 rank、L48 转换 41 s 已验证；c64 未确认、两节点 PENDING、L48 solve 未运行、CSV/Excel parity 未通过）；设计未实现，引用时必须标 P 级与“未实现”。 |
| [`docs/kupl_l48_mg_cliff_20261123.md`](../../../docs/kupl_l48_mg_cliff_20261123.md) | C | `pyqcu-kupl` | `pyqcu-solver`, `pyqcu-benchmark`, `pyqcu-testing` | 2026-11-23 Legacy-MG 两节点断崖：16r/32r/64r solve `2.9444/102.4651/92.8595 s`，层级迭代与 accepted correction 完全相同（迭代数/fallback 已排除）；三个候选（32 方向整面粗层 halo、`MPI_COMM_WORLD` 归约、每样本 init+verify）与当天 4 rank 纯 MPI 探针挂起（2 rank `PROBE_OK`）的 fabric 阻塞；断崖未修复。 |
| [`docs/l64_matrix_cells_20261125-csv.md`](../../../docs/l64_matrix_cells_20261125-csv.md) | C | `pyqcu-testing` | `pyqcu-benchmark`, `pyqcu-solver` | 2026-11-25 L64x128 矩阵 19 行 CSV（纯 CSV，`-csv.md` 仅为文件名）：{c64,c128}x{bistabcg,mg-2}x{16,32,64,128} 全 PASS 且 residual_verified，残差由独立 torch 算符；放置仅 16-dual 有 nnodes=2 记录，MG 无迭代数，秒数不跨分配比较，缺 c128 bistabcg@16 单节点 |
| [`docs/l48_cliff_fixed_20261125-csv.md`](../../../docs/l48_cliff_fixed_20261125-csv.md) | C | `pyqcu-kupl` | `pyqcu-testing`, `pyqcu-benchmark` | 2026-11-25 L48 断崖修复前后 CSV（纯 CSV）：16r 186.08/196.00 → 2.0628 s，32r 102.4651 → 3.0406 s，us/site 2.93 vs 3.13 说明非扩展性突变，根因是启动器缺 NUMA/hugepage 三变量；秒数仅同分配可比 |
| [`docs/pyqcu_test_l48_two_node_matrix.md`](../../../docs/pyqcu_test_l48_two_node_matrix.md) | P | `pyqcu-testing` | `pyqcu-kupl`, `pyqcu-testing-data`, `pyqcu-benchmark` | 2026-11-17 L48 两节点 tier-1 矩阵，只有定义、无 PASS：5 个正式 case（BiCGStab c64/c128、Legacy-MG c64/c128、input_io c64）全部 `evidence=UNVERIFIED`，`2x2x2x4` / 32 ranks / 2 nodes；CG 退役、Strict-MG 排除；`launch_plan()` 不启动进程。引用时必须标 P 级与“未验证”。 |
| [`docs/pyqcu_test_audit_risk_20261117.md`](../../../docs/pyqcu_test_audit_risk_20261117.md) | C | `pyqcu-testing` | `pyqcu-kupl`, `pyqcu-testing-data`, `pyqcu-benchmark`, `pyqcu-docs` | `pyqcu.test`/L48 远端 P0/P1 风险登记（全部未修复）：无文件驱动原生 solve、无 `driver.run_row`、无跨节点 launcher、CUDA rank-grid 仅 SKIP、MPI abort/死锁与 `_SET_INDEX_` 游标风险、KUPL 驱动无 L48、`submit_kunpeng_all.sh` 写死 `-nn 1`/`mem=8G`、CSV/Excel parity 未验证；不声称 L48 solve 或两节点 PASS。 |
| [`docs/kupl_remote_l48_experience_20261117.md`](../../../docs/kupl_remote_l48_experience_20261117.md) | C | `pyqcu-testing` | `pyqcu-kupl`, `pyqcu-testing-data`, `pyqcu-benchmark`, `pyqcu-docs` | 2026-11-17 L48/LX2 远端会话经验：访问/运行时（0.1.17 覆盖树 18/18、本机 20/20（17:55；17:47 为 19/19）、HPCKit 26.1.RC1、Python 3.10.9）、3.10 PEP 646 语法门、L48 LIME→HDF5 与 c64 dtype/SHA、HDF5 384 B/3.56× 放大与 `dtfs` 33–36 s 停顿、32r `1.6646 s` 与 16r 病态 `183 s`、16r “MG” fallback、cache identity/约 24 次 break-even、两节点 rankfile/launcher、发布红线；未验证项显式标注。 |
| [`docs/pyqcu_test_l48_review.md`](../../../docs/pyqcu_test_l48_review.md) | C | `pyqcu-testing` | `pyqcu-docs`, `pyqcu-tag`, `pyqcu-pypi-release` | 2026-11-17 L48/远端发布前十轮终审清单（不是发布记录）：R1–R10 目标/命令/验收、四条硬性红线（0.1.17/test37 不可覆盖、`bug45` 历史例外、四个缺口、十轮全过才发布）、当前快照 R1/R2/R6/R7/R9 FAIL、R3/R4/R5 部分 PASS、R8 的 docs 计数已修复（PASS）、R10 UNVERIFIED；不执行发布。 |
| [`docs/legacy_vs_strict_mg_status_20261022.md`](../../../docs/legacy_vs_strict_mg_status_20261022.md) | C | `pyqcu-benchmark` | `pyqcu-solver`, `pyqcu-cuda`, `pyqcu-kupl` | Legacy/Strict CUDA 与 KUPL 现有 JSON/stdout 的完成状态；保留 V-cycle 计数、KUPL 缺失和不可比边界。 |
| [`docs/legacy_vs_strict_mg_memory_20261023.md`](../../../docs/legacy_vs_strict_mg_memory_20261023.md) | C | `pyqcu-solver` | `pyqcu-benchmark`, `pyqcu-cuda` | 同输入 c64 两级设备峰值；Legacy 更低，但 Legacy 未执行 coarse V-cycle，24³×64 Strict 缺失。 |
| [`docs/multigrid_legacy_strict_comparison_20261022.md`](../../../docs/multigrid_legacy_strict_comparison_20261022.md) | B/C | `pyqcu-solver` | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-testing` | 算法、接口与生命周期属于当前参考；第 5 节性能状态属于时点证据。 |
| [`docs/multigrid_deprecation_audit_20261022.md`](../../../docs/multigrid_deprecation_audit_20261022.md) | C | `pyqcu-solver` | `pyqcu-form`, `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-testing` | 稳定 HEAD 上的 MultiGrid 弃用、历史入口、占位目录与兼容别名审计；重构后需重审。 |
| [`docs/profiler_solver_performance_history.md`](../../../docs/profiler_solver_performance_history.md) | C/D | `pyqcu-benchmark` | `pyqcu-testing-profiler` | `test9..dev103` 的 409 个唯一性能/失败记录索引；用于追历史，不用于重新合并跨口径数值。 |
| [`docs/form_pyqcu_20261020.md`](../../../docs/form_pyqcu_20261020.md) | D | `pyqcu-form` | — | form 托管块、历史例外与标签交付门；不再作为当前操作命令的唯一来源。 |
| [`docs/form_pyqcu_20261022.md`](../../../docs/form_pyqcu_20261022.md) | D | `pyqcu-form` | — | 标签名路径整改、目录索引、验证证据和恢复命令；当前规则回到根 `AGENTS.md` 与 `pyqcu-form`。 |

| [`docs/boundary_phase.md`](../../../docs/boundary_phase.md) | B | `pyqcu-dslash` | `pyqcu-solver`, `pyqcu-testing` | 四方向 hop sign 的数学定义、槽 100 位掩码布局与三端接线；改相位路径时先读。 |
| [`docs/boundary_phase_tier0_design.md`](../../../docs/boundary_phase_tier0_design.md) | P | `pyqcu-testing` | `pyqcu-docs` | 边界相位并入正式端口的只读调查与设计；2026-12-04 时点证据，落地状态以 `pyqcu.test` 为准。 |
| [`docs/laplacian_eigen.md`](../../../docs/laplacian_eigen.md) | B | `pyqcu-solver` | `pyqcu-solver`, `pyqcu-kupl`, `pyqcu-cuda` | 3D 色空间 Laplacian、三端 matvec 差异与特征向量生成；生产源生成的口径来源。 |
| [`docs/mrhs.md`](../../../docs/mrhs.md) | B | `pyqcu-solver` | `pyqcu-solver` | 块 BiCGStab 系数递推、`per_rhs`/`joint` 等价性与批量 ABI 边界。 |
| [`docs/mrhs_shared_setup.md`](../../../docs/mrhs_shared_setup.md) | B | `pyqcu-solver` | `pyqcu-kupl`, `pyqcu-cuda`, `pyqcu-testing` | 共享一次 MG setup 的策略：`solve_mrhs_shared` 契约、Torch/KUPL 的 shared-setup vs fresh-per-source 摊销数（2.04×/1.86×，非批量内核加速）、KUPL-vs-Torch 交叉验证、原生 mixed/tune/独立残差与 `mrhs_batch` 无融合多右端内核边界。 |
| [`docs/mixed_precision.md`](../../../docs/mixed_precision.md) | A | `pyqcu-solver` | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-testing` | 两段式与单次求解真混合精度的区分、三端入口与实测（CUDA 1.22×、KUPL 1.82×、Torch 1.17×）、验收判据与已知边界。 |
| [`docs/mrhs_parity.md`](../../../docs/mrhs_parity.md) | B | `pyqcu-solver` | `pyqcu-testing` | MRHS×奇偶的能力矩阵与 fail-closed 契约；实测数字按文内日期引用。 |
| [`docs/quda_pyqcu_completion_ledger_20261202.md`](../../../docs/quda_pyqcu_completion_ledger_20261202.md) | C | `pyqcu-docs` | `pyqcu-testing-quda` | 2026-12-02 的 5×3×2×拓扑完成度台账；只作时点证据，不作永久承诺。 |
| [`docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md`](../../../docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md) | C | `pyqcu-docs` | `pyqcu-testing-quda`, `pyqcu-smear` | 上游 QUDA 与 PyQCU 的源码级对照与三级结论；引用时保留日期与 commit。 |
| [`docs/stout_smear.md`](../../../docs/stout_smear.md) | B | `pyqcu-smear` | `pyqcu-cuda`, `pyqcu-kupl`, `pyqcu-solver` | stout 的数学定义、闭式指数化与四端一致性约束；`dir_ignore` 语义以此为准。 |
## 非提取项

- `docs/.gitignore` 是目录元数据，不进入技能知识。
- 大体积 PDF、Office 解包资产、图片和运行数据保留在原目录；技能只记录入口与读取条件。
- `logs/**`、`data/**` 中由 `docs/` 报告引用的实体不复制到技能；使用报告中给出的路径、
  SHA256 或 `git show <tag>:<path>` 回到证据。

## 维护规则

1. 新增 `docs/` 顶层文档时，同时更新 `docs/AGENTS.md` 和本表。
2. 文件改名后检查所有技能中的相对链接；历史 tag 路径不改。
3. 文件状态从 C 升为 A/B 前，必须有当前源码或复跑证据支撑。
4. 域技能已有细节时，本表只保留主责关系，不重复算法正文。
5. 变更后运行 `python -B skills/pyqcu-docs/scripts/audit-docs-skills.py`，并按错误码修复。
