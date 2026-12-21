# AGENTS.md — PyQCU skills 项目技能目录

PyQCU 项目专用技能库：每个技能一个子目录，内含 `SKILL.md`（frontmatter + 正文）与本目录
简短说明。与通用工作流技能库 `${CONFIGURE_ROOT:-$HOME/configure}/skills`
（all/debug/optim/tag/up/auto 等）互补——
本库存放 PyQCU 代码库各目录的领域知识文档（2026-08-25 自 `.opencode/skills` 迁出并更新至
当前仓库状态）。本目录是项目技能唯一规范库；旧 `.opencode/skills` 副本已删除，不再维护第二套。

## 全局约定（继承 configure/skills/AGENTS.md）

- **按任务读取上下文**：只读取当前任务直接相关的 `AGENTS.md`、技能正文和 reference；
  不自动递归扫描其他目录或读取无关历史日志。需要历史结论时先从
  `logs/AGENTS.md` 或 Git tag 定位，再读取最小必要范围。
- **计划**：复杂任务在回复中列出相关技能、最小步骤和验收证据；简单任务直接执行，
  不依赖特定 TODO 工具。
- **AGENTS.md 同步**：任意技能会话发现工作目录 AGENTS.md 缺失确凿有益内容时最小改动补充
  （先读后写、不重复条目、不代提交）。
- **跨技能调用**：必要时调用其他技能；2+ 独立子任务（无共享状态/无顺序依赖/互不改同文件）
  优先并行派发。
- **技能目录契约**：每个技能目录必须包含 `SKILL.md` 和简短 `AGENTS.md`；可选
  `references/`、`scripts/`、`assets/`、`evals/`。按需文件必须在 `SKILL.md` 或
  `AGENTS.md` 中声明读取分支，不保存运行产物、缓存或重复正文。
- **描述契约**：frontmatter `description` 只写“何时触发、覆盖哪些用户场景”，不总结
  工作流，不使用“完整生成 skill”一类实现摘要。
- **篇幅契约**：`SKILL.md` 保持可扫描；达到 500 行前拆分到 `references/`。
  `AGENTS.md` 只做目录导航和硬边界，不复制 SKILL 正文。
- **技能表同步约定（硬性）**：新增/更改技能必须同步下方技能表行与计数（当前 47/47），
  避免表格与实际脱节。
- **命名约定（硬性）**：自用技能目录一律 `pyqcu-` 前缀（2026-10-15 全量改名完成），
  frontmatter `name` 必须与目录名逐字符一致。
- **CUDA/GPGPU 执行拓扑（硬性）**：生产程序保持“一个 Python 进程 = 一个 MPI rank =
  一张 GPU/DCU/GPGPU”，跨设备并行走 MPI 格点分域。详情和测试例外以
  [`pyqcu-cuda`](pyqcu-cuda/SKILL.md) 为准；`MultiGpuMultigrid` 只有显式导入并构造
  才作为测试专用路径启用，不得成为新 CUDA 程序的默认模板。
- **文档提取规则（硬性）**：`docs/**` 是正式文档规范源，`skills/**` 只保存可复用摘要、
  执行不变量和来源映射。跨域提取、判断文档生命周期或新增文档指针时使用
  [`pyqcu-docs`](pyqcu-docs/SKILL.md)，不复制整篇文档形成双源。
- **复用现有实现（硬性）**：任何测试、基准或验证任务**先盘点仓库已有的实现**再动手。
  `pyqcu/testing/**` 下的 `simple/solve_case.py`、`simple/compare_three_way.py`、
  `simple/{kupl,qcu,quda}_bistabcg.py`、`simple/{kupl,qcu,quda}_multigrid.py`、
  `simple/prepare_case.py`、`simple/_common.py` 是**唯一规范入口**，已处理布局转换、
  clover 资产、`_SET_PLAN_` 生命周期、独立真残差和报告字段。新写临时脚本只有在
  以下任一条件成立时才允许：① 现成入口确实不支持所需配置（要在结论中写明具体缺口
  与复现证据）；② 要在现成入口之外增加全新测量维度并已向后兼容地扩展它。
  绕开现成入口自行拼装算子调用，必须视为缺陷而不是捷径——本库已因此产生过
  算子与 Clover 不一致、点源单 parity 退化、`_SET_PLAN_` 错位触发 `MPI_ABORT`
  等错误结论。
- **统一验证**：修改 docs/skills 后运行
  `python -B skills/pyqcu-docs/scripts/audit-docs-skills.py`；再运行
  [`pyqcu-form`](pyqcu-form/SKILL.md) 的 form 审计和 `git diff --check`。

## 文档范式

**语言规范（硬性，2026-12-20）**：第一方代码注释与 docstring 统一使用规范英文（面向
后续 agent/开发者），新增或修改代码时同步把触碰到的中文注释改为英文；`docs/**`、
`logs/**`、`skills/**` 正文以中文为主（面向开发者）；`README.md`/`README.zh-CN.md`
与 ReadTheDocs `docs/en`/`docs/zh` 中英文并行（面向用户）。历史日志原件只读保留。

frontmatter：name 与目录名一致 + description 写触发场景（何时使用）；正文为目录技能文档
（Files / Exported API / Key Anti-Patterns / Lessons）。项目知识条目须带实测数字与
可复现出处；tag 报告用 `git show <tag>:<path>` 引用，不写工作区 `logs/<tag>/...`
持久路径，不写未验证内容。

## 技能表（47/47）

按域分组；每行用途是领域摘要，实际触发条件以各技能 frontmatter `description` 为准。2026-10-15 全量加 `pyqcu-`
前缀，`cann.v2`/`cuda.v2`/`dtk`/`maca` 四个占位技能合并为 `pyqcu-cpp-containers`。

### 库内 Python 包

| 技能 | 用途 |
|---|---|
| `pyqcu-api` | pyqcu.api：后端无关配置、结果、能力、资产 manifest、Protocol，以及三后端统一接口与资源复用规范。含 `MRHSControl`（`block_size`/`convergence_policy`）与 `BackendCapabilities.block_krylov` 能力位（未声明时 `require` fail-closed）。 |
| `pyqcu-lattice` | pyqcu.lattice：gamma/Gell-Mann 矩阵、SU(3) 检查、规范场生成与 Ward 负索引约定。 |
| `pyqcu-dslash` | pyqcu.torch.dslash：Wilson/Clover 狄拉克算子，顶层 pyqcu.dslash 仅兼容；含四段式三端 `pyqcu.matvec`、`pyqcu.laplace_matvec`、`pyqcu.laplace_eigen`（私有模块实现、可变列表、batch、QUDA 对照）；87 个 lazy root 生产辅助函数与 CUDA Clover 边界 guard/parity 优化见技能正文。 |
| `pyqcu-solver` | pyqcu.torch.solver 与 pyqcu.solver：统一 Solver/Krylov、Legacy/Strict MultiGrid、MG cache 与 identity-safe 复用。含 `solve_mrhs`（批 matvec 的 MRHS 门面，CUDA/KUPL fail-closed）与 `solve_mrhs_shared`（共享一次 MG setup 的多 RHS 门面；Torch 真实 Dirac 4⁴×8 B=4 实测 1.84×、解逐位一致）、`block_bicgstab`（真块 Krylov / 保守 `diagonal` 双变体）、`laplacian_eigenpairs`（Laplacian 本征对端到端）、`tr_lanczos` 的 `atol` 混合判据，以及 `_bistabcg_batch` 的 MPI 缺陷警告；顶层四段式 `pyqcu.mrhs`/`dirac_mrhs`（Torch Legacy-MG，可变列表；注：1.84×/2.04× 等仅为 shared-setup vs fresh-per-source 摊销，非批量内核加速；Torch `batch>1` 走批量 Torch 算子/Krylov（`native_multi_rhs_kernel=False`、`batch_kernel_granularity="batched_torch_operator_krylov"`）；原生 CUDA c128 两层混合层级 `mrhs_batch>1` 走 `applyCloverMultigridMultiRhsQcu` 融合多右端内核（Wilson/Clover/fine64-MR/FGMRES/向量/点积按 tile 内 RHS 融合、批量 Wilson halo send/recv、compact Clover 与批量带保护粗层 BiCGStab），KUPL 配置走原生融合 `applyCloverBistabCgMultiRhsQcu`/`applyCloverMultigridMultiRhsQcu`（单/多 rank、同精度或 c128/c64 混合粗层与可选 fine64；`native_multi_rhs_kernel=True`）；`last_report` 如实记录 `fused_multi_rhs_kernel`、`native_multi_rhs_kernel` 与 `native_multi_rhs_scope`，默认 tile 4；不支持配置保持组内持久 `QcuSession` 逐源路径，`native_multi_rhs_kernel=False`）。 |
| `pyqcu-tune` | pyqcu.tools.tune/`solver_tune`：后端中立 autotune（`TuneKey/TuneCache/search`、超时/`min_wall_ms` 剪枝、JSON `pyqcu.tune.v1` + profile/record CSV，`PYQCU_TUNE*`，**默认关闭**，`PYQCU_TUNE=1` 开启）；`solver_tune` 自动扫 CUDA/KUPL/Torch 的按 dtype 匹配 BiCGStab（c128 mixed / c64 full）+ MG 参数预设 × 合法 rank/grid 分割（CUDA 运行时 block-size、KUPL 单 rank 线程数），带子进程硬超时、发布门与中间参数记录；worker `--tune-solver` 保留 11 候选兼容路径。 |
| `pyqcu-smear` | pyqcu.torch.smear：stout 与 Wuppertal smearing，顶层 pyqcu.smear 仅兼容；新增三端四段式 `pyqcu.stout_smear`（torch/cuda/kupl、多 gauge 列表、batch、可变列表）。stout 含 QUDA 对齐的 `dir_ignore`（4=全 4D、0..3=空间 3D）与 NPU parity 三分支（`f0.imag`/`f1.real`/`f2.imag`）。 |
| `pyqcu-cann` | pyqcu.cann：Ascend NPU 的 torch 兼容层，将复数算子分解为实/虚部；含 force_use_npu 全局标志与 einsum 组合分解算法。 |
| `pyqcu-cuda` | pyqcu.cuda：Cython/libqcu.so 桥接、Strict MultiGrid、params[58]/argv[8]/set_ptrs[101] 与显存生命周期。 |
| `pyqcu-kupl` | cpp/kupl/qcu 与 pyqcu.kupl：鲲鹏/NUMA CPU 版 MPI+OpenMP dslash、Clover BiStabCG、canonical ABI、绑定、性能基准、鲲鹏全配置矩阵（`test_kunpeng_all.py`、94 列 CSV 台账、runbook 只保存在本技能 `references/`，不另设独立矩阵技能）与矩阵范围裁定（MPI h5py 接口检查、放弃轴、cache 重签、重测判定）。 |
| `pyqcu-tools` | pyqcu.tools 公共 MPI/布局/I/O/env/budget 与 pyqcu.torch.tools 专用数值工具；含 HDF5 写入路径表（就地写 vs 临时名+替换）、原子写契约与多线程/MPI 边界。 |

### C++ 后端（cpp/）

| 技能 | 用途 |
|---|---|
| `pyqcu-cpp-containers` | cpp/ 四个后端容器目录（cuda 真实现 + cann/dtk/maca 占位）的镜像结构与构建入口索引。 |
| `pyqcu-cpp-qcu` | cpp/cuda/qcu 主 C++ CUDA 后端：legacy/Strict MultiGrid、逐层 P/R/X/Y/Yhat、MATPC/DIRECT_PC、构建与显存不变量。含**外层 Krylov 决定 MG 成败**的 2×3 消融判据（fine-only × MG × BiCGStab/FGMRES/CA-GCR）、`_MG_MODE_CG_` fail-closed 的稠密谱依据（`γ5S` Hermitian 但不定）与每迭代代价分解。 |
| `pyqcu-multigrid` | MultiGrid setup 与 cache 的硬性要求：**同端 solve 必须用同端 cache 生成器**（CUDA/KUPL 走各自 `applyMultigridBuildNullVectorsQcu`，禁止用 torch builder 代打；transition ≥2 唯一走 `mg_transition` 管线——CUDA 上其默认调 C++ tagged transition builder `applyMultigridBuildTransitionStencilQcu`，Torch 探针为回退）；setup 慢是缺陷不是约束；2×3 消融是唯一有效的 MG 归因方法；三端 `--outer` 取值不同，当前 qcu-mg 默认配置为 `mg_best`（2026-12-18）。批量生产小节含历史 L24 批量记录（c64 cache、mu6/atol5e-10；非当前对齐最佳）、MRHS `--num-src` 4 自旋源实测（2.6× 作业墙钟）、two-stage 的 c64-MG 版、持久 V-cycle ABI（odd-half 约定）与块 BiCGStab 的发散负结果。 |
| `pyqcu-null-vec` | Legacy-MG null vector 的生成入口、`verify_nullvecs` 四重质量判据（`null_ratios`/`S_lambda_max`/`ortho_*`/`galerkin_rel_diff`）与调参结论：旧逐列逆迭代生成器（`build_schur_levels`，`inverse-iteration/2`）默认 `nv_iters=2, nv_tol=1e-2` 最优，加大 `nv_iters` 构建涨 32 倍而质量仅降 7%，收紧 `nv_tol` 反而退化（0.078→0.171）；2026-12-16 起原生 CUDA/KUPL 生产 builder 默认 `block-subspace/1`（mg_best `--nv-iters 3 --nv-tol 1e-2`），旧调参结论不可外推。含缓存 `nv_builder` 口径与 QCU↔QUDA 对照的已知缺口。 |
| `pyqcu-cpp-qcu-include` | cpp/cuda/qcu/include 的 28 个模板化 CUDA 头文件（含 boundary_phase/lattice_stout/multigrid_quda_setup/demux；lattice_sap 为实验原型）；define.h 镜像 params[58]、Strict 槽位和 pyqcu/cuda/define.py。 |
| `pyqcu-cpp-qcu-src` | cpp/cuda/qcu/src 的 37 个 .cu 启动/模板源，含 apply_multigrid_strict.cu 的 full-coarse/MATPC/R/P/fused FGMRES、apply_stout.cu、apply_multigrid_a*.cu 等。 |
| `pyqcu-cpp-qcu-python` | cpp/cuda/qcu/python 的 C API 边界：pyqcu.h（49 入口；KUPL 兼容 41）与 pyqcu/cuda/qcu 下 qcu_api.pxd/qcu.pxd（同 md5）、qcu.pyx/qcu.pyi（覆盖 49 入口）的同步。 |
| `pyqcu-cpp-qcu-logs` | cpp/cuda/qcu/logs **已于 2026-10-15 删除**（删除前仅 2 个已跟踪文件）；保留内容清单、删除依据与后端产物落点约定。 |

### 测试（pyqcu/testing/）

| 技能 | 用途 |
|---|---|
| `pyqcu-testing` | pyqcu.testing 非正式集成测试、正式 `pyqcu.test` 快速端口（31 个已声明、默认启用 30 个 tier 0 用例，Strict-MG 弃用用例需 `--include-deprecated`（含 2 个 QUDA 参考）与 `--lattice-size`/`--mass`/`--solver`/`--device` 等展开选项，`--mode` full-mode 台账与 HDF5 输入）、Strict MultiGrid tier 0/1/2 快速闸门、MPI/缓存/QIO/显存验证协议。 |
| `pyqcu-testing-python` | pyqcu/testing/python：纯 Python 算子/求解器主测试套件（conftest 入口 + 各 conftest.*.py 变体）；含四段式门面/扩展 helper 测试与 4-rank `new_facades_mpi.py` 综合门。 |
| `pyqcu-testing-cpu` | pyqcu/testing/cpu：纯 Python 后端的 CPU 专用测试。 |
| `pyqcu-testing-gpu` | pyqcu/testing/gpu：通用 GPU 测试占位。 |
| `pyqcu-testing-npu` | pyqcu/testing/npu：昇腾 NPU 测试（可用 force_use_npu 在 CPU 上测 NPU 路径）。 |
| `pyqcu-testing-dcu` | pyqcu/testing/dcu：AMD DCU / ROCm (HIP) 测试。 |
| `pyqcu-testing-profiler` | pyqcu/testing/profiler：torch.profiler 性能剖析，导出 Chrome trace 供 Perfetto 可视化。 |
| `pyqcu-testing-tilelang` | TileLang JIT 集成与历史性能锚点；旧 `pyqcu/testing/tilelang/` 目录已删除，当前使用真实 pytest node 或 `pyqcu.testing.test_matmul()`。 |
| `pyqcu-testing-data` | pyqcu/testing/data：测试验证参考 HDF5 文件（with_data=True 时使用），含生产 gauge/source HDF5 原子写契约与输入只读、`bad object header` 损坏排查、ones/random/point 源语义、文件字节≠dataset 字节、cache identity（file vs canonical）重签。 |
| `pyqcu-testing-qcu` | pyqcu/testing/qcu：经 Cython 桥测 C++ CUDA 后端；含按职责分类的多重网格性能基准套件、Strict 对照与集群作业模型/节点身份规则（`dsub -s`、`#DSUB -T` 秒、`testusers_rebuild` 上限、`dkill` 与 CLI 取消边界）。 |
| `pyqcu-qcu-single-tests` | pyqcu/testing/qcu 与 pyqcu/testing/quda 的 QCU/QUDA 单功能测试、PyTorch 参考校验和布局转换约定。 |
| `pyqcu-testing-pyquda` | pyqcu/testing/pyquda：PyQCU 与 PyQuda 双进程隔离对比套件——Wilson/Clover dslash、BiCGStab/CG 的结果与性能对比，含维度排布转换与归一化锚定。 |
| `pyqcu-testing-quda` | pyqcu/testing/quda：PyQCU vs QUDA 真实数值对照基线与判据（L24×64 c128/c64 Clover BiCGStab）、`compare_new_facades.py`（门面 QUDA 对照 PASS）、`benchmark_new_facades.py` 非回退基准与 `production_cuda_l24.py` L24 生产实测；含 fairness 前提、V spin-basis 换源+解、QUDA KAPPA 同标度、Laplacian ×6。 |

### 历史攻坚与日志

| 技能 | 用途 |
|---|---|
| `pyqcu-benchmark` | PyQCU 性能基准与 dev87 Strict MultiGrid/QUDA 公平计时、显存证据协议；含 profiler/解析/STREAM/solve 四级带宽口径、启动摊销、`hdf5_mpio_read=false` 与"不重测/超时只留 partial 输出"判据。 |
| `pyqcu-agent` | 子代理/模型调用的回退规则：模型名请求失败先重试一次，再换可用别名（本环境实测 `deepseek-flash` → `deepseek-v4.1-flash`），记录证据且不降低验收/资源纪律。 |
| `pyqcu-logs-debug` | logs/debug：逐轮调试/修复日志（fix-log*.md），完成后升级为 logs/fix-report-*.md；含失败定位法（traceback 分类 source/gauge、逐位对照实验、资产身份与备份核对、台账审计脚本组）。 |
| `pyqcu-logs-results` | logs/results：最终/剩余修复报告（权威记录）；含结论作废口径（机制+替代口径）、本次矩阵作废项与引用禁令、严重度清单交付规范。 |

### 交付与治理

> **`pyqcu-env-*` 是强制前置检查（见根 `AGENTS.md`「环境复用是强制前置检查」）。**
> 任何涉及原生后端、DCU/GPU、QUDA/PyQUDA、MPI 实测或外部数据集的任务，
> **动手前必须先读对应集群的 `pyqcu-env-*/SKILL.md`**。它们记录的是**已实测通过**的
> 环境。**禁止在未读之前宣称「环境阻塞」「设备不可用」「从未运行」**；
> 登录节点无 `/dev/kfd` 只表示设备不在登录节点，不等于 DCU 不可用。

| 技能 | 用途 |
|---|---|
| `pyqcu-three-backend-parity` | **硬性约定**：CUDA/DCU、KUPL、Torch 三端在每个阶段结束前进度统一；互相做同输入交叉验证；优势实现共享、劣势实现互查；某一端环境缺失时仍推进该端代码，但必须在源文件 docstring/阶段报告/任务书三处标记“未交叉验证”。含四态词表、必备验证矩阵、数值/性能判据、4-rank 小格综合门与 CUDA L24 生产实测口径。 |
| `pyqcu-docs` | PyQCU 正式文档导航与技能化提取：文档职责/生命周期、领域主责映射、稳定命令与来源边界。 |
| `pyqcu-update` | skills/docs/注释/ABI 存根的查缺补漏与纠错审计：计数与清单用命令核验、默认值/协议逐项回源码、历史结论标注生成器与配置窗口、修复 pxd/pyi/测试漂移、保持技能结构契约与审计闭环。 |
| `pyqcu-env-bscc` | BSCC 集群（paraai 节点 / A100-PCIE-40GB / bscc-v20261015）环境复现：模块集、`QUDA_INSTALL` 钉选、PyQUDA 0.10.54 源码安装与精度位冲突、sbatch 模板与 5/10 分钟看门狗、登录节点资源纪律。 |
| `pyqcu-env-ac9r` | AC9R 集群（xahdtest / Hygon DCU Z100SM / gfx906 / DTK 25.04.2）环境复现：DTK 版本切换陷阱、QUDA 源码 HIP 构建、PyQUDA 扩展构建与 torch-HIP 后端绑定、sbatch 模板与 5/10 分钟看门狗、登录节点资源纪律。 |
| `pyqcu-env-kunshan` | 昆山超算（SCNet 华东一区 / kshdnormal / Hygon DCU Z100SM / DTK 25.04.4）环境复现：PyQUDA 0.10.51 + QUDA 1.1.0 共享安装、PyQCU 双解释器隔离（py3.9 cupy vs py3.8 DTK torch）、`install.sh dcu` 的 pyproject license 缺陷与 make-dcu + 手工 Cython 桥、一卡一 rank 作业模板、c64/c128 精度路径与资源纪律；`references/quda-dcu-full-build.md` 记录 scidac 满血 QUDA/DCU 构建脚本、CMake 选项、3 个 HIP 补丁、DTK 25.04.4 vs 26.04 cache 陷阱与 double-MG 边界。 |
| `pyqcu-env-nsls` | NSLS 鲲鹏集群（10.44.9.4 / login05 / cn120xx / q_hpcapp / Kunpeng-920 aarch64 / HMPI 25.2.1）环境复现：LX2 `dsub -s` 提交与 task model、**登录节点 4 域×32 CPU 与计算节点 16 域×38 CPU + 16 个 HBM 域**的区别、调度器/MPI/KUPL 三层节点与内存绑定的实测语义（`--bind-to` 才是开关、`-R cpu=` 不裁剪 cpuset、`local+16` 的 distance 依据）、`KUPL_OMP_THREADS` 切片上限、torch 1.12.1 复数 `vdot`/节点本地 `/tmp` 等陷阱、探针与作业模板。 |
| `pyqcu-form` | PyQCU 命名、目录、文档/日志/数据/测试布局与 Git 交付格式治理；含本地例外审计。 |
| `pyqcu-tag` | Git stab/dev/bug/test 标签管理、历史 follow 链校验与合法并行分支识别。 |
| `pyqcu-md-tex-sync` | Markdown 唯一源、LaTeX 派生源与 XeLaTeX PDF 的同源生成；全文源快照、全附件 SHA256 清册、幂等哈希同步与全页渲染闸门。 |
| `pyqcu-report` | PyQCU 中文科研汇报：横版 16:9 Beamer、竖版完整讲稿、PPTX、报告原图提取、公式/算法/图表编号与全页版式验收。 |
| `pyqcu-pypi-release` | PyPI 发行链路：只发 sdist 的打包契约、版本同步与原生库落位、发布门与干净环境复验、Project links 与 RTD/三端镜像交接。 |
