---
name: pyqcu-three-backend-parity
description: 当任务涉及 CUDA/DCU、KUPL、Torch 三端 PyQCU 的功能对齐、阶段性验收、交叉验证、把某一端的实现或优化移植到另两端、或在某一端运行环境缺失时仍要推进该端代码时使用。
---
# 三端进度统一与交叉验证（本库硬性约定）

PyQCU 的三个执行层是同一物理库的三个实现：C++ CUDA/DCU
（`cpp/cuda/qcu` + `pyqcu/cuda`）、独立 C++ KUPL CPU（`cpp/kupl/qcu` +
`pyqcu/kupl`）、Torch/CANN（`pyqcu/torch`）。用户约定（2026-12-08 01:29）
把下面五条定为**硬性规则**，不是建议。

## 五条硬性规则

1. **阶段进度统一**：每个阶段性任务结束前，三端必须处于同一功能进度。
   任何一端先落地的能力（新求解器、新参数、新边界/精度语义、新缓存格式、
   新 ABI 入口），必须在同一阶段内补齐到另两端；不能补齐的，在任务书
   能力矩阵里写成“未实现”，不能留空或默认。
2. **互相交叉验证**：任一端的新实现，必须至少用另一端做**同输入**交叉
   验证（同一 gauge、同一 source、同一 mass/csw/边界相位/容差）。优先用
   `python -m pyqcu.test --only <tag> --lattice-size ... --backend ...`
   产出证据；不得只在本端自测就宣称正确。
3. **优势实现共享**：任一端实测更快的实现（内核、内存布局、NUMA 绑定、
   autotune、混合精度配方、MRHS 共享 setup 等），必须移植或等价复现到
   另两端，并在任务书记录三端各自墙钟与硬件身份。
4. **劣势实现互查**：任一端更慢、更多迭代、更大残差或出现退化时，三端
   共同定位根因；禁止用本端 workaround 掩盖跨端差异，禁止把“这一端就是
   慢”当结论。已知例子：Torch `LegacyMultigrid` 缺边界相位导致 0.444
   假解；KUPL `kupl/dslash/clover` 参考未传相位导致 1.928 假失败；Torch
   批量 matvec 在 CPU 上是 B 倍浮点而不是加速。
5. **环境缺失也必须推进**：即使某一端运行环境缺失（例如 CUDA/DCU 的
   GPU 不可用、QUDA 未编译），该端的代码、ABI、文档、测试入口仍要在同一
   阶段内推进，并做登录节点可做的检查（编译、`bash -n`、import、单测的
   纯逻辑部分）。但该端所有新增实现必须显式标记 **“未交叉验证”**，直到
   真实设备/另一端验证完成。**禁止**用“环境缺失”停止该端进度，也禁止
   把未验证实现写成“等价/已通过”。

## 状态标记（唯一词表）

| 标记 | 含义 | 允许的结论 |
|---|---|---|
| `已交叉验证` | 至少两端同输入跑通，带独立真残差/逐位或容差证据 | 可宣称正确性 |
| `未交叉验证` | 代码已落地，但只有本端自测或只做了编译/import 检查 | 只能写“实现完成，未验证” |
| `未实现` | 该端没有对应能力（含显式 fail-closed） | 必须写清拒绝信息 |
| `环境缺失` | 该端本轮无法运行（设备/库/分区） | 只能写“未验证”，不得写“不可用” |

任务书能力矩阵的列固定为 `CUDA/DCU | KUPL | Torch`，每格必须落上述
四个标记之一，并在备注里给证据路径（`pyqcu.test` 行、日志、命令）。

## 每个阶段的最小交付

1. **能力矩阵**：feature × backend，四态标记（见上）。
2. **交叉验证证据**：同一输入身份的 SHA256（gauge/source）、参数、容差、
   独立重算的真残差；至少覆盖本阶段改动的功能。
3. **优势/劣势条目**：谁更快/更慢、为什么、移植到哪一端、下一步。
4. **未交叉验证清单**：明确列出，附恢复后第一个要跑的命令。
5. **技能/文档同步**：本技能与相关 `pyqcu-*` 技能、`docs/**`、任务书
   同一阶段更新；不得只写在会话里。

## 必备交叉验证行

| 功能 | 最小验证 |
|---|---|
| Wilson dslash（c64/c128，周期/四方向相位） | `pyqcu.test` dslash 用例，逐位或 ≤1e-12 |
| Clover dslash | 同上；注意参考链必须传边界相位 |
| stout smear | 同 gauge，c128 ≤1e-12、c64 按舍入 |
| 3D Laplacian（含相位语义） | 同 gauge/源；KUPL 不读相位是已知边界 |
| Laplacian 本征对 | 同 gauge，λ/矢量/残差 |
| BiCGStab / CG | 同 gauge/源/容差，解差与独立真残差 |
| Legacy MG（levels 1/2） | 同 cache 身份，迭代/真残差/解差 |
| Strict MG | 同 variant/参数；多 rank 看 coarse halo |
| 两段式（c64→c128） | 两阶段容差、独立真残差、墙钟 |
| 逐层/内核级混合精度 | 外层/粗层/细层 dtype、真残差不变、墙钟 |
| MRHS | batch 或共享 setup 的墙钟、逐 RHS 真残差 |
| 边界相位（四方向） | 每方向翻转的 dslash/求解一致性 |
| MPI 1/2/4 rank | `--lattice-grid` 或 MPI 套件；SKIP 不等于 PASS |

## 数值与性能判据

- **正确性**：算子级逐位最好；否则 c128 相对 ≤1e-12、c64 按舍入放大；
  求解级解差在容差量级（已实测 c128 ~3e-8、c64 ~6e-6），必须与容差一起报。
- **真残差**：一律独立重算 `‖A x − b‖/‖b‖`，不得用求解器自报递推残差。
- **墙钟**：必须写硬件/环境身份（GPU 型号/compute_cap/驱动、CPU/核数/
  NUMA、`OMP_NUM_THREADS`、编译架构、库 SHA256）。身份不全的数字只能
  标“不可比”，不得据此宣称加速或回退。
- **SKIP**：`status=SKIP` 一律不得进入对照表或“两后端相当”的结论。

## 环境缺失时的推进模板

1. 写代码 + ABI/pxd/pyqcu.h 同步（若新增入口）。
2. 登录节点做：`bash -n`、Python import、纯逻辑单测、必要时 `-j8` 编译
   （不得重建正在被作业消费的 `libqcu.so`）。
3. 在三处标记 `未交叉验证`：源文件 docstring、阶段报告、任务书能力矩阵。
4. 在任务书写恢复后的第一条验证命令（作业模板 + `--only` 用例）。
5. 设备恢复后先跑该命令，通过后把标记改为 `已交叉验证` 并补证据。

## 当前状态（2026-12-08 01:30 快照；2026-12-18 校正下列行）

| 能力 | CUDA/DCU | KUPL | Torch |
|---|---|---|---|
| dslash（Wilson/Clover） | 已交叉验证（c06r2n07 正式端口，参考由 Torch 计算，c64 relative_error 3.33e-7） | 已交叉验证 | 已交叉验证 |
| BiCGStab/CG 求解 | 已交叉验证（c06r2n07：cuda/solve/bistabcg 相对残差 2.02e-5，参考为 torch） | 已交叉验证（1.54e-7 / 25 次） | 已交叉验证 |
| stout（单 rank） | 已交叉验证（`cuda/smear/stout` 正式门 4.19e-07） | 已交叉验证 | 已交叉验证 |
| stout（多 rank 分域） | 已实测（逐轴 face 交换 ghost patch；2/4 rank × c64/c128 × nstep 1/2 × dir_ignore 4/0 与串行 CUDA 逐位 0.0，2026-12-08） | 已交叉验证 | 已交叉验证 |
| Legacy MG levels=1 | 已实测（L32 生产；c06r2n07 8³×16 c64 92 次/0.0613 s，独立 torch 参考残差 1.12e-6 PASS） | 已交叉验证（c128 解差 ~3e-8） | 已交叉验证 |
| 逐层混合精度（粗层 c64） | 已实现并实测（`coarse-c64` + `PYQCU_MG_FINE64=1`；`mg_best c128` 默认自动开启，AC9R 见 `logs/v202612172050.txt`） | 已实现并实测（`--mixed-coarse` + `PYQCU_MG_FINE64=1`；NSLS L24 4-rank PASS，见 `pyqcu-kupl/references/l24-mg-success-20261218.md`） | 部分（full-field 可；parity 多层已修复（两层/三层实测）） |
| 真混合精度（c128 外层 + c64 MG 预条件） | 已实现并实测（G9 细层 c64/coarse-c64 + G40 standalone mixed 支持多 rank；见 `pyqcu-cuda`、`pyqcu-multigrid`） | 已实现并实测（两段式已与 Torch 同输入交叉验证，6³×12 解差 1.07e-7；mixed-coarse/fine64 见 `pyqcu-kupl`） | 已实测 **1.17×/1.55×**（8³×16，配对中位数；固定 V-cycle 无收益，自适应 cycle 预条件） |
| MRHS 批量 | CUDA c128 两层混合层级融合 `applyCloverMultigridMultiRhsQcu` / standalone `applyCloverBistabCgMultiRhsQcu`；其余配置逐源回退（2026-12-21 L8/L16 三端一致） | KUPL 单 rank 同精度原生融合 `applyCloverMultigridMultiRhsQcu`（两层 FGMRES/MR）与 `applyCloverBistabCgMultiRhsQcu`；其余逐源回退（2026-12-21 L8/L16 三端一致） | 根 `pyqcu.mrhs`：Torch full/parity/mixed/FGMRES + 批量 Torch 算子/Krylov（`native_multi_rhs_kernel=False`）；L8/L16 三端一致 |
| mu_post 后平滑（bits 16..23） | 支持（CUDA apply_mg_prec） | 已实现（8³×16 c64 **~2.4×**，G15） | — |
| MRHS 共享 setup | 未交叉验证（架构同构，待设备） | 已交叉验证（同 gauge/源、atol 1e-9，与 Torch 解差 3.5–4.5e-8；独立加速 1.86×） | 已交叉验证（真实 Dirac，4⁴×8 B=4 **1.84×**，逐位一致；多 rank 批量 G3 2-rank 1.35e-15） |
| Strict MG | 单 rank 已实测；**多 rank 已实测**（c64 1/2/4 rank 真残差 6.53/6.76/6.00e-07、迭代 25/27/28；c128 2 rank 5.64e-07，2026-12-08） | 测试入口覆盖 1/2/4-rank 与 c64/c128（`pyqcu/testing/kupl/test_strict.py`，见 `pyqcu-kupl`） | 单 rank 已实测；staggered/KD 未实现 |
| Laplacian 相位 | 已实测；未同输入交叉验证（设备缺失） | 已交叉验证（5 组相位 vs torch 参考逐位 0.0，G22 已修复） | 已交叉验证 |
| Laplacian eigen | 已交叉验证（1/2 rank） | 已交叉验证 | 已交叉验证 |

> 本表是 2026-12-08 快照；2026-12-18 已校正逐层混合精度、真混合精度与 KUPL Strict
> 行（见各领域技能与 `logs/v202612172050.txt`、`pyqcu-kupl/references/l24-mg-success-20261218.md`
> 等证据）。其余行仍是历史快照，每次阶段结束按规则 1–5 更新；当前缺口与配置以
> `pyqcu-multigrid`、`pyqcu-cuda`、`pyqcu-kupl`、`pyqcu-solver` 与最新任务书为准，
> 不再以旧 `logs/v20261208.txt` 为唯一口径。

## 2026-12-20 新门面三端一致性

`pyqcu.matvec`、`pyqcu.laplace_matvec`、`pyqcu.laplace_eigen`、`pyqcu.stout_smear`
三端（torch/cuda/kupl）在同输入 8³×16 c128 上与 QUDA / 彼此一致：stout 三端对 QUDA
rel ~`1.07e-14`；matvec 三端对 QUDA ~`6e-16`；laplace 三端对 QUDA `6M` ~`1e-16`；
laplace_eigen 三端本征值一致、QUDA `laplace3d` 本征值×6 相对差 `2.2e-13`、QUDA 算子
残差 `4.4e-16`。KUPL 新增 `applyCloverDiracQcu` 薄包装（复用 `LatticeSet::clover_full_apply`，
无新 kernel），ABI 42 符号、10 CUDA-only；`pyqcu/testing/kupl/check_abi.py` 与
`test_kupl_python.py::test_kupl_exports_the_complete_qcu_symbol_set` 已同步。证据
`data/tmp/new-facades-compare/comparison.json`、`logs/v20261220.txt`。

## 2026-12-21：Torch/KUPL 批量 mrhs 补全与 L8/L16 三端一致性

- 代码：Torch 新增 `pyqcu/torch/solver/_legacy_batch.py`（批量 Legacy-MG 的
  `matvec_batch`、restrict/prolong/33-stencil/MR/批量 BiCGStab/FGMRES、混合精度
  `mixed_bistabcg_batch`），报告 `fused_multi_rhs_kernel=True`、
  `native_multi_rhs_kernel=False`、`batch_kernel_granularity="batched_torch_operator_krylov"`；
  KUPL 新增原生 `cpp/kupl/qcu/src/lattice_mrhs_batch.cpp` 与四个 ABI 入口
  （`applyCloverBistabCgMultiRhsQcu`、`applyCloverMultigridPreconditionerInitQcu`/
  `EndQcu`、`applyCloverMultigridMultiRhsQcu`），KUPL 符号 46、CUDA-only 6。
  修复 `_init_native` KUPL odd-Schur layout 槽位与 CUDA 单 rank coarse-c64 资产
  构建分支；冻结哈希：CUDA `1f64cd47…`、KUPL `121d5ba4…`。
- 一致性口径：L8 `8x8x8x16`、L16 `16x16x16x32`，单 rank、batch=2、2 源、
  c128、mass 0.05、csw 1.0、atol 1e-6、`t_boundary=-1`，MG 两层
  FGMRES/MR（mu0/post20）与 standalone c128 BiCGStab 两模式，严格 SU(3)
  det=+1 规范场（不要把边界链接乘 `-1` 变成 det=-1，CUDA `get_u` 会按 det=1
  重建第三行；反周期只走 boundary-phase 字）。
  * L8 MG：iterations CUDA/Torch/KUPL = [1,1]/[2,2]/[1,1]；CUDA vs Torch
    `rel_l2` 1.51e-10/1.55e-10，CUDA vs KUPL 1.89e-10/1.92e-10；
  * L8 standalone：iters [6,6]/[21,21]/[7,8]；CUDA vs Torch 1.34e-6/1.45e-6，
    CUDA vs KUPL 1.79e-7/1.90e-7（Torch vs KUPL 1.40e-6/1.40e-6）；
  * L16 MG：iters [1,1]/[2,2]/[1,1]；CUDA vs Torch 1.50e-10/1.50e-10，
    CUDA vs KUPL 1.88e-10/1.87e-10；
  * L16 standalone：iters [6,6]/[21,21]/[7,7]；CUDA vs Torch 1.38e-6/1.47e-6，
    CUDA vs KUPL 1.02e-7/1.78e-7（Torch vs KUPL 1.40e-6/1.42e-6）。
    所有报告 `converged=True`，残差 <=1e-6；非生产性能结论。
- 资源：有效 L8 作业 76274094（1 node/1 task/4 CPU/1 DCU，Elapsed 00:00:23），
  有效 L16 作业 76274132（同资源，Elapsed 00:17:12）；无效 U(3)/det=-1 诊断作业
  76273758/76273883/76273956 结果弃用。详细证据 `logs/v20261221.txt` §15。

## 2026-12-20 更新：4-rank 小格门与 CUDA 生产实测口径

- 4-rank 综合门 `pyqcu/testing/python/new_facades_mpi.py`（作业 76190161，grid4
  2x2x1x1 / grid3 2x2x1）：stout/matvec/laplace_matvec/laplace_eigen 三端 + mrhs torch
  + 7 项根 helper 多 rank 检查全部 PASS；CUDA matvec 相对 serial torch ~2e-16。
- 资源口径（用户 2026-12-20 指示）：AC9R 上 torch-qcu/kupl-qcu 以多 rank 小格正确性
  通过 + 基本性能不异常为准；**cuda-qcu 必须生产规模实测**（L24x64 真 LIME，
  `pyqcu/testing/quda/production_cuda_l24.py`，4 rank/grid 2x2x1x1，严格 timeout）。
  L24 Torch `pyqcu.mrhs` 长作业 76188507 首源 1139.9 s/residual 4.82e-9 后按机时额度
  指示取消，不冒充完整 L24 perambulator 结果。

## 2026-12-22 同步状态与缺口

- **要求（用户明确）**：Torch-qcu 与 KUPL-qcu 必须与 CUDA-qcu **完全同步且高性能**；
  L8/L16 快速测试只是快速迭代开发的正确性小门，不是最终验收状态。
- **剩余未同步**：1 个 CUDA-only ABI（`applyMultigridBuildTransitionStencilQcu`）；
  2026-12-22 已在 KUPL 实现 `applyMultigridPhysicalProlongQcu`／
  `applyMultigridPhysicalRestrictQcu`／`applyMultigridACoarseSolveQcu`／
  `applyCloverMultigridGroupSolveQcu`／`applyCloverMultigridPreconditionerQcu`
  （KUPL 46→51 符号，`check_abi.py` PASS 51/1，`test_kupl_multigrid_a.py` 通过）；Torch 无原生融合 mrhs 内核
  （`native_multi_rhs_kernel=False`）且 MG setup 远慢（L16 init 344 s vs KUPL
  117 s vs CUDA 3.8 s）；KUPL 融合 mrhs 仅单 rank 同精度；KUPL 4-rank MG L8/L16
  探针 PASS（独立残差 6.86e-8/9.85e-8、gate0，作业 76318446/76320021；旧 coarse
  NaN 76244735 未复现）；Torch/KUPL 缺生产级（L24/L32 48-src）对照。
- **L32 4-rank 生产（0.4.0，2026-12-22）**：默认 MG solve 187.456 s、best-MG
  （`fgmres-mu10`）166.915 s、混合精度 BiCGStab 475.194 s、tuned QUDA MG
  `--mrhs 1` invert 697.550 s；CPU 对照全 PASS（`logs/v20261222.txt` §2.6/§11）。
- 详见 `logs/v20261222.txt` §11；后续按任务链 C 补齐。
