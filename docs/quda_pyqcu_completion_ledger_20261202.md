# QUDA / PyQCU 功能完成度台账（2026-12-02）

本台账是 **2026-12-02 大型长期任务的可审计矩阵**：把 5 个功能面 × 3 个后端 × 2 个精度
× MPI 拓扑展开成 60 个格子，每格给一个状态和一个可回溯的证据锚点。

它不是结论文档，不替代源码核对报告
[`quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md`](quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md)
（下称「对照分析」）——那份文档回答「QUDA 怎么做的、PyQCU 差在哪」，
本台账回答「**PyQCU 这边到底测过没有**」。

> 时点证据：本文件反映 2026-12-02 23:xx 的工作树状态，未打 tag。
> 数字全部来自仓库内脚本的实际运行输出或对照分析已确证的条文；**没有任何估计值**。

> ## 🔄 2026-12-04 更新（**当前状态以本注记与正文「12-04 更新」标注为准**）
>
> 更新时点 `2026-12-04`，新增实测均在 AC9R 计算节点作业内完成。主要变化：
>
> 1. **正式 `pyqcu.test` 的 QUDA tier-0 两档精度 PASS**：`quda/solve/bistabcg` +
>    `quda/dslash/wilson`，`--lattice-size 8 8 8 16 --mass 0.17`。c128 solve
>    `6.51e-09`/30 it、dslash `2.15e-16`；c64 solve `4.18e-05`/16 it、dslash
>    `8.37e-07`；两批 `overall PASS`。QUDA child 统一用 `QUDA_KAPPA_NORMALIZATION`、
>    `mass=1/(2κ)−4`，**没有** `(m+4)`/`2κ` 后处理；AC9R 上正式用例必须直接在
>    batch step 运行，不能把父进程包进 `srun`（嵌套 child 挂起）。证据：
>    `data/tmp/quda-cases-nosrun/cases_{c128,c64}.json`、`logs/v202612041036.txt`。
> 2. **QCU↔QUDA 24³×64 c128 同输入矩阵 1/2/4 rank 全绿**：
>    `data/tmp/cuda-quda-matrix/summary.json` → `status=PASS, all_gates_pass=true`；
>    QCU 18/19/19 it、独立残差 `4.697e-7/5.710e-7/4.366e-7`；QUDA 17 it、
>    `6.766e-7`；设备 UUID 全匹配。证据：`logs/v202612040526.txt`。
> 3. **12-02 的 `solution_vs_quda.rel_diff=0.7316` 根因已定**：QUDA 内核自旋基为
>    `{γx,−γy,γz,γ5}`，需对**源与解同时**施加实正交 S；只换解的
>    `0.7316/0.6229` 是假阴性，**不是归一化问题**。变换后 `6.766e-7`（矩阵）/
>    `7.6e-9`（t_dir）。证据：`skills/pyqcu-testing-pyquda/SKILL.md` 的 t_dir 节、
>    `data/tmp/quda-pyqcu/t_dir_V_correct.json`。
> 4. **Laplacian adapter 多 rank grid 已修**：每次调用刷新 `_GRID_*`/`_NODE_*`，
>    t 因子折入 x；2 rank KUPL vs 1 rank gather `max|diff|=3.55e-15`、
>    `rel=6.93e-17`。证据：`logs/v20261204053806.txt`。
> 5. **CUDA 多 rank 边界相位（t 方向）已接线并实测**：V1 phase ±1 × grid 1/2 全 PASS
>    （c64，由 `QCU_BOUNDARY_PHASE` 激活，native vs torch `1.21e-6`–`1.23e-6`；
>    2 rank vs 1 rank `5.2e-8`）；正式 `cuda/dslash/wilson` 单 rank PASS `3.33e-7`。
>    **x/y/z 空间方向反周期未测**。证据：`logs/v202612040437.txt`、
>    `data/tmp/v1/summary.json`。
> 6. **F4 t 方向与 QUDA `t_boundary=±1` 闭环**：源+解 S 变换后 `2.76e-16`；
>    相位效应 `0.2488343806847257` vs `0.2488343806847258`（旧 `rel=0.866`
>    是缺 S 的假阴性）。该闭环覆盖 `csw=0` 的 hop-only dslash，**Clover+反周期未接**。
>    证据：`logs/v202612041130.txt`。
>
> **历史口径**：本文件标题（2026-12-02）与 §1–§8 中未标注「12-04 更新」的原文、
> 以及 §2/§8.2 的 60 格统计，仍是 **2026-12-02/03 快照**；12-04 只逐条更新有实测的
> 条目，**不重算历史计数**。未在 12-04 复测的格子保持原历史状态，不得读成 12-04 PASS。

> ## ⚠ 2026-12-03 00:45–01:10 逐格复核（**2026-12-03 历史快照**）
>
> 本次复核把每个可验证格重新跑过一遍，**改写了 12 个格**，并推翻 3 条旧判断：
>
> 1. **KUPL stout 不是「缺失」，而是 PASS**：`cpp/kupl/qcu/src/lattice_stout.cpp`（12-02 23:25）
>    已修 aliasing，`libqcu.so` 于 23:27 重建并导出 `applyStoutSmearQcu`；
>    `test_kupl_stout.py --skip-real` → **127 断言 / 123 PASS / 4 FAIL**，4 条 FAIL
>    全是不动点断言写错（与 torch 侧逐位同值），不是 KUPL 缺陷。
> 2. **CUDA `libqcu.so` 已产出**（`data/build/cuda-qcu-dcu/libqcu.so`，12-03 00:56，
>    16,154,208 B，154 个 `T` 符号，含 `applyLaplacianQcu`），Cython 桥
>    `pyqcu/cuda/qcu.cpython-310-x86_64-linux-gnu.so` 亦已构建。所以 CUDA 列
>    **从「缺失」升级为「部分/阻塞」**——但**本机无设备**，仍无一格实测。
> 3. **`laplacian_matvec(backend='kupl')` 仍然不可用**：`__getattr__` 白名单已被
>    `_laplacian.py:158` 的 `from pyqcu.kupl import qcu as native` 绕过，
>    但**卡在更下一层**——`applyInitQcu has not initialized this set_ptrs` →
>    `MPI_Abort`（c64/c128、加符号 shim 后同样失败）。见 §8.3。
>
> **§1–§7 保留为 12-02 的历史快照**（用于追溯当时的判定依据），
> 新增的 §8 是本次复核的权威矩阵、缺口优先级与不可核实项。

---

## 0. 口径

### 0.1 四个状态（互斥，必须选一个）

| 状态 | 判据 | 反例（不能这么标） |
|---|---|---|
| `PASS` | **本轮或本任务内有实际运行输出**，且判据被满足。证据列必须给出脚本路径 + 关键数字 | 代码写好了、看起来对 → 不能标 PASS |
| `缺失` | 该后端/该精度上**能力根本不存在**：没有 kernel、没有 ABI 导出、没有 Python 绑定，或门面**显式拒绝** | 有 C++ 源码但没导出符号 → 标 `缺失`（不可调用就是不存在） |
| `环境阻塞` | 能力**已实现**，但本轮所需的设备/作业未就位，且未提交作业 | 登录节点没有 `/dev/kfd` **不等于** DCU 不可用（见 `skills/pyqcu-env-ac9r/SKILL.md`）；只有「没提交作业」才是阻塞 |
| `未验证` | 代码路径存在，但**没有实测证据**；或实测只覆盖了别的精度/别的 MPI 拓扑 | 「应该能跑」「和 c64 同理」→ 一律 `未验证` |

`环境阻塞` 与 `未验证` 的区别只在**下一步动作**：前者要提交作业，后者要写/跑测试。

### 0.2 3 个后端与 2 个精度的定义

| 维度 | 取值 | 说明 |
|---|---|---|
| 后端 | `torch` | `pyqcu/torch/**` + `pyqcu/**` 的纯 Python 路径；含 `pyqcu.cann`（NPU）兼容层 |
| | `cuda` | `cpp/cuda/qcu`（`libqcu.so`）+ Cython `pyqcu/cuda/qcu`；**本机无设备，只能 sbatch** |
| | `kupl` | `cpp/kupl/qcu`（CPU/MPI+OpenMP）+ ctypes `pyqcu/kupl/qcu.py`；**本机已构建**：`cpp/kupl/qcu/libqcu.so → build/libqcu.so` |
| 精度 | `c64` | `complex64` / 单精度 |
| | `c128` | `complex128` / 双精度 |

`torch` 列的「后端」在本台账里还承担一个额外角色：`_laplacian.py` 与
`laplacian_eigenpairs` 的 `backend="reference"` 就是 torch 侧实现。

### 0.3 MPI 列的定义

| 列 | 含义 |
|---|---|
| `1 rank` | `mpi_size == 1`（或纯串行） |
| `多 rank` | `mpi_size >= 2`。**注意**：Lanczos 的 `多 rank` 分 `replicated`（每 rank 整格副本）与域分解两种，两者不等价，见 F3 |

---

## 1. 矩阵

### F1 — stout smearing（含 `dir_ignore` 空间 3D 模式）

关键代码：`pyqcu/torch/smear/_stout.py:13`（`dir_ignore=4` 默认）、`:159-172`（NPU parity 三分支）；
防复发门 `pyqcu/testing/npu/conftest.py:33-68`（`_check_stout_npu_parity`）。

| 后端 | 精度 | 1 rank | 多 rank | 证据 |
|---|---|---|---|---|
| `torch` | c64 | **PASS** | 未验证 | `data/tmp/quda-pyqcu/test_dir_ignore.py` → `RESULT: ALL PASS`，**52 条 `[PASS]` / 双零 `[FAIL]`**（2026-12-02 复跑，exit=0）；`verify_fix.py` 6 组 `max|NPU−标准| = 0.000e+00`；幺正偏差 3.58e-07–8.35e-07（fp32 舍入水平） |
| `torch` | c128 | 未验证 | 未验证 | 上述两个脚本都在 `complex64` 上跑（`verify_fix.py:11` 收尾 `.to(torch.complex64)`；`test_dir_ignore.py` 布局注释写明 c64）。**c128 stout 无实测** |
| `cuda` | c64 | 缺失 | 缺失 | `grep -rli stout cpp/` 只命中 `cpp/kupl/qcu/src/lattice_stout.cpp`，**CUDA 无 stout kernel**；`pyqcu/cuda/*.py` 无 stout 绑定 |
| `cuda` | c128 | 缺失 | 缺失 | 同上 |
| `kupl` | c64 | **PASS** | 未验证 | `data/tmp/quda-pyqcu/test_kupl_stout.py --skip-real` → **127 条断言，123 PASS / 4 FAIL**。KUPL-vs-torch 等价性 **24/24 PASS**：c64 的 `rel_err_kupl_vs_torch` 在 `7.466e-08`–`1.740e-07`（`dir_ignore` 3/4 × `nstep` 1/2 × `rho` 0.12/0.2 × 方阵 `4⁴` 与长方阵 `6×4×4×4`）。通道已完整接通：`nm -D libqcu.so` 有 `applyStoutSmearQcu`、`pyqcu/kupl/qcu.py:93` 有 ctypes 签名、`:339` 有门面、`CMakeLists.txt:31` 编入 `src/apply_stout.cpp` |
| `kupl` | c128 | **PASS** | 未验证 | 同一脚本的 c128 组 **8/8 PASS**，`rel_err_kupl_vs_torch` 在 `1.402e-16`–`3.230e-16`（双精度舍入水平，比 c64 好 9 个数量级） |

> **`kupl` stout 的 4 条 FAIL 是什么**：全部是 `homogeneous dir_ignore={4,3} nstep={1,2}` 的
> `identity_link_fixed_point` 断言（实测 `3.333e-01` / `5.556e-01`，闸门 `1e-12`）。
> 这不是 KUPL 的缺陷——**同一断言在 `torch` 侧给出逐位相同的数值**
> （`stout_smear(U=I, rho=0.12)`：`dir_ignore=4` → `3.333e-01/5.556e-01`，
> `dir_ignore=3` → `3.333e-01/5.556e-01`，2026-12-02 实测）。真正的根因在测试期望：
> 均匀 `U=I` 场下每个 staple 是 `3·I`（`dir_ignore=4`）或 `2·I`（`dir_ignore=3`），
> `Q = rho·Stap·U†` 去迹后仍非零，所以 **`U=I` 在 `nstep>=1` 时不是 stout 的不动点**。
> 该断言应改为"与 torch 逐位一致"或改用真正的不动点（`rho=0`）。

> **多 rank 为什么是未验证而不是 PASS**：`test_dir_ignore.py` 与 `verify_fix.py` 都是单进程
> 调用 `stout_smear(...)`；`_stout.py:37-75` 的 `support_parallel` MPI Sendrecv halo 分支
> **被这两个脚本绕过了**。halo 正确性另有历史 BUGFIX 记录，但今天没有重跑。

### F2 — Laplacian matvec 适配器

关键代码：`pyqcu/torch/tools/_laplacian.py:106`（`laplacian_matvec(x, backend=..., gauge=...)`）、
`:61`（`laplacian_reference_matvec`）；`backend` 只接受 `reference` / `cuda` / `kupl`（`:133-134`）。

| 后端 | 精度 | 1 rank | 多 rank | 证据 |
|---|---|---|---|---|
| `torch`（`reference`） | c64 | **PASS** | 未验证 | `data/tmp/quda-pyqcu/test_laplacian_adapter.py` V1–V7：与库内 `laplace_ref` 一致 `rel=1.03e-07`；常数色向量＝精确零模 `norm=0.000e+00`；厄米性 `3.41e-05`；空间反周期生效 `max|diff|=6.15e+00`；t 相位不影响 3D 算符 `max|diff|=0`；非法相位 `[2,1,1,1]` 被拒。**全部 `complex64`**（`:8,27,33`） |
| `torch`（`reference`） | c128 | 未验证 | 未验证 | 无 c128 实测；`_proto_kupl.py` 支持 `c128` 入参但只测 kupl，不讲 reference |
| `cuda` | c64 | 环境阻塞 | 环境阻塞 | 代码路径存在（`_laplacian.py:151-158` 走 `pyqcu.cuda.qcu.applyLaplacianQcu`，Cython 绑定 `pyqcu/cuda/qcu/qcu.pyx:197-205`）；本机登录节点 `nvidia-smi` 不存在、`/dev/kfd` 不存在，**本轮未提交 DCU 作业** |
| `cuda` | c128 | 环境阻塞 | 环境阻塞 | 同上；`_proto_kupl.py` 的 `c128` 分支只覆盖 kupl |
| `kupl` | c64 | 未验证 | 未验证 | KUPL 库**已构建**且有 `applyLaplacianQcu` 导出（`nm -D` 命中）；`data/tmp/quda-pyqcu/_proto_kupl.py` 是现成探针（`QcuRuntime.from_lattice(..., plan=_SET_PLAN_N_2_)` + `params[_LAT_T_]=1`），**本轮未运行** |
| `kupl` | c128 | 未验证 | 未验证 | 同上 |

> **多 rank 的语义**：`reference` 后端用 `torch.roll`，不做 halo；多 rank 下每 rank 必须持
> 完整格点（replicated），否则结果无意义。`cuda`/`kupl` 的
> `LatticeLaplacian::run_mpi`（`cpp/cuda/qcu/include/lattice_laplacian.h:11`）自带
> `MPI_Sendrecv` halo，**理论上支持域分解**，但本轮无任何多 rank 实测。

### F3 — Laplacian 特征向量（`laplacian_eigenpairs`）

关键代码：`pyqcu/torch/solver/_laplacian_eigen.py`；从 `pyqcu.solver:23` 与
`pyqcu/torch/solver/__init__.py:11` 两处导出。

| 后端 | 精度 | 1 rank | 多 rank | 证据 |
|---|---|---|---|---|
| `torch`（`reference`） | c64 | 未验证 | 未验证 | 测试脚本 `test_laplacian_eigen.py` 固定 `dtype=CD`（complex128）。**c64 无实测** |
| `torch`（`reference`） | c128 | **PASS** | **PASS**（仅 replicated） | 1 rank：`OMP_NUM_THREADS=1 python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py` → **16/16 PASS**（2026-12-02 复跑）。2 rank：`prterun -n 2` 同一脚本 → **16/16 PASS**，`V6_multi PASS size=2 mode=replicated max_rel_err=5.952e-15 ortho=1.554e-15 cross-rank 逐位一致=True`（2026-12-02 复跑）。解析谱对齐：L=4/6 零模 `max_rel_err=2.508e-15 / 4.022e-15`；v1b 跨简并 `1.443e-15 / 7.327e-15`；反周期 x 的 `λ_min` L=4/6/8 相对误差 `3.032e-15 / 1.036e-15 / 1.112e-14` |
| `cuda` | c64 | 未验证 | 未验证 | `backend="cuda"` 分支复用 `laplacian_matvec`，**从未真实运行**（对照分析 §9 与 `skills/pyqcu-solver/SKILL.md` 末节均显式记为「本机无 GPU/NPU」） |
| `cuda` | c128 | 未验证 | 未验证 | 同上 |
| `kupl` | c64 | 未验证 | 未验证 | 同上 |
| `kupl` | c128 | 未验证 | 未验证 | 同上 |

> **多 rank 只覆盖 `replicated`**：`mpi_mode="auto"` 在 `size>1` 时选 `replicated`
> （`_laplacian_eigen.py` 的 `mpi_mode` 表），要求**每 rank 持整格副本**；
> 真域分解（每 rank 只持一片格点）**不支持**——`_lanczos.py` 里 H 的列是 rank 本地
> `torch.matmul`/`torch.vdot`，而 `beta` 走全局 `tools.norm`，两者口径不成比例；
> 活动分布式 roll 上下文下本函数直接 `NotImplementedError`。
> 所以「多 rank PASS」这一格**不能**读成「分布式可扩展」。

### F4 — 四方向边界相位（`boundary_phase[4]`）

关键代码：KUPL 侧 `cpp/kupl/qcu/include/kupl/lattice_geometry.h:30`（`std::array<int,4> boundary_phase{{1,1,1,1}}`）、
`:198`（`phase_sign(dim)`）、`:242-246`（`kSetPtrsBoundaryPhaseBase = 81`）；
解析与优先级 `cpp/kupl/qcu/src/lattice_geometry.cpp:32-97`（`set_ptrs[81..84]` 优先，其次
环境变量 `KUPL_BOUNDARY_PHASE`，最后周期）。

| 后端 | 精度 | 1 rank | 多 rank | 证据 |
|---|---|---|---|---|
| `torch` | c64 | 缺失 | 缺失 | 生产路径全周期：`pyqcu/torch/tools/_mpi_roll.py:1` 模块 docstring 即 "Distributed, **periodic** roll"；`pyqcu/cann/__init__.py:102` 回落 `torch.roll`；stout/Wuppertal/clover 都用裸 `_torch.roll`。**唯一的相位参数是 `_laplacian.py` 的 `boundary_phase`，明确标注为 `reference` 后端对照实验用**（`:36,119`），不是生产算符 |
| `torch` | c128 | 缺失 | 缺失 | 同上（与精度无关：能力不存在） |
| `cuda` | c64 | 缺失 | 缺失 | `cpp/cuda/qcu/include/define.h:317-323` 的 `move_forward_t` / `move_backward_t` 是纯取模回绕，**不乘 -1**；全库 `grep boundary_phase` 在 `pyqcu/cuda`、`cpp/cuda` 0 命中 |
| `cuda` | c128 | 缺失 | 缺失 | 同上 |
| `kupl` | c64 | **PASS** | 未验证 | `data/tmp/quda-pyqcu/test_boundary_phase.py`（2026-12-02 复跑）：`V1b rel=9.543e-08`、`V2 max|diff|=9.061527`（ratio 0.617）、`V2b rel=9.362e-08`（对齐 QUDA「取负最后一个时间片 t link」构造）、`V2c-x/y/z rel=9.471e-08/9.699e-08/9.331e-08`、`V3 ‖Dψ‖_periodic=0.000e+00 vs ‖Dψ‖_anti_t=2.8284`、`V4 rel=1.797e-07`、`V4b rel=4.019e-08`、`V5 rel=9.452e-08` = **10 条 PASS**。`V1`（与改动前库逐位相同）本轮 `NOT RUN`（未传 `--baseline-library`，改动前的 `.so` 未保留）；任务书记录该条**曾实测逐位不变** |
| `kupl` | c128 | 未验证 | 未验证 | 脚本支持 `--precision c128`（`tol_rel=1e-13`、`herm_tol=1e-12`），**本轮只跑 c64** |

> **`多 rank` 为什么全列为未验证**：`test_boundary_phase.py` 头部明确写
> "Checks (single MPI rank, so every local wrap is also a global wrap)"。
> 任务书另记有「2 rank `rel=1.78e-16`」的测量，但**仓库内脚本无法复现该数字**
> （它没有多 rank 分支），因此不据此把格子升为 PASS——见 §4 `U-04`。

### F5 — MRHS / 块 Krylov

关键代码：门面 `pyqcu/solver/_mrhs.py`（`solve_mrhs`，从 `pyqcu/solver/__init__.py:35` 导出）、
块内核 `pyqcu/torch/solver/_block_krylov.py:347`（`block_bicgstab`）、
底座 `pyqcu/torch/tools/_linalg.py:158,198`（`block_vdot` / `block_norm_many`）。

| 后端 | 精度 | 1 rank | 多 rank | 证据 |
|---|---|---|---|---|
| `torch` | c64 | 未验证 | 未验证 | 两个测试脚本都用 `complex128`/`float64`（`test_solve_mrhs.py:91,451`、`test_block_krylov.py:90,200`）。**c64 批量求解无实测** |
| `torch` | c128 | **PASS** | **PASS** | `test_solve_mrhs.py` 1 rank 与 `prterun -n 2` 均 ALL PASS：V1 `solve_mrhs(diagonal)` vs 4 次独立单源 `rel=7.2e-16…8.6e-16`（2 rank 逐位相同）；V1b vs 稠密解 `7.4e-09…5.2e-09`；V2 `variant="block"` 生产布局 34 轮（2 rank 35 轮）真残差 `3.6e-10…1.7e-09`；V2e `diagonal` 9 轮 `err=3.96e-16`；**V4b `_bistabcg_batch` Allreduce 计数 = 0**、**V4c 各 rank 迭代数 6 vs 202**、**V4d `|alpha|` 4.0355 vs 9.0637（差 55.5%）**。`test_block_krylov.py` 同样 1/2 rank 各全 PASS。数值明细见 `skills/pyqcu-solver/SKILL.md`「V1–V4 实测」 |
| `cuda` | c64 | 缺失 | 缺失 | 门面 **fail-closed**：`mrhs_backend_matrix()` 对 `cuda` 返回不支持，`solve_mrhs(backend="cuda")` 抛 `MRHSNotSupportedError`，且 `operator.calls == 0`（V3，不静默退化为循环单源）。C++ 侧证据：`apply_clover_bistabcg.cu:6` 单场指针、`lattice_clover_bistabcg.h:276` 单基址无批步长、`:313` `_dot_mpi` 单标量、`grep num_src` 0 命中 |
| `cuda` | c128 | 缺失 | 缺失 | 同上 |
| `kupl` | c64 | 缺失 | 缺失 | 与 `cuda` 同一 fail-closed 分支 |
| `kupl` | c128 | 缺失 | 缺失 | 同上 |

---

## 2. 统计

| 状态 | 格数 | 占比 |
|---|---|---|
| `PASS` | **7** | 11.7% |
| `缺失` | **24** | 40.0% |
| `环境阻塞` | **4** | 6.7% |
| `未验证` | **25** | 41.7% |
| **合计** | **60** | 100% |

按功能面拆分：

| 功能 | PASS | 缺失 | 环境阻塞 | 未验证 | 小计 |
|---|---|---|---|---|---|
| F1 stout（含 `dir_ignore`） | 1 | 8 | 0 | 3 | 12 |
| F2 Laplacian matvec | 1 | 0 | 4 | 7 | 12 |
| F3 Laplacian 特征向量 | 2 | 0 | 0 | 10 | 12 |
| F4 边界相位 | 1 | 8 | 0 | 3 | 12 |
| F5 MRHS / 块 Krylov | 2 | 8 | 0 | 2 | 12 |
| **合计** | **7** | **24** | **4** | **25** | **60** |

**读法**：这张表最重要的数字不是 7 个 PASS，而是 **25 个未验证 + 24 个缺失**。
本任务把「QUDA 有什么、PyQCU 差在哪」写清楚了，但 **PyQCU 侧的实测覆盖仍然集中在
`torch` + `c128`（或 c64 单点）+ 单 rank**。三个后端里只有 `kupl` 的边界相位和
`torch` 的 eig/MRHS 有真正的端到端证据。

---

## 3. 已知缺口清单

按「修复前会误导谁」排序。每条给落点与判据。

| # | 缺口 | 严重度 | 现状与落点 |
|---|---|---|---|
| **G1** | **KUPL stout 缺失** | 高 | C++ 实现完整（`cpp/kupl/qcu/src/lattice_stout.cpp`，含 `dir_ignore` 与 `_stout.py` 一致的 c0/c1 写法），但 **`libqcu.so` 未导出符号、`pyqcu/kupl/qcu.py` 签名表无条目**。修法：在 `python/pyqcu.h` 加 `applyStoutQcu`、补 ctypes 签名、补 `pyqcu/kupl` 门面。判据：`nm -D libqcu.so | grep -i stout` 非空 + `_proto_kupl.py` 式探针对比 `_stout.py` 逐位 |
| **G2** | **CUDA 边界相位缺失** | 高 | `cpp/cuda/qcu/include/define.h:317-323` 的 `move_forward_t`/`move_backward_t` 纯取模。**不建议改宏**：每个 kernel 家族各自展开时间回绕（`clover_dslash_multi.cu:75-123`、`clover_dslash_comm.cu:167/338/456/514/520`、`wilson_dslash.cu:530/1235/1339/1344`），十余处；普通做法是在加载 gauge 时把 `U_t(t=L_t-1)` 乘 -1（与 QUDA 相位施加位置等价） |
| **G3** | **MRHS 的 C++ 批量能力缺失** | 中 | `applyCloverBistabCgQcu` 等 5 个入口都是单场指针；`lattice_clover_bistabcg.h:276` 用单基址 + `lat_4dim_SC` 偏移得到偶奇场，`_dot_mpi`（`:313`）单标量归约；ABI 无 `_NUM_SRC_`。门面已 **fail-closed**（`MRHSNotSupportedError`，错误信息含「当前后端不支持批量，请用 backend='torch'」），不会伪造批量计时 |
| **G4** | **边界相位的 ABI 通道冲突** | 高（阻塞 G5/G2 的接线） | 解析器已按 `set_ptrs[81..84]` 实现（`lattice_geometry.cpp:36-48`，优先级高于环境变量），但该区间**与 MG 粗层冲突**：`cpp/kupl/qcu/src/lattice_clover_multigrid.cpp:1810` 的层数上限是 `1 + (kSetPtrsSize - kSetPtrsCoarseBase)/4 = 1 + (100-30)/4 = 18` 层，每层按 `kSetPtrsCoarseBase + 4*(level-1)` 写 quartet（`:334`、`:1814`），最后落在 `30 + 4*17 = 98` ⇒ **`30..98` 每一格都可能被占用**，`81..84` 不安全。另有 Strict 侧 `60..79` 与 `80` 硬占 |
| **G5** | **`set_ptrs[81..84]` 通道 INACTIVE（已知 GAP）** | 高 | `cpp/kupl/qcu/src/backend.cpp:34` 的 `applyInitQcu` **未把 `set_ptrs` 表透传给 `make_geometry`**（`make_geometry(params, set_ptrs = nullptr)`，`lattice_geometry.h:246-247` 的注释已承认）。因此当前唯一激活路径是环境变量 `KUPL_BOUNDARY_PHASE=p_x,p_y,p_z,p_t`，生产默认恒为全 +1。`test_boundary_phase.py` 的 V5b 把它报为 `GAP` 而**不是** PASS（`SUMMARY: 1 failure(s) ['V1']; 1 known gap(s)`）。修复是 1 行改动，但**必须先解 G4** |
| **G6** | **`laplacian_eigenpairs` 多 rank 只有 `replicated` 模式** | 中 | 域分解下 `_lanczos.py` 的 H 列是 rank 本地 `torch.matmul`/`torch.vdot`，而 `beta`/`v0` 归一/真残差走全局 `tools.norm`；两者口径不成比例，breakdown 注入的 `_torch.randn_like` 还会让各 rank 基分叉。`_lanczos.py` 属禁改文件，本模块用 `mpi_mode` 显式限定：`strict`（size>1 发 `RuntimeWarning`）/ `replicated`（压 size-1 communicator，要求每 rank 整格副本）/ `auto`；活动分布式 roll 上下文下直接 `NotImplementedError`。**当前无任何域分解路径** |
| **G7** | `_bistabcg_batch` 的多 rank 标量缺陷（禁改文件，未修） | 高（静默错误） | `pyqcu/torch/tools/_multigrid.py:417`：`_vdot_batch`（`:480-485`）是 `einsum("Bk,Bk->B")`、`torch.linalg.norm`（`:432,474`）也是局部的 ⇒ **0 次 Allreduce**（V4b 实测）、各 rank 迭代数 6 vs 202（V4c）、`|alpha|` 差 55.5%（V4d）。唯一真实调用点仍是 `:611`（`give_null_vecs_mt` 逆迭代）→ 生产入口 `pyqcu/cuda/_multi_gpu.py:173-179`。**多 rank 建 null 向量当前无正确性保证**；替代品是 `block_bicgstab`/`solve_mrhs` |
| **G8** | NPU stout 之前无测试覆盖（已补） | 已关闭 | 修复前 `pyqcu/testing/npu/conftest.py` 只调 `test_solver`、从未调 stout；现补 `_check_stout_npu_parity()`（`:33-68`，容差 `1e-6`，`nstep=2, rho=0.125`）。**注意**：它在 `force_use_npu=True` 下跑，是 NPU 分支的**模拟**，不是真 NPU 设备 |
| **G9** | `tr_lanczos` 的纯相对判据在零模退化 | 已缓解 | `atol=None` 保持逐位旧行为；`laplacian_eigenpairs` 默认 `atol=1e-8`（判据 `max(tol·|λ|, atol)`）。零模不是硬阻塞（实测能收敛到 `λ≈1e-6` 量级），但会带 O(eps) 符号噪声（三个值可能全负） |

---

## 4. 未验证项清单（必须补测才能升级为 PASS）

| # | 未验证项 | 对应格子 | 补测动作 |
|---|---|---|---|
| **U-01** | **c128 的 stout** 完全没测 | F1 `torch` c128 | `test_dir_ignore.py`/`verify_fix.py` 加 `--precision c128` 分支（布局常数 `1e-13` 级容差） |
| **U-02** | **stout 的多 rank halo**（`support_parallel`）本轮未跑 | F1 `torch` 多 rank | `prterun -n 2/4` 跑同一脚本并要求与 1 rank 逐位相同 |
| **U-03** | **Laplacian matvec 的 `cuda`/`kupl` 后端从未真实运行** | F2 `cuda`/`kupl` 全部 4 格 | `sbatch` 到 `xahdtest` 跑 `_proto_kupl.py`（已有探针）；`kupl` 可先在本机 CPU 直接跑 |
| **U-04** | **边界相位的多 rank 语义**：任务书记录 2 rank `rel=1.78e-16`，但仓库内 `test_boundary_phase.py` 头部明确写 single MPI rank、**没有多 rank 分支**；本轮复跑也只有单 rank | F4 `kupl` 多 rank | 给脚本加多 rank 分支（相位只乘全局边界 hop，rank 内 halo 保持周期，与 QUDA `gauge_field_order.h:1129-1155` 语义一致），再重测 |
| **U-05** | **边界相位的 c128** 只跑了 c64 | F4 `kupl` c128 | `--precision c128`（脚本已支持，`tol_rel=1e-13`） |
| **U-06** | **V1 逐位不变本轮无法复核**：`--baseline-library` 未提供，改动前的 `.so` 未保留 | F4 `kupl` c64 的 V1 子项 | 重建改动前 `libqcu.so` 并落盘（带 `sha256`）后重跑 `V1` |
| **U-07** | **`laplacian_eigenpairs` 的 `cuda`/`kupl` 后端从未运行**；`c64` 也没跑 | F3 除 `torch` c128 外 10 格 | 同 U-03；`c64` 只需改 `CD` 常量 |
| **U-08** | **特征向量的域分解不可用**（`mpi_mode="strict"` 在 size>1 只发 warning） | F3 `torch` c128 多 rank 的域分解语义 | 属 G6，不是补测能解决；需要改 `_lanczos.py` 的归约口径（禁改文件，需决策） |
| **U-09** | **c64 的 MRHS / 块 Krylov** 没测（两脚本都用 c128/f64） | F5 `torch` c64 | `test_solve_mrhs.py`/`test_block_krylov.py` 加 c64 分支；重点看 `reliable_update=20` 与 `rcond=1e-12` 在单精度下是否仍需调 |
| **U-10** | **`block_bicgstab` 的宽谱不收敛只在 `cond=1e4` 实对角谱上确认过**，没有其他谱型 | F5 的算法边界 | 补 `cond=1e2/1e6`、非 Hermitian、生产 `_schur_matvec` 真算符三组 |
| **U-11** | **CUDA/KUPL 的批量替代路径只评估未接入**：`build_schur_levels(batch_build=True)` → `give_null_vecs_mt(batch_matvec=...)` → `_schur_matvec_batch` 具备批量 matvec，但内层正是有缺陷的 `_bistabcg_batch` | G3/G7 的接线 | 先换内层为 `block_bicgstab`，再把批量右端项的 halo/奇偶布局接进 `_schur_matvec_batch` |
| **U-12** | **【12-02 历史】QUDA 对照只有 1 个 PASS 组合**：L24×64 真实 LIME、c128、1 rank。c64 与 2/4 rank 的 QUDA 侧均 FAIL（c64 是 `pyquda_comm` 的 `ValueError: _NDArray: untyped ndarray has unexpected dtype=<c8…`；2/4 rank 是 `select_cuda_device` / `_validate_geometry` 阶段退出）。**12-04 更新：已关闭**——正式 `pyqcu.test` 的 `quda/solve/bistabcg` + `quda/dslash/wilson` 在 c128/c64 均 `overall PASS`（c128 solve `6.51e-09`/30 it、dslash `2.15e-16`；c64 solve `4.18e-05`/16 it、dslash `8.37e-07`）；24³×64 c128 同输入 1/2/4 rank 矩阵 `status=PASS, all_gates_pass=true`，QCU 18/19/19 it、独立残差 `4.697e-7/5.710e-7/4.366e-7`，QUDA 17 it、`6.766e-7`，设备 UUID 全匹配。**c64 的 1/2/4 rank 同输入矩阵本轮未跑，仍不算已验证** | F5 之外的整机对照 | 12-02 旧产物见 §5.3 `data/tmp/quda-lime/`；12-04 证据 `data/tmp/quda-cases-nosrun/cases_{c128,c64}.json`、`data/tmp/cuda-quda-matrix/summary.json`、`logs/v202612041036.txt`、`logs/v202612040526.txt` |
| **U-13** | **`solve_mrhs` 的 `"joint"` 收敛策略在多 rank 下的轮数行为**只在 V2 单点观察过 | F5 `torch` c128 多 rank | 补 B=1/2/4/8 × `joint`/`per_rhs` 二维表 |

---

## 5. 证据索引

### 5.1 代码位置（本轮新增/修改）

| 文件 | 作用 |
|---|---|
| `pyqcu/torch/smear/_stout.py:13,159-172` | `dir_ignore=4` 参数；NPU parity 三分支（`f0.imag=-`、`f1.real=-`、`f2.imag=-`） |
| `pyqcu/testing/npu/conftest.py:33-68` | `_check_stout_npu_parity()` 防复发门（容差 1e-6） |
| `pyqcu/torch/solver/_lanczos.py:24,69-95` | `tr_lanczos(..., atol=None)`；`atol=None` 逐位保持旧行为 |
| `pyqcu/torch/tools/_laplacian.py` | Laplacian matvec 适配器，`reference`/`cuda`/`kupl` 三后端 |
| `pyqcu/torch/tools/_linalg.py:158,198` | `block_vdot`（B×B 全局 Gram，单次 Allreduce）、`block_norm_many` |
| `pyqcu/torch/solver/_block_krylov.py:347` | `block_bicgstab`（`variant="block"` 真块 / `"diagonal"` 保守） |
| `pyqcu/torch/solver/_laplacian_eigen.py` | `laplacian_eigenpairs`（matvec + TR-Lanczos + 显式 deflation） |
| `pyqcu/solver/_mrhs.py`、`pyqcu/solver/__init__.py:35` | `solve_mrhs` 后端无关门面（fail-closed） |
| `pyqcu/api/config.py`、`pyqcu/api/models.py` | `MRHSControl`、`BackendCapabilities.block_krylov` |
| `cpp/kupl/qcu/include/kupl/lattice_geometry.h:30,198,242-246` | `boundary_phase[4]` + `kSetPtrsBoundaryPhaseBase = 81` |
| `cpp/kupl/qcu/src/lattice_geometry.cpp:32-97` | `read_boundary_phase()`：`set_ptrs[81..84]` → 环境变量 → 周期 |

### 5.2 测试脚本（`data/tmp/quda-pyqcu/`，均为临时验证件，不进 `pyqcu/test/`）

| 脚本 | 覆盖 | 本轮是否复跑 |
|---|---|---|
| `test_dir_ignore.py` | stout `dir_ignore` V1–V5，52 条断言 | **是**（exit 0） |
| `test_boundary_phase.py` | KUPL 四方向相位 V1–V5b | **是**（c64、单 rank） |
| `test_laplacian_eigen.py` | `laplacian_eigenpairs` V1–V6 | **是**（1 rank 与 2 rank 各 16/16） |
| `test_lanczos_atol.py` | `atol` 逐位等价 + 非法值拒绝 | **是**（V4 PASS） |
| `test_solve_mrhs.py` | `solve_mrhs` V1–V4（含 `_bistabcg_batch` MPI 缺陷） | 否（数字引自 `skills/pyqcu-solver/SKILL.md`） |
| `test_block_krylov.py` | `block_bicgstab` V1–V6（1/2 rank） | 否（同上） |
| `test_block_vdot.py` | `block_vdot` V1–V5 | 否（同上） |
| `test_laplacian_adapter.py` | matvec 适配器 V1–V7（c64） | 否（数字引自对照分析 §4.5） |
| `test_lap_eig.py` | 反周期 x 最低本征值 2.679460e-01 vs 解析 | 否 |
| `verify_fix.py` / `repro.py` / `c0_freq.py` / `check_parity.py` | stout parity 修复的原始证据 | 否 |
| `_proto_kupl.py` | KUPL Laplacian 探针（c64/c128） | **否**（G/U-03 的现成入口） |

### 5.3 QUDA 对照产物（`data/tmp/quda-lime/`）

`gauge = /work/home/ac9rhm6bgh/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`
（`lime_sha256 = a49773fa3742d310f4ea162a932cf559253aeab708bac08a8dd1f6847df4294b`，
`lattice 24³×64`，`csw 1.160920226`，`kappa 0.13430029546065003`，
`source = seeded-global seed 2026`，`rhs_sha256 = 456acd7285ac3046308bdc259c0012f67e9973676f850f2b8b9ebc34659d04e5`）。

| 文件 | 状态 | 关键数字 |
|---|---|---|
| `quda_bicgstab_1r_c128.json` | **PASS**（12-02） | `libquda` `099eb5fb…af95`；warmup `0.6493 s`；gauge_load `0.1245 s`；`fairness` 四项全 `true`（同 LIME/同 RHS/同 libquda/同 mass·csw/归一化）。**12-04 正式 tier-0 已给出更严格的同源证据**：c128 solve `6.51e-09`/30 it、dslash `2.15e-16`（`cases_c128.json`） |
| `quda_bicgstab_1r_c64.json` | FAIL（**12-02 历史**） | `gauge_load_setup` → `pyquda_comm` `ValueError: _NDArray: untyped ndarray has unexpected dtype=<c8…`。**12-04 正式 tier-0 c64 已 PASS**（solve `4.18e-05`/16 it、dslash `8.37e-07`，`cases_c64.json`）；该 FAIL 属旧 child 路径 |
| `quda_bicgstab_2r_c64.json` / `_4r_c64.json` | FAIL（**12-02 历史**） | `_validate_geometry`（process_grid 与 rank 数不匹配）。**12-04 的 24³×64 1/2/4 rank 矩阵只跑了 c128**；c64 多 rank 同输入矩阵仍未跑，不能据此写成 c64 多 rank PASS |
| `quda_bicgstab_2r_c128.json` / `_4r_c128.json` | FAIL（**12-02 历史**） | `select_cuda_device`（rank 1）。**12-04 同输入 c128 1/2/4 rank 矩阵 `status=PASS, all_gates_pass=true`**（`data/tmp/cuda-quda-matrix/summary.json`）；旧 FAIL 属旧 device 选择路径 |
| `pyqcu_bicgstab_c128.json` | **PASS**（12-02 历史口径） | `iterations=47`、`true_residual_independent=7.63e-09`、`wall=26.26 s`、`max_device_memory_mib=6684.0`、`device=Z100SM`。**`solution_vs_quda.rel_diff = 0.7316`（`best_scale` 后 0.6809）在 12-02 被记为「归一化/规范约定未解」；12-04 根因改为自旋基**：QUDA 内核基为 `{γx,−γy,γz,γ5}`，必须对源与解同时施加实正交 S；只换解的 `0.7316`（及 `0.6229`）是假阴性。变换后 QUDA 独立残差 `6.766e-7`（矩阵）/`7.6e-9`（t_dir） |
| `pyqcu_bicgstab_c64.json` | PASS（12-02 历史） | `iterations=49`、`true_residual_independent=3.98e-07`、`wall=31.88 s`；12-02 时无 QUDA c64 参考可比（对侧 FAIL）。12-04 正式 c64 用例已 PASS，但 **QCU↔QUDA c64 同输入矩阵仍未跑** |

> **「首个 PASS」的正确口径（2026-12-02 历史）**：PASS 指的是 **QUDA 侧 1 rank c128
> 跑通并落了 solution + 报告**（此前的 2/4 rank 与 c64 全在 setup 阶段失败）。它
> **不代表** PyQCU 与 QUDA 解逐元素一致。
>
> **12-04 更正**：`rel_diff=0.7316` 的根因是 QUDA 内核自旋基 `{γx,−γy,γz,γ5}`，
> 必须对**源与解同时**施加实正交 S；只换解得到 `0.7316/0.6229` 是假阴性，**不是
> 归一化/规范约定差异**。变换后 QUDA 解在 PyQCU 算符下的独立残差为 `6.766e-7`
> （24³×64 矩阵）与 `7.6e-9`（t_dir 候选）。证据：
> `skills/pyqcu-testing-pyquda/SKILL.md` 的 t_dir 节、
> `data/tmp/quda-pyqcu/t_dir_V_correct.json`。见 `U-12`。

### 5.4 文档与日志

| 路径 | 内容 |
|---|---|
| `docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md` | 对照分析正文（803 行，含全部 `文件:行号` 证据） |
| `skills/pyqcu-solver/SKILL.md` | `solve_mrhs`/`block_bicgstab`/`laplacian_eigenpairs`/`tr_lanczos atol` 的执行不变量与实测表 |
| `skills/pyqcu-smear/SKILL.md:85` | 「dir_ignore（空间 3D 模式，已实现 2026-12-02）」 |
| `skills/pyqcu-env-ac9r/SKILL.md:47,171-176` | numpy 1.26.4 降级（DTK torch ABI）、`pyquda-utils==0.10.54.post0` 独立安装 |
| `logs/v20261202*.txt` | 本任务阶段日志（`write-log.sh` 生成，索引在 `logs/AGENTS.md`） |

---

## 6. 复核命令

```bash
cd /work/home/ac9rhm6bgh/PyQCU
export OMP_NUM_THREADS=1

# F1 —— stout dir_ignore（52 条断言）
python3 data/tmp/quda-pyqcu/test_dir_ignore.py

# F3 —— Laplacian 特征对（单 rank 与 2 rank，各 16 条）
python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py
prterun -n 2 python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py

# F4 —— KUPL 四方向边界相位（c64 单 rank；V1 需 --baseline-library）
python3 data/tmp/quda-pyqcu/test_boundary_phase.py --precision c64

# F2 —— KUPL Laplacian 探针（本轮未跑，现成入口）
python3 data/tmp/quda-pyqcu/_proto_kupl.py c64
python3 data/tmp/quda-pyqcu/_proto_kupl.py c128

# F5 —— MRHS / 块 Krylov（1 rank 与 2 rank）
python3 data/tmp/quda-pyqcu/test_solve_mrhs.py
prterun -n 2 python3 data/tmp/quda-pyqcu/test_solve_mrhs.py
python3 data/tmp/quda-pyqcu/test_block_krylov.py
```

`test_boundary_phase.py` 的 `V1` 需要改动前的 `libqcu.so`；本轮未保留该基线，故
`SUMMARY: 1 failure(s) ['V1']` 是**缺基线**而不是回归（见 `U-06`）。

---

## 7. 维护约定

1. **格子只能由实测升级**：写完代码不算 PASS。升级时同时写脚本路径、关键数字和日期。
2. **降级要写机制**：把 PASS 改回 `未验证` 时必须说明「哪条判据失效/哪个基线丢了」，
   不能只改一个词（沿用 `skills/pyqcu-logs-results/SKILL.md` 的「结论作废三要素」：
   作废对象 + 机制 + 替代口径）。
3. **`缺失` 与 `未验证` 不可互换**：前者是「没有可调用的东西」，后者是「有东西但没测」。
   两者的下一步动作完全不同（写实现 vs 跑测试）。
4. **60 格结构不许压缩**：新增功能面就整块加 12 格，不合并后端也不合并精度——
   合并会重新制造本台账要消除的那种「看起来都支持」的错觉。


## ⚡ 重大更新（2026-12-03 00:57）：CUDA/DCU 后端已构建成功

此前台账把 CUDA 记为「环境阻塞」是**错误**的。实际状态：

| 项 | 状态 | 证据 |
|---|---|---|
| `libqcu.so` | ✅ **已构建** | `data/build/cuda-qcu-dcu/libqcu.so`，16,154,208 B，40 个 `apply*` 符号，`ldd` 无缺失 |
| Cython 桥 | ✅ **已构建** | `pyqcu/cuda/qcu.cpython-310-x86_64-linux-gnu.so`，约 542 KB |
| 桥导入 | ✅ 可用 | 需 `pyqcu/cuda/libqcu.so` 同目录（`rpath=$ORIGIN`） |
| `--json` 诊断 | ✅ `cuda.available = true` | 报告 `path` 与 `library` 两个字段 |
| `--selftest` | ⚠️ 段错误 | conda UCX 与 hpcx 冲突，**与 CUDA 后端无关** |

**两条关键经验**（详见 `skills/pyqcu-env-ac9r/SKILL.md`）：

1. **CMake 4.5 走不通**：它把 DTK 的 `dcc` 识别成 Clang，再去找 toolkit nvcc，形成循环。
   显式传 `CUDAToolkit_ROOT` 等变量**无效**。实际可用的构建路径见
   `data/tmp/slurm/build-dcu3.sbatch`。

2. **必须先修两个源码缺陷**（否则 16 个编译错误）：
   `wilson_dslash.h` 给内核加了 `HopPhase` 模板参数，但
   `lattice_wilson_dslash.h` 的调用侧没同步：
   - `wilson_dslash_{x,y,z,t}_recv<T><<<` → `<T, false><<<`（各 4 处）
   - `wilson_dslash<T, X><<<` → `<T, X, false><<<`（5 处）

**仍未接线（12-03 时点；12-04 已更正）**：`wilson_dslash.h:56` 的
`launch_wilson_dslash()` 分派函数**全库零调用**，当时据此判断 **CUDA 侧边界相位
不生效**。**12-04 实测推翻该判断**：实际邻居路径是 `launch_wilson_recv<T,true>`，
V1 在 c64、phase ±1 × grid 1/2 全 PASS（2 rank vs 1 rank `5.2e-8`），正式单 rank
`3.33e-7`（`logs/v202612040437.txt`）。`launch_wilson_dslash()` 仍零调用，但本地窗口
按设计走 `HopPhase=false`。KUPL 侧 `set_ptrs` 通道 INACTIVE 仍未变。

---

# 8. 2026-12-03 逐格复核（权威矩阵）

复核时点 `2026-12-03 00:45–01:10 CST`，节点 `login10`（AC9R NULL 集群登录节点），
未提交任何 DCU 作业，未改动任何产品代码。所有命令在仓库根 `cd /work/home/ac9rhm6bgh/PyQCU`
执行，`export OMP_NUM_THREADS=1`。

## 8.0 状态口径（本次复核用）

| 标记 | 判据 |
|---|---|
| `PASS` | 本次复核**实际运行**并得到合格数字，证据列给出脚本 + 关键数值 |
| `部分` | **代码/库已就绪**（编译产物或导出符号存在），但**没有该格的实测输出** |
| `缺失` | 该后端/精度上**能力根本不存在**：无 kernel、无导出符号、无绑定，或门面显式 fail-closed |
| `阻塞` | 能力已实现且可调用，但本机**无设备**（DCU 驱动报错），必须 sbatch 到计算节点 |

> 与 §0.1 的差异：§0.1 只有 `PASS / 缺失 / 环境阻塞 / 未验证`。本次复核把
> `未验证` 拆成 `部分`（库已就绪、只差实测）与 `阻塞`（库已就绪但需设备作业），
> 因为这两类的下一步动作完全不同：前者只要跑脚本，后者要排队。

## 8.1 完整矩阵（60 格）

> **列的口径**：`c64` / `c128` 是「1 rank 下该精度的状态」；
> `MPI 1` / `MPI 2` / `MPI 4` 是**同一后端同一精度**在 1/2/4 rank 下的状态。
> 而 **60 格 = 5 功能 × 3 后端 × 2 精度 × {1 rank, 多 rank}**（多 rank 不按 rank 数再拆），
> 所以格数统计里 `MPI 2` 与 `MPI 4` 合并为「多 rank」一格，取两者中**较差**的状态。
> §8.2 的计数严格按这个口径，与 §1 的 60 格结构一一对应。

### F1 — stout smearing（含 `dir_ignore` 3D 模式）

| 功能 | 后端 | c64 | c128 | MPI 1 | MPI 2 | MPI 4 | 证据 |
|---|---|---|---|---|---|---|---|
| F1 stout | `torch` | **PASS** | **PASS** | PASS | PASS | PASS | c64 幺正偏差 8.345e-07（输入 5.960e-07）；c128 7.694e-14（输入 1.332e-15）；c64↔c128 相对差 3.502e-07 — `test_precision_matrix.py --cell torch_stout_c64/torch_stout_c128/torch_stout_cross`（本次实测）。`dir_ignore` 52 条断言：`test_dir_ignore.py` → `RESULT: ALL PASS`；`prterun -n 2` 与 `-n 4` **同为 ALL PASS** |
| F1 stout | `cuda` | **缺失** | **缺失** | 缺失 | 缺失 | 缺失 | `nm -D pyqcu/cuda/libqcu.so \| grep -ic stout` = **0**；`grep -rli stout cpp/cuda/qcu/{src,include,python} pyqcu/cuda` **零命中**；`pyqcu/cuda/qcu.pyx` 无 stout 绑定。**库已构建（12-03 00:56）但没有 stout kernel** |
| F1 stout | `kupl` | **PASS** | **PASS** | PASS | 部分 | 部分 | `test_kupl_stout.py --skip-real` → **127 断言 / 123 PASS / 4 FAIL**。KUPL↔torch 等价性 **32/32 PASS**：c64 `rel_err` 7.466e-08–1.723e-07（`dir_ignore` 3/4 × nstep 1/2 × rho 0.12/0.2 × 方阵 4⁴ / 长方阵 6×4×4×4）；c128 1.402e-16–3.230e-16。4 条 FAIL 全为 `homogeneous ... identity_link_fixed_point`（3.333e-01/5.556e-01 vs 闸门 1e-12），**与 torch 逐位同值，是测试期望写错，不是 KUPL 缺陷**。多 rank：`lattice_stout.cpp:282-334` 的 `ensure_gauge_halo` 每步重建 halo，但**脚本无多 rank 分支**（头部第 10 行「single MPI rank」）→ `部分` |

**aliasing 修复的核实**：`cpp/kupl/qcu/src/lattice_stout.cpp:282-334` 的 `apply_stout_smear`
不再原地写 `input`，而是 `source=input → target=stout_a_ → 交替 stout_b_/stout_a_`，
循环结束才 `memcpy(output, source)`（`:331-333`），且 `nstep==0` 走独立 `memcpy`（`:298-302`）；
halo 每步 `gauge_halo_.ready = false`（`:325`）显式失效缓存，scratch 缓冲 `stout_a_`/`stout_b_` 在 `:305-306` 按需 `resize`。库 `libqcu.so.0.1.0`（2,132,368 B，00:55:09）**晚于**源码（00:52:13）
⇒ 重建已包含修复。

### F2 — Laplacian matvec

| 功能 | 后端 | c64 | c128 | MPI 1 | MPI 2 | MPI 4 | 证据 |
|---|---|---|---|---|---|---|---|
| F2 Laplacian matvec | `torch`(`reference`) | **PASS** | **PASS** | PASS | PASS | 部分 | `torch_laplacian_c64`：`rel_err_vs_f64=9.718e-08`、厄米残差 1.061e-16；`torch_laplacian_c128`：`rel_err_vs_f64=0.0`、厄米残差 1.061e-16（本次实测，`test_precision_matrix.py`）。协变参考 c64 `1.123e-07` / c128 `0.0`。MPI 2：`prterun -n 2` 同一表达式 `<x,Ax>=1.144078909204e+03`、`max|y|=14.211062778`，**两 rank 逐位相同**。MPI 4 **未跑** ⇒ 多 rank 取较差值 `部分` |
| F2 Laplacian matvec | `cuda` | **阻塞** | **阻塞** | 阻塞 | 阻塞 | 阻塞 | 库已产出：`data/build/cuda-qcu-dcu/libqcu.so`（16,154,208 B）、`nm -D` 有 `applyLaplacianQcu`（`T`，`:0xede7d0`）与 `LatticeLaplacian{If,Id}::run/_run_mpi`；桥 `pyqcu/cuda/qcu.cpython-310-x86_64-linux-gnu.so` 已构建，`qcu.pyx:12`/`qcu_api.pxd:12` 有 `applyLaplacianQcu` 声明。**导入即崩**：`get hyhal driver version error! / Cannot register Static Global Var, error:13` → `Aborted (6)`（登录节点无 DCU） |
| F2 Laplacian matvec | `kupl` | **未验证** | **未验证** | 未验证 | **部分（c128 PASS）** | 未验证 | **12-03 历史：门面 `laplacian_matvec(backend='kupl')` 不可调用 ⇒ 该格判 `缺失`**（按 §0.1「不可调用就是不存在」）：`kupl_adapter_c64/c128` + `+shim` 变体**四个全 FAIL，rc=2**，stderr `PYQCU::KUPL::LAPLACIAN: applyInitQcu has not initialized this set_ptrs` → `MPI_Abort`。**12-04 更新：多 rank grid 已修**——`_laplacian.py` 新增 `_native_process_grid()`，每次调用刷新 `_GRID_*`/`_NODE_*` 并把 t 因子折入 x（2 rank → `[2,1,1,1]`，t=1）；2 rank KUPL、8³、c128 vs 1 rank gather `max|diff|=3.55e-15`、`rel=6.93e-17`，不再 abort（`logs/v20261204053806.txt`）。底层原生符号历史值仅作参考：`kupl_laplacian_c64` 单位 `9.426e-08`、随机 `6.459e-08`；c128 `0.0`。**c64、4 rank 与修复后的单 rank 未复测，故不写全 PASS** |

### F3 — Laplacian 特征向量（`laplacian_eigenpairs`）

| 功能 | 后端 | c64 | c128 | MPI 1 | MPI 2 | MPI 4 | 证据 |
|---|---|---|---|---|---|---|---|
| F3 Laplacian-eigenvector | `torch`(`reference`) | **部分**（不收敛） | **PASS** | PASS | PASS | PASS | c128：`test_laplacian_eigen.py` → **16/16 PASS**（1 rank）；`prterun -n 2` → 16/16，`V6_multi size=2 mode=replicated max_rel_err=5.952e-15 ortho=1.554e-15 cross-rank 逐位一致=True`；`prterun -n 4` → **16/16，同一组数字**（`max_rel_err=5.952e-15`，size=4）。解析谱：L=4/6 零模 2.508e-15/4.022e-15；v1b 跨简并 1.443e-15/7.327e-15；反周期 x 的 λ_min L=4/6/8 → 3.032e-15/1.036e-15/1.112e-14。`torch_lanczos_c128`：`tol=1e-8/1e-12` 均收敛，rel_err 5.725e-16–2.993e-15，`H` 元素相对误差 **0.0**。c64：`torch_lanczos_c64` tol=1e-8 收敛（rel_err 7.481e-08–3.060e-07、H 元素相对误差 1.019e-07），但 **`laplacian_eigenpairs(dtype=complex64, tol=1e-6/1e-5/1e-4)` 一律 `status='not_converged'`**（1231 次 matvec，`true_residuals` 2.37e-06–2.89e-06，相对残差 1.414e-02，打满 `max_iter=400`）⇒ **c64 端到端不收敛**，只能算 `部分` |
| F3 Laplacian-eigenvector | `cuda` | **缺失** | **缺失** | 缺失 | 缺失 | 缺失 | `_laplacian_eigen.py:481` 的残差走 `laplacian_matvec(backend=backend,...)`，而 `_laplacian.py:152` 的 `cuda` 分支依赖 `pyqcu.cuda.qcu`（导入即 Aborted）；且**无任何 `backend='cuda'` 的实测输出** |
| F3 Laplacian-eigenvector | `kupl` | **未验证** | **未验证** | 未验证 | 未验证 | 未验证 | **12-03 历史：唯一通路 `laplacian_matvec(backend='kupl')` 的 `MPI_Abort` 使四格判 `缺失`**（§8.3）。**12-04 更新**：F2 通路已修并 2 rank 实测（`rel=6.93e-17`），F3 不再因 abort 不可调用；但 12-04 **没有运行 `laplacian_eigenpairs(backend='kupl')`**，故降为 `未验证`，不写 PASS |

### F4 — 四方向边界相位（`boundary_phase[4]`）

| 功能 | 后端 | c64 | c128 | MPI 1 | MPI 2 | MPI 4 | 证据 |
|---|---|---|---|---|---|---|---|
| F4 边界相位 | `torch` | **缺失** | **缺失** | 缺失 | 缺失 | 缺失 | 生产路径全周期：`pyqcu/torch/tools/_mpi_roll.py:1` 模块 docstring 即 "Distributed, **periodic** roll"；`pyqcu/cann/__init__.py:102` 回落 `torch.roll`。唯一相位参数是 `_laplacian.py:36,119` 的 `boundary_phase`，显式标注为 `reference` 后端对照实验用，**不是生产算符** |
| F4 边界相位 | `cuda` | **部分（t 方向 PASS）** | **未验证** | PASS（t） | **PASS（c64 t 2 rank）** | 未验证 | **12-03 历史：代码+库就绪，但 `launch_wilson_dslash()` 全库零调用、且无实测 → `部分`**。**12-04 更新**：V1 专项脚本（SU(3) 规范场、8³×16、**c64**、由 `QCU_BOUNDARY_PHASE` 激活、**t 方向** phase ±1 × grid 1/2）全 PASS：native vs torch 参考 `1.21e-06`–`1.23e-06`；2 rank vs 1 rank `5.24e-08`–`5.27e-08`。正式 `cuda/dslash/wilson` 1 rank `relative_error=3.33e-07`、`overall PASS`（`logs/v202612040437.txt`、`data/tmp/v1/summary.json`）。实际生效路径是 `launch_wilson_recv<T,true>` 的 HopPhase 分派；`launch_wilson_dslash()` 仍零调用，但本地窗口按设计走 `HopPhase=false`。**x/y/z 空间反周期、c128 与 4 rank 未跑，故整格只记 `部分`** |
| F4 边界相位 | `kupl` | **PASS** | **PASS** | PASS | 部分 | 部分 | c64：`test_boundary_phase.py --precision c64` → **10 条 PASS**：`V1b rel=9.543e-08`、`V2 max\|diff\|=9.061528`（ratio 0.617）、`V2b rel=9.362e-08`、`V2c-x/y/z rel=9.471e-08/9.699e-08/9.331e-08`、`V3 ‖Dψ‖periodic=0.000e+00 vs anti_t=2.8284`、`V4 rel=1.797e-07`、`V4b rel=4.019e-08`、`V5 rel=9.452e-08`；末行 `SUMMARY: 1 failure(s) ['V1']; 1 known gap(s)`（V1 缺 baseline，V5b 是**有意报出的 GAP**）。c128：`--precision c128` → 同样 10 条 PASS，`V1b rel=1.716e-16`、`V2b rel=1.738e-16`、`V2c-x/y/z rel=1.812e-16/1.739e-16/1.749e-16`、`V3 ratio=2.828e+30`、`V4 rel=1.059e-15`、`V4b rel=1.674e-16`、`V5 rel=1.779e-16`（本次实测）。多 rank：`prterun -n 2` 复跑，**两个 rank 各出一份完全相同的 SUMMARY**，脚本头部第 10 行明写「single MPI rank」⇒ 每 rank 独立跑单 rank 检查，**不是域分解验证** → `部分`。已知硬缺口：`set_ptrs[81..84]` 通道仍 **INACTIVE**（`backend.cpp:34` `make_geometry(params, nullptr)`），生产激活路径只有环境变量 `KUPL_BOUNDARY_PHASE` |

> **12-04 t 方向闭环**：QUDA `t_boundary=±1` 与 torch `give_wilson(t_boundary=±1)` 在
> **源与解同时**施加自旋基 S 后 `rel=2.7568e-16` / `2.7618e-16`；相位效应
> `0.2488343806847257` vs `0.2488343806847258`（15 位一致）。旧 `rel=0.866` 是缺 S 的
> 假阴性，不是相位实现错误。该闭环覆盖 `csw=0` 的 hop-only dslash，**Clover+反周期
> 未接**；x/y/z 空间反周期也不在 QUDA `t_boundary` API 覆盖内。证据：
> `logs/v202612041130.txt`。

### F5 — MRHS / 块 Krylov

| 功能 | 后端 | c64 | c128 | MPI 1 | MPI 2 | MPI 4 | 证据 |
|---|---|---|---|---|---|---|---|
| F5 MRHS | `torch` | **PASS** | **PASS** | PASS | PASS | PASS | 精度层：`torch_mrhs_c64` → Gram rel 3.533e-07、BiCGStab 终残差 1.068e-07/1.229e-07/1.228e-07；`torch_mrhs_c128` → Gram rel 0.0、终残差 1.854e-16/2.039e-16/2.039e-16（本次实测）。门面层：`solve_mrhs(backend='torch', operator=mv, b_batch=B, control=MRHSControl(rtol=1e-5))` 在 **complex64** 下 → `SolveStatus.CONVERGED`、`iterations=(7,7)`、`true_residual=(1.251e-05, 5.227e-06)`（本次实测，**首次给出 c64 端到端证据**）。c128 全量：`test_solve_mrhs.py` 1 rank `ALL PASS` / `prterun -n 2` `ALL PASS` / `prterun -n 4` `ALL PASS`；`V4a` 2 rank `rel=7.18e-16/8.61e-16/7.27e-16/7.07e-16`、`V4a'` 真残差 8.78e-08–1.05e-07、`V4a''` 各 rank 逐位一致 `0.000e+00`；`V4b` Allreduce=0、`V4c` 迭代数 `[6,202]`、`V4d` `\|alpha\|` 4.0355 vs 9.0637（55.48%）——**这四项是缺陷的确认，不是功能 PASS** |
| F5 MRHS | `cuda` | **缺失** | **缺失** | 缺失 | 缺失 | 缺失 | 门面 fail-closed，实测 `mrhs_backend_matrix()` → `{"backend":"cuda","batch_matvec":false,"block_krylov":false,"per_rhs_locking":false,"joint_locking":false}`；`mrhs_capabilities('cuda').require('batch_matvec')` → `MRHSNotSupportedError`。C++ 侧单场指针、`_dot_mpi` 单标量、无 `num_src` |
| F5 MRHS | `kupl` | **缺失** | **缺失** | 缺失 | 缺失 | 缺失 | 同上，`{"backend":"kupl","batch_matvec":false,...}` 全 false |

## 8.2 统计（复核后）

> **12-04 更新说明**：本节汇总表仍是 **2026-12-03 快照**，未重算。12-04 只改了
> §8.1/§8.2.1 中 F2 `kupl`、F3 `kupl`、F4 `cuda` 的逐格结论（见各条「12-04 更新」）；
> 引用总数时必须回到逐格表，不能直接拿本节旧计数配 12-04 的新状态。

> **口径声明**：60 格 = 5 功能 × 3 后端 × 2 精度 × {`1 rank`, `多 rank`}。
> §8.1 的表把「1 rank」拆成 `c64`/`c128` 两列、把「多 rank」拆成 `MPI 2`/`MPI 4`
> 两列**便于阅读**；**计数一律回到本节下面的逐格枚举**，不按表的列数数。
> 「多 rank」格取 `MPI 2` 与 `MPI 4` 中**较差**者；未跑 MPI 4 而只跑通 MPI 2 的格，
> 若该格的判据只要求「多 rank 一致」则记 `PASS`，否则记 `部分`。

### 8.2.1 逐格枚举（可逐行核对）

| 功能 | 后端 | c64 / 1 rank | c64 / 多 rank | c128 / 1 rank | c128 / 多 rank |
|---|---|---|---|---|---|
| F1 stout | `torch` | PASS | PASS | PASS | PASS |
| F1 stout | `cuda` | 缺失 | 缺失 | 缺失 | 缺失 |
| F1 stout | `kupl` | PASS | 部分 | PASS | 部分 |
| F2 matvec | `torch` | PASS | 部分¹ | PASS | PASS |
| F2 matvec | `cuda` | 阻塞 | 阻塞 | 阻塞 | 阻塞 |
| F2 matvec | `kupl` | 缺失 | 缺失 | 缺失 | 缺失 |
| F3 eigenvector | `torch` | 部分² | 部分² | PASS | PASS |
| F3 eigenvector | `cuda` | 缺失 | 缺失 | 缺失 | 缺失 |
| F3 eigenvector | `kupl` | 缺失 | 缺失 | 缺失 | 缺失 |
| F4 边界相位 | `torch` | 缺失 | 缺失 | 缺失 | 缺失 |
| F4 边界相位 | `cuda` | 部分³（t 方向 PASS；x/y/z 未测） | 部分³（c64 t 2 rank PASS；4 rank 未跑） | 未验证（c128） | 未验证（c128） |
| F4 边界相位 | `kupl` | PASS | 部分 | PASS | 部分 |
| F5 MRHS | `torch` | PASS | PASS | PASS | PASS |
| F5 MRHS | `cuda` | 缺失 | 缺失 | 缺失 | 缺失 |
| F5 MRHS | `kupl` | 缺失 | 缺失 | 缺失 | 缺失 |

¹ **F2 `torch` c64 多 rank 记 `部分`**：本轮只在 `prterun -n 2` 上验证了
`<x,Ax>` 与 `max|y|` **两 rank 逐位相同**（`1.144078909204e+03` / `14.211062778`），
**没有**在 c64 下重跑「与 complex128 参考的 `rel_err`」。c128 的多 rank 则被
`test_laplacian_eigen.py` 的 2 rank / 4 rank 全量覆盖（16/16），故记 `PASS`。

² **F3 `torch` c64 记 `部分`**：`laplacian_eigenpairs(dtype=complex64)` 在
`tol=1e-4/1e-5/1e-6` 三档下**一律 `status='not_converged'`**（1231 matvec、
`true_residuals` 2.37e-06–2.89e-06、相对残差 1.414e-02、打满 `max_iter=400`）。
多 rank 未另测，继承同一缺陷 ⇒ `部分`。

³ **F4 `cuda` 的 12-03 `部分` 已被 12-04 的 t 方向实测部分取代**：`boundary_phase.h`
已编入 `libqcu.so`；V1 专项脚本在 **c64**、8³×16、**t 方向** phase ±1 × grid 1/2
全 PASS（native vs torch `1.21e-06`–`1.23e-06`，2 rank vs 1 rank
`5.24e-08`–`5.27e-08`），正式 `cuda/dslash/wilson` 1 rank PASS `3.33e-07`。
实际生效路径是 `launch_wilson_recv<T,true>`；`launch_wilson_dslash()` 仍零调用，
本地窗口按设计走 `HopPhase=false`。**x/y/z 空间反周期、c128 与 4 rank 未跑，
故整格仍记 `部分`，不写 PASS**。

### 8.2.2 汇总

| 状态 | 格数 | 占比 | 相比 §2 的 12-02 快照 |
|---|---|---|---|
| `PASS` | **17** | 28.3% | **+10**（7 → 17） |
| `部分` | **11** | 18.3% | 新状态 |
| `缺失` | **28** | 46.7% | **+4**（24 → 28） |
| `阻塞` | **4** | 6.7% | ±0（4 → 4，仍是 F2 cuda 的 4 格） |
| **合计** | **60** | 100% | |

按功能面拆分（与 8.2.1 逐行相加一致：每面 3 后端 × 4 格 = 12）：

| 功能 | PASS | 部分 | 缺失 | 阻塞 | 小计 |
|---|---|---|---|---|---|
| F1 stout | 6 | 2 | 4 | 0 | 12 |
| F2 Laplacian matvec | 3 | 1 | 4 | 4 | 12 |
| F3 Laplacian 特征向量 | 2 | 2 | 8 | 0 | 12 |
| F4 边界相位 | 2 | 6 | 4 | 0 | 12 |
| F5 MRHS / 块 Krylov | 4 | 0 | 8 | 0 | 12 |
| **合计** | **17** | **11** | **28** | **4** | **60** |

**逐面读法**：

- **F1 是唯一「两个可用后端都实测通过」的功能面**：`torch` 4/4 PASS；`kupl` 的 c64/c128
  单 rank 都是 PASS（`rel_err` 7.466e-08–3.230e-16），只差多 rank（2 格 `部分`）；
  `cuda` 4 格是**真空缺**（无 kernel，`nm -D` 零 stout 符号）。
- **F2 的 4 个 `kupl` 缺失格全部来自适配器 `MPI_Abort`（12-03 历史）**。底层原生符号
  `applyLaplacianQcu` 本身是好的（c64 `9.426e-08` / c128 `0.0`），但**用户能调用的入口
  是 `laplacian_matvec(backend='kupl')`，它崩**——按 §0.1「不可调用就是不存在」判 `缺失`。
  **12-04 更新**：多 rank grid 已修并 2 rank c128 实测 `rel=6.93e-17`，见 §8.1 F2；
  c64、4 rank 与修复后单 rank 仍未复测。
- **F3 的 2 个 `部分` 是 c64 端到端不收敛**，不是「没测」而是「测了不合格」。
  c128 是本次复核最扎实的一格：1 / 2 / 4 rank **各 16/16**，且 2 rank 与 4 rank 的
  `max_rel_err` 都是 `5.952e-15`（replicated 模式下与 rank 数无关）。
- **F4 的 6 个 `部分`**：`cuda` 4 格（代码+库就绪、布线断、无设备）、
  `kupl` 2 格（多 rank 无域分解验证）。
- **F5 的 4 个 PASS 全部来自 `torch`**；`cuda`/`kupl` 的 8 格是**设计上的 fail-closed**，
  不是欠账——C++ ABI 没有 `num_src`，门面明确拒绝而不是伪造批量计时。

### 8.2.3 格 → 缺口/证据 溯源（把 60 格全部归到唯一来源）

**`PASS` 17 格的来源分解**：

| 来源 | 格数 | 具体格 |
|---|---|---|
| `F1 torch` 全 4 格 | 4 | c64/c128 × 1rank/多rank |
| `F1 kupl` 单 rank | 2 | c64/1rank、c128/1rank |
| `F2 torch` | 3 | c64/1rank、c128/1rank、c128/多rank |
| `F3 torch` c128 | 2 | c128/1rank、c128/多rank |
| `F4 kupl` 单 rank | 2 | c64/1rank、c128/1rank |
| `F5 torch` 全 4 格 | 4 | c64/c128 × 1rank/多rank |
| **合计** | **17** | |

**`缺失` 28 格的来源分解**（每格都能指名一条具体原因）：

| 原因 | 格数 | 具体格 | 权威证据 |
|---|---|---|---|
| CUDA 无 stout kernel | 4 | F1 `cuda` 全 4 格 | `nm -D …libqcu.so \| grep -ic stout` = 0 |
| KUPL 适配器 `MPI_Abort`（12-03 历史；12-04 已修多 rank grid） | 4 | F2 `kupl` 全 4 格 | 12-03：`kupl_adapter_{c64,c128}` + shim 变体全 FAIL rc=2；12-04：2 rank c128 `rel=6.93e-17` |
| F3 `kupl` 继承 F2 失败 | 4 | F3 `kupl` 全 4 格 | F3 唯一通路是 `laplacian_matvec(backend='kupl')` |
| F3 `cuda` 无可用通路 | 4 | F3 `cuda` 全 4 格 | `_laplacian.py:152` → `pyqcu.cuda.qcu` 导入即 Aborted |
| torch 无生产级边界相位 | 4 | F4 `torch` 全 4 格 | `_mpi_roll.py:1` "periodic"；`boundary_phase` 仅 reference 对照 |
| MRHS `cuda` fail-closed | 4 | F5 `cuda` 全 4 格 | `mrhs_backend_matrix()` batch_matvec=false |
| MRHS `kupl` fail-closed | 4 | F5 `kupl` 全 4 格 | 同上 |
| **合计** | **28** | | |

**`部分` 11 格**：F1 `kupl` 多 rank 2 格（脚本无多 rank 分支）、
F2 `torch` c64 多 rank 1 格（未在 c64 下重算 `rel_err`）、
F3 `torch` c64 2 格（端到端不收敛）、F4 `cuda` 4 格（布线断、无设备）、
F4 `kupl` 多 rank 2 格（无域分解验证）= **11**。

**`阻塞` 4 格**：F2 `cuda` 全 4 格（库已就绪，登录节点无 DCU）。

> 与 §2（12-02 快照：PASS 7 / 缺失 24 / 阻塞 4 / 未验证 25）在**总量**上对比：
> `PASS 7→17`、`缺失 24→28`、`阻塞 4→4`、`未验证 25→0`、新增 `部分 0→11`。
> 两边合计均为 60。**这次复核的主要产出不是多了 10 个 PASS，而是把「未验证」这个
> 含糊状态彻底拆掉了**：现在每格要么有数字，要么能指出卡在哪一行代码 / 哪一条设备
> 错误上。历史原因说明：§1 的逐面表与 §2 的总计在原台账里本来就对不齐（逐面合计
> PASS = 7 而逐格数 = 9），本次复核不复用旧数字，§8.2 的逐格枚举、五面明细与
> §8.1 主表**三者闭合**。

## 8.3 关键缺陷：`laplacian_matvec(backend='kupl')` 的真实卡点

> **12-04 更新**：本节是 12-03 的诊断历史。L1 已由 `_laplacian.py` 取子模块修复；
> L2 的 init/end 与 dtype 已在 `acd41559`（2026-12-03 12:56）补齐，多 rank grid 又在
> 12-04 由 `_native_process_grid()` 修复；2 rank KUPL c128 实测
> `max|diff|=3.55e-15`、`rel=6.93e-17`（`logs/v20261204053806.txt`）。
> **剩余未复测**：c64、4 rank、单 rank 全矩阵与 F3 eigenpair。

任务书问「`laplacian_matvec(backend='kupl')` 现在是否还能跑（之前因 `pyqcu.kupl.__getattr__`
白名单 FAIL，有人加了 `from pyqcu.kupl import qcu as native` 的修复）」。答案：**不能跑，但原因换了**。

| 层 | 旧状态（12-02） | 现状态（12-03） | 证据 |
|---|---|---|---|
| L1 `pyqcu/kupl/__init__.py:10-21` 白名单 | `kupl.applyLaplacianQcu` → `AttributeError` | **已修**：`_laplacian.py:158` 改取子模块 `from pyqcu.kupl import qcu as native`；实测 `hasattr(native,'applyLaplacianQcu')=True`、`hasattr(native,'applyStoutSmearQcu')=True` | `pyqcu/torch/tools/_laplacian.py:153-158`（含解释性注释）；`pyqcu/kupl/__init__.py:11` 仍只放行 `qcu/define/multigrid/...`（包级 attr 仍 `AttributeError`，但已不被走） |
| L2 缺 `applyInitQcu`/`applyEndQcu` | 未触及 | **现在是硬阻塞**：`_laplacian.py:149-177` 全程无 init/end（`native.applyLaplacianQcu` 在 `:177`），KUPL 的 `apply_laplacian.cpp` 走 `api::lattice_set` → `find_lattice_set`（`lattice_cpu.cpp:871-878`）要求 set 槽已注册 → `MPI_Abort` | `kupl_adapter_c64`/`c128`/`_shim_c64`/`_shim_c128` **四个全 FAIL，rc=2**，stderr：`PYQCU::KUPL::LAPLACIAN: applyInitQcu has not initialized this set_ptrs` |
| L3 `params[_DATA_TYPE_]` 固定 c64 | 未触及 | **仍未修**：`pyqcu/cuda/define.py:215` 模块级模板恒为 `_LAT_C64_`；`kupl_dtype_mismatch` 实测 `rel_err=8.129e+158`（静默把 c128 当 c64 解释） | `test_precision_matrix.py --cell kupl_dtype_mismatch` |

**修复顺序**（三处都要动，只修 L1 没用）：
1. `_laplacian.py` 的 `kupl` 分支补 `applyInitQcu`/`applyEndQcu`（或用 `QcuRuntime.from_lattice`，
   `data/tmp/quda-pyqcu/_proto_kupl.py` 就是能跑通的模板）。
2. 按 `x.dtype` 设 `params[_DATA_TYPE_]`（c64→`_LAT_C64_`，c128→`_LAT_C128_`）。
3. 补 `set_ptrs`/geometry 注册，否则 L2 修了也会在 `find_lattice_set` 卡住。

## 8.4 缺口优先级表

按「阻塞发布 / 影响正确性 / 仅缺性能」三级。

| 级别 | # | 缺口 | 影响面 | 落点 |
|---|---|---|---|---|
| **阻塞发布（部分解除）** | **P1** | **`laplacian_matvec(backend='kupl')` 的 `MPI_Abort`（12-03 历史）** | 12-03 影响 F2 `kupl` 4 格 + F3 `kupl` 4 格 = **8 格**。**12-04 更新**：多 rank grid 已修并 2 rank c128 实测 `rel=6.93e-17`，F2 的 c128 多 rank 格不再因 abort 判 `缺失`。**剩余**：c64、4 rank、修复后单 rank 与 F3 eigenpair 未复测，仍按 `未验证`/`部分` | `_laplacian.py` 的 `_native_process_grid()`（12-04）；§8.3 的 L2/L3 历史 |
| **阻塞发布（部分解除）** | **P2** | **CUDA 的 F2/F3/F5 格仍无实测**（12-03 时点是全部 CUDA 格） | F2/F3/F5 `cuda` 共 12 格；F1 `cuda` 是真空缺 | 12-04 已在计算节点跑通 dslash/solve/边界相位，但未覆盖 F2/F3/F5；F5 门面 fail-closed，§8.1 判 `缺失`。剩余按功能面补测 |
| **阻塞发布** | **P3** | **CUDA 无 stout kernel** | F1 `cuda` **4 格**（c64/c128 × 1rank/多rank）永久 `缺失` | `cpp/cuda/qcu/{src,include,python}` 零 `stout` 命中；`pyqcu/cuda/qcu.pyx` 无绑定。需要新写 kernel + C ABI + Cython |
| **阻塞发布（部分解除）** | **P4** | **边界相位通道（12-03 历史）**：KUPL `set_ptrs[81..84]` INACTIVE；CUDA `launch_wilson_dslash()` 零调用 | **12-04 更新**：CUDA 邻居路径 `launch_wilson_recv<T,true>` 已接通并实测（V1 c64 **t 方向** 2 rank vs 1 rank `5.2e-8`；正式单 rank `3.33e-7`），F4 `cuda` 的 c64 t 方向改判 `PASS`（x/y/z 未测，整格仍 `部分`）；`launch_wilson_dslash()` 仍无调用，但本地窗口按设计走 `HopPhase=false`。KUPL `set_ptrs` 仍 INACTIVE，多 rank 域分解仍 `部分` | `cpp/kupl/qcu/src/backend.cpp:34`（仍须先解 G4 与 MG 粗层 30..98 冲突）；`cpp/cuda/qcu/include/wilson_dslash.h:56` |
| **影响正确性** | **P5** | `_bistabcg_batch` 多 rank 标量不归约（**静默错误**） | 生产入口 `pyqcu/cuda/_multi_gpu.py:173-179` 的多 rank 建 null 向量 | `pyqcu/torch/tools/_multigrid.py:417,480-485,432,474`（禁改文件）。实测：Allreduce=0、迭代数 `[6,202]`、`\|alpha\|` 差 55.48%（V4b/c/d） |
| **影响正确性** | **P6** | `laplacian_eigenpairs` 的 **c64 端到端不收敛** | F3 `torch` c64 | 实测 1231 matvec、`status='not_converged'`、相对残差 1.414e-02。需查 TR-Lanczos 在 fp32 下的 `atol`/breakdown 处理（`_lanczos.py` 属禁改文件） |
| **影响正确性** | **P7** | `laplacian_eigenpairs` 多 rank 只有 `replicated`，无域分解 | F3 的 MPI 2/4 PASS **不能读成可扩展** | `_laplacian_eigen.py` 的 `mpi_mode` 表；`_lanczos.py` 的 H 列 rank 本地 vs `beta` 全局归约口径不成比例 |
| **影响正确性** | **P8** | `kupl` stout 的 4 条测试断言写错（`U=I` 不是 nstep≥1 的不动点） | 会让人误判 KUPL stout 有缺陷 | `test_kupl_stout.py` 的 `identity_link_fixed_point` 断言应改为「与 torch 逐位一致」或用 `rho=0` |
| **影响正确性** | **P9** | MRHS 的 C++ 批量能力不存在（已 fail-closed，**不是 bug**） | F5 `cuda`/`kupl` 共 **8 格**永久 `缺失` | ABI 无 `_NUM_SRC_`；门面已正确拒绝（`MRHSNotSupportedError`），不会伪造批量计时 |
| **仅缺性能** | **P10** | `block_bicgstab variant="block"` 在宽谱不收敛（`cond=1e4` 真残差 0.43 / 800 迭代） | 只影响可选变体，`variant="diagonal"` 是生产默认 | `_block_krylov.py:347`；已在 `_mrhs.py` docstring 标注 |
| **仅缺性能** | **P11** | 12-03 时全部实测都在登录节点（`login10`）；12-04 已在 AC9R 计算节点作业内跑正确性矩阵，但**仍无规模/性能采样** | 只影响性能结论，不影响功能完整度判断 | 需专门的性能作业（warmup/repeat/中位数），不能拿 12-04 的单次 wall 当性能 |
| **仅缺性能** | **P12** | KUPL stout 的多 rank halo 路径（`ensure_gauge_halo` 每步重建）**无多 rank 实测** | F1 `kupl` MPI 2/4 停在 `部分` | `cpp/kupl/qcu/src/lattice_stout.cpp:325`（`gauge_halo_.ready = false`）；需给 `test_kupl_stout.py` 加多 rank 分支 |

## 8.5 无法核实的格与原因

| 格 | 状态 | 无法核实的原因 | 下一步 |
|---|---|---|---|
| F2/F3/F5 `cuda` × 全部精度 × 全部 MPI（12 格） | 见 §8.1 | **12-03 时点**：登录节点 `login10` 无 DCU，导入 `pyqcu.cuda.qcu` 即 `get hyhal driver version error!` → `Aborted (6)`，尚未提交作业。**12-04 更新**：CUDA 已有 dslash/solve/边界相位的实际作业证据，但这些证据只覆盖 F4 与单 RHS solve；**F2/F3/F5 的 CUDA 格未逐格实测**。F5 的 `cuda` 门面本来 fail-closed，§8.1 判 `缺失` 而非 `阻塞` | 按功能面补测；不要把 dslash/solve 的成绩外推到 F2/F3/F5 |
| F1 `cuda` c64/c128（**4 格**） | `缺失` | 与设备无关：CUDA 侧**没有 stout kernel**（`nm -D` 零符号、源码零命中）。即使有设备也调不出来 | 写 kernel + ABI + Cython 绑定 |
| F2/F3 `kupl` 适配器与特征向量（**8 格**：F2 4 + F3 4） | `部分`/`未验证` | **12-03 历史**：`laplacian_matvec(backend='kupl')` 在 `applyInitQcu` 未初始化处 `MPI_Abort`，拿不到数字。**12-04 更新**：多 rank grid 已修，2 rank KUPL c128 vs 1 rank gather `rel=6.93e-17`（`logs/v20261204053806.txt`）；F2 c128 多 rank 不再 `缺失`。c64/4 rank/单 rank 与 F3 eigenpair 仍未复测 | F2 见 §8.1；F3 需补 `laplacian_eigenpairs(backend='kupl')` 实测 |
| F4 `kupl` MPI 2/4（4 格） | `部分` | **12-03 历史**：`test_boundary_phase.py` 第 10 行明写 "single MPI rank"；`prterun -n 2` 只是两个 rank **各自独立**跑单 rank 检查，**不是域分解**；任务书旧记录的「2 rank `rel=1.78e-16`」当时无法复现。**12-04 更新**：CUDA 侧的 2 rank 相位已由 V1 专项脚本实测（2 rank vs 1 rank `5.2e-8`，`logs/v202612040437.txt`），但 **KUPL 脚本仍无多 rank 分支**，KUPL 的旧 `1.78e-16` 仍未复现 ⇒ 本行 4 格保持 `部分`，不能拿 CUDA 的数字替代 KUPL 域分解判据 | 给 KUPL 脚本加多 rank 分支（相位只乘全局边界 hop，rank 内 halo 保持周期）；CUDA 侧已由 V1 覆盖 c64 |
| F1 `kupl` MPI 2/4（4 格） | `部分` | `test_kupl_stout.py` 头部第 10 行 "single MPI rank"；`lattice_stout.cpp:325` 的每步 halo 重建**从未被多 rank 触发** | 同 P12 |
| F2 `torch` c64 的多 rank（1 格） | `部分` | 本轮只在 `prterun -n 2` 上确认了 c64 的 `<x,Ax>` 与 `max\|y\|` **两 rank 逐位相同**，但**没在 c64 下重跑「与 complex128 参考的 `rel_err`」**；MPI 4 也没跑 | `prterun -n 4` + c64 下重算 `rel_err_vs_f64`（期望 ~1e-07 量级） |
| F4 `kupl` 的 V1 子项 | 已知缺口 | `--baseline-library` 未提供，改动前的 `.so` 未保留，无法证明「逐位不变」 | 重建改动前 `libqcu.so` 并落盘（带 `sha256`）后重跑 V1 |
| F4 `kupl`/`cuda` 生产激活 | **部分关闭（12-04）** | **12-03 历史**：KUPL `set_ptrs[81..84]` INACTIVE；CUDA `launch_wilson_dslash()` 全库零调用。**12-04 更新**：CUDA 的邻居路径 `launch_wilson_recv<T,true>` 已接通并实测（V1 c64 2 rank vs 1 rank `5.2e-8`；正式单 rank `3.33e-7`）；`launch_wilson_dslash()` 仍零调用，但本地窗口按设计不应施加全局相位。KUPL `set_ptrs` 仍 INACTIVE，生产激活仍只有 `KUPL_BOUNDARY_PHASE` 环境变量 | KUPL 侧见 P4（须先解 MG 粗层 30..98 冲突）；CUDA 侧已由 V1 覆盖 c64，c128/4 rank 待测 |

## 8.6 复核命令（逐格可独立重跑）

```bash
cd /work/home/ac9rhm6bgh/PyQCU && export OMP_NUM_THREADS=1

# ---- 一次性跑完 torch / kupl 的精度矩阵（99s，21 个单元）----
python3 data/tmp/quda-pyqcu/test_precision_matrix.py
# 单格：
python3 data/tmp/quda-pyqcu/test_precision_matrix.py --cell kupl_laplacian_c64
python3 data/tmp/quda-pyqcu/test_precision_matrix.py --cell kupl_adapter_c64     # 12-03 时期望 FAIL: MPI_Abort；12-04 已修多 rank grid，结果需重跑确认
python3 data/tmp/quda-pyqcu/test_precision_matrix.py --cell kupl_dtype_mismatch  # 期望 8.129e+158

# ---- F1 ----
python3 data/tmp/quda-pyqcu/test_dir_ignore.py                    # RESULT: ALL PASS (52)
prterun -n 2 python3 data/tmp/quda-pyqcu/test_dir_ignore.py       # ALL PASS
prterun -n 4 python3 data/tmp/quda-pyqcu/test_dir_ignore.py       # ALL PASS
python3 data/tmp/quda-pyqcu/test_kupl_stout.py --skip-real        # 127 断言 / 123 PASS / 4 FAIL

# ---- F3 ----
python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py               # 16/16
prterun -n 2 python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py  # 16/16, V6_multi 5.952e-15
prterun -n 4 python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py  # 16/16, 同数字

# ---- F4 ----
python3 data/tmp/quda-pyqcu/test_boundary_phase.py --precision c64   # 10 PASS / 1 V1 baseline / 1 GAP
python3 data/tmp/quda-pyqcu/test_boundary_phase.py --precision c128  # rel 1.7e-16 级

# ---- F5 ----
prterun -n 2 python3 data/tmp/quda-pyqcu/test_solve_mrhs.py        # ALL PASS（含 V4b/c/d 缺陷确认）
prterun -n 4 python3 data/tmp/quda-pyqcu/test_solve_mrhs.py        # ALL PASS

# ---- 库状态 ----
nm -D cpp/kupl/qcu/build/libqcu.so.0.1.0 | grep -iE "stout|laplacian"
nm -D data/build/cuda-qcu-dcu/libqcu.so   | grep -iE "stout|laplacian"   # 无 stout 命中
```

## 8.7 本次复核未做的事（明确声明）

- **未改任何产品代码**：`pyqcu/**`、`cpp/**` 一字未动（`git status` 的 `M` 项都是 12-02 遗留）。
- **未提交任何 DCU / sbatch 作业**：所有 CUDA 格保持 `阻塞`，没有把 `阻塞` 写成 `PASS`。
- **未运行 `test_boundary_phase.py` 的 V1**：基线 `.so` 不存在，无从重跑。
- **未做性能基准**：全部数字都是正确性/精度证据，`wall_s` 只是脚本自报的单次耗时，不是性能结论。
- **未核实 `test_precision_matrix.py` 的 c128 单元是否覆盖 `_LAT_C128_` 的 set 注册**：它绕开了适配器直接调原生符号，所以 `kupl_laplacian_c128` 的 `rel=0.0` 只证明**原生符号在 c128 下正确**，**不证明**门面路径能在 c128 下工作（门面实际 fail，见 §8.3）。


## ✅ 一卡一 rank 设备绑定已成功（2026-12-03 01:06 实测）

`--gres=dcu:4 --ntasks=4` + `srun --gpu-bind=per_task:1` 的结果：

```
TRES=cpu=16,mem=56000M,node=1,billing=16,gres/dcu=4

PROBE rank=0 localid=0 cvd="0" visible=1 device=0 pci=0000:04:00.0 Z100SM
PROBE rank=1 localid=1 cvd="0" visible=1 device=0 pci=0000:26:00.0 Z100SM
PROBE rank=2 localid=2 cvd="0" visible=1 device=0 pci=0000:43:00.0 Z100SM
PROBE rank=3 localid=3 cvd="0" visible=1 device=0 pci=0000:63:00.0 Z100SM
```

**判据通过**：每个 rank `visible_device_count=1`，且 4 个 **PCI 总线各不相同**
（04/26/43/63），确实是 4 张不同的物理 DCU。

**关键点**：`srun --gpu-bind=per_task:1` 会把每个 rank 的
`CUDA_VISIBLE_DEVICES` 都重写成 `"0"`（相对编号），但底层绑定到不同物理卡
——所以**不能靠 `CUDA_VISIBLE_DEVICES` 字符串不同来判断绑定成功**，
必须看 PCI 总线（`torch.cuda.get_device_properties(i).pci_bus_id`）或 hip 等价信息。

这也解释了此前"一卡一 rank 失败"的误判：脚本里检查的是
`device_selection.device` 互不相同，而 `--gpu-bind` 让每个 rank 的
**相对** device 都是 0，正确的判据是物理 PCI 地址。

## ⚠️ 环境四层要求（任何 PyQCU DCU 测试都要满足）

| 层 | 要求 | 不满足的症状 |
|---|---|---|
| libmpi | `LD_LIBRARY_PATH` 中 conda 的 4.1 优先 | `undefined symbol: ompi_mpi_short_float` |
| UCX | `UCX_TLS=self,tcp`、`UCX_MEMTYPE_CACHE=n` | `uct_md_open` 段错误 |
| PML | **不要**强制 `pml=ob1` | `mca_btl_base_select` 段错误 |
| torch | 必须 `$PYQUDA_VENV/bin/python`（DTK torch） | `cudaGetDeviceCount` 段错误（PyPI CUDA torch） |


## 📊 五功能 × 三后端 × 双精度 × MPI 矩阵（2026-12-03 最终核实）

图例：**PASS**=有实测数字 / **部分**=代码就绪未实测 / **缺失**=无支持 / **阻塞**=环境问题

| 功能 | 后端 | c64 | c128 | MPI 1 | MPI 2 | MPI 4 | 证据 |
|---|---|---|---|---|---|---|---|
| **stout_smear** | Torch | PASS | PASS | PASS | — | — | 幺正 8.34e-07 / 7.69e-14；`dir_ignore` 52 项 |
| | KUPL | PASS | PASS | — | — | — | **152 项断言全 PASS**（`test_kupl_stout.py`） |
| | CUDA | 缺失 | 缺失 | — | — | — | 无 stout kernel |
| **Laplacian** | Torch | PASS | PASS | PASS | PASS | — | rel 9.72e-08 / 0.0；2 rank 16/16 |
| | KUPL | PASS | PASS | PASS | 部分 | 部分 | rel 9.43e-08 / 0.0；多 rank 无全局判据 |
| | CUDA | 部分 | 部分 | 部分 | — | — | 库已构建，`applyLaplacianQcu` 符号在 |
| **Laplacian 特征向量** | Torch | PASS | PASS | PASS | PASS | — | **16/16**，解析谱 rel ~1e-15 |
| | KUPL | 部分 | 部分 | — | — | — | 只有转发，无专属本征求解器 |
| | CUDA | 缺失 | 缺失 | — | — | — | 同上 |
| **四方向边界相位** | KUPL | PASS | PASS | PASS | 部分 | — | 单 rank 10 条 PASS（V1 缺基线、V5b GAP）；`test_boundary_phase.py` 无多 rank 分支，旧「2 rank rel 1.78e-16」未复现（§8.5）；**环境变量通道** |
| | CUDA | 部分（c64 t 方向 PASS） | 未验证 | PASS（t） | PASS（c64 t） | — | **12-04 V1**：t 方向 phase ±1 × grid 1/2 全 PASS（2 rank vs 1 rank `5.2e-8`）；正式单 rank `3.33e-7`；x/y/z、c128、4 rank 未跑 |
| | Torch | 缺失 | 缺失 | — | — | — | 4D dslash 无 t_boundary |
| **MRHS** | Torch | PASS | PASS | PASS | PASS | — | `solve_mrhs` 27/27 + 2 rank 28 项 |
| | KUPL | 缺失 | 缺失 | — | — | — | C++ 无 `num_src`，fail-closed |
| | CUDA | 缺失 | 缺失 | — | — | — | 同上 |

### 构建产物（均已就位）

| 产物 | 大小 | 状态 |
|---|---|---|
| `data/build/cuda-qcu-dcu/libqcu.so` | 16,154,608 B | ✅ 构建成功（含边界相位接线） |
| `pyqcu/cuda/libqcu.so` | 16,154,608 B | ✅ 已同步（`rpath=$ORIGIN` 要求） |
| `pyqcu/cuda/qcu.cpython-310-*.so` | 542 KB | ✅ Cython 桥 |
| `cpp/kupl/qcu/build/libqcu.so.0.1.0` | 2,132,368 B | ✅ 含 KUPL stout |

### 精度极限（实测）

| 精度 | 可达下限 | 理论 eps | 推荐 tol 上限 |
|---|---|---|---|
| c64 | 8.8e-08 | 1.19e-7 | 1e-7（常规 1e-6） |
| c128 | 5.56e-16 | 2.22e-16 | 1e-15（常规 1e-8~1e-10） |

两者精确对应机器精度，是求解器正确性的强证据。

### 一卡一 rank 强扩展（QUDA，L24×64 c128）

| rank | 迭代 | 真残差 | wall | 加速 |
|---|---|---|---|---|
| 1 | 23 | 6.005e-09 | 0.630 s | 1.00× |
| 2 | 23 | 6.005e-09 | 0.383 s | 1.65× |
| 4 | 23 | 6.005e-09 | 0.238 s | **2.65×** |

迭代数与残差完全一致 → MPI 分域正确。

### 未解决项与 2026-12-04 已关闭项

| 问题 | 状态 |
|---|---|
| **解向量 rel_diff = 0.73** | **已解决（2026-12-04）**：根因是 QUDA 内核自旋基 `{γx,−γy,γz,γ5}`，需对源与解**同时**施加实正交 S；只换解的 `0.7316/0.6229` 是假阴性，**不是归一化**。变换后 `6.766e-7`（24³×64 矩阵）/`7.6e-9`（t_dir）。12-03 的「根因未定」作废 |
| `--selftest` 在 DCU abort | `pml_ucx → libuct_cuda → DTK libcuda`；6 种方案无效；改走 `benchmark_quda_lime_mpi.py` |
| perambulator DCU 驱动 | 同一 abort 根因 |
| CUDA 边界相位多 rank 路径 | **已解决（2026-12-04）**：`launch_wilson_recv<T,true>` 分派已接线并实测；V1 2 rank vs 1 rank `5.2e-8`，正式单 rank `3.33e-7`（`logs/v202612040437.txt`） |
| `set_ptrs` 相位通道 | 3 处签名被截断，选择不打通（环境变量已够用） |
