---
name: pyqcu-solver
description: |
  当任务涉及 pyqcu.torch.solver、pyqcu.solver.multigrid、Krylov，
  或需要比较、选择、排障 Legacy/Strict MultiGrid 与 cache 时使用。
---
# pyqcu.torch.solver + pyqcu.solver.multigrid

> **Strict-MultiGrid 事实弃用（2026-12-09）**：接口保留、仅作对照/参考；调用会发出 `StrictMultigridDeprecationWarning`。除非用户强制要求动 Strict-MG，后续批次不得更新或优化它；生产使用 Legacy-MultiGrid。

Iterative solvers for the Dirac equation D ψ = η.

`Legacy-MultiGrid` is the QCU default multigrid solver and the canonical
development/debug/optimization target. `Strict-MultiGrid` is explicit-only:
use it for comparison, algorithm reference, or special fallback, never as an
implicit default.

MultiGrid depth is guarded by both validated depth and actual coarse geometry.
Legacy is validated at two levels and warns above two; Strict is validated at
three levels and warns above three. Both variants also warn when the
post-process-grid, parity-compressed coarse lattice becomes too small, has a
volume below the safe threshold, is not divisible by the block, or leaves no
room for another stable transition. The warning is deliberately not a silent
fallback or a correctness claim. Experimental depths must pass both native and
independent full-operator residual gates, and distributed Legacy depth greater
than two is not a supported performance path.

> **警告：先验算 κ，再解释任何失败（`logs/v20261123.txt` §176）。**
> `mass=-0.277` 给出 `kappa = 1/(2*(-0.277)+8) = 0.1343003`，比自由
> `kappa_c = 1/8` 高 **7.4%**。单位 gauge（clover 项恒为零）或 `sigma=0.1`
> 近单位 gauge 上，Wilson-Clover 在 `cos p_x = 1/(2*kappa) - 3 = 0.723` 处有
> 精确/近零模，Schur 补奇异。实测（8 rank、grid `2 2 2 1`、跑满 1000 次迭代）：
> 相对残差停在 **7–12%**，各 rank 逐位相同且有限，不是 NaN、不是归约错。
>
> 由此三条判据，缺一条就会误判：
> - 这种输入上普通 BiCGStab 失败**不说明**求解器有问题；
> - null-vector 构建失败**不说明** builder 有问题——同一个集体 builder 已在
>   32/16/128 rank 上 PASS（§176）；
> - 在该输入上做的基比较**作废**：§176 把 §173 的 overlap `0.115` 与
>   “legacy 多抓 6.1x”一并撤销。**已在 `κ < κ_c` 上重测**（§182）：
>   [8,8,8,16]、`mass=+0.1`、两套基各由对应 builder 在计算节点构建并 `PASS`，
>   单向量门禁 ρ=1.000000、稠密随机向量达容量 `1/96`；结论是 legacy 基在
>   k≥2 上多抓 **1.07–1.38×（中位约 1.3×）**，不是 6.1×——符号对、量级错五倍。
>   ρ 随残差变光滑从 0.015 升到 0.088（容量 0.0104，上界 0.1021），仍远小于 1。
>   完整表见 `logs/v20261123.txt` §182；6.1× 与 overlap `0.115` 仍然不得引用
>   （`overlap` 这个打印已随 2026-11-25 删除的修正诊断一起消失）。
>   **按迭代数复核（§185，比 ρ 更硬）**：同一分配、`E=2`、两套基各由自己 builder 建，
>   `MG_LEVEL_ITERS` 给出 legacy `level0=37 level1=21`、inverse `level0=38 level1=8`，
>   两者都接受 8 次修正；墙钟 2.0372/2.0753 vs 2.0095 s。所以旧基**确实**省下
>   **1 次细迭代**（38→37，重复运行仍是 37），却在粗层多花 **2.6 倍**迭代——
>   更光滑的基抓得多，但粗算子条件数更差。净结果是 legacy **慢 1.4–3.3%**。
>   结论：**"旧基更好"只在捕获率与那 1 次迭代上成立，兑换不成收益**。
>
> 收紧 `--atol` 无效，换 seed 无效；只能换**热化** gauge 重跑。远端判读表见
> [`pyqcu-testing/references/remote-l48-experience.md`](../pyqcu-testing/references/remote-l48-experience.md)。

## MultiGrid cache 路线选择

比较、选择、加载或排障 `33-tensor cache` 与 `Strict cache` 时，先读取
`references/mg-cache-comparison.md`。最少保持以下边界：

- 33-tensor cache 直接保存 `A_c=P†SP` 的 1 onsite + 8 nearest + 24 diagonal block，
  对应 compact odd coarse geometry。
- Strict cache 保存 `V/Yhat/(X,X^-1)`，粗层保持 full lattice；raw `Y` 不是普通
  solve 的必需运行期资产。
- 两种 cache 的槽序、geometry、C++ kernel 和生命周期不同，不能改名或重排后互载。
- cache 性能必须分别记录验证/加载、setup、首次 workspace 和 solve；不要把两者边界混成
  同一 `setup_seconds`。
- 同输入 c64 两级、`nvec=12` 的现有 CUDA 记录中，Legacy 的实际 fine-only solve
  设备峰值低于 Strict；Strict 的 full-coarse assets、fine transfer 和 FGMRES arena
  更大。Legacy 记录尚未执行 coarse V-cycle，不能写成 MG 算法级普适结论。详见
  [`docs/legacy_vs_strict_mg_memory_20261023.md`](../../docs/legacy_vs_strict_mg_memory_20261023.md)。

需要从正式文档核对 legacy/Strict/QUDA 的算法路径、默认值和粗算子表示时，读取
[`pyqcu-docs/references/extracted-guidance.md`](../pyqcu-docs/references/extracted-guidance.md#4-qcustrict-与-quda-multigrid)。
跨 Torch/CUDA/KUPL 的统一架构见
[`docs/qcu_unified_backend_strategy_20261023.md`](../../docs/qcu_unified_backend_strategy_20261023.md)。
`pyqcu.api` 的 P0 配置、结果、能力、资产清单和 Protocol 已实现，现有
`Multigrid.solve_result()` 只映射后端已暴露字段；`create_backend()` 和完整 backend
工厂尚未实现。契约主责技能为 [`pyqcu-api/SKILL.md`](../pyqcu-api/SKILL.md)，正式原文见
[`docs/api_contract.md`](../../docs/api_contract.md)。

## CUDA execution topology

CUDA/GPGPU 生产程序保持一 Python 进程 = 一 MPI rank = 一设备；跨设备 MG 通过
MPI 格点分域。`MultiGpuMultigrid` 是显式调用的测试专用例外，不得作为 solver
默认驱动。完整规则见
[`pyqcu-cuda/SKILL.md`](../pyqcu-cuda/SKILL.md#cuda-production-topology)。

## 三后端统一接口与资源复用

Krylov/BiCGStab/CG、Legacy/Strict MultiGrid 和 MG cache 的公共签名、返回对象、能力门禁
与后端差异边界以
[`pyqcu-api/SKILL.md`](../pyqcu-api/SKILL.md#三后端统一接口强制规范) 为唯一权威源。
高层调用统一使用 `Solver`/`Krylov`、`Multigrid` 和 `MultigridCache`；backend-specific
类只负责适配。新增公共入口前先复用或扩展现有选择器，不建立平行包装。

存在 identity 已验证的 MG cache、已构建后端库、已生成测试输入或可续构建对象时，直接复用；
cache 命中必须先通过 manifest、gauge/physical identity、shape/dtype 和 tensor digest 校验，
然后跳过 Galerkin/null-space 重建。只有资源缺失、identity 不匹配或内容损坏时才重建，并在
报告中区分 `cache_hit`、验证/加载时间与真实 solve 时间。

## CUDA 混合路径约定（2026-08-14）

- `_matvec`/`_restrict_cuda`/`_prolong_cuda`/`_coarse_dslash_cuda` 的 C++ 调用后必须
  `torch.cuda.synchronize()`（C++ 私有流写固定输出缓冲，与 torch 默认流无跨流同步）。
- BiCGStab breakdown 自动重启（保留 x/r，重置影子向量与系数，阈值 1e-20 +
  alpha/omega 有限性检查），不再抛 RuntimeError。
- 原生 Clover BiCGStab 的真混合精度（c64 Krylov + c128 解/真残差、reliable
  update/restart）是环境变量 opt-in：`PYQCU_CLOVER_BISTABCG_MIXED=1`（仅 c128 +
  standalone G40 路径）；2026-12-16 起 **支持多 rank**（MPI allreduce / setup
  共识 / 分布式 c128 收尾；AC9R 4-rank L8×16 c128 full 25 it/1.979e-9 vs mixed
  32 c64 it/1.588e-9，解相对差 6.795e-9 PASS，作业 75876799，日志
  `logs/v202612160420.txt`）。**严重测试bug I31 更正**：`applyCloverMultigridQcu`
  混合层级 `run_mixed()`（2 层 c128 fine + c64 coarse/fine64，固定
  `--outer bicgstab`，日志 `Mixed-precision BiCGStab`；历史误名
  `bicg_c128_mixed_mg`，现名 `mg_mixed_hierarchy`）是 Legacy-MG 求解器，
  **不是 Clover BiCGStab 求解器**，不得当作混合精度 BiCGStab 数据或与
  `bicg_c128` 比较。设计、阈值与 2026-12-09 实测（L24 median 0.746×，但原生
  迭代数 +19.7%）见
  [`pyqcu-cuda/SKILL.md`](../pyqcu-cuda/SKILL.md#clover-bicgstab-真混合精度g402026-12-09)。
- KUPL 原生 Clover BiCGStab 的真混合精度也是环境变量 opt-in：
  `KUPL_CLOVER_MIXED=1`（c64 Krylov + c128 解/可靠残差；c128 集内惰性构建 c64
  镜像算子）。默认关闭，`KUPL_CLOVER_MIXED_DELTA` 默认 0.1。2026-12-09 L24
  实测：31 迭代不变、独立真残差 4.10e-11、median 0.756× 全 c128（同作业相邻
  两档）；1 rank 与 2 rank 冒烟均已实测（2 rank 8³×16 反周期 PASS）；2026-12-16
  修复 `mixed_cross_check.py` 以 Torch `mixed_bistabcg` 对 KUPL
  `KUPL_CLOVER_MIXED=1`（不再对 `kupl_two_stage`），4³×8 c128 PASS（Torch
  60 it / KUPL 33 it，解相对差 5.545e-6）。设计与数据见
  [`pyqcu-kupl/SKILL.md`](../pyqcu-kupl/references/history-sections-2026.md#真混合精度-clover-bicgstabg402026-12-09)。

## Files

| File | Purpose |
|------|---------|
| `api/` | 后端无关的 `SolveResult`、Capabilities、AssetManifest、控制配置和 Protocol |
| `solver/krylov/` | `Krylov(backend, method, operator, control)` 统一选择器 |
| `solver/_native_qcu.py` | CUDA/KUPL compact-Schur LinearOperator 与原生整次 solve 适配 |
| `torch/dslash/_adapter.py` | `TorchLinearOperator` full/Schur 与 γ5-Hermitian adjoint |
| `torch/solver/_krylov_drivers.py` | Torch BiCGStab/CG `SolveResult` driver |
| `torch/solver/_bistabcg.py` | BiCGStab(l) solver (Bi-stabilized Conjugate Gradient) |
| `torch/solver/_legacy_multigrid.py` | `LegacyMultigrid`: adaptive 33-stencil V-cycle with optional CUDA acceleration at the finest level |
| `torch/solver/multigrid/` | Concrete Torch `StrictMultigrid` / `LegacyMultigrid` hierarchy entries |
| `solver/multigrid/` | Backend-neutral `Multigrid` selector retained at top level |
| `torch/solver/_gmres.py` | Python restarted-FGMRES reference with right preconditioning, complex Givens rotations, warm start and restart true-residual checks; production strict CUDA solve uses the fused C++ entry |
| `torch/solver/_mr.py` | `mr` — MR 最小残差迭代（quda `inv_mr` 思想，非 Krylov 平滑器）：`p=A†r; α=ω·<p,p>/<Ap,Ap>`，每迭代一次 A + 一次 A†，内存 O(1) 向量数；作 MG smoother 或粗略预求解 |
| `torch/solver/_multishift_cg.py` | `multishift_cg` — 多质量 CG（quda `updateAlphaZeta` 递推）：一次 matvec 序列同时解全部移位系统 |
| `torch/solver/_cacg.py` | `cacg` — CA-CG（s-step CG，quda `inv_ca_cg.cpp` 思想）：MGS 正交化基 + 极小残差块解，每外迭代一次同步块 |
| `torch/solver/_block_krylov.py` | `block_bicgstab` — 块 BiCGStab（`variant="block"` 真块 Krylov / `"diagonal"` 保守路径），全部标量走 `block_vdot` 的全局 Gram，每轮 3 次 Allreduce、与 B 无关；2 rank ALL PASS |
| `solver/_mrhs.py` | `solve_mrhs`（批 matvec 的 MRHS 门面；CUDA/KUPL fail-closed，不静默循环单源）与 `solve_mrhs_shared`（共享一次 setup 的多 RHS；真实 Dirac 4⁴×8 B=4 实测 1.84×）；`MRHSSolveResult` / `BatchCallableOperator` / `MRHSNotSupportedError` / `mrhs_backend_matrix`（1.84×/2.04×/1.86× 仅为 shared-setup vs fresh-per-source 的 setup 摊销；原生 CUDA c128 两层混合层级 `mrhs_batch>1` 已走 CUDA-only `applyCloverMultigridMultiRhsQcu` 融合多右端内核（tile 内 Wilson/Clover/fine64-MR/FGMRES/向量融合，粗层逐 RHS；`last_report` 记 scope），不支持配置/KUPL 仍用组内持久 `QcuSession` 与 `applyCloverMultigridGroupSolveQcu` 单 RHS 调用） |
| `torch/solver/_lanczos.py` | `tr_lanczos` — thick-restart Lanczos 特征底座（Wu–Simon arrowhead 重启，deflation 用 Ritz 对），服务 GMRES-DR/eigCG 类 deflation |
| `torch/solver/_laplacian_eigen.py` | `laplacian_eigenpairs` — 3D Laplacian 本征对端到端入口（`laplacian_matvec` + `tr_lanczos` + 显式 deflation），对齐 QUDA `QudaEigParam`；见下「Laplacian 特征向量」节 |
| `torch/tools/_laplacian.py` | `laplacian_matvec` / `laplacian_reference_matvec` — 把 `applyLaplacianQcu` 包成 `matvec` 级 callable（`reference`/`cuda`/`kupl` 三后端）。**2026-12-04**：每次调用刷新 `_GRID_*`/`_NODE_RANK_`/`_NODE_SIZE_`，把 `give_grid_size()` 的 t 因子折入 x（2 rank → `2,1,1,1`，t 必须为 1），并支持 `grid=` 显式覆盖；2 rank KUPL vs 1 rank gather 实测 `max|diff|=3.55e-15`、`rel=6.93e-17`（8³ c128）。MPI 调用方的本地切片必须使用同一 grid。 |
| `torch/solver/_multigrid_core.py` | Strict transfer, coarse operator, MATPC and recursive hierarchy reference implementation |

各模块的算法细节、与 quda 的有意偏差、以及实测收敛数字（含反模式，如 multishift
的 σ₀ 折叠不可移除、tr_lanczos 的 H 必须对称双写）见 `pyqcu/torch/solver/AGENTS.md`
的「导出 API」与「2026-08-22 整合新增」两节。

## Exported API

### `Krylov(backend="torch"|"cuda"|"kupl", method="bicgstab"|"bistabcg"|"cg", operator=..., control=...)`

- `bistabcg` 是 `bicgstab` 的兼容别名。
- Torch 使用 `TorchLinearOperator` 与 `_krylov_drivers.py` 的 Python 迭代。
- CUDA/KUPL 只接受后端绑定的 compact-Schur Operator，driver 每次调用一次原生 solve；
  `operator.apply()` 不得用于 Python Krylov 循环。
- CUDA/KUPL CG 只接受 `CGOperator.NORMAL`，求解 `S†S`；普通 Wilson 或默认 HPD 必须拒绝。
- 原生 ABI 未返回残差时 `final_residual=None`，正常返回只表示 C++ 最终 full-residual 门通过。

### `bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False, verbose=True) → torch.Tensor`

Standard BiCGStab solver. Takes a callable `matvec(src) → dest`.

**Breakdown detection** (added R2): raises `RuntimeError` on:
- `rho ≈ 0` (r_tilde orthogonal to r — loss of orthogonality)
- `vdot(r_tilde, v) ≈ 0` (pivot breakdown)
- `vdot(t, t) ≈ 0` (t is zero/near-zero)

**Tolerance:** `if_rtol=True` uses `tol * ||b||`; otherwise uses absolute `tol`.

### `LegacyMultigrid` class

Adaptive multigrid V-cycle solver with configurable multi-level hierarchy.

**Constructor parameters:**
- `dtype_list`, `device_list` — per-level data types and devices
- `U`, `clover_term`, `kappa`, `u_0` — physical parameters
- `clover_ee_inv`, `clover_oo_inv` — if both provided, enables `with_cuda_qcu=True` (C++ backend at finest level)
- `min_size=4` — minimum lattice size per direction before coarsening stops
- `max_level=4` — maximum number of MG levels
- `mg_grid_size=[2,2,2,2]` — coarsening factor per direction
- `dof_list=[12,24,24,...]` — degrees of freedom per level
- `tol`, `max_iter`, `num_restart=5` — convergence parameters
- `num_convergence_sample=50` — window for adaptive level-back detection
- `support_parity=False` — use even-odd preconditioning

**Key methods:**

The unified `pyqcu.solver.Multigrid.solve()` calls `setup()` first, matching `solve_result()` and the CUDA/KUPL lifecycle contract.

| Method | Purpose |
|--------|---------|
| `init()` | Build null-space vectors via inverse iteration, local-orthogonalize, construct coarse-grid operators (Galerkin) |
| `solve(b, x0)` | Solve D x = b. Returns `[4, 3, Lx, Ly, Lz, Lt]` tensor. `x0` is really used since 2026-12-07 (a separate `_warm_x0` threaded through BiCGStab and CA-GCR; previously it was stored and ignored). |
| `cycle(level)` | Recursive V-cycle: BiCGStab smoothing → restrict residual → recurse → prolong correction → continue smoothing |
| `adaptive(iter)` | Level-back: drops to coarsest level if convergence stalls (≥3 counts in sample window) |
| `levels_back()` | Reset adaptive state |
| `plot(save_path)` | Plot convergence history (matplotlib, only on root rank) |

**Execution layers:**
- **Level 0 (finest):** Can use C++ CUDA backend (`with_cuda_qcu=True`) for BiCGStab smoothing
- **Level 1 (first coarse):** Can use C++ CUDA backend for coarse dslash via `_coarse_dslash_cuda()`
- **Levels 2+:** Pure Python einsum-based operators

**C++ backend integration (level 0):**
- `applyInitQcu`/`applyEndQcu` manage scratch buffer lifecycle
- `applyCloverBistabCgQcu` performs the full BiCGStab solve
- `applyCloverBistabCgDslashQcu` performs a single parity-preconditioned dslash
- legacy 普通事务按 `applyInitQcu → operation → applyEndQcu → _SET_INDEX_ += 1`
  执行；不能在 end 前递增。Strict `CudaSchurOp` 序列使用固定私有槽位，见下文例外

**C++ backend integration (level 1):**
- `applyMultigridRestrictQcu`/`applyMultigridProLongQcu` for inter-grid transfers
- `applyMultigridCoarseDslashQcu` for coarse-grid operator application
- Hopping matrices packed as `[2, 4, E, E, Xc, Yc, Zc, Tc]` (pm dir Eout Ein XYZT)

**BiCGStab state reset after coarse-grid correction (R3 fix):** After a coarse-grid correction `x = x + e_fine`, the residual `r` changes, so all BiCGStab state must be reinitialized: `r_tilde = r.clone()`, reset `p/v/s/t` to zero, reset `rho_prev/alpha/omega` to 1.0. Without this, `rho = vdot(r_tilde_old, r_new)` gives meaningless results.

**Convergence tracking:** Records `r_norm` twice per iteration (before and after coarse-grid correction). Plot shows both.

**Torch 外层与 CUDA 的 2×3 消融（2026-12-06 核对）**

Torch `LegacyMultigrid` 默认 `outer_solver="bicgstab"`：**BiCGStab + 周期性粗网格
校正**（`num_restart` 步一次 `x += P A_c^{-1} R r`，接受准则为校正后真残差变小，
行为逐位不变）；也支持显式 `outer_solver="ca-gcr"`（对齐 CUDA `_MG_MODE_CA_GCR_`，
`ca_gcr_block_dim=4`）。已新增 `outer_solver="fgmres"`（FGMRES(10) + 原生风格 MR
pre/post 平滑 V-cycle，`mu_pre=0/mu_post=20` 默认）与 parity 共享 33-tensor cached
assets；CG 仍构造期拒绝（Schur 补 γ5-Hermitian 但不定）。

CUDA 侧的判据（`8³×16` c128 + stout + t 反周期、atol 1e-9、作业 74933732）
说明**短递推外层会掩盖 MG 的收益**：fine-only → MG 迭代数为
BiCGStab 107 → 83（1.29×）、FGMRES 326 → 36（9.06×）、CA-GCR 82 → 19（4.32×）。
所以**不能**用 torch MG 的 BiCGStab 迭代数判断 torch MG 是否有用。

**这个结论不能在 torch 侧直接迁移过去**（2026-12-06 本机 CPU 实测，`8³×16` c64）：

| 项 | 实测 |
|---|---|
| fine-only BiCGStab（`num_restart=0`） | 117 it |
| MG BiCGStab（`num_restart=3`） | 137 it / 15 V-cycle（更差） |
| V-cycle 单次收缩 `‖r − A M⁻¹r‖/‖r‖` | 0.980 |
| 33-stencil 粗算子 vs `P^H A P` | 相对差 0.85；`‖A_c x‖/‖P^H A P x‖ = 1.80`（**未复核**，见下） |
| `P`/`R` 伴随性 | 6.8e-07（正常） |

> **⚠️ 上面那两行诊断没有通过独立复核，不要当结论引用。**
> 2026-12-06 另一次尝试在登录节点复现时被 MPI 挡住：`LegacyMultigrid` 一构造就
> `MPI_ERR_OTHER`，hpcx-clean 环境（`OPAL_PREFIX` + `pml=ob1` +
> `btl=self,vader,tcp` + `UCX_MODULES=-cuda`）也没解决。
> 2026-12-15 补充：这是当时的环境问题；仓库 `env.sh` 现在归一化 HPC-X
> 变量后显式导出 `OMPI_MCA_pml=ob1`、`OMPI_MCA_btl=self,sm,tcp`，
> 4-rank CUDA MG L32 已验证 PASS（128 it / 5.435e-10，`logs/v202612151817.txt`）。
>
> 读代码的判断与之相左：`sitting.M` 的构建里每个 ward 贡献的是**该方向的同子格
> 输出**，四方向各贡献一项、最后再加一次 `fine_sitting`——这正是
> `A_c = P^H (D_hop + D_sit) P` 展开后的形状，不是重复累加。所以 0.85 更可能来自
> 探针的布局/归一化错误。
>
> **复现方法**（分区恢复后）：用生产类 `LegacyMultigrid` 取 `op_list[0]`/`op_list[1]`，
> 对随机粗向量比较 `matvec_parity4fermion(v)` 与 `R(S(P(v)))`。
> **不要**手动给 `dslash.operator` 拼 `fine_hopping`/`fine_sitting` 参数——会踩
> `support_parity`/`parity_only` 的 stencil 释放语义（`full hopping stencils were
> released by parity_only=True`）。另外 `min_size=4` 会截断层级：`4⁴×8` 只能建 1 层，
> 必须用 `8³×16`。

原因按代码阅读判断有两条，都在粗算子/预条件一侧，**同样待验证**：

1. `cycle(level>0)` 带两个**数据相关早退**（`r_norm < 1e-4`、`coarse_tol` 锚点），
   作为 FGMRES 右预条件子时 M⁻¹ 可能非齐次。
2. 33-stencil 粗算子是否真的等于 `P^H A P`（见上面的复核缺口）。

**接 FGMRES 前必须先验证这两点**，只换外层不会得到 CUDA 的 9.06×。

**不要尝试 CG**：Clover Schur 补只是 γ5-Hermitian，`γ5S` Hermitian 但不定
（torch 稠密谱，2×2×2×4、192 维：`|S − γ5S†γ5|/|S| = 4.1e-17`、
`|S − S†|/|S| = 0.22`、`eig(γ5S) ∈ [−1.04, +1.04]`；CG 首步 `<p,Ap>` 为负）。
CUDA `_MG_MODE_CG_` 已 fail-closed。

## Legacy CUDA selection and stopping semantics

`simple/qcu_multigrid.py` is one driver, not the definition of every Legacy entry. Since 2026-12-18 its defaults are the measured `mg_best` configuration: two levels, `dof=[12,20,24,24]` (first two used at 2 levels), block `4^4`, `outer=fgmres`,
`smoother=mr`, `mu_pre=0`, `mu_post=20`, `restart=5`, `coarse_max_iter=8`,
`coarse_tol_factor=1e9`, `nv_iters=3`, `max_iter=5000`, solver target 5e-7 (c64)/
5e-9 (c128), acceptance gate 1e-6/1e-8; c128 enables `PYQCU_MG_COARSE_C64=1
PYQCU_MG_FINE64=1` in the MPI entries. On the C++ side an untouched zero mode word (`params[54:58]=0`) is upgrade-interpreted by `parse_params()` as FGMRES(10)+MR with 20 post-smoothing steps and `_MG_MU_PRE_=-1` (0 pre steps);
the historical odd-Schur BiCGStab + periodic coarse correction path now requires the
deprecated `_MG_MODE_BICGSTAB_` bit (`params[54:58]=0` no longer selects it).

| Backend | Legacy | Strict | Fail-closed boundary |
|---|---|---|---|
| Torch/CANN | Yes | Yes | Torch reference path; no claim of CUDA performance |
| CUDA QCU | Yes | Yes, fused right-FGMRES | Unsupported geometry/operator modes must not fall back to legacy kernels |
| KUPL QCU | Yes | Yes | Same-precision c64/c128 only; CUDA-only GCR/CA-GCR modes must be rejected |

- The legacy explicit BiCGStab outer (`_MG_MODE_BICGSTAB_`, deprecated) checks the
  relative Schur residual every 4 iterations and runs a 30-step calibration before
  comparing 12-iteration windows; two consecutive windows with less than 15% improvement
  permanently disable correction, and near convergence also skips correction.
  Single-rank true Schur refresh runs at `total % 48 == 0` (comment 50 is stale).
- Right-preconditioned MG applies a fixed-step MR/Chebyshev (or explicit legacy CG)
  smoother; `_MG_MU_PRE_=-1` = 0 pre steps, `0` = unset (resolves to 4; zero-mode
  default rewrites it to -1), positive = explicit steps. Post-smoothing is `mu_post`
  from mode-word bits 16..23 (zero-mode default 20); MR and Chebyshev are mutually
  exclusive. The deprecated explicit BiCGStab correction path has no fine post-smoother.
- Optional outer modes are BiCGStabL(2), FGMRES(10), and CA-GCR block 4. BiCGStabL
  performs a true restart every 8 cycles, FGMRES can gate a non-improving preconditioner
  to identity, and CA-GCR falls back to FGMRES on Gram breakdown. Default cycle is V;
  with two levels, W/F/K have no effective child-level difference.
  **`ca-gcr`、`bicgstab*`（BiCGStab/BiCGStabL）与 `cg` 事实弃用（2026-12-09）**：保留接口，
  仅作对照/消融；除非开发者明确要求，后续不再更新。生产 outer 用 FGMRES。
- A cold coarse solve divides `max_iter` across pre/post relaxers; a warm coarse solve
  uses 32 pre + 32 post steps. The terminal is guarded BiCGStab despite the historical
  `multigrid_coarse_solve_cg` name. Single rank with `vec_sz < 262144` may use the fused
  cooperative kernel; multi-rank disables cooperative fusion and CUDA Graph. Coarse RHS
  below `1e-4` is skipped, and breakdown discards that correction.
- Large-volume production local-stencil callers explicitly use
  `BatchedLocalSchur(W=8)`. The class constructor default remains `W=10`; do not reduce
  to `W=6`, which failed nontrivial periodic-boundary regression.
- `n_vcycles=0` means no coarse correction executed. A configured `restart=5` or
  Strict `restart=20` is a Krylov/restart parameter, not a cycle count. Never derive an
  MG speedup from those fields. See
  [`docs/qcu_quda_multigrid_algorithms.md`](../../docs/qcu_quda_multigrid_algorithms.md)
  and [`docs/multigrid_deprecation_audit_20261022.md`](../../docs/multigrid_deprecation_audit_20261022.md).

### 2026-10-23 Legacy 多层正确性边界

Legacy 多级结果的正确性门是求解返回后独立重建 full Wilson/Clover true residual，
不能只看 C++ native residual。旧记录中 2-rank 三层和 1-rank 四层的独立残差
`0.24734981087334906`/`0.24726009368896484` 已定位为递归 V-cycle 返回时错误恢复
最细层 volume 的 C++ bug；修复后 `24×24×24×64` c64 的单 rank 3L/4L 和 2-rank
3L/4L 均通过，独立残差分别约为 `2.60e-7`（单 rank 3L/4L）和 `2.45e-7`
（2-rank 3L/4L）。

Legacy 当时的确定性 fail-safe（post residual 未改善则回滚并关闭本 solve 的后续
correction）**已于 2026-11-25 随修正器一起删除**：KUPL Legacy-MG 现在只有右预条件
FGMRES(m = 10) 一条外层路径，粗层只是预条件子的一部分，不存在"接受/回滚/关闭"
的修正决策（见下文"2026-11-25 KUPL Legacy-MG 只有一条外层"）。删除原因：CUDA 与
KUPL 跑不同方法时，差异无法归因到硬件。验证深度仍为 Legacy 两层、
Strict 三层；3L/4L 只作为显式实验路径，depth warning 说明几何/深度风险，不能代替
correctness gate。完整矩阵、实际 cycle 计数和证据链接见
[`pyqcu-benchmark/references/qcu-multigrid-20261023.md`](../pyqcu-benchmark/references/qcu-multigrid-20261023.md)。

### 2026-11-24 QCU-MG 层数上限是 ABI 布局，不是算法

- KUPL Legacy-MG：`cpp/kupl/qcu/src/lattice_clover_multigrid.cpp:312` 接受
  `num_levels_` **1..5**，层级由 `for (level = 1; level < num_levels_; ...)` 循环
  建立；CUDA Strict-MG：`cpp/cuda/qcu/src/apply_multigrid_strict.cu:3182` 接受
  **2..5**，并要求有效的 coarse start。
- 上限来自 ABI 槽位，不是算法：每个粗层（`level >= 1`）的 params 块从
  `19 + 8*(level-1)` 开始（`E,X,Y,Z,T,max_iter,dtype,restart`），`set_ptrs`
  四元组从 `30 + 4*(level-1)` 开始（`lonv,hnn,hdg,sit`），`argv` 容差在
  `3 + (level-1)`。这些槽位已预留，所以 3/4/5 层是现成的求解器配置。
- **三层已建成并已跑通（2026-11-25，`logs/v20261123.txt` §183-§184）**。上面
  那四处闸门已按 plumbing 方式处理完，不再是阻塞项：
  1. `native.py` 的 `if depth > 2` 拒绝已删除，改为**逐转移解析**：
     `_mg_transition_roots` 按序取 transition 1..depth-1（`--cache-dir` 给
     transition 1，每个 `--coarse-cache-level` 给下一个），缺少时由
     `_missing_transition_root` **点名**缺哪条转移和该用哪个 flag，绝不回退到更粗的根。
     注意 depth 层只有 **depth-1** 条转移——`range(2, depth+1)` 是 off-by-one。
  2. 深层 builder 由 `pyqcu/testing/simple/mg_transition.py` 提供（checkout-only
     开发工具，随包发行的 `pyqcu/test` 不建、只消费已有根）。**2026-12-13 起**该
     模块在 CUDA 上默认调 C++ tagged transition builder
     `applyMultigridBuildTransitionStencilQcu` 和 fused coarse solve
     （`PYQCU_MG_TRANSITION_CPP=1` / `PYQCU_MG_TRANSITION_INNER_CPP=1`），
     Torch 探针只作回退/A-B（见 `docs/mg_transition_builder_20261213.md`）。
  3. `e` 不是阻塞：求解器 `restrict(parent)` 传 `p.E` 作 `e`、`c.E` 作 `E`
     （`:986-1001`），所以 transition 2 的 `e` 就是 level 1 的 `E`。ABI 的
     `e = kVectorSize`（`apply_multigrid.cpp:149,167`）只影响**独立** restrict/prolong
     入口；取 `E_1 = 12` 时连它也对。同理 `_legacy_mg_cache` 的 `fine_dof = 12`
     在 `E_1 = 12` 下自洽——**`E_1 = 12` 是让两个硬编码同时成立的条件，不是限制**。
  4. `nv_iters` 只对 transition 1 比较：深层根的 `nv_iters` 记录的是 Python 探测
     每向量一次 pass，与用例的 `--nv-iters`（管 C++ builder）无关。比较它是把
     正确 artifact 拒掉的真因。`nv_builder` 仍逐层比较。
- **实测结果**（同分配、8 rank、`mass=+0.1`、`atol 1e-5`）：

  | 臂 | level0 | level1 | level2 | accepted | 秒 | 相对残差 |
  |---|---:|---:|---:|---:|---:|---:|
  | mg-2 | 39 | 8 | — | 8 | 2.3566 | 4.28e-06 |
  | mg-3 | 59 | 12 | **12** | 12 | 3.7684 | 3.19e-06 |

  `level2=12 / accepted_corrections=12` 证明第三层被真正进入并采用，不是只加载。
  该行是 2026-11-25 删除前的记录：当时 `MG_LEVEL_ITERS` 还打印 `fallback_fine=`，
  且 `accepted_corrections` 计"被接受的阻尼修正"；现在该行只打印
  `level0/level1/...`、`total=` 与 `accepted_corrections=`（**计预条件应用次数**）。
  三层精度更好但墙钟多 **60%**、细层迭代多 **51%**——与 §182 的算术一致（更粗的
  修正每次更便宜但去掉得更少）。
- 接受不等于已验证：Legacy 现在的**已跑通**深度是 2 和 3（都在非奇异算符上、
  都有独立残差），4/5 层仍须逐层过独立全算子残差门后才能引用。

### 2026-11-26 Legacy-MG 的层级是递归的：没有 coarse gauge，也不要造一个

`op(0)` 是细层 odd-Schur Clover 算子，`op(L) = R_L · op(L-1) · P_L`：每层粗算子
是**上一层算子**的 Galerkin 投影，上一层可以已经是 33 点 stencil（§177）。全树
搜索 `coarse_gauge`/`block_average`/`coarsen_gauge`/`coarse_clover` 只命中 QUDA
散文，没有任何实现——因为不需要。

- **不要**把 coarse gauge + coarse Clover 交给
  `applyMultigridBuildNullVectorsQcu` / `applyMultigridBuildStencilLocalQcu`：
  Wilson-Clover 是 onsite + 1 hop，33 点 stencil 含 2 hop 耦合，任何 gauge 都
  复现不出来，两个 builder 会静默构建**另一个**算子的层级。
- 第 2 条 transition 仍不能把 coarse gauge 喂给上面的 gauge builder；它由
  `mg_transition` 在父层 33-tensor stencil 上完成（2026-12-13 起 CUDA 默认调 C++
  tagged transition builder `applyMultigridBuildTransitionStencilQcu`，Torch 探针
  为回退/A-B）。见
  [`references/mg-cache-comparison.md`](references/mg-cache-comparison.md#深层-transition递归而非-coarse-gauge)
  的“深层 transition”一节与 `docs/mg_transition_builder_20261213.md`。
- legacy 与 Strict/QUDA 粗层表示的正式对照见
  [`docs/qcu_quda_multigrid_coarse_operator.md`](../../docs/qcu_quda_multigrid_coarse_operator.md)。

### 2026-11-25 KUPL Legacy-MG 只有一条外层：右预条件 FGMRES(m = 10)（历史）

见 [references/fgmres-port.md](./references/fgmres-port.md)：外层结构、`M⁻¹` 的构造、预条件门控、删除了哪些东西，以及**两次同配置三臂测量**（`2260302` 修正前 /
`2260654` 修正后）与结论 `MG/plain = 1.41×` **更慢**（每次迭代贵 2.82×，而迭代只
省 2 倍）。旧路径的 A/B 按设计不再存在。**更新**：2026-12-14/15 起 KUPL 已补齐
CA-GCR、BiCGStabL(2)、MR/Chebyshev 与 mu_post 后平滑（见 `pyqcu-kupl`）；此处
“只有一条外层/无 post-smoothing”仅指 2026-11-25 时点。

### 历史：删除前的修正器路径（勿再扫参数）

> 下面每条只对 2026-11-25 删除的路径成立，当前源码无法复现。表、四臂对照与逐条
> 可比性论证见 [`references/legacy-mg-corrector-history.md`](references/legacy-mg-corrector-history.md)；
> 原始推理见 `logs/v20261123.txt` §142/§145/§150/§152/§153/§182。

- **转移对是对的**（逐 dof `mismatches=0`、`gather_set_equals_scatter_set=1`、
  `outside_block=0`）：不要去改 `restrict()`/`prolong()`。
- **`capture_bound`/`reduction_bound` 不是测量值**，是代数 `sqrt(E/(e*block))` 与
  `sqrt(1-capture²)`；这两个打印随诊断函数一起消失。
- **修正的经济学**：一次修正去掉不到 1% 的残差，一次细迭代去掉约 45%，而修正要付
  约 2.3 次细层应用——旧路径 MG/plain = 1.68×–1.72× 就是这么来的。
- **`E` 不是杠杆**：2→4 让捕获率从 0.9941 到 0.9934 变差、`level0` 从 18 到 24。
- **间隔即细层 restart** 的混淆（§153）是那条路径的结构问题，随修正器一起消失。
- 旧路径的倍数只在 2026-11-25 同分配四臂对照（job `2258877`，1.680×/1.722×）中
  合法；在那之前的一切倍数仍不得引用。

### 2026-11-25（删除前最后测量）MG/plain = 1.68×–1.72×

这一节跑的是**2026-11-25 删除前的修正器路径**，所以它是旧路径的最后一次合法测量，
不是当前 FGMRES 路径的数字。作业 `2258877`，一个 dsub 分配、单节点 `cn12139`、8 rank、
`grid 2 2 2 1`、`mass=+0.1`（`κ=0.121951 < κ_c=0.125`，算符非奇异）、`atol=1e-5`、
`--repeat 3 --warmup 1`，四臂**串行跑在同一分配内**：

| 臂 | ABI 符号 | 秒（3 次中位） | 迭代 | 残差 | 缓存 |
|---|---|---:|---:|---:|---|
| plain BiCGStab | `applyCloverBistabCgQcu` | **1.1856** | 28 | 4.4086e-06 | 未请求 |
| mg-2 + legacy 基 | `applyCloverMultigridQcu` | **1.9922** | `n/a` | 4.8466e-06 | `cache_reused=True` |
| mg-2 + inverse 基 | `applyCloverMultigridQcu` | **2.0421** | `n/a` | 4.6316e-06 | `cache_reused=True` |
| plain（同作业末尾重复） | `applyCloverBistabCgQcu` | 1.1903 | 28 | 4.4086e-06 | 未请求 |

```
MG/plain = 1.680×（legacy 基）   1.722×（inverse 基）
```

四行同一个 dsub、同一节点、同一库 md5 `305a152cdc68`；`metrics.restart` 全部为 5；
两臂都记录 `cache_reused=True`、`asset_source=cache`、`cache_seconds=null`（`2258741`
产出、`--nv-iters 2`）；同作业漂移 +0.39%，单臂离散 0.13–0.36%，而 68–72% 的 MG
惩罚约为漂移的 **170×**。两套基互相不可区分（2.5%；另一作业 `2258741` 为 0.25%），
即"换基"与"MG 是否值得"对旧路径都是否定答案。逐条可比性论证见
[`references/legacy-mg-corrector-history.md`](references/legacy-mg-corrector-history.md)。

**`--atol` 必须比 dtype 的验收门更紧**：c128 的验收门是 `1e-08`；`--atol 1e-5` 的
c128 16 rank 单元真残差 `7.17e-07`、`residual_verified=true`，仍被判 FAIL（原因串把
`7.167e-07` 与 `1.000e-08` 门比较）；改 `--atol 1e-9` 后到 `1e-11`/`5.3e-10` 并
PASS（`logs/v20261123.txt` §128、§134）。门是对的，只能收紧求解器 `--atol`；该
flag 在提交 `0bab08ee` 之前根本到不了 runner。

## Strict QUDA-style MultiGrid Invariants

See [references/strict-multigrid-invariants.md](./references/strict-multigrid-invariants.md)
for the operator recursion, coarse connectivity, runtime asset layout, and the
L32/L48 setup-budget history. Legacy-MG is the QCU default; Strict is opt-in via
`hierarchy_mode="strict"` or `StrictMultigrid`.

## 口径与容差语义（2026-08-24）

- **clover 双实现「12% 分歧」已证伪**：系对照实验 argv MASS=0 ⇒ κ=0.125 错配伪影；
  正确口径下 C++ applyClovers ≡ Python make_clover+add_I（rel=9.5e-09）。
  遇「双实现分歧」先查单位/约定口径（κ 吸收），再怀疑实现。
- **null 向量逆迭代容差**：`give_null_vecs*` 的 nv_tol 是**绝对容差**语义；逆迭代收敛到
  近似精确解时 v−x≈舍入噪声，归一化后得到噪声向量。须改宽松相对容差（ddamg 配方）。
  诊断指标 ‖Sv‖/‖v‖：有效谱尺度 ≈0.38–0.50；≈0.98 即噪声向量。
- ghost Ritz 值须过残差验证才算数（γ5S² Lanczos [0.0028..0.083] 区间全为 ghost）。

## Debug helper

`_verify_coarse_dslash(level, tol)` compares CUDA coarse dslash against Python einsum reference.

## 详细历史记录（拆分）

长篇历史与验证记录见 [`references/history-sections-2026.md`](references/history-sections-2026.md)；2026-12-20 顶层四段式门面与 laplace_eigen 见 [`references/facades-20261220.md`](references/facades-20261220.md)。

## 2026-12-21 原生 mrhs Legacy-MG 分组实测（L24 2 DCU）

- 作业 76252789 `mrhs_batch=12`（4 时间片 ×12 点源，48 src，fgmres-mu8，
  coarse-c64+fine64，in-run 无 cache）：4 片 solve 34.236/35.655/35.573/35.013 s
  （合计 140.478 s），36–42 it，native residual 3.61e-9–5.47e-9，mrhs_init
  94.731 s，qcu_tune 76.925 s；per-slice free memory 稳定（~8.55 GB）。
- 作业 76253022 `mrhs_batch=1`（同 tune cache winner，48 次独立事务）：4 片
  solve 37.171/38.159/37.702/37.258 s（合计 150.289 s），residual
  3.55e-9–5.57e-9；两份 C2 pickle `rel_l2=2.96e-9`。batch=12 仅省约 6.5% 的
  session/MG 对象生命周期开销，仍单 RHS 内核（`native_multi_rhs_kernel=False`）。
- 参考脚本显存生命周期与 QUDA host 分块变换坑见
  `skills/pyqcu-env-ac9r/SKILL.md`；L32/L48 QUDA `mrhs=12` 在缩减 DCU 档位
  可能受 local 体积/16 GB HBM 限制（见 `logs/v20261221.txt`）。
- **2026-12-21 L32 4-DCU 与 mixed fine64 stream 修复**：旧作业 76254197 在
  tsrc16/32/48 出现 `iters=1 / Final res 0 / full relative inf` 作废；根因是
  `fine64_pre_smooth`/`fine64_post_smooth` 与 `fine64_mr_inplace` 跨 stream
  竞态及自拷贝。修复库 sha256
  `960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`；
  作业 76255954（t-list 0/16）验证 solve 61.299/60.834 s，iters 39–44/39–42，
  residual 3.61e-9–5.52e-9 / 4.13e-9–5.36e-9，RC=0。完整 L32 4 片与 L48
  尚未执行。
- **融合多右端内核实现（2026-12-21）**：融合入口实现/验证：CUDA-only `applyCloverMultigridMultiRhsQcu`（`mrhs_multigrid.cu` + `lattice_clover_mrhs_kernels.h`/`lattice_clover_mrhs_kernels_ext.h`，库 sha256 `b24c302443e8ca8fd035db78576f43585bd85776a13ad8c67e34172386aa477b`）。`pyqcu.mrhs` 在 CUDA c128、levels=2、`PYQCU_MG_COARSE_C64=1`、`mrhs_batch>1` 时路由到该入口（默认 `PYQCU_MRHS_TILE=4`，可用 `PYQCU_MRHS_FUSED=0` 关闭）；内核按 tile 内全部 RHS 融合 Wilson hopping（单 rank 全核 + 多 rank inside batch 核/逐 RHS halo 收发）、Clover apply/subtract、fine64/typed MR 平滑、restrict/prolong、FGMRES Arnoldi/向量/点积（每个 Gram/点积一次跨 tile MPI_Allreduce）。小格 2-rank 正确性作业 76257421（grid 1112，lat 8x8x8x32，batch=4，coarse-c64+fine64）：`native_multi_rhs_kernel=True`、`batch_kernel_granularity="fused_multi_rhs_kernel"`、iters=3、full residual 2.51–2.71e-10（基线 2.64–3.11e-10）、解 rel_l2 9.8e-11–1.8e-10 PASS，墙钟 0.398 vs 0.826 s（仅小格 smoke，不作大格/生产加速结论）。**诚实边界**：粗层 BiCGStab 的向量更新与点积/归约已按 tile 批量融合，逐列粗 dslash/halo 仍走既有已验证路径（breakdown/非 8 迭代配置回退逐 RHS `mixed_solve_typed`），报告记 `native_multi_rhs_scope="fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_vector_dots_batched_dslash_halo_per_column"`；不支持配置/KUPL 仍走单 RHS 持久组路径且 `native_multi_rhs_kernel=False`。单 rank 作业 76257442 在进入求解前因既有 `_mrhs` coarse-c64 资产构建器要求 MPI size>1 而失败（非融合内核失败），单 rank 融合路径尚未由该 smoke 覆盖。
- **L24 融合生产对照（2026-12-21 v9，作业 76258312）**： **L24 2-DCU 融合实测（2026-12-21，作业 76258312，1 node/2 tasks/2 CPU/2 DCU，grid 1112，mg 4444，c128+coarse-c64+fine64，in-run 无 MG cache，4 时间片 48 src，tune cache `fgmres-mu8`）：** main `pyqcu.mrhs` fused batch=12 solve slices **32.708 / 34.152 / 32.993 / 33.295 s**，合计 **133.148 s**（36–42 it，native full residual 3.60e-9–5.57e-9，均 <=1e-8）；同配置融合前分组基线作业 76252789 solve 合计 140.478 s （34.236/35.655/35.573/35.013 s），本融合实测 solve 时间少 7.330 s（约 **5.2%**，133.148/140.478 = 1.055×）；作业 COMPLETED Elapsed 00:04:12，输出目录 `data/refer_runs/huzc/L24/qcu_fused_b12_v9`，日志 `refer/huzc/runs/huzc_L24_qcu_2dcu_fused_b12_v9.log` 记录 `native_multi_rhs_kernel=True`、`batch_kernel_granularity=fused_multi_rhs_kernel`、`native_rhs_tile=4`。中间优化前融合作业 76258177 （v8）solve 合计 148.598 s，已由 v9 的批量粗层/设备端 MR/紧凑 halo/restrict-prolong 优化取代；融合前旧 batch=1 基线 76253022 solve 合计 150.289 s，同库 batch=1 对照作业 76258404 的 solve 四片 36.520/37.596/37.135/36.053 s（合计 147.304 s，single_source_fallback/native_multi_rhs_kernel=False，Elapsed 4:31）；fused batch=12 vs batch=1 solve 加速 147.304/133.148=1.106×（+10.6%），整段 driver 255.504→241.639 s 约 1.057×（init 95 s 未摊销）。
