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
  standalone G40 路径、仅单 rank；多 rank 自动回退 full c128，属
  **实测缺口,待补齐**）。**严重测试bug I31 更正**：`applyCloverMultigridQcu`
  混合层级 `run_mixed()`（2 层 c128 fine + c64 coarse/fine64，固定
  `--outer bicgstab`，日志 `Mixed-precision BiCGStab`；历史误名
  `bicg_c128_mixed_mg`，现名 `mg_mixed_hierarchy`）是 Legacy-MG 求解器，
  **不是 Clover BiCGStab 求解器**，不得当作多 rank 混合精度 BiCGStab 数据
  或与 `bicg_c128` 比较。AC9R 多 rank G40 实测为 KUPL 端 2-rank smoke
  （job 75320465，logs/v202612090617.txt）。设计、阈值与
  2026-12-09 实测（L24 median 0.746×，但原生迭代数 +19.7%）见
  [`pyqcu-cuda/SKILL.md`](../pyqcu-cuda/SKILL.md#clover-bicgstab-真混合精度g402026-12-09)。
- KUPL 原生 Clover BiCGStab 的真混合精度也是环境变量 opt-in：
  `KUPL_CLOVER_MIXED=1`（c64 Krylov + c128 解/可靠残差；c128 集内惰性构建 c64
  镜像算子）。默认关闭，`KUPL_CLOVER_MIXED_DELTA` 默认 0.1。2026-12-09 L24
  实测：31 迭代不变、独立真残差 4.10e-11、median 0.756× 全 c128（同作业相邻
  两档）；1 rank 与 2 rank 冒烟均已实测（2 rank 8³×16 反周期 PASS），4 rank 未测。设计与数据见
  [`pyqcu-kupl/SKILL.md`](../pyqcu-kupl/SKILL.md#真混合精度-clover-bicgstabg402026-12-09)。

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
| `solver/_mrhs.py` | `solve_mrhs`（批 matvec 的 MRHS 门面；CUDA/KUPL fail-closed，不静默循环单源）与 `solve_mrhs_shared`（共享一次 setup 的多 RHS；真实 Dirac 4⁴×8 B=4 实测 1.84×）；`MRHSSolveResult` / `BatchCallableOperator` / `MRHSNotSupportedError` / `mrhs_backend_matrix` |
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

Torch `LegacyMultigrid` 只有一条外层：**BiCGStab + 周期性粗网格校正**
（`num_restart` 步一次 `x += P A_c^{-1} R r`，接受准则为校正后真残差变小）。
没有外层求解器选择器，也没有 FGMRES/CA-GCR 入口。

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

`simple/qcu_multigrid.py` is one driver, not the definition of every Legacy entry.
Its current defaults are two levels, `dof=[12,48]`, block `2^4`, `restart=5`,
`coarse_max_iter=200`, `coarse_tol_factor=1e4`, and `params[54:58]=0`. This selects
odd-Schur BiCGStab plus periodic additive coarse correction, not a right-preconditioned
QUDA-style MG. Setting `levels>1` alone does not select FGMRES/CA-GCR preconditioning.

| Backend | Legacy | Strict | Fail-closed boundary |
|---|---|---|---|
| Torch/CANN | Yes | Yes | Torch reference path; no claim of CUDA performance |
| CUDA QCU | Yes | Yes, fused right-FGMRES | Unsupported geometry/operator modes must not fall back to legacy kernels |
| KUPL QCU | Yes | Yes | Same-precision c64/c128 only; CUDA-only GCR/CA-GCR modes must be rejected |

- The default BiCGStab path checks the relative Schur residual every 4 iterations and
  runs a 30-step calibration before comparing 12-iteration windows. Two consecutive
  windows with less than 15% improvement permanently disable correction for that solve;
  near convergence also skips correction. Single-rank true Schur refresh executes at
  iteration counts satisfying `total % 48 == 0`; the old nearby comment saying 50 is
  stale.
- The default correction path has no fine smoother. Right-preconditioned MG applies a
  fixed-step CG/MR/Chebyshev smoother; `_MG_MU_PRE_ <= 0` falls back to 4 steps and the
  path has no fine post-smoother. MR and Chebyshev modes are mutually exclusive.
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
     开发工具，随包发行的 `pyqcu/test` 不建、只消费已有根）。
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
- 第 2 条 transition 的构建必须发生在 Python/torch，那里 matvec 是参数。已验证
  的原语、数值证据与锚点见
  [`references/mg-cache-comparison.md`](references/mg-cache-comparison.md#深层-transition递归而非-coarse-gauge)
  的“深层 transition”一节。
- legacy 与 Strict/QUDA 粗层表示的正式对照见
  [`docs/qcu_quda_multigrid_coarse_operator.md`](../../docs/qcu_quda_multigrid_coarse_operator.md)。

### 2026-11-25 KUPL Legacy-MG 只有一条外层：右预条件 FGMRES(m = 10)

见 [references/fgmres-port.md](./references/fgmres-port.md)：外层结构、`M⁻¹` 的构造、预条件门控、删除了哪些东西，以及**两次同配置三臂测量**（`2260302` 修正前 /
`2260654` 修正后）与结论 `MG/plain = 1.41×` **更慢**（每次迭代贵 2.82×，而迭代只
省 2 倍）。旧路径的 A/B 按设计不再存在。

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

## 多层粗基与迭代口径（2026-09-16）

`StrictMultigrid(..., propagate_null_vectors=True)` propagates each later
transition's basis as `R` applied to the preceding global `B`, matching
QUDA's `generate_all_levels=false` path.  It is strict-only; the benchmark
uses one canonical full fine basis and derives the next coarse basis
deterministically.

`StrictMultigrid.outer_iterations` counts outer FGMRES columns for the CUDA backend;
`iterations` is only a compatibility alias.  The earlier `4.3817x` value was
withdrawn: QUDA had been left on a different smoother/coarse-iteration budget.
For a matched one-recursive-cycle comparison, rerun with QUDA MR smoother,
`smoother_tol=0`, and `coarse_solver_maxiter=1` outside the coarsest level.
The current sm70 c64 `16·32·32·48` three-level result is 14 outer iterations
in `0.655570 s` versus QUDA's 39 outer GCR iterations in `1.314577 s`
(`2.0052x`), both odd--odd MATPC.  Report the old value nowhere except as a
retraction.

The same run must include per-side plain BiCGStab reference records, excluded
from the speedup.  In the current large c64 point PyQCU MG/BiCGStab are
`0.655570/1.668540 s`, while QUDA MG/BiCGStab are
`1.314577/0.329849 s`; this contrast is required context, not a substitute
for the MG-vs-MG ratio.  Compare `--quda-strategy aligned` as the matched-cycle
primary and `--quda-strategy library` as a sensitivity point.

Keep the same-lattice two-level ablation in the report: on
`16·32·32·48` c64, PyQCU/QUDA are `1.944663/2.183002 s` at two levels and
`0.655570/1.314577 s` at three levels.  The corresponding PyQCU speedup grows
from `1.1226x` to `2.0052x`, which isolates the third-level benefit from
input, precision and strategy differences.

`_cg_orthogonalise()` now keeps only a read-only source and one destination
buffer per CGS pass instead of cloning both source and work.  `_block_orthogonalise()`
also allocates the C++ blocked layout as the primary storage and exposes the
Python order as a permuted view, so `to_qcu_blocked()` is zero-copy for the
matching dtype/device.

The c128 `16·32·32·48` full-double hierarchy now completes with the extended
setup protocol `strict_galerkin_column_batch=4`,
`strict_galerkin_projection_batch=16`, CPU canonical-block staging, and
null-basis offload.  With parity-bucket source ordering, the two PyQCU
transition setup times are 351.33 s and 202.72 s, total 585.28 s; the
source color count drops from 22 to 16 and C=4 calls from 132 to 96 per
level.  After `seal_cuda_runtime()` the benchmark must retain the detached-storage
evidence and release unused allocator blocks with `torch.cuda.empty_cache()` when the
caching allocator does not reuse them; otherwise the steady workspace can OOM.  The
call is an allocator-capacity remedy, not a solver-protocol step. The resulting
formal cache-hit solve is 20 outer iterations, `2.061594 s`, true residual
`1.78798e-8`; QUDA double gives 60 outer iterations, `16.166481 s`, and
`1.79244e-8`.  The conservative 7.8417x MG ratio is formal for solve
(the first independent run was 8.3507x).  The cold C=1 setup now also
completes via `release_python_setup_assets()` before `applyInitQcu`:
setup `2709.45 s`, steady `2.067186 s`, 20 iterations, and
`1.78798e-8` residual.  Keep this cold-start time separate from the
cache-hit solve ratio.
The cache identity binds physical assets, and a hit validates geometry plus
every tensor SHA rather than replaying the historical construction batch.

The experimental `strict_galerkin_block_dtype=torch.float32` path reduces
setup cost but changes coarse-block precision; on c128 small it increases
outer iterations from 14 to 35.  Treat it as a capacity/tuning experiment,
not as a substitute for the double-coarse main protocol.

## MRHS（多右端项）：`solve_mrhs` 是公开入口（2026-12-02）

先分清三种常被混称的 "MRHS"：

| 含义 | 结构特征 | QUDA | PyQCU |
|---|---|---|---|
| (a) 逐 RHS 循环复用预条件器 | for 循环 N 次单源 | 否 | 单源 driver 即此形态 |
| (b) 真块 Krylov | N 个 RHS 共享子空间、**B×B 块内积**、块正交化 | **是** | **是**（`variant="block"`） |
| (c) 批量 matvec + 独立 Krylov 序列 | 一次批量 matvec，但系数逐 RHS（对角内积） | — | **是**（`variant="diagonal"`） |

**QUDA 侧**（`invertMultiSrcQuda` 是真块 Krylov）：入口 `lib/interface_quda.cpp:3641-3649`
→ `solve(std::vector<void*>&)`（`lib/solve.cpp:325`）→ 底层
`BiCGstab::operator()(cvector_ref<ColorSpinorField>&, ...)`（`lib/inv_bicgstab_quda.cpp:80-141`），
内部用 `blas::norm2(b)`（`:85`）、`blas::xmyNorm(b, r)`（`:122`）这类**块 BLAS**，
一次 kernel 处理 N 个场。迭代轨迹因块正交化而与 N 次单源**不同**。

**不要混淆**：`lib/inv_multi_cg_quda.cpp` 是 **multi-shift**（多质量移位，`num_offset`/`offset[i]`，
见 `:32,131,178`），共享同一 Krylov 空间解 `(A+σ_i)x_i=b`。这与多右端项是两件事。
`pyqcu/torch/solver/_multishift_cg.py` 的 `multishift_cg` 对应的是后者。

### `solve_mrhs(backend=, operator=, b_batch=, control=, variant=, lock=, comm=, verbose=)`

后端无关门面，实现在 **`pyqcu/solver/_mrhs.py`**，从 `pyqcu.solver` 导出（`__all__` 字典序）。
块内核是 **`pyqcu/torch/solver/_block_krylov.py` 的 `block_bicgstab`**，已从
`pyqcu.torch.solver` 与 `pyqcu.solver` 两处导出。

```python
from pyqcu.api import MRHSControl
from pyqcu.solver import BatchCallableOperator, solve_mrhs

result = solve_mrhs(
    backend="torch",
    operator=BatchCallableOperator(batch_apply_fn=matvec_batch),  # 或裸 matvec 可调用
    b_batch=b,                                # [B, ...]，生产布局 [B, e, X, Y, Z, T/2]
    control=MRHSControl(rtol=1e-8, max_iter=1000,
                        block_size=B,
                        convergence_policy="per_rhs"),  # 或 "joint"
    variant="diagonal",                       # 生产默认；"block" = 真块 Krylov
)
result.x                       # [B, ...]
result.iterations              # 每 RHS 实际参与的轮数（锁定后不再增长）
result.true_residual           # 每 RHS 的 ‖b_i − A x_i‖（**门面独立重算**，不抄递推量）
result.relative_true_residual  # 每 RHS 的相对真残差
result.converged_per_rhs       # 每 RHS bool
result.per_rhs(i)              # → SolveResult（含 krylov_iterations / final_residual）
result.solve_result()          # → 聚合 SolveResult（krylov_iterations = 实际块轮数）
```

- `operator` 必须有批量入口：`apply_batch` / `matvec_batch` / `block_apply` 任一，
  或用 `BatchCallableOperator(batch_apply_fn=...)` 包一层。**`LinearOperator.apply()` 单独
  不够**（契约上它是单场的），门面不猜。
- `control` 是 **`pyqcu.api.MRHSControl`**（`pyqcu/api/config.py`，`SolverControl` 子类），
  新增两个字段：`block_size`（`Optional[int]`，与实际 `b_batch.shape[0]` 不符时拒绝）与
  `convergence_policy`（`"joint"` / `"per_rhs"`）。
- `lock=` 是 `convergence_policy` 的显式覆盖；**与之矛盾时报错**，不静默覆盖。
- 真残差是**门面自己重算**的（一次额外批量 matvec + 一次 `block_vdot`），
  不信任求解器递推残差——这是"不声称未验证的东西"的唯一实现方式。
- `diagnostics` 带 `solver_converged_mask` / `mask_mismatch_rhs`：当求解器自己的
  收敛掩码与门面的独立重算不一致时，那一列会出现在 `mask_mismatch_rhs` 里。

### 后端能力矩阵（fail-closed）

| backend | batch matvec | `per_rhs` 锁定 | `variant="block"` | 行为 |
|---|---|---|---|---|
| `torch` | 是 | 是 | 是 | 支持 |
| `cuda` | **否** | 否 | 否 | `MRHSNotSupportedError`，**不静默循环单源** |
| `kupl` | **否** | 否 | 否 | 同上 |

程序化读取：`pyqcu.solver.mrhs_backend_matrix()`（返回每后端一行）与
`pyqcu.solver.mrhs_capabilities(backend)`（含 `.require(...)` / `.explain(...)`）。
`pyqcu.api.models.BackendCapabilities` 新增能力位 **`block_krylov: bool`**，
未声明时 `require("block_krylov")` 抛 `ValueError`（沿用既有 fail-closed 语义）。

**CUDA/KUPL 为什么没有批量**：C++ ABI 只收 `_fermion_out`/`_fermion_in` 单场指针
（`apply_clover_bistabcg.cu:6` 等 5 个入口同构）；`lattice_clover_bistabcg.h:276`
用单基址 + `lat_4dim_SC` 偏移得到偶奇场；`_dot_mpi`（`:313`）只返回单标量；
`grep num_src` 在 ABI 头与 Python define 中 **0 命中**。`multigrid.cu` 里的 `batch`
是**格点**分块，与右端项批无关。所以"CUDA 批量"只能靠 N 次单源调用实现，
而那会伪造一个批量计时、并掩盖请求的能力根本不存在 → 直接 `raise`。
错误信息固定含 **"当前后端不支持批量，请用 backend='torch'"**。

```python
MRHSNotSupportedError          # 同时继承 NotImplementedError 与 ValueError
                               # 捕获它再循环单源是**调用方**的显式决定，不是默认
```

**CUDA/KUPL 的可行替代路径（已评估，未接入）**：`pyqcu/cuda/_multi_gpu.py` 的
`build_schur_levels(batch_build=True)` → `give_null_vecs_mt(batch_matvec=...)` →
`_schur_matvec_batch` / `_stencil_matvec_batch` 已具备**批量 matvec**
（`batch_mv = lambda x: _schur_matvec_batch(op, x)`，`_multi_gpu.py:140`），
只是这条批量链只服务 null-vector 逆迭代，没有被包成"给 N 个物理右端项求 N 个解"的
入口；且它的内层批量求解器正是 `_bistabcg_batch`（下面的 MPI 缺陷）。
要接入必须：① 把批量右端项的 halo/奇偶布局接进 `_schur_matvec_batch`；
② 把内层换成 `block_bicgstab`（否则多 rank 下仍然错）。
本轮**只评估不接入**。

### `block_bicgstab` 的适用边界

签名与返回（`pyqcu/torch/solver/_block_krylov.py:347`）：

```python
block_bicgstab(b, matvec_batch, tol=1e-6, max_iter=1000, atol=0.0, *,
               if_rtol=True, lock=True, variant="block", rcond=1e-12,
               reliable_update=None, comm=None, verbose=False, trace=None)
    -> (x, iterations_per_rhs, converged_mask)
```

| 项 | `variant="diagonal"` | `variant="block"` |
|---|---|---|
| 系数 | 逐 RHS 标量（装成对角 `[a,a]`） | 真 `[a,a]` 矩阵（`rho`、`R~^H V`、`T^H T`、`T^H S` 全 Gram） |
| 轨迹 | 与 B 次独立单源 BiCGStab **逐位相同** | 与单源不同（块间耦合） |
| 每轮 Allreduce | 3 次（O(1) in B） | 3 次（O(1) in B） |
| `reliable_update` 默认 | 0（关闭，保持逐位等价） | **20**（不开会假收敛） |
| 宽谱（cond=1e4） | 收敛 | **不收敛** |
| 生产默认 | **是** | 否，显式请求 |

**真实 Dirac 谱实测（2026-12-08，4⁴×4 c128、B=4、rtol 1e-5、
max_iter 200）**：`diagonal` 28 轮/2.65 s 收敛（相对残差 5.7–8.7e-6）；
`block` 跑满 200 轮仍发散（相对残差 **38–170**）。生产默认 `diagonal`。

**宽谱不收敛是算法性质，不是 bug**：块 BiCGStab 没有残差极小化性质，块 `omega` 步
（`omega = (T^H T)^{-1}(T^H S)`）只是在 `T` 张成的块空间上做正交投影，宽谱上解不出
好的下降方向。实测（`test_block_krylov.py` V3f，cond=1e4 实对角谱、B=4、`max_iter=800`）：
真残差 `2.27 / 2.55 / 0.693 / 0.346`（1 rank）/ `4.30e-01 4.66e-01 4.51e-01 2.32e-01`
（早先 1 rank 运行），全部跑满 800 轮仍判未收敛。**不要**把它当"调参能修"的问题；
良条件数算符上它是好的（V6 生产 6D 布局 34–35 轮，`rel < 1.6e-10`）——
那也只是比保守路径（9 轮）**更慢**，所以生产默认仍是 `diagonal`。

`reliable_update=0` 的块路径会**假收敛**（V2f：递归残差判据全 `False` 或提前收敛，
真残差停在 `1e-7`~`1e-6`），所以块路径默认 20 轮做一次 `b − A x` 替换并重置块状态。

### 真混合精度：c128 外层 + c64 MG 预条件（2026-12-08）

`pyqcu.torch.solver`（实现 `_mixed_mg.py`）实现单次求解内的真混合精度：外层 c128
FGMRES，预条件器在 c64 层级上运行。两个预条件器：
`MixedPrecisionVCycle`（固定 MR V-cycle）与 `LegacyCyclePreconditioner`
（自适应 cycle，限 `inner_tol`/`inner_iter`；实测加速配置）。后者会改写
层级的 `b_list`/`_cycle_stats`，**不可重入**，每个并发求解一个实例。与两段式的区别：只有一次外层
求解，最终残差始终用 c128 算子重算。

**实测（8³×16 c128、mass 0.05、levels=2、min_size=4、3 次配对中位数）**：

| 策略 | 迭代 | 墙钟 | 真残差 |
|---|---|---|---|
| 冷 c128 BiCGStab | 84 | 7.88 s | 8.9e-7 |
| 固定 c64 V-cycle 预条件 | 84 | 17.8 s | 9.3e-7 |
| c64 自适应 cycle 预条件（inner tol 0.6/4） | **26** | **6.74 s（1.17×）** | 9.25e-7 |
| 同上，c06r2n07（3 次配对） | **26** | 冷 18.01 s → **11.61 s（1.55×）** | PASS |

**已知边界**：
- Torch Legacy 层级在 8³×16 上对固定 V-cycle 没有迭代收益，V-cycle 不再加速；
  自适应 cycle（`mg.cycle()`，限 `tol=0.6`、`max_iter=4`）才有 84→26。
- `support_parity=True` + levels≥2 已于 2026-12-08 修复（可多层；两层/三层已实测）：
  parity 分支在 `[12,Lx,Ly,Lz,Lt//2]` 上用 `matvec_parity` 建 null 向量，
  粗算符用逐层惰性 `A_c = R A P`（`_LazyGalerkinOperator`）；`_level0_warm_start`
  把全场 x0 拆到奇部；`initial_residual` 早退也重建全场解。
  `test_parity_mg.py` PASS（两层）；三层 `torch_parity_mg.py` PASS
  （8³×16：parity 3.71 s/7.34e-7 vs full 10.92 s/8.79e-7，解差 1.22e-5）。
  逐层用上一层惰性算符的 `matvec` 建 null 向量。**cached assets 仍未实现**；
  惰性粗算符每次应用含一次细层 matvec，是正确性优先形式，不是最终性能形式。
- `operator.matvec` 的 canonical 判定已修为 `ndim==6`，否则粗算符
  `[E=4, X=3, ...]` 会被误判为 `[spin=4,color=3,...]`。
- 驱动：`pyqcu/testing/simple/torch_mixed_vcycle.py`（`--precond cycle`）。

### `solve_mrhs_shared`：共享 setup 的多 RHS（2026-12-08，真加速路线）

```python
solve_mrhs_shared(*, backend, setup, solve, apply, b_batch, control,
                  iterations=None, norm=None, verbose=False) -> MRHSSolveResult
```

契约：

- `setup()` **只调用一次**，返回 context；`solve(context, b_i) -> x_i` 每个右端项一次；
  `apply(context, x_i) -> A x_i` 只用来**独立重算** `||A x_i - b_i||/||b_i||`。
- `diagnostics` 写 `setup_seconds` / `solve_seconds`（逐 RHS）/ `total_seconds` /
  `setup_calls=1`；`method="shared_setup"`。
- `norm` 默认是本端欧氏范数；**多 rank 必须传全局范数**（native 端是 NumPy 场，
  门面不能假定 Torch communicator）。

**为什么它是 CPU 上唯一真实的 MRHS 加速**：批量 dslash 收缩在 CPU 上是
`B` 倍浮点（实测 `8^3x16` c128、B=4：`einsum('Eexyzt,bexyzt->bExyzt')` 0.122 s
对 4 次单源 0.031 s，`roll` 只占 4 ms；`bmm` 形式同为 0.125 s），批处理只省
发射/集合通信，不省算力。共享 setup 则直接去掉重复工作。

**Torch 实测（真实 stout+Clover 算子，4⁴×8 c128、mass 0.05、levels=2、
`min_size=2`、B=4）**：一次层级 setup 2.2 s + 每源 0.56–0.73 s，
共享总 4.76 s；每源重新建层 2.10–2.27 s/源、总 9.70 s → **2.04×**；
共享解与独立解**逐位相同（0.0）**。驱动 `pyqcu/testing/simple/torch_mrhs.py`，
正式端口用例 `torch/solver/mrhs-shared`（tier 0，断言 `setup_calls==1`、
独立残差、与冷启动解一致）。

**三端状态（2026-12-08，遵循 `pyqcu-three-backend-parity`）**：

| 端 | 批量 matvec | 共享 setup | 标记 |
|---|---|---|---|
| Torch | 单 rank 真批量（多 rank 回退逐项） | 已实测 **2.04×**（4⁴×8 B=4；驱动 1.84×，含不同运行） | 已交叉验证（合成算子 + 真实 Dirac） |
| KUPL | 无（fail-closed） | 层级资产由驱动建一次、`applyCloverMultigridQcu` 可重复调用；驱动待落 | 未交叉验证 |
| CUDA/DCU | 无（fail-closed） | 同一生命周期（build 一次 + 多次 solve）；设备缺失 | 未交叉验证 |

**不要**再把 `variant="block"` 的批量 Krylov 当加速卖点：它在宽谱不收敛，
良条件数上也比 `diagonal` 慢；批量 matvec 在 CPU 上本身不加速。

### ⚠️ `_bistabcg_batch` 的 MPI 缺陷（已知问题，多 rank 下不要用）

`pyqcu/torch/tools/_multigrid.py:417` 的 `_bistabcg_batch` **属禁改文件，缺陷未修**。
它是**批内独立**求解器，且所有标量都是 **rank 局部**的：

| 位置 | 代码 | 后果 |
|---|---|---|
| `:480-485` | `_vdot_batch` = `torch.einsum("Bk,Bk->B")` | 内积只做 rank 内求和，**0 次 Allreduce** |
| `:432,474` | `torch.linalg.norm(...)` | 残差范数也是局部的 |
| `:461-471` | `rho/beta/alpha/omega` 全由上述局部量导出 | 各 rank 走**不同**的系数 |
| `:475` | `if bool((r_norm < conv_tol).all()): break` | `.all()` 只压**批维**，无 MPI 归约 → 各 rank 判停时机不同 |

**实测（2 rank，`test_solve_mrhs.py` V4b–V4d）**：

- V4b：`_bistabcg_batch` 全程 **0 次 Allreduce**（monkeypatch `_communicator` 计数）。
- V4c：同一份代码在两个 rank 上分别跑，批量 matvec 调用次数 **6 vs 202**
  （rank 局部 `r_norm` 只是全局范数的部分和）。生产 matvec
  （`_schur_matvec_batch`）内部有 halo 交换，迭代数不同就等于集合调用次数失配
  → 挂死或读到脏 halo。
- V4d：局部内积算出的 `|alpha| = 4.0355` vs 全局 `9.0637`，相对差 **55.5%**。
  这不是舍入误差。

**所以：`_bistabcg_batch` 只在单 rank 上成立。多 rank 一律用 `block_bicgstab` /
`solve_mrhs`（替代品，已 2 rank ALL PASS）。** 它的唯一真实调用点仍是
`_multigrid.py:611`（`give_null_vecs_mt` 的逆迭代分支），生产入口
`pyqcu/cuda/_multi_gpu.py:173-179`；那条路径的多 rank 正确性因此也**没有**保证——
需要多 rank 建 null 向量时应显式换成 `block_bicgstab`，而不是相信旧路径。

### V1–V4 实测（`data/tmp/quda-pyqcu/test_solve_mrhs.py`，真实运行）

```bash
OMP_NUM_THREADS=1 python3 data/tmp/quda-pyqcu/test_solve_mrhs.py            # 1 rank: ALL PASS
OMP_NUM_THREADS=1 prterun -n 2 python3 data/tmp/quda-pyqcu/test_solve_mrhs.py  # 2 rank: ALL PASS
```

| 用例 | 配置 | 1 rank | 2 rank |
|---|---|---|---|
| **V1** `solve_mrhs(diagonal)` vs 4 次独立单源 `bistabcg` | `[4,96]` c128 HPD、`rtol=1e-8`、`per_rhs` | rel = `7.2e-16, 8.6e-16, 7.3e-16, 7.1e-16` | 同左（逐位相同） |
| **V1b** 同上 vs 稠密精确解 | 同上 | `7.4e-09 … 5.2e-09` | 同左 |
| **V1c** 每 RHS 迭代数 | 同上 | `(17, 18, 16, 18)`，`block_iterations=18` | 同左 |
| **V1d** 每 RHS 真残差 / 阈值 | 同上 | `6.2e-8 … 7.5e-8` / `1.4e-7 … 1.6e-7` | `8.8e-8 … 1.1e-7` / `1.9e-7 … 2.2e-7` |
| **V2** `variant="block"` 生产布局 `[4,2,4,4,4,2]` | f64、`rtol=1e-10`、`joint` | 34 轮收敛，真残差 `3.6e-10 … 1.2e-09`，vs 精确解 `4.6e-11 … 1.5e-10` | 35 轮，`4.8e-10 … 1.7e-09`，`4.5e-11 … 1.5e-10` |
| **V2e** 同布局 `diagonal` | 同上 | **9 轮**，err `3.96e-16` | 同左 |
| **V3** `backend='cuda'` / `'kupl'` | `_ExplodingOperator` 计数 | 抛 `MRHSNotSupportedError`，`operator.calls == 0` | 同左 |
| **V4a** 2 rank 下 V1 | 同 V1 | （不适用） | rel `7.2e-16 … 7.1e-16` |
| **V4a''** 各 rank 解/残差逐位一致 | 2 rank Allgather | （不适用） | `max|rank_i − rank_0| = 0.0` |
| **V4b** `_bistabcg_batch` Allreduce 次数 | monkeypatch `_communicator` | 0 | **0** |
| **V4c** `_bistabcg_batch` 各 rank 迭代数 | 域分解对角谱 | （不适用） | **6 vs 202** |
| **V4d** 局部 vs 全局 `\|alpha\|` | 域分解手算 | （不适用） | `4.0355` vs `9.0637`，**差 55.5%** |

`V4c`/`V4d` 是本轮把"`_bistabcg_batch` 的 MPI 缺陷"从断言变成**测量**的两个用例，
不要删——它们是这份警告唯一的证据。

`test_block_krylov.py`（块内核本身）同样 **1 rank 与 2 rank 各全 PASS**：

```bash
OMP_NUM_THREADS=1 python3 data/tmp/quda-pyqcu/test_block_krylov.py
OMP_NUM_THREADS=1 prterun -n 2 python3 data/tmp/quda-pyqcu/test_block_krylov.py
```

2 rank 下的关键数字：V1a `rel=3.3e-16`、V2a `1.1e-08…1.4e-08`、
V3a 锁定 `493` vs 联合 `1376`（2.79×）、V3f 块路径 800 轮后真残差
`2.27/2.55/0.693/0.346`（未收敛，算法性质）、
V4a `Allreduce = 1 + 3*rounds + 1`（`calls=8`，`rounds=2`）、
V4d `B=1/2/4/8` 每轮恒 3 次、V5a/V5c Gram `max|diff| = 0.0`、
V6a 生产布局 block `33–34` 轮 `err=1.30e-10`、V6b diagonal 9 轮 `err=3.96e-16`。

### 仍未接入的部分

`_bistabcg_batch` 本身没有切换到 `block_vdot`/`block_bicgstab`（禁改文件），
ABI 层仍无 `_NUM_SRC_`（C++ 侧一次只能收单场）。`_multigrid.py:611` 的
null-vector 逆迭代在多 rank 下仍走旧的 rank 局部路径。

### 底座原语：`block_vdot` / `block_norm_many`

实现在 `pyqcu/torch/tools/_linalg.py`（`block_vdot` / `block_norm_many` /
`_allreduce_flat`），经 `pyqcu/tools/__init__.py` 惰性路由导出为 `pyqcu.tools.block_vdot` /
`pyqcu.tools.block_norm_many`。签名：

```python
block_vdot(a, b=None, *, comm=None)        # [B, ...] × [B, ...] → [Ba, Bb] 复 Gram
block_norm_many(a, *, comm=None)           # [B, ...] → B 个 float（取 Gram 对角）
```

`G[i,j] = sum_k conj(a_i[k]) * b_j[k]`；`b=None` 取 `b=a` 得 Hermitian Gram。
关键实现点：先用一次 `_torch.matmul(a.conj(), bᵀ)` 做局部 GEMM，把 **B² 个标量**
压进一个连续缓冲区，再调 `_allreduce_flat` → **全省只 1 次 Allreduce**。与
`vdot_many` 的差别是后者只给对角 `[B]`（=B 次独立 Krylov），前者给完整 `[B,B]`（才能
做块系数混合与块正交化）。

**V1–V5 实测结论**（`data/tmp/quda-pyqcu/test_block_vdot.py`，39 项断言，
**size=1 / 2 / 4 各跑一遍全部 PASS**；`mpirun` 在本机因 hpcx 帮助文件缺失不可用，
改用 `prterun -n N`）：

| 项 | 结论 |
|---|---|
| V1 正确性 | 对独立 numpy/mpi4py 参考 `max abs diff = 0.0`（c128）；`a=a` 时 Hermitian 误差 `0.0`；实数 float64 `1.8e-15`；非方 Gram `[2,4]` 也对 |
| V2 单次归约 | B=4 时 **Allreduce 恰好 1 次**（256 字节一次发完 16 个复标量）；朴素逐对 `vdot` 基线是 **16 次**，即集合通信次数降 16×；B=2/4/8 都恒为 1（O(1) in B）；monkeypatch `_allreduce_flat`=1、`_allreduce_scalars`=0 |
| V3 与 `vdot_many` 一致 | `block_vdot(a,a)` 对角 vs `vdot_many`：`max abs diff = 1.4e-14`（2 rank）；`block_norm_many` vs `norm_many`：`0.0` |
| V4 多维批 | `[3,4,5,6]`→`[3,3]`，`max abs diff = 1.8e-14`；`[4,2,2,3,3,2]`（PyQCU 真实 `[B,e,X,Y,Z,T/2]` 布局）→`[4,4]`，`0.0`；B=1 退化正确；非连续 transpose 视图正确；边界（B=0、内维 0、内维不匹配、无批维标量）均按预期返回或抛 `ValueError` |
| V5 comm 回落 | 无 `_mpi_roll` 上下文时 `_communicator()` 确实回落到 `MPI.COMM_WORLD`（`is` 同一对象），不传 `comm` 直接调用结果正确 |

**接入状态（2026-12-02 更新）**：`_bistabcg_batch`（`_multigrid.py:417`）**仍**用
`_vdot_batch`（`:480-485` 的 `einsum("Bk,Bk->B")`，禁改文件），所以它仍是第 (c) 类
"批内独立"、且多 rank 下有 rank 局部标量缺陷（见上面「⚠️ `_bistabcg_batch` 的 MPI 缺陷」）。
`block_vdot` 现在已被真正使用：`pyqcu/torch/solver/_block_krylov.py` 的
`block_bicgstab` 全部标量都走它，`pyqcu/solver/_mrhs.py` 的 `solve_mrhs` 是它的公开门面。
ABI 层仍无 `_NUM_SRC_`，C++ 侧一次只能收单场。

## tr_lanczos 的零模判据（2026-12-02）

**问题**：`pyqcu/torch/solver/_lanczos.py` 的收敛判据原本是**纯相对**形式——
估计闸门 `|β·S[-1,i]| < tol·max(|θ_i|, 1e-30)`，真残差闸门
`‖Ay−λy‖ ≤ 100·tol·max(|λ|, 1e-30)`。周期边界 3D Laplacian 的最低本征值
**精确为 0**（常数色向量），`max(|λ|, 1e-30)` 在 λ=0 处退化成 `1e-30`，
阈值成了 `tol·1e-30 ≈ 1e-38`。

**是否真的卡死取决于三角化误差落在哪一侧**（两次独立实测均真实，配置不同）：

| 配置 | `atol=None` 行为 |
|---|---|
| `ncv=16, k=2, max_iter=80`，4³ / 8³ | **跑满 matvecs=81，`hit_max_iter=True`**，θ_min 已精确（−4.9e-15 / 5.2e-16） |
| `ncv=20, k=2, max_iter=200`，4³ | **正常收敛**，λ ≈ −2.4e-07，但因 λ 带 O(eps) 符号噪声而不可信 |

即：`|θ|` 恰好停在机器零（`~1e-16`）时闸门必卡死；停在 `~1e-7` 时阈值
`tol·1e-7 = 1e-15` 仍可达。**调用方无法预知落在哪一侧，所以零模算符应一律传 `atol`。**

**修复方式**（只改 `_lanczos.py`，不动 thick-restart / arrowhead 结构）：
新增参数 `atol: Optional[float] = None`，两个闸门都加上同一绝对下限——

| 闸门 | `atol=None`（旧行为，逐位不变） | `atol=<值>` |
|---|---|---|
| 残差估计（`:122`） | `tol·max(|θ|,1e-30)` | `max(tol·max(|θ|,1e-30), atol)` |
| 真残差核验（`:130`） | `100·tol·max(|λ|,1e-30)` | `max(100·tol·max(|λ|,1e-30), atol)` |

真残差闸门的绝对项**不乘** 100：`atol` 对调用方的语义必须是"真残差 ≤ atol"，
否则传 `1e-8` 实际放行 `1e-6`。相对项保留历史 100× 松量，非零模算符行为不变。

**`atol` 参数语义**：绝对残差容差，与 `tol` 的相对判据取并（谁宽听谁）。
`atol=None` 逐位退化为修复前代码——这是硬约束，既有唯一使用先例
`pyqcu/testing/regression/session-2026-08-24/c2_solver_smoke.py:88-104`
（`A†A` 型正定算符，`tol=1e-6`，不传 `atol`）必须不受影响。

**使用规则：零模算符（周期 Laplacian、任何 λ_min = 0 的算符）一律传 `atol`。**
不传时行为不可预测——可能跑满 `max_iter`（θ 其实已经正确），也可能"正常收敛"
但 λ 带 O(eps) 符号噪声（物理上应 ≥ 0）。建议 `atol` 取场范数量级的一个小分数，
如 `1e-8`~`1e-10`（c128 精度）。

**实测**（`data/tmp/quda-pyqcu/test_lanczos_zero.py`，CPU、complex128、
`python3 data/tmp/quda-pyqcu/test_lanczos_zero.py` 真实运行）：

| 用例 | 配置 | 结果 |
|---|---|---|
| **V1 回归** | `A†A`（48×48，对角占优），`ncv=24 k=4 tol=1e-10 max_iter=400`，`atol=None` | `θ=[5.00801920890808105e-01, 5.04292666912078857e-01, 5.05998909473419189e-01, 5.11179864406585693e-01]`，`matvecs=284`，与修复前 **逐位一致**（evals / matvec 数 / 未跑满标志 / `<y_i,v0>` 重叠全同） |
| **V1b atol 语义** | 同上，`atol=1e-14`（比相对门更紧） | 与 `atol=None` **逐位一致**（相对判据更松，结果不受影响） |
| **V1b 松 atol** | 同上，`atol=1e-3` | 提前到 `matvecs=109` 收敛，`max ‖Ay−θy‖ = 6.83e-04 ≤ 1e-3` ✓ |
| **V2 零模 4³** | `[3,4,4,4]` 周期 Laplacian，`ncv=16 k=2 tol=1e-8 max_iter=80` | `atol=None`：`matvecs=81`（跑满）、`hit_max_iter=True`、`θ=[-4.904409e-15, -3.904429e-15]`、真残差 `7.012e-15`；`atol=1e-8`：**`matvecs=10` 收敛**、`θ_min=-8.262e-17`、真残差 `3.568e-15 ≤ 1e-8`、`θ_1=2.000000`（解析值 2，正确） |
| **V2 零模 8³** | `[3,8,8,8]` 周期 Laplacian，同上 | `atol=None`：`matvecs=81` 跑满 + 假警告，`θ_min=5.207e-16`；`atol=1e-8`：**`matvecs=49` 收敛**、`θ_min=5.207e-16`、真残差 `9.691e-12 ≤ 1e-8`、`θ_1=0.585786` |
| **V3 反周期 Lt=16** | `[3,8,8,16]`，时间轴反周期 | `θ_min = 3.842944e-02`，真残差 `1.257e-10`；一维近似 `2(1-cos(π/16)) = 3.8429e-02`，比值 1.0000 |
| **V3 反周期 Lt=32** | `[3,8,8,32]` | `θ_min = 9.630547e-03`；一维近似 `9.6305e-03`，比值 1.0000 |
| **V3 反周期 Lt=64** | `[3,8,8,64]` | `θ_min = 2.409087e-03`；一维近似 `2.4091e-03`，比值 1.0000 |

V3 的比值 1.0000 只说明**量级与一维近似表吻合**（反周期零空间动量
`k0 = π/Lt`，`λ = 2(1−cos k0)`），不是三维谱的精确等式；8³ 横向体积
下横向动量取 0 的最低模确实只由时间轴决定，但这不是普遍成立的说法。

注意：脚本里必须显式把仓库根插进 `sys.path`——`data/tmp/` 下的脚本默认会
导入 `site-packages` 里安装的 `pyqcu` 旧副本（那份 `_lanczos.py` 与 git HEAD
逐位相同，正是修复前代码，拿来录基线很方便，见脚本的 `--impl pre|post`）。

## 2026-10-21 真残差与局部 stencil 构建

不要把 `applyDslashQcu(inverse_clover) + onsite` 的临时推导直接当作通用 true
residual 公式；在真实 `24³×64` c64 上该公式即使对单 rank 正确解也报约
`0.746`。可信 QCU 主口径是先保留 even/odd Clover 项，root-gather 后由独立
PyQCU `give_wilson + give_clover` 计算；计时与残差计算必须分离。

large-volume legacy MG 的第一层 stencil 在 `E_c*Nc` 较大时由生产调用方采用
`BatchedLocalSchur(W=8) + build_stencil_local(batch_size=4)`；类默认仍为
`W=10`。其局部窗口在
中心 `c±1` 块必须与全格 `P†DP` 等价；K=1/K>1 回归见
`test_stencil_batch_local.py`。缓存命中后正式 solve 只报告 worker MG 时间，
setup/load、首次 workspace 分配和残差探针必须另列。

## Laplacian 特征向量（2026-12-02）

`pyqcu/torch/solver/_laplacian_eigen.py` 的 `laplacian_eigenpairs` 把
「`_laplacian.py` 的 matvec 适配器」和「`_lanczos.py` 的 TR-Lanczos 底座」
接成一条**可用的端到端路径**——此前只有适配器和底座，没有入口。这是 QUDA
`eigensolveQuda`（`lib/interface_quda.cpp:2718`）在 PyQCU 侧的对应物。

从 `pyqcu.solver` 或 `pyqcu.torch.solver` 导入，两处 `__all__` 都已导出
（按字典序插在 `fgmres` 与 `mr` 之间）。

### API

```python
laplacian_eigenpairs(
    *, n_conv=1, ncv=32, tol=1e-8, atol=1e-8,       # ← atol 默认不是 None
    spectrum="lowest",                              # "lowest" | "highest"
    boundary_phase=None, backend="reference", gauge=None,
    device=None, dtype=None,
    lattice=None, v0=None, seed=None,               # 作用域：lattice 或 v0 二选一
    max_iter=400, deflation_shift=None,
    mpi_mode="auto", verbose=True,
) -> (evals: list[float], evecs: list[Tensor], info: dict)
```

- `info` 主键沿用本库 `SolveResult`（`pyqcu/api/models.py:134`）的 snake_case
  风格：`converged` / `iterations` / `true_residuals` / `status` /
  `orthonormality_error`，外加 `spectrum`/`backend`/`n_conv`/`ncv`/`tol`/
  `atol`/`deflation_shift`/`matvecs_lanczos`/`max_iter`/`mpi_mode`/`mpi_size`/
  `mpi_local_reductions`。
- **驼峰别名同时存在**：`info["Converged"]`/`info["Iterations"]`/
  `info["TrueResiduals"]`，值与 snake_case 主键逐位相同。
- `evals` 按 `spectrum` 排序（`lowest` 升序、`highest` 降序）；`evecs` 已
  重正交归一化（全局范数 1）。

### 与 QUDA `QudaEigParam` 的字段对应

| QUDA 字段（`include/quda.h`） | 本函数参数 | 说明 |
|---|---|---|
| `n_conv`（:558） | `n_conv` | 要几个**已收敛**的本征对。语义一致 |
| `n_kr`（:554） | `ncv` | Krylov 空间大小。语义一致 |
| `tol`（:562） | `tol` | 相对残差容差 `max(tol·|λ|, atol)` |
| —（QUDA 无独立 atol，`tol` 即绝对量） | `atol` | **PyQCU 专有**，见下「零模算符必须传 atol」 |
| `spectrum`（:548）`QUDA_SPECTRUM_SR_EIG`/`LR_EIG` | `spectrum="lowest"`/`"highest"` | 只支持 SR/LR；别名 `sr`/`lr`/`smallest`/`largest` |
| `eig_type`（:485）TRLM/BLKTRLM/TRLM3D/IRAM | 固定单向量 TR-Lanczos | **等价 `QUDA_EIG_TR_LANCZOS`，非 block**；重数用显式 deflation 补 |
| `invert_param`（:482） | `backend`/`gauge`/`boundary_phase` | 决定算符；这里算符固定是 3D Laplacian |
| `use_poly_acc`/`a_min`/`a_max`/`poly_deg`（:490-502） | **未实现** | 无 Chebyshev 多项式加速 |
| `max_restarts`/`check_interval`（:566-568） | 仅 `max_iter` | 只控制单次 Lanczos 的 matvec 上限，不是重启计数 |
| `qr_tol`（:564） | **未实现** | 投影矩阵用 `torch.linalg.eigh`（float64），无 QR 迭代 |
| `require_convergence`（:544） | **未实现** | 不抛错，只在 `info["status"]` 报 `not_converged` |
| `preserve_deflation`/`n_ev_deflate`（:505,560） | **未实现** | deflation 只在单次调用内有效，跨调用不复用 |
| `use_dagger`/`use_norm_op`/`use_pc`（:526-528） | **未实现** | 固定用裸 Laplacian `A`，不做 `A†A`/even-odd |

### 两条必须知道的口径

**(1) 零模算符必须传 `atol`。** 周期边界 3D Laplacian 的 λ_min **精确为 0**
（本征向量是常数色向量）。`tr_lanczos` 的纯相对判据 `tol·max(|λ|,1e-30)` 在
λ=0 处退化到 `tol·1e-30 ≈ 1e-38`：要么跑满 `max_iter`（θ 其实已精确），要么
"收敛"但 λ 带 O(eps) 符号噪声。**调用方无法预知落在哪一侧**（两次独立实测
见上一节「tr_lanczos 的零模判据」）。因此 `laplacian_eigenpairs` **默认
`atol=1e-8`**；传 `atol=None` 会恢复纯相对判据并发 `RuntimeWarning`。

**(2) `[3,Lx,Ly,Lz]` 场的谱是标量谱 × 3 重色简并。**
`laplacian_reference_matvec` 对色指标是恒等作用，`6x − Σ(邻居)` 逐 colour
分量独立，所以算符是 `L_scalar ⊗ I₃`。已用稠密对角化在 L=3 上核对：
`A == diag(scalar×3)` 逐位一致，零空间维数 = 3。
**所以拿解析谱比对时必须按重数展开**——4³ 的前 3 个本征值是 `0,0,0` 而不是
标量谱的 `0,2,2`。（这条踩过：第一版测试直接比标量谱，三个相对误差全是 1。）

(3) 单向量 Lanczos 在精确算术下每个**不同**本征值只给一个向量，重数信息会
丢。本函数用显式 deflation 补：

```
A_j = A + σ·Σ_{i<j} |u_i><u_i|,   σ = 4·|λ|_max + 1（|λ|_max 由 24 次幂迭代估）
```

σ 对谱宽恒有 σ > λ_max − λ_min，于是 `A_j` 的最低本征值就是下一个待求值
（含重数）。`deflation_shift=` 可显式覆盖 σ。

### V1–V5 实测

脚本 `data/tmp/quda-pyqcu/test_laplacian_eigen.py`，**真实运行**
（`OMP_NUM_THREADS=1 python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py`，
CPU、complex128、单 rank）。**16/16 PASS**：

| 用例 | 配置 | 结果 |
|---|---|---|
| **V1** L=4 | `n_conv=3 ncv=24 tol=1e-10 atol=1e-10`，`reference` 周期 | `evals=[-2.508e-15, -1.665e-16, 8.882e-16]` vs 解析 `[0,0,0]`，`max_rel_err=2.508e-15`，`it=56` |
| **V1** L=6 | 同上 | `evals=[4.718e-16, 2.478e-15, 4.022e-15]` vs `[0,0,0]`，`max_rel_err=4.022e-15`，`it=74` |
| **V1b** L=4 | `n_conv=6`（跨简并，真正考验 deflation） | `evals=[~0,~0,~0, 2,2,2]` vs 解析同，`max_rel_err=1.443e-15`，`it=85` |
| **V1b** L=6 | `n_conv=6` | `evals=[~0,~0,~0, 1,1,1]` vs 解析同，`max_rel_err=7.327e-15`，`it=124` |
| **V2** L=4 | 反周期 x，`λ_min` vs `6−2cos(π/4)−4=0.585786` | `rel=3.032e-15`，真残差 `3.16e-15 ≤ gate 5.9e-11` |
| **V2** L=6 | vs `6−2cos(π/6)−4=0.267949` | `rel=1.036e-15`，真残差 `9.49e-12 ≤ gate 2.7e-11` |
| **V2** L=8 | vs `6−2cos(π/8)−4=0.152241` | `rel=1.112e-14`，真残差 `7.22e-12 ≤ gate 1.5e-11` |
| **V3** L=4 | 正交归一 `<v_i,v_j>=δ_ij` | `max abs(<v_i,v_j> − δ_ij) = 2.220e-16` |
| **V3** L=6 | 同上 | `max = 2.220e-16` |
| **V4** L=4 周期 | `‖Av−λv‖/‖v‖` 对闸门 | `max=5.178e-15 ≤ gate 1e-10` |
| **V4** L=6 周期 | 同上 | `max=8.813e-15 ≤ gate 1e-10` |
| **V4** L=6 反周期 x | 同上 | `max=7.372e-11 ≤ gate 1e-10` |
| **V5** L=4 | `spectrum="highest"`, `n_conv=2` | `[12.0, 12.0]` vs 解析 `[12,12]`，`max_rel_err=5.921e-16`，降序正确 |
| **V5** L=6 | 同上 | `[12.0, 12.0]`，`max_rel_err=2.961e-16`，降序正确 |
| **V5b** L=4 | highest 可复现性 + 真残差 | 重复调用逐位一致，真残差 `5.89e-15` |

V4 的 `reference` 独立重算与 `info["true_residuals"]` 逐位相同（同一表达式）。

**V4 反周期那行 `7.4e-11` 为什么不是 1e-15**：反周期下 λ_min 不是零模，
`atol=1e-10` 是闸门但 Lanczos 的估计闸门先满足就返回；真残差仍在闸门内。

### 多 rank 状态：**已在 2 rank 上验证 PASS**（replicated 模式）

`OMP_NUM_THREADS=1 prterun -n 2 python3 data/tmp/quda-pyqcu/test_laplacian_eigen.py`
→ **16/16 PASS**，`V6_multi` 通过：

| 项 | 值 |
|---|---|
| `info["mpi_mode"]` | `replicated`（`size=2` ⇒ `mpi_local_reductions=True`） |
| rank0 `evals` | `[2.276e-15, 5.952e-15]`（与单 rank 同谱） |
| `max_rel_err` | `5.952e-15` |
| `orthonormality_error` | `1.554e-15` |
| `converged` | `True` |
| rank1 vs rank0 evals | **逐位一致** |

**但 replicated ≠ 域分解。** 必须知道 `_lanczos.py` 的归约口径是**混的**：

- `beta = tools.norm(w)`（`:110`）、`v0` 归一化（`:53`）、真残差（`:129`）
  走 `pyqcu.tools.norm`，那是**全局** MPI Allreduce
  （`pyqcu/torch/tools/_linalg.py:102-110`）；
- 但 H 的列 `_torch.matmul(Vm, Av)`（`:101`/`:177`）、重正交化
  `_torch.vdot(u, w)`（`:108`）、`H[0][0]`（`:56`）是**本地** torch 内积。

"本地 H + 全局 beta"在**域分解**（每 rank 只持一部分格点）下不成比例：H 是
全局内积的 rank 部分和（≈ 真值 1/N），beta 却是全局量；breakdown 注入的
`_torch.randn_like` 还会让各 rank 的基分叉。`_lanczos.py` 属禁改文件，本模块
不修它，而是用 `mpi_mode` 显式限定语义：

| `mpi_mode` | 行为 |
|---|---|
| `"auto"`（默认） | size==1 → `strict`；size>1 → `replicated` |
| `"replicated"` | 往 `_mpi_roll` 上下文栈压一个 size-1 的 communicator，`_linalg._communicator()` 优先取它（`_linalg.py:15-26`），于是 `tools.norm`/`vdot` 的 Allreduce 退化为恒等拷贝 ⇒ **全部归约变 rank 本地**，与 `_lanczos.py` 里本来就本地的 `torch.matmul` 口径一致。要求**每 rank 持整格副本** |
| `"strict"` | 不动归约。size>1 时发 `RuntimeWarning`：域分解下结果不可信 |

**replicated 模式要求每 rank 持完整格点**（`reference` 后端唯一正确的用法：
`laplacian_reference_matvec` 用 `torch.roll`，不做 halo）。`cuda`/`kupl` 后端
`LatticeLaplacian::run_mpi`（`cpp/cuda/qcu/include/lattice_laplacian.h:11`）自带
`MPI_Sendrecv` halo，理论上能做域分解，但被上面的 H 口径卡住 ⇒ **域分解当前
不支持**；活动分布式 roll 上下文下本函数直接 `NotImplementedError`，不静默出错。

**replicated 模式下调用方的内积口径也得跟着变**：归约降成本地后，"物理内积"
就是 rank 本地 `torch.vdot`；若再拿 `pyqcu.tools.vdot`（全局）算
`⟨v_i,v_j⟩`，size 份整格副本会被重复累加，对角元变成 `size` 而不是 1
（实测就是这个坑，`ortho=1.000e+00`）。用 `info["mpi_local_reductions"]` 选口径。

还有：多 rank 下各 rank 必须共用同一条起点，`seed=None` 会被钉到
`_DEFAULT_MPI_SEED`；显式传 `v0` 时请自行保证各 rank 一致。

### 与 QUDA eigensolve 的能力差距（未实现的都列出来，不要假设有）

1. **没有 block 求解器**：QUDA 的 `BLKTRLM`/`TRLM3D` 用 block Lanczos 一次
   解析重数；这里靠 deflation 串行解锁，`n_conv` 大时 matvec 数线性增长
   （V1b `n_conv=6` 用了 222 次 matvec）。
2. **没有多项式加速**：`use_poly_acc`/`a_min`/`a_max`/`poly_deg` 全无。
   收敛慢的谱（大体积、小 `ncv`）没有 Chebyshev 兜底。
3. **没有 ARPACK/IRAM**：`QUDA_EIG_IRAM` 无对应物。
4. **没有算符变换**：`use_norm_op`（`A†A`）、`use_dagger`、`use_pc` 都不支持；
   只解裸 Laplacian。求 Dirac 本征对需要另外把 `matvec` 喂进来（本函数不接
   任意 matvec，算符写死为 Laplacian）。
5. **没有跨调用 deflation 复用**：`preserve_deflation`/`preserve_evals` 无对应；
   每次调用从零开始。
6. **没有 `require_convergence` 语义**：不收敛只报 `status`，不抛错。
7. **谱类型只有 SR/LR**：LI/SI/LM/SM 未实现（Laplacian 谱全实，缺的那几个本来
   也没有意义，但 API 上确实不支持）。
8. **没有原生后端的实测**：`backend="cuda"`/`"kupl"` 代码路径复用
   `laplacian_matvec`（那部分已在 `test_laplacian_adapter.py` V1–V7 验证参考路径），
   但**本机无 GPU/NPU**，`laplacian_eigenpairs` 在这两个后端上**未真实运行过**。

### 2026-12-07 Laplacian 本征对：三端与 2 rank（新增分布式驱动）

`pyqcu/torch/solver/_laplacian_eigen_mpi.py`：面向**域分解**原生算符的
Lanczos（全程 MPI 全局内积、全重正交、`numpy.linalg.eigh` 提取 Ritz 对）。
**不要**用 `_laplacian_eigen` 在多 rank 上跑原生后端：它的 replicated 模式
要求每 rank 持整格副本，且 `tr_lanczos` 的本地 H + 全局 beta 在域分解下
不成比例（模块自身会拒绝）。

实测（8³、U=I、周期、c128，解析 λ = 0×3 + 4sin²(π/8)=0.58578643762690）：
- 1 rank：Torch/KUPL/CUDA 全部 PASS（参考算符残差 ≤2e-12，正交性 ≤4.4e-16，
  KUPL↔CUDA 谱一致 8.5e-15）。
- 2 rank（grid 2,1,1,1）：KUPL PASS（残差 6.6e-15，`ncv=120`）；
  Torch reference（replicated）PASS（9.1e-13）；CUDA PASS（残差 5.7e-15，
  正交性 2.9e-15）——依赖 `applyLaplacianQcu` 的 staging 修复（默认开启，
  见 pyqcu-cpp-qcu 技能）。

入口：`pyqcu/testing/python/conftest.laplacian_eigen_native.py`（1 rank）、
`conftest.laplacian_eigen_mpi.py`（2 rank 分布式）。

### 2026-12-07 MRHS 矩阵（Torch 驱动 + 原生 fail-closed）

`pyqcu/solver/_mrhs.py` 的能力矩阵（`mrhs_backend_matrix()`）：torch 支持
batch matvec / 块 Krylov / per-RHS locking / parity；cuda/kupl 全 False 且
`solve_mrhs` 在触碰算子前抛 `MRHSNotSupportedError`——**不得**改成静默循环
单源求解。

实测（移项自由 Laplacian `A=I+L`、8³、全局真残差判据）：
- 1 rank c64 B=2：diagonal 13 次、block 20 次；c128 B=4：diagonal 19 次、
  block 89 次，全部在 `max(rtol‖b_i‖, atol)` 内。
- 2 rank（grid 2,1,1,1、域分解 CUDA Laplacian 作批量算子、块内积全局
  Allreduce）：c128 B=4 diagonal 19 次、残差 1.0–2.2e-9 PASS。
- 精度地板：c64 用 `rtol 1e-5`（1e-8 时参考 BiCGStab 也停在 ~3e-5），
  c128 用 `rtol 1e-10`。
- 入口：`pyqcu/testing/python/conftest.mrhs_matrix.py`。

奇偶路径（`parity_preconditioned=True`，Wilson-Clover Schur 补，4³×8、
B=2、kappa=0.1）：c64 8 次 / 真残差 1.2–1.7e-4（容差 7.9e-4）、c128 10 次 /
4.7–4.9e-7（容差 7.9e-7），facade 的完整算符残差与独立重算逐位一致；
`joint + parity` 按契约抛 `MRHSNotSupportedError`。入口
`pyqcu/testing/python/conftest.mrhs_parity.py`。

### 两段式混合精度（三端统一配方，2026-12-07）

生产配方：c64 预解 → upcast → c128 主解（`_MG_USE_INIT_GUESS_=1`，
c64 阶段只作预条件，终解与独立真残差以 c128 为准）。

- **Torch**：`pyqcu.torch.solver.solve_two_stage(build_operator, b, ...)`；
  `build_operator(dtype)` 必须返回同一物理算符的不同精度实例。返回
  `(x, report)`，report 含两阶段迭代/分阶段秒数/`stage_residual_in_final_precision`/
  `final_true_residual`。验证脚本 `pyqcu/testing/simple/torch_two_stage.py`
  （4⁴×8、8³×16，mass 0.05；解差 5–9e-9）。
- **Torch 的 MG stage（推荐）**：`torch_two_stage.py --stage-mg` 用
  `LegacyMultigrid`（c64、levels=2、dof 12 24）作为 stage1，等价 CUDA 的
  c64 V-cycle。8³×16/mass 0.05：冷启动 177 次/18.2 s → 两段式 11.1 s
  （1.64×），解差 6e-9。`solve_two_stage(..., stage_solve=b_stage,op_stage->x)`
  可接入任意 stage1（MG、CA-GCR、外部解）。
  **硬前提**：`LegacyMultigrid` 必须传 `boundary_phase=(1,1,1,-1)`（2026-12-07
  新增参数）——不传时内部算子默认周期，与生产 t 反周期是不同算子（4⁴×8
  实测全残差 0.444 vs 2.4e-7）。`adaptive()` 在 `convergence_tol>3` 时会把
  `num_level` 降到 1，属预期行为。
- **KUPL**：`kupl_multigrid.py --init-guess PATH`（读 HDF5 解 slab，params[57]=1）。
  16³×16/mass 0.05：c64 39 次/2.55 s + c128 **29 次/2.73 s**（冷 57 次/4.95 s）。
  生产 mass −0.277 时 c64 阶段会跑满 max-iter（c64 全残差地板 ~2.5e-6），
  实用做法是 `--max-iter 300` 限深，热启动仍把 c128 从 72 次降到 43 次。
- **NUMA（KUPL 性能硬前提）**：无调度器/MPI 绑核时必须
  `KUPL_NUMA_BIND=1`（可加 `KUPL_MEMORY_NODE=local`），并清空
  `OMP_PROC_BIND/OMP_PLACES/GOMP_CPU_AFFINITY/KMP_AFFINITY`（env.sh 在
  `KUPL_NUMA_BIND=1` 时自动清）。16³×16 实测 5.58→2.74→2.55 s（2.04×/2.19×）。
- **KUPL levels≥2 的 dtype 校验缺陷（已修）**：`NumpyTensor` 必须有
  `dtype` 属性（返回 `str(array.dtype)`），否则
  `applyMultigridBuildNullVectorsQcu` 报 “got None”。小体积上层级 setup
  （10.9 s）远大于求解收益，与 CUDA 的“层级不加速”结论一致。

要点：c64 解在 c128 下的 Schur 地板约 2e-5（L32 c128 4 rank）/2.5e-6
（8³×16），stage1 推到地板即可，再深无益；性能收益随 c128 求解占比
增大而出现（L32：38.5→31.4 s；小体积可能持平）。
