# AGENTS.md — pyqcu.torch.solver

Dirac 方程 D ψ = η 的迭代求解器。

## 文件

| 文件 | 用途 |
|---|---|
| `_bistabcg.py` | BiCGStab(l) 求解器 + `bistabcg_history`（零初始解逐迭代残差历史复现） |
| `_krylov_drivers.py` | `TorchBiCGStabDriver` / `TorchCGDriver`：基于 `LinearOperator` 的统一控制与 `SolveResult` |
| `_legacy_multigrid.py` | `LegacyMultigrid`：33-stencil 自适应 V-cycle，最细层可走 CUDA QCU |
| `_multigrid_core.py` | `StrictMultigrid` 的 transfer、coarse operator、MATPC 与递归 hierarchy 参考实现 |
| `multigrid/` | Torch 具体层级 `StrictMultigrid` / `LegacyMultigrid`；三后端选择器位于 `pyqcu.solver.multigrid` |
| `_gmres.py` | `fgmres` — FGMRES(m) 右预条件求解器（flexible GMRES，移植自 DDalphaAMG-SM fgmres.cpp） |
| `_mr.py` | `mr` — MR 最小残差求解器（quda inv_mr 思想，非 Krylov 平滑器；正规方程方向 p=A†r + 步长 ω 阻尼） |
| `_multishift_cg.py` | `multishift_cg` — 多质量 CG（quda updateAlphaZeta 递推；一次 matvec 序列同时解全部移位系统） |
| `_cacg.py` | `cacg` — CA-CG（s-step CG，MGS 正交化基 + 极小残差块解，quda 思想稳健化移植） |
| `_lanczos.py` | `tr_lanczos` — thick-restart Lanczos 特征底座（Wu–Simon arrowhead 重启，deflation 用 Ritz 对） |

## 导出 API

### `bistabcg(b, matvec, tol=1e-6, max_iter=1000, x0=None, if_rtol=False, verbose=True, history=None)`

标准 BiCGStab。`matvec` 为可调用对象 `matvec(src) → dest`。`history` 传入 list 时逐迭代追加
`float(||r||)`（含初始 ||r0||，共 max_iter+1 条以内）——供收敛曲线绘制与 h5 持久化。

**Breakdown 检测（R2 增加）**：`rho ≈ 0`、`vdot(r_tilde, v) ≈ 0`（pivot breakdown）、`vdot(t, t) ≈ 0` 时抛 `RuntimeError`。

**容差**：`if_rtol=True` 用 `tol * ||b||`；否则绝对 `tol`。

### `bistabcg_history(b, matvec, tol=1e-6, max_iter=2000, if_rtol=False) -> List[float]`

零初始解复现 BiCGStab 逐迭代残差历史 `[||r0||, ||r1||, ...]`（整合自 logs/dev78_2 与
pyqcu/testing/qcu/multigrid/legacy 的同名函数；legacy 套件 2026-10-15 已删除，本模块为其规范位置）。用途：C++ 求解路径只输出收敛点，用同一 matvec 在
torch 上数学等价复现参考收敛曲线（零 C++ 改动）。breakdown 时返回已收集部分并打印
提示（不抛异常，画图友好）。

### `fgmres(b, matvec, tol=1e-6, max_iter=1000, restart=30, x0=None, precond=None, if_rtol=False, verbose=True, history=None)`

FGMRES(m)：右预条件广义极小残量（flexible GMRES），`precond` 可逐迭代变化（SAP/MG
smoother 等非常数预条件）；`precond=None` 退化为标准 GMRES(m)。算法：Arnoldi MGS 正交化 +
复 Givens 旋转 + 上三角回代 + 重启（DDalphaAMG-SM 移植）。`history` 语义：内迭代追加残差
估计 `|g[j+1]|`，每重启周期末追加真实残差 `||b-Ax||`。Krylov 基存储为展平向量，
matvec/precond 调用前自动 reshape 回输入形状（任意布局兼容）。

实测（RTX 4060 / CPU，4x4x4x8 Wilson D，kappa=0.125，rtol 1e-6）：FGMRES 与 BiStabCG 解
一致（相对差 ~8e-6），CPU/CUDA 残差一致 9.4e-7。

### `mr(b, matvec, tol=1e-6, max_iter=1000, x0=None, matvec_dag=None, omega=1.0, if_rtol=False, verbose=True, history=None)`

MR 最小残差迭代（quda inv_mr 思想）：`p=A†r; α=ω·<p,p>/<Ap,Ap>; x+=αp; r-=αAp`。
每迭代一次 A + 一次 A†，内存 O(1) 向量数，作 MG smoother 或粗略预求解。
**`matvec_dag=None` 默认取 A 自共轭——仅当算子 Hermitian 时正确**（如奇偶 Schur 补；
Wilson 全算子是 γ₅-Hermitian 非厄米，必须显式传 `matvec_dag = γ₅·A·γ₅`
（spin 维 diag(1,1,-1,-1)），否则步长错误可发散）。
c128 实测严格单调收敛（10274 迭代 rel 2.5e-10）；c64 有精度地板（~1e-4 相对），
平滑器级精度预期。

### `tr_lanczos(matvec, v0, ncv=32, k=6, tol=1e-8, max_iter=400, verbose=True, atol=None)`

`tr_lanczos` — 最低 Hermitian 本征对（thick-restart Lanczos）。`atol=None`（默认）是
**纯相对**容差，与修复前逐位相同；`atol=<float>` 追加一个**绝对**残差下限，判据变成
`max(tol·|λ|, atol)`（真残差闸门同理，绝对项不乘历史 100× 松量）。
**零模算符（λ_min = 0，如周期边界 3D Laplacian）必须传 `atol`**：纯相对判据在 λ=0 处
退化为 `tol·1e-30 ≈ 1e-38`，永远不可达，只能跑满 `max_iter` 并误报未收敛。
详见下文「2026-08-22 整合新增」的 `tr_lanczos` 条目与
`skills/pyqcu-solver/SKILL.md` 的「tr_lanczos 的零模判据（2026-12-02）」一节。

### `Multigrid` / `StrictMultigrid` / `LegacyMultigrid`

`Multigrid(variant="legacy"|"strict", backend="torch"|"cuda"|"kupl", **kwargs)`
是统一选择器，默认 `variant="legacy"`；Legacy-MultiGrid 是 QCU 默认开发、调试和优化对象，
Strict-MultiGrid 只用于显式对照、算法参考或特殊备选。三个层级实现统一使用
`setup()`、`solve()`、`close()` 生命周期。
Torch 后端直接对应 `StrictMultigrid` 与 `LegacyMultigrid`，CUDA/KUPL 在各自
`multigrid/` 子包暴露同名入口。

自适应多重网格 V-cycle，可配置多层级。

**构造参数**：`dtype_list`/`device_list`（每层）、`U`/`clover_term`/`kappa`/`u_0`、`clover_ee_inv`+`clover_oo_inv`（二者都给出 → `with_cuda_qcu=True` 最细层 C++ 后端）、`min_size=4`、`max_level=4`、`mg_grid_size=[2,2,2,2]`、`dof_list=[12,24,24,...]`、`tol`/`max_iter`/`num_restart=5`、`num_convergence_sample=50`、`support_parity=False`

**关键方法**：`init()`（逆迭代建 null-space 向量、local-orthogonalize、Galerkin 粗网格算子）、`solve(b, x0)`、`cycle(level)`（递归 V-cycle）、`adaptive(iter)`（收敛停滞 ≥3 次则降到最粗层）、`levels_back()`、`plot(save_path)`（仅 root rank）

**执行层**：
- 层 0（最细）：`with_cuda_qcu=True` 时 C++ CUDA 后端做 BiStabCG 平滑
- 层 1：C++ CUDA 后端粗网格 dslash（`_coarse_dslash_cuda()`）
- 层 2+：纯 Python einsum

**C++ 后端集成（层 0）**：`applyInitQcu`/`applyEndQcu` 管理 scratch 生命周期；`applyCloverBistabCgQcu` 全 BiStabCG 求解；`applyCloverBistabCgDslashQcu` 单次奇偶预处理 dslash；**调用间必须递增 `_SET_INDEX_`**。

**C++ 后端集成（层 1）**：`applyMultigridRestrictQcu`/`applyMultigridProLongQcu`（层间转移）、`applyMultigridCoarseDslashQcu`（粗网格算子）。Hopping 矩阵打包为 `[2, 4, E, E, Xc, Yc, Zc, Tc]`（pm dir Eout Ein XYZT）。

**粗网格校正后 BiCGStab 状态重置（R3 fix）**：粗网格校正 `x = x + e_fine` 后残差 r 已变，必须重置全部 BiCGStab 状态：`r_tilde = r.clone()`，p/v/s/t 归零，rho_prev/alpha/omega 复位为 1.0。否则 `rho = vdot(r_tilde_old, r_new)` 无意义。

**收敛跟踪**：每轮记录两次 `r_norm`（粗网格校正前后）。plot 显示两者。

**调试工具**：`_verify_coarse_dslash(level, tol)` 对比 CUDA 粗网格 dslash 与 Python einsum 参考。

### 多线程多卡驱动

- `MultiGpuMultigrid`/`verify_multi_gpu_mg`：延迟导入（`__getattr__`，避免 tools._multigrid ↔ solver 循环依赖），
  单进程多线程一线程一卡运行 C++ Clover Multigrid；要求单 MPI rank（mpirun -np 1）。

### CUDA 混合路径同步与 breakdown 重启（2026-08-14）

- **同步**：`_matvec`/`_restrict_cuda`/`_prolong_cuda`/`_coarse_dslash_cuda` 的 C++ 调用后
  必须 `torch.cuda.synchronize()` —— C++ 私有流写固定输出缓冲，与 torch 默认流无
  跨流同步 → iter 0 breakdown（vdot(r_tilde,v)≈0）。此前依赖隐式时序，偶发失败。
- **BiCGStab 自动重启**：breakdown（rho/rtv/tts < 1e-20 或 alpha/omega 非有限）时
  保留当前 x/r，重置影子向量与系数后继续（不再抛 RuntimeError）；收敛不受影响
  （8x8x8x8 1L residual 8.7e-7、8x8x8x16 2L 7.8e-7 实测）。

### 多线程实例并行（Python multigrid）

- 每线程独立 `solver.LegacyMultigrid` 实例（各持独立 params/set_ptrs/状态）可并行求解
  （2 线程 8x8x8x8 1L 实测 6.3e-7/9.5e-7 均收敛）。
- **确定性（2026-08-24 bug41）**：构造新增可选 `seed` 参数——给定时初始 b/x0 用
  独立本地 CUDA Generator 生成，消除多实例全局 RNG 竞争（默认 None 行为不变）。
  注意 cann.randn 不透传 generator，实数 randn 分支直用 torch.randn。
- **solve 后必须显式释放（2026-08-24 bug41 补强）**：ThreadPoolExecutor 并发场景
  实测特定时序下单实例千迭代停滞（残差 ~7.9 不收敛）；`mg.solve()` 后立即
  `mg.end(); del mg; gc.collect(); torch.cuda.synchronize()` 后连续 3 轮双实例
  全收敛（8.0~9.9e-06 稳定区间）。
- **前提**：线程池启动前主线程须预热 torch lazy 初始化（clover inverse 等，
  如 `torch.linalg.inv(torch.randn([4,4], device='cuda'))`），否则 worker 并发
  首次触发报 "lazy wrapper should be called at most once"。
  `MultiGpuMultigrid.solve()` 已内置该预热。

### 多实例资源管理（2026-08-14）

- `multigrid.end()` 释放 init 创建的 C++ LatticeSet（槽位 0.._max_set_index）；
  `__del__` 自动调用（先设备同步）。16³×32 大格子单实例 init 构建仍可能 OOM
  （null 向量逆迭代每向量一个 LatticeSet 的 pre-existing 设计，小格子正常）。
- **多实例循环必须显式**：`mg.end(); del mg; gc.collect()` —— 依赖隐式 GC 释放
  的时机不可控，会与后续实例的 C++ 操作并发干扰（实测 3 实例循环隐式 GC 时
  第 2 个实例残差 ~O(1)；显式 end+del+gc 后 3 实例全 9e-7 收敛）。

## 2026-08-22 整合新增（refer 源：quda/PyQUDA 移植）

### `multishift_cg(b, matvec, shifts, tol=1e-6, max_iter=1000, x0=None, if_rtol=False, verbose=True) → List[Tensor]`

多质量 CG（quda inv_multi_cg_quda.cpp updateAlphaZeta 递推，Jegerlehner hep-lat/9612014）：
一次 matvec 序列同时解 `(A+σ_i)x_i=b`（A Hermitian 正定）。shifts 升序，最低者为主链，
其移位**就地折入 Ap**（`Ap += σ₀·p`，quda axpyReDot 语义）；其余链 ζ/α/β 相对主链递推。

- **勿移除 σ₀ 折叠**：内部 r 必须恒为 (A+σ₀) 的真残差——只折进标量 pAp 不折进向量时
  r 漂移量恰为 σ·x 累积，收敛判据失真（实测 N=32 即现 rel≈0.17 假收敛）
- **勿加中途重同步**：周期性替换 r/p 打断 CG 共轭性 → 发散（实测残差 24→214 单调恶化）
- ζ 数值防护：非有限或 |ζ|>1e15 时冻结该移位（c64 精度地板防护）
- 主链仅在其余移位全体收敛后才允许停（`converged_count >= n-1` 门）
- `multishift_cg_true_residuals(b, shifted_matvec, shifts, xs)` 验证助手
- 实测：c128 rel~1e-14；c64 κ~8 时 ~2e-7

### `cacg(b, matvec, tol=1e-6, max_iter=1000, x0=None, n_krylov=8, ...)`

CA-CG（s-step CG，quda inv_ca_cg.cpp 思想）：每外迭代构建 m 维 Krylov 基（m 次 matvec
一次同步块），MGS 正交化 + 极小残差块解，块末真残差可靠更新。

- **与 quda 的两处有意偏差**：(a) MGS 正交化基替代裸幂基（裸幂基 ‖A^i r‖ 指数膨胀→Gram
  病态→廉价残差与真残差脱钩，实测 N=64 即崩；quda 靠 Chebyshev 基规避且其 CA-CG 模板
  实例化已禁用）；(b) 跨块 beta 对齐未移植 → 收敛率≈重启 GMRES(m)，单调性由 minres 保证
- Gram/G/x 更新用堆叠 [k,N] 批量 matmul（k² 独立 vdot 的 7.8× 提速实测）
- 实测：c128 rel~2e-15（κ~8）；c64 ~2e-7

### `tr_lanczos(matvec, v0, ncv=32, k=6, tol=1e-8, max_iter=400, verbose=True, atol=None) → (evals, evecs)`

thick-restart Lanczos 特征底座（quda eig_trlm 思想，Wu–Simon）：正交基显式投影矩阵 H、
全重正交化、基满后保留 k 个最低 Ritz 向量+残差方向重启（arrowhead 解析重建 H）。
为 GMRES-DR/eigCG 类 deflation 提供 Ritz 对底座。

- **H 必须对称双写**：`H[l][j]=H[j][l]=col[l]`——torch eigh 读下三角，单侧填充会读到
  相邻步残留的垃圾行（实测出现 -56.8 假 Ritz 值，A⪰0.5 不可能）
- **pending 占位保护**：重启/注入后末行列是零占位；循环退出走 fallback 前必须补算末列
  （1 次 matvec），否则谱被零特征值污染（实测返回 θ=0.0000）
- **收敛双闸门**：估计 |β·S[-1,i]|<tol·|θ| 通过后再做真残差核验 ‖Ay−θy‖≤100·tol·|θ|（防 c64 假收敛）
- **`atol` 参数（2026-12-02 新增，零模判据修复）**：绝对残差容差，默认 `None`
  = 纯相对旧行为，**逐位不变**（既有唯一使用先例
  `pyqcu/testing/regression/session-2026-08-24/c2_solver_smoke.py:88-104` 不传 atol，
  实测 evals/matvec 数/收敛标志全同）。给定后两个闸门都加绝对下限：
  估计闸门 `max(tol·max(|θ|,1e-30), atol)`、真残差闸门 `max(100·tol·max(|λ|,1e-30), atol)`
  （绝对项**不乘** 100，否则 `atol=1e-8` 会实际放行 `1e-6`）。
- **零模算符必须传 `atol`**：周期边界 3D Laplacian 的 λ_min **精确为 0**（常数色向量），
  纯相对判据里 `max(|λ|,1e-30)` 退化成 `1e-30`，阈值 = `tol·1e-30 ≈ 1e-38`，
  机器精度下永不可达 → 必跑满 `max_iter` 并误报 "may not have converged"，
  尽管 θ 已经精确是 0。实测（`data/tmp/quda-pyqcu/test_lanczos_zero.py`，c128）：
  `[3,4,4,4]` 上 `atol=None` 跑到 `matvecs=81` 报未收敛、`atol=1e-8` 则 `matvecs=10`
  收敛且 θ_min=-8.3e-17、真残差 3.6e-15；`[3,8,8,8]` 上 `81 → 49` 次 matvec，
  θ_min=5.2e-16。V1 回归基线与修复前逐位一致（284 matvec，4 个 θ 全同）。
- 实测：c128 分离谱 k=5 err~1e-14；c64 ~2.5e-6

## 分布式 Strict-MG setup（2026-09-18）

- `StrictMultigrid` 支持 `process_grid` 与 `comm`：任一维大于 1 时，
  `setup()` 期间激活 `pyqcu.torch.tools._mpi_roll` 的线程本地上下文，并把内部 fine 算子替换为
  `pyqcu.torch.tools._distributed_setup` 的 halo 包装（只对分解维扩一层 ghost）。
- 多 rank 下 site-batch/colored 路径必须由分布式上下文驱动；未提供 `process_grid`
  时 `_strict_galerkin` 直接 fail-closed，不做“各 rank 各自周期”的错误构造。
- 单 rank 路径保持逐位不变（无上下文时所有 roll 退化为 `torch.roll`）。
- 口径：最细层总迭代数仍是外层 FGMRES 的 `total_iter`；per-level smoother/coarse
  迭代由 strict trace v3 的 `iteration_count` 记录。
