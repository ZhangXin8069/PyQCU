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

---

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

### 2026-12-21 后续：halo overlap 与 L24 batch 扫描（新库 `63a5b648…`）

- 在 `run_wilson_batch` 加入 copy-stream D2H/H2D overlap 与每方向合并 MPI halo 消息，
  并把 standalone 标量上传改为 pinned async；MG 48-src L24 2-DCU
  (`grid 1112`, mg `4444`, c128+coarse-c64+fine64, in-run 无 cache, tune
  `fgmres-mu10`)：**batch=12 solve 105.015 s**（4 片 25.700/26.510/26.768/26.037）
  vs **batch=1 146.389 s**（36.088/37.031/36.648/36.621），**mrhs 批处理加速
  1.394×（+39.4%）**。这是当前新库结论，取代旧 v9 库（`b24c…`）的 133.148 s /
  1.106×（历史保留）。
- t0 12-src batch 扫描：b1 36.088、b2 27.126、b3 26.454、b4 26.109、b6 25.920、
  b12 25.700 s；B≥4 后饱和。作业 76262256/76262435（各 1 node/2 tasks/2 CPU/2 DCU，
  Elapsed 00:03:43 / 00:04:22），日志
  `refer/huzc/runs/huzc_L24_qcu_mg_new_b12.log` / `..._b1.log`。
- standalone c128 BiCGStab 新融合入口 `applyCloverBistabCgMultiRhsQcu` 已实现
  （compact Clover block batches、halo overlap、批量 BiCGStab 向量/点积），
  但 L24 t0 融合 b2/3/4/6/12 = 81.709/80.395/81.505/82.679/84.999 s，仍慢于
  同库非融合单源基线 t0 71.292 s（~0.83×）；该结论不得写成 standalone 正加速。
  MG 对 standalone 同 48-src solve：105.015 vs 282.185 s = **2.69×**，须与
  mrhs 批处理 1.394× 分开报告。混合精度 standalone `PYQCU_CLOVER_BISTABCG_MIXED=1`
  batch=1 t0：每源 3.987–6.883 s（中位 4.681 s），迭代 582–791（中位 679），
  残差门 PASS。
- **打包构建修复**：CUDA `.cu` 不得显式 `#include <algorithm>`（NVIDIA nvcc +
  GCC 12.4 libstdc++ 在 `bits/stl_algo.h` 解析失败，pip 构建 `build-nv.sh`
  exit 2）；已从 `multigrid.cu`/`apply_multigrid_strict.cu`/`mrhs_multigrid.cu`
  移除并给 `CMakeLists-nv.txt` 加 `CMAKE_CUDA_STANDARD 11`。PyPI 0.3.1 不可变，
  需新 release 才能修复 pip 用户；本地 DTK 增量构建通过，外部 NVIDIA/GCC12.4
  的干净 wheel 构建仍待发布验证。

- **mrhs 融合内核补全与最终实测（2026-12-21）**：`pyqcu.mrhs` CUDA c128 两层级 fused scope 更新为 `fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_dslash_halo_vector_dots_batched;halo_send_recv_batched`；standalone scope 追加 `;halo_send_recv_batched`。库 sha256 `1f64cd479e262b64cd986a8af93bfaab145f92050e5282c87cf63617c9d03d96`。L24 2-DCU t0 实测：MG mu10 b4 solve 22.110 s（旧 26.109 s，-15.3%，iters 33–35，residual 3.92e-9–5.16e-9 PASS）；standalone fused b4 66.495 s（旧 fused 81.505 s，-18.4%，旧非融合 71.292 s；iters 571–729，residual 6.17e-9–9.19e-9 PASS）。正确性 smoke：2-rank MG（job 76267665）、4-rank 多轴 grid2112（job 76268029）、standalone（job 76268028）全 PASS。完整 48-source 复核：MG mu10 b12 88.771 s（旧 105.015 s，-15.5%，job 76267917）；standalone fused b4 268.368 s（旧非融合 282.185 s，-4.9%，job 76268052）。历史 v9/旧版逐列粗层描述仅作历史证据保留。
