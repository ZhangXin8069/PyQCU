---
name: pyqcu-multigrid
description: 当任务涉及 multigrid 的 setup、cache 生成与复用、三后端（CUDA/KUPL/torch）之间的一致性要求、MG 加速效果评估，或要判断 MG 的瓶颈在 setup 还是 solve 时使用。
---
# MultiGrid：setup 与 cache 的硬性要求

> **Strict-MultiGrid 事实弃用（2026-12-09）**：接口保留、仅作对照/参考；调用会发出 `StrictMultigridDeprecationWarning`。除非用户强制要求动 Strict-MG，后续批次不得更新或优化它；生产使用 Legacy-MultiGrid。

## 硬性要求 1：同端 solve 必须用同端 cache 生成器

**这是原则问题，不是性能优化。** 任何后端的 MG solve 只能消费**该后端自己的**
setup 产物。不得用 Torch 的 Python builder 生成 CUDA/KUPL solve 的粗空间
资产，也不得反向。

| 后端 | 唯一允许的 setup 入口 |
|---|---|
| **CUDA / DCU** | `pyqcu.cuda.qcu.applyMultigridBuildNullVectorsQcu` + `applyMultigridBuildStencilLocalQcu`（C++ 内核） |
| **KUPL** | `pyqcu.kupl.qcu.applyMultigridBuildNullVectorsQcu`（同 ABI，KUPL 的 C++ 实现） |
| **Torch** | `pyqcu.torch.tools.build_schur_levels` / `give_null_vecs`（Python） |

### 为什么这条是硬性的

1. **算法不同端**：Torch 的 `build_schur_levels` 在 Python 里逐粗格点跑 matvec
   （`pyqcu/torch/tools/_multigrid.py:943` 的 `for c_idx in range(Nc)` 内层分配整个
   细层缓冲、只填一个粗块）。L24×64 的两级 MG 需要 `Nc = 12×12×12×16 = 27648`
   次细层 matvec，**97% 的算力花在零区上**。C++ builder 用批量探测内核 +
   batched window，量级完全不同。
2. **精度/边界不同端**：C++ builder 读的是 `params`/`argv` 里的真实算符配置
   （含 `set_ptrs[100]` 的边界相位掩码），Python 路径要调用方手工保证一致。
   历史上已经因此出过一个真实 bug：粗空间用周期算符构建、solve 用反周期，
   MG 直接 `rc=1`。
3. **MPI 语义不同端**：C++ builder 走 `params` 里的 process grid/rank/size，
   逆迭代的 halo 交换与全局归约与串行全局构建**逐位等价**；Python 路径在
   多 rank 下需要调用方自己拼 patch。

### 已知的豁免

**Transition ≥ 2 无法用 C++ builder 构建。** 原生入口
（`lattice_solver.cpp:898-899`、`lattice_multigrid.cpp:1653-1657`）要求父层算符
是 gauge + Clover 对、且父层细格点尺寸等于 LatticeSet 几何。而 L≥2 的父层是
33-tensor Galerkin stencil（onsite + one hop 的表示装不下 33 点模板）。
所以：

- `--levels 2`（只有 transition 1）→ **必须**走同端 C++ builder
- `--levels ≥3` 的更高层 → 只能走 `pyqcu.testing.simple.mg_transition`
  的 Python builder，这是**唯一**的合法跨端点，且该模块自带两道发布前闸门
  （Galerkin `≤2e-5`、`lonv` Gram `≤1e-4`，失败不写 cache）

### 例外 2：非平凡边界相位（`--t-boundary -1`）——原生 builder 已支持

历史上 C++ 的 local-window builder 对非平凡相位是 **fail-closed** 的（返回
status 7），因为窗口 dslash 以 `HopPhase=false` 编译、device params 只有
58 个 int。生产配置（stout + c128 + t 反周期 + atol 1e-9）因此无法建粗空间。

**现在原生 builder 直接支持，不需要退回 torch。**

原理：窗口 dslash 是采集补丁上的 **周期** 算符，窗口边界的 wrap 只有在
"窗口跨越该方向全部本地跨度"时才等于全局边界。因此
`launch_multigrid_build_stencil_local` 对每个 **带相位** 的方向把窗口扩到
全本地跨度（`W_d = Lf_d`），**并把窗口原点锚定在 0**——否则
`start = center*b - b - pad` 会让全局边界落在窗口的**内部**切片，
HopPhase 内核在窗口 wrap 处取负就作用错了位置。锚定在 0 后
全局坐标与窗口坐标一致，全局边界正好是窗口 wrap；随后用
`wilson_dslash<T, false, true>`（HopPhase=true）读 66-int 参数块里的
hop sign，在正确的 hop 上取负。周期方向仍用 `3b+3` 小窗口，并把该方向的
hop sign 强制为 +1，防止相邻相位方向污染子格 wrap。

**五个窗口内核必须用同一套原点约定**：gather_gauge、fill_source、
onsite_inverse、onsite_subtract、以及 restrict/project 内核各自重算
start；只改其中几个会得到"能收敛但迭代数明显变差"的粗算子（实测漏掉
restrict 内核时 18 it 变成 50 it）。改这里一定五个一起改。

实现要点（`cpp/cuda/qcu/src/multigrid.cu`）：
- `local_params`/`parity_params` 改为 `_HOP_PARAMS_SIZE_`（66），
  从 `set->host_params` 整块拷贝 hop signs；
- `device_params_other/target` 按 66 int 分配/拷贝；
- 两次窗口 dslash 按 `build_phase` 分派到 HopPhase=true/false 模板；
- 不再返回 status 7。

代价：只有相位方向窗口变大（生产通常只有 t，而 `W3 = Tf` 本来就是全跨度，
所以 **t 反周期不增加窗口体积**；只有 x/y/z 带相位时才扩大）。
`--coarse-builder torch` 保留为独立交叉校验；实测 16³×32 一层次构建超过
15 min（900 s 预算打满），不是生产路径。

边界：`--levels ≥3` 的 `_build_native_schur_levels_deep` 只验证过 transition 1
（同一 C++ builder）；更高 transition 走父层 33-tensor stencil 的宽模板内核，
相位在其张量里隐式携带，但没有专门的探针回归，**不要宣称 deep 层级已验证**。

KUPL 端（4-rank mg2 `--mixed-coarse` 的 Galerkin 4.9e-2 缺陷与粗
halo 面级诊断见 `pyqcu-kupl` 技能 §“4-rank mg2 `--mixed-coarse`
Galerkin 缺陷”）：单 rank 的 `compute_dslash_site` → `source_at_delta` →
`boundary_hop_sign` 已经携带 `phase_sign`，`VectorView::sign` 在累加时取负，
所以串行 builder 天然支持相位。多 rank 的 `build_local_stencil_distributed`
自己从扩展 gauge 帧算 hop、不经过 `source_at_delta`，因此新增了一步：
在填充 `gauge_ext` 时，对带相位方向、且本 rank 位于全局最后一片的 link
`U_mu(L-1)` 取负（parity-compressed t 上按 `t2 = T/2-1` 且 full-time 奇偶
为 1 的那一个 field 条目）。halo 交换随后把这个取负的 link 传给邻居的
ghost，反向 hop 用 `U^dagger` 自然同样带符号。

驱动层：`kupl_multigrid.py --t-boundary -1` 在调用任何 `applyInitQcu` 之前
设置 `KUPL_BOUNDARY_PHASE=1,1,1,-1`；独立残差参考
（`relative_full_residual` / `distributed_relative_residual`）也接收
`phase=`，在全局边界 hop 上取负，否则会把正确的反周期解误判为失败。
粗空间缓存身份新增 `t_boundary` 字段，旧的周期缓存不会被反周期运行复用。

验证（2026-12-06，8³×16 c64、levels 2、dof 12/24）：
1. 1-rank 建 lonv 缓存，2-rank 用 `--reuse-lonv` 跳过 null-vector 构建、只跑
   分布式 stencil；把两个 rank 的导出 slab 拼回全局后，`lonv`/`hnn`/`hdg`/`sit`
   与 1-rank 串行 builder **逐位一致（rel=0.0）**。
2. 2/4-rank **不跳过任何步骤**（分布式 null-vector + 分布式 stencil）：
   `atol=1e-6`、t=-1 时 2 rank PASS 真残差 `6.8314e-07`、4 rank
   （grid 2×2×1×1）PASS `6.8307e-07`；同配置 1-rank 为 `6.8292e-07`，
   2/4-rank 解与 1-rank 的相对差分别 `1.024e-07` / `1.022e-07`
   （c64 epsilon 量级）。t=+1 2-rank 同配置亦 PASS（`7.975e-07`）。
   这说明分布式 null-vector 构建与分布式 stencil 可以独立于 1-rank
   缓存工作。

**三个已知坑（2026-12-06）**：
- KUPL `multigrid_build_null_vectors` 的内层 BiCGStab 迭代上限取自
  `params[_MAX_ITER_]`（CUDA `applyMultigridBuildNullVectorsQcu` 同样）。
  用 `--max-iter 3` 之类的小值做“快速外层”会把 setup 一并饿死，报
  `NULL_VECTOR_INVERSE_ITERATION: non-finite or out-of-tolerance true
  residual`。setup 与 solve 共用这个上限，不要设得低于内层需要。
- `set_ptrs` 必须是 **101** 槽：KUPL 的 `make_geometry` 每次 init 都读
  `set_ptrs[100]` 相位字。把 100 槽的数组交给它会造成越界读，读到指针位
  时抛 “bits outside the four directions” 并 `MPI_Abort(2)`；这类错误
  只在“堆刚被其它分配动过”时出现，看起来像 rank 相关问题。
- `kupl_multigrid.py` 里 gauge digest 的 `comm.bcast` 曾经被缩进在
  `if rank == 0` 内：rank>0 抛 `requires a gauge SHA256`、rank 0 阻塞，
  表现为“2-rank 跑十几分钟没结果”。集合通信必须在所有 rank 上调用。

torch 端的 `build_schur_levels(op=phase-aware dslash.operator)` 也支持。
三端能力对齐。

### V-cycle 性能与三层 MG（2026-12-06，16³×32 c64 t=−1 生产档）
- 成本构成：每个外层方向一次 V-cycle 约 **59.7 ms**，其中**融合粗层求解
  52.4 ms（88%）**；4 步 MR 平滑 + restrict/prolong + axpy 合计仅 ~7 ms。
- 融合粗层求解每次 V-cycle 从零起算，默认 `max_iter=200`、`tol=atol×1e4=1e-2`
  对预条件子过解。实测：`--coarse-max-iter 5` 把粗层 52.4→12.1 ms、
  总墙钟 **3.104→1.226 s（−60%）**，外层方向 52→64，真残差不变；
  生产建议显式传 `--coarse-max-iter 5`（或 6）。更紧的粗层 tol
  （1e-4 / 1e-6）分别 6.2 s / 48.6 s，不要用。
- `PYQCU_MG_FUSED_COARSE=0` 强制非融合（graph segment + warm start）
  粗层路径；本 DCU 上实测更慢（5.98 s；cap5 下外层劣化到 87 blocks），
  只作诊断开关。
- **三层 MG**：三个真实缺陷已修——(a) `_build_native_schur_levels_deep`
  父层起点应为 `fine_odd // mg`；(b) `build_schur_levels` 的 `E_prev`
  从硬编码 12 改为 `E_parent`（深层父 dof 是 24）；(c) `CudaCoarseSchurOp`
  的 stencil 元组顺序是 `(sit, hop_nn, hop_diag)`，原两处调用按
  `(hnn, hdg, sit)` 传入导致 hop_diag 越界 VMFault。修复后 smoke PASS，
  但 16³×32 上 126 blocks、24.3 s（融合）或 FAIL（非融合）：level-2
  只有 384 自由度，且融合 kernel 在 n=384 仍有 ~26.5 ms 固定开销。
  **该层级在此规模不划算，保留为已验证备选，不作默认。**

### CUDA 多 rank 生产路径（2026-12-06，AC9R、8³×16、c64、t=−1，2 rank）

多 rank MG 的真实阻塞不是 MG 内核，而是**进程-设备绑定**与**相位贯穿**：

- `LatticeSet::init` 在多进程下按 **shared-memory local rank**（或
  `PYQCU_MPI_DEVICE_ID`）执行 `cudaSetDevice`。Python 张量必须放在同一张卡上。
  把 `--device cuda:0` 发给所有 rank，rank 1 的内核会在 device 1 上访问
  device 0 的分配，表现为 `pick_up_u_{x,y,z,t}` VMFault（fault 地址恰为
  allocation base），随后对端 rank 的 MPI Isend 报 0016——后者是**次生错误**。
  `QcuRuntime.from_lattice` 现在对 size>1 的 cuda 调用做硬校验；
  `worker.py`/`_distributed_mg_cache.py` 都先设 `PYQCU_MPI_DEVICE_ID=local_rank`
  再用 `cuda:<local_rank>`。
- 反周期必须贯穿**整条**生产链：native `set_ptrs[100]` 相位字、KUPL
  `KUPL_BOUNDARY_PHASE`、coarse-cache identity（`t_boundary`）、worker 的独立
  NumPy 残差和 QUDA 侧的 `LatticeInfo(t_boundary=-1)`。生产 MPI 入口
  `mpi/solve_case.py`、`worker.py`、`build_full_mg_cache.py` 均已支持
  `--t-boundary -1`；缓存文件名带 `tbp/tba` 标签，避免周期/反周期互相覆盖。
- 生产验证（作业 75058615/75058610 同批，2 rank，grid 1×2×1×1）：
  - coarse cache（全局 E=12、mg 2⁴、nv_iters=1）setup 17.3 s；
  - fine-only：独立分布式 NumPy 真残差 **9.015e-7**（atol 1e-6），PASS；
  - 2 层 MG：**9.480e-7**，PASS，`n_vcycles=1`、`coarse_iters=8`。
  两侧 rank 的残差与迭代历史逐项一致；这同时验证了 t=−1 的
  clover/null/stencil/solve/residual 全链路。
- `run_test()`（verbose 诊断路径）末尾的 `cudaGetLastError()` 在多 rank 下会
  读到 **801 operation not supported**。已排除 MG 自己的内存释放：把所有
  `cudaFreeAsync` 改成「先同步流、再 `cudaFree`」后，`ca-gcr-end` 仍为 801；
  run_ca_gcr 内其余 CUDA 调用都带 `checkCudaErrors` 且流同步成功。因此它只能
  来自 MG 之外的运行时组件（MPI/UCX 或 cublas 内部的 HIP 调用）写入线程
  last-error，**尚未定位到具体调用**。生产 `run()` 路径不消费该 last-error，
  故不受影响；诊断模式不要把 801 当作求解失败。
- `cudaFreeAsync` 在本 DTK 上对仍有排队工作的流可能返回 801；CA-GCR/FGMRES
  的 scratch 释放统一走 `mg_release_scratch`（先 `cudaStreamSynchronize` 再
  `cudaFree`），避免未检查的 stale error。

### 2026-12-07 CUDA null-vector builder 是假逆迭代（已修）

- `cpp/cuda/qcu/src/multigrid.cu::launch_multigrid_build_null_vectors` 的内层循环
  原为 `v -= S^{-1}(S v)`。精确求解时 `S^{-1}(S v) = v`，更新恒为零；容差 1e-2 的
  不完全求解只留下**求解器噪声**，因此 CUDA 的“近零空间”近似随机，MG 在 L24×64
  上方向数 36→32（几乎无加速）。KUPL 端早已改为真正的逆迭代
  （`legacy-residual/1`），CUDA 没有跟进。
- 修复：每步求解 `S x = v`，令 `v ← x`，最后统一归一化 + CGS2 正交化
  （与 KUPL 语义一致）。**所有旧 coarse cache 必须重建**，不能复用。
- 验收：同一 L24×64 2 rank CA-GCR cap5 下，比较修复前后的外层方向数与独立
  真残差；不得只报单步耗时。

### 2026-12-07 生产性能消融（L24×64 2 rank，c64、t=−1、atol 1e-6）

- **推荐生产配置（2026-12-07 06:25 定稿，实测最优）**：
  `--outer fgmres --levels 1 --smoother mr --mu-pre 0 --mu-post 20`
  → **2 次 FGMRES 迭代 / 0.200 s（5 样本 median, MAD 2.4e-4）/ 独立真残差
  4.12e-7 PASS**，**不需要 coarse cache**。逐 rank（同 gauge/源/atol）：
  1 rank 0.184 s、4 rank 0.172 s；同批 QUDA MG 是 0.340 / 0.257 / 0.232 s
  → **qcu-mg 在 1/2/4 rank 上分别快 1.85× / 1.29× / 1.35×**，迭代数 2 vs 4。
  c128 2 rank（post16）0.475 s / 1.30e-7。2 层 MG 版（E12 cache +
  `--coarse-max-iter 1` + post20）是 3 次 / 0.228 s。
- **FGMRES warm start（2026-12-07 修复）**：`run_fgmres` 此前无条件清零
  `st.x`，`_MG_USE_INIT_GUESS_` 只有 CA-GCR/BiStabCG 读取；现在同样从
  `r = b - A x0` 起步。1-level DCU 实测 cold 9 V-cycles/0.0528 s →
  warm 0/0.00104 s；2-level 7→0 V-cycles（真残差 3.0e-7）。
- **`--outer fgmres` 已是统一默认**（2026-12-07）：worker、solve_case、
  mpi/qcu_multigrid、simple/qcu_multigrid、simple/kupl_multigrid 以及
  `pyqcu/cuda/multigrid/legacy_multigrid.py`（mode 字为 0 时自动写
  FGMRES|MR|post20|pre0）。`ca-gcr`、`bicgstab*` 与 `cg` 事实弃用（2026-12-09）：保留接口，
  仅作消融/兼容；除非开发者明确要求，后续不再更新。
- FGMRES 的 MGS 已修共轭（`dot_mpi(w,V[i])` 返回 `w†V_i`，必须再共轭）；
  修正前后本工况结果逐位一致（0.1999 s / 4.12e-7）。
  关键教训：**外层 Krylov 是瓶颈，不是 MG 层级**——同一 V-cycle 下
  CA-GCR（块幂基 + 4×4 Gram）要 12 个方向（1.40 s），FGMRES(10) 只要 2–3 次。
  `--mu-post` 的最优点随 rank/精度略变（16→0.239 s，20→0.199 s，
  24→0.231 s），生产建议 20，残差裕度 ~2.4×。
- 历史默认（4 步预 CG、无后平滑、CA-GCR）是 28 方向 / 1.748 s；
  post 8/16/32 在 CA-GCR 下是 20/12/8 方向，墙钟 1.65/1.40/1.48 s。
- 粗层 cap 1/2/3/5/16 在 CA-GCR 下方向数都是 12，墙钟
  1.202/1.267/1.325/1.458/1.951 s：粗层精度对收敛零贡献，只付往返成本。
- **预平滑的固定步 CG 在 Schur 算子上有害**：S 只有 γ5-Hermitian、
  `γ5 S` 不定，CG 的 α/β 不是有效平滑。`--mu-pre 0` 单独就把 28→12。
- `--mu-pre` 槽语义：**负值 = 显式 0 步**，0 = 未设（默认 4）；Python 侧
  `--mu-pre 0` 会编码为 -1。`--mu-post` 打包在 `_MG_USE_OUTER_MODE_`
  的 bit16–23（值+1），params 仍是 int32[58] ABI。
- **粗层 cap 5→16 不改变方向数**（只变慢）：粗层精度不是限制；粗 BiCGStab
  5 次迭代已把粗残差从 0.2525 降到 1.2e-8。2 rank 粗层每迭代 ~5.3 ms 中
  主要是 3 次 D2H+`cudaStreamSynchronize` 的主机往返（1 rank 无同步
  0.06 ms/迭代）；MPI_Allreduce 实测只有 8.7 µs。
- **`PYQCU_MG_TRACE_VCYCLE=1` 的量纲陷阱**：`P x_c` 是解空间修正，
  `|in − P x_c|` 不是残差；必须再 apply 一次 `fine_dslash_op` 得到
  `|in − S(P x_c)|`。本会话第一版 trace 用它得出“粗修正只降 3–7%”的
  结论是错的，不要引用。
- **`fine_dslash_op(out, in)` 的缓冲区约束**：它内部同时把
  `set_ptr->device_vec0` 和 `device_vec1` 当 scratch，`in` 不能是这两个
  之一（否则第二次 hop 会把输入覆盖）。levels=1 的 MR 路径曾因此恒不收敛
  （500 方向）；MR 残差必须放 `rt0`（与 V-cycle post-smoothing 相同）。
- 差距现状：QUDA MG（nvec=6、2 层、PC/Schur）同一问题 4 方向 / 0.257 s
  （nu_post16+MR 时 2 方向 / 0.168 s）；单步 Schur dslash 双方都约
  4–5 ms，差距在**每次 matvec 的残差压缩**。已排除多 rank、层级
  （verify 全 PASS）、粗层精度、MPI 延迟、null 基低模含量（本征/子空间/
  奇异/固定步滤波四种基都 12 方向）。下一步是 QUDA 式 setup（CGNR 低奇异
  null space + spin-blocked aggregation + CA-GCR/K-cycle 平滑）。

### 2026-12-07 Petrov-Galerkin 左右奇异对（`--petrov`，默认关闭）

- 缓存新增可选 `lonv_l` = U = S V/|S V|（块正交化）；运行时
  `set_ptrs[46+fl]`，`restrict_op` 用 U、`prolong_op` 用 V，
  stencil builder 用 U 做限制（A_c = U†SV）。
- 一致性通过：`verify` 的 galerkin 误差 5.70e-7 PASS；A_c 在 k=0 的
  12×12 谱 [15.4, 21.6]、虚部 ~1e-7（正定）。
- **性能无改善**：V-cycle 每步粗修正只降 2–4% 残差，与随机子空间基线
  （coarse rank/fine rank = 3072/49152 = 6.25%）一致；8³ 500 次不收敛。
  原因：粗空间与残差的低模内容不对齐，而非转移对偶性。
- `verify` 的 `restriction_prolongation`/`projection` 只对自伴转移
  （R=P†）成立；Petrov 对下 FAIL 属预期，不要当回归。
- L24 上任何 null 滤波强度（BiCGStab 2/3/4/8/16 步、逆迭代、子空间迭代）
  都得到块相干度 [0.60, 0.089, …]：12 列在 2 步内塌到同一模式。
- 另修：粗层 `r0 < 1e-4` 跳过分支现在会清零 `st.x`——旧代码跳过时保留
  热启动解，V-cycle 会 prolong 一个陈旧校正（Petrov 对下实测放大残差 5×）。
- 全局正交化（QUDA `post_orthonormalize`）不能只在 overlap patch 上做：
  发布的 lonv 是 rank 局部 slab，若只在 patch 上 GS，stencil 用的 V 与运行时
  lonv 不一致，构建器的 "published cache does not match rank slabs" 会
  fail-closed。要做必须先在全局 V 上跨 rank GS，再发布 lonv 并建 stencil。

### 2026-12-07 stout 生产链（worker/solve_case）

- `--stout-nstep/--stout-rho/--stout-dir-ignore` 已在 worker/solve_case/
  mpi/qcu_multigrid；worker 先把 KUPL 奇偶压缩规范场 `[2,3,3,4,...]` 展开成
  `[3,3,4,x,y,z,t]`，用 `support_parallel=True` 的 `stout_smear`（并把
  `--grid` 写进 `PYQCU_PROCESS_GRID`，否则多 rank halo 会按错误分解交换），
  再压回后建 Clover。cache 复用现在校验**完整 identity**（lattice/dtype/
  mass/csw/dof/mg_grid/boundary_phase/stout/gauge_file_sha256 或
  gauge_canonical_sha256），不再只比 stout 三元组。
- **builder 的 null 向量必须与 stencil 用同一 smeared 场（2026-12-07 修）**：
  `_distributed_mg_cache.py` 原先只在 stencil patch 阶段做 stout，null 向量
  建在未 smeared 场上；新增 `_smear_local_gauge()` 在
  `_build_cuda_null_vectors/_build_kupl_null_vectors` 之前做同参数分布式
  stout。修复后同一等级的 `lonv` 与旧 cache 差 max 0.30。
- Torch 核与 KUPL 参考核实测一致：max|A−B| 4.2e-7（8³ 随机场）；
  真实 L24 上 4-rank 分布式 CUDA smearing 与串行 GPU **逐位相同**
  （max 0.0），与串行 CPU 差 5.1e-7。smearing 本身无缺陷。
- **`run_fgmres` 的自适应预条件门控是 4-rank stout 迭代暴涨的根因**：
  窗口 W=6、几何平均残差因子 ≥0.9 连续 2 窗即永久关闭 MG，退化为无预条件
  FGMRES；该消息只在 native verbose 下打印。4 rank + stout + 默认
  `mu_post=20` 会触发（≈590 次、每迭代仅 ~0.009 s），`mu_post>=30` 不触发。
  worker 现固定 native verbose=1 并把日志增量里的 `FGMRES-GATE`（历史名 `GCR-GATE`）计数写入报告
  `preconditioner_gate_events`/`preconditioner_gate_disabled`；排查迭代数
  异常时先看这两个字段。
- **4 rank（2×2×1×1）stout 实测**（L24×64、max-iter 2000）：最佳是
  **levels=1 + mu_post=35：39 次 / 4.956 s**（QUDA nvec6 137 次 /
  6.372 s，QCU 快 1.29×，解差 6.1e-5）。levels=2 E=12 mu30 51 次/
  7.672 s、E=24 mu30 46 次/8.659 s、CA-GCR 29–36 s：层次与 CA-GCR 都
  不进入最优配置；粗校正仍未带来墙钟收益。**mu35 只用于 smeared
  近临界算符**：未 smeared 时它仍收敛 2 次，但墙钟从 0.173 s 拉到
  0.282 s，生产默认应保持 mu_post=20。
- **`--restart` 对 FGMRES 外层无效**：`run_fgmres` 的重启长度硬编码
  `m=10`，`num_restart` 只作粗校正间隔且该路径不使用，因此
  `--restart 5/10/20` 结果逐位相同；不要把它当调优旋钮。
- 2 rank（2×1×1×1）stout(1,0.125,4)：QCU 60 次/6.00 s vs QUDA
  137 次/7.66 s，解 rel 3.32e-5；4 rank 因本地平滑器分域效应迭代升到
  39–59（mu35/30），仍靠每迭代更快保持墙钟优势。c64 下解向量差在
  ~1e-6 真残差处可被容差放大到 1e-4 量级，1e-5 的 parity 目标需 c128
  或更紧的 atol。
- 顺带修：`pyqcu/kupl/qcu.py` 的 gauge 布局索引网格未跟随设备
  （PyQUDA 会话下 RuntimeError）；QUDA benchmark 的 `stout_smear_qdp`
  QDP 轴序错误且未设 `PYQCU_PROCESS_GRID`。

### 2026-12-07 粗层冷启动修复 + 构建加速（重要）

- **粗解跨外层迭代热启动是真 bug（已修）**。`apply_mg_prec` 过去对 V-cycle
  保留 `levels[1].has_solution`；FGMRES 每次作用在单位范数的新 Arnoldi 向量
  上，cap=1 的粗解追不上新右端，旧校正被反复叠加——trace 实测 `|x_c|` =
  0.30 → 0.71 → 3.47 → **161**，`|in−S·P·x_c|` 同步放大 161×。现在每次
  `apply_mg_prec` 前重置 `x_c/has_solution/r0_ref`；`PYQCU_MG_WARM_COARSE=1`
  可恢复旧行为（仅对照）。修后 trace 全程 `rel_reduction ∈ [0.979,0.995]`。
  同时修了 trace 自身：`fine_dslash_op` 会清 `device_vec0/1`，校正要暂存
  `device_vec2` 并在 axpy 前拷回，否则 trace 会改变解。
- **测量口径**：`logs/clover_multigrid.log` 是进程级共享日志，并发作业会
  交叉写入；迭代数一律读每个 case 自己的日志。
- **修正后的 L24 矩阵**（c64、2 rank、随机源、m=−0.277、atol 1e-6）：
  l1 post20 2 次/0.199 s；l2 post20 2 次/0.225 s；l1 post4 9 次/0.229 s；
  l2 post4 9 次/0.367 s；l2 post4+pre4 5 次/0.280 s；l2 post2 17 次/0.480 s。
  粗校正每 cycle 只降 0.5–2%，从不有害也不降低迭代；**L24/L32（≤32³×64）与
  m=−0.30 上强 MR(20) 平滑器已把外层压到 2 次，粗层无加速空间**。L32：
  l1 0.397 s / l2 0.448 s vs QUDA MG 0.548 s；解 rel 8.92e-7。
- **构建加速**（资产逐位一致，外部 ABI 不变）：
  - stencil：每粗点重算 9×9×9×32 窗口 → 整 patch 只算一次 `S·V`
    （12 probe × 2 跳）+ 33 邻域块求和：L24 190.0 → **10.8 s（17.6×）**。
  - 写盘：mpio ~30 MB/s → rank 0 串行 HDF5（1.38 GB/s）：52 → **8.7 s**。
  - L24 setup 260.3 → **26.5–43.9 s**；L32 构建 115 s。
  - 发布 slab 与旧实现逐位一致（旧 manifest 哈希对不上是 sidecar 陈旧）。
- **预平滑的最终结论（别把它当 MG 加速）**：m=−0.31 上两层
  `pre2+post20` 是 2 次/0.240 s，看似赢过一层 post20（3 次/0.286 s）；
  但 **一层 post24 = 2 次/0.232 s**，比两层还快。两层的 2 次收敛等价于
  把平滑预算加到 24 步，粗层净值 < 2 步平滑。墙钟最优始终是一层平滑器
  （物理点 post20 2 次/0.199 s；m=−0.31/-0.315 post24 2 次/0.232/0.231 s；
  post16 3 次/0.237 s、post28 2 次/0.262 s）。
- **混合精度路径缺口**：`apply_mg_prec_mixed`（仅粗细层 dtype 不同时启用）
  没有 post-smoothing，是同源缺陷，未修；均匀精度路径不受影响。

### 2026-12-07 c128 真实生产 MG 协议（L32/L48）

- **工况**：L32=32³×64、L48=48³×96；c128；stout 1 步 ρ=0.125、
  dir_ignore=4；t 反周期；求解 `--atol 5e-10`、独立验收
  `--acceptance-atol 1e-9`（native 递推真残差比自报高约 10%，不能用
  同一个 atol 兼作两用）。
- **生产源**：refer/sush 式 Laplace-eigen——本征规范场 stout 10 步
  ρ=0.12，在 3D 色空间 Laplacian 上求 lowest Ritz，取单时间片 t0、
  spin 0。生成器 `make_eigen_source.py`（本会话脚本，未入库）；L32
  实测 λ=0.071554、Ritz 真残差 8.45e-4（`partial`，报告中注明）。
- **L32 基线（4 rank、c128、eigen 源）**：
  levels=1 **110 次 / 54.61 s / 6.24e-10 PASS**；
  levels=2 E=12 **108 次 / 67.52 s / 5.77e-10 PASS**。
  层次仍只增加墙钟（+24%）。
- **QUDA 对照**：现有 build 必须启用 `GPU_MULTIGRID_DOUBLE`
  （`include/multigrid.h`；上游只在 HOST_DEBUG 下），并关闭
  `QUDA_DIRAC_STAGGERED`/`QUDA_DIRAC_DOMAIN_WALL` 才能编译通过；
  `QUDA_MULTIGRID_NVEC_LIST=6,24,32`（nvec=12 未实例化）。
  QUDA L32 用 `--solver mg --dtype c128 --tol 5e-10 --nvec 6
  --stout-steps 1 --spin-transform V --spin-transform-inverse`。
- **L48 资源（2026-12-07 实测修正）**：该 Slurm batch 的
  `--gres=dcu:4` 是**每节点**计数，2 节点即 8 卡；账户**并发上限
  8 DCU**（4 卡作业在跑时 8 卡作业以 `AssocGrpGRES` PENDING）。
  `--mem-per-cpu` 上限 3500 MB/CPU：2 节点/8 tasks 只有 28 GB
  （14 GB/节点）。2 节点作业中只有 `--cpus-per-task=1` 能稳定拿到
  4 DCU/节点（cpus=2 →1/节点、cpus=3/4 →2/节点）。L48 c128 4 rank
  在 16 GB 显存上于 stout 阶段 OOM（PyTorch 已占 13.7 GB），必须
  8 rank；8 rank 的宿主内存预算 3.5 GB/rank。
- **L32 c128 生产求解器矩阵（4 rank、eigen 源、atol 5e-10）**：
  纯 fine BiCGStab **1340 次 / 38.46 s** 最优；纯 fine FGMRES(10)
  2744 次 / 50.28 s；levels=1 mu35 110 次 / 54.61 s。**BiCGStab 是
  生产外层**（每迭代 28.7 ms，2 次 matvec）。
- **门控（FGMRES-GATE）判定正确**：mu≤25 的 V-cycle 每 cycle 只降
  8–9%，触发后退化为无预条件 FGMRES；`PYQCU_MG_GATE=0` 强制全程
  预条件（mu4）反而 1217 次 / **90.0 s**。门控是对弱 V-cycle 的
  正确保护，不要为“用上 MG”而关闭它。
- **两段式混合精度（QUDA 式，worker `--two-stage`）**：同一进程先
  跑 **c64 V-cycle**（levels=1、mu8–16、atol 1e-6），把解 upcast 作
  c128 BiCGStab 的 x0（`_MG_USE_INIT_GUESS_=1`），c64 runtime 在
  `applyEndQcu` 后释放、再建 c128 Clover。实测（L32 4 rank）：
  c64 mu8 @1e-6 **14.68 s** + c128 修正 **16.75 s**（581 次）=
  **31.43 s**（vs 单段 38.46 s）。端到端 step 77 s vs QUDA 98 s。
  c64 解在 c128 下的 Schur 地板约 **2e-5**：c64 自报 1e-10 仍被
  native “FULL residual gate” 拒绝（全残差 2.4e-5），stage1 只需
  推到该地板，再深无益。
- **8 rank / 2 节点（跨节点 MPI）**：QCU BiCGStab 1354 次 /
  **34.16 s**（4 rank 38.46 s，仅 1.13×）；QUDA 同配置 **60.11 s**
  （4 rank 33.81 s，**负扩展**），8 rank 时 QCU 反超 1.76×。
  生产优先 4 rank/单节点；跨节点只用于显存/容量需要。
- **LIME 读取是生产 setup 的主要开销**：`read_lime_gauge` 逐行
  Python CRC（L48 每 rank 4250 万行）且每 rank 全量读整个文件。
  worker 新增 `--gauge-sha256`：rank 0 校验整文件 SHA256 后广播，
  各 rank 用 `read_lime_gauge_slab` 只读本地 QDP slab（已与 memmap
  逐位对照）。生产提交必须带该参数，否则 L48 setup 会超过 10 分钟。

### 批量生产：MRHS、c64 cache、持久 V-cycle（2026-12-12，L24 AC9R 实测）

- **生产最佳 set（2026-12-12）**：c64 构建的 cache
  `cache_c64_lv2_E20_mg4x4x4x4_tm1_nv3.h5`（1.03 GB，null 70.3 +
  stencil 44.0 = **120.7 s** 构建；c128 版 216 s / 2.06 GB），运行时
  `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`，FGMRES + MR，
  mu_pre 0 / mu_post 6、cmi 8、ctol 1e9、restart 5、atol **5e-10**
  （atol 1e-9 真残差会漂到 0.92–1.26e-9，必须 5e-10）。L24 4 rank
  原 [2,1,2,1] 基线 t=0 **3.82 s / 4.69e-10**、t=6 3.83 s / 6.22e-10；
  **2026-12-12 强扩展性结论：4 rank 改用 t-only `[1,1,1,4]`，
  t=0 中位 2.367 s / 4.98e-10（1.61×）**；A/B 与 c128
  cache 无回归。
- **MRHS（`solve_case.py --num-src N`，P1 生产默认）**：源 HDF5
  `data` 为 `[N,4,3,x,y,z,t]`，一个进程/一份 gauge+Clover+层级解 N 源，
  逐源 `out.srcK.h5`、逐源独立真残差与报告行。L24 4 自旋源
  （t=0 Laplace 本征矢按 spin 拆分）实测 3.93/3.77/3.84/3.84 s
  （合计 15.4 s），真残差 5.0–6.3e-10；对比 4 次独立生产运行
  （~216 s 作业墙钟）约 **2.6×**。注意 `--num-src 1` 不能读
  批格式源文件（shape 校验会报 `fermion must be [spin,color,x,y,z,t]`），
  单源请用单源文件。
- **two-stage（方向 1）**：c64 **MG** 阶段（不是 fine-only）给出 c128
  初值，抛光 28 cycle；L24 单解 3.727 s（-2.6%），多解摊销
  **1.96 s/解**（`--two-stage --two-stage-atol 1e-5`）。stage 每 cycle
  54.6 ms 与 c128 相同，单解收益有限、批量才明显；默认关闭。
- **持久 MG V-cycle ABI**（`applyCloverMultigridPreconditioner
  {Init,Qcu,End}Qcu`，CUDA-only、`pyqcu/test/kupl_qcu.py` 的
  `cuda_only_names` 豁免）：init 用全宇称场基址建层级（b_e/b_o/x_o 按
  `lat_4dim_SC` 偏移），apply 施加**一次** V-cycle 且参数是
  **odd-half Schur 向量**（`lat_4dim_SC` 个复数，与内部
  `apply_mg_prec(Z,V)` 一致），end 析构；注册表按
  `(set_ptrs, set_index)` 键控，必须与 `QcuSession` 同槽使用。
  1-rank L24 smoke：单次 V-cycle 把 Schur 真残差降到 **1.08e-3·‖b‖**、
  84–99 ms，apply 确定性逐位一致；init→apply×2→end 全 0。
- **强扩展性与分维方向（L24x64，2026-12-12）**：1→4 rank 接近平坦；
  **t 方向分维最优**（halo 面 = V/L_axis，t=64 最大且是内存最快轴）：
  4-rank t-only `[1,1,1,4]` solve **2.391 s**（warmup1/repeat3）vs 原
  现役 `[2,1,2,1]` 3.859 s = **1.61×**（同 4 DCU/同 cache）。8 rank
  （2 节点）：3D 网格 `[2,2,2,1]` 的 fine-only/MG/mixed 全部停滞（3D
  角 halo 缺陷）；**t-only `[1,1,1,8]` 可用**（solve 2.534 s / 63 it /
  4.81e-10），但比 4 rank 无增益且资源翻倍。t 分维的 mpio 发布慢已修
  （slab 对齐 `chunks=(1,1,*local)`：4 rank 0.175 s，原 ~2 min）。
  mg-grid 2 对照需 E20/mg2 匹配 cache（现有 E16 与 dof 20 不匹配，
  重建 OOM）。
- **Halo 内核守卫必须用面大小（2026-12-12 实测）**：send/recv 内核按面
  启动 `ceil(face/_BLOCK_SIZE_)` 个块；守卫若用整体积 `lat_xyzt`，当面
  大小不是 128 的整数倍时最后一块的尾部线程会越界写 halo 缓冲/场内存。
  典型中招：8-rank `[2,2,2,1]` 的 t 面 = 12³ = 1728 = 13.5×128（64 个
  尾部线程），表现为 fine-only/MG/mixed 全部停滞而 1D/2D 网格正常；
  所有旧配置面大小可被 128 整除，所以此前从未暴露。修复：守卫用
  `lat_xyzt / params[_LAT_<axis>_]`（x/y/z/t 的 send+recv 共 8 个内核）。
- **块 Krylov 是负结果**：`pyqcu/testing/simple/mpi/block_solver.py`
  的右预条件块 BiCGStab（`--block-solver`）在 L24 生产算子上数值发散
  （递归残差 1.26→0.25→2e2→NaN，rcond 1e-10/1e-12 同），与
  `pyqcu/torch/solver/_block_krylov.py` 记载的块路径宽谱失效一致；
  合成 SPD 对照与参考实现一致（x 差 4e-7），非实现错误。多源生产
  仍走 MRHS；`--block-solver` 仅实验入口。标量 BiCGStab（B=1）虽能
  收敛（49 轮/34.2 s），但每轮 2 matvec+2 V-cycle，远慢于 FGMRES。

## levels=3：何时有收益、代价与已知边界（2026-12-13 实测）

**结论**：levels=3 的收益来自「每 V-cycle 的粗求解变便宜」，不是迭代数
下降。是否划算取决于 **L2 粗层是否有意义**：

| 层级 | L2 粗格 | 迭代 | 墙钟 | 判定 |
|---|---|---|---|---|
| block-4 levels=2（生产） | — | 76 | **6.39 s** | 最快，生产配置 |
| block-2 levels=2 | — | 103 | 23.01 s | 基线 |
| block-2 levels=3 | 4³×4（E8） | 101 | **14.20 s** | 同层级 −38%（正） |
| block-4 levels=3 | 2³×2（E8） | 1955 | 40.66 s | 退化，负 |

- **L2 必须足够大**：2³×2 的 L2 不提供有效校正且触发 FGMRES 预条件门
  （迭代 ×26）；4³×4 才有效。
- **cmi 对三层级无影响**（L2 求解已廉价）；**mu_post 10 使迭代 −25%
  但墙钟 +9%**，不划算。最优仍是 cmi 8 / mu 6。
- **构建代价**：transition-2 的 stencil 曾是 PyTorch 逐点探测（批量后
  `build_stencil_mt(batch=True)`），成本 ∝ 父级粗体积：block-2 的
  4096 个父级粗点需 **2150.9 s**（32768 probes）；block-4 的 512 点
  仅 0.2 s。一次性构建、可缓存复用（ranked cache + `.d` 旁挂目录，
  发布时必须连同目录一起拷贝）。
- **C++ tagged transition builder（2026-12-13 已验收，CUDA 默认）**：
  与 L1 同款 33-run tagged 方案，探针段 **5.72 s**（对 torch 的
  2150.9 s 为 376×）。L32 block-2 的 L2 构建总耗时 **323.3 s**
  （null 逆迭代 213.6 s + 探针 5.72 s + 8.9 GB 父 cache 读入约 104 s），
  对 torch 根的 2364.6 s 为 **7.3×**；**剩余大头是两条路径共用的
  null 构建**，不是 transition 探针。数值验收：L8 c128 A/B
  sit/hnn/hdg ≤1.9e-13；L32 c64 与 torch 根的 levels=3 解**迭代数
  完全一致**（101 it，14.18 s vs 14.16 s）。CUDA 上默认走 C++，
  `PYQCU_MG_TRANSITION_CPP=0` 回退 torch；CPU 永远走 torch。
  构建路径另加中心块条件数门（`gate_sit_condition`），坏 stencil
  不能发布。
- **transition null 容差不可调（2026-12-13，作业 75685813，负结果）**：
  transition-2 的 null 构建占 L2 构建 323.3 s 中的 213.6 s，硬编码
  相对容差 5e-5。新增 `--transition-nv-tol` 后扫 1e-2 / 2e-1：构建
  分别降到 145 s / 105 s，但 levels=3 均 **2000 it 不收敛**
  （残差 3.7e-8 / 4.9e-8）。原因是 transition 基只做**单轮**逆迭代，
  而 L1 builder 是 3 轮子空间迭代 + 轮间块正交化，所以 L1 能用 2e-1。
  **容差不是可调项**；多轮子空间迭代（`--transition-nv-rounds`）
  同轮实测：3×2e-1 质量崩溃（2000 it）、3×1e-2 质量好但更慢
  （373 s）——也不是杠杆。
- **transition 内层求解 C++ 化（2026-12-13，CUDA 默认）**：torch 的
  `give_null_vecs` 每列 ~27 s（每次 matvec 物化 33 个 rolled 张量），
  probe 71.8 s。用 V-cycle 同款融合核
  （`applyMultigridCoarseDslashWideQcu` + `applyMultigridACoarseSolveQcu`，
  零初值 5e-5）复现同一 `v <- v - A^{-1}(A v)`，L32 block-2
  **L2 构建 323 → 39 s**（probe 6.6 s），levels=3 **107 it**
  （参考 101，+6%）；L24 生产形状链（c64 E16 block-2 nv3 L1）构建
  **30 s**、levels=3 **89 it / 5.33e-10 / 4.58 s**。CUDA 默认走该路径，
  `PYQCU_MG_TRANSITION_INNER_CPP=0` 回退 torch（CPU 永远 torch）。
  `setup_validation.inner_solver` 记录 `cuda-fused` / `torch`。
- **host demux 的 GPU 版本（2026-12-13，opt-in
  `PYQCU_MG_DEMUX_GPU=1`，tagged 与 transition 两 launcher）**：每粗点
  一 block（33-target 正规方程 + Cholesky + 逐 (out,in) 求解 +
  multiplicity 分摊），q/tags 直读设备、stencil 直写设备。L24 stencil
  **5.0 → 4.5 s**、L32 in-run ABBA **15.7 → 13.8 s（−12%）**，迭代/
  真残差不变；stencil 值与 host 路径差 ~1e-9（GPU FMA 收缩），默认
  仍是 host demux。两个实现陷阱：shared 里 double2 缓冲必须 16 B
  对齐（3×33 个 int = 396 B，需补到 400 B）；shifted 系数写到
  **center** 而不是 target（写错时 sit 对、hnn/hdg 全错）。
- **subtract 的 shared-staging tile（2026-12-14，L32 实测）**：
  逐 run subtract 每次读 144 个 Clover 复数，528 次调用 ≈ 640 GB。
  批量摊销有两个坑：**调用重排无效**（`source` 是当前 run 的已填充
  奇数场，不是 dslash2 输出——批量后会读到陈旧 src）；**一站点一
  block 的 staging 更慢**（L32 subtract 8.15 s vs 逐 run 3.3 s：同一
  站点的 144 个元素相隔 `sites` 个复数，每次 load 独占一条 cache
  line）。正解是 **block 覆盖连续站点 tile**（staging 沿 site 连续
  → 合并访问），shared `clover[144×tile]+src[examples×12×tile]`，
  tile 按 `(144+group×12)×tile×16 ≤ 40 KB` 自适应（c128/32 runs → 4）。
  L32：subtract **3.27 → 1.64 s**。
- **Clover 6×6 结构门控也适用于 setup 相位（2026-12-14）**：用
  `clover_schur_matrices_block_diagonal(clover_ee_inv, clover_oo,
  set)`（与求解器同一门、同一对缓冲）判定后，onsite inverse 与
  subtract 走 `<T,true>` 模板：每行只读/只算自己 6 列（跳过的块
  元素严格为 0，跳过不改变结果）。L32：inverse **2.73 → 1.33 s**、
  subtract 1.64 → 1.47 s；`PYQCU_MG_STENCIL_PROF=1` 打印
  `clover6=0/1`。任意 dense/外部 Clover 自动回退 12×12。
- **L32 setup 的 run-to-run 非确定性（2026-12-14 校准）**：同一库、
  同一输入重复两次得到 **127 it / 5.87e-10** 与 **129 it /
  5.98e-10**，两份解向量相对差 8.2e-10（= atol 量级）。因此
  ±2 迭代、残差 ±3% 的变化**不能**作为「stencil 被改坏」的证据；
  判据是量级（结构性错误会给 O(1) 解差或迭代爆炸）。
- **contraction 的寄存器溢出（2026-12-14）**：`sums[33]`（c128 =
  66 double/线程）必然溢出 local memory。run 分块（kRunChunk=16）
  后 **2.32 → 2.07 s**；逐 run 的 site 求和与 comp 归约顺序不变 →
  逐位一致。launcher 的 shared 请求按编译期 chunk 布局（最后一块
  更短也按全布局），不能按实际 chunk 缩——kernel 的 `v_shared`
  偏移是编译期常量。**之后两次尝试均中性**（写回并行化 + chunk16：
  2.108；null staging 去掉 10 次整数除法的 `quda_setup_null_index`
  → `(o*e+comp)*sites + local_site`：2.127；c128 tile 8→4：
  2.126，逐毫秒相同）。这些实验一起说明相位是 **staging 数据流
  的带宽/延迟受限（~62 GB/s，130 GB 左右）**，对 chunk、写回
  并行、整数索引、tile/占用都不敏感。再往下只能改数据流
  （按 coarse 块常驻 null、减少每 chunk 重复 staging）。
  **陷阱**：`kTile = (sizeof(T) <= 8) ? 8 : 4` 里 `sizeof(double)`
  也是 8，c128 从未走 4 分支——predicate 必须用
  `sizeof(LatticeComplex<T>)`（该缺陷曾让"改 tile"产生逐字节
  相同的二进制）。注意 `quda_setup_null_index` 的恒等式：
  blocked 元组 [E][e][Xc][bx][Yc][by][Zc][bz][Tc][bt] 的
  C-order 展平就是细格点 plain 索引——可直接换用，代价为零。
- **融合内层 vs torch 根的 stencil 不可直接比（2026-12-14）**：
  「L32 stencil A/B 6.95e-6」只属于 **torch 内层**构建（其 `lonv`
  sha 与 torch 根相同）。融合 C++ 内层（当前默认）的基不同
  （`lonv` sha 709b57ac vs 56c1241b），stencil 与 torch 根差
  1.5e-1 量级**不是缺陷**；融合根以 galerkin 自检（4.55e-6）和
  levels=3 迭代数（107 vs 101，均 PASS）验收。比对参考根前
  先用 `logical_dataset_sha256` 核对 on-disk 数据与 manifest
  是否一致（torch 根 78a5f6e5 等逐项一致）。
- **链路要求**：transition 根的 identity 必须继承父级
  `boundary_phase`/`t_boundary`、用**粗层 dtype**（`PYQCU_MG_COARSE_C64=1`
  时为 c64），且 `legacy_mg_cache_shapes` 的 `fine_dof` 是 `dof[0]`
  （E_parent），不是硬编码 12；ranked root 没有 `lonv_l`，
  `load_coarse_assets(with_left=True)` 必须容忍 `KeyError`。
- **粗层 t 维**：L2 的全局 t 必须 ≥ rank 数（t 分割），否则
  `local coarse extents must be positive` 报 0；block-4 的 2³×2 只能
  ≤2 rank。
