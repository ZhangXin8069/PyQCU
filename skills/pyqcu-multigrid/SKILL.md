---
name: pyqcu-multigrid
description: 当任务涉及 multigrid 的 setup、cache 生成与复用、三后端（CUDA/KUPL/torch）之间的一致性要求、MG 加速效果评估，或要判断 MG 的瓶颈在 setup 还是 solve 时使用。
---
# MultiGrid：setup 与 cache 的硬性要求

### 根 `pyqcu.mrhs` 原生 Legacy-MG（2026-12-20 补齐）

- `backend="cuda"|"kupl"` 的 `levels>=2` 现在由随包 `pyqcu/_native_mg_assets.py`
  构建真实层级：`applyMultigridBuildNullVectorsQcu` +
  `applyMultigridBuildStencilLocalQcu`，再用 `applyCloverMultigridQcu` 求解；
  不再依赖 checkout-only `pyqcu.testing` 构建器。
- CUDA 支持 2–4 层；多 rank（`prod(grid)>1`）先分布式构造 null vectors，再以
  全局 tagged Galerkin patch（`PYQCU_MG_QUDA_SETUP=1`，`batch_size=1` 控制 16GB
  显存）构建 stencil 并切出各 rank 本地 coarse slab；L8/4-rank c128 小格相对
  levels=1 高精度参考 `3.69e-7` PASS。KUPL 支持单 rank 2 层；KUPL 多 rank
  原生 MG 仍 fail-closed（需走 testing 的分布式 patch builder）。
- `restart>0`、`dof[0]=12`；`mixed_precision=True` 不适用于原生 MG；`outer`
  映射到 `_MG_USE_OUTER_MODE_`（默认 FGMRES+MR+post20，`mu_pre=0` 编码为 -1）。
- `pyqcu.mrhs.give` 以显式 `solver="bicgstab"`（`levels=1`）与
  `solver="multigrid"`（`levels>=2`）分开 BiCGStab 与多重网格输入；省略 `solver`
  时保留旧 `levels` 兼容映射。
- 参考 runs 的 QCU/QUDA 实例统一真实 MG：QCU 用 `mg_best` 参数
  (`levels=2`, `dof 12 20`, `mg_grid 4 4 4 4`, FGMRES+MR mu0/20, restart5,
  coarse-max-iter8, coarse-tol-factor1e9, nv-iters3)；QUDA 用
  `--multigrid reference --mg-block 2 2 2 2 --nvec 6` + `QUDA_ENABLE_TUNING=1` +
  `pyquda.init(enable_tuning=True)` + 持久 tunecache + warmup，不再使用 no-MG/固定
  旧 geo-block 配置。

> **Strict-MultiGrid 事实弃用（2026-12-09）**：接口保留、仅作对照/参考；调用会发出 `StrictMultigridDeprecationWarning`。除非用户强制要求动 Strict-MG，后续批次不得更新或优化它；生产使用 Legacy-MultiGrid。

> **⚠ 2026-12-17 / PM 两次严重实测错误警示（MG 配置）**：不得把 raw-point 调的 **small-E 固定配置**（`mg_fgmres_mr_p2m12_E{1,2}_cmi1_grid4444`）当作“最佳 Legacy-MG”；它是假 MG，已从 runner/矩阵/汇总/工作簿/文档彻底删除，不得再测/展示。对齐 Kunshan stab74 的 best MG 是 **`mg_best`**：`--dof 12 20`（E20）、`--mg-grid 4 4 4 4`、`--nv-iters 3`、FGMRES+MR、`--mu-pre 0 --mu-post 20`、`--coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5`、in-run + `--tune-solver`（逐格 tune，保留 11 候选）；c128 加 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`。**第二次纠正（2026-12-17 PM）**：`--max-iter 1000` 太低，aligned 重测必须 `max_iter=5000`，solver target c64 5e-7/c128 5e-9、严格 gate 1e-6/1e-8；不得只写 `qcu-mg best`，每 cell 必须展开 `outer/mu/dof(E)/mg_grid/nv_iters/cmi/ctol/restart/batch/coarse_c64/fine64/tune winner`；汇总必须含独立 `true_final_residual` 与 `final_iterations`（另附 median/per-solve），不能只有耗时/门状态。旧 02f6a27b aligned 仅历史保留；证据为 `logs/v202612172050.txt`（第三次纠正/v3）与 aligned 工作簿 v3（v2 历史见 `logs/v202612170959.txt`）。另：`--tune-solver` 日志含 tuning 候选迭代行，worker 自 2026-12-17 起按 winner outer 与最后 warmup+repeat 主求解解析 `iterations`（旧报告 594/570 等为误报），runner 每 arm 必须设置独立 `QCU_LOG_DIR` 防止共享日志污染。

> **⚠ 2026-12-17 晚第三次严重错误（in-run MG 层级损坏，必须读）**：v2 `qcu_mg_best_*` in-run 行被静默别名 bug 污染：CUDA null builder 只构建 A_ee^{-1}/A_oo，`clover_odd_inv` 别名 `clover_even_inv`；`92b889cb` 默认 symmetric BiCGStab 把它当 A_oo^{-1} → 垃圾粗空间 → FGMRES-GATE 关闭预条件（factor ~0.90），mu8/10 1600–1900 it/8–9 s，tuner 被迫选 mu35（L24 stout_laplace c128 4.28 s）；同库显式历史 cache 仅 51 it/1.943 s。v2 MG 数据作废；修复=`multigrid.cu` 强制 null 内层 `SYMMETRIC=0/EVEN=0` + `lattice_clover_bistabcg.h` alias fail-closed；v3 重测。**发布前强制自检**：`preconditioner_gate_events==0`、`gate_disabled=False`、native log 无 `FGMRES-GATE: preconditioner disabled`；若 `mu_post>=20` 胜出或 mu8/10 数千迭代，必须与显式 cache 同配置 A/B 核对（应 ~51–60 it/~2 s）后才可发布。证据 `logs/v202612172050.txt`、`aligned-results-v3`。**2026-12-18 默认值**：`mg_best` 已设为 qcu-mg 驱动（`mpi/solve_case.py --backend cuda`、`mpi/qcu_multigrid.py`、`simple/qcu_multigrid.py`、`refer/huzc/qcu_mg.py`）的默认配置：E20/grid4444/nv3/FGMRES+MR/mu-pre 0/mu-post 20/coarse-max-iter 8/coarse-tol 1e9/restart 5/in-run/`max-iter 5000`，solver target 5e-7(c64)/5e-9(c128) 与 gate 1e-6/1e-8 分离，c128 自动 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`，MPI 入口与 `refer/huzc/qcu_mg.py` 默认 `--tune-solver`（`--no-tune-solver` 关闭）；kupl/torch 默认不变；显式传参仍可复现任意历史配置。**2026-12-20 更正：tune 默认关闭**（`PYQCU_TUNE` 未设置/0 即关闭，`solve_case --tune-solver` 默认改为关，需显式开启）。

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

### 深层 transition：仍由 `mg_transition` 驱动，但 CUDA 已走 C++ tagged builder

`applyMultigridBuildNullVectorsQcu` / `applyMultigridBuildStencilLocalQcu` 只接受
父层的 gauge + Clover 对（父层细格点尺寸等于 `LatticeSet` 几何），不能把 33-tensor
Galerkin 父 stencil 当 gauge 喂进去。因此 transition 1 与 transition ≥2 的入口不同：

- `--levels 2`（只有 transition 1）→ **必须**走同端 `applyMultigridBuildNullVectorsQcu`
  + `applyMultigridBuildStencilLocalQcu`（或 tagged `PYQCU_MG_QUDA_SETUP`）C++ builder。
- `--levels ≥3` 的更高层 → 由 `pyqcu.testing.simple.mg_transition` 管线构建并发布，
  这是**唯一**的合法跨端 builder 入口，自带两道发布前闸门（Galerkin `≤2e-5`、
  `lonv` Gram `≤1e-4`，失败不写 cache）。**2026-12-13 起**其 CUDA 路径默认：33-tensor
  stencil 走 C++ tagged 33-run builder `applyMultigridBuildTransitionStencilQcu`
  （`PYQCU_MG_TRANSITION_CPP=1`；`=0`/CPU 回退 Torch `build_stencil_mt`），内层
  null-vector 求解走 CUDA fused coarse solve `applyMultigridACoarseSolveQcu`
  （`PYQCU_MG_TRANSITION_INNER_CPP=1`；`=0`/CPU 回退 Torch `give_null_vecs`）。
  null-vector 仍按 `inverse-iteration/2`（identity `nv_iters=1`，与 transition 1
  的 `block-subspace/1` 不同，勿混用）。证据：`docs/mg_transition_builder_20261213.md`
  （L8 c128 stencil A/B ≤1.9e-13、L24 c128 Galerkin 2.8e-10、L32 c64 levels=3 迭代/墙钟一致）。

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

边界：`--levels ≥3` 的 transition 2+ 已由 `mg_transition` 调用 C++ tagged transition
builder（`applyMultigridBuildTransitionStencilQcu`，见上节与
`docs/mg_transition_builder_20261213.md`）；相位在父层 33-tensor stencil 里隐式携带。
`_build_native_schur_levels_deep` 的 transition-1 路径保持同一 C++ gauge builder；
更高层仍须逐层通过 `mg_transition` 的两道闸门（Galerkin/Gram）并保留 identity，
不要把未走该管线的任意深层配置宣称为已验证。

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
  该 2026-12-06 实测建议显式传 `--coarse-max-iter 5`（或 6）；**当前 `mg_best`
  默认是 `--coarse-max-iter 8 --coarse-tol-factor 1e9`**（2026-12-18 起为
  qcu-mg 驱动默认，见顶部）。更紧的粗层 tol（1e-4 / 1e-6）分别 6.2 s / 48.6 s，
  不要用。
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

### 2026-12-07 生产性能消融（L24×64 2 rank，c64、t=−1、atol 1e-6；历史记录）

- **当时推荐（2026-12-07 06:25 定稿；当前默认已改为顶部 `mg_best` 2026-12-18，
  含 E20、grid4444、nv3、coarse-max-iter 8/coarse-tol 1e9、c128 coarse-c64+fine64）**：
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
- **混合精度路径缺口（2026-12-12 后已修）**：`apply_mg_prec_mixed` 过去没有
  post-smoothing，FGMRES-GATE 因此拒绝粗修正；现已补齐 `mu_post` MR 后平滑，并在
  fine64 开启时走 c64 fine mirror（`fine64_post_smooth`）。均匀精度不受影响。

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

- AC9R raw point MG 对照与 FGMRES 参数扫描（2026-12-16，**旧 small-E 是假 MG（已彻底剔除，不得再测/展示）；QUDA 为 tune-off 历史**；对齐 `mg_best` + 满血 tuned QUDA 主数据见 `logs/v202612172050.txt`、aligned 工作簿 v3 与 benchmark §6.10.1；v2 MG 行因别名 bug 作废）：`mu_pre=2/mu_post=12`+`coarse-max-iter 1`+cmi1 与 halo staging 重叠；**2026-12-17 小 E 优化（配置记录，非对齐 mg_best）**（无代码改动，仅 `--dof 12 E`）：L24 c64 **E2 3 it/0.09769 s**（比 QUDA 0.13222 快 1.35×）、c128 **E1 4 it/0.18589 s**（比 0.20665 快 1.11×）；L32 c64 **E1 3 it/0.17880 s**（比 0.25550 快 1.43×）、c128 **E1 4 it/0.40491 s**（与 QUDA 0.40577 持平）；setup 降 55–90%。L48 需大 E（E≤10 迭代翻倍）：c128 维持 E12 1.79144 s（QUDA 快 1.18×）、c64 E12 0.78127 s（1.12×）/bicgstab cmi1 0.67580 s（1.29×）。边界：L32 c64 E4 rc=134 FAIL，生产用 E1。详见 `logs/v202612170057.txt` 与 [`references/history-sections-2026.md`](references/history-sections-2026.md)。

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
  启动 `ceil(face/blockDim.x)` 个块（运行时 block-size 见 `PYQCU_CUDA_BLOCK_SIZE`）；守卫若用整体积 `lat_xyzt`，当面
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


## 2026-12-16 后续负结果与内存池（AC9R）

- 在 `LatticeCloverMultigrid::init` 绑定 36-complex compact Clover 实测仅
  −2%~+0.3%（L24/L32/L48 c64/c128，噪声级），c64 真残差漂移 13%、L48
  +764 MB，已回退，不要重复。
- 真残差提前核验（含预触发因子 4/16/64）不降 BiCGStab 迭代（L24 23 / L32 22
  不变），只增开销。
- Legacy-MG 每次 `applyCloverMultigridQcu` 的 init/end 实测 1.5–4.1 ms
  （solve 88–664 ms 的 0.6–4.1%）；持久 MG workspace/显存池上限约 4%，优先
  对象/缓冲复用并改善 L48 c128 内存稳定；显存池探针实测 ReleaseThreshold=8GiB
  仅省 0.32 ms/cycle（<0.5%）；详见 `logs/v202612162330.txt`。

## 详细历史记录（拆分）

长篇逐项历史与验证记录见 [`references/history-sections-2026.md`](references/history-sections-2026.md)。

## 2026-12-21 原生 mrhs MG 证据、mixed flags、tune 与诚实边界

- **per-source 证据（已修）**：`_NativeMrhsMultigridAdapter` 每次 solve 在计时后
  优先使用 native log full residual gate；日志缺 full residual 时才调用独立
  `applyCloverDiracQcu` 计算 `||b-Ax||/||b||`，并用
  `$QCU_LOG_DIR/clover_multigrid.log` 增量解析 `Total FGMRES iters` /
  `Mixed-precision BiCGStab: N fine iterations` / `Final res/full relative` /
  `n_vcycles` / `FGMRES-GATE`，通过 MPI bcast(root=0) 同步所有 rank；
  `last_report.sources[*]` 必含 `iterations`、`relative_residual`
  （优先 native log full residual gate，
  `residual_source=native_full_residual_gate`；仅日志缺 full residual 时回退
  `applyCloverDiracQcu`，`residual_source=independent_applyCloverDiracQcu`）、
  `native_full_relative_residual`、`preconditioner_gate_events`。独立残差计算
  放在 solve 计时之外；`tune_solver` 候选缺证据或 gate 触发即 error fail-closed。
- **mixed coarse-c64 / fine64**：`PYQCU_MG_COARSE_C64=1` 时 `_mrhs._init_native`
  用独立 c64 `QcuRuntime` 构建本地 c64 Clover/null vectors，释放 asset Clover 后
  调用分布式 patch builder（c64 gauge patch/clover/stencil），主 runtime 保持
  c128 fine，level descriptor 写 `_MG_LEVEL1_DATA_TYPE_=c64`；`PYQCU_MG_FINE64=1`
  由 C++ 建 c64 fine mirror。L48 16 GB DCU 用 coarse-c64 only + `--cpu-gauge`
  + `cpus-per-task=4`（host patch ~3.5 GB/rank）；`_distributed_legacy.py` 在
  ortho 后释放 `lonv_patch_t`、stencil 前释放 patch Clover/gauge。
- **`m.tune_solver(source)`**：与 worker `--tune-solver` 相同 11 候选
  （前 `fgmres-mu20`；含 mu8/mu10/pre4/bicgstab），真实 solve 计时经 MPI MAX
  统一排名、rank0 写 `TuneCache` JSON/profile/record CSV，winner 应用到 runtime。
  `--tune-force` 强扫但仍保存（pop 后 search use_cache=True）。
- **mrhs_batch 历史分组路径（单 RHS；CUDA c128 两层混合层级的新融合入口见本节末尾）**：原生 ABI
  求解 kernel 单 RHS；`mrhs_batch>1` 打开一个组内持久 `QcuSession`，CUDA
  另用 `applyCloverMultigridPreconditionerInitQcu` 建一次持久
  `LatticeCloverMultigrid` 并通过新增 CUDA-only `applyCloverMultigridGroupSolveQcu`
  逐源复用层级/fine64 mirror/coarse workspace（组结束
  `applyCloverMultigridPreconditionerEndQcu`），`mrhs_batch=1` 每源独立
  transaction/完整 MG init/end。微格作业 76247971：batch=1 vs 2 解逐位一致（BATCH_DIFF=0），
  墙钟 0.8187→0.6643 s；`last_report` 记录 `native_multi_rhs_kernel=False`、
  `batch_kernel_granularity="per_source_single_rhs"`。历史 shared-setup 2× 数据
  只是 setup 摊销 vs 每源重建，不得写成批量内核加速。2026-12-21 L24 2-DCU
  4 时间片 48-src 实测：76252789 batch=12 solve 合计 140.478 s
  （fgmres-mu8，36–42 it，residual 3.61e-9–5.47e-9），76253022 batch=1
  solve 合计 150.289 s（cached fgmres-mu8，36–42 it，3.55e-9–5.57e-9），
  两输出 `rel_l2=2.96e-9`；batch=12 仅省约 6.5% 的对象/session 生命周期开销。
- **参考脚本显存生命周期（防止把脚本 OOM 误判为内核泄漏）**：4 时间片参考
  脚本须复用 rank-local `fields_in/out`、tune 复用同一字段，每片
  `del local_prop`/`del prop` + `torch.cuda.empty_cache()`（QCU/QUDA 均适用）；
  否则 PyTorch caching allocator 保留块与 C++ `cudaMallocAsync` 争用会在
  tsrc=1 的 FGMRES V/Z 分配处报 OOM（76252003/76252262 根因；不是
  `applyCloverDiracQcu` 泄漏，勿补 `_op.end()`）。详细配置见
  `skills/pyqcu-env-ac9r/SKILL.md`。
- 微格验证（4 DCU，8³×16 grid 2 2 1 1）：mixed MG 两源 FGMRES per-source
  iterations=2、独立残差 2.089e-7/2.443e-7、gate_events=0；tune 选 bicgstab
  时 iterations=6、独立残差 2.740e-7/2.666e-7；tune cache 写出。
- **2026-12-21 mixed fine64 跨 stream 竞态修复**：`fine64_pre_smooth`/
  `fine64_post_smooth` 在 `set_ptr->stream` 上做 memset/cast 后又在
  `fine64_set->stream` 上调用 `fine64_mr_inplace`，两 stream 无同步；
  `fine64_mr_inplace` 还对 `r == fine64_r` 做自拷贝。时序不利时预条件器读/写
  零向量，外层 FGMRES 误判 `iters=1 / Final res 0 / full relative inf` 并输出
  NaN。现已先 `cudaStreamSynchronize(set_ptr->stream)`，全部工作留在
  `fine64_set->stream` 并在返回前同步，去掉自拷贝；重建库 sha256
  `960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`。
  L32 4-DCU 修复后验证作业 76255954（t-list 0/16）：solve 61.299/60.834 s，
  39–44/39–42 it，native residual 3.61e-9–5.52e-9 / 4.13e-9–5.36e-9，RC=0；
  旧 L32 作业 76254197 数据作废。
- **融合多右端内核实现（2026-12-21 05:xx 起）**：融合入口实现/验证：CUDA-only `applyCloverMultigridMultiRhsQcu`（`mrhs_multigrid.cu` + `lattice_clover_mrhs_kernels.h`/`lattice_clover_mrhs_kernels_ext.h`，库 sha256 `b24c302443e8ca8fd035db78576f43585bd85776a13ad8c67e34172386aa477b`）。`pyqcu.mrhs` 在 CUDA c128、levels=2、`PYQCU_MG_COARSE_C64=1`、`mrhs_batch>1` 时路由到该入口（默认 `PYQCU_MRHS_TILE=4`，可用 `PYQCU_MRHS_FUSED=0` 关闭）；内核按 tile 内全部 RHS 融合 Wilson hopping（单 rank 全核 + 多 rank inside batch 核/逐 RHS halo 收发）、Clover apply/subtract、fine64/typed MR 平滑、restrict/prolong、FGMRES Arnoldi/向量/点积（每个 Gram/点积一次跨 tile MPI_Allreduce）。小格 2-rank 正确性作业 76257421（grid 1112，lat 8x8x8x32，batch=4，coarse-c64+fine64）：`native_multi_rhs_kernel=True`、`batch_kernel_granularity="fused_multi_rhs_kernel"`、iters=3、full residual 2.51–2.71e-10（基线 2.64–3.11e-10）、解 rel_l2 9.8e-11–1.8e-10 PASS，墙钟 0.398 vs 0.826 s（仅小格 smoke，不作大格/生产加速结论）。**诚实边界**：粗层 BiCGStab 的向量更新与点积/归约已按 tile 批量融合，逐列粗 dslash/halo 仍走既有已验证路径（breakdown/非 8 迭代配置回退逐 RHS `mixed_solve_typed`），报告记 `native_multi_rhs_scope="fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_vector_dots_batched_dslash_halo_per_column"`；不支持配置/KUPL 仍走单 RHS 持久组路径且 `native_multi_rhs_kernel=False`。单 rank 作业 76257442 在进入求解前因既有 `_mrhs` coarse-c64 资产构建器要求 MPI size>1 而失败（非融合内核失败），单 rank 融合路径尚未由该 smoke 覆盖。
- **L24 融合生产对照（2026-12-21 v9，作业 76258312）**： **L24 2-DCU 融合实测（2026-12-21，作业 76258312，1 node/2 tasks/2 CPU/2 DCU，grid 1112，mg 4444，c128+coarse-c64+fine64，in-run 无 MG cache，4 时间片 48 src，tune cache `fgmres-mu8`）：** main `pyqcu.mrhs` fused batch=12 solve slices **32.708 / 34.152 / 32.993 / 33.295 s**，合计 **133.148 s**（36–42 it，native full residual 3.60e-9–5.57e-9，均 <=1e-8）；同配置融合前分组基线作业 76252789 solve 合计 140.478 s （34.236/35.655/35.573/35.013 s），本融合实测 solve 时间少 7.330 s（约 **5.2%**，133.148/140.478 = 1.055×）；作业 COMPLETED Elapsed 00:04:12，输出目录 `data/refer_runs/huzc/L24/qcu_fused_b12_v9`，日志 `refer/huzc/runs/huzc_L24_qcu_2dcu_fused_b12_v9.log` 记录 `native_multi_rhs_kernel=True`、`batch_kernel_granularity=fused_multi_rhs_kernel`、`native_rhs_tile=4`。中间优化前融合作业 76258177 （v8）solve 合计 148.598 s，已由 v9 的批量粗层/设备端 MR/紧凑 halo/restrict-prolong 优化取代；融合前旧 batch=1 基线 76253022 solve 合计 150.289 s，同库 batch=1 对照作业 76258404 的 solve 四片 36.520/37.596/37.135/36.053 s（合计 147.304 s，single_source_fallback/native_multi_rhs_kernel=False，Elapsed 4:31）；fused batch=12 vs batch=1 solve 加速 147.304/133.148=1.106×（+10.6%），整段 driver 255.504→241.639 s 约 1.057×（init 95 s 未摊销）。
