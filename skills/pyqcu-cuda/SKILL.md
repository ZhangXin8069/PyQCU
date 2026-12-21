---
name: pyqcu-cuda
description: 当任务涉及 pyqcu.cuda、libqcu.so Cython 桥、CUDA/DCU 构建选择、params/argv/set_ptrs ABI 或 GPU 显存生命周期时使用。
---
# pyqcu.cuda

> **Strict-MultiGrid 事实弃用（2026-12-09）**：接口保留、仅作对照/参考；调用会发出 `StrictMultigridDeprecationWarning`。除非用户强制要求动 Strict-MG，后续批次不得更新或优化它；生产使用 Legacy-MultiGrid。

> **qcu-mg outer 的 `ca-gcr` / `bicgstab*` / `cg` 事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。生产 outer 用 FGMRES。

Cython bridge package for the C++ CUDA backend (`libqcu.so`).

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Makes `pyqcu.cuda` a proper Python package (added 2026-07-28 R3; was missing, causing `pip install` failures) |
| `qcu/qcu.pyx` | Cython extension source — wraps C functions from `pyqcu.h` as `applyInitQcu`, `applyWilsonDslashQcu`, etc. |
| `qcu/qcu_api.pxd` | Cython declarations — aliases C symbols, marks calls `nogil`, and must match `pyqcu.h` |
| `qcu/qcu.pyi` | Type stub (covering all 49 entries) — full type annotations, docstrings, and default values for IDE support。注意 `pyqcu/cuda/qcu.pyi` 是指向 `qcu/qcu.pyi` 的符号链接，不是第二份拷贝 |
| `define.py` | Parameter constants (`_LAT_X_`, `_SET_PLAN_`, etc.) and dtype conversion helpers (`dtype()`, `epytd()`) |
| `_runtime.py` | `QcuRuntime` — lifecycle-safe flat-ABI wrapper with private control arrays, free-slot selection, `mass`/`csw` configuration, and `operation()` contexts for getters |
| `linear_operator.py` | `CudaLinearOperator` — compact Wilson/Clover Schur apply and native whole-solve adapter |
| `krylov.py` | `CudaBiCGStabDriver` / `CudaCGDriver` — one native C++ solve per request |
| `_schur_op.py` | `CudaSchurOp` — C++ Schur odd-site operator wrapper (per-instance independent params/set_ptrs, thread-safe slot allocator; matvec uses preallocated buffer + device sync + clone to avoid deep pool/stream races) |
| `_multi_gpu.py` | **TEST-ONLY, explicit opt-in**: `MultiGpuMultigrid` — single-process multi-thread multi-GPU Legacy MG driver (one-thread-one-GPU; consistency + independent-problem modes; single-MPI-rank constraint); not the production topology and not a single-solve domain decomposition |
| `_strict_multigrid.py` | `StrictMultigrid` — fine odd-Clover Schur + persistent strict coarse V-cycle + C++ fused right-FGMRES；通过 `pyqcu.cuda.multigrid` 导出 |
| `_strict_cache.py` | strict runtime cache schema v2；逐 tensor 流式摘要、完整验签后再传入 device |
| `_strict_mpi.py` | strict MPI rank 对称 preflight 与能力门禁；当前声明 setup/full/compact/R-P halo、全局归约和分布式 fused FGMRES 均可用 |
| `_logs.py` | C++ 后端收敛日志诊断 API：`parse_mg_log(path)` → (残差列表, `PROF_SECTIONS` ms 字典, 总迭代数)；`parse_convergence_histories(path, offset)` → (histories, 新偏移) 增量收集逐次求解的 `CONVERGENCE_HISTORY`。2026-10-22 审计基线下仓内没有代码或测试导入该模块；补定向解析测试前，不应把“模块存在”写成已验证的规范入口。默认路径 `<repo>/logs/clover_multigrid.log` |

## CUDA Production Topology

All new production CUDA programs follow one invariant:

```text
one Python process = one MPI rank = one GPU/DCU/GPGPU
```

Cross-device parallelism is implemented with MPI ranks and 4D lattice domain
decomposition. Do not create multiple production device workers inside one
Python process. `MultiGpuMultigrid` is a test-only exception: importing
`pyqcu`, `pyqcu.cuda`, or `pyqcu.solver` does not construct or start it; only an
explicit import and construction enable the path. Use it only for consistency,
throughput, or diagnostic tests, never as the default driver for a new CUDA
program.

Each production process owns one rank-local `LatticeSet`/solver context.
`CUDA_VISIBLE_DEVICES` and device selection must be fixed before importing or
initializing PyTorch, the Cython bridge, or native QCU. MPI rank count should
match participating devices; oversubscribed ranks are correctness smoke only,
not an acceleration path.

Multi-rank benchmark entry points accept only positive powers of two and must
reject other counts before MPI/solver startup. Two P100 ranks require a Python
environment compatible with `sm_60` and a native library set covering
`sm_60`/`sm_70`; V100+P100 mixed-device timing is not a valid
same-architecture result.

The normative project document is
[`docs/cuda_execution_topology.md`](../../docs/cuda_execution_topology.md).
The cross-document extraction index is
[`pyqcu-docs/references/extracted-guidance.md`](../pyqcu-docs/references/extracted-guidance.md#3-cuda-生产执行拓扑).
The 2026-10-23 multi-rank and MultiGrid benchmark constraints are in
[`pyqcu-benchmark/references/qcu-multigrid-20261023.md`](../pyqcu-benchmark/references/qcu-multigrid-20261023.md).

DCU/DTK builds use the same Cython and native ABI but a separate build profile:
`PYQCU_BUILD_BACKEND=dcu` with `install.sh dcu` selects
`cpp/cuda/qcu/make-dcu.sh` and `CMakeLists-dcu.txt`. The Python runtime still
uses ROCm PyTorch's CUDA-compatible API (`backend="cuda"`, `device="cuda:N"`).
`cpp/dtk` and `pyqcu/dtk` are placeholders. See
[`docs/dcu_build_backend.md`](../../docs/dcu_build_backend.md).

`source ./env.sh` exports the current checkout as `PYQCU_ROOT` and defaults
`PYQCU_CUDA_LIB`, `PYQCU_DCU_LIB`, and `PYQCU_KUPL_LIB` to their canonical library
paths. DCU builds write `${QCU_DCU_BUILD_DIR}/libqcu.so` and copy it to
`cpp/cuda/qcu/libqcu.so` for the Cython bridge. Explicit caller values take precedence.

### DCU build on AC9R: CMake is a dead end, use direct nvcc

On the AC9R cluster (DTK 25.04.2, Hygon DCU) `make-dcu.sh` cannot work: CMake 4.5
identifies DTK's `dcc` front end as Clang and then looks for a *toolkit* nvcc, but
`$CUDA_PATH/bin/nvcc` **is** `dcc` — a circular probe that never configures. The
CUDA sources themselves compile fine; a diagnostic job that fed CMake's own
`flags.make`/`link.txt` command lines straight to `nvcc` returned `rc=0` for every
translation unit.

Build with `data/tmp/slurm/build-nvcc-direct.sbatch` instead. It snapshots the
source tree, compiles `cpp/cuda/qcu/src/*.cu` with `xargs -P 8`, links
`data/build/cuda-qcu-dcu/libqcu.so` (45 exported `apply*` symbols; 49 total `*Qcu` entries), and builds the
Cython bridge with `cython` + `g++` (bypassing `setup.py`, whose failure on that
host is a `pyproject.toml` `project.license` metadata incompatibility unrelated
to the backend). Verify with `data/tmp/slurm/verify-nvcc.sbatch`.

Three runtime traps that look like build failures but are not — MPI ABI split
(conda OpenMPI 5.0.11 vs hpcx 4.1), UCX's CUDA transport aborting against DTK's
`libcuda.so.1` ROCm shim, and conda OpenMPI loading hpcx's 4.1 mca plugins — plus
the exact fixes and the required `PYTHONPATH`, are documented in
[`pyqcu-env-ac9r/SKILL.md`](../pyqcu-env-ac9r/references/history-sections-2026.md#直接-nvcc-构建-dcu-后端绕过-cmake2026-12-03-实测全绿).
2026-12-15: repository `env.sh` now exports `OMPI_MCA_pml=ob1` and
`OMPI_MCA_btl=self,sm,tcp` after stripping HPC-X vars; without that pair the
bare conda default makes 4-rank CUDA MG L32 FGMRES stop at 1 iteration with NaN
(`logs/v202612151817.txt`; fixed single-node L32 PASS 128 it / 5.435e-10, and
2-node Allreduce probe PASS). Keep those exports when editing job templates or
`env.sh`.

## Public API

跨 CUDA/KUPL/Torch 的公共 PyQCU 接口规范以
[`pyqcu-api/SKILL.md`](../pyqcu-api/SKILL.md#三后端统一接口强制规范) 为唯一权威源。
`CudaLinearOperator`、`CudaBiCGStabDriver`、CUDA `Multigrid` 等属于后端适配层；
用户可见的高层求解、MG 与 cache 调用必须使用 `pyqcu.solver` 的统一选择器。新增 CUDA
入口时保持公共参数名、`SolveResult`/`MultigridCacheLoadResult` 返回类型和生命周期一致，
不支持的组合通过 `BackendCapabilities` 或构造期错误 fail-closed。

已有 CUDA 库、Strict runtime cache 或 Legacy 33-tensor cache 在 SHA256、gauge、几何、
精度和算法身份一致时直接复用，不重复 setup。缓存命中仍需完整验签；只有 miss、损坏或
身份变化时重建。恢复增量构建时优先沿用现有 build tree，不清理可复用对象。

```python
from pyqcu.cuda import qcu      # Cython bridge to libqcu.so
from pyqcu.cuda import define   # Parameter constants, dtype helpers, pre-built params/argv/set_ptrs tensors
from pyqcu.cuda import QcuRuntime  # lifecycle-safe flat-ABI calls
```

## Cython Extension — C Functions Exposed

| Function | Purpose | Plan |
|----------|---------|------|
| `applyInitQcu` / `applyEndQcu` | Allocate / free scratch buffers | — |
| `testWilsonDslashQcu` / `testCloverDslashQcu` | Kernel self-test entries | — |
| `applyWilsonDslashQcu` | Wilson dslash | 0 |
| `applyCloverDslashQcu` | Clover dslash | 2 |
| `applyCloverDiracQcu` | Clover Dirac full-operator entry (CUDA-only) | 2 |
| `applyWilsonBistabCgQcu` / `applyWilsonBistabCgDslashQcu` | Wilson BiStabCG solver + its dslash | 1 |
| `applyWilsonCgQcu` / `applyWilsonCgDslashQcu` | Wilson CG solver + its dslash | 1 |
| `applyCloverBistabCgQcu` / `applyCloverBistabCgDslashQcu` | Clover BiStabCG (needs clover_ee/oo + inverses) | 1 |
| `getCloverBistabCgIterationsQcu` | Last completed Krylov iteration count | — |
| `applyCloverBistabCgPrepareQcu` / `applyCloverBistabCgReconstructQcu` | Compact/full parity prepare and reconstruct | 1 |
| `applyCloverQcu` / `applyCloversQcu` | Build Clover term (and its inverse) | 2 |
| `applyDslashQcu` | Combined Wilson+Clover dslash | 0+2 |
| `applyStoutSmearQcu` | Stout smearing (`nstep`, `rho`, `dir_ignore`, `staple_convention`) | — |
| `applyLaplacianQcu` | Laplacian operator | -2 |
| `applyGaussGaugeQcu` | Gaussian gauge field generation | -1 |
| `applyMultigridRestrictQcu` / `applyMultigridProLongQcu` | MG restrict/prolong with null vectors | MG |
| `applyMultigridCoarseDslashQcu` / `applyMultigridCoarseDslashWideQcu` | Coarse-grid dslash (narrow hopping+sitting and wide 33-tensor) | MG |
| `applyMultigridLocalOrthogonalizeQcu` | Per-coarse-block CGS2 orthonormalization (blocked layout) | MG |
| `applyMultigridBuildNullVectorsQcu` | `block-subspace/1` null-vector builder (inner forced `SYMMETRIC=0/EVEN=0`) | MG |
| `applyMultigridBuildStencilLocalQcu` | Local-patch 33-tensor stencil builder (transition 1) | MG |
| `applyMultigridBuildTransitionStencilQcu` | Tagged Galerkin transition builder on parent 33-tensor stencil (`levels>=3`) | MG |
| `applyMultigridPhysicalProlongQcu` / `applyMultigridPhysicalRestrictQcu` | A-basis physical transfer entries (CUDA-only) | MG |
| `applyMultigridACoarseSolveQcu` | A-basis coarse solve (CUDA-only) | MG |
| `applyCloverMultigridQcu` | Legacy Clover multigrid solver (default FGMRES(10)+MR V-cycle; CA-GCR/BiCGStabL arms; mixed hierarchy) | MG |
| `applyCloverMultigridPreconditionerInitQcu` / `applyCloverMultigridPreconditionerQcu` / `applyCloverMultigridPreconditionerEndQcu` | Persistent one-cycle preconditioner lifecycle (CUDA-only) | MG |
| `verifyCloverMultigridQcu` | Legacy MG vs reference verification | MG |
| `applyMultigridStrictCoarseQcu` / `applyMultigridStrictMatPCQcu` | Full-coarse `X/Yhat` operator and compact-parity MATPC | strict MG |
| `applyMultigridStrictFineMatPCQcu` | Fine odd-Schur MATPC | strict MG |
| `applyMultigridStrictPrepareQcu` / `applyMultigridStrictReconstructQcu` | Full↔odd-Schur preparation/reconstruction | strict MG |
| `applyMultigridStrictRestrictQcu` / `applyMultigridStrictProLongQcu` | Compact fine-parity R/P with full coarse output/input | strict MG |
| `applyMultigridStrictInitQcu` / `applyMultigridStrictVCycleQcu` / `applyMultigridStrictEndQcu` | Allocate, reuse, and release the persistent strict hierarchy/arena | strict MG |
| `applyMultigridStrictFgmresQcu` | Fused restarted right-FGMRES with MPI global reductions, including warm x0 and exact workspace accounting | strict MG |

All functions take raw pointers cast to `long long` from `tensor.contiguous().data_ptr()`.
The table covers all 49 `pyqcu.h` entries documented for the Cython bridge.

`getCloverBistabCgIterationsQcu` reads `LatticeSet::last_iterations` and
reports the completed Krylov count for **every** whole-solve entry:
Clover BiStabCG always did; since 2026-12-14 the Wilson BiStabCG and CG
`_run()` loops also store `loop + 1` at the stopping break and reset the
field at entry (`logs/v2026121416.txt`). Before that fix the bench
`solve-wilson` rows recorded `iterations=0` on the CUDA/DCU side.

## Parameter Protocol

Three flat tensors bridge Python ↔ C++:

- **`params`** (CPU int32[58]) — lattice dims (`_LAT_X_`…`_LAT_XYZT_`), grid sizes (`_GRID_X_`…), data types (`_DATA_TYPE_`), iteration counts (`_MAX_ITER_`), plan selection (`_SET_PLAN_`), verbosity (`_VERBOSE_`), parity (`_PARITY_`), multigrid level configs and controls. `_LAT_*`/`_LAT_XYZT_` are the **local** volume; `_GRID_*` carries the process grid. Under MPI, `QcuRuntime.from_lattice` must receive the local lattice (2026-12-04: passing the global volume makes the kernels walk twice the operand and triggers an HSA VMFault). The tail is `_MG_USE_OUTER_MODE_` (54), `_MG_USE_DEFLATE_` (55), `_MG_MU_PRE_` (56), and `_MG_USE_INIT_GUESS_` (57); slot 57 is a 0/1 warm-start flag and does not extend the ABI. 2026-12-07: `run_ca_gcr`, BiStabCG and the production default `run_fgmres` (FGMRES) all read it; `levels[0].x` aliases the odd half of `fermion_out`, so `LegacyMultigrid.solve(x0=...)` copy_ reaches C++ directly. `LegacyMultigrid.setup()` forces `_SET_PLAN_=1` (init only allocates solver scratch for plan >= 1), and `applyInitQcu`/`applyEndQcu` accept only ordinary slots [0,30).
- Multi-rank CUDA Legacy must set `params[_MG_USE_DEFLATE_]` explicitly. Leaving it unset can produce `n_vcycles=0`, which is a fine-only result and must not be reported as coarse MultiGrid performance. Verify actual `n_vcycles`/coarse iteration and correction counters instead of inferring execution from `levels` or `restart`.
- **`argv`** (real dtype, size 8) — physical parameters: `_MASS_` (0), `_ATOL_` (1), `_SIGMA_` (2), per-level MG tolerances (3–6), `_CSW_` (7); c64 使用 float32，c128 使用 float64。Clover 项使用 `-kappa*csw/8` 且 `csw=0` 合法
- **`set_ptrs`** (CPU int64[101]) — LatticeSet/scratch pointers managed by the C++ runtime. Strict transition `t` uses slots `60+4*t+0..3` for blocked `V`, optional raw `Y`, `Yhat`, and onsite pair `(X,X^-1)`; slot `80` stores the persistent hierarchy handle.

Index constants in `define.py` MUST stay in sync with `cpp/cuda/qcu/include/define.h`.

`define.py` also provides pre-built tensors `params`, `argv`, and `set_ptrs` for convenience. They are modified in-place by the solver code.

## Clover BiCGStab 真混合精度（G40，2026-12-09）

`applyCloverBistabCgQcu`（`CudaBiCGStabDriver` / `Krylov` 的底层入口）新增
**显式 opt-in** 的逐次求解混合精度：c128 解 + c64 Krylov 递推 + c128 可靠残差刷新。

- **精度拆分**：`r/p/v/s/t` 与全部 BiCGStab 标量在 c64 上迭代，跑在一个独立的
  `LatticeSet<float>` 镜像算符上（gauge、`clover_oo`、`clover_ee_inv` 每次求解
  一次性 c128→c64 下采样，走单 rank 融合 `run_eo_clover`）；解 `x_o` 与周期
  真残差 `b - A x` 始终是 c128。
- **reliable update / restart**：每个可靠间隔把累积的 c64 修正加到 `x`，用 c128
  算符重算真残差，c64 递推从 `r64 = cast(r128)` 重启（`p=v=0`,
  `rho_prev=alpha=omega=1`，QUDA sloppy/reliable-update/restart 语义）；
  **停机只在 c128 真残差上判定**。
- **触发**：`DELTA`（默认 1e-5，相对上次重启的残差下降）、c64 表示下限
  `16*eps32^2*||b||^2`、c128 停机阈值、或最多 `INTERVAL`（默认 48）次 c64 迭代。
- **失败回退**：c64 分块非有限、reliable update 后真残差非有限、或连续 2 次
  reliable update 收益 <10% 时，回滚当前修正并用 c128 单 rank 循环
  （`_fast_loop`）跑完剩余 `max_iter`；`last_iterations` 记 c64 + c128 polish
  总数，verbose 行给出拆分。
- **开关**（默认关闭；默认路径与旧 c128 求解器逐位一致；58/101 ABI 不变）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `PYQCU_CLOVER_BISTABCG_MIXED` | unset | `1` 启用；仅 c128（in-run c64 null builder 为 float，no-op）；支持多 rank MPI |
| `PYQCU_CLOVER_BISTABCG_MIXED_INTERVAL` | 48 | 两次 reliable update 之间最多 c64 迭代 |
| `PYQCU_CLOVER_BISTABCG_MIXED_DELTA` | 1e-5 | reliable_delta 残差下降阈值 |
| `PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE` | unset | 打印 `mixed c64_iters=... c128_polish=... reliable_updates=...` |
| `PYQCU_BISTABCG_SINGLE_STREAM` / `PYQCU_BISTABCG_OP_CACHE` | unset（in-run c64 null 默认 1） | 前者多 rank Clover BiCGStab 单流循环（sync 9→3，逐位一致，§77）；后者跨列复用 block-diagonal 探针/compact 打包/Ax0（逐位一致，§78）；`0` 分别回退 |

c64 求解与 `if_input==0` 自检路径走原 c128 路径。多 rank 已支持：`_mixed_dot64`/`_mixed_dot128` 做 MPI_Allreduce（complex scalar count=2），`_mixed_setup` 的显存/分配门做全 rank 共识，未收敛的多 rank 混合自动以 `_run_distributed_c128` 继续 c128 收尾（单 rank 仍 `_fast_loop`）。

**实测（2026-12-09，Z100SM，1 rank，`libqcu.so` sha256 `0507b1fe…`）**：

- L24 24³×64、真实 LIME、stout 1、t 反周期、mass −0.277、csw 1.160920226、
  atol 1e-9、warmup 1 / repeat 3：full c128 914 次 / 13.083 s（median），
  mixed 856 c64 + 238 c128 polish / **9.763 s**，比值 **0.746×**（1.34× 加速），
  独立真残差 4.31e-10（full 5.53e-10）PASS。
- **原生迭代数 1094 > 914（+19.7%）**，字面“迭代数不劣化”不成立；按 c128
  等效工作量 ≈666 < 914。报告不得写成“迭代数不劣化”。
- 8³×16 c128（点源、atol 1e-8）：mixed 与 full 解相对差 6.12e-9、独立真残差
  1.25e-9、迭代数 24=24；但混合墙钟 16.5 ms vs full 8.5 ms（镜像建立无法在
  8.5 ms 求解中摊销），**8³ 只能作正确性门，不能宣称加速**。
- **多 rank G40（2026-12-16 实现并实测）**：`applyCloverBistabCgQcu` 的
  standalone G40 混合路径现在支持多 rank（MPI 归约/setup 共识/分布式 c128
  收尾，见 `logs/v202612160420.txt`）；驱动
  `pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py --mixed-precision`（或
  `simple/qcu_bistabcg.py --mixed-precision` / `mpi/qcu_bistabcg.py`）显式开启。
  AC9R 4-rank L8×16 c128 验证（作业 75876799，4 DCU，网格 `1 1 1 4`）：
  full 25 it / 独立真残差 1.9787e-9；mixed 32 c64 it + 0 polish / 5 次
  reliable update / 独立真残差 1.5883e-9；两解相对差 6.795e-9，均 PASS。
  **严重测试bug I31 更正**：`lattice_clover_multigrid.h::run_mixed()`（2 层
  Legacy-MG 混合层级：c128 fine + c64 coarse/fine64，BiCGStab 外层；日志
  `Mixed-precision BiCGStab: N fine iterations`；历史误名配置
  `bicg_c128_mixed_mg`，现名 `mg_mixed_hierarchy`）是 MG 求解器，**不是**
  Clover BiCGStab 求解器，不能当作混合精度 BiCGStab 数据，也不能与
  `bicg_c128` 比较；它和 G40 standalone Clover BiCGStab 完全独立。

### AC9R 优化与 full-build QUDA 对照（2026-12-16，QUDA tune-off 历史）

> **⚠ 2026-12-17 严重实测错误警示**：旧 AC9R 6 格矩阵把 **small-E 固定
> MG 配置**（`mg_fgmres_mr_p2m12_E{1,2}_cmi1_grid4444`）用于全部 cell 并称
> MG 结果，且 QUDA 用 `QUDA_ENABLE_TUNING=0` tune-off；这是错误的“最佳配置/
> 满血 tuned QUDA”口径，已在 stout 上出现小 E 594–1000 it/FAIL。cuda-qcu
> 最佳 MG 必须是 `mg_best`（E20/grid4444/nv3/FGMRES+MR/cmi8/restart5/in-run +
> `--tune-solver`；c128 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`）；QUDA 必须
> 满血库 + `--quda-tuning`（`QUDA_ENABLE_TUNING=1`，warmup≥1，保留 tunecache
> 与日志）。旧 MG/QUDA 行仅作其他配置/tune-off 历史，不再作为主结论；见
> `logs/v202612170615.txt`。
>
> **⚠ 2026-12-17 PM 第二次严重实测错误纠正**：(1) `--max-iter 1000` 太低，
> 重测必须 `max_iter=5000`，solver target 5e-7(c64)/5e-9(c128)，严格 gate
> 1e-6/1e-8；(2) qcu-mg 不得只展示 `best`，每 cell 必须展开具体配置
> (`outer/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/coarse_max_iter/coarse_tol_factor/
> restart/build_batch_size/coarse_c64/fine64/tune winner`)；(3) `qcu_mg_smallE_*`
> 是假 MG，已完全剔除，不得再测/展示；(4) 汇总必须有 `true_final_residual` 与
> `final_iterations`（independent true residual/final iterations），不能只有 arm/
> 耗时/门；共享 native log 导致迭代聚合污染，runner 每 arm 用独立 `QCU_LOG_DIR`。
> 旧 02f6a27b aligned 数据仅历史保留；新主数据见 `logs/v202612172050.txt`/
> aligned 工作簿 v3/§6.10.1（v3 strict PASS c64 qcu mg_best 11/13、QUDA tuned MG
> 12/13；c128 两边 13/13；matched mg_best 快于 QUDA MG c64 4/11、c128 6/13；全有效
> 臂 qcu 更快 c64 5/13、c128 6/13；8 行 c64 stout 非 strict PASS 如实保留；65/65 tuning）。
>
> **⚠ 2026-12-17 晚第三次严重实测错误（必读）**：v2 aligned `qcu_mg_best_*`
> **in-run** 行因 null-builder 别名 bug 作废：CUDA builder 只建 A_ee^{-1} 与
> A_oo，`clover_odd_inv=clover_even_inv`，而默认 symmetric BiCGStab 预条件
> 把它当真实 A_oo^{-1} → 粗空间垃圾；FGMRES-GATE 关闭预条件（window factor
> ~0.90），mu8/10 变 1600–1900 it / 8–9 s，tuner 被迫选 mu35 4.28 s；同库
> 显式历史 cache 为 **51 it / 1.943 s**（mu10），强制 `SYMMETRIC=0` in-run
> 50 it / 1.97 s。修复：`cpp/cuda/qcu/src/multigrid.cu` null builder 强制
> `SYMMETRIC=0/EVEN=0`；`lattice_clover_bistabcg.h::_refresh_parity()` 对
> `clover_oo_inv==clover_ee_inv` alias fail-closed；v3 用重编库 `3424ac3a…`
> 重测全部 qcu MG 臂。**禁再犯**：发布 MG 结果前必须确认
> `preconditioner_gate_events==0`/`gate_disabled=False`，且 in-run 与显式
> cache 代表格 A/B 一致；mu35 胜出/门控关闭/数千迭代不得当成最佳配置。
> 证据 `logs/v202612172050.txt` 与 `ac9r-aligned-results-v3`。**2026-12-18 起** `mg_best` 即 qcu-mg 驱动默认配置（`mpi/solve_case.py --backend cuda`、`mpi/qcu_multigrid.py`、`simple/qcu_multigrid.py`、`refer/huzc/qcu_mg.py`）：E20/grid4444/nv3/FGMRES+MR/mu-pre 0/mu-post 20/coarse-max-iter 8/coarse-tol 1e9/restart 5/in-run/max-iter 5000，solver target 5e-7/5e-9 与 gate 1e-6/1e-8 分离，c128 自动 coarse-c64+fine64，MPI 入口与 `refer/huzc/qcu_mg.py` 默认 `--tune-solver`（`--no-tune-solver` 关闭）；kupl/torch 默认不变。**2026-12-20 更正：tune 默认关闭**（`PYQCU_TUNE`/`--tune-solver` 均需显式开启）。

- **默认路径变化**：standalone Clover BiCGStab 的 symmetric 预条件按 rank 区分——
  `even_pc_ = _even_pc_enabled() && symmetric_pc_ && !solver_single_rank`：
  **单 rank** 固定走 fused symmetric odd-Schur（`run_eo_clover`/`run_oe_clover`，
  即使设 `PYQCU_CLOVER_BISTABCG_EVEN=1` 也不能覆盖）；**多 rank** 的 symmetric
  求解默认开启 even-even（`SYMMETRIC=1`/`EVEN=1`，对齐 QUDA
  `QUDA_MATPC_EVEN_EVEN`）；多 rank 大格点双精度 full（`lat_4dim>=600000`、非
  mixed、`PYQCU_CLOVER_BISTABCG_EVEN` 未设）自动改用对称 odd-Schur（L48 r8
  c128 23 it vs 26 it），显式 `EVEN=1/0` 覆盖；`SYMMETRIC=0` 回退旧奇偶算子。
  Hermitian 压缩 block-diagonal Clover 存储（`_LAT_COMPACT_SCSC_ 36`，`PYQCU_CLOVER_COMPACT=0`
  回退 144/72）、`PYQCU_CUDA_BLOCK_SIZE` 运行时 block-size（16..256 的 2 的幂；缺省 `_BLOCK_SIZE_=256`，每候选需在 `LatticeSet::init()` 前设置）与 cublas bypass
  （`QcuBypassCublasHandle`/`qcu_bypass_*` 自研 dot/copy/axpy/scal，默认开；
  设 `PYQCU_NATIVE_CUBLAS` 回退 native cuBLAS/rocBLAS，避免每进程 ~3.1 s
  首次 rocBLAS 初始化）。`PYQCU_CLOVER_BISTABCG_MIXED_TRIGGER` 可调 mixed
  内层停机因子（默认 1.0）。
- **mixed 路径**：镜像工作区缓存 `MixedMirrorWorkspace`（thread_local，按
  config 复用 c64 `LatticeSet`/设备缓冲）；可靠更新**延续** BiCGStab 递推
  （不重置 p/v/标量）；`_mixed_dot_pair64` 合并 `<t,s>`/`<t,t>` 为一次
  MPI_Allreduce；解按 c128 逐迭代累加（kernel
  `bistabcg_give_r_x_mixed<double,float>`，替代 float chunk 累加）；chunk
  快照存 c128 scratch 向量 `t`（不破坏 c128 polish 重启态），非有限回滚时
  恢复 x 并重算 r/r̃。
- **多 rank halo staging 计算重叠（2026-12-16，`lattice_wilson_dslash.h`）**：
  fast path 把 D2H/H2D staging 移到 copy stream（`stream_dims[0]` + 线程缓存
  `cudaEventDisableTiming` 事件）：主 stream 顺序与算术不变，D2H 与 inside
  kernel/MPI 重叠、H2D 与 inside 尾部重叠；迭代数与真残差逐位不变。
  L24/L32 r4：standalone full −14%、mixed −8~−15%、c64 −7~−14%；MG c128
  L24 −12.8%。L48（4 节点跨节点）网络主导，收益 ≈0。
- **AC9R 5 场景实测（raw point，同 LIME/point 源，warmup 1/repeat 3，PASS）**：
  最终库 sha256 `d48247b2…`（`5e13ac8e…` 含上述重叠；在此基础上增加大格点
  双精度 full 默认对称 odd-Schur，`lat_4dim>=600000 && double && !mixed &&
  EVEN env unset`；显式 `PYQCU_CLOVER_BISTABCG_EVEN=1/0` 覆盖），
  15 项对照当时 tune-off QUDA 为 cuda-qcu 领先（`0ef07a60…`；不是满血 tuned
  QUDA，对齐 tuned 重测见 `logs/v202612170615.txt` 与 benchmark §6.10.1）。2026-12-17 用最终库
  `d48247b2…` 对全部 5 场景复测（作业 75961846 / 75954769 / 75954764）：
  按 L24 r2 / L24 r4 / L32 r2 / L32 r4 / L48 r8 顺序的 qcu/quda 比值：
  full c128 0.593 / 0.597 / 0.561 / 0.637 / **0.872**（1.15–1.78×）；
  G40 mixed 0.805 / 0.862 / 0.838 / 0.821 / 0.920（1.09–1.24×）；
  c64 0.808 / 0.847 / 0.801 / 0.790 / 0.867（1.15–1.27×）。混合迭代 L32
  24→22（与 QUDA 相同）、L48 44→24；L48 full 新默认 23 it / 1.23849 s
  （QUDA 1.42010 s，1.15×；原 even-even 26 it / 1.38025 s 1.03×）；
  L24/L32 与 L48 mixed/c64 保持 even-even，残差逐位不变；quick gate 30/30
  PASS。证据 `logs/v202612162210.txt`、`logs/v202612161952.txt`、
  `logs/v202612170154.txt`、任务书 §0.6、
  `docs/kunshan_pyquda_pyqucu_benchmark.md` §6.9。

- **AC9R Legacy-MG 小 E 优化（2026-12-17，**假 MG，已彻底剔除；下述仅为历史错误记录，不得再测/展示或引用**；仅配置 `--dof 12 E`，库仍 `5e13ac8e…`）**：
  2026-12-17 PM + 晚第三次纠正后的对齐主数据见 `logs/v202612172050.txt` / aligned 工作簿 v3 / benchmark §6.10.1。
  公共参数 p2m12+cmi1+fgmres/MR/grid4444/nv3/restart5。L24 c64 E2 3 it/0.09769 s
  （QUDA 0.13222，1.35×）、c128 E1 4 it/0.18589 s（QUDA 0.20665，1.11×）；
  L32 c64 E1 3 it/0.17880 s（QUDA 0.25550，1.43×）、c128 E1 4 it/0.40491 s
  （与 QUDA 0.40577 持平，误差内）；setup 降 55–90%。L48 需 E12（E≤10 迭代翻倍）：
  c128 1.79144 s（QUDA 快 1.18×）、c64 E12 0.78127 s（1.12×）/bicgstab cmi1
  0.67580 s（1.29×）。L32 c64 E4 rc=134 FAIL。详见 `logs/v202612170057.txt`。

## Strict MultiGrid Boundary and Lifetime

- `hierarchy_mode="strict"`（或 `StrictMultigrid`）才选择 Strict full-coarse 语义；`setup_operator="schur"` 是 legacy compact odd-Schur/setup-vector 入口，不能当作 Strict 的别名。Strict 下即使传入该值，也不得因此把 coarse 几何或资产改成 compact。
- Strict 当前只接受每一层均为 `coarse_grid_solution_type="matpc"` 与 `smoother_solve_type="direct_pc"`；不得静默回退到 legacy hopping-only coarse dslash。
- Coarse operators and vectors retain the full lattice shape; Wilson/Clover coarse levels use `coarse_spin=2` and `E=2*nvec`. `P` 把 full coarse field 映射到选定 fine parity，`R=P†` 把该 compact fine field 限制回 full coarse field。Checkerboarding is confined to fine-side R/P, MATPC, prepare and reconstruct, never to coarse geometry.
- 当前 CUDA fused 入口固定 `target_parity=1`、`start_level=1`：fine full field 为 `[2,4,3,X,Y,Z,T/2]`，MATPC/Schur 工作向量为 `[12,X,Y,Z,T/2]`，每个 coarse 输入/输出仍为 `[E,Xc,Yc,Zc,Tc]` full field；粗层不得再次 checkerboard。用户侧 canonical null vector `[nvec,4,3,X,Y,Z,T]` 必须先转换为 C++ ABI 的 C-order blocked `[E,12,Xc,bx,Yc,by,Zc,bz,Tc,bt]`，不能把 7-D canonical 张量直接传给 fused 入口。
- 生命周期必须为 `hierarchy.setup()` → 创建 `CudaSchurOp`（内部执行 `applyInitQcu`）→ 绑定 fine/inter-level runtime assets → `applyMultigridStrictInitQcu` → 重复 `applyMultigridStrictVCycleQcu`/`applyMultigridStrictFgmresQcu` → `applyMultigridStrictEndQcu` → `CudaSchurOp.release()`（内部执行 `applyEndQcu`）。所有路径均应以 `try/finally` 保证逆序清理。
- Only after packed runtime assets are bound may setup tensors be detached with `hierarchy.seal_cuda_runtime(runtime_assets_bound=True)`. CUDA `StrictMultigrid` does this by default when `release_setup_assets=True`; preserve `strict_setup_stats` before sealing if later diagnostics need them, because sealing deliberately disables Python setup/apply/export reuse.
- Runtime binding keeps `Yhat`, onsite data and inter-level blocked null vectors. Packed raw `Y` is diagnostic/setup data and is omitted by default; request it only for raw-operator checks.
- Strict fine FGMRES consumes Gauge `[2,3,3,4,X,Y,Z,T/2]` and Clover even/odd plus inverses `[4,3,4,3,X,Y,Z,T/2]`; coarse levels do not receive a second physical Gauge/Clover pair, but use Galerkin `X/Y/Yhat` assets. `Yhat` is the left-preconditioned link (`X^-1Y`) and raw backward links retain the QUDA storage-site/adjoint convention.
- Runtime caches use schema v2 and bind a streaming SHA256 to every logical tensor. Loading first verifies the complete tensor set and only then creates/transfers device tensors; host I/O is chunked at about 8 MiB. A hit intentionally reads tensor bytes twice—once for verification and once for device transfer—without materializing a full host hierarchy. A same-identity target won by a competing publisher may be reused only after complete verification of the manifest, all dataset attrs, and all tensor SHA256 values; never trust identity or path existence alone.
- Galerkin setup memory planning must count four simultaneous full-field arenas. The library default `strict_galerkin_max_workspace_bytes=512 MiB` is an API default, not the formal benchmark contract. The formal `16×32×32×48` profile uses colored `C=12` with a `4 GiB` c64 setup cap, and `C=1` with a `1 GiB` c128 setup cap. The outer fused `max_krylov_bytes` is separate: the solver API default is `512 MiB`, while the formal profile uses `512 MiB` for c64 and `1 GiB` for c128. Never infer either budget from the other.
- With `strict_galerkin_mode="auto"`, compare site-batch and colored operator-call/memory models under the requested cap, choose site-batch only when it fits and is no slower by call count, and record requested/effective mode, column batch `C`, projection-site batch `K`, cap and observed stats. The generic builders may shrink `C/K` to fit; a formal benchmark sets an exact-batch contract and must fail closed on any shrink.
- `applyMultigridStrictFgmresQcu` lazily allocates the outer workspace in C++ on the first solve and reuses it for the same geometry/restart. Its exact device size is `(2*m+5)*B_f + 2*B_c`, where `B_f` is one compact fine-parity vector and `B_c` one full first-coarse vector; Python owns no duplicate Krylov arena or coarse-I/O tensors. CUDA `StrictMultigrid` shortens `m` before the call when `max_krylov_bytes` requires it.
- Current strict MPI declares `setup_halo=True`, `fine_halo=True`, `full_halo=True`, `compact_halo=True`, `rp_coarse_halo=True`, `global_reduction=True`, and `fused_fgmres=True`. Rank-dependent metadata/control errors are rejected through rank-symmetric preflight before collectives. Multi-rank production runs still need one process/rank/device, capability preflight and an independent true-residual gate; passing reduction-only smoke is not sufficient evidence.

Treat `memory_report()` as an explicit-ownership ledger, not whole-process peak memory. Before the first solve, fused resident bytes are zero and only planned bytes are reported; after the first solve, resident bytes must equal the formula above. For a lifecycle audit, record baseline → hierarchy setup → packed export/bind → runtime seal → strict init → first/steady solve → `close()`, deduplicate tensor storages, and separately include Gauge/Clover inputs, `LatticeSet` scratch/halos, allocator reserved/high-water state, and caller RHS/output storage. In formal benchmarks, sampler start delegates its first `cudaMemGetInfo` call to the worker thread; stop takes no final sample and retains the thread handle on join timeout so validation can fail closed. Keep the independent device-wide probe untimed, require memory schema version 2, use `device_used_max_observed_bytes`, and query `nvidia-smi` by target GPU UUID with observational fields named only `max_observed`.

The C++ `allocated_bytes` values returned by Strict init/V-cycle/fused FGMRES
describe their owned arenas only; they are not a process-wide measurement and
must not replace the device-wide probe or the ownership ledger above.

For a direct Legacy/Strict capacity decision, use the separate process-isolated
A/B records linked from
[`docs/legacy_vs_strict_mg_memory_20261023.md`](../../docs/legacy_vs_strict_mg_memory_20261023.md).
On the measured c64 two-level, `nvec=12` inputs, Legacy fine-only solve peaks
at 0.596/1.533/4.113 GiB versus Strict 0.789/2.326/6.715 GiB for
`8x8x8x16`, `12x12x12x24`, and `16x16x16x32`. Strict includes hierarchy setup and
lazy FGMRES workspace in that run; Legacy records have `n_vcycles=0`, so this
is a current-path capacity result, not a completed coarse-cycle algorithm
comparison. Strict `24x24x24x64` has no JSON record.

## Critical: `_SET_INDEX_` Increment

For an ordinary transaction, call `applyEndQcu` at the index used by
`applyInitQcu`, then increment `params[define._SET_INDEX_]`. Incrementing before
`applyEndQcu` leaves the allocated object behind. `QcuRuntime` implements this
ordering and selects a reusable free slot.

`MultiGpuMultigrid` defaults to `run_reference=True` so consistency tests can
compare MG against BiStabCG. Explicit test-only throughput runs may use
`run_reference=False`: it skips the redundant per-device reference solve and
the second ordinary `LatticeSet` initialization. Worker cleanup must keep
`applyEndQcu` in `finally`, at the same slot index used for initialization.

Legacy exception: coarse-grid dslash may reset `_SET_INDEX_` to 0 because it uses a different legacy MG level. Strict exception: `CudaSchurOp` allocates one private LatticeSet slot and all strict primitives, strict init/VCycle/fused-FGMRES and strict end must keep the same `_SET_INDEX_` for that instance; do **not** increment it between Strict calls, or the backend will look up a different/null `set_ptrs` entry. The strict asset area (`set_ptrs[60..79]`) and persistent hierarchy handle (`set_ptrs[80]`) do not replace this LatticeSet slot.

## Data Type Mapping

- `define.dtype(data_type)` — QCU internal constant (`_LAT_C64_`, `_LAT_R32_`, etc.) → PyTorch dtype
- `define.epytd(torch_dtype)` — PyTorch dtype → QCU internal constant
- `define.lat_shape(params)` — extract `[Lt, Lz, Ly, Lx]` from params tensor

## Plan Selection

| Plan Constant | Value | Purpose |
|---------------|-------|---------|
| `_SET_PLAN_N_2_` | -2 | Laplacian |
| `_SET_PLAN_N_1_` | -1 | Gauss gauge generation |
| `_SET_PLAN0_` | 0 | Wilson dslash |
| `_SET_PLAN1_` | 1 | BiStabCG / CG (and their dslash) |
| `_SET_PLAN2_` | 2 | Clover dslash |

## Call Lifecycle

```python
qcu.applyInitQcu(set_ptrs, params, argv)  # allocate at current slot
# ... one operation ...
qcu.applyEndQcu(set_ptrs, params)          # free the current slot
params[_SET_INDEX_] += 1                   # advance for the next transaction
```

Prefer `QcuRuntime.call()` / `QcuRuntime.operation()`: they select a free slot,
perform this sequence exception-safely, and support >100 sequential operations.
Do not increment before `applyEndQcu`; it frees by the current index. Strict
multi-call lifecycles keep one private index unchanged throughout.

Strict calls use the fixed per-instance slot instead:

```python
hierarchy.setup()
schur = CudaSchurOp(argv, gauge, clover_ee, clover_oo,
                    clover_ee_inv, clover_oo_inv, params=params)
# bind strict assets; CudaSchurOp construction already called applyInitQcu
qcu.applyMultigridStrictInitQcu(schur.set_ptrs, schur.params, 1)
try:
    qcu.applyMultigridStrictFgmresQcu(..., schur.set_ptrs, schur.params, ...)
finally:
    qcu.applyMultigridStrictEndQcu(schur.set_ptrs, schur.params)
    schur.release()  # applyEndQcu；期间不要修改 _SET_INDEX_
```

---

## Related skill documents

`qcu/` 子目录（`qcu.pyx` / `qcu_api.pxd` / `qcu.pyi`）自身是独立技能范围，细节以那两份文档为准。
本文**不复制**其正文——此前内嵌于此的 `qcu/` 文件表、C API 表与调用生命周期副本已于
2026-10-15 删除，避免同一内容在同一文件内出现两遍、并与其源文档多处漂移：

| 范围 | 技能 |
|---|---|
| `pyqcu/cuda/qcu/`（Cython 桥全貌，含 `qcu.pyi` 类型约定） | `skills/pyqcu-cpp-qcu/SKILL.md` |
| C++↔Cython 边界两侧（`pyqcu.h` 49 个入口、`qcu_api.pxd`、`qcu.pyx`） | `skills/pyqcu-cpp-qcu-python/SKILL.md` |
| QUDA 对照侧的 refer/quda 构建与 PyQUDA 调用契约 | `skills/pyqcu-testing-qcu/SKILL.md`（2026-10-15 自本文件移入） |

两条只在此处出现、故予保留的约定：

- strict 入口先返回状态并校验 shape/contiguity，之后才进入 `nogil` 代码段。
- `qcu_api.pxd` 必须与 `cpp/cuda/qcu/python/pyqcu.h` 的 C 声明逐字一致；任何漂移都可能造成**静默内存损坏**。

---

## Strict trace v2（2026-09-16）

`apply_multigrid_strict.cu` keeps tracing disabled unless
`PYQCU_STRICT_TRACE_FILE` is set.  Trace version 2 adds
`residual <outer> <level> <phase> <absolute> <relative> <elapsed>` alongside
the existing stage and outer-FGMRES records.  Residual probes use dedicated
trace-only workspaces and the same fine/coarse MATPC operator as the solve;
with no environment variable, no file and no trace workspace are created.

`StrictMultigrid.outer_iterations` is the authoritative count of
outer right-preconditioned FGMRES columns.  `iterations` remains a
compatibility alias and must not be described as the sum of smoother or
coarse-solver iterations.

## 2026-10-21 真实 LIME、MG 输入与多卡通信

测试专用的 `MultiGpuMultigrid` 现支持注入外部 `gauge/source`、`input_tag`、
真实 MG 残差校验和 setup/solve 分段计时。真实输入应传入 QCU parity 布局；
粗算子缓存 key 必须绑定 gauge/source SHA，不能继续使用 `generated:<seed>`。

本集群 A100 + OpenMPI 的 CUDA-aware 路径会在分布式 `wilson_dslash.run_oe`
首个 halo 阻塞；`PYQCU_MPI_DEVICE_AWARE=0` 的 pinned-host staging 可正常完成。
真实 LIME 矩阵脚本默认必须使用 host staging；只有在新 MPI/驱动组合上通过
单步 halo 门禁后才能恢复 device-aware 并报告吞吐。

大格 legacy MG setup 默认在 `E_c * Nc >= 200000` 时走
`BatchedLocalSchur + build_stencil_local`；`PYQCU_MG_LOCAL_STENCIL=0/1` 可
强制 A/B，`PYQCU_MG_BUILD_PROGRESS=1` 输出 level、null-space、stencil 阶段。
长任务必须至少记录 `setup_seconds`、worker `mg_time` 和全算子残差，禁止只报
含缓存构建的总墙钟。


## 2026-12-16 AC9R 后续优化负结果与内存池评估（避免重复）

- 多 rank `wilson_dslash_inside`/`recv` 融合 Clover epilogue 负结果：L24 r4 +94%/+45%/+52%，
  12 分量数组溢出 208 B private stack（recv VGPR 83→122–253），已回退。
  正结果（§80）：fused `wilson_dslash` 的 HopPhase=true 条件 `negate_vals` 曾致
  256 VGPR+44/575 spill；按位 `&`+逐分量 select 后 99/102、169/184 VGPR、0 spill，L24/L32 stencil_seconds −12.7%/−9.7%。正结果（§81）：contract `sums[]` 标量化去 private stack（160/272→0 B），contract −30.8%/−31.5%、stencil_seconds −14.7%/−16.4%。§82：`_dot_pair_mpi` 成对点积融合 kernel（25/37 VGPR、0 spill），L24/L32 null_s −2.3%/−1.6%，资产逐位。§83：tagged stencil dual-run 融合 dslash（float Clover dual 122 VGPR/0 spill），L24/L32 stencil_seconds −6.0%/−5.3%（dslash1 −19.4%/−17.0%），全部资产逐位。§84（负，已回退）：16 对 dual dslash 改 2D pair 网格共享 L2 gauge，资源 123 VGPR/0 spill、资产逐位但 stencil_seconds +9.2%/+28.9%（多流破坏 DRAM 局部性）。§85：probe-source 去重（`probe_fill` 每 probe 一次 untagged；`dual_null` raw+tag 内核乘，128 VGPR/41–43 spill；contract FromProbe shared probe tile + 显式 FMA tag 乘保持 fill 舍入），ABBA L24/L32 stencil_seconds −15.2%/−17.0%，setup total −4.4%/−7.8%，L8/L16 资产逐位。§86：`dual_null` 改 `(256,1)` 释放 146/190 VGPR、0 spill/private0（2 blocks/SM spill41–43），dslash1 −27.6%/−23.6%、stencil_seconds 再 −8.5%/−6.3%；最终库 `dc7c16e9…` 三样本 L24 4.552 s/0.712、L32 10.737 s/2.054，累计 fed9 stencil −22.3%/−23.0%，L16 资产逐位。 §88：`multigrid_quda_null_to_aos<T>` + `multigrid_quda_clover_to_aos<T>`（float dual_batch setup 各一次，L32 额外显存~1.1 GB），contract FromProbe v/c staging 改 comp-fastest 128B AoS 连续读；ABBA contract −5.8%/−5.8%、stencil_seconds −1.65%/−1.76%；最终库 `39ab2005…` 三样本 L24 4.526 s/0.700、L32 10.828 s/2.023，累计 fed9 stencil −23.6%/−24.2%，L16 资产逐位。
- MG fine Clover compact 绑定：quick gate 30/30，L24/L32/L48 收益 −1.2%~+0.3%
  噪声级、c64 真残差漂移 13%、L48 +764 MB 风险，已回退。
- 多 rank BiCGStab 真残差核验 / `PYQCU_CLOVER_BISTABCG_TRUE_PRECHECK` 4/16/64：
  迭代数不变，只增开销，已回退；L48 26 vs QUDA 22 it 非停止判据问题。
- 显存池：未显式用 `cudaMemPool*`；standalone `SolverWorkspace` /
  `MixedMirrorWorkspace` 已缓存，steady 无分配（≈0）；MG init/end 1.5–4.1 ms
  （0.6–4.1%），探针实测 ReleaseThreshold=8 GiB 仅把 7×21 MiB alloc/free
  从 0.382 降到 0.058 ms/cycle（省 0.32 ms，<0.5%），优先持久 MG workspace。
  详见 `logs/v202612162330.txt`。

## 详细历史记录（拆分）

长篇逐项历史与验证记录见 [`references/history-sections-2026.md`](references/history-sections-2026.md)。
