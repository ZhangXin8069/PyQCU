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
| `qcu/qcu.pyi` | Type stub (390 lines) — full type annotations, docstrings, and default values for IDE support。注意 `pyqcu/cuda/qcu.pyi` 是指向 `qcu/qcu.pyi` 的符号链接，不是第二份拷贝 |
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
`data/build/cuda-qcu-dcu/libqcu.so` (40 exported `apply*` symbols), and builds the
Cython bridge with `cython` + `g++` (bypassing `setup.py`, whose failure on that
host is a `pyproject.toml` `project.license` metadata incompatibility unrelated
to the backend). Verify with `data/tmp/slurm/verify-nvcc.sbatch`.

Three runtime traps that look like build failures but are not — MPI ABI split
(conda OpenMPI 5.0.11 vs hpcx 4.1), UCX's CUDA transport aborting against DTK's
`libcuda.so.1` ROCm shim, and conda OpenMPI loading hpcx's 4.1 mca plugins — plus
the exact fixes and the required `PYTHONPATH`, are documented in
[`pyqcu-env-ac9r/SKILL.md`](../pyqcu-env-ac9r/SKILL.md#直接-nvcc-构建-dcu-后端绕过-cmake2026-12-03-实测全绿).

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
| `applyWilsonDslashQcu` | Wilson dslash | 0 |
| `applyCloverDslashQcu` | Clover dslash | 2 |
| `applyWilsonBistabCgQcu` / `applyWilsonBistabCgDslashQcu` | Wilson BiStabCG solver + its dslash | 1 |
| `applyWilsonCgQcu` / `applyWilsonCgDslashQcu` | Wilson CG solver + its dslash | 1 |
| `applyCloverBistabCgQcu` / `applyCloverBistabCgDslashQcu` | Clover BiStabCG (needs clover_ee/oo + inverses) | 1 |
| `applyCloverQcu` / `applyCloversQcu` | Build Clover term (and its inverse) | 2 |
| `applyDslashQcu` | Combined Wilson+Clover dslash | 0+2 |
| `applyLaplacianQcu` | Laplacian operator | -2 |
| `applyGaussGaugeQcu` | Gaussian gauge field generation | -1 |
| `applyMultigridRestrictQcu` / `applyMultigridProLongQcu` | MG restrict/prolong with null vectors | MG |
| `applyMultigridCoarseDslashQcu` | Coarse-grid dslash (hopping + sitting) | MG |
| `applyCloverMultigridQcu` | Full Clover multigrid V-cycle solver | MG |
| `applyMultigridStrictCoarseQcu` / `applyMultigridStrictMatPCQcu` | Full-coarse `X/Yhat` operator and compact-parity MATPC | strict MG |
| `applyMultigridStrictPrepareQcu` / `applyMultigridStrictReconstructQcu` | Full↔odd-Schur preparation/reconstruction | strict MG |
| `applyMultigridStrictRestrictQcu` / `applyMultigridStrictProLongQcu` | Compact fine-parity R/P with full coarse output/input | strict MG |
| `applyMultigridStrictInitQcu` / `applyMultigridStrictVCycleQcu` / `applyMultigridStrictEndQcu` | Allocate, reuse, and release the persistent strict hierarchy/arena | strict MG |
| `applyMultigridStrictFgmresQcu` | Fused restarted right-FGMRES with MPI global reductions, including warm x0 and exact workspace accounting | strict MG |

All functions take raw pointers cast to `long long` from `tensor.contiguous().data_ptr()`.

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
| `PYQCU_CLOVER_BISTABCG_MIXED` | unset | `1` 启用；仅 c128 + 单 rank |
| `PYQCU_CLOVER_BISTABCG_MIXED_INTERVAL` | 48 | 两次 reliable update 之间最多 c64 迭代 |
| `PYQCU_CLOVER_BISTABCG_MIXED_DELTA` | 1e-5 | reliable_delta 残差下降阈值 |
| `PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE` | unset | 打印 `mixed c64_iters=... c128_polish=... reliable_updates=...` |

c64 求解、`if_input==0` 自检路径与多 rank 一律走原 c128 路径。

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
- 上述 **standalone G40 Clover BiCGStab** 路径的多 rank 混合未实现（自动
  回退 full c128，不静默降精度），属于 **实测缺口,待补齐**（不重测、不编造）。
  **严重测试bug I31 更正**：`lattice_clover_multigrid.h::run_mixed()`（2 层
  Legacy-MG 混合层级：c128 fine + c64 coarse/fine64，BiCGStab 外层；日志
  `Mixed-precision BiCGStab: N fine iterations`；历史误名配置
  `bicg_c128_mixed_mg`，现名 `mg_mixed_hierarchy`）是 MG 求解器，**不是**
  Clover BiCGStab 求解器，不能当作多 rank 混合精度 BiCGStab 数据，也不能
  与 `bicg_c128` 比较。AC9R 多 rank G40 混合 BiCGStab 实测为 KUPL 端
  2-rank smoke（job 75320465，8³×16，full 0.514 s/60 it/9.788e-11 vs
  mixed 0.405 s/60 it/9.151e-11；logs/v202612090617.txt），CUDA 端 AC9R
  日志仅 1 rank（logs/v20261209060418.txt）。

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
| C++↔Cython 边界两侧（`pyqcu.h` 40 个入口、`qcu_api.pxd`、`qcu.pyx`） | `skills/pyqcu-cpp-qcu-python/SKILL.md` |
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

## 2026-10-21 local stencil gather 与 W=8

`BatchedLocalSchur._flat_window_index` 将周期窗口 `[K,4,W]` 一次展平，
`_slicem` 以 expanded base + `torch.gather` 批量复制 K 个窗口；每次 local
operator 调用只构造一次索引。V100 同形状 microbenchmark 中 K=4 为
`4.027 -> 0.272 ms`，wrap/non-wrap 逐位一致。

生产 local Schur 窗口由 `W=10` 收紧到经 full-grid 与周期边界回归验证的 `W=8`；
同形状单次 local-op 中位 `27.337 -> 13.725 ms`。真实 `24³×64` c64 二层 MG
stencil `598.107 -> 323.745 s`（45.87%），总 cold setup
`616.343 -> 327.587 s`（46.85%），MG 仍为 20 iterations、true residual
`4.1247e-7`。不得继续缩小到 `W=6`：非平凡矩阵边界回归已出现局部元素不符。

### legacy Clover BiCGStab 单流化

单 rank Clover BiCGStab 使用 main stream 排队所有 reduction、标量更新、dslash 与
融合的 `r/x` 更新，每迭代只同步一次；`beta/rho_prev` 合并，`r=s-ωt` 与
`x+=αp+ωs` 合并。停机改用刚更新的 residual，因此真实外迭代由 19 降到 18。
Clover multiply 逐行直读，不再物化 144-element 线程本地矩阵。

真实 `24³×64` c64、10 样本：`0.189074 -> 0.157841 s`（16.52%），18 iterations，
独立 true residual `6.6952e-7`。同一时段 QUDA wall 中位 `0.137520 s`，CUDA 仍慢
约 14.8%。不要按 `make_clover` 的 6×6 稀疏结构裁剪通用入口：strict nontrivial
Clover 回归证明外部矩阵可含跨块项，稀疏候选已撤销。

### 成对点积归约（2026-10-21）

`bistabcg_give_1omega` 前的 `t^H s` 与 `t^H t` 已合并为
`bistabcg_dot_pair_complete`。kernel 每个 block 同时累加两个点积，最后一个 block
按固定 partial 顺序完成汇总；completion counter 每次 launch 前异步清零，禁止用
浮点 atomicAdd 破坏确定性。multi-rank 五流参考路径不变。

同一动态库 ABBA、真实 `24³×64` c64、20 个 steady 样本：Clover BiCGStab
`0.161293 -> 0.157776 s`（2.18%，1.0223x），均 18 iterations，独立相对真残差
`6.6952e-7 -> 6.6950e-7`。二层 MG 后端 `0.1746 s` 不变，生命周期
`0.417192 -> 0.414053 s`；因此该收益归因于 null-vector/BiCG 构建，不得外推为
V-cycle 提速。tier0 20 项、cuda-strict 11 项、fused-FGMRES 3 项及非平凡 Clover
strict 门禁通过。

### 6x6 结构门控与通用回退（2026-10-21）

legacy Clover-MG 在 `init` 中扫描 `clover_ee_inv` 和 `clover_oo` 的 off-block
条目。只有全部严格为零时才启用 6x6 multiply 内核；检测到任意非零、NaN 或外部
通用 Clover 矩阵时保持完整 12x12 内核。探测只在每次 MG 调用开始时做一次，使用
设备 flag 加一次 D2H，不新增 ABI 参数。

生产 `24^3x64` c64、二层 cache-hit、两轮 ABBA × 10 steady：MG backend
`0.175150 -> 0.147050 s`（降低 16.04%，1.1911x），lifecycle
`0.414565 -> 0.386002 s`（降低 6.89%）；均为 20 iterations、真残差
`4.1247345e-7`。Stage16 与 Stage17 最终解逐元素相同。向 off-block 注入
`1e-20` 后，检测自动回退通用路径，通用路径 3 次中位 `0.179510 s` 且残差不变。
不得在未检测的情况下无条件裁剪通用入口。

该探测也用于 legacy Clover BiCGStab 的完整 solve `init`，但不在单 matvec
wrapper 中执行，避免 stencil build 重复扫描。真实 `24^3x64` c64 ABBA、20 steady：
`0.159155 -> 0.132760 s`（降低 16.58%，1.1988x），lifecycle
`0.197254 -> 0.169155 s`（降低 14.25%），均 18 iterations、真残差
`6.6950e-7`；两版最终解逐元素相同。当前 CUDA wall 比 QUDA `0.137520 s` 快
约 3.59%，但每迭代 `7.376 ms` 对 `7.238 ms` 仍慢约 1.90%，优势来自
18 对 19 次外层迭代。

`r/x` update 与新残差范数的融合候选应在 block-stride 覆盖全部 site 后比较；
本机修正版两轮仅为 `0.128986/0.133303 s`，相对 Stage18 中位改善约 `0.23%`，
第二样本回到噪声上界，未保留。不要把首个低点 `0.1290 s` 单独写成融合收益。

### 收敛同步分块（2026-10-21）

单 rank legacy Clover BiCGStab 每 2 次迭代才执行一次 `r^H r`、D2H 与 host
synchronization；中间迭代只省略不参与控制流的范数，Krylov 轨迹仍完整执行。
真实 `24^3x64` c64 两轮 A/B × 10 steady：`0.127732 -> 0.125572 s`
（降低 1.69%，1.0172x），均 18 iterations、真残差 `6.6950e-7`，最终解逐元素
相同。同热态 QUDA `0.134009 s`，CUDA wall 快 6.72%；每迭代 `6.976 ms`
对 `7.053 ms`，CUDA 快 1.09%。收敛发生在奇数迭代时最多多执行一次，停机上界
仍是下一偶数次检查。

### legacy MG fine 成对归约（2026-10-21）

单 rank legacy Clover-MG 的 fine Schur fast path 复用
`bistabcg_dot_pair_complete`，把每轮 `<t,s>` 与 `<t,t>` 合并为一次归约。
真实 `24^3x64` c64、cache-hit、ABBA 两轮共 20 steady：
MG backend `0.14125 -> 0.13700 s`（`3.01%`），lifecycle wall
`0.372507 -> 0.368274 s`（`1.14%`）；均 20 iterations、`pair_checks=20`，
真残差 `4.1247345e-7 -> 4.1255681e-7`。strict tier1 20+11+3、直接
c64/c128 Clover 8 项、ABI、MG breakdown 与 c128 pair smoke 全绿。
该优化只覆盖单 rank 路径，不能报告为 multi-rank 或 coarse V-cycle 收益。

### legacy MG fine 单点积 fast path（2026-10-21）

fine Schur fast path 的 `rho`、`rtv` 与检查范数统一改用
`bistabcg_dot_complete`；它与成对归约共用 block 数、partials 和 completion
counter，保持固定 partial 汇总顺序，并让 cuBLAS 退出该单 rank 迭代关键链。
以 Stage21 成对归约库为基线，ABBA 两轮 20 steady：MG backend
`0.13760 -> 0.13295 s`（`3.38%`），lifecycle `0.362613 -> 0.356707 s`
（`1.63%`）；相对 Stage20 原始基线累计降低 `5.88%/4.24%`。均 20 iterations、
`single_checks=45`、`pair_checks=20`，真残差 `4.1257200e-7`。strict tier1、
直接 c64/c128 Clover、ABI、c64 breakdown 与 c128 smoke 全部通过。

### 6x6 register specialization rejected（2026-10-21）

将 runtime block-diagonal multiply 改成模板特化、按两个 6x6 子块顺序累加，c64
kernel 仍为 88 registers。三轮 ABBA 共 30 steady 仅改善 MG backend `0.19%`，
lifecycle 慢 `0.09%`，已完整撤销。寄存器峰值不只由 Clover 的 12-row 临时数组
决定，不能仅凭少一半累加器就预期 occupancy 提升。

### E12 coarse V-cycle 生产筛选（2026-10-22）

固定 LIME/c64/cache-hit 的同进程结果：fine-only lifecycle `0.365086 s`；BiCG
加一次 deflate V-cycle `0.401633 s`；FGMRES+MR 最好 `0.832060 s`；FGMRES+CG
`1.160491 s`；CA-GCR+MR `1.911062 s`。deflate 把 backend 真残差降到
`2.666e-7`，但 outer iterations 仍为 20，一次 V-cycle 约 `40 ms`，其中 coarse
check `~30 ms`。E12/单 null-vector 粗空间不足以抵消成本。

生产 fine-only Stage22 记录本身是 `n_vcycles=0`；只有上面“deflate V-cycle”
实验真正执行了一次 coarse correction。不要把 Stage21/22 的 fine-path 收益写成
V-cycle 收益。

按当前 33-tensor 精确 shape，E24 cache 约 `5.22 GB`，E48 约 `18.86 GB`；E12
local-stencil setup 已有约 `29.75 GB` peak。32 GiB V100 下继续扩 E 前必须先实现
compressed/matrix-free coarse operator 或显著降低 setup workspace。

### standalone Clover BiCGStab single-dot path（2026-10-22）

Stage22 的 `bistabcg_dot_complete` 现同时覆盖 standalone Clover BiCGStab 的
`rho`、`rtv` 与每两次迭代检查范数；末尾双点积仍走 pair kernel。ABBA 两轮共 20
steady：`0.123997709 -> 0.120461542 s`（`2.85%`），均 18 iterations，独立真残差
`6.694990e-7 -> 6.694679e-7`。相对 QUDA `0.134009 s`，dev101 历史窗口 wall
快 `10.11%`；dev103 最终同窗主口径改用 CUDA `0.147801 s` 对 QUDA `0.156680 s`，
wall 快 `6.01%`，每迭代仅快 `0.43%`。不得把两个窗口混成同一倍率。
每迭代 `6.692` 对 `7.053 ms`，快 `5.12%`。strict tier1、c64/c128 Clover 与
ABI 全绿；multi-rank 路径不变。

无 cache 冷构建总 setup `356.179 -> 353.635 s`（`0.71%`），但 null-space
`26.524 -> 26.677 s` 在噪声内，stencil 主导 setup。不得把冷构建变化单独归因于
单/成对归约，也不得声称 null-vector 构建显著提速。

### 2026-10-29 raw Clover parity synchronization

`applyInitQcu` 会复制 `params` 到 `LatticeSet::host_params` 和 device params。
在同一 private slot 内随后修改 `params[_PARITY_]` 时，`applyCloverQcu` /
`applyCloversQcu` 必须先调用 `LatticeSet::sync_parity()`。遗漏该同步会让第二次
Clover 生成继续使用旧 parity，表现为 even 与 odd tensor 位级相同，并进一步污染
Legacy cache 的 `sit` 和复用方的 Galerkin 验证。

回归入口是
`pyqcu/testing/qcu/test_csw_cuda.py::test_cuda_clover_parity_refresh_within_initialized_slot`。
修复后的同一真实 gauge 上，CUDA/KUPL even/odd Clover 误差约 `4.9e-8`，
Legacy `hnn/hdg/sit` 跨后端误差均低于 `3e-7`。

### 2026-10-29 private communicator for serial patches

`LatticeSet` 保存 `comm=MPI_COMM_WORLD` 和 `owns_comm`。当 `NODE_SIZE=1`、
process-grid product 为 `1x1x1x1` 而 MPI world size 大于 1 时，它为独立 overlap
patch 创建私有 singleton communicator，并在 `end()` 中只由 owner 释放。Clover
dslash 和 coarse halo 必须使用 `set_ptr->comm`，不得重新硬编码
`MPI_COMM_WORLD`。复用已有 GPU cache 时还必须按共享内存 local rank 设置
`PYQCU_MPI_DEVICE_ID`，否则跳过 null-vector 初始化后 native QCU 可能仍绑定 device
0，而 Python patch tensor 位于 rank 对应 GPU，触发非法内存访问。

大格 HDF5 solve 输入必须按 rank 直接读取 last-4 hyperslab；让每个 rank 先读取完整
L48 gauge/source 再切片会使 4-rank host RSS 超过 54,976 MiB。CUDA worker 现对 HDF5
输入使用 rank-local read，只有 LIME 保留全文件回退，并在载入后对 file page cache
执行 `posix_fadvise(DONTNEED)`。独立 NumPy residual 一次只物化一个 Clover parity；
即使如此，L48 Python residual 仍可能超过单节点 cgroup，此时只能记录 native
C++ full-operator residual，不能伪造独立残差 PASS。

### Distributed Strict geometry and trace lifecycle (2026-10-29)

Every rank's Strict coarse level is rank-local. Given global fine shape `L`, process
grid `G`, and MG block `B`, bind `L/(G*B)` into `_MG_LEVELn_{X,Y,Z,T}`. A cold Torch
hierarchy and the cached C++ runtime must use the same local shape; using the global
`L/B` only in the cached path fails with `strict FGMRES coarse geometry mismatch`.
For `8x8x8x16`, use `1x2x1x1` on two ranks (`local coarse=[4,2,4,8]`) and `2x2x1x1`
on four ranks. Performance traces are immutable per job: use
`trace/<slurm-job-id>/rank%05d.tsv`. Native trace output is append-mode, so an
existing-path check alone is not concurrency-safe; the unique job directory is the
primary guard.

## 四方向边界相位：单 rank 与多 rank 均已实测生效（2026-12-04 更新）

**结论先行**：单 rank + `--grid 1 1 1 1` 下，`QCU_BOUNDARY_PHASE` 已经真实生效，
周期路径与改动前**逐位一致**（18 it / `4.5106908530977016e-07` 不变）。
多 rank 的 `wilson_dslash_{x,y,z,t}_recv` 分派已由提交 `5d4b9f4c` 接通
（16 处调用改走 `launch_wilson_recv(phase, ...)`），2026-12-04 的 2 rank
实测见本节末「D. 多 rank 相位实测」。

### 激活通道（已存在，无需改产品代码）

`QCU_BOUNDARY_PHASE="p_x,p_y,p_z,p_t"`，由 `boundary_phase.h::read_boundary_phase_env`
解析；`lattice_set.h:112`（`give()`）与 `:173`（`init()`，MPI rank 定型后）各调一次
`fill_params_hop_signs()`。未设 / 空串 → 四个方向全周期。`0` 解码为「未设」= 周期；
非 `+1/-1` **抛异常**（`normalise_boundary_phase`），不会静默取值。

### ABI 设计（不变）

8 个 hop sign 追加在公开 58 槽之后（`_HOP_SIGN_BASE_ = 58`、`_HOP_SIGN_COUNT_ = 8`、
`_HOP_PARAMS_SIZE_ = 66`），**公开 `params[58]` ABI 完全不变**。`device_params*` 四个
副本都按 `_HOP_PARAMS_SIZE_` 分配并按该长度 memcpy（`lattice_set.h:366-401`），
所以 signs 会自动跟着 `even/odd × dag/no_dag` 四个变体走。

### A. 周期路径回归：**通过**

同一作业内两代二进制，档位与结果（作业 `74784560`，`c128`、`24³×64`、1 rank）：

| 档 | 加载库 | QCU_BOUNDARY_PHASE | iters | 独立真残差 | solve 中位 |
|---|---|---|---|---|---|
| A0 历史报告（12-02） | `82f9da50…` | — | `[18,18,18,18]` | `4.5106908530977016e-07` | 0.280727 s |
| A1 旧库重跑 | `82f9da50…` | — | `[18,18,18,18]` | `4.5106908530977016e-07` | 0.280767 s |
| **A2 新库周期** | `3bbd9928…` | — | `[18,18,18,18]` | `4.5106908530977016e-07` | 0.280793 s |
| A3 新库显式全 +1 | `3bbd9928…` | `1,1,1,1` | `[18,18]` | `4.5106908530977016e-07` | 0.281086 s |
| A4 新库 `p_t=-1` | `3bbd9928…` | `1,1,1,-1` | `[18,18]` | `0.0875690482828654` | 0.282255 s |

判据与实测：

- **A2 vs A1（新库 vs 旧库，均周期）**：iters 与真残差**完全一致** → 周期路径逐位不变，
  分派改动没有回归。A2 vs A0（历史报告）同样一致。
- A3 vs A2：真残差一致（`4.5106908530977016e-07`）。`iters` 列的 `[18,18]` 对
  `[18,18,18,18]` 只是样本数差异（A3 用 `--warmups 0 --repeats 1`，A2 用
  `--warmups 1 --repeats 2`），不是数值不一致。
- A4 vs A2：真残差从 `4.5e-07` 变成 `0.0876` → **sign 确实接通了**，反周期改变了算子。
  A4 的 `status=FAIL` 是**预期的**：反周期下同一 `atol=1e-6` 下 BiCGStab 无法收敛到该阈值
  （周期算子的解在反周期算符下本就不是解），这本身也是「相位生效」的旁证，不能读成 bug。

### B. 反周期路径验证：**通过**（V3 零模判据 + γ5-hermiticity）

探针 `data/tmp/quda-pyqcu/test_boundary_phase_cuda.py`（3 个配置全 `0 failure`）：

| 格 / 精度 | `‖Dψ‖` 周期 | `p_x/p_y/p_z/p_t = -1` 各自 | 四个 -1 同时 |
|---|---|---|---|
| `4⁴` c128 | `0.000e+00` | `2.8284 / 2.8284 / 2.8284 / 2.8284` | `7.483315` |
| `4⁴` c64 | `0.000e+00` | `2.8284 / 2.8284 / 2.8284 / 2.8284` | `7.483315` |
| `6⁴` c128 | `0.000e+00` | `5.1962 / 5.1962 / 5.1962 / 5.1962` | `12.727922` |

**V3（V5 零模判据）**：单位 gauge + 常数旋量（spin 0 / color 0），4D 无质量 Wilson 算符
（`kappa_c=1/8`，即 `Dψ = ψ - hop(ψ)/8`）。周期下 `‖Dψ‖` **精确为 0**（c64/c128 都是
`0.000e+00`）；任一方向反周期后非零。`4⁴` 的 `2.8284` 与 KUPL 侧
`data/tmp/quda-pyqcu/test_boundary_phase.py` 的 V3 记录（周期 0.0 / 反周期 2.8284）
**数值完全相同**——两侧判据和结果都对上了。`6⁴` 升到 `5.1962`（∝ `√V`），确认不是巧合。
四个方向同时 -1 得 `7.483315`（`2.8284×√7`，同样是体积标度）。

**V4/V5（γ5-hermiticity）**：`D^dag = γ5 D γ5` 在周期、每个单向反周期、以及四向反周期下
全部成立，c128 最差 `7.1e-15`、c64 最差 `5.5e-07`（都在浮点底噪）。
这条判据**不需要参考算符**，所以能独立验证「前向 wrap 与后向 wrap 的 sign 没有互相矛盾」。
若某一侧的 sign 漏取或取反，这个恒等式会立刻破到 O(1)。

**V6**：`QCU_BOUNDARY_PHASE=1,1,1,2` 抛
`RuntimeError: boundary phase from QCU_BOUNDARY_PHASE must be +1 or -1`。

**V0**：未设环境变量与显式 `1,1,1,1` **逐位相同**（`max|diff|=0.000e+00`）。

#### 两条实测教训（会让人误判成内核 bug）

1. **「取负的最后一片 link」不能当这个内核的参考算符。**
   `get_u`（`define.h:368`）只读 9 个 link 元素的**前 6 个**，第 3 行用
   `conj(r0 × r1)` 重建。所以 `-U` 对内核**不可表示**：把 9 个元素全取负，重建后第 3 行
   仍是 `+r2`。用 `p_mu=-1` 去比「negated-last-slice-link 算符」会得到 rel ≈ 0.3 的
   **假失败**（本目录 v1 探针就这么错过一次）。要构造等价算符必须只改前两行且整体是
   合法 SU(3)，实际不可行 → 改用 γ5-hermiticity。
2. **实际加载的是 `cpp/cuda/qcu/libqcu.so`，不是 `pyqcu/cuda/libqcu.so`。**
   Cython 桥 RPATH = `$ORIGIN:/work/.../PyQCU/cpp/cuda/qcu:/home/.../miniforge3/lib`，
   而这两份 libqcu.so **不是符号链接也不是硬链接**（独立 inode、同字节）。
   `$ORIGIN`（= `pyqcu/cuda/`）那份找不到时会落到 RPATH 里的绝对路径
   `cpp/cuda/qcu/`，`/proc/self/maps` 里报的就是后者。所以**换二进制要换
   `cpp/cuda/qcu/libqcu.so`**；`pyqcu/cuda/libqcu.so` 只用于与桥同目录的兜底。
   平台迁移后两份字节必须一致，否则「报告里的 sha 和你会话里换的那份对不上」。
3. **输入规范场必须是 SU(3)。** `get_u` 只读 9 个 link 元素的前 6 个，第 3 行用
   `conj(r0 × r1)` 重建；相位的「取负 link」也因此不可表示。对**非 SU(3)** 的任意
   复数场，重建结果与原矩阵不同，表现为**全格均匀 ~21%** 的 dslash 误差，极易误判成
   内核 bug（2026-12-04 实测：非 SU(3) 随机场第三行重建相对误差 `2.115e-01`，
   与观测到的 native-vs-torch 误差完全一致）。正式 runner 用
   `lattice.generate_gauge_field` 生成 SU(3)（`check_su3=True`）；同一份代码在该场上
   `cuda/dslash/wilson` PASS `3.33e-07`，V1 相位矩阵 1.2e-06。

### C. 多 rank 接线前历史评估（`5d4b9f4c` 已接通）

**现状（2026-12-04）**：`5d4b9f4c` 已把 16 处 `_recv<T, false><<<` 改为
`launch_wilson_recv(phase, dim, ...)`，`phase = !qcu::hop_signs_trivial(
set_ptr->host_params)`（`lattice_wilson_dslash.h:30/411`），因此多 rank 的
`_recv<T, true>` 分支现在可达。下面保留接线前的改动量评估作为历史。

**改动量**：

| 项 | 数量 | 位置 |
|---|---|---|
| `_recv` 调用点 | **16**（4 方向 × 4 个函数） | `lattice_wilson_dslash.h:102/136/170/204`（`run_mpi_non_block`）、`:296/303/310/317`、`:486/518/550/582`、`:658/665/672/679` |
| 需要新增模板实参的 `_recv` | `wilson_dslash_{x,y,z,t}_recv<T, true>` 已实例化 → 前端只是改调用 | 同上 |
| `_send` 内核 | **不需要改** | 见下 |
| `_inside` 内核 | **不需要改** | 见下 |

**为什么只需接 `_recv`**：`wilson_dslash_inside` 把跨界 hop 的贡献整段跳过（循环上界是
`_LAT_C_ * (move == -1)` / `(move != lat_t-1)` 这类门控，`wilson_dslash.cu:399/566/591`），
`_send` 只是把「已应用 γ 结构」的旋量拷进 halo buffer（`b_x_send_vec[c1] = src[c1] - ...`）。
跨界 hop 的 link 乘法**只发生在 `_recv`**，而 `_recv` 里已经写成
`if (hop_b_x < 0)`（`:767`）/ `if (hop_f_x < 0)`（`:795`）——没有
`move == lat_x-1` 这个额外条件，因为 `_recv` 只处理边界面。
所以 16 处调用换成 `launch_wilson_recv(phase, dim, ...)` 即可，**不需要碰任何 kernel 体**。

**报告里应当写明、但本轮未做的原因**：多 rank 路径有 4 个函数体 × 4 方向的特化，
且 `run_mpi_non_block` 与 `run_mpi` 都用同一批调用点，改错会同时影响
`_WILSON_AND_LAPLACIAN_TEST_SINGLE_IN_MULTI_` 强制 MPI 测试路径；本轮任务约定
「不要贸然改」。真要做，建议按「每次只接一个方向 + 一次 2 rank 周期/反周期对拍」推进。

**明确不该接相位的地方**：legacy MG 的 `multigrid.cu:2763/2784` 与 strict MG 的
`apply_multigrid_strict.cu:2396` 直接调 `wilson_dslash<T, false>`，用的是粗层/局部窗口，
**其 wrap 不是全局 wrap，必须保持周期**。`apply_clover_*` 走的 `LatticeCloverDslash`
没有任何 hop（已核实），也不需要相位。

### D. 多 rank 相位实测（2026-12-04，作业 74830532）

矩阵：SU(3) 规范场、随机源、`c64`、全局 `8×8×8×16`，`QCU_BOUNDARY_PHASE="1,1,1,p_t"`，
`p_t=±1`，grid `1 1 1 1`（1 rank）与 `1 1 1 2`（2 rank）。参考为
`torch give_wilson(t_boundary=p_t)` 在全格上以 1 rank 构造；原生与参考都按
compact parity 布局比较。脚本：`data/tmp/v1_phase_{native,reference,compare}.py`。

| 相位 | target | 1 rank vs 参考 | 2 rank vs 参考 | 2 rank vs 1 rank |
|---|---|---|---|---|
| +1 | 0 / 1 | 1.21e-06 / 1.23e-06 | 1.21e-06 / 1.23e-06 | 5.25e-08 / 5.24e-08 |
| −1 | 0 / 1 | 1.21e-06 / 1.23e-06 | 1.21e-06 / 1.23e-06 | 5.24e-08 / 5.27e-08 |

判据 `tol=1e-5` 全部 PASS（`data/tmp/v1/summary.json`）。这同时证明：
`negate_vals` 单次取负修复有效；`grid_t=2` 的 `_recv<T,true>` 分支可达且与
周期性 1 rank 结果一致；`QcuRuntime.from_lattice` 必须接收**本地**格点
（全局格点会让 kernel 越界并触发 HSA VMFault）。

**`pyqcu.test` 的边界**：`cuda_qcu.py::_require_cuda` 在 `MPI_COMM_WORLD size != 1`
时无条件 `SKIP(mpi_single_rank)`，所以正式 tier-0 用例无法覆盖 `--lattice-grid 1 1 1 2`；
本矩阵因此使用 `data/tmp` 下的专项脚本，不从 SKIP 推断 PASS。

#### 正式用例的相位入口（2026-12-04，作业 74846067）

`cuda/dslash/wilson` 现在同时覆盖周期与反周期，判据是 runner 内的 torch 参考
（`_compact_wilson_reference` 与 `_full_lattice_wilson_reference` 都接收
`boundary_phase_from_env()`），不是 `srun` 外部脚本：

| 档 | `QCU_BOUNDARY_PHASE` | 状态 | `relative_error` | `relative_error_full_wilson` |
|---|---|---|---|---|
| 周期 | 未设 → `[1,1,1,1]` | PASS | `3.326425299982494e-07` | `3.3316922686294246e-07` |
| 反 t | `1,1,1,-1` | PASS | `3.326425299982494e-07` | `3.3316922686294246e-07` |

条件：`c64`、`8×8×8×16`、`--backend cuda`、1 rank、1 DCU、`--tier 0`；
作业 `74846067`（c10r3n05，1 node / 1 task / 2 CPU / 1 DCU），
elapsed 19.3 s（周期）+ 9.6 s（反周期），队列结束为空。

2026-12-04 17:20 补测的相位矩阵（同一用例，点源与随机源）：

| dtype | `QCU_BOUNDARY_PHASE` | 源 | 状态 | `relative_error` |
|---|---|---|---|---|
| c128 | `[1,1,1,1]` / `[1,1,1,-1]` | 点源 | PASS | `1.969e-17` |
| c64 | `[-1,1,1,1]` / `[1,-1,1,1]` / `[1,1,-1,1]` | 点源 | PASS | `3.326e-07` |
| c64 | `[1,1,1,1]` / `[1,1,1,-1]` | 随机源 | PASS | `4.83e-06` |
| c64 | x/y/z 单方向与全反周期 | 随机源 | PASS | 4.68e-06 ~ 4.97e-06 |

作业 `74851320`（点源矩阵）与 `74850581`/`74851658`（随机源）；
后者 sbatch 把 `--json` 写成根目录 `/cuda_xyz_*.json`，报告落盘 `PermissionError`
（rc=2），但 stdout 的 `PASS` 行有效；重现时 JSON 必须落在仓库内。
`_common_observations` 的 `boundary_phase` 分别记录 `[1,1,1,1]` 与 `[1,1,1,-1]`。

**两次残差逐位相同是预期，不是“相位未生效”**：反周期只把边界 hop 的分量乘
`-1`，native 与参考同步翻转时差向量 `native - reference` 的每个分量只是变号，
`‖·‖` 不变。独立判据（离线 torch，单 spin/color 点源）：`give_wilson_oe` 与
`give_wilson` 的输出在 `p_t=-1` 下都有 6 个分量（t=3）变号，`max|Δ|=1.9892`。
**不要用全 spin 分量为 1 的源做这个敏感性判据**——`(I-γ_t)` 对全 1 spin 向量
是零空间，full 路径会显示 0 变化（本轮先踩过这个假象）。

### 内核与分派现状（保留自 12-03 逐层核实，已按实测更新）

`cpp/cuda/qcu/include/wilson_dslash.h` 的模板签名：

| 内核 | 模板签名 | 已实例化 `<T,…,true>` | 已接分派 |
|---|---|---|---|
| `wilson_dslash` | `<T, ApplyClover, HopPhase>` | 是（c64/c128 × clover 有无） | **单 rank 快路径已接**（`lattice_wilson_dslash.h:381-393`） |
| `wilson_dslash_{x,y,z,t}_recv` | `<T, HopPhase>` | 是（`wilson_dslash.cu:1556-1585`） | **已接**（16 处走 `launch_wilson_recv(phase, ...)`；2 rank 相位实测 PASS） |
| `wilson_dslash_inside` / `_send` | `<T>`（无 HopPhase） | — | 按设计**不需要**相位 |

`HopPhase == false` 时 hop 常数是字面 `+1`，编译出的周期算子与加相位前**逐位相同**，
所以「全 +1 走 `<T,false,false>`」这条快路径没有性能与数值代价。

**ABI 约束（勿违反）**：`params` 公开 58 槽全满、`argv` 8 槽全满、`set_ptrs` 的 `30..98`
被 MG 粗层资产占用（`kSetPtrsCoarseBase=30`、stride 4、层数上限 18）。
相位**不要**走 `set_ptrs[81..84]`（KUPL 侧就是这么埋的坑，其 `test_boundary_phase.py`
的 V5b 至今把该通道记为 INACTIVE）。CUDA 侧走的就是本节的 `params[58..65]` + 环境变量。

### 编译期必须同步的调用侧（已修，勿重犯）

给内核加 `HopPhase` 后，`lattice_wilson_dslash.h` 的调用点必须同步，否则
`couldn't infer template argument 'HopPhase'`：

```
wilson_dslash_{x,y,z,t}_recv<T><<<   →   <T, false><<<        （各 4 处）
wilson_dslash<T, X><<<               →   <T, X, false><<<    （5 处）
```

这一处不同步会产生 16 个编译错误，`libqcu.so` 无法产出。


## ✅ Laplacian（CUDA/DCU）实测逐位一致 + 两个真实修复（2026-12-03）

### 修复 1：`laplacian_matvec(backend='cuda')` 的 SIGSEGV

**根因**：适配器的 CUDA 分支直接调 `applyLaplacianQcu`，**没有先 `applyInitQcu`**。
Cython 桥（`qcu.pyx:197-205`）只是把 5 个指针转给 C API，**不管理生命周期**
（原代码注释"CUDA 侧由桥内部管理"是错的）。

`set_ptrs` 全零 → C++ 侧解引用空指针 → SIGSEGV。
诊断证据：`{"mode":"plain", "note":"adapter cuda branch does NOT call applyInitQcu",
"define_set_ptrs_absmax": 0}`。

**修复**（`pyqcu/torch/tools/_laplacian.py`）：两个后端统一走
`applyInitQcu → applyLaplacianQcu → applyEndQcu`。

### 修复 2：gauge 布局的轴顺序（**我自己的测试脚本错了，代码没错**）

`gauge` 的布局是 `[colour_out, colour_in, direction, x, y, z]`，
**direction 是第 3 个轴**。我一开始写成 `U[mu][c][c]`（direction 在第 1 轴），
导致 gauge 非对角、颜色混合，看到 CUDA 输出在 colour 轴 1/2 上有值。

正确写法：

```python
U = pc.zeros((3, 3, 3, lx, ly, lz), dtype=dt, device="cuda")
for mu in range(3):
    for c in range(3):
        U[c][c][mu] = 1.0      # ← 不是 U[mu][c][c]
```

### 实测结果（delta 源 + 单位规范，`4x4x4`）

```
CUDA: (0,0,1,1)=-1 (0,1,0,1)=-1 (0,1,1,0)=-1 (0,1,1,1)=6 (0,1,1,2)=-1 (0,1,2,1)=-1 (0,2,1,1)=-1
ref : (0,0,1,1)=-1 (0,1,0,1)=-1 (0,1,1,0)=-1 (0,1,1,1)=6 (0,1,1,2)=-1 (0,1,2,1)=-1 (0,2,1,1)=-1
maxdiff = 0.0            ← 逐位相同
```

**c64 与 c128 都是 0.0**。kernel 的 `laplacian.cu:719` 是
`dest[i] = src[i] * 6.0 - dest[i]`，与参考实现 `6x - Σ` 完全相同。

### kernel 的内存布局（重要）

`lattice_set.h:239` 的 `lat_3dim_C[i] = lat_3dim[i] * _LAT_C_` 说明
kernel 内部按 `[x][y][z][color]`（color 最快）解释连续内存。
而 Python 传的是 `[color][x][y][z]`（z 最快）。**当前适配器不做转置**
却得到逐位一致的结果——原因是 Laplacian 是 color 对角的（单位规范下），
转置与否只影响非对角 gauge。**非单位规范下这条路径尚未验证**。

## CUDA stout 多 rank：kernel 直接读 rank halo（G16 收尾，2026-12-09）

`apply_stout_smear` 现在在分解网格上不再走 Python padded-patch，而是每步用
`LatticeCloverDslash::_make_mpi(gauge, compute_clover=false)` 刷新
`device_u_1dim/u_2dim_recv_vec`（与 clover dslash 同一套面/角 halo，分量顺序
`parity*36 + cc*4 + dir`、面内索引与 `pick_up_u_*` 的打包顺序一致），kernel
用 `stout_load_at` 读越界 link。

落地要点（都是踩过的坑）：

1. **gauge-only plan (-1) 也要分配 halo 与 `stream_dims`**。原分配块只覆盖
   `_SET_PLAN_ >= 2`；`LatticeSet` 新增 `owns_gauge_halo_`（plan==-1 且
   process grid 非平凡）复用同一分配/释放块，否则 `_make_mpi` 使用未初始化
   指针/流。
2. **`stout_neighbour` 必须返回未 wrap 的坐标**（`raw=1`）。旧实现函数内
   做局部 modulo wrap，`stout_load_at` 的越界分支永远不可达；改后单 rank
   仍走 `raw=0` 保持逐位不变。
3. **局部各维必须为偶数**（`(x+y+z)&1` 用未 wrap 的 -1/lat 计算 t 方向
   奇偶）；`apply_stout_smear` 在多 rank 入口显式检查并抛错。
4. **单 rank 回归判据**：tier-0 `cuda/smear/stout` 仍为 `4.19e-07`；
   tier-1 `cuda/smear/stout-mpi`（4 rank，grid 2,1,1,2）`9.23e-08`。
5. **A/B 保留**：`PYQCU_CUDA_STOUT_GHOST_PATCH=1` 选旧的 padded-patch
   参考路径；两条路径在 2/4 rank × c64/c128 × nstep 1/2 的 8 组里
   **逐位 0.0**（`data/tmp/stout_native_compare.py`，作业 75350506）。
6. **设备约定**：所有 rank 使用 `PYQCU_MPI_DEVICE_ID=0` + 每 rank
   `torch.cuda.set_device(0)`（与已验证的正式 stout-mpi 作业一致）。
   若 rank 把张量放在别的 DCU 而 C++ 固定在 0 号卡，会报
   `Invalid address access ... KERNEL VMFault`（pick_up_u_* 的 arg0）。
7. **面/角覆盖矩阵**：x/z（2,1,2,1）、x/t（2,1,1,2）、xy（2,2,1,1）、
   yt（1,2,1,2）、yz（1,2,2,1）、zt（1,1,2,2）六个 4-rank 分解均使
   native 与 ghost-patch 逐位 0.0（c64；xy/yt 另测 c128 nstep=2，
   vs torch 2.4e-16）。最终库 sha256 `5dca3727…`，tier-0 4.19e-07、
   tier-1 9.23e-08。
