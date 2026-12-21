---
name: pyqcu-cpp-qcu-include
description: 当任务涉及 cpp/cuda/qcu/include、模板化 CUDA 头文件或 define.h/define.py 同步时使用。
---
# cpp/cuda/qcu/include

C++ header files for the CUDA backend. 28 templated headers containing CUDA kernel implementations (kernels are inline in headers).

CUDA/GPGPU production topology is one Python process = one MPI rank = one
device. The headers remain rank-local; cross-device coordination belongs to
MPI. `MultiGpuMultigrid` is a test-only exception. See
[`pyqcu-cuda/SKILL.md`](../pyqcu-cuda/SKILL.md#cuda-production-topology).

## Key Headers

| Header | Purpose |
|--------|---------|
| `define.h` | Parameter index constants, block size — must mirror `pyqcu/cuda/define.py` |
| `include.h` | 系统/第三方头聚合（`cuda*`/`cublas_v2`/`curand*`/`mpi.h`/`chrono`/…），被 `qcu.h:6` 首先包含 |
| `lattice_complex.h` | Complex number arithmetic on GPU |
| `lattice_set.h` | Lattice geometry, grid layout, site indexing, private singleton communicator lifecycle for serial patches |
| `lattice_cuda.h` | CUDA stream management, device utilities |
| `lattice_mpi.h` | MPI halo exchange (blocking `MPI_Sendrecv`) |
| `qcu.h` | Top-level include aggregator |
| `dslash.h` | Dslash dispatch (Wilson vs Clover) |
| `wilson_dslash.h` | Wilson dslash kernel |
| `clover_dslash.h` | Clover dslash dispatch |
| `lattice_wilson_dslash.h` | Wilson dslash implementation |
| `lattice_clover_dslash.h` | Clover dslash implementation |
| `bistabcg.h` / `cg.h` | BiCGStab and CG algorithm kernels |
| `lattice_wilson_bistabcg.h` / `lattice_wilson_cg.h` | Wilson solver wrappers |
| `lattice_clover_bistabcg.h` | Clover BiStabCG solver |
| `lattice_sap.h` | 实验性 SAP/Schwarz block smoother 原型（`sap_mask_kernel`/`sap_update_kernel`/`sap_block_minres_kernel`）；仅保留作参考/消融，**未被生产 Legacy-MG V-cycle 使用**（生产平滑器是 MR/Chebyshev + guarded coarse BiCGStab）；`sap_block_minres` 用 0.1×块内邻接的近似算符，不能未经验证用于生产。虽被 `qcu.h`/`lattice_clover_multigrid.h` 包含，不等于已接入 |
| `lattice_clover_multigrid.h` | Legacy Clover multigrid 核心（当前 7863 行，5-stream 架构）：FGMRES(10)+MR 默认外层、CA-GCR/BiCGStabL 臂、33-tensor 粗 stencil、block-subspace null、FGMRES-GATE、mixed coarse/fine64 |
| `lattice_stout.h` | CUDA/DCU stout smearing 入口与约定：`quda_staple`（共变 `U^dagger`）vs 历史 elementwise-conj，parity-compressed gauge 布局，多 rank face/corner halo，`dir_ignore` |
| `boundary_phase.h` | 四方向全局边界相位：离开全局边界的 hop 取负；8 个 hop sign 存在内部 `_HOP_PARAMS_SIZE_=66` 参数块（公开 `params` 仍 58），不占 `set_ptrs` |
| `multigrid_quda_setup.h` / `multigrid_quda_demux.h` | Tagged 33-run Galerkin 粗算子装配（`PYQCU_MG_QUDA_SETUP=1`）：tag 源、33 shift 收缩/Cholesky、设备端 demux（in-run tagged setup 默认开启：Python in-run 构建器调用期间设 `PYQCU_MG_DEMUX_GPU=1`；`PYQCU_MG_INRUN_HOST_DEMUX=1` 回退 host，cache builder 仍默认 host）；与 `multigrid.cu` 的 tagged setup 配套 |
| `lattice_multigrid.h` / `multigrid.h` | Multigrid restrict/prolong/coarse-dslash |
| `laplacian.h` / `lattice_laplacian.h` | Laplacian operator |
| `gauss_gauge.h` | Gaussian gauge field generation |

Headers correspond to `.cu` source files in `../src/` that `#include` them and instantiate the templates.

Serial overlap patches under a multi-rank world must use the owning
`LatticeSet::comm`, not `MPI_COMM_WORLD`. Clover and coarse halo paths therefore
use `set_ptr->comm`; newly added halo code must do the same. The singleton
communicator is created only for local grid product one and freed in `end()`.

## 参数与 Strict 槽位

- `define.h` 必须与 `pyqcu/cuda/define.py` 镜像：`_PARAMS_SIZE_=58` 是整个
  `params` 数组长度，`_MG_PARAMS_SIZE_=8` 是每个 coarse-level 描述块的长度。
- `params[54..57]` 依次为 `_MG_USE_OUTER_MODE_`、`_MG_USE_DEFLATE_`、`_MG_MU_PRE_`、
  `_MG_USE_INIT_GUESS_`；其中 57 是 `fermion_out` 奇半 x0 的 0/1 开关。
- Strict 的 `set_ptrs[60..79]` 按 transition 每四槽存放 `V/raw-Y/Yhat/(X,X^-1)`，
  `set_ptrs[80]` 存放持久 hierarchy；这些槽位不替代
  `params[_SET_INDEX_]` 指向的 `LatticeSet` 槽位。

## Legacy Clover MultiGrid 性能机制（2026-08-25，dev84；历史记录）

- CUDA Graph 段回放（8 迭代/段）——WSL2 ~300µs/内核执行税的对症解（成本单位是内核个数）
- 零拷贝映射内存标量传递 + 守卫标量内核（mg_give_1beta_rp / mg_give_1alpha /
  mg_give_1omega / mg_give_rx）、单块点积归约
- 粗解热启动 + r0_ref 锚定、SYNC DIET（削减冗余同步）、PROF 剖析计数开关
- `define.h` 同步项：`_MG_USE_DEFLATE_` / `_MG_MU_PRE_` /
  `_MG_USE_INIT_GUESS_` / `_PARAMS_SIZE_=58`

实测收益（V100，`pyqcu/testing/qcu/multigrid/benchmarks/large_volume/report.md`）：粗解向量开销 3246→4ms（~800×）、
V-cycle 156→60ms（2.6×）。

Strict 专用 CUDA kernel 位于 `../src/apply_multigrid_strict.cu`，不是一个额外
头文件；本目录的 `qcu.h` 提供其依赖的公共 CUDA 类型和工具。
