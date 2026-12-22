# AGENTS.md — pyqcu.cuda

C++ CUDA 后端（`libqcu.so`）的 Cython 桥包。

DCU/DTK 复用本包的 Cython ABI，但 native 库由
`PYQCU_BUILD_BACKEND=dcu`/`install.sh dcu` 选择；运行时仍使用 ROCm PyTorch 的
`cuda` API。`pyqcu.dtk` 仍是占位，不得作为 DCU bridge 导入。

## 文件

| 文件 | 用途 |
|---|---|
| `__init__.py` | 使 `pyqcu.cuda` 成为合法 Python 包（2026-07-28 R3 增加） |
| `_paths.py` | CUDA 桥伴随 `libqcu.so` 路径解析：`$ORIGIN` 同目录/上级优先，`PYQCU_CUDA_LIB` 仅作缺伴随库时后备；供 CLI/`--selftest` 报告与实际映射校验 |
| `qcu/qcu.pyx` | Cython 扩展源码 — 包装 `pyqcu.h` 的 C 函数（`applyInitQcu`、`applyWilsonDslashQcu` 等） |
| `qcu/qcu.pxd` | Cython 声明 — `cdef extern` 块匹配 `pyqcu.h`（所有函数声明带 `nogil`） |
| `qcu/qcu_api.pxd` | pxd 别名声明（`from qcu_api cimport X as _c_X`）— pxd 声明名不得与 pyx 内 def 同名，否则被覆盖为 Python 函数 |
| `qcu/qcu.pyi` | 类型 stub（155 行）— 完整类型注解、docstring、默认值 |
| `define.py` | 参数常量（`_LAT_X_`、`_SET_PLAN_` 等）与 dtype 转换工具（`dtype()`、`epytd()`） |
| `_runtime.py` | `QcuRuntime` — 私有控制数组、空闲槽位选择、异常安全 init/end 与 getter 保留上下文 |
| `linear_operator.py` | `CudaLinearOperator` — Wilson/Clover compact-Schur 单次 apply 与原生整次 solve 适配 |
| `krylov.py` | `CudaBiCGStabDriver` / `CudaCGDriver` — 每次 solve 只调用一次原生 C++ Krylov |
| `_schur_op.py` | `CudaSchurOp` — C++ Schur 奇偶算子封装（每实例独立 params/set_ptrs 副本 + 槽位分配器，多线程安全） |
| `_multi_gpu.py` | **测试专用、显式 opt-in**：`MultiGpuMultigrid` 单进程多线程多 GPU Legacy MG 驱动（一线程一卡，单 MPI rank）；不是生产执行拓扑，也不实现单次 solve 的跨卡分域。另含 `build_schur_levels`（33-tensor 粗算子 + h5py 缓存） |
| `multigrid/` | CUDA 统一 multigrid 命名空间：`StrictMultigrid` 与 `LegacyMultigrid`，共同使用 `setup/solve/close` |
| `_logs.py` | C++ 后端收敛日志解析（2026-08-22 整合）：`parse_mg_log(path)` → (残差列表, PROF_SECTIONS ms 字典, 总迭代数)；`parse_convergence_histories(path, offset)` → (histories, 新偏移) 增量收集逐次求解的 CONVERGENCE_HISTORY；默认路径 `<repo>/logs/clover_multigrid.log` |

## 公共 API

```python
from pyqcu.cuda import qcu      # Cython 桥到 libqcu.so
from pyqcu.cuda import define   # 参数常量、dtype 工具、预构建 params/argv/set_ptrs
from pyqcu.cuda import QcuRuntime  # 简化后的生命周期安全调用入口
```

## Cython 扩展暴露的 C 函数

| 函数 | 用途 | Plan |
|---|---|---|
| `applyInitQcu` / `applyEndQcu` | 分配/释放 scratch 缓冲 | — |
| `applyWilsonDslashQcu` | Wilson dslash | 0 |
| `applyCloverDslashQcu` | Clover dslash | 2 |
| `applyWilsonBistabCgQcu` / `applyWilsonBistabCgDslashQcu` | Wilson BiStabCG 求解器 + 其 dslash | 1 |
| `applyWilsonCgQcu` / `applyWilsonCgDslashQcu` | Wilson CG 求解器 + 其 dslash | 1 |
| `applyCloverBistabCgQcu` / `applyCloverBistabCgDslashQcu` | Clover BiStabCG（需 clover_ee/oo + 逆） | 1 |
| `applyCloverQcu` / `applyCloversQcu` | 构建 Clover 项（及其逆） | 2 |
| `applyDslashQcu` | 组合 Wilson+Clover dslash | 0+2 |
| `applyLaplacianQcu` | Laplacian 算子 | -2 |
| `applyGaussGaugeQcu` | 高斯规范场生成 | -1 |
| `applyMultigridRestrictQcu` / `applyMultigridProLongQcu` | MG restrict/prolong（null 向量） | MG |
| `applyMultigridCoarseDslashQcu` | 粗网格 dslash（hopping + sitting） | MG |
| `applyCloverMultigridQcu` | 全 Clover multigrid V-cycle 求解器 | MG |

所有函数接收 `tensor.contiguous().data_ptr()` 转为 `long long` 的裸指针。

## 参数协议

- **`params`**（int32, 58）— 格点维度（`_LAT_X_`…`_LAT_XYZT_`）、网格大小（`_GRID_X_`…）、数据类型（`_DATA_TYPE_`）、迭代次数（`_MAX_ITER_`）、计划选择（`_SET_PLAN_`）、verbosity（`_VERBOSE_`）、奇偶（`_PARITY_`）、MG 层级配置（`_MG_LEVEL1_X_`…、`_MG_NUM_LEVEL_`）及 55–57 的 MG 控制项
- **`argv`**（float, 8）— `_MASS_`(0)、`_ATOL_`(1)、`_SIGMA_`(2)、各层 MG 容差(3–6)、
  `_CSW_`(7)。Clover onsite 项使用 `-kappa*csw/8`；`csw=0` 是合法的纯 Wilson 请求。
- **`set_ptrs`**（int64, 101；槽 100 为四方向边界相位掩码）— C++ 运行时管理的 scratch 指针

`define.py` 索引常量**必须**与 `cpp/cuda/qcu/include/define.h` 同步。

`define.py` 还提供预构建张量 `params`、`argv`、`set_ptrs`，由求解器代码就地修改。
新代码优先使用 `define.make_argv(...)` 与 `QcuRuntime`，避免漏写 `_CSW_` 或泄漏
`applyInitQcu/applyEndQcu` 生命周期。

`define.real_dtype(dtype)` 由 `pyqcu.cann.real_dtype()` 提供。不得恢复
`torch.dtype.to_real()` 调用，因为部分鲲鹏环境的 PyTorch 不提供该 method。

## 关键：`_SET_INDEX_` 递增

普通单操作事务必须为 `applyInitQcu → 操作 → applyEndQcu → params[_SET_INDEX_] += 1`。
`applyEndQcu` 按当前索引释放，不能先递增再 end；否则会释放空槽并泄漏刚创建的
`LatticeSet`。新代码使用 `QcuRuntime.call/operation()` 自动处理。Strict 多调用
生命周期使用固定私有槽位并在期间保持索引不变。

`set_ptrs[0:30]` 是普通 scratch，`30+` 保留给 coarse stencil；`QcuRuntime`
只在前 30 槽循环，不能把 coarse 指针误当空闲槽覆盖。

## dtype 映射

- `define.dtype(data_type)` — QCU 内部常量（`_LAT_C64_`、`_LAT_R32_` 等）→ PyTorch dtype
- `define.epytd(torch_dtype)` — PyTorch dtype → QCU 内部常量
- `define.lat_shape(params)` — 从 params 提取 `[Lt, Lz, Ly, Lx]`

## 计划选择

`_SET_PLAN_N_2_`=-2 Laplacian、`_SET_PLAN_N_1_`=-1 Gauss gauge、`_SET_PLAN0_`=0 Wilson dslash、`_SET_PLAN1_`=1 BiStabCG/CG（及其 dslash）、`_SET_PLAN2_`=2 Clover dslash。

## 调用生命周期

```python
qcu.applyInitQcu(set_ptrs, params, argv)          # 分配
# ... 在同一当前槽位上执行操作/getter ...
qcu.applyEndQcu(set_ptrs, params)                  # 释放
params[_SET_INDEX_] += 1                           # end 之后再换槽
```

## CUDA 生产拓扑与测试专用多线程驱动

- 生产拓扑固定为一个 Python 进程 = 一个 MPI rank = 一张 GPU/DCU/GPGPU。跨设备并行通过 MPI 四维格点分域；生产驱动不得在单进程内创建多设备 worker。
- `MultiGpuMultigrid` 是唯一允许的单进程多线程多 GPU 例外，仅用于显式发起的一致性、正确性或吞吐测试。导入 `pyqcu`/`pyqcu.cuda`/`pyqcu.solver` 都不会自动构造它。
- `MultiGpuMultigrid` 的每个线程执行一套完整 Legacy MG，不发生线程间格点 halo；它不能替代 MPI 多卡协同求解。

- qcu.pyx 全部桥函数：GIL 段取指针（`.contiguous().data_ptr()`）→ `with nogil` 调 C++；指针用**函数内局部 cdef 变量**（线程安全，不再用模块级共享 cdef）。
- pxd 的 cdef extern 声明必须带 `nogil` 关键字；pxd 声明名不得与 pyx 内 def 同名（用 `qcu_api.pxd` 别名 `cimport X as _c_X`，同名会被覆盖为 Python 函数导致 nogil 调用失败）。
- 每线程独立 params/argv/set_ptrs 副本 + `torch.cuda.set_device(dev_id)`（CUDA current device 线程局部）。
- 多线程测试驱动见 `_multi_gpu.py`（`MultiGpuMultigrid`，单 MPI rank）；单算子见 `_schur_op.py`（`CudaSchurOp`，线程安全不等于生产应使用多设备）。
- 一致性验证保持 `run_reference=True`；生产吞吐模式可设 `run_reference=False`，
  省去每线程 BiStabCG 参考求解和第二个普通 `LatticeSet` 初始化。worker 的
  `applyEndQcu` 必须放在 `finally` 中，失败路径不得泄漏槽位。

## 大体积平台与算法结论（2026-08-22，详见 pyqcu/testing/qcu/multigrid/benchmarks/large_volume/report.md）

- **WSL2 内核执行税 ~300µs/内核**（GPU 侧派发，与工作量无关）：细粒度多内核路径
  （逐迭代点积/标量更新）在本箱不可扩展。落地模式：CUDA Graph 段回放
  （8 迭代/段，lattice_clover_multigrid.h `coarse_graph_ensure/run`）+
  零拷贝映射内存读标量（cudaHostAllocMapped，绕开 D2H memcpyAsync）+
  守卫型标量内核（mg_give_1beta_rp 等，防 ρ→0 分裂 NaN）+ SYNC DIET
  （同流序不中途同步）。V-cycle 156→60ms。
- **nullvec 容差语义**：`solver.bistabcg` 默认绝对容差 —— give_null_vecs* 传小 tol
  在大格子上退化为精确逆→归一化噪声向量（‖Sv‖/‖v‖≈谱 RMS，粗空间无效）。
  已修为 if_rtol 相对容差（dev84_1）；诊断方法=隔离测单次校正收缩因子
  ρ_V=||r−S·P·A_c⁻¹·R·r||/||r||（Galerkin 精确粗解），ρ_V≈1 即粗空间无效。
- **16×32×32×48 m=0.05 Schur 谱为连续中等谱**（无孤立低模簇；收敛 ~0.77/iter
  几何式）——聚合粗空间/谱收缩/块 Jacobi 均无法在该格子给出 >2 真实加速比；
  历史小格子高加速比系测量口径问题（指令 9 复证）。
- **大体量 nullvec/stencil 构建**：`pyqcu/testing/qcu/multigrid/benchmarks/large_volume/main.py setup_staged`
  三阶段分进程流水线（nulls→ortho→stencil，阶段间经硬盘，指令 23 端到端实现）；
  `_probe_point_batch_local` 已加设备守卫（lonv 可驻留 CPU）。体积标度实测：
  speedup_vs_L1 随体量平坦转降（0.62@0.09× → 0.42@1.5×），大格子假设证伪。
- **nullvec batch 宽度**：`give_null_vecs_mt` 以 6 个场为目标并按实时空闲显存取较小值。
  24³×64 c64 的 12 个 null vectors 在 chunk=4/6/12 下分别约 13–15/10/48 s；
  chunk=12 峰值约 33.1 GB 且耗尽 32 GiB V100，禁止作为默认值。完整 cold setup
  中 null 阶段约 15 s，null+stencil 阶段总计时 613.230 s，反推 stencil-only 约
  598 s；后续优化应优先 stencil。
- **local stencil 窗口 gather**：`BatchedLocalSchur._slicem` 现在复用一次构造的周期
  flatten index，以 expanded base + `torch.gather` 批量复制 K 个窗口，消除逐窗口
  assignment 与 `.item()` 同步；生产 local 窗口由保守 `W=10` 收紧到经 full-grid probe
  验证的 `W=8`。24³×64 c64 生产 stencil `598.107 -> 323.745 s`（45.87%），总 cold
  setup `616.343 -> 327.587 s`（46.85%）；MG 仍为 20 iterations，真残差 `4.1247e-7`。
- **legacy Clover BiCGStab 单流热路径**：单 rank 将 reduction、标量更新、dslash 和
  融合 `r/x` 更新全部排在主 stream，每次迭代只同步一次；`beta/rho_prev` 与
  `r/x` 分别融合。Clover multiply 改为逐行直读，避免 144-element local array。
  通用入口不得假设 Clover 为两个 6×6 block；该裁剪已被 nontrivial-Clover strict
  回归否决并撤销。生产 c64 10-sample 中位 `0.189074 -> 0.157841 s`，18 iterations，
  独立 true residual `6.6952e-7`。

## 已知问题与修复（2026-08-14）

- **conftest.clover.multigrid.py 旧协议修复**（已解决）：该测试原用旧协议
  （set_ptrs base=10 3 槽/层、无 hop_diag、`level1_T = Lt//MG_GRID[3]`、E=12 粗空间）
  与 C++ 新协议（base=30 4 槽 33-tensor、粗层 T = Lt/(2·MG_GRID[3])）不符，
  2L 配置触发 illegal memory access（lattice_clover_multigrid.h:1523）或 nan。
  已重构为 `build_schur_levels`（33-tensor）+ E=48 粗空间；8x8x8x16 2L/2L_r3、
  12³×16 2L 全 PASS（残差 ~1.5e-7）。

- **P100(sm_60) 混合多卡修复**（2026-08-14，2×P100-16GB + V100-32GB 三卡实测）：
  - **C++ LatticeSet::init 不再强制 `cudaSetDevice`**（lattice_set.h）：单 MPI rank
    （多线程多卡）时跳过设备切换——线程已 `torch.cuda.set_device` 绑定本卡，
    强制切到 device 0 会让 P100 线程的内核在 V100 上写 P100 内存 → illegal
    memory access；多进程分布（comm_size>1）仍按 local rank 绑定。
  - **P100 上 torch 无 kernel image**（torch 2.10 仅 sm_70+）：`_multi_gpu.py`
    所有设备张量改用 `torch.empty`（纯 cudaMalloc）+ CPU 生成后 H2D 拷贝；
    禁用 `zeros/randn` 填充内核。C++ 后端 libqcu.so 含 sm_60 SASS，不受影响。
  - **独立问题模式粗算子构建移到 V100 主线程**：worker 内构建含 torch 运算
    （`give_null_vecs_mt`/`build_stencil_mt`）在 P100 不可行；且 worker 不得
    重新 `applyGaussGaugeQcu`（会用模块默认 _SEED_ 覆盖主线程 seed=42+tid
    预生成的规范场 → 粗算子不匹配发散）。
  - **粗算子拷贝保留引用**：`.to(dev)` 跨设备产生新张量，须持有引用再取
    `data_ptr`，否则 GC 回收后悬垂指针 → 4x4x4x8 等小格子 MG 结果 nan。
  - **cooperative launch 按当前设备查询 occupancy**（lattice_clover_multigrid.h）：
    硬编码 device 0（V100 80 SM）会让 P100 线程（56 SM）grid 超限；occupancy/
    sm_count 缓存须按设备分槽（static 数组逐设备初始化）。
  - **性能参数**：8x8x8x16 3 线程×3 卡，`num_restart=5, coarse_max_iter=15,
    coarse_tol_factor=1e5` → MG 加速比 median 2.36、min 2.18、最优 3.06
    （对比多线程 BiStabCG）；单线程 V100 基准 2.19。大格子（16³×16、
    8x16x16x32）MG 本身慢（coarse solve 开销，历史特性），用 r10。

## 2026-12-07 多 rank 进程-设备绑定与 DTK 异步释放

- `LatticeSet::init` 在多进程（`MPI_COMM_WORLD` size>1）下按 **shared-memory
  local rank**（或 `PYQCU_MPI_DEVICE_ID`）执行 `cudaSetDevice`。Python 张量必须
  在同一张卡上：把 `cuda:0` 发给所有 rank 时，rank 1 的内核在 device 1 访问
  device 0 的分配，表现为 `pick_up_u_{x,y,z,t}` VMFault（fault 地址恰为
  allocation base），对端 rank 的 MPI Isend 报 0016 只是次生错误。
  `QcuRuntime.from_lattice` 现在对 size>1 的 cuda 调用做硬校验；生产驱动先设
  `PYQCU_MPI_DEVICE_ID=local_rank` 再用 `cuda:<local_rank>`。
- DTK 的 `cudaFreeAsync` 在流仍有排队工作时可能返回 801
  `operation not supported`。MG 的 CA-GCR/FGMRES/k-cycle scratch 统一走
  `mg_release_scratch`（先 `cudaStreamSynchronize` 再 `cudaFree`，逐次检查），
  不要把未检查的 `cudaFreeAsync` 放进热路径清理。
- `run_test()`（verbose 诊断路径）末尾的 `cudaGetLastError()` 在多 rank 下可能
  读到 801：MG 自己的调用都已即时检查，该 last-error 来自 MG 之外的运行时
  组件（MPI/UCX 或 cublas 内部 HIP 调用），尚未定位到具体调用。生产 `run()`
  不消费它，不要把诊断模式的 801 当作求解失败。

## Stout smearing（`stout.py`，2026-12-09 原生 rank halo）

- `stout_smear(U, nstep, rho, support_parallel, dir_ignore, staple_convention)`
  接受完整 `[3,3,4,x,y,z,t]` gauge，内部转成 native 的奇偶压缩
  `[2,3,3,4,x,y,z,t/2]` 后调用 `applyStoutSmearQcu`；`t` 必须为偶数。
- 多 rank（`support_parallel=True` 且进程网格非 `1x1x1x1`）默认走**原生 halo**：
  每 rank 传自己的 slab 与真实 process grid，C++ `apply_stout_smear` 每步用
  `LatticeCloverDslash::_make_mpi(gauge, compute_clover=false)` 刷新
  `u_1dim/u_2dim` 面/角缓冲，kernel 的 `stout_load_at` 直接读越界 link；
  `LatticeSet` 为 gauge-only plan (-1) 在分解网格上分配这些缓冲与
  `stream_dims`（`owns_gauge_halo_`）。**不再要求 `1x1x1x1`。**
- `PYQCU_CUDA_STOUT_GHOST_PATCH=1` 选旧的 padded-patch 参考路径（按
  x→y→z→t 逐轴 `Sendrecv` `max(2, nstep)` 向上取偶个面层 + 串行 kernel）；
  两条路径在 14 组 2/4 rank × c64/c128 × nstep 1/2 中**逐位 0.0**。
- 约束：多 rank 要求 local x/y/z 为偶数、t 为偶数（`stout_neighbour` 用未 wrap
  的 -1/lat 计算 t 方向奇偶），入口显式抛错；`nstep=0` 直接 clone。
- 回归：`pyqcu/testing/qcu/conftest.stout.multi_rank.py` 与 tier-1
  `cuda/smear/stout-mpi`（4 rank 9.23e-08）；单 rank `cuda/smear/stout`
  4.19e-07。
