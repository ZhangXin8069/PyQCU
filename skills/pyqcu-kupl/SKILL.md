---
name: pyqcu-kupl
description: |
  当维护或验证 cpp/kupl/qcu、pyqcu.kupl、pyqcu/testing/kupl，处理鲲鹏/NUMA
  CPU 版 QCU，MPI+OpenMP Wilson/Clover dslash、Clover BiStabCG、csw、
  Wilson BiStabCG/CG、3D Laplacian、canonical flat ABI、MPI halo、
  rank/NUMA 绑定或 KUPL 性能基准时使用。
metadata:
  openclaw:
    emoji: 🧵
---

# pyqcu-kupl — 独立 MPI+OpenMP CPU 后端

> **Strict-MultiGrid 事实弃用（2026-12-09）**：接口保留、仅作对照/参考；调用会发出 `StrictMultigridDeprecationWarning`。除非用户强制要求动 Strict-MG，后续批次不得更新或优化它；生产使用 Legacy-MultiGrid。

> **qcu-mg outer 的 `ca-gcr` / `bicgstab*` / `cg` 事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。生产 outer 用 FGMRES。

## 执行前置

先读取工作目录 `AGENTS.md`、`cpp/kupl/qcu/AGENTS.md` 与本次触及目录的
`AGENTS.md`。该后端独立实现，不 include 或 link `cpp/cuda/qcu`。

## 文件

| 路径 | 用途 |
|---|---|
| `cpp/kupl/qcu/include/kupl/` | 扁平 ABI、`LatticeSet`、几何、CPU 运行时与算子声明 |
| `cpp/kupl/qcu/src/apply_*.cpp` | 与 CUDA QCU 对应的单入口族 C ABI 薄封装 |
| `cpp/kupl/qcu/src/backend.cpp` | `LatticeSet<Real>` 门面、参数校验与 scratch 所有权 |
| `cpp/kupl/qcu/src/lattice_*.cpp` | geometry、halo、Wilson/Clover、solver、Laplacian、Gauss、MG 分域实现 |
| `cpp/kupl/qcu/qcu.map` | 仅导出 41 个 CUDA 兼容 `*Qcu` 符号 |
| `cpp/kupl/qcu/tests/test_kupl.cpp` | c64/c128、1/2/4-rank、canonical layout 与真残差 |
| `cpp/kupl/qcu/tests/test_new_abi.py` | 独立 NumPy/ctypes 差分，覆盖新增 Wilson/Laplacian 入口 |
| `cpp/kupl/qcu/tests/test_multigrid.py` | 1/2-rank Gaussian、restrict/prolong、窄/宽 coarse halo 差分 |
| `pyqcu/testing/kupl/test_dslash_block_mpi.py` | block dslash/Schur/adjoint 的 2-rank 直接全局参考门 |
| `pyqcu/testing/kupl/test_strict.py` | strict coarse/fine MATPC、R-P、持久 V-cycle、FGMRES，1/2/4-rank 与 c64/c128 |
| `pyqcu/testing/kupl/test_legacy_mg.py` | 1/2/4-rank 递归 Clover-MG、deflate 开关、warm/cold 路径与 verify |
| `pyqcu/testing/kupl/kunpeng_runtime.py` | 实际 affinity/sysfs NUMA 探测与 HMPI/OpenMPI、CPU/内存绑定规划 |
| `pyqcu/testing/kupl/test_kunpeng_runtime.py` | 合成双 NUMA、片上内存 offset、线程容量与 CLI JSON 契约 |
| `pyqcu/testing/kupl/kupl_env.py` | MPI-free 环境报告：CPU/NUMA/cgroup、HBM 候选、KUPL 库/变量冲突、真实 MG/BiStabCG 生产命令 |
| `pyqcu/testing/kupl/test_kupl_env.py` | HBM offset/歧义/无 sysfs fail-safe、报告命名/原子写和 CLI 不导入 MPI 的契约 |
| `pyqcu/testing/kupl/test_kunpeng_mpi_binding.py` | 双 rank 实际 cpuset 非空/不重叠门；硬件不足返回 skip 77 |
| `pyqcu/testing/kupl/test_kunpeng_profile_contract.py` | 非鲲鹏主机拒绝鲲鹏 profile，rank 间 profile 不一致快速失败 |
| `pyqcu/testing/kupl/benchmark_runtime.py` | 分离 init、首次 Clover 与 RSS 的库级初始化 A/B |
| `pyqcu/testing/kupl/test_kunpeng_all.py` | 鲲鹏全配置矩阵驱动：`list/prepare/prewarm/solve/merge/run/validate` 与 94 列 CSV 台账 |
| `pyqcu/testing/kupl/submit_kunpeng_all.sh` | 按节点分组的 `#DSUB` 提交器：单任务独占整节点、`--shard-index/count`、`--dry-run` |
| `cpp/kupl/qcu/tests/test_failure_modes.py` | 非收敛与 fail-closed 入口的显式失败门 |
| `cpp/kupl/qcu/tests/benchmark_kupl.cpp` | Wilson/Clover Dslash 吞吐与 rank affinity 证据 |
| `pyqcu/testing/kupl/check_abi.py` | KUPL/CUDA C 声明与动态库 40 项导出符号一致性门 |
| `pyqcu/kupl/qcu.py` | `ctypes.CDLL(..., RTLD_LOCAL)` Python 绑定；41 个 ABI 名称均有 Python 包装 |
| `pyqcu/kupl/linear_operator.py` | `KuplLinearOperator` — compact Wilson/Clover Schur apply 与 native whole-solve adapter |
| `pyqcu/kupl/krylov.py` | `KuplBiCGStabDriver` / `KuplCGDriver` — 每次请求只调用一次 C++ solve |
| `pyqcu/kupl/multigrid/` | 统一 KUPL multigrid 入口：`LegacyMultigrid` / `StrictMultigrid`，生命周期为 `setup/solve/close` |
| `pyqcu/testing/kupl/test_kupl_python.py` | PyQCU 参考、Clover、dslash、solver 跨语言门 |
| `pyqcu/testing/simple/kupl_bistabcg.py` | 独立 NumPy 布局转换、KUPL ctypes 求解与真残差 |
| `pyqcu/testing/simple/kupl_multigrid.py` | full-site Galerkin、MG verify、独立真残差 |
| `pyqcu/testing/simple/compare_kupl_*.py` | 同 gauge/RHS 的 KUPL↔QUDA 解对照 |
| `pyqcu/testing/simple/benchmark_kupl.py` | 多次运行 C++ 算子 benchmark 并汇总中位数/MAD |

## ABI 与布局

跨 CUDA/KUPL/Torch 的公共 PyQCU 接口规范以
[`pyqcu-api/SKILL.md`](../pyqcu-api/SKILL.md#三后端统一接口强制规范) 为唯一权威源。
`KuplLinearOperator`、`KuplBiCGStabDriver`、KUPL `Multigrid` 和 `ctypes` ABI 属于后端
适配层；高层调用统一走 `Solver`/`Krylov`、`Multigrid`、`MultigridCache`。新增 KUPL
功能时保持公共参数名、控制对象和返回类型一致；不支持的能力在构造或能力检查阶段失败关闭。

同一 QCU 版本内 identity、gauge、MPI coarse geometry、dtype 和 setup provenance 一致的
Legacy/Strict cache 直接复用，包括 CUDA/Torch 生成的 canonical odd-Schur Legacy cache。
复用前执行统一 manifest 校验，命中后跳过 null-space/Galerkin setup；只有 miss、损坏或
identity 不一致时才重建。

- `params=int32[58]`、`argv=real[8]`、`set_ptrs=int64[101]`。
- `argv[7]=csw`，`kappa=1/(2*mass+8)`，Clover onsite 项
  `T=-0.125*kappa*csw*sum(sigma*F)`。
- `applyCloverQcu`/`applyCloversQcu` 返回 `A=I+T`；后者另返回 `A^-1`。
  `csw=0` 必须精确得到 identity。
- Gauge `[2,3,3,4,X,Y,Z,T/2]`、fermion `[2,4,3,X,Y,Z,T/2]`、
  Clover `[4,3,4,3,X,Y,Z,T/2]` 均为 C-order canonical 布局。
- 外部 fermion 索引必须为 `(parity*12+component)*half_sites+site`；
  外部 Clover 索引必须为 `(row*12+column)*half_sites+site`。
- MPI halo 临时缓冲可 site-major，但进入计算前必须 gather 为局部 `C[12]`，
  结果必须 scatter 回 canonical 外部布局。
- Strict public wrapper 与 raw ctypes ABI 已对齐；回归应交叉比较两条路径，
  当前同输入 L32 解相对差约 `8.3e-8`。若只验证 raw ABI，不得外推为所有公共路径可用。
- 公共 Legacy cache 使用 canonical odd-Schur、parity-compressed-time 布局，KUPL 通过
  `SET_PTRS_LEGACY_LAYOUT=1` 可直接消费 CUDA/Torch 生成的兼容 cache。KUPL 也保留
  历史 full-time cache 路径；两种布局 coarse shape 不同，必须按 manifest 校验
  identity、dtype、coarse geometry 与 layout，禁止按路径或文件大小猜测。

## 并行与绑定

- MPI 负责四维 rank 分解与 face/corner halo；rank 内只使用 OpenMP。
- `KUPL_OMP_THREADS` 显式指定正数时精确采用，不再向 2 的幂取整；未指定时
  将 OpenMP 最大值裁剪到进程初始 CPU affinity 大小。
- `KUPL_NUMA_BIND=1` 按 sysfs cpulist 分配完整 NUMA-local CPU 子集，并尝试
  `KUPL_MEMORY_POLICY=preferred|bind`；此时 MPI 必须使用 `--bind-to none` 且
  不得设置 `OMP_PROC_BIND`/`OMP_PLACES`/`GOMP_CPU_AFFINITY`/`KMP_AFFINITY`，
  否则运行时会在库绑定前压缩可见 cpuset。库会绑定实际 OpenMP team 的每个线程。
- 绑定是配置项不是调优旋钮：Clover/gauge 顺序 streaming，未绑定时页按 4K 散在多个
  NUMA 域、大页未生效、OpenMP 线程不固定；16 rank 未绑定 `196.00 s` / 绑定 `2.06 s`、
  32 rank `102.47 s` / `3.04 s`（`2236451`/`2236485`、`2236599`），迭代与残差逐位同。
  未绑定多 rank 由 `_require_kunpeng_binding` 拒绝，例外 `PYQCU_ALLOW_UNBOUND_KUPL=1`。
- `KUPL_MEMORY_NODE=local+N` 用于独立编号的片上内存 node；
  `KUPL_REQUIRE_MEMORY_BIND=1` 把 `set_mempolicy` 失败改为 fatal，
  `KUPL_TOPOLOGY_REPORT=1` 输出每 rank 的最终 cpuset/node/thread 证据。
- 生产前用 `python -B pyqcu/testing/kupl/kupl_env.py --ranks ... --threads-per-rank ...`
  生成 `logs/kupl_env-vYYYY-MM-DD-HH-MM-SS.txt`。只有 sysfs 中无 CPU 且有内存的
  NUMA 节点对每个 CPU 节点按 `distance` 唯一映射、且 offset 完全一致时才建议
  `local+N`；无候选或不唯一时只建议 `local`。`bind + require=1` 是严格 HBM
  配置，`preferred` 会回退 DDR；最终用 `numastat -p` 或 `/proc/<pid>/numa_maps`
  验证实际页分布。
- 从仓库根 `source ./env.sh` 会导出当前树优先的 `PYTHONPATH`、`PYQCU_ROOT`、
  `PYQCU_KUPL_BUILD_DIR`/`PYQCU_KUPL_LIB` 和保守 KUPL 默认值；显式调用者值优先。
  `cpp/kupl/qcu/libqcu.so` 是构建生成的稳定软链接，指向当前 build 目录中的实际
  `libqcu.so`；Python ctypes 与生产启动器都通过该路径，不直接写死 build 目录。
  批处理命令应在作业内 source，随后使用 `--kupl-lib default`，不要在外层单引号中
  直接展开 `$PYQCU_KUPL_LIB`。
- `PYQCU_KUPL_PROFILE=kunpeng|kunpeng-2numa` 会校验 Linux ARM64 与
  Kunpeng/HiSilicon CPU 标识；profile/topology/oversubscribe 开关在 rank 间必须
  一致，不一致必须在任何提前返回之前由集合归约统一失败。
- HMPI 首选调度器 `--map-by numa --bind-to numa`。HMPI 在 `--bind-to none`
  下可能让部分拓扑集合算法回退，因此库内绑定只作无调度器回退。
- 默认不设置 `OMP_PROC_BIND=close/spread`；只在稳定独占 cpuset 上做同题 A/B。
  短 OpenMP 并行区的历史回退证据禁止把该设置写成通用默认。
- Kunpeng 计算节点上显式设 `OMP_WAIT_POLICY=ACTIVE`。同节点同 lane A/B
  （`cn19650`、32r×12t、t2 lane、`preferred`、L24 c64、12 it、均 `PASS`）：
  PASSIVE `0.319600 s` → ACTIVE `0.249223 s`（`1.28×`）。原因是全局归约与
  向量更新这类小并行区的线程唤醒开销：reduce 单次约 `1.02 ms`（PASSIVE 批次
  rank 26，`0.052268 s/51`）降到约 `0.45 ms`（ACTIVE 批次 rank 17，
  `0.023190 s/51`）。每分支各 1 个样本，未做多样本中位数。
- `KUPL_FUSED_BICG_DOTS=0` 可回退 BiCGStab `(t,t)`/`(t,s)` 成对归约；
  `KUPL_HUGEPAGE=1` 只对大型内部 scratch 发 `MADV_HUGEPAGE` advice。
- Clover cache 默认要求 gauge 内容在 set 生命周期内不可变。原地改写同一地址时
  必须 `KUPL_DISABLE_CLOVER_CACHE=1`，强制刷新 gauge halo 和目标 parity inverse。
- 调度器已给 NUMA-local cpuset 时保持 `KUPL_NUMA_BIND=0`，只设线程数；多 rank 绑定须
  在 Python/NumPy 分配前完成：库内绑定在 `applyInitQcu`，不能迁移已前触页（LIME
  benchmark/MG driver 内含私有 prebind lifecycle，自定义调用方须自行保证顺序）。
  OpenMPI 可用 `--bind-to numa --map-by ppr:1:numa`。
- 全局点积/范数使用 `MPI_Allreduce`，所有 rank 必须走对称集合操作。
- 大 local-volume dslash 默认启用跨 site SIMD 内点/周期面内核；local
  `half_sites < 65536` 自动回退 scalar。`KUPL_DISABLE_BLOCK_DSLASH=1`
  可做 A/B，`KUPL_BLOCK_DSLASH_MIN_HALF_SITES` 仅用于矩形/阈值回归。
- Wilson 求解使用 `S_W=I-kappa^2 D_pq D_qp`；BiStabCG 解 `S_W`，
  CG 解 `S_W^dagger S_W`，二者迭代轨迹不同。
- 3D Laplacian 使用独立 `gauge[3,3,3,X,Y,Z]`/`field[3,X,Y,Z]` 布局与
  三方向 MPI halo，不走 parity-compressed 四维 Wilson 几何。
- 3D Laplacian **自 2026-12-08 读取四方向边界相位（G22）**：本地 wrap 在
  global last/first 站点乘 `phase_sign(dim)`；多 rank 的 deferred halo 只有
  拥有全局边界的 rank 乘符号。相位来源与 dslash 相同
  （`set_ptrs[100]` 优先、`KUPL_BOUNDARY_PHASE` 回退）。契约测试
  `pyqcu/testing/python/test_kupl_laplacian_phase.py`（5 组相位 vs torch
  参考逐位 0.0）。
- legacy Clover-MG 内部 full-site 向量在进入 `clover_full_apply` 前必须转换为
  parity-canonical，返回后再转回；direct full-site 指针会造成非平凡 κ 的静默
  错误解，近单位测试无法发现。

## 收敛判据（2026-11-14）

- **生产求解**：c64 相对 **norm** 收敛条件 `1e-6`；c128 为 `1e-9`。
  判据是 `||r|| / ||b||`（代码内部 `sqrt(norm2)`），**不是 norm²**。
- 驱动按 dtype 设默认 `ATOL`（c64 `1e-6`、c128 `1e-9`），并传
  `--strict-acceptance`：Python 报告的 PASS/FAIL 只按 `atol`，不再叠加
  dtype 地板。
- 测试/单元用例仍保留 dtype 地板（c64 `2048ε`、c128 `128ε`），用于探测
  浮点可达极限；不得把测试地板的宽松值当成生产判据。
- C++ 递推停机用 `max(atol, 4ε)·||b||`，收尾真残差门用
  `max(atol, floor)·||b||`；生产严格门由 `--strict-acceptance` 在 Python
  侧执行。若 c64 在目标格点上到不了 `1e-6`，报告必须如实标 FAIL/WARN，
  不得用地板放行。

## 求解产物协议（2026-11-14）

- **每次 solve 必须保存 `dest`**：驱动应传 `--output "$W/solution_${DTYPE}.h5"`；
  这是独立正确性/精度校验的输入，不得只写 `report.json`。
- **`src` 若原本就是被读取的文件，则跳过重复保存**；但必须把
  `SRC=<path>`、`DEST=<path>` 写入 `meta.txt`，保证后续可用
  gauge + src + dest 复算残差。
- 校验入口：把 `dest` 代入原方程 `A x = b`，用与求解器相对独立的实现
  （Torch-QCU 或 NumPy 参考）计算 `||b - A x|| / ||b||`，并与
  `report.json` 的 `final_true_residual` 对照。

## 硬件取向与 CUDA 差异（2026-11-14）

鲲鹏节点是**高带宽、低单核算力、高同步延迟**；GPU 是**高算力、强延迟隐藏**。
两侧实现不对称是有意选择，不是待统一的缺陷。改动前先读
[`references/kupl-vs-cuda-algorithms.md`](references/kupl-vs-cuda-algorithms.md)，
完整算法对照见 [`docs/kupl_vs_cuda_algorithms_20261114.md`](../../docs/kupl_vs_cuda_algorithms_20261114.md)。

- CPU 侧并行轴是 **site-lane**（c64 16 site、c128 8 site，128 B tile），
  不是 thread-per-site；gamma 先投影成 2×3 再两次 3×3（18 MAC）。
- 单节点 halo 默认共享内存窗口（`KUPL_SHM_HALO=0` 回退 MPI）；CPU 上照搬 CUDA 的
  阻塞 MPI 会多付约 0.6 ms/次 wait。
- 求解器是双容差 + 强制真残差；冷启动置零。CUDA 冷启动随机、递推残差停机，
  迭代数口径不可直接比较。
- Legacy MG 的外层与 CUDA 同构（右预条件 FGMRES(m=10)，V-cycle 只做预条件）；
  2026-11-25 删除了细层 BiCGStab 外层与周期粗修正。
- **`_MG_USE_OUTER_MODE_`(54) 接受** `_MG_MODE_FGMRES_`(1)、
  `_MG_MODE_MR_SMOOTHER_`(2)、`_MG_MODE_CHEBYSHEV_`(4)、
  `_MG_MODE_CA_GCR_`(8)、互斥 W/F/K 循环位（16/32/64）、
  `_MG_MODE_BICGSTABL_`(128，BiCGStab(2)) 以及 CUDA 的 mu_post 打包位
  （16..23，value+1）；零字按 CUDA `parse_params()` 回填
  `FGMRES|MR|post20`、`_MG_MU_PRE_=0`→0 步 pre。冲突：FGMRES/CA-GCR/
  BiCGStabL 互斥、MR/Chebyshev 互斥、W/F/K 互斥；CG(256) 仍拒绝。
  Python `LegacyMultigrid` 构造时预校验 mode 字并抛 `ValueError`，避免
  进入会 `MPI_Abort` 的 C++ 路径。细节见 `logs/v2026121421.txt`、
  `logs/v202612150001..150005.txt` 与
  [`references/kupl-vs-cuda-algorithms.md`](references/kupl-vs-cuda-algorithms.md) §2.1。
- 2026-12-07：KUPL Legacy/Strict 包装层的失败清理只释放**本次 setup 创建**的
  槽位（共享 `set_ptrs` 的第二个会话失败不会删掉第一个的 LatticeSet/hierarchy）；
  构造时校验 `params[_DATA_TYPE_]` 与 gauge dtype 一致。
- `half_sites` 跌破 65536 时 block SIMD 自动关闭；固定全局格点增加 rank 会触发，
  是多 rank 性能断崖的候选机制之一。调参必须同时记录
  `half_sites`/`grid`/`local[3]`/命中内核。
- Gauss gauge：KUPL 用确定性正态，CUDA 用 curand 均匀；同 seed 不同场。

## 构建与验证

```bash
bash cpp/kupl/qcu/make.sh --check
KUPL_ENABLE_NATIVE=OFF KUPL_ENABLE_LTO=OFF bash ./install.sh kupl
ctest --test-dir cpp/kupl/qcu/build --output-on-failure
python -m pytest -q pyqcu/testing/kupl/test_kupl_python.py
```

在 `cpp/kupl/qcu` 内可直接运行 `bash make.sh` 只构建 native 库和测试程序；
`make.sh --check` 不写文件。换 checkout 复用 `build/` 会因 `CMakeCache.txt` 钉死
源码目录而失败，见 [`docs/kupl_only_deployment.md`](../../docs/kupl_only_deployment.md) §8.1。

目标节点性能构建使用 `KUPL_ENABLE_NATIVE=ON KUPL_ENABLE_LTO=ON`；跨型号部署使用
`KUPL_ENABLE_NATIVE=OFF`。完整鲲鹏 HMPI、NUMA、大页、测试和证据模板见
[`docs/kupl_kunpeng_guide.md`](../../docs/kupl_kunpeng_guide.md)。

纯 KUPL 无 CUDA 模式必须使用 `bash install.sh kupl` 或
`PYQCU_BUILD_BACKEND=kupl`。该模式不调用 `build-nv.sh`、不要求 `nvcc`，也不创建
`pyqcu.cuda.qcu` Cython 扩展。旧版 PyTorch 的复数/实数 dtype 转换统一使用
`pyqcu.cann.real_dtype()`，禁止调用可能不存在的 `torch.dtype.to_real()`。
完整安装、测试、生产、升级和排错流程见
[`docs/kupl_only_deployment.md`](../../docs/kupl_only_deployment.md)。

UBSAN 全 MPI 回归建议使用单 OpenMP 线程：

```bash
cmake -S cpp/kupl/qcu -B cpp/kupl/qcu/build-ubsan \
  -DCMAKE_BUILD_TYPE=Debug -DKUPL_ENABLE_NATIVE=OFF \
  -DKUPL_TEST_OMP_THREADS=1 \
  -DCMAKE_CXX_FLAGS='-fsanitize=undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=undefined' \
  -DCMAKE_SHARED_LINKER_FLAGS='-fsanitize=undefined'
cmake --build cpp/kupl/qcu/build-ubsan -j
UBSAN_OPTIONS=halt_on_error=1 ctest \
  --test-dir cpp/kupl/qcu/build-ubsan --output-on-failure
```

ASAN 与 OpenMPI 的 signal handler 可能递归输出 `DEADLYSIGNAL`；先以
`KUPL_TEST_OMP_THREADS=1` 和 `ASAN_OPTIONS=...:handle_segv=0` 做单 rank 最小
复现。没有可解释栈时，不能把 ASAN 超时写成通过。

## 性能基准

### 生产算法选路

- 真正 Legacy-MG：`levels>=2`（有粗空间）、身份匹配的全局 coarse cache、
  `verify_status=0`。推荐入口 `pyqcu/testing/simple/mpi/solve_case.py`（自动构建/
  校验 cache 并算独立真残差）；`restart` 不再是修正间隔，外层固定 FGMRES(m=10)。
- 高效 BiStabCG：`levels=1`（无粗空间）、无 coarse hierarchy/cache；多 rank 生产
  也走 `simple/mpi/solve_case.py`，`kupl_bistabcg.py` 只作单 rank ABI/数值示例。
- BiStabCG 原生核心是 `lattice_solver.cpp::solve_compact_bistabcg()`；Clover
  `solve_clover()` 完成 Schur prepare/solve/reconstruct/full residual。
  `applyCloverBistabCgQcu` 是直接 ABI；`applyCloverMultigridQcu` 在没有粗空间
  （`_MG_USE_DEFLATE_==0` 或 `--mg-levels 1`）时转发到同一个 `clover_bistabcg()`。
  当前缺独立多 rank CLI，不缺算法。
- MG 稳态必须复用同一 cache，并与同 gauge/RHS、dtype、atol、rank/grid/thread 的
  BiStabCG A/B；MG 负收益时保留 BiStabCG，不得把 `levels=1` 写成 MG。
- `simple/solve_case.py` 和 `simple/mpi/solve_case.py` 都在内部启动 `mpirun`；
  外层再次运行 `mpirun` 会形成递归 MPI，直接失败。

同窗 KUPL 路径选择、LTO 结果、跨后端比较边界与当前工作区证据状态见
[`pyqcu-docs/references/extracted-guidance.md`](../pyqcu-docs/references/extracted-guidance.md#5-性能与证据解释)。

```bash
KUPL_OMP_THREADS=16 \
  cpp/kupl/qcu/build/kupl_qcu_bench \
  --lattice 16 16 16 32 --iterations 10

KUPL_BENCH_SHOW_AFFINITY=1 KUPL_OMP_THREADS=8 KUPL_NUMA_BIND=1 \
  mpirun --bind-to none --oversubscribe -np 2 \
  cpp/kupl/qcu/build/kupl_qcu_bench \
  --lattice 16 16 16 32 --grid 2 1 1 1 --iterations 10
```

不要在短 OpenMP 并行区设置 `OMP_PROC_BIND=close/spread` 和 `OMP_PLACES=cores`。
同题 A/B 曾把 `24^3x64` 从 `7.2-7.4 s` 恶化到 `65-67 s`，迭代数和残差不变；
生产绑定按本文件的 `KUPL_NUMA_BIND` / MPI 规则执行。

benchmark 的 `estimated_gflops` 分别使用 Wilson `4*12*12*8` 和
Clover 再加 onsite `12*12*8` flop/site/application 模型，不是硬件计数器。

### 鲲鹏全配置矩阵（2026-11-15）

入口 `pyqcu/testing/kupl/test_kunpeng_all.py` + `submit_kunpeng_all.sh`。矩阵为
`dtype{c64,c128} × solver{bistabcg,mg1,mg2} × lat{L24,L32} × grid{balanced,t-finest}
× ranks{16,32} × threads{9,18,36}(≤608 总线程) × shm{0,1} ×
source{ones,real1,point,random} × gauge{real,random} × seed{42,24} ×
mg-restart{5,10,20,50}`；每行写 94 列 CSV（物理参数、rank×thread、grid、cache
identity、三层残差、`*_read_mode` 与读时间、`dslash/clover GB/s`、节点频率、
`wall/builder/build_mg_cache/elapsed`）。单条用例走
`--mode run --lat 24 24 24 64 --mass -0.277 --csw 1.160920226 --dtype c64`，便于按
节点分组独立提交。列定义、结果表与 runbook 见
[`references/kupl-kunpeng-matrix-20261115.md`](references/kupl-kunpeng-matrix-20261115.md)。

- 模式 `list/prepare/prewarm/solve/merge/run/validate`；`solve --expand` 配
  `--shard-index/--shard-count` 分片。`--resume --skip-failed` 会**永久跳过**已有
  `status=FAIL` 的单元，且判重只看 `outdir/rows/*.json`（不看 `--csv`）：重跑必须
  删行、换 `--run-label` 或换 `--outdir`。
- CSV 94 列由 `CSV_COLUMNS` 决定；`append_csv` 只在空文件写表头，旧 93 列 CSV 再
  追加会整体错列（`--mode merge` 重写可修）。`rows/*.json` 走 `atomic_write_json`。
- 驱动自启 `mpirun`，故一个 `dsub` 作业必须是**一个任务独占整节点**（`-N 1 -rpn 1
  -R "cpu=ranks*threads;mem=400G" -x job`）。`-x job` 在节点被部分占用时保持
  `PENDING`，因此一作业一节点；`#DSUB -T` 单位是秒（默认 900），资源块只在
  `dsub -s` 时解析。调度细节见 `pyqcu-testing-qcu`。
- 口径：L24 c64（ones、18 it、真残差 `7.12e-07`）32r×18t t-only `0.247571 s`
  （shm1 `0.240473`）、balanced `0.349715`；L24 c128（31 it、`5.33e-11`）同配置
  `0.567444/0.475555 s` = c64 的 `1.98–2.29×`（迭代数占 `1.72×`）；L32 6 行全
  FAIL（缺一次有效运行）。16 秩主要落 `cn19650`（17/20 行）、32 秩主要落 `cn19699`
  （15/17 行），节点与 grid 共线，**不能当 scaling 曲线**（16×18 的 8 行见矩阵参考 §5）。
- L32 是**源文件**故障而非算法：32 rank 都在 `_read_local_slab` 的 `h5py.File` 抛
  `bad object header version number`。16:28 已用 `ones`/`ones_v2`（同 `9cdcfc82…f55a`、
  全 `1+0i`）换掉坏 ones；`source_..._c64.h5` 是 **random seed42**，不可当 ones 用。
- MG + `shm=1` 边界：8 格 7 PASS / 1 FAIL，唯一 FAIL 是 32 秩 balanced `2 2 2 4`
  + `restart=5` 的 `shared halo handshake timeout: publish`；同 config 独立 outdir 复测
  2/2 PASS → **1 FAIL / 2 PASS，属不稳定而非稳定失败**：不写 `known_skips.json`（只留
  `known_skips.candidate.json`，default disabled），不得整体禁 `balanced` 或 `shm1`、
  不得静默回退 `shm=0`。签名只在 `logs/*.err`，见
  [`docs/kupl_l24_c64_mg2_shm1_boundary_20261115.md`](../../docs/kupl_l24_c64_mg2_shm1_boundary_20261115.md)。
- 启动摊销：计算节点单次启动 = `MPI boot 38.993 s + import 91.716 s ≈ 130.7 s`
  （16 rank、`cn12090`；矩阵行内 import 记账 `80.8 s`）；登录节点 import 仅
  `1.0–1.3 s`。一例一进程时 `elapsed_seconds` 16 秩 ≈`100 s`、32 秩 `183–211 s`，
  而 `wall` 仅 `0.21–0.57 s`。loop 原型在同一 `mpirun` 内重复调用驱动：计算节点
  3 例同进程 `C=113.9 s`（对逐例 `3×130.7 s` 摊销 ~261 s），登录节点 3 例 `107.4 s`
  但 import 只有 1 s、摊销不可见；故障注入/`SystemExit` 不污染后续用例，RSS
  589→925 MB、wall 抖动，正式批次仍一例一进程。
- `KUPL_HDF5_MPIO_READ=1` 是集体 opt-in（rank 间不一致或 h5py 无 MPI 立即抛错）。
  本轮只做**接口检查**：conda h5py `3.7.0`/HDF5 `1.10.6`、`get_config().mpi=False`、
  无 `mpio` → per-rank 读、全批 `hdf5_mpio_read=false`（0 行 `true`）、ranked cache
  `SKIP`；**不重编译/不重装 MPI h5py，ranked cache 不列入后续计划**。cache 策略与
  identity 字段见
  [`references/kupl-kunpeng-matrix-20261115.md`](references/kupl-kunpeng-matrix-20261115.md) §8。

### 矩阵范围裁定与重测判定（2026-11-15）

- **不重测判据**：source 语义与 hash、gauge dtype 与 `gauge_canonical_sha256`、cache
  identity、`atol`、`grid/ranks/threads/shm/solver/mg_restart` 全部同口径才不重测；
  任一不同必须重跑并落新 `run_id`。据此 **31 条 PASS / L24 数据保留、不重跑**；
  L32 的 6 条 FAIL 是**首次有效运行**，不是重测。
- **放弃轴**（耗时代价过大，已有部分数据保留，**不重测/不新增**）：thread 9、seed24、
  random gauge、random 源、point 源、`mg-restart 50`；其单样本（如
  `861ac912ac3c7c42` 的 `11.437897 s`）不得进入任何性能表。保留 16×36、MG1、r10、
  L32/c128、MG+shm。
- **cache**：`--mode prepare` 只处理 `mg2`；命中看 `cache_index.json` + manifest
  identity。identity 不含 source 哈希（source 修复不失效）与 `atol/restart/deflate`；
  L32 c64 与 L24 c64 的 `gauge_file_sha256` 指到 c128 大文件，只需重签（canonical
  不变、不重跑数值），L32 c128 不重建。
- **超时只留 partial 输出**：600 s 硬超时（rc 124/137）的 cache 行可能已落盘并判
  `PASS`（`elapsed=602.2 s`），不得当作"L32 可跑"证据；solve 行无 `reports/*.json`
  一律 FAIL。输入资产按**只读**处理：不回写、不修补损坏文件，只能换名重生成并保留
  `*.corrupt-*` 备份。

### L24 单节点最优点与带宽口径（2026-11-13）

固定用例（除注明外）：L24 `24^3x64`、c64、单点源 `seed 42`、`mass=-0.277`、
`csw=1.160920226`、`atol=1e-4`、`levels=1`、`restart=0`（parity-Schur BiCGStab，
不是 multigrid）、grid `1 1 1 32`、`-R cpu=TH` 决定每 rank 线程数、
`KUPL_NUMA_BIND=1`、`preferred`、`mpirun --bind-to none --map-by ppr:2:numa`，另加
PACK6/DEDUP_PACK/`T_LOCAL_IN_PART1`/BOUNDARY_LANES/`KUPL_SKIP_FINAL_RESIDUAL`/
`OMP_WAIT_POLICY=ACTIVE`。

- 8+8 样本：`t18` + 共享 halo（单节点默认）中位 `0.154883 s` 对 `KUPL_SHM_HALO=0`
  `0.181733 s`，改善 `14.77%`、区间不重叠；机制是 wait `0.775 → 0.164 ms/次`、
  dslash 中位 `0.067483` 对 `0.093351 s`。两组均 12 it、真残差 `5.384866e-05`。
  跨节点共享窗口自动回退 MPI；最优中位距 `0.1 s` 目标约 `1.55×`。
- 全格实部 1 源 3 样本：L24 中位 `0.173362 s`（11 it、`6.756e-05`）、L32 中位
  `0.348549 s`（12 it、`6.832e-05`）；TH9/16/18 扫描两尺寸均 TH18 最优、TH36 失败
  关闭。**源不同，不得与 `0.154883 s` 算比值**。
- `KUPL_PROFILE_OPT=1`（默认关、仅计时）：rank 17 的 dslash `0.104099 s/52`、
  `828.113 MB`、`7.96 GB/s·rank`（聚合 `254.56`）；clover `0.013720 s/52`、
  `552.075 MB`、`40.24 GB/s·rank`；reduce `0.023190 s/51`；phases
  `prepare/solve/reconstruct = 0.003573/0.156956/0.002327 s`。
- 同节点 STREAM triad 探针 `18.3–20.1 GB/s·rank`（32 rank `585–643 GB/s`）：
  dslash ≈ 峰值 `40%`（计算/latency 受限），clover 更高来自 cache 复用。profiler
  字节、解析流量、STREAM、solve 级四种带宽口径不可互除（见 `pyqcu-benchmark`）。

逐用例（`t18+shm`/`t18`/`t16`/`prof4`/`base`/`c50_act`/`c50_base`）、点源重测与
TH 扫描、数据来源（远端 `data/kupl_opt_20261113/remote/<tag>/`，C 级时点证据、
未提交）见 [`references/kupl-history-2026.md`](references/kupl-history-2026.md)。

### L24 Legacy-MG cache（2026-11-14）

1-rank 构建、32 rank 复用已打通（仅限**已有预置 cache** 的场景）。cache
`data/kupl_scaling_20261114/cache_l24_parallel.h5`（+ 同名 `.json`）：
`setup_seconds=493.63817879895214`（1 rank × 18 线程、并行 stencil 默认开）、
`file_size_bytes=143,335,424`（约 `136.7 MiB`）、`status=PASS`、
`mg_grid=[2,2,2,1]`、`nv_iters=2`、lattice `[24,24,24,64]`。构建期修复（删
per-probe 全量 fill、第一步 dslash 稀疏到 `block+1-hop`、时间窗口
`min(fine,3*block+3)`）把 1-rank 的 `rc=124`（>600 s）降到 493.6 s，仍比 `30 s`
目标慢约 `16.5×`。

**容差语义**：`coarse_atol = atol × coarse_tol_factor × 3^(levels−1)`；`atol=1e-4`
× 默认 `1e4` = `1.0` → 粗层首行即“收敛”、粗层解恒 0，粗空间不贡献。因此
`atol=1e-4` 的 `0.135579–0.136258 s` 与历史“MG 快 21.8%/26%”**一律作废**
（当时是 fine BiCGStab 回退；该"修正全拒→回退"路径已于 2026-11-25 删除，
见 `logs/v20261126.txt`）。真实 MG 必须 `atol=1e-6`：32 秩 t-only `0.252589` 对
BiCGStab `0.247571 s`（±2%）；`builder_seconds`（cache 载入 `4.4–6.1 s`）不在
`wall_seconds` 内，MG 的 `iterations` 为 `None`，不得按迭代数比较。全矩阵见
[`references/kupl-kunpeng-matrix-20261115.md`](references/kupl-kunpeng-matrix-20261115.md)。

### 多 rank Legacy-MG patch 构建（2026-11-14）

**旧路径根因**：`_periodic_window(gauge_local, …)` 把 rank 局部 slab 周期平铺成
patch；4-rank `8³×16` 实测 **75%（6144/8192）站点 gauge 错误**，导致
`hnn=0.493 / hdg=0.787 / sit=0.039`。两次逐位实验（生产窗口→复现失败 cache；
真实全局窗口→复现 1-rank 参考）闭合因果。**不是 C++ slot/halo 语义问题。**

**正确算法（照抄 CUDA-QCU patch 语义）**：
- patch 每轴 `extent = local + 4*mg`（`halo=2*mg`）；
- `start = (coord*local - 2*mg) % global`；
- 若 `local + 4*mg > global` 且 `global % mg == 0`，退化为整轴（`start=0`）；
- patch 用 **serial-local `1×1×1×1`**（`node_rank=0,node_size=1`）调用单 rank
  builder，截 `coarse_center = 2*mg/step`（t 轴 `1`）的中心 block；
- patch gauge 必须来自**全局** HDF5/全局数组/slab gather，禁止局部平铺；
  保持 `patch_galerkin=True` 作为 halo 门。

**32-rank 实测（全部 `verify_status=0`）**：

| 格点 | grid | `builder_seconds` | 真残差 |
|---|---|---:|---:|
| `24³×64` | `2×2×2×4` | **24.476 s** | 4.535e-07 |
| `32³×64` | `2×2×2×4` | **53.023 s** | 4.543e-07 |
| `32³×12` | `4×2×2×2` | **11.368 s** | 4.460e-07 |

**t-only 禁用**：`grid 1 1 1 32` 时 x/y patch 退化为整轴，每 rank 建全格
（≈493 s），32 rank 仍 `rc=124`；多 rank MG 一律均衡 4D 分解。

**MG 容差语义**同 §容差语义：`atol=1e-4` → `coarse_atol=1.0`、粗空间不贡献，
**历史 `1e-4` 的 `0.128 s` 不是 MG**。同网格 1e-6 对照：BiCGStab `0.0316 s` vs
MG `0.0379 s`（MG 慢 20%，非 2.93×）；32-rank 1e-6 回读 L24 `0.519831 s`、
L32 `1.175139 s`（`2×2×2×4`）、`32³×12` `0.266999 s`（`4×2×2×2`），均
`verify_status=0`、真残差约 `4.5e-07`。

**旧分布式路径**：`StencilFrame` 的 push/pull slot 混叠、pull cell 索引、
压缩时间 hop `±1`、3 维 corner 缺失均未修；生产禁用
`KUPL_MG_STENCIL_FORCE_DISTRIBUTED=1`。

## 鲲鹏 HBM 高性能配置（2026-11-12）

L24 独占 HBM 节点实测配方：所有 rank 报告 `memory_bound=true`，`memory_node`
落在 16–31；逐用例超时用 400–600 s（16 秩端到端约 108–117 s，32 秩约 233 s，
`RC=124` 不等于死锁）。本地实测数据、DSLASH 分解与跨节点注意事项见
[`references/kupl-history-2026.md`](references/kupl-history-2026.md)，逐项数值与来源
对照见 [`references/kupl-hbm-scan-20261112-evidence.md`](references/kupl-hbm-scan-20261112-evidence.md)。

| 配置项 | 推荐值/说明 |
|---|---|
| `KUPL_NUMA_BIND=1` | 按 sysfs cpulist 绑定；MPI 必须 `--bind-to none`，不得再设 `OMP_PROC_BIND`/`OMP_PLACES` |
| `KUPL_MEMORY_POLICY=bind` | 严格 HBM 策略；`preferred` 会回退 DDR |
| `KUPL_MEMORY_NODE=local+16` | 仅当 sysfs 片上内存节点对每个 CPU 节点唯一映射时使用 |
| `KUPL_REQUIRE_MEMORY_BIND=1` | `set_mempolicy` 失败即 fatal，避免静默回退 |
| `KUPL_HUGEPAGE=1` / `KUPL_TOPOLOGY_REPORT=1` | 前者对大型内部 scratch 发 `MADV_HUGEPAGE`，后者输出每 rank cpuset/node/thread 证据 |

MPI 使用 `--map-by ppr:P:numa` 与 `--bind-to none`；`dsub` 资源参数写在命令行，或
用 `dsub -s <job>` 让 `#DSUB` 资源块生效（直接以位置参数提交时 `#DSUB` 头可能被
忽略），提交后用 `djob -ll <id>` 核对 `execNodes`。

## 当前边界

已实现 Wilson/Clover dslash、Wilson BiStabCG/CG、Clover 构造/逆、
supplied Clover dslash、Clover Schur prepare/reconstruct、Clover BiStabCG、
3D Laplacian、Gaussian gauge、legacy 递归 Clover-MG/verify（外层
FGMRES(10)、CA-GCR、BiCGStab(2)；MR/Chebyshev 平滑；V/W/F/K 循环；
cuache 语义、门控与粗层语义按 CUDA 对齐，见 logs/v202612150001..150005.txt）、
strict coarse/MATPC/R-P、持久 V-cycle 与右预条件 FGMRES。
Legacy MG 支持 c128-fine/c64-coarse `--mixed-coarse`（可用 c64 ranked
cache 驱动，多 rank verify0）与 c128 outer 的 `PYQCU_MG_FINE64=1`
c64 fine 平滑镜像；同精度 c64/c128 仍为默认。
CG 模式仍显式拒绝；LIME/HDF5 I/O 与 GPU 执行不属于 KUPL。

`levels=1`（无粗空间）走全格点 parity-Schur BiCGStab，不调用 coarse hierarchy；
c128 全格点 `24^3x64` 的 `10.282 s / 21 it` 就是该路径，不能写成 c128 coarse 性能。

## 多 RHS 共享 setup（2026-12-08，真加速路线）

KUPL 的 Legacy-MG 把**层级构建**（`build_coarse_assets` 的 null-vector +
33-stencil）与**求解**（`applyCloverMultigridQcu`）分开：构建一次，之后每个
右端项只调用 solve。这是 CPU 上唯一真实的 MRHS 加速机理——批量 dslash 在
CPU 上是 B 倍浮点，不会更快（Torch 端实测 8³×16 c128 B=4：批量 1.18 s 对
顺序 0.120 s）。

**驱动**：`pyqcu/testing/simple/kupl_mrhs.py`

```bash
env -i HOME="$HOME" PATH="$HOME/miniforge3/bin:/usr/local/bin:/usr/bin:/bin" \
  PYTHONPATH="$PWD" OMP_NUM_THREADS=4 \
  PYQCU_KUPL_LIB="$PWD/cpp/kupl/qcu/libqcu.so" \
  python3 pyqcu/testing/simple/kupl_mrhs.py \
    --lat 8 8 8 16 --mass 0.05 --batch 4 --levels 2 --dof 12 24 --atol 1e-6
```

流程（单 rank）：

1. `make_params` → `applyInitQcu` → `applyCloversQcu`（parity 0/1）→
   `applyEndQcu`，并**递增 `SET_INDEX`**（`set_ptrs[idx]=0; idx+=1`）。
2. `build_coarse_assets(..., gauge_parity=gauge, clover_assets=clovers,
   boundary_phase=(1,1,1,-1))` → **资产数组**。
3. `configure_mg(params, argv, set_ptrs, ...)` 把资产指针写进 `set_ptrs`。
4. `LegacyMultigrid(...).setup()` → `params[SET_PLAN]=PLAN_SOLVER`。
5. 每个源一次 `solver.solve(rhs)`；最后 `solver.close()`。

**实测（8³×16 c128、mass 0.05、levels=2、dof 12/24、B=4，登录节点）**：
setup 15.1 s；共享求解 8.6–9.6 s/源，总 36.6–51.8 s；每源重建 14.1–21.1 s/源，
总 68.0–82.7 s → **1.60–1.86×**（登录节点）；c06r2n07 独占 4 CPU +
NUMA 绑定时测得 **2.66×**；独立 `relative_full_residual` 全部 ≤9.9e-7。
共享与独立重建的解差 ~5e-5（重建时层级 RNG 状态推进，预条件器略有不同；
残差都过门），这与 Torch 端逐位相同不同。
粗层 BiCGStab 未收敛不再 `MPI_Abort`（2026-12-08）：非有限解→零粗修正，
有限未达标→保留部分修正，均打印 WARNING；最终由外层与独立真残差判定。
6³×12 cross-check 两次 PASS，4⁴×8 + dof 12/2 亦 PASS。

**两个必须遵守的坑**：

1. `KUPL_BOUNDARY_PHASE` 必须在**第一次 QCU 调用前**设置。后端在
   `applyInitQcu` 建几何时读取它；事后设置会得到“细层周期、粗层反周期”
   的错配，粗层 BiCGStab 发散。
2. `build_coarse_assets` 返回的 NumPy 资产数组必须在求解期间**保持存活**
   （返回值或挂到对象上）。`configure_mg` 只写裸指针；数组被 GC 后 C++ 读
   悬空指针，实测在 `applyCloverMultigridQcu` 内 SIGSEGV。

**交叉验证状态**：KUPL 独立残差 PASS；尚未与 Torch 在**同一 gauge/源**上
逐项对照，按 `pyqcu-three-backend-parity` 标记为 **未交叉验证**。
下一步：给两个驱动加 `--gauge-file/--source-file`，同输入对比解与残差。

## mu_post 后平滑（G15，2026-12-08）

KUPL 现在接受 CUDA 的 `_MG_USE_OUTER_MODE_` 编码：**bits 16..23 = 值+1**
（0=未设置），`mg_mu_post()` 读取它（环境变量 `PYQCU_MG_MU_POST` 仅作回退），
在预条件器的粗修正之后按 `r = in - A x` 做 N 步 MR 后平滑。CLI：

```bash
python pyqcu/testing/simple/kupl_multigrid.py ... --levels 2 --outer fgmres --mu-post 8
```

实测（8³×16 c64、levels=2、dof 12/24、同 gauge；墙钟为纯求解）：

| mu_post | wall (s) | 真残差 |
|---|---|---|
| 0 | 7.57 | 4.16e-7 |
| 4 | 4.01 | 2.87e-7 |
| 8 | 3.06–3.50 | 5.9e-7 |
| 32 | 3.04 | 1.32e-7 |

**推荐 `--mu-post 8`（~2.4×）或 32（残差更低）**；默认 0 保持旧行为。
C++ `tests/test_mg_arithmetic.cpp` 已加 mode-bit 用例，`kupl_qcu_tests` PASS。

## 真混合精度 Clover BiCGStab（G40，2026-12-09）

KUPL 原生 `applyCloverBistabCgQcu` 现在支持**单次求解内**的逐精度混合（不是
两段式 c64 预解 + c128 热启动）：

- **c64**：Krylov 递推向量 `r/rhat/p/v/t` 与 Schur 补 matvec。算子用 c64 镜像
  的 gauge / `clover[parity]` / `inverse[1-parity]`，走已有的
  `LatticeSet<float>` 代码路径（dslash、clover onsite、halo、OpenMP 分块），
  不是第二套 kernel。
- **c128**：解 `x`（每次迭代 `x += alpha p + omega r`，乘积在 double 形成）与
  reliable update 的真残差 `r = b - S_c128 x`。
- 标量与归约都用 **double** 累加（QUDA BiCGstab 的 scalar 也是 double）。
- reliable update 照 `quda/lib/inv_bicgstab_quda.cpp` 非 pipeline 路径：
  `rNorm < delta*maxrr` 时用 c128 重算真残差并替换递推残差、重置
  `maxrr/maxrx`，然后用同一 `x` 继续；默认 `delta=0.1`（QUDA
  `reliable_delta` 默认）。最终仍用 c128 Schur 真残差和全场真残差 fail-closed。

开关（ABI 不变：58 int params / 8 argv / 101 set_ptrs）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `KUPL_CLOVER_MIXED` | 未设置=关 | 显式启用；`0/false/no/off` 也关闭。关闭时 c128 路径与改动前等价（仅日志多 `mixed=0`），c64 求解忽略该开关 |
| `KUPL_CLOVER_MIXED_DELTA` | `0.1` | reliable update 阈值；越小更新越少（0.01 = 每两阶） |

实现：`cpp/kupl/qcu/src/lattice_solver.cpp` 的 `mixed_clover_enabled()` /
`ensure_mixed_precision_state()` / `solve_clover_mixed()`；c64 镜像
`LatticeSet<float>` 在首次混合求解时惰性构建；`backend.cpp` 保存 101 项
`set_ptrs` 表副本，使镜像集合同样读到边界相位字（`set_ptrs[100]`）。

驱动：

```bash
python -m pyqcu.testing.simple.benchmark_kupl_lime_mpi \
  --gauge <LIME/H5> --source <point.h5> --lat 24 24 24 64 --dtype c128 \
  --mass -0.277 --csw 1.160920226 --atol 1e-9 --t-boundary -1 \
  --threads 4 --warmups 1 --repeats 3 --mixed-precision \
  --export-solution data/tmp/g40/mixed_c128_l24_solution.h5
```

`--t-boundary/--boundary-phase` 同时写 `set_ptrs[100]` 并传给独立真残差的
torch 算符；两处必须一致，否则独立残差会假失败（2026-12-09 实测：只给 KUPL
反周期而 torch 用周期，L24 独立残差 0.31，求解本身正确）。

**实测（2026-12-09，作业 75319643，c10r3n00；1 rank × 4 OMP，
`KUPL_NUMA_BIND=0`；L24 24³×64 真实 LIME、点源 [0,0,0,0]、t 反周期、
c128、atol 1e-9、库 sha256 `946b04f3…`）**：

| 档 | iters | 独立真残差 | steady median (min/max) | 相对全 c128 |
|---|---|---|---|---|
| 全 c128（混合关） | 31 | 6.083e-11 | 42.080 s（42.045/42.085） | 1.000× |
| 混合 c128（delta 0.1） | 31 | 4.103e-11 | 31.795 s（31.748/31.839） | **0.756×（1.32× 加速）** |

混合解与全 c128 解相对差 **9.55e-11**；迭代数不变（31 vs 31）；峰值 RSS
10,967,024 KiB（10.46 GiB，14 GB 配额内）。注意该节点当时 CPUAlloc=20/32，绝对值比空闲节点
慢约 1.7×（同库同输入在 c06r2n07 全 c128 为 24.74 s）；**加速比取自同一
作业内相邻两档**，clover setup 两档均为 3.43 s，说明负载稳定。

8³×16 c128 正确性（登录节点，仅正确性；墙钟受共享登录节点负载影响不可比）：
点源/反周期 mixed vs full 解相对差 2.13e-10、独立残差 8.57e-11 vs
9.79e-11、迭代 60/60；点源/周期 1.33e-11；随机源/周期 5.27e-10、迭代 64/63。

**多 rank**：2 rank（grid 1,1,1,2）8³×16 c128 反周期冒烟 PASS（full 9.79e-11 /
mixed 9.15e-11，各 60 迭代）；KUPL 2 rank 解与 1 rank 解逐位一致（≤2.6e-16）。
排查中发现并修复的是**驱动参考算符**的相位缺陷：`give_wilson` 用
`wrap_slice_is_global()` 按 MPI 进程网格判断 wrap 是否全局，对 root-gather
后的全局场在 2 rank 时 rank 0 会跳过反周期符号（独立残差假 FAIL 0.2286）；
驱动现在先把符号乘到 gauge 副本再以平凡相位调用。**未做**：4 rank、多 rank
性能、L32/L48。默认关闭，因此生产 c128 行为不受影响。

## 反模式

- 不要用 site-major 索引读写 PyQCU 的 fermion/Clover 外部张量。
- 不要把 `applyCloverQcu` 实现为裸 `T`。
- 不要在 `KUPL_NUMA_BIND=1` 时同时让 MPI 或 OpenMP 做 CPU binding。
- 不要用进程当前 cpuset 覆盖显式 `KUPL_OMP_THREADS`；OpenMP runtime 可能已把
  master thread 临时绑定到单核。
- 不要让 MPI 集合调用依赖 rank 的提前返回。
- 不要把 clover 的 `40.24 GB/s·rank` 与 STREAM triad 探针峰值直接比较：clover 有
  cache 复用、探针不命中缓存；也不要跨层相除（见 `pyqcu-benchmark` 带宽四级口径）。
- 不要把旧 `KUPL_PROFILE_DSLASH` 的 halo/wait/boundary 分解当作生产 split-boundary
  路径的分解（旧实现用 `!profile` 跳过该路径）。生产路径就地计时：作业 `2114720`
  rank 0 为 halo `0.007918`、interior `0.018824`、wait `0.022757`、
  boundary `0.008081 s`（28 次），wait 仍占约 40%。
- 不要用单一节点的绝对值跨节点外推：同为 PASSIVE 基线，`cn19650` `0.319600 s` 对
  `cn19699` `0.266416 s`（约 `20%`），硬件/负载/cpuset 未逐项对齐，只能作上界。
- 不要据单次样本宣称 `-ffast-math` 或 block-dslash 加速：cn19699 同 lane 上
  `0.204288 s` 对 `0.207077 s`（约 1.4%）、cn19650 `0.244864 s` 对
  `0.249223 s`（约 1.8%）均在噪声级。
- 不要用 `wrapped_site = site` 处理多 block 的 +z 周期；z-block 累加必须给
  内点/上界 wrap 传目标 lane 偏移；时间 backward gauge 在 backward 远端时
  取 halo。
- 真实 MG（`levels=2`）多 rank 仍必须预置全局 `--coarse-cache`；`kupl_multigrid.py`
  的多 rank 导出仍以 `multi-rank coarse-cache export is not implemented` 拒绝。
  1-rank 构建的 L24 cache 已被 32 rank 复用（`setup_seconds=493.63817879895214`、
  `143,335,424 B`），但 cache 构建仍 `493.6 s`（>30 s 目标）且 L32 因源文件不可读
  没有可复用 cache。早前作业 2112385 的 25 分钟 `dkill` 属旧构建器失败，不是算法
  结论。

## 历史性能与运行时证据

2026-10 至 2026-11 的 cache builder、Clover 6×6、rank scaling、鲲鹏运行时、HMPI 记录见
[`references/kupl-history-2026.md`](references/kupl-history-2026.md)；与 CUDA 的算法取向
对照与“不可照搬”清单见
[`references/kupl-vs-cuda-algorithms.md`](references/kupl-vs-cuda-algorithms.md)；节点
频率/拓扑核验记录见 [`docs/kupl_kunpeng_node_survey_20261114.md`](../../docs/kupl_kunpeng_node_survey_20261114.md)。

## 2026-12-04 stout MPI 复核（当前库）

- `pyqcu/testing/kupl/test_stout_mpi.py` 必须让 `PYQCU_PROCESS_GRID` 与 `--grid` 一致
  （脚本 docstring 已写明）。只给 `--grid` 而库默认分解不同（2 rank `[1,1,1,2]`、
  4 rank `[1,1,2,2]`）会报
  `library process grid ... does not match --grid` 并段错误；这是运行配置，不是
  stout/库缺陷。
- 当前 `cpp/kupl/qcu/build/libqcu.so.0.1.0`，8³×16、dir_ignore=4：
  c64/c128 × 1/2/4 rank 全部 `PASS`；2/4 rank 与 1 rank **逐位一致**
  （`max_abs_vs_np1 = 0.0`）；torch 独立对照 `rel_vs_torch = 9.19e-8`（c64）/
  `1.63e-16`（c128）。证据 `data/tmp/kupl_stout_rerun/*_gridenv.json`。
- 进程写出 JSON 后的 `rc=139` 是 AC9R 的 MPI/UCX teardown 段错误；数值判据看 JSON
  的 `status`，不能只看 srun 退出码。

## 2026-12-04 四方向边界相位（KUPL 端实测）

- 激活：`KUPL_BOUNDARY_PHASE="p_x,p_y,p_z,p_t"`，
  `lattice_geometry.cpp::read_boundary_phase` 解析；`0` = 未设 = 周期，
  非 ±1 抛 `runtime_error`；`set_ptrs[81..84]` 通道已实现但
  `applyInitQcu` 尚未接线（INACTIVE）。
- 正式端口：`kupl/dslash/wilson` 在 `8×8×8×16`、c64、1 rank 下，周期与
  `KUPL_BOUNDARY_PHASE=1,1,1,-1` 均 PASS（`relative_error=0.0`，
  `relative_error_full_wilson=5.99e-08`）。
- 决定性探针（`4×4×4×8`，`OMP_NUM_THREADS=2`）：同进程切换 env 并新建
  runtime，native 周期/反周期输出相对差 `0.3480 / 0.3435`，两相位对 torch
  参考误差 `6.45e-08 ~ 6.60e-08` —— env 确实进入 native，且
  `make_geometry()` 每次事务重建（同进程切换有效）。
- 与 CUDA 的判据一致性：`boundary_phase_trivial()` 的 `!= 1` 与 CUDA
  `hop_signs_trivial()` 的 `< 0` 等价，因为两侧解析器都把值域钳制为 ±1
  （CUDA 额外允许 0 = 未设）。

## 表驱动边界相位（2026-12-04）与「加载了哪个库」的陷阱

### 表驱动语义

相位不再是进程级环境变量，而是 **set_ptrs 表**的一项：

- 表长度 **100 → 101**；槽位 `set_ptrs[100] = kSetPtrsBoundaryPhase`
  （Python 侧 `pyqcu.tools.SET_PTRS_BOUNDARY_PHASE_` / `SET_PTRS_SIZE`）。
- 编码：**四位符号掩码**，bit `d` 置位 ⇔ `p_d = -1`（反周期），方向序 `(x,y,z,t)`。
  `0` = 全周期，所以零表与引入相位前的算子逐位相同。
- 解码器拒绝四方向之外的位（`word & ~0xF`），避免把野指针值当相位。
- 优先级：**表非零 > `KUPL_BOUNDARY_PHASE` 环境变量 > 周期**。环境变量保留为
  兼容回退。
- 四层调用链已打通：`applyInitQcu → register_lattice_set(..., table) →
  make_lattice_set → create_lattice_set<T> → LatticeSet ctor → make_geometry`。

### 两个必须知道的实现细节

1. **`slot_key` 是槽位地址，不是表首地址。**
   `register_lattice_set` 的第一个参数是 `table + index`（注册表键，让多个 set
   共存），而相位词在**表首偏移 100** 处。把槽键当表传进去会读到越界内存，
   而且不会崩——只是相位恒为 0。正确做法是**额外传一个 `table` 参数**。

2. **`pyqcu/kupl/qcu.py` 优先加载 `pyqcu/kupl/libqcu.so`，不是源码树产物。**
   查找顺序是 `PYQCU_KUPL_LIB` → 包内 `pyqcu/kupl/libqcu.so` →
   包内 `build/libqcu.so` → 源码树 `cpp/kupl/qcu/libqcu.so`。
   改完 `cpp/kupl/qcu` 后**必须把新库拷到 `pyqcu/kupl/libqcu.so`**，否则跑的是
   旧库：`make.sh: SUCCESS`、`cpp/kupl/qcu/libqcu.so` 时间戳更新，但 Python 侧
   行为完全不变。本次实测症状是"相位词写进去了、`decode` 也对、但 dslash 输出
   逐位不变"，排查了很久。
   **判据**：`strings pyqcu/kupl/libqcu.so | grep <新符号/新字符串>`，或
   `sha256sum` 对比 `cpp/kupl/qcu/build/libqcu.so.0.1.0`。

### 验证记录

`data/tmp/phase-table/verify_kupl_table.py`（走官方 `kupl_bistabcg.make_params`
的布局）：同一 gauge/源，只改表里的相位词：

| 表相位词 | `geometry.boundary_phase` | `‖Dψ‖` |
|---|---|---|
| `0`（周期） | `{1,1,1,1}` | 315.354 |
| `8`（t 反周期） | `{1,1,1,-1}` | 314.317 |

相对差 **0.351** —— 相位真实改变了算子。

### 硬编码长度的坑

`kupl_bistabcg.py` 与 `benchmark_kupl_lime_mpi.py` 曾把 `SET_PTRS_SIZE = 100`
写死。表扩到 101 后，这些脚本既会把真实表判短，又会在写 `[100]` 时越界。
两处已改为从 `pyqcu.kupl.define._SET_PTRS_SIZE_` 导入。**新增脚本不要写死长度。**

### 两段式混合精度与 NUMA（2026-12-07 实测）

- **NUMA 绑定是性能硬前提**：无调度器/MPI 绑核时设 `KUPL_NUMA_BIND=1`
  （可加 `KUPL_MEMORY_NODE=local`），库会做进程 CPU 亲和 + 每 OpenMP 线程
  绑核 + 内存策略；此时必须清空 `OMP_PROC_BIND/OMP_PLACES/GOMP_CPU_AFFINITY/
  KMP_AFFINITY`（env.sh 在 `KUPL_NUMA_BIND=1` 时自动清，库检测到残留会
  直接报错）。16³×16 实测：5.58 → 2.74（仅绑定）→ 2.55 s（+内存策略），
  **2.04–2.19×**；1/2/4 线程扩展 8.97/4.60/2.72 s（3.30×@4）。
- **两段式（单命令）**：`kupl_two_stage.py --output ... --report ...`
  在同一进程跑 c64 预解 + c128 热启动（自动拆 `--dtype/--atol`，stage1
  报告写 `<report>.stage1.json`）。也可分两步用 `kupl_multigrid.py
  --init-guess PATH`。C++ 的
  `kUseInitialGuess`/`params[57]` 两条路径都已支持，无需改 C++）。
  16³×16/mass 0.05：c64 预解 39 次/2.55 s + c128 热启动 **29 次/2.73 s**
  （冷启动 57 次/4.95 s）。8³×16 的 c64 **levels=2 V-cycle** 预解
  （builder 11.1 s，可用 `--coarse-cache` 复用为 0.2 s）把 c128 从
  38 次降到 26 次。生产 mass −0.277 时 c64 阶段会跑满 max-iter
  （c64 全残差地板 ~2.5e-6），用 `--max-iter 300` 限深即可。
- **levels≥2 的 dtype 校验缺陷（已修）**：`kupl_bistabcg.NumpyTensor`
  原先没有 `dtype` 属性，`applyMultigridBuildNullVectorsQcu` 的
  “blocked null vectors must be complex64 ... got None” 即由此产生；
  已补 `dtype` property。KUPL 的 Legacy MG 现支持两层级 c128/c64
  `--mixed-coarse`（含 c64 cache 共享基路径，多 rank verify0）与
  `PYQCU_MG_FINE64=1` 的 c64 fine 平滑镜像；更深混合层次仍拒绝。

## 4-rank mg2 `--mixed-coarse` Galerkin 缺陷（2026-12-13 修复，12-14 HEAD 复跑确认闭合）

**状态：已闭合**。4.9e-2 是边界相位修复（`PYQCU_MG_BOUNDARY_POS`
位置判定）**之前**的状态；2026-12-13 的回归（75608475 mixed_reg 行
verify 0 / 8.580793e-13）已通过，2026-12-14 在 HEAD `b5813625` 上原样
复跑 `task3-kupl-mixed.sbatch` 的 build/mixed/plain 三行也全部 PASS
（verify_status 0、真残差 8.58e-13，作业 75747463，
`logs/v2026121403.txt` §5）。下面的失败证据链保留为历史，不要当成
未闭合项引用。回归矩阵（作业 75748375）：mg2 `--mixed-coarse` 在
1/2/4 rank 全 PASS（verify 0、真残差 8.5808e-13、wall
0.234/0.113/0.065 s）；`kupl_multigrid.py --levels` 上限 2，mg4 需走
`python -m pyqcu.test --mg-levels N --cache-dir ... --coarse-cache-level ...`
的 transition 链（`mg_transition` 探测父级 33-张量 stencil），归
H3/H4 层级链回归。

**现象（修复前）**：8³×16 c128、`--mixed-coarse`、4 rank、`--mg-grid 2` 的 verify 报
Galerkin ≈ **4.9e-2**（solve 本身收敛、真残差 8.6e-13）；1 rank 与 mg4
（生产配置）均 PASS。缺陷与分维无关（z+t `1,1,2,2` 与 t-only `1,1,1,4`
相同），且对窗口回绕/ghost 收紧/push 槽位三项修复**逐位不变**。

**已排除（2026-12-14 实测）**：
- **粗 halo 交换**：`KUPL_COARSE_HALO_DUMP=<path>`（`exchange_coarse_halo`
  Waitall 后、每进程首调一次）导出全部 **32 个分布式方向（含 24 对角）**
  的 send/recv 面；`pyqcu/testing/kupl/compare_coarse_halo.py` 做全 rank 对
  的 send(d)↔recv(d^1) 比较——**所有方向 maxabs=0.000e+00**，对端映射
  （r0↔r2 z、r0↔r1 t、r0↔r3 z+t）与 grid 完全一致。
- **pack↔read 消费**：`pack_coarse_direction` 的 HALO_PACK 打印与
  `neighbor_view` 的 HALO_READ 打印值逐项吻合（(1,0) 是两 rank 在 t=0
  角点的同一输入值，非错位）。

**剩余候选（2026-12-14 晚更新）**：现成合成 A/B 已在 4 rank 跑通
（`logs/v2026121403.txt`，作业 75746926/75746972）：
`--stage coarse` 三档 `coarse=0`、`coarse_wide≤1.79e-07`；
`--stage null` 三档 `null_galerkin=0`、`null_gram=5.96e-07`。
即 **coarse 窄/宽算术、局部 stencil 的 Galerkin 恒等、null Gram/确定性
在 4 rank 下都精确**。随后的整链复跑（本节开头，75747463）确认真实
MG 的 `--mixed-coarse` 路径同样 PASS——4.9e-2 是修复前历史，本节
不再有未闭合候选。
注意源码里有**两套 combination 编号**（各自自洽）：交换方向用
`coarse_shift_component`/`halo_direction` 的 0=(+,+) 1=(-,-)
2=(+,-) 3=(-,+)；张量系数用 `diagonal_shift` 的 0=(+,+) 1=(+,-)
2=(-,+) 3=(-,-)（与 CUDA demux 一致）。改动任何一侧前先确认属于哪套。

**运行器（已解决，勿再写 C++ harness 复刻原语）**：
`cpp/kupl/qcu/tests/test_multigrid.py --stage coarse|null` 在
`srun --mpi=pmix -n N` + `env.sh`（`OMPI_MCA_mca_base_component_path`）
下 1/2/4 rank 全部 PASS；旧「裸 python 打印前段错误」是 conda
`mpirun` + HPC-X MCA 组件混用，不是脚本问题。PASS 打印后进程在 MPI
finalize/解释器退出阶段仍会 SIGSEGV（exit 139，三档均如此），作业里
加 `|| echo "rank=$n exit=$?"` 继续；结果在打印前已算完。
`--stage null` 的 `short_time_stencil` 在 1 rank 报 9.27e+01、2/4 rank
报 0，未参与判据，含义待查。
**已闭合（2026-12-14 晚）**：真实 MG 的 `--mixed-coarse` 路径已随
整链复跑确认 PASS（`logs/v2026121403.txt` §5/§6，mg2 1/2/4 rank 全
PASS；mg4 超出 `kupl_multigrid.py --levels≤2`，归 transition 链）。

**诊断开关**（均为 env，默认关闭，用于上一轮定位）：
`KUPL_MG_STENCIL_FORCE_DISTRIBUTED=1`（1 rank 走分布式）、
`KUPL_MG_SKIP_GALERKIN=1`、`KUPL_MG_STENCIL_DUMP[_CENTER|_HOP]`、
`KUPL_DSLASH_DEBUG_SITE=1`。注意 dump 的串行/分布式两侧读值在早前会话
出现过自相矛盾（14:5x 记录），据此下结论前必须带阶段标记（build=1/0）
重新建立基线。

### 多节点（2026-12-14，已闭环）

- **跨节点 solve 曾 iterations=0（残差 4.94e-1）**：根因是环境里
  HPC-X Open MPI 4.1 的 `OPAL_PREFIX`/`OMPI_MCA_pml` 污染 conda
  Open MPI 5.0.11，使 `MPI_Allreduce` 返回 `MPI_ERR_OTHER`；不是
  solver/halo/SHM（`KUPL_SHM_HALO=0` 同样失败）。修复与完整二分见
  `logs/v2026121414.txt` 与 `pyqcu-env-ac9r` 硬约束 10。
- **复验矩阵（正式 runner，L8 8³×16 点源）**：2 节点 × 2 rank
  （grid 2 1 1 1）、2 节点 × 4 rank（2 2 1 1）、1 节点 × 2/4 rank
  全 **PASS、36 it、2.15–2.24e-07**；L16 8 rank（2 2 2 1）2 节点
  **31 it / 0.629 s**、`iterations_all_ranks` 全 31；fine Wilson
  5.947 ms（单节点历史 6.4397 ms）。
- **启动方式**：作业 `--nodes=2 --ntasks=N --cpus-per-task=4
  --gres=dcu:1`。**CPU 步骤** `srun --gres=none --mpi=pmix -n N`；
  **DCU/DCU 对照步骤必须 `srun --gres=dcu:1`**（每 task 恰好一张
  设备）：`--gres=none` 会隔离步内设备 cgroup，`torch.cuda.is_available()`
  为 False；省略 gres 则把作业全部设备暴露给每个 task（CVD=0,1，
  破坏一进程一设备）。步骤 `--gres=dcu:4` 在 8-task 步骤上会被拒
  （超出单节点配额），`dcu:1` 在 2-task 步骤实测可用。1 节点步骤要
  单独 `--cpus-per-task`，否则 4×4 CPU 会超出单节点 8 CPU 配额
  （`More processors requested than permitted`）。
- **调试打印（全部 env 门控）**：`KUPL_DEBUG_SOLVE=1` 打开
  `COMM_DEBUG`（建几何时的探针 Allreduce + MPI 版本）、
  `INPUT_DEBUG`（ABI 入口指针/奇偶本地范数）、`STAGE_DEBUG`
  （bistabcg 填充前后/裸 dslash）、`SOLVE_DEBUG`（初残差/停机）；
  Python 侧同时打印 `PYQCU::KUPL::PY_INPUT_DEBUG`。
- **集合通信失败不再静默**：`global_norm2` 检查 `MPI_Allreduce`
  返回码，失败打印 `PYQCU::KUPL::MPI_ERROR`（rank/rc/错误串/
  local/comm）。任何新 collective 也应按此 fail-closed。

### 构建杠杆：`KUPL_ENABLE_NATIVE=ON`（已测，已回退）

- **结论：不要在生产构建默认开启。** L8 单 rank 的收益
  （builder −7.94%、solve −24.6%，`logs/v2026121417.txt`）不泛化到
  分布式大格：回退投影后 L16 8-rank A/B（作业 75798566）为
  builder 204.8→282.1 s、stencil 183.8→213.4 s（**+38%**）。
- AC9R 规范构建恢复 `KUPL_ENABLE_NATIVE=OFF`（通用指令集）。native
  仅保留为已测候选；若再引入，必须以 **L16/L24 8-rank** 为门，并
  注明构建类型与库 SHA256。
- 报告规范：AC9R 的 KUPL 数字必须注明构建是否 native，并与库
  SHA256、CPU 型号一起引用；不得把 native 收益外推到通用构建。

### stencil coefficient projection 的 E 折叠（已回退，负结果）

- 曾把投影改成 `(slot, component)` 外扫、E 个 out 内层独立累加
  （`720e6734`），L8 单 rank 显示 −5.31%；但 **L16 8-rank、dof 12 20
  三库二分显示 +49%**（builder 211.3→315.4 s，stencil
  183.7→271.9 s），投影+native 更差（374.1 s）。新内层对 `out` 的
  跨步 projector 访问在分布式大粗层上损失大于节省的 `schur` 重载。
- 已回退（`df3ff023`）。**教训：此类投影/内层重排的判据床必须是
  L16 8-rank（或更大）分布式构建，L8 单 rank 会给出反号结论。**

## R_hw 判据工具（2026-12-14，H0）

`pyqcu/testing/kupl/bench_hw_ratio.py`：DCU/CPU 两端跑**同一 ABI**
（多 rank 中间量对照：`--gauge-input <prefix>_rank{rank}.npz` +
`compare --ranks N`；L8 2/4 rank Wilson/Clover/Schur 全 PASS，
c64 2.9e-7–4.2e-7、c128 1e-16–6e-16，`logs/v202612150438.txt`；
coarse-wide 固定输入 DCU 复跑 c64 PASS/1.74e-6，用 `--dump-minimal`
避免 4.7 GB dump，`logs/v202612150447.txt`；E3 解向量门：L8 匹配配置
KUPL 7it/3.85e-7 vs CUDA 8it/5.47e-6，解相对差 5.27e-6，门阈值
1e-4，`logs/v202612150450.txt`）
（`applyWilsonDslashQcu`，单宇称目标、原点 spin/color 全填点源、
parity-compact gauge），`measure` 落硬件/库 SHA256/逐 rank 样本，
`judge` 计算 `R_hw=(DCU FLOP/s)/(CPU 全核 FLOP/s)` 并按
`kupl_wall ≤ cuda_wall × R_hw` 判定 wall 行（`--ratio bytes` 可换带宽）。

- L32（16³×32）c64 实测：1 DCU 551.44 GF/s（0.274 ms/call）vs
  8 rank×4 线程 CPU 23.45 GF/s（6.44 ms/call）→ **R_hw=23.52**；
  4 DCU 237.34 GF/s → **R_hw=10.12**。**wall 行必须取同 rank 数的
  比值**：4 rank 的 local 面小，0.56 ms/call 是 halo 往返，不是
  kernel 退化。
- 运行模板：CPU 侧 8 task×4 CPU（32 核）；DCU 侧 `--gres=dcu:4`、
  8 task×4 CPU（xahdtest 按 8 核/卡切片）、`srun --mpi=pmix -n N`、
  DCU 端必须 `~/quda-build/venv-torch/bin/python`（base PyPI CUDA
  torch 会在 `cudaGetDeviceCount` 段错误）；conda `mpirun` 在 batch
  内报 `prterun-exec-failed`。完整记录 `logs/v2026121402.txt`。
- 判据 JSON 的 `per_rank` 给出逐 rank 设备号与中位时间；引用前核对
  `device_index=cuda:0..3` 与 rank 散布，否则会把绑核/halo 误读成
  硬件比。

### 相位行（2026-12-14，H2）

- `--kernel schur`（`applyWilsonBistabCgDslashQcu`）：plan 1、target
  parity 1、同宇称 in/out、`csw=0`、点源 `[1,0,0,0]`；plan 0 下会
  MPI_ABORT（`logs/v2026121404.txt` §5）。L32 c64 1/4 DCU **FAIL**
  −3.52%/−2.73%，c128 1/4 DCU **PASS** +10.65%/+9.59%（R_hw 用
  Wilson 参考；`logs/v2026121405.txt`）。差额来源：KUPL Schur 是两次
  `bare_dslash` 扫描，DCU 融合入口在 c64 相对更省、c128 相对更贵。
  复跑漂移 ≤1.25%，两端判定都不是噪声。
- `--kernel clover` 行同样必须用 `--hw-cpu/--hw-dcu` 指定 Wilson 参考；
  `--cpu/--dcu` 只是被测相位，拿相位记录自己给自己算 R_hw 会得到
  错误比值（clover 曾得 0.39）。
- 合约测试 `test_dslash_block_mpi.py` 依赖 `test_new_abi.params_for` 的
  101 槽 `set_ptrs`（槽 100 = 边界相位掩码）；100 槽数组会让
  `make_geometry` 越界读并在 2/4 rank MPI_ABORT（"bits outside the
  four directions"），1 rank 可能碰巧通过。该尺寸已修为 101。
- `--kernel coarse-wide`（`applyMultigridCoarseDslashWideQcu`）：原始 MG
  合约 `params[_MG_LEVEL1_E_]=E`、`params[20:24]`=coarse local、
  `_SET_PLAN0_`，张量形状 sitting[E,E,...]、hop_nn[2,4,E,E,...]、
  hop_diag[2,2,6,E,E,...]（`--coarse-lattice 8 8 8 16 --coarse-e 48`
  对应 L32/2× 粗化、12×4 null vectors）。L32 粗层四行
  （`logs/v2026121406.txt`）：自适应 tile 优化前 c64 1/4 DCU PASS
  +43.6% / FAIL −36.7%，c128 PASS +65.5% / +16.6%；c64-4dcu 的 FAIL
  是**参考伪影**（同 kernel 相对速度 13.33×/13.84×，判定差全来自
  halo 主导的 4 卡 Wilson 比值）。优化后（`logs/v2026121407.txt`）：
  c64 143.9→84.8 ms（1.70×）、c128 133.1→102.3 ms（1.30×），四行
  全部 PASS（+66.8%/+19.4%/+73.5%/+35.9%）。
- wide 内核的 tile 不是常量：`apply_multigrid_coarse_dslash_wide` 取
  `tile=min(512, ceil(volume/threads))`（每线程至少 1 block）。固定
  512 在小粗层（volume/rank=1024）只给 4 线程 2 个 block，实测 c64
  慢 1.70×、c128 慢 1.30×；每线程 2 块的中间档还会让 c128 回退 16%。
- `test_legacy_mg.py` 的 verify 断言语义：库端
  `clover_multigrid_verify` 对 `kMgNumLevel<2` 返回 2（“nothing to
  verify ... not a pass”，自 `87fb9507`）；测试必须用
  `expected_verify = 2 if levels < 2 else 0`，不能一律要求 0。4 rank
  运行需 `KUPL_LEGACY_TEST_GRID="2 1 1 2"`（默认 `(size,1,1,1)` 的
  x 分域无法整除 coarse_dims x=2，是既有测试配置缺陷）。
- `--kernel solve-wilson`（`applyWilsonBistabCgQcu`，plan 1、冷启动、
  `params[57]=0`）：一次完整 BiStabCG 求解的墙钟包含每迭代 dslash、
  halo 与全局归约，用作 halo/归约相位的生产形态行。L32 四行全 PASS
  （`logs/v2026121408.txt`：c64 +40.7%/+55.0%，c128 +36.7%/+49.2%）。
  **注意**：CUDA 的 Wilson 求解路径不更新 `last_iterations`，
  `getCloverBistabCgIterationsQcu` 在 DCU 侧返回 0；KUPL 返回真实
  迭代数（c64 31、c128 35，逐 rank 一致）。迭代数一致性在 CUDA 补
  该字段前不可观测。

## setup / cache 构建（H3，2026-12-14）

**格点命名**（全任务书统一）：L8=8³×16、L16=16³×32（R_hw/H2 用）、
**L24=24³×64（生产迭代床）**、**L32=32³×64（近生产收口）**。
开发顺序（用户 2026-12-14）：先在 L24 快速迭代，再用 L32 收口。

- 生产配置：`data/l24-prod/gauge_L24x64_stout1_rho0.125_c128.h5`
  （或 `data/l32-prod/` 同名 L32），mass -0.277、csw 1.160920226、
  t-boundary -1、levels 2、mg-grid 4×4×4×4、nv-iters 3、
  c128 dof `[12,20]`（L24 亦用 E24 变体）。
- **CUDA 生产 setup 实测**（既有资产，作 H3 目标）：
  L24（dof 12 20）86.6/121.1/175.4 s（`data/mgsetup24/cache_*.json`），
  L24 E24 **269.0 s**（`data/l24-prod/..._E24...json`）；
  **L32 137.5 s**（c128 E20 mg4，分布式）、L32 c64 E20 mg2 507.8 s。
  KUPL 历史 L24 build **493.6 s**（143 MB cache）——差距约 1.8–5.7×。
- L8 微基线：builder 6.19/5.93/5.85 s（1/2/4 rank），stencil 占
  ~90%，几乎不随 rank 扩展；null 向量按列串行。数据
  `data/mgsetup-test/h1m_mg2mixed_r*_build.json`。
- **builder 预算解耦（2026-12-14 已实现）**：内层
  `solve_compact_bistabcg` 的迭代上限原取 `params[13]`
  （`--max-iter`），小上限会让 L16/L24 的 null 向量逆迭代自检失败
  （"non-finite or out-of-tolerance true residual"）。新增
  **`KUPL_MG_NV_MAX_ITER`** 环境变量与 `solve_compact_bistabcg`
  的 `max_iter_override` 参数；未设置时行为与原来逐位一致。
  **该变量必须各 rank 一致**（它改变内层求解的 MPI 归约次数）：
  实现先本地解析、再 MIN/MAX allreduce，非法或取值不一致时所有 rank
  统一抛错；同时校验 ERANGE/`INT_MAX`，不做 `static_cast<int>` 截断。
  2-rank 探针（作业 75756829）验证不一致值会双端报错且不挂起。
- **多 rank 分布式 stencil 构建（2026-12-15 D1 已闭合，
  `logs/v202612150310.txt`）**：修复 `stencil_exchange_halo` 发送/接收
  区间、even-window 分布式塌缩（ghost 2 / `window_max` 缓冲）、push
  消费 `spec.slot` 读取与 33 槽对角 +8 命名空间、双轴分布式
  “一轴跨界一轴同 rank” mailbox 坐标（跨界保留 producer ghost，否则
  写 `mc`）。1-rank 参考对照覆盖 grid 1,2,1,1/2,2,1,1/1,2,4,1/
  2,1,1,1/2,2,2,1/4,1,2,1（四类资产 worst rel ≤5.94e-7），多 rank
  Galerkin r2/r4/r8 rc=0；`pyqcu.test --native mg` 多 rank 1/2/4/8 rank
  全 PASS（真残差 2.49–2.85e-7，`pyqcu/test/native.py` 已解锁多 rank
  本地 shapes；multi-rank auto 跳过单文件 cache）。**余项 D2**：时间维
  分区 grid 1,1,1,2 的奇偶压缩时间轴 parity/field halo 仍未实现
  （lonv 匹配、hnn/hdg 失配）。
- **L24 生产 MG 加速比达标（2026-12-15，`logs/v202612150426.txt`）**：
  同配置（c128 外层 + mixed c64 cache + fine64、nv3、pre0/post6/
  ctol1e9、atol5e-10、grid 2 2 2 1、8 rank×4 线程）KUPL
  **speedup 5.813×（median，三次 23.845/23.315/23.149 s，49 外层，
  真残差 3.968–3.969e-10 PASS）≥ CUDA 5.68×**；同库 BiCGStab 新基线
  135.534 s（938 it）。关键优化：`KUPL_BLOCK_DSLASH_MIN_HALF_SITES`
  默认 65536→32768（L24 local half 55296 走 block/lane，−12.8%）；
  prolong/restrict blocked 布局（4.5→0.75 / 1.3→0.74 s）；mixed c64
  restrict/prolong（对齐 CUDA mixed_restrict_typed<float,double>，
  再降约 0.6 s）；wide coarse matvec 按 E_out 对齐整切片流式
  （coarse_solve 2.86→2.3 s）；FGMRES dot_many/axpy 融合；fine64
  pre0 跳过零 dslash、setup 仅建 target clover + other inverse
  （0.6→0.115 s，Clover 数组直接由 c128 cast 到 c64，rounding 级差）。
  `PYQCU_KUPL_MG_PROFILE=1` 新增 `MG_PROFILE_FINE64` /
  `MG_PROFILE_FINE64_DSLASH` / `MG_SETUP_PROFILE` 诊断行。
- 结构要点：null 向量**按列串行**（每列 nv_iters 次 Schur 逆迭代 +
  两遍 Gram-Schmidt）；stencil 已按粗块 OpenMP 并行，但每 rank 只建
  自有块，块数减少不降墙钟 → 每块固定成本主导。
- 优化路径：null 向量列批处理（对齐 CUDA `give_null_vecs_mt`）、
  tagged/增量 stencil。验收：L24 build 进入 CUDA 同量级
  （86.6–269 s），L32 收口（对照 137.5 s c128）。
- **L24 实测（2026-12-14）**：生产配方（nv3/1e-2）8 rank×4 线程
  构建 27 min 未完成；`KUPL_MG_DEBUG=1` 显示每列 3 趟 ~520 次内层
  BiCGStab 迭代（median 205），如 `logs/v2026121411.txt` 所示。
  **快速配方 `--nv-iters 2 --nv-tol 0.05` 已跑通**：null ~5.5 min
  （每列 2 趟、median 32 次，约 5× 加速），完整分层缓存 PASS、
  `setup_seconds=959.55 s`（16.0 min，985 MB ranked cache）；
  stencil+Galerkin+export 现为最大阶段（~10.5 min）。**质量门已
  PASS**：复用快速缓存的完整求解收敛到独立真残差 7.61e-7（atol
  1e-6，55.2 s）。
- **L32 近生产（2026-12-14）**：32³×64、c64、dof 12 20、
  mg 4×4×4×4、nv2/5e-2 → 缓存 PASS、setup **2657.2 s**（44.3 min，
  `.d/` 2.3 GB）；求解 PASS、真残差 7.394e-7、168.1 s。null ≈15 min、
  stencil+Galerkin+export ≈29 min（主成本）。L24→L32 标度 2.77×
  （体积比 2.37×）。CUDA 对照：L32 c64 mg2 507.8 s（5.2×）、
  c128 mg4 137.5 s（19.3×）。
- **stencil 分节（L24 剖析）**：step1 dslash+inverse ~57%、step2
  dslash ~32%、`even_window_clear` ~10.7%（纯清零，可直接消除）、
  project/write 合计 <1%。优化顺序：窗口清零 → inverse 应用
  向量化/列批处理 → tagged/增量探针。
- **L8 快速迭代床（用户 2026-12-14 指定）**：L24 构建压力过大，
  快速迭代统一用 L8（8³×16），每次同作业跑 CUDA-QCU 实时对照；
  L24/L32 只作生产实测。L8 生产配置：构建 4.72 s、求解 1.27e-7；
  对照用良态质量 0.05 的 solve A/B（KUPL 36 it/0.296 s vs CUDA
  48 it/0.022 s，13.5× < R_hw 23.52）。mass -0.277 的 plain
  BiStabCG 在 CUDA 侧近临界停滞，不作对照点。见
  `logs/v2026121413.txt`。
- **热路径 getenv 审计**：`compute_dslash_site` 与 wide 粗算子的
  `neighbor_view`/pack 曾在每站点调用 `std::getenv`；改为函数内
  `static const bool` 后 L8 构建 −12.1%、求解 −7.3%，coarse c64
  −2.7%、c128 −8.7%，数值不变。新代码的热路径禁止每站点
  `getenv`/重复解析。
- **AC9R NUMA 口径**（同日志）：节点 32 核 = 4 NUMA×8，调度器
  4-CPU cpuset 天然 NUMA 对齐；最优绑定
  `srun --distribution=block:block --cpu-bind=cores --mem-bind=local`
  （每 rank 4 核单 NUMA、membind 本地；2×2×2 网格 z 邻居同 node）。
  并发 srun step 共享 CPU；并发时不要设 `OMP_PROC_BIND`（会触发
  KUPL 的亲和检查），并加 `KUPL_ALLOW_OVERSUBSCRIBE=1`。
