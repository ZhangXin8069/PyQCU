# KUPL 与 CUDA 的实现取向差异（鲲鹏 = 高带宽 / 低算力）

> **⚠ 2026-12-17 晚第三次严重错误警示**：CUDA in-run MG null builder 的 `clover_odd_inv=clover_even_inv` 别名被默认 symmetric BiCGStab 当 A_oo^{-1}，使 v2 aligned qcu_mg in-run 数据作废（mu10 1934 it/9.34 s vs 显式 cache 51 it/1.943 s；tuner 选 mu35 4.28 s）；历史 5.68× 与 KUPL 5.813× 数据为真实旧 cache/基线数据但分母含旧慢 BiCGStab。修复/null builder 强制 `SYMMETRIC=0/EVEN=0` + C++ alias fail-closed；v3 重测见 `logs/v202612172050.txt`；发布 MG 数据须 `gate_events==0` + 显式 cache A/B。

本文是 [`docs/kupl_vs_cuda_algorithms_20261114.md`](../../../docs/kupl_vs_cuda_algorithms_20261114.md)
的**技能速查版**。只记录“为什么这样写”和“什么时候不能照搬”，完整算法对照与
`文件:行号` 证据见正式文档。

## 1. 一条总原则

鲲鹏节点是 **带宽相对充足、单核算力低、同步延迟高**；GPU 是 **算力高、延迟隐藏强**。
因此同一个 Dirac 算子，CPU 侧优化目标是“少算 + 多复用 + 少同步”，GPU 侧是
“多线程 + 多流 + 让硬件隐藏延迟”。看到两侧实现不对称时，先按这条原则判断是不是
有意为之，再决定是否统一。

## 2. 不能照搬的差异（按影响排序）

| 主题 | KUPL（CPU） | CUDA | 照搬的后果 |
|---|---|---|---|
| dslash 并行轴 | site-lane SIMD，一次 8(c128)/16(c64) 个相邻 site；t2 或 z 为最内层 | thread-per-site | 在 CPU 上按 site 写标量循环会丢 2–4× 向量收益 |
| gamma 代数 | 先投影成 2×3，再两次 3×3 复乘（18 MAC） | 每方向内联手写展开 | CPU 上不预投影会多一倍复数乘 |
| 规范场存储 | 9 复数（不重建） | 6 复数 + 叉积重建 | 在 CPU 上重建会重复算 9 次乘加；在 GPU 上存 9 会多 50% 带宽 |
| 单节点 halo | 默认 `MPI_Win_allocate_shared` + 序号握手（`KUPL_SHM_HALO=0` 回退） | 无；始终 MPI（device-aware 或 pinned） | 在 CPU 上用 MPI 会在 32 rank 时多付约 0.6 ms/次的 wait |
| halo 打包 | 12 分量；`KUPL_HALO_PACK6` 只发 2 spin×3 color；`KUPL_HALO_DEDUP_PACK` 在 `ht==1` 复用 | send 核压 6 分量 | 在 CPU 上按 GPU 的 6 分量打包会增加解包算术，不划算 |
| 点积 | 3-real 融合 Allreduce（`norm+dot`、`(t,t)+(t,s)`） | device 端票据归约，单 rank 每 2 迭代检查 | CPU 上逐点积 Allreduce 会把归约次数翻倍 |
| 停机 | 双容差 + 循环后**强制真残差** | 递推残差；每 2 迭代检查；真残差由外层 | 在 CPU 上照搬会放宽精度；在 GPU 上照搬会多一次全算 |
| 初值 | 冷启动置零 | 冷启动随机（seed 23333） | 跨后端比较迭代数时口径不一致 |
| CG | 正规方程 `A A†`，相对 `0.01*atol` | 直接 Schur CG，绝对 `atol²` | 迭代数不可直接比较 |
| Legacy MG 菜单 | 2026-12-15 已与 CUDA 完整对齐：零字默认 FGMRES(10)\|MR\|post20、`mu_pre=0`；接受 FGMRES(1)/MR(2)/Chebyshev(4)/CA-GCR(8)/互斥 W-F-K(16/32/64)/BiCGStabL(128) 与 mu_post 位(16..23)，仅 CG(256) 拒绝；支持 mixed c64 coarse + `PYQCU_MG_FINE64=1`（c64 fine mirror，含 `PYQCU_MG_FINE64_RECOMPUTE_CLOVER=1` 回退）；实验粗层开关 `PYQCU_MG_WARM_COARSE`/`PYQCU_MG_COARSE_JACOBI`/`PYQCU_MG_COARSE_WARM` 已按 CUDA 语义移植、默认全关 | 全套（GCR、CA-GCR、BiCGStabL、W/F/K、mixed、fine64、deflate、同名实验开关） | 需按 CUDA 模式字透传；KUPL 同配置 L24 已达成 5.813× ≥ CUDA 5.68×（`logs/v202612150426.txt`）；A4b 证据 `logs/v202612151557.txt` |
| Strict halo | 阻塞 `MPI_Sendrecv` | 非阻塞 + event 解耦 | 在 CPU 上用 event 模型没有对应物；在 GPU 上改阻塞会丢重叠 |
| Gauss gauge | 确定性**正态**（mix64+Box-Muller） | `curand_uniform` **均匀** | 同 seed 不同场；跨后端先统一生成方式 |

### 2.1 为什么外层 Krylov 的模式位必须能透传（2026-12-06；2026-12-15 菜单补齐）

CUDA 侧 2×3 消融（`8³×16`、c128、stout、t 反周期、`atol=1e-9`，作业 74933732）
确立的结论是：**MG 能否降低外层迭代数取决于外层是不是长递推 Krylov**——
BiCGStab 107→83（1.29×），FGMRES 326→36（9.06×），CA-GCR 82→19（4.32×）。
同一结论在 KUPL 上的对照（`8³×16`、c128、随机 SU(3)、`atol=1e-9`、odd-Schur、
`--dof 12 2`、`mg_grid 2 2 2 2`，单 rank 4 线程，登录节点）：

| 外层 | `params[54]` | 迭代（level0） | level1 | 独立真残差 | wall |
|---|---:|---:|---:|---:|---:|
| fine-only BiCGStab（levels=1，C++ parity-Schur） | — | **10** | — | 2.47e-11 | 0.13 s |
| MG，默认字 | 0 | **5** | 15 | 6.25e-11 | 0.17 s |
| MG，FGMRES 字 | 1 (`_MG_MODE_FGMRES_`) | **5** | 15 | 6.25e-11 | 0.19 s |
| MG，CA-GCR 字 | 8 (`_MG_MODE_CA_GCR_`) | **20** | 60 | **8.27e-12** | 0.57 s |

三条读法：

1. **0 与 1 迭代数相同、解相对差 3e-16**：这两个字选的是同一条路径。有意义
   的对照是 fine-only 10 → MG 5。
2. **CA-GCR 的 20 不是更差**：它是**块**迭代——每次外层迭代 4 个方向、4 次
   层次应用、4 次 `A z`，所以 20 次块迭代 ≈ 80 次单方向迭代，与 FGMRES 的 5 次
   不可直接比。它的价值是残差更低（8.27e-12 vs 6.25e-11）且方向块本身具备
   通信规避能力。**引用时必须连带 block_dim 一起写。**
3. 四条臂 `verify_status=0`（C++ `verifyCloverMultigridQcu` 通过）、
   `MG_MAP_AUDIT mismatches=0`。验收脚本经 ctypes 驱动 libqcu.so，计算全在 C++
   内核内。2026-12-15 起 Chebyshev(4)/W/F/K(16/32/64)/BiCGStabL(128) 均已
   实现并接受（`logs/v202612150003/150004/150005.txt`）；仍拒绝 CG(256)，
   FGMRES/CA-GCR/BiCGStabL 互斥、MR/Chebyshev 互斥、W/F/K 互斥。

每条块残差（`--outer ca-gcr --verbose`）确定为单调下降：
`350.71 → 2.11 → 1.36e-2 → 8.81e-5 → 5.64e-7 → 3.67e-9`，5 块后达到目标。

## 3. 内核路径门限（调参前先查）

- `use_block_dslash`：`half_sites >= KUPL_BLOCK_DSLASH_MIN_HALF_SITES`（默认
  **32768**，2026-12-15 由 65536 下调；L24 8-rank half=55296 走 block/lane，
  MG solve 29.89→26.08 s），且未设 `KUPL_DISABLE_BLOCK_DSLASH`。固定全局格点
  时，rank 数增加会让 `half_sites` 跌破门限，block SIMD 自动关闭——这是“多 rank
  性能断崖”的候选机制之一。
- t2 lane：`grid=(1,1,1,N)`、`local[3]==2`、`KUPL_ENABLE_T2_LANES`、
  `KUPL_T_LOCAL_IN_PART1`。
- split-boundary：`grid[0..2]==1`、`!block_dslash`、`local[3]==2`
  （或 `local[3]==4` 且 `KUPL_ENABLE_HT2_TBOUNDARY_SPLIT`）。
- boundary lanes：`KUPL_ENABLE_BOUNDARY_LANES`；关掉在 L24 上曾慢 22%。
- 这些路径都改变**每 site 的算术/访存结构**；跨配置比较必须同时记录
  `half_sites`、`grid`、`local[3]` 与命中的内核。

## 3.1 线程上限与静默超订阅（2026-11-14 实测节点谱）

- 节点：592 可用 CPU、16 个 CPU NUMA、每 NUMA 38 CPU；`ppr:2:numa` 时
  调度器给每 rank 的实测 cpuset 是 **18 CPU**。
- 判据：`TH_max = min(floor(NUMA_width / ranks_per_numa), cpuset_size)`。
  32 rank → 18；ppr=1、16 rank → 38。
- `TH=19..36` 由库内守卫**失败关闭**
  （`KUPL_OMP_THREADS exceeds the NUMA-local CPU set`），不是静默超订阅。
- 只有脱离调度器 cpuset、手工整节点 `mpirun` 时 cpuset 才可能是 38，
  此时 `TH=20..38` 会按 `cpus[thread % 38]` 别名绑定；必须用
  `KUPL_TOPOLOGY_REPORT=1` 核对 `threads == bound_threads` 且 cpuset 不重叠。
- 固定 L24：t 方向最多 32 rank（`local[3]` 必须为偶数）；再拆分必须切
  空间维，同时失去 t2 lane 与 split-boundary，并引入 gauge corner halo。

## 3.2 SU(3) 重构：计算换带宽的实测（2026-11-14）

背景：CUDA 的规范场只存 6 个复数，第三行由
`conj(cross(row0,row1))` 重建；KUPL 存完整 9 个复数。这是“省带宽 vs 省算力”
的取舍，不能凭直觉移植。

微基准（`~/sh/su3_probe.c`，1M site × 8 dir、c64、单线程同条件、取 3 次最优）：

| 变体 | 时间 (s) | 有效带宽 | 相对 9 分量 |
|---|---:|---:|---:|
| 读 9 + 3×3 matvec | 0.1935 | 3.12 GB/s | 1.00 |
| 读 6 + 叉积 + 3×3 matvec | 0.3013 | 1.34 GB/s | **慢 1.56×** |
| 只读 9 | 0.0847 | 7.13 GB/s | 1.00 |
| 只读 6 + 叉积 | 0.1740 | 2.31 GB/s | **慢 2.05×** |

解释：

- 省：gauge 9→6 少 33% 字节；gauge 占 dslash 流量约 75%，总流量约 -25%。
- 费：每方向每 site 多 6 次复乘（叉积 3 个分量 × 2 乘 + 1 减），
  相对 18 次 MAC 约 +33% 算术。
- 在鲲鹏低单核算力上，叉积的算术代价压过带宽收益：**9 分量布局是有意选择，
  不是遗漏**。

结论与做法：

- **不要**把 CUDA 的 6 分量方案直接移植到 KUPL；除非先在生产内核
  （site-lane 或 t2 lane）上做 kernel 级 A/B，并以生产 bench/真残差门为准。
- 微基准是标量循环、未 lane 向量化，绝对值不可外推；探针的 16 线程未复现
  扩展（疑似 cgroup 配额），只采用同条件相对值。
- 若未来在更高算力/更低带宽的平台移植，重跑这个探针即可判定方向。


## 4. 跨后端比较的最小口径

必须同时固定并记录：gauge 生成方式与身份、源类型与坐标、`atol`、`kappa/csw`、
dtype、rank/grid/thread、`half_sites`、`levels/restart`、是否 warm start、
停机口径（递推 vs 真残差）、是否启用 `KUPL_SKIP_FINAL_RESIDUAL`。

## 5. 已验证的等价性

- Clover even/odd：跨后端约 `4.9e-8`；Legacy `hnn/hdg/sit` < `3e-7`。
- Strict public wrapper vs raw ctypes ABI：L32 相对差约 `8.3e-8`。
- 这些只证明数值等价，不证明性能或迭代数可比。

## 3.3 鲲鹏侧“分流/计算掩盖通信”调研（2026-11-14）

范围：`refer/kunpeng/**`（3 份 HPCKit PDF、鲲鹏 920 手册、深圳超算手册、
`lx2-stream-source/`）。结论：**其中没有 MPI / halo / stream / 双缓冲代码**，
唯一“真代码”是 STREAM 探针（SVE 手写 copy/scale/add/triad + OpenMP）。

可迁移的实践（有代码证据）：

- `mmap` 2 MiB 对齐 → `mbind(MPOL_BIND, 1<<node)` → `madvise(MADV_HUGEPAGE)`
  （`stream_probe.c:226-231`）；随后用 `move_pages` **逐页校验**归属，
  “Never infer placement from mbind success alone”（`:234-247`）。
- 自旋起跑线把线程启动滞后压到 µs 级（`stream_probe.c:274-278`）。
- 拓扑/PMU 预检与质量标记（`run_stream.py:64-66,97-112`）。
- 分流是有代价的：`split_node_18_18` 的 CV 23.91%，报告明确警告分流吞吐
  不能当完成时间（`report.html:34,39`）。

不可照搬：

- CUDA 的 5 条流在单 rank 是**负收益**（CUDA 自己的注释：
  `lattice_wilson_dslash.h:344-358`，9 次同步 ~1.6 ms → ~10 µs）。
- `MPI_THREAD_FUNNELED`（`lattice_cpu.cpp:838`）阻断 OpenMP task /
  后台 MPI 进度线程；`OMP_WAIT_POLICY=PASSIVE` 还会拉长 part2 唤醒。

对 KUPL 的优化排序（调研结论）：

1. **P1 shm halo 零拷贝**：`post_fermion_halo` 现在“打包到本地缓冲 →
   串行 memcpy 进 shm 槽”（`lattice_wilson_dslash.cpp:1190-1215`）。改成
   “consume 握手前移 + 直接打包进本 rank 的 shm 槽”，可省每 dslash
   ~1.3 MB、约 70–130 µs 的暴露访存。风险：ABA/握手顺序、dedup 失效、
   `shm_halo_stride_` 越界、非对称调用必须保持同一 seq 序列。
2. **P5 halo buffer 的 NUMA 放置与校验**：KUPL 目前只有 `MADV_HUGEPAGE`
   （`lattice_cpu.cpp:826`），没有 `mbind`/`move_pages`；`MPI_Win_allocate_shared`
   的放置改不动，只能改自分配的 `fermion_send_/recv_`。
3. **P2 coarse/strict halo 异步化**：`exchange_coarse_halo` 现在 post 后立刻
   `MPI_Waitall`（`lattice_multigrid.cpp:242-245`）；拆成 post/wait 可重叠，
   但当前 profile 不覆盖 MG，**必须先加 profile**。
4. **P3 逐方向等待**：`grid=(1,1,1,N)` 时只有 t 方向 remote，收益≈0；
   只在 4D 分解有意义，且会改变浮点累加顺序。
5. **P4 memcpy 并行化**：被 P1 吸收，且 `OMP_NUM_THREADS=1` 时是纯开销。

**先做 P1，并先把 `KUPL_PROFILE_DSLASH` 的 halo 段拆成 pack/publish/copy
三段**，否则无法证明收益。

### 3.3.1 P1 首次实现与本地 A/B（2026-11-14）

- 已实现 `KUPL_SHM_HALO_ZEROCOPY`（默认关）：consume 握手前移，直接
  `pack_fermion_face` 进本 rank 的 shm 槽；dedup 时从 minus 槽 memcpy 到
  plus 槽；MPI 路径不变。
- `pack_fermion_face` 增加显式 `plus_face` 参数，不再用 `buffer` 指针比较。
- `KUPL_PROFILE_OPT` 新增 `halo_pack=` / `halo_sync=` / `halo_copy=` 三项。
- CTest（1/2/4 rank dslash、t2、shm、dedup）：默认与零拷贝均 **11/11 PASS**。
- 本地 x86 4 rank、`24³×16`、8 线程、20 it 的 A/B：

| 算子 | 默认 (s) | 零拷贝 (s) | 变化 |
|---|---:|---:|---:|
| wilson | 3.2608 | 3.4520 | **+5.9%** |
| clover | 3.7494 | 3.9603 | **+5.6%** |
| clover_schur | 7.4659 | 7.5320 | +0.9% |

本地 x86 结论：**首版零拷贝没有收益**（+5.9%/+5.6%/+0.9%）。原实现
“先打包到本地缓冲，再等 consume 后 memcpy”把打包时间藏在等待里；改成
“先等再打包”虽然省了一次 memcpy，但把打包暴露到关键路径。

**鲲鹏实测（cn19699，32r×18t，L24 点源全 1，`KUPL_PROFILE_OPT=1`）符号相反**：

| 用例 | 墙钟 (s) | 迭代 | 真残差 | pack | sync | copy |
|---|---:|---:|---:|---:|---:|---:|
| zc=0 | 0.180983 | 11 | `6.756443e-05` | 未计时 | 0.000985 | 0.044387 |
| zc=1 | **0.172885** | 11 | `6.756443e-05` | 0.040603 | 0.000203 | 0.006638 |

单次 profiled 配对：零拷贝 **快 4.47%**，迭代与真残差逐位一致。
但补 3 样本后该优势消失：zc1 `0.172885（profile）/0.171816/0.185719`，
中位 `0.172885`；zc0 `0.171331/0.173362/0.182659`，中位 `0.173362`；
两者仅差 **0.28%**，落在同节点 ±4% 抖动内。

结论：**保持默认关闭**。若要改默认，必须做 zc0/zc1 交替配对 ≥5 组，
确认中位差 >2% 且区间不重叠；单次 A/B 不足以支持改默认。

### 3.3.2 “仅 dedup 面零拷贝”的评估

- 在 L24 的 32 rank、`grid=1,1,1,32` 下，`ht = local[3]/2 = 1`，**所有 shm
  面都满足 dedup 条件**（`last_half_coordinate(dim)==0`）。因此“仅 dedup 面
  零拷贝”在这个几何上等价于完整零拷贝，**不能降低“打包暴露”的风险**。
- 真正风险更低的变体是“**只对 plus 槽零拷贝**”：minus 面仍按原顺序
  “先打包到本地缓冲 → 等 consume → memcpy 进槽”，plus 面直接
  `memcpy(minus 槽 → plus 槽)`。这样保留 minus 打包与等待的重叠，只省掉
  plus 的那一次 memcpy；预期收益约为完整零拷贝的一半，且不新增暴露打包。
- 决策规则：若完整零拷贝的 3 样本中位稳定领先 ≥3%，优先启用完整零拷贝；
  若只在部分几何领先或波动大，再退回“仅 plus 槽”变体。


## 6. 2026-12-15 同步状态补记

- **MG 算法菜单已补齐**（A1/A2/A3/A4/A5）：Chebyshev、W/F/K、BiCGStabL(2)、
  CA-GCR、mixed c64 coarse + c64 fine64 mirror（`PYQCU_MG_FINE64=1`，默认
  cast Clover；`PYQCU_MG_FINE64_RECOMPUTE_CLOVER=1` 回退 float 重算）、
  CUDA 零字默认与 mu_pre 解码、粗层 solver 分段/爆炸守卫、FGMRES 六样本门控。
- **A4b 实验粗层开关已移植**（`logs/v202612151557.txt`）：
  `PYQCU_MG_WARM_COARSE`（two-level 非 mixed V-cycle 保持 `x/has_solution/
  r0_ref`，`r=rhs-Ax` 复算）、`PYQCU_MG_COARSE_JACOBI`（coarse sitting E×E
  块 Gauss-Jordan 部分主元求逆/奇异单位阵回退，左预条件粗 BiCGStab 的
  rho/p）、`PYQCU_MG_COARSE_WARM`（mixed c64 粗解热启动）；默认全关，
  L8 4 rank 四臂与 mixed 单 rank 两周期均 PASS。CUDA 侧 reliable-update
  仅单 rank（`grid all 1`）每 48 迭代，多 rank 禁用；KUPL 外层真残差
  超限 fail-closed 为既定库契约差异（保留记录）。
- **性能**：L24 c128 同配置 MG median **23.315 s / 5.813×** ≥ CUDA 5.68×
  （同库 BiCGStab 135.534 s；三次 23.845/23.315/23.149 s，49 外层，真残差
  3.969e-10 PASS）；c64 MG 18.525 s vs BiCGStab 47.518 s = 2.565×。
  关键路径：block-dslash 阈值 32768、mixed c64 transfer、coarse matvec 对齐
  切片、FGMRES 向量融合、fine64 setup 优化。
- **正确性与门**：D1 空间分布式 stencil 三项 HIGH 与 D2 时间维分区压缩
  hop 已修（含 `grid_t>1` 的 5 种 grid 对照 ≤5.60e-7，native 多 rank
  t-grid 真残差 2.49–2.84e-7 PASS，Galerkin r2/r4 rc=0）；
  E1 多 rank 中间量 12 行 PASS（c64 2.9e-7–4.2e-7，c128 1e-16–6e-16）；
  E2 coarse-wide c64 DCU PASS 1.74e-6；E3/E3b 解向量相对差 5.27e-6 /
  7.39e-7（门 1e-4）；F8 NUMA per-task cpuset 修复；F9 `--quick` 30/30 PASS；
  F2b CTest `abi_surface`/`shm_abi` 全 PASS；F3 docs/skills 审计 PASS。
- 详细证据与当前未完成项（13 项，A2b/A5b/A6/B2b/B3b/B6/C1/C2/E2b/
  F1/F4/F5/F6）见 `logs/v20261215.txt`。
