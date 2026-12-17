# KUPL-QCU 与 CUDA-QCU 算法差异（2026-11-14）

> **2026-12-15 同步更新**：KUPL Legacy-MG 菜单/混合精度/fine64/block 阈值/性能与正确性门均已同步当前实现；当前用户指定任务书见 `logs/v20261213.txt`（并行台账 `logs/v20261215.txt`），证据见 `logs/v202612150001..1532.txt`。文中 2026-11-14 的旧菜单/阈值描述以本补注与第 6/9 节更新为准。D2 时间维分区压缩时间 hop 已修复，`grid_t>1` 的资产/求解/Galerkin 证据见 `logs/v202612151532.txt`。**MPI 环境归一化补充（2026-12-15）**：`env.sh` unset HPC-X 变量后显式导出 `OMPI_MCA_pml=ob1`、`OMPI_MCA_btl=self,sm,tcp`；否则 conda Open MPI 默认 PML/BTL 使 L32 CUDA MG FGMRES 1 iter/NaN（修复与二分见 `logs/v202612151817.txt`）。contract tile-2 中性（回退）、all-runs single-pass −13% 性能负结果（回退）。
> **2026-12-17 晚第三次严重错误警示**：CUDA in-run MG null builder 的
> `clover_odd_inv=clover_even_inv` 别名被默认 symmetric BiCGStab 当 A_oo^{-1}，
> 使 v2 aligned qcu_mg in-run 数据（mu10 1934 it/9.34 s、tuner 选 mu35 4.28 s）
> 作废；同库显式 cache 51 it/1.943 s，历史 2.367 s/5.68× 为真实旧数据。修复
> （null builder 强制 `SYMMETRIC=0/EVEN=0` + C++ alias fail-closed）与 v3 重测
> 见 `logs/v202612172050.txt`；MG 数据发布前必须 gate_events=0 + 显式 cache A/B。


> 证据等级：B 级（源码逐行核对 + 既有跨后端数值门），未新增远端数值实验。
> 本文只描述**算法与实现选择**，不重复两后端的构建、绑定与性能数字；性能证据见
> [`kupl_l24_perf_20261113.md`](kupl_l24_perf_20261113.md) 与
> [`kupl_mpi_scaling_20261114.md`](kupl_mpi_scaling_20261114.md)。
> 路径前缀：KUPL 为 `cpp/kupl/qcu/`，CUDA 为 `cpp/cuda/qcu/`；行号以本文写作时工作区为准。
>
> **2026-11-25 更新**：§0.5 与 §6 的 KUPL Legacy MG 已改为与 CUDA 同构的右预条件
> FGMRES(m=10)，删除前的细层 BiCGStab 外层 + 周期粗修正（含阻尼线搜索）不再存在。
> 原因（两后端跑不同方法时差异无法归因到硬件）、被删清单与文件清单见
> `logs/v20261126.txt`。其余章节的源码核对不受影响。

## 0. 结论摘要

1. **数学内核等价，工程分解不同**。两者都求解 Wilson/Clover Dirac 算子的
   parity-Schur（MATPC）系统，Clover onsite 项都取
   `A = 1 − (κ·c_sw/8)·σ_{μν}F_{μν}`；差异集中在**数据布局、向量化轴、halo 协议、
   点积/停机策略、粗层算子装配和多级算法菜单**。
2. **KUPL 面向“高带宽、低单核算力”的鲲鹏 CPU**：把并行度放在 **site-lane SIMD**
   上（一次处理 8/16 个相邻 site），用 gamma 预投影把每方向 36 次复数乘降到
   18 次，用共享内存 halo 取代 MPI 延迟，用整格 512-site tile 预解码压低 TLB miss。
3. **CUDA 面向“高算力、强延迟隐藏”的 GPU**：一个线程一个 site，gamma 手写展开、
   规范链路只存 6 个复数并用叉积重建第三行；用 5 条流 + 内点/8 个 halo 核分工，
   把通信压到阻塞 `MPI_Sendrecv` 的主机段，同时用 device-aware/pinned 双路径传输。
4. **求解器层面**：KUPL 是“双容差 + 强制真残差复查”的保守 BiCGStab；CUDA 是
   “递推残差停机 + 每 2 迭代检查”的高吞吐 BiCGStab，两者的初值策略和
   CG 目标函数也不同（KUPL CG 解正规方程 `A A†`，CUDA CG 直接解 Schur 系统）。
5. **多级菜单**：2026-12-15 起 KUPL Legacy-MG 已与 CUDA 对齐完整菜单
   （零字默认 FGMRES(10)|MR|post20、`mu_pre=0`；FGMRES/CA-GCR/Chebyshev/
   互斥 W/F/K/BiCGStabL(128) 与 mu_post 位，仅 CG(256) 拒绝；支持两层级
   mixed c64 coarse 与 `PYQCU_MG_FINE64=1` c64 fine mirror /
   `PYQCU_MG_FINE64_RECOMPUTE_CLOVER=1` 回退）。同配置 L24 已达成
   5.813× ≥ CUDA 5.68×；详见 `logs/v20261215.txt` 与
   `logs/v202612150426.txt`。

## 1. 硬件约束如何决定实现（先看物理）

| 维度 | 鲲鹏 920（LX2 计算节点） | GPU（V100/P100/DCU） | 直接后果 |
|---|---|---|---|
| 单核算力 | 低；每核每周期 2–4 个 FP64/FP32 FMA 级 | 数千 CUDA core，SIMT 高吞吐 | CPU 必须**减少每 site 的算术量**并靠 SIMD 摊薄；GPU 可以“多算少想” |
| 内存带宽 | 节点级约 600 GB/s（STREAM triad 探针），32 rank 聚合 | 单卡数百 GB/s～1 TB/s，但延迟高 | CPU 是带宽/延迟受限，GPU 是占用率/延迟隐藏受限 |
| 同步代价 | `MPI_Allreduce` 单次约 0.45 ms（32 rank，ACTIVE） | 同一 MPI 归约 + D2H/H2D，单次可达 ms 级 | CPU 尽量把多个归约**融合成一次**；GPU 尽量让归约与计算重叠 |
| 线程模型 | MPI rank + OpenMP 线程，NUMA 显式绑定 | 一线程一 site，数千线程 | CPU 用 site-lane 跨 site 向量化；GPU 用 thread-per-site |
| 缓存 | 每 NUMA 38 CPU 共享 L3，访存局部性关键 | L2 命中 + 合并访存 | CPU 需要 block/tile 复用 gauge 与 spinor；GPU 依赖 coalescing |

这解释了本文后面几乎所有“看起来奇怪”的差异：**不是算法不同，而是同一个算法在
两种 roofline 位置上的最优工程形态不同**。

## 2. 数据布局与并行映射

### 2.1 费米子场

| 项 | KUPL | CUDA |
|---|---|---|
| 分量布局 | **component-major**：`field[component*half_sites + site]`（`src/lattice_geometry.cpp:216-224`） | 每 site 连续 12 个 `LatticeComplex`（SoA per site） |
| parity 压缩 | 完整 4D 棋盘压缩 + **t 轴折半**：`t = 2*t2 + ((x+y+z)&1)^parity`（`include/kupl/lattice_geometry.h:76-84,144-146`） | 半 T 压缩：`host_params[_LAT_T_] /= 2`（`include/lattice_set.h:77`），用 `move_*_t` 的奇偶门控实现 t 邻居（`include/define.h:317-324`） |
| 外部索引 | `(parity*12+component)*half_sites + site` | 由 Cython 侧按 `[2,4,3,X,Y,Z,T/2]` 直接映射 |
| 向量化轴 | 连续 site（t2 或 z）共 `64/sizeof(Real)` 个 = 16(c64)/8(c128) | 线程线性 id → (x,y,z,t) |

两者**都**是 parity-compressed，因此 Schur/MATPC 的向量长度一致；区别在
“压缩后的最内层连续轴”是什么：KUPL 明确把 t2 当作最内层连续轴（见 §3.2），
CUDA 由线程索引自然展开。

### 2.2 规范场

| 项 | KUPL | CUDA |
|---|---|---|
| 存储 | `[parity][row][col][direction][x][y][z][t2]`，9 个复数（`src/lattice_geometry.cpp:226-239`） | 每方向 **6 个复数**；第三行由叉积重建（`include/define.h:325-333`） |
| 访问 | `local_gauge` 返回带 `matrix_stride = kDim*half_sites` 的 view | `get_u` 内联重建 3×3 |
| halo | face + **corner（2D 对角 rank）** 缓存（`src/lattice_clover_dslash.cpp:144-192`） | 10 类 link halo：4 轴向 + 6 对角（`src/clover_dslash_comm.cu:172-520`） |

**为什么 CPU 存 9 个而 GPU 存 6 个**：CPU 的 SU(3) 乘是标量循环，重建第三行要额外
9 次乘加，且在 site-lane 循环里会被重复执行；直接存 9 个复数只多 50% 带宽，
换来更少的算术。GPU 的线程内重建几乎免费（寄存器、无额外访存），因此省带宽更重要。

2026-11-14 的微基准（1M site × 8 dir、c64、单线程同条件）量化了这个取舍：
读 9 分量 + 3×3 matvec 为 `0.1935 s`（3.12 GB/s），读 6 分量 + 叉积重建为
`0.3013 s`（1.34 GB/s），**慢 1.56×**；只读版本为 `0.0847 s` 对 `0.1740 s`
（慢 2.05×）。9→6 省 33% 的 gauge 字节（dslash 总流量约 -25%），但每方向每
site 多 6 次复乘（相对 18 次 MAC 约 +33% 算术）；在鲲鹏低单核算力上算术代价
压过带宽收益。**结论：不要把 CUDA 的 6 分量方案直接移植到 KUPL**；
如需尝试，必须在 lane 化内核上做 kernel 级 A/B。详见
`skills/pyqcu-kupl/references/kupl-vs-cuda-algorithms.md` §3.2。

## 3. Wilson dslash

### 3.1 gamma 代数

- **KUPL**：先把 4-spinor 投影成 2×3 复向量（每个方向 2 个线性组合），做两次 3×3
  复乘，再按 `±1/±i` 重组 4 个分量。注释明确写“18 MAC 而不是 36 MAC”
  （`src/lattice_wilson_dslash.cpp:704-708`，实现 `:101-146`、`:274-397`）。
- **CUDA**：每个方向在 thread 内直接展开 4 个 Dirac 分量的 `multi_i/conj` 组合，
  无预投影阶段（`src/wilson_dslash.cu:57-109` 的 x 方向为模板）。

**差异根源**：CPU 的算术吞吐低，预投影是“用 2 次线性组合换掉一半复数乘”；
GPU 的算术吞吐高，多做的乘法与寄存器压力相比可忽略，反而省掉一遍中间数组。

### 3.2 内核分解

| 路径 | KUPL | CUDA |
|---|---|---|
| 单 rank | 标量 site 核（`src/lattice_wilson_dslash.cpp:2068-2110`） | **融合全量核** `wilson_dslash<T,ApplyClover>`（`src/wilson_dslash.cu:9-302`），1 次 launch |
| 内点 | `compute_interior_blocks`：`omp parallel for collapse(3)` + t2 方向 8/16-lane（`:492-552`） | `wilson_dslash_inside`：线程级 site 循环，跨边界 hop 用上界门控跳过（`src/wilson_dslash.cu:303-576`） |
| 边界 | 标量/`boundary_lanes` 两套（`:840-965`、`:1367-1531`）；2026-12-15 B6 起 X/Y/Z `grid>1` 分布式面内点走 `compute_distributed_face_blocks`（7/8 跳 block 指针 + 仅远端面跳 lane staging），边角/t 面仍标量/lane | 8 个方向 send/recv 核（`src/wilson_dslash.cu:577-1383`） |
| 周期面 | 仅 `grid[d]==1` 的维走 block 周期面（`:554-702`） | 由 `move_backward/forward` 的模回绕直接处理，无单独核 |
| 特化 | t2 lane（`:1532-1810`）、t2 z-block（`:1824-2066`）、split-boundary（`:2397-2423`） | 无；单 rank 融合核 + 多 rank 分段核 |
| 启动门限 | `half_sites >= KUPL_BLOCK_DSLASH_MIN_HALF_SITES`（默认 **32768**，2026-12-15 由 65536 下调；L24 8-rank 55296 走 block/lane，MG solve 29.89→26.08 s） | 无（线程数随格点自动变化） |

**关键点**：KUPL 的 `t2 lane` 与 `split-boundary` 只在
`grid=(1,1,1,N)`、`local[3]==2`（或 `local[3]==4` 且显式开启）时启用
（`:64-73`、`:1414-1416`）。这意味着 **L24 在 32 rank（t=2）才命中专门路径**；
rank 数变化会同时改变“每 rank 计算量”和“命中的内核”，这是扩展性分析中必须
分离的两个变量（见 `kupl_mpi_scaling_20261114.md`）。

### 3.3 halo 协议

| 项 | KUPL | CUDA |
|---|---|---|
| 粒度为 face | 是（fermion 只有 face，无 corner；`include/kupl/lattice_set.h`） | 是（4 方向 send/recv 核） |
| 打包量 | 默认 12 分量；`KUPL_HALO_PACK6` 只发 2 spin×3 color（`:969-1039`） | send 核压 6 个 spinor 分量（`_LAT_HALF_SC_`，`src/wilson_dslash.cu:630-635`） |
| 去重 | `KUPL_HALO_DEDUP_PACK`：`ht==1` 时两面字节相同，一次打包两次发送（`:1187-1195,1242-1252`） | 无 |
| 单节点 | **默认共享内存窗口**：`MPI_Win_allocate_shared` + publish/consume 序号 + 2 buffer（`:1075-1173`） | 无；始终 MPI（device-aware 或 pinned staging） |
| 多节点 | `MPI_Irecv/Isend` + `MPI_Waitall`（`:1220-1270`） | 生产路径阻塞 `MPI_Sendrecv` 逐方向（`include/lattice_wilson_dslash.h:489-498`）；非阻塞版存在但被注释（`:691`） |
| 重叠 | split-boundary：先 post，再算 part1（含本地 t），wait 后算 part2（`:2397-2423`） | inside 核异步 + 主机在 `MPI_Sendrecv` 阻塞；5 条流（`include/lattice_set.h:380-382`） |
| 超时/失败 | 自旋 30 s 后抛错（`:20-34`） | 无显式超时；MPI 错误码由 `checkCudaErrors` 以外路径处理 |

**为什么 CPU 用共享内存 halo**：32 rank 单节点时，MPI 往返的固定延迟（实测
`wait≈0.78 ms/次`）占 dslash 墙钟约 40%；`MPI_Win_allocate_shared` 直接 `memcpy`
把 wait 降到 `0.16 ms/次`，与“高带宽”特性一致。GPU 的同类优化是 NVSHMEM
（代码中有 `multigrid_nvshmem_put_halo`，`src/multigrid.cu:1146`），但 Wilson
生产路径没有启用。

## 4. Clover 项

### 4.1 构造

| 项 | KUPL | CUDA |
|---|---|---|
| 执行位置 | host（OpenMP 并行 per site） | device kernel |
| 公式 | `coefficient=-0.125*κ*csw`，6 个平面 `σ_{μν}⊗F_{μν}` 累加，`A=I+...`（`src/lattice_clover_dslash.cpp:399-498`） | `clover *= -κ*csw*0.125`，对角 `+=1`（`src/clover_dslash_single.cu:845-854`） |
| 求逆 | **两个 6×6** 分块，带部分主元 Gauss-Jordan，奇异即 throw（`:500-654`） | **12×12** 就地 `[A|I]` Gauss-Jordan，**无主元**（`include/define.h:538-569`） |
| 6×6 结构 | 本 gamma 基下天然分块对角，显式清零非对角块（`:615-633`） | 运行时 GPU 扫描 `clover_ee_inv/clover_oo` 的 off-block 是否全零，一票决定是否用 6×6 快路径（`src/clover_dslash_single.cu:875-907`、`include/lattice_clover_dslash.h:730-752`） |
| parity | 只算 `target_parity()` 的半场（`src/backend.cpp:136-139`） | 同样按 parity 分半存储 |

### 4.2 应用与缓存

- **KUPL**：`apply_clover_onsite` 固定走两个 6×6 块，跳过 72 个结构零
  （`src/lattice_linalg.cpp:118-166`）。缓存有两层：
  1. gauge halo cache（face+corner，指针相同即命中，`src/lattice_clover_dslash.cpp:91-99`）；
  2. 目标 parity 的 inverse cache（`cached_gauge_[parity] == gauge`，`:656-678`）。
- **CUDA**：`block_diagonal_` 是**运行时探测结果**，而非编译期假设；若外部 Clover
  含跨块项则自动回退完整 12×12（`include/lattice_clover_dslash.h:730-752`）。
  CUDA 侧没有等价的“inverse cache”描述；每次 solve 由调用方传入
  `clover_ee/oo/_inv` 张量。

**为什么 CPU 敢固定 6×6**：KUPL 的 gamma 基与 onsite 构造保证 A 分块对角；
但代码仍保留通用入口 `supplied_clover_dslash` 走 12×12（`src/backend.cpp:157-169`）。
CUDA 的 `make_clover` 与外部矩阵共用入口，因此必须运行时探测。

## 5. 求解器

### 5.1 系统形式

两者都解奇偶 Schur（MATPC）：

```text
S = A_pp − κ² · D_pq · A_qq^{-1} · D_qp
```

- KUPL：`apply_schur` 严格按上式实现；t2 快路用
  `bare_dslash_t2_scaled(..., −κ²)` 合并第二步（`src/lattice_wilson_dslash.cpp:2476-2542`）。
- CUDA：`run_eo`（含 `A_ee^{-1}`）→ `run_oe` → `clover_dslash_oo.give_with_subtract(κ²)`
  （`include/lattice_clover_bistabcg.h:159-184`）；c64 单 rank 把 `A_ee^{-1}` 融进
  Wilson 核（`:167-174`），c128 不融合。

### 5.2 BiCGStab 细节

| 项 | KUPL | CUDA |
|---|---|---|
| shadow 残差 | 固定 `r̂ = r₀`（`src/lattice_solver.cpp:261-270`） | 固定 `r_tilde = r`（同标准形式） |
| 初值 | 冷启动置零；warm start 保留 `fermion_out`（`:598-603`） | 冷启动 **随机** `seed=23333`（`include/lattice_clover_bistabcg.h:256-258`）；warm start 保留 x0 |
| 停机 | 每轮 `global_norm_and_dot(r̂,r)`，递推容差 `max(tol,4ε)‖b‖`（`:242-245,280-285`） | 单 rank 每 **2** 迭代一次 `dot(r,r)`（`convergence_chunk=2`，`:511-547`）；多 rank 每轮但用**上一轮**的 `‖r‖²`（`:596` 先算 `r,r` 再更新 r） |
| 容差 | 相对：`stop=max(atol,floor)‖b‖`；Clover 的 c128 用 `0.1*atol`，c64 用 `KUPL_CLOVER_TOL_FACTOR`（`:717-727`） | 相对：`tolerance=max(atol,4ε)`，`stop²=tolerance²‖b‖²`（`:452-456`） |
| 真残差 | 循环后**必做**完整 12×12+dslash 复查，超容差 throw（`:740-766`） | 求解器内**不做**；MG 驱动另算 `_diff2`（`include/lattice_clover_bistabcg.h:380-399`） |
| 点积 | 3-real 融合：`norm+dot` 一次、`(t,t)+(t,s)` 一次（`:161-199,332-340`） | device 端 `bistabcg_dot_complete` / `dot_pair_complete`（atomicInc 票据 + 最后 block 汇总，`src/bistabcg.cu:199-326`）；多 rank 再 D2H+Allreduce+H2D（`include/lattice_clover_bistabcg.h:312-375`） |
| 强度削减 | 融合 `r=s−ωt` 与 `x+=αp+ωs`（`:346-357`） | `bistabcg_give_r_x` 单核双更新（`src/bistabcg.cu:164-183`） |
| 随机初值的代价 | 无（置零） | 需要一次 `dslash(r,x)` 得真实 r（`:260-268`） |

**注**：CUDA 多 rank 路径“用上一轮残差判停”是一个**已知的一迭代滞后**；单 rank
快路径则显式每 2 迭代检查一次（`:544-546`）。这两者在结果上都不影响最终真残差门
（由调用方/MG verify 单独做），但会影响迭代数统计的口径，比较时不可混用。

### 5.3 CG

| 项 | KUPL | CUDA |
|---|---|---|
| 目标系统 | **正规方程** `A A†`（Wilson）：`apply_wilson_cg_dslash = A†(A x)`（`src/lattice_wilson_dslash.cpp:2561-2584`） | 直接解 Schur 的 CG（`src/cg.cu` + `include/lattice_wilson_cg.h:243-327`） |
| 右端 | 先 `A†b`（`src/lattice_solver.cpp:658-659`） | 无 |
| 容差 | 相对 `0.01*atol`（`:665`） | **绝对** `atol²`（`include/lattice_wilson_cg.h:314`） |
| 点积 | 复用融合归约 | cuBLAS `cublasDotcEx`（`include/lattice_wilson_cg.h:266,290`） |

**为什么 KUPL 解正规方程**：CPU 侧 CG 只作为对照/兼容入口，正规方程条件数平方，
但实现简单且不需要额外的 Schur 反向 dslash；生产路径是 BiCGStab，不受此影响。
GPU 侧保留直接 Schur CG 以维持与 QUDA 的迭代口径一致。

## 6. Legacy MultiGrid

| 项 | KUPL | CUDA |
|---|---|---|
| 默认层数 | 2；**2026-11-25 起 2 层与 3 层都有独立残差证据**（3 层：`level0=59 level1=12 level2=12`、12 次被采用的修正、3.19e-06，`logs/v20261123.txt` §184），4/5 层仍未验证。`src/lattice_clover_multigrid.cpp` 接受 1..5 层，上限是 ABI 槽位而非算法 | 最多 5 层（参数平铺） |
| 外层 | 零字默认回填 CUDA 的 FGMRES(10)\|MR\|post20 与 `mu_pre=0`；接受 FGMRES(1)/MR(2)/Chebyshev(4)/CA-GCR(8)/互斥 W-F-K(16/32/64)/BiCGStabL(128) 与 mu_post(16..23)，仅 CG(256) 拒绝（`logs/v202612150001..150005.txt`） | 同一菜单（GCR/CA-GCR/BiCGStabL/W-F/K 可选） |
| 平滑器 | MR（含 post-smoothing）/Chebyshev，定义与 CUDA 一致（`mr_smooth`、`mg_chebyshev_bounds`） | MR/Chebyshev 可选，默认 BiCGStab 系 |
| 最粗层 | BiCGStab 到收敛，不收敛 throw（`:911-931`） | 单核融合 BiCGStab（cooperative `grid.sync()`），体积阈值 262144 且多 rank 禁用（`include/lattice_clover_multigrid.h:3838-3847`） |
| 粗层角色 | V/W/F/K 预条件子：`M⁻¹` = pre 步平滑 → restrict → coarse cycle → prolong → post 步 MR；CUDA 同语义（post6 生产配置，49 外层）；`deflate` 默认开（`num_levels<=1` 回退 plain BiCGStab） | V-cycle 预条件子 + deflate 一次性初值（`:4795-4844`） |
| 粗层实验开关 | 2026-12-15 已移植并默认关：`PYQCU_MG_WARM_COARSE`（two-level 非 mixed V-cycle 热启动：保持 `x`/`has_solution`/锚定 `r0_ref`，`r=rhs-Ax` 初值，其他调用点冷启动）、`PYQCU_MG_COARSE_JACOBI`（粗层每站点 sit E×E 块 Gauss-Jordan 部分主元求逆/奇异回退单位阵，左预条件粗 BiCGStab 的 rho 与 p）、`PYQCU_MG_COARSE_WARM`（mixed c64 粗解热启动，`r=rhs-A_c x`）；默认冷启动/无逆构建逐位不变（`logs/v202612151557.txt`） | 同名环境开关见 `lattice_clover_multigrid.h:563-631,913-943,2164-2167,6515-6531` | 零字默认与生产配置不使用实验开关 |
| 粗算子 | 33 点 stencil（sitting + 8 近邻 + 24 对角）；宽版按 512-site tile 预解码 32 邻居（`src/lattice_multigrid.cpp:508-708`） | 同样 33 点；setup 用 batched local stencil（逐 coarse 中心、逐 probe 调完整 Wilson 核，`src/multigrid.cu:2576-2818`） |
| 混合精度 | 支持 two-level c128/c64 `--mixed-coarse`（CUDA `PYQCU_MG_COARSE_C64` 对应）+ `PYQCU_MG_FINE64=1` c64 fine mirror（含 `PYQCU_MG_FINE64_RECOMPUTE_CLOVER=1` 回退）；限制同 CUDA | legacy 支持 float↔double restrict/prolong（`src/multigrid.cu:2107-2130`） |
| 其它模式 | 接受 FGMRES/Chebyshev/CA-GCR/W-F-K/BiCGStabL/mu_post；仅拒绝 CG(256)，互斥规则同 CUDA（`mg_kupl_rejected_mode_bits()`） | 全部保留（CG 两端弃用） |
| null vector | **2026-12-16 A6b 起默认 CUDA 对齐 block-subspace**：随机 E 列 → 每轮逐列解 `S x = v`（`nv_tol`）→ 全部 E 列按 coarse block 局部 CGS2（两遍 MGS），共 `nv_iters` 轮；最后一轮由 wrapper CGS2 转 blocked（`src/lattice_solver.cpp:1730-1805`）；`nv_iters=0` 随机列直接 CGS2；cache revision `block-subspace/1`。旧逐列 inverse iteration（每 pass 归一化、5 次确定性重试）保留为 `KUPL_NV_BUILDER=inverse`（`inverse-iteration/2`），历史 `legacy-residual/1` 保留 | 随机 E 列 → block subspace iteration：每轮每列解一次 `S x = v`（`nv_tol`），然后全部 E 列做块 CGS2/extract，共 `nv_iters` 轮；`nv_iters=0` 随机列直接 CGS2（`src/multigrid.cu:2984-3240`、`src/multigrid.cu:104-240`）；CGS2 两遍 MGS/阈值与 KUPL 相同（`logs/v202612151836.txt` §1.4；A6b 实现/验证见 `logs/v202612160245.txt`） |

**2026-12-15 A6 逐项语义对照（`logs/v202612151836.txt`）**：
MR 平滑定义/alpha 守卫/mu_pre/post 解码、块 CGS2 两遍 MGS 与阈值、
CA-GCR 块维（两端均为 4，`lattice_clover_multigrid.h:6832` vs
`mg_arithmetic.hpp:75`）一致；生产驱动均写 `_MG_USE_DEFLATE_=1` 且
`restart>0`。已对齐：**A6a 已于 2026-12-15 18:48 对齐闭合**（`logs/v202612151848.txt`）：
KUPL hierarchy 仅由 `levels>1` 决定，`restart<=0` 默认 3，忽略
`_MG_USE_DEFLATE_`（与 CUDA FGMRES/CA-GCR/BiCGStabL 相同），驱动在
restart=0 时仍下发 levels=1 保留 BiCGStab 路线。**A6b 已于 2026-12-16
对齐闭合**：KUPL null-vector builder 默认改为 block-subspace 轮数语义
（`block-subspace/1`），旧逐列 inverse iteration 保留为
`KUPL_NV_BUILDER=inverse`（`inverse-iteration/2`）；L24/L32 生产
cache 已按新 revision 重建并验证（`logs/v202612160245.txt`）。

**为什么 KUPL 砍掉一半菜单**：CPU 每次迭代的固定开销（归约、线程唤醒）高，
W/F/K、GCR、CA-GCR 的额外 dslash 调用在低算力平台上通常不划算；KUPL 的选择是
“少量更强的前提条件 + 严格真残差门”。CUDA 的算力足以把额外 Krylov 空间换成更少
的外层迭代，因此保留全套。

## 7. Strict MultiGrid

| 项 | KUPL | CUDA |
|---|---|---|
| coarse 几何 | full-field（`volume`），E 分量 | 同 |
| 细层 | `H_{qp} → A_q^{-1} → H_{pq} → A_p^{-1}`（`src/lattice_strict.cpp:35-74`） | 同（`strict_fine_matpc`，`src/apply_multigrid_strict.cu:2780-2823`） |
| R/P | 只扫 parity 匹配的 fine 点（`:1591-1665`） | 同（`strict_restrict_parity_kernel`，`:1499`） |
| V-cycle | 持久 hierarchy；平滑器是 **1 维最优步长 Richardson**（`:1392-1409`） | `mr_smooth`（`:4635-4644`） |
| FGMRES | 右预条件 = V-cycle + fine smooth；每 restart 重算真残差（`:1296-1306`） | 同语义；Arnoldi 批量内积 + Givens，估计残差早退（`:4182-4266`） |
| halo | 逐维**阻塞** `MPI_Sendrecv`（`:413-452`） | 非阻塞 Isend/Irecv + event 与计算流解耦（`:1797-1864`） |
| 归约 | `MPI_COMM_WORLD`（`:823`） | `MPI_COMM_WORLD`（`:2524-2565`） |
| trace | 无 | `PYQCU_STRICT_TRACE_FILE` 逐迭代 trace v3（`:31-150`） |
| 混合精度 | 拒绝（`:965-968`） | 拒绝（`:3195-3200`） |

**为什么 Strict 的 halo 两边都变“保守”**：Strict 的粗层向量短、消息多，
CPU 侧用阻塞 Sendrecv 避免多缓冲状态机；GPU 侧则用 event 把 pack 与计算解耦，
因为 GPU 的 kernel launch 与 stream 同步成本更高，必须显式重叠。

## 8. Laplacian 与 Gauss gauge

| 项 | KUPL | CUDA |
|---|---|---|
| Laplacian 几何 | 独立 3D：`local[3]=1`、`grid[3]=1`、gauge 无 parity 维（`src/lattice_geometry.cpp:47-50`、`src/lattice_laplacian.cpp:15-25`） | 同样 `_LAT_T_=1`、gauge 不分半（`src/laplacian.cu:4-6,51`） |
| Laplacian 算子 | `6ψ − Σ_± U ψ`，跨 rank 项延迟到 boundary pass（`:142-255`） | 同，收尾核 `6src − dest`（`src/laplacian.cu:707-721`） |
| halo | source face + gauge face 两类消息（`:66-140`） | 6 个 send/recv 核（`:161-660`） |
| Gauss gauge 随机数 | `mix64` + Box-Muller 的**确定性正态**，按全局坐标播种（`:20-43,158-171`） | `curand_uniform`（**均匀**，`src/gauss_gauge.cu:18-20`） |
| SU(3) 指数 | scaling & squaring（‖·‖∞≤0.25）+ 14 阶 Taylor（`:58-87`） | 20 阶 Taylor（`src/gauss_gauge.cu:76-99`） |
| 可复现性 | 任意 rank 分解下逐位可复现 | 依赖 curand 的 seed/offset，跨 rank 需固定调用顺序 |

**这是最容易被忽略的差异**：KUPL 的 Gauss gauge 用**正态**分布且按全局坐标播种，
CUDA 用**均匀**分布。两者生成的规范场分布不同；跨后端比较 gauge 依赖的物理量时，
必须重新生成或显式转换，不能假定“同 seed 同场”。

## 9. 精度与 fail-closed

| 项 | KUPL | CUDA |
|---|---|---|
| 支持精度 | c64/c128，模板实例化（`src/lattice_cpu.cpp:847-860`） | c64/c128（`include/define.h:58-67` 中其余类型未实现） |
| 混合精度 | two-level c128/c64 `--mixed-coarse` + fine64 mirror；其它跨层不一致 throw | legacy MG 有 mixed restrict/prolong；Strict 拒绝 |
| 半精度 | 无 | 无 |
| 数值失败 | 真残差超容差 / Krylov breakdown / 6×6 奇异 → throw | CUDA 错误检查 + 调用方 verify；求解器内不强制真残差 |
| 枚举保留 | 仅 CG(256) 拒绝（两端弃用）；FGMRES/Chebyshev/CA-GCR/W-F-K/BiCGStabL/mu_post 接受 | 全部实现（CG 弃用） |

## 10. 已有一致性证据（跨后端）

- Clover even/odd 项跨后端误差约 `4.9e-8`（`skills/pyqcu-cuda/SKILL.md:411-422`）。
- Legacy `hnn/hdg/sit` 跨后端误差低于 `3e-7`（同上）。
- FGMRES 六样本门控 A5b：弱预条件床（零 pre/post MR，`--mg-nu-pre -1 --mg-nu-post -1`）下 KUPL/CUDA 均在 iter 12 停用预条件后 PASS，`PYQCU_MG_GATE=0` 两端失败（`logs/v202612151657.txt`）。
- KUPL 多 rank 分布式 stencil：D1 空间 6 种 grid 与 D2 时间/混合 grid
  （1,1,1,2 / 2,1,1,2 / 1,2,2,2 / 2,2,1,2 / 1,1,1,4）对 1-rank 参考
  worst rel ≤5.60e-7，native MG t-grid 真残差 2.49–2.84e-7 PASS
  （`logs/v202612150310.txt`、`logs/v202612151532.txt`）。
- KUPL serial stencil builder step2 优化（C1，`logs/v202612152026.txt`）：
  非中心 coarse 邻居块的 probe source 恒零，跳过其 12×12 Clover onsite
  乘。L16 8-rank real gauge（c64/dof 12 20/mg4/grid 2 2 2 1）stencil
  212.958 → 112.431 s（−47.2%）、builder 236.894 → 178.370 s；
  `--reuse-lonv` 固定 basis 后 8 rank 资产逐位相同、Galerkin
  1.364975e-6、solve 层级迭代 4/56 不变。
- KUPL serial stencil builder 支撑窗口裁剪（C1 续作，`logs/v202612152044.txt`）：
  step2 只评估中心块 ±2 细站点窗口（`[base-2, base+block+2)`），投影复用
  同一窗口，`even` 清零缩到读写壳层（`[base-3, base+block+3)`）；保留
  `coarse<3`/奇数 fine 回退。同一源码基线与同 lonv（`--reuse-lonv`）下
  L16 8-rank real gauge stencil **109.711 → 48.090 s（−56.2%）**、builder
  141.200 → 64.191 s，8 个 rank 的 `lonv/hnn/hdg/sit` 逐位相同；
  原始 HEAD 212.958 s → 48.090 s（**4.43×**）。clean MPI conda 库
  `84647ef8…` 上 CTest 子集 7/7 PASS。L24 reuse-lonv 验证
  （`logs/v202612152057.txt`）stencil 848.192 → 285.601 s（2.97×）、
  solve 24.879 s / 真残差 7.002e-7 PASS；相对旧库历史缓存资产 max_rel
  ≤5.3e-7（c64 舍入级，未宣称逐位）。L32 reuse-lonv
  （`logs/v202612152233.txt`）stencil 1698.842 → 542.154 s（3.13×），
  8 rank 资产与基线缓存逐位相同，Galerkin 1.330929e-6 一致；null
  阶段仍占 L32 setup 约 81%。
- KUPL L24 多级（levels=3）A/B 与缓存链（A2b/B3b，`logs/v202612152326.txt`）：
  新建 L24 c64 E16 mg2 KUPL L1（setup 576.74 s = null 373.961 + stencil
  199.400；Galerkin 6.536e-7）并从它重建一致 transition-2（Galerkin
  1.147e-5、Gram 1.550e-6、33 offsets）。在 8 rank×4 线程、dof12 16 8、
  mg-grid2、pre0/post6/ctol1e9、t-boundary −1（folded gauge 等价周期
  算符）上：V PASS 75 it / 7.689e-7 / 39.07 s（atol1e-6）；atol5e-7
  下 V 81 it/42.07 s、W 74 it/44.23 s、F 74 it/43.56 s（三级 W/F
  等价，外层 −8.6% 但粗层工作 1184 vs 648、wall +3.5–5.1%，保留 V）；
  K-cycle 在 iter18 被门控停用（window mean 0.93697），BiCGStabL(2)
  120 it residual 183.344 vs target 3.7175e-3、max500 仍未达，
  均为负结果。
- KUPL L24/L32 fast2 全量 setup 最终库实测（C2，`logs/v202612160003.txt`，
  00:33 订正）：clean native `84647ef8…`、nv2/tol0.05、c64、dof12 20、
  mg4、8 rank×4 线程下，旧 halo2 的 manifest `setup_seconds`：
  L24 **558.670 s**（分项 timings 458.573 s = null 137.221 + stencil
  315.541 + 其他 5.812，差 100.097 s 为慢 rank barrier 等待；历史
  959.5 s → 1.72×，Galerkin 1.3223e-6）、L32 **1259.350 s**
  （timings 1253.481 s = null 610.554 + stencil 618.353 + 其他 24.575，
  差 5.869 s；历史 2657.2 s → 2.11×，Galerkin 1.3248e-6），两 cache
  PASS。
- KUPL 裁剪 stencil 的 overlap patch 空间 halo 从 2 coarse blocks 降为
  **1 coarse block**（`kupl_multigrid.py::_patch_axis`，block≥2 且非
  parity-compressed time axis；其余回退旧规则）：L24 patch 24³→20³、
  L32 patch 32³→24³。同一库同 lonv 对照（`logs/v202612160045.txt`）：
  L24 stencil 285.601→**105.833 s（2.70×）**、L32 618.353→**300.664 s
  （2.06×）**，Galerkin 1.344e-6/1.337e-6，8 rank `lonv/hnn/hdg/sit`
  与同库旧 halo 缓存**逐位相同**。halo1 全量 setup manifest
  `setup_seconds`：L24 **248.051 s**（null 141.140 + stencil 102.818 +
  其他 3.166；历史 959.5 s → **3.87×**，Galerkin 1.340e-6）、
  L32 **882.204 s**（null 616.943 + stencil 255.766 + 其他 9.345；
  历史 2657.2 s → **3.01×**，Galerkin 1.328e-6），两 cache PASS。
  R_hw 判定：L24 248.051 ≤679.81 s（c128 4-DCU）且 ≤2722.28 s；
  L32 882.204 ≤1079.375 s（c128 4-DCU）且 ≤5138.94 s（c64 mg2）；
  **C2 已按 R_hw 口径闭合**（未完成项 4→3）；绝对墙钟相对 CUDA setup
  仍为 2.87–0.92× / 6.42–1.74×，L32 null 616.943 s（70%）仍占主。
- **A6b 闭合：KUPL null-vector builder 默认对齐 CUDA block-subspace
  （2026-12-16，`logs/v202612160245.txt`）**：默认 `block-subspace/1`
  （随机 E 列 → 每轮逐列解 `S x = v`（nv_tol）→ 每 coarse block 两遍
  MGS CGS2，共 `nv_iters` 轮；最终 wrapper CGS2 转 blocked）；
  `KUPL_NV_BUILDER=inverse` 保留旧逐列 inverse iteration
  `inverse-iteration/2`，`legacy` 保留 `legacy-residual/1`；
  transition-2+ Python probe 显式记录 `inverse-iteration/2`。最终库
  `c8a76ba2…` 重建 L24/L32 block nv3 生产 cache PASS：
  manifest `setup_seconds` **485.921 / 2177.036 s**
  （null 377.527 / 1760.779 + stencil 102.817 / 184.244；Galerkin
  1.3339e-6 / 1.3309e-6）；生产行 PASS：L24 54 it /
  27.605、27.363 s（真残差 3.8201e-10）、L32 61 it / 104.005、
  101.883 s（3.8589e-10 / 3.8584e-10），verify 0。同库 L24 inverse
  对照 setup **579.463 s**（null 471.032 + stencil 101.030），block
  setup 快 93.54 s（1.19×）；solve 侧 L24 block 比旧 inverse cache 行
  49 it/24.937 s 多 5 it/+2.4–2.7 s，L32 与 F5 inverse 行 wall 相当。
  CUDA-style uniform 初始列 RNG 对齐实验仅 53 it/26.846 s（−1 it），
  未恢复 inverse，已回退并取消 L32 uniform 重建；CTest 4/4 + legacy
  MG 1/2rank/t_only PASS、pytest 49 passed、`pyqcu.test --quick`
  30/30 PASS（182.45 s）。未完成项 3→2（F1、F6）。
- KUPL L32 多节点生产行（F5，`logs/v202612152156.txt`）：自建 L32
  c64 nv3 KUPL cache（setup 4100.896 s，null 2373.125 s + stencil
  1698.842 s，Galerkin 1.3309e-6），2 节点 / 8 task × 4 CPU、grid
  2 2 2 1、c128 + mixed c64 + fine64、atol 5e-10、pre0/post6/ctol1e9、
  随机源 seed42：两样本 3.132959/3.133020e-10、58 外层、
  105.900/103.085 s、verify_status=0 PASS。source_eig 在同配置因
  停机目标（奇数 RHS 范数/全源范数=1.266）残留 5.68–6.25e-10 FAIL；
  随机源 ratio=0.807 使目标更紧并稳定通过。
- Strict public wrapper 与 raw ctypes ABI 同输入 L32 解相对差约 `8.3e-8`
  （`skills/pyqcu-kupl/SKILL.md:79-80`）。
- 这些是**数值等价性**证据，不是性能等价性证据；两者的迭代数口径不同（§5.2），
  不可直接比较“谁迭代更少”。

## 11. 选型与调优建议

1. **鲲鹏 CPU 上优先 KUPL**：共享内存 halo + site-lane SIMD + 真残差门在当前节点
   是最稳的组合；`KUPL_SHM_HALO=0` 只用于跨节点回退或多节点对照。
2. **不要在 CPU 上照搬 CUDA 的 Krylov 菜单**：GCR/CA-GCR/W-F-K 的额外 dslash
   在低算力平台上通常净负收益；若必须尝试，先用 `verify_status=0` 与独立真残差
   做单变量 A/B。
3. **不要在 GPU 上照搬 KUPL 的保守停机**：GPU 的每迭代成本低，递推残差 + 定期
   真残差更划算；KUPL 的双容差是为了防止 CPU 上 fp32 递推漂移。
4. **跨后端比较必须固定**：gauge 生成方式（正态 vs 均匀）、源、atol、parity、
   rank/grid/thread、迭代口径（是否含真残差复查）。
5. **多级求解的默认路线不同**：KUPL 默认 `Legacy-MultiGrid`（`levels=2`），
   但当前生产最优是 `levels=1, restart=0` 的 parity-Schur BiCGStab；
   CUDA 的 Legacy/Strict 选择器见 `pyqcu-solver` 技能。

## 12. 待补证据

- `KUPL_HALO_PACK6` 与 CUDA 的 6-component send 打包在**同一 gauge**上的逐位对照
  （目前只有 KUPL 内部的 MPI/shm 两条路径逐位一致）。
- Strict 粗层在 2/4 rank 的 KUPL vs CUDA 迭代数与真残差同表对照。
- Gauss gauge 正态 vs 均匀的物理量差异量化（建议用 plaquette 分布与 topological
  charge 的样本统计，而不是单点值）。