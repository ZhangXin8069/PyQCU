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

## CUDA tagged in-run MG setup 优化（2026-12-15/16）

生产 L32 c128 tagged in-run setup（4 rank grid 1,1,1,4，`PYQCU_MG_QUDA_SETUP=1`，
dof 12 16、mg-grid 4×4×4×4、nv3/1e-2/2e-1、batch-size 32）在保持质量门与
快速门 30/30 的前提下，`total_seconds` 从 **30.491 s → 18.253–18.499 s（batch33，−40.1%～−39.3%）**；
L24 生产行 in-run `total_seconds` **8.840 s**
（null 6.998 / lonv 0.299 / stencil_total 1.674，QUDA 总量 0.28×）：

| 优化 | 提交 | 效果 |
|---|---|---|
| gauge parity 棋盘切片/torch/device 构造 | `40f7d88e`, `6d400033`, `15c9619b` | 302 MB 0.235→0.094 s；null 16.6→13.94 s |
| patch parity 一次转换 + Clover device 复用 + lonv 去双拷贝 | `e3bcc21a`, `40d05c9e` | clover_patch 3.98→0.48 s、stencil_total 9.89→6.52 s |
| lonv 本地层/远端整层交换 + torch copy_ | `d9310052`, `c628a96a`, `dc48ad83` | lonv_exchange 2.15→0.64 s（−70%） |
| subtract source chunk4 | `75a5e870` | subtract 1.46→0.95 s；shared 33.8→12.3 KB |
| contract 累加器编译期展开 | `6230ff85` | contract 2.12→1.40 s |
| 局部粗片 D2H / device 资产直返 / gauge_device 复用 | `4371e44b`, `fbf5cbea`, `d8aabdda` | host_transfer 0.207→0.0065 s |
| block ortho 仿射索引 + Clover scratch 复用 | `572d5ef7`, `cccbaf56` | block_ortho 0.197→0.136 s |
| Clover in-place/make-only + null alias | `7c8865eb` | clover_seconds 0.28→0.235 s、clover_patch 0.708→0.631 s；少 3.6 GB |
| stencil dslash1+even Clover inverse 融合 | `7386aed9` | stencil 4.77→4.50 s（dslash1+inverse 1.292→1.029 s） |
| null 内层 odd-only（跳过 even 半初始化/重建） | `489f6d42` | null 14.03→13.84 s；L8 四数据集逐位一致 |
| tagged fill 一站点一线程循环分量 | `41466b6a` | fill 0.256→0.123 s（−51%），stencil 再 −0.13 s |
| 多 rank BiCGStab 点积成对归约（cuBLAS 本地和，5→3 次往返） | `9b8e4695` | null 13.79–13.91→13.66–13.67 s；外层迭代保持 127–128 |
| null builder 缓存随机 x0（跨 48 次内层求解） | `f0171a8a` | null 13.66→13.45–13.49 s；total 18.83–18.87 s |
| lonv 本地连续层合并 narrow 拷贝 | `7792e616` | lonv_exchange 0.669→0.543 s（−19%）；4-rank 逐位单测通过 |
| lonv 远端层单次 permuted unpack（非单调 recv_displs） | `3ddd4b16` | lonv_exchange 0.641→0.566 s（−12%）；4-rank 逐位单测通过 |
| spatial_direct lonv 跳过无用块元数据 | `49a709e9` | lonv_exchange 0.572→0.537 s（−6%） |
| in-run 默认 batch 32→33 | `07f2309c` | L32/L24 subtract 各 −0.05/0.015 s，单组 33 run |
| block ortho 索引增量 walker | `65b57d0a` | block_ortho 0.137→0.090 s（−33%）；L8 与基线库逐位相同；干净 HEAD 库 L32 batch32 PASS 127 it / 6.16–6.27e-10 / total 18.590–18.604 s |
| tagged stencil subtract+contract 融合（shared 就地 + block-diag 紧凑 Clover） | 本批（`multigrid_quda_setup.h`/`multigrid.cu`，§59） | contract 2.066 vs subtract+contract 2.342 s（−0.28 s）；stencil_total 4.592→4.284 s |
| c64 tile8/chunk17 + shared stride pad8 + 归约复用 s_shared | 本批（`multigrid_quda_setup.h`/`multigrid.cu`，§60–61） | chunk17 contract 1.810→1.769 s（−2.3%）；L32 batch33 contract 1.770–1.774 / stencil_total 3.982–3.984 / total 18.253–18.499 s；L24 total 8.840 s |
| native cuBLAS bypass（`QcuBypassCublasHandle` + 自研 copy/axpy/scal/dot，默认开启，`PYQCU_NATIVE_CUBLAS` 回退） | 本批（`lattice_cuda.h`/`lattice_set.h`/`lattice_cuda.cu`/`apply_multigrid_strict.cu`，§67） | 消除每进程首次 rocBLAS init ~3.14 s；L24 setup 8.840→6.062 s（−31.5%，107 it / 5.697e-10）、L32 total 18.253–18.499→15.426 s（a 行 133 it / 5.664e-10；b 行 575 it / 6.307e-10 伴 FGMRES-GATE 记录）；L8 逐位相同、快速门 30/30 PASS；后续库 L24 setup 5.068–5.094 s |

负/中性结果（已回退，勿重复）：contract chunk11+Clover/null shared 复用
（21,504 B/VGPR75，contract 1.806 s 慢于 padded chunk17 1.769 s）、null 内层
容差 0.25（setup −0.8 s 但外层 107–110→133 it/solve +0.7 s）与 0.22（中性）、
tagged stencil 双流 dslash（stencil 3.724→3.839 s）；首次 `cublasCreate` 在
in-run setup 内占 3.14 s 的固定成本已由 native cuBLAS bypass 消除（§67；
`PYQCU_NATIVE_CUBLAS=1` 可回退）；fused contract tile4/chunk16（4 blocks/SM 但 32 B
连续段访存使 contract 3.058 s，+49%）、decode hoist（compile-time tile/kE 首版
VGPR125 使 contract 3.258–3.356 s；`#pragma unroll 1` 次版 VGPR111 contract
1.820 s 仍慢于 padded 1.769 s）、contract all-runs/双缓冲/full-tile 重展开、c128 tile2、
subtract no-shared/寄存器源/固定 tile/staging 解码缓存/位运算+列展开、contract 站点
解码表、stencil block-size 128/512、null 内层 c64、null 零初值（质量崩溃）、null
内层 S*x0 缓存（仅 ~0.05 s 且与并发改动交叉）、自定义 pair 核点积（内层迭代
1107 vs 1158 但外层 132 it）、lonv chunk 16→128、lonv async Ialltoallv / pinned
缓冲、lonv permuted send-pack、跳过二次 block ortho（资产差 ~1e-12）、mpi4py
Alltoallw datatype（Open MPI 5 拒绝）、lonv 非阻塞 Isend/Irecv。完整证据与分相
时间见 `logs/v202612152206.txt` 与 `logs/v20261213.txt`。

---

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

2026-12-21 在 0.3.1 库 `ba882939…` 上复核原生产行（作业 76261765，
1 node / 4 tasks×4 CPU / 4 DCU，Elapsed 00:02:21）：L24 默认 bypass
PASS 106 it / 6.0726e-10 / solve 3.378 s / setup 6.163 s，L24 设
`PYQCU_NATIVE_CUBLAS=1` 回退真实 cuBLAS PASS 110 it / 6.1874e-10 /
solve 3.465 s / setup 9.301 s（+3.138 s，复现首次 rocBLAS 初始化代价），
L32 默认 bypass PASS 140 it / 5.8670e-10 / solve 8.940 s / setup 14.904 s；
三者 `preconditioner_gate_events=0`、`gate_disabled=False`，证据
`logs/v202612152206.txt` §68。
