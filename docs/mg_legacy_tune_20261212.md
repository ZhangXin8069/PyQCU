# S 版 Legacy-MG 全参数 tune 与跨格子规律（2026-12-12，AC9R cuda-qcu）

状态：已完成的实测报告（C 级时点证据，未打 tag）。工作日志与逐作业台账见
`logs/v202612120024.txt`（§1.2、§4.15、§4.16），原始结果
`data/tmp/mg_tune_results.json`，表格生成器 `data/tmp/mg_tune_report.py`。

> **⚠ 2026-12-17 晚第三次严重错误口径注**：本文件 §5 的 L24 MG 2.367 s /
> 60 it / 真残差 4.98e-10 PASS 与 BiCGStab 13.434 s/916 it（5.68×）是真实
> 历史数据（显式 c64 cache+fine64 路径）。但 2026-12-17 晚发现 aligned v2
> 的 in-run qcu-mg 行因 null-vector builder 的 `clover_odd_inv=clover_even_inv`
> 别名 bug（被 symmetric BiCGStab 当 A_oo^{-1}）导致粗空间损坏、FGMRES-GATE
> 关闭、mu10 变 1934 it/9.34 s、tuner 被迫选 mu35；v2 MG 数据作废。修复：
> null builder 强制 `SYMMETRIC=0/EVEN=0` + C++ alias fail-closed；v3 重测
> 中；当前库显式 cache 对照为 51 it/1.943 s（mu10），当前优化后 BiCGStab 为
> 3.776 s（历史 5.68× 的分母含旧慢 BiCGStab）。详见 `logs/v202612172050.txt`。

## 1. 目标与口径

- 对象：cuda-qcu 的 S 版 Legacy-MG（33 块 Schur Galerkin），L24 生产点
  （24³×64、stout1 ρ=0.125、t 反周期、mass −0.277、csw 1.160920226、
  c128、4 rank / grid [2,1,2,1] / 4 DCU、OMP 4、t=0 Laplace 本征矢）。
- 用户指示的 timeout 规则：每个候选的 **solve 耗时上限 = 调优开始时最佳
  的一半**。调优开始时的最佳是 grid4/c128-smoother 的 6.804 s，因此
  cap = **3.402 s**。进程 timeout = 标定的非求解 overhead（gauge+cache
  4 rank 全量读、启动、独立残差、HDF5 IO；实测 g4 40.2 s、g2 46.0 s）
  + cap + 1 s；超时者记 TIMEOUT。
- 两相：capped 相（按上述规则）与 reference 相（同批候选、不设 cap、
  单样本），后者用于提取真实参数敏感度与跨格子规律。
- 判据：solve 墙钟（不含 setup/独立残差/IO）、独立真残差 ≤1e-9、
  外层迭代数与门控事件。

## 2. 候选空间

覆盖所有**运行时**可调参数（build-time 的 E/nv 通过 cache identity 体现）：

- mg-grid：grid2（Vc=27648）与 grid4（Vc=1728）两套 E16/nv3 c128 cache；
- mu_pre/mu_post：0 / 2/4/6/8/10；
- coarse-max-iter：2/4/8/16；
- coarse-tol-factor：1e6/1e8/1e9；
- restart：0/5/10；
- smoother：MR / Chebyshev；
- outer：FGMRES / BiCGStab；
- 组合：mu4+cmi2、mu6+cmi4、mu4+cmi2+ctol1e6；
- 其他 cache：E12/grid2、E16/grid4 的 Petrov-Galerkin 左基（lonv_l）；
- fine64（c64 MR 平滑 + c128 外层）作为 env 旋钮单独扫描，结果见 §5.1。

## 3. capped 相结果

**0 个候选达到 3.402 s。** c128 smoother 的成本结构（coarse 1.98 s +
smoother ~4.2 s）决定了它不可能进入 3.4 s；g4 候选全部落在 6.6–8.2 s，
g2/PG/E12/组合候选直接 TIMEOUT。最快的过门候选是 restart10 6.763 s，
与基线的差异 <0.6%（噪声内）。**运行时参数已到边界。**

## 4. reference 相（不设 cap，单样本）

| 候选（grid4 除注明外） | solve | 真残差 | 判定 |
|---|---:|---:|---|
| g4-mu6 | 6.632 s | 1.030e-9 | FAIL |
| g4-mu6-cmi4 | 6.657 s | 1.123e-9 | FAIL |
| g4-mu4 | 6.714 s | 1.201e-9 | FAIL |
| g4-ctol1e6 | 6.785 s | 8.990e-10 | PASS |
| g4-ctol1e8 | 6.788 s | 8.990e-10 | PASS |
| g4-cheb | 6.798 s | 8.990e-10 | PASS |
| **g4-base（mu8/cmi8/ctol1e9/r5）** | **6.803 s** | **8.990e-10** | **PASS** |
| g4-cmi16 | 6.812 s | 8.990e-10 | PASS |
| g4-restart10 | 6.815 s | 8.990e-10 | PASS |
| g4-mu10 | 6.858 s | 1.093e-9 | FAIL |
| g4-cmi4 | 7.285 s | 1.011e-9 | FAIL |
| g4-mu2 | 8.231 s | 1.245e-9 | FAIL |
| e12g2-base（E12） | 11.981 s | 9.631e-10 | PASS |
| g4-bicgstab（outer） | 13.379 s | 9.110e-10 | PASS |
| g4-mu4-cmi2-ctol1e6 | 13.736 s | 1.258e-9 | FAIL |
| g4-mu4-cmi2 | 13.759 s | 1.258e-9 | FAIL |
| g2-base（grid2） | 14.038 s | 1.134e-9 | FAIL |
| g2-restart10 | 14.081 s | 1.134e-9 | FAIL |
| g4-cmi2 | 17.438 s | 1.263e-9 | FAIL |
| g2-mu6 | 18.741 s | 1.263e-9 | FAIL |
| g4pg-mu6（PG 左基） | 20.035 s | 8.730e-9 | FAIL |
| g4-restart0 | 20.052 s | 3.885e-9 | FAIL |
| g4pg-base（PG 左基） | 20.879 s | 8.420e-9 | FAIL |
| g2-cmi4 | 21.349 s | 1.257e-9 | FAIL |

## 5. 最佳 set（与本 tune 并列的 fine64 发现）

本 tune 的 c128-smoother 空间内最佳仍是 g4-base（6.803 s / 8.990e-10
PASS）。结合同日的 fine64 扫描（§5.1），生产最佳 set 为：

- cache：`cache_c64_lv2_E20_mg4x4x4x4_tm1_nv3.h5`（**1.03 GB，c64
  构建**；2026-12-12 05:5x 起替代 c128 版；构建 120.7 s vs 216 s，
  求解 A/B 无回归 3.801/6.18e-10 vs 3.876/4.52e-10；E16 为 5.553 s
  对照、E12 6.666 s FAIL）；
- solve：levels 2、FGMRES、MR、mu_pre 0 / **mu_post 8**（mu10 为
  保守裕度选项：4.415/4.423 s、残差 4.88/4.22e-10）、**cmi 8**、
  ctol 1e9、restart 5、**`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`**
  （c64 粗层 + c64 fine 平滑 + c128 外层）；
- 拓扑：4 rank / grid **[1,1,1,4]**（t-only，2026-12-12 强扩展性结论；
  solve 2.391 s 中位，比 [2,1,2,1] 的 3.859 s 快 **1.61×**，见 §5.4）
  / 4 DCU / OMP 4；
- **atol 必须取 5e-10**：E20+fine64 在 atol=1e-9 下真残差在
  0.92–1.26e-9 间漂移（mu10 4.841/1.241e-9、mu8 4.800/1.257e-9、
  mu6 5.119/1.145e-9 均 FAIL）；
- **t=0：3.824 s（warmup1/repeat3：3.833/3.821/3.824）/ 4.687e-10
  （worker PASS）**；对同配置 BiCGStab 13.434 s = **3.51×**；距 10×
  目标 1.34 s 差 **2.85×**（c64 cache；c128 cache 对照 3.753/3.814，
  跨作业 3.75–3.86）。**该 3.82 s 为 [2,1,2,1] 网格基线；t-only
  [1,1,1,4] 的 t=0 中位 2.391 s（§5.4），t=6 未在 t-only 下复测**；
- **t=6：3.832 s（3.899/3.832/3.754）/ 6.219e-10**（对 BiCGStab
  t=6 13.217 s = 3.45×；生产门 <1e-9 过）；
- 说明：上述为 2026-12-12 05:3x 的 R3 地址外提 + 8-lane split +
  launch bounds + mu_post 6 基线（§5.2；lib sha `48db7f7…`）；
  split 前 mu6 为 3.872/3.884 s，R3 之前的 mixed 基线为 4.279/4.275 s。
- **S2 setup（05:2x）**：`PYQCU_SETUP_PROF=1` 实测父进程 in-main
  materialize 2.8 s + cache 复用校验 4.8 s + worker setup 5.0 s
  （clover 冷构建 3.7）；`PYQCU_CACHE_VERIFY=stat` 使父进程 in-main
  7.7→1.1 s、单臂作业 63→41 s（默认仍全 SHA 校验）。
- **c64 cache（05:5x，采纳）**：cache 直接以 c64 构建（生产本就以 c64
  加载）：**null 137.5→70.3 s、stencil 68.6→44.0 s、总计 216→120.7 s
  （1.79×）**；文件 2.06→1.03 GB；Galerkin 7.61e-06、Gram 4.77e-07
  通过；求解 A/B 3.801/6.18e-10（57 cycle）vs 3.876/4.52e-10，
  **质量与墙钟均无回归**。
- **two-stage c64+MG（方向 1，06:3x，可选）**：c64 MG 阶段给出 c128
  初值，抛光 28 cycle（原 57）。单解 t=0 3.727 s/4.81e-10、t=6
  3.723 s/5.48e-10（stage 1.768 + polish 1.96）；多解摊销 1.96 s/解。
  stage 每 cycle 54.6 ms = c128 的 54.5 ms，故单解仅 -2.6%。默认关闭，
  多源推荐 `--two-stage --two-stage-atol 1e-5`。

### 5.1 fine64 扫描（`PYQCU_MG_FINE64=1`，grid4，单样本）




| 臂 | wall | 真残差 | 判定 |
|---|---:|---:|---|
| mu8 / cmi8（基线，c128 smoother 为 6.804 s） | 5.621 s | 9.628e-10 | PASS |
| mu6 | 5.715 s | 1.108e-9 | FAIL |
| cmi4 | 5.700 s | 1.154e-9 | FAIL |
| ctol1e8 | 5.632 s | 9.360e-10 | PASS |
| mu10 | **5.567 s** | 8.906e-10 | PASS |

warmup1/repeat2 确认：**mu10 5.487 s（5.444/5.530）/ 9.113e-10 PASS**；
mu8 5.470 s（5.465/5.475）/ **1.074e-9 FAIL**（mu8 的残差在多次运行间
0.96–1.07e-9 漂移）。⇒ 生产取 mu10，用 ~0.3% 墙钟换稳定裕度。
fine64+PG 左基仍被门控停用（20.79 s / 8.03e-9 FAIL），PG 路线保持暂停。

### 5.2 coarse solve 与粗层 dslash（R3，2026-12-12 05:0x）

mixed 路径补上 PROF 计数后（此前 coarse_solve 恒 0，无法归因）：

| 配置 | wall | cycles | coarse_solve | coarse_iters | 真残差 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 基线 cmi8（地址外提前） | 4.272 | 52 | 1.850 | 416 | 5.05e-10 | 生产门过 |
| cmi4 | 5.078 | 77 | 1.545 | 308 | 5.18e-10 | 循环上升抵消除 |
| cmi6 | 4.219 | 57 | 1.556 | 342 | 6.18e-10 | +1.2%（噪声内） |
| cmi2 | 16.743 | — | — | — | 6.31e-10 | 门控停用 |
| cmi8 + 地址外提 | 3.946 | 52 | 1.495 | 416 | 5.75e-10 | -7.7% |
| cmi8 + 地址外提 + mu_pre4/mu_post6 | 3.872 | 57 | 1.635 | 456 | 5.67e-10 | mu6 基线 |
| **+ 8-lane split 粗 dslash** | **3.764** | 57 | 1.527 | 456 | 5.59e-10 | **当前最佳** |

- 粗层每迭代 ≈4.4 ms（2 次粗 dslash ≈4.2 ms），**步数无空间**；
- 根因：`multigrid_halo_read` 的坐标/周期/local-remote 解析在 e 循环
  内被调用 33×E=660 次/线程；外提到每个偏移一次后 coarse_solve
  -19%、wall -7.7%，累加顺序不变（位级等价）；
- 剩余：每 MAC 仍 ~10 指令，单次粗 dslash ≈1.7 ms（91 MB/rank ⇒
  53 GB/s），再降需 **site-major 矩阵布局 + float4 载入**（cache
  schema 级改动，另立项）；
- 粗层 c64 的 E24/E12 对照见 §4；`--coarse-max-iter` 已到边界；
- mu 微扫（R3 内核 + cmi8）：pre2/post8 = 4.077 s、pre4/post6 = **3.879 s**、
  pre2/post6 = 3.988 s ⇒ **mu_pre 必须 4、mu_post 6 优于 8**（-1.5%）；
  t=0/t=6 确认 3.872/3.884 s、残差 5.67/5.22e-10；
- **8-lane split（R3-B）**：粗层每 rank 仅 34 个 block（60 CU），把 E_in
  拆成 8 lane、blockDim (64,8)、共享内存归约（`PYQCU_MG_COARSE_SPLIT=0`
  回退）。同库 A/B：on **3.764 s** / 5.59e-10 vs off **3.908 s** /
  5.65e-10 ⇒ wall -3.7%、coarse -8.3%（3.35 vs 3.59 ms/迭代）。
  正式快速门 75495856：30 PASS / 0 FAIL / 0 SKIP。拆分改变求和顺序，
  非位级等价（以独立真残差与 8³ 门验收）。

### 5.3 多源生产（P1 MRHS / P2 块 Krylov）与持久 V-cycle ABI（2026-12-12 08:1x）

**P1 MRHS（生产默认，已交付）**：`solve_case.py --num-src N` 读
`[N,4,3,x,y,z,t]` 源批，一个进程、一份 gauge/Clover/层级、逐源
`out.srcK.h5` + 逐源独立真残差与报告行。L24 4 自旋源（t=0 Laplace
本征矢按 spin 拆分，4 rank/grid [2,1,2,1]/4 DCU、c64 E20/grid4 cache、
mu_post 6、atol 5e-10）：src0–3 墙钟 **3.93/3.77/3.84/3.84 s（合计
15.4 s）**，真残差 **6.05/6.31/5.00/5.34e-10**（全部 <1e-9 生产门；
worker 的 5e-10 验收会按更严口径标 3 条 FAIL，报告仍记真值）。对比
4 次独立生产运行（每次 setup ~45 s + solve 3.8 s + IO/残差 ~5.4 s
≈ 54 s，总 ~216 s）：单作业批量墙钟约 **2.6×**；solve 口径对
BiCGStab 13.434 s/源仍是 **3.5×**。

**P2 持久 V-cycle ABI（新增能力，已保留）**：`applyCloverMultigrid
Preconditioner{Init,Qcu,End}Qcu` 三个 CUDA-only 入口（`pyqcu.h` ⇄
`qcu_api.pxd` ⇄ `qcu.pyx` 同步；KUPL ABI 门以 sanctioned
`cuda_only_names` 豁免）。init 以全宇称场基址建 `LatticeCloverMultigrid`
并注册到 `(set_ptrs, set_index)` 静态表；apply 施加**一次** Legacy/mixed
V-cycle；end 析构。**缓冲约定**：init 传全宇称场（b_e/b_o/x_o 按
`lat_4dim_SC` 偏移），apply 传 **odd-half Schur 向量**（`lat_4dim_SC`
个复数，与内部 `apply_mg_prec(Z,V)` 一致）。1-rank smoke（L24x64，
c128 fine + c64 coarse）：init→apply×2→end 状态全 0、两次 apply 逐位
一致（diff 0.0）、单次 V-cycle 把 Schur 真残差从 ‖b‖ 降到
**1.08e-3·‖b‖**、单次 84–99 ms。该入口也验证了"预条件器是固定线性
算子"（V-cycle 每次从零粗解起算、参数不变）。

**P2 块 BiCGStab：负结果（不进入生产）**。`pyqcu/testing/simple/mpi/
block_solver.py` 实现右预条件块 BiCGStab（块 [a,a] 系数、逐 RHS 锁定、
Cholesky/SVD 伪逆、reliable_update=20；Gram 一次 MPI Allreduce；
RHS 经 `applyCloverBistabCgPrepareQcu` 组 Schur 右端，解经
`applyCloverBistabCgReconstructQcu` 重建偶半）。L24 4 自旋源实测：
递归残差 1.26 → 0.25（第 3 轮）后回升，第 14 轮 7.6e1、第 20 轮 2e2，
第 13 轮 NaN 中止；rcond 1e-10/1e-12 同。合成 SPD 对照（与
`pyqcu/torch/solver/_block_krylov.py::block_bicgstab` 同算子/容差）
两者轨迹与真残差一致（x 差 4e-7），排除编排错误——这是该参考实现
已记载的块路径宽谱失效，在本算子的非正规预条件形式上更早爆发。
标量对照（B=1，同一 ABI 管线）：49 轮收敛、真残差 4.31e-10，但每轮
2 matvec + 2 V-cycle，墙钟 34.2 s，远慢于 FGMRES 58 轮 3.9 s。
**结论**：按任务书规则回退为只保留 P1 的 MRHS；`--block-solver` 保留
为实验入口（默认关闭），V-cycle ABI 可复用于未来 P5 去膨胀或 Python
侧 FGMRES。

**P4 源列表批处理（已实现，2026-12-12 18:0x）**：`solve_case.py
--source-list FILE` 每行一个单源文件，驱动流式写成 `[N,4,3,x,y,z,t]`
批源后走 MRHS 循环；一个作业/进程只付一次进程启动、gauge、Clover、
cache 与层级。受控 A/B（作业 75562483，4 rank/4 DCU，c64 cache、mu6、
atol 5e-10）：两个独立单源进程 37+38=75 s，2 源 campaign **44 s
（1.70×）**；第二个源边际 ~9.5 s（独立 ~37 s）。N=4 复核（作业
75562905，4 个单源自旋文件）：4 个独立进程 35+35+38+36=144 s vs 一个
campaign **65 s（2.22×）**；逐源 3.90/3.80/3.82/3.84 s、迭代 58×4、
真残差 4.44–5.87e-10。N 源模型 ≈ 44 + (N−2)×9.5 s（64 时间片每 gauge
省 ~29 min）。

**P5 跨源热启动（实验开关 `--mrhs-warm`，无收益）**：4 自旋源实测
迭代 60/58/58/58（总 234）vs 58/59/59/58（总 234），墙钟
15.50 vs 15.53 s，真残差同级——上一源解不是下一源可用初值。真正的
Krylov recycling 需原生 FGMRES 初始子空间，跨源相关性近零使其预期
收益很低，`--mrhs-warm` 仅保留为实验入口。

### 5.4 强扩展性与分维方向（2026-12-12 19:1x）

L24x64、c128、atol 5e-10、c64 E20/grid4 cache，1/2/4 rank 单样本矩阵 +
t-only/现役 warmup1/repeat3 确认：

- **1→4 rank 强扩展接近平坦**（迭代 57–60 不变）：原现役 [2,1,2,1]
  3.92 s（1.21×）；2×2 空间网格 3.86–3.91 s；含 t 的 4-rank 网格
  3.50–3.53 s；**t-only [1,1,1,4] 2.498 s（1.89×）**。
- **确认中位**：t-only **2.391 s**（2.353/2.391/2.395）vs 现役
  **3.859 s**（3.879/3.859/3.827）→ **1.61×**，同 4 DCU/同 cache/同源。
- **方向规律**：halo 面面积 = V/L_axis，t=64 最大 ⇒ t 分维 halo 体积
  比 x 分维小 2.7×，且 t 是内存最快轴；因此 t 方向分维最优。
- **8 rank（2 节点）**：[2,2,2,1] 的 fine-only/MG/mixed 均停滞（3D 角
  halo 缺陷）；**1D t-only [1,1,1,8] 可用**（solve 2.534 s，63 迭代，
  真残差 4.81e-10），但比 4-rank t-only 无增益且资源翻倍。t 分维的
  mpio 发布慢已修复（slab 对齐分块：4 rank 0.175 s，原 ~2 min）。
- **生产建议**：4 rank 默认网格改为 [1,1,1,4]（solve 3.86→2.39 s，
  1.61×；10× 门差距 2.85×→1.77×）；t-slab 的 mpio 发布已修复
  （slab 对齐分块，0.175 s）。
- **mg-grid 2 对照**：现有 E16/mg2 cache 与 dof 20 不匹配，重建 OOM；
  需 E20/mg2 匹配 cache（粗点数 64×，大构建），后续再做。

**8-rank 3D 缺陷与修复（2026-12-12 19:4x）**：halo 的 send/recv 内核按面
启动 `ceil(face/128)` 个块，越界守卫却用整体积 `lat_xyzt`；面大小不是
128 的整数倍时最后一块的尾部线程越界写 halo 缓冲/场内存。t 面 = x·y·z：
旧配置的 t 面都能被 128 整除（3456/6912/13824…），只有 8-rank
`[2,2,2,1]` 的 t 面 12³=1728 中招 → fine-only/MG/mixed 全部停滞
（TCP 传输与周期 t 边界同样停滞，排除传输/相位）。修复：8 个 halo
内核守卫改为各自面大小 `lat_xyzt / params[_LAT_<axis>_]`（lib
`e6537196…`）。验证：8-rank `[2,2,2,1]` fine-only 300 迭代收敛
9.58e-3；完整生产 set **solve 4.009 s / 62 it / 真残差 4.90e-10 PASS**；
4-rank t-only 回归真残差 4.82e-10 PASS；最终生产路径（文档命令、
warmup1/repeat3、含独立真残差）**solve 2.367 s / 4.98e-10 PASS**，
对现役 [2,1,2,1] 3.822 s = **1.61×**。

## 6. 跨格子规律（定稿）

1. **mg-grid 是唯一有量级的第一旋钮**：2⁴→4⁴ 使粗张量 3.74 GB→234 MB、
   粗层 8.87→1.98 s、外层 67→60 cycle；同配置 grid2 14.038 s（FAIL）
   vs grid4 6.803 s（PASS）→ **2.06×**。其它 L 先按 block=4
   （Vc=V/256）起步，再用 1e-9 门复核。
2. **ortho 内核限制**：null 构建的 CGS2 要求 block 体积 ≤4096
   （c128 的 `local_dim×16 B ≤64 KB`）；4⁴ 可，t-block 8（6144）
   返回 status 4；更粗的 t 块需要分块/global ortho。
3. **E 在 grid4+fine64 上的最优点在 16 之上**：E16 5.553 s（56 cycle）、
   **E20 4.892 s（47 cycle，PASS）**、E12 6.666 s（FAIL）。E20 用更强的
   粗空间把 cycle 压低 16%，粗层成本（∝E²）仅微增（1.81→1.75 s）。
   E12 在 grid2 上曾显得更快（11.98 vs 14.04），但 grid4 上不成立。
   **E24 是边界**：4.836 s（比 E20 快 1%）但 1.236e-9 FAIL ⇒ E20 是
   过门最优点；E22 潜在收益 <1% 未测。更大 L 可先 E16 再按 1e-9 门
   逐步升 E。
4. **mu/cmi 是质量门，最优点随 smoother 精度移动；E20 还需收紧 atol**：
   E20+fine64 在 atol=1e-9 下的真残差会漂到 1.24–1.26e-9（mu8/10 均
   FAIL），生产必须 atol 5e-10（t=0 5.976e-10、t=6 4.605e-10，均
   <1e-9）。c128 smoother 下
   mu8/cmi8 是过门最低值（mu6 6.632/1.030e-9、mu4 6.714/1.201e-9、
   mu10 6.858/1.093e-9、cmi4 7.285/1.011e-9、cmi2 17.438/1.263e-9、
   cmi16 6.812 无收益）；fine64 下最优点移到 **mu10**（mu8 在
   0.96–1.07e-9 漂移）。质量门参数必须按 smoother 精度重扫。
5. **halo wait 随消息字节缩放**：grid2 295 KB→4.47 s；grid4 18 KB→
   0.15 s；粗张量/消息越小越好。
6. **ctol 在 V 基下无影响**（1e6/1e8/1e9 的残差逐位相同）；restart 保持
   5（10 等价 6.815；0 退化到 20.052 s/3.885e-9）；outer 用 FGMRES
   （bicgstab 13.379 s，+97%）；smoother MR/chebyshev 等价（6.798）。
7. **c64 粗层（V3）已修复（R1）**：历史上的 mixed 外部 cache "no-op"
   根因是 `apply_mg_prec_mixed` **缺少 mu_post fine 平滑**（纯粗校正，
   mu_pre=0）。补上与 S 路径一致的 10 步 post-smoothing（含 fine64
   分支）并允许 mixed+fine64 共存后，mixed 路径 **4.415/4.423 s
   PASS（3.04×/2.99×）**，成为新最佳（mu8 进一步到 **4.279/4.275 s，
   3.14×/3.09×**）；mixed 的 coarse 计数器仍不更新
   （coarse_solve=0 是仪表缺口，不是 no-op）。
8. **PG 线关闭（两种左基）**：U=SV/|SV|（SVD 型）20.0–20.9 s、
   U=γ5V（γ5-Hermitian，A_c 严格 Hermitian）21.44 s，均被 FGMRES
   门控停用（3 次、2000 cycle、残差 5.6–8.7e-9）。不是参数问题，而是
   PG 修正与现有门控/粗解守卫的匹配问题；继续需改门控或换粗解器。
8. **报告 status 用的是 worker 的 atol，不等于生产门**：t=6 在
   atol=5e-10 下真残差 5.042e-10 被 worker 判 FAIL（差 0.8%），但按
   生产门 <1e-9 通过。引用数字必须同时写 atol 与独立真残差。
9. **运行时参数已到边界**：capped 相 0 个候选达标；c128 smoother 配置
   全部 ≥6.6 s，ctol/restart/cheb/cmi16 的差异 <1%。**增益来自
   build-time 的 grid4（2.06×）、E20（相对 E16 约 1.12×）与 env 的
   fine64（1.24×），不是运行时调参。**

## 7. 复现与作业

- 构建：`build_full_mg_cache.py --lat 24 24 24 64 --dof 12 16
  --mg-grid 4 4 4 4 --nv-iters 3 --dtype c128 --build-device cuda
  --boundary-phase 1 1 1 -1`（需 `PYQCU_MG_QUDA_SETUP=1`）。
- 求解：`pyqcu/testing/simple/mpi/solve_case.py --backend cuda --levels 2
  --outer fgmres --smoother mr --mu-post 10 --coarse-max-iter 8
  --coarse-tol-factor 1e9 --restart 5 --dof 12 16 --mg-grid 4 4 4 4
  --ranks 4 --grid 1 1 1 4 --coarse-cache <grid4 cache>`；fine64 需
  `PYQCU_MG_FINE64=1`。
- 作业：tune 75484590（42:52，1 node/4 tasks/4 DCU）；grid4+fine64
  75484653/75485078；t=6 75484928/75485145；f64 扫描 75484747；
  多源批量 4 源自旋 75506204（P1）/75509644（P1 基线与 P2 块臂，
  Elapsed 04:0x，4 DCU/16 CPU）；V-cycle ABI smoke
  75508274/75508395/75508512（各 1 task/4 CPU/1 DCU，Elapsed 0:14–0:20）；
  块发散追踪 75510014（Elapsed ~1:50 后人工 scancel）；标量对照
  75510331（4 DCU/16 CPU）。
- 结束 `squeue` 为空；全部数字来自作业日志/JSON。

## 7.1 正式回归门（2026-12-12 03:30）

本会话的 C++ 改动（halo 逐 slot staging、Irecv 提前、`prof_halo_pack/
wait`、no-hdg 分支）与 builder 改动（`--build-left`/`--left-gamma5`、
`torch.cuda.empty_cache`）通过正式快速门 **30 PASS / 0 FAIL / 0 SKIP**
（`python -m pyqcu.test --quick`，作业 75491637，3:39，1 DCU）。
快速门不承载性能结论（单样本、无中位）。
R1 修复（`apply_mg_prec_mixed` 的 mu_post 平滑 + mixed/fine64 共存，
库 sha `5f1a9931…`）后另提交 75492577 复核同一门：**30 PASS / 0 FAIL /
0 SKIP**（3:29）；R1 改动无回归。

阶段收尾复核（75510878，当前库 sha `5f5535e7…`，含 P2 持久 V-cycle
ABI 与 A 版参考源）：**30 PASS / 0 FAIL / 0 SKIP，rc=0**（3:29）。

## 8. 限制

- 单节点 4 rank、L24 单点；L32/L48 的块大小、E、mu 需按本报告第 6 节
  的规则重测，不得直接外推绝对秒数。
- t=0 源的本征矢未完全收敛（λ=0.412854，真残差 4.75e-7）；t=6 源
  9.98e-9；两者与 S 版历史输入一致，不影响同源对照。
- tune 的 reference 相为单样本；±1–2% 的差异不应解读为真实差异，
  正式结论以 warmup1/repeat2 的中位为准。

## 9. KUPL-QCU 同步规格（铺垫，不在本阶段实现）

> **2026-12-15 状态**：KUPL Legacy-MG 已完成本规格同步：菜单
> （FGMRES/CA-GCR/Chebyshev/W-F-K/BiCGStabL、零字默认、mu_pre/mu_post）、
> mixed c64 coarse + fine64 mirror（`PYQCU_MG_FINE64_RECOMPUTE_CLOVER=1`
> 回退 float 重算）、粗层语义/门控对齐；L24 同配置达成 **5.813×**
> （median 23.315 s vs 同库 BiCGStab 135.534 s）≥ CUDA 5.68×；
> 证据与当前未完成项见 `logs/v20261215.txt`、`logs/v202612150426.txt`。

下一阶段把 S 版 Legacy-MG 生产路径同步到 KUPL 时，CUDA 侧需要被镜像的
语义（本阶段已定稿）：

- **层级/资产**：33 块 Galerkin、E20/nv3、mg-grid 4×4×4×4、coarse
  6³×8；cache 为同格式 HDF5（c64 构建：lonv/hnn/hdg/sit 均 c64；
  文件 1.03 GB）。KUPL 若构建/读取必须用同端生成器与同一 identity。
- **求解参数**：levels 2、FGMRES + MR、mu_pre 0 / mu_post 6（mu10 为
  裕度选项）、cmi 8、ctol 1e9、restart 5、atol 5e-10（1e-9 会漂移
  0.92–1.26e-9）；停机 `rn² < atol²·‖b__o‖²`，单 rank 每 50 迭代一次
  周期真残差刷新（多 rank 刷新未启用）。
- **混合精度**：`PYQCU_MG_COARSE_C64=1`（粗层 c64）与
  `PYQCU_MG_FINE64=1`（fine 平滑 c64 镜像）是 CUDA 侧开关；KUPL 的
  `--mixed-coarse` 是另一条路径，语义不可混用。
- **批量**：`--num-src N` 的 MRHS 语义（一次进程/层级、逐源
  `out.srcK.h5`、逐源独立真残差与报告行）；`--two-stage` 与
  `--block-solver` 是 CUDA-only 实验入口（块 Krylov 已判负）。
- **ABI**：`cpp/cuda/qcu/python/pyqcu.h` ⇄ `pyqcu/cuda/qcu/qcu_api.pxd`
  ⇄ `qcu.pyx` ⇄ `pyqcu/kupl/qcu.py` 同步；门是
  `pyqcu/test/kupl_qcu.py`（KUPL 必须覆盖 CUDA 集合减去
  `cuda_only_names`；当前 CUDA-only = A 版物理 prolong/restrict/
  coarse-solve、`applyCloverDiracQcu`、P2 的三个
  `applyCloverMultigridPreconditioner*Qcu`）。
- **已知差异**：CUDA 的多 rank 粗层 halo 与 mixed c64 计数器更新、
  KUPL 的 NUMA/OpenMP 绑定与 `KuplSet` 注册表（`set_ptrs` 槽是
  "KUPL" 令牌而非裸指针）保持各自实现，不得互相移植指针约定。
