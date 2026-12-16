## levels=3：何时有收益、代价与已知边界（2026-12-13 实测）

**结论**：levels=3 的收益来自「每 V-cycle 的粗求解变便宜」，不是迭代数
下降。是否划算取决于 **L2 粗层是否有意义**：

| 层级 | L2 粗格 | 迭代 | 墙钟 | 判定 |
|---|---|---|---|---|
| block-4 levels=2（生产） | — | 76 | **6.39 s** | 最快，生产配置 |
| block-2 levels=2 | — | 103 | 23.01 s | 基线 |
| block-2 levels=3 | 4³×4（E8） | 101 | **14.20 s** | 同层级 −38%（正） |
| block-4 levels=3 | 2³×2（E8） | 1955 | 40.66 s | 退化，负 |

- **L2 必须足够大**：2³×2 的 L2 不提供有效校正且触发 FGMRES 预条件门
  （迭代 ×26）；4³×4 才有效。
- **cmi 对三层级无影响**（L2 求解已廉价）；**mu_post 10 使迭代 −25%
  但墙钟 +9%**，不划算。最优仍是 cmi 8 / mu 6。
- **构建代价**：transition-2 的 stencil 曾是 PyTorch 逐点探测（批量后
  `build_stencil_mt(batch=True)`），成本 ∝ 父级粗体积：block-2 的
  4096 个父级粗点需 **2150.9 s**（32768 probes）；block-4 的 512 点
  仅 0.2 s。一次性构建、可缓存复用（ranked cache + `.d` 旁挂目录，
  发布时必须连同目录一起拷贝）。
- **C++ tagged transition builder（2026-12-13 已验收，CUDA 默认）**：
  与 L1 同款 33-run tagged 方案，探针段 **5.72 s**（对 torch 的
  2150.9 s 为 376×）。L32 block-2 的 L2 构建总耗时 **323.3 s**
  （null 逆迭代 213.6 s + 探针 5.72 s + 8.9 GB 父 cache 读入约 104 s），
  对 torch 根的 2364.6 s 为 **7.3×**；**剩余大头是两条路径共用的
  null 构建**，不是 transition 探针。数值验收：L8 c128 A/B
  sit/hnn/hdg ≤1.9e-13；L32 c64 与 torch 根的 levels=3 解**迭代数
  完全一致**（101 it，14.18 s vs 14.16 s）。CUDA 上默认走 C++，
  `PYQCU_MG_TRANSITION_CPP=0` 回退 torch；CPU 永远走 torch。
  构建路径另加中心块条件数门（`gate_sit_condition`），坏 stencil
  不能发布。
- **transition null 容差不可调（2026-12-13，作业 75685813，负结果）**：
  transition-2 的 null 构建占 L2 构建 323.3 s 中的 213.6 s，硬编码
  相对容差 5e-5。新增 `--transition-nv-tol` 后扫 1e-2 / 2e-1：构建
  分别降到 145 s / 105 s，但 levels=3 均 **2000 it 不收敛**
  （残差 3.7e-8 / 4.9e-8）。原因是 transition 基只做**单轮**逆迭代，
  而 L1 builder 是 3 轮子空间迭代 + 轮间块正交化，所以 L1 能用 2e-1。
  **容差不是可调项**；多轮子空间迭代（`--transition-nv-rounds`）
  同轮实测：3×2e-1 质量崩溃（2000 it）、3×1e-2 质量好但更慢
  （373 s）——也不是杠杆。
- **transition 内层求解 C++ 化（2026-12-13，CUDA 默认）**：torch 的
  `give_null_vecs` 每列 ~27 s（每次 matvec 物化 33 个 rolled 张量），
  probe 71.8 s。用 V-cycle 同款融合核
  （`applyMultigridCoarseDslashWideQcu` + `applyMultigridACoarseSolveQcu`，
  零初值 5e-5）复现同一 `v <- v - A^{-1}(A v)`，L32 block-2
  **L2 构建 323 → 39 s**（probe 6.6 s），levels=3 **107 it**
  （参考 101，+6%）；L24 生产形状链（c64 E16 block-2 nv3 L1）构建
  **30 s**、levels=3 **89 it / 5.33e-10 / 4.58 s**。CUDA 默认走该路径，
  `PYQCU_MG_TRANSITION_INNER_CPP=0` 回退 torch（CPU 永远 torch）。
  `setup_validation.inner_solver` 记录 `cuda-fused` / `torch`。
- **host demux 的 GPU 版本（2026-12-13，opt-in
  `PYQCU_MG_DEMUX_GPU=1`，tagged 与 transition 两 launcher）**：每粗点
  一 block（33-target 正规方程 + Cholesky + 逐 (out,in) 求解 +
  multiplicity 分摊），q/tags 直读设备、stencil 直写设备。L24 stencil
  **5.0 → 4.5 s**、L32 in-run ABBA **15.7 → 13.8 s（−12%）**，迭代/
  真残差不变；stencil 值与 host 路径差 ~1e-9（GPU FMA 收缩），默认
  仍是 host demux。两个实现陷阱：shared 里 double2 缓冲必须 16 B
  对齐（3×33 个 int = 396 B，需补到 400 B）；shifted 系数写到
  **center** 而不是 target（写错时 sit 对、hnn/hdg 全错）。
- **subtract 的 shared-staging tile（2026-12-14，L32 实测）**：
  逐 run subtract 每次读 144 个 Clover 复数，528 次调用 ≈ 640 GB。
  批量摊销有两个坑：**调用重排无效**（`source` 是当前 run 的已填充
  奇数场，不是 dslash2 输出——批量后会读到陈旧 src）；**一站点一
  block 的 staging 更慢**（L32 subtract 8.15 s vs 逐 run 3.3 s：同一
  站点的 144 个元素相隔 `sites` 个复数，每次 load 独占一条 cache
  line）。正解是 **block 覆盖连续站点 tile**（staging 沿 site 连续
  → 合并访问），shared `clover[144×tile]+src[examples×12×tile]`，
  tile 按 `(144+group×12)×tile×16 ≤ 40 KB` 自适应（c128/32 runs → 4）。
  L32：subtract **3.27 → 1.64 s**。
- **Clover 6×6 结构门控也适用于 setup 相位（2026-12-14）**：用
  `clover_schur_matrices_block_diagonal(clover_ee_inv, clover_oo,
  set)`（与求解器同一门、同一对缓冲）判定后，onsite inverse 与
  subtract 走 `<T,true>` 模板：每行只读/只算自己 6 列（跳过的块
  元素严格为 0，跳过不改变结果）。L32：inverse **2.73 → 1.33 s**、
  subtract 1.64 → 1.47 s；`PYQCU_MG_STENCIL_PROF=1` 打印
  `clover6=0/1`。任意 dense/外部 Clover 自动回退 12×12。
- **L32 setup 的 run-to-run 非确定性（2026-12-14 校准）**：同一库、
  同一输入重复两次得到 **127 it / 5.87e-10** 与 **129 it /
  5.98e-10**，两份解向量相对差 8.2e-10（= atol 量级）。因此
  ±2 迭代、残差 ±3% 的变化**不能**作为「stencil 被改坏」的证据；
  判据是量级（结构性错误会给 O(1) 解差或迭代爆炸）。
- **contraction 的寄存器溢出（2026-12-14）**：`sums[33]`（c128 =
  66 double/线程）必然溢出 local memory。run 分块（kRunChunk=16）
  后 **2.32 → 2.07 s**；逐 run 的 site 求和与 comp 归约顺序不变 →
  逐位一致。launcher 的 shared 请求按编译期 chunk 布局（最后一块
  更短也按全布局），不能按实际 chunk 缩——kernel 的 `v_shared`
  偏移是编译期常量。**之后两次尝试均中性**（写回并行化 + chunk16：
  2.108；null staging 去掉 10 次整数除法的 `quda_setup_null_index`
  → `(o*e+comp)*sites + local_site`：2.127；c128 tile 8→4：
  2.126，逐毫秒相同）。这些实验一起说明相位是 **staging 数据流
  的带宽/延迟受限（~62 GB/s，130 GB 左右）**，对 chunk、写回
  并行、整数索引、tile/占用都不敏感。再往下只能改数据流
  （按 coarse 块常驻 null、减少每 chunk 重复 staging）。
  **陷阱**：`kTile = (sizeof(T) <= 8) ? 8 : 4` 里 `sizeof(double)`
  也是 8，c128 从未走 4 分支——predicate 必须用
  `sizeof(LatticeComplex<T>)`（该缺陷曾让"改 tile"产生逐字节
  相同的二进制）。注意 `quda_setup_null_index` 的恒等式：
  blocked 元组 [E][e][Xc][bx][Yc][by][Zc][bz][Tc][bt] 的
  C-order 展平就是细格点 plain 索引——可直接换用，代价为零。
- **融合内层 vs torch 根的 stencil 不可直接比（2026-12-14）**：
  「L32 stencil A/B 6.95e-6」只属于 **torch 内层**构建（其 `lonv`
  sha 与 torch 根相同）。融合 C++ 内层（当前默认）的基不同
  （`lonv` sha 709b57ac vs 56c1241b），stencil 与 torch 根差
  1.5e-1 量级**不是缺陷**；融合根以 galerkin 自检（4.55e-6）和
  levels=3 迭代数（107 vs 101，均 PASS）验收。比对参考根前
  先用 `logical_dataset_sha256` 核对 on-disk 数据与 manifest
  是否一致（torch 根 78a5f6e5 等逐项一致）。
- **链路要求**：transition 根的 identity 必须继承父级
  `boundary_phase`/`t_boundary`、用**粗层 dtype**（`PYQCU_MG_COARSE_C64=1`
  时为 c64），且 `legacy_mg_cache_shapes` 的 `fine_dof` 是 `dof[0]`
  （E_parent），不是硬编码 12；ranked root 没有 `lonv_l`，
  `load_coarse_assets(with_left=True)` 必须容忍 `KeyError`。
- **粗层 t 维**：L2 的全局 t 必须 ≥ rank 数（t 分割），否则
  `local coarse extents must be positive` 报 0；block-4 的 2³×2 只能
  ≤2 rank。

### AC9R raw point MG 对照与 FGMRES 参数扫描（2026-12-16）

- **满血 QUDA MG n6 post8（AC9R，raw LIME point 源，solve median）**：
  L24 r4 c64 0.13222 s / c128 0.20665 s；L32 r4 c64 0.25550 s / c128
  0.40577 s；L48 r8（grid [2,1,1,4]）c64 0.87348 s / c128 1.51990 s
  （均 4 it c64 / 6 it c128，PASS；QUDA_GCR_INVERTER + MG）。
- **Legacy-MG FGMRES 生产 outer 最优扫描（L24 r4 raw point，E20/mg-grid
  4444/nv3，`solve_case.py`）**：默认 mu_pre 0/mu_post 6 为 9 it / 0.4257 s；
  提高 post 或加入 pre 平滑显著减迭代：mu_pre 1/mu_post 10 → 5 it /
  0.312 s；**mu_pre 2/mu_post 12 + E16（`--dof 12 16`）→ 4 it /
  0.27374 s / 真残差 2.95e-9 / setup 8.23 s**（最优 FGMRES 生产配置）；
  mu_pre 3/mu_post 12 E16 0.2847 s；mu_pre 0/mu_post ≥12 变慢；E24 崩坏
  (69 it)；FINE64/COARSE_C64 混合层级 0.41–0.44 s 慢于均匀；restart 5→10、
  nv-iters 3→4、chebyshev 无增益。c64 同步最优：mu_pre 1/mu_post 10 E16
  0.1589 s，**mu_pre 2/mu_post 12 E16 → 3 it / 0.13839 s**（仍略慢于
  QUDA c64 MG 0.13222 s 1.05×）。
- **L32 r4 raw point**：c128 均匀 E20 mu_pre 1/mu_post 10 → 5 it /
  0.65721 s（setup 39.4 s，`PYQCU_MG_SETUP_SYNC_ALLOC=1` 同值）；mu_pre 0/
  mu_post 6 → 9 it / 0.8794 s；**注意：L32 r4 上 E16（`--dof 12 16`）均匀
  c128 in-run setup 在 AC9R 触发 VMFault（c64/FGMRES 失败；E20 正常），
  且 batch 33 会 OOM（c128 33-run batch 超过 16 GB，需 `--build-batch-size 4`）。
  c64 Legacy-MG：`bicgstab` outer 20 it / 0.20184 s（QUDA 0.25550 的 0.79×）。
- **`outer bicgstab`（事实弃用，仅消融）**：L24 r4 c64 0.10304 s（E16，20 it）、
  c128 0.19130 s（25 it）——实现上是 deflate 起点一次 V-cycle + fine-only
  BiCGStab(2)，不应当作 MG 生产配置宣称；L32 r4 c128 0.41930 s（26 it）。
- **L48 r8 raw point（AC9R 16 GB DCU）**：默认（非直读输入、batch 4/2）
  in-run setup OOM；用 `--gauge-direct --gauge-sha256 … --source-direct`
  + 最小 batch（c64 2 / c128 1）+ E16 后 PASS：c64 `bicgstab` 20 it /
  0.72835 s / setup 48.02 s（QUDA c64 MG 0.87348 s → PyQCU 快 1.20×）；
  c128 `fgmres p1m10`（`PYQCU_MG_COARSE_C64=1`）5 it / 2.24729 s /
  setup 57.08 s（QUDA 1.51990 s → QUDA 快 1.48×）；c128 `bicgstab`
  26 it / 2.38609 s。QUDA 满血 MG 三档：L24 r4 c64 0.13222 / c128
  0.20665；L32 r4 0.25550 / 0.40577；L48 r8 0.87348 / 1.51990 s。
- L24/L32/L48 raw point 上双方最佳求解器仍是 standalone 混合 BiCGStab；
  Legacy-MG FGMRES 生产最优参数 `mu_pre=2/mu_post=12` + E16 在 L24 r4
  把 c128 差距从 2.05×（默认 mu6）缩到 1.32×、c64 1.05×；证据
  `logs/v202612162056.txt` 与 `docs/kunshan_pyquda_pyqucu_benchmark.md` §6.9。
