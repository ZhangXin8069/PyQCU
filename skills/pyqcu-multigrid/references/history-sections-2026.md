> **⚠ 2026-12-17 口径警示**：本历史文件中的 AC9R/Kunshan QUDA 数值均为旧协议
> `QUDA_ENABLE_TUNING=0` tune-off；小 E 是假 MG，已从新主数据剔除（不得再测/展示）；
> 旧 Legacy-MG 条目为其他配置，非对齐 `mg_best`；对齐最佳配置 + 满血 tuned
> QUDA 主数据见 `logs/v202612170959.txt`、aligned 工作簿 v2 与 benchmark §6.10.1。
> **2026-12-17 晚第三次严重错误**：v2 `qcu_mg_best` in-run 行因 null-builder
> `clover_odd_inv=clover_even_inv` 别名被 symmetric BiCGStab 当 A_oo^{-1}
> 而作废（FGMRES-GATE 关闭预条件：mu10 1934 it/9.34 s vs 显式 cache 51 it/
> 1.943 s；tuner 选 mu35 4.28 s）。修复=`multigrid.cu` 强制 `SYMMETRIC=0/EVEN=0`
> + `lattice_clover_bistabcg.h` alias fail-closed；v3 重测见
> `logs/v202612172050.txt`；发布前必须 gate_events=0 且显式 cache A/B 一致。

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
- **in-run tagged setup 默认 device demux（2026-12-21，
  `logs/v202612152206.txt` §69）**：Python
  `_distributed_mg_cache.py::build_in_run_mg_assets` 在 in-run CUDA stencil
  调用期间默认设置 `PYQCU_MG_DEMUX_GPU=1`（`PYQCU_MG_INRUN_HOST_DEMUX=1`
  回退 host；cache builder 保持 host）。同节点 A/B（76262376）：
  L24 setup 6.069→5.419 s（−10.7%，stencil_total 2.103→1.395）、
  L32 15.030→12.639 s（−15.9%，stencil_total 6.128→4.030），全部 PASS
  且 `preconditioner_gate_events=0`；默认路径复核 L24 5.407 s / L32
  13.029 s（76262503），正式快速门 30/30 PASS（76262760，111.24 s）。
  三样本（76263242）：L24 median 5.508 s（5.505–5.531）、L32 median
  12.916 s（12.712–12.978），均 PASS/gate0；L8 coarse-2 单 rank
  （76262996）默认 PASS 16 it / 4.121e-10 / setup 0.449 s。GPU demux
  相位剖析（76263584）显示 demux 仅 0.03/0.13 s，stencil 相位合计
  1.33/3.65 s（contract 0.54/1.77）；剩余临界路径为 null builder
  3.61/7.77 s 与 lonv exchange 0.43/1.08 s（§69–§72）。
- **正结果：lonv 本地层拷贝与交换重叠（2026-12-21，
  `logs/v202612152206.txt` §76）**：`_exchange_lonv_patch` spatial_direct
  快路径本地层拷贝放后台线程，与 metadata/pack/Alltoallv/unpack 重叠
  （槽位不相交，finally join 并传播异常）；默认开启，
  `PYQCU_LONV_OVERLAP_LOCAL=0` 回退同步。同节点 A/B 76265429：
  L24 lonv 0.401→0.331 s（−17.5%）、setup 5.432→5.278 s（−2.8%）；
  L32 lonv 0.805→0.688 s（−14.5%）、setup 12.290→12.141 s（−1.2%）；
  默认复核 76265601 与 L8 单 rank 76265797 均 PASS。重叠默认三样本
  （76266129，c10r3n19）：L24 median 5.198 s、L32 median 12.053 s，
  全部 PASS/gate0。
- **正结果：分布式 c64 BiCGStab 单流化（2026-12-21，
  `logs/v202612152206.txt` §77）**：`lattice_clover_bistabcg.h` 新增
  `_run_distributed_c128_single`（`PYQCU_BISTABCG_SINGLE_STREAM=1`；全部
  kernel/copy 走 main stream，每迭代显式侧流 sync 6 个消除、host sync
  9→3，算术不变）；in-run c64 null builder 默认开启（
  `PYQCU_MG_INRUN_LEGACY_STREAMS=1` 或 `PYQCU_BISTABCG_SINGLE_STREAM=0`
  回退五流；cache builder 保持五流）。L16 4-rank 资产 `lonv/hnn/hdg/sit`
  与旧库/无 env 候选逐位相同、内层 342 it 不变；同节点 A/B 76268863
  （c10r3n01）L24/L32 null_s −5.3% / −5.2%，但 c10r3n19 干净节点 ABBA
  76270089 显示 L32 中性（null_s −0.5%、total +0.5%），收益以 L24 为准。
  合并库 `d7a5ca27…` 三样本 76269804（c10r3n19）：L24 median 5.156 s、
  L32 12.060 s，全部 PASS/gate0；快速门 76269831 30/30 PASS。旁注：
  in-run c64 层级的 `PYQCU_CLOVER_BISTABCG_MIXED` 是 no-op（float 实例化）。
- **正结果：null builder 跨列复用算子探针/compact 打包/预热 Ax0（2026-12-21，
  `logs/v202612152206.txt` §78）**：`SolverWorkspace` 缓存
  `clover_schur_matrices_block_diagonal`、`pack_clover_compact` 与 warm-start
  `A*x0`（key=算子/x0/gauge/set 指针；`multigrid.cu` 每个 null build 入口调用
  `clear_operator_cache()`）；in-run c64 null builder 默认
  `PYQCU_BISTABCG_OP_CACHE=1`（`=0` 回退逐列重算；cache builder 保持旧默认）。
  L8/L16 资产 `lonv/hnn/hdg/sit` 与旧库/无 env 候选逐位相同、内层迭代不变
  （L8 288、L16 342、L24 925、L32 1020）。同节点 A/B 76271174（c10r3n11）：
  L24 null_s 3.0466→2.9463 s（−3.3%）、setup total 5.1718→5.0722 s（−1.9%）；
  L32 null_s 6.7796→6.6816 s（−1.4%，total +0.1% 噪声），stencil_seconds
  不变；L32 on_1 一次偶发 outer FGMRES-GATE（PASS，无 cache 的 76270438
  亦出现）。合并库 `983f2609…` 三样本 76272375（c10r3n12）：L24 setup
  median **4.966 s**、L32 **12.021 s**（全部 PASS/gate0）；快速门 76272207
  30/30 PASS（182.99 s）。
- **中性/负结果：null builder fast-sync 跳过冗余 stream sync（2026-12-21，
  `logs/v202612152206.txt` §79，已回退）**：`PYQCU_BISTABCG_SYNC_FAST=1`
  （需同时 `OP_CACHE=1`/`SINGLE_STREAM=1`/`ODD_ONLY`）跳过约 30 次冗余 host
  stream sync；L8/L16 资产逐位相同、内层迭代不变。顺序小格行看似 null_s
  -7%，但 L16 受控 ABBA 仅 -7.2%（固定 ~0.04 s），生产格点 L24/L32 ABBA
  无收益（L24 null_s -0.44%/total +0.4%；L32 null_s +0.1%/total +0.2%），
  kernel 时长掩盖 host sync 空隙；已回退源码与库（恢复 `983f2609…`）。
- **负结果（非逐位）：demux 预计算 M=N^{-1}T^H（2026-12-21，
  `logs/v202612152206.txt` §90，已回退）**：33 线程解 M 再乘 q，
  L32 stencil_s −1.70%、L24 −0.29%，但 L16 4-rank 资产产生 ~1e-11–4.7e-10
  double 舍入差异；违反逐位资产门，不采纳，保持 `39ab2005…`。
- **负结果：probe source AoS + staging 重排（2026-12-21，
  `logs/v202612152206.txt` §89，已回退）**：probe_fill 增写 AoS
  probe source、contract probe_shared 改 comp-fastest；L8 资产逐位，但
  L24 contract +8.5–8.7%、L32 −2.5–2.7%，dslash1 +4%（疑似额外写污染
  L2），净负；保持 `39ab2005…`。
- **负结果：contract chunk33/512 线程、dslash2 occupancy1、raw 复用
  （2026-12-21，`logs/v202612152206.txt` §87，均回退）**：contract 单
  chunk33 tile4/tile3 155 VGPR→1 block/SM，L32 contract 0.925→1.290
  （+39.5%）；512 threads 115 VGPR 但粗点并发减半，L32 +9.1%；原
  `wilson_dslash_dual` `(256,1)` 0 spill 但 dslash2 L32 +2.0%；显式
  raw[12] 复用与 LLVM 已有 CSE 等价（库 sha 不变）。资产 H2D copy
  0.04/0.08 s、ortho 0.033/0.091 s（76297785）；block-size 128/64 慢于默认
  256（null_s L24 +3%/+6%、L32 +2–3%，76299113）。
- **正结果：left null / Clover AoS prepack（2026-12-21，
  `logs/v202612152206.txt` §88）**：`multigrid_quda_null_to_aos<T>` 32×32
  共享 tile 转置 + `multigrid_quda_clover_to_aos<T>` 72-entry 打包，仅 float
  dual_batch setup 各一次（L32 额外显存 ~1.1 GB）；contract FromProbe 的
  v_shared/c_shared staging 改 comp-fastest 连续 128B 读，fallback SoA 不变。
  同节点 ABBA 76302336（c10r3n11，16 CPU/4 DCU，00:10:15，16.99 GiB，
  base `dc7c16e9…`）：contract L24 0.3000→0.2825 / L32 0.9240→0.8705
  （各 −5.8%），stencil_seconds 0.7122→0.7004（−1.65%）/ 2.0554→2.0193
  （−1.76%）；L8/L16 资产逐位相同。最终库 `39ab2005…` 三样本 76302681：
  L24 total median 4.5256 s（stencil_s 0.6998）/ L32 10.8278 s（2.0227），
  相对 fed9 累计 stencil −23.64%/−24.15%；L16 最终库资产逐位相同；快速门
  76302877（c10r3n19，00:04:05，3.64 GiB）**30/30 PASS**
  （223.17 s）。
- **正结果：dual_null 去 spill（2026-12-21，`logs/v202612152206.txt`
  §86）**：`wilson_dslash_dual_null` 由 `(256,2)` 的 128 VGPR + 41–43
  spill/private100 B 改为仅该 kernel `__launch_bounds__(256,1)`，资源
  146/190 VGPR、0 spill、private0；每 hop tag ncs 移到 get_u 前一次计算。
  同节点 ABBA 76295092（c10r3n11，4 tasks×4 CPU/4 DCU，00:10:22，
  12.37 GiB，对比上一提交 `53eb957e…`）：L24 stencil_seconds
  0.7789→0.7124 s（−8.54%，dslash1 −27.6%）、L32 2.1988→2.0606 s
  （−6.29%，dslash1 −23.6%），dslash2/contract 不变；L8/L16 资产逐位相同，
  全部 PASS/gate0。preU(2 blocks) 单独略慢（profile 76294798 dslash1
  0.2625/0.6410 vs 53eb 0.2515/0.6145），收益来自零 spill。最终库
  `dc7c16e9…` 三样本 76295613：L24 total median 4.5518 s（stencil_s
  0.7117）/ L32 10.7372 s（2.0542），相对 fed9 累计 stencil −22.3%/
  −23.0%；L16 最终库资产逐位相同；快速门 76295969（c10r3n05，00:04:15，3.56 GiB）**30/30 PASS**
  （234.47 s）。
- **正结果：probe-source 去重（2026-12-21，`logs/v202612152206.txt`
  §85）**：`multigrid_quda_probe_fill` 每 probe 只写一次 untagged null
  column；`wilson_dslash_dual_null<float,true,HopPhase>` 每 hop 读 raw
  source 后乘邻居 coarse tag（gauge/Clover 仍 pair 共享），dslash1 中间
  写 `src_batch` 空闲对立 parity 半区；contract FromProbe 每 tile 只读
  一次 probe tile 到 shared，显式 FMA 序列匹配 tagged fill 舍入（L8/L16
  资产逐位）。同节点 ABBA 76293001（c10r3n11，4 tasks×4 CPU/4 DCU，
  00:10:21，14.75 GiB）：L24 stencil_seconds 0.9183→0.7790 s（−15.16%）、
  L32 2.6616→2.2086 s（−17.02%），fill −96%、contract −18.8%/−23.8%、
  dslash1 −7.7%/−11.2%；setup total −4.44%/−7.83%，全部 PASS/gate0。
  最终库 `53eb957e…` 三样本 76293717：L24 setup median 4.6859 s
  （stencil_s 0.7790）/ L32 11.0573 s（2.2054）；L16 最终库资产逐位相同；
  快速门 76294064（c06r2n07，00:03:51，3.14 GiB）**30/30 PASS**
  （208.62 s）。
- **负结果：dual-run pair 网格批处理（2026-12-21，
  `logs/v202612152206.txt` §84，已回退）**：2D grid `(pair, blocks)` 共享
  L2 gauge，float Clover 123 VGPR/0 spill、L8/L16 资产逐位相同；同节点
  ABBA 76288740（c10r3n11，4 tasks×4 CPU/4 DCU，00:10:41，13.5 GiB）L24
  stencil_seconds +9.2%、L32 +28.9%（prof dslash1 +11.8%/+59.3%、
  dslash2 +16.0%/+67.7%、contract 不变）：跨 run 多流破坏 DRAM 局部性。
- **正结果：tagged stencil dual-run 融合 Wilson dslash（2026-12-21，
  `logs/v202612152206.txt` §83）**：`wilson_dslash_dual<T,ApplyClover,HopPhase>`
  （float clover 122 VGPR/0 spill，nonclover 128/5 spill）每 hop 复用 gauge、
  Clover epilogue 复用 clover_entry，`multigrid.cu` 每两 run 成对（复用
  even_inverse 空 parity slot）；L8/L16/L24/L32 全部资产逐位相同。同节点
  ABBA 76287181（c10r3n11）：L24 stencil_seconds 0.9763→0.9176 s（−6.01%，
  dslash1 −19.4%/dslash2 −5.6%）、L32 2.8068→2.6582 s（−5.29%，dslash1
  −17.0%/dslash2 −3.3%）；L24 total −3.19%（含噪声）、L32 total +1.79%
  （lonv/clover 噪声）；全部 PASS/gate0（偶发已知 gate1 1162 it PASS 不影响
  资产）。最终库 `fed9bcc2…` 三样本 76288064
  （c10r3n11）：L24 setup median 4.7417 s（stencil_seconds 0.9164）/ L32
  median 11.8782 s（stencil_seconds 2.6668；best sample total 11.1327；
  L32 total 受进程开销/行噪声上偏），全部 PASS/gate0；L16 资产逐位相同；
  快速门 76288270（c10r3n02，00:03:29，3.7 GiB）**30/30 PASS**
  （194.75 s）。
- **正结果：分布式 BiCGStab 成对点积融合 kernel（2026-12-21，
  `logs/v202612152206.txt` §82）**：`lattice_cuda.cu` 新增
  `qcu_bypass_dot_pair_kernel<T,256>`/`_cublasDotPair<T>`，保持原 dot
  kernel 的 block 数/线程映射/shared 树/partials 顺序不变，把
  `_dot_pair_mpi` 两次 dot 合成一次 launch 并复用共享向量（dot 向量流
  10→6，c64 25 VGPR/c128 37 VGPR，0 spill/private）；L8/L16 资产逐位相同。
  同节点 ABBA 76284667（c10r3n11）：L24 null_s 3.0080→2.9397 s（−2.27%）、
  total 4.8485→4.7651 s（−1.72%）；L32 null_s 6.7490→6.6424 s（−1.58%）、
  total 11.4530→11.4325 s（−0.18%），全部 PASS/gate0。最终库 `2892658b…` 三样本 76285850
  （c10r3n11）：L24 setup median 4.7371 s（null_s 2.9022、stencil_seconds
  0.9760）/ L32 11.3038 s（null_s 6.6346、stencil_seconds 2.8126），全部
  PASS/gate0；L16 c64 与 c128 层级资产逐位相同；快速门 76286047
  **30/30 PASS**（188.41 s）。
- **正结果：contract `sums[]` 标量化消除 private stack（2026-12-21，
  `logs/v202612152206.txt` §81）**：`multigrid_quda_setup.h` 两内核的
  `sums[kRunChunk]` 因运行期下标保留在 private stack（fused c64 160 B /
  c128 272 B，non-fused 144/272 B）；固定 `kRunChunk` 展开 + `r<chunk` 守卫
  后 private=0、spill=0（fused 122/152 VGPR、non-fused 87/152），算术不变。
  L8/L16 资产逐位相同；同节点 ABBA 76279230（c10r3n11）：contract L24
  0.5365→0.3710 s（−30.8%）、L32 1.763→1.208 s（−31.5%），stencil_seconds
  −14.73%/−16.38%、setup total −8.60%/−4.19%，全部 PASS/gate0。最终库
  `5a50306a…` 三样本 76280694/76282920（c10r3n11）：L24 setup median
  4.8641 s（stencil_seconds 0.9780）/ L32 11.7439 s（stencil_seconds 2.7998），
  全部 PASS/gate0；L16/c128 L8 最终库资产逐位相同；快速门 76283169
  **30/30 PASS**（198.79 s）。
- **正结果：`wilson_dslash` HopPhase=true 无分支符号消除 VGPR 溢出
  （2026-12-21，`logs/v202612152206.txt` §80）**：fused `wilson_dslash` 的
  条件 `negate_vals(src)` 导致 DTK 无法跨 hop 复用寄存器（gfx906: c64
  256 VGPR+44 spill/private 180 B、c128 256 VGPR+575 spill/private 1580 B；
  `HopPhase=false` 仅 101/104 与 195/187 VGPR、0 spill）。改用按位 `&`
  条件 + 逐分量 `negate_hop ? -src[i] : src[i]`（取负时机/算术不变）后，
  c64 99/102、c128 169/184 VGPR，全部 0 spill/0 private。L8 单 rank/L16
  4-rank 资产 `lonv/hnn/hdg/sit` 逐位相同；同节点 ABBA 76276036
  （c10r3n11）：L24 stencil_seconds 1.3116→1.1455 s（−12.66%，setup
  total 5.1283→4.8947 s，−4.56%）、L32 3.7236→3.3616 s（−9.72%，setup
  12.3332→11.8057 s，−4.28%），dslash1+dslash2 合计 −22.7%/−20.0%，
  contract 不变，全部 PASS/gate0。最终库 sha `a3cc977a…` 三样本 76277279
  （c10r3n11）：L24 setup median 5.0057 s / L32 12.1111 s（stencil_seconds
  1.1425 / 3.3602，全部 PASS/gate0；L16 最终库资产逐位相同）；快速门
  76277571 **30/30 PASS**（112.90 s）。
- **负结果：null builder symmetric odd-Schur 预条件实验（2026-12-21，
  `logs/v202612152206.txt` §73，已回退）**：构建真实 A_oo^{-1} 开启
  symmetric（ODD_ONLY 仍关 even）可令 L24 null −22%、setup −11.5%，但外层
  105→125–130 it、solve +0.5 s；L32 setup −3.3% 外层持平。L24 容差扫描无
  甜点（0.18→124 it/5.075 s、0.17→116 it/5.245 s、0.16→100 it/6.372 s、
  0.15→90 it/6.616 s）；保持默认 `SYMMETRIC=0/EVEN=0`、`nv-solve-atol 0.2`。
- **负结果：contract 站点索引共享表缓存（2026-12-21，
  `logs/v202612152206.txt` §74，已回退）**：tile 开头写 `__shared__ int
  s_local_site[kTile]` 消除重复 decode；L24 contract −1.7%，但 L32 contract
  +1.7%、setup +0.08 s（额外 syncthreads 代价超过除法节省）；contract 仍为
  内存/同步瓶颈，不重复 hoist/共享表方向。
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
- **Legacy-MG FGMRES 生产 outer 最优参数**（`solve_case.py`，in-run setup）：
  `--outer fgmres --smoother mr --mu-pre 2 --mu-post 12 --mg-grid 4 4 4 4
  --nv-iters 3 --coarse-max-iter 1 --coarse-tol-factor 1e9 --restart 5`，
  E12（`--dof 12 12`；L24 c128 用 E8 `--dof 12 8`）：
  - L24 r4（含 2026-12-16 halo staging copy-stream 重叠，库 `5e13ac8e…`）：
    c64 3 it / **0.10341 s** / setup 2.69 s（比 QUDA c64 0.13222 快 1.28×）；
    c128 E8 4 it / **0.19996 s** / 3.465e-9 / setup 4.01 s（**快于 QUDA
    c128 0.20665 1.03×**）。默认 mu6 0.42575 s/9 it；重叠前最优 0.22929 s。
  - L32 r4：c64 3 it / 0.20793 s / setup 6.39 s（比 QUDA 0.25550 快 1.23×）；
    c128 4 it / 0.45894 s / setup 16.54 s（QUDA 0.40577 快 1.13×；E20 cmi1
    0.55135 s，重叠前 0.51909 s）。
  - L48 r8（直读输入 + 最小 batch，c128 `PYQCU_MG_COARSE_C64=1`；重叠对
    L48 无收益——跨节点网络主导）：c64 3 it / 0.78127 s（比 QUDA 0.87348
    快 1.12×；bicgstab cmi1 0.67580 s → 1.29×）；c128 4 it / 1.79144 s /
    setup 39.34 s（QUDA 1.51990 快 1.18×）。
- **扫描要点**：coarse-max-iter 8→1 显著省 coarse_solve（E16: 0.274→0.238 s，
  均 4 it）；E24 崩坏 69 it；E16 在 L32 FGMRES c64/c128 均 VMFault（rc=134，
  `PYQCU_MG_SETUP_SYNC_ALLOC=1` 无效）；E8 c64 FAIL（c128 E8 可用）；E12
  在 L24/L32/L48 均稳定。FINE64/混合层级、restart、chebyshev、nv4/nv5/
  nv-tol/nv-solve-atol 收紧、grid 4442/2222 均无增益；p2m12 是 4 it 的最小
  平滑组合（p2m11 退化为 5 it）。
- **`outer bicgstab`（事实弃用，仅消融）**：L24 r4 c64 0.10304 s（E16，20 it）、
  c128 0.19130 s（25 it）；L32 r4 c64 0.20184 s、c128 0.42018 s（26 it）；
  L48 r8 c64 cmi1 0.67144 s、c128 2.38609 s（26 it）。实现是 deflate 起点
  1 次 V-cycle + fine-only BiCGStab(2)，不应当作生产 MG 配置宣称。
- **工程边界**：c128 默认 batch 33 在 L32 tagged stencil setup CUDA OOM
  （`--build-batch-size 4`）；L48 默认输入/较大 batch 在 16 GB DCU in-run
  setup OOM（c64 batch 4 HSA 资源耗尽；c128 null-vector 转换需 5.27 GiB
  时仅余 3.34 GiB），直读输入 + batch 2/1 后通过。
- raw point 上双方最佳求解器仍是 standalone 混合 BiCGStab；证据
  `logs/v202612162056.txt`、`logs/v202612162122.txt` 与
  `docs/kunshan_pyquda_pyqucu_benchmark.md` §6.9。

---

### 批量生产：MRHS、c64 cache、持久 V-cycle（2026-12-12，L24 AC9R 实测）

- **生产最佳 set（2026-12-12）**：c64 构建的 cache
  `cache_c64_lv2_E20_mg4x4x4x4_tm1_nv3.h5`（1.03 GB，null 70.3 +
  stencil 44.0 = **120.7 s** 构建；c128 版 216 s / 2.06 GB），运行时
  `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`，FGMRES + MR，
  mu_pre 0 / mu_post 6、cmi 8、ctol 1e9、restart 5、atol **5e-10**
  （atol 1e-9 真残差会漂到 0.92–1.26e-9，必须 5e-10）。L24 4 rank
  原 [2,1,2,1] 基线 t=0 **3.82 s / 4.69e-10**、t=6 3.83 s / 6.22e-10；
  **2026-12-12 强扩展性结论：4 rank 改用 t-only `[1,1,1,4]`，
  t=0 中位 2.367 s / 4.98e-10（1.61×）**；A/B 与 c128
  cache 无回归。
- **MRHS（`solve_case.py --num-src N`，P1 生产默认）**：源 HDF5
  `data` 为 `[N,4,3,x,y,z,t]`，一个进程/一份 gauge+Clover+层级解 N 源，
  逐源 `out.srcK.h5`、逐源独立真残差与报告行。L24 4 自旋源
  （t=0 Laplace 本征矢按 spin 拆分）实测 3.93/3.77/3.84/3.84 s
  （合计 15.4 s），真残差 5.0–6.3e-10；对比 4 次独立生产运行
  （~216 s 作业墙钟）约 **2.6×**。注意 `--num-src 1` 不能读
  批格式源文件（shape 校验会报 `fermion must be [spin,color,x,y,z,t]`），
  单源请用单源文件。
- **two-stage（方向 1）**：c64 **MG** 阶段（不是 fine-only）给出 c128
  初值，抛光 28 cycle；L24 单解 3.727 s（-2.6%），多解摊销
  **1.96 s/解**（`--two-stage --two-stage-atol 1e-5`）。stage 每 cycle
  54.6 ms 与 c128 相同，单解收益有限、批量才明显；默认关闭。
- **持久 MG V-cycle ABI**（`applyCloverMultigridPreconditioner
  {Init,Qcu,End}Qcu`，CUDA-only、`pyqcu/test/kupl_qcu.py` 的
  `cuda_only_names` 豁免）：init 用全宇称场基址建层级（b_e/b_o/x_o 按
  `lat_4dim_SC` 偏移），apply 施加**一次** V-cycle 且参数是
  **odd-half Schur 向量**（`lat_4dim_SC` 个复数，与内部
  `apply_mg_prec(Z,V)` 一致），end 析构；注册表按
  `(set_ptrs, set_index)` 键控，必须与 `QcuSession` 同槽使用。
  1-rank L24 smoke：单次 V-cycle 把 Schur 真残差降到 **1.08e-3·‖b‖**、
  84–99 ms，apply 确定性逐位一致；init→apply×2→end 全 0。
- **强扩展性与分维方向（L24x64，2026-12-12）**：1→4 rank 接近平坦；
  **t 方向分维最优**（halo 面 = V/L_axis，t=64 最大且是内存最快轴）：
  4-rank t-only `[1,1,1,4]` solve **2.391 s**（warmup1/repeat3）vs 原
  现役 `[2,1,2,1]` 3.859 s = **1.61×**（同 4 DCU/同 cache）。8 rank
  （2 节点）：3D 网格 `[2,2,2,1]` 的 fine-only/MG/mixed 全部停滞（3D
  角 halo 缺陷）；**t-only `[1,1,1,8]` 可用**（solve 2.534 s / 63 it /
  4.81e-10），但比 4 rank 无增益且资源翻倍。t 分维的 mpio 发布慢已修
  （slab 对齐 `chunks=(1,1,*local)`：4 rank 0.175 s，原 ~2 min）。
  mg-grid 2 对照需 E20/mg2 匹配 cache（现有 E16 与 dof 20 不匹配，
  重建 OOM）。
- **Halo 内核守卫必须用面大小（2026-12-12 实测）**：send/recv 内核按面
  启动 `ceil(face/blockDim.x)` 个块（运行时 block-size 见 `PYQCU_CUDA_BLOCK_SIZE`）；守卫若用整体积 `lat_xyzt`，当面
  大小不是 128 的整数倍时最后一块的尾部线程会越界写 halo 缓冲/场内存。
  典型中招：8-rank `[2,2,2,1]` 的 t 面 = 12³ = 1728 = 13.5×128（64 个
  尾部线程），表现为 fine-only/MG/mixed 全部停滞而 1D/2D 网格正常；
  所有旧配置面大小可被 128 整除，所以此前从未暴露。修复：守卫用
  `lat_xyzt / params[_LAT_<axis>_]`（x/y/z/t 的 send+recv 共 8 个内核）。
- **块 Krylov 是负结果**：`pyqcu/testing/simple/mpi/block_solver.py`
  的右预条件块 BiCGStab（`--block-solver`）在 L24 生产算子上数值发散
  （递归残差 1.26→0.25→2e2→NaN，rcond 1e-10/1e-12 同），与
  `pyqcu/torch/solver/_block_krylov.py` 记载的块路径宽谱失效一致；
  合成 SPD 对照与参考实现一致（x 差 4e-7），非实现错误。多源生产
  仍走 MRHS；`--block-solver` 仅实验入口。标量 BiCGStab（B=1）虽能
  收敛（49 轮/34.2 s），但每轮 2 matvec+2 V-cycle，远慢于 FGMRES。


## 2026-12-16 后续负结果与内存池（AC9R）

- 在 `LatticeCloverMultigrid::init` 绑定 36-complex compact Clover 实测仅
  −2%~+0.3%（L24/L32/L48 c64/c128，噪声级），c64 真残差漂移 13%、L48
  +764 MB，已回退，不要重复。
- 真残差提前核验（含预触发因子 4/16/64）不降 BiCGStab 迭代（L24 23 / L32 22
  不变），只增开销。
- Legacy-MG 每次 `applyCloverMultigridQcu` 的 init/end 实测 1.5–4.1 ms
  （solve 88–664 ms 的 0.6–4.1%）；持久 MG workspace/显存池上限约 4%，优先
  对象/缓冲复用并改善 L48 c128 内存稳定；显存池探针实测 ReleaseThreshold=8GiB
  仅省 0.32 ms/cycle（<0.5%）；详见 `logs/v202612162330.txt`。

## 详细历史记录（拆分）

长篇逐项历史与验证记录见 [`references/history-sections-2026.md`](references/history-sections-2026.md)。

## 2026-12-21 原生 mrhs MG 证据、mixed flags、tune 与诚实边界

- **per-source 证据（已修）**：`_NativeMrhsMultigridAdapter` 每次 solve 在计时后
  优先使用 native log full residual gate；日志缺 full residual 时才调用独立
  `applyCloverDiracQcu` 计算 `||b-Ax||/||b||`，并用
  `$QCU_LOG_DIR/clover_multigrid.log` 增量解析 `Total FGMRES iters` /
  `Mixed-precision BiCGStab: N fine iterations` / `Final res/full relative` /
  `n_vcycles` / `FGMRES-GATE`，通过 MPI bcast(root=0) 同步所有 rank；
  `last_report.sources[*]` 必含 `iterations`、`relative_residual`
  （优先 native log full residual gate，
  `residual_source=native_full_residual_gate`；仅日志缺 full residual 时回退
  `applyCloverDiracQcu`，`residual_source=independent_applyCloverDiracQcu`）、
  `native_full_relative_residual`、`preconditioner_gate_events`。独立残差计算
  放在 solve 计时之外；`tune_solver` 候选缺证据或 gate 触发即 error fail-closed。
- **mixed coarse-c64 / fine64**：`PYQCU_MG_COARSE_C64=1` 时 `_mrhs._init_native`
  用独立 c64 `QcuRuntime` 构建本地 c64 Clover/null vectors，释放 asset Clover 后
  调用分布式 patch builder（c64 gauge patch/clover/stencil），主 runtime 保持
  c128 fine，level descriptor 写 `_MG_LEVEL1_DATA_TYPE_=c64`；`PYQCU_MG_FINE64=1`
  由 C++ 建 c64 fine mirror。L48 16 GB DCU 用 coarse-c64 only + `--cpu-gauge`
  + `cpus-per-task=4`（host patch ~3.5 GB/rank）；`_distributed_legacy.py` 在
  ortho 后释放 `lonv_patch_t`、stencil 前释放 patch Clover/gauge。
- **`m.tune_solver(source)`**：与 worker `--tune-solver` 相同 11 候选
  （前 `fgmres-mu20`；含 mu8/mu10/pre4/bicgstab），真实 solve 计时经 MPI MAX
  统一排名、rank0 写 `TuneCache` JSON/profile/record CSV，winner 应用到 runtime。
  `--tune-force` 强扫但仍保存（pop 后 search use_cache=True）。
- **mrhs_batch 历史分组路径（单 RHS；CUDA c128 两层混合层级的新融合入口见本节末尾）**：原生 ABI
  求解 kernel 单 RHS；`mrhs_batch>1` 打开一个组内持久 `QcuSession`，CUDA
  另用 `applyCloverMultigridPreconditionerInitQcu` 建一次持久
  `LatticeCloverMultigrid` 并通过新增 CUDA-only `applyCloverMultigridGroupSolveQcu`
  逐源复用层级/fine64 mirror/coarse workspace（组结束
  `applyCloverMultigridPreconditionerEndQcu`），`mrhs_batch=1` 每源独立
  transaction/完整 MG init/end。微格作业 76247971：batch=1 vs 2 解逐位一致（BATCH_DIFF=0），
  墙钟 0.8187→0.6643 s；`last_report` 记录 `native_multi_rhs_kernel=False`、
  `batch_kernel_granularity="per_source_single_rhs"`。历史 shared-setup 2× 数据
  只是 setup 摊销 vs 每源重建，不得写成批量内核加速。2026-12-21 L24 2-DCU
  4 时间片 48-src 实测：76252789 batch=12 solve 合计 140.478 s
  （fgmres-mu8，36–42 it，residual 3.61e-9–5.47e-9），76253022 batch=1
  solve 合计 150.289 s（cached fgmres-mu8，36–42 it，3.55e-9–5.57e-9），
  两输出 `rel_l2=2.96e-9`；batch=12 仅省约 6.5% 的对象/session 生命周期开销。
- **参考脚本显存生命周期（防止把脚本 OOM 误判为内核泄漏）**：4 时间片参考
  脚本须复用 rank-local `fields_in/out`、tune 复用同一字段，每片
  `del local_prop`/`del prop` + `torch.cuda.empty_cache()`（QCU/QUDA 均适用）；
  否则 PyTorch caching allocator 保留块与 C++ `cudaMallocAsync` 争用会在
  tsrc=1 的 FGMRES V/Z 分配处报 OOM（76252003/76252262 根因；不是
  `applyCloverDiracQcu` 泄漏，勿补 `_op.end()`）。详细配置见
  `skills/pyqcu-env-ac9r/SKILL.md`。
- 微格验证（4 DCU，8³×16 grid 2 2 1 1）：mixed MG 两源 FGMRES per-source
  iterations=2、独立残差 2.089e-7/2.443e-7、gate_events=0；tune 选 bicgstab
  时 iterations=6、独立残差 2.740e-7/2.666e-7；tune cache 写出。
- **2026-12-21 mixed fine64 跨 stream 竞态修复**：`fine64_pre_smooth`/
  `fine64_post_smooth` 在 `set_ptr->stream` 上做 memset/cast 后又在
  `fine64_set->stream` 上调用 `fine64_mr_inplace`，两 stream 无同步；
  `fine64_mr_inplace` 还对 `r == fine64_r` 做自拷贝。时序不利时预条件器读/写
  零向量，外层 FGMRES 误判 `iters=1 / Final res 0 / full relative inf` 并输出
  NaN。现已先 `cudaStreamSynchronize(set_ptr->stream)`，全部工作留在
  `fine64_set->stream` 并在返回前同步，去掉自拷贝；重建库 sha256
  `960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`。
  L32 4-DCU 修复后验证作业 76255954（t-list 0/16）：solve 61.299/60.834 s，
  39–44/39–42 it，native residual 3.61e-9–5.52e-9 / 4.13e-9–5.36e-9，RC=0；
  旧 L32 作业 76254197 数据作废。
- **融合多右端内核实现（2026-12-21 05:xx 起）**：融合入口实现/验证：CUDA-only `applyCloverMultigridMultiRhsQcu`（`mrhs_multigrid.cu` + `lattice_clover_mrhs_kernels.h`/`lattice_clover_mrhs_kernels_ext.h`，库 sha256 `b24c302443e8ca8fd035db78576f43585bd85776a13ad8c67e34172386aa477b`）。`pyqcu.mrhs` 在 CUDA c128、levels=2、`PYQCU_MG_COARSE_C64=1`、`mrhs_batch>1` 时路由到该入口（默认 `PYQCU_MRHS_TILE=4`，可用 `PYQCU_MRHS_FUSED=0` 关闭）；内核按 tile 内全部 RHS 融合 Wilson hopping（单 rank 全核 + 多 rank inside batch 核/逐 RHS halo 收发）、Clover apply/subtract、fine64/typed MR 平滑、restrict/prolong、FGMRES Arnoldi/向量/点积（每个 Gram/点积一次跨 tile MPI_Allreduce）。小格 2-rank 正确性作业 76257421（grid 1112，lat 8x8x8x32，batch=4，coarse-c64+fine64）：`native_multi_rhs_kernel=True`、`batch_kernel_granularity="fused_multi_rhs_kernel"`、iters=3、full residual 2.51–2.71e-10（基线 2.64–3.11e-10）、解 rel_l2 9.8e-11–1.8e-10 PASS，墙钟 0.398 vs 0.826 s（仅小格 smoke，不作大格/生产加速结论）。**诚实边界**：粗层 BiCGStab 的向量更新与点积/归约已按 tile 批量融合，逐列粗 dslash/halo 仍走既有已验证路径（breakdown/非 8 迭代配置回退逐 RHS `mixed_solve_typed`），报告记 `native_multi_rhs_scope="fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_vector_dots_batched_dslash_halo_per_column"`；不支持配置/KUPL 仍走单 RHS 持久组路径且 `native_multi_rhs_kernel=False`。单 rank 作业 76257442 在进入求解前因既有 `_mrhs` coarse-c64 资产构建器要求 MPI size>1 而失败（非融合内核失败），单 rank 融合路径尚未由该 smoke 覆盖。
- **L24 融合生产对照（2026-12-21 v9，作业 76258312）**： **L24 2-DCU 融合实测（2026-12-21，作业 76258312，1 node/2 tasks/2 CPU/2 DCU，grid 1112，mg 4444，c128+coarse-c64+fine64，in-run 无 MG cache，4 时间片 48 src，tune cache `fgmres-mu8`）：** main `pyqcu.mrhs` fused batch=12 solve slices **32.708 / 34.152 / 32.993 / 33.295 s**，合计 **133.148 s**（36–42 it，native full residual 3.60e-9–5.57e-9，均 <=1e-8）；同配置融合前分组基线作业 76252789 solve 合计 140.478 s （34.236/35.655/35.573/35.013 s），本融合实测 solve 时间少 7.330 s（约 **5.2%**，133.148/140.478 = 1.055×）；作业 COMPLETED Elapsed 00:04:12，输出目录 `data/refer_runs/huzc/L24/qcu_fused_b12_v9`，日志 `refer/huzc/runs/huzc_L24_qcu_2dcu_fused_b12_v9.log` 记录 `native_multi_rhs_kernel=True`、`batch_kernel_granularity=fused_multi_rhs_kernel`、`native_rhs_tile=4`。中间优化前融合作业 76258177 （v8）solve 合计 148.598 s，已由 v9 的批量粗层/设备端 MR/紧凑 halo/restrict-prolong 优化取代；融合前旧 batch=1 基线 76253022 solve 合计 150.289 s，同库 batch=1 对照作业 76258404 的 solve 四片 36.520/37.596/37.135/36.053 s（合计 147.304 s，single_source_fallback/native_multi_rhs_kernel=False，Elapsed 4:31）；fused batch=12 vs batch=1 solve 加速 147.304/133.148=1.106×（+10.6%），整段 driver 255.504→241.639 s 约 1.057×（init 95 s 未摊销）。

### 2026-12-21 后续：halo overlap 与 L24 batch 扫描（新库 `63a5b648…`）

- 在 `run_wilson_batch` 加入 copy-stream D2H/H2D overlap 与每方向合并 MPI halo 消息，
  并把 standalone 标量上传改为 pinned async；MG 48-src L24 2-DCU
  (`grid 1112`, mg `4444`, c128+coarse-c64+fine64, in-run 无 cache, tune
  `fgmres-mu10`)：**batch=12 solve 105.015 s**（4 片 25.700/26.510/26.768/26.037）
  vs **batch=1 146.389 s**（36.088/37.031/36.648/36.621），**mrhs 批处理加速
  1.394×（+39.4%）**。这是当前新库结论，取代旧 v9 库（`b24c…`）的 133.148 s /
  1.106×（历史保留）。
- t0 12-src batch 扫描：b1 36.088、b2 27.126、b3 26.454、b4 26.109、b6 25.920、
  b12 25.700 s；B≥4 后饱和。作业 76262256/76262435（各 1 node/2 tasks/2 CPU/2 DCU，
  Elapsed 00:03:43 / 00:04:22），日志
  `refer/huzc/runs/huzc_L24_qcu_mg_new_b12.log` / `..._b1.log`。
- standalone c128 BiCGStab 新融合入口 `applyCloverBistabCgMultiRhsQcu` 已实现
  （compact Clover block batches、halo overlap、批量 BiCGStab 向量/点积），
  但 L24 t0 融合 b2/3/4/6/12 = 81.709/80.395/81.505/82.679/84.999 s，仍慢于
  同库非融合单源基线 t0 71.292 s（~0.83×）；该结论不得写成 standalone 正加速。
  MG 对 standalone 同 48-src solve：105.015 vs 282.185 s = **2.69×**，须与
  mrhs 批处理 1.394× 分开报告。混合精度 standalone `PYQCU_CLOVER_BISTABCG_MIXED=1`
  batch=1 t0：每源 3.987–6.883 s（中位 4.681 s），迭代 582–791（中位 679），
  残差门 PASS。
- **打包构建修复**：CUDA `.cu` 不得显式 `#include <algorithm>`（NVIDIA nvcc +
  GCC 12.4 libstdc++ 在 `bits/stl_algo.h` 解析失败，pip 构建 `build-nv.sh`
  exit 2）；已从 `multigrid.cu`/`apply_multigrid_strict.cu`/`mrhs_multigrid.cu`
  移除并给 `CMakeLists-nv.txt` 加 `CMAKE_CUDA_STANDARD 11`。PyPI 0.3.1 不可变，
  需新 release 才能修复 pip 用户；本地 DTK 增量构建通过，外部 NVIDIA/GCC12.4
  的干净 wheel 构建仍待发布验证。

- **mrhs 融合内核补全与最终 L24 实测（2026-12-21，库 `1f64cd479e262b64cd986a8af93bfaab145f92050e5282c87cf63617c9d03d96`）**：`applyCloverMultigridMultiRhsQcu` 完成真正批量粗层 BiCGStab（修复小 rho 误回退，现按 `mixed_solve_typed` 逐列重置/停止语义；批量点积/向量/宽 stencil dslash/每方向一次批量粗 halo，NR=4 矩阵系数复用 kernel）、批量 Wilson halo send/recv、compact 块对角 Clover 接入 MG fine/fine64 与 restrict/prolong 仿射 null-vector 索引；批量头文件移到 `#pragma optimize(5)` 之后并加 `#pragma unroll`（standalone fused 因此提速约 20%）。同配置 L24 2-DCU t0（12 src，fixed LIME cfg9950）：MG mu10 b4 solve **22.110 s** vs 旧 26.109 s（-15.3%，iters 33–35，full residual 3.92e-9–5.16e-9 PASS，job 76267676）；standalone fused b4 **66.495 s** vs 旧 fused 81.505 s（-18.4%）/旧非融合 71.292 s（-6.7%），iters 571–729/residual 6.17e-9–9.19e-9 PASS（job 76267765）；2-rank MG / 4-rank grid2112 多轴 / standalone smoke 均 PASS。scope 更新为 `fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_dslash_halo_vector_dots_batched;halo_send_recv_batched` 与 `standalone_clover_bicgstab_evenpc_fused_wilson_clover_vector_dot_reconstruct_true_residual;halo_send_recv_batched`。最终库完整 48-source（4 片）复核：MG mu10 b12 21.658/22.427/22.647/22.040 s 合计 **88.771 s**（旧同配置 105.015 s，-15.5%，job 76267917，Elapsed 3:25，residual 3.60e-9–5.59e-9 PASS）；standalone fused b4 66.553/67.479/66.937/67.398 s 合计 **268.368 s**（旧非融合完整 282.185 s，-4.9%，job 76268052，Elapsed 4:51，residual 5.78e-9–9.36e-9 PASS）。旧 L32/L48 数据属旧库 hash，未与新库混算。
