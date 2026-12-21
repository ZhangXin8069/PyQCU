# C++ tagged transition builder（levels=3 Galerkin 桥）

状态：**已完成并验收**（2026-12-13，AC9R cuda-qcu；C 级时点证据）。
工作日志与逐作业台账见 `logs/v20261213.txt` §1.9；代码提交
`508518d6`（dslash grid 修复）与 `cd8da283`（默认切换、条件门、
provenance）。

## 1. 背景与目标

Legacy-MG 的 levels=3 层级中，transition 2 把父级粗算符（33-tensor
stencil）投影到子级粗空间。原实现用 PyTorch 逐点探测
（`build_stencil_mt(batch=True)`）：每个子级粗点一次批量 matvec，
成本 ∝ 父级粗体积。L32 block-2（4096 个父级粗点、E_child=8）
需要 **2150.9 s**（L2 根总计 2364.6 s），levels=3 因此在生产上
不可摊销。

目标：用与 transition 1（gauge 级）相同的 **33-run tagged 方案**在
C++ 中重建同一个 33-tensor stencil——33 次全局 tagged matvec +
中心块收缩 + host 33-shift 拟合——把 L2 构建降到分钟级，并与
PyTorch 构建逐项一致。

## 2. 设计与调用链

新 C ABI（`pyqcu.h` / `qcu_api.pxd` / `qcu.pyx` 三处同步，
`pyqcu/test/kupl_qcu.py` 的 `cuda_only_names` 登记）：

```
applyMultigridBuildTransitionStencilQcu(
    child_sit, child_hnn, child_hdg, child_lonv,
    parent_sit, parent_hnn, parent_hop_diag,
    set_ptrs, params,
    E_child, E_parent, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, batch_size)
```

- `Xf..Tf` 是**父级粗格**（transition 的 "fine" 面，即父根 stencil
  的定义域），`Xc..Tc` 是**子级粗格**；`E_parent` 同时是父级场分量数
  与子级 lonv 的 `e` 轴。
- 管线（`launch_multigrid_transition_setup`）：
  `multigrid_transition_tagged_fill`（子级 basis 列 × 块 tag，写入
  父级粗格，无奇偶分槽）→ `multigrid_coarse_dslash_wide`（父级
  33-tensor 算子）→ `multigrid_quda_center_contract_runs`（复用
  tagged setup 的收缩内核，`parity=0`，schur 缓冲按 `2×e×sites`
  分配）→ host demux（与 tagged setup 相同的 33-shift Cholesky 拟合、
  `targets`/multiplicity 处理）。
- **null-vector 基（2026-12-13 优化）**：逆迭代
  `v <- v - A^{-1}(A v)` 与内层 probe 默认走**融合 C++ 核**
  （`applyMultigridCoarseDslashWideQcu` + `applyMultigridACoarseSolveQcu`，
  零初值、5e-5 相对容差），替代 torch 求解器（每列 ~27 s，每次 matvec
  物化 33 个 rolled 张量）。`PYQCU_MG_TRANSITION_INNER_CPP=0` 回退。
- 确定性 Gaussian tags：`kQudaSetupRuns × 子级粗体积`，LCG 与
  Python 参考逐位一致（`tags0` 实测相同）。
- Python 入口 `pyqcu/testing/simple/mg_transition._build_transition_stencil_cpp`；
  `build_transition` 在 CUDA 设备上**默认**走该路径。

## 3. 缺陷与修复（2026-12-13）

首次 L8 A/B 的 Galerkin 误差为 **8.079e-01**。诊断发现 fill 与父级
dslash 的**前两个分量**（分量 0 的 site 0/1）与 torch 参考逐位相同，
一度把问题定位到 contraction。

根因：`multigrid_coarse_dslash_wide` 的输出是 `E * vol`（每个粗分量
一个输出，`total_output = E * vol`），而 launcher 的 grid 只按
`sites` 计算。`sites=256`、`threads=256` 时 launch 只覆盖 256 个
全局下标——**只有分量 0 被写**，分量 1..e-1 保留 `cudaMalloc` 的
未初始化内存；收缩在全部 `e` 个分量上求和，对角项被 3/4 的垃圾
淹没，只剩随机量级的块间项（对角小、非对角大、幅值 ~1/e）。

修复（commit `508518d6`）：

```cpp
const int dslash_blocks = (sites * e + threads - 1) / threads;
```

诊断教训（已写入 `skills/pyqcu-null-vec`）：

- 对照打印必须覆盖**非零分量**；只比分量 0 会把 "grid 少乘 E"
  误判成 contraction 索引错误。`PYQCU_MG_TRANSITION_DEBUG=1` 现在
  同时打印分量 1（`schur_c1_*`）。
- q 的布局是 `((run*E + out)*E + in)*coarse_volume + site`：`in=1`
  的偏移是 `coarse_volume`，`out=1` 是 `E*coarse_volume`。早期四值表
  用了 `E*coarse_volume`/`E*E*coarse_volume`，实际选中的是
  `(out=1,in=0)` 与 `run=1`，把正确结果看成 "转置"。

## 4. 验收（2026-12-13）

| 判据 | 结果 |
|---|---|
| L8 c128 E4→E2 block-2 A/B | sit 1.364e-15 / hnn 1.895e-14 / hdg 1.221e-13（门 ≤1e-10）；C++ galerkin 1.078e-15 |
| L24 c128 E12→E8 block-2（生产 block-2 L1） | galerkin **2.802e-10**、gram 1.998e-15、33 offsets；setup 14.82 s（null 12.53 / stencil **2.11 s**） |
| L32 c64 E20→E8 block-2（近生产） | **最终默认路径构建 39–40 s**（probe 6.6 s；C++ 内层）；torch 根 2364.6 s → **~60×**；stencil 段 2150.9 → 5.72 s（**376×**）。优化前的 323.3 s（torch 内层）作为对照 |
| L32 stencil A/B（c64，**torch 内层**构建） | 绝对差 sit 6.95e-6 / hnn 1.06e-5 / hdg 1.96e-5（c64 舍入级；hdg 块本身只有 \|max\| 1.05e-2，故相对值 1.9e-3 被小尺度放大） |
| L32 stencil vs torch 根（c64，**融合 C++ 内层**，当前默认；2026-12-14 复测） | sit 1.49e-1 / hnn 9.34e-2 / hdg 1.11e-2 —— **基不同**（融合内层的 `lonv` sha 709b57ac vs torch 根 56c1241b），**不是缺陷**；融合根的验收判据是 galerkin 自检 4.55e-6 与 levels=3 的 107 it / 5.4e-10（torch 根 101 it），历史已按迭代数接受 |
| L32 levels=3 solve（同一 L1，两棵 L2 根） | C++ 根 **101 it / 5.967e-10 / 14.1769 s**；torch 根 **101 it / 6.320e-10 / 14.1628 s** |
| L32 levels=3（C++ 内层默认，作业 75687758） | **107 it / 5.662e-10 / 15.086 s**（+6% 迭代换取 8.1× 构建） |
| L24 生产形状链（c64 E16 block-2 nv3 L1 → E16→E8，dof 12 16 8，4 rank） | 构建 **30 s**；levels=3 **89 it / 5.327e-10 / 4.578 s**（L24 首个可用 levels=3 行） |
| 默认路径 L8 c128 A/B（作业 75687847） | sit 1.32e-15 / hnn 2.08e-14 / hdg 1.34e-13 |
| 正式快速门 | 30/30 PASS（0 SKIP / 0 FAIL，含 ABI 门）；`test_mg_transition.py` 5 passed |

L24 的 block-4 L1 无法喂任何 transition：transition CLI 的
`--mg-grid` 是**父级 block**（`transition_geometry` 用
`legacy_mg_geometry(parent_lattice, block)` 重导父粗盒），block-4 L1
的父粗盒是 6³×16，6 % 4 ≠ 0。L24 的合法链只有 block 2
（24→12→6），其 torch L2 参考约 4.5 h，不可负担，因此 L24 以 C++
自检门为准；数值 A/B 由 L8（c128）与 L32（c64）承担。

## 5. 控制、门与边界

- **默认**：CUDA 设备上 `build_transition` 的 stencil 走 C++ tagged
  路径（`PYQCU_MG_TRANSITION_CPP=0` 回退），null 基与 probe 走融合
  C++ 内层求解（`PYQCU_MG_TRANSITION_INNER_CPP=0` 回退）；CPU 设备
  永远走 PyTorch（无 CUDA 后端）。
- **中心块条件数门**：transition 发布前调用 `gate_sit_condition`
  （采样 16 个 E×E 块，`smin/smax < 0.1` 拒绝发布；已发布 L32
  block-2 torch 根实测 0.48–0.67）。坏 stencil（垃圾或全零块）
  通过 lonv Gram 检查但过不了此门。
- **provenance**：cache 清单的 `setup_backend` 如实记录
  `cuda-qcu-cxx`（C++ 探针）或 `python-torch`，并写入
  `setup_validation.stencil_backend` 与
  `setup_validation.inner_solver`（`cuda-fused` / `torch`）。
- **几何约束**：solve 全链共用一个 `--mg-grid`；transition 的
  `--mg-grid` 是父级 block，子粗盒 = 父粗盒 / block。
- **剩余成本**：C++ 内层优化后，L32 L2 构建 ≈40 s 中父 cache 读入
  仍占一部分；null 与 probe 已从 285 s 降到 ~27 s。deflation 四次
  尝试均负（生产尺寸 Ritz 谱无隙），多项式滤波/多轮子空间迭代亦负
  （2000 it 或更慢），容差不是可调项。

## 6. 复现

```bash
# L8 c128 A/B（C++ vs torch）
PYQCU_MG_TRANSITION_CPP=1 python -m pyqcu.testing.simple.build_full_mg_cache \
  --parent-cache L8L1.h5 --level 2 --lat 8 8 8 16 --mass -0.277 \
  --csw 1.160920226 --dtype c128 --dof 4 2 --mg-grid 2 2 2 2 --seed 42 \
  --build-device cuda --output L8cpp.h5

# L32 block-2 L2（默认 C++ 路径）
python -m pyqcu.testing.simple.build_full_mg_cache \
  --parent-cache cache_c64_lv2_E20_mg2x2x2x2_tm1_nv3.h5 --level 2 \
  --lat 32 32 32 64 --mass -0.277 --csw 1.160920226 --dtype c64 \
  --dof 20 8 --mg-grid 2 2 2 2 --seed 42 --build-device cuda \
  --output cache_c64_lv3_E8_mg2x2x2x2_tm1_nv3.h5
```

诊断开关：`PYQCU_MG_TRANSITION_DEBUG=1`（打印 src/schur 分量 0/1、
q00/q01/q10/q11、tags0）、`PYQCU_MG_TRANSITION_SKIP_GATES=1`
（仅诊断，发布坏根用，勿用于生产）。

## 7. tagged setup 相位优化（2026-12-14）

tagged S-basis 的 33×E 流水线（L1 构建与 transition 共用其 contraction
内核）在三处降本，L32 block-4 levels=2 的 stencil 从 **15.1 s 降到
6.6 s**（同模板作业 75700393/75701359/75701976）：

| 相位 | 优化前 | 优化后 | 手段 |
|---|---:|---:|---|
| inverse | 2.73 s | 1.33 s | Clover 6×6 结构门控（与求解器同一检测器） |
| subtract | 3.27 s | 1.47 s | 连续站点 tile 的 shared staging + 6×6 |
| contract | 2.32 s | 2.07 s | run 分块（sums[16] 取代 sums[33] 的寄存器溢出） |

contract 后续两次尝试（写回并行化、null staging 的整数除法消除）
实测中性（2.108 / 2.127 s）：该相位受限于低占用下的 barrier/延迟
（c128 shared 27.6 KB → 2 block/SM），进一步降本需重写 reduction，
留作下一批。

**2026-12-15 负结果（all-runs single-pass，已回退）**：把 runs 按两组线程
一次性 stage 全部 runs + null vectors 后，L8 正确性/逐位一致性全过，但
L32 in-run batch32 的 contract 反而 **2.397–2.404 s（+13% vs 2.12 s）**；
该作业的求解失败（1 iter / full relative inf）事后定位为 `env.sh` MPI
归一化回归（默认 PML/BTL 使 CUDA MG L32 FGMRES 退化，未改 C++ 的基线库
在同一脚本下同样失败），**不是** c128 shared 43,008 B 的 DTK 上限问题
（原归因见 `logs/v202612151718.txt` 已订正）。源码已回退；tile-2 候选
另行实测为中性（L8 逐位相同、L32 PASS 127 it / 6.131e-10 / contract
2.124–2.127 s，作业 75857816），同样回退。**warp 级 comp 归约候选**
（每 run 一 warp、lane 并行分量 + shuffle 树归约，库 `e52a41f6…`）
亦为中性：L8 `lonv` 逐位相同、`hnn/hdg/sit` 末位差 ≤1.0e-11，
transition 5/5 PASS；L32 PASS 127 it / 5.852e-10 / solve 8.859 s、
contract 2.116–2.127 s vs 基线 2.119–2.127 s（≤0.3% 噪声），已回退
（`logs/v202612151854.txt`）。**c128 run-chunk 16→32 候选**（库
`dfc75769…`）同样逐位正确但中性：L8 四数据集逐位相同、transition
5/5 PASS；L32 PASS 130 it / 6.219e-10 / solve 9.034 s、contract
2.124–2.128 s vs 基线 2.124–2.126 s，寄存器压力抵消 null staging
减半，已回退（`logs/v202612151906.txt`）。contract 保持当前 run-chunk
实现与 ~2.1 s 基线；环境修复与完整证据见 `logs/v202612151817.txt`。

- **subtract**：两次错误路线已记录（调用重排无效——`source` 是当前
  run 的已填充奇数场；一站点一 block 的 staging 因跨站点步长访问
  反而 8.15 s）。正解是按连续站点 tile 的块 staging，tile 由
  shared 上限自适应（c128/32 runs → 4）。2026-12-15 tile 5（42.2 KB）
  1.782 s、tile 2（16.9 KB）1.665–1.700 s 均慢于 tile 4 基线
  1.461–1.470 s（+22% / +15%），逐位正确、transition 5/5 PASS，已回退
  （`logs/v202612151932.txt`）；tile 4 为当前最优。
- **2026-12-16 正结果（tagged stencil subtract+contract 融合 + chunk17 + stride padding，`logs/v202612152206.txt` §59–§61）**：
  `multigrid_quda_setup.h` 新增 `multigrid_quda_center_contract_runs_subtract<T,kTile,kRunChunk>`：
  每 tile 将源场 stage 到 shared，用 block-diagonal 紧凑 Clover 就地算
  `out = A_oo src - kappa2 d`（行列升序与 subtract 相同），随后同 kernel 内
  按原 tile/chunk 顺序完成中心收缩，省去 subtract 的全局写回与 contract 再读；
  dense/外部 Clover 自动回退旧两 kernel，`PYQCU_MG_STENCIL_NO_FUSE_SUBTRACT=1`
  回退。c64 默认 tile8/chunk17（33 runs=17+16，null 向量与 Clover staging 由
  3 遍降为 2 遍），shared stride pad 到 ≡8 (mod16) complex 且 chunk 归约复用
  已死的 `s_shared`。最终库 `3dcbfbd9…`（干净 HEAD+本改动，DTK gfx906）验证：
  L32 batch33（75887036，Elapsed 00:02:15）：contract **1.770–1.774 s**
  （原 subtract+contract 2.342–2.359 s）、stencil_seconds **3.776–3.778 s**
  （4.350）、stencil_total **3.982–3.984 s**（4.592）；PASS 127 it /
  6.242e-10、5.709e-10 / solve 8.893、8.907 s / total **18.499 / 18.253 s**
  （a 行 lonv_ex 0.831 偏高，b 行 0.665；b 行相对原始 30.491 s 累计 −40.1%）。
  L24 生产（75887104，Elapsed 00:01:07）：PASS 107 it / 5.323e-10 /
  solve 3.426 s，null 7.033 / lonv 0.281 / stencil 1.352 /
  stencil_total 1.484 / contract 0.542 / **total 8.840 s**（历史 8.998 s）。
  L8 c128 缓存重建（75887160）：PASS verify 0 / 9.5253943995e-09，lonv
  逐位相同，hnn/hdg/sit 对 clean HEAD 基线 maxabs ≤9.7e-12。正式快速门
  （75887170，Elapsed 00:02:08，库经 LD_PRELOAD）**30/30 PASS、0 SKIP/FAIL/ERROR/TIMEOUT**，
  117.78 s。
  负结果：c64 tile4/chunk16（4 blocks/SM）contract **3.058 s（+49%）**，
  32 B 连续段访存恶化；decode hoist 首版（compile-time tile/kE，VGPR125）
  contract **3.258–3.356 s**，`#pragma unroll 1` 次版 VGPR111 仍 **1.820 s**
  慢于 padded chunk17 的 1.769 s；均放弃。
- **2026-12-16 后续筛选（负/中性，`logs/v202612152206.txt` §63–§66）**：
  contract chunk11 + Clover/null shared 复用（21,504 B，VGPR75，理论 3 blocks/SM）
  的 L32 contract 1.806 s（比 padded chunk17 1.769–1.774 s 回退，PASS 130 it /
  5.775e-10）；L24 内层容差 0.25 使 setup 8.84→8.05 s 但外层 107–110→133 it /
  solve +0.7 s，容差 0.22 无收益；tagged stencil 双流 dslash（75890129）stencil
  3.724→3.839 s（+3%）回退；均不采用。分段打点定位到 in-run setup 中的
  **3.14 s 固定开销** 为进程内首次 `cublasCreate`（rocBLAS 首次初始化；同一
  进程后续 init 仅 2 ms），其余 `LatticeSet::init` 分段均 ≤0.04 s；worker
  读 gauge/source HDF5 共 <0.5 s，无可隐藏空间。不采用预暖移出 setup 计时的
  口径（该 3.14 s 随后由 native cuBLAS bypass 消除，见下一 bullet）。
- **2026-12-16 正结果（native cuBLAS bypass，默认开启，`logs/v202612152206.txt` §67）**：
  `QcuBypassCublasHandle` + `qcu_bypass_copy/axpy/scal/dot_kernel`（dot 用
  block partials + `atomicInc` 完成计数自复位选最后 block 做确定性归约）
  替代 `LatticeSet::init/end` 的 `cublasCreate/Destroy` 与
  `_cublas{Copy,Axpy,Dot,Scal}`，`apply_multigrid_strict.cu` 的 pointer-mode
  调用改走 `qcu_cublas_get/set_pointer_mode`；无 ABI 变更。默认开启，设置
  `PYQCU_NATIVE_CUBLAS`（任意值，惯用 1）切回真实 cuBLAS/rocBLAS 做 A/B。
  最终 clean 库 `57545001…`：L24 生产（75891587）PASS 107 it / 5.697e-10 /
  solve 3.360 s / setup total **6.062 s**（基线 8.840 s，−31.5%）；L32
  batch33（75891619）a 行 PASS 133 it / 5.664e-10 / total **15.426 s**
  （基线 18.253–18.499 s），b 行 PASS 575 it / 6.307e-10（FGMRES-GATE
  预条件关闭记录，见 `logs/v202612161952.txt` §4）；L8 c128 缓存重建 PASS
  （真残差 9.525394399945e-9，lonv 逐位相同，hnn/hdg/sit maxabs ≤9.8e-12）；
  快速门 30/30 PASS（0 SKIP/FAIL/ERROR/TIMEOUT）。后续含 bypass 库
  `02312277…` 的 L24 c64 / c128 混合 in-run setup 进一步 **5.068 / 5.094 s**
  （75916728）。负结果：`ROCBLAS_TENSILE_LIBPATH` 指向本地 gfx906 拷贝仍
  段错误，已放弃。
- **2026-12-21 复核（0.3.1 库 + bypass A/B，`logs/v202612152206.txt` §68）**：
  主分支 `1329d4da`（`origin/main 5fe47c3d`）与当前库 `ba882939…`、原生产
  配置（L24/L32、grid 1,1,1,4、4 rank、c128、dof 12 16、mg 4⁴、nv3/2e-1、
  batch33、mu_pre 0/mu_post 6、atol 5e-10、acceptance 1e-9、t-boundary -1、
  in-run 无 cache）作业 76261765（1 node / 4 tasks×4 CPU / 4 DCU，
  Elapsed 00:02:21）：
  - L24 默认 bypass：PASS 106 it / 6.0726e-10 / solve 3.378 s / setup
    **6.163 s**（null_total 3.584、lonv 0.450、stencil_total 2.102）；
  - L24 `PYQCU_NATIVE_CUBLAS=1` 回退：PASS 110 it / 6.1874e-10 /
    solve 3.465 s / setup **9.301 s**（+3.138 s，复现首次 rocBLAS
    初始化代价，回退开关有效）；
  - L32 默认 bypass：PASS 140 it / 5.8670e-10 / solve 8.940 s / setup
    **14.904 s**（null_total 7.728、lonv 1.061、stencil_total 6.070）。
  三次均 `preconditioner_gate_events=0`、`gate_disabled=False`；L24/L32
  相对 QUDA 总量（~32 s / ~50 s）约 0.19× / 0.30×。
- **2026-12-21 in-run 默认 device demux（`logs/v202612152206.txt` §69）**：
  Python in-run 构建器仅在 in-run CUDA stencil 调用期间默认
  `PYQCU_MG_DEMUX_GPU=1`（`PYQCU_MG_INRUN_HOST_DEMUX=1` 回退 host；cache
  builder 保持 host）。同节点 A/B 76262376：L24 setup 6.069→5.419 s
  （−10.7%，stencil_total 2.103→1.395）、L32 15.030→12.639 s（−15.9%，
  stencil_total 6.128→4.030），均 PASS 且 `gate_events=0`。默认路径复核
  76262503：L24 **5.407 s**（106 it / 6.143e-10）、L32 **13.029 s**
  （136 it / 6.194e-10）；正式快速门 76262760 **30/30 PASS**（111.24 s）。
  三样本统计（§71，76263242，L24/L32 各 3 个独立新进程）：L24 setup
  **median 5.5079 s**（min 5.5047 / max 5.5314，107–112 it / 5.4–6.2e-10）、
  L32 **median 12.9158 s**（min 12.7122 / max 12.9783，134–135 it /
  6.0–6.2e-10），全部 PASS 且 `gate_events=0`。GPU demux 相位剖析（§72，
  76263584）：GPU demux 仅 ~0.03 / 0.13 s；剩余临界路径为 null builder
  3.61 / 7.77 s、lonv exchange 0.43 / 1.08 s、stencil 相位 1.33 / 3.65 s。
  小几何 L8 单 rank（76262996，coarse `[2,2,2,2]`）默认 PASS 16 it /
  4.121e-10 / setup 0.449 s，host opt-out PASS 20 it / 4.241e-10。
- **2026-12-21 正结果：lonv 本地层拷贝与 pack/Alltoallv 重叠（§76）**：
  `_exchange_lonv_patch` spatial_direct 快路径把本地层 patch 拷贝放入后台
  线程，与 metadata/pack/Alltoallv/unpack 重叠（本地与远端槽位不相交），
  `finally` join 并传播异常；默认开启，`PYQCU_LONV_OVERLAP_LOCAL=0` 回退
  同步，数值逐位一致。同节点 A/B 76265429：L24 lonv 0.401→0.331 s
  （−17.5%，setup total 5.432→5.278 s，−2.8%）、L32 0.805→0.688 s
  （−14.5%，12.290→12.141 s，−1.2%）；默认复核 76265601 L24 5.379 s /
  L32 12.657 s，L8 单 rank 76265797 PASS。重叠默认下三样本
  （76266129，c10r3n19）：L24 median **5.198 s**（5.158–5.315）、
  L32 median **12.053 s**（12.050–12.127），全部 PASS、`gate_events=0`。
- **2026-12-21 正结果：分布式 c64 BiCGStab 单流循环（`logs/v202612152206.txt` §77）**：
  `lattice_clover_bistabcg.h::_run_distributed_c128` 新增单流版本
  `_run_distributed_c128_single`（`PYQCU_BISTABCG_SINGLE_STREAM=1`）：全部
  kernel/copy 在 main stream 按原依赖序执行，每迭代 host sync 9→3（去掉 6 个
  侧流显式 sync），算术与输出逐位不变；in-run c64 null builder 默认开启
  （`_distributed_mg_cache.py` 仅在 in-run 且 `dtype == complex64` 时设置，
  `finally` 恢复；`PYQCU_BISTABCG_SINGLE_STREAM=0` 或
  `PYQCU_MG_INRUN_LEGACY_STREAMS=1` 回退五流；cache builder 保持旧默认）。
  L16 4-rank 的 `lonv/hnn/hdg/sit` 与旧库/无 env 候选逐位相同、内层 342 it
  不变；同节点 A/B 76268863（c10r3n01）：L24 null_s 3.1517→2.9846 s
  （−5.3%）、L32 7.1865→6.8136 s（−5.2%），stencil_seconds 不变；但
  c10r3n19 干净节点 ABBA 76270089 显示 L32 中性（null_s −0.5%、total
  +0.5%），故收益以 L24 为准。合并库 sha `d7a5ca27…` 默认三样本
  76269804（c10r3n19）：L24 setup median **5.156 s**（4.976–5.223）、
  L32 **12.060 s**（11.746–12.176），全部 PASS/gate0；快速门 76269831
  **30/30 PASS**（190.64 s）。
- **2026-12-21 正结果：null builder 跨列复用算子探针/compact 打包/预热 Ax0
  （`logs/v202612152206.txt` §78）**：`SolverWorkspace` 增加 op cache
  （块对角探针、compact Clover 打包、warm-start `A*x0`，key=算子与
  x0/gauge/set 指针；`multigrid.cu` 在每次 null build 入口
  `clear_operator_cache()`）；`PYQCU_BISTABCG_OP_CACHE=1` 启用，
  `_distributed_mg_cache.py` 在 in-run c64 null builder 调用期间默认设置并
  finally 恢复，cache builder 保持旧默认，`=0` 回退逐列重算。L8/L16 资产与
  旧库/无 env 候选逐位相同（maxabs=0），内层迭代不变（L8 288、L16 342、
  L24 925、L32 1020）。同节点 A/B 76271174（c10r3n11）：L24 null_s
  3.0466→2.9463 s（−3.3%）、setup total 5.1718→5.0722 s（−1.9%）；
  L32 null_s 6.7796→6.6816 s（−1.4%）、total +0.1%（lonv 抖动），
  stencil_seconds 不变；L32 on_1 偶发一次 outer FGMRES-GATE（PASS；无 cache
  的 76270438 亦出现）。合并库 sha `983f2609…`：快速门 76272207
  **30/30 PASS**（182.99 s）；默认三样本 76272375（c10r3n12）L24 setup
  median **4.966 s**（4.965–5.031）、L32 **12.021 s**（11.900–12.115），
  全部 PASS/gate0。
- **2026-12-21 负结果（非逐位）：demux 预计算 M=N^{-1}T^H（`logs/v202612152206.txt`
  §90，已回退）**：33 线程并行解 M 再乘 q，L32 stencil_seconds −1.70%、
  L24 −0.29%，但 L16 4-rank 资产出现 1e-11–4.7e-10 的 double 舍入差异
  （L8 逐位）；违反逐位资产门，不采纳，保持 `39ab2005…`。
- **2026-12-21 负结果：probe source AoS + staging 重排（`logs/v202612152206.txt`
  §89，已回退）**：probe_fill 增写 AoS probe source、contract probe_shared
  改 comp-fastest（另试 s_shared staging 重排）；L8 资产逐位，但 profile
  76304116/76304279 显示 L24 contract +8.5–8.7%、L32 −2.5–2.7% 且
  dslash1 L24/L32 +4%（疑似额外 probe 写污染 L2），净负；最终保持
  `39ab2005…`。
- **2026-12-21 负结果：contract chunk33/512 线程、dslash2 occupancy1、raw 复用
  （`logs/v202612152206.txt` §87，均回退）**：contract 单 chunk33（tile4/tile3）
  155 VGPR 迫使 1 block/SM，L32 contract 0.925→1.290（+39.5%）；512 threads
  115 VGPR 但粗点并发减半，L32 contract +9.1%；原 dual dslash `(256,1)` 0
  spill 但 dslash2 L32 +2.0%，中性/负；显式 raw[12] 复用因 LLVM 已 CSE 生成
  完全相同的库 sha。另测得资产 H2D copy 0.04/0.08 s、ortho 0.033/0.091 s。 ``PYQCU_CUDA_BLOCK_SIZE``
  128/64 也慢于默认 256（null_s +3%/+6% L24、+2–3% L32，76299113）。
- **2026-12-21 正结果：left null / Clover AoS prepack（contract 合并访存）
  （`logs/v202612152206.txt` §88）**：新增 `multigrid_quda_null_to_aos<T>`
  （32×32 共享 tile 转置 `[out][comp][site]→[site][out][comp]`）与
  `multigrid_quda_clover_to_aos<T>`（72-entry block-diagonal 紧凑打包），
  仅在 float dual_batch setup 各做一次；contract FromProbe 的 v_shared /
  c_shared staging 改 comp-fastest 连续 128B 读，fallback SoA 路径不变。
  L32 峰值额外显存 ~1.1 GB，未 OOM。同节点 ABBA 76302336（c10r3n11，
  4 tasks×4 CPU/4 DCU，00:10:15，16.99 GiB，base `dc7c16e9…`）：
  contract 相位 L24 0.3000→0.2825（−5.8%）/ L32 0.9240→0.8705（−5.8%），
  stencil_seconds 0.7122→0.7004（−1.65%）/ 2.0554→2.0193（−1.76%）；
  L8/L16 资产全部逐位相同，PASS/gate0。最终库 `39ab2005…` 三样本
  76302681：L24 total median 4.5256 s（stencil_s 0.6998）、L32 10.8278 s
  （2.0227），stencil 相对 fed9 累计 −23.64%/−24.15%；L16 最终库 4 rank
  资产逐位；快速门 76302877（c10r3n19，00:04:05，3.64 GiB）**30/30 PASS**（223.17 s）。
- **2026-12-21 正结果：dual_null 去 spill（launch_bounds 2→1 blocks/SM）
  （`logs/v202612152206.txt` §86）**：§85 的 `wilson_dslash_dual_null`
  在 `(256,2)` 下 128 VGPR + spill 41/43/private 100 B，无约束诊断需求
  146（HopPhase=false）/190（HopPhase=true）VGPR。改为仅该 kernel
  `__launch_bounds__(256,1)`（旧 dual/其余保持 2 blocks/SM）后 0 spill/
  private0，1 block/SM 换掉 private stack；每 hop tag ncs 提前到 get_u 前
  算一次（显式标量复数乘生成码与 operator* 相同）。同节点 ABBA 76295092
  （c10r3n11，00:10:22，12.37 GiB，对比上一提交 `53eb957e…`）：L24
  stencil_seconds 0.7789→0.7124 s（−8.54%，dslash1 −27.6%）、L32
  2.1988→2.0606 s（−6.29%，dslash1 −23.6%），dslash2/contract 不变；
  L8/L16 资产逐位相同，全部 PASS/gate0。独立 profile 76294798 中
  preU(2 blocks/SM) 单独反而 dslash1 0.2625/0.6410（慢于 53eb 0.2515/
  0.6145），零 spill 的 (256,1) 才是收益来源。最终库 `dc7c16e9…` 三样本
  76295613：L24 total median 4.5518 s（stencil_s 0.7117）、L32 10.7372 s
  （2.0542），相对 53eb stencil −8.64%/−6.86%、相对 fed9 累计 −22.3%/
  −23.0%；L16 最终库 4 rank 资产逐位相同；快速门 76295969（c10r3n05，00:04:15，3.56 GiB）**30/30 PASS**（234.47 s）。
- **2026-12-21 正结果：probe-source 去重（untagged probe + 内核 tag 乘）
  （`logs/v202612152206.txt` §85）**：新增 `multigrid_quda_probe_fill<T>`
  （每 probe 一次 untagged null column fill，取代 33 条 tagged fill）、
  `wilson_dslash_dual_null<T,true,HopPhase>`（读 raw source + 邻居 coarse
  tag 在 kernel 内乘，gauge/Clover 仍 pair 共享；dslash1 中间场写 `src_batch`
  空闲 parity 半区）与 contract `FromProbe` 路径（probe tile 每 tile 只读一次
  到 shared，按 `tag_shared[chunk]` 乘；contract 乘积用显式 `v_fma_f32`
  序列匹配 tagged fill 舍入）。Shared 请求 31,232→32,136 B（仍 2 blocks/SM），
  fallback `PYQCU_MG_STENCIL_NO_DUAL_BATCH=1`。资源：dual_null 128 VGPR/
  41–43 spill/private 100 B（待优化），contract FromProbe 124/0/0（基线
  122/0/0），probe_fill 21/0/0。同节点 ABBA 76293001（c10r3n11，
  00:10:21，14.75 GiB）：L24 stencil_seconds 0.9183→0.7790 s（−15.16%）、
  L32 2.6616→2.2086 s（−17.02%），setup total −4.44%/−7.83%；prof fill
  −96%、contract −18.8%/−23.8%、dslash1 −7.7%/−11.2%；L8/L16 资产逐位
  相同，全部 PASS/gate0。最终库 `53eb957e…` 三样本 76293717：L24 total
  median 4.6859 s（stencil_s 0.7790）、L32 11.0573 s（2.2054），全部
  PASS/gate0；L16 最终库 4 rank 资产逐位相同；快速门 76294064（c06r2n07，00:03:51，3.14 GiB）**30/30 PASS**（208.62 s）。
- **2026-12-21 负结果：dual-run pair 网格批处理（`logs/v202612152206.txt`
  §84，已回退）**：把 16 对 dual dslash 改为 2D grid `(pair, blocks)` 共享
  L2 gauge，dslash1 复用 `src_batch` 对立 parity 半区；资源未退化（float
  Clover 123 VGPR/0 spill、non-Clover 128/4），L8/L16 资产逐位相同，但同
  节点 ABBA 76288740（c10r3n11，00:10:41，13.5 GiB）L24 stencil_seconds
  +9.2%、L32 +28.9%，prof dslash1 +11.8%/+59.3%、dslash2
  +16.0%/+67.7%、contract 不变（跨 run 多流破坏 DRAM 局部性，收益被抵消）。
- **2026-12-21 正结果：tagged stencil dual-run 融合 Wilson dslash
  （`logs/v202612152206.txt` §83）**：`wilson_dslash.cu` 新增
  `wilson_dslash_dual<T,ApplyClover,HopPhase>`（`__launch_bounds__(256,
  sizeof(LatticeComplex<T>)<=8 ? 2 : 1)`），每 hop 只读一次 gauge、Clover
  epilogue 每 (row,col) 只读一次，顺序更新两 run 的 dest，保持逐 run
  算术顺序；`multigrid.cu` S-basis float+fuse_inverse 路径每两 run 成对
  （复用 `even_inverse` 空闲 parity slot，零额外显存；33 runs=16 对+1 单）。
  float Clover dual 122 VGPR/0 spill/private0，non-Clover 128 VGPR/5 spill
  （非 Clover单 run 102 VGPR）；double 保持单 run。L8/L16/L24/L32 全部
  4 数据集×4 rank 资产与基线 `2892658b…` 逐位相同；同节点 ABBA 76287181
  （c10r3n11，4 tasks×4 CPU/4 DCU，Elapsed 00:10:45，MaxRSS 13.9 GiB）：
  L24 stencil_seconds 0.9763→0.9176 s（−6.01%，dslash1 −19.4%、dslash2
  −5.6%）、stencil_total 1.1114→1.0505（−5.48%）、setup total
  4.8325→4.6784（−3.19%，含 null 噪声）；L32 stencil_seconds
  2.8068→2.6582 s（−5.29%，dslash1 −17.0%、dslash2 −3.3%）、
  stencil_total 3.0748→3.0756（+0.03% 噪声）、setup total 11.4598→11.6654（+1.79%，由
  lonv/clover 噪声主导）；全部 PASS（l32_cand_2 偶发已知 gate1 1162 it
  PASS，资产逐位证明了非数据差异）。最终库
  `fed9bcc2…` 三样本 76288064（c10r3n11）：L24 setup median 4.7417 s
  （stencil_seconds **0.9164**，stencil_total 1.0791）、L32 median 11.8782 s
  （stencil_seconds **2.6668**，best sample total 11.1327；L32 total 中位数受
  stencil_total−stencil_seconds 0.47–0.75 s 进程开销/行噪声上偏，stencil 相位
  与 ABBA 一致），全部 PASS/gate0；L16 最终库资产逐位相同；正式快速门
  76288270（c10r3n02，00:03:29，3.7 GiB）**30/30 PASS**（194.75 s）。
- **2026-12-21 正结果：分布式 BiCGStab 成对点积融合 kernel
  （`logs/v202612152206.txt` §82）**：`lattice_cuda.cu` 新增
  `qcu_bypass_dot_pair_kernel<T,256>` 与 `_cublasDotPair<T>`，在保持
  原 `qcu_bypass_dot_kernel` 的 block 数、grid-stride 映射、shared 树与
  last-block partials 归约顺序不变的前提下，把 `_dot_pair_mpi` 的两次
  dot 合并为一次 launch，并复用两个 pair 共享的向量（`(r_tilde,r)/(r,r)`
  与 `(t,s)/(t,t)`，每迭代 dot 向量流 10→6，−40%；gfx906 c64 25 VGPR、
  c128 37 VGPR，0 spill/0 private）。L8 单 rank/L16 4-rank 的
  `lonv/hnn/hdg/sit` 与基线逐位相同；同节点 ABBA 76284667（c10r3n11，
  4 tasks×4 CPU/4 DCU，Elapsed 00:07:25，MaxRSS 14.8 GiB）：L24 null_s
  3.0080→2.9397 s（−2.27%）、null_total −3.12%、setup total
  4.8485→4.7651 s（−1.72%）；L32 null_s 6.7490→6.6424 s（−1.58%）、
  null_total −1.11%、setup total 11.4530→11.4325 s（−0.18%，其余相位
  噪声内），全部 PASS/gate0。最终库 `2892658b…` 三样本 76285850（c10r3n11）：L24 setup
  median **4.7371 s**（null_s 2.9022、stencil_seconds 0.9760）、L32
  **11.3038 s**（null_s 6.6346、stencil_seconds 2.8126），全部 PASS/gate0；
  L16 c64 与 c128 层级资产逐位相同；正式快速门 76286047 **30/30 PASS**（0 SKIP/FAIL/ERROR/TIMEOUT，188.41 s）。
- **2026-12-21 正结果：contract `sums[]` 标量化消除 private stack
  （`logs/v202612152206.txt` §81）**：`multigrid_quda_setup.h` 两个 contract
  内核的 `sums[kRunChunk]` 因初始化/generic else/`red_shared` 写回仍用运行期
  `chunk` 下标，被 DTK 放入 private stack（gfx906 fused c64 160 B / c128
  272 B；non-fused 144/272 B，VGPR 84/93/56/91）。将所有 `sums[]` 循坏改为
  固定 `#pragma unroll < kRunChunk` + `if (r < chunk)` 守卫后，资源降至 fused
  c64 122 VGPR / c128 152 VGPR、non-fused 87/152，全部 private 0 / spill 0；
  算术顺序与输出不变。L8 单 rank/L16 4-rank 的 `lonv/hnn/hdg/sit` 全部逐位
  相同；同节点 ABBA 76279230（c10r3n11，4 tasks×4 CPU/4 DCU，Elapsed 00:10:39，
  MaxRSS 15.0 GiB）：contract 相位 L24 0.5365→0.3710 s（−30.8%）、L32
  1.763→1.208 s（−31.5%）；L24 stencil_seconds 1.1455→0.9768 s（−14.73%，
  setup total 5.1386→4.6965）、L32 3.3641→2.8130 s（−16.38%，setup total
  12.1204→11.6129），全部 PASS/gate0。最终库 `5a50306a…` 三样本 76280694/76282920（c10r3n11）：L24 setup
  median **4.8641 s**（stencil_seconds 0.9780）、L32 **11.7439 s**
  （stencil_seconds 2.7998），全部 PASS/gate0；L16 最终库资产逐位相同、
  c128 L8 smoke 资产逐位相同；正式快速门 76283169 **30/30 PASS**（0 SKIP/FAIL/ERROR/TIMEOUT，198.79 s）。
- **2026-12-21 正结果：`wilson_dslash` HopPhase=true 无分支符号消除 VGPR 溢出
  （`logs/v202612152206.txt` §80）**：fused `wilson_dslash<T, ApplyClover,
  HopPhase=true>` 的 8 处条件 `negate_vals(src)` 让 DTK 无法跨 hop 复用寄存器
  （gfx906 元数据：c64 256 VGPR + 44 spill/private 180 B，c128 256 VGPR +
  575 spill/private 1580 B；`HopPhase=false` 仅 101/104 与 195/187 VGPR、
  0 spill）。把条件改为按位 `&` 计算 `negate_hop` 并逐分量
  `src[i] = negate_hop ? -src[i] : src[i]`（取负时机与算术完全不变）后，
  c64 `<true>` 实例 99/102 VGPR、c128 169/184 VGPR，全部 0 spill/0 private。
  L8 单 rank 与 L16 4-rank 的 `lonv/hnn/hdg/sit` 与基线库逐位相同；同节点
  ABBA 76276036（c10r3n11，4 tasks×4 CPU/4 DCU，Elapsed 00:10:24，MaxRSS
  14.1 GiB）：L24 stencil_seconds 1.3116→1.1455 s（−12.66%；dslash1
  0.4285→0.3355、dslash2 0.309→0.2345，contract 不变）、setup total
  5.1283→4.8947 s（−4.56%）；L32 stencil_seconds 3.7236→3.3616 s
  （−9.72%；dslash1 1.0315→0.8375、dslash2 0.7305→0.572，contract 不变）、
  setup total 12.3332→11.8057 s（−4.28%）；全部 PASS、gate_events=0。
  最终库 `a3cc977a…`（主线重编并 stage，sha 相同）三样本 76277279
  （c10r3n11，Elapsed 00:04:37）：L24 setup median **5.0057 s**（stencil_seconds
  1.1425）、L32 **12.1111 s**（stencil_seconds 3.3602），全部 PASS/gate0；
  L16 最终库 smoke PASS 且 4 rank 资产逐位相同；正式快速门 76277571
  **30/30 PASS**（0 SKIP/FAIL/ERROR/TIMEOUT，112.90 s）。
- **2026-12-16 正结果（block ortho 索引增量 walker，`logs/v202612152206.txt` §56）**：
  `multigrid_local_orthogonalize_cgs2` 四个循环的逐元素除模解码改为每线程
  初始化一次、按 `blockDim` 增量推进 `MultigridOrthoWalker`（线性/进位两
  路径，映射顺序不变）；L8 四数据集与当前基线库逐位相同；L32
  block_ortho **0.1367→0.0895/0.0917 s（−33%）**；提交 `65b57d0a`。
  注：测量时并发会话未提交头文件构建的基线库 `c091532a…` 自身 L32
  质量 FAIL（2000 it / 9.6e-8），与本改动无关；干净 HEAD 全量重编库
  `4dd790e4…`（含 walker）在 L32 batch32 上 **PASS 127 it /
  6.16–6.27e-10 / solve 8.91–8.97 s、null 13.39–13.41 s、
  stencil_total 4.58–4.59 s、total 18.590–18.604 s**（作业 75883751），
  确认此前 FAIL 仅来自并发 WIP（`logs/v202612152206.txt` §56–§58）。
- **2026-12-16 正结果（spatial_direct lonv 跳过无用块元数据，`logs/v202612152206.txt` §55）**：
  `_exchange_lonv_patch` 将 `spatial_direct` 判定提前，仅在 fallback 路径
  构造 `patch_blocks`/`send_blocks`/`recv_blocks`（原 fast path 浪费
  8192 元组及排序）；4-rank 逐位单测通过，L32 lonv_exchange
  **0.572→0.537 s（−6%）**、PASS 126 it / 5.967e-10 / solve 8.840 s、
  total 18.558 s；提交 `49a709e9`。
- **2026-12-16 正结果（lonv 远端层单次 permuted 拷贝，`logs/v202612152206.txt` §53）**：
  `_exchange_lonv_patch` 对 t-only 几何按 patch_t 重排 `recv_displs`（非单调，
  OpenMPI 实测可用），用一次 `torch_patch[..., first:stop:step, :].copy_`
  写回两个远端层；4-rank 逐位单测通过，L32 A/B lonv_exchange
  **0.641→0.566 s（−12%）**、total 18.675→18.594 s，PASS 126 it /
  5.95e-10；`PYQCU_LONV_PERMUTE_UNPACK=0` 回退；提交 `3ddd4b16`。
- **2026-12-16 小正结果（默认 in-run batch 32→33，`logs/v202612152206.txt` §47/§52）**：
  `solve_case.py`/`worker.py` 的 `--build-batch-size` 默认改为 33，使 33 个
  tagged run 单组完成（L32 subtract 0.905 s vs 0.945–0.959、stencil_total
  4.564 s；L24 subtract 0.272 s、stencil_total 1.654 s）；独立 cache builder
  的 `--batch-size` 仍为 32；提交 `07f2309c`。
- **2026-12-16 正结果（lonv 本地层连续 run 合并拷贝，`logs/v202612152206.txt` §49）**：
  `_exchange_lonv_patch` fast path 将 patch_t 连续的本地层合并为一次
  `narrow(8, patch_start, count)` 拷贝（L32 为 2 层合并，每粗站点 8 个
  连续复元素）；4-rank 逐位单测 `LONV_MERGE_BITWISE_PASS`，L32 A/B
  lonv_exchange **0.6685→0.5425 s（−0.126 s，−19%）**，PASS 129 it /
  5.647e-10 / total 18.814 s；`PYQCU_LONV_MERGE_LOCAL=0` 回退；提交
  `7792e616`。
- **2026-12-16 L24 生产行最新库复核（`logs/v202612152206.txt` §48）**：
  最新库 `ab2c7c2a…` 在 L24（24³×64、c128、4 rank t-only、dof 12 16、
  mg-grid 4×4×4×4、nv3/2e-1）**PASS 103 it / 6.032e-10 / solve 3.309 s**，
  in-run setup **8.998 s**（null 6.998 / lonv 0.299 / stencil_total 1.674，
  其中 contract 0.428、dslash1 0.425、dslash2 0.304、subtract 0.287），
  为 QUDA 总量 32 s 的 **0.28×**、MG 本体 24 s 的 **0.375×**（历史 30.1 s
  基线 3.34×），外层 103 it 与 frontier 一致。
- **2026-12-16 正结果（null builder 缓存随机初值，`logs/v202612152206.txt` §44）**：
  48 次内层求解原本各自以固定 seed 23333 重生成同一个随机 `x_o`；现
  `!a_basis` 只生成一次 `cached_x0`，设 `_MG_USE_INIT_GUESS_=1` 并在每次
  求解前 D2D 拷入 `full_solution` 奇半（数值逐位相同，A-basis 不变）。
  L8 四数据集与 pair3 基线逐位一致；L32 PASS 128/127 it / 5.48–6.32e-10 /
  solve 8.95–8.90 s、null 13.66 → **13.45–13.49 s**、total
  **18.83–18.87 s（累计 −38.3%～−38.1%）**；transition 5/5、快速门
  30/30 PASS；库 `ab2c7c2a…`。
- **2026-12-16 正结果（多 rank BiCGStab 点积成对归约，`logs/v202612152206.txt` §43）**：
  `_run_distributed_c128` 将 rho+norm2 与 ts+tt 各合并为一次 host 往返 +
  count=4 Allreduce（5→3 次）；采用 cuBLAS 本地点积保持操作数/顺序，
  L32 PASS 128/127 it / 5.57–5.87e-10 / solve 8.94–8.86 s，null
  13.79–13.91 → **13.66–13.67 s**、total **19.03–19.06 s（累计 −37.5%～−37.6%）**；
  transition 5/5、快速门 30/30 PASS；库 `98ba342c…`。自定义 pair 核版本
  null 13.04–13.06 s 但外层 132 it，未采用。
- **2026-12-16 正结果（tagged stencil 源填充合并，`logs/v202612152206.txt` §39）**：
  `multigrid_quda_tagged_fill` 改为一站点一线程、循环 e=12 个分量（几何/
  tag 只解码一次，分量平面内连续合并写入），fill **0.256→0.123 s（−51%）**、
  stencil 4.49→4.36–4.38 s、total **19.26–19.37 s（累计 −36.5%～−36.8%）**；
  L8 `lonv` 逐位相同，`hnn/hdg/sit` maxabs ≤9.4e-12（末位舍入），
  transition 5/5、快速门 30/30 PASS，L32 PASS 127–128 it / 5.60–6.10e-10；
  库 `4f553da2…`。
- **2026-12-16 正结果（null 内层奇数 RHS 跳过 even-half 工作，`logs/v202612152206.txt` §38）**：
  `launch_multigrid_build_null_vectors` 的 `!a_basis` 内层求解通过
  `PYQCU_BISTABCG_ODD_ONLY` 通知 `LatticeCloverBistabCg`：`b_e==0` 时
  `__init__` 直接把 `b_o` 拷入 `b__o`（跳过 `A_ee^{-1} b_e` 与 D_oe 两趟），
  `run()` 跳过未用的 `x_e` 重建（L8 四数据集与基线逐位相同，transition
  5/5、快速门 30/30）；L32 in-run null 14.19/14.03 → **13.91/13.84 s**、
  total **19.43–19.49 s**（累计 −36.1%～−36.3%），PASS 128 it /
  6.05–6.12e-10 / solve 9.01–9.03 s；库 `904e3fa1…`。
- **2026-12-16 正结果（tagged stencil dslash1+inverse 融合，`logs/v202612152206.txt` §37）**：
  `launch_multigrid_build_stencil_local` 的 dslash1 改用已有融合模板
  `wilson_dslash<T,true,phase>`（`ApplyClover` + `block_diagonal=clover6`）
  直接写 `even_inverse`，删除独立 inverse 相位与字段往返；L8 四数据集与
  基线**逐位相同**，transition 5/5、快速门 30/30 PASS。L32 in-run
  stencil **4.769→4.497 s（−5.7%；dslash1+inverse 1.292→1.029 s）**、
  stencil_total 5.020→4.745 s，PASS 127 it / 6.207e-10 / solve 8.961 s；
  `PYQCU_MG_STENCIL_NO_FUSE_INVERSE=1` 保留回退（库 `922d18ee…`）。
- **2026-12-16 负结果（null 内层零初值，已回退）**：
  `launch_multigrid_build_null_vectors` 的内层 Schur 求解由随机 x0 改为
  零初值后，L32 `--nv-solve-atol 2e-1` 使 null 14.027→6.984 s、total
  19.808→12.760 s，但外层 2000 it / 8.563e-8 FAIL；容差收紧扫描
  （1e-1/5e-2/2e-2/1e-2）质量恢复至**优于**随机基线（外层 91/85/82/80 it
  vs 129 it）但 null 26.3/43.1/65.4/85.0 s、total 32.0–90.8 s。近临界
  Schur 低模放大残差误差，零初值在松容差停止过早导致基质量崩溃；收紧
  容差成本高于随机初值。L8 两模式均 PASS（9.5276e-9 / 9.5254e-9，基
  旋转 lonv maxabs 2.688e-3）。细节见 `logs/v202612152206.txt` §36。
- **6×6 门控**：`clover_schur_matrices_block_diagonal(clover_ee_inv,
  clover_oo, set)` 与求解器同一判定；跳过的块元素严格为零，跳过
  不改变结果。dense/外部 Clover 自动回退 12×12。
- **inverse 访存合并（2026-12-15，`logs/v202612152042.txt`）**：
  `multigrid_local_onsite_inverse` 线程解码改 site-fastest（原 row-fastest
  使 12 行跨 matrix plane 访问），L32 inverse 1.270–1.395 → 0.566–0.568 s
  （−55%）、stencil_total 6.70 → 5.993 s（−10.5%）；L8 资产逐位相同、
  transition 5/5 PASS。
- **Python setup 路径优化（2026-12-15/16，`logs/v202612152206.txt`）**：
  `qcu_gauge_to_kupl` 改为时间对视图 + 棋盘掩码 `np.copyto`（逐位相同，
  约数倍加速）；in-run/cache-builder 只在 HDF5 读取线程转换一次 patch
  gauge parity 并同时传给 patch Clover 与 `build_coarse_assets`；
  supplied Clover device 张量匹配时直接绑定不再分配/复制 4×1.2 GB。
  L32 in-run `total_seconds` **30.491 → 22.932 / 22.833 s（−24.8% /
  −25.1%）**（null 16.603 → 14.335/14.204，clover_patch 3.983 →
  0.475/0.476，stencil_total 9.886 → 6.525/6.548；stencil_seconds
  5.993 → 5.986/5.997 不变）；L8 四数据集逐位相同、transition 5/5、
  快速门 30/30 PASS；L32 PASS 127 it / 5.70–5.77e-10 / 8.88–8.89 s
  （基线 128 it / 5.59e-10 / 8.994 s）。追加：`qcu_gauge_to_kupl` 再改为
  8 组空间棋盘切片直拷（逐位一致；L32 null 14.06 s、total 21.80 s，L8
  四数据集逐位相同，`logs/v202612152206.txt` §13）。追加：`_lonv_block_view` 改返回
  strided view，消除 patch 写入/sendbuf 打包的双重块拷贝（L16 4-rank
  MPI 逐位单测与 L8 四数据集逐位相同），L32 lonv_exchange 2.07 →
  1.70 s、total_seconds **22.425 s（累计 −26.5%）**，L32 PASS
  127 it / 6.112e-10 / 8.902 s。
- **subtract source 分块 staging（2026-12-15，`logs/v202612152206.txt` §10/§11）**：
  `multigrid_local_onsite_subtract_batched` 按 `kExampleChunk` 分块
  staging source；细扫 32→16→8→4，chunk4 最优（shared 33.8→12.3 KB，
  ~5 blocks/SM）：L8 四数据集逐位相同、transition 5/5；
  L32 subtract **1.461–1.471 → 0.941–0.957 s（−35%）**、
  stencil_seconds 5.986→5.479 s、total_seconds **22.0 s 级（累计约
  −27%）**，PASS 127–128 it / 5.6–5.9e-10 / 8.88–8.94 s
  （库 `4581e706…`；chunk16 `464d597d…` 为中间点）。追加：t-only 几何
  lonv 本地层整层拷贝 (`logs/v202612152206.txt` §20)，MPI 逐位单测与 L8
  逐位相同，L32 lonv_exchange 1.70→1.605 s（约 −6%），PASS 126 it /
  6.060e-10 / 8.863 s。再追加远端整层 Alltoallv 快路径
  （`logs/v202612152206.txt` §21）：MPI 单测与 L8 逐位相同，L32
  lonv_exchange 1.605→1.188 s（相对最初 2.150 −45%），total_seconds
  21.122 s，PASS 127 it / 6.153e-10 / 8.905 s。再追加整层拷贝改用 torch CPU
  strided copy（`logs/v202612152206.txt` §23）：MPI 单测与 L8 逐位相同，
  L32 lonv_exchange 1.188→0.642 s（相对最初 2.150 −70%）、total_seconds
  **20.583 s（累计 −32.5%）**，PASS 129 it / 5.586e-10 / 9.054 s。再追加：
  `qcu_gauge_to_kupl` 棋盘切片改用 torch CPU strided copy（`logs/v202612152206.txt`
  §24；302 MB 0.235→0.094 s，L8 四数据集逐位相同，L32 PASS 128 it /
  5.738e-10 / 8.914 s，total 20.741 s 属 null 波动内）。再追加：in-run CUDA
  setup 在 D2H 前只取本 rank 局部粗片（`logs/v202612152206.txt` §25；L8
  逐位相同），host_transfer 0.207→0.104 s、stencil_total 5.196 s、
  total_seconds **20.417 s（累计 −33.0%）**，PASS 127 it / 5.652e-10 /
  8.948 s。再追加：`multigrid_local_orthogonalize_cgs2` 预计算仿射索引
  strides 去除 per-element 除法（`logs/v202612152206.txt` §27；L8 四数据集
  逐位相同），block_ortho 0.197→0.136 s、stencil_total 5.135 s、
  total_seconds **20.209 s（累计 −33.7%）**，PASS 127 it / 5.894e-10 /
  8.896 s。再追加：in-run worker 直接绑定 setup 返回的 device 局部资产
  （`logs/v202612152206.txt` §29），host_transfer 0.104→0.009 s、
  stencil_total 5.047 s、total_seconds **20.100 s（累计 −34.1%）**，
  PASS 126 it / 6.320e-10 / 8.854 s。追加 Clover patch scratch 复用
  （`logs/v202612152206.txt` §30；L8 逐位相同，L32 PASS 128 it /
  5.973e-10 / 8.978 s，total_seconds 19.960 s，累计 −34.5%）。再追加复用
  Clover 线程已上传的 gauge_device（`logs/v202612152206.txt` §31；L8 逐位相同），
  L32 PASS 127 it / 5.875e-10 / 8.903 s，total_seconds **19.889 s
  （累计 −34.8%）**。再追加 `_build_cuda_null_vectors` 在 GPU 上构造
  parity gauge（`logs/v202612152206.txt` §33；L8 逐位相同），null 14.150→
  13.943 s、total_seconds **19.770 s（累计 −35.2%）**，PASS 128 it /
  5.883e-10 / 8.971 s。追加 Clover in-place/make-only 模式
  （`logs/v202612152206.txt` §35；L8 逐位相同，省 scratch/未用张量约3.6 GB，
  L32 PASS 127 it / 5.591e-10 / 8.881 s，clover_seconds 0.235 s、
  clover_patch 0.631 s）。
- **contract**：每线程 33 个复数累加器（c128 = 66 double）溢出
  local memory；run 分块后逐 run 的 site 求和顺序不变，结果逐位
  一致。**2026-12-16 00:2x（`logs/v202612152206.txt` §15）**：主路径
  `chunk==kRunChunk`（16）固定边界展开、`chunk==1` 特化，消除动态
  下标/溢出；L8 四数据集逐位相同，L32 contract **2.12→1.400 s
  （−34%）**、stencil_seconds 5.48→4.76 s、total_seconds **21.151 s
  （累计 −30.6%）**，PASS 126 it / 6.143e-10 / 8.793 s（库 `59ea4e8c…`）。
- **验收**：L32 levels=2 四版对照 127–129 it、真残差 5.8–6.3e-10
  （同库重复本身即有 ±2 it / ±3% 残差的分布，见任务书）；
  `PYQCU_MG_STENCIL_PROF=1` 打印 `clover6=0/1`。
