# 全算符 A 版多重网格（U1 迁移）

状态：研究原型，已全链打通（2026-12-11/12，AC9R cuda-qcu）。
历史与逐项实测见 `logs/v20261211.txt`（阶段 2）、`logs/v20261212.txt`；
短期计划与未完成项以 `logs/v20261212.txt` 为准。

> **2026-12-12 06:5x 用户指示：A 版（方向 2）仅参考保留，优先级始终
> 顺延，不立项**；本文件保留为未来独立阶段的参考笔记。当前活跃的
> 多源生产议程（P1–P6）见 `logs/v202612120330.txt` §3。

## 1. 与 S 版的关系

| | S 版（Legacy-MG，现役生产） | A 版（本迁移） |
|---|---|---|
| fine 算符 | 奇偶 Schur 补 `S = A_oo − κ²D_oe A_ee⁻¹D_eo`（单宇称压缩场） | 全 Clover-Dirac `A`（两宇称全格点） |
| null 向量 | 奇子空间 | 每物理格点 full 4-spinor |
| 粗算符 | P†SP：33 张量（sit + 8 近邻 + 24 角块） | P†AP：9 张量（sit + 8 个 ±方向；A 单跳 ⇒ hdg≡0） |
| 外层 | 解 S 再重建偶部 | 直接解 A |

动机是 QUDA 架构对齐：粗层张量从 33·E²·Vc 降到 9·E²·Vc。

## 2. 关键布局（务必牢记）

QCU CUDA native 场是「双宇称槽」折叠存储：
`[slot][e][X][Y][Z][T/2]`，物理时间 `t' = 2*t + ((x+y+z)&1 ^ slot)`
（权威依据 `pyqcu/testing/simple/_layouts.py::qcu_gauge_to_kupl`）。

A 版 null 向量**存 plain 物理时间轴** `[e][X][Y][Z][T]`：构建器每次 solve
前 plain→native、solve 后 native→plain（`multigrid_plain_to_native` /
`multigrid_native_to_plain`），ortho/extract 用 plain 索引；tagged
fill/contract 的 null 读取用物理 t′，native 写入用 slot/tc。
若 ortho 直接按 plain 读 native 槽位，`P†P` 会错（实测 0.459）。

## 3. C++ 组件（cpp/cuda/qcu）

| 组件 | 位置 | 说明 |
|---|---|---|
| full matvec | `src/apply_clover_dirac.cu` → `LatticeCloverBistabCg::dirac_full` | `out_e=A_ee v_e−κD_eo v_o`、`out_o=A_oo v_o−κD_oe v_e` |
| 物理 prolong/restrict | `src/apply_multigrid_a.cu`（`applyMultigridPhysicalProlongQcu`/`RestrictQcu`） | ABI；与 torch 参考逐位一致（2.6e-16、伴随 4.2e-16） |
| 9 块 tagged 组装 | `include/multigrid_quda_setup.h` 的 `*_physical` 内核 + `launch_multigrid_quda_setup` 的 `a_basis` 分支 | 33 轮 tag 复用、物理块收缩、host demux |
| 粗层 BiCGStab | `src/apply_multigrid_a_coarse.cu`（`applyMultigridACoarseSolveQcu`） | 宽 dslash + cublas 共轭点积；`hop_diag==nullptr` 跳过对角块 |
| no-hdg | `multigrid_coarse_dslash_wide` 的 `hop_diag==nullptr` 分支 | A 基 hdg≡0，省 3 GB/次粗 matvec |
| demux 优化 | `launch_multigrid_quda_setup` host demux | `a_basis` 下不分配/计算 `w_dg`（E12 省 3.06 GB、E16 省 5.44 GB） |

env：`PYQCU_MG_NULL_A=1`（A 版）、`PYQCU_MG_QUDA_SETUP=1`（tagged 组装）、
`PYQCU_MG_BLOCK_ORTHO=0`（跳过 Python 冗余二次正交化）。

## 4. Harness（研究原型，data/tmp）

`data/tmp/a_fgmres_vcycle.py`：
`--selfcheck`（R·A·P/Gram/粗解精度）、`--cpp-rp`、`--cpp-coarse(-solve)`、
`--no-hdg`、`--profile`、`--smoother-iters`、`--coarse-maxiter`、
`--restart`、`--atol`、`--source`。
`--atol` 设为 1e-9 时，停止判据是**每次重启重算的真残差**（reliable 语义），
不是 Givens 估计（后者曾低报 6.6×）。

资产：`data/tmp/s3/l8.npz`（8³）、`data/tmp/s3/l24_E12_sit_hnn.npz`
（L24 E12，3.7 GB）。组装/检查：`data/tmp/a_stencil_probe.py`。

## 5. 实测（AC9R Z100SM）

8³（E8，sm5/cmi8/restart5/no-hdg/reliable）：**56 次 / 8.21e-10**；
selfcheck `R·A·P` 8.61e-13、Gram 6.7e-16、粗解误差 4.632e-6。

L24（E12/nv3，sm5/cmi8/restart5/no-hdg/reliable）：

| 版本 | 迭代 | 真残差 | 墙钟 |
|---|---:|---:|---:|
| 全 Python 基线 | 490 | 6.58e-6 | 1354 s |
| C++ RP + C++ 粗解 | 337 | 9.91e-7 | 232 s |
| + no-hdg | 686 | 9.84e-10 | 214 s |
| + 增量 MR（1 matvec/步） | 704 | 9.95e-10 | **184 s** |

分项（686 次口径）：fine matvec 102 s / 粗解 88 s / Python 其余 ~24 s。
对照：S 版生产 4 rank 11.78 s（57 次），QUDA c128 nvec12 25.7 s（231 次）。

## 6. 已知限制与下一步

1. **E16/grid4 已可构建（2026-12-12）**：grid4 使 tagged setup 的 `q_dev`
   降到 467 MB，A E16 cache 资产成功写出（3.19 GB；lonv 全格 A 基、
   sit/hnn 9 块、hdg 零；tagged setup 208 s）。留存的 schema 问题：
   cache manifest 的 shape 表仍按 S 版 t 压缩几何，A 基（coarse t=16）
   会报 `lonv shape` 错误；生产 worker 使用 A cache 前需给 schema 加
   null_basis/几何字段。
2. **E16/grid4 原型不具竞争力**：`a_fgmres_vcycle.py`
   （--cpp-rp --cpp-coarse-solve --no-hdg，1 DCU）converged=true，
   **566 外层 cycle / 147.8 s / 真残差 9.989e-10**；S 版 E20/grid4
   只有 47 cycle / 5.0 s（4 rank）。9 块/127 MB 的结构优势被 12× 的
   迭代数抵消——A 粗空间（E16、grid4、当前 null-vector 构造）在 L24
   上太弱。
3. **下一步（研究级）**：更强的 A 粗空间（E24+、或改变 null-vector
   构造/粗化策略）才能让 A 版进入生产；仅靠移植不够。4 rank 仍需把
   粗层 halo 接入 `applyMultigridACoarseSolveQcu` 并核对物理
   restrict/prolong 的分域语义。
4. 负结果勿重复：restart 10、cmi4/6、sm3、无 hdg 之外的对角近似、全 Python 粗层。
5. 当前可交付基线仍是 S 版：E20/grid4 + fine64 + mu10，t=0 4.978 s
   （2.70× BiCGStab）、t=6 5.014 s；详见 `docs/mg_legacy_tune_20261212.md`。
