# PyQCU 与 PyQUDA/QUDA 在昆山超算的真实生产性能对照

> 任务书 + 实测报告。状态：**2026-12-17 更新（对齐 stab74-Kunshan 主数据见 §6.10.1；旧 small-E/tune-off 行见警示）——此前 2026-12-15 更新：L24/L32 6 格
> `[stout]×[point,wall,laplace]` 矩阵、L24/L32 ABBA、1/2/4-rank 覆盖、
> 最佳 MG（含 L48 grid [2,1,1,4]）与混合精度补测全部闭环；并追加解向量级
> 直接比对验收（§6.7，canonical 解逐点比较，工作簿 29 表）**；
> L48 只测了 raw×point 且 c128 MG 因 16 GB 显存不含 `PYQCU_MG_FINE64=1`。
> 所有数字均来自本机命令或 Slurm 作业日志，未实测的条目明确标注「未验证」。
> 全部逐档实测数据已汇总为真实 Excel 工作簿
> `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（29 个工作表，含逐列表头批注、说明/注释行、冻结窗格、筛选与状态着色；Markdown 镜像 `docs/kunshan_pyquda_pyqucu_measurements-xlsx.md`，覆盖
> 最佳对照、输入身份、配置定义、6 格矩阵、ABBA、2-rank、L48、330 条 tune
> 候选、in-run setup 分项、冒烟/验证、全量 sacct 台账、事故修复与源文件索引、
> 解向量直接比对、自旋基诊断与 QCU 混合精度 BiCGStab 全部实例对照；
> 由 `refer/huzc/make_measurements_workbook.py` + `workbook_xlsx.py` 从 JSON 实测产物自动生成；真实 `.xlsx` 含 00_README、每表 title/desc/note 行、逐列表头批注与 FAIL/best 单元格注释）。
> 2026-12-17 PM + 晚第三次纠正主工作簿（v3）：**对齐 stab74-Kunshan 最佳配置 + 满血 tuned QUDA
> 重测主数据** `docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`
> （00_README + 7 数据表：10 个有效 arm 配置定义、130 行 matrix rows（smallE 假 MG
> 已剔除）、26 行 summary（含精确配置/独立 true_final_residual/final_iterations/
> preconditioner_gate_events）、286 行 mg_best tune 候选、65 行 QUDA tuning 证据、
> job ledger、三次严重错误更正/协议；`max_iter=5000`、solver target c64 5e-7/c128
> 5e-9、gate c64 1e-6/c128 1e-8；`mg_best` E20/grid4444/nv3 + `--tune-solver`；
> QUDA `QUDA_ENABLE_TUNING=1` + `--quda-tuning` + `--solve-tol`）；v2 qcu MG
> in-run 行因 null-builder 别名 bug 作废并由 v3 重测替换（`logs/v202612172050.txt`）；
> 旧 156 行 aligned（`02f6a27b`）仅历史保留；
> 旧 `docs/ac9r_latest_cuda_qcu_full_quda_measurements.xlsx`（12 表）、
> `docs/kunshan_baseline_cuda_qcu_full_quda_measurements.xlsx`（29 表 stab74
> 基线）与 `docs/ac9r_kunshan_cuda_qcu_quda_comparison_summary.xlsx`（旧 8 表 +
> aligned sheets 08–10）保留并已加更正警示；旧 AC9R MG/QUDA 行仅作
> “其他配置（small-E 固定、QUDA tune-off）”历史记录。
> 当日任务书/验收快照另见 `logs/kunshan-v20261215.txt`（含监控器任务书更新）。
> 2026-12-15 03:xx 因 L48 DCU 崩溃在仓库根目录留下 11+2 个
> `core.<pid>`（每个 2.4–5.6 GB）写满 `/public` 50 GB 配额，已删除这些
> 崩溃转储（非用户数据）恢复空间，并在进程内设置 `RLIMIT_CORE=0`；
> 此项删除按事故处置记录，不属于常规文件清理。

> **⚠ 严重实测错误与纠正（2026-12-17）**：2026-12-17 03:20 的 AC9R 6 格矩阵
> （`logs/v202612170320.txt`；工作簿旧 `05_MG_RawPoint_AC9R` / `08_MG_Sweeps` /
> `08_Matrix_6cell_Rows_AC9R` / `09_Matrix_Summary_AC9R`）有两项严重口径错误：
> (1) **cuda-qcu MG 用的是 raw-point 小 E 固定配置**
> `mg_fgmres_mr_p2m12_E{1,2}_cmi1_grid4444`，并非 Kunshan 对齐的 **`mg_best`**
> （E20 `--dof 12 20`、`--mg-grid 4 4 4 4`、nv3、FGMRES+MR、`coarse-max-iter 8`、
> `coarse-tol-factor 1e9`、`--restart 5`、in-run + `--tune-solver` 逐格 tune；
> c128 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`）；
> (2) **QUDA 侧是 tune-off**（`QUDA_ENABLE_TUNING=0`、PyQUDA `enable_tuning=False`、
> benchmark 强制 `invert.tune=NO`），并未执行 QUDA autotune，不能称为
> “满血 QUDA 经 tune”。该批 MG/QUDA 行**只能**作为“其他配置（小 E 固定、
> QUDA tune-off）”的历史记录保留，**绝不得**用于“cuda-qcu 最佳配置 / 满血 tuned
> QUDA”对照或结论。已按 `stab74-Kunshan` 配置协议重测：新数据见
> `logs/v202612170615.txt` 与工作簿 aligned sheets；完整协议与防再犯规则见
> §6.10 末尾、`skills/pyqcu-env-ac9r`、`skills/pyqcu-testing-pyquda`。
> 该口径更正同样适用于 §6.8/§6.9 的旧 AC9R QUDA 行（全部
> `QUDA_ENABLE_TUNING=0` tune-off；旧 MG 为 small-E 固定配置）。
> 另同批修复并记录 worker `--tune-solver` 迭代数解析缺陷（outer=bicgstab
> 误把 11 个 FGMRES tuning 候选行累加为 iterations，如 L32 raw_wall c128
> 594→实际 24、L32 raw_laplace c64 570→实际 21）；aligned 工作簿保留
> `iterations_reported` 与由原生日志重算的修正值。

> **⚠ 第二次严重实测错误与纠正（2026-12-17 PM）**：上一轮 aligned 重测仍有
> 四项严重问题，已按用户 2026-12-17 指示重测并写入全库：(1) **`--max-iter 1000`
> 太小**，许多 arm/cell 在 1000 上限或边界停住、未真正收敛；需 `max_iter=5000`
> 并检查 solver target 与严格门（旧 c64/c128 在 1e-6/1e-8 边界停住，独立真残差
> 略超门）；(2) **qcu-mg 展示只给 `best` arm 名，未给具体配置**，无法核对
> `outer/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/coarse_max_iter/coarse_tol_factor/
> restart/build_batch_size/coarse_c64/fine64/tune winner`；(3) **`qcu_mg_smallE_*`
> 是假 MG**（小 E 固定配置），测量/展示它没有意义，已从 runner、矩阵、汇总、
> 工作簿、文档和 skills 完全剔除；(4) **汇总缺独立真最终残差与真实最终迭代
> 次数**，且旧多作业共享 native log 还造成迭代聚合同步/污染；现每行/汇总导出
> `true_final_residual`、`final_iterations`（+ median/per-solve/source）。
> 纠正后协议：`max_iter=5000`；c64/c128 solver target 5e-7/5e-9，严格 gate 仍
> 1e-6/1e-8；smallE 剔除（13 cell ×10 arms=130 行）；`mg_best` 配置逐 cell 展开；
> QUDA `--solve-tol` 5e-7/5e-9 与 `--tol` 1e-6/1e-8 分离、full build + tune ON。
> 旧 `02f6a27b` aligned 数据仅历史保留，不得再作为主数据引用；新主数据见
> 纠正日志 `logs/v202612170959.txt`、aligned 工作簿与 §6.10.1。

> **⚠ 第三次严重实测错误与纠正（2026-12-17 晚）**：v2 aligned 的
> **`qcu_mg_best_*` in-run** 行被静默代码缺陷污染并已作废。CUDA in-run
> null-vector builder 只构建 `A_ee^{-1}` 与 `A_oo`，把 `clover_odd_inv` 别名
> 为 `clover_even_inv`；`92b889cb` 后默认开启的 symmetric BiCGStab 预条件却把
> 它当真实 `A_oo^{-1}`，粗空间变成垃圾 → V-cycle 几乎只剩平滑，FGMRES-GATE
> 关闭预条件（window factor ~0.90），mu8/10 需要 1600–1900 it / 8–9 s，
> tuner 被迫选 `mu35`（L24 stout_laplace c128 4.28 s）。同一当前库下显式历史
> cache（`cache_c64_lv2_E20_mg4x4x4x4_tm1_nv3.h5` + fine64）仅 **51 it /
> 1.943 s**（mu10，gate_events=0），强制 `SYMMETRIC=0` 的 in-run 为 50 it /
> 1.97 s；历史 2.367 s/60 it 的 5.68× 数据真实存在（但其 BiCGStab 分母
> 13.434 s 是旧版；当前优化后 BiCGStab 为 3.776 s，故同库可比的 MG/BiCG 应约
> 1.94×，而非 v2 所显示的 BiCG 领先）。修复：`cpp/cuda/qcu/src/multigrid.cu`
> null builder 强制 `PYQCU_CLOVER_BISTABCG_SYMMETRIC=0/EVEN=0`（旧 odd-Schur
> 内层，只用 A_ee^{-1} 与 A_oo，不增 L48 显存）；`lattice_clover_bistabcg.h`
> 对 `clover_oo_inv==clover_ee_inv` alias fail-closed；`kupl_multigrid.py`
> 修 `null_vector_seconds` 报告覆盖 bug。v2 qcu MG 数据作废；v3 用重编库
> （sha256 `3424ac3a…`）重测全部 qcu MG 臂，强制 `preconditioner_gate_events==0`
> / `gate_disabled==False` + 显式 cache 对照。**禁再犯**：tuner 选出
> `mu_post≥20` 且 mu8/10 数千迭代/门控关闭 = 层级损坏信号，不得发布；详见
> `logs/v202612172050.txt` 与 `ac9r-aligned-results-v3`。原 v2 MG 表/计数
> 已被 v3 替换（见 §6.10.1 与工作簿）；standalone QCU（旧库 d48247b2）与
> QUDA 数据不受此 bug 影响。

## 1. 任务定义

### 1.1 目标

在昆山超算（SCNet 华东一区【昆山】）的 Hygon DCU Z100SM 上，用
`~/data/*.lime` 中的真实规范场，对 **PyQCU 原生 DCU 后端** 与
**PyQUDA/QUDA** 做同输入、同物理问题的生产性能对照；双方各自选取实测最佳
配置；结果必须可复现、可核对、不得把 SKIP/FAIL 当 PASS。

### 1.2 通过标准（硬门）

1. 两侧读**同一条 LIME**（记录文件 SHA256）和**同一个源数组**；质量、
   `csw`、时间边界、精度/容差一致。
2. 双方各自报告独立真残差；`true_residual ≤ 1.05 × tol` 才判 PASS。
   c64 容差 `1e-6`，c128 容差 `1e-8`。
3. 每侧至少覆盖 fine-only 与 multigrid（或混合精度）候选；按 steady
   solve 中位墙钟选出每侧最佳；报告 setup、solve、端到端三项。
4. 最佳配置用 ABBA 顺序复测，给出 median/min/max；覆盖 1/2/4 rank
   （一卡一 rank）与至少 L24×64、L32×64；L48×96 按资源例外执行或明确
   标注未执行。
5. 代码与提交脚本在 `refer/huzc/`；环境技能 `skills/pyqcu-env-kunshan/`
   同步；过程与结果日志按 `log` 技能归档。
6. **解向量级验收（2026-12-15 追加硬门）**：每个验证组（格点/rank/源场/dtype）
   的**双方最快严格门通过配置对**（主验收配对）必须保存 canonical
   `[spin,color,x,y,z,t]` 解并逐点比对；要求两侧严格真残差门通过且
   `relative_l2 = ||x_qcu - x_quda||_2 / ||x_qcu||_2`
   ≤ `1e-4`（c64）/ ≤ `1e-6`（c128）。同组其余候选配置对也全部记录在
   工作簿 `26_SolutionComparison` 作为跨求解器诊断（不同候选残差/条件数
   敏感度不同，不替代主验收配对）。当前生产入口两侧同 spin 基，不启用
   历史 `--spin-transform V`；工具 `refer/huzc/compare_solutions.py` 与
   `bench_pyqcu_pyquda.py --solution-compare`。

### 1.3 不在范围

- 不做物理结果（关联函数、谱）的物理论文级分析；点源性能对照不等于
  wall source 生产测量。
- 不在同一进程内同时加载 `libqcu.so` 与 `libquda.so`。
- 不修改共享 venv、共享 QUDA 安装或系统配置；不删除任何用户数据文件（磁盘紧张时仅将旧/部分解文件迁移至 `~/tmp`，保留 `MANIFEST.txt`，见 §7/§8；历史 core 转储事故处置另记）。

## 2. 环境（2026-12-14 实测）

| 项 | 值 |
|---|---|
| 集群/分区 | SCNet 华东一区【昆山】，`kshdnormal`（Hygon DCU Z100SM ×4/节点，gfx906，32 CPU，126500 MB） |
| 登录节点 | `login10`；无 `/dev/kfd`，`rocm-smi` 无设备（正常） |
| 环境入口 | `~/env.sh -> ~/configure/lib/kunshan-v20261214/env.sh` |
| 模块 | git 2.30.2、cmake 3.25.0、devtoolset 7.3.1、hpcx 2.11.0/gcc-7.3.1、gcc 13.3.0、DTK 25.04.4 |
| QUDA | `/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906`，`libquda.so` 354,781,096 B，sha256 `904e2acb6310c4c68a37c8af8f266a3ebfd8411fd9ba36ca0ad886c1bca3b78e`，版本 `1.1.0-d615172-dirty-gfx906`；满血配置/脚本/补丁/double-MG 边界见 `skills/pyqcu-env-kunshan/references/quda-dcu-full-build.md`（已安装库为 DTK 25.04.4 + gfx906；共享库无 double MG/QIO，c128 MG 走混合精度） |
| PyQUDA | `/public/home/huzhch_p/.39Pyquda/bin/python`（3.9.18），PyQUDA 0.10.51、pyquda_utils 0.10.51.post26、cupy 12.3.0、mpi4py 4.1.1；**无 torch、无 h5py** |
| PyQCU | `/public/home/jiangxy_1/.venv/bin/python`（3.8.13），DTK torch 2.1.0a0（HIP 5.4.23453）、numpy 1.24.4、h5py 3.11.0、Cython 3.2.9 |
| MPI | hpcx OpenMPI 4.1（`mpirun` 实测可用）；Git 用户 `sunpeng_1`，账户 `ybyang` |

### 2.1 PyQCU DCU 构建（本任务实测）

- `bash ./install.sh dcu` 在 `setup.py` 的 `pyproject.toml` license 校验处
  失败（`project.license` 二义性），与 DCU 无关。
- 原生库：`bash cpp/cuda/qcu/make-dcu.sh build`（CMake 3.25.0 + DTK nvcc
  `.../dtk-25.04.4/cuda/cuda/bin/nvcc`）成功；产物
  `data/build/cuda-qcu-dcu/libqcu.so` 6,184,104 B，
  sha256 `14c8d143bb9f87513f353df58284a493be043e8945dfbbbd831134f78bdd37fe`，
  `nm -D | grep -c " T apply"` = 45。
- Cython 桥：手工 `cython -3 --cplus` + `g++ -O3 -std=c++11` 构建，
  产物 `pyqcu/cuda/qcu.cpython-38-x86_64-linux-gnu.so` 537,240 B；
  导入 `applyInitQcu` 成功；`ldd` 解析到
  `pyqcu/cuda/libqcu.so`、hpcx `libmpi.so.40`、DTK `libcudart.so.12`。
- Python 3.8 兼容性：仓库若干 Torch 模块使用了 PEP 585
  `dict[...]`/`tuple[...]` 注解且未启用 postponed evaluation；在 3.8 下
  `import pyqcu.testing.simple.mpi.solve_case` 会报
  `TypeError: 'type' object is not subscriptable`。本任务对
  `pyqcu/torch/{dslash/_wilson,dslash/_clover,dslash/_operator,smear/_stout,smear/_wuppertal,tools/_multigrid}.py`
  补 `from __future__ import annotations`（无运行时行为变化），修复后
  导入成功。**这不是环境问题；环境按 python3.8 配置正确。**

## 3. 输入

| LIME | 格点 | csw | Mass | 文件大小 |
|---|---|---|---|---|
| `beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime` | 24³×64 | 1.160920226 | −0.277 | 509,748,592 B |
| `beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime` | 32³×64 | 1.160920226 | −0.277 | 1,208,077,112 B |
| `beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime` | 48³×96 | 1.160920225783 | −0.277 | 6,115,435,952 B，sha256 `e3b27a2ee9ee3b78…` |

- 源：规范点源 `point_source(lat, [0,0,0,0])`，`[spin,color,x,y,z,t]`、
  complex128，全 spin/color；PyQCU 读 HDF5 `/data`，QUDA 读同一数组的
  `.npy`（PyQUDA venv 无 h5py，`.npy` 是 h5py-free 路径）。QUDA 子进程
  还必须设 `PYQCU_QUDA_ARRAY_BACKEND=cupy`：该 venv 是 cupy 后端、没有
  torch，而基准的默认数组后端是 torch。
- 时间边界：`--t-boundary -1`（反周期）。
- 可选生产变体：PyQCU 的 QUDA 对齐 stout（`nstep=1, rho=0.125,
  dir_ignore=4`）预 smearing 后写回 LIME，供两侧读取同一份 smeared 场。
  预 smearing 工具：`refer/huzc/prestout_lime.py`；冒烟已 PASS
  （单位性、LIME 校验和、读回逐位一致）。

## 4. 对照协议

### 4.1 两侧官方入口（不复制物理实现）

| 侧 | 入口 | 解释器 |
|---|---|---|
| PyQCU | `pyqcu/testing/simple/mpi/solve_case.py --backend cuda` | `jiangxy_1/.venv/bin/python`（3.8 + DTK torch） |
| PyQUDA | `pyqcu/testing/quda/benchmark_quda_lime_mpi.py` | `huzhch_p/.39Pyquda/bin/python`（3.9 + cupy） |

PyQCU 侧由 `solve_case.py` 自己创建 `mpirun`；PyQUDA 侧由编排器
`mpirun -np N` 启动。两侧都保持「一个 Python 进程 = 一个 MPI rank =
一张 DCU」。

### 4.2 候选配置

| 侧 | 名称 | 配置 |
|---|---|---|
| PyQCU | `bicg_c64` | lv1 + 原生 BiCGStab，c64，atol 1e-6 |
| PyQCU | `fgmres_l1_post20_c64` | lv1 + FGMRES，MR post 20，c64，atol 1e-6 |
| PyQCU | `mg_l2_post20_c64` | lv2 Legacy-MG，grid2/E12/mu20，c64（**非最佳 MG 配置**，仅保留为旧基线） |
| PyQCU | `mg_best_c64` | **文档最佳 MG 层级**：E20（`--dof 12 20`）、`--mg-grid 4 4 4 4`、`--nv-iters 3`、FGMRES+MR、`--coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5`、in-run、`--tune-solver`（`pyqcu.tools.tune` 选 outer/mu_pre/mu_post），OMP 4 |
| PyQCU | `mg_best_c128` | 同上 + `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`（c64 粗层 + c64 fine 平滑 + c128 外层；in-run），OMP 4 |
| PyQCU | `bicg_c128` | lv1 + BiCGStab，c128，atol 1e-8（默认：均匀 c128） |
| PyQCU | `bicg_c128_mixed` | standalone `applyCloverBistabCgQcu`，c128 + `PYQCU_CLOVER_BISTABCG_MIXED=1`：c64 Krylov 递推 + c128 可靠真残差刷新/收尾；Kunshan 实测时该 G40 门槛仅单 rank；2026-12-16 AC9R 已实现多 rank 并通过 4-rank L8 验证（`logs/v202612160420.txt`） |
| PyQCU | `mg_mixed_hierarchy`（历史误名 `bicg_c128_mixed_mg`） | **Legacy-MG 混合层级（不是 Clover BiCGStab 求解器；严重测试bug I31）**：`applyCloverMultigridQcu` 的 `run_mixed()`（2 层，c128 fine + c64 coarse/fine64，`PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`，固定 `--outer bicgstab`，无 tune）；日志 `Mixed-precision BiCGStab: N fine iterations` 只是 MG 内层日志，不得当作混合精度 BiCGStab 数据 |
| PyQCU | `two_stage_c128` | c64 MG 阶段 + c128 抛光（`--two-stage` + `PYQCU_MG_COARSE_C64=1`，in-run 构建 c64 粗层，无需 cache），atol 1e-8 |
| QUDA | `bicg_c64` | BiCGStab，c64，tol 1e-6 |
| QUDA | `bicg_c128` | BiCGStab，c128，tol 1e-8（默认：均匀 double） |
| QUDA | `bicg_c128_mixed` | BiCGStab，c128 + `--sloppy-precision single`（double 外层/真残差 + single sloppy Krylov），tol 1e-8 |
| QUDA | `mg_n6_post8_c64` | MG lv2，nvec 6，block 2⁴，nu_pre 0 / nu_post 8，c64 |
| QUDA | `mg_n24_post8_c64` | 同上，nvec 24 |
| QUDA | `mg_n6_post16_c64` | 同上，nu_post 16 |
| QUDA | `mg_n6_post8_c128` | 混合精度 MG（double 外层 + single MG），tol 1e-8 |
| QUDA | `mg_n24_post8_c128` | 同上，nvec 24 |
| QUDA | `mg_n6_post4/post12_{c64,c128}`、`mg_n6_pre1_post8_{c64,c128}`、`mg_l3_n6_post8_{c64,c128}` | 2026-12-15 补测的 MG 候选（`run_kunshan_quda_mg_l24.sh`） |

**精度口径（2026-12-14 更正）：**

- **QUDA**：c64 BiCG/MG 均匀单精度；c128 BiCG 默认均匀双精度；
  **c128 MG 是混合精度**（double 外层 + single MG，报告
  `parameter_contract.mixed_precision_mg=true`）；`bicg_c128_mixed`
  是显式混合精度 BiCGStab（`--sloppy-precision single`）。
- **PyQCU**：c64 全部均匀单精度；c128 BiCG 默认均匀双精度。
  **真正 c128 Clover BiCGStab 混合精度只有 standalone `applyCloverBistabCgQcu` G40 一条路径**
  （`PYQCU_CLOVER_BISTABCG_MIXED=1`，c64 Krylov + c128 reliable update，
  见 `lattice_clover_bistabcg.h` 与 `skills/pyqcu-cuda/SKILL.md`）；
  Kunshan 实测时 CUDA 原生门槛是单 rank（`_mixed_should_run` 当时要求
  `single_rank()` 且 `world_size==1`）；**2026-12-16 已实现多 rank**（MPI
  allreduce/setup 共识/分布式 c128 收尾）并在 AC9R 4-rank L8×16 c128 验证
  PASS（full 25 it/1.979e-9 vs mixed 32 c64 it/1.588e-9，解差 6.795e-9，
  作业 75876799，`logs/v202612160420.txt`）。Kunshan 工作簿/表仍只含 L24
  1-rank standalone 实测；其余 Kunshan 格点/多 rank 统一标记
  **实测缺口,待补齐**（不重测、不编造）。
  **严重测试bug 更正（I31）**：`applyCloverMultigridQcu` 的
  `run_mixed()`（2 层 Legacy-MG 混合层级，c128 fine + c64 coarse/fine64，
  BiCGStab 外层；历史误名配置 `bicg_c128_mixed_mg`，现名
  `mg_mixed_hierarchy`）**不是** Clover BiCGStab 求解器；此前把它当成
  “多 rank 混合精度 BiCGStab”并写进 28 表与 `bicg_c128` 比较是极端错误。
  MG 的 `Mixed-precision BiCGStab` 日志只表示 MG 外层使用 BiCGStab，不能
  作为混合精度 BiCGStab 数据。AC9R 上已实测的多 rank G40 混合 BiCGStab 早期为 **KUPL** 端
  （`logs/v202612090617.txt` 作业 `75320465`，8³×16 c128、
  grid [1,1,1,2]、反周期：full 0.514 s/60 it/9.788e-11 vs mixed
  0.405 s/60 it/9.151e-11；2 rank 与 1 rank 解逐位一致 ≤2.6e-16；仅正确性
  冒烟）；**2026-12-16 起 CUDA 端也已支持多 rank 并通过 4-rank L8 验证**
  （作业 75876799，`logs/v202612160420.txt`）；Kunshan 多 rank 仍属
  **实测缺口,待补齐**（不重测、不编造）。
  `two_stage_c128` 是 c64 阶段 + c128 抛光的另一条混合路线
  （`PYQCU_MG_COARSE_C64=1` 让 in-run 层级按 c64 构建并设置 stage
  层数；不需要 coarse cache）。**`mg_best_c128` 是 PyQCU 的单次求解
  混合 MG**（c64 粗层 + c64 fine 平滑 + c128 外层；`PYQCU_MG_COARSE_C64=1
  PYQCU_MG_FINE64=1`），是 QUDA 混合 MG（double 外层 + single MG）的
  同口径对照。旧 §6.2.1/§6.4 的 `mg_l2_post20_*` 是 grid2/E12/mu20 的
  非最佳配置，其 MG 数字不得当作 PyQCU 最佳 MG 结论；修正后的最佳 MG
  见 §6.6。

**PyQCU 自带 tune（2026-12-15 接入/使用）**：`mg_best_c64`/`mg_best_c128`
通过 `solve_case.py --tune-solver` 调用 `pyqcu.tools.tune`（worker
`--tune-solver`），在真实算符上测量候选
`fgmres-mu20`（生产默认）、`fgmres-mu35/24/16/10/8/6/0`、
`fgmres-mu6-pre4`、`fgmres-mu8-pre4`、`bicgstab`，胜者用于随后
warmup/repeat 正式计时并写入 `report["tuning"]`；tune key 含
lattice/grid/dtype/device/mass/csw/stout/phase/levels/two_stage/
dof/mg_grid/nv_iters/`PYQCU_MG_COARSE_C64`/`PYQCU_MG_FINE64`。
worker 同时记录每解外层迭代数 `iterations`（timed 中位）、
`iterations_per_solve`、`iterations_total`（FGMRES 的 `Total FGMRES
iters` 与 BiCGStab outer 的 `Total iterations` 都解析）。

### 4.3 计时口径

- **Solve median**：每个 steady 样本的 max-rank 墙钟，再取样本中位数；
  不含 gauge 读入、Clover 构建、MG setup。
- **Setup**：QUDA 读 `gauge_load_setup`；PyQCU 读 `in_run_setup`。
- **End-to-end**：编排器测得的子进程墙钟，含解释器启动、I/O、setup、
  warmup 与全部 steady 样本。
- 每次运行 `warmup=1, repeats=3`（L32 可 2）；最佳配置 ABBA 2 周期。
- QUDA tuning：契约要求 `QUDA_ENABLE_TUNING=0`（脚本强制覆盖环境默认值 1；
  报告的 `parameter_contract.quda_enable_tuning_environment` 为 0）；
  `QUDA_RESOURCE_PATH` 仍指向用户缓存但不做首轮调优。PyQCU 原生侧
  无等价外部 tuning 缓存。

### 4.4 PASS/FAIL 门

- QUDA：`status=PASS` 且 `steady.samples[-1].true_res_max ≤ 1.05×tol`。
- PyQCU：`status=PASS`、`converged=true` 且
  `final_true_residual ≤ 1.05×atol`；`residual_acceptance` 一并记录。
- standalone `benchmark_qcu_lime_mpi.py` 的独立残差门用 c64 放宽阈值
  `solver_acceptance(1e-6, c64)=2.44140625e-4`；本任务仍按严格门
  `≤1.05×tol` 判定，因此 standalone c64 真残差 6.575e-5 记为 **FAIL**，
  即使其 JSON 自报 PASS（见 §6.5）。
- `SKIP`/`MISSING`/`FAIL` 一律不进最佳配置；报告原因。
- 解向量级门（2026-12-15）：`compare_solutions.py` 对同 `(ranks,dtype)` 的通过
  配置对逐点计算 `relative_l2` / `relative_max_abs` / `norm_ratio` / `cosine`；
  主验收配对各侧最快通过档阈值 c64 `1e-4`、c128 `1e-6`，并与严格真残差门
  同时通过才计为验收通过；`solution_compare` 的 all-pair 结果同时保留为诊断。
  L24 1-rank 实测 raw 直接比对：c64 `2.601e-6`、c128 `2.688e-8`；历史
  `--spin-transform V` 诊断反而为 `0.712`/`1.414`（不得用于当前入口）。

### 4.5 [是否 stout-smear] × [点源, 面源, laplace-eigen 源] 实测矩阵

- **Gauge（2 档）**：
  - `raw`：原始 LIME（`stout.nstep=0`，无 smearing）；
  - `stout`：`refer/huzc/prestout_lime.py` 用 PyQCU QUDA 对齐
    `stout_smear(1, 0.125, dir_ignore=4, staple_convention="quda")`
    预 smearing 后的 LIME（同一文件喂两侧）；两侧传
    `--stout-already-applied`（QUDA `--stout-steps 1 ...`，PyQCU
    `--stout-nstep 1 ...`）只记录 provenance、不重复 smearing。
- **Source（3 档）**：
  - `point`：`[0,0,0,0]` 全 spin/color 规范点源（已有）；
  - `wall`：固定时间片 `t=0` 全空间、全 spin/color 填 1；
  - `laplace-eigen`：**refer/sush 式**——本征规范场为原始 LIME
    stout 10 步 ρ=0.12（dir_ignore=4, quda）；在 t=0 空间切片上取
    空间规范 link，求 3D 色空间协变 Laplacian 的最低 Ritz 向量
    （`laplacian_eigenpairs`，ncv=300，tol/atol 1e-6，seed 42，
    backend cuda）；源仅 `spin=0, t=0` 非零（与生产
    `laplace_e0_L32x64_c128.h5` 约定一致）。生成器
    `refer/huzc/make_laplace_eigen_source.py`，记录 λ、Ritz 残差、
    收敛状态、本征 gauge 单位性与 SHA256。
- **配置**：每格两侧各跑 c64/c128 的候选，编排器按严格门选最快
  PASS：PyQCU `bicg_c64,bicg_c128,mg_best_c64,mg_best_c128`（最佳 MG
  层级 + `pyqcu.tools.tune`）；QUDA `bicg_c64,bicg_c128,bicg_c128_mixed,
  mg_n6_post8_c64,mg_n6_post8_c128`。每档记录 solve median、每解迭代数
  （`iterations`/`iterations_per_solve`）、独立真残差、setup 与端到端。
- **输入准备与运行**：`run_kunshan_sources_stout_l24_l32.sh`（wall、
  stout LIME、laplace-eigen 源）与 `run_kunshan_matrix.sh l24|l32`。
  原始矩阵测量用 `--no-solution-output`（worker 端 `--skip-solution-output`）
  跳过 `solution.h5` 写出，独立真残差仍在（`solution_np` 保留在内存），避免
  L32/L48 大量 run 写满 50 GB 配额；解向量级验收（§6.7 / 2026-12-15）
  另用 `run_kunshan_solution_verify*.sh` 在独立输出目录启用 canonical 解输出，
  比较后立即删除大解文件。

## 5. 执行记录

| 作业 | 内容 | 结果 |
|---|---|---|
| `131294929` | 1 DCU 冒烟（首轮） | PyQCU torch/`--json`/pre-smear PASS；QUDA 因 PyQUDA venv 缺 h5py 未执行；PyQCU solve 因 3.8 注解缺陷未执行。已修复并重测。 |
| `131296482` | 1 DCU 冒烟（修复后，PyQCU） | PyQCU c64 BiCGStab / fine-only FGMRES **PASS**；2-level MG 与 c128 在 2 CPU 配额下 `SIGKILL`（rc=137，7.1 GB 主机内存不足），作业最终 `OUT_OF_ME+`；预 smearing PASS |
| `131297391` | QUDA-only 冒烟（首轮） | 取消；暴露两个基准契约问题：默认 torch 数组后端（本机为 cupy）与 `QUDA_ENABLE_TUNING=1` / `mixed_precision_mg` 硬门 |
| `131297851` | L24 4-rank sweep（2 CPU/task） | 取消（MG setup 内存风险），以 `131298006` 替代 |
| `131298248` | QUDA-only 冒烟（cupy + `.npy` + tuning=0） | 1-rank QUDA 基线 PASS（见 §6.1） |
| `131298006` | L24 4-rank sweep（旧 `mpirun` 包装器） | COMPLETED，但四 rank affinity 全 `[0]`（CPU 0 伪影），结果作废；以 `131304480` 替代 |
| `131301173` | L32 4-rank sweep（旧 `mpirun` 包装器） | CANCELLED（暴露同样的单 CPU 绑定问题；换 `srun` 包装器） |
| `131303448` | 4-rank 绑定探针（`srun_mpi_wrapper.sh`） | **PASS**：affinity `[[0],[8],[16],[24]]`、GPU `[0,1,2,3]`；4-rank c64 BiCGStab 0.2916 s |
| `131304480` | L24 4-rank 修正 sweep（`srun` 绑定） | COMPLETED；c64/c128 全档结果见 §6.2.1 |
| `131305986` | L32 4-rank sweep（`srun` 绑定） | COMPLETED；`[007]` c128 BiCG 因 `srun` 套接字超时未启动（非求解失败）；其余 7 档 PASS |
| `131306996` | L24 4-rank 混合探针（c64 cache + two-stage + 纯 c128 MG） | COMPLETED：冷 `build_full_mg_cache.py` 在 16 GiB OOM；two-stage 未获 cache；纯 c128 MG PASS 0.8522 s（omp 默认 8；`in_run_setup` 41.49 s） |
| `131307986` | L24 1-rank `mixed_bicg`（solve_case 入口） | COMPLETED：QCU full 0.7155 s；QCU `bicg_c128_mixed`（MG entry）0.7155 s = no-op；QUDA full 1.1131 s；QUDA 混合 0.2821 s |
| `131309435` | L24 1-rank standalone `applyCloverBistabCgQcu` | COMPLETED：PyQCU full 0.8854 s / 34 it / 1.847e-9；**G40 混合 0.3867 s / 32 c64 it + 0 polish / 5 updates / 5.359e-9 PASS**（2.29×） |
| `131309968` | L24 4-rank extra + L32 c128 重跑 | COMPLETED：standalone c64 0.1202 s 但严格门 FAIL（6.575e-5）；standalone c128 0.2302 s PASS；two-stage in-run 0.2636 s + stage 0.4425 s PASS；c128 MG 0.8554 s PASS；L32 c128 PyQCU 0.4512 s / QUDA 0.7357 s |
| `131314131` | L24 best-MG（手选 mu 扫，无 tune） | CANCELLED（开发者指出 PyQCU 自带 tune；排队中取消，换 `131314379`） |
| `131314379` | L24 4-rank 最佳 MG（E20/grid4/nv3 + `--tune-solver`） | CANCELLED（与矩阵 raw_point 格重复；合并进 `131323559`，避免重复排队） |
| `131323559` | L24 4-rank `[stout]×[point,wall,laplace]` 6 格矩阵 + best-MG tune | **FAILED（00:00:02）**：bash 4.2 下 `set -u` + 空数组 `"${stout_flag[@]}"` 报 unbound variable（首个 raw_point 格即退出）；已改用 `${arr[@]+"${arr[@]}"}` 修复并重提 `131324513` |
| `131324513` | L24 4-rank 6 格矩阵（修复后） | **FAILED（00:35:14）**：完成 `raw_point`/`raw_wall`/`raw_laplace`/`stout_point` 四格全 32 档（全 PASS，§6.6）与 `stout_wall` 前 6 档；随后 `/public` 50 GB 配额被 L48 core dump 写满（ENOSPC）中断；剩余 `stout_wall[007-008]` 与 `stout_laplace` 由 `131333164` resume |
| `131325785` | L32 4-rank 最佳 MG（E20/grid4/nv3 + `--tune-solver` + fine64） | **COMPLETED（00:04:44，1 节点 4 DCU/16 核）**：c64 **0.2458 s / 20 it / 2.410e-7**（tune `bicgstab`）；c128 **0.8131 s / 24 fine it / 2.720e-9**（tune `bicgstab`；`in_run_setup` 43.11 s）；见 §6.6 |
| `131329790` | L32 4-rank 矩阵 raw 3 格（`CELLS=raw:point raw:wall raw:laplace`） | **FAILED（00:20:10）**：完成 `raw_point`/`raw_wall` 两格全 16 档（§6.6）与 `raw_laplace` 的 `[001]`–`[003]`；同样因 ENOSPC 中断；`raw_laplace[004-008]` 与 3 个 stout 格由 `131333742` resume |
| `131330190` | L48 2 节点/8 task 最佳配置（`run_kunshan_best_mg_l48.sh`，grid [1,1,1,8]） | **FAILED（00:13:10）**：PyQCU `bicg_c64` 0.4812 s / 20 it / 1.849e-7 PASS、`bicg_c128` 1.0128 s / 26 it / 1.168e-9 PASS；`best_mg_c64` 因 in-run MG `fine_odd_t=6 % mg_grid_t=4` 越界 `KERNEL VMFault`（产生 8×~2.7 GB core），`best_mg_c128` 同因 exit 1；5 档 QUDA 均 exit 1（stdout 未落盘，原因待查）；见 §6.6 |
| `131333164` | L24 矩阵 resume（`CELLS="stout:wall stout:laplace"`，`--resume`） | **COMPLETED（00:18:16）**：`stout_wall` 补完 007/008（008 QUDA MG 因旧 QUDA 身份字段重跑），`stout_laplace` 全 8 档完成；L24 6 格矩阵全部完成（§6.6） |
| `131333166` | L32 矩阵 resume（`CELLS="raw:laplace stout:point stout:wall stout:laplace"`，`--resume`） | FAILED（00:00:02，ExitCode 0:53，无输出文件，未启动即失败；原因未验证，重提为 `131333742`） |
| `131333742` | L32 矩阵 resume（同 `131333166`，已修 QUDA resume 身份字段） | **CANCELLED（18:50）**：raw_laplace `[005]` 在 `build_coarse_assets` 调 `applyMultigridLocalOrthogonalizeQcu` 报 status 1 后挂起（stderr 诊断已加；`[002]` QUDA 因 job 启动早于身份补丁重跑）；重提 `131336077` |
| `131336077` | L32 矩阵 resume（重提，`CELLS="raw:laplace stout:point stout:wall stout:laplace"`） | **COMPLETED（01:08:07，1 节点 4 DCU/16 核）**：raw_laplace 与 3 个 stout 格全部完成（§6.6） |
| `131333169` | L48 grid [2,1,1,4] 首轮（`run_kunshan_best_mg_l48_grid214.sh`） | **CANCELLED**（10:54，cwd core 清理后人工取消）：`bicg_c64` 0.4050 s / 20 it PASS、`bicg_c128` 0.8394 s / 26 it PASS；`best_mg_c64` 因 LIME gauge `comm.gather` 超过 2^31 B 报 `MPI_ERR_ARG` 并挂起（已修 `_lime_gauge_patch`） |
| `131334604` | L48 grid [2,1,1,4] 重跑（同脚本，LIME 直接 patch 修复后） | **COMPLETED**：PyQCU BiCG c64 0.4147 s、c128 0.8720 s PASS；`best_mg_c64/c128` Clover 重复分配 OOM（已修）；QUDA 5 档全 PASS（bicg c64 0.3601、mg c64 0.6485、mg c128 0.8190、bicg c128 2.1424、mixed c128 0.5969 s） |
| `131336625` | L24 ABBA 最佳对（`BENCH_RANKS=4 PHASE=abba24_both`） | **COMPLETED**（约 9 min）：c64 ABBA qcu 0.1153–0.1156 s、quda 0.0726–0.0728 s（1.59×）；c128 qcu 0.2086–0.2097 s、quda mixed 0.1084–0.1086 s（首个 0.1366 离群，中位 1.92×） |
| `131336732` | L48 `ONLY_PYCU_MG=1`（PyQCU best_mg_c64/c128，clover 复用修复后） | FAILED（step 0 ~2:35）：进展到粗 stencil 构建后 `multigrid.cu:3398` OOM（旧 null buffer 未释放）；已修并重提 `131337356` |
| `131337356` | L48 `ONLY_PYCU_MG=1` 重跑（null buffer release 修复后） | FAILED：`_build_cuda_null_vectors` 的 `make_clover_all` HSA `Illegal_instruction`（gauge H2D 未同步；已修） |
| `131339617` | L48 `ONLY_PYCU_MG=1` 重跑（H2D sync 修复后） | FAILED：进入 null LOOP 后 `multigrid.cu:3398` OOM（`--build-batch-size 32` 致 `src_batch/schur_batch` ~21 GiB；已改 4） |
| `131340371` | L48 `ONLY_PYCU_MG=1` 重跑（batch 4 + RLIMIT_CORE=0） | COMPLETED（00:09:06）：`best_mg_c64` **PASS 0.7019 s / 20 it / 1.883e-7**；`best_mg_c128` OOM（batch 4 余量不足，已改 batch 2） |
| `131341528` | L48 `SKIP_MG_C64=1 ONLY_PYCU_MG=1`（仅 c128，batch 2） | FAILED：setup 成功、solve/tune 阶段 `lattice_clover_multigrid.h:7137` OOM（fine64 mirror + FGMRES 22 向量 ~16.5GB）；改 `USE_FINE64=0` 重提 `131342259` |
| `131342259` | L48 仅 c128 MG（`SKIP_MG_C64=1 ONLY_PYCU_MG=1 USE_FINE64=0`，batch 2） | **COMPLETED**：PASS 1.2977 s / 24 it（`bicgstab` tune 1.314）/ 真残差 4.421e-9 / setup 160.05 s（无 fine64） |
| `131336077` | L32 矩阵 resume（raw_laplace + stout 三格） | **COMPLETED**：L32 6 格矩阵全部完成（§6.6） |
| `131342714` | L32 ABBA 最佳对（`BENCH_RANKS=4 PHASE=abba32_both`，qcu bicg_c64/c128 vs quda bicg_c64/bicg_c128_mixed） | **COMPLETED（00:11:54）**：c64 qcu 0.2129–0.2132 vs quda 0.1369–0.1539（中位 1.54×）；c128 qcu 0.4463–0.4491 vs quda mixed 0.2058–0.2336（中位 2.08×） |
| `131343043` | 2-rank 最佳配置（`run_kunshan_2rank.sh`，L24/L32，2 DCU） | **COMPLETED（00:06:44）**：L24 c64 0.1594 vs 0.1193（1.34×）、c128 0.3108 vs 0.1820（1.71×）；L32 c64 0.3134 vs 0.2551（1.23×）、c128 0.7166 vs 0.3691（1.94×） |
| `131314731` | L48 point source（HDF5 + npy） | COMPLETED（00:00:25，4 CPU）：h5 2,038,433,792 B sha `f0aebb59…`、npy 2,038,431,872 B sha `8ef6efd3…` |
| `131316072` | L24/L32 wall、stout 1×0.125 LIME、laplace-eigen 源 | FAILED（00:10:00，4 CPU）：wall 与 stout 1×0.125 成功；eigen 因 10 步 stout 单位性 5.99e-10/4.61e-10 超过脚本 1e-10 阈值被拒 |
| `131321131` | L24/L32 laplace-eigen 源（阈值改 1e-7） | COMPLETED（00:06:22，4 CPU）：L24 λ=0.07657117 / Ritz 9.96e-7 / converged；L32 λ=0.07155152 / Ritz 1.61e-4 / partial（参考 λ=0.071553985、Ritz 8.45e-4） |
| `131323324` | 1-DCU tune/迭代/stout-already-applied 冒烟（8³×16 子体积） | COMPLETED（00:03:03，4 CPU）：**tune/迭代/stout 路径全部 PASS**；c64 tune 选 `bicgstab`（0.0187 s，14 it，1 it/解，真残差 2.376e-7，stout nstep 0）；c128 + `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1` + `--stout-already-applied` 选 `fgmres-mu24`（0.1196 s，8 it，真残差 5.458e-11，stout nstep=1 already_applied=true，affinity [8,9,10,11]）；报告含 `tuning` 11 候选与 `iterations_per_solve` |

**资源记录（`sacct`，2026-12-14）：**

| 作业 | 资源 | Elapsed | 状态 |
|---|---|---|---|
| `131294929` | 1 DCU / 4 CPU | 00:02:56 | COMPLETED |
| `131296482` | 1 DCU / 2 CPU | 00:09:06 | OUT_OF_ME+（c128/MG 主机内存） |
| `131297391` | 1 DCU / 2 CPU | 00:02:15 | CANCELLED（修正后重跑） |
| `131298248` | 1 DCU / 2 CPU | 00:03:33 | COMPLETED（QUDA 1-rank 冒烟） |
| `131298006` | 4 DCU / 4 task × 4 CPU（16 核） | 00:21:02 | COMPLETED（旧绑定，结果作废） |
| `131301173` | 4 DCU / 4 task × 4 CPU（16 核） | 00:13:09 | CANCELLED（旧绑定） |
| `131303448` | 4 DCU / 4 task × 4 CPU（16 核） | 00:01:48 | COMPLETED（绑定探针） |
| `131304480` | 4 DCU / 4 task × 4 CPU（16 核） | 00:12:19 | COMPLETED（L24 修正 sweep） |
| `131305986` | 4 DCU / 4 task × 4 CPU（16 核） | 00:10:45 | COMPLETED（L32 sweep） |
| `131306996` | 4 DCU / 4 task × 4 CPU（16 核） | 00:03:38 | COMPLETED（混合探针；冷 cache OOM） |
| `131307986` | 1 DCU / 1 task × 4 CPU（4 核） | 00:06:18 | COMPLETED（1-rank mixed_bicg；MG entry no-op） |
| `131309435` | 1 DCU / 1 task × 4 CPU（4 核） | 00:03:41 | COMPLETED（1-rank standalone G40 混合） |
| `131309968` | 4 DCU / 4 task × 4 CPU（16 核） | 00:06:30 | COMPLETED（4-rank standalone/two-stage/c128 MG/L32 c128） |
| `131314731` | 1 DCU / 1 task × 4 CPU（4 核） | 00:00:25 | COMPLETED（L48 point source） |
| `131316072` | 1 DCU / 1 task × 4 CPU（4 核） | 00:10:00 | FAILED（wall/stout 成功；eigen 被单位性阈值拒绝） |
| `131321131` | 1 DCU / 1 task × 4 CPU（4 核） | 00:06:22 | COMPLETED（L24/L32 laplace-eigen 源） |
| `131323324` | 1 DCU / 1 task × 4 CPU（4 核） | 00:03:03 | COMPLETED（tune/迭代/stout 冒烟 PASS） |
| `131323559` | 4 DCU / 4 task × 4 CPU（16 核） | 00:00:02 | FAILED（bash 4.2 空数组） |
| `131324513` | 4 DCU / 4 task × 4 CPU（16 核） | 00:35:14 | FAILED（L24 矩阵；4 格完成 + stout_wall 前 6 档；ENOSPC） |
| `131325785` | 4 DCU / 4 task × 4 CPU（16 核） | 00:04:44 | COMPLETED（L32 最佳 MG） |
| `131329790` | 4 DCU / 4 task × 4 CPU（16 核） | 00:20:10 | FAILED（L32 矩阵；2 格完成 + raw_laplace 3 档；ENOSPC） |
| `131330190` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:13:10 | FAILED（L48 grid [1,1,1,8]；BiCG c64/c128 PASS；MG VMFault；QUDA 5 档 exit 1） |
| `131333164` | 4 DCU / 4 task × 4 CPU（16 核） | 00:18:16 | COMPLETED（L24 矩阵 resume；6 格完成） |
| `131333166` | 4 DCU / 4 task × 4 CPU（16 核） | 00:00:02 | FAILED（ExitCode 0:53，未启动；重提 `131333742`） |
| `131333742` | 4 DCU / 4 task × 4 CPU（16 核） | 00:18:50 | CANCELLED（raw_laplace [005] orthogonalize status 1 挂起） |
| `131336077` | 4 DCU / 4 task × 4 CPU（16 核） | 01:08:07 | COMPLETED（L32 矩阵 6 格完成；工作簿 `23_JobLedger`） |
| `131333169` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:10:54 | CANCELLED（LIME gauge gather MPI_ERR_ARG 挂起；已修） |
| `131334604` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:18:23 | COMPLETED（L48 grid214；QUDA 5 档 PASS；PyQCU MG Clover OOM） |
| `131336625` | 4 DCU / 4 task × 4 CPU（16 核） | 00:08:59 | COMPLETED（L24 ABBA） |
| `131336732` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:04:55 | CANCELLED（sacct；阶段 FAILED：multigrid.cu:3398 OOM，旧 null buffer 未释放） |
| `131337356` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:04:45 | COMPLETED（sacct；阶段 FAILED：gauge H2D 竞态 Illegal_instruction；已修） |
| `131339617` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:06:27 | CANCELLED（sacct；阶段 FAILED：batch 32 OOM；已改 batch 4） |
| `131340371` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:09:06 | COMPLETED（c64 MG PASS；c128 OOM batch4） |
| `131341528` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:05:00 | COMPLETED（sacct；阶段 FAILED：fine64 + FGMRES solve OOM） |
| `131342259` | 8 DCU / 8 task × 4 CPU（32 核）/ 2 节点 | 00:06:02 | COMPLETED（L48 c128 MG 无 fine64 PASS） |
| `131342714` | 4 DCU / 4 task × 4 CPU（16 核） | 00:11:54 | COMPLETED（L32 ABBA） |
| `131343043` | 2 DCU / 2 task × 4 CPU（8 核） | 00:06:44 | COMPLETED（L24/L32 2-rank） |

> 完整 71 行 `sacct` 实测台账（含早期 PyQUDA 预研作业 `131284860`–`131288067`、
> 取消/失败/OOM 重试与逐作业目的）见工作簿 `23_JobLedger`；`sacct_state`
> 与阶段结果可能不同（脚本捕获失败后以 0 退出时显示 COMPLETED），
> 以 `outcome`、报告与上表阶段结果为准。

## 6. 实测结果

> 待第二次冒烟与生产 sweep/ABBA 完成后填入。表格必须带作业号、rank、
> 配置名、迭代数、真残差、setup/solve/end-to-end、样本数；不得只写加速比。

### 6.1 冒烟

作业 `131296482`（1 DCU，L24×64 真实 LIME，点源 `[0,0,0,0]`，t=−1，
无 smearing，PyQCU DCU 后端，1 rank，`warmup=0/repeat=1`）：

| 配置 | solve | 迭代 | 独立真残差 | 状态 |
|---|---:|---:|---:|---|
| c64 BiCGStab（lv1） | 0.346947 s | 20（原生 BiCGStab，每解） | 2.0456e-07 | PASS |
| c64 fine-only FGMRES + MR post20 | 0.442652 s | 2（FGMRES，每解） | 3.92297e-07 | PASS |

- 同一步的 `residual_seconds`（独立 NumPy 分布式重构）约 8.1 s，
  不计入 solve；`solution_io`（gather 写 84,941,152 B）约 0.27 s。
- 预 smearing（作业 `131294929`）：`stout_smear(1, 0.125, dir_ignore=4)`
  写回 L24 LIME，单位性、SciDAC 校验和与读回逐位一致均 PASS。
- QUDA 侧首轮（`131294929`/`131296482`）先因 PyQUDA venv 缺 h5py、
  再因默认 torch 数组后端失败；已改为 `.npy` 源 + `PYQCU_QUDA_ARRAY_BACKEND=cupy`，
  重跑作业 `131298248`。

**QUDA 1-rank 实测（作业 `131298248`，同一 LIME/点源，t=−1，
`QUDA_ENABLE_TUNING=0`，cupy 后端；从 `report.json` 的 `phases.*` 重解析）：**

| 配置 | solve median | 迭代 | 独立真残差 | setup | 状态 |
|---|---:|---:|---:|---:|---|
| c64 BiCGStab | 0.184175 s | 17 | 8.206e-07 | 1.868 s | PASS |
| c128 BiCGStab | 1.113742 s | 23 | 7.970e-09 | 0.335 s | PASS |
| c64 MG n6 post8 | 0.359178 s | 4 | 1.391e-07 | 4.156 s | PASS |
| c64 MG n6 post16 | 0.554720 s | 3 | 9.064e-08 | 3.792 s | PASS |
| c128 MG n6 post8（混合精度） | 0.460601 s | 5 | 3.227e-09 | 3.958 s | PASS |

- nvec24 的 1-rank 冒烟失败（16 GB 卡放不下 9.5 GB 分配）；**4-rank
  修正 sweep 的 n24 两档均 PASS**：c64 n24 0.2862 s（3×4，2.501e-07）、
  c128 n24 0.3837 s（4×4，1.795e-09），均慢于 n6（见 §6.2.1）。
- QUDA c128 MG 的混合精度路径（double 外层 + single MG）在本机
  **实测可用**（not just “字符串检查”）。

> ⚠️ **2026-12-14 22:36 更正（本节旧表作废）**：作业 `131298006` 的
> 4-rank PyQCU 数字来自 **CPU 0 绑定伪影**——batch 脚本内 `mpirun` 继承了
> 单 CPU cpuset，四个 rank 的 `affinity_cpus` 全是 `[0]`。探针
> `131303448` 用 `srun --ntasks=4 --cpu-bind=cores` 后得到
> **affinity `[[0],[8],[16],[24]]`、c64 BiCGStab 0.2916→满载后 0.1266 s**，
> 与 AC9R 的 ~0.3 s 一致。**下方旧表及其“慢 28×”结论整段作废**；
> 修正后的最佳配置见 §6.2.1。

**L24 4-rank 首档（作业 `131298006`，t-only `[1,1,1,4]`，4 DCU；旧表，已作废）：**

| 侧/配置 | solve median | 迭代 | 真残差 | setup | 端到端 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| PyQCU c64 BiCGStab | **9.776 s**（1 rank 0.347 s） | 原生 BiCGStab（未导出） | 2.098e-07 | 见 `in_run_setup` | 153.36 s | PASS |
| PyQCU c64 fine-only FGMRES+MR | **12.95 s** | 外层 FGMRES（待从报告提取） | 3.307e-07 | 见 `in_run_setup` | 144.45 s | PASS |
| QUDA c64 BiCGStab | **0.076705 s** | 17×4 | 5.569e-07 | 2.479 s | 29.38 s | PASS |
| QUDA c128 BiCGStab | **0.399417 s** | 23×4 | 7.970e-09 | 1.556 s | 21.97 s | PASS |
| PyQCU c64 2-level MG | **19.50 s** | 28 次 FGMRES | 1.776e-07 | in-run setup ≈62 s（null 43.1 + lonv 交换 9.8 + clover patch 5.5 + …） | 303.61 s | PASS |
| QUDA c64 MG n6 post8 | **0.199794 s** | 4×4 | 1.432e-07 | 2.885 s | 27.33 s | PASS |
| QUDA c64 MG n24 post8 | 0.285907 s | 3×4 | 2.501e-07 | 10.50 s | 40.80 s | PASS（1-rank n24 OOM，4-rank 可跑但更慢） |
| QUDA c64 MG n6 post16 | 0.226129 s | 3×4 | 9.064e-08 | 3.866 s | 31.54 s | PASS |
| QUDA c128 MG n6 post8（混合） | **0.228870 s** | 5×4 | 3.227e-09 | 2.162 s | 18.92 s | PASS |
| QUDA c128 MG n24 post8 | 0.381412 s | 4×4 | 1.795e-09 | 9.053 s | 27.09 s | PASS（n24 更慢） |

**L24 4-rank 最佳配置（按 solve median，PASS 档）：**

| dtype | 侧 | 最佳配置 | solve median | 真残差 |
|---|---|---|---:|---:|
| c64 | PyQCU | `bicg_c64` | **9.776 s** | 2.098e-07 |
| c64 | QUDA | `bicg_c64` | **0.076705 s** | 5.569e-07 |
| c128 | PyQCU | `bicg_c128` | **12.139 s** | 3.272e-09 |
| c128 | QUDA | `mg_n6_post8_c128` | **0.228870 s** | 3.227e-09 |

- c64 最佳对最佳：QUDA 快 **127.4×**；c128：QUDA 快 **53.0×**。
- c64 的 PyQCU 2-level MG（19.50 s）和 FGMRES（12.95 s）都不如
  BiCGStab；QUDA 的 c64 MG（0.1998-0.2859 s）也不如 BiCGStab
  （0.0767 s）。
- c128 的 QUDA 最佳是 **混合精度 MG n6**（0.2289 s），优于
  c128 BiCGStab（0.3994 s）；n24 更慢（0.3814 s）。

### 6.2.1 L24×64 修正后的 4-rank 最佳配置（作业 `131304480`）

**统一绑定**：`srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=4
--cpu-bind=cores`）替换 batch 内 `mpirun`；探针 `131303448` 已证
affinity `[[0],[8],[16],[24]]`、GPU `[0,1,2,3]`。

| dtype | 侧 | 配置 | solve median | 迭代 | 真残差 | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---|
| c64 | PyQCU | `bicg_c64` | **0.1266 s** | 20 | 2.098e-07 | 96.39 s | PASS |
| c64 | PyQCU | `fgmres_l1_post20_c64` | 0.3262 s | 7 | 3.307e-07 | 82.19 s | PASS |
| c64 | PyQCU | `mg_l2_post20_c64` | 0.4907 s | 7 | 1.776e-07 | 83.94 s | PASS |
| c64 | QUDA | `bicg_c64` | **0.0749 s** | 17（每 rank） | 5.569e-07 | 47.07 s | PASS |
| c64 | QUDA | `mg_n6_post8_c64` | 0.1501 s | 4（每 rank） | 1.432e-07 | 40.86 s | PASS |
| c64 | QUDA | `mg_n24_post8_c64` | 0.2862 s | 3（每 rank） | 2.501e-07 | 51.74 s | PASS |
| c64 | QUDA | `mg_n6_post16_c64` | 0.2245 s | 3（每 rank） | 9.064e-08 | 42.57 s | PASS |
| c128 | PyQCU | `bicg_c128` | **0.2204 s** | 25 | 3.272e-09 | 64.95 s | PASS |
| c128 | PyQCU | `two_stage_c128` | — | — | — | 112.99 s | **FAIL（旧配置）**：`_MG_NUM_LEVEL_=0`；原因是未设 `PYQCU_MG_COARSE_C64=1`，in-run 层级按 c128 构建导致 stage 层数未设置，不是缺 cache；修正见 §6.5 |
| c128 | QUDA | `mg_n6_post8_c128` | **0.1886 s** | 5（每 rank） | 3.227e-09 | 28.02 s | PASS |
| c128 | QUDA | `mg_n24_post8_c128` | 0.3837 s | 4（每 rank） | 1.795e-09 | 32.53 s | PASS |

> **迭代口径（2026-12-15 更正）**：PyQCU 的「迭代」是**每解外层迭代数**
> （worker 新增 `report["iterations"]`，从 native 日志的
> `Total FGMRES iters: N` / `Total iterations: N` 按解解析；每解列表在
> `iterations_per_solve`）。旧表的「28 次 / 21 次 FGMRES」是
> warmup+repeat 的累计和（`fgmres_iterations_total`），实际每解为
> **7**，已更正。QUDA 为每 rank 每解迭代数（`iterations_by_rank`）。
> 原生 BiCGStab 的每解迭代数由 `Total iterations: N` 解析（L24 c64 20、
> c128 25；L32 c64 20、c128 26）。

**修正后的最佳对最佳：**

| dtype | 侧 | 最佳配置 | solve median | 比值 |
|---|---|---|---:|---:|
| c64 | PyQCU | `bicg_c64` | **0.1266 s** | 1.00× |
| c64 | QUDA | `bicg_c64` | **0.0749 s** | **1.69×（QUDA 快）** |
| c128 | PyQCU | `bicg_c128` | **0.2204 s** | 1.00× |
| c128 | QUDA | `mg_n6_post8_c128` | **0.1886 s** | **1.17×（QUDA 快）** |

> 此表是**旧候选集**（PyQCU grid2/E12/mu20 MG，非最佳）的最佳；PyQCU
> 最佳 MG（E20、grid4、nv3、fine64、`--tune-solver`）与 QUDA 补充候选
> （c128 mixed BiCGStab、MG post4/12/pre1/levels3）的补测见 §6.6，
> **最终最佳配置以 §6.6 为准**。

- 与 AC9R 的 PyQCU 4-rank ~0.3 s 一致；**不是**旧表的 9.8-19.5 s。
- 表中 PyQCU `bicg_c64`/`bicg_c128` 是 `solve_case.py --levels 1
  --outer bicgstab`（内部走 `applyCloverMultigridQcu` 的 fine-only
  outer）；standalone `applyCloverBistabCgQcu` 的 4-rank 补测（作业
  `131309968`）为 c128 0.2302 s（严格门 PASS，慢于 0.2204 s）、c64
  0.1202 s 但严格门 FAIL（真残差 6.575e-5），见 §6.5。
- 1-rank 对照：PyQCU c64 BiCGStab 0.346947 s vs QUDA 0.184175 s
  （1.88×）；PyQCU c128 1-rank（4 CPU）`solve_case` full 0.7155 s /
  25 it vs QUDA full 1.1131 s / 23 it；standalone G40 混合
  0.3867 s vs QUDA 混合 0.2821 s（见 §6.5）。2 CPU/7.1 GB 下 1-rank
  c128/MG 会 OOM（作业 `131296482`），4 CPU/14.3 GB 可跑。
- PyQCU 的 4-rank 甚至快于其 1-rank（0.1266 vs 0.347），说明
  `srun` 绑定 + 4 DCU 的强扩展是正向的；旧表的“MPI 慢 28×”是
  CPU 0 绑定伪影。
- QUDA c64 MG 的三档（n6 post8/post16、n24）都慢于 BiCGStab；
  c128 的混合 MG n6 是最佳 c128 档（0.1886 s）。

### 6.2 L24×64 候选 sweep

旧作业 `131298006` 的候选 sweep 表已在上节标注作废（CPU 0 绑定伪影）。
修正后的 4-rank 候选 sweep 见 §6.2.1（作业 `131304480`）；逐档原始报告在
`data/tmp/kunshan-bench/L24/r4/sweep/summary.json` 与各
`report.json`/`stdout.txt`。

### 6.3 L24×64 最佳配置 ABBA

**未执行**（4-DCU 队列时间用于 L32；L24 sweep 每档已有 3 个 steady
样本 + 独立真残差，足以确定最佳与量级）。`abba24_both` 阶段已实现并
用同一 4-DCU 模板验证过参数路径；如需要 12 样本/侧的 ABBA，可直接：

```bash
BENCH_RANKS=4 PHASE=abba24_both \
QCU_BEST_C64=bicg_c64 QUDA_BEST_C64=bicg_c64 \
QCU_BEST_C128=bicg_c128 QUDA_BEST_C128=mg_n6_post8_c128 \
sbatch --gres=dcu:4 --ntasks=4 --cpus-per-task=4 --time=02:00:00 \
  refer/huzc/run_kunshan_bench.sh
```

### 6.4 L32×64 / L48×96

- **L32×64**：作业 `131305986`（4 DCU / 4 task × 4 CPU，16 核，
  `--time=02:00:00`，`srun_mpi_wrapper.sh` 绑定，`--qcu-gauge-direct
  --qcu-source-direct`，raw LIME、点源 `[0,0,0,0]`、t=−1、mass −0.277、
  csw 1.160920226）已完成，7/8 PASS。**旧作业 `131301173` 的
  10.09 s / 0.1947 s 等数字来自单 CPU 绑定（已取消并作废），不在下表。**

  | dtype | 侧 | 配置 | solve median | 迭代 | 真残差 | setup | 端到端 | 状态 |
  |---|---|---|---:|---:|---:|---:|---:|---|
  | c64 | PyQCU | `bicg_c64` | **0.2249 s** | 20 | 2.702e-07 | — | 91.73 s | PASS |
  | c64 | PyQCU | `fgmres_l1_post20_c64` | 0.6528 s | 7 | 2.911e-07 | — | 81.89 s | PASS |
  | c64 | PyQCU | `mg_l2_post20_c64` | 1.0384 s | 7 | 1.837e-07 | 89.51 s | 174.54 s | PASS |
  | c64 | QUDA | `bicg_c64` | **0.1398 s** | 17（每 rank） | 6.826e-07 | 3.382 s | 37.39 s | PASS |
  | c64 | QUDA | `mg_n6_post8_c64` | 0.2946 s | 4（每 rank） | 1.566e-07 | 5.002 s | 39.46 s | PASS |
  | c128 | QUDA | `mg_n6_post8_c128`（混合） | **0.3413 s** | 5（每 rank） | 3.850e-09 | 5.532 s | 58.29 s | PASS |
  | c128 | QUDA | `bicg_c128` | 0.6663 s / 0.7357 s（重跑） | 22（每 rank） | 8.262e-09 | 1.997 s | 68.56 s / 59.70 s | PASS |
  | c128 | PyQCU | `bicg_c128` | 0.4512 s | 26 | 2.591e-09 | — | 61.74 s | PASS（重跑作业 `131309968` 的 `l32_c128` 段；原 `[007]` 是 `srun` 超时未启动） |

  **L32 观察：**

  - c64 最佳对最佳：PyQCU `bicg_c64` 0.2249 s vs QUDA `bicg_c64`
    0.1398 s → **QUDA 1.61×**（L24 为 1.69×，比例稳定）。
  - c64 MG：PyQCU 2-level MG 1.0384 s（setup 89.51 s，其中 33-tensor
    stencil 66.63 s）vs QUDA n6 0.2946 s（setup 5.00 s）→ **QUDA 3.52×**；
    两侧 c64 MG 都慢于各自的 BiCGStab（PyQCU 4.6×，QUDA 2.1×）。
  - c128：QUDA 混合 MG 0.3413 s 比其均匀 double BiCG 0.6663 s 快 1.95×；
    PyQCU 均匀 c128 BiCG **0.4512 s**（真残差 2.591e-9），比 QUDA 均匀
    double BiCG 快 **1.48×**（重跑作业 `131309968` 的 QUDA 样本为
    0.7357 s，单一 scheme 内样本波动约 10%，相对 0.6663-0.7357 为
    1.48-1.63×），但比 QUDA 混合 MG 慢 **1.32×**（最佳对最佳：
    QUDA 混合 MG vs PyQCU 均匀 c128 BiCG，不是双方混合精度）。
    PyQCU L32 的 standalone/两段式混合未测（Kunshan 实测时 G40 仅单 rank；
    2026-12-16 AC9R 已实现并验证 CUDA 多 rank G40，见
    `logs/v202612160420.txt`；两段式只在 L24 测）。
- **L48×96**：已执行部分（§6.6：作业 `131330190` grid [1,1,1,8] 的
  PyQCU BiCGStab c64/c128 PASS；MG 暴露 in-run MG 几何约束并已加
  fail-closed 校验；grid [2,1,1,4] 重跑 `131333169` 进行中）。

### 6.5 混合精度对照

**入口更正（2026-12-14）**：PyQCU 的 c128 BiCGStab G40 混合精度在
`applyCloverBistabCgQcu`（standalone `pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py`）
里；`solve_case.py --levels 1 --outer bicgstab` 走的是
`applyCloverMultigridQcu` 的 `run_bicgstab_l`，**不读取**
`PYQCU_CLOVER_BISTABCG_MIXED`（作业 `131307986` 的
`solve_case` 混合配置结果与 full 逐位相同：0.7155 s，证明这是 no-op）。
下面的 G40 数据来自 `run_qcu_bistabcg_mixed.sh`（作业 `131309435`，
L24 1-rank，`applyCloverBistabCgQcu`，真残差独立重构）。

**L24 1-rank c128 BiCGStab（同 LIME、同点源、t=−1、atol 1e-8，3 steady）：**

| 侧 | 配置 | solve median | 迭代 | 独立真残差 | 状态 |
|---|---|---:|---:|---:|---|
| PyQCU | `standalone_bicg_c128`（均匀 c128） | 0.8854 s | 34 | 1.847e-09 | PASS |
| PyQCU | `bicg_c128_mixed`（`PYQCU_CLOVER_BISTABCG_MIXED=1`） | **0.3867 s** | 32（c64 32 + c128 polish 0，5 次 reliable update） | 5.359e-09 | PASS |
| QUDA | `bicg_c128`（均匀 double） | 1.1131 s | 23 | 7.970e-09 | PASS |
| QUDA | `bicg_c128_mixed`（`--sloppy-precision single`） | **0.2821 s** | 23 | 7.970e-09 | PASS |

- 混合对混合（1-rank 最佳）：QUDA 0.2821 s vs PyQCU 0.3867 s →
  **QUDA 1.37×**。
- 混合相对各自 full：PyQCU **2.29×**，QUDA **3.95×**。两侧混合都 PASS
  且真残差 ≤1e-8；PyQCU 的 `mixed c64_iters=32 c128_polish=0
  reliable_updates=5 converged=1 broken=0` 来自 C++ verbose 行。
- PyQCU `solve_case` MG-entry 的 `--levels 1 --outer bicgstab` full
  c128 是 0.7155 s / 25 次（与 standalone 的 34 次是不同外层实现），
  所以“PyQCU 最佳 1-rank c128”仍是 standalone 混合的 0.3867 s。
- **4-rank**：Kunshan 实测时 standalone G40 混合路径仅单 rank；**2026-12-16
  AC9R 已实现 CUDA 多 rank G40 并完成 4-rank L8 验证**（作业 75876799，见
  `logs/v202612160420.txt`）；Kunshan 多 rank 仍是 **实测缺口,待补齐**。`applyCloverMultigridQcu` 的
  `run_mixed()`（Legacy-MG 混合层级）不是 Clover BiCGStab 求解器，不能
  作为多 rank 混合精度 BiCGStab 数据（严重测试bug I31 更正）。

**4-rank 混合/standalone 补测（作业 `131309968`，L24，4 DCU，`--omp-threads 1`，affinity `[[0],[8],[16],[24]]`）：**

| 侧/入口 | 配置 | solve median | 迭代 | 独立真残差 | 状态（严格门 1.05×tol） |
|---|---|---:|---:|---:|---|
| PyQCU standalone | `standalone_bicg_c64` | 0.1202 s | 27（每 rank） | 6.575e-05 | **FAIL**（benchmark 自报 PASS 用的是 c64 放宽门 2.441e-4；严格门 c64 1e-6 不过） |
| PyQCU standalone | `standalone_bicg_c128` | 0.2302 s | 33（每 rank） | 1.610e-09 | PASS |
| PyQCU solve_case | `two_stage_c128`（in-run c64 粗层） | 0.2636 s（warm-start 后 c128 polish） | 2（c128 polish，每解）；stage 6 一次 | 1.599e-09 | PASS；另有一次性 **stage 0.4425 s**，`in_run_setup` 32.43 s |
| PyQCU solve_case | `mg_l2_post20_c128`（均匀 c128 MG，`--omp-threads 1`） | 0.8554 s | 8（每解；累计 32） | 1.724e-09 | PASS；`in_run_setup` 38.61 s（stencil 29.22 s） |
| PyQCU solve_case | `bicg_c128`（旧表） | **0.2204 s** | 25（每解） | 3.272e-09 | PASS（严格门） |
| PyQCU solve_case | `bicg_c64`（旧表） | 0.1266 s | 20（每解） | 2.098e-07 | PASS（严格门） |

- **two-stage 的 in-run 路径工作正常**（`PYQCU_MG_COARSE_C64=1` + 不传
  `--coarse-cache`，无需 cache）：c64 粗层由 in-run builder 构建（32.43 s），
  stage 0.4425 s 一次，c128 polish 0.2636 s。单次冷求解总成本
  ≈0.4425+0.2636=0.706 s，**慢于**纯 c128 `bicg_c128` 0.2204 s；
  只有多 RHS 共享 stage 时摊薄（本次未做多 RHS 计时）。
- **standalone c64 的严格门失败**：`applyCloverBistabCgQcu` c64 只按递推
  残差停机（无 reliable update），独立真残差 6.575e-5 远超 atol 1e-6；
  benchmark 的 `solver_acceptance` 对 c64 放宽到 2.44140625e-4，故自报
  PASS。按本任务严格门，c64 最佳仍是 `solve_case` 的 `bicg_c64`
  （0.1266 s，2.098e-7）。**不得引用 standalone c64 的 0.1202 s 为
  “更快的最佳配置”**。
- **4-rank 混合**：Kunshan 实测时 PyQCU CUDA G40 standalone 混合仅单 rank；
  AC9R 2026-12-16 已实现多 rank 并完成 4-rank L8 验证
  （`logs/v202612160420.txt`）；Kunshan 多 rank 为实测缺口,待补齐；Legacy-MG `run_mixed()` 是
  不同求解器，不能当作混合精度 BiCGStab 数据（严重测试bug I31）。two-stage
  是另一条 c64 阶段 + c128 抛光路线（冷求解 0.706 s 或摊销后
  0.2636 s）；QUDA 4-rank 最佳是混合 MG 0.1886 s（L24，§6.2.1）。
  单次冷求解口径下 QUDA 仍快；多 RHS 摊销不是本次数据能证明的结论。
- **冷 `build_full_mg_cache.py`**：作业 `131306996` 在 16 GiB、L24 4-rank
  上报 `CUDA error 0002 "out of memory"` / VMFault；in-run 路径不需要它，
  这条负结果只说明该可选冷 cache 路径在 16 GiB 上不可用。


**Legacy-MG 混合层级 `run_mixed()` 补测（2026-12-15 晚；严重测试bug I31 更正：不是 Clover BiCGStab 求解器）**

> **严重测试bug 更正（I31）**：本节历史标题曾写“多 rank 混合精度 CUDA QCU
> BiCGStab 补测”并把 `applyCloverMultigridQcu run_mixed()`（Legacy-MG 混合
> 层级，c128 fine + c64 coarse/fine64，BiCGStab 外层）当成 QCU 混合精度
> BiCGStab 数据；这是极端错误。MG 与 Clover BiCGStab 不是同一求解器，
> 这些数据**不是**混合精度 BiCGStab 结果，不得与 `bicg_c128` 比较，也不得
> 进入工作簿 28 表。以下仅作为 **Legacy-MG 混合层级** 实测记录保留；原配置
> 名 `bicg_c128_mixed_mg` 为历史误名，测试代码已改名 `mg_mixed_hierarchy`；
> 原始报告/目录保留标签用于溯源，不再重测。真正 QCU 混合精度 Clover
> BiCGStab 只有 standalone G40（Kunshan 实测时 CUDA 仅单 rank；2026-12-16
> AC9R 已实现并验证 CUDA 多 rank G40，`logs/v202612160420.txt`；Kunshan
> 仅 L24 r1 一档），Kunshan 其余格点/多 rank 统一标记 **实测缺口,待补齐**
（其中 5 个多 rank 缺口场景已由 2026-12-16 AC9R full-build QUDA（该批
`QUDA_ENABLE_TUNING=0` tune-off 历史口径，非满血 tuned）同实例实测填充，
见 §6.9；对齐 tuned 重测见 §6.10.1）。

补测路径为 `applyCloverMultigridQcu` 的 Legacy-MG 混合层级 `run_mixed()`
（第 2 层 c64 粗/fine64，固定 `--outer bicgstab`，无 tune），历史脚本
`refer/huzc/run_kunshan_mixed_bicg.sh`（现配置名 `mg_mixed_hierarchy`）；
原生日志 `Mixed-precision BiCGStab: N fine iterations` 仅指 MG 外层；只实测
L24 r2 / L32 r2；L24 r4 作业排队超时取消，标记为 **实测缺口,待补齐**
（原暂时放弃）；既有 L24 r4 raw_wall/raw_laplace、L32 r4 raw_point/raw_wall
（含独立 best-MG tune 作业 `131325785`）、L48 r8 raw_point 的
`mg_best_c128`（tune 选中 `bicgstab`，混合层级）是 MG 数据，不与上述行
重复。工作簿 `28_QCU_MixedPrecision_BiCGStab` **仅保留真正 G40 Clover
BiCGStab**（Kunshan L24 r1 full/mixed 同实例对照）；原 5 个 **实测缺口,待补齐**
行（L24 r2/r4、L32 r2/r4、L48 r8）已于 2026-12-16 用 AC9R full-build QUDA
（该批 `QUDA_ENABLE_TUNING=0` tune-off 历史口径，非满血 tuned）同实例实测填充
（当时对照 tune-off QUDA 全胜，见 §6.9 与 `logs/v202612161952.txt`；对齐 tuned
重测见 §6.10.1）；
上述 MG 原始行仍在 10/11/14/15/16/18 表并标注为 Legacy-MG（非 BiCGStab）。

| 格点/rank | 作业 | 配置/入口 | solve median (s) | 迭代 | 独立真残差 | setup (s) | 状态 |
|---|---|---|---:|---:|---:|---:|---|
| L24 r2 grid [1,1,1,2] | 131442938 | `bicg_c128_mixed_mg`（补测） | **0.6948**（min 0.6945 / max 0.7106） | 26 fine it | 3.801e-09 | 22.54 | PASS |
| L32 r2 grid [1,1,1,2] | 131442938 | `bicg_c128_mixed_mg`（补测） | **1.3594**（min 1.3538 / max 1.3650） | 24 fine it | 4.055e-09 | 50.43 | PASS |
| L24 r4 grid [1,1,1,4] | 131442936 / 131452765 | `bicg_c128_mixed_mg`（补测） | — | — | — | — | **暂时放弃**（排队取消，未执行） |
| L32 r4 grid [1,1,1,4] | 131329790（复用） | `mg_best_c128`，tune=`bicgstab`（混合层级） | 0.8435 | 24 fine it | 2.720e-09 | 42.98 | PASS（既有） |
| L48 r8 grid [2,1,1,4] | 131342259（复用） | `mg_best_c128`，tune=`bicgstab`（coarse-c64 only，无 fine64） | 1.2977 | 24 fine it | 4.421e-09 | 160.05 | PASS（既有） |
| L24 r1 | 131309435（复用） | standalone G40 `PYQCU_CLOVER_BISTABCG_MIXED=1` | 0.3867 | 32 c64 it + 0 polish | 5.359e-09 | 10.41（镜像 setup） | PASS（既有） |

- Legacy-MG 混合层级 `run_mixed()` 的 L24 r2/L32 r2 结果均 PASS（MG 数据，
  不是 Clover BiCGStab 结果）；L24 r2 与 L32 r2 的 setup 为 in-run MG 构建
  （22.54 s / 50.43 s），solve median 不含 setup。
- **实测缺口,待补齐（不重测）**：L24 r4 Legacy-MG 补测先后以单节点 4 DCU
  （`131442936`）与 2 节点 × 2 DCU（`131452765`）提交，均在 DCU 队列 PENDING
  超过 2 h 未获调度，收尾时取消并标记为**实测缺口,待补齐**（原暂时放弃；
  `sacct` 均 `CANCELLED by 31874`，Elapsed `00:00:00`）；未产生数据，不以
  估计值/旧值冒充；按开发者指示不再重测。后续如恢复补测可用
  `sbatch --nodes=2 --ntasks=4 --ntasks-per-node=2 --gres=dcu:2 --mem=16G
  refer/huzc/run_kunshan_mixed_bicg.sh l24_r4` 重提。
- 既有 MG 行来源：`10_L24_r1_mixed_bicg`（L24 r1 solve_case MG-entry
  full/mixed no-op，非 standalone BiCGStab）、`11_Extras_NonSummary`（L24 r1
  standalone G40 full/mixed、L24/L32 r2 MG run_mixed 补测、L32 独立 best-MG
  tune job c128）、`15_Matrix_L24_r4`（L24 r4 raw_wall/raw_laplace
  `mg_best_c128` tune=bicgstab）、`16_Matrix_L32_r4`（L32 r4
  raw_point/raw_wall `mg_best_c128` tune=bicgstab）、`18_L48_grid214`（L48 r8
  `mg_best_c128` tune=bicgstab）。以上除 L24 r1 standalone G40 外均为
  Legacy-MG（非 Clover BiCGStab）。工作簿 28 表只展示真正 G40 Clover
  BiCGStab（Kunshan L24 r1 + AC9R 2026-12-16 实测填充的 5 个多 rank 行，
  见 §6.9）；MG 原始行在原表保留并标注 Legacy-MG。

### 6.6 最佳 MG 配置与 [stout]×[source] 矩阵（2026-12-15 补测）

> **更正**：§6.2.1/§6.4 的 PyQCU MG 是 `grid2/E12/mu20` 的非最佳配置，
> 不能作为 PyQCU 最佳 MG 结论。按 `docs/mg_legacy_tune_20261212.md` 与
> `skills/pyqcu-multigrid/SKILL.md` 的文档最佳层级（E20、`mg-grid 4 4 4 4`、
> `nv-iters 3`、in-run、c128 用 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`），
> 并用 PyQCU 自带 `pyqcu.tools.tune`（worker `--tune-solver`）选
> outer/mu_pre/mu_post。L24 的 best-MG tune 已合并进 6 格矩阵的
> raw_point 格（作业 `131324513`，已完成 rc=0）；L32 最佳 MG 作业
> `131325785` 已完成（00:04:44）；L32 6 格矩阵拆成 raw/stout 两个 3 格
> 作业（`131329790` raw 待运行，stout 待提交）；L48 待提交。
> **解析器缺口（已修复）**：c128 混合外层 BiCGStab 的原生日志是
> `Mixed-precision BiCGStab: N fine iterations, final residual: ...`
> （`lattice_clover_multigrid.h:5730`），旧 `_outer_iters` 只认
> `Total FGMRES iters` / `Total iterations`，所以 L32 c128 报告的
> `iterations` 为 None；已在 `pyqcu/testing/simple/mpi/worker.py` 与
> `refer/huzc/bench_pyqcu_pyquda.py` 的 stdout 兜底补上该正则
> （L32 c128 每解 24 fine it 由原生日志 4 次出现一致确认；L24 矩阵
> `[007]` 的 tune 胜者是 `fgmres-mu6`，走 `Total FGMRES iters` 分支，旧
> 解析器已记录 10 it/解；修复后的混合 BiCGStab 分支待后续格/作业验证）。

**输入组（已完成）：**

| 输入 | 产物 | 关键数据 |
|---|---|---|
| L24/L32 wall 源（t=0） | `source_wall_{24,32}x..._t0_c128.{h5,npy}` | L24 h5 169,871,360 B sha `8af93f1f…`；L32 h5 402,655,232 B sha `9f83782a…` |
| L24 stout 1×0.125 LIME | `stout1_rho0.125_L24x64_cfg_9950.lime` | 509,609,448 B sha `c8fea067…`；unitarity 5.18e-13；读回 0 |
| L32 stout 1×0.125 LIME | `stout1_rho0.125_L32x64_cfg_11000.lime` | 1,207,961,064 B sha `dbf005f3…`；unitarity 6.45e-13；读回 0 |
| L24 laplace-eigen 源 | `laplace_e0_L24x64_c128.{h5,npy}` | λ=0.07657117，Ritz 9.96e-7（converged，317 matvec，ncv 300）；h5 sha `7028a93a…` |
| L32 laplace-eigen 源 | `laplace_e0_L32x64_c128.{h5,npy}` | λ=0.07155152，Ritz 1.61e-4（partial，402 matvec；参考 λ=0.071553985、Ritz 8.45e-4）；h5 sha `d33978aa…` |
| L48 point 源 | `source_point_48x48x48x96_c128.{h5,npy}` | h5 2,038,433,792 B sha `f0aebb59…`；npy 2,038,431,872 B sha `8ef6efd3…` |

- laplace-eigen 源按 refer/sush 约定：本征规范场 stout 10×0.12（dir_ignore=4,
  quda），t=0 空间切片 3D 协变色 Laplacian 的最低 Ritz（`laplacian_eigenpairs`，
  backend cuda，complex128），源仅 spin0/t0 非零；L24/L32 的 10 步 stout
  单位性分别为 5.99e-10 / 4.61e-10（1 步 stout LIME 是 ~5e-13，故生成脚本
  阈值从 1e-10 放宽到 1e-7 后重跑作业 `131321131`）。

**L32 最佳 MG（作业 `131325785`，4-rank，raw LIME、point 源、t=−1；COMPLETED 00:04:44）：**

| dtype | 配置 | solve median | 迭代 | 独立真残差 | in_run_setup | tune 胜者 | 状态 |
|---|---|---:|---:|---:|---:|---|---|
| c64 | E20/grid4/nv3 in-run + `--tune-solver` | **0.2458 s**（[0.2456, 0.2460]，warmup 0.2446） | 20 / 解（[20,20,20]） | 2.410e-07 | 47.03 s（null 15.2、stencil 11.5、lonv 3.08、gauge patch 8.51、clover patch 3.95） | **`bicgstab`**（0.2468 s；`fgmres-mu6-pre4` 0.3583、`mu8-pre4` 0.3891、`mu8` 0.4599、`mu6` 0.4735、`mu10` 0.5047、`mu0` 0.6964、`mu16` 0.7369、`mu20` 0.9017、`mu24` 0.9488、`mu35` 1.2398） | PASS |
| c128 | E20/grid4/nv3 in-run + `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1` + `--tune-solver` | 0.8131 s（[0.8176, 0.8085]，warmup 0.8223） | **24 fine it / 解**（原生日志 `Mixed-precision BiCGStab: 24 fine iterations` × 4；报告 `iterations=None` 是旧解析器缺口，见上） | 2.720e-09 | 43.11 s（null 11.62、lonv 3.06、gauge patch 8.48、clover patch 3.82） | **`bicgstab`**（0.8164 s；`fgmres-mu8-pre4` 0.9213、`mu10` 0.9532、`mu6-pre4` 0.9647、`mu8` 0.9738、`mu6` 0.9809、`mu16` 1.0180、`mu0` 1.3505、`mu20` 1.3941、`mu24` 1.5189、`mu35` 1.8997） | PASS |

- **L32 c64 MG 对照更正**：PyQCU 最佳 MG **0.2458 s** vs QUDA c64 MG n6 post8
  **0.2946 s** → **PyQCU 快 1.20×**（旧 grid2/E12 MG 1.0384 s 慢 3.52×，
  已作废为非最佳）；旧 PyQCU c64 BiCGStab 0.2249 s 仍是整体最快 c64 档。
  tune 的 11 候选全部记录在 `report["tuning"]`（c64 候选在 L32 上
  `bicgstab` 明显优于 FGMRES 各 mu）。
- **L32 c128 最佳 MG 0.8131 s**（混合：double 外层 + single MG 粗/细层，
  真残差 2.720e-9 PASS）**慢于 PyQCU 均匀 c128 BiCG 0.4512 s（1.80×）**，
  QUDA c128 混合 MG 0.3365–0.3413 s 亦快于它（2.4×）；QUDA c128 混合
  BiCG（`--sloppy-precision single`）在矩阵 `raw×point` 格实测 **0.2046 s /
  22 it / 8.267e-9**（见下表），是 L32 c128 两侧最快档。注意 c128 MG
  的 tune 胜者是外层 `bicgstab`（24 fine it），FGMRES 各 mu 均 ≥0.92 s；
  c128 `in_run_setup` 43.11 s 中 null 11.62 s、gauge patch 8.48 s。

**L24 raw × point 矩阵格（作业 `131324513` 首格 rc=0，4-rank，raw LIME、point 源、t=−1）：**

| side | config | dtype | tol | 迭代 | 独立真残差 | setup | solve median | solve [min,max] | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| qcu | `bicg_c64` | c64 | 1e-6 | 20 | 2.098e-07 | — | **0.1150 s** | 0.1148–0.1151 | 119.99 s | PASS |
| qcu | `mg_best_c64`（E20/grid4/nv3 + tune） | c64 | 1e-6 | 20（tune `bicgstab`） | 2.022e-07 | 13.31 s | 0.1340 s | 0.1338–0.1369 | 84.61 s | PASS |
| quda | `bicg_c64` | c64 | 1e-6 | 17 | 5.569e-07 | 3.0331 s | **0.0727 s** | 0.0725–0.0805 | 49.00 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 1e-6 | 4 | 1.432e-07 | 3.8283 s | 0.1470 s | 0.1469–0.1666 | 38.89 s | PASS |
| qcu | `bicg_c128` | c128 | 1e-8 | 25 | 3.272e-09 | — | 0.2083 s | 0.2070–0.2083 | 102.64 s | PASS |
| qcu | `mg_best_c128`（E20/grid4/nv3 + coarse/fine64 + tune） | c128 | 1e-8 | 10（[9,10,9,10]，tune `fgmres-mu6`） | 7.643e-10 | 13.43 s | 0.8522 s | 0.8020–0.8524 | 70.85 s | PASS |
| quda | `bicg_c128_mixed`（`--sloppy-precision single`） | c128 | 1e-8 | 23 | 7.969e-09 | 1.5308 s | **0.1100 s** | 0.1065–0.1499 | 38.46 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 1e-8 | 5 | 3.227e-09 | 3.3374 s | 0.1794 s | 0.1792–0.2097 | 37.50 s | PASS |

- **L24 最佳对最佳（raw point）**：c64 QUDA `bicg_c64` **0.0727 s** vs PyQCU
  `bicg_c64` **0.1150 s** → **QUDA 1.58×**。c128 QUDA `bicg_c128_mixed`
  **0.1100 s** vs PyQCU 均匀 `bicg_c128` **0.2083 s** → **QUDA 1.89×**；
  这是 QUDA 新的 c128 最优档（比其混合 MG 0.1794 s 快 1.63×、比其均匀
  double BiCG 0.3134 s 快 2.85×）。公平性注记：QUDA 该档是 double 外层
  + single sloppy Krylov、独立真残差 7.969e-9 仍 <1e-8；Kunshan 实测时 PyQCU 4-rank 的 standalone G40 混合只在单 rank 可用
  （§6.5）；2026-12-16 AC9R 已实现 CUDA 多 rank G40 并通过 4-rank L8
  验证（`logs/v202612160420.txt`）；Kunshan 多 rank 为实测缺口,待补齐；
  Legacy-MG `run_mixed()`/`mg_best_c128` 是 MG 求解器（非 BiCGStab，
  严重测试bug I31 更正），与 QUDA mixed BiCGStab 不是同类
  实现口径；若按两侧都均匀 double，则 L24 是 PyQCU 0.2083 s vs QUDA
  0.3134 s（PyQCU 快 1.50×）或 MG 成对对比 0.8522 s vs 0.1794 s。
- **MG 成对对比（raw point）**：c64 PyQCU `mg_best` **0.1340 s** 略快于
  QUDA MG **0.1470 s**（1.10×），但仍慢于 PyQCU 均匀 BiCGStab 0.1150 s；
  c128 PyQCU MG 0.8522 s 慢于 QUDA MG 0.1794 s（4.75×）。
  tune 候选（c64）：`bicgstab` 0.1345、`fgmres-mu6-pre4` 0.1920、
  `mu8-pre4` 0.2061、`mu8` 0.2446、`mu6` 0.2533、`mu10` 0.2659、
  `mu16` 0.3765、`mu0` 0.3894、`mu20` 0.4460、`mu24` 0.4757、`mu35` 0.6132；
  （c128）：`fgmres-mu6` 0.7608、`mu10` 0.8020、`mu8` 0.8489、`bicgstab`
  0.8843、`mu6-pre4` 0.9457、`mu8-pre4` 0.9452、`mu16` 0.9865、
  `mu0` 1.3619、`mu20` 1.3950、`mu24` 1.5155、`mu35` 2.2135。注意 c128
  tune 单样本胜者 `fgmres-mu6` 0.7608 s 与最终 timed median 0.8522 s
  （2 样本）有 12% 波动，文档记录两者。

**L24 其余 raw 格（`raw×wall`、`raw×laplace`，作业 `131324513`，4-rank）：**

| 格 | side | config | dtype | 迭代 | 真残差 | setup | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| raw×wall | qcu | `bicg_c64` | c64 | 20 | 2.740e-07 | — | 0.1151 s | 48.56 s | PASS |
| raw×wall | qcu | `mg_best_c64` | c64 | 20（`bicgstab`） | 2.477e-07 | 17.80 s | 0.1295 s | 58.44 s | PASS |
| raw×wall | quda | `bicg_c64` | c64 | 18 | 4.724e-07 | 1.73 s | 0.0746 s | 31.37 s | PASS |
| raw×wall | quda | `mg_n6_post8_c64` | c64 | 4 | 1.551e-07 | 2.46 s | 0.1466 s | 22.07 s | PASS |
| raw×wall | qcu | `bicg_c128` | c128 | 25 | 5.310e-09 | — | 0.2086 s | 42.82 s | PASS |
| raw×wall | qcu | `mg_best_c128` | c128 | 23（`bicgstab`） | 7.524e-09 | 17.85 s | 0.4063 s | 68.35 s | PASS |
| raw×wall | quda | `bicg_c128_mixed` | c128 | 23 | 6.166e-09 | 1.29 s | 0.1073 s | 25.21 s | PASS |
| raw×wall | quda | `mg_n6_post8_c128` | c128 | 5 | 3.442e-09 | 2.76 s | 0.2162 s | 25.81 s | PASS |
| raw×laplace | qcu | `bicg_c64` | c64 | 21 | 9.577e-07 | — | 0.1188 s | 44.27 s | PASS |
| raw×laplace | qcu | `mg_best_c64` | c64 | 21（`bicgstab`） | 9.577e-07 | 17.57 s | 0.1379 s | 51.92 s | PASS |
| raw×laplace | quda | `bicg_c64` | c64 | 19 | 7.378e-07 | 1.41 s | 0.0813 s | 22.87 s | PASS |
| raw×laplace | quda | `mg_n6_post8_c64` | c64 | 4 | 9.645e-07 | 2.37 s | 0.1424 s | 20.28 s | PASS |
| raw×laplace | qcu | `bicg_c128` | c128 | 28 | 2.701e-09 | — | 0.2279 s | 42.64 s | PASS |
| raw×laplace | qcu | `mg_best_c128` | c128 | 26（`bicgstab`） | 7.895e-09 | 17.73 s | 0.4471 s | 61.66 s | PASS |
| raw×laplace | quda | `bicg_c128_mixed` | c128 | 25 | 5.273e-09 | 1.26 s | 0.1190 s | 19.71 s | PASS |
| raw×laplace | quda | `mg_n6_post8_c128` | c128 | 6 | 6.242e-10 | 2.53 s | 0.2105 s | 24.71 s | PASS |

- raw×laplace 的 c64 MG 与 QUDA c64 MG 真残差 9.58e-7/9.65e-7 接近 1e-6
  容差（严格门 `≤1.05×tol` 通过）；该源激发强近零模，收敛更慢且对残差敏感。
- c64 MG 三格均为 PyQCU `mg_best` 略快于 QUDA MG（1.10–1.13×）；
  c128 MG 三格均为 QUDA 混合 MG 显著快（L24 4.75×、L32 2.51×）。
- 任一格整体最快：c64 均 QUDA `bicg_c64`（0.0727–0.0813 s，比 PyQCU
  1.46–1.58×）；c128 均 QUDA `bicg_c128_mixed`（0.1073–0.1190 s，比
  PyQCU 1.89–1.94×）。

**L32 raw × point 矩阵格（作业 `131329790` 首格，4-rank，raw LIME、point 源、t=−1，warmup 1 / repeat 2）：**

| side | config | dtype | 迭代 | 真残差 | setup | solve median | solve [min,max] | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| qcu | `bicg_c64` | c64 | 20 | 2.702e-07 | — | **0.2132 s** | 0.2122–0.2142 | 92.59 s | PASS |
| quda | `bicg_c64` | c64 | 17 | 6.826e-07 | 2.12 s | **0.1375 s** | 0.1368–0.1382 | 50.20 s | PASS |
| qcu | `bicg_c128` | c128 | 26 | 2.591e-09 | — | **0.4457 s** | 0.4419–0.4495 | 55.30 s | PASS |
| quda | `bicg_c128_mixed` | c128 | 22 | 8.267e-09 | 1.64 s | **0.2046 s** | 0.2012–0.2081 | 40.95 s | PASS |
| qcu | `mg_best_c64` | c64 | 20（`bicgstab`） | 2.410e-07 | 44.37 s（total；12.96 s 为子阶段） | 0.2468 s | 0.2465–0.2472 | 100.15 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 4 | 1.566e-07 | 4.01 s | 0.2640 s | 0.2629–0.2650 | 41.27 s | PASS |
| qcu | `mg_best_c128` | c128 | 24（`bicgstab`） | 2.720e-09 | 42.98 s（total；12.75 s 为子阶段） | 0.8435 s | 0.8431–0.8439 | 108.48 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 5 | 3.850e-09 | 4.24 s | 0.3365 s | 0.3320–0.3410 | 45.91 s | PASS |

- 该格 c64 最佳 QUDA `bicg_c64` **0.1375 s** vs PyQCU `bicg_c64`
  **0.2132 s** → **QUDA 1.55×**；c128 最佳 QUDA `bicg_c128_mixed`
  **0.2046 s** vs PyQCU `bicg_c128` **0.4457 s** → **QUDA 2.18×**。
  QUDA 混合 BiCG 是其 c128 新最优（比其混合 MG 0.3365 s 快 1.64×，
  比其均匀 double BiCG 0.73–0.67 s 快 3.3–3.6×）。
- MG 成对：c64 PyQCU `mg_best` 0.2468 s 略快于 QUDA 0.2640 s（1.07×），
  但慢于 PyQCU 均匀 BiCG 0.2132 s；c128 PyQCU MG 0.8435 s 慢于 QUDA
  0.3365 s（2.51×）。
- 矩阵 summary 的 qcu in-run `setup` 列此前取 `in_run_setup.seconds`
  （仅粗层构建子阶段，例如 L32 12.96/12.75 s、L24 raw 4.3-4.4 s），
  完整 setup 是 `total_seconds`（L32 44.37/42.98 s、L24 raw 13.3-17.9 s、
  L24 stout 53.6 s；stout 单格 null-vector 阶段 42.3 s）。已修
  `bench_pyqcu_pyquda.py` 未来运行改用 `total_seconds`，本文表格按
  total 记录（旧 summary.md 仍显示 seconds 列，读 JSON `in_run_setup`）。
  QUDA 列为 `gauge_load_setup` median。


**L24 stout×point 格（作业 `131324513` 第 4 格，4-rank，预 smeared stout 1×0.125 LIME、point 源、t=−1）：**

| side | config | dtype | 迭代 | 真残差 | setup（total） | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | 482 | 9.494e-07 | — | 1.9944 s | 60.86 s | PASS |
| qcu | `mg_best_c64`（tune `fgmres-mu8`） | c64 | 26 | 5.846e-07 | 53.63 s | **0.8979 s** | 102.60 s | PASS |
| quda | `bicg_c64` | c64 | 474 | 9.334e-07 | 1.07 s | 1.6882 s | 32.32 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 26 | 8.879e-07 | 5.43 s | 1.1262 s | 27.92 s | PASS |
| qcu | `bicg_c128` | c128 | 698 | 5.332e-09 | — | 4.6695 s | 56.19 s | PASS |
| qcu | `mg_best_c128`（tune `fgmres-mu8`） | c128 | 39（[39,39,39,49]） | 4.347e-09 | 53.57 s | **1.6386 s** | 123.59 s | PASS |
| quda | `bicg_c128_mixed` | c128 | 661 | 9.536e-09 | 0.73 s | **2.3672 s** | 29.83 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 39 | 6.887e-09 | 5.15 s | 1.8137 s | 28.42 s | PASS |

- **stout 近奇异诊断**：stout 1×0.125 规范场在 mass=−0.277 下算符接近
  奇异，BiCGStab 迭代从 raw 的 ~20 增到 c64 474–482、c128 661–698；
  两侧迭代数一致（c64 482/474，c128 698/661），是物理条件数而非实现
  偏差。MG 外层迭代两侧也一致（26/39），PyQCU `mg_best` 快于 QUDA MG
  1.25×（c64）与 1.11×（c128），且是 c64 严格门最快档（0.8979 s）；
  c128 最快是 QUDA 混合 BiCG 2.3672 s（PyQCU 均匀 BiCG 4.6695 s）。
  tune 胜者由 raw 的 `bicgstab` 变为 `fgmres-mu8`。PyQCU in-run setup
  total 53.6 s 中 null-vector 阶段 42.3 s（近奇异导致），QUDA setup
  5.4/5.1 s。

**L24 stout×wall 格（作业 `131324513` 第 5 格；`[007]`–`[008]` 因配额满
中断，作业 `131333164` 以 `--resume` 续跑；下表为 `[001]`–`[006]`）：**

| side | config | dtype | 迭代 | 真残差 | setup（total） | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | **2000（max-iter）** | 2.061e-06 | — | 11.84 s | 134.71 s（resume 重跑；首轮 11.6793 s/98.96 s） | report PASS，**严格门 FAIL**（2.061e-6 > 1.05e-6；c64 acceptance 放宽到 2.441e-4，矩阵按严格门不计入最佳） |
| qcu | `mg_best_c64`（tune `fgmres-mu6-pre4`） | c64 | 23 | 7.920e-07 | 53.65 s | **0.9022 s** | —（resumed；首轮 116.67 s） | PASS |
| quda | `bicg_c64` | c64 | 498 | 9.951e-07 | 1.96 s | 1.7731 s | 46.70 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 27 | 8.757e-07 | 4.84 s | 1.1741 s | 21.79 s | PASS |
| qcu | `bicg_c128` | c128 | 693 | 7.107e-09 | — | 4.6389 s | —（resumed；首轮 53.12 s） | PASS |
| quda | `bicg_c128_mixed` | c128 | 671 | 9.870e-09 | 1.32 s | 2.3736 s | 25.88 s | PASS |
| qcu | `mg_best_c128` | c128 | 38 | 6.673e-09 | 53.70 s | **1.6193 s** | 121.73 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 39 | 9.028e-09 | 6.10 s | 1.8147 s | 32.37 s | PASS |

- stout×wall 上 PyQCU c64 均匀 BiCGStab 未收敛（2000 迭代，独立真残差
  2.061e-6），MG 23 迭代收敛（7.920e-7）且 0.9022 s 快于 QUDA MG
  1.1741 s（1.30×）与 QUDA BiCG 1.7731 s（1.97×）；c128 PyQCU MG
  1.6193 s / 38 it 也快于 QUDA MG 1.8147 s / 39 it（1.12×）；c128 整体
  最快是 QUDA 混合 BiCG 2.3736 s vs PyQCU 均匀 4.6389 s（1.95×）。
  说明该 stout 规范场上 MG 是 PyQCU 的必要加速器。注意 summary 因
  `[001]` 严格门 FAIL 返回 rc=1（`PASS (gate FAIL)` 行不计入最佳）。
  resume 时 QUDA 档因旧身份校验缺失重跑，002/004/006 数值较首轮略变
  （1.7731/2.3736/1.1741 vs 首轮 1.8228/2.4248/1.2037），属样本波动。

**L32 raw×wall 格（作业 `131329790`，4-rank，raw LIME wall 源、t=−1，warmup 1/repeat 2）：**

| side | config | dtype | 迭代 | 真残差 | setup | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | 20 | 2.508e-07 | — | 0.2144 s | 50.22 s | PASS |
| quda | `bicg_c64` | c64 | 17 | 7.164e-07 | 2.28 s | **0.1380 s** | 39.31 s | PASS |
| qcu | `bicg_c128` | c128 | 25 | 5.454e-09 | — | 0.4367 s | 49.17 s | PASS |
| quda | `bicg_c128_mixed` | c128 | 24 | 4.826e-09 | 1.25 s | **0.2174 s** | 35.89 s | PASS |
| qcu | `mg_best_c64` | c64 | 20 | 2.468e-07 | 12.72 s（summary 子阶段；完整 total 见 JSON） | 0.2482 s | 92.74 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 4 | 1.641e-07 | 3.89 s | 0.2643 s | 28.96 s | PASS |
| qcu | `mg_best_c128` | c128 | 27 | 4.488e-09 | 12.86 s（summary 子阶段；完整 total 见 JSON） | 0.8865 s | 105.93 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 5 | 3.780e-09 | 3.57 s | 0.3729 s（0.3364–0.4093） | 29.19 s | PASS |

- L32 raw×wall 结论与 raw×point 一致：c64 QUDA `bicg_c64` 0.1380 s
  vs PyQCU 0.2144 s（1.55×）；c128 QUDA 混合 BiCG 0.2174 s vs PyQCU
  均匀 0.4367 s（2.01×）。MG 成对 c64 PyQCU 0.2482 vs QUDA 0.2643
  （PyQCU 1.06×），c128 PyQCU 0.8865 vs QUDA 0.3729（QUDA 2.38×）。
  L32 raw_wall 的 summary 在 `in_run_setup` 修复前写成 `seconds`
  子阶段 12.72/12.86 s；完整 total 以报告 JSON 的 `total_seconds` 为准，
  与 L32 raw×point 的 44.37/42.98 s 同量级。

**L32 raw×laplace 格（作业 `131329790` 完成 `[001]`–`[003]`；
`131333742` 重跑 `[002]`/`[004]`–`[008]`，`131336077` 补完 `[005]`–`[008]`；
COMPLETED）：**

| side | config | dtype | 迭代 | 真残差 | setup | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | 24 | 7.765e-07 | — | 0.2478 s | 77.18 s（resumed） | PASS |
| quda | `bicg_c64` | c64 | 19 | 8.429e-07 | 3.13 s | 0.1675 s（首轮 0.1511） | 56.45 s | PASS |
| qcu | `bicg_c128` | c128 | 30 | 6.748e-10 | — | 0.5068 s | 58.86 s（resumed） | PASS |
| quda | `bicg_c128_mixed` | c128 | 26 | 8.130e-09 | 0.70 s | 0.2256 s | 26.56 s | PASS |
| qcu | `mg_best_c64`（tune `bicgstab`） | c64 | 24 | 7.765e-07 | 36.25 s | **0.2838 s** | 157.57 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 5 | 2.843e-07 | 6.53 s | 0.3210 s | 45.27 s | PASS |
| qcu | `mg_best_c128`（tune `fgmres-mu8-pre4`） | c128 | 6（[6,7,6]） | 7.790e-09 | 34.09 s | 1.4427 s | 132.95 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 6 | 6.738e-10 | 7.63 s | 0.3891 s | 53.06 s | PASS |

**L48×96 首轮（作业 `131330190`，2 节点 / 8 task / 8 DCU，grid [1,1,1,8]；
FAILED 00:13:10）：**

| side | config | dtype | 迭代 | 真残差 | solve median | 状态 |
|---|---|---|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | 20（[20,20]） | 1.849e-07 | **0.4812 s**（warmup 0.5771 s；残差重算 12.75 s） | PASS |
| qcu | `bicg_c128` | c128 | 26（[26,26]） | 1.168e-09 | **1.0128 s**（warmup 1.0901 s；残差重算 14.38 s） | PASS |
| qcu | `best_mg_c64` | c64 | — | — | — | 崩溃：`KERNEL VMFault` in `multigrid_local_orthogonalize_cgs2` |
| qcu | `best_mg_c128` | c128 | — | — | — | FAILED exit 1（同几何错误） |
| quda | 5 档（bicg c64/c128、mg c64/c128、mixed c128） | — | — | — | — | FAILED exit 1（每档 ~1:07–1:22；该段 stdout 未落盘，原因待 `131333169` 日志） |

- **L48 in-run MG 几何缺陷（已加校验）**：Legacy in-run MG 的 null
  vector 建在 t/2 checkerboard 布局上，`fine_odd = (lx, ly, lz, local_t/2)`；
  grid [1,1,1,8] 的 `local_t=12 → fine_odd_t=6`，而 `mg_grid_t=4`，
  `6 % 4 ≠ 0`。`build_in_run_mg_assets` 原先用 `//` 静默得到
  `coarse_t=1`，但 blocked 布局的 `block_t=4`，`multigrid_null_index`
  按 `bt = Tf/Tc = 6` 写出越界（VMFault dump 的 kernel args 即
  `E=20,e=12,Xf=Yf=Zf=48,Tf=6,Xc=Yc=Zc=12,Tc=1`），并在根目录留下
  8 个 ~2.5–3.0 GB core 文件。已在 `_distributed_mg_cache.py` 的
  `build_in_run_mg_assets`、`_build_cuda_null_vectors`、
  `_build_kupl_null_vectors` 加 fail-closed 几何校验（报错给出
  `fine_odd`/`mg_grid` 与可用 grid 示例），并给 `srun_mpi_wrapper.sh`
  与 L48 脚本加 `ulimit -c 0`。
- **重跑脚本**：`run_kunshan_best_mg_l48_grid214.sh`（作业 `131333169`，
  grid [2,1,1,4]：local [24,48,48,24] → fine_odd [24,48,48,12] →
  coarse [6,12,12,3]，两侧同 grid；每配置日志在
  `data/tmp/kunshan-bench/L48/r8_grid214/logs/`，解决首轮 stdout 丢失）。
  L48 LIME sha256 `e3b27a2ee9ee3b78b6512549ca84340f8f65c60122d84356ce5693a0324b6acb`。
- **配额事故**：上述 VMFault 产生的 8 个 core（~21.7 GB）加上 23:29 一次
  早期崩溃的 3 个 core（~8.8 GB）共 ~30.5 GB，把 `/public` 50 GB 配额
  写满，导致 L24 矩阵（`131324513`，00:35:14 FAILED）与 L32 矩阵
  （`131329790`，00:20:10 FAILED）在写报告时中断。已删除这 11 个
  `core.<pid>` 崩溃转储（非用户数据，均为本任务进程 core；删除后配额
  33G/50G），给 orchestrator 加 `--resume`（复用已 PASS 的 `report.json`）
  续跑 `131333164`（L24 `stout:wall stout:laplace`）与 `131333166`
  （L32 `raw:laplace stout:point stout:wall stout:laplace`；首个 resume 作业 `131333166` 未启动即失败，重提 `131333742`）。


**L24 stout×laplace 格（作业 `131333164`，COMPLETED 00:18:16；6 格矩阵最后一格）：**

| side | config | dtype | 迭代 | 真残差 | setup（total） | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | **2000（max-iter）** | 2.374e-05 | — | 11.44 s | 88.88 s | report PASS，**严格门 FAIL** |
| qcu | `mg_best_c64`（tune `fgmres-mu8`） | c64 | 33 | 2.739e-06 | 49.33 s | 1.1589 s | 117.92 s | report PASS，**严格门 FAIL**（2.739e-6 > 1.05e-6） |
| quda | `bicg_c64` | c64 | **2000（max-iter）** | 1.482e-06 | 1.22 s | 8.4602 s | 55.57 s | FAIL（求解器自身未收敛） |
| quda | `mg_n6_post8_c64` | c64 | 51 | 1.439e-06 | 5.86 s | 2.1982 s | 33.52 s | FAIL（真残差超门） |
| qcu | `bicg_c128` | c128 | 833 | 9.780e-09 | — | 5.5829 s | 62.07 s | PASS |
| qcu | `mg_best_c128` | c128 | 45 | 1.166e-08 | 49.38 s | 3.9963 s | 272.79 s | FAIL（严格门 `≤1.05e-8`；差 11%） |
| quda | `bicg_c128_mixed` | c128 | 776 | 9.347e-09 | 1.07 s | 2.7827 s | 30.97 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 47 | 7.300e-09 | 5.67 s | **2.2473 s** | 31.88 s | PASS |

- stout×laplace 条件数最差：c64 两侧**都没有严格门通过档**（均匀 BiCG
  两侧 2000 迭代上限；MG 真残差 PyQCU 2.739e-6 / QUDA 1.439e-6，仍
  >1e-6）；c128 仅 PyQCU 均匀 BiCGStab（9.780e-9，5.5829 s）、QUDA
  混合 BiCG（9.347e-9，2.7827 s）和 QUDA MG（7.300e-9，2.2473 s）通过
  严格门；PyQCU MG 1.166e-8 差 11% 未过门。该结果说明“stout×近奇异
  源”下必须把真残差作为门槛，不能只看自报 PASS。L24 6 格矩阵至此
  全部完成。

**L48 grid [2,1,1,4] 首轮（作业 `131333169`，2 节点 / 8 task / 8 DCU；已取消，
重提 `131334604`）：**

| side | config | dtype | 迭代 | 真残差 | solve median | 状态 |
|---|---|---|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | 20 | 1.858e-07 | **0.4050 s** | PASS（grid [1,1,1,8] 为 0.4812 s，2D grid 快 1.19×） |
| qcu | `bicg_c128` | c128 | 26 | 1.168e-09 | **0.8394 s** | PASS（grid [1,1,1,8] 为 1.0128 s，快 1.21×） |
| qcu | `best_mg_c64` | c64 | — | — | — | **MPI_ERR_ARG in `comm.gather(local_gauge)`**（见下） |
| qcu | `best_mg_c128` | c128 | — | — | — | 未执行（step 卡在上一个失败后取消） |

- **L48 gauge gather 长度上限缺陷（已修）**：LIME 输入时 `build_in_run_mg_assets`
  走 `_global_gauge` 的 `comm.gather(local_gauge)`；L48 全局 LIME gauge
  ~3 GB（每 rank ~382 MB）超过 mpi4py pickle gather 的 2^31 字节上限，
  报 `MPI_ERR_ARG`（日志保留为
  `data/tmp/kunshan-bench/L48/r8_grid214/logs/run131333169_best_mg_c64_MPI_ERR_ARG.log`），
  且部分 rank 留在 gather 导致 step 挂起（已 `scancel 131333169`）。
  已新增 `_lime_gauge_patch`（按 `_hdf5_gauge_patch` 的连续 run 方式
  直接从 LIME 文件读本 rank 周期 patch，无 MPI gather；用 L24 LIME
  含回绕窗口对 `read_lime_gauge_slab` 做逐元素单测 PASS），worker 将
  LIME 路径传入 `gauge_patch_path`。

**L48 grid [2,1,1,4] 第二轮（作业 `131334604` + `131340371` + `131342259`，2 节点 / 8 task / 8 DCU，COMPLETED）：**

| side | config | dtype | 迭代 | 真残差 | setup | solve median | 状态 |
|---|---|---|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | 20 | 1.858e-07 | — | 0.4147 s（首轮 0.4050） | PASS |
| qcu | `bicg_c128` | c128 | 26 | 1.168e-09 | — | 0.8720 s（首轮 0.8394） | PASS |
| qcu | `best_mg_c64` | c64 | 20（`bicgstab`） | 1.883e-07 | 152.81 s | 0.7019 s | PASS（作业 `131340371`；batch 4，tune `bicgstab` 0.7013 s；详见下） |
| qcu | `best_mg_c128` | c128 | 24（`bicgstab`） | 4.421e-09 | 160.05 s | 1.2977 s | PASS（作业 `131342259`；batch 2，**无 fine64**；tune `bicgstab` 1.314 s；详见下） |
| quda | `bicg_c64` | c64 | 17 | 8.609e-07 | 8.14 s | **0.3601 s** | PASS（PyQCU 1.15×） |
| quda | `mg_n6_post8_c64` | c64 | 4 | 1.479e-07 | 12.01 s | 0.6485 s | PASS（慢于其 BiCG） |
| quda | `mg_n6_post8_c128` | c128 | 5 | 3.399e-09 | 10.95 s | 0.8190 s | PASS |
| quda | `bicg_c128` | c128 | 26 | 2.583e-09 | 3.72 s | 2.1424 s | PASS |
| quda | `bicg_c128_mixed` | c128 | 26 | 2.582e-09 | 5.27 s | **0.5969 s** | PASS |

- **L48 grid214 各档结论**：c64 最快 QUDA `bicg_c64` **0.3601 s** vs
  PyQCU `bicg_c64` **0.4147 s**（QUDA 1.15×；L24/L32 是 1.55–1.61×，
  多节点上差距收窄）；c128 最快 QUDA `bicg_c128_mixed` **0.5969 s**
  vs PyQCU 均匀 `bicg_c128` **0.8720 s**（QUDA 1.46×）；QUDA 均匀
  double c128 2.1424 s（PyQCU 均匀快 2.46×）；QUDA MG c64 0.6485 s、
  c128 0.8190 s（setup 12.0/10.9 s）。PyQCU grid214 第二轮 BiCG 与
  grid [1,1,1,8] 首轮相比：c64 0.4147 vs 0.4812 s（快 13.8%）、
  c128 0.8720 vs 1.0128 s（快 13.9%）；与取消前 grid214 首轮同配置
  （0.4050/0.8394 s）相差 +2.4%/+3.9%（样本波动，非 grid 退化）。
  PyQCU MG（clover 修复后）由作业 `131336732`（`ONLY_PYCU_MG=1`）重跑。
- **L48 MG 内存修正**：`kupl_multigrid.build_coarse_assets` 原先无论是否
  传入 `clover_assets` 都分配 4 个 `onsite_shape` 的 Clover 张量再拷贝，
  L48 grid [2,1,1,4] 的 patch extent=(40,48,48,40)，fine_odd 1.84M 格点，
  单个 Clover 2.12 GB → 4 新 + 2 supplied = 12.7 GB，再加 3.3 GiB
  null-vector copy 必 OOM。已改为直接复用兼容的 supplied CUDA 张量、
  拷贝前 `torch.cuda.empty_cache()`，并在 stencil 建完后释放 patch
  Clover（作业 `131334604` 的 `best_mg_c64/c128` 失败证据已复制到
  `L48/r8_grid214/run131334604/`）。
- **QUDA 在 grid [2,1,1,4] 正常**：5 档全部 PASS；grid [1,1,1,8] 首轮
  5 档 QUDA exit 1 的具体原因仍未直接取证（首轮 stdout 丢失）。
- **L48 MG 二次 OOM 与修复**：作业 `131336732`（`ONLY_PYCU_MG=1`，clover
  复用修复后）进展到 null-vector 之后、在 C++ tagged 粗 stencil 构建
  `multigrid.cu:3398` 处 `CUDA error 0002 "out of memory"`：正交化后
  旧 3.3 GiB null-vector 张量仍留在 PyTorch 缓存，与 blocked 副本
  同时占用。已改为 `flat_null=None; torch.cuda.empty_cache()` 释放到
  HIP 分配器后再建 stencil（作业 `131337356`）。
- **L48 MG 第三次崩溃（gauge H2D 竞态，已修）**：作业 `131337356`
  在 `_build_cuda_null_vectors` 的 `applyCloversQcu`（`make_clover_all`）
  处 HSA `Illegal_instruction`（PID 8897）；与 `_build_patch_clovers`
  已有修复同因：~382 MB gauge H2D 拷贝在 torch 默认流、Clover 内核在
  QCU 非阻塞流，缺少流同步。已在 `_build_cuda_null_vectors` 加
  `torch.cuda.synchronize(device)`；作业 `131339617` 已越过该处进入
  null-vector LOOP，但在 `multigrid.cu:3398` 再次 OOM：根因是
  `src_batch`/`schur_batch` 各按 `run_group * field` 分配，默认
  `--build-batch-size 32` 在 L48 patch（fine_odd 1.84M 格点，
  field=337.5 MiB）需要 2×32×337.5 MiB ≈ 21 GiB。脚本已改
  `--build-batch-size 4`（2.64 GiB），重提作业 `131340371`（PD）。
- **core dump 防护**：Slurm 的 task 启动会重置 rlimit，wrapper 的
  `ulimit -c 0` 不足；作业 `131337356`/`131339617` 又留下
  `core.8897`（5.4 GB）与 `core.13990`（5.6 GB），已删除（`/public`
  恢复到 34G/50G）。已在 `worker.py`、`solve_case.py`、
  `benchmark_quda_lime_mpi.py` 的 `main()` 入口设置
  `resource.setrlimit(resource.RLIMIT_CORE,(0,0))`。
- **L48 PyQCU `best_mg_c64` 最终成功（作业 `131340371`，grid [2,1,1,4]，
  `--build-batch-size 4`）**：**PASS，solve 0.7019 s（warmup 0.8980 s）/
  20 it（`bicgstab` tune 胜者 0.7013 s）/ 独立真残差 1.883e-07**；
  in_run_setup 152.81 s（null 38.38、stencil 50.03（其中 stencil_seconds
  35.96）、gauge_patch 93.04、clover_patch 9.71、lonv_exchange 15.10）。
  tune 候选：`bicgstab` 0.701、`fgmres-mu6-pre4` 0.795、`fgmres-mu8-pre4`
  1.058、`fgmres-mu6` 1.079、`fgmres-mu10` 1.125、`fgmres-mu8` 1.435、
  `fgmres-mu0` 1.667、`fgmres-mu16` 1.947、`fgmres-mu20` 2.105、
  `fgmres-mu24` 2.165、`fgmres-mu35` 2.655（均含 1 次 timed solve）。
  L48 c64 对比：QUDA `bicg_c64` **0.3601 s** 最快；PyQCU `bicg_c64`
  0.4147 s；QUDA MG 0.6485 s；PyQCU `best_mg_c64` 0.7019 s（比 QUDA MG
  慢 1.08×，比 PyQCU BiCG 慢 1.69×）。
- **L48 PyQCU `best_mg_c128` 最终成功（作业 `131342259`，grid [2,1,1,4]，
  `PYQCU_MG_COARSE_C64=1`、**不含 `PYQCU_MG_FINE64=1`**、batch 2）**：
  **PASS，solve 1.2977 s（warmup 1.2850 s）/ 24 it（`bicgstab` tune 胜者
  1.3140 s）/ 独立真残差 4.421e-09**；in_run_setup 160.05 s（null 37.91、
  stencil 59.18（stencil_seconds 44.43）、gauge_patch 91.22、clover_patch
  9.59、lonv_exchange 13.31）。tune 候选：`bicgstab` 1.314、`fgmres-mu8-pre4`
  1.589、`fgmres-mu6-pre4` 1.700、`fgmres-mu8` 1.759、`fgmres-mu6` 1.964、
  `fgmres-mu10` 2.195、`fgmres-mu0` 2.565、`fgmres-mu16` 2.853、
  `fgmres-mu20` 3.318、`fgmres-mu24` 3.681、`fgmres-mu35` 4.861。
  **配置差异**：`PYQCU_MG_FINE64=1`（c64 fine mirror ~2 GB）在 L48 16 GB
  DCU 上与 FGMRES tune（22 个 c128 向量 ~2.8 GB）不共存——作业
  `131341528` 在 `lattice_clover_multigrid.h:7137` OOM（batch 2 时）。
  因此 L48 c128 的 PyQCU MG 是“coarse_c64 only、无 fine64”口径。
  L48 c128 对比：QUDA 混合 BiCG **0.5969 s** 最快；QUDA MG n6 post8
  0.8190 s；PyQCU 均匀 BiCG 0.8720 s；PyQCU `best_mg_c128` 1.2977 s
  （比 QUDA 混合 BiCG 慢 2.17×、比 PyQCU 均匀 BiCG 慢 1.49×、比 QUDA MG
  慢 1.58×）；QUDA 均匀 double BiCG 2.1424 s。
- **L48 c128 batch 4 OOM 轨迹**：`131340371` c64 PASS 后 step 1 c128
  在 stencil 构建 OOM（c128 worker 持有 c128 gauge/source 多 ~0.47 GiB，
  batch4 余量不足）→ `131341528` batch2 通过 stencil 但在 FGMRES solve
  OOM（fine64 mirror）→ `131342259`（`USE_FINE64=0`）PASS。日志保留：
  `L48/r8_grid214/logs/run131340371_best_mg_c128_batch4_OOM.log`、
  `run131341528_best_mg_c128_fine64_fgmres_OOM.log`。
- L32 `raw×laplace` 格 COMPLETED：c64 最快 QUDA `bicg_c64` 0.1675 s
  vs PyQCU 0.2478 s（1.48×）；c128 最快 QUDA 混合 BiCG 0.2256 s vs
  PyQCU 均匀 0.5068 s（2.25×）；MG 成对 c64 PyQCU 0.2838 vs QUDA
  0.3210（PyQCU 1.13×），c128 PyQCU 1.4427 vs QUDA 0.3891（QUDA 3.71×）。
  PyQCU MG c128 tune 胜者 `fgmres-mu8-pre4`（1.3785 s）仅 6 外层迭代；
  L32 剩 3 个 stout 格由 `131336077` 完成（见下）。

**附加作业**：`131336625` = L24 ABBA 最佳对（COMPLETED 00:08:59，见下）；
`131342714` = L32 ABBA 最佳对（qcu `bicg_c64`/`bicg_c128` vs quda
`bicg_c64`/`bicg_c128_mixed`，2 cycles，1 节点 4 DCU/16 核，COMPLETED 00:11:54，见下）。


**L32 stout×point 格（作业 `131336077`，COMPLETED）：**

| side | config | dtype | 迭代 | 真残差 | setup（total） | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | **2000（max-iter）** | 1.489e-06 | — | 22.71 s | 147.45 s | report PASS，**严格门 FAIL** |
| qcu | `mg_best_c64`（tune `fgmres-mu6`） | c64 | 38 | 5.773e-07 | 128.07 s | **2.3289 s** | 237.83 s | PASS |
| quda | `bicg_c64` | c64 | 664 | 9.855e-07 | 3.99 s | 4.5907 s | 57.19 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 36 | 7.741e-07 | 13.55 s | 3.1138 s | 65.32 s | PASS |
| qcu | `bicg_c128` | c128 | 954 | 5.384e-09 | — | 13.87 s | 99.42 s | PASS |
| qcu | `mg_best_c128`（tune `fgmres-mu8`） | c128 | 47 | 5.061e-09 | 128.21 s | 7.1786 s | 432.01 s | PASS |
| quda | `bicg_c128_mixed` | c128 | 913 | 9.709e-09 | 2.36 s | 6.5059 s | 64.67 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 52 | 9.050e-09 | 11.71 s | **4.4670 s** | 71.08 s | PASS |

- L32 stout×point 条件数同样差：c64 均匀 BiCG PyQCU 2000 迭代未收敛
  （严格门 FAIL），QUDA 664 it / 4.5907 s；PyQCU MG **2.3289 s** 是该格
  最快（比 QUDA MG 3.1138 s 快 1.34×、比 QUDA BiCG 快 1.97×）；c128
  最快是 QUDA MG **4.4670 s**（比 PyQCU MG 7.1786 s 快 1.61×、比 QUDA
  混合 BiCG 6.5059 s 快 1.46×）。PyQCU MG setup 128 s（近奇异 null-vector
  构建），QUDA setup 11.7-13.6 s。L32 剩 `stout_wall`（已完成 001-006）
  与 `stout_laplace`。

**L32 stout×wall 格（作业 `131336077`，COMPLETED）：**

| side | config | dtype | 迭代 | 真残差 | setup（total） | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | **2000（max-iter）** | 1.510e-06 | — | 23.23 s | 134.56 s | report PASS，**严格门 FAIL** |
| qcu | `mg_best_c64` | c64 | 30 | 8.254e-07 | 128.43 s | **2.0737 s** | 262.73 s | PASS |
| quda | `bicg_c64` | c64 | 608 | 9.899e-07 | 2.71 s | 4.2123 s | 58.01 s | PASS |
| quda | `mg_n6_post8_c64` | c64 | 34 | 9.602e-07 | 9.88 s | 2.8135 s | 57.64 s | PASS |
| qcu | `bicg_c128` | c128 | 908 | 5.349e-09 | — | 13.20 s | 113.19 s | PASS |
| qcu | `mg_best_c128` | c128 | 45 | 5.701e-09 | 128.10 s | 6.9073 s | 469.81 s | PASS |
| quda | `bicg_c128_mixed` | c128 | 837 | 9.630e-09 | 2.00 s | 5.8055 s | 60.80 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 51 | 8.541e-09 | 10.37 s | **4.3866 s** | 65.49 s | PASS |

- L32 stout×wall：c64 PyQCU MG **2.0737 s** 最快（比 QUDA MG 2.8135 s
  快 1.36×，比 QUDA BiCG 4.2123 s 快 2.03×）；c128 QUDA MG **4.3866 s**
  最快（比 QUDA 混合 BiCG 5.8055 s 快 1.32×、比 PyQCU MG 6.9073 s 快
  1.57×、比 PyQCU BiCG 13.20 s 快 3.01×）。L32 仅剩
  `stout_laplace` 格（`131336077` 运行中）。

**L32 stout×laplace 格（作业 `131336077`，COMPLETED；L32 矩阵最后一格）：**

| side | config | dtype | 迭代 | 真残差 | setup（total） | solve median | 端到端 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---|
| qcu | `bicg_c64` | c64 | **2000（max-iter）** | 3.025e-05 | — | 22.08 s | 148.96 s | report PASS，**严格门 FAIL** |
| qcu | `mg_best_c64` | c64 | 42 | 2.450e-06 | 128.14 s | 2.4908 s | 247.76 s | report PASS，**严格门 FAIL** |
| quda | `bicg_c64` | c64 | **2000（max-iter）** | 1.335e-06 | 2.72 s | 15.66 s | 92.92 s | FAIL（严格门 FAIL） |
| quda | `mg_n6_post8_c64` | c64 | 76 | 1.305e-06 | 9.91 s | 5.6798 s | 65.32 s | FAIL（严格门 FAIL） |
| qcu | `bicg_c128` | c128 | 1109 | 9.656e-09 | — | 16.32 s | 106.54 s | PASS |
| qcu | `mg_best_c128` | c128 | 58 | 1.242e-08 | 128.80 s | 8.7449 s | 460.43 s | FAIL（严格门 FAIL） |
| quda | `bicg_c128_mixed` | c128 | 1045 | 9.907e-09 | 1.61 s | 7.3289 s | 62.59 s | PASS |
| quda | `mg_n6_post8_c128` | c128 | 60 | 9.347e-09 | 10.12 s | **5.0025 s** | 64.91 s | PASS |

- L32 stout×laplace：c64 两侧**无严格门通过档**（BiCG 2000 迭代；
  MG 真残差 PyQCU 2.450e-6 / QUDA 1.305e-6）；c128 通过者：QUDA MG
  **5.0025 s**（最快）、QUDA 混合 BiCG 7.3289 s、PyQCU 均匀 BiCG 16.32 s；
  PyQCU MG 8.7449 s 真残差 1.242e-8，严格门 FAIL（>1.05e-8）。
  L32 6 格矩阵（raw/stout × point/wall/laplace）全部完成。

**ABBA 交替对照（L24 raw LIME + point 源，作业 `131336625`，4-rank，warmup 1 / repeat 3）：**

| dtype | arm | 4 次 solve median 样本 | 中位 | 真残差 | 状态 |
|---|---|---|---:|---:|---|
| c64 | qcu `bicg_c64` | 0.1156, 0.1154, 0.1153, 0.1156 s | 0.11545 s | 2.098e-07 | PASS |
| c64 | quda `bicg_c64` | 0.0728, 0.0726, 0.0728, 0.0728 s | 0.0728 s | 5.569e-07 | PASS |
| c128 | qcu `bicg_c128` | 0.2086, 0.2097, 0.2087, 0.2088 s | 0.20875 s | 3.272e-09 | PASS |
| c128 | quda `bicg_c128_mixed` | 0.1366, 0.1084, 0.1086, 0.1085 s | 0.10845 s | 7.969e-09 | PASS |

- L24 ABBA c64 块（2 cycles × qcu/quda/quda/qcu）极稳定：QUDA/PyQCU =
  0.0728/0.11545 = **1.586×**（与单次 sweep 的 1.58× 一致）。
- c128 块：PyQCU 均匀 c128 4 次 0.2086–0.2097 s（极稳），QUDA 混合
  0.1084–0.1086 s（首个 0.1366 s 为开局异常/离群；样本 min/max 0.1066–
  0.1401）；中位比值 **1.92×**（所有 4 次均值 0.1155 → 1.81×）。
  ABBA 作业 `131336625` 完成（约 9 分钟）；结论与 sweep 一致，排除顺序/
  冷热偏差。

**ABBA L32（作业 `131342714`，4-rank，raw LIME + point 源，warmup 1 / repeat 2，COMPLETED 00:11:54）：**

| dtype | arm | 4 次 solve median 样本 | 中位 | 真残差 | 比值（QUDA/PyQCU） |
|---|---|---|---:|---:|---:|
| c64 | qcu `bicg_c64` | 0.2129, 0.2131, 0.2132, 0.2131 s | 0.2131 s | 2.702e-07 | — |
| c64 | quda `bicg_c64` | 0.1539, 0.1369, 0.1391, 0.1372 s | 0.1381 s | 6.826e-07 | **1.54×**（含首个 0.1539 均值比 1.49×） |
| c128 | qcu `bicg_c128` | 0.4472, 0.4463, 0.4489, 0.4491 s | 0.4480 s | 2.591e-09 | — |
| c128 | quda `bicg_c128_mixed` | 0.2058, 0.2060, 0.2336, 0.2254 s | 0.2157 s | 8.267e-09 | **2.08×**（前两次 0.2058/0.2060，后两次热/噪声偏慢） |

**1/2/4-rank 覆盖（2-rank 作业 `131343043`，2 DCU/2 task，raw point，COMPLETED 00:06:44）：**

| 格点 | dtype | PyQCU `bicg_c64`/`bicg_c128` | QUDA `bicg_c64`/`bicg_c128_mixed` | QUDA/PyQCU |
|---|---|---|---:|---:|
| L24×64 2-rank | c64 | 0.1594 s / 20 it / 2.075e-7 | 0.1193 s / 17 it / 5.477e-7 | 1.34× |
| L24×64 2-rank | c128 | 0.3108 s / 25 it / 3.272e-9 | 0.1820 s / 23 it / 7.970e-9 | 1.71× |
| L32×64 2-rank | c64 | 0.3134 s / 20 it / 2.820e-7 | 0.2551 s / 17 it / 6.822e-7 | 1.23× |
| L32×64 2-rank | c128 | 0.7166 s / 26 it / 2.591e-9 | 0.3691 s / 22 it / 8.267e-9 | 1.94× |

- 连同 1-rank（§6.1/§6.5）与 4-rank（§6.2.1/§6.6）覆盖了任务书要求的
  1/2/4 rank；2-rank 的 QUDA/PyQCU 比值与 4-rank 一致（c64 1.23–1.34×，
  c128 1.71–1.94×），无绑定异常（2-rank affinity 由 srun 逐 task 绑定）。

### 6.7 解向量级直接比对（2026-12-15 验收补验）

- **硬门（新增）**：对每个验证组的双方最快严格门通过配置对，保存 canonical
  `[spin,color,x,y,z,t]` 解并用 `refer/huzc/compare_solutions.py` 逐点比较：
  `relative_l2 = ||x_qcu - x_quda||_2 / ||x_qcu||_2 ≤ 1e-4 (c64) / ≤ 1e-6 (c128)`；
  同组其余候选对全部保留为诊断（工作簿 `is_best_pair=False`）。
  工具已接入 `bench_pyqcu_pyquda.py --solution-compare`（可按 `best` 或 `all`
  配对；`--delete-solutions` 在比较后删除大解文件），验证脚本为
  `refer/huzc/run_kunshan_solution_verify.sh` 与 `_l48.sh`；L24 1-rank 自旋基
  诊断见 `run_kunshan_solution_check.sh`。
- **PyQUDA venv 无 h5py**：QUDA 基准新增 `.npy` canonical 解输出
  （`benchmark_quda_lime_mpi.py --solution-output .../solution.npy`），
  `compare_solutions.py` 直接读取 `.npy`/`.h5`。
- **自旋基更正**：L24 1-rank raw point 默认（不加 `--spin-transform`）直接
  逐点比较：c64 `relative_l2=2.601e-6`（rel max `1.503e-7`，norm ratio
  `0.999999971`）、c128 `2.688e-8`（rel max `5.264e-10`，norm ratio
  `1.00000000005`）。因此当前 `solve_case.py` 与
  `benchmark_quda_lime_mpi.py`（PyQUDA 0.10.51/pyquda_utils + QUDA 1.1.0）
  输出同 spin 基 canonical 解；历史 `--spin-transform V` 反而给出
  `0.712`/`1.414`（见工作簿 `27_SpinBasisDiagnostic`）。已同步更正
  `skills/pyqcu-testing-pyquda/SKILL.md` 中过时的 spin 基/解向量表述。
- **结果**（全部验证组明细见工作簿 `26_SolutionComparison`；
  `is_best_pair` 标记各侧最快通过档）：

- **结果汇总（全部验证组）**：累计 103 个候选配置对，逐点达标 99/103；主验收配对各侧最快严格门通过配置共 36 对，**36/36 PASS**（c64 阈值 1e-4、c128 阈值 1e-6）。各验证组范围：

| 验证组 | dtype | 比较对 | PASS | best对 | best PASS | relative_l2 范围 | 容差 | job |
|---|---|---:|---:|---:|---:|---|---:|---|
| L24 r1 (direct check) | c128 | 1 | 1 | 1 | 1 | 2.688e-08–2.688e-08 | 1e-06 | 131398767 |
| L24 r1 (direct check) | c64 | 1 | 1 | 1 | 1 | 2.601e-06–2.601e-06 | 1e-04 | 131398767 |
| L24 r2 | c128 | 1 | 1 | 1 | 1 | 2.688e-08–2.688e-08 | 1e-06 | 131404417 |
| L24 r2 | c64 | 1 | 1 | 1 | 1 | 1.505e-06–1.505e-06 | 1e-04 | 131404417 |
| L24 r4 core | c128 | 4 | 4 | 1 | 1 | 1.017e-08–2.862e-08 | 1e-06 | 131403971 |
| L24 r4 core | c64 | 4 | 4 | 1 | 1 | 5.074e-07–1.663e-06 | 1e-04 | 131403971 |
| L24 raw_laplace | c128 | 2 | 2 | 1 | 1 | 2.849e-09–3.607e-09 | 1e-06 | 131404431 |
| L24 raw_laplace | c64 | 4 | 4 | 1 | 1 | 4.917e-07–1.153e-06 | 1e-04 | 131404431 |
| L24 raw_point | c128 | 4 | 4 | 1 | 1 | 1.251e-08–2.934e-08 | 1e-06 | 131404431 |
| L24 raw_point | c64 | 4 | 4 | 1 | 1 | 5.074e-07–1.663e-06 | 1e-04 | 131404431 |
| L24 raw_wall | c128 | 4 | 4 | 1 | 1 | 9.346e-09–2.138e-08 | 1e-06 | 131404431 |
| L24 raw_wall | c64 | 4 | 4 | 1 | 1 | 5.722e-07–1.134e-06 | 1e-04 | 131404431 |
| L24 stout_laplace | c128 | 2 | 2 | 1 | 1 | 2.707e-08–4.918e-08 | 1e-06 | 131421643 |
| L24 stout_point | c128 | 4 | 4 | 1 | 1 | 3.376e-07–5.951e-07 | 1e-06 | 131406137 |
| L24 stout_point | c64 | 4 | 4 | 1 | 1 | 5.053e-05–8.345e-05 | 1e-04 | 131406137 |
| L24 stout_wall | c128 | 4 | 4 | 1 | 1 | 2.770e-07–7.728e-07 | 1e-06 | 131406137 |
| L24 stout_wall | c64 | 2 | 2 | 1 | 1 | 4.750e-05–5.072e-05 | 1e-04 | 131406137 |
| L32 r2 | c128 | 1 | 1 | 1 | 1 | 2.370e-08–2.370e-08 | 1e-06 | 131404417 |
| L32 r2 | c64 | 1 | 1 | 1 | 1 | 2.007e-06–2.007e-06 | 1e-04 | 131404417 |
| L32 r4 core | c128 | 4 | 4 | 1 | 1 | 1.235e-08–2.968e-08 | 1e-06 | 131404394 |
| L32 r4 core | c64 | 4 | 4 | 1 | 1 | 7.154e-07–2.335e-06 | 1e-04 | 131404394 |
| L32 raw_laplace | c128 | 4 | 4 | 1 | 1 | 9.706e-10–8.691e-09 | 1e-06 | 131415938 |
| L32 raw_laplace | c64 | 4 | 4 | 1 | 1 | 2.323e-07–8.573e-07 | 1e-04 | 131415938 |
| L32 raw_point | c128 | 4 | 4 | 1 | 1 | 1.230e-08–2.968e-08 | 1e-06 | 131412024 |
| L32 raw_point | c64 | 4 | 4 | 1 | 1 | 7.154e-07–2.335e-06 | 1e-04 | 131412024 |
| L32 raw_wall | c128 | 4 | 4 | 1 | 1 | 1.269e-08–2.304e-08 | 1e-06 | 131413725 |
| L32 raw_wall | c64 | 4 | 4 | 1 | 1 | 6.274e-07–1.790e-06 | 1e-04 | 131413725 |
| L32 stout_laplace | c128 | 2 | 2 | 1 | 1 | 7.821e-08–1.078e-07 | 1e-06 | 131407052 |
| L32 stout_point | c128 | 4 | 4 | 1 | 1 | 5.003e-07–8.232e-07 | 1e-06 | 131407052 |
| L32 stout_point | c64 | 2 | 1 | 1 | 1 | 7.453e-05–1.628e-04 | 1e-04 | 131407052 |
| L32 stout_wall | c128 | 4 | 2 | 1 | 1 | 5.813e-07–1.372e-06 | 1e-06 | 131407052 |
| L32 stout_wall | c64 | 2 | 1 | 1 | 1 | 8.932e-05–1.152e-04 | 1e-04 | 131407052 |
| L48 (bicg) | c128 | 2 | 2 | 1 | 1 | 6.874e-09–6.878e-09 | 1e-06 | 131420859 |
| L48 (bicg) | c64 | 1 | 1 | 1 | 1 | 3.075e-06–3.075e-06 | 1e-04 | 131420859 |
| L48 (mg) | c128 | 1 | 1 | 1 | 1 | 1.761e-08–1.761e-08 | 1e-06 | 131429478 |
| L48 (mg) | c64 | 1 | 1 | 1 | 1 | 5.123e-07–5.123e-07 | 1e-04 | 131429478 |

- **非 best 诊断超阈行（保留为跨求解器诊断，不替代主验收配对）**：
  - L32 stout_point c64 `mg_best_c64` vs `bicg_c64`：relative_l2 `1.628e-04` > 容差 `1e-04`（非 best 诊断对，job 131407052）
  - L32 stout_wall c128 `bicg_c128` vs `mg_n6_post8_c128`：relative_l2 `1.015e-06` > 容差 `1e-06`（非 best 诊断对，job 131407052）
  - L32 stout_wall c128 `mg_best_c128` vs `bicg_c128_mixed`：relative_l2 `1.372e-06` > 容差 `1e-06`（非 best 诊断对，job 131407052）
  - L32 stout_wall c64 `mg_best_c64` vs `bicg_c64`：relative_l2 `1.152e-04` > 容差 `1e-04`（非 best 诊断对，job 131407052）
- **严格真残差门未通过/缺失臂（按硬门不进入 26 表，也不参与 best 选择）**：
  - L24 raw_laplace job 131404431 qcu `mg_best_c128` c128: status=FAIL, true_res=1.019e-08, converged=False
  - L24 stout_wall job 131406137 qcu `bicg_c64` c64: status=PASS, true_res=2.061e-06, converged=True；报告 status=PASS 但独立真残差超过 1.05×tol
  - L32 stout_laplace job 131407052 qcu `bicg_c64` c64: status=PASS, true_res=3.025e-05, converged=True；报告 status=PASS 但独立真残差超过 1.05×tol
  - L32 stout_laplace job 131407052 quda `bicg_c64` c64: status=FAIL, true_res=1.335e-06, converged=False
  - L32 stout_laplace job 131407052 qcu `mg_best_c64` c64: status=PASS, true_res=2.450e-06, converged=True；报告 status=PASS 但独立真残差超过 1.05×tol
  - L32 stout_laplace job 131407052 quda `mg_n6_post8_c64` c64: status=FAIL, true_res=1.305e-06, converged=False
  - L32 stout_laplace job 131407052 qcu `mg_best_c128` c128: status=FAIL, true_res=1.233e-08, converged=False
  - L32 stout_point job 131407052 qcu `bicg_c64` c64: status=PASS, true_res=1.489e-06, converged=True；报告 status=PASS 但独立真残差超过 1.05×tol
  - L32 stout_wall job 131407052 qcu `bicg_c64` c64: status=PASS, true_res=1.510e-06, converged=True；报告 status=PASS 但独立真残差超过 1.05×tol

- **补跑与归档说明**：L24 `stout_laplace` 原作业 `131406137` 的 c64 严格门
  失败（c64 真残差 1.44e-6–2.37e-5）与 QUDA MG c128 因 `srun` allocation
  socket timeout 缺报保留在原 summary 归档
  `data/tmp/kunshan-bench/L24/r4/solution_verify/matrix/stout_laplace/summary_131406137_original.json`；
  2026-12-15 定向补跑 `131421643`（`QCONFIG=bicg_c128`,
  `DCONFIG=bicg_c128_mixed,mg_n6_post8_c128`）补齐 c128 臂；补跑后旧 c64
  臂不在新 summary 中，故上表只列 c128 验证对。L32 `stout_point`/`stout_wall`
  的 4 个非 best 诊断对略超阈（见上），所有 best 对通过。L48 分组验证
  `131420859`（bicg 组 3/3 PASS）与 `131429478`（mg 组 2/2 PASS）的结果见
  上表/工作簿 `26_SolutionComparison`。


### 6.8 AC9R full-build QUDA 对照（2026-12-16，QUDA tune-off 历史）

> **⚠ 口径限定**：本节 2026-12-16 AC9R QUDA 运行是 `QUDA_ENABLE_TUNING=0`
> tune-off（full 构建，非满血 tuned）；数值仅作历史复现，不作“满血 tuned QUDA”
> 结论。对齐满血 tuned QUDA 重测主数据见 §6.10.1 / `logs/v202612170615.txt`（v3 第三次纠正主数据见 `logs/v202612172050.txt`，v2 qcu MG 行因 in-run null-builder 别名 bug 作废）。

按本表 Kunshan 满血配置（§2）在 AC9R（DTK 25.04.2、Z100SM/gfx906）单独构建并
安装 full-build QUDA 库（本节 tune-off；源码 `af7e15080` + 3 个 Kunshan HIP 补丁；`libquda.so`
sha256 `0ef07a6031e43d877d12a3bc3fcb380cb549cf9a47d940d7b26b4e47b4f33dc1`）
与链接该库的 PyQUDA 0.10.54 扩展后，用同一 L24×64 raw LIME、point 源、
t=−1 输入复测（作业 75878201 1-rank / 75878245 4-rank；`QUDA_ENABLE_TUNING=0`；
warmup 1 / repeat 2）。结果全部 PASS：

| rank | 配置 | AC9R solve median | AC9R 迭代 / 真残差 | Kunshan stab75 参考（median / it / 真残差） |
|---:|---|---:|---|---|
| 1 | c64 BiCGStab | 0.178038 s | 18 / 6.291e-07 | 0.184175 s / 17 / 8.206e-07 |
| 1 | c128 BiCGStab | 0.624315 s | 22 / 9.880e-09 | 1.113742 s / 23 / 7.970e-09 |
| 1 | c64 MG n6 post8 | 0.338749 s | 4 / 3.991e-07 | 0.359178 s / 4 / 1.391e-07 |
| 1 | c128 MG n6 post8 | 0.552502 s | 6 / 6.295e-10 | 0.460601 s / 5 / 3.227e-09（混合精度口径） |
| 4 | c64 BiCGStab | 0.066855 s | 17 / 9.083e-07 | 0.0727 s / 17 / 5.569e-07 |
| 4 | c128 mixed BiCGStab（`--sloppy-precision single`） | 0.093492 s | 22 / 9.882e-09 | 0.1100 s / 23 / 7.969e-09 |
| 4 | c64 MG n6 post8 | 0.132218 s | 4 / 3.972e-07 | 0.1470 s / 4 / 1.432e-07 |
| 4 | c128 MG n6 post8 | 0.206646 s | 6 / 6.295e-10 | 0.1794 s / 5 / 3.227e-09 |

- 口径：AC9R 与 Kunshan 为独立构建/运行环境（DTK 25.04.2 vs 25.04.4），
  迭代数/残差/墙钟只作同配置复现对照，不作逐位一致或跨机加速结论；
  残差均在各自容差内（c64 1e-6、c128 1e-8）。AC9R c128 MG 行为均匀 c128
  配置，Kunshan 1-rank 参考行是混合精度口径，行含义差异已标注。
- AC9R 侧 `c128_bicg_mixed` 是 QUDA standalone BiCGStab 混合精度
  （`--sloppy-precision single`），与 Legacy-MG `run_mixed()` 不同类；
  I31 更正后的口径同样适用。
- 完整构建与复现命令见 `logs/v202612160545.txt` 与
  `skills/pyqcu-env-ac9r/references/quda-build.md` §13。

### 6.9 AC9R：5 缺口场景 cuda-qcu vs full-build QUDA 与优化后对照（2026-12-16，QUDA tune-off 历史）

> **⚠ 2026-12-17 复检口径更正**：本节所有 QUDA 数值（standalone、MG）均为
> `QUDA_ENABLE_TUNING=0` tune-off 历史数据；其下旧 MG 行还使用 small-E 固定
> 配置，不是对齐 `mg_best`。本节“15 项全部快于满血 QUDA”与“MG 小 E 优化”
> 结论**已作废**，不得再作为最佳配置 / 满血 tuned QUDA 结论；对齐 `mg_best` +
> 满血 tuned QUDA 的主数据（2026-12-17 PM 纠正：max-iter 5000、smallE 剔除、
> 130 行、含精确配置/真残差/真迭代）见 §6.10.1 与纠正日志/aligned 工作簿 v3
> （2026-12-17 晚第三次纠正：v2 qcu MG 行因 in-run null-builder 别名 bug 作废，
> 详见 `logs/v202612172050.txt`）。
> 对齐 standalone 计数与 MG 详见 §6.10.1（旧 156 行数据仅历史）。

`28_QCU_MixedPrecision_BiCGStab` 的 5 个多 rank standalone G40 缺口场景
（raw point，L24 r2/r4、L32 r2/r4、L48 r8）在 AC9R 上以同一 raw LIME、
同一 point 源（L48 源 sha 与 `03_Inputs` 一致）、mass −0.277、
csw 1.160920226、t-boundary −1、warmup 1/repeat 3 实测 cuda-qcu 与满血
QUDA（`~/quda-build/quda-install-full/lib/libquda.so` sha256
`0ef07a60…`，全部 json `libquda.sha256` 一致；与 Kunshan stab75 差异
0–20% 且方向不一致，迭代数同量级，无不完整迹象）。cuda-qcu 最终库
sha256 `d48247b2…`（在 `5e13ac8e…` 的 halo staging copy-stream 重叠之上增加
大格点双精度 full 的对称 odd-Schur 默认；全部 5 场景于 2026-12-17 以该库复测，
作业 75961846 / 75954769 / 75954764），quick gate 30/30 PASS。完整记录见
`logs/v202612161952.txt`、`logs/v202612162210.txt` 与
`logs/v202612170154.txt`。

**最终实测（AC9R，solve steady median 秒；括号内 qcu/quda 比值）**：

| 场景 | ranks | qcu full c128 | qcu mixed c128 | qcu c64 | QUDA full c128 | QUDA mixed c128 | QUDA c64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L24 r2 [1,1,1,2] | 2 | 0.20302 (0.593) | 0.12087 (0.805) | 0.08579 (0.808) | 0.34245 | 0.15016 | 0.10619 |
| L24 r4 [1,1,1,4] | 4 | 0.11341 (0.597) | 0.07983 (0.862) | 0.05637 (0.847) | 0.19015 | 0.09267 | 0.06659 |
| L32 r2 [1,1,1,2] | 2 | 0.43073 (0.561) | 0.26548 (0.838) | 0.18884 (0.801) | 0.76763 | 0.31699 | 0.23582 |
| L32 r4 [1,1,1,4] | 4 | 0.25841 (0.637) | 0.14691 (0.821) | 0.10646 (0.790) | 0.40583 | 0.17895 | 0.13478 |
| L48 r8 [2,1,1,4] | 8 | 1.23849 (0.872) | 0.73474 (0.920) | 0.46163 (0.867) | 1.42010 | 0.79892 | 0.53265 |

- 上表为最终库 `d48247b2…` 在 2026-12-17 的复测（r2 作业 75961846、r4 作业
  75954769、L48 作业 75954764；mixed/c64 与 full 同批，raw point 同一输入）。
  全部 PASS，独立真残差：qcu c128 2.4–9.0e-9、c64 5.2–8.8e-7；QUDA
  c128 9.0–9.6e-9、c64 7.5–9.1e-7。迭代数 qcu final full
  23/23/22/22/23、mixed 24/24/22/22/24、c64 17/17/17/17/16；QUDA
  22/22/22/22/22、22/22/22/22/22、17/17/18/18/17。
- **优化前基线**（cuda-qcu 库 `ab2c7c2a…`）5 场景混合 BiCGStab 0.243 /
  0.198 / 0.639 / 0.422 / 1.511 s，比 QUDA mixed 慢 1.62–2.36×；均匀
  c128 比 QUDA 均匀慢 1.10–1.35×。**优化后**（最终库 `d48247b2…`，含
  `5e13ac8e…` 的 halo/算术优化及大格点双精度 full 对称 odd-Schur 默认）
  15 项对照当时 tune-off QUDA 为 cuda-qcu 领先：full **1.15–1.78×**、
  G40 mixed **1.09–1.24×**、c64 **1.15–1.27×**（该 15 项是对 tune-off 历史的
  结果，不是对满血 tuned QUDA；对齐 tuned 重测见 §6.10.1）；qcu mixed 相对自身 full 快
  1.42–1.76×（QUDA mixed 相对 full 快 1.78–2.42×）。L48 r8 c128 full 原
  even-even 为 26 it / 1.38025 s（1.03× 弱项）；2026-12-17 在“本地奇偶体积
  ≥600000、double、非 mixed”条件下默认切换对称 odd-Schur（原
  `EVEN=0` 语义，显式 `PYQCU_CLOVER_BISTABCG_EVEN=1/0` 可覆盖）后为 23 it /
  1.23849 s / 真残差 4.431e-9 → 相对 QUDA 1.42010 s **1.15×**；L24/L32 全
  模式与 L48 mixed/c64 保持 even-even（残差逐位不变，L32 r2/r4 与 L48 mixed
  实测 EVEN=0 更慢，阈值 524288<600000<=663552）。
- **大格点双精度 full 的预条件默认（2026-12-17，`lattice_clover_bistabcg.h`）**：
  EVEN=0 实测 L48 r8 c128 full 23 it / 1.22428 s（c64 17 it / 0.48851 s 更慢），
  L24/L32（r2/r4）与 L48 mixed 均持平或更慢；故只在 `lat_4dim >= 600000`、
  `T=double`、非 mixed 且 env 未显式设置时默认奇数对称预条件。新库
  `d48247b2…` 默认路径验证：L48 full 23 it / 1.23849 s / 4.431e-9（QUDA
  1.42010 s → 1.15×）；L48 mixed 24 it / 0.73474 s、c64 16 it / 0.46163 s
  与旧一致；L24/L32 r4 三模式迭代与真残差逐位同旧；quick gate 30/30 PASS。
  2026-12-17 又用该最终库复测全部 5 场景（作业 75961846 / 75954769 / 75954764），
  表中全部 qcu 数值为这批复测；L24/L32 r4 与 L48 mixed/c64 的时间差为 1–3%
  运行噪声（迭代/残差不变）。证据 `logs/v202612170154.txt`。
- **halo staging 重叠（2026-12-16，`lattice_wilson_dslash.h`）**：多 rank
  fast path 把 D2H/H2D staging 移到 copy stream（`stream_dims[0]` + 线程
  缓存事件），与 inside kernel / MPI 重叠；主 stream 顺序与算术不变（迭代数
  与真残差逐位一致）。L24/L32 r4 提速：standalone full −14%、mixed −8~
  −15%、c64 −7~−14%；MG c128 L24 −12.8%、L32 −11.6%。L48（跨 4 节点）
  网络主导，收益 ≈0（full +1.5% 属噪声，迭代/残差不变）。
- **CUDA-QCU 优化项**（工作区 14 个 C++ 文件，随本批提交）：even-even
  对称预条件（QUDA `QUDA_MATPC_EVEN_EVEN` 对齐，`PYQCU_CLOVER_BISTABCG_SYMMETRIC`）、
  Hermitian 压缩 block-diagonal Clover 存储（`_LAT_COMPACT_SCSC_ 36`，
  `PYQCU_CLOVER_COMPACT`）、混合求解镜像工作区缓存 `MixedMirrorWorkspace`
  与配对 dot、混合路径 c128 逐迭代解累加（`bistabcg_give_r_x_mixed`）、
  融合 Wilson-Clover 内核、cublas bypass（`QcuBypassCublasHandle`，
  默认开启，`PYQCU_NATIVE_CUBLAS` 回退）、`_BLOCK_SIZE_ 256`。
- **MG 对照（AC9R raw point，solve median；full-build tune-off QUDA MG n6 post8 vs
  cuda-qcu Legacy-MG，`solve_case.py`）**：
  - full-build（tune-off 历史）QUDA MG 三档已补齐（同 raw LIME/point 源，warmup 1/repeat 2）：
    L24 r4 c64 0.13222 s (4 it) / c128 0.20665 s (6 it)；L32 r4 0.25550 s
    (4 it) / 0.40577 s (6 it)；L48 r8（grid [2,1,1,4]）0.87348 s (4 it) /
    1.51990 s (6 it)；全部 PASS（c64 真残差 <1e-6、c128 <1e-8）。
  - **Legacy-MG FGMRES 生产 outer 参数精调（2026-12-16 E12/E8 阶段，全部
    PASS；共同参数 `--outer fgmres --smoother mr --mu-pre 2 --mu-post 12
    --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 1 --coarse-tol-factor
    1e9 --restart 5`，以下为小 E 优化前记录）**：
    - L24 r4：默认 mu6 0.42575 s/9 it；`mu_pre=2/mu_post=12`+E16 cmi8
      0.27374 s/4 it；最终（含 halo 重叠，库 5e13ac8e）**c128 E8 4 it /
      0.19996 s / 3.465e-9 / setup 4.009 s**（E12 等 E8 前 0.22929 s）→
      比 QUDA 0.20665 s 快 **1.03×**；**c64 E12 3 it / 0.10341 s / setup
      2.691 s** → 比 QUDA 0.13222 s 快 **1.28×**。
    - L32 r4：c128 **E12 4 it / 0.45894 s / 3.302e-9 / setup 16.537 s**
      （E20 cmi1 0.55135 s，重叠前 0.51909 s）→ QUDA 0.40577 s 快 1.13×；
      c64 **E12 3 it / 0.20793 s / setup 6.386 s** → 比 QUDA 0.25550 s
      快 **1.23×**。
    - L48 r8（直读输入 + 最小 batch；c128 `PYQCU_MG_COARSE_C64=1`）：
      c128 **E12 4 it / 1.79144 s / setup 39.345 s** → QUDA 1.51990 s
      快 1.18×；c64 **E12 3 it / 0.78127 s**（快 1.12×；bicgstab cmi1
      0.67580 s → 1.29×）。L48 重叠无收益（跨节点网络主导）。
    - 扫描要点：coarse-max-iter 8→1 省 coarse_solve（0.274→0.238 s，E16）；
      E24 崩坏 69 it；E16 在 L32 FGMRES 上 c64/c128 均 VMFault（rc=134，
      `PYQCU_MG_SETUP_SYNC_ALLOC=1` 无效），E8 c64 FAIL（c128 E8 可用）、
      E12 在 L24/L32/L48 均稳定；FINE64/混合层级、restart、chebyshev、
      nv4/nv5/nv-tol/nv-solve-atol 收紧、grid 4442/2222 均无增益。
    - 历史弃用 `outer bicgstab`（deflate 起点 1 V-cycle + fine-only
      BiCGStab(2)，仅消融；与 Kunshan 工作簿 tune 候选 `bicgstab` 同口径）：
      L24 r4 c64 0.10304 s（20 it）/ c128 0.19130 s（25 it）→ 比 QUDA 快
      1.28×/1.08×；L32 r4 c64 0.20184 s（1.27×）、c128 0.42018 s（QUDA
      快 1.03×）；L48 r8 c64 cmi1 0.67144 s（1.30×）、c128 2.38609 s
      （QUDA 快 1.57×）。
    - 工程边界：c128 默认 batch 33 在 L32 tagged stencil setup CUDA OOM
      （`--build-batch-size 4`）；L48 默认输入/较大 batch 在 16 GB DCU
      in-run setup OOM（c64 batch 4 HSA 资源耗尽；c128 null-vector 转换需
      5.27 GiB 时仅余 3.34 GiB），直读输入（`--gauge-direct --gauge-sha256
      … --source-direct`）+ batch 2/1 后通过。
  - raw point 上双方各自最佳求解器均为 standalone 混合 BiCGStab
    （0.07983 vs 0.09267，L24 r4 最终库复测）；stout 近奇异矩阵仍为 Kunshan
    数据（c64 MG PyQCU 领先 1.25–1.36×，c128 互有胜负）。
- **后续优化尝试（2026-12-16 晚，全部回退；详见 `logs/v202612162330.txt`）**：
  在最终库 `5e13ac8e…` 之上继续尝试 (1) 多 rank dslash + Clover epilogue
  融合（L24 r4 full/mixed/c64 墙钟 +94%/+45%/+52%，gfx906 局部旋量数组溢出
  208 B private stack）；(2) MG fine Clover compact 绑定（收益 −2%~+0.3%
  噪声级，c64 真残差漂移 13%，L48 +764 MB）；(3) BiCGStab 真残差核验及
  预触发因子 4/16/64（迭代数不变，仅增 0.2–4.8% 开销）；(4) 显存池评估
  （standalone steady 无分配 ≈0；MG init/end 1.5–4.1 ms，池化/持久化上限
  0.6–4%；探针实测 `cudaMemPool` ReleaseThreshold=8 GiB 仅把 7×21 MiB
  alloc/free 从 0.382 降到 0.058 ms/cycle，省 0.32 ms <0.5%；建议优先持久化
  MG workspace）。均未改变上述 AC9R 对照数字。
- **2026-12-17 小 E 优化（**其他配置，非对齐 mg_best；下述 QUDA 为 tune-off 旧值**；库仍 `5e13ac8e…`，无代码改动，
  仅 `--dof 12 E` 配置；证据 `logs/v202612170057.txt`）**：
  共同参数同 `p2m12 + coarse-max-iter 1 + cmi1 + fgmres/MR/grid 4444/nv3/
  restart 5`，对 L24/L32 扫描 E 发现更小 E 迭代数不变而 setup/周期大幅下降：
  - L24 r4 c64 **E2** 3 it / **0.09769 s**（复测 0.09867 s）/ setup 0.878 s，
    真残差 4.20e-7 → 比 QUDA 0.13222 s 快 **1.35×**（复测 1.34×）；
    c128 **E1** 4 it / **0.18589 s**（复测 0.18798 s）/ setup 1.271 s，
    真残差 4.23e-9 → 比 QUDA 0.20665 s 快 **1.11×**（复测 1.10×）。
  - L32 r4 c64 **E1** 3 it / **0.17880 s**（复测 0.17673 s）/ setup 1.518 s，
    真残差 3.27e-7 → 比 QUDA 0.25550 s 快 **1.43×**（复测 1.45×）；
    c128 **E1** 4 it / **0.40491 s**（复测 0.40635 s）/ setup 2.787 s，
    真残差 4.35e-9 → 与 QUDA 0.40577 s **持平（1.00×，样本误差内，不宣称超越）**。
  - L48 r8：小 E 粗空间不足（c128 E1–E10 均 8 it / 4.49–4.79 s；c64 E1/E2
    7 it / 2.35–2.40 s），维持 c128 **E12 4 it / 1.79144 s**（QUDA 1.51990 s
    快 1.18×）、c64 **E12 0.78127 s（1.12×）/ bicgstab cmi1 0.67580 s（1.29×）**。
  - 边界：L32 c64 E4 触发 DTK VMFault（rc=134），生产用 E1；L24 c64 E4 正常。
    相对旧 E12/E8：L24/L32 c128 −7.0%/−11.8%，L24/L32 c64 −5.5%/−14.0%，
    setup 降 55–90%（如 L32 c128 16.54→2.79 s、L24 c128 4.01→1.27 s）。
- 口径与限制：AC9R（DTK 25.04.2、Z100SM/gfx906）与 Kunshan（DTK 25.04.4）
  为独立环境，墙钟不逐位可比；双方同实例同输入、同容差（c128 1e-8、
  c64 1e-6）、独立真残差门 PASS 才计入。工作簿 sheet 28 的 5 行已替换为
  AC9R 实测（详见 `docs/kunshan_pyquda_pyqucu_measurements-xlsx.md`）。

### 6.10 AC9R 6 格实测矩阵补充（2026-12-17，raw/stout × point/wall/laplace-eigen；历史 small-E/tune-off 记录，对齐主数据见 §6.10.1）

为与 Kunshan 6 格矩阵对齐并补足"比 stab74 更完整"的 AC9R 实测，AC9R 上以
raw/stout LIME 与 point/wall/laplace-eigen 源完成 L24/L32 的 5 个缺失 cell
（raw_wall、raw_laplace、stout_point、stout_wall、stout_laplace；raw_point 仍
见 §6.9 / 工作簿 sheet 28），每 cell 10 档：cuda-qcu 与 full-build QUDA（该节 tune-off）的
c64 / c128 full / c128 mixed standalone + 两边 level-2 Legacy MG c64/c128。
4 个 MPI rank（grid `1 1 1 4`），mass -0.277、csw 1.160920226、t-boundary -1，
cuda-qcu 库 `d48247b2…`、QUDA full-build 库 `0ef07a60…`（本节为
`QUDA_ENABLE_TUNING=0` tune-off 历史）；qcu MG 用小 E 固定配置
（L24 c64 E2 / c128 E1，L32 c64/c128 E1），QUDA MG 用 nvec 6/post 8。
完整 100 行表、逐 cell 比值、输入 sha256、严格门与资源台账见
`logs/v202612170320.txt`（原始 JSON 在
`~/.claude/jobs/beffeee9/tmp/ac9r-compare/ac9r-matrix-results/`）。

**standalone 墙钟 qcu/quda（<1 表示 cuda-qcu 更快；括号为迭代数 qcu/QUDA）**：

| lattice | cell | c64 | c128 full | c128 mixed |
|---|---|---:|---:|---:|
| L24 | raw_wall | 0.881 (17/16) | 0.583 (23/23) | 0.841 (24/23) |
| L24 | raw_laplace | 0.849 (19/18) | 0.541 (25/27)† | 0.762 (26/27)† |
| L24 | stout_point | 0.828 (425/460) | 0.642 (640/611) | 0.979 (652/612) |
| L24 | stout_wall | 0.900 (489/488) | 0.579 (640/678) | 0.893 (666/688) |
| L24 | stout_laplace | 0.486 (573/970)‡ | 0.593 (747/770)‡ | 0.899 (766/784)‡ |
| L32 | raw_wall | 0.875 (18/17) | 0.656 (24/22) | 0.947 (26/22) |
| L32 | raw_laplace | 0.857 (19/19) | 0.614 (25/26) | 0.817 (26/26) |
| L32 | stout_point | 0.920 (605/645) | 0.719 (895/827) | 1.068 (916/838) |
| L32 | stout_wall | 0.971 (602/605) | 0.672 (830/835) | 0.959 (838/857) |
| L32 | stout_laplace | 0.735 (787/1000)‡ | 0.686 (1000/1000)‡ | 0.981 (1000/1000)‡ |

- †：qcu c128 full/mixed 的原生求解收敛（`native_converged=true`），但独立真残差
  1.039e-8 / 1.052e-8 略高于 1e-8 验收门，报告 status=FAIL；墙钟仅供观察。
- ‡：stout 1×0.125 在 mass -0.277 下近奇异（与 Kunshan 工作簿同一结论）：
  L24 stout_laplace qcu c128 full/mixed 残差 1.11e-8/1.077e-8 FAIL；L32
  stout_laplace 双方 standalone c128 均 max-iter 1000 FAIL（qcu c64 报告 PASS
  但残差 1.57e-5 未过严格门；QUDA c64 亦 max-iter FAIL）。
- 除 L32 stout_point mixed（qcu 慢 6.8%）外，cuda-qcu standalone 在其余 29 项
  配对墙钟均快于**该节 tune-off QUDA**（不能作满血 tuned 结论；对齐 tuned
  重测见 §6.10.1，结论翻转）；stout 近奇异 cell 上 c64 领先幅度最大，但部分
  c64 残差落在 1.05e-6 严格门之外（runner 报告 PASS 用 dtype floor；严格门统计
  见日志）。

> **⚠ 上表 §6.10 旧 MG 数据错误（2026-12-17 复检发现）**：本节旧 6 格矩阵
> 的 cuda-qcu MG 列是 **small-E 固定配置**（`E1/E2` FGMRES p2m12 cmi1，未逐格
> `--tune-solver`，非 `mg_best`），QUDA 列是 **tune-off**（`QUDA_ENABLE_TUNING=0`）。
> 它们不是“cuda-qcu 最佳配置 vs 满血 tuned QUDA”的对照，旧 MG 表的“qcu MG
> 快/慢/FAIL”结论不得再引用为 MG 最佳结论；仅保留为其他配置数据。对齐 best
> 配置与 tuned QUDA 的重测结果/协议见 `logs/v202612170615.txt` 与后续更新。
> standalone 表的 QCu 配置虽是最新库 c64/full/mixed，但 QUDA 同样是 tune-off，
> 因此 standalone 比值也只能作为“其他配置历史”，不能作满血 tuned QUDA 结论；
> 对齐 tuned QUDA 重测见 §6.10.1（standalone 结论翻转）。

**MG（qcu/QUDA 时间比；qcu 状态/QUDA 状态）**：

| lattice | cell | c64 ratio (status) | c128 ratio (status) |
|---|---|---:|---:|
| L24 | raw_wall | 0.752 PASS/PASS | 0.870 PASS/PASS |
| L24 | raw_laplace | 0.755 PASS/PASS | 1.095 PASS/PASS |
| L24 | stout_point | 0.645 PASS/PASS | 0.841 FAIL/PASS |
| L24 | stout_wall | 0.564 PASS/PASS | 0.738 FAIL/PASS |
| L24 | stout_laplace | 0.451 PASS/PASS | 0.627 FAIL/PASS |
| L32 | raw_wall | 0.720 PASS/PASS | 1.304 PASS/PASS |
| L32 | raw_laplace | 0.743 PASS/PASS | 1.252 PASS/PASS |
| L32 | stout_point | 0.681 PASS/PASS | 0.675 FAIL/PASS |
| L32 | stout_wall | 0.649 PASS/PASS | 0.645 FAIL/PASS |
| L32 | stout_laplace | 0.317 PASS/FAIL | 0.512 FAIL/PASS |

- **以下 MG 分析仅针对本节旧 small-E/tune-off 数据，不是对齐 best 结论（见 §6.10.1）**。
- raw wall/laplace 上 qcu MG c128 4–5 it PASS（L24 墙钟快于 QUDA，L32 慢
  1.25–1.30×）；stout 近奇异 cell 上 qcu MG c128 全部 FAIL（1000 it；FGMRES
  自适应门因预条件效果不足而禁用预条件），而 QUDA MG c128 全部 PASS；qcu MG
  c64 全部 runner PASS 且在 stout 上墙钟更快，但多数跑到 ~600–1000 it，L32
  stout_point/laplace 残差未过严格门（2.0e-6 / 1.86e-5）。这确认 MG c128 在
  近奇异 stout 场景是 cuda-qcu 的剩余弱项，不作为 PASS 宣称。
- 与 Kunshan 对照：6 格趋势一致（stout 高迭代/近奇异失败保留为 FAIL；raw
  wall/laplace 正常收敛；qcu standalone 占优），AC9R 与 Kunshan 独立环境墙钟
  不逐位可比，迭代数和真残差同量级；没有发现输入/转换不一致（stout LIME
  由同一 HDF5 直接转换，双方读取同一文件并 `--stout-already-applied`）。


### 6.10.1 纠正后对齐 stab74-Kunshan 最佳配置 + 满血 tuned QUDA 重测（2026-12-17 PM + 晚第三次纠正，主数据 v3）

按用户 2026-12-17 指示，在上一轮 aligned 数据发现四项严重错误后重测并替换为主数据：

- **旧 max-iter 1000 过低**：许多行在 1000 上限/边界未收敛；纠正后全部
  QCU/QUDA 臂用 `--max-iter 5000`，solver target 为 c64 `5e-7` / c128 `5e-9`，
  独立真残差验收 gate 保持 c64 `1e-6` / c128 `1e-8`（strict gate：
  `status==PASS AND converged AND true_final_residual <= 1.05*gate_tol`）。
  QCU 用 `--atol <solver target> --acceptance-atol <gate>`；QUDA 用
  `--solve-tol <solver target> --tol <gate>`。
- **旧 qcu-mg 只展示 best 名称**：现在每个 cell 展开精确配置（见下方配置表与
  工作簿 `02/03` 列）；**`qcu_mg_smallE_*` 是假 MG，已彻底剔除**，不再测/展示。
- **汇总缺独立真最终残差/真最终迭代次数**：每行/汇总新增
  `true_final_residual`、`final_iterations`（并保留 `iterations_median`、
  `iterations_per_solve`）；同时每臂使用独立 `QCU_LOG_DIR`，避免共享
  native log 污染迭代解析。
- **QUDA**：`~/quda-build/quda-install-full/lib/libquda.so` sha256
  `0ef07a60…`，`QUDA_ENABLE_TUNING=1` + `--quda-tuning` + `--warmups 1`
  （首轮 warmup 完成/加载 autotune，steady post-tune）+ `--max-iter 5000`；
  保留 tunecache/日志；65/65 臂 `tuning.enabled=true`、
  `parameter_contract.tuning_enabled=true`。L48 c128 `mg_best` 只开 coarse-c64
  （16GB DCU 边界），L48 `mg_best` 用 `--build-batch-size 1`（旧 batch4/2
  VMFault 证据保留为历史）。
- **第三次纠正（2026-12-17 晚）**：v2 `qcu_mg_best_*` **in-run** 行因 CUDA
  null-builder 的 `clover_odd_inv=clover_even_inv` 别名被默认 symmetric
  BiCGStab 当 `A_oo^{-1}` 而作废：FGMRES-GATE 关闭预条件（factor ~0.90），
  mu10 1934 it/9.34 s，tuner 被迫选 mu35 4.28 s；同库显式历史 cache 为
  **51 it/1.943 s**；历史 2.367 s/60 it/5.68× 真实但分母含旧慢 BiCGStab。
  修复：`multigrid.cu` null builder 强制 `SYMMETRIC=0/EVEN=0`；
  `lattice_clover_bistabcg.h` alias fail-closed；重建库 sha256 `3424ac3a…`，
  v3 重测全部 qcu MG 臂；每臂必须 `preconditioner_gate_events==0` 且
  `gate_disabled==False`，并做显式 cache A/B 对照（~51–60 it/~2 s）；v2
  setup 的 8.6 s 也因该 bug 虚快，修复后 L24 setup ~34 s（真实 null 构建）。
- **数据**：L24/L32 6 格 + L48 raw_point =13 cell ×10 arms =130 行；
  aligned 工作簿 `docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`
  （00_README + 7 数据表：10 arm configs、130 matrix rows、26 summary、286
  mg_best tune 候选、65 QUDA tuning 证据、job ledger、三次错误更正/协议）；
  完整 JSON/log/manifest/tunecache 在 `~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3/`
  （v2 standalone/QUDA 文件沿用；qcu MG 全部用重编库重测）。旧 v2 qcu MG
  行与 `02f6a27b` aligned 数据（156 行）仅历史保留，不得引用。

**2026-12-18：`mg_best` 已设为 qcu-mg 驱动默认配置**。`mpi/solve_case.py
--backend cuda`、`mpi/qcu_multigrid.py`、`simple/qcu_multigrid.py` 与
`refer/huzc/qcu_mg.py` 的默认改为上表 `qcu_mg_best_*` 的静态配置：
`--levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20
--mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9
--restart 5`、in-run、`--max-iter 5000`、solver target 5e-7/5e-9、gate
1e-6/1e-8、c128 自动 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`；
MPI 入口与 `refer/huzc/qcu_mg.py` 默认开启 `--tune-solver`（`--no-tune-solver`
关闭），`solve_case.py --backend cuda` 默认 `--build-batch-size 4
--build-device cuda`。`kupl`/`torch` 保持历史小格点默认；未给 `--grid` 时自动
网格额外满足 local odd-Schur 各轴可被 `--mg-grid` 整除（`8 8 8 16`、4 rank +
`4 4 4 4` → `1 1 2 2`）。显式传参仍可完整复现表内任意配置。

**配置定义（10 个有效 arm；逐项来自 `01_Aligned_Configs`）**

| arm | role | entry | options | env | notes |
|---|---|---|---|---|---|
| `qcu_bicg_c64` | standalone_best | `benchmark_qcu_lime_mpi.py` | `--dtype c64 --atol 5e-7 --max-iter 5000 --warmups 1 --repeats 3(L24)/2(L32/L48)` | — | standalone c64; solver target 5e-7; gate 1e-6*1.05 |
| `qcu_bicg_c128_full` | standalone_full | `benchmark_qcu_lime_mpi.py` | `--dtype c128 --atol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2` | — | uniform double standalone; solver target 5e-9; gate 1e-8*1.05 |
| `qcu_bicg_c128_mixed` | standalone_other | `benchmark_qcu_lime_mpi.py` | `--dtype c128 --atol 5e-9 --mixed-precision --max-iter 5000 --warmups 1 --repeats 3/2` | PYQCU_CLOVER_BISTABCG_MIXED=1 | other config G40 true mixed standalone |
| `qcu_mg_best_c64` | best_mg | `solve_case.py --backend cuda` | `--levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-budget 600 --tune-repeat 1 --tune-force --build-batch-size 4(L24/L32)/1(L48) --atol 5e-7 --acceptance-atol 1e-6 --max-iter 5000` | — | aligned mg_best E20/grid4444/nv3 + per-cell tune all 11 candidates; L48 batch1 retry |
| `qcu_mg_best_c128` | best_mg | `solve_case.py --backend cuda` | `same mg_best command as c64 with --dtype c128 --atol 5e-9 --acceptance-atol 1e-8 --max-iter 5000; --build-batch-size 1 on L48` | PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1 (L24/L32); L48 coarse-c64 only | aligned mg_best c128; L48 16GB DCU boundary coarse-c64 only + fine64 unset |
| `quda_bicg_c64` | standalone_tuned | `benchmark_quda_lime_mpi.py` | `--dtype c64 --solver bicgstab --tol 1e-6 --solve-tol 5e-7 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning` | QUDA_PATH=$HOME/quda-build/quda-install-full QUDA_ENABLE_TUNING=1 QUDA_RESOURCE_PATH=<job> | full QUDA tuned; gate 1e-6, solver target 5e-7; post-tune steady |
| `quda_bicg_c128_full` | standalone_full_tuned | `benchmark_quda_lime_mpi.py` | `--dtype c128 --solver bicgstab --sloppy-precision double --tol 1e-8 --solve-tol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning` | QUDA_ENABLE_TUNING=1 | other config uniform double tuned; gate 1e-8, solver target 5e-9 |
| `quda_bicg_c128_mixed` | standalone_mixed_tuned | `benchmark_quda_lime_mpi.py` | `--dtype c128 --solver bicgstab --sloppy-precision single --tol 1e-8 --solve-tol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning` | QUDA_ENABLE_TUNING=1 | full QUDA mixed c128 (double outer/true residual + single sloppy) |
| `quda_mg_n6_post8_c64` | mg_tuned | `benchmark_quda_lime_mpi.py` | `--dtype c64 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 --tol 1e-6 --solve-tol 5e-7 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning` | QUDA_ENABLE_TUNING=1 QUDA_RESOURCE_PATH=<job> | full QUDA tuned MG c64; gate 1e-6, solver target 5e-7 |
| `quda_mg_n6_post8_c128` | mg_tuned | `benchmark_quda_lime_mpi.py` | `--dtype c128 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 --tol 1e-8 --solve-tol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning` | QUDA_ENABLE_TUNING=1 | full QUDA tuned MG c128 (QUDA standard mixed precision); gate 1e-8, solver target 5e-9 |

**对齐最优臂（全有效臂取最快严格 PASS；括号内为 `final_iterations / true_final_residual`）**

| lattice | cell | dtype | qcu best arm | qcu s (it / true_res) | gate | QUDA best arm | QUDA s (it / true_res) | gate | qcu/quda |
|---|---|---|---|---:|---|---|---:|---|---:|
| L24 | raw_point | c64 | `qcu_bicg_c64` | 0.0584 (18 / 3.686e-07) | PASS | `quda_bicg_c64` | 0.0551 (19 / 2.825e-07) | PASS | 1.0601 |
| L24 | raw_point | c128 | `qcu_bicg_c128_mixed` | 0.0811 (24 / 2.526e-09) | PASS | `quda_bicg_c128_mixed` | 0.0757 (23 / 3.483e-09) | PASS | 1.0712 |
| L24 | raw_wall | c64 | `qcu_bicg_c64` | 0.0585 (18 / 3.825e-07) | PASS | `quda_bicg_c64` | 0.0502 (17 / 4.681e-07) | PASS | 1.1668 |
| L24 | raw_wall | c128 | `qcu_bicg_c128_mixed` | 0.0848 (24 / 2.113e-09) | PASS | `quda_bicg_c128_mixed` | 0.0798 (24 / 3.267e-09) | PASS | 1.0621 |
| L24 | raw_laplace | c64 | `qcu_bicg_c64` | 0.0650 (20 / 8.904e-07) | PASS | `quda_bicg_c64` | 0.0612 (20 / 4.049e-07) | PASS | 1.0607 |
| L24 | raw_laplace | c128 | `qcu_bicg_c128_mixed` | 0.0950 (28 / 1.022e-09) | PASS | `quda_bicg_c128_mixed` | 0.0876 (27 / 1.882e-09) | PASS | 1.0838 |
| L24 | stout_point | c64 | `qcu_mg_best_c64` | 0.8596 (26 / 3.239e-07) | PASS | `quda_bicg_c64` | 1.1781 (507 / 4.917e-07) | PASS | 0.7297 |
| L24 | stout_point | c128 | `qcu_mg_best_c128` | 1.5085 (43 / 2.621e-09) | PASS | `quda_bicg_c128_mixed` | 1.7436 (710 / 4.754e-09) | PASS | 0.8652 |
| L24 | stout_wall | c64 | `qcu_mg_best_c64` | 0.8216 (25 / 3.758e-07) | PASS | `quda_bicg_c64` | 1.2187 (519 / 4.942e-07) | PASS | 0.6742 |
| L24 | stout_wall | c128 | `qcu_mg_best_c128` | 1.5009 (40 / 3.398e-09) | PASS | `quda_bicg_c128_mixed` | 1.9694 (744 / 4.872e-09) | PASS | 0.7621 |
| L24 | stout_laplace | c64 | `—` | — (None / —) | FAIL | `quda_mg_n6_post8_c64` | 4.2410 (256 / 9.851e-07) | PASS |  |
| L24 | stout_laplace | c128 | `qcu_mg_best_c128` | 1.6938 (47 / 6.004e-09) | PASS | `quda_bicg_c128_mixed` | 1.9485 (798 / 4.911e-09) | PASS | 0.8693 |
| L32 | raw_point | c64 | `qcu_bicg_c64` | 0.1081 (17 / 5.155e-07) | PASS | `quda_bicg_c64` | 0.0944 (19 / 3.556e-07) | PASS | 1.1448 |
| L32 | raw_point | c128 | `qcu_bicg_c128_mixed` | 0.1599 (24 / 2.380e-09) | PASS | `quda_bicg_c128_mixed` | 0.1424 (24 / 2.225e-09) | PASS | 1.1228 |
| L32 | raw_wall | c64 | `qcu_bicg_c64` | 0.1144 (18 / 3.364e-07) | PASS | `quda_bicg_c64` | 0.0904 (18 / 4.115e-07) | PASS | 1.2658 |
| L32 | raw_wall | c128 | `qcu_bicg_c128_mixed` | 0.1714 (26 / 1.688e-09) | PASS | `quda_bicg_c128_mixed` | 0.1413 (24 / 2.751e-09) | PASS | 1.2132 |
| L32 | raw_laplace | c64 | `qcu_bicg_c64` | 0.1262 (20 / 9.274e-07) | PASS | `quda_bicg_c64` | 0.0988 (20 / 4.345e-07) | PASS | 1.2767 |
| L32 | raw_laplace | c128 | `qcu_bicg_c128_mixed` | 0.1829 (28 / 1.214e-09) | PASS | `quda_bicg_c128_mixed` | 0.1494 (26 / 2.877e-09) | PASS | 1.2242 |
| L32 | stout_point | c64 | `qcu_mg_best_c64` | 2.2595 (31 / 3.295e-07) | PASS | `quda_bicg_c64` | 2.9251 (710 / 4.482e-07) | PASS | 0.7724 |
| L32 | stout_point | c128 | `qcu_mg_best_c128` | 4.0460 (48 / 1.998e-09) | PASS | `quda_bicg_c128_mixed` | 4.2360 (986 / 4.903e-09) | PASS | 0.9552 |
| L32 | stout_wall | c64 | `qcu_mg_best_c64` | 1.9521 (29 / 3.487e-07) | PASS | `quda_bicg_c64` | 2.5702 (623 / 4.976e-07) | PASS | 0.7595 |
| L32 | stout_wall | c128 | `qcu_mg_best_c128` | 3.5133 (43 / 3.107e-09) | PASS | `quda_bicg_c128_mixed` | 4.0750 (949 / 3.331e-09) | PASS | 0.8622 |
| L32 | stout_laplace | c64 | `—` | — (None / —) | FAIL | `quda_bicg_c64` | 23.4472 (5000 / 9.055e-07) | PASS |  |
| L32 | stout_laplace | c128 | `qcu_mg_best_c128` | 4.2697 (54 / 4.761e-09) | PASS | `quda_bicg_c128_mixed` | 4.6542 (1099 / 4.549e-09) | PASS | 0.9174 |
| L48 | raw_point | c64 | `qcu_bicg_c64` | 0.4832 (17 / 5.308e-07) | PASS | `quda_bicg_c64` | 0.5291 (18 / 2.806e-07) | PASS | 0.9133 |
| L48 | raw_point | c128 | `qcu_bicg_c128_mixed` | 0.8416 (26 / 3.666e-09) | PASS | `quda_bicg_c128_mixed` | 0.7780 (23 / 4.672e-09) | PASS | 1.0818 |

**Legacy-MG 对照（qcu `mg_best` vs full QUDA tuned MG；括号内为 `final_iterations / true_final_residual`）**

| lattice | cell | dtype | qcu mg_best tune | qcu s (it / true_res) | gate | qcu it_median | QUDA MG s (it / true_res) | gate | mg_best/QUDA_MG |
|---|---|---|---|---:|---|---:|---:|---|---:|
| L24 | raw_point | c64 | bicgstab | 0.1048 (21 / 1.997e-07) | PASS | 21 | 0.0761 (4 / 3.991e-07) | PASS | 1.3768 |
| L24 | raw_point | c128 | fgmres-mu8-pre4 | 0.4129 (7 / 2.573e-10) | PASS | 7 | 0.1271 (6 / 6.295e-10) | PASS | 3.2473 |
| L24 | raw_wall | c64 | bicgstab | 0.1012 (20 / 2.468e-07) | PASS | 20 | 0.0745 (4 / 4.699e-07) | PASS | 1.3573 |
| L24 | raw_wall | c128 | bicgstab | 0.3384 (25 / 3.198e-09) | PASS | 25 | 0.1273 (6 / 7.238e-10) | PASS | 2.6573 |
| L24 | raw_laplace | c64 | fgmres-mu8-pre4 | 0.1626 (4 / 5.533e-07) | PASS | 4 | 0.0911 (5 / 3.037e-07) | PASS | 1.784 |
| L24 | raw_laplace | c128 | bicgstab | 0.3744 (27 / 5.811e-09) | PASS | 27 | 0.1280 (6 / 3.612e-09) | PASS | 2.9239 |
| L24 | stout_point | c64 | fgmres-mu6-pre4 | 0.8596 (26 / 3.239e-07) | PASS | 26 | 2.1892 (132 / 4.800e-07) | PASS | 0.3927 |
| L24 | stout_point | c128 | fgmres-mu8 | 1.5085 (43 / 2.621e-09) | PASS | 42 | 4.0861 (212 / 4.828e-09) | PASS | 0.3692 |
| L24 | stout_wall | c64 | fgmres-mu6-pre4 | 0.8216 (25 / 3.758e-07) | PASS | 25 | 2.6232 (151 / 4.807e-07) | PASS | 0.3132 |
| L24 | stout_wall | c128 | fgmres-mu8 | 1.5009 (40 / 3.398e-09) | PASS | 41 | 4.4269 (230 / 4.937e-09) | PASS | 0.339 |
| L24 | stout_laplace | c64 | fgmres-mu10 | 1.0183 (31 / 2.294e-06) | FAIL | 31 | 4.2410 (256 / 9.851e-07) | PASS | 0.2401 |
| L24 | stout_laplace | c128 | fgmres-mu8 | 1.6938 (47 / 6.004e-09) | PASS | 47 | 5.3780 (279 / 4.750e-09) | PASS | 0.315 |
| L32 | raw_point | c64 | bicgstab | 0.1898 (20 / 2.529e-07) | PASS | 20 | 0.1382 (4 / 3.652e-07) | PASS | 1.373 |
| L32 | raw_point | c128 | bicgstab | 0.7079 (25 / 1.250e-09) | PASS | 25 | 0.2239 (6 / 6.072e-10) | PASS | 3.1618 |
| L32 | raw_wall | c64 | bicgstab | 0.1873 (20 / 2.523e-07) | PASS | 20 | 0.1656 (5 / 9.406e-08) | PASS | 1.1312 |
| L32 | raw_wall | c128 | bicgstab | 0.7675 (27 / 3.094e-09) | PASS | 27 | 0.2240 (6 / 7.926e-10) | PASS | 3.426 |
| L32 | raw_laplace | c64 | fgmres-mu8-pre4 | 0.3163 (4 / 6.640e-07) | PASS | 4 | 0.1650 (5 / 3.124e-07) | PASS | 1.9164 |
| L32 | raw_laplace | c128 | bicgstab | 0.7600 (27 / 3.787e-09) | PASS | 27 | 0.2236 (6 / 4.186e-09) | PASS | 3.3993 |
| L32 | stout_point | c64 | fgmres-mu8-pre4 | 2.2595 (31 / 3.295e-07) | PASS | 31 | 5.0027 (162 / 4.808e-07) | PASS | 0.4516 |
| L32 | stout_point | c128 | fgmres-mu10 | 4.0460 (48 / 1.998e-09) | PASS | 50 | 9.0636 (264 / 4.796e-09) | PASS | 0.4464 |
| L32 | stout_wall | c64 | fgmres-mu10 | 1.9521 (29 / 3.487e-07) | PASS | 29 | 5.2780 (171 / 4.850e-07) | PASS | 0.3699 |
| L32 | stout_wall | c128 | fgmres-mu10 | 3.5133 (43 / 3.107e-09) | PASS | 43 | 9.4398 (274 / 4.820e-09) | PASS | 0.3722 |
| L32 | stout_laplace | c64 | fgmres-mu8-pre4 | 2.6145 (36 / 2.302e-06) | FAIL | 36 | 9.6812 (308 / 1.244e-06) | FAIL | 0.2701 |
| L32 | stout_laplace | c128 | fgmres-mu10 | 4.2697 (54 / 4.761e-09) | PASS | 53 | 12.4759 (358 / 4.878e-09) | PASS | 0.3422 |
| L48 | raw_point | c64 | bicgstab | 0.8505 (20 / 1.808e-07) | PASS | 20 | 0.6758 (4 / 4.432e-07) | PASS | 1.2585 |
| L48 | raw_point | c128 | bicgstab | 2.2781 (25 / 2.549e-09) | PASS | 25 | 1.1162 (6 / 7.158e-10) | PASS | 2.041 |

**qcu-mg 每 cell 精确配置（`mg_best`；参数逐项展开）**

| lattice | cell | dtype | outer | mu=(pre,post) | dof | mg_grid | nv_iters | cmi | ctol | restart | smoother | levels | batch | coarse_c64 | fine64 | tune winner | gate_disabled | gate_events | solver_atol | max_iter |
|---|---|---|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| L24 | raw_point | c64 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | bicgstab | False | 0 | 5.000e-07 | 5000 |
| L24 | raw_point | c128 | fgmres | (4,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu8-pre4 | False | 0 | 5.000e-09 | 5000 |
| L24 | raw_wall | c64 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | bicgstab | False | 0 | 5.000e-07 | 5000 |
| L24 | raw_wall | c128 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | bicgstab | False | 0 | 5.000e-09 | 5000 |
| L24 | raw_laplace | c64 | fgmres | (4,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu8-pre4 | False | 0 | 5.000e-07 | 5000 |
| L24 | raw_laplace | c128 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | bicgstab | False | 0 | 5.000e-09 | 5000 |
| L24 | stout_point | c64 | fgmres | (4,6) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu6-pre4 | False | 0 | 5.000e-07 | 5000 |
| L24 | stout_point | c128 | fgmres | (0,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu8 | False | 0 | 5.000e-09 | 5000 |
| L24 | stout_wall | c64 | fgmres | (4,6) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu6-pre4 | False | 0 | 5.000e-07 | 5000 |
| L24 | stout_wall | c128 | fgmres | (0,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu8 | False | 0 | 5.000e-09 | 5000 |
| L24 | stout_laplace | c64 | fgmres | (0,10) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu10 | False | 0 | 5.000e-07 | 5000 |
| L24 | stout_laplace | c128 | fgmres | (0,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu8 | False | 0 | 5.000e-09 | 5000 |
| L32 | raw_point | c64 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | bicgstab | False | 0 | 5.000e-07 | 5000 |
| L32 | raw_point | c128 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | bicgstab | False | 0 | 5.000e-09 | 5000 |
| L32 | raw_wall | c64 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | bicgstab | False | 0 | 5.000e-07 | 5000 |
| L32 | raw_wall | c128 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | bicgstab | False | 0 | 5.000e-09 | 5000 |
| L32 | raw_laplace | c64 | fgmres | (4,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu8-pre4 | False | 0 | 5.000e-07 | 5000 |
| L32 | raw_laplace | c128 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | bicgstab | False | 0 | 5.000e-09 | 5000 |
| L32 | stout_point | c64 | fgmres | (4,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu8-pre4 | False | 0 | 5.000e-07 | 5000 |
| L32 | stout_point | c128 | fgmres | (0,10) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu10 | False | 0 | 5.000e-09 | 5000 |
| L32 | stout_wall | c64 | fgmres | (0,10) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu10 | False | 0 | 5.000e-07 | 5000 |
| L32 | stout_wall | c128 | fgmres | (0,10) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu10 | False | 0 | 5.000e-09 | 5000 |
| L32 | stout_laplace | c64 | fgmres | (4,8) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 0 | 0 | fgmres-mu8-pre4 | False | 0 | 5.000e-07 | 5000 |
| L32 | stout_laplace | c128 | fgmres | (0,10) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 4 | 1 | 1 | fgmres-mu10 | False | 0 | 5.000e-09 | 5000 |
| L48 | raw_point | c64 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 1 | 0 | 0 | bicgstab | False | 0 | 5.000e-07 | 5000 |
| L48 | raw_point | c128 | bicgstab | (0,0) | [12,20] | [4,4,4,4] | 3 | 8 | 1e+09 | 5 | mr | 2 | 1 | 1 | 0 | bicgstab | False | 0 | 5.000e-09 | 5000 |

- **c64 计数（13 cell）**：qcu `mg_best` strict PASS **11/13**；QUDA tuned MG strict PASS **12/13**；matched strict PASS **11**，其中 `mg_best` 快于 QUDA MG **4/11**；best-arm strict PASS：qcu **11/13**、QUDA **13/13**，qcu 更快 **5/13**。
- **c128 计数（13 cell）**：qcu `mg_best` strict PASS **13/13**；QUDA tuned MG strict PASS **13/13**；matched strict PASS **13**，其中 `mg_best` 快于 QUDA MG **6/13**；best-arm strict PASS：qcu **13/13**、QUDA **13/13**，qcu 更快 **6/13**。

**非 strict-PASS 行（如实保留；失败/边界不冒充 PASS）**

| lattice | cell | arm | dtype | status | strict_gate | max_iter | final_it | true_final_residual | gate_tol | max_iter_hit |
|---|---|---|---|---|---|---:|---:|---:|---:|---|
| L24 | stout_point | `qcu_bicg_c64` | c64 | PASS | FAIL | 5000 | 453 | 1.102e-06 | 1.000e-06 | no |
| L24 | stout_laplace | `qcu_bicg_c64` | c64 | PASS | FAIL | 5000 | 612 | 1.497e-05 | 1.000e-06 | no |
| L24 | stout_laplace | `qcu_mg_best_c64` | c64 | PASS | FAIL | 5000 | 31 | 2.294e-06 | 1.000e-06 | no |
| L32 | stout_point | `qcu_bicg_c64` | c64 | PASS | FAIL | 5000 | 728 | 1.669e-06 | 1.000e-06 | no |
| L32 | stout_wall | `qcu_bicg_c64` | c64 | PASS | FAIL | 5000 | 638 | 1.189e-06 | 1.000e-06 | no |
| L32 | stout_laplace | `qcu_bicg_c64` | c64 | PASS | FAIL | 5000 | 810 | 1.598e-05 | 1.000e-06 | no |
| L32 | stout_laplace | `qcu_mg_best_c64` | c64 | PASS | FAIL | 5000 | 36 | 2.302e-06 | 1.000e-06 | no |
| L32 | stout_laplace | `quda_mg_n6_post8_c64` | c64 | FAIL | FAIL | 5000 | 308 | 1.244e-06 | 1.000e-06 | no |

> 所有数值与精确配置以 aligned 工作簿 `docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx` 的 `02_Aligned_Matrix_Rows`、`03_Aligned_Matrix_Summary`、`04_Aligned_MG_Tune`、`05_Aligned_QUDA_Tuning`、`06_Aligned_JobLedger`、`07_Aligned_Notes`、`logs/v202612172050.txt`（第三次纠正/v3）为准；旧 v2 MG 行与 `02f6a27b` aligned 工作簿仅历史保留。

## 7. 结论与限制（2026-12-17 晚第三次纠正更新；AC9R 纠正后主数据见 §6.10.1）

> **AC9R 2026-12-17 PM + 晚第三次纠正对齐主数据（v3；替代 §6.8–§6.9 与旧 aligned）**：
> 依据用户 2026-12-17 指示，旧 aligned 的 `--max-iter 1000` 过低、`qcu_mg_smallE_*`
> 假 MG、只展示 `best` 不给具体配置、汇总缺独立真最终残差/真最终迭代四项严重错误
> 已全部纠正并重测；2026-12-17 晚再纠正第三次严重错误：v2 qcu MG in-run 行因
> null-builder `clover_odd_inv=clover_even_inv` 别名被 symmetric BiCGStab 当
> A_oo^{-1} 而作废（FGMRES-GATE 关闭，mu10 1934 it/9.34 s vs 显式 cache
> 51 it/1.943 s），修复后 v3 用重编库 `3424ac3a…` 重测全部 qcu MG 臂（v2
> standalone/QUDA 文件沿用）。协议不变：`max_iter=5000`；solver target
> c64 `5e-7` / c128 `5e-9`，严格 gate c64 `1e-6` / c128 `1e-8`；smallE 彻底
> 剔除；13 cell ×10 arms=130 行；每行/汇总给精确配置、`true_final_residual`、
> `final_iterations`；所有 qcu MG 行 `preconditioner_gate_events=0`、
> `gate_disabled=False`。
> - **MG（v3）**：qcu `mg_best` strict PASS c64 **11/13**、c128 **13/13**；
>   QUDA tuned MG strict PASS c64 **12/13**、c128 **13/13**；
>   matched strict PASS 中 `mg_best` 快于 QUDA MG c64 **4/11**、
>   c128 **6/13**（v2 错误数据仅 2/11、4/13）。
> - **全部有效臂取最快 strict PASS（v3）**：qcu 最佳臂 PASS c64 **11/13**、
>   c128 **13/13**；QUDA 最佳臂 PASS c64 **13/13**、c128
>   **13/13**；matched 中 qcu 更快 c64 **5/13**、c128
>   **6/13**（v2 错误数据仅 1/13、0/13）。
> - 例：L24 stout_laplace c128 qcu `mg_best` 修复后 **1.6938 s / 47 it /
>   真残差 6.004e-9**（mu8，setup 34.11 s；v2 错误值 4.2826 s / mu35）；
>   同库 standalone BiCGStab full 3.7755 s、mixed 2.3777 s，QUDA best mixed
>   1.9485 s。历史 2.367 s/60 it/5.68× 为真实旧数据，但其 BiCGStab 分母
>   13.434 s 是旧慢版本；当前同库 MG 相对当前 BiCGStab 的加速比须按当前
>   分子/分母计算。
> - 完整逐 cell 数值、精确配置（qcu-mg 逐 cell 展开）、独立真最终残差、最终
>   迭代与严格门见 §6.10.1、`logs/v202612172050.txt`、
>   `docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`；旧 v2
>   qcu MG 行与 `02f6a27b` aligned 数据仅历史保留。
>
> 以下 §7 表为 Kunshan stab74/75 历史口径（QUDA tune-off），保留原值；跨环境
> 墙钟只作诊断，迭代/独立真残差是机器无关判据。


完整逐档数据（含 FAIL、tune 候选、setup 分项、作业台账与源文件索引；历史 Kunshan QUDA 为 tune-off 基线）见
`docs/kunshan_pyquda_pyqucu_measurements.xlsx`（Markdown 镜像 `docs/kunshan_pyquda_pyqucu_measurements-xlsx.md`）。

**核心最佳配置对照（raw LIME、point 源、t=−1、严格门 `≤1.05×tol`；solve median 秒）：**

| 格点 | dtype | PyQCU 最佳 | QUDA 最佳 | QUDA / PyQCU |
|---|---|---|---|---:|
| L24×64 4-rank | c64 | `bicg_c64` **0.1150 s**（ABBA 0.11545） | `bicg_c64` **0.0727 s**（ABBA 0.0728） | **1.58×**（ABBA 1.59×） |
| L24×64 4-rank | c128 | `bicg_c128` **0.2083 s**（ABBA 0.20875，均匀 double） | `bicg_c128_mixed` **0.1100 s**（ABBA 0.1084，`--sloppy-precision single`） | **1.89×**（ABBA 中位 1.92×） |
| L32×64 4-rank | c64 | `bicg_c64` **0.2132 s** | `bicg_c64` **0.1375 s** | **1.55×** |
| L32×64 4-rank | c128 | `bicg_c128` **0.4457 s**（均匀 double） | `bicg_c128_mixed` **0.2046 s** | **2.18×** |
| L48×96 8-rank grid [2,1,1,4] | c64 | `bicg_c64` **0.4147 s** | `bicg_c64` **0.3601 s** | **1.15×** |
| L48×96 8-rank grid [2,1,1,4] | c128 | `bicg_c128` **0.8720 s**（均匀 double） | `bicg_c128_mixed` **0.5969 s** | **1.46×** |

1. **总体**：在全部 raw point 生产格点上，双方各自最佳配置都是
   **BiCGStab（c128 时 QUDA 用 mixed 路径：double 外层/真残差 + single
   递推）**；QUDA 快 1.15–2.18×（c64 1.15–1.58×，c128 1.46–2.18×）。
   2-rank（L24/L32）比值 1.23–1.94×，与 4-rank 同量级（§6.6）；
   纯均匀 double 对均匀 double 时 L32/L48 反而是 PyQCU 快
   （L32 0.4512 vs QUDA 0.6663/0.7357 → 1.48–1.63×；L48 0.8720 vs
   QUDA 2.1424 → 2.46×），所以 c128 的“QUDA 领先”依赖 QUDA 的
   mixed BiCGStab 档（`--sloppy-precision single`，独立真残差仍
   <1e-8，属合法加速路径）；Kunshan 实测时 PyQCU 4-rank 的 standalone G40 混合路径
   不可用（`PYQCU_CLOVER_BISTABCG_MIXED=1` 当时仅单 rank 生效；2026-12-16
   AC9R 已实现并验证多 rank，见 `logs/v202612160420.txt`；1-rank
   实测 PyQCU G40 混合 0.3867 s vs 均匀 0.8854 s，QUDA 混合 0.2821 s，
   混合对混合 QUDA 1.37×）；AC9R 5 场景多 rank 对照已补齐（§6.9）；Kunshan 多 rank CUDA G40 仍为实测缺口（AC9R 已实现并验证，见
   `logs/v202612160420.txt`）；Legacy-MG `run_mixed()` 是 MG 求解器（非 BiCGStab，
   严重测试bug I31），不能当作混合精度 BiCGStab 数据；
   4-rank two-stage in-run 单次冷求解 0.706 s 慢于均匀 c128 0.2204 s。
2. **最佳 Legacy-MG**（E20/grid 4×4×4×4/nv3/in-run + `pyqcu.tools.tune`；
   c128 用 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`，L48 c128 除外）：
   - L24 raw point：PyQCU `mg_best_c64` **0.1340 s**（20 it，`bicgstab`）
     vs QUDA MG n6 post8 **0.1470 s**（4 it）→ PyQCU 1.10×；c128 PyQCU
     **0.8522 s**（10 it，`fgmres-mu6`）vs QUDA **0.1794 s**（5 it）→
     QUDA 4.75×。
   - L32 raw point：PyQCU c64 **0.2468 s**（20 it，`bicgstab`）vs QUDA
     **0.2640 s**（4 it）→ PyQCU 1.07×（独立最佳 MG 作业 `131325785`
     为 0.2458 s）；c128 PyQCU **0.8435 s**（24 it，`bicgstab`）vs QUDA
     **0.3365 s**（5 it）→ QUDA 2.51×。
   - L48 raw point（grid [2,1,1,4]，patch extent (40,48,48,40)）：
     PyQCU c64 **0.7019 s**（20 it，`bicgstab`，setup 152.8 s）vs QUDA
     MG **0.6485 s**（4 it，setup 12.0 s）→ QUDA 1.08×；c128 PyQCU
     **1.2977 s**（24 it，`bicgstab`，**无 fine64**，setup 160.1 s）vs
     QUDA MG **0.8190 s**（5 it，setup 10.9 s）→ QUDA 1.58×。
   - 结论：MG 在 raw 点源上**从未超过同侧均匀 BiCGStab**（c64/c128 都是
     BiCGStab 更快；L24/L32 PyQCU MG 比其 BiCG 慢 1.1–1.9×），但
     PyQCU MG 在 c64 上可与 QUDA MG 互有胜负（1.07–1.10×），c128 上
     QUDA MG 明显更快（1.58–4.75×）。L48 c128 的
     `PYQCU_MG_FINE64=1` c64 fine mirror（~2 GB）与 FGMRES tune（22 个
     c128 向量 ~2.8 GB）在 16 GB DCU 上不能共存；开启 fine64 时 solve
     阶段 OOM，关掉后 `bicgstab` tune 胜出。
3. **stout × 源矩阵（L24/L32，6 格 × 8 档全测；L48 未测 stout）**：
   - **条件数变化是主导因素**：raw 点源 c64 BiCGStab ~20 it、c128
     ~25–30 it；stout 1×0.125 规范场在 mass=−0.277 下接近奇异，c64
     迭代升到 474–2000 it、c128 升到 661–1109 it（两侧迭代数一致，
     确认是物理条件数非实现缺陷）。PyQCU c64 均匀 BiCGStab 在
     stout×wall、stout×laplace（L24/L32）达到 max-it 2000，真残差
     1.49e-6–3.03e-5，严格门 FAIL；QUDA c64 BiCGStab 在 stout×laplace
     也达 2000 it / 1.3–1.5e-6 FAIL。
   - **stout c64 上 MG 是唯一稳定加速器**：L24 point/wall PyQCU MG
     0.8979/0.9022 s（26/23 it，真残差 5.85e-7/7.92e-7）均快于 QUDA MG
     1.1262/1.1741 s（1.25×/1.30×）；L32 point/wall PyQCU MG
     2.3289/2.0737 s（38/30 it）快于 QUDA MG 3.1138/2.8135 s
     （1.34×/1.36×）。stout×laplace 上 c64 两侧 MG 真残差也略高于
     1e-6（L24 PyQCU 2.739e-6/QUDA 1.439e-6；L32 PyQCU 2.450e-6/QUDA
     1.305e-6），**没有 c64 严格门通过档**。
   - **stout c128**：QUDA 混合 BiCG 在 L24 point/wall 2.3672/2.3736 s、
     L32 point/wall 6.5059/5.8055 s 均通过；QUDA MG n6 post8 更强
     （L24 point/wall/laplace 1.8137/1.8147/2.2473 s，L32
     4.4670/4.3866/5.0025 s，全部 PASS），是 stout 格最快档；PyQCU MG
     c128 在 L24 point/wall 1.6386/1.6193 s 略快于 QUDA MG
     （1.11×/1.12×），在 L24 laplace 3.9963 s 真残差 1.166e-8 FAIL、
     L32 三个 stout 格 7.18–8.74 s 均慢于 QUDA MG（1.6–1.8×）。
   - 源类型效应：point 与 wall 接近；laplace-eigen 条件数最差（c64
     BiCG 迭代最多、L24/L32 c128 中 QUDA MG 仍最快）。所有 PASS 档
     独立真残差 < tol；严格门 `≤1.05×tol` 下，自报 PASS 但真残差超门
     的档（如 L24 stout_wall PyQCU c64 2.061e-6、L32 stout_point PyQCU
     c64 1.489e-6）在表中一律标注 FAIL，不计入最佳。
4. **PyQCU tune 行为**：11 候选（FGMRES mu20/35/24/16/10/8/6/6-pre4/
   8-pre4/mu0 + bicgstab）在每次运行实测并写回 report[`tuning`]；
   raw 上 `bicgstab` 胜出（L24/L32 c64、L32 raw c128 的
   `fgmres-mu8-pre4` 例外）；stout 上 `fgmres-mu8`/`mu6`/`mu6-pre4`
   常胜出（近奇异需要更强预条件恢复）。每解迭代数从原生日志解析
   （FGMRES `Total FGMRES iters`、均匀 BiCGStab `Total iterations`、
   混合外层 BiCGStab `Mixed-precision BiCGStab: N fine iterations`），
   报告含 `iterations`/`iterations_per_solve`/`iterations_total`。
5. **ABBA 顺序验证**：L24（`131336625`）c64 4×qcu 0.1153–0.1156 s、
   4×quda 0.0726–0.0728 s → **1.586×**，极稳定；c128 4×qcu
   0.2086–0.2097 s、4×quda mixed 0.1084–0.1086 s（首个 0.1366 s 离群）
   → 中位 **1.92×**；与 sweep 结论一致，排除顺序/冷热偏差。L32 ABBA
   （`131342714`）c64 qcu 0.2129–0.2132 s vs quda 0.1369–0.1539 s
   （中位 1.54×）；c128 qcu 0.4463–0.4491 s vs quda mixed
   0.2058–0.2336 s（中位 2.08×），同样与 sweep 一致。
6. **数值质量与口径**：严格门 `≤1.05×tol` 通过档独立真残差均达标
   （c64 <1e-6、c128 <1e-8）；例外是 standalone `applyCloverBistabCgQcu`
   c64 按递推残差停机（真残差 6.575e-5，严格门 FAIL）。c64 worker 的
   内部 acceptance 有 2.441e-4 放宽，但本报告表/最佳选择一律用严格门。
   solve median 排除 gauge/Clover/MG setup；端到端含 I/O 与 startup，
   PyQCU 端到端通常 25–470 s（stout 近奇异和 L48 MG setup 更大），
   QUDA 13–93 s；跨端比较看 solve median，端到端只作参考。
7. **解向量级直接比对（2026-12-15 验收补验）**：在原有独立真残差门之上增加
   解向量逐点比对硬门：双方保存 canonical `[spin,color,x,y,z,t]` 解，用
   `compare_solutions.py` 计算 `relative_l2`/`relative_max_abs`/范数比；主验收
   配对（各侧最快严格门通过配置）要求 c64 `≤1e-4`、c128 `≤1e-6`（并同时
   通过严格真残差门），其余同组候选对作为跨求解器诊断保留。最终累计 103
   个候选对，逐点达标 99/103；主验收 best 对 **36/36 PASS**
   （c64 阈值 1e-4、c128 阈值 1e-6）。非 best 诊断失败 4 对，均为
   stout 近奇异工况（L32 stout_point/wall，relative_l2 1.015e-6–1.628e-4）；
   严格真残差门未通过/缺失臂见 §6.7。L48 两分组（bicg/mg）与 L24/L32 core、
   2-rank、raw/stout 矩阵的 best 对全部通过。当前生产入口同 spin 基，历史
   `--spin-transform V` 诊断结果为 `0.7118`/`1.4142`（不采用），已按实测更正
   `skills/pyqcu-testing-pyquda/SKILL.md` 的过时表述。
8. **工程缺陷与修正（本次实测发现，已提交）**：
   - L48 in-run MG `fine_odd=(lx,ly,lz,local_t/2)` 必须被 `mg_grid`
     整除；grid [1,1,1,8] 的 6%4≠0 导致 `multigrid_local_orthogonalize_cgs2`
     越界 VMFault/写核心转储；已 fail-closed 校验，L48 采用
     grid [2,1,1,4]（fine_odd [24,48,48,12] → coarse [6,12,12,3]）。
   - LIME 路径原用 `comm.gather(local_gauge)`，L48 ~3 GB 全局规范场超过
     pickled gather 2^31 字节上限报 `MPI_ERR_ARG`；新增 `_lime_gauge_patch`
     直接按周期窗口读 LIME（含回绕窗口单测）。
   - `build_coarse_assets` 重复分配 Clover 张量、正交化后旧 null 向量缓存、
     `_build_cuda_null_vectors` gauge H2D 与 QCU 流竞态、tagged stencil
     `build-batch-size 32` 在 L48 patch 需 ~21 GiB：均已修复/按尺寸设置
     参数（L48 batch 4/2）。
   - Slurm task 重置 rlimit 使 wrapper `ulimit -c 0` 无效；进程入口设
     `RLIMIT_CORE=0`，删除事故 core 转储恢复配额；orchestrator 增加
     `--resume`，矩阵脚本支持 `CELLS` 子集。
   - L48 grid [1,1,1,8] 首轮 QUDA 5 档 exit 1 的具体原因未直接取证
     （首轮 stdout 丢失）；grid [2,1,1,4] 下 QUDA 5 档全部正常 PASS。
   - （解向量验收补验，2026-12-15）PyQUDA venv 无 h5py，QUDA
     `--solution-output` 的 HDF5 写出失败；已增加 `.npy` canonical 解输出
     分支（`benchmark_quda_lime_mpi.py`），`compare_solutions.py` 同时读取
     `.npy`/`.h5`。多节点 8-rank `pyqcu.tools.tune.TuneCache.save` 的临时
     文件名仅含 PID，跨节点 PID 冲突导致 `FileNotFoundError`（L48 验证作业
     `131410501` 卡在 run005）；已改为 `tempfile.mkstemp` 唯一临时文件并
     重提分组 L48 验证。后续 `131420859` 的 mg 组 run001 仍出现 8 rank 并发
     `os.replace` 到同一 `tune.json` 的 `FileExistsError`/`FileNotFoundError`
     （ParaStor）；进一步改为 MPI worker 仅 rank 0 保存
     （`TuneCache(save_enabled=(rank==0))`）并在 `save` 内加重试/直接写回退，
     取消挂起作业 131420859 后以 `L48_GROUPS=mg` 重提 `131429478`（保留已完成
     的 bicg 组 3/3 PASS）。历史 `skills/pyqcu-testing-pyquda/SKILL.md` 的
     spin 基=V 表述属于旧路径；当前入口默认直接同基比对（见 §6.7），已更正。
   - （磁盘配额迁移，2026-12-15）L48 分组解向量验证首次作业 `131414833`
     在 run004 失败（exit 1；当时 `/public` 用户配额 99%，仅余约 0.96 GB，
     L48 c128 canonical 解单文件约 2 GB，推断写出受阻）。已将 17.4 GB
     旧性能 `solution.h5` 与部分 L48 解文件迁移至
     `~/tmp/kunshan-migrated-20261215/`（保留 `MANIFEST.txt`，仅迁移未删除；
     失败的 L48 部分运行目录归档到同一迁移树的
     `L48/r8_grid214/failed_and_old_partial/` 与
     `failed_131420859_mg/`），释放后 `/public` 余约
     19 GB，重提 131420859（后因 mg 组 tune save 并发 race 取消并重提
     131429478）；另补跑 L24 stout_laplace 缺失的 QUDA MG c128 臂
     （131421643，2/2 PASS）。迁移后验证脚本仍按原目录生成结果，队列最终清空。
9. **限制**：
   - L48 只执行 raw×point（8 分格、2 节点/8 task/8 DCU），未测 L48
     stout、wall、laplace-eigen 与 L48 ABBA；L48 c128 PyQCU MG 不含
     `PYQCU_MG_FINE64=1`（配置差异已注明）。
   - L24/L32 6 格矩阵的 raw×point/raw×wall 等早期档部分 `end_to_end`
     为 resume 复用 `—`；resume 重跑的 QUDA 档数值有 ~2–10% 样本波动
     （表中保留最新值与首轮对照）。
   - L24 1-rank c128 均匀/混合结果来自较早作业；Kunshan 实测时 4-rank standalone G40 混合仅单 rank 可用；**2026-12-16
     AC9R 已实现并验证多 rank CUDA G40**（作业 75876799，
     `logs/v202612160420.txt`）；Kunshan 多 rank 为 **实测缺口,待补齐**
     （不重测、不编造）；L24/L32 r2 等 `run_mixed()` 行
     是 Legacy-MG 混合层级（非 BiCGStab；严重测试bug I31），已从 28 表移出；
     AC9R 上早期多 rank G40 实测为 KUPL 2-rank smoke（job 75320465）；2026-12-16
     CUDA 端也已完成 4-rank L8 验证（作业 75876799，`logs/v202612160420.txt`）；
     L48 4-rank PyQCU standalone c128 未测；PyQCU two-stage
     只测 L24 单解冷启动（0.706 s，慢于纯 c128）。
   - `mass=-0.277` 对 `u_0`/stout 极敏感，stout 输入近奇异；raw 与
     stout、point 与 wall/laplace 不可混比；不同位点源迭代数不同。
   - 冷 `build_full_mg_cache.py` 在 L24 16 GiB OOM（in-run 不需要）；
     QUDA tuning 关闭（`QUDA_ENABLE_TUNING=0`）；L48 CUDA 使用 grid
     [2,1,1,4] 与首轮 grid [1,1,1,8] 部分数据不可直接混比（同一 LIME
     与源，分解不同）。
   - **所有 4/8-rank 数字均依赖 `srun_mpi_wrapper.sh` 的逐 task 绑定**；
     affinity 全 `[0]` 的旧结果（如 `131298006`）作废。

## 8. 复现

```bash
cd ~/PyQCU
source ~/env.sh
# 1) 构建 PyQCU DCU（首次）
pyquda_use_torch
PYQCU_BUILD_JOBS=8 bash cpp/cuda/qcu/make-dcu.sh build
# 手工 Cython 桥命令见 skills/pyqcu-env-kunshan/SKILL.md
# 2) 冒烟
sbatch --gres=dcu:1 --ntasks=1 --cpus-per-task=2 \
    --time=00:30:00 refer/huzc/smoke_kunshan.sh
# 3) 生产 sweep（按 rank 分别提交，资源与 rank 匹配）
BENCH_RANKS=4 PHASE=sweep24 sbatch --gres=dcu:4 --ntasks=4 \
    --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh
# 单 rank c128 BiCGStab 混合精度对照（PyQCU/QUDA both）
BENCH_RANKS=1 PHASE=mixed_bicg sbatch --gres=dcu:1 --ntasks=1 \
    --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh
# 4-rank 混合精度补测（c64 cache + two-stage + 纯 c128 MG）
sbatch refer/huzc/probe_mixed_precision.sh
# L32 c128 BiCGStab 单臂重跑
BENCH_RANKS=4 PHASE=l32_c128 sbatch --gres=dcu:4 --ntasks=4 \
    --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh
# L24/L32 6 格矩阵（L32 可拆 CELLS="raw:point raw:wall raw:laplace"）
sbatch refer/huzc/run_kunshan_matrix.sh l24
CELLS="raw:point raw:wall raw:laplace" sbatch refer/huzc/run_kunshan_matrix.sh l32
# ABBA 最佳对（L24/L32）
BENCH_RANKS=4 PHASE=abba24_both sbatch --gres=dcu:4 --ntasks=4 --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh
BENCH_RANKS=4 PHASE=abba32_both sbatch --gres=dcu:4 --ntasks=4 --cpus-per-task=4 refer/huzc/run_kunshan_bench.sh
# L48 grid [2,1,1,4]：仅 PyQCU c128 MG（无 fine64）
SKIP_MG_C64=1 ONLY_PYCU_MG=1 USE_FINE64=0 sbatch refer/huzc/run_kunshan_best_mg_l48_grid214.sh
# 1/2/4-rank 的 2-rank 档
sbatch refer/huzc/run_kunshan_2rank.sh
# 由 JSON 实测产物重新生成 Markdown 镜像 + 真实 Excel 工作簿（xlsx 需 openpyxl）
python3 -m pip install --target data/tmp/kunshan-bench/pydeps openpyxl
python3 -B refer/huzc/make_measurements_workbook.py
# 解向量级验收（canonical .h5/.npy 直接比对，结果写入 solution_compare/）
sbatch --time=00:40:00 refer/huzc/run_kunshan_solution_verify.sh core24
sbatch --time=00:40:00 refer/huzc/run_kunshan_solution_verify.sh core32
sbatch --time=00:40:00 refer/huzc/run_kunshan_solution_verify.sh r2
sbatch --time=01:00:00 refer/huzc/run_kunshan_solution_verify.sh matrix24_stout
sbatch --time=00:50:00 refer/huzc/run_kunshan_solution_verify.sh matrix32_raw
sbatch --time=02:00:00 refer/huzc/run_kunshan_solution_verify.sh matrix32_stout
sbatch refer/huzc/run_kunshan_solution_verify_l48.sh
# 定向补跑单格/单臂（例如 L24 stout_laplace 缺失的 QUDA MG c128）：
# CELLS="stout:laplace" QCONFIG="bicg_c128" \
#   DCONFIG="bicg_c128_mixed,mg_n6_post8_c128" \
#   sbatch --time=00:25:00 refer/huzc/run_kunshan_solution_verify.sh matrix24_stout
# 磁盘紧张时把旧/部分解文件迁移到 ~/tmp（保留 MANIFEST，不删除证据）；
# 本次迁移清单：~/tmp/kunshan-migrated-20261215/MANIFEST.txt
# L24 1-rank 自旋基诊断（raw vs historical V；不要用于生产）
sbatch refer/huzc/run_kunshan_solution_check.sh
```

产物：`data/tmp/kunshan-bench/<lattice>/r<ranks>/<phase>/summary.json`、
`summary.md` 与每次运行的 `report.json`/`stdout.txt`/`stderr.txt`。

## 9. 交付物

| 路径 | 内容 |
|---|---|
| `refer/huzc/bench_pyqcu_pyquda.py` | 同输入编排器（计时/解析/门/ABBA，含混合精度配置） |
| `refer/huzc/srun_mpi_wrapper.sh` | batch 内多 rank 的 `srun --mpi=pmix --cpu-bind=cores` 绑定包装器 |
| `refer/huzc/probe_mixed_precision.sh` | L24 4-rank 混合精度补测（two-stage in-run c64 粗层 + 纯 c128 MG） |
| `refer/huzc/run_qcu_bistabcg_mixed.sh` | L24 1-rank standalone `applyCloverBistabCgQcu` c128 full vs G40 mixed（`PYQCU_CLOVER_BISTABCG_MIXED=1`） |
| `refer/huzc/run_kunshan_mixed_bicg.sh` | Legacy-MG `run_mixed()` 混合层级补测（历史误名脚本；配置现名 `mg_mixed_hierarchy`，非 Clover BiCGStab；L24/L32 r2 为 MG 数据；L24 r4 实测缺口,待补齐；不进 28 表 BiCGStab 对照） |
| `refer/huzc/quda_bicg.py` / `qcu_bicg.py` / `qcu_mg.py` | 统一输入/输出契约的独立 MPI 求解脚本（QUDA BiCGStab、PyQCU BiCGStab、PyQCU Legacy-MG）；统一 LIME/数组 gauge + QUDA 布局源场 + 统一 `solution`/`pyqcu.unified_solver.v1` JSON report；QCU 侧含 `quda_gauge_to_pyqcu`/`quda_fermion_to_pyqcu`/`pyqcu_fermion_to_quda` 维度转换 |
| `refer/huzc/unified_solver_common.py` | 上述三脚本共享的统一 CLI/输入解析、PyQCU↔PyQUDA 维度转换、解/报告原子写出 |
| `refer/huzc/run_kunshan_l24_extra.sh` | L24 4-rank standalone c64/c128、two-stage in-run、c128 MG（omp1）、L32 c128 重跑 |
| `refer/huzc/probe_mpi_binding.sh` | 4-rank 绑定/affinity 探针 |
| `refer/huzc/run_kunshan_best_mg_{l24,l32,l48}.sh` / `run_kunshan_best_mg_l48_grid214.sh` | 文档最佳 Legacy-MG 层级（E20/grid4/nv3/fine64/in-run）+ `--tune-solver` 的 L24/L32/L48 补测；L48 grid214 脚本含 `ONLY_PYCU_MG`/`SKIP_MG_C64`/`USE_FINE64`/`BUILD_BATCH_SIZE*` 开关 |
| `refer/huzc/run_kunshan_2rank.sh` | L24/L32 2-rank 最佳配置对照（1/2/4-rank 覆盖） |
| `refer/huzc/make_measurements_workbook.py` | 从 `data/tmp/kunshan-bench` JSON/TSV 自动生成 29 工作表实测数据工作簿（真实 `.xlsx` + Markdown 镜像；无手填耗时/残差；含解向量比对、自旋基诊断与 QCU 混合精度 BiCGStab 同实例对照派生表） |
| `refer/huzc/compare_solutions.py` | PyQCU `.h5` 与 QUDA `.npy`/HDF5 canonical 解逐点比较（relative_l2/max/norm/cosine；默认同基无 spin transform） |
| `refer/huzc/run_kunshan_solution_check.sh` | L24 1-rank raw vs 历史 `--spin-transform V` 诊断（证明当前路径 raw 同基、V 反而失配） |
| `refer/huzc/run_kunshan_solution_verify.sh` / `_l48.sh` | 解向量级验收作业（core24/core32/r2/matrix raw/stout + L48；启用 `--solution-compare --delete-solutions`；`CELLS`/`QCONFIG`/`DCONFIG` 可定向补跑；L48 需保持 `data/tmp` ≥20 GB 可用） |
| `refer/huzc/run_kunshan_quda_mg_l24.sh` | QUDA 4-rank MG 参数（post4/8/12/16、pre1、levels3）与 c128 mixed BiCGStab 对照 |
| `pyqcu/tools/tune.py` / `pyqcu/testing/simple/mpi/worker.py` | `TuneCache.save` 用 `tempfile.mkstemp` 唯一临时文件 + 重试/直接写回退；MPI worker 仅 rank 0 保存（`save_enabled=(rank==0)`），修复 2 节点 8 rank 的 ParaStor 并发 `os.replace` 冲突 |
| `logs/kunshan-v20261215.txt` | 2026-12-15 任务书快照（性能/解向量验收/自旋基/磁盘迁移/监控器任务书更新） |
| `refer/huzc/make_point_source.py` / `make_laplace_eigen_source.py` | point/wall 源与 refer/sush 式 laplace-eigen 源（eigen gauge stout 10×0.12、t0、spin0、ncv 300） |
| `refer/huzc/run_kunshan_sources_stout_l24_l32.sh` / `run_kunshan_eigen_l24_l32.sh` | wall、stout 1×0.125 LIME、laplace-eigen 输入准备 |
| `refer/huzc/run_kunshan_matrix.sh` | `[stout]×[point,wall,laplace-eigen]` 6 格实测矩阵（L24/L32） |
| `refer/huzc/smoke_tune_matrix.sh` | 1-DCU tune/迭代/stout-already-applied 代码路径冒烟 |
| `pyqcu/testing/simple/mpi/{solve_case,worker}.py` | `--tune-solver` 转发与候选/层级 key 扩展；每解迭代字段；`--stout-already-applied` |
| `refer/huzc/prestout_lime.py` | 可选预 smearing 写回 LIME |
| `refer/huzc/reparse_summary.py` | 报告重解析与 summary 重写 |
| `refer/huzc/run_kunshan_bench.sh` | Slurm 提交入口 |
| `refer/huzc/smoke_kunshan.sh` / `smoke_quda.sh` | 1 卡冒烟（PyQCU / QUDA） |
| `refer/huzc/README.md` | 最短用法与判据 |
| `skills/pyqcu-env-kunshan/` | 昆山环境技能（含构建/陷阱/基线） |
| `skills/pyqcu-env-kunshan/references/quda-dcu-full-build.md` | 满血 QUDA/DCU 构建树记录：`scidac` 的 `build.sh`/`build_common.sh`/`sub.sh`、CMake 选项（precision 14、MG nvec 6/24/32、Staggered/MILC/QDP、`QUDA_MAX_KERNEL_ARG_SIZE=0`）、3 个 HIP 源码补丁、已安装库指纹/RUNPATH（DTK 25.04.4）与 CMakeCache 26.04 陷阱、double-MG 边界与重建步骤 |
| `docs/kunshan_pyquda_pyqucu_benchmark.md` | 本任务书/报告 |
| `docs/kunshan_pyquda_pyqucu_measurements.xlsx` | 真实 Excel 全量实测数据工作簿（29 sheets = 00_README + 28 数据表；逐列表头批注 691 个、总批注 864 个、说明/注释行、冻结窗格、自动筛选、状态着色、FAIL/best 单元格注释，无手填耗时/残差；28 表仅真正 G40 Clover BiCGStab 同实例对照 + 5 行 实测缺口,待补齐；严重测试bug I31 更正 MG 混入） |
| `docs/kunshan_pyquda_pyqucu_measurements-xlsx.md` | 同源 Markdown 镜像工作簿（29 sheets：最佳对照、环境/输入/配置、矩阵、ABBA、2-rank、L48、330 tune 候选、setup 分项、冒烟/验证、sacct 台账、事故与源文件索引、解向量直接比对、自旋基诊断与 QCU 混合精度 BiCGStab 全部实例对照） |
| `refer/huzc/workbook_xlsx.py` | 真实 `.xlsx` 写出模块：title/desc/note 行、691 列表头 Comment、总批注 864 个、00_README 读数口径/图例/目录、FREEZE/筛选/状态着色；依赖 openpyxl（`pip install --target data/tmp/kunshan-bench/pydeps openpyxl`） |
| `pyqcu/testing/quda/benchmark_quda_lime_mpi.py` | h5py 惰性导入修复（`.npy` 源可用）；`--solution-output` 增加 `.npy` canonical 解输出（PyQUDA venv 无 h5py）；`--sloppy-precision single` 显式混合精度 c128 BiCGStab；`sample_contract` 只对 c128 MG 强制混合路径 |
| PyQCU `PYQCU_CLOVER_BISTABCG_MIXED` | 既有 c128 BiCGStab 混合精度开关（未改源码），在编排器中由 `bicg_c128_mixed` 显式启用 |
| `pyqcu/torch/{dslash,smear,tools}` 六个模块 | Python 3.8 postponed annotations 兼容修复 |
