---
name: pyqcu-env-kunshan
description: |
  当在昆山超算（SCNet 华东一区【昆山】/ `kshdnormal` / Hygon DCU Z100SM /
  DTK 25.04.4）上运行 PyQCU、PyQUDA 或 QUDA，或需要复现该机的模块、QUDA/
  PyQUDA 安装、PyQCU DCU 构建、MPI/DCU 作业模板时使用；覆盖双解释器隔离、
  登录节点资源纪律与 c64/c128 精度路径。
metadata:
  openclaw:
    emoji: 🖥️
---

# pyqcu-env-kunshan — 昆山超算的 PyQCU/PyQUDA 环境

本技能记录 **2026-12-14 实测通过** 的昆山超算（SCNet 华东一区【昆山】，
登录节点 `login01`–`login10`）环境。所有数字均来自本机命令或作业日志，
不是推断。

> **⚠ 2026-12-17 实测口径警示（Kunshan 历史基线）**：stab74-Kunshan 历史
> 6 格矩阵的 QUDA 运行是 `QUDA_ENABLE_TUNING=0`（tune-off），其 cuda-qcu MG
> 使用 `mg_best` E20/grid4444/nv3 + `--tune-solver`。历史 QUDA 行只能称为
> tune-off 基线，绝不能写成“满血 tuned QUDA”；AC9R 2026-12-17 对齐重测已用
> full QUDA + `--quda-tuning`（`QUDA_ENABLE_TUNING=1`、warmups≥1、保留
> tunecache/日志），对比时须注明 QUDA tune 状态不同，跨环境墙钟只作诊断；
> 详见 `logs/v202612170615.txt`、`skills/pyqcu-env-ac9r`。**2026-12-17 PM
> 第二次纠正**：AC9R aligned 重测的 `--max-iter 1000` 太低（改 5000）、
> `qcu_mg_smallE_*` 是假 MG（彻底剔除）、不得只展示 `best` 而应展开 qcu-mg
> 精确配置、汇总必须有独立 `true_final_residual`/`final_iterations`；新主数据
> 见 `logs/v202612172050.txt`、aligned 工作簿 v3（v2 历史 `logs/v202612170959.txt`；v2 qcu MG 行见下方第三次纠正作废）。
> **2026-12-17 晚第三次纠正**：v2 `qcu_mg_best_*` in-run 行因 null-builder
> `clover_odd_inv=clover_even_inv` 别名被 symmetric BiCGStab 当 A_oo^{-1}
> 而作废（FGMRES-GATE 关闭预条件，mu10 1934 it/9.34 s vs 显式 cache 51 it/
> 1.943 s；tuner 被迫选 mu35 4.28 s）。修复：null builder 强制
> `SYMMETRIC=0/EVEN=0` + C++ alias fail-closed；v3 重测并要求
> `preconditioner_gate_events==0`/`gate_disabled==False` + 显式 cache A/B；
> 证据 `logs/v202612172050.txt`。

## 先看这里：十条硬约束

0. **两个解释器，绝不能混用（最高优先级）**。

   | 用途 | 解释器 | 关键包 |
   |---|---|---|
   | PyQUDA / QUDA | `$PYQUDA_VENV/bin/python` = `/public/home/huzhch_p/.39Pyquda/bin/python` | Python 3.9.18、PyQUDA 0.10.51、pyquda_utils 0.10.51.post26、cupy 12.3.0、mpi4py 4.1.1 |
   | PyQCU（原生 DCU + torch） | `/public/home/jiangxy_1/.venv/bin/python` | Python 3.8.13、DTK torch 2.1.0a0（HIP 5.4.23453）、numpy 1.24.4、h5py 3.11.0、Cython 3.2.9 |

   **PyQUDA venv 里没有 torch**；`pyqcu/testing/__init__.py` 会 `import torch`，
   所以任何 PyQCU 入口在这个 venv 下都会 `ModuleNotFoundError`。反过来，
   PyQCU 的 Cython 桥是按 Python 3.8 构建的，Python 3.9 不能加载。
   `source ~/env.sh` 默认激活 PyQUDA venv；切 PyQCU 用 `pyquda_use_torch`，
   切回用 `pyquda_activate`。

1. **登录节点没有 DCU**。`rocm-smi` 报 `No DRM devices available`、
   `ls /dev/kfd` 不存在、`get hyhal driver version error!` 都是正常现象，
   不是设备或安装故障。真正的 DCU 验证必须 `sbatch` 到 `kshdnormal`。

2. **编译在登录节点做，`-j8`**。本机登录节点有 DTK 自带 nvcc
   （`/public/software/compiler/rocm/dtk-25.04.4/cuda/cuda/bin/nvcc`）、
   CMake 3.25.0、gcc 13.3.0。DCU 后端编译不需要设备；不要在 `kshdnormal`
   上花 DCU 机时做纯编译。

3. **资源上限（项目硬约束）**：同时存在的作业 ≤ 4；单作业
   `--ntasks ≤ 8`、`--cpus-per-task ≤ 4`、`--time ≤ 02:00:00`；
   L48（48³×96、c128）生产 MG 例外允许单作业 ≤ 16 tasks / ≤ 4 节点。
   提交前 `squeue -u $USER`；结束后 `scancel` 残留并确认队列为空。

4. **DTK 统一 25.04.4**。模块加载顺序（先 `unset LOADEDMODULES _LMFILES_`）：
   `apps/git/2.30.2`、`compiler/cmake/3.25.0`、`compiler/devtoolset/7.3.1`、
   `mpi/hpcx/2.11.0/gcc-7.3.1`、`compiler/gcc/13.3.0`、
   `compiler/dtk/25.04.4`。本机 `purge`/`unload` 不彻底；
   `module` 是 shell 函数，**不能接管道**。

5. **QUDA 是 jiangxy_1 的共享安装，只读**：
   `QUDA_PATH=/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906`，
   `libquda.so` 354,781,096 B，sha256 `904e2acb6310c4c68a37c8af8f266a3ebfd8411fd9ba36ca0ad886c1bca3b78e`，
   版本串 `1.1.0-d615172-dirty-gfx906`。其 RUNPATH 钉住 DTK 25.04.4 的
   HIP/BLAS 与 HPC-X 的 MPI，因此运行期不能随便换 DTK。
   PyQUDA venv 是 huzhch_p 的只读环境，**不要在里面 pip install**。
   **满血配置、build.sh/build_common.sh/sub.sh、CMake 选项、3 个源码
   补丁、double-MG 边界与重建步骤见
   `references/quda-dcu-full-build.md`**。注意：当前
   `build/quda-mpi-gfx906/CMakeCache.txt`（Jul 29 重配）写的是 DTK 26.04
   与多 arch，但已安装的 `libquda.so`（Apr 2，`build.log`）是 DTK
   25.04.4 + 单 gfx906 构建；以 `build.log`/RUNPATH 为准，重配时别误用
   当前 cache。

6. **PyQCU 的官方 `install.sh dcu` 在本机会在 `setup.py` 的
   `pyproject.toml` license 校验处失败**（`project.license` 二义性），
   与 DCU 无关。可用路径是两步法：
   `bash cpp/cuda/qcu/make-dcu.sh build`（CMake 3.25 本机可用）+ 手工
   cython/g++ 构建桥（见下文「构建 PyQCU DCU 后端」）。

7. **PyQCU 运行期环境**：
   `PYTHONPATH=$REPO` 必须在最前；`LD_LIBRARY_PATH` 需要
   `$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda`；`PYQCU_CUDA_LIB=$REPO/cpp/cuda/qcu/libqcu.so`；
   `QCU_LOG_DIR` 建议指向运行目录（原生日志是
   `$QCU_LOG_DIR/clover_multigrid.log`）。`libqcu.so` 必须同时复制到
   `pyqcu/cuda/libqcu.so`，因为桥的 rpath 是 `$ORIGIN`。

8. **生产拓扑是一卡一 rank**：`--gres=dcu:N --ntasks=N`，`srun`/`mpirun`
   默认让每个 rank 看到全部 N 张卡，由代码按 `local_rank` 选卡。
   **不要**手工 `export CUDA_VISIBLE_DEVICES=0`，也不要加
   `--gpu-bind=per_task:1`（会让 rank 1 越界）。
   **batch 脚本内必须用 `refer/huzc/srun_mpi_wrapper.sh`
   （`srun --mpi=pmix --ntasks=N --cpu-bind=cores`），不要直接跑 `mpirun`**：
   batch step 的 cpuset 只有单 CPU，`mpirun` 会让所有 rank 的
   `affinity_cpus=[0]`，PyQCU 假慢 10–100×。`mpirun` 只在交互式
   `srun --ntasks=1 --cpus-per-task=4 --mpi=pmix` 的 4-CPU cpuset 内可用。
   本机 LIME 的 `x,y,z,t` 轴与 PyQCU 的 t-only 分解
   `[1,1,1,N]` 兼容（T=64/96 可被 2/4/8 整除）。

9. **c64/c128 精度与混合精度口径**：
   - QUDA c64：`tol ≥ 1e-7`，常规 `1e-6`；`tol=1e-8` 会打满迭代后 FAIL
     （单精度地板 ~8.1e-8）。
   - QUDA c128：`tol ≥ 1e-15`，常规 `1e-8…1e-10`。
   - QUDA 的 c128 multigrid 需要 double MG 内核；本机 `libquda.so` 里
     含 `Double precision multigrid has not been enabled` 字符串，
     因此 c128 MG 只能走 QUDA 的**混合精度**路径（double 外层 + single MG
     内核，`benchmark_quda_lime_mpi.py --dtype c128 --solver mg` 会自动这样设）。
     本机实测可用（L24/L32 均 PASS，报告
     `parameter_contract.mixed_precision_mg=true`）。
   - QUDA c128 BiCGStab 默认均匀 double；**显式混合**用
     `benchmark_quda_lime_mpi.py --sloppy-precision single`（double 外层/真残差
     + single sloppy Krylov）。
   - **PyQCU CUDA c128 BiCGStab 混合精度有两条路径**：
     ① **standalone G40**：`applyCloverBistabCgQcu` 的
     `PYQCU_CLOVER_BISTABCG_MIXED=1`（c64 Krylov 递推 + c128 reliable
     true-residual 刷新/收尾；`lattice_clover_bistabcg.h` G40 段）。
     `solve_case.py --levels 1 --outer bicgstab` 走
     `applyCloverMultigridQcu` 的 `run_bicgstab_l`，设 G40 环境变量也是
     no-op。**2026-12-16 起 CUDA 多 rank G40 已实现并实测**（见
     `skills/pyqcu-cuda` 与 `logs/v202612161952.txt`；Kunshan stab75 实测时
     仅单 rank，`_mixed_should_run` 当时要求 `world_size==1`）。
     `PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE=1` 打印
     `mixed c64_iters=... c128_polish=... reliable_updates=...`。
     **严重测试bug I31 更正**：`applyCloverMultigridQcu` 的 `run_mixed()`
     （Legacy-MG 混合层级：2 层 c128 fine + c64 coarse/fine64，BiCGStab
     外层；历史误名 `bicg_c128_mixed_mg`，现名 `mg_mixed_hierarchy`）**不是
     Clover BiCGStab 求解器**，不能作为多 rank 混合精度 BiCGStab 数据，也
     不能与 `bicg_c128` 比较；L24/L32 r2 补测与 `mg_best_c128` 行均为 MG 数据，
     保留在原表并标注 Legacy-MG。真正 G40 BiCGStab mixed 的 Kunshan 仅
     L24 r1 一档；**工作簿 28 表 5 个多 rank 缺口行已用 AC9R full-build QUDA
     （该批 `QUDA_ENABLE_TUNING=0` tune-off 历史口径，非满血 tuned）同实例实测填充**
     （cuda-qcu 最终库 `d48247b2…`，QUDA `0ef07a60…`，L24 r2/r4、L32 r2/r4、
     L48 r8 raw point；2026-12-17 全 5 场景以最终库复测，cuda-qcu full/mixed/c64
     当时快于 tune-off QUDA，见 benchmark §6.9、`logs/v202612170154.txt` 与 §6.10；
     满血 tuned QUDA 对齐重测主数据见 `logs/v202612170615.txt`、aligned 工作簿、
     benchmark §6.10.1）。
     AC9R 早先 KUPL 2-rank smoke job 75320465（8³×16，full 0.514 s/60 it/
     9.788e-11 vs mixed 0.405 s/60 it/9.151e-11；logs/v202612090617.txt）
     为 KUPL 端数据、不属 Kunshan。
   - PyQCU two-stage（c64 MG 阶段 + c128 抛光）是另一条混合路线：
     设 `PYQCU_MG_COARSE_C64=1` 即可，**不需要 coarse cache**——
     `solve_case.py` 在 `--levels 2` 且不传 `--coarse-cache` 时走
     `build_in_run_mg_assets`，该变量让 in-run 粗层按 complex64 构建并
     设置 stage runtime 的 `_MG_NUM_LEVEL_`。不设该变量时 in-run 粗层
     按 c128 构建，stage 分支不触发，`_MG_NUM_LEVEL_` 保持 0 而报错。
     冷 `build_full_mg_cache.py` 只是可选路径，L24 4-rank 在 16 GiB 上
     会 OOM（作业 131306996），不要把它当必需。
   - PyQCU c64 全部均匀单精度；c128 BiCG 默认均匀双精度；c64 独立真残差
     实测约 4e-7（atol 1e-6）；c128 约 7e-9（atol 1e-8）。

## 快速套用（已配置好的本机）

```bash
source ~/env.sh                  # 模块 + DTK + CUDA 兼容层 + QUDA/PyQUDA venv
pyquda_info                      # 导入级验证，不需要 DCU
pyquda_use_torch                 # 切到 python3.8 + DTK torch
python -c "import torch; print(torch.__version__, torch.version.hip)"
pyquda_activate                  # 切回 PyQUDA venv

# 登录节点自检（不需要 DCU）
echo "QUDA_PATH=$QUDA_PATH"
sha256sum "$QUDA_PATH/lib/libquda.so"
ls -l "$HOME/PyQCU/cpp/cuda/qcu/libqcu.so" "$HOME/PyQCU/pyqcu/cuda/libqcu.so"
```

`~/env.sh` 是 `~/configure/lib/kunshan-v20261214/env.sh` 的软链接；
`~/configure/env.sh` 是仓库公共入口。修改这两个文件会改变本机生效配置，
改前先读 `kunshan-v20261214/setup.md`。

## 构建 PyQCU DCU 后端（2026-12-14 实测）

```bash
source ~/env.sh
pyquda_use_torch
export OMP_NUM_THREADS=4
export PYQCU_BUILD_JOBS=8

# 1) 原生库（CMake 3.25 + DTK nvcc；约 10-15 min，37 个 .cu）
cd "$HOME/PyQCU"
bash cpp/cuda/qcu/make-dcu.sh build
# 产物：data/build/cuda-qcu-dcu/libqcu.so 与 cpp/cuda/qcu/libqcu.so

# 2) Cython 桥（不要用 python setup.py build_ext，会踩 pyproject license）
PY=/public/home/jiangxy_1/.venv/bin/python
INC_PY=$($PY -c "import sysconfig;print(sysconfig.get_paths()['include'])")
INC_NP=$($PY -c "import numpy;print(numpy.get_include())")
EXT=$($PY -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
$PY -m cython -3 --cplus -I pyqcu/cuda/qcu -I cpp/cuda/qcu/python \
    -o data/tmp/qcu_bridge.cpp pyqcu/cuda/qcu/qcu.pyx
g++ -O3 -std=c++11 -fPIC -c data/tmp/qcu_bridge.cpp -o data/tmp/qcu_bridge.o \
    -I"$INC_PY" -I"$INC_NP" -I pyqcu/cuda/qcu -I cpp/cuda/qcu/python
g++ -shared -o "pyqcu/cuda/qcu$EXT" data/tmp/qcu_bridge.o \
    -L cpp/cuda/qcu -lqcu -Wl,-rpath,'$ORIGIN' \
    -Wl,-rpath,"$PWD/cpp/cuda/qcu" \
    -Wl,-rpath,"$(dirname "$(g++ -print-file-name=libstdc++.so.6)")"

# 3) 桥在 $ORIGIN 找 libqcu.so
cp -f cpp/cuda/qcu/libqcu.so pyqcu/cuda/libqcu.so

# 4) 导入级验收（登录节点即可；不 init 设备）
PYTHONPATH="$PWD" LD_LIBRARY_PATH="$PWD/cpp/cuda/qcu:$PWD/pyqcu/cuda:$LD_LIBRARY_PATH" \
  "$PY" -c "import pyqcu.cuda.qcu as q; print(q.__file__)"
```

注意：CMake 会给 nvcc 传 `-forward-unknown-to-host-compiler`，DTK dcc 会打印
`Warning: Current not support ...`；这是警告，不影响产物。构建日志里
`void function is missing a return statement` 等警告也是既有源码的，不是本机缺陷。

## 作业模板（`kshdnormal`，一卡一 rank）

```bash
#!/bin/bash
#SBATCH --job-name=kunshan-dcu
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2          # 4 tasks × 2 = 8 核，≤ 每作业 8 核约束
#SBATCH --gres=dcu:4
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/kunshan-%j.out
set -uo pipefail
cd "${PYQCU_ROOT:-$HOME/PyQCU}"
source "$HOME/env.sh" >/dev/null 2>&1
# PyQUDA 侧：
#   "$PYQUDA_VENV/bin/python" pyqcu/testing/quda/benchmark_quda_lime_mpi.py ...
# PyQCU 侧：
#   pyquda_use_torch; python pyqcu/testing/simple/mpi/solve_case.py --backend cuda ...
```

多进程实测（2026-12-14，作业 131287802，`kshdnormal`，1 节点 2 DCU）：
`mpirun -n 2 --oversubscribe`、`grid [2,1,1,1]`，rank 0/1 分别使用 GPU0/GPU1，
QUDA 日志确认双向 P2P（`Peer-to-peer enabled ... dir=0/1`），两 rank 恒等
gauge Wilson invert 均成功，`MPIRUN_RC=0`。真实算例（作业 131288067）：
`Inform_clover_U(-1)` = L12×32 真实 gauge 按子格 MPI 读取，
`mq=-0.2770`、`coeff=vI0^-3` 分布式 invert 18.9 s，启动时从 tuning 缓存
载入 91 组参数，`MPIRUN_RC=0`。

## 共享输入约定

- LIME 规范场：`~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`
  （24³×64，csw 1.160920226，Mass −0.277，509,748,592 B）；
  `..._ms-0.2400_L32x64_cfg_11000.lime`（32³×64，1,208,077,112 B）；
  `..._ms-0.2400_L48x96_cfg_7000.lime`（48³×96，csw 1.160920225783，
  6,115,435,952 B）。
- 规范场读取：PyQCU 用 `pyqcu.testing.simple._lime.read_lime_gauge` /
  `read_lime_gauge_slab`（QDP `[dir,t,z,y,x,3,3]`）；QUDA 用
  `benchmark_quda_lime_mpi.py` 自带的本地 slab 读取。
- 源：规范布局 `[spin,color,x,y,z,t]`、complex128 HDF5 `/data`。
  性能对照统一用点源 `point_source(latt, [0,0,0,0])`（全 spin/color），
  同一个 HDF5 同时喂给两侧；不要一边点源一边高斯源。
  **`[是否 stout]×[源]` 矩阵输入**（`refer/huzc` 脚本已生成）：
  - wall 源：`make_point_source.py --kind wall`，固定 `t=0` 全空间/全
    spin/color，HDF5+npy；L24/L32 产物在 `data/tmp/kunshan-bench/`。
  - stout 1×0.125 LIME：`prestout_lime.py`（`staple_convention=quda`,
    `dir_ignore=4`）写 `stout1_rho0.125_{L24x64_cfg_9950,L32x64_cfg_11000}.lime`；
    两侧读同一文件并传 `--stout-already-applied`（QUDA `--stout-steps 1`、
    PyQCU `--stout-nstep 1`），只记录 provenance 不重复 smearing。
  - refer/sush 式 laplace-eigen 源：`make_laplace_eigen_source.py`——
    本征规范场＝原始 LIME stout 10×0.12（dir_ignore=4, quda），取 t=0
    空间 link 的 3D 协变色 Laplacian 最低 Ritz（`laplacian_eigenpairs`,
    backend cuda, complex128, ncv=300, tol/atol 1e-6），源仅
    `spin=0, t=0` 非零。L24 λ=0.07657117/Ritz 9.96e-7/converged；
    L32 λ=0.07155152/Ritz 1.61e-4/partial（参考 λ≈0.071554、Ritz 8.45e-4）。
    10 步 stout 的 `U†U−I` 约 5e-10（1 步 ~5e-13），单位性阈值须 ≤1e-7。
  - L48 point 源：`source_point_48x48x48x96_c128.{h5,npy}`（各 ~2.04 GB）。
- 边界：生产对照统一 `--t-boundary -1`（反周期时间边界）。
  PyQCU 走 `set_ptrs[100]` 相位字，QUDA 走 `LatticeInfo(t_boundary=-1)`。

## 已知陷阱

| 症状 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | 在 PyQUDA venv 里跑 PyQCU 入口 | `pyquda_use_torch` 切到 python3.8 |
| `import pyqcu` 后 `No module named 'pyquda'` | 在 PyQCU venv 里跑 QUDA 入口 | 用 `$PYQUDA_VENV/bin/python` |
| `python setup.py build_ext` 报 `project.license` | setuptools 对 pyproject 的旧校验 | 走 make-dcu.sh + 手工 cython/g++ |
| `libqcu.so: cannot open shared object file` | 桥的 `$ORIGIN` 目录没有库 | `cp cpp/cuda/qcu/libqcu.so pyqcu/cuda/` |
| `GLIBCXX_3.4.20 not found` | 系统 libstdc++ 太旧 | `snoc` 环境已把 gcc 13.3 lib 放进 `LD_LIBRARY_PATH`；构建桥时加 rpath |
| PyQCU in-run MG setup 或 1-rank c128 solve 被 `SIGKILL`（rc=137），`sacct` 显示 `OUT_OF_ME+` | 2 CPU → 7.1 GB 主机内存不足；L24 1-rank 的 null/stencil 构建与 c128 场/Clover 都超限 | `--cpus-per-task=4`（14.3 GB/rank）；4-rank 生产也用 4 CPU/rank。MG 可用 in-run（无需 cache）；这是主机内存，不是 DCU OOM |
| QUDA 基准 `ModuleNotFoundError: torch` | `_load_array_backend()` 默认 `PYQCU_QUDA_ARRAY_BACKEND=torch`，而本机 PyQUDA venv 是 cupy-only | 作业内 `export PYQCU_QUDA_ARRAY_BACKEND=cupy` |
| QUDA 基准报 `PyQuda/QUDA parameter contract failed: ... environment_tuning_disabled: False` | `~/env.sh` 默认 `QUDA_ENABLE_TUNING=1`；旧基线/历史 tune-off 对照要求受控计时为 0；2026-12-17 起对齐满血 tuned 对照必须 `QUDA_ENABLE_TUNING=1` + `--quda-tuning` + `warmup>=1` 并保留 tunecache/日志 | 历史 tune-off 作业内 `export QUDA_ENABLE_TUNING=0`；对齐 best-config / 满血 tuned 对照用 `run_ac9r_aligned.sh` 的协议（`--quda-tuning`、`QUDA_RESOURCE_PATH`、tunecache 证据） |
| QUDA c64 非 MG 报 `mixed_precision_mg: False` 契约失败 | 旧代码把描述性状态当硬门 | 已修为记录项；只对 c128 MG 强制为 True |
| QUDA MG `nvec=24` 1-rank 报 `Failed to allocate device memory of size 1019215872`（stdout 先出现 9.5 GB 分配） | 16 GB DCU 放不下 nvec24 的 MG 层级（不是“未实例化”） | 1 rank 用 `nvec=6`；4 rank 分域后 n24 可再试，OOM 即降 nvec |
| PyQCU `--two-stage --levels 2` 报 `Clover Multigrid: _MG_NUM_LEVEL_=0 is outside [1,5]` | 未设 `PYQCU_MG_COARSE_C64=1`：in-run 粗层按 c128 构建，stage runtime 的层数未设置（不是缺 cache） | 设 `PYQCU_MG_COARSE_C64=1` + in-run（不传 `--coarse-cache`）即可；不必建 cache |
| PyQCU 冷 `build_full_mg_cache.py --levels 2` 在 4-rank L24 报 `CUDA error 0002 "out of memory"` / VMFault | 冷 cache builder 在 16 GiB 上内存不足；in-run 不需要它 | 用 in-run setup（`solve_case.py` 不传 `--coarse-cache`）；in-run L24 4-rank 实测 32.6 s（c64）/41.5 s（c128） |
| PyQCU MG 用了 `grid2/E12/mu20` 却当成“最佳 MG” | 文档最佳 Legacy-MG 是 `E20`（`--dof 12 20`）、`--mg-grid 4 4 4 4`、`--nv-iters 3`、`--coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5`、in-run、c128 用 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`；outer/mu 用 `solve_case.py --tune-solver`（`pyqcu.tools.tune`）选 | 用 `bench_pyqcu_pyquda.py` 的 `mg_best_c64`/`mg_best_c128`；逐解迭代数看报告 `iterations`/`iterations_per_solve` |
| L48 in-run MG 报 `KERNEL VMFault`（`multigrid_local_orthogonalize_cgs2`）或 `CUDA distributed null-vector setup failed` | Legacy in-run MG 的 null vector 在 t/2 checkerboard 布局上，`fine_odd=(lx,ly,lz,local_t/2)` 必须能被 `mg_grid` 整除；L48 grid [1,1,1,8] 给 local_t=12 → fine_odd_t=6，`6 % 4 ≠ 0`，原先静默 floor 成 `coarse_t=1` 导致 blocked 布局越界 | 已加 fail-closed 校验（`_distributed_mg_cache.py`）；L48 8 rank 用 grid `[2,1,1,4]`（fine_odd [24,48,48,12] → coarse [6,12,12,3]）。4 rank 1 节点 grid `[1,1,1,4]` 也给 fine_odd_t=12，但 16 GB DCU 可能放不下 null/Lonv 缓冲 |
| `/public` 50 GB 配额写满，正在运行的作业写 report 时 ENOSPC 失败 | DCU HSA 崩溃在 cwd 生成 `core.<pid>`（每个 3–6 GB，一次 8 rank VMFault 即 >20 GB）；**Slurm task 启动会重置 rlimit，wrapper 的 `ulimit -c 0` 不够** | 在 `worker.py`/`solve_case.py`/`benchmark_quda_lime_mpi.py` 的 `main()` 入口 `resource.setrlimit(RLIMIT_CORE,(0,0))`；发现 core 立即清理并查 `df -h`；矩阵作业用 `bench_pyqcu_pyquda.py --resume` 复用已 PASS 的 `report.json` |
| L48 in-run MG 在 `comm.gather(local_gauge)` 报 `MPI_ERR_ARG` | LIME 路径原走全局 gauge gather；L48 全局 gauge ~3 GB > mpi4py pickle 2^31 字节上限 | 已加 `_lime_gauge_patch`（按连续 run 直接从 LIME 读本 rank 周期 patch，无 MPI gather）；worker 把 .lime 传入 `gauge_patch_path` |
| L48 MG `torch.cuda.OutOfMemoryError`（null-vector copy 3.3 GiB） | `build_coarse_assets` 总是新分配 4 个 patch Clover 张量再拷贝，L48 grid214 patch fine_odd 1.84M 点、单个 2.1 GB；4 新 + 2 supplied = 12.7 GB | 已改为直接复用兼容的 supplied CUDA Clover 张量（原地），拷贝前 `empty_cache`，stencil 建完释放 patch Clover |
| L48 MG `multigrid.cu:3398` OOM（第一次，旧 null 缓存） | 正交化后旧 3.3 GiB null-vector 仍在 torch 缓存 | 已加 `flat_null=None; torch.cuda.empty_cache()` 释放旧 buffer |
| L48 MG `multigrid.cu:3398` OOM（第二次，batch32） | tagged stencil 分配 `src_batch+schur_batch = 2*run_group*field`；旧默认 `--build-batch-size 32` 在 L48 patch（field=337.5 MiB）需 ~21 GiB | 2026-12-18 起 qcu-mg 驱动默认已是 `--build-batch-size 4`（2.64 GiB）；显式设大 batch 时 L48 仍须用 4，L24/L32 可用 4–32 |
| L48 null-vector 构建 `make_clover_all` HSA `Illegal_instruction` | `_build_cuda_null_vectors` 在 ~382 MB torch H2D 拷贝后未同步就在 QCU 非阻塞流上启 Clover 内核（`_build_patch_clovers` 已有同类修复） | 已在 `_build_cuda_null_vectors` 加 `torch.cuda.synchronize(device)` |
| 矩阵/stout 作业重跑已完成格 | 旧 orchestrator 会重跑全部 run | `run_kunshan_matrix.sh` 已传 `--resume`（`report.json` 能解析为 PASS 才跳过；严格门 FAIL 的 run 仍重跑）；L32 6 格可拆 `CELLS="raw:point ..."` |
| stout 1×0.125 规范场在 mass=−0.277 下 BiCGStab 迭代暴涨到 474–698 / 甚至 max-iter | stout smearing 改变规范场临界质量，该质量下算符近奇异（两侧迭代一致：c64 482/474、c128 698/661；MG 26/39） | 这是物理条件数不是 bug；stout×wall PyQCU c64 均匀 BiCGStab 2000 迭代未到 1e-6（真残差 2.06e-6，严格门 FAIL），需 MG（23 it/0.9022 s）；MG tune 胜者从 raw 的 `bicgstab` 变为 `fgmres-mu8`/`mu6-pre4` |
| QUDA benchmark 的 `--stout-steps` 在本机失败（KUPL lib 缺失） | QUDA benchmark 的 stout 走 `pyqcu.kupl.qcu.stout_smear`，昆山未建 KUPL 库 | 用 `refer/huzc/prestout_lime.py` 预先 smearing 写 LIME（`stout 1×0.125 dir_ignore=4 quda`），两侧读同一文件；QUDA `--stout-steps 1 ... --stout-already-applied`，PyQCU `--stout-nstep 1 ... --stout-already-applied` |
| 设了 `PYQCU_CLOVER_BISTABCG_MIXED=1` 但输出没有 `mixed c64_iters=...` | ① `solve_case.py` 的 MG entry（levels=1）走 `run_bicgstab_l`，不读该 G40 环境变量（no-op）；② Kunshan stab75 时 standalone entry 的 `_mixed_should_run` 只接受 `world_size==1`（2026-12-16 起多 rank 已支持并实测） | G40 用 standalone `pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py`（多 rank 加 `--mixed-precision`；`run_qcu_bistabcg_mixed.sh` 为旧单 rank 脚本）；**AC9R 5 场景多 rank G40 与 full-build（该批 QUDA_ENABLE_TUNING=0 为历史 tune-off，非满血 tuned）QUDA 对照见 logs/v202612161952.txt / logs/v202612162210.txt / logs/v202612170154.txt（最终库 d48247b2，L48 full 默认 odd-Schur 1.23849 s/1.15×）/ 任务书 §6.9；对齐 tuned 重测主数据见 logs/v202612170615.txt、aligned 工作簿与 §6.10.1，负结果见 logs/v202612162330.txt，工作簿 28 表缺口行已填充**；`run_mixed()`/`mg_best_c128` 是 Legacy-MG 混合层级（非 BiCGStab，严重测试bug I31），不得当作混合精度 BiCGStab |
| `srun: error: Unable to confirm allocation for job ...: Socket timed out on send/recv operation` | Slurm 控制器/steps 瞬时超时，worker 未启动（不是求解失败） | 重跑该臂；不要把该 FAIL 当数值结果 |
| bash 脚本报 `stout_flag[@]: unbound variable` / `args[@]: unbound variable`（计算节点 bash 4.2 + `set -u`） | bash 4.2 把空数组 `"${arr[@]}"` 当未绑定变量 | 用 `${arr[@]+"${arr[@]}"}`，或只在非空时展开 |
| 4-rank PyQCU 慢到 ~10 s，报告 `affinity_cpus` 全是 `[0]` | batch 脚本内 `mpirun` 继承了 batch step 的单 CPU cpuset | 用 `refer/huzc/srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=N --cpu-bind=cores`）；全 `[0]` 的 4-rank 结果作废 |
| 登录节点 `rocm-smi` 无设备 | 登录节点无 DCU | 提交 `kshdnormal`，不要据此判定设备故障 |
| `get hyhal driver version error!` | 登录节点无 DCU，libhyhal 探测失败 | 正常噪声 |
| UCX 报 `mlx5_* not available` | 登录节点无 IB | 正常；计算节点按实际网络解析 |
| zsh `parse error near '|'` | `/etc/profile.d/rocm-gcc-mpi-default.sh` 的 bash 语法 | 与功能无关；不要改系统文件 |
| `mpirun` 报 `prterun-exec-failed` | 这是 AC9R 的历史现象 | 昆山 `mpirun` 实测可用 |

## 满血 QUDA（DCU）配置经验（`scidac` 共享构建树）

> 这里“满血”指完整功能构建；历史基准（stab74/75）采用 `QUDA_ENABLE_TUNING=0`
> tune-off，不是 tuned 结果；tuned 对照必须按上方 2026-12-17 警示开启
> `QUDA_ENABLE_TUNING=1` + `--quda-tuning` 并保留 tunecache/日志。

详见 `references/quda-dcu-full-build.md`；要点：

- 树：`/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac`（`build.sh` +
  `build_common.sh` + `sub.sh`；`quda/` 源码；`build/quda-mpi-gfx906`；
  `install/quda-mpi-gfx906`；`build.log`）。
- 脚本：`build.sh` 设 `SHARED_LIBS=ON, GPU_ARCH=gfx906, OFFLINE=1,
  JOBS=32, BUILD_PYQUDA=2`；`BUILD_PYQUDA` 块打开
  `QUDA_CLOVER_WILSON/STAGGERED/MULTIGRID=ON`、`QUDA_CLOVER_DYNAMIC=OFF`，
  `BUILD_QUDA_MPI=2`；`build_quda` 统一带 `-DQUDA_DIRAC_DEFAULT_OFF=ON`
  和 `-DQUDA_CLOVER_DYNAMIC/RECONSTRUCT`；`quda-mpi-gfx906` 额外传
  `-DQUDA_TARGET_TYPE=HIP -DQUDA_MAX_KERNEL_ARG_SIZE=0 -DQUDA_MPI=ON`。
- 生效配置：`QUDA_PRECISION=14`（`HALF;SINGLE;DOUBLE`）、
  `QUDA_MULTIGRID=ON`、`QUDA_MULTIGRID_NVEC_LIST=6,24,32`、
  `QUDA_MULTIGRID_MRHS_LIST=16`、`QUDA_MAX_MULTI_RHS=16`、
  `QUDA_MAX_MULTI_BLAS_N=4`、`QUDA_DIRAC_WILSON/CLOVER/STAGGERED/LAPLACE/COVDEV=ON`、
  `DOMAIN_WALL/TWISTED_*=OFF`、`QUDA_CLOVER_DYNAMIC/RECONSTRUCT=OFF`、
  `QUDA_RECONSTRUCT=7`、`QUDA_MPI=ON`、`QUDA_QMP/QIO=OFF`、
  `QUDA_INTERFACE_MILC/QDP=ON`、`QUDA_BUILD_NATIVE_FFT/LAPACK=ON`、
  `QUDA_CLOVER_CHOLESKY_PROMOTE=ON`、`QUDA_BLAS_PREFETCH_TYPE=THREAD`；
  离线 `CPM_0.40.2.cmake`（sha `c8cdc32c…`）与 Eigen 3.4.0 包
  （`e67c494c…tar.bz2`，sha `98d24493…`）按 sha256 预放。
- 已安装库：DTK **25.04.4** `dcc`（Clang 17.0.0）+ hpcx 2.11.0/gcc-7.3.1
  + devtoolset-7；`readelf -d` RUNPATH 指向 dtk-25.04.4；`build.log`
  的 `-- Building for GPU Architectures: gfx906`。当前 CMakeCache
  的 DTK 26.04/多 arch 是后来的重配，不是已安装库（见硬约束 5）。
- 源码补丁（3 个文件，完整 diff 见 reference）：
  1. `cmake/find_target_cuda_dependencies.cmake` 删 `enable_language(CUDA)`；
  2. `cmake/find_target_hip_dependencies.cmake` 删 `enable_language(HIP)`；
  3. `lib/targets/hip/quda_api.cpp` 的 `qudaLaunchKernel` 先用
     `hipFuncAttributes` 检查 `tp.block` 线程数 > `maxThreadsPerBlock`
     则返回 `hipErrorLaunchFailure`，否则 `hipLaunchKernel`。
- **double MG 边界**：`include/multigrid.h` 的
  `//#define GPU_MULTIGRID_DOUBLE` 在 `#ifdef HOST_DEBUG` 内，未启用；
  共享 lib 含 `Double precision multigrid has not been enabled`，c128 MG
  只能走混合精度（double 外层 + single MG）。要真正 double MG：把
  `#define GPU_MULTIGRID_DOUBLE` 移到 HOST_DEBUG 外，并关闭
  `QUDA_DIRAC_STAGGERED`/`QUDA_DIRAC_DOMAIN_WALL`（否则 staggered
  coarse-op 模板编译失败；历史作业 75226102 / `logs/v202612072035.txt`）；
  重建后用 `strings` 验证；共享树只读，复制到 `data/**` 重建。

## 读取分支

- 满血 QUDA/DCU 配置与源码补丁：`references/quda-dcu-full-build.md`
- 环境原始配置与完整经验：`/public/home/sunpeng_1/configure/lib/kunshan-v20261214/{env.sh,setup.md,AGENTS.md}`
- 本机 PyQUDA / QUDA 版本、tuning：`env.sh` 的 `QUDA_RESOURCE_PATH`、`QUDA_ENABLE_TUNING`
- PyQCU 构建与运行：本页「构建 PyQCU DCU 后端」
- 跨后端性能对照：`refer/huzc/bench_pyqcu_pyquda.py` 与
  `docs/kunshan_pyquda_pyqucu_benchmark.md`
- 全量实测数据工作簿（29 sheets，含解向量比对表与 28 表 QCU 混合精度
  BiCGStab 全部实例同实例对照；JSON 自动生成）：
  真实 Excel `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（含逐列表头批注、
  说明/注释行、冻结/筛选/状态着色）与同源 Markdown 镜像
  `docs/kunshan_pyquda_pyqucu_measurements-xlsx.md`
  （生成脚本 `refer/huzc/make_measurements_workbook.py` + `workbook_xlsx.py`）
- 统一输入/输出契约的独立求解脚本：`refer/huzc/{quda_bicg,qcu_bicg,qcu_mg}.py`
  （共享 `unified_solver_common.py`；LIME/数组 gauge + QUDA/PyQUDA 布局源场 +
  统一 `solution.npy/.h5` 与 `pyqcu.unified_solver.v1` JSON report；QCU 侧
  `quda_gauge_to_pyqcu`/`quda_fermion_to_pyqcu`/`pyqcu_fermion_to_quda` 维度转换）
- 解向量级验收与 spin 基事实：`refer/huzc/compare_solutions.py`、
  `run_kunshan_solution_verify.sh` / `_l48.sh`；当前 `solve_case.py` 与
  `benchmark_quda_lime_mpi.py`（PyQUDA 0.10.51/pyquda_utils）默认输出同基
  canonical `[spin,color,x,y,z,t]` 解，**不要**加历史 `--spin-transform V`
  （L24 r1 raw point 实测直接解差 c64 `2.60e-6`、c128 `2.69e-8`；加 V 反变
  `0.712`）；工作簿 `26_SolutionComparison` 记录全部验证对。
- 2026-12-15 当日任务书与监控器任务书快照：`logs/kunshan-v20261215.txt`
  （含解向量验收汇总、磁盘迁移与最终资源台账）。

## 实测基线（本任务实测，持续更新）

详细实测数字与故障记录已迁入 `references/kunshan-benchmark-baseline.md`；
完整任务书见 `docs/kunshan_pyquda_pyqucu_benchmark.md`。要点（2026-12-15）：

- 最佳 raw point solve median（QUDA/PyQCU）：L24 c64 0.0727/0.1150 s
  （1.58×）、c128 mixed 0.1100/0.2083 s（1.89×）；L32 c64 0.1375/0.2132 s
  （1.55×）、c128 mixed 0.2046/0.4457 s（2.18×）；L48 8-rank grid214
  c64 0.3601/0.4147 s（1.15×）、c128 mixed 0.5969/0.8720 s（1.46×）。
  1/2/4-rank 全覆盖（2-rank 1.23–1.94×）；L24/L32 ABBA 与 sweep 一致。
- PyQCU 最佳 Legacy-MG：L24 c64 0.1340 vs QUDA MG 0.1470 s（1.10×）、
  c128 0.8522 vs 0.1794 s（4.75×）；L32 c64 0.2468 vs 0.2640 s（1.07×）、
  c128 0.8435 vs 0.3365 s（2.51×）；L48 grid214 c64 0.7019 vs 0.6485 s
  （1.08×，setup 152.8 s）、c128 1.2977 vs 0.8190 s（1.58×，无 fine64，
  16 GB 显存限制，setup 160 s）。
- stout 1×0.125 近奇异：c64 均匀 BiCG 474–2000 it，PyQCU c64 BiCG 在
  wall/laplace 严格门 FAIL；MG 是 c64 必要加速器（L24/L32 PyQCU MG
  快 QUDA MG 1.1–1.36×），c128 上 QUDA MG 最快。laplace 最差（c128
  仅 QUDA MG/mixed 与 PyQCU BiCG PASS；PyQCU MG 差 11% FAIL）。
- 关键修复：in-run MG `fine_odd % mg_grid == 0` 校验、`_lime_gauge_patch`
  直接读 LIME（绕开 gather >2 GiB）、Clover 复用/旧 null buffer 释放、
  `_build_cuda_null_vectors` gauge H2D 流同步、L48 `build-batch-size`
  4/2、`RLIMIT_CORE=0`、orchestrator `--resume` 与矩阵 `CELLS`。


## 维护约定

本机软件栈变化（DTK、QUDA 安装、PyQUDA venv、分区限制）后必须同步本页
硬约束与实测基线；修改后运行：

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py
bash skills/pyqcu-form/form-audit.sh
git diff --check
```
