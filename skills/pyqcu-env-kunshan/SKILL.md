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
   - **PyQCU c128 BiCGStab 支持显式混合精度**：
     `PYQCU_CLOVER_BISTABCG_MIXED=1`（c64 Krylov 递推 + c128 reliable
     true-residual 刷新/收尾；`lattice_clover_bistabcg.h` G40 段）。
     **只有 standalone `applyCloverBistabCgQcu`
     （`pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py`）实现该开关**；
     `solve_case.py --levels 1 --outer bicgstab` 走
     `applyCloverMultigridQcu` 的 `run_bicgstab_l`，设了环境变量也是
     no-op。**当前原生门槛仅单 rank**（`_mixed_should_run` 要求
     `world_size==1`），4-rank 会自动回退 full c128；
     `PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE=1` 在 stdout 打印
     `mixed c64_iters=... c128_polish=... reliable_updates=...`。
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

# 1) 原生库（CMake 3.25 + DTK nvcc；约 10-15 min，34 个 .cu）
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
| QUDA 基准报 `PyQuda/QUDA parameter contract failed: ... environment_tuning_disabled: False` | `~/env.sh` 默认 `QUDA_ENABLE_TUNING=1`，基准要求受控计时为 0 | 作业内 `export QUDA_ENABLE_TUNING=0`（与 `run_mg_pair_job.sh` 一致） |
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
| L48 MG `multigrid.cu:3398` OOM（第二次，batch32） | tagged stencil 分配 `src_batch+schur_batch = 2*run_group*field`；默认 `--build-batch-size 32` 在 L48 patch（field=337.5 MiB）需 ~21 GiB | L48 用 `--build-batch-size 4`（2.64 GiB）；L24/L32 默认 32 无碍 |
| L48 null-vector 构建 `make_clover_all` HSA `Illegal_instruction` | `_build_cuda_null_vectors` 在 ~382 MB torch H2D 拷贝后未同步就在 QCU 非阻塞流上启 Clover 内核（`_build_patch_clovers` 已有同类修复） | 已在 `_build_cuda_null_vectors` 加 `torch.cuda.synchronize(device)` |
| 矩阵/stout 作业重跑已完成格 | 旧 orchestrator 会重跑全部 run | `run_kunshan_matrix.sh` 已传 `--resume`（`report.json` 能解析为 PASS 才跳过；严格门 FAIL 的 run 仍重跑）；L32 6 格可拆 `CELLS="raw:point ..."` |
| stout 1×0.125 规范场在 mass=−0.277 下 BiCGStab 迭代暴涨到 474–698 / 甚至 max-iter | stout smearing 改变规范场临界质量，该质量下算符近奇异（两侧迭代一致：c64 482/474、c128 698/661；MG 26/39） | 这是物理条件数不是 bug；stout×wall PyQCU c64 均匀 BiCGStab 2000 迭代未到 1e-6（真残差 2.06e-6，严格门 FAIL），需 MG（23 it/0.9022 s）；MG tune 胜者从 raw 的 `bicgstab` 变为 `fgmres-mu8`/`mu6-pre4` |
| QUDA benchmark 的 `--stout-steps` 在本机失败（KUPL lib 缺失） | QUDA benchmark 的 stout 走 `pyqcu.kupl.qcu.stout_smear`，昆山未建 KUPL 库 | 用 `refer/huzc/prestout_lime.py` 预先 smearing 写 LIME（`stout 1×0.125 dir_ignore=4 quda`），两侧读同一文件；QUDA `--stout-steps 1 ... --stout-already-applied`，PyQCU `--stout-nstep 1 ... --stout-already-applied` |
| 设了 `PYQCU_CLOVER_BISTABCG_MIXED=1` 但输出没有 `mixed c64_iters=...` | ① `solve_case.py` 的 MG entry 只走 `run_bicgstab_l`，不读该环境变量（no-op）；② 即使 standalone entry，`_mixed_should_run` 也只接受 `world_size==1` | 用 standalone `pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py` 单 rank 跑（`run_kunshan_bench.sh mixed_bicg` 或 `run_qcu_bistabcg_mixed.sh`）；4-rank 混合用 two-stage + `PYQCU_MG_COARSE_C64=1`（in-run） |
| `srun: error: Unable to confirm allocation for job ...: Socket timed out on send/recv operation` | Slurm 控制器/steps 瞬时超时，worker 未启动（不是求解失败） | 重跑该臂；不要把该 FAIL 当数值结果 |
| bash 脚本报 `stout_flag[@]: unbound variable` / `args[@]: unbound variable`（计算节点 bash 4.2 + `set -u`） | bash 4.2 把空数组 `"${arr[@]}"` 当未绑定变量 | 用 `${arr[@]+"${arr[@]}"}`，或只在非空时展开 |
| 4-rank PyQCU 慢到 ~10 s，报告 `affinity_cpus` 全是 `[0]` | batch 脚本内 `mpirun` 继承了 batch step 的单 CPU cpuset | 用 `refer/huzc/srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=N --cpu-bind=cores`）；全 `[0]` 的 4-rank 结果作废 |
| 登录节点 `rocm-smi` 无设备 | 登录节点无 DCU | 提交 `kshdnormal`，不要据此判定设备故障 |
| `get hyhal driver version error!` | 登录节点无 DCU，libhyhal 探测失败 | 正常噪声 |
| UCX 报 `mlx5_* not available` | 登录节点无 IB | 正常；计算节点按实际网络解析 |
| zsh `parse error near '|'` | `/etc/profile.d/rocm-gcc-mpi-default.sh` 的 bash 语法 | 与功能无关；不要改系统文件 |
| `mpirun` 报 `prterun-exec-failed` | 这是 AC9R 的历史现象 | 昆山 `mpirun` 实测可用 |

## 满血 QUDA（DCU）配置经验（`scidac` 共享构建树）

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

## 实测基线（本任务实测，持续更新）

> 本节只写本次会话实际跑出的作业号、命令与数字；未跑通的条目标
> “未验证”，不得引用为结论。

- 2026-12-14：登录节点 `login10`，`source ~/env.sh` 后
  `pyquda 0.10.51 / pyquda_utils 0.10.51.post26 / cupy 12.3.0 / mpi4py 4.1.1`；
  `pyquda_use_torch` 后 `torch 2.1.0a0 / HIP 5.4.23453 / Python 3.8.13`；
  `python -c "import torch"` 在登录节点不给设备，属正常。
- `libquda.so` sha256 见硬约束 5。
- PyQCU DCU 构建（登录节点，2026-12-14）：CMake 3.25.0 + DTK 25.04.4
  配置与全量编译成功；`data/build/cuda-qcu-dcu/libqcu.so` 6,184,104 B，
  sha256 `14c8d143bb9f87513f353df58284a493be043e8945dfbbbd831134f78bdd37fe`，
  `nm -D | grep -c " T apply"` = 45；手工 Cython 桥
  `pyqcu/cuda/qcu.cpython-38-x86_64-linux-gnu.so` 537,240 B，导入成功。
- **PyQUDA venv 是 cupy-only**：没有 torch、没有 h5py。QUDA 基准必须设
  `PYQCU_QUDA_ARRAY_BACKEND=cupy`；HDF5 源不可用，改用 `.npy`/`.npz`
  （`benchmark_quda_lime_mpi.py` 已把 h5py 改为惰性导入，且去掉了对
  `pyqcu.tools` 的依赖）。
- **PyQCU 在 python3.8 下的代码兼容**：仓库有 6 个 Torch 模块使用
  PEP 585 `dict[...]`/`tuple[...]` 注解且未 postponed evaluation，
  3.8 下 `import pyqcu.testing.simple.mpi.solve_case` 会
  `TypeError: 'type' object is not subscriptable`。补
  `from __future__ import annotations` 后导入正常；这是代码兼容修复，
  不是环境缺陷。
- 冒烟（作业 `131296482`，1 DCU，L24×64 真实 LIME，点源 [0,0,0,0]，
  t=−1，PyQCU DCU 后端）：c64 BiCGStab 1 rank solve
  **0.346947 s**、独立真残差 **2.0456e-07**、PASS；
  c64 fine-only FGMRES + MR post20 1 rank solve **0.442652 s**、
  **2 次 FGMRES**、真残差 **3.92297e-07**、PASS。2-level MG 与
  c128 档见作业日志后续。
- 预 smearing（作业 `131294929`）：PyQCU `stout_smear(1, 0.125,
  dir_ignore=4)` 写回的 L24 LIME PASS——单位性 ≤1e-10、SciDAC 校验和
  通过、读回与内存场逐位一致。
- QUDA 1-rank 实测（作业 `131298248`，L24 点源，t=−1，cupy，
  `QUDA_ENABLE_TUNING=0`）：c64 BiCGStab **0.184175 s / 17 it**、
  c128 BiCGStab **1.113742 s / 23 it**、c64 MG n6 post8
  **0.359178 s / 4 it**、c128 混合 MG n6 post8 **0.460601 s / 5 it**；
  独立真残差分别 8.21e-7 / 7.97e-9 / 1.39e-7 / 3.23e-9，全部 PASS。
  c128 MG 的混合精度路径在本机实测可用。
- **4-rank 必须用 `srun` 逐 task 绑定**（2026-12-14 更正，最重要）：
  batch 脚本内 `mpirun` 会继承 batch step 的单 CPU cpuset，四个 rank
  的 `affinity_cpus` 全为 `[0]`，PyQCU c64 假慢到 9.8 s。用
  `refer/huzc/srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=N
  --cpu-bind=cores`）后，探针 `131303448` 的 affinity 为
  `[[0],[8],[16],[24]]`，c64 BiCGStab 0.2916 s（满载后 0.1266 s）。
  **全 `[0]` 的 4-rank 结果一律作废。**
- 修正后的 4-rank L24（作业 `131304480`，t-only `[1,1,1,4]`，4 DCU）：
  QUDA c64 BiCGStab **0.0749 s / 17 it/rank**、c128 BiCGStab
  **0.3134 s / 23 it/rank**、c64 MG n6 post8 **0.1501 s / 4 it/rank**、
  c128 混合 MG n6 **0.1886 s / 5 it/rank**；PyQCU c64 BiCGStab
  **0.1266 s / 20 it/解**、fine-only FGMRES **0.3262 s / 7 it/解**、
  2-level MG（旧 grid2/E12 非最佳）**0.4907 s / 7 it/解**、c128
  BiCGStab **0.2204 s / 25 it/解**。两侧真残差都 <1e-6（c128 <1e-8）；
  c64 最佳对最佳 1.69×、c128 1.17×（QUDA 快）。旧作业 `131298006`
  的 9.8-19.5 s 是 CPU 0 绑定伪影，**不要引用**。PyQCU 1-rank c64
  0.347 s；4-rank 0.1266 s 是正向强扩展。**旧 MG 是 grid2/E12/mu20，
  不是文档最佳 MG；最佳 MG 补测见 `run_kunshan_best_mg_l24.sh`**。
- **L32×64 4-rank（作业 `131305986`，`--qcu-gauge-direct --qcu-source-direct`，
  raw LIME、无 stout、t=−1）**：PyQCU c64 BiCGStab **0.2249 s / 20 it/解**
  （真残差 2.702e-7）、fine FGMRES 0.6528 s / **7 it/解**、2-level MG
  （旧 grid2/E12 非最佳）1.0384 s / **7 it/解**（`in_run_setup` 89.51 s，
  其中 stencil 66.63 s）；QUDA c64 BiCGStab **0.1398 s / 17 it/rank**、
  c64 MG n6 0.2946 s / 4 it/rank、c128 混合 MG n6 **0.3413 s / 5 it/rank**、
  c128 BiCGStab 0.6663 s / 22 it/rank。c64 最佳对最佳 **1.61×**、
  c64 MG **3.52×**（均 QUDA 快）。`[007]` PyQCU c128 BiCG 因
  `srun` 套接字超时未启动；重跑（作业 `131309968` 的 `l32_c128` 段）：
  PyQCU c128 BiCG **0.4512 s / 26 it/解**（真残差 2.591e-9，61.74 s
  端到端）、QUDA c128 BiCG **0.7357 s / 22 it/rank**（8.262e-9；
  sweep 同一臂为 0.6663 s，样本波动约 10%）；c128 最佳对最佳 QUDA
  混合 MG 0.3413 s vs PyQCU 均匀 c128 BiCG 0.4512 s → QUDA 1.32×。
- **L24 1-rank c128 BiCGStab 混合精度（作业 `131309435`，standalone
  `applyCloverBistabCgQcu`，`PYQCU_CLOVER_BISTABCG_MIXED=1`）**：
  PyQCU 均匀 c128 **0.8854 s / 34 it**（独立真残差 1.847e-9，PASS）；
  PyQCU 混合 **0.3867 s / 32 c64 it + 0 polish / 5 reliable updates**
  （5.359e-9，PASS）→ **2.29×**；QUDA 均匀 double 1.1131 s / 23 it
  （7.970e-9），QUDA `--sloppy-precision single` 混合 **0.2821 s / 23 it**
  （7.970e-9）→ 3.95×。混合对混合 QUDA 快 **1.37×**。
  注意 `solve_case.py` 的 MG entry 不实现 G40（作业 `131307986` 中
  `bicg_c128_mixed` 与 full 同为 0.7155 s，是 no-op）。
- **L24 4-rank standalone/two-stage/c128 MG（作业 `131309968`，`--omp-threads 1`）**：
  - standalone `applyCloverBistabCgQcu` c128 **0.2302 s / 33 it/rank**、
    真残差 1.610e-9 PASS（略慢于 solve_case `bicg_c128` 0.2204 s）；
  - standalone c64 0.1202 s / 27 it/rank 但独立真残差 **6.575e-5**，严格门
    c64 1e-6 **FAIL**（benchmark 自报 PASS 用的是放宽门 2.441e-4；
    `applyCloverBistabCgQcu` c64 按递推残差停机、无 reliable update）；
  - two-stage + `PYQCU_MG_COARSE_C64=1` + in-run：c128 polish
    **0.2636 s / 2 it/解**（累计 8）、真残差 1.599e-9 PASS；一次性
    stage **0.4425 s**（stage 6 it 一次）、`in_run_setup` 32.43 s
    （c64 粗层）；单次冷求解 ≈0.706 s，慢于纯 c128 0.2204 s，只有
    多 RHS 共享 stage 才摊薄；
  - 均匀 c128 2-level MG **0.8554 s / 8 it/解**（累计 32）、1.724e-9、
    `in_run_setup` 38.61 s。
- **2026-12-15 补全输入与最佳 MG（实测结果）**：
  - 文档最佳 Legacy-MG 层级（E20、mg-grid 4 4 4 4、nv3、in-run；c128
    `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`）+ `--tune-solver`：
    旧 `grid2/E12/mu20` MG 不是最佳，不能作为“PyQCU 最佳 MG”结论。
  - **L32 最佳 MG（`131325785`，00:04:44，4-rank raw LIME point 源）**：
    c64 **0.2458 s / 20 it/解**（真残差 2.410e-7，setup 47.03 s，tune
    `bicgstab` 0.2468 s）；c128 **0.8131 s / 24 fine it/解**（真残差
    2.720e-9，setup 43.11 s，tune `bicgstab` 0.8164 s；原生日志
    `Mixed-precision BiCGStab: 24 fine iterations`）。c64 MG 快于 QUDA
    c64 MG 0.2946 s（1.20×）；c128 MG 慢于 PyQCU 均匀 c128 BiCG
    0.4512 s 及 QUDA 混合 MG 0.3413 s。
  - **L24 raw×point 矩阵格（`131324513` 首格 rc=0，4-rank）**：
    c64 PyQCU `bicg_c64` **0.1150 s / 20 it**（2.098e-7）vs QUDA
    `bicg_c64` **0.0727 s / 17 it**（5.569e-7）→ QUDA 1.58×；PyQCU
    `mg_best_c64` 0.1340 s / 20 it（tune `bicgstab`，2.022e-7）vs
    QUDA `mg_n6_post8_c64` 0.1470 s / 4 it（1.432e-7）→ PyQCU MG 1.10×；
    c128 PyQCU 均匀 `bicg_c128` **0.2083 s / 25 it**（3.272e-9）vs
    QUDA **`bicg_c128_mixed`（`--sloppy-precision single`）0.1100 s /
    23 it**（7.969e-9）→ QUDA 1.89×（QUDA c128 新最优；比其混合 MG
    0.1794 s / 5 it 快 1.63×）；PyQCU `mg_best_c128` 0.8522 s / 10 it
    （tune `fgmres-mu6`，7.643e-10）慢于 QUDA 混合 MG 0.1794 s。
    公平性：QUDA 该档是 double 外层 + single sloppy Krylov；PyQCU
    4-rank 无 G40 混合，按均匀 double 对比是 PyQCU 0.2083 s vs QUDA
    0.3134 s。
  - **解析器缺口（已修）**：混合外层 BiCGStab 日志是
    `Mixed-precision BiCGStab: N fine iterations, final residual: ...`
    （`lattice_clover_multigrid.h:5730`），`_outer_iters` 原先只认
    `Total FGMRES iters`/`Total iterations`；worker 与 orchestrator
    stdout 兜底已补该正则。`run_kunshan_matrix.sh` 支持 `CELLS` 子集
    （L32 拆 raw/stout 两个 ≤2h 作业）。
  - 输入已生成（`data/tmp/kunshan-bench/`）：wall 源 L24/L32；
    stout 1×0.125 LIME L24 sha `c8fea067…`、L32 sha `dbf005f3…`；
    refer/sush 式 laplace-eigen 源（eigen gauge stout 10×0.12，
    dir_ignore=4，quda；t=0 3D 协变色 Laplacian 最低 Ritz，ncv=300，
    spin0/t0）：L24 λ=0.07657117 / Ritz 9.96e-7 / converged；L32
    λ=0.07155152 / Ritz 1.61e-4 / partial（参考 λ=0.071553985、
    Ritz 8.45e-4）；10 步 stout 的 `U†U−I` ~5e-10，单位性阈值用 1e-7；
    L48 point 源 h5 sha `f0aebb59…`、npy sha `8ef6efd3…`。
  - 1-DCU tune/迭代/stout 冒烟 `131323324` COMPLETED（8³×16 子体积）：
    c64 tune 选 `bicgstab`（0.0187 s，14 it/解，真残差 2.376e-7）；
    c128 + `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1` +
    `--stout-already-applied` 选 `fgmres-mu24`（0.1196 s，8 it/解，
    真残差 5.458e-11）；报告含 11 个 tune 候选与 `iterations_per_solve`；
    affinity `[8,9,10,11]`（wrapper 传 `--cpus-per-task=$SLURM_CPUS_PER_TASK`
    后 4 核/任务）。6 格矩阵 `run_kunshan_matrix.sh l24|l32` 用
    `--no-solution-output` 避免每 run 写 solution.h5；`131323559`
    因 bash 4.2 空数组 `"${arr[@]}"` + `set -u` 失败，已修并重提
    `131324513`（L24，运行中）；L32 矩阵拆 `131329790`（raw 3 格，
    RUNNING）与待提的 stout 3 格；L48 最佳配置对比 `131330190`（2 节点/
    8 task/8 DCU，PD）。
- **2026-12-15 03:xx 补测（stout/L32 wall/L48）**：
  - L24 `stout×point`：PyQCU/QUDA c64 BiCG 1.9944/1.6882 s（482/474 it，
    真残差 9.494e-7/9.334e-7）；c128 均匀 4.6695 s（698 it，5.332e-9）
    vs QUDA mixed 2.3672 s（661 it，9.536e-9）；MG 成对 PyQCU
    `mg_best_c64` **0.8979 s / 26 it**（5.846e-7，tune `fgmres-mu8`，
    setup total 53.63 s）vs QUDA 1.1262 s / 26 it；c128 PyQCU 1.6386 s
    / 39 it vs QUDA 1.8137 s / 39 it。
  - L24 `stout×wall`（前 6 档）：PyQCU c64 BiCG 2000 it 未收敛
    （真残差 2.061e-6，严格门 FAIL）；PyQCU MG c64 **0.9022 s / 23 it**
    （7.920e-7）vs QUDA MG 1.2037 s / 27 it、QUDA BiCG 1.8228 s / 498 it；
    c128 PyQCU 4.6389 s / 693 it vs QUDA mixed 2.4248 s / 671 it；
    `[007]`–`[008]` 由 resume `131333164` 续跑。
  - L32 `raw×wall`：PyQCU/QUDA c64 0.2144/0.1380 s（20/17 it）；
    c128 0.4367/0.2174 s（25/24 it）；MG c64 PyQCU 0.2482 vs QUDA
    0.2643 s；c128 PyQCU 0.8865 vs QUDA 0.3729 s。L32 `raw×laplace`
    前 3 档：PyQCU c64 0.2478 s / 24 it / 7.765e-7；QUDA c64 0.1511 s
    / 19 it；PyQCU c128 0.5068 s / 30 it / 6.748e-10；其余由
    `131333742` resume（首个 resume 作业 `131333166` 未启动即失败）。
  - L48 grid [1,1,1,8] 首轮 `131330190`：PyQCU `bicg_c64` **0.4812 s /
    20 it / 1.849e-7**、`bicg_c128` **1.0128 s / 26 it / 1.168e-9**；
    MG 因 `fine_odd_t=6` 不被 mg_grid_t=4 整除而 VMFault（详见失败表
    与几何校验）；QUDA 5 档 exit 1 原因待 grid [2,1,1,4] 作业
    `131333169` 的每档日志确认。grid214 `bicg_c64` 已 PASS（grid
    [2,1,1,4] 同 LIME/源）。
- **2026-12-15 04:xx 补测（L24 6 格完成、L32 stout、L48 grid214）**：
  - L24 `stout×wall` 完成：PyQCU MG c64 0.9022 s/23 it（7.920e-7）
    vs QUDA MG 1.1741 s/27 it、QUDA BiCG 1.7731 s/498 it；PyQCU 均匀
    c64 BiCG 2000 it 严格门 FAIL（2.061e-6）。c128 PyQCU MG 1.6193 s
    /38 it vs QUDA MG 1.8147 s/39 it；QUDA 混合 BiCG 2.3736 s/671 it
    vs PyQCU 均匀 4.6389 s/693 it。
  - L24 `stout×laplace`：c64 两侧**无严格门通过档**（BiCG 2000 it；
    MG 真残差 PyQCU 2.739e-6 / QUDA 1.439e-6）；c128 通过者：QUDA MG
    2.2473 s/47 it（7.300e-9）、QUDA 混合 BiCG 2.7827 s/776 it
    （9.347e-9）、PyQCU 均匀 BiCG 5.5829 s/833 it（9.780e-9）；
    PyQCU MG 3.9963 s/45 it 真残差 1.166e-8 严格门 FAIL。
  - L24 ABBA（`131336625`）：c64 qcu 0.1153–0.1156 s vs quda
    0.0726–0.0728 s（1.586×）；c128 qcu 0.2086–0.2097 s vs quda mixed
    0.1084–0.1086 s（首个 0.1366 离群，中位 1.92×）。
  - L32 `raw×laplace` 完成：c64 qcu 0.2478 vs quda 0.1675（QUDA 1.48×）；
    c128 qcu 0.5068 vs quda mixed 0.2256（2.25×）；MG c64 PyQCU 0.2838
    vs QUDA 0.3210；c128 PyQCU 1.4427 vs QUDA 0.3891。L32 `stout×point`：
    c64 PyQCU MG 2.3289 s/38 it（严格门最快）vs QUDA BiCG 4.5907 s/664 it
    vs QUDA MG 3.1138 s/36 it；c128 QUDA MG 4.4670 s/52 it（最快）vs
    QUDA mixed 6.5059 s/913 it vs PyQCU MG 7.1786 s/47 it vs PyQCU BiCG
    13.87 s/954 it；PyQCU MG setup 128 s。L32 `stout_wall`/`stout_laplace`
    运行中。
  - L32 `stout×wall`/`stout×laplace`：wall PyQCU MG c64 2.0737 s
    （严格门最快）vs QUDA MG 2.8135/QUDA BiCG 4.2123；c128 QUDA MG
    4.3866 s 最快 vs QUDA mixed 5.8055 vs PyQCU MG 6.9073 vs PyQCU BiCG
    13.20；laplace c64 两侧无严格门通过档（BiCG 2000 it；MG 真残差
    PyQCU 2.450e-6/QUDA 1.305e-6），c128 仅 QUDA MG 5.0025 s、
    QUDA mixed 7.3289 s、PyQCU BiCG 16.32 s PASS（PyQCU MG 8.7449 s
    真残差 1.242e-8 FAIL）。L32 6 格矩阵完成。
  - L48 grid [2,1,1,4]（`131334604`）：PyQCU BiCG c64 0.4147 s/20 it /
    c128 0.8720 s/26 it；QUDA BiCG c64 **0.3601 s/17 it/8.609e-7**、
    mixed c128 **0.5969 s/26 it/2.582e-9**、uniform c128 2.1424 s/26 it、
    MG c64 0.6485 s/4 it、MG c128 0.8190 s/5 it；grid1118 首轮 PyQCU
    BiCG 为 0.4812/1.0128 s。PyQCU in-run MG（E20/grid4/nv3/tune）：
    c64 **0.7019 s/20 it/1.883e-7**（batch4，setup 152.8 s，`bicgstab`）；
    c128 **1.2977 s/24 it/4.421e-9**（batch2，**无 PYQCU_MG_FINE64=1**，
    setup 160.1 s，`bicgstab` 1.314）。带 fine64 时 stencil 可过但
    FGMRES tune 在 `lattice_clover_multigrid.h:7137` OOM（22 个 c128
    向量 2.8 GB + fine64 mirror 2 GB）。
  - L24/L32 ABBA：L24 c64 qcu 0.1153–0.1156 vs quda 0.0726–0.0728
    （1.586×）；c128 qcu 0.2086–0.2097 vs quda mixed 0.1084–0.1086
    （首个 0.1366 离群，中位 1.92×）；L32 ABBA `131342714` c64 qcu
    0.2129–0.2132 vs quda 0.1369–0.1539（中位 1.54×），c128 qcu
    0.4463–0.4491 vs quda mixed 0.2058–0.2336（中位 2.08×）。
  - 2-rank `131343043`（L24/L32 最佳配置）：L24 c64 0.1594 vs 0.1193
    （1.34×）、c128 0.3108 vs 0.1820（1.71×）；L32 c64 0.3134 vs
    0.2551（1.23×）、c128 0.7166 vs 0.3691（1.94×）。1/2/4-rank 全覆盖。
- 基准与完整结果：见 `docs/kunshan_pyquda_pyqucu_benchmark.md` 的
  「实测结果」与 `logs/` 归档。

## 维护约定

本机软件栈变化（DTK、QUDA 安装、PyQUDA venv、分区限制）后必须同步本页
硬约束与实测基线；修改后运行：

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py
bash skills/pyqcu-form/form-audit.sh
git diff --check
```
