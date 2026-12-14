---
name: pyqcu-env-ac9r
description: |
  当在 AC9R（SCNet 科学计算网格 / `xahdtest` 分区 / Hygon DCU Z100SM / DTK 25.04.2）
  上准备运行 PyQCU、PyQUDA 或 QUDA 时使用；覆盖 DTK 版本选择与模块切换、QUDA 从源码
  HPC 构建、PyQUDA 0.10.54 的 Cython 扩展构建、torch-HIP 后端绑定，以及登录节点资源
  纪律与 sbatch 作业模板的完整复现。
metadata:
  openclaw:
    emoji: 🖥️
---

# pyqcu-env-ac9r — AC9R 集群环境的 PyQCU/PyQUDA 复现

本技能把 AC9R（`login*` 登录节点、`xahdtest` 分区、Hygon DCU **Z100SM** / `gfx906`、
DTK 25.04.2）上已经**验证通过**的环境配置完整记录：**既能直接套用**（照抄 `env.sh`
片段与作业模板），**也能从零重建**（按 `references/` 逐步重装 QUDA、重建 PyQUDA 扩展）。

所有数字都是 2026-12-01 在本机实测，不是推断。

## 先看这里：九条硬约束

0. **作业里必须用 `$PYQUDA_VENV/bin/python`，绝不用 `python` / `miniforge3` base
   （2026-12-05 实测，最高优先级之一）**。

   ```bash
   PY=/work/home/ac9rhm6bgh/quda-build/venv-torch/bin/python
   $PY -c "import torch; print(torch.__version__, torch.version.hip)"
   # 必须输出: 2.1.0 5.7.24164
   ```

   **为什么是硬约束**：`miniforge3` base 的 torch 是 **CUDA 12.4 轮子**
   （`2.6.0+cu124`）。在 DCU 计算节点上会出现三种失败，**没有一种是 PyQCU 的缺陷**：

   | 现象 | 真实含义 |
   |---|---|
   | `import torch` → **Segmentation fault (rc=139)** | base torch 崩在 `libcudart.so.12` → `libcuda.so.1(dcuGetProcAddress_v2)` |
   | `torch.version.hip` 打印 `None`、`device_count()==0` | 不是 HIP 轮子 |
   | `Cannot register Static Global Var, error:13` → `Aborted (rc=134)` | 无 HIP torch 的进程里加载 `libqcu.so` |

   **设备是好的**：同一作业里 `rocm-smi` 正常列出 HCU 0、`/dev/kfd` 存在、
   `CUDA_VISIBLE_DEVICES=0`。判据是**解释器选错**，不是设备缺失或库损坏。

   **2026-12-05 违规实例（不要重复）**：连续 6 个作业
   （74926332 / 74926495 / 74926623 / 74926738 / 74926867 / 74927125 / 74927224）
   全部用 base `python` 提交，全部在 import 阶段崩溃。期间错误地怀疑
   「libqcu.so 编译坏了」「节点驱动变了」「worktree 环境不一致」，
   换了 4 个不同版本的库去试——**全都不是原因**。
   提交前一行验证即可避免：`$PY -c "import torch; assert torch.version.hip"`。

1. **计算资源不浪费（最高优先级）**。`xahdtest` 是全集群唯一分区，登录节点与计算节点
   共享同一批 21 台、672 核，实测登录节点常有 200+ 用户、`load average 37`。
   编译、`pip download`、建 venv、元数据查询**都在登录节点做**；只有真正需要 DCU 的
   `pyquda.init()` / 设备内存运算才 `sbatch`。判据与违规实例见
   [`references/job-templates.md`](references/job-templates.md) §1。
    **CUDA/DCU 后端的编译也在登录节点做，用 `-j8`**（2026-12-05 实测）：

    ```bash
    cd /work/home/ac9rhm6bgh/PyQCU
    source ./env.sh
    PYQCU_BUILD_JOBS=8 bash ./build-nv.sh        # 全量 34 个 .cu，约 12-17 min
    ```

    登录节点有 64 核和 DTK 自带的 nvcc
    （`/public/software/compiler/dtk-25.04.2/cuda/cuda/bin/nvcc`），`env.sh` 会把它
    放进 `PATH`。**不要把编译提交到 `xahdtest`**——那是把稀缺的 DCU 机时花在纯 CPU
    工作上；一次全量编译占 1 张卡 15 分钟，而登录节点 8 核并行是空闲资源。
    编译不需要设备，`nvcc` 只是交叉编译。

    长编译放后台并轮询，不要卡在前台：

    ```bash
    nohup env PYQCU_BUILD_JOBS=8 bash ./build-nv.sh > data/tmp/build-login.log 2>&1 &
    # 之后 grep -E "error:|SUCCESS" data/tmp/build-login.log
    ```

2. **登录节点没有 DCU**。`rocm-smi` 报 `No DRM devices available`，`/dev/kfd` 不存在。
   任何 `pyquda.init(...)` 都会失败；这是缺设备，不是安装错误。
3. **每作业可用 `--gres=dcu:N`，`N ≤ 4`；"QOS 每作业最多 1 块"是过时记录**。
   不写 `--gres=dcu:N` 时的拒绝文本是
   `min tres(gres/dcu) request 0 exceeds per-job max tres limit ...`（要求显式申请）。
   2026-12-03 实测：`--gres=dcu:1/2/4` 的 `--test-only` **与真实分配**都通过
   （`74774013`：`TRES=cpu=16,mem=56000M,node=1,billing=16,gres/dcu=4`）；
   `--gres=dcu:5` 才报 `allocation failure: Requested node configuration is not available`
   —— 上限来自**节点卡数 4**，不是 QOS。`sacctmgr show qos partition_xahdtest` 的
   `MaxTRESPU=gres/dcu=40,node=10` 是**按用户累计**限制。
   多卡必须**一卡一 rank**（见「并行策略：一卡一 rank」节）；单卡多 rank 见「单卡多 rank」节，
   后者只验证共享设备，**不是生产拓扑**。
4. **`--cpus-per-task` 超过 8 会报 "node configuration is not available"**。
   实测 `-c 4`/`-c 8` 可用，`-c 16` 不可用。`--mem` 受 `DefMemPerCPU=3500MB` 约束
   （8 核最多 28G），最省事是不写 `--mem`。
   **2026-12-07 多节点实测补充**：batch 的 `--gres=dcu:4` 在
   `--nodes=2` 时是**每节点** 4 卡（ReqTRES gres/dcu=8），但账户
   **并发上限 8 DCU**——已有 4 卡作业在跑时，8 卡作业以
   `Reason=AssocGrpGRES` 挂起，队列空后自动启动。
   `--mem-per-cpu=3500M` 是唯一可靠写法（`--mem=54G` + cpus=1 被
   “too much memory relative to CPUs” 拒绝；`--mem=28G` 也因取整被拒）。
   2 节点/8 tasks/cpus=1 → 28 GB 总额（**14 GB/节点**）。2 节点作业
   只有 **cpus-per-task=1** 能稳定拿到 4 DCU/节点；cpus=2 实测只分到
   1 卡/节点、cpus=3/4 分到 2 卡/节点。排错先看 `squeue -o %b` 与
   `sacct -o AllocTRES`，不要假定请求值等于分配值。
5. **DTK 必须统一到 25.04.2，且切换方式特殊**。本机 Modules 实现的 `purge`/`unload`
   **不生效**（`LOADEDMODULES` 残留），各 dtk 模块互相 `conflict`，直接 `module load`
   别的版本会失败。唯一可靠做法：`unset LOADEDMODULES _LMFILES_` 后再 `module load`
   （见 [`references/environment-facts.md`](references/environment-facts.md) §2）。
   另：`module` 是 bash 函数，**不能接管道**，否则在子 shell 执行、环境丢失。
6. **PyQUDA 的 DCU 后端只能走 torch，不能用 CuPy**。`cupy-rocm-5-0` 的二进制要求
   符号版本 `hip_4.3`，DTK 的 `libamdhip64.so.5` 只导出 `HIP` 节点，加载即报
   `version 'hip_4.3' not found`。
7. **DTK torch 2.1.0 wheel 缺 `libssl.so.1.1`**（系统只有 1.0.2k 与 3）。
   必须用独立前缀 `openssl=1.1` 并前置 `LD_LIBRARY_PATH`，否则 `import torch` 直接
   `ImportError`。已由 `env.sh` 的 `OPENSSL11_PREFIX` 处理。
8. **DTK torch 2.1.0 与 numpy 2.x ABI 不兼容，必须在 `$PYQUDA_VENV` 里降级到 numpy 1.26.4。**

   症状（不是 skill 早先以为的"无害告警"）：

   ```text
   UserWarning: Failed to initialize NumPy: _ARRAY_API not found
   RuntimeError: Numpy is not available      # torch.from_numpy(...) 直接失败
   ```

   后果：`benchmark_quda_lime_mpi.py` 在 `build_local_fields` 阶段崩
   （`array_backend.from_numpy(parity_gauge).to("cuda")`）。

   **修复的关键点**：`$PYQUDA_VENV` 是 `include-system-site-packages = true`，
   numpy 默认来自 base（2.2.6）并**遮蔽** venv 内的安装。必须装进 venv 本地
   site-packages 并加 `--ignore-installed`：

   ```bash
   $PYQUDA_VENV/bin/python -m pip install --no-cache-dir --ignore-installed --no-deps \
       -t "$PYQUDA_VENV/lib/python3.10/site-packages" "numpy==1.26.4"
   ```

   验收（两个都必须成功）：

   ```bash
   $PYQUDA_VENV/bin/python -c "import numpy; print(numpy.__version__)"        # 1.26.4
   $PYQUDA_VENV/bin/python -c "import numpy as np, torch; \
       print(torch.from_numpy(np.zeros(3)).shape)"                            # torch.Size([3])
   ```

9. **sbatch 不读 `.bashrc`**。作业脚本必须自己
   `. $HOME/miniforge3/etc/profile.d/conda.sh && conda activate base`，
   并 `source ~/env.sh`；否则 `python`/`pip`/`cmake` 都不是 miniforge 的那套。
10. **跨节点 MPI 前必须归一化 HPC-X MPI 变量（2026-12-14 实测，KUPL
    solve 跨节点 iterations=0 的根因）**。`~/env.sh` 的 DTK 模块导出
    `OPAL_PREFIX`/`OMPI_HOME`/`MPI_HOME`（HPC-X Open MPI 4.1）和
    `OMPI_MCA_pml=ucx`/`OMPI_MCA_btl=^uct`；进程内实际加载的是
    conda-forge **Open MPI 5.0.11**（同 `libmpi.so.40` soname，
    mpi4py 与 CUDA/KUPL libqcu 都链它）。4.1 的 prefix/pml 会让 5.0
    的跨节点 `MPI_Allreduce` 返回 `MPI_ERR_OTHER`（rc=16），单节点
    仍正常；KUPL 旧代码不检查返回值，把 `rhs_norm` 读成 0 后按已
    收敛退出（2 节点 solve iterations=0、残差 4.94e-1）。

    仓库 `env.sh` 已加守卫：当 `$CONDA_PREFIX/lib/libmpi.so` 存在且
    `OPAL_PREFIX != CONDA_PREFIX` 时 unset
    `OPAL_PREFIX OMPI_HOME MPI_HOME OMPI_MCA_pml OMPI_MCA_btl`。
    **作业模板仍要在两个 env.sh 之后自检一次**：

    ```bash
    source ~/env.sh; source /work/home/ac9rhm6bgh/PyQCU/env.sh
    [ -z "${OPAL_PREFIX:-}" ] || { echo "MPI env not normalized"; exit 2; }
    ```

    重构 KUPL 库时也要在干净 MPI 环境配置（否则 CMake 缓存
    `MPI_CXX_COMPILER` 指向 `/opt/hpc/.../hpcx/.../mpicxx`，头文件
    4.1、运行期 5.0 混用）：

    ```bash
    cd cpp/kupl/qcu && rm -rf build
    env -u OPAL_PREFIX -u OMPI_HOME -u MPI_HOME -u OMPI_MCA_pml \
        PYQCU_BUILD_JOBS=16 bash make.sh    # 见到 include 来自 $CONDA_PREFIX
    ```

    验收：`readelf -d build/libqcu.so | grep RPATH` 只含
    `$CONDA_PREFIX/lib`；2 节点作业里 `KUPL_DEBUG_SOLVE=1` 的
    `COMM_DEBUG` 首行 `probe_rc=0`。证据 `logs/v2026121414.txt`。

## 快速套用（已配置好的机器）

```bash
source ~/env.sh                       # 含 DTK 25.04.2 + openssl11 + QUDA/PyQUDA 变量
                                      # 自 2026-12-03 03:49 起它也提供 UCX_MODULES=-cuda
quda_activate_pyquda                  # 切换 DTK、补 LD_LIBRARY_PATH、打印解释器路径

# 🔴 运行期必须有 UCX_MODULES=-cuda，否则 UCX 的 pml_ucx 会在 MPI_Init 里 abort(6) para:124
# 现状：env.sh 已用 "${UCX_MODULES:--cuda}" 提供默认值，**这一步通常不再需要**。
# 显式写一遍无害（保留式赋值不会被覆盖），且不依赖 env.sh 的具体版本：
export UCX_MODULES=-cuda

# 自检（不需要 DCU）
echo "[${UCX_MODULES:-<unset>}]"      # 期望 [-cuda]

# 登录节点可做的静态验收（不碰 DCU）
python -c "import pyquda; print(pyquda.__version__)"                     # 0.10.54
python -c "import sys; sys.path[:0]=['$HOME/quda-build/venv-torch/lib/python3.10/site-packages']; import torch; print(torch.__version__, torch.version.hip)"

# 真正跑 DCU 必须提交作业
sbatch ~/quda-build/verify-env-final.sh

# 正式快速门（含 2 个 QUDA 用例）必须在 quda_activate_pyquda 之后运行：
# 缺激活时 quda 子进程拿不到 $QUDA_PATH/lib，quda/solve/bistabcg 会到
# 300 s 预算 TIMEOUT、quda/dslash/wilson 报 probe TimeoutError 后 SKIP
# （2026-12-09 实测作业 75351613）；补激活后同一库 31/31 PASS
# （作业 75352063，279.75 s）。CUDA-only 作业不需要这一步。

# 发布 venv（data/tmp/venv-release，mpi4py 链接 OpenMPI 4.1.6）与 conda
# OpenMPI 5 的 MCA 组件路径不兼容：若继承
# OMPI_MCA_mca_base_component_path=$HOME/miniforge3/lib/openmpi，
# release_check 会在 MPI_Init 前报 opal_shmem_base_select failed。
# 0.1.30 实测（作业 75353262/75353557）：发布门前
# unset OMPI_MCA_mca_base_component_path PMIX_MCA_mca_base_component_path
# 即可（不要对 venv-torch/CUDA 作业照搬，它们需要 conda 组件路径）。
```

## 家目录 `env.sh` 必须补的一行（2026-12-03 起，**已落地**）

`~/env.sh` 是 `~/configure/lib/ac9r-v20261202/env.sh` 的软链。它自
**2026-12-03 00:28** 起会 `source $DTKROOT/cuda/env.sh` 并因此把 DTK 的
`libcuda.so.1` 放进**运行期** `LD_LIBRARY_PATH`。这会让 conda UCX 的
`libuct_cuda.so.0` 成功 `dlopen`，随后在 `uct_md_open` 里调
`cuDeviceGetAttribute(124)` → DTK 桩不认识 → `abort(6)`。

**已在 `~/configure/lib/ac9r-v20261202/env.sh` 末尾追加（2026-12-03 03:49:12，第 203 行）：**

```bash
export UCX_MODULES="${UCX_MODULES:--cuda}"
```

用 `${UCX_MODULES:-...}` 而不是硬赋值，这样调用方仍可覆盖
（例如跨节点作业显式 `export UCX_MODULES=cma,ib,rdmacm` 保留 IB）。
该行幂等，重复 `source` 不会叠加，也不影响构建期（`nvcc`/`CUDA_PATH` 照旧）。

**因此自 03:49:12 起，`source ~/env.sh` 就等于已经做了这个修复**；
作业脚本不必再手工 `export`（写了也没害处，见「鲁棒性与边界条件」§B.3 实测）。

### 恢复方法（若该改动引起问题）

```bash
# 方式一：临时恢复（不改文件）
export UCX_MODULES=all

# 方式二：删掉该段（文件里有备份）
cp ~/configure/lib/ac9r-v20261202/env.sh.bak-20261203-ucx \
   ~/configure/lib/ac9r-v20261202/env.sh

# 校验是否恢复
source ~/env.sh >/dev/null 2>&1
echo "UCX_MODULES=${UCX_MODULES:-<unset>}"     # 期望 all 或 <unset>
UCX_LOG_LEVEL=debug ucx_info -d 2>&1 | grep -c "loaded .*libuct_cuda"   # 期望 1
```

**注意：本任务没有改名或删除任何 `.so` 文件**（`libuct_cuda.so.0` 保持原样），
所以共享环境（`$HOME/miniforge3`）未被修改，不需要恢复。
唯一被改的是 `~/configure/lib/ac9r-v20261202/env.sh`，仅影响本账号。

家目录 `env.sh` 的相关形态（节选）：

```bash
export DTK_VERSION="${DTK_VERSION:-25.04.2}"
unset LOADEDMODULES _LMFILES_
module load "compiler/dtk/$DTK_VERSION"

export OPENSSL11_PREFIX="${OPENSSL11_PREFIX:-$HOME/quda-build/openssl11}"
export LD_LIBRARY_PATH="$OPENSSL11_PREFIX/lib:${LD_LIBRARY_PATH:-}"

export QUDA_PATH="$HOME/quda-build/quda-install"
export PYQUDA_VENV="$HOME/quda-build/venv-torch"

export UCX_MODULES="-cuda"   # ← 新增(2026-12-03)：见上节
```

## 从零重建（新机器 / 新账号）

按顺序执行，每步都有验收。**全部在登录节点做，只有第 5、6 步提交作业**。

| 步骤 | 动作 | 验收 |
|---|---|---|
| 0 | 建目录骨架 `~/quda-build/{bin,include-stub,logs,wheels,cpm-cache}` | `ls ~/quda-build` |
| 1 | 建 C++20 头前缀：`mamba create -y -p ~/quda-build/gcc13 gxx_linux-64=13` | `test -f ~/quda-build/gcc13/lib/gcc/x86_64-conda-linux-gnu/13.4.0/include/c++/concepts` |
| 2 | 建 openssl 前缀：`mamba create -y -p ~/quda-build/openssl11 "openssl=1.1"` | `test -f ~/quda-build/openssl11/lib/libssl.so.1.1` |
| 3 | 登录节点预取离线依赖（CPM / Eigen / pyquda / Cython 等） | 见 [`references/quda-build.md`](references/quda-build.md) §2 |
| 4 | 建 venv + 装 DTK torch：`python -m venv --system-site-packages ~/quda-build/venv-torch` | 作业内 `torch.version.hip` = `5.7.24164` |
| 5 | `sbatch ~/quda-build/build-quda.sh`（QUDA 构建，约 60-90 min） | `$QUDA_PATH/lib/libquda.so` 存在且 `ldd` 无缺失 |
| 6 | `sbatch ~/quda-build/build-pyquda-ext.sh`（PyQUDA 扩展） | 三个 `.so` 全部生成 |

第 5、6 步的完整命令、每一处 CMake 选项的来由、以及**十种会让人误判的失败模式**见
[`references/quda-build.md`](references/quda-build.md) 与
[`references/pyquda-install.md`](references/pyquda-install.md)。

## 实测基线（可用来判断"是否复现成功"）

单卡 DCU Z100SM、`gfx906`、`init([1,1,1,1])`、`backend='torch'`、`backend_target='hip'`：

```text
DTK: /public/software/compiler/dtk-25.04.2
>>> PyQUDA + QUDA + DCU OK
DCU: Z100SM  sum = 4.0
rc=0
```

`initQuda` 自身总耗时约 2.5–3.9 s（两次调用）。PyQCU 的 `--selftest` 在 DCU 节点上：
`torch PASS 73 it 1.594e-06` / `kupl PASS 17 it 2.490e-07` / `cuda SKIP`（PyPI torch
无 HIP）/ `overall PASS`。

组件指纹见 [`references/environment-facts.md`](references/environment-facts.md) §5。

## 读取分支

- 🟢 **`import mpi4py` / `pyquda.init()` 在 DCU 节点上 abort(6) `para: 124`（最常用）**
  → 本文「✅ 已修复（`export UCX_MODULES=-cuda`）」节；完整作业模板见
  `data/tmp/slurm/mpi-revive-final.sbatch`
- **验证该解法的鲁棒性 / 边界条件**（3 次 × 3 节点可复现性、多 rank、负对照、写入时机、
  与 `pml=ob1` 组合、`srun` 传递、对 `--json`/`--selftest`/KUPL 的影响）
  → 本文「鲁棒性与边界条件」节（§A–§D，作业 `74783432`/`7478343{4,6,7}`/`74783672`/`74783739`）
- **"换个环境（base / 全新 conda env / openmpi 4.1.6 / MPICH）能不能绕开 abort？"**
  → 本文「🔁 换 base 环境 / 换全新 conda env 能绕开 UCX 的 abort 吗？」节（结论 + 判定矩阵）
  + [`references/mpi-environment-swap.md`](references/mpi-environment-swap.md)（完整规格与建法）。
  **答案是不能**，别重复这条路。
- 硬件/模块/分区/QOS/路径/版本/指纹 → [`references/environment-facts.md`](references/environment-facts.md)
- QUDA 从源码构建（CPM、amd_comgr、clang、C++20 头、链接器） → [`references/quda-build.md`](references/quda-build.md)
- PyQUDA 扩展构建、pycparser 包装器、torch-HIP 绑定 → [`references/pyquda-install.md`](references/pyquda-install.md)
- 登录节点纪律、sbatch 模板、5/10 分钟看门狗、阈值表 → [`references/job-templates.md`](references/job-templates.md)
- 可直接执行的作业骨架 → [`scripts/ac9r_job_template.sh`](scripts/ac9r_job_template.sh)
- **一卡一 rank（生产拓扑，`--gres=dcu:4`）**：作业模板、rank→device 映射表、
  1/2/4 rank 性能与正确性、`MPI_Init` `para: 124` 的真因
  → 本文「并行策略：一卡一 rank」节 + [`references/one-card-one-rank.md`](references/one-card-one-rank.md)
- **`--gres=dcu:1` 下跑 2/4 rank**（共享单卡、`QUDA_ENABLE_MPS`、显存预算、OOM 应对）
  → 本文「单卡多 rank」节（**非生产拓扑**，仅测试便利）

## 看门狗阈值速查

| 任务类型 | 健康检查 | 硬终止 | `--time` |
|---|---|---|---|
| 单卡冒烟（`init` + 张量运算） | 5 min | 10 min | 15 min |
| PyQCU `--selftest` | 5 min | 10 min | 15 min |
| PyQUDA 单进程求解 | 5 min | 10 min | 30 min |
| QUDA 全量编译（实测 ~75 min） | 10 min | 90 min | 2 h |
| PyQUDA 扩展构建（实测 ~5 min） | 5 min | 10 min | 30 min |

放宽只在有实测依据时进行，并在作业脚本注释里写明来源与余量倍数；收紧不需依据。

## 误判清单（2026-12-02 实测踩到，勿重复）

1. **在登录节点跑 `pyquda.init()` 得到 `RuntimeError: No devices found`
   ——这不能作为「QUDA 不可用」的证据。** 登录节点本无 `/dev/kfd`，
   本技能第 2 条硬约束已写明。正确判据是 `sbatch` 到计算节点后的作业日志
   （基线见「实测基线」节的 `>>> PyQUDA + QUDA + DCU OK` / `DCU: Z100SM sum = 4.0`）。
2. **`rocm-smi` 报 `No DRM devices available` 同上是登录节点现象**，
   不等于 DCU 故障；计算节点上 `rocm-smi --showuse` 正常。
3. **`pyquda_utils` 必须单独安装，PyQUDA 的 sdist 里没有它。**
   PyQUDA 0.10.54 的源码包只有 `pyquda/` 与 `pyquda_comm/`；`pyquda_utils`
   （提供 `pyquda_utils.core` / `.io` 等）是**独立发行包**，版本号与 PyQUDA 对齐：

   ```bash
   pip install pyquda-utils==0.10.54.post0    # 实测可从 PyPI 直接下载
   ```

   缺失时的症状：`benchmark_quda_lime_mpi.py` 报
   `ModuleNotFoundError: No module named 'pyquda_utils'`，回退再报
   `No module named 'pyquda.core'`（0.10.54 也没有 `pyquda.core`）。
   本库 15 个文件引用 `pyquda_utils`，所以这不是可选项。
   **`pyquda_utils` 在 DCU venv（`$PYQUDA_VENV`）与 base 环境都要装**：
   QUDA 计算用 venv，PyQCU 侧脚本可能用 base。

4. **`import pyquda` 在默认 `python3`（miniforge base）下可用**，但
   **DCU 计算必须用 `$PYQUDA_VENV/bin/python`**（`~/quda-build/venv-torch`，
   `include-system-site-packages = true`，里面是 DTK torch 2.1.0 + HIP 5.7）。
   用错解释器会得到 `torch.cuda.is_available() == False`。
   **这条已于 2026-12-05 升级为硬约束第 0 条，见本文档开头。**

   **更硬的判据（2026-12-04 实测）**：base 的 torch 是 **CUDA 12.4 轮子**
   （`2.6.0+cu124`，`torch.version.cuda=12.4`），在 DCU 节点上
   **`import torch` 就会段错误**——栈顶是
   `libcudart.so.12` → `libcuda.so.1(dcuGetProcAddress_v2)` → `cuGetProcAddress`，
   `torch.cuda.device_count()` 触发。这不是「CUDA 不可用」的软失败，是进程级崩溃
   （作业 74859970 / 74859984，`rc=139`）。所以**任何**要 import torch 的作业
   （包括 `python -m pyqcu.test --quick`，即便 `--backend cpu`）都必须用
   `$PYQUDA_VENV/bin/python`。用 base 跑出来的「段错误」不是 PyQCU 的缺陷。
   venv 侧对应值：`torch 2.1.0`、`torch.version.hip=5.7.24164`。
5. **`pyquda` 的 C 扩展加载 `libquda.so` 需要 `LD_LIBRARY_PATH` 含
   `$QUDA_PATH/lib`**，由 `quda_activate_pyquda` 设置；跳过它会 `ImportError`。
6. **`LD_LIBRARY_PATH` 里不能有 DTK 的 CUDA 兼容层**（`*/dtk-25.04.2/cuda*`，
   `~/env.sh` 自 `2026-12-03 00:28` 起会加进去）。原因链条是
   **`libuct_cuda.so.0` 的 `DT_NEEDED` 含 `libcuda.so.1`，而全机唯一的
   `libcuda.so.1` 就在 DTK 的 CUDA 兼容层里**；它一旦可解析，UCX 的
   `pml_ucx` 就会在 `MPI_Init` 阶段 `dlopen` 它并调
   `cuDeviceGetAttribute(124)`，桩不认识该枚举而 `abort(6)`，整个 `srun` step
   `rc=134`。**这与卡数无关，单卡也一样崩**。

   **运行期的标准解法是 `export UCX_MODULES=-cuda`**（见「✅ 已修复」一节），
   它比清 `LD_LIBRARY_PATH` 更外科手术式、副作用更小。该兼容层只在构建期需要
   （给 QCU DCU 后端找 `nvcc`），运行期走 HIP 不需要。

## 单卡多 rank：QUDA/PyQCU 在 `--gres=dcu:1` 下跑 2/4 rank 的正确做法

> ⚠️ **口径声明：本节是"共享设备"，不是生产拓扑。** 生产拓扑是一卡一 rank，
> 见下一节「并行策略：一卡一 rank」。本节的数字（wall 随 rank 数**变慢**）与生产口径
> **不可混用**；保留它是因为它独立验证了 MPI 格点分域的正确性（迭代数与残差与 rank 数无关）。

> 2026-12-02 实测，作业 `74769238`（1/2/4 rank 串行）与 `74769480`（负对照 + 4 rank
> 完整统计）。全部 `PASS`。

### 为什么默认会失败

`--gres=dcu:1` 时 `CUDA_VISIBLE_DEVICES` 只有 `0`（`torch.cuda.device_count() == 1`），
这是**故意只申请 1 块卡**的结果（不是 QOS 强制 —— 该记录已过时，现在可申请到 4 块）。
而 rank→设备的映射是**"每 rank 一张卡"**的强扩展假设，三处代码各自拒绝越界：

| 层 | 位置 | 越界行为 |
|---|---|---|
| 基准脚本 | `benchmark_quda_lime_mpi.py` `_configure_cuda_device()` | `BenchmarkFailure: local rank 1 exceeds 1 visible CUDA devices; strong-scaling runs require one visible GPU per rank` |
| `pyquda_comm` | `initDevice()` | `Too few GPUs available on <host>`（除非 `QUDA_ENABLE_MPS=1`，此时 `device %= device_count` 并打印 `MPS enabled, rank=... -> gpu=...`） |
| QUDA 本体 | `communicator_quda.h` `comm_init_common()` | `errorQuda("Too few GPUs available on %s")`（同一开关同一取模逻辑） |

所以**只改 `CUDA_VISIBLE_DEVICES` 不够，只折叠 rank→device 也不够**——即使所有 rank
都只看 device 0，`pyquda_comm` 与 QUDA 仍会按 hostname 数出 `local_rank=1,2,3` 然后报
`Too few GPUs`。必须同时让 `QUDA_ENABLE_MPS=1` 生效。

**这不是从源码推断的，是实测（作业 `74770150`，`data/tmp/slurm/mps_necessity_probe.py`）**：
两个 rank 都 `CUDA_VISIBLE_DEVICES=0`、都 `set_device(0)`，只差一个环境变量，
直接调 `pyquda_comm.initDevice(device=-1)`（即含该断言的函数，不进 QUDA init）：

```text
=== A. 2 rank, one visible device, QUDA_ENABLE_MPS NOT set ===
[rank 1] QUDA_ENABLE_MPS=None visible='0'
[rank 1] INITDEVICE FAILED
    _MPI_LOGGER.critical(f"Too few GPUs available on {hostname}", RuntimeError)
RuntimeError: Too few GPUs available on c10r3n05
[rank 0] INITDEVICE OK device=0
--- A rc=1 ---

=== B. 2 rank, one visible device, QUDA_ENABLE_MPS=1 ===
[rank 0] QUDA_ENABLE_MPS='1' visible='0'
[rank 1] QUDA_ENABLE_MPS='1' visible='0'
MPS enabled, rank=  1 -> gpu=0
[rank 1] INITDEVICE OK device=0
[rank 0] INITDEVICE OK device=0
--- B rc=0 ---
```

注意 "MPS enabled" 这个措辞有误导性：**它在本构建里的实际语义是"允许 rank 共享设备并把
rank 折叠回可见设备数"（`device %= device_count`），不依赖真的启动 MPS 守护进程**。
`rocm-smi` 里也看不到 MPS 实例。所以不要因为没有 `nvidia-cuda-mps-control` 之类的进程
就以为没生效。

### 正确设置（三件事，缺一不可）

1. **所有 rank 看到同一张卡**：`CUDA_VISIBLE_DEVICES=0`
2. **`QUDA_ENABLE_MPS=1` 在 `import pyquda` 之前设置**——QUDA 与 `pyquda_comm` 都在
   `initQuda`/`initDevice` 时读这个环境变量，晚于导入就无效。
   基准脚本由 `--allow-shared-device` 自动设置，不需要手工 export。
3. **rank→device 折叠**：`effective_device = local_rank % device_count`

基准脚本的用法（只有多 rank 档需要开关，1 rank 不要带，见下节）：

```bash
CUDA_VISIBLE_DEVICES=0 \
srun --mpi=pmix --ntasks=4 --cpus-per-task=2 --kill-on-bad-exit=1 \
    "$PYQUDA_VENV/bin/python" -u pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$GAUGE" --lat 24 24 24 64 --grid 4 1 1 1 \
    --dtype c128 --solver bicgstab --tol 1e-8 --max-iter 2000 \
    --warmups 1 --repeats 2 --seed 2026 \
    --allow-shared-device \
    --report data/tmp/quda-lime/quda_bicgstab_4r_c128.json
```

注意 `mpirun` 在本机不可用（`prterun-exec-failed`，缺 `help-mpirun.txt`），
**必须用 `srun --mpi=pmix`**。`srun` 的 `--ntasks` 决定 rank 数，`--grid` 的乘积
必须与之相等。

### 1 rank 路径不变（逐位）

`--allow-shared-device` 是**纯 opt-in**，且仅当 `device_count < shared_size` 时才改行为：

- 1 rank 时 `device_count(1) >= shared_size(1)`，折叠分支不进，`QUDA_ENABLE_MPS` 不设。
- 报告里 `device_selection` / `config` 的键集也只在 opt-in 时多出
  `shared_device` / `shared_local_size` / `allow_shared_device`，默认路径键集与历史一致。

实测 1 rank 重跑（作业 `74769238`）与历史报告 `quda_bicgstab_1r_c128.json` 对比：

| 指标 | 历史（`74767831`） | 本次重跑 | 一致 |
|---|---|---|---|
| `true_res` | `6.00500919612873e-09` | `6.00500919612873e-09` | ✅ 逐位 |
| `iterations` | 23 | 23 | ✅ |
| solution `sha256` | `e3298ff7…730e7` | `e3298ff7…730e7` | ✅ 逐位 |
| `cuda_visible_devices` / `device` | `0` / `0` | `0` / `0` | ✅ |

负对照（作业 `74769480`）：2 rank **不带**开关时仍报
`local rank 1 exceeds 1 visible CUDA devices; strong-scaling runs require one
visible GPU per rank`，`stage=select_cuda_device`、`status=FAIL` —— 与历史失败完全一致。

### 实测数字（L24×64，c128，BiCGStab，tol 1e-8，`Z100SM`）

| rank | grid | local lat | warmups/repeats | iters | `true_res` | wall/次 (max) | GFLOP/s | setup |
|---|---|---|---|---|---|---|---|---|
| 1 | `1 1 1 1` | 24³×64 | 1 / 2 | 23 | `6.00500919612873e-09` | 0.630 / 0.635 s | 103.86 | 0.113 s |
| 2 | `2 1 1 1` | 12×24×24×64 | 1 / 2 | 23 | `6.00500918158481e-09` | 0.756 / 0.763 s | 104.26 | 0.286 s |
| 4 | `4 1 1 1` | 6×24×24×64 | 0 / 1 | 23 | `6.005009142039427e-09` | 0.727 s | 104.65 | 0.460 s |
| 4 | `4 1 1 1` | 6×24×24×64 | 1 / 2 | 23 | `6.005009142039427e-09` | 0.732 / 0.707 / 0.706 s | 104.65 | 0.461 s |

三个关键结论：

1. **不是加速，是等价性验证**。单卡共享时 rank 争同一份 SM 与显存带宽，
   wall time 反而随 rank 数略升（0.63 → 0.73 s），GFLOP/s 基本不动（103.9 → 104.7，
   因为 GFLOP/s 是 QUDA 按总 flops / 求解时间算的，多 rank 只是把同一份活儿切碎）。
   2/4 rank 的用途是**验证 MPI 分区路径正确**，不是提速。
2. **不同 rank 数的解在机器精度内相同**：以 1 rank 解为基准，
   2 rank `rel_diff = 2.97e-16`，4 rank `rel_diff = 4.03e-16`（`maxabs ≈ 4e-15`）。
3. **迭代数恒定 23**，残差只差末位（`6.005e-09`），说明 QUDA 的 BiCGStab 收敛路径
   与分区方式无关。

### 内存预算与 OOM 应对

单卡 `Z100SM` 可用显存 **16384 MiB**（`total_global_memory_bytes = 17163091968`）。
QUDA 在 `endQuda` 打印的 `Device memory used` 是**单个 rank** 的量：

| rank 数 | 每 rank `Device memory used` | 每 rank pinned host | 全卡合计（粗估） |
|---|---|---|---|
| 1 | 2713.0 MiB | 45.6 MiB | 2713 MiB（16.6% of 16384） |
| 2 | 1605.3 MiB | 216.0 MiB | 3211 MiB（19.6%） |
| 4 | 940.5 MiB | 216.0 MiB | 3762 MiB（23.0%） |

每 rank 显存 ≈ 全量 / rank 数再加固定的 clover/QUDA 开销，所以 **L24×64 c128 在 4 rank
下只占 23% 显存，不会 OOM**（实测 `74769238` / `74769480` 均正常退出，
`endQuda` 干净打印）。粗算公式：

```
per_rank_MiB ≈ 2713 / n_rank + 800      # 实测拟合，24³×64 c128 Clover+BiCGStab
total_MiB    ≈ 2713 + 350 × (n_rank - 1)  # 实测：1→2713, 2→3211, 4→3762
```

**OOM 时的降级顺序**（从代价小到大）：

1. **缩小 t 方向**：`--lat 24 24 24 16`（体积降到 1/4）。`--grid 4 1 1 1` 时
   local 仍是 `6×24×24×16`，所有轴保持偶数，`_validate_geometry` 直接通过。
   注意 t=16 时 `--grid 4 1 1 1` 与 `--grid 1 1 1 4` 都合法，但后者 local t=4 更省。
2. **降精度**：`--dtype c64` 理论上再省一半。
   ⚠️ **本机这个 QUDA 构建 c64 跑不通**（实测 `74768100`）：
   `pyquda_comm.pointer._NDArray "untyped ndarray has unexpected dtype=<c8>"`，
   崩在 `loadGaugeQuda` 前的 staging。所以**这条在本机不是可用选项**，
   只能用缩格点。
3. 减 `--repeats`/`--warmups` 只影响时间不影响峰值，**不能**用来躲 OOM。

由于本作业里 4 rank 档已经是 `--warmups 0 --repeats 1`，
实测确认 L24×64 **无需**降级，`quda-lime-shared.sbatch` 里的 `24 24 24 16` 回退分支
未触发（日志打印 `4 rank L24x64 passed, sub-block fallback not needed`）。

### 复现脚本

| 脚本 | 作用 | 实测结果 |
|---|---|---|
| `data/tmp/slurm/quda-lime-shared.sbatch` | 1/2/4 rank 串行 + 1 rank 不变性对照 + `24 24 24 16` 回退分支 | `74769238`，三档全 `PASS`，118 s |
| `data/tmp/slurm/quda-shared-ctl.sbatch` | 负对照（开关关掉必须失败）+ 4 rank 完整统计 + 4r/1r 解 `rel_diff` | `74769480`，负对照 `FAIL`、4r `PASS` |
| `data/tmp/slurm/quda-mps-probe3.sbatch` + `mps_necessity_probe.py` | 证明 `QUDA_ENABLE_MPS=1` 是必需的（不设则 `Too few GPUs`） | `74770150`，A 档 `rc=1`、B 档 `rc=0` |

### 踩坑记录

| 症状 | 原因 | 修法 |
|---|---|---|
| `local rank N exceeds 1 visible CUDA devices` | 基准脚本的强扩展断言 | 加 `--allow-shared-device` |
| 过了上一条后报 `Too few GPUs available on <host>` | `pyquda_comm`/QUDA 各自的同款断言 | 必须 `QUDA_ENABLE_MPS=1`，且**在 `import pyquda` 前** |
| `mpirun: prterun-exec-failed`（缺 `help-mpirun.txt`） | 本机 OpenMPI/PRRTE 安装不完整 | 用 `srun --mpi=pmix` |
| `MPI rank count 1 does not match --grid product 2` | `srun` 没吃到 `--ntasks`（`--ntasks` 写到 `srun` 上而不是 `sbatch` 上时易错） | 确认 `srun --ntasks=N` 且 `sbatch --ntasks>=N` |
| `rocm-smi` 在作业内也打印空行 | 本机 `--showmemuse` 在该 DTK 下无输出 | 用 QUDA 自己 `endQuda` 的 `Device memory used` 记账 |
| 探针里调 `pyquda.init()` 默认参数 segfault | 默认 `enable_nvshmem=True` / `enable_p2p=3`，与基准真实路径不同 | 探针必须复用基准的 init 参数；只测设备选择就直接调 `pyquda_comm.initDevice()` |
| 探针里加 `comm.Barrier()` 导致作业挂住 11 min | A 档 rank 1 抛异常退出、rank 0 在 Barrier 上永久等待 | 探针里**不要**放集合操作；靠各 rank 独立打印 |

最后两条是本任务里真实浪费掉的两轮作业（`74769564`、`74769653`），
写探针时注意。


### ⚠️ CUDA 兼容层：不要移植 qcu，`source $DTKROOT/cuda/env.sh` 即可（2026-12-02）

DTK 25.04.2 **自带 CUDA 12.6 兼容编译器**，只是不在 `PATH` 里、且路径比预期深两层：

```
/public/software/compiler/dtk-25.04.2/cuda              -> 软链到 cuda-12
/public/software/compiler/dtk-25.04.2/cuda/cuda-12/bin/nvcc   # 真实文件
nvcc --version  =>  dcc version: 25.08.0-0
                    Cuda compilation tools, release 12.6, V12.6.77
```

**正确激活方式**（`~/env.sh` 已内置，见根 `env.sh` 第 29-54 行）：

```bash
pushd "$DTKROOT/cuda" && source ./env.sh && popd
```

它会设置 `CUDA_PATH`/`CUDA_HOME`/`CUDA_BIN_PATH`/`PATH`/`LD_LIBRARY_PATH`/
`LIBRARY_PATH`/`C_INCLUDE_PATH`/`CPLUS_INCLUDE_PATH`/`CUDAARCHS`。
注意激活后的 `CUDA_PATH` 形如 `.../dtk-25.04.2/cuda/cuda`（**双重 cuda，是正确的**，
因为 `cuda-12` 内部还有一个 `cuda` 子目录，`libcudart.so.12` 就在 `/lib64` 下）。

**因此构建 PyQCU 的 DCU 后端不需要任何 CUDA→HIP 移植**：

```bash
source ~/env.sh                      # 已含上面的 pushd/source/popd
export QCU_DCU_CUDA_COMPILER=$(command -v nvcc)
bash cpp/cuda/qcu/make-dcu.sh --check   # 预检
bash cpp/cuda/qcu/make-dcu.sh build
```

产物：`data/build/cuda-qcu-dcu/libqcu.so`。

⚠️ **但 `make-dcu.sh build` 走 CMake，在本机目前必然失败**（原因见下一节）。
要真正产出 `libqcu.so` 请用「直接 nvcc 构建」。

**曾经踩过的错**（勿重复）：
- 用 `find ... -maxdepth 3 -name nvcc` 找不到就断言"DTK 没有 nvcc"——实际在第 4 层。
- 把 `hipcc` 当 nvcc 兼容编译器传给 `CMAKE_CUDA_COMPILER`，CMake 会报
  `Failed to find nvcc. Compiler Clang requires the CUDA toolkit`。
- 由此得出"需要 16810 行 CUDA→HIP 移植"的结论——**完全错误**。

### 直接 nvcc 构建 DCU 后端（绕过 CMake，2026-12-03 实测全绿）

可直接执行的完整脚本：`data/tmp/slurm/build-nvcc-direct.sbatch`（构建）与
`data/tmp/slurm/verify-nvcc.sbatch`（验证）。实测：32/32 `.cu` 编译成功、链接成功、
`nm -D libqcu.so | grep -c apply` = **40**、`--selftest` 的 `cuda` 层 **PASS**。

#### CMake 4.5 失败的确切原因

CMake 4.5 的 CUDA 语言支持先做**编译器 ID 探测**：它看到 DTK 的 `dcc` 前端
（`clang 17.0.0`）就判定编译器是 **Clang**，然后按 Clang 规则去找 **toolkit 的 nvcc**；
而 `$CUDA_PATH/bin/nvcc` 本身就是 `dcc`。探测与验证互相要求 → 循环，
`project(qcu LANGUAGES C CXX CUDA)` 永远无法 configure 完成。

**这与代码无关**：`data/tmp/slurm/probe-cerr-74773069.log` 把 CMake **生成好的
确切命令行**直接交给 `nvcc`，`rc_A=0` / `rc_B=0`（只有 warning）。

#### 确切命令行（从 `data/build/cuda-qcu-dcu/CMakeFiles/qcu.dir/` 提取，不是猜的）

```bash
NVCC=$CUDA_PATH/bin/nvcc            # .../dtk-25.04.2/cuda/cuda/bin/nvcc
MPI_ROOT=$HOME/miniforge3           # 见"坑 1"，不是 flags.make 里的 hpcx

$NVCC -Dqcu_EXPORTS \
  -I "$TREE/include" -I "$MPI_ROOT/include" \
  -O3 -DNDEBUG -std=c++11 \
  "--generate-code=arch=compute_75,code=[compute_75,sm_75]" \
  -Xcompiler=-fPIC -x cu -c SRC.cu -o SRC.o
```

与 `flags.make` 的差异只有两处，都有实测依据：

| 项 | CMake 写的 | 实际用 | 依据 |
|---|---|---|---|
| `-forward-unknown-to-host-compiler` | 有 | **去掉** | 探针 B 档 `rc_B=0`；保留会打印 `Warning: Current not support ...` |
| MPI include | `/opt/hpc/.../hpcx/v2.11.0/gcc-7.3.1/include` | **`$HOME/miniforge3/include`** | 坑 1 |

`--generate-code` 的 arch 来自 `CUDAARCHS=75`。**不要**写成 `-arch=sm_75`：
DTK 的 dcc 只接受 `--generate-code` / `-gencode` 形式。

链接（`link.txt` 的等价物）：

```bash
$NVCC -fPIC -shared -Wl,-soname,libqcu.so -o "$OUTDIR/libqcu.so" ./*.o \
  -Wl,-rpath,"$MPI_ROOT/lib:$CUDA_PATH/lib64" "$MPI_ROOT/lib/libmpi.so" \
  -L"$CUDA_PATH/lib64" -L"$CUDA_PATH/targets/x86_64-linux/lib/stubs" \
  -L"$CUDA_PATH/targets/x86_64-linux/lib" \
  -lcublas -lcurand -lcudadevrt -lcudart
```

**实测无 multiple definition**：`wilson_dslash.cu` 里每个显式实例化都带
`<T, ApplyClover, HopPhase>` 三元组，不同文件引用的组合由同一处实例化提供。

#### 唯一的真实编译错误：`HopPhase` 重构未补完

现场快照里 `include/wilson_dslash.h` 已把 4 个 `_recv` kernel 与 `wilson_dslash`
改成三模板参数 `<T, ApplyClover, HopPhase>`，`src/wilson_dslash.cu` 也做了显式实例化，
但 **5 处调用点仍是两参数**：

```text
src/multigrid.cu               : wilson_dslash<T, false><<<   × 2
src/apply_multigrid_strict.cu  : wilson_dslash<T, false><<<   × 1
src/apply_test.cu              : wilson_dslash<float|double, false><<<  × 2
```

clang 报：

```text
error: no matching function for call to 'wilson_dslash'
note: candidate template ignored: couldn't infer template argument 'HopPhase'
```

补法：加 `, false`。`define.h` 的 `_HOP_SIGN_*` 注释写明 `HopPhase=false` 不读符号位、
是字面 +1 的周期核，**与重构前逐位等价**。构建脚本在**源码快照**上打这个补丁
（不改仓库源码）：

```python
import re, pathlib
for rel in ["src/apply_test.cu", "src/multigrid.cu", "src/apply_multigrid_strict.cu"]:
    p = pathlib.Path(tree) / rel
    p.write_text(re.sub(r"(wilson_dslash<(?:T|float|double), (?:true|false))><<<",
                        r"\1, false><<<", p.read_text()))
```

若 `include/lattice_wilson_dslash.h` 里还有 `_recv<T><<<`，同一思路替换
`wilson_dslash_([xyzt])_recv<T><<<` → `_recv<T, false><<<`。

#### 三个运行时坑（都与 libqcu.so 无关，极易误判成"构建有问题"）

**坑 1 — MPI ABI 分裂（`undefined symbol: ompi_mpi_short_float`）**

| 来源 | 文件 | 版本 | 谁在用 |
|---|---|---|---|
| conda | `$HOME/miniforge3/lib/libmpi.so.40.40.8` | **5.0.11** | mpi4py（编译目标）、QUDA、`mpirun` |
| hpcx | `/opt/hpc/.../hpcx/v2.11.0/gcc-7.3.1/lib/libmpi.so.40.30.4` | 4.1 | `env.sh` 塞进 `LD_LIBRARY_PATH` |

`flags.make` 用的是 hpcx 那条，链接出的 `libqcu.so` 与 mpi4py 要两条不同的
`libmpi.so.40`，运行期报上面那个符号缺失（4.1 没有它）。
**修法**：编译与链接都用 `$HOME/miniforge3`，并把 `miniforge3/lib` 放
`LD_LIBRARY_PATH` **最前**。校验：`libqcu NEEDED` = `[libmpi.so.40]`，
`RUNPATH` 含 `miniforge3/lib`，且 `nm -D $MPI_ROOT/lib/libmpi.so.40 | grep -c ompi_mpi_short_float` ≥ 1。

**坑 2 — UCX 的 CUDA 传输撞 DTK 的 ROCm 桩（`Signal: Aborted` / para 124）**

conda OpenMPI 5 默认 `pml=ucx`，UCX 探测 DTK 的 `libcuda.so.1`（其实是 ROCm 适配层），
`cuDeviceGetAttribute(124)` 不认识该枚举 → abort：

```text
[3] .../cuda/cuda/lib64/libcuda.so.1(+0x257e9)
[4] .../cuda/cuda/lib64/libcuda.so.1(cuDeviceGetAttribute+0xca)
[5] .../ucx/libuct_cuda.so.0(uct_cuda_copy_md_is_dmabuf_supported+0x3f)
```

这与本文「并行策略」节第 4 条是**同一个根因**（那边从 `LD_LIBRARY_PATH` 侧解决，
这里从 UCX 侧解决，两条路都实测可行）。2026-12-03 已定位并用变量根治：

```bash
# ✅ 正解（作业 74783188/74783233/74783308/74783421 实测）
export UCX_MODULES=-cuda        # 只这一条就够；见「✅ 已修复」一节

# ⚠️ 下面两条是历史记录，其中 UCX_MODULE_SKIP 不是有效变量名
# export UCX_MODULE_SKIP=cuda   # 无效：libucs.so.0 里没有这个变量
# export UCX_TLS=sm,self,tcp    # 无效：TLS 只挑传输，组件 open 阶段的探测照样发生
```

**坑 3 — hpcx 的 mca 插件被 conda OpenMPI 加载（`Signal: Segmentation fault`）**

即使 `miniforge3/lib` 在前，只要 `LD_LIBRARY_PATH` 还含 hpcx 路径，
conda OpenMPI 5 就会从 hpcx 的 `lib/openmpi/` 加载 **4.1 版本**的插件：

```text
[4] /opt/hpc/.../hpcx/v2.11.0/.../lib/openmpi/mca_btl_vader.so(+0x46fc)
[5] .../miniforge3/bin/../lib/libopen-pal.so.80(mca_btl_base_select+0x10b)
```

**修法**：把 hpcx 整段从 `LD_LIBRARY_PATH` 剔掉，并钉住 OPAL 前缀
（`env.sh` 把 `OPAL_PREFIX` 指到了 hpcx，必须覆盖）：

```bash
LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' \
                    | grep -v hpcx | grep -v '^$' | paste -sd:)
export LD_LIBRARY_PATH="$HOME/miniforge3/lib:$LD_LIBRARY_PATH"
export OPAL_PREFIX="$HOME/miniforge3"
export OPAL_PLUGIN_PATH="$HOME/miniforge3/lib/openmpi"
unset PMIX_PREFIX
```

**坑 3b — 登录 shell 下缓冲模式 `Allreduce` 报 `MPI_ERR_OTHER`、`MPI.Finalize` 段错误（`2026-12-07` 复现）**

在**登录节点**直接继承登录 shell 的环境（hpcx `OPAL_PREFIX` + hpcx/DTK
`LD_LIBRARY_PATH`）时，conda OpenMPI 5.0.11 + mpi4py 4.1.2 即使
`MPI.Is_initialized()` 为真，缓冲模式归约也失败：

```text
mpi4py.MPI.Exception: MPI_ERR_OTHER: known error not in list
```

最小复现（`float64` 与 `complex128`、`COMM_WORLD`/`COMM_SELF` 均复现）::

```python
from mpi4py import MPI
import numpy as np
send = np.arange(4.0); recv = np.empty_like(send)
MPI.COMM_WORLD.Allreduce(sendbuf=send, recvbuf=recv, op=MPI.SUM)  # MPI_ERR_OTHER
```

同一进程退出时 `MPI.Finalize` 还会 SIGSEGV。这是坑 3 的同一污染源，但
上面「剔 hpcx + OPAL_PREFIX=miniforge3」的修法在登录 shell 里可能改为
`pml` 无组件或继续段错误（本机 2026-12-07 实测）。**登录节点做纯 CPU
的 docs/release 门（`pyqcu.testing.docs_examples`、`release_check`）时，
直接用干净环境**：

```bash
env -i HOME="$HOME" PATH="$HOME/miniforge3/bin:/usr/local/bin:/usr/bin:/bin" \
    PYTHONPATH="$PWD" TERM=dumb python3 -m pyqcu.testing.docs_examples
```

实测干净环境下同一 `libmpi.so.40` 的缓冲 Allreduce、`python -m pyqcu --json`、
`--selftest` 全部正常；2026-12-07 的 0.1.24 在线门禁在此环境下 18/18。
计算节点仍按本文档的作业模板 + `source ~/env.sh`，不要套用这条登录节点配方。
**坑 3c — 重建/安装期间删除 `pyqcu/*/libqcu.so` 会让在跑作业 SIGBUS（`2026-12-07` 实测）**

`setup.py` 会删除“本次构建未产出”的 `pyqcu/*/libqcu.so` 副本。工作树在 **NFS** 上时，
已把该库映射进进程的在跑作业会在换页时收到 **SIGBUS**（两个作业同时在 21:21 崩溃，
step 退出码 135）。触发序列：登录 shell 缺 DTK 环境 → `install.sh dcu` 失败 →
清理逻辑删除副本 → 运行中作业缺页。

规则：
- 重建前先 `source ~/env.sh` 并 `export QCU_DCU_CUDA_COMPILER=$(command -v nvcc)`，
  预检 `bash cpp/cuda/qcu/make-dcu.sh --check`；
- **不要在作业踩步期间运行 `setup.py build_ext` / `install.sh`**；确需重建时先让
  队列空闲（`squeue -u $USER` 为空）；
- 恢复：`cp data/build/cuda-qcu-dcu/libqcu.so pyqcu/cuda/libqcu.so`
  （本机产物 md5 `1d9d4a21…`；2026-12-07 换页验证 1340 次/38.48 s 复现）。

**坑 4 — MPI 走了 CUDA device-aware 路径，多 rank 慢 66–96 倍（`2026-12-03` 定位并根治）**

这是本项目在 AC9R 上**最贵的一个坑**：没有任何报错、迭代数与真残差完全正确，
只有墙钟慢两个数量级，因此长时间被误判成「MPI 扩展性本身差」「kernel 效率低」
「每 dslash 12 处 stream sync」。

### 症状

同一份代码、同一 gauge、同 atol，仅改变 rank 数：

| rank | solve 墙钟 | 每迭代 | 迭代数 | 真残差 |
|---|---|---|---|---|
| 1 | **0.2805 s** | 15.6 ms | 18 | 4.5107e-07 |
| 2 | **20.8365 s** | 1096 ms | 19 | 2.3579e-07 |
| 4 | **29.5484 s** | 1477 ms | 20 | 1.1118e-07 |

**迭代数与真残差在 1/2/4 rank 之间逐位相同** —— 所以不是数值问题，是数据路径。
（注：迭代数 18/19/20 的差异是另一个独立缺陷，见「split 算符错误」一节。）

### 根因：三重检查都说「可以」，实际不行

1. OpenMPI 随包的 `mpi-ext.h` **存在**且定义 `MPIX_CUDA_AWARE_SUPPORT 1`
   → `qcu_mpi_compile_cuda_aware()` 返回 true。
2. DTK 的 CUDA 兼容层把 HIP 指针报告为 `cudaMemoryTypeDevice`
   → `qcu_cuda_pointer_is_device()` 也说 "device"。
3. 于是 OpenMPI 走 **CUDA mpiext 路径**去处理一个它的 ROCm 传输**无法解引用**的指针，
   每个 halo slice 都退回 host/BAR bounce。

**注意方向：`device_mpi = true` 才是慢的那一边，pinned-host 才是快的。**

### 修法（已落到 `cpp/cuda/qcu/include/lattice_mpi.h`）

ROCm 构建下**默认不走 device-aware**；显式 `PYQCU_MPI_DEVICE_AWARE=1` 仍可强行启用
（且仍受 vendor capability bit 守卫），以便继续测试那条坏路径。

```cpp
// 检测 ROCm 构建（OpenMPI 编译时带 ROCm 支持）
inline bool qcu_mpi_build_has_rocm_ext() {
#if defined(OMPI_HAVE_MPI_EXT_ROCM)
  return true;
#else
  return false;
#endif
}

// 默认值计算里：ROCm 构建且未被显式打开 → 置 0
if (value != 0 && qcu_mpi_build_has_rocm_ext() && !forced_on) value = 0;
```

### 实测收益（job 74814514，真实 LIME 24³×64，c128，Clover Schur BiCGStab，
`atol=1e-6`，warmups 2 / repeats 3，一卡一 rank，默认环境）

| rank | auto（device-aware，坏） | pinned-host | 加速 | 迭代数 / 真残差 |
|---|---|---|---|---|
| 1 | 0.2805 s | 0.2805 s | 1.00× | 18 / 4.5107e-07 |
| 2 | 20.8365 s | **0.3148 s** | **66.2×** | 19 / 2.3579e-07（逐位相同）|
| 4 | 29.5484 s | **0.3081 s** | **95.9×** | 20 / 1.1118e-07（逐位相同）|

### 诊断要点（避免再次误判）

- **判据**：若「迭代数与真残差跨 rank 一致、但墙钟劣化两个数量级」，
  直接查 `PYQCU_MPI_DEVICE_AWARE` / `qcu_mpi_device_aware()` 的返回值，
  而不是去数 `cudaStreamSynchronize` 或怀疑 kernel。
- **验证方式**：`PYQCU_MPI_DEVICE_AWARE=0` 跑一次即可对比；
  两者数值输出必须逐位相同，否则说明还有别的问题。
- **不要**因为 `mpi-ext.h` 存在或 capability bit 为 1 就相信 CUDA-aware 可用；
  ROCm 构建下这两个检查都不可信。


#### Cython 桥：不能用 `setup.py`，用 cython + g++ 两步

`python setup.py build_ext --inplace` 在本机因**纯打包元数据**失败，与 DCU 无关：

```text
ValueError: invalid pyproject.toml config: `project.license`.
configuration error: `project.license` must be valid exactly by one definition (2 matches found)
```

两步法，参数照抄 `setup.py` 的 `_cuda_extension()`：

```bash
PY=$PYQUDA_VENV/bin/python
INC_PY=$($PY -c "import sysconfig;print(sysconfig.get_paths()['include'])")
INC_NP=$($PY -c "import numpy;print(numpy.get_include())")
EXT=$($PY -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")

$PY -m cython -3 --cplus -I pyqcu/cuda/qcu -I cpp/cuda/qcu/python \
    -o /tmp/qcu.cpp pyqcu/cuda/qcu/qcu.pyx
g++ -O3 -std=c++11 -fPIC -c /tmp/qcu.cpp -o /tmp/qcu.o \
    -I"$INC_PY" -I"$INC_NP" -I pyqcu/cuda/qcu -I cpp/cuda/qcu/python
g++ -shared -o "pyqcu/cuda/qcu$EXT" /tmp/qcu.o -L cpp/cuda/qcu -lqcu \
    -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$PWD/cpp/cuda/qcu" -Wl,-rpath,"$HOME/miniforge3/lib"
cp -f data/build/cuda-qcu-dcu/libqcu.so pyqcu/cuda/libqcu.so   # 桥在 $ORIGIN 找它
```

#### 验证脚本必须设 `PYTHONPATH`

`benchmark_qcu_lime_mpi.py` 按路径执行时 `sys.path[0]` 是**脚本自己的目录**
（`pyqcu/testing/qcu`），不是仓库根，于是 `from pyqcu.cuda import qcu` 命中
`$HOME/miniforge3/lib/python3.10/site-packages/pyqcu`（没编 CUDA 桥的那份）：

```text
AttributeError: module 'pyqcu.cuda.qcu' has no attribute 'applyInitQcu'
```

修法：`export PYTHONPATH="$REPO:${PYTHONPATH:-}"`。

#### 实测结果（构建 `74774152`，验证 `74775197`）

```text
32/32 .cu rc=0（无 error，284 s，xargs -P 8）
link rc=0，无 multiple definition
libqcu.so 16154144 bytes
sha256 82f9da50d7b40b588b312154f792041c9b6cb5848a53e5b2f927b298dcd28cb4
nm -D | grep -c apply = 40   （36 个 applyXxxQcu + 4 个 LatticeCloverMultigrid）
```

`--selftest --json --lattice 4 4 4 4`（单卡 Z100SM）：

```text
torch PASS  72 it  1.5870920151428436e-06
kupl  PASS  17 it  2.537481975650735e-07
cuda  PASS  Z100SM capability 9.0  true_residual 7.663369956389943e-07  2.72 s
overall PASS
```

`benchmark_qcu_lime_mpi.py --grid 1 1 1 1 --dtype c128`（真实 LIME，L24×64，
mass −0.277，csw 1.160920226，`atol=1e-6`，`max_iter=2000`）：

| 指标 | PyQCU (DCU) | QUDA 基线 | 备注 |
|---|---|---|---|
| status | **PASS** | PASS | |
| 迭代数 | **18**（4 次采样全 18） | 23 | 收敛判据不同，不可直接比 |
| 独立 true residual | **4.51e-07** | 6.005e-09 | PyQCU 默认 `atol=1e-6`；QUDA 跑的是 `tol=1e-8` |
| steady solve | **0.2807 s** | 0.6458 s | |
| 估算 GFLOP/s | **392.1** | 103.9 | 估算模型不同（见报告 `estimated_gflops.model`） |
| clover setup even/odd | 0.3966 / 0.3969 s | — | |

**不要把这组数字读成"PyQCU 比 QUDA 快 4 倍"**：两者 `tol`（1e-8 vs 1e-6）与
GFLOP/s 估算模型都不同，迭代数 18 vs 23 正是收敛判据差异的直接后果。
可比的只有：**同一张卡、同一份规范 LIME 配置、同一个 RHS seed，两套后端都 PASS
且独立 residual 都在各自 `atol` 内**。

### 并行策略：一卡一 rank（不是单卡多 rank）

PyQCU 与 QUDA 的生产并行拓扑都是 **1 MPI rank = 1 张 DCU**。跨设备并行必须走
MPI 格点分域，不得在单卡上叠多个 rank 当加速路径。实测（作业 `74773751`，
`--gres=dcu:4`，3 档全 `PASS`，每 rank 不同物理卡）的完整 rank→PCI 映射表、
性能分析与踩坑记录见 [`references/one-card-one-rank.md`](references/one-card-one-rank.md)。

#### ✅ 2026-12-03 20:3x 再次确认（perambulator 端到端，作业 `74783962`）

同一套规则在 `pyqcu/testing/simple/perambulator_quda_bench.py` 上**不需要任何新
调整**即通过 6/6 档（`--gres=dcu:4`，节点 `c10r4n05`，`TRES=cpu=8,mem=28000M,
gres/dcu=4`）：

| rank | grid | `device` | `visible_device_count` | `CUDA_VISIBLE_DEVICES` | status |
|---|---|---|---|---|---|
| 1 | `1 1 1 1` | 0 | 4 | `0,1,2,3` | PASS |
| 2 | `2 1 1 1` | 0 / 1 | 4 | `0,1,2,3` | PASS |
| 4 | `4 1 1 1` | 0 / 1 / 2 / 3 | 4 | `0,1,2,3` | PASS |

两条可直接照抄的事实（都是本次实测，不是推断）：

1. **`srun` 不加任何绑定量时，每个 rank 都看到全部 4 张卡**
   （`visible_device_count=4`、`CUDA_VISIBLE_DEVICES=0,1,2,3`），
   代码用 `effective_device = local_rank` 各取一张。这正是想要的。
2. **不要 `unset`/`export CUDA_VISIBLE_DEVICES` 去"帮忙"**：本次作业脚本里
   那句 `unset CUDA_VISIBLE_DEVICES` 对 task 无效（`srun` fork 时按 GRES 重写），
   实测报告里仍是 `0,1,2,3`。留着无害，但**不能拿它当绑定手段**。

作业模板：`data/tmp/slurm/peramb-quda.sbatch`（`--gres=dcu:4 --ntasks=4
--cpus-per-task=2`，`srun --mpi=pmix --ntasks=N` 无 `--gpu-bind`）。

四条要点：


1. **作业级申请多卡**：`#SBATCH --gres=dcu:N`，`N ≤ 4`（节点 4 张 Z100SM）。
   **旧版"QOS 每作业最多 1 块 DCU"已过期，2026-12-03 实测推翻**：
   `--gres=dcu:1/2/4` 的 `--test-only` 与真实分配都通过
   （`74774013` 拿到 `TRES=cpu=16,mem=56000M,node=1,billing=16,gres/dcu=4`）；
   `--gres=dcu:5` 报 `allocation failure: Requested node configuration is not available`。
   `sacctmgr show qos partition_xahdtest` 的 `MaxTRESPU` 是 `gres/dcu=40,node=10`
   （**按用户累计**，不是每作业），故真正的每作业上限就是节点卡数 4。
2. **不要 `export CUDA_VISIBLE_DEVICES`**。它是**每进程**变量，`srun` fork 每个 task 时
   按该 task 的 GRES 绑定结果**重写**它，父 shell 的 `export` 对 task 无效。这就是
   `--gres=dcu:4` 却看到 `device_count == 1`、报
   `local rank 1 exceeds 1 visible CUDA devices` 的真实原因。
3. **绑定方式：默认（不加任何绑定量）即可**。4 rank 都看到全部 4 张卡，
   `_configure_cuda_device()` 用 `local_rank` 做 `set_device` 得到 `device = 0/1/2/3`。
   `--gpu-bind=none` 等价；`--gpu-bind=per_task:1` / `--dcu-bind=per_task:1` /
   `--dcus-per-task=1` 虽把每 rank 绑到**不同物理卡**（PCI 总线号可证），却让
   `device_count` 变 1，反而触发强扩展断言。`--gres-flags=enforce-binding` 无额外效果。
   **三种绑定方式的逐项探针矩阵（A0–A6，7 档全 `rc=0` + 负对照）见
   [`references/one-card-one-rank.md`](references/one-card-one-rank.md) §A。**
4. **`MPI_Init` 阶段 `abort(6)` + `para: 124` 的真因是 `LD_LIBRARY_PATH`，不是"多卡"**。
   conda UCX 在组件 open 时调 `cuDeviceGetAttribute(124)`，而 DTK 的 CUDA 兼容层桩实现
   不认识该枚举 → `abort(6)`。**⚠️ 本节早先写的"只要 `device_count > 1` 就会崩"已被
   作业 `74773744` 证伪**：该作业里 `CUDA_VISIBLE_DEVICES=0,1,2,3` / `0,1` / **`0`**
   三种可见张数**全部** abort。真因是 `~/env.sh`（mtime `2026-12-03 00:28:27`）把
   `/public/software/compiler/dtk-25.04.2/cuda/cuda/lib64`（及 `cuda/cuda/extras/CUPTI/lib64`、
   `cuda/lib64`）放进 `LD_LIBRARY_PATH` 前部，UCX 于是加载到 DTK 的 `libcuda.so.1` 桩。
   作业 `74773790` 只改这一个变量即定性（`--gres=dcu:4`，2 rank）：

   | 条件 | `ctypes.CDLL("libcuda.so.1")` | `MPI_Init` |
   |---|---|---|
   | 完整 `env.sh` 环境 | 解析到 DTK 桩 | ❌ `rc=134`，para 124 |
   | **摘掉 `*/dtk-25.04.2/cuda*`** | `<none>` | ✅ `rc=0`，2/2 rank |
   | 完整环境 + `pml=ob1` | 解析到 DTK 桩 | ✅ `rc=0`（绕开 UCX 也通） |
   | 摘掉 DTK cuda，4 rank | `<none>` | ✅ `rc=0`，4/4 rank |

   历史"单卡多 rank"作业（`74769238`/`74769480`）没崩，是因为它们 23:18 的报告里
   `environment.ld_library_path` **不含**这两段 —— 不是"只有 1 张卡"。
   `UCX_TLS=...`（含 `^cuda_copy,^cuda_ipc,^gdr_copy`）**无效**：TLS 只挑传输，
   组件 open 阶段的 `cuDeviceGetAttribute` 照样发生（作业 `74773000` 4×2 矩阵实测）。
   该兼容层**只在构建期需要**（给 QCU DCU 后端找 `nvcc`），运行期走 HIP，不需要它。

```bash
# ---- 一卡一 rank 作业定稿模板（对应作业 74774013 / 74783308：1/2/4 rank 三档全 PASS）----
# 修法零（2026-12-03 新增，推荐）：只禁 UCX 的 cuda 模块，不动 LD_LIBRARY_PATH。
#   实测 `74783308`：--gres=dcu:4，1/2/4 rank 全部 PASS，1 rank 的解与历史基线
#   sha256 逐位相同（e3298ff7…730e7）。
export UCX_MODULES=-cuda
# 自检（可选）：应看到 "module is disabled: cuda"，且没有 libuct_cuda.so.0.0.0
UCX_LOG_LEVEL=debug ucx_info -d 2>&1 | grep -E "module is disabled: cuda|loaded .*libuct_cuda"

# 修法一（等效）：摘掉不该出现在运行期的 CUDA 兼容层，保留默认 UCX PML
# LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' \
#     | grep -v "/dtk-25.04.2/cuda" | paste -sd:)
# export LD_LIBRARY_PATH
# 自检：必须打印 <none>，否则 UCX 会加载 DTK 的 libcuda 桩并在 MPI_Init 里 abort
# python3 -c 'import ctypes;print(ctypes.CDLL("libcuda.so.1")._name)' 2>/dev/null || echo '<none>'

# 修法二（等效，绕开 UCX；本任务不需要 GPU-aware MPI）
# export OMPI_MCA_pml=ob1; export OMPI_MCA_btl=self,vader,tcp

unset CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES QUDA_ENABLE_MPS
srun --mpi=pmix --ntasks=4 --cpus-per-task=2 --kill-on-bad-exit=1 \
    "$PYQUDA_VENV/bin/python" -u pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$GAUGE" --lat 24 24 24 64 --grid 4 1 1 1 --dtype c128 --solver bicgstab \
    --tol 1e-8 --max-iter 2000 --warmups 1 --repeats 2 --seed 2026 \
    --report data/tmp/quda-lime/quda_bicgstab_4r_1card_c128.json
```

> 注意 `--cpus-per-task=2`：模板早先写的 `4` 在 `--ntasks=4` 下是 16 核，
> 会被调度器拒绝（`Requested node configuration is not available`，
> 见硬约束 4「超过 8 核不可用」）。`74783308` 用 `2` 提交成功
> （`TRES=cpu=8,mem=28000M,node=1,billing=8,gres/dcu=4`）。

实测（L24×64，c128，BiCGStab）：1/2/4 rank 的 solve wall 为
**0.6299 / 0.3829 / 0.2378 s**（1.00×/1.64×/**2.65×**，效率 100%/82%/66%），迭代数恒 23，
`true_res` 同量级（`6.005e-09`）。**这是真实加速**（对比「单卡多 rank」的 0.63→0.73 s
反而变慢），但 4 rank 效率仅 66%：24³×64 太小压不满多卡，Halo 交换与 BiCGStab 全局点积
占比高，且 `setup` 每 rank 都要重复读 LIME + 建 clover（0.1158→0.1682 s，**不随 rank 降**）。
拓扑正确性（`device` 互不相同、`rocm-smi --showuse` 4 卡同时 ~100%）与加速比是两件事。

**独立复现（作业 `74774013`，节点 `c10r3n15`，`TRES=...gres/dcu=4`，干净 `LD_LIBRARY_PATH`
下默认 UCX PML）**：同样的 1/2/4 rank 三档全 `PASS`，`setup` `0.1167 / 0.2729 / 0.2269 s`，
solve wall **`0.6297 / 0.3832 / 0.2390 s`**（2.63× at 4 rank），
`rel_diff` 2 rank `2.97e-16`、4 rank `4.03e-16`（`maxabs` 3.6e-15 / 4.4e-15），
`rocm-smi --showuse` 4 张卡各 141 个采样点、峰值 **100/100/100/100%**。
1 rank 的 `true_res` / `iterations` / 解 `sha256`（`e3298ff7…730e7`）与历史单卡报告逐位一致。

#### rank → device 映射表、硬件独占证据、口径差异、复现脚本、踩坑记录

以上细节（含 `rocm-smi --showuse` 的逐卡利用率、一卡一 rank 与"单卡多 rank"的
两套数字为何不能混用、8 个复现脚本的实测结果、6 条专属踩坑）**全部移到
[`references/one-card-one-rank.md`](references/one-card-one-rank.md)**，本文件只留结论。

三条最常用的速查：

| rank 数 | `--grid` | rank → `device_selection.device` | 物理卡 PCI bus（`c10r3n14`） |
|---|---|---|---|
| 1 | `1 1 1 1` | `r0 → 0` | `0000:04:00.0` |
| 2 | `2 1 1 1` | `r0 → 0`, `r1 → 1` | `04` / `26` |
| 4 | `4 1 1 1` | `r0 → 0`, `r1 → 1`, `r2 → 2`, `r3 → 3` | `04` / `26` / `43` / `63` |

- **独占性证据**：2 rank 档 `rocm-smi --showuse` 只有 `HCU[0]/[1]` 非零，另两张恒 0；
  4 rank 档 4 张同时 ~100%。
- **两套口径不能混用**：一卡一 rank（`--gres=dcu:4`）4 rank solve 0.239 s = 真实加速 2.63×；
  单卡多 rank（`--gres=dcu:1` + MPS）4 rank 0.706 s = 反而变慢，**非生产拓扑**。
- **4 rank 效率只有 66%**，24³×64 压不满多卡；`setup` 每 rank 重复读 LIME + 建 clover，
  不随 rank 降。要接近线性扩展需更大格点。

### DCU/CUDA 后端的实际构建结果（2026-12-02 实测）

**构建成功**，产物：

```
data/build/cuda-qcu-dcu/libqcu.so      16,154,208 字节
apply* 导出符号                          40 个
ldd                                      无缺失
```

**但 CMake 4.5 走不通**，报：

```
CMake Error: Failed to find nvcc.
Compiler Clang requires the CUDA toolkit. Please set the CUDAToolkit_ROOT variable.
```

原因：CMake 4.5 把 DTK 的 `dcc` 识别成 Clang，再去找 toolkit 的 nvcc，形成循环。
显式传 `-DCMAKE_CUDA_COMPILER_TOOLKIT_ROOT` / `-DCUDAToolkit_ROOT` / `-DCUDA_TOOLKIT_ROOT_DIR`
**都不能解决**。实际可用的是 `data/tmp/slurm/build-dcu3.sbatch` 那条路径（记在
`logs/` 的对应任务日志里）。

**同时必须修的两个源码缺陷**（否则 16 个编译错误）：

`cpp/cuda/qcu/include/wilson_dslash.h` 给若干内核加了 `HopPhase` 模板参数，
但 `cpp/cuda/qcu/include/lattice_wilson_dslash.h` 的**调用侧没同步**：

| 内核 | 原调用 | 修正 |
|---|---|---|
| `wilson_dslash_x/y/z/t_recv` | `<T><<<` | `<T, false><<<`（各 4 处） |
| `wilson_dslash` | `<T, false><<<`（只有 2 个参数） | `<T, false, false><<<`（5 处） |

编译错误签名就是 `couldn't infer template argument 'HopPhase'`。
**注意**：改成 `false` 只是让周期路径恢复可用；`HopPhase=true`（边界相位）虽有实例化，
但 `wilson_dslash.h:56` 的 `launch_wilson_dslash()` 分派函数**全库零调用**，
所以 **CUDA 侧的边界相位仍未接线**——与 KUPL 侧 `set_ptrs` 通道 INACTIVE 是同一类
"实现了但没接通"。

**Cython 桥**（`pyqcu/cuda/qcu.cpython-310-x86_64-linux-gnu.so`，约 542 KB）：

```bash
# cythonize 后手工 g++ 链接，关键在于补 Python.h 与 numpy include
PYINC=$HOME/miniforge3/bin/python -c "import sysconfig;print(sysconfig.get_paths()['include'])"
NPYINC=$HOME/miniforge3/bin/python -c "import numpy;print(numpy.get_include())"
g++ -shared -fPIC -O3 -std=c++11 \
    -I"$PYINC" -I"$NPYINC" -I pyqcu/cuda/qcu -I cpp/cuda/qcu/python \
    build/cython/pyqcu/cuda/qcu/qcu.cpp \
    -L cpp/cuda/qcu -lqcu -Wl,-rpath,'$ORIGIN' \
    -o pyqcu/cuda/qcu.cpython-310-x86_64-linux-gnu.so
```

**桥加载时必须让 `libqcu.so` 与它同目录**（`rpath=$ORIGIN`）：

```bash
cp data/build/cuda-qcu-dcu/libqcu.so pyqcu/cuda/libqcu.so
```

验证（`python -m pyqcu --json`，在计算节点 sbatch 内跑）：

```json
"cuda": {
  "available": true,
  "path": ".../pyqcu/cuda/qcu.cpython-310-x86_64-linux-gnu.so",
  "library": ".../pyqcu/cuda/libqcu.so"
}
```

**已知坑**：`--selftest` 在计算节点会因 conda 的 UCX 与 hpcx 冲突而段错误
（`libuct_cuda.so.0` 的 `uct_md_open`）。`--json` 能正常跑。绕开方式：
`OMPI_MCA_pml=ob1`、`OMPI_MCA_osc=pt2pt`、`unset UCX_TLS`。


### ⚠️ MPI/UCX 双版本冲突（2026-12-03 实测，会阻断所有 PyQCU 的 DCU 测试）

计算节点上存在**两套 OpenMPI**，运行时可能错选：

```
conda : $HOME/miniforge3/lib/libmpi.so.40.40.8     (OpenMPI 4.1.x，mpi4py 按此编译)
hpcx  : /opt/hpc/.../hpcx/v2.11.0/.../libmpi.so.40.30.4  (OpenMPI 2.x/3.x)
```

**症状一**（库版本不匹配）：

```
ImportError: .../mpi4py/MPI...so: undefined symbol: ompi_mpi_short_float
```

`ompi_mpi_short_float` 是 OpenMPI 4.x 的符号，hpcx 2.x 没有。

**症状二**（UCX CUDA 传输层）：

```
libuct_cuda.so.0(+0xcacd)
libuct.so.0(uct_md_open+0x27)
... ompi_mpi_instance_init ...
Segmentation fault (core dumped)
```

UCX 尝试初始化 CUDA 传输层（`uct_md_open`）时与 DTK 驱动不兼容。

**修复**（两条一起用）：

```bash
# 1) 让 libmpi.so.40 解析到 conda 的 4.1 版本
export LD_LIBRARY_PATH="$HOME/miniforge3/lib:$LD_LIBRARY_PATH"
# 2) 禁用 UCX 的 cuda 传输层
export UCX_TLS=self,tcp
export UCX_MEMTYPE_CACHE=n
export OMPI_MCA_pml=ob1
export OMPI_MCA_osc=pt2pt
```

注意：`python -m pyqcu --json` **不需要**这些设置也能跑（它走
`importlib.metadata` 与 launcher 环境变量，不初始化 MPI）；只有
`--selftest` 和真正用 mpi4py 的路径才需要。


### ⚠️ PyQCU 的 CUDA 后端必须用 `$PYQUDA_VENV/bin/python`，不能用 base python

这是尝试 `--selftest` 时踩到的第三个坑（前两个是 MPI 双版本与 UCX 传输层）：

```
nvidia/cuda_runtime/lib/libcudart.so.12(cudaGetDeviceCount+0x4a)
libc10_cuda.so(_ZN3c104cuda12device_countEv)
THCPModule_getDeviceCount_wrap
Segmentation fault (core dumped)
```

根因：**base 环境的 torch 是 PyPI 的 CUDA 版**（`torch 2.6.0`，带 `nvidia/cuda_runtime/lib/libcudart.so.12`），
它调 `cudaGetDeviceCount` 时与 DTK 的 HIP 运行时段错误。

**正确做法**：PyQCU 的 DCU 路径必须用 DCU 版 torch：

```bash
$PYQUDA_VENV/bin/python -m pyqcu --selftest --json --lattice 4 4 4 4
```

`$PYQUDA_VENV` 里是 `torch 2.1.0+dtk` + `HIP 5.7`。

**四层环境都要对**（缺一即失败）：

| 层 | 要求 |
|---|---|
| libmpi | `LD_LIBRARY_PATH` 里 conda 的 4.1 优先（否则 `ompi_mpi_short_float` 未定义） |
| UCX | `UCX_TLS=self,tcp` + `UCX_MEMTYPE_CACHE=n`（否则 `uct_md_open` 段错误） |
| MPI PML | `OMPI_MCA_pml=ob1`、`OMPI_MCA_osc=pt2pt` |
| torch | 必须 `$PYQUDA_VENV/bin/python`（base 的 PyPI CUDA torch 会段错误） |


### ⚠️ 先用"已验证成功的作业环境"，再考虑加变量

实测对比（同为 DCU 计算、同为 `$PYQUDA_VENV/bin/python`）：

| 环境设置 | 结果 |
|---|---|
| **只** `conda activate base` + `source ~/env.sh` + `quda_activate_pyquda` | ✅ **PASS**（`quda-lime-shared.sbatch`，1/2/4 rank 全通） |
| 额外加 `LD_LIBRARY_PATH` 前置 conda lib + `UCX_TLS` + `OMPI_MCA_pml/osc/btl="^ucx"` | ❌ 段错误（`mca_btl_base_select` 或 `ompi_mpi_instance_init`） |

也就是说：**`env.sh` 已经处理好了 MPI/UCX 的大部分冲突**，手工再加变量反而会破坏它。

正确顺序：
1. 先照抄 `data/tmp/slurm/quda-lime-shared.sbatch` 的最小环境；
2. 只有在它失败时，才按报错逐个加变量；
3. 每加一个变量记录"加之前/加之后"的报错，不要一次加一堆。

**已知的反例**（别重犯）：
- 强制 `OMPI_MCA_pml=ob1` → `mca_btl_base_select` 段错误（没有可用 BTL）。
- 手工把 conda 的 lib 前置 → 可能让 hpcx 的组件找不到依赖。
- 在 base python 里跑 CUDA 测试 → PyPI CUDA torch 的 `libcudart` 与 DTK 冲突，
  `cudaGetDeviceCount` 段错误。必须用 `$PYQUDA_VENV/bin/python`。


### ⚠️ 【历史】`--selftest` 在 `$PYQUDA_VENV` 下会 abort，但 `benchmark_quda_lime_mpi.py` 不会

> ⚠️ **abort 部分已由 `export UCX_MODULES=-cuda` 修复**（见「✅ 已修复」）。
> 但 `--selftest` 在 `c06r2n07` 上仍会**段错误**（`74783243`），那是 base torch 的
> `libcudart` 与 DTK HIP 冲突，**与 MPI/UCX 无关**，本节不再适用。
> 下面保留的是修复前的导入顺序分析。

两个脚本用同一 venv、同一设备、同一批库，结果却相反。根因在**导入顺序**：

| 脚本 | 首个 MPI 相关导入 | 修复前 | 修复后 |
|---|---|---|---|
| `benchmark_quda_lime_mpi.py` | `import pyquda_comm.array`（`:872`）→ `import pyquda`（`:899`） | ✅ 通过 | ✅ 通过 |
| `pyqcu --selftest` | 经 `pyqcu.torch` 间接 `import mpi4py.MPI` | ❌ abort | ⚠️ 过了 MPI，仍段错误（torch 原因） |

失败堆栈固定为：

```
libcuda.so.1(cuDeviceGetAttribute+0xca)          ← DTK 的 CUDA 兼容层
libuct_cuda.so.0(uct_cuda_copy_md_is_dmabuf_supported+0x3f)
libuct.so.0(uct_md_open)
libucp.so.0(ucp_init_version)
libmpi.so.40(mca_pml_ucx_open)
... ompi_mpi_instance_init ...
Aborted (core dumped)
```

即 `pml_ucx` 在 `MPI_Init` 时打开 `libuct_cuda`，后者调 DTK 的
`libcuda.so.1::cuDeviceGetAttribute` 并 abort。

**试过且无效的方案**（勿重复；正解是 `UCX_MODULES=-cuda`，实测见 `74783188`）：

| 方案 | 结果 |
|---|---|
| **`UCX_MODULES=cuda` 的减法**：`UCX_MODULES=-cuda` | ✅ **正解** |
| `UCX_TLS=self,tcp` | 无效（`pml_ucx` 仍 open `uct_cuda`） |
| `UCX_MODULE_DISABLE=cuda` / `UCX_MODULE_SKIP=cuda` | 无效：**变量名都不存在**（`strings libucs.so.0` 只有 `MODULES`） |
| `UCX_CUDA_COPY_DMABUF=no` | 无效：属性 124 被无条件查询 |
| `UCX_MODULE_DIR=<私有目录>` | 无效：UCX 1.22 忽略该变量 |
| `OMPI_MCA_pml=ob1` | 单独用变成 `mca_btl_base_select` 段错误；**配 `btl=self,vader,tcp` 则有效** |
| `OMPI_MCA_pml/osc/btl="^ucx"` | 仍段错误 |
| `LD_LIBRARY_PATH` 前置 conda lib | 不解决 uct_cuda 这条路径 |
| `srun --mpi=pmix` 启动 | 不解决 |

**可用做法**：DCU 上的实测走 `benchmark_quda_lime_mpi.py`
（自带正确的 `pyquda_comm` 先行导入），或在自己的脚本里**先** `import pyquda_comm`
再 import 任何 `mpi4py` 的路径。


### ✅ 已修复（2026-12-03 03:5x，作业 `74783188` / `74783243` / `74783308` / `74783421`）

> **先看这一节。** 下面几节保留的是**修复前**的失败记录，作为机理与反例证据。
> 现在的正确做法只有一条：

```bash
export UCX_MODULES=-cuda      # ← 唯一需要的修复；放在 source ~/env.sh 之后、srun 之前
```

#### ✅ 已内置进 `~/env.sh`（2026-12-03 傍晚起，无需在作业里再写）

`~/env.sh`（→ `~/configure/lib/ac9r-v20261202/env.sh`）**第 208 行**已有

```bash
export UCX_MODULES="${UCX_MODULES:--cuda}"
```

所以**只要作业脚本 `source ~/env.sh`，`UCX_MODULES=-cuda` 就自动生效**，
不需要（也不应该）在每个 `.sbatch` 里重复 `export`。用 `:-` 保留调用方覆盖权。

实测确认（作业 `74783956` / `74783962` / `74784838`，节点 `c10r3n05` /
`c10r4n05` / `c10r3n14`）：三个脚本均**只** `source ~/env.sh` + `quda_activate_pyquda`、
未写任何 `export UCX_MODULES`，日志里 `UCX_MODULES=-cuda`，全部 `rc=0` 无 abort。
`peramb-qcu.sbatch` 的首行打印即为

```text
=== host=c10r3n05 ===
UCX_MODULES=-cuda
TRES=cpu=4,mem=14000M,node=1,billing=4,gres/dcu=1
```

> ⚠️ **反过来的一条纪律**：`env.sh` 已修好时，**不要**再往作业里堆
> `OMPI_MCA_pml/osc/btl` 与 `UCX_TLS`。历史上 `data/tmp/slurm/peramb-qcu.sbatch`
> 同时写了 `LD_LIBRARY_PATH` 前置 + `OMPI_MCA_pml="^ucx"` + `UCX_TLS=self,tcp`，
> 结果是 `MPI_Init` 里 `ucp_init_version` → `libucp.so.0` abort（`rc=134`，
> 作业 `74775814`）。**最小环境（conda base + env.sh + quda_activate_pyquda）
> 才是能跑的**，与本 skill「⚠️ 先用"已验证成功的作业环境"，再考虑加变量」一致。

修复后实测（节点 `c06r2n07` / `c10r4n05`）：

| 判据 | 修复前 | 修复后 |
|---|---|---|
| `import mpi4py.MPI` | ❌ `abort(6)` `para: 124` | ✅ `MPI_OK <host>` |
| `init([1,1,1,1], backend='torch', backend_target='hip')` | ❌ 同上 | ✅ `RESULT OK` ×2 连跑 |
| `benchmark_quda_lime_mpi.py` 1 rank | ✅（唯一可用的绕法） | ✅ 逐位等于历史基线 |
| 一卡一 rank 1/2/4 rank（`--gres=dcu:4`） | ❌ | ✅ 3/3 `PASS` |
| `python -m pyqcu --selftest` | ❌ abort | ⚠️ 单靠这一行仍失败，但加上「坑 3」的 hpcx-clean 环境即三层全 PASS（见「鲁棒性」§D） |

#### 可直接复制的完整作业模板（实测 `74783308`，1/2/4 rank 全 PASS）

```bash
#!/bin/bash
#SBATCH --job-name=dcu-mpi
#SBATCH --partition=xahdtest
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2          # 4 会变 16 核，超 8 核上限被拒
#SBATCH --gres=dcu:4
#SBATCH --time=00:30:00
set -uo pipefail
. "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate base
source "$HOME/env.sh" >/dev/null 2>&1
quda_activate_pyquda
export UCX_MODULES=-cuda           # ← 唯一的新增行
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# 最小判据
srun --mpi=pmix --ntasks=1 --cpus-per-task=2 "$PYQUDA_VENV/bin/python" -c "
import pyquda_comm.array
from pyquda import init
init([1,1,1,1], backend='torch', backend_target='hip')
print('RESULT OK')"

# 端到端（真实 LIME，1 rank）
srun --mpi=pmix --ntasks=1 --cpus-per-task=2 \
    "$PYQUDA_VENV/bin/python" -u pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$HOME/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime" \
    --lat 24 24 24 64 --grid 1 1 1 1 --dtype c128 --solver bicgstab \
    --tol 1e-8 --max-iter 2000 --warmups 1 --repeats 2 --seed 2026 \
    --report data/tmp/quda-lime/quda_bicgstab_1r_c128_revive.json
```

可直接使用的脚本：`data/tmp/slurm/mpi-revive-final.sbatch`（对照矩阵见
`data/tmp/slurm/mpi-revive-matrix2.sbatch`）。

#### 修复效果的逐项证据

| 作业 | 内容 | 结果 |
|---|---|---|
| `74783188` | 13 档对照矩阵（控制组 + 8 种方案，`import mpi4py` 判据） | 见下面「逐条实测对照表」 |
| `74783243` | 最小判据连跑 2 次 + 裸 `mpi4py` + 端到端 1 rank | `RESULT OK` ×2、`MPI_OK`、benchmark `PASS`（rc=0） |
| `74783308` | 精细/粗放两种 `UCX_MODULES` 等价性 + `--gres=dcu:4` 1/2/4 rank | 6/6 全 PASS，`TRES=...gres/dcu=4` |
| `74783421` | 1 rank 的解与历史基线比 sha256 | **`e3298ff75bd85bff…730e7` 完全相同**，`iterations` 23→23，`true_res` `6.00500919612873e-09` 逐位相同 |
| **`74783535`** | **`env.sh` 已落地修复的端到端**（作业脚本**不**手工 export），节点 `c10r3n14` | 见下 |

`74783535` 的逐项输出（这是**最终交付形态**的验证）：

```text
HOST=c10r3n14
未手动 export 时 UCX_MODULES=-cuda   <- 来自 env.sh
module.c:339  UCX  DEBUG module is disabled: cuda, skipping
加载的 libuct_cuda 次数: 0
libcuda.so.1 是否仍可解析: libcuda.so.1     <- 仍可解析，只是 UCX 不再 dlopen 它

裸 import mpi4py : MPI_OK c10r3n14
最小判据 round 1 : RESULT OK
最小判据 round 2 : RESULT OK

端到端 1 rank    : srun rc=0, status PASS->PASS
                   solution.sha256 IDENTICAL: True
                   iterations [23]->[23], true_res 逐位相同: True

生产拓扑 4 rank  : srun rc=0, status PASS
                   devices [0,1,2,3]（一卡一 rank，单节点 c10r3n14）
                   iters [23,23,23,23]
                   true_res [6.005009142039427e-09] × 4（与历史 4 rank 一致）

torch 2.1.0 hip 5.7.24164 avail True count 4
pyquda 0.10.54
```

注意 `libcuda.so.1` 仍然可解析（DTK 的 CUDA 兼容层还在 `LD_LIBRARY_PATH` 里，
构建期 `nvcc` 仍能用），只是 **UCX 不去 `dlopen` 它**了 —— 这正是本方案
比「清 `LD_LIBRARY_PATH`」更保守的地方。

#### 根因（这次是确定的，不是推测）

两个条件**同时**成立才会崩，去掉任一个就不再崩：

1. `libuct_cuda.so.0` 的 `DT_NEEDED` 里有 **`libcuda.so.1`**：
   ```text
   $ readelf -d $HOME/miniforge3/lib/ucx/libuct_cuda.so.0.0.0 | grep NEEDED
   (NEEDED)  Shared library: [libcuda.so.1]
   (NEEDED)  Shared library: [libnvidia-ml.so.1]
   ```
2. **全机唯一**的 `libcuda.so.1` 在 DTK 里：
   ```text
   $ ldconfig -p | grep libcuda.so      # 空
   FOUND /public/software/compiler/dtk-25.04.2/cuda/cuda/lib64/libcuda.so.1
                                                    -> libcuda.so.560.35.03
   ```
   而 `~/env.sh` 自 **2026-12-03 00:28**（`configure/lib/ac9r-v20261202/env.sh`
   mtime）起会 `source $DTKROOT/cuda/env.sh`，把
   `/public/software/compiler/dtk-25.04.2/cuda/cuda/lib64` 放进 `LD_LIBRARY_PATH`。

于是 `ldd libuct_cuda` 从「`libcuda.so.1` not found → dlopen 失败 → UCX 优雅降级」
变成「解析到 DTK 桩 → `uct_md_open` 时调 `cuDeviceGetAttribute(124)` → `abort(6)`」。

**这就是「23:18 全部 PASS、02:25 之后 3/3 全 abort」的真因**：不是节点差异、
不是内存、不是我的代码，而是 `env.sh` 在中间那次改动里给运行期塞进了 CUDA 兼容层。
早先记的六条「已证伪解法」大多只在**症状侧**打转（换 PML、清 `UCX_TLS`、清
`LD_LIBRARY_PATH` 里别的段），没有一条真正阻止 `libuct_cuda` 被 `dlopen`。

#### 解法 A（推荐）：`UCX_MODULES=-cuda`

```bash
source ~/env.sh
quda_activate_pyquda
export UCX_MODULES=-cuda          # UCX 识别为「禁用 cuda 模块」，等价于全禁用可选模块
```

`UCX_MODULES` 是 UCX 1.22 的合法变量（`ucx_info -c` 会打印它）。语法是
**「基线 + `-name` 减法」**，但本机实测有一条反直觉的规则：

| `UCX_MODULES` | 实际加载的 `libuct_*` 模块 | cuda 模块 |
|---|---|---|
| `all`（默认） | `cma, cuda, ib, ib_efa, ib_mlx5, ib_mlx5_gda, rdmacm` | 加载 |
| **`-cuda`** | **（无）** | **不加载 ✅** |
| `all,-cuda` | `cma, cuda, ib, ...` | **仍加载 ❌（减法被忽略）** |
| **`cma,ib,rdmacm`** | `cma, ib, rdmacm` | **不加载 ✅（精细版）** |
| `-cuda,-cma` / `none,-cuda` | （无） | 不加载 ✅ |

- **只有负项（`-cuda`）时，正项列表为空 → 所有可选模块都不加载**。对本机用途
  无害：`ucx_info -d` 在 `UCX_MODULES=-cuda` 下仍列出
  `self, tcp, sysv, posix` 四个内存域（这些编译进 `libucs`/`libuct`，
  不受 `UCX_MODULES` 影响），只是失去 `mlx5_0`（IB）与 `cma` 两个域。
- `all,-cuda` 这种写法**减法不生效**，别用。
- **要保留 IB 又要禁 cuda，用正项列表 `UCX_MODULES=cma,ib,rdmacm`**
  （实测 `libuct_cuda` 加载次数 = 0，`mlx5_0` 域仍在）。本机 `mlx5_0` 存在，
  但所有测试都是单节点，两种写法结果等价；跨节点作业建议用精细版。

> ⚠️ **"两种写法结果等价"只对正确性成立，对多 rank 性能不成立（2026-12-03 实测推翻）。**
> 作业 `74811188`（同一节点 `c10r4n10`、同一 CLI、串行 4 档，QUDA BiCGStab
> L24×64 c128 tol 1e-8 warmups 2 repeats 3，4 rank）：
>
> | `UCX_MODULES` | LD 去 DTK cuda | 4r solve (s) | s/iter |
> |---|---|---|---|
> | **`-cuda`**（env.sh 默认） | 否 | 0.3514 | 0.01528 |
> | **`cma,ib,rdmacm`** | 否 | **0.2363** | **0.01027** |
> | `all` | 是 | **0.2363** | 0.01027 |
> | `all` | 否（负对照） | `rc=134` abort `para: 124` | — |
>
> 迭代数（23）与真残差（`6.005009142e-09`）三档完全相同，所以差的是**通信**：
> `-cuda` 丢掉了 `cma`（单节点共享内存传输），4 rank 慢 **1.49×**。1 rank 无差异
> （两组都是 0.630 s）。
>
> **取舍**：只求能跑通 / 与历史 0.400、0.348 对齐 → 保持 env.sh 默认 `-cuda`；
> **要满多 rank 性能 → 在作业里 `export UCX_MODULES=cma,ib,rdmacm`**（写在
> `source ~/env.sh` 之后即可，`${VAR:-...}` 保留调用方设置）。
> 完整 6 组 × 2 档 tol 数据见 `pyqcu-testing-pyquda` 的「✅✅ 严格可比 QUDA 基线」节。

自检（不碰 DCU，登录节点即可做）：

```bash
# 必须打印「没有 libuct_cuda」或至少确认 module is disabled: cuda
UCX_MODULES=-cuda UCX_LOG_LEVEL=debug ucx_info -d 2>&1 \
    | grep -E "loaded .*libuct_|module is disabled: cuda"
# 期望：module is disabled: cuda, skipping  ；且不出现 libuct_cuda.so.0.0.0
```

#### 解法 B（等效，只禁运行期的 CUDA 兼容层）：摘掉 `LD_LIBRARY_PATH` 的 DTK cuda 段

作业 `74783188` 的 E1 档实测同样 PASS（`MPI_OK`）：

```bash
LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' \
    | grep -v '/dtk-25.04.2/cuda' | grep -v '^$' | paste -sd:)
export LD_LIBRARY_PATH
```

**A 与 B 互为正交验证**：A 让 `libuct_cuda` 不被 `dlopen`，B 让它的
`DT_NEEDED` 解析失败。两条都能单独解决问题，说明根因判断正确。

**推荐 A**：它只动 UCX 的模块选择，不碰 `LD_LIBRARY_PATH`（后者还会影响
`torch`/`hip` 的库解析，牵一发动全身）。该兼容层**只在构建期需要**
（给 QCU DCU 后端找 `nvcc`），运行期走 HIP 不需要它。

#### 对 `python -m pyqcu` 的影响（修复后）

- `--json`：✅ 可用（不初始化 MPI，本来就行）
- `--selftest`：**部分恢复**。`import mpi4py` 那一步已经不 abort 了，但继续往下仍
  **段错误**。⚠️ **先前记的"是 `torch`/`libcudart` 冲突造成的"已被证伪**
  （作业 `74783432` / `74783632`）：真实栈是
  `mca_btl_vader.so`（hpcx 的 4.1 插件）→ `mca_btl_base_select` → `MPI_Init_thread`，
  纯 MPI 侧，与 torch 无关。**加上「坑 3」的 hpcx-clean 环境 + `pml=ob1` + `btl`
  即可三层全 PASS**（作业 `74783672`）。完整证据见「鲁棒性与边界条件」§D。
- 若不想叠那套环境，DCU 自检仍以
  `benchmark_quda_lime_mpi.py --report` 为准（本解法已足够）。

#### 修复前后对自建脚本的要求（已放宽）

旧版本要求「必须在任何 `mpi4py` 路径之前先 `import pyquda_comm`」。**修复后这条
约束消失了**：`import mpi4py.MPI` 单独一行就 OK（`74783188` 的 A1/C2/E1/F1–F4 档
全部 PASS）。`import pyquda_comm` 先行仍然是好习惯，但不再是正确性前提。

---

## 鲁棒性与边界条件（2026-12-03 03:4x–04:0x 实测）

> 作业 `74783432`（A/B/C/D 全套，`c10r4n05`，3 min 39 s）、
> `74783434`/`74783436`/`74783437`（三节点，各 ~1 min）、
> `74783632`/`74783672`/`74783693`（D 节的 2×2 分解与最小环境定位）、
> `74783739`（写入时机复核）。
>
> 复现脚本（都在 `data/tmp/slurm/`，可直接 `sbatch`）：
> `ucx-robust.sbatch`、`ucx-node.sbatch`、`ucx-selftest2.sbatch`、`ucx-minenv.sbatch`、`ucx-when.sbatch`。
>
> 这些作业**都在脚本里自己 `export UCX_MODULES=-cuda`**，不依赖 env.sh 的默认值，
> 所以下面的结论在 env.sh 前后两版里都成立。

### A. 可复现性

#### A.1 同一作业内连跑 3 次（1 rank，`--warmups 1 --repeats 2`）

作业 `74783432`、节点 `c10r4n05`、`TRES=billing=16,cpu=16,gres/dcu=4,mem=56000M`：

| run | `status` | `iterations` | `true_res` | solve wall |
|---|---|---|---|---|
| 1 | PASS | `[23]` | `6.00500919612873e-09` | 0.6319 s |
| 2 | PASS | `[23]` | `6.00500919612873e-09` | 0.6321 s |
| 3 | PASS | `[23]` | `6.00500919612873e-09` | 0.6318 s |

三次残差**逐位相同**（同一个 float64 字面量，没有再抖），wall 抖动 < 0.1%（纯计时噪声），
且与历史基线（`74767831`）逐位相同。

#### A.2 节点无关性：3 个不同节点各 1 次

| 作业 | 节点 | `status` | `iterations` | `true_res` | solve wall | 解 HDF5 `sha256` |
|---|---|---|---|---|---|---|
| `74783434` | `c10r3n00` | PASS | `[23]` | `6.00500919612873e-09` | 0.6301 s | `e3298ff75bd85bff…730e7` |
| `74783436` | `c10r4n10` | PASS | `[23]` | `6.00500919612873e-09` | 0.6297 s | `e3298ff75bd85bff…730e7` |
| `74783437` | `c10r3n17` | PASS | `[23]` | `6.00500919612873e-09` | 0.6298 s | `e3298ff75bd85bff…730e7` |

三节点的迭代数、残差、**规范化解的 `sha256`** 完全相同，也与单节点作业一致
→ **解法与节点无关**。

这**彻底推翻**了本文件早先"`import mpi4py` 的 abort 是节点相关"的猜测
（见「🔵【已被取代】」节）：那次差异的真因只是 UCX 的 cuda 模块，
而 `env.sh` 在 03:49 补上默认值之后，任何节点都一致。

> `solution.sha256` 只有加 `--solution-output <file.h5>` 才写进报告，默认是 `null`。
> 三节点都在报告里写入了同一个 sha256，所以是**逐位相同**而不是"同量级"。
> 每个 `.h5` 是 169875456 字节（`[4,3,24,24,24,64] complex128`），核对完已删除；
> **sha256 仍保存在各自的 `ucx_node_<host>_<job>.json` 里**，可复核。

### B. 边界条件

#### B.1 多 rank（一卡一 rank，`--gres=dcu:4`）

| rank | `--grid` | `status` | `iterations` | `true_res` | solve wall |
|---|---|---|---|---|---|
| 2 | `2 1 1 1` | PASS | `[23, 23]` | `6.00500918158481e-09` | 0.4380 s |
| 4 | `4 1 1 1` | PASS | `[23, 23, 23, 23]` | `6.0050091420394266e-09` | 0.3836 s |

与「并行策略：一卡一 rank」节的历史实测**逐位相同**（2 rank `6.00500918158481e-09`、
4 rank `6.005009142039427e-09`）；`device_selection` 里 `visible_device_count=4`、
`device=0/1/2/3` 互不相同。→ **MPI 多进程下同样有效，且不改变数值结果**。

#### B.2 负对照：同一作业内剥掉变量（证明是变量起效，不是环境自愈）

`env -u UCX_MODULES srun …`，同一 shell / 同一 venv / 同一节点，只差这一个变量：

```text
[c10r4n05:23418] Signal: Aborted (6)
[c10r4n05:23418] [ 4] .../cuda/cuda/lib64/libcuda.so.1(cuDeviceGetAttribute+0xca)
[c10r4n05:23418] [ 5] .../ucx/./libuct_cuda.so.0(uct_cuda_copy_md_is_dmabuf_supported+0x3f)
[c10r4n05:23418] [ 7] .../lib/libuct.so.0(uct_md_open+0x27)
control_rc=134
```

加了 `rc=0` / 剥掉 `rc=134`；作业 `74783739` 在 `c06r2n07` 上复现同样结果。
更强的反证：显式设 `UCX_MODULES=all`（= 恢复默认）同样 `rc=134`（`74783739` Q4）
—— **是「值等于 `-cuda`」起效，不是「变量存在」起效**。

#### B.3 写入时机：⚠️ 本任务原假设已被证伪，且 `~/env.sh` 已自带该默认值

`~/env.sh`（软链到 `configure/lib/ac9r-v20261202/env.sh`）**在 2026-12-03 03:49:12
新增了这一段**（第 203 行）：

```bash
export UCX_MODULES="${UCX_MODULES:--cuda}"
```

所以现状是：**只要 `source ~/env.sh`，就已经有这个修复了，不需要再手工 export。**
`${VAR:-default}` 是「保留已有值」，因此**既不会覆盖**手工设的值，**也不强制**：

| 场景（作业 `74783739`，节点 `c06r2n07`） | `UCX_MODULES` |
|---|---|
| 先 `unset` 再 `source ~/env.sh` | `-cuda`（env.sh 提供默认）；`import mpi4py` → `MPI_OK` |
| 先 `export UCX_MODULES=-cuda` 再 `source` | `-cuda`（保留） |
| 先 `export UCX_MODULES=all` 再 `source` | `all`（保留，**说明不是强制覆盖**） |

关于"必须在 `source ~/env.sh` **之后**"：

- 在 **03:49 之前**的 env.sh 里（作业 `74783432`/`74783434`/`74783436`/`74783437`
  全部在 03:46 提交，用的就是那一版；证据：`ucx-robust` 日志 `before source: [<unset>]`
  —— 该 echo 在脚本 `source ~/env.sh` 之后，说明当时的 env.sh 不设该变量），
  env.sh **完全不碰** `UCX_MODULES`，写在之前/之后都行；
  该作业的 B.5b 档实测「先 export 再 source」→ 子进程仍看到 `-cuda`，
  benchmark `rc=0`、`PASS`、`[23]`、`6.00500919612873e-09`。
- 在 **03:49 之后**的 env.sh 里，默认值由 env.sh 提供，手工 export 在前后都只是
  覆盖同一个值（实测两向都保留）。

**仍建议写在 `source ~/env.sh` 之后**（两条理由，与"env.sh 会重置"无关）：

1. `env.sh` 现在是这段配置的**权威来源**；手工 export 放在其后可作为
   显式覆写，一旦 env.sh 将来改成强制赋值，这个位置依然正确。
2. 与 `quda_activate_pyquda`（其中再次 `module load` 并前置 `LD_LIBRARY_PATH`）
   的相对顺序无所谓，但把 export 放最后可避免"我到底有没有设上"的歧义。

自检一行（不需要 DCU）：

```bash
source ~/env.sh >/dev/null 2>&1; echo "[${UCX_MODULES:-<unset>}]"    # 期望 [-cuda]
```

#### B.4 `srun` 会自动传递，**不需要**写在 `srun` 命令行前

```text
srun ... python -c 'print(os.environ.get("UCX_MODULES"))'                → -cuda
srun ... --export=ALL python -c 'print(os.environ.get("UCX_MODULES"))'   → -cuda
```

`srun` 默认 `--export=ALL`，父 shell 的 `export` 对每个 task 可见（作业 `74783432` C.7）。
不要写 `srun UCX_MODULES=-cuda …`（会被当成可执行文件名）。唯一注意：若用了
`--export=NONE` 或显式白名单，必须把 `UCX_MODULES` 列进去（或靠 env.sh 在
每个 task 里重新 source）。

### C. 与 `OMPI_MCA_pml=ob1` 的组合：不冲突，也确实不需要

`UCX_MODULES=-cuda` 保持在位，再叠加 PML/BTL（作业 `74783432`）：

| 额外变量 | `rc` | `status` | `iterations` | `true_res` |
|---|---|---|---|---|
| `OMPI_MCA_pml=ob1` | 0 | PASS | `[23]` | `6.00500919612873e-09` |
| `+ OMPI_MCA_btl=self,vader,tcp` | 0 | PASS | `[23]` | `6.00500919612873e-09` |

共存无害、数值不变。**只留 `UCX_MODULES=-cuda` 就够**：`pml=ob1` 是绕开 UCX 的
另一条路（「坑 2」修法二），两个一起用属于重复配置，而且历史记录显示
**单独** `pml=ob1` 不带 `btl` 会 `mca_btl_base_select` 段错误 —— 多一个要维护的
变量就多一个出错面，所以首选不叠。

⚠️ 但在 `--selftest` / KUPL 路径上 `pml=ob1` + `btl` 是**必需**的，见 §D。

### D. 对 PyQCU 自身的影响：这一行**不是万能的**

作业 `74783432`（只有 `UCX_MODULES=-cuda`，`LD_LIBRARY_PATH` 保持 `env.sh` 原样）：

| 测试 | 结果 |
|---|---|
| `python -m pyqcu --json` | ✅ `rc=0`，`package=pyqcu version=0.1.20`，`cuda.available=true`（bridge + `libqcu.so` 都在位） |
| `python -m pyqcu --selftest --json --lattice 4 4 4 4` | ❌ `rc=139` **段错误**（已不是 abort） |
| KUPL `applyLaplacianQcu`（`pytest …::test_kupl_python_laplacian`） | ❌ `rc=139` 段错误 |

`--selftest` 的段错误栈**与 UCX 无关**，是 hpcx 的 4.1 版 mca 插件被 conda
OpenMPI 5 加载（「坑 3」）：

```text
[ 4] /opt/hpc/software/mpi/hpcx/v2.11.0/gcc-7.3.1/lib/openmpi/mca_btl_vader.so(+0x46fc)
[ 5] .../miniforge3/bin/../lib/libopen-pal.so.80(mca_btl_base_select+0x10b)
[ 6] .../libmpi.so.40(mca_bml_r2_component_init+0x13)
...  ompi_mpi_instance_init → MPI_Init_thread
```

即 **`--selftest` 有两个互相独立的失败点**：UCX 的 cuda 模块（本解法解决）
**和** hpcx 的 mca 插件（本解法不解决）。2×2 分解（作业 `74783672`，
全程 `unset PMIX_PREFIX`）：

| 档 | LD 摘 hpcx + `OPAL_PREFIX`/`OPAL_PLUGIN_PATH` 钉 miniforge3 | `pml=ob1`+`btl` | `--selftest` |
|---|---|---|---|
| T1 | ✅ | ❌ | ❌ `No components were able to be opened in the pml framework` |
| T2（**不加** `UCX_MODULES=-cuda`） | ✅ | ❌ | ❌ 同上 —— **与 UCX 无关** |
| T3 | ✅ | ✅ | ✅ **三层全 PASS** |

T3 实测（`74783672`，节点 `c10r3n05`，`UCX_MODULES=-cuda` 仍在位）：

```text
torch  PASS 72 it 1.5870920151428436e-06  cpu
kupl   PASS 17 it 2.5981276507991424e-07  cpu
cuda   PASS      true_residual 7.663369956389943e-07  Z100SM
overall PASS
KUPL applyLaplacianQcu: 1 passed, 1 warning in 3.75s
同一环境下 benchmark 1 rank: PASS [23] 6.00500919612873e-09
```

→ **能跑 `--selftest` 与 KUPL 的最小环境**（作业 `74783693` 用 10 档探针矩阵确认，
`74783672` T3 是完整跑通的那次）：

```bash
unset PMIX_PREFIX                                            # env.sh 里是 unset，这里保险
LD_LIBRARY_PATH="$HOME/miniforge3/lib:$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' \
    | grep -v hpcx | grep -v '^$' | paste -sd:)"
export LD_LIBRARY_PATH OPAL_PREFIX="$HOME/miniforge3" \
       OPAL_PLUGIN_PATH="$HOME/miniforge3/lib/openmpi"
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
export UCX_MODULES=-cuda
```

探针矩阵（`74783693`，10 档；`--selftest` 只在其中 2 档实跑过，其余由 `74783432`/`74783632` 提供）：

| LD | `OPAL_*` 钉 miniforge3 | `pml=ob1`+`btl` | `import mpi4py` | `--selftest` |
|---|---|---|---|---|
| 含 hpcx（`env.sh` 原样） | — / 有 | — / 有 | ✅ `rc=0`（档 `1a/1b/1c`） | ❌ hpcx `mca_btl_vader.so` → `mca_btl_base_select` 段错误（`74783432`、`74783632` 档 1） |
| 摘 hpcx | — / 有 | — | ✅ `rc=0`（档 `2a/2b/2c/2d`） | ❌ `No components were able to be opened in the pml framework`（档 2c 形态，实跑） |
| 摘 hpcx | 有 | ✅ | ✅（档 `2e/2f`） | ✅ **三层 PASS**（档 2f 形态，实跑；退出阶段仍 `rc=139`，见下） |

也就是说：**`import mpi4py` 的门槛比 `--selftest` 低得多**，不能用一个判据代替另一个。
`import mpi4py` 能过 ≠ `--selftest` 能过（`mca_btl_base_select` 只在
`ompi_osc_base_find_available` 之后的初始化路径上才被触发）。
「LD 含 hpcx + `pml=ob1` + `btl` 时 `--selftest` 能否过」**本轮没测**，不要据上表推断。

#### 两个残留缺陷（与本解法无关，排查 append 时不要混进来）

1. **`--selftest` 写完 PASS JSON 后在退出阶段段错误。**
   作业 `74783693`：`rc=139`，但 `ucx_minenv_final_74783693.json` 里
   `overall=PASS`、`torch`/`kupl`/`cuda` 三层全 `PASS`。栈只有两帧：

   ```text
   [ 0] /usr/lib64/libpthread.so.0(+0xf5d0)
   [ 1] /work/home/ac9rhm6bgh/PyQCU/cpp/cuda/qcu/libqcu.so(+0xf21b21)
   ```

   是 CUDA 后端 `applyEndQcu` 的清理路径。**判据：看 JSON 的 `overall`，不要只看 rc。**
2. **KUPL 需要 `$HOME/miniforge3/lib` 在 `LD_LIBRARY_PATH` 里。**
   否则 `--json` 报 `kupl.available=false` /
   `OSError: /usr/lib64/libstdc++.so.6: version 'GLIBCXX_3.4.20' not found`
   （系统 `libstdc++` 太旧，KUPL 的 `libqcu.so` 用 conda 的 g++ 编译）。
   打包/环境问题，与 UCX 无关。

#### 写作业模板时的推荐分层

| 用途 | 需要的环境 |
|---|---|
| `benchmark_quda_lime_mpi.py`（QUDA/PyQUDA，1/2/4 rank） | `source ~/env.sh` 即可（已含 `UCX_MODULES=-cuda`） |
| 自建脚本 / 裸 `import mpi4py` | 同上 |
| `python -m pyqcu --json` | 同上 |
| `python -m pyqcu --selftest`、KUPL 的 `mpi4py` 路径 | 再叠加上面「最小环境」一节 |

---

### 🔴 【历史，修复前的记录】决定性结论：计算节点上 `import mpi4py.MPI` 本身就会 abort

> ⚠️ 本节是**修复前**（2026-12-03 02:25–03:30）的现象记录，用来解释根因。
> 现在的正确做法见上面「✅ 已修复」一节。**不要再照本节的"唯一可用路径"办事。**

2026-12-03 实测，最小复现：

```python
import mpi4py.MPI    # ← 只这一行，就 abort
```

```
libcuda.so.1(cuDeviceGetAttribute+0xca)          ← DTK CUDA 兼容层
libuct_cuda.so.0(uct_cuda_copy_md_is_dmabuf_supported+0x3f)
libuct.so.0(uct_md_open)
libucp.so.0(ucp_init_version)
libmpi.so.40(mca_pml_ucx_open)
... ompi_mpi_instance_init ...
Aborted (core dumped)
```

`pml_ucx` 在 `MPI_Init` 时无条件打开 `libuct_cuda`，后者调 DTK 的
`libcuda.so.1::cuDeviceGetAttribute` 并 abort。

**这不是 PyQCU/PyQUDA 的缺陷，是 conda 的 UCX 与 DTK CUDA 兼容层的不兼容。**

**逐条实测对照表（2026-12-03 03:4x，作业 `74783188`，节点 `c06r2n07`，
判据都是 `python -c "import mpi4py.MPI"`）**：

| 方案 | 结果 | rc | 报错 / 原因 |
|---|---|---|---|
| **无（控制组）** | ❌ | 134 | `para: 124` + `libuct_cuda.so.0(uct_cuda_copy_md_is_dmabuf_supported+0x3f)` |
| **`UCX_MODULES=-cuda`** | ✅ | 0 | —（**这就是解法**） |
| `UCX_MODULES=cma,ib,rdmacm` | ✅ | 0 | —（精细版，保留 IB/CMA） |
| `UCX_MODULES=-cuda,-ib,-rdmacm` | ✅ | 0 | — |
| 摘掉 `LD_LIBRARY_PATH` 的 `*/dtk-25.04.2/cuda*` | ✅ | 0 | —（解法 B） |
| `UCX_CUDA_COPY_DMABUF=no`（想跳过 dmabuf 探测） | ❌ | 134 | **无效**：`uct_cuda_copy_md_is_dmabuf_supported` 无条件查询属性 124，开关只影响结果使用 |
| `UCX_TLS=sm,self` | ❌ | 134 | **无效**：TLS 只挑传输，组件 open 阶段的 `cuDeviceGetAttribute` 照样发生 |
| `UCX_MODULE_DIR=<私有目录，排除 libuct_cuda>` | ❌ | 134 | **无效**：UCX 1.22 忽略 `UCX_MODULE_DIR`，debug 日志证明仍读 `$HOME/miniforge3/lib/ucx` |
| `UCX_MODULE_DISABLE=cuda`（历史记录） | ❌ | — | **变量名不存在**，`strings libucs.so.0 \| grep -c MODULE_DISABLE` = 0。正解是 `UCX_MODULES` |
| `OMPI_MCA_pml=ob1` + `OMPI_MCA_btl=self,vader,tcp` | ✅ | 0 | 有效（绕开 ucx PML），但 `--selftest` 等间接路径仍会踩别的坑 |
| `OMPI_MCA_pml=cm` | ✅ | 0 | 有效（老式 PML） |
| `OMPI_MCA_pml=^ucx` + `show_load_errors=0` | ✅ | 0 | 有效 |
| `OMPI_MCA_pml=ob1` + `osc=pt2pt` + `btl=self,vader,tcp` | ✅ | 0 | 有效 |
| `OMPI_MCA_pml=ob1`（**单独**用，不带 btl） | ❌ | 段错误 | `mca_btl_base_select`，因为没有可用 BTL |
| `srun --mpi=pmix` | ❌ | 134 | 与 abort 无关 |

**结论**：所有 PASS 的方案都作用在**同一个点**——要么不 `dlopen`
`libuct_cuda`（`UCX_MODULES`），要么不让它解析到 DTK 的 `libcuda.so.1`
（清 `LD_LIBRARY_PATH`），要么根本不走 `pml_ucx`（换 PML）。
所有 FAIL 的方案都**没有**改变这个点（`UCX_TLS`/`DMABUF`/`MODULE_DIR` 都只影响
cuda 组件**被加载之后**的行为）。

**修复前的唯一可用路径**（现已不需要）：`benchmark_quda_lime_mpi.py` ——
它在 `:872` **先 `import pyquda_comm.array`**，再 `import pyquda`（`:899`）。

**修复前对 `python -m pyqcu` 的影响**：
- `--json`：✅ 可用（走 `importlib.metadata` + launcher 环境变量，不初始化 MPI）
- `--selftest`：❌ abort（经 `pyqcu.torch` 间接 `import mpi4py`）
- KUPL/CUDA 的原生调用：需要 `import mpi4py`，修复前在 DCU 节点上不可用。

**修复前的推论（现已作废，仅存档）**：
- ~~KUPL（纯 CPU 后端）的测试全部在登录节点跑~~ —— 修复后计算节点也能跑；
  但**登录节点没有 DCU**，纯 CPU 的 KUPL 测试在登录节点跑仍然更省资源（见硬约束 1）。
- ~~CUDA/DCU 后端的测试只有 `benchmark_quda_lime_mpi.py` 这条路~~ —— 已不成立。

实测佐证（登录节点 `login10`，修复前后都成立）：

```
$ mamba run -p data/tmp/venv-release python -c "import mpi4py.MPI; import pyqcu.kupl.qcu"
kupl import OK on login node          ← 成功，无 abort
（退出时有 MPI_Comm_free after MPI_FINALIZE 警告，无害）
```

登录节点从不 abort，是因为它的 `LD_LIBRARY_PATH` 里没有 DTK cuda 段、
`ldconfig` 里也没有 `libcuda.so.1`，`libuct_cuda` 的 `dlopen` 直接失败 →
UCX 优雅降级。**这是同一机理的另一侧证据**，不是"登录节点特殊"。


### 🔵 【已被取代】关键：`import mpi4py` 的 abort 曾被怀疑是**节点相关**的

> ⛔ **本节结论已被「✅ 已修复」一节取代，不要照这里的推论办事。**
> 真因是 `~/env.sh` 在 **2026-12-03 00:28** 的改动（新增
> `source $DTKROOT/cuda/env.sh`）把 DTK 的 `libcuda.so.1` 塞进了运行期
> `LD_LIBRARY_PATH`；**与节点无关**。下面保留的是排查过程，作为
> 「同一脚本同节点、跨小时结果翻转」时的判据纪律示例。

2026-12-03 实测统计：

| 节点 | 作业数 | abort 数 | 结论 |
|---|---|---|---|
| **`c10r3n05`** | 3 | **0** | ✅ PyQUDA/QUDA 全部通过（1/2/4 rank、c64/c128） |
| `c06r2n07` | 1 | **1** | ❌ abort（`libuct_cuda` → DTK `libcuda`） |

同一个作业脚本、同一个 venv、同一批库，只在**调度到的节点**上不同。
所以这不是"UCX 与 DTK 不兼容"这么简单，而是**部分节点的设备/驱动配置不同**。

**重要修正（2026-12-03 02:25）**：上表的"节点相关性"**不成立**。

同一份 `quda-lime-shared.sbatch` 在 23:18–23:25 期间于 `c10r3n05` 上
1/2/4 rank 全部 PASS；到 02:25 重跑（`c10r3n05` 与 `c06r2n07` 都试过）
**3/3 全部 abort**。期间我：
- 回退过 `libqcu.so`（forge 版本，与成功时同一个 md5）→ 仍 abort
- 移走 `pyqcu/cuda/*.so` → 仍 abort
- 恢复原始 `quda-lime-shared.sbatch`（未改动）→ 仍 abort

所以**不是我的代码、脚本或库导致的**，而是**集群侧状态在 3 小时窗口内变了**
（驱动、模块、或同节点其他用户作业的资源竞争）。

**已排除的因素（2026-12-03 03:20 逐项实测）**：

| 因素 | 排除方式 | 结果 |
|---|---|---|
| 我重建的 `libqcu.so` | 回退到 forge 版（同 md5 `30e52638`） | ❌ 仍 abort |
| `pyqcu/cuda/*.so` | 全部移走 | ❌ 仍 abort |
| 我的脚本改动 | 用**完全未改动**的 `quda-lime-shared.sbatch` | ❌ 仍 abort |
| venv 包变更 | `ls -lt site-packages`：成功后才装的只有 pytest 系（01:18） | pytest 与 QUDA 运行时无关 |
| 内存不足 | 提到 `--ntasks=4`（8 核 / 28 GB，与成功作业相同） | ❌ 仍 abort |
| 节点差异 | `--nodelist=c10r3n05`（成功作业所在节点） | ❌ 仍 abort |
| DTK 库被替换 | `libcuda.so.1` / `libgalaxyhip.so.5` / `libhsa-runtime64.so` 的 mtime 都是 2025-10-31 | 未变 |

**结论：原因未找到。** 同一节点、同一内存、同一库 md5、同一脚本，
在 23:18–23:25 通过、在 02:25 之后 abort。已排除上表全部 7 项。

**可能是**（均未验证）：GPU 驱动/KFD 的运行时状态、同节点其他用户的资源竞争、
`libgalaxyhip` 的全局状态、或某个我未意识到的环境变量残留。

**判据纪律**：遇到"昨天能跑今天不能跑"时：
1. 用**完全未改动**的原始脚本复跑（排除自己的改动）
2. 查 `sacct` 的 `AllocTRES`（内存/CPU）是否与成功时一致，不只看 exit code
3. 记录**成功与失败的时间戳**；跨数小时先怀疑外部状态
4. **不要**在排除完自己之后就断言"集群问题"——那只是"未找到原因"的另一种说法

**排查新节点是否可用的最小判据**：

```bash
export UCX_MODULES=-cuda        # 必须，否则下面必然 abort(6) para:124
srun --mpi=pmix --ntasks=1 $PYQUDA_VENV/bin/python -c "
import pyquda_comm.array
from pyquda import init
init([1,1,1,1], backend='torch', backend_target='hip')
print('NODE OK')
"
```

成功即该节点可用。`import pyquda_comm.array` 先行在修复前后都是好习惯，但
**修复后不再是正确性前提**（`UCX_MODULES=-cuda` 已让裸 `import mpi4py` 可用）。


### ⚠️ `--selftest` 有独立的崩溃路径（与 benchmark 不同）

`UCX_MODULES=-cuda` 修好了 `benchmark_quda_lime_mpi.py`（1/2/4 rank 全部 PASS），
但 **`python -m pyqcu --selftest` 仍段错误**，且堆栈**不同**：

| 脚本 | 首个 MPI 导入 | `UCX_MODULES=-cuda` 后 |
|---|---|---|
| `benchmark_quda_lime_mpi.py` | `import pyquda_comm.array`（`:872`） | ✅ PASS |
| `python -m pyqcu --selftest` | 经 `pyqcu.torch` 间接 `import mpi4py` | ❌ 段错误 |

崩溃点对比：

```
benchmark（已修复）: mca_pml_ucx_open → ucp_init_version → uct_md_open
                    → libuct_cuda → cuDeviceGetAttribute(124) → abort

selftest（仍失败）:  ompi_osc_base_find_available
                    → mca_btl_base_select(+0x10b)
                    → mca_bml_r2_component_init
                    → _IO_vfprintf / vasprintf / asprintf  ← 崩溃在这里
```

加 `OMPI_MCA_osc="^ucx"` 后崩溃点从 `pml_ucx` 变成 `mca_btl_base_select`，
说明**没有可用的 BTL**——需要显式给 btl 列表。

### 结论与建议

**DCU 上的自检不要用 `python -m pyqcu --selftest`**，改用：

```bash
# 可用性判据（已验证）
srun --mpi=pmix --ntasks=1 $PYQUDA_VENV/bin/python \
  pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge <lime> --lat 24 24 24 64 --grid 1 1 1 1 \
    --dtype c128 --solver bicgstab --tol 1e-8 --max-iter 2000 \
    --warmups 0 --repeats 1 --seed 2026 --report <out.json>
# 期望 status=PASS、iters=[23]、true_res=6.005e-09
```

`--json` 诊断仍可正常用（不初始化 MPI）。

**若要修 `--selftest`**：需要让它像 benchmark 一样**先 `import pyquda_comm.array`**，
或显式给 `OMPI_MCA_btl=self,vader,tcp` + `OMPI_MCA_osc="^ucx"` 的组合。
这需要改 `pyqcu/__main__.py` 的导入顺序，属产品改动，需单独评估。

## 🔁 换 base 环境 / 换全新 conda env 能绕开 UCX 的 abort 吗？

**不能。** 2026-12-03 实测：base 环境与 `$PYQUDA_VENV` 共用**同一份**
`mpi4py 4.1.2` + `libmpi.so.40.40.8`（OpenMPI 5.0.11）+ `libucp/libuct`（UCX 1.22.0）
—— venv 内**没有**本地 mpi4py，两个解释器加载的是同一个 `.so`。所以：

| 解释器 | `+DTK stub` `pml=ucx` | `+DTK stub` `pml=ob1` |
|---|---|---|
| base python | ❌ `rc=134` abort | ✅ `rc=0` |
| venv python | ❌ `rc=134` abort | ✅ `rc=0` |
| 新 env（openmpi 4.1.6） | ❌ `rc=134` abort | ✅ `rc=0` |
| 新 env（MPICH 5.0.2） | ❌ `rc=134` abort | — |

换 openmpi 4.1.6、换 MPICH 都不解决（UCX 被 `libfabric`/`ucc` 拖进来，
`libuct_cuda.so` 的 `DT_NEEDED` 里有 `libcuda.so.1`）。**正确做法仍是** SKILL.md
「✅ 已修复」节的 `UCX_MODULES` / `OMPI_MCA_pml`，不是换环境。

⚠️ 本组作业另发现：`LD_LIBRARY_PATH` 里含 DTK 桩时，`UCX_MODULES=-cuda`
会因「所有可选模块都不加载」而报
`No components were able to be opened in the pml framework`（`rc=1`）；
此时改用 `UCX_MODULES=cma,ib,rdmacm` 或 `OMPI_MCA_pml=ob1` 兜底（两者实测 `rc=0`）。

完整规格、判定矩阵、两个新 env 的建法与 DTK torch 挂载评估
→ [`references/mpi-environment-swap.md`](references/mpi-environment-swap.md)


## 🔴 后端 `available: false` 的第一个排查项：`libstdc++` 版本

### 症状

```bash
$ python -m pyqcu --json
backends:
  kupl: {"available": false,
         "error": "OSError: /usr/lib64/libstdc++.so.6:
                   version `GLIBCXX_3.4.20' not found
                   (required by .../pyqcu/kupl/libqcu.so)"}
```

`cuda` 同样可能中招。**这不是库坏了，是运行时的 libstdc++ 太旧。**

### 根因

| 位置 | 最高 GLIBCXX |
|---|---|
| `/usr/lib64/libstdc++.so.6`（RHEL 7 系统） | **3.4.19** |
| `$HOME/miniforge3/lib/libstdc++.so.6.0.36` | 远高于 3.4.20 |

`libqcu.so` 用 conda-forge **gcc 16.2.0** 编译，需要 `GLIBCXX_3.4.20+`。
动态链接器默认解析到 `/usr/lib64`，不会自动用 conda 的。

### 解法（已写进 `~/env.sh`）

```bash
export LD_LIBRARY_PATH="$HOME/miniforge3/lib:${LD_LIBRARY_PATH:-}"
```

**验证**：

```bash
LD_LIBRARY_PATH=$HOME/miniforge3/lib:$LD_LIBRARY_PATH python -m pyqcu --json
# → kupl: True, cuda: True
```

### 重要：`--json` 的字段位置

`cuda` 状态在 **`backends.cuda`**，不在顶层：

```python
# 错：d["cuda"]["available"]     → KeyError / None
# 对：d["backends"]["cuda"]["available"]
```

`python -m pyqcu --json` 的顶层只有 `package`/`version`/`path`/`python`/
`platform`/`mpi_size`/`mpi_rank`/`dependencies`/`backends`。


## 🎯 段错误的真正根因：HPC-X 与 conda OpenMPI 的 ABI 混用

**这是本项目在 AC9R 上最深的坑，追了十几轮才定位。**

### 症状（三个看似无关的现象）

1. `python -m pyqcu --selftest` → `rc=139`（SIGSEGV）
2. `laplacian_matvec(backend='cuda')` → SIGSEGV
3. 只要 shell 里先跑过 `srun --mpi=pmix`，之后连 `import mpi4py.MPI` 都段错误

### 完整堆栈（关键三行）

```
Signal: Segmentation fault (11), Address not mapped
[ 1] libc.so.6(_IO_vfprintf)
[ 2] libc.so.6(vasprintf)
[ 3] libc.so.6(asprintf)
[ 4] /opt/hpc/software/mpi/hpcx/v2.11.0/gcc-7.3.1/lib/openmpi/mca_btl_vader.so
[ 5] ~/miniforge3/lib/libopen-pal.so.80(mca_btl_base_select)
[ 6] ~/miniforge3/lib/libmpi.so.40(mca_bml_r2_component_init)
[ 7] ~/miniforge3/lib/libmpi.so.40(ompi_osc_base_find_available)
[ 8] ~/miniforge3/lib/libmpi.so.40(MPI_Init_thread)
```

### 根因

**HPC-X 2.11 的 MCA 组件被 conda OpenMPI 5.0.11 加载了。**

| 来源 | 路径 | ABI |
|---|---|---|
| 系统 HPC-X | `/opt/hpc/software/mpi/hpcx/v2.11.0/gcc-7.3.1/lib/openmpi/mca_btl_vader.so` | **OpenMPI 4.x** |
| conda | `~/miniforge3/lib/libmpi.so.40` | **OpenMPI 5.0.11** |

`srun --mpi=pmix` 把 `/opt/hpc/.../openmpi` 塞进 MCA 组件搜索路径，
OpenMPI 5 加载了 4.x ABI 的 `btl_vader.so`，结构体布局不兼容，
在 `asprintf` 处访问越界。

### 解法（已写进 `~/env.sh`）

```bash
export OMPI_MCA_mca_base_component_path="$HOME/miniforge3/lib/openmpi"
```

**实测结果**：

```
$ python -m pyqcu --json
  kupl: True
  cuda: True

$ python -m pyqcu --selftest --json --lattice 4 4 4 4
  status: PASS
  layers: ['torch', 'kupl', 'cuda']
    torch: PASS
    kupl:  PASS
    cuda:  PASS
```

### 与 `UCX_MODULES=-cuda` 的关系

**两个问题独立，都要解**：

| 问题 | 解法 | 症状 |
|---|---|---|
| UCX 加载 `libuct_cuda` → `cuDeviceGetAttribute(124)` | `UCX_MODULES=-cuda` | `abort(6)` in `uct_md_open` |
| HPC-X MCA 组件 ABI 不兼容 | `OMPI_MCA_mca_base_component_path=...` | `SIGSEGV` in `asprintf` |

先前的 `--selftest` 失败是**第二个**问题；`benchmark_quda_lime_mpi.py` 能跑通
是因为它先 `import pyquda_comm.array`（走 PMIx 而非 MCA 组件路径）。

### 排查清单

遇到 DCU 上的段错误/abort，**按此顺序查**：

1. `python -m pyqcu --json` → `backends.{kupl,cuda}.available`
   （注意字段在 `backends` 下，不在顶层）
2. 若 `available: false` 且报 `GLIBCXX_3.4.20 not found`
   → `LD_LIBRARY_PATH=$HOME/miniforge3/lib:$LD_LIBRARY_PATH`
3. 若 `available: true` 但仍段错误
   → 查堆栈里有没有 `mca_btl_vader.so` / `mca_bml_r2_component_init`
   → 有则设 `OMPI_MCA_mca_base_component_path`
4. 若 abort 且堆栈有 `libuct_cuda` / `cuDeviceGetAttribute`
   → `UCX_MODULES=-cuda`

## 本技能不覆盖

- PyQCU 自身的构建与测试入口规则：见 [`pyqcu-testing`](../pyqcu-testing/SKILL.md) 与根 `AGENTS.md`。
- PyQCU 的 KUPL/CUDA 后端行为：见 [`pyqcu-kupl`](../pyqcu-kupl/SKILL.md)、
  [`pyqcu-cuda`](../pyqcu-cuda/SKILL.md)。
- BSCC（A100）集群：见 [`pyqcu-env-bscc`](../pyqcu-env-bscc/SKILL.md)。

## 维护约定

本机软件栈变化（DTK 版本、QUDA 树、PyQUDA 版本、分区限制）后必须同步
`references/environment-facts.md` 的指纹表与「实测基线」，否则技能会把过期数字当成
当前契约。修改后运行：

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py
bash skills/pyqcu-form/form-audit.sh
git diff --check
```

## QUDA c128（double）multigrid 重建（2026-12-07）

- 现成 QUDA 构建默认只有 single MG；c128 MG 在运行时直接
  `errorQuda("Double precision multigrid has not been enabled")`。
- 启用：`$HOME/quda/include/multigrid.h` 把
  `#define GPU_MULTIGRID_DOUBLE` 移出 `HOST_DEBUG`（原为注释）。
- 仅启用宏会在 **staggered coarse-op** 模板上编译失败
  （`complex<float>`/`<double>` 冲突）。生产只需 Wilson/Clover：
  `build-quda.sh` 的 configure 增加
  `-DQUDA_DIRAC_STAGGERED=OFF -DQUDA_DIRAC_DOMAIN_WALL=OFF`，
  保留 `-DQUDA_PRECISION=14`（double+single+half）与
  `-DQUDA_MULTIGRID=ON`。
- `QUDA_MULTIGRID_NVEC_LIST=6,24,32`：nvec=12 未实例化，会报
  `Coarse Nc = 12 has not been instantiated`。
- **gres 语义**：本集群 `sbatch --gres=dcu:N` 是**每作业总数**，
  不是每节点；N 个 task 需要 N 张卡（sacct 的 `gres/dcu` 字段核对）。
  多节点作业按总数申请（如 16 tasks/4 节点用 `--gres=dcu:16`）。

## 2026-12-14 batch 启动器与 CPU:DCU 切片（实测）

- `mpirun -np N`（conda OpenMPI 5.0.11）在 batch 内报
  `prterun-exec-failed`（连 `--version` 也触发）；用
  `srun --mpi=pmix -n N`，并确保本技能「段错误的真正根因」一节的
  `OMPI_MCA_mca_base_component_path` 生效（`~/env.sh` 已包含）；
  srun --mpi=pmix 的两步作业（75746359）里 python/mpi4py 正常。
- xahdtest 的 CPU:DCU 切片是 **8 核/卡**：4 卡作业需 32 CPU
  （8 task×4 CPU，仍在 `--cpus-per-task≤4` 内）；`--gres=dcu:4`
  但只给 16 CPU 时实际只分 2 卡，作业内 srun 建步失败（75745197）。
  纯 CPU 作业也须 `--gres=dcu:1`（QOS 下限）。
- base 的 PyPI CUDA torch 在计算节点 `cudaGetDeviceCount` 段错误
  （`libcudart.so.12` 经 DTK libcuda shim，作业 75745996 栈）；
  DCU 后端一律用 `~/quda-build/venv-torch/bin/python`；CPU-only
  代码不要探测 `torch.cuda.*`（作业 75745995 即因此崩溃）。
- 证据：75745941（启动器探测）、75746358（CPU）、75746359（DCU），
  记录 `logs/v2026121402.txt`。
