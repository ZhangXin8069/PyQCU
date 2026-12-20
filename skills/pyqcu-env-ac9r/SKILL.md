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
    **CUDA/DCU 后端的编译也在登录节点做**（2026-12-05 实测用 `-j8`；
    **2026-12-16 补注**：个人 cgroup 配额为 2 CPU / 4 GB 时 `-j8` 会 OOM，
    QUDA `-j8` 已被 OOM kill，`-j16` 更不可行；该配额下用 `-j2` /
    `PYQCU_BUILD_JOBS=2`、`QUDA_BUILD_JOBS=2`，需更高并行度先放开配额）：

    ```bash
    cd /work/home/ac9rhm6bgh/PyQCU
    source ./env.sh
    PYQCU_BUILD_JOBS=8 bash ./build-nv.sh        # 全量 37 个 .cu，约 12-17 min
    # cgroup 2 CPU/4 GB 时改为: PYQCU_BUILD_JOBS=2 bash ./build-nv.sh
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
    `OPAL_PREFIX OMPI_HOME MPI_HOME OMPI_MCA_pml OMPI_MCA_btl`，**并显式
    导出 `OMPI_MCA_pml=ob1`、`OMPI_MCA_btl=self,sm,tcp`**（2026-12-15
    新增；证据 `logs/v202612151817.txt`）。**不得退回仅 unset 的裸默认**：
    裸默认 PML/BTL 下 4-rank CUDA MG L32 在 FGMRES 第 1 步即停转
    （1 iter / final res 0 / full relative inf / |Dx-b|=-nan），同一基线库
    在旧 HPC-X 环境或 unset 后显式 `pml=ob1 + btl=self,sm,tcp` 下 PASS
    （127–129 it、真残差 5.4–6.1e-10；单节点 L32 作业 75858059，
    2 节点 Allreduce 探针 75858060）。**作业模板仍要在两个 env.sh 之后
    自检一次**：

    ```bash
    source ~/env.sh; source /work/home/ac9rhm6bgh/PyQCU/env.sh
    [ -z "${OPAL_PREFIX:-}" ] || { echo "MPI env not normalized"; exit 2; }
    [ "${OMPI_MCA_pml:-}" = ob1 ] || { echo "PML not normalized"; exit 2; }
    ```

    **跨节点 KUPL 性能口径（2026-12-15 复核，证据
    `logs/v202612151842.txt`）**：默认 `pml=ob1` 下 L24 2 节点 KUPL
    生产行仍 PASS（真残差 3.970e-10、49 it）但 solve 25.206 s，比旧
    归一化默认（自动选中 `pml=cm`，23.095 s）慢 ~8–9%；在 `source
    env.sh` 后按作业覆盖 `OMPI_MCA_pml=cm` 可恢复 23.106 s PASS
    （同节点 `btl=self,sm,tcp`；`btl=^uct` 23.239 s 亦 PASS）。**CUDA
    MG 不可用 cm**：其 4-rank L32 FGMRES 需 `pml=ob1`（默认/vader BTL
    均 PASS 127–128 it、8.88–8.93 s）。因此：CUDA 作业保持默认 ob1；
    追求跨节点 KUPL 原性能的作业在 source 后显式覆盖 `pml=cm`。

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

## 2026-12-21 参考 runs 真实 MG 配置（v3 mg_best 对齐与诚实边界）

- `refer/huzc/runs` 与 `refer/sush/runs` 的 QCU/QUDA 参考实例统一真实
  Legacy-MG（不用 `--multigrid none`）与 4 时间片（术语：huzc 每片 12 点源 =
  4 spin×3 color，4 片 48 src；sush 每片 4 spin 场×3 color=12 分量，4 片 16
  场/48 分量）：
  - 资源档：L24 1 node×2 tasks×2 DCU grid `1 1 1 2`；L32 1 node×4 tasks×4 DCU
    grid `1 1 1 4`；L48 2 nodes×4 tasks×4 DCU/node（8 DCU，`cpus-per-task=4`）
    grid `2 1 1 4`（只允许 1–2 个分布式轴；3 轴/纯 t 跨节点曾异常）。
    t-list L24/L32 `0 16 32 48`，L48 `0 24 48 72`。
  - QCU mg_best：`solver="multigrid", levels=2, dof=(12,20), mg_grid=(4,4,4,4),
    nv_iters=3, nv_tol=1e-2, restart=5, coarse_max_iter=8,
    coarse_tol_factor=1e9`；`m.tune_solver` 实测 11 候选（fgmres-mu20/35/24/16/
    10/8/6/mu6-pre4/mu8-pre4/mu0/bicgstab，rank0 写 TuneCache JSON+CSV，MPI MAX
    统一排名）。**必须**同时设（L24/L32）`PYQCU_MG_COARSE_C64=1
    PYQCU_MG_FINE64=1`；（L48 16 GB DCU 边界）`COARSE_C64=1 FINE64=0` +
    `--cpu-gauge`。in-run 无 MG cache；solver target 5e-9 / gate 1e-8。
  - QUDA 满血 tuned MG：`QUDA_ENABLE_TUNING=1` + `pyquda.init(enable_tuning=True)`
    + `--enable-tuning --resource-path $OUT_ROOT/quda_tunecache`；显式
    `--mg-block 2 2 2 2 --nvec 6 --nu-pre 0 --nu-post 8`（回读验证），
    `--solve-tol 5e-9` / 验收 `--tol 1e-8`；`quda_tuning_warmup` 分开计时。
    旧两段固定块会让 PyQUDA 追加第三层并触发 aggregate size 错误。
- 原生 `pyqcu.mrhs` MG 构建器：CUDA 多 rank 用分布式 overlap-patch setup
  （`_distributed_legacy.py`：lonv patch 交换/正交化、周期 gauge patch、局部
  tagged 33-stencil、coarse slab 切分；释放 patch/输入缓冲适配 16 GB DCU）。
  旧“全局 tagged 构建”说法已过时。
- **证据与诚实边界**：per-source `last_report` 已补 `iterations`/
  `relative_residual`（优先 native log full residual gate，
  `residual_source=native_full_residual_gate`；缺失才回退独立
  `applyCloverDiracQcu`，`residual_source=independent_applyCloverDiracQcu`）/
  `native_full_relative_residual`/gate 事件，MPI bcast 一致；
  `tune_solver` 候选缺证据 fail-closed。原生 ABI `applyCloverMultigridQcu`
  单 RHS；`mrhs_batch>1` 组内持久 `QcuSession`，CUDA 还初始化一次持久原生
  `LatticeCloverMultigrid` 并逐源调用 `applyCloverMultigridGroupSolveQcu`
  复用层级/fine64/workspace（48 src batch=12 4 组 vs batch=1 48 独立事务；
  融合前每次单 RHS、无融合多右端内核，`native_multi_rhs_kernel=False`）；
  历史 shared-setup 2× 数据只是 vs 每源重建 setup 的摊销，不得写成批量内核
  加速。微格验证 76247971 PASS；2026-12-21 L24 2-DCU 4 时间片 QCU 实测
  （76252789 batch=12 solve 合计 140.478 s；76253022 batch=1 solve 合计
  150.289 s；输出 `rel_l2=2.96e-9`）确认**融合前**分组仅省对象/session
  生命周期开销 ~6.5%；所有旧 mrhs 加速结论撤回。2026-12-21 05:xx 起 CUDA
  c128 两层混合层级已接入真实融合入口 `applyCloverMultigridMultiRhsQcu`
  （见下方新条目），旧单 RHS 组路径仅作为不支持配置/KUPL 的回退。
- **2026-12-21 mixed fine64 跨 stream 竞态与 L32 验证**：`fine64_pre_smooth`/
  `fine64_post_smooth` 与 `fine64_mr_inplace` 跨 `set_ptr->stream` /
  `fine64_set->stream` 无同步（另有自拷贝），导致 L32 作业 76254197 的
  tsrc16/32/48 出现 `iters=1`、`Final res 0`、`full relative inf`、NaN
  （数据作废）。修复后库 sha256
  `960a39fa7c497978aacc8a4ff8a7804cf8e00efbe2e54fa85e5da51268965050`；
  验证作业 76255954（4 DCU，grid 1114，t-list 0/16，cache
  `fgmres-mu8-pre4`，1 node/4 tasks/4 CPU，Elapsed 00:06:17）：mrhs_init
  183.085 s，solve 61.299/60.834 s，iters 39–44/39–42，residual
  3.61e-9–5.52e-9 / 4.13e-9–5.36e-9，RC=0。L32 完整 4 时间片/L48 尚未跑。
- **融合多右端内核实现（2026-12-21）**：融合入口实现/验证：CUDA-only `applyCloverMultigridMultiRhsQcu`（`mrhs_multigrid.cu` + `lattice_clover_mrhs_kernels.h`/`lattice_clover_mrhs_kernels_ext.h`，库 sha256 `b24c302443e8ca8fd035db78576f43585bd85776a13ad8c67e34172386aa477b`）。`pyqcu.mrhs` 在 CUDA c128、levels=2、`PYQCU_MG_COARSE_C64=1`、`mrhs_batch>1` 时路由到该入口（默认 `PYQCU_MRHS_TILE=4`，可用 `PYQCU_MRHS_FUSED=0` 关闭）；内核按 tile 内全部 RHS 融合 Wilson hopping（单 rank 全核 + 多 rank inside batch 核/逐 RHS halo 收发）、Clover apply/subtract、fine64/typed MR 平滑、restrict/prolong、FGMRES Arnoldi/向量/点积（每个 Gram/点积一次跨 tile MPI_Allreduce）。小格 2-rank 正确性作业 76257421（grid 1112，lat 8x8x8x32，batch=4，coarse-c64+fine64）：`native_multi_rhs_kernel=True`、`batch_kernel_granularity="fused_multi_rhs_kernel"`、iters=3、full residual 2.51–2.71e-10（基线 2.64–3.11e-10）、解 rel_l2 9.8e-11–1.8e-10 PASS，墙钟 0.398 vs 0.826 s（仅小格 smoke，不作大格/生产加速结论）。**诚实边界**：粗层 BiCGStab 的向量更新与点积/归约已按 tile 批量融合，逐列粗 dslash/halo 仍走既有已验证路径（breakdown/非 8 迭代配置回退逐 RHS `mixed_solve_typed`），报告记 `native_multi_rhs_scope="fine_wilson_clover_fine64_mr_fgmres_vector_ops_fused;coarse_bicgstab_vector_dots_batched_dslash_halo_per_column"`；不支持配置/KUPL 仍走单 RHS 持久组路径且 `native_multi_rhs_kernel=False`。单 rank 作业 76257442 在进入求解前因既有 `_mrhs` coarse-c64 资产构建器要求 MPI size>1 而失败（非融合内核失败），单 rank 融合路径尚未由该 smoke 覆盖。
- **L24 融合生产对照（2026-12-21 v9，作业 76258312）**： **L24 2-DCU 融合实测（2026-12-21，作业 76258312，1 node/2 tasks/2 CPU/2 DCU，grid 1112，mg 4444，c128+coarse-c64+fine64，in-run 无 MG cache，4 时间片 48 src，tune cache `fgmres-mu8`）：** main `pyqcu.mrhs` fused batch=12 solve slices **32.708 / 34.152 / 32.993 / 33.295 s**，合计 **133.148 s**（36–42 it，native full residual 3.60e-9–5.57e-9，均 <=1e-8）；同配置融合前分组基线作业 76252789 solve 合计 140.478 s （34.236/35.655/35.573/35.013 s），本融合实测 solve 时间少 7.330 s（约 **5.2%**，133.148/140.478 = 1.055×）；作业 COMPLETED Elapsed 00:04:12，输出目录 `data/refer_runs/huzc/L24/qcu_fused_b12_v9`，日志 `refer/huzc/runs/huzc_L24_qcu_2dcu_fused_b12_v9.log` 记录 `native_multi_rhs_kernel=True`、`batch_kernel_granularity=fused_multi_rhs_kernel`、`native_rhs_tile=4`。中间优化前融合作业 76258177 （v8）solve 合计 148.598 s，已由 v9 的批量粗层/设备端 MR/紧凑 halo/restrict-prolong 优化取代；融合前旧 batch=1 基线 76253022 solve 合计 150.289 s，同库 batch=1 对照作业 76258404 的 solve 四片 36.520/37.596/37.135/36.053 s（合计 147.304 s，single_source_fallback/native_multi_rhs_kernel=False，Elapsed 4:31）；fused batch=12 vs batch=1 solve 加速 147.304/133.148=1.106×（+10.6%），整段 driver 255.504→241.639 s 约 1.057×（init 95 s 未摊销）。
- **构建环境记录**：04:38 独立增量 CMake 目录配置失败于 FindMPI
  (`MPI::MPI_C includes non-existent path "/include"`)，未编译对象；后续复用
  仓库可用构建链（`build-nv.sh` 的正确 env/cmake）或修正 MPI 路径。
- **4 时间片参考脚本显存生命周期（2026-12-21 纠正）**：不要在每片新建
  12-source `fields_in/out` 并保留 dummy/tune/上一片 fields 与 `local_prop`；
  PyTorch caching allocator 保留块不能被 C++ `cudaMallocAsync` 复用，会在
  tsrc=1 的 FGMRES V/Z 分配处报 CUDA OOM。QCU 参考脚本复用一份 fields，
  tune 复用同一字段，每片 `del local_prop` + `torch.cuda.empty_cache()`；
  QUDA 脚本每片 `del prop, local_prop` + `torch.cuda.empty_cache()`，且
  huzc QUDA 的 spin-basis 变换必须按 site chunk=8192 原地分块（整块 1 GiB
  级 einsum 在 2-DCU local 24^3×32 上每 rank 约 5 GB host 临时量，作业
  76253445 被 Slurm `OUT_OF_MEMORY` kill；分块后与整块公式 maxdiff=0.0）；
  日志 `PYQCU_REF_MEM` 证明 free 稳定。该 OOM 不是 `applyCloverDiracQcu`
  泄漏（轻量 init 不分配 solver workspace，不能补 `_op.end()`）。旧
  2026-12-20 未 mixed/未 tuned 8-DCU 数据作废不作结论。

## ⚠ 2026-12-17 严重实测错误（必须读，勿再犯）

AC9R 6 格矩阵（`logs/v202612170320.txt`，工作簿旧 MG/QUDA 行）曾把
**small-E 固定 MG 配置**（`mg_fgmres_mr_p2m12_E{1,2}_cmi1_grid4444`）当成
MG 最佳配置用于 stout cell，并用 **`QUDA_ENABLE_TUNING=0`（tune-off）** 的
QUDA 结果冒充“满血 QUDA”；结果在 stout 近奇异格上小 E MG 迭代到 600–1000
并 FAIL，QUDA 也没做 tune，不能代表最佳配置。该批 MG/QUDA 行只保留为
“其他配置（小 E 固定、QUDA tune-off）”，不得用于“最佳配置/满血 tuned QUDA”
结论。

**对齐 stab74-Kunshan 的强制协议**：
1. `cuda-qcu` best MG 必须用 **`mg_best`**：`E20`（`--dof 12 20`）、
   `--mg-grid 4 4 4 4`、`--nv-iters 3`、FGMRES+MR、`--mu-pre 0 --mu-post 20`、
   `--coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5`、in-run，并开启
   `--tune-solver --tune-budget 600 --tune-repeat 1` 逐格 tune（保留
   `report["tuning"]["samples"]` 全部候选）；c128 另设
   `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`。**small-E 是假 MG，已从
   runner/矩阵/汇总/工作簿/文档彻底剔除，不得再测量或展示（2026-12-17 PM
   第二次严重错误纠正）**。
2. **QUDA 必须满血 + 经 QUDA tune**：`QUDA_PATH=$HOME/quda-build/quda-install-full`，
   `QUDA_ENABLE_TUNING=1`，benchmark 必须传 `--quda-tuning`（会设置
   `pyquda.init(enable_tuning=True)` 并在首轮 warmup 完成/加载 QUDA autotune），
   `--warmups >= 1`；steady 样本必须是 tune 后的；保留每次的 `tunecache.tsv`
   与日志中的 `Cache file not found...Saving N sets` / `Loaded N sets of cached
   parameters` 作为证据，报告必须有 `tuning.enabled=true`、
   `parameter_contract.tuning_enabled=true`、`environment_tuning_enabled=true`。
   **不得**把 `QUDA_ENABLE_TUNING=0` 的旧数据写成“满血/tuned QUDA”。
3. 其他配置（qcu c64 / c128 full / c128 mixed standalone、QUDA full c128、
   QUDA tuned 五档）全部记录到同一 aligned 工作簿/日志，不得只报告最佳一条。
   完整事件、协议、作业与数据见 `logs/v202612170615.txt`。

## ⚠ 2026-12-17 PM 第二次严重实测错误（必须读，勿再犯）

上一轮 aligned 数据另有四项严重错误：
1. **`--max-iter 1000` 太低**，许多行在 1000 上限/边界未收敛；旧 c64/c128
   还在 1e-6/1e-8 边界停止导致独立真残差略超门。纠正：`max_iter=5000`；
   solver target c64 `5e-7`、c128 `5e-9`，严格 gate 保持 c64 `1e-6`、c128
   `1e-8`（QCU `--atol` vs `--acceptance-atol`；QUDA `--solve-tol` vs `--tol`）。
2. **qcu-mg 展示只给 `best` arm 名，未给具体配置**。纠正：每 cell/每行必须
   展开 `outer/smoother/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/coarse_max_iter/
   coarse_tol_factor/restart/build_batch_size/coarse_c64/fine64/tune winner/
   tune candidates/config_description`，并写入 `02/03` 表和文档。
3. **`qcu_mg_smallE_*` 是假 MG**，没有测量/展示意义；已从 runner、矩阵、汇总、
   工作簿、文档中完全删除，不得再作为 MG 或其他配置出现。
4. **汇总缺独立真最终残差与真最终迭代次数**，且共享 native log 造成迭代聚合
   污染。纠正：每行/汇总导出 `true_final_residual`、`final_iterations`（并附
   `iterations_median`/`iterations_per_solve`/`iterations_source`）；runner
   为每个 arm 设置独立 `QCU_LOG_DIR`。
新主数据为 13 cell ×10 arms=130 行（旧 156 行/含 smallE、1000-it 的
`02f6a27b` 数据仅历史保留；2026-12-17 晚 v3 修复后全部 qcu MG 重测）；strict PASS：
c64 qcu mg_best **11/13**、QUDA tuned MG **12/13**；c128 两边 **13/13**；v3
matched 中 mg_best 快于 QUDA MG c64 **4/11**、c128 **6/13**，全有效臂 qcu 更快
c64 **5/13**、c128 **6/13**；仅 8 行 c64 stout 非 strict PASS（如实保留），65/65
QUDA 臂 tuning 证据保留；证据为 `logs/v202612172050.txt` 与 aligned 工作簿 v3（`logs/v202612170959.txt` 为 v2 历史）。
**⚠ 2026-12-17 晚第三次严重错误（必须读）**：v2 `qcu_mg_best_*` **in-run** 行被静默别名 bug 污染——null builder 只构建 A_ee^{-1} 与 A_oo，`clover_odd_inv=clover_even_inv`，而 `92b889cb` 后默认 symmetric BiCGStab 把它当 A_oo^{-1}；粗空间垃圾→FGMRES-GATE 关闭预条件（window factor ~0.90），mu10 1934 it/9.34 s，tuner 被迫选 mu35 4.28 s；同一当前库显式历史 cache 仅 **51 it/1.943 s**。v2 MG 数据作废；修复=`multigrid.cu` null builder 强制 `SYMMETRIC=0/EVEN=0` + `lattice_clover_bistabcg.h` alias fail-closed；v3 用重编库（sha `3424ac3a…`）重测，发布前必须 `preconditioner_gate_events==0/gate_disabled==False` + 显式 cache A/B；详见 `logs/v202612172050.txt`。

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

# full-build QUDA（2026-12-16 构建，独立前缀；默认 env.sh 仍用 ~/quda-build/quda-install；
# 历史对照为 QUDA_ENABLE_TUNING=0 tune-off，对齐 tuned 对照需 --quda-tuning/1）：
#   QUDA_PATH=$HOME/quda-build/quda-install-full
#   LD_LIBRARY_PATH=$QUDA_PATH/lib:$LD_LIBRARY_PATH
#   PYTHONPATH=$HOME/quda-build/pyquda-full-site:/work/home/ac9rhm6bgh/PyQCU:$PYTHONPATH
# 详见 references/quda-build.md §13 与 logs/v202612160545.txt。
# 历史 full-build/tune-off QUDA 同实例对照（旧 MG 小 E 是假 MG，已剔除；不是 aligned best）：
# docs/kunshan_pyquda_pyqucu_benchmark.md §6.8–§6.10 旧表、logs/v202612170154.txt；
# 对齐最佳配置 + 满血 tuned QUDA 主数据（2026-12-17 晚第三次纠正 v3）：
# docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx 与纠正日志；
# 旧 logs/v202612170615.txt 为 max-iter1000/smallE 历史数据，不再作主数据。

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
- QUDA 从源码构建（CPM、amd_comgr、clang、C++20 头、链接器；含 2026-12-16 满血独立前缀配置与实测） → [`references/quda-build.md`](references/quda-build.md)（§13 满血构建）
- 满血 QUDA tuned 同实例对照实测（AC9R aligned best 配置；`--quda-tuning`/`QUDA_ENABLE_TUNING=1`）：`docs/kunshan_pyquda_pyqucu_benchmark.md` §6.9/§6.10 + `logs/v202612170615.txt`（旧 `logs/v202612170154.txt`/`logs/v202612170320.txt` 的 MG/QUDA 行见上方严重错误警示；2026-12-17 晚第三次纠正/v3 见 `logs/v202612172050.txt`）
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


## 2026-12-16 显存池/负结果（AC9R）

- 未启用显式 `cudaMemPool`：standalone workspace 缓存使 steady 无分配（≈0）；
  Legacy-MG 每 solve init/end 约 1.5–4.1 ms（solve 的 0.6–4.1%），池化收益
  上限 ~4%；探针（作业 75940287）实测默认池 7×21 MiB alloc/free 0.382 ms，
  ReleaseThreshold=8 GiB 后 0.058 ms/cycle，仅省 0.32 ms（<0.5%）。
- gfx906 多 rank dslash 内核已约 159 VGPR；融合 Clover epilogue 会让 12 分量
  局部旋量数组溢出到 208 B private stack 并慢 45–94%，不要在该路径内联 Clover。
  详见 `logs/v202612162330.txt`。

## 详细历史记录（拆分）

长篇逐项历史与验证记录见 [`references/history-sections-2026.md`](references/history-sections-2026.md)。
