# BSCC 环境事实表（2026-12-01 实测）

本文件只记录**可核对的事实**：硬件、模块、分区限制、路径、版本与指纹。任何一项变化都
必须重新核对，不得沿用旧值当作当前契约。

## 1. 节点与硬件

| 项 | 值 | 证据 |
|---|---|---|
| 登录节点 | `paraai-n32-h-01-ccs-master-2` | `hostname` |
| 架构 | `aarch64`（鲲鹏 920 系），48 核 | `nproc` = 48，`uname -m` |
| 登录节点内存 | 382 GiB 总量，实测可用约 170 GiB | `free -g` |
| GPU 节点 | `paraai-n32-h-01-agent-<N>`，每节点 4 卡 | `scontrol show node` |
| GPU 型号 | **NVIDIA A100-PCIE-40GB**，compute_cap **8.0**，40960 MiB | `nvidia-smi`（作业内） |
| 驱动 | `535.104.12`（作业内 `NVML-Reported driver major version = 535`） | 作业 `1736944` |
| 存储 | `100.125.40.2:/paraai_n32_h_01`，800 T（87% 已用） | `df -h /home/bingxing2` |
| 登录节点 CUDA | **无** `libcuda.so.1`、无 `nvidia-smi` | `import pyquda` 失败于 `libcuda.so.1` |

登录节点与计算节点是两套能力：登录节点能做导入检查、静态分析、文件操作；**任何
`pyquda.init`、`loadGauge`、`invert` 都必须在计算节点执行**。

## 2. 模块与工具链

`source ~/env.sh`（软链到 `configure/lib/bscc-v20261015/env.sh`）先做 `module purge`，
再加载：

```text
compilers/gcc/11.3.0        compilers/cuda/12.4
cudnn/8.9.5.29_cuda12.x     nccl/2.26.5-1_cuda12.4
curl/8.7.1                  openssl/3.3.0
git/2.45.1                  git-lfs/3.5.1
mpi/openmpi4.1.5-gcc11.3.0-cuda12.4
```

| 变量/工具 | 实测值 |
|---|---|
| `CUDA_HOME` | `/home/bingxing2/apps/compilers/cuda/cuda-12.4` |
| `mpirun` | `/home/bingxing2/apps/mpi/4.1.5-gcc11.3.0-cuda12.4/bin/mpirun`（OpenMPI 4.1.5，CUDA-aware） |
| `HDF5_DIR` | `~/lib/hdfsrc`（并行 HDF5，`HDF5_MPI=ON`） |
| `PATH` 追加 | `~/lib/htop`、`~/lib/hdfsrc/bin` |

Conda 由 `/home/bingxing2/apps/anaconda/2021.11` 提供，`env.sh` 末尾自动
`conda activate qcu`。本机有两个环境：`qcu`（默认，PyQUDA 装在这里）与
`pyqcu-verify`（pip 安装验证专用，其中 `pyquda/` 只有 `src/pointer.o` 构建残留、
**没有 `__init__.py`**，不能当运行环境）。

## 3. Python 包（`qcu` 环境，Python 3.11.10）

| 包 | 版本 |
|---|---|
| torch | `2.7.0+cu124`（CUDA 12.4） |
| cupy-cuda12x | `14.2.0` |
| numpy | `2.4.6` |
| h5py | `3.16.0`（HDF5 `1.14.2`） |
| mpi4py | `4.1.2` |
| Cython | `3.3.0` |
| pytest | `9.2.0` |
| **PyQUDA** | **`0.10.54`**（源码安装，见 `pyquda-install.md`） |
| **PyQUDA-Utils** | **`0.10.54.post0`**（提供 `core` 层） |

## 4. QUDA 树

| 项 | 值 |
|---|---|
| 仓库入口 | `~/PyQCU/data/quda-a100-install` → `/home/bingxing2/home/scx8080/data/pyqcu-data-v20261029/quda-a100-install` |
| 版本串 | `QUDA 1.1.0 (git 1.1.0-e75ee8835-sm_80)` |
| `lib/libquda.so` | 94,867,000 B，sha256 `8b86385f5b3d11224a428a1f403a78bcd896333204aff206879ed934d28f9663` |
| 构建缓存（provenance） | `/home/bingxing2/home/scx8080/data/pyqcu-data-v20261029/quda-a100-build/CMakeCache.txt` |
| `QUDA_GPU_ARCH` | `sm_80` |
| `QUDA_PRECISION` | **`12`** = single(4) + double(8)，**无 half** |
| `QUDA_RECONSTRUCT` | `7` |
| `QUDA_INTERFACE_QDP` | `ON` |
| `QUDA_MPI` | `ON` |
| `QUDA_MULTIGRID` | `ON` |
| `QUDA_BUILD_SHAREDLIB` | `ON` |
| `QUDA_BUILD_NATIVE_LAPACK` | `ON` |
| `CMAKE_CUDA_COMPILER` | `/home/bingxing2/apps/compilers/cuda/cuda-12.4/bin/nvcc` |

另一棵 `data/quda-qio-install` 同样指向 `pyqcu-data-v20261029`，`QUDA_PRECISION` 也是
`12`，但 **`lib/` 下没有 `libquda.so`**（只有 `cmake/`），不能作为 `QUDA_PATH`。

`~/lib/quda-develop/build` 是第三棵：`QUDA_PRECISION=14`（含 half），但属 QUDA develop
分支，头文件与 PyQUDA 0.10.54 的 `.pxd` 不兼容（见 `pyquda-install.md` §4）。

## 5. 调度器与分区

| 分区 | 节点数 | QoS | 说明 |
|---|---|---|---|
| `gpu` | 184 | `gpu`（默认） | A100 整卡，**唯一可用于本账号 GPU 作业的分区** |
| `gpu_mem` | 8 | `gpu` | 大内存 GPU 节点 |
| `gpu_mig` | 2 | `qinghua_mig` | **本账号无权**：提交报 `Job's_QOS_not_permitted_to_use_this_partition` |

`gpu` 分区关键参数：

- `AllowQos=ALL`，`QoS=gpu`，`Default=YES`，`MaxTime=UNLIMITED`；
- `JobDefaults=DefCpuPerGPU=32` —— 只写 `--gpus=1` 而不写 `--cpus-per-task` 时，
  调度器按 32 CPU/GPU 分配（`TRES=cpu=32,mem=...,gres/gpu=1`）；
- `OverSubscribe=NO`。

账号关联：`Account=scx8080`，`QOS=gpugpu,normal`。

排队实测：2026-12-01 15:00–16:25 期间，即使 `sinfo` 报告 1–6 张"可用"GPU，
1 卡作业仍可能 `PENDING Reason=Priority` 数十分钟；16:14 提交的作业在 16:14:52 获得
分配。**不要用 `sinfo` 的可用卡数推断立刻能跑**，按分钟级轮询即可。

`sinfo` 是集群自带的包装脚本（`/usr/bin/sinfo` 是 bash，读取
`/usr/local/bin/slurm/sinfo` 后渲染），其输出只有"公共partition/可用GPU数量/按GPU规模
可运行作业数"几行，**不是原生 Slurm 字段**。要真实节点状态用：

```bash
/usr/local/bin/slurm/sinfo -p gpu -o "%N %t %G %C %E"
```

## 6. 关键路径

| 用途 | 路径 |
|---|---|
| 仓库 | `~/PyQCU` |
| 家目录环境入口 | `~/env.sh` → `~/configure/lib/bscc-v20261015/env.sh` |
| 仓库环境 | `~/PyQCU/env.sh`（导出 `PYQCU_ROOT`、`PYQCU_CUDA_LIB`、`PYQCU_KUPL_LIB` 等） |
| QUDA 树 | `~/PyQCU/data/quda-a100-install` |
| LIME 组态 | `~/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`（509,748,592 B） |
|  | `~/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime`（1,208,077,112 B） |
|  | `~/data/beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime`（6,115,435,952 B） |
|  | `~/data/weak_field.lime`（296,944 B，弱场快速验证） |
| 旧 PyQuda 源码（0.3.2，**勿入 PYTHONPATH**） | `~/lib/PyQuda-master` |
| 旧 QUDA develop 构建（14 位精度） | `~/lib/quda-develop/build` |
| 作业产物目录 | `~/PyQCU/data/pyquda-verify/`（`data/` 只跟踪 `.gitignore`/`AGENTS.md`/`README.md`） |

`data/**` 的跟踪白名单是 `*` + 三条 `!`，所以作业产物落在 `data/` 下不会进 Git，
但也**不会被备份**；需要长期保留的结果要显式归档到 `logs/**` 或 `docs/**`。

## 7. 原生库落位现状（2026-12-01）

| 库 | 路径 | 状态 |
|---|---|---|
| CUDA QCU | `cpp/cuda/qcu/libqcu.so` | 27,915,624 B，2026-11-12 构建 |
| CUDA QCU 副本 | `pyqcu/cuda/libqcu.so` | 同上，原地构建时复制 |
| Cython 桥 | `pyqcu/cuda/qcu.cpython-311-aarch64-linux-gnu.so` | 464,936 B，可导入，`applyCloverBistabCgQcu` 存在 |
| KUPL | `cpp/kupl/qcu/libqcu.so` → `build/libqcu.so` | 软链存在；`build/CMakeCache.txt` 被一次 pip 隔离构建写成指向已删除的临时树（见 `docs/kupl_only_deployment.md` §8.1），需换新 `PYQCU_KUPL_BUILD_DIR` 重建 |

## 8. 维护检查清单

改过环境后逐条核对：

```bash
python -c "import pyquda,sys;print(pyquda.__version__, pyquda.__file__)"   # 0.10.54 + site-packages
echo "$QUDA_PATH"; test -f "$QUDA_PATH/lib/libquda.so" && echo QUDA-OK
case "$PYTHONPATH" in *PyQuda-master*) echo "BAD: 0.3.2 会遮蔽 wheel";; *) echo PYTHONPATH-OK;; esac
sha256sum "$QUDA_PATH/lib/libquda.so"    # 期望 8b86385f...
```

任一项不符就在本文件记录新值，并同步 `SKILL.md` 的「实测基线」。
