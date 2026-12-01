# AC9R 环境事实表（2026-12-01 实测）

本文件只记录**可核对的事实**：硬件、模块、分区限制、路径、版本与指纹。任何一项变化都
必须重新核对，不得沿用旧值当作当前契约。

## 1. 节点与硬件

| 项 | 值 | 证据 |
|---|---|---|
| 登录节点 | `login09`（`hostname`） | `hostname` |
| 架构 | `x86_64` | `uname -m` |
| 计算分区 | **`xahdtest`（全集群唯一）** | `sinfo -o "%P"` |
| 节点数 / 总核数 | 21 台 / 672 核；每节点 32 核 | `scontrol show partition xahdtest` |
| DCU | **Hygon Z100SM**，`gfx906`，每节点 4 块 | `rocm-smi --showproductname`（计算节点内） |
| 登录节点 DCU | **无**：`rocm-smi` 报 `No DRM devices available`，`/dev/kfd` 不存在 | 实测 |
| 登录节点负载 | 实测 231 用户、`load average 37.43` | `uptime` |
| 内存策略 | `DefMemPerCPU=3500`（MB/核） | `scontrol show partition` |
| 存储 | `/work` 43 P（65% 已用）；`/public` 554 T | `df -h` |

登录节点与计算节点是两套能力：登录节点可做导入检查、静态分析、文件操作、纯 CPU 编译；
**任何 `pyquda.init`、`loadGauge`、`invert` 都必须在计算节点执行**。

## 2. 模块与工具链

### 2.1 默认模块来自 `/etc/profile.d/rocm-gcc-mpi-default.sh`

该文件在每次登录 shell 启动时执行（非 root 分支）：

```bash
module use /public/software/modules/apps
module use /public/software/modules/base
module unuse /opt/hpc/software/modules
module load compiler/dtk/22.04.2
module load compiler/devtoolset/7.3.1
module load mpi/hpcx/gcc-7.3.1
```

实测登录后 `LOADEDMODULES` 为 `git/2.30.2-gcc-7.3.1:compiler/dtk/24.04.3`
（`env.sh` 之前的历史版本覆盖成了 24.04.3）。

### 2.2 切换 DTK 版本的正确做法（重要）

三个坑叠加，导致"直接 `module load` 别的版本"一定会失败：

1. **各 dtk 模块文件互相 `conflict`**：
   `compiler/dtk/25.04.2` 声明 `conflict compiler/dtk/24.04.3`，反之亦然。
2. **本机 Modules 实现的 `purge` / `unload` 不可靠**：
   实测 `module purge` 后 `LOADEDMODULES` 仍残留 `compiler/dtk/24.04.3`，
   `module unload compiler/dtk/24.04.3` 后 `DTKROOT` 也不变。
3. **`module` 是 bash 函数**（`BASH_FUNC_module()` 调 `/usr/bin/modulecmd bash`），
   一旦接管道（`module load ... | tee`）就在子 shell 执行，环境变更全部丢失。

唯一可靠做法：

```bash
unset LOADEDMODULES _LMFILES_
module load compiler/dtk/25.04.2
```

且 `module use` 不要无条件执行——`/public/software/modules/base` 已在默认 `MODULEPATH`
里，重复 `use` 会让后续 `load` 静默失效。用条件判断：

```bash
case ":${MODULEPATH:-}:" in
    *:/public/software/modules/base:*) ;;
    *) module use /public/software/modules/base ;;
esac
```

### 2.3 可用 DTK 版本与其 clang

`module avail` 实测列出 `21.04 / 22.04.2 / 22.10 / 22.10.1 / 23.04 / 23.04.1 / 23.10 /
24.04 / 24.04.1 / 24.04.2 / 24.04.3 / 25.04 / 25.04.1 / 25.04.2 / 26.04`。

| DTK | clang | 备注 |
|---|---|---|
| 24.04.3 | **15.0.0** | 编译 QUDA 的 C++20 代码时在 `clang::Sema::InstantiateFunctionDefinition` **段错误**（可复现）；且只有 `libhipblas.so.0` |
| 25.04 | 15.0.0 | — |
| **25.04.2** | **17.0.0** | **本技能选定**：可正常编译，且同时提供 `.so.0` 与 `.so.2` |
| 26.04 | 17.0.0 | — |

`25.04.2` 关键值（实测）：

| 项 | 值 |
|---|---|
| `DTKROOT` | `/public/software/compiler/dtk-25.04.2` |
| `hipconfig --version` | `5.7.24405` |
| `AMDGPU_TARGETS`（模块文件设定） | `gfx906;gfx926;gfx928` |
| `amd_comgr` cmake 配置 | `$DTKROOT/lib64/cmake/amd_comgr/` |
| clang 运行时库 | `$DTKROOT/dcc/lib/clang/17.0.0/lib/linux/libclang_rt.builtins-x86_64.a` |
| `libomp.so` | `$DTKROOT/dcc/lib/libomp.so` |
| `libhipblas` | 同时有 `.so.0`、`.so.2` |
| `librocblas` | 同时有 `.so.0`、`.so.4` |

**为什么必须是 25.04.2 而不是 24.04.3**：DTK torch（`dtk2404` 轮子）动态依赖
`libhipblas.so.0` / `librocblas.so.0`；按 25.04.2 编译出的 PyQUDA `quda` 扩展依赖
`libhipblas.so.2` / `librocblas.so.4` / `libhipfft.so.0`。只有 25.04.2 同时提供两套
soname，torch 与 PyQUDA 才能在同一进程共存。24.04.3 只有 `.so.0`。

### 2.4 conda / 编译器

| 项 | 值 |
|---|---|
| conda 前缀 | `/work/home/ac9rhm6bgh/miniforge3`（`python 3.10.11`）|
| conda 的 gcc | 16.2.0（`~/miniforge3/bin/gcc`），**不能用于 QUDA**（见 `quda-build.md` §5）|
| `mpicc` | `~/miniforge3/bin/mpicc`（Open MPI 5.0.11，`libmpi.so.40`）|
| `mpi4py` | 4.1.2，链接 `~/miniforge3/lib/libmpi.so.40` |
| 系统 gcc | 4.8.5（`/usr/bin/g++`）；另有 `/opt/rh/devtoolset-7` 的 GCC 7 |

## 3. 调度器与分区

`xahdtest` 关键参数（实测）：

| 项 | 值 |
|---|---|
| `MaxTime` | `3-00:00:00` |
| `DefMemPerCPU` | `3500`（MB），不写 `--mem` 时按 `3500 × 核数` 自动分配 |
| `MaxCPUsPerNode` | `UNLIMITED` |
| `Gres` | `dcu:Hygon:4(S:0-3)` |
| `QoS` | `partition_xahdtest` |

实测限制（都是报错验证过的）：

- **每作业最多 1 块 DCU**：不写 `--gres` 直接被拒——
  `min tres(gres/dcu) request 0 exceeds per-job max tres limit 1 for qos partition_xahdtest`。
- **`--cpus-per-task=16` 会失败**：`Requested node configuration is not available`。
  `-c 4` / `-c 8` 实测可用。
- **`--mem` 超过 `3500 × 核数`** 会被拒：
  `too much memory was requested relative to the number of CPUs requested`。
  `-c 8` 配 `--mem=32G` 超限（8 × 3500 MB = 28 G），故本技能模板不写 `--mem`。

`sinfo` 实测输出格式：`PARTITION AVAIL TIMELIMIT NODES(A/I/O/T)` + `CPUS(A/I/O/T)` + `GRES`。

## 4. Python 包（conda base，Python 3.10.11）

| 包 | 版本 | 备注 |
|---|---|---|
| numpy | 2.2.6 | |
| h5py | 3.16.0 | |
| mpi4py | 4.1.2 | Open MPI 5.0.11 |
| **PyQCU** | **0.1.19** | `--selftest` 在 DCU 节点 PASS |
| **PyQUDA** | **0.10.54** | 源码构建，见 `pyquda-install.md` |
| Cython | 3.3.2 | 构建 PyQUDA 扩展时需要 |
| pycparser | 随 pip 提供 | PyQUDA 用它解析 `quda.h` |

`~/quda-build/venv-torch`（`--system-site-packages`，继承 base 全部包）额外装：

| 包 | 版本 | 备注 |
|---|---|---|
| **torch** | **`2.1.0`（HIP `5.7.24164`）** | DTK 轮子，`torch.cuda.is_available()` = True |

**注意**：base 环境里的 `torch` 是 PyPI 的 `2.6.0+cu124`（NVIDIA 版，`torch.version.hip`
为 `None`），是装 PyQCU 时被自动拉入的。它与 DTK torch 不能共存于同一 site-packages，
故 DTK torch 装在独立 venv 里。`pyqcu --selftest` 在 base 下用 cu124 版跑 torch/KUPL
两层是正常的（那两层是 CPU 实现），仅 `cuda` 层 SKIP。

## 5. 关键路径与指纹

| 用途 | 路径 |
|---|---|
| 家目录环境入口 | `~/env.sh` |
| 构建工作区 | `~/quda-build/` |
| QUDA 安装 | `~/quda-build/quda-install/`（`lib/libquda.so` + `include/quda.h`）|
| QUDA 构建目录 | `~/quda-build/quda-build/` |
| QUDA 源码 | `~/quda`（git `devel-pre-merge-1-25-22-4942-gaf7e15080`，2026-11-10）|
| C++20 头前缀 | `~/quda-build/gcc13/`（GCC 13.4.0）|
| openssl 1.1 前缀 | `~/quda-build/openssl11/` |
| DTK torch venv | `~/quda-build/venv-torch/` |
| CPM 缓存 | `~/quda-build/cpm-cache/`（`cpm/CPM_0.40.2.cmake` + `eigen/620d2e3b...`）|
| 离线 wheel 池 | `~/quda-build/wheels/` |
| pycparser 包装器 | `~/quda-build/bin/pycparser-cpp.sh` |
| 双模式编译器 | `~/quda-build/bin/cc-dual.sh` |
| device-new 补丁头 | `~/quda-build/include-stub/quda_device_new.h` |
| `<vector>` 空桩 | `~/quda-build/include-stub/vector` |
| 作业日志 | `~/quda-build/logs/`、`~/quda-build/*.log` |
| 旧 QUDA（**不可用**） | `/public/software/apps/quda`（2020-11-20，依赖 `libhip_hcc.so.3`）|

### 5.1 实测指纹

```text
libquda.so                    439,208,736 B
sha256                        099eb5fbabfad9e42bae13cba9ae5ebb5a57bbe3aabc7c48058926bb24d4af95
gfx                            gfx906
RPATH 目标                    ~/quda-build/quda-install/lib

pyquda/quda.cpython-310-x86_64-linux-gnu.so            720,224 B
pyquda/malloc_quda.cpython-310-x86_64-linux-gnu.so      15,672 B
pyquda_comm/pointer.cpython-310-x86_64-linux-gnu.so    130,512 B
```

`libquda.so` 的 `QudaFFTSymmType` 必须存在（PyQUDA 的 `.pxd` 硬依赖）：

```bash
grep -c QudaFFTSymmType "$QUDA_PATH/include/enum_quda.h"   # 期望 2
```

2020 年的 `/public/software/apps/quda` 该值为 0，这是它不能用的原因之一。

## 6. 已验证的实测基线

计算节点（`c06r2n07` / `c10r3n05` 等）、单卡 Z100SM：

```text
DTK_VERSION=25.04.2  DTKROOT=/public/software/compiler/dtk-25.04.2
OPENSSL11_PREFIX=/work/home/ac9rhm6bgh/quda-build/openssl11
QUDA_PATH=/work/home/ac9rhm6bgh/quda-build/quda-install
DTK: /public/software/compiler/dtk-25.04.2
PyQUDA: 解释器 /work/home/ac9rhm6bgh/quda-build/venv-torch/bin/python
>>> PyQUDA + QUDA + DCU OK
DCU: Z100SM  sum = 4.0
rc=0
```

`initQuda` 耗时约 2.5–3.9 s。PyQCU 自检（DCU 节点、base 环境）：

```text
pyqcu 0.1.19 self-test
  torch : PASS iterations=73 residual=1.594e-06 cpu
  kupl  : PASS iterations=17 residual=2.490e-07 cpu
  cuda  : SKIP torch.cuda.is_available() is False
overall: PASS
```

## 7. 维护检查清单

改过环境后逐条核对：

```bash
source ~/env.sh
echo "$DTKROOT"                                    # .../dtk-25.04.2
test -f "$OPENSSL11_PREFIX/lib/libssl.so.1.1" && echo SSL11-OK
test -f "$QUDA_PATH/lib/libquda.so" && echo QUDA-OK
ldd "$QUDA_PATH/lib/libquda.so" | grep "not found" || echo DEPS-OK
sha256sum "$QUDA_PATH/lib/libquda.so"              # 期望 099eb5fb...
grep -c QudaFFTSymmType "$QUDA_PATH/include/enum_quda.h"   # 期望 2
ls "$HOME/quda-build/gcc13/lib/gcc/x86_64-conda-linux-gnu/13.4.0/include/c++/concepts"
```

任一项不符就在本文件记录新值，并同步 `SKILL.md` 的「实测基线」。
