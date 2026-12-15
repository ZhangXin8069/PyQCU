# AC9R 作业纪律与 sbatch 模板

## 1. 登录节点纪律

`xahdtest` 是**全集群唯一分区**，登录节点与计算节点共享同一批 21 台、672 核。
实测登录节点常有 **200+ 用户**、`load average 37`（`uptime`）。

### 1.1 允许在登录节点做的事

- 读文件、`grep`、`find`、`git`、元数据查询（`sinfo`/`squeue`/`scontrol`）
- `pip download`、`mamba create` 建前缀、建 venv
- 语法检查（`bash -n`）、静态检查（`ldd`/`strings`/`readelf`）
- **小规模**编译（如 pycparser 自测、单个 `.cpp` 试编）
- 提交/查询/取消作业

### 1.2 禁止在登录节点做的事

- **任何 `pyquda.init()` / DCU 计算**：登录节点无 `/dev/kfd`，`rocm-smi` 报
  `No DRM devices available`，调用必然失败，白白占 CPU
- **QUDA 全量编译**（实测 75 min、`-j8` 满载）：必须 `sbatch`
- 大范围 `find /public/software`：实测一次就 timeout 120 s，且拖慢共享文件系统

判据：**需要 DCU 设备，或预计占用超过 1 核 5 分钟，就提交作业。**

### 1.3 失败作业立即清理

```bash
squeue -u "$(whoami)"
scancel <JOBID>
```

同一个验证目的只挂一个作业；改脚本后先 `scancel` 旧的再提交。

## 2. 分区与资源约束（实测报错验证）

| 约束 | 报错原文 | 正确写法 |
|---|---|---|
| 每作业 DCU 数（2026-12-07 起 ≤4；早期为 1） | 早期 1 块时的报错：`min tres(gres/dcu) request 0 exceeds per-job max tres limit 1 for qos partition_xahdtest` | `--gres=dcu:1..4`（L48 生产 MG 例外见根 AGENTS） |
| `--cpus-per-task` ≤ 8 | `Requested node configuration is not available` | `-c 4` 或 `-c 8` |
| `--mem` ≤ `3500 × 核数` | `too much memory was requested relative to the number of CPUs requested` | 不写 `--mem`（自动按 3500 MB/核） |

实测组合：

```bash
# 可用
sbatch -p xahdtest --gres=dcu:1 -c 8 -t 02:00:00 script.sh
sbatch -p xahdtest --gres=dcu:1 -c 4 -t 00:15:00 script.sh
# 不可用
sbatch -p xahdtest --gres=dcu:1 -c 16 ...        # node configuration not available
sbatch -p xahdtest --gres=dcu:1 -c 8 --mem=32G …  # 超 DefMemPerCPU
```

提交前可用 `--test-only` 预检，不占资源：

```bash
sbatch --test-only --chdir="$HOME" -p xahdtest --gres=dcu:1 -c 8 -t 00:15:00 script.sh
```

### 2.0 KUPL 构建：native 已测并回退（2026-12-14）

L8 单 rank 上 `KUPL_ENABLE_NATIVE=ON` 有收益（builder −7.94%、solve
−24.6%），但 L16 8-rank 分布式构建 **+38%**（builder 204.8→282.1 s，
作业 75798566）。AC9R 生产构建保持 `KUPL_ENABLE_NATIVE=OFF`；native
只作已测候选，重新引入必须以 L16/L24 8-rank 为门。报告须注明构建
类型与库 SHA256。

### 2.1 步骤级 gres 与设备可见性（2026-12-14 实测）

- **CPU 步骤**：`srun --gres=none --mpi=pmix -n N`。8-task 步骤上再写
  `--gres=dcu:4` 会报 `Invalid generic resource (gres) specification`。
- **DCU 步骤必须 `srun --gres=dcu:1`**：每 task 恰好一张（`CVD=0`）。
  `--gres=none` 的步内设备 cgroup 被隔离，`torch.cuda.is_available()`
  为 False（显式 `CUDA_VISIBLE_DEVICES=0` 也不行）；省略 gres 会把作业
  全部设备暴露给每个 task（`CVD=0,1`，破坏“一进程一设备”）。
- **单节点 4-rank 步骤**需 `--cpus-per-task=2`；4×4 CPU 超出单节点
  8 CPU 配额（`More processors requested than permitted`）。

## 3. 作业脚本必须自己准备环境

**sbatch 不读 `.bashrc`**，也不继承登录 shell 的 `module` 状态（除了 sbatch 会带上
提交者当时的 `PATH`/`LD_LIBRARY_PATH` 等环境变量）。所以每个作业脚本开头必须：

```bash
. "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate base
. /etc/profile.d/modules.sh 2>/dev/null || true
unset LOADEDMODULES _LMFILES_
module load compiler/dtk/25.04.2
export LD_LIBRARY_PATH="$HOME/quda-build/openssl11/lib:$DTKROOT/lib:$DTKROOT/lib64:$DTKROOT/hip/lib:${LD_LIBRARY_PATH:-}"
```

或者更省事：`source "$HOME/env.sh"`（它已包含上述全部逻辑与 `OPENSSL11_PREFIX`）。

### 3.1 模板 MPI 环境审计（F7，2026-12-15）

- 仓库跟踪的作业模板/文档（`skills/**`）一律经 `source "$HOME/env.sh"`
  归一化 MPI 环境：`env.sh` 在 `OPAL_PREFIX != CONDA_PREFIX` 时 unset
  `OPAL_PREFIX OMPI_HOME MPI_HOME OMPI_MCA_pml OMPI_MCA_btl`，并显式导出
  `OMPI_MCA_pml=ob1`、`OMPI_MCA_btl=self,sm,tcp`（2026-12-15 补；仅
  unset 的裸 conda 默认会让 4-rank CUDA MG L32 FGMRES 1 iter/NaN，
  见 `logs/v202612151817.txt`：单节点 L32 128 it / 5.435e-10、2 节点
  Allreduce 探针均 PASS）。因此新模板不得再显式设置 HPC-X 变量，也不要
  覆盖这两个归一化值。
- `git ls-files '*.sbatch'` 为空；历史 `.sbatch` 均为 ignored 的
  `data/tmp/**`、`logs/**` 运行产物（盘点 895 个，其中一批显式
  `grep -v hpcx` / `export OPAL_PREFIX=$HOME/miniforge3` /
  `OMPI_MCA_pml=ob1` 是归一化前的 local workaround）。这些脚本仅作历史
  证据，不得复制为新模板；当前 AC9R 作业（含本轮 F8/F9 与 L24 测量）
  均只需 `source "$HOME/env.sh"` + 仓库 `env.sh` 后直接 `srun`/`python`。

**注意**：`sbatch` 会把提交者 shell 的环境变量带进作业。如果当前 shell 里残留了别的
DTK 版本路径，作业里会混版本。`env.sh` 的 `quda_use_dtk` 会重建 `LD_LIBRARY_PATH`，
但 `PATH` 里残留的旧 DTK 路径仍可能干扰——必要时在作业里显式剔除：

```bash
strip_other_dtk() {
    local var="$1" val="${!1}" out="" entry
    local IFS=':'
    for entry in $val; do
        case "$entry" in
            */compiler/dtk-*) case "$entry" in
                *"dtk-$DTK_VERSION"*) out="${out:+$out:}$entry" ;;
            esac ;;
            *) out="${out:+$out:}$entry" ;;
        esac
    done
    export "$var=$out"
}
```

## 4. 看门狗：5 分钟健康检查 + 10 分钟硬终止

默认策略（可用环境变量覆盖）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `WATCHDOG_HEALTH_SECONDS` | 300 | 运行满 5 min 打印一次健康性检查（**不杀**） |
| `WATCHDOG_KILL_SECONDS` | 600 | 运行满 10 min 先留证再强杀，`exit 124` |

### 4.1 健康检查看什么

1. **进程是否还在**：`kill -0 "$PID"`
2. **CPU/内存**：`ps -o pid,etime,pcpu,rss,stat,cmd -p "$PID"`；`stat` 为 `D` 表示
   卡在不可中断 IO，通常意味着文件系统或设备驱动问题
3. **DCU 占用**：`rocm-smi --showuse`（登录节点会报 `No DRM devices`，只在作业内有意义）
4. **进度**：日志行数是否增长（`wc -l <"$LOG"`）、编译类任务看 `.o` 计数

### 4.2 硬终止必须先留证

顺序固定：**先 `ps` + `pstree` + GPU 状态 + 日志尾部，再 `kill -TERM`，等 10 s，
最后 `kill -KILL`**。反过来会丢现场。

### 4.3 阈值放宽的规则

放宽**只在有实测依据时**进行，并在作业脚本注释里写明来源与余量倍数；收紧不需依据。

| 任务类型 | 健康检查 | 硬终止 | `--time` | 依据 |
|---|---|---|---|---|
| 单卡冒烟（`init` + 张量） | 5 min | 10 min | 15 min | 实测 12 s 完成 |
| PyQCU `--selftest` | 5 min | 10 min | 15 min | 实测 45 s |
| PyQUDA 单进程求解 | 5 min | 10 min | 30 min | 视求解规模 |
| PyQUDA 扩展构建 | 5 min | 10 min | 30 min | 实测 ~5 min |
| **QUDA 全量编译** | **10 min** | **90 min** | **2 h** | 实测 ~75 min，留 20% 余量 |

## 5. 可直接套用的模板

见 [`../scripts/ac9r_job_template.sh`](../scripts/ac9r_job_template.sh)。改两处即可用：

1. `#SBATCH -J` 的作业名
2. `run_payload()` 里的命令

## 6. 常用排错命令

```bash
# 作业状态
squeue -u "$(whoami)" -o "%.10i %.12j %.8T %.8M %R"
sacct -j <JOBID> --format=JobID,State,ExitCode,Elapsed,MaxRSS

# 分区与节点
sinfo -p xahdtest -o "%N %t %c %G %C"
scontrol show node <NODE> | grep -E "CPUTot|CPUAlloc|AllocTRES|Gres"

# 作业日志（脚本默认 --output=%x-%j.log，落在提交目录）
ls -t ~/quda-build/*.log | head
tail -50 "$(ls -t ~/quda-build/*.log | head -1)"
```

## 7. 一个完整的验证作业（实测通过）

```bash
#!/bin/bash
#SBATCH --job-name=env-verify
#SBATCH --partition=xahdtest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.log

set -uo pipefail
. "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate base

source "$HOME/env.sh" >/dev/null 2>&1
quda_activate_pyquda

"$PYQUDA_VENV/bin/python" -c "
from pyquda import init
init([1,1,1,1], backend='torch', backend_target='hip')
print('>>> PyQUDA + QUDA + DCU OK')
import torch
print('DCU:', torch.cuda.get_device_name(0), 'sum =', float(torch.ones(4, device='cuda').sum()))
" 2>&1 | grep -vE "UserWarning|device: torch" | tail -8
echo "rc=$?"
```

实测输出：

```text
DTK: /public/software/compiler/dtk-25.04.2
PyQUDA: 解释器 /work/home/ac9rhm6bgh/quda-build/venv-torch/bin/python
>>> PyQUDA + QUDA + DCU OK
DCU: Z100SM  sum = 4.0
rc=0
```

## 8. 已知无害告警（不要误判为失败）

| 告警 | 含义 |
|---|---|
| `UserWarning: Failed to initialize NumPy: _ARRAY_API not found` | DTK torch 与 numpy 2.x 的 ABI 提示，功能不受影响 |
| `PyQUDA WARNING: Neither QUDA_RESOURCE_PATH nor init(resource_path) is set` | 只是不能缓存调优结果，不影响求解 |
| `cmake --install` 报 `file INSTALL cannot find .../tests/dslash_test` | 跳过 tests 的必然结果，核心库已装好 |
| `pyqcu` 的 `cuda : SKIP torch.cuda.is_available() is False` | base 环境的 torch 是 CUDA 版，属预期 |
