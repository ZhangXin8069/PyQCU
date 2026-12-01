---
name: pyqcu-env-bscc
description: |
  当进入 BSCC 集群（paraai 节点、A100-PCIE-40GB、bscc-v20261015 模块环境）准备运行
  PyQCU / PyQUDA 作业时使用；覆盖模块加载、家目录 env.sh 的 QUDA 钉选、PyQUDA 0.10.54
  源码安装、精度位冲突与 sbatch 作业模板的完整复现。
metadata:
  openclaw:
    emoji: 🖥️
---

# pyqcu-env-bscc — BSCC 集群环境的 PyQCU/PyQUDA 复现

本技能把 BSCC（`paraai-*` 节点、`bscc-v20261015` 模块集）上已经验证通过的环境配置
完整记录下来：**既能直接套用**（照抄 env.sh 片段与作业模板），**也能从零重建**
（按 `references/` 的步骤重装 PyQUDA、重配 QUDA 绑定），达到一致的可复现结果。

所有数字都是 2026-12-01 在本机实测的，不是推断。每处结论都标了证据类型。

## 先看这里：六条硬约束

1. **登录节点没有 GPU，也没有 `libcuda.so.1`**。`import pyquda` 会在登录节点失败，
   `cupy.cuda.runtime.getDeviceCount()` 报 `cudaErrorInsufficientDriver`。任何需要
   CUDA 驱动的调用必须走 `sbatch`。
2. **登录节点不允许占用过多资源**。实测 122 个用户、48 核跑到 `load average 101`。
   禁止全量 `pytest`、后台 `nohup` 长任务、未限线程的编译；允许的短门必须加
   `OMP_NUM_THREADS=1` 与 `timeout`。完整禁令与清理命令见
   [`references/job-templates.md`](references/job-templates.md) §1。
3. **GPU 作业一律 `sbatch` 提交，模板用 `scripts/bscc_job_template.sh`**（格式同
   `~/sleep.sh`：`--gpus=1`、`--time=15`、不写 `--cpus-per-task` 以继承
   `DefCpuPerGPU=32`）。只改 `-J` 名称与 `run_payload()` 即可。
4. **作业默认跑 5 分钟做健康性检查、满 10 分钟留证后强杀并转 debug**。健康检查看三样：
   日志行数是否增长、`utilization.gpu` 是否非零、进程 `stat` 是否为 `D`。较大任务
   （如 MG cache 构建，历史实测 493 s）可放宽，但必须在脚本注释里写明实测依据与余量；
   收紧不需要依据。
5. **`sbatch` 继承提交者 shell 的环境**。若当前 shell 的 `PYTHONPATH` 里有
   `~/lib/PyQuda-master`（PyQuda **0.3.2**），它会在计算节点上重新生效并遮蔽已安装的
   0.10.54，产生 `undefined symbol: dslashQcu` 与随后的段错误。作业脚本必须先
   `unset PYTHONPATH` 再 source 环境。
6. **家目录 `env.sh` 必须在 source 仓库 `env.sh` 之前钉住 `QUDA_INSTALL`**。仓库
   `env.sh` 只在 `data/quda-sm70-install/lib/libquda.so` 存在时才接受默认树，否则
   会把 `QUDA_PATH` 留给空值；本机只有 `data/quda-a100-install`。

## 快速套用（已配置好的机器）

```bash
cd ~/PyQCU
source ~/env.sh                       # 已含 QUDA 钉选与 PyQCU/env.sh
python -c "import pyquda; print(pyquda.__version__)"    # 期望 0.10.54
sbatch data/pyquda-verify/pyquda_smoke.sh               # 见 references/job-templates.md
```

家目录 `env.sh` 的当前形态（软链到 `configure/lib/bscc-v20261015/env.sh`）：

```bash
## QUDA / PYQUDA
export QUDA_INSTALL=${QUDA_INSTALL:-${HOME}/PyQCU/data/quda-a100-install}
export QUDA_PATH=${QUDA_INSTALL}

## PYQCU
[ -r "${HOME}/PyQCU/env.sh" ] && source "${HOME}/PyQCU/env.sh"
```

**不要再写** `export PYTHONPATH=${HOME}/lib/PyQuda-master:${PYTHONPATH}`：那是 0.3.2
源码树，会遮蔽 wheel。

## 从零重建（新机器 / 新账号）

按顺序执行，每步都有验收：

| 步骤 | 动作 | 验收 |
|---|---|---|
| 1 | `source ~/env.sh`（模块集见 `references/environment-facts.md`） | `python -V` = 3.11.10，`torch 2.7.0+cu124` |
| 2 | 钉住 `QUDA_INSTALL`/`QUDA_PATH` → `~/PyQCU/data/quda-a100-install` | `test -f "$QUDA_PATH/lib/libquda.so"` |
| 3 | 确认 `PYTHONPATH` 中无 `PyQuda-master` | `case "$PYTHONPATH" in *PyQuda-master*) echo BAD;; esac` |
| 4 | 源码安装 `PyQUDA==0.10.54` + `pyquda-utils==0.10.54.post0` | `import pyquda` 得 0.10.54 |
| 5 | 提取/准备 LIME 组态到 `~/data/` | `ls -l ~/data/*.lime` |
| 6 | 提交单卡冒烟作业 | `status=PASS` 且 `true_residual≈1e-7` |

第 4 步的完整命令、构建期 `QUDA_PATH` 的作用、以及**两个会让人误判的失败模式**见
[`references/pyquda-install.md`](references/pyquda-install.md)。

## 两个已验证的陷阱

### 陷阱 1 — `QUDA_PRECISION=12` 与 PyQUDA 默认精度组冲突

本机 QUDA 树的编译位掩码是 `QUDA_PRECISION=12`（single + double，**没有 half**，位定义
quarter=1/half=2/single=4/double=8）。PyQUDA 0.10.54 的默认 `"invert"` 精度组把
sloppy 与 precondition 槽设为 `HALF`，于是 `loadGauge` 直接中止：

```text
ERROR: QUDA_PRECISION=12 does not enable 2 precision
```

修复（已落在 `pyqcu/testing/simple/quda_bistabcg.py:313-325`）：构造 Dirac 后把五个槽
全部钉到 `QUDA_DOUBLE_PRECISION`，并显式设 `gauge_param.cpu_prec = double`（PyQUDA 用
它决定 QDP 序 gauge 输入的元素类型）。

**不要**改用 `QUDA_PRECISION=14` 的树绕过：本机唯一的 14 位树是
`~/lib/quda-develop/build`（QUDA develop 分支），头文件与 PyQUDA 0.10.54 的 `.pxd`
不兼容，Cython 编译直接失败于 `QudaFermionSmearType is not a type identifier`。

### 陷阱 2 — 旧 PyQuda 源码树通过 `PYTHONPATH` 静默接管

`~/lib/PyQuda-master` 是 **0.3.2**：有 `pyquda.core` / `pyquda.mpi`，**没有**
`pyquda.dirac`、没有 `LatticeInfo`。它一旦排在 `PYTHONPATH` 前面：

- 驱动 `_pyquda_api()` 会误报 `api="pyquda"` 并走 0.3.x 兼容路径；
- 该路径的 `pyqcu` 扩展在本机表现为 `undefined symbol: dslashQcu`；
- 随后整段求解以 `Segmentation fault`、`exit=139` 结束。

判定：`python -c "import pyquda;print(pyquda.__file__)"` 必须指向 `site-packages`。
作业脚本里必须 `unset PYTHONPATH`（见 `references/job-templates.md`）。

## 实测基线（可用来判断"是否复现成功"）

单卡 A100-PCIE-40GB、`8^3x16`、`m=0.05`、`csw=1.160920226`、`atol=1e-6`、identity gauge：

```json
{"backend":"quda","api":"pyquda_utils","solver":"Dirac.invert","iterations":30,
 "wall_seconds":0.0382,"solver_seconds":0.0290,
 "true_residual":1.360480460409915e-07,"status":"PASS"}
```

`pyquda.init` 自身耗时 `0.264 s`（`initQuda` 两次调用）。作业总墙钟 25 s，其中
模块加载约 5 s、`import torch` 约 6 s。

## 读取分支

- 硬件/模块/分区/QOS/路径/版本/指纹 → [`references/environment-facts.md`](references/environment-facts.md)
- PyQUDA 安装、构建期绑定、三类故障模式 → [`references/pyquda-install.md`](references/pyquda-install.md)
- 登录节点禁令、sbatch 模板、5/10 分钟看门狗、阈值表、失败后动作 →
  [`references/job-templates.md`](references/job-templates.md)
- 可直接执行的作业骨架 → [`scripts/bscc_job_template.sh`](scripts/bscc_job_template.sh)

只有需要具体数字（指纹、分区限制、包版本）时读第一个；要重装或排错读第二个；
要提交作业、设置看门狗或判断排队行为读第三个与脚本。

## 看门狗阈值速查

| 任务类型 | 健康检查 | 硬终止 | `--time` |
|---|---|---|---|
| 单卡冒烟（`8^3x16` identity gauge） | 60 s | 180 s | 5 |
| 单卡真实组态（L24 `24^3x64`） | 5 min | 10 min | 15 |
| 多 rank / 多卡求解 | 5 min | 10 min | 15 |
| MG cache 构建（实测 493 s） | 15 min | 45 min | 60 |
| 全矩阵扫描 | 每作业 5 min | 每作业 10 min | 15 |

放宽只在有实测依据时进行，并在作业脚本注释里写明来源与余量倍数；收紧不需依据。

## 本技能不覆盖

- 仓库的构建与测试入口规则：见 [`pyqcu-testing`](../pyqcu-testing/SKILL.md) 与根 `AGENTS.md`。
- QUDA 自身的编译：本机沿用已安装的 `data/quda-a100-install`，重建流程见
  [`pyqcu-testing-qcu`](../pyqcu-testing-qcu/SKILL.md) 的 QUDA 段落。
- PyQCU 的 CUDA/KUPL 后端行为：见 [`pyqcu-cuda`](../pyqcu-cuda/SKILL.md)、
  [`pyqcu-kupl`](../pyqcu-kupl/SKILL.md)。

## 维护约定

本机软件栈变化（模块版本、QUDA 树、PyQUDA 版本）后必须同步
`references/environment-facts.md` 的指纹表与「实测基线」，否则技能会把过期数字当成
当前契约。修改后运行：

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py
bash skills/pyqcu-form/form-audit.sh
git diff --check
```
