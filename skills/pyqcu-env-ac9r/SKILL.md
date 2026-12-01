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

## 先看这里：八条硬约束

1. **计算资源不浪费（最高优先级）**。`xahdtest` 是全集群唯一分区，登录节点与计算节点
   共享同一批 21 台、672 核，实测登录节点常有 200+ 用户、`load average 37`。
   编译、`pip download`、建 venv、元数据查询**都在登录节点做**；只有真正需要 DCU 的
   `pyquda.init()` / 设备内存运算才 `sbatch`。判据与违规实例见
   [`references/job-templates.md`](references/job-templates.md) §1。
2. **登录节点没有 DCU**。`rocm-smi` 报 `No DRM devices available`，`/dev/kfd` 不存在。
   任何 `pyquda.init(...)` 都会失败；这是缺设备，不是安装错误。
3. **QOS 限制每作业最多 1 块 DCU**。不写 `--gres=dcu:N` 会被直接拒绝
   （`min tres(gres/dcu) request 0 exceeds per-job max tres limit 1`）。
   必须显式 `--gres=dcu:1`。
4. **`--cpus-per-task` 超过 8 会报 "node configuration is not available"**。
   实测 `-c 4`/`-c 8` 可用，`-c 16` 不可用。`--mem` 受 `DefMemPerCPU=3500MB` 约束
   （8 核最多 28G），最省事是不写 `--mem`。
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
8. **sbatch 不读 `.bashrc`**。作业脚本必须自己
   `. $HOME/miniforge3/etc/profile.d/conda.sh && conda activate base`，
   并 `source ~/env.sh`；否则 `python`/`pip`/`cmake` 都不是 miniforge 的那套。

## 快速套用（已配置好的机器）

```bash
source ~/env.sh                       # 含 DTK 25.04.2 + openssl11 + QUDA/PyQUDA 变量
quda_activate_pyquda                  # 切换 DTK、补 LD_LIBRARY_PATH、打印解释器路径

# 登录节点可做的静态验收（不碰 DCU）
python -c "import pyquda; print(pyquda.__version__)"                     # 0.10.54
python -c "import sys; sys.path[:0]=['$HOME/quda-build/venv-torch/lib/python3.10/site-packages']; import torch; print(torch.__version__, torch.version.hip)"

# 真正跑 DCU 必须提交作业
sbatch ~/quda-build/verify-env-final.sh
```

家目录 `env.sh` 的相关形态（节选）：

```bash
export DTK_VERSION="${DTK_VERSION:-25.04.2}"
unset LOADEDMODULES _LMFILES_
module load "compiler/dtk/$DTK_VERSION"

export OPENSSL11_PREFIX="${OPENSSL11_PREFIX:-$HOME/quda-build/openssl11}"
export LD_LIBRARY_PATH="$OPENSSL11_PREFIX/lib:${LD_LIBRARY_PATH:-}"

export QUDA_PATH="$HOME/quda-build/quda-install"
export PYQUDA_VENV="$HOME/quda-build/venv-torch"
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

- 硬件/模块/分区/QOS/路径/版本/指纹 → [`references/environment-facts.md`](references/environment-facts.md)
- QUDA 从源码构建（CPM、amd_comgr、clang、C++20 头、链接器） → [`references/quda-build.md`](references/quda-build.md)
- PyQUDA 扩展构建、pycparser 包装器、torch-HIP 绑定 → [`references/pyquda-install.md`](references/pyquda-install.md)
- 登录节点纪律、sbatch 模板、5/10 分钟看门狗、阈值表 → [`references/job-templates.md`](references/job-templates.md)
- 可直接执行的作业骨架 → [`scripts/ac9r_job_template.sh`](scripts/ac9r_job_template.sh)

## 看门狗阈值速查

| 任务类型 | 健康检查 | 硬终止 | `--time` |
|---|---|---|---|
| 单卡冒烟（`init` + 张量运算） | 5 min | 10 min | 15 min |
| PyQCU `--selftest` | 5 min | 10 min | 15 min |
| PyQUDA 单进程求解 | 5 min | 10 min | 30 min |
| QUDA 全量编译（实测 ~75 min） | 10 min | 90 min | 2 h |
| PyQUDA 扩展构建（实测 ~5 min） | 5 min | 10 min | 30 min |

放宽只在有实测依据时进行，并在作业脚本注释里写明来源与余量倍数；收紧不需依据。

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
