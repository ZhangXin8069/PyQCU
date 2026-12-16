# 致谢

PyQCU 重新实现的算法与工作流来自他人首先公开发表的成果，并运行在开源数值、
编译器与文档软件之上。谨向下列所有作者与维护者致谢。

本页有意作为本站的第一页：PyQCU 所参考的代码与 Git 仓库统一在此致谢，而不
散落在文档各处。

## 参考代码

源码仓库的 `refer/` 目录归档了格点 QCD 社区的参考代码与工作流：

### `refer/huzc/`

PyQUDA 参考脚本（`main_pion_C2.py`、`quda_mg.py`）以及 PyQCU 对 PyQUDA
的生产性能对照编排：统一 LIME/数组输入、QUDA/PyQCU 布局转换、独立残差门与
带批注的实测工作簿。

### `refer/sush/`

蒸馏与 perambulator 工作流及 `lqcddb` 约定，来自中国科学院近代物理研究所
格点 QCD 课题组。

### `refer/kunpeng/`

鲲鹏/HPCKit 安装、开发与迁移指南，以及 KUPL CPU 后端所用的 LX2 流式源参考。

### `refer/git-rep/`

以固定 commit 归档的 Git submodule，用作软件参考与对照实现：

- `DDalphaAMG` — Wilson–Clover 代数多重网格。
- `DDalphaAMG-SM` — 二维 Schwinger 模型代数多重网格。
- `PyQUDA` — QUDA 的 Python/Cython 封装。
- `quda` — NVIDIA GPU 格点 QCD 库。
- `kuqcd` — 鲲鹏 CPU 格点 QCD 参考实现。

各上游仓库的 URL、固定提交与用途记录在 `refer/git-rep/README.md`。

## 开源软件

PyQCU 依赖并感谢以下开源项目：

- **QUDA** 与 **PyQUDA** — GPU 多重网格与 Dirac 算子参考及性能对照目标。
- **DDalphaAMG** 与 **DDalphaAMG-SM** — 代数多重网格参考实现。
- **DTK / ROCm HIP** 与 **CUDA** — 海光 DCU 与 NVIDIA GPU 工具链。
- **Open MPI / HPC-X** 及 **MPI** 实现 — 分布式内存执行与 halo 交换。
- **PyTorch** 与 **CANN** — Torch/CANN 后端内核与张量运行时。
- **NumPy**、**h5py**、**Cython**、**SciPy** 与 **OpenBLAS** — 数值与 I/O
  基础设施。
- **Sphinx**、**MyST-Parser** 与 **Read the Docs** — 本文档站点。

## 谨致谢意

感谢在 `refer/` 中公开参考代码、工作流与笔记的格点 QCD 课题组与作者，以及
上述开源项目的全体作者与维护者。正是开放共享的软件与文档，使 PyQCU 得以
重新推导、对照独立实现并不断修正；任何遗留错误均由我们负责。
