# AGENTS.md — pyqcu

PyQCU 顶层 Python 包：CUDA 加速格点 QCD 库。实现 Wilson/Clover Dirac 算子、BiStabCG 与多重网格求解器、stout smearing、规范场生成 — MPI 分布于 4D 进程网格。

## 后端分层

1. **Torch/CANN 后端**（`torch/dslash/`、`torch/solver/`、`torch/smear/`、`torch/tools/`）— PyTorch 实现，跑 CPU、CUDA GPU 或昇腾 NPU。
2. **C++ CUDA 后端**（`cuda/` → `cpp/cuda/qcu/`）— 手写 CUDA 内核 + MPI halo 交换，经 Cython 桥（`pyqcu.cuda.qcu`）访问。
3. **KUPL CPU 后端**（`kupl/` → `cpp/kupl/qcu/`）— MPI + OpenMP 独立实现。

公共 `lattice/`、MPI/HDF5/env/budget `tools/`、`solver/multigrid/` 选择器以及
`cann/` 兼容层保留在顶层。顶层 `dslash/`、`smear/`、`solver/`、`tools/` 是旧导入兼容门面。

## 子包

| 包 | 用途 |
|---|---|
| `api/` | 后端无关的几何、配置、solve result、能力、资产 manifest 和 Protocol 契约 |
| `lattice/` | gamma 矩阵、Gell-Mann 矩阵、SU(3) 检查、规范场生成 |
| `torch/dslash/` | Torch Wilson/Clover 算子、hopping/sitting、奇偶预处理、Galerkin 投影 |
| `torch/solver/` | Torch BiCGStab/FGMRES/MR/CA-CG/Lanczos 与 strict/legacy multigrid |
| `torch/smear/` | Torch Stout 与 Wuppertal smearing |
| `torch/tools/` | Torch 线性代数、null vectors、restrict/prolong、strict Galerkin、TileLang |
| `tools/` | 公共 MPI 网格、布局、HDF5 I/O、env/budget、绘图 |
| `_mrhs.py` | 顶层四段式 MRHS 生产门面 `mrhs`/`MRHS` 与 `dirac_mrhs` 别名（私有模块避免 lazy import 覆盖根类；give/init/run/end；引用持有输入、`mrhs_batch` 分组、B=1 单源回退；Torch 支持 full/parity Legacy-MG、`outer=bicgstab/ca-gcr/fgmres`、`coarse_assets` 与 `mixed_precision`，`batch>1` 走 batched Torch Legacy-MG / 混合精度 `mixed_bistabcg_batch`（`native_multi_rhs_kernel=False`、`batch_kernel_granularity="batched_torch_operator_krylov"`）；原生 `kupl`/`cuda` 支持 `levels=1` 共享 setup 独立 Clover BiCGStab 与混合精度开关，KUPL 单 rank 非混合配置在 `batch>1` 走原生融合批量入口（MG FGMRES/MR 两层单 rank；standalone 冷启动对称 Schur；其他配置逐源回退并如实标注）；不依赖 `pyqcu.testing`） |
| `_matvec.py` | 四段式全 Wilson-Clover dslash 门面 `matvec`/`Matvec` 与 `dirac_matvec`/`DiracMatvec` 别名；三端 `torch`/`cuda`/`kupl`（KUPL 薄包装 `applyCloverDiracQcu`→`clover_full_apply`），支持 `matvec_batch`、可变输入/输出列表引用 |
| `_laplace_matvec.py` | 四段式 3D 协变 Laplacian 门面 `laplace_matvec`/`LaplaceMatvec`；`[3,x,y,z]` 场、`[3,3,3,x,y,z]` gauge，三端可选、MPI halo、可选空间边界相位（原生周期）、`matvec_batch` |
| `_laplace_eigen.py` | 四段式多 batch 3D Laplacian 本征对门面 `laplace_eigen`/`LaplaceEigen`；`[n_conv,3,x,y,z]` 或逐场输出、`laplace_eigen_batch`、三端、MPI 全局内积、显式 deflation 与独立真残差 |
| `_stout_smear.py` | 四段式多 gauge stout smearing 门面 `stout_smear`/`StoutSmear`；`[3,3,4,x,y,z,t]` 列表、三端可选、`stout_smear_batch`、`dir_ignore`/`staple_convention`、输出不入参别名校验 |
| `production.py` | 顶层生产布局辅助函数（**87 个 lazy root 快捷名** = 20 原始 + 67 扩展）：LIME/HDF5/NPY 规范场与 fermion 读写、QDP/QUDA/parity 布局互转、几何/rank、local/global gather、Laplace eigen `CXYZ↔Cxyz`、`ECxyz`、源/动量/γ/边界相位、SSEN/tSSEE(TSSEE)/12SC 收缩与原子写出、读取与比较工具；命名带 `_in_<layout>`，不依赖 `pyqcu.testing`/CuPy |
| `solver/multigrid/` | Torch/CUDA/KUPL 统一 `Multigrid` 选择器 |
| `solver/krylov/` | Torch 迭代与 CUDA/KUPL 原生整次 solve 的统一 `Krylov` 选择器 |
| `test/` | 正式快速测试端口：`python -m pyqcu.test`（31 个已声明、默认启用 30 个 tier 0 跨后端正确性门；严格多网格弃用用例需 `--include-deprecated`，可加 `--lattice-size`/`--mass`/`--kappa`/`--solver`/`--dslash`/`--device`/`--backend cpu/dcu/npu` 等选项；`--mode list/prepare/prewarm/solve/merge/run/validate` 是 full-mode 工作台账；`--threads` 只在 torch runner 应用、KUPL/CUDA runner 仅记录；随 sdist/wheel 发行，安装态可运行） |
| `testing/` | 非正式集成/性能/研究测试（仅源码 checkout，`MANIFEST.in`/`setup.py` 排除，安装用户没有该包） |
| `cuda/` | 到 `libqcu.so` 的 Cython 桥 + 参数常量（`define.py`） |
| `kupl/` | 独立 MPI+OpenMP CPU 后端绑定 |
| `cann/` | Torch 兼容层（NPU 复数运算分解） |
| `dtk/` | DCU/ROCm 后端占位（暂无实现） |
| `maca/` | Maca 后端占位（暂无实现） |

## 关键约定

**语言规范（硬性，2026-12-20）**：本包所有代码注释与 docstring 使用规范英文（面向后续
agent/开发者）；`docs/**`、`logs/**`、`skills/**` 以中文为主；README 与 ReadTheDocs
中英文并行。新增/修改代码不得新增中文注释，触碰到的既有中文注释一并改为英文。
文档注释里必须继续如实写明布局形状、生命周期与异常/回退边界。

所有代码 `import pyqcu.cann as _torch` 而非直接 `import torch`。CPU/CUDA 上委托 torch；NPU 上把复数运算分解为实虚部（昇腾 NPU 不原生支持复数张量）。

顶层 `pyqcu` 根快捷名按需懒加载（`pyqcu.mrhs`/`pyqcu.matvec`/`pyqcu.laplace_matvec`/`pyqcu.laplace_eigen`/`pyqcu.stout_smear` 与 `production` 的 87 个辅助函数）。实现模块均为下划线私有模块，`__getattr__` 导入后恢复同模块的所有公开根类/函数，避免 `pyqcu.mrhs` 被同名模块对象覆盖；新增根快捷名必须同时带 `_in_<layout>` 消除布局歧义。`tools.oooxyzt2poooxyzt`/`poooxyzt2oooxyzt` 支持掩码缓存与 `out=` 复用（`matvec` 原生 scratch 使用）；`NativeLaplacianSession.matvec_into` 避免额外 clone/copy。

## 数据布局约定

| 张量 | 形状 | 说明 |
|---|---|---|
| 规范场 (U) | `[3, 3, 4, Lx, Ly, Lz, Lt]` | `[color, color, direction, x, y, z, t]` |
| 费米子场 | `[4, 3, Lx, Ly, Lz, Lt]` | `[spin, color, x, y, z, t]` |
| Clover 项 | `[4, 3, 4, 3, Lx, Ly, Lz, Lt]` | `[spin, color, spin, color, x, y, z, t]` |
| 奇偶拆分（前缀 p） | `[2, ...原...]` | `p=0` 偶格点、`p=1` 奇格点（前置维度） |
| 展平 spin×color | `[12, ...]` 或 `[E, ...]` | E = 每格点自由度 |

时空维永远是最后 4 轴（`...xyzt` 布局）。Ward 索引用负整数（`wards['x'] = -4`、`wards['t'] = -1`），对任意前缀维度鲁棒。

## 构建与运行

```bash
source ./env.sh                # LD_LIBRARY_PATH、PYTHONPATH、MPI 标志
bash ./build-nv.sh             # 构建 libqcu.so（C++ CUDA 后端）
bash ./install.sh              # 就地构建 Cython 扩展

# 测试
python -m pyqcu.test --list                   # 正式端口：30 个默认 tier 0 用例与生效配置
python -m pyqcu.test --quick                  # 正式端口：tier 0 跨后端正确性门
python -m pyqcu.test --mode list              # full-mode 台账行（不执行、不写台账）
python -m pyqcu.test --backend cpu --dtype complex128 --solver cg --only torch/solve/cg
cd pyqcu/testing && pytest .                  # 非正式套件（仅 checkout）
mpirun -np 4 python pyqcu/testing/python/conftest.py
```

## 日志约定

所有模块：`PYQCU::MODULE::SUBMODULE:\n message`
