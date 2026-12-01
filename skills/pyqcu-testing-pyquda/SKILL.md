---
name: pyqcu-testing-pyquda
description: 当任务涉及 pyqcu/testing/pyquda、PyQCU 与 PyQUDA 双进程对比、维度转换或归一化对齐时使用。
---
# pyqcu/testing/pyquda

PyQCU Torch 后端与 PyQUDA/QUDA 的结果和性能对比套件。
**版本以实际 `pip show PyQUDA`/`pyquda.__version__` 为准，不在技能中硬编码历史 egg
路径。** 2026-10-23 当前环境为 PyQUDA `0.10.54`、QUDA `1.1.0`；`refer/git-rep/PyQUDA`
固定到 `138d8ad6e4d6e0805ecc7ec0a59a45febe0482ce`（`v0.10.54-1-g138d8ad`）。
下方标注 0.3.2 的基线和 API 是历史证据，升级后必须重新验证，不能当作当前运行时契约。
双进程隔离（dev87 F2：libqcu.so 与 libquda.so 同进程加载会 cudart 上下文冲突），
经 h5 交换数据（数据优先 `pyqcu/testing/data/pyquda_cmp/<lat>/`，h5py 读写）。

## 数据维度排布（转换代码仍在现行套件中；PyQUDA 升级后需复验）

| 量 | PyQCU Torch | PyQUDA/QUDA |
|---|---|---|
| gauge | `[c,c,d,x,y,z,t]`=(3,3,4,Lx,Ly,Lz,Lt) | `[d,q,t,z,y,x/2,c,c]`=(4,2,Lt,Lz,Ly,Lx//2,3,3) |
| fermion | `[s,c,x,y,z,t]`=(4,3,Lx,Ly,Lz,Lt) | `[q,t,z,y,x/2,s,c]`=(2,Lt,Lz,Ly,Lx//2,4,3) |
| 时空轴序 | xyzt 正序 | tzyx 倒序 |
| 奇偶切分维 | **t（最后轴）**：`[p,prefix...,Lx,Ly,Lz,Lt//2]`（oooxyzt2poooxyzt） | **x（最后轴）**：q=0 偶奇偶 (x+y+z+t)%2==0 |

- 棋盘格约定两侧一致：(x+y+z+t)%2==0 → q=0 / p=0（even parity）。
- 转换函数（common.py，纯 numpy）：`pyqcu_gauge_to_quda` / `quda_gauge_to_pyqcu` /
  `pyqcu_fermion_to_quda` / `quda_fermion_to_pyqcu`（内部 evenodd_split_x/merge_x 按 x 切分）。

## 归一化锚定（dev87 G2 + 本套件实测复核）

- pyqcu κ = 1/(2m+8)（κ 归一化 D = I − κH）；pyquda getDslash 内部 κ' = 1/(2(m+1))（勿用其默认输出）。
- **对齐方式**：`invert_param.mass_normalization = QUDA_MASS_NORMALIZATION` 且**绕过
  general.invert 的 ×2κ'**（直接调 `invertQuda(x.data_ptr, b.data_ptr, invert_param)`）。
- 结果：pyqcu 解 x_p = (m+4) · x_quda（实测回归 c = 4.050000，rel 1.5e-6，8³×16）。
- dslash 单步（跳跃部分）：QUDA `dslashQuda` 输出 = +H_hop·b（不含 κ、无负号），
  pyqcu `give_wilson(with_I=False)` = −κ·H_hop·b ⇒ 回归 c = −κ_pyqcu（实测 −0.123457，rel 1.5e-8）。
- Clover：PyQCU/PyQUDA 两侧显式使用同一 `csw`，pyqcu 侧
  `D_cl ψ = give_wilson(ψ,U,κ) + give_clover(ψ, make_clover(U,κ,csw=csw))`；
  quda 侧 `getDslash(..., clover_coeff_t=1.0)`，解同样满足 x_p = (m+4)·x_q（实测 rel 1.6e-6）。
- simple 新接口对照路径统一设 `QUDA_KAPPA_NORMALIZATION`，直接与 PyQCU 的
  `I-kappa D` 比较；只有历史完整套件继续使用 asymmetric normalization 后的
  `(m+4)` 缩放。

## 文件清单

（`pyqcu/testing/quda/test_*.py` 的单功能回归入口不属本技能，见
`skills/pyqcu-qcu-single-tests/SKILL.md`。）

| 文件 | 职责 |
|---|---|
| `common.py` | 维度转换（numpy）、h5 I/O（save_h5/load_h5 独立句柄）、rel_diff/linreg_scale、CG 日志解析 |
| `run_pyqcu.py` | 进程 A：生成 U/b（seed42/σ0.1/randn）→ input.h5；give_wilson、BiCGStab（Wilson/Clover）→ pyqcu*.h5/json |
| `run_pyquda.py` | 进程 B：读 h5 → `pyquda.init(grid_size=[1,1,1,1])` → CG（mass 归一化，VERBOSE 捕获逐迭代残差）→ pyquda*.h5/json；干净计时二次运行 |
| `compare.py` | 聚合：解互比（回归+rel_diff）、hop 中间量、残差表、逐迭代残差图+耗时柱状图 → out/compare_*.{json,md,png} |
| `run_all.sh` | 一键三阶段：`bash run_all.sh 8x8x8x16 [tol] [csw]` |

## 当前关键 API（PyQUDA 0.10.54）

当前 `run_pyquda.py` 使用：

- `pyquda.init(grid_size=[...], latt_size=[...], enable_nvshmem=False)`；
- `LatticeInfo(lat)` 与 `LatticeGauge`/`LatticeFermion`，host storage 仍为 complex128，
  device storage 由 `setPrecision(...)` 选择；
- `WilsonDirac` / `CloverWilsonDirac`，Clover 构造参数为 `clover_csw`；
- `d.loadGauge(U)`、`d.invert(b)`、`d.dslash(b)`、`d.freeGauge()`；
- `d.invert_param.mass_normalization=QUDA_MASS_NORMALIZATION` 与
  `compute_true_res=1`；迭代字段可能是标量或按 shift 的数组，读取时取槽 0。

`pyquda_utils.core` 与 `pyquda.core` 两种布局仍可能按安装方式出现；正式脚本应在
导入后记录实际模块路径和 `__version__`。

## 历史 API（PyQuda 0.3.2）

- 初始化：`pyquda.init(grid_size=[1,1,1,1])`（QUDA 编译带 MPI 时必须，否则 MPI_Comm_rank 崩溃）。
- 字段：`LatticeGauge(lat, cupy_array)` / `LatticeFermion(lat, cupy_array)`——**value 必须 device
  （cupy）且 complex128**（QUDA cpu/cuda_prec=DOUBLE；传 numpy host 数组 → NaN 发散实测）。
- 算子：`core.getDslash(lat, mass, tol, maxiter, clover_coeff_t=None, anti_periodic_t=False)`。
- 求解：`invertQuda`（对齐需手动调 + 改 mass_normalization）；逐迭代残差读 `invert_param.iter`
  （int，注意不是 iterations）、`secs`（QUDA 内部）、`true_res`。
- 单步：`dslashQuda(out半场_ptr, in半场_ptr, invert_param, QudaParity.QUDA_*_PARITY)`（子块算子）。
- 逐迭代残差：`invert_param.verbosity = QUDA_VERBOSE`，stdout 行 `CG: <N> iterations, <r,r> = ..., |r|/|b| = ...`，
  regex：`CG:\s*(\d+)\s+iterations.*?\|r\|/\|b\|\s*=\s*([0-9.eE+-]+)`。

## 历史基线（PyQuda 0.3.2，2026-08-28，RTX 4060，m=0.05，T 周期边界，tol=1e-10）

| 指标 | 4×4×4×4 | 8×8×8×16 |
|---|---|---|
| pyqcu / pyquda 迭代（Wilson） | 63 / 46 | 109 / 86 |
| pyqcu / pyquda 迭代（Clover） | 65 / 48 | 129 / 93 |
| pyqcu 真实残差 | 5.9e-7 | 4.6e-7（tol=1e-10 仍受 fp32 递推漂移限制） |
| pyquda true_res | 5.9e-9 | 8.4e-11（reliable-update） |
| 解互比（缩放 (m+4)） | 4.5e-7 | 3.7e-7 |
| hop 定标 | −κ_p 精确 | −κ_p 精确（rel 1.4e-8） |

## Key Anti-Patterns（本套件实测踩坑）

- **T 边界默认不匹配**：pyquda getDslash 默认 anti_periodic_t=True（反周期 T），pyqcu 全周期
  （torch.roll）⇒ 解差 ~6%（回归 4.31 vs 4.05）。必须 `anti_periodic_t=False`。
- **pyqcu Python BiCGStab fp32 递推残差漂移**（dev87 F3 同源）：停机判据用递推 r（s−ωt），
  ‖D x − b‖ 实际比递推残差大 300×（8³×16 上 tol=1e-10 只到 4.6e-7）。对比迭代数时需知此差异。
- **dslashQuda 是奇偶子块算子**：out/in 都传**半场指针**（`odd_ptr`/`even_ptr`），两次调用分别
  计算 D_oe/D_eo；传全场指针会数据错位。
- **cupy 数组取 numpy 必须 `.get()`**（np.asarray 抛 TypeError）。
- pyquda 顶层不导出 LatticeGauge/getDslash：`from pyquda.field import ...`、`from pyquda.core import ...`。
- egg 内 pyqcu.py 缺失（仅 .pyi）→ `import pyquda` 打印循环导入警告，被 try/except 吞掉，**不影响运行**。
- `invert_param.residue` 是数组（list）不能 float()。

## 已知局限

- 历史 0.3.2 无 LatticeGauge mat()/nullvec 导出 API，因此旧套件的中间量对比限于
  dslash 跳跃输出；当前 0.10.54 的 MG/nullvec 能力需按实际 API 重新核对。
- 性能对比中 pyqcu 侧为纯 Python einsum 实现（非公平基线），且 QUDA 侧含 tuning 首轮开销；
  报告以迭代数与 QUDA 内部 secs 为准。
- PyQUDA 扩展的 RUNPATH 可能指向已删除构建，且 `LD_LIBRARY_PATH` 可能先命中
  旧 sm60 库。simple 示例通过绝对路径预载 `data/quda-sm70-install`；
  `QUDA_INSTALL` 可显式覆盖，库的 GPU 架构必须与当前设备匹配。
- 默认候选只有 `data/quda-sm70-install` 与 `data/quda-double-install`，且必须实际
  存在；`data/quda-a100-install` 不会自动选中，必须 `export QUDA_INSTALL=$PWD/data/quda-a100-install`。
  `configure_quda_runtime(preload=False)` 返回 `None` 时，驱动只报
  `{"status":"SKIP","reason":"PyQUDA/CUDA unavailable"}` 且 `exit=0`：这是输入缺失，
  不是数值 FAIL，也不能当成"QUDA 与 CUDA 性能相同"。来源：
  [`docs/install.md`](../../docs/install.md) §QUDA/PyQUDA 运行时。

### 安装 PyQUDA 0.10.x（必须与 QUDA 树成对绑定）

`pip install PyQUDA` 的 sdist 会在构建期读 `QUDA_PATH` 并把该树的 `lib` 写进扩展
RPATH，所以**构建期与运行期必须是同一棵树**，装完再换树不会生效：

```bash
export QUDA_PATH=$PWD/data/quda-a100-install
python -m pip install --no-build-isolation --no-deps "PyQUDA==0.10.54"
python -m pip install --no-deps "pyquda-utils==0.10.54.post0"   # core 层，版本须配套
```

- PyPI 只有 aarch64 **sdist**，没有二进制 wheel；`--only-binary :all:` 必然失败，
  不要在无 Cython/numpy 的环境里指望预编译包。
- `pyquda_utils` 提供 `core.LatticeInfo`/`core.getWilson`/`core.getClover`，
  `simple/*.py` 的新 API 路径依赖它；缺它会退化成 `ImportError`。
- `~/lib/PyQuda-master` 是 **0.3.2**，没有 `pyquda.dirac` 与 `LatticeInfo`。留在
  `PYTHONPATH` 上会遮蔽已安装的 0.10.54，症状是
  `No module named 'pyquda.dirac'` 或 `pyquda.core has no attribute LatticeInfo`。
  安装 0.10.x 后必须把它从 `PYTHONPATH` 移除；只有要跑 `_solve_case_old()` 的 0.3.x
  兼容路径时才显式指回去。
- 装完的静态校验（无需 GPU）：`pyquda`/`pyquda.field`/`pyquda.enum_quda`/
  `pyquda_utils` 应导入成功；`pyquda.dirac` 与 `pyquda_utils.core` 在无驱动的登录
  节点会以 `libcuda.so.1` 失败，这是预期，不代表装错。
- `sbatch` 继承提交者 shell 环境，作业脚本必须先 `unset PYTHONPATH` 再 source，
  否则 `~/lib/PyQuda-master`（0.3.2）会在计算节点上重新遮蔽 wheel。
- 固定精度 QUDA 开启 Clover reconstruct 时，严格零 Clover 项（如全单位 gauge）
  会触发 `max_element appears unset`；Clover 数值门必须使用非退化规范场。

### 精度位：QUDA_PRECISION=12 与 PyQUDA 默认 HALF 冲突

`QUDA_PRECISION` 是位掩码（quarter=1/half=2/single=4/double=8）。仓库内 QUDA 树都是
**12 = single+double（无 half）**，而 PyQUDA 0.10.54 的默认 `"invert"` 精度组把
sloppy / precondition 设为 `HALF`，`loadGauge` 立即中止：

```text
ERROR: QUDA_PRECISION=12 does not enable 2 precision
```

`simple/quda_bistabcg.py` 因此在构造 Dirac 后把五个槽全部钉到 `QUDA_DOUBLE_PRECISION`
（与 complex128 host 数据一致），并显式设 `gauge_param.cpu_prec`——PyQUDA 用它决定
QDP 序 gauge 输入的元素类型。绕开驱动的自建脚本必须做同样的事。

换 `QUDA_PRECISION=14` 的树不是可行替代：本机唯一 14 位树是 QUDA develop 分支，
头文件与 PyQUDA 0.10.54 的 `.pxd` 不兼容（`QudaFermionSmearType is not a type
identifier`），Cython 编译直接失败。

实测（2026-12-01，A100-PCIE-40GB，`8^3x16`、`m=0.05`、`csw=1.160920226`、`atol=1e-6`）：
`status=PASS`、30 iterations、`true_residual=1.36e-07`、`solver_seconds=0.029`。
