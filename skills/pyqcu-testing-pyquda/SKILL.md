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

> **2026-12-15 更正（现行昆山生产入口解向量同基）**：原文已移入
> [`references/history-sections-2026.md`](references/history-sections-2026.md)
> 顶部；现行入口默认（不加 `--spin-transform`）可直接逐点比对
> （L24 raw point：c64 rel L2 2.60e-6、c128 2.69e-8）。本页历史章节只作历史记录。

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
- **`dirac.matMultiSrc(x)` 会原地覆写输入 `x`**（PyQUDA 0.10.54 + QUDA 1.1.0，
  2026-12-04 作业 74854639 实测：调用后 `sol.data` 改变，`invertMultiSrc` 本身不改源）。
  用 `matMultiSrc` 复核真残差时必须先克隆到独立 `MultiLatticeFermion`，否则随后保存/
  收缩的是被 matvec 破坏的场——perambulator 与 QCU 差 ~1e-2，而求解器自报残差仍 1e-9。
- **`invertMultiSrc` 对四个「满四旋量」RHS 不等价于四次 `invert`**（2026-12-04 作业
  74852669）。每个 RHS 只在单个 spin 分量非零时两者逐位一致（≤1.6e-15），但
  perambulator 必须喂 `S e_slot`（两个 0.707 分量），此时 `invertMultiSrc`
  的 slot 0 与 `dirac.invert(v[0])` 相差 **2.5e-1**，而单源路径与 torch 算符
  残差 1.3e-10。周期/反周期相位、κ 归一化都不改变这个结论。perambulator 的
  QUDA 后端因此对每个 slot 单独 `dirac.invert(v[slot])`，不要"优化"回多源求解。
- **随机 gauge 必须在 `pyquda.init` 之前生成**（2026-12-04 探针 74854271）。
  `generate_gauge_field` 内部虽 `torch.manual_seed`，但 HIP/torch 设备初始化后
  同一 seed 产出不同的场（maxabs 0.76）。QCU 后端不调用 `pyquda.init`，所以
  在 init 之后建场会让两侧解**不同的规范场**：perambulator 差 ~1%、求解器残差却
  完全正常，极难定位。此外建场张量要显式 `device="cpu"`（init 后默认设备可能是 HIP）。
- **rank → 坐标是 t-fastest（C order），不是 x-fastest**。PyQUDA 的默认 MPI map
  （`_defaultCoordFromRank`）与 `pyqcu.tools.give_grid_index` 都是 C order；
  单轴切分时两种约定一致，`[2,1,2,1]` 下会交换 rank 1/2 的 gauge slab
  （4 rank vs 1 rank 差 3.9e-3）。perambulator 驱动已改为 C order 并对
  `pyquda.getGridCoord()` / `give_grid_index()` 加断言。注意 C++ `LatticeSet`
  内部仍是 x-fastest，那是另一条代码路径。
- **Wilson 自旋基 S 必须作用在源上**（`S e_j`），解再乘 `S^T` 回 PyQCU 基。
  代数上 "解四个 q 基单位源再 `Σ_m S[m,j]` 组合" 等价，实测在 clover 算符上
  差 2.5e-1；直接旋转源的路径与 torch 解吻合 1.3e-10。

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

## L24×64 对照基线与"近奇异"陷阱（2026-12-02 实测）

### 输入

真实配置（`~/data`）：

```
beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime
  lattice 24×24×24×64, csw=1.160920226, reference_mass=-0.277
  gauge sha256 a49773fa3742d310f4ea162a932cf559253aeab708bac08a8dd1f6847df4294b
```

QUDA 侧驱动：`pyqcu/testing/quda/benchmark_quda_lime_mpi.py`

```bash
srun --mpi=pmix --ntasks=N \
  $PYQUDA_VENV/bin/python pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge <lime> --lat 24 24 24 64 --grid N 1 1 1 \
    --dtype c128 --solver bicgstab --tol 1e-8 --max-iter 2000 \
    --warmups 1 --repeats 2 --seed 2026 \
    $( ((N>1)) && echo --allow-shared-device )
```

### 单卡多 rank（AC9R 的 QOS 只给 1 块 DCU）

必须 `CUDA_VISIBLE_DEVICES=0` + `--allow-shared-device`。该开关把 rank→device
折叠进可见范围并置 `QUDA_ENABLE_MPS=1`，让本地 rank 分时共享同一张卡。
**阴性对照已验证**：2 rank 不加它时正确失败
（`local rank 1 exceeds 1 visible CUDA devices`），所以它不是绕过检查。

实测（`Z100SM`、`gfx906`、libquda 439208736 B、c128、L24×64）：

| rank | grid | 迭代 | 真残差 | solve wall | setup |
|---|---|---|---|---|---|
| 1 | `1 1 1 1` | 23 | 6.005e-09 | 0.630 s | 0.113 s |
| 2 | `2 1 1 1` | 23 | 6.005e-09 | 0.756 s | 0.286 s |
| 4 | `4 1 1 1` | 23 | 6.005e-09 | 0.707 s | 0.460 s |

**4 rank 解 vs 1 rank 解：`rel_diff = 4.027e-16`、`maxabs = 4.441e-15`**（机器精度一致）。
所以"不同 rank 数导致解不同"是伪问题；sha256 不同只反映浮点累加顺序。
4 rank 峰值设备内存 940.5 MiB。

### ⚠️ 陷阱：`mass=-0.277` 让算符近奇异，不能用来判"实现是否一致"

与 `skills/pyqcu-solver/SKILL.md` 的 §176 是同一问题，在跨实现对照里
**表现为"看起来像实现不一致"**：

```
kappa = 1/(2*(mass+4)) = 0.1343003，比 kappa_c = 1/8 高 +7.44%
cos p_x = 1/(2*kappa) - 3 = 0.723000  ->  |cos p_x| <= 1
=> 实数动量 p_x = 0.7627 处存在精确零模，Schur 补奇异
```

实测（gauge/RHS/kappa/csw 全部逐项 sha256 核对相同）：

| 项 | QUDA | PyQCU |
|---|---|---|
| 迭代数 | 23 | 47 |
| 真残差 | 6.005e-09 | 7.626e-09 |
| 解范数 | 5995.03 | 5995.20（比值 1.000028） |
| 解向量 rel_diff | — | **0.7316** |
| 缩放后 rel_diff | — | 0.6809 |

两侧都"收敛"、范数与时空剖面吻合（t/x 剖面差 <0.3%），但逐点解差 73%。
这是**奇异算符上解不唯一**的签名，**不是实现缺陷**。

**判据**：跨实现做**正确性**对照时 `mass` 必须落在 `κ < κ_c`，
例如 `mass=+0.1` → `κ = 0.121951 < 0.125`（非奇异）。
`mass=-0.277`/`mass=-0.2770` 只适合**性能**对照（迭代数与墙钟），
不能用于**解向量**对照。

补充：`pyquda_solution_postscale = 2*kappa` 只在报告里记录、代码未应用；
解向量差异不是它造成的（范数比值 1.000028 已排除归一化）。

### 单卡多 rank 的两个必要条件（缺一即段错误）

实测三种组合（2 rank、`CUDA_VISIBLE_DEVICES=0`、1 块 DCU）：

| device 折叠 | `QUDA_ENABLE_MPS=1` | 结果 |
|---|---|---|
| 否（每 rank `set_device(local_rank)`） | 否 | **段错误 rc=139**（`ompi`/QUDA 在 rank 1 越界） |
| 否 | 是 | **段错误 rc=139**（只设 MPS 不够） |
| **是（`local_rank % device_count`）** | **是** | **PASS**，1/2/4 rank 解一致到 4.03e-16 |

所以正确做法是两件事同时做，这正是
`benchmark_quda_lime_mpi.py::_configure_cuda_device(..., allow_shared_device=True)` 的实现：
折叠 `effective_device = local_rank % device_count`（全为 0），并置 `QUDA_ENABLE_MPS=1`
（必须在 `import pyquda` 之前），然后 `cuda.set_device(effective_device)`。

只设 `QUDA_ENABLE_MPS=1` 而不折叠 device 仍然是段错误——这是容易踩的坑。

## PyQUDA host dtype 契约：gauge/fermion host 侧必须 complex128，c64 只能体现在 `cuda_prec`

**一句话**：`--dtype c64` 改的只能是 `QudaGaugeParam/QudaInvertParam.cuda_prec`（设备精度）；
host 侧 staging 数组必须恒为 `complex128`。任何"把 host 数组降成 complex64 让 QUDA 看得更准"
的写法都是错的，QUDA 会直接拒绝指针。

### 症状

`benchmark_quda_lime_mpi.py --dtype c64` 在 `gauge_load_setup` 阶段失败（c128 同参数 PASS）：

```text
File "pyquda/src/quda.pyx", line 3260, in pyquda.quda.loadGaugeQuda
File "pyquda_comm/src/pointer.pyx", line 98, in pyquda_comm.pointer._NDArray.__cinit__
ValueError: _NDArray: untyped ndarray has unexpected dtype=<c8
```

调用链是 `CloverWilsonDirac.loadGauge -> general.loadClover -> loadGaugeQuda(gauge_in.data_ptrs) -> _NDArray(h_gauge, 2)`。
注意崩在 **gauge** 上：`QudaGaugeParam.cpu_prec` 决定 QDP 序 host gauge 的元素类型，所以
c64 先炸的是 gauge，不是 fermion。

### 根因（源码证据）

1. `pyquda_comm/src/pointer.pyx:91-98` —— `_NDArray.__cinit__` 只在**显式给了 ndim 且与
   `ndarray.ndim` 相等**时跳过 dtype 白名单；`pyquda/src/quda.in.pyx` 的所有
   `loadGaugeQuda/saveGaugeQuda/invertQuda/loadCloverQuda` 都用 `_NDArray(x, N)` 帮定 ndim，
   因此必然走这条检查，只有 `<i4` / `<f8` / `<c16` 三种能过：
   ```python
   elif dtype != "<i4" and dtype != "<f8" and dtype != "<c16":
       raise ValueError(f"_NDArray: untyped ndarray has unexpected dtype={dtype}")
   ```
   `<c8` 是硬拒绝，不是 warning。同理 `ndarrayPointer(..., as_void=False)`（`pointer.pyx:161-168`）
   也只映射这三种 dtype。
2. `pyquda/dirac/general.py:85` —— `precision_cpu = QudaPrecision.QUDA_DOUBLE_PRECISION` 是模块级
   常量；`setPrecisionParam()`（`general.py:195,203`）无条件把它写进
   `gauge_param.cpu_prec` 与 `invert_param.cpu_prec`。PyQUDA **从不**把 host 精度跟着
   `cuda_prec` 降。
3. `pyquda_comm/field.py:368-377` —— `BaseField._setField()` 用 `_field_shape_dtype()` 固定
   `field_dtype = "<c16"`（`_field_shape_dtype(..., use_fp32=False)`），再由
   `arrayDType(field_dtype, backend)` 决定 `torch.complex128`。所以 `LatticeGauge` /
   `LatticeFermion` 的 `.data` 本身就是 complex128 容器；传进来的 complex64 数组在
   `_initData -> arrayAsContiguous(value.reshape(...))` 里不会升级 dtype（`arrayAsContiguous`
   只保证连续，不做类型转换），complex64 会一路活到指针构造。
4. host 与 device 的确分离：`LatticeGauge`/`LatticeFermion` 构造器签名是
   `(latt_info, L5, value)` / `(latt_info, value)`，**没有 dtype 参数**，取值域是后端数组的
   属性；`cuda_prec` 是后来在 `Dirac.setPrecision(cuda=...)` 里单独设的
   （`pyquda/dirac/abstract.py:109-125`）。QUDA 侧 `loadGaugeQuda`
   （`quda/lib/interface_quda.cpp:672`，host 字段造在 :681）用
   `GaugeFieldParam(*param, h_gauge)` 造 host 字段，
   走 `LatticeFieldParam(const QudaGaugeParam&)`（`quda/include/lattice_field.h:129-132`）
   取 `precision = param.cpu_prec`；设备侧才 `gauge_param.setPrecision(param->cuda_prec, true)`
   （`interface_quda.cpp:734`）。fermion 同理：`solve()` 里
   `ColorSpinorParam cpuParam(hp_b[0], param, ...)` 用 `inv_param.cpu_prec`
   （`quda/lib/solve.cpp`），设备字段才用 `cuda_prec`。
   → **host 必须 c128，设备可以 c64，两者各自独立设置。**

### 修复点

`pyqcu/testing/quda/benchmark_quda_lime_mpi.py`：

- `_build_fields()`（:1077-1088）：删掉 `field_dtype = np.dtype(local_rhs.dtype)` 与两处
  `.astype(field_dtype, copy=False)`，even/odd 之后恒为 `complex128`。
  原先那句注释"restore the requested c64/c128 storage dtype before QUDA sees the pointers"
  正是 bug 本身。
- `_build_dirac()`（:1187-1204）：不再用 `device_precision` 覆盖 `gauge_param.cpu_prec`；
  改为断言 PyQUDA 给的是 `QUDA_DOUBLE_PRECISION` 并显式钉住 `gauge_param.cpu_prec` 与
  `invert_param.cpu_prec`。c64 只出现在 `setPrecision(cuda=sloppy=refinement_sloppy=
  precondition=eigensolver=QUDA_SINGLE_PRECISION)`。
- c128 走同一段代码，取值本来就是 `QUDA_DOUBLE_PRECISION`，所以逐位不变（见下表回归）。

**回归注意**：`pyqcu/testing/quda/test_benchmark_quda_lime_mpi.py::test_build_fields_restores_requested_storage_dtype`
（:125-164）断言 `_build_fields` 对 `local_rhs=complex64` 返回 complex64 字段——这条断言
**固化了旧的错误契约**，修复后必然失败，必须按新契约改为"输入 c64/c128 均返回 complex128"。

### 实测（2026-12-02，AC9R `Z100SM`/`gfx906`，L24×64，1 rank，`--grid 1 1 1 1`）

同一 LIME（sha256 `a49773fa…`）、同一 seed 2026、`--solver bicgstab`：

| dtype | tol | 迭代 | 真残差 | solve wall | setup | status |
|---|---|---|---|---|---|---|
| c64 | 1e-6（默认） | 18 | 3.916e-07 | 0.192 s | 0.123 s | PASS |
| c64 | 1e-5 | 14 | 8.214e-06 | 0.163 s | 0.124 s | PASS |
| c64 | 1e-8 | 2000（打满） | 8.107e-08 | 18.077 s | — | **FAIL**（`exceeds tol`，单精度地板） |
| c128 | 1e-8 | 23 | 6.005e-09 | 0.631 s | 0.114 s | PASS |

- **c64 无法达到 1e-8**：`--tol 1e-8 --max-iter 2000` 打满 2000 次迭代后真残差仍停在
  `8.107e-08`，报告判 `FAIL`（`steady sample 0 true_res 8.10730758e-08 exceeds tol 1e-08`）。
  这是 `QUDA_SINGLE_PRECISION` 的 ε 地板，不是实现缺陷。c64 的 tol 必须给到
  ≥1e-6；把 c128 的 `--tol 1e-8` 直接套给 c64 会得到"打满 max-iter 的 FAIL"。
- 报告里 `parameter_contract` 是判据：c64 必须是
  `cpu_precision=QUDA_DOUBLE_PRECISION` + `cuda_precision=QUDA_SINGLE_PRECISION`；
  若两个字段相同（都 SINGLE），说明修复被回退，指针会再次被 `_NDArray` 拒绝。
- 设备精度与 host 精度分离后，c64 的 layout 与 c128 完全一致：
  `parity_gauge_shape=[4,2,64,24,24,12,3,3]`、`parity_rhs_shape=[2,64,24,24,12,4,3]`
  （`12 = 24/2` 是 x 方向 even/odd 切分，不是 dtype 引起的）。

### c128 逐位回归（同一 CLI，改前作业 74767831 / 改后作业 74770676）

| 字段 | 改前 | 改后 |
|---|---|---|
| `cpu_precision` | `QUDA_DOUBLE_PRECISION` | 同 |
| `cuda_precision` | `QUDA_DOUBLE_PRECISION` | 同 |
| `iterations_by_rank`（warmup / steady×2） | `[23]` | `[23]` |
| `true_res_by_rank` | `6.00500919612873e-09` | 同（逐位） |
| `layout`（gauge/rhs、qdp/parity 四组 shape） | 见上 | 同 |
| `gauge_load_setup` | 0.1132 s | 0.1138 s |

稳态 wall 0.6326 s vs 0.6323 s（±0.05%，噪声）。**改动对 c128 路径零影响。**


### AC9R corrected aligned best-config + 满血 tuned QUDA 同实例对照（2026-12-17 PM，主数据）

> **⚠ 2026-12-17 / 2026-12-17 PM 两次严重口径错误警示**：
> 第一轮旧 AC9R 6 格矩阵把 **small-E 固定配置**（`mg_fgmres_mr_p2m12_E{1,2}`，
> 非 `mg_best` E20 + `--tune-solver`）当最佳 MG，QUDA 全是 **tune-off**
> （`QUDA_ENABLE_TUNING=0`）；第二轮 aligned 数据又有四项严重错误：
> (1) **`--max-iter 1000` 太低**（大量行在 1000 上限/边界未收敛）；
> (2) **qcu-mg 只给 `best` 名称，不给具体配置**；
> (3) **`qcu_mg_smallE_*` 是假 MG，已彻底剔除**；
> (4) **汇总缺独立真最终残差与真最终迭代次数**（且共享 native log 造成迭代聚合
> 污染）。纠正后协议：`--max-iter 5000`；solver target c64 5e-7 / c128 5e-9，
> 严格 gate c64 1e-6 / c128 1e-8（QCU `--atol` vs `--acceptance-atol`；QUDA
> `--solve-tol` vs `--tol`）；每 arm 独立 `QCU_LOG_DIR`；矩阵仅 10 个有效 arm
> （13 cell ×10=130 行），每行/汇总必须给 `true_final_residual`、
> `final_iterations`（+median/per-solve）以及 qcu-mg 完整配置
> (`outer/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/cmi/ctol/restart/batch/coarse_c64/fine64/tune winner`)。
> 旧 aligned 数据仅历史保留。主数据见 `logs/v202612172050.txt` 与 aligned 工作簿 v3（v2 日志：`logs/v202612170959.txt`）：
> - **⚠ 第三次严重错误（2026-12-17 晚）**：v2 `qcu_mg_best_*` **in-run** 行作废：
>   null builder 的 `clover_odd_inv=clover_even_inv` 别名被默认 symmetric
>   BiCGStab 当 A_oo^{-1}，粗空间垃圾→FGMRES-GATE 关闭（~0.90），mu8/10
>   1600–1900 it/8–9 s，tuner 被迫选 mu35 4.28 s；同库显式历史 cache 51 it/
>   1.943 s。修复：`multigrid.cu` null builder 强制 `SYMMETRIC=0/EVEN=0`；
>   `lattice_clover_bistabcg.h` alias fail-closed；v3 重测见
>   `logs/v202612172050.txt`。发布前必须 `gate_events==0/gate_disabled=False`
>   + 显式 cache 对照；mu35 胜出/门控关闭/数千迭代不得发布。
> - cuda-qcu MG = `mg_best`：`--dof 12 20`、`--mg-grid 4 4 4 4`、`--nv-iters 3`、
>   FGMRES+MR、`--mu-pre 0 --mu-post 20`、`--coarse-max-iter 8
>   --coarse-tol-factor 1e9 --restart 5`、in-run、`--tune-solver`（保留全部 11
>   候选）；c128 L24/L32 加 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`，L48
>   c128 仅 coarse-c64（16GB DCU 边界），L48 mg_best 需 `--build-batch-size 1`
>   （batch4/2 VMFault 失败证据保留）。
> - QUDA = `~/quda-build/quda-install-full/lib/libquda.so`（sha256
>   `0ef07a60…`）+ `QUDA_ENABLE_TUNING=1` + benchmark `--quda-tuning`
>   （`pyquda.init(enable_tuning=True)`、warmup≥1，首轮 warmup 完成/加载
>   autotune，steady 为 post-tune），保留 tunecache.tsv 与日志；65/65 QUDA 臂
>   报告 `tuning.enabled=true`、`parameter_contract.tuning_enabled=true`。
> - 同时保留 worker iteration parser 修复：`--tune-solver` 下按 winner outer
>   与最后 `warmup+repeat` 主求解解析；runner 每 arm 设置独立 `QCU_LOG_DIR`。
> - 纠正后结果（130 行，v3 修复后）：c64 qcu mg_best strict PASS **11/13**、QUDA tuned MG
>   **12/13**；c128 两边 **13/13**；matched 中 mg_best 快于 QUDA MG c64 **4/11**、
>   c128 **6/13**；全有效臂 qcu 更快 c64 **5/13**、c128 **6/13**；仅 8 行 c64
>   stout 非 strict PASS（如实保留）；65/65 QUDA 臂 tuning 证据保留。
> - 纠正后汇总：`docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx`
>   （00_README + 7 数据表；10 有效 arm、130 矩阵行、26 汇总行、286 tune 候选、
>   65 QUDA tuning 行）；`docs/kunshan_pyquda_pyqucu_benchmark.md` §6.10.1 与
>   `logs/v202612172050.txt` 给出逐 cell 数值、精确配置、`true_final_residual`、
>   `final_iterations` 与严格门结果。

## 详细历史记录（拆分）

长篇逐项历史与验证记录见 [`references/history-sections-2026.md`](references/history-sections-2026.md)。
