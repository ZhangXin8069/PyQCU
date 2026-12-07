# 边界相位并入 `pyqcu.test`：实现核实与设计

只读调查产出。**未修改任何源码**（除本文件）。行号于 2026-12-04 在当前工作树逐条核对。

> **2026-12-04 更新注记**：本文主体是 2026-12-02 的只读调查。此后已实测确认：
> 正式 `quda/solve/bistabcg` 与 `quda/dslash/wilson` 的 c128/c64 全部 PASS；
> `wilson_dslash_t_recv` 的 `negate_vals` 已由 `01f59ac0` 修复；当前 checkout 的
> KUPL `libqcu.so` 可加载；`_lattice_info` 已支持 `t_boundary`；PyQUDA venv 已装
> `pyquda_utils 0.10.54.post0`。下文保留 12-02 的时点证据与推断，并在对应条目后标注更新。

---

## 0. 结论摘要

| # | 结论 |
|---|---|
| 1 | **`params` 的真实长度是 66，不是 58。** `_PARAMS_SIZE_ = 58` 是**公开 ABI 长度**（Python 侧 `int32[58]`，有效索引 `0..57`），而 C++ 内部 `host_params[_HOP_PARAMS_SIZE_]` 与 5 个 `device_params*` 全部按 `_HOP_PARAMS_SIZE_ = 58 + 8 = 66` 分配。 |
| 2 | **`params[58]` 在设备侧不越界**，因为内核读到的是 66-int 缓冲区。但 `hop sign` 存在 `params[58..65]`，**确实越过了公开的 `int32[58]` ABI**——只有 58 个 int 的调用方（`multigrid.cu:2634`、`apply_multigrid_strict.cu:2287`）若被送进 `HopPhase=true` 内核就会越界读。当前没有这条路径（两者都写死 `HopPhase=false`），属于**潜在**缺陷而非现行 bug。 |
| 3 | **CUDA/DCU 端边界相位已完整实现**（单 rank 快路径 + 16 个多 rank `_recv` 分派点），但 **`wilson_dslash_t_recv` 的后向分支有真实符号 bug**：`negate_vals` 被错放进 `for (c0...)` 循环体内，导致 12 个分量里 5 个（0/2/4/7/10）符号错误。**2026-12-04 更新：已由 `01f59ac0` 修复（移到 `for` 之前），CUDA 多 rank t 方向 2 rank 实测 PASS（2r vs 1r `5.24e-8–5.27e-8`）；x/y/z、c128、4 rank 未测。** |
| 4 | **KUPL 端已实现**（`VectorView::sign`，`boundary_hop_sign()`），但唯一生效入口是环境变量 `KUPL_BOUNDARY_PHASE`；`set_ptrs[81..84]` 通道 INACTIVE。 |
| 5 | **torch 端部分实现**：`give_wilson` / `give_hopping_plus` / `give_hopping_minus` 支持 `boundary_phase`/`t_boundary`（按 QUDA 做法乘在 link 上）；但 `give_wilson_eo` / `give_wilson_oe` **不支持**，而后者正是 `pyqcu.test` 所有 compact-parity 参考算符的入口。 |
| 6 | **`p_t = -1` 与 QUDA `t_boundary = -1` 是同一定义**（都等价于「全局最后时间片的 `U_t` 乘 -1」，只作用时间方向、只作用全局边界）。但**不能直接拿 `pyqcu.test` 的 compact-parity 参考去比 QUDA**，因为该参考走 `give_wilson_eo/oe`，那里没有相位。 |

**还有两个必须先修/先钉住才能上线测试的缺陷**（详见 D）：

- **D.1 高**：`wilson_dslash_t_recv` 的 `negate_vals` 位置错（`wilson_dslash.cu:1395-1397` 在 `for` 循环体内）。修法是把 3 行搬到 `get_recv` 之后、`for` 之前。**不修就上线，`grid_t ≥ 2` 的相位测试必红。**（2026-12-04 更新：已按此修法由 `01f59ac0` 修复；条目保留为 12-02 时点记录。）
- **D.2 高**：`HopPhase=true` 只对 66-int 缓冲区安全；`multigrid.cu:2687-2695` 与 `apply_multigrid_strict.cu:2287/2296-2304` 只有 58 int，靠"写死 `HopPhase=false`"侥幸安全，无任何断言保护。

---

## A. 三端边界相位实现状态（源码行号 + 是否支持）

### A.1 `params` 数组真实长度 —— 这是本任务最关键的核实项

**问题**：`params` 是 `int32[58]`，而 `hop sign` 写在 `params[58..65]`，是否越界？

**答**：取决于看哪一份 `params`。存在**两个不同长度的 params 块**：

| 对象 | 声明位置 | 长度 | 有效索引 |
|---|---|---|---|
| Python 公开张量 | `pyqcu/cuda/define.py:200-201` `params = torch.Tensor([0]*_PARAMS_SIZE_)`，`_PARAMS_SIZE_ = 58`（`define.py:111`） | **58** | `0..57` |
| C++ `LatticeSet::host_params` | `cpp/cuda/qcu/include/lattice_set.h:43` `int host_params[_HOP_PARAMS_SIZE_];` | **66** | `0..65` |
| C++ 5 个 `device_params*` | `lattice_set.h:366-375` `cudaMallocAsync(..., _HOP_PARAMS_SIZE_ * sizeof(int), ...)` | **66** | `0..65` |

宏定义（`cpp/cuda/qcu/include/define.h`）：

```c
#define _PARAMS_SIZE_ 58                 // :144
#define _HOP_SIGN_BASE_ 58               // :159
#define _HOP_SIGN_COUNT_ 8               // :160
#define _HOP_PARAMS_SIZE_ (_PARAMS_SIZE_ + _HOP_SIGN_COUNT_)   // :163  == 66
```

因此：

- **`params[58]` 在设备侧不越界**——内核拿到的是 66-int 缓冲区，`params[58..65]` 全在界内。
- **但它越过了公开 ABI**：Python 传的只有 232 字节（58×4），C++ 的 `give()` 从这 232 字节只拷 `0..57`（`lattice_set.h:69-71`），`58..65` 由 C++ 自己清零后重算（`lattice_set.h:76-78`、`:122-124`）。**Python 无法读也无法写这 8 个槽** —— 相位只能靠环境变量激活。
- **`_PARAMS_SIZE_` 是长度上限而非索引上限**这一点已被 `define.h:157-158` 的注释明确写入设计意图（"the public params block has no free slot (**57 is the last**)"）。所以文档/任务书里写 "params[58]" 的措辞是**指追加区起点**，不是"第 58 个可用槽"。

**潜在越界路径（当前不可达，但必须记录）**：两处只分配 58 个 int 的 params 缓冲区——

| 位置 | 分配 | 送进的 kernel |
|---|---|---|
| `cpp/cuda/qcu/src/multigrid.cu:2687-2695` | `device_params_other/target` = `_PARAMS_SIZE_ * sizeof(int)` = 232 B | `multigrid.cu:2763`、`:2784` 写死 `wilson_dslash<T, false, false>` |
| `cpp/cuda/qcu/src/apply_multigrid_strict.cu:2287`、`:2296-2304` | `std::vector<int> params(_PARAMS_SIZE_, 0)` + `cudaMallocAsync(..., _PARAMS_SIZE_*sizeof(int), ...)` | `:2396` 写死 `wilson_dslash<T, false, false>` |

两者都显式实例化 `HopPhase = false`（该模板分支里 `hop_*` 是字面 `1`，编译器根本不生成 `params[58..65]` 的读），所以**当前不越界**。但这两个缓冲区一旦改成分派式，就会读越界 32 字节。这是一个**必须在并入测试前钉住的约束**：`HopPhase = true` 只允许配 `_HOP_PARAMS_SIZE_` 缓冲区。

### A.2 CUDA / DCU 端：**已完整实现**

| 项 | 位置 | 内容 |
|---|---|---|
| `hop_signs_trivial()` | `cpp/cuda/qcu/include/boundary_phase.h:151` | 见下 |
| `back_at_edge` / `forward_at_edge` | `boundary_phase.h:129` / `:130` | `grid[dim]==1 \|\| coord[dim]==0` / `grid[dim]==1 \|\| coord[dim]==last` |
| `value`（$\pm1$） | `boundary_phase.h:131` | `phase[dim] < 0 ? -1 : 1` |
| 两个写入 `params[58+2dim+{0,1}]` | `boundary_phase.h:132-135` | |
| `normalise_boundary_phase` | `boundary_phase.h:50` | 只接受 `0/±1`，其余抛 `runtime_error` |
| `read_boundary_phase_env` | `boundary_phase.h:67` | 读 `QCU_BOUNDARY_PHASE="p_x,p_y,p_z,p_t"` |
| `decode_grid_coordinate` | `boundary_phase.h:99` | 与 `lattice_set.h:195-200` 的 `grid_index_1dim` 同一解码 |
| `set_periodic_hop_signs` | `boundary_phase.h:142` | **零调用点**（见 D.3） |

`hop_signs_trivial()` 全文（`:151-158`）：

```cpp
inline bool hop_signs_trivial(const int params[_HOP_PARAMS_SIZE_]) {
  for (int i = 0; i < _HOP_SIGN_COUNT_; ++i) {
    if (params[_HOP_SIGN_BASE_ + i] < 0) {   // 只看 "< 0"
      return false;
    }
  }
  return true;
}
```

内核侧（**对 src 取负、U 不动**）：

| 方向 | hop sign 读取 | U 索引（=源码行） | ψ 索引 | 后向取负 | 前向取负 |
|---|---|---|---|---|---|
| x | `wilson_dslash.cu:42-43` | `:74`（`move`偏移）/ `:102`（无 move） | `:76` / `:104` | `:78-80` | `:106-108` |
| y | `:44-45` | `:134` / `:162` | `:136` / `:164` | `:138-140` | `:166-168` |
| z | `:46-47` | `:194` / `:222` | `:196` / `:224` | `:198-200` | `:226-228` |
| t | `:48-49` | `:254` / `:282` | `:256` / `:284` | `:258-260` | `:286-288` |

取负一律是 `negate_vals(src, _LAT_SC_)`（12 个复分量），`U` 数据**从不被修改** —— 已逐行确认，与 `docs/boundary_phase.md` §4.2 一致。

分派点：

- 单 rank 快路径：`cpp/cuda/qcu/include/lattice_wilson_dslash.h:389`（`if (qcu::hop_signs_trivial(...))`）→ `:390`（`HopPhase=false`）/ `:394`（`HopPhase=true`）。
- 多 rank：`launch_wilson_recv<T>(phase, dim, ...)`（`wilson_dslash.h:73`，内部 `_QCU_LAUNCH_RECV_` 宏在 `:96-115` 分派）。**16 个调用点**已核实（`grep -c "launch_wilson_recv<T>(" == 16`）：

| 路径组 | 行号（x / y / z / t） |
|---|---|
| `run_mpi_non_block`（`:18`）no-comm | `110 / 144 / 178 / 212` |
| `run_mpi_non_block`（`:18`）MPI recv | `304 / 311 / 318 / 325` |
| `run_mpi`（`:346`）no-comm | `523 / 557 / 591 / 625` |
| `run_mpi`（`:346`）MPI recv | `706 / 713 / 720 / 727` |

`phase` 计算点：`:30`（`run_mpi_non_block`）与 `:411`（`run_mpi`），表达式均为 `!qcu::hop_signs_trivial(set_ptr->host_params)`。

**`_recv` 内核的相位施加位置**（`wilson_dslash.cu:736-737 / 941-942 / 1147-1148 / 1359-1360`）：

| 方向 | 后向 negate 行 | 前向 negate 行 |
|---|---|---|
| x | `:767-769` | `:795-797` |
| y | `:972-974` | `:1001-1003` |
| z | `:1178-1180` | `:1207-1209` |
| **t** | **`:1395-1397`** ← **位置错误** | `:1425-1427` |

#### A.2.1 ⚠️ 发现的真实 bug：`wilson_dslash_t_recv` 后向分支

`cpp/cuda/qcu/src/wilson_dslash.cu:1393-1401` 原文（`cat -A` 核过缩进）：

```cpp
    for (int c0 = 0; c0 < _LAT_C_; c0++) {
      dest[c0] += b_t_recv_vec[c0];
    if (hop_b_t < 0) {                             // ← 缩进暴露：在循环体内
      negate_vals(b_t_recv_vec, _LAT_HALF_SC_);
    }
      dest[c0 + _LAT_1C_] += b_t_recv_vec[c0 + _LAT_1C_];
      dest[c0 + _LAT_2C_] += b_t_recv_vec[c0].multi_none(dagger_val);
      dest[c0 + _LAT_3C_] += b_t_recv_vec[c0 + _LAT_1C_].multi_none(dagger_val);
    }
```

对照 x/y/z 三个方向的正确形态（`x` 在 `:767-769`）：

```cpp
    get_recv(b_x_recv_vec, origin_b_x_recv_vec, lat_xyzt / lat_x);
    if (hop_b_x < 0) {                     // ← 在 for 循环之外
      negate_vals(b_x_recv_vec, _LAT_HALF_SC_);
    }
    for (int c0 = 0; c0 < _LAT_C_; c0++) { ... }
```

**后果**：`negate_vals` 在 3 次迭代里反复翻转同一缓冲区（`-1, +1, -1`），且 `dest[c0]` 在第一次翻转**之前**就累加了未取负的值。逐分量推演（`_LAT_C_=3`、`_LAT_HALF_SC_=6`）：

| dest 分量 | 正确值 | 实际值 | |
|---|---|---|---|
| 0, 2, 4 | −v | **+v** | ❌ 符号错（3 个自旋-色分量） |
| 1, 3, 5 | −v | −v | ✅ |
| 6, 8, 9, 11 | −v | −v | ✅ |
| 7, 10 | −v | **+v** | ❌ 符号错 |

**12 个分量中 5 个（0/2/4/7/10）符号错误。** 前向分支 `:1425-1427` 是对的（在 for 之前）。

**引入 commit**：`git blame` 显示 `:1395-1397` 来自 `123d26b0 feat(native): stout smearing for KUPL, four-direction boundary phases for CUDA`（`b2ae80690` 提供原始循环体，相位三行是 `123d26b0` 新插的）。即**相位功能自身的实现引入了这个 bug**，不是原有代码。

**影响面**：该分支只在**多 rank 且本 rank 位于时间方向全局下边界**（`coord[T]==0`）且 `p_t=-1` 时进入。因此：
- 单 rank 快路径（`run_mpi` 的 `if (single_rank)`，`lattice_wilson_dslash.h:383-399`）**不经过** `_recv`，不受影响；
- 多 rank `grid_t >= 2` 且 `coord[T]==0` 的 rank 会算错。

**这正是任务里"单 rank vs 多 rank 一致"判据要抓的那类错误**，而且它比"halo 乘了 p_μ"更隐蔽——它只错一个方向的、只错下边界 rank 的、只错 5/12 个分量。

### A.3 KUPL 端：**已实现**（入口受限）

| 项 | 位置 |
|---|---|
| `boundary_phase` 字段 | `cpp/kupl/qcu/include/kupl/lattice_geometry.h:30`（`{{1,1,1,1}}`） |
| `boundary_phase_trivial()` | `:175-181`，判据是 **`!= 1`**（与 CUDA 的 `< 0` 不同，见 D.4） |
| `spatial_phase_trivial()` | `:186-193` |
| `phase_sign(dim)` | `:198` |
| `VectorView::sign` + `operator[]` 取负 | `:215-231`（`sign < 0 ? -value : value`，`:229`） |
| `read_boundary_phase()` 三档优先级 | `cpp/kupl/qcu/src/lattice_geometry.cpp:36-78`（`set_ptrs[81..84]` → 环境变量 → 全 +1） |
| `make_geometry()` 调用 | `:97` `geometry.boundary_phase = read_boundary_phase(set_ptrs);` |
| `boundary_hop_sign()` | `cpp/kupl/qcu/src/lattice_wilson_dslash.cpp:1344-1351` |
| `source_at_delta()` 写入 `view.sign` | `:1354`（`hop_sign` 初值 `:1359`）、本地 `:1394`、halo `:1418` |
| 消费点 `view.sign` → `operator[]` | `:926-928`（`forward` / `backward`） |

**是否支持**：✅ 语义完整。**但两个入口都受限**：

1. `set_ptrs[81..84]` 通道 **INACTIVE**：唯一调用点是 `cpp/kupl/qcu/src/backend.cpp:34` 的 `geometry_ = make_geometry(params);` —— 不传 `set_ptrs`，于是 `make_geometry` 的第二参数取默认 `nullptr`（`lattice_geometry.h:244-245`），`lattice_geometry.cpp:39` 的 `if (set_ptrs != nullptr)` 永不进入。
2. 所以**唯一生效入口是环境变量 `KUPL_BOUNDARY_PHASE`**。

**关键更正 vs `units.py:359-394` 的既有论证**：那段注释说 "`getenv` is read once per process (the geometry is cached)"。**这个前提是错的**：

- `make_geometry()`（`lattice_geometry.cpp:82`）**没有任何 `static`/`thread_local`/缓存**（已核）。
- `read_boundary_phase()` 每次构造都重新 `getenv`。
- 每次 `applyInitQcu` 都新建一个 `LatticeSet`：`apply_init.cpp:30-32` → `lattice_cpu.cpp:862-869` `register_lattice_set` → `:865` `make_lattice_set` → `:399-402` `create_lattice_set` → `std::make_shared<LatticeSet<Real>>(...)` → 构造函数 `backend.cpp:33` 调 `make_geometry(params)`。
- `applyEndQcu` 会 `erase_lattice_set`（`apply_end.cpp:19`），下一次 init 重建。

`pyqcu.test` 的 KUPL runner **每个操作都走一次 `applyInitQcu`/`applyEndQcu`**（`kupl_qcu.py:1354-1388` 的 `transaction()`）。所以**在同一进程内 `os.environ` 切换相位、紧接着开一个新 transaction，是能生效的**——`units.py` 里"必须在子进程里切换"的那条理由不成立。

### A.4 torch 端：**部分实现**（有关键缺口）

| 函数 | `boundary_phase`/`t_boundary` 支持 | 位置 |
|---|---|---|
| `normalize_boundary_phase` | ✅ 定义处 | `pyqcu/torch/dslash/_wilson.py:10-44` |
| `wrap_slice_is_global` | ✅ 全局边界判定 | `:63-78` |
| `apply_wrap_sign` | ✅ 切片乘 −1 | `:47-60` |
| `give_wilson` | ✅ | `:95`（签名）、`:127`（解析）、`:139-142`（乘在 `U_mu`/`U_dag_mu` 的末片） |
| `give_hopping_plus` | ✅ | `:324`（签名）；`:335-340`（乘在 `U_mu` 末片） |
| `give_hopping_minus` | ✅ | `:346`（签名）；`:365-370`（乘在 `U_dag_minus` 首片） |
| **`give_wilson_eo`** | ❌ **无此参数** | `:168-171` |
| **`give_wilson_oe`** | ❌ **无此参数** | `:246-249` |
| `hopping.__init__` | ✅ `boundary_phase=` / `t_boundary=` | `pyqcu/torch/dslash/_operator.py:43`、`:49-50` |
| `Dirac.__init__` | ✅ 透传 | `_operator.py:305`、`:320-322` |

**能不能设 `t_boundary=-1`？** —— **能，但只在全格点算符上**：

```python
from pyqcu.torch import dslash
dslash.give_wilson(src, U, kappa=..., t_boundary=-1)   # ✅ 生效
dslash.give_wilson_eo(src_o, U_eo, kappa=..., t_boundary=-1)  # ❌ TypeError
```

**这是本题最重要的可用性缺口**：`pyqcu.test` 里所有 compact-parity 参考算符都走 `give_wilson_eo/oe`：

- `cuda_qcu.py:1100-1106`：`_compact_wilson_reference` → `-dslash.give_wilson_eo/oe(...)`
- `kupl_qcu.py:1906-1908`：同一模式
- `native.py:2701-2702`：同一模式

所以**判据不能建立在现有 compact-parity 参考上**。要么补 `give_wilson_eo/oe` 的相位参数，要么判据改走全格点 `give_wilson`（后者已支持，零改动）。

**torch 侧相位施加位置**：乘在**最后一个切片的 link** 上（`_wilson.py:139-142` 的 `apply_wrap_sign(U_mu, ward, at_start=False)`），这与 CUDA 内核「乘在 src 上」**是实现不同、代数等价**（$\pm1$ 可交换）。`t_boundary` 与 `boundary_phase[3]` 冲突时抛错（`:40-42`），不是静默取一个。

---

## B. `p_t=-1` 与 QUDA `t_boundary=-1` 的语义对照

### B.1 QUDA 的准确语义

`refer/git-rep/quda` 子模块在本 checkout 是**空目录**，但 PyQUDA 0.10.54 已装在 `~/miniforge3/lib/python3.10/site-packages/pyquda`，其源码把 QUDA 的施加位置写清楚了：

**`pyquda/dirac/general.py:568-576`**

```python
def loadGauge(gauge: LatticeGauge, gauge_param: QudaGaugeParam):
    gauge_in = gauge.copy()
    if gauge_param.t_boundary == QudaTboundary.QUDA_ANTI_PERIODIC_T:
        gauge_in.setAntiPeriodicT()          # ← 改的是 GAUGE
    ...
    loadGaugeQuda(gauge_in.data_ptrs, gauge_param)
```

**`pyquda/dirac/general.py:263`**：`gauge_param.t_boundary = QudaTboundary(lattice.t_boundary)` —— 参数挂在 **`QudaGaugeParam`** 上，不是 `QudaInvertParam`。

**作用范围**：`QudaTboundary` 只有两个值（`QUDA_ANTI_PERIODIC_T=-1`、`QUDA_PERIODIC_T=+1`），**只描述时间方向**；空间方向恒为周期（QUDA 无原生四方向反周期，四方向 `boundary_phase[4]` 是 MILC 接口的约定，进 QUDA 后仍只映射到时间）。

**作用位置**：**link**，具体是「全局最后一个时间片的 `U_t` 乘 −1」，由 `setAntiPeriodicT()` 在**装载规范场时**执行——不是 kernel 里改回绕逻辑。

**多 rank**：`setAntiPeriodicT` 判定的是**全局**最后时间片，rank 内部 halo 交换保持周期。

### B.2 我们实现的 `p_t = -1`

| 面 | PyQCU | QUDA |
|---|---|---|
| 作用对象（物理） | **link**（`docs/boundary_phase.md` §4.1；有效 link $\tilde U = \sigma \cdot U$） | **link** |
| 作用对象（实现） | **src**（邻居旋量取负，`wilson_dslash.cu:78/106/...`）、**不改 U** | **U**（`setAntiPeriodicT()`，装场时改） |
| 具体位置 | 跨越**全局**边界的那个 hop | 全局最后时间片的 `U_t` |
| 方向数 | 4（x,y,z,t 各自独立） | 1（仅 t） |
| halo | 恒 `+1`（`back_at_edge`/`forward_at_edge` 只看全局边） | 恒周期（`isLastTimeSlice` 只看全局片） |
| 数学等价类 | $U_t(n)\big|_{\text{wrap}} \to p_t U_t$ | 同一个 |

### B.3 是否同一定义？

**是同一物理定义，但有一个必须钉死的约定差异：谁来乘那个 −1，以及乘在哪一侧的 hop 上。**

- 两边都归结为「全局最后时间片的 `U_t` 乘 −1」（$p_t=-1$ 时）。因为 $\pm1$ 可与 $U$ 交换、且 $\sigma^{-1}=\sigma$，「对 link 取负」与「对邻居旋量取负」给出**完全相同**的矩阵元。
- **因此 `p_t=-1` ≡ QUDA `t_boundary=-1`，可以逐元素对照。** 不存在符号反号、不存在厄米共轭差异、不存在作用位置差异（前向 vs 后向的 `U`/`ψ` 索引不对称是**两个实现都要处理**的同一件事：`docs/boundary_phase.md` §4.3 与 QUDA 的 `shifted` 分支一一对应）。

**但有三条会让人误判的坑**：

1. **torch 后端测的与 CUDA 内核测的不是同一条代码路径。** torch 乘在 link（跟 QUDA 一样），CUDA 乘在 src。两者代数等价**仅当** hop sign 的定义正确——这正是判据要分开抓的。
2. **`pyqcu.test` 的 compact-parity 参考算符不支持相位**（A.4）。若直接拿 `_compact_wilson_reference` 去比一个 `p_t=-1` 的 CUDA 结果，**必然误判**（参考是周期的）。
3. **Clover 路径不支持相位**。CUDA 的 `run_eo_clover`/`run_oe_clover`/`run_eo_dag_clover`/`run_oe_dag_clover`（`lattice_wilson_dslash.h:784 / 794 / 804 / 814`）写死 `wilson_dslash<T, true, false>`，即 `HopPhase=false`。所以 **Clover + 反周期在 CUDA 侧根本不存在**，QUDA 侧 `loadClover` 也刻意把 `t_boundary` 临时改成周期（`general.py:601` `gauge_param.t_boundary = QudaTboundary.QUDA_PERIODIC_T`，`:607` 再改回）。**两边的 Clover 都绕开了 t_boundary** —— 对照必须在纯 Wilson 算符上做。

---

## C. 并入方案设计

### C.1 新增 tier-0 tag

建议 **2 个**（不多加），都必须是 `_case(...)` + `policy.TIER0_RUNNERS` + `policy.RESIDUAL_GATES` + `selfcheck` 计数四处同步：

| tag | runner | kind | 覆盖对象 |
|---|---|---|---|
| `torch/dslash/boundary-phase` | `torch_qcu:run_dslash_boundary_phase` | `boundary_phase` | **参考侧语义**：`p_μ=+1` 逐位一致、`p_t=-1` 变化、解析判据、`p_μ` 只动全局边界、`U` 不变。跑在所有机器上（纯 torch，无库依赖）。 |
| `cuda/dslash/t-boundary` | `cuda_qcu:run_dslash_t_boundary` | `t_boundary` | **原生侧实现**：`QCU_BOUNDARY_PHASE` 激活、单/多 rank 一致、`U` 不变、单 rank vs 全格点参考。 |

**为什么不给 KUPL 加 tag（建议，非硬性）**：`units.py:377-380` 记录本 checkout 的 KUPL `libqcu.so` 加载失败（缺 `GLIBCXX_3.4.20`；**2026-12-04 更新：当前库可 `ctypes.CDLL` 加载，`strings` 含 `GLIBCXX_3.4.20`，该注释已是旧记录**）。给一个恒 `SKIP(kupl_library)` 的 tag 会把 tier-0 的"28 个 case 全绿"变成"29 个 case 里 1 个永远 skip"，收益为零。**但 `units.py:359-394` 那段"not a tier-0 case"的论证必须改写**——它的第 1 条理由（`getenv` 进程级一次、几何被缓存）已被证伪（A.3）。正确表述应是：**KUPL 相位可以在同一进程内通过 `os.environ` + 新 transaction 切换（几何每次 `applyInitQcu` 重建）；不建 tag 的理由是 `set_ptrs[81..84]` 通道仍是 INACTIVE（G5 已知缺口；2026-12-04 更新：当前 KUPL 库已可加载，库不可用已不再是理由）。** 建议把 KUPL 的覆盖放到 `cuda/dslash/t-boundary` 里以**可选观察键**形式给出（库不可用就不报该键），而不是新 tag。

**为什么不是 `*/dslash/boundary-phase` 两处对称加**：`cuda/` 侧的相位入口是**环境变量**，与 `torch/` 侧的 Python 参数是两条完全不同的激活路径；一个 tag 只能测一条。拆成"参考语义"+"原生实现"两个 tag，失败时能直接定位是哪一侧破了。

### C.2 判据设计（重点）

以下 P0..P7 按"能在多大程度上抓错"排序。每条都要在 `RESIDUAL_GATES` 里落成 `expect` 项。

#### P0（最强，必选）：`U` 数据在 dslash 前后逐位不变

```
gauge_before == gauge_after  (逐字节)
```

- **抓什么**：任何"把相位乘进存储的 `U`"的实现——包括看起来无害的 in-place `U_t[-1] *= -1`、以及"反正后面会 restore"的写法。
- **为什么强**：相位是**访问时施加**的语义（`docs/boundary_phase.md` §4.1）。一旦 `U` 被改，同一个 `U_mu(n)` 在周期与反周期下的字节就不同了，`pyqcu.test` 现有的所有 `gauge_before`/`gauge_after` 快照判据（如 `cuda_qcu.py:1539`）都会失效。
- **实现要点**：必须 `int(gauge.view(torch.uint8).sum())` 或 `torch.equal` 级的**逐位**比较，不能 `allclose`。
- 现有基础：`cuda_qcu.py:1539-1540` 已有 `gauge_before = inputs.gauge.clone()` 与 `_controls(...)` 快照模式，可直接复用。

#### P1（最强，抓"改 U 数据"这类错误实现）：规范协变性 $D[U^{\Omega}]\,(\Omega\psi) = \Omega(D[U]\psi)$

对随机 $\Omega(n)\in SU(3)$：

- $U_\mu(n) \to \Omega(n) U_\mu(n) \Omega^\dagger(n+\hat\mu)$
- $\psi(n) \to \Omega(n)\psi(n)$
- 则 `D[U'] ψ' == Ω · D[U] ψ` 必须成立。

**为什么这是抓"改 U 数据"的最强判据**：如果实现把相位乘进了 `U_t` 的存储，那么"$U_t$ 已在末片被乘 $-1$"这一事实会**与规范变换不可交换**——$\Omega$ 变换会被作用在一个已经被污染（既非原始 `U`、也非 $\tilde U$）的场上，协变性立刻破缺到一个可测的量级。相反，如果相位是访问时施加（乘在 src 或乘在读取到的 link 副本上），它与 $\Omega$ 完全解耦，协变性精确成立到机器精度。

- **门槛**：$c_{64}$ 下 `≤ 1e-5`；$c_{128}$ 下 `≤ 1e-12`。
- **实现成本**：需要 SU(3) 随机变换 + 4 个方向的 link 变换 + 两个场变换。`pyqcu/torch` 已有 `lattice`/`tools` 里的 SU(3) 生成与 `su3` 判定（`policy.RESIDUAL_GATES["lattice"]` 用到了 `su3`/`gamma_deviation`），可复用。
- **注意**：这条判据**必须**在 `U` 的全局末片上也有非平凡值，否则 `p_t=-1` 与周期跑出同一个数。设计上要**用随机规范场**（`gauge="random"`，`gauge_sigma=0.1`），不能用 `unit`。

#### P2（最强，抓分域错误）：单 rank vs 多 rank 一致

`s_μ` 只在**全局边界**为 `p_μ`，进程间 halo 恒 `+1`。若实现把 halo 也乘了 `p_μ`，多 rank 结果就与单 rank 不同。

- **判据**：同一 `lattice`、同一 `p=(1,1,1,-1)`、同一 gauge/source（用 mpi-h5py 广播成全局场再按域切分），比较
  - `1×1×1×1`（单 rank）的全局结果
  - `2×1×1×1`、`1×1×1×2`、`2×2×2×2` 各自 gather 回的全局结果
  - 要求 `relative_error ≤ atol`
- **为什么最强**：halo 相位错误只在 `G_μ ≥ 2` 时暴露，单 rank 测试**永远看不到**。反过来，如果一个实现在单 rank 上正确、在多 rank 上错误，唯一可能的原因就是 halo 与全局边界被混淆了。
- **`grid_t = 2` 特别重要**：这是唯一能触发 `coord[T]==0` rank 的 `t_recv` 后向分支的配置 —— 也就是 **A.2.1 那个 bug 的暴露条件**。所以这条判据必须带 `(1,1,1,2)` 与 `(2,2,2,2)` 两组。
- **AGENTS.md 要求**：多 rank 互通用 mpi-h5py（`pyqcu.tools.gridoooxyzt2hdf5oooxyzt` 等），不要用 `allgather` 手搓。

#### P3（强，抓快速路径回归）：`p_μ = +1` 时与无相位路径逐位一致

`hop_signs_trivial()` 为真 → `HopPhase=false` 内核 → 必须与引入相位前的代码**逐位**相同。

- **判据**：同一 gauge/source/kappa，分别用
  - `QCU_BOUNDARY_PHASE` 未设（或 `"1,1,1,1"`）
  - `QCU_BOUNDARY_PHASE="1,1,1,1"` 显式设置
  跑 dslash，要求两次输出 `torch.equal(...) is True`（不是 `allclose`）。
- **为什么必须逐位**：`hop_*` 是 `HopPhase ? params[...] : 1` 的三目表达式，`HopPhase=false` 时编译器必须消去整个分支。若某天有人把模板参数改成运行时 `bool`，性能回归不会体现在任何残差里，只会体现在这条判据上。`docs/boundary_phase.md` §6 把这条列为"硬约束"。
- **扩展（推荐）**：`c128` 下再跑一遍；`c64` 的逐位相等在编译器换 `-use_fast_math` 时会脆，`c128` 更稳。

#### P4（强，抓符号/位置错误）：与解析本征值对照

**先纠正任务书里的公式。** 任务书写的 `4 sin²((p_t + π)/L_t)` **量纲不对**：它的最小值（$p_t=0$）是 `4 sin²(π/16) = 0.15224`，而反周期 1D Laplacian 的正确最小值是 `4 sin²(π/(2L)) = 0.038429`（比值 3.96）。**正确公式**是

$$\lambda_k = 4\sin^2\!\Big(\frac{p_k}{2}\Big),\qquad p_k = \frac{(2k+1)\pi}{L},\ k=0,1,\dots$$

**已数值核实**（本机跑过，与 `docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md` §4.1 的表完全一致）：

| $L_t$ | $4\sin^2(\pi/2L)$ | 文档表 |
|---|---|---|
| 16 | 3.842944e-02 | 3.8429e-02 ✅ |
| 32 | 9.630547e-03 | 9.6305e-03 ✅ |
| 64 | 2.409088e-03 | 2.4091e-03 ✅ |
| 128 | 6.023626e-04 | 6.0236e-04 ✅ |

**对 Wilson 算符（而不是 Laplacian），有一个更好的 gamma-free 解析锚点**（本机已验证，$c_{64}$/精确到 `1e-12`）：

自由场、空间动量 $p=0$、时间动量 $p_t$：

$$D = A - iB\gamma_t,\quad A = 1-\kappa(6+2\cos p_t),\quad B = 2\kappa\sin p_t$$
$$D^\dagger D = A^2 + B^2 \quad(\text{两个手征性都相同})$$

$p_t = (2k+1)\pi/L_t$ 取 $k=0$ 给出反周期基态。**这个判据的价值**：它同时钉住 $A$ 的**符号**和 $B$ 的**大小**——而 A.2.1 那个 bug 恰好是 5/12 个分量的符号错，会让 $A^2+B^2$ 与解析值偏离一个 $O(1)$ 的量。

- **判据**：单位规范场 + 时间方向平面波源，测 $\|D\psi\|/\|\psi\|$，与 $\sqrt{A^2+B^2}$ 比，`atol` 按 dtype。
- **注意**：用单位规范场时 `U_t` 末片与内部相同，所以这条判据**只验证相位是否被施加**，不验证"只作用于全局边界"。后者由 P2/P5 负责。

#### P5（强，抓"相位作用范围"）：`p_μ` 只改全局末片那一层

- **判据**：固定 gauge/source，构造 `ψ` **只在时间方向某一个切片上非零**的源，分别取该切片 = `0`、`L_t/2`、`L_t-1`。
  - `t = L_t-1` 的源：`p_t=-1` 与 `p_t=+1` 的 `Dψ` 必须**不同**（它跨全局边界）；
  - `t = L_t/2`（远离边界）的源：两者必须**逐位相同**（内部 hop 不带相位）。
- **为什么强**：这是"相位只作用于全局边界，不作用于内部"的**直接、免参考**判据。任何"全局乘 −1"或"对整片 `U_t` 乘 −1"的错误实现都会让中间切片也改变。
- **多 rank 版**：把源放在 rank 边界相邻的两个切片上，验证 halo hop 不被乘相位——与 P2 互补，P2 看全局，P5 看局部。

#### P6（中，抓"相邻方向串扰"）：单方向相位隔离

- **判据**：$p_x=-1$（其余 +1）与 $p_y=-1$ 分别跑，比较 `Dψ`。若实现把方向索引算错（比如 `2*dim + ...` 写成了 `dim + ...`），两次结果会串。
- 成本极低（复用已有输入），建议与 P4 合并成一个 case。

#### P7（中，抓 API 误用）：非法相位必须抛错

- `QCU_BOUNDARY_PHASE="2,1,1,1"` → `normalise_boundary_phase` 抛 `std::runtime_error`（`boundary_phase.h:50-57`）
- `QCU_BOUNDARY_PHASE="1,1,1"` / `"1,1,1,-1,x"` → 抛错（`boundary_phase.h:76-91` 的格式检查）
- torch 侧：`t_boundary=-1` 与 `boundary_phase=(1,1,1,1)` 同时给 → `ValueError`（`_wilson.py:40-43`）
- **为什么重要**：`hop_signs_trivial()` 用 `< 0` 判断（`boundary_phase.h:153`），**任何非负值都当作周期**。所以写入侧的值域守门是唯一防线（`docs/boundary_phase.md` §6 已把这条列为隐含假设）。这条判据保证那个守门还活着。

#### 判据与"能抓什么"的对应表

| 判据 | 改 U 存储 | halo 乘相位 | 符号错 | 作用范围错 | 快速路径回归 | 方向串扰 |
|---|---|---|---|---|---|---|
| P0 `U` 不变 | ✅✅ | | | | | |
| P1 规范协变 | ✅✅ | ✅ | | ✅ | | |
| P2 单/多 rank | | ✅✅ | ✅ | ✅ | | |
| P3 `+1` 逐位 | | | | | ✅✅ | |
| P4 解析本征值 | | | ✅✅ | | | |
| P5 只改末片 | | | | ✅✅ | | |
| P6 方向隔离 | | | | | | ✅ |

**P1 与 P2 是不可替代的两个**：P1 抓"相位写进了 `U`"，P2 抓"halo 被乘了相位"。两者都不需要任何外部参考，因此**即使 QUDA 路线失败也照样成立**。

### C.3 QUDA 对照路线：三选一

#### (a) `pyqcu.test` 加 quda 后端 —— **已有基础设施；2026-12-04 起可用**

> **2026-12-04 实测**：正式 `quda/solve/bistabcg` 与 `quda/dslash/wilson` 的 c128/c64
> 全部 PASS（c128 solve `6.51e-9`/30 it、dslash `2.15e-16`；c64 solve `4.18e-5`/16 it、
> dslash `8.37e-7`）。AC9R 上正式 QUDA 用例直接在 batch step 运行，不套 `srun`。
> 以下 12-02 的 probe 记录保留为时点证据。

现状核实：

- `pyqcu/test/quda_qcu.py`（23 KB，2026-12-04：已 tracked）与 `pyqcu/test/_quda_child.py`（15 KB，2026-12-04：已 tracked）已在工作树里，是本会话并行推进的产物。
- `policy.TIER0_RUNNERS` 当前是 **28 项**（不是 26），已包含 `quda/solve/bistabcg`（`policy.py:588`）与 `quda/dslash/wilson`（`:589`）。
- `policy.BACKENDS = ("torch","cuda","kupl","quda")`（`:213`），`COMPUTE_BACKENDS` 仍是前三者（`:206`）。
- **`quda_qcu.probe()` 实测结果**（本机跑过）：

  ```
  available: False
  token:     quda_library
  reason:    import pyquda_utils failed: ModuleNotFoundError: No module named 'pyquda_utils'
  pyquda_version: 0.10.54
  ```

  即 `pyquda` 装了但 `pyquda_utils` 没装，且 `_quda_child.py` 依赖 `from pyquda_utils.core import LatticeInfo`（`:185`，探测点在 `:247-250`）。**2026-12-04 更新：PyQUDA venv（`/work/home/ac9rhm6bgh/quda-build/venv-torch`）已装 `PyQUDA-Utils 0.10.54.post0`；base miniforge 的 `python` 仍没有该模块，正式子进程继承 `sys.executable`，运行时须选对解释器。**
- `_quda_child.py:138-149` 的 `_lattice_info()` 在 12-02 **写死周期**：注释明说 "``t_boundary`` stays at its default ``+1``: PyQCU's tier-0 operator is periodic in time"。**2026-12-04 更新：已改为 `_lattice_info(lat, t_boundary=1.0)`，并把 `t_boundary` 烘焙进 `LatticeInfo`/`QudaGaugeParam`（`_quda_child.py:192-199`、`:236-268`）。父 runner `quda_qcu.run_dslash_wilson` 仍未暴露 `t_boundary` 形参，这仍是 TODO。**

**(a) 的改动清单**（12-02 设计；括号内为 2026-12-04 状态）：

1. `_quda_child.py`：`_lattice_info(lat, t_boundary=1)`；`_dslash`/`_solve` 的 request 里加 `"t_boundary"`；`LatticeInfo(list(lat), t_boundary=int(...))`。**（已完成）**
2. `quda_qcu.py`：`run_dslash_wilson` 加 `t_boundary` 形参并写进 request。**（未完成；父 runner 仍无此形参）**
3. `pyqcu.test` 需要一个新的 tag（如 `quda/dslash/t-boundary`）或给现有 `cuda/dslash/t-boundary` 加 `requires=("quda_library","quda_device")` 的可选分支。**（未做；正式 QUDA 两个用例已存在，t-boundary 子用例尚未新增）**
4. 依赖 `pyquda_utils` 安装 + 可见 GPU/DCU。**（`pyquda_utils` 已具备；设备仍需作业环境）**

#### (b) 产出解/场文件 + QUDA benchmark —— **不推荐**

- 需要一整套 `pyqcu.testing.quda`（不在 wheel 里，`AGENTS.md` 也要求跨后端走 `pyqcu.test`）。
- 场文件格式协商（h5 layout、parity split 在 x 还是 t）是主要成本，且这套转换已经**在 `quda_qcu.py` 里实现过一次**（`_quda_child.py` 的 `_evenodd_merge_x` / transpose 辅助）。重写一份是重复劳动。
- 若 (a) 的 `pyquda_utils` 缺失是长期状态，(b) 同样跑不起来（benchmark 也要 QUDA）。**（2026-12-04：该前提已不成立，`pyquda_utils` 已装。）**

#### (c) 不用 QUDA，用解析判据 —— **推荐**

**推荐 (c) 作为 tier-0 的判据基础，(a) 作为后续增强。**

理由：

1. **语义已经钉死了，不需要 QUDA 来定**（B.3）。`p_t=-1` ≡ `t_boundary=-1`，两边都是"全局末片 `U_t` 乘 −1"。既然语义唯一，就不必为了"定语义"而引入一个有安装依赖的外部库。
2. **P1（规范协变）与 P2（单/多 rank）都不需要外部参考**，而这两条恰好是最强的两条。QUDA 能提供的增量判据几乎没有——它只能验证"我的数对不对"，而 P4 的解析式已经给了 gamma-free 的精确锚点。
3. **(a) 在 12-02 实测不可用**：`pyquda_utils` 未安装（**2026-12-04 更新：已安装，见 §C.3(a)**）。把它设成 tier-0 的**必需**依赖会让新增 tag 恒 skip，等于没覆盖。
4. **(a) 与 P0/P1/P3 天然冲突**：QUDA 的相位**就是**乘在 `U` 上的（`setAntiPeriodicT()` 改 `gauge_in`）。拿一个"改 `U`"的参考去验证"必须不改 `U`"的判据，会在 P0 上直接对峙——**这正是任务书担心的"误判"**。P0 必须由 PyQCU 内部自洽性给出（dslash 前后快照），不能由 QUDA 给。
5. QUDA 对照的真正价值在 **Clover 与 solver**，而这两者在两边的 t_boundary 上都被绕开了（B.3 第 3 坑）——纯 Wilson 的 dslash 已由 P4 精确锚定。

**建议的落地路径**：

- **Phase 1（必做，零外部依赖）**：加 `torch/dslash/boundary-phase` + `cuda/dslash/t-boundary` 两个 tag，判据 P0/P1/P3/P4/P5/P6/P7。`cuda/` 侧通过 `os.environ["QCU_BOUNDARY_PHASE"]` 在**新 transaction 前**设置（`QcuRuntime.operation()` 每次 `applyInitQcu` 都重算 `fill_hop_signs()`，见 `lattice_set.h:112`、`:173`，因此**不需要子进程**）。
- **Phase 2（可选增强）**：等 `pyquda_utils` 可用后，给 `_quda_child.py` 加 `t_boundary` 参数，把 `quda/dslash/wilson` 的 `t_boundary=-1` 一路作为**交叉验证的额外观察键**（`quda_t_boundary_relative`），**不作为 gate**。理由：它依赖外部安装，而 P0/P1/P2 已经把最强的错误类别抓住了。**（2026-12-04 更新：`pyquda_utils` 与 child 的 `t_boundary` 都已具备；只差父 runner 暴露 `t_boundary` 形参。正式 QUDA 两个用例已 PASS，可直接作为交叉验证的基础。）**

---

## D. 风险与不确定项

### D.1 【高】`wilson_dslash_t_recv` 的符号 bug 必须先修，否则新 tag 一上线就红

> **2026-12-04 更新：已修复（`01f59ac0`）**。`negate_vals` 现在位于 `get_recv` 之后、
> `for` 之前；CUDA 多 rank t 方向 2 rank 实测 PASS（2r vs 1r `5.24e-8–5.27e-8`）。
> 下面保留 12-02 的源码推演作为历史记录。

- 位置：`cpp/cuda/qcu/src/wilson_dslash.cu:1395-1397`（在 `for` 循环体内，应在 `:1393` 之前）。
- 暴露条件：`grid_t ≥ 2` + 本 rank `coord[T]==0` + `p_t=-1`。
- **修复是 3 行搬移**：把 `if (hop_b_t < 0) { negate_vals(...); }` 移到 `get_recv(...)` 之后、`for` 之前，与 x/y/z 一致。
- **风险**：如果先加 tag 后修 bug，`cuda/dslash/t-boundary` 会在 `(1,1,1,2)` 配置上失败。设计上应该**先修再测**，或把该配置作为独立的"已知缺口"观察键先上线再转 gate。
- **不确定项**：我**没有运行** GPU 测试（见 E），所以这个 bug 是**源码 + 算术推演**得出的，未在硬件上观测到。293 个 `core.*` 文件（最大 3.1 GB）说明本 checkout 有大量崩溃历史，但与本 bug 无关。

### D.2 【高】`params[58..65]` 依赖"缓冲区是 66 int"这一不变量，但没有任何断言强制它

- 已核实的 66-int 缓冲区：`lattice_set.h:43`（host）、`:366-375`（5 个 device）。
- 已核实的 **58-int** 缓冲区：`multigrid.cu:2687-2695`、`apply_multigrid_strict.cu:2287/2296-2304`。
- 当前安全**只因为**这两处写死 `HopPhase=false`。没有 `static_assert`、没有运行时检查、没有注释警告。
- **建议**：在 `wilson_dslash.cu` 的 `HopPhase=true` 分支入口加 `static_assert(_HOP_PARAMS_SIZE_ >= _HOP_SIGN_BASE_ + _HOP_SIGN_COUNT_)` 是无效的（宏自证）；真正需要的是**给那两个 58-int 缓冲区补注释**，或者把 `launch_wilson_dslash`/`launch_wilson_recv` 的 `phase` 参数改成必须检查调用方缓冲区大小。这是**设计债，不是本任务的阻塞项**，但应在并入前记录。

### D.3 【中】`set_periodic_hop_signs()` 是死代码（零调用点）

> **2026-12-04 更新**：该函数已删除；`multigrid.cu` 与
> `apply_multigrid_strict.cu` 的 58-int 路径现在用 `hop_signs_trivial()`
> 显式拒绝非周期 params（返回错误/抛异常），不再静默按周期算子运行。

- 声明 + 实现：`boundary_phase.h:142-147`。
- 全仓 `grep` 只命中定义处，**无任何调用**。
- 影响：`docs/boundary_phase.md` §6 把三个写入口（`normalise_boundary_phase` / `fill_params_hop_signs` / `set_periodic_hop_signs`）并列为"值域守门人"，但第三个从不执行。值域实际上只由前两个保证。
- **风险**：MG 的**本地窗口**拉格朗日（`multigrid.cu:2634-2646` 把 `local_params` 的 grid 全设成 1、rank 0）如果将来走公有 `LatticeSet` 路径，`fill_params_hop_signs()` 会把 `grid==1` 判成"两端都是全局边"，从而在窗口边界也施加相位 —— **物理错误**。`set_periodic_hop_signs()` 显然是为此准备的，但没接上。
- 当前不可达：那两处用的是裸 `wilson_dslash<T,false,false>`，不经过 `LatticeSet::run_mpi`，所以不触发。

### D.4 【中】CUDA 与 KUPL 的 "trivial" 判据不一致

| 后端 | 判据 | 位置 |
|---|---|---|
| CUDA | `params[...] < 0` | `boundary_phase.h:153` |
| KUPL | `boundary_phase[dim] != 1` | `lattice_geometry.h:177` |

- KUPL 更严（`0` 或 `2` 都判非周期），CUDA 更松（只有负值判非周期）。
- 由于两边的写入侧都把值域夹在 $\{-1,+1\}$，**当前结果相同**。
- **风险**：若将来有人给 CUDA 加一条写入通道写 `0`，CUDA 会静默走周期、KUPL 会走反周期。**新 tag 若跨后端对照，必须显式只喂 `±1`。**

### D.5 【中】`torch` compact-parity 参考不支持相位 —— 会影响现有 tag 的语义边界

- `give_wilson_eo` / `give_wilson_oe` 无 `boundary_phase` 参数（`_wilson.py:168-171`、`:246-249`）。
- `pyqcu.test` 的三个后端参考算符全部走这两个函数：`cuda_qcu.py:1100-1106`、`kupl_qcu.py:1906-1908`、`native.py:2701-2702`。
- **后果**：`cuda/dslash/wilson`、`kupl/dslash/wilson` 这两个现有 tag 的参考**永远是周期的**。它们当前能过，只因为生产默认 `p=+1`。一旦有人在生产环境设了 `QCU_BOUNDARY_PHASE`，这两个 tag 会开始失败 —— **且失败信息会指向"原生实现错了"，而实际是"参考不支持相位"**。
- **建议**：新 tag 的 `p_μ=+1` 分支（P3）应该显式断言"未设环境变量"，并在文档里写清现有 tag 的这个边界。

### D.6 【低】`docs/boundary_phase.md` 有一处行号漂移

- 文档 §5 说 `_HOP_PARAMS_SIZE_` 宏在 "`define.h:159-163`"，`_PARAMS_SIZE_ = 58` 在 "`:144`"。核对：`:144` ✅、`:159` ✅（`_HOP_SIGN_BASE_`）、`:163` ✅（`_HOP_PARAMS_SIZE_`）。
- 文档 §6 说 `hop_signs_trivial()` 在 `:151`。核对 ✅。
- 文档 §4.4 说 `wilson_dslash.h:6` 是模板签名。核对 ✅。
- **唯一不一致**：文档头部写"`boundary_phase.h` 162 行"，实际 `wc -l` 是 **162 行**（✅）。文档总长写 "13,689 B"，实际 **17,675 B / 407 行** —— **任务书里给的文件大小已过期**。
- 文档 §7 说 CUDA "✅ 完整：单 rank 快路径与多 rank `_recv` 都按 `hop_signs_trivial()` 分派"。**这句话本身正确**，但它掩盖了 A.2.1 的 bug——分派是接上了，被分派到的内核有一支是错的。

### D.7 【低】`run_mpi_non_block` 是死代码

- `lattice_wilson_dslash.h:18` 定义，唯一引用是 `:750` 的注释（`// run_mpi_non_block(...)`）。
- 它内部的 8 个 `launch_wilson_recv` 调用点（`110/144/178/212/304/311/318/325`）因此**从不执行**。
- 影响：文档 §7 的 "16 个调用点" 数字正确，但其中 **8 个是死代码**。实际生效的只有 `523/557/591/625/706/713/720/727`。

### D.8 【低】工作树里 `pyqcu.test` 正在被并行改动

本会话期间观察到（`git status`）：

- 已修改：`common.py`(+333)、`kupl_qcu.py`(+324)、`torch_qcu.py`(+62)、`policy.py`(+69)、`driver.py`、`matrix.py`、`cuda_qcu.py`、`units.py`、`selfcheck.py`。
- 未跟踪：`pyqcu/test/quda_qcu.py`、`pyqcu/test/_quda_child.py`。**（2026-12-04 更新：两者均已 tracked。）**
- `TIER0_RUNNERS` 已从 26 涨到 **28**，`selfcheck.py:833` 的硬断言已同步为 `== 28`，`selfcheck.py:1134` 的 `expected_backends` 已同步为 `{"torch": 18, "cuda": 3, "kupl": 5, "quda": 2}`。
  - **注意**：这两处在本会话期间**先红后绿**（我一开始读到的是 `== 26` / 无 quda，几轮之后变成了 `== 28` / 含 quda）。说明有一个并行 agent 正在同一工作树上推进 QUDA 后端。

**这意味着"三处同步"的实际范围是四处**：`policy.TIER0_RUNNERS` + `units.CASES` + `selfcheck.py:833` 的计数 + `selfcheck.py:1134` 的 backend 分布。两个数字都是硬编码字面量，**每加一个 tag 就要改四处**。强烈建议把这两处改成从 `policy`/`units` 推导（例如 `len(policy.TIER0_RUNNERS) == len(units.CASES)` 与 `by_backend == {b: sum(...) for b in ...}`），否则新增 tag 的 PR 极易漏改。

### D.9 【低】严格 MG 的"fine 全局副本"与"fine 本地算符"在相位上不一致

- **fine 本地算符**：`apply_multigrid_strict.cu:2766` `LatticeCloverBistabCg<T> fine;` → `:2767` `fine.give(set)` → `lattice_clover_bistabcg.h:35-37` `wilson_dslash.give(set_ptr)` → `run_eo`/`run_oe`（`lattice_wilson_dslash.h:757-762`）→ `_run` → `run_mpi` → **会按 `hop_signs_trivial()` 分派相位**，用的是**外层真实 `LatticeSet` 的 `host_params`**（含真实 grid / rank / hop sign）。
- **fine 全局副本**：`apply_multigrid_strict.cu:2287` 只 `std::copy(..., _PARAMS_SIZE_, ...)` 一个 58-int 副本，`:2396` 用裸 `wilson_dslash<T, false, false>` —— **恒周期**。
- **后果**：若生产环境设了 `QCU_BOUNDARY_PHASE`，严格 MG 的 fine 本地算符带相位、fine 全局副本不带。两者在数学上本应对应同一个全局算符（`host_params[_SET_PLAN_]` 的 coarse 层语义另有约定）。
- **现状**：这是**推断**，未在硬件上验证；且与 `D.2` 的 58-int 缓冲区是同一个根因。建议并入测试前先确认严格 MG 是否应该在带相位时拒绝运行（fail closed），而不是静默走不一致的两条路。

### D.10 未验证项（明确声明）

- **未运行任何 GPU 测试**。A.2.1 的 bug 由源码阅读 + 逐分量算术推演得出（Python 模拟，非硬件观测）。
- **未运行 `pyqcu.test` 的任何 case**。所有关于"当前红/绿"的判断来自源码比对与 `probe()` 实测。
- **未核实 QUDA 的 C++ 源码**（`refer/git-rep/quda` 是空子模块）。B.1 的结论全部来自 PyQUDA 0.10.54 的 Python 层（`general.py`），它能证明"相位被乘到 gauge 上"，但**不能证明** QUDA kernel 内部是否另有处理。`docs/quda_vs_pyqcu_stout_laplacian_boundary_mrhs_20261202.md` §5.2 记录了 `include/gauge_field_order.h:1129-1155` 的 `timeBoundary()`，与本结论一致，但那份文档的 QUDA 源码行号我**无法在当前 checkout 复核**。
- **未验证 `setAntiPeriodicT()` 的实现**（在 `LatticeGauge` 里，由 `pyquda` 的 C 扩展提供，无 Python 源码）。

---

## E. 作业资源消耗

**本任务没有提交任何集群作业（`sbatch`/`srun` 均为 0），因此：作业数 = 0、核数 = 0、实际 Elapsed = 0。**

任务性质是**只读代码调查 + 设计文档**，不涉及编译、不涉及 GPU 执行，全程在登录节点用受限短命令完成：

| 约束 | 要求 | 实际 |
|---|---|---|
| 同时存在的作业数 | ≤ 2 | **0** |
| 单作业 `--ntasks` | ≤ 4 | 不适用（无作业） |
| 单作业 `--cpus-per-task` | ≤ 2 | 不适用（无作业） |
| 单作业 `--time` | ≤ 00:30:00 | 不适用（无作业） |
| 登录节点短命令 | `OMP_NUM_THREADS ≤ 4`、≤120 s | 全部 `export OMP_NUM_THREADS=4`；Python 分析脚本用 `timeout 100`/`timeout 110` 包裹 |
| 残留作业清理 | `scancel` 全部 + `squeue` 确认为空 | 无作业可清 |

`squeue -u $USER` 在任务开始时与结束时均为**空表头**（只有 `JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)` 一行，无数据行）：

```
             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
```

**若后续要落地 Phase 1 的测试，建议的作业参数**（严格遵守上表）：

- 单节点、`--ntasks=4`（多 rank 判据 P2 需要 4 rank 才能组 `2×2×2×2`... 实际需要 16 rank，**超出上限**）。
- **因此 P2 的 `2×2×2×2` 在现行资源上限下不可执行**。可执行的替代：`--ntasks=2` 跑 `(1,1,1,2)`（这是触发 A.2.1 bug 的最小配置，也是**最有价值**的配置）；`(2,1,1,1)` 同样 2 rank。
- 建议：`--ntasks=2 --cpus-per-task=2 --time=00:20:00`，单作业串行跑两个配置（`1×1×1×2` 与 `2×1×1×1`），全程 `OMP_NUM_THREADS=2`。
- `(2,2,2,2)` 需要 16 rank > `--ntasks ≤ 4` 的硬上限，**必须在资源约束解除后才能测**，或改用 4 rank 的 `(2,1,1,2)` / `(1,1,2,2)`。
