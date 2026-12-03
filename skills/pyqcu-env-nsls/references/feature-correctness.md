# 四个 KUPL 特性的正确性实测（2026-12-03）

覆盖 `stout-smear`、`laplace`、`boundary_phase`、`mhrs`。驱动是
[`scripts/nsls_feature_correctness.py`](../scripts/nsls_feature_correctness.py)（边界相位
另用 `scripts/_nsls_boundary_child.py`，每个相位一个子进程），作业外壳是
[`scripts/nsls_feature_job.sh`](../scripts/nsls_feature_job.sh)。

实测环境：`cn12040`，`libqcu.so` 41 个导出符号，sha256 `3980ec0f…`，L4⁴，c64。

## 结果：22 项全部 PASS

| 特性 | 判据 | 实测 |
|---|---|---|
| **stout** | `nstep=0` 是 Python 侧 clone | `max|out-in| = 0` |
| | 酉性 `‖U U†−I‖` | `4.771e-07` |
| | **单位规范场 → 2/3**（Torch 约定） | `U'_00 = 0.666667` |
| | **组合律 1+1 == 2** | `0.000e+00` |
| | **组合律 1+2 == 3**（halo 缓存路径） | `0.000e+00` |
| | `dir_ignore` 透传被忽略方向 | `0.000e+00` |
| | `dir_ignore` 孤立性（改被忽略方向不影响其他） | `0.000e+00` |
| | 与 Torch 参考一致（契约 1e-5） | `3.014e-07` |
| **laplace** | 常数色矢量是精确零模 | `‖L c‖ = 0.000e+00` |
| | 厄米性 `⟨φ,Lψ⟩=⟨Lφ,ψ⟩` | `0.000e+00` |
| | 平面波本征值（解析 `6−2Σcos`） | `λ=2.000000`，`rel=2.76e-16` |
| **boundary** | 周期基线 | `norm=22.0`，`sum=7680` |
| | 时间相位改变算子 | `sum diff = 5.000e-02` |
| | 空间 x 相位改变算子 | `sum diff = 1.250e-01` |
| | 时间 ≠ 空间 | `sum diff = 1.750e-01` |
| | 非 `±1` 被拒绝 | 子进程 abort（`rc=2`） |
| **mhrs** | KUPL 缺批处理必须 fail closed | 抛 `MRHSNotSupportedError` |
| | **不触碰算子** | `operator calls = 0` |
| | 能力矩阵与实现一致 | kupl/cuda 全 `False`，torch 全 `True` |

## 设计要点：每个选择都是被前一次失败逼出来的

### stout 不能用"单位场是不动点"当判据

KUPL **故意跟随 Torch 的 staple 约定**，不是 QUDA 的（`lattice_stout.cpp:16-45`）：
前向因子用 `conj(U_ν)`，而 QUDA 用完整伴随 `U_ν†`。实测后果写在同一文件里——Torch
约定下纯规范不动点破缺 `3.55e-1`、规范协变性破缺 `4.71e-1`，而伴随约定下两者是
`1.1e-15` / `7.45e-16`。

所以**单位场仍然被旋转到 2/3**（我实测 `U'_00 = 0.666667`，KUPL 与 Torch 差
`4.6e-16`）。这不是 bug。测法因此改成：断言 **2/3 这个值**，一旦约定被换掉就以
失败形式暴露；同时用**酉性**和**组合律**这两个与约定无关的性质做主干。

### `nstep=3` 是必需的，`nstep=2` 看不出问题

两个 scratch 缓冲 ping-pong，所以 `nstep ≥ 3` 时源指针会**重复**（`stout_a_` 在 step 0
与 step 2）。如果 halo 缓存按指针判断，step 2 会静默复用 step 0 的 halo。`nstep=2`
永远不重复指针，测不出这个缺陷。KUPL 用 `gauge_halo_.ready = false` 明确绕开
（`lattice_stout.cpp:325`），实测组合律差 **0.000e+00**，即该修复生效。

### laplace 的常数零模是最便宜的强判据

常数色矢量满足 `6c − 3·2·c = 0`，一次调用就同时钉住对角 6、六个非对角项及其符号、
没有多余的 `1/2` 或 `1/L` 归一。实测 `‖L c‖ = 0.000e+00`。厄米性单独再钉一次，
因为反向 link 是 `conj(U(x−μ)_{ba})`，漏掉 `conj` 会以 O(1) 破坏它。

平面波那项要注意：**Laplacian 是 3D 且强制 `T=1`**（`lattice_geometry.cpp:119-122`），
`_laplacian.py` 必须把 `_LAT_T_` 设成 1，否则算子本身就是错的。

### 边界相位必须一个相位一个进程

`KUPL_BOUNDARY_PHASE` 由 `std::getenv` 在**第一次构造 geometry 时**读一次，之后
geometry 被缓存。所以同一进程内既不能翻转相位，也不能"测完恢复"——恢复只会留下
最先构造的那个 geometry（`pyqcu/test/units.py:353-370` 记录了这一点）。驱动因此
用 `subprocess` 每相位起一个子进程。

**`set_ptrs[81..84]` 是诱饵**：它看起来是进程内通道，但 `applyInitQcu → LatticeSet`
并没有把表穿进 `make_geometry()`（`backend.cpp:34` 用默认 `nullptr`）。只设它测试会
平凡通过而什么也没证明。

### 我的第一个边界判据是错的

我先按"κ=1/8 时常数场是 Wilson 算子的零模"去写，实测周期基线却给出 `‖Dψ‖ = 20.78`。
原因是：**`applyWilsonDslashQcu` 是裸 hop 算子**，它不计算 `(1 − κD)`，所以常数场本来
就不会给出零。零模判据属于完整 Wilson 算子，不属于 `D` 本身。

改用**相位差**作可观测量：周期与反周期给出不同的 checksum，而"相位从未生效"会给出
**逐位相同**的数。实测 `5.0e-02` / `1.25e-01` / 两者相差 `1.75e-01`，三条同时成立。

### mhrs 在 KUPL 上只有负向结论

`pyqcu/solver/_mrhs.py` 的能力表把 kupl 标为 `(False, False)`，且**故意 fail closed**：
静默退回单源循环会伪造一个"批量"计时。所以诚实的测试是三条：抛
`MRHSNotSupportedError`、**算子调用次数为 0**、能力矩阵自洽（实测 kupl/cuda 全
`False`、torch 全 `True`）。

正向的 MRHS 正确性只能在 `backend="torch"` 上测（对角算子 `A=diag(d)`，精确解
`x_i=b_i/d`），那不是本集群的事。

## 两个运行环境陷阱（都不是特性问题）

1. **`import torch` 需要 `GLIBCXX_3.4.29`，只有 conda 的 `libstdc++` 有。**
   不在 `LD_LIBRARY_PATH` 里放 `$CONDA/lib` 时，加载器回落到 `/usr/lib64`（只有
   `GLIBCXX_3.4.28`），得到

   ```text
   ImportError: /usr/lib64/libstdc++.so.6: version `GLIBCXX_3.4.29' not found
   ```

   这条在**登录节点和计算节点都会发生**，不是登录节点特有的。`pyqcu/test/units.py`
   里记的"登录节点 import torch 失败"是同一现象，但它同样会影响作业脚本。

2. **`applyWilsonDslashQcu` 的输入取自相反 parity。** 它返回目标 parity 的 compact 场
   （`pyqcu/testing/qcu/AGENTS.md:126`），不是全场算子。

## 复跑

```bash
scp skills/pyqcu-env-nsls/scripts/{nsls_feature_correctness.py,_nsls_boundary_child.py,nsls_feature_job.sh} \
    nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/
ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
source /opt/batch/cli/envs/profile.env
cd /home/share/nsls_yangyb && dsub -s nsls_feature_job.sh
EOS
```

读 `feature.out`，验收是**两段 summary 都 `PASS` 且没有 `FAIL`/`ERROR`**。作业脚本里
`PYQCU_KUPL_LIB` 指向 41 符号的库，少于 41 会先被拒绝。

## 遗留问题：KUPL 的 MRHS 能力缺口（归档）

**原文（用户指定归档）**：

> 需要 C++ 侧真的加批处理入口（例如 `_fermion_out` 变成 `_fermion_out0..N`
> 或接受一个指针数组 + `num_src`），并在内核里共享 Krylov 空间。在那之前，把 kupl
> 标成 True 只会制造一个测不出真假的开关。

### 当前状态（已核实）

| 事实 | 证据 |
|---|---|
| C ABI 无批量入口 | `grep -nE "num_src\|nrhs\|num_rhs\|_batch\|multi_rhs" cpp/kupl/qcu/include/kupl/qcu.h` → 0 命中 |
| 求解器入口是单场 | `applyCloverBistabCgQcu(long long _fermion_out, long long _fermion_in, ...)`：单指针、无源数 |
| `multigrid.cu` 的 `batch` 是**格点分块** | `pyqcu/solver/_mrhs.py:47-49` 点名"must not be confused with this capability" |
| 能力表 | `pyqcu/solver/_mrhs.py:104-108`，`"kupl": (False, False)` |
| 实测行为 | 抛 `MRHSNotSupportedError`，**算子调用 0 次**，能力矩阵 kupl/cuda 全 `False` |

### 为什么拒绝而不循环

`pyqcu/solver/_mrhs.py:19-27`：静默退回 N 次单源循环会报出一个"批量"计时，其实是 N 次
顺序求解，并掩盖所请求的能力并不存在。该计时若与 torch 的 block Krylov 比较，会得出
错误的性能结论。

### 解除条件（三条同时满足才可把 `kupl` 改为 `True`）

1. C++ ABI 出现批量入口（指针数组 + `num_src`，或 `_fermion_out0..N`），并同步
   `pyqcu/kupl/qcu.py` 的 `_SIGNATURES`、`pyqcu/kupl/qcu.pxd`、
   `cpp/kupl/qcu/python/pyqcu.h`；
2. 内核真正共享 Krylov 空间（B×B Gram、块正交化），不是把单源循环藏进 C++；
3. 能力矩阵改 True 的同时，`pyqcu/testing/` 增加"KUPL 批量 vs B 次单源"的独立真残差
   与迭代数对照，且**迭代数必须不同**（相同说明没有真正的块耦合）。

任一条不具备时保持 `False`。把开关打开而不满足上述条件，等于制造一个测不出真假的开关。

### 相关但不同的东西（别混）

- `pyqcu/torch/solver/_multishift_cg.py` 的 multi-shift 是**共享 Krylov 空间解
  `(A+σ_i)x_i=b`**，与 MRHS（不同源、同一 A）不是一回事；
- `pyqcu/torch/solver/_multigrid.py:417` 的 `_bistabcg_batch` **不是**块 Krylov：它按
  秩本地标量做点积、**0 次 Allreduce**，多 rank 下实测 `|α|` 局部 `4.0355` vs 全局
  `9.0637`（差 55.5%）。该文件标记为禁止修改，替代品是 `block_bicgstab` / `solve_mrhs`。
