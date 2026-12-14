## 登录节点跑 `--backend cpu` 也必须给 HIP 库路径（2026-12-06 实测）

**症状**：`python -m pyqcu.test --only torch/dslash/wilson --backend cpu`
报 `ImportError: libgalaxyhip.so.5: cannot open shared object file`，
`overall: ERROR`。看起来像 dslash 实现坏了，其实**代码完全正常**——
`torch/dslash/{wilson,parity,clover}` 三例补齐库路径后全部
`relative_error=0.00e+00` PASS。

**原因**：本机 venv 里的 torch 是 **HIP 轮子**，`import torch` 在
`torch._C` 阶段就要解析 `libgalaxyhip.so.5` / `libomp.so`，
**与用哪个 `--backend` 无关**（`cpu` 也不例外）。

**可用环境**（登录节点，2026-12-06 实测三个 dslash 例全 PASS）：

```bash
PY=/work/home/ac9rhm6bgh/quda-build/venv-torch/bin/python
LD_LIBRARY_PATH=/public/software/compiler/dtk-25.04.2/dcc/lib:\
/public/software/compiler/dtk-25.04.2/hip/lib:\
/public/software/compiler/dtk-25.04.2/lib:\
/public/software/compiler/dtk-25.04.2/lib64:\
/opt/hyhal/lib:/opt/hyhal/lib64:\
/work/home/ac9rhm6bgh/miniforge3/lib:\
/work/home/ac9rhm6bgh/quda-build/openssl11/lib \
PYTHONPATH=<repo> $PY -m pyqcu.test --only torch/dslash/wilson --backend cpu
```

各部分缺一不可：

| 路径 | 缺了会报 |
|---|---|
| `dtk-25.04.2/hip/lib` | `libgalaxyhip.so.5` |
| `dtk-25.04.2/dcc/lib` | `libomp.so` |
| `quda-build/openssl11/lib` | `libssl.so.1.1` |
| `miniforge3/lib` | 其它 Python 扩展依赖 |

`get hyhal driver version error!` 这行是**预期的**（登录节点无 DCU），
不影响 CPU 后端用例。

**不要**因为看到 ImportError 就判断 dslash 实现有缺陷——先补路径。

## 分层 trace / matrix tests（2026-09-16）

`test_bench_strict_protocol.py` covers variable `--lattice/--levels`,
recursive cache manifests, default-off PyQCU/QUDA trace parsing, and QUDA
outer-iteration scope.  `test_bench_mg_matrix_full.py`（CPU-only）测试
`bench_mg_matrix_full.py` 编排器：units 展开覆盖 levels 1/3、c64/c128 与
`matrix.LATTICES` 全部格子，并校验 asset 根解析与 unit tag 拼装。
（早先的 `test_bench_mg_matrix.py` 及其配套 `bench_mg_matrix.py` 已被
`*_full` 版本取代并于 2026-10-15 删除。）`summarize_mg_trace.py` aggregates
diagnostic stage/residual rows; never use its trace wall times as formal
performance evidence.

### 2026-09-17 double MG / BiCGStab 回归

新增回归必须覆盖：

- `--quda-strategy aligned|library` 的预期参数：aligned 为 MR/一次递归；
  library 为 PyQUDA 原生 CA-GCR、`nu_post=8`、coarse maxiter 16。
- `QUDA_MULTIGRID_DOUBLE=ON` 与 `QUDA_PRECISION=12` 的 CMake provenance；
  c128 正式记录必须含 double bit，且 `precision_null` 全为
  `QUDA_DOUBLE_PRECISION`。
- BiCGStab 参考解通过独立真残差门；QUDA 参考路径必须清除
  `invert_param.preconditioner`，防止 MG 指针残留导致 solver factory
  拒绝 BiCGStab。
- 正式 profile 在 trace 环境变量存在时拒绝运行；只有
  `--allow-trace` 才能产生诊断 JSON。
- c128 `16·32·32·48` 三层当前有两条路径：formal 冷 `C=1` 通过
  `release_python_setup_assets()` 完成，setup `2709.45 s`；extended
  `C=4`/`K=16` 全 double setup 为 `585.28 s`，并可通过
  asset-identity cache 进入 formal `C=1` solve。测试必须把冷 setup
  时间与 cache-hit solve 比值分开报告。
- `--quda-coarse-precision single` 的 mixed-coarse smoke 必须检查
  `gauge_param`/`invert_param` precision readback；只修改
  `invert_param` 不足以让 coarse single 与 fine double 一致。
- `--pyqcu-strict-block-precision single` 与
  `--strict-galerkin-projection-batch 1` 是 setup 低内存实验选项；
  它们仍不能替代当前已完成的 extended 全 double `C=4` setup；不得
  据单精度路径宣称 PyQCU mixed-coarse 已支持。

快速命令：

```bash
python -B -m pytest -q -p no:cacheprovider \
  pyqcu/testing/qcu/strict/quda_comparison/test_bench_strict_protocol.py \
  pyqcu/testing/qcu/strict/quda_comparison/test_bench_mg_matrix_full.py
python pyqcu/testing/qcu/strict/quda_comparison/run_strict_fast.py --tier 1
python pyqcu/testing/qcu/strict/quda_comparison/run_all.py --with-quda
```

正式 JSON 来源：
`data/mg_matrix_20260916_round2/formal-*-l*/benchmark.json`；
trace 开销证据：`trace-small-c64-l3.json`。trace-on 数字只用于说明
trace 开销，不能进入 `speedup_pyqcu_over_quda`。

`run_quda_py.py` 必须在首次导入 PyQUDA 前按 strict benchmark 的方式初始化
QMP；先导入 PyQUDA 会直接触发 `QMP_comm_get_default` abort，进程内无法恢复。
legacy solve/MG case 在 precision-12 组合构建中显式选择 single precision，
以保持与 c64 PyQCU 参考一致；`case_opcmp` 仍保留其有意使用的 double
precision 路径。当前 `run_all.py --with-quda` 的 5 项断言全绿。

## 2026-09-27 MPI overlap 回归

`strict_mpi_solve_probe.py` 现在按 `MPI.COMM_TYPE_SHARED` 的 local rank
设置 Torch 逻辑卡和 `PYQCU_MPI_DEVICE_ID`，双 rank P100 不再误把 rank 1
张量放到 GPU 0。复杂场路径按相同参数分别跑
`PYQCU_MPI_OVERLAP=0/1`，两侧必须收敛到独立 Python 真残差门；当前
`8^3x16`、c64、`grid=2x1x1x1` 的 off/on 分别为 27/26 个外层迭代，
真残差 `6.43e-7/7.52e-7`。

矩阵产物必须用 `validate_matrix_trace_evidence.py` 做 fail-closed
检查：trace-on 只校验当前 side 真正产生的 trace 文件；BiCGStab reference
必须含 1 cold、2 warmup、5 steady，并带 `unit_levels=1`。不要再用
`levels=2` 的 MG phase 冒充 BiCGStab reference。

```bash
python -B -m pytest -q -p no:cacheprovider \
  pyqcu/testing/qcu/strict/quda_comparison/test_bench_strict_protocol.py \
  pyqcu/testing/qcu/strict/quda_comparison/test_bench_mg_matrix_full.py \
  pyqcu/testing/qcu/strict/quda_comparison/test_build_mg_report.py \
  pyqcu/testing/qcu/strict/quda_comparison/test_validate_matrix_trace_evidence.py
```

## 2026-10-23 全量收尾回归

最终 tag 前必须在最后一批微调之后重新运行完整套件，不能用前一轮定向结果替代：

```bash
cd pyqcu/testing
timeout --signal=TERM --kill-after=30s 1000s pytest -q .
```

当前基线为 `449 passed, 10 skipped`。另外保留 `29/29` KUPL CTest、CUDA API ABI
和 KUPL 37 项导出 ABI 门。

- CUDA Strict 构造器在 `hierarchy.setup()` 之前只能依赖已配置的
  `_transition_count`/`_block_sizes`，不得读取 setup 后才填充的
  `transfers/operators`。预检测试探针必须提供现代 `_strict_mode` 与 CPU/GPU
  张量接口，但不能削弱 fail-fast 资产检查。
- 测试需要读取已按文档规范清理的历史报告时，先查工作树；不存在则用
  `git log --all --diff-filter=AM -- <path>` 找到最后增改提交，再通过
  `git show <commit>:<path>` 读取。不得把历史 TeX 恢复到 `docs/`，也不得静默跳过。
- `mg_cross_impl_parity.py` 的退出码旁路文件统一为 `*.exit_code.txt`；裸
  `*.exit_code` 不符合仓库 logs 扩展名规则。

## 2026-12-02/04 新增 9 个 tier-0 用例（19 → 28，含 2 个 QUDA 参考）

全部实跑通过（`--quick --backend cpu`，8×8×8×16，c64，`--repeat 1 --warmup 1`）：

```bash
data/tmp/venv-release/bin/python -m pyqcu.test --quick --backend cpu \
  --only <tag> --repeat 1 --warmup 1
```

用 `--only` 逐个跑，不要跑全量 `--quick`（会超时）。`--quick` 已锁定
`tier=0 / 8x8x8x16 / c64 / seed=42 / repeat=1`，所以不能与 `--repeat 2` 同用。

| tag | 断言要点 | 实测（c64） |
|---|---|---|
| `torch/smear/stout-dir-ignore` | ① 不传 `dir_ignore` 与 `=4` **逐位**相同 ② `-1/5/99` 归一为 4 且逐位相同 ③ 被忽略方向 link 原样透传，偏差**必须恰为 0.0**（用阈值会漏掉 `c1=clamp(1e-15)` 的假旋转 ~1e-8）④ 其余方向真的动了 ⑤ **3D 必须不同于 4D** | `default_bitwise=True`, `normalized_bitwise=True`, `ignored_direction_dev=0`, `active_direction_delta=0.3840`, `three_vs_four_relative=0.1209` |
| `torch/smear/stout-npu-parity` | `force_use_npu` 复分割分支与标准分支逐位一致（把 `pyqcu/testing/npu/conftest.py` 的断言搬进正式端口，安装用户也能验证） | `parity_deviation=0`, `flag_restored=True`, `smeared_delta=0.4170` |
| `torch/tools/block-vdot` | Hermitian 误差；`G = <a_i,b_j>` 全矩阵（含**非对角元**）；`G(a,b)=G(b,a)^H`；对角 vs `vdot_many`；`block_norm_many` vs `norm_many` | `hermitian_error=2.4e-9`, `gram_relative=8.9e-7`, `conjugate_relative=2.0e-7`, `diagonal_relative=5.2e-7`, `norm_relative=1.9e-7` |
| `torch/tools/laplacian-matvec` | 常数色向量在周期下 `‖Ax‖=0`；**反周期下 `‖Ax‖>0`**（证明 `boundary_phase` 真的生效而非被忽略）；反周期平面波复现解析 `4 sin²(p/2)`；未知 backend 抛 `ValueError`；native 只探绑定不进入（`applyLaplacianQcu` 未初始化会 `MPI_ABORT` 整个进程） | `periodic_relative=0`, `anti_relative=1.0`, `analytic_relative=1.19e-6`, `measured=analytic=0.152241`, `rejects_unknown_backend=True`, `native_failures=0` |
| `torch/solver/laplacian-eigen` | 与解析谱 `3·4sin²(π/2L)` 比对；正交归一；`info` 15 字段齐全；独立重算 `‖Av-λv‖/|λ|`；周期零模 | `eigen_relative=7.3e-6`, `recomputed_residual=1.3e-5`, `orthonormality=6.0e-8`, `periodic_zero=3.4e-7`, `converged=True` |
| `torch/solver/lanczos-atol` | `atol=None` 与 `atol=0.0` 与旧行为**逐位**一致；零模算符在 `atol` 下**能在预算内终止**；负 `atol` 抛 `ValueError` | `legacy_bitwise=True`, `rejects_negative_atol=True`, `zero_mode_eigenvalue=1.8e-7`, `zero_mode_residual=8.9e-4`, `zero_mode_matvecs=22`, `atol=1e-3` |
| `torch/solver/block-krylov` | `diagonal` 变体复现 B 次单源 `bistabcg`；`block` 变体真残差落在 solver 门内、结果有限、迭代数 >0；B=1 的 `block` 折叠回单源 | `diagonal_relative=1.6e-6`, `single_block_relative=1.6e-6`, `block_residual=9.99e-7`, `block_finite=True`, `block_iterations_max=47` |

### 修复的 3 个判据/runner 缺陷（重要教训）

复核这一批用例时发现三处**用例侧**缺陷（产品代码 `pyqcu/torch/**` 与 `cpp/**` 无问题）：

1. **`laplacian-matvec` 的 `analytic_relative` 原写 `<= 1e-10`** —— tier-0 默认是 **c64**，
   `eps32 = 1.19e-7`，实测 `1.194e-06`（roll 与乘法序列的累积舍入）。**1e-10 在 c64 上不可达**。
   改为 `{"le": "compare"}`（c64 1e-5 / c128 1e-10，随 dtype 走）。

2. **`block-krylov` 的 `per_rhs()` 用错了被减数** —— 原实现是 `‖A x − x‖`，
   本应是 `‖A x − b‖`。这个 bug 让 `block_residual` 恒为 ~4.2，
   于是有人把门从 `{"le": "solve"}` 降成 `block_finite`（恒真、捕获不了回归）。
   **根因不是"块 BiCGStab 没有残差极小化性质"**：修正被减数后实测 `block_residual = 9.99e-07`，
   完全落在 solver 门内。已恢复 `{"le": "solve"}` 门。

3. **`lanczos-atol` 的 matvec 计数跨 `--warmup/--repeat` 累加** —— `_measure()` 会重跑
   `warmup+repeat` 次，而计数器从不复位，`zero_mode_matvecs` 于是报 `(warmup+repeat)×单次`，
   **指标随计时参数漂移**（`--warmup 1 --repeat 1` → 802）。已改为在计时闭包里对
   **最后一次调用**取增量。同时 `atol` 默认值原硬编码 `1e-6`（f64 常数），在 c64 上不可达，
   导致求解器烧完 400 次预算仍无法验证收敛；改为按 dtype 取
   `policy.tolerance(dtype, "solve")`（c64 1e-3 / c128 1e-6），与 `zero_mode_residual` 门同源。
   修好后实测 **22 次 matvec**，门收紧为 `< 200`（原为掩盖问题而放宽到 `< 2000`，
   那样连"预算耗尽 401"都放行）。

### 另一处：selfcheck 的 `_good_observation()` 缺 `block_finite`

`pyqcu/test/selfcheck.py` 的 `_good_observation()` 是"每个 kind 一份可满足的合成观测"，
用于断言**没有恒假的门**（satisfies-nothing gate）。`block_krylov` 那份漏了 `block_finite`，
导致 `--check` 报 `units_contract FAIL: block_finite: missing observation`。已补齐。

**教训**：写 tier-0 判据必须先跑一次拿到真实量级；但更要紧的是**先确认指标本身算对了**。
第 2、3 条最初都被误判成"算法性质/判据过严"，实际是 runner 里的实现 bug——
放宽门槛只是把 bug 藏起来。复核一个失败用例时，顺序应是：
先验算指标定义 → 再验算门限量级 → 最后才考虑放宽。

### 断言质量抽查（变异测试）

对 5 个新门做了变异测试（`evaluate_expect` + 构造的假观测），13 个变异体全部被捕获：

| 变异 | 被哪个门捕获 |
|---|---|
| `boundary_phase` 被忽略 → `anti_relative=0` | `anti_relative > 0` ✅ |
| 解析本征值算错 | `analytic_relative` ✅ |
| 3D 结果 == 4D（原样返回输入） | `three_vs_four_relative > 1e-2` ✅ |
| 被忽略方向上出现 ~1e-8 假旋转 | `ignored_direction_dev == 0.0` ✅ |
| 完全没做 smearing | `active_direction_delta > 0` ✅ |
| Gram 只算对角、非对角错 | `gram_relative` ✅ |
| Gram 非 Hermitian | `hermitian_error` ✅ |
| `atol` 预算耗尽（401 matvec） | `zero_mode_matvecs < 200` ✅ |
| `atol=None` 旧路径被改动 | `legacy_bitwise` ✅ |
| 负 `atol` 被接受 | `rejects_negative_atol` ✅ |
| 残差仍用 `A x − x`（旧 bug） | `block_residual <= solve` ✅ |
| 解出现 NaN/Inf | `block_finite` ✅ |

复核命令：`python -m pyqcu.test --check` → 20/20 通过。

## 2026-12-04 QUDA child 修复与正式用例闭环

- **dslash 第二参数是 parity，不是 dagger。** PyQUDA 0.10.54 的
  `FermionDirac.dslash(x, parity=...)` 接收 `QudaParity`；旧代码传
  `QudaDagType.QUDA_DAG_NO`，而 `QUDA_DAG_NO == 0 == QUDA_EVEN_PARITY`，
  于是只算 even 半场、odd 恒零。已改为
  `dirac.invert_param.dagger = QudaDagType.QUDA_DAG_NO` 并省略 parity，
  让 `QUDA_INVALID_PARITY` 算两半；修复后 parity 范数 1256/1251。
- **solve 使用 KAPPA 归一化与 mass 换算。** child 的 `_dirac` 现在把请求的
  kappa 换成 `mass = 1/(2κ) - 4` 再交给 `WilsonDirac`/`CloverWilsonDirac`，
  并设置 `QUDA_KAPPA_NORMALIZATION`；parent/benchmark 同用
  `kappa = 1/(2m+8)`，不再需要 `(m+4)` 或 `2κ` 标量。
- **Wilson 自旋基 S 必须同时作用于源与解。** QUDA dslash 内核用
  `{γx,−γy,γz,γ5}`；只变换解（0.73）或只变换源都会失败。正式 runner 的
  `_apply_spin_basis` 对 QUDA 输出和输入源同时施加 S；直接子进程实测
  `rel = 2.76e-16`。
- **runner 的算符导入路径**：`give_wilson`/`give_clover`/`make_clover` 在
  `pyqcu.torch.dslash`，不在 `pyqcu.lattice`；旧导入会让正式用例直接
  `ERROR ImportError`（此前被 SKIP 掩盖）。
- **AC9R 执行规则（硬性）**：正式 QUDA 用例直接在 batch step 里运行
  `python -m pyqcu.test ...`，**不要**把父进程再包进 `srun`。父进程在 srun task
  内 spawn 的嵌套 QUDA child 会在 `pyquda.init` 挂起（单纯 probe 不挂），
  外部 timeout 只能看到无输出。任务书的直接命令形式是正确的。
- **闭环结果（2026-12-04，c128，8³×16，mass=0.17）**：
  `quda/solve/bistabcg PASS relative_error=6.51e-09, it=30`；
  `quda/dslash/wilson PASS relative_error=2.15e-16`；`overall PASS`（2/2）。
  正式门从 SKIP 变为真正 PASS。
- **c64 的 host 解 dtype**：PyQUDA 解总是 complex128；c64 参考的 gauge/源是
  complex64，必须先把 S 变换后的 QUDA 解 `.to(full_source.dtype)` 再进
  PyQCU 算符，否则 `RuntimeError: expected scalar type ComplexFloat but found
  ComplexDouble`。c64 `quda/dslash/wilson` 已 PASS `8.37e-07`。

## 2026-12-04 边界相位进入正式端口（D7 闭环）

`cuda_qcu.py`/`kupl_qcu.py` 的 Wilson dslash runner 现在把
`boundary_phase_from_env()`（CUDA 用 `QCU_BOUNDARY_PHASE`，KUPL 用
`KUPL_BOUNDARY_PHASE`）同时传给原生调用与 torch 参考，`_common_observations`
记录 `boundary_phase`。实测（`c64`、`8×8×8×16`、1 rank）：

| 用例 | 相位 | 状态 | `relative_error` | `relative_error_full_wilson` |
|---|---|---|---|---|
| `kupl/dslash/wilson` | 未设 → `[1,1,1,1]` | PASS | `0.0` | `5.992769450381683e-08` |
| `kupl/dslash/wilson` | `KUPL_BOUNDARY_PHASE=1,1,1,-1` | PASS | `0.0` | `5.992769450381683e-08` |
| `cuda/dslash/wilson` | 未设 → `[1,1,1,1]` | PASS | `3.326425299982494e-07` | `3.3316922686294246e-07` |
| `cuda/dslash/wilson` | `QCU_BOUNDARY_PHASE=1,1,1,-1` | PASS | `3.326425299982494e-07` | `3.3316922686294246e-07` |

- KUPL 在登录节点跑（`OMP_NUM_THREADS=2`，21.6 s / 48.0 s）；CUDA 是作业
  `74846067`（1 node / 1 task / 2 CPU / 1 DCU，19.3 s + 9.6 s），
  两种相位都 PASS，队列结束为空。KUPL 写出 JSON 后的 rc=139 是既有 MPI/UCX
  teardown，不影响 JSON 的 `status=PASS`。
- **两次 `relative_error` 逐位相同是预期**：反周期只翻转边界 hop 的分量符号，
  native 与参考同步翻转时差向量范数不变。独立敏感性判据：离线 torch 用单
  spin/color 点源，`give_wilson_oe` 与 `give_wilson` 在 `p_t=-1` 下都有 6 个
  t=3 分量变号（`max|Δ|=1.9892`）。**不要用全 spin=1 的源**——`(I-γ_t)` 对全 1
  spin 向量是零空间，full 路径会显示 0 变化。
- 正式用例仍受 `_require_cuda` 的 `mpi_single_rank` 限制；多 rank 相位一致性继续
  用 `data/tmp` 专项矩阵（见 `skills/pyqcu-cuda/SKILL.md` D 节），不得从 SKIP
  推断 PASS。

**决定性探针（native-vs-native，2026-12-04）**：点源下两次 `relative_error`
逐位相同，不能区分「两侧都应用了相位」与「两侧都忽略了相位」。随机源对照：

- CUDA（作业 `74850636`，1 node / 1 task / 2 CPU / 1 DCU，20 s）：同一进程内用
  `QCU_BOUNDARY_PHASE=1,1,1,1` 与 `1,1,1,-1` 各建一个全新 `QcuRuntime`，
  `native_periodic_vs_anti_target0/1 = 0.248780 / 0.248354`；两个相位对 torch
  参考的误差为 `1.212e-06 ~ 1.232e-06`。随机源下若 native 忽略 env 而参考应用，
  误差会是 O(0.3) 而不是 1e-06。另一次随机源正式运行（作业 `74850581`，45 s）
  周期/反周期均 PASS，`relative_error=4.83e-06`。
- KUPL（登录节点，`OMP_NUM_THREADS=2`，`4×4×4×8`）：同进程切换
  `KUPL_BOUNDARY_PHASE` 后新建 runtime，`phase_diff=0.3480 / 0.3435`，
  两相位对参考误差 `6.45e-08 ~ 6.60e-08`。这也验证了 D8：
  `make_geometry()` 每次 `applyInitQcu` 重建，同进程切换 env 生效，无需子进程。

资源核算：上述作业均为 1 task / 2 CPU / 1 DCU（或纯 CPU），Elapsed 20–45 s，
结束 `squeue` 为空。失败作业 `74850520` 是探针把 `device="cuda"` 传给
`torch.cuda.set_device` 的自身笔误（缺索引），改 `cuda:0` 后 `74850636` PASS，
不代表库缺陷。

## 2026-12-04 perambulator 的 QUDA 后端三处修复（8³×16）

`pyqcu/testing/simple/perambulator_case.py` 的 `run_quda` 原有三个独立缺陷，
修复后 P 的逐点相对差从 0.866 降到 0.0077：

1. **`invertMultiSrc` 的 L5 必须是 RHS 数**。旧代码用
   `MultiLatticeFermion(info, 1)` 并把同一个 eigenvector 填进 4 个 spin 分量，
   只解 1 个源、再把同一解复制到 4 个 slot（perambulator 在 source slot 上秩 1）。
   正确写法是 `MultiLatticeFermion(info, ns)`，每个 L5 层只在自身 spin 分量填源。
   QUDA 的 `invertMultiSrc` 拒绝零范数 RHS，这也是每个 slot 都必须有源的原因。
2. **源/解要做 Wilson 自旋基变换**。QUDA 在 `{γx,−γy,γz,γ5}` 基，PyQCU 在
   DeGrand-Rossi 基；`S`（`_SPIN_BASIS`，S²=−I，S^T=−S）作用于 spin 轴。
   物理源 e_j 的 QUDA 像为 S e_j，所以
   `x_p[j] = Σ_m S[m, j] (S^T y_q[m])`。缺这一步时 offdiag 块几乎为零，
   P 的 offdiag 相对差为 1.0（假象，不是物理）。
3. **qcu 侧 `sol[field_spin, slot]` 轴交换**。`solve_mrhs` 返回与 `b_batch`
   同布局 `[slot, field_spin, ...]`，正确索引是 `sol[slot, field_spin]`；
   旧写法给出 P^T。

验证（同 gauge/κ/csw、8³×16、ne=1、t_source=0、stout=0）：
`P` 逐点 rel 0.00864、offdiag rel 0.00765、Tr_s rel 0.00754；两侧残差
9.9e-9 / 3.7e-9。单 RHS 对照（全 4D 源与 t=0 单切片源）QUDA 解在 torch
clover 算符下残差 2.98e-11 / 2.07e-11；`invert` 与 `invertMultiSrc` 逐位一致；
`B=4` 与 `B=1` 的 `solve_mrhs` 差 ≤1.7e-14；两侧 4×4 源逐位相同。
**已定位并修复（2026-12-07）**：0.75% 的 P 差异来自 `perambulator_case.py`
的 t 边界处理——旧代码在 `make_clover` 之前把 U 的最后一个 t link 乘 −1，
且在每个 rank 上翻本地最后一个 t link。PyQUDA 的 `loadCloverQuda` 强制
`QUDA_PERIODIC_T`（`pyquda/dirac/general.py:601`），Clover 必须用周期规范场，
反周期只进 dslash。改为保持 U 周期，并把 `boundary_phase=(1,1,1,-1)` 传给
`dslash.operator`。复核（作业 75172860，8³×16、ne=1、源 t=0、c128、t=−1）：
P 逐点 1.192e-9、Tr_s 1.330e-9、‖P‖ 比 1.000000000、奇异值谱 5.264e-10、
diag 2.534e-11；排序本征谱 1.9e-2 是非正规矩阵本征值的条件数放大。

## 2026-12-04 AC9R 上跑 `--quick` 必须用 HIP venv

`python -m pyqcu.test --quick` 在 AC9R 计算节点要用
`$PYQUDA_VENV/bin/python`（`~/quda-build/venv-torch`，torch 2.1.0 + HIP 5.7）。
miniforge base 的 torch 是 CUDA 12.4 轮子（`2.6.0+cu124`），在 DCU 上
**`import torch` 即段错误**（`libcudart.so.12` → `libcuda.so.1` →
`cuGetProcAddress`），与 `--backend` 选择无关——`--backend cpu` 也一样崩
（作业 74859970 / 74859984，`rc=139`）。脚本模板：

```bash
. "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate base
source "$HOME/env.sh" >/dev/null 2>&1
quda_activate_pyquda
export UCX_MODULES=-cuda PYTHONPATH="$REPO:${PYTHONPATH:-}"
PY="${PYQUDA_VENV:-$HOME/quda-build/venv-torch}/bin/python"
"$PY" -m pyqcu.test --quick --backend cpu --json "$REPO/data/tmp/quick-gate.json"
```

实测（作业 74860061，1 node / 1 task / 2 CPU / 1 DCU / 25 min）：
**23 用例全 PASS、0 skip / 0 fail / 0 error / 0 timeout，总 639 s**
（`torch/mg/strict` 单条 130 s 核心耗时，是 CPU 上最慢的一条）。
该矩阵是 `--backend cpu`（torch + KUPL）；CUDA/QUDA 行需要 QCU 桥，不在这个
venv 的路径里，不要在 `--backend cpu` 的结果里声称它们通过。
