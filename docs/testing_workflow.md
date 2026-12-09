# PyQCU 测试全流程

本文说明从干净 checkout 到跨后端、MPI、生产尺寸测试的完整流程，以及每个
判据的含义。所有命令都可以直接复制执行；结果文件与判定规则一并给出，避免
“只贴一堆难以复现的数字”。

## 1. 环境准备

```bash
git -C <repo> status --short          # 确认工作树状态
cd <repo>
source ./env.sh                       # PYTHONPATH、PYQCU_ROOT、原生库路径、MPI root 权限
python -m pyqcu --json                # 版本、路径、KUPL/CUDA 可用性
```

`env.sh` 导出当前仓库优先的 `PYTHONPATH`、`PYQCU_ROOT`，以及
`PYQCU_KUPL_LIB`/`PYQCU_DCU_LIB`；KUPL 默认指向
`cpp/kupl/qcu/libqcu.so` 稳定软链接。

原生后端按需构建：

```bash
bash ./build-nv.sh                    # C++ CUDA 后端 -> libqcu.so
bash ./install.sh                     # Cython 扩展（setup.py build_ext --inplace）
cd cpp/kupl/qcu && bash make.sh       # 独立 KUPL CPU 后端
```

构建后跑一次 C++ 自检：

```bash
cd cpp/kupl/qcu && KUPL_BUILD_TESTS=ON bash make.sh
./build/kupl_qcu_tests                # 输出 c64/c128 各分量相对误差与 overall_status=PASS
```

**登录节点注意**：本集群登录节点上 `from mpi4py import MPI` 在退出阶段可能
SIGSEGV（`rc=139`），单 rank `Allreduce` 也可能报 `MPI_ERR_OTHER`。这是
hyhal/MPI 环境污染，不是 PyQCU 缺陷；纯 CPU 门可用干净环境：

```bash
env -i HOME="$HOME" PATH="$HOME/miniforge3/bin:/usr/local/bin:/usr/bin:/bin" \
  PYTHONPATH="$PWD" PYQCU_KUPL_LIB="$PWD/cpp/kupl/qcu/libqcu.so" \
  OMP_NUM_THREADS=4 TERM=dumb python3 -m pyqcu.test --quick
```

判定以 runner 打印的 `PASS/FAIL/SKIP` 行为准；不要用登录节点的退出码
`139` 判失败。

## 2. 正式快速端口：`python -m pyqcu.test`

这是随 sdist/wheel 发行的 tier-0 跨后端正确性门（声明 31 例、默认启用 30 例；Strict-MG 弃用用例需 `--include-deprecated`），默认
`[8,8,8,16]`、c64、单 rank、无数据文件。

```bash
python -m pyqcu.test --quick          # 跑 tier 0（默认 30 例）
python -m pyqcu.test --quick --include-deprecated   # 含 Strict-MG 参考用例
python -m pyqcu.test --quick --json report.json
python -m pyqcu.test --list           # 列出用例与生效配置
python -m pyqcu.test --check          # 元数据/自检，20 项
python -m pyqcu.test --only torch/dslash/clover --dtype c128
```

常用筛选：

| 选项 | 示例 | 作用 |
|---|---|---|
| `--only TAG` | `--only kupl/solve/bistabcg` | 只跑指定 tag |
| `--backend` | `--backend kupl` / `cpu` / `dcu` / `npu` | 按后端筛选 |
| `--solver` | `--solver cg` / `bistabcg` / `mg` | 按求解器筛选 |
| `--dslash` | `--dslash wilson` / `clover` | 按算子筛选 |
| `--dtype` | `--dtype c64` / `c128` | 精度 |
| `--lattice-size` | `--lattice-size 8 8 8 16` | 覆盖格点 |
| `--lattice-grid` | `--lattice-grid 2 1 1 1` | MPI 分域 |
| `--mg-grid` | `--mg-grid 2 2 2 2` | 多重网格块 |

全量工作台账（prepare/prewarm/solve/merge/run/validate）用于生产矩阵与
可续跑行；`--help` 与 `--list` 是权威说明。

### 判据与状态

* `PASS`：runner 的独立判据通过（通常是**独立重算**的真残差、相对误差或
  解差），不是求解器自报残差。
* `FAIL`：判据不满足；必须定位，不能重跑到过为止。
* `SKIP`：环境缺失（无设备/无库/单 rank 限制）。**SKIP 不是 PASS**；报告
  中必须单列。
* `ERROR`：runner 或测试框架缺陷（异常、生命周期错误）。
* `TIMEOUT`：超过用例预算。

跨后端一致性必须优先用 `python -m pyqcu.test` 的同一用例与同一输入；
`--backend`/`--solver`/`--dslash`/`--dtype` 只改参数或筛选。手工脚本只在
正式用例确实未覆盖目标时使用，并在报告中写明原因。

## 3. 非正式测试：`pyqcu/testing/`

集成、性能、研究测试只在 checkout 中（安装用户没有该包）：

```bash
cd pyqcu/testing
pytest .                              # 非正式主套件
```

MPI 入口：

```bash
mpirun -np 4 python pyqcu/testing/python/conftest.py
```

`pyqcu/testing/*/conftest.py` 中的测试默认被注释，需要手动取消注释再运行。
**不得在 `pyqcu/testing` 新增正式用例**；正式门只进 `pyqcu/test/`。

## 4. 生产驱动与跨后端核对

常用驱动（完整参数见各文件 `--help`）：

```bash
# 单进程 KUPL/CUDA/Torch 生产求解
python pyqcu/testing/simple/solve_case.py --backend kupl
python pyqcu/testing/simple/solve_case.py --backend cuda

# 多右端项共享 setup
python pyqcu/testing/simple/torch_mrhs.py --lat 4 4 4 8 --batch 4 --levels 2
python pyqcu/testing/simple/kupl_mrhs.py --lat 8 8 8 16 --batch 4 --levels 2

# 同输入跨端交叉验证（Torch vs KUPL）
python pyqcu/testing/simple/mrhs_cross_check.py

# 真混合精度
python pyqcu/testing/simple/torch_mixed_vcycle.py --lat 8 8 8 16 --precond cycle
python pyqcu/testing/simple/kupl_mixed_mg.py --lat 8 8 8 16 --dof 12 24

# 调度器生产 worker（一进程一 rank 一设备）
mpirun -np 4 python -m pyqcu.testing.simple.mpi.worker \
  --backend cuda --gauge gauge.lime --source source.h5 \
  --lat 32 32 32 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --boundary-phase 1 1 1 -1 --atol 5e-10 --dtype c128 --levels 1 \
  --dof 12 --mg-grid 2 2 2 2 --restart 5 --output out.h5 --report report.json
```

每个驱动都必须给出：迭代数、**独立真残差**、墙钟采样策略、硬件身份
（CPU/GPU 型号、编译架构、库 SHA256、`OMP_NUM_THREADS`）。CPU 与 GPU 的
加速比不合并；跨机器只比较迭代数与残差，墙钟需先写明硬件身份。

## 5. 复现一次失败

1. 用 `--json` 保存完整报告；必要时加 `--json report.json` 与 JUnit。
2. 只重跑失败 tag，保留相同 `--dtype/--lattice-size/--lattice-grid`。
3. 检查 runner 的 `reason`/`skip_token`：`ERROR` 是测试框架缺陷，
   `SKIP` 是环境缺失，`FAIL` 是判据不满足。
4. 对原生后端，记录 `python -m pyqcu --json` 的库路径与 SHA256、
   `ldd libqcu.so`、设备型号与驱动。
5. 对多 rank，记录 `--grid`、rank 数、每 rank 的局域维度与 halo 配置。

## 6. 资源与调度

* 提交前 `squeue -u $USER` 查队列；同时 ≤4 作业；单作业 ≤8 tasks、
  ≤4 cpus/task、≤2 h（项目规则允许的 L48 例外除外）。
* 任务结束 `scancel` 残留作业并确认队列为空。
* 登录节点只做限线程短命令；`mpirun`/`srun` 一律进调度器。
* 不要在作业正在映射 `libqcu.so` 时重建该库（NFS SIGBUS）。

## 7. 新增测试放哪里

| 类型 | 位置 | 要求 |
|---|---|---|
| 随包 tier-0 正确性门 | `pyqcu/test/`（`units.py`/`policy.py`/runner） | stdlib-only 导入、无数据文件、独立判据、更新 `--check` 计数 |
| 非正式集成/性能/研究 | `pyqcu/testing/**` | 可用 numpy/torch/h5py；不进入 wheel |
| 原生 C++ 单元测试 | `cpp/kupl/qcu/tests/`、`cpp/cuda/qcu/` | 与库一起构建，输出 `overall_status=PASS` |

新增 tier-0 用例必须同步 `units.py`（tag/runner/requires/expect）、
`policy.py`（`TIER0_RUNNERS`、`TIER0_EXPECTED_COUNT`、
`TIER0_EXPECTED_BACKENDS`）与文档计数；`python -m pyqcu.test --check`
必须 20/20。
