# 测试与基准

测试按“是否随 wheel 发行”分为两个端口。

## 正式快速端口：`python -m pyqcu.test`

随 sdist/wheel 发行，安装态可运行。模块加载只用标准库导入，覆盖 31 个
tier-0 跨后端正确性门（`[8,8,8,16]`、c64、单 rank、无数据文件）。

```bash
python -m pyqcu.test --quick
python -m pyqcu.test --list          # 用例与生效配置
python -m pyqcu.test --json
python -m pyqcu.test --only kupl/solve/bistabcg \
  --lattice-size 8 8 8 16 --backend kupl --solver bicgstab
```

展开选项（`--lattice-size`、`--lattice-grid`、`--mg-grid`、`--gauge`、
`--source`、`--mass`/`--kappa`/`--csw`、`--solver`/`--dslash`、`--device`，
以及 `cpu`/`dcu`/`npu` 后端别名）只改参数与用例筛选。
`--mode list/prepare/prewarm/solve/merge/run/validate` 是 full-mode 台账，
row/CSV 可续跑。`--threads` 只在 Torch runner 应用，KUPL/CUDA runner 仅记录。

跨后端正确性结论——迭代数、真残差、解向量、dslash 输出——应由该端口产出，
不要先手搓 benchmark 脚本：它有统一判据（`policy.py`）、独立残差重算、
明确的 SKIP/PASS 区分与 CSV/JUnit/Markdown 台账。

## 仅源码套件：`pyqcu/testing/`

集成、性能、QUDA/PyQUDA、HPC 与历史回归套件；有意不进入 wheel。

```bash
cd pyqcu/testing && pytest .
mpirun -np 4 python pyqcu/testing/python/conftest.py
```

`conftest.py` 是手动入口，取消注释要运行的函数。生产驱动位于
`pyqcu/testing/simple/`：

| 驱动 | 用途 |
|---|---|
| `simple/solve_case.py` | 在 CUDA/KUPL/QUDA 上跑一次冷求解，原子写 HDF5 解 |
| `simple/mpi/worker.py` | 生产 MPI worker：LIME/HDF5 输入、stout、原生 MG cache、JSON 台账 |
| `simple/qcu_multigrid.py` | CUDA worker 启动器，自动 rank/grid |
| `simple/kupl_multigrid.py` | KUPL 原生 MG/BiCGStab worker |
| `simple/torch_mrhs.py`、`simple/kupl_mrhs.py` | 共享 setup 的多右端 |
| `simple/compare_three_way.py` | 性能测量，不是正确性门 |

源码 checkout 的 `docs/examples.md` 给出迁移路径与常用命令；
`docs/testing_workflow.md` 记录完整流程（环境、原生构建、失败复现）。

## SKIP 不是 PASS

`SKIP` 表示输入或后端缺失（例如源码树没有 in-place CUDA 桥）。它不得进入
对照表、加速比或“两后端一致”的结论。数值不符是 `FAIL`，不能改写成 skip。

## 资源纪律

共享集群上运行原生或 DCU/GPU 作业前先读 `skills/pyqcu-env-*/SKILL.md`。
通过调度器提交，遵守作业规模上限，结束后清理残留。不要在共享登录节点跑
全量套件。
