# 开发者指南

本节面向修改、构建、基准测试 PyQCU 的开发者；安装与求解不需要读这里。
用户指南从 {doc}`../overview` 开始。

## 内容

| 页面 | 内容 |
|---|---|
| {doc}`backends` | 原生库查找顺序、构建变量、扁平 ABI、生命周期与执行拓扑 |
| {doc}`performance` | 测量协议、验收地板、历史对照 |
| {doc}`testing` | 正式快速门、源码套件、生产 worker、MPI 入口 |
| `docs/examples.md`（源码 checkout） | 旧顶层 `examples/` 到 `pyqcu/testing/` 的迁移映射 |

## 站点之外的开发材料

* `skills/` — 环境配方（`pyqcu-env-*`）、后端内部、求解器调优、发布/tag 流程。
  在集群上运行原生或 DCU/GPU 作业前，先读对应的
  `skills/pyqcu-env-*/SKILL.md`。
* `logs/` — 当前任务日志与阶段报告。归档报告通过 git tag 读取
  （`git show <tag>:<path>`），工作区不保留副本。
* `pyqcu/testing/` — 集成、性能、QUDA 与 HPC 套件以及生产 worker；不进入
  wheel，安装用户没有该包。
* `docs/ORGANIZATION.md` — 仓库文件分类规则。

## 已弃用路径

Strict-MG（`StrictMultigrid`、`StrictMultigridCache`）已事实弃用：接口与历史
回归保留，构造会发出 `StrictMultigridDeprecationWarning`，新工作不得再针对它。
qcu-mg 外层求解器 `ca-gcr`、`bicgstab*`（含 BiCGStabL）与 `cg` 也已弃用，
显式选择会发出 `DeprecatedOuterSolverWarning`；生产外层统一 FGMRES。独立的
原生 BiCGStab whole solve 是另一条受支持的路径。
