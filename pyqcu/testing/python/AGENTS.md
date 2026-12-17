# AGENTS.md — pyqcu/testing/python

主测试套件：Torch 后端算子与求解器测试。可跑 CPU、CUDA GPU 或昇腾 NPU（经 `pyqcu.cann`）。

## 测试文件

| 文件 | 测试内容 |
|---|---|
| `conftest.py` | 入口 — 从 `pyqcu.testing` 导入，取消注释所需测试 |
| `conftest.bistabcg.py` | BiStabCG 求解器（多格点尺寸、dtype、parity 模式） |
| `conftest.clover.bistabcg.py` | Clover BiStabCG 求解器 |
| `conftest.multigrid.py` | Wilson multigrid 求解器（多格点尺寸、max_level、num_restart） |
| `conftest.clover.multigrid.py` | Clover multigrid 求解器 |
| `test_torch_namespace.py` | `pyqcu.torch` canonical 实现位置与顶层兼容门面契约 |
| `test_api_contract.py` | P0 API 数据模型、能力、资产 manifest 与兼容结果契约 |
| `test_krylov_api.py` | LinearOperator、Torch Krylov driver、三后端选择器与原生 adapter 契约 |
| `test_tilelang_optional.py` | 无 TileLang 时单次 warning、CPU fallback 和 DCU 入口 skip 契约 |
| `test_io.py` | `save_tensor_h5` 默认连续布局往返、可选 chunk/gzip 往返与磁盘占用、dataset 名/dtype |
| `test_tune.py` | `pyqcu.tools.tune` 搜索/缓存、超时与错误记录、`min_wall_ms` 剪枝、profile/record CSV、`time_key` 契约 |
| `test_solver_tune.py` | `pyqcu.tools.solver_tune` 纯策略：合法 4D grid/最小局部格/MG 整除/block 约束、KUPL 线程候选、三端预设、门控与指标提取、子进程超时 |

## 用法

编辑 conftest 文件取消注释所需测试，然后运行：

```bash
mpirun -np 4 python pyqcu/testing/python/conftest.py
```
