# PyQCU 测试与示例

> 迁移公告（2026-09-27）：原顶层 `examples/` 已删除，全部内容迁入
> `pyqcu/testing/`。历史文档、日志和数据记录中的 `examples/...` 路径均应按
> `pyqcu/testing/...` 解读；当前代码、脚本和可执行文档已使用新路径。

## 目录分类

| 分类 | 路径 | 内容 |
|---|---|---|
| 纯 Python | `pyqcu/testing/python/` | 算子、求解器与 MPI 集成入口 |
| QCU | `pyqcu/testing/qcu/` | C++ CUDA/Cython 单功能测试；MultiGrid 按 legacy/scaling/benchmark 分类，Strict 对照单独归档 |
| QUDA | `pyqcu/testing/quda/` | QUDA 单功能对照与布局/归一化锚定 |
| PyQUDA | `pyqcu/testing/pyquda/` | 独立进程对比、聚合与绘图 |
| 其他后端 | `pyqcu/testing/{cpu,npu,dcu,gpu}/` | CPU、NPU、DCU 模板与占位入口 |
| 工具类 | `pyqcu/testing/{benchmark,profiler}/` | 基准与 Profiler |
| 数据 | `pyqcu/testing/data/` | `with_data=True` 参考 HDF5 与可再生缓存 |

TileLang 没有独立测试目录。历史 `pyqcu/testing/tilelang/conftest.py` no-op 入口已删除；
需要验证时直接调用 `pyqcu.testing.test_matmul()` 或对应 pytest 测试，不能再用该旧路径。

## 常用命令

所有端到端/跨后端正确性入口默认使用 `8x8x8x16`。`16x16x16x16` 及更大格点只用于
性能、容量或历史数据验证；历史 `with_data=True` Wilson 参考必须显式传入
`16x16x16x16`，不得静默覆盖调用者格点。

`simple/` 下的驱动都会把仓库根插到 `sys.path[0]`（`parents[3]`），因此它们导入的是
**源码树**，不是 site-packages 里的安装版。推论：

- CUDA/QUDA 阶段报 `{"status": "SKIP", "reason": "QCU extension/CUDA unavailable"}`
  或 `"PyQUDA/CUDA unavailable"` 且 `exit=0`，通常是源码树没有 in-place 桥，而不是
  机器没有 GPU。先 `bash ./install.sh cuda` 再用 `from pyqcu.cuda import qcu` 确认。
- `SKIP` 行不是测量结果：没有 GPU/QUDA 输入时它们不进对照表、加速比或"两后端相当"
  的结论。

长时间运行（全矩阵、`--quick` 之外的套件）交给调度器，不要在共享登录节点后台常驻。

```bash
source ./env.sh
(cd pyqcu/testing && pytest .)
mpirun -np 4 python pyqcu/testing/python/conftest.py
python pyqcu/testing/qcu/single_qcu_api.py
pytest pyqcu/testing/quda
```

历史归档保留各自 README/AGENTS 与运行入口，但命令前缀统一改为
`pyqcu/testing/qcu/...`。

KUPL 鲲鹏运行时规划、MPI 绑定和专项测试入口见
[`kupl_kunpeng_guide.md`](kupl_kunpeng_guide.md)。
