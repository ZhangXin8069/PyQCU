# AGENTS.md — pyqcu-tune

本技能描述 `pyqcu/tools/tune.py` 的 autotune 层：`TuneKey/TuneCache/search`
契约、环境变量与 CLI、已接入的 `--tune-solver`、以及新增调优维的步骤。

- 正文：`SKILL.md`（唯一规范来源）。
- 相关实现：`pyqcu/tools/tune.py`、`pyqcu/testing/simple/mpi/worker.py`
  （`--tune-solver`）、`pyqcu/testing/python/test_tune.py`。
- 设计参考：QUDA `include/tune_quda.h`、`lib/tune.cpp`；PyQCD
  `pyqcd/einsum/_autotune.py`。
- 硬边界：`_BLOCK_SIZE_` 是编译期常量；表的并发写不支持；候选第一项必须是
  生产默认（平局规则）。
