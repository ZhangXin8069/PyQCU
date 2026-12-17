# AGENTS.md — pyqcu-tune

本技能描述 `pyqcu/tools/tune.py` 的 autotune 层：`TuneKey/TuneCache/search`
契约、环境变量与 CLI、已接入的 `--tune-solver`、以及新增调优维的步骤。

- 正文：`SKILL.md`（唯一规范来源）。
- 相关实现：`pyqcu/tools/tune.py`、`pyqcu/tools/solver_tune.py`、`pyqcu/testing/simple/mpi/worker.py`
  （`--tune-solver`）、`pyqcu/testing/python/test_tune.py`、`pyqcu/testing/python/test_solver_tune.py`。
- 设计参考：QUDA `include/tune_quda.h`、`lib/tune.cpp`；PyQCD
  `pyqcd/einsum/_autotune.py`、`_profile_cache.py`、`_tune_runner.py`。
- 硬边界：CUDA block-size 默认 `PYQCU_CUDA_BLOCK_SIZE`（16..256 的 2 的幂，缺省 256，Strict/固定宽核除外）；`solver_tune` 需要源码 checkout 的 `pyqcu.testing` 驱动（`--dry-run` 除外）；KUPL `--stout-nstep>0` 必须预涂抹+`--stout-already-applied`；表的并发写不支持；候选第一项必须是
  生产默认（平局规则）。
