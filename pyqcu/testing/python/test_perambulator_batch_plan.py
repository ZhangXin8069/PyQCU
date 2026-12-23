"""Pure-Python checks for sush perambulator QCU batch task planning."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = (Path(__file__).resolve().parents[3]
               / "refer" / "sush" / "runs" / "perambulator_L24_L32-qcu.py")
SPEC = importlib.util.spec_from_file_location("perambulator_qcu_plan", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_plan_batch_tasks_supports_1_4_8_12():
    tasks, grouped, fields = MODULE._plan_batch_tasks([0, 16, 32, 48], [0], 1, 2)
    assert len(tasks) == 4
    assert grouped is False
    assert fields == 4
    for batch in (4, 8, 12):
        tasks, grouped, fields = MODULE._plan_batch_tasks(
            [0, 16, 32, 48], [0], batch, 2)
        assert len(tasks) == 4
        assert grouped is (batch > 4)
        assert fields == (16 if batch > 4 else 4)


def test_plan_batch_tasks_rejects_invalid_eigen_and_oversized_batch():
    with pytest.raises(ValueError):
        MODULE._plan_batch_tasks([0], [2], 4, 2)
    with pytest.raises(ValueError):
        MODULE._plan_batch_tasks([0], [0], 8, 2)
