#!/usr/bin/env python3
"""Per-function validation of the QCU CUDA implementation of ``pyqcu.h``.

By default covers the callability of all exported symbols; when ``QCU_FUNCTION_LIFECYCLE=1`` is set,
additionally executes the real ``applyInitQcu/applyEndQcu`` lifecycle as a common prerequisite check
for other function-call tests.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

HEADER = Path(__file__).resolve().parents[3] / "cpp/cuda/qcu/python/pyqcu.h"


def header_functions() -> list[str]:
    return sorted(set(re.findall(r"\b(?:apply|test)[A-Za-z0-9]+Qcu\b", HEADER.read_text())))


@pytest.mark.parametrize("name", header_functions())
def test_pyqcu_h_function_is_exported(name: str) -> None:
    """Every pyqcu.h function must be exported by the Cython bridge as a callable object."""
    qcu = pytest.importorskip("pyqcu.cuda.qcu")
    fn = getattr(qcu, name, None)
    assert callable(fn), f"{name} 未导出或不可调用"


def test_apply_init_end_lifecycle() -> None:
    if __import__("os").environ.get("QCU_FUNCTION_LIFECYCLE") != "1":
        pytest.skip("设置 QCU_FUNCTION_LIFECYCLE=1 才执行 CUDA 生命周期")
    qcu = pytest.importorskip("pyqcu.cuda.qcu")
    from pyqcu.cuda.define import params, argv, set_ptrs
    import pyqcu.cuda.define as define
    params[define._SET_INDEX_] = 0
    qcu.applyInitQcu(set_ptrs, params, argv)
    qcu.applyEndQcu(set_ptrs, params)
