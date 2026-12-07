#!/usr/bin/env python3
"""Contract tests for ``kupl_two_stage.py``'s argument split.

The split is pure Python; importing the module also imports the KUPL driver,
which needs the native library.  Skip cleanly when the binding is unavailable
(e.g. a login node without the library on the loader path) so the test stays
meaningful in restricted environments.
"""
from __future__ import annotations

import pytest

try:
    from pyqcu.testing.simple.kupl_two_stage import _split_args
except Exception as exc:  # pragma: no cover - environment-dependent
    pytest.skip(f"kupl_two_stage import failed: {exc}", allow_module_level=True)


def test_stage1_and_stage2_get_distinct_dtype_atol_and_paths():
    argv = [
        "--lat", "8", "8", "8", "16",
        "--grid", "1", "1", "1", "1",
        "--mass", "0.05", "--csw", "1.160920226",
        "--t-boundary", "-1",
        "--atol", "5e-10",
        "--levels", "2", "--dof", "12", "24",
        "--coarse-cache", "cache.h5",
        "--output", "sol.h5", "--report", "sol.json",
    ]
    stage1, stage2 = _split_args(argv, 1.0e-6)
    # stage 1: c64, stage tolerance, stage paths, hierarchy flags
    assert stage1[stage1.index("--dtype") + 1] == "c64"
    assert stage1[stage1.index("--atol") + 1] == "1e-06"
    assert stage1[stage1.index("--output") + 1] == "sol.h5.stage1.h5"
    assert stage1[stage1.index("--report") + 1] == "sol.json.stage1.json"
    assert stage1[stage1.index("--levels") + 1] == "2"
    assert "cache.h5" in stage1
    # stage 2: c128, user tolerance, warm start, single level, no cache flags
    assert stage2[stage2.index("--dtype") + 1] == "c128"
    assert stage2[stage2.index("--atol") + 1] == "5e-10"
    assert stage2[stage2.index("--init-guess") + 1] == "sol.h5.stage1.h5"
    assert stage2[stage2.index("--levels") + 1] == "1"
    assert "--coarse-cache" not in stage2
    # identity arguments are shared by both stages
    for token in ("--mass", "--csw", "--t-boundary", "--dof"):
        assert token in stage1 and token in stage2


def test_missing_required_options_exit():
    with pytest.raises(SystemExit):
        _split_args(["--lat", "8", "8", "8", "16"], 1e-6)
    with pytest.raises(SystemExit):
        _split_args(["--atol", "1e-9", "--output", "x.h5"], 1e-6)
    with pytest.raises(SystemExit):
        _split_args(["--atol", "1e-9", "--report", "x.json"], 1e-6)


def test_user_init_guess_is_rejected():
    with pytest.raises(SystemExit):
        _split_args(["--atol", "1e-9", "--output", "x.h5", "--report", "x.json",
                     "--init-guess", "y.h5"], 1e-6)


if __name__ == "__main__":
    test_stage1_and_stage2_get_distinct_dtype_atol_and_paths()
    print("KUPL_TWO_STAGE_ARGS PASS")
