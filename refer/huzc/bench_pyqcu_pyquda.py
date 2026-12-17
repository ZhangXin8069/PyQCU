#!/usr/bin/env python3
"""Same-input production benchmark: PyQCU (DCU/CUDA) versus PyQUDA/QUDA.

The script is deliberately an *orchestrator* rather than a second physics
implementation.  Each side runs its stock production entry point in its own
interpreter:

* PyQCU  : ``pyqcu/testing/simple/mpi/solve_case.py`` (python3.8 + DTK torch)
* PyQUDA : ``pyqcu/testing/quda/benchmark_quda_lime_mpi.py`` (python3.9 venv)

Only measurement logic lives here: process wall time, input identity, report
parsing and the pass/fail gate.  Both children read the *same* LIME gauge and
the *same* canonical ``[spin,color,x,y,z,t]`` source, so the comparison is
same-operator / same-RHS by construction.

Typical usage inside a ``kshdnormal`` allocation::

    python3 refer/huzc/bench_pyqcu_pyquda.py \
        --lime ~/data/..._L24x64_cfg_9950.lime \
        --lat 24 24 24 64 --source data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5 \
        --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --ranks 1 2 4 --grid-mode t \
        --qcu-configs all --quda-configs all \
        --warmup 1 --repeat 3 \
        --pyqcu-python /public/home/jiangxy_1/.venv/bin/python \
        --pyquda-python /public/home/huzhch_p/.39Pyquda/bin/python \
        --out-dir data/tmp/kunshan-bench/L24/sweep

The report includes both solve-only medians (the production quantity) and the
end-to-end process wall time (startup + gauge read + Clover/MG setup + solve).

SEVERE MEASUREMENT ERROR CORRECTION (2026-12-17): historical AC9R 6-cell MG rows
used the raw-point small-E fixed config (not `mg_best` E20/grid4444/nv3 +
`--tune-solver`) and QUDA ran with `QUDA_ENABLE_TUNING=0` (tune-off).  Those rows
are "other configs (small-E fixed, QUDA tune-off)" only, never "best config /
full tuned QUDA".  SECOND CORRECTION (2026-12-17 PM): small-E is a fake MG and
is removed entirely; aligned runs use --max-iter 5000 (old 1000 too low), solver
target 0.5x the acceptance gate (c64 5e-7 / c128 5e-9 vs gate 1e-6 / 1e-8),
explicit qcu-mg configuration, independent true_final_residual and
final_iterations.  For aligned measurements pass `--quda-tuning` with full
QUDA (`QUDA_ENABLE_TUNING=1`, warmup >= 1, preserve tunecache/logs) and use
`mg_best_c64`/`mg_best_c128` for cuda-qcu MG; see `logs/v202612170615.txt`
and the 2026-12-17 PM correction log.  THIRD CORRECTION (2026-12-17 evening):
the in-run MG null basis was silently corrupted because clover_odd_inv aliased
clover_even_inv while the new symmetric BiCGStab preconditioner used it as
A_oo^{-1}; mu8/mu10 hit FGMRES-GATE at window factor ~0.90 (L24 stout_laplace
c128: 1934 it / 9.3 s in-run vs 51 it / 1.94 s with the explicit cache; tuner
then picked mu35).  Do not publish MG rows without checking gate events and
an explicit-cache spot check; see `logs/v202612172050.txt` (new correction
log).
Setup is measured separately on both sides; it is never folded into the solve
median.  ``--mode abba`` runs a single pair in qcu/quda/quda/qcu order to
cancel node drift.

Strict gate semantics: PASS requires report ``status == PASS``, ``converged``
and independent ``true_residual <= 1.05 * tol``.  The QCU report's
``residual_acceptance`` is an internal dtype-floor value (e.g. c64
2.44140625e-4) recorded for inspection only; it never relaxes this gate.
All measured JSON artifacts are aggregated (without hand-typed values) by
``refer/huzc/make_measurements_workbook.py`` into
``docs/kunshan_pyquda_pyqucu_measurements-xlsx.md``.

Solution-level acceptance: pass ``--solution-compare`` to save canonical
solutions on both sides (QUDA writes .npy because the PyQUDA venv has no h5py)
and run ``refer/huzc/compare_solutions.py`` on every passing qcu/quda pair in
the same (ranks,dtype) group.  The default relative-L2 solution thresholds are
1e-4 (c64) and 1e-6 (c128).  The current PyQUDA/QUDA entrypoint writes the
canonical solution in the same spin basis as PyQCU; do NOT add the historical
--spin-transform V to benchmark_quda_lime_mpi.py on this path (tested L24 raw
point: no transform c64 2.60e-6 / c128 2.69e-8; with V 0.712).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]

DEFAULT_PYQCU_PYTHON = "/public/home/jiangxy_1/.venv/bin/python"
DEFAULT_PYQUDA_PYTHON = "/public/home/huzhch_p/.39Pyquda/bin/python"
DEFAULT_QUDA_PATH = (
    "/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906"
)

# ---------------------------------------------------------------------------
# Candidate configurations.
#
# ``dtype``/``tol`` are common to both sides.  ``extra`` is forwarded verbatim
# to the stock entry point; every option below exists on the current checkout.
#
# PyQCU: levels=1 is the fine-only production route (FGMRES + MR post-smoother);
# levels=2 builds/loads the Legacy-MG hierarchy.  ``bicgstab`` is kept as the
# fine reference arm.  ``two-stage`` runs a c64 MG stage and polishes in c128.
# QUDA: c64/c128 BiCGStab are the plain references; MG arms use QUDA's
# recursive multigrid.  A c128 MG arm is QUDA's standard mixed-precision path
# (double outer solver, single MG kernels); it is valid only if the installed
# QUDA build has the single-precision MG kernels.
# ---------------------------------------------------------------------------
QCU_CONFIGS: dict[str, dict[str, Any]] = {
    "bicg_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": ["--levels", "1", "--outer", "bicgstab"],
    },
    "fgmres_l1_post20_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--levels", "1", "--outer", "fgmres",
            "--mu-pre", "0", "--mu-post", "20",
        ],
    },
    "mg_l2_post20_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--levels", "2", "--outer", "fgmres",
            "--mu-pre", "0", "--mu-post", "20",
            "--dof", "12", "12", "--mg-grid", "2", "2", "2", "2",
            "--coarse-max-iter", "5",
        ],
    },
    "bicg_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": ["--levels", "1", "--outer", "bicgstab"],
    },
    # The standalone Clover BiCGStab entry (applyCloverBistabCgQcu via
    # pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py).  This is the only entry
    # that implements the opt-in G40 mixed-precision path; solve_case.py's
    # `--levels 1 --outer bicgstab` goes through applyCloverMultigridQcu
    # (run_bicgstab_l), where PYQCU_CLOVER_BISTABCG_MIXED is a no-op.
    "standalone_bicg_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "entry": "standalone_bicgstab",
        "extra": [],
    },
    "standalone_bicg_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "entry": "standalone_bicgstab",
        "extra": [],
    },
    # PyQCU's opt-in G40 mixed-precision c128 BiCGStab: c64 Krylov recursion
    # + c128 reliable truth-residual updates / polish (standalone solver,
    # independent of Legacy-MG).  Multi-rank is supported since 2026-12-16
    # (AC9R 4-rank L8 validation, logs/v202612160420.txt).
    "bicg_c128_mixed": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "entry": "standalone_bicgstab",
        "extra": [],
        "env": {
            "PYQCU_CLOVER_BISTABCG_MIXED": "1",
            "PYQCU_CLOVER_BISTABCG_MIXED_VERBOSE": "1",
        },
    },
    # Homogeneous c128 2-level MG (fine + in-run c128 coarse hierarchy).
    "mg_l2_post20_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--levels", "2", "--outer", "fgmres",
            "--mu-pre", "0", "--mu-post", "20",
            "--dof", "12", "12", "--mg-grid", "2", "2", "2", "2",
            "--coarse-max-iter", "5",
        ],
    },
    # Documented production best Legacy-MG set (docs/mg_legacy_tune_20261212.md,
    # skills/pyqcu-multigrid): E20, mg-grid 4x4x4x4, nv3, MR/FGMRES, cmi8,
    # ctol 1e9, restart 5, in-run hierarchy; the outer/mu_pre/mu_post winner
    # is selected on this exact operator by pyqcu.tools.tune (worker
    # --tune-solver).  c128 uses the c64 coarse + fine64 mixed path.
    "mg_best_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "omp_threads": 4,
        "extra": [
            "--levels", "2", "--outer", "fgmres", "--smoother", "mr",
            "--mu-pre", "0", "--mu-post", "20",
            "--dof", "12", "20", "--mg-grid", "4", "4", "4", "4",
            "--nv-iters", "3",
            "--coarse-max-iter", "8", "--coarse-tol-factor", "1e9",
            "--restart", "5",
            "--tune-solver", "--tune-budget", "600", "--tune-repeat", "1",
        ],
    },
    "mg_best_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "omp_threads": 4,
        "env": {
            "PYQCU_MG_COARSE_C64": "1",
            "PYQCU_MG_FINE64": "1",
        },
        "extra": [
            "--levels", "2", "--outer", "fgmres", "--smoother", "mr",
            "--mu-pre", "0", "--mu-post", "20",
            "--dof", "12", "20", "--mg-grid", "4", "4", "4", "4",
            "--nv-iters", "3",
            "--coarse-max-iter", "8", "--coarse-tol-factor", "1e9",
            "--restart", "5",
            "--tune-solver", "--tune-budget", "600", "--tune-repeat", "1",
        ],
    },
    # Legacy-MG mixed hierarchy (applyCloverMultigridQcu run_mixed():
    # c128 fine + c64 coarse/fine64, fixed outer=bicgstab, no tuning).
    # SEVERE TEST BUG CORRECTION (I31): this is a Legacy-MG solver, NOT the
    # standalone Clover BiCGStab solver (applyCloverBistabCgQcu G40).  The
    # historical config key "bicg_c128_mixed_mg" was a misnomer; renamed to
    # mg_mixed_hierarchy here.  Never compare these MG rows as QCU
    # mixed-precision BiCGStab data against bicg_c128.  Historical raw reports
    # still carry the old key string; no re-measurement was performed.
    "mg_mixed_hierarchy": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "omp_threads": 4,
        "env": {
            "PYQCU_MG_COARSE_C64": "1",
            "PYQCU_MG_FINE64": "1",
        },
        "extra": [
            "--levels", "2", "--outer", "bicgstab", "--smoother", "mr",
            "--mu-pre", "0", "--mu-post", "20",
            "--dof", "12", "20", "--mg-grid", "4", "4", "4", "4",
            "--nv-iters", "3",
            "--coarse-max-iter", "8", "--coarse-tol-factor", "1e9",
            "--restart", "5",
        ],
    },
    # Two-stage c128: the c64 MG stage + c128 polish.  PYQCU_MG_COARSE_C64=1
    # makes the worker's in-run hierarchy (no --coarse-cache) complex64 and
    # sets the stage runtime's _MG_NUM_LEVEL_; without it the stage stays at
    # 0 and applyCloverMultigridQcu rejects the run.  (The separate
    # build_full_mg_cache.py cold cache builder OOMed at L24 4-rank in job
    # 131306996; the in-run builder is the proven path.)
    "two_stage_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--levels", "2", "--outer", "fgmres",
            "--mu-pre", "0", "--mu-post", "20",
            "--dof", "12", "12", "--mg-grid", "2", "2", "2", "2",
            "--coarse-max-iter", "5",
            "--two-stage", "--two-stage-atol", "1e-5",
            "--two-stage-max-iter", "2000",
        ],
        "env": {"PYQCU_MG_COARSE_C64": "1"},
    },
}

QUDA_CONFIGS: dict[str, dict[str, Any]] = {
    "bicg_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": ["--solver", "bicgstab"],
    },
    "bicg_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": ["--solver", "bicgstab"],
    },
    # QUDA's mixed-precision c128 BiCGStab: double outer solve + true
    # residual, single sloppy Krylov vectors / preconditioner.  This is the
    # same composition PyQCU's bicg_c128_mixed implements.
    "bicg_c128_mixed": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "bicgstab",
            "--sloppy-precision", "single",
        ],
    },
    "mg_n6_post8_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "8",
        ],
    },
    "mg_n24_post8_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "24",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "8",
        ],
    },
    "mg_n6_post16_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "16",
        ],
    },
    "mg_n6_post8_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "8",
        ],
    },
    "mg_n24_post8_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "24",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "8",
        ],
    },
    # Additional QUDA MG candidates for the both-sides best-config search.
    "mg_n6_post4_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "4",
        ],
    },
    "mg_n6_post12_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "12",
        ],
    },
    "mg_n6_pre1_post8_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "1", "--nu-post", "8",
        ],
    },
    "mg_l3_n6_post8_c64": {
        "dtype": "c64",
        "tol": 1.0e-6,
        "extra": [
            "--solver", "mg", "--levels", "3", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "8",
        ],
    },
    "mg_n6_post4_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "4",
        ],
    },
    "mg_n6_post12_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "12",
        ],
    },
    "mg_n6_pre1_post8_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "mg", "--levels", "2", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "1", "--nu-post", "8",
        ],
    },
    "mg_l3_n6_post8_c128": {
        "dtype": "c128",
        "tol": 1.0e-8,
        "extra": [
            "--solver", "mg", "--levels", "3", "--nvec", "6",
            "--mg-block", "2", "2", "2", "2",
            "--nu-pre", "0", "--nu-post", "8",
        ],
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    return {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def _which(command: str, env: Mapping[str, str]) -> str | None:
    import shutil

    return shutil.which(command, path=env.get("PATH"))


def _parse_name_list(value: str, table: Mapping[str, Any]) -> list[str]:
    if value in ("all", "*"):
        return list(table)
    if value in ("none", ""):
        return []
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [name for name in names if name not in table]
    if unknown:
        raise SystemExit(
            f"unknown config(s): {', '.join(unknown)}; "
            f"available: {', '.join(table)}")
    return names


def _grid_for(ranks: int, lattice: Sequence[int], mode: str) -> list[int]:
    if ranks == 1:
        return [1, 1, 1, 1]
    if mode == "t":
        grid = [1, 1, 1, ranks]
        if lattice[3] % ranks == 0:
            return grid
        # Fall back to x when the time extent is not divisible by the rank
        # count; do not silently truncate the lattice.
        grid = [ranks, 1, 1, 1]
        if lattice[0] % ranks == 0:
            return grid
        raise SystemExit(
            f"cannot split lattice {list(lattice)} over {ranks} ranks in t or x")
    if mode == "x":
        return [ranks, 1, 1, 1]
    raise SystemExit(f"unsupported grid mode {mode!r}")


def _common_child_env() -> dict[str, str]:
    """Inherit the submitted environment but strip trace knobs and pin OMP."""
    env = dict(os.environ)
    for name in list(env):
        if "TRACE" in name and name.startswith(("PYQCU_", "QUDA_")):
            env.pop(name, None)
    env["OMP_NUM_THREADS"] = "1"
    # On a ROCm/DTK build the device-aware OpenMPI path is slower than the
    # pinned-host fallback (documented in pyqcu-env-ac9r); keep it off here.
    env["PYQCU_MPI_DEVICE_AWARE"] = "0"
    return env


def _qcu_env(args: argparse.Namespace, run_dir: Path) -> dict[str, str]:
    env = _common_child_env()
    repo = str(REPO)
    previous_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo + (":" + previous_pythonpath
                                if previous_pythonpath else "")
    lib_dirs = [str(REPO / "cpp/cuda/qcu"), str(REPO / "pyqcu/cuda")]
    previous_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        lib_dirs + ([previous_ld] if previous_ld else []))
    env["PYQCU_CUDA_LIB"] = str(REPO / "cpp/cuda/qcu/libqcu.so")
    kupl_lib = REPO / "cpp/kupl/qcu/libqcu.so"
    if kupl_lib.is_file():
        env["PYQCU_KUPL_LIB"] = str(kupl_lib)
    native_log_dir = run_dir / "native-logs"
    native_log_dir.mkdir(parents=True, exist_ok=True)
    env["QCU_LOG_DIR"] = str(native_log_dir)
    return env


def _quda_env(args: argparse.Namespace) -> dict[str, str]:
    env = _common_child_env()
    # The PyQUDA venv is python3.9; a checkout or python3.8 site-packages on
    # PYTHONPATH can shadow numpy/pyquda.  The QUDA entry point is executed by
    # absolute path and loads its own NumPy-only helpers, so an empty
    # PYTHONPATH is both sufficient and safe.
    env["PYTHONPATH"] = ""
    # The shared PyQUDA venv on Kunshan is cupy-only (it has no torch).  The
    # benchmark's array-backend knob defaults to torch for the repo's
    # torch-PyQUDA setup, so pin cupy here; a caller can override it.
    env.setdefault("PYQCU_QUDA_ARRAY_BACKEND", "cupy")
    quda_path = Path(env.get("QUDA_PATH", args.quda_path)).expanduser()
    lib_dir = quda_path / "lib"
    previous_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = str(lib_dir) + (
        ":" + previous_ld if previous_ld else "")
    env.setdefault("QUDA_PATH", str(quda_path))
    env.setdefault(
        "QUDA_RESOURCE_PATH",
        str(Path.home() / "quda-build/quda-resource/quda-mpi-gfx906"))
    # Historical default keeps QUDA_ENABLE_TUNING=0 so old tune-off
    # comparisons remain reproducible.  Aligned "full QUDA + tuned" runs
    # pass --quda-tuning: QUDA tunes kernels during warmup (warmups >= 1)
    # and steady samples are post-tuning; record the env on both sides.
    env["QUDA_ENABLE_TUNING"] = (
        "1" if bool(getattr(args, "quda_tuning", False)) else "0")
    return env


def _solver_tol(gate_tol: float) -> float:
    """Tighten the solver target to 0.5x the strict acceptance gate.

    2026-12-17 PM correction: stopping at 1e-6/1e-8 left independent true
    residuals at roughly 1.0-1.4x the gate; no solver may hide behind that.
    """
    return float(gate_tol) * 0.5


def _qcu_command(
    args: argparse.Namespace,
    config_name: str,
    ranks: int,
    grid: Sequence[int],
    run_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    config = QCU_CONFIGS[config_name]
    report = run_dir / "report.json"
    output = run_dir / "solution.h5"
    gate_tol = float(config["tol"])
    solver_tol = _solver_tol(gate_tol)
    if config.get("entry") == "standalone_bicgstab":
        # Direct MPI launch of the standalone applyCloverBistabCgQcu benchmark
        # (the only entry that implements the c128 G40 mixed-precision switch).
        command = [
            str(args.mpirun), "-np", str(ranks), "--oversubscribe",
            "--bind-to", "none",
            str(args.pyqcu_python), "-B",
            str(REPO / "pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py"),
            "--gauge", str(args.lime),
            "--lat", *(str(value) for value in args.lat),
            "--grid", *(str(value) for value in grid),
            "--mass", f"{args.mass:.17g}",
            "--csw", f"{args.csw:.17g}",
            "--t-boundary", str(args.t_boundary),
            "--dtype", str(config["dtype"]),
            "--atol", f"{solver_tol:.17g}",
            "--acceptance-atol", f"{gate_tol:.17g}",
            "--max-iter", str(args.max_iter),
            "--warmups", str(args.warmup),
            "--repeats", str(args.repeat),
            "--source", str(args.source),
            "--report", str(report),
            *(["--stout-nstep", "1", "--stout-rho", "0.125",
               "--stout-dir-ignore", "4", "--stout-staple-convention", "quda",
               "--stout-already-applied"]
              if getattr(args, "stout_applied", False) else []),
            *[str(item) for item in config.get("extra", [])],
        ]
        metadata = {
            "side": "qcu",
            "config": config_name,
            "dtype": config["dtype"],
            "tol": gate_tol,
            "solver_tol": solver_tol,
            "entry": "standalone_bicgstab",
            "solver": "standalone-bicgstab",
            "ranks": ranks,
            "grid": list(grid),
            "report": report,
            "output": None,
            "stout_applied": bool(getattr(args, "stout_applied", False)),
        }
        return command, metadata
    direct_flags: list[str] = []
    if args.qcu_gauge_direct:
        direct_flags.extend([
            "--gauge-direct", "--gauge-sha256", str(args.lime_sha256)])
    if args.qcu_source_direct:
        direct_flags.append("--source-direct")
    extra = [str(item) for item in config["extra"]]
    if config_name.startswith("mg_"):
        batch = (getattr(args, "qcu_mg_build_batch_size_c64", None)
                 if config["dtype"] == "c64"
                 else getattr(args, "qcu_mg_build_batch_size_c128", None))
        if batch is not None:
            extra.extend(["--build-batch-size", str(int(batch))])
    if (getattr(args, "stout_applied", False)):
        extra.extend(["--stout-nstep", "1", "--stout-rho", "0.125",
                      "--stout-dir-ignore", "4", "--stout-already-applied"])
    if "--tune-solver" in extra and "--tune-cache" not in extra:
        # One tune table per run_dir: the tune key has no source identity and
        # no gauge sha, so a shared table could reuse a winner measured on a
        # different source/gauge.  The tuner measures on the exact operator
        # of this run (the hierarchy is already built).
        extra.extend(["--tune-cache", str(run_dir / "tune.json")])
    command = [
        str(args.pyqcu_python), "-B",
        str(REPO / "pyqcu/testing/simple/mpi/solve_case.py"),
        "--backend", "cuda",
        "--gauge", str(args.lime),
        "--source", str(args.source),
        *direct_flags,
        "--lat", *(str(value) for value in args.lat),
        "--grid", *(str(value) for value in grid),
        "--ranks", str(ranks),
        "--mass", f"{args.mass:.17g}",
        "--csw", f"{args.csw:.17g}",
        "--t-boundary", str(args.t_boundary),
        "--dtype", str(config["dtype"]),
        "--atol", f"{solver_tol:.17g}",
        "--acceptance-atol", f"{gate_tol:.17g}",
        "--max-iter", str(args.max_iter),
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
        "--omp-threads", str(config.get("omp_threads", 1)),
        "--bind-to", "none",
        "--map-by", "slot",
        "--libqcu", "default",
        "--build-device", "cuda",
        "--mpirun", str(args.mpirun),
        "--report", str(report),
        *([] if getattr(args, "no_solution_output", False)
          else ["--output", str(output)]),
        *(["--skip-solution-output"]
          if getattr(args, "no_solution_output", False) else []),
        *extra,
    ]
    metadata = {
        "side": "qcu",
        "config": config_name,
        "dtype": config["dtype"],
        "tol": gate_tol,
        "solver_tol": solver_tol,
        "entry": "solve_case",
        "solver": "legacy-mg" if any(
            item in config["extra"] for item in ("--levels",)) else "fgmres",
        "ranks": ranks,
        "grid": list(grid),
        "report": report,
        "output": (None if getattr(args, "no_solution_output", False)
                   else output),
        "stout_applied": bool(getattr(args, "stout_applied", False)),
        "omp_threads": int(config.get("omp_threads", 1)),
    }
    return command, metadata


def _quda_command(
    args: argparse.Namespace,
    config_name: str,
    ranks: int,
    grid: Sequence[int],
    run_dir: Path,
) -> tuple[list[str], dict[str, Any]]:
    config = QUDA_CONFIGS[config_name]
    report = run_dir / "report.json"
    gate_tol = float(config["tol"])
    solver_tol = _solver_tol(gate_tol)
    # The Kunshan PyQUDA venv has no h5py, so QUDA writes canonical .npy
    # solutions; compare_solutions.py reads both .npy and PyQCU HDF5.
    solution_output = (
        None if getattr(args, "no_solution_output", False)
        else run_dir / "solution.npy")
    command = [
        str(args.mpirun), "-np", str(ranks), "--oversubscribe",
        "--bind-to", "none",
        str(args.pyquda_python), "-B",
        str(REPO / "pyqcu/testing/quda/benchmark_quda_lime_mpi.py"),
        "--gauge", str(args.lime),
        "--lat", *(str(value) for value in args.lat),
        "--grid", *(str(value) for value in grid),
        "--mass", f"{args.mass:.17g}",
        "--csw", f"{args.csw:.17g}",
        "--t-boundary", str(args.t_boundary),
        "--dtype", str(config["dtype"]),
        "--tol", f"{gate_tol:.17g}",
        "--solve-tol", f"{solver_tol:.17g}",
        "--max-iter", str(args.max_iter),
        "--source", str(args.quda_source),
        "--warmups", str(args.warmup),
        "--repeats", str(args.repeat),
        *(["--quda-tuning"]
          if bool(getattr(args, "quda_tuning", False)) else []),
        "--report", str(report),
        *(["--solution-output", str(solution_output)]
          if solution_output is not None else []),
        *(["--stout-steps", "1", "--stout-rho", "0.125",
           "--stout-dir-ignore", "4", "--stout-already-applied"]
          if getattr(args, "stout_applied", False) else []),
        *[str(item) for item in config["extra"]],
    ]
    metadata = {
        "side": "quda",
        "config": config_name,
        "dtype": config["dtype"],
        "tol": gate_tol,
        "solver_tol": solver_tol,
        "solver": config["extra"][1] if config["extra"][0] == "--solver" else "?",
        "ranks": ranks,
        "grid": list(grid),
        "report": report,
        "solution_output": (str(solution_output)
                            if solution_output is not None else None),
        "stout_applied": bool(getattr(args, "stout_applied", False)),
        "quda_tuning": bool(getattr(args, "quda_tuning", False)),
    }
    return command, metadata


def _run_process(
    command: Sequence[str],
    env: Mapping[str, str],
    run_dir: Path,
    timeout: float,
) -> dict[str, Any]:
    """Run one child, capture its log, and kill the whole group on timeout."""
    run_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = run_dir / "stdout.txt"
    stderr_path = run_dir / "stderr.txt"
    started = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout, \
            stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            list(command), cwd=REPO, env=dict(env), text=True,
            stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                returncode = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                returncode = process.wait()
    seconds = time.perf_counter() - started
    return {
        "returncode": int(returncode),
        "timed_out": bool(timed_out),
        "end_to_end_seconds": round(seconds, 6),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


_MIXED_RE = re.compile(
    r"mixed c64_iters=(\d+) c128_polish=(\d+) reliable_updates=(\d+) "
    r"converged=(\d+) broken=(\d+)")


def _mixed_evidence(path: Any) -> dict[str, Any] | None:
    """Return the last PyQCU mixed-BiCGStab verbose line, if any."""
    if not path:
        return None
    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    matches = _MIXED_RE.findall(text)
    if not matches:
        return None
    c64_iters, polish, updates, converged, broken = (
        int(item) for item in matches[-1])
    return {
        "c64_iterations": c64_iters,
        "c128_polish_iterations": polish,
        "reliable_updates": updates,
        "converged": bool(converged),
        "broken": bool(broken),
        "raw": matches[-1],
    }


def _tail(path: Path, lines: int = 8) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_qcu_standalone(
        report: Mapping[str, Any], process: Mapping[str, Any],
        metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Parse pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py's report."""
    status = str(report.get("status", "MISSING"))
    if (bool(process.get("timed_out"))
            or process.get("returncode") not in (0, None)):
        if status == "PASS":
            status = "FAIL"
    ranks = report.get("ranks") or []
    residuals: list[float] = []
    rank_samples: list[list[float]] = []
    setup: dict[str, Any] = {}
    for index, item in enumerate(ranks):
        if not isinstance(item, Mapping):
            continue
        residual = _number(
            (item.get("independent_true_residual") or {}).get("value"))
        if residual is not None:
            residuals.append(residual)
        timings = item.get("timings") or {}
        solve_t = ((timings.get("clover_schur_bistabcg_solve") or {})
                   .get("steady") or {})
        values = []
        for sample in solve_t.get("samples") or []:
            if isinstance(sample, Mapping):
                value = _number(sample.get("operation_seconds"))
                if value is not None:
                    values.append(value)
        if values:
            rank_samples.append(values)
        if index == 0:
            for phase in ("clover_setup_even", "clover_setup_odd"):
                cold = ((timings.get(phase) or {}).get("cold") or {})
                life = cold.get("lifecycle_seconds") or {}
                setup[phase + "_cold_lifecycle_seconds"] = _number(
                    life.get("median"))
    true_residual = max(residuals) if residuals else None
    tolerance = _number(metadata.get("tol"))
    passes = (
        status == "PASS" and true_residual is not None
        and tolerance is not None and true_residual <= tolerance * 1.05
    )
    strong = report.get("strong_scaling") or {}
    solve = _number(strong.get("solver_steady_operation_seconds_max_rank"))
    native_iters: list[int] = []
    if ranks and isinstance(ranks[0], Mapping):
        native = ranks[0].get("solver_native") or {}
        raw_iters = native.get("iterations")
        if isinstance(raw_iters, list):
            native_iters = [int(item) for item in raw_iters
                            if isinstance(item, (int, float))]
    samples: list[float] = []
    if rank_samples:
        length = min(len(values) for values in rank_samples)
        samples = [max(values[i] for values in rank_samples)
                   for i in range(length)]
    return {
        "status": status,
        "pass": bool(passes),
        "converged": status == "PASS",
        "true_residual": true_residual,
        "tol": tolerance,
        "iterations": strong.get("solver_iterations_median"),
        "iterations_per_solve": native_iters,
        "iterations_total": (sum(native_iters) if native_iters else None),
        "iterations_source": "standalone report solver_native.iterations",
        "outer": "standalone-bicgstab",
        "levels": 1,
        "dtype": metadata.get("dtype"),
        "solve_median_seconds": solve,
        "solve_mad_seconds": None,
        "solve_samples": samples,
        "solve_min_seconds": min(samples) if samples else None,
        "solve_max_seconds": max(samples) if samples else None,
        "warmup_seconds": None,
        "setup": setup or None,
        "two_stage_seconds": None,
        "mixed_precision_evidence": _mixed_evidence(
            process.get("stdout")),
        "mpi_size": len(ranks) if ranks else None,
        "grid": metadata.get("grid"),
        "report": str(metadata["report"]),
        "process": dict(process),
        "stderr_tail": _tail(Path(process["stderr"])),
        "stdout_tail": _tail(Path(process.get("stdout", "/dev/null"))),
    }


def _stdout_iterations(path: Any) -> list[int]:
    """Extract per-solve outer iteration counts from a captured stdout."""
    if not path:
        return []
    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    values = [int(value) for value in re.findall(
        r"Total FGMRES iters:\s*(\d+)", text)]
    if not values:
        values = [int(value) for value in re.findall(
            r"Total iterations:\s*(\d+)", text)]
    if not values:
        values = [int(value) for value in re.findall(
            r"Mixed-precision BiCGStab:\s*(\d+)\s+fine iterations",
            text)]
    return values


def _parse_qcu(report: Mapping[str, Any], process: Mapping[str, Any],
               metadata: Mapping[str, Any]) -> dict[str, Any]:
    if metadata.get("entry") == "standalone_bicgstab":
        return _parse_qcu_standalone(report, process, metadata)
    samples = report.get("wall_seconds_samples") or []
    samples = [float(item) for item in samples
               if isinstance(item, (int, float))]
    true_residual = _number(report.get("final_true_residual"))
    tolerance = _number(metadata.get("tol"))
    acceptance = report.get("residual_acceptance")
    converged = bool(report.get("converged"))
    status = str(report.get("status", "MISSING"))
    if (bool(process.get("timed_out"))
            or process.get("returncode") not in (0, None)):
        # A child that aborted before writing a fresh report may leave an
        # older PASS report on disk; never let that stale file pass the gate.
        if status == "PASS":
            status = "FAIL"
    passes = (
        status == "PASS" and converged and true_residual is not None
        and tolerance is not None and true_residual <= tolerance * 1.05
    )
    iterations = _number(report.get("iterations"))
    iterations_per_solve = report.get("iterations_per_solve")
    if not isinstance(iterations_per_solve, list):
        iterations_per_solve = _stdout_iterations(process.get("stdout"))
    iterations_per_solve = [int(value) for value in iterations_per_solve]
    if iterations is None and iterations_per_solve:
        iterations = iterations_per_solve[-1]
    if iterations is None and _number(report.get("fgmres_iterations_total")):
        solves = int(report.get("warmup_runs") or 0) + int(
            report.get("timed_samples") or 0)
        if solves > 0:
            iterations = int(round(
                float(report["fgmres_iterations_total"]) / solves))
    iterations_total = _number(report.get("iterations_total"))
    if iterations_total is None and iterations_per_solve:
        iterations_total = sum(iterations_per_solve)
    iterations_source = report.get("iterations_source")
    if iterations_source is None and iterations_per_solve:
        iterations_source = "captured stdout: per-solve iteration lines"
    return {
        "status": status,
        "pass": bool(passes),
        "converged": converged,
        "true_residual": true_residual,
        "tol": tolerance,
        "acceptance": acceptance,
        # Per-solve outer iteration count (median of timed samples) plus the
        # full per-solve list (warmup included).  Covers FGMRES and the
        # BiCGStab MG outer; the old fgmres_iterations_total summed over
        # samples and is no longer used as the per-solve value.
        "iterations": int(iterations) if iterations is not None else None,
        "iterations_per_solve": iterations_per_solve,
        "iterations_total": (
            int(iterations_total) if iterations_total is not None else None),
        "iterations_source": iterations_source,
        "outer": report.get("outer"),
        "mu_pre": report.get("mu_pre"),
        "mu_post": report.get("mu_post"),
        "tuning": report.get("tuning"),
        "levels": report.get("levels"),
        "dtype": report.get("dtype"),
        "solve_median_seconds": _number(report.get("wall_seconds")),
        "solve_mad_seconds": _number(report.get("wall_seconds_mad")),
        "solve_samples": samples,
        "solve_min_seconds": min(samples) if samples else None,
        "solve_max_seconds": max(samples) if samples else None,
        "warmup_seconds": report.get("warmup_seconds"),
        "setup": report.get("in_run_setup"),
        "two_stage_seconds": report.get("two_stage_seconds"),
        # Evidence that the opt-in c128 BiCGStab mixed path actually ran
        # (PYQCU_CLOVER_BISTABCG_MIXED=1).  Absent for every other arm.
        "mixed_precision_evidence": _mixed_evidence(
            process.get("stdout")),
        "preconditioner_gate_events": report.get("preconditioner_gate_events"),
        "mpi_size": report.get("mpi_size"),
        "grid": report.get("grid"),
        "report": str(metadata["report"]),
        "process": dict(process),
        "stderr_tail": _tail(Path(process["stderr"])),
        "stdout_tail": _tail(Path(process.get("stdout", "/dev/null"))),
    }


def _parse_quda(report: Mapping[str, Any], process: Mapping[str, Any],
                metadata: Mapping[str, Any]) -> dict[str, Any]:
    # Current reports group the three phases under ``phases``; older AC9R
    # reports put ``steady``/``gauge_load_setup`` at the top level.  Accept
    # both so the same orchestrator reads historical and current JSON.
    phases = report.get("phases") or {}
    steady = report.get("steady") or phases.get("steady") or {}
    distributed = steady.get("distributed_wall") or {}
    samples_raw = steady.get("samples") or []
    samples = [_number(item.get("max_wall_seconds"))
               for item in samples_raw if isinstance(item, Mapping)]
    samples = [item for item in samples if item is not None]
    last = samples_raw[-1] if samples_raw else {}
    true_residual = _number(
        last.get("true_res_max") if isinstance(last, Mapping) else None)
    tolerance = _number(metadata.get("tol"))
    status = str(report.get("status", "MISSING"))
    if (bool(process.get("timed_out"))
            or process.get("returncode") not in (0, None)):
        # An MPI abort can leave the previous run's report on disk; the child
        # return code is authoritative, so a stale PASS must not survive.
        if status == "PASS":
            status = "FAIL"
    passes = (
        status == "PASS" and true_residual is not None
        and tolerance is not None and true_residual <= tolerance * 1.05
    )
    iterations = last.get("iterations_by_rank") if isinstance(last, Mapping) else None
    if isinstance(iterations, list) and iterations:
        iteration_value = max(int(item) for item in iterations)
    else:
        iteration_value = None
    iteration_samples = []
    for sample in samples_raw:
        if isinstance(sample, Mapping):
            values = sample.get("iterations_by_rank")
            if isinstance(values, list) and values:
                iteration_samples.append(max(int(item) for item in values))
    setup = (report.get("gauge_load_setup")
             or phases.get("gauge_load_setup") or {})
    # Current reports put the per-rank precision contract under
    # mpi.ranks[].parameter_contract; older reports had it at top level.
    rank_records = (report.get("mpi") or {}).get("ranks") or []
    contract: Mapping[str, Any] = {}
    if rank_records and isinstance(rank_records[0], Mapping):
        contract = rank_records[0].get("parameter_contract") or {}
    if not contract:
        contract = report.get("parameter_contract") or {}
    return {
        "status": status,
        "pass": bool(passes),
        "converged": status == "PASS",
        "true_residual": true_residual,
        "tol": tolerance,
        "iterations": iteration_value,
        "iterations_by_rank": iterations,
        "iterations_per_solve": iteration_samples,
        "iterations_source": "QUDA steady.samples[].iterations_by_rank (max rank)",
        "dtype": metadata.get("dtype"),
        "solve_median_seconds": _number(distributed.get("median_seconds")),
        "solve_mad_seconds": _number(distributed.get("mad_seconds")),
        "solve_samples": samples,
        "solve_min_seconds": min(samples) if samples else None,
        "solve_max_seconds": max(samples) if samples else None,
        "setup_median_seconds": _number(setup.get("median_seconds")),
        "setup_max_seconds": _number(setup.get("max_seconds")),
        "setup_seconds_by_rank": setup.get("seconds_by_rank"),
        "solver": report.get("solver"),
        "mg_controls": report.get("mg_controls"),
        "mixed_precision_mg": contract.get("mixed_precision_mg"),
        "cuda_precision": contract.get("cuda_precision"),
        "cuda_sloppy_precision": contract.get("cuda_sloppy_precision"),
        "quda_enable_tuning_environment": contract.get(
            "quda_enable_tuning_environment"),
        "mpi_size": report.get("mpi_size"),
        "grid": report.get("grid"),
        "report": str(metadata["report"]),
        "process": dict(process),
        "stderr_tail": _tail(Path(process["stderr"])),
        "stdout_tail": _tail(Path(process.get("stdout", "/dev/null"))),
    }


def _format_seconds(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "—"
    if number < 0.01:
        return f"{number * 1e3:.2f} ms"
    if number < 10.0:
        return f"{number:.4f} s"
    return f"{number:.2f} s"


def _format_residual(value: Any) -> str:
    number = _number(value)
    return "—" if number is None else f"{number:.3e}"


def _write_markdown(summary: Mapping[str, Any], path: Path) -> None:
    lines: list[str] = [
        "# PyQCU vs PyQUDA/QUDA same-input benchmark",
        "",
        f"- generated: `{summary['generated_utc']}`",
        f"- host: `{summary['job']['host']}` · Slurm job: "
        f"`{summary['job'].get('slurm_job_id') or 'unset'}`",
        f"- LIME: `{summary['inputs']['lime']['path']}` "
        f"(sha256 `{summary['inputs']['lime']['sha256'][:16]}…`)",
        f"- source: `{summary['inputs']['source']['path']}` "
        f"(sha256 `{summary['inputs']['source']['sha256'][:16]}…`)",
        f"- mass = `{summary['inputs']['mass']}` · csw = "
        f"`{summary['inputs']['csw']}` · t-boundary = "
        f"`{summary['inputs']['t_boundary']}`",
        f"- protocol: warmup = `{summary['protocol']['warmup']}`, "
        f"repeat = `{summary['protocol']['repeat']}`, "
        f"max-iter = `{summary['protocol']['max_iter']}`",
        "",
        "## Runs",
        "",
        "| ranks | side | config | dtype | tol | iters | true residual | "
        "setup | solve median | solve [min,max] | end-to-end | status |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for run in summary["runs"]:
        parsed = run.get("parsed") or {}
        samples = parsed.get("solve_samples") or []
        sample_range = (
            f"{_format_seconds(min(samples))} – {_format_seconds(max(samples))}"
            if samples else "—")
        setup = parsed.get("setup_median_seconds")
        if setup is None and isinstance(parsed.get("setup"), Mapping):
            # PyQCU in-run setup dict: 'seconds' is a single sub-phase
            # (coarse construction); 'total_seconds' is the whole hierarchy
            # setup (null vectors + stencil + patches), matching the
            # documented in_run_setup total.
            setup = parsed["setup"].get(
                "total_seconds", parsed["setup"].get("seconds"))
        lines.append(
            f"| {run['ranks']} | {run['side']} | `{run['config']}` | "
            f"`{run['dtype']}` | {run['tol']:.0e} | "
            f"{parsed.get('iterations') if parsed.get('iterations') is not None else '—'} | "
            f"{_format_residual(parsed.get('true_residual'))} | "
            f"{_format_seconds(setup)} | "
            f"{_format_seconds(parsed.get('solve_median_seconds'))} | "
            f"{sample_range} | "
            f"{_format_seconds(run.get('process', {}).get('end_to_end_seconds'))} | "
            f"{parsed.get('status', 'MISSING')}"
            f"{'' if parsed.get('pass') else ' (gate FAIL)'} |")
    solution_cmp = summary.get("solution_compare")
    if solution_cmp:
        lines += ["", "## Solution vector comparison", "",
                  f"- pair mode: `{solution_cmp.get('pair_mode')}`; "
                  f"gate pass: `{solution_cmp.get('pass')}`; "
                  f"tolerance: `{solution_cmp.get('tolerance_by_dtype')}`", "",
                  "| ranks | dtype | qcu config | quda config | rel L2 | rel max | "
                  "norm ratio | tol | pass | note |",
                  "|---:|---|---|---|---:|---:|---:|---:|---|---|"]
        for item in solution_cmp.get("comparisons", []):
            metrics = item.get("metrics") or {}
            lines.append(
                f"| {item.get('ranks')} | {item.get('dtype')} | "
                f"`{item.get('qcu_config')}` | `{item.get('quda_config')}` | "
                f"{metrics.get('relative_l2', '—')} | "
                f"{metrics.get('relative_max_abs', '—')} | "
                f"{metrics.get('norm_ratio_qcu_over_quda', '—')} | "
                f"{item.get('solution_tolerance')} | {item.get('pass')} | "
                f"{item.get('error', '') or ''} |")
        lines.append("")
    lines += ["", "## Best passing configuration per side", ""]
    for group in ("c64", "c128"):
        lines.append(f"### {group}")
        lines.append("")
        lines.append("| ranks | side | config | solve median | true residual |")
        lines.append("|---:|---|---|---:|---:|")
        for side in ("qcu", "quda"):
            entry = summary["best"].get(group, {}).get(side)
            if not entry:
                lines.append(f"| — | {side} | no passing run | — | — |")
                continue
            lines.append(
                f"| {entry['ranks']} | {side} | `{entry['config']}` | "
                f"{_format_seconds(entry['solve_median_seconds'])} | "
                f"{_format_residual(entry['true_residual'])} |")
        lines.append("")
    lines += ["", "### Best passing configuration per rank", ""]
    for group in ("c64", "c128"):
        lines += [f"#### {group}", "",
                  "| ranks | side | config | solve median | true residual |",
                  "|---:|---|---|---:|---:|"]
        ranked = summary["best"].get("by_rank", {}).get(group, {})
        for key in sorted(ranked, key=lambda item: int(item[1:])):
            for side in ("qcu", "quda"):
                entry = ranked[key].get(side)
                if not entry:
                    lines.append(f"| {key[1:]} | {side} | no passing run | — | — |")
                    continue
                lines.append(
                    f"| {key[1:]} | {side} | `{entry['config']}` | "
                    f"{_format_seconds(entry['solve_median_seconds'])} | "
                    f"{_format_residual(entry['true_residual'])} |")
        lines.append("")
    lines += [
        "Solve median is the per-run distributed wall time (max over ranks per "
        "sample, then median over steady samples), excluding gauge/Clover/MG "
        "setup. End-to-end is the measured child-process wall time and includes "
        "interpreter startup, LIME/source I/O and setup. Do not read a c64 row "
        "against a c128 row as an accuracy-equivalent comparison.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _compare_solutions(args: argparse.Namespace,
                       runs: Sequence[Mapping[str, Any]],
                       out_dir: Path) -> dict[str, Any]:
    """Compare passing PyQCU/QUDA solution fields pairwise (same ranks/dtype)."""
    cmp_dir = out_dir / "solution_compare"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[int, str, float], list[Mapping[str, Any]]] = {}
    for run in runs:
        parsed = run.get("parsed") or {}
        if not parsed.get("pass"):
            continue
        key = (int(run["ranks"]), str(run["dtype"]), float(run["tol"]))
        groups.setdefault(key, []).append(run)
    comparisons: list[dict[str, Any]] = []
    unpaired: list[dict[str, Any]] = []
    for (ranks, dtype, tol), members in sorted(groups.items()):
        buckets: dict[str, dict[str, Mapping[str, Any]]] = {"qcu": {}, "quda": {}}
        for run in members:
            side = str(run["side"])
            if side not in buckets:
                continue
            cfg = str(run["config"])
            bucket = buckets[side]
            current = bucket.get(cfg)
            if current is None:
                bucket[cfg] = run
                continue
            med_new = _number((run.get("parsed") or {}).get("solve_median_seconds"))
            med_old = _number((current.get("parsed") or {}).get("solve_median_seconds"))
            if med_new is not None and (med_old is None or med_new < med_old):
                bucket[cfg] = run
        if not buckets["qcu"] or not buckets["quda"]:
            unpaired.append({"ranks": ranks, "dtype": dtype, "tol": tol,
                             "qcu_configs": sorted(buckets["qcu"]),
                             "quda_configs": sorted(buckets["quda"]),
                             "note": "only one side has a passing strict-gate run"})
            continue

        def select(bucket: dict[str, Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
            if args.solution_pair_mode == "all":
                return bucket
            def rank_key(item: tuple[str, Mapping[str, Any]]) -> tuple[float, str]:
                med = _number((item[1].get("parsed") or {}).get("solve_median_seconds"))
                return (med if med is not None else float("inf"), item[0])
            best_cfg, best_run = min(bucket.items(), key=rank_key)
            return {best_cfg: best_run}

        qcu_selected = select(buckets["qcu"])
        quda_selected = select(buckets["quda"])
        for qcfg, qrun in sorted(qcu_selected.items()):
            for dcfg, drun in sorted(quda_selected.items()):
                qpath = qrun.get("solution_file")
                dpath = drun.get("solution_file")
                sol_tol = float(args.solution_tol_c64 if dtype == "c64"
                                else args.solution_tol_c128)
                report = cmp_dir / f"r{ranks}_{dtype}_{qcfg}_vs_{dcfg}.json"
                item: dict[str, Any] = {
                    "ranks": ranks, "dtype": dtype, "tol": tol,
                    "solution_tolerance": sol_tol,
                    "qcu_config": qcfg, "quda_config": dcfg,
                    "qcu_run_index": qrun.get("index"),
                    "quda_run_index": drun.get("index"),
                    "qcu_solution": qpath, "quda_solution": dpath,
                    "report": str(report),
                    "metrics": None, "pass": False,
                }
                if not qpath or not Path(str(qpath)).is_file() or \
                        not dpath or not Path(str(dpath)).is_file():
                    item["error"] = "missing solution file for one side"
                    comparisons.append(item)
                    continue
                command = [
                    str(args.pyqcu_python), "-B",
                    str(REPO / "refer/huzc/compare_solutions.py"),
                    "--qcu", str(qpath), "--quda", str(dpath),
                    "--out", str(report),
                    "--label", f"r{ranks} {dtype} {qcfg} vs {dcfg}",
                ]
                try:
                    completed = subprocess.run(
                        command, capture_output=True, text=True,
                        timeout=args.timeout, check=False)
                    if completed.returncode != 0:
                        raise RuntimeError(
                            (completed.stderr or completed.stdout)[-500:])
                    payload = json.loads(report.read_text(encoding="utf-8"))
                    metrics = payload.get("metrics") or {}
                    rel_l2 = _number(metrics.get("relative_l2"))
                    item["metrics"] = metrics
                    item["qcu_solution_sha256"] = (payload.get("qcu") or {}).get("sha256")
                    item["quda_solution_sha256"] = (payload.get("quda") or {}).get("sha256")
                    item["pass"] = bool(rel_l2 is not None and rel_l2 <= sol_tol)
                    if not item["pass"]:
                        item["error"] = (
                            f"relative_l2={rel_l2} exceeds {sol_tol}")
                except Exception as exc:  # noqa: BLE001
                    item["error"] = f"{type(exc).__name__}: {exc}"
                comparisons.append(item)
    deleted: list[str] = []
    if args.delete_solutions:
        paths = {str(run.get("solution_file")) for run in runs
                 if run.get("solution_file")}
        for path in sorted(paths):
            p = Path(path)
            if p.is_file():
                try:
                    p.unlink()
                    deleted.append(path)
                except OSError:
                    pass
    passed = bool(comparisons) and all(item["pass"] for item in comparisons)
    return {
        "enabled": True,
        "pass": passed,
        "pair_mode": args.solution_pair_mode,
        "tolerance_by_dtype": {
            "c64": float(args.solution_tol_c64),
            "c128": float(args.solution_tol_c128),
        },
        "comparisons": comparisons,
        "unpaired_groups": unpaired,
        "deleted_solutions": deleted,
    }


def _select_best(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pick the fastest passing arm per (dtype, side) and per rank."""
    best: dict[str, Any] = {
        "c64": {"qcu": None, "quda": None},
        "c128": {"qcu": None, "quda": None},
        "by_rank": {"c64": {}, "c128": {}},
    }
    for run in runs:
        parsed = run.get("parsed") or {}
        if not parsed.get("pass"):
            continue
        group = "c64" if run["dtype"] == "c64" else "c128"
        median = _number(parsed.get("solve_median_seconds"))
        if median is None:
            continue
        candidate = {
            "ranks": run["ranks"],
            "config": run["config"],
            "solve_median_seconds": median,
            "true_residual": parsed.get("true_residual"),
            "iterations": parsed.get("iterations"),
        }
        per_rank = best["by_rank"][group].setdefault(
            f"r{run['ranks']}", {"qcu": None, "quda": None})
        for bucket in (best[group], per_rank):
            current = bucket[run["side"]]
            if current is None or median < current["solve_median_seconds"]:
                bucket[run["side"]] = candidate
    return best


def _build_plan(
    args: argparse.Namespace,
) -> list[tuple[str, str]]:
    qcu_names = _parse_name_list(args.qcu_configs, QCU_CONFIGS)
    quda_names = _parse_name_list(args.quda_configs, QUDA_CONFIGS)
    if args.mode == "abba":
        if len(qcu_names) != 1 or len(quda_names) != 1:
            raise SystemExit(
                "--mode abba requires exactly one --qcu-configs and one "
                "--quda-configs entry")
        sequence: list[tuple[str, str]] = []
        for _ in range(args.cycles):
            sequence.extend([
                ("qcu", qcu_names[0]),
                ("quda", quda_names[0]),
                ("quda", quda_names[0]),
                ("qcu", qcu_names[0]),
            ])
        return sequence
    plan: list[tuple[str, str]] = []
    for index in range(max(len(qcu_names), len(quda_names))):
        if index < len(qcu_names):
            plan.append(("qcu", qcu_names[index]))
        if index < len(quda_names):
            plan.append(("quda", quda_names[index]))
    return plan


def _environment_fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    env = dict(os.environ)
    quda_path = Path(env.get("QUDA_PATH", args.quda_path)).expanduser()
    libquda = quda_path / "lib/libquda.so"
    libqcu = REPO / "cpp/cuda/qcu/libqcu.so"
    record: dict[str, Any] = {
        "host": socket.gethostname(),
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "slurm_partition": env.get("SLURM_JOB_PARTITION"),
        "slurm_job_gpus": env.get("SLURM_JOB_GPUS"),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "rocm_path": env.get("ROCM_PATH"),
        "dtk_version": env.get("DTK_VERSION"),
        "quda_path": str(quda_path),
        "quda_enable_tuning": env.get("QUDA_ENABLE_TUNING"),
        "quda_resource_path": env.get("QUDA_RESOURCE_PATH"),
        "ucx_modules": env.get("UCX_MODULES"),
        "mpirun": _which(str(args.mpirun), env),
        "pyqcu_python": str(args.pyqcu_python),
        "pyquda_python": str(args.pyquda_python),
    }
    if libquda.is_file():
        record["libquda"] = _file_record(libquda)
    if libqcu.is_file():
        record["libqcu"] = _file_record(libqcu)
    for label, python in (("pyqcu_python", args.pyqcu_python),
                          ("pyquda_python", args.pyquda_python)):
        try:
            completed = subprocess.run(
                [str(python), "-c",
                 "import sys; print(sys.version.split()[0])"],
                capture_output=True, text=True, timeout=30, check=False)
            record[f"{label}_version"] = completed.stdout.strip() or None
        except (OSError, subprocess.TimeoutExpired):
            record[f"{label}_version"] = None
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lime", required=True, help="global LIME gauge")
    parser.add_argument("--source", required=True,
                        help="canonical HDF5 source [spin,color,x,y,z,t] "
                             "(PyQCU input)")
    parser.add_argument("--quda-source", default=None,
                        help="QUDA source; defaults to --source.  Use a .npy "
                             "twin when the read-only PyQUDA venv has no h5py.")
    parser.add_argument("--lat", nargs=4, type=int, required=True)
    parser.add_argument("--mass", type=float, required=True)
    parser.add_argument("--csw", type=float, required=True)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1)
    parser.add_argument("--max-iter", type=int, default=5000,
                        help="max iterations per solve; 5000 required after the "
                             "2026-12-17 PM correction (old 1000/2000 too low)")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--ranks", nargs="+", type=int, default=(1, 2, 4))
    parser.add_argument("--grid-mode", choices=("t", "x"), default="t",
                        help="process-grid orientation; t-only is the measured "
                             "fastest PyQCU split on L24x64")
    parser.add_argument("--grid-xyzt", nargs=4, type=int, default=None,
                        help="explicit process grid [x,y,z,t] (e.g. 2 1 1 4 for "
                             "L48 best-MG verification); overrides --grid-mode")
    parser.add_argument("--qcu-mg-build-batch-size-c64", type=int, default=None,
                        help="pass --build-batch-size for PyQCU c64 MG configs")
    parser.add_argument("--qcu-mg-build-batch-size-c128", type=int, default=None,
                        help="pass --build-batch-size for PyQCU c128 MG configs")
    parser.add_argument("--qcu-mg-fine64", choices=("default", "on", "off"),
                        default="default",
                        help="override PYQCU_MG_FINE64 for PyQCU MG configs")
    parser.add_argument(
        "--quda-tuning", action="store_true",
        help="enable QUDA kernel autotuning (QUDA_ENABLE_TUNING=1) and pass "
             "--quda-tuning to the QUDA benchmark; --warmup must be >= 1 so "
             "steady samples are post-tuning.  Default off preserves old "
             "tune-off comparisons; aligned Kunshan measurements require it")
    parser.add_argument("--qcu-gauge-direct", action="store_true",
                        help="PyQCU reads rank-local LIME slabs (required for "
                             "L48: a full read per rank is 5.7 GB)")
    parser.add_argument("--qcu-source-direct", action="store_true",
                        help="PyQCU reads the source HDF5 in place instead of "
                             "copying it into the work directory")
    parser.add_argument(
        "--stout-applied", action="store_true",
        help="the --lime file is already stout-smeared (stout 1 x 0.125, "
             "dir_ignore=4, staple_convention=quda): record the provenance "
             "on both sides without re-smearing")
    parser.add_argument(
        "--no-solution-output", action="store_true",
        help="omit --output for PyQCU runs and --solution-output for QUDA "
             "(uses the shared case work-dir solution instead of writing one "
             "solution per matrix cell)")
    parser.add_argument(
        "--solution-compare", action="store_true",
        help="after the runs, compare each passing PyQCU/QUDA solution pair "
             "element by element (refer/huzc/compare_solutions.py) and make "
             "the summary fail if any pair misses the solution tolerance")
    parser.add_argument(
        "--solution-tol-c64", type=float, default=1.0e-4,
        help="relative L2 solution-difference threshold for c64 (default 1e-4)")
    parser.add_argument(
        "--solution-tol-c128", type=float, default=1.0e-6,
        help="relative L2 solution-difference threshold for c128 (default 1e-6)")
    parser.add_argument(
        "--solution-pair-mode", choices=("all", "best"), default="all",
        help="compare all passing qcu/quda config combinations or only the "
             "fastest passing pair per dtype/rank group")
    parser.add_argument(
        "--delete-solutions", action="store_true",
        help="delete per-run solution files after solution comparison "
             "(comparison JSON remains under <out-dir>/solution_compare/)")
    parser.add_argument("--mode", choices=("sweep", "abba"), default="sweep")
    parser.add_argument("--cycles", type=int, default=2,
                        help="ABBA cycles when --mode abba")
    parser.add_argument("--qcu-configs", default="all")
    parser.add_argument("--quda-configs", default="all")
    parser.add_argument("--pyqcu-python", default=DEFAULT_PYQCU_PYTHON)
    parser.add_argument("--pyquda-python", default=DEFAULT_PYQUDA_PYTHON)
    parser.add_argument("--quda-path", default=DEFAULT_QUDA_PATH)
    # A plain mpirun inherits the batch step's cpuset, which can be one CPU;
    # the wrapper converts the inner launch into a per-task srun step so each
    # rank gets its own cpuset (probe 131303448: 9.8 s -> 0.292 s).  Callers
    # can still pass --mpirun mpirun for the old behaviour.
    parser.add_argument(
        "--mpirun",
        default=str(REPO / "refer/huzc/srun_mpi_wrapper.sh"))
    parser.add_argument("--timeout", type=float, default=1800.0,
                        help="per-run wall limit in seconds")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume", action="store_true",
        help="reuse a run dir whose report.json already parses as PASS "
             "(keeps the same cell/out-dir; only missing or failed runs execute)")
    parser.add_argument("--notes", default="",
                        help="free-form provenance, e.g. raw or stout-smeared")
    args = parser.parse_args(argv)
    if bool(getattr(args, "quda_tuning", False)) and int(args.warmup) < 1:
        parser.error("--quda-tuning requires --warmup >= 1 so steady samples "
                     "are post-tuning")

    args.lime = Path(args.lime).expanduser().resolve()
    args.source = Path(args.source).expanduser().resolve()
    args.quda_source = (
        Path(args.quda_source).expanduser().resolve()
        if args.quda_source else args.source)
    for path, label in (
            (args.lime, "LIME"),
            (args.source, "source"),
            (args.quda_source, "QUDA source")):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup nonnegative")
    if args.solution_compare and args.no_solution_output:
        parser.error("--solution-compare requires solution output; do not pass "
                     "--no-solution-output")
    if args.t_boundary not in (1, -1):
        parser.error("--t-boundary must be +1 or -1")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = _build_plan(args)
    environment = _environment_fingerprint(args)
    inputs = {
        "lime": _file_record(args.lime),
        "source": _file_record(args.source),
        "quda_source": _file_record(args.quda_source),
        "lattice": list(args.lat),
        "mass": args.mass,
        "csw": args.csw,
        "t_boundary": args.t_boundary,
        "notes": args.notes,
    }
    # ``--gauge-direct`` needs the whole-file digest in the child CLI.
    args.lime_sha256 = inputs["lime"]["sha256"]
    protocol = {
        "warmup": args.warmup,
        "repeat": args.repeat,
        "max_iter": args.max_iter,
        "grid_mode": args.grid_mode,
        "mode": args.mode,
        "cycles": args.cycles if args.mode == "abba" else None,
        "timing": "solve median over steady samples; end-to-end includes setup",
    }
    summary: dict[str, Any] = {
        "schema": "pyqcu.kunshan.bench.v1",
        "generated_utc": _utc_now(),
        "job": environment,
        "environment": environment,
        "inputs": inputs,
        "protocol": protocol,
        "runs": [],
    }

    if args.grid_xyzt is not None and math.prod(args.grid_xyzt) not in args.ranks:
        parser.error(f"--grid-xyzt {args.grid_xyzt} does not match --ranks {args.ranks}")
    run_index = 0
    for ranks in args.ranks:
        grid = (list(args.grid_xyzt) if args.grid_xyzt is not None
                else _grid_for(int(ranks), args.lat, args.grid_mode))
        for side, config_name in plan:
            run_index += 1
            run_dir = out_dir / f"{run_index:03d}-r{ranks}-{side}-{config_name}"
            if side == "qcu":
                command, metadata = _qcu_command(
                    args, config_name, int(ranks), grid, run_dir)
                env = _qcu_env(args, run_dir)
                config_env = QCU_CONFIGS[config_name].get("env", {})
            else:
                command, metadata = _quda_command(
                    args, config_name, int(ranks), grid, run_dir)
                env = _quda_env(args)
                config_env = QUDA_CONFIGS[config_name].get("env", {})
            # Per-arm precision switches (e.g. PyQCU's c128 BiCGStab
            # PYQCU_CLOVER_BISTABCG_MIXED=1) are applied only to this child.
            env.update({str(key): str(value)
                        for key, value in config_env.items()})
            if (side == "qcu" and config_name.startswith("mg_")
                    and getattr(args, "qcu_mg_fine64", "default") != "default"):
                if args.qcu_mg_fine64 == "off":
                    env.pop("PYQCU_MG_FINE64", None)
                else:
                    env["PYQCU_MG_FINE64"] = "1"
            metadata["env"] = dict(config_env)
            print(
                f"[{run_index:03d}] r{ranks} {side} {config_name} "
                f"grid={grid} -> {run_dir}",
                flush=True)
            print("$ " + " ".join(shlex.quote(item) for item in command),
                  flush=True)
            if args.dry_run:
                summary["runs"].append({
                    "index": run_index,
                    "ranks": int(ranks),
                    "side": side,
                    "config": config_name,
                    "dtype": metadata["dtype"],
                    "tol": metadata["tol"],
                    "grid": list(grid),
                    "command": command,
                    "dry_run": True,
                })
                continue
            if args.resume:
                cached_report = _read_json(run_dir / "report.json")
                if cached_report is not None:
                    cached_process = {
                        "returncode": 0,
                        "timed_out": False,
                        "end_to_end_seconds": None,
                        "resumed": True,
                        "command": command,
                        "stdout": str(run_dir / "stdout.txt"),
                        "stderr": str(run_dir / "stderr.txt"),
                    }
                    if side == "quda":
                        quda_config = cached_report.get("config") or {}
                        quda_mpi = cached_report.get("mpi") or {}
                        cached_dtype = quda_config.get("dtype")
                        cached_mpi_size = (quda_config.get("mpi_rank_count")
                                           or quda_mpi.get("rank_count"))
                        cached_grid = (quda_config.get("process_grid_xyzt")
                                       or quda_mpi.get("process_grid_xyzt"))
                    else:
                        cached_dtype = cached_report.get("dtype")
                        cached_mpi_size = cached_report.get("mpi_size")
                        cached_grid = cached_report.get("grid")
                    identity_ok = (
                        cached_dtype == metadata["dtype"]
                        and cached_mpi_size == int(ranks)
                        and list(cached_grid or []) == list(grid))
                    if side == "qcu":
                        cached_parsed = _parse_qcu(
                            cached_report, cached_process, metadata)
                    else:
                        cached_parsed = _parse_quda(
                            cached_report, cached_process, metadata)
                    if identity_ok and cached_parsed.get("pass"):
                        record = {
                            "index": run_index,
                            "ranks": int(ranks),
                            "side": side,
                            "config": config_name,
                            "dtype": metadata["dtype"],
                            "tol": metadata["tol"],
                            "grid": list(grid),
                            "command": command,
                            "process": cached_process,
                            "parsed": cached_parsed,
                        }
                        cached_solution = (metadata.get("output")
                                           or metadata.get("solution_output"))
                        if cached_solution and Path(str(cached_solution)).is_file():
                            record["solution_file"] = str(cached_solution)
                        summary["runs"].append(record)
                        print(
                            f"    -> {cached_parsed.get('status')} (resumed) "
                            f"solve={_format_seconds(cached_parsed.get('solve_median_seconds'))} "
                            f"true_res={_format_residual(cached_parsed.get('true_residual'))} "
                            f"end_to_end=—", flush=True)
                        continue
            run_dir.mkdir(parents=True, exist_ok=True)
            process = _run_process(command, env, run_dir, args.timeout)
            report = _read_json(Path(metadata["report"]))
            if report is None:
                parsed = {
                    "status": "MISSING",
                    "pass": False,
                    "true_residual": None,
                    "solve_median_seconds": None,
                    "process": dict(process),
                    "stderr_tail": _tail(Path(process["stderr"])),
        "stdout_tail": _tail(Path(process.get("stdout", "/dev/null"))),
                }
            elif side == "qcu":
                parsed = _parse_qcu(report, process, metadata)
            else:
                parsed = _parse_quda(report, process, metadata)
            record = {
                "index": run_index,
                "ranks": int(ranks),
                "side": side,
                "config": config_name,
                "dtype": metadata["dtype"],
                "tol": metadata["tol"],
                "grid": list(grid),
                "command": command,
                "process": process,
                "parsed": parsed,
            }
            solution_file = (metadata.get("output")
                             or metadata.get("solution_output"))
            if solution_file and Path(str(solution_file)).is_file():
                record["solution_file"] = str(solution_file)
            summary["runs"].append(record)
            print(
                f"    -> {parsed.get('status')} "
                f"solve={_format_seconds(parsed.get('solve_median_seconds'))} "
                f"true_res={_format_residual(parsed.get('true_residual'))} "
                f"end_to_end={_format_seconds(process['end_to_end_seconds'])}",
                flush=True)

    if args.solution_compare:
        summary["solution_compare"] = _compare_solutions(
            args, summary["runs"], out_dir)
    summary["best"] = _select_best(summary["runs"])
    summary_path = out_dir / "summary.json"
    markdown_path = out_dir / "summary.md"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(summary, markdown_path)
    print(f"summary: {summary_path}")
    print(f"markdown: {markdown_path}")

    if args.dry_run:
        return 0
    failed = [run for run in summary["runs"] if not run["parsed"].get("pass")]
    if failed:
        print(f"{len(failed)}/{len(summary['runs'])} run(s) did not pass the "
              "gate; see summary.json", file=sys.stderr)
        return 1
    if args.solution_compare and not summary.get("solution_compare", {}).get("pass"):
        print("solution comparison failed or produced no pairs; see "
              "summary.json solution_compare", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
