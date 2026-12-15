#!/usr/bin/env python3
"""QUDA BiCGStab standalone driver with the unified solver I/O contract.

Runs under MPI (mpirun/srun) in the PyQUDA environment; the same CLI/input
format and unified JSON/solution output as ``qcu_bicg.py`` / ``qcu_mg.py``.

Unified input
  --gauge   LIME/QIO gauge, or .npy/.h5 gauge array in PyQUDA/QUDA layout
            [dir,parity,t,z,y,x/2,color,color] (canonical auto-detected too).
  --source  optional .npy/.h5 fermion in the PyQUDA/QUDA layout
            [parity,t,z,y,x/2,spin,color] (quda_mg.py-compatible); canonical
            [spin,color,x,y,z,t] is auto-detected as well.  Without --source a
            point/wall/random source is generated from --source-type/--source-coord.
  physics: --lat, --grid, --mass/-mq, --csw, --t-boundary, --dtype, --tol/-precise,
           --max-iter, --warmup, --repeat, --seed.

Unified output
  --output  solution in --output-layout (default quda=[parity,t,z,y,x/2,spin,color],
            or canonical=[spin,color,x,y,z,t]) in .npy/.h5
  --report  JSON schema pyqcu.unified_solver.v1 (same keys for all three drivers)
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import unified_solver_common as common  # noqa: E402


def _load_quda_benchmark():
    path = REPO / "pyqcu" / "testing" / "quda" / "benchmark_quda_lime_mpi.py"
    spec = importlib.util.spec_from_file_location("_unified_quda_bicg_backend", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load QUDA benchmark module: {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses on Python 3.9 resolves the defining module through
    # sys.modules, so register it before executing the module body.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _backend_command(state, args, source_path, backend_solution, backend_report):
    cmd = [
        "--gauge", state["gauge_path"],
        "--lat", *(str(v) for v in state["lattice"]),
        "--grid", *(str(v) for v in state["grid"]),
        "--mass", str(state["mass"]),
        "--csw", str(state["csw"]),
        "--t-boundary", str(state["t_boundary"]),
        "--dtype", state["dtype"],
        "--solver", "bicgstab",
        "--tol", str(state["tol"]),
        "--max-iter", str(state["max_iter"]),
        "--warmups", str(state["warmup"]),
        "--repeats", str(state["repeat"]),
        "--seed", str(state["seed"]),
        "--source", str(source_path),
        "--report", str(backend_report),
        "--solution-output", str(backend_solution),
    ]
    sloppy = getattr(args, "sloppy_precision", "auto")
    if sloppy != "auto":
        cmd.extend(["--sloppy-precision", sloppy])
    return cmd


def _summarize_quda_report(report):
    phases = report.get("phases") or {}
    steady = phases.get("steady") or {}
    samples = steady.get("samples") or []
    last = samples[-1] if samples else {}
    iterations_by_rank = last.get("iterations_by_rank") or []
    iterations = max(int(v) for v in iterations_by_rank) if iterations_by_rank else None
    solve_samples = [float(s.get("max_wall_seconds")) for s in samples
                     if s.get("max_wall_seconds") is not None]
    solve_seconds = ((steady.get("distributed_wall") or {}).get("median_seconds")
                     if solve_samples else None)
    true_residual = last.get("true_res_max")
    setup = ((phases.get("gauge_load_setup") or {}).get("median_seconds"))
    warm = phases.get("warmups") or {}
    warm_samples = [float(s.get("max_wall_seconds")) for s in (warm.get("samples") or [])
                    if s.get("max_wall_seconds") is not None]
    status = str(report.get("status", "FAIL"))
    converged = bool(status == "PASS" and report.get("fairness", {}).get(
        "all_reported_solves_converged", True))
    return {
        "status": status,
        "converged": converged,
        "iterations": iterations,
        "iterations_per_solve": [int(v) for v in iterations_by_rank] or None,
        "true_residual": (float(true_residual) if true_residual is not None else None),
        "solve_seconds": (float(solve_seconds) if solve_seconds is not None else None),
        "solve_samples_seconds": solve_samples,
        "setup_seconds": (float(setup) if setup is not None else None),
        "warmup_seconds": warm_samples,
    }


def main(argv=None) -> int:
    parser = common.build_common_parser(__doc__ or "QUDA BiCGStab unified driver")
    parser.add_argument("--sloppy-precision", choices=("auto", "single", "double"),
                        default="auto",
                        help="QUDA sloppy precision (single = mixed c128 BiCGStab)")
    args = parser.parse_args(argv)
    state = common.prepare_unified_run(args, program="quda_bicg.py")
    work = Path(state["work_dir"])
    source_path = Path(state["source_path"])
    backend_solution = work / "backend_solution_canonical.npy"
    backend_report = work / "backend_report.json"
    backend_argv = _backend_command(state, args, source_path, backend_solution, backend_report)
    if args.dry_run:
        if state["rank"] == 0:
            print(json.dumps({
                "program": "quda_bicg.py", "dry_run": True,
                "backend": "quda", "solver": "bicgstab",
                "backend_argv": backend_argv,
                "state": common._json_safe({
                    k: v for k, v in state.items()
                    if k in ("gauge_path", "source_path", "lattice", "grid",
                             "mass", "csw", "kappa", "t_boundary", "dtype",
                             "tol", "max_iter", "warmup", "repeat", "output_path",
                             "report_path", "output_layout", "source",
                             "gauge_conversion")}),
            }, indent=2, ensure_ascii=False))
        return 0

    backend = _load_quda_benchmark()
    if state["rank"] == 0:
        work.mkdir(parents=True, exist_ok=True)
    common.mpi_barrier()
    log_path = work / f"quda_bicg_backend_rank{state['rank']}.log"
    try:
        with log_path.open("w", encoding="utf-8") as log_handle:
            with contextlib.redirect_stdout(log_handle), contextlib.redirect_stderr(log_handle):
                rc = backend.main(backend_argv)
    except SystemExit as exc:
        rc = int(exc.code) if isinstance(exc.code, int) else 1
    except Exception as exc:  # backend raised; still produce unified report if possible
        rc = 1
        if state["rank"] == 0:
            log_path.write_text(
                (log_path.read_text(encoding="utf-8") if log_path.exists() else "")
                + f"\nbackend exception: {type(exc).__name__}: {exc}\n",
                encoding="utf-8")
    common.mpi_barrier()
    report_payload = {}
    if state["rank"] == 0 and backend_report.is_file():
        try:
            report_payload = json.loads(backend_report.read_text(encoding="utf-8"))
        except Exception:
            report_payload = {}
    summary = _summarize_quda_report(report_payload) if report_payload else {
        "status": "FAIL", "converged": False, "iterations": None,
        "iterations_per_solve": None, "true_residual": None,
        "solve_seconds": None, "solve_samples_seconds": [], "setup_seconds": None,
        "warmup_seconds": [],
    }
    solution_info = None
    if state["rank"] == 0 and backend_solution.is_file():
        canonical_solution = common.load_array(backend_solution)
        solution_info = common.write_unified_solution(
            state, canonical_solution,
            attrs={"solver": "bicgstab", "backend": "quda", "mass": state["mass"],
                   "kappa": state["kappa"], "csw": state["csw"],
                   "t_boundary": state["t_boundary"], "tol": state["tol"]})
    unified = common.write_unified_report(
        state, backend="quda", solver="bicgstab",
        status=summary["status"], converged=summary["converged"],
        iterations=summary["iterations"],
        iterations_per_solve=summary["iterations_per_solve"],
        true_residual=summary["true_residual"],
        solve_seconds=summary["solve_seconds"],
        solve_samples_seconds=summary["solve_samples_seconds"],
        setup_seconds=summary["setup_seconds"],
        warmup_seconds=summary["warmup_seconds"],
        solution_info=solution_info,
        backend_report_path=str(backend_report) if backend_report.is_file() else None,
        solver_parameters={
            "solver": "bicgstab", "outer": "bicgstab",
            "sloppy_precision": getattr(args, "sloppy_precision", "auto"),
            "precision": state["dtype"],
        },
        extra={"backend_log": str(log_path)})
    return 0 if unified.get("gate_pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
