#!/usr/bin/env python3
"""PyQCU (CUDA/DCU) Legacy-MG standalone driver, unified with quda_bicg.py.

Runs as an MPI program (mpirun/srun) in the PyQCU environment and calls the
official MPI worker with the documented best Legacy-MG defaults
(E20/grid 4x4x4x4/nv3/in-run, outer FGMRES, MR post-smoothing).

Input/output use the same unified contract as ``quda_bicg.py`` /
``quda_mg.py``:
  --gauge   LIME/QIO gauge, or .npy/.h5 gauge array
            (PyQUDA layout converted via ``quda_gauge_to_pyqcu``; canonical
            [c,c,dir,x,y,z,t] accepted too)
  --source  optional .npy/.h5 fermion; PyQUDA layout
            [parity,t,z,y,x/2,spin,color] converted via
            ``quda_fermion_to_pyqcu`` to PyQCU [spin,color,x,y,z,t]; canonical
            accepted too; omitted -> generated point/wall/random source
  --output  unified solution in --output-layout (default quda:
            ``pyqcu_fermion_to_quda`` converts the PyQCU canonical solution
            back to PyQUDA layout; canonical is also available)
  --report  JSON schema pyqcu.unified_solver.v1 (same keys for all drivers)
"""
from __future__ import annotations

import argparse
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

# Explicit PyQCU <-> PyQUDA dimension conversion helpers (same definitions as
# pyqcu/testing/pyquda/common.py; used by prepare_unified_run/write_unified_*).
from unified_solver_common import (  # noqa: E402
    pyqcu_fermion_to_quda,
    pyqcu_gauge_to_quda,
    quda_fermion_to_pyqcu,
    quda_gauge_to_pyqcu,
)
import unified_solver_common as common  # noqa: E402


def _worker_argv(state, args, solver_parameters):
    argv = [
        "--backend", "cuda",
        "--torch-device", "auto",
        "--kupl-legacy-layout", "auto",
        "--gauge", state["gauge_path"],
        "--source", state["source_path"],
        "--lat", *(str(v) for v in state["lattice"]),
        "--grid", *(str(v) for v in state["grid"]),
        "--mass", str(state["mass"]),
        "--csw", str(state["csw"]),
        "--t-boundary", str(state["t_boundary"]),
        "--dtype", state["dtype"],
        "--atol", str(state["tol"]),
        "--acceptance-atol", str(state["tol"]),
        "--max-iter", str(state["max_iter"]),
        "--omp-threads", str(args.omp_threads),
        "--outer", str(args.outer),
        "--smoother", str(args.smoother),
        "--mu-pre", str(args.mu_pre),
        "--mu-post", str(args.mu_post),
        "--levels", str(args.levels),
        "--min-size", str(args.min_size),
        "--dof", *(str(v) for v in args.dof[:args.levels]),
        "--mg-grid", *(str(v) for v in args.mg_grid),
        "--restart", str(args.restart),
        "--coarse-max-iter", str(args.coarse_max_iter),
        "--coarse-tol-factor", str(args.coarse_tol_factor),
        "--nv-iters", str(args.nv_iters),
        "--nv-tol", str(args.nv_tol),
        "--build-batch-size", str(args.build_batch_size),
        "--seed", str(state["seed"]),
        "--warmup", str(state["warmup"]),
        "--repeat", str(state["repeat"]),
        "--output", state["backend_solution_path"],
        "--report", state["backend_report_path"],
    ]
    if args.coarse_cache:
        argv.extend(["--coarse-cache", str(args.coarse_cache)])
    if args.two_stage:
        argv.extend(["--two-stage", "--two-stage-atol", str(args.two_stage_atol)])
    if args.tune_solver:
        argv.extend(["--tune-solver", "--tune-budget", str(args.tune_budget),
                     "--tune-repeat", str(args.tune_repeat)])
        if args.tune_cache:
            argv.extend(["--tune-cache", str(args.tune_cache)])
    return argv


def main(argv=None) -> int:
    parser = common.build_common_parser(__doc__ or "PyQCU Legacy-MG unified driver")
    parser.add_argument("--omp-threads", type=int, default=1,
                        help="OpenMP threads per MPI rank")
    parser.add_argument("--levels", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--outer", choices=("fgmres", "bicgstab", "ca-gcr"),
                        default="fgmres")
    parser.add_argument("--smoother", choices=("default", "mr", "chebyshev"),
                        default="mr")
    parser.add_argument("--mu-pre", type=int, default=0)
    parser.add_argument("--mu-post", type=int, default=20)
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 20, 24, 24))
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(4, 4, 4, 4))
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=8)
    parser.add_argument("--coarse-tol-factor", type=float, default=1e9)
    parser.add_argument("--nv-iters", type=int, default=3)
    parser.add_argument("--nv-tol", type=float, default=1.0e-2)
    parser.add_argument("--build-batch-size", type=int, default=32)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--coarse-cache", default=None)
    parser.add_argument("--two-stage", action="store_true")
    parser.add_argument("--two-stage-atol", type=float, default=1.0e-5)
    parser.add_argument("--tune-solver", action="store_true")
    parser.add_argument("--tune-cache", default=None)
    parser.add_argument("--tune-budget", type=float, default=600.0)
    parser.add_argument("--tune-repeat", type=int, default=1)
    parser.add_argument("--coarse-c64", action="store_true",
                        help="set PYQCU_MG_COARSE_C64=1 (mixed c64 coarse hierarchy)")
    parser.add_argument("--fine64", action="store_true",
                        help="set PYQCU_MG_FINE64=1 (c64 fine mirror)")
    args = parser.parse_args(argv)
    if args.omp_threads < 1:
        parser.error("--omp-threads must be positive")
    if len(args.dof) < args.levels:
        parser.error("--dof must provide at least --levels entries")
    if args.levels > 2 and not args.coarse_cache:
        parser.error("--levels > 2 requires --coarse-cache")
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    if args.coarse_c64:
        os.environ["PYQCU_MG_COARSE_C64"] = "1"
    if args.fine64:
        os.environ["PYQCU_MG_FINE64"] = "1"
    state = common.prepare_unified_run(args, program="qcu_mg.py")
    solver_parameters = {
        "solver": "applyCloverMultigridQcu",
        "outer": str(args.outer),
        "smoother": str(args.smoother),
        "levels": int(args.levels),
        "dof": [int(v) for v in args.dof[:args.levels]],
        "mg_grid": [int(v) for v in args.mg_grid],
        "restart": int(args.restart),
        "coarse_max_iter": int(args.coarse_max_iter),
        "coarse_tol_factor": float(args.coarse_tol_factor),
        "nv_iters": int(args.nv_iters),
        "nv_tol": float(args.nv_tol),
        "build_batch_size": int(args.build_batch_size),
        "two_stage": bool(args.two_stage),
        "tune_solver": bool(args.tune_solver),
        "coarse_c64": bool(args.coarse_c64 or os.environ.get("PYQCU_MG_COARSE_C64") == "1"),
        "fine64": bool(args.fine64 or os.environ.get("PYQCU_MG_FINE64") == "1"),
        "dtype": state["dtype"],
        "omp_threads": int(args.omp_threads),
        "conversion": {
            "gauge": "quda_gauge_to_pyqcu" if (state["gauge_conversion"] or {}).get("converted_from_quda") else "identity/LIME",
            "source": "quda_fermion_to_pyqcu" if (state["source"] or {}).get("converted_to_canonical") else "identity/canonical",
            "solution": "pyqcu_fermion_to_quda" if state["output_layout"] == "quda" else "identity/canonical",
        },
    }
    worker_argv = _worker_argv(state, args, solver_parameters)
    return common.run_qcu_worker_driver(
        "qcu_mg.py", state, worker_argv=worker_argv,
        solver="mg", solver_parameters=solver_parameters,
        dry_run=bool(args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
