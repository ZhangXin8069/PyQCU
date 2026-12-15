#!/usr/bin/env python3
"""PyQCU (CUDA/DCU) BiCGStab standalone driver, unified with quda_bicg.py.

Runs as an MPI program (mpirun/srun) in the PyQCU environment and calls the
official MPI worker (``solve_case/worker`` path: applyCloverMultigridQcu
fine-only levels=1 outer=bicgstab).

Input/output are the same unified contract as ``quda_bicg.py`` and
``quda_mg.py``:
  --gauge   LIME/QIO gauge, or .npy/.h5 gauge array
            (PyQUDA layout [dir,parity,t,z,y,x/2,c,c] auto-converted via
            ``quda_gauge_to_pyqcu``; canonical [c,c,dir,x,y,z,t] accepted too)
  --source  optional .npy/.h5 fermion; unified preferred layout is PyQUDA
            [parity,t,z,y,x/2,spin,color] (auto-converted via
            ``quda_fermion_to_pyqcu`` to PyQCU [spin,color,x,y,z,t]); canonical
            layout accepted too; omitted -> generated point/wall/random source
  --output  unified solution in --output-layout (default quda:
            ``pyqcu_fermion_to_quda`` converts PyQCU canonical back to PyQUDA
            [parity,t,z,y,x/2,spin,color]; canonical is also available)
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
        "--outer", "bicgstab",
        "--smoother", "mr",
        "--mu-pre", "0",
        "--mu-post", "20",
        "--levels", "1",
        "--min-size", "4",
        "--dof", "12",
        "--mg-grid", "2", "2", "2", "2",
        "--restart", "5",
        "--coarse-max-iter", "5",
        "--coarse-tol-factor", "1.0e4",
        "--nv-iters", "1",
        "--build-batch-size", "32",
        "--seed", str(state["seed"]),
        "--warmup", str(state["warmup"]),
        "--repeat", str(state["repeat"]),
        "--output", state["backend_solution_path"],
        "--report", state["backend_report_path"],
    ]
    return argv


def main(argv=None) -> int:
    parser = common.build_common_parser(__doc__ or "PyQCU BiCGStab unified driver")
    parser.add_argument("--omp-threads", type=int, default=1,
                        help="OpenMP threads per MPI rank")
    args = parser.parse_args(argv)
    if args.omp_threads < 1:
        parser.error("--omp-threads must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    state = common.prepare_unified_run(args, program="qcu_bicg.py")
    solver_parameters = {
        "solver": "applyCloverMultigridQcu",
        "outer": "bicgstab",
        "levels": 1,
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
        "qcu_bicg.py", state, worker_argv=worker_argv,
        solver="bicgstab", solver_parameters=solver_parameters,
        dry_run=bool(args.dry_run))


if __name__ == "__main__":
    raise SystemExit(main())
