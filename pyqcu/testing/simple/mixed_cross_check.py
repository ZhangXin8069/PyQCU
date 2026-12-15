#!/usr/bin/env python3
"""Same-input cross-check of the Torch and KUPL two-stage mixed solves.

Both backends receive the *same* stout-smeared gauge and the *same* source:

* Torch: ``solve_two_stage`` (c64 BiCGStab -> c128 BiCGStab warm start) or
  ``mixed_bistabcg`` (c64 sloppy recurrence + c128 reliable update);
* KUPL:  ``kupl_two_stage.py`` (c64 stage 1 -> c128 warm start), run
  in-process on an HDF5 copy of the same gauge/source.

The comparison is the final c128 solution difference and both independently
recomputed residuals.  This is the cross-end mixed-precision row of
``skills/pyqcu-three-backend-parity``; the expected agreement is the known
cross-backend Clover-construction difference plus the solver tolerance.

Usage::

    python pyqcu/testing/simple/mixed_cross_check.py \
        --lat 6 6 6 12 --mass 0.05 --stage-atol 1e-5 --atol 1e-8
    # reliable-update Torch solver (G40):
    python pyqcu/testing/simple/mixed_cross_check.py \
        --lat 8 8 8 16 --mass 0.05 --torch-solver reliable --chunk 70
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from pyqcu import lattice
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import mixed_bistabcg, solve_two_stage
from pyqcu.testing.simple._common import write_h5, read_h5


def _relative_residual(operator, x, b):
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2
                            + difference.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1e-300)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(6, 6, 6, 12))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--stage-atol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--solution-rtol", type=float, default=1e-4)
    parser.add_argument(
        "--torch-solver", choices=("reliable", "two-stage"),
        default="two-stage",
        help="Torch mixed solver: reliable-update mixed_bistabcg (G40) or "
             "the historical two-stage solve")
    parser.add_argument(
        "--chunk", type=int, default=50,
        help="sloppy iterations between c128 true-residual refreshes "
             "(reliable solver only)")
    parser.add_argument(
        "--kupl-solver", choices=("auto", "reliable", "two-stage"),
        default="auto",
        help="KUPL mixed solver: auto follows --torch-solver; reliable runs "
             "the genuine standalone KUPL G40 mixed Clover BiCGStab "
             "(KUPL_CLOVER_MIXED=1), two-stage runs kupl_two_stage.py")
    parser.add_argument(
        "--kupl-threads", type=int, default=min(4, os.cpu_count() or 1),
        help="KUPL threads for the reliable mixed benchmark subprocess")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    os.environ["KUPL_BOUNDARY_PHASE"] = "1,1,1,-1"

    lat = tuple(int(value) for value in args.lat)
    phase = (1, 1, 1, -1)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    dtype128 = torch.complex128
    dtype64 = torch.complex64

    torch.manual_seed(args.seed)
    U = torch.zeros([3, 3, 4, *lat], dtype=dtype128)
    lattice.generate_gauge_field(U, sigma=0.12, seed=args.seed, verbose=False)
    U = smear.stout_smear(U, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4)
    clover = dslash.make_clover(U, kappa=float(kappa), csw=args.csw)
    generator = torch.Generator().manual_seed(args.seed + 3)
    b = torch.randn([4, 3, *lat], dtype=dtype128, generator=generator)

    def build(dtype):
        return dslash.operator(
            U=U.to(dtype), clover_term=clover.to(dtype),
            kappa=float(kappa), u_0=torch.Tensor([1.0]),
            support_parity=False, boundary_phase=phase, verbose=False)

    operator128 = build(dtype128)

    # ---- Torch mixed solve ----------------------------------------------
    if args.torch_solver == "reliable":
        x_torch, report_torch = mixed_bistabcg(
            b, build, low_dtype=dtype64, high_dtype=dtype128,
            tol=args.atol, if_rtol=True, max_iter=4000,
            chunk=args.chunk)
        torch_iterations = report_torch["iterations"]
        torch_detail = {
            "solver": "mixed_bistabcg",
            "iterations": torch_iterations,
            "refreshes": report_torch["refreshes"],
            "refresh_history": report_torch["residual_history"],
            "sloppy_seconds": report_torch["sloppy_seconds"],
            "refresh_seconds": report_torch["refresh_seconds"],
        }
    else:
        x_torch, report_torch = solve_two_stage(
            build, b, stage_atol=args.stage_atol, atol=args.atol,
            if_rtol=True, max_iter=4000)
        torch_iterations = (report_torch["stage_iterations"]
                            + report_torch["correction_iterations"])
        torch_detail = {
            "solver": "two-stage",
            "stage_iterations": report_torch["stage_iterations"],
            "correction_iterations": report_torch["correction_iterations"],
        }
    torch_residual = _relative_residual(operator128, x_torch, b)

    # ---- KUPL: true mixed BiCGStab or two-stage (same gauge/source) -----
    kupl_solver = (args.kupl_solver if args.kupl_solver != "auto"
                   else ("reliable" if args.torch_solver == "reliable"
                         else "two-stage"))
    workdir = tempfile.mkdtemp(prefix="pyqcu-mixed-cross-")
    gauge_path = os.path.join(workdir, "gauge.h5")
    source_path = os.path.join(workdir, "source.h5")
    kupl_out = os.path.join(workdir, "kupl.h5")
    kupl_report = os.path.join(workdir, "kupl.json")
    write_h5(gauge_path, U.numpy())
    write_h5(source_path, b.numpy())

    if kupl_solver == "reliable":
        repo_root = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ)
        env["KUPL_CLOVER_MIXED"] = "1"
        env.setdefault("KUPL_CLOVER_MIXED_DELTA", "0.1")
        env["PYTHONPATH"] = repo_root + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        command = [
            sys.executable, "-B",
            str(Path(__file__).with_name("benchmark_kupl_lime_mpi.py")),
            "--gauge", gauge_path, "--source", source_path,
            "--lat", *(str(value) for value in lat), "--grid", "1", "1", "1", "1",
            "--mass", str(args.mass), "--csw", str(args.csw),
            "--t-boundary", "-1", "--dtype", "c128", "--atol", str(args.atol),
            "--max-iter", "4000", "--threads", str(max(1, int(args.kupl_threads))),
            "--warmups", "0", "--repeats", "1", "--mixed-precision",
            "--export-solution", kupl_out, "--report", kupl_report,
        ]
        completed = subprocess.run(command, cwd=repo_root, env=env)
        if completed.returncode:
            raise SystemExit(f"KUPL mixed BiCGStab failed with rc={completed.returncode}")
        kupl_meta = json.load(open(kupl_report))
        tolerance = kupl_meta.get("acceptance", {})
        kupl_residual = float(tolerance.get(
            "independent_true_residual",
            kupl_meta.get("independent_true_residual",
                          kupl_meta.get("final_true_residual"))))
        kupl_detail = {
            "solver": "mixed_bistabcg_g40",
            "mixed_precision": bool(kupl_meta.get("parameters", {}).get(
                "mixed_precision", False)),
            "iterations": (kupl_meta.get("timing", {})
                           .get("clover_bistabcg", {})
                           .get("aggregate", {}).get("steady", {})
                           .get("iterations")),
        }
    else:
        from pyqcu.testing.simple import kupl_two_stage
        rc = kupl_two_stage.main([
            "--gauge", gauge_path, "--source", source_path,
            "--lat", *(str(value) for value in lat),
            "--mass", str(args.mass), "--csw", str(args.csw),
            "--t-boundary", "-1", "--levels", "1", "--atol", str(args.atol),
            "--stage-atol", str(args.stage_atol), "--max-iter", "4000",
            "--output", kupl_out, "--report", kupl_report,
        ])
        if rc:
            raise SystemExit(f"KUPL two-stage failed with rc={rc}")
        kupl_meta = json.load(open(kupl_report))
        kupl_residual = float(kupl_meta.get("final_true_residual"))
        kupl_detail = {"solver": "two-stage"}
    x_kupl = torch.from_numpy(np.asarray(read_h5(kupl_out))).to(dtype128)

    difference = x_torch - x_kupl
    relative = math.sqrt(float((difference.real ** 2
                                + difference.imag ** 2).sum())) / max(
        math.sqrt(float((x_kupl.real ** 2 + x_kupl.imag ** 2).sum())), 1e-300)
    report = {
        "lattice": list(lat), "mass": args.mass, "csw": args.csw,
        "stage_atol": args.stage_atol, "atol": args.atol,
        "torch_solver": args.torch_solver,
        "torch": dict(torch_detail,
                      iterations=torch_iterations,
                      relative_residual=torch_residual),
        "kupl_solver": kupl_solver,
        "kupl": {
            **kupl_detail,
            "final_true_residual": kupl_residual,
            "status": kupl_meta.get("status"),
        },
        "solution_relative_difference": relative,
        "status": ("PASS" if torch_residual <= 1e-6
                   and kupl_residual <= 1e-6
                   and relative <= args.solution_rtol else "FAIL"),
    }
    print(json.dumps(report, indent=1, default=str))
    print("MIXED_CROSS_CHECK", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
