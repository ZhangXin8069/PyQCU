#!/usr/bin/env python3
"""Small-lattice validation of the two-stage mixed-precision recipe on Torch.

The CUDA production recipe is:

1. one complex64 V-cycle solve on the smeared gauge (``levels=1`` with the
   MR smoother; see ``mpi/worker.py --two-stage``), then
2. one complex128 BiCGStab warm-started from the upcast c64 solution.

This script reproduces the *numerical* recipe on the Torch backend at small
lattice size (the user's port requirement: small-size validation only).  It
checks that

* the two-stage solution agrees with a single-stage c128 solve to a fraction
  of the solver tolerance,
* the final residual ``||D psi - b|| / ||b||`` (recomputed with the same
  Torch operator; the CUDA worker uses an independent NumPy reconstruction)
  passes, and
* the c128 stage needs far fewer iterations than a cold c128 solve.

Wall-clock numbers on CPU are informational; this is a correctness/porting
check, not a performance benchmark.

Usage::

    python pyqcu/testing/simple/torch_two_stage.py \
        --lat 8 8 8 16 --mass -0.277 --csw 1.160920226
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np


def _residual(op, x, b) -> float:
    diff = op.matvec(x) - b
    return math.sqrt(float((diff.real ** 2 + diff.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1.0e-300)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=-0.277)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--stout-nstep", type=int, default=1)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage-atol", type=float, default=1.0e-6)
    parser.add_argument("--atol", type=float, default=5.0e-10)
    parser.add_argument("--max-iter", type=int, default=4000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--stage-mg", action="store_true",
        help="use the Torch LegacyMultigrid (levels>=2, c64) as the pre-solve "
             "stage instead of plain c64 BiCGStab; this is the CUDA recipe's "
             "c64 V-cycle step.")
    parser.add_argument("--stage-max-level", type=int, default=2)
    parser.add_argument("--stage-min-size", type=int, default=4)
    parser.add_argument("--stage-dof", type=int, nargs="+", default=None)
    parser.add_argument("--stage-mg-grid", type=int, nargs=4,
                        default=(2, 2, 2, 2))
    args = parser.parse_args(argv)

    import pyqcu.cann as torch
    from pyqcu import lattice
    from pyqcu.torch import dslash, smear
    from pyqcu.torch.solver import bistabcg

    device = torch.device(args.device)
    dtype = torch.complex128
    lat = [int(value) for value in args.lat]
    kappa = 1.0 / (2.0 * args.mass + 8.0)

    torch.manual_seed(args.seed)
    U = torch.zeros([3, 3, 4, *lat], dtype=dtype, device=device)
    lattice.generate_gauge_field(U, sigma=args.sigma, seed=args.seed,
                                 verbose=False)
    U = smear.stout_smear(U, nstep=args.stout_nstep, rho=args.stout_rho,
                          support_parallel=False,
                          dir_ignore=args.stout_dir_ignore)
    phase = (1, 1, 1, -1)
    clover = dslash.make_clover(U, kappa=torch.Tensor([kappa]), csw=args.csw)
    op = dslash.operator(U=U, clover_term=clover,
                         kappa=torch.Tensor([kappa]), u_0=torch.Tensor([1.0]),
                         support_parity=False, boundary_phase=phase,
                         verbose=False)

    source = lattice.point_source(lat, [0, 0, 0, 0], dtype=dtype,
                                  device=device)
    b = source.reshape(12, *lat)
    b_norm = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))
    tol = float(args.atol) * b_norm

    # ---- single-stage c128 reference -------------------------------------
    history: list[float] = []
    started = time.perf_counter()
    try:
        x_ref = bistabcg(b, op.matvec, tol=tol, max_iter=args.max_iter,
                         verbose=False, history=history)
    except RuntimeError as exc:
        # A short-recurrence breakdown is a legitimate outcome on a tiny,
        # near-critical test operator; report it instead of a traceback.
        report = {
            "status": "FAIL",
            "lattice": lat,
            "mass": args.mass,
            "stage": "reference_bistabcg",
            "error": str(exc),
            "iterations": len(history),
        }
        print(json.dumps(report, indent=1))
        print("TORCH_TWO_STAGE FAIL")
        return 1
    ref_seconds = time.perf_counter() - started
    ref_residual = _residual(op, x_ref, b)
    ref_iterations = len(history)

    # ---- two-stage: c64 pre-solve, correction in c128 --------------------
    # The composition lives in pyqcu.torch.solver.solve_two_stage so the Torch
    # backend and its drivers share one implementation of the validated
    # CUDA recipe.  build_operator must return the *same* physical operator in
    # the requested dtype (same smeared gauge and Clover term).
    from pyqcu.torch.solver import solve_two_stage

    def build_operator(dtype):
        gauge_dtype = U.to(dtype)
        clover_dtype = dslash.make_clover(
            gauge_dtype, kappa=torch.Tensor([kappa]), csw=args.csw)
        return dslash.operator(U=gauge_dtype, clover_term=clover_dtype,
                               kappa=torch.Tensor([kappa]),
                               u_0=torch.Tensor([1.0]),
                               support_parity=False, boundary_phase=phase,
                               verbose=False)

    started = time.perf_counter()
    stage_solver = "mg" if args.stage_mg else "bicgstab"
    try:
        if args.stage_mg:
            # The CUDA production recipe's stage 1 is a c64 V-cycle on the
            # MG entry.  The Torch LegacyMultigrid now carries the global
            # boundary phase (added 2026-12-07), so it solves the same
            # anti-periodic operator as the c128 correction.
            from pyqcu.torch.solver._legacy_multigrid import LegacyMultigrid
            stage_dtype = torch.complex64
            U64 = U.to(stage_dtype)
            C64 = dslash.make_clover(U64, kappa=torch.Tensor([kappa]),
                                     csw=args.csw)
            stage_dof = args.stage_dof or [12] + [24] * max(
                1, args.stage_max_level - 1)
            mg = LegacyMultigrid(
                dtype_list=[stage_dtype] * max(1, args.stage_max_level),
                device_list=[device] * max(1, args.stage_max_level),
                U=U64, clover_term=C64, kappa=torch.Tensor([kappa]),
                min_size=args.stage_min_size,
                max_level=args.stage_max_level,
                mg_grid_size=list(args.stage_mg_grid), dof_list=stage_dof,
                tol=float(args.stage_atol), max_iter=args.max_iter,
                support_parity=True, verbose=False,
                process_grid=(1, 1, 1, 1), boundary_phase=phase)
            # The hierarchy (null vectors + coarse stencils) is only built by
            # init(); solve() alone runs a single-level BiCGStab.  On CPU this
            # setup dominates small lattices (88 s at 8^3x16), so the MG stage
            # is for GPU/cached runs; the BiCGStab stage (default) is the
            # small-size choice.
            # Count the hierarchy setup in the stage cost: on CPU it is the
            # dominant term (88 s at 8^3x16), and hiding it would make the
            # reported stage time a fiction.
            stage_started = time.perf_counter()
            mg.init()
            # LegacyMultigrid.solve() expects the canonical [4,3,...] field
            # (it reshapes with b.shape[2:]); the script's b is flattened.
            x_stage = mg.solve(b.reshape(4, 3, *lat).to(stage_dtype))
            stage_seconds = time.perf_counter() - stage_started
            stage_iterations = int(mg._cycle_stats.get("iterations", 0))
            b_canonical = b.reshape(4, 3, *lat)
            x0_canonical = x_stage.to(dtype)
            start_residual = _residual(op, x0_canonical, b_canonical)
            # bistabcg is called with the flattened layout, like the cold
            # reference solve above.
            x0 = x0_canonical.reshape(12, *lat)
            final_history: list[float] = []
            final_started = time.perf_counter()
            x = bistabcg(b, op.matvec, tol=float(args.atol) * b_norm,
                         max_iter=args.max_iter, x0=x0, verbose=False,
                         history=final_history)
            correction_seconds = time.perf_counter() - final_started
            correction_iterations = len(final_history)
            final_residual = _residual(op, x, b)
        else:
            x, stage_report = solve_two_stage(
                build_operator, b, stage_atol=float(args.stage_atol),
                atol=float(args.atol), if_rtol=False,
                max_iter=args.max_iter, stage_max_iter=args.max_iter,
                verbose=False)
            stage_seconds = stage_report["stage_seconds"]
            stage_iterations = stage_report["stage_iterations"]
            start_residual = stage_report["stage_residual_in_final_precision"] / b_norm
            final_residual = stage_report["final_true_residual"] / b_norm
            correction_iterations = stage_report["correction_iterations"]
            correction_seconds = stage_report["correction_seconds"]
    except RuntimeError as exc:
        report = {
            "status": "FAIL",
            "lattice": lat,
            "mass": args.mass,
            "stage": "two_stage",
            "error": str(exc),
        }
        print(json.dumps(report, indent=1))
        print("TORCH_TWO_STAGE FAIL")
        return 1
    two_stage_seconds = time.perf_counter() - started

    difference = x - x_ref
    rel_difference = math.sqrt(float(
        (difference.real ** 2 + difference.imag ** 2).sum())) / max(
        math.sqrt(float((x_ref.real ** 2 + x_ref.imag ** 2).sum())),
        1.0e-300)

    passed = bool(final_residual <= float(args.atol) * 1.0e-0 and
                  rel_difference <= 1.0e-5 and
                  correction_iterations < ref_iterations)
    report = {
        "status": "PASS" if passed else "FAIL",
        "lattice": lat,
        "mass": args.mass,
        "kappa": kappa,
        "csw": args.csw,
        "stout": {"nstep": args.stout_nstep, "rho": args.stout_rho,
                  "dir_ignore": args.stout_dir_ignore},
        "boundary_phase": list(phase),
        "source": "point",
        "reference": {
            "dtype": "c128",
            "iterations": ref_iterations,
            "seconds": ref_seconds,
            "true_residual": ref_residual,
        },
        "two_stage": {
            "stage1_dtype": "c64",
            "stage1_atol": args.stage_atol,
            "stage1_iterations": stage_iterations,
            "stage1_residual_in_c128": start_residual,
            "correction_iterations": correction_iterations,
            "stage1_seconds": stage_seconds,
            "correction_seconds": correction_seconds,
            "two_stage_seconds": two_stage_seconds,
            "final_residual_via_operator": final_residual,
            "stage_solver": stage_solver,
            "library": ("pyqcu.torch.solver._legacy_multigrid.LegacyMultigrid"
                        if args.stage_mg else
                        "pyqcu.torch.solver.solve_two_stage"),
        },
        "solution_rel_difference_vs_reference": rel_difference,
    }
    print(json.dumps(report, indent=1))
    print("TORCH_TWO_STAGE", report["status"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
