#!/usr/bin/env python3
"""Torch true mixed precision: c128 outer FGMRES + c64 V-cycle preconditioner.

Three solves on the same real operator (stout-smeared random gauge, Clover,
t anti-periodic, small lattice):

* ``cold``   - complex128 BiCGStab;
* ``two_stage`` - complex64 BiCGStab pre-solve, upcast, complex128 BiCGStab
  warm start (the previously validated solver-level recipe);
* ``mixed_vcycle`` - complex128 FGMRES whose flexible right preconditioner is
  a full complex64 V-cycle (MR pre/post smoothing, restrict, coarse BiCGStab,
  prolong) built from a complex64 Legacy hierarchy.

The final residual is always recomputed with the complex128 operator.  Wall
times on CPU are informational; the iteration counts and the residual are the
machine-independent claims.  The purpose is to validate the *single-solve*
mixed-precision composition, which is what "true mixed precision" means.

Two preconditioner modes are provided.  The fixed ``vcycle`` is the literal
QUDA-style V-cycle; on the Torch Legacy hierarchy it delivers **no** iteration
reduction at 8^3x16 (84 outer vs 84 cold) and is slower.  ``--precond cycle``
uses the hierarchy's adaptive cycle capped by ``--inner-tol/--inner-iter`` and
does reduce iterations: measured 8^3x16 c128, mass 0.05, levels=2, min_size=4,
inner tol 0.6 / 4 iterations, 3 repeats: cold 84 iterations / 7.88 s (median)
versus 26 outer / 6.74 s (**1.17x**), final relative residual 9.25e-7.

Usage::

    python pyqcu/testing/simple/torch_mixed_vcycle.py \
        --lat 4 4 4 8 --mass 0.05 --levels 2 --min-size 2
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from pyqcu import lattice
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import (
    LegacyCyclePreconditioner, LegacyMultigrid, MixedPrecisionVCycle,
    bistabcg, fgmres,
)


def _rel_residual(operator, x, b):
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2
                            + difference.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1e-300)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(4, 4, 4, 8))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=2)
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 4))
    parser.add_argument("--nu-pre", type=int, default=2)
    parser.add_argument("--nu-post", type=int, default=2)
    parser.add_argument("--coarse-iters", type=int, default=8)
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--restart", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--precond", choices=("vcycle", "cycle"),
                        default="vcycle",
                        help="vcycle: fixed MR V-cycle; cycle: the Legacy "
                             "adaptive cycle capped by --inner-tol/--inner-iter")
    parser.add_argument("--inner-tol", type=float, default=0.3)
    parser.add_argument("--inner-iter", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=1,
                        help="repeat each strategy and report the median wall")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--skip-two-stage", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    lat = tuple(args.lat)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    phase = (1, 1, 1, -1)
    dtype128 = torch.complex128
    dtype64 = torch.complex64

    torch.manual_seed(args.seed)
    U = torch.zeros([3, 3, 4, *lat], dtype=dtype128)
    lattice.generate_gauge_field(U, sigma=args.sigma, seed=args.seed,
                                 verbose=False)
    U = smear.stout_smear(U, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4)
    clover = dslash.make_clover(U, kappa=torch.Tensor([kappa]), csw=args.csw)

    def build(dtype):
        return dslash.operator(
            U=U.to(dtype), clover_term=clover.to(dtype),
            kappa=torch.Tensor([kappa]), u_0=torch.Tensor([1.0]),
            support_parity=False, boundary_phase=phase, verbose=False)

    operator128 = build(dtype128)
    operator64 = build(dtype64)

    generator = torch.Generator().manual_seed(args.seed + 5)
    b = torch.randn([4, 3, *lat], dtype=dtype128, generator=generator)
    b_norm = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))
    tol = float(args.rtol) * b_norm

    report = {"lattice": list(lat), "mass": args.mass, "rtol": args.rtol,
              "levels": args.levels, "min_size": args.min_size,
              "dof": list(args.dof[:args.levels])}

    # ---- cold c128 reference -------------------------------------------
    x_cold = None
    if not args.skip_cold:
        cold_samples = []
        history = []
        for _ in range(max(1, args.repeat)):
            history = []
            started = time.perf_counter()
            x_cold = bistabcg(b, operator128.matvec, tol=tol,
                              max_iter=args.max_iter, verbose=False,
                              history=history)
            cold_samples.append(time.perf_counter() - started)
        report["cold"] = {
            "seconds": sorted(cold_samples)[len(cold_samples) // 2],
            "samples": cold_samples,
            "iterations": len(history),
            "relative_residual": _rel_residual(operator128, x_cold, b),
        }

    # ---- c64 hierarchy --------------------------------------------------
    hierarchy_started = time.perf_counter()
    mg64 = LegacyMultigrid(
        dtype_list=[dtype64] * args.levels,
        device_list=[torch.device("cpu")] * args.levels,
        U=U.to(dtype64), clover_term=clover.to(dtype64),
        kappa=torch.Tensor([kappa]), min_size=args.min_size,
        max_level=args.levels, mg_grid_size=(2, 2, 2, 2),
        dof_list=list(args.dof[:args.levels]), tol=float(args.rtol),
        max_iter=args.max_iter, support_parity=False, verbose=False,
        process_grid=(1, 1, 1, 1), boundary_phase=phase)
    mg64.init()
    report["hierarchy_seconds"] = time.perf_counter() - hierarchy_started
    report["hierarchy_levels"] = int(mg64.num_level)
    report["hierarchy_lat_sizes"] = [list(value) for value in mg64.lat_size_list]

    vcycle = MixedPrecisionVCycle(
        mg64, nu_pre=args.nu_pre, nu_post=args.nu_post,
        coarse_iters=args.coarse_iters)
    if args.precond == "cycle":
        cycle_preconditioner = LegacyCyclePreconditioner(
            mg64, inner_tol=args.inner_tol, inner_iter=args.inner_iter)
        precondition = cycle_preconditioner.apply
    else:
        cycle_preconditioner = None
        precondition = vcycle.apply

    # ---- two-stage (solver-level recipe) --------------------------------
    if not args.skip_two_stage:
        stage_history = []
        correction_history = []
        started = time.perf_counter()
        x_stage = bistabcg(b.to(dtype64), operator64.matvec,
                           tol=1e-5 * b_norm, max_iter=args.max_iter,
                           verbose=False, history=stage_history)
        x0 = x_stage.to(dtype128)
        x_two = bistabcg(b, operator128.matvec, tol=tol,
                         max_iter=args.max_iter, x0=x0, verbose=False,
                         history=correction_history)
        report["two_stage"] = {
            "seconds": time.perf_counter() - started,
            "stage_iterations": len(stage_history),
            "correction_iterations": len(correction_history),
            "starting_relative_residual": _rel_residual(operator128, x0, b),
            "relative_residual": _rel_residual(operator128, x_two, b),
        }

    # ---- true mixed V-cycle ---------------------------------------------
    mixed_samples = []
    outer_history = []
    for _ in range(max(1, args.repeat)):
        outer_history = []
        if cycle_preconditioner is not None:
            cycle_preconditioner.applications = 0
        started = time.perf_counter()
        x_mixed = fgmres(b, operator128.matvec, tol=tol,
                         max_iter=args.max_iter, restart=args.restart,
                         precond=precondition, if_rtol=False, verbose=False,
                         history=outer_history)
        mixed_samples.append(time.perf_counter() - started)
    mixed_seconds = sorted(mixed_samples)[len(mixed_samples) // 2]
    report["mixed_vcycle"] = {
        "seconds": mixed_seconds,
        "samples": mixed_samples,
        "outer_iterations": len(outer_history),
        "vcycle_applications": int(
            cycle_preconditioner.applications
            if cycle_preconditioner is not None else vcycle.applications),
        "vcycle_seconds": float(
            cycle_preconditioner.seconds
            if cycle_preconditioner is not None else vcycle.seconds),
        "relative_residual": _rel_residual(operator128, x_mixed, b),
    }
    if x_cold is not None:
        report["mixed_vs_cold_solution_relative"] = math.sqrt(float(
            ((x_mixed - x_cold).real ** 2).sum()
            + ((x_mixed - x_cold).imag ** 2).sum())) / max(
            math.sqrt(float((x_cold.real ** 2 + x_cold.imag ** 2).sum())),
            1e-300)

    if not args.skip_cold:
        report["speedup_mixed_vs_cold"] = (
            report["cold"]["seconds"] / report["mixed_vcycle"]["seconds"])
    residual = report["mixed_vcycle"]["relative_residual"]
    report["status"] = "PASS" if residual <= args.rtol else "FAIL"
    print(json.dumps(report, indent=1, default=str))
    print("TORCH_MIXED_VCYCLE", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
