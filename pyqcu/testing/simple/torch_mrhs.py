#!/usr/bin/env python3
"""Torch MRHS: shared multigrid setup across B right-hand sides.

Two strategies on the *same* real operator (stout-smeared random gauge,
Clover term, t anti-periodic, c128):

* ``shared``   - build the Legacy MG hierarchy once, solve every source on it
                 (``pyqcu.solver.solve_mrhs_shared``, the same strategy as
                 QUDA ``invertMultiSrc``);
* ``separate`` - build a fresh hierarchy per source and solve.

The report contains wall times, per-RHS iteration counts, the facade's
independently recomputed ``||A x_i - b_i|| / ||b_i||`` and the shared-vs-
separate solution difference.  On a CPU the batched dslash contraction is not
faster (``B`` times the flops), so setup amortisation is the MRHS mechanism
that actually removes work; this driver measures it instead of assuming it.

Usage::

    python pyqcu/testing/simple/torch_mrhs.py \
        --lat 4 4 4 8 --batch 4 --levels 2 --min-size 2 --mass 0.05
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from pyqcu import lattice
from pyqcu.api.config import MRHSControl
from pyqcu.solver import solve_mrhs_shared
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import LegacyMultigrid


def build_operator(lat, mass, csw, dtype, seed, sigma):
    kappa = 1.0 / (2.0 * mass + 8.0)
    torch.manual_seed(seed)
    U = torch.zeros([3, 3, 4, *lat], dtype=dtype)
    lattice.generate_gauge_field(U, sigma=sigma, seed=seed, verbose=False)
    U = smear.stout_smear(U, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4)
    clover = dslash.make_clover(U, kappa=torch.Tensor([kappa]), csw=csw)
    op = dslash.operator(
        U=U, clover_term=clover, kappa=torch.Tensor([kappa]),
        u_0=torch.Tensor([1.0]), support_parity=False,
        boundary_phase=(1, 1, 1, -1), verbose=False)
    return U, clover, op, kappa


def make_mg(lat, U, clover, kappa, dtype, levels, min_size, atol, max_iter):
    return LegacyMultigrid(
        dtype_list=[dtype] * levels,
        device_list=[torch.device("cpu")] * levels,
        U=U, clover_term=clover, kappa=torch.Tensor([kappa]),
        min_size=min_size, max_level=levels, mg_grid_size=(2, 2, 2, 2),
        dof_list=[12, 4][:levels], tol=atol, max_iter=max_iter,
        support_parity=False, verbose=False,
        process_grid=(1, 1, 1, 1), boundary_phase=(1, 1, 1, -1))


def rel_residual(op, x, b):
    difference = op.matvec(x) - b
    return math.sqrt(float((difference.real ** 2
                            + difference.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1e-300)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(4, 4, 4, 8))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=2)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--no-separate", action="store_true",
                        help="skip the per-RHS fresh-hierarchy baseline")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    lat = tuple(args.lat)
    dtype = torch.complex128
    U, clover, op, kappa = build_operator(
        lat, args.mass, args.csw, dtype, args.seed, args.sigma)
    gen = torch.Generator().manual_seed(args.seed + 5)
    block = torch.stack([
        torch.randn([4, 3, *lat], dtype=dtype, generator=gen)
        for _ in range(args.batch)
    ], dim=0)

    control = MRHSControl(
        rtol=args.atol, atol=0.0, max_iter=args.max_iter,
        block_size=args.batch, convergence_policy="per_rhs")

    # ---- shared hierarchy through the public facade ----------------------
    shared_started = time.perf_counter()
    result = solve_mrhs_shared(
        backend="torch",
        setup=lambda: make_mg(lat, U, clover, kappa, dtype, args.levels,
                              args.min_size, args.atol,
                              args.max_iter).init(),
        solve=lambda mg, rhs: mg.solve(rhs),
        apply=lambda mg, field: op.matvec(field),
        iterations=lambda mg, index: int(
            mg._cycle_stats.get("iterations", 0)),
        b_batch=block,
        control=control,
        verbose=False,
    )
    shared_total = time.perf_counter() - shared_started

    report = {
        "lattice": list(lat),
        "mass": args.mass,
        "levels": args.levels,
        "min_size": args.min_size,
        "batch": args.batch,
        "atol": args.atol,
        "shared": {
            "status": ("PASS" if result.converged else "FAIL"),
            "setup_seconds": result.diagnostics["setup_seconds"],
            "solve_seconds": list(result.diagnostics["solve_seconds"]),
            "total_seconds": shared_total,
            "iterations": list(result.iterations),
            "true_relative_residual": list(result.relative_true_residual),
            "thresholds": list(result.thresholds),
        },
    }

    if not args.no_separate:
        separate_solutions = []
        separate_seconds = []
        for index in range(args.batch):
            tick = time.perf_counter()
            fresh = make_mg(lat, U, clover, kappa, dtype, args.levels,
                            args.min_size, args.atol, args.max_iter)
            fresh.init()
            x = fresh.solve(block[index])
            separate_seconds.append(time.perf_counter() - tick)
            separate_solutions.append(x)
        report["separate"] = {
            "seconds": separate_seconds,
            "total_seconds": sum(separate_seconds),
            "true_relative_residual": [
                rel_residual(op, x, block[index])
                for index, x in enumerate(separate_solutions)
            ],
        }
        report["speedup_shared_vs_separate"] = (
            sum(separate_seconds) / shared_total)
        report["shared_vs_separate_solution_max_abs_diff"] = [
            float((result.x[index] - separate_solutions[index]).abs().max())
            for index in range(args.batch)
        ]
        report["status"] = (
            "PASS" if result.converged
            and all(value <= report["shared"]["thresholds"][index]
                    for index, value in
                    enumerate(report["separate"]["true_relative_residual"]))
            else "FAIL")
    else:
        report["status"] = "PASS" if result.converged else "FAIL"

    print(json.dumps(report, indent=1, default=str))
    print("TORCH_MRHS", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
