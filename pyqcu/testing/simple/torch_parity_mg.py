#!/usr/bin/env python3
"""Torch parity (Schur) multi-level MG driver vs the full-field hierarchy.

Builds the same gauge/Clover operator twice: the full-field Legacy hierarchy
and the compact-odd (Schur) hierarchy, then solves the same random source and
compares the independent full-operator residual and the solution difference.

The parity hierarchy lives on ``[12, Lx, Ly, Lz, Lt//2]`` with Schur-based null
vectors and a lazy ``R A P`` coarse operator at every level.  It is
correctness-first: one coarse application costs one fine-level matvec (a stored
33-stencil is the performance follow-up), and cached coarse assets are not
supported on this path.

Usage::

    python pyqcu/testing/simple/torch_parity_mg.py \
        --lat 8 8 8 16 --levels 3 --min-size 2 --dof 12 4 4
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from pyqcu import lattice
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import LegacyMultigrid


def _build(lat, support_parity, *, levels, dof, min_size, mass, csw, phase,
           seed):
    kappa = 1.0 / (2.0 * mass + 8.0)
    torch.manual_seed(seed)
    U = torch.zeros([3, 3, 4, *lat], dtype=torch.complex128)
    lattice.generate_gauge_field(U, sigma=0.12, seed=seed, verbose=False)
    U = smear.stout_smear(U, nstep=1, rho=0.125, support_parallel=False,
                          dir_ignore=4)
    clover = dslash.make_clover(U, kappa=torch.Tensor([kappa]), csw=csw)
    operator = dslash.operator(
        U=U, clover_term=clover, kappa=torch.Tensor([kappa]),
        u_0=torch.Tensor([1.0]), support_parity=False,
        boundary_phase=phase, verbose=False)
    started = time.perf_counter()
    mg = LegacyMultigrid(
        dtype_list=[torch.complex128] * levels,
        device_list=[torch.device("cpu")] * levels,
        U=U, clover_term=clover, kappa=torch.Tensor([kappa]),
        min_size=min_size, max_level=levels, mg_grid_size=(2, 2, 2, 2),
        dof_list=list(dof[:levels]), tol=1e-6, max_iter=2000,
        support_parity=support_parity, verbose=False,
        process_grid=(1, 1, 1, 1), boundary_phase=phase)
    mg.init()
    return mg, operator, time.perf_counter() - started


def _relative_residual(operator, x, b):
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2
                            + difference.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1e-300)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--min-size", type=int, default=2)
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 4, 4))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    lat = tuple(int(value) for value in args.lat)
    phase = (1, 1, 1, -1)
    generator = torch.Generator().manual_seed(args.seed + 7)
    b = torch.randn([4, 3, *lat], dtype=torch.complex128, generator=generator)

    report = {"lattice": list(lat), "levels": args.levels,
              "min_size": args.min_size, "dof": list(args.dof[:args.levels])}
    solutions = {}
    for name, parity in (("full", False), ("parity", True)):
        try:
            mg, operator, setup_seconds = _build(
                lat, parity, levels=args.levels, dof=args.dof,
                min_size=args.min_size, mass=args.mass, csw=args.csw,
                phase=phase, seed=args.seed)
            started = time.perf_counter()
            solution = mg.solve(b)
            solve_seconds = time.perf_counter() - started
            solutions[name] = solution
            report[name] = {
                "status": "PASS",
                "setup_seconds": setup_seconds,
                "solve_seconds": solve_seconds,
                "levels": int(mg.num_level),
                "residual": _relative_residual(operator, solution, b),
            }
            mg.end()
        except Exception as exc:
            report[name] = {"status": "ERROR",
                            "error": f"{type(exc).__name__}: {exc}"}
    if len(solutions) == 2:
        difference = solutions["parity"] - solutions["full"]
        report["solution_relative"] = float(
            (difference.abs() ** 2).sum().sqrt()
            / max((solutions["full"].abs() ** 2).sum().sqrt(), 1e-30))
    passed = all(report.get(name, {}).get("status") == "PASS"
                 and report[name]["residual"] <= 1e-5
                 for name in ("full", "parity"))
    report["status"] = "PASS" if passed else "FAIL"
    print(json.dumps(report, indent=1, default=str))
    print("TORCH_PARITY_MG", report["status"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
