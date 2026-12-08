#!/usr/bin/env python3
"""Torch autotune for the true mixed-precision cycle preconditioner.

Builds one c64 Legacy hierarchy, then measures one c128 FGMRES solve per
``(inner_tol, inner_iter)`` candidate with ``pyqcu.tools.tune.search``.  The
timed window covers only the outer solve; the independent c128 residual is
recomputed after the search.  The winner and every sample are cached by
identity, so a second run is a cache hit and performs no measurement.

The candidate list starts with the measured production default
``(0.6, 4)``, so a tie keeps it.

Usage::

    python pyqcu/testing/simple/torch_tune.py --lat 8 8 8 16 --levels 2 --min-size 4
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
    LegacyCyclePreconditioner,
    LegacyMultigrid,
    fgmres,
)
from pyqcu.tools import tune

DEFAULT_CANDIDATES = ((0.6, 4), (0.5, 5), (0.4, 6), (0.3, 10))


def _relative_residual(operator, x, b):
    difference = operator.matvec(x) - b
    return math.sqrt(float((difference.real ** 2
                            + difference.imag ** 2).sum())) / max(
        math.sqrt(float((b.real ** 2 + b.imag ** 2).sum())), 1e-300)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 4))
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--restart", type=int, default=10)
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--candidates", type=float, nargs="+",
                        default=[value for pair in DEFAULT_CANDIDATES
                                 for value in pair],
                        help="flattened inner_tol inner_iter pairs")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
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
    operator = dslash.operator(
        U=U, clover_term=clover, kappa=float(kappa),
        u_0=torch.Tensor([1.0]), support_parity=False,
        boundary_phase=phase, verbose=False)
    hierarchy_started = time.perf_counter()
    mg = LegacyMultigrid(
        dtype_list=[dtype64] * args.levels,
        device_list=[torch.device("cpu")] * args.levels,
        U=U.to(dtype64), clover_term=clover.to(dtype64),
        kappa=float(kappa), min_size=args.min_size,
        max_level=args.levels, mg_grid_size=(2, 2, 2, 2),
        dof_list=list(args.dof[:args.levels]), tol=args.rtol,
        max_iter=args.max_iter, support_parity=False, verbose=False,
        process_grid=(1, 1, 1, 1), boundary_phase=phase)
    mg.init()
    hierarchy_seconds = time.perf_counter() - hierarchy_started

    generator = torch.Generator().manual_seed(args.seed + 5)
    b = torch.randn([4, 3, *lat], dtype=dtype128, generator=generator)
    solutions = {}

    def measure(config):
        preconditioner = LegacyCyclePreconditioner(
            mg, inner_tol=float(config["inner_tol"]),
            inner_iter=int(config["inner_iter"]))
        history = []
        solution = fgmres(
            b, operator.matvec, tol=args.rtol, max_iter=args.max_iter,
            restart=args.restart, precond=preconditioner.apply,
            if_rtol=True, verbose=False, history=history)
        key = (float(config["inner_tol"]), int(config["inner_iter"]))
        solutions[key] = solution
        return {"outer_iterations": len(history), "config": list(key)}

    pairs = list(zip(args.candidates[0::2], args.candidates[1::2]))
    key = tune.TuneKey(
        backend="torch", operation="mixed_mg_cycle",
        geometry=("%dx%dx%dx%d" % lat), dtype="c128", device="cpu",
        aux=("levels=%d,min_size=%d,dof=%s,mass=%g,csw=%g,seed=%d,rtol=%g"
             % (args.levels, args.min_size,
                ".".join(str(v) for v in args.dof[:args.levels]),
                args.mass, args.csw, args.seed, args.rtol)))
    cache = tune.TuneCache(args.cache) if args.cache else None
    started = time.perf_counter()
    result = tune.search(
        key,
        [(f"tol={tol:g},iter={it}", {"inner_tol": tol, "inner_iter": it})
         for tol, it in pairs],
        measure, warmup=0, repeat=1, cache=cache,
        use_cache=not args.force, log=None)
    search_seconds = time.perf_counter() - started

    if not solutions:
        best_tol = float(result.best_config["inner_tol"])
        best_iter = int(result.best_config["inner_iter"])
        measure({"inner_tol": best_tol, "inner_iter": best_iter})
    residuals = {f"{tol:g}/{it}": _relative_residual(
        operator, solution, b) for (tol, it), solution in solutions.items()}
    mg.end()

    baseline = result.samples[0].median if result.samples else None
    best_seconds = result.best_seconds
    report = {
        "backend": "torch", "operation": "mixed_mg_cycle",
        "lattice": list(lat), "levels": args.levels,
        "hierarchy_seconds": hierarchy_seconds,
        "cached": bool(result.cached),
        "search_seconds": search_seconds,
        "best_label": result.best_label,
        "best_seconds": best_seconds,
        "baseline_seconds": baseline,
        "speedup_vs_baseline": (baseline / best_seconds
                                if baseline and best_seconds else None),
        "samples": [sample.as_dict() for sample in result.samples],
        "independent_residuals": residuals,
        "max_relative_residual": max(residuals.values()) if residuals else None,
        "status": ("PASS" if residuals
                   and max(residuals.values()) <= 1e-5 else "FAIL"),
    }
    print(json.dumps(report, indent=1, default=str))
    print("TORCH_TUNE", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
