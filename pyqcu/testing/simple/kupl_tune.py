#!/usr/bin/env python3
"""KUPL Legacy-MG autotune over the post-smoothing count (``mu_post``).

Builds the multigrid hierarchy **once**, then measures one solve per candidate
with ``pyqcu.tools.tune.search``.  The measurement window covers only the
native solve; the independent NumPy residual is recomputed after the search so
it cannot dominate the timing.  The winner and every sample are written to the
tune cache; a second run with the same identity is a cache hit and performs no
measurement.

The candidate list starts with ``mu_post=0`` (the production default), so a
tie keeps the existing behaviour.

Usage::

    python pyqcu/testing/simple/kupl_tune.py \
        --lat 8 8 8 16 --levels 2 --dof 12 24 --atol 1e-6
    python pyqcu/testing/simple/kupl_tune.py ...   # second run: cache hit
"""
from __future__ import annotations

import argparse
import json
import os
import time
import types

import numpy as np
import torch

from pyqcu.kupl import define as kupl_define
from pyqcu.kupl import qcu
from pyqcu.testing.simple import kupl_mrhs
from pyqcu.testing.simple._layouts import qcu_fermion_to_kupl
from pyqcu.testing.simple.kupl_bistabcg import (
    load_source,
    relative_full_residual,
)
from pyqcu.tools import tune

MG_USE_OUTER_MODE = 54
MG_MODE_FGMRES = int(kupl_define._MG_MODE_FGMRES_)
DEFAULT_CANDIDATES = (0, 4, 8, 32)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 24))
    parser.add_argument("--mg-grid", type=int, nargs=4, default=(2, 2, 2, 2))
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=200)
    parser.add_argument("--coarse-tol-factor", type=float, default=1e4)
    parser.add_argument("--nv-iters", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--boundary-phase", type=int, nargs=4,
                        default=(1, 1, 1, -1))
    parser.add_argument("--candidates", type=int, nargs="+",
                        default=DEFAULT_CANDIDATES)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--force", action="store_true",
                        help="ignore an existing cache row")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    lat = tuple(int(value) for value in args.lat)
    phase = tuple(int(value) for value in args.boundary_phase)
    # The backend reads the phase when the geometry is created (inside
    # build_context); set it before the first QCU call.
    os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
        str(int(value)) for value in phase)
    dtype = np.dtype(np.complex128)
    gauge_qdp = kupl_mrhs._random_gauge(lat, args.seed, args.sigma)
    kupl_args = types.SimpleNamespace(
        lat=list(lat), mass=args.mass, csw=args.csw, atol=args.atol,
        max_iter=args.max_iter, levels=args.levels,
        dof=list(args.dof[:args.levels]), mg_grid=list(args.mg_grid),
        nv_iters=args.nv_iters, seed=args.seed, local_stencil_batch=4,
        boundary_phase=phase, restart=args.restart,
        coarse_max_iter=args.coarse_max_iter,
        coarse_tol_factor=args.coarse_tol_factor)
    solver, assets, gauge, params, kappa = kupl_mrhs.build_context(
        gauge_qdp, kupl_args, dtype)
    source = qcu_fermion_to_kupl(
        load_source(None, lat, args.seed + 11, dtype))

    solutions: dict[int, np.ndarray] = {}

    def measure(config):
        mu_post = int(config["mu_post"])
        mode = MG_MODE_FGMRES
        if mu_post > 0:
            mode |= (mu_post + 1) << 16
        params[MG_USE_OUTER_MODE] = mode
        result = solver.solve(torch.from_numpy(np.ascontiguousarray(source)))
        solutions[mu_post] = np.array(result.numpy(), copy=True)
        return {"mu_post": mu_post, "outer_mode": mode}

    key = tune.TuneKey(
        backend="kupl", operation="legacy_mg_mu_post",
        geometry=("%dx%dx%dx%d|grid=1x1x1x1" % lat),
        dtype="c64" if dtype == np.dtype(np.complex64) else "c128",
        device="cpu",
        aux=("levels=%d,dof=%s,mass=%g,csw=%g,seed=%d,sigma=%g,phase=%s"
             % (args.levels, ".".join(str(v) for v in args.dof[:args.levels]),
                args.mass, args.csw, args.seed, args.sigma,
                ".".join(str(v) for v in phase))))
    cache = tune.TuneCache(args.cache) if args.cache else None
    started = time.perf_counter()
    result = tune.search(
        key,
        [(f"mu_post={value}", {"mu_post": value})
         for value in args.candidates],
        measure,
        warmup=1, repeat=1, cache=cache, use_cache=not args.force,
        log=None)
    search_seconds = time.perf_counter() - started

    # A cache hit skips every measurement; run the winner once (outside the
    # timed search) so the independent residual still has a solution to check.
    best_mu = int(result.best_config.get("mu_post", 0))
    if not solutions:
        measure({"mu_post": best_mu})

    # Independent residuals after the timed search (never inside the window).
    residuals = {}
    for mu_post, solution in solutions.items():
        residuals[mu_post] = relative_full_residual(
            source, solution, gauge, solver.clover_even.numpy(),
            solver.clover_odd.numpy(), kappa, phase=phase)
    solver.close()
    del assets

    baseline = result.samples[0].median if result.samples else None
    best_seconds = result.best_seconds
    report = {
        "backend": "kupl",
        "operation": "legacy_mg_mu_post",
        "lattice": list(lat),
        "levels": args.levels,
        "dof": list(args.dof[:args.levels]),
        "cached": bool(result.cached),
        "search_seconds": search_seconds,
        "best_label": result.best_label,
        "best_mu_post": best_mu,
        "best_seconds": best_seconds,
        "baseline_mu_post": int(result.samples[0].config.get("mu_post", 0))
        if result.samples else None,
        "baseline_seconds": baseline,
        "speedup_vs_baseline": (baseline / best_seconds
                                if baseline and best_seconds else None),
        "samples": [sample.as_dict() for sample in result.samples],
        "independent_residuals": {str(k): v for k, v in residuals.items()},
        "max_relative_residual": (max(residuals.values())
                                  if residuals else None),
        "status": ("PASS" if residuals
                   and max(residuals.values()) <= args.atol else "FAIL"),
    }
    print(json.dumps(report, indent=1, default=str))
    print("KUPL_TUNE", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
