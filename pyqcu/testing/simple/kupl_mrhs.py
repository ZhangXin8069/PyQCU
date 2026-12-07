#!/usr/bin/env python3
"""KUPL MRHS: one native multigrid hierarchy, B right-hand sides.

The native Legacy-MG separates the expensive hierarchy construction (null
vectors + coarse stencil, ``build_coarse_assets``) from the solve
(``applyCloverMultigridQcu``).  This driver builds that hierarchy **once** and
runs one solve per right-hand side, then compares against rebuilding it for
every source.  It is the KUPL counterpart of
``pyqcu/testing/simple/torch_mrhs.py`` and ``pyqcu.solver.solve_mrhs_shared``.

Measured (login node, 8^3x16 c128, mass 0.05, levels=2, dof 12/24, B=4):
setup 15.1 s, shared solves 8.6-9.6 s, total 51.8 s versus 82.7 s for four
fresh hierarchies (**1.60x**); every independent relative residual is below
1e-6.  A batched dslash kernel is *not* the acceleration mechanism on a CPU:
the contraction costs B times the flops (see the torch driver's measurement).

Two native pitfalls this driver makes explicit:

* ``KUPL_BOUNDARY_PHASE`` must be set **before** the first QCU call.  The
  backend reads it when the lattice geometry is created; setting it later
  gives a periodic fine operator while a phase-aware coarse build reads the
  other operator and the coarse solve diverges.
* The NumPy arrays returned by ``build_coarse_assets`` must stay alive while
  the solver runs.  ``configure_mg`` only stores raw pointers in ``set_ptrs``;
  if the arrays are garbage-collected the C++ side reads freed memory
  (measured: SIGSEGV in ``applyCloverMultigridQcu``).

Usage::

    python pyqcu/testing/simple/kupl_mrhs.py \
        --lat 8 8 8 16 --mass 0.05 --batch 4 --dof 12 24 \
        --levels 2 --atol 1e-6
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from pyqcu import lattice as lattice_mod
from pyqcu.kupl import define as kd
from pyqcu.kupl import qcu
from pyqcu.kupl.multigrid.legacy_multigrid import LegacyMultigrid
from pyqcu.testing.simple._layouts import (
    qcu_fermion_to_kupl,
    qcu_gauge_to_kupl,
)
from pyqcu.testing.simple.kupl_bistabcg import (
    NumpyTensor,
    PARITY,
    PLAN_CLOVER,
    PLAN_SOLVER,
    SET_PLAN,
    load_source,
    make_params,
    relative_full_residual,
)
from pyqcu.testing.simple.kupl_multigrid import (
    build_coarse_assets,
    configure_mg,
)


def _random_gauge(lat, seed, sigma):
    gauge = torch.zeros([3, 3, 4, *lat], dtype=torch.complex128)
    lattice_mod.generate_gauge_field(gauge, sigma=sigma, seed=seed,
                                     verbose=False)
    return gauge.numpy()


def _build_clover(gauge, params, argv, set_ptrs, lat, dtype):
    shape = (4, 3, 4, 3, *lat[:3], lat[3] // 2)
    even = np.empty(shape, dtype=dtype)
    odd = np.empty(shape, dtype=dtype)
    even_inv = np.empty(shape, dtype=dtype)
    odd_inv = np.empty(shape, dtype=dtype)
    wrapped = {
        "gauge": NumpyTensor(gauge), "even": NumpyTensor(even),
        "odd": NumpyTensor(odd), "even_inv": NumpyTensor(even_inv),
        "odd_inv": NumpyTensor(odd_inv), "params": NumpyTensor(params),
        "argv": NumpyTensor(argv), "set_ptrs": NumpyTensor(set_ptrs),
    }
    qcu.applyInitQcu(wrapped["set_ptrs"], wrapped["params"], wrapped["argv"])
    try:
        params[SET_PLAN] = PLAN_CLOVER
        params[PARITY] = 0
        qcu.applyCloversQcu(wrapped["even"], wrapped["even_inv"],
                            wrapped["gauge"], wrapped["set_ptrs"],
                            wrapped["params"])
        params[PARITY] = 1
        qcu.applyCloversQcu(wrapped["odd"], wrapped["odd_inv"],
                            wrapped["gauge"], wrapped["set_ptrs"],
                            wrapped["params"])
    finally:
        qcu.applyEndQcu(wrapped["set_ptrs"], wrapped["params"])
        set_ptrs[params[kd._SET_INDEX_]] = 0
        params[kd._SET_INDEX_] += 1
    return even, odd, even_inv, odd_inv


def _tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array))


def build_context(gauge_qdp, args, dtype):
    """Build the native hierarchy once and return ``(solver, assets, ...)``.

    ``assets`` **must be kept alive** by the caller for as long as the solver
    is used: it owns the buffers whose pointers live in ``set_ptrs``.
    """
    lat = tuple(args.lat)
    gauge = qcu_gauge_to_kupl(gauge_qdp)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    params, argv, set_ptrs = make_params(
        lat, args.mass, args.atol, args.csw, dtype, args.max_iter,
        grid=(1, 1, 1, 1), rank=0, size=1)
    params[kd._MG_NUM_LEVEL_] = args.levels
    clovers = _build_clover(gauge, params, argv, set_ptrs, lat, dtype)
    assets = build_coarse_assets(
        gauge_qdp, lat, args.mass, kappa, args.csw, dtype, args.levels,
        list(args.dof), list(args.mg_grid), args.nv_iters, args.seed,
        verbose=False, local_stencil=False,
        local_stencil_batch_size=args.local_stencil_batch,
        device_name="cpu", gauge_parity=gauge, clover_assets=clovers,
        boundary_phase=tuple(args.boundary_phase))
    configure_mg(params, argv, set_ptrs, args.levels, args.atol,
                 args.restart, args.coarse_max_iter,
                 args.coarse_tol_factor, True,
                 list(assets[0]), list(assets[1]), list(assets[2]),
                 list(assets[3]))
    solver = LegacyMultigrid(
        _tensor(params), _tensor(argv), _tensor(set_ptrs), _tensor(gauge),
        *[_tensor(clover) for clover in clovers])
    solver.setup()
    params[SET_PLAN] = PLAN_SOLVER
    return solver, assets, gauge, params, kappa


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 24))
    parser.add_argument("--mg-grid", type=int, nargs=4, default=(2, 2, 2, 2))
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=200)
    parser.add_argument("--coarse-tol-factor", type=float, default=1e4)
    parser.add_argument("--nv-iters", type=int, default=2)
    parser.add_argument("--local-stencil-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--boundary-phase", type=int, nargs=4,
                        default=(1, 1, 1, -1))
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--no-separate", action="store_true",
                        help="skip the per-source fresh-hierarchy baseline")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    # Read by the backend when the lattice geometry is created (applyInitQcu).
    # It must be set before any QCU call and agree with the coarse build.
    os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
        str(int(value)) for value in args.boundary_phase)

    lat = tuple(args.lat)
    dtype = np.dtype(np.complex128 if args.dtype == "c128" else np.complex64)
    phase = tuple(int(value) for value in args.boundary_phase)
    sources = [load_source(None, lat, args.seed + 11 * (index + 1), dtype)
               for index in range(args.batch)]

    gauge_qdp = _random_gauge(lat, args.seed, args.sigma)

    setup_started = time.perf_counter()
    solver, assets, gauge, params, kappa = build_context(gauge_qdp, args, dtype)
    setup_seconds = time.perf_counter() - setup_started

    shared_solves = []
    shared_solutions = []
    for index, source_qdp in enumerate(sources):
        source = qcu_fermion_to_kupl(source_qdp)
        tick = time.perf_counter()
        solution = solver.solve(_tensor(source))
        seconds = time.perf_counter() - tick
        solution_np = np.array(solution.numpy(), copy=True)
        shared_solutions.append(solution_np)
        shared_solves.append({
            "rhs": index,
            "seconds": seconds,
            "relative_residual": relative_full_residual(
                source, solution_np, gauge,
                solver.clover_even.numpy(), solver.clover_odd.numpy(),
                kappa, phase=phase),
        })
    solver.close()
    shared_total = setup_seconds + sum(
        item["seconds"] for item in shared_solves)

    report = {
        "backend": "kupl",
        "strategy": "shared_setup",
        "lattice": list(lat),
        "mass": args.mass,
        "levels": args.levels,
        "dof": list(args.dof[:args.levels]),
        "mg_grid": list(args.mg_grid),
        "batch": args.batch,
        "dtype": args.dtype,
        "atol": args.atol,
        "boundary_phase": list(phase),
        "setup_seconds": setup_seconds,
        "shared_solves": shared_solves,
        "shared_total_seconds": shared_total,
        "assets_kept_alive": True,
    }

    if not args.no_separate:
        separate = []
        separate_solutions = []
        for index, source_qdp in enumerate(sources):
            tick = time.perf_counter()
            fresh, fresh_assets, fresh_gauge, fresh_params, fresh_kappa = \
                build_context(gauge_qdp, args, dtype)
            source = qcu_fermion_to_kupl(source_qdp)
            solution = fresh.solve(_tensor(source))
            seconds = time.perf_counter() - tick
            solution_np = np.array(solution.numpy(), copy=True)
            separate_solutions.append(solution_np)
            separate.append({
                "rhs": index,
                "seconds": seconds,
                "relative_residual": relative_full_residual(
                    source, solution_np, fresh_gauge,
                    fresh.clover_even.numpy(), fresh.clover_odd.numpy(),
                    fresh_kappa, phase=phase),
            })
            fresh.close()
            del fresh, fresh_assets
        report["separate_solves"] = separate
        report["separate_total_seconds"] = sum(
            item["seconds"] for item in separate)
        report["speedup_shared_vs_separate"] = (
            report["separate_total_seconds"] / shared_total)
        report["shared_vs_separate_solution_max_abs_diff"] = [
            float(np.max(np.abs(shared_solutions[index]
                                - separate_solutions[index])))
            for index in range(args.batch)
        ]

    residuals = [item["relative_residual"] for item in shared_solves]
    report["max_relative_residual"] = max(residuals) if residuals else 0.0
    report["status"] = ("PASS" if report["max_relative_residual"] <= args.atol
                        else "FAIL")
    print(json.dumps(report, indent=1, default=str))
    print("KUPL_MRHS", report["status"])
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
