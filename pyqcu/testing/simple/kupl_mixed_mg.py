#!/usr/bin/env python3
"""Native KUPL c128-fine / c64-coarse Legacy-MG driver (G10).

The native hierarchy builder rejects per-level precision mixing, so this driver
builds the two pieces separately and hands the c64 coarse piece to the c128
solve through the documented ``set_ptrs`` extension slots:

* a c128 fine hierarchy (the production ``build_context`` path);
* an independent c64 coarse hierarchy (``build_coarse_assets(dtype=complex64)``)
  registered as its own ``LatticeSet<float>`` through ``applyInitQcu``.

The c64 ``LatticeSet`` is referenced by its registry key (the ``set_ptrs`` and
``params`` table addresses in slots 48/49), never by a raw pointer: KUPL stores
a ``"KUPL"`` slot token in ``set_ptrs[index]`` and resolves the object through
``find_lattice_set``.  Slots 50/51/52 carry the c64 hop-NN, hop-diagonal and
sitting stencils.  The c64 set and its buffers stay alive until the c128 solve
returns; ``applyEndQcu`` releases the registration afterwards.

``params[_MG_LEVEL1_DATA_TYPE_]`` is set to ``_LAT_C64_`` before the solve.  The
C++ constructor accepts exactly one mixed shape (two levels, c128 fine, c64
coarse) and throws for everything else, so a successful solve with that dtype
slot is structural proof that the float coarse path executed; the driver also
re-reads the slots and records them in the report.

Acceptance (G10): both solves must reach the independent true residual gate, and
the report must show the c64 dtype slot and non-null c64 asset addresses.  The
homogeneous c128 solve is the wall-clock and iteration baseline.

Usage::

    python pyqcu/testing/simple/kupl_mixed_mg.py --lat 8 8 8 16
    python pyqcu/testing/simple/kupl_mixed_mg.py --no-homogeneous  # mixed only
"""
from __future__ import annotations

import argparse
import json
import os
import time
import types

import numpy as np
import torch

from pyqcu.kupl import define as kd
from pyqcu.kupl import qcu
from pyqcu.testing.simple._layouts import qcu_fermion_to_kupl, qcu_gauge_to_kupl
from pyqcu.testing.simple.kupl_bistabcg import (
    load_source,
    make_params,
    relative_full_residual,
)
from pyqcu.testing.simple.kupl_mrhs import (
    _build_clover,
    _random_gauge,
    _tensor,
    build_context,
)
from pyqcu.testing.simple.kupl_multigrid import build_coarse_assets, configure_mg


def _build_c64_coarse(gauge_qdp, lat, args):
    """Build and register the c64 coarse hierarchy; return its handles.

    Every array referenced by the returned ``set_ptrs`` must outlive the c128
    solve, so the gauge and Clover buffers are returned alongside the tables
    instead of being dropped at function exit.
    """
    dtype = np.dtype(np.complex64)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    params, argv, set_ptrs = make_params(
        tuple(lat), args.mass, args.atol, args.csw, dtype, args.max_iter,
        grid=(1, 1, 1, 1))
    gauge = qcu_gauge_to_kupl(gauge_qdp.astype(dtype))
    clovers = _build_clover(gauge, params, argv, set_ptrs, tuple(lat), dtype)
    assets = build_coarse_assets(
        gauge_qdp.astype(dtype), tuple(lat), args.mass, kappa, args.csw, dtype,
        args.levels, list(args.dof), list(args.mg_grid), args.nv_iters,
        args.seed, verbose=False, device_name="cpu",
        gauge_parity=gauge, clover_assets=clovers,
        boundary_phase=tuple(args.boundary_phase))
    configure_mg(params, argv, set_ptrs, args.levels, args.atol, args.restart,
                 args.coarse_max_iter, args.coarse_tol_factor, False,
                 list(assets[0]), list(assets[1]), list(assets[2]),
                 list(assets[3]))
    params_t = _tensor(params)
    argv_t = _tensor(argv)
    set_ptrs_t = _tensor(set_ptrs)
    qcu.applyInitQcu(set_ptrs_t, params_t, argv_t)
    handles = types.SimpleNamespace(
        params=params, argv=argv, set_ptrs=set_ptrs, params_t=params_t,
        argv_t=argv_t, set_ptrs_t=set_ptrs_t, assets=assets,
        gauge=gauge, clovers=clovers)
    return handles


def _install_mixed_slots(params_view, set_ptrs_view, coarse64):
    """Point the c128 tables at the registered c64 coarse hierarchy."""
    # Keep the converted assets alive on the handle: an ascontiguousarray
    # copy would otherwise be freed at return while set_ptrs still points at it.
    # The mixed hierarchy uses the c64 child-precision null basis (matching the
    # CUDA mixed layout), so slot 30 is replaced with the c64 basis too.
    null_vectors = np.ascontiguousarray(coarse64.assets[0][0])
    hop_nn = np.ascontiguousarray(coarse64.assets[1][0])
    hop_diag = np.ascontiguousarray(coarse64.assets[2][0])
    sitting = np.ascontiguousarray(coarse64.assets[3][0])
    coarse64.null_vectors = null_vectors
    coarse64.hop_nn = hop_nn
    coarse64.hop_diag = hop_diag
    coarse64.sitting = sitting
    set_ptrs_view[30] = int(null_vectors.ctypes.data)
    params_view[kd._MG_LEVEL1_DATA_TYPE_] = kd._LAT_C64_
    set_ptrs_view[kd._SET_PTRS_COARSE64_SET_PTRS_] = int(
        coarse64.set_ptrs_t.data_ptr())
    set_ptrs_view[kd._SET_PTRS_COARSE64_PARAMS_] = int(
        coarse64.params_t.data_ptr())
    set_ptrs_view[kd._SET_PTRS_COARSE64_HNN_] = int(hop_nn.ctypes.data)
    set_ptrs_view[kd._SET_PTRS_COARSE64_HDG_] = int(hop_diag.ctypes.data)
    set_ptrs_view[kd._SET_PTRS_COARSE64_SIT_] = int(sitting.ctypes.data)
    return {
        "level1_dtype": int(params_view[kd._MG_LEVEL1_DATA_TYPE_]),
        "c64_set_ptrs_address": int(set_ptrs_view[kd._SET_PTRS_COARSE64_SET_PTRS_]),
        "c64_params_address": int(set_ptrs_view[kd._SET_PTRS_COARSE64_PARAMS_]),
        "c64_hop_nn_address": int(set_ptrs_view[kd._SET_PTRS_COARSE64_HNN_]),
        "c64_hop_diag_address": int(set_ptrs_view[kd._SET_PTRS_COARSE64_HDG_]),
        "c64_sitting_address": int(set_ptrs_view[kd._SET_PTRS_COARSE64_SIT_]),
    }


def _solve(solver, source, phase, kappa):
    started = time.perf_counter()
    solution = solver.solve(torch.from_numpy(np.ascontiguousarray(source)))
    seconds = time.perf_counter() - started
    solution_np = np.array(solution.numpy(), copy=True)
    residual = relative_full_residual(
        source, solution_np, solver.gauge.numpy(),
        solver.clover_even.numpy(), solver.clover_odd.numpy(), kappa,
        phase=phase)
    return solution_np, seconds, residual


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--levels", type=int, default=2,
                        help="the mixed hierarchy is exactly two levels")
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 24))
    parser.add_argument("--mg-grid", type=int, nargs=4, default=(2, 2, 2, 2))
    parser.add_argument("--nv-iters", type=int, default=2)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=200)
    parser.add_argument("--coarse-tol-factor", type=float, default=1e4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--boundary-phase", type=int, nargs=4,
                        default=(1, 1, 1, -1))
    parser.add_argument("--local-stencil-batch", type=int, default=4)
    parser.add_argument("--no-homogeneous", action="store_true",
                        help="skip the homogeneous c128 baseline solve")
    parser.add_argument("--verbose", action="store_true",
                        help="keep the backend FGMRES/coarse diagnostics")
    parser.add_argument("--report", default=None,
                        help="optional path for the JSON report")
    args = parser.parse_args(argv)
    if args.levels != 2:
        parser.error("the c128-fine/c64-coarse mixed hierarchy is exactly two "
                     "levels")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    lat = tuple(int(value) for value in args.lat)
    phase = tuple(int(value) for value in args.boundary_phase)
    os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(
        str(int(value)) for value in phase)

    dtype128 = np.dtype(np.complex128)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    gauge_qdp = _random_gauge(lat, args.seed, args.sigma)
    source = qcu_fermion_to_kupl(load_source(None, lat, args.seed + 11, dtype128))

    report = {
        "backend": "kupl",
        "operation": "mixed_precision_hierarchy",
        "lattice": list(lat),
        "mass": args.mass,
        "csw": args.csw,
        "levels": args.levels,
        "dof": list(args.dof[:args.levels]),
        "mg_grid": list(args.mg_grid),
        "boundary_phase": list(phase),
        "atol": args.atol,
    }

    homogeneous = None
    if not args.no_homogeneous:
        solver, assets, gauge, params, _kappa = build_context(
            gauge_qdp, args, dtype128)
        if not args.verbose:
            solver.params[kd._VERBOSE_] = 0
        x_h, seconds, residual = _solve(solver, source, phase, kappa)
        solver.close()
        del assets
        homogeneous = {"seconds": seconds, "relative_residual": residual,
                       "solution": x_h}
        report["homogeneous_c128"] = {
            "seconds": seconds, "relative_residual": residual}

    coarse64 = _build_c64_coarse(gauge_qdp, lat, args)
    try:
        solver, assets, gauge, params, _kappa = build_context(
            gauge_qdp, args, dtype128)
        if not args.verbose:
            solver.params[kd._VERBOSE_] = 0
        slots = _install_mixed_slots(solver.params.numpy(),
                                     solver.set_ptrs.numpy(), coarse64)
        x_m, seconds, residual = _solve(solver, source, phase, kappa)
        solver.close()
        del assets
    finally:
        qcu.applyEndQcu(coarse64.set_ptrs_t, coarse64.params_t)
        coarse64.set_ptrs[coarse64.params[kd._SET_INDEX_]] = 0
        del coarse64

    mixed = {"seconds": seconds, "relative_residual": residual}
    report["mixed_c128_c64"] = {
        "seconds": seconds, "relative_residual": residual, "slots": slots}
    structural = (slots["level1_dtype"] == kd._LAT_C64_ and
                  all(slots[key] != 0 for key in (
                      "c64_set_ptrs_address", "c64_params_address",
                      "c64_hop_nn_address", "c64_hop_diag_address",
                      "c64_sitting_address")))
    report["mixed_branch"] = {
        "structural_proof": structural,
        "note": ("the backend accepts the c64 dtype slot only through the "
                 "mixed constructor branch; it throws otherwise"),
    }
    if homogeneous is not None:
        difference = x_m - homogeneous["solution"]
        report["solution_max_abs_diff"] = float(
            np.abs(difference).max())
        report["speedup"] = (
            homogeneous["seconds"] / mixed["seconds"]
            if mixed["seconds"] > 0 else None)
    ok = (residual <= args.atol and structural and
          (homogeneous is None or
           homogeneous["relative_residual"] <= args.atol))
    report["status"] = "PASS" if ok else "FAIL"
    print(json.dumps(report, indent=1, default=str))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, default=str)
    print("KUPL_MIXED_MG", report["status"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
