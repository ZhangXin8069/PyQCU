#!/usr/bin/env python3
"""Same-input cross-check: KUPL vs Torch shared-setup MRHS.

Both backends receive the **same** gauge field and the **same** right-hand
sides.  Each builds its own multigrid hierarchy once and solves every source
on it; the comparison is the per-source solution difference and the two
independently recomputed residuals.

This is the cross-validation required by
``skills/pyqcu-three-backend-parity`` for the shared-setup MRHS feature.  The
expected agreement is the known cross-backend Clover-construction difference
(~1e-9 relative at c128), not bit equality.

Usage::

    python pyqcu/testing/simple/mrhs_cross_check.py \
        --lat 4 4 4 8 --mass 0.05 --batch 4
"""
from __future__ import annotations

import argparse
import json
import math
import types

import numpy as np
import torch

from pyqcu import lattice
from pyqcu.kupl.multigrid.legacy_multigrid import LegacyMultigrid as KuplMG
from pyqcu.testing.simple._layouts import (
    kupl_fermion_to_qcu,
    qcu_fermion_to_kupl,
)
from pyqcu.testing.simple.kupl_bistabcg import load_source, relative_full_residual
from pyqcu.testing.simple.kupl_mrhs import build_context as build_kupl_context
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import LegacyMultigrid as TorchMG


def _torch_operator(U, clover, kappa):
    return dslash.operator(
        U=U, clover_term=clover, kappa=torch.Tensor([kappa]),
        u_0=torch.Tensor([1.0]), support_parity=False,
        boundary_phase=(1, 1, 1, -1), verbose=False)


def _torch_residual(operator, x, b):
    difference = operator.matvec(x) - b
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
    parser.add_argument("--torch-min-size", type=int, default=2)
    parser.add_argument("--torch-dof", type=int, nargs="+", default=(12, 4))
    parser.add_argument("--kupl-dof", type=int, nargs="+", default=(12, 4))
    parser.add_argument("--mg-grid", type=int, nargs=4, default=(2, 2, 2, 2))
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--solution-rtol", type=float, default=1e-6)
    parser.add_argument(
        "--cross-atol", type=float, default=1e-8,
        help="threshold for each backend's operator applied to the *other* "
             "backend's solution.  The known cross-backend Clover-construction "
             "difference is ~1e-9, amplified to ~6e-9 in this cross-residual; "
             "it is not a solver failure (docs/mrhs_shared_setup.md).")
    args = parser.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    lat = tuple(args.lat)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    phase = (1, 1, 1, -1)
    dtype128 = torch.complex128
    np_dtype = np.dtype(np.complex128)

    # One gauge field, shared by both backends.
    torch.manual_seed(args.seed)
    U = torch.zeros([3, 3, 4, *lat], dtype=dtype128)
    lattice.generate_gauge_field(U, sigma=args.sigma, seed=args.seed,
                                 verbose=False)
    gauge_qdp = U.numpy()

    # One set of right-hand sides, shared by both backends.
    sources = [load_source(None, lat, args.seed + 11 * (index + 1), np_dtype)
               for index in range(args.batch)]

    report = {"lattice": list(lat), "mass": args.mass, "batch": args.batch,
              "levels": args.levels, "seed": args.seed,
              "solution_rtol": args.solution_rtol}

    # ---- Torch: one c128 hierarchy, B solves -----------------------------
    U_t = smear.stout_smear(U, nstep=1, rho=0.125,
                            support_parallel=False, dir_ignore=4)
    clover_t = dslash.make_clover(U_t, kappa=torch.Tensor([kappa]),
                                  csw=args.csw)
    operator_t = _torch_operator(U_t, clover_t, kappa)
    generator = torch.Generator().manual_seed(args.seed + 5)
    block_t = torch.stack([
        torch.tensor(source, dtype=dtype128) for source in sources], dim=0)
    torch_mg = TorchMG(
        dtype_list=[dtype128] * args.levels,
        device_list=[torch.device("cpu")] * args.levels,
        U=U_t, clover_term=clover_t, kappa=torch.Tensor([kappa]),
        min_size=args.torch_min_size, max_level=args.levels,
        mg_grid_size=tuple(args.mg_grid),
        dof_list=list(args.torch_dof[:args.levels]),
        tol=args.atol, max_iter=args.max_iter, support_parity=False,
        verbose=False, process_grid=(1, 1, 1, 1),
        boundary_phase=phase)
    torch_mg.init()
    torch_solutions = []
    torch_residuals = []
    for index, source in enumerate(block_t):
        solution = torch_mg.solve(source)
        torch_solutions.append(solution)
        torch_residuals.append(_torch_residual(operator_t, solution, source))
    torch_mg.end()

    # ---- KUPL: one native hierarchy, B solves ----------------------------
    # Torch's stout is applied to the gauge before both solves, so the KUPL
    # side receives the smeared gauge (the shared-starting-point contract:
    # both backends solve the same operator).
    gauge_smeared_qdp = U_t.numpy()
    kupl_args = types.SimpleNamespace(
        lat=list(lat), mass=args.mass, csw=args.csw, atol=args.atol,
        max_iter=args.max_iter, levels=args.levels,
        dof=list(args.kupl_dof[:args.levels]),
        mg_grid=list(args.mg_grid), nv_iters=2, seed=args.seed,
        local_stencil_batch=4, boundary_phase=phase, restart=5,
        coarse_max_iter=200, coarse_tol_factor=1e4)
    kupl_solver, kupl_assets, kupl_gauge, kupl_params, kupl_kappa = \
        build_kupl_context(gauge_smeared_qdp, kupl_args, np_dtype)
    kupl_solutions = []
    kupl_residuals = []
    for index, source in enumerate(sources):
        kupl_source = qcu_fermion_to_kupl(source)
        solution = kupl_solver.solve(torch.from_numpy(
            np.ascontiguousarray(kupl_source)))
        solution_np = np.array(solution.numpy(), copy=True)
        kupl_solutions.append(kupl_fermion_to_qcu(solution_np))
        kupl_residuals.append(relative_full_residual(
            kupl_source, solution_np, kupl_gauge,
            kupl_solver.clover_even.numpy(), kupl_solver.clover_odd.numpy(),
            kupl_kappa, phase=phase))
    kupl_solver_clover_even = np.array(kupl_solver.clover_even.numpy(),
                                       copy=True)
    kupl_solver_clover_odd = np.array(kupl_solver.clover_odd.numpy(),
                                      copy=True)
    kupl_solver.close()
    del kupl_assets

    # ---- compare --------------------------------------------------------
    differences = []
    for index in range(args.batch):
        left = np.asarray(torch_solutions[index].numpy())
        right = np.asarray(kupl_solutions[index])
        denominator = max(float(np.linalg.norm(right)), 1e-300)
        differences.append(float(np.linalg.norm(left - right) / denominator))
    # Cross-residuals: each backend's operator applied to the *other*
    # backend's solution.  A systematic operator difference that cancels in
    # the direct solution comparison still shows up here.
    torch_cross = []
    kupl_cross = []
    for index in range(args.batch):
        torch_solution = torch_solutions[index]
        kupl_solution = kupl_solutions[index]
        source = torch.tensor(sources[index], dtype=dtype128)
        torch_cross.append(_torch_residual(
            operator_t, torch.tensor(kupl_solution, dtype=dtype128), source))
        kupl_cross.append(relative_full_residual(
            qcu_fermion_to_kupl(sources[index]),
            qcu_fermion_to_kupl(np.asarray(torch_solution.numpy())),
            kupl_gauge, kupl_solver_clover_even, kupl_solver_clover_odd,
            kupl_kappa, phase=phase))
    report.update({
        "torch": {"residuals": torch_residuals,
                  "levels": int(torch_mg.num_level)},
        "kupl": {"residuals": kupl_residuals},
        "solution_relative_difference": differences,
        "torch_operator_on_kupl_solution": torch_cross,
        "kupl_operator_on_torch_solution": kupl_cross,
        "max_solution_relative_difference": max(differences),
        "max_torch_residual": max(torch_residuals),
        "max_kupl_residual": max(kupl_residuals),
        "max_torch_cross_residual": max(torch_cross),
        "max_kupl_cross_residual": max(kupl_cross),
    })
    passed = (report["max_solution_relative_difference"] <= args.solution_rtol
              and report["max_torch_residual"] <= args.atol
              and report["max_kupl_residual"] <= args.atol
              and report["max_torch_cross_residual"] <= args.cross_atol
              and report["max_kupl_cross_residual"] <= args.cross_atol)
    report["status"] = "PASS" if passed else "FAIL"
    print(json.dumps(report, indent=1, default=str))
    print("MRHS_CROSS_CHECK", report["status"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
