#!/usr/bin/env python3
"""Minimal QCU Clover multigrid example with explicit legacy MG parameters."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from statistics import median

try:
    from ._common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_CSW, DEFAULT_MASS,
                          convergence_status, cuda_memory_snapshot,
                          estimated_clover_gflops, csw_matches, lime_metadata,
                          read_h5_metadata, resolve_csw, resolve_path, write_h5,
                          write_json)
    from .qcu_bistabcg import prepare_case, qcu_available, true_residual
except ImportError:
    from _common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_CSW, DEFAULT_MASS,
                         convergence_status, cuda_memory_snapshot,
                         estimated_clover_gflops, csw_matches, lime_metadata,
                         read_h5_metadata, resolve_csw, resolve_path, write_h5,
                         write_json)
    from qcu_bistabcg import prepare_case, qcu_available, true_residual

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def configure_mg(params, argv, define, lat, levels, dof_list, mg_grid,
                 atol, restart, coarse_max_iter, coarse_tol_factor):
    params[define._MG_NUM_LEVEL_] = int(levels)
    if levels >= 2:
        params[define._MG_LEVEL1_E_] = int(dof_list[1])
        params[define._MG_LEVEL1_X_] = int(lat[0] // mg_grid[0])
        params[define._MG_LEVEL1_Y_] = int(lat[1] // mg_grid[1])
        params[define._MG_LEVEL1_Z_] = int(lat[2] // mg_grid[2])
        params[define._MG_LEVEL1_T_] = int(lat[3] // (2 * mg_grid[3]))
        params[define._MG_LEVEL1_MAX_ITER_] = int(coarse_max_iter)
        params[define._MG_LEVEL1_DATA_TYPE_] = int(params[define._DATA_TYPE_])
        params[define._MG_LEVEL1_NUM_RESTART_] = int(restart)
        argv[define._MG_LEVEL1_ATOL_] = float(atol * coarse_tol_factor)
    if levels >= 3:
        params[define._MG_LEVEL2_E_] = int(dof_list[2])
        params[define._MG_LEVEL2_X_] = int(lat[0] // (mg_grid[0] ** 2))
        params[define._MG_LEVEL2_Y_] = int(lat[1] // (mg_grid[1] ** 2))
        params[define._MG_LEVEL2_Z_] = int(lat[2] // (mg_grid[2] ** 2))
        params[define._MG_LEVEL2_T_] = int(lat[3] // (4 * mg_grid[3]))
        params[define._MG_LEVEL2_MAX_ITER_] = int(coarse_max_iter)
        params[define._MG_LEVEL2_DATA_TYPE_] = int(params[define._DATA_TYPE_])
        params[define._MG_LEVEL2_NUM_RESTART_] = int(max(2, restart // 2))
        argv[define._MG_LEVEL2_ATOL_] = float(atol * coarse_tol_factor * 3.0)


def parse_native_mg_log(
        text: str) -> tuple[list[float], list[dict[str, float]], list[float],
                            int | None, dict[str, float]]:
    history: list[float] = []
    outer_iterations: list[dict[str, float]] = []
    vcycles: list[float] = []
    iterations = None
    profile: dict[str, float] = {}
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    for line in text.splitlines():
        match = re.search(r"CONVERGENCE_HISTORY:\s*\[([^\]]*)\]", line)
        if match:
            history = [float(value) for value in match.group(1).split(",") if value.strip()]
        match = re.search(r"\bB-\d+-[^:]+-Iteration\s+(\d+):\s*Residual\s*=\s*" + number, line)
        if match:
            outer_iterations.append({"iteration": int(match.group(1)),
                                     "residual_norm": float(match.group(2))})
        match = re.search(r"Residual\(norm2\):\(([^,]+),", line)
        if match:
            vcycles.append(float(match.group(1)))
        match = re.search(r"Total iterations:\s*(\d+)", line)
        if match:
            iterations = int(match.group(1))
        match = re.search(r"PROF_SECTIONS:\s*(.*)", line)
        if match:
            for token in match.group(1).split():
                if "=" in token:
                    key, value = token.split("=", 1)
                    try:
                        profile[key] = float(value.rstrip("ms"))
                    except ValueError:
                        continue
    return history, outer_iterations, vcycles, iterations, profile


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16),
                        help="LOCAL lattice extents when --grid splits the "
                             "work; the global volume is lat*grid")
    parser.add_argument(
        "--grid", nargs=4, type=int, default=None,
        help="MPI process grid.  With more than one rank each rank owns "
             "lat/grid sites, which is the way to fit a large volume: the "
             "single-rank stencil footprint is 8 x [12,12,...] and does not "
             "shrink with the coarse-space size")
    parser.add_argument("--mass", type=float, default=None,
                        help="QCU mass; defaults to LIME Mass or 0.05")
    parser.add_argument("--csw", type=float, default=None,
                        help="Clover coefficient; defaults to LIME metadata or "
                             f"{DEFAULT_CSW:g}")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 48, 48))
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=200)
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e4)
    parser.add_argument(
        "--dtype", choices=("c64", "c128"), default="c64",
        help="field precision.  The multigrid verdict depends on it: with c64 "
             "the coarse level sits at the fp32 floor (~1e-7) and a 1e-9 target "
             "stalls there, so c128 is the configuration to judge MG on")
    parser.add_argument("--stout-steps", type=int, default=0,
                        help="stout smearing steps applied to the gauge before "
                             "the clover term (0 = none)")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=1,
                        help="-1 makes the time direction antiperiodic")
    parser.add_argument(
        "--deflate", action="store_true",
        help="apply ONE deflating V-cycle as the initial guess and then run "
             "plain Krylov (no periodic corrections, so the search space is "
             "reset only once instead of every num_restart iterations)")
    parser.add_argument(
        "--outer", choices=("bicgstab", "cg", "fgmres", "ca-gcr"),
        default="bicgstab",
        help="outer Krylov solver.  Together with --levels this is the single "
             "biggest factor in whether MG reduces the iteration count.  "
             "Measured 8^3x16 c128 + stout + t-antiperiodic at 1e-9: fine-only "
             "107 / 326 / 82 for bicgstab / fgmres / ca-gcr, versus 83 / 36 / "
             "19 with MG.  So MG's own gain is 1.29x with bicgstab, 9.06x with "
             "fgmres and 4.32x with ca-gcr -- pick fgmres or ca-gcr when the "
             "goal is fewer iterations.  NOTE: 'cg' is rejected at runtime; the "
             "Schur complement is gamma5-Hermitian but indefinite, so CG "
             "diverges regardless of the preconditioner.")
    parser.add_argument("--nv-iters", type=int, default=2)
    parser.add_argument(
        "--nv-tol", type=float, default=1e-2,
        help="relative tolerance of each null-vector inverse iteration. "
             "Looser values under-resolve the low modes and the coarse "
             "correction then points the wrong way; this is the first knob to "
             "try when corrections get rejected")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--warmup", type=int, default=1,
                        help="untimed solves before sampling")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timed solves; report the median")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gauge", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default="performance_qcu_multigrid.json")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats >= 1")

    # Reject --outer cg up front instead of burning a full setup.  The native
    # kernel already refuses it (run_cg_mg logs and skips), but by then the
    # Gauge/Clover/hierarchy build has been paid for and the result is just a
    # FAIL.  Reason: the Clover Schur complement is gamma5-Hermitian but
    # INDEFINITE -- measured eig(g5 S) in [-1.243731, +1.244085] on 2x2x2x4 --
    # so CG's <p,Ap> changes sign and the recurrence diverges.
    if args.outer == "cg":
        parser.error(
            "--outer cg is not supported: the Clover Schur complement is "
            "gamma5-Hermitian but indefinite, so CG diverges (measured "
            "eig(g5 S) in [-1.2437, +1.2441]).  Use 'fgmres' or 'ca-gcr': on "
            "8^3x16 c128 + stout + t-antiperiodic at 1e-9 they reach 36 and 19 "
            "iterations with MG, against 326 and 82 without.")

    if not qcu_available():
        print(json.dumps({"status": "SKIP", "reason": "QCU extension/CUDA unavailable"}))
        return 0
    levels = int(args.levels)
    if levels < 1 or len(args.dof) < levels:
        parser.error("--dof must contain one value per requested level")
    gauge_csw = None
    gauge_metadata = {}
    reference_mass = None
    comparison_valid = True
    warnings = []
    if args.gauge is not None:
        gauge_path = resolve_path(args.gauge, resolve_path(None, args.gauge))
        if gauge_path.suffix == ".lime":
            meta = lime_metadata(gauge_path)
            gauge_metadata = meta
            gauge_csw = meta.get("csw")
            reference_mass = meta.get("reference_mass")
        elif gauge_path.suffix in (".h5", ".hdf5"):
            meta = read_h5_metadata(gauge_path)
            gauge_metadata = meta
            gauge_csw = meta.get("csw")
            reference_mass = meta.get("reference_mass", meta.get("mass"))
    if args.mass is not None:
        mass = float(args.mass)
        mass_source = "cli"
    elif reference_mass is not None:
        mass = float(reference_mass)
        mass_source = "gauge-metadata"
    else:
        mass = DEFAULT_MASS
        mass_source = "safe-default"
    if mass < 0.0 and args.gauge is None:
        comparison_valid = False
        warnings.append(
            "negative mass with the generated gauge is not a reference Chroma "
            "configuration; provide a matching LIME gauge instead")
    csw = resolve_csw(args.csw, gauge_metadata)
    if not csw_matches(csw, gauge_csw):
        comparison_valid = False
        warnings.append(
            f"requested csw={csw:g} differs from LIME metadata csw={gauge_csw:g}")

    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["QCU_LOG_DIR"] = str(log_dir)
    log_path = log_dir / "clover_multigrid.log"
    log_offset = log_path.stat().st_size if log_path.exists() else 0

    from mpi4py import MPI
    _comm = MPI.COMM_WORLD
    _rank, _size = _comm.Get_rank(), _comm.Get_size()
    _grid = tuple(args.grid) if args.grid is not None else None
    if _grid is not None and _grid[0] * _grid[1] * _grid[2] * _grid[3] != _size:
        parser.error(f"--grid {_grid} does not match MPI size {_size}")
    import torch as _torch
    cdt = _torch.complex64 if args.dtype == "c64" else _torch.complex128
    runtime, fields, operator, tools, kappa_value = prepare_case(
        tuple(args.lat), mass, csw, args.atol, args.max_iter, args.device,
        args.gauge, args.source, grid=_grid, dtype=cdt,
        stout_steps=args.stout_steps, stout_rho=args.stout_rho,
        stout_dir_ignore=args.stout_dir_ignore,
        boundary_phase=(1, 1, 1, args.t_boundary)
        if args.t_boundary == -1 else None)
    import torch
    from pyqcu.torch import dslash
    from pyqcu.cuda import define
    from pyqcu.cuda._multi_gpu import build_schur_levels

    g, src, out, ce, co, cei, coi = fields
    if args.gauge is None:
        cache_tag = "generated"
    else:
        gauge_cache_path = resolve_path(
            args.gauge, resolve_path(None, args.gauge))
        stat = gauge_cache_path.stat()
        cache_tag = (
            f"{gauge_cache_path}:{stat.st_size}:{stat.st_mtime_ns}")
    if args.deflate:
        runtime.params[define._MG_USE_DEFLATE_] = 1
    runtime.params[define._MG_USE_GCR_] = {
        "bicgstab": 0,
        "cg": define._MG_MODE_CG_,
        "fgmres": define._MG_MODE_GCR_,
        "ca-gcr": define._MG_MODE_CA_GCR_,
    }[args.outer]
    configure_mg(runtime.params, runtime.argv, define, tuple(args.lat), levels,
                 list(args.dof), list(args.mg_grid), args.atol,
                 args.restart, args.coarse_max_iter, args.coarse_tol_factor)
    if levels >= 2:
        u_full = tools.poooxyzt2oooxyzt(g)
        rdt = torch.float32 if cdt is torch.complex64 else torch.float64
        clover_full = dslash.make_clover(
            u_full, kappa=torch.tensor([kappa_value], dtype=rdt,
                                      device=u_full.device),
            u_0=torch.ones(1, dtype=rdt, device=u_full.device),
            csw=csw)
        # ``parity_only`` is required, not an optimisation: the cached Legacy
        # hierarchy consumes only the compact Schur blocks, and without it the
        # operator keeps eight full-lattice [12,12,Lx,Ly,Lz,Lt] stencils alive.
        # At 24^3x64 c128 that is 8 x 2.04 GiB ~ 16.3 GiB, which fills a 16 GiB
        # DCU before the multigrid setup even starts (job 74867202, OOM at
        # give_hopping_plus).  The release path in hopping.__init__ already
        # exists for this case; it was simply not requested here.
        # The coarse space MUST be built from the same operator the native
        # solve uses.  Without boundary_phase the hierarchy is periodic while
        # the solver is antiperiodic, and the coarse correction points at the
        # wrong operator entirely (measured: t_boundary=-1 gave n_vcycles=1 and
        # rc=1 while fine-only converged normally).
        _phase = ((1, 1, 1, args.t_boundary)
                  if args.t_boundary == -1 else None)
        fine = dslash.operator(U=u_full, clover_term=clover_full,
                              kappa=torch.tensor([kappa_value], dtype=rdt,
                                                 device=u_full.device),
                              u_0=torch.ones(1, dtype=rdt,
                                             device=u_full.device),
                              support_parity=True, parity_only=True,
                              boundary_phase=_phase,
                              verbose=False)
        schur = getattr(fine, "matvec_parity", fine.matvec)
        lonvs, hop_nn, hop_diag, sitting = build_schur_levels(
            fine, schur, levels, list(args.dof), list(args.mg_grid),
            list(args.lat), list(args.dof)[1], cdt, runtime.device,
            nv_iters=args.nv_iters, use_cache=not args.no_cache,
            nv_tol=args.nv_tol,
            cache_dir=DATA_DIR / "logs" / "nullvec_cache", verbose=False,
            mass=mass, csw=csw, cache_tag=cache_tag)
        for level in range(len(lonvs)):
            for slot, tensor in enumerate((lonvs[level], hop_nn[level],
                                           hop_diag[level], sitting[level])):
                runtime.set_ptrs[30 + 4 * level + slot] = tensor.contiguous().data_ptr()

    runtime.configure(plan=define._SET_PLAN1_)
    runtime.params[define._VERBOSE_] = 1
    memory = None
    samples = []
    for repeat in range(args.warmup + args.repeats):
        with runtime.operation("applyCloverMultigridQcu") as operation:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            operation(out, src, g, ce, co, cei, coi)
            end.record()
            torch.cuda.synchronize(runtime.device)
            wall = start.elapsed_time(end) / 1000.0
        if repeat >= args.warmup:
            samples.append(wall)
        memory = cuda_memory_snapshot(runtime.device)
    wall_seconds = median(samples)
    # The reference operator must carry the same boundary phase as the native
    # solve; otherwise the recomputed residual is measured against a periodic
    # operator and an antiperiodic solve looks broken (measured: 0.141).
    residual = true_residual(
        fields, operator, tools, kappa_value, csw,
        boundary_phase=((1, 1, 1, args.t_boundary)
                        if args.t_boundary == -1 else None))
    converged, status, residual_acceptance = convergence_status(
        residual, args.atol, comparison_valid=comparison_valid)
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            handle.seek(log_offset)
            log_text = handle.read()
    else:
        log_text = ""
    residual_history, outer_iteration_history, vcycle_history, native_iterations, profile = \
        parse_native_mg_log(log_text)
    iterations = native_iterations if native_iterations is not None else len(residual_history)
    if args.output:
        output = resolve_path(args.output, resolve_path(None, args.output))
        write_h5(output, tools.poooxyzt2oooxyzt(out).detach().cpu().numpy(),
                 metadata={"solver": "applyCloverMultigridQcu", "mass": mass,
                           "csw": csw,
                           "atol": args.atol, "levels": levels,
                           "dof": list(args.dof[:levels]),
                           "mg_grid": list(args.mg_grid)})
    report = {
        "backend": "qcu", "solver": "applyCloverMultigridQcu",
        "lattice": list(args.lat), "mass": mass, "mass_source": mass_source,
        "kappa": kappa_value, "csw": csw, "gauge_csw": gauge_csw,
        "reference_mass": reference_mass, "comparison_valid": comparison_valid,
        "warnings": warnings,
        "levels": levels, "dof": list(args.dof[:levels]),
        "mg_grid": list(args.mg_grid), "iterations": iterations,
        "wall_seconds": wall_seconds,
        "wall_samples": samples, "warmup": args.warmup,
        "seconds_per_iteration": wall_seconds / iterations if iterations > 0 else None,
        "final_true_residual": residual,
        "residual_history": residual_history,
        "outer_iteration_residual_history": outer_iteration_history,
        "vcycle_residual_history": vcycle_history,
        "profile_ms": profile,
        "residual_history_source": str(log_path),
        "gflops": estimated_clover_gflops(tuple(args.lat), iterations, wall_seconds),
        "gflops_estimate_note": "lower bound; coarse-grid applications are excluded",
        "memory": memory,
        "residual_acceptance": residual_acceptance,
        "converged": converged,
        "status": status,
    }
    report_path = resolve_path(args.report, DATA_DIR / args.report)
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
