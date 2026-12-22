#!/usr/bin/env python3
# [PASS-v20261222]
"""Multi-rank PyQCU run script: kupl-qcu x laplace-eigen x multigrid (stout-smear, complex128).

Actual L8 gate (default presets, gauss gauge):
    mpirun -np 4 python refer/runs/mpi4_kupl_laplace_eigen_multigrid.py

Production L24 lime-gauge invocation (comment only; not executed by this script):
    mpirun -np 4 python refer/runs/mpi4_kupl_laplace_eigen_multigrid.py \
        --lat 24 24 24 64 --grid 2 2 1 1 --gauge lime \
        --lime $HOME/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
        --mass -0.277 --csw 1.160920226 \
        --atol 5e-9 --acceptance-atol 1e-8 --max-iter 5000 \
        --stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 \
        --dof 12 20 --mg-grid 4 4 4 4 --mu-pre 0 --mu-post 20 --coarse-max-iter 8 --coarse-tol-factor 1e9

Hard convention: ``bistabcg`` always means the default mixed-precision
BiCGStab (complex128 outer residual gate with the c64 Krylov recurrence), so
the bistabcg scripts pass ``solver="bistabcg"`` and ``mixed_precision=True``
and verify the mixed-precision backend switch after ``init()``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import pyqcu
import pyqcu.cann as _cann

torch = _cann.torch

# ---------------------------------------------------------------------------
# Preset configuration (L8 gauss-gauge actual gate)
# ---------------------------------------------------------------------------
BACKEND = "kupl"
SOURCE_KIND = "laplace-eigen"
SOLVER_KIND = "multigrid"
LAT_SIZE = (8, 16, 16, 16)
GRID_SIZE = (2, 2, 1, 1)
GAUGE_MODE = "gauss"
GAUSS_SIGMA = 0.12
SEED = 42
DTYPE = "complex128"
MASS = 0.05
CSW = 1.160920226
BOUNDARY_PHASE = (1, 1, 1, -1)
STOUT_NSTEP = 1
STOUT_RHO = 0.125
STOUT_DIR_IGNORE = 4
EIGEN_STOUT_NSTEP = 10
EIGEN_STOUT_RHO = 0.12
EIGEN_T0 = 0
EIGEN_SPIN = 0
EIGEN_NCV = 300
EIGEN_TOL = 1e-6
EIGEN_MAX_ITER = 400
ATOL = 1e-8
ACCEPTANCE_ATOL = 1e-8
MAX_ITER = 500
# Legacy-MG settings for the L8 4-rank gate; the L24 comment above overrides
# them with the production values (dof 12 20, mg-grid 4 4 4 4, factor 1e9).
MG_DOF = (12, 12)
MG_GRID = (2, 2, 2, 2)
MG_OUTER = "fgmres"
MG_SMOOTHER = "mr"
MG_MU_PRE = 0
MG_MU_POST = 20
MG_RESTART = 5
MG_COARSE_MAX_ITER = 8
MG_COARSE_TOL_FACTOR = 1e5


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lat", nargs=4, type=int, default=list(LAT_SIZE))
    parser.add_argument("--grid", nargs=4, type=int, default=list(GRID_SIZE))
    parser.add_argument("--gauge", choices=("gauss", "lime"), default=GAUGE_MODE)
    parser.add_argument("--lime", default=None,
                        help="LIME/QIO gauge file; selects --gauge lime")
    parser.add_argument("--gauss-sigma", type=float, default=GAUSS_SIGMA)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mass", type=float, default=MASS)
    parser.add_argument("--csw", type=float, default=CSW)
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument("--acceptance-atol", type=float, default=ACCEPTANCE_ATOL)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--stout-nstep", type=int, default=STOUT_NSTEP)
    parser.add_argument("--stout-rho", type=float, default=STOUT_RHO)
    parser.add_argument("--stout-dir-ignore", type=int, default=STOUT_DIR_IGNORE)
    parser.add_argument("--eigen-stout-nstep", type=int, default=EIGEN_STOUT_NSTEP)
    parser.add_argument("--eigen-stout-rho", type=float, default=EIGEN_STOUT_RHO)
    parser.add_argument("--eigen-t0", type=int, default=EIGEN_T0)
    parser.add_argument("--eigen-spin", type=int, default=EIGEN_SPIN)
    parser.add_argument("--eigen-ncv", type=int, default=EIGEN_NCV)
    parser.add_argument("--eigen-tol", type=float, default=EIGEN_TOL)
    parser.add_argument("--eigen-max-iter", type=int, default=EIGEN_MAX_ITER)
    parser.add_argument("--dof", nargs="+", type=int, default=list(MG_DOF))
    parser.add_argument("--mg-grid", nargs=4, type=int, default=list(MG_GRID))
    parser.add_argument("--outer", default=MG_OUTER)
    parser.add_argument("--smoother", default=MG_SMOOTHER)
    parser.add_argument("--mu-pre", type=int, default=MG_MU_PRE)
    parser.add_argument("--mu-post", type=int, default=MG_MU_POST)
    parser.add_argument("--restart", type=int, default=MG_RESTART)
    parser.add_argument("--coarse-max-iter", type=int, default=MG_COARSE_MAX_ITER)
    parser.add_argument("--coarse-tol-factor", type=float, default=MG_COARSE_TOL_FACTOR)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    if args.lime is not None:
        args.gauge = "lime"
    if args.gauge == "lime" and not args.lime:
        parser.error("--gauge lime requires --lime PATH")
    if args.gauss_sigma < 0.0 or not math.isfinite(args.gauss_sigma):
        parser.error("--gauss-sigma must be finite and nonnegative")
    if args.stout_nstep < 0 or args.eigen_stout_nstep < 0:
        parser.error("stout steps must be nonnegative")
    return args


def _default_report_path(stem: str) -> Path:
    repo = Path(__file__).resolve().parents[2]
    job = os.environ.get("SLURM_JOB_ID", "local")
    return repo / "data" / "tmp" / "refer-runs" / f"{stem}_{job}.json"


def _write_report(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + f".partial.{os.getpid()}")
    partial.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if DTYPE != "complex128":
        raise SystemExit(f"hard convention: DTYPE must be complex128, got {DTYPE!r}")
    if SOLVER_KIND == "bistabcg" and BACKEND not in ("cuda", "kupl"):
        raise SystemExit(f"unsupported backend {BACKEND!r}")
    if SOLVER_KIND not in ("multigrid", "bistabcg"):
        raise SystemExit(f"unsupported solver {SOLVER_KIND!r}")
    if SOURCE_KIND not in ("point", "wall", "laplace-eigen"):
        raise SystemExit(f"unsupported source {SOURCE_KIND!r}")

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    lat_size = tuple(int(v) for v in args.lat)
    grid_size = tuple(int(v) for v in args.grid)
    if any(v <= 0 for v in lat_size) or any(v <= 0 for v in grid_size):
        raise SystemExit(f"invalid lattice {lat_size} or grid {grid_size}")
    if math.prod(grid_size) != size:
        raise SystemExit(
            f"grid_size {grid_size} requires {math.prod(grid_size)} MPI ranks, "
            f"got {size}")
    if size < 2:
        raise SystemExit(
            "this multi-rank script expects MPI ranks > 1; run with mpirun/srun "
            "and a grid matching the rank count")
    if any(lat_size[i] % grid_size[i] for i in range(4)):
        raise SystemExit(f"lat_size {lat_size} not divisible by grid {grid_size}")
    local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
    if any(v % 2 for v in local_shape):
        raise SystemExit(f"parity layouts require even local extents, got {local_shape}")
    if BACKEND == "cuda" and SOURCE_KIND == "laplace-eigen" and grid_size[3] != 1:
        raise SystemExit("laplace-eigen source requires grid_size[3] == 1")

    torch_dtype = torch.complex128
    if BACKEND == "cuda":
        local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
        try:
            local_rank = int(local_comm.Get_rank())
        finally:
            local_comm.Free()
        if not torch.cuda.is_available():
            raise SystemExit("CUDA backend requires a visible CUDA/DCU device")
        if local_rank >= int(torch.cuda.device_count()):
            raise SystemExit(
                f"MPI local rank {local_rank} exceeds visible CUDA devices "
                f"{torch.cuda.device_count()}")
        os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        local_rank = rank
        device = torch.device("cpu")
    device_str = str(device)
    started = perf_counter()

    # ------------------------------------------------------------------
    # Gauge: gauss_gauge (actual L8 gate) or LIME (commented L24 path)
    # ------------------------------------------------------------------
    if args.gauge == "gauss":
        # Offset the RNG stream by rank so rank-local generators do not
        # duplicate the same local block across ranks.
        gauge_seed = int(args.seed) + rank
        raw = [torch.zeros((3, 3, 4, *local_shape), dtype=torch_dtype,
                           device=device)]
        generator = pyqcu.gauss_gauge().give(
            local_gauge_out_list_in_CCDxyzt=raw,
            whole_lat_size=lat_size, grid_size=grid_size,
            gauss_gauge_batch=1, backend=BACKEND,
            seed=gauge_seed, sigma=float(args.gauss_sigma),
            dtype=DTYPE, device=device_str)
        generator.init()
        generator.run()
        gauge_report = dict(generator.last_report)
        generator.end()
        gauge_info = {
            "mode": "gauss",
            "generator": "pyqcu.gauss_gauge",
            "seed": gauge_seed,
            "sigma": float(args.gauss_sigma),
            "seconds": gauge_report.get("seconds"),
        }
    else:
        lime_path = str(Path(args.lime).expanduser())
        local_np = pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
            lime_path, whole_lat_size=lat_size, grid_size=grid_size,
            rank=rank, comm=comm)
        raw = [torch.as_tensor(local_np, device=device).to(torch_dtype).contiguous()]
        gauge_report = {}
        gauge_info = {
            "mode": "lime",
            "generator": "pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC",
            "lime": lime_path,
        }
    if not bool(torch.isfinite(raw[0].real).all().item()) or not bool(
            torch.isfinite(raw[0].imag).all().item()):
        raise SystemExit("generated/loaded raw gauge is not finite")

    # All gauges pass through pyqcu.stout_smear before being used as gauge.
    smeared = [torch.zeros_like(raw[0])]
    smear = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=smeared,
        local_gauge_in_list_in_CCDxyzt=raw,
        whole_lat_size=lat_size, grid_size=grid_size,
        stout_smear_batch=1, backend=BACKEND,
        nstep=int(args.stout_nstep), rho=float(args.stout_rho),
        dir_ignore=int(args.stout_dir_ignore),
        dtype=DTYPE, device=device_str)
    smear.init()
    smear.run()
    stout_report = dict(smear.last_report)
    smear.end()
    gauge = smeared[0]
    if not bool(torch.isfinite(gauge.real).all().item()) or not bool(
            torch.isfinite(gauge.imag).all().item()):
        raise SystemExit("smeared gauge is not finite")
    gauge_info["stout"] = {
        "nstep": int(args.stout_nstep),
        "rho": float(args.stout_rho),
        "dir_ignore": int(args.stout_dir_ignore),
        "seconds": stout_report.get("seconds"),
    }

    # ------------------------------------------------------------------
    # Source: point, wall or refer/sush-style laplace-eigen
    # ------------------------------------------------------------------
    source_info = {"kind": SOURCE_KIND}
    if SOURCE_KIND == "point":
        whole_source = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
            lat_size, (0, 0, 0, 0), spin=None, color=None, dtype=DTYPE)
        local_np = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
            whole_source, whole_lat_size=lat_size, grid_size=grid_size,
            rank=rank, comm=comm)
        source = torch.as_tensor(local_np, device=device).to(torch_dtype).contiguous()
        source_info.update({"site": [0, 0, 0, 0], "spin": "all", "color": "all"})
    elif SOURCE_KIND == "wall":
        whole_source = pyqcu.get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color(
            lat_size, 0, spin=None, color=None, dtype=DTYPE)
        local_np = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
            whole_source, whole_lat_size=lat_size, grid_size=grid_size,
            rank=rank, comm=comm)
        source = torch.as_tensor(local_np, device=device).to(torch_dtype).contiguous()
        source_info.update({"time": 0, "spin": "all", "color": "all"})
    else:
        if grid_size[3] != 1:
            raise SystemExit("laplace-eigen source requires grid_size[3] == 1")
        t0 = int(args.eigen_t0)
        spin = int(args.eigen_spin)
        if not 0 <= t0 < lat_size[3] or not 0 <= spin < 4:
            raise SystemExit(f"invalid eigen t0={t0} or spin={spin}")
        # Production refer/sush eigen gauge: raw gauge smeared 10x0.12.
        eigen_raw = [torch.zeros_like(raw[0])]
        eigen_smear = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=eigen_raw,
            local_gauge_in_list_in_CCDxyzt=raw,
            whole_lat_size=lat_size, grid_size=grid_size,
            stout_smear_batch=1, backend=BACKEND,
            nstep=int(args.eigen_stout_nstep),
            rho=float(args.eigen_stout_rho), dir_ignore=4,
            dtype=DTYPE, device=device_str)
        eigen_smear.init()
        eigen_smear.run()
        eigen_smear_report = dict(eigen_smear.last_report)
        eigen_smear.end()
        eigen_gauge = eigen_raw[0]
        if not bool(torch.isfinite(eigen_gauge.real).all().item()) or not bool(
                torch.isfinite(eigen_gauge.imag).all().item()):
            raise SystemExit("eigen gauge is not finite")
        gauge3 = pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
            eigen_gauge, t0)
        gauge3 = torch.as_tensor(gauge3, device=device).to(torch_dtype).contiguous()
        local3 = tuple(local_shape[:3])
        eigen_out = [torch.zeros((1, 3, *local3), dtype=torch_dtype,
                                 device=device)]
        eigen = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=eigen_out,
            local_gauge_in_CCDxyz=gauge3,
            whole_lat_size=lat_size[:3], grid_size=grid_size[:3],
            laplace_eigen_batch=1, backend=BACKEND,
            n_conv=1, ncv=int(args.eigen_ncv), tol=float(args.eigen_tol),
            atol=float(args.eigen_tol), spectrum="lowest",
            max_iter=int(args.eigen_max_iter), seed=int(args.seed),
            boundary_phase=(1, 1, 1, 1), dtype=DTYPE, device=device_str)
        eigen.init()
        eigen.run()
        eigen_report = dict(eigen.last_report)
        eigen.end()
        if eigen_report.get("converged") is not True:
            raise SystemExit(f"laplace_eigen did not converge: {eigen_report}")
        vec = eigen_out[0][0].to(torch_dtype)
        norm2 = float(comm.allreduce(float(torch.sum(torch.abs(vec) ** 2).item())))
        if not math.isfinite(norm2) or norm2 <= 0.0:
            raise SystemExit(f"invalid laplace eigenvector norm^2={norm2}")
        vec = (vec / math.sqrt(norm2)).contiguous()
        source = torch.zeros((4, 3, *local_shape), dtype=torch_dtype,
                             device=device)
        # grid_size[3] == 1, so local time index t0 is global time t0.
        source[spin, :, :, :, :, t0] = vec
        source_info.update({
            "kind": "laplace-eigen",
            "eigen_gauge_stout_nstep": int(args.eigen_stout_nstep),
            "eigen_gauge_stout_rho": float(args.eigen_stout_rho),
            "eigen_t0": t0,
            "eigen_spin": spin,
            "eigen_ncv": int(args.eigen_ncv),
            "eigen_tol": float(args.eigen_tol),
            "eigen_max_iter": int(args.eigen_max_iter),
            "eigen_converged": True,
            "eigen_value": float(eigen_report["results"][0]["evals"][0]),
            "eigen_true_residual": float(
                eigen_report["results"][0]["true_residuals"][0]),
            "eigen_seconds": eigen_report.get("seconds"),
            "eigen_stout_seconds": eigen_smear_report.get("seconds"),
        })

    # ------------------------------------------------------------------
    # Solve with pyqcu.mrhs
    # ------------------------------------------------------------------
    outputs = [torch.zeros_like(source)]
    solve_kwargs = dict(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=[source],
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat_size, grid_size=grid_size,
        mrhs_batch=1, backend=BACKEND,
        mass=float(args.mass), csw=float(args.csw),
        boundary_phase=BOUNDARY_PHASE,
        atol=float(args.atol), acceptance_atol=float(args.acceptance_atol),
        max_iter=int(args.max_iter), seed=int(args.seed),
        dtype=DTYPE, device=device_str)
    if SOLVER_KIND == "multigrid":
        solve_kwargs.update(
            solver="multigrid", levels=2, dof=tuple(int(v) for v in args.dof),
            mg_grid=tuple(int(v) for v in args.mg_grid),
            outer=str(args.outer), smoother=str(args.smoother),
            mu_pre=int(args.mu_pre), mu_post=int(args.mu_post),
            restart=int(args.restart),
            coarse_max_iter=int(args.coarse_max_iter),
            coarse_tol_factor=float(args.coarse_tol_factor))
    else:
        # Hard convention: bistabcg == default mixed-precision BiCGStab.
        solve_kwargs.update(
            solver="bistabcg", levels=1, mixed_precision=True)

    solve_started = perf_counter()
    problem = pyqcu.mrhs().give(**solve_kwargs)
    problem.init()
    if SOLVER_KIND == "bistabcg":
        mixed_env = ("KUPL_CLOVER_MIXED" if BACKEND == "kupl"
                     else "PYQCU_CLOVER_BISTABCG_MIXED")
        if os.environ.get(mixed_env) != "1":
            raise SystemExit(
                f"bistabcg must run the default mixed-precision path; "
                f"{mixed_env}={os.environ.get(mixed_env)!r}")
    problem.run()
    solver_report = dict(problem.last_report)
    problem.end()
    solve_seconds = perf_counter() - solve_started
    row = solver_report["sources"][0]

    # Independent full-operator residual with pyqcu.matvec.
    image = [torch.zeros_like(source)]
    operator = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=image,
        local_fermion_in_list_in_SCxyzt=outputs,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat_size, grid_size=grid_size,
        matvec_batch=1, backend=BACKEND,
        mass=float(args.mass), csw=float(args.csw),
        boundary_phase=BOUNDARY_PHASE,
        dtype=DTYPE, device=device_str)
    operator.init()
    operator.run()
    operator.end()
    finite = (bool(torch.isfinite(outputs[0].real).all().item())
              and bool(torch.isfinite(outputs[0].imag).all().item()))
    numerator = comm.allreduce(
        float(torch.sum(torch.abs(image[0] - source) ** 2).item()))
    denominator = comm.allreduce(
        float(torch.sum(torch.abs(source) ** 2).item()))
    independent = math.sqrt(numerator / max(denominator, 1e-300))

    local_ok = bool(finite and independent <= float(args.acceptance_atol))
    if rank == 0:
        rank_ok = bool(
            row.get("converged") is True
            and row.get("relative_residual") is not None
            and float(row["relative_residual"]) <= float(args.acceptance_atol))
        if SOLVER_KIND == "multigrid":
            rank_ok = rank_ok and row.get("preconditioner_gate_events") == 0
        if not rank_ok:
            print("rank0 solver row failed gate:", json.dumps(row, default=str),
                  flush=True)
        ok = bool(rank_ok and local_ok)
    else:
        ok = None
    ok = bool(comm.bcast(ok, root=0))
    if not ok:
        raise SystemExit(
            f"reference run failed: backend={BACKEND} source={SOURCE_KIND} "
            f"solver={SOLVER_KIND} independent={independent:.6e} "
            f"acceptance={args.acceptance_atol:.3e}")
    if rank == 0:
        report_path = (Path(args.report).expanduser() if args.report
                       else _default_report_path(Path(__file__).stem))
        summary = {
            "status": "PASS",
            "script": Path(__file__).name,
            "backend": BACKEND,
            "source": SOURCE_KIND,
            "solver": SOLVER_KIND,
            "mixed_precision": SOLVER_KIND == "bistabcg",
            "dtype": DTYPE,
            "ranks": size,
            "lat_size": list(lat_size),
            "grid_size": list(grid_size),
            "local_shape": list(local_shape),
            "mass": float(args.mass),
            "csw": float(args.csw),
            "boundary_phase": list(BOUNDARY_PHASE),
            "atol": float(args.atol),
            "acceptance_atol": float(args.acceptance_atol),
            "max_iter": int(args.max_iter),
            "gauge": gauge_info,
            "source_provenance": source_info,
            "solver_report": solver_report,
            "solver_row": row,
            "independent_relative_residual": independent,
            "solve_seconds": solve_seconds,
            "total_seconds": perf_counter() - started,
            "host": os.environ.get("HOSTNAME", ""),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
        _write_report(report_path, summary)
        print("REFER_RUN_RESULT " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
