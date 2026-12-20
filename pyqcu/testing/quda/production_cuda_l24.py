#!/usr/bin/env python3
# [PASS-v20261220]
"""Production-scale CUDA facade measurement on the real L24x64 LIME gauge.

Run on four MPI ranks (one DCU each) with grid ``2 2 1 1``::

    srun --mpi=pmix --ntasks=4 python -u -B \
        pyqcu/testing/quda/production_cuda_l24.py \
        --lime /path/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime \
        --out-dir data/tmp/l24-cuda-prod

Each rank loads only its rank-local LIME slab with the shipped production
helper, then exercises the new CUDA top-level facades on the real gauge:
``pyqcu.stout_smear(nstep=1, rho=0.125, dir_ignore=4)``,
``pyqcu.matvec`` on a two-field batch, ``pyqcu.laplace_matvec`` on the spatial
time slice with a Torch same-configuration cross-check, and
``pyqcu.laplace_eigen`` (configurable n_conv/ncv/tol).  Timings are warmup +
repeat medians with raw samples; the root rank writes ``production.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lime", required=True)
    p.add_argument("--lat", nargs=4, type=int, default=(24, 24, 24, 64))
    p.add_argument("--grid", nargs=4, type=int, default=(2, 2, 1, 1))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stout-steps", type=int, default=1)
    p.add_argument("--stout-rho", type=float, default=0.125)
    p.add_argument("--stout-dir-ignore", type=int, default=4)
    p.add_argument("--mass", type=float, default=-0.277)
    p.add_argument("--csw", type=float, default=1.160920226)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--eig-nconv", type=int, default=1)
    p.add_argument("--eig-ncv", type=int, default=64)
    p.add_argument("--eig-tol", type=float, default=1e-4)
    p.add_argument("--eig-atol", type=float, default=1e-4)
    p.add_argument("--eig-max-iter", type=int, default=64)
    p.add_argument("--skip-eigen", action="store_true")
    return p.parse_args(argv)


def _measure(fn, *, warmup: int, repeat: int, sync) -> dict:
    for _ in range(max(0, warmup)):
        fn()
    sync()
    samples = []
    for _ in range(max(1, repeat)):
        sync()
        started = time.perf_counter()
        fn()
        sync()
        samples.append(float(time.perf_counter() - started))
    return {
        "warmup": int(max(0, warmup)),
        "repeat": int(max(1, repeat)),
        "samples": samples,
        "median_seconds": float(statistics.median(samples)),
        "min_seconds": float(min(samples)),
        "max_seconds": float(max(samples)),
    }


def main(argv=None) -> int:
    args = _parse_args(argv)
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_rank = int(local_comm.Get_rank())
    finally:
        local_comm.Free()
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in args.grid)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this job")
    if local_rank >= int(torch.cuda.device_count()):
        raise SystemExit(
            f"local rank {local_rank} has only "
            f"{torch.cuda.device_count()} visible devices")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    import pyqcu

    lat = tuple(int(v) for v in args.lat)
    grid = tuple(int(v) for v in args.grid)
    if math.prod(grid) != size:
        raise SystemExit(f"grid {grid} needs {math.prod(grid)} ranks, got {size}")
    lime_path = Path(args.lime).expanduser().resolve()
    metadata = pyqcu.get_lime_metadata_in_xyzt_from_lime_file(lime_path)
    if tuple(int(v) for v in metadata["lattice_xyzt"]) != lat:
        raise SystemExit(
            f"LIME lattice {metadata['lattice_xyzt']} != --lat {lat}")
    lime_sha = pyqcu.get_sha256_from_file(lime_path)
    dtype = torch.complex128
    local_shape = tuple(lat[a] // grid[a] for a in range(4))
    if rank == 0:
        print(
            f"PYQCU::CUDA_L24_PROD: init host={socket.gethostname()} "
            f"ranks={size} lat={lat} grid={grid} local={local_shape} "
            f"device={device} device_name={torch.cuda.get_device_name(local_rank)} "
            f"lime_sha256={lime_sha}",
            flush=True)

    gauge_np = pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
        lime_path, whole_lat_size=lat, grid_size=grid, rank=rank)
    gauge = torch.from_numpy(np.ascontiguousarray(gauge_np)).to(
        device=device, dtype=dtype).contiguous()
    del gauge_np
    payload: dict = {
        "host": socket.gethostname(),
        "ranks": size,
        "grid": list(grid),
        "lat": list(lat),
        "local_shape": list(local_shape),
        "dtype": "complex128",
        "mass": float(args.mass),
        "csw": float(args.csw),
        "t_boundary": -1,
        "lime": str(lime_path),
        "lime_sha256": lime_sha,
        "lime_metadata": {k: v for k, v in metadata.items() if k != "file"},
        "device_name": torch.cuda.get_device_name(local_rank),
        "torch_version": str(torch.__version__),
        "torch_hip": getattr(torch.version, "hip", None),
        "warmup": int(args.warmup),
        "repeat": int(args.repeat),
    }
    sync = lambda: torch.cuda.synchronize(device)

    # ---- stout_smear (CUDA) ---------------------------------------------
    t0 = time.perf_counter()
    stout_out = torch.zeros_like(gauge)
    sm = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[stout_out],
        local_gauge_in_list_in_CCDxyzt=[gauge],
        whole_lat_size=lat, grid_size=grid, stout_smear_batch=1,
        backend="cuda", nstep=int(args.stout_steps),
        rho=float(args.stout_rho), dir_ignore=int(args.stout_dir_ignore),
        staple_convention="quda", support_parallel=True)
    sm.init()
    init_seconds = time.perf_counter() - t0
    timing = _measure(sm.run, warmup=args.warmup, repeat=args.repeat, sync=sync)
    report = sm.last_report
    sm.end()
    finite = bool(torch.isfinite(stout_out.real).all().item()
                  and torch.isfinite(stout_out.imag).all().item())
    norm = float(torch.linalg.vector_norm(stout_out).item())
    payload["stout_smear"] = {
        "backend": "cuda",
        "nstep": int(args.stout_steps),
        "rho": float(args.stout_rho),
        "dir_ignore": int(args.stout_dir_ignore),
        "staple_convention": "quda",
        "init_seconds": float(init_seconds),
        "timing": timing,
        "finite": finite,
        "local_norm": norm,
        "report_seconds": report.get("seconds"),
    }
    gauge = stout_out
    del stout_out

    # ---- matvec (CUDA) --------------------------------------------------
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed) + rank)
    fields_in = []
    for _ in range(2):
        real = torch.randn((4, 3, *local_shape), generator=generator,
                           dtype=torch.float64)
        imag = torch.randn((4, 3, *local_shape), generator=generator,
                           dtype=torch.float64)
        value = torch.complex(real, imag).to(
            device=device, dtype=dtype).contiguous()
        fields_in.append(value)
    fields_out = [torch.zeros_like(v) for v in fields_in]
    t0 = time.perf_counter()
    mv = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=fields_out,
        local_fermion_in_list_in_SCxyzt=fields_in,
        local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat, grid_size=grid,
        matvec_batch=2, backend="cuda", mass=float(args.mass),
        csw=float(args.csw), t_boundary=-1)
    mv.init()
    init_seconds = time.perf_counter() - t0
    timing = _measure(mv.run, warmup=args.warmup, repeat=args.repeat, sync=sync)
    report = mv.last_report
    mv.end()
    finite = all(bool(torch.isfinite(v.real).all().item()
                      and torch.isfinite(v.imag).all().item())
                 for v in fields_out)
    norms = [float(torch.linalg.vector_norm(v).item()) for v in fields_out]
    payload["matvec"] = {
        "backend": "cuda",
        "matvec_batch": 2,
        "init_seconds": float(init_seconds),
        "timing": timing,
        "finite": finite,
        "local_norms": norms,
        "report_seconds": report.get("seconds"),
        "report_mode": report.get("mode"),
    }

    # ---- laplace_matvec (CUDA vs Torch same grid) ------------------------
    gauge3 = gauge[:, :, :3, :, :, :, 0].contiguous()
    grid3 = tuple(grid[:3])
    lat3 = tuple(lat[:3])
    local3 = tuple(lat3[a] // grid3[a] for a in range(3))
    color_in = []
    for _ in range(2):
        real = torch.randn((3, *local3), generator=generator,
                           dtype=torch.float64)
        imag = torch.randn((3, *local3), generator=generator,
                           dtype=torch.float64)
        color_in.append(
            torch.complex(real, imag).to(
                device=device, dtype=dtype).contiguous())
    color_out = [torch.zeros_like(v) for v in color_in]
    t0 = time.perf_counter()
    lm = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=color_out,
        local_fermion_in_list_in_Cxyz=color_in,
        local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
        grid_size=grid3, matvec_batch=2, backend="cuda",
        boundary_phase=(1, 1, 1, 1))
    lm.init()
    init_seconds = time.perf_counter() - t0
    timing = _measure(lm.run, warmup=args.warmup, repeat=args.repeat, sync=sync)
    report = lm.last_report
    lm.end()
    finite = all(bool(torch.isfinite(v.real).all().item()
                      and torch.isfinite(v.imag).all().item())
                 for v in color_out)
    cuda_values = [v.detach().clone() for v in color_out]
    torch_out = [torch.zeros_like(v) for v in color_in]
    torch_ref = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=torch_out,
        local_fermion_in_list_in_Cxyz=color_in,
        local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
        grid_size=grid3, matvec_batch=2, backend="torch",
        boundary_phase=(1, 1, 1, 1))
    torch_ref.init(); torch_ref.run(); torch_ref.end()
    diff2 = sum(float(torch.sum(torch.abs(a - b) ** 2).item())
                for a, b in zip(cuda_values, torch_out))
    base2 = sum(float(torch.sum(torch.abs(b) ** 2).item())
                for b in torch_out)
    local_rel = math.sqrt(diff2) / max(math.sqrt(base2), 1e-300)
    rel_error = float(comm.allreduce(local_rel, op=MPI.MAX))
    payload["laplace_matvec"] = {
        "backend": "cuda",
        "matvec_batch": 2,
        "grid3": list(grid3),
        "lat3": list(lat3),
        "init_seconds": float(init_seconds),
        "timing": timing,
        "finite": finite,
        "torch_relative_error": rel_error,
        "report_seconds": report.get("seconds"),
    }

    # ---- laplace_eigen (CUDA, production spatial slice) ------------------
    if not args.skip_eigen:
        eig_out = torch.zeros((int(args.eig_nconv), 3, *local3),
                              dtype=dtype, device=device)
        t0 = time.perf_counter()
        le = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=[eig_out],
            local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
            grid_size=grid3, laplace_eigen_batch=1, backend="cuda",
            n_conv=int(args.eig_nconv), ncv=int(args.eig_ncv),
            tol=float(args.eig_tol), atol=float(args.eig_atol),
            spectrum="lowest", max_iter=int(args.eig_max_iter),
            seed=int(args.seed))
        le.init()
        init_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        le.run()
        sync()
        run_seconds = time.perf_counter() - t0
        eig_report = le.last_report
        le.end()
        result = eig_report["results"][0]
        payload["laplace_eigen"] = {
            "backend": "cuda",
            "n_conv": int(args.eig_nconv),
            "ncv": int(args.eig_ncv),
            "tol": float(args.eig_tol),
            "atol": float(args.eig_atol),
            "max_iter": int(args.eig_max_iter),
            "init_seconds": float(init_seconds),
            "run_seconds": float(run_seconds),
            "evals": list(result.get("evals", [])),
            "true_residuals": list(result.get("true_residuals", [])),
            "converged": bool(result.get("converged", False)),
            "iterations": int(result.get("iterations", 0)),
            "lanczos_steps": int(result.get("lanczos_steps", 0)),
            "orthonormality_error": float(
                result.get("orthonormality_error", 0.0)),
        }

    passed = (
        bool(payload["stout_smear"]["finite"])
        and bool(payload["matvec"]["finite"])
        and bool(payload["laplace_matvec"]["finite"])
        and payload["laplace_matvec"]["torch_relative_error"] <= 1e-10
    )
    if not args.skip_eigen:
        passed = passed and bool(payload["laplace_eigen"]["converged"])
    payload["status"] = "PASS" if passed else "FAIL"
    payload["eigen_converged"] = (
        None if args.skip_eigen
        else bool(payload["laplace_eigen"]["converged"]))
    comm.Barrier()
    if rank == 0:
        out_dir = Path(args.out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "production.json"
        path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2), flush=True)
        print(f"PYQCU::CUDA_L24_PROD: wrote {path}", flush=True)
    ok = comm.bcast(payload["status"] == "PASS", root=0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
