#!/usr/bin/env python3
# [PASS-v20261220]
"""Multi-rank gate for the new root-mrhs parity/FGMRES and mixed paths.

Mode ``reference`` runs single-rank Torch on the global 4x4x4x8 lattice.
Mode ``mpi`` runs four MPI ranks on grid (2,2,1,1) and checks:

* Torch root ``pyqcu.mrhs`` with ``support_parity=True`` and
  ``outer="fgmres"`` (parity compact hierarchy + MR-smoothed V-cycle);
* KUPL and CUDA (if available) root ``pyqcu.mrhs`` with
  ``levels=1, mixed_precision=True`` on complex128 fields.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

LAT = (8, 8, 8, 8)
GRID = (2, 2, 1, 1)
MASS = 0.05
CSW = 1.160920226
TOL = 1e-6


def _torch():
    import torch
    return torch


def _inputs():
    import pyqcu.cann as torch
    from pyqcu import lattice

    dev = torch.device("cpu")
    gauge = torch.zeros((3, 3, 4, *LAT), dtype=torch.complex64, device=dev)
    lattice.generate_gauge_field(gauge, sigma=0.1, seed=7, verbose=False)
    rng = np.random.default_rng(20261220)
    raw = _torch()
    fermions = [
        raw.from_numpy(
            (rng.normal(size=(4, 3, *LAT))
             + 1j * rng.normal(size=(4, 3, *LAT))).astype(np.complex64)
        ).contiguous().to(dev)
        for _ in range(2)
    ]
    return gauge, fermions


def reference_mode(work_dir: Path) -> int:
    os.environ["PYQCU_PROCESS_GRID"] = "1,1,1,1"
    import pyqcu

    work_dir.mkdir(parents=True, exist_ok=True)
    gauge, fermions = _inputs()
    with h5py.File(work_dir / "inputs.h5", "w") as handle:
        handle.create_dataset("gauge", data=gauge.cpu().numpy())
        for index, value in enumerate(fermions):
            handle.create_dataset(f"fermion_{index}",
                                  data=value.cpu().numpy())
    parity_out = [None, None]
    parity_out[0] = _torch().zeros_like(fermions[0])
    parity_out[1] = _torch().zeros_like(fermions[1])
    facade = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=parity_out,
        local_fermion_in_list_in_SCxyzt=fermions,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=LAT, grid_size=(1, 1, 1, 1),
        mrhs_batch=1, backend="torch",
        mass=MASS, csw=CSW, atol=TOL, acceptance_atol=TOL,
        max_iter=500, levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2),
        min_size=2, support_parity=True, outer="fgmres",
        mu_pre=0, mu_post=20, t_boundary=-1, seed=11)
    facade.init(); facade.run(); parity_report = facade.last_report; facade.end()

    raw = _torch()
    gauge128 = gauge.to(raw.complex128)
    fermions128 = [v.to(raw.complex128) for v in fermions]
    mixed_out = [raw.zeros_like(v) for v in fermions128]
    facade = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=mixed_out,
        local_fermion_in_list_in_SCxyzt=fermions128,
        local_gauge_in_CCDxyzt=gauge128,
        whole_lat_size=LAT, grid_size=(1, 1, 1, 1),
        mrhs_batch=1, backend="torch",
        mass=MASS, csw=CSW, atol=TOL, acceptance_atol=TOL,
        max_iter=500, levels=1, dof=(12,), min_size=2,
        mixed_precision=True, t_boundary=-1, seed=7)
    facade.init(); facade.run(); mixed_report = facade.last_report; facade.end()

    with h5py.File(work_dir / "reference.h5", "w") as handle:
        for index, value in enumerate(parity_out):
            handle.create_dataset(f"parity_{index}", data=value.cpu().numpy())
        for index, value in enumerate(mixed_out):
            handle.create_dataset(f"mixed_{index}", data=value.cpu().numpy())
    print(json.dumps({
        "mode": "reference", "status": "PASS",
        "parity_sources": parity_report["sources"],
        "mixed_sources": mixed_report["sources"],
    }, indent=1), flush=True)
    return 0


def mpi_mode(work_dir: Path) -> int:
    from mpi4py import MPI
    import pyqcu
    raw = _torch()

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size != 4:
        raise SystemExit(f"this test requires 4 MPI ranks, got {size}")
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_rank = int(local_comm.Get_rank())
    finally:
        local_comm.Free()
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in GRID)
    cuda_ok = bool(raw.cuda.is_available())
    if cuda_ok:
        raw.cuda.set_device(local_rank)
        cuda_device = raw.device("cuda", local_rank)
    else:
        cuda_device = None
    cpu = raw.device("cpu")

    with h5py.File(work_dir / "inputs.h5", "r") as handle:
        gauge_np = np.asarray(handle["gauge"][...], dtype=np.complex64)
        fermions_np = [np.asarray(handle[f"fermion_{i}"][...],
                                  dtype=np.complex64) for i in range(2)]
    with h5py.File(work_dir / "reference.h5", "r") as handle:
        reference = {key: np.asarray(handle[key][...]) for key in handle.keys()}

    gauge_local_np = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
        gauge_np, whole_lat_size=LAT, grid_size=GRID, rank=rank, comm=comm)
    fermions_local_np = [
        pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
            value, whole_lat_size=LAT, grid_size=GRID, rank=rank, comm=comm)
        for value in fermions_np
    ]

    def gather(local_list):
        result = pyqcu.get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
            [value.detach().cpu().numpy() for value in local_list],
            whole_lat_size=LAT, grid_size=GRID, rank=rank, comm=comm, root=0)
        return result

    checks = {}
    gauge_cpu = raw.from_numpy(gauge_local_np).to(cpu).contiguous()
    fermions_cpu = [raw.from_numpy(v).to(cpu).contiguous()
                    for v in fermions_local_np]

    parity_out = [raw.zeros_like(v) for v in fermions_cpu]
    facade = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=parity_out,
        local_fermion_in_list_in_SCxyzt=fermions_cpu,
        local_gauge_in_CCDxyzt=gauge_cpu,
        whole_lat_size=LAT, grid_size=GRID,
        mrhs_batch=1, backend="torch",
        mass=MASS, csw=CSW, atol=TOL, acceptance_atol=TOL,
        max_iter=500, levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2),
        min_size=2, support_parity=True, outer="fgmres",
        mu_pre=0, mu_post=20, t_boundary=-1, seed=11)
    facade.init(); facade.run(); parity_report = facade.last_report; facade.end()
    gathered = gather(parity_out)
    if rank == 0:
        checks["torch_parity_fgmres"] = max(
            float(np.linalg.norm(gathered[i] - reference[f"parity_{i}"])
                  / np.linalg.norm(reference[f"parity_{i}"]))
            for i in range(2))
        checks["torch_parity_iterations"] = [
            row.get("iterations") for row in parity_report["sources"]]

    for backend in ("kupl", "cuda"):
        if backend == "cuda" and not cuda_ok:
            checks["cuda_mixed"] = {"status": "SKIP", "reason": "no CUDA device"}
            continue
        device = cpu if backend == "kupl" else cuda_device
        gauge_b = gauge_cpu.to(device=device).to(raw.complex128).contiguous()
        fermions_b = [v.to(device=device).to(raw.complex128).contiguous()
                      for v in fermions_cpu]
        mixed_out = [raw.zeros_like(v) for v in fermions_b]
        try:
            facade = pyqcu.mrhs().give(
                local_fermion_out_list_in_SCxyzt=mixed_out,
                local_fermion_in_list_in_SCxyzt=fermions_b,
                local_gauge_in_CCDxyzt=gauge_b,
                whole_lat_size=LAT, grid_size=GRID,
                mrhs_batch=1, backend=backend,
                mass=MASS, csw=CSW, atol=TOL, acceptance_atol=TOL,
                max_iter=500, levels=1, dof=(12,), min_size=2,
                mixed_precision=True, t_boundary=-1, seed=7)
            facade.init(); facade.run(); report = facade.last_report; facade.end()
            gathered = gather(mixed_out)
            if rank == 0:
                checks[f"{backend}_mixed"] = max(
                    float(np.linalg.norm(gathered[i] - reference[f"mixed_{i}"])
                          / np.linalg.norm(reference[f"mixed_{i}"]))
                    for i in range(2))
                checks[f"{backend}_mixed_sources"] = [
                    {"iterations": row.get("iterations"),
                     "stop_reason": row.get("stop_reason")}
                    for row in report["sources"]]
        except Exception as exc:  # noqa: BLE001
            if rank == 0:
                checks[f"{backend}_mixed"] = {
                    "status": "FAIL",
                    "reason": f"{type(exc).__name__}: {exc}"}

    if rank == 0:
        passed = (checks.get("torch_parity_fgmres", 1.0) < 1e-3)
        for backend in ("kupl", "cuda"):
            value = checks.get(f"{backend}_mixed", 1.0)
            if isinstance(value, dict):
                passed = passed and value.get("status") == "SKIP"
            else:
                passed = passed and value < 1e-3
        payload = {
            "mode": "mpi", "ranks": size, "grid": list(GRID),
            "checks": checks, "status": "PASS" if passed else "FAIL",
        }
        (work_dir / "new_features_result.json").write_text(
            json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2), flush=True)
        return 0 if passed else 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reference", "mpi"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return (reference_mode(args.work_dir) if args.mode == "reference"
            else mpi_mode(args.work_dir))


if __name__ == "__main__":
    raise SystemExit(main())
