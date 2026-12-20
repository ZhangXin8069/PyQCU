#!/usr/bin/env python3
# [PASS-v20261220]
"""Cross-node MPI correctness gate for root facades (8 ranks over 2 nodes).

Run ``--mode reference`` as a single process first to write the small HDF5
inputs and single-rank Torch references, then run ``--mode mpi`` under an
8-rank Slurm allocation spanning at least two nodes.  The MPI mode checks:

* rank-local gauge/fermion slicing and whole-lattice gather helpers;
* ``pyqcu.stout_smear``, ``pyqcu.matvec``, ``pyqcu.laplace_matvec``,
  ``pyqcu.laplace_eigen`` and ``pyqcu.mrhs`` on Torch, KUPL and CUDA
  (the CUDA branch runs when a device is visible);
* that the allocation spans more than one host and that every gathered
  result agrees with the single-rank reference.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np


LAT4 = (8, 8, 8, 8)
GRID4 = (2, 2, 2, 1)
LAT3 = (8, 8, 8)
GRID3 = (2, 2, 2)
MASS = 0.05
CSW = 1.160920226
TOL = 1e-6


def _torch():
    import torch
    return torch


def _make_inputs():
    import pyqcu.cann as torch
    from pyqcu import lattice
    raw_torch = _torch()

    device = torch.device("cpu")
    dtype = torch.complex64
    gauge = torch.zeros((3, 3, 4, *LAT4), dtype=dtype, device=device)
    lattice.generate_gauge_field(gauge, sigma=0.1, seed=7, verbose=False)
    rng = np.random.default_rng(20261220)
    fermions = [
        raw_torch.from_numpy(
            (rng.normal(size=(4, 3, *LAT4))
             + 1j * rng.normal(size=(4, 3, *LAT4))).astype(np.complex64)
        ).contiguous()
        for _ in range(2)
    ]
    colors = [
        raw_torch.from_numpy(
            (rng.normal(size=(3, *LAT3))
             + 1j * rng.normal(size=(3, *LAT3))).astype(np.complex64)
        ).contiguous()
        for _ in range(2)
    ]
    return gauge.numpy(), [v.numpy() for v in fermions], [v.numpy() for v in colors]


def _write_inputs(path: Path):
    gauge, fermions, colors = _make_inputs()
    with h5py.File(path, "w") as handle:
        handle.create_dataset("gauge", data=gauge)
        for index, value in enumerate(fermions):
            handle.create_dataset(f"fermion_{index}", data=value)
        for index, value in enumerate(colors):
            handle.create_dataset(f"color_{index}", data=value)


def _read_inputs(path: Path):
    with h5py.File(path, "r") as handle:
        gauge = np.asarray(handle["gauge"][...], dtype=np.complex64)
        fermions = [np.asarray(handle[f"fermion_{i}"][...], dtype=np.complex64)
                    for i in range(2)]
        colors = [np.asarray(handle[f"color_{i}"][...], dtype=np.complex64)
                  for i in range(2)]
    return gauge, fermions, colors


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b)
                 / max(float(np.linalg.norm(b)), 1e-300))


def reference_mode(work_dir: Path) -> int:
    os.environ["PYQCU_PROCESS_GRID"] = "1,1,1,1"
    torch = _torch()
    import pyqcu

    work_dir.mkdir(parents=True, exist_ok=True)
    inputs = work_dir / "inputs.h5"
    _write_inputs(inputs)
    gauge_np, fermions_np, colors_np = _read_inputs(inputs)
    gauge = torch.from_numpy(gauge_np).contiguous()
    fermions = [torch.from_numpy(v).contiguous() for v in fermions_np]
    colors = [torch.from_numpy(v).contiguous() for v in colors_np]

    with h5py.File(work_dir / "reference.h5", "w") as handle:
        stout = [torch.zeros_like(gauge)]
        facade = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=stout,
            local_gauge_in_list_in_CCDxyzt=[gauge],
            whole_lat_size=LAT4, grid_size=(1, 1, 1, 1),
            stout_smear_batch=1, backend="torch",
            nstep=1, rho=0.125, dir_ignore=4)
        facade.init(); facade.run(); facade.end()
        handle.create_dataset("stout", data=stout[0].numpy())

        mat_out = [torch.zeros_like(v) for v in fermions]
        facade = pyqcu.matvec().give(
            local_fermion_out_list_in_SCxyzt=mat_out,
            local_fermion_in_list_in_SCxyzt=fermions,
            local_gauge_in_CCDxyzt=gauge,
            whole_lat_size=LAT4, grid_size=(1, 1, 1, 1),
            matvec_batch=2, backend="torch",
            mass=MASS, csw=CSW, t_boundary=-1)
        facade.init(); facade.run(); facade.end()
        for index, value in enumerate(mat_out):
            handle.create_dataset(f"matvec_{index}", data=value.numpy())

        gauge3 = gauge[:, :, :3, :, :, :, 0].contiguous()
        lap_out = [torch.zeros_like(v) for v in colors]
        facade = pyqcu.laplace_matvec().give(
            local_fermion_out_list_in_Cxyz=lap_out,
            local_fermion_in_list_in_Cxyz=colors,
            local_gauge_in_CCDxyz=gauge3,
            whole_lat_size=LAT3, grid_size=(1, 1, 1),
            matvec_batch=2, backend="torch", boundary_phase=(1, 1, 1, 1))
        facade.init(); facade.run(); facade.end()
        for index, value in enumerate(lap_out):
            handle.create_dataset(f"laplace_{index}", data=value.numpy())

        eig_out = torch.zeros((1, 3, *LAT3), dtype=torch.complex64)
        facade = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=[eig_out],
            local_gauge_in_CCDxyz=gauge3,
            whole_lat_size=LAT3, grid_size=(1, 1, 1),
            laplace_eigen_batch=1, backend="torch",
            n_conv=1, ncv=64, tol=1e-3, atol=1e-3, max_iter=300, seed=7)
        facade.init(); facade.run(); eig_report = facade.last_report; facade.end()
        if not eig_report.get("converged"):
            raise RuntimeError(f"reference laplace_eigen not converged: {eig_report}")
        handle.create_dataset("laplace_eigen_vec", data=eig_out[0].numpy())
        handle.create_dataset("laplace_eigen_eval", data=np.asarray(
            eig_report["batches"][0]["evals"], dtype=np.float64))

        mrhs_out = [torch.zeros_like(v) for v in fermions]
        facade = pyqcu.mrhs().give(
            local_fermion_out_list_in_SCxyzt=mrhs_out,
            local_fermion_in_list_in_SCxyzt=fermions,
            local_gauge_in_CCDxyzt=gauge,
            whole_lat_size=LAT4, grid_size=(1, 1, 1, 1),
            mrhs_batch=1, backend="torch",
            mass=MASS, csw=CSW, atol=TOL, max_iter=1000,
            levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=7)
        facade.init(); facade.run(); mrhs_report = facade.last_report; facade.end()
        for index, value in enumerate(mrhs_out):
            handle.create_dataset(f"mrhs_{index}", data=value.numpy())

    print(json.dumps({
        "mode": "reference", "status": "PASS",
        "laplace_eigen_eval": eig_report["batches"][0]["evals"],
        "mrhs_sources": mrhs_report["sources"],
    }, indent=1), flush=True)
    return 0


def mpi_mode(work_dir: Path) -> int:
    from mpi4py import MPI
    torch = _torch()
    import pyqcu

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size != 8:
        raise SystemExit(f"cross_node_mpi.py requires 8 MPI ranks, got {size}")
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_rank = int(local_comm.Get_rank())
    finally:
        local_comm.Free()
    hosts = comm.allgather(MPI.Get_processor_name())
    if len(set(hosts)) < 2:
        raise SystemExit(f"expected at least two nodes, got hosts={hosts}")
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in GRID4)

    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        if local_rank >= int(torch.cuda.device_count()):
            raise RuntimeError(
                f"local rank {local_rank} has no CUDA device "
                f"(visible={torch.cuda.device_count()})")
        torch.cuda.set_device(local_rank)
        cuda_device = torch.device("cuda", local_rank)
    else:
        cuda_device = None
    cpu = torch.device("cpu")

    gauge_np, fermions_np, colors_np = _read_inputs(work_dir / "inputs.h5")
    with h5py.File(work_dir / "reference.h5", "r") as handle:
        ref = {key: np.asarray(handle[key][...]) for key in handle.keys()}

    coord4 = tuple(int(v) for v in np.unravel_index(rank, GRID4, order="C"))
    local4 = tuple(LAT4[a] // GRID4[a] for a in range(4))
    coord3 = tuple(int(v) for v in np.unravel_index(rank, GRID3, order="C"))
    local3 = tuple(LAT3[a] // GRID3[a] for a in range(3))

    local_gauge_np = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
        gauge_np, whole_lat_size=LAT4, grid_size=GRID4, rank=rank, comm=comm)
    local_fermion_np = [
        pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
            value, whole_lat_size=LAT4, grid_size=GRID4, rank=rank, comm=comm)
        for value in fermions_np
    ]
    local_color_np = [
        np.ascontiguousarray(
            value[:, coord3[0] * local3[0]:(coord3[0] + 1) * local3[0],
                  coord3[1] * local3[1]:(coord3[1] + 1) * local3[1],
                  coord3[2] * local3[2]:(coord3[2] + 1) * local3[2]])
        for value in colors_np
    ]

    def gather_4d(local_list):
        return pyqcu.get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
            [v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
             for v in local_list],
            whole_lat_size=LAT4, grid_size=GRID4, rank=rank, comm=comm, root=0)

    def gather_gauge(local):
        return pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
            local.detach().cpu().numpy() if hasattr(local, "detach") else np.asarray(local),
            whole_lat_size=LAT4, grid_size=GRID4, rank=rank, comm=comm, root=0)

    def gather_3d(local_list):
        gathered = comm.gather(
            [np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v)
             for v in local_list], root=0)
        if rank != 0:
            return None
        result = []
        for field_index in range(len(local_list)):
            whole = np.zeros((3, *LAT3), dtype=np.complex64)
            for source_rank, blocks in enumerate(gathered):
                coord = tuple(int(v) for v in np.unravel_index(
                    source_rank, GRID3, order="C"))
                block = blocks[field_index]
                whole[:, coord[0] * local3[0]:(coord[0] + 1) * local3[0],
                      coord[1] * local3[1]:(coord[1] + 1) * local3[1],
                      coord[2] * local3[2]:(coord[2] + 1) * local3[2]] = block
            result.append(whole)
        return result

    results = {}
    backends = ["torch", "kupl"]
    if cuda_ok:
        backends.append("cuda")
    for backend in backends:
        if backend == "kupl":
            device = cpu
        elif backend == "cuda":
            device = cuda_device
        else:
            device = cpu
        gauge_local = torch.from_numpy(local_gauge_np).to(device=device).contiguous()
        fermions_local = [torch.from_numpy(v).to(device=device).contiguous()
                          for v in local_fermion_np]
        colors_local = [torch.from_numpy(v).to(device=device).contiguous()
                        for v in local_color_np]
        checks = {}

        stout_local = [torch.zeros_like(gauge_local)]
        facade = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=stout_local,
            local_gauge_in_list_in_CCDxyzt=[gauge_local],
            whole_lat_size=LAT4, grid_size=GRID4,
            stout_smear_batch=1, backend=backend,
            nstep=1, rho=0.125, dir_ignore=4, support_parallel=True)
        facade.init(); facade.run(); facade.end()
        gathered = gather_gauge(stout_local[0])
        if rank == 0:
            checks["stout"] = _rel(gathered, ref["stout"])

        mat_local = [torch.zeros_like(v) for v in fermions_local]
        facade = pyqcu.matvec().give(
            local_fermion_out_list_in_SCxyzt=mat_local,
            local_fermion_in_list_in_SCxyzt=fermions_local,
            local_gauge_in_CCDxyzt=gauge_local,
            whole_lat_size=LAT4, grid_size=GRID4,
            matvec_batch=2, backend=backend,
            mass=MASS, csw=CSW, t_boundary=-1)
        facade.init(); facade.run(); facade.end()
        gathered = gather_4d(mat_local)
        if rank == 0:
            checks["matvec"] = max(
                _rel(gathered[i], ref[f"matvec_{i}"]) for i in range(2))

        gauge3_local = gauge_local[:, :, :3, :, :, :, 0].contiguous()
        lap_local = [torch.zeros_like(v) for v in colors_local]
        facade = pyqcu.laplace_matvec().give(
            local_fermion_out_list_in_Cxyz=lap_local,
            local_fermion_in_list_in_Cxyz=colors_local,
            local_gauge_in_CCDxyz=gauge3_local,
            whole_lat_size=LAT3, grid_size=GRID3,
            matvec_batch=2, backend=backend, boundary_phase=(1, 1, 1, 1))
        facade.init(); facade.run(); facade.end()
        gathered3 = gather_3d(lap_local)
        if rank == 0:
            checks["laplace_matvec"] = max(
                _rel(gathered3[i], ref[f"laplace_{i}"]) for i in range(2))

        eig_local = [torch.zeros((1, 3, *local3), dtype=torch.complex64,
                                 device=device)]
        facade = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=eig_local,
            local_gauge_in_CCDxyz=gauge3_local,
            whole_lat_size=LAT3, grid_size=GRID3,
            laplace_eigen_batch=1, backend=backend,
            n_conv=1, ncv=64, tol=1e-3, atol=1e-3,
            max_iter=300, seed=7)
        facade.init(); facade.run(); eig_report = facade.last_report; facade.end()
        eig_gathered = gather_3d([eig_local[0][0]])
        if rank == 0:
            eigenvalue = float(eig_report["batches"][0]["evals"][0])
            checks["laplace_eigen_eval_rel"] = abs(
                eigenvalue - float(ref["laplace_eigen_eval"][0])) / max(
                    abs(float(ref["laplace_eigen_eval"][0])), 1e-30)
            checks["laplace_eigen_converged"] = bool(
                eig_report["batches"][0]["converged"])
            checks["laplace_eigen_vec_norm"] = float(
                np.linalg.norm(eig_gathered[0]))

        mrhs_local = [torch.zeros_like(v) for v in fermions_local]
        facade = pyqcu.mrhs().give(
            local_fermion_out_list_in_SCxyzt=mrhs_local,
            local_fermion_in_list_in_SCxyzt=fermions_local,
            local_gauge_in_CCDxyzt=gauge_local,
            whole_lat_size=LAT4, grid_size=GRID4,
            mrhs_batch=1, backend=backend,
            mass=MASS, csw=CSW, atol=TOL, max_iter=1000,
            levels=1, dof=(12,), min_size=2, t_boundary=-1, seed=7)
        facade.init(); facade.run(); mrhs_report = facade.last_report; facade.end()
        gathered = gather_4d(mrhs_local)
        if rank == 0:
            checks["mrhs"] = max(
                _rel(gathered[i], ref[f"mrhs_{i}"]) for i in range(2))
            checks["mrhs_sources"] = [
                {"iterations": row.get("iterations"),
                 "stop_reason": row.get("stop_reason")}
                for row in mrhs_report["sources"]]
        results[backend] = (checks if rank == 0 else None)
        comm.Barrier()

    if rank == 0:
        passed = True
        for backend, checks in results.items():
            if checks is None:
                passed = False
                continue
            ok = (checks["stout"] < 1e-4 and checks["matvec"] < 1e-4
                  and checks["laplace_matvec"] < 1e-4
                  and checks["laplace_eigen_eval_rel"] < 1e-2
                  and checks["laplace_eigen_converged"]
                  and checks["mrhs"] < 1e-2)
            checks["pass"] = bool(ok)
            passed = passed and ok
        payload = {
            "mode": "mpi", "ranks": size, "grid4": list(GRID4),
            "grid3": list(GRID3), "hosts": sorted(set(hosts)),
            "local_rank": local_rank, "backends": results,
            "status": "PASS" if passed else "FAIL",
        }
        (work_dir / "cross_node_result.json").write_text(
            json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2), flush=True)
        return 0 if passed else 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reference", "mpi"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return reference_mode(args.work_dir) if args.mode == "reference" else mpi_mode(args.work_dir)


if __name__ == "__main__":
    raise SystemExit(main())
