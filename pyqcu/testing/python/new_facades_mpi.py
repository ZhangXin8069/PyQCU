#!/usr/bin/env python3
# [PASS-v20261220]
"""Multi-rank correctness gate for the new PyQCU production facades.

Run twice from one Slurm allocation::

    python pyqcu/testing/python/new_facades_mpi.py --mode reference --work-dir DIR
    srun --mpi=pmix --ntasks=4 python pyqcu/testing/python/new_facades_mpi.py \
         --mode mpi --work-dir DIR

``reference`` is a single-rank Torch run over the whole 4x4x4x8 lattice (and
4x4x4 for the 3-D operators) and writes ``reference.h5``.  ``mpi`` runs four
MPI ranks on grid ``(2,2,1,1)`` for the 4-D facades and ``(2,2,1)`` for the
3-D facades, compares gathered distributed results with the reference, and
cross-checks torch / KUPL / CUDA (when available).  Every check must PASS on
all ranks; the root writes ``mpi_result.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import h5py
import numpy as np


LAT4 = (4, 4, 4, 8)
GRID4 = (2, 2, 1, 1)
LAT3 = (4, 4, 4)
GRID3 = (2, 2, 1)
MASS = 0.05
CSW = 1.160920226
TOL = 1e-8


def _torch():
    import torch
    return torch


def _make_inputs():
    rng = np.random.default_rng(20261220)
    raw = (rng.normal(size=(3, 3, 4, *LAT4))
           + 1j * rng.normal(size=(3, 3, 4, *LAT4)))
    moved = np.transpose(raw, (3, 4, 5, 6, 2, 0, 1)).reshape(-1, 3, 3)
    q, r = np.linalg.qr(moved)
    diag = np.diagonal(r, axis1=-2, axis2=-1)
    q = q * (diag / np.maximum(np.abs(diag), 1e-300))[:, None, :]
    det = np.linalg.det(q)
    q = q * (np.conj(det) ** (1.0 / 3.0))[:, None, None]
    q = q.reshape((*LAT4, 4, 3, 3))
    gauge = np.ascontiguousarray(
        np.transpose(q, (5, 6, 4, 0, 1, 2, 3))).astype(np.complex128)
    fermions = [
        np.ascontiguousarray(
            (rng.normal(size=(4, 3, *LAT4))
             + 1j * rng.normal(size=(4, 3, *LAT4))).astype(np.complex128))
        for _ in range(2)
    ]
    colors = [
        np.ascontiguousarray(
            (rng.normal(size=(3, *LAT3))
             + 1j * rng.normal(size=(3, *LAT3))).astype(np.complex128))
        for _ in range(2)
    ]
    return gauge, fermions, colors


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
        gauge = np.asarray(handle["gauge"][...], dtype=np.complex128)
        fermions = [np.asarray(handle[f"fermion_{i}"][...], dtype=np.complex128)
                    for i in range(2)]
        colors = [np.asarray(handle[f"color_{i}"][...], dtype=np.complex128)
                  for i in range(2)]
    return gauge, fermions, colors


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(b)), 1e-300)
    return float(np.linalg.norm(a - b) / denominator)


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
        # stout
        stout_out = torch.zeros_like(gauge)
        m = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=[stout_out],
            local_gauge_in_list_in_CCDxyzt=[gauge],
            whole_lat_size=LAT4, grid_size=(1, 1, 1, 1),
            backend="torch", nstep=1, rho=0.125, dir_ignore=4)
        m.init(); m.run(); m.end()
        handle.create_dataset("stout", data=stout_out.numpy())
        # matvec
        mat_out = [torch.zeros_like(v) for v in fermions]
        m = pyqcu.matvec().give(
            local_fermion_out_list_in_SCxyzt=mat_out,
            local_fermion_in_list_in_SCxyzt=fermions,
            local_gauge_in_CCDxyzt=gauge, whole_lat_size=LAT4,
            grid_size=(1, 1, 1, 1), matvec_batch=2, backend="torch",
            mass=MASS, csw=CSW, t_boundary=-1)
        m.init(); m.run(); m.end()
        for index, value in enumerate(mat_out):
            handle.create_dataset(f"matvec_{index}", data=value.numpy())
        # laplace_matvec
        gauge3 = gauge[:, :, :3, :, :, :, 0].contiguous()
        lap_out = [torch.zeros_like(v) for v in colors]
        m = pyqcu.laplace_matvec().give(
            local_fermion_out_list_in_Cxyz=lap_out,
            local_fermion_in_list_in_Cxyz=colors,
            local_gauge_in_CCDxyz=gauge3, whole_lat_size=LAT3,
            grid_size=(1, 1, 1), matvec_batch=2, backend="torch",
            boundary_phase=(1, 1, 1, 1))
        m.init(); m.run(); m.end()
        for index, value in enumerate(lap_out):
            handle.create_dataset(f"laplace_{index}", data=value.numpy())
        # laplace_eigen
        eig_out = torch.zeros((1, 3, *LAT3), dtype=torch.complex128)
        m = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=[eig_out],
            local_gauge_in_CCDxyz=gauge3, whole_lat_size=LAT3,
            grid_size=(1, 1, 1), laplace_eigen_batch=1, backend="torch",
            n_conv=1, ncv=96, tol=TOL, atol=TOL, spectrum="lowest",
            max_iter=300, seed=7)
        m.init(); m.run(); eig_report = m.last_report; m.end()
        if not eig_report["converged"]:
            raise RuntimeError(f"reference laplace_eigen failed: {eig_report}")
        handle.create_dataset("laplace_eigen_vec", data=eig_out[0].numpy())
        handle.create_dataset("laplace_eigen_evals", data=np.asarray(
            eig_report["results"][0]["evals"], dtype=np.float64))
        # mrhs
        mrhs_out = [torch.zeros_like(v) for v in fermions]
        m = pyqcu.mrhs().give(
            local_fermion_out_list_in_SCxyzt=mrhs_out,
            local_fermion_in_list_in_SCxyzt=fermions,
            local_gauge_in_CCDxyzt=gauge, whole_lat_size=LAT4,
            grid_size=(1, 1, 1, 1), mrhs_batch=2, backend="torch",
            mass=MASS, csw=CSW, atol=1e-7, acceptance_atol=1e-7,
            max_iter=1000, levels=1, dof=(12,), mg_grid=(2, 2, 2, 2),
            min_size=2, t_boundary=-1, seed=42)
        m.init(); m.run(); mrhs_report = m.last_report; m.end()
        for index, value in enumerate(mrhs_out):
            handle.create_dataset(f"mrhs_{index}", data=value.numpy())
    print(json.dumps({
        "mode": "reference", "status": "PASS",
        "laplace_eigen": eig_report["results"][0]["evals"],
        "laplace_eigen_converged": eig_report["converged"],
        "mrhs_sources": mrhs_report["sources"],
    }, indent=1), flush=True)
    return 0


def mpi_mode(work_dir: Path) -> int:
    from mpi4py import MPI
    torch = _torch()
    import pyqcu
    from pyqcu import tools

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size != 4:
        raise SystemExit(f"this test requires exactly 4 MPI ranks, got {size}")
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_rank = int(local_comm.Get_rank())
    finally:
        local_comm.Free()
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
    starts4 = tuple(coord4[a] * local4[a] for a in range(4))
    starts3 = tuple(coord3[a] * local3[a] for a in range(3))

    local_gauge_np = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
        gauge_np, whole_lat_size=LAT4, grid_size=GRID4, rank=rank)
    local_fermions_np = [
        pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
            value, whole_lat_size=LAT4, grid_size=GRID4, rank=rank)
        for value in fermions_np
    ]
    local_colors_np = [
        value[..., starts3[0]:starts3[0] + local3[0],
              starts3[1]:starts3[1] + local3[1],
              starts3[2]:starts3[2] + local3[2]].copy()
        for value in colors_np
    ]

    def gather_gauge(local: np.ndarray) -> np.ndarray | None:
        result = pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
            local, whole_lat_size=LAT4, grid_size=GRID4)
        if rank != 0:
            return None
        if hasattr(result, "detach"):
            return result.detach().cpu().numpy()
        return np.asarray(result)

    def gather_fermions(local_list: list[np.ndarray]):
        result = pyqcu.get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
            local_list, whole_lat_size=LAT4, grid_size=GRID4)
        if rank != 0:
            return None
        out = []
        for value in result:
            out.append(value.detach().cpu().numpy()
                       if hasattr(value, "detach") else np.asarray(value))
        return out

    def gather_colors(local_list: list[np.ndarray]):
        gathered = comm.gather(
            [np.asarray(v) for v in local_list], root=0)
        if rank != 0:
            return None
        out = [np.zeros((3, *LAT3), dtype=np.complex128)
               for _ in local_list]
        for source_rank, items in enumerate(gathered):
            c = tuple(int(v) for v in np.unravel_index(
                source_rank, GRID3, order="C"))
            st = tuple(c[a] * local3[a] for a in range(3))
            for index, item in enumerate(items):
                out[index][..., st[0]:st[0] + local3[0],
                           st[1]:st[1] + local3[1],
                           st[2]:st[2] + local3[2]] = item
        return out

    def gather_one_color(local: np.ndarray):
        gathered = comm.gather(np.asarray(local), root=0)
        if rank != 0:
            return None
        out = np.zeros((3, *LAT3), dtype=np.complex128)
        for source_rank, item in enumerate(gathered):
            c = tuple(int(v) for v in np.unravel_index(
                source_rank, GRID3, order="C"))
            st = tuple(c[a] * local3[a] for a in range(3))
            out[..., st[0]:st[0] + local3[0],
                st[1]:st[1] + local3[1],
                st[2]:st[2] + local3[2]] = item
        return out

    rows: list[dict] = []

    def check(token: str, backend: str, got: np.ndarray,
              expected: np.ndarray, *, tol: float) -> None:
        if rank == 0:
            error = _rel(got, expected)
            rows.append({"case": token, "backend": backend,
                         "relative_error": error, "tolerance": tol,
                         "status": "PASS" if error <= tol else "FAIL"})
        comm.Barrier()

    # ---- stout_smear ----------------------------------------------------
    for backend in ("torch", "kupl", "cuda"):
        bdev = cpu if backend == "kupl" else (
            cuda_device if backend == "cuda" else cpu)
        if bdev is None:
            continue
        local_in = torch.from_numpy(local_gauge_np).to(bdev).contiguous()
        local_out = torch.zeros_like(local_in)
        m = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=[local_out],
            local_gauge_in_list_in_CCDxyzt=[local_in],
            whole_lat_size=LAT4, grid_size=GRID4, stout_smear_batch=1,
            backend=backend, nstep=1, rho=0.125, dir_ignore=4)
        m.init(); m.run(); m.end()
        gathered = pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
            local_out.detach().cpu().numpy(), whole_lat_size=LAT4,
            grid_size=GRID4)
        if rank == 0:
            got = gathered.detach().cpu().numpy() if hasattr(
                gathered, "detach") else np.asarray(gathered)
            error = _rel(got, ref["stout"])
            rows.append({"case": "stout_smear", "backend": backend,
                         "relative_error": error, "tolerance": 1e-8,
                         "status": "PASS" if error <= 1e-8 else "FAIL"})
        comm.Barrier()

    # ---- matvec ---------------------------------------------------------
    for backend in ("torch", "kupl", "cuda"):
        bdev = cpu if backend == "kupl" else (
            cuda_device if backend == "cuda" else cpu)
        if bdev is None:
            continue
        local_gauge = torch.from_numpy(local_gauge_np).to(bdev).contiguous()
        local_in = [torch.from_numpy(v).to(bdev).contiguous()
                    for v in local_fermions_np]
        local_out = [torch.zeros_like(v) for v in local_in]
        m = pyqcu.matvec().give(
            local_fermion_out_list_in_SCxyzt=local_out,
            local_fermion_in_list_in_SCxyzt=local_in,
            local_gauge_in_CCDxyzt=local_gauge,
            whole_lat_size=LAT4, grid_size=GRID4, matvec_batch=2,
            backend=backend, mass=MASS, csw=CSW, t_boundary=-1)
        m.init(); m.run(); m.end()
        gathered = pyqcu.get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
            [value.detach().cpu().numpy() for value in local_out],
            whole_lat_size=LAT4, grid_size=GRID4)
        if rank == 0:
            for index, value in enumerate(gathered):
                got = value.detach().cpu().numpy() if hasattr(
                    value, "detach") else np.asarray(value)
                error = _rel(got, ref[f"matvec_{index}"])
                rows.append({"case": f"matvec_{index}", "backend": backend,
                             "relative_error": error, "tolerance": 1e-8,
                             "status": "PASS" if error <= 1e-8 else "FAIL"})
        comm.Barrier()

    # ---- laplace_matvec -------------------------------------------------
    for backend in ("torch", "kupl", "cuda"):
        bdev = cpu if backend == "kupl" else (
            cuda_device if backend == "cuda" else cpu)
        if bdev is None:
            continue
        local_gauge = torch.from_numpy(local_gauge_np).to(bdev).contiguous()
        gauge3 = local_gauge[:, :, :3, :, :, :, 0].contiguous()
        local_in = [torch.from_numpy(v).to(bdev).contiguous()
                    for v in local_colors_np]
        local_out = [torch.zeros_like(v) for v in local_in]
        m = pyqcu.laplace_matvec().give(
            local_fermion_out_list_in_Cxyz=local_out,
            local_fermion_in_list_in_Cxyz=local_in,
            local_gauge_in_CCDxyz=gauge3, whole_lat_size=LAT3,
            grid_size=GRID3, matvec_batch=2, backend=backend,
            boundary_phase=(1, 1, 1, 1))
        m.init(); m.run(); m.end()
        got = gather_colors([v.detach().cpu().numpy() for v in local_out])
        if rank == 0:
            for index, value in enumerate(got):
                error = _rel(value, ref[f"laplace_{index}"])
                rows.append({"case": f"laplace_matvec_{index}",
                             "backend": backend, "relative_error": error,
                             "tolerance": 1e-8,
                             "status": "PASS" if error <= 1e-8 else "FAIL"})
        comm.Barrier()

    # ---- laplace_eigen --------------------------------------------------
    for backend in ("torch", "kupl", "cuda"):
        bdev = cpu if backend == "kupl" else (
            cuda_device if backend == "cuda" else cpu)
        if bdev is None:
            continue
        local_gauge = torch.from_numpy(local_gauge_np).to(bdev).contiguous()
        gauge3 = local_gauge[:, :, :3, :, :, :, 0].contiguous()
        out = torch.zeros((1, 3, *local3), dtype=torch.complex128, device=bdev)
        m = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=[out],
            local_gauge_in_CCDxyz=gauge3, whole_lat_size=LAT3,
            grid_size=GRID3, laplace_eigen_batch=1, backend=backend,
            n_conv=1, ncv=96, tol=TOL, atol=TOL, spectrum="lowest",
            max_iter=300, seed=7)
        m.init(); m.run(); report = m.last_report; m.end()
        got = gather_one_color(out[0].detach().cpu().numpy())
        if rank == 0:
            evalue = float(report["results"][0]["evals"][0])
            eval_ref = float(np.asarray(ref["laplace_eigen_evals"])[0])
            eval_rel = abs(evalue - eval_ref) / max(abs(eval_ref), 1e-30)
            vec_ref = np.asarray(ref["laplace_eigen_vec"])
            overlap = abs(complex(np.vdot(vec_ref.reshape(-1),
                                          got.reshape(-1))))
            overlap_scale = float(
                np.linalg.norm(got) * np.linalg.norm(vec_ref))
            cosine = overlap / max(overlap_scale, 1e-300)
            residual = float(report["results"][0]["true_residuals"][0])
            passed = (bool(report["converged"])
                      and eval_rel <= 1e-6 and cosine >= 0.99999
                      and residual <= 1e-6)
            rows.append({"case": "laplace_eigen", "backend": backend,
                         "eval_rel": eval_rel, "cosine": cosine,
                         "true_residual": residual,
                         "tolerance": 1e-6,
                         "status": "PASS" if passed else "FAIL"})
        comm.Barrier()

    # ---- mrhs (Torch Legacy-MG; CPU tensors) ----------------------------
    local_gauge_cpu = torch.from_numpy(local_gauge_np).contiguous()
    local_in = [torch.from_numpy(v).contiguous()
                for v in local_fermions_np]
    local_out = [torch.zeros_like(v) for v in local_in]
    m = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=local_out,
        local_fermion_in_list_in_SCxyzt=local_in,
        local_gauge_in_CCDxyzt=local_gauge_cpu,
        whole_lat_size=LAT4, grid_size=GRID4,
        mrhs_batch=2, backend="torch", mass=MASS, csw=CSW,
        atol=1e-7, acceptance_atol=1e-7, max_iter=1000,
        levels=1, dof=(12,), mg_grid=(2, 2, 2, 2), min_size=2,
        t_boundary=-1, seed=42)
    m.init(); m.run(); mrhs_report = m.last_report; m.end()
    gathered = pyqcu.get_whole_fermion_out_in_SCXYZT_from_local_fermion_out_in_SCxyzt(
        [value.detach().cpu().numpy() for value in local_out],
        whole_lat_size=LAT4, grid_size=GRID4)
    if rank == 0:
        for index, value in enumerate(gathered):
            got = value.detach().cpu().numpy() if hasattr(
                value, "detach") else np.asarray(value)
            error = _rel(got, ref[f"mrhs_{index}"])
            source_row = mrhs_report["sources"][index]
            passed = error <= 1e-5
            rows.append({"case": f"mrhs_{index}", "backend": "torch",
                         "relative_error": error, "tolerance": 1e-5,
                         "iterations": source_row.get("iterations"),
                         "reported_relative_residual":
                             source_row.get("relative_residual"),
                         "status": "PASS" if passed else "FAIL"})
    comm.Barrier()

    # ---- extended root production helpers under 4 ranks ----------------
    geom_ok = (
        pyqcu.get_rank_coord_in_xyzt_from_rank(rank, GRID4) == coord4
        and pyqcu.get_rank_from_grid_coord_in_xyzt(coord4, GRID4) == rank
        and pyqcu.get_local_shape_in_xyzt_from_whole_lat_size_and_grid_size(
            LAT4, GRID4) == local4
        and pyqcu.get_local_starts_in_xyzt_from_whole_lat_size_and_grid_size(
            LAT4, GRID4, rank=rank) == starts4)
    local_g = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
        gauge_np, whole_lat_size=LAT4, grid_size=GRID4, rank=rank)
    local_g_ok = np.array_equal(local_g, local_gauge_np)
    qdp = pyqcu.get_whole_gauge_in_DTZYXCC_from_whole_gauge_in_CCDXYZT(gauge_np)
    back = pyqcu.get_whole_gauge_in_CCDXYZT_from_whole_gauge_in_DTZYXCC(qdp)
    conv_ok = np.array_equal(back, gauge_np)
    parity = pyqcu.get_parity_split_gauge_in_PCCDxyzt_from_gauge_in_CCDxyzt(
        gauge_np)
    parity_back = (
        pyqcu.get_gauge_in_CCDxyzt_from_parity_split_gauge_in_PCCDxyzt(parity))
    parity_ok = np.array_equal(parity_back, gauge_np)
    spatial_global = (
        pyqcu.get_whole_spatial_gauge_in_CCDXYZ_from_whole_gauge_in_CCDXYZT_and_global_t(
            gauge_np, 0))
    spatial_local = (
        pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
            local_gauge_np, 0))
    spatial_slice = spatial_global[
        :, :, :,
        starts4[0]:starts4[0] + local4[0],
        starts4[1]:starts4[1] + local4[1],
        starts4[2]:starts4[2] + local4[2],
    ]
    spatial_ok = np.array_equal(spatial_local, spatial_slice)
    vec = np.asarray(ref["laplace_eigen_vec"]).reshape(3, *LAT3)
    local_eigs = (
        pyqcu.get_local_eigen_list_in_Cxyz_from_whole_eigen_list_in_CXYZ(
            [vec], whole_lat_size=LAT3, grid_size=GRID3, comm=comm))
    gathered_eigs = (
        pyqcu.get_whole_eigen_list_in_CXYZ_from_local_eigen_list_in_Cxyz(
            local_eigs, whole_lat_size=LAT3, grid_size=GRID3, comm=comm))
    eig_ok = True
    if rank == 0:
        eig_ok = bool(np.array_equal(gathered_eigs[0], vec))
    out_g_npy = work_dir / "gather_gauge.npy"
    out_g_h5 = work_dir / "gather_gauge.h5"
    out_f_npy = work_dir / "gather_fermion.npy"
    out_f_h5 = work_dir / "gather_fermion.h5"
    pyqcu.save_local_gauge_in_CCDxyzt_to_npy_whole_gauge_in_CCDXYZT(
        local_gauge_np, out_g_npy, whole_lat_size=LAT4, grid_size=GRID4,
        comm=comm)
    pyqcu.save_local_gauge_in_CCDxyzt_to_hdf5_whole_gauge_in_CCDXYZT(
        local_gauge_np, out_g_h5, whole_lat_size=LAT4, grid_size=GRID4,
        comm=comm)
    pyqcu.save_local_fermion_in_SCxyzt_to_npy_whole_fermion_in_SCXYZT(
        local_fermions_np[0], out_f_npy, whole_lat_size=LAT4,
        grid_size=GRID4, comm=comm)
    pyqcu.save_local_fermion_in_SCxyzt_to_hdf5_whole_fermion_in_SCXYZT(
        local_fermions_np[0], out_f_h5, whole_lat_size=LAT4,
        grid_size=GRID4, comm=comm)
    io_ok = True
    if rank == 0:
        io_ok = bool(
            np.array_equal(
                pyqcu.get_whole_gauge_in_CCDXYZT_from_npy_gauge_in_CCDXYZT(
                    out_g_npy), gauge_np)
            and np.array_equal(
                pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
                    out_g_h5), gauge_np)
            and np.array_equal(
                pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
                    out_f_npy), fermions_np[0])
            and np.array_equal(
                pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
                    out_f_h5), fermions_np[0]))
    checks = {
        "geometry": geom_ok,
        "local_gauge_slice": local_g_ok,
        "layout_conversion": conv_ok,
        "parity_compact": parity_ok,
        "spatial_gauge": spatial_ok,
        "eigen_gather": eig_ok,
        "gather_io": io_ok,
    }
    for token, flag in checks.items():
        ok_all = int(comm.allreduce(1 if flag else 0, op=MPI.MIN))
        if rank == 0:
            rows.append({
                "case": f"helper_{token}", "backend": "mpi",
                "status": "PASS" if ok_all else "FAIL",
            })
    comm.Barrier()

    failed = [row for row in rows if row["status"] != "PASS"]
    payload = {
        "mode": "mpi", "ranks": size, "grid4": list(GRID4),
        "grid3": list(GRID3), "lattice4": list(LAT4),
        "lattice3": list(LAT3),
        "cuda_available": cuda_ok,
        "rows": rows,
        "status": "PASS" if not failed else "FAIL",
    }
    if rank == 0:
        path = work_dir / "mpi_result.json"
        path.write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload, indent=2), flush=True)
    ok = comm.bcast(payload["status"] == "PASS", root=0)
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reference", "mpi"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    work_dir = args.work_dir.expanduser().resolve()
    if args.mode == "reference":
        return reference_mode(work_dir)
    return mpi_mode(work_dir)


if __name__ == "__main__":
    raise SystemExit(main())
