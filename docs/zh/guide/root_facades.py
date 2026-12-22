#!/usr/bin/env python3
"""Complete root-shortcut production facades example.

Demonstrates the four-stage ``give -> init -> run -> end`` lifecycle of all
six root shortcuts on a small CPU lattice:

* ``pyqcu.gauss_gauge``
* ``pyqcu.stout_smear``
* ``pyqcu.matvec``
* ``pyqcu.laplace_matvec``
* ``pyqcu.laplace_eigen``
* ``pyqcu.mrhs`` (Torch parity Legacy-MG with FGMRES(10) + MR V-cycle)

and writes the results with the root production helpers.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(4, 4, 4, 8))
    parser.add_argument("--backend", choices=("torch", "kupl", "cuda"),
                        default="torch")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    lat = tuple(int(v) for v in args.lat)
    lat3 = lat[:3]
    mass, csw = 0.05, 1.160920226
    phase = (1, 1, 1, -1)
    backend = args.backend
    if backend == "kupl":
        device = torch.device("cpu")
    elif backend == "cuda":
        device = torch.device("cuda", 0)
    else:
        device = torch.device("cpu")
    dtype = torch.complex64

    raw_out = [torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)]
    report = {"lat": list(lat), "backend": backend, "checks": {}}
    gauge_facade = pyqcu.gauss_gauge().give(
        local_gauge_out_list_in_CCDxyzt=raw_out,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        gauss_gauge_batch=1, backend=backend, seed=7, sigma=0.1,
        dtype=dtype, device=device)
    gauge_facade.init(); gauge_facade.run()
    report["checks"]["gauss_gauge"] = gauge_facade.last_report
    gauge_facade.end()
    gauge = raw_out[0]
    rng = np.random.default_rng(11)
    raw = torch.torch
    fermions = [
        raw.from_numpy(
            (rng.normal(size=(4, 3, *lat))
             + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex64)
        ).to(device).contiguous()
        for _ in range(2)
    ]

    smeared = [torch.zeros_like(gauge)]
    smear = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=smeared,
        local_gauge_in_list_in_CCDxyzt=[gauge],
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        stout_smear_batch=1, backend=backend,
        nstep=1, rho=0.125, dir_ignore=4, support_parallel=False)
    smear.init(); smear.run(); report["checks"]["stout_smear"] = smear.last_report; smear.end()

    working_gauge = smeared[0]
    images = [torch.zeros_like(v) for v in fermions]
    matvec = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=images,
        local_fermion_in_list_in_SCxyzt=fermions,
        local_gauge_in_CCDxyzt=working_gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        matvec_batch=2, backend=backend,
        mass=mass, csw=csw, t_boundary=-1)
    matvec.init(); matvec.run(); report["checks"]["matvec"] = matvec.last_report; matvec.end()
    assert all(bool(torch.isfinite(v).all()) for v in images)

    gauge3 = working_gauge[:, :, :3, :, :, :, 0].contiguous()
    rng = np.random.default_rng(12)
    colours = [
        raw.from_numpy(
            (rng.normal(size=(3, *lat3))
             + 1j * rng.normal(size=(3, *lat3))).astype(np.complex64)
        ).to(device).contiguous()
        for _ in range(2)
    ]
    lap_out = [torch.zeros_like(v) for v in colours]
    lap = pyqcu.laplace_matvec().give(
        local_fermion_out_list_in_Cxyz=lap_out,
        local_fermion_in_list_in_Cxyz=colours,
        local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
        grid_size=(1, 1, 1), matvec_batch=2, backend=backend)
    lap.init(); lap.run(); report["checks"]["laplace_matvec"] = lap.last_report; lap.end()

    eig_out = [torch.zeros((1, 3, *lat3), dtype=dtype, device=device)]
    eig = pyqcu.laplace_eigen().give(
        local_laplace_eigen_out_list_in_ECxyz=eig_out,
        local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat3,
        grid_size=(1, 1, 1), laplace_eigen_batch=1, backend=backend,
        n_conv=1, ncv=64, tol=1e-4, atol=1e-4, max_iter=300, seed=7)
    eig.init(); eig.run(); report["checks"]["laplace_eigen"] = eig.last_report; eig.end()

    solutions = [torch.zeros_like(fermions[0])]
    source = [fermions[0].contiguous()]
    solver = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=solutions,
        local_fermion_in_list_in_SCxyzt=source,
        local_gauge_in_CCDxyzt=working_gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        mrhs_batch=1, backend="torch",
        mass=mass, csw=csw, atol=1e-6, acceptance_atol=1e-6,
        max_iter=500, levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2),
        min_size=2, support_parity=True, outer="fgmres",
        mu_pre=0, mu_post=20, t_boundary=-1, seed=11)
    solver.init(); solver.run(); report["checks"]["mrhs"] = solver.last_report; solver.end()

    residual = [torch.zeros_like(fermions[0])]
    check = pyqcu.matvec().give(
        local_fermion_out_list_in_SCxyzt=residual,
        local_fermion_in_list_in_SCxyzt=solutions,
        local_gauge_in_CCDxyzt=working_gauge,
        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
        matvec_batch=1, backend="torch",
        mass=mass, csw=csw, t_boundary=-1)
    check.init(); check.run(); check.end()
    relative = math.sqrt(
        pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(residual[0] - fermions[0])
        / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(fermions[0]))
    report["mrhs_full_relative_residual"] = relative
    assert relative < 1e-4, relative

    if args.out_dir is not None:
        out_dir = args.out_dir.expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
            smeared[0].detach().cpu().numpy(), out_dir / "smeared_gauge.h5")
        for index, value in enumerate(solutions):
            pyqcu.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
                value.detach().cpu().numpy(), out_dir / f"solution_{index}.h5")
        (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "status": "PASS", "backend": backend,
        "mrhs_full_relative_residual": relative,
        "laplace_eigen_eval": report["checks"]["laplace_eigen"]["batches"][0]["evals"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
