#!/usr/bin/env python3
"""Multi-rank PyQCU example: kupl-qcu x laplace-eigen x multigrid.

Edit the presets below directly (no CLI). Default L8 gate: (8, 16, 16, 16),
grid (1, 2, 2, 1), 4 ranks, gauss gauge, stout-smear, complex128.
point/wall follow refer/huzc (S*C=12 sources -> 12SC propagator);
laplace-eigen follows refer/sush (S*E*T sources -> tSSEE perambulator).
For L24 production use the commented LIME/HDF5 gauge imports and mass=-0.277,
atol=5e-9.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from time import perf_counter

import pyqcu
import pyqcu.cann as _cann
from mpi4py import MPI

torch = _cann.torch

# ---- user-configurable presets ----
backend = "kupl"                  # "cuda" or "kupl"
source_kind = "laplace-eigen"                # "point", "wall" or "laplace-eigen"
solver_kind = "multigrid"                # "multigrid" or "bistabcg"
ranks = 4
lat_size = (8, 16, 16, 16)
grid_size = (1, 2, 2, 1)
dtype = "complex128"
out_dir = Path(__file__).resolve().parents[2] / "data" / "tmp" / "refer-runs"
seed = 42
gauss_sigma = 0.12
mass = 0.05
csw = 1.160920226
boundary_phase = (1, 1, 1, -1)
stout_nstep, stout_rho, stout_dir_ignore = 1, 0.125, 4
eigen_count = 2
eigen_nstep, eigen_rho = 10, 0.12
eigen_ncv, eigen_tol, eigen_max_iter = 300, 1e-6, 400
atol, acceptance_atol = 5e-9, 1e-8
max_iter = 500
mg_dof = (12, 12)
mg_grid = (2, 2, 2, 2)
mg_outer, mg_smoother = "fgmres", "mr"
mg_mu_pre, mg_mu_post = 0, 20
mg_restart, mg_coarse_max_iter = 5, 8
mg_coarse_tol_factor = 1e5
mrhs_batch = 4 * eigen_count if source_kind == "laplace-eigen" else 12
matvec_batch = 4

comm = MPI.COMM_WORLD
rank, size = int(comm.Get_rank()), int(comm.Get_size())
lat_size = tuple(int(v) for v in lat_size)
grid_size = tuple(int(v) for v in grid_size)
assert size == ranks and math.prod(grid_size) == size and dtype == "complex128"
torch_dtype = torch.complex128
local_shape = tuple(lat_size[i] // grid_size[i] for i in range(4))
assert all(v % 2 == 0 for v in local_shape), local_shape

if backend == "cuda":
    local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_rank = int(local_comm.Get_rank())
    finally:
        local_comm.Free()
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
else:
    device = torch.device("cpu")
device_str = str(device)


def run_stage(name, facade):
    """Call init() and run() with simple timing."""
    t0 = perf_counter()
    facade.init()
    init_seconds = perf_counter() - t0
    t0 = perf_counter()
    facade.run()
    run_seconds = perf_counter() - t0
    if rank == 0:
        print(f"{name}: init={init_seconds:.4f}s run={run_seconds:.4f}s",
              flush=True)
    return init_seconds, run_seconds


# ---- gauge: gauss_gauge (default) ----
raw = [torch.zeros((3, 3, 4, *local_shape), dtype=torch_dtype, device=device)]
generator = pyqcu.gauss_gauge().give(
    local_gauge_out_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    gauss_gauge_batch=1, backend=backend,
    seed=seed + rank, sigma=gauss_sigma,
    dtype=dtype, device=device_str)
run_stage("gauss_gauge", generator)
generator.end()
# raw = [torch.as_tensor(pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC("gauge.lime", whole_lat_size=lat_size, grid_size=grid_size, rank=rank, comm=comm), device=device).to(torch_dtype).contiguous()]
# raw = [torch.as_tensor(pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT("gauge.h5", whole_lat_size=lat_size, grid_size=grid_size, rank=rank, comm=comm), device=device).to(torch_dtype).contiguous()]

# All gauges pass through stout_smear before being used as gauge.
smeared = [torch.zeros_like(raw[0])]
smear = pyqcu.stout_smear().give(
    local_gauge_out_list_in_CCDxyzt=smeared,
    local_gauge_in_list_in_CCDxyzt=raw,
    whole_lat_size=lat_size, grid_size=grid_size,
    stout_smear_batch=1, backend=backend,
    nstep=stout_nstep, rho=stout_rho, dir_ignore=stout_dir_ignore,
    dtype=dtype, device=device_str)
run_stage("stout_smear", smear)
smear.end()
gauge = smeared[0]

# ---- sources: point/wall = 12 S*C; laplace-eigen = S*E*T ----
if source_kind == "laplace-eigen":
    assert grid_size[3] == 1
    eigen_raw = [torch.zeros_like(raw[0])]
    eigen_smear = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=eigen_raw,
        local_gauge_in_list_in_CCDxyzt=raw,
        whole_lat_size=lat_size, grid_size=grid_size,
        stout_smear_batch=1, backend=backend,
        nstep=eigen_nstep, rho=eigen_rho, dir_ignore=4,
        dtype=dtype, device=device_str)
    run_stage("stout_smear(eigen)", eigen_smear)
    eigen_smear.end()
    sink_eigs = []
    for t in range(local_shape[3]):
        gauge3 = pyqcu.get_local_spatial_gauge_in_CCDxyz_from_local_gauge_in_CCDxyzt_and_local_t(
            eigen_raw[0], t)
        gauge3 = torch.as_tensor(gauge3, device=device).to(torch_dtype).contiguous()
        eigen_out = [torch.zeros((eigen_count, 3, *local_shape[:3]),
                                 dtype=torch_dtype, device=device)]
        eigen = pyqcu.laplace_eigen().give(
            local_laplace_eigen_out_list_in_ECxyz=eigen_out,
            local_gauge_in_CCDxyz=gauge3,
            whole_lat_size=lat_size[:3], grid_size=grid_size[:3],
            laplace_eigen_batch=1, backend=backend,
            n_conv=eigen_count, ncv=eigen_ncv, tol=eigen_tol, atol=eigen_tol,
            spectrum="lowest", max_iter=eigen_max_iter, seed=seed,
            boundary_phase=(1, 1, 1, 1), dtype=dtype, device=device_str)
        run_stage(f"laplace_eigen(t={t})", eigen)
        eigen_report = dict(eigen.last_report)
        eigen.end()
        assert eigen_report["converged"] is True
        sink_eigs.append(eigen_out[0])
    sink_eigs = torch.stack(sink_eigs, dim=0)  # [T, E, 3, lx, ly, lz]
    sources = []
    for t in range(local_shape[3]):
        for e in range(eigen_count):
            phi = sink_eigs[t, e]
            for spin in range(4):
                field = torch.zeros((4, 3, *local_shape), dtype=torch_dtype,
                                    device=device)
                field[spin, :, :, :, :, t] = phi
                sources.append(field)
    assert len(sources) == 4 * eigen_count * local_shape[3]
else:
    sources = []
    for spin in range(4):
        for color in range(3):
            if source_kind == "point":
                whole = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
                    lat_size, (0, 0, 0, 0), spin=spin, color=color, dtype=dtype)
            elif source_kind == "wall":
                whole = pyqcu.get_whole_wall_source_in_SCXYZT_from_whole_lat_size_time_and_spin_color(
                    lat_size, 0, spin=spin, color=color, dtype=dtype)
            else:
                raise ValueError(f"unsupported source_kind {source_kind!r}")
            local_np = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
                whole, whole_lat_size=lat_size, grid_size=grid_size,
                rank=rank, comm=comm)
            sources.append(torch.as_tensor(local_np, device=device).to(torch_dtype).contiguous())
    assert len(sources) == 12

# ---- solve with pyqcu.mrhs ----
outputs = [torch.zeros_like(source) for source in sources]
solve_kwargs = dict(
    local_fermion_out_list_in_SCxyzt=outputs,
    local_fermion_in_list_in_SCxyzt=sources,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    mrhs_batch=mrhs_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    atol=atol, acceptance_atol=acceptance_atol, max_iter=max_iter,
    seed=seed, dtype=dtype, device=device_str)
if solver_kind == "bistabcg":
    # Hard convention: bistabcg is the default mixed-precision BiCGStab.
    solve_kwargs.update(solver="bistabcg", levels=1, mixed_precision=True)
elif solver_kind == "multigrid":
    solve_kwargs.update(
        solver="multigrid", levels=2, dof=mg_dof, mg_grid=mg_grid,
        outer=mg_outer, smoother=mg_smoother, mu_pre=mg_mu_pre,
        mu_post=mg_mu_post, restart=mg_restart,
        coarse_max_iter=mg_coarse_max_iter,
        coarse_tol_factor=mg_coarse_tol_factor)
else:
    raise ValueError(f"unsupported solver_kind {solver_kind!r}")

problem = pyqcu.mrhs().give(**solve_kwargs)
run_stage("mrhs", problem)
if solver_kind == "bistabcg":
    mixed_env = ("KUPL_CLOVER_MIXED" if backend == "kupl"
                 else "PYQCU_CLOVER_BISTABCG_MIXED")
    assert os.environ.get(mixed_env) == "1", mixed_env
solver_report = dict(problem.last_report)
problem.end()
rows = solver_report["sources"]
assert len(rows) == len(sources)

# Independent residual check for all outputs with pyqcu.matvec.
images = [torch.zeros_like(source) for source in sources]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=images,
    local_fermion_in_list_in_SCxyzt=outputs,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat_size, grid_size=grid_size,
    matvec_batch=matvec_batch, backend=backend,
    mass=mass, csw=csw, boundary_phase=boundary_phase,
    dtype=dtype, device=device_str)
run_stage("matvec", operator)
operator.end()
finite = all(
    bool(torch.isfinite(out.real).all().item())
    and bool(torch.isfinite(out.imag).all().item()) for out in outputs)
relatives = []
for output, image, source in zip(outputs, images, sources):
    numerator = comm.allreduce(
        float(torch.sum(torch.abs(image - source) ** 2).item()))
    denominator = comm.allreduce(
        float(torch.sum(torch.abs(source) ** 2).item()))
    relatives.append(math.sqrt(numerator / max(denominator, 1e-300)))
relative_max = max(relatives)
ok = bool(finite and relative_max <= acceptance_atol)
if rank == 0:
    for row in rows:
        ok = ok and row.get("converged") is True
        ok = ok and row.get("relative_residual") is not None
        ok = ok and float(row["relative_residual"]) <= acceptance_atol
        if solver_kind == "multigrid":
            ok = ok and row.get("preconditioner_gate_events") == 0
if not comm.bcast(ok, root=0):
    raise SystemExit(
        f"gate failed: backend={backend} source={source_kind} "
        f"solver={solver_kind} max_relative={relative_max:.3e}")

# ---- assemble/convert/save convention propagator with root helpers ----
out_dir.mkdir(parents=True, exist_ok=True)
save_started = perf_counter()
if source_kind == "laplace-eigen":
    for t in range(local_shape[3]):
        block = outputs[t * 4 * eigen_count:(t + 1) * 4 * eigen_count]
        local_peramb = (
            pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt(
                block, sink_eigs))
        path = out_dir / f"{Path(__file__).stem}_t{t:03d}.npy"
        saved = pyqcu.save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE(
            local_peramb, path, whole_lat_size=lat_size,
            grid_size=grid_size, comm=comm)
        if rank == 0:
            assert saved is not None and Path(saved).is_file()
else:
    local_prop = (
        pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt(
            outputs))
    path = out_dir / f"{Path(__file__).stem}.npy"
    saved = pyqcu.save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT(
        local_prop, path, whole_lat_size=lat_size,
        grid_size=grid_size, comm=comm)
    if rank == 0:
        assert saved is not None and Path(saved).is_file()
if rank == 0:
    print(f"propagator save: {perf_counter() - save_started:.4f}s", flush=True)
    print(
        f"PASS {backend} {source_kind} {solver_kind} sources={len(sources)} "
        f"max_residual={relative_max:.3e}", flush=True)
