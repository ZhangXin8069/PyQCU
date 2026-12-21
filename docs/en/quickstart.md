# Quick Start

## Install and check

```bash
pip install pyqcu
python -m pyqcu --json
```

`python -m pyqcu --json` reports the package version and whether the optional
native `kupl-qcu` and `cuda-qcu` libraries are found. See
{doc}`install` for native build selection and troubleshooting.

## First production solve: `pyqcu.mrhs`

One process is one MPI rank and one device. The program below reads a LIME
gauge, slices rank-local fields with root helpers, solves with `pyqcu.mrhs`
using either `kupl-qcu` (CPU) or `cuda-qcu` (DCU/GPU), and checks the report:

```python
# docs-skip: requires the native KUPL/CUDA library (and a visible device for cuda)
import os

import torch
import pyqcu
from mpi4py import MPI

comm = MPI.COMM_WORLD
backend = os.environ.get("PYQCU_BACKEND", "kupl")   # "kupl" or "cuda"
grid = (2, 2, 1, 1) if comm.Get_size() == 4 else (1, 1, 1, 1)
whole_lat = (32, 32, 32, 64)
if backend == "cuda":
    device = torch.device("cuda", int(os.environ.get("SLURM_LOCALID", "0")))
    torch.cuda.set_device(device)
else:
    device = torch.device("cpu")

gauge_whole = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
    "gauge.lime")
gauge_local_np = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
    gauge_whole, whole_lat_size=whole_lat, grid_size=grid, comm=comm)
gauge_local = torch.as_tensor(gauge_local_np, device=device).to(torch.complex128)

source_whole = pyqcu.get_whole_point_source_in_SCXYZT_from_whole_lat_size_site_and_spin_color(
    whole_lat, (0, 0, 0, 0), spin=0, color=0, dtype="complex128")
source_local_np = pyqcu.get_local_fermion_in_SCxyzt_from_whole_fermion_in_SCXYZT(
    source_whole, whole_lat_size=whole_lat, grid_size=grid, comm=comm)
source_local = torch.as_tensor(source_local_np, device=device).to(torch.complex128)
output_local = [torch.zeros_like(source_local)]

solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=output_local,
    local_fermion_in_list_in_SCxyzt=[source_local],
    local_gauge_in_CCDxyzt=gauge_local,
    whole_lat_size=whole_lat, grid_size=grid,
    mrhs_batch=1, backend=backend,
    solver="multigrid", levels=2, dof=(12, 12), mg_grid=(2, 2, 2, 2),
    outer="fgmres", smoother="mr", mu_pre=0, mu_post=20,
    restart=5, coarse_max_iter=8, coarse_tol_factor=1e5,
    mass=-0.277, csw=1.160920226, t_boundary=-1,
    atol=1e-8, max_iter=500, seed=42,
)
solver.init()
solver.run()
report = dict(solver.last_report)
solver.end()
row = report["sources"][0]
assert row["converged"] is True
assert row["relative_residual"] <= 1e-8
print(backend, "iterations=", row["iterations"],
      "residual=", row["relative_residual"])
```

The native solvers already report an independent full-operator residual gate
in `last_report["sources"][i]["relative_residual"]`; a production check should
also recompute the residual with the root `pyqcu.matvec` operator:

```python
# docs-skip: continue after the native solve above; requires the native library/device
image_local = [torch.zeros_like(source_local)]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=image_local,
    local_fermion_in_list_in_SCxyzt=output_local,
    local_gauge_in_CCDxyzt=gauge_local,
    whole_lat_size=whole_lat, grid_size=grid,
    matvec_batch=1, backend=backend,
    mass=-0.277, csw=1.160920226, t_boundary=-1,
)
operator.init()
operator.run()
operator.end()
num = comm.allreduce(
    float(((image_local[0] - source_local).abs() ** 2).sum().item()))
den = comm.allreduce(float((source_local.abs() ** 2).sum().item()))
assert (num / den) ** 0.5 <= 1e-6
```

## Portable root-API check

If no native library or device is available, the same root lifecycle can be
exercised on the CPU reference backend (`backend="torch"`). This is only a
lifecycle/API check; production runs use `backend="cuda"` or `"kupl"`:

```python
# Portable root-API check: no native library or device required.
# Production runs use backend="cuda" or "kupl" as shown above.
import math

import torch
import pyqcu

lat = (4, 4, 4, 8)
gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex64)
for direction in range(4):
    for color in range(3):
        gauge[color, color, direction] = 1.0
gen = torch.Generator().manual_seed(7)
source = torch.randn((4, 3, *lat), dtype=torch.complex64, generator=gen)
solution = [torch.zeros_like(source)]
solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=solution,
    local_fermion_in_list_in_SCxyzt=[source],
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    solver="bicgstab", levels=1, outer="fgmres",
    mass=0.05, csw=1.160920226, t_boundary=-1,
    atol=1e-5, max_iter=500, seed=7,
)
solver.init()
solver.run()
solver.end()
image = [torch.zeros_like(source)]
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=image,
    local_fermion_in_list_in_SCxyzt=solution,
    local_gauge_in_CCDxyzt=gauge,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=0.05, csw=1.160920226, t_boundary=-1,
)
operator.init()
operator.run()
operator.end()
relative = math.sqrt(
    float(((image[0] - source).abs() ** 2).sum())
    / float((source.abs() ** 2).sum()))
assert relative < 1e-4, relative
print(f"portable root-API residual = {relative:.3e}")
```

## Next

- {doc}`core` — production facades, options and multi-rank recipes.
- {doc}`auxiliary` — root helpers and operational commands.
- {doc}`install` — native builds, runtime variables and troubleshooting.
- {doc}`supplement` — layouts, ABI parity and verification details.
