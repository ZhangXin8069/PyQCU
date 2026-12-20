# Quick start

This page gets one small solve running on each execution layer.  Every Python
block is self-contained and uses the public root shortcuts; copy it into a
file or the interactive prompt and run it as-is.

## Install

```bash
pip install pyqcu
python -m pyqcu --json     # package location and backend availability
```

`SKIP` for KUPL or CUDA means the optional native library was not built (or
no device is visible); `FAIL` in a real solve means the independently
recomputed residual failed its gate.  See {doc}`install` for building the
native libraries.

## First production solve: `pyqcu.mrhs`

`pyqcu.mrhs` is the root four-stage production solver facade
(`give -> init -> run -> end`).  This block also uses the root `pyqcu.matvec`
operator and the root norm helper to recompute the residual independently:

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
mass, csw = 0.05, 1.160920226
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
x = [torch.zeros_like(b)]

solver = pyqcu.mrhs().give(
    local_fermion_out_list_in_SCxyzt=x,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    mrhs_batch=1, backend="torch",
    mass=mass, csw=csw, atol=1e-6, max_iter=500,
    levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2),
    min_size=2, t_boundary=-1, seed=7,
)
solver.init()
solver.run()
solver.end()

residual = torch.zeros_like(b)
operator = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=[residual],
    local_fermion_in_list_in_SCxyzt=x,
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=mass, csw=csw, t_boundary=-1,
)
operator.init()
operator.run()
operator.end()
difference = residual - b
relative = math.sqrt(
    pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(difference)
    / pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(b))
assert relative < 1e-4, relative
print(f"root mrhs + matvec residual = {relative:.3e}")
```

The residual is recomputed independently from the returned solution; never
use the solver recurrence as the acceptance number.

The five root facades follow one uniform lifecycle — `give(...)`, `init()`,
`run()`, `end()` — and accept mutable input/output lists by reference:

| Root shortcut | Production purpose |
|---|---|
| `pyqcu.mrhs` / `pyqcu.dirac_mrhs` | shared-setup multi-RHS Legacy multigrid solve |
| `pyqcu.matvec` / `pyqcu.dirac_matvec` | full Wilson-Clover dslash, `torch`/`kupl`/`cuda` |
| `pyqcu.laplace_matvec` | 3D gauge-covariant Laplacian, three backends |
| `pyqcu.laplace_eigen` | multi-batch 3D Laplacian eigenpairs, three backends |
| `pyqcu.stout_smear` | multi-gauge stout smearing, three backends |

## Three-backend dslash with `pyqcu.matvec`

The same root facade selects Torch or the native KUPL/CUDA kernels by
`backend="torch"`, `"kupl"` or `"cuda"`; arrays must be on the matching
device.  The complete block below runs on Torch and verifies the output:

```python
import math

import pyqcu
import pyqcu.cann as torch
from pyqcu import lattice

lat = (4, 4, 4, 8)
device = torch.device("cpu")
dtype = torch.complex64
U = torch.zeros((3, 3, 4, *lat), dtype=dtype, device=device)
lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)
b = torch.randn((4, 3, *lat), dtype=dtype, device=device)
out = [torch.zeros_like(b)]
facade = pyqcu.matvec().give(
    local_fermion_out_list_in_SCxyzt=out,
    local_fermion_in_list_in_SCxyzt=[b],
    local_gauge_in_CCDxyzt=U,
    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
    matvec_batch=1, backend="torch",
    mass=0.05, csw=1.160920226, t_boundary=-1,
)
facade.init()
facade.run()
facade.end()
image = out[0]
assert tuple(image.shape) == tuple(b.shape)
assert bool(torch.isfinite(image).all())
assert pyqcu.get_norm2_in_SCXYZT_from_fermion_in_SCXYZT(image) > 0.0
print("pyqcu.matvec backend=", facade.last_report["backend"])
```

For `backend="kupl"` use CPU tensors; for `backend="cuda"` use one CUDA/DCU
device per MPI rank (for example `device=torch.device("cuda", int(os.environ["SLURM_LOCALID"]))`).
The same pattern drives `pyqcu.laplace_matvec`, `pyqcu.laplace_eigen` and
`pyqcu.stout_smear`.

## File I/O and root production helpers

PyQCU HDF5 datasets store the four spacetime axes last: gauge
`[3,3,4,X,Y,Z,T]` and fermion `[4,3,X,Y,Z,T]`.  The 87 root production helpers
cover LIME/QDP/HDF5/NPY I/O, layout conversions, parity compression, sources,
gauge slices, eigen lists, perambulators and propagators without importing a
backend:

```python
import tempfile
from pathlib import Path

import numpy as np
import pyqcu

lat = (4, 4, 4, 8)
rng = np.random.default_rng(11)
gauge = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
source = (rng.normal(size=(4, 3, *lat))
          + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    pyqcu.save_whole_gauge_in_CCDXYZT_to_hdf5_gauge_in_CCDXYZT(
        gauge, directory / "gauge.h5")
    pyqcu.save_whole_gauge_in_CCDXYZT_to_lime_gauge_in_TZYXSCC(
        gauge, directory / "gauge.lime", csw=1.160920226,
        reference_mass=-0.277)
    pyqcu.save_whole_fermion_in_SCXYZT_to_hdf5_fermion_in_SCXYZT(
        source, directory / "source.h5")
    pyqcu.save_whole_fermion_in_SCXYZT_to_npy_fermion_in_SCXYZT(
        source, directory / "source.npy")
    gauge_h5 = pyqcu.get_whole_gauge_in_CCDXYZT_from_hdf5_gauge_in_CCDXYZT(
        directory / "gauge.h5")
    gauge_lime = pyqcu.get_whole_gauge_in_CCDXYZT_from_lime_gauge_in_TZYXSCC(
        directory / "gauge.lime")
    source_h5 = pyqcu.get_whole_fermion_in_SCXYZT_from_hdf5_fermion_in_SCXYZT(
        directory / "source.h5")
    source_npy = pyqcu.get_whole_fermion_in_SCXYZT_from_npy_fermion_in_SCXYZT(
        directory / "source.npy")
    assert np.array_equal(gauge_h5, gauge)
    assert np.allclose(gauge_lime, gauge)
    assert np.array_equal(source_h5, source)
    assert np.array_equal(source_npy, source)
```

More formats and layout conversions are covered in {doc}`conversion`;
complete read/write steps and the helper index are in {doc}`production`.

## Multi-rank run

One Python process is one MPI rank and one device.  Root helpers slice and
gather rank-local blocks from a global gauge or fermion layout; run the same
program with `mpirun -np 4` and the grid becomes `2 2 1 1`:

```python
import numpy as np
from mpi4py import MPI
import pyqcu

comm = MPI.COMM_WORLD
size = comm.Get_size()
lat = (4, 4, 4, 8)
grid = (2, 2, 1, 1) if size == 4 else (1, 1, 1, 1)
rng = np.random.default_rng(23)
whole = (rng.normal(size=(3, 3, 4, *lat))
         + 1j * rng.normal(size=(3, 3, 4, *lat))).astype(np.complex128)
local = pyqcu.get_local_gauge_in_CCDxyzt_from_whole_gauge_in_CCDXYZT(
    whole, whole_lat_size=lat, grid_size=grid, comm=comm)
local_shape = tuple(lat[axis] // grid[axis] for axis in range(4))
assert tuple(local.shape) == (3, 3, 4, *local_shape)
gathered = pyqcu.get_whole_gauge_in_CCDXYZT_from_local_gauge_in_CCDxyzt(
    local, whole_lat_size=lat, grid_size=grid, comm=comm, root=0)
if comm.Get_rank() == 0:
    assert np.array_equal(gathered, whole)
coordinate = pyqcu.get_rank_coord_in_xyzt_from_rank(
    comm.Get_rank(), grid)
assert pyqcu.get_rank_from_grid_coord_in_xyzt(coordinate, grid) == comm.Get_rank()
```

With 4 ranks on a `24 x 24 x 24 x 64` global lattice use `--grid 2 2 1 1`
(local lattice `12 x 12 x 24 x 64`):

```bash
mpirun -np 4 python docs/en/guide/production.py \
  --kernel kupl-qcu --dtype c64 --gauge gauge_24x24x24x64.h5 \
  --lat 24 24 24 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \
  --tol 1e-6 --source point --output solution.h5 --report report.json
```

On CUDA/DCU each rank owns one device and passes
`--device cuda:$SLURM_LOCALID`; see {doc}`production` and {doc}`usage`
for the root rank-local slab gather pattern and MPI-IO helpers.

## Next

* {doc}`production` — complete production programs, root helper index and
  real multigrid/MRHS recipes.
* {doc}`usage` — root facade reference, layout conversion and I/O.
* {doc}`solvers` — solver selection, controls and tolerances.
* {doc}`conversion` — gauge/source/eigenvector format conversions.
* {doc}`mixed_precision` — mixed-precision recipes.
* {doc}`true_mg` — real Legacy multigrid hierarchies (level >= 2).
* {doc}`install` — native library builds and environment variables.
