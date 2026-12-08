#!/usr/bin/env python3
"""G16 regression: CUDA stout multi-rank ghost-patch vs serial CUDA.

Run with ``srun --mpi=pmix --ntasks=2`` (one process per rank; each rank owns
one device via ``SLURM_LOCALID``).  Every rank builds the same global gauge,
computes the serial CUDA reference on the whole lattice, slices its local
slab, runs ``stout_smear(..., support_parallel=True)`` and gathers.  Rank 0
asserts the assembled patch result is **bitwise** identical to the serial
reference (the patch keeps two ghost layers, so the kept sites use exactly the
same links and kernel).

The current multi-rank path replicates the global gauge on every rank; this is
a correctness-first step, not the final production halo implementation.
"""
from __future__ import annotations

import os

import numpy as np
import torch
from mpi4py import MPI

_local_id = int(os.environ.get("SLURM_LOCALID", "0"))
os.environ["PYQCU_MPI_DEVICE_ID"] = str(_local_id)

from pyqcu import lattice, tools  # noqa: E402
from pyqcu.cuda import stout  # noqa: E402


def main() -> None:
    torch.cuda.set_device(_local_id)
    dtype_name = os.environ.get("G16_DTYPE", "c64").strip().lower()
    if dtype_name not in ("c64", "c128"):
        raise ValueError(f"G16_DTYPE must be c64 or c128, got {dtype_name!r}")
    torch_dtype = torch.complex64 if dtype_name == "c64" else torch.complex128
    numpy_dtype = np.complex64 if dtype_name == "c64" else np.complex128
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    lat = (8, 8, 8, 16)
    grid = tuple(int(value) for value in tools.give_grid_size())
    assert int(np.prod(grid)) == size, (grid, size)
    local = tuple(lat[axis] // grid[axis] for axis in range(4))
    coordinate = tuple(int(value) for value in tools.give_grid_index(rank))
    starts = tuple(coordinate[axis] * local[axis] for axis in range(4))

    U = torch.zeros((3, 3, 4, *lat), dtype=torch_dtype)
    lattice.generate_gauge_field(U, sigma=0.1, seed=7, verbose=False)

    slab = U[..., starts[0]:starts[0] + local[0],
             starts[1]:starts[1] + local[1],
             starts[2]:starts[2] + local[2],
             starts[3]:starts[3] + local[3]].contiguous().to("cuda")
    for nstep, dir_ignore in ((1, 4), (2, 4), (1, 0)):
        # Both ranks compute the same serial reference before any collective.
        reference = stout._smear_serial(
            U.to("cuda"), nstep=nstep, rho=0.125, dir_ignore=dir_ignore,
            staple_convention="quda").cpu().numpy()
        patched = stout.stout_smear(
            slab, nstep=nstep, rho=0.125, dir_ignore=dir_ignore,
            support_parallel=True).cpu().numpy()
        parts = comm.gather(patched, root=0)
        if rank != 0:
            continue
        assembled = np.zeros((3, 3, 4, *lat), dtype=numpy_dtype)
        for other, part in enumerate(parts):
            other_coordinate = tuple(
                int(value) for value in tools.give_grid_index(other))
            other_starts = tuple(
                other_coordinate[axis] * local[axis] for axis in range(4))
            assembled[..., other_starts[0]:other_starts[0] + local[0],
                      other_starts[1]:other_starts[1] + local[1],
                      other_starts[2]:other_starts[2] + local[2],
                      other_starts[3]:other_starts[3] + local[3]] = part
        difference = float(np.abs(assembled - reference).max())
        print(f"nstep={nstep} dir_ignore={dir_ignore} "
              f"patch_vs_serial_max={difference:.3e}", flush=True)
        assert difference == 0.0, difference
    if rank == 0:
        print("STOUT_MULTI_RANK_CONTRACTS PASS", flush=True)


if __name__ == "__main__":
    main()
