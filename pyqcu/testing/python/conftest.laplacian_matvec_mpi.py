#!/usr/bin/env python3
"""2-rank native Laplacian matvec isolation test (KUPL/CUDA).

Single ``laplacian_matvec``: a local random vector ``[3, Lx/gx, Ly, Lz]`` is
passed through the domain-decomposed operator and gathered on rank 0, where
the result is compared with the pure-torch reference operator (U=I, periodic)
on the same global vector. Used to localize failures of "distributed
eigen-solves" to the operator layer or the Krylov layer.

Usage::

    srun --mpi=pmix --ntasks=2 python \\
        pyqcu/testing/python/conftest.laplacian_matvec_mpi.py --backend kupl
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("kupl", "cuda", "both"), default="both")
    parser.add_argument("--lat", type=int, default=8)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--grid", nargs=4, type=int, default=(2, 1, 1, 1))
    args = parser.parse_args(argv)

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())

    import pyqcu.cann as torch
    from pyqcu.torch.tools._laplacian import (
        laplacian_matvec,
        laplacian_reference_matvec,
    )

    lattice = (args.lat, args.lat, args.lat)
    grid = tuple(int(value) for value in args.grid)
    if int(np.prod(grid)) != size:
        raise SystemExit(f"grid {grid} product != MPI size {size}")
    coordinate = tuple(int(value) for value in np.unravel_index(rank, grid, order="C"))
    local = tuple(lattice[axis] // grid[axis] for axis in range(3))
    starts = tuple(coordinate[axis] * local[axis] for axis in range(3))
    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    numpy_dtype = np.complex64 if args.dtype == "c64" else np.complex128

    eye = np.eye(3, dtype=np.dtype(numpy_dtype))
    full_gauge = np.zeros((3, 3, 3, *lattice), dtype=np.dtype(numpy_dtype))
    full_gauge[...] = eye[:, :, None, None, None, None]
    gauge_local = np.ascontiguousarray(
        full_gauge[:, :, :,
                   starts[0]:starts[0] + local[0],
                   starts[1]:starts[1] + local[1],
                   starts[2]:starts[2] + local[2]])

    rng = np.random.default_rng(11 + rank * 7919)
    x_local = rng.standard_normal((3, *local)).astype(np.dtype(numpy_dtype))

    backends = ["kupl", "cuda"] if args.backend == "both" else [args.backend]
    report = {"lattice": list(lattice), "grid": list(grid), "local": list(local),
              "dtype": args.dtype, "results": {}}
    failures = []

    for backend in backends:
        device = "cuda" if backend == "cuda" else "cpu"
        gauge = torch.tensor(gauge_local)
        source = torch.tensor(x_local)
        if device == "cuda":
            gauge = gauge.to("cuda")
            source = source.to("cuda")
        try:
            image = laplacian_matvec(
                source, backend=backend, gauge=gauge, grid=grid, dtype=dtype)
            image_local = image.detach().cpu().numpy()
        except Exception as exc:  # noqa: BLE001 - report, never hide
            report["results"][backend] = {
                "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"{backend}: {exc}")
            continue

        gathered_x = comm.gather(x_local, root=0)
        gathered_y = comm.gather(image_local, root=0)
        entry = {"status": "PASS"}
        split_axes = [axis for axis in range(3) if grid[axis] > 1]
        if rank == 0:
            if len(split_axes) > 1:
                raise SystemExit(
                    "comparison gather supports at most one split axis, "
                    f"got grid {grid}")
            axis = 1 + split_axes[0] if split_axes else 0
            full_x = (np.concatenate(gathered_x, axis=axis)
                      if split_axes else np.asarray(gathered_x[0]))
            full_y = (np.concatenate(gathered_y, axis=axis)
                      if split_axes else np.asarray(gathered_y[0]))
            reference = laplacian_reference_matvec(
                torch.tensor(full_x), boundary_phase=(1.0, 1.0, 1.0, 1.0),
                dtype=dtype)
            reference_np = reference.numpy() if hasattr(reference, "numpy") else np.asarray(reference)
            difference = full_y - reference_np
            scale = max(float(np.sqrt((np.abs(full_x) ** 2).sum())), 1.0)
            relative = float(np.sqrt((np.abs(difference) ** 2).sum())) / scale
            entry.update({
                "relative_error": relative,
                "max_abs_error": float(np.abs(difference).max()),
            })
            if relative > 1e-6:
                failures.append(f"{backend}: matvec relative error {relative:.3e} > 1e-6")
        report["results"][backend] = entry

    report["status"] = "PASS" if not failures else "FAIL"
    report["failures"] = failures
    if rank == 0:
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        print("LAPLACIAN_MATVEC_MPI", report["status"])
    comm.Barrier()
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
