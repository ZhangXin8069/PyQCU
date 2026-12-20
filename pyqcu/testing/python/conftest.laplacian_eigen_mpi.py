#!/usr/bin/env python3
"""2-rank distributed Laplacian eigenpairs (native KUPL/CUDA operators).

Workflow: each rank holds one slab along x (grid=(2,1,1,1)); native
``applyLaplacianQcu`` performs the domain decomposition, and
``_laplacian_eigen_mpi`` uses Lanczos with global inner products throughout to
find the lowest ``n_conv`` Ritz pairs. Checks:

1. Eigenvalues against analytic values (U=I, periodic, 8^3): ``0`` (x3) and
   ``4*sin^2(pi/8)=0.5857864376269`` (x3);
2. After rank 0 gathers the global vectors, the residual is recomputed
   independently with the **reference operator**:
   ``||A v - λ v|| / max(|λ|,1) ≤ 1e-8``;
3. Global vectors are orthonormal.

Usage::

    srun --mpi=pmix --ntasks=2 python \\
        pyqcu/testing/python/conftest.laplacian_eigen_mpi.py --backend both \\
        --lat 8 --n-conv 6 --dtype c128 --grid 2 1 1 1
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("kupl", "cuda", "both"), default="both")
    parser.add_argument("--lat", type=int, default=8)
    parser.add_argument("--n-conv", type=int, default=6)
    parser.add_argument("--ncv", type=int, default=120)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--grid", nargs=4, type=int, default=(2, 1, 1, 1))
    args = parser.parse_args(argv)

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())

    import pyqcu.cann as torch
    from pyqcu.torch.solver._laplacian_eigen_mpi import laplacian_eigenpairs_mpi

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
        full_gauge[
            :, :, :,
            starts[0]:starts[0] + local[0],
            starts[1]:starts[1] + local[1],
            starts[2]:starts[2] + local[2],
        ])

    # Periodic boundaries: lambda(n) = 4 * sum_i sin^2(pi n_i / L); the first
    # excited level is n=(1,0,0) (three axes) with the 3 colour repeats.
    level = 4.0 * math.sin(math.pi / args.lat) ** 2
    analytic = (0.0, 0.0, 0.0, level, level, level)
    backends = ["kupl", "cuda"] if args.backend == "both" else [args.backend]

    report = {"lattice": list(lattice), "grid": list(grid), "local": list(local),
              "dtype": args.dtype, "results": {}}
    failures = []

    from pyqcu.torch.tools._laplacian import laplacian_reference_matvec

    for backend in backends:
        device = "cuda" if backend == "cuda" else "cpu"
        gauge = torch.tensor(gauge_local)
        if device == "cuda":
            gauge = gauge.to("cuda")
        try:
            evals, evecs, info = laplacian_eigenpairs_mpi(
                backend=backend,
                gauge=gauge,
                lattice=lattice,
                grid=grid,
                n_conv=args.n_conv,
                ncv=args.ncv,
                tol=1e-8,
                atol=1e-8,
                dtype=dtype,
                device=device,
                seed=7,
            )
        except Exception as exc:  # noqa: BLE001 - report, never hide
            report["results"][backend] = {
                "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"{backend}: {exc}")
            continue

        gathered = comm.gather(
            [vector.detach().cpu().numpy() for vector in evecs], root=0)
        entry = {
            "status": "PASS",
            "evals": [float(value) for value in evals],
            "info_status": info.get("status"),
            "lanczos_steps": info.get("lanczos_steps"),
            "matvecs": info.get("matvecs"),
        }
        split_axes = [axis for axis in range(3) if grid[axis] > 1]
        if rank == 0:
            if len(split_axes) > 1:
                raise SystemExit(
                    "comparison gather supports at most one split axis, "
                    f"got grid {grid}")
            axis = 1 + split_axes[0] if split_axes else 0
            full_vectors = [
                (np.concatenate([part[index] for part in gathered], axis=axis)
                 if split_axes else np.asarray(gathered[0][index]))
                for index in range(len(evals))
            ]
            residuals = []
            for value, vector in zip(evals, full_vectors):
                tensor = torch.tensor(vector)
                image = laplacian_reference_matvec(
                    tensor, boundary_phase=(1.0, 1.0, 1.0, 1.0), dtype=dtype)
                difference = image - float(value) * tensor
                residual = math.sqrt(
                    float((difference.real ** 2 + difference.imag ** 2).sum())) \
                    / max(abs(float(value)), 1.0)
                residuals.append(residual)
            gram = np.zeros((len(full_vectors), len(full_vectors)), dtype=np.complex128)
            for i, left in enumerate(full_vectors):
                for j, right in enumerate(full_vectors):
                    gram[i, j] = complex(np.vdot(left, right))
            ortho = float(np.abs(gram - np.eye(len(full_vectors))).max())
            analytic_error = max(
                abs(value - expected) for value, expected in zip(evals, analytic))
            entry.update({
                "residuals_reference_operator": residuals,
                "max_residual": max(residuals),
                "orthonormality_error": ortho,
                "analytic_spectrum_error": analytic_error,
            })
            if max(residuals) > 1e-8:
                failures.append(
                    f"{backend}: reference residual {max(residuals):.3e} > 1e-8")
            if ortho > 1e-8:
                failures.append(f"{backend}: orthonormality {ortho:.3e} > 1e-8")
            if analytic_error > 1e-8:
                failures.append(
                    f"{backend}: analytic spectrum error {analytic_error:.3e} > 1e-8")
        report["results"][backend] = entry

    report["status"] = "PASS" if not failures else "FAIL"
    report["failures"] = failures
    if rank == 0:
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        print("LAPLACIAN_EIGEN_MPI", report["status"])
    comm.Barrier()
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
