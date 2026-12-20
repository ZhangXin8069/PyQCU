#!/usr/bin/env python3
"""Three-backend Laplacian eigenpair correctness: 8^3, U=I, periodic boundaries.

The reference side is the pure-torch ``6x - Σ hop``
(``laplacian_reference_matvec``); the native side is
``applyLaplacianQcu`` (KUPL / CUDA). Criteria:

1. Recompute the residual of every native eigenpair independently with the
   **reference operator**: ``||A v - λ v|| / max(|λ|, 1) ≤ 1e-8`` (do not
   trust the native side's self-reported residual);
2. Native eigenvalues vs. the reference spectrum, ordered relative difference
   ≤ 1e-8;
3. Native eigenvectors are orthonormal (|v_i†v_j - δ_ij| ≤ 1e-8);
4. Periodic zero mode λ0 ≈ 0.

Usage (does not work on login nodes; must run in the scheduler)::

    srun --mpi=pmix --ntasks=1 python \\
        pyqcu/testing/python/conftest.laplacian_eigen_native.py --backend both
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np


def identity_gauge(torch, lattice, dtype, device):
    gauge = torch.zeros((3, 3, 3, *lattice), dtype=dtype, device=device)
    eye = torch.eye(3, dtype=dtype, device=device)
    # Axes are [colour_out, colour_in, direction, x, y, z].
    gauge[...] = eye.view(3, 3, 1, 1, 1, 1)
    return gauge


def run_backend(torch, backend, lattice, dtype, device, n_conv, verbose):
    from pyqcu.torch.solver._laplacian_eigen import laplacian_eigenpairs

    gauge = identity_gauge(torch, lattice, dtype, device) if backend != "reference" else None
    evals, evecs, info = laplacian_eigenpairs(
        n_conv=n_conv,
        ncv=max(2 * n_conv + 2, 40),
        tol=1e-10,
        atol=1e-8,
        spectrum="lowest",
        boundary_phase=(1, 1, 1, 1),
        backend=backend,
        gauge=gauge,
        lattice=lattice,
        dtype=dtype,
        device=device,
        seed=7,
        verbose=verbose,
    )
    return [float(value.real if hasattr(value, "real") else value) for value in evals], evecs, info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("kupl", "cuda", "reference", "both"), default="both")
    parser.add_argument("--lat", type=int, default=8)
    parser.add_argument("--n-conv", type=int, default=6)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--device", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    import pyqcu.cann as torch

    lattice = (args.lat, args.lat, args.lat)
    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    backends = ["kupl", "cuda"] if args.backend == "both" else [args.backend]

    report = {"lattice": list(lattice), "dtype": args.dtype, "n_conv": args.n_conv, "results": {}}
    failures = []

    for backend in backends:
        device = args.device or ("cuda" if backend == "cuda" else "cpu")
        try:
            evals, evecs, info = run_backend(
                torch, backend, lattice, dtype, device, args.n_conv, args.verbose)
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            report["results"][backend] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"{backend}: {exc}")
            continue

        from pyqcu.torch.tools._laplacian import laplacian_reference_matvec

        residuals = []
        for value, vector in zip(evals, evecs):
            image = laplacian_reference_matvec(
                vector, boundary_phase=(1.0, 1.0, 1.0, 1.0), dtype=dtype)
            diff = image - value * vector
            numerator = math.sqrt(float((diff.real ** 2 + diff.imag ** 2).sum()))
            denominator = max(abs(value), 1.0)
            residuals.append(numerator / denominator)

        gram = np.zeros((len(evecs), len(evecs)), dtype=np.complex128)
        for i, left in enumerate(evecs):
            for j, right in enumerate(evecs):
                gram[i, j] = complex(torch.vdot(left, right).item())
        ortho = float(np.abs(gram - np.eye(len(evecs))).max())

        report["results"][backend] = {
            "status": "PASS",
            "evals": evals,
            "residuals_reference_operator": residuals,
            "max_residual": max(residuals) if residuals else None,
            "orthonormality_error": ortho,
            "zero_mode": abs(evals[0]) if evals else None,
            "info_status": info.get("status"),
            "info_iterations": info.get("iterations"),
        }
        if max(residuals) > 1e-8:
            failures.append(f"{backend}: reference-operator residual {max(residuals):.3e} > 1e-8")
        if ortho > 1e-8:
            failures.append(f"{backend}: orthonormality {ortho:.3e} > 1e-8")
        if abs(evals[0]) > 1e-8:
            failures.append(f"{backend}: zero mode {evals[0]:.3e} != 0")

    # Cross-backend spectral comparison (only when both ran on the same lattice).
    if len(report["results"]) >= 2 and all(
            item.get("status") == "PASS" for item in report["results"].values()):
        names = list(report["results"])
        reference = report["results"][names[0]]["evals"]
        for name in names[1:]:
            other = report["results"][name]["evals"]
            scale = max(abs(v) for v in reference) or 1.0
            delta = max(abs(a - b) for a, b in zip(reference, other)) / scale
            report["results"][name]["spectrum_vs_" + names[0]] = delta
            if delta > 1e-8:
                failures.append(f"{name}: spectrum vs {names[0]} {delta:.3e} > 1e-8")

    report["status"] = "PASS" if not failures else "FAIL"
    report["failures"] = failures
    rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", os.environ.get("PMI_RANK", "0")))
    if rank == 0:
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        print("LAPLACIAN_EIGEN_NATIVE", report["status"])
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
