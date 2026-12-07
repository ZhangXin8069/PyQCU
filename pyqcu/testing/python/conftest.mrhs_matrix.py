#!/usr/bin/env python3
"""MRHS matrix: Torch block-Krylov driver × B × dtype × rank + native fail-closed.

The operator is the shifted free 3D Laplacian ``A = I + L`` (well conditioned,
cond ~ 13 on 8^3), so the comparison target is an independent direct solve per
right-hand side.  Two rank modes:

* ``--grid 1 1 1 1``: each rank holds the full lattice (replicated); only one
  rank is launched in practice.
* one split axis (e.g. ``2 1 1 1``): the operator is the **domain-decomposed
  native Laplacian** (``laplacian_matvec`` with the same grid) wrapped as the
  batch apply; the block inner products are global MPI reductions, so the
  solve is a genuine distributed MRHS.

Also asserts the native backends stay fail-closed: ``mrhs_capabilities``
reports ``batch_matvec=False`` and ``solve_mrhs(backend="cuda"/"kupl")`` raises
``MRHSNotSupportedError`` (never a silent loop of single-source solves).

Usage::

    srun --mpi=pmix --ntasks=2 python \\
        pyqcu/testing/python/conftest.mrhs_matrix.py --backend torch \\
        --grid 2 1 1 1 --dtype c128 --batch 4
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


class ShiftedLaplacianBatch:
    """Batch apply of ``A = I + L`` on the *local* slab (or the full lattice)."""

    def __init__(self, torch, matvec, identity_term: bool = True):
        self._torch = torch
        self._matvec = matvec
        self._identity = identity_term

    def apply_batch(self, block):
        outputs = []
        for index in range(int(block.shape[0])):
            item = block[index]
            value = self._matvec(item)
            if self._identity:
                value = value + item
            outputs.append(value)
        return self._torch.stack(outputs, dim=0)

    def apply(self, item):
        return self.apply_batch(item[None])[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch",), default="torch")
    parser.add_argument("--lat", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--grid", nargs=4, type=int, default=(1, 1, 1, 1))
    parser.add_argument("--variant", choices=("diagonal", "block", "both"),
                        default="both")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=4000)
    args = parser.parse_args(argv)

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())

    import pyqcu.cann as torch
    from pyqcu.api.config import MRHSControl
    from pyqcu.solver._mrhs import (
        MRHSNotSupportedError,
        mrhs_backend_matrix,
        mrhs_capabilities,
        solve_mrhs,
    )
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
    device = "cpu"

    # Identity gauge slab for the native Laplacian; the distributed case uses it,
    # the replicated case keeps the pure-torch reference operator.
    eye = np.eye(3, dtype=np.dtype(numpy_dtype))
    gauge_full = np.zeros((3, 3, 3, *lattice), dtype=np.dtype(numpy_dtype))
    gauge_full[...] = eye[:, :, None, None, None, None]
    gauge_local = np.ascontiguousarray(
        gauge_full[:, :, :,
                   starts[0]:starts[0] + local[0],
                   starts[1]:starts[1] + local[1],
                   starts[2]:starts[2] + local[2]])
    distributed = any(grid[axis] > 1 for axis in range(3))
    if distributed:
        gauge = torch.tensor(gauge_local, dtype=dtype).to("cuda")
        device = "cuda"

        def matvec(item):
            return laplacian_matvec(item, backend="cuda", gauge=gauge,
                                    grid=grid, dtype=dtype)
    else:
        def matvec(item):
            return laplacian_reference_matvec(
                item, boundary_phase=(1.0, 1.0, 1.0, 1.0), dtype=dtype)

    operator = ShiftedLaplacianBatch(torch, matvec)

    report = {
        "lattice": list(lattice), "grid": list(grid), "local": list(local),
        "dtype": args.dtype, "batch": args.batch, "mpi_size": size,
        "capabilities": list(mrhs_backend_matrix()),
        "fail_closed": {},
        "results": {},
    }
    failures = []

    # Native backends must stay fail-closed before any data is touched.
    for backend in ("cuda", "kupl"):
        caps = mrhs_capabilities(backend)
        probe = None
        try:
            solve_mrhs(
                backend=backend, operator=operator,
                b_batch=torch.zeros((1, 3, *local), dtype=dtype,
                                    device="cpu"),
                control=MRHSControl(rtol=args.rtol, atol=args.atol,
                                    max_iter=10),
            )
        except MRHSNotSupportedError as exc:
            probe = str(exc)
        except Exception as exc:  # noqa: BLE001 - report unexpected errors
            report["fail_closed"][backend] = {
                "status": "UNEXPECTED", "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"{backend}: unexpected {type(exc).__name__}")
            continue
        report["fail_closed"][backend] = {
            "batch_matvec": bool(caps.batch_matvec),
            "raised": probe is not None,
        }
        if caps.batch_matvec or probe is None:
            failures.append(f"{backend}: fail-closed contract violated")

    rng = np.random.default_rng(23 + rank * 7919)
    block = rng.standard_normal((args.batch, 3, *local)).astype(
        np.dtype(numpy_dtype))
    b_batch = torch.tensor(block, dtype=dtype)
    if distributed:
        b_batch = b_batch.to("cuda")

    variants = ("diagonal", "block") if args.variant == "both" else (args.variant,)
    for variant in variants:
        control = MRHSControl(rtol=args.rtol, atol=args.atol,
                              max_iter=args.max_iter,
                              block_size=int(args.batch))
        result = solve_mrhs(
            backend="torch", operator=operator, b_batch=b_batch,
            control=control, variant=variant, comm=comm, verbose=False)
        local_sq = np.linalg.norm(
            block.reshape(args.batch, -1), axis=1) ** 2
        global_sq = np.asarray(comm.allreduce(local_sq, op=MPI.SUM))
        tolerance = np.maximum(args.rtol * np.sqrt(global_sq), args.atol)
        residuals = [float(value) for value in result.true_residual]
        converged = [bool(value) for value in result.converged_per_rhs]
        entry = {
            "status": "PASS" if all(converged) else "FAIL",
            "true_residuals": residuals,
            "tolerances": [float(value) for value in tolerance],
            "iterations": [int(value) for value in result.iterations],
        }
        if not all(converged):
            failures.append(f"{variant}: not converged {residuals} vs {tolerance}")
        # Independent per-RHS reference: BiCGStab on the same operator.
        # Only for the single-rank/replicated case: the Torch BiCGStab mixes
        # local vdots with global norms, which is not a valid domain-decomposed
        # recurrence (the same split the MRHS facade documents).  The block
        # solve's own true residual is the global gate at 2 ranks.
        if size == 1:
            from pyqcu.torch.solver import bistabcg
            reference_residuals = []
            for index in range(args.batch):
                rhs = b_batch[index]
                solution = bistabcg(
                    rhs, operator.apply,
                    tol=max(args.rtol * float(np.linalg.norm(block[index])),
                            args.atol),
                    max_iter=args.max_iter, verbose=False)
                image = operator.apply(solution)
                difference = image - rhs
                reference_residuals.append(
                    math.sqrt(float((difference.real ** 2 +
                                     difference.imag ** 2).sum())))
            entry["reference_bistabcg_residuals"] = reference_residuals
        report["results"][variant] = entry

    report["status"] = "PASS" if not failures else "FAIL"
    report["failures"] = failures
    if rank == 0:
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        print("MRHS_MATRIX", report["status"])
    comm.Barrier()
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
