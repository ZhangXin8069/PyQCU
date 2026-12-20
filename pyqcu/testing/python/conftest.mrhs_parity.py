#!/usr/bin/env python3
"""MRHS parity path (Torch Schur/MATPC): ``parity_preconditioned=True``.

Operator = Wilson-Clover parity Schur complement
``S_o = D_oo - D_oe D_ee^{-1} D_eo``. The facade performs

    b'_o = b_o - D_oe D_ee^{-1} b_e,   S_o x_o = b'_o,
    x_e  = D_ee^{-1}(b_e - D_eo x_o),

and recomputes the true residual of every RHS on the **full operator**
(``ResidualScope.FULL``) — the Schur residual is only a preconditioned
quantity and cannot serve as the convergence criterion. Contract:
``parity_preconditioned`` accepts only ``convergence_policy="per_rhs"``
(locking RHS requires per-RHS freezing).

Usage (inside the scheduler, 1 rank is enough)::

    srun --mpi=pmix --ntasks=1 python \\
        pyqcu/testing/python/conftest.mrhs_parity.py --lat 4 4 4 8 --batch 2
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(4, 4, 4, 8))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--kappa", type=float, default=0.1)
    parser.add_argument("--csw", type=float, default=1.0)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=2000)
    args = parser.parse_args(argv)

    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())

    import pyqcu.cann as torch
    from pyqcu.api.config import MRHSControl
    from pyqcu.solver._mrhs import MRHSNotSupportedError, solve_mrhs
    from pyqcu.torch import dslash
    from pyqcu.lattice import generate_gauge_field

    lattice = tuple(int(value) for value in args.lat)
    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    numpy_dtype = np.complex64 if args.dtype == "c64" else np.complex128

    gauge = torch.zeros((3, 3, 4, *lattice), dtype=dtype, device="cpu")
    gauge = generate_gauge_field(gauge, sigma=0.1, seed=17, verbose=False)
    kappa = torch.tensor([float(args.kappa)])
    clover = dslash.make_clover(
        U=gauge, kappa=kappa, csw=float(args.csw), verbose=False)
    operator = dslash.operator(
        U=gauge, clover_term=clover, kappa=kappa, support_parity=True,
        verbose=False)

    rng = np.random.default_rng(29)
    block = rng.standard_normal((args.batch, 4, 3, *lattice)).astype(
        np.dtype(numpy_dtype))
    b_batch = torch.tensor(block, dtype=dtype)

    failures = []
    report = {"lattice": list(lattice), "batch": args.batch,
              "dtype": args.dtype, "kappa": args.kappa, "csw": args.csw,
              "mpi_size": comm.Get_size()}

    # Contract: parity only with per-RHS locking.
    try:
        solve_mrhs(
            backend="torch", operator=operator, b_batch=b_batch,
            control=MRHSControl(rtol=args.rtol, atol=args.atol,
                                max_iter=10, convergence_policy="joint",
                                parity_preconditioned=True))
        failures.append("joint+parity did not raise")
    except MRHSNotSupportedError as exc:
        report["joint_parity_contract"] = str(exc)

    control = MRHSControl(
        rtol=args.rtol, atol=args.atol, max_iter=args.max_iter,
        convergence_policy="per_rhs", parity_preconditioned=True,
        block_size=int(args.batch))
    result = solve_mrhs(
        backend="torch", operator=operator, b_batch=b_batch,
        control=control, variant="diagonal", comm=comm, verbose=False)

    residuals = [float(value) for value in result.true_residual]
    thresholds = [float(value) for value in result.thresholds]
    converged = [bool(value) for value in result.converged_per_rhs]
    report.update({
        "true_residuals": residuals,
        "thresholds": thresholds,
        "iterations": [int(value) for value in result.iterations],
        "converged": converged,
        "status": "PASS" if all(converged) else "FAIL",
    })
    if not all(converged):
        failures.append(f"not converged: {residuals} vs {thresholds}")
    # The full-operator residual must also agree with a direct recomputation.
    from pyqcu.torch.tools._linalg import block_vdot
    applied = operator.matvec_batch(result.x)
    difference = applied - b_batch
    gram = block_vdot(difference, difference, comm=comm)
    reference = [float(gram[index, index].real.item()) ** 0.5
                 for index in range(args.batch)]
    report["recomputed_full_residuals"] = reference
    if any(abs(a - b) > 1e-6 * max(1.0, abs(b))
           for a, b in zip(reference, residuals)):
        failures.append("facade residual disagrees with recomputation")

    report["failures"] = failures
    report["status"] = "PASS" if not failures else "FAIL"
    if rank == 0:
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        print("MRHS_PARITY", report["status"])
    comm.Barrier()
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
