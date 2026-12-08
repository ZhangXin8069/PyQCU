#!/usr/bin/env python3
"""PyQCU multi-right-hand-side (MRHS) production sample.

One gauge field, one operator setup, and ``--batch B`` right-hand sides.  This
is the companion to ``production.py`` for the MRHS part of the user guide.

The demonstrated strategy is **shared setup** through
:func:`pyqcu.solver.solve_mrhs_shared` -- the operator (Torch Clover) or the
native runtime/Clover/linear operator is built once and reused by every
right-hand side.  The baseline rebuilds that setup for each source.  This is
the same build-once/solve-many strategy as QUDA ``invertMultiSrc``.

For a true batched recurrence on Torch, :func:`pyqcu.solver.solve_mrhs`
(``block_bicgstab``) is also public.  It is not the default here because a
batched dslash contraction performs ``B`` times the flops and the block
recurrence can be slower than the shared-setup route on a CPU; the shared
setup removes work instead of only saving collectives.

Every residual below is recomputed by an independent Torch Wilson-Clover
operator; the solver recurrence residual is never used as the convergence
claim.

Run one process (one rank); use ``production.py`` for MPI production runs::

    python mrhs.py --kernel torch-qcu --batch 4 --lat 4 4 4 8 \
        --mass 0.05 --csw 1.160920226 --tol 1e-6 \
        --source laplace-eigen --dtype c64 \
        --output mrhs_solution.h5 --report mrhs_report.json

    python mrhs.py --kernel kupl-qcu --batch 4 --lat 8 8 8 16 \
        --mass 0.05 --csw 1.160920226 --tol 1e-6 \
        --source random --dtype c128
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

import pyqcu.cann as torch
from pyqcu import tools
from pyqcu.api import BiCGStabControl, MRHSControl
from pyqcu.solver import Krylov, solve_mrhs_shared
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import bistabcg

KERNELS = ("cuda-qcu", "kupl-qcu", "torch-qcu")
DEFAULT_LAT = (4, 4, 4, 8)
DEFAULT_MASS = 0.05
DEFAULT_CSW = 1.160920226
DEFAULT_TOL = 1.0e-6
DEFAULT_PHASE = (1, 1, 1, -1)


def log(message: str) -> None:
    print(f"PYQCU::GUIDE::MRHS: {message}", flush=True)


def _dtype(name):
    return torch.complex64 if name == "c64" else torch.complex128


def _relative_residual(operator, solution, source):
    difference = operator.matvec(solution) - source
    return float(tools.norm(difference) / tools.norm(source))


def _random_gauge(lat, seed):
    gauge = torch.zeros((3, 3, 4, *lat), dtype=torch.complex128,
                        device="cpu")
    from pyqcu import lattice

    lattice.generate_gauge_field(gauge, sigma=0.12, seed=int(seed),
                                 verbose=False)
    return gauge


def _laplace_source(lat, dtype, seed):
    """One [4,3,X,Y,Z,T] source from the lowest 3D Laplace eigenvector."""
    from pyqcu.torch.solver import laplacian_eigenpairs

    _, vectors, _ = laplacian_eigenpairs(
        n_conv=1, ncv=32, tol=1.0e-6, atol=1.0e-6, spectrum="lowest",
        lattice=(int(lat[0]), int(lat[1]), int(lat[2])),
        dtype=torch.complex128, device="cpu", seed=int(seed),
        mpi_mode="replicated", verbose=False)
    vector = np.asarray(vectors[0].detach().cpu().numpy())
    full = np.repeat(vector[None, ...], 4, axis=0)[..., None]
    full = np.repeat(full, int(lat[3]), axis=-1)
    return full / max(float(np.linalg.norm(full)), 1e-300)


def _sources(args, lat, dtype):
    sources = []
    np_dtype = np.complex64 if args.dtype == "c64" else np.complex128
    for index in range(int(args.batch)):
        seed = int(args.seed) + 100 * index
        if args.source == "laplace-eigen":
            array = _laplace_source(lat, args.dtype, seed)
        else:
            rng = np.random.default_rng(seed)
            array = (rng.normal(size=(4, 3, *lat))
                     + 1j * rng.normal(size=(4, 3, *lat)))
        array = np.ascontiguousarray(array, dtype=np_dtype)
        sources.append(torch.as_tensor(array, dtype=dtype))
    return sources


def _torch_operator(args, gauge):
    """Operator on the already stout-smeared gauge (built once per call)."""
    kappa = 1.0 / (2.0 * float(args.mass) + 8.0)
    u_0 = torch.tensor([1.0], dtype=torch.float64, device=gauge.device)
    clover = dslash.make_clover(
        gauge, kappa=float(kappa), u_0=u_0, csw=float(args.csw))
    operator = dslash.operator(
        U=gauge, clover_term=clover, kappa=float(kappa), u_0=u_0,
        boundary_phase=tuple(args.boundary_phase), verbose=False)
    return operator


def _torch_mrhs(args, sources):
    batch = torch.stack(sources, dim=0)
    control = MRHSControl(rtol=float(args.tol), max_iter=int(args.max_iter),
                          block_size=int(args.batch))

    def setup_operator():
        return _torch_operator(args, args._gauge)

    tick = time.perf_counter()
    operator = setup_operator()
    setup_seconds = time.perf_counter() - tick
    context = {"operator": operator, "last_iterations": 0}

    def shared_solve(ctx, rhs):
        history = []
        solution = bistabcg(
            b=rhs, matvec=ctx["operator"].matvec, tol=float(args.tol),
            max_iter=int(args.max_iter), x0=torch.zeros_like(rhs),
            if_rtol=True, verbose=False, history=history)
        ctx["last_iterations"] = max(0, len(history) - 1)
        return solution

    tick = time.perf_counter()
    shared = solve_mrhs_shared(
        backend="torch",
        setup=lambda: context,
        solve=shared_solve,
        apply=lambda ctx, field: ctx["operator"].matvec(field),
        b_batch=batch,
        control=control,
        iterations=lambda ctx, index: int(ctx["last_iterations"]),
        norm=lambda field: float(tools.norm(field)),
    )
    shared_seconds = time.perf_counter() - tick
    shared_solutions = list(shared.x)

    tick = time.perf_counter()
    sequential_solutions = []
    sequential_rows = []
    for index, source in enumerate(sources):
        fresh = setup_operator()
        history = []
        solution = bistabcg(
            b=source, matvec=fresh.matvec, tol=float(args.tol),
            max_iter=int(args.max_iter), x0=torch.zeros_like(source),
            if_rtol=True, verbose=False, history=history)
        sequential_solutions.append(solution)
        sequential_rows.append({
            "rhs": index,
            "residual": _relative_residual(fresh, solution, source),
            "iterations": max(0, len(history) - 1),
        })
    sequential_seconds = time.perf_counter() - tick

    shared_rows = [
        {"rhs": index,
         "residual": float(shared.relative_true_residual[index]),
         "iterations": int(shared.iterations[index])}
        for index in range(int(args.batch))
    ]
    max_difference = max(
        _relative_difference(a, b)
        for a, b in zip(shared_solutions, sequential_solutions))
    shared_total = setup_seconds + shared_seconds
    return {
        "strategy": "shared_setup_vs_fresh_setup",
        "setup_seconds": setup_seconds,
        "shared_total_seconds": shared_total,
        "sequential_total_seconds": sequential_seconds,
        "speedup": (sequential_seconds / shared_total
                    if shared_total > 0 else None),
        "shared_per_rhs": shared_rows,
        "sequential_per_rhs": sequential_rows,
        "max_shared_vs_fresh_solution_difference": max_difference,
        "converged": bool(shared.converged),
        "solution": torch.stack(shared_solutions, dim=0),
    }


def _relative_difference(a, b):
    difference = a - b
    return float(tools.norm(difference) / max(float(tools.norm(b)), 1e-300))


def _native_context(args, gauge):
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.cuda.linear_operator import CudaLinearOperator
    from pyqcu.kupl.linear_operator import KuplLinearOperator

    dtype = _dtype(args.dtype)
    device = torch.device(args.device)
    qcu_module = None
    if args.kernel == "kupl-qcu":
        from pyqcu.kupl import qcu as qcu_module

    runtime = QcuRuntime.from_lattice(
        tuple(args.lat), mass=float(args.mass), csw=float(args.csw),
        atol=float(args.tol), dtype=dtype, device=device,
        plan=define._SET_PLAN1_, max_iter=int(args.max_iter),
        seed=int(args.seed), qcu_module=qcu_module)
    runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
        tools.encode_boundary_phase(tuple(args.boundary_phase)))
    gauge_parity = tools.oooxyzt2poooxyzt(gauge).contiguous()
    even, even_inv = runtime.make_clover(
        gauge_parity, with_inverse=True, parity=0)
    odd, odd_inv = runtime.make_clover(
        gauge_parity, with_inverse=True, parity=1)
    runtime.configure(plan=define._SET_PLAN1_, parity=1)
    operator_type = (KuplLinearOperator if args.kernel == "kupl-qcu"
                     else CudaLinearOperator)
    backend = "kupl" if args.kernel == "kupl-qcu" else "cuda"
    native_operator = operator_type(
        runtime=runtime, gauge=gauge_parity, parity=1,
        clover=(even, odd, even_inv, odd_inv))
    return {
        "runtime": runtime,
        "operator": native_operator,
        "backend": backend,
        "last_iterations": 0,
    }


def _native_solve(args, context, source):
    source_parity = tools.oooxyzt2poooxyzt(source).contiguous()
    result = Krylov(
        backend=context["backend"], method="bicgstab",
        operator=context["operator"],
        control=BiCGStabControl(rtol=float(args.tol),
                                max_iter=int(args.max_iter)),
    ).solve_result(source_parity)
    context["last_iterations"] = int(result.krylov_iterations or 0)
    return tools.poooxyzt2oooxyzt(result.x).contiguous()


def _native_mrhs(args, sources):
    gauge = args._gauge
    full_operator = _torch_operator(args, gauge)

    tick = time.perf_counter()
    context = _native_context(args, gauge)
    setup_seconds = time.perf_counter() - tick

    shared = solve_mrhs_shared(
        backend=("kupl" if args.kernel == "kupl-qcu" else "cuda"),
        setup=lambda: context,
        solve=lambda ctx, rhs: _native_solve(args, ctx, rhs),
        apply=lambda ctx, field: full_operator.matvec(field),
        b_batch=torch.stack(sources, dim=0),
        control=MRHSControl(rtol=float(args.tol),
                            max_iter=int(args.max_iter),
                            block_size=int(args.batch)),
        iterations=lambda ctx, index: int(ctx["last_iterations"]),
        norm=lambda field: float(tools.norm(field)),
    )
    shared_total = setup_seconds + float(
        shared.diagnostics.get("total_seconds", 0.0))

    tick = time.perf_counter()
    sequential_rows = []
    sequential_solutions = []
    for index, source in enumerate(sources):
        fresh = _native_context(args, gauge)
        solution = _native_solve(args, fresh, source)
        sequential_solutions.append(solution)
        sequential_rows.append({
            "rhs": index,
            "residual": _relative_residual(full_operator, solution, source),
            "iterations": int(fresh["last_iterations"]),
        })
    sequential_total = time.perf_counter() - tick

    shared_solutions = list(shared.x)
    max_difference = max(
        _relative_difference(a, b)
        for a, b in zip(shared_solutions, sequential_solutions))
    return {
        "strategy": "shared_setup_vs_fresh_setup",
        "setup_seconds": setup_seconds,
        "shared_total_seconds": shared_total,
        "sequential_total_seconds": sequential_total,
        "speedup": (sequential_total / shared_total
                    if shared_total and shared_total > 0 else None),
        "shared_per_rhs": [
            {"rhs": index,
             "residual": float(shared.relative_true_residual[index]),
             "iterations": int(shared.iterations[index])}
            for index in range(int(args.batch))
        ],
        "sequential_per_rhs": sequential_rows,
        "max_shared_vs_fresh_solution_difference": max_difference,
        "converged": bool(shared.converged),
        "solution": torch.stack(shared_solutions, dim=0),
    }


def _write_batch_solution(path, solution, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with h5py.File(partial, "w") as handle:
        dataset = handle.create_dataset(
            "data", data=solution.detach().cpu().numpy())
        for key, value in metadata.items():
            dataset.attrs[key] = value
    os.replace(partial, path)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=KERNELS, default="torch-qcu")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--device", default=None,
                        help="cpu for torch-qcu/kupl-qcu, cuda[:N] for cuda-qcu")
    parser.add_argument("--gauge", default=None,
                        help="HDF5 gauge [3,3,4,X,Y,Z,T]; omitted generates one")
    parser.add_argument("--lat", nargs=4, type=int, default=list(DEFAULT_LAT))
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
    parser.add_argument("--csw", type=float, default=DEFAULT_CSW)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=4,
                        help="number of right-hand sides B")
    parser.add_argument("--source", choices=("random", "laplace-eigen"),
                        default="laplace-eigen")
    parser.add_argument("--boundary-phase", nargs=4, type=int,
                        default=list(DEFAULT_PHASE))
    parser.add_argument("--stout-nstep", type=int, default=1)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="mrhs_solution.h5")
    parser.add_argument("--report", default="mrhs_report.json")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if int(args.batch) < 1:
        raise SystemExit("--batch must be positive")
    if args.kernel == "kupl-qcu" and args.device is None:
        args.device = "cpu"
    if args.kernel == "cuda-qcu" and args.device is None:
        args.device = "cuda:0"
    if args.device is None:
        args.device = "cpu"
    if args.kernel == "kupl-qcu" and not str(args.device).startswith("cpu"):
        raise SystemExit("kupl-qcu runs on CPU")
    if args.kernel == "cuda-qcu" and not str(args.device).startswith("cuda"):
        raise SystemExit("cuda-qcu needs --device cuda[:N]")

    lat = tuple(int(value) for value in args.lat)
    dtype = _dtype(args.dtype)
    if args.gauge:
        with h5py.File(args.gauge, "r") as handle:
            gauge = torch.as_tensor(np.asarray(handle["data"][...]), dtype=dtype)
        if tuple(gauge.shape[-4:]) != lat:
            raise SystemExit(
                f"gauge lattice {tuple(gauge.shape[-4:])} != --lat {lat}")
    else:
        gauge = _random_gauge(lat, args.seed).to(dtype)
    if int(args.stout_nstep) > 0:
        gauge = smear.stout_smear(
            gauge, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
            support_parallel=False, dir_ignore=4)
    if str(args.device).startswith("cuda"):
        gauge = gauge.to(torch.device(args.device))
    args._gauge = gauge

    sources = _sources(args, lat, dtype)
    if str(args.device).startswith("cuda"):
        device = torch.device(args.device)
        sources = [source.to(device) for source in sources]
    started = time.perf_counter()
    if args.kernel == "torch-qcu":
        result = _torch_mrhs(args, sources)
    else:
        result = _native_mrhs(args, sources)
    total_seconds = time.perf_counter() - started

    solution = result.pop("solution")
    _write_batch_solution(args.output, solution, {
        "kernel": args.kernel, "batch": int(args.batch),
        "dtype": args.dtype, "mass": float(args.mass),
        "csw": float(args.csw), "tol": float(args.tol),
        "lattice": list(lat), "layout": "[batch,spin,color,x,y,z,t]",
        "source": args.source,
    })
    payload = {
        "kernel": args.kernel,
        "dtype": args.dtype,
        "device": str(args.device),
        "lattice": list(lat),
        "mass": float(args.mass),
        "csw": float(args.csw),
        "kappa": 1.0 / (2.0 * float(args.mass) + 8.0),
        "tol": float(args.tol),
        "max_iter": int(args.max_iter),
        "batch": int(args.batch),
        "source": args.source,
        "boundary_phase": list(args.boundary_phase),
        "stout_nstep": int(args.stout_nstep),
        **result,
        "total_seconds": total_seconds,
        "output": str(args.output),
        "residual_definition": "||D x_i - b_i|| / ||b_i|| (independent Torch operator)",
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    log(f"kernel={args.kernel} batch={args.batch} strategy={payload['strategy']} "
        f"speedup={payload.get('speedup')}")
    log(f"wrote {args.output} and {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
