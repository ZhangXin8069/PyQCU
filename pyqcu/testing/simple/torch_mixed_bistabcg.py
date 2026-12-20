#!/usr/bin/env python3
"""Torch reliable-update mixed-precision BiCGStab benchmark (G40).

Runs the same Clover operator in two precision layouts:

* full ``complex128`` ``bistabcg`` (the reference);
* ``mixed_bistabcg``: a ``complex64`` sloppy recurrence with a
  ``complex128`` true-residual refresh every ``--chunk`` iterations and a
  high-precision hand-over near the ``complex64`` floor.

Both solutions are checked with the ``complex128`` operator, so the reported
residual is independent of the recurrence.  Wall times exclude operator
construction unless ``--include-setup`` is given.

Example::

    python pyqcu/testing/simple/torch_mixed_bistabcg.py \
        --lat 8 8 8 16 --device cuda:0 --chunk 70 --repeat 3 \
        --json-out data/tmp/torch-mixed-8x8x8x16.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time

import torch

from pyqcu import lattice
from pyqcu.torch import dslash, smear
from pyqcu.torch.solver import bistabcg, mixed_bistabcg
from pyqcu.testing.simple._common import read_h5, write_h5


def _relative_residual(operator, x, b):
    difference = operator.matvec(x) - b
    numerator = math.sqrt(float((difference.real ** 2
                                 + difference.imag ** 2).sum()))
    denominator = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))
    return numerator / max(denominator, 1e-300)


def _median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _sync(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=0.1)
    parser.add_argument("--csw", type=float, default=1.160587196)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128",
                        help="problem precision: c128 runs the mixed/full "
                             "pair; c64 runs a single-precision full solve "
                             "(used by solver_tune for --dtype c64)")
    parser.add_argument("--full-only", action="store_true",
                        help="run only the high-precision full BiCGStab "
                             "(skip the mixed baseline)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--source-seed", type=int, default=7)
    parser.add_argument("--gauge-file", default="",
                        help="QCU full-site gauge HDF5 [3,3,4,x,y,z,t]")
    parser.add_argument("--source-file", default="",
                        help="QCU full-site fermion HDF5 [4,3,x,y,z,t]")
    parser.add_argument("--stout", type=int, default=0,
                        help="stout smearing steps (0 keeps the random gauge)")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-already-applied", action="store_true",
                        help="input gauge is already stout-smeared; record "
                             "metadata but do not smear again")
    parser.add_argument("--t-boundary", type=int, default=1,
                        help="time boundary phase (+1 periodic, -1 anti)")
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--solution-out", default="",
                        help="write the mixed solution as QCU HDF5 "
                             "[4,3,x,y,z,t] for cross-end comparison")
    parser.add_argument("--high-solution-out", default="",
                        help="write the full-c128 solution for comparison")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    lat = tuple(int(value) for value in args.lat)
    phase = (1, 1, 1, -1 if int(args.t_boundary) < 0 else 1)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    if args.dtype == "c64":
        dtype_high = torch.complex64
        dtype_low = torch.complex64
    else:
        dtype_high = torch.complex128
        dtype_low = torch.complex64
    device = torch.device(args.device)

    if args.gauge_file:
        gauge = torch.from_numpy(read_h5(args.gauge_file)).to(dtype_high)
        if tuple(gauge.shape[-4:]) != lat:
            raise ValueError(
                f"gauge lattice {tuple(gauge.shape[-4:])} does not match "
                f"--lat {lat}")
    else:
        torch.manual_seed(args.seed)
        gauge = torch.zeros([3, 3, 4, *lat], dtype=dtype_high)
        lattice.generate_gauge_field(gauge, sigma=0.12, seed=args.seed,
                                     verbose=False)
    if args.stout and not args.stout_already_applied:
        gauge = smear.stout_smear(gauge, nstep=int(args.stout),
                                  rho=float(args.stout_rho),
                                  support_parallel=False, dir_ignore=4)
    gauge = gauge.to(device).contiguous()
    if args.source_file:
        source = torch.from_numpy(read_h5(args.source_file)).to(dtype_high)
        if tuple(source.shape[-4:]) != lat:
            raise ValueError(
                f"source lattice {tuple(source.shape[-4:])} does not match "
                f"--lat {lat}")
    else:
        generator = torch.Generator(device="cpu").manual_seed(args.source_seed)
        source = torch.randn([4, 3, *lat], dtype=dtype_high,
                             generator=generator)
    source = source / torch.linalg.vector_norm(source)
    source = source.to(device).contiguous()

    gauge_digest = hashlib.sha256(
        gauge.detach().to("cpu").numpy().tobytes()).hexdigest()

    operators = {}
    build_times = {}

    def build(dtype):
        cached = operators.get(dtype)
        if cached is not None:
            return cached
        start = time.perf_counter()
        field = gauge.to(dtype)
        clover = dslash.make_clover(
            field, kappa=float(kappa),
            u_0=torch.ones(1, dtype=torch.float64), csw=float(args.csw))
        operator = dslash.operator(
            U=field, clover_term=clover, kappa=float(kappa),
            u_0=torch.ones(1, dtype=torch.float64),
            boundary_phase=phase, verbose=False)
        _sync(device)
        operators[dtype] = operator
        build_times[dtype] = time.perf_counter() - start
        return operator

    build(dtype_high)
    if not args.full_only:
        build(dtype_low)
    setup_seconds = {str(dtype): seconds
                     for dtype, seconds in build_times.items()}
    operator_high = operators[dtype_high]
    b = source.to(dtype_high)

    def high_solve():
        _sync(device)
        history = []
        start = time.perf_counter()
        x = bistabcg(b, operator_high.matvec, tol=args.tol,
                     max_iter=args.max_iter, x0=torch.zeros_like(b),
                     if_rtol=True, verbose=False, history=history)
        _sync(device)
        return time.perf_counter() - start, x, max(len(history) - 1, 0)

    def mixed_solve():
        _sync(device)
        start = time.perf_counter()
        x, report = mixed_bistabcg(
            b, build, low_dtype=dtype_low, high_dtype=dtype_high,
            tol=args.tol, if_rtol=True, max_iter=args.max_iter,
            chunk=args.chunk)
        _sync(device)
        return time.perf_counter() - start, x, report

    for _ in range(max(int(args.warmup), 0)):
        high_solve()
        if not args.full_only:
            mixed_solve()

    high_samples = []
    mixed_samples = []
    reports = []
    high_solution = None
    mixed_solution = None
    for _ in range(max(int(args.repeat), 1)):
        seconds, high_solution, high_iterations = high_solve()
        high_samples.append({
            "seconds": seconds,
            "iterations": high_iterations,
            "relative_residual": _relative_residual(
                operator_high, high_solution, b),
        })
        if args.full_only:
            continue
        seconds, mixed_solution, report = mixed_solve()
        mixed_samples.append({
            "seconds": seconds,
            "iterations": report.get("iterations"),
            "relative_residual": _relative_residual(
                operator_high, mixed_solution, b),
        })
        reports.append(report)

    if args.full_only:
        solution_relative = None
    else:
        difference = mixed_solution - high_solution
        solution_relative = math.sqrt(float(
            (difference.real ** 2 + difference.imag ** 2).sum())) / max(
                math.sqrt(float((high_solution.real ** 2
                                 + high_solution.imag ** 2).sum())), 1e-300)

    high_seconds = [sample["seconds"] for sample in high_samples]
    high_median = _median(high_seconds)
    if args.full_only:
        mixed_seconds = []
        mixed_median = None
    else:
        mixed_seconds = [sample["seconds"] for sample in mixed_samples]
        mixed_median = _median(mixed_seconds)
    report = {
        "lattice": list(lat),
        "device": str(device),
        "dtype": args.dtype,
        "full_only": bool(args.full_only),
        "mass": args.mass,
        "kappa": kappa,
        "csw": args.csw,
        "t_boundary": args.t_boundary,
        "stout": args.stout,
        "stout_rho": args.stout_rho,
        "stout_already_applied": bool(args.stout_already_applied),
        "seed": args.seed,
        "source_seed": args.source_seed,
        "gauge_file": args.gauge_file or None,
        "source_file": args.source_file or None,
        "gauge_sha256": gauge_digest,
        "tol": args.tol,
        "chunk": args.chunk,
        "max_iter": args.max_iter,
        "repeat": args.repeat,
        "setup_seconds": setup_seconds,
        "high": {
            "samples": high_samples,
            "median_seconds": high_median,
            "min_seconds": min(high_seconds),
            "max_seconds": max(high_seconds),
        },
    }
    high_ok = (high_samples[-1]["relative_residual"]
               <= max(args.tol * 2.0, 1e-7))
    if args.full_only:
        report["status"] = "PASS" if high_ok else "FAIL"
    else:
        report["mixed"] = {
            "samples": mixed_samples,
            "median_seconds": mixed_median,
            "min_seconds": min(mixed_seconds),
            "max_seconds": max(mixed_seconds),
            "report": reports[-1],
        }
        report["speedup"] = high_median / mixed_median
        report["solution_relative_difference"] = solution_relative
        report["status"] = "PASS" if (
            high_ok
            and mixed_samples[-1]["relative_residual"]
            <= max(args.tol * 2.0, 1e-7)
            and solution_relative <= 1e-4) else "FAIL"
    solution_meta = {
        "backend": "torch",
        "solver": "bistabcg" if args.full_only else "mixed_bistabcg",
        "mass": args.mass, "csw": args.csw, "tol": args.tol,
        "lattice": list(lat), "layout": "[spin,color,x,y,z,t]",
        "gauge_sha256": gauge_digest, "t_boundary": args.t_boundary,
    }
    if args.solution_out:
        written_solution = (high_solution if args.full_only
                            else mixed_solution)
        write_h5(args.solution_out,
                 written_solution.detach().to("cpu").numpy(),
                 metadata=solution_meta)
        report["solution_out"] = args.solution_out
    if args.high_solution_out:
        write_h5(args.high_solution_out,
                 high_solution.detach().to("cpu").numpy(),
                 metadata=dict(solution_meta, solver="bistabcg_c128"))
        report["high_solution_out"] = args.high_solution_out
    print(json.dumps(report, indent=1, default=str), flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, default=str)
            handle.write("\n")
    print("TORCH_MIXED_BISTABCG", report["status"], flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
