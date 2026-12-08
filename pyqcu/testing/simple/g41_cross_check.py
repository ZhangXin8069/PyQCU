#!/usr/bin/env python3
"""G41 four-end solution/residual comparison on one shared gauge/source.

`pyqcu.test` owns the shipped cross-backend correctness gates, but it does not
export a four-end *solution vector* matrix for the new mixed-precision
BiCGStab paths (the native solvers write their own HDF5 solutions and reports).
This script fills exactly that gap and states its criteria explicitly:

* every solution is re-read from its HDF5 file and its true residual is
  recomputed with **one** independent complex128 Torch operator built from the
  shared gauge/source (the same operator for all ends);
* pairwise solution relative differences are computed against the QUDA
  reference (or the first end when QUDA is absent);
* iteration counts are read from the per-end reports or supplied with
  ``--iters``; missing ends are reported as ``UNVERIFIED``, never as PASS.

Example::

    python pyqcu/testing/simple/g41_cross_check.py \
        --gauge-file data/tmp/g41-shared-8x8x8x16/gauge.h5 \
        --source-file data/tmp/g41-shared-8x8x8x16/source.h5 \
        --lat 8 8 8 16 --mass 0.1 --csw 1.160587196 --t-boundary -1 \
        --solution quda=data/tmp/g41-solutions/quda-c128.h5 \
        --solution torch=data/tmp/g41-solutions/torch-mixed.h5 \
        --report quda=data/tmp/g41-solutions/quda-c128.json \
        --report torch=data/tmp/torch-mixed/g41-8x8x8x16.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from pyqcu.torch import dslash
from pyqcu.testing.simple._common import read_h5

_END_ORDER = ("torch", "cuda", "kupl", "quda")


def _relative_residual(operator, x, b, b_norm):
    difference = operator.matvec(x) - b
    numerator = math.sqrt(float((difference.real ** 2
                                 + difference.imag ** 2).sum()))
    return numerator / b_norm


def _relative_difference(a, b):
    difference = a - b
    numerator = math.sqrt(float((difference.real ** 2
                                 + difference.imag ** 2).sum()))
    denominator = math.sqrt(float((b.real ** 2 + b.imag ** 2).sum()))
    return numerator / max(denominator, 1e-300)


def _parse_named(values):
    parsed = {}
    for value in values or ():
        if "=" not in value:
            raise ValueError(f"expected NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        parsed[name.strip().lower()] = path
    return parsed


def _report_iterations(end, report):
    if not isinstance(report, dict):
        return None
    for key in ("iterations", "krylov_iterations"):
        value = report.get(key)
        if isinstance(value, int):
            return value
        if (isinstance(value, list) and value
                and isinstance(value[0], int)):
            return value[-1]
    mixed = report.get("mixed")
    if isinstance(mixed, dict):
        nested = mixed.get("report")
        if isinstance(nested, dict) and isinstance(nested.get("iterations"), int):
            return nested["iterations"]
    for key in ("per_source", "iterations_per_source"):
        value = report.get(key)
        if isinstance(value, list) and value and isinstance(value[0], int):
            return value[0]
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return value[0].get("iterations")
    samples = report.get("high", {}).get("samples") if isinstance(
        report.get("high"), dict) else None
    if isinstance(samples, list) and samples:
        return samples[-1].get("iterations")
    # Native benchmark reports keep the steady-sample iteration list under
    # ``timing.<solver>.aggregate.steady.iterations`` (KUPL/benchmark driver).
    timing = report.get("timing")
    if isinstance(timing, dict):
        for solver_timing in timing.values():
            if not isinstance(solver_timing, dict):
                continue
            steady = solver_timing.get("aggregate", {}).get("steady", {})
            value = steady.get("iterations") if isinstance(steady, dict) else None
            if isinstance(value, list) and value and isinstance(value[0], int):
                return value[-1]
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=int, nargs=4, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=0.1)
    parser.add_argument("--csw", type=float, default=1.160587196)
    parser.add_argument("--t-boundary", type=int, default=-1)
    parser.add_argument("--gauge-file", required=True)
    parser.add_argument("--source-file", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--solution", action="append", default=[],
                        metavar="END=PATH")
    parser.add_argument("--report", action="append", default=[],
                        metavar="END=JSON")
    parser.add_argument("--iters", action="append", default=[],
                        metavar="END=N", help="explicit iteration override")
    parser.add_argument("--residual-gate", type=float, default=1.0e-6)
    parser.add_argument("--solution-gate", type=float, default=1.0e-4)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)

    lat = tuple(int(value) for value in args.lat)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    phase = (1, 1, 1, -1 if int(args.t_boundary) < 0 else 1)
    device = torch.device(args.device)

    gauge = torch.from_numpy(read_h5(args.gauge_file)).to(torch.complex128)
    if tuple(gauge.shape[-4:]) != lat:
        raise ValueError(f"gauge lattice {tuple(gauge.shape[-4:])} != {lat}")
    source = torch.from_numpy(read_h5(args.source_file)).to(torch.complex128)
    if tuple(source.shape[-4:]) != lat:
        raise ValueError(f"source lattice {tuple(source.shape[-4:])} != {lat}")
    b_norm = math.sqrt(float((source.real ** 2 + source.imag ** 2).sum()))
    source = source.to(device)
    gauge = gauge.to(device)
    clover = dslash.make_clover(
        gauge, kappa=float(kappa), u_0=torch.ones(1, dtype=torch.float64),
        csw=float(args.csw))
    operator = dslash.operator(
        U=gauge, clover_term=clover, kappa=float(kappa),
        u_0=torch.ones(1, dtype=torch.float64),
        boundary_phase=phase, verbose=False)

    solutions = _parse_named(args.solution)
    reports = _parse_named(args.report)
    iters_override = {}
    for value in args.iters:
        name, number = value.split("=", 1)
        iters_override[name.strip().lower()] = int(number)

    ends = [name for name in _END_ORDER if name in solutions]
    extra = sorted(set(solutions) - set(_END_ORDER))
    ends.extend(extra)

    rows = {}
    loaded = {}
    for end in ends:
        path = Path(solutions[end])
        x = torch.from_numpy(read_h5(path)).to(torch.complex128).to(device)
        loaded[end] = x
        report = None
        if end in reports:
            with open(reports[end], encoding="utf-8") as handle:
                report = json.load(handle)
        iterations = iters_override.get(end)
        if iterations is None:
            iterations = _report_iterations(end, report)
        rows[end] = {
            "solution_path": str(path),
            "relative_residual": _relative_residual(
                operator, x, source, b_norm),
            "solution_norm": math.sqrt(float(
                (x.real ** 2 + x.imag ** 2).sum())),
            "iterations": iterations,
            "report": str(reports.get(end, "")) or None,
        }

    reference = "quda" if "quda" in loaded else (ends[0] if ends else None)
    pairwise = {}
    for i, left in enumerate(ends):
        for right in ends[i + 1:]:
            pairwise[f"{left}-{right}"] = _relative_difference(
                loaded[left], loaded[right])
    differences = {}
    if reference is not None:
        for end in ends:
            if end == reference:
                continue
            differences[f"{end}-vs-{reference}"] = _relative_difference(
                loaded[end], loaded[reference])

    max_difference = max(differences.values()) if differences else None
    residuals_ok = all(row["relative_residual"] <= args.residual_gate
                       for row in rows.values())
    differences_ok = (max_difference is not None
                      and max_difference <= args.solution_gate)
    status = ("PASS" if rows and residuals_ok and differences_ok
              else "UNVERIFIED" if not rows else "FAIL")
    report = {
        "lattice": list(lat), "mass": args.mass, "csw": args.csw,
        "t_boundary": args.t_boundary, "kappa": kappa,
        "residual_gate": args.residual_gate,
        "solution_gate": args.solution_gate,
        "reference": reference,
        "ends": rows,
        "pairwise_solution_difference": pairwise,
        "solution_difference_vs_reference": differences,
        "max_solution_difference_vs_reference": max_difference,
        "status": status,
        "criteria": ("true residual recomputed with one independent c128 Torch "
                     "operator from the shared gauge/source; solution "
                     "differences relative to the reference end"),
    }
    print(json.dumps(report, indent=1, default=str), flush=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, default=str)
            handle.write("\n")
    print("G41_CROSS_CHECK", status, flush=True)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
