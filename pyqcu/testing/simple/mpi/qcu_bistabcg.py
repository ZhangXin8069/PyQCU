#!/usr/bin/env python3
"""Launch the native MPI QCU Clover BiCGStab benchmark."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

from pyqcu.testing.simple._common import DEFAULT_LIME
from pyqcu.testing.simple.mpi._entrypoint import (
    add_mpi_job_options,
    finalize_mpi_job,
    run_delegated_mpi,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", default=str(DEFAULT_LIME))
    parser.add_argument("--source", default=None)
    parser.add_argument("--mass", type=float, default=None)
    parser.add_argument("--csw", type=float, default=None)
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"))
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mixed-precision", action="store_true",
        help="enable G40 true mixed-precision Clover BiCGStab "
             "(PYQCU_CLOVER_BISTABCG_MIXED=1)")
    parser.add_argument("--stout-nstep", type=int, default=0,
                        help="stout steps applied to the gauge before Clover setup")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--stout-already-applied", action="store_true",
                        help="input gauge is already stout-smeared; record metadata "
                             "but do not smear again")
    parser.add_argument("--device-aware", action=argparse.BooleanOptionalAction,
                        default=None)
    add_mpi_job_options(
        parser, lattice=(8, 8, 8, 16), ranks=2,
        report="qcu_bistabcg_mpi.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = finalize_mpi_job(parser, parser.parse_args(argv))
    from pyqcu import tools as _tools
    boundary_phase = _tools.normalize_boundary_phase(
        args.boundary_phase if args.boundary_phase is not None
        else (None if args.t_boundary is None
              else (1, 1, 1, int(args.t_boundary))))
    forwarded = [
        "--gauge", str(args.gauge),
        "--lat", *(str(value) for value in args.lat),
        "--boundary-phase", *(str(int(value)) for value in boundary_phase),
        "--dtype", args.dtype,
        "--atol", str(args.atol),
        "--max-iter", str(args.max_iter),
        "--warmups", str(args.warmups),
        "--repeats", str(args.repeats),
        "--seed", str(args.seed),
    ]
    if args.source is not None:
        forwarded.extend(("--source", str(args.source)))
    if args.mass is not None:
        forwarded.extend(("--mass", str(args.mass)))
    if args.csw is not None:
        forwarded.extend(("--csw", str(args.csw)))
    if args.stout_nstep > 0:
        forwarded.extend((
            "--stout-nstep", str(args.stout_nstep),
            "--stout-rho", str(args.stout_rho),
            "--stout-dir-ignore", str(args.stout_dir_ignore),
        ))
        if args.stout_already_applied:
            forwarded.append("--stout-already-applied")
    updates = {
        "PYQCU_MPI_DEVICE_AWARE": (
            "1" if args.device_aware else "0"
            if args.device_aware is not None
            else os.environ.get("PYQCU_MPI_DEVICE_AWARE", "0")),
    }
    if args.mixed_precision:
        updates["PYQCU_CLOVER_BISTABCG_MIXED"] = "1"
    return run_delegated_mpi(
        "pyqcu.testing.qcu.benchmark_qcu_lime_mpi", args, forwarded,
        environment_updates=updates)


if __name__ == "__main__":
    raise SystemExit(main())
