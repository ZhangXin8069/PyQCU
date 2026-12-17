#!/usr/bin/env python3
"""CUDA MPI multigrid entry using the established simple MPI worker.

The defaults are the measured-best qcu-mg configuration ``mg_best`` of the
2026-12-17 aligned AC9R v3 matrix: E20 (``--dof 12 20``), ``--mg-grid 4 4 4 4``,
``--nv-iters 3``, FGMRES+MR, ``--mu-pre 0 --mu-post 20``,
``--coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5``, in-run hierarchy,
``--tune-solver`` (11 candidates, cached), ``--max-iter 5000``; solver target
5e-7 (c64) / 5e-9 (c128) with acceptance gate 1e-6 / 1e-8.  ``--dtype c128``
also enables ``PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1`` by default.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

from pyqcu.testing.simple.mpi.solve_case import main as solve_case_main


def _resolve_bool_env(name: str, value: bool | None, dtype: str) -> None:
    """Set a mixed-precision flag: None = auto (on for c128), False = ``0``."""
    if value is None:
        if dtype == "c128":
            os.environ.setdefault(name, "1")
    else:
        os.environ[name] = "1" if value else "0"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Arguments are parsed by the shared simple MPI solve_case.py")
    parser.add_argument("--gauge", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=None)
    parser.add_argument("--csw", type=float, default=None)
    parser.add_argument(
        "--atol", type=float, default=None,
        help="solver target (default mg_best: 5e-7 c64 / 5e-9 c128)")
    parser.add_argument(
        "--acceptance-atol", type=float, default=None,
        help="independent true-residual acceptance gate (default mg_best: "
             "1e-6 c64 / 1e-8 c128)")
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--stout-nstep", type=int, default=0)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 20))
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(4, 4, 4, 4))
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=8)
    parser.add_argument(
        "--outer", choices=("ca-gcr", "fgmres", "bicgstab"), default="fgmres",
        help="outer Krylov solver (default fgmres, the measured-fastest qcu-mg "
             "arm on L24x64: 2 iterations / 0.20 s).\n"
             "ca-gcr / bicgstab: **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。")
    parser.add_argument(
        "--smoother", choices=("default", "mr", "chebyshev"),
        default="mr")
    parser.add_argument("--mu-pre", type=int, default=0)
    parser.add_argument("--mu-post", type=int, default=20)
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e9)
    parser.add_argument("--nv-iters", type=int, default=3)
    parser.add_argument(
        "--tune-solver", action=argparse.BooleanOptionalAction, default=True,
        help="run the measured 11-candidate outer/mu_pre/mu_post tuner "
             "(pyqcu.tools.tune; cached) and solve with the winner; part of "
             "the measured mg_best configuration.  --no-tune-solver uses the "
             "static fgmres/mu-pre 0/mu-post 20 arm")
    parser.add_argument("--tune-cache", default=None)
    parser.add_argument("--tune-budget", type=float, default=600.0)
    parser.add_argument("--tune-repeat", type=int, default=1)
    parser.add_argument("--tune-force", action="store_true",
                        help="ignore a cached tune row and search again")
    parser.add_argument(
        "--coarse-c64", action=argparse.BooleanOptionalAction, default=None,
        help="set PYQCU_MG_COARSE_C64 (c64 coarse hierarchy).  Default auto: "
             "on for --dtype c128, matching mg_best_c128")
    parser.add_argument(
        "--fine64", action=argparse.BooleanOptionalAction, default=None,
        help="set PYQCU_MG_FINE64 (c64 fine mirror).  Default auto: on for "
             "--dtype c128, matching mg_best_c128 (drop on tight memory, e.g. "
             "L48 16 GB DCU)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--grid", nargs=4, type=int, default=None)
    parser.add_argument("--omp-threads", type=int, default=1)
    parser.add_argument("--bind-to", choices=("numa", "none"), default=None)
    parser.add_argument("--map-by", default=None)
    parser.add_argument("--oversubscribe", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--allow-run-as-root", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--libqcu", choices=("auto", "sm60", "sm70", "default"),
                        default="auto")
    parser.add_argument("--coarse-cache", default=None)
    parser.add_argument("--coarse-cache-level", action="append", default=[])
    parser.add_argument("--rebuild-coarse-cache", action="store_true")
    parser.add_argument("--build-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--build-batch-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--skip-independent-residual", action="store_true")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if len(args.dof) < args.levels:
        parser.error("--dof must provide one value per requested level")
    if args.atol is None:
        args.atol = 5.0e-7 if args.dtype == "c64" else 5.0e-9
    if args.acceptance_atol is None:
        args.acceptance_atol = 1.0e-6 if args.dtype == "c64" else 1.0e-8
    _resolve_bool_env("PYQCU_MG_COARSE_C64", args.coarse_c64, args.dtype)
    _resolve_bool_env("PYQCU_MG_FINE64", args.fine64, args.dtype)
    forwarded = [
        "--backend", "cuda",
        "--lat", *(str(value) for value in args.lat),
        "--atol", str(args.atol),
        "--acceptance-atol", str(args.acceptance_atol),
        "--max-iter", str(args.max_iter),
        "--dtype", args.dtype,
        "--stout-nstep", str(args.stout_nstep),
        "--stout-rho", str(args.stout_rho),
        "--stout-dir-ignore", str(args.stout_dir_ignore),
        "--levels", str(args.levels),
        "--min-size", str(args.min_size),
        "--dof", *(str(value) for value in args.dof[:args.levels]),
        "--mg-grid", *(str(value) for value in args.mg_grid),
        "--restart", str(args.restart),
        "--outer", str(args.outer),
        "--smoother", str(args.smoother),
        *(["--mu-pre", str(args.mu_pre)] if args.mu_pre is not None else []),
        *(["--mu-post", str(args.mu_post)]
          if args.mu_post is not None else []),
        "--coarse-max-iter", str(args.coarse_max_iter),
        "--coarse-tol-factor", str(args.coarse_tol_factor),
        "--nv-iters", str(args.nv_iters),
        "--tune-solver" if args.tune_solver else "--no-tune-solver",
        *(["--tune-cache", str(args.tune_cache)]
          if args.tune_cache else []),
        "--tune-budget", str(args.tune_budget),
        "--tune-repeat", str(args.tune_repeat),
        *(["--tune-force"] if args.tune_force else []),
        "--seed", str(args.seed),
        "--ranks", str(args.ranks),
        "--omp-threads", str(args.omp_threads),
        "--mpirun", str(args.mpirun),
        "--libqcu", args.libqcu,
    ]
    if args.mass is not None:
        forwarded.extend(("--mass", str(args.mass)))
    if args.csw is not None:
        forwarded.extend(("--csw", str(args.csw)))
    for flag, value in (
            ("--gauge", args.gauge), ("--source", args.source),
            ("--grid", args.grid), ("--bind-to", args.bind_to),
            ("--map-by", args.map_by), ("--coarse-cache", args.coarse_cache),
            ("--work-dir", args.work_dir), ("--output", args.output),
            ("--report", args.report)):
        if value is None:
            continue
        if flag == "--grid":
            forwarded.extend((flag, *(str(item) for item in value)))
        else:
            forwarded.extend((flag, str(value)))
    if args.allow_run_as_root is not None:
        forwarded.append("--allow-run-as-root" if args.allow_run_as_root
                         else "--no-allow-run-as-root")
    forwarded.append("--oversubscribe" if args.oversubscribe
                     else "--no-oversubscribe")
    if args.rebuild_coarse_cache:
        forwarded.append("--rebuild-coarse-cache")
    forwarded.extend(("--build-device", str(args.build_device)))
    forwarded.extend(("--build-batch-size", str(args.build_batch_size)))
    forwarded.extend(("--warmup", str(args.warmup)))
    forwarded.extend(("--repeat", str(args.repeat)))
    for level_cache in args.coarse_cache_level:
        forwarded.extend(("--coarse-cache-level", str(level_cache)))
    if args.skip_independent_residual:
        forwarded.append("--skip-independent-residual")
    if args.dry_run:
        forwarded.append("--dry-run")
    return int(solve_case_main(forwarded) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
