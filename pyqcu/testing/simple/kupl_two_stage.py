#!/usr/bin/env python3
"""One-command KUPL two-stage mixed-precision solve.

Runs the validated recipe in a single process:

1. a complex64 solve on the same gauge/source (``--dtype c64``, target
   ``--stage-atol``, default 1e-6), then
2. a complex128 solve warm-started from the c64 solution
   (``--init-guess``, ``params[57]=1``).

Both sessions go through ``kupl_multigrid.py``'s ``main``, so every option
(``--levels``/``--dof``/``--coarse-cache``/``--outer``/boundary phase/NUMA
environment) behaves exactly as in the single solve.  The c64 stage is only a
preconditioner: the c128 session's independent NumPy residual is the
authoritative acceptance, and its report is written to ``--report`` while the
stage-1 report goes to ``<report>.stage1.json``.

The CGU production L32 result (2026-12-07) is 14.7 s + 16.8 s versus 38.5 s
cold; on small lattices the c64 stage can cost more than it saves, so measure
before adopting it there.  KUPL's legacy MG rejects per-level mixed precision;
this wrapper is the supported mixed-precision route.

Usage::

    python pyqcu/testing/simple/kupl_two_stage.py \
        --lat 16 16 16 16 --mass 0.1 --levels 2 --dof 12 24 \
        --coarse-cache data/tmp/kupl-l2-cache.h5 \
        --output data/tmp/kupl-2s.h5 --report data/tmp/kupl-2s.json
"""
from __future__ import annotations

import argparse
import sys

from pyqcu.testing.simple import kupl_multigrid as driver


def _split_args(argv: list[str], stage_atol: float) -> tuple[list[str], list[str]]:
    """Split the user's argv into stage-1 (c64) and stage-2 (c128) runs."""
    common: list[str] = []
    stage1_only: list[str] = []
    output = None
    report = None
    final_atol = None
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--dtype":
            i += 2
            continue
        if token == "--output":
            output = argv[i + 1]
            i += 2
            continue
        if token == "--report":
            report = argv[i + 1]
            i += 2
            continue
        if token == "--atol":
            final_atol = argv[i + 1]
            i += 2
            continue
        if token in ("--levels", "--write-coarse-cache", "--coarse-cache"):
            # The c64 hierarchy belongs to stage 1.  Stage 2 is the plain
            # one-level c128 correction (the validated production recipe);
            # a c128 hierarchy would be a different, unvalidated solver.
            stage1_only.append(token)
            stage1_only.append(argv[i + 1])
            i += 2
            continue
        if token == "--coarse-cache-level":
            stage1_only.append(token)
            stage1_only.append(argv[i + 1])
            i += 2
            continue
        if token == "--init-guess":
            sys.exit("kupl_two_stage.py manages --init-guess itself")
        common.append(token)
        i += 1
    if output is None or report is None or final_atol is None:
        sys.exit("--output, --report and --atol are required")
    stage_output = output + ".stage1.h5"
    stage_report = report + ".stage1.json"
    stage1 = (common + stage1_only
              + ["--dtype", "c64", "--atol", repr(float(stage_atol)),
                 "--output", stage_output, "--report", stage_report])
    stage2 = (common + ["--levels", "1", "--dtype", "c128",
                        "--atol", str(final_atol), "--init-guess",
                        stage_output, "--output", output,
                        "--report", report])
    return stage1, stage2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage-atol", type=float, default=1.0e-6,
                        help="c64 stage target (absolute residual); only needs "
                             "to reach the c64 floor, deeper is wasted")
    known, rest = parser.parse_known_args(argv)
    stage1_args, stage2_args = _split_args(list(rest), float(known.stage_atol))
    rc = driver.main(stage1_args)
    if rc:
        return int(rc)
    return int(driver.main(stage2_args))


if __name__ == "__main__":
    raise SystemExit(main())
