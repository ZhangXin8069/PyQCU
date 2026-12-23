#!/usr/bin/env python3
"""Run CPU-only solution comparisons for completed T7 cells.

Uses refer/huzc/runs/compare_quda_qcu_cpu.py or refer/sush/runs/
compare_quda_qcu_cpu.py and writes JSON reports under data/tmp/t7/compare.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
T7 = REPO / "data" / "tmp" / "t7"
COMPARE = T7 / "compare"


CONF_BY_LATTICE = {"L24": "9950", "L32": "11000", "L48": "7000"}


def _pick_qcu_dir(lattice: str, source: str, solver: str) -> Path | None:
    base = T7 / lattice / "qcu" / source / solver
    pattern = "*.pkl" if source != "laplace-eigen" else "t*.npy"
    for batch in (12, 8, 4, 1):
        p = base / f"b{batch}"
        if p.exists() and any(p.rglob(pattern)):
            return p
    return None


def _compare_script(source: str) -> Path:
    return (REPO / "refer/sush/runs/compare_quda_qcu_cpu.py"
            if source == "laplace-eigen"
            else REPO / "refer/huzc/runs/compare_quda_qcu_cpu.py")


def _run_pair(label: str, first: Path, second: Path, source: str) -> dict:
    out = COMPARE / f"{label}.json"
    if source == "laplace-eigen":
        # Match lattice via label prefix.
        lattice = label.split("_")[0]
        conf = CONF_BY_LATTICE.get(lattice)
        if conf:
            first = first / "light" / conf
            second = second / "light" / conf
    cmd = [sys.executable, str(_compare_script(source)),
           "--quda-dir", str(first), "--qcu-dir", str(second),
           "--json-out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {"label": label, "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-400:], "stderr_tail": proc.stderr[-400:],
            "json": str(out)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", choices=("L24", "L32", "L48", "all"),
                    default="all")
    args = ap.parse_args()
    COMPARE.mkdir(parents=True, exist_ok=True)
    lattices = ("L24", "L32", "L48") if args.lattice == "all" else (args.lattice,)
    results = []
    for lattice in lattices:
        for source in ("wall", "point", "laplace-eigen"):
            for solver in ("default_mg", "best_mg", "mixed_bicgstab"):
                qdir = T7 / lattice / "quda" / source / solver
                qcdir = _pick_qcu_dir(lattice, source, solver)
                if qdir.exists() and qcdir is not None:
                    results.append(_run_pair(
                        f"{lattice}_{source}_{solver}_quda_vs_qcu",
                        qdir, qcdir, source))
            # Same-side cross-group comparisons for QCU and QUDA.
            for backend in ("qcu", "quda"):
                dirs = {}
                for solver in ("default_mg", "best_mg", "mixed_bicgstab"):
                    if backend == "qcu":
                        dirs[solver] = _pick_qcu_dir(lattice, source, solver)
                    else:
                        p = T7 / lattice / "quda" / source / solver
                        dirs[solver] = p if p.exists() else None
                pairs = (("default_mg", "best_mg"),
                         ("default_mg", "mixed_bicgstab"),
                         ("best_mg", "mixed_bicgstab"))
                for a, b in pairs:
                    if dirs.get(a) and dirs.get(b):
                        results.append(_run_pair(
                            f"{lattice}_{source}_{backend}_{a}_vs_{b}",
                            dirs[a], dirs[b], source))
    (T7 / "compare_results.json").write_text(
        json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0 if all(r["returncode"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
