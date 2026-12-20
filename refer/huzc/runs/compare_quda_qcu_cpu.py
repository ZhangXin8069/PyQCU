#!/usr/bin/env python3
"""CPU-only numerical consistency gate for huzc QUDA vs QCU C2 pickles.

Both ``main_pion_C2-quda.py`` and ``main_pion_C2-qcu.py`` write one pickle
per momentum mode with shape ``[16, 4, 4, T, T]``.  This script matches files
by name, loads them with NumPy/pickle (no GPU or CUDA required), and reports
L2 and max-norm relative differences together with finite/shape checks.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np


def _load(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if isinstance(value, np.ndarray):
        return np.asarray(value)
    return np.asarray(value)


def _metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    diff = candidate - reference
    ref_l2 = float(np.linalg.norm(reference.ravel()))
    diff_l2 = float(np.linalg.norm(diff.ravel()))
    ref_inf = float(np.max(np.abs(reference))) if reference.size else 0.0
    diff_inf = float(np.max(np.abs(diff))) if diff.size else 0.0
    return {
        "shape": list(reference.shape),
        "finite_reference": bool(np.all(np.isfinite(reference))),
        "finite_candidate": bool(np.all(np.isfinite(candidate))),
        "reference_l2": ref_l2,
        "difference_l2": diff_l2,
        "relative_l2": diff_l2 / max(ref_l2, 1e-300),
        "reference_inf": ref_inf,
        "difference_inf": diff_inf,
        "relative_inf": diff_inf / max(ref_inf, 1e-300),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quda-dir", required=True,
                        help="directory with main_pion_C2-quda.py pickles")
    parser.add_argument("--qcu-dir", required=True,
                        help="directory with main_pion_C2-qcu.py pickles")
    parser.add_argument("--pattern", default="*.pkl")
    parser.add_argument("--rtol", type=float, default=1e-4,
                        help="acceptance threshold for relative L2 and max-norm")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    quda_dir = Path(args.quda_dir)
    qcu_dir = Path(args.qcu_dir)
    files = sorted(p.name for p in quda_dir.glob(args.pattern))
    if not files:
        print(f"ERROR no files matching {args.pattern} in {quda_dir}",
              file=sys.stderr)
        return 2
    rows = []
    ok = True
    for name in files:
        qcu_path = qcu_dir / name
        if not qcu_path.is_file():
            rows.append({"file": name, "status": "FAIL",
                         "reason": "missing in qcu_dir"})
            ok = False
            continue
        ref = _load(quda_dir / name)
        cand = _load(qcu_path)
        if ref.shape != cand.shape:
            rows.append({"file": name, "status": "FAIL",
                         "reason": f"shape {ref.shape} != {cand.shape}"})
            ok = False
            continue
        metrics = _metrics(ref, cand)
        passed = (metrics["finite_reference"] and metrics["finite_candidate"]
                  and metrics["relative_l2"] <= args.rtol
                  and metrics["relative_inf"] <= args.rtol)
        row = {"file": name, "status": "PASS" if passed else "FAIL",
               **metrics}
        rows.append(row)
        print(f"{row['status']} {name} rel_l2={metrics['relative_l2']:.6e} "
              f"rel_inf={metrics['relative_inf']:.6e} "
              f"duration_shape={ref.shape}", flush=True)
        ok = ok and passed
    extra = sorted(p.name for p in qcu_dir.glob(args.pattern)
                   if p.name not in files)
    for name in extra:
        rows.append({"file": name, "status": "FAIL",
                     "reason": "extra file in qcu_dir"})
        ok = False
    summary = {
        "comparison": "huzc_quda_vs_qcu_cpu",
        "quda_dir": str(quda_dir), "qcu_dir": str(qcu_dir),
        "rtol": args.rtol, "files": len(files), "status": "PASS" if ok else "FAIL",
        "rows": rows,
    }
    print("HUZC_COMPARE_SUMMARY " + json.dumps(summary, sort_keys=True),
          flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2,
                                                  sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
