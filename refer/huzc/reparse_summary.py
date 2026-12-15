#!/usr/bin/env python3
"""Re-parse an existing benchmark summary after a report-schema fix.

A long sweep may start with an older parser while the report schema changes
under it.  This tool reloads every saved ``report.json``, re-runs the current
``_parse_quda``/``_parse_qcu``, recomputes the per-dtype/per-rank best arms,
and atomically rewrites ``summary.json`` and ``summary.md`` in place.

Usage::

    python3 refer/huzc/reparse_summary.py \
        data/tmp/kunshan-bench/L24/r4/sweep/summary.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_pyqcu_pyquda as bench  # noqa: E402


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", help="path to summary.json")
    args = parser.parse_args(argv)
    summary_path = Path(args.summary).expanduser().resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reparsed = 0
    for run in summary.get("runs", []):
        parsed = run.get("parsed") or {}
        report_path = parsed.get("report")
        if not report_path:
            continue
        report_file = Path(report_path)
        if not report_file.is_file():
            continue
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        metadata = {
            "report": report_file,
            "dtype": run.get("dtype"),
            "tol": run.get("tol"),
        }
        if run.get("side") == "quda":
            run["parsed"] = bench._parse_quda(
                report, run.get("process") or {}, metadata)
        else:
            run["parsed"] = bench._parse_qcu(
                report, run.get("process") or {}, metadata)
        reparsed += 1
    summary["best"] = bench._select_best(summary.get("runs", []))
    temporary = summary_path.with_name(
        f".{summary_path.name}.{os.getpid()}.partial")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, summary_path)
    bench._write_markdown(summary, summary_path.with_name("summary.md"))
    print(f"reparsed {reparsed} runs -> {summary_path}")
    print(json.dumps(summary["best"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
