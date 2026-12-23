#!/usr/bin/env python3
"""Collect T7 production-matrix logs into structured JSON/CSV summaries.

Reads raw logs under data/tmp/t7/logs and writes data/tmp/t7/summary.json
and summary.csv.  Values are parsed from logs only; no hand-filled numbers.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _literal_list(text: str | None):
    if text is None:
        return None
    try:
        return ast.literal_eval(text)
    except Exception:
        return None


def _parse_qcu(path: Path) -> dict:
    text = path.read_text(errors="ignore")
    summaries = re.findall(r"PYQCU_REF_TIMING_SUMMARY (\{.*\})", text)
    summary = json.loads(summaries[-1]) if summaries else {}
    lib_match = re.search(r"lib cuda=([0-9a-f]{64})", text)
    host_match = re.search(r"host=(\S+)", text)
    job_match = re.search(r"job=(\d+)", text)
    solves = []
    for line in text.splitlines():
        if not line.startswith("PYQCU_REF_SOLVE "):
            continue
        row = {}
        for key in ("seconds", "sources", "tasks", "t", "eigen",
                    "mrhs_batch", "task_count"):
            m = re.search(rf"(?:^| ){key}=([^ ]+)", line)
            if m:
                val = m.group(1)
                try:
                    row[key] = float(val) if key == "seconds" else int(val)
                except ValueError:
                    row[key] = val
        for key in ("mode", "native_multi_rhs_kernel",
                    "batch_kernel_granularity", "native_rhs_tile",
                    "native_group_solver", "gate_events", "gate_disabled",
                    "fused", "native"):
            m = re.search(rf"(?:^| ){key}=([^ ]+)", line)
            if m:
                val = m.group(1)
                if key == "gate_events":
                    try:
                        val = int(val)
                    except ValueError:
                        pass
                elif key == "gate_disabled":
                    val = (None if val == "None" else val == "True")
                row[key] = val
        for key in ("iterations", "relative_residual", "source_seconds",
                    "batch_sizes"):
            m = re.search(rf"(?:^| ){key}=(\[[^\]]*\])", line)
            if m:
                row[key] = _literal_list(m.group(1))
        solves.append(row)
    stages = {}
    for item in summary.get("stages", []):
        name = str(item.get("stage", ""))
        stages[name] = stages.get(name, 0.0) + float(item.get("seconds", 0.0))
    mem_rows = []
    for line in text.splitlines():
        if line.startswith("PYQCU_REF_MEM "):
            m = re.search(r"stage=(\S+) free=(\d+) total=(\d+)", line)
            if m:
                mem_rows.append({"stage": m.group(1), "free": int(m.group(2)),
                                 "total": int(m.group(3))})
    min_mem = min(mem_rows, key=lambda r: r["free"]) if mem_rows else None
    tune = None
    tune_match = re.search(
        r"PYQCU_REF_TUNE seconds=([0-9.eE+-]+) best=(\S+) "
        r"config=(\{.*?\}) cached=(True|False) searched=(True|False)", text)
    if tune_match:
        try:
            cfg = ast.literal_eval(tune_match.group(3))
        except Exception:
            cfg = tune_match.group(3)
        tune = {"seconds": float(tune_match.group(1)),
                "best": tune_match.group(2), "config": cfg,
                "cached": tune_match.group(4) == "True",
                "searched": tune_match.group(5) == "True"}
    iterations = [it for row in solves
                  for it in (row.get("iterations") or []) if it is not None]
    residuals = [float(r) for row in solves
                 for r in (row.get("relative_residual") or [])
                 if r is not None]
    gate_events = [row.get("gate_events") for row in solves
                   if row.get("gate_events") not in (None, "None")]
    gate_disabled = [row.get("gate_disabled") for row in solves
                     if row.get("gate_disabled") not in (None, "None")]
    return {
        "kind": "qcu",
        "log": str(path.relative_to(REPO)),
        "lib_cuda": lib_match.group(1) if lib_match else None,
        "host": host_match.group(1) if host_match else None,
        "job_id": job_match.group(1) if job_match else None,
        "summary": summary,
        "stages": stages,
        "solves": solves,
        "iterations": iterations,
        "relative_residual": residuals,
        "max_true_residual": max(residuals) if residuals else None,
        "gate_events": gate_events,
        "gate_disabled": gate_disabled,
        "tune": tune,
        "mem": mem_rows,
        "min_free": min_mem["free"] if min_mem else None,
        "min_free_stage": min_mem["stage"] if min_mem else None,
        "peak_used_bytes": (min_mem["total"] - min_mem["free"])
        if min_mem else None,
    }


def _parse_quda(path: Path) -> dict:
    text = path.read_text(errors="ignore")
    summaries = re.findall(r"QUDA_REF_TIMING_SUMMARY (\{.*\})", text)
    summary = json.loads(summaries[-1]) if summaries else {}
    lib_match = re.search(r"libs cuda=([0-9a-f]{64})", text)
    host_match = re.search(r"host=(\S+)", text)
    job_match = re.search(r"job=(\d+)", text)
    conv = []
    warmup_conv = []
    invert_conv = []
    phase = "warmup"
    pat = re.compile(
        r"(BiCGstab|GCR): Convergence at (\d+) iterations"
        r".*?true = ([0-9.eE+-]+)")
    for line in text.splitlines():
        m = pat.search(line)
        if m:
            item = {"solver": m.group(1), "iterations": int(m.group(2)),
                    "true_residual": float(m.group(3))}
            if phase == "warmup":
                warmup_conv.append(item)
            else:
                invert_conv.append(item)
            continue
        if "QUDA_REF_STAGE_TIMING stage=quda_tuning_warmup" in line:
            phase = "invert"
    conv = invert_conv if invert_conv else (warmup_conv if warmup_conv else [])
    stages = {}
    for line in text.splitlines():
        m = re.search(r"QUDA_REF_STAGE_TIMING stage=(\S+) seconds=([0-9.eE+-]+)",
                      line)
        if m:
            name = m.group(1)
            stages[name] = stages.get(name, 0.0) + float(m.group(2))
    mem_used = None
    m = re.search(r"device memory used\s*=\s*([0-9.]+)\s*MiB", text, re.I)
    if m:
        mem_used = float(m.group(1))
    mem_rows = []
    for line in text.splitlines():
        if line.startswith("QUDA_REF_MEM "):
            mm = re.search(r"stage=(\S+) free=(\d+) total=(\d+)", line)
            if mm:
                mem_rows.append({"stage": mm.group(1), "free": int(mm.group(2)),
                                 "total": int(mm.group(3))})
    min_mem = min(mem_rows, key=lambda r: r["free"]) if mem_rows else None
    return {
        "kind": "quda",
        "log": str(path.relative_to(REPO)),
        "lib_cuda": lib_match.group(1) if lib_match else None,
        "host": host_match.group(1) if host_match else None,
        "job_id": job_match.group(1) if job_match else None,
        "summary": summary,
        "stages": stages,
        "convergence": conv,
        "warmup_convergence": warmup_conv,
        "invert_convergence": invert_conv,
        "iterations": [c["iterations"] for c in conv],
        "relative_residual": [c["true_residual"] for c in conv],
        "max_true_residual": max((c["true_residual"] for c in conv),
                                 default=None),
        "device_memory_used_mib": mem_used,
        "mem": mem_rows,
        "min_free": min_mem["free"] if min_mem else None,
        "min_free_stage": min_mem["stage"] if min_mem else None,
        "peak_used_bytes": (min_mem["total"] - min_mem["free"])
        if min_mem else None,
    }


def _classify(path: Path, summary: dict | None = None) -> dict:
    stem = path.stem
    compromise_tag = None
    m_comp = re.search(r"\.compromise(\d+)$", stem)
    if m_comp:
        compromise_tag = int(m_comp.group(1))
    base_stem = stem.split(".")[0]
    parts = base_stem.split("_")
    # L24_qcu_point_default_mg_b12 / L24_quda_point_default_mg
    lattice = parts[0]
    backend = parts[1]
    source = parts[2]
    if source in ("point", "wall"):
        rest = parts[3:]
    else:
        source = "laplace-eigen"
        rest = parts[3:]
    solver = "_".join(rest[:-1]) if rest and rest[-1].startswith("b") \
        and rest[-1][1:].isdigit() else "_".join(rest)
    batch = int(rest[-1][1:]) if rest and rest[-1].startswith("b") \
        and rest[-1][1:].isdigit() else None
    if solver not in ("default_mg", "best_mg", "mixed_bicgstab"):
        # fallback: known solver names
        for cand in ("mixed_bicgstab", "default_mg", "best_mg"):
            if cand in stem:
                solver = cand
                break
    meta = (summary or {}).get("metadata") or {}
    summary = summary or {}
    source_count = summary.get("source_count", meta.get("source_count"))
    if source_count is None:
        source_type = summary.get("source_type", meta.get("source_type"))
        if source_type in ("point", "wall"):
            # Legacy huzc drivers ran the fixed 12 spin*color source block
            # without recording source_count in the timing summary.
            source_count = 12
        else:
            t_list = summary.get("t_list", meta.get("t_list")) or []
            source_range = summary.get("source_range",
                                       meta.get("source_range")) or []
            if t_list and source_range:
                source_count = 4 * len(t_list) * len(source_range)
    skip_postprocess = summary.get("skip_postprocess",
                                   meta.get("skip_postprocess"))
    compromise = (lattice == "L48" and (
        m_comp is not None
        or source_count is not None and int(source_count) != 12
        or bool(skip_postprocess)))
    return {"lattice": lattice, "backend": backend, "source": source,
            "solver": solver, "batch": batch,
            "compromise": bool(compromise),
            "source_count": (int(source_count)
                             if source_count is not None else None),
            "compromise_source_count": (int(source_count)
                                        if source_count is not None else None),
            "compromise_tag": compromise_tag,
            "skip_postprocess": (bool(skip_postprocess)
                                 if skip_postprocess is not None else None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(REPO / "data/tmp/t7/logs"))
    ap.add_argument("--out", default=str(REPO / "data/tmp/t7/summary.json"))
    args = ap.parse_args()
    log_dir = Path(args.logs)
    rows = []
    for path in sorted(log_dir.glob("*.log")):
        if not path.name.startswith(("L24_", "L32_", "L48_")):
            continue
        try:
            parsed = (_parse_quda(path) if "_quda_" in path.name
                      else _parse_qcu(path))
        except Exception as exc:
            parsed = {"kind": "error", "error": repr(exc)}
        if parsed.get("kind") == "qcu" and not parsed.get("summary") \
                and not parsed.get("solves"):
            continue
        if parsed.get("kind") == "quda" and not parsed.get("summary") \
                and not parsed.get("convergence"):
            continue
        row = _classify(path, parsed.get("summary"))
        row.update(parsed)
        rows.append(row)
    out = Path(args.out)
    out.write_text(json.dumps({"runs": rows}, indent=2, default=str))
    csv_path = out.with_suffix(".csv")
    fields = ["lattice", "backend", "source", "solver", "batch", "log",
              "host", "job_id", "compromise", "compromise_source_count",
              "skip_postprocess", "iterations_min", "iterations_max",
              "max_true_residual", "peak_used_bytes", "device_memory_used_mib"]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            its = row.get("iterations") or []
            flat["iterations_min"] = min(its) if its else None
            flat["iterations_max"] = max(its) if its else None
            writer.writerow(flat)
    print(f"wrote {out} and {csv_path} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
