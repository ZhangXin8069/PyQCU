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


def _parse_peak_rows(text: str, prefix: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        m = re.search(
            r"phase=(\S+) min_free=(\S+) total=(\S+) peak_used=(\S+) "
            r"samples=(\d+) torch_max_allocated=(\S+) "
            r"torch_max_reserved=(\S+)", line)
        if not m:
            continue
        def _int_or_none(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
        rows.append({
            "phase": m.group(1),
            "min_free": _int_or_none(m.group(2)),
            "total": _int_or_none(m.group(3)),
            "peak_used": _int_or_none(m.group(4)),
            "samples": int(m.group(5)),
            "torch_max_allocated": _int_or_none(m.group(6)),
            "torch_max_reserved": _int_or_none(m.group(7)),
        })
    return rows


def _peak_summary(rows: list[dict]) -> dict:
    if not rows:
        return {
            "peak_method": "legacy_stage_snapshot",
            "peak_rows": [],
            "solve_peak_used_bytes": None,
            "warmup_peak_used_bytes": None,
            "postprocess_peak_used_bytes": None,
            "whole_peak_used_bytes": None,
            "peak_phase": None,
            "peak_samples": None,
            "torch_max_allocated_bytes": None,
            "torch_max_reserved_bytes": None,
        }

    def _max_phase(prefixes):
        sel = [r for r in rows if r["phase"].startswith(prefixes)
               and r.get("peak_used") is not None]
        if not sel:
            return None
        return max(sel, key=lambda r: r["peak_used"])

    solve = _max_phase(("solve", "quda_invert"))
    warm = _max_phase(("quda_tuning_warmup", "qcu_tune"))
    post = _max_phase(("postprocess", "contraction"))
    whole = _max_phase(("",))
    alloc = [r["torch_max_allocated"] for r in rows
             if r.get("torch_max_allocated") is not None]
    reserved = [r["torch_max_reserved"] for r in rows
                if r.get("torch_max_reserved") is not None]
    return {
        "peak_method": "continuous_sampler_10ms",
        "peak_rows": rows,
        "solve_peak_used_bytes": solve["peak_used"] if solve else None,
        "warmup_peak_used_bytes": warm["peak_used"] if warm else None,
        "postprocess_peak_used_bytes": post["peak_used"] if post else None,
        "whole_peak_used_bytes": whole["peak_used"] if whole else None,
        "peak_phase": whole["phase"] if whole else None,
        "peak_samples": whole["samples"] if whole else None,
        "torch_max_allocated_bytes": max(alloc) if alloc else None,
        "torch_max_reserved_bytes": max(reserved) if reserved else None,
    }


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
    qcfg = {}
    for key, pat in (
            ("log_dof_list", r"self\.dof_list:(\[[^\]]*\])"),
            ("log_lat_size_list", r"self\.lat_size_list:(\[\[.*?\]\])"),
            ("log_num_restart", r"num_restart:(\d+)"),
            ("log_tol", r"\btol:([-+0-9.eE]+)"),
            ("log_max_iter", r"max_iter:(\d+)"),
            ("log_Lt_full", r"Lt_full:(\d+)"),
            ("log_mg_grid_size", r"mg_grid_size:(\[[^\]]*\])"),
            ("log_smoother", r"smoother:(\S+)"),
            ("log_cycle", r"cycle:(\S+)")):
        m = re.search(pat, text, re.M)
        if m:
            val = m.group(1)
            if key in ("log_num_restart", "log_max_iter", "log_Lt_full"):
                qcfg[key] = int(val)
            elif key == "log_tol":
                try:
                    qcfg[key] = float(val)
                except ValueError:
                    qcfg[key] = val
            elif key in ("log_dof_list", "log_mg_grid_size",
                         "log_lat_size_list"):
                qcfg[key] = _literal_list(val)
            else:
                qcfg[key] = val
    m = re.search(
        r"MG_INIT_COMPLETE:\s*(\d+) levels, Lt_full=(\d+), "
        r"num_restart=(\d+), smoother=(\w+), cycle=(\w+)", text)
    if m:
        qcfg["log_mg_levels"] = int(m.group(1))
        qcfg["log_mg_Lt_full"] = int(m.group(2))
        qcfg["log_mg_num_restart"] = int(m.group(3))
        qcfg["log_mg_smoother"] = m.group(4)
        qcfg["log_mg_cycle"] = m.group(5)
    m = re.search(
        r"Legacy-MultiGrid levels=(\d+), coarsest=(\[[^\]]*\]), "
        r"next=(\[[^\]]*\]), volume=(\d+)", text)
    if m:
        qcfg["log_mg_levels_warning"] = int(m.group(1))
        qcfg["log_coarsest"] = _literal_list(m.group(2))
        qcfg["log_next"] = _literal_list(m.group(3))
        qcfg["log_coarse_volume"] = int(m.group(4))
    solve_first = next((ln for ln in text.splitlines()
                        if ln.startswith("PYQCU_REF_SOLVE ")), "")
    for key, pat in (
            ("log_solve_mode", r"\bmode=(\S+)"),
            ("log_native_multi_rhs_kernel", r"\bnative_multi_rhs_kernel=(\S+)"),
            ("log_batch_kernel_granularity", r"\bbatch_kernel_granularity=(\S+)"),
            ("log_native_rhs_tile", r"\bnative_rhs_tile=(\S+)"),
            ("log_native_group_solver", r"\bnative_group_solver=(\S+)"),
            ("log_native_multi_rhs_scope", r"\bnative_multi_rhs_scope=(\S+)")):
        mm = re.search(pat, solve_first)
        if mm:
            qcfg[key] = mm.group(1)
    peak_info = _peak_summary(_parse_peak_rows(text, "PYQCU_REF_PEAK "))
    return {
        "kind": "qcu",
        "qcu_log_config": qcfg,
        **peak_info,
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
    qcfg = {}
    m_cfg = re.search(
        r"solver=(\S+) multigrid=(\S+) n_level=(\d+) "
        r"geo_block_size=(\[\[.*?\]\]) n_vec=(\[.*?\]) "
        r"nu_pre=(\[.*?\]) nu_post=(\[.*?\]) smoother=(\S+) "
        r"enable_tuning=(\S+) resource_path=(\S*)", text)
    if m_cfg:
        qcfg["log_solver"] = m_cfg.group(1)
        qcfg["log_multigrid"] = m_cfg.group(2)
        qcfg["log_n_level"] = int(m_cfg.group(3))
        qcfg["log_geo_block_size"] = _literal_list(m_cfg.group(4))
        qcfg["log_n_vec"] = _literal_list(m_cfg.group(5))
        qcfg["log_nu_pre"] = _literal_list(m_cfg.group(6))
        qcfg["log_nu_post"] = _literal_list(m_cfg.group(7))
        qcfg["log_smoother"] = m_cfg.group(8)
        qcfg["log_enable_tuning"] = m_cfg.group(9)
        qcfg["log_resource_path"] = m_cfg.group(10)
    m_init = re.search(r"PYQCU::(?:HUZC|SUSH)_REF_QUDA: init (.+)", text)
    if m_init:
        line = m_init.group(1)
        for key, pat in (
                ("log_ens", r"\bens=(\d+)"), ("log_conf_id", r"\bconf=(\d+)"),
                ("log_cfg_id", r"\bcfg=(\d+)"),
                ("log_mass", r"\bmass=([-+0-9.eE]+)"),
                ("log_csw", r"\bcsw=([-+0-9.eE]+)"),
                ("log_tol", r"\btol=([-+0-9.eE]+)"),
                ("log_torch", r"\btorch=(\S+)"),
                ("log_pyquda", r"\bpyquda=(\S+)"),
                ("log_rank", r"\brank=(\d+)"), ("log_size", r"\bsize=(\d+)")):
            mm = re.search(pat, line)
            if mm:
                qcfg[key] = (int(mm.group(1))
                             if key in ("log_ens", "log_conf_id", "log_cfg_id",
                                        "log_rank", "log_size")
                             else mm.group(1))
        for key, pat in (
                ("log_device", r"\bdevice=(\S+)"),
                ("log_backend", r"\bbackend=(\S+)")):
            mm = re.search(pat, line)
            if mm:
                qcfg[key] = mm.group(1)
    req = re.findall(r"requested\s*=\s*([-+0-9.eE]+)", text)
    if req:
        try:
            qcfg["log_requested_tol"] = float(req[-1])
        except ValueError:
            pass
    peak_info = _peak_summary(_parse_peak_rows(text, "QUDA_REF_PEAK "))
    return {
        "kind": "quda",
        "quda_log_config": qcfg,
        **peak_info,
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
