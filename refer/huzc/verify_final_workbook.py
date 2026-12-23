#!/usr/bin/env python3
"""Read back and verify docs/PyQCU_final_measurements_20261223.xlsx."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from openpyxl import load_workbook

REPO = Path(__file__).resolve().parents[2]
DEFAULT = REPO / "docs" / "PyQCU_final_measurements_20261223.xlsx"
REQUIRED = [
    "00_README", "01_Dashboard", "02_Summary_Matrix", "03_Details",
    "04_Stage_Breakdown", "05_Iterations_Residual", "06_Clean_Memory",
    "07_CPU_Comparison", "08_Config_Identity", "09_Tune_Evidence",
    "10_Job_Ledger", "11_Evidence_Notes", "12_Chart_Data",
    "13_QUDA_QCU_Ratio", "14_QUDA_Config", "15_QCU_Config",
    "16_Peak_Memory_Method",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(DEFAULT))
    args = ap.parse_args()
    path = Path(args.xlsx)
    wb = load_workbook(path, data_only=False)
    missing = [name for name in REQUIRED if name not in wb.sheetnames]
    rows = {}
    for name in wb.sheetnames:
        ws = wb[name]
        rows[name] = [ws.max_row, ws.max_column, len(ws._charts)]
    summary_path = REPO / "data/tmp/t7/summary.json"
    summary_runs = 0
    if summary_path.exists():
        summary_runs = len(json.loads(summary_path.read_text()).get("runs", []))
    failures: list[str] = []
    if missing:
        failures.append(f"missing sheets: {missing}")
    ws_sum = wb["02_Summary_Matrix"]
    headers = [ws_sum.cell(row=4, column=c).value
               for c in range(1, ws_sum.max_column + 1)]
    expected_headers = [
        "lattice", "backend", "source", "solver", "batch_or_mode", "log",
        "setup_s", "solve_s", "total_s", "iterations",
        "max_true_residual", "peak_used_MiB", "gate_events",
        "setup_plus_solve_s", "residual_gate_formula", "compromise_marker",
        "source_count", "alignment_note", "solve_s_per_source",
        "memory_config", "quda_device_used_MiB", "peak_method",
        "solve_peak_used_MiB", "postprocess_peak_used_MiB",
        "whole_peak_used_MiB", "torch_max_allocated_MiB",
        "torch_max_reserved_MiB", "peak_phase", "peak_samples",
        "legacy_snapshot_peak_MiB"]
    if headers[:len(expected_headers)] != expected_headers:
        failures.append(f"summary headers mismatch: {headers}")
    summary_rows = ws_sum.max_row - 4
    if summary_rows != 54:
        failures.append(f"summary matrix rows {summary_rows} != 54")
    formula_count = 0
    compromise_rows = 0
    for r in range(5, ws_sum.max_row + 1):
        n = ws_sum.cell(row=r, column=14).value
        o = ws_sum.cell(row=r, column=15).value
        marker = ws_sum.cell(row=r, column=16).value
        src_count = ws_sum.cell(row=r, column=17).value
        alignment = ws_sum.cell(row=r, column=18).value
        per_src = ws_sum.cell(row=r, column=19).value
        mem_cfg = ws_sum.cell(row=r, column=20).value
        peak = ws_sum.cell(row=r, column=12).value
        peak_method = ws_sum.cell(row=r, column=22).value
        solve_peak = ws_sum.cell(row=r, column=23).value
        if isinstance(n, str) and n.startswith("="):
            formula_count += 1
        if isinstance(o, str) and o.startswith("=IF("):
            formula_count += 1
        if marker and "temporary compromise" in str(marker):
            compromise_rows += 1
        mode = ws_sum.cell(row=r, column=5).value
        if mode != "MISSING":
            if not isinstance(src_count, (int, float)) or src_count <= 0:
                failures.append(f"missing/invalid source_count at row {r}")
            if not alignment:
                failures.append(f"missing alignment_note at row {r}")
            if not isinstance(per_src, (int, float)):
                failures.append(f"missing solve_s_per_source at row {r}")
            if not isinstance(peak, (int, float)):
                failures.append(f"missing peak_used_MiB at row {r}")
            if not mem_cfg:
                failures.append(f"missing memory_config at row {r}")
            if not peak_method:
                failures.append(f"missing peak_method at row {r}")
            if peak_method == "continuous_sampler_10ms" and solve_peak is None:
                failures.append(f"continuous peak missing solve_peak at row {r}")
    # Verify source-count alignment on the ratio sheet.
    ws_ratio = wb["13_QUDA_QCU_Ratio"]
    ratio_headers = [ws_ratio.cell(row=4, column=c).value
                     for c in range(1, ws_ratio.max_column + 1)]
    expected_ratio_headers = [
        "lattice", "source", "solver", "qcu_log", "quda_log",
        "qcu_source_count", "quda_source_count", "qcu_solve_s", "quda_solve_s",
        "qcu_solve_s_per_source", "quda_solve_s_per_source",
        "solve_ratio_qcu_over_quda", "qcu_total_s", "quda_total_s",
        "total_ratio_qcu_over_quda", "qcu_setup_s", "quda_setup_s",
        "comparison_group", "comparability_note",
        "qcu_peak_used_MiB", "quda_peak_used_MiB", "quda_device_used_MiB",
        "peak_ratio_qcu_over_quda", "qcu_memory_config", "quda_memory_config",
        "memory_alignment_note", "qcu_peak_method", "quda_peak_method",
        "qcu_legacy_snapshot_peak_MiB", "quda_legacy_snapshot_peak_MiB"]
    if ratio_headers[:len(expected_ratio_headers)] != expected_ratio_headers:
        failures.append(f"ratio headers mismatch: {ratio_headers}")
    aligned_full = aligned_comp = unaligned = 0
    for r in range(5, ws_ratio.max_row + 1):
        qs = ws_ratio.cell(row=r, column=6).value
        ds = ws_ratio.cell(row=r, column=7).value
        ratio = ws_ratio.cell(row=r, column=12).value
        group = ws_ratio.cell(row=r, column=18).value
        note = ws_ratio.cell(row=r, column=19).value
        q_peak = ws_ratio.cell(row=r, column=20).value
        d_peak = ws_ratio.cell(row=r, column=21).value
        peak_ratio = ws_ratio.cell(row=r, column=23).value
        if group == "UNALIGNED":
            unaligned += 1
            if ratio is not None:
                failures.append(f"unaligned solve ratio should be blank at row {r}")
            if peak_ratio is not None:
                failures.append(f"unaligned peak ratio should be blank at row {r}")
            if qs == ds:
                failures.append(f"unaligned row has equal sources at row {r}")
        else:
            if qs is None or qs != ds:
                failures.append(f"aligned row source mismatch at row {r}")
            if ratio is None:
                failures.append(f"aligned row missing solve ratio at row {r}")
            if q_peak is None or d_peak is None or peak_ratio is None:
                failures.append(f"aligned row missing peak memory/ratio at row {r}")
            if group.startswith("full"):
                aligned_full += 1
            else:
                aligned_comp += 1
            if note is None:
                failures.append(f"aligned row missing note at row {r}")
    if unaligned == 0:
        failures.append("expected at least one UNALIGNED ratio row")
    # Verify explicit QUDA config sheet covers all QUDA runs and required params.
    ws_qcfg = wb["14_QUDA_Config"]
    qheaders = [ws_qcfg.cell(row=4, column=c).value
                for c in range(1, ws_qcfg.max_column + 1)]
    required_qfields = [
        "solver", "multigrid", "levels", "mg_block", "nvec", "nu_pre",
        "nu_post", "smoother", "sloppy_precision", "mrhs", "max_iter", "tol",
        "solve_tol", "mass", "csw", "source_count", "lattice", "grid",
        "local_shape", "dtype"]
    for field in required_qfields:
        if field not in qheaders:
            failures.append(f"QUDA config missing column {field}")
    if summary_path.exists():
        quda_runs = sum(
            1 for r in json.loads(summary_path.read_text()).get("runs", [])
            if str(r.get("backend")) == "quda")
        qrows = ws_qcfg.max_row - 4
        if qrows != quda_runs:
            failures.append(f"QUDA config rows {qrows} != QUDA runs {quda_runs}")
    ws_qccfg = wb["15_QCU_Config"]
    ccheaders = [ws_qccfg.cell(row=4, column=c).value
                 for c in range(1, ws_qccfg.max_column + 1)]
    required_ccfields = [
        "solver", "levels", "outer", "smoother", "mu_pre", "mu_post",
        "dof", "mg_grid", "mixed_precision", "fine64", "coarse_c64",
        "mrhs_batch", "max_iter", "tol", "mass", "csw", "source_count",
        "lattice", "grid", "local_shape", "dtype", "log_dof_list",
        "log_max_iter", "log_tol", "log_mg_levels", "log_solve_mode"]
    for field in required_ccfields:
        if field not in ccheaders:
            failures.append(f"QCU config missing column {field}")
    if summary_path.exists():
        qcu_runs = sum(
            1 for r in json.loads(summary_path.read_text()).get("runs", [])
            if str(r.get("backend")) == "qcu")
        crows = ws_qccfg.max_row - 4
        if crows != qcu_runs:
            failures.append(f"QCU config rows {crows} != QCU runs {qcu_runs}")
    dashboard = wb["01_Dashboard"]
    chart_count = len(dashboard._charts)
    if chart_count < 4:
        failures.append(f"dashboard charts {chart_count} < 4")
    # Cross-check all 54 summary-matrix cells against raw summary JSON values.
    sample_checks = 0
    if summary_path.exists():
        runs = json.loads(summary_path.read_text()).get("runs", [])
        detail = wb["03_Details"]
        detail_logs = {detail.cell(row=r, column=7).value: r
                       for r in range(5, detail.max_row + 1)}
        for run in runs:
            if run.get("log") not in detail_logs:
                failures.append(f"detail row missing for {run.get('log')}")
                continue
            r = detail_logs[run.get("log")]
            if detail.cell(row=r, column=1).value != run.get("lattice"):
                failures.append(f"lattice mismatch at {run.get('log')}")
        by_cell = {}
        for run in runs:
            key = (str(run.get("lattice")), str(run.get("backend")),
                   str(run.get("source")), str(run.get("solver")))
            by_cell.setdefault(key, []).append(run)

        def _select(key):
            rows = by_cell.get(key, [])
            if not rows:
                return None
            if key[1] == "qcu":
                return max(rows, key=lambda r: (
                    r.get("source_count", r.get("compromise_source_count")) or 0,
                    -(_stage_split(r)[1] or float("inf")),
                    r.get("batch") or 0,
                    1 if r.get("skip_postprocess") else 0))
            return rows[0]

        def _stage_split(run):
            stages = {}
            if run.get("kind") == "quda":
                for item in (run.get("summary", {}) or {}).get("stages", []) or []:
                    name = str(item.get("stage", ""))
                    stages[name] = stages.get(name, 0.0) + float(item.get("seconds", 0.0))
                solve = sum(v for k, v in stages.items()
                            if k.startswith(("quda_invert", "quda_solve")))
                setup = sum(v for k, v in stages.items()
                            if not k.startswith(("quda_invert", "quda_solve",
                                                 "propagator_assemble",
                                                 "contraction", "pickle_save")))
            else:
                stages = run.get("stages", {}) or {}
                setup = float(stages.get("mrhs_init", 0.0) or 0.0)
                solve = sum(v for k, v in stages.items()
                            if str(k).startswith("mrhs_solve"))
            total = float((run.get("summary", {}) or {}).get("total_seconds", 0.0) or 0.0)
            return setup, solve, total

        for row in ws_sum.iter_rows(min_row=5, max_row=58, values_only=True):
            lat, be, src, sol, mode, log, setup, solve, total, its, res = row[:11]
            selected = _select((str(lat), str(be), str(src), str(sol)))
            if selected is None:
                if mode != "MISSING":
                    failures.append(f"cell missing raw run: {lat}/{be}/{src}/{sol}")
                continue
            s0, sv, tt = _stage_split(selected)
            if log != selected.get("log"):
                failures.append(f"log mismatch {lat}/{be}/{src}/{sol}: {log}")
            for label, value, ref in (
                    ("setup", setup, s0), ("solve", solve, sv),
                    ("total", total, tt),
                    ("residual", res, selected.get("max_true_residual"))):
                if value is None or ref is None or abs(float(value) - float(ref)) > 1e-9 * max(1.0, abs(float(ref))):
                    failures.append(
                        f"{label} mismatch {lat}/{be}/{src}/{sol}: "
                        f"{value} != {ref}")
            sample_checks += 1
    report = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sheets": wb.sheetnames,
        "missing_sheets": missing,
        "sheets_dimensions_charts": rows,
        "summary_runs": summary_runs,
        "summary_rows": summary_rows,
        "summary_formula_cells": formula_count,
        "l48_compromise_marker_rows": compromise_rows,
        "dashboard_charts": chart_count,
        "ratio_aligned_full": aligned_full,
        "ratio_aligned_compromise": aligned_comp,
        "ratio_unaligned": unaligned,
        "sample_cross_checks": sample_checks,
        "failures": failures,
    }
    print(json.dumps(report, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
