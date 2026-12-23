#!/usr/bin/env python3
"""Build the consolidated L32 production 4-rank workbook (2026-12-22).

Inputs (existing measurement records; no re-measurement):
* data/refer_runs/huzc/L32/l32_prod_040_qcu_summary.json
* data/refer_runs/huzc/L32/qcu_tune_040.json
* data/refer_runs/huzc/L32/compare_*.json
* refer/huzc/runs/huzc_L32_quda_mrhs1_tuned_040.log
* data/refer_runs/huzc/L32/quda_tunecache_040/tunecache.tsv

Output: docs/L32_latest_measurements_20261222.xlsx

Run::

    PYTHONPATH=data/tmp/l32-workbook-pydeps \
        python refer/huzc/make_l32_workbook.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.data_source import AxDataSource, StrRef
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

REPO = Path(__file__).resolve().parents[2]
L32 = REPO / "data" / "refer_runs" / "huzc" / "L32"
OUT = REPO / "docs" / "L32_latest_measurements_20261222.xlsx"

BLUE = "1F4E78"
MID_BLUE = "2F5597"
GREEN = "548235"
LIGHT_GREEN = "E2EFDA"
LIGHT_RED = "F8CBAD"
GREY = "F2F2F2"
WHITE = "FFFFFF"
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CHART_COLORS = ["2E75B6", "70AD47", "ED7D31", "A5A5A5", "FFC000",
                "5B9BD5", "8064A2", "C00000"]


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_quda(filename: str = "huzc_L32_quda_mrhs1_tuned_040.log") -> dict:
    path = REPO / "refer/huzc/runs" / filename
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("QUDA_REF_TIMING_SUMMARY "):
            return json.loads(line[len("QUDA_REF_TIMING_SUMMARY "):])
    raise RuntimeError(f"no QUDA_REF_TIMING_SUMMARY in {path}")


def _parse_bi_convergence(filename: str) -> dict:
    import re
    path = REPO / "refer/huzc/runs" / filename
    pat = re.compile(
        r"BiCGstab: Convergence at (\d+) iterations, n = (\d+), "
        r"L2 relative residual: iterated = ([0-9.eE+-]+), "
        r"true = ([0-9.eE+-]+)")
    slices: dict[int, list[tuple[int, float]]] = {}
    current: list[tuple[int, float]] = []
    warmup: list[tuple[int, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pat.search(line)
        if match:
            current.append((int(match.group(1)), float(match.group(4))))
            continue
        if "QUDA_REF_STAGE_TIMING stage=quda_tuning_warmup[" in line:
            warmup, current = current, []
        elif "QUDA_REF_STAGE_TIMING stage=quda_invert[tsrc=" in line:
            tsrc = int(re.search(r"tsrc=(\d+)", line).group(1))
            slices[tsrc] = current
            current = []
    rows = [row for values in slices.values() for row in values]
    if not rows:
        raise RuntimeError(f"no BiCGstab convergence rows in {path}")
    iterations = [row[0] for row in rows]
    residuals = [row[1] for row in rows]
    import statistics
    return {
        "slices": {str(key): {
            "iterations_min": min(r[0] for r in value),
            "iterations_max": max(r[0] for r in value),
            "iterations_mean": statistics.mean(r[0] for r in value),
            "residual_min": min(r[1] for r in value),
            "residual_max": max(r[1] for r in value),
        } for key, value in slices.items()},
        "iterations_min": min(iterations),
        "iterations_max": max(iterations),
        "iterations_mean": statistics.mean(iterations),
        "residual_min": min(residuals),
        "residual_max": max(residuals),
    }


def _sheet(ws, title: str, subtitle: str, *, merge_cols: int = 12):
    ws.sheet_view.showGridLines = False
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, size=14, color=WHITE)
    ws["A1"].fill = PatternFill("solid", fgColor=BLUE)
    ws["A1"].alignment = Alignment(vertical="center")
    ws.merge_cells(start_row=1, start_column=1, end_row=1,
                   end_column=merge_cols)
    ws.row_dimensions[1].height = 24
    ws["A2"] = subtitle
    ws["A2"].font = Font(italic=True, size=9, color="404040")
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=2, start_column=1, end_row=2,
                   end_column=merge_cols)
    ws.row_dimensions[2].height = 32
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def _row_height(values, widths: dict[int, float]) -> float:
    lines = 1
    for col, value in enumerate(values, start=1):
        if value is None:
            continue
        text = str(value)
        width = max(8.0, float(widths.get(col, 14.0)))
        chars = max(6, int(width * 1.05))
        n = 0
        for part in text.splitlines() or [""]:
            n += max(1, math.ceil(len(part) / chars))
        lines = max(lines, n)
    return min(160.0, max(16.0, lines * 13.2 + 4.0))


def _table(ws, start_row: int, headers: list[str], rows: list[list],
           *, widths: dict[int, float] | None = None,
           formats: dict[int, str] | None = None,
           header_fill: str = BLUE) -> int:
    widths = widths or {i: 14.0 for i in range(1, len(headers) + 1)}
    for col, width in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = width
    for col, text in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=col, value=text)
        cell.font = Font(bold=True, color=WHITE, size=10)
        cell.fill = PatternFill("solid", fgColor=header_fill)
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[start_row].height = _row_height(headers, widths)
    for r_index, row in enumerate(rows, start=start_row + 1):
        ws.row_dimensions[r_index].height = _row_height(row, widths)
        for c_index, value in enumerate(row, start=1):
            cell = ws.cell(row=r_index, column=c_index, value=value)
            cell.border = BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.font = Font(size=10)
            if formats and c_index in formats:
                cell.number_format = formats[c_index]
            if isinstance(value, str) and value == "PASS":
                cell.fill = PatternFill("solid", fgColor=LIGHT_GREEN)
            elif isinstance(value, str) and value == "FAIL":
                cell.fill = PatternFill("solid", fgColor=LIGHT_RED)
            elif r_index % 2 == 0:
                cell.fill = PatternFill("solid", fgColor=GREY)
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    ws.auto_filter.ref = (
        f"A{start_row}:{get_column_letter(len(headers))}{start_row + len(rows)}")
    return start_row + len(rows) + 2


def _set_str_categories(chart, ref: Reference):
    range_str = str(ref)
    for series in chart.series:
        series.cat = AxDataSource(strRef=StrRef(f=range_str))


def _add_bar(target_ws, data_ws, title: str, cat_ref: Reference,
             header_row: int, first_row: int, data_cols: list[int],
             anchor: str, *, y_title: str = "", log: bool = False,
             stacked: bool = False, width: float = 13.5,
             height: float = 7.8, labels: bool = False):
    n_cats = cat_ref.max_row - cat_ref.min_row + 1
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = title
    chart.width = width
    chart.height = height
    chart.y_axis.title = y_title
    chart.y_axis.delete = False
    chart.x_axis.delete = False
    if log:
        chart.y_axis.scaling.logBase = 10
    if stacked:
        chart.grouping = "stacked"
        chart.overlap = 100
    for index, col in enumerate(data_cols):
        ref = Reference(data_ws, min_col=col, min_row=header_row,
                        max_row=first_row + n_cats - 1)
        chart.add_data(ref, titles_from_data=True)
        color = CHART_COLORS[index % len(CHART_COLORS)]
        series = chart.series[-1]
        series.graphicalProperties.solidFill = color
        series.graphicalProperties.line.solidFill = color
    _set_str_categories(chart, cat_ref)
    if len(chart.series) == 1:
        chart.legend = None
    else:
        chart.legend.position = "b"
    if labels:
        chart.dLbls = DataLabelList()
        chart.dLbls.showVal = True
    target_ws.add_chart(chart, anchor)
    return chart



def _load_quda_sweep() -> list[dict]:
    """Load completed QUDA L32 MG/BiCG config-sweep benchmark reports."""
    sweep_dir = L32 / "quda_mg_sweep_040"
    rows: list[dict] = []
    if not sweep_dir.is_dir():
        return rows
    for path in sorted(sweep_dir.glob("*.json")):
        payload = _load_json(path)
        cfg = payload.get("config", {}) or {}
        ranks = (payload.get("mpi") or {}).get("ranks") or []
        contract = (ranks[0].get("parameter_contract") or {}) if ranks else {}
        phases = payload.get("phases", {}) or {}
        steady = ((phases.get("steady") or {}).get("distributed_wall") or {})
        warm = ((phases.get("warmups") or {}).get("distributed_wall") or {})
        setup = ((phases.get("gauge_load_setup") or {}).get("median_seconds"))
        samples = (phases.get("steady") or {}).get("samples") or []
        first = samples[0] if samples else {}
        controls = contract.get("mg_controls") or {}
        rows.append({
            "tag": path.stem,
            "status": payload.get("status"),
            "solver": cfg.get("solver") or contract.get("solver"),
            "levels": cfg.get("levels") or contract.get("levels"),
            "nvec": cfg.get("nvec_requested") or contract.get("nvec_requested"),
            "mg_block": cfg.get("mg_block") or contract.get("mg_block"),
            "nu_pre": controls.get("nu_pre_requested"),
            "nu_post": controls.get("nu_post_requested"),
            "smoother": controls.get("smoother_requested", "auto"),
            "sloppy": cfg.get("cuda_sloppy_precision") or contract.get("cuda_sloppy_precision"),
            "setup_s": setup,
            "warmup_s": warm.get("median_seconds"),
            "steady_s": steady.get("median_seconds"),
            "steady_mad_s": steady.get("mad_seconds"),
            "iterations": (first.get("iterations_by_rank") or [None])[0],
            "true_res_max": first.get("true_res_max"),
            "tuning": (payload.get("tuning") or {}).get("enabled"),
            "report": str(path.relative_to(REPO)),
        })
    return rows


def _prepare():
    summary = _load_json(L32 / "l32_prod_040_qcu_summary.json")
    tune = _load_json(L32 / "qcu_tune_040.json")
    quda = _parse_quda()
    quda_bicg = _parse_quda("huzc_L32_quda_bicg_mixed_m6_040.log")
    quda_bicg_stats = _parse_bi_convergence(
        "huzc_L32_quda_bicg_mixed_m6_040.log")
    comparisons = {p.name: _load_json(p)
                   for p in sorted(L32.glob("compare_*.json"))}
    tune_row = next(iter(tune["rows"].values()))
    samples = tune_row["samples"]
    winner = tune_row["best_label"]
    c = comparisons
    meta = {
        "default_mg": dict(
            label="Default MG", job="76313192", elapsed="00:06:58",
            elapsed_s=418,
            config="Legacy-MG levels=2, fgmres+mr, mu_pre 0 / mu_post 20, dof 12,20, mg_grid 4x4x4x4, in-run",
            cpu_rel_l2=c["compare_quda_vs_qcu_default_mg_040.json"]["rows"][0]["relative_l2"],
            cpu_rel_inf=c["compare_quda_vs_qcu_default_mg_040.json"]["rows"][0]["relative_inf"],
            cpu_status="PASS", host_rss_gib=2.62, native_multi_rhs=True,
            mode="mrhs_shared_setup", gate_disabled_lines=0,
            note="baseline Legacy-MG; no tune"),
        "best_mg": dict(
            label="Best MG", job="76313685", elapsed="00:08:19",
            elapsed_s=499,
            config="Legacy-MG levels=2, tune winner fgmres-mu10 (mu_pre 0 / mu_post 10), dof 12,20, mg_grid 4x4x4x4, in-run",
            cpu_rel_l2=c["compare_quda_vs_qcu_best_mg_040.json"]["rows"][0]["relative_l2"],
            cpu_rel_inf=c["compare_quda_vs_qcu_best_mg_040.json"]["rows"][0]["relative_inf"],
            cpu_status="PASS", host_rss_gib=2.64, native_multi_rhs=True,
            mode="mrhs_shared_setup", gate_disabled_lines=0,
            note="includes one 48-src run with tune sweep 133.546 s"),
        "mixed_bicgstab": dict(
            label="Mixed BiCGStab", job="76314347", elapsed="00:08:24",
            elapsed_s=504,
            config="Standalone Clover BiCGStab levels=1, default mixed precision PYQCU_CLOVER_BISTABCG_MIXED=1, batch=1",
            cpu_rel_l2=c["compare_quda_vs_qcu_bicg_mixed_b1_040.json"]["rows"][0]["relative_l2"],
            cpu_rel_inf=c["compare_quda_vs_qcu_bicg_mixed_b1_040.json"]["rows"][0]["relative_inf"],
            cpu_status="PASS", host_rss_gib=2.22, native_multi_rhs=False,
            mode="single_source_fallback", gate_disabled_lines=0,
            note="default mixed precision BiCGStab (hard convention)"),
        "quda_bicg_mixed": dict(
            label="QUDA mixed BiCGStab", job="76337374", elapsed="00:05:34",
            elapsed_s=334,
            config="QUDA BiCGStab mixed precision (--solver bicgstab --sloppy-precision single --mrhs 6), tuning on",
            cpu_rel_l2=c["compare_quda_bicg_mixed_m6_vs_qcu_best_mg_040.json"]["rows"][0]["relative_l2"],
            cpu_rel_inf=c["compare_quda_bicg_mixed_m6_vs_qcu_best_mg_040.json"]["rows"][0]["relative_inf"],
            cpu_status="PASS", host_rss_gib=round(3725072 * 1024 / (1024 ** 3), 4),
            native_multi_rhs=None, mode="QUDA --mrhs 6 (2x6 per tslice)",
            gate_disabled_lines=0,
            note="new measured QUDA arm; 48 src, same L32 4-DCU protocol"),
        "quda_tuned_mg": dict(
            label="QUDA MG n6/post8/mrhs1", job="76314875", elapsed="00:20:48",
            elapsed_s=1248,
            config="QUDA reference MG, nvec=6, mg-block 2x2x2x2, nu_pre=0, nu_post=8, tuning on, --mrhs 1",
            cpu_rel_l2=None, cpu_rel_inf=None, cpu_status="reference",
            host_rss_gib=round(3794336 * 1024 / (1024 ** 3), 4),
            native_multi_rhs=None, mode="QUDA --mrhs 1",
            gate_disabled_lines=0,
            note="old single reference MG config; not established best; QUDA stage sum includes pyquda_init; reported total 1212.810 s"),
    }
    arms = {}
    for key in ("default_mg", "best_mg", "mixed_bicgstab"):
        a = dict(meta[key])
        a.update(summary[key])
        a.update(
            solve_seconds=summary[key]["solve_seconds_sum"],
            solve_slices=summary[key]["solve_slices_seconds"],
            iterations_min=summary[key]["iterations_min"],
            iterations_max=summary[key]["iterations_max"],
            iterations_mean=summary[key]["iterations_mean"],
            residual_min=summary[key]["residual_min"],
            residual_max=summary[key]["residual_max"],
            iterations_note="per-source last_report rows",
            residual_note="independent/native full-operator residual gate",
        )
        arms[key] = a
    invert = [x["seconds"] for x in quda["stages"]
              if x["stage"].startswith("quda_invert")]
    a = dict(meta["quda_tuned_mg"])
    a.update(
        stages={x["stage"]: x["seconds"] for x in quda["stages"]},
        total_seconds=quda["total_seconds"],
        solve_seconds=sum(invert), solve_slices=invert,
        iterations_min=253, iterations_max=297, iterations_mean=279.7,
        residual_min=4.791e-9, residual_max=4.996e-9,
        iterations_note="GCR iterations (task book §2.6)",
        residual_note="true residual (task book §2.6)",
    )
    arms["quda_tuned_mg"] = a
    invert_b = [x["seconds"] for x in quda_bicg["stages"]
                if x["stage"].startswith("quda_invert")]
    b = dict(meta["quda_bicg_mixed"])
    b.update(
        stages={x["stage"]: x["seconds"] for x in quda_bicg["stages"]},
        total_seconds=quda_bicg["total_seconds"],
        solve_seconds=sum(invert_b), solve_slices=invert_b,
        iterations_min=quda_bicg_stats["iterations_min"],
        iterations_max=quda_bicg_stats["iterations_max"],
        iterations_mean=quda_bicg_stats["iterations_mean"],
        residual_min=quda_bicg_stats["residual_min"],
        residual_max=quda_bicg_stats["residual_max"],
        iterations_note="BiCGStab iterations per source (48 rows)",
        residual_note="true residual from BiCGStab convergence lines",
    )
    arms["quda_bicg_mixed"] = b
    return arms, samples, winner, comparisons


def _stage_categories(key: str, arm: dict) -> list[float]:
    st = arm["stages"]
    if key.startswith("quda_"):
        gauge = sum(st.get(k, 0.0) for k in
                    ("gauge_load", "stout_smear", "gamma_phase_setup"))
        setup = (st.get("pyquda_init", 0.0) + st.get("dirac_create", 0.0)
                 + st.get("load_gauge", 0.0))
        tune_s = st.get("quda_tuning_warmup[tsrc=0]", 0.0)
        solve_s = sum(v for k, v in st.items() if k.startswith("quda_invert["))
        prop = sum(v for k, v in st.items()
                   if k.startswith("propagator_assemble["))
        contr = sum(v for k, v in st.items() if k.startswith("contraction["))
        other = st.get("pickle_save", 0.0)
    else:
        gauge = sum(st.get(k, 0.0) for k in
                    ("gauge_load", "stout_smear", "gamma_phase_setup"))
        setup = st.get("mrhs_init", 0.0)
        tune_s = st.get("qcu_tune", 0.0)
        solve_s = arm["solve_seconds"]
        prop = sum(v for k, v in st.items()
                   if k.startswith("propagator_assemble["))
        contr = sum(v for k, v in st.items() if k.startswith("contraction["))
        other = st.get("mrhs_end", 0.0) + st.get("pickle_save", 0.0)
    return [round(x, 4) for x in (gauge, setup, tune_s, solve_s, prop, contr,
                                  other)]


def _build():
    arms, samples, winner, comparisons = _prepare()
    order = [("default_mg", "Default MG"), ("best_mg", "Best MG"),
             ("mixed_bicgstab", "Mixed BiCGStab"),
             ("quda_bicg_mixed", "QUDA mixed BiCGStab"),
             ("quda_tuned_mg", "QUDA MG n6/post8/mrhs1")]
    wb = Workbook()

    # 00_README
    ws = wb.active
    ws.title = "00_README"
    _sheet(ws, "PyQCU latest L32 production 4-rank measurements (2026-12-22)",
           "Consolidated workbook: 01_Dashboard contains all 9 charts and KPI/ratio tables together; supporting sheets hold exact values, config, job ledger and evidence. Times in seconds unless noted. Source evidence: logs/v20261222.txt §2.6 and data/refer_runs/huzc/L32/.")
    reader = [
        ("Scope", "Latest available L32 production 4-rank run on stab85/0.5.2 checkout (QCU kernel library 54e5f81d…; QUDA lib 0ef07a60…); 0.5.1/0.5.2 releases only ran L8 quick/release gates and did not rerun L32."),
        ("Lattice / grid", "32 x 32 x 32 x 64, grid 1 1 1 4 (local 32 x 32 x 32 x 16)"),
        ("Resources", "1 node / 4 tasks x 4 CPU / 4 DCU per job"),
        ("Gauge input", "LIME cfg11000 beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime (mass -0.277, csw 1.160920226, t-boundary -1)"),
        ("Precision / flags", "complex128; QCU c128 + PYQCU_MG_COARSE_C64=1 + PYQCU_MG_FINE64=1; in-run no MG cache; mixed-precision BiCGStab uses PYQCU_CLOVER_BISTABCG_MIXED=1"),
        ("Sources / tolerance", "t-list 0 16 32 48 = 48 sources; solver target 5e-9; acceptance gate 1e-8"),
        ("Key result", "Pure solve: QCU best MG 166.915 s vs QUDA mixed BiCGStab 179.218 s = 0.931x (QCU 1.07x faster); QCU default MG 187.456 s vs 179.218 s = 1.046x (QUDA 1.05x faster); QCU mixed BiCGStab 475.194 s vs 179.218 s = 2.652x; old single QUDA MG reference 697.550 s is 3.89x slower than QUDA mixed BiCGStab and is not established as best MG config"),
        ("Workbook sheets", "01_Dashboard (KPI + ratio + all 9 charts), 02_Summary, 03_Solve_Slices, 04_Stage_Breakdown, 05_Iterations_Residual, 06_Tune_Candidates, 07_Memory, 08_CPU_Accuracy, 09_Config, 10_Job_Ledger, 11_Evidence_Notes, 12_Chart_Data, 13_QUDA_MG_Sweep"),
        ("Caveat 1", "Reference QCU driver did not set PYQCU_MG_NV_INNER_ATOL and used dof 12 20, so mrhs_init is 168-172 s; task book §2.3 10.8 s in-run setup uses a different production config (dof 12 16 + nv-solve-atol 2e-1), not directly comparable."),
        ("Caveat 2", "QUDA mixed BiCGStab uses --mrhs 6 with QUDA_ENABLE_TUNING=1 (293-line tunecache sha256 c25c458f…); old QUDA MG reference used --mrhs 1 and 259-line tunecache sha256 646bd9fc…. QUDA MG mrhs>1 not attempted."),
        ("Caveat 3", "QUDA raw stage sums include pyquda_init and differ from reported totals (old MG: raw 1223.492 s vs total 1212.810 s; mixed BiCGStab: raw 309.945 s vs total 304.273 s); summary uses reported total, breakdown uses raw stages."),
        ("Correction", "2026-12-22 user correction: the first workbook omitted QUDA mixed BiCGStab and treated one un-compared QUDA MG reference (n6/post8/mrhs1) as tuned best; both are corrected here. Full matrix (wall/point/laplace-eigen × L24/L32/L48 × default MG/best MG/mixed BiCGStab × QUDA/QCU + QCU mrhs_batch 1/4/8/12) is tracked in task book §27.4."),
        ("Evidence source", "logs/v20261222.txt §2.6; data/refer_runs/huzc/L32/; refer/huzc/runs/huzc_L32_*_040.log"),
        ("Clean peak memory", "Every arm ran in its own isolated job (1 node / 4 DCU, no concurrent job, fresh process); QCU clean peak used = device_total - min_free from PYQCU_REF_MEM; QUDA device memory used from QUDA memory report (MiB/rank). See 07_Memory."),
        ("QUDA MG sweep", "Single-source tuned sweep: n6/post16 fastest 15.059 s / 142 it vs baseline n6/post8 18.864 s / 286 it; post12 16.535 s; post20 18.746 s; pre1post8 19.232 s; MR 21.161 s; post4 28.092 s; CG rejected (non-Hermitian); see 13_QUDA_MG_Sweep."),
        ("Generated", "2026-12-22 via refer/huzc/make_l32_workbook.py"),
    ]
    _table(ws, 4, ["item", "value"], [list(x) for x in reader],
           widths={1: 26, 2: 110})

    # 01_Dashboard (tables first; charts added after 12_Chart_Data exists)
    dws = wb.create_sheet("01_Dashboard")
    _sheet(dws, "L32 Dashboard — all methods, KPI tables and 9 charts",
           "All 9 charts are together on this sheet and use the values in 12_Chart_Data. Ratio convention is explicit in chart titles: QUDA / QCU >1 means PyQCU faster.")
    dash_widths = {1: 20, 2: 12, 3: 12, 4: 10, 5: 14, 6: 15, 7: 12, 8: 13,
                   9: 18, 10: 38}
    kpi_headers = ["arm", "solve total (s)", "total stage (s)", "it mean",
                   "residual max", "CPU rel_l2 vs QUDA", "CPU status",
                   "native_multi_rhs", "mode", "note"]
    kpi_rows = []
    for key, label in order:
        a = arms[key]
        kpi_rows.append([
            label, round(a["solve_seconds"], 3),
            round(a["total_seconds"], 3), a["iterations_mean"],
            a["residual_max"], a["cpu_rel_l2"], a["cpu_status"],
            a["native_multi_rhs"] if a["native_multi_rhs"] is not None else "N/A",
            a["mode"], a["note"],
        ])
    kpi_end = _table(dws, 4, kpi_headers, kpi_rows, widths=dash_widths,
                     formats={2: "0.000", 3: "0.000", 4: "0.0",
                              5: "0.000e+00", 6: "0.000e+00"})
    s = {k: arms[k]["solve_seconds"] for k, _ in order}
    t = {k: arms[k]["total_seconds"] for k, _ in order}
    ratio_rows = [
        ["QUDA mixed / Default MG (solve)", round(s["quda_bicg_mixed"], 3),
         round(s["default_mg"], 3),
         round(s["quda_bicg_mixed"] / s["default_mg"], 4)],
        ["QUDA mixed / Best MG (solve)", round(s["quda_bicg_mixed"], 3),
         round(s["best_mg"], 3),
         round(s["quda_bicg_mixed"] / s["best_mg"], 4)],
        ["QUDA mixed / Mixed BiCGStab (solve)", round(s["quda_bicg_mixed"], 3),
         round(s["mixed_bicgstab"], 3),
         round(s["quda_bicg_mixed"] / s["mixed_bicgstab"], 4)],
        ["Mixed BiCGStab / Default MG (solve)", round(s["mixed_bicgstab"], 3),
         round(s["default_mg"], 3),
         round(s["mixed_bicgstab"] / s["default_mg"], 4)],
        ["Mixed BiCGStab / Best MG (solve)", round(s["mixed_bicgstab"], 3),
         round(s["best_mg"], 3),
         round(s["mixed_bicgstab"] / s["best_mg"], 4)],
        ["Best MG / Default MG (solve)", round(s["default_mg"], 3),
         round(s["best_mg"], 3),
         round(s["default_mg"] / s["best_mg"], 4)],
        ["QUDA mixed / Default MG (total stage)", round(t["quda_bicg_mixed"], 3),
         round(t["default_mg"], 3),
         round(t["quda_bicg_mixed"] / t["default_mg"], 4)],
        ["QUDA mixed / Best MG (total stage)", round(t["quda_bicg_mixed"], 3),
         round(t["best_mg"], 3),
         round(t["quda_bicg_mixed"] / t["best_mg"], 4)],
        ["QUDA mixed / Mixed BiCGStab (total stage)", round(t["quda_bicg_mixed"], 3),
         round(t["mixed_bicgstab"], 3),
         round(t["quda_bicg_mixed"] / t["mixed_bicgstab"], 4)],
    ]
    ratio_end = _table(dws, kpi_end,
                       ["comparison", "numerator (s)", "denominator (s)",
                        "ratio"], ratio_rows, widths=dash_widths,
                       formats={2: "0.000", 3: "0.000", 4: "0.0000"},
                       header_fill=MID_BLUE)

    # 02_Summary (detailed)
    ws = wb.create_sheet("02_Summary")
    _sheet(ws, "L32 detailed summary table",
           "Full per-arm measurements and configuration notes; equivalent to 01_Dashboard KPI table with per-slice solves, iterations, residuals and QA flags.")
    headers = [
        "arm", "job", "Elapsed", "Elapsed (s)", "solver / config",
        "solve total (s)", "t=0 (s)", "t=16 (s)", "t=32 (s)", "t=48 (s)",
        "total stage (s)", "it min", "it max", "it mean",
        "true residual min", "true residual max", "CPU rel_l2 vs QUDA",
        "CPU rel_inf vs QUDA", "CPU status", "gate disabled lines",
        "native_multi_rhs_kernel", "mode", "note",
    ]
    rows = []
    for key, label in order:
        a = arms[key]
        rows.append([
            label, a["job"], a["elapsed"], a["elapsed_s"], a["config"],
            round(a["solve_seconds"], 6),
            *[round(x, 6) for x in a["solve_slices"]],
            round(a["total_seconds"], 6),
            a["iterations_min"], a["iterations_max"], a["iterations_mean"],
            a["residual_min"], a["residual_max"],
            a["cpu_rel_l2"], a["cpu_rel_inf"], a["cpu_status"],
            a["gate_disabled_lines"],
            a["native_multi_rhs"] if a["native_multi_rhs"] is not None else "N/A",
            a["mode"], a["note"],
        ])
    _table(ws, 4, headers, rows,
           widths={1: 20, 2: 10, 3: 10, 4: 9, 5: 48, 6: 11, 7: 9, 8: 9,
                   9: 9, 10: 9, 11: 11, 12: 8, 13: 8, 14: 9, 15: 15, 16: 15,
                   17: 16, 18: 16, 19: 12, 20: 11, 21: 15, 22: 18, 23: 44},
           formats={4: "0", 6: "0.000", 7: "0.000", 8: "0.000",
                    9: "0.000", 10: "0.000", 11: "0.000",
                    15: "0.000e+00", 16: "0.000e+00", 17: "0.000e+00",
                    18: "0.000e+00"})

    # 03_Solve_Slices
    ws = wb.create_sheet("03_Solve_Slices")
    _sheet(ws, "Per-source-time solve slices (48 sources = 4 x 12)",
           "Each tsrc slice solves 12 spin*color point sources. QUDA values are quda_invert[...] stages; QCU values are mrhs_solve[tsrc=...] stages.")
    slice_rows = []
    for key, label in order:
        a = arms[key]
        slices = a["solve_slices"]
        slice_rows.append([
            label, *[round(x, 6) for x in slices],
            round(sum(slices), 6), round(sum(slices) / len(slices), 6),
            round(max(slices) - min(slices), 6),
        ])
    _table(ws, 4, ["arm", "t=0 (s)", "t=16 (s)", "t=32 (s)", "t=48 (s)",
                   "sum (s)", "mean (s)", "spread (s)"], slice_rows,
           widths={1: 20, **{i: 12 for i in range(2, 9)}},
           formats={i: "0.000" for i in range(2, 9)})

    # 04_Stage_Breakdown
    ws = wb.create_sheet("04_Stage_Breakdown")
    _sheet(ws, "Stage breakdown (raw and normalized categories)",
           "Normalized categories: gauge_prep = gauge_load+stout+gamma; solver_setup = mrhs_init (QCU) or pyquda_init+dirac_create+load_gauge (QUDA); tune = qcu_tune (QCU) or quda_tuning_warmup[tsrc=0] (QUDA); solve = all slices/inverts; propagate = propagator_assemble; contraction = contraction; other = mrhs_end+pickle_save. QUDA raw stage sum includes pyquda_init and differs from reported total 1212.810 s.")
    stage_rows = []
    for key, label in order:
        a = arms[key]
        cats = _stage_categories(key, a)
        stage_rows.append([label, *cats, round(sum(cats), 4),
                           round(a["total_seconds"], 4)])
    nxt = _table(ws, 4,
                 ["arm", "gauge_prep_s", "solver_setup_s", "tune_s",
                  "solve_s", "propagate_s", "contraction_s", "other_s",
                  "stage_sum_s", "reported_total_s"], stage_rows,
                 widths={1: 20, **{i: 14 for i in range(2, 11)}},
                 formats={i: "0.000" for i in range(2, 11)})
    ws.cell(row=nxt, column=1, value="Raw stages (seconds)").font = Font(
        bold=True, size=11, color=BLUE)
    nxt += 1
    raw_rows = []
    for key, label in order:
        for stage, sec in arms[key]["stages"].items():
            raw_rows.append([label, stage, round(sec, 6)])
    _table(ws, nxt, ["arm", "stage", "seconds"], raw_rows,
           widths={1: 20, 2: 34, 3: 12}, formats={3: "0.000"})

    # 05_Iterations_Residual
    ws = wb.create_sheet("05_Iterations_Residual")
    _sheet(ws, "Iterations and independent true residual",
           "QCU iterations/residuals from per-source last_report rows in l32_prod_040_qcu_summary.json; QUDA MG ref from task book §2.6 and QUDA mixed BiCGStab parsed from its convergence log. Acceptance gate 1e-8; gate disabled lines = 0 for all QCU arms.")
    ir_rows = []
    for key, label in order:
        a = arms[key]
        ir_rows.append([
            label, a["iterations_min"], a["iterations_max"],
            a["iterations_mean"], f"{a['residual_min']:.4e}",
            f"{a['residual_max']:.4e}", "1e-8",
            a["gate_disabled_lines"], a["residual_note"],
            a["iterations_note"],
        ])
    _table(ws, 4, ["arm", "it min", "it max", "it mean",
                   "true residual min", "true residual max",
                   "acceptance gate", "gate disabled lines",
                   "residual source", "iterations source"], ir_rows,
           widths={1: 20, 2: 9, 3: 9, 4: 9, 5: 16, 6: 16, 7: 13, 8: 14,
                   9: 32, 10: 32},
           formats={2: "0", 3: "0", 4: "0.0"})

    # 06_Tune_Candidates
    ws = wb.create_sheet("06_Tune_Candidates")
    _sheet(ws, "Best-MG tune candidates (single source, 11 candidates)",
           "From qcu_tune_040.json (job 76313685, winner fgmres-mu10 4.997 s). Candidate times are timed solve seconds; all candidates gate_events=0; winner marked.")
    tune_rows = []
    for sample in sorted(samples, key=lambda x: x["median_seconds"]):
        d = sample.get("details") or {}
        tune_rows.append([
            sample["label"], sample.get("status"),
            round(float(sample["median_seconds"]), 6),
            round(float(d.get("solve_seconds", 0.0)), 6),
            d.get("iterations"), d.get("relative_residual"),
            d.get("preconditioner_gate_events"),
            "YES" if sample["label"] == winner else "",
        ])
    _table(ws, 4, ["label", "status", "median_seconds", "solve_seconds",
                   "iterations", "relative_residual",
                   "preconditioner_gate_events", "winner"], tune_rows,
           widths={1: 18, 2: 10, 3: 16, 4: 15, 5: 10, 6: 18, 7: 28, 8: 10},
           formats={3: "0.000", 4: "0.000", 6: "0.000e+00"})

    # 07_Memory
    ws = wb.create_sheet("07_Memory")
    _sheet(ws, "Device and host memory (clean peak)",
           "Clean isolated-job peak: QCU device total/min_free from l32_prod_040_qcu_summary.json, clean peak used = total - min_free (fresh process, no concurrent job); QUDA device memory used 3977.4 MiB/rank (old MG) / 4349.8 MiB/rank (mixed BiCGStab), host step MaxRSS 3,794,336 K / 3,725,072 K.")
    mem_rows = []
    for key, label in order:
        a = arms[key]
        if key.startswith("quda_"):
            dev_mib = 4349.8 if key == "quda_bicg_mixed" else 3977.4
            rss_k = 3725072 if key == "quda_bicg_mixed" else 3794336
            mem_rows.append([
                label, "", "", "", "", "", "", dev_mib,
                round(dev_mib / 1024.0, 4),
                round(rss_k * 1024 / (1024 ** 3), 4),
                f"QUDA device memory used = {dev_mib} MiB/rank; host step MaxRSS = {rss_k:,} K",
            ])
        else:
            total = a["mem_total"]; free = a["mem_min_free"]
            used = total - free
            mem_rows.append([
                label, total, round(total / (1024 ** 3), 4), free,
                round(free / (1024 ** 3), 4), used,
                round(used / (1024 ** 3), 4), "", "",
                a["host_rss_gib"],
                f"QCU device total/min_free from JSON; host MaxRSS {a['host_rss_gib']} GiB (task book §2.6)",
            ])
    _table(ws, 4, ["arm", "device_total (B)", "device_total (GiB)",
                   "min_free (B)", "min_free (GiB)", "used (B)",
                   "used (GiB)", "QUDA device used (MiB/rank)",
                   "QUDA device used (GiB/rank)", "host_max_rss (GiB)",
                   "note"], mem_rows,
           widths={1: 20, 2: 18, 3: 16, 4: 16, 5: 14, 6: 16, 7: 12,
                   8: 20, 9: 20, 10: 16, 11: 60},
           formats={2: "0", 3: "0.000", 4: "0", 5: "0.000", 6: "0",
                    7: "0.000", 8: "0.0", 9: "0.000", 10: "0.000"})

    # 08_CPU_Accuracy
    ws = wb.create_sheet("08_CPU_Accuracy")
    _sheet(ws, "CPU solution comparisons and independent residual gates",
           "CPU-only NumPy comparisons from compare_*.json (rtol=1e-4); global solution shape [16,4,4,64,64]. QUDA is reference for cross-arm checks; best vs default and mixed vs default are QCU internal checks.")
    pair_map = [
        ("compare_quda_bicg_mixed_m6_vs_qcu_best_mg_040.json",
         "QUDA mixed BiCGStab vs Best MG"),
        ("compare_quda_bicg_mixed_m6_vs_qcu_default_mg_040.json",
         "QUDA mixed BiCGStab vs Default MG"),
        ("compare_quda_bicg_mixed_m6_vs_qcu_bicg_mixed_040.json",
         "QUDA mixed BiCGStab vs Mixed BiCGStab"),
        ("compare_quda_vs_qcu_default_mg_040.json",
         "QUDA MG ref vs Default MG"),
        ("compare_quda_vs_qcu_best_mg_040.json", "QUDA MG ref vs Best MG"),
        ("compare_quda_vs_qcu_bicg_mixed_b1_040.json",
         "QUDA MG ref vs Mixed BiCGStab"),
        ("compare_qcu_best_vs_default.json", "Best MG vs Default MG"),
        ("compare_qcu_mixed_vs_default.json", "Mixed BiCGStab vs Default MG"),
    ]
    comp_rows = []
    for fname, label in pair_map:
        d = comparisons[fname]
        row = d["rows"][0]
        comp_rows.append([
            label, row["relative_l2"], row["relative_inf"], d["rtol"],
            row["status"], str(row["shape"]), Path(row["file"]).name, fname,
        ])
    _table(ws, 4, ["comparison", "relative_l2", "relative_inf", "rtol",
                   "status", "shape", "file", "source json"], comp_rows,
           widths={1: 30, 2: 18, 3: 18, 4: 9, 5: 10, 6: 22, 7: 55, 8: 42},
           formats={2: "0.000e+00", 3: "0.000e+00", 4: "0.0000"})

    # 09_Config
    ws = wb.create_sheet("09_Config")
    _sheet(ws, "Unified configuration identity",
           "All five arms share lattice, process grid, resources, gauge input, mass/CSW, boundary, precision, source count and tolerance protocol.")
    cfg = [
        ("Scope", "L32 production 4-rank; latest measured QCU kernel library 54e5f81d… (stab85 当前库；QCu 0.5.x release did not rerun L32)"),
        ("Lattice", "32 x 32 x 32 x 64"),
        ("Grid / local", "1 1 1 4 / 32 x 32 x 32 x 16"),
        ("MPI ranks / devices", "4 tasks x 4 CPU, 4 DCU (1 node)"),
        ("Gauge input", "beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime"),
        ("Mass / CSW", "-0.277 / 1.160920226"),
        ("Boundary phase", "t_boundary = -1 (boundary_phase 1,1,1,-1)"),
        ("Dtype", "complex128"),
        ("QCU flags", "PYQCU_MG_COARSE_C64=1, PYQCU_MG_FINE64=1; in-run no MG cache"),
        ("Mixed BiCGStab flag", "PYQCU_CLOVER_BISTABCG_MIXED=1 (default mixed-precision bistabcg)"),
        ("t-list / sources", "0 16 32 48; 12 spin*color per t = 48 sources"),
        ("Solver target / gate", "target 5e-9; acceptance gate 1e-8"),
        ("Default MG", "solver=multigrid levels=2 dof=(12,20) mg_grid=(4,4,4,4) nv_iters=3 nv_tol=1e-2 restart=5 coarse_max_iter=8 coarse_tol_factor=1e9 outer=fgmres smoother=mr mu_pre=0 mu_post=20 max_iter=5000"),
        ("Best MG", "same as default MG, tune winner fgmres-mu10 (mu_post=10) applied; tune budget 600, repeat 1"),
        ("Mixed BiCGStab", "standalone Clover BiCGStab solver=bicgstab levels=1 batch=1; mixed precision"),
        ("QUDA mixed BiCGStab", "QUDA --solver bicgstab --sloppy-precision single --mrhs 6 (2x6 per tslice); levels=2 unused for solver; tuning on; tunecache bicg_040 293 lines sha256 c25c458fe507ef455fdff0c768638e3b8228cb7ed6fb98d2bd38a56d8bb388d7"),
        ("QUDA tuned MG (old ref)", "QUDA reference MG levels=2 mg-block 2 2 2 2 nvec=6 nu_pre=0 nu_post=8; QUDA_ENABLE_TUNING=1; tunecache 259 lines sha256 646bd9fcbe476fad5e81dc5f7929369d293b58cb98fa6de1be7473c6a5b1bfdf; --mrhs 1; not established best"),
        ("Drivers", "refer/huzc/runs/main_pion_C2-qcu.py and main_pion_C2-quda.py"),
        ("QUDA device / host", "Z100SM (DCU, DTK 25.04.2); host c10r3n01 for QUDA log"),
        ("Reference caveat", "Reference driver did not set PYQCU_MG_NV_INNER_ATOL (inner atol = nv_tol 1e-2) and used dof 12 20; mrhs_init 168-172 s; task book §2.3 in-run setup 10.8 s uses a different production config (dof 12 16 + nv-solve-atol 2e-1)."),
    ]
    _table(ws, 4, ["key", "value"], [list(x) for x in cfg],
           widths={1: 26, 2: 120})

    # 10_Job_Ledger
    ws = wb.create_sheet("10_Job_Ledger")
    _sheet(ws, "Job ledger and evidence paths",
           "Slurm accounting verified on 2026-12-22: original four jobs plus QUDA mixed BiCGStab job all COMPLETED, 1 node / 4 tasks / 4 CPU / 4 DCU, Elapsed 00:06:58 / 00:08:19 / 00:08:24 / 00:20:48 / 00:05:34.")
    job_rows = [
        ["76313192", "Default MG", "00:06:58", 418,
         "refer/huzc/runs/huzc_L32_qcu_default_mg_040.log",
         "data/refer_runs/huzc/L32/qcu_default_mg_040/",
         "default MG, mu_post=20, no tune"],
        ["76313685", "Best MG", "00:08:19", 499,
         "refer/huzc/runs/huzc_L32_qcu_best_mg_040.log",
         "data/refer_runs/huzc/L32/qcu_best_mg_040/",
         "tuned winner fgmres-mu10; tune cache data/refer_runs/huzc/L32/qcu_tune_040.json"],
        ["76314347", "Mixed-precision BiCGStab", "00:08:24", 504,
         "refer/huzc/runs/huzc_L32_qcu_bicg_mixed_b1_040.log",
         "data/refer_runs/huzc/L32/qcu_bicg_mixed_b1_040/",
         "PYQCU_CLOVER_BISTABCG_MIXED=1, levels=1, batch=1"],
        ["76337374", "QUDA mixed BiCGStab", "00:05:34", 334,
         "refer/huzc/runs/huzc_L32_quda_bicg_mixed_m6_040.log",
         "data/refer_runs/huzc/L32/quda_bicg_mixed_m6_040/",
         "QUDA_ENABLE_TUNING=1; --solver bicgstab --sloppy-precision single --mrhs 6; tunecache data/refer_runs/huzc/L32/quda_tunecache_bicg_040/"],
        ["76314875", "QUDA MG n6/post8/mrhs1", "00:20:48", 1248,
         "refer/huzc/runs/huzc_L32_quda_mrhs1_tuned_040.log",
         "data/refer_runs/huzc/L32/quda_mrhs1_tuned_040/",
         "QUDA_ENABLE_TUNING=1; tunecache data/refer_runs/huzc/L32/quda_tunecache_040/; --mrhs 1; single un-compared reference"],
    ]
    _table(ws, 4, ["job_id", "arm", "Elapsed", "Elapsed (s)", "log",
                   "output dir", "note"], job_rows,
           widths={1: 12, 2: 26, 3: 10, 4: 10, 5: 58, 6: 48, 7: 70},
           formats={4: "0"})

    # 11_Evidence_Notes
    ws = wb.create_sheet("11_Evidence_Notes")
    _sheet(ws, "Evidence, checksums, and interpretation notes",
           "Raw measurement files are retained under data/refer_runs/huzc/L32/ and logs under refer/huzc/runs/; this workbook is a derived summary generated from those files.")
    evidence = [
        ("Task book", "logs/v20261222.txt §2.6 (authoritative narrative and job ledger)"),
        ("Source JSON", "data/refer_runs/huzc/L32/l32_prod_040_qcu_summary.json (sha256 64bf8daf2b31db3b0ec77157215a9e566eca262c6c8b373607b167991673d6b7)"),
        ("Tune JSON", "data/refer_runs/huzc/L32/qcu_tune_040.json (sha256 d13f423b1cd501af7517ad3e6f4b31d0803025913eca6fb6580738bed9464aa6)"),
        ("QUDA tunecache (mixed)", "data/refer_runs/huzc/L32/quda_tunecache_bicg_040/tunecache.tsv (293 lines, sha256 c25c458fe507ef455fdff0c768638e3b8228cb7ed6fb98d2bd38a56d8bb388d7)"),
        ("QUDA tunecache (MG old)", "data/refer_runs/huzc/L32/quda_tunecache_040/tunecache.tsv (259 lines, sha256 646bd9fcbe476fad5e81dc5f7929369d293b58cb98fa6de1be7473c6a5b1bfdf)"),
        ("CPU compare", "data/refer_runs/huzc/L32/compare_*.json (8 files; rtol 1e-4; all PASS)"),
        ("QUDA logs", "refer/huzc/runs/huzc_L32_quda_mrhs1_tuned_040.log (old MG ref, device 3977.4 MiB) and refer/huzc/runs/huzc_L32_quda_bicg_mixed_m6_040.log (mixed BiCGStab, device 4349.8 MiB)"),
        ("QCU logs", "refer/huzc/runs/huzc_L32_qcu_default_mg_040.log, huzc_L32_qcu_best_mg_040.log, huzc_L32_qcu_bicg_mixed_b1_040.log"),
        ("Outputs", "data/refer_runs/huzc/L32/{qcu_default_mg_040,qcu_best_mg_040,qcu_bicg_mixed_b1_040,quda_mrhs1_tuned_040,quda_bicg_mixed_m6_040}/ (pickle shape (16,4,4,64,64))"),
        ("Gate checks", "QCU all arms: gate_disabled_lines=0; MG native_multi_rhs_kernel=True; mixed mode single_source_fallback / native_multi_rhs_kernel=False; all independent residual maxima <= 1e-8"),
        ("CPU identity", "New QUDA mixed BiCGStab vs QCU: best-MG rel_l2 1.253374e-8 / rel_inf 9.477401e-9; default-MG 1.431876e-8 / 1.470437e-8; mixed 2.180920e-8 / 2.011671e-8. Old QUDA MG ref vs QCU: default 5.040305e-8, best 5.521663e-8, mixed 5.471331e-8; best vs default 8.013460e-9; mixed vs default 1.777602e-8."),
        ("Not measured", "L32 on 0.5.1/0.5.2 kernels; QUDA MG --mrhs>1; full matrix §27.4 cells (wall/point/laplace-eigen x L24/L32/L48 x 3 solvers x QUDA/QCU, QCU batch 1/4/8/12). Do not extend these numbers to those configurations."),
        ("Related non-L32", "Refer/runs L8 (8,16,16,16, grid 1 2 2 1) quick examples and L24/L48 rows belong to other configurations/task books."),
    ]
    _table(ws, 4, ["item", "value"], [list(x) for x in evidence],
           widths={1: 22, 2: 120})

    # 12_Chart_Data (created before charts are attached to dashboard)
    cws = wb.create_sheet("12_Chart_Data")
    _sheet(cws, "Chart data (machine-readable source for Dashboard charts)",
           "Used by 01_Dashboard charts; values mirror 02_Summary/04_Stage_Breakdown/06_Tune_Candidates and raw JSON/log inputs.")
    chart_headers = ["arm", "solve_s", "total_stage_s", "iterations_mean",
                     "residual_max", "memory_used_gib", "t0_s", "t16_s",
                     "t32_s", "t48_s"]
    chart_rows = []
    for key, label in order:
        a = arms[key]
        if key == "quda_bicg_mixed":
            mem = 4349.8 / 1024.0
        elif key == "quda_tuned_mg":
            mem = 3977.4 / 1024.0
        else:
            mem = (a["mem_total"] - a["mem_min_free"]) / (1024 ** 3)
        chart_rows.append([
            label, round(a["solve_seconds"], 6),
            round(a["total_seconds"], 6), a["iterations_mean"],
            a["residual_max"], round(mem, 4),
            *[round(x, 6) for x in a["solve_slices"]],
        ])
    main_hdr = 4
    main_first = 5
    r = _table(cws, main_hdr, chart_headers, chart_rows,
               widths={i: 14 for i in range(1, 11)},
               formats={2: "0.000", 3: "0.000", 4: "0.0", 5: "0.000e+00",
                        6: "0.000", 7: "0.000", 8: "0.000", 9: "0.000",
                        10: "0.000"}, header_fill=GREEN)
    ratio_hdr = r
    ratio_first = r + 1
    ratio_rows = [
        ["Default MG", round(s["quda_bicg_mixed"] / s["default_mg"], 4),
         round(t["quda_bicg_mixed"] / t["default_mg"], 4)],
        ["Best MG", round(s["quda_bicg_mixed"] / s["best_mg"], 4),
         round(t["quda_bicg_mixed"] / t["best_mg"], 4)],
        ["Mixed BiCGStab",
         round(s["quda_bicg_mixed"] / s["mixed_bicgstab"], 4),
         round(t["quda_bicg_mixed"] / t["mixed_bicgstab"], 4)],
    ]
    r = _table(cws, ratio_hdr, ["arm", "QUDA/QCU solve ratio",
                                "QUDA/QCU total ratio"], ratio_rows,
               widths={1: 18, 2: 22, 3: 22},
               formats={2: "0.0000", 3: "0.0000"}, header_fill=MID_BLUE)
    stage_hdr = r
    stage_first = r + 1
    stage_cat_rows = []
    for key, label in order:
        cats = _stage_categories(key, arms[key])
        stage_cat_rows.append([label, *cats, round(sum(cats), 4),
                               round(arms[key]["total_seconds"], 4)])
    r = _table(cws, stage_hdr,
               ["arm", "gauge_prep_s", "solver_setup_s", "tune_s", "solve_s",
                "propagate_s", "contraction_s", "other_s", "stage_sum_s",
                "reported_total_s"], stage_cat_rows,
               widths={1: 20, **{i: 14 for i in range(2, 11)}},
               formats={i: "0.000" for i in range(2, 11)}, header_fill=GREEN)
    tune_hdr = r
    tune_first = r + 1
    tune_rows = []
    for sample in sorted(samples, key=lambda x: x["median_seconds"]):
        d = sample.get("details") or {}
        tune_rows.append([
            sample["label"], round(float(sample["median_seconds"]), 6),
            d.get("iterations"), d.get("relative_residual"),
            "YES" if sample["label"] == winner else "",
        ])
    _table(cws, tune_hdr, ["tune label", "median_seconds", "iterations",
                           "relative_residual", "winner"], tune_rows,
           widths={1: 18, 2: 16, 3: 12, 4: 18, 5: 10},
           formats={2: "0.000", 4: "0.000e+00"}, header_fill=MID_BLUE)

    # Dashboard charts: all 9 together (2 columns x 5 rows)
    cat_main = Reference(cws, min_col=1, min_row=main_first,
                         max_row=main_first + len(order) - 1)
    cat_ratio = Reference(cws, min_col=1, min_row=ratio_first,
                          max_row=ratio_first + 2)
    cat_stage = Reference(cws, min_col=1, min_row=stage_first,
                          max_row=stage_first + len(order) - 1)
    cat_tune = Reference(cws, min_col=1, min_row=tune_first,
                         max_row=tune_first + len(tune_rows) - 1)
    row1, row2, row3, row4, row5 = 22, 40, 58, 76, 94
    _add_bar(dws, cws, "1. Pure solve total (48 sources)",
             cat_main, main_hdr, main_first, [2], f"A{row1}",
             y_title="seconds", labels=True)
    _add_bar(dws, cws, "2. Total stage time (48 sources)",
             cat_main, main_hdr, main_first, [3], f"H{row1}",
             y_title="seconds", labels=True)
    _add_bar(dws, cws, "3. Speedup ratio QUDA mixed / PyQCU (>1 = PyQCU faster)",
             cat_ratio, ratio_hdr, ratio_first, [2, 3], f"A{row2}",
             y_title="ratio (QUDA mixed / QCU)", labels=True)
    _add_bar(dws, cws, "4. Iterations mean (log scale)",
             cat_main, main_hdr, main_first, [4], f"H{row2}",
             y_title="iterations (log10)", log=True)
    _add_bar(dws, cws, "5. Independent true residual max (log scale; gate 1e-8)",
             cat_main, main_hdr, main_first, [5], f"A{row3}",
             y_title="relative residual (log10)", log=True)
    _add_bar(dws, cws, "6. Device memory used (GiB; QUDA MiB/rank / 1024)",
             cat_main, main_hdr, main_first, [6], f"H{row3}",
             y_title="GiB")
    _add_bar(dws, cws, "7. Solve time by source-time slice (t=0,16,32,48)",
             cat_main, main_hdr, main_first, [7, 8, 9, 10], f"A{row4}",
             y_title="seconds")
    _add_bar(dws, cws, "8. Stage breakdown (stacked; raw stages in 04)",
             cat_stage, stage_hdr, stage_first, [2, 3, 4, 5, 6, 7, 8],
             f"H{row4}", y_title="seconds", stacked=True)
    _add_bar(dws, cws, "9. Best-MG tune candidates (single source, sorted)",
             cat_tune, tune_hdr, tune_first, [2], f"A{row5}",
             y_title="median seconds")

    # 13_QUDA_MG_Sweep
    ws = wb.create_sheet("13_QUDA_MG_Sweep")
    _sheet(ws, "QUDA L32 MG/BiCG config sweep (single source, tuned)",
           "benchmark_quda_lime_mpi.py on L32 4-DCU stout 1x0.125 gauge, c128, seed 20261222, warmup 1 / repeat 2, tol 1e-8 / solve-tol 5e-9, max-iter 5000, QUDA_ENABLE_TUNING=1. Reports are raw data/refer_runs/huzc/L32/quda_mg_sweep_040/*.json.")
    sweep_rows = _load_quda_sweep()
    if sweep_rows:
        _table(ws, 4,
               ["tag", "status", "solver", "levels", "nvec", "mg_block",
                "nu_pre", "nu_post", "smoother", "sloppy", "setup_s",
                "warmup_s", "steady_s", "steady_mad_s", "iterations",
                "true_res_max", "tuning", "report"],
               [[r["tag"], r["status"], r["solver"], r["levels"], r["nvec"],
                 str(r["mg_block"]), r["nu_pre"], r["nu_post"],
                 r["smoother"], r["sloppy"],
                 round(r["setup_s"], 4) if r["setup_s"] is not None else None,
                 round(r["warmup_s"], 4) if r["warmup_s"] is not None else None,
                 round(r["steady_s"], 4) if r["steady_s"] is not None else None,
                 round(r["steady_mad_s"], 4) if r["steady_mad_s"] is not None else None,
                 r["iterations"],
                 f"{r['true_res_max']:.4e}" if r["true_res_max"] is not None else None,
                 r["tuning"], r["report"]] for r in sweep_rows],
               widths={1: 26, 2: 9, 3: 10, 4: 8, 5: 8, 6: 14, 7: 8, 8: 9,
                       9: 12, 10: 26, 11: 10, 12: 10, 13: 10, 14: 12,
                       15: 10, 16: 15, 17: 9, 18: 50},
               formats={11: "0.000", 12: "0.000", 13: "0.000", 14: "0.000"})
    else:
        ws["A4"] = "No completed sweep reports yet."
    wb.properties.title = "PyQCU L32 latest measurements 2026-12-22"
    wb.properties.creator = "PyQCU benchmark"
    wb.properties.description = (
        "Latest L32 production 4-rank measurements: default MG, best MG, "
        "mixed-precision BiCGStab, tuned QUDA MG; tables and charts.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    return OUT


def main():
    out = _build()
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
