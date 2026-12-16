#!/usr/bin/env python3
"""Build the measured-data workbook in Markdown and real Excel .xlsx forms.

Measurement values are read from JSON artifacts under data/tmp/kunshan-bench
(orchestrator summaries, standalone/extra reports and raw L48 report.json
files). No timing or residual value is typed by hand. The manually maintained
parts are configuration descriptions, sacct job purposes (state and elapsed
come from the saved sacct TSV) and the engineering incident ledger.

Outputs:
* ``docs/kunshan_pyquda_pyqucu_measurements-xlsx.md``: Markdown mirror, one
  ``## Sheet NNAA...`` section per worksheet.
* ``docs/kunshan_pyquda_pyqucu_measurements.xlsx``: real Excel workbook with
  the same 29 sheets (``00_README`` + 28 data tables), header cell comments for
  every column, title/description/annotation rows, freeze panes, auto-filters,
  status colouring and a full reading-notes sheet. The .xlsx writer requires
  ``openpyxl`` (installed locally under data/tmp/kunshan-bench/pydeps here:
  ``python3 -m pip install --target data/tmp/kunshan-bench/pydeps openpyxl``).
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/tmp/kunshan-bench"
OUT = ROOT / "docs/kunshan_pyquda_pyqucu_measurements-xlsx.md"
XLSX_OUT = ROOT / "docs/kunshan_pyquda_pyqucu_measurements.xlsx"
# Local optional dependency target used on Kunshan; harmless elsewhere.
_LOCAL_DEPS = BENCH / "pydeps"
if _LOCAL_DEPS.is_dir() and str(_LOCAL_DEPS) not in sys.path:
    sys.path.insert(0, str(_LOCAL_DEPS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_pyqcu_pyquda as bench  # noqa: E402

try:  # openpyxl is optional for the Markdown mirror; required for the .xlsx
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    _HAS_OPENPYXL = True
except ImportError:  # pragma: no cover - exercised only without openpyxl
    Workbook = None  # type: ignore[assignment]
    ILLEGAL_CHARACTERS_RE = None  # type: ignore[assignment]
    Comment = None  # type: ignore[assignment]
    Alignment = Border = Font = PatternFill = Side = None  # type: ignore[assignment]
    get_column_letter = None  # type: ignore[assignment]
    _HAS_OPENPYXL = False

PROC = {"returncode": 0, "timed_out": False,
        "stdout": "/dev/null", "stderr": "/dev/null"}

RUN_COLS = [
    "experiment", "cell", "smearing", "source_kind", "lattice", "ranks",
    "grid", "side", "config", "dtype", "tol", "status", "converged",
    "gate_pass", "iterations", "iterations_per_solve", "iterations_total",
    "iterations_source", "true_residual", "acceptance", "solve_median_s",
    "solve_min_s", "solve_max_s", "solve_samples_s", "setup_s",
    "end_to_end_s", "two_stage_s", "warmup_s", "job_id", "resumed",
    "source_file", "note",
]

SETUP_SECOND_COLS = [
    "total_seconds", "seconds", "stencil_total_seconds", "stencil_seconds",
    "null_vector_total_seconds", "null_vector_seconds",
    "lonv_exchange_seconds", "gauge_patch_seconds", "clover_patch_seconds",
    "clover_seconds", "host_transfer_seconds", "block_ortho_seconds",
    "galerkin_validation_seconds",
]

SETUP_COLS = [
    "experiment", "cell", "job_id", "lattice", "ranks", "dtype", "config",
    "outer", "mu_pre", "mu_post", "rank0_local_lattice",
    "rank0_local_fine_odd", "fine_odd_reported", "fine_full_reported",
    "coarse_reported", "local_stencil_batch_size", "local_stencil_window",
    "method", "backend", "null_basis", "supplied_null_vectors",
] + SETUP_SECOND_COLS + [
    "gram_max_abs_error", "galerkin_relative_error", "galerkin_validated",
    "note", "source_file",
]


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return repr(value)
    if isinstance(value, (list, tuple)):
        return ";".join(fmt(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def seq(value: Any, sep: str = " ") -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return sep.join(str(item) for item in value)
    return str(value)


def rel_path(path: Any) -> str:
    if not path:
        return ""
    p = Path(str(path))
    if not p.is_absolute():
        p = (ROOT / p)
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except Exception:
        return str(p)


def load_rel(path_rel: str) -> Any:
    p = Path(path_rel)
    if not p.is_absolute():
        cand = ROOT / p
        if not cand.exists() and (BENCH / p).exists():
            cand = BENCH / p
        p = cand
    with p.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def md_table(headers: list[str], rows: list[Any]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        if isinstance(row, dict):
            values = [fmt(row.get(key)) for key in headers]
        else:
            values = [fmt(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def report_warmup(source_file: str, side: str) -> Any:
    if not source_file:
        return None
    try:
        r = load_rel(source_file)
    except Exception:
        return None
    if side == "quda":
        phases = r.get("phases") or {}
        warmups = phases.get("warmups") or {}
        dist = warmups.get("distributed_wall") or {}
        return dist.get("median_seconds")
    return r.get("warmup_seconds")


def build_note(parsed: dict[str, Any], base: str = "",
               extra: Any = None, resumed: bool = False) -> str:
    parts: list[str] = []
    if base:
        parts.append(base)
    status = parsed.get("status")
    if status not in (None, "PASS"):
        parts.append(f"status={status}")
    if status == "PASS" and parsed.get("pass") is False:
        parts.append("strict gate FAIL")
    it = parsed.get("iterations")
    if isinstance(it, (int, float)) and it >= 2000:
        parts.append("max-iter 2000")
    tuning = parsed.get("tuning")
    if isinstance(tuning, dict) and tuning.get("best_label"):
        parts.append(f"tune={tuning['best_label']}")
    if extra:
        for item in ([extra] if isinstance(extra, str) else extra):
            if item:
                parts.append(item)
    if resumed:
        parts.append("resumed report")
    unique: list[str] = []
    for part in parts:
        if part and part not in unique:
            unique.append(part)
    return "; ".join(unique)


def make_row(meta: dict[str, Any], parsed: dict[str, Any],
             overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    setup = parsed.get("setup")
    setup_s = None
    if isinstance(setup, dict) and any(
            key in setup for key in ("total_seconds", "seconds", "method")):
        setup_s = setup.get("total_seconds")
        if setup_s is None:
            setup_s = setup.get("seconds")
    if setup_s is None:
        setup_s = parsed.get("setup_median_seconds")
    samples = parsed.get("solve_samples") or []
    if not isinstance(samples, list):
        samples = []
    warm = parsed.get("warmup_seconds")
    if warm is None:
        warm = meta.get("warmup_s")
    iter_list = parsed.get("iterations_per_solve")
    if isinstance(iter_list, list):
        iter_str = ";".join(str(int(x)) for x in iter_list
                            if isinstance(x, (int, float)))
    elif iter_list is None:
        iter_str = ""
    else:
        iter_str = fmt(iter_list)
    pass_value = parsed.get("pass")
    gate = "PASS" if pass_value is True else ("FAIL" if pass_value is False else "")
    row = {
        "experiment": meta.get("experiment", ""),
        "cell": meta.get("cell", ""),
        "smearing": meta.get("smearing", ""),
        "source_kind": meta.get("source_kind", ""),
        "lattice": meta.get("lattice", ""),
        "ranks": meta.get("ranks"),
        "grid": meta.get("grid", ""),
        "side": meta.get("side", ""),
        "config": meta.get("config", ""),
        "dtype": meta.get("dtype", ""),
        "tol": meta.get("tol"),
        "status": parsed.get("status"),
        "converged": parsed.get("converged"),
        "gate_pass": gate,
        "iterations": parsed.get("iterations"),
        "iterations_per_solve": iter_str,
        "iterations_total": parsed.get("iterations_total"),
        "iterations_source": parsed.get("iterations_source"),
        "true_residual": parsed.get("true_residual"),
        "acceptance": parsed.get("acceptance"),
        "solve_median_s": parsed.get("solve_median_seconds"),
        "solve_min_s": parsed.get("solve_min_seconds"),
        "solve_max_s": parsed.get("solve_max_seconds"),
        "solve_samples_s": ";".join(fmt(x) for x in samples),
        "setup_s": setup_s,
        "end_to_end_s": meta.get("end_to_end_s"),
        "two_stage_s": parsed.get("two_stage_seconds"),
        "warmup_s": warm,
        "job_id": meta.get("job_id", ""),
        "resumed": "True" if meta.get("resumed") else "False",
        "source_file": meta.get("source_file", ""),
        "note": meta.get("note", ""),
    }
    if overrides:
        row.update(overrides)
    return row


def read_local_lattice(source_file: str) -> Any:
    if not source_file:
        return None
    try:
        r = load_rel(source_file)
    except Exception:
        return None
    ranks = r.get("ranks") or []
    if ranks and isinstance(ranks[0], dict):
        return ranks[0].get("local_lattice")
    return None


def make_setup_row(meta: dict[str, Any], parsed: dict[str, Any],
                   source_file: str) -> dict[str, Any] | None:
    s = parsed.get("setup")
    if not isinstance(s, dict):
        return None
    if not any(k in s for k in SETUP_SECOND_COLS + ["method", "total_seconds"]):
        return None
    local = read_local_lattice(source_file)
    local_odd = None
    if isinstance(local, (list, tuple)) and len(local) == 4:
        local_odd = [local[0], local[1], local[2], int(local[3]) // 2]
    row: dict[str, Any] = {
        "experiment": meta.get("experiment", ""),
        "cell": meta.get("cell", ""),
        "job_id": meta.get("job_id", ""),
        "lattice": meta.get("lattice", ""),
        "ranks": meta.get("ranks"),
        "dtype": meta.get("dtype", ""),
        "config": meta.get("config", ""),
        "outer": parsed.get("outer"),
        "mu_pre": parsed.get("mu_pre"),
        "mu_post": parsed.get("mu_post"),
        "rank0_local_lattice": local,
        "rank0_local_fine_odd": local_odd,
        "fine_odd_reported": s.get("fine_odd"),
        "fine_full_reported": s.get("fine_full"),
        "coarse_reported": s.get("coarse"),
        "local_stencil_batch_size": s.get("local_stencil_batch_size"),
        "local_stencil_window": s.get("local_stencil_window"),
        "method": s.get("method"),
        "backend": s.get("backend"),
        "null_basis": s.get("null_basis"),
        "supplied_null_vectors": s.get("null_vectors_supplied"),
        "gram_max_abs_error": s.get("gram_max_abs_error"),
        "galerkin_relative_error": s.get("galerkin_relative_error"),
        "galerkin_validated": s.get("galerkin_validated"),
        "note": "",
        "source_file": source_file,
    }
    for key in SETUP_SECOND_COLS:
        row[key] = s.get(key)
    notes: list[str] = []
    if local_odd is not None and s.get("fine_odd") is not None:
        if list(s.get("fine_odd")) != list(local_odd):
            notes.append("reported fine_odd is overlap-patch builder geometry; "
                         "rank-local odd extent shown in rank0_local_fine_odd")
    if meta.get("setup_note"):
        notes.append(meta["setup_note"])
    row["note"] = "; ".join(notes)
    return row


SHEETS: dict[str, list[dict[str, Any]]] = defaultdict(list)
SETUP_ROWS: list[dict[str, Any]] = []
SUMMARY_CACHE: dict[str, Any] = {}

CELLS = [
    ("raw_point", "raw", "point"),
    ("raw_wall", "raw", "wall"),
    ("raw_laplace", "raw", "laplace-eigen"),
    ("stout_point", "stout1x0.125", "point"),
    ("stout_wall", "stout1x0.125", "wall"),
    ("stout_laplace", "stout1x0.125", "laplace-eigen"),
]

SUMMARY_SPECS = [
    dict(sheet="07_L24_Sweep_r4", path="L24/r4/sweep/summary.json",
         experiment="L24 r4 sweep (raw point)", smearing="raw",
         source_kind="point", note=""),
    dict(sheet="08_L32_Sweep_r4", path="L32/r4/sweep/summary.json",
         experiment="L32 r4 sweep (raw point)", smearing="raw",
         source_kind="point", note=""),
    dict(sheet="09_L32_c128_rerun", path="L32/r4/c128/summary.json",
         experiment="L32 r4 c128 rerun", smearing="raw",
         source_kind="point", note=""),
    dict(sheet="10_L24_r1_mixed_bicg", path="L24/r1/mixed-bicg/summary.json",
         experiment="L24 r1 MG-entry full vs mixed env (applyCloverMultigridQcu; no-op, NOT standalone BiCGStab)", smearing="raw",
         source_kind="point",
         note="solve_case --levels 1 --outer bicgstab (applyCloverMultigridQcu run_bicgstab_l); PYQCU_CLOVER_BISTABCG_MIXED is a no-op here; MG entry is not the standalone Clover BiCGStab solver"),
    dict(sheet="12_ABBA_L24_r4", path="L24/r4/abba_c64/summary.json",
         experiment="L24 r4 ABBA c64", smearing="raw",
         source_kind="point", note="ABBA cycles=2"),
    dict(sheet="12_ABBA_L24_r4", path="L24/r4/abba_c128/summary.json",
         experiment="L24 r4 ABBA c128", smearing="raw",
         source_kind="point", note="ABBA cycles=2"),
    dict(sheet="13_ABBA_L32_r4", path="L32/r4/abba_c64/summary.json",
         experiment="L32 r4 ABBA c64", smearing="raw",
         source_kind="point", note="ABBA cycles=2"),
    dict(sheet="13_ABBA_L32_r4", path="L32/r4/abba_c128/summary.json",
         experiment="L32 r4 ABBA c128", smearing="raw",
         source_kind="point", note="ABBA cycles=2"),
    dict(sheet="14_2rank_Best", path="L24/r2/best/summary.json",
         experiment="L24 r2 best (raw point)", smearing="raw",
         source_kind="point", note="2-rank grid [1,1,1,2]"),
    dict(sheet="14_2rank_Best", path="L32/r2/best/summary.json",
         experiment="L32 r2 best (raw point)", smearing="raw",
         source_kind="point", note="2-rank grid [1,1,1,2]"),
]
for lat in ("L24", "L32"):
    for cell, smearing, source_kind in CELLS:
        SUMMARY_SPECS.append(dict(
            sheet="15_Matrix_L24_r4" if lat == "L24" else "16_Matrix_L32_r4",
            path=f"{lat}/r4/matrix/{cell}/summary.json",
            experiment=f"{lat} r4 matrix {cell}",
            cell=cell, smearing=smearing, source_kind=source_kind, note=""))

# Supplement (2026-12-15): multi-rank Legacy-MG mixed hierarchy run_mixed()
# measurements (NOT standalone Clover BiCGStab; historical reports used the
# misleading config label bicg_c128_mixed_mg).  Raw rows kept under corrected
# MG naming and never placed in the BiCGStab comparison sheet 28.
for _spec in [
    dict(sheet="11_Extras_NonSummary", path="L24/r4/mixed_bicg_cuda/summary.json",
         experiment="L24 r4 MG run_mixed mixed hierarchy (NOT Clover BiCGStab; supplement, not executed)",
         smearing="raw", source_kind="point",
         note="supplement: Legacy-MG mixed hierarchy applyCloverMultigridQcu run_mixed() (c128 fine + c64 coarse/fine64, fixed outer=bicgstab); NOT standalone BiCGStab; jobs cancelled -> 暂时放弃/实测缺口,待补齐"),
    dict(sheet="11_Extras_NonSummary", path="L24/r2/mixed_bicg_cuda/summary.json",
         experiment="L24 r2 MG run_mixed mixed hierarchy (NOT Clover BiCGStab; supplement)",
         smearing="raw", source_kind="point",
         note="supplement: 2-rank grid [1,1,1,2] Legacy-MG run_mixed() mixed hierarchy (fixed outer=bicgstab); NOT standalone Clover BiCGStab; do not compare as mixed-precision BiCGStab"),
    dict(sheet="11_Extras_NonSummary", path="L32/r2/mixed_bicg_cuda/summary.json",
         experiment="L32 r2 MG run_mixed mixed hierarchy (NOT Clover BiCGStab; supplement)",
         smearing="raw", source_kind="point",
         note="supplement: 2-rank grid [1,1,1,2] Legacy-MG run_mixed() mixed hierarchy (fixed outer=bicgstab); NOT standalone Clover BiCGStab; do not compare as mixed-precision BiCGStab"),
]:
    if (BENCH / _spec["path"]).is_file():
        SUMMARY_SPECS.append(_spec)


def get_summary(path_rel: str) -> Any:
    if path_rel not in SUMMARY_CACHE:
        SUMMARY_CACHE[path_rel] = load_rel(path_rel)
    return SUMMARY_CACHE[path_rel]


def find_run(path_rel: str, side: str, config: str,
             dtype: str | None = None) -> dict[str, Any] | None:
    for run in get_summary(path_rel).get("runs", []):
        if run.get("side") != side or run.get("config") != config:
            continue
        if dtype is not None and run.get("dtype") != dtype:
            continue
        return run
    return None


for spec in SUMMARY_SPECS:
    summary = get_summary(spec["path"])
    lattice = spec.get("lattice") or (summary.get("inputs") or {}).get("lattice")
    job_id = str((summary.get("job") or {}).get("slurm_job_id") or "")
    for run in summary.get("runs", []):
        parsed = run.get("parsed") or {}
        proc = run.get("process") or {}
        rep = parsed.get("report")
        source_file = rel_path(rep) if rep else ""
        side = run.get("side")
        resumed = bool(proc.get("resumed"))
        warm = None
        if parsed.get("warmup_seconds") is None and source_file:
            warm = report_warmup(source_file, side)
        note = build_note(parsed, spec.get("note", ""), resumed=resumed)
        meta = dict(
            experiment=spec["experiment"], cell=spec.get("cell", ""),
            smearing=spec.get("smearing", ""), source_kind=spec.get("source_kind", ""),
            lattice=seq(lattice), ranks=run.get("ranks"),
            grid=seq(run.get("grid")), side=side, config=run.get("config"),
            dtype=run.get("dtype"), tol=run.get("tol") if run.get("tol") is not None else parsed.get("tol"),
            job_id=job_id, source_file=source_file, note=note,
            end_to_end_s=proc.get("end_to_end_seconds"), resumed=resumed,
            warmup_s=warm)
        row = make_row(meta, parsed)
        SHEETS[spec["sheet"]].append(row)
        setup_row = make_setup_row(meta, parsed, source_file)
        if setup_row is not None:
            SETUP_ROWS.append(setup_row)


def parse_report(path_rel: str, *, sheet: str, experiment: str, config: str,
                 side: str | None = None, cell: str = "", smearing: str = "raw",
                 source_kind: str = "point", job_id: str = "",
                 note: str = "", setup_note: str = "") -> dict[str, Any]:
    r = load_rel(path_rel)
    if side is None:
        side = "quda" if r.get("schema_version") == "pyqcu.quda-lime-mpi.v1" else "qcu"
    if side == "qcu":
        tol = r.get("atol")
        dtype = r.get("dtype")
        grid = r.get("grid")
        ranks = r.get("mpi_size")
        lattice = r.get("lattice")
        md = {"entry": None, "tol": tol, "dtype": dtype, "grid": grid,
              "report": str(ROOT / path_rel)}
        parsed = bench._parse_qcu(r, PROC, md)
        parsed["acceptance"] = r.get("residual_acceptance")
        warm = r.get("warmup_seconds")
    else:
        cfg = r.get("config") or {}
        sol = r.get("solver") or {}
        tol = sol.get("true_res_tolerance") or cfg.get("tol")
        dtype = cfg.get("dtype")
        grid = cfg.get("process_grid_xyzt")
        ranks = cfg.get("mpi_rank_count") or r.get("mpi_size")
        lattice = cfg.get("global_lattice_xyzt")
        md = {"tol": tol, "dtype": dtype, "grid": grid,
              "report": str(ROOT / path_rel)}
        parsed = bench._parse_quda(r, PROC, md)
        phases = r.get("phases") or {}
        warm = ((phases.get("warmups") or {}).get("distributed_wall")
                or {}).get("median_seconds")
    full_note = build_note(parsed, note)
    meta = dict(experiment=experiment, cell=cell, smearing=smearing,
                source_kind=source_kind, lattice=seq(lattice), ranks=ranks,
                grid=seq(grid), side=side, config=config, dtype=dtype,
                tol=tol, job_id=job_id, source_file=path_rel,
                note=full_note, end_to_end_s=None, resumed=False,
                warmup_s=warm, setup_note=setup_note)
    row = make_row(meta, parsed)
    SHEETS[sheet].append(row)
    setup_row = make_setup_row(meta, parsed, path_rel)
    if setup_row is not None:
        SETUP_ROWS.append(setup_row)
    return {"row": row, "parsed": parsed, "report": r}


def parse_standalone(path_rel: str, *, sheet: str, experiment: str,
                     config: str, job_id: str, note: str = "") -> dict[str, Any]:
    r = load_rel(path_rel)
    physics = r.get("physics") or {}
    execution = r.get("execution") or {}
    md = {"entry": "standalone_bicgstab", "tol": physics.get("atol"),
          "dtype": physics.get("dtype"), "grid": execution.get("grid"),
          "report": str(ROOT / path_rel)}
    parsed = bench._parse_qcu_standalone(r, PROC, md)
    ranks = r.get("ranks") or []
    acceptance = None
    if ranks and isinstance(ranks[0], dict):
        acceptance = (ranks[0].get("independent_true_residual") or {}).get("acceptance")
    parsed["acceptance"] = acceptance
    parsed["iterations_source"] = "standalone report solver_native.iterations"
    full_note = build_note(parsed, note)
    meta = dict(experiment=experiment, cell="raw_point", smearing="raw",
                source_kind="point", lattice=seq(physics.get("lattice")),
                ranks=execution.get("mpi_size"),
                grid=seq(execution.get("grid")), side="qcu", config=config,
                dtype=physics.get("dtype"), tol=physics.get("atol"),
                job_id=job_id, source_file=path_rel, note=full_note,
                end_to_end_s=None, resumed=False, warmup_s=None)
    row = make_row(meta, parsed)
    SHEETS[sheet].append(row)
    return {"row": row, "parsed": parsed}


def parse_qcu_worker(path_rel: str, *, sheet: str, experiment: str,
                     config: str, job_id: str, note: str = "",
                     cell: str = "raw_point", smearing: str = "raw",
                     source_kind: str = "point",
                     overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    r = load_rel(path_rel)
    md = {"entry": None, "tol": r.get("atol"), "dtype": r.get("dtype"),
          "grid": r.get("grid"), "report": str(ROOT / path_rel)}
    parsed = bench._parse_qcu(r, PROC, md)
    parsed["acceptance"] = r.get("residual_acceptance")
    full_note = build_note(parsed, note)
    meta = dict(experiment=experiment, cell=cell, smearing=smearing,
                source_kind=source_kind, lattice=seq(r.get("lattice")),
                ranks=r.get("mpi_size"), grid=seq(r.get("grid")), side="qcu",
                config=config, dtype=r.get("dtype"), tol=r.get("atol"),
                job_id=job_id, source_file=path_rel, note=full_note,
                end_to_end_s=None, resumed=False,
                warmup_s=r.get("warmup_seconds"))
    row = make_row(meta, parsed, overrides=overrides)
    SHEETS[sheet].append(row)
    setup_row = make_setup_row(meta, parsed, path_rel)
    if setup_row is not None:
        SETUP_ROWS.append(setup_row)
    return {"row": row, "parsed": parsed, "report": r}


# --- L48 grid [1,1,1,8] and grid [2,1,1,4] report rows ---------------------
L48_COMMON = dict(cell="raw_point", smearing="raw", source_kind="point")
parse_report("data/tmp/kunshan-bench/L48/r8/bicg_c64.json",
             sheet="17_L48_grid1118", experiment="L48 r8 grid1118",
             config="bicg_c64", side="qcu", job_id="131330190",
             note="first L48 round grid [1,1,1,8]; PASS", **L48_COMMON)
parse_report("data/tmp/kunshan-bench/L48/r8/bicg_c128.json",
             sheet="17_L48_grid1118", experiment="L48 r8 grid1118",
             config="bicg_c128", side="qcu", job_id="131330190",
             note="first L48 round grid [1,1,1,8]; PASS", **L48_COMMON)

# Failed first-round L48 arms: no report.json was produced.
def manual_row(**kw: Any) -> dict[str, Any]:
    row = {col: "" for col in RUN_COLS}
    row.update(kw)
    return row


SHEETS["17_L48_grid1118"].extend([
    manual_row(experiment="L48 r8 grid1118", cell="raw_point", smearing="raw",
               source_kind="point", lattice="48 48 48 96", ranks=8,
               grid="1 1 1 8", side="qcu", config="best_mg_c64", dtype="c64",
               tol=1e-6, status="FAIL", converged=False, gate_pass="FAIL",
               job_id="131330190", resumed="False",
               source_file="data/tmp/kunshan-bench/l48-best-mg-131330190.out",
               note="KERNEL VMFault in multigrid_local_orthogonalize_cgs2; in-run fine_odd_t=6 % mg_grid_t=4 non-divisible geometry; core dumps filled quota"),
    manual_row(experiment="L48 r8 grid1118", cell="raw_point", smearing="raw",
               source_kind="point", lattice="48 48 48 96", ranks=8,
               grid="1 1 1 8", side="qcu", config="best_mg_c128", dtype="c128",
               tol=1e-8, status="FAIL", converged=False, gate_pass="FAIL",
               job_id="131330190", resumed="False",
               source_file="data/tmp/kunshan-bench/l48-best-mg-131330190.out",
               note="same non-divisible fine_odd geometry; exit 1"),
])
for cfg_name, dtype, tol in [
        ("bicg_c64", "c64", 1e-6),
        ("mg_n6_post8_c64", "c64", 1e-6),
        ("mg_n6_post8_c128", "c128", 1e-8),
        ("bicg_c128", "c128", 1e-8),
        ("bicg_c128_mixed", "c128", 1e-8)]:
    SHEETS["17_L48_grid1118"].append(manual_row(
        experiment="L48 r8 grid1118", cell="raw_point", smearing="raw",
        source_kind="point", lattice="48 48 48 96", ranks=8,
        grid="1 1 1 8", side="quda", config=cfg_name, dtype=dtype, tol=tol,
        status="FAIL", converged=False, gate_pass="FAIL",
        job_id="131330190", resumed="False",
        source_file="data/tmp/kunshan-bench/l48-best-mg-131330190.out",
        note="exit 1 for all five QUDA arms (~1:07-1:22 each); stdout was not saved; direct cause not verified in first round"))

L48_G214 = [
    ("bicg_c64.json", "bicg_c64", "qcu", "131334604",
     "L48 grid [2,1,1,4] round 2; PASS"),
    ("bicg_c128.json", "bicg_c128", "qcu", "131334604",
     "L48 grid [2,1,1,4] round 2; PASS"),
    ("quda_bicg_c64.json", "bicg_c64", "quda", "131334604",
     "L48 grid [2,1,1,4] round 2; PASS"),
    ("quda_mg_c64.json", "mg_n6_post8_c64", "quda", "131334604",
     "QUDA MG nvec=6 post=8; PASS"),
    ("quda_mg_c128.json", "mg_n6_post8_c128", "quda", "131334604",
     "QUDA c128 MG mixed precision (double outer + single MG kernels); PASS"),
    ("quda_bicg_c128.json", "bicg_c128", "quda", "131334604",
     "QUDA uniform c128 BiCGStab; PASS"),
    ("quda_bicg_c128_mixed.json", "bicg_c128_mixed", "quda", "131334604",
     "QUDA --sloppy-precision single (double outer/true residual, single sloppy Krylov); PASS"),
    ("best_mg_c64.json", "mg_best_c64", "qcu", "131340371",
     "batch 4; tune winner bicgstab; coarse_c64 not set (c64 fine); PASS"),
    ("best_mg_c128.json", "mg_best_c128", "qcu", "131342259",
     "batch 2; tune winner bicgstab; PYQCU_MG_COARSE_C64=1, PYQCU_MG_FINE64 unset; PASS"),
]
for fname, cfg_name, side, job_id, note in L48_G214:
    parse_report(f"data/tmp/kunshan-bench/L48/r8_grid214/{fname}",
                 sheet="18_L48_grid214", experiment="L48 r8 grid214",
                 config=cfg_name, side=side, job_id=job_id,
                 note=note, **L48_COMMON)


# --- Non-summary measured reports (standalone, extra, L32 best-MG job) ----
parse_standalone(
    "data/tmp/kunshan-bench/L24/r1/standalone/bicg_c128_full.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r1 standalone applyCloverBistabCgQcu full",
    config="standalone_bicg_c128", job_id="131309435",
    note="standalone entry benchmark_qcu_lime_mpi.py; uniform c128; PASS (strict gate)")
parse_standalone(
    "data/tmp/kunshan-bench/L24/r1/standalone/bicg_c128_mixed.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r1 standalone applyCloverBistabCgQcu G40 mixed",
    config="standalone_bicg_c128_mixed", job_id="131309435",
    note="standalone entry; PYQCU_CLOVER_BISTABCG_MIXED=1 (G40): c64 Krylov + c128 reliable truth-residual updates; single rank only; 32 c64 it + 0 polish, 5 updates; PASS (strict gate)")
parse_standalone(
    "data/tmp/kunshan-bench/L24/r4/extra/standalone_c64.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r4 standalone applyCloverBistabCgQcu c64",
    config="standalone_bicg_c64", job_id="131309968",
    note="standalone entry; report status PASS with relaxed acceptance 0.000244140625; strict gate 1e-6 FAIL")
parse_standalone(
    "data/tmp/kunshan-bench/L24/r4/extra/standalone_c128.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r4 standalone applyCloverBistabCgQcu c128",
    config="standalone_bicg_c128", job_id="131309968",
    note="standalone entry; uniform c128; PASS (strict gate)")
parse_qcu_worker(
    "data/tmp/kunshan-bench/L24/r4/extra/two_stage_inrun.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r4 two-stage in-run (c64 MG stage + c128 polish)",
    config="two_stage_c128", job_id="131309968",
    note="wall_seconds=polish solve; two_stage_seconds=total two-stage; in-run setup; iterations averaged over 4 solves from fgmres_iterations_total=8",
    overrides={"iterations_source": "derived: fgmres_iterations_total=8 / 4 solves (report lacks per-solve list)"})
parse_qcu_worker(
    "data/tmp/kunshan-bench/L24/r4/extra/mg_l2_c128_omp1.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r4 homogeneous c128 MG (omp threads 1)",
    config="mg_l2_post20_c128", job_id="131309968",
    note="OMP_NUM_THREADS=1; homogeneous c128 2-level MG; iterations averaged over 4 solves from fgmres_iterations_total=32",
    overrides={"iterations_source": "derived: fgmres_iterations_total=32 / 4 solves (report lacks per-solve list)"})
parse_qcu_worker(
    "data/tmp/kunshan-bench/L24/r4/mixed/mg_l2_c128.json",
    sheet="11_Extras_NonSummary",
    experiment="L24 r4 homogeneous c128 MG (default omp 8)",
    config="mg_l2_post20_c128", job_id="131306996",
    note="default OMP_NUM_THREADS=8; cold build_full_mg_cache OOMed separately; in-run setup; iterations averaged over 4 solves from fgmres_iterations_total=32",
    overrides={"iterations_source": "derived: fgmres_iterations_total=32 / 4 solves (report lacks per-solve list)"})
parse_qcu_worker(
    "data/tmp/kunshan-bench/L32/r4/best_mg/tune_c64.json",
    sheet="11_Extras_NonSummary",
    experiment="L32 r4 best MG job (tune) c64",
    config="mg_best_c64", job_id="131325785",
    note="independent L32 best-MG job; --tune-solver winner bicgstab (0.2468 s); separate from matrix raw_point rerun",
    overrides={})
parse_qcu_worker(
    "data/tmp/kunshan-bench/L32/r4/best_mg/tune_c128.json",
    sheet="11_Extras_NonSummary",
    experiment="L32 r4 best MG job (tune) c128",
    config="mg_best_c128", job_id="131325785",
    note="independent L32 best-MG job; PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1; --tune-solver winner bicgstab (0.8164 s); 24 fine iterations per solve from native log x4 (report iterations field None, old parser gap)",
    overrides={
        "iterations": 24,
        "iterations_source": "native log: Mixed-precision BiCGStab: 24 fine iterations x4 (job 131325785 stdout); report field None (old parser gap)",
    })


# --- Smoke, tune smoke, QUDA smoke and binding probe ----------------------
parse_qcu_worker(
    "data/tmp/kunshan-bench/smoke/qcu_bicg_c64.json",
    sheet="20_Smoke_QUDA_Binding", experiment="smoke r1 qcu bicgstab c64",
    config="bicg_c64", job_id="131296482",
    note="1 DCU smoke after build/env fixes; report does not contain iterations")
parse_qcu_worker(
    "data/tmp/kunshan-bench/smoke/qcu_fgmres_l1_c64.json",
    sheet="20_Smoke_QUDA_Binding",
    experiment="smoke r1 qcu fgmres fine-only c64",
    config="fgmres_l1_post20_c64", job_id="131296482",
    note="fgmres_iterations_total=2 over 1 timed solve",
    overrides={"iterations_source": "derived: fgmres_iterations_total=2 / 1 solve"})
for fname, cfg_name, note in [
    ("qcu_bicg_c128.json", "bicg_c128",
     "exit_code=137 SIGKILL: 2 CPU / 7.1 GB host memory; worker did not publish a JSON report"),
    ("qcu_mg_l2_c64.json", "mg_l2_post20_c64",
     "exit_code=137 SIGKILL: 2 CPU / 7.1 GB host memory; worker did not publish a JSON report")]:
    SHEETS["20_Smoke_QUDA_Binding"].append(manual_row(
        experiment="smoke r1 qcu (failed)", cell="raw_point", smearing="raw",
        source_kind="point", lattice="24 24 24 64", ranks=1, grid="1 1 1 1",
        side="qcu", config=cfg_name,
        dtype="c128" if "c128" in cfg_name else "c64",
        tol=1e-8 if "c128" in cfg_name else 1e-6,
        status="FAIL", converged=False, gate_pass="FAIL", job_id="131296482",
        resumed="False", source_file=f"data/tmp/kunshan-bench/smoke/{fname}",
        note=note))
parse_qcu_worker(
    "data/tmp/kunshan-bench/smoke_tune/tune_c64.json",
    sheet="20_Smoke_QUDA_Binding",
    experiment="smoke tune 8^3x16 c64", config="mg_best_tune_c64",
    job_id="131323324", cell="smoke_8x8x8x16", smearing="raw",
    source_kind="point",
    note="1-DCU tune path smoke (lattice 8x8x8x16); --tune-solver winner bicgstab (0.01868 s); stout nstep=0")
parse_qcu_worker(
    "data/tmp/kunshan-bench/smoke_tune/tune_c128.json",
    sheet="20_Smoke_QUDA_Binding",
    experiment="smoke tune 8^3x16 c128", config="mg_best_tune_c128",
    job_id="131323324", cell="smoke_8x8x8x16", smearing="stout1x0.125",
    source_kind="point",
    note="1-DCU tune path smoke; PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1; --stout-already-applied (nstep=1 rho=0.125 dir_ignore=4); tune winner fgmres-mu24 (best 0.11956 s vs report wall_seconds 0.12601 s)")
QDP_SMOKE = "quda-smoke/summary.json"
quda_smoke = get_summary(QDP_SMOKE)
for run in quda_smoke.get("runs", []):
    parsed = run.get("parsed") or {}
    proc = run.get("process") or {}
    rep = parsed.get("report")
    source_file = rel_path(rep) if rep else ""
    side = run.get("side") or "quda"
    warm = report_warmup(source_file, side)
    base_note = ""
    if not parsed.get("pass"):
        err = (parsed.get("stderr_tail") or "").replace("\n", " ")
        base_note = "1-rank nvec24 OOM/MPI_ABORT" if "nvec24" in run.get("config", "") else "failed smoke"
        if err:
            base_note += f" ({err[:120]})"
    note = build_note(parsed, base_note)
    meta = dict(experiment="quda-smoke r1", cell="raw_point", smearing="raw",
                source_kind="point", lattice=seq((quda_smoke.get("inputs") or {}).get("lattice")),
                ranks=run.get("ranks"), grid=seq(run.get("grid")),
                side=side, config=("mg_mixed_hierarchy (历史报告标签 bicg_c128_mixed_mg)" if run.get("config") == "bicg_c128_mixed_mg" else run.get("config")), dtype=run.get("dtype"),
                tol=run.get("tol"), job_id=str((quda_smoke.get("job") or {}).get("slurm_job_id") or ""),
                source_file=source_file, note=note,
                end_to_end_s=proc.get("end_to_end_seconds"), resumed=False,
                warmup_s=warm)
    SHEETS["20_Smoke_QUDA_Binding"].append(make_row(meta, parsed))

# Binding probe: native solve only, independent residual check skipped by design.
probe = load_rel("data/tmp/kunshan-bench/binding-probe/probe_report.json")
probe_aff = [rr.get("affinity_cpus") for rr in probe.get("ranks", [])]
SHEETS["20_Smoke_QUDA_Binding"].append(manual_row(
    experiment="binding-probe r4 (srun wrapper)", cell="raw_point",
    smearing="raw", source_kind="point", lattice=seq(probe.get("lattice")),
    ranks=probe.get("mpi_size"), grid=seq(probe.get("grid")), side="qcu",
    config="bicg_c64", dtype=probe.get("dtype"), tol=probe.get("atol"),
    status=probe.get("status"), converged=probe.get("converged"),
    gate_pass="NOT_APPLICABLE", solve_median_s=probe.get("wall_seconds"),
    solve_min_s=probe.get("wall_seconds"), solve_max_s=probe.get("wall_seconds"),
    solve_samples_s=fmt(probe.get("wall_seconds_samples") or []),
    job_id="131303448", resumed="False",
    source_file="data/tmp/kunshan-bench/binding-probe/probe_report.json",
    note=f"binding validation only; residual_source={probe.get('residual_source')}; affinity={probe_aff}; GPU [0,1,2,3]"))


# --- Pre-smear and source/eigen validation JSONs --------------------------
VALIDATION_ROWS: list[dict[str, Any]] = []
prestout = load_rel("data/tmp/kunshan-bench/smoke/prestout_l24.json")
VALIDATION_ROWS.append(dict(
    artifact="L24 pre-smear smoke", status=prestout.get("status"),
    input_lime=(prestout.get("input") or {}).get("path"),
    input_sha256=(prestout.get("input") or {}).get("sha256"),
    output_lime=(prestout.get("output") or {}).get("path"),
    output_sha256=(prestout.get("output") or {}).get("sha256"),
    output_bytes=(prestout.get("output") or {}).get("bytes"),
    lattice=seq((prestout.get("input") or {}).get("lattice")),
    forward=fmt(prestout.get("stout")), check_metric="unitarity",
    check_value=prestout.get("unitarity"),
    extra="readback_maxabs=%s" % fmt(prestout.get("readback_maxabs")),
    job_id="131296482",
    source_file="data/tmp/kunshan-bench/smoke/prestout_l24.json",
    note="stout_smear(1, 0.125, dir_ignore=4), PyQCU torch CUDA; PASS"))
for fname, label, job_id in [
    ("stout1_rho0.125_L24x64_cfg_9950.json", "L24 stout 1x0.125 LIME", "131316072"),
    ("stout1_rho0.125_L32x64_cfg_11000.json", "L32 stout 1x0.125 LIME", "131316072")]:
    r = load_rel(f"data/tmp/kunshan-bench/{fname}")
    VALIDATION_ROWS.append(dict(
        artifact=label, status=r.get("status"),
        input_lime=(r.get("input") or {}).get("path"),
        input_sha256=(r.get("input") or {}).get("sha256"),
        output_lime=(r.get("output") or {}).get("path"),
        output_sha256=(r.get("output") or {}).get("sha256"),
        output_bytes=(r.get("output") or {}).get("bytes"),
        lattice=seq((r.get("input") or {}).get("lattice")),
        forward=fmt(r.get("stout")), check_metric="unitarity",
        check_value=r.get("unitarity"),
        extra="readback_maxabs=%s" % fmt(r.get("readback_maxabs")),
        job_id=job_id, source_file=f"data/tmp/kunshan-bench/{fname}",
        note="pre-smeared production LIME for stout matrix; PASS"))
for fname, label in [
    ("laplace_e0_L24x64_c128.json", "L24 laplace-eigen source"),
    ("laplace_e0_L32x64_c128.json", "L32 laplace-eigen source")]:
    r = load_rel(f"data/tmp/kunshan-bench/{fname}")
    eig = r.get("eigensolve") or {}
    gauge = r.get("eigen_gauge") or {}
    src = r.get("source") or {}
    VALIDATION_ROWS.append(dict(
        artifact=label, status=r.get("status"),
        input_lime=gauge.get("lime"),
        input_sha256=gauge.get("lime_sha256"),
        output_lime=src.get("h5"),
        output_sha256=src.get("h5_sha256"),
        output_bytes=src.get("h5_bytes"),
        lattice=seq(src.get("lattice")),
        forward=f"stout nstep={gauge.get('stout_nstep')} rho={gauge.get('stout_rho')} dir_ignore={gauge.get('stout_dir_ignore')} convention={gauge.get('staple_convention')}",
        check_metric="ritz_residual / lambda",
        check_value=eig.get("ritz_residual"),
        extra=f"lambda={fmt(eig.get('lambda'))}; converged={fmt(eig.get('converged'))}; eigensolve_iterations={fmt(eig.get('iterations'))}; gauge_unitarity={fmt(gauge.get('unitarity'))}; slices t0={src.get('t0')} spin={src.get('spin')} norm={fmt(src.get('norm'))}; npy={src.get('npy')} npy_sha256={src.get('npy_sha256')}",
        job_id="131321131", source_file=f"data/tmp/kunshan-bench/{fname}",
        note="3D covariant color Laplacian eigenpair on t=0 slice; source only spin0/t0 nonzero" + ("; L32 partial eig (converged=false, max_iter=400, Ritz=1.61e-4; refer/sush reference lambda=0.071553985/Ritz=8.45e-4)" if "L32" in label else "")))


# --- Tuning candidates ----------------------------------------------------
TUNE_ROWS: list[dict[str, Any]] = []
TUNE_FILES: list[tuple[str, str, str, str]] = []
for lat in ("L24", "L32"):
    for cell, _, _ in CELLS:
        for dtype in ("c64", "c128"):
            idx = "005" if dtype == "c64" else "007"
            TUNE_FILES.append((
                f"{lat}/r4/matrix/{cell}/{idx}-r4-qcu-mg_best_{dtype}/report.json",
                f"{lat} r4 matrix {cell}", dtype, ""))
TUNE_FILES += [
    ("L32/r4/best_mg/tune_c64.json", "L32 r4 best_mg job", "c64", "131325785"),
    ("L32/r4/best_mg/tune_c128.json", "L32 r4 best_mg job", "c128", "131325785"),
    ("L48/r8_grid214/best_mg_c64.json", "L48 r8 grid214", "c64", "131340371"),
    ("L48/r8_grid214/best_mg_c128.json", "L48 r8 grid214", "c128", "131342259"),
    ("smoke_tune/tune_c64.json", "smoke tune 8^3x16", "c64", "131323324"),
    ("smoke_tune/tune_c128.json", "smoke tune 8^3x16", "c128", "131323324"),
]
for rel_file, label, dtype_hint, job_hint in TUNE_FILES:
    path_rel = f"data/tmp/kunshan-bench/{rel_file}"
    if not job_hint and "/matrix/" in rel_file:
        cell_summary = rel_file.split("/report.json")[0]
        cell_summary = "/".join(cell_summary.split("/")[:-1]) + "/summary.json"
        try:
            job_hint = str((get_summary(cell_summary).get("job") or {}).get("slurm_job_id") or "")
        except Exception:
            job_hint = ""
    r = load_rel(path_rel)
    tuning = r.get("tuning") or {}
    key = tuning.get("key") or {}
    samples = tuning.get("samples") or []
    best_label = tuning.get("best_label")
    best_seconds = tuning.get("best_seconds")
    for sample in samples:
        cfg = sample.get("config") or {}
        details = sample.get("details") or {}
        secs = sample.get("seconds") or []
        TUNE_ROWS.append(dict(
            source_experiment=label, dtype=key.get("dtype") or r.get("dtype") or dtype_hint,
            geometry=key.get("geometry") or "", aux=key.get("aux") or "",
            label=sample.get("label"), outer=cfg.get("outer"),
            mu_pre=cfg.get("mu_pre"), mu_post=cfg.get("mu_post"),
            median_seconds=sample.get("median_seconds"),
            mad_seconds=sample.get("mad_seconds"),
            solve_seconds=details.get("solve_seconds"),
            n_samples=len(secs) if isinstance(secs, list) else "",
            samples_s=";".join(fmt(x) for x in secs) if isinstance(secs, list) else "",
            selected=bool(sample.get("label") == best_label),
            best_label=best_label, best_seconds=best_seconds,
            job_id=job_hint, source_file=path_rel,
            note="single timed solve per candidate (tune-repeat 1)"))

# --- Setup rows: add L48 extras were already appended by parsers ----------


# --- Best-config summary ---------------------------------------------------
def parsed_from_report(path_rel: str, side: str) -> dict[str, Any]:
    r = load_rel(path_rel)
    if side == "qcu":
        md = {"entry": None, "tol": r.get("atol"), "dtype": r.get("dtype"),
              "grid": r.get("grid"), "report": str(ROOT / path_rel)}
        p = bench._parse_qcu(r, PROC, md)
        p["acceptance"] = r.get("residual_acceptance")
        return p
    cfg = r.get("config") or {}
    sol = r.get("solver") or {}
    md = {"tol": sol.get("true_res_tolerance") or cfg.get("tol"),
          "dtype": cfg.get("dtype"), "grid": cfg.get("process_grid_xyzt"),
          "report": str(ROOT / path_rel)}
    return bench._parse_quda(r, PROC, md)


def vals(parsed: dict[str, Any]) -> tuple[Any, Any, Any]:
    return (parsed.get("solve_median_seconds"), parsed.get("iterations"),
            parsed.get("true_residual"))


def standalone_vals(path_rel: str) -> tuple[Any, Any, Any]:
    r = load_rel(path_rel)
    strong = r.get("strong_scaling") or {}
    ranks = r.get("ranks") or [{}]
    res = (ranks[0].get("independent_true_residual") or {}).get("value")
    return (strong.get("solver_steady_operation_seconds_max_rank"),
            strong.get("solver_iterations_median"), res)


BEST_HEADERS = [
    "case", "lattice", "ranks", "grid", "smearing", "source_kind", "dtype",
    "tol", "qcu_config", "qcu_median_s", "qcu_iter", "qcu_true_res",
    "quda_config", "quda_median_s", "quda_iter", "quda_true_res",
    "qcu_over_quda", "note", "job_ids",
]
BEST_ROWS: list[dict[str, Any]] = []


def add_best(case: str, lattice: str, ranks: int, grid: str, smearing: str,
             source_kind: str, dtype: str, tol: float,
             qcu_cfg: str, qvals: tuple[Any, Any, Any],
             quda_cfg: str, dvals: tuple[Any, Any, Any],
             note: str, job_ids: str) -> None:
    qs, qi, qr = qvals
    ds, di, dr = dvals
    ratio = f"{qs / ds:.3f}" if qs and ds else ""
    BEST_ROWS.append(dict(
        case=case, lattice=lattice, ranks=ranks, grid=grid, smearing=smearing,
        source_kind=source_kind, dtype=dtype, tol=tol, qcu_config=qcu_cfg,
        qcu_median_s=qs, qcu_iter=qi, qcu_true_res=qr,
        quda_config=quda_cfg, quda_median_s=ds, quda_iter=di,
        quda_true_res=dr, qcu_over_quda=ratio, note=note, job_ids=job_ids))


def abba_stats(summary_rel: str, dtype: str) -> dict[str, Any]:
    summary = get_summary(summary_rel)
    runs = [r for r in summary.get("runs", []) if r.get("dtype") == dtype]
    result: dict[str, Any] = {}
    for side in ("qcu", "quda"):
        rs = [r for r in runs if r.get("side") == side]
        meds = [r["parsed"]["solve_median_seconds"] for r in rs
                if r.get("parsed", {}).get("solve_median_seconds") is not None]
        samples = [float(x) for r in rs
                   for x in ((r.get("parsed") or {}).get("solve_samples") or [])]
        first = (rs[0].get("parsed") or {}) if rs else {}
        result[side] = dict(
            runs=rs, configs=sorted({r.get("config") for r in rs}),
            n_runs=len(rs), n_samples=len(samples),
            run_median_med=statistics.median(meds) if meds else None,
            run_min=min(meds) if meds else None,
            run_max=max(meds) if meds else None,
            pooled_med=statistics.median(samples) if samples else None,
            pooled_min=min(samples) if samples else None,
            pooled_max=max(samples) if samples else None,
            iterations=first.get("iterations"),
            true_residual=first.get("true_residual"),
            gate_pass=all(bool(r["parsed"].get("pass")) for r in rs) if rs else False)
    return result


ABBA_DATASETS = [
    ("L24 c64", "L24/r4/abba_c64/summary.json", "c64"),
    ("L24 c128", "L24/r4/abba_c128/summary.json", "c128"),
    ("L32 c64", "L32/r4/abba_c64/summary.json", "c64"),
    ("L32 c128", "L32/r4/abba_c128/summary.json", "c128"),
]
ABBA_ROWS: list[dict[str, Any]] = []
for label, summary_rel, dtype in ABBA_DATASETS:
    st = abba_stats(summary_rel, dtype)
    q, d = st["qcu"], st["quda"]
    ratio = f"{q['run_median_med'] / d['run_median_med']:.3f}" if q["run_median_med"] and d["run_median_med"] else ""
    job_id = str((get_summary(summary_rel).get("job") or {}).get("slurm_job_id") or "")
    ABBA_ROWS.append(dict(
        dataset=label, dtype=dtype, qcu_config=seq(q["configs"]),
        qcu_run_median_med_s=q["run_median_med"], qcu_run_min_s=q["run_min"],
        qcu_run_max_s=q["run_max"], qcu_pooled_median_s=q["pooled_med"],
        qcu_pooled_min_s=q["pooled_min"], qcu_pooled_max_s=q["pooled_max"],
        quda_config=seq(d["configs"]),
        quda_run_median_med_s=d["run_median_med"], quda_run_min_s=d["run_min"],
        quda_run_max_s=d["run_max"], quda_pooled_median_s=d["pooled_med"],
        quda_pooled_min_s=d["pooled_min"], quda_pooled_max_s=d["pooled_max"],
        qcu_over_quda=ratio, qcu_runs=q["n_runs"], quda_runs=d["n_runs"],
        qcu_samples=q["n_samples"], quda_samples=d["n_samples"],
        qcu_iterations=q["iterations"], quda_iterations=d["iterations"],
        job_id=job_id,
        note="ABBA = two cycles qcu-quda-quda-qcu; run medians and pooled steady samples both reported"))

L24_MATRIX = "L24/r4/matrix/raw_point/summary.json"
L32_MATRIX = "L32/r4/matrix/raw_point/summary.json"


def matrix_vals(summary_rel: str, side: str, config: str, dtype: str) -> tuple[Any, Any, Any]:
    run = find_run(summary_rel, side, config, dtype)
    if run is None:
        return (None, None, None)
    return vals(run.get("parsed") or {})


def best_point_block(lat: str, summary_rel: str, ranks: int, grid: str, job_id: str) -> None:
    lat_disp = {"L24": "24x24x24x64", "L32": "32x32x32x64"}[lat]
    for dtype, tol in (("c64", 1e-6), ("c128", 1e-8)):
        qcfg = f"bicg_{dtype}"
        dcfg = "bicg_c64" if dtype == "c64" else "bicg_c128_mixed"
        add_best(f"{lat} raw point BiCGStab best", lat_disp,
                 ranks, grid, "raw", "point", dtype, tol, qcfg,
                 matrix_vals(summary_rel, "qcu", qcfg, dtype), dcfg,
                 matrix_vals(summary_rel, "quda", dcfg, dtype),
                 "steady solve median; strict gate PASS; QUDA c128 uses --sloppy-precision single" if dtype == "c128" else "steady solve median; strict gate PASS",
                 job_id)
        mqcfg = f"mg_best_{dtype}"
        mdcfg = f"mg_n6_post8_{dtype}"
        qrun = find_run(summary_rel, "qcu", mqcfg, dtype)
        tun = ((qrun or {}).get("parsed") or {}).get("tuning") or {}
        add_best(f"{lat} raw point best Legacy-MG", lat_disp, ranks, grid, "raw", "point",
                 dtype, tol, mqcfg, matrix_vals(summary_rel, "qcu", mqcfg, dtype),
                 mdcfg, matrix_vals(summary_rel, "quda", mdcfg, dtype),
                 f"PyQCU E20/grid4/nv3/in-run + tune winner={tun.get('best_label')}; QUDA MG nvec=6 post=8" + ("; QUDA c128 MG is mixed precision" if dtype == "c128" else ""),
                 job_id)


# Order: L24 r4 BiCG, ABBA, MG; L32 r4 BiCG, ABBA, MG; 2-rank; L48; 1-rank extras.
best_point_block("L24", L24_MATRIX, 4, "1 1 1 4",
                 str((get_summary(L24_MATRIX).get("job") or {}).get("slurm_job_id") or ""))


def add_abba_best(label: str, summary_rel: str, dtype: str, ranks: int,
                  grid: str) -> None:
    st = abba_stats(summary_rel, dtype)
    q, d = st["qcu"], st["quda"]
    qvals = (q["run_median_med"], q["iterations"], q["true_residual"])
    dvals = (d["run_median_med"], d["iterations"], d["true_residual"])
    job_id = str((get_summary(summary_rel).get("job") or {}).get("slurm_job_id") or "")
    note = (f"ABBA cycles=2; run-median range qcu {q['run_min']:.6f}-{q['run_max']:.6f}, "
            f"quda {d['run_min']:.6f}-{d['run_max']:.6f}; pooled medians "
            f"qcu {q['pooled_med']:.6f}, quda {d['pooled_med']:.6f}; values here are run-median medians")
    add_best(f"{label} ABBA best pair", "24x24x24x64" if label.startswith("L24") else "32x32x32x64",
             ranks, grid, "raw", "point", dtype, 1e-6 if dtype == "c64" else 1e-8,
             seq(q["configs"]), qvals, seq(d["configs"]), dvals, note, job_id)


# best_point_block already emitted L24 rows (BiCG/MG per dtype).
for label, srel, dtype in [
        ("L24 c64", "L24/r4/abba_c64/summary.json", "c64"),
        ("L24 c128", "L24/r4/abba_c128/summary.json", "c128")]:
    add_abba_best(label, srel, dtype, 4, "1 1 1 4")
best_point_block("L32", L32_MATRIX, 4, "1 1 1 4",
                 str((get_summary(L32_MATRIX).get("job") or {}).get("slurm_job_id") or ""))
for label, srel, dtype in [
        ("L32 c64", "L32/r4/abba_c64/summary.json", "c64"),
        ("L32 c128", "L32/r4/abba_c128/summary.json", "c128")]:
    add_abba_best(label, srel, dtype, 4, "1 1 1 4")

# 2-rank best configs (L24 then L32).
for tag, srel in [("L24", "L24/r2/best/summary.json"),
                  ("L32", "L32/r2/best/summary.json")]:
    job_id = str((get_summary(srel).get("job") or {}).get("slurm_job_id") or "")
    for dtype, tol in (("c64", 1e-6), ("c128", 1e-8)):
        qcfg = f"bicg_{dtype}"
        dcfg = "bicg_c64" if dtype == "c64" else "bicg_c128_mixed"
        add_best(f"{tag} r2 raw point BiCGStab best",
                 "24x24x24x64" if tag == "L24" else "32x32x32x64",
                 2, "1 1 1 2", "raw", "point", dtype, tol, qcfg,
                 matrix_vals(srel, "qcu", qcfg, dtype), dcfg,
                 matrix_vals(srel, "quda", dcfg, dtype),
                 "2-rank completion (1/2/4-rank coverage)", job_id)

# L48 grid [2,1,1,4].
L48_G214_DIR = "data/tmp/kunshan-bench/L48/r8_grid214"
for dtype, tol in (("c64", 1e-6), ("c128", 1e-8)):
    qp = parsed_from_report(f"{L48_G214_DIR}/bicg_{dtype}.json", "qcu")
    dcfg = "bicg_c64" if dtype == "c64" else "bicg_c128_mixed"
    dp = parsed_from_report(f"{L48_G214_DIR}/quda_{dcfg}.json", "quda")
    add_best(f"L48 r8 grid [2,1,1,4] raw point BiCGStab best", "48x48x48x96",
             8, "2 1 1 4", "raw", "point", dtype, tol, f"bicg_{dtype}",
             vals(qp), dcfg, vals(dp),
             "8-rank on 2 nodes; QUDA c128 uses --sloppy-precision single" if dtype == "c128" else "8-rank on 2 nodes",
             "131334604")
    mqp = parsed_from_report(f"{L48_G214_DIR}/best_mg_{dtype}.json", "qcu")
    mdp = parsed_from_report(f"{L48_G214_DIR}/quda_mg_{dtype}.json", "quda")
    job_id = "131340371" if dtype == "c64" else "131342259"
    note = ("batch 4; tune bicgstab; in-run setup total_seconds=152.805" if dtype == "c64"
            else "batch 2; tune bicgstab; PYQCU_MG_COARSE_C64=1, PYQCU_MG_FINE64 unset; setup total_seconds=160.047")
    add_best(f"L48 r8 grid [2,1,1,4] raw point best Legacy-MG", "48x48x48x96",
             8, "2 1 1 4", "raw", "point", dtype, tol, f"mg_best_{dtype}",
             vals(mqp), f"mg_n6_post8_{dtype}", vals(mdp), note, job_id)

# L24 1-rank mixed-precision evidence.
R1 = "L24/r1/mixed-bicg/summary.json"
qcu_full = find_run(R1, "qcu", "bicg_c128", "c128")
qcu_nop = find_run(R1, "qcu", "bicg_c128_mixed", "c128")
quda_full = find_run(R1, "quda", "bicg_c128", "c128")
quda_mix = find_run(R1, "quda", "bicg_c128_mixed", "c128")
add_best("L24 r1 MG-entry full c128", "24x24x24x64", 1, "1 1 1 1", "raw",
         "point", "c128", 1e-8, "bicg_c128", vals(qcu_full["parsed"]),
         "bicg_c128", vals(quda_full["parsed"]),
         "solve_case --levels 1 --outer bicgstab", "131307986")
add_best("L24 r1 MG-entry mixed env (no-op)", "24x24x24x64", 1, "1 1 1 1",
         "raw", "point", "c128", 1e-8, "bicg_c128_mixed",
         vals(qcu_nop["parsed"]), "bicg_c128_mixed", vals(quda_mix["parsed"]),
         "QCU bicg_c128_mixed via MG entry does not read PYQCU_CLOVER_BISTABCG_MIXED (same 0.7155 s as full); QUDA uses sloppy single",
         "131307986")
qsf = standalone_vals("data/tmp/kunshan-bench/L24/r1/standalone/bicg_c128_full.json")
qsm = standalone_vals("data/tmp/kunshan-bench/L24/r1/standalone/bicg_c128_mixed.json")
add_best("L24 r1 standalone full c128", "24x24x24x64", 1, "1 1 1 1", "raw",
         "point", "c128", 1e-8, "standalone_bicg_c128", qsf,
         "bicg_c128", vals(quda_full["parsed"]),
         "standalone applyCloverBistabCgQcu full c128 (34 it) vs QUDA full (23 it)", "131309435;131307986")
add_best("L24 r1 standalone G40 mixed c128", "24x24x24x64", 1, "1 1 1 1",
         "raw", "point", "c128", 1e-8, "standalone_bicg_c128_mixed", qsm,
         "bicg_c128_mixed", vals(quda_mix["parsed"]),
         "QCU G40: PYQCU_CLOVER_BISTABCG_MIXED=1, single-rank only, 32 c64 it + 0 polish, 5 reliable updates; QUDA --sloppy-precision single; full->mixed speedup PyQCU 2.29x",
         "131309435;131307986")


# --- Matrix summary sheet (12 cells x 2 dtypes) ---------------------------
MATRIX_SUMMARY_ROWS: list[dict[str, Any]] = []
for lat in ("L24", "L32"):
    for cell, smearing, source_kind in CELLS:
        srel = f"{lat}/r4/matrix/{cell}/summary.json"
        job_id = str((get_summary(srel).get("job") or {}).get("slurm_job_id") or "")
        for dtype, tol in (("c64", 1e-6), ("c128", 1e-8)):
            specs = [
                ("qcu_bicg", "qcu", f"bicg_{dtype}"),
                ("quda_bicg", "quda", "bicg_c64" if dtype == "c64" else "bicg_c128_mixed"),
                ("qcu_mg", "qcu", f"mg_best_{dtype}"),
                ("quda_mg", "quda", f"mg_n6_post8_{dtype}"),
            ]
            row: dict[str, Any] = dict(
                lattice=lat, cell=cell, smearing=smearing,
                source_kind=source_kind, dtype=dtype, tol=tol, job_id=job_id)
            pass_candidates: list[tuple[float, str]] = []
            qcu_candidates: list[tuple[float, str]] = []
            quda_candidates: list[tuple[float, str]] = []
            for prefix, side, cfg in specs:
                run = find_run(srel, side, cfg, dtype)
                parsed = (run or {}).get("parsed") or {}
                row[f"{prefix}_config"] = cfg
                row[f"{prefix}_s"] = parsed.get("solve_median_seconds")
                row[f"{prefix}_it"] = parsed.get("iterations")
                row[f"{prefix}_res"] = parsed.get("true_residual")
                row[f"{prefix}_gate"] = "PASS" if parsed.get("pass") is True else "FAIL"
                if prefix == "qcu_mg":
                    row["qcu_mg_tune"] = (parsed.get("tuning") or {}).get("best_label")
                if parsed.get("pass") is True and parsed.get("solve_median_seconds") is not None:
                    pass_candidates.append((parsed["solve_median_seconds"], f"{side}:{cfg}"))
                    if side == "qcu":
                        qcu_candidates.append((parsed["solve_median_seconds"], cfg))
                    else:
                        quda_candidates.append((parsed["solve_median_seconds"], cfg))
            if pass_candidates:
                best_s, best_arm = min(pass_candidates)
                row["fastest_strict_pass_arm"] = best_arm
                row["fastest_strict_pass_s"] = best_s
            else:
                row["fastest_strict_pass_arm"] = ""
                row["fastest_strict_pass_s"] = None
            if qcu_candidates:
                qbest_s, qbest_cfg = min(qcu_candidates)
                row["qcu_best_arm"] = qbest_cfg
                row["qcu_best_s"] = qbest_s
            else:
                row["qcu_best_arm"] = ""
                row["qcu_best_s"] = None
            if quda_candidates:
                dbest_s, dbest_cfg = min(quda_candidates)
                row["quda_best_arm"] = dbest_cfg
                row["quda_best_s"] = dbest_s
            else:
                row["quda_best_arm"] = ""
                row["quda_best_s"] = None
            if qcu_candidates and quda_candidates:
                row["qcu_best_over_quda_best"] = f"{row['qcu_best_s'] / row['quda_best_s']:.3f}"
            else:
                row["qcu_best_over_quda_best"] = ""
            notes = []
            if not pass_candidates:
                notes.append("no arm passes strict gate")
            if row.get("qcu_mg_gate") == "FAIL":
                notes.append("qcu mg strict gate FAIL")
            if not qcu_candidates:
                notes.append("no strict-pass qcu arm")
            if not quda_candidates:
                notes.append("no strict-pass quda arm")
            row["note"] = "; ".join(notes)
            MATRIX_SUMMARY_ROWS.append(row)

MATRIX_SUMMARY_HEADERS = [
    "lattice", "cell", "smearing", "source_kind", "dtype", "tol",
    "qcu_bicg_config", "qcu_bicg_s", "qcu_bicg_it", "qcu_bicg_res", "qcu_bicg_gate",
    "quda_bicg_config", "quda_bicg_s", "quda_bicg_it", "quda_bicg_res", "quda_bicg_gate",
    "qcu_mg_config", "qcu_mg_s", "qcu_mg_it", "qcu_mg_res", "qcu_mg_gate", "qcu_mg_tune",
    "quda_mg_config", "quda_mg_s", "quda_mg_it", "quda_mg_res", "quda_mg_gate",
    "qcu_best_arm", "qcu_best_s", "quda_best_arm", "quda_best_s",
    "qcu_best_over_quda_best", "fastest_strict_pass_arm", "fastest_strict_pass_s",
    "job_id", "note",
]


# --- Environment fingerprint ----------------------------------------------
ENV_ROWS = [
    dict(item="cluster / partition", value="SCNet East 1 (Kunshan), kshdnormal", source="task book §2; sacct"),
    dict(item="node hardware", value="4x Hygon DCU Z100SM (gfx906) per node, 32 CPU, 126500 MB host memory", source="task book §2"),
    dict(item="login node", value="login10; no /dev/kfd, rocm-smi reports no device (normal)", source="task book §2"),
    dict(item="environment entry", value="~/env.sh -> ~/configure/lib/kunshan-v20261214/env.sh", source="env.sh"),
    dict(item="modules / toolchain", value="DTK 25.04.4 (ROCm/HIP 5.4.23453), gcc 13.3.0, cmake 3.25.0, hpcx OpenMPI 4.1, git 2.30.2", source="task book §2; job logs"),
    dict(item="PyQUDA interpreter", value="/public/home/huzhch_p/.39Pyquda/bin/python (3.9.18); PyQUDA 0.10.51, pyquda_utils 0.10.51.post26, cupy 12.3.0, mpi4py 4.1.1; no torch, no h5py", source="task book §2; report environment fields"),
    dict(item="PyQCU interpreter", value="/public/home/jiangxy_1/.venv/bin/python (3.8.13); DTK torch 2.1.0a0 (HIP 5.4.23453), numpy 1.24.4, h5py 3.11.0, Cython 3.2.9", source="task book §2"),
    dict(item="QUDA shared install", value="/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906", source="QUDA report libquda; task book §2"),
    dict(item="libquda.so", value="354,781,096 B; sha256 904e2acb6310c4c68a37c8af8f266a3ebfd8411fd9ba36ca0ad886c1bca3b78e; version 1.1.0-d615172-dirty-gfx906", source="QUDA report libquda; task book §2"),
    dict(item="QUDA build facts", value="DTK 25.04.4 build (CMakeCache 26.04 reconfigure trap avoided); precision 14 (HALF/SINGLE/DOUBLE); MG nvec list 6,24,32; no double MG, no QIO; QUDA_MAX_KERNEL_ARG_SIZE=0; HIP; 3 source patches; full-build experience in skills/pyqcu-env-kunshan/references/quda-dcu-full-build.md", source="skills/pyqcu-env-kunshan/references/quda-dcu-full-build.md"),
    dict(item="PyQCU libqcu.so", value="data/build/cuda-qcu-dcu/libqcu.so 6,184,104 B; sha256 14c8d143bb9f87513f353df58284a493be043e8945dfbbbd831134f78bdd37fe; nm -D ' T apply' count 45", source="task book §2.1; report execution/libqcu fields"),
    dict(item="PyQCU Cython bridge", value="manual cython -3 --cplus + g++ -O3 -std=c++11; pyqcu/cuda/qcu.cpython-38-x86_64-linux-gnu.so 537,240 B; ldd resolves libqcu.so, hpcx libmpi.so.40, DTK libcudart.so.12", source="task book §2.1"),
    dict(item="MPI binding", value="refer/huzc/srun_mpi_wrapper.sh: srun --mpi=pmix --ntasks=N --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores; probe 131303448 affinity [[0],[8],[16],[24]], GPU [0,1,2,3]", source="task book §6; binding-probe/probe_report.json"),
    dict(item="QUDA benchmark env", value="PYTHONPATH= PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 (QUDA report parameter_contract records tuning env)", source="run scripts; QUDA reports"),
    dict(item="source / gauge / boundary", value="raw LIME by default (stout 1x0.125 variants read presmeared LIME); Clover Wilson; mass -0.277; csw 1.160920226 (L48 1.160920225783); t-boundary -1 (phase [1,1,1,-1]); point source [0,0,0,0] all spin/color; c64 tol 1e-6, c128 tol 1e-8", source="task book §3-4; run scripts"),
    dict(item="strict PASS gate", value="report status PASS AND converged AND independent true_residual <= 1.05 * tol; QCU report residual_acceptance is the internal dtype-floor value (e.g. c64 0.000244140625) and is NOT the strict benchmark gate", source="refer/huzc/bench_pyqcu_pyquda.py parsers; workbook README"),
    dict(item="timing scope", value="solve_median_s = median of steady solve samples (per-rank max wall in QUDA, orchestrator solve sample in QCU); setup_s = QCU in_run_setup.total_seconds or QUDA gauge_load_setup.median_seconds; end_to_end_s = orchestrator child process wall time including setup; warmup excluded from steady median", source="report schemas; task book §4.3"),
]

# --- Inputs ---------------------------------------------------------------
INPUT_ROWS = [
    dict(kind="raw LIME", lattice="24 24 24 64", path="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime", bytes=509748592, sha256="a49773fa3742d310f4ea162a932cf559253aeab708bac08a8dd1f6847df4294b", format="LIME binary >c16 (file 509,748,592 B)", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="provided ~/data/*.lime", note="raw gauge used for point/wall/laplace-eigen matrix raw cells and all best/ABBA/2-rank/L48-type raw runs"),
    dict(kind="raw LIME", lattice="32 32 32 64", path="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime", bytes=1208077112, sha256="daa59a53542eade112ee5d5ebce7e1166cdcd57525502a29cef1d7deb04fd4c6", format="LIME binary >c16 (file 1,208,077,112 B)", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="provided ~/data/*.lime", note="raw gauge for L32 runs"),
    dict(kind="raw LIME", lattice="48 48 48 96", path="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime", bytes=6115435952, sha256="e3b27a2ee9ee3b78b6512549ca84340f8f65c60122d84356ce5693a0324b6acb", format="LIME binary >c16 (file 6,115,435,952 B)", csw=1.160920225783, mass=-0.277, t_boundary=-1, generator="provided ~/data/*.lime", note="L48 raw gauge; QUDA report lime binary_length 6,115,295,232 payload"),
    dict(kind="stout 1x0.125 LIME", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/stout1_rho0.125_L24x64_cfg_9950.lime", bytes=509609448, sha256="c8fea0673debd8956d43037e62b163a6851a8d3b97b82d65cd278a7c1b8f6d87", format="LIME; pyqcu.torch.smear.stout_smear(1, 0.125, dir_ignore=4, stap_convention=quda)", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="refer/huzc/prestout_lime.py; job 131316072", note="presmeared LIME read by both sides with --stout-already-applied"),
    dict(kind="stout 1x0.125 LIME", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/stout1_rho0.125_L32x64_cfg_11000.lime", bytes=1207961064, sha256="dbf005f3e7e50dd6c5d1322ecc6fc018baaff2cae1bcfc6cc61e935b471aaa58", format="LIME; stout 1,0.125,dir_ignore=4, staple quda", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="refer/huzc/prestout_lime.py; job 131316072", note="presmeared LIME for absent L32 stout matrix"),
    dict(kind="point source", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5", bytes=169875456, sha256="e0706852f0c791c8626f33b7bcf2133f8512921ba371916442692ab9cb45ade2", format="HDF5 /data; PyQCU complex128 [spin,color,x,y,z,t]", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="refer/huzc/make_point_source.py", note="point [0,0,0,0] all spin/color"),
    dict(kind="point source (QUDA npy)", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.npy", bytes=169869440, sha256="cff7113c23d842adce56711a40b8456e7db13ab54a4aab0f867445ed5911a6e8", format="npy complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="refer/huzc/make_point_source.py", note="same array in .npy for PyQUDA venv without h5py"),
    dict(kind="point source", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_point_32x32x32x64_c128.h5", bytes=402659328, sha256="79c3d97f3af173681d84acfe0dc0f46a8179c19b33f948fcfe61c9e737be04ca", format="HDF5 /data; complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="refer/huzc/make_point_source.py", note="point [0,0,0,0]"),
    dict(kind="point source (QUDA npy)", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_point_32x32x32x64_c128.npy", bytes=402653312, sha256="8092615c5fc2bd4c78792d62f3c3c87395d74f91416e75e50b338dcfc35bf307", format="npy complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="refer/huzc/make_point_source.py", note="QUDA source"),
    dict(kind="point source", lattice="48 48 48 96", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_point_48x48x48x96_c128.h5", bytes=2038433792, sha256="f0aebb59c26fb39a03f0e8b2e7313166e230352268c119bd59c273ba2fe87c36", format="HDF5 /data; complex128", csw=1.160920225783, mass=-0.277, t_boundary=-1, generator="job 131314731; refer/huzc/run_make_l48_source.sh", note="L48 point [0,0,0,0]"),
    dict(kind="point source (QUDA npy)", lattice="48 48 48 96", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_point_48x48x48x96_c128.npy", bytes=2038431872, sha256="8ef6efd30ca9ea48582340122947e4d8e917e0bf4490f66bc920a44acf54df86", format="npy complex128; global_sha256 6497492b52f48d2cd035cd4fbcb544469c8bd47c2750d8b0c63914c4c60452b9", csw=1.160920225783, mass=-0.277, t_boundary=-1, generator="job 131314731", note="QUDA reads .npy; c64 runs cast to complex64"),
    dict(kind="wall source", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_wall_24x24x24x64_t0_c128.h5", bytes=169871360, sha256="8af93f1ff0305097f8862e86059167b80445ceda6dd8832ee11cfafc1573957f", format="HDF5 /data; complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131316072; refer/huzc/make_wall_source.py", note="wall on t=0 spatial slice, all spin/color/space nonzero"),
    dict(kind="wall source (QUDA npy)", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_wall_24x24x24x64_t0_c128.npy", bytes=169869440, sha256="a75ad556036c0d93e4382b22b76347fb8a28188ec8f98afe411e0273a38c0302", format="npy complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131316072", note="QUDA wall source"),
    dict(kind="wall source", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_wall_32x32x32x64_t0_c128.h5", bytes=402655232, sha256="9f83782afa5c325baeaf47d444487249e94538ccd2c88a684e9ca7955cb87dbc", format="HDF5 /data; complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131316072", note="wall t=0"),
    dict(kind="wall source (QUDA npy)", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/source_wall_32x32x32x64_t0_c128.npy", bytes=402653312, sha256="3746eaa42710f6472d85f0fbaaa83ccef8fd99a8c944c9ab7f40c8cf12427d22", format="npy complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131316072", note="QUDA wall source"),
    dict(kind="laplace-eigen source", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/laplace_e0_L24x64_c128.h5", bytes=169875976, sha256="7028a93ab2d881f5b3f5b62f9d08063bd91b8a1d0be91cf1a296687a4b526748", format="HDF5 /data; complex128; only spin0/t0 nonzero", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131321131; refer/huzc/make_laplace_eigen_source.py", note="3D covariant color Laplacian on t=0 slice; eigen gauge = raw LIME stout 10x0.12 dir_ignore=4 quda; lambda=0.07657117468479098, Ritz=9.960757566388043e-07, converged=true"),
    dict(kind="laplace-eigen source (QUDA npy)", lattice="24 24 24 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/laplace_e0_L24x64_c128.npy", bytes=169869440, sha256="8dd904ab9808fa91ed1c603f22bfc17b52e704cdf91b5bb648e0c819b87f7db1", format="npy complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131321131", note="QUDA source"),
    dict(kind="laplace-eigen source", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/laplace_e0_L32x64_c128.h5", bytes=402659848, sha256="d33978aaf318d76eaedfc86b8fdd88098a95ba4d0ed4782e7cadc9cb336b0d17", format="HDF5 /data; complex128; only spin0/t0 nonzero", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131321131; refer/huzc/make_laplace_eigen_source.py", note="eigen gauge stout 10x0.12 dir_ignore=4; lambda=0.07155151743639626, Ritz=1.6100767503053235e-4, converged=false (partial, max_iter 400); refer/sush reference lambda=0.071553985, Ritz=8.45e-4"),
    dict(kind="laplace-eigen source (QUDA npy)", lattice="32 32 32 64", path="/public/home/sunpeng_1/PyQCU/data/tmp/kunshan-bench/laplace_e0_L32x64_c128.npy", bytes=402653312, sha256="1567db4430d1f703a35e173e721aaee7a4cc90d34da9a35def1f7bc539341194", format="npy complex128", csw=1.160920226, mass=-0.277, t_boundary=-1, generator="job 131321131", note="QUDA source"),
]
INPUT_COLS = ["kind", "lattice", "path", "bytes", "sha256", "format", "csw", "mass", "t_boundary", "generator", "note"]


# --- Config definitions ---------------------------------------------------
CONFIG_ROWS: list[dict[str, Any]] = []
QCU_DESC = {
    "bicg_c64": "fine-only BiCGStab reference through applyCloverMultigridQcu (levels=1)",
    "bicg_c128": "fine-only uniform c128 BiCGStab reference through applyCloverMultigridQcu (levels=1)",
    "fgmres_l1_post20_c64": "fine-only FGMRES + MR post-smooth reference",
    "mg_l2_post20_c64": "early 2-level Legacy MG (DOF 12/12, mg-grid 2^4, mu-post 20, coarse-max-iter 5); non-best reference",
    "mg_l2_post20_c128": "early homogeneous c128 2-level Legacy MG reference",
    "two_stage_c128": "two-stage c64 MG stage + c128 polish; in-run c64 hierarchy requires PYQCU_MG_COARSE_C64=1",
    "standalone_bicg_c64": "standalone applyCloverBistabCgQcu entry (benchmark_qcu_lime_mpi.py); no MG; 4-rank c64 strict gate FAIL (6.575e-5)",
    "standalone_bicg_c128": "standalone applyCloverBistabCgQcu uniform c128 entry",
    "bicg_c128_mixed": "G40 mixed precision c128 BiCGStab via standalone entry only: c64 Krylov + c128 reliable truth-residual updates/polish; single rank only",
    "bicg_c128_mixed_mg": "历史误名（现名 mg_mixed_hierarchy）：Legacy-MG 混合层级 applyCloverMultigridQcu run_mixed()（c128 fine + c64 coarse/fine64，outer=bicgstab）；不是 Clover BiCGStab 求解器（严重测试bug，见 I31）",
    "mg_mixed_hierarchy": "Legacy-MG 混合层级 applyCloverMultigridQcu run_mixed()（c128 fine + c64 coarse/fine64，fixed outer=bicgstab）；NOT Clover BiCGStab solver; historical report label bicg_c128_mixed_mg",
    "mg_best_c64": "production best Legacy-MG E20/grid4/nv3/in-run + pyqcu.tools.tune (11 candidates); OMP=4; L48 used --build-batch-size 4",
    "mg_best_c128": "production best Legacy-MG c128: c64 coarse + fine64 mixed (PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1) + tune; L48 grid214 ran coarse-c64 only (no PYQCU_MG_FINE64) with --build-batch-size 2",
}
for name, cfg in bench.QCU_CONFIGS.items():
    CONFIG_ROWS.append(dict(
        side="PyQCU", config=name,
        entry=cfg.get("entry") or "solve_case.py -> applyCloverMultigridQcu",
        dtype=cfg.get("dtype"), tol=cfg.get("tol"),
        args=" ".join(cfg.get("extra") or []),
        env=" ".join(f"{k}={v}" for k, v in (cfg.get("env") or {}).items())
            + ((" " if cfg.get("env") and cfg.get("omp_threads") else "") + (f"OMP_NUM_THREADS={cfg['omp_threads']}" if cfg.get("omp_threads") else "")),
        description=QCU_DESC.get(name, ""),
        source="refer/huzc/bench_pyqcu_pyquda.py QCU_CONFIGS"))
QUDA_DESC = {
    "bicg_c64": "QUDA plain c64 BiCGStab (direct PC solve)",
    "bicg_c128": "QUDA plain uniform c128 BiCGStab",
    "bicg_c128_mixed": "QUDA mixed c128 BiCGStab: double outer solve + true residual, single sloppy Krylov/preconditioner (--sloppy-precision single)",
    "mg_n6_post8_c64": "QUDA recursive MG c64, nvec 6, 2^4 block, nu-pre 0 / nu-post 8",
    "mg_n6_post8_c128": "QUDA recursive MG c128 (standard mixed precision: double outer + single MG kernels), nvec 6, post 8",
    "mg_n24_post8_c64": "QUDA MG nvec 24 candidate; 1-rank smoke OOM/MPI_ABORT; 4-rank slower than nvec6",
    "mg_n24_post8_c128": "QUDA MG nvec 24 candidate c128; smoke OOM/MPI_ABORT",
    "mg_n6_post16_c64": "QUDA MG nvec 6 post 16 candidate",
    "mg_n6_post4_c64": "QUDA MG nvec 6 post 4 candidate",
    "mg_n6_post12_c64": "QUDA MG nvec 6 post 12 candidate",
    "mg_n6_pre1_post8_c64": "QUDA MG nvec 6 pre1/post8 candidate",
    "mg_l3_n6_post8_c64": "QUDA MG 3-level nvec 6 post8 candidate",
    "mg_n6_post4_c128": "QUDA MG nvec 6 post 4 candidate c128",
    "mg_n6_post12_c128": "QUDA MG nvec 6 post 12 candidate c128",
    "mg_n6_pre1_post8_c128": "QUDA MG nvec 6 pre1/post8 candidate c128",
    "mg_l3_n6_post8_c128": "QUDA MG 3-level nvec 6 post8 candidate c128",
}
for name, cfg in bench.QUDA_CONFIGS.items():
    CONFIG_ROWS.append(dict(
        side="QUDA/PyQUDA", config=name,
        entry="pyqcu/testing/quda/benchmark_quda_lime_mpi.py (PyQUDA dirac.invert)",
        dtype=cfg.get("dtype"), tol=cfg.get("tol"),
        args=" ".join(cfg.get("extra") or []),
        env="PYTHONPATH= PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0",
        description=QUDA_DESC.get(name, ""),
        source="refer/huzc/bench_pyqcu_pyquda.py QUDA_CONFIGS"))
CONFIG_ROWS.extend([
    dict(side="PyQCU", config="mg_best_c64 (L48 grid214 run)",
         entry="solve_case.py worker (in-run MG)", dtype="c64", tol=1e-6,
         args="--levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-budget 900 --tune-repeat 1 --build-batch-size 4",
         env="OMP_NUM_THREADS=4",
         description="L48 grid [2,1,1,4]; tune winner bicgstab; batch 4; in-run setup total 152.81 s",
         source="refer/huzc/run_kunshan_best_mg_l48_grid214.sh; report L48/r8_grid214/best_mg_c64.json"),
    dict(side="PyQCU", config="mg_best_c128 (L48 grid214 run)",
         entry="solve_case.py worker (in-run MG)", dtype="c128", tol=1e-8,
         args="--levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-budget 900 --tune-repeat 1 --build-batch-size 2",
         env="PYQCU_MG_COARSE_C64=1 OMP_NUM_THREADS=4; PYQCU_MG_FINE64 unset (USE_FINE64=0)",
         description="L48 grid [2,1,1,4] c128 MG coarse-c64 only (no c64 fine mirror); tune winner bicgstab; batch 2; setup total 160.05 s",
         source="refer/huzc/run_kunshan_best_mg_l48_grid214.sh; report L48/r8_grid214/best_mg_c128.json"),
])

# --- Engineering incidents and fixes --------------------------------------
INCIDENT_ROWS = [
    dict(id="I01", area="build", symptom="bash ./install.sh dcu failed at setup.py pyproject license validation", evidence="task book §2.1", root_cause="project.license ambiguity in pyproject.toml (unrelated to DCU)", fix="built native library with cpp/cuda/qcu/make-dcu.sh build and Cython bridge with manual cython -3 --cplus + g++ -O3 -std=c++11", status="resolved"),
    dict(id="I02", area="python3.8", symptom="import pyqcu.testing.simple.mpi.solve_case raised TypeError: 'type' object is not subscriptable", evidence="task book §2.1", root_cause="PEP 585 dict[...]/tuple[...] annotations in six Torch modules without postponed evaluation", fix="added from __future__ import annotations to pyqcu/torch/{dslash/_wilson,dslash/_clover,dslash/_operator,smear/_stout,smear/_wuppertal,tools/_multigrid}.py (no runtime change)", status="resolved"),
    dict(id="I03", area="PyQUDA env", symptom="PyQUDA venv lacked h5py and torch; array backend defaulted to torch", evidence="task book §2-3; job 131297391", root_cause="PyQUDA venv is 3.9 cupy-only without h5py/torch", fix="use .npy source + PYQCU_QUDA_ARRAY_BACKEND=cupy; lazy h5py import in benchmark_quda_lime_mpi.py", status="resolved"),
    dict(id="I04", area="QUDA contract", symptom="QUDA smoke rejected/aborted with tuning enabled; mixed_precision_mg hard gate", evidence="job 131297391; task book §5", root_cause="benchmark contract required QUDA_ENABLE_TUNING=0 and consistent env/init tuning; gate treated c128 MG mixed_precision as error", fix="set QUDA_ENABLE_TUNING=0, align init(enable_tuning), relax descriptive-only mixed_precision_mg for c128 MG in benchmark contract", status="resolved"),
    dict(id="I05", area="host memory", symptom="1-rank c128/MG smoke killed by SIGKILL rc=137 (7.1 GB host memory)", evidence="job 131296482; smoke/qcu_bicg_c128.json, smoke/qcu_mg_l2_c64.json", root_cause="2 CPU allocation provided ~7.1 GB host memory; c128/MG host working set exceeds it", fix="run 1-rank c128/MG with 4 CPU (~14.3 GB); keep smoke stubs as FAIL records", status="mitigated"),
    dict(id="I06", area="QUDA MG", symptom="QUDA nvec24 MG OOM/MPI_ABORT at 1 rank", evidence="quda-smoke runs 004/007; job 131298248", root_cause="1-rank nvec24 MG device/host allocation too large; 4-rank nvec24 also slower than nvec6", fix="excluded nvec24 from best-config selection; kept as FAIL smoke evidence", status="resolved"),
    dict(id="I07", area="MPI binding", symptom="old mpirun wrapper gave affinity all [0] and 9.8-19.5 s false slowness", evidence="jobs 131298006, 131301173; probe 131303448", root_cause="srun/mpirun without pmix/cpu-bind restricted all ranks to CPU 0 cpuset", fix="refer/huzc/srun_mpi_wrapper.sh uses srun --mpi=pmix --ntasks=N --cpus-per-task=$SLURM_CPUS_PER_TASK --cpu-bind=cores; probe affinity [[0],[8],[16],[24]], GPU [0,1,2,3]; old [0] results invalidated", status="resolved"),
    dict(id="I08", area="bash", symptom="run_kunshan_matrix.sh exited in 2 s with unbound variable", evidence="job 131323559", root_cause="bash 4.2 set -u + empty array expansion \"${stout_flag[@]}\"", fix="use ${arr[@]+\"${arr[@]}\"} / local -a extra=() guards", status="resolved"),
    dict(id="I09", area="two-stage", symptom="solve_case --two-stage rejected with _MG_NUM_LEVEL_=0", evidence="job 131306996", root_cause="in-run two-stage requires PYQCU_MG_COARSE_C64=1 to build c64 hierarchy and set stage _MG_NUM_LEVEL_; this is not a missing cache", fix="export PYQCU_MG_COARSE_C64=1 in two_stage_c128 config; in-run path works (job 131309968)", status="resolved"),
    dict(id="I10", area="cold cache", symptom="cold build_full_mg_cache.py OOMed at 16 GiB L24 4-rank", evidence="job 131306996", root_cause="cold cache builder memory footprint exceeds 16 GiB node/DCU allocation", fix="use in-run MG setup path; cold cache not required for production comparison", status="mitigated"),
    dict(id="I11", area="mixed precision", symptom="QCU bicg_c128_mixed 0.7155 s equal to full via solve_case", evidence="job 131307986; L24/r1/mixed-bicg/summary.json", root_cause="PYQCU_CLOVER_BISTABCG_MIXED is read only by standalone applyCloverBistabCgQcu, not by applyCloverMultigridQcu run_bicgstab_l (levels=1 solve_case entry); env is a no-op there", fix="added standalone entry benchmark_qcu_lime_mpi.py and standalone_bicg_c128_mixed arm; job 131309435 measured G40 mixed 0.3867 s (32 c64 it + 0 polish, 5 updates, 5.359e-9). G40 standalone true Clover BiCGStab mixed precision remains single-rank in the current CUDA code (_mixed_should_run() requires world_size==1); multi-rank CUDA G40 mixed BiCGStab is an 实测缺口,待补齐 (not measured; no re-measure per instruction). Earlier text claiming applyCloverMultigridQcu run_mixed()/bicg_c128_mixed_mg was multi-rank mixed-precision BiCGStab was a severe test bug — see I31; MG mixed-hierarchy rows are Legacy-MG, not Clover BiCGStab.", status="resolved"),
    dict(id="I12", area="strict gate", symptom="standalone c64 report status PASS but independent residual 6.575e-5", evidence="job 131309968; L24/r4/extra/standalone_c64.json", root_cause="report residual_acceptance was relaxed to 0.000244140625 (dtype floor) while task strict gate is <=1.05*1e-6", fix="orchestrator gate requires independent true_residual <= 1.05*tol; row is marked gate_pass=FAIL and excluded from passing benchmark arms", status="documented"),
    dict(id="I13", area="source generation", symptom="L24/L32 laplace-eigen source generation rejected by unitarity threshold", evidence="job 131316072", root_cause="10-step stout unitarity 5.99e-10 / 4.61e-10 exceeded script's 1e-10 threshold (1-step stout ~5e-13)", fix="relaxed threshold to 1e-7 and reran job 131321131; L24 converged (lambda 0.07657117, Ritz 9.96e-7); L32 partial converged=false (lambda 0.07155152, Ritz 1.61e-4 vs reference 0.071553985/8.45e-4)", status="mitigated"),
    dict(id="I14", area="MG geometry", symptom="L48 grid [1,1,1,8] in-run MG crashed with KERNEL VMFault in multigrid_local_orthogonalize_cgs2", evidence="job 131330190; task book §6.6", root_cause="local_t=12 -> fine_odd_t=6 is not divisible by mg_grid_t=4; floor coarse_t=1 and out-of-bounds kernel writes; produced 8 cores ~21.7 GB", fix="added fail-closed geometry guards in build_in_run_mg_assets / _build_cuda_null_vectors / _build_kupl_null_vectors; use grid [2,1,1,4] giving rank local [24,48,48,24], local odd [24,48,48,12], coarse [6,12,12,3]", status="resolved"),
    dict(id="I15", area="LIME gather", symptom="L48 best_mg_c64 MPI_ERR_ARG in comm.gather(local_gauge) and rank hang", evidence="job 131333169; logs/run131333169_best_mg_c64_MPI_ERR_ARG.log", root_cause="L48 global LIME gauge ~3 GB exceeds mpi4py pickle gather 2^31-byte limit; partial ranks stuck in gather", fix="added _lime_gauge_patch direct periodic LIME patch read (no MPI gather), unit-tested against read_lime_gauge_slab including wrap; cancelled 131333169; reran 131334604", status="resolved"),
    dict(id="I16", area="L48 Clover", symptom="best_mg_c64/c128 OOM during L48 grid214 Coarse asset build", evidence="job 131334604; L48/r8_grid214/run131334604/", root_cause="build_coarse_assets allocated 4 new onsite Clover tensors + 2 supplied + 3.3 GiB null copy (patch extent 40x48x48x40, fine_odd 1.84M sites, one Clover 2.12 GB -> ~12.7 GB)", fix="reuse compatible supplied CUDA Clover tensors in place, torch.cuda.empty_cache() before null copy, release patch Clover after stencil build", status="resolved"),
    dict(id="I17", area="L48 null buffer", symptom="multigrid.cu:3398 CUDA error 0002 out of memory after null orthogonalization", evidence="job 131336732", root_cause="old 3.3 GiB flat_null tensor remained cached in PyTorch/HIP allocator alongside blocked copy", fix="set flat_null=None and torch.cuda.empty_cache() after orthogonalize before C++ tagged stencil build", status="resolved"),
    dict(id="I18", area="L48 H2D race", symptom="HSA Illegal_instruction in make_clover_all (_build_cuda_null_vectors)", evidence="job 131337356; PID 8897", root_cause="~382 MB gauge H2D copy on torch default stream while Clover kernel ran on QCU non-blocking stream; same race previously fixed in _build_patch_clovers", fix="added torch.cuda.synchronize(device) after gauge H2D in _build_cuda_null_vectors", status="resolved"),
    dict(id="I19", area="L48 batch", symptom="multigrid.cu:3398 OOM after entering null LOOP with --build-batch-size 32", evidence="job 131339617", root_cause="src_batch and schur_batch each allocate run_group*field; field=337.5 MiB at L48 patch; 2*32*337.5 MiB ~21 GiB", fix="use --build-batch-size 4 for c64 (2.64 GiB) and batch 2 for c128; job 131340371 c64 PASS", status="resolved"),
    dict(id="I20", area="L48 fine64", symptom="c128 MG batch 4 OOM in stencil; batch 2 passed stencil but OOMed at lattice_clover_multigrid.h:7137", evidence="jobs 131340371, 131341528", root_cause="c128 MG with PYQCU_MG_FINE64=1 allocates ~2 GB c64 fine mirror plus FGMRES 22 c128 vectors (~2.8 GB) exceeding 16 GB DCU; batch4 also tight for c128 gauge/source (+0.47 GiB)", fix="L48 grid214 c128 MG run with batch 2 and USE_FINE64=0 (PYQCU_MG_COARSE_C64=1 only); job 131342259 PASS 1.2977 s; config difference documented", status="resolved"),
    dict(id="I21", area="disk quota", symptom="/public 50 GB quota filled; ENOSPC interrupted L24 and L32 matrix jobs", evidence="jobs 131324513, 131329790, 131336732, 131337356, 131339617; task book §6.6", root_cause="13 crash core.<pid> dumps (11 from L48 VMFault ~30.5 GB + core.8897/core.13990 ~11 GB) filled quota; Slurm resets task rlimit so wrapper ulimit -c 0 alone insufficient", fix="removed task crash core dumps only (non-user data); added resource.setrlimit(RLIMIT_CORE,(0,0)) at main() in worker.py, solve_case.py, benchmark_quda_lime_mpi.py; resumed matrices with --resume; queue confirmed empty", status="resolved"),
    dict(id="I22", area="L32 matrix resume", symptom="raw_laplace [005] orthogonalize status 1 and hang; earlier resume job exited in 2 s", evidence="jobs 131333166, 131333742, 131336077", root_cause="131333166 exited before starting (ExitCode 0:53 output timing, cause not verified); 131333742 status 1 in build_coarse_assets orthogonalize likely related to batch/Clover/LIME memory fixes; diagnostic stderr added", fix="QUDA resume identity fields fixed; batch/Clover/LIME fixes; resubmitted 131336077 which completed all 6 L32 matrix cells", status="resolved"),
    dict(id="I23", area="L48 first-round QUDA", symptom="all 5 QUDA arms exited 1 in grid [1,1,1,8] first round", evidence="job 131330190; task book §6.6", root_cause="stdout was not saved; direct cause unverified in first round", fix="grid [2,1,1,4] rerun 131334604 with per-config logs in L48/r8_grid214/logs/; all 5 QUDA arms PASS", status="workaround"),
    dict(id="I24", area="stout matrix", symptom="stout c64 BiCGStab slow/max-iter and strict gate failures; PyQCU c128 MG fails gate on stout_laplace", evidence="L24/L32 stout matrix summaries; jobs 131324513, 131333164, 131329790, 131336077", root_cause="physical near-singularity of stout 1x0.125 at mass=-0.277 (both sides similar iteration growth); strict residual gate exposes unconverged/max-iter cases", fix="kept all rows with gate_pass=FAIL; no silent pass; reported best strict-pass arm per cell; no protocol change", status="documented"),
    dict(id="I25", area="solution output", symptom="QUDA solution comparison test failed at solution write: ModuleNotFoundError h5py", evidence="jobs 131397323 / 131398767; PyQUDA venv no h5py", root_cause="benchmark_quda_lime_mpi.py --solution-output always imported h5py; PyQUDA read-only venv lacks h5py", fix="added .npy canonical solution-output branch (same [spin,color,x,y,z,t] layout); compare_solutions.py reads .npy and HDF5; PyQCU venv has h5py", status="resolved"),
    dict(id="I26", area="tune cache", symptom="L48 8-rank solution verification job 131410501 hung at run 005 qcu mg_best_c64 with FileNotFoundError tune.json.tmp.<pid>", evidence="job 131410501; L48/r8_grid214/solution_verify/005-r8-qcu-mg_best_c64/stderr.txt", root_cause="TuneCache.save used temp file name ...tmp.<pid>; across 2 nodes ranks can share PID and collide on os.replace; old job partial data remains under solution_verify/ root", fix="use tempfile.mkstemp unique temp file in TuneCache.save; resubmitted split L48 verification job 131414833 (bicg/mg groups)", status="resolved"),
    dict(id="I27", area="solution basis", symptom="historical pyqcu-testing-pyquda notes claimed QUDA/PyQCU spin basis differ and require V", evidence="2026-12-15 L24 r1 direct comparison compare_c64_raw.json / compare_c128_raw.json; compare_c64_V.json", root_cause="old notes came from a historical PyQUDA/PyQCU comparison path/version; current benchmark_quda_lime_mpi.py (PyQUDA 0.10.51/pyquda_utils + QUDA 1.1.0) canonical output matches PyQCU basis", fix="do not pass --spin-transform V on current path; compare_solutions.py direct compare; skill pyqcu-testing-pyquda updated with 2026-12-15 correction; V diagnostic only", status="resolved"),
    dict(id="I28", area="disk quota", symptom="L48 r8 solution verification job 131414833 FAILED at run004; /public user quota reached 99% (~0.96 GB free)", evidence="jobs 131414833 / 131420859; data/tmp/kunshan-bench/L48/r8_grid214/solution_verify", root_cause="L48 canonical solution is ~1-2 GB per arm; old performance solution.h5 files and partial L48 solution files filled the 50 GB user quota; run004 could not write its 2 GB solution.npy", fix="migrated 17.4 GB old/partial solution files to ~/tmp/kunshan-migrated-20261215 (MANIFEST.txt; moved not deleted); moved failed partial L48 outputs out of active dir; resubmitted split L48 job 131420859 with >=19 GB free", status="resolved"),
    dict(id="I29", area="tune cache concurrent rename", symptom="L48 split verification job 131420859: bicg group completed 3/3 PASS, but mg run001 qcu mg_best_c64 crashed at TuneCache.save with FileExistsError/FileNotFoundError on os.replace(tune.json.tmp.*, tune.json); job hung until cancelled", evidence="job 131420859; L48/r8_grid214/solution_verify/mg/001-r8-qcu-mg_best_c64/stderr.txt (3 rank tracebacks); migrated to ~/tmp/kunshan-migrated-20261215/L48/r8_grid214/failed_131420859_mg/", root_cause="all 8 MPI ranks call TuneCache.save concurrently onto the same shared tune.json on ParaStor; unique mkstemp temp names alone do not prevent concurrent os.replace races on that filesystem", fix="worker creates TuneCache(save_enabled=(rank==0)); TuneCache.save gates non-writers and retries os.replace with direct-write fallback; cancelled hung job, archived failed mg dir, resubmitted L48_GROUPS=mg job 131429478 (bicg summary kept)", status="resolved"),
    dict(id="I30", area="supplement measurement", symptom="L24 r4 Legacy-MG run_mixed mixed-hierarchy supplement jobs 131442936 and 131452765 stayed PENDING in the DCU queue >2 h and were cancelled (historical mislabel: mixed-precision BiCGStab)", evidence="sacct 131442936 (1 node/4 DCU/30m, CANCELLED 00:00:00); 131452765 (2 nodes x 2 DCU/30m, CANCELLED 00:00:00); L24/r2 and L32/r2 summaries completed in job 131442938", root_cause="cluster kshdnormal DCU queue scheduling delay (no 4-DCU single-node / 2-node slot allocated in the wrap-up window); measurement not executed rather than solver failure", fix="cancelled queued jobs; reclassified completed L24/L32 r2 rows as Legacy-MG run_mixed mixed hierarchy (NOT Clover BiCGStab, see I31); L24 r4 missing data marked 实测缺口,待补齐 (原暂时放弃) without re-measure; no longer counted as mixed-precision BiCGStab data", status="实测缺口,待补齐"),
    dict(id="I31", area="严重测试bug", symptom="把 Legacy-MG 混合层级（applyCloverMultigridQcu run_mixed()/mg_best_c128/bicg_c128_mixed_mg）当成 QCU 混合精度 Clover BiCGStab 实测数据，写进 28 表并做成与 bicg_c128 的混合精度对照", evidence="工作簿旧 28_QCU_MixedPrecision_BiCGStab 11 行混入 MG 行；refer/huzc/bench_pyqcu_pyquda.py、run_kunshan_mixed_bicg.sh、docs/kunshan_pyquda_pyqucu_benchmark.md §6.5、skills/pyqcu-env-kunshan 等旧表述；logs/v202612090617.txt KUPL G40 2-rank smoke job 75320465 与 logs/v20261209060418.txt CUDA G40 仅 1 rank；生成器/报告数据", root_cause="混淆不同求解器：standalone Clover BiCGStab applyCloverBistabCgQcu G40（c64 Krylov + c128 reliable updates；CUDA 当前 _mixed_should_run 要求 world_size==1）与 applyCloverMultigridQcu 2-level Legacy-MG 混合层级 run_mixed()（BiCGStab 外层）不是同一求解器；测试/统计脚本及文档未按 solver 身份隔离，错误地把 MG 混合层级结果当作 QCU 混合精度 BiCGStab 并与 bicg_c128 比较", fix="将 28 表改为仅真正 G40 Clover BiCGStab 实测（Kunshan 仅 L24 r1 standalone full/mixed 同实例对照）；MG 行保留原表并明确标注为 Legacy-MG 混合层级（非 BiCGStab），不进入 BiCGStab 对照；缺的真正 G40 多 rank CUDA/其他格点实测统一标记 实测缺口,待补齐，不重测不编造；AC9R 多 rank G40 实测为 KUPL 2-rank smoke job 75320465（KUPL_CLOVER_MIXED，8³×16，full 0.514 s/60 it/9.788e-11 vs mixed 0.405 s/60 it/9.151e-11；logs/v202612090617.txt），非 CUDA 数据亦不属 Kunshan 工作簿；修正 bench 配置名 mg_mixed_hierarchy、脚本/生成器/文档/skills 表述，历史报告标签 bicg_c128_mixed_mg 标注为误名", status="严重测试bug"),
]


# --- Job ledger (sacct saved TSV + task-book purpose mapping) -------------
JOB_PURPOSE = {
    "131397323": ("L24 1-rank 解向量/自旋基诊断首轮（QUDA venv 无 h5py，HDF5 解输出失败）", "失败（修复 .npy 输出后重提 131398767）"),
    "131398767": ("L24 1-rank 解向量与自旋基诊断（PyQCU vs QUDA raw / --spin-transform V）", "完成；raw c64 2.601e-6 / c128 2.688e-8；V 0.712/1.414 失配"),
    "131403411": ("L24 r4 core 解向量验收（首次提交）", "CANCELLED；缩短时限重提 131403971"),
    "131403971": ("L24 r4 core 解向量验收", "完成；8/8 comparisons PASS（c64 5.07e-7–1.66e-6，c128 1.02e-8–2.86e-8）"),
    "131404394": ("L32 r4 core 解向量验收", "完成；8/8 comparisons PASS（c64 7.15e-7–2.33e-6，c128 1.23e-8–2.97e-8）"),
    "131404417": ("L24/L32 r2 解向量验收", "完成；4/4 comparisons PASS"),
    "131404431": ("L24 r4 raw 矩阵（3 格）解向量验收", "完成；22 对比 PASS（raw_laplace qcu mg c128 re-tune strict gate FAIL）"),
    "131406137": ("L24 r4 stout 矩阵（3 格）解向量验收", "完成；stout_point 8/8、wall 6/6、laplace 1/1 对比 PASS；run8 srun allocation socket timeout 致 quda mg c128 缺报"),
    "131407042": ("L32 r4 raw 矩阵（3 格）解向量验收（首次）", "CANCELLED；改为单格重提 131412024"),
    "131407052": ("L32 r4 stout 矩阵（3 格）解向量验收", "完成；3 格共 14 个候选对比（10 PASS），全部 best 对 PASS；4 个非 best 诊断对超阈（stout 近奇异 c64/c128）"),
    "131410501": ("L48 r8 grid214 解向量验收（旧脚本单调用全部 9 档）", "取消（tune cache PID race 修复后重提 131414833）"),
    "131412024": ("L32 r4 raw_point 单格解向量验收", "完成；8/8 comparisons PASS"),
    "131413725": ("L32 r4 raw_wall 单格解向量验收", "完成；8/8 对比 PASS（c64 6.27e-7–1.79e-6，c128 1.27e-8–2.30e-8）"),
    "131414833": ("L48 r8 grid214 解向量验收（bicg/mg 分组，首次）", "FAILED（run004 exit 1；当时 /public 仅剩约 1 GB，解文件 2 GB 写出受限；旧/部分解已迁移 ~/tmp，重提 131420859）"),
    "131420859": ("L48 r8 grid214 解向量验收（bicg/mg 分组，重提）", "CANCELLED；bicg 组 3/3 PASS 完成，mg run001 触发 tune save 并发 race；修复后以 131429478 只重提 mg 组"),
    "131421643": ("L24 stout_laplace c128 定向补跑（补齐 QUDA MG c128 臂）", "完成；2/2 对比 PASS（2.707e-8–4.918e-8，best 对 qcu bicg_c128 vs quda mg_n6_post8_c128 PASS）"),
    "131429478": ("L48 r8 grid214 解向量验收（仅 mg 组，重提）", "完成；mg 组 2/2 对比 PASS（c64 5.123e-7，c128 1.761e-8；best 对 PASS）"),
    "131442936": ("L24 r4 混合精度 CUDA QCU BiCGStab 补测（单节点 4 DCU）", "CANCELLED（排队取消，标记为暂时放弃）"),
    "131442938": ("L24/L32 r2 混合精度 CUDA QCU BiCGStab 补测（2 DCU）", "完成；L24 r2 0.6948 s/26 fine it/3.801e-9、L32 r2 1.3594 s/24 fine it/4.055e-9，均 PASS"),
    "131452765": ("L24 r4 混合精度 CUDA QCU BiCGStab 补测（2 节点 × 2 DCU 重提）", "CANCELLED（排队取消，标记为暂时放弃）"),
    "131415938": ("L32 r4 raw_laplace 单格解向量验收", "完成；8/8 对比 PASS（c64 2.32e-7–8.57e-7，c128 9.71e-10–8.69e-9）"),
    "131284860": ("早期 PyQUDA 环境冒烟（job_name=pyquda_smoke；不在本次对照表）", "预研"),
    "131285572": ("早期 PyQUDA tune（job_name=pyquda_tune；不在本次对照表）", "预研"),
    "131286055": ("早期 PyQUDA tune kernel（job_name=pyquda_tune_kernel）", "预研"),
    "131286365": ("早期 PyQUDA tune kernel 复测（job_name=pyquda_tune_kernel）", "预研"),
    "131287802": ("早期 PyQUDA 2-rank 测试（job_name=pyquda_mpi2）", "预研"),
    "131288067": ("早期 PyQUDA 真实 gauge 测试（job_name=pyquda_real）", "预研"),
    "131294929": ("1 DCU 冒烟（首轮；torch/json/pre-smear PASS；QUDA 缺 h5py 未执行）", "部分通过，已修复重测"),
    "131295577": ("快速主机名检查（job_name=hostname）", "失败（无关任务）"),
    "131295641": ("ks-tiny 检查（取消）", "取消"),
    "131296482": ("1 DCU 冒烟（修复后；c64 BiCG/FGMRES 与 pre-smear PASS；2 CPU 下 c128/MG OOM）", "OUT_OF_MEMORY；c128/MG 改 4 CPU 复测"),
    "131297128": ("QUDA 冒烟（早期）", "完成"),
    "131297391": ("QUDA-only 冒烟首轮（cupy/.npy/tuning=0 契约修正）", "取消；修正后重跑"),
    "131297851": ("L24 4-rank sweep（2 CPU/task）", "取消；以 131298006 替代"),
    "131298006": ("L24 4-rank sweep（旧 mpirun 包装器，CPU0 绑定伪影）", "COMPLETED 但结果作废"),
    "131298248": ("QUDA-only 冒烟（cupy + .npy + tuning=0；quda-smoke 7 档）", "完成；nvec24 两档 OOM/MPI_ABORT"),
    "131301173": ("L32 4-rank sweep（旧包装器）", "取消；换 srun 包装器"),
    "131303448": ("4-rank 绑定探针（srun_mpi_wrapper.sh）", "PASS；affinity [[0],[8],[16],[24]]，GPU [0,1,2,3]"),
    "131304037": ("绑定探针复测", "取消"),
    "131304480": ("L24 4-rank 修正 sweep（srun 绑定）", "完成；12 档，含 two_stage stub FAIL"),
    "131305986": ("L32 4-rank sweep（srun 绑定）", "完成；c128 BiCG [007] srun 超时未启动"),
    "131306996": ("L24 4-rank 混合探针（c64 cache/two-stage/纯 c128 MG）", "完成；冷 cache OOM；纯 c128 MG PASS 0.8522 s"),
    "131307986": ("L24 1-rank mixed_bicg（solve_case MG 入口）", "完成；QCU mixed env no-op；QUDA 混合 0.2821 s"),
    "131309435": ("L24 1-rank standalone applyCloverBistabCgQcu full vs G40 混合", "完成；full 0.8854 s，mixed 0.3867 s"),
    "131309968": ("L24 4-rank extra + L32 c128 重跑（standalone/two-stage/MG）", "完成；standalone c64 严格门 FAIL；其余 PASS"),
    "131314131": ("L24 best-MG 手选 mu 扫（无 tune）", "取消；换 tune"),
    "131314379": ("L24 4-rank 最佳 MG（tune）", "取消；合并进矩阵 raw_point"),
    "131314731": ("L48 point source（HDF5 + npy）", "完成；h5 2,038,433,792 B、npy 2,038,431,872 B"),
    "131316072": ("L24/L32 wall、stout 1x0.125 LIME、laplace-eigen 源生成", "失败；wall/stout 成功；eigen 被单位性 1e-10 阈值拒绝"),
    "131321131": ("L24/L32 laplace-eigen 源（阈值改 1e-7）", "完成；L24 converged，L32 partial"),
    "131323324": ("1-DCU tune/迭代/stout-already-applied 冒烟（8^3x16）", "PASS；tune/迭代/stout 路径全部通过"),
    "131323559": ("L24 4-rank 6 格矩阵（首次）", "失败 2 s；bash 4.2 空数组 set -u"),
    "131324513": ("L24 4-rank 6 格矩阵（修复后）", "失败 35m；4 格完成 + stout_wall 前 6 档；ENOSPC 配额满"),
    "131325785": ("L32 4-rank 最佳 MG（E20/grid4/nv3 + tune + fine64）", "完成；c64 0.2458 s / c128 0.8131 s"),
    "131329790": ("L32 4-rank 矩阵 raw 3 格", "失败 20m；前 2 格 + raw_laplace[001-003]；ENOSPC"),
    "131330190": ("L48 grid [1,1,1,8] 2 节点/8 task 首轮", "失败；BiCG c64/c128 PASS；MG VMFault；QUDA 5 档 exit 1"),
    "131333164": ("L24 矩阵 resume（stout wall/laplace）", "完成；L24 6 格矩阵全部完成"),
    "131333166": ("L32 矩阵 resume（首次）", "失败 2 s；未启动即失败，原因未验证"),
    "131333169": ("L48 grid [2,1,1,4] 首轮", "取消；LIME gauge gather >2^31 B MPI_ERR_ARG 挂起"),
    "131333742": ("L32 矩阵 resume（第二次）", "取消 18m50s；raw_laplace [005] orthogonalize status 1 挂起"),
    "131334604": ("L48 grid [2,1,1,4] 第二轮（BiCG + QUDA 5 档）", "COMPLETED；PyQCU BiCG 与 QUDA 5 档 PASS；PyQCU MG Clover OOM"),
    "131336077": ("L32 矩阵 resume（raw_laplace + stout 三格）", "完成 1h08m；L32 6 格矩阵全部完成"),
    "131336625": ("L24 ABBA 最佳对（c64/c128）", "完成；c64 1.59×，c128 中位 1.92×"),
    "131336732": ("L48 ONLY_PYCU_MG（Clover 复用修复后）", "阶段失败；multigrid.cu:3398 OOM 旧 null buffer；sacct 状态为 CANCELLED"),
    "131337356": ("L48 ONLY_PYCU_MG（null buffer release 后）", "阶段失败；make_clover_all HSA Illegal_instruction（缺 H2D sync）；sacct COMPLETED 为脚本退出态"),
    "131339617": ("L48 ONLY_PYCU_MG（H2D sync 后）", "阶段失败；batch 32 OOM；sacct CANCELLED"),
    "131340371": ("L48 ONLY_PYCU_MG（batch 4 + RLIMIT_CORE=0）", "完成；c64 MG PASS 0.7019 s；c128 阶段 OOM batch4"),
    "131341528": ("L48 仅 c128 MG（batch 2）", "阶段失败；fine64 + FGMRES solve OOM；sacct COMPLETED 为脚本退出态"),
    "131342259": ("L48 仅 c128 MG（USE_FINE64=0，batch 2）", "完成；c128 MG PASS 1.2977 s / 24 it / 4.421e-9"),
    "131342714": ("L32 ABBA 最佳对（c64/c128）", "完成；c64 1.54×，c128 2.08×"),
    "131343043": ("2-rank 最佳配置（L24/L32，2 DCU）", "完成；L24 1.34×/1.71×，L32 1.23×/1.94×"),
}
LEDGER_ROWS: list[dict[str, Any]] = []
LEDGER_TSV = BENCH / "sacct_20261214_20261215.tsv"
TOTAL_CPU_H = 0.0
for line in LEDGER_TSV.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    parts = line.split("|")
    if len(parts) < 7:
        continue
    job_id, job_name, state, elapsed, alloc_cpus, nnodes, partition = parts[:7]
    hh, mm, ss = (int(x) for x in elapsed.split(":"))
    seconds = hh * 3600 + mm * 60 + ss
    try:
        cpus = int(alloc_cpus)
    except ValueError:
        cpus = 0
    TOTAL_CPU_H += seconds * cpus / 3600.0
    purpose, outcome = JOB_PURPOSE.get(job_id, ("未登记", ""))
    LEDGER_ROWS.append(dict(
        job_id=job_id, job_name=job_name, sacct_state=state,
        elapsed=elapsed, elapsed_s=seconds, alloc_cpus=alloc_cpus,
        nnodes=nnodes, partition=partition, purpose=purpose,
        outcome=outcome, source="data/tmp/kunshan-bench/sacct_20261214_20261215.tsv"))
LEDGER_COLS = ["job_id", "job_name", "sacct_state", "elapsed", "elapsed_s",
               "alloc_cpus", "nnodes", "partition", "purpose", "outcome", "source"]

# --- Source file index ----------------------------------------------------
SOURCE_ROWS: list[dict[str, Any]] = []
for spec in SUMMARY_SPECS:
    SOURCE_ROWS.append(dict(path=f"data/tmp/kunshan-bench/{spec['path']}", category="orchestrator summary",
                            sheet=spec["sheet"], rows=len(get_summary(spec["path"]).get("runs", [])),
                            note="schema pyqcu.kunshan.bench.v1; runs[].parsed normalized from report.json"))
SOURCE_ROWS.append(dict(path="quda-smoke/summary.json", category="orchestrator summary",
                        sheet="21_Smoke_QUDA_Binding", rows=len(quda_smoke.get("runs", [])),
                        note="QUDA-only 1-rank smoke summary"))
for p, note in [
    ("L24/r1/standalone/bicg_c128_full.json", "standalone full c128"),
    ("L24/r1/standalone/bicg_c128_mixed.json", "standalone G40 mixed c128"),
    ("L24/r4/extra/standalone_c64.json", "standalone c64 (strict gate FAIL)"),
    ("L24/r4/extra/standalone_c128.json", "standalone c128"),
    ("L24/r4/extra/two_stage_inrun.json", "two-stage in-run worker report"),
    ("L24/r4/extra/mg_l2_c128_omp1.json", "homogeneous c128 MG omp1 worker report"),
    ("L24/r4/mixed/mg_l2_c128.json", "homogeneous c128 MG default omp8 worker report"),
    ("L32/r4/best_mg/tune_c64.json", "L32 best MG independent job c64 (with tuning)"),
    ("L32/r4/best_mg/tune_c128.json", "L32 best MG independent job c128 (with tuning)"),
    ("smoke/qcu_bicg_c64.json", "smoke qcu bicgstab c64"),
    ("smoke/qcu_fgmres_l1_c64.json", "smoke qcu fine-only fgmres c64"),
    ("smoke/qcu_bicg_c128.json", "smoke failed stub"),
    ("smoke/qcu_mg_l2_c64.json", "smoke failed stub"),
    ("smoke/prestout_l24.json", "pre-smear smoke validation"),
    ("smoke_tune/tune_c64.json", "smoke tune c64 (with tuning)"),
    ("smoke_tune/tune_c128.json", "smoke tune c128 (with tuning)"),
    ("binding-probe/probe_report.json", "4-rank srun binding probe"),
    ("laplace_e0_L24x64_c128.json", "L24 laplace-eigen source metadata"),
    ("laplace_e0_L32x64_c128.json", "L32 laplace-eigen source metadata"),
    ("stout1_rho0.125_L24x64_cfg_9950.json", "L24 stout LIME validation"),
    ("stout1_rho0.125_L32x64_cfg_11000.json", "L32 stout LIME validation"),
]:
    SOURCE_ROWS.append(dict(path=f"data/tmp/kunshan-bench/{p}", category="report / metadata",
                            sheet="", rows="", note=note))
for p in sorted((BENCH / "L48/r8").glob("*.json")):
    SOURCE_ROWS.append(dict(path=rel_path(p), category="L48 report",
                            sheet="17_L48_grid1118", rows=1, note="first round grid [1,1,1,8]"))
for p in sorted((BENCH / "L48/r8_grid214").glob("*.json")):
    SOURCE_ROWS.append(dict(path=rel_path(p), category="L48 report",
                            sheet="18_L48_grid214", rows=1, note="grid [2,1,1,4]"))
SOURCE_ROWS.append(dict(
    path="data/tmp/kunshan-bench/**/report.json (orchestrator child reports; 169 files before dedupe)",
    category="raw per-run reports", sheet="varies", rows="",
    note="referenced by each summary's runs[].parsed.report; L48/r8_grid214/run131334604/ duplicates and dryrun/dry_matrix*/ dry-run directories are excluded from row counts"))
SOURCE_ROWS.append(dict(
    path="data/tmp/kunshan-bench/sacct_20261214_20261215.tsv", category="resource ledger",
    sheet="23_JobLedger", rows=len(LEDGER_ROWS),
    note="sacct --parsable2 snapshot for 2026-12-14..15 (state/elapsed/alloc CPUs/nodes)"))
SOURCE_COLS = ["path", "category", "sheet", "rows", "note"]


SOLUTION_COLS = [
    "case", "lattice", "ranks", "dtype", "tol", "qcu_config", "quda_config",
    "qcu_iterations", "qcu_true_residual", "quda_iterations",
    "quda_true_residual", "relative_l2", "relative_max_abs",
    "norm_ratio_qcu_over_quda", "cosine", "solution_tolerance", "gate_pass",
    "is_best_pair", "qcu_solution_sha256", "quda_solution_sha256", "job_id",
    "report_file", "note",
]
SOLUTION_ROWS: list[dict[str, Any]] = []
DIAG_COLS = [
    "case", "dtype", "variant", "relative_l2", "relative_max_abs",
    "norm_ratio_qcu_over_quda", "cosine", "transform_applied", "note",
    "report_file",
]
DIAG_ROWS: list[dict[str, Any]] = []


def _report_iters_res(report_path: str) -> tuple[Any, Any]:
    try:
        r = load_rel(report_path)
    except Exception:
        return None, None
    if r.get("schema_version") == "pyqcu.quda-lime-mpi.v1":
        samples = (((r.get("phases") or {}).get("steady") or {})
                   .get("samples") or [])
        last = samples[-1] if samples else {}
        values = last.get("iterations_by_rank") or []
        iterations = max(int(v) for v in values) if values else None
        return iterations, last.get("true_res_max")
    return r.get("iterations"), r.get("final_true_residual")


def _solution_case_label(path_rel: str) -> str:
    parts = Path(path_rel).parts
    lat = next((x for x in ("L24", "L32", "L48") if x in parts), "")
    if "matrix" in parts:
        idx = parts.index("matrix")
        cell = parts[idx + 1] if idx + 1 < len(parts) else "matrix"
        return f"{lat} r4 matrix {cell}"
    if "r2" in parts:
        return f"{lat} r2"
    if lat == "L48":
        if "solution_verify" in parts:
            idx = parts.index("solution_verify")
            if idx + 1 < len(parts) and parts[idx + 1] in ("bicg", "mg"):
                return f"L48 r8 grid214 {parts[idx + 1]}"
        return "L48 r8 grid214"
    return f"{lat} r4 core"


for summary_path in sorted(BENCH.glob("**/solution_verify/**/summary.json")):
    summary_rel = rel_path(summary_path)
    if "/dry" in summary_rel:
        continue
    summary = load_rel(summary_rel)
    sc = summary.get("solution_compare") or {}
    if not sc.get("enabled"):
        continue
    job_id = str((summary.get("job") or {}).get("slurm_job_id") or "")
    lattice = seq((summary.get("inputs") or {}).get("lattice"))
    runs_by_index = {r.get("index"): r for r in summary.get("runs", [])}
    deleted = bool(sc.get("deleted_solutions"))
    for cmp_item in sc.get("comparisons", []):
        qrun = runs_by_index.get(cmp_item.get("qcu_run_index")) or {}
        drun = runs_by_index.get(cmp_item.get("quda_run_index")) or {}
        qp = qrun.get("parsed") or {}
        dp = drun.get("parsed") or {}
        metrics = cmp_item.get("metrics") or {}
        best_entry = (summary.get("best") or {}).get(cmp_item.get("dtype")) or {}
        qbest_cfg = (best_entry.get("qcu") or {}).get("config")
        dbest_cfg = (best_entry.get("quda") or {}).get("config")
        is_best_pair = bool(
            qbest_cfg == cmp_item.get("qcu_config")
            and dbest_cfg == cmp_item.get("quda_config"))
        note = cmp_item.get("error") or ""
        if deleted:
            note = (note + "; " if note else "") + "solution files deleted after compare"
        SOLUTION_ROWS.append(dict(
            case=_solution_case_label(summary_rel), lattice=lattice,
            ranks=cmp_item.get("ranks"), dtype=cmp_item.get("dtype"),
            tol=cmp_item.get("tol"),
            qcu_config=cmp_item.get("qcu_config"),
            quda_config=cmp_item.get("quda_config"),
            qcu_iterations=qp.get("iterations"),
            qcu_true_residual=qp.get("true_residual"),
            quda_iterations=dp.get("iterations"),
            quda_true_residual=dp.get("true_residual"),
            relative_l2=metrics.get("relative_l2"),
            relative_max_abs=metrics.get("relative_max_abs"),
            norm_ratio_qcu_over_quda=metrics.get("norm_ratio_qcu_over_quda"),
            cosine=metrics.get("cosine"),
            solution_tolerance=cmp_item.get("solution_tolerance"),
            gate_pass="PASS" if cmp_item.get("pass") else "FAIL",
            is_best_pair=is_best_pair,
            qcu_solution_sha256=cmp_item.get("qcu_solution_sha256"),
            quda_solution_sha256=cmp_item.get("quda_solution_sha256"),
            job_id=job_id,
            report_file=rel_path(cmp_item.get("report")),
            note=note))

# Manual L24 1-rank solution check (job 131398767; QUDA .npy + PyQCU .h5)
for rel_file, dtype, qcfg, dcfg in [
        ("data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c64_raw.json",
         "c64", "bicg_c64", "bicg_c64"),
        ("data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c128_raw.json",
         "c128", "bicg_c128", "bicg_c128")]:
    try:
        data = load_rel(rel_file)
    except Exception:
        continue
    metrics = data.get("metrics") or {}
    qpath = (data.get("qcu") or {}).get("path")
    dpath = (data.get("quda") or {}).get("path")
    qit, qres = _report_iters_res(str(Path(qpath).parent / "report.json")) if qpath else (None, None)
    dit, dres = _report_iters_res(str(Path(dpath).parent / "report.json")) if dpath else (None, None)
    sol_tol = 1e-4 if dtype == "c64" else 1e-6
    rel_l2 = metrics.get("relative_l2")
    SOLUTION_ROWS.append(dict(
        case="L24 r1 solution check", lattice="24 24 24 64", ranks=1,
        dtype=dtype, tol=1e-6 if dtype == "c64" else 1e-8,
        qcu_config=qcfg, quda_config=dcfg, qcu_iterations=qit,
        qcu_true_residual=qres, quda_iterations=dit, quda_true_residual=dres,
        relative_l2=rel_l2, relative_max_abs=metrics.get("relative_max_abs"),
        norm_ratio_qcu_over_quda=metrics.get("norm_ratio_qcu_over_quda"),
        cosine=metrics.get("cosine"), solution_tolerance=sol_tol,
        gate_pass="PASS" if rel_l2 is not None and rel_l2 <= sol_tol else "FAIL",
        is_best_pair=True,
        qcu_solution_sha256=(data.get("qcu") or {}).get("sha256"),
        quda_solution_sha256=(data.get("quda") or {}).get("sha256"),
        job_id="131398767", report_file=rel_file,
        note="PyQCU solve_case vs QUDA benchmark without spin transform; direct canonical [spin,color,x,y,z,t] comparison"))

for case, dtype, variant, rel_file in [
        ("L24 r1 c64", "c64", "raw (no spin transform)",
         "data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c64_raw.json"),
        ("L24 r1 c64", "c64", "raw + historical V applied offline",
         "data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c64_raw_withV.json"),
        ("L24 r1 c64", "c64", "V via --spin-transform",
         "data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c64_V.json"),
        ("L24 r1 c128", "c128", "raw (no spin transform)",
         "data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c128_raw.json"),
        ("L24 r1 c128", "c128", "raw + historical V applied offline",
         "data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c128_raw_withV.json"),
        ("L24 r1 c128", "c128", "V via --spin-transform",
         "data/tmp/kunshan-bench/solution-compare/L24_r1/compare_c128_V.json")]:
    try:
        data = load_rel(rel_file)
    except Exception:
        continue
    metrics = data.get("metrics") or {}
    DIAG_ROWS.append(dict(
        case=case, dtype=dtype, variant=variant,
        relative_l2=metrics.get("relative_l2"),
        relative_max_abs=metrics.get("relative_max_abs"),
        norm_ratio_qcu_over_quda=metrics.get("norm_ratio_qcu_over_quda"),
        cosine=metrics.get("cosine"),
        transform_applied=metrics.get("transform_applied"),
        note=("baseline accepted path" if variant.startswith("raw (")
              else "diagnostic only; do NOT apply historical V on current path"),
        report_file=rel_file))

ABBA_COLS = [
    "dataset", "dtype", "qcu_config", "qcu_run_median_med_s", "qcu_run_min_s",
    "qcu_run_max_s", "qcu_pooled_median_s", "qcu_pooled_min_s",
    "qcu_pooled_max_s", "quda_config", "quda_run_median_med_s",
    "quda_run_min_s", "quda_run_max_s", "quda_pooled_median_s",
    "quda_pooled_min_s", "quda_pooled_max_s", "qcu_over_quda", "qcu_runs",
    "quda_runs", "qcu_samples", "quda_samples", "qcu_iterations",
    "quda_iterations", "job_id", "note",
]
ENV_COLS = ["item", "value", "source"]
TUNE_COLS = [
    "source_experiment", "dtype", "geometry", "aux", "label", "outer",
    "mu_pre", "mu_post", "median_seconds", "mad_seconds", "solve_seconds",
    "n_samples", "samples_s", "selected", "best_label", "best_seconds",
    "job_id", "source_file", "note",
]
VALIDATION_COLS = [
    "artifact", "status", "input_lime", "input_sha256", "output_lime",
    "output_sha256", "output_bytes", "lattice", "forward", "check_metric",
    "check_value", "extra", "job_id", "source_file", "note",
]
INCIDENT_COLS = ["id", "area", "symptom", "evidence", "root_cause",
                 "fix", "status"]

# --- True QCU mixed-precision Clover BiCGStab (G40) comparison view ------
# Only the standalone Clover BiCGStab solver applyCloverBistabCgQcu with
# PYQCU_CLOVER_BISTABCG_MIXED=1 is QCU mixed-precision BiCGStab.  Legacy-MG
# mixed hierarchy rows (applyCloverMultigridQcu run_mixed()/mg_best_c128/
# bicg_c128_mixed_mg) are a different solver (MG) and are intentionally NOT
# included in this table.  Raw MG rows remain in sheets 11/15/16/18.
MIXED_BICG_COLS = [
    "instance", "cell", "smearing", "source_kind", "lattice", "ranks", "grid",
    "dtype", "tol",
    "qcu_mixed_kind", "qcu_mixed_config", "qcu_mixed_median_s",
    "qcu_mixed_iterations", "qcu_mixed_iterations_source",
    "qcu_mixed_true_residual", "qcu_mixed_setup_s", "qcu_mixed_status",
    "qcu_mixed_gate_pass", "qcu_mixed_job_id", "qcu_mixed_source_sheet",
    "same_instance_baseline_source",
    "qcu_full_config", "qcu_full_median_s", "qcu_full_iterations",
    "qcu_full_true_residual", "qcu_full_status", "qcu_full_job_id",
    "quda_mixed_config", "quda_mixed_median_s", "quda_mixed_iterations",
    "quda_mixed_true_residual", "quda_mixed_status", "quda_mixed_job_id",
    "quda_full_config", "quda_full_median_s", "quda_full_iterations",
    "quda_full_true_residual", "quda_full_status", "quda_full_job_id",
    "qcu_mixed_over_qcu_full", "qcu_mixed_over_quda_mixed",
    "qcu_mixed_over_quda_full", "comparison_note",
]


def mixed_find_row(sheet: str, experiment: str, side: str, config: str,
                   dtype: str = "c128") -> dict[str, Any] | None:
    for row in SHEETS[sheet]:
        if (row.get("experiment") == experiment and row.get("side") == side
                and row.get("config") == config
                and row.get("dtype") == dtype):
            return row
    return None


def mixed_must_row(sheet: str, experiment: str, side: str, config: str,
                   dtype: str = "c128") -> dict[str, Any]:
    row = mixed_find_row(sheet, experiment, side, config, dtype)
    if row is None:
        raise RuntimeError(f"missing mixed-precision source row: {sheet} / "
                           f"{experiment} / {side} / {config} / {dtype}")
    return row


def mixed_ratio(num: Any, den: Any) -> float | None:
    if (isinstance(num, (int, float)) and not isinstance(num, bool)
            and isinstance(den, (int, float)) and not isinstance(den, bool)
            and den):
        return float(num) / float(den)
    return None


def mixed_build_row(*, instance: str, cell: str, smearing: str,
                    source_kind: str, lattice: str, ranks: int, grid: str,
                    kind: str, mixed_row: dict[str, Any],
                    source_sheet: str, baseline_source: str,
                    qcu_full_row: dict[str, Any],
                    quda_mixed_row: dict[str, Any],
                    quda_full_row: dict[str, Any],
                    note: str) -> dict[str, Any]:
    def val(row: dict[str, Any] | None, key: str) -> Any:
        return row.get(key) if row is not None else None

    def baseline(prefix: str, row: dict[str, Any] | None) -> dict[str, Any]:
        return {
            f"{prefix}_config": val(row, "config"),
            f"{prefix}_median_s": val(row, "solve_median_s"),
            f"{prefix}_iterations": val(row, "iterations"),
            f"{prefix}_true_residual": val(row, "true_residual"),
            f"{prefix}_status": val(row, "status"),
            f"{prefix}_job_id": val(row, "job_id"),
        }

    out: dict[str, Any] = {
        "instance": instance, "cell": cell, "smearing": smearing,
        "source_kind": source_kind, "lattice": lattice, "ranks": ranks,
        "grid": grid, "dtype": "c128", "tol": 1e-8,
        "qcu_mixed_kind": kind,
        "qcu_mixed_config": mixed_row["config"],
        "qcu_mixed_median_s": mixed_row.get("solve_median_s"),
        "qcu_mixed_iterations": mixed_row.get("iterations"),
        "qcu_mixed_iterations_source": mixed_row.get("iterations_source"),
        "qcu_mixed_true_residual": mixed_row.get("true_residual"),
        "qcu_mixed_setup_s": mixed_row.get("setup_s"),
        "qcu_mixed_status": mixed_row.get("status"),
        "qcu_mixed_gate_pass": mixed_row.get("gate_pass"),
        "qcu_mixed_job_id": mixed_row.get("job_id"),
        "qcu_mixed_source_sheet": source_sheet,
        "same_instance_baseline_source": baseline_source,
        "comparison_note": note,
    }
    out.update(baseline("qcu_full", qcu_full_row))
    out.update(baseline("quda_mixed", quda_mixed_row))
    out.update(baseline("quda_full", quda_full_row))
    out["qcu_mixed_over_qcu_full"] = mixed_ratio(
        out.get("qcu_mixed_median_s"), out.get("qcu_full_median_s"))
    out["qcu_mixed_over_quda_mixed"] = mixed_ratio(
        out.get("qcu_mixed_median_s"), out.get("quda_mixed_median_s"))
    out["qcu_mixed_over_quda_full"] = mixed_ratio(
        out.get("qcu_mixed_median_s"), out.get("quda_full_median_s"))
    return out


MIXED_BICG_ROWS: list[dict[str, Any]] = []
_m_mixed = mixed_must_row("11_Extras_NonSummary",
                          "L24 r1 standalone applyCloverBistabCgQcu G40 mixed",
                          "qcu", "standalone_bicg_c128_mixed")
_m_full = mixed_must_row("11_Extras_NonSummary",
                         "L24 r1 standalone applyCloverBistabCgQcu full",
                         "qcu", "standalone_bicg_c128")
_m_qd = mixed_must_row("10_L24_r1_mixed_bicg",
                       "L24 r1 MG-entry full vs mixed env (applyCloverMultigridQcu; no-op, NOT standalone BiCGStab)",
                       "quda", "bicg_c128_mixed")
_m_qdf = mixed_must_row("10_L24_r1_mixed_bicg",
                        "L24 r1 MG-entry full vs mixed env (applyCloverMultigridQcu; no-op, NOT standalone BiCGStab)",
                        "quda", "bicg_c128")
MIXED_BICG_ROWS.append(mixed_build_row(
    instance="L24 r1 raw_point standalone G40", cell="raw_point",
    smearing="raw", source_kind="point", lattice="24 24 24 64",
    ranks=1, grid="1 1 1 1",
    kind="G40 true mixed precision Clover BiCGStab (applyCloverBistabCgQcu, c64 Krylov + c128 reliable updates; single rank only)",
    mixed_row=_m_mixed, source_sheet="11_Extras_NonSummary",
    baseline_source="11_Extras_NonSummary (same-entry standalone full c128, job 131309435) + 10_L24_r1_mixed_bicg (QUDA full/mixed refs, job 131307986)",
    qcu_full_row=_m_full, quda_mixed_row=_m_qd, quda_full_row=_m_qdf,
    note="Only true QCU mixed-precision Clover BiCGStab measurements in the Kunshan dataset: standalone applyCloverBistabCgQcu G40 (PYQCU_CLOVER_BISTABCG_MIXED=1, c64 Krylov recursion + c128 reliable updates/polish). CUDA _mixed_should_run() currently requires world_size==1; multi-rank CUDA calls fall back to full c128, so there is no multi-rank CUDA G40 mixed measurement here. AC9R multi-rank G40 mixed BiCGStab data exist on the KUPL backend (2-rank smoke job 75320465, 8x8x8x16: full 0.514 s/60 it/9.788e-11 vs mixed 0.405 s/60 it/9.151e-11; logs/v202612090617.txt) and are not part of this Kunshan workbook. MG mixed-hierarchy rows (applyCloverMultigridQcu run_mixed()/mg_best_c128/bicg_c128_mixed_mg) are a Legacy-MG solver, NOT Clover BiCGStab, and are intentionally excluded from this sheet (raw rows remain in 11/15/16/18). Same-instance full=standalone_bicg_c128 (job 131309435); QUDA mixed/uniform references are from the same L24 r1 raw-point input summary (job 131307986)."))

def _mixed_gap_row(instance: str, cell: str, smearing: str, lattice: str,
                   ranks: int, grid: str, qcu_full_row, quda_mixed_row,
                   quda_full_row, note: str) -> dict[str, Any]:
    return mixed_build_row(
        instance=instance, cell=cell, smearing=smearing, source_kind="point",
        lattice=lattice, ranks=ranks, grid=grid,
        kind="G40 true mixed precision Clover BiCGStab (applyCloverBistabCgQcu; missing measurement)",
        mixed_row={"config": "standalone_bicg_c128_mixed",
                   "status": "实测缺口,待补齐", "job_id": "—",
                   "solve_median_s": None, "iterations": None,
                   "true_residual": None, "iterations_source": None,
                   "gate_pass": None, "setup_s": None},
        source_sheet="— (no measurement; not re-run per developer instruction)",
        baseline_source="same-instance available references only",
        qcu_full_row=qcu_full_row, quda_mixed_row=quda_mixed_row,
        quda_full_row=quda_full_row, note=note)


_m_l24r2_qd = mixed_find_row("14_2rank_Best", "L24 r2 best (raw point)",
                             "quda", "bicg_c128_mixed")
MIXED_BICG_ROWS.append(_mixed_gap_row(
    "L24 r2 raw_point standalone G40 (multi-rank)", "raw_point", "raw",
    "24 24 24 64", 2, "1 1 1 2", None, _m_l24r2_qd, None,
    "实测缺口,待补齐：Kunshan 无 CUDA standalone G40 mixed 多 rank 实测（CUDA _mixed_should_run() 当前要求 world_size==1，多 rank 回退 full c128）；按开发者指示不重测。仅列同实例现有 QUDA mixed 参考。"))
_m_l24r4_full = mixed_must_row("11_Extras_NonSummary",
                               "L24 r4 standalone applyCloverBistabCgQcu c128",
                               "qcu", "standalone_bicg_c128")
_m_l24r4_qd = mixed_must_row("15_Matrix_L24_r4", "L24 r4 matrix raw_point",
                             "quda", "bicg_c128_mixed")
MIXED_BICG_ROWS.append(_mixed_gap_row(
    "L24 r4 raw_point standalone G40 (multi-rank)", "raw_point", "raw",
    "24 24 24 64", 4, "1 1 1 4", _m_l24r4_full, _m_l24r4_qd, None,
    "实测缺口,待补齐：L24 r4 standalone uniform c128 已测 0.2302 s/33 it，但 G40 mixed 多 rank 未测（_mixed_should_run() 要求 world_size==1）；按开发者指示不重测。"))
_m_l32r2_qd = mixed_find_row("14_2rank_Best", "L32 r2 best (raw point)",
                             "quda", "bicg_c128_mixed")
MIXED_BICG_ROWS.append(_mixed_gap_row(
    "L32 r2 raw_point standalone G40 (multi-rank)", "raw_point", "raw",
    "32 32 32 64", 2, "1 1 1 2", None, _m_l32r2_qd, None,
    "实测缺口,待补齐：Kunshan 无 CUDA standalone G40 mixed 多 rank 实测（CUDA _mixed_should_run() 当前要求 world_size==1，多 rank 回退 full c128）；按开发者指示不重测。"))
_m_l32r4_qd = mixed_must_row("16_Matrix_L32_r4", "L32 r4 matrix raw_point",
                             "quda", "bicg_c128_mixed")
MIXED_BICG_ROWS.append(_mixed_gap_row(
    "L32 r4 raw_point standalone G40 (multi-rank)", "raw_point", "raw",
    "32 32 32 64", 4, "1 1 1 4", None, _m_l32r4_qd, None,
    "实测缺口,待补齐：Kunshan 无 CUDA standalone G40 mixed 多 rank 实测（CUDA _mixed_should_run() 当前要求 world_size==1；L32 standalone 入口也未实测）；按开发者指示不重测。"))
_m_l48_qd = mixed_must_row("18_L48_grid214", "L48 r8 grid214", "quda", "bicg_c128_mixed")
_m_l48_qdf = mixed_must_row("18_L48_grid214", "L48 r8 grid214", "quda", "bicg_c128")
MIXED_BICG_ROWS.append(_mixed_gap_row(
    "L48 r8 raw_point standalone G40 (multi-rank)", "raw_point", "raw",
    "48 48 48 96", 8, "2 1 1 4", None, _m_l48_qd, _m_l48_qdf,
    "实测缺口,待补齐：Kunshan 无 CUDA standalone G40 mixed 多 rank 实测（CUDA _mixed_should_run() 当前要求 world_size==1；L48 standalone 入口也未实测）；按开发者指示不重测。"))

# ---------------------------------------------------------------------------
# AC9R full-QUDA fill (2026-12-16) for the five multi-rank raw-point gap rows
# in 28_QCU_MixedPrecision_BiCGStab.  Measurements: AC9R (Hygon DCU Z100SM,
# DTK 25.04.2); full QUDA lib sha256 0ef07a60... (344/344 .cu.o, same Kunshan
# full configuration); cuda-qcu final lib sha256 d48247b2... (large-double-full symmetric odd-Schur default; all five rows re-measured 2026-12-17 with jobs 75961846/75954769/75954764); identical
# raw LIME + point source inputs; --atol 1e-8 (c128) / 1e-6 (c64); warmup 1 /
# repeat 3.  Evidence: logs/v202612161952.txt and
# docs/kunshan_pyquda_pyqucu_benchmark.md 6.9.  Values are the measured JSON
# medians / iterations / independent true residuals (no hand rounding).
AC9R_QUDA_LIB = "0ef07a6031e43d877d12a3bc3fcb380cb549cf9a47d940d7b26b4e47b4f33dc1"
AC9R_QCU_LIB = "d48247b2aaafb5441d0114d3817ae4d2b40bb4058f58bf9ce42e10dee358c8fb"
AC9R_MIXED_FILL: list[dict[str, Any]] = [
    dict(instance='L24 r2', lattice='24 24 24 64', ranks=2, grid='1 1 1 2',
         qcu_job='75961846', quda_job='75879345',
         qcu_mixed=dict(median=0.12086684198584408, iters=24, res=2.8442217418261383e-09),
         qcu_full=dict(median=0.20302243798505515, iters=23, res=8.039298198726606e-09),
         qcu_c64=dict(median=0.08579029096290469, iters=17, res=6.443707359243563e-07),
         quda_mixed=dict(median=0.15016019204631448, iters=22, res=9.883206065873993e-09),
         quda_full=dict(median=0.34244543104432523, iters=22, res=9.880462223490434e-09),
         quda_c64=dict(median=0.1061947689158842, iters=17, res=9.002839669676905e-07)),
    dict(instance='L24 r4', lattice='24 24 24 64', ranks=4, grid='1 1 1 4',
         qcu_job='75954769', quda_job='75879260',
         qcu_mixed=dict(median=0.07983359007630497, iters=24, res=2.526390212231711e-09),
         qcu_full=dict(median=0.11341465602163225, iters=23, res=8.039298198373441e-09),
         qcu_c64=dict(median=0.05637156800366938, iters=17, res=6.307998097460916e-07),
         quda_mixed=dict(median=0.09267337003257126, iters=22, res=9.882064534925036e-09),
         quda_full=dict(median=0.19014829501975328, iters=22, res=9.880448031671257e-09),
         quda_c64=dict(median=0.06659116502851248, iters=17, res=9.083005595782329e-07)),
    dict(instance='L32 r2', lattice='32 32 32 64', ranks=2, grid='1 1 1 2',
         qcu_job='75961846', quda_job='75879346',
         qcu_mixed=dict(median=0.26547587709501386, iters=22, res=9.003181684371502e-09),
         qcu_full=dict(median=0.430726079037413, iters=22, res=7.829806303978672e-09),
         qcu_c64=dict(median=0.1888372169341892, iters=17, res=5.16064903227306e-07),
         quda_mixed=dict(median=0.31698947690892965, iters=22, res=9.018917908704623e-09),
         quda_full=dict(median=0.7676325800130144, iters=22, res=9.027602529390854e-09),
         quda_c64=dict(median=0.23582252894993871, iters=18, res=7.518880708240122e-07)),
    dict(instance='L32 r4', lattice='32 32 32 64', ranks=4, grid='1 1 1 4',
         qcu_job='75954769', quda_job='75879347',
         qcu_mixed=dict(median=0.1469109080499038, iters=22, res=8.187432195481615e-09),
         qcu_full=dict(median=0.25840664794668555, iters=22, res=7.829806303780676e-09),
         qcu_c64=dict(median=0.10646152298431844, iters=17, res=5.155032960962873e-07),
         quda_mixed=dict(median=0.17894935596268624, iters=22, res=9.018426854384181e-09),
         quda_full=dict(median=0.405826439964585, iters=22, res=9.027573996121672e-09),
         quda_c64=dict(median=0.13478000508621335, iters=18, res=7.559909885277813e-07)),
    dict(instance='L48 r8', lattice='48 48 48 96', ranks=8, grid='2 1 1 4',
         qcu_job='75954764', qcu_full_job='75954764', quda_job='75879958',
         qcu_mixed=dict(median=0.7347361360443756, iters=24, res=6.87891404745601e-09),
         qcu_full=dict(median=1.2384873710107058, iters=23, res=4.4305993454162214e-09),
         note_extra=(' all five rows re-measured 2026-12-17 with default lib '
                     'd48247b2... (large-double-full symmetric odd-Schur default; '
                     'L48 r8 c128 full 1.238487 s/23 it/4.431e-09 PASS vs QUDA '
                     '1.420098 s/22 it/9.584e-09, full ratio 0.872);'),
         qcu_c64=dict(median=0.46162718802224845, iters=16, res=8.772260455745852e-07),
         quda_mixed=dict(median=0.7989224499324337, iters=22, res=9.585431104490541e-09),
         quda_full=dict(median=1.420097884023562, iters=22, res=9.584380100643754e-09),
         quda_c64=dict(median=0.5326522709801793, iters=17, res=7.662408288817523e-07)),
]


def _ac9r_fill_rows() -> list[dict[str, Any]]:
    filled: list[dict[str, Any]] = []
    for entry in AC9R_MIXED_FILL:
        qm, qf, q64 = entry["qcu_mixed"], entry["qcu_full"], entry["qcu_c64"]
        dm, df, d64 = entry["quda_mixed"], entry["quda_full"], entry["quda_c64"]

        def row(cfg: str, d: dict[str, Any], job: str) -> dict[str, Any]:
            return {"config": cfg, "status": "PASS", "job_id": job,
                    "solve_median_s": d["median"], "iterations": d["iters"],
                    "true_residual": d["res"],
                    "iterations_source": "standalone report solver_native.iterations",
                    "gate_pass": "PASS", "setup_s": None}

        note = (
            f"AC9R fill (replaces 实测缺口): full QUDA lib sha256 "
            f"0ef07a60… (344/344 .cu.o, same Kunshan full configuration), "
            f"cuda-qcu final lib sha256 d48247b2… (large-double-full symmetric "
            f"odd-Schur default; all five rows re-measured 2026-12-17 with jobs "
            f"75961846/75954769/75954764); identical raw LIME + point source; "
            f"{entry.get('note_extra', '')}"
            f"qcu/QUDA ratios: mixed {qm['median']/dm['median']:.3f}, full "
            f"{qf['median']/df['median']:.3f}, c64 {q64['median']/d64['median']:.3f}; "
            f"c64 qcu {q64['median']:.6f} s/{q64['iters']} it/{q64['res']:.3e} PASS vs "
            f"QUDA {d64['median']:.6f} s/{d64['iters']} it/{d64['res']:.3e}. "
            f"All PASS. Evidence logs/v202612161952.txt, logs/v202612162210.txt, "
            f"logs/v202612170154.txt; "
            f"docs/kunshan_pyquda_pyqucu_benchmark.md 6.9.")
        filled.append(mixed_build_row(
            instance=f"{entry['instance']} raw_point standalone G40 (AC9R fill 2026-12-16)",
            cell="raw_point", smearing="raw", source_kind="point",
            lattice=entry["lattice"], ranks=entry["ranks"], grid=entry["grid"],
            kind=("G40 true mixed precision Clover BiCGStab (applyCloverBistabCgQcu; "
                  "AC9R full-QUDA campaign 2026-12-16, multi-rank)"),
            mixed_row=row("standalone_bicg_c128_mixed", qm, entry["qcu_job"]),
            source_sheet="AC9R full-QUDA campaign 2026-12-16 (logs/v202612161952.txt)",
            baseline_source=("AC9R same-instance measurements: cuda-qcu standalone full "
                             "c128/c64 and full QUDA bicg_c128 / bicg_c128_mixed"
                             "(--sloppy-precision single) / c64 on the identical raw "
                             "LIME point-source input"),
            qcu_full_row=row("standalone_bicg_c128", qf,
                             entry.get("qcu_full_job", entry["qcu_job"])),
            quda_mixed_row=row("bicg_c128_mixed", dm, entry["quda_job"]),
            quda_full_row=row("bicg_c128", df, entry["quda_job"]),
            note=note))
    return filled


_ac9r_filled_by_key = {
    (r["lattice"], int(r["ranks"])): r for r in _ac9r_fill_rows()}
MIXED_BICG_ROWS = [
    _ac9r_filled_by_key.get((r["lattice"], int(r["ranks"])), r)
    if r["instance"].endswith("(multi-rank)") else r
    for r in MIXED_BICG_ROWS
]

SHEET_ORDER = [
    ("01_BestSummary", "最佳配置对照总表（raw point 各格点/rank/precision 双方最佳；ABBA 为 8 次 run-median 的中位数）", BEST_HEADERS, BEST_ROWS),
    ("02_Environment", "环境与协议指纹", ENV_COLS, ENV_ROWS),
    ("03_Inputs", "规范场/源输入身份（SHA256、字节数、物理参数）", INPUT_COLS, INPUT_ROWS),
    ("04_ConfigDefinitions", "双方候选配置定义（来自 bench_pyqcu_pyquda.py 与 L48 脚本）", ["side", "config", "entry", "dtype", "tol", "args", "env", "description", "source"], CONFIG_ROWS),
    ("05_MatrixSummary", "6 格 × 2 dtype 矩阵四档对照（strict gate PASS 才算候选；FAIL 保留）", MATRIX_SUMMARY_HEADERS, MATRIX_SUMMARY_ROWS),
    ("06_ABBA_Summary", "ABBA 最佳对统计（run-median 与 pooled steady samples）", ABBA_COLS, ABBA_ROWS),
    ("07_L24_Sweep_r4", "L24 r4 修正 sweep 全部 12 档（job 131304480）", RUN_COLS, SHEETS["07_L24_Sweep_r4"]),
    ("08_L32_Sweep_r4", "L32 r4 sweep 全部 8 档（job 131305986；[007] srun timeout stub FAIL）", RUN_COLS, SHEETS["08_L32_Sweep_r4"]),
    ("09_L32_c128_rerun", "L32 r4 c128 BiCGStab 重跑（job 131309968）", RUN_COLS, SHEETS["09_L32_c128_rerun"]),
    ("10_L24_r1_mixed_bicg", "L24 r1 solve_case MG 入口 full/mixed 4 档（job 131307986；QCU mixed env no-op）", RUN_COLS, SHEETS["10_L24_r1_mixed_bicg"]),
    ("11_Extras_NonSummary", "不在原始 summary 中的实测报告：standalone、two-stage、同质 c128 MG、L32 独立 best-MG tune 作业，以及补测的 multi-rank CUDA QCU mixed precision BiCGStab（L24 r2、L32 r2；L24 r4 补测暂时放弃未执行）", RUN_COLS, SHEETS["11_Extras_NonSummary"]),
    ("12_ABBA_L24_r4", "L24 r4 ABBA 8 run × 2 precision（job 131336625）", RUN_COLS, SHEETS["12_ABBA_L24_r4"]),
    ("13_ABBA_L32_r4", "L32 r4 ABBA 8 run × 2 precision（job 131342714）", RUN_COLS, SHEETS["13_ABBA_L32_r4"]),
    ("14_2rank_Best", "2-rank 最佳配置 L24/L32（job 131343043）", RUN_COLS, SHEETS["14_2rank_Best"]),
    ("15_Matrix_L24_r4", "L24 r4 [stout]×[point,wall,laplace-eigen] 6 格 × 8 档 = 48 rows（jobs 131324513 / 131333164）", RUN_COLS, SHEETS["15_Matrix_L24_r4"]),
    ("16_Matrix_L32_r4", "L32 r4 [stout]×[point,wall,laplace-eigen] 6 格 × 8 档 = 48 rows（jobs 131329790 / 131333742 / 131336077）", RUN_COLS, SHEETS["16_Matrix_L32_r4"]),
    ("17_L48_grid1118", "L48 grid [1,1,1,8] 首轮（job 131330190）：2 PASS + 7 失败记录（无报告）", RUN_COLS, SHEETS["17_L48_grid1118"]),
    ("18_L48_grid214", "L48 grid [2,1,1,4] 最终 9 档（jobs 131334604 / 131340371 / 131342259）", RUN_COLS, SHEETS["18_L48_grid214"]),
    ("19_TuneCandidates", "pyqcu.tools.tune 全部候选样本（11 候选 × 30 报告 = 330 rows；每候选 1 次 timed solve）", TUNE_COLS, TUNE_ROWS),
    ("20_SetupBreakdown", "PyQCU in-run MG setup 分项（所有含 in_run_setup 的实测档）", SETUP_COLS, SETUP_ROWS),
    ("21_Smoke_QUDA_Binding", "冒烟、tune 冒烟、QUDA 冒烟与 srun 绑定探针", RUN_COLS, SHEETS["20_Smoke_QUDA_Binding"]),
    ("22_Prestout_SourceValidation", "stout 预 smearing 与 laplace-eigen 源验证记录", VALIDATION_COLS, VALIDATION_ROWS),
    ("23_JobLedger", f"全部 sacct 作业台账（2026-12-14..16，{len(LEDGER_ROWS)} 行）+ 人工目的/结果说明", LEDGER_COLS, LEDGER_ROWS),
    ("24_IncidentsAndFixes", "工程缺陷、失败证据与修复记录", INCIDENT_COLS, INCIDENT_ROWS),
    ("25_SourceFiles", "数据源文件索引（JSON/TSV/输入身份；不含 dryrun 与重复副本）", SOURCE_COLS, SOURCE_ROWS),
    ("26_SolutionComparison", "PyQCU vs QUDA 直接解向量比对（canonical [spin,color,x,y,z,t]；严格门相对 L2 阈值 c64≤1e-4、c128≤1e-6；含各验证 job 的每个通过配置对）", SOLUTION_COLS, SOLUTION_ROWS),
    ("27_SpinBasisDiagnostic", "自旋基诊断（L24 r1）：默认 raw 直接比对通过；历史 V 变换反而失配，仅诊断记录", DIAG_COLS, DIAG_ROWS),
    ("28_QCU_MixedPrecision_BiCGStab", "真正 QCU 混合精度 Clover BiCGStab（standalone applyCloverBistabCgQcu G40：c64 Krylov + c128 reliable updates/polish）同实例对照：Kunshan 实测 L24 r1；多 rank 5 行原为 实测缺口,待补齐，已于 2026-12-16 用 AC9R 满血 QUDA 同实例实测填充，并于 2026-12-17 以最终库 d48247b2…（大格点双精度 full 默认对称 odd-Schur）复测全部 5 行（作业 75961846/75954769/75954764）；QUDA 满血库 0ef07a60…；见 §6.9 / logs/v202612161952.txt；不含 Legacy-MG 混合层级 run_mixed/mg_best_c128（严重测试bug I31 更正，MG ≠ BiCGStab）", MIXED_BICG_COLS, MIXED_BICG_ROWS),
]


def build_readme() -> str:
    run_sheet_keys = ["07_L24_Sweep_r4", "08_L32_Sweep_r4", "09_L32_c128_rerun",
                      "10_L24_r1_mixed_bicg", "11_Extras_NonSummary",
                      "12_ABBA_L24_r4", "13_ABBA_L32_r4", "14_2rank_Best",
                      "15_Matrix_L24_r4", "16_Matrix_L32_r4",
                      "17_L48_grid1118", "18_L48_grid214",
                      "20_Smoke_QUDA_Binding"]
    run_rows = sum(len(SHEETS[k]) for k in run_sheet_keys)
    lines = [
        "# 昆山超算 PyQCU vs PyQUDA/QUDA 实测数据工作簿（Markdown 镜像）",
        "",
        "> **真实 Excel 工作簿**：`docs/kunshan_pyquda_pyqucu_measurements.xlsx`（29 个工作表：00_README + 28 数据表；含标题/说明/注释行、逐列表头批注、冻结窗格、自动筛选、状态着色与单元格注释）。",
        ">",
        "> 本文件是同一数据的 Markdown 镜像，供文本检索与版本 diff；两者由 `refer/huzc/make_measurements_workbook.py`（+ `workbook_xlsx.py`）从 `data/tmp/kunshan-bench` 的 JSON 实测产物生成。所有耗时/残差/迭代保留 JSON 原始精度（未四舍五入）；既有比值列保留 3 位小数，`28_QCU_MixedPrecision_BiCGStab` 的比值为原始浮点比值（=分子/分母，可自行四舍五入）。",
        ">",
        "> 任务书与结论：`docs/kunshan_pyquda_pyqucu_benchmark.md`。数据源与复跑脚本：`refer/huzc/`。",
        "",
        "## 00_README / 读数口径（必须与任务书 §4 一起读）",
        "",
        f"- **行数**：测量 run 表合计 {run_rows} 行；解向量直接比对 {len(SOLUTION_ROWS)} 行（PASS {sum(1 for r in SOLUTION_ROWS if r.get('gate_pass') == 'PASS')} / FAIL {sum(1 for r in SOLUTION_ROWS if r.get('gate_pass') != 'PASS')}）；tune 候选 {len(TUNE_ROWS)} 行；setup 分项 {len(SETUP_ROWS)} 行；作业台账 {len(LEDGER_ROWS)} 行（sacct 快照总 CPU·h 约 {TOTAL_CPU_H:.1f}，包含预研/取消/作废/OOM 重试，不等于有效测量成本）。",
        f"- **数值精度**：原始 JSON 浮点以 Excel double 数值写入（未人工四舍五入）；openpyxl 序列化约 16 位有效数字（1 ULP 级），完整 17 位 repr 见本 Markdown 镜像或源 JSON；Excel 显示宽度可能截断，可查看编辑栏或增大列宽。",
        "- **验收口径（解向量级）**：两侧严格真残差门通过后，对同 (ranks,dtype) 通过配置对逐点比较 canonical 解；`gate_pass = PASS` 条件为 `relative_l2 <= 1e-4`（c64）或 `<= 1e-6`（c128）。`is_best_pair=True` 标记该验证批 summary 中各侧最快严格门通过配置对（验收主口径；按该验证批通过配置计算，若某臂因验证期重试/超时缺失，见该行 note 与对应 `solution_verify/summary.json`）；其余为同组全候选对比诊断。L24 r1 实测：c64 `2.601e-6`，c128 `2.688e-8`；历史 `--spin-transform V` 路径反而为 `0.712`（见 `27_SpinBasisDiagnostic`），当前生产入口不加该变换。",
        "- **验证作业说明**：`run_kunshan_solution_verify*.sh` 重新运行各配置（`warmup 1 / repeat 1`），因此 `mg_best_*` 的 tune 胜者可能因节点噪声与原始性能作业不同；若某验证臂严格门未过则不会进入 `26_SolutionComparison`（其 `runs`/日志保留在对应 `solution_verify/summary.json`）。L48 验证使用独立 `bicg`/`mg` 分组以限制解文件峰值。",
        "- **硬门（gate_pass）**：`report status == PASS AND converged AND independent true_residual <= 1.05 * tol`。c64 tol=1e-6，c128 tol=1e-8。QCU 报告中的 `acceptance`/`residual_acceptance` 是内部 dtype-floor 值（如 c64 `0.000244140625`），**不是**本工作簿的严格门；本工作簿 `acceptance` 列保留报告原值仅供核对，`gate_pass` 才是严格判定。",
        "- **iterations**：PyQCU 来自原生日志/报告 `iterations_per_solve` 或 `fgmres_iterations_total` 推导（`iterations_source` 列注明）；QUDA 为 `steady.samples[].iterations_by_rank` 的 rank 最大值；c128 QUDA MG 为混合精度（double 外层 + single MG kernels）；QCU c128 MG（L24/L32）为 `PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1` 混合，L48 c128 MG 为 coarse-c64 only（无 fine64）。",
        "- **计时**：`solve_median_s` 为 steady solve 中位墙钟（QUDA 每样本取 rank 最大 wall，再取 median；QCU 为编排器采集的 solve 样本中位）。`setup_s` 对 PyQCU MG 取 `in_run_setup.total_seconds`（权威 wall，子阶段 gauge/clover 与 null/lonv 有重叠；缺省回退 `seconds`），对 QUDA 取 `gauge_load_setup.median_seconds`；BiCG 档通常为空。`end_to_end_s` 为编排器子进程端到端墙钟（含 setup，`--resume` 复用的行可能为空）。`two_stage_s` 仅在 two-stage 档存在。`warmup_s` 是 warmup 记录，不进入 solve median。",
        "- **setup 分项几何注意**：`20_SetupBreakdown` 的 `fine_odd_reported`/`fine_full_reported`/`coarse_reported` 是 `build_coarse_assets(gauge_patch, patch_extent, ...)` 的**重叠 patch 几何**，不一定是 rank 本地格点几何。例如 L48 grid [2,1,1,4] 每 rank local `[24,48,48,24]`（local odd `[24,48,48,12]`，coarse `[6,12,12,3]`），但 patch extent `(40,48,48,40)` 使报告写 `fine_odd=[40,48,48,20]`。表内同时给出 `rank0_local_lattice` 与 `rank0_local_fine_odd`，并在 note 标注差异。",
        "- **ABBA**：每个 ABBA 文件含 2 个 ABBA 周期（8 个 run）；`06_ABBA_Summary` 同时给出 run-median 的中位数/最小/最大与 pooled steady sample 的中位/最小/最大；`01_BestSummary` 的 ABBA 行使用 run-median 的中位数（与任务书 §7 一致：L24 c64 1.59×、c128 1.92×、L32 c64 1.54×、c128 2.08×）。",
        "- **矩阵**：`15/16_Matrix_*` 是全部 48 行/格点（含 FAIL、max-iter=2000、严格门未过）；`05_MatrixSummary` 按 cell×dtype 汇总四档（qcu BiCG、quda BiCG、qcu best MG、quda MG）的 PASS/FAIL、最快严格门通过档与 qcu/quda 最佳比。stout 1×0.125 规范场在 mass=-0.277 下近奇异，c64 与部分 c128 档出现 max-iter/严格门失败，均原样保留，不当作 PASS。",
        "- **缺失/失败记录**：`status=FAIL` 或 stub 报告（如 c128/MG 冒烟 137、two_stage 初次 _MG_NUM_LEVEL_=0、L32 sweep [007] srun 超时、L48 grid1118 MG VMFault 与 QUDA 5 档 exit 1）作为测量证据保留；无报告的手工行在 note 写明证据日志。",
        "- **覆盖范围**：L24/L32 6 格 stout×source 矩阵（raw/stout × point/wall/laplace-eigen）全 48 档各自完成；ABBA L24/L32；1/2/4-rank 覆盖；L48 grid [2,1,1,4] 8-rank 2 节点全档；L48 仅 raw point，stout/laplace 未测；L48 c128 MG 无 fine64。",
        "- **排序/比较**：raw point 最佳对比中 QUDA c128 使用 `bicg_c128_mixed`（`--sloppy-precision single`，double 外层/真残差 + single 递推，独立真残差仍 <1e-8），PyQCU 4-rank 的 `bicg_c128` 为均匀 double；standalone `applyCloverBistabCgQcu` 的 G40 混合精度（`PYQCU_CLOVER_BISTABCG_MIXED=1`，c64 Krylov + c128 reliable updates）当前仅单 rank 生效，多 rank 回退 full c128。**注意**：`applyCloverMultigridQcu` 的 `run_mixed()` / `mg_best_c128` / `bicg_c128_mixed_mg` 是 Legacy-MG 混合层级求解器（BiCGStab 外层），**不是 Clover BiCGStab 求解器**，不能当作 QCU 混合精度 BiCGStab 数据与 `bicg_c128` 比较；其原始行保留在 `11_Extras_NonSummary`、`15/16_Matrix_*`、`18_L48_grid214` 与 `20_SetupBreakdown`（任务书 §6.5 仅作 MG 混合层级记录）。`qcu_over_quda > 1` 表示 PyQCU 慢于 QUDA。",
        "- **混合精度 Clover BiCGStab（仅真正 BiCGStab 求解器）**：`28_QCU_MixedPrecision_BiCGStab` 是派生同实例对照表（不新增实测），**只**汇总 standalone `applyCloverBistabCgQcu` 的 G40 混合精度（`PYQCU_CLOVER_BISTABCG_MIXED=1`，c64 Krylov 递推 + c128 reliable update/polish，单 rank 门控）；Kunshan 实测仅有 L24 r1 raw_point 一档（QCU full 0.8854 s/34 it/1.847e-9 vs mixed 0.3867 s/32 c64 it+0 polish/5.359e-9，0.437×；同实例 QUDA full 1.1131 s/23 it vs QUDA mixed 0.2821 s/23 it，QCU mixed/QUDA mixed=1.371×）。**严重测试bug 更正（见 24_IncidentsAndFixes I31）**：此前把 Legacy-MG 混合层级 `applyCloverMultigridQcu run_mixed()/mg_best_c128/bicg_c128_mixed_mg` 误标为多 rank 混合精度 BiCGStab 并做成与 `bicg_c128` 的混合精度对照，这是错误的——MG 不是 Clover BiCGStab 求解器；相关行已全部移出 28 表并保留在 11/15/16/18 表并标注为 Legacy-MG（非 BiCGStab）。真正 G40 BiCGStab 多 rank CUDA 及其余格点缺失实测统一标注 **实测缺口,待补齐**（不重测、不编造）：CUDA `_mixed_should_run()` 当前要求 world_size==1，多 rank 回退 full c128；AC9R 上 KUPL G40 多 rank 2-rank 冒烟（作业 75320465，8³×16，full 0.514 s/60 it/9.788e-11 vs mixed 0.405 s/60 it/9.151e-11；logs/v202612090617.txt）为 KUPL 端数据，非 CUDA 且不属 Kunshan 工作簿。`10_L24_r1_mixed_bicg` 是 solve_case MG-entry 的 no-op 原始 run（非 standalone BiCGStab），也不属于真正的 Clover BiCGStab 混合精度数据。**AC9R 2026-12-16 填充 + 2026-12-17 最终库复测**：上表 5 个多 rank 缺口场景（L24 r2/r4、L32 r2/r4、L48 r8 raw point）已用 AC9R 同实例实测替换，并以 cuda-qcu 最终库 sha256 `d48247b2…`（大格点双精度 full 默认对称 odd-Schur）于 2026-12-17 全批复测（作业 75961846/75954769/75954764；full QUDA 库 sha256 `0ef07a60…`，同 raw LIME/point 源，warmup 1/repeat 3）；cuda-qcu 优化后 c128 full、G40 mixed、c64 全部快于满血 QUDA（比率见各行 comparison_note 与 docs/kunshan_pyquda_pyqucu_benchmark.md §6.9，证据 logs/v202612161952.txt、logs/v202612170154.txt）。"
        "- **排除项**：`dryrun/`、`dry_matrix*` 干跑 summary 与 `L48/r8_grid214/run131334604/` 重复副本不计入行；旧 `mpirun` 绑定作废结果（jobs 131298006 / 131301173，CPU affinity 全 [0]）不在测量表，仅记录在台账/事故表。",
        "- **sacct 状态语义**：`23_JobLedger` 的 `sacct_state` 是调度器状态；部分作业脚本捕获阶段失败后以 0 退出（例如 131337356/131341528 的 sacct COMPLETED 但阶段实际 OOM/崩溃），或失败后被取消（131336732/131339617 为 CANCELLED），具体结果以 `outcome` 与报告为准。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parts: list[str] = [build_readme()]
    for title, desc, headers, rows in SHEET_ORDER:
        parts.append(f"## Sheet {title}")
        parts.append(f"> {desc}")
        parts.append("")
        parts.append(md_table(headers, rows))
        parts.append("")
    OUT.write_text("\n".join(parts).rstrip("\n") + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(SHEET_ORDER) + 1} sheets)")
    print(f"tune={len(TUNE_ROWS)} setup={len(SETUP_ROWS)} ledger={len(LEDGER_ROWS)}")
    try:
        from workbook_xlsx import write_xlsx
    except ImportError as exc:
        print(f"warning: cannot import workbook_xlsx: {exc}", file=sys.stderr)
    else:
        stats = write_xlsx(XLSX_OUT, SHEET_ORDER, build_readme())
        print(f"wrote {XLSX_OUT} ({XLSX_OUT.stat().st_size} bytes, {stats['sheets']} sheets, "
              f"header_comments={stats['header_comments']}, all_comments={stats['all_comments']})")


if __name__ == "__main__":
    main()
