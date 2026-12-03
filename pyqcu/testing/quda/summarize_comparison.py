#!/usr/bin/env python3
"""把 PyQCU 与 QUDA 的 BiCGStab JSON 报告汇总成一张真实数值对照表。

设计原则（与 ``compare_quda_reference.py`` 同精神）：
  * **只报告 JSON 里真实存在的字段**。缺失一律写 ``未提供``，绝不推断、绝不补零。
  * **SKIP / FAIL 必须带原因**。没有原因的行不允许出现在输出里。
  * 对照有效性的前提（同一 gauge / 同一 RHS / 同一质量归一化）先核验，
    不成立时把结论降级为 ``INVALID``，而不是照样给出"一致"。

输入是两类报告：
  * QUDA 侧：``benchmark_quda_lime_mpi.py`` 产出，schema ``pyqcu.quda-lime-mpi.v1``
  * PyQCU 侧：``data/tmp/slurm/pyqcu_lime_clover_solve.py`` 产出（含
    ``true_residual_independent`` / ``solution_vs_quda``）

用法::

    python pyqcu/testing/quda/summarize_comparison.py \
        --pyqcu data/tmp/quda-lime/pyqcu_bicgstab_c128.json \
        --quda  data/tmp/quda-lime/quda_bicgstab_1r_c128.json \
        --out   data/tmp/quda-lime/comparison_c128.md

    # 或不显式给 --pyqcu/--quda，让它按 --dir 自动配对：
    python pyqcu/testing/quda/summarize_comparison.py --dir data/tmp/quda-lime

本脚本不启动 DCU、不 import torch/pyquda，纯 JSON + 标准库，登录节点可直接跑。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

SCHEMA = "pyqcu.quda-lime-comparison.v1"
MISSING = "未提供"

# 判据（写进表里，改这里必须同步 skills/pyqcu-testing-quda/SKILL.md）
#   true_res  : 两侧真残差都必须 < tol（tol 取报告里的 config.tol）
#   iterations: 只判"数量级"—— 比值落在 [1/3, 3] 即 PASS；绝对差单独在原因里
#               陈述（47 vs 23 属同一数量级，但确实是 2.04×，必须写出来）
#   wall      : 只做陈述，不设 PASS 判据（两侧计时口径不同，见 reason）
#   solution  : 两侧解向量相对差 < 1e-6 才算"同一个解"
TOL_ITER_RATIO = 3.0
TOL_SOLUTION_REL = 1e-6


# ---------------------------------------------------------------------------
# 读取与取值
# ---------------------------------------------------------------------------
def load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: 期望 JSON 对象")
    return payload


def dig(node: Any, *keys: str, default: Any = None) -> Any:
    """安全取嵌套字段；任何一级缺失都返回 default。"""
    cur = node
    for key in keys:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and key.isdigit() and int(key) < len(cur):
            cur = cur[int(key)]
        else:
            return default
    return cur


def first_rank(report: dict[str, Any]) -> dict[str, Any]:
    ranks = dig(report, "mpi", "ranks", default=[])
    return ranks[0] if isinstance(ranks, list) and ranks else {}


def fmt(value: Any, digits: int = 4) -> str:
    """按数量级自适应格式化；None -> 未提供。"""
    if value is None:
        return MISSING
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return str(number)
    if number == 0:
        return "0"
    magnitude = abs(number)
    if magnitude < 1e-2 or magnitude >= 1e4:
        return f"{number:.{digits}e}"
    return f"{number:.{digits}g}"


def rel_diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """|a-b|/|b|；任一缺失或 b==0 时返回 None（不猜）。"""
    if a is None or b is None or b == 0:
        return None
    return abs(float(a) - float(b)) / abs(float(b))


# ---------------------------------------------------------------------------
# 两侧报告的归一化视图
# ---------------------------------------------------------------------------
class Side:
    """把一份报告摊平成对照需要的字段；缺失一律 None。"""

    def __init__(self, name: str, path: Path, report: dict[str, Any]) -> None:
        self.name = name
        self.path = path
        self.report = report
        self.status = report.get("status", MISSING)
        self.errors = report.get("errors") or []
        config = report.get("config") or {}
        self.dtype = config.get("dtype")
        self.grid = config.get("process_grid_xyzt")
        self.tol = config.get("tol")
        # PyQCU 侧报告把 config.mass/config.csw 写成 null，真实值在顶层；
        # QUDA 侧相反。两边都查，缺失仍为 None（绝不猜）。
        self.mass = config.get("mass")
        if self.mass is None:
            self.mass = report.get("mass")
        self.csw = config.get("csw")
        if self.csw is None:
            self.csw = report.get("csw")
        self.kappa = report.get("kappa", config.get("kappa"))
        # gauge
        self.gauge_sha256 = (report.get("gauge_sha256")
                             or dig(report, "input", "lime_sha256"))
        self.gauge_path = (config.get("gauge")
                           or dig(report, "input", "lime", "path"))
        # RHS
        self.rhs_sha256 = (dig(report, "rhs", "sha256")
                           or dig(report, "input", "source", "global_sha256"))
        self.rhs_dtype = (dig(report, "rhs", "dtype")
                          or dig(report, "input", "source", "dtype"))
        # 解向量
        self.solution_sha256 = dig(report, "solution", "sha256")
        self.solution_path = dig(report, "solution", "path")
        # 数值结果
        rank0 = first_rank(report)
        self.iterations = (dig(report, "phases", "steady", "samples", "0",
                               "iterations_by_rank", "0")
                           or report.get("iterations"))
        self.true_residual = (dig(report, "phases", "steady", "samples", "0",
                                  "true_res_max")
                              or report.get("true_residual_independent"))
        # 计时
        self.setup_seconds = (dig(report, "phases", "gauge_load_setup",
                                  "median_seconds")
                             or rank0.get("gauge_load_setup_seconds"))
        self.setup_scope = dig(report, "phases", "gauge_load_setup",
                               "timing_scope")
        if self.setup_seconds is None:
            # PyQCU 侧报告没有合并的 setup 字段，但有拆分计时；
            # 相加得到是同口径的等价量，必须显式标注是派生的。
            read = report.get("gauge_read_seconds")
            build = report.get("clover_build_seconds")
            if read is not None and build is not None:
                self.setup_seconds = float(read) + float(build)
                self.setup_scope = (f"派生：gauge_read_seconds({fmt(read)}) + "
                                    f"clover_build_seconds({fmt(build)})"
                                    f"（报告无合并 setup 字段）")
        self.steady_seconds = (dig(report, "phases", "steady",
                                   "distributed_wall", "median_seconds")
                              or report.get("wall_seconds"))
        self.solver_seconds = None
        self.steady_scope = None
        samples = dig(report, "phases", "steady", "samples", default=[])
        if samples:
            self.steady_scope = ("QUDA invert only（quda_solver_seconds，"
                                 "不含 loadGauge）")
            seconds = [dig(s, "quda_solver_seconds_by_rank", "0")
                       for s in samples]
            seconds = [s for s in seconds if s is not None]
            if seconds:
                self.solver_seconds = sorted(seconds)[len(seconds) // 2]
        elif report.get("wall_seconds") is not None:
            self.steady_scope = "PyQCU solver.bistabcg 调用（不含 clover 构建）"
            self.solver_seconds = report.get("wall_seconds")
        # 解向量对照（只有 PyQCU 侧报告会带）
        self.solution_vs_ref = report.get("solution_vs_quda")
        # QUDA 侧独有的 fairness
        self.fairness = report.get("fairness")

    def failure_reason(self) -> str:
        """把 errors[] 压成一句可读原因。"""
        if not self.errors:
            return f"报告 status={self.status}，errors 为空"
        parts = []
        for item in self.errors[:3]:
            stage = item.get("stage", "?")
            text = (item.get("error") or "").strip().splitlines()
            tail = text[-1] if text else "no message"
            parts.append(f"stage='{stage}': {tail}")
        if len(self.errors) > 3:
            parts.append(f"...（共 {len(self.errors)} 条）")
        return "；".join(parts)


# ---------------------------------------------------------------------------
# 表格行
# ---------------------------------------------------------------------------
class Table:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, item: str, pyqcu: Any, quda: Any, rel: Any,
            criterion: str, status: str, reason: str = "") -> None:
        if status in ("SKIP", "FAIL") and not reason:
            # fail-closed：没有原因就不允许声称 SKIP/FAIL
            status, reason = "FAIL", "本脚本内部错误：SKIP/FAIL 行缺少原因"
        self.rows.append({"item": item, "pyqcu": pyqcu, "quda": quda,
                          "rel": rel, "criterion": criterion,
                          "status": status, "reason": reason})

    def status_of(self, item_prefix: str) -> list[str]:
        return [r["status"] for r in self.rows
                if r["item"].startswith(item_prefix)]

    def notes(self) -> list[tuple[str, str]]:
        """陈述性行（N/A，无阈值）的口径说明，放在表格下方，不污染表格。"""
        return [(r["item"], r["reason"]) for r in self.rows
                if r["status"] == "N/A" and r["reason"]]

    def markdown(self) -> str:
        """固定 6 列：| 项 | PyQCU | QUDA | 相对差 | 判据 | 状态 |。

        原因只在 SKIP/FAIL 行后追加一行 ``↳ 原因``（仍在"项"列），
        保证列数恒为 6，且 SKIP/FAIL 永远带原因；N/A 只是"不设阈值"，
        属于陈述性行，不额外占一行。
        """
        lines = ["| 项 | PyQCU | QUDA | 相对差 | 判据 | 状态 |",
                 "|---|---|---|---|---|---|"]
        for row in self.rows:
            lines.append(f"| {row['item']} | {fmt(row['pyqcu'])} | "
                         f"{fmt(row['quda'])} | {fmt(row['rel'])} | "
                         f"{row['criterion']} | {row['status']} |")
            if row["reason"] and row["status"] in ("SKIP", "FAIL"):
                lines.append(f"| ↳ 原因 | {row['reason']} | — | — | — | "
                             f"{row['status']} |")
        notes = self.notes()
        if notes:
            lines.append("")
            lines.append("计时口径注（口径不同，不能直接当加速比）：")
            for item, note in notes:
                lines.append(f"- **{item}**：{note}")
        return "\n".join(lines)


def build_table(py: Side, qu: Side) -> Table:
    table = Table()

    # --- 1. 真残差：逐侧对自己声明的 tol 判（两侧 tol 可能不同，必须分别判）
    r_rel = rel_diff(py.true_residual, qu.true_residual)
    py_tol, qu_tol = py.tol, qu.tol
    py_ok = (py.true_residual is not None and py_tol is not None
             and py.true_residual < py_tol)
    qu_ok = (qu.true_residual is not None and qu_tol is not None
             and qu.true_residual < qu_tol)
    if py.true_residual is None or qu.true_residual is None:
        status = "SKIP"
        reason = ("PyQCU 报告缺少 true_residual_independent"
                  if py.true_residual is None
                  else "QUDA 报告缺少 phases.steady.samples[].true_res_max")
        criterion = "各自 < 自己的 tol"
    else:
        criterion = f"PyQCU<{fmt(py_tol)} 且 QUDA<{fmt(qu_tol)}"
        notes = []
        if py_tol is not None and qu_tol is not None and py_tol != qu_tol:
            notes.append(f"两侧 tol 不同（{fmt(py_tol)} vs {fmt(qu_tol)}）"
                         f"—— 不是同一个收敛目标，不能直接比较残差大小")
        if py_ok and qu_ok:
            status, reason = "PASS", "；".join(notes)
        elif py_tol is None or qu_tol is None:
            status, reason = "SKIP", "至少一侧报告缺 config.tol，无法判达标"
        else:
            status = "FAIL"
            failed = []
            if not py_ok:
                failed.append(f"PyQCU {fmt(py.true_residual)} ≥ 自身 tol {fmt(py_tol)}")
            if not qu_ok:
                failed.append(f"QUDA {fmt(qu.true_residual)} ≥ 自身 tol {fmt(qu_tol)}")
            reason = "；".join(failed + notes)
    table.add("真残差 ‖Ax-b‖/‖b‖", py.true_residual, qu.true_residual,
              r_rel, criterion, status, reason)

    # --- 1b. 自述 status 是否与自身真残差/tol 自洽
    inconsistent = []
    if py.status == "PASS" and py.true_residual is not None and py_tol is not None \
            and py.true_residual >= py_tol:
        inconsistent.append(f"PyQCU status=PASS 但真残差 {fmt(py.true_residual)} "
                            f"≥ 自身 config.tol {fmt(py_tol)}")
    if qu.status == "PASS" and qu.true_residual is not None and qu_tol is not None \
            and qu.true_residual >= qu_tol:
        inconsistent.append(f"QUDA status=PASS 但真残差 {fmt(qu.true_residual)} "
                            f"≥ 自身 config.tol {fmt(qu_tol)}")
    table.add("自述 status 与真残差自洽", py.status, qu.status, None,
              "PASS 必须意味着真残差 < 自身 tol",
              "FAIL" if inconsistent else "PASS",
              "；".join(inconsistent) + ("（PyQCU 侧 PASS 判据是脚本内 "
                                         "max(tol,1e-6)，比 config.tol 松）"
                                         if inconsistent else ""))

    # --- 2. 迭代数（只判数量级）
    p_it, q_it = py.iterations, qu.iterations
    if p_it is None or q_it is None:
        status = "SKIP"
        reason = "缺少迭代数（PyQCU=iterations / QUDA=steady.samples[].iterations_by_rank）"
    else:
        ratio = p_it / q_it if q_it else None
        ok = ratio is not None and 1 / TOL_ITER_RATIO <= ratio <= TOL_ITER_RATIO
        status = "PASS" if ok else "FAIL"
        reason = ("" if ok else f"迭代数量级不一致：{p_it} vs {q_it} "
                                f"(ratio={fmt(ratio)})")
        if ok and ratio is not None and abs(ratio - 1) > 0.25:
            # PASS 但需如实写出倍差：同一数量级 != 同一迭代数
            reason = (f"同一数量级（PASS），但绝对是 {p_it} vs {q_it}，"
                      f"PyQCU/QUDA = {ratio:.2f}×，不可说迭代数一致")
    table.add("迭代数", p_it, q_it, rel_diff(p_it, q_it),
              f"数量级：比值∈[1/{TOL_ITER_RATIO:g},{TOL_ITER_RATIO:g}]",
              status, reason)

    # --- 3. setup 时间（口径不同，只陈述）
    setup_note = (f"PyQCU={py.setup_scope or MISSING}／"
                  f"QUDA={qu.setup_scope or MISSING}")
    if py.setup_seconds is None or qu.setup_seconds is None:
        missing = [name for name, side in (("PyQCU", py), ("QUDA", qu))
                   if side.setup_seconds is None]
        table.add("setup 时间 (s)", py.setup_seconds, qu.setup_seconds,
                  rel_diff(py.setup_seconds, qu.setup_seconds),
                  "无阈值（口径不同）", "SKIP",
                  f"{'/'.join(missing)} 报告缺少 setup 计时；{setup_note}")
    else:
        table.add("setup 时间 (s)", py.setup_seconds, qu.setup_seconds,
                  rel_diff(py.setup_seconds, qu.setup_seconds),
                  "无阈值（口径不同）", "N/A", setup_note)

    # --- 4. solve 时间（口径不同，只陈述；同时给绝对加速比）
    speedup = None
    if py.solver_seconds and qu.solver_seconds:
        speedup = py.solver_seconds / qu.solver_seconds
    solve_note = (f"PyQCU={py.steady_scope or MISSING}／"
                  f"QUDA={qu.steady_scope or MISSING}；"
                  f"PyQCU/QUDA = {fmt(speedup)}×（>1 表示 QUDA 更快）")
    if py.solver_seconds is None or qu.solver_seconds is None:
        missing = [name for name, side in (("PyQCU", py), ("QUDA", qu))
                   if side.solver_seconds is None]
        table.add("solve 时间 (s)", py.solver_seconds, qu.solver_seconds,
                  rel_diff(py.solver_seconds, qu.solver_seconds),
                  "无阈值（口径不同）", "SKIP",
                  f"{'/'.join(missing)} 报告缺少 solve 计时；{solve_note}")
    else:
        table.add("solve 时间 (s)", py.solver_seconds, qu.solver_seconds,
                  rel_diff(py.solver_seconds, qu.solver_seconds),
                  "无阈值（口径不同）", "N/A", solve_note)

    # --- 5. 解向量
    diff = py.solution_vs_ref or {}
    if "rel_diff" in diff:
        value = diff.get("rel_diff")
        after = diff.get("rel_diff_after_scale")
        if value is None:
            status, reason = "SKIP", "solution_vs_quda.rel_diff 为 null"
        elif value < TOL_SOLUTION_REL:
            status, reason = "PASS", ""
        else:
            status = "FAIL"
            reason = (f"两侧解向量不是同一个解：rel_diff={fmt(value)} ≫ "
                      f"{TOL_SOLUTION_REL:g}；最优复数标度 best_scale="
                      f"{fmt(diff.get('best_scale'))}（|α|="
                      f"{fmt(_norm_ratio_hint(diff))}）后仍为 {fmt(after)}，"
                      f"说明差异不是整体归一化 2κ 造成的")
        table.add("解向量相对差 ‖x_p-x_q‖/‖x_q‖", value, 0.0, value,
                  f"< {TOL_SOLUTION_REL:g}", status, reason)
        table.add("解向量的最优标度后相对差", after, 0.0, after,
                  f"< {TOL_SOLUTION_REL:g}",
                  "FAIL" if (after is not None and after >= TOL_SOLUTION_REL)
                  else ("PASS" if after is not None else "SKIP"),
                  "" if (after is not None and after < TOL_SOLUTION_REL)
                  else "标度不变性检验：若差异只是归一化，标度后应趋 0")
        table.add("解向量 sha256（文件级）", py.solution_sha256,
                  qu.solution_sha256, None,
                  "不参与判定（不同写入工具，文件字节必然不同）", "N/A",
                  "两侧 HDF5 由不同脚本写出，文件级 sha256 无可比性；"
                  "逐元素比较见上两行")
    elif diff.get("status") == "SKIP":
        table.add("解向量相对差", None, None, None, f"< {TOL_SOLUTION_REL:g}",
                  "SKIP", f"PyQCU 侧报告自述：{diff.get('reason')}")
    else:
        table.add("解向量相对差", None, None, None, f"< {TOL_SOLUTION_REL:g}",
                  "SKIP",
                  "PyQCU 报告未提供 solution_vs_quda 段（求解时没传 --reference），"
                  "解向量未对照")

    return table


def _norm_ratio_hint(diff: dict[str, Any]) -> Optional[float]:
    """best_scale 的模 ≈ ||x_p||/||x_q||（最小二乘标度就是范数比）。"""
    scale = diff.get("best_scale")
    if scale is None:
        return None
    try:
        return abs(float(scale))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 前置有效性核查（RHS / gauge / 物理参数）
# ---------------------------------------------------------------------------
def fairness_checks(py: Side, qu: Side) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(name: str, left: Any, right: Any, status: str, detail: str) -> None:
        checks.append({"check": name, "pyqcu": left, "quda": right,
                       "status": status, "detail": detail})

    same_gauge = (py.gauge_sha256 is not None
                  and py.gauge_sha256 == qu.gauge_sha256)
    add("同一 gauge (lime sha256)", py.gauge_sha256, qu.gauge_sha256,
        "PASS" if same_gauge else "FAIL",
        "两侧 gauge 文件字节相同" if same_gauge else
        "gauge sha256 不同或缺失 —— 对照无效")

    same_rhs = (py.rhs_sha256 is not None and py.rhs_sha256 == qu.rhs_sha256)
    add("同一 RHS (sha256)", py.rhs_sha256, qu.rhs_sha256,
        "PASS" if same_rhs else "INVALID",
        "两侧右端逐字节相同，解向量可直接逐元素比较" if same_rhs else
        "RHS 不同 —— 只能比收敛性与迭代数量级，解向量不可对照")

    if py.rhs_sha256 is not None and qu.rhs_sha256 is not None and not same_rhs:
        note = ("RHS dtype 不同（PyQCU=" f"{py.rhs_dtype} / QUDA={qu.rhs_dtype}）"
                if py.rhs_dtype != qu.rhs_dtype else "RHS dtype 相同")
        checks[-1]["detail"] += f"；{note}"

    same_mass = (py.mass is not None and py.mass == qu.mass)
    same_csw = (py.csw is not None and py.csw == qu.csw)
    same_kappa = (py.kappa is not None and py.kappa == qu.kappa)
    add("同一 mass / csw / κ",
        f"m={fmt(py.mass)} csw={fmt(py.csw)} κ={fmt(py.kappa)}",
        f"m={fmt(qu.mass)} csw={fmt(qu.csw)} κ={fmt(qu.kappa)}",
        "PASS" if (same_mass and same_csw and same_kappa) else "FAIL",
        "质量、csw 与 κ 归一化一致" if (same_mass and same_csw and same_kappa)
        else "质量/csw/κ 不一致 —— 对照无效")

    # QUDA 侧自述 fairness
    if qu.fairness:
        expected = {"same_lime_sha256", "same_rhs_sha256", "same_libquda_sha256",
                    "same_mass_csw_and_normalization",
                    "all_reported_solves_converged"}
        missing = expected - set(qu.fairness)
        all_true = all(qu.fairness.get(k) is True for k in expected)
        detail = json.dumps(qu.fairness, ensure_ascii=False)
        if missing:
            detail += f"；缺字段：{sorted(missing)}"
        add("QUDA 报告 fairness 段", "—", detail,
            "PASS" if (all_true and not missing) else "FAIL",
            "QUDA 自述同一 lime/RHS/libquda/质量归一化且所有 solve 已收敛"
            if (all_true and not missing) else
            "fairness 未全 True 或缺字段 —— 对照前提不成立")
    else:
        add("QUDA 报告 fairness 段", "—", MISSING, "SKIP",
            "该报告没有 fairness 段（非 benchmark_quda_lime_mpi 产出？）")

    same_dtype = py.dtype is not None and py.dtype == qu.dtype
    add("同一精度 dtype", py.dtype, qu.dtype,
        "PASS" if same_dtype else "FAIL",
        f"两侧同为 {py.dtype}，逐元素比较有意义" if same_dtype else
        f"精度不同（{fmt(py.dtype)} vs {fmt(qu.dtype)}），"
        f"解向量逐元素比较无意义")

    return checks


# ---------------------------------------------------------------------------
# 结论
# ---------------------------------------------------------------------------
def verdict(table: Table, checks: list[dict[str, Any]]) -> tuple[str, str]:
    """返回 (verdict, 说明)。verdict ∈ {INVALID, FAIL, PASS, PARTIAL, SKIP}。

    ``同一精度 dtype`` 不同不算 INVALID —— 它只让"解向量逐元素比较"无意义，
    收敛性与迭代数量级仍可比；解向量那几行会各自 FAIL/SKIP 并写明原因。
    """
    for check in checks:
        if check["status"] in ("FAIL", "INVALID") and \
                check["check"] != "同一精度 dtype":
            return "INVALID", f"对照前提不成立：{check['check']}"
    statuses = [row["status"] for row in table.rows]
    if "FAIL" in statuses:
        passed = sum(1 for s in statuses if s == "PASS")
        return "FAIL", (f"{passed} 项 PASS / "
                        f"{sum(1 for s in statuses if s == 'FAIL')} 项 FAIL")
    if not statuses or all(s in ("SKIP", "N/A") for s in statuses):
        return "SKIP", "没有可判定的对照项"
    if "SKIP" in statuses:
        return "PARTIAL", "有项被 SKIP（见各行原因）"
    return "PASS", "全部判定项 PASS"


def conclusion_text(py: Side, qu: Side, table: Table,
                    checks: list[dict[str, Any]], overall: str) -> list[str]:
    same_rhs = next((c["status"] == "PASS" for c in checks
                     if c["check"] == "同一 RHS (sha256)"), False)
    lines: list[str] = []
    lines.append(f"**总判定：{overall}**")
    lines.append("")
    if overall == "INVALID":
        lines.append("- 对照前提不成立，下表的数值只能当作各自侧的自洽结果，"
                     "不能当作两侧一致性证据。")
        return lines
    res = [r for r in table.rows if r["item"].startswith("真残差")]
    its = [r for r in table.rows if r["item"] == "迭代数"]
    sol = [r for r in table.rows if r["item"].startswith("解向量相对差")]
    if res and res[0]["status"] == "PASS":
        lines.append(f"- 收敛性：两侧真残差都达标"
                     f"（PyQCU {fmt(res[0]['pyqcu'])} / QUDA {fmt(res[0]['quda'])}，"
                     f"相对差 {fmt(res[0]['rel'])}），相对判据 **PASS**。")
    elif res:
        lines.append(f"- 收敛性：**{res[0]['status']}** —— {res[0]['reason']}")
    if its:
        lines.append(f"- 迭代数：PyQCU {fmt(its[0]['pyqcu'])} / QUDA "
                     f"{fmt(its[0]['quda'])}，**{its[0]['status']}**"
                     + (f"（{its[0]['reason']}）" if its[0]["reason"] else
                        "（同一数量级）。"))
    if sol:
        if sol[0]["status"] == "PASS":
            lines.append(f"- 解向量：相对差 {fmt(sol[0]['rel'])} < "
                         f"{TOL_SOLUTION_REL:g}，两侧解同一个。")
        elif sol[0]["status"] == "FAIL":
            lines.append(f"- 解向量：**未对照通过** —— rel_diff="
                         f"{fmt(sol[0]['rel'])}（{sol[0]['reason']}）。")
            lines.append("  **因此本对照只支持「收敛性一致 + 迭代数量级一致」，"
                         "不支持「解向量一致」。**")
        else:
            lines.append(f"- 解向量：**未对照** —— {sol[0]['reason']}。"
                         "本对照只支持「收敛性 + 迭代数量级」。")
    if not same_rhs:
        lines.append("- ⚠️ 两侧 RHS 不同，解向量本来就不允许逐元素对照；"
                     "上表已标注为未对照。")
    return lines


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def render(py_path: Path, qu_path: Path) -> tuple[str, dict[str, Any]]:
    py = Side("PyQCU", py_path, load(py_path))
    qu = Side("QUDA", qu_path, load(qu_path))
    checks = fairness_checks(py, qu)
    table = build_table(py, qu)
    overall, note = verdict(table, checks)

    out: list[str] = []
    dtype = py.dtype if py.dtype is not None else (qu.dtype or MISSING)
    out.append(f"# PyQCU vs QUDA —— L24×64 {dtype} Clover BiCGStab 真实数值对照")
    out.append("")
    out.append(f"- PyQCU 报告：`{py_path}`（status={py.status}）")
    out.append(f"- QUDA  报告：`{qu_path}`（status={qu.status}）")
    if py.status != "PASS" or qu.status != "PASS":
        out.append("")
        out.append(f"> ⚠️ 有报告非 PASS：PyQCU={py.status} / QUDA={qu.status}。")
        if py.status != "PASS":
            out.append(f"> PyQCU 失败原因：{py.failure_reason()}")
        if qu.status != "PASS":
            out.append(f"> QUDA 失败原因：{qu.failure_reason()}")
    out.append("")
    out.append("## 1. 对照有效性前置核查")
    out.append("")
    out.append("| 核查项 | PyQCU | QUDA | 状态 | 说明 |")
    out.append("|---|---|---|---|---|")
    for check in checks:
        out.append(f"| {check['check']} | {check['pyqcu']} | {check['quda']} | "
                   f"{check['status']} | {check['detail']} |")
    out.append("")
    out.append("## 2. 数值对照表")
    out.append("")
    out.append(table.markdown())
    out.append("")
    out.append("## 3. 结论")
    out.append("")
    out.extend(conclusion_text(py, qu, table, checks, overall))
    out.append("")

    payload = {
        "schema": SCHEMA,
        "pyqcu_report": str(py_path),
        "quda_report": str(qu_path),
        "checks": checks,
        "rows": table.rows,
        "verdict": overall,
        "verdict_note": note,
        "markdown": "\n".join(out),
    }
    return "\n".join(out), payload


def autodetect(directory: Path) -> list[tuple[Path, Path]]:
    """按 c128/c64 把 pyqcu_*.json 与 quda_bicgstab_1r_*.json 配对。"""
    pairs: list[tuple[Path, Path]] = []
    for dtype in ("c128", "c64"):
        py = directory / f"pyqcu_bicgstab_{dtype}.json"
        qu = directory / f"quda_bicgstab_1r_{dtype}.json"
        if py.is_file() and qu.is_file():
            pairs.append((py, qu))
    return pairs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="汇总 PyQCU/QUDA BiCGStab 报告为真实数值对照表"
                    "（只报告 JSON 存在的字段；SKIP/FAIL 必带原因）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pyqcu", type=Path, default=None, help="PyQCU 报告 JSON")
    parser.add_argument("--quda", type=Path, default=None, help="QUDA 报告 JSON")
    parser.add_argument("--dir", type=Path, default=Path("data/tmp/quda-lime"),
                        help="自动配对目录（未给 --pyqcu/--quda 时使用）")
    parser.add_argument("--out", type=Path, default=None,
                        help="markdown 输出路径；缺省打印到 stdout")
    parser.add_argument("--json-out", type=Path, default=None,
                        help="可选的机器可读 JSON 输出路径")
    args = parser.parse_args(argv)

    if args.pyqcu and args.quda:
        pairs = [(args.pyqcu, args.quda)]
    else:
        pairs = autodetect(args.dir)
        if not pairs:
            print(f"[summarize] {args.dir} 下没有可配对的报告；"
                  f"请显式给 --pyqcu/--quda", file=sys.stderr)
            return 2

    exit_code = 0
    chunks: list[str] = []
    payloads: list[dict[str, Any]] = []
    for index, (py_path, qu_path) in enumerate(pairs):
        text, payload = render(py_path, qu_path)
        payloads.append(payload)
        chunks.append(text)
        if payload["verdict"] in ("INVALID", "FAIL"):
            exit_code = 1

    markdown = "\n\n---\n\n".join(chunks)
    print(markdown)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown + "\n", encoding="utf-8")
        print(f"\n[summarize] markdown -> {args.out}", file=sys.stderr)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payloads, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"[summarize] json -> {args.json_out}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
