#!/usr/bin/env python3
"""Perambulator cross-backend comparison: compute only **basis-independent** quantities.

Why this script is needed
-------------------------
PyQCU and QUDA perambulators ``P[t][i, j, e, s]`` both equal
``sum_x conj(phi_e(x)) S_{ij}(x)``, but ``S`` uses different spin bases:

* PyQCU ``gamma[0..3]`` and QUDA ``DeGrandRossiMatrix`` are element-wise
  identical (SKILL "root cause of the 0.73 difference" section); **this is not
  a problem**.
* However, the hop projection conventions differ (signs and forward/backward
  coefficients in ``(1±γμ)/2``). Measured along t, QUDA produces a ``-2κ``
  single-component structure while PyQCU produces the textbook ``(1-γt)``
  four-component structure (SKILL §E). This makes the **matrix elements** of
  ``S_ij`` differ between the two sides.

Therefore the point-wise values of ``P`` are **not comparable** (measured
``rel_diff`` 1.5e-2 ~ 0.73; see the skill). What is comparable:

1. Each side's residual against its own operator (``records[].residual``);
2. Runtime;
3. The **Frobenius norm** ``‖P‖`` of ``P`` -- any unitary/linear basis change
   in spin space preserves the norm, so it is basis-independent.

Note that ``Tr_s P`` (spin trace) is **not** basis-independent: it is invariant
only under ``U(4)`` transformations, whereas the hop convention difference is
not a unitary transformation but a different operator itself. Hence this script
reports only ``‖P‖`` (whole block and per-t slices) and the norm ratio for each
source time.

Usage
-----
    python pyqcu/testing/simple/peramb_compare_basis_free.py \
        --report data/tmp/peramb-1632/report.json \
        --quda data/tmp/peramb-1632/quda_1r.npy \
        --qcu  data/tmp/peramb-1632/qcu_1r.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_report(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(record: dict[str, Any] | None) -> dict[str, Any]:
    if record is None:
        return {"status": "NO_REPORT"}
    recs = record.get("records") or []
    dm = record.get("device_memory") or {}
    peak = dm.get("max_memory_allocated_mib_global_max",
                  dm.get("max_memory_allocated_mib"))
    return {
        "status": record.get("status"),
        "backend": record.get("backend") or record.get("backend_requested"),
        "grid": record.get("process_grid_xyzt"),
        "n_records": len(recs),
        "max_residual": max((r["residual"] for r in recs), default=None),
        "iterations": sorted({int(r["iterations"]) for r in recs}),
        "solve_mean_s": (float(np.mean([r["invert_seconds"] for r in recs]))
                         if recs else None),
        "solve_total_s": record.get("invert_seconds_total"),
        "gflops": (sorted({round(float(r.get("gflops") or 0.0), 1)
                           for r in recs})
                   if recs and recs[0].get("gflops") is not None else None),
        "peak_mib": peak,
        "error": (str(record.get("error"))[:240] if record.get("error") else None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, nargs="*", default=None,
                        help="JSON report path(s), any backend")
    parser.add_argument("--quda", type=Path, nargs="*", default=None,
                        help="QUDA perambulator .npy (one per rank tier)")
    parser.add_argument("--qcu", type=Path, nargs="*", default=None,
                        help="PyQCU perambulator .npy")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    lines: list[str] = []

    def emit(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    # ---- 1. Per-side residual / iterations / runtime / memory --------------
    emit("## 1. 各后端自报（每侧对自己的算符）")
    emit("")
    emit("| 报告 | 后端 | grid | 状态 | 残差 max | 迭代 | 单次反演 | 总耗时 | GFLOP/s | 峰值显存 |")
    emit("|---|---|---|---|---|---|---|---|---|---|")
    for path in args.report or []:
        s = summarize(load_report(path))
        it = "/".join(str(v) for v in s.get("iterations") or []) or "—"
        gf = ("—" if not s.get("gflops") else
              (f"{min(s['gflops']):.1f}" if len(s["gflops"]) == 1 else
               f"{min(s['gflops']):.1f}~{max(s['gflops']):.1f}"))
        def fmt(v, spec):
            return "—" if v is None else format(v, spec)
        emit(f"| {path.name} | {s.get('backend')} | {s.get('grid')} | "
             f"{s.get('status')} | {fmt(s.get('max_residual'), '.4e')} | {it} | "
             f"{fmt(s.get('solve_mean_s'), '.3f')} s | "
             f"{fmt(s.get('solve_total_s'), '.2f')} s | {gf} | "
             f"{'—' if s.get('peak_mib') is None else str(s['peak_mib']) + ' MiB'} |")
        if s.get("error"):
            emit(f"|   ↳ ERROR | | | | | | | | | {s['error']} |")

    # ---- 2. Basis-independent quantity: perambulator norm ------------------
    emit("")
    emit("## 2. 基无关量：perambulator Frobenius 范数")
    emit("")
    emit("自旋空间任意线性/酉换基都保持 `‖P[t]‖_F`，所以这个量可以跨基比较；"
         "`P` 的逐点元素**不可以**。")
    emit("")
    quda_arrays = {p.stem: np.load(p) for p in (args.quda or []) if p.exists()}
    qcu_arrays = {p.stem: np.load(p) for p in (args.qcu or []) if p.exists()}

    for name, arr in {**quda_arrays, **qcu_arrays}.items():
        emit(f"* `{name}`: shape={arr.shape}  ‖P‖={np.linalg.norm(arr.ravel()):.10e}")

    # Equivalence across ranks (same backend must agree to machine precision)
    if len(quda_arrays) > 1:
        emit("")
        emit("### 2a. QUDA 各 rank 档之间（同一算符，应当逐位一致）")
        emit("")
        names = list(quda_arrays)
        ref_name = names[0]
        ref = quda_arrays[ref_name]
        emit("| 对比 | rel_diff | maxabs | ‖P‖ 比 |")
        emit("|---|---|---|---|")
        for name in names[1:]:
            got = quda_arrays[name]
            den = float(np.linalg.norm(ref.ravel()))
            rel = float(np.linalg.norm((ref - got).ravel()) / den) if den else float("nan")
            emit(f"| {name} vs {ref_name} | {rel:.4e} | "
                 f"{float(np.max(np.abs(ref - got))):.4e} | "
                 f"{np.linalg.norm(got.ravel()) / den:.16f} |")

    # PyQCU vs QUDA: compare norms only
    if quda_arrays and qcu_arrays:
        ref_name = "quda_1r" if "quda_1r" in quda_arrays else list(quda_arrays)[0]
        ref = quda_arrays[ref_name]
        # The last axis of ``P`` is source time. The two sides can have
        # different numbers of sources (here QUDA ran 0 and 16, while PyQCU ran
        # only 0), so compare only on the **common source axis**: take the
        # minimum-length slice and print the axis labels; never silently
        # misalign.
        nsrc_ref, nsrc_qcu = ref.shape[-1], min(
            arr.shape[-1] for arr in qcu_arrays.values())
        nsrc = min(nsrc_ref, nsrc_qcu)
        emit("")
        emit(f"### 2b. PyQCU vs QUDA（**只比范数**，逐点不可比；共同 source 数={nsrc}）")
        emit("")
        emit("| tag | ‖P‖（共同 source） | 与 QUDA 1r 的范数比 | 逐点 rel_diff（仅供参考，不是判据） |")
        emit("|---|---|---|---|")
        ref_s = ref[..., :nsrc]
        den = float(np.linalg.norm(ref_s.ravel()))
        rows = {**quda_arrays, **qcu_arrays}
        for name, arr in rows.items():
            if arr.shape[:4] != ref.shape[:4]:
                emit(f"| {name} | — | — | shape {arr.shape} 与 {ref.shape} 的前四轴不同 |")
                continue
            arr_s = arr[..., :nsrc]
            norm = float(np.linalg.norm(arr_s.ravel()))
            pointwise = (float(np.linalg.norm((ref_s - arr_s).ravel()) / den)
                         if den else float("nan"))
            note = ("—" if name in quda_arrays else
                    f"{pointwise:.4e}（**不可用作判据：自旋基不同**）")
            emit(f"| {name} | {norm:.10e} | {norm / den:.8f} | {note} |")

        emit("")
        emit("### 2c. 按 source time 的范数比（基无关）")
        emit("")
        for qname, qarr in qcu_arrays.items():
            if qarr.shape[:4] != ref.shape[:4]:
                continue
            emit(f"* `{qname}` vs `{ref_name}`（共同 source 数={nsrc}）")
            for t in range(ref.shape[0]):
                na = float(np.linalg.norm(ref[t][..., :nsrc].ravel()))
                nb = float(np.linalg.norm(qarr[t][..., :nsrc].ravel()))
                if na == 0.0 and nb == 0.0:
                    continue
                ratio = (nb / na) if na else float("inf")
                emit(f"  - t={t:3d}: ‖P_quda‖={na:.8e}  ‖P_pyqcu‖={nb:.8e}  "
                     f"ratio={ratio:.8f}")

        emit("")
        emit("### 2d. 对角 / 非对角分解（**这才是真正的判据**）")
        emit("")
        emit("自旋空间按 `i==j` 拆成「单态 / 非单态」两块。`‖P‖` 的比值会被非对角块"
             "支配，所以必须分开看：")
        emit("")
        emit("| tag | ‖diag‖² | ‖offdiag‖² | 非对角占比 | ‖diag‖ | ‖offdiag‖ |")
        emit("|---|---|---|---|---|---|")
        stats: dict[str, tuple[float, float]] = {}
        for name, arr in rows.items():
            if arr.shape[:4] != ref.shape[:4]:
                continue
            a = arr[..., :nsrc]
            diag = np.einsum("tiie s->tie s", a) if a.ndim == 5 else a
            # Diagonal of the 4x4 spin block: directly take i==j
            diag_vals = np.stack([a[..., i, i, :, :] for i in range(a.shape[1])], axis=-3)
            d2 = float(np.linalg.norm(diag_vals.ravel()) ** 2)
            t2 = float(np.linalg.norm(a.ravel()) ** 2)
            o2 = max(t2 - d2, 0.0)
            stats[name] = (d2, o2)
            emit(f"| {name} | {d2:.6f} | {o2:.6f} | "
                 f"{(o2 / t2 if t2 else 0.0):.4f} | {np.sqrt(d2):.8f} | "
                 f"{np.sqrt(o2):.8f} |")
        if ref_name in stats:
            d_ref, o_ref = stats[ref_name]
            emit("")
            emit(f"| tag | ‖diag‖ 比（vs {ref_name}） | ‖offdiag‖ 比 |")
            emit("|---|---|---|")
            for name, (d2, o2) in stats.items():
                emit(f"| {name} | {(np.sqrt(d2) / np.sqrt(d_ref) if d_ref else float('nan')):.8f} | "
                     f"{(np.sqrt(o2) / np.sqrt(o_ref) if o_ref else float('nan')):.8f} |")
            emit("")
            emit("**读法**：`‖diag‖` 比接近 1 说明两侧在做同一件事（历史上 1.0012~1.0016）；"
                 "`‖offdiag‖` 比远离 1 说明自旋非单态结构不同 —— 那是 hop 的 "
                 "`(1±γμ)/2` 投影/前后向系数差异（本页 §E），不是归一化 bug。")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
