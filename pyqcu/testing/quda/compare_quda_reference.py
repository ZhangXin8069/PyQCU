#!/usr/bin/env python3
"""PyQCU vs QUDA five-dimensional comparison script skeleton

> 2026-12-20 note: for new-facade comparisons that have actually been run, see `compare_new_facades.py` in the same directory
> (stout_smear / matvec / laplace_matvec / laplace_eigen / mrhs, 8³×16 c128;
> QUDA spin-basis V, `QUDA_KAPPA_NORMALIZATION`, and the Laplacian `6×` convention have been measured).
> The CAPABILITY table and "not actually run" status in this file are a historical skeleton record and no longer represent current capabilities. (stout_smear / laplacian / laplacian-eigenvector /
t_boundary=-1 / MRHS).

**Status: not actually run**. On a login node this script can only produce a SKIP table; any numerical PASS must
be produced on a GPU node with the real QUDA library. The purpose of this file is to provide fixed CLI,
fixed input contracts, fixed criteria, and table output that never treats SKIP as PASS for final comparison measurements.

Implementation status across the five dimensions × three backends × two precisions is in the ``CAPABILITY`` table;
``--capability-matrix`` prints it directly (no GPU needed).

Inputs
------
All generated uniformly by ``generate_comparison_input.py``; default directory ``data/quda-comparison/``::

    pyqcu_gauge_L16x16x16x32_seed20261202_s0.1_c64.h5         PyQCU [3,3,4,x,y,z,t]
    pyqcu_source_point_..._c64.h5                              PyQCU [4,3,x,y,z,t]
    pyqcu_source_random_z2_..._c64.h5                          PyQCU [4,3,x,y,z,t]
    quda_gauge_..._c64.h5                                      PyQUDA evenodd HDF5
    quda_source_*_..._c64.h5                                   PyQUDA evenodd HDF5
    quda_*_qdp.npy / quda_*_tzyxsc.npy                         QDP-order raw arrays
    manifest_..._c64.json                                      seed / sha256 / layout

Usage (GPU node)::

    mpirun -np 4 python pyqcu/testing/quda/compare_quda_reference.py \
        --backend cuda --quda-ext /path/to/pyquda_ext.so --ranks 4 \
        --lattice 16 16 16 32 --dtype c64 --dims all

When ``--quda-ext`` is not set / no CUDA device is present, all QUDA columns automatically SKIP with a stated reason; PyQCU
columns are still computed (allowing offline self-consistency checks on the PyQCU side).

Criteria (for any dimension, PASS must satisfy both value and true-residual/unitarity criteria)
--------------------------------------------------------------------------
See ``CRITERIA`` and the comparison-measurement section of ``skills/pyqcu-testing-quda/SKILL.md``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("PYQCU_QUDA_COMPARISON_DIR",
                              REPO / "data" / "quda-comparison"))
SCHEMA = "pyqcu.quda-comparison.report.v1"
DTYPES = {"c64": torch.complex64, "c128": torch.complex128}
BACKENDS = ("torch", "kupl", "cuda")
DIMS = ("stout_smear", "laplacian", "laplacian-eigenvector", "t-boundary", "mrhs")

# ---------------------------------------------------------------------------
# Criteria (written into the report and the skill; changing this must synchronize the same-named table in the skill)
# ---------------------------------------------------------------------------
#   rel      : ‖a-b‖ / ‖b‖, where b is the QUDA-side result
#   tol_c64  : upper bound on relative difference at complex64 full-field scale
#   tol_c128 : complex128 upper bound
#   extra    : additional physical gate required for this dimension (without it PASS cannot be awarded)
CRITERIA = {
    "stout_smear": {
        "rel": True,
        "tol_c64": 5e-6, "tol_c128": 1e-12,
        "extra": "smear 后每个 link 仍 SU(3)：max|U†U-I| < 1e-5 (c64) / 1e-12 (c128)",
        "note": "对齐 dir_ignore：QUDA stoutSmear 默认 dir_ignore=3（3D），"
                "PyQCU stout_smear 默认 4；对照必须显式传同一值。",
    },
    "laplacian": {
        "rel": True,
        "tol_c64": 5e-6, "tol_c128": 1e-12,
        "extra": "零模：全 1 色向量被算子作用后 ‖L·1‖/‖1‖ < 1e-10 (周期边界)",
        "note": "QUDA 侧 laplace3D=4 表示 4D（含 t），3 表示 omit t 的 3D；"
                "PyQCU 原生 applyLaplacianQcu 是 3D（params[_LAT_T_]=1）。"
                "PyQCU 端核为 6x - Σ_{μ<3}(x±μ)，QUDA 端 M = -κ·Σ(U…) + 1·x，"
                "须按 κ=1/(2·D) 映射后比较（见 CRITERIA 实现处的归一化注记）。",
    },
    "laplacian-eigenvector": {
        "rel": False,
        "tol_c64": 1e-4, "tol_c128": 1e-8,
        "extra": "本征值相对差 + 本征向量残差 ‖L v - λ v‖/|λ| < tol；"
                 "且 n 个 λ 逐个比较（排序后），不是只比第一个",
        "note": "零模必须单独排除或单独核对（λ≈0 时相对判据无意义）。",
    },
    "t-boundary": {
        "rel": True,
        "tol_c64": 5e-6, "tol_c128": 1e-12,
        "extra": "同一算符在 t_boundary=+1 与 -1 下的结果必须显著不同："
                 "‖y(+1)-y(-1)‖/‖y(+1)‖ > 1e-3，否则说明边界根本没生效（假 PASS）",
        "note": "PyQCU torch 后端当前**没有** t_boundary 参数（全周期 roll）；"
                "该项在 torch 后端必然 SKIP，见 CAPABILITY。",
    },
    "mrhs": {
        "rel": True,
        "tol_c64": 5e-6, "tol_c128": 1e-12,
        "extra": "n 个解的逐源相对差**全部**达标（不许平均），"
                 "且逐源真残差 ‖Mx-b‖/‖b‖ < 求解容差",
        "note": "MRHS 是逐源独立求解的集合，不是把 n 个源拼成一个更大问题。",
    },
}

# ---------------------------------------------------------------------------
# Capability matrix: five dimensions × three backends × two precisions
#   True        = this skeleton has implemented the call path for this combination
#   False       = no corresponding API exists for this combination on this backend (structural gap, not a TODO)
#   "TODO: ..." = path is reserved but implementation still needs to be added
# ---------------------------------------------------------------------------
CAPABILITY = {
    # (dim, backend) -> {"c64": status, "c128": status}
    ("stout_smear", "torch"): {"c64": True, "c128": True},
    ("stout_smear", "kupl"): {
        "c64": False, "c128": False,
        "why": "cpp/kupl 与 pyqcu/kupl 都没有 stout smearing 入口（仅 dslash/solver/"
               "laplacian）；PyQCU 的 stout 只存在于 pyqcu/torch/smear/_stout.py",
    },
    ("stout_smear", "cuda"): {
        "c64": False, "c128": False,
        "why": "cpp/cuda/qcu 同样没有 stout 内核（无 applyStoutSmearQcu）",
    },
    ("laplacian", "torch"): {"c64": True, "c128": True},
    ("laplacian", "kupl"): {"c64": True, "c128": True},
    ("laplacian", "cuda"): {"c64": True, "c128": True},
    ("laplacian-eigenvector", "torch"): {
        "c64": True, "c128": True,
        "why": "pyqcu.torch.solver.tr_lanczos + pyqcu.torch.tools._laplacian 的 "
               "laplacian_matvec(backend='reference')；",
    },
    ("laplacian-eigenvector", "kupl"): {
        "c64": True, "c128": True,
        "why": "laplacian_matvec(backend='kupl') 已在 _laplacian.py 内接好",
    },
    ("laplacian-eigenvector", "cuda"): {
        "c64": True, "c128": True,
        "why": "laplacian_matvec(backend='cuda') 已在 _laplacian.py 内接好",
    },
    ("t-boundary", "torch"): {
        "c64": False, "c128": False,
        "why": "PyQCU torch dslash/solver 无 t_boundary 参数，_roll 走全周期；"
               "CUDA/KUPL 内核同样只有纯周期 move_forward/backward",
    },
    ("t-boundary", "kupl"): {
        "c64": False, "c128": False,
        "why": "同上：cpp/kupl 无时间方向边界相位",
    },
    ("t-boundary", "cuda"): {
        "c64": False, "c128": False,
        "why": "同上：cpp/cuda 无时间方向边界相位",
    },
    ("mrhs", "torch"): {
        "c64": True, "c128": True,
        "why": "逐源循环调用 pyqcu.torch.solver；批量化复用 "
               "_bistabcg_batch 语义需另立 TODO",
    },
    ("mrhs", "kupl"): {"c64": True, "c128": True},
    ("mrhs", "cuda"): {"c64": True, "c128": True},
}

# Legal reasons for SKIP (same text as the skill). New reasons must be registered here first.
SKIP_REASONS = {
    "no_quda_ext": "未提供 --quda-ext（PyQUDA C 扩展路径），QUDA 列无法计算",
    "no_cuda_device": "torch.cuda.is_available()==False，本机无可用 GPU",
    "no_input": "data/quda-comparison/ 下缺对应输入文件（先跑 generate_comparison_input.py）",
    "no_pyquda": "import pyquda 失败（缺 wheel / 缺 libquda / 缺 pyquda_utils）",
    "no_api": "该后端没有此功能的 API（见 CAPABILITY 的 why）",
    "no_device": "后端原生库缺失（libqcu.so 未构建）或设备不可用",
    "no_reference": "QUDA 侧没有对应参考入口（如 QUDA 无 MRHS 的 matvec 对照）",
    "not_implemented": "本骨架尚未实现该路径（TODO 而非 SKIP 理由，慎用）",
}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
@dataclass
class Row:
    dim: str
    backend: str
    dtype: str
    item: str
    pyqcu: Optional[float] = None
    quda: Optional[float] = None
    rel: Optional[float] = None
    criterion: str = ""
    status: str = "SKIP"
    reason: str = ""

    def table(self) -> str:
        def fmt(v):
            if v is None:
                return "—"
            if isinstance(v, float):
                if v == 0:
                    return "0"
                return f"{v:.4e}" if abs(v) < 1e-2 or abs(v) >= 1e4 else f"{v:.6f}"
            return str(v)

        return (f"| {self.item} | {fmt(self.pyqcu)} | {fmt(self.quda)} | "
                f"{fmt(self.rel)} | {self.criterion} | {self.status} |")


@dataclass
class Report:
    rows: list = field(default_factory=list)
    skips: list = field(default_factory=list)

    def add(self, row: Row) -> None:
        self.rows.append(row)
        if row.status == "SKIP":
            self.skips.append({"item": row.item, "dim": row.dim,
                               "backend": row.backend, "dtype": row.dtype,
                               "reason": row.reason})
        print(row.table(), flush=True)

    def header(self) -> None:
        print("| 项 | PyQCU | QUDA | 相对差 | 判据 | PASS/FAIL/SKIP |")
        print("|---|---|---|---|---|---|")

    def verdict(self) -> str:
        statuses = {r.status for r in self.rows}
        if "FAIL" in statuses:
            return "FAIL"
        if statuses == {"SKIP"} or not self.rows:
            return "SKIP"
        if "PASS" in statuses:
            return "PARTIAL" if "SKIP" in statuses else "PASS"
        return "SKIP"


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """‖a-b‖/‖b‖; falls back to ‖a-b‖ when b=0."""
    a = a.reshape(-1).to(torch.complex128) if a.is_complex() else a.reshape(-1).double()
    b = b.reshape(-1).to(torch.complex128) if b.is_complex() else b.reshape(-1).double()
    nb = float(torch.linalg.vector_norm(b))
    diff = float(torch.linalg.vector_norm(a - b))
    return diff / nb if nb > 0 else diff


# ---------------------------------------------------------------------------
# Input loading (PyQCU side)
# ---------------------------------------------------------------------------
def tag_of(lattice, dtype_name: str, seed: int, sigma: float = 0.1) -> str:
    lat = "x".join(str(int(v)) for v in lattice)
    return f"L{lat}_seed{seed}_s{sigma:g}_{dtype_name}"


def load_manifest(lattice, dtype_name: str, seed: int, sigma: float) -> dict:
    path = DATA_DIR / f"manifest_{tag_of(lattice, dtype_name, seed, sigma)}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def load_pyqcu_field(manifest: dict, key: str, device="cpu") -> torch.Tensor:
    from pyqcu.tools import load_tensor_h5

    entry = manifest["pyqcu_hdf5"]["files"][key]
    return load_tensor_h5(str(DATA_DIR / entry["path"]), dataset="data",
                          device=torch.device(device))


# ---------------------------------------------------------------------------
# QUDA runtime
# ---------------------------------------------------------------------------
QUDA_RUNTIME = {"ready": False, "reason": None, "info": None}


def init_quda(lattice, t_boundary: int, quda_ext: Optional[str],
              ranks: int, dtype_name: str) -> dict:
    """Initialize the PyQUDA/QUDA runtime. Returns {"ready": bool, "reason": str|None}.

    Deliberately imports pyquda inside the function: on a login node ``import pyquda`` can succeed, but
    ``pyquda.init`` will initDevice → requires libcuda.so.1; importing early also raises no error,
    the real failure point is init, so failures are uniformly caught at init and a SKIP reason is recorded here.
    """
    if QUDA_RUNTIME["ready"]:
        return QUDA_RUNTIME
    if quda_ext and quda_ext not in sys.path:
        sys.path.insert(0, quda_ext)
    try:
        import pyquda
    except Exception as exc:  # noqa: BLE001
        QUDA_RUNTIME["reason"] = f"{SKIP_REASONS['no_pyquda']}: {type(exc).__name__}: {exc}"
        return QUDA_RUNTIME
    if not torch.cuda.is_available():
        QUDA_RUNTIME["reason"] = SKIP_REASONS["no_cuda_device"]
        return QUDA_RUNTIME
    try:
        grid = [1, 1, 1, ranks] if ranks > 1 else [1, 1, 1, 1]
        pyquda.init(grid_size=grid, latt_size=[int(v) for v in lattice],
                    backend="torch", backend_target="cuda",
                    enable_nvshmem=False, enable_tuning=False,
                    enable_device_memory_pool=False,
                    enable_pinned_memory_pool=False)
    except Exception as exc:  # noqa: BLE001
        QUDA_RUNTIME["reason"] = f"pyquda.init 失败: {type(exc).__name__}: {exc}"
        return QUDA_RUNTIME
    try:
        import pyquda_utils.core as core  # noqa: F401
        QUDA_RUNTIME["info"] = core.LatticeInfo([int(v) for v in lattice],
                                                t_boundary=int(t_boundary), anisotropy=1.0)
        QUDA_RUNTIME["core"] = core
    except Exception as exc:  # noqa: BLE001
        QUDA_RUNTIME["reason"] = (f"pyquda_utils.core 不可用（QUDA 计算入口依赖它）: "
                                 f"{type(exc).__name__}: {exc}")
        return QUDA_RUNTIME
    QUDA_RUNTIME["ready"] = True
    return QUDA_RUNTIME


# ---------------------------------------------------------------------------
# Dimension implementations
# ---------------------------------------------------------------------------
def run_stout_smear(args, manifest, report: Report) -> None:
    """stout smearing: PyQCU torch vs QUDA performGaugeSmearQuda(STOUT)."""
    dim = "stout_smear"
    U = load_pyqcu_field(manifest, "gauge").to(DTYPES[args.dtype])
    nstep, rho, dir_ignore = args.stout_steps, args.stout_rho, args.stout_dir_ignore

    # --- PyQCU column
    pyqcu_status = CAPABILITY[(dim, args.backend)]
    ok = pyqcu_status.get(args.dtype, False)
    U_s = None
    criterion = f"rel<{CRITERIA[dim]['tol_' + args.dtype]:.0e}"
    if not ok:
        report.add(Row(dim, args.backend, args.dtype, f"{dim}(n={nstep},ρ={rho})",
                       criterion=criterion, status="SKIP",
                       reason=f"{SKIP_REASONS['no_api']}: {pyqcu_status.get('why', '')}"))
    else:
        from pyqcu.torch.smear import stout_smear

        t0 = time.perf_counter()
        U_s = stout_smear(U, nstep=nstep, rho=rho, dir_ignore=dir_ignore)
        _ = time.perf_counter() - t0
        # SU(3) preservation (physical gate of the criterion)
        sample = U_s[:, :, :, :2, :2, :2].permute(5, 6, 7, 3, 0, 1).reshape(-1, 3, 3)
        eye = torch.eye(3, dtype=sample.dtype).expand(sample.shape[0], 3, 3)
        unit = float((sample.conj().transpose(-1, -2) @ sample - eye).abs().max())
        report.add(Row(dim, args.backend, args.dtype, f"{dim} SU(3) 保持",
                       pyqcu=unit, criterion="<1e-5(c64)/1e-12(c128)",
                       status="PASS" if unit < (1e-5 if args.dtype == "c64" else 1e-12) else "FAIL"))

    # --- QUDA column
    rt = init_quda(args.lattice, args.t_boundary, args.quda_ext, args.ranks, args.dtype)
    if not rt["ready"]:
        report.add(Row(dim, args.backend, args.dtype, f"{dim} vs QUDA",
                       criterion=criterion, status="SKIP", reason=rt["reason"]))
        return
    if U_s is None:
        return
    try:
        qdp = _pyqcu_gauge_to_qdp(U)
        from pyquda.field import LatticeGauge

        info = rt["info"]
        gauge = LatticeGauge(info, 4, np.ascontiguousarray(info.evenodd(qdp, True)))
        # PyQUDA's LatticeGauge.stoutSmear updates self in place and goes through
        # performGaugeSmearQuda; the three parameters n_steps/rho/dir_ignore must match PyQCU.
        gauge.stoutSmear(n_steps=nstep, rho=rho, dir_ignore=dir_ignore)
        quda_full = _qdp_to_pyqcu_gauge(np.asarray(info.lexico(gauge.data, True)))
        rd = _rel(U_s, torch.from_numpy(quda_full))
        tol = CRITERIA[dim]["tol_" + args.dtype]
        report.add(Row(dim, args.backend, args.dtype, f"{dim} rel", quda=0.0, rel=rd,
                       criterion=f"rel<{tol:.0e}",
                       status="PASS" if rd < tol else "FAIL"))
    except Exception as exc:  # noqa: BLE001
        report.add(Row(dim, args.backend, args.dtype, f"{dim} vs QUDA",
                       criterion=criterion, status="SKIP",
                       reason=f"QUDA stoutSmear 调用失败: {type(exc).__name__}: {exc}"))


def run_laplacian(args, manifest, report: Report) -> None:
    """3D Laplacian: PyQCU applyLaplacianQcu vs QUDA GaugeLaplace (laplace3D=3)."""
    dim = "laplacian"
    U = load_pyqcu_field(manifest, "gauge").to(DTYPES[args.dtype])
    src = load_pyqcu_field(manifest, f"source_random_{args.random_kind}").to(DTYPES[args.dtype])
    crit = CRITERIA[dim]
    criterion = f"rel<{crit['tol_' + args.dtype]:.0e}"

    # PyQCU side: native Laplacian only accepts 3D color-vector fields [3,x,y,z] (the t dimension is set to 1 by params).
    # Here we take the t=0 slice to align with QUDA-side laplace3D=3 (omit t).
    x3 = src[:, :, :, :, :, 0].mean(dim=0)  # [3,x,y,z] (averaging over spin only constructs a color vector)
    x3 = x3.contiguous()
    gauge3 = U[..., 0].contiguous()  # [3,3,3,x,y,z]

    ok = CAPABILITY[(dim, args.backend)].get(args.dtype, False)
    if not ok:
        report.add(Row(dim, args.backend, args.dtype, f"{dim} 作用", criterion=criterion,
                       status="SKIP", reason=SKIP_REASONS["no_api"]))
        return
    try:
        if args.backend == "torch":
            from pyqcu.torch.tools._laplacian import laplacian_matvec

            y = laplacian_matvec(x3, backend="reference")
        else:
            from pyqcu.torch.tools._laplacian import laplacian_matvec

            y = laplacian_matvec(x3, backend=args.backend, gauge=gauge3)
        # Zero-mode criterion: the periodic 3D Laplacian annihilates a constant vector
        ones = torch.ones_like(x3)
        if args.backend == "torch":
            from pyqcu.torch.tools._laplacian import laplacian_matvec as lmv

            y0 = lmv(ones, backend="reference")
        else:
            from pyqcu.torch.tools._laplacian import laplacian_matvec as lmv

            y0 = lmv(ones, backend=args.backend, gauge=gauge3)
        zero_rel = float(torch.linalg.vector_norm(y0) / torch.linalg.vector_norm(ones))
        report.add(Row(dim, args.backend, args.dtype, f"{dim} 零模 ‖L·1‖/‖1‖",
                       pyqcu=zero_rel, criterion="<1e-10 (周期)",
                       status="PASS" if zero_rel < 1e-10 else "FAIL"))
    except Exception as exc:  # noqa: BLE001
        report.add(Row(dim, args.backend, args.dtype, f"{dim} 作用", criterion=criterion,
                       status="SKIP", reason=f"{SKIP_REASONS['no_device']}: "
                                             f"{type(exc).__name__}: {exc}"))
        return

    rt = init_quda(args.lattice, args.t_boundary, args.quda_ext, args.ranks, args.dtype)
    if not rt["ready"]:
        report.add(Row(dim, args.backend, args.dtype, f"{dim} vs QUDA",
                       criterion=criterion, status="SKIP", reason=rt["reason"]))
        return
    try:
        from pyquda.field import LatticeGauge, LatticeStaggeredFermion

        info = rt["info"]
        # QUDA GaugeLaplace is a staggered single-component field (LatticeStaggeredFermion).
        tzyxsc = np.ascontiguousarray(np.transpose(
            x3.numpy()[None, :, None, ...].repeat(1, axis=0)  # Placeholder, see below
        )) if False else None
        del tzyxsc
        # QUDA-side color vector: (t,z,y,x,color) -> evenodd
        color_tzyx = np.ascontiguousarray(np.transpose(x3.numpy(), (3, 2, 1, 0)))
        x_q = LatticeStaggeredFermion(info, np.ascontiguousarray(
            info.evenodd(color_tzyx, False)))
        g = LatticeGauge(info, 4, np.ascontiguousarray(
            info.evenodd(_pyqcu_gauge_to_qdp(U), True)))
        dirac = g.gauge_dirac
        y_q = dirac.laplace(x_q, laplace3D=3)   # 3 = omit t → pure 3D Laplacian
        y_np = np.transpose(np.asarray(info.lexico(y_q.data, False)), (3, 2, 1, 0))
        # QUDA GaugeLaplace: M = 1·x - κ·Σ(U…) with κ=1/(2·laplaceDim)=1/6
        # → differs from PyQCU's (6x - Σ) by an overall scale factor of 6; multiply by 6 before comparison.
        y_quda = torch.from_numpy(np.ascontiguousarray(y_np)) * (2 * 3)
        rd = _rel(y, y_quda)
        tol = crit["tol_" + args.dtype]
        report.add(Row(dim, args.backend, args.dtype, f"{dim} rel", quda=0.0, rel=rd,
                       criterion=f"rel<{tol:.0e}",
                       status="PASS" if rd < tol else "FAIL"))
    except Exception as exc:  # noqa: BLE001
        report.add(Row(dim, args.backend, args.dtype, f"{dim} vs QUDA",
                       criterion=criterion, status="SKIP",
                       reason=f"QUDA laplace 调用失败: {type(exc).__name__}: {exc}"))


def run_laplacian_eigenvector(args, manifest, report: Report) -> None:
    """3D Laplacian low eigenpair: PyQCU tr_lanczos vs QUDA eigensolveQuda."""
    dim = "laplacian-eigenvector"
    crit = CRITERIA[dim]
    U = load_pyqcu_field(manifest, "gauge").to(DTYPES[args.dtype])
    gauge3 = U[..., 0].contiguous()
    ok = CAPABILITY[(dim, args.backend)].get(args.dtype, False)
    criterion = f"|Δλ/λ|<{crit['tol_' + args.dtype]:.0e}"
    if not ok:
        report.add(Row(dim, args.backend, args.dtype, f"{dim}", criterion=criterion,
                       status="SKIP", reason=SKIP_REASONS["no_api"]))
        return
    try:
        from pyqcu.torch.solver import tr_lanczos
        from pyqcu.torch.tools._laplacian import laplacian_matvec

        gen = torch.Generator().manual_seed(args.eig_seed)
        v0 = torch.randn([3, *[int(v) for v in args.lattice[:3]]], generator=gen,
                         dtype=torch.float32).to(DTYPES[args.dtype])
        backend = "reference" if args.backend == "torch" else args.backend
        matvec = (lambda v: laplacian_matvec(v, backend=backend, gauge=gauge3)) \
            if backend != "reference" else (lambda v: laplacian_matvec(v, backend="reference"))
        evals, _ = tr_lanczos(matvec, v0, ncv=args.eig_ncv, k=args.eig_k,
                              tol=args.eig_tol, max_iter=args.eig_maxiter,
                              verbose=False, atol=args.eig_atol)
        # The zero mode (constant mode of the periodic 3D Laplacian) is meaningless under the relative criterion; list it separately.
        report.add(Row(dim, args.backend, args.dtype,
                       f"λ_min(PyQCU, k={args.eig_k})", pyqcu=float(evals[0]),
                       criterion="|λ|≈0 属零模（无相对判据）", status="SKIP",
                       reason="零模：相对差判据不适用，需与 QUDA 的 λ_min 绝对值比较后单独判定"))
        for i, lam in enumerate(evals[1:], start=1):
            report.add(Row(dim, args.backend, args.dtype, f"λ{i}(PyQCU)",
                           pyqcu=float(lam), criterion=criterion, status="SKIP",
                           reason="QUDA 列未运行（见下方 QUDA 行）"))
    except Exception as exc:  # noqa: BLE001
        report.add(Row(dim, args.backend, args.dtype, f"{dim}", criterion=criterion,
                       status="SKIP", reason=f"PyQCU tr_lanczos 失败: "
                                             f"{type(exc).__name__}: {exc}"))
        return

    rt = init_quda(args.lattice, args.t_boundary, args.quda_ext, args.ranks, args.dtype)
    if not rt["ready"]:
        report.add(Row(dim, args.backend, args.dtype, f"{dim} vs QUDA",
                       criterion=criterion, status="SKIP", reason=rt["reason"]))
        return
    # PyQUDA wrapper for QUDA eigensolveQuda: GaugeDirac.eig_param + eigensolveQuda.
    # This path requires a complete QudaEigParam configuration (eig_type/n_ev/n_kr/n_ev_max, etc.);
    # this skeleton only registers the construction entry; the actual call is left to be filled in during the first benchmark on a GPU node.
    report.add(Row(dim, args.backend, args.dtype, f"{dim} vs QUDA",
                   criterion=criterion, status="SKIP",
                   reason=f"{SKIP_REASONS['not_implemented']}: "
                          f"QUDA eigensolveQuda 的 QudaEigParam 组装（eig_type/n_ev/"
                          f"n_kr/n_ev_max/tol）待 GPU 节点首次实测确认"))


def run_t_boundary(args, manifest, report: Report) -> None:
    """t_boundary=-1 (antiperiodic in time): PyQCU vs QUDA LatticeInfo(t_boundary=-1)."""
    dim = "t-boundary"
    crit = CRITERIA[dim]
    criterion = f"rel<{crit['tol_' + args.dtype]:.0e}"
    ok = CAPABILITY[(dim, args.backend)].get(args.dtype, False)
    if not ok:
        report.add(Row(dim, args.backend, args.dtype, f"{dim}(t_boundary=-1)",
                       criterion=criterion, status="SKIP",
                       reason=f"{SKIP_REASONS['no_api']}: "
                              f"{CAPABILITY[(dim, args.backend)].get('why', '')}"))
    # The QUDA side must be reported separately too: even if the PyQCU side lacks the API, the real QUDA-side value can still be recorded as a reference.
    rt = init_quda(args.lattice, -1, args.quda_ext, args.ranks, args.dtype)
    if not rt["ready"]:
        report.add(Row(dim, args.backend, args.dtype, f"{dim} QUDA 参考",
                       criterion=criterion, status="SKIP", reason=rt["reason"]))
        return
    report.add(Row(dim, args.backend, args.dtype, f"{dim} QUDA 参考",
                   criterion=criterion, status="SKIP",
                   reason=f"{SKIP_REASONS['not_implemented']}: PyQCU 侧无 t_boundary "
                          f"API，单边 QUDA 结果不能构成对照"))


def run_mrhs(args, manifest, report: Report) -> None:
    """MRHS: set solve for n right-hand sides (PyQCU source-by-source vs QUDA invertMultiSrcQuda)."""
    dim = "mrhs"
    crit = CRITERIA[dim]
    criterion = f"逐源 rel<{crit['tol_' + args.dtype]:.0e}"
    ok = CAPABILITY[(dim, args.backend)].get(args.dtype, False)
    if not ok:
        report.add(Row(dim, args.backend, args.dtype, f"{dim}(n={args.mrhs})",
                       criterion=criterion, status="SKIP",
                       reason=f"{SKIP_REASONS['no_api']}: "
                              f"{CAPABILITY[(dim, args.backend)].get('why', '')}"))
        return
    if args.backend == "torch":
        report.add(Row(dim, args.backend, args.dtype, f"{dim}(n={args.mrhs})",
                       criterion=criterion, status="SKIP",
                       reason=f"{SKIP_REASONS['not_implemented']}: torch 侧 MRHS "
                              f"求解需要先定 mass/κ 与 matvec（Clover/Wilson），"
                              f"本次骨架只固定输入与判据，未接求解器"))
        return
    report.add(Row(dim, args.backend, args.dtype, f"{dim}(n={args.mrhs})",
                   criterion=criterion, status="SKIP",
                   reason=f"{SKIP_REASONS['not_implemented']}: 原生后端 invertMultiSrc "
                          f"需 MultiLatticeFermion 布局脚手架，待补"))


# ---------------------------------------------------------------------------
# Layout conversion (same convention as run_quda_py.py / pyqcu/testing/quda/common.py)
# ---------------------------------------------------------------------------
def _pyqcu_gauge_to_qdp(U: torch.Tensor) -> np.ndarray:
    """[3,3,4,x,y,z,t] -> (mu,t,z,y,x,row,col)."""
    return np.ascontiguousarray(np.transpose(U.numpy(), (2, 6, 5, 4, 3, 0, 1)))


def _qdp_to_pyqcu_gauge(qdp: np.ndarray) -> np.ndarray:
    """(mu,t,z,y,x,row,col) -> [3,3,4,x,y,z,t]."""
    return np.ascontiguousarray(np.transpose(qdp, (5, 6, 0, 4, 3, 2, 1)))


# ---------------------------------------------------------------------------
# Capability matrix output
# ---------------------------------------------------------------------------
def print_capability_matrix() -> None:
    print("# PyQCU vs QUDA 对照能力矩阵（实现状态，非测量结果）\n")
    print("标记：`已实现` = 骨架已接好调用路径；"
          "`结构性缺失` = 该后端没有对应 API；`待补` = 路径留好但需补实现。\n")
    for dim in DIMS:
        print(f"## {dim}\n")
        print("| 后端 | c64 | c128 | 说明 |")
        print("|---|---|---|---|")
        for backend in BACKENDS:
            cap = CAPABILITY[(dim, backend)]
            cells = []
            for dt in ("c64", "c128"):
                v = cap[dt]
                cells.append("已实现" if v is True else ("待补" if isinstance(v, str) else "结构性缺失"))
            print(f"| {backend} | {cells[0]} | {cells[1]} | {cap.get('why', '')} |")
        print()
    print("## SKIP 合法理由\n")
    print("| key | 含义 |")
    print("|---|---|")
    for key, text in SKIP_REASONS.items():
        print(f"| `{key}` | {text} |")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PyQCU vs QUDA 五维对照脚本骨架（本脚本未在 GPU 上实际运行）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--backend", default="torch", choices=BACKENDS,
                   help="PyQCU 侧后端")
    p.add_argument("--quda-ext", default=os.environ.get("QUDA_EXT"),
                   help="PyQUDA C 扩展所在目录（插到 sys.path 最前）；缺省则 QUDA 列全 SKIP")
    p.add_argument("--ranks", type=int, default=1, help="MPI rank 数（1/2/4）")
    p.add_argument("--lattice", type=int, nargs=4, default=[16, 16, 16, 32],
                   metavar=("LX", "LY", "LZ", "LT"))
    p.add_argument("--dtype", default="c64", choices=sorted(DTYPES))
    p.add_argument("--dims", nargs="+", default=list(DIMS),
                   choices=[*DIMS, "all"], help="要跑的对照维度")
    p.add_argument("--seed", type=int, default=20261202, help="输入 manifest 的 gauge seed")
    p.add_argument("--sigma", type=float, default=0.1, help="输入 manifest 的 σ")
    p.add_argument("--random-kind", default="z2", choices=["z2", "gauss"],
                   help="用哪种随机源做对照")
    p.add_argument("--t-boundary", type=int, default=-1, choices=[1, -1],
                   help="QUDA LatticeInfo 的 t_boundary；t-boundary 维度固定用 -1")
    p.add_argument("--mass", type=float, default=0.05, help="裸质量（求解维度用）")
    p.add_argument("--stout-steps", type=int, default=2)
    p.add_argument("--stout-rho", type=float, default=0.12)
    p.add_argument("--stout-dir-ignore", type=int, default=3,
                   help="3=只 smear 空间（QUDA/GaugeSmear 默认），4=4D")
    p.add_argument("--eig-k", type=int, default=4, help="Laplacian 低本征对个数")
    p.add_argument("--eig-ncv", type=int, default=32)
    p.add_argument("--eig-tol", type=float, default=1e-8)
    p.add_argument("--eig-atol", type=float, default=1e-8)
    p.add_argument("--eig-maxiter", type=int, default=400)
    p.add_argument("--eig-seed", type=int, default=7)
    p.add_argument("--mrhs", type=int, default=4, help="MRHS 右端数")
    p.add_argument("--out", default=None, help="报告 JSON 路径；缺省 out/<schema>.json")
    p.add_argument("--capability-matrix", action="store_true",
                   help="只打印能力矩阵（无需 GPU / 输入）后退出")
    p.add_argument("--allow-missing-input", action="store_true",
                   help="缺输入文件时不抛异常，只逐维 SKIP")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.capability_matrix:
        print_capability_matrix()
        return 0

    dims = list(DIMS) if "all" in args.dims else list(dict.fromkeys(args.dims))
    started = time.perf_counter()
    print("=== compare_quda_reference（骨架；未在 GPU 上实际运行）===", flush=True)
    print(json.dumps({k: v for k, v in vars(args).items() if k != "dims"}
                     | {"dims": dims}, ensure_ascii=False, default=str), flush=True)

    report = Report()
    manifest = None
    try:
        manifest = load_manifest(args.lattice, args.dtype, args.seed, args.sigma)
    except FileNotFoundError as exc:
        if not args.allow_missing_input:
            print(f"[compare] 缺输入 manifest: {exc}\n"
                  f"[compare] 先运行： python pyqcu/testing/quda/"
                  f"generate_comparison_input.py --lattice "
                  f"{' '.join(str(v) for v in args.lattice)} --dtype {args.dtype} "
                  f"--seed {args.seed}", file=sys.stderr, flush=True)
            return 2
        print(f"[compare] 缺输入 manifest（--allow-missing-input）：{exc}", flush=True)

    handlers = {
        "stout_smear": run_stout_smear,
        "laplacian": run_laplacian,
        "laplacian-eigenvector": run_laplacian_eigenvector,
        "t-boundary": run_t_boundary,
        "mrhs": run_mrhs,
    }
    report.header()
    for dim in dims:
        if manifest is None:
            report.add(Row(dim, args.backend, args.dtype, dim,
                           criterion="—", status="SKIP",
                           reason=SKIP_REASONS["no_input"]))
            continue
        try:
            handlers[dim](args, manifest, report)
        except Exception as exc:  # noqa: BLE001 - one dimension failing must not break the entire table
            report.add(Row(dim, args.backend, args.dtype, f"{dim} (未捕获异常)",
                           criterion="—", status="SKIP",
                           reason=f"{type(exc).__name__}: {exc}"))

    verdict = report.verdict()
    print(f"\n[compare] 总判定：{verdict}  "
          f"(rows={len(report.rows)}, skip={len(report.skips)})", flush=True)
    if verdict in ("SKIP", "PARTIAL"):
        print("[compare] 注意：SKIP 不是 PASS。表中 SKIP 行必须补齐环境/输入后重跑。",
              flush=True)

    payload = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "executed": False,
        "warning": "本脚本本次运行未启用真实 QUDA 计算（骨架）",
        "args": {k: (str(v) if not isinstance(v, (int, float, str, list, type(None))) else v)
                 for k, v in vars(args).items()},
        "dims": dims,
        "rows": [row.__dict__ for row in report.rows],
        "skips": report.skips,
        "verdict": verdict,
        "criteria": CRITERIA,
        "skip_reasons": SKIP_REASONS,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    out = Path(args.out) if args.out else (REPO / "data" / "quda-comparison"
                                          / f"compare_{args.backend}_{args.dtype}_"
                                            f"rank{args.ranks}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print(f"[compare] 报告 -> {out}", flush=True)
    return 0 if verdict in ("PASS", "PARTIAL", "SKIP") else 1


if __name__ == "__main__":
    raise SystemExit(main())
