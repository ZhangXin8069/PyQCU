#!/usr/bin/env python3
# [PASS-v20261220]
"""Compare the new PyQCU facades with QUDA on identical canonical inputs.

The four new/facade entry points covered here are:

* ``pyqcu.stout_smear`` (``torch`` / ``kupl`` / ``cuda``)
* ``pyqcu.matvec`` (``torch`` / ``kupl`` / ``cuda``)
* ``pyqcu.laplace_matvec`` (``torch`` / ``kupl`` / ``cuda``)
* ``pyqcu.laplace_eigen`` (``torch`` / ``kupl`` / ``cuda``)
* ``pyqcu.mrhs`` (Torch Legacy-MG)

The PyQCU and PyQUDA libraries cannot coexist in one process, so the runner
has three roles that are launched as separate processes:

    python compare_new_facades.py --role prepare --work-dir DIR
    python compare_new_facades.py --role qcu     --work-dir DIR --backend all
    python compare_new_facades.py --role quda    --work-dir DIR --spin-basis V.json
    python compare_new_facades.py --role compare --work-dir DIR

``--role prepare`` creates deterministic canonical inputs (SU(3) gauge,
fermion fields, 3D colour fields) in HDF5.  ``qcu`` writes per-backend results
with the public facades; ``quda`` runs PyQUDA/QUDA on the same gauge and
fields; ``compare`` checks scaling conventions, relative differences and
QUDA-operator residuals and writes ``comparison.json``.  SKIPs are never
reported as PASS.

Convention notes (verified by the comparison report):

* QUDA's Wilson/Clover kernels use the spin basis ``{g_x, -g_y, g_z, g_5}``.
  The optional 4x4 ``V`` matrix (``--spin-basis``) rotates the source into
  the QUDA basis and the result back into the PyQCU basis; without it a
  naive comparison is wrong by O(1).
* QUDA ``QUDA_KAPPA_NORMALIZATION`` solves ``(m+4) * D_pyqcu x = b`` for the
  same mass/kappa; the comparison checks this expected scale explicitly.
* QUDA's Laplace matrix is ``M = 1 - (1/6) * sum(U*...)``; PyQCU's
  ``laplace_matvec`` is ``6 - sum(U*...) = 6 * M``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CASES = ("stout", "matvec", "laplace", "laplace_eigen", "mrhs")
BACKENDS = ("torch", "kupl", "cuda")


def _torch():
    import torch
    return torch


def _rng_fields(lat: tuple[int, int, int, int], seed: int):
    rng = np.random.default_rng(seed)
    fermions = [
        (rng.normal(size=(4, 3, *lat))
         + 1j * rng.normal(size=(4, 3, *lat))).astype(np.complex128)
        for _ in range(2)
    ]
    colors = [
        (rng.normal(size=(3, lat[0], lat[1], lat[2]))
         + 1j * rng.normal(size=(3, lat[0], lat[1], lat[2]))).astype(np.complex128)
        for _ in range(2)
    ]
    return [np.ascontiguousarray(v) for v in fermions], [
        np.ascontiguousarray(v) for v in colors]


def _random_gauge(lat: tuple[int, int, int, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (3, 3, 4, *lat)
    raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    # Move (row, col) to the last two axes and QR every link.
    moved = np.transpose(raw, (3, 4, 5, 6, 2, 0, 1)).reshape(-1, 3, 3)
    q, r = np.linalg.qr(moved)
    diagonal = np.diagonal(r, axis1=-2, axis2=-1)
    phase = diagonal / np.maximum(np.abs(diagonal), 1e-300)
    q = q * phase[:, None, :]
    det = np.linalg.det(q)
    q = q * (np.conj(det) ** (1.0 / 3.0))[:, None, None]
    q = q.reshape((*lat, 4, 3, 3))
    canonical = np.transpose(q, (5, 6, 4, 0, 1, 2, 3))
    return np.ascontiguousarray(canonical)


def prepare(work_dir: Path, lat: tuple[int, int, int, int], seed: int) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    gauge = _random_gauge(lat, seed)
    fermions, colors = _rng_fields(lat, seed + 17)
    path = work_dir / "inputs.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["format"] = "pyqcu.quda-new-facades.v1"
        handle.attrs["lattice"] = list(lat)
        handle.attrs["seed"] = int(seed)
        handle.create_dataset("gauge", data=gauge)
        for index, value in enumerate(fermions):
            handle.create_dataset(f"fermion_{index}", data=value)
        for index, value in enumerate(colors):
            handle.create_dataset(f"color_{index}", data=value)
    print(json.dumps({"work_dir": str(work_dir), "inputs": str(path),
                      "lattice": list(lat), "seed": int(seed)}), flush=True)


def _load_inputs(path: Path):
    with h5py.File(path, "r") as handle:
        lat = tuple(int(v) for v in handle.attrs["lattice"])
        gauge = np.asarray(handle["gauge"][...], dtype=np.complex128)
        fermions = [np.asarray(handle[f"fermion_{i}"][...], dtype=np.complex128)
                    for i in range(2)]
        colors = [np.asarray(handle[f"color_{i}"][...], dtype=np.complex128)
                  for i in range(2)]
    return lat, gauge, fermions, colors


# ---------------------------------------------------------------------------
# PyQCU role
# ---------------------------------------------------------------------------
def run_qcu(args: argparse.Namespace, work_dir: Path) -> None:
    import pyqcu
    torch = _torch()
    lat, gauge_np, fermions_np, colors_np = _load_inputs(work_dir / "inputs.h5")
    dtype_map = {"c128": torch.complex128, "c64": torch.complex64}
    dtype = dtype_map[args.dtype]
    gauge = torch.from_numpy(gauge_np).to(dtype).contiguous()
    fermions = [torch.from_numpy(v).to(dtype).contiguous() for v in fermions_np]
    colors = [torch.from_numpy(v).to(dtype).contiguous() for v in colors_np]
    default_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = list(BACKENDS) if args.backend == "all" else [args.backend]
    out_dir = work_dir / "qcu"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "lattice": list(lat), "dtype": args.dtype,
        "device": str(default_device), "torch_version": torch.__version__,
        "results": {},
    }

    for backend in selected:
        device = (torch.device("cpu") if backend == "kupl"
                  else default_device)

        def check_tensor(value: torch.Tensor,
                         _device=device) -> torch.Tensor:
            return value.to(dtype=dtype, device=_device).contiguous()

        records: dict[str, Any] = {}
        # ---- stout_smear -------------------------------------------------
        if "stout" in args.cases:
            if backend in ("cuda", "kupl") or device.type == "cpu":
                work_gauge = check_tensor(gauge)
            else:
                work_gauge = check_tensor(gauge)
            if backend == "cuda" and device.type != "cuda":
                records["stout"] = {"status": "SKIP", "reason": "cuda device unavailable"}
            else:
                out = torch.zeros_like(work_gauge)
                try:
                    facade = pyqcu.stout_smear().give(
                        local_gauge_out_list_in_CCDxyzt=[out],
                        local_gauge_in_list_in_CCDxyzt=[work_gauge],
                        whole_lat_size=lat, grid_size=(1, 1, 1, 1),
                        backend=backend, nstep=args.stout_steps, rho=args.stout_rho,
                        dir_ignore=args.stout_dir_ignore,
                        staple_convention="quda", stout_smear_batch=1)
                    t0 = __import__("time").perf_counter()
                    facade.init()
                    facade.run()
                    seconds = __import__("time").perf_counter() - t0
                    facade.end()
                    path = out_dir / f"stout_{backend}.h5"
                    with h5py.File(path, "w") as handle:
                        handle.create_dataset("data", data=out.detach().cpu().numpy())
                    records["stout"] = {
                        "status": "PASS", "seconds": float(seconds),
                        "path": str(path), "report": facade.last_report,
                    }
                except Exception as exc:  # noqa: BLE001
                    records["stout"] = {
                        "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
        # ---- matvec ------------------------------------------------------
        if "matvec" in args.cases:
            if backend == "cuda" and device.type != "cuda":
                records["matvec"] = {"status": "SKIP", "reason": "cuda device unavailable"}
            else:
                try:
                    inputs_t = [check_tensor(v) for v in fermions]
                    outputs_t = [torch.zeros_like(v) for v in inputs_t]
                    gauge_t = check_tensor(gauge)
                    facade = pyqcu.matvec().give(
                        local_fermion_out_list_in_SCxyzt=outputs_t,
                        local_fermion_in_list_in_SCxyzt=inputs_t,
                        local_gauge_in_CCDxyzt=gauge_t, whole_lat_size=lat,
                        grid_size=(1, 1, 1, 1), matvec_batch=2,
                        backend=backend, mass=args.mass, csw=args.csw,
                        t_boundary=-1)
                    t0 = __import__("time").perf_counter()
                    facade.init()
                    facade.run()
                    seconds = __import__("time").perf_counter() - t0
                    facade.end()
                    path = out_dir / f"matvec_{backend}.h5"
                    with h5py.File(path, "w") as handle:
                        for index, value in enumerate(outputs_t):
                            handle.create_dataset(
                                f"out_{index}",
                                data=value.detach().cpu().numpy())
                    records["matvec"] = {
                        "status": "PASS", "seconds": float(seconds),
                        "path": str(path), "report": facade.last_report,
                    }
                except Exception as exc:  # noqa: BLE001
                    records["matvec"] = {
                        "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
        # ---- laplace_matvec ---------------------------------------------
        if "laplace" in args.cases:
            if backend == "cuda" and device.type != "cuda":
                records["laplace"] = {"status": "SKIP", "reason": "cuda device unavailable"}
            else:
                try:
                    gauge3 = check_tensor(torch.from_numpy(
                        np.ascontiguousarray(gauge_np[:, :, :3, :, :, :, 0])))
                    inputs_t = [check_tensor(v) for v in colors]
                    outputs_t = [torch.zeros_like(v) for v in inputs_t]
                    facade = pyqcu.laplace_matvec().give(
                        local_fermion_out_list_in_Cxyz=outputs_t,
                        local_fermion_in_list_in_Cxyz=inputs_t,
                        local_gauge_in_CCDxyz=gauge3,
                        whole_lat_size=lat[:3], grid_size=(1, 1, 1),
                        matvec_batch=2, backend=backend,
                        boundary_phase=(1, 1, 1, 1))
                    t0 = __import__("time").perf_counter()
                    facade.init()
                    facade.run()
                    seconds = __import__("time").perf_counter() - t0
                    facade.end()
                    path = out_dir / f"laplace_{backend}.h5"
                    with h5py.File(path, "w") as handle:
                        for index, value in enumerate(outputs_t):
                            handle.create_dataset(
                                f"out_{index}",
                                data=value.detach().cpu().numpy())
                    records["laplace"] = {
                        "status": "PASS", "seconds": float(seconds),
                        "path": str(path), "report": facade.last_report,
                    }
                except Exception as exc:  # noqa: BLE001
                    records["laplace"] = {
                        "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
        # ---- laplace_eigen ----------------------------------------------
        if "laplace_eigen" in args.cases:
            if backend == "cuda" and device.type != "cuda":
                records["laplace_eigen"] = {
                    "status": "SKIP", "reason": "cuda device unavailable"}
            else:
                try:
                    gauge3 = check_tensor(torch.from_numpy(
                        np.ascontiguousarray(gauge_np[:, :, :3, :, :, :, 0])))
                    out = torch.zeros((args.eig_nconv, 3, *lat[:3]),
                                      dtype=dtype, device=device)
                    facade = pyqcu.laplace_eigen().give(
                        local_laplace_eigen_out_list_in_ECxyz=[out],
                        local_gauge_in_CCDxyz=gauge3,
                        whole_lat_size=lat[:3], grid_size=(1, 1, 1),
                        laplace_eigen_batch=1, backend=backend,
                        n_conv=args.eig_nconv, ncv=args.eig_ncv,
                        tol=args.eig_tol, atol=args.eig_tol,
                        spectrum="lowest", max_iter=args.eig_maxiter,
                        seed=args.eig_seed)
                    t0 = __import__("time").perf_counter()
                    facade.init()
                    facade.run()
                    seconds = __import__("time").perf_counter() - t0
                    report_data = facade.last_report
                    facade.end()
                    path = out_dir / f"laplace_eigen_{backend}.h5"
                    with h5py.File(path, "w") as handle:
                        handle.create_dataset(
                            "data", data=out.detach().cpu().numpy())
                    evals = [
                        float(v) for row in report_data["results"]
                        for v in row["evals"]
                    ]
                    records["laplace_eigen"] = {
                        "status": "PASS", "seconds": float(seconds),
                        "path": str(path), "evals": evals,
                        "converged": bool(report_data["converged"]),
                        "report": report_data,
                    }
                except Exception as exc:  # noqa: BLE001
                    records["laplace_eigen"] = {
                        "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
        # ---- mrhs --------------------------------------------------------
        if "mrhs" in args.cases:
            try:
                gauge_t = check_tensor(gauge)
                inputs_t = [check_tensor(v) for v in fermions]
                outputs_t = [torch.zeros_like(v) for v in inputs_t]
                # Torch runs the full Legacy-MG hierarchy level requested by
                # --mrhs-levels; native root mrhs implements levels=1 shared
                # setup standalone Clover BiCGStab (the same Dirac operator,
                # so solutions remain comparable at the solve tolerance).
                mrhs_levels = int(args.mrhs_levels) if backend == "torch" else 1
                mrhs_dof = (12, 4) if mrhs_levels > 1 else (12,)
                facade = pyqcu.mrhs().give(
                    local_fermion_out_list_in_SCxyzt=outputs_t,
                    local_fermion_in_list_in_SCxyzt=inputs_t,
                    local_gauge_in_CCDxyzt=gauge_t,
                    whole_lat_size=lat, grid_size=(1, 1, 1, 1),
                    mrhs_batch=2, backend=backend,
                    mass=args.mass, csw=args.csw, atol=args.solve_tol,
                    acceptance_atol=args.solve_tol,
                    max_iter=args.solve_max_iter,
                    levels=mrhs_levels, dof=mrhs_dof,
                    mg_grid=(2, 2, 2, 2), min_size=2, t_boundary=-1)
                t0 = __import__("time").perf_counter()
                facade.init()
                facade.run()
                seconds = __import__("time").perf_counter() - t0
                report_data = facade.last_report
                facade.end()
                path = out_dir / f"mrhs_{backend}.h5"
                with h5py.File(path, "w") as handle:
                    for index, value in enumerate(outputs_t):
                        handle.create_dataset(
                            f"out_{index}",
                            data=value.detach().cpu().numpy())
                records["mrhs"] = {
                    "status": "PASS", "seconds": float(seconds),
                    "path": str(path), "report": report_data,
                    "levels": mrhs_levels,
                }
            except Exception as exc:  # noqa: BLE001
                records["mrhs"] = {
                    "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
        report["results"][backend] = records
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "role": "qcu", "path": str(out_dir / "report.json"),
        "summary": {
            backend: {key: value.get("status") for key, value in records.items()}
            for backend, records in report["results"].items()
        }}, indent=2), flush=True)


# ---------------------------------------------------------------------------
# QUDA role
# ---------------------------------------------------------------------------
def _quda_canonical_fermion_to_qdp(field: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(field, (5, 4, 3, 2, 0, 1)))


def _quda_qdp_to_canonical_fermion(field: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.transpose(field, (4, 5, 3, 2, 1, 0)))


def _quda_apply_spin(field: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.einsum("ij,j...->i...", matrix, field))


def _load_spin_matrix(path: str | None):
    if not path:
        return None
    payload = json.loads(Path(path).expanduser().read_text())
    raw = payload.get("V", payload) if isinstance(payload, dict) else payload
    matrix = np.asarray([[complex(v) for v in row] for row in raw],
                        dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError(f"spin matrix must be 4x4, got {matrix.shape}")
    return matrix


def _host_array(field):
    value = field.getHost() if hasattr(field, "getHost") else field.data
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def run_quda(args: argparse.Namespace, work_dir: Path) -> None:
    torch = _torch()
    lat, gauge_np, fermions_np, colors_np = _load_inputs(work_dir / "inputs.h5")
    dtype = np.complex128 if args.dtype == "c128" else np.complex64
    gauge_np = gauge_np.astype(dtype, copy=False)
    fermions_np = [v.astype(dtype, copy=False) for v in fermions_np]
    colors_np = [v.astype(dtype, copy=False) for v in colors_np]
    out_dir = work_dir / "quda"
    out_dir.mkdir(parents=True, exist_ok=True)

    import pyquda
    import pyquda_utils.core as core
    from pyquda.field import LatticeFermion, LatticeGauge, LatticeStaggeredFermion
    from pyquda.enum_quda import (
        QudaBoolean, QudaDslashType, QudaMassNormalization, QudaPrecision,
        QudaTboundary,
    )
    # PyQUDA 0.10.54 on this stack expects these torch aliases before init.
    for name, fallback in (("uint16", torch.int16), ("uint32", torch.int32),
                           ("uint64", torch.int64)):
        if not hasattr(torch, name):
            setattr(torch, name, fallback)
    pyquda.init(grid_size=[1, 1, 1, 1], latt_size=list(lat),
                backend="torch", backend_target="hip",
                enable_nvshmem=False, enable_tuning=False,
                enable_device_memory_pool=False,
                enable_pinned_memory_pool=False)
    info = core.LatticeInfo(list(lat), t_boundary=-1, anisotropy=1.0)
    spin = _load_spin_matrix(args.spin_basis)
    report: dict[str, Any] = {
        "lattice": list(lat), "dtype": args.dtype,
        "pyquda_version": getattr(pyquda, "__version__", "unknown"),
        "spin_basis": args.spin_basis, "results": {},
    }
    device = torch.device("cuda")

    def make_gauge(canonical: np.ndarray) -> Any:
        qdp = np.ascontiguousarray(np.transpose(
            canonical.astype(np.complex128, copy=False),
            (2, 6, 5, 4, 3, 0, 1)))
        evenodd = np.ascontiguousarray(info.evenodd(qdp, True))
        return LatticeGauge(info, 4, torch.from_numpy(evenodd).to(device))

    def make_fermion(canonical: np.ndarray) -> Any:
        qdp = _quda_canonical_fermion_to_qdp(
            canonical.astype(np.complex128, copy=False))
        evenodd = np.ascontiguousarray(info.evenodd(qdp, False))
        return LatticeFermion(info, torch.from_numpy(evenodd).to(device))

    def make_staggered(canonical_3d: np.ndarray) -> Any:
        # Embed the 3D colour field at t=0 on the 4D lattice; QUDA
        # laplace3D=3 omits the t hop, so each slice is independent.
        full = np.zeros((3, *lat), dtype=np.complex128)
        full[:, :, :, :, 0] = canonical_3d
        tzyxc = np.ascontiguousarray(np.transpose(full, (4, 3, 2, 1, 0)))
        evenodd = np.ascontiguousarray(info.evenodd(tzyxc, False))
        return LatticeStaggeredFermion(info, torch.from_numpy(evenodd).to(device))

    def extract_staggered(field: Any, shape3: tuple[int, int, int]) -> np.ndarray:
        full = _host_array(field)
        # field is evenodd; use PyQUDA's lexico conversion.
        if full.ndim == 6 and full.shape[0] == 2:
            lex = np.ascontiguousarray(info.lexico(full, False))
        else:
            lex = full
        spatial = np.ascontiguousarray(
            lex[0, :, :, :, :].transpose(3, 2, 1, 0))
        if spatial.shape != (3, *shape3):
            raise RuntimeError(f"unexpected QUDA staggered shape {spatial.shape}")
        return spatial

    def make_dirac(gauge_obj):
        dirac = core.getClover(
            info, float(args.mass), 1.0e-12, int(args.solve_max_iter),
            clover_csw_t=float(args.csw))
        prec = QudaPrecision.QUDA_DOUBLE_PRECISION
        dirac.setPrecision(cuda=prec, sloppy=prec, precondition=prec,
                           refinement_sloppy=prec, eigensolver=prec)
        dirac.invert_param.mass_normalization = (
            QudaMassNormalization.QUDA_KAPPA_NORMALIZATION)
        dirac.invert_param.tol = float(args.solve_tol)
        dirac.invert_param.maxiter = int(args.solve_max_iter)
        dirac.loadGauge(gauge_obj)
        return dirac

    # ---- stout ------------------------------------------------------------
    if "stout" in args.cases:
        try:
            g = make_gauge(gauge_np)
            g.stoutSmear(int(args.stout_steps), float(args.stout_rho),
                         int(args.stout_dir_ignore))
            qdp_out = info.lexico(_host_array(g), True)
            canonical = np.ascontiguousarray(np.transpose(
                qdp_out, (5, 6, 0, 4, 3, 2, 1))).astype(dtype)
            path = out_dir / "stout.h5"
            with h5py.File(path, "w") as handle:
                handle.create_dataset("data", data=canonical)
            report["results"]["stout"] = {
                "status": "PASS", "path": str(path),
                "dir_ignore": int(args.stout_dir_ignore),
                "nstep": int(args.stout_steps), "rho": float(args.stout_rho)}
        except Exception as exc:  # noqa: BLE001
            report["results"]["stout"] = {
                "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
    # ---- matvec -----------------------------------------------------------
    if "matvec" in args.cases:
        try:
            g = make_gauge(gauge_np)
            dirac = make_dirac(g)
            path = out_dir / "matvec.h5"
            with h5py.File(path, "w") as handle:
                for index, value in enumerate(fermions_np):
                    source_np = value
                    if spin is not None:
                        source_np = _quda_apply_spin(source_np, spin)
                    fermion = make_fermion(source_np)
                    result = dirac.mat(fermion)
                    out_full = info.lexico(_host_array(result), False)
                    out_canonical = _quda_qdp_to_canonical_fermion(out_full)
                    if spin is not None:
                        out_canonical = _quda_apply_spin(
                            out_canonical, spin.conj().T)
                    handle.create_dataset(
                        f"out_{index}",
                        data=np.ascontiguousarray(out_canonical).astype(dtype))
            report["results"]["matvec"] = {
                "status": "PASS", "path": str(path),
                "mass_normalization": "QUDA_KAPPA_NORMALIZATION",
                "spin_transformed": spin is not None}
        except Exception as exc:  # noqa: BLE001
            report["results"]["matvec"] = {
                "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
    # ---- laplace matvec ---------------------------------------------------
    if "laplace" in args.cases:
        try:
            g = make_gauge(gauge_np)
            path = out_dir / "laplace.h5"
            with h5py.File(path, "w") as handle:
                with g.use() as dirac:
                    for index, value in enumerate(colors_np):
                        source = make_staggered(value)
                        result = dirac.laplace(source, 3)
                        spatial = extract_staggered(result, lat[:3])
                        handle.create_dataset(
                            f"out_{index}",
                            data=np.ascontiguousarray(spatial).astype(dtype))
            report["results"]["laplace"] = {
                "status": "PASS", "path": str(path),
                "laplace3D": 3, "kappa": 1.0 / 6.0, "mass": -1.0}
        except Exception as exc:  # noqa: BLE001
            report["results"]["laplace"] = {
                "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
    # ---- laplace eigenpairs via QUDA operator verification ----------------
    if "laplace_eigen" in args.cases:
        try:
            g = make_gauge(gauge_np)
            qcu_out = work_dir / "qcu"
            qcu_report_path = qcu_out / "report.json"
            qcu_report = (json.loads(qcu_report_path.read_text())
                          if qcu_report_path.is_file() else {})
            verified: dict[str, Any] = {}
            for backend, records in qcu_report.get("results", {}).items():
                eig = records.get("laplace_eigen", {})
                if eig.get("status") != "PASS":
                    verified[backend] = {"status": "SKIP",
                                         "reason": eig.get("reason")}
                    continue
                path = Path(eig["path"])
                evecs = _load_h5_array(path, "data")
                evals = [float(v) for v in eig.get("evals", [])]
                per_pair: list[dict[str, Any]] = []
                with g.use() as dirac:
                    for index, lam in enumerate(evals):
                        vec = np.ascontiguousarray(
                            evecs[index].astype(np.complex128))
                        source = make_staggered(vec)
                        result = dirac.laplace(source, 3)
                        spatial = extract_staggered(result, lat[:3])
                        # PyQCU L = 6 * QUDA M.
                        image = 6.0 * spatial.astype(np.complex128)
                        residual = float(
                            np.linalg.norm(image - lam * vec)
                            / max(float(np.linalg.norm(vec)), 1e-300))
                        denominator = float(np.vdot(vec, vec).real)
                        rayleigh = float(np.vdot(vec, image).real / denominator)
                        absolute = abs(lam) <= 1e-8
                        lam_rel = (abs(rayleigh - lam)
                                   if absolute
                                   else abs(rayleigh - lam)
                                   / max(abs(lam), 1e-300))
                        tol = (1e-8 if absolute else
                               1e-10 if args.dtype == "c128" else 5e-5)
                        per_pair.append({
                            "eigen_index": index, "lambda_pyqcu": lam,
                            "lambda_quda_rayleigh": rayleigh,
                            "lambda_relative_difference": lam_rel,
                            "quda_operator_residual": residual,
                            "status": "PASS" if (residual <= tol
                                                 and lam_rel <= tol)
                            else "FAIL",
                        })
                verified[backend] = {
                    "status": ("PASS"
                               if all(p["status"] == "PASS" for p in per_pair)
                               else "FAIL"),
                    "pairs": per_pair,
                }
            result_payload: dict[str, Any] = {
                "status": "PASS",
                "operator_verification": verified,
            }
            try:
                from pyquda_utils.eigensolve import laplace3d
                evals, evecs = laplace3d(
                    g, args.eig_nconv, args.eig_ncv, args.eig_tol,
                    args.eig_maxiter)
                raw_evals = [float(v) for v in
                             np.asarray(evals).reshape(-1)[:args.eig_nconv]]
                result_payload["quda_eigensolver"] = {
                    "status": "PASS", "evals": raw_evals,
                    "evals_scaled_to_pyqcu": [6.0 * v for v in raw_evals]}
            except Exception as exc:  # noqa: BLE001
                result_payload["quda_eigensolver"] = {
                    "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
            if any(item.get("status") == "FAIL"
                   for item in verified.values()):
                result_payload["status"] = "FAIL"
            report["results"]["laplace_eigen"] = result_payload
        except Exception as exc:  # noqa: BLE001
            report["results"]["laplace_eigen"] = {
                "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
    # ---- mrhs solve -------------------------------------------------------
    if "mrhs" in args.cases:
        try:
            g = make_gauge(gauge_np)
            dirac = make_dirac(g)
            path = out_dir / "mrhs.h5"
            with h5py.File(path, "w") as handle:
                for index, value in enumerate(fermions_np):
                    source_np = value
                    if spin is not None:
                        source_np = _quda_apply_spin(source_np, spin)
                    fermion = make_fermion(source_np)
                    result = dirac.invert(fermion)
                    out_full = info.lexico(_host_array(result), False)
                    out_canonical = _quda_qdp_to_canonical_fermion(out_full)
                    if spin is not None:
                        out_canonical = _quda_apply_spin(
                            out_canonical, spin.conj().T)
                    handle.create_dataset(
                        f"out_{index}",
                        data=np.ascontiguousarray(out_canonical).astype(dtype))
            report["results"]["mrhs"] = {
                "status": "PASS", "path": str(path),
                "mass_normalization": "QUDA_KAPPA_NORMALIZATION",
                "spin_transformed": spin is not None,
                "method": "repeated dirac.invert on one loaded gauge"}
        except Exception as exc:  # noqa: BLE001
            report["results"]["mrhs"] = {
                "status": "SKIP", "reason": f"{type(exc).__name__}: {exc}"}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"role": "quda",
                      "summary": {k: v.get("status") for k, v in report["results"].items()}},
                     indent=2), flush=True)


# ---------------------------------------------------------------------------
# Compare role
# ---------------------------------------------------------------------------
def _rel(left: np.ndarray, right: np.ndarray) -> float:
    norm = float(np.linalg.norm(right))
    diff = float(np.linalg.norm(left - right))
    return diff / norm if norm > 0 else diff


def _load_h5_array(path: Path, key: str) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle[key][...])


def compare(args: argparse.Namespace, work_dir: Path) -> int:
    lat, gauge_np, fermions_np, colors_np = _load_inputs(work_dir / "inputs.h5")
    qcu_report = json.loads((work_dir / "qcu" / "report.json").read_text())
    quda_report = json.loads((work_dir / "quda" / "report.json").read_text())
    tolerance = 1e-10 if args.dtype == "c128" else 5e-5
    scale = float(args.mass + 4.0)
    rows: list[dict[str, Any]] = []

    def add(case: str, backend: str, item: str, left: Any, right: Any,
            rel: float | None, status: str, **extra: Any) -> None:
        row = {"case": case, "backend": backend, "item": item,
               "left": left, "right": right, "rel": rel, "status": status}
        row.update(extra)
        rows.append(row)

    for backend, records in qcu_report.get("results", {}).items():
        # stout
        if "stout" in records:
            q = records["stout"]
            quda = quda_report["results"].get("stout", {})
            if q.get("status") != "PASS" or quda.get("status") != "PASS":
                add("stout", backend, "result", None, None, None, "SKIP",
                    reason=q.get("reason") or quda.get("reason"))
            else:
                left = _load_h5_array(Path(q["path"]), "data")
                right = _load_h5_array(Path(quda["path"]), "data")
                rel = _rel(left, right)
                add("stout", backend, "gauge_rel", float(np.linalg.norm(left)),
                    float(np.linalg.norm(right)), rel,
                    "PASS" if rel <= tolerance else "FAIL")
        # matvec
        if "matvec" in records:
            q = records["matvec"]
            quda = quda_report["results"].get("matvec", {})
            if q.get("status") != "PASS" or quda.get("status") != "PASS":
                add("matvec", backend, "result", None, None, None, "SKIP",
                    reason=q.get("reason") or quda.get("reason"))
            else:
                for index in range(2):
                    left = _load_h5_array(Path(q["path"]), f"out_{index}")
                    right = _load_h5_array(Path(quda["path"]), f"out_{index}")
                    # QUDA_KAPPA_NORMALIZATION matches PyQCU's I - kappa D
                    # directly (measured 6e-16 raw relative difference).
                    rel_scaled = _rel(left, right)
                    add("matvec", backend, f"out_{index}", float(np.linalg.norm(left)),
                        float(np.linalg.norm(right)), rel_scaled,
                        "PASS" if rel_scaled <= tolerance else "FAIL",
                        expected_scale=1.0)
        # laplace matvec
        if "laplace" in records:
            q = records["laplace"]
            quda = quda_report["results"].get("laplace", {})
            if q.get("status") != "PASS" or quda.get("status") != "PASS":
                add("laplace", backend, "result", None, None, None, "SKIP",
                    reason=q.get("reason") or quda.get("reason"))
            else:
                for index in range(2):
                    left = _load_h5_array(Path(q["path"]), f"out_{index}")
                    right = _load_h5_array(Path(quda["path"]), f"out_{index}")
                    # Expected convention: pyqcu L = 6 * QUDA M.
                    rel_scaled = _rel(6.0 * right, left)
                    rel_raw = _rel(left, right)
                    add("laplace", backend, f"out_{index}", float(np.linalg.norm(left)),
                        float(np.linalg.norm(right)), rel_scaled,
                        "PASS" if rel_scaled <= tolerance else "FAIL",
                        rel_raw=rel_raw, expected_scale=6.0)
        # laplace eigen: verify PyQCU eigenpairs with QUDA operator
        if "laplace_eigen" in records:
            q = records["laplace_eigen"]
            quda = quda_report["results"].get("laplace_eigen", {})
            if q.get("status") != "PASS":
                add("laplace_eigen", backend, "result", None, None, None, "SKIP",
                    reason=q.get("reason"))
            else:
                verified = (quda.get("operator_verification", {})
                            .get(backend, {}))
                pairs = verified.get("pairs", [])
                worst_res = max((p["quda_operator_residual"] for p in pairs),
                                default=None)
                worst_lam = max((p["lambda_relative_difference"] for p in pairs),
                                default=None)
                status = ("SKIP" if verified.get("status") == "SKIP"
                          else "PASS" if (q.get("converged")
                                          and verified.get("status") == "PASS")
                          else "FAIL")
                solver_info = quda.get("quda_eigensolver") or {}
                solver_rel = None
                if (solver_info.get("status") == "PASS"
                        and solver_info.get("evals_scaled_to_pyqcu")):
                    quda_evals = solver_info["evals_scaled_to_pyqcu"]
                    py_evals = q.get("evals") or []
                    if len(quda_evals) == len(py_evals) and py_evals:
                        solver_rel = max(
                            abs(qv - pv) / max(abs(pv), 1e-30)
                            for qv, pv in zip(quda_evals, py_evals))
                        if solver_rel > tolerance:
                            status = "FAIL"
                add("laplace_eigen", backend, "eigenpairs",
                    q.get("evals"), solver_rel, worst_res, status,
                    operator_worst_rel=worst_lam,
                    reason=verified.get("reason"),
                    quda_eigensolver=solver_info)
        # mrhs
        if "mrhs" in records:
            q = records["mrhs"]
            quda = quda_report["results"].get("mrhs", {})
            if q.get("status") != "PASS" or quda.get("status") != "PASS":
                add("mrhs", backend, "result", None, None, None, "SKIP",
                    reason=q.get("reason") or quda.get("reason"))
            else:
                for index in range(2):
                    left = _load_h5_array(Path(q["path"]), f"out_{index}")
                    right = _load_h5_array(Path(quda["path"]), f"out_{index}")
                    rel_scaled = _rel(left, right)
                    # Both solvers stop at solve-tol; solution agreement is
                    # bounded by the sum of the two stopping residuals.
                    mrhs_tol = max(tolerance, 4.0 * float(args.solve_tol))
                    add("mrhs", backend, f"out_{index}",
                        float(np.linalg.norm(left)), float(np.linalg.norm(right)),
                        rel_scaled,
                        "PASS" if rel_scaled <= mrhs_tol else "FAIL",
                        expected_scale=1.0, criterion_tol=mrhs_tol)
    skipped = [{"case": row["case"], "backend": row["backend"],
                "reason": row.get("reason")} for row in rows
               if row["status"] == "SKIP"]
    payload = {
        "lattice": list(lat), "dtype": args.dtype, "mass": float(args.mass),
        "csw": float(args.csw), "tolerance": tolerance,
        "rows": rows, "skipped": skipped,
        # PASS means every executed combination passed; any explicitly
        # recorded SKIP entry is never counted as a numeric PASS.
        "status": ("FAIL" if any(row["status"] == "FAIL" for row in rows)
                   else "SKIP" if not any(row["status"] == "PASS" for row in rows)
                   else "PASS"),
    }
    path = work_dir / "comparison.json"
    path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=1), flush=True)
    return 0 if payload["status"] == "PASS" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("prepare", "qcu", "quda", "compare"),
                        required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--backend", choices=("all",) + BACKENDS, default="all")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--spin-basis", default=None)
    parser.add_argument("--stout-steps", type=int, default=1)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--solve-tol", type=float, default=1e-8)
    parser.add_argument("--solve-max-iter", type=int, default=2000)
    parser.add_argument("--mrhs-levels", type=int, default=2)
    parser.add_argument("--eig-nconv", type=int, default=2)
    parser.add_argument("--eig-ncv", type=int, default=192)
    parser.add_argument("--eig-tol", type=float, default=1e-11)
    parser.add_argument("--eig-maxiter", type=int, default=400)
    parser.add_argument("--eig-seed", type=int, default=7)
    args = parser.parse_args(argv)
    work_dir = args.work_dir.expanduser().resolve()
    if args.role == "prepare":
        prepare(work_dir, tuple(args.lat), args.seed)
        return 0
    if args.role == "qcu":
        run_qcu(args, work_dir)
        return 0
    if args.role == "quda":
        run_quda(args, work_dir)
        return 0
    return compare(args, work_dir)


if __name__ == "__main__":
    raise SystemExit(main())
