#!/usr/bin/env python3
"""Generate a refer/sush-style Laplace-eigen source.

Recipe (docs/skills/pyqcu-multigrid, refer/sush eigen_name e300_stout_smear_10_0.12):
1. read the raw LIME gauge;
2. stout-smear it 10 steps with rho=0.12, dir_ignore=4, staple_convention=quda;
3. take the spatial links U_x,U_y,U_z on time slice t0 (0) and compute the
   lowest eigenvector of the 3D color Laplacian (PyQCU ``laplacian_eigenpairs``,
   backend cuda, complex128);
4. write the source [4,3,X,Y,Z,T] with only spin0/t0 nonzero (the production
   convention ``laplace_e0_{L}x{T}_c128.h5``), plus the .npy copy for PyQUDA.

The eigensolve is prefixed with ncv=300 (the sush e300 basis size) and the
resulting Ritz residual/lambda are recorded in the JSON report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
SIMPLE = REPO / "pyqcu" / "testing" / "simple"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_lime_helpers():
    sys.path.insert(0, str(SIMPLE))
    from pyqcu.testing.simple._lime import (  # noqa: PLC0415
        lime_metadata, read_lime_gauge, write_lime_gauge)
    return lime_metadata, read_lime_gauge, write_lime_gauge


def _canonical_from_qdp(qdp: np.ndarray) -> np.ndarray:
    # QDP [dir,t,z,y,x,3,3] -> canonical [3,3,dir,x,y,z,t]
    return np.ascontiguousarray(
        np.transpose(qdp, (5, 6, 0, 4, 3, 2, 1)), dtype=np.complex128)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lime", required=True)
    parser.add_argument("--lat", nargs=4, type=int, required=True)
    parser.add_argument("--out-h5", required=True)
    parser.add_argument("--out-npy", required=True)
    parser.add_argument("--report", default=None)
    parser.add_argument("--stout-nstep", type=int, default=10)
    parser.add_argument("--stout-rho", type=float, default=0.12)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--t0", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0)
    parser.add_argument("--ncv", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1.0e-6)
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("cuda",), default="cuda")
    args = parser.parse_args()

    lat = tuple(int(v) for v in args.lat)
    if len(lat) != 4 or any(v <= 0 for v in lat):
        raise SystemExit(f"invalid lat {lat}")
    if not 0 <= args.t0 < lat[3]:
        raise SystemExit(f"t0 {args.t0} outside T={lat[3]}")
    if not 0 <= args.spin < 4:
        raise SystemExit(f"spin {args.spin} outside 0..3")

    import torch
    from pyqcu.cuda import define, qcu
    from pyqcu.torch.smear import stout_smear
    from pyqcu.torch.solver import laplacian_eigenpairs

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; run on a DCU node")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    lime_metadata, read_lime_gauge, _write_lime = _load_lime_helpers()
    lime_path = Path(args.lime).expanduser().resolve()
    metadata = lime_metadata(lime_path)
    if tuple(int(v) for v in metadata["lattice_xyzt"]) != lat:
        raise SystemExit(
            f"LIME lattice {metadata['lattice_xyzt']} != --lat {lat}")
    qdp = read_lime_gauge(lime_path)
    canonical = _canonical_from_qdp(qdp)
    del qdp
    gauge_t = torch.from_numpy(canonical).to(device=device)
    smeared = stout_smear(
        gauge_t, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
        support_parallel=False, dir_ignore=int(args.stout_dir_ignore),
        staple_convention="quda")
    smeared_np = np.ascontiguousarray(smeared.detach().cpu().numpy())
    del gauge_t, smeared
    unitarity = float(np.max(np.abs(
        np.einsum("ai...,aj...->ij...", smeared_np.conj(), smeared_np)
        - np.eye(3)[:, :, None, None, None, None, None])))
    # 10 stout steps accumulate ~5e-10 float roundoff in U^dag U - I
    # (one step: ~5e-13); the production eigen gauge is the same 10x0.12
    # smearing, so allow 1e-7 and record the measured value.
    if not math.isfinite(unitarity) or unitarity > 1e-7:
        raise SystemExit(f"smeared gauge not unitary: {unitarity:g}")

    # Spatial links on the fixed time slice: canonical [3,3,3,Lx,Ly,Lz].
    spatial = np.ascontiguousarray(
        smeared_np[:, :, :3, :, :, :, int(args.t0)])
    del smeared_np
    if tuple(spatial.shape) != (3, 3, 3, lat[0], lat[1], lat[2]):
        raise SystemExit(f"spatial gauge shape {spatial.shape} unexpected")
    gauge3 = torch.from_numpy(spatial).to(device=device, dtype=torch.complex128)
    del spatial

    values, vectors, info = laplacian_eigenpairs(
        n_conv=1, ncv=int(args.ncv), tol=float(args.tol), atol=float(args.atol),
        spectrum="lowest", backend="cuda", gauge=gauge3, device=device,
        dtype=torch.complex128, lattice=(lat[0], lat[1], lat[2]),
        seed=int(args.seed), max_iter=int(args.max_iter),
        mpi_mode="replicated", verbose=True)
    vector = np.asarray(vectors[0].detach().cpu().numpy())
    if tuple(vector.shape) != (3, lat[0], lat[1], lat[2]):
        raise SystemExit(f"eigenvector shape {vector.shape} unexpected")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0.0:
        raise SystemExit(f"bad eigenvector norm {norm}")
    vector = vector / norm

    source = np.zeros((4, 3, *lat), dtype=np.complex128)
    source[int(args.spin), :, :, :, :, int(args.t0)] = vector
    out_h5 = Path(args.out_h5).expanduser().resolve()
    out_npy = Path(args.out_npy).expanduser().resolve()
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    import h5py
    with h5py.File(out_h5, "w") as handle:
        handle.create_dataset("data", data=source)
        for key, value in {
            "source_format": "laplace-eigen-refer-sush",
            "eigen_gauge_stout_nstep": int(args.stout_nstep),
            "eigen_gauge_stout_rho": float(args.stout_rho),
            "eigen_gauge_stout_dir_ignore": int(args.stout_dir_ignore),
            "staple_convention": "quda",
            "t0": int(args.t0),
            "spin": int(args.spin),
            "eigenvalue": float(values[0]),
            "ritz_residual": float(info.get("true_residuals", [float("nan")])[0]),
            "converged": bool(info.get("converged", False)),
            "ncv": int(args.ncv),
            "tol": float(args.tol),
            "atol": float(args.atol),
            "seed": int(args.seed),
            "lattice": list(lat),
        }.items():
            handle.attrs[key] = value
    if not out_npy.exists():
        np.save(out_npy, source)
    report = {
        "status": ("PASS" if bool(info.get("converged", False))
                   else "PARTIAL"),
        "source": {
            "h5": str(out_h5), "h5_bytes": int(out_h5.stat().st_size),
            "h5_sha256": _sha256(out_h5),
            "npy": str(out_npy), "npy_bytes": int(out_npy.stat().st_size),
            "npy_sha256": _sha256(out_npy),
            "lattice": list(lat), "t0": int(args.t0), "spin": int(args.spin),
            "norm": norm,
        },
        "eigen_gauge": {
            "lime": str(lime_path), "lime_sha256": _sha256(lime_path),
            "stout_nstep": int(args.stout_nstep),
            "stout_rho": float(args.stout_rho),
            "stout_dir_ignore": int(args.stout_dir_ignore),
            "staple_convention": "quda",
            "unitarity": unitarity,
            "slice": int(args.t0),
        },
        "eigensolve": {
            "backend": args.backend,
            "lambda": float(values[0]),
            "ritz_residual": float(info.get("true_residuals", [float("nan")])[0]),
            "converged": bool(info.get("converged", False)),
            "iterations": info.get("iterations"),
            "ncv": int(args.ncv), "tol": float(args.tol),
            "atol": float(args.atol), "max_iter": int(args.max_iter),
            "seed": int(args.seed),
        },
        "torch_version": str(torch.__version__),
        "torch_hip": getattr(torch.version, "hip", None),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        Path(args.report).expanduser().write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
