#!/usr/bin/env python3
"""Compare two canonical [spin,color,x,y,z,t] solutions element by element.

Both inputs are HDF5 files with dataset ``data`` (``pyqcu.simple.v1``) or
NumPy .npy arrays.  The comparison reports the full-vector relative L2
difference ``||a-b||_2 / ||a||_2``, max-abs difference, cosine similarity and
norms.  No spin transform is applied by default: on the current Kunshan
production path (PyQCU solve_case.py vs benchmark_quda_lime_mpi.py, PyQUDA
0.10.51/pyquda_utils 0.10.51.post26 + QUDA 1.1.0), both canonical outputs are
already in the same [spin,color,x,y,z,t] basis (L24 raw point: c64 rel L2
2.60e-6, c128 2.69e-8).  ``--transform-quda/--transform-qcu`` are retained
for diagnostics only; applying the historical V/S spin matrix to this path
degrades agreement (rel L2 0.712 / 1.414), do not use it for acceptance.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_field(path_value: str) -> tuple[np.ndarray, dict[str, Any]]:
    path = Path(path_value).expanduser()
    if path.suffix.lower() == ".npy":
        array = np.asarray(np.load(path, allow_pickle=False))
        meta: dict[str, Any] = {"format": "npy", "path": str(path), "sha256": _sha256(path)}
    else:
        with h5py.File(path, "r") as handle:
            if "data" not in handle:
                raise ValueError(f"{path} has no 'data' dataset")
            array = np.asarray(handle["data"])
            attrs = {}
            for key, value in handle.attrs.items():
                if isinstance(value, np.ndarray):
                    attrs[key] = value.tolist()
                elif isinstance(value, np.generic):
                    attrs[key] = value.item()
                else:
                    attrs[key] = value
            meta = {"format": "hdf5", "path": str(path), "attrs": attrs,
                    "sha256": _sha256(path)}
    if array.ndim != 6 or array.shape[0] != 4 or array.shape[1] != 3:
        raise ValueError(f"unexpected solution shape {array.shape}; expected [4,3,x,y,z,t]")
    return np.ascontiguousarray(array), meta


def read_spin_matrix(path_value: str) -> np.ndarray:
    payload = json.loads(Path(path_value).expanduser().read_text(encoding="utf-8"))
    raw = payload.get("V", payload) if isinstance(payload, dict) else payload
    matrix = np.asarray([[complex(v) for v in row] for row in raw], dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError(f"spin matrix must be 4x4, got {matrix.shape}")
    return matrix


def apply_spin(array: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        np.einsum("ij,j...->i...", matrix, array.astype(np.complex128), optimize=True))


def compare(qcu: np.ndarray, quda: np.ndarray,
            transform: np.ndarray | None = None,
            transform_side: str = "quda") -> dict[str, Any]:
    a = np.asarray(qcu, dtype=np.complex128)
    b = np.asarray(quda, dtype=np.complex128)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: qcu {a.shape} vs quda {b.shape}")
    if transform is not None:
        if transform_side == "quda":
            b = apply_spin(b, transform)
        elif transform_side == "qcu":
            a = apply_spin(a, transform)
        else:
            raise ValueError("transform-side must be qcu or quda")
    diff = a - b
    norm_a = float(np.linalg.norm(a.reshape(-1)))
    norm_b = float(np.linalg.norm(b.reshape(-1)))
    norm_diff = float(np.linalg.norm(diff.reshape(-1)))
    max_diff = float(np.max(np.abs(diff))) if diff.size else 0.0
    max_a = float(np.max(np.abs(a))) if a.size else 0.0
    denominator = norm_a if norm_a > 0.0 else 1.0
    exact_den = norm_a if norm_a > 0.0 else None
    rel_l2 = norm_diff / denominator
    rel_max = max_diff / (max_a if max_a > 0.0 else 1.0)
    cosine = None
    if norm_a > 0.0 and norm_b > 0.0:
        cosine = float(np.vdot(b.reshape(-1), a.reshape(-1)).real /
                       (norm_a * norm_b))
    return {
        "shape": list(a.shape),
        "dtype_compared": "complex128",
        "norm_qcu": norm_a,
        "norm_quda": norm_b,
        "norm_ratio_qcu_over_quda": (norm_a / norm_b) if norm_b > 0.0 else None,
        "norm_difference": norm_diff,
        "relative_l2": rel_l2,
        "relative_l2_exact_denominator": exact_den,
        "relative_max_abs": rel_max,
        "max_abs_difference": max_diff,
        "max_abs_qcu": max_a,
        "cosine": cosine,
        "transform_applied": transform_side if transform is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qcu", required=True)
    parser.add_argument("--quda", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--transform-quda", default=None,
                        help="optional 4x4 spin-basis JSON applied to the QUDA field")
    parser.add_argument("--transform-qcu", default=None,
                        help="optional 4x4 spin-basis JSON applied to the PyQCU field")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if args.transform_quda and args.transform_qcu:
        raise SystemExit("only one of --transform-quda / --transform-qcu may be given")
    qcu, qcu_meta = load_field(args.qcu)
    quda, quda_meta = load_field(args.quda)
    transform = None
    side = "quda"
    if args.transform_quda:
        transform = read_spin_matrix(args.transform_quda)
        side = "quda"
    elif args.transform_qcu:
        transform = read_spin_matrix(args.transform_qcu)
        side = "qcu"
    result = compare(qcu, quda, transform=transform, transform_side=side)
    payload = {
        "schema": "pyqcu.solution_compare.v1",
        "label": args.label,
        "qcu": qcu_meta,
        "quda": quda_meta,
        "transform": (None if transform is None else {
            "side": side,
            "matrix": [[[float(v.real), float(v.imag)] for v in row]
                       for row in transform],
        }),
        "metrics": result,
    }
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(f".{out.name}.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    temp.replace(out)
    print(json.dumps({"label": args.label, "metrics": result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
