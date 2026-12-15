#!/usr/bin/env python3
"""Apply PyQCU's QUDA-aligned stout smearing to a LIME gauge and write a LIME.

Both benchmark backends must see the *same* operator.  QUDA's own stout kernel
is not reachable from the PyQUDA-only interpreter on this cluster (the PyQUDA
venv has no torch, while PyQCU's stout path needs it), so the production chain
is: smear once with PyQCU's ``stout_smear(..., staple_convention="quda")``,
write the result as a new LIME file, and let both solvers read that file with
their own stout disabled.

The output is a valid single-file SciDAC/LIME gauge with the original
``csw``/reference-mass metadata.  The script verifies the stored SciDAC
checksum through a read-back and reports the gauge unitarity and SHA256.

This is a *preprocessing* tool.  It is not used when the comparison is run on
the raw LIME configuration.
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


def _load_lime_helpers():
    """Load the NumPy-only LIME helpers without importing the pyqcu package."""
    import importlib.util

    simple = REPO / "pyqcu/testing/simple"
    spec = importlib.util.spec_from_file_location(
        "_kunshan_lime_helpers", simple / "_lime.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {simple / '_lime.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_from_qdp(qdp: np.ndarray) -> np.ndarray:
    # QDP [dir,t,z,y,x,3,3] -> canonical [3,3,dir,x,y,z,t]
    return np.ascontiguousarray(
        np.transpose(qdp, (5, 6, 0, 4, 3, 2, 1)), dtype=np.complex128)


def _qdp_from_canonical(canonical: np.ndarray) -> np.ndarray:
    # canonical [3,3,dir,x,y,z,t] -> QDP [dir,t,z,y,x,3,3]
    return np.ascontiguousarray(
        np.transpose(canonical, (2, 6, 5, 4, 3, 0, 1)), dtype=np.complex128)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="input LIME gauge")
    parser.add_argument("--output", required=True, help="output LIME gauge")
    parser.add_argument("--mass", type=float, required=True,
                        help="reference mass written into the LIME metadata")
    parser.add_argument("--csw", type=float, required=True,
                        help="csw written into the LIME metadata")
    parser.add_argument("--nstep", type=int, default=1)
    parser.add_argument("--rho", type=float, default=0.125)
    parser.add_argument("--dir-ignore", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)

    import torch
    from pyqcu.torch.smear import stout_smear

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")

    lime = _load_lime_helpers()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    qdp = lime.read_lime_gauge(input_path)
    metadata = lime.lime_metadata(input_path)
    canonical = _canonical_from_qdp(qdp)
    del qdp

    tensor = torch.from_numpy(canonical).to(device)
    smeared = stout_smear(
        tensor, nstep=int(args.nstep), rho=float(args.rho),
        support_parallel=False, dir_ignore=int(args.dir_ignore),
        staple_convention="quda")
    smeared_np = np.ascontiguousarray(smeared.detach().cpu().numpy())
    del tensor, smeared

    unitarity = float(np.max(np.abs(
        np.einsum("ai...,aj...->ij...", smeared_np.conj(), smeared_np)
        - np.eye(3)[:, :, None, None, None, None, None])))
    if not math.isfinite(unitarity) or unitarity > 1e-10:
        raise SystemExit(
            f"stout-smeared gauge is not unitary: max|U^dag U-I|={unitarity:g}")

    qdp_out = _qdp_from_canonical(smeared_np)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lime.write_lime_gauge(
        output_path, qdp_out,
        metadata={"csw": float(args.csw),
                  "reference_mass": float(args.mass)})
    del qdp_out

    # Read back through the SciDAC checksum.  A mismatch means the writer or
    # the checksum convention is wrong and the file must not be used.
    readback = lime.read_lime_gauge(output_path)
    readback_canonical = _canonical_from_qdp(readback)
    del readback
    readback_diff = float(np.max(np.abs(readback_canonical - smeared_np)))
    del readback_canonical, smeared_np
    if readback_diff != 0.0:
        raise SystemExit(
            f"LIME read-back differs from the smeared field: {readback_diff:g}")

    report = {
        "status": "PASS",
        "input": {
            "path": str(input_path),
            "bytes": int(input_path.stat().st_size),
            "sha256": _sha256(input_path),
            "lattice": list(metadata["lattice_xyzt"]),
            "csw": metadata.get("csw"),
            "reference_mass": metadata.get("reference_mass"),
        },
        "output": {
            "path": str(output_path),
            "bytes": int(output_path.stat().st_size),
            "sha256": _sha256(output_path),
        },
        "stout": {
            "implementation": "pyqcu.torch.smear.stout_smear",
            "staple_convention": "quda",
            "nstep": int(args.nstep),
            "rho": float(args.rho),
            "dir_ignore": int(args.dir_ignore),
            "device": str(device),
        },
        "unitarity": unitarity,
        "readback_maxabs": readback_diff,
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
