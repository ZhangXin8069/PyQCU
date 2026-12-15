#!/usr/bin/env python3
"""Create the canonical complex128 point source [4,3,x,y,z,t] at [0,0,0,0].

Writes both the HDF5 dataset ``data`` (PyQCU worker input) and the ``.npy``
array (PyQUDA benchmark input) so both sides read the identical global source.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--site", nargs=4, type=int, default=(0, 0, 0, 0))
    parser.add_argument("--kind", choices=("point", "wall"), default="point")
    args = parser.parse_args()
    lat = tuple(int(value) for value in args.lat)
    shape = (4, 3, *lat)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out_dir / f"{args.name}.h5"
    npy_path = out_dir / f"{args.name}.npy"
    if h5_path.is_file() and npy_path.is_file():
        print(f"exists: {h5_path} {npy_path}")
        return 0
    source = np.zeros(shape, dtype=np.complex128)
    if args.kind == "point":
        source[(slice(None), slice(None), *args.site)] = 1.0
    else:
        # Wall source: all spin/color on the fixed time slice, all space.
        if not 0 <= args.site[3] < lat[3]:
            raise SystemExit(f"wall t slice {args.site[3]} out of range")
        source[:, :, :, :, :, args.site[3]] = 1.0
    if not h5_path.is_file():
        with h5py.File(h5_path, "w") as handle:
            handle.create_dataset("data", data=source)
        print(f"wrote {h5_path} ({h5_path.stat().st_size} bytes)")
    if not npy_path.is_file():
        np.save(npy_path, source)
        print(f"wrote {npy_path} ({npy_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
