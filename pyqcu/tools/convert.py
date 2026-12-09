"""Command-line front end for :mod:`pyqcu.tools` format conversion.

Examples::

    python -m pyqcu.tools.convert --kind gauge \
        --input conf.lime --output conf.h5
    python -m pyqcu.tools.convert --kind source \
        --input src.npy --input-layout qdp --output src.h5
    python -m pyqcu.tools.convert --kind laplace-eigen \
        --input eig.npz --output eig.h5 --key data
"""

from __future__ import annotations

import argparse
import sys

from ._convert import (
    read_fermion,
    read_gauge,
    read_laplace_eigen,
    write_fermion,
    write_gauge,
    write_laplace_eigen,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kind", required=True,
                        choices=("gauge", "source", "dest", "laplace-eigen"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-format", default=None)
    parser.add_argument("--output-format", default=None)
    parser.add_argument("--input-layout", default=None)
    parser.add_argument("--output-layout", default="qcu")
    parser.add_argument("--key", default="data")
    parser.add_argument("--output-key", default="data")
    parser.add_argument("--csw", type=float, default=None)
    parser.add_argument("--reference-mass", type=float, default=None)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.kind == "gauge":
        array, _ = read_gauge(
            args.input, fmt=args.input_format, key=args.key,
            layout=args.input_layout)
        write_gauge(
            args.output, array, fmt=args.output_format,
            layout=args.output_layout, key=args.output_key,
            csw=args.csw, reference_mass=args.reference_mass)
    elif args.kind in ("source", "dest"):
        array, _ = read_fermion(
            args.input, fmt=args.input_format, key=args.key,
            layout=args.input_layout)
        write_fermion(
            args.output, array, fmt=args.output_format,
            layout=args.output_layout, key=args.output_key)
    else:
        array, _ = read_laplace_eigen(
            args.input, fmt=args.input_format, key=args.key,
            layout=args.input_layout)
        write_laplace_eigen(
            args.output, array, fmt=args.output_format,
            layout=args.output_layout, key=args.output_key)
    print(f"converted {args.kind}: {args.input} -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
