#!/usr/bin/env python3
"""Round-trip tests for :mod:`pyqcu.tools` format conversion."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pyqcu import tools


def _arrays():
    rng = np.random.default_rng(7)
    lat = (4, 4, 4, 8)
    gauge = (rng.normal(size=(3, 3, 4, *lat))
             + 1j * rng.normal(size=(3, 3, 4, *lat)))
    fermion = (rng.normal(size=(4, 3, *lat))
               + 1j * rng.normal(size=(4, 3, *lat)))
    eigen = (rng.normal(size=(3, 4, 4, 4))
             + 1j * rng.normal(size=(3, 4, 4, 4)))
    return gauge, fermion, eigen


def test_gauge_formats_round_trip():
    gauge, _, _ = _arrays()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for fmt, layout in (("h5", "qcu"), ("npy", "qdp"), ("npz", "qdp")):
            path = root / f"gauge-{fmt}-{layout}.{fmt}"
            tools.write_gauge(path, gauge, fmt=fmt, layout=layout)
            back, _ = tools.read_gauge(path)
            assert back.shape == gauge.shape
            assert np.array_equal(back, gauge)
        lime = root / "gauge.lime"
        tools.write_gauge(lime, gauge, layout="qdp", csw=1.16)
        back, meta = tools.read_gauge(lime)
        assert np.array_equal(back, gauge)
        assert abs(float(meta["csw"]) - 1.16) < 1e-12


def test_fermion_full_and_compressed_round_trip():
    _, fermion, _ = _arrays()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for fmt, layout in (("h5", "qcu"), ("npy", "qdp"),
                            ("npz", "qdp"), ("npy", "qdp_compressed")):
            path = root / f"fermion-{fmt}-{layout}.{fmt}"
            tools.write_fermion(path, fermion, fmt=fmt, layout=layout)
            back, _ = tools.read_fermion(path)
            assert back.shape == fermion.shape
            assert np.array_equal(back, fermion)


def test_eigenvector_round_trip():
    _, _, eigen = _arrays()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for fmt, layout in (("h5", "qcu"), ("npy", "qdp"), ("npz", "qdp")):
            path = root / f"eigen-{fmt}-{layout}.{fmt}"
            tools.write_laplace_eigen(path, eigen, fmt=fmt, layout=layout)
            back, _ = tools.read_laplace_eigen(path)
            assert back.shape == eigen.shape
            assert np.array_equal(back, eigen)


if __name__ == "__main__":
    test_gauge_formats_round_trip()
    test_fermion_full_and_compressed_round_trip()
    test_eigenvector_round_trip()
    print("CONVERT_CONTRACTS PASS")
