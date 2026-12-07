#!/usr/bin/env python3
"""Contract tests for the LIME slab reader used by the production worker.

A small synthetic QIO/LIME field is written to a temporary file, then each
rank-style slab read must equal the corresponding slice of a full read.  This
locks the ``(lt, lz, ly, lx, 4, 3, 3)`` memory order and the QDP output
layout without touching any multi-GB production file.
"""
from __future__ import annotations

import numpy as np
import pytest

from pyqcu.testing.simple._lime import (
    read_lime_gauge,
    read_lime_gauge_slab,
    write_lime_gauge,
)


def _random_gauge(lat=(4, 4, 4, 8)) -> np.ndarray:
    rng = np.random.default_rng(7)
    lx, ly, lz, lt = lat
    raw = rng.normal(size=(4, lt, lz, ly, lx, 3, 3)) + 1j * rng.normal(
        size=(4, lt, lz, ly, lx, 3, 3))
    return np.ascontiguousarray(raw, dtype=np.complex128)


def test_full_read_roundtrip(tmp_path):
    gauge = _random_gauge()
    path = tmp_path / "g.lime"
    write_lime_gauge(path, gauge)
    full = read_lime_gauge(path)
    assert full.shape == gauge.shape
    assert np.array_equal(full, gauge)


def test_slab_equals_full_slice(tmp_path):
    gauge = _random_gauge((6, 6, 6, 8))
    path = tmp_path / "g.lime"
    write_lime_gauge(path, gauge)
    full = read_lime_gauge(path)  # [dir,t,z,y,x,3,3]

    cases = [
        ((0, 0, 0, 0), (3, 3, 3, 4)),
        ((3, 3, 3, 4), (3, 3, 3, 4)),
        ((2, 1, 4, 2), (2, 3, 2, 4)),
    ]
    for starts, shape in cases:
        x0, y0, z0, t0 = starts
        nx, ny, nz, nt = shape
        reference = np.ascontiguousarray(
            full[:, t0:t0 + nt, z0:z0 + nz, y0:y0 + ny, x0:x0 + nx])
        slab = read_lime_gauge_slab(path, starts, shape)
        assert slab.shape == reference.shape
        assert np.array_equal(slab, reference), (starts, shape)


def test_bad_slab_is_rejected(tmp_path):
    gauge = _random_gauge()
    path = tmp_path / "g.lime"
    write_lime_gauge(path, gauge)
    with pytest.raises(ValueError):
        read_lime_gauge_slab(path, (3, 0, 0, 0), (5, 4, 4, 4))
    with pytest.raises(ValueError):
        read_lime_gauge_slab(path, (-1, 0, 0, 0), (2, 2, 2, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
