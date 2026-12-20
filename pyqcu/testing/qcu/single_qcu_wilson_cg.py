#!/usr/bin/env python3
"""Single-function test: applyWilsonCgQcu, accepted using the PyTorch Wilson true residual."""
from pyqcu.testing.qcu.single_qcu_wilson_bistabcg import run
if __name__ == "__main__": raise SystemExit(run("applyWilsonCgQcu", doc=__doc__))
