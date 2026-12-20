#!/usr/bin/env python3
"""QUDA gauss-gauge single-function entry; first validates the QDP<->PyQCU gauge layout."""
from pyqcu.testing.quda.common import layout_roundtrip, identity_gauge, pyqcu_gauge_to_quda, quda_status, run_setup

def main(argv=None):
    args, report = run_setup(__doc__ or "QUDA Gauss gauge 单测", __doc__, argv=argv, total=1)
    r = report.run("QDP 布局往返", layout_roundtrip)
    print({"function":"gauss-gauge", **r, "quda":quda_status(), "status":"layout-reference", "lattice":list(args.lat)})
    assert r["gauge_error"] == 0.0 and r["fermion_error"] == 0.0
    report.finish("PASS")
    return 0

def test_gauss_gauge_layout(): assert main() == 0
if __name__ == "__main__": raise SystemExit(main())
