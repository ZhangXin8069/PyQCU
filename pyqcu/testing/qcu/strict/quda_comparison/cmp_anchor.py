"""quda_comparison G4.1 convention anchor: cross-validate both solutions with the Python reference full operator M residual.

The relative norm of r_x = b - M x determines whether each side's solution is self-consistent under "the same operator definition":
  - if both quda and PyQCU solutions have small residuals under Python-M -> operators are equivalent; the difference comes from solver tolerance
  - if only one side is small -> that side agrees with the Python-M convention; the other side has scale/layout misalignment
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pyqcu.testing.qcu.strict.quda_comparison.common import LAT_DEFAULT, MASS_DEFAULT, load_gauge_h5
from pyqcu import tools
from pyqcu.torch import dslash

OUT = Path(__file__).resolve().parent / "out"


def full_res(x_full_dev, U_full, cl, src_full, kappa):
    """dev84 recipe: ||give_wilson+give_clover - b|| / ||b||."""
    r = dslash.give_wilson(x_full_dev, U_full, kappa, True) \
        + dslash.give_clover(x_full_dev, cl) - src_full
    return float(tools.norm(r) / tools.norm(src_full))


KAPPA = None


def main():
    lat = LAT_DEFAULT
    mass = MASS_DEFAULT
    kappa = 1.0 / (2 * mass + 8)
    g_dev = load_gauge_h5(lat, mass, device="cuda")
    U_full = tools.poooxyzt2oooxyzt(g_dev)
    cl = dslash.make_clover(U_full, kappa=kappa)

    npz_b = np.load(OUT / "qcu_clover_solve.npz")
    b_eo = torch.from_numpy(npz_b["b_eo"]).to("cuda")
    src = tools.poooxyzt2oooxyzt(b_eo)
    x_qcu = tools.poooxyzt2oooxyzt(torch.from_numpy(npz_b["x_eo"]).to("cuda"))

    print(f"rel_res(dev84配方, x_qcu_cpp)={full_res(x_qcu, U_full, cl, src, kappa):.3e}")

    f = OUT / "quda_clover_solve.npz"
    if f.exists():
        x_quda_np = np.load(f)["x_scxyzt"]
        x_quda = torch.from_numpy(x_quda_np).to("cuda").to(torch.complex64)
        print(f"rel_res(dev84配方, x_quda)   ={full_res(x_quda, U_full, cl, src, kappa):.3e}")
        rd = float(tools.norm((x_quda - x_qcu).ravel()) / tools.norm(x_qcu))
        print(f"rel_diff(x_quda, x_qcu_cpp)={rd:.3e}")


if __name__ == "__main__":
    main()
