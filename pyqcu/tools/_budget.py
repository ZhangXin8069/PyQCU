"""GPU memory / RAM / disk budget model (large-lattice feasibility prediction).

Consolidated from pyqcu/testing/qcu/multigrid/scaling/budget.py (primary version, including the physical basis) and
logs/test11/main.py::vram_model/rss_model/disk_cache_bytes/budget_table/fit_from_bench
(16/32GB tier fractions folded into the vram_gb parameter; E is parameterized -- the latest suite's DOF_LIST uses E=24, pass it explicitly).
The scaling suite was removed on 2026-10-15; this module is the canonical location of its budget model.

Physical basis (c64 = 8 B per complex element, V = Lx*Ly*Lz*Lt total lattice sites, V/2 per sublattice after parity splitting):

  tensor                    shape                        bytes per lattice site
  -------------------------------------------------------------------------
  g  gauge field            [2,3,3,4,V/2]               288
  fi/fo_ref/fo_mg (x3)      [2,4,3,V/2] x3              288
  ce/coo/cei/coi (x4)       [4,3,4,3,V/2] x4            2304
  lonv (L1)                 [48,12,V/2]                 2304
  hnn (L1)                  [2,4,48,48,Vc], Vc=V/32     4608
  hdg (L1)                  [2,2,6,48,48,Vc]            13824
  sit (L1)                  [48,48,Vc]                  576
  -------------------------------------------------------------------------
  subtotal                                               24192 ~= 23.6 KB/V

C++ LatticeSet scratch (per set_index: device_vec0/1/2 etc., ~6 SC fields + r/b/p/v/s/t/
x_o etc.) and solver intermediates are extrapolated with a measured calibration
coefficient alpha: VRAM(V) = alpha*V + beta.
"""
import json
import os
from typing import Dict, List, Optional, Tuple

# Constants per lattice volume (c64, 2L, E=48)
CONST_PER_V = 24192.0   # bytes per lattice point (Python-side tensors, see table above)
ALPHA_DEFAULT = 2.6     # combined calibration coefficient (KB/V, including C++ scratch and solver intermediates), fitted from measurements
BETA_DEFAULT = 512.0    # fixed overhead in MB (CUDA context, caches, Python environment)

LATTICES = {
    "local": [(8, 8, 8, 16), (8, 16, 16, 16), (16, 16, 16, 16)],
    "cluster": [(16, 32, 32, 32), (16, 32, 32, 64), (24, 32, 32, 64)],
}


def disk_cache_bytes(v: float, levels: int = 2, E: int = 48,
                     E_prev: int = 12) -> float:
    """Predict disk usage (bytes) of the nullvec cache (lonv/hnn/hdg/sit, stored on CPU).

    lonv shape [E,E_prev,V/2]; hnn/hdg/sit are 33-tensor stencils (Vc=V/32).
    """
    Vc = v / 32.0
    lonv = E * E_prev * v / 2 * 8
    hnn = 2 * 4 * E * E * Vc * 8
    hdg = 2 * 2 * 6 * E * E * Vc * 8
    sit = E * E * Vc * 8
    return (lonv + hnn + hdg + sit) * levels


def vram_model(v: float, alpha_kb_per_v: float = ALPHA_DEFAULT,
               beta_mb: float = BETA_DEFAULT) -> float:
    """Predict peak GPU memory (MB) -- cold peak (including coarse-operator construction)."""
    return CONST_PER_V * v / 1e6 + alpha_kb_per_v * v / 1024.0 + beta_mb


def vram_model_warm(v: float, alpha_kb_per_v: float = ALPHA_DEFAULT,
                    beta_mb: float = BETA_DEFAULT) -> float:
    """Predict peak GPU memory (MB) -- warm peak (nullvec cache hit, solve only).

    Resident coarse-operator tensors (lonv/hnn/hdg/sit, 24.2 KB/V) + solver intermediates
    (measured ref phase ~alpha/11 KB/V), plus the calibrated C++ scratch term.
    """
    return (CONST_PER_V * v / 1e6 +
            (alpha_kb_per_v / 11.0) * v / 1024.0 + beta_mb)


def rss_model(v: float, alpha_ram_kb_per_v: float = 5.0,
              beta_ram_mb: float = 1200.0) -> float:
    """Predict process peak RSS (MB) -- coarse-operator CPU copies + Python/PyTorch environment."""
    return alpha_ram_kb_per_v * v / 1024.0 + beta_ram_mb


def fit_from_bench(bench_path: Optional[str] = None,
                   log_dir: Optional[str] = None) -> Optional[Tuple[float, float]]:
    """Linearly fit alpha from measured bench json (results[].lattice/.peak_vram_mb).

    Returns (alpha_kb_per_v, beta_mb); returns None if fewer than two data points or the file is missing.
    """
    path = bench_path or os.path.join(
        log_dir or os.path.join(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))), "logs"),
        "bench.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    pts = [(r["lattice"], r.get("peak_vram_mb")) for r in data.get("results", [])
           if r.get("peak_vram_mb")]
    if len(pts) < 2:
        return None
    import numpy as np
    Vs = np.array([L[0] * L[1] * L[2] * L[3] for L, _ in pts], dtype=float)
    y = np.array([m for _, m in pts], dtype=float)
    # VRAM(MB) = a*V + b; a = CONST_PER_V/1e6 + alpha/1024 -> solve for alpha
    a, b = np.polyfit(Vs, y, 1)
    alpha = (a * 1e6 - CONST_PER_V) / (1e6 / 1024.0)
    return (float(alpha), float(b))


def budget_table(mode: str = "cluster", vram_gb: int = 32,
                 alpha: Optional[float] = None,
                 beta: Optional[float] = None,
                 levels: int = 2, E: int = 48) -> List[Dict]:
    """Budget table: predicted GPU memory/RSS/disk usage and tier fraction for each lattice."""
    if alpha is None:
        alpha = ALPHA_DEFAULT
    if beta is None:
        beta = BETA_DEFAULT
    rows = []
    for L in LATTICES[mode]:
        V = L[0] * L[1] * L[2] * L[3]
        vram_cold = vram_model(V, alpha, beta)
        vram_warm = vram_model_warm(V, alpha, beta)
        rss = rss_model(V)
        disk = disk_cache_bytes(V, levels=levels, E=E)
        rows.append({"lattice": list(L), "V": V,
                     "pred_vram_mb": round(vram_cold),
                     "pred_vram_warm_mb": round(vram_warm),
                     "pred_rss_mb": round(rss),
                     "pred_disk_mb": round(disk / 1e6, 1),
                     "vram_frac": round(vram_cold / (vram_gb * 1024), 3),
                     "vram_warm_frac": round(vram_warm / (vram_gb * 1024), 3),
                     "rss_frac_512g": round(rss / (512 * 1024), 3),
                     "vram_gb": vram_gb})
    return rows
