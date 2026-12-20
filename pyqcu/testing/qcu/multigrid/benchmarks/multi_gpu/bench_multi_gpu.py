#!/usr/bin/env python3
"""
volume32_2 multi-GPU parallel validation — P100*2 vs V100 single GPU
TEST-ONLY: explicit MultiGpuMultigrid test; production CUDA uses one Python
process = one MPI rank = one GPU/DCU/GPGPU.
- Single GPU V100: 1 thread cuda:0
- Dual GPU P100: 2 threads cuda:1,2 (torch does not support sm_60, so the main thread pre-generates gauge/coarse on V100 then copies)
- Reference: single-thread MG vs dual-thread MG consistency (rel <1e-5)
"""
import os, sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))
import torch
from pyqcu.cuda._multi_gpu import MultiGpuMultigrid

LAT = [16,32,32,48]  # Target lattice; 8×8×8×16 for quick validation (single-thread 0.43s)
MASS = 0.05
ATOL = 1e-6

def run_single():
    print("=== Single V100 (1 thread, cuda:0) ===")
    mg = MultiGpuMultigrid(lat_size=LAT, mass=MASS, atol=ATOL, num_levels=2, dof_list=[12,12], mg_grid=[2,2,2,2],
                           num_restart=3, coarse_max_iter=15, coarse_tol_factor=1e3, nv_iters=1,
                           nthreads=1, device_ids=[0], use_cache=True, cache_dir=str(ROOT/"data"), verbose=True)
    res = mg.solve()
    print(f"single mg_time {[r['mg_time'] for r in res['threads']]} ref { [r['ref_time'] for r in res['threads']]}")
    cons = mg.verify_consistency(tol=1e-5)
    print(f"consistency {cons}")
    return res, cons

def run_multi():
    print("=== Multi P100*2 (2 threads, cuda:1,2) ===")
    # The main thread still generates on V100; workers solve on P100 (libqcu.so includes sm_60)
    mg = MultiGpuMultigrid(lat_size=LAT, mass=MASS, atol=ATOL, num_levels=2, dof_list=[12,12], mg_grid=[2,2,2,2],
                           num_restart=3, coarse_max_iter=15, coarse_tol_factor=1e3, nv_iters=1,
                           nthreads=2, device_ids=[1,2], use_cache=True, cache_dir=str(ROOT/"data"), verbose=True)
    res = mg.solve()
    print(f"multi mg_time {[r['mg_time'] for r in res['threads']]}")
    cons = mg.verify_consistency(tol=1e-5)
    print(f"consistency {cons}")
    return res, cons

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single","multi","both"], default="both")
    args=parser.parse_args()
    os.environ["QCU_LOG_DIR"]=str(ROOT/"logs"/"volume32_2")
    Path(ROOT/"logs"/"volume32_2").mkdir(parents=True, exist_ok=True)
    if args.mode in ("single","both"):
        try:
            r,c = run_single()
            with open(ROOT/"logs"/"volume32_2"/"multi_single.json","w") as f:
                json.dump({"res":str(r),"cons":c},f,indent=2)
        except Exception as e:
            import traceback; traceback.print_exc()
    if args.mode in ("multi","both"):
        try:
            r,c = run_multi()
            with open(ROOT/"logs"/"volume32_2"/"multi_double.json","w") as f:
                json.dump({"res":str(r),"cons":c},f,indent=2)
        except Exception as e:
            import traceback; traceback.print_exc()
