"""quda_comparison multithreaded multi-GPU MultiGrid comparison and performance runner.

TEST-ONLY: this runner explicitly opts into ``MultiGpuMultigrid`` for
consistency/throughput evidence. Production CUDA uses one Python process =
one MPI rank = one GPU/DCU/GPGPU and MPI lattice domain decomposition.

Default configuration matches project convention: V100 single-thread as baseline, P100×2 (one thread per GPU)
as parallel configuration; both use the same gauge, same E=12 33-tensor cache, and same
MultiGpuMultigrid parameters. Results written to ``out/multigpu.json``.

Usage:
  source ./env.sh
  python pyqcu/testing/qcu/strict/quda_comparison/run_multigpu.py
  python pyqcu/testing/qcu/strict/quda_comparison/run_multigpu.py --devices 1 2 --single-device 0

This script measures parallel throughput/thread isolation; it does not mislabel single-GPU times from different GPU models as
pure algorithm speedup; the report also records single-thread and per-thread real timings.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(HERE))

from pyqcu.testing.qcu.strict.quda_comparison.common import DATA_DIR, LAT_DEFAULT, MASS_DEFAULT  # noqa: E402
from pyqcu.cuda._multi_gpu import MultiGpuMultigrid  # noqa: E402


OUT = HERE / "out"


def _find_devices():
    v100 = []
    p100 = []
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        if "V100" in name:
            v100.append(i)
        if "P100" in name:
            p100.append(i)
    return v100, p100


def _run_one(label, device_ids, args):
    """Run inside one MultiGpuMultigrid instance and collect all numerical metrics."""
    t0 = time.perf_counter()
    mg = MultiGpuMultigrid(
        lat_size=list(args.lat), mass=args.mass, atol=args.atol,
        num_levels=2, dof_list=[12, 12], mg_grid=[2, 2, 2, 2],
        num_restart=args.num_restart, coarse_max_iter=args.coarse_max_iter,
        coarse_tol_factor=args.coarse_tol_factor, nv_iters=1,
        nthreads=len(device_ids), device_ids=list(device_ids),
        use_cache=True, cache_dir=str(args.cache_dir), verbose=args.verbose,
        seed=args.seed,
    )
    result = mg.solve()
    wall = time.perf_counter() - t0
    consistency = mg.verify_consistency(tol=args.consistency_tol)
    threads = []
    for item in result["threads"]:
        ref = item["ref"]
        sol = item["mg"]
        max_ref = float(ref.abs().max().item())
        max_diff = float((sol - ref).abs().max().item())
        threads.append({
            "tid": int(item["tid"]),
            "device": int(item["device"]),
            "device_name": torch.cuda.get_device_name(int(item["device"])),
            "mg_s": float(item["mg_time"]),
            "ref_s": float(item["ref_time"]),
            "mg_vs_ref_max_abs": max_diff,
            "mg_vs_ref_rel_max": max_diff / max(max_ref, 1e-30),
        })
    row = {
        "label": label,
        "device_ids": [int(d) for d in device_ids],
        "wall_s": float(wall),
        "mg_parallel_wall_s": max(t["mg_s"] for t in threads),
        "ref_parallel_wall_s": max(t["ref_s"] for t in threads),
        "threads": threads,
        "consistency": consistency,
    }
    # Drop CPU result tensors and force the C++/PyTorch allocations to be
    # released before the next GPU configuration runs in this process.
    del mg, result
    gc.collect()
    for dev_id in device_ids:
        with torch.cuda.device(int(dev_id)):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=int, nargs=4, default=LAT_DEFAULT)
    ap.add_argument("--mass", type=float, default=MASS_DEFAULT)
    ap.add_argument("--atol", type=float, default=1e-6)
    ap.add_argument("--single-device", type=int, default=None)
    ap.add_argument("--devices", type=int, nargs="+", default=None)
    ap.add_argument("--num-restart", type=int, default=3)
    ap.add_argument("--coarse-max-iter", type=int, default=15)
    ap.add_argument("--coarse-tol-factor", type=float, default=1e3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--consistency-tol", type=float, default=1e-5)
    ap.add_argument("--cache-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--only", choices=("all", "single", "multi"), default="all")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA 设备")
    v100, p100 = _find_devices()
    single = ([args.single_device] if args.single_device is not None
              else v100[:1])
    multi = list(args.devices) if args.devices is not None else p100[:2]
    if args.only in ("all", "single") and len(single) != 1:
        raise RuntimeError(f"需要一张 V100 作为基线，发现 {v100}")
    if args.only in ("all", "multi") and len(multi) < 2:
        raise RuntimeError(f"需要两张 P100 进行多卡测试，发现 {p100}")
    if list(args.lat) != LAT_DEFAULT:
        # Only allow using an existing E=12 cache; if the user changes lattices, prepare the cache explicitly first.
        print(f"[multigpu] lat={args.lat}; 将从 {args.cache_dir} 查找对应缓存",
              flush=True)

    report = {
        "lat": list(args.lat), "mass": args.mass, "atol": args.atol,
        "num_levels": 2, "dof_list": [12, 12], "mg_grid": [2, 2, 2, 2],
        "num_restart": args.num_restart,
        "coarse_max_iter": args.coarse_max_iter,
        "coarse_tol_factor": args.coarse_tol_factor,
        "seed": args.seed,
        "cache_dir": str(args.cache_dir),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": {},
    }
    if args.only in ("all", "single"):
        print(f"[multigpu] single V100 device={single[0]}", flush=True)
        report["results"]["single_v100"] = _run_one("single_v100", single, args)
    if args.only == "all":
        # Only a single-GPU baseline of the same P100 model can be used to judge thread parallel efficiency; V100
        # single-GPU is only a cross-model reference and cannot replace that baseline.
        p100_single = [multi[0]]
        print(f"[multigpu] single P100 device={p100_single[0]}", flush=True)
        report["results"]["single_p100"] = _run_one(
            "single_p100", p100_single, args)
    if args.only in ("all", "multi"):
        print(f"[multigpu] multi GPU devices={multi}", flush=True)
        report["results"]["multi_p100"] = _run_one("multi_p100", multi, args)
    if "single_p100" in report["results"] and "multi_p100" in report["results"]:
        a = report["results"]["single_p100"]["mg_parallel_wall_s"]
        b = report["results"]["multi_p100"]["mg_parallel_wall_s"]
        report["parallel_speedup_single_p100_over_p100x2"] = a / max(b, 1e-30)
    if "single_v100" in report["results"] and "multi_p100" in report["results"]:
        a = report["results"]["single_v100"]["mg_parallel_wall_s"]
        b = report["results"]["multi_p100"]["mg_parallel_wall_s"]
        report["cross_model_ratio_v100_over_p100x2"] = a / max(b, 1e-30)
        report["mg_vs_ref_speedup_single_v100"] = (
            report["results"]["single_v100"]["ref_parallel_wall_s"] / max(a, 1e-30))
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "multigpu.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"[result] {path}")
    ok = all(v["consistency"]["all_pass"] for v in report["results"].values())
    return report, ok


if __name__ == "__main__":
    _, success = main()
    raise SystemExit(0 if success else 1)
