#!/usr/bin/env python3
"""PyQCU drop-in replacement for the refer/sush full perambulator script.

Physics and file convention (same as ``perambulator.beta6.41_mu-0.2334_ms-0.2030_L64x128.async.py``):

* MPI process grid ``grid_size`` (default ``[1,1,1,16]``); each rank owns a
  rank-local gauge slab ``[3,3,4,lx,ly,lz,lt]`` loaded from the LIME/QIO file
  with ``pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC``.
* One stout smearing pass on the local gauge via ``pyqcu.stout_smear``
  (torch/cuda/kupl backend selectable; the default is the native backend
  matching the tensor device).
* For every source time ``t`` in ``t_list`` and every source eigenvector
  ``e`` in ``source_range`` a four-spin spin-diagonal right-hand side is
  solved on the shared setup hierarchy ``pyqcu.mrhs``.  ``mrhs_batch<=4``
  solves one ``(t, eigen)`` task per call; ``mrhs_batch`` 8/12 groups two or
  three tasks (all tasks when smaller) into one multi-RHS source list with
  explicit ``mrhs_solve[tasks=all]`` timing and ``batch_sizes`` reporting.  The four-spin
  solutions are contracted with all local sink eigenvectors above every local
  time slice through
  ``pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt``
  and gathered/reduced by
  ``pyqcu.save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE``.
* Output files are ``<out_prefix>/light/<conf_id>/t<t:03d>_<eigen_name>.npy``
  with global layout ``[T_sink, spin_out=4, spin_in=4, eigen_sink, eigen_source]``
  (``TSSEE``; every sink time is retained, unlike the huzc 12SC propagator).

The script uses only shipped :mod:`pyqcu` public facades/helpers; it never
imports ``pyqcu.testing``.  The remote reference paths are kept as defaults so
the same invocation works on the original analysis machine, and ``--lime`` /
``--eigen-dir`` / ``--out-prefix`` / ``--lat`` / ``--grid`` allow running on
other clusters (for example AC9R's ``data/l24-prod`` production input).

Example (AC9R L24 production smoke; one eigenvector npy at t=0):

    mpirun -np 4 python refer/sush/runs/perambulator...async-qcu.py \
        --conf-id 9950 --lat 24 24 24 64 --grid 1 1 1 4 \
        --lime data/l24-prod/gauge...h5?  # use --gauge-h5, or LIME below
        --eigen-file data/l24-prod/eigvec_L24_t0_c128.npy \
        --eigen-file-time 0 --t-list 0 --source-range 0 \
        --out-prefix data/tmp/l24-sush-qcu
"""
from __future__ import annotations

import argparse
import json
import threading
import math
import os
import sys
from time import perf_counter
from pathlib import Path

import numpy as np


class _PeakMemSampler:
    """Sample torch.cuda.mem_get_info continuously to capture transient peaks."""

    def __init__(self, torch_module, device, interval: float = 0.01):
        self.torch = torch_module
        self.device = device
        self.interval = float(interval)
        self._stop = threading.Event()
        self._thread = None
        self.min_free = None
        self.total = None
        self.samples = 0

    def start(self):
        try:
            self.torch.cuda.reset_peak_memory_stats(self.device)
        except Exception:
            pass
        self._stop.clear()
        self.min_free = None
        self.total = None
        self.samples = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                free, total = self.torch.cuda.mem_get_info(self.device)
                free = int(free)
                total = int(total)
                if self.min_free is None or free < self.min_free:
                    self.min_free = free
                    self.total = total
                self.samples += 1
            except Exception:
                pass
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        max_alloc = max_res = None
        try:
            max_alloc = int(self.torch.cuda.max_memory_allocated(self.device))
            max_res = int(self.torch.cuda.max_memory_reserved(self.device))
        except Exception:
            pass
        peak_used = (self.total - self.min_free
                     if self.min_free is not None and self.total is not None
                     else None)
        return {"min_free": self.min_free, "total": self.total,
                "peak_used": peak_used, "samples": self.samples,
                "torch_max_allocated": max_alloc,
                "torch_max_reserved": max_res}


# Reference defaults (kept verbatim so the remote invocation is unchanged).
GRID_SIZE = [1, 1, 1, 16]
LATT_SIZE = [64, 64, 64, 128]
NE, NS, NC = 300, 4, 3
SOURCE_RANGE = range(300)
T_LIST = range(0, 128, 1)
PROJECT_PATH = "/public/home/sush/EasyDistillation"
FILE_PATH = (
    "/public/home/sunp/sunpeng_public/HMC_2026_01_09/"
    "hmc_tune_sunpeng_v3_fix_mass_2334_2030_b6.41_u0_64_128/"
    "beta6.41_mu-0.2334_ms-0.2030_L64x128_cfg_"
)
EIGEN_PATH = "/public/group/lqcd/sush/eigenvectors/beta6.41_mu-0.2334_ms-0.2030_L64x128"
OUT_PREFIX = "/nexdata/project/lqcd/sush/perambulators/beta6.41_mu-0.2334_ms-0.2030_L64x128"
EIGEN_NAME = "e300_stout_smear_10_0.12"
CONF_T_LIST = {
    2340: list(range(128)),
    2460: list(range(62, 128)),
    2700: list(range(128)),
    2780: [127], 2800: [78, 127], 2820: [56, 127], 2840: [60, 127],
    2860: [127], 2880: [127], 2900: [127], 2920: [127], 2940: [127],
    2980: [127], 3020: [127], 3040: [66, 128, 1], 3060: [92, 128, 1],
    3080: [71, 128, 1],
}


def _torch():
    import torch
    return torch


def _mpi():
    from mpi4py import MPI
    return MPI.COMM_WORLD


def _plan_batch_tasks(t_list, source_range, mrhs_batch, ne_sink):
    """Return (tasks, use_task_groups, field_count) for mrhs batch planning.

    Each (t_source, eigen_index, column) task owns four spin fields.  Batches
    <=4 solve one task (4 fields) per mrhs call; batches >4 put all tasks in
    one source list so tail-aware batching can group fields across tasks.
    """
    tasks = [
        (int(t_source), int(eigen_index), column)
        for t_source in t_list
        for column, eigen_index in enumerate(source_range)
    ]
    for _t_source, eigen_index, _column in tasks:
        if eigen_index < 0 or eigen_index >= int(ne_sink):
            raise ValueError(
                f"source eigen index {eigen_index} outside [0,{ne_sink})")
    use_task_groups = int(mrhs_batch) > 4
    field_count = 4 * len(tasks) if use_task_groups else 4
    if int(mrhs_batch) > field_count:
        raise ValueError(
            f"--mrhs-batch {mrhs_batch} exceeds available source fields "
            f"{field_count}")
    return tasks, use_task_groups, field_count


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("conf_id", nargs="?", type=int, default=None,
                   help="configuration id (reference positional argument)")
    p.add_argument("--conf-id", dest="conf_id_opt", type=int, default=None)
    p.add_argument("--lat", nargs=4, type=int, default=LATT_SIZE)
    p.add_argument("--grid", nargs=4, type=int, default=GRID_SIZE)
    p.add_argument("--lime", default=None,
                   help="explicit LIME/QIO gauge path (overrides reference path)")
    p.add_argument("--gauge-h5", default=None,
                   help="explicit canonical HDF5 gauge [3,3,4,X,Y,Z,T]")
    p.add_argument("--gauge-already-smeared", action="store_true")
    p.add_argument("--eigen-dir", default=EIGEN_PATH)
    p.add_argument("--eigen-name", default=EIGEN_NAME)
    p.add_argument("--eigen-file", default=None,
                   help="single npy eigenvector file (optional production mode)")
    p.add_argument("--eigen-file-time", type=int, default=None,
                   help="global t at which --eigen-file is defined (other sink "
                        "times zero)")
    p.add_argument("--out-prefix", default=OUT_PREFIX)
    p.add_argument("--source-range", nargs="+", type=int, default=None)
    p.add_argument("--t-list", nargs="+", type=int, default=None)
    p.add_argument("--mass", type=float, default=-0.2334)
    p.add_argument("--csw", type=float, default=1.140825606017)
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--dtype", choices=("c128", "c64"), default="c128",
                   help="complex field precision (c64 halves HBM for L48)")
    p.add_argument("--acceptance-tol", type=float, default=1e-8)
    p.add_argument("--cpu-gauge", action="store_true",
                   help="keep the input gauge on host for hierarchy setup")
    p.add_argument("--mrhs-batch", type=int, default=4,
                   help="RHS fields per mrhs batch (1/4 per task; 8/12 group "
                        "2/3 tasks across t/eigen columns)")
    p.add_argument("--solver", choices=("multigrid", "bicgstab"),
                   default="multigrid",
                   help="native solver: Legacy-MG or standalone Clover BiCGStab")
    p.add_argument("--mixed-precision", action="store_true",
                   help="enable native c128 mixed-precision standalone BiCGStab")
    p.add_argument("--tune-solver", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="tune outer/mu_pre/mu_post with real solves")
    p.add_argument("--tune-budget", type=float, default=600.0)
    p.add_argument("--tune-repeat", type=int, default=1)
    p.add_argument("--tune-cache", default=None)
    p.add_argument("--tune-force", action="store_true")
    p.add_argument("--max-iter", type=int, default=10000)
    p.add_argument("--stout-nstep", type=int, default=1)
    p.add_argument("--stout-rho", type=float, default=0.125)
    p.add_argument("--stout-dir-ignore", type=int, default=4)
    p.add_argument("--stout-backend", choices=("auto", "torch", "cuda", "kupl"),
                   default="auto")
    p.add_argument("--backend", choices=("torch", "kupl", "cuda"), default="torch")
    p.add_argument("--device", default="auto")
    p.add_argument("--levels", type=int, default=2)
    p.add_argument("--dof", nargs="+", type=int, default=[12, 20])
    p.add_argument("--mg-grid", nargs=4, type=int, default=[4, 4, 4, 4])
    p.add_argument("--min-size", type=int, default=2)
    p.add_argument("--nv-iters", type=int, default=3)
    p.add_argument("--nv-tol", type=float, default=1e-2)
    p.add_argument("--restart", type=int, default=5)
    p.add_argument("--coarse-max-iter", type=int, default=8)
    p.add_argument("--coarse-tol-factor", type=float, default=1e9)
    p.add_argument("--outer", choices=("bicgstab", "ca-gcr", "fgmres"),
                   default="fgmres")
    p.add_argument("--smoother", choices=("default", "mr", "chebyshev"),
                   default="mr")
    p.add_argument("--mu-pre", type=int, default=0)
    p.add_argument("--mu-post", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-h5", action="store_true")
    p.add_argument("--skip-postprocess", action="store_true",
                   help="T7 compromise: stop after solve/residual gate, "
                        "skip contraction/save")
    args = p.parse_args(argv)
    if args.conf_id is None:
        args.conf_id = args.conf_id_opt
    elif args.conf_id_opt is not None and int(args.conf_id_opt) != int(args.conf_id):
        p.error("positional conf_id and --conf-id disagree")
    if args.source_range is None:
        args.source_range = list(SOURCE_RANGE)
    if args.t_list is None:
        if args.conf_id in CONF_T_LIST:
            args.t_list = list(CONF_T_LIST[args.conf_id])
        else:
            args.t_list = list(T_LIST)
    if (args.cpu_gauge and not args.gauge_already_smeared
            and int(args.stout_nstep) > 0):
        p.error("--cpu-gauge requires --gauge-already-smeared or "
                "--stout-nstep 0")
    if int(args.mrhs_batch) < 1:
        p.error("--mrhs-batch must be >= 1")
    if args.solver != "multigrid" and args.tune_solver:
        p.error("--tune-solver requires --solver multigrid")
    if args.mixed_precision and args.solver != "bicgstab":
        p.error("--mixed-precision requires --solver bicgstab")
    if int(args.tune_repeat) < 1 or float(args.tune_budget) <= 0.0:
        p.error("--tune-repeat must be >= 1 and --tune-budget > 0")
    return args


def _torch_device(name: str, torch, rank: int = 0, size: int = 1):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if size > 1:
            from mpi4py import MPI
            local_comm = MPI.COMM_WORLD.Split_type(MPI.COMM_TYPE_SHARED)
            try:
                local_rank = int(local_comm.Get_rank())
            finally:
                local_comm.Free()
            os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)
            visible = int(torch.cuda.device_count())
            if visible < 1 or local_rank >= visible:
                raise RuntimeError(
                    f"MPI local rank {local_rank} has no private CUDA device "
                    f"(visible={visible})")
            device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    return device


def _normalize_eigen(array: np.ndarray, local_shape: tuple[int, int, int],
                     expected_ne: int | None = None,
                     full_spatial: tuple[int, int, int] | None = None,
                     coord=None) -> np.ndarray:
    """Return ``[Ne, 3, lx, ly, lz]`` from a local or global npy array."""
    arr = np.asarray(array)
    if not np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"eigenvector must be complex, got {arr.dtype}")
    lx, ly, lz = local_shape
    if full_spatial is not None and coord is not None:
        fx, fy, fz = (int(v) for v in full_spatial)
        x0, y0, z0 = (int(coord[i]) * local_shape[i] for i in range(3))
        if arr.ndim == 4 and arr.shape == (3, fx, fy, fz):
            arr = np.ascontiguousarray(
                arr[:, x0:x0 + lx, y0:y0 + ly, z0:z0 + lz])
        elif arr.ndim == 5 and arr.shape[1:] == (3, fx, fy, fz):
            arr = np.ascontiguousarray(
                arr[:, :, x0:x0 + lx, y0:y0 + ly, z0:z0 + lz])
        elif (arr.ndim == 5 and arr.shape[1:4] == (fz, fy, fx)
              and arr.shape[4] == 3):
            arr = np.transpose(arr, (0, 4, 3, 2, 1))
            arr = np.ascontiguousarray(
                arr[:, :, x0:x0 + lx, y0:y0 + ly, z0:z0 + lz])
    if arr.ndim == 4 and arr.shape == (3, lx, ly, lz):
        arr = arr[None]
    elif arr.ndim == 5:
        if arr.shape[1:] == (3, lx, ly, lz):
            # PyQCU canonical local layout [Ne, 3, x, y, z]
            pass
        elif arr.shape[-1] == 3 and arr.shape[1:4] == (lz, ly, lx):
            # reference load_compress layout: [Ne, z, y, x, C]
            arr = np.transpose(arr, (0, 4, 3, 2, 1))
        elif arr.shape[0] == 3 and arr.shape[2:] == (lx, ly, lz):
            # [Ne? no leading 3] ambiguous; reject rather than guess
            raise ValueError(
                f"ambiguous 5D eigenvector shape {arr.shape}; expected "
                f"[Ne,3,{lx},{ly},{lz}] or reference [Ne,{lz},{ly},{lx},3]")
        else:
            raise ValueError(
                f"cannot interpret eigenvector shape {arr.shape} for local spatial "
                f"shape {(lx, ly, lz)}")
    else:
        raise ValueError(
            f"eigenvector array must be [3,x,y,z] or [Ne,z,y,x,3], got {arr.shape}")
    arr = np.ascontiguousarray(arr, dtype=np.complex128)
    if expected_ne is not None and arr.shape[0] != expected_ne:
        raise ValueError(
            f"eigenvector count {arr.shape[0]} does not match Ne={expected_ne}")
    return arr


def _load_local_eigens(args, rank: int, coord, local_shape, lt: int, torch,
                       device, dtype):
    lx, ly, lz = local_shape[:3]
    full_spatial = tuple(int(v) for v in args.lat[:3])
    if args.eigen_file:
        array = _normalize_eigen(np.load(args.eigen_file, allow_pickle=False),
                                 (lx, ly, lz), full_spatial=full_spatial,
                                 coord=coord)
        # Optional production single-eigen mode: fill every local slice, or
        # only the slice matching --eigen-file-time.
        by_time = []
        for local_t in range(lt):
            global_t = int(coord[3]) * lt + local_t
            if (args.eigen_file_time is None
                    or int(args.eigen_file_time) == global_t):
                by_time.append(array)
            else:
                by_time.append(np.zeros_like(array))
        stacked = np.stack(by_time, axis=0)
    else:
        conf = str(int(args.conf_id))
        base = Path(args.eigen_dir) / conf
        by_time = []
        ne_expected = None
        for local_t in range(lt):
            global_t = int(coord[3]) * lt + local_t
            path = base / f"{conf}_t{global_t:03d}_{args.eigen_name}.npy"
            array = _normalize_eigen(np.load(path, allow_pickle=False),
                                     (lx, ly, lz), full_spatial=full_spatial,
                                     coord=coord)
            if ne_expected is None:
                ne_expected = int(array.shape[0])
            by_time.append(array)
        stacked = np.stack(by_time, axis=0)
    return torch.from_numpy(stacked).to(device=device, dtype=dtype).contiguous()


class _RefTimer:
    """Wall-clock stage timings for the reference instance (root log)."""

    def __init__(self, comm, rank: int, sync=None) -> None:
        self.comm = comm
        self.rank = int(rank)
        self.sync = sync
        self._t0 = perf_counter()
        self.stages: list[tuple[str, float]] = []

    def sync_now(self) -> None:
        if self.sync is not None:
            self.sync()

    def add(self, label: str, seconds: float) -> None:
        self.stages.append((label, float(seconds)))
        if self.rank == 0:
            print(f"PYQCU_REF_STAGE_TIMING stage={label} "
                  f"seconds={float(seconds):.6f}", flush=True)

    def measure(self, label: str, fn, *args, **kwargs):
        if self.comm is not None:
            self.comm.Barrier()
        self.sync_now()
        started = perf_counter()
        result = fn(*args, **kwargs)
        self.sync_now()
        if self.comm is not None:
            self.comm.Barrier()
        self.add(label, perf_counter() - started)
        return result

    def summary(self, **meta) -> None:
        total = perf_counter() - self._t0
        if self.rank == 0:
            payload = {
                "stages": [{"stage": name, "seconds": value}
                           for name, value in self.stages],
                "total_seconds": total,
            }
            payload.update(meta)
            print("PYQCU_REF_TIMING_SUMMARY " + json.dumps(
                payload, sort_keys=True), flush=True)


def main(argv=None) -> int:
    args = _parse_args(argv)
    torch = _torch()
    comm = _mpi()
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    grid = tuple(int(v) for v in args.grid)
    if math.prod(grid) != size:
        raise SystemExit(
            f"grid {grid} product != MPI_COMM_WORLD size {size}")
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)
    lat = tuple(int(v) for v in args.lat)
    coord = tuple(int(v) for v in np.unravel_index(rank, grid, order="C"))
    local_shape = tuple(lat[a] // grid[a] for a in range(4))
    lx, ly, lz, lt = local_shape
    device = _torch_device(args.device, torch, rank=rank, size=size)
    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    sync = ((lambda: torch.cuda.synchronize(device))
            if device.type == "cuda" else None)
    timer = _RefTimer(comm, rank, sync=sync)
    import pyqcu

    # ---- local gauge loading (production helper, LIME slab / HDF5) --------
    def _load_gauge():
        if args.gauge_h5:
            gauge_np = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
                args.gauge_h5, whole_lat_size=lat, grid_size=grid, rank=rank)
            return torch.from_numpy(np.ascontiguousarray(gauge_np)).to(
                device=device, dtype=dtype).contiguous()
        lime = args.lime
        if lime is None:
            lime = f"{FILE_PATH}{int(args.conf_id)}.lime"
        gauge_np = pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
            lime, whole_lat_size=lat, grid_size=grid, rank=rank)
        if hasattr(gauge_np, "detach"):
            return gauge_np.to(device=device, dtype=dtype).contiguous()
        return torch.from_numpy(np.ascontiguousarray(gauge_np)).to(
            device=device, dtype=dtype).contiguous()

    gauge_target = torch.device("cpu") if args.cpu_gauge else device
    gauge = timer.measure(
        "gauge_load", _load_gauge) if not args.cpu_gauge else timer.measure(
            "gauge_load", lambda: torch.from_numpy(
                np.ascontiguousarray(
                    pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
                        args.gauge_h5, whole_lat_size=lat, grid_size=grid,
                        rank=rank)
                    if args.gauge_h5 else
                    pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
                        args.lime if args.lime is not None else
                        f"{FILE_PATH}{int(args.conf_id)}.lime",
                        whole_lat_size=lat, grid_size=grid, rank=rank))).to(
                            device=gauge_target, dtype=dtype))

    def _smear_gauge():
        if args.gauge_already_smeared or int(args.stout_nstep) <= 0:
            return gauge, "skipped"
        smear_backend = args.stout_backend
        if smear_backend == "auto":
            smear_backend = "cuda" if device.type == "cuda" else "torch"
        smear_out = torch.zeros_like(gauge)
        sm = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=[smear_out],
            local_gauge_in_list_in_CCDxyzt=[gauge],
            whole_lat_size=lat, grid_size=grid,
            stout_smear_batch=1, backend=smear_backend,
            nstep=int(args.stout_nstep), rho=float(args.stout_rho),
            dir_ignore=int(args.stout_dir_ignore),
            staple_convention="quda",
            support_parallel=(size > 1))
        sm.init()
        sm.run()
        sm.end()
        return smear_out, smear_backend

    gauge, smear_backend = timer.measure("stout_smear", _smear_gauge)
    if rank == 0:
        print(
            f"PYQCU::SUSH_PERAMBULATOR: init conf={args.conf_id} "
            f"lat={lat} grid={grid} local={local_shape} "
            f"device={device} backend={args.backend} smear={smear_backend}",
            flush=True)

    # ---- eigenvectors: local per-time sink basis [lt,Ne,3,x,y,z] ----------
    sink_eigs = timer.measure(
        "eigen_load", _load_local_eigens,
        args, rank, coord, local_shape, lt, torch, device, dtype)
    ne_sink = int(sink_eigs.shape[1])
    ne_total = len(args.source_range)
    if rank == 0:
        print(
            f"PYQCU::SUSH_PERAMBULATOR: sink eigen basis local shape "
            f"{tuple(sink_eigs.shape)}, source_range={ne_total}",
            flush=True)

    # ---- one shared hierarchy, consumed by the four-stage mrhs facade ----
    out_root_path = Path(args.out_prefix)
    qcu_log_dir = out_root_path / "qcu_logs"
    qcu_log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["QCU_LOG_DIR"] = str(qcu_log_dir)
    comm.Barrier()
    def _mem_report(tag):
        if rank != 0 or device.type != "cuda":
            return
        try:
            free, total = torch.cuda.mem_get_info(device)
        except Exception:
            return
        print(
            f"PYQCU_REF_MEM stage={tag} free={int(free)} total={int(total)}",
            flush=True)

    def _sync_cuda():
        if sync is not None:
            sync()

    def _peak_report(phase, peak):
        if rank != 0:
            return
        print(
            f"PYQCU_REF_PEAK phase={phase} min_free={peak['min_free']} "
            f"total={peak['total']} peak_used={peak['peak_used']} "
            f"samples={peak['samples']} "
            f"torch_max_allocated={peak['torch_max_allocated']} "
            f"torch_max_reserved={peak['torch_max_reserved']}",
            flush=True)

    peak_sampler = _PeakMemSampler(torch, device)
    _mem_report("after_gauge")
    # batch<=4 solves one (t, eigen) task (4 spin fields) at a time; batch>4
    # groups all (t, eigen) tasks into one source list so 8/12-field batches
    # can span tasks while keeping explicit timing/slicing attribution.
    tasks, use_task_groups, field_count = _plan_batch_tasks(
        args.t_list, args.source_range, args.mrhs_batch, ne_sink)
    field_device = gauge.device if gauge.device.type == "cpu" else device
    fields_in = [
        torch.zeros((4, 3, *local_shape), dtype=dtype, device=field_device)
        for _ in range(field_count)
    ]
    fields_out = [torch.zeros_like(v) for v in fields_in]
    m = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=fields_out,
        local_fermion_in_list_in_SCxyzt=fields_in,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=grid,
        qcu_verbose=0, mrhs_verbose=0,
        mrhs_batch=int(args.mrhs_batch), backend=args.backend,
        mass=float(args.mass), csw=float(args.csw),
        atol=float(args.tol), acceptance_atol=float(args.acceptance_tol),
        max_iter=int(args.max_iter), solver=str(args.solver),
        mixed_precision=bool(args.mixed_precision),
        levels=(1 if args.solver == "bicgstab" else int(args.levels)),
        dof=tuple(args.dof),
        mg_grid=tuple(args.mg_grid),
        nv_iters=int(args.nv_iters), nv_tol=float(args.nv_tol),
        restart=int(args.restart), coarse_max_iter=int(args.coarse_max_iter),
        coarse_tol_factor=float(args.coarse_tol_factor),
        outer=str(args.outer), smoother=str(args.smoother),
        mu_pre=int(args.mu_pre), mu_post=int(args.mu_post),
        min_size=int(args.min_size), t_boundary=-1, seed=int(args.seed))
    if args.mixed_precision:
        os.environ["PYQCU_CLOVER_BISTABCG_MIXED"] = "1"
    peak_sampler.start()
    timer.measure("mrhs_init", m.init)
    _peak_report("mrhs_init", peak_sampler.stop())
    if fields_in and fields_in[0].device != device:
        for index in range(len(fields_in)):
            fields_in[index] = fields_in[index].to(device)
            fields_out[index] = fields_out[index].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        _mem_report("after_fields_to_device")
    _mem_report("after_mrhs_init")
    conf = str(int(args.conf_id))
    destination = out_root_path / "light" / conf
    if rank == 0:
        destination.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    t0 = int(coord[3]) * lt
    t1 = t0 + lt

    def _prepare_source(t_source: int, eigen_index: int):
        for tensor in fields_in:
            tensor.zero_()
        if t0 <= int(t_source) < t1:
            local_source_t = int(t_source) - t0
            phi = sink_eigs[local_source_t, int(eigen_index)]  # [3,x,y,z]
            for slot in range(4):
                fields_in[slot][slot, :, :, :, :, local_source_t] = phi

    def _prepare_group_tasks():
        for tensor in fields_in:
            tensor.zero_()
        for task_index, (t_source, eigen_index, _column) in enumerate(tasks):
            if t0 <= t_source < t1:
                local_source_t = t_source - t0
                phi = sink_eigs[local_source_t, eigen_index]
                base = 4 * task_index
                for slot in range(4):
                    fields_in[base + slot][
                        slot, :, :, :, :, local_source_t] = phi

    def _save_t(t_source: int, local_out):
        suffix = ".h5" if args.save_h5 else ".npy"
        path = destination / f"t{int(t_source):03d}_{args.eigen_name}{suffix}"

        def _save():
            if args.save_h5:
                return pyqcu.save_local_perambulator_in_tSSEE_to_hdf5_whole_perambulator_in_TSSEE(
                    local_out, path, whole_lat_size=lat, grid_size=grid)
            return pyqcu.save_local_perambulator_in_tSSEE_to_npy_whole_perambulator_in_TSSEE(
                local_out, path, whole_lat_size=lat, grid_size=grid)

        saved = timer.measure(f"save_perambulator[t={t_source}]", _save)
        if rank == 0 and saved is not None:
            print(
                f"SAVED {path} shape={tuple(local_out.shape)} "
                f"(global [T,4,4,{ne_sink},{ne_total}])",
                flush=True)

    tune_payload = None
    if args.tune_solver:
        if use_task_groups:
            _prepare_group_tasks()
        else:
            _prepare_source(int(args.t_list[0]), int(args.source_range[0]))
        comm.Barrier()
        _sync_cuda()
        tune_started = perf_counter()

        def _tune_log(message):
            if rank == 0:
                print(message, flush=True)

        peak_sampler.start()
        tune_payload = m.tune_solver(
            fields_in[0], repeat=int(args.tune_repeat),
            budget=float(args.tune_budget), cache=args.tune_cache,
            use_cache=not bool(args.tune_force), log=_tune_log)
        _peak_report("qcu_tune", peak_sampler.stop())
        _sync_cuda()
        _mem_report("after_tune")
        comm.Barrier()
        tune_seconds = perf_counter() - tune_started
        timer.add("qcu_tune", tune_seconds)
        if rank == 0:
            print(
                f"PYQCU_REF_TUNE seconds={tune_seconds:.6f} "
                f"best={tune_payload.get('best_label')} "
                f"config={tune_payload.get('best_config')} "
                f"cached={tune_payload.get('cached')} "
                f"searched={tune_payload.get('searched')}", flush=True)
            out_tune = destination / "qcu_tune_result.json"
            import json as _json
            out_tune.write_text(_json.dumps(tune_payload, indent=2,
                                            default=str))
    try:
        if use_task_groups:
            local_outs = {
                int(t_source): torch.zeros(
                    (lt, 4, 4, ne_sink, ne_total),
                    dtype=dtype, device=device)
                for t_source in args.t_list
            }
            _prepare_group_tasks()
            comm.Barrier()
            _sync_cuda()
            _mem_report("before_solve[tasks=all]")
            peak_sampler.start()
            started = perf_counter()
            m.run()
            _sync_cuda()
            comm.Barrier()
            solve_seconds = perf_counter() - started
            timer.add("mrhs_solve[tasks=all]", solve_seconds)
            _peak_report("solve[tasks=all]", peak_sampler.stop())
            _mem_report("after_solve[tasks=all]")
            report = getattr(m, "last_report", None) or {}
            sources = report.get("sources", [])
            gate_values = [row.get("preconditioner_gate_events")
                           for row in sources
                           if row.get("preconditioner_gate_events") is not None]
            gate_events = max(gate_values) if gate_values else None
            if len(sources) != 4 * len(tasks):
                raise RuntimeError(
                    f"grouped solve returned {len(sources)} source rows, "
                    f"expected {4 * len(tasks)}")
            relative_values = [
                row.get("relative_residual") for row in sources]
            if any(value is None or not math.isfinite(float(value))
                   for value in relative_values):
                raise RuntimeError(
                    f"grouped solve missing/non-finite residual rows={sources}")
            if any(float(value) > float(args.acceptance_tol)
                   for value in relative_values):
                raise RuntimeError(
                    f"grouped solve residual gate {args.acceptance_tol} "
                    f"failed: {relative_values}")
            if rank == 0:
                print(
                    f"PYQCU_REF_SOLVE tasks={len(tasks)} "
                    f"seconds={solve_seconds:.6f} "
                    f"mode={report.get('mode')} "
                    f"mrhs_batch={report.get('mrhs_batch')} "
                    f"batch_sizes={report.get('batch_sizes')} fused={report.get('fused_multi_rhs_kernel')} native={report.get('native_multi_rhs_kernel')} "
                    f"iterations={[row.get('iterations') for row in sources]} "
                    f"relative_residual={relative_values} "
                    f"gate_events={gate_events} "
                    f"gate_disabled={None if gate_events is None else bool(gate_events)}",
                    flush=True)
            if not args.skip_postprocess:
                peak_sampler.start()
            for task_index, (t_source, eigen_index, column) in enumerate(tasks):
                if args.skip_postprocess:
                    continue
                base = 4 * task_index
                local_partial = timer.measure(
                    f"contraction[t={t_source},eigen={eigen_index}]",
                    pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt,
                    fields_out[base:base + 4], sink_eigs)
                local_outs[t_source][..., column] = local_partial[..., 0]
                del local_partial
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                _mem_report(
                    f"after_contraction[t={t_source},eigen={eigen_index}]")
            if not args.skip_postprocess:
                for t_source in args.t_list:
                    _save_t(int(t_source), local_outs[int(t_source)])
                _peak_report("postprocess[tasks=all]", peak_sampler.stop())
        else:
            for t_source in args.t_list:
                local_out = torch.zeros(
                    (lt, 4, 4, ne_sink, ne_total),
                    dtype=dtype, device=device)
                owner_t = t0 <= int(t_source) < t1
                local_source_t = int(t_source) - t0 if owner_t else 0
                for column, eigen_index in enumerate(args.source_range):
                    eigen_index = int(eigen_index)
                    if eigen_index < 0 or eigen_index >= ne_sink:
                        raise ValueError(
                            f"source eigen index {eigen_index} outside [0,{ne_sink})")
                    _prepare_source(int(t_source), eigen_index)
                    solve_label = f"mrhs_solve[t={t_source},eigen={eigen_index}]"
                    comm.Barrier()
                    _sync_cuda()
                    _mem_report(f"before_solve[t={t_source},eigen={eigen_index}]")
                    peak_sampler.start()
                    started = perf_counter()
                    m.run()
                    _sync_cuda()
                    comm.Barrier()
                    solve_seconds = perf_counter() - started
                    timer.add(solve_label, solve_seconds)
                    _peak_report(
                        f"solve[t={t_source},eigen={eigen_index}]",
                        peak_sampler.stop())
                    _mem_report(f"after_solve[t={t_source},eigen={eigen_index}]")
                    report = getattr(m, "last_report", None) or {}
                    sources = report.get("sources", [])
                    gate_values = [row.get("preconditioner_gate_events")
                                   for row in sources
                                   if row.get("preconditioner_gate_events") is not None]
                    gate_events = max(gate_values) if gate_values else None
                    relative_values = [
                        row.get("relative_residual") for row in sources]
                    if any(value is None or not math.isfinite(float(value))
                           for value in relative_values):
                        raise RuntimeError(
                            f"t={t_source} eigen={eigen_index}: native residual "
                            f"missing or non-finite in last_report "
                            f"rows={sources}")
                    if any(float(value) > float(args.acceptance_tol)
                           for value in relative_values):
                        raise RuntimeError(
                            f"t={t_source} eigen={eigen_index}: residual gate "
                            f"{args.acceptance_tol} failed: {relative_values}")
                    if rank == 0:
                        print(
                            f"PYQCU_REF_SOLVE t={t_source} eigen={eigen_index} "
                            f"seconds={solve_seconds:.6f} "
                            f"mode={report.get('mode')} "
                            f"iterations={[row.get('iterations') for row in sources]} "
                            f"relative_residual={relative_values} "
                            f"gate_events={gate_events} "
                            f"gate_disabled={None if gate_events is None else bool(gate_events)}",
                            flush=True)
                    if args.skip_postprocess:
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        continue
                    peak_sampler.start()
                    local_partial = timer.measure(
                        f"contraction[t={t_source},eigen={eigen_index}]",
                        pyqcu.get_local_perambulator_in_tSSEE_from_local_fermion_out_list_in_SCxyzt,
                        fields_out, sink_eigs)
                    local_out[..., column] = local_partial[..., 0]
                    del local_partial
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    _peak_report(
                        f"postprocess[t={t_source},eigen={eigen_index}]",
                        peak_sampler.stop())
                    _mem_report(
                        f"after_contraction[t={t_source},eigen={eigen_index}]")
                if not args.skip_postprocess:
                    _save_t(int(t_source), local_out)
    finally:
        timer.measure("mrhs_end", m.end)
    _sync_cuda()
    _mem_report("after_mrhs_end")
    comm.Barrier()
    timer.summary(
        script="refer/sush/runs/perambulator_L24_L32-qcu.py",
        backend=args.backend, lattice=list(lat), grid=list(grid),
        local_shape=list(local_shape), dtype=str(args.dtype),
        mass=float(args.mass), csw=float(args.csw), tol=float(args.tol),
        solver=str(args.solver), mixed_precision=bool(args.mixed_precision),
        levels=(1 if args.solver == "bicgstab" else int(args.levels)),
        dof=list(args.dof),
        mg_grid=list(args.mg_grid), t_list=[int(v) for v in args.t_list],
        source_range=[int(v) for v in args.source_range],
        mrhs_batch=int(args.mrhs_batch),
        skip_postprocess=bool(args.skip_postprocess),
        mrhs_task_grouped=bool(use_task_groups),
        mrhs_task_count=int(len(tasks)),
        outer=str(m.outer),
        mu_pre=m.mu_pre, mu_post=m.mu_post,
        tune_winner=(None if tune_payload is None
                     else tune_payload.get("best_label")),
        tune_cached=(None if tune_payload is None
                     else tune_payload.get("cached")),
        coarse_c64=os.environ.get("PYQCU_MG_COARSE_C64"),
        fine64=os.environ.get("PYQCU_MG_FINE64"),
        device=str(device), rank=int(rank), mpi_size=int(size),
        host=__import__("socket").gethostname())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
