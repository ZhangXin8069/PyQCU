#!/usr/bin/env python3
"""PyQUDA/QUDA reference instance for the sush perambulator generator.

The original sush script ran on a 16-rank remote cluster with CuPy and a
multiprocessing CPU contraction worker.  This runnable reference keeps the
same physics, file convention and output layout
``[T, spin_out, spin_in, eigen_sink, eigen_source]`` (``tXXX_<eigen>.npy``)
while using PyQUDA's torch/HIP backend and a synchronous contraction that is
portable to the AC9R Hygon DCU cluster.  The companion ``-qcu.py`` script
provides the PyQCU replacement and the same local CLI options; the
``compare_quda_qcu_cpu.py`` script checks numerical file agreement on CPU.

Key stages are timed on rank 0 with ``QUDA_REF_STAGE_TIMING`` lines and one
``QUDA_REF_TIMING_SUMMARY`` JSON line.

Original remote invocation (``python ...-quda.py CONFIG_ID``) remains
accepted; local L24/L32 reference runs pass ``--lat``, ``--grid``, ``--lime``,
``--eigen-file``, ``--eigen-file-time``, ``--t-list``, ``--source-range`` and
``--out-prefix``.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import socket
import sys
import threading
from pathlib import Path
from time import perf_counter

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
        self._hip = None
        try:
            self._hip = ctypes.CDLL("libamdhip64.so")
        except Exception:
            try:
                self._hip = ctypes.CDLL(
                    "/public/software/compiler/dtk-25.04.2/lib/libamdhip64.so")
            except Exception:
                self._hip = None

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
        hip_ready = False
        dev_index = getattr(self.device, "index", None)
        dev_index = int(dev_index) if dev_index is not None else 0
        while not self._stop.is_set():
            try:
                if self._hip is not None:
                    if not hip_ready:
                        self._hip.hipSetDevice(dev_index)
                        hip_ready = True
                    free = ctypes.c_size_t()
                    total = ctypes.c_size_t()
                    rc = self._hip.hipMemGetInfo(ctypes.byref(free),
                                                 ctypes.byref(total))
                    if int(rc) != 0:
                        raise RuntimeError(f"hipMemGetInfo rc={rc}")
                    free = int(free.value)
                    total = int(total.value)
                else:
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


SCRIPT_DIR = Path(__file__).resolve().parent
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
DEFAULT_GRID = [1, 1, 1, 16]
DEFAULT_LAT = [64, 64, 64, 128]


class _RefTimer:
    def __init__(self, rank: int, comm, sync=None) -> None:
        self.rank = int(rank)
        self.comm = comm
        self.sync = sync
        self._t0 = perf_counter()
        self.stages: list[tuple[str, float]] = []
        self.mem_report = None

    def sync_now(self) -> None:
        if self.sync is not None:
            self.sync()

    def add(self, label: str, seconds: float) -> None:
        self.stages.append((label, float(seconds)))
        if self.rank == 0:
            print(f"QUDA_REF_STAGE_TIMING stage={label} "
                  f"seconds={float(seconds):.6f}", flush=True)
            if self.mem_report is not None:
                self.mem_report(label)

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
            print("QUDA_REF_TIMING_SUMMARY " + json.dumps(
                payload, sort_keys=True), flush=True)


def _load_spin_basis(path_value: str | None, script_dir: Path):
    if path_value is None:
        candidate = script_dir / "quda_spin_basis_V.json"
        if not candidate.is_file():
            return None, None
        path_value = str(candidate)
    path = Path(path_value).expanduser()
    payload = json.loads(path.read_text())
    raw = payload.get("V", payload) if isinstance(payload, dict) else payload
    matrix = np.asarray([[complex(v) for v in row] for row in raw],
                        dtype=np.complex128)
    if matrix.shape != (4, 4):
        raise ValueError(f"spin basis matrix must be 4x4, got {matrix.shape}")
    if not np.allclose(matrix @ matrix.conj().T, np.eye(4),
                       rtol=0.0, atol=1e-10):
        raise ValueError("spin basis matrix V is not unitary")
    return matrix, path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("conf_id", nargs="?", type=int, default=None,
                   help="configuration id (reference positional argument)")
    p.add_argument("--conf-id", dest="conf_id_opt", type=int, default=None)
    p.add_argument("--lat", nargs=4, type=int, default=DEFAULT_LAT)
    p.add_argument("--grid", nargs=4, type=int, default=DEFAULT_GRID)
    p.add_argument("--lime", default=None,
                   help="explicit LIME/QIO gauge file (overrides remote path)")
    p.add_argument("--eigen-dir", default=EIGEN_PATH)
    p.add_argument("--eigen-name", default=EIGEN_NAME)
    p.add_argument("--eigen-file", default=None,
                   help="single npy eigenvector file for local runs")
    p.add_argument("--eigen-file-time", type=int, default=None,
                   help="global time defining --eigen-file (other times zero)")
    p.add_argument("--out-prefix", default=OUT_PREFIX)
    p.add_argument("--source-range", nargs="+", type=int, default=None)
    p.add_argument("--t-list", nargs="+", type=int, default=None)
    p.add_argument("--mass", type=float, default=-0.2334)
    p.add_argument("--csw", type=float, default=1.140825606017)
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--max-iter", type=int, default=10000)
    p.add_argument("--stout-nstep", type=int, default=1)
    p.add_argument("--stout-rho", type=float, default=0.125)
    p.add_argument("--stout-dir-ignore", type=int, default=4)
    p.add_argument("--multigrid", choices=("reference", "none"),
                   default="reference")
    p.add_argument("--solver", choices=("auto", "bicgstab", "mg"),
                   default="auto",
                   help="solver override; auto selects mg for reference")
    p.add_argument("--levels", type=int, default=2,
                   help="number of QUDA MG levels (>=2)")
    p.add_argument("--sloppy-precision",
                   choices=("auto", "single", "double"), default="auto",
                   help="sloppy/preconditioner precision; auto keeps MG "
                        "single and non-MG double; single enables mixed "
                        "c128 BiCGStab")
    p.add_argument("--smoother", choices=("auto", "mr", "cg", "cagcr"),
                   default="auto", help="QUDA MG smoother override")
    p.add_argument("--mg-block", nargs=4, type=int, default=[2, 2, 2, 2],
                   help="QUDA MG aggregation block size (2-level MG)")
    p.add_argument("--nvec", type=int, default=6,
                   help="QUDA MG null-space vector count per level")
    p.add_argument("--nu-pre", type=int, default=0,
                   help="QUDA MG pre-smoothing steps (aligned best: 0)")
    p.add_argument("--nu-post", type=int, default=8,
                   help="QUDA MG post-smoothing steps (aligned best: 8)")
    p.add_argument("--solve-tol", type=float, default=None,
                   help="solver stopping tolerance (default: --tol)")
    p.add_argument("--acceptance-tol", type=float, default=1e-8)
    p.add_argument("--pyquda-backend", choices=("torch",), default="torch")
    p.add_argument("--resource-path", default="")
    p.add_argument("--skip-postprocess", action="store_true",
                   help="T7 compromise: stop after QUDA solve, skip "
                        "contraction/save")
    p.add_argument("--source-count", type=int, default=4,
                   help="T7 compromise: solve only the first N spin RHS "
                        "fields (1..4); <4 requires --skip-postprocess")
    p.add_argument("--enable-tuning", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="enable QUDA autotuning and persist tunecache")
    p.add_argument("--spin-basis", default=None,
                   help="4x4 QUDA/PyQCU spin-basis matrix V JSON")
    p.add_argument("--no-spin-transform", action="store_true",
                   help="diagnostic: solve/compare in QUDA basis")
    args = p.parse_args(argv)
    if args.conf_id is None:
        args.conf_id = args.conf_id_opt
    elif args.conf_id_opt is not None and int(args.conf_id_opt) != int(args.conf_id):
        p.error("positional conf_id and --conf-id disagree")
    if args.source_range is None:
        args.source_range = list(range(300))
    if args.t_list is None:
        if args.conf_id in CONF_T_LIST:
            args.t_list = list(CONF_T_LIST[args.conf_id])
        else:
            args.t_list = list(range(int(args.lat[3])))
    if not 1 <= int(args.source_count) <= 4:
        p.error("--source-count must be in [1, 4]")
    if int(args.source_count) < 4 and not args.skip_postprocess:
        p.error("--source-count < 4 requires --skip-postprocess")
    return args


def _eigen_local(array: np.ndarray, local_shape: tuple[int, int, int],
                 coord: tuple[int, int, int, int],
                 full_spatial: tuple[int, int, int]) -> np.ndarray:
    """Return canonical local ``[Ne, 3, lx, ly, lz]`` eigenvector array."""
    arr = np.asarray(array)
    if not np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"eigenvector must be complex, got {arr.dtype}")
    lx, ly, lz = local_shape
    if arr.ndim == 4 and arr.shape == (3, lx, ly, lz):
        arr = arr[None]
    elif arr.ndim == 4 and arr.shape[0] == 3 and arr.shape[1:] == full_spatial:
        x0, y0, z0 = (int(coord[i]) * local_shape[i] for i in range(3))
        arr = arr[None, :, x0:x0 + lx, y0:y0 + ly, z0:z0 + lz]
    elif arr.ndim == 5 and arr.shape[1:] == (3, lx, ly, lz):
        pass
    elif arr.ndim == 5 and arr.shape[1:] == (lz, ly, lx, 3):
        arr = np.transpose(arr, (0, 4, 3, 2, 1))
    elif arr.ndim == 5 and arr.shape[1:-1] == tuple(full_spatial[::-1]):
        # Reference layout [Ne, z, y, x, color] on the global lattice.
        transposed = np.transpose(arr, (0, 4, 3, 2, 1))
        x0, y0, z0 = (int(coord[i]) * local_shape[i] for i in range(3))
        arr = transposed[:, :, x0:x0 + lx, y0:y0 + ly, z0:z0 + lz]
    else:
        raise ValueError(
            f"cannot interpret eigenvector shape {arr.shape} for local "
            f"shape {(lx, ly, lz)}")
    return np.ascontiguousarray(arr, dtype=np.complex128)


def _load_local_eigens(args, coord, local_shape, lt, lat, global_t_list):
    lx, ly, lz = local_shape
    full_spatial = (int(lat[0]), int(lat[1]), int(lat[2]))
    by_time = []
    if args.eigen_file:
        array = _eigen_local(np.load(args.eigen_file, allow_pickle=False),
                             local_shape, coord, full_spatial)
        ne = int(array.shape[0])
        for local_t in range(lt):
            global_t = int(coord[3]) * lt + local_t
            if (args.eigen_file_time is None
                    or int(args.eigen_file_time) == global_t):
                by_time.append(array)
            else:
                by_time.append(np.zeros_like(array))
        stacked = np.stack(by_time, axis=0)
        return stacked
    conf = str(int(args.conf_id))
    base = Path(args.eigen_dir) / conf
    ne_expected = None
    for local_t in range(lt):
        global_t = int(coord[3]) * lt + local_t
        path = base / f"{conf}_t{global_t:03d}_{args.eigen_name}.npy"
        array = _eigen_local(np.load(path, allow_pickle=False),
                             local_shape, coord, full_spatial)
        if ne_expected is None:
            ne_expected = int(array.shape[0])
        by_time.append(array)
    return np.stack(by_time, axis=0)


def _fermion_to_canonical(field) -> np.ndarray:
    arr = np.asarray(field.lexico(force_numpy=True))
    # lexico returns [T, Z, Y, X, spin, color] for a LatticeFermion.
    return np.transpose(arr, (4, 5, 3, 2, 1, 0)).astype(
        np.complex128, copy=False)


def _canonical_to_evenodd(field_canonical: np.ndarray, info) -> np.ndarray:
    # canonical [spin, color, x, y, z, t] -> PyQUDA qdp [t, z, y, x, spin, color]
    qdp = np.ascontiguousarray(
        np.transpose(field_canonical, (5, 4, 3, 2, 0, 1)))
    return np.ascontiguousarray(info.evenodd(qdp, False))


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.enable_tuning:
        os.environ["QUDA_ENABLE_TUNING"] = "1"
        resource = args.resource_path or os.environ.get(
            "QUDA_RESOURCE_PATH", "")
        if not resource:
            resource = str(Path(args.out_prefix).expanduser() / "quda_resource")
        args.resource_path = resource
        Path(resource).expanduser().mkdir(parents=True, exist_ok=True)
    else:
        os.environ["QUDA_ENABLE_TUNING"] = "0"
    spin_V, spin_V_path = _load_spin_basis(args.spin_basis, SCRIPT_DIR)
    if args.no_spin_transform:
        spin_V, spin_V_path = None, None
    lat = tuple(int(v) for v in args.lat)
    grid = tuple(int(v) for v in args.grid)
    if any(int(v) <= 0 for v in grid) or any(lat[i] % grid[i] for i in range(4)):
        raise SystemExit(f"grid {grid} does not divide lattice {lat}")

    import torch
    for name, fallback in (("uint16", torch.int16),
                           ("uint32", torch.int32),
                           ("uint64", torch.int64)):
        if not hasattr(torch, name):
            setattr(torch, name, fallback)
    import pyquda
    import pyquda_utils.core as core
    from pyquda_utils import io
    from pyquda.field import LatticeGauge
    from pyquda.enum_quda import (QudaInverterType, QudaMassNormalization,
                                  QudaPrecision, QudaSolveType,
                                  QudaUseInitGuess)

    t_init = perf_counter()
    pyquda.init(grid_size=list(grid), latt_size=list(lat),
                backend="torch", backend_target="hip",
                resource_path=str(args.resource_path or ""),
                enable_nvshmem=False,
                enable_tuning=bool(args.enable_tuning),
                enable_device_memory_pool=False,
                enable_pinned_memory_pool=False)
    size = int(pyquda.getMPISize())
    rank = int(pyquda.getMPIRank())
    if size != math.prod(grid):
        raise SystemExit(f"MPI size {size} != grid product {math.prod(grid)}")
    gdev = int(pyquda.getArrayDevice())
    torch.cuda.set_device(gdev)
    torch.set_default_device(f"cuda:{gdev}")
    device = torch.device("cuda", gdev)
    comm = pyquda.getMPIComm()
    sync = lambda: torch.cuda.synchronize(device)
    timer = _RefTimer(rank, comm, sync=sync)

    def _quda_mem_report(tag):
        try:
            free, total = torch.cuda.mem_get_info(device)
        except Exception:
            return
        print(f"QUDA_REF_MEM stage={tag} free={int(free)} total={int(total)}",
              flush=True)

    def _peak_report(phase, peak):
        if rank != 0:
            return
        print(
            f"QUDA_REF_PEAK phase={phase} min_free={peak['min_free']} "
            f"total={peak['total']} peak_used={peak['peak_used']} "
            f"samples={peak['samples']} "
            f"torch_max_allocated={peak['torch_max_allocated']} "
            f"torch_max_reserved={peak['torch_max_reserved']}",
            flush=True)

    peak_sampler = _PeakMemSampler(torch, device)
    timer.mem_report = _quda_mem_report
    timer.add("pyquda_init", perf_counter() - t_init)

    info = core.LatticeInfo(list(lat), t_boundary=-1, anisotropy=1.0)
    coord = tuple(int(v) for v in pyquda.getGridCoord())
    local_shape = tuple(lat[i] // grid[i] for i in range(4))
    lx, ly, lz, lt = local_shape
    if rank == 0:
        print(
            f"PYQCU::SUSH_REF_QUDA: init conf={args.conf_id} "
            f"lat={lat} grid={grid} local={local_shape} "
            f"device={device} backend={args.pyquda_backend} "
            f"mass={args.mass:.12g} csw={args.csw:.12g} tol={args.tol:.3g}",
            flush=True)

    if args.lime:
        lime = args.lime
    else:
        lime = f"{FILE_PATH}{int(args.conf_id)}.lime"

    def _load_gauge():
        raw = io.readQIOGauge(str(lime))
        arr = torch.as_tensor(raw.data).to(device=device).contiguous()
        gauge = LatticeGauge(info, 4, arr)
        sync()
        return gauge

    gauge = timer.measure("gauge_load", _load_gauge)

    def _smear():
        gauge.stoutSmear(int(args.stout_nstep), float(args.stout_rho),
                         int(args.stout_dir_ignore))
        sync()

    if int(args.stout_nstep) > 0:
        timer.measure("stout_smear", _smear)
    else:
        timer.add("stout_smear", 0.0)

    solver = (args.solver if args.solver != "auto"
              else ("mg" if args.multigrid == "reference" else "bicgstab"))
    if solver == "mg" and int(args.levels) < 2:
        raise SystemExit("--levels must be >= 2 for --solver mg")
    mg_config = (
        [list(int(v) for v in args.mg_block)
         for _ in range(int(args.levels) - 1)]
        if solver == "mg" else None)
    solve_tol = float(args.solve_tol if args.solve_tol is not None
                      else args.tol)
    dirac = timer.measure(
        "dirac_create", core.getDirac, info, float(args.mass),
        solve_tol, int(args.max_iter), 1.0, float(args.csw),
        float(args.csw), mg_config)
    mg_level = 0
    if mg_config is not None:
        mg_param = getattr(getattr(dirac, "multigrid", None), "param", None)
        if mg_param is None:
            raise RuntimeError("QUDA multigrid parameter block is missing")
        requested_nvec = [int(args.nvec)] * len(mg_param.n_vec)
        mg_param.n_vec = requested_nvec
        observed_nvec = [int(value) for value in mg_param.n_vec]
        if observed_nvec != requested_nvec:
            raise RuntimeError(
                f"QUDA n_vec assignment did not stick: {observed_nvec}")
        for attr, value in (("nu_pre", args.nu_pre),
                            ("nu_post", args.nu_post)):
            current = list(getattr(mg_param, attr))
            updated = [int(value)] * len(current)
            setattr(mg_param, attr, updated)
            observed = [int(item) for item in getattr(mg_param, attr)]
            if observed[:len(updated)] != updated:
                raise RuntimeError(
                    f"QUDA MG {attr} assignment did not stick: {observed}")
        mg_level = int(mg_param.n_level)
        if args.smoother != "auto":
            smoother_value = {
                "mr": QudaInverterType.QUDA_MR_INVERTER,
                "cg": QudaInverterType.QUDA_CG_INVERTER,
                "cagcr": QudaInverterType.QUDA_CA_GCR_INVERTER,
            }[args.smoother]
            updated_smoother = list(mg_param.smoother)
            for level in range(mg_level):
                updated_smoother[level] = smoother_value
            mg_param.smoother = updated_smoother
            observed_smoother = list(mg_param.smoother)
            if [int(v) for v in observed_smoother[:mg_level]] != [
                    int(v) for v in updated_smoother[:mg_level]]:
                raise RuntimeError(
                    f"QUDA MG smoother assignment did not stick: "
                    f"{observed_smoother}")
            updated_tol = list(mg_param.smoother_tol)
            for level in range(mg_level):
                updated_tol[level] = 0.0
            mg_param.smoother_tol = updated_tol
        nl = min(mg_level, len(list(mg_param.nu_pre)))
        if rank == 0:
            print(
                f"PYQCU::SUSH_REF_QUDA: solver={solver} "
                f"multigrid={args.multigrid} "
                f"n_level={mg_level} "
                f"geo_block_size={[[int(v) for v in row] for row in mg_param.geo_block_size]} "
                f"n_vec={observed_nvec} "
                f"nu_pre={[int(v) for v in list(mg_param.nu_pre)[:nl]]} "
                f"nu_post={[int(v) for v in list(mg_param.nu_post)[:nl]]} "
                f"smoother={args.smoother} "
                f"enable_tuning={bool(args.enable_tuning)} "
                f"resource_path={args.resource_path}", flush=True)
    prec_d = QudaPrecision.QUDA_DOUBLE_PRECISION
    if args.sloppy_precision == "single":
        prec_s = QudaPrecision.QUDA_SINGLE_PRECISION
    elif args.sloppy_precision == "double":
        prec_s = prec_d
    else:
        prec_s = (QudaPrecision.QUDA_SINGLE_PRECISION
                  if mg_config is not None else prec_d)
    resolved_sloppy = (
        "single" if prec_s == QudaPrecision.QUDA_SINGLE_PRECISION
        else "double")
    dirac.setPrecision(cuda=prec_d, sloppy=prec_s, precondition=prec_s,
                       refinement_sloppy=prec_s, eigensolver=prec_s)
    if solver == "bicgstab":
        dirac.invert_param.inv_type = QudaInverterType.QUDA_BICGSTAB_INVERTER
    dirac.invert_param.mass_normalization = \
        QudaMassNormalization.QUDA_KAPPA_NORMALIZATION
    dirac.invert_param.tol = solve_tol
    dirac.invert_param.maxiter = int(args.max_iter)
    dirac.invert_param.solve_type = QudaSolveType.QUDA_DIRECT_PC_SOLVE
    dirac.invert_param.use_init_guess = QudaUseInitGuess.QUDA_USE_INIT_GUESS_NO
    dirac.invert_param.compute_true_res = 1
    peak_sampler.start()
    timer.measure("load_gauge", dirac.loadGauge, gauge)
    _peak_report("load_gauge", peak_sampler.stop())

    sink_eigs = timer.measure(
        "eigen_load", _load_local_eigens, args, coord, local_shape[:3], lt,
        lat, args.t_list)
    ne_sink = int(sink_eigs.shape[1])
    ne_total = len(args.source_range)
    if rank == 0:
        print(
            f"PYQCU::SUSH_REF_QUDA: sink eigen basis local shape "
            f"{tuple(sink_eigs.shape)}, source_range={ne_total}",
            flush=True)

    global_t = int(lat[3])
    t0 = int(coord[3]) * lt
    t1 = t0 + lt
    destination = Path(args.out_prefix) / "light" / str(int(args.conf_id))
    if rank == 0:
        destination.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    warmed = False
    for t_source in args.t_list:
        t_source = int(t_source)
        if not 0 <= t_source < global_t:
            raise ValueError(f"t_source {t_source} outside [0,{global_t})")
        local_out = np.zeros((lt, 4, 4, ne_sink, ne_total),
                             dtype=np.complex128)
        owner_t = t0 <= t_source < t1
        local_source_t = t_source - t0 if owner_t else 0
        for column, eigen_index in enumerate(args.source_range):
            eigen_index = int(eigen_index)
            if eigen_index < 0 or eigen_index >= ne_sink:
                raise ValueError(
                    f"source eigen index {eigen_index} outside [0,{ne_sink})")

            def _make_source():
                fields = np.zeros((4, 4, 3, lx, ly, lz, lt),
                                  dtype=np.complex128)
                if owner_t:
                    phi = sink_eigs[local_source_t, eigen_index]
                    for slot in range(4):
                        fields[slot, slot, :, :, :, :, local_source_t] = phi
                if spin_V is not None:
                    # Source in QUDA basis: source_q = V @ source_py.
                    fields = np.einsum("ab,sb...->sa...", spin_V, fields,
                                       optimize=True)
                nspin = int(args.source_count)
                fields = fields[:nspin]
                even = [_canonical_to_evenodd(fields[slot], info)
                        for slot in range(nspin)]
                v = core.MultiLatticeFermion(info, nspin)
                v.data.copy_(torch.as_tensor(
                    np.stack(even, axis=0), device=device,
                    dtype=torch.complex128))
                return v

            # Source preparation is small but include it in the solve stage.
            def _solve():
                v = _make_source()
                solution = dirac.invertMultiSrc(v)
                sync()
                return solution

            if bool(args.enable_tuning) and not warmed:
                def _tuning_warmup():
                    v = _make_source()
                    dirac.invertMultiSrc(v)
                    sync()
                peak_sampler.start()
                timer.measure(
                    f"quda_tuning_warmup[t={t_source},eigen={eigen_index}]",
                    _tuning_warmup)
                _peak_report(
                    f"quda_tuning_warmup[t={t_source},eigen={eigen_index}]",
                    peak_sampler.stop())
                warmed = True
            peak_sampler.start()
            solution = timer.measure(
                f"quda_invert[t={t_source},eigen={eigen_index}]", _solve)
            _peak_report(f"quda_invert[t={t_source},eigen={eigen_index}]",
                         peak_sampler.stop())
            if args.skip_postprocess:
                del solution
                torch.cuda.empty_cache()
                continue

            def _contract():
                for slot in range(4):
                    canonical = _fermion_to_canonical(solution[slot])
                    if spin_V is not None:
                        # Solution back in PyQCU basis: x_py = V^dagger x_q.
                        canonical = np.einsum(
                            "ab,b...->a...", spin_V.conj().T, canonical,
                            optimize=True)
                    for sink_t in range(lt):
                        phi = sink_eigs[sink_t, :, :, :, :, :]  # [Ne,3,x,y,z]
                        contrib = np.einsum(
                            "ecxyz,scxyz->se",
                            np.conj(phi), canonical[..., sink_t],
                            optimize=True)
                        local_out[sink_t, :, slot, :, column] = contrib
                return None

            peak_sampler.start()
            timer.measure(
                f"contraction[t={t_source},eigen={eigen_index}]", _contract)
            _peak_report(f"postprocess[t={t_source},eigen={eigen_index}]",
                         peak_sampler.stop())
            # Free the multi-source QUDA solution before solving the next
            # eigenvector, otherwise old and new solution sets coexist on GPU.
            del solution
            torch.cuda.empty_cache()

        suffix = ".npy"
        path = destination / f"t{t_source:03d}_{args.eigen_name}{suffix}"

        def _save():
            from mpi4py import MPI
            global_out = np.zeros(
                (global_t, 4, 4, ne_sink, ne_total), dtype=np.complex128)
            global_out[t0:t1] = local_out
            summed = comm.allreduce(global_out, op=MPI.SUM)
            if rank == 0:
                temporary = path.with_name(
                    f".{path.name}.{os.getpid()}.partial")
                try:
                    with temporary.open("wb") as handle:
                        np.save(handle, summed, allow_pickle=False)
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
                print(
                    f"SAVED {path} shape={summed.shape} "
                    f"(global [T,4,4,{ne_sink},{ne_total}])",
                    flush=True)
            return None

        if not args.skip_postprocess:
            timer.measure(f"save_perambulator[t={t_source}]", _save)

    comm.Barrier()
    timer.summary(
        script="refer/sush/runs/perambulator_L24_L32-quda.py",
        backend="quda", pyquda_backend=args.pyquda_backend,
        conf_id=int(args.conf_id), lattice=list(lat), grid=list(grid),
        local_shape=list(local_shape), dtype="complex128",
        mass=float(args.mass), csw=float(args.csw), tol=float(args.tol),
        max_iter=int(args.max_iter), solver=str(solver),
        multigrid=str(args.multigrid), levels=int(args.levels),
        sloppy_precision=str(resolved_sloppy), smoother=str(args.smoother),
        mg_block=[int(v) for v in args.mg_block], nvec=int(args.nvec),
        mg_level=int(mg_level), enable_tuning=bool(args.enable_tuning),
        skip_postprocess=bool(args.skip_postprocess),
        source_count=int(args.source_count),
        t_list=[int(v) for v in args.t_list],
        source_range=[int(v) for v in args.source_range],
        gauge=str(lime), device=str(device), rank=rank, mpi_size=size,
        spin_basis=None if spin_V_path is None else str(spin_V_path),
        host=socket.gethostname())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
