#!/usr/bin/env python3
"""PyQUDA/QUDA reference instance for the huzc pion two-point correlator.

The original script used remote ``/public/home/huzhch_p`` reference paths and
CuPy; this runnable reference keeps the same physics (12 point-source solves
per source time, gamma-loop contraction, per-momentum pickles with shape
``[16, 4, 4, T, T]``) while using PyQUDA's torch/HIP array backend on the
AC9R Hygon DCU cluster.  CuPy is not available on this stack, so the torch
backend is the supported reference path here.

Every key stage records wall-clock seconds in the log
(``QUDA_REF_STAGE_TIMING`` lines and one ``QUDA_REF_TIMING_SUMMARY`` JSON
line).  The companion ``-qcu.py`` script has the same CLI for local inputs
and the ``compare_quda_qcu_cpu.py`` script checks the numerical agreement of
the produced data files on CPU.

Original ensemble invocation (L64x128) still works by passing ``-ens`` and
``-cfg_id``; local L24/L32 reference runs pass ``--lat``, ``--lime``,
``--csw``, ``--grid`` and ``--out-dir`` explicitly.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import math
import os
import pickle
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
HUZC_DIR = SCRIPT_DIR.parent
ORIGINAL_LQCD = Path("/public/home/huzhch_p/application/lqcd_analysis")
ORIGINAL_GAUGE_FOLDER = Path("/public/home/huzhch_p/Configure_clover")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load reference helper {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lqcd_root(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env = os.environ.get("PYQCU_HUZC_REFER_DIR", "").strip()
    if env:
        candidates.append(Path(env).expanduser() / "lqcd_analysis")
    candidates.extend([
        HUZC_DIR / "lqcd_analysis",
        Path.cwd() / "refer" / "huzc" / "lqcd_analysis",
        ORIGINAL_LQCD,
    ])
    for candidate in candidates:
        if (candidate / "include" / "include_phys.py").is_file():
            return candidate
    raise FileNotFoundError(
        "cannot find huzc lqcd_analysis (set --lqcd-root or "
        "PYQCU_HUZC_REFER_DIR)")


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
    p.add_argument("-ens", "--ens", type=int, default=11,
                   help="Inform_clover ensemble index (default L64x128)")
    p.add_argument("-cfg_id", "--cfg-id", "--cfg_id", dest="cfg_id",
                   type=int, default=0)
    p.add_argument("-grid_size", "--grid", "--grid-size", dest="grid",
                   nargs=4, type=int, default=None,
                   help="4D MPI grid [Gx,Gy,Gz,Gt] (default [1,1,1,4])")
    p.add_argument("-mom", "--mom", type=int, default=0)
    p.add_argument("-mq", "--mq", "--mass", dest="mass", type=float,
                   default=-0.277)
    p.add_argument("-precise", "--precise", "--tol", dest="tol", type=float,
                   default=1e-8)
    p.add_argument("--lat", nargs=4, type=int, default=None,
                   help="global lattice [Lx,Ly,Lz,Lt]")
    p.add_argument("--lime", "--gauge-lime", dest="lime", default=None,
                   help="explicit LIME/QIO gauge file")
    p.add_argument("--csw", type=float, default=None,
                   help="Clover coefficient (default vI0^-3 from ensemble)")
    p.add_argument("--xi-0", type=float, default=1.0)
    p.add_argument("--nu", type=float, default=1.0)
    p.add_argument("--stout-nstep", type=int, default=1)
    p.add_argument("--stout-rho", type=float, default=0.125)
    p.add_argument("--stout-dir-ignore", type=int, default=4)
    p.add_argument("--t-list", nargs="+", type=int, default=None,
                   help="source time slices (default all Lt)")
    p.add_argument("--source-type", choices=("point", "wall"),
                   default="point",
                   help="source type passed to PyQUDA core.invert")
    p.add_argument("--mrhs", type=int, default=12,
                   help="multi-source batch size passed to core.invert")
    p.add_argument("--max-iter", type=int, default=1000)
    p.add_argument("--multigrid", choices=("reference", "none"),
                   default="reference")
    p.add_argument("--solver", choices=("auto", "bicgstab", "mg"),
                   default="auto",
                   help="solver override; auto selects mg for --multigrid "
                        "reference and bicgstab for --multigrid none")
    p.add_argument("--levels", type=int, default=2,
                   help="number of QUDA MG levels (>=2)")
    p.add_argument("--sloppy-precision",
                   choices=("auto", "single", "double"), default="auto",
                   help="sloppy/preconditioner precision; auto keeps MG "
                        "single and non-MG double; single enables QUDA "
                        "mixed-precision c128 BiCGStab")
    p.add_argument("--mg-block", nargs=4, type=int, default=[2, 2, 2, 2],
                   help="QUDA MG aggregation block size")
    p.add_argument("--nvec", type=int, default=6,
                   help="QUDA MG null-space vector count per level")
    p.add_argument("--nu-pre", type=int, default=0,
                   help="QUDA MG pre-smoothing steps (aligned best: 0)")
    p.add_argument("--nu-post", type=int, default=8,
                   help="QUDA MG post-smoothing steps (aligned best: 8)")
    p.add_argument("--smoother", choices=("auto", "mr", "cg", "cagcr"),
                   default="auto",
                   help="QUDA MG smoother override (auto keeps PyQUDA default)")
    p.add_argument("--solve-tol", type=float, default=None,
                   help="solver stopping tolerance (default: --tol)")
    p.add_argument("--out-dir", default="./output")
    p.add_argument("--pyquda-backend", choices=("torch",), default="torch")
    p.add_argument("--resource-path", default="")
    p.add_argument("--enable-tuning", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="enable QUDA autotuning and persist tunecache")
    p.add_argument("--lqcd-root", default=None)
    p.add_argument("--spin-basis", default=None,
                   help="4x4 QUDA/PyQCU spin-basis matrix V JSON")
    p.add_argument("--no-spin-transform", action="store_true",
                   help="diagnostic: leave QUDA propagator in QUDA basis")
    p.add_argument("--skip-postprocess", action="store_true",
                   help="T7 compromise: stop after QUDA solve, skip "
                        "propagator assembly/contraction/save")
    p.add_argument("--source-count", type=int, default=12,
                   help="T7 compromise: solve only the first N spin*color "
                        "source components (1..12); requires "
                        "--skip-postprocess")
    p.add_argument("--save-raw-propagator-dir", default=None,
                   help="diagnostic: save untransformed local propagator npy")
    args = p.parse_args(argv)
    if args.grid is None:
        args.grid = [1, 1, 1, 4]
    if not 1 <= int(args.source_count) <= 12:
        p.error("--source-count must be in [1, 12]")
    if int(args.source_count) != 12 and not args.skip_postprocess:
        p.error("--source-count < 12 requires --skip-postprocess")
    return args


def _invert_quda_count(core, dirac, source_type: str, t_srce,
                       mrhs: int, source_count: int,
                       collect: bool = True):
    """Solve up to ``source_count`` spin*color components (T7 compromise).

    Mirrors ``pyquda_utils.core.invert`` but stops after ``source_count``
    components; ``source_count == 12`` delegates to the unmodified helper.
    When ``collect`` is false the solution fields are discarded after each
    batch without allocating the full 12-component propagator.
    """
    ncomp = int(core.Ns) * int(core.Nc)
    if collect and int(source_count) >= ncomp:
        return core.invert(dirac=dirac, source_type=source_type,
                           t_srce=t_srce, mrhs=int(mrhs))
    latt_info = dirac.latt_info
    propag = core.LatticePropagator(latt_info) if collect else None
    s = 0
    limit = min(int(source_count), ncomp)
    while s < limit:
        b = core.MultiLatticeFermion(latt_info, min(int(mrhs), limit - s))
        for i in range(b.L5):
            b[i] = core.source.source(
                latt_info, source_type, t_srce,
                (s + i) // int(core.Nc), (s + i) % int(core.Nc), None)
        x = dirac.invertMultiSrcRestart(b, 0)
        if propag is not None:
            for i in range(b.L5):
                propag.setFermion(x[i], (s + i) // int(core.Nc),
                                  (s + i) % int(core.Nc))
        del x, b
        s += int(mrhs)
    return propag


def _gamma_table(lqcd_root: Path, torch, device):
    module = _load_module(lqcd_root / "include" / "include_phys.py",
                          "_huzc_include_phys")
    table = []
    for index in range(16):
        array = np.asarray(module.gamma(index), dtype=np.complex128)
        if array.shape != (4, 4):
            raise ValueError(f"gamma({index}) has shape {array.shape}")
        table.append(torch.as_tensor(array, dtype=torch.complex128,
                                     device=device).contiguous())
    return table


def _pmodes(lqcd_root: Path, mom: int) -> list[tuple[int, int, int]]:
    module = _load_module(
        lqcd_root / "include" / "hadspec" / "include_momentum.py",
        "_huzc_include_momentum")
    return [tuple(int(v) for v in mode)
            for mode in module.get_pmodes(int(mom) * int(mom))]


def _contract_local(local_prop, table, phase, dtype):
    """Contract canonical 12SC propagator into ``[16, 4, 4, local_t]``.

    Independent index pairing matching ``pyqcu.testing.quda.test_pion_c2``
    and the original huzc ``MesonC2`` convention (gamma acts on spin, color
    closes at source/sink; phase is ``[z, y, x]`` local coordinates).
    """
    torch = _torch_contract_module(local_prop)
    q = local_prop.reshape(4, 3, 4, 3, *local_prop.shape[-4:])
    g5 = table[15]
    anti = torch.einsum("ab,bjciwxyz,cd->adjiwxyz",
                        g5, q.conj(), g5)
    anti = anti.permute(0, 1, 3, 2, 4, 5, 6, 7)
    p2 = q.permute(2, 0, 3, 1, 4, 5, 6, 7)
    phase_dev = torch.as_tensor(phase, dtype=local_prop.dtype,
                                device=local_prop.device)
    if tuple(phase_dev.shape) == tuple(reversed(tuple(local_prop.shape[-4:-1]))):
        phase_dev = phase_dev.permute(2, 1, 0).contiguous()
    channels = []
    for gm in table:
        c2 = torch.einsum(
            "abjixyzt,bc,cdjixyzt,de,xyz->aet",
            anti, gm, p2, gm, phase_dev)
        channels.append(c2)
    return torch.stack(channels, dim=0).contiguous()


def _torch_contract_module(local_prop):
    return _contract_module_of(local_prop)


def _contract_module_of(tensor):
    import torch
    return torch
def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.enable_tuning:
        os.environ["QUDA_ENABLE_TUNING"] = "1"
        resource = args.resource_path or os.environ.get(
            "QUDA_RESOURCE_PATH", "")
        if not resource:
            resource = str(Path(args.out_dir).expanduser() / "quda_resource")
        args.resource_path = resource
        Path(resource).expanduser().mkdir(parents=True, exist_ok=True)
    else:
        os.environ["QUDA_ENABLE_TUNING"] = "0"
    spin_V, spin_V_path = _load_spin_basis(args.spin_basis, SCRIPT_DIR)
    if args.no_spin_transform:
        spin_V, spin_V_path = None, None
    lqcd_root = _lqcd_root(args.lqcd_root)
    clover_mod = _load_module(
        lqcd_root / "include" / "clover" / "include_information_clover.py",
        "_huzc_include_information_clover")
    clover = clover_mod.Inform_clover(int(args.ens))
    lat = tuple(int(v) for v in (args.lat if args.lat is not None else clover.size))
    grid = tuple(int(v) for v in args.grid)
    if math.prod(grid) <= 0 or any(lat[i] % grid[i] for i in range(4)):
        raise SystemExit(f"grid {grid} does not divide lattice {lat}")
    csw = (float(args.csw) if args.csw is not None
           else float(clover.vI0) ** -3)
    if args.lime:
        gauge_path = Path(args.lime).expanduser()
    else:
        gauge_path = (ORIGINAL_GAUGE_FOLDER / clover.cfg_name
                      / f"{clover.cfg_name}_cfg_{int(args.cfg_id)}.lime")
    if args.t_list is None:
        args.t_list = list(range(int(lat[3])))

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
    comm = pyquda.getMPIComm() if hasattr(pyquda, "getMPIComm") else None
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
    if rank == 0:
        print(
            f"PYQCU::HUZC_REF_QUDA: init ens={int(args.ens)} "
            f"cfg={int(args.cfg_id)} lat={lat} grid={grid} "
            f"local={tuple(lat[i] // grid[i] for i in range(4))} "
            f"device={device} rank={rank} size={size} "
            f"torch={torch.__version__} pyquda={pyquda.__version__} "
            f"csw={csw:.12g} mass={args.mass:.12g} tol={args.tol:.3g}",
            flush=True)

    info = core.LatticeInfo(list(lat), t_boundary=-1,
                            anisotropy=float(args.xi_0) / float(args.nu))

    def _load_gauge():
        raw = io.readQIOGauge(str(gauge_path))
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
    dirac = timer.measure(
        "dirac_create", core.getDirac, info, float(args.mass),
        float(args.tol), int(args.max_iter), float(args.xi_0), csw, csw,
        mg_config)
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
            inverter_enum = QudaInverterType
            smoother_value = {
                "mr": inverter_enum.QUDA_MR_INVERTER,
                "cg": inverter_enum.QUDA_CG_INVERTER,
                "cagcr": inverter_enum.QUDA_CA_GCR_INVERTER,
            }[args.smoother]
            current_smoother = list(mg_param.smoother)
            updated_smoother = list(current_smoother)
            for level in range(mg_level):
                updated_smoother[level] = smoother_value
            mg_param.smoother = updated_smoother
            observed_smoother = list(mg_param.smoother)
            if [int(v) for v in observed_smoother[:mg_level]] != [
                    int(v) for v in updated_smoother[:mg_level]]:
                raise RuntimeError(
                    f"QUDA MG smoother assignment did not stick: "
                    f"{observed_smoother}")
            tol_current = list(mg_param.smoother_tol)
            tol_updated = list(tol_current)
            for level in range(mg_level):
                tol_updated[level] = 0.0
            mg_param.smoother_tol = tol_updated
        nl = min(mg_level, len(list(mg_param.nu_pre)))
        if rank == 0:
            print(
                f"PYQCU::HUZC_REF_QUDA: solver={solver} "
                f"multigrid={args.multigrid} "
                f"n_level={mg_level} "
                f"geo_block_size={[[int(v) for v in row] for row in mg_param.geo_block_size]} "
                f"n_vec={observed_nvec} "
                f"nu_pre={[int(v) for v in list(mg_param.nu_pre)[:nl]]} "
                f"nu_post={[int(v) for v in list(mg_param.nu_post)[:nl]]} "
                f"smoother={args.smoother} "
                f"enable_tuning={bool(args.enable_tuning)} "
                f"resource_path={args.resource_path}", flush=True)
    # QUDA production c128 MG uses a double outer solve with single-precision
    # sloppy/preconditioner coarse levels (double coarse MG is not compiled in
    # the Z100SM QUDA build).  Mixed c128 BiCGStab uses the same precision
    # contract; auto keeps non-MG solves all double unless --sloppy-precision
    # single is requested.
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
        dirac.invert_param.inv_type = \
            QudaInverterType.QUDA_BICGSTAB_INVERTER
    dirac.invert_param.mass_normalization = \
        QudaMassNormalization.QUDA_KAPPA_NORMALIZATION
    dirac.invert_param.tol = float(
        args.solve_tol if args.solve_tol is not None else args.tol)
    dirac.invert_param.maxiter = int(args.max_iter)
    dirac.invert_param.solve_type = QudaSolveType.QUDA_DIRECT_PC_SOLVE
    dirac.invert_param.use_init_guess = QudaUseInitGuess.QUDA_USE_INIT_GUESS_NO
    dirac.invert_param.compute_true_res = 1
    peak_sampler.start()
    timer.measure("load_gauge", dirac.loadGauge, gauge)
    _peak_report("load_gauge", peak_sampler.stop())

    table, pmodes = timer.measure(
        "gamma_phase_setup", lambda: (_gamma_table(lqcd_root, torch, device),
                                      _pmodes(lqcd_root, int(args.mom))))
    pnum = len(pmodes)
    coord = tuple(int(v) for v in pyquda.getGridCoord())
    local_shape = tuple(lat[i] // grid[i] for i in range(4))
    lx, ly, lz, lt = local_shape
    x_global = int(coord[0]) * lx + np.arange(lx, dtype=np.float64)
    y_global = int(coord[1]) * ly + np.arange(ly, dtype=np.float64)
    z_global = int(coord[2]) * lz + np.arange(lz, dtype=np.float64)
    phases = []
    for _pz, _py, _px in pmodes:
        phase = np.exp(
            -2.0j * np.pi * (
                _px * x_global[None, None, :] / lat[0]
                + _py * y_global[None, :, None] / lat[1]
                + _pz * z_global[:, None, None] / lat[2]
            )).astype(np.complex128)
        phases.append(np.ascontiguousarray(phase))

    global_t = int(lat[3])
    t0 = int(coord[3]) * lt
    t1 = t0 + lt
    c2 = np.zeros((pnum, 16, 4, 4, global_t, global_t), dtype=np.complex128)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()

    def _source_time(tsrc: int):
        if args.source_type == "wall":
            return int(tsrc)
        return [0, 0, 0, int(tsrc)]

    if bool(args.enable_tuning) and args.t_list:
        tsrc_warm = int(args.t_list[0])
        if 0 <= tsrc_warm < global_t:
            def _tuning_warmup():
                _invert_quda_count(core, dirac, args.source_type,
                                   _source_time(tsrc_warm), int(args.mrhs),
                                   int(args.source_count), collect=False)
                sync()
            peak_sampler.start()
            timer.measure(f"quda_tuning_warmup[tsrc={tsrc_warm}]",
                          _tuning_warmup)
            _peak_report(f"quda_tuning_warmup[tsrc={tsrc_warm}]",
                         peak_sampler.stop())

    for tsrc in args.t_list:
        tsrc = int(tsrc)
        if not 0 <= tsrc < global_t:
            raise ValueError(f"tsrc {tsrc} outside [0,{global_t})")

        def _invert():
            prop = _invert_quda_count(core, dirac, args.source_type,
                                      _source_time(tsrc), int(args.mrhs),
                                      int(args.source_count),
                                      collect=not bool(args.skip_postprocess))
            sync()
            return prop

        peak_sampler.start()
        prop = timer.measure(f"quda_invert[tsrc={tsrc}]", _invert)
        _peak_report(f"quda_invert[tsrc={tsrc}]", peak_sampler.stop())
        if args.skip_postprocess:
            sync()
            del prop
            torch.cuda.empty_cache()
            comm.Barrier()
            continue

        def _propagator_canonical():
            # Extract each source component in canonical PyQCU layout
            # [12, spin_out, color_out, x, y, z, t] for the shared contraction.
            local_prop = np.zeros(
                (12, 4, 3, lx, ly, lz, lt), dtype=np.complex128)
            for spin in range(4):
                for color in range(3):
                    field = prop.getFermion(spin, color)
                    lex = field.lexico(force_numpy=True)
                    local_prop[spin * 3 + color] = np.transpose(
                        lex, (4, 5, 3, 2, 1, 0))
            if args.save_raw_propagator_dir:
                raw_dir = Path(args.save_raw_propagator_dir)
                raw_dir.mkdir(parents=True, exist_ok=True)
                np.save(raw_dir / f"raw_t{tsrc}_rank{rank}.npy", local_prop)
            if spin_V is not None:
                # QUDA solves in its own spin basis: P_py = V^dagger P_q V.
                # Apply the 4x4 spin-basis transform in place over site chunks
                # to avoid 1+ GiB host-side einsum intermediates that tripped
                # the node memory cgroup on the 2-DCU local volume.
                if not local_prop.flags.c_contiguous:
                    local_prop = np.ascontiguousarray(local_prop)
                view = local_prop.reshape(4, 3, 4, 3, lx * ly * lz * lt)
                sites = view.shape[-1]
                chunk = 8192
                for start in range(0, sites, chunk):
                    stop = min(sites, start + chunk)
                    sl = slice(start, stop)
                    block = np.ascontiguousarray(
                        view[:, :, :, :, sl].transpose(0, 2, 1, 3, 4))
                    cs, ct, cc, cd, cn = block.shape
                    m2 = block.reshape(4, 4, cc * cd * cn)
                    r2 = np.einsum("is,ijr,ja->sar", spin_V, m2,
                                   spin_V.conj(), optimize=True)
                    out = r2.reshape(4, 4, cc, cd, cn).transpose(
                        0, 2, 1, 3, 4)
                    view[:, :, :, :, sl] = out
                del view
            return torch.as_tensor(local_prop, device=device,
                                   dtype=torch.complex128).contiguous()

        peak_sampler.start()
        local_prop = timer.measure(
            f"propagator_assemble[tsrc={tsrc}]", _propagator_canonical)

        def _contract():
            local_c2 = torch.zeros((pnum, 16, 4, 4, lt), dtype=torch.complex128,
                                   device=device)
            for ip, phase in enumerate(phases):
                local_c2[ip] = _contract_local(local_prop, table, phase, torch)
            sync()
            local_np = local_c2.cpu().numpy()
            local_fill = np.zeros((pnum, 16, 4, 4, global_t),
                                  dtype=np.complex128)
            local_fill[..., t0:t1] = local_np
            return comm.allreduce(local_fill, op=pyquda_mpi_sum())

        global_slice = timer.measure(f"contraction[tsrc={tsrc}]", _contract)
        _peak_report(f"postprocess[tsrc={tsrc}]", peak_sampler.stop())
        if rank == 0:
            c2[..., tsrc, :] = global_slice
            print(f"PYQCU::HUZC_REF_QUDA: tsrc={tsrc} "
                  f"shape={tuple(local_prop.shape)}", flush=True)
        # Release the previous QUDA solution and GPU propagator before the next
        # time slice; otherwise two mrhs=12 solution sets coexist and exhaust
        # the 16 GiB DCU on the second slice.
        sync()
        del prop, local_prop
        torch.cuda.empty_cache()
        comm.Barrier()

    def _save():
        if rank != 0:
            return
        precision_label = str(float(args.tol))
        for ip, (pz, py, px) in enumerate(pmodes):
            filename = (
                f"MesonC2_NoTraceLoopGM_PiontSource_mq{float(args.mass):g}"
                f"_precise{precision_label}_Px{px}Py{py}Pz{pz}.pkl")
            path = out_dir / filename
            with path.open("wb") as handle:
                pickle.dump(c2[ip], handle)
            print(f"SAVED {path} shape={c2[ip].shape}", flush=True)

    if not args.skip_postprocess:
        timer.measure("pickle_save", _save)
    comm.Barrier()
    timer.summary(
        script="refer/huzc/runs/main_pion_C2-quda.py",
        backend="quda", pyquda_backend=args.pyquda_backend,
        ens=int(args.ens), cfg_id=int(args.cfg_id),
        lattice=list(lat), grid=list(grid), local_shape=list(local_shape),
        dtype="complex128", mass=float(args.mass), csw=float(csw),
        tol=float(args.tol),
        solve_tol=float(args.solve_tol if args.solve_tol is not None
                        else args.tol),
        max_iter=int(args.max_iter),
        solver=str(solver), multigrid=str(args.multigrid),
        source_type=str(args.source_type), smoother=str(args.smoother),
        sloppy_precision=str(resolved_sloppy), levels=int(args.levels),
        mrhs=int(args.mrhs),
        mg_block=[int(v) for v in args.mg_block], nvec=int(args.nvec),
        nu_pre=int(args.nu_pre), nu_post=int(args.nu_post),
        mg_level=int(mg_level), enable_tuning=bool(args.enable_tuning),
        skip_postprocess=bool(args.skip_postprocess),
        source_count=int(args.source_count),
        t_list=[int(v) for v in args.t_list], mom=int(args.mom),
        gauge=str(gauge_path), Resource_path=str(args.resource_path),
        spin_basis=None if spin_V_path is None else str(spin_V_path),
        device=str(device), rank=rank, mpi_size=size,
        host=socket.gethostname())
    return 0


def pyquda_mpi_sum():
    """Return the MPI SUM reduction op (imported lazily for CPU-only tools)."""
    from mpi4py import MPI
    return MPI.SUM


if __name__ == "__main__":
    raise SystemExit(main())
