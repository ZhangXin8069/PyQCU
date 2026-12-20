#!/usr/bin/env python3
"""PyQCU drop-in replacement for the refer/huzc pion two-point script.

The original ``main_pion_C2-quda.py`` uses PyQUDA ``core.invert`` to solve all
12 point-source spin/color components at a source time ``tsrc``, contracts the
full propagator into the 16 gamma-channel meson loop ``C2[gamma, tsrc, t]``
and writes one pickle per momentum mode.

This implementation performs the same physics with shipped PyQCU facades and
production helpers only (no ``pyquda``, no ``pyqcu.testing``):

* LIME/QIO gauge loading via
  ``pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC`` (or an
  already-smeared canonical HDF5 via
  ``pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT``);
* gauge stout smearing via ``pyqcu.stout_smear`` (torch/cuda/kupl backend);
* 12 point-source solves on a single shared setup hierarchy via
  ``pyqcu.mrhs`` (``mrhs_batch`` groups the 12 source components);
* the 12SC full propagator is assembled per rank with
  ``pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt``
  and, when ``--save-propagator`` is given, gathered/written with
  ``pyqcu.save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT``;
* the pion contraction uses PyQCU's spin/gamma basis
  (``pyqcu.lattice.gamma``; gamma(15) is gamma5, gamma(i) for i=0..14 is the
  product of gamma_x, gamma_y, gamma_z, gamma_t selected by bits 0..3 of
  ``i``) and the same ``einsum`` formula as the reference script.

Output layout: one pickle per momentum mode, array ``[16, 4, 4, T, T]`` with
axes ``[gamma_index, spin_a, spin_e, tsrc, tsink]``, matching
``c2[iP, i, ..., tsrc, :] = _c2`` in the reference.

Runtime dependencies added under ``refer/huzc/`` (2026-12-20):
``lqcd_analysis/`` (authoritative ``include.include_phys.gamma(n)`` and
``include.hadspec.get_pmodes(Q2)``, loaded when present and cross-checked
against PyQCU's ``lattice.gamma``) and ``EasyDistillation`` (the upstream
layout/distillation reference tree used by the PyQUDA script).  The PyQCU
instance itself only imports shipped ``pyqcu`` plus these numpy-only helpers;
it never imports ``pyquda`` or ``pyqcu.testing``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from time import perf_counter
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
HUZC_DIR = SCRIPT_DIR.parent


def _reference_root() -> Path:
    """Locate refer/huzc with the lqcd_analysis/EasyDistillation dependencies.

    Prefer an explicit ``PYQCU_HUZC_REFER_DIR``, then the directory next to
    this script, then the checkout's ``refer/huzc`` (useful when this file is
    run from an isolated worktree while the dependencies live in the main
    checkout).
    """
    candidates = []
    override = os.environ.get("PYQCU_HUZC_REFER_DIR", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(HUZC_DIR)
    candidates.append(Path.cwd() / "refer" / "huzc")
    for candidate in candidates:
        if (candidate / "lqcd_analysis").is_dir():
            return candidate
    return HUZC_DIR


def _load_dependency_module(base: Path, relative: str, name: str):
    """Load a numpy-only helper from refer/huzc's runtime dependencies."""
    import importlib.util

    path = base / relative
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _torch():
    import torch
    return torch


def _mpi():
    from mpi4py import MPI
    return MPI.COMM_WORLD


def _gamma_table(dtype, device):
    """Return 16 4x4 gamma matrices in the include_phys convention.

    ``refer/huzc/lqcd_analysis/include/include_phys.py::gamma(n)`` is the
    authoritative convention: ``g1..g4`` are gamma_x, gamma_y, gamma_z,
    gamma_t and bit 0..3 of ``n`` select them in ascending order, so index 0
    is identity and index 15 is gamma_x gamma_y gamma_z gamma_t = gamma_5.
    The PyQCU ``lattice.gamma`` matrices are identical element-by-element;
    when the dependency tree is present its ``gamma`` function is loaded and
    cross-checked directly, otherwise the same construction is used.
    """
    from pyqcu import lattice
    torch = _torch()
    module = _load_dependency_module(
        _reference_root(), "lqcd_analysis/include/include_phys.py",
        "_huzc_include_phys")
    if module is not None:
        arrays = []
        for index in range(16):
            value = np.asarray(module.gamma(index), dtype=np.complex128)
            if value.shape != (4, 4):
                raise ValueError(
                    f"include_phys.gamma({index}) has shape {value.shape}")
            arrays.append(value)
        table = [torch.from_numpy(array).to(device=device, dtype=dtype).contiguous()
                 for array in arrays]
    else:
        axes = ("x", "y", "z", "t")
        single = [
            lattice.gamma[lattice.wards[axis]].to(device=device, dtype=dtype)
            for axis in axes
        ]
        identity = torch.eye(4, dtype=dtype, device=device)
        table = []
        for mask in range(16):
            matrix = identity.clone()
            for bit, element in enumerate(single):
                if mask & (1 << bit):
                    matrix = matrix @ element
            table.append(matrix.contiguous())
    # gamma(15) must be gamma_5 in both conventions; fail closed on drift.
    g5 = lattice.gamma_5.to(device=device, dtype=dtype)
    if not torch.allclose(table[15], g5, rtol=0.0, atol=1e-6):
        raise ValueError("gamma(15) is not PyQCU gamma_5")
    return table


def _pmodes(mom: int, lat: tuple[int, int, int, int]):
    """Momentum modes exactly as include.hadspec.get_pmodes(mom**2)."""
    module = _load_dependency_module(
        _reference_root(), "lqcd_analysis/include/hadspec/include_momentum.py",
        "_huzc_include_momentum")
    if module is not None:
        return [tuple(int(v) for v in mode)
                for mode in module.get_pmodes(int(mom) * int(mom))]
    q2 = int(mom) * int(mom)
    max_value = int(q2 ** 0.5) + 1
    modes = []
    for x in range(-max_value - 1, max_value + 1):
        for y in range(-max_value - 1, max_value + 1):
            for z in range(-max_value - 1, max_value + 1):
                if x * x + y * y + z * z == q2:
                    modes.append((x, y, z))
    return modes


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lime", default=None, help="LIME/QIO gauge file")
    p.add_argument("--gauge-h5", default=None,
                   help="canonical HDF5 gauge [3,3,4,X,Y,Z,T]")
    p.add_argument("--already-smeared", action="store_true",
                   help="input gauge has already been stout-smeared")
    p.add_argument("--lat", nargs=4, type=int, default=[24, 24, 24, 64])
    p.add_argument("--grid", nargs=4, type=int, default=[1, 1, 1, 1])
    p.add_argument("--mom", type=int, default=0)
    p.add_argument("--mq", type=float, default=-0.277)
    p.add_argument("--mass", type=float, default=None)
    p.add_argument("--csw", type=float, default=1.160920226)
    p.add_argument("--precise", type=float, default=1e-8,
                   help="solver relative tolerance")
    p.add_argument("--tol", type=float, default=None)
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument("--stout-nstep", type=int, default=1)
    p.add_argument("--stout-rho", type=float, default=0.125)
    p.add_argument("--stout-dir-ignore", type=int, default=4)
    p.add_argument("--stout-backend", choices=("auto", "torch", "cuda", "kupl"),
                   default="auto")
    p.add_argument("--backend", choices=("torch", "kupl", "cuda"), default="torch")
    p.add_argument("--device", default="auto")
    p.add_argument("--t-list", nargs="+", type=int, default=None)
    p.add_argument("--levels", type=int, default=2)
    p.add_argument("--dof", nargs="+", type=int, default=[12, 4])
    p.add_argument("--mg-grid", nargs=4, type=int, default=[2, 2, 2, 2])
    p.add_argument("--min-size", type=int, default=2)
    p.add_argument("--mrhs-batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="./output")
    p.add_argument("--save-propagator", action="store_true")
    args = p.parse_args(argv)
    if args.mass is None:
        args.mass = float(args.mq)
    if args.tol is None:
        args.tol = float(args.precise)
    if args.t_list is None:
        args.t_list = list(range(int(args.lat[3])))
    if not args.lime and not args.gauge_h5:
        p.error("pass --lime or --gauge-h5")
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


def _load_gauge(args, rank: int, device, dtype, torch, lat, grid):
    import pyqcu
    if args.gauge_h5:
        data = pyqcu.get_local_gauge_in_CCDxyzt_from_hdf5_gauge_in_CCDXYZT(
            args.gauge_h5, whole_lat_size=lat, grid_size=grid, rank=rank)
    else:
        data = pyqcu.get_local_gauge_in_CCDxyzt_from_lime_gauge_in_TZYXSCC(
            args.lime, whole_lat_size=lat, grid_size=grid, rank=rank)
    if hasattr(data, "detach"):
        return data.to(device=device, dtype=dtype).contiguous()
    return torch.from_numpy(np.ascontiguousarray(data)).to(
        device=device, dtype=dtype).contiguous()


def _smeared_gauge(args, gauge, rank: int, device, torch, lat, grid):
    if args.already_smeared or int(args.stout_nstep) <= 0:
        return gauge
    import pyqcu
    backend = args.stout_backend
    if backend == "auto":
        backend = "cuda" if device.type == "cuda" else "torch"
    out = torch.zeros_like(gauge)
    facade = pyqcu.stout_smear().give(
        local_gauge_out_list_in_CCDxyzt=[out],
        local_gauge_in_list_in_CCDxyzt=[gauge],
        whole_lat_size=lat, grid_size=grid, stout_smear_batch=1,
        backend=backend, nstep=int(args.stout_nstep),
        rho=float(args.stout_rho), dir_ignore=int(args.stout_dir_ignore),
        staple_convention="quda", support_parallel=(math.prod(grid) > 1))
    facade.init()
    facade.run()
    facade.end()
    return out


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
    lat = tuple(int(v) for v in args.lat)
    if math.prod(grid) != size:
        raise SystemExit(f"grid {grid} product != MPI size {size}")
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)
    coord = tuple(int(v) for v in np.unravel_index(rank, grid, order="C"))
    local_shape = tuple(lat[a] // grid[a] for a in range(4))
    lx, ly, lz, lt = local_shape
    device = _torch_device(args.device, torch, rank=rank, size=size)
    dtype = torch.complex128
    sync = ((lambda: torch.cuda.synchronize(device))
            if device.type == "cuda" else None)
    timer = _RefTimer(comm, rank, sync=sync)
    sync_now = timer.sync_now
    import pyqcu

    gauge = timer.measure(
        "gauge_load", _load_gauge, args, rank, device, dtype, torch, lat, grid)
    gauge = timer.measure(
        "stout_smear", _smeared_gauge, args, gauge, rank, device, torch, lat, grid)

    def _preprocess():
        table = _gamma_table(dtype, device)
        pmodes = _pmodes(int(args.mom), lat)
        pnum = len(pmodes)
        # global coordinate arrays for local slabs (for momentum phases)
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
        return table, pmodes, pnum, phases

    table, pmodes, pnum, phases = timer.measure(
        "gamma_phase_setup", _preprocess)

    dummy_in = [torch.zeros((4, 3, *local_shape), dtype=dtype, device=device)
                for _ in range(12)]
    dummy_out = [torch.zeros_like(v) for v in dummy_in]
    m = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=dummy_out,
        local_fermion_in_list_in_SCxyzt=dummy_in,
        local_gauge_in_CCDxyzt=gauge,
        whole_lat_size=lat, grid_size=grid,
        qcu_verbose=0, mrhs_verbose=0,
        mrhs_batch=int(args.mrhs_batch), backend=args.backend,
        mass=float(args.mass), csw=float(args.csw),
        atol=float(args.tol), acceptance_atol=float(args.tol),
        max_iter=int(args.max_iter), levels=int(args.levels),
        dof=tuple(args.dof), mg_grid=tuple(args.mg_grid),
        min_size=int(args.min_size), t_boundary=-1, seed=int(args.seed))
    timer.measure("mrhs_init", m.init)
    global_t = int(lat[3])
    c2 = np.zeros((pnum, 16, 4, 4, global_t, global_t), dtype=np.complex128)
    t0 = int(coord[3]) * lt
    t1 = t0 + lt
    spatial_origin_rank = (coord[0] == 0 and coord[1] == 0 and coord[2] == 0)
    out_dir = Path(args.out_dir)
    if args.save_propagator and rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    try:
        for tsrc in args.t_list:
            tsrc = int(tsrc)
            if not 0 <= tsrc < global_t:
                raise ValueError(f"tsrc {tsrc} outside [0,{global_t})")
            fields_in = [
                torch.zeros((4, 3, *local_shape), dtype=dtype, device=device)
                for _ in range(12)
            ]
            fields_out = [torch.zeros_like(v) for v in fields_in]
            owner = spatial_origin_rank and t0 <= tsrc < t1
            if owner:
                local_t = tsrc - t0
                for component in range(12):
                    spin, color = divmod(component, 3)
                    fields_in[component][spin, color, 0, 0, 0, local_t] = 1.0
            m.local_fermion_in_list_in_SCxyzt = fields_in
            m.local_fermion_out_list_in_SCxyzt = fields_out
            comm.Barrier()
            sync_now()
            solve_started = perf_counter()
            m.run()
            sync_now()
            comm.Barrier()
            solve_seconds = perf_counter() - solve_started
            timer.add(f"mrhs_solve[tsrc={tsrc}]", solve_seconds)
            report = getattr(m, "last_report", None) or {}
            if rank == 0:
                print(
                    f"PYQCU_REF_SOLVE tsrc={tsrc} seconds={solve_seconds:.6f} "
                    f"sources={report.get('source_count')} "
                    f"iterations={[row.get('iterations') for row in report.get('sources', [])]} "
                    f"relative_residual={[row.get('relative_residual') for row in report.get('sources', [])]}",
                    flush=True)
            local_prop = timer.measure(
                f"propagator_assemble[tsrc={tsrc}]",
                pyqcu.get_local_propagator_in_12SCxyzt_from_local_fermion_out_list_in_SCxyzt,
                fields_out)  # [12,4,3,x,y,z,t]
            if args.save_propagator:
                prop_path = out_dir / f"propagator_t{tsrc:03d}.npy"

                def _save_prop():
                    pyqcu.save_local_propagator_in_12SCxyzt_to_npy_whole_propagator_in_12SCXYZT(
                        local_prop, prop_path, whole_lat_size=lat,
                        grid_size=grid)

                timer.measure(f"propagator_save[tsrc={tsrc}]", _save_prop)

            def _contract():
                local_c2 = torch.zeros(
                    (pnum, 16, 4, 4, lt), dtype=dtype, device=device)
                for ip, phase in enumerate(phases):
                    local_c2[ip] = _contract_local(
                        local_prop, table, phase, dtype)
                local_np = local_c2.detach().cpu().numpy().astype(np.complex128)
                local_fill = np.zeros(
                    (pnum, 16, 4, 4, global_t), dtype=np.complex128)
                local_fill[..., t0:t1] = local_np
                from mpi4py import MPI
                return comm.allreduce(local_fill, op=MPI.SUM)

            global_slice = timer.measure(
                f"contraction[tsrc={tsrc}]", _contract)
            if rank == 0:
                c2[..., tsrc, :] = global_slice
                print(
                    f"PYQCU::HUZC_PION_C2: tsrc={tsrc} "
                    f"solve={solve_seconds:.4f}s "
                    f"shape={tuple(local_prop.shape)}",
                    flush=True)
            comm.Barrier()
    finally:
        timer.measure("mrhs_end", m.end)
    comm.Barrier()
    if rank == 0:
        save_started = perf_counter()
        precision_label = str(args.precise)
        for ip, (pz, py, px) in enumerate(pmodes):
            filename = (
                f"MesonC2_NoTraceLoopGM_PiontSource_mq{args.mass:g}"
                f"_precise{precision_label}_Px{px}Py{py}Pz{pz}.pkl")
            path = out_dir / filename
            with path.open("wb") as handle:
                pickle.dump(c2[ip], handle)
            print(f"SAVED {path} shape={c2[ip].shape}", flush=True)
        timer.add("pickle_save", perf_counter() - save_started)
    comm.Barrier()
    timer.summary(
        script="refer/huzc/runs/main_pion_C2-qcu.py", backend=args.backend,
        lattice=list(lat), grid=list(grid), local_shape=list(local_shape),
        dtype="complex128", mass=float(args.mass), csw=float(args.csw),
        levels=int(args.levels), dof=list(args.dof),
        mg_grid=list(args.mg_grid), t_list=list(args.t_list), mom=int(args.mom),
        device=str(device), rank=int(rank), mpi_size=int(size),
        host=__import__("socket").gethostname())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
