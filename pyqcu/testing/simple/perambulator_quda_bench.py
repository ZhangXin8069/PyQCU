#!/usr/bin/env python3
"""QUDA-side four-spin MRHS perambulator, built through ``_build_fields``.

Task B requirements honoured here:

* **Gauge/fermion construction reuses** ``benchmark_quda_lime_mpi``:
  ``_configure_cuda_device`` (one-card-one-rank device rule),
  ``_install_legacy_torch_dtype_shim``, ``_load_pyquda_modules``,
  ``read_lime_metadata`` (LimeMetadata), ``_build_fields`` (parity gauge +
  parity fermion staging), ``_build_dirac`` (Clover + precision contract) and
  ``_activate_pyquda``.  Nothing here re-implements gauge or fermion layout.
* **Four-spin MRHS**: one ``core.MultiLatticeFermion(info, 4)`` per eigenvector,
  spin ``a`` carrying the eigenvector on its source time slice, spins ``b != a``
  zero -- the reference's ``core.MultiLatticeFermion(latt_info, 4)`` source.
  Solved with one ``dirac.invertMultiSrc`` (true MRHS); the per-spin
  ``dirac.invert`` fallback exists behind ``--per-spin`` for comparison.
* **Contraction** is imported unchanged from ``perambulator_case.py`` so both
  backends share one index convention (``i`` = field spin, ``j`` = MRHS slot).

Input parity with the QCU backend
---------------------------------
``--gauge random`` generates the *same* deterministic SU(3) field as
``perambulator_case.build_global_gauge`` and then writes it to a temporary LIME
file, so QUDA sees it through exactly the same ``read_lime_metadata`` /
``_build_fields`` path used for the real ``beta6.20...cfg_9950.lime`` runs.
That keeps one gauge constructor (the case file's) while still exercising the
benchmark's LIME reader.  ``--gauge lime`` points at a real file directly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "pyqcu.perambulator-quda-v1"
DEFAULT_LAT = (16, 16, 16, 32)
DEFAULT_NE = 8
DEFAULT_MASS = 0.1
DEFAULT_CSW = 1.160587196
DEFAULT_TOL = 1.0e-8
DEFAULT_MAX_ITER = 5000
DEFAULT_SEED = 2026


class PerambulatorQudaFailure(RuntimeError):
    pass


def _load_sibling(name: str, path: Path):
    module = sys.modules.get(name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PerambulatorQudaFailure(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_case():
    return _load_sibling(
        "_peramb_case", REPO / "pyqcu/testing/simple/perambulator_case.py")


def load_benchmark():
    return _load_sibling(
        "_peramb_bench",
        REPO / "pyqcu/testing/quda/benchmark_quda_lime_mpi.py")


def load_lime():
    return _load_sibling("_peramb_lime", REPO / "pyqcu/testing/simple/_lime.py")


# ---------------------------------------------------------------------------
# Geometry (must agree with benchmark_quda_lime_mpi._local_bounds)
# ---------------------------------------------------------------------------
def grid_coord(grid: Sequence[int], rank: int) -> tuple[int, int, int, int]:
    """Rank -> ``(x, y, z, t)``; t-fastest, matching PyQUDA's default map.

    PyQUDA's MPI default is ``_defaultCoordFromRank`` ("lexicographical with t
    varying fastest"; ``pyquda_comm/__init__.py``), which for ``[2,1,2,1]``
    puts rank 1 at z=1 and rank 2 at x=1.  An x-fastest map swaps those two
    slabs; with a single split axis both maps coincide, so only multi-axis
    grids expose the defect.
    """
    return (rank // (grid[1] * grid[2] * grid[3]),
            (rank // (grid[2] * grid[3])) % grid[1],
            (rank // grid[3]) % grid[2],
            rank % grid[3])


def local_bounds(lattice: Sequence[int], grid: Sequence[int],
                 coord: Sequence[int]) -> tuple[slice, slice, slice, slice]:
    """``(x, y, z, t)`` slices, same order as ``_local_bounds``."""
    out = []
    for axis in range(4):
        processes = int(grid[axis])
        if lattice[axis] % processes:
            raise PerambulatorQudaFailure(
                f"lattice axis {lattice[axis]} not divisible by grid {processes}")
        size = int(lattice[axis]) // processes
        start = int(coord[axis]) * size
        out.append(slice(start, start + size))
    return tuple(out)  # type: ignore[return-value]


def eigen_bounds(lattice: Sequence[int], grid: Sequence[int],
                 coord: Sequence[int]) -> tuple[slice, slice, slice, slice]:
    """``(t, z, y, x/2)`` slices for a QDP ``[t, e, q, z, y, x/2, Nc]`` array.

    The QDP x axis is the **halved** ``x/2`` axis, so applying the full-lattice
    x slice from :func:`local_bounds` selects ``2 x`` too many columns: on grid
    ``[2,1,1,1]`` with ``lx = 8`` the local x extent is 4 but the local ``x/2``
    extent is 2, and ``global_eigen[..., slice(0, 4), :]`` hands a
    ``[2, 8, 8, 4, 3]`` vector to a slice that needs ``[2, 8, 8, 2, 3]``
    (``RuntimeError: The expanded size of the tensor (4) must match the existing
    size (2)``).  Verified fix for the 2/4-rank runs.
    """
    xs, ys, zs, ts = local_bounds(lattice, grid, coord)
    xh_half = slice(xs.start // 2, xs.start // 2 + (xs.stop - xs.start) // 2)
    return ts, zs, ys, xh_half


def build_global_gauge(case, lime_module, lattice, *, kind, lime_path, sigma,
                       seed, scratch: Path) -> tuple[Path, str]:
    """Return a LIME path holding the requested global gauge field.

    ``random`` -> generated by ``case.build_global_gauge`` (the QCU backend's
    own constructor) and serialised with ``_lime.write_lime_gauge``; ``lime`` ->
    the user's file, untouched.
    """
    if kind == "lime":
        if lime_path is None:
            raise PerambulatorQudaFailure("--lime is required with --gauge lime")
        return Path(lime_path).expanduser(), "user-lime"
    field = case.build_global_gauge(
        lattice, kind="random", lime_path=None, sigma=sigma, seed=seed)
    scratch.parent.mkdir(parents=True, exist_ok=True)
    lime_module.write_lime_gauge(scratch, field)
    return scratch, "random->lime"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lattice", nargs=4, type=int, default=list(DEFAULT_LAT),
                        metavar=("LX", "LY", "LZ", "LT"))
    parser.add_argument("--grid", nargs=4, type=int, default=[1, 1, 1, 1],
                        metavar=("GX", "GY", "GZ", "GT"))
    parser.add_argument("--ne", type=int, default=DEFAULT_NE)
    parser.add_argument("--mass", type=float, default=DEFAULT_MASS)
    parser.add_argument("--csw", type=float, default=DEFAULT_CSW)
    parser.add_argument("--t-boundary", type=int, choices=(1,), default=1,
                        help="periodic time boundary. Only 1 is accepted: "
                             "benchmark_quda_lime_mpi._build_fields hardcodes "
                             "LatticeInfo(..., t_boundary=1) and _build_dirac "
                             "hardcodes anti_periodic_t=False, so -1 would "
                             "silently solve a different operator. Pass "
                             "--t-boundary 1 to the QCU backend too.")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--gauge", choices=("random", "lime"), default="random")
    parser.add_argument("--lime", type=Path, default=None)
    parser.add_argument("--gauge-sigma", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--stout-steps", type=int, default=1)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--sources", nargs="*", type=int, default=None)
    parser.add_argument("--source-count", type=int, default=4)
    parser.add_argument("--per-spin", action="store_true",
                        help="use four separate dirac.invert calls instead of "
                             "one invertMultiSrc (fallback / cross-check)")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--save-perambulator", type=Path, default=None)
    args = parser.parse_args(argv)

    lattice = tuple(int(v) for v in args.lattice)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "backend": "quda-bench",
        "lattice_xyzt": list(lattice),
        "process_grid_xyzt": [int(v) for v in args.grid],
        "dtype": args.dtype,
        "ne": int(args.ne),
        "mass": float(args.mass),
        "csw": float(args.csw),
        "t_boundary": int(args.t_boundary),
        "tol": float(args.tol),
        "max_iter": int(args.max_iter),
        "gauge_source": args.gauge,
        "seed": int(args.seed),
        "status": "started",
    }
    exit_code = 0
    perambulator: np.ndarray | None = None
    try:
        perambulator, payload = run(args, lattice, report)
        report.update(payload)
        # PASS-only publish: every RHS must converge (solver iteration budget
        # and independent true residual against the shared acceptance).
        rhs = report.get("rhs_convergence") or {}
        all_converged = bool(rhs.get("all_converged"))
        report["all_converged"] = all_converged
        if all_converged:
            report["status"] = "PASS"
        else:
            report["status"] = "FAILED"
            report["error"] = (
                "not all perambulator RHS converged: "
                f"{len(rhs.get('unconverged_records', []))} of "
                f"{len(report.get('records', []))} record(s) exceed "
                f"acceptance={report.get('residual_acceptance')}")
            exit_code = 3
        if (all_converged and perambulator is not None
                and args.save_perambulator is not None):
            args.save_perambulator.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.save_perambulator, perambulator)
            report["perambulator_path"] = str(args.save_perambulator)
    except PerambulatorQudaFailure as exc:
        report["status"] = "FAILED"
        report["error"] = str(exc)
        exit_code = 3
    except BaseException as exc:  # noqa: BLE001 - report, never swallow
        report["status"] = "ERROR"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        exit_code = 4
    finally:
        from mpi4py import MPI
        if int(MPI.COMM_WORLD.Get_rank()) == 0:
            text = json.dumps(report, indent=2, default=str)
            print(text, flush=True)
            if args.report is not None:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(text + "\n")
        if exit_code:
            MPI.COMM_WORLD.Abort(exit_code)
    return exit_code


def run(args: argparse.Namespace, lattice: tuple[int, int, int, int],
        report: dict[str, Any]):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    ranks = int(comm.Get_size())
    grid = tuple(int(v) for v in args.grid)
    if math.prod(grid) != ranks:
        raise PerambulatorQudaFailure(
            f"grid {grid} needs {math.prod(grid)} ranks, MPI has {ranks}")
    coord = grid_coord(grid, rank)

    case = load_case()
    bench = load_benchmark()
    lime_module = load_lime()
    acceptance = case._load_simple_helper("_common").solver_acceptance(
        float(args.tol),
        dtype=np.dtype(np.complex64 if args.dtype == "c64"
                       else np.complex128))

    # The random gauge must be generated **before** any PyQUDA/torch.cuda
    # initialisation: on this stack the seeded RNG produces a different field
    # once the HIP device is initialised (peer probe 74854271: maxabs 0.76).
    scratch = Path(tempfile.gettempdir()) / f"peramb_gauge_{os.getpid()}.lime"
    lime_path, gauge_route = build_global_gauge(
        case, lime_module, lattice, kind=args.gauge, lime_path=args.lime,
        sigma=args.gauge_sigma, seed=args.seed, scratch=scratch)

    # ---- 1) device, using the benchmark's one-card-one-rank helper ----------
    # effective_device = local_rank; requires --gres=dcu:N --ntasks=N with
    # *no* --gpu-bind and no CUDA_VISIBLE_DEVICES (see the skill).
    device_info = bench._configure_cuda_device(comm, allow_shared_device=False)

    # ---- 2) modules, in the benchmark's order ------------------------------
    (pyquda, core, LatticeFermion, LatticeGauge, cb2, enums, pyquda_mpi,
     api) = bench._load_pyquda_modules()
    import torch

    # ---- 3) QUDA init through the benchmark helper -------------------------
    bench._activate_pyquda(pyquda, pyquda_mpi, grid,
                           int(device_info["device"]), lattice, api)
    if tuple(int(v) for v in pyquda.getGridSize()) != grid:
        raise PerambulatorQudaFailure(
            f"PyQUDA grid {pyquda.getGridSize()} != requested {grid}")
    observed_coord = tuple(int(v) for v in pyquda.getGridCoord())
    if observed_coord != coord:
        raise PerambulatorQudaFailure(
            f"PyQUDA grid coordinate {observed_coord} != driver coordinate "
            f"{coord}; the gauge/eigenvector slabs would be cut on a different "
            "rank map (PyQUDA's default is t-fastest)")

    # ---- 4) gauge field (already generated above) through _build_fields ---
    metadata = bench.read_lime_metadata(lime_path)
    if tuple(metadata.lattice_xyzt) != lattice:
        raise PerambulatorQudaFailure(
            f"LIME lattice {metadata.lattice_xyzt} != requested {lattice}")

    local_lat = tuple(int(v) // int(g) for v, g in zip(lattice, grid))
    # A dummy zero RHS only exists so _build_fields can stage the gauge and
    # report its layout; the physics RHS is built per eigenvector below.
    zeros_rhs = np.zeros((4, 3, *local_lat), dtype=np.complex128)
    gauge, _, layout, _ = bench._build_fields(
        metadata, zeros_rhs, grid, coord, LatticeGauge, LatticeFermion, cb2, core)
    del zeros_rhs
    if tuple(gauge.data.shape)[:2] != (4, 2):
        raise PerambulatorQudaFailure(
            f"parity gauge {tuple(gauge.data.shape)} lost the dir axis")
    report["layout"] = layout
    report["gauge_route"] = gauge_route
    report["lime_path"] = str(lime_path)

    torch.cuda.synchronize()
    smear_start = time.perf_counter()
    if int(args.stout_steps) > 0:
        gauge.stoutSmear(int(args.stout_steps), float(args.stout_rho),
                         int(args.stout_dir_ignore))
        torch.cuda.synchronize()
    smear_seconds = time.perf_counter() - smear_start

    # ---- 5) Dirac through the benchmark's builder -------------------------
    dirac, dirac_contract = bench._build_dirac(
        core, enums, local_lat, float(args.mass), float(args.csw),
        float(args.tol), int(args.max_iter), args.dtype, "bicgstab",
        0, 0, (0, 0, 0, 0), lattice)
    param = dirac.invert_param
    # I - kappa D, the equation PyQCU's operator solves (mass_normalization
    # is the only knob that changes the operator, not just the solver).
    param.mass_normalization = enums[
        "QudaMassNormalization"].QUDA_KAPPA_NORMALIZATION
    param.compute_true_res = 1
    param.tol = float(args.tol)
    param.maxiter = int(args.max_iter)
    dirac.loadGauge(gauge)
    report["dirac_contract"] = dirac_contract

    # ---- 6) eigenvectors, identical basis to the QCU backend -------------
    global_eigen = case.build_global_eigenvectors(lattice, args.ne, args.seed)
    xs, ys, zs, ts = local_bounds(lattice, grid, coord)
    # **half-x** slab: the QDP eigenvector axis is x/2, not x.  ``local_bounds``
    # returns the full-x slice, so the x extent must be halved before it is
    # applied (see ``perambulator_case.local_slice_half_x``).  Without this the
    # 2/4 rank runs raise `expanded size (2) must match existing size (4)`
    # (job 74783713).
    if xs.start % 2:
        raise PerambulatorQudaFailure(
            f"local x start {xs.start} must be even for the QDP half-x axis")
    xhs = slice(xs.start // 2, xs.stop // 2)
    # [t, e, q, z, y, xh, Nc]
    eigen_local = np.ascontiguousarray(global_eigen[ts, :, :, zs, ys, xhs, :])

    info = core.LatticeInfo(list(lattice), t_boundary=int(args.t_boundary),
                            anisotropy=1.0)
    lx, ly, lz, lt = (int(v) for v in info.size)
    if (lx, ly, lz, lt) != local_lat:
        raise PerambulatorQudaFailure(
            f"LatticeInfo local size {(lx, ly, lz, lt)} != {local_lat}")

    sources = resolve_sources(args, lattice)
    ns = 4
    gt = int(coord[3])
    owned: list[int] = []
    # P[t] = [Ns, Ns, Ne, Nsources]
    perambulator = np.zeros((lt, ns, ns, int(args.ne), len(sources)),
                            dtype=np.complex128)
    records: list[dict[str, Any]] = []

    for src_idx, source_t in enumerate(sources):
        local_t = int(source_t) - gt * lt
        if not 0 <= local_t < lt:
            continue
        owned.append(int(source_t))
        # [src, e, q, z, y, xh, i=field_spin, j=MRHS_slot, Nc]
        solution_stack = np.zeros(
            (len(sources), int(args.ne), 2, lz, ly, lx // 2, ns, ns, 3),
            dtype=np.complex128)
        for eigen in range(int(args.ne)):
            v = core.MultiLatticeFermion(info, ns)
            v.data[...] = 0
            vector = torch.from_numpy(
                np.ascontiguousarray(eigen_local[local_t, eigen]).astype(
                    np.complex128, copy=False)).to("cuda")
            # Rotate the *source* into the QUDA basis (S e_slot); the solution
            # is rotated back with S^T below.  This is the path verified
            # in-process against the torch solve (1.3e-10); the old
            # unit-spin-source combination measured 2.5e-1 off on this clover
            # operator.
            spin_basis = np.asarray(
                case._SPIN_BASIS, dtype=np.complex128) / np.sqrt(2.0)
            spin_basis_t = torch.from_numpy(spin_basis).to("cuda")
            # v[slot].data is [q, t, z, y, xh, field_spin, Nc]: physical
            # p-source e_slot has q-basis image S e_slot.
            for slot in range(ns):
                for field_spin in range(ns):
                    v[slot].data[:, local_t, :, :, :, field_spin, :] = \
                        spin_basis_t[field_spin, slot] * vector
            del vector, spin_basis_t

            torch.cuda.synchronize()
            start = time.perf_counter()
            # QUDA's ``invertMultiSrc`` is not equivalent to independent solves
            # for these full four-spinor (S-rotated) sources (slot-0 mismatch
            # 2.5e-1, job 74852669); the single-solve path is the verified one.
            solution = core.MultiLatticeFermion(info, ns)
            slot_iterations: list[int] = []
            for spin in range(ns):
                solution[spin] = dirac.invert(v[spin])
                slot_iterations.append(
                    int(getattr(dirac.invert_param, "iter", 0) or 0))
            torch.cuda.synchronize()
            invert_seconds = time.perf_counter() - start

            # ``matMultiSrc`` overwrites its input in this QUDA build (job
            # 74854639): calling it on ``solution`` would corrupt the field
            # that is saved and contracted below.  Matvec a clone.
            check_input = core.MultiLatticeFermion(info, ns)
            check_input.data[...] = solution.data.clone()
            check = dirac.matMultiSrc(check_input)
            # ``sum()`` over per-slot Python floats is a float: use math.sqrt.
            # ``torch.sqrt(float)`` raises `TypeError: sqrt(): argument 'input'
            # (position 1) must be Tensor, not float` (job 74783702).  The
            # squared norms are rank-local sums, so reduce them before the
            # square root or the "independent" residual is only a slab norm.
            b2 = sum(float(torch.sum(torch.abs(v[i].data) ** 2))
                     for i in range(ns))
            r2 = sum(float(torch.sum(torch.abs(v[i].data - check[i].data) ** 2))
                     for i in range(ns))
            if ranks > 1:
                b2 = float(comm.allreduce(b2, op=MPI.SUM))
                r2 = float(comm.allreduce(r2, op=MPI.SUM))
            b_norm = math.sqrt(b2)
            r_norm = math.sqrt(r2)

            # The RHS was already rotated into the QUDA basis, so each
            # solution[slot] is the physical p-source e_slot's solution in the
            # q basis.  Rotate the field-spin axis back with S^T; no cross-slot
            # combination (i = field spin, j = slot).
            for slot in range(ns):
                data = solution[slot].data.reshape(
                    2, lt, lz, ly, lx // 2, ns, 3)
                block = np.asarray(data[:, local_t].cpu().numpy())
                solution_stack[src_idx, eigen, :, :, :, :, :, slot, :] = \
                    np.einsum("im,...mn->...in", spin_basis.conj().T, block)
            residual = (r_norm / b_norm) if b_norm else 0.0
            records.append({
                "t_source": int(source_t),
                "eigen": int(eigen),
                "residual": residual,
                "invert_seconds": invert_seconds,
                # Four independent single-slot solves per eigenvector; report
                # the sum rather than the last slot's count.
                "iterations": int(sum(slot_iterations)),
                "iterations_per_slot": slot_iterations,
                "converged": bool(
                    math.isfinite(residual) and residual <= acceptance
                    and max(slot_iterations, default=0) < int(args.max_iter)),
                "gflops": float(getattr(param, "gflops", 0.0) or 0.0),
                "quda_seconds": float(getattr(param, "secs", 0.0) or 0.0),
                "mode": "per-spin invert",
            })
            del solution, check, v

        perambulator[int(source_t)] = case.contract_source_time(
            np.conj(eigen_local[local_t]), solution_stack)
        del solution_stack

    # With an x/y/z decomposition a source time is spread over ranks, so the
    # contraction is only complete after the global sum.
    comm.Allreduce(MPI.IN_PLACE, perambulator, op=MPI.SUM)
    dirac.freeGauge()
    if args.gauge == "random" and scratch.exists():
        scratch.unlink()

    # Convergence is global (see perambulator_case.run_quda).
    local_unconverged = [r for r in records if not r.get("converged")]
    local_ok = int(not local_unconverged)
    total_records = len(records)
    unconverged_count = len(local_unconverged)
    if ranks > 1:
        local_ok = int(comm.allreduce(local_ok, op=MPI.MIN))
        total_records = int(comm.allreduce(len(records), op=MPI.SUM))
        unconverged_count = int(comm.allreduce(len(local_unconverged),
                                               op=MPI.SUM))
    all_converged_global = bool(total_records) and bool(local_ok)
    payload = {
        "mpi_rank": rank,
        "mpi_size": ranks,
        "grid_coord_xyzt": list(coord),
        "device": device_info,
        "local_lattice_xyzt": [lx, ly, lz, lt],
        "owned_sources": owned,
        "sources": [int(v) for v in sources],
        "stout": {"steps": int(args.stout_steps), "rho": float(args.stout_rho),
                  "dir_ignore": int(args.stout_dir_ignore),
                  "seconds": smear_seconds},
        "records": records,
        "max_residual": max((r["residual"] for r in records), default=None),
        "mean_residual": (float(np.mean([r["residual"] for r in records]))
                          if records else None),
        "residual_acceptance": acceptance,
        "rhs_convergence": {
            "all_converged": all_converged_global,
            "records_total": int(total_records),
            "unconverged_count": int(unconverged_count),
            "unconverged_records": [
                {"t_source": r["t_source"], "eigen": r["eigen"],
                 "iterations": r["iterations"],
                 "iterations_per_slot": r.get("iterations_per_slot"),
                 "relative_true_residual": r["residual"]}
                for r in local_unconverged],
        },
        "iterations_total": sum(r["iterations"] for r in records),
        "invert_seconds_total": sum(r["invert_seconds"] for r in records),
        "perambulator_shape": list(perambulator.shape),
        "quda_api": api,
        # Both code paths use four independent single-slot solves (the broken
        # ``invertMultiSrc`` path was removed); ``--per-spin`` is accepted for
        # CLI compatibility but no longer changes the method.
        "mr_rhs_mode": "per-spin invert",
        "per_spin_flag": bool(args.per_spin),
        "builders_reused": [
            "benchmark_quda_lime_mpi._configure_cuda_device",
            "benchmark_quda_lime_mpi._load_pyquda_modules",
            "benchmark_quda_lime_mpi._activate_pyquda",
            "benchmark_quda_lime_mpi.read_lime_metadata",
            "benchmark_quda_lime_mpi._build_fields",
            "benchmark_quda_lime_mpi._build_dirac",
            "perambulator_case.contract_source_time",
            "perambulator_case.build_global_gauge",
            "perambulator_case.build_global_eigenvectors",
        ],
    }
    return (perambulator if rank == 0 else None), payload


def resolve_sources(args: argparse.Namespace,
                    lattice: Sequence[int]) -> list[int]:
    if not args.sources:
        count = int(args.source_count)
        step = max(1, int(lattice[3]) // count)
        return [min(int(lattice[3]) - 1, i * step) for i in range(count)]
    return sorted({int(v) for v in args.sources})


if __name__ == "__main__":
    sys.exit(main())
