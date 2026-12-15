#!/usr/bin/env python3
"""Minimal QCU Clover BiStabCG example, with explicit ABI lifecycle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np

try:
    from ._common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_CSW, DEFAULT_MASS,
                          acceptance_relaxed, convergence_status,
                          cuda_memory_snapshot,
                          estimated_clover_gflops, csw_matches, lime_metadata,
                          qdp_gauge_to_qcu, read_h5, read_h5_metadata,
                          read_qdp_gauge, resolve_csw, resolve_path, write_h5,
                          write_json)
except ImportError:
    from _common import (DATA_DIR, DEFAULT_ATOL, DEFAULT_CSW, DEFAULT_MASS,
                         acceptance_relaxed, convergence_status,
                         cuda_memory_snapshot,
                         estimated_clover_gflops, csw_matches, lime_metadata,
                         qdp_gauge_to_qcu, read_h5, read_h5_metadata,
                         read_qdp_gauge, resolve_csw, resolve_path, write_h5,
                         write_json)

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


_QCU_UNAVAILABLE_REASON: Optional[str] = None


def qcu_unavailable_reason() -> Optional[str]:
    """Why the last ``qcu_available()`` call returned False, or None if it worked.

    ``qcu_available`` used to swallow every exception, so a malformed
    environment variable surfaced to the caller as a bare
    "QCU extension/CUDA unavailable" -- which points at the extension, not at
    the variable. Record the real cause so the SKIP message can carry it.
    """
    return _QCU_UNAVAILABLE_REASON


def qcu_available() -> bool:
    global _QCU_UNAVAILABLE_REASON
    try:
        import torch
        from pyqcu.cuda import qcu
    except Exception as exc:
        # Import failures are the interesting case: a bad PYQCU_PROCESS_GRID or
        # a missing DTK library both land here, and both look identical to a
        # genuinely absent extension unless the exception is kept.
        _QCU_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return False
    if not torch.cuda.is_available():
        _QCU_UNAVAILABLE_REASON = "torch.cuda.is_available() is False"
        return False
    if not hasattr(qcu, "applyCloverBistabCgQcu"):
        _QCU_UNAVAILABLE_REASON = "pyqcu.cuda.qcu lacks applyCloverBistabCgQcu"
        return False
    _QCU_UNAVAILABLE_REASON = None
    return True


def prepare_case(lat, mass, csw, atol, max_iter, device, gauge_path=None,
                 source_path=None, seed=42, grid=None, dtype=None,
                 stout_steps=0, stout_rho=0.125, stout_dir_ignore=4,
                 boundary_phase=None):
    """Create a loaded QCU case and return (runtime, fields, references, kappa).

    ``lat`` is this rank's **local** volume when ``grid`` is given; the C++
    ``LatticeSet`` reads ``params[_LAT_*]`` as local sizes and uses the grid only
    to derive neighbours and global-boundary hop signs, so passing the global
    lattice with a partitioned grid makes every kernel walk past its operand.

    ``dtype`` is a torch complex dtype (``torch.complex64`` by default).  It
    matters for the multigrid decision: with c64 the coarse level sits at the
    fp32 floor (~1e-7) and a solve targeting 1e-9 stalls there, while c128 has
    room below it.  ``stout_steps``/``stout_rho``/``stout_dir_ignore`` apply
    stout smearing to the gauge **before** the clover term is built, which is
    the configuration real MG studies use.
    """
    import torch
    from pyqcu import tools
    from pyqcu.torch import dslash, smear
    from pyqcu.cuda import QcuRuntime, define

    cdt = torch.complex64 if dtype is None else dtype
    rdt = torch.float32 if cdt is torch.complex64 else torch.float64
    runtime_kwargs = dict(mass=mass, csw=csw, atol=atol, device=device, plan=1,
                          max_iter=max_iter, seed=seed, dtype=cdt)
    if grid is not None:
        runtime_kwargs["grid"] = grid
    runtime = QcuRuntime.from_lattice(lat, **runtime_kwargs)
    # Four-direction boundary phase travels in the shared set_ptrs word (slot
    # SET_PTRS_BOUNDARY_PHASE_); t_boundary=-1 is the antiperiodic time
    # direction every finite-temperature study uses.
    if boundary_phase is not None:
        tools.encode_boundary_phase(boundary_phase)  # validate
        runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = \
            tools.encode_boundary_phase(boundary_phase)
    compact = tuple(define.lat_shape(runtime.params))
    g = torch.empty((2, 3, 3, 4, *compact), dtype=cdt,
                    device=runtime.device)
    src = torch.empty((2, 4, 3, *compact), dtype=cdt,
                      device=runtime.device)
    out = torch.empty_like(src)

    if gauge_path is None:
        runtime.configure(plan=define._SET_PLAN_N_1_)
        runtime.call("applyGaussGaugeQcu", g)
    else:
        path = resolve_path(gauge_path, resolve_path(None, gauge_path))
        if path.suffix == ".lime":
            qcu_gauge = qdp_gauge_to_qcu(read_qdp_gauge(path))
        else:
            qcu_gauge = read_h5(path)
        if tuple(qcu_gauge.shape[-4:]) != tuple(runtime.lattice):
            raise ValueError(
                f"gauge lattice {tuple(qcu_gauge.shape[-4:])} does not match "
                f"--lat {tuple(runtime.lattice)}")
        full_gauge = torch.from_numpy(qcu_gauge).to(dtype=cdt)
        g.copy_(tools.oooxyzt2poooxyzt(full_gauge).to(device=runtime.device))

    if source_path is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
        real = torch.randn((2, 4, 3, *compact), generator=gen, dtype=rdt)
        imag = torch.randn((2, 4, 3, *compact), generator=gen, dtype=rdt)
        src.copy_(torch.complex(real, imag).to(runtime.device))
    else:
        source = read_h5(resolve_path(source_path, resolve_path(None, source_path)))
        src.copy_(tools.oooxyzt2poooxyzt(torch.from_numpy(source).to(
            device=runtime.device, dtype=cdt)))

    # Stout smearing happens on the full-site gauge BEFORE the clover term, the
    # same order the production drivers and QUDA use.
    if int(stout_steps) > 0:
        full_g = tools.poooxyzt2oooxyzt(input_array=g)
        full_g = smear.stout_smear(
            full_g, nstep=int(stout_steps), rho=float(stout_rho),
            support_parallel=grid is not None,
            dir_ignore=int(stout_dir_ignore))
        g.copy_(tools.oooxyzt2poooxyzt(input_array=full_g))

    runtime.configure(plan=define._SET_PLAN2_)
    ce, cei = runtime.make_clover(g, with_inverse=True, parity=0)
    co, coi = runtime.make_clover(g, with_inverse=True, parity=1)
    return runtime, (g, src, out, ce, co, cei, coi), dslash, tools, kappa(mass)


def kappa(mass: float) -> float:
    return 1.0 / (2.0 * mass + 8.0)


def true_residual(fields, operator, tools, kappa_value: float,
                  csw: float, boundary_phase=None) -> float:
    import torch
    g, src, out, _, _, _, _ = fields
    u = tools.poooxyzt2oooxyzt(g)
    x = tools.poooxyzt2oooxyzt(out)
    b = tools.poooxyzt2oooxyzt(src)
    rdt = torch.float32 if u.dtype is torch.complex64 else torch.float64
    u0 = torch.ones(1, dtype=rdt, device=u.device)
    clover = operator.make_clover(
        u, kappa=torch.tensor([kappa_value], dtype=rdt, device=u.device),
        u_0=u0, csw=csw)
    residual = (operator.give_wilson(x, u,
                                     torch.tensor([kappa_value], dtype=rdt,
                                                  device=u.device),
                                     u_0=u0, with_I=True,
                                     boundary_phase=boundary_phase) +
                operator.give_clover(x, clover) - b)
    return float(torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(b))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--mass", type=float, default=None,
                        help="QCU mass; defaults to LIME Mass or 0.05")
    parser.add_argument("--csw", type=float, default=None,
                        help="Clover coefficient; defaults to LIME metadata or "
                             f"{DEFAULT_CSW:g}")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64",
                        help="field precision (c128 is the one where a 1e-9 "
                             "target is reachable)")
    parser.add_argument("--stout-steps", type=int, default=0,
                        help="stout smearing steps before the clover term")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"),
        help="four-direction global boundary phase (x,y,z,t)")
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None,
        help="-1 makes the time direction antiperiodic (alias for "
             "--boundary-phase 1 1 1 -1)")
    parser.add_argument("--gauge", default=None, help="QCU HDF5 or QUDA .lime")
    parser.add_argument("--source", default=None, help="QCU full fermion HDF5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mixed-precision", action="store_true",
        help="enable G40 true mixed-precision Clover BiCGStab "
             "(PYQCU_CLOVER_BISTABCG_MIXED=1; c64 Krylov + c128 true residual)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="untimed solve repetitions before sampling")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timed solve repetitions; report the median")
    parser.add_argument("--output", default=None, help="optional QCU solution HDF5")
    parser.add_argument("--report", default="performance_qcu_bistabcg.json")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats >= 1")

    if not qcu_available():
        print(json.dumps({"status": "SKIP", "reason": "QCU extension/CUDA unavailable"}))
        return 0
    gauge_csw = None
    gauge_metadata = {}
    reference_mass = None
    comparison_valid = True
    warnings = []
    if args.gauge is not None:
        gauge_path = resolve_path(args.gauge, resolve_path(None, args.gauge))
        if gauge_path.suffix == ".lime":
            meta = lime_metadata(gauge_path)
            gauge_metadata = meta
            gauge_csw = meta.get("csw")
            reference_mass = meta.get("reference_mass")
        elif gauge_path.suffix in (".h5", ".hdf5"):
            meta = read_h5_metadata(gauge_path)
            gauge_metadata = meta
            gauge_csw = meta.get("csw")
            reference_mass = meta.get("reference_mass", meta.get("mass"))
    if args.mass is not None:
        mass = float(args.mass)
        mass_source = "cli"
    elif reference_mass is not None:
        mass = float(reference_mass)
        mass_source = "gauge-metadata"
    else:
        mass = DEFAULT_MASS
        mass_source = "safe-default"
    if mass < 0.0 and args.gauge is None:
        comparison_valid = False
        warnings.append(
            "negative mass with the generated gauge is not a reference Chroma "
            "configuration; provide a matching LIME gauge instead")
    csw = resolve_csw(args.csw, gauge_metadata)
    if not csw_matches(csw, gauge_csw):
        comparison_valid = False
        warnings.append(
            f"requested csw={csw:g} differs from LIME metadata csw={gauge_csw:g}")
    import torch as _torch
    from pyqcu import tools as _phase_tools
    _boundary_phase = _phase_tools.normalize_boundary_phase(
        args.boundary_phase if args.boundary_phase is not None
        else (None if args.t_boundary is None
              else (1, 1, 1, int(args.t_boundary))))
    _cdt = _torch.complex64 if args.dtype == "c64" else _torch.complex128
    _phase = (_boundary_phase
              if _boundary_phase != (1, 1, 1, 1) else None)
    runtime, fields, operator, tools, kappa_value = prepare_case(
        tuple(args.lat), mass, csw, args.atol, args.max_iter, args.device,
        args.gauge, args.source, args.seed, dtype=_cdt,
        stout_steps=args.stout_steps, stout_rho=args.stout_rho,
        stout_dir_ignore=args.stout_dir_ignore, boundary_phase=_phase)
    import torch
    from pyqcu.cuda import define
    if args.mixed_precision:
        os.environ["PYQCU_CLOVER_BISTABCG_MIXED"] = "1"
    g, src, out, ce, co, cei, coi = fields
    runtime.configure(plan=define._SET_PLAN1_)
    memory = None
    samples = []
    iterations = 0
    for repeat in range(args.warmup + args.repeats):
        with runtime.operation("applyCloverBistabCgQcu") as operation:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            operation(out, src, g, ce, co, cei, coi)
            end.record()
            torch.cuda.synchronize(runtime.device)
            wall = start.elapsed_time(end) / 1000.0
            iterations = int(operation.read(
                "getCloverBistabCgIterationsQcu"))
        if repeat >= args.warmup:
            samples.append(wall)
        memory = cuda_memory_snapshot(runtime.device)
    wall_seconds = median(samples)
    residual = true_residual(fields, operator, tools, kappa_value, csw,
                             boundary_phase=_phase)
    converged, status, residual_acceptance = convergence_status(
        residual, args.atol, comparison_valid=comparison_valid,
        dtype=np.complex64 if args.dtype == "c64" else np.complex128)
    if args.output:
        output = resolve_path(args.output, resolve_path(None, args.output))
        write_h5(output, tools.poooxyzt2oooxyzt(out).detach().cpu().numpy(), metadata={
            "solver": "applyCloverBistabCgQcu", "mass": mass,
            "kappa": kappa_value, "csw": csw, "atol": args.atol,
        })
    report = {
        "backend": "qcu", "solver": "applyCloverBistabCgQcu",
        "mixed_precision": os.environ.get(
            "PYQCU_CLOVER_BISTABCG_MIXED", "0") not in ("", "0"),
        "lattice": list(args.lat), "mass": mass, "mass_source": mass_source,
        "kappa": kappa_value, "mass_normalization": "kappa",
        "csw": csw, "gauge_csw": gauge_csw,
        "reference_mass": reference_mass, "comparison_valid": comparison_valid,
        "warnings": warnings, "iterations": iterations, "wall_seconds": wall_seconds,
        "wall_samples": samples, "warmup": args.warmup,
        "seconds_per_iteration": wall_seconds / iterations if iterations > 0 else None,
        "final_true_residual": residual,
        "residual_history": [],
        "residual_history_source": "not exposed by QCU BiStabCG native interface",
        "gflops": estimated_clover_gflops(tuple(args.lat), iterations, wall_seconds),
        "memory": memory,
        "residual_acceptance": residual_acceptance,
        "atol_relaxed_by_dtype_floor": acceptance_relaxed(
            residual, args.atol,
            dtype=np.complex64 if args.dtype == "c64" else np.complex128),
        "converged": converged,
        "status": status,
    }
    report_path = resolve_path(args.report, DATA_DIR / args.report)
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
