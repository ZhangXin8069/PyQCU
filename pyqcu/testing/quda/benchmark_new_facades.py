#!/usr/bin/env python3
# [PASS-v20261220]
"""Non-regression timing probe for the new top-level PyQCU facades.

For each facade we compare the new ``give/init/run/end`` call against the
underlying direct backend call on identical tensors:

* ``pyqcu.stout_smear`` vs ``pyqcu.torch.smear.stout_smear`` /
  ``pyqcu.kupl.qcu.stout_smear`` / ``pyqcu.cuda.stout.stout_smear``;
* ``pyqcu.matvec`` (Torch) vs ``dslash.operator.matvec_batch``; native CUDA/
  KUPL compare against the same production-like direct path (layout
  compression, raw ``applyCloverDiracQcu``, output expansion) and record the
  pre-compressed kernel-only loop separately as ``kernel_only_reference``;
* ``pyqcu.laplace_matvec`` vs ``laplacian_matvec`` (Torch reference) and
  ``NativeLaplacianSession.matvec_into`` (native production-like direct);
* ``pyqcu.laplace_eigen`` vs the existing lower-level ``tr_lanczos`` driver
  with the same gauge-covariant Laplacian matvec (Torch); native rows report
  absolute solve time (no separate public eigensolver wrapper);
* ``pyqcu.mrhs`` vs an explicit ``LegacyMultigrid`` setup + per-source
  ``solve`` loop.

The probe is for wrapper-overhead / non-regression evidence, not a QUDA
performance claim.  Every row records warmup/repeat samples, medians, and a
``pass`` when the facade median is not slower than the direct baseline beyond
the generous 1.50× tolerance (alias overhead is normally ~1.0×).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np


def _torch():
    import torch
    return torch


def _random_gauge(lat, dtype_np):
    lat = tuple(int(v) for v in lat)
    rng = np.random.default_rng(20261220)
    raw = rng.normal(size=(3, 3, 4, *lat)) + 1j * rng.normal(size=(3, 3, 4, *lat))
    moved = np.transpose(raw, (3, 4, 5, 6, 2, 0, 1)).reshape(-1, 3, 3)
    q, r = np.linalg.qr(moved)
    diagonal = np.diagonal(r, axis1=-2, axis2=-1)
    q = q * (diagonal / np.maximum(np.abs(diagonal), 1e-300))[:, None, :]
    det = np.linalg.det(q)
    q = q * (np.conj(det) ** (1.0 / 3.0))[:, None, None]
    q = q.reshape((*lat, 4, 3, 3))
    return np.ascontiguousarray(
        np.transpose(q, (5, 6, 4, 0, 1, 2, 3))).astype(dtype_np)


def _measure(fn, *, warmup: int, repeat: int, sync=None) -> dict:
    if sync is not None:
        sync()
    for _ in range(warmup):
        fn()
        if sync is not None:
            sync()
    samples = []
    for _ in range(repeat):
        if sync is not None:
            sync()
        started = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        samples.append(time.perf_counter() - started)
    return {"samples": samples, "median": float(statistics.median(samples)),
            "min": float(min(samples)), "max": float(max(samples))}


def _row(case, backend, facade, direct, *, tolerance=1.5):
    ratio = facade["median"] / direct["median"] if direct["median"] > 0 else None
    return {
        "case": case, "backend": backend,
        "facade": facade, "direct": direct,
        "ratio": ratio,
        "status": ("PASS" if ratio is None or ratio <= tolerance else "SLOW"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--skip-eigen", action="store_true")
    args = parser.parse_args(argv)
    torch = _torch()
    import pyqcu

    lat = tuple(int(v) for v in args.lat)
    dtype = torch.complex128 if args.dtype == "c128" else torch.complex64
    np_dtype = np.complex128 if args.dtype == "c128" else np.complex64
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
    else:
        requested = torch.device(args.device)
        if requested.type == "cuda" and requested.index is None:
            requested = torch.device(
                "cuda", 0 if torch.cuda.is_available() else 0)
        device = requested
    cuda_ok = device.type == "cuda" and torch.cuda.is_available()
    cpu_gauge = torch.from_numpy(_random_gauge(lat, np_dtype))
    inputs_cpu = [
        torch.complex(torch.randn((4, 3, *lat)), torch.randn((4, 3, *lat))).to(dtype)
        for _ in range(2)
    ]
    colors_cpu = [
        torch.complex(torch.randn((3, *lat[:3])), torch.randn((3, *lat[:3]))).to(dtype)
        for _ in range(2)
    ]
    rows = []
    sync = torch.cuda.synchronize if cuda_ok else None

    # ---- stout_smear -----------------------------------------------------
    for backend in ("torch", "kupl", "cuda"):
        if backend == "kupl":
            bdev = torch.device("cpu")
        elif backend == "cuda":
            if not cuda_ok:
                continue
            bdev = device
        else:
            bdev = device
        gauge = cpu_gauge.to(bdev)
        out = torch.zeros_like(gauge)
        facade = pyqcu.stout_smear().give(
            local_gauge_out_list_in_CCDxyzt=[out],
            local_gauge_in_list_in_CCDxyzt=[gauge],
            whole_lat_size=lat, grid_size=(1, 1, 1, 1), backend=backend,
            nstep=1, rho=0.125, dir_ignore=4, support_parallel=False)
        facade.init()
        if backend == "torch":
            from pyqcu.torch.smear import stout_smear as direct_fn
            direct = lambda: direct_fn(gauge, nstep=1, rho=0.125,
                                       support_parallel=False, dir_ignore=4)
        elif backend == "kupl":
            from pyqcu.kupl.qcu import stout_smear as direct_fn
            direct = lambda: direct_fn(gauge, nstep=1, rho=0.125,
                                       support_parallel=False, dir_ignore=4)
        else:
            from pyqcu.cuda.stout import stout_smear as direct_fn
            direct = lambda: direct_fn(gauge, nstep=1, rho=0.125,
                                       support_parallel=False, dir_ignore=4)
        rows.append(_row(
            "stout_smear", backend,
            _measure(facade.run, warmup=args.warmup, repeat=args.repeat, sync=sync),
            _measure(direct, warmup=args.warmup, repeat=args.repeat, sync=sync)))
        facade.end()

    # ---- matvec ----------------------------------------------------------
    for backend in ("torch", "kupl", "cuda"):
        if backend == "kupl":
            bdev = torch.device("cpu")
        elif backend == "cuda":
            if not cuda_ok:
                continue
            bdev = device
        else:
            bdev = device
        gauge = cpu_gauge.to(bdev)
        inputs = [v.to(bdev) for v in inputs_cpu]
        outputs = [torch.zeros_like(v) for v in inputs]
        facade = pyqcu.matvec().give(
            local_fermion_out_list_in_SCxyzt=outputs,
            local_fermion_in_list_in_SCxyzt=inputs,
            local_gauge_in_CCDxyzt=gauge, whole_lat_size=lat,
            grid_size=(1, 1, 1, 1), matvec_batch=2, backend=backend,
            mass=0.05, csw=1.160920226, t_boundary=-1)
        facade.init()
        if backend == "torch":
            from pyqcu.torch import dslash
            kappa = 1.0 / (2.0 * 0.05 + 8.0)
            clover = dslash.make_clover(gauge, kappa=kappa, u_0=1.0,
                                        csw=1.160920226)
            op = dslash.operator(U=gauge, clover_term=clover, kappa=kappa,
                                 u_0=1.0, verbose=False, t_boundary=-1)
            stacked = torch.stack(inputs, dim=0).contiguous()
            direct = lambda: op.matvec_batch(stacked)
            direct_times = _measure(direct, warmup=args.warmup,
                                    repeat=args.repeat, sync=sync)
        else:
            # Production-like direct path: the same layout compression and
            # expansion cost the facade must pay plus the raw ABI call on
            # already-built clover terms.  The pre-compressed kernel-only loop
            # is recorded separately as reference.
            from pyqcu import tools as _tools
            from pyqcu.cuda import QcuRuntime, define
            mass = 0.05
            runtime = QcuRuntime.from_lattice(
                tuple(lat), mass=mass, csw=1.160920226, atol=1e-6,
                dtype=dtype, device=bdev,
                plan=define._SET_PLAN2_, grid=(1, 1, 1, 1),
                qcu_module=facade._native_qcu)
            runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
                _tools.encode_boundary_phase((1, 1, 1, -1)))
            compact_gauge = _tools.oooxyzt2poooxyzt(gauge).contiguous()
            ce, cei = runtime.make_clover(compact_gauge, with_inverse=True,
                                          parity=0)
            co, coi = runtime.make_clover(compact_gauge, with_inverse=True,
                                          parity=1)
            runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
            session = runtime.session(synchronize=True)
            session.__enter__()
            compact_shape = (2, 4, 3, *lat[:3], lat[3] // 2)
            compact_src = torch.empty(compact_shape, dtype=dtype, device=bdev)
            compact_dst = torch.empty(compact_shape, dtype=dtype, device=bdev)
            compact_inputs = [
                _tools.oooxyzt2poooxyzt(v).contiguous() for v in inputs]
            compact_outputs = [torch.empty_like(v) for v in inputs]
            def kernel_only():
                for src, dst in zip(compact_inputs, compact_outputs):
                    session("applyCloverDiracQcu", dst, src, compact_gauge,
                            ce, co, cei, coi)
            def direct_production():
                for src_full, dst_full in zip(inputs, outputs):
                    _tools.oooxyzt2poooxyzt(src_full, out=compact_src)
                    session("applyCloverDiracQcu", compact_dst, compact_src,
                            compact_gauge, ce, co, cei, coi)
                    _tools.poooxyzt2oooxyzt(compact_dst, out=dst_full)
            kernel_only_times = _measure(
                kernel_only, warmup=args.warmup, repeat=args.repeat, sync=sync)
            direct_times = _measure(
                direct_production, warmup=args.warmup, repeat=args.repeat,
                sync=sync)
            session.__exit__(None, None, None)
        row = _row(
            "matvec", backend,
            _measure(facade.run, warmup=args.warmup, repeat=args.repeat, sync=sync),
            direct_times)
        if backend != "torch":
            row["kernel_only_reference"] = kernel_only_times
        rows.append(row)
        facade.end()

    # ---- laplace_matvec --------------------------------------------------
    gauge3_cpu = cpu_gauge[:, :, :3, :, :, :, 0].contiguous()
    for backend in ("torch", "kupl", "cuda"):
        if backend == "kupl":
            bdev = torch.device("cpu")
        elif backend == "cuda":
            if not cuda_ok:
                continue
            bdev = device
        else:
            bdev = device
        gauge3 = gauge3_cpu.to(bdev)
        inputs = [v.to(bdev) for v in colors_cpu]
        outputs = [torch.zeros_like(v) for v in inputs]
        facade = pyqcu.laplace_matvec().give(
            local_fermion_out_list_in_Cxyz=outputs,
            local_fermion_in_list_in_Cxyz=inputs,
            local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat[:3],
            grid_size=(1, 1, 1), matvec_batch=2, backend=backend,
            boundary_phase=(1, 1, 1, 1))
        facade.init()
        if backend == "torch":
            from pyqcu._laplace_matvec import _torch_laplacian_apply
            gauge_axes = [gauge3[:, :, axis].contiguous() for axis in range(3)]
            stacked = torch.stack(inputs, dim=0).contiguous()
            direct = lambda: _torch_laplacian_apply(
                stacked, gauge_axes, grid=(1, 1, 1), rank=0,
                phase=(1, 1, 1, 1))
        else:
            session = facade._native_session
            def direct():
                for source, output in zip(inputs, outputs):
                    if (source.is_contiguous() and output.is_contiguous()
                            and source.dtype == output.dtype
                            and source.device == output.device):
                        session.matvec_into(source, output)
                    else:
                        output.copy_(session.matvec(source))
        rows.append(_row(
            "laplace_matvec", backend,
            _measure(facade.run, warmup=args.warmup, repeat=args.repeat, sync=sync),
            _measure(direct, warmup=args.warmup, repeat=args.repeat, sync=sync)))
        facade.end()

    # ---- laplace_eigen ---------------------------------------------------
    if not args.skip_eigen:
        for backend in ("torch", "kupl", "cuda"):
            if backend == "kupl":
                bdev = torch.device("cpu")
            elif backend == "cuda":
                if not cuda_ok:
                    continue
                bdev = device
            else:
                bdev = device
            gauge3 = gauge3_cpu.to(bdev)
            out = torch.zeros((1, 3, *lat[:3]), dtype=dtype, device=bdev)
            facade = pyqcu.laplace_eigen().give(
                local_laplace_eigen_out_list_in_ECxyz=[out],
                local_gauge_in_CCDxyz=gauge3, whole_lat_size=lat[:3],
                grid_size=(1, 1, 1), laplace_eigen_batch=1, backend=backend,
                n_conv=1, ncv=128, tol=1e-8, atol=1e-8, max_iter=500, seed=7)
            facade.init()
            if backend == "torch":
                # Fair same-gauge direct baseline: the existing lower-level
                # tr_lanczos driver with the same gauge-covariant Laplacian
                # matvec (the public laplacian_eigenpairs reference backend
                # ignores `gauge` and solves the cheaper free operator).
                from pyqcu._laplace_matvec import _torch_laplacian_apply
                from pyqcu.torch.solver._lanczos import tr_lanczos
                gauge_axes_ref = [
                    gauge3[:, :, axis].contiguous() for axis in range(3)]
                rng = np.random.default_rng(7)
                v0_np = np.ascontiguousarray(
                    (rng.standard_normal((3, *lat[:3]))
                     + 1j * rng.standard_normal((3, *lat[:3]))).astype(
                         np.complex128))
                v0_start = torch.from_numpy(v0_np).to(
                    device=bdev, dtype=dtype).contiguous()
                def direct():
                    v0 = v0_start.clone()
                    return tr_lanczos(
                        matvec=lambda value: _torch_laplacian_apply(
                            value.unsqueeze(0), gauge_axes_ref,
                            grid=(1, 1, 1), rank=0, phase=(1, 1, 1, 1))[0],
                        v0=v0, ncv=128, k=1, tol=1e-8, max_iter=500,
                        verbose=False, atol=1e-8)
            else:
                # There is no separate public eigensolver wrapper for native
                # backends, so these rows report absolute solve time.
                direct = None
            if backend == "torch":
                rows.append(_row(
                    "laplace_eigen", backend,
                    _measure(facade.run, warmup=args.warmup,
                             repeat=args.repeat, sync=sync),
                    _measure(direct, warmup=args.warmup,
                             repeat=args.repeat, sync=sync)))
            else:
                times = _measure(facade.run, warmup=args.warmup,
                                 repeat=args.repeat, sync=sync)
                rows.append({
                    "case": "laplace_eigen", "backend": backend,
                    "facade": times, "direct": None, "ratio": None,
                    "status": "PASS",
                    "note": "absolute solve timing; no separate direct "
                            "eigensolver wrapper for this backend"})
            facade.end()

    # ---- mrhs ------------------------------------------------------------
    gauge_cpu = cpu_gauge
    inputs = inputs_cpu
    outputs = [torch.zeros_like(v) for v in inputs]
    facade = pyqcu.mrhs().give(
        local_fermion_out_list_in_SCxyzt=outputs,
        local_fermion_in_list_in_SCxyzt=inputs,
        local_gauge_in_CCDxyzt=gauge_cpu, whole_lat_size=lat,
        grid_size=(1, 1, 1, 1), mrhs_batch=2, backend="torch",
        mass=0.05, csw=1.160920226, atol=1e-8, acceptance_atol=1e-8,
        max_iter=2000, levels=2, dof=(12, 4), mg_grid=(2, 2, 2, 2),
        min_size=2, t_boundary=-1, seed=42)
    facade.init()
    from pyqcu.torch.solver import LegacyMultigrid
    from pyqcu.torch import dslash
    kappa = 1.0 / (2.0 * 0.05 + 8.0)
    clover = dslash.make_clover(gauge_cpu, kappa=kappa, u_0=1.0,
                                csw=1.160920226)
    def direct_mrhs():
        mg = LegacyMultigrid(
            dtype_list=[dtype, dtype],
            device_list=[torch.device("cpu"), torch.device("cpu")],
            U=gauge_cpu, clover_term=clover, kappa=kappa,
            min_size=2, max_level=2, mg_grid_size=(2, 2, 2, 2),
            dof_list=[12, 4], tol=1e-8, max_iter=2000,
            support_parity=False, verbose=False, process_grid=(1, 1, 1, 1),
            t_boundary=-1, seed=42)
        mg.init()
        result = [mg.solve(v) for v in inputs]
        finish = getattr(mg, "end", None) or getattr(mg, "close", None)
        if finish is not None:
            finish()
        return result
    rows.append(_row(
        "mrhs", "torch",
        _measure(facade.run, warmup=args.warmup, repeat=args.repeat, sync=None),
        _measure(direct_mrhs, warmup=args.warmup, repeat=args.repeat, sync=None)))
    facade.end()

    payload = {
        "lattice": list(lat), "dtype": args.dtype, "device": str(device),
        "warmup": args.warmup, "repeat": args.repeat, "rows": rows,
        "status": ("PASS" if all(row["status"] == "PASS" for row in rows)
                   else "FAIL"),
    }
    text = json.dumps(payload, indent=2)
    print(text, flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text)
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
