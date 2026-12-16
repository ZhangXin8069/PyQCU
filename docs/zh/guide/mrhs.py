#!/usr/bin/env python3
"""Complete multi-right-hand-side (MRHS) production driver.

The operator (and, with ``--solver mg``, the real Legacy multigrid hierarchy)
is built once and shared by all ``--batch B`` right-hand sides through
``pyqcu.solver.solve_mrhs_shared``.  Every right-hand side gets its own
independent final-precision true residual; the batch solution is written as
an HDF5 dataset ``data`` with shape ``[B, 4, 3, X, Y, Z, T]``.

Examples
--------
KUPL native standalone BiCGStab, 4 MPI ranks, 4 point sources::

    mpirun -np 4 python docs/en/guide/mrhs.py \\
      --kernel kupl-qcu --dtype c128 --gauge gauge.h5 \\
      --lat 32 32 32 64 --grid 2 2 1 1 --mass -0.277 --csw 1.160920226 \\
      --tol 1e-8 --batch 4 --source point \\
      --output solutions.h5 --report mrhs.json

CUDA/DCU native real Legacy multigrid (level 2) sharing one hierarchy::

    mpirun -np 4 python docs/en/guide/mrhs.py \\
      --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \\
      --gauge gauge.h5 --lat 32 32 32 64 --grid 1 1 1 4 \\
      --mass -0.277 --csw 1.160920226 --tol 1e-8 --batch 4 \\
      --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \\
      --output solutions.h5 --report mrhs.json

Small self-contained smoke run::

    python docs/en/guide/mrhs.py --kernel torch-qcu --lat 4 4 4 8 --batch 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=("cuda-qcu", "kupl-qcu", "torch-qcu"),
                        default="kupl-qcu")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--device", default=None)
    parser.add_argument("--gauge", default=None)
    parser.add_argument("--gauge-layout", choices=("qcu", "qdp", "quda"),
                        default=None)
    parser.add_argument("--generate-sigma", type=float, default=0.1)
    parser.add_argument("--lat", nargs=4, type=int, default=None)
    parser.add_argument("--grid", nargs=4, type=int, default=None)
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1)
    parser.add_argument("--boundary-phase", nargs=4, type=int, choices=(1, -1),
                        default=None, metavar=("PX", "PY", "PZ", "PT"))
    parser.add_argument("--stout-nstep", type=int, default=0)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--source", choices=("point", "random", "file"),
                        default="point")
    parser.add_argument("--source-file", default=None,
                        help="HDF5 with data [B,4,3,X,Y,Z,T]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--solver", choices=("bicgstab", "mg"), default="bicgstab")
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 4))
    parser.add_argument("--nv-iters", type=int, default=3)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=1)
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e9)
    parser.add_argument("--compare-sequential", action="store_true",
                        help="also time B fresh setups and solves")
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default=None)
    return parser.parse_args(argv)


def _skip(kernel, reason):
    print(json.dumps({"status": "SKIP", "kernel": kernel, "reason": str(reason)}))
    return 2


def _native_mg_params(runtime, define, qcu_module, gauge_parity, clovers,
                      local_lat, args, tol):
    """Build and attach a level-2 native Legacy hierarchy to ``runtime``."""
    import pyqcu.cann as torch
    from pyqcu.solver import Multigrid

    if int(args.levels) != 2:
        raise ValueError("native guide multigrid supports --levels 2 only")
    if len(args.dof) < 2:
        raise ValueError("--dof must contain at least two entries: 12 E")
    params, argv = runtime.params, runtime.argv
    fine_odd = (local_lat[0], local_lat[1], local_lat[2], local_lat[3] // 2)
    mg = [int(v) for v in args.mg_grid]
    if any(fine_odd[i] % mg[i] for i in range(4)) or any(
            fine_odd[i] // mg[i] < 1 for i in range(4)):
        raise ValueError(
            f"--mg-grid {mg} must divide the odd lattice {fine_odd}")
    coarse = tuple(fine_odd[i] // mg[i] for i in range(4))
    E, e = int(args.dof[1]), 12
    params[define._MG_NUM_LEVEL_] = 2
    params[define._MG_LEVEL1_E_] = E
    params[define._MG_LEVEL1_X_] = coarse[0]
    params[define._MG_LEVEL1_Y_] = coarse[1]
    params[define._MG_LEVEL1_Z_] = coarse[2]
    params[define._MG_LEVEL1_T_] = coarse[3]
    params[define._MG_LEVEL1_MAX_ITER_] = int(args.coarse_max_iter)
    params[define._MG_LEVEL1_DATA_TYPE_] = int(params[define._DATA_TYPE_])
    params[define._MG_LEVEL1_NUM_RESTART_] = int(args.restart)
    argv[define._MG_LEVEL1_ATOL_] = float(tol * args.coarse_tol_factor)
    params[define._MG_USE_DEFLATE_] = 1
    params[define._MG_USE_OUTER_MODE_] = (
        define._MG_MODE_FGMRES_ | define._MG_MODE_MR_SMOOTHER_
        | ((12 + 1) << define._MG_MODE_MU_POST_SHIFT_))
    params[define._MG_MU_PRE_] = 2

    device = runtime.device
    null_shape = (E, e, coarse[0], mg[0], coarse[1], mg[1],
                  coarse[2], mg[2], coarse[3], mg[3])
    null_vectors = torch.zeros(
        null_shape, dtype=gauge_parity.dtype, device=device)
    sitting = torch.zeros((E, E, *coarse),
                          dtype=gauge_parity.dtype, device=device)
    hop_nn = torch.zeros((2, 4, E, E, *coarse),
                         dtype=gauge_parity.dtype, device=device)
    hop_diag = torch.zeros((2, 2, 6, E, E, *coarse),
                           dtype=gauge_parity.dtype, device=device)
    old_plan = int(params[define._SET_PLAN_])
    old_parity = int(params[define._PARITY_])
    try:
        params[define._PARITY_] = 1
        params[define._SET_PLAN_] = define._SET_PLAN1_
        with runtime.session():
            status = qcu_module.applyMultigridBuildNullVectorsQcu(
                null_vectors, gauge_parity, *clovers, runtime.set_ptrs, params,
                E, e, *fine_odd, *coarse, int(args.nv_iters), int(args.seed), 1e-2)
            if status not in (None, 0):
                raise RuntimeError(f"null-vector builder failed: {status}")
            flat = null_vectors.reshape(E, e, *fine_odd).contiguous()
            blocked = torch.zeros_like(null_vectors)
            qcu_module.applyMultigridLocalOrthogonalizeQcu(
                flat, blocked, E, e, *fine_odd, *coarse,
                int(params[define._DATA_TYPE_]))
            null_vectors = blocked
            status = qcu_module.applyMultigridBuildStencilLocalQcu(
                sitting, hop_nn, hop_diag, null_vectors, gauge_parity,
                *clovers, runtime.set_ptrs, params, E, e, *fine_odd, *coarse)
            if status not in (None, 0):
                raise RuntimeError(f"stencil builder failed: {status}")
    finally:
        params[define._SET_PLAN_] = old_plan
        params[define._PARITY_] = old_parity
    params[define._SET_PLAN_] = define._SET_PLAN1_
    params[define._PARITY_] = 1
    base = define._SET_PTRS_COARSE_BASE_
    for slot, tensor in enumerate((null_vectors, hop_nn, hop_diag, sitting)):
        runtime.set_ptrs[base + slot] = tensor.contiguous().data_ptr()
    ce, co, cei, coi = clovers
    solver = Multigrid(
        variant="legacy", backend=("kupl" if args.kernel == "kupl-qcu" else "cuda"),
        params=params, argv=argv, set_ptrs=runtime.set_ptrs,
        gauge=gauge_parity, clover_even=ce, clover_odd=co,
        clover_even_inv=cei, clover_odd_inv=coi)
    return solver, (null_vectors, sitting, hop_nn, hop_diag)


def main(argv=None):
    args = _parse_args(argv)
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if args.grid is not None:
        grid = tuple(int(v) for v in args.grid)
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)
        from pyqcu import tools
    else:
        from pyqcu import tools
        grid = tuple(int(v) for v in tools.give_grid_size())
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)
    if int(grid[0] * grid[1] * grid[2] * grid[3]) != size:
        raise SystemExit(f"--grid {grid} does not multiply to MPI size {size}")

    phase = (tuple(int(v) for v in args.boundary_phase)
             if args.boundary_phase is not None
             else (1, 1, 1, int(args.t_boundary)))
    tools.encode_boundary_phase(phase)
    if args.kernel == "kupl-qcu" and any(v != 1 for v in phase):
        os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(str(v) for v in phase)

    import pyqcu.cann as torch
    from pyqcu import lattice

    if args.kernel == "kupl-qcu":
        try:
            from pyqcu.kupl import qcu as qcu_module
        except Exception as exc:
            return _skip(args.kernel, f"{type(exc).__name__}: {exc}")
    elif args.kernel == "cuda-qcu":
        try:
            from pyqcu.cuda import qcu as qcu_module
        except Exception as exc:
            return _skip(args.kernel, f"{type(exc).__name__}: {exc}")
        if not torch.cuda.is_available():
            return _skip(args.kernel, "no CUDA/DCU device visible")
    else:
        qcu_module = None

    if args.device is None:
        if args.kernel == "cuda-qcu":
            local = (os.environ.get("SLURM_LOCALID")
                     or os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK"))
            device_name = f"cuda:{local}" if local is not None else "cuda:0"
        else:
            device_name = "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    tol = (float(args.tol) if args.tol is not None
           else (1e-6 if args.dtype == "c64" else 1e-8))
    batch = int(args.batch)
    if batch < 1:
        raise SystemExit("--batch must be >= 1")

    # ------------------------------------------------------------------
    # Global gauge and B source fields -> rank-local slabs
    # ------------------------------------------------------------------
    if rank == 0:
        if args.gauge is not None:
            gauge_np, _ = tools.read_gauge(args.gauge, layout=args.gauge_layout)
            gauge_t = torch.from_numpy(gauge_np).to(dtype=dtype)
            global_lat = tuple(int(v) for v in gauge_t.shape[-4:])
        else:
            global_lat = tuple(int(v) for v in (args.lat or (8, 8, 8, 16)))
            gauge_t = torch.zeros((3, 3, 4, *global_lat), dtype=dtype,
                                  device=torch.device("cpu"))
            lattice.generate_gauge_field(
                gauge_t, sigma=float(args.generate_sigma),
                seed=int(args.seed) + 1, verbose=False)
        if args.source == "file":
            if not args.source_file:
                raise SystemExit("--source file requires --source-file")
            source_np, _ = tools.read_fermion(args.source_file)
            source_t = torch.from_numpy(source_np).to(dtype=dtype)
            if source_t.ndim != 7 or int(source_t.shape[0]) < batch:
                raise SystemExit(
                    "--source-file must hold [B,4,3,X,Y,Z,T] with B >= --batch")
            if tuple(source_t.shape[-4:]) != global_lat:
                raise SystemExit("source lattice does not match gauge lattice")
        elif args.source == "point":
            sources = []
            for index in range(batch):
                src = lattice.point_source(
                    list(global_lat),
                    [(index * 3) % global_lat[0],
                     (index * 5) % global_lat[1],
                     (index * 7) % global_lat[2],
                     index % global_lat[3]], dtype=dtype)
                sources.append(src)
            source_t = torch.stack(sources, dim=0)
        else:
            generator = torch.Generator(device="cpu").manual_seed(
                int(args.seed) + 3)
            real_dtype = (torch.float32 if dtype is torch.complex64
                          else torch.float64)
            real = torch.randn(
                (batch, 4, 3, *global_lat), generator=generator,
                dtype=real_dtype, device=torch.device("cpu"))
            imag = torch.randn(
                (batch, 4, 3, *global_lat), generator=generator,
                dtype=real_dtype, device=torch.device("cpu"))
            source_t = (real + 1j * imag).to(dtype)
    else:
        gauge_t = None
        source_t = None
        global_lat = None
    global_lat = tuple(int(v) for v in comm.bcast(global_lat, root=0))
    if args.lat is not None and tuple(args.lat) != global_lat:
        raise SystemExit(
            f"--lat {tuple(args.lat)} does not match gauge lattice {global_lat}")
    for axis in range(4):
        if global_lat[axis] % grid[axis]:
            raise SystemExit(
                f"--grid {grid} does not divide lattice {global_lat}")
        if (global_lat[axis] // grid[axis]) % 2:
            raise SystemExit("every local extent must be even")
    local_lat = tuple(global_lat[i] // grid[i] for i in range(4))
    g_local = tools.whole_xyzt2local_xyzt(
        dtype, torch.device("cpu"), list(global_lat), gauge_t, root=0)
    g_local = g_local.contiguous().to(device=device, dtype=dtype)
    if int(args.stout_nstep) > 0:
        from pyqcu.torch import smear
        g_local = smear.stout_smear(
            g_local, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
            support_parallel=(size > 1),
            dir_ignore=int(args.stout_dir_ignore)).contiguous()
    rhs_local = []
    for index in range(batch):
        src_slice = None if source_t is None else source_t[index]
        field = tools.whole_xyzt2local_xyzt(
            dtype, torch.device("cpu"), list(global_lat), src_slice, root=0)
        rhs_local.append(field.contiguous().to(device=device, dtype=dtype))

    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.kupl.linear_operator import KuplLinearOperator
    from pyqcu.cuda.linear_operator import CudaLinearOperator
    from pyqcu.api import BiCGStabControl, MRHSControl
    from pyqcu.solver import Krylov, Multigrid, solve_mrhs_shared
    from pyqcu.torch import dslash
    from pyqcu.torch.dslash import TorchLinearOperator

    backend_name = ("kupl" if args.kernel == "kupl-qcu" else
                    "cuda" if args.kernel == "cuda-qcu" else "torch")
    kappa = 1.0 / (2.0 * float(args.mass) + 8.0)

    reference_operator = dslash.operator(
        U=g_local,
        clover_term=dslash.make_clover(
            U=g_local, kappa=float(kappa), u_0=1.0,
            support_parallel=(size > 1), csw=float(args.csw)),
        kappa=float(kappa), u_0=1.0, boundary_phase=phase, verbose=False)

    def build_context():
        """One setup: runtime/operator/clover and optionally the MG hierarchy."""
        context = {"close": lambda: None, "iterations": []}
        if backend_name == "torch":
            if args.solver == "bicgstab":
                adapter = TorchLinearOperator(reference_operator, mode="full")

                def solve_torch(b_local):
                    outcome = Krylov(
                        backend="torch", method="bicgstab", operator=adapter,
                        control=BiCGStabControl(
                            rtol=tol, max_iter=int(args.max_iter))
                    ).solve_result(b_local)
                    context["iterations"].append(
                        int(outcome.krylov_iterations or 0))
                    return outcome.x
                context["solve"] = solve_torch
            else:
                clover_full = dslash.make_clover(
                    U=g_local, kappa=float(kappa), u_0=1.0,
                    support_parallel=(size > 1), csw=float(args.csw))
                if len(args.dof) < int(args.levels):
                    raise ValueError("--dof needs one entry per level")
                mg = Multigrid(
                    variant="legacy", backend="torch",
                    dtype_list=[dtype] * int(args.levels),
                    device_list=[device] * int(args.levels),
                    U=g_local, clover_term=clover_full, kappa=float(kappa),
                    max_level=int(args.levels), min_size=2,
                    mg_grid_size=[int(v) for v in args.mg_grid],
                    dof_list=[int(v) for v in args.dof[:int(args.levels)]],
                    tol=tol, max_iter=int(args.max_iter),
                    num_restart=int(args.restart), support_parity=True,
                    boundary_phase=phase, verbose=False)
                mg.setup()

                def solve_torch_mg(b_local):
                    context["iterations"].append(0)
                    return mg.solve(b_local).clone()
                context["solve"] = solve_torch_mg
                context["close"] = mg.close
            return context

        runtime = QcuRuntime.from_lattice(
            local_lat, mass=float(args.mass), csw=float(args.csw),
            atol=tol, dtype=dtype, device=device, plan=1,
            max_iter=int(args.max_iter), grid=grid,
            qcu_module=qcu_module, seed=int(args.seed))
        runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
            tools.encode_boundary_phase(phase))
        compact = define.lat_shape(runtime.params)
        gauge_parity = torch.zeros(
            (2, 3, 3, 4, *compact), dtype=dtype, device=device)
        gauge_parity.copy_(tools.oooxyzt2poooxyzt(g_local.contiguous()))
        runtime.configure(plan=define._SET_PLAN2_)
        ce, cei = runtime.make_clover(gauge_parity, with_inverse=True, parity=0)
        co, coi = runtime.make_clover(gauge_parity, with_inverse=True, parity=1)
        clovers = (ce, co, cei, coi)

        if args.solver == "bicgstab":
            op_type = (KuplLinearOperator if backend_name == "kupl"
                       else CudaLinearOperator)
            native_operator = op_type(
                runtime=runtime, gauge=gauge_parity, parity=1, clover=clovers)

            def solve_one(b_local):
                rhs_parity = tools.oooxyzt2poooxyzt(b_local.contiguous()).to(
                    device=device, dtype=dtype)
                result = Krylov(
                    backend=backend_name, method="bicgstab",
                    operator=native_operator,
                    control=BiCGStabControl(rtol=tol, max_iter=int(args.max_iter))
                ).solve_result(rhs_parity)
                context["iterations"].append(
                    int(result.krylov_iterations or 0))
                return tools.poooxyzt2oooxyzt(
                    result.x.contiguous()).to(device=device, dtype=dtype)
            context["solve"] = solve_one
        else:
            mg, keepalive = _native_mg_params(
                runtime, define, qcu_module, gauge_parity, clovers, local_lat,
                args, tol)
            mg.setup()
            context["keepalive"] = keepalive
            context["mg"] = mg

            def solve_mg(b_local):
                context["iterations"].append(0)
                rhs_parity = tools.oooxyzt2poooxyzt(b_local.contiguous()).to(
                    device=device, dtype=dtype)
                out = mg.solve(rhs_parity)
                return tools.poooxyzt2oooxyzt(
                    out.contiguous()).to(device=device, dtype=dtype)
            context["solve"] = solve_mg
            context["close"] = mg.close
        context["gauge_parity"] = gauge_parity
        context["clovers"] = clovers
        return context

    started = time.perf_counter()
    shared_context = build_context()
    setup_seconds = time.perf_counter() - started
    try:
        # solve_mrhs_shared calls setup() once and recomputes every residual
        # through ``apply`` (the full-precision reference operator).
        result = solve_mrhs_shared(
            backend=backend_name,
            setup=lambda: shared_context,
            solve=lambda ctx, rhs: ctx["solve"](rhs),
            apply=lambda ctx, x: reference_operator.matvec(x),
            b_batch=torch.stack(list(rhs_local), dim=0),
            control=MRHSControl(rtol=tol, max_iter=int(args.max_iter),
                                block_size=batch),
            iterations=lambda ctx, index: int(ctx["iterations"][index]),
            norm=tools.norm,
            verbose=False)
    finally:
        shared_context["close"]()

    sequential_seconds = None
    if args.compare_sequential:
        started = time.perf_counter()
        for index in range(batch):
            ctx = build_context()
            try:
                ctx["solve"](rhs_local[index])
            finally:
                ctx["close"]()
        sequential_seconds = time.perf_counter() - started

    relative = [float(v) for v in result.relative_true_residual]
    eps = 1.1920928955078125e-7 if args.dtype == "c64" else 2.220446049250313e-16
    acceptance = max(10.0 * tol, 2048.0 * eps)
    finite = all(math.isfinite(v) for v in relative)
    status = "PASS" if (finite and all(v <= acceptance for v in relative)) else "FAIL"

    # Gather each solution on rank 0; publish the batch HDF5 only on PASS.
    global_solutions = []
    if finite and status == "PASS":
        for x_local in result.x:
            global_solutions.append(tools.local_xyzt2whole_xyzt(
                x_local.detach().cpu().contiguous(), root=0))
    if rank == 0:
        output_written = None
        if status == "PASS" and args.output and len(global_solutions) == batch:
            import h5py
            import numpy as np
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            batch_np = np.stack(
                [item.cpu().numpy() for item in global_solutions], axis=0)
            temp_path = out_path.with_name(out_path.name + ".partial")
            with h5py.File(temp_path, "w") as handle:
                handle.create_dataset("data", data=batch_np)
                handle.attrs["mass"] = float(args.mass)
                handle.attrs["csw"] = float(args.csw)
                handle.attrs["kernel"] = args.kernel
                handle.attrs["dtype"] = args.dtype
            os.replace(temp_path, out_path)
            output_written = str(out_path)
        report = {
            "status": status,
            "kernel": args.kernel,
            "backend": backend_name,
            "solver": args.solver,
            "dtype": args.dtype,
            "lattice": list(global_lat),
            "grid": list(grid),
            "local_lattice": list(local_lat),
            "mpi_size": size,
            "mass": float(args.mass),
            "kappa": float(kappa),
            "csw": float(args.csw),
            "tol": tol,
            "atol": tol,
            "boundary_phase": list(phase),
            "stout": {"nstep": int(args.stout_nstep),
                      "rho": float(args.stout_rho),
                      "dir_ignore": int(args.stout_dir_ignore)},
            "batch": batch,
            "source": args.source,
            "levels": int(args.levels) if args.solver == "mg" else 1,
            "mg_grid": [int(v) for v in args.mg_grid],
            "dof": [int(v) for v in args.dof],
            "iterations": [int(v) for v in result.iterations],
            "relative_true_residual": relative,
            "acceptance": acceptance,
            "converged_per_rhs": [bool(v) for v in result.converged_per_rhs],
            "finite": finite,
            "setup_seconds": setup_seconds,
            "shared_total_seconds": float(result.solve_seconds),
            "solve_seconds_per_rhs": [float(v) for v in
                                      result.diagnostics.get("solve_seconds", ())],
            "sequential_total_seconds": sequential_seconds,
            "output": output_written,
        }
        if args.report:
            report_path = Path(args.report).expanduser()
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
