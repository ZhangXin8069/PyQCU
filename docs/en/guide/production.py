#!/usr/bin/env python3
"""Complete production solve driver for cuda-qcu, kupl-qcu and torch-qcu.

The program is self-contained: it reads a gauge configuration (HDF5/LIME/NPY)
or generates one, optionally applies stout smearing, builds a point/wall/random
source (or reads one), solves with the selected kernel and solver, recomputes
the true residual independently, and writes the solution HDF5 plus a JSON
report.  A native solve that fails its independent residual gate never
publishes the output file.

Examples
--------
CPU KUPL, 4 MPI ranks, standalone Clover BiCGStab::

    mpirun -np 4 python docs/en/guide/production.py \\
      --kernel kupl-qcu --dtype c128 --mass -0.277 --csw 1.160920226 \\
      --tol 1e-8 --gauge gauge.h5 --lat 32 32 32 64 --grid 2 2 1 1 \\
      --source point --output solution.h5 --report report.json

CUDA/DCU, one process per device, real Legacy multigrid (level 2)::

    mpirun -np 4 python docs/en/guide/production.py \\
      --kernel cuda-qcu --device cuda:$SLURM_LOCALID --dtype c128 \\
      --gauge gauge.h5 --lat 32 32 32 64 --grid 1 1 1 4 \\
      --mass -0.277 --csw 1.160920226 --tol 1e-8 \\
      --solver mg --levels 2 --mg-grid 4 4 4 4 --dof 12 4 \\
      --source wall --output solution.h5 --report report.json

Small self-contained smoke run (no input file)::

    python docs/en/guide/production.py --kernel torch-qcu --lat 4 4 4 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", choices=("cuda-qcu", "kupl-qcu", "torch-qcu"),
                        default="kupl-qcu")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--device", default=None,
                        help="torch device; default cpu for torch/kupl, "
                             "cuda:$SLURM_LOCALID (or cuda:0) for cuda-qcu")
    parser.add_argument("--gauge", default=None,
                        help="gauge file (HDF5 canonical, LIME/QDP NPY/NPZ); "
                             "omit to generate a random gauge field")
    parser.add_argument("--gauge-layout", choices=("qcu", "qdp", "quda"),
                        default=None, help="override input gauge layout")
    parser.add_argument("--generate-sigma", type=float, default=0.1,
                        help="gauge random width when --gauge is omitted")
    parser.add_argument("--lat", nargs=4, type=int, default=None,
                        help="global lattice X Y Z T (defaults to gauge shape)")
    parser.add_argument("--grid", nargs=4, type=int, default=None,
                        help="MPI rank grid Gx Gy Gz Gt; default from MPI size")
    parser.add_argument("--mass", type=float, default=0.05)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--tol", type=float, default=None,
                        help="relative solver tolerance (default 1e-6 c64, 1e-8 c128)")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1)
    parser.add_argument("--boundary-phase", nargs=4, type=int, choices=(1, -1),
                        default=None, metavar=("PX", "PY", "PZ", "PT"))
    parser.add_argument("--stout-nstep", type=int, default=0)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--source", choices=("point", "wall", "random", "file"),
                        default="point")
    parser.add_argument("--source-file", default=None)
    parser.add_argument("--source-site", nargs=4, type=int, default=(0, 0, 0, 0))
    parser.add_argument("--source-t", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--solver", choices=("bicgstab", "mg"), default="bicgstab")
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 4),
                        help="per-level null-vector counts; dof[1] is the "
                             "native coarse-space size E")
    parser.add_argument("--nv-iters", type=int, default=3)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=1)
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e9)
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default=None)
    return parser.parse_args(argv)


def _skip(kernel, reason):
    print(json.dumps({"status": "SKIP", "kernel": kernel, "reason": str(reason)}))
    return 2


def _build_torch_reference(g_local, mass, csw, phase, grid_size):
    """Full-lattice Torch Clover operator used for the independent residual."""
    import pyqcu.cann as torch
    from pyqcu.torch import dslash
    kappa = 1.0 / (2.0 * float(mass) + 8.0)
    clover = dslash.make_clover(
        U=g_local, kappa=float(kappa), u_0=1.0,
        support_parallel=(grid_size > 1), csw=float(csw))
    operator = dslash.operator(
        U=g_local, clover_term=clover, kappa=float(kappa), u_0=1.0,
        boundary_phase=phase, verbose=False)
    return operator


def _native_build_mg(runtime, define, backend, qcu_module, gauge_parity,
                     clovers, local_lat, args, tol):
    """Build and wire a real level-2 Legacy hierarchy on KUPL or CUDA."""
    import pyqcu.cann as torch
    from pyqcu.solver import Multigrid

    if int(args.levels) != 2:
        raise ValueError("this guide builds native level-2 hierarchies only; "
                         "use --levels 2 (deeper native hierarchies need a "
                         "prebuilt coarse cache)")
    if len(args.dof) < 2:
        raise ValueError("--dof must contain at least two entries: 12 E")
    params = runtime.params
    argv = runtime.argv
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
    null_vectors = torch.zeros(
        (E, e, coarse[0], mg[0], coarse[1], mg[1],
         coarse[2], mg[2], coarse[3], mg[3]),
        dtype=gauge_parity.dtype, device=device)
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
                null_vectors, gauge_parity, *clovers,
                runtime.set_ptrs, params, E, e, *fine_odd, *coarse,
                int(args.nv_iters), int(args.seed), 1e-2)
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
                *clovers, runtime.set_ptrs, params, E, e,
                *fine_odd, *coarse)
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

    # Keep the asset tensors alive for the entire lifetime of the solver.
    keepalive = (null_vectors, sitting, hop_nn, hop_diag)
    ce, co, cei, coi = clovers
    mg_solver = Multigrid(
        variant="legacy", backend=backend,
        params=runtime.params, argv=runtime.argv, set_ptrs=runtime.set_ptrs,
        gauge=gauge_parity, clover_even=ce, clover_odd=co,
        clover_even_inv=cei, clover_odd_inv=coi)
    return mg_solver, keepalive


def main(argv=None):
    args = _parse_args(argv)
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())

    # The process grid must be fixed before importing pyqcu backend modules.
    if args.grid is not None:
        grid = tuple(int(v) for v in args.grid)
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)
        from pyqcu import tools
    else:
        from pyqcu import tools
        grid = tuple(int(v) for v in tools.give_grid_size())
        os.environ["PYQCU_PROCESS_GRID"] = ",".join(str(v) for v in grid)
    if int(grid[0] * grid[1] * grid[2] * grid[3]) != size:
        raise SystemExit(
            f"--grid {grid} does not multiply to MPI size {size}")

    phase = (tuple(int(v) for v in args.boundary_phase)
             if args.boundary_phase is not None
             else (1, 1, 1, int(args.t_boundary)))
    tools.encode_boundary_phase(phase)  # validate
    if args.kernel == "kupl-qcu" and any(v != 1 for v in phase):
        os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(str(v) for v in phase)

    import pyqcu.cann as torch
    from pyqcu import lattice

    # Kernel availability probe: an absent optional native library is SKIP.
    if args.kernel == "kupl-qcu":
        try:
            from pyqcu.kupl import qcu as qcu_module
        except Exception as exc:  # pragma: no cover - environment dependent
            return _skip(args.kernel, f"{type(exc).__name__}: {exc}")
    elif args.kernel == "cuda-qcu":
        try:
            from pyqcu.cuda import qcu as qcu_module
        except Exception as exc:  # pragma: no cover - environment dependent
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

    # ------------------------------------------------------------------
    # Gauge and source I/O (rank 0 reads/builds globally, MPI scatters slabs)
    # ------------------------------------------------------------------
    if rank == 0:
        if args.gauge is not None:
            gauge_np, gauge_meta = tools.read_gauge(
                args.gauge, layout=args.gauge_layout)
            gauge_t = torch.from_numpy(gauge_np).to(dtype=dtype)
            global_lat = tuple(int(v) for v in gauge_t.shape[-4:])
        else:
            global_lat = tuple(int(v) for v in (args.lat or (8, 8, 8, 16)))
            gauge_t = torch.zeros((3, 3, 4, *global_lat), dtype=dtype,
                                  device=torch.device("cpu"))
            lattice.generate_gauge_field(
                gauge_t, sigma=float(args.generate_sigma),
                seed=int(args.seed) + 1, verbose=False)
            gauge_meta = {}
    else:
        gauge_t = None
        gauge_meta = None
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
            raise SystemExit(
                f"local extent on axis {axis} must be even: "
                f"{global_lat[axis]} / {grid[axis]}")
    local_lat = tuple(global_lat[i] // grid[i] for i in range(4))
    g_local = tools.whole_xyzt2local_xyzt(
        dtype, torch.device("cpu"), list(global_lat), gauge_t, root=0)
    g_local = g_local.contiguous().to(device=device, dtype=dtype)

    if int(args.stout_nstep) > 0:
        from pyqcu.torch import smear
        g_local = smear.stout_smear(
            g_local, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
            support_parallel=(size > 1),
            dir_ignore=int(args.stout_dir_ignore))
        g_local = g_local.contiguous()

    if rank == 0:
        if args.source == "file":
            if not args.source_file:
                raise SystemExit("--source file requires --source-file")
            source_np, _ = tools.read_fermion(args.source_file)
            source_t = torch.from_numpy(source_np).to(dtype=dtype)
        elif args.source == "point":
            source_t = lattice.point_source(
                list(global_lat), [int(v) for v in args.source_site],
                dtype=dtype)
        elif args.source == "wall":
            source_t = lattice.wall_source(
                list(global_lat), int(args.source_t), dtype=dtype)
        else:
            generator = torch.Generator(device="cpu").manual_seed(
                int(args.seed) + 2)
            real = torch.randn(
                (4, 3, *global_lat), generator=generator,
                dtype=torch.float32 if dtype is torch.complex64 else torch.float64,
                device=torch.device("cpu"))
            imag = torch.randn(
                (4, 3, *global_lat), generator=generator,
                dtype=torch.float32 if dtype is torch.complex64 else torch.float64,
                device=torch.device("cpu"))
            source_t = (real + 1j * imag).to(dtype)
        if tuple(source_t.shape[-4:]) != global_lat:
            raise SystemExit(
                f"source lattice {tuple(source_t.shape[-4:])} != {global_lat}")
    else:
        source_t = None
    b_local = tools.whole_xyzt2local_xyzt(
        dtype, torch.device("cpu"), list(global_lat), source_t, root=0)
    b_local = b_local.contiguous().to(device=device, dtype=dtype)

    # ------------------------------------------------------------------
    # Solver execution (unified selectors: Krylov / Multigrid)
    # ------------------------------------------------------------------
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.kupl.linear_operator import KuplLinearOperator
    from pyqcu.cuda.linear_operator import CudaLinearOperator
    from pyqcu.api import BiCGStabControl
    from pyqcu.solver import Krylov, Multigrid
    from pyqcu.torch.dslash import TorchLinearOperator

    backend_name = ("kupl" if args.kernel == "kupl-qcu" else
                    "cuda" if args.kernel == "cuda-qcu" else "torch")
    kappa = 1.0 / (2.0 * float(args.mass) + 8.0)

    setup_seconds = 0.0
    solve_seconds = 0.0
    iterations = None
    native_mg_state = None

    try:
        if args.solver == "mg" and int(args.levels) < 2:
            raise SystemExit("real multigrid requires --levels >= 2")

        if backend_name == "torch":
            if args.solver == "bicgstab":
                torch_op = _build_torch_reference(
                    g_local, args.mass, args.csw, phase, size)
                adapter = TorchLinearOperator(torch_op, mode="full")
                started = time.perf_counter()
                result = Krylov(
                    backend="torch", method="bicgstab", operator=adapter,
                    control=BiCGStabControl(rtol=tol, max_iter=int(args.max_iter))
                ).solve_result(b_local)
                solve_seconds = time.perf_counter() - started
                x_full = result.x.to(device=device, dtype=dtype)
                iterations = result.krylov_iterations
                ref_op = torch_op
            else:
                from pyqcu.torch import dslash
                if len(args.dof) < int(args.levels):
                    raise SystemExit(
                        "--dof needs one entry per level for torch multigrid")
                clover_full = dslash.make_clover(
                    U=g_local, kappa=float(kappa), u_0=1.0,
                    support_parallel=(size > 1), csw=float(args.csw))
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
                started = time.perf_counter()
                mg.setup()
                setup_seconds = time.perf_counter() - started
                started = time.perf_counter()
                try:
                    x_full = mg.solve(b_local)
                finally:
                    mg.close()
                solve_seconds = time.perf_counter() - started
                x_full = x_full.to(device=device, dtype=dtype)
                ref_op = dslash.operator(
                    U=g_local, clover_term=clover_full, kappa=float(kappa),
                    u_0=1.0, boundary_phase=phase, verbose=False)
        else:
            # Native KUPL / CUDA path: one runtime + parity Clover assets.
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
            rhs_parity = torch.zeros(
                (2, 4, 3, *compact), dtype=dtype, device=device)
            rhs_parity.copy_(tools.oooxyzt2poooxyzt(b_local.contiguous()))
            runtime.configure(plan=define._SET_PLAN2_)
            ce, cei = runtime.make_clover(
                gauge_parity, with_inverse=True, parity=0)
            co, coi = runtime.make_clover(
                gauge_parity, with_inverse=True, parity=1)
            clovers = (ce, co, cei, coi)

            if args.solver == "bicgstab":
                op_type = (KuplLinearOperator if backend_name == "kupl"
                           else CudaLinearOperator)
                operator = op_type(
                    runtime=runtime, gauge=gauge_parity, parity=1,
                    clover=clovers)
                started = time.perf_counter()
                result = Krylov(
                    backend=backend_name, method="bicgstab", operator=operator,
                    control=BiCGStabControl(rtol=tol, max_iter=int(args.max_iter))
                ).solve_result(rhs_parity)
                solve_seconds = time.perf_counter() - started
                x_parity = result.x
                iterations = result.krylov_iterations
            else:
                mg, native_mg_state = _native_build_mg(
                    runtime, define, backend_name, qcu_module, gauge_parity,
                    clovers, local_lat, args, tol)
                started = time.perf_counter()
                mg.setup()
                setup_seconds = time.perf_counter() - started
                started = time.perf_counter()
                try:
                    x_parity = mg.solve(rhs_parity)
                finally:
                    mg.close()
                solve_seconds = time.perf_counter() - started
            x_full = tools.poooxyzt2oooxyzt(
                x_parity.contiguous()).to(device=device, dtype=dtype)
            ref_op = _build_torch_reference(
                g_local, args.mass, args.csw, phase, size)

        # Independent true residual on the final-precision full operator.
        residual_vector = ref_op.matvec(x_full) - b_local
        residual_norm = tools.norm(residual_vector)
        rhs_norm = tools.norm(b_local)
        relative_residual = (0.0 if rhs_norm == 0.0
                             else float(residual_norm / rhs_norm))
        import math
        finite = bool(torch.isfinite(x_full).all().item()) and math.isfinite(
            relative_residual)
        eps = 1.1920928955078125e-7 if args.dtype == "c64" else 2.220446049250313e-16
        acceptance = max(10.0 * tol, 2048.0 * eps)
        status = "PASS" if finite and relative_residual <= acceptance else "FAIL"
    finally:
        del native_mg_state

    # Gather the global solution and publish only on PASS.
    x_global = tools.local_xyzt2whole_xyzt(
        x_full.detach().cpu().contiguous(), root=0) if finite else None
    if rank == 0:
        if status == "PASS" and args.output and x_global is not None:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tools.write_fermion(
                out_path, x_global.cpu().numpy(),
                metadata={"mass": float(args.mass), "csw": float(args.csw),
                          "kernel": args.kernel, "dtype": args.dtype})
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
            "source": args.source,
            "levels": int(args.levels) if args.solver == "mg" else 1,
            "mg_grid": [int(v) for v in args.mg_grid],
            "dof": [int(v) for v in args.dof],
            "iterations": iterations,
            "relative_true_residual": relative_residual,
            "acceptance": acceptance,
            "finite": finite,
            "setup_seconds": setup_seconds,
            "solve_seconds": solve_seconds,
            "output": str(args.output) if (status == "PASS" and args.output
                                           and x_global is not None) else None,
        }
        if args.report:
            report_path = Path(args.report).expanduser()
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
