#!/usr/bin/env python3
"""Complete native legacy multigrid (level >= 2) example for KUPL / CUDA.

Builds a real two-level Legacy hierarchy on a small lattice with the native
C++ null-vector and 33-stencil builders, wires the coarse assets into
``set_ptrs[30:34]``, then solves and checks the independently recomputed
full-lattice residual.

Run on CPU KUPL (default)::

    python docs/en/guide/native_mg.py

Run on CUDA/DCU (one device)::

    python docs/en/guide/native_mg.py --backend cuda --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import os
import time


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("kupl", "cuda"), default="kupl")
    parser.add_argument("--device", default=None,
                        help="default cpu for kupl; cuda:0 for cuda")
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument("--mass", type=float, default=0.1)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--mg-grid", nargs=4, type=int, default=(2, 2, 2, 2))
    parser.add_argument("--dof", nargs="+", type=int, default=(12, 4),
                        help="fine 12 and coarse-space E, e.g. 12 4")
    parser.add_argument("--nv-iters", type=int, default=3)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument("--coarse-max-iter", type=int, default=1)
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e9)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    lat = tuple(int(v) for v in args.lat)
    dtype = torch_complex64_or_128(args.dtype)
    device = args.device or ("cpu" if args.backend == "kupl" else "cuda:0")
    phase = (1, 1, 1, int(args.t_boundary)) if args.t_boundary else (1, 1, 1, 1)
    if args.backend == "kupl" and any(v != 1 for v in phase):
        os.environ["KUPL_BOUNDARY_PHASE"] = ",".join(str(v) for v in phase)

    import pyqcu.cann as torch
    from pyqcu import lattice, tools
    from pyqcu.api import BiCGStabControl
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.torch import dslash
    from pyqcu.solver import Multigrid

    if args.backend == "kupl":
        from pyqcu.kupl import qcu as qcu_module
    else:
        from pyqcu.cuda import qcu as qcu_module
        if not torch.cuda.is_available():
            print(json.dumps({"status": "SKIP", "reason": "no CUDA device"}))
            return 2

    # 1. A small gauge and a point source in the canonical full layout.
    U = torch.zeros((3, 3, 4, *lat), dtype=dtype,
                    device=torch.device("cpu"))
    lattice.generate_gauge_field(U, sigma=0.1, seed=int(args.seed),
                                 verbose=False)
    b = lattice.point_source(list(lat), [0, 0, 0, 0], dtype=dtype)
    U = U.to(device)
    b = b.to(device)

    # 2. One runtime plus parity gauge / Clover / source fields.
    runtime = QcuRuntime.from_lattice(
        lat, mass=float(args.mass), csw=float(args.csw), atol=float(args.tol),
        dtype=dtype, device=device, plan=1, max_iter=int(args.max_iter),
        qcu_module=qcu_module, seed=int(args.seed))
    runtime.set_ptrs[tools.SET_PTRS_BOUNDARY_PHASE_] = (
        tools.encode_boundary_phase(phase))
    compact = define.lat_shape(runtime.params)
    gauge = torch.zeros((2, 3, 3, 4, *compact), dtype=dtype, device=device)
    gauge.copy_(tools.oooxyzt2poooxyzt(U.contiguous()))
    rhs = torch.zeros((2, 4, 3, *compact), dtype=dtype, device=device)
    rhs.copy_(tools.oooxyzt2poooxyzt(b.contiguous()))
    runtime.configure(plan=define._SET_PLAN2_)
    ce, cei = runtime.make_clover(gauge, with_inverse=True, parity=0)
    co, coi = runtime.make_clover(gauge, with_inverse=True, parity=1)

    # 3. Configure the two-level Legacy hierarchy in the shared ABI tables.
    fine_odd = (lat[0], lat[1], lat[2], lat[3] // 2)
    mg = [int(v) for v in args.mg_grid]
    if any(fine_odd[i] % mg[i] for i in range(4)):
        raise SystemExit(f"--mg-grid {mg} must divide odd lattice {fine_odd}")
    coarse = tuple(fine_odd[i] // mg[i] for i in range(4))
    E, e = int(args.dof[1]), 12
    params = runtime.params
    params[define._MG_NUM_LEVEL_] = 2
    params[define._MG_LEVEL1_E_] = E
    params[define._MG_LEVEL1_X_] = coarse[0]
    params[define._MG_LEVEL1_Y_] = coarse[1]
    params[define._MG_LEVEL1_Z_] = coarse[2]
    params[define._MG_LEVEL1_T_] = coarse[3]
    params[define._MG_LEVEL1_MAX_ITER_] = int(args.coarse_max_iter)
    params[define._MG_LEVEL1_DATA_TYPE_] = int(params[define._DATA_TYPE_])
    params[define._MG_LEVEL1_NUM_RESTART_] = int(args.restart)
    runtime.argv[define._MG_LEVEL1_ATOL_] = float(
        args.tol * args.coarse_tol_factor)
    params[define._MG_USE_DEFLATE_] = 1
    params[define._MG_USE_OUTER_MODE_] = (
        define._MG_MODE_FGMRES_ | define._MG_MODE_MR_SMOOTHER_
        | ((12 + 1) << define._MG_MODE_MU_POST_SHIFT_))
    params[define._MG_MU_PRE_] = 2

    # 4. Build the coarse basis and 33-tensor stencil with the native builders.
    null_vectors = torch.zeros(
        (E, e, coarse[0], mg[0], coarse[1], mg[1],
         coarse[2], mg[2], coarse[3], mg[3]),
        dtype=dtype, device=device)
    sitting = torch.zeros((E, E, *coarse), dtype=dtype, device=device)
    hop_nn = torch.zeros((2, 4, E, E, *coarse), dtype=dtype, device=device)
    hop_diag = torch.zeros((2, 2, 6, E, E, *coarse), dtype=dtype,
                           device=device)
    old_plan, old_parity = int(params[define._SET_PLAN_]), int(
        params[define._PARITY_])
    try:
        params[define._PARITY_] = 1
        params[define._SET_PLAN_] = define._SET_PLAN1_
        with runtime.session():
            status = qcu_module.applyMultigridBuildNullVectorsQcu(
                null_vectors, gauge, ce, co, cei, coi,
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
                sitting, hop_nn, hop_diag, null_vectors, gauge,
                ce, co, cei, coi, runtime.set_ptrs, params,
                E, e, *fine_odd, *coarse)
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

    # 5. Real level-2 solve through the unified Multigrid selector.
    solver = Multigrid(
        variant="legacy", backend=args.backend,
        params=runtime.params, argv=runtime.argv, set_ptrs=runtime.set_ptrs,
        gauge=gauge, clover_even=ce, clover_odd=co,
        clover_even_inv=cei, clover_odd_inv=coi)
    started = time.perf_counter()
    solver.setup()
    x_parity = solver.solve(rhs)
    solve_seconds = time.perf_counter() - started
    solver.close()
    x = tools.poooxyzt2oooxyzt(x_parity.contiguous()).to(device=device,
                                                         dtype=dtype)

    # 6. Independent full-lattice residual.
    kappa = 1.0 / (2.0 * float(args.mass) + 8.0)
    reference = dslash.operator(
        U=U,
        clover_term=dslash.make_clover(
            U=U, kappa=float(kappa), u_0=1.0, csw=float(args.csw)),
        kappa=float(kappa), u_0=1.0, boundary_phase=phase, verbose=False)
    residual = float(tools.norm(reference.matvec(x) - b) / tools.norm(b))
    print(json.dumps({
        "status": "PASS" if residual < 1e-3 else "FAIL",
        "backend": args.backend, "levels": 2, "coarse": list(coarse),
        "E": E, "residual": residual, "solve_seconds": solve_seconds}))
    assert residual < 1e-3, residual
    return 0


def torch_complex64_or_128(name):
    import pyqcu.cann as torch
    return torch.complex64 if name == "c64" else torch.complex128


if __name__ == "__main__":
    raise SystemExit(main())
