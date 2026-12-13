#!/usr/bin/env python3
"""Ritz spectrum of the CUDA in-run null basis at production size.

The eigCG design (task book 0.3.2) was put on hold after an 8^3x16 KUPL
diagnostic found no spectral gap.  This probe repeats the diagnostic with
the CUDA builder and the production L24 operator: build the null vectors
with applyMultigridBuildNullVectorsQcu, apply the odd-Schur operator to
every column, and diagonalize H = V^dag g5 S V.

Read-only: changes no library state and writes no cache (only the report).
Run under the scheduler with one task and one DCU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)


def unblock(blocked: np.ndarray, E: int, e: int, fine_odd, coarse, mg):
    """Map the blocked lonv layout to the plain [E, e, Xf, Yf, Zf, Tf].

    The blocked tuple [Xc,bx,Yc,by,Zc,bz,Tc,bt] is a SHAPE alias of the
    plain memory order: the mixed-radix index equals
    ((x*Yf+y)*Zf+z)*Tf+t exactly.  A transpose here is wrong -- it breaks
    the per-block orthonormality (2026-12-13: plain Gram 8.9e-16 vs
    permuted 0.31), so the earlier Ritz spectra were of a permuted basis.
    """
    Xf, Yf, Zf, Tf = fine_odd
    return blocked.reshape(E, e, Xf, Yf, Zf, Tf)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gauge", required=True)
    parser.add_argument("--lat", type=int, nargs=4, default=(24, 24, 24, 64))
    parser.add_argument("--mass", type=float, default=-0.277)
    parser.add_argument("--csw", type=float, default=1.160920226)
    parser.add_argument("--dof", type=int, nargs="+", default=(12, 16))
    parser.add_argument("--mg-grid", type=int, nargs=4, default=(4, 4, 4, 4))
    parser.add_argument("--nv-iters", type=int, default=3)
    parser.add_argument("--nv-tol", type=float, default=1.0e-2)
    parser.add_argument("--inner-atol", type=float, default=2.0e-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boundary-phase", type=int, nargs=4,
                        default=(1, 1, 1, -1))
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    import h5py
    import torch
    from pyqcu import tools
    from pyqcu.cuda import define, qcu

    lat = tuple(int(v) for v in args.lat)
    E, e = int(args.dof[1]), 12
    fine_odd = (lat[0], lat[1], lat[2], lat[3] // 2)
    mg = [int(v) for v in args.mg_grid]
    coarse = tuple(fine_odd[axis] // mg[axis] for axis in range(4))
    phase = tuple(int(v) for v in args.boundary_phase)
    device = torch.device("cuda:0")
    torch_dtype = torch.complex128
    os.environ["PYQCU_MG_NV_INNER_ATOL"] = repr(float(args.inner_atol))

    with h5py.File(args.gauge, "r") as handle:
        gauge = np.ascontiguousarray(handle["data"][...])
    gauge_device = torch.from_numpy(gauge).to(
        device=device, dtype=torch_dtype).contiguous()

    onsite_shape = (4, 3, 4, 3, *fine_odd)
    clover_even = torch.empty(onsite_shape, device=device, dtype=torch_dtype)
    clover_odd = torch.empty_like(clover_even)
    even_inv = torch.empty_like(clover_even)
    odd_inv = torch.empty_like(clover_even)
    null_shape = (E, e, coarse[0], mg[0], coarse[1], mg[1], coarse[2], mg[2],
                  coarse[3], mg[3])
    null_vectors = torch.empty(null_shape, device=device, dtype=torch_dtype)

    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_], params[define._LAT_Y_] = lat[:2]
    params[define._LAT_Z_], params[define._LAT_T_] = lat[2:]
    params[define._LAT_XYZT_] = int(np.prod(lat))
    params[define._GRID_X_] = params[define._GRID_Y_] = 1
    params[define._GRID_Z_] = params[define._GRID_T_] = 1
    params[define._NODE_RANK_] = 0
    params[define._NODE_SIZE_] = 1
    params[define._MAX_ITER_] = 1000
    params[define._DATA_TYPE_] = int(define.epytd(torch_dtype).item())
    params[define._SET_INDEX_] = 0
    # LatticeSet allocates its per-plan buffers at applyInitQcu: plan >= 1
    # creates the solver vectors and cuBLAS handles, plan >= 2 the clover
    # send/recv buffers.  Init must therefore see the highest plan used
    # (2026-12-13: init at the default plan 0 left the clover send buffers
    # null and pick_up_u_t VMFaulted).
    params[define._SET_PLAN_] = define._SET_PLAN2_
    params[define._SEED_] = int(args.seed)
    argv = define.make_argv(
        float(args.mass), csw=float(args.csw), atol=1.0e-7,
        data_type=int(params[define._DATA_TYPE_]))
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_, dtype=torch.int64)
    set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
        tools.encode_boundary_phase(phase))

    # torch H2D copies run on the default stream while the QCU kernels run on
    # the LatticeSet's non-blocking stream; barrier before every ABI call.
    torch.cuda.synchronize(device)
    qcu.applyInitQcu(set_ptrs, params, argv)
    try:
        params[define._SET_PLAN_] = define._SET_PLAN2_
        params[define._PARITY_] = 0
        qcu.applyCloversQcu(
            clover_even, even_inv, gauge_device, set_ptrs, params)
        params[define._PARITY_] = 1
        qcu.applyCloversQcu(
            clover_odd, odd_inv, gauge_device, set_ptrs, params)
        params[define._SET_PLAN_] = define._SET_PLAN1_
        started = time.perf_counter()
        status = qcu.applyMultigridBuildNullVectorsQcu(
            null_vectors, gauge_device, clover_even, clover_odd, even_inv,
            odd_inv, set_ptrs, params, E, e, *fine_odd, *coarse,
            int(args.nv_iters), int(args.seed), float(args.nv_tol))
        torch.cuda.synchronize(device)
        null_seconds = time.perf_counter() - started
        if int(status) != 0:
            raise RuntimeError(f"null-vector build failed: {status}")

        blocked = null_vectors.detach().cpu().numpy()
        flat = unblock(blocked, E, e, fine_odd, coarse, mg)
        flat = np.ascontiguousarray(
            flat.reshape(E, e * int(np.prod(fine_odd))))
        schur = np.empty_like(flat)
        dslash_seconds = 0.0
        for column in range(E):
            in_t = torch.from_numpy(flat[column]).to(
                device=device, dtype=torch_dtype).contiguous()
            out_t = torch.empty_like(in_t)
            stage = time.perf_counter()
            qcu.applyCloverBistabCgDslashQcu(
                out_t, in_t, gauge_device, clover_even, clover_odd, even_inv,
                odd_inv, set_ptrs, params)
            torch.cuda.synchronize(device)
            dslash_seconds += time.perf_counter() - stage
            schur[column] = out_t.detach().cpu().numpy()
    finally:
        qcu.applyEndQcu(set_ptrs, params)

    g5 = np.ones(e, dtype=np.float64)
    g5[6:] = -1.0
    V = flat.reshape(E, e, -1)
    S = schur.reshape(E, e, -1)
    H = np.einsum("icn,jcn->ij", V.conj(), g5[:, None] * S)
    asym = float(np.abs(H - H.conj().T).max())
    ritz = np.linalg.eigvalsh(H)
    norms = np.linalg.norm(V, axis=(1, 2))
    residuals = np.linalg.norm(S, axis=(1, 2)) / np.maximum(norms, 1.0e-300)
    _, vectors = np.linalg.eigh(H)
    lowest = vectors[:, 0]
    report = {
        "lattice": list(lat),
        "mass": args.mass,
        "csw": args.csw,
        "dof": [12, E],
        "mg_grid": mg,
        "nv_iters": args.nv_iters,
        "nv_tol": args.nv_tol,
        "inner_atol": args.inner_atol,
        "boundary_phase": list(phase),
        "null_seconds": null_seconds,
        "dslash_seconds": dslash_seconds,
        "ritz_values": [float(v) for v in ritz],
        "ritz_min": float(ritz[0]),
        "ritz_max": float(ritz[-1]),
        "ritz_gap_ratio": float(abs(ritz[0]) / abs(ritz[-1]))
        if ritz[-1] != 0 else None,
        "hermiticity_error": asym,
        "column_residuals": [float(v) for v in residuals],
        "lowest_ritz_overlap": [
            float(abs(np.vdot(lowest, vectors[:, k])))
            for k in range(min(4, E))],
    }
    print(json.dumps(report, indent=1))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
