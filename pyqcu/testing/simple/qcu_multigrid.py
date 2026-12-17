#!/usr/bin/env python3
"""Minimal QCU Clover multigrid example with explicit legacy MG parameters."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from statistics import median

import numpy as np

try:
    from ._common import (DATA_DIR, DEFAULT_CSW, DEFAULT_MASS,
                          acceptance_relaxed, convergence_status,
                          cuda_memory_snapshot,
                          estimated_clover_gflops, csw_matches, lime_metadata,
                          read_h5_metadata, resolve_csw, resolve_path, write_h5,
                          write_json)
    from .qcu_bistabcg import (prepare_case, qcu_available,
                               qcu_unavailable_reason, true_residual)
except ImportError:
    from _common import (DATA_DIR, DEFAULT_CSW, DEFAULT_MASS,
                         acceptance_relaxed, convergence_status,
                         cuda_memory_snapshot,
                         estimated_clover_gflops, csw_matches, lime_metadata,
                         read_h5_metadata, resolve_csw, resolve_path, write_h5,
                         write_json)
    from qcu_bistabcg import (prepare_case, qcu_available,
                              qcu_unavailable_reason, true_residual)

if str(Path(__file__).resolve().parents[3]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def configure_mg(params, argv, define, lat, levels, dof_list, mg_grid,
                 atol, restart, coarse_max_iter, coarse_tol_factor):
    params[define._MG_NUM_LEVEL_] = int(levels)
    if levels >= 2:
        params[define._MG_LEVEL1_E_] = int(dof_list[1])
        params[define._MG_LEVEL1_X_] = int(lat[0] // mg_grid[0])
        params[define._MG_LEVEL1_Y_] = int(lat[1] // mg_grid[1])
        params[define._MG_LEVEL1_Z_] = int(lat[2] // mg_grid[2])
        params[define._MG_LEVEL1_T_] = int(lat[3] // (2 * mg_grid[3]))
        params[define._MG_LEVEL1_MAX_ITER_] = int(coarse_max_iter)
        params[define._MG_LEVEL1_DATA_TYPE_] = int(params[define._DATA_TYPE_])
        params[define._MG_LEVEL1_NUM_RESTART_] = int(restart)
        argv[define._MG_LEVEL1_ATOL_] = float(atol * coarse_tol_factor)
    if levels >= 3:
        params[define._MG_LEVEL2_E_] = int(dof_list[2])
        # Sequential divisions, matching the deep builder's
        # ``cur_fine = fine_odd // mg`` then ``cur_coarse = cur_fine // mg``.
        # The old closed forms (lat[0] // mg[0]**2, lat[3] // (4*mg[3])) only
        # agree with the builder when mg == 2 and the extents divide exactly.
        params[define._MG_LEVEL2_X_] = int(
            (lat[0] // mg_grid[0]) // mg_grid[0])
        params[define._MG_LEVEL2_Y_] = int(
            (lat[1] // mg_grid[1]) // mg_grid[1])
        params[define._MG_LEVEL2_Z_] = int(
            (lat[2] // mg_grid[2]) // mg_grid[2])
        params[define._MG_LEVEL2_T_] = int(
            ((lat[3] // 2) // mg_grid[3]) // mg_grid[3])
        params[define._MG_LEVEL2_MAX_ITER_] = int(coarse_max_iter)
        params[define._MG_LEVEL2_DATA_TYPE_] = int(params[define._DATA_TYPE_])
        params[define._MG_LEVEL2_NUM_RESTART_] = int(max(2, restart // 2))
        argv[define._MG_LEVEL2_ATOL_] = float(atol * coarse_tol_factor * 3.0)


def _build_native_schur_levels(runtime, define, fields, args, levels, cdt):
    """Build level-1 coarse assets with the CUDA-native builders.

    Same-backend setup is a hard requirement: a CUDA solve must consume
    CUDA-built coarse assets, not the Torch builder's output.  Only transition
    1 is supported natively -- the C++ builders require the parent operator to
    be a gauge + Clover pair whose fine extents equal the LatticeSet geometry,
    which holds for the fine Wilson-Clover odd-Schur operator and never for a
    33-tensor parent level.

    Returns (lonvs, hop_nn, hop_diag, sitting) as one-element lists so the
    caller's ``set_ptrs[30 + 4*level + slot]`` wiring is unchanged.
    """
    import torch
    from pyqcu.cuda import qcu

    # This function builds transition 1 only.  The dispatcher
    # (_build_native_schur_levels_dispatch) routes deeper hierarchies here for
    # transition 1 and then to the transition->=2 builder.
    if levels != 2:
        raise ValueError(
            "_build_native_schur_levels builds exactly one transition; "
            f"got levels={levels}")

    g, src, out, ce, co, cei, coi = fields
    lat = tuple(int(v) for v in args.lat)
    fine_odd = (lat[0], lat[1], lat[2], lat[3] // 2)
    mg = [int(v) for v in args.mg_grid]
    coarse = tuple(fine_odd[a] // mg[a] for a in range(4))
    E, e = int(args.dof[1]), 12

    # applyMultigridBuildNullVectorsQcu does NOT validate shapes (unlike
    # applyMultigridBuildStencilLocalQcu, which checks expected_sit /
    # expected_null); it forwards raw pointers to C++.  Check here, because a
    # wrong shape silently reads/writes out of bounds instead of raising.
    for axis in range(4):
        if fine_odd[axis] % mg[axis] or fine_odd[axis] // mg[axis] != coarse[axis]:
            raise ValueError(
                f"mg_grid {mg} does not divide the odd lattice {fine_odd}")
    null_shape = (E, e, coarse[0], mg[0], coarse[1], mg[1],
                  coarse[2], mg[2], coarse[3], mg[3])
    null_vectors = torch.zeros(null_shape, dtype=cdt, device=runtime.device)
    sitting = torch.zeros((E, E, *coarse), dtype=cdt, device=runtime.device)
    hop_nn = torch.zeros((2, 4, E, E, *coarse), dtype=cdt, device=runtime.device)
    hop_diag = torch.zeros((2, 2, 6, E, E, *coarse), dtype=cdt,
                           device=runtime.device)

    # The builders read set_ptrs[params[_SET_INDEX_]] and dereference it as a
    # live LatticeSet whose geometry must match Xf/Yf/Zf/Tf
    # (cpp/cuda/qcu/src/multigrid.cu:2447-2471 returns 1 otherwise).  Calling
    # them outside a QCU transaction therefore fails with status 1, not with a
    # Python error.  ``session()`` keeps one slot open across several calls,
    # which is exactly the contract this two-step build needs.
    old_plan = int(runtime.params[define._SET_PLAN_])
    old_parity = int(runtime.params[define._PARITY_])
    try:
        runtime.params[define._PARITY_] = 1
        runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
        with runtime.session():
            qcu.applyMultigridBuildNullVectorsQcu(
                null_vectors, g, ce, co, cei, coi,
                runtime.set_ptrs, runtime.params,
                E, e, *fine_odd, *coarse,
                max(1, int(args.nv_iters)), 42, float(args.nv_tol))
            qcu.applyMultigridBuildStencilLocalQcu(
                sitting, hop_nn, hop_diag, null_vectors,
                g, ce, co, cei, coi, runtime.set_ptrs, runtime.params,
                E, e, *fine_odd, *coarse)
    finally:
        runtime.params[define._SET_PLAN_] = old_plan
        runtime.params[define._PARITY_] = old_parity

    return [null_vectors], [hop_nn], [hop_diag], [sitting]


def _build_torch_schur_levels(fine, schur, args, levels, cdt, device,
                              cache_dir=None, mass=None, csw=None):
    """Build the coarse hierarchy from the **phase-aware** torch operator.

    This is an independent cross-check for the native C++ builder, not the
    production path: every probe and every inverse-iteration matvec runs
    through ``fine`` (a ``dslash.operator`` constructed with
    ``boundary_phase``), so the 33-tensor stencil carries the boundary sign.
    The native builder now supports the same phase by widening each phased
    axis to the full local extent and dispatching the window dslash to
    ``wilson_dslash<T, false, true>``; keeping this builder gives a
    second, structurally different construction to compare against.

    ``cache_tag`` includes the phase and the stout parameters: the shared
    ``_coarse_cache_paths`` key only covers lattice/mass/csw/seed/nv, so
    without the tag a periodic cache could be reused for an antiperiodic run.
    """
    from pyqcu.cuda._multi_gpu import build_schur_levels

    tag = ("builder=torch"
           f":bp={''.join('p' if int(v) > 0 else 'a' for v in args.boundary_phase)}"
           f":dtype={args.dtype}"
           f":stout={int(args.stout_steps)}"
           f":rho={float(args.stout_rho):g}"
           f":ignore={int(args.stout_dir_ignore)}"
           f":gauge={args.gauge}"
           f":mass={mass}"
           f":csw={csw}")
    lonvs, hnn_l, hdg_l, sit_l = build_schur_levels(
        fine, schur, levels, [int(v) for v in args.dof], list(args.mg_grid),
        [int(v) for v in args.lat], int(args.dof[1]), cdt, device,
        nv_iters=args.nv_iters, use_cache=not args.no_cache,
        nv_tol=args.nv_tol, batch_build=True, nthreads=1,
        mass=mass, csw=csw, verbose=False,
        cache_dir=cache_dir, cache_tag=tag)
    return lonvs, hnn_l, hdg_l, sit_l


def _build_native_schur_levels_deep(runtime, define, fields, args, levels, cdt):
    """Build every transition of a 3+-level hierarchy without leaving CUDA.

    Transition 1 uses the C++ gauge+Clover builders.  Transitions >= 2 cannot:
    ``launch_multigrid_build_null_vectors`` and
    ``launch_multigrid_build_stencil_local`` take a gauge + Clover pair and
    require the parent's fine extents to equal the LatticeSet geometry, while a
    level >= 2 parent is a 33-tensor Galerkin stencil.

    So for each deeper level this function:
      1. generates the null vectors against ``CudaCoarseSchurOp`` (the native
         ``multigrid_coarse_dslash_wide`` kernel) -- NOT a torch matvec,
      2. builds the 33-tensor stencil with the native builder through the
         existing local-patch path in ``build_schur_levels``.

    Point 1 is what makes this same-backend: the inverse iteration the solver's
    coarse space depends on runs in libqcu.so with the solver's own operator.
    """
    import torch
    from pyqcu.cuda._schur_op import CudaCoarseSchurOp
    from pyqcu.cuda._multi_gpu import build_schur_levels

    g, src, out, ce, co, cei, coi = fields
    lat = tuple(int(v) for v in args.lat)
    mg = [int(v) for v in args.mg_grid]
    dof = [int(v) for v in args.dof]

    # Level 1 via the C++ builders (gauge + Clover parent).
    lonvs, hnn_l, hdg_l, sit_l = _build_native_schur_levels(
        runtime, define, fields, args, 2, cdt)


    fine_odd = (lat[0], lat[1], lat[2], lat[3] // 2)
    # The first transition of this loop is 1 -> 2, so the parent geometry is
    # the level-1 COARSE lattice (fine_odd // mg), not the level-0 odd lattice.
    # Starting at fine_odd built the level-2 assets with the level-1 geometry
    # and a parent CudaCoarseSchurOp whose stencil geometry did not match its
    # declared extents -- the historical three-level crash.
    cur_fine = [fine_odd[a] // mg[a] for a in range(4)]
    for lev in range(2, levels):
        cur_coarse = [cur_fine[a] // mg[a] for a in range(4)]
        if os.environ.get("PYQCU_MG_DEBUG"):
            print(
                "PYQCU::DEEP_BUILD:\n lev=%d cur_fine=%s cur_coarse=%s "
                "hnn=%s hdg=%s sit=%s dof_prev=%d dof=%d"
                % (lev, cur_fine, cur_coarse, tuple(hnn_l[-1].shape),
                   tuple(hdg_l[-1].shape), tuple(sit_l[-1].shape),
                   int(dof[lev - 1]), int(dof[lev])), flush=True)
        # Parent operator of transition lev is the stencil built for lev-1.
        # The native wide-stencil kernel supplies the matvec used by the
        # inverse iteration, so the null vectors come from the same operator
        # the solver will use -- not from a torch reconstruction.
        # Signature is CudaCoarseSchurOp(av, E, geo, stencil, device, params)
        # with stencil ordered (sitting, hop_nn, hop_diag) -- the constructor
        # unpacks it in that order and hands it to the C ABI as
        # (sitting, hop_nn, hop_diag).  geo is the operator's OUTPUT geometry
        # (the level being built), E its dof.
        # CudaCoarseSchurOp calls applyInitQcu in its constructor and reads the
        # plan out of params, so the solver plan must already be selected --
        # exactly as pyqcu/cuda/_multi_gpu.py does before it builds coarse ops.
        old_plan = int(runtime.params[define._SET_PLAN_])
        runtime.params[define._SET_PLAN_] = define._SET_PLAN1_
        parent_op = CudaCoarseSchurOp(
            runtime.argv, dof[lev - 1], [int(v) for v in cur_fine],
            (sit_l[-1], hnn_l[-1], hdg_l[-1]), runtime.device,
            runtime.params)
        try:
            # ``matvec_ops=[parent_op]`` drives BOTH the null-vector inverse
            # iteration (give_null_vecs_mt) and the 33-tensor probe
            # (build_stencil_mt) through the C++ wide-stencil kernel.  Do not
            # pass parent_op.matvec instead of the object: the helper checks
            # ``coarse_ops is not None`` and then calls it as an operator.
            nv, hnn, hdg, sit = build_schur_levels(
                None, None, 2, [dof[lev - 1], dof[lev]], mg,
                [cur_fine[0], cur_fine[1], cur_fine[2], cur_fine[3] * 2],
                dof[lev], cdt, runtime.device,
                nv_iters=args.nv_iters, use_cache=not args.no_cache,
                nv_tol=args.nv_tol, matvec_ops=[parent_op], nthreads=1,
                av=runtime.argv, params_template=runtime.params,
                batch_build=False, E_parent=int(dof[lev - 1]),
                cache_tag=f"parentE{int(dof[lev - 1])}",
                mass=args.mass, csw=args.csw, verbose=False)
        finally:
            parent_op.release()
            runtime.params[define._SET_PLAN_] = old_plan
        lonvs.extend(nv)
        hnn_l.extend(hnn)
        hdg_l.extend(hdg)
        sit_l.extend(sit)
        cur_fine = cur_coarse

    return lonvs, hnn_l, hdg_l, sit_l


def parse_native_mg_log(
        text: str) -> tuple[list[float], list[dict[str, float]], list[float],
                            int | None, dict[str, float]]:
    history: list[float] = []
    outer_iterations: list[dict[str, float]] = []
    vcycles: list[float] = []
    iterations = None
    profile: dict[str, float] = {}
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    for line in text.splitlines():
        match = re.search(r"CONVERGENCE_HISTORY:\s*\[([^\]]*)\]", line)
        if match:
            history = [float(value) for value in match.group(1).split(",") if value.strip()]
        match = re.search(r"\bB-\d+-[^:]+-Iteration\s+(\d+):\s*Residual\s*=\s*" + number, line)
        if match:
            outer_iterations.append({"iteration": int(match.group(1)),
                                     "residual_norm": float(match.group(2))})
        match = re.search(r"Residual\(norm2\):\(([^,]+),", line)
        if match:
            vcycles.append(float(match.group(1)))
        match = re.search(r"Total iterations:\s*(\d+)", line)
        if match:
            iterations = int(match.group(1))
        match = re.search(r"PROF_SECTIONS:\s*(.*)", line)
        if match:
            for token in match.group(1).split():
                if "=" in token:
                    key, value = token.split("=", 1)
                    try:
                        profile[key] = float(value.rstrip("ms"))
                    except ValueError:
                        continue
    return history, outer_iterations, vcycles, iterations, profile


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16),
                        help="LOCAL lattice extents when --grid splits the "
                             "work; the global volume is lat*grid")
    parser.add_argument(
        "--grid", nargs=4, type=int, default=None,
        help="MPI process grid.  With more than one rank each rank owns "
             "lat/grid sites, which is the way to fit a large volume: the "
             "single-rank stencil footprint is 8 x [12,12,...] and does not "
             "shrink with the coarse-space size")
    parser.add_argument("--mass", type=float, default=None,
                        help="QCU mass; defaults to LIME Mass or 0.05")
    parser.add_argument("--csw", type=float, default=None,
                        help="Clover coefficient; defaults to LIME metadata or "
                             f"{DEFAULT_CSW:g}")
    parser.add_argument(
        "--atol", type=float, default=None,
        help="solver target (default mg_best: 5e-7 c64 / 5e-9 c128)")
    parser.add_argument(
        "--max-iter", type=int, default=5000,
        help="outer iteration cap (mg_best aligned protocol: 5000; the old "
             "1000 cap was too low for stiff sources)")
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument(
        "--dof", nargs="+", type=int, default=(12, 20, 24, 24),
        help="per-level block degrees of freedom (default mg_best E20 for "
             "level 1; levels 3/4 use 24)")
    parser.add_argument(
        "--mg-grid", nargs=4, type=int, default=(4, 4, 4, 4),
        help="coarsening block (default mg_best 4 4 4 4)")
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument(
        "--coarse-max-iter", type=int, default=8,
        help="cap on the coarse BiCGStab iterations per V-cycle (default "
             "mg_best 8).  Measured on 16^3x32 c64 t=-1 (production LIME): "
             "the old 200/tol 1e-2 cost 52.4 ms per coarse solve (88%% of the "
             "V-cycle); cap 5 cut it to 12.1 ms and the full solve "
             "3.104->1.226 s (-60%%) with the same true residual.  The coarse "
             "solve is a preconditioner correction, not a standalone solve.")
    parser.add_argument(
        "--coarse-tol-factor", type=float, default=1.0e9,
        help="coarse relative tolerance = atol * factor (default mg_best "
             "1e9).  Loosening it to 1e-1 (factor 1e5) also saves about half "
             "the wall time; tightening it (1e-4 / 1e-6) doubled / exploded "
             "the wall time.")
    parser.add_argument(
        "--dtype", choices=("c64", "c128"), default="c64",
        help="field precision.  The multigrid verdict depends on it: with c64 "
             "the coarse level sits at the fp32 floor (~1e-7) and a 1e-9 target "
             "stalls there, so c128 is the configuration to judge MG on")
    parser.add_argument("--stout-steps", type=int, default=0,
                        help="stout smearing steps applied to the gauge before "
                             "the clover term (0 = none)")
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
    parser.add_argument(
        "--deflate", action="store_true",
        help="apply ONE deflating V-cycle as the initial guess and then run "
             "plain Krylov (no periodic corrections, so the search space is "
             "reset only once instead of every num_restart iterations)")
    parser.add_argument(
        "--outer", choices=("bicgstab", "cg", "fgmres", "ca-gcr"),
        default="fgmres",
        help="outer Krylov solver.  Together with --levels this is the single "
             "biggest factor in whether MG reduces the iteration count.  "
             "2026-12-07 L24x64 production gauge (c64, MR post-smoothing, "
             "atol 1e-6): FGMRES converges in 2 iterations / 0.20 s while "
             "ca-gcr needs 12 directions / 1.40 s, and FGMRES is 1.29x faster "
             "than QUDA MG (0.257 s).  The older 8^3x16 c128 + stout ablation "
             "at 1e-9 (with the historical CG pre-smoother) had ca-gcr "
             "ahead: fine-only 107 / 326 / 82 for bicgstab / fgmres / ca-gcr "
             "versus 83 / 36 / 19 with MG.  The ordering depends on the "
             "smoother; with MR post-smoothing FGMRES wins.\n"
             "  fgmres (DEFAULT): right-preconditioned FGMRES(10).  With MR\n"
             "      post-smoothing it is both the fewest-iteration and the\n"
             "      fastest arm: 2 iterations / 0.20 s on L24x64, vs QUDA MG\n"
             "      0.257 s.\n"
             "  ca-gcr: **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。\n"
             "      Communication-avoiding block GCR (4 directions per\n"
             "      block + 4x4 Gram); kept for ablation and legacy.  Its\n"
             "      block_dim=4 makes one outer iteration cost 8 fine dslash\n"
             "      applications plus 4 V-cycles, so it needs 12 directions\n"
             "      (1.40 s) where FGMRES needs 2.\n"
             "  bicgstab: **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。\n"
             "      1.3x only -- do NOT use it to judge whether MG\n"
             "      helps, its short recurrence resets after every\n"
             "      correction.\n"
             "  cg: **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，\n"
             "      后续不再更新。Rejected at argument parsing: the Schur complement is\n"
             "      gamma5-Hermitian but INDEFINITE (eig(g5 S) in\n"
             "      [-1.2437, +1.2441]), so CG diverges regardless of the\n"
             "      preconditioner.")
    parser.add_argument(
        "--smoother", choices=("default", "mr", "chebyshev"), default="mr",
        help="inner V-cycle smoother bit (default mr, mg_best)")
    parser.add_argument(
        "--mu-pre", type=int, default=0,
        help="V-cycle pre-smoothing steps (default 0, mg_best; encoded as "
             "the native -1 sentinel)")
    parser.add_argument(
        "--mu-post", type=int, default=20,
        help="MR post-smoothing steps per V-cycle (default 20, mg_best)")
    parser.add_argument(
        "--nv-iters", type=int, default=3,
        help="null-vector inverse iterations (default mg_best 3)")
    parser.add_argument(
        "--nv-tol", type=float, default=1e-2,
        help="relative tolerance of each null-vector inverse iteration. "
             "Looser values under-resolve the low modes and the coarse "
             "correction then points the wrong way; this is the first knob to "
             "try when corrections get rejected")
    parser.add_argument(
        "--coarse-builder", choices=("native", "torch"), default="native",
        help="coarse-space builder. 'native' is the C++ builder (same backend "
             "as the solve; supports the four-direction boundary phase by "
             "widening phased axes to the full local extent so the global "
             "boundary coincides with the window wrap). 'torch' is the "
             "phase-aware python builder, kept for cross-checks only; it is "
             "much slower at production volumes.")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--cache-dir", default=None,
        help="coarse-asset cache directory for the phase-aware torch "
             "builder (used only with --coarse-builder torch)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="untimed solves before sampling")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timed solves; report the median")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gauge", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default="performance_qcu_multigrid.json")
    args = parser.parse_args(argv)
    if args.atol is None:
        args.atol = 5.0e-7 if args.dtype == "c64" else 5.0e-9
    from pyqcu._multigrid_warnings import warn_deprecated_outer_solver
    warn_deprecated_outer_solver(args.outer, backend="cuda",
                                 context="simple/qcu_multigrid")
    # This is a single-process driver: its "independent" true residual is a
    # local torch norm (no MPI Allreduce) and all ranks write the same report
    # and output paths.  Multi-rank runs must go through mpi.worker, which has
    # the distributed residual and rank-aware outputs.
    try:
        from mpi4py import MPI as _MPI

        if _MPI.Is_initialized() and _MPI.COMM_WORLD.Get_size() > 1:
            parser.error(
                "qcu_multigrid.py is a single-process driver (local true "
                "residual, fixed output paths); use "
                "python -m pyqcu.testing.simple.mpi.worker for MPI runs")
    except ImportError:
        pass
    from pyqcu import tools as _phase_tools
    args.boundary_phase = _phase_tools.normalize_boundary_phase(
        args.boundary_phase if args.boundary_phase is not None
        else (None if args.t_boundary is None
              else (1, 1, 1, int(args.t_boundary))))
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats >= 1")

    # Reject --outer cg up front instead of burning a full setup.  The native
    # kernel already refuses it (run_cg_mg logs and skips), but by then the
    # Gauge/Clover/hierarchy build has been paid for and the result is just a
    # FAIL.  Reason: the Clover Schur complement is gamma5-Hermitian but
    # INDEFINITE -- measured eig(g5 S) in [-1.243731, +1.244085] on 2x2x2x4 --
    # so CG's <p,Ap> changes sign and the recurrence diverges.
    if args.outer == "cg":
        parser.error(
            "--outer cg is not supported: the Clover Schur complement is "
            "gamma5-Hermitian but indefinite, so CG diverges (measured "
            "eig(g5 S) in [-1.2437, +1.2441]).  Use 'fgmres' or 'ca-gcr': on "
            "8^3x16 c128 + stout + t-antiperiodic at 1e-9 they reach 36 and 19 "
            "iterations with MG, against 326 and 82 without.")

    if not qcu_available():
        _why = qcu_unavailable_reason()
        print(json.dumps({"status": "SKIP",
                          "reason": "QCU extension/CUDA unavailable"
                                    + (f": {_why}" if _why else "")}))
        return 0
    levels = int(args.levels)
    if levels < 1 or len(args.dof) < levels:
        parser.error("--dof must contain one value per requested level")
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

    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    os.environ["QCU_LOG_DIR"] = str(log_dir)
    log_path = log_dir / "clover_multigrid.log"
    log_offset = log_path.stat().st_size if log_path.exists() else 0

    from mpi4py import MPI
    _comm = MPI.COMM_WORLD
    _rank, _size = _comm.Get_rank(), _comm.Get_size()
    _grid = tuple(args.grid) if args.grid is not None else None
    if _grid is not None and _grid[0] * _grid[1] * _grid[2] * _grid[3] != _size:
        parser.error(f"--grid {_grid} does not match MPI size {_size}")
    import torch as _torch
    cdt = _torch.complex64 if args.dtype == "c64" else _torch.complex128
    runtime, fields, operator, tools, kappa_value = prepare_case(
        tuple(args.lat), mass, csw, args.atol, args.max_iter, args.device,
        args.gauge, args.source, grid=_grid, dtype=cdt,
        stout_steps=args.stout_steps, stout_rho=args.stout_rho,
        stout_dir_ignore=args.stout_dir_ignore,
        boundary_phase=(tuple(args.boundary_phase)
                        if tuple(args.boundary_phase) != (1, 1, 1, 1)
                        else None))
    import torch
    from pyqcu.torch import dslash
    from pyqcu.cuda import define
    from pyqcu.cuda._multi_gpu import build_schur_levels

    g, src, out, ce, co, cei, coi = fields
    if args.gauge is None:
        cache_tag = "generated"
    else:
        gauge_cache_path = resolve_path(
            args.gauge, resolve_path(None, args.gauge))
        stat = gauge_cache_path.stat()
        cache_tag = (
            f"{gauge_cache_path}:{stat.st_size}:{stat.st_mtime_ns}")
    if args.deflate:
        runtime.params[define._MG_USE_DEFLATE_] = 1
    outer_word = {
        # Explicit deprecated bit: a zero word now means FGMRES in C++.
        "bicgstab": define._MG_MODE_BICGSTAB_,
        "cg": define._MG_MODE_CG_,
        "fgmres": define._MG_MODE_FGMRES_,
        "ca-gcr": define._MG_MODE_CA_GCR_,
    }[args.outer]
    if args.smoother == "mr":
        outer_word |= define._MG_MODE_MR_SMOOTHER_
    elif args.smoother == "chebyshev":
        outer_word |= define._MG_MODE_CHEBYSHEV_
    outer_word |= define.encode_mu_post(args.mu_post)
    runtime.params[define._MG_USE_OUTER_MODE_] = outer_word
    # Native sentinel: <0 means zero pre-smoothing, 0 means "unset, default 4".
    runtime.params[define._MG_MU_PRE_] = (
        int(args.mu_pre) if int(args.mu_pre) > 0 else -1)
    configure_mg(runtime.params, runtime.argv, define, tuple(args.lat), levels,
                 list(args.dof), list(args.mg_grid), args.atol,
                 args.restart, args.coarse_max_iter, args.coarse_tol_factor)
    coarse_builder = "none"
    if levels >= 2:
        u_full = tools.poooxyzt2oooxyzt(g)
        rdt = torch.float32 if cdt is torch.complex64 else torch.float64
        clover_full = dslash.make_clover(
            u_full, kappa=torch.tensor([kappa_value], dtype=rdt,
                                      device=u_full.device),
            u_0=torch.ones(1, dtype=rdt, device=u_full.device),
            csw=csw)
        # ``parity_only`` is required, not an optimisation: the cached Legacy
        # hierarchy consumes only the compact Schur blocks, and without it the
        # operator keeps eight full-lattice [12,12,Lx,Ly,Lz,Lt] stencils alive.
        # At 24^3x64 c128 that is 8 x 2.04 GiB ~ 16.3 GiB, which fills a 16 GiB
        # DCU before the multigrid setup even starts (job 74867202, OOM at
        # give_hopping_plus).  The release path in hopping.__init__ already
        # exists for this case; it was simply not requested here.
        # The coarse space MUST be built from the same operator the native
        # solve uses.  Without boundary_phase the hierarchy is periodic while
        # the solver is antiperiodic, and the coarse correction points at the
        # wrong operator entirely (measured: t_boundary=-1 gave n_vcycles=1 and
        # rc=1 while fine-only converged normally).
        _phase = (tuple(args.boundary_phase)
                  if tuple(args.boundary_phase) != (1, 1, 1, 1) else None)
        fine = dslash.operator(U=u_full, clover_term=clover_full,
                              kappa=torch.tensor([kappa_value], dtype=rdt,
                                                 device=u_full.device),
                              u_0=torch.ones(1, dtype=rdt,
                                             device=u_full.device),
                              support_parity=True, parity_only=True,
                              boundary_phase=_phase,
                              verbose=False)
        schur = getattr(fine, "matvec_parity", fine.matvec)
        # ------------------------------------------------------------------
        # SAME-BACKEND SETUP IS A HARD REQUIREMENT.
        #
        # A CUDA solve must consume CUDA-built coarse assets.  The native
        # builders below (applyMultigridBuildNullVectorsQcu +
        # applyMultigridBuildStencilLocalQcu) run the inverse iteration and the
        # 33-tensor Galerkin probe entirely inside libqcu.so, with the batched
        # window kernels and the MPI halo path that match the solver.
        #
        # For **periodic** configs do NOT fall back to
        # pyqcu.torch.tools.build_schur_levels: its stencil builder probes
        # every coarse site with a full-fine-volume buffer
        # (pyqcu/torch/tools/_multigrid.py:943, `for c_idx in range(Nc)`), so
        # an L24x64 two-level setup performs Nc = 12*12*12*16 = 27648 fine
        # matvecs with ~97% of the work spent on zero padding.  That path is
        # what made setup look like a 900 s impossibility; it is a
        # wrong-backend defect, not a resource limit.
        #
        # A non-trivial boundary phase is handled by the *native* builder:
        # for every phased direction it widens the window to the full local
        # extent, so the global boundary coincides with the window wrap and
        # the HopPhase=true window kernel applies the sign there (see
        # launch_multigrid_build_stencil_local in multigrid.cu).  The torch
        # builder remains available via --coarse-builder torch for an
        # independent cross-check of the same hierarchical operator.
        # ------------------------------------------------------------------
        if args.coarse_builder == "torch":
            # Explicit cross-check path only.  The torch builder is much
            # slower at this scale (16^3x32 needed >15 min for one hierarchy
            # and hit the 900 s budget), so it is not the default even though
            # it is phase-aware.
            coarse_builder = "torch"
            lonvs, hop_nn, hop_diag, sitting = _build_torch_schur_levels(
                fine, schur, args, levels, cdt, args.device,
                cache_dir=args.cache_dir, mass=mass, csw=csw)
        elif levels == 2:
            coarse_builder = "native"
            lonvs, hop_nn, hop_diag, sitting = _build_native_schur_levels(
                runtime, define, fields, args, levels, cdt)
        else:
            # Transition 1 uses the C++ gauge+Clover builders; every deeper
            # transition is built against the parent 33-tensor stencil with the
            # native wide-stencil kernel (see the docstring there).
            coarse_builder = "native-deep"
            lonvs, hop_nn, hop_diag, sitting = _build_native_schur_levels_deep(
                runtime, define, fields, args, levels, cdt)
        for level in range(len(lonvs)):
            for slot, tensor in enumerate((lonvs[level], hop_nn[level],
                                           hop_diag[level], sitting[level])):
                runtime.set_ptrs[30 + 4 * level + slot] = tensor.contiguous().data_ptr()

    runtime.configure(plan=define._SET_PLAN1_)
    runtime.params[define._VERBOSE_] = 1
    memory = None
    samples = []
    for repeat in range(args.warmup + args.repeats):
        with runtime.operation("applyCloverMultigridQcu") as operation:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            operation(out, src, g, ce, co, cei, coi)
            end.record()
            torch.cuda.synchronize(runtime.device)
            wall = start.elapsed_time(end) / 1000.0
        if repeat >= args.warmup:
            samples.append(wall)
        memory = cuda_memory_snapshot(runtime.device)
    wall_seconds = median(samples)
    # The reference operator must carry the same boundary phase as the native
    # solve; otherwise the recomputed residual is measured against a periodic
    # operator and an antiperiodic solve looks broken (measured: 0.141).
    residual = true_residual(
        fields, operator, tools, kappa_value, csw,
        boundary_phase=(tuple(args.boundary_phase)
                        if tuple(args.boundary_phase) != (1, 1, 1, 1)
                        else None))
    converged, status, residual_acceptance = convergence_status(
        residual, args.atol, comparison_valid=comparison_valid,
        dtype=np.complex64 if args.dtype == "c64" else np.complex128)
    if log_path.exists():
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            handle.seek(log_offset)
            log_text = handle.read()
    else:
        log_text = ""
    residual_history, outer_iteration_history, vcycle_history, native_iterations, profile = \
        parse_native_mg_log(log_text)
    iterations = native_iterations if native_iterations is not None else len(residual_history)
    if args.output:
        output = resolve_path(args.output, resolve_path(None, args.output))
        write_h5(output, tools.poooxyzt2oooxyzt(out).detach().cpu().numpy(),
                 metadata={"solver": "applyCloverMultigridQcu", "mass": mass,
                           "csw": csw,
                           "atol": args.atol, "levels": levels,
                           "dof": list(args.dof[:levels]),
                           "mg_grid": list(args.mg_grid)})
    report = {
        "backend": "qcu", "solver": "applyCloverMultigridQcu",
        "lattice": list(args.lat), "mass": mass, "mass_source": mass_source,
        "kappa": kappa_value, "csw": csw, "gauge_csw": gauge_csw,
        "reference_mass": reference_mass, "comparison_valid": comparison_valid,
        "warnings": warnings,
        "levels": levels, "dof": list(args.dof[:levels]),
        "mg_grid": list(args.mg_grid), "coarse_builder": coarse_builder,
        "outer": args.outer, "smoother": args.smoother,
        "mu_pre": int(args.mu_pre), "mu_post": int(args.mu_post),
        "restart": int(args.restart),
        "coarse_max_iter": int(args.coarse_max_iter),
        "coarse_tol_factor": float(args.coarse_tol_factor),
        "nv_iters": int(args.nv_iters), "max_iter": int(args.max_iter),
        "iterations": iterations,
        "wall_seconds": wall_seconds,
        "wall_samples": samples, "warmup": args.warmup,
        "seconds_per_iteration": wall_seconds / iterations if iterations > 0 else None,
        "final_true_residual": residual,
        "residual_history": residual_history,
        "outer_iteration_residual_history": outer_iteration_history,
        "vcycle_residual_history": vcycle_history,
        "profile_ms": profile,
        "residual_history_source": str(log_path),
        "gflops": estimated_clover_gflops(tuple(args.lat), iterations, wall_seconds),
        "gflops_estimate_note": "lower bound; coarse-grid applications are excluded",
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
