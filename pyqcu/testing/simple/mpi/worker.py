#!/usr/bin/env python3
"""MPI worker for the simple QCU Clover-MG examples.

KUPL is delegated to the established ``simple/kupl_multigrid.py`` path, which
already implements distributed halos and an independent distributed residual.
The CUDA path below follows the production topology: one Python process, one
MPI rank, one GPU/DCU/GPGPU. Multi-device solves use MPI domain decomposition;
the test-only ``MultiGpuMultigrid`` thread-per-GPU driver is intentionally not
used here. The same 33-tensor coarse cache layout is retained, with a NumPy
true-residual check independent of libqcu.

Two production extensions share the same setup:

* ``--num-src N`` (HDF5 source ``data`` shaped ``[N,4,3,x,y,z,t]``) solves N
  right-hand sides on one gauge/Clover/hierarchy context.  The Torch and KUPL
  paths report per-RHS true residuals, iterations and wall time and write
  ``out.srcK.h5``; the CUDA path is fail-closed for now.
* ``--mixed-coarse`` (KUPL only) builds a c128-fine/c64-coarse Legacy
  hierarchy in the same process (``--levels 2``).  Multi-rank runs need a
  global ``--coarse-cache`` or a rank-local ``--write-coarse-cache`` export;
  the driver's ``--mixed-coarse`` path has been verified on 2 and 4 ranks.
  The float coarse solve is recorded by the ``mixed c64 coarse converged=``
  diagnostic under ``--verbose``.
"""

from __future__ import annotations

import time as _time
_PROCESS_T0 = _time.perf_counter()

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from statistics import median
from typing import Sequence

import numpy as np
from mpi4py import MPI

from pyqcu.testing.simple._common import (
    acceptance_relaxed,
    convergence_status,
    json_safe,
    write_h5,
    write_json,
)
from pyqcu.testing.simple.mpi._common import (
    canonical_fermion,
    canonical_gauge,
    load_coarse_assets,
    local_geometry,
    read_gauge,
    read_source,
    slice_last4,
    validate_lattice,
)
from pyqcu.testing.simple.mpi.mpi_ranks_power_of_two import validate_rank_count


def _affinity() -> list[int]:
    try:
        return sorted(int(cpu) for cpu in os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return []


def _run_kupl_phase(args) -> tuple[int, int, int, int]:
    """Resolve the four-direction phase for the KUPL child CLI."""
    from pyqcu import tools
    explicit = getattr(args, "boundary_phase", None)
    if explicit is not None:
        return tools.normalize_boundary_phase(explicit)
    t_boundary = getattr(args, "t_boundary", None)
    return tools.normalize_boundary_phase(
        None if t_boundary is None else (1, 1, 1, int(t_boundary)))


def _run_kupl(args, comm: MPI.Comm) -> int:
    from pyqcu.testing.simple.kupl_multigrid import main as kupl_multigrid_main

    forwarded = [
        "--gauge", args.gauge,
        *(["--gauge-sha256", str(args.gauge_sha256)]
          if getattr(args, "gauge_sha256", None) else []),
        "--source", args.source,
        "--num-src", str(getattr(args, "num_src", 1)),
        *(["--mixed-coarse"]
          if getattr(args, "mixed_coarse", False) else []),
        "--lat", *(str(value) for value in args.lat),
        "--grid", *(str(value) for value in args.grid),
        "--mass", str(args.mass),
        "--csw", str(args.csw),
        "--boundary-phase", *(
            str(int(value)) for value in _run_kupl_phase(args)),
        "--atol", str(args.atol),
        "--max-iter", str(args.max_iter),
        "--dtype", args.dtype,
        "--levels", str(args.levels),
        "--dof", *(str(value) for value in args.dof),
        "--mg-grid", *(str(value) for value in args.mg_grid),
        "--restart", str(args.restart),
        "--coarse-max-iter", str(args.coarse_max_iter),
        "--coarse-tol-factor", str(args.coarse_tol_factor),
        "--nv-iters", str(args.nv_iters),
        "--nv-tol", str(getattr(args, "nv_tol", 1.0e-2)),
        "--seed", str(args.seed),
        "--report", args.report,
        "--legacy-layout", args.kupl_legacy_layout,
        "--outer", ("ca-gcr" if str(args.outer) == "ca-gcr" else "fgmres"),
        "--smoother", str(args.smoother),
        *(["--mu-pre", str(args.mu_pre)]
          if getattr(args, "mu_pre", None) is not None else []),
        *(["--mu-post", str(args.mu_post)]
          if getattr(args, "mu_post", None) is not None else []),
        *(["--skip-export-galerkin"]
          if getattr(args, "skip_export_galerkin", False) else []),
    ]
    if args.coarse_cache:
        forwarded.extend(["--coarse-cache", args.coarse_cache])
    if args.output and not bool(getattr(args, "skip_solution_output", False)):
        forwarded.extend(["--output", args.output])
    if args.skip_independent_residual:
        forwarded.append("--skip-independent-residual")
    if args.verbose:
        forwarded.append("--verbose")
    exit_code = int(kupl_multigrid_main(forwarded))
    local_lattice, starts, coordinate = local_geometry(
        args.lat, args.grid, int(comm.Get_rank()))
    record = {
        "rank": int(comm.Get_rank()),
        "coordinate": list(coordinate),
        "local_lattice": list(local_lattice),
        "local_starts": list(starts),
        "affinity_cpus": _affinity(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "kupl_omp_threads": os.environ.get("KUPL_OMP_THREADS"),
        "kupl_numa_bind": os.environ.get("KUPL_NUMA_BIND"),
        "kupl_memory_policy": os.environ.get("KUPL_MEMORY_POLICY"),
        "kupl_memory_node": os.environ.get("KUPL_MEMORY_NODE"),
        "kupl_require_memory_bind": os.environ.get(
            "KUPL_REQUIRE_MEMORY_BIND"),
        "kupl_disable_clover_cache": os.environ.get(
            "KUPL_DISABLE_CLOVER_CACHE"),
        "kupl_fused_bicg_dots": os.environ.get("KUPL_FUSED_BICG_DOTS"),
        "kupl_hugepage": os.environ.get("KUPL_HUGEPAGE"),
        "pyqcu_kupl_profile": os.environ.get("PYQCU_KUPL_PROFILE"),
    }
    records = comm.gather(record, root=0)
    if int(comm.Get_rank()) == 0 and Path(args.report).is_file():
        payload = json.loads(Path(args.report).read_text(encoding="utf-8"))
        payload["ranks"] = records
        payload = json_safe(payload, omit_none=True)
        write_json(args.report, payload, omit_none=True)
    return exit_code


def _cuda_local_rank(comm: MPI.Comm) -> int:
    local = comm.Split_type(MPI.COMM_TYPE_SHARED, 0)
    try:
        return int(local.Get_rank())
    finally:
        local.Free()


def _run_cuda(args, comm: MPI.Comm) -> int:
    num_src = int(getattr(args, "num_src", 1))
    if num_src < 1:
        raise ValueError(f"--num-src must be >= 1, got {num_src}")
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    local_rank = _cuda_local_rank(comm)
    # Production topology: this Python process owns exactly one MPI rank and
    # one GPGPU. The native backend reads this variable before pyqcu.cuda.qcu
    # is imported, so the process-to-device binding must be established here.
    os.environ["PYQCU_MPI_DEVICE_ID"] = str(local_rank)

    import torch
    from pyqcu.cuda import QcuRuntime, define
    from pyqcu.testing.simple.kupl_residual import (
        distributed_relative_residual,
        distributed_relative_residual_streaming,
        gather_solution,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA backend requested, but torch.cuda is unavailable")
    visible = int(torch.cuda.device_count())
    if visible < 1:
        raise RuntimeError("CUDA backend requested, but no visible GPU exists")
    if local_rank >= visible:
        raise RuntimeError(
            f"MPI local rank {local_rank} has no private CUDA device "
            f"(visible={visible}); one rank must map to one device")
    device_index = local_rank
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    tensor_dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    numpy_dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)

    local_lattice, starts, coordinate = local_geometry(
        args.lat, args.grid, rank)
    # S2 setup instrumentation: PYQCU_SETUP_PROF=1 prints the cumulative
    # process time at each setup phase (gauge read, source read, runtime
    # init, Clover build, coarse-cache load).  Off by default.
    _setup_prof = os.environ.get("PYQCU_SETUP_PROF") == "1"
    _setup_t0 = time.perf_counter()

    def _setup_mark(label):
        if _setup_prof:
            print(f"PYQCU_SETUP {label}: "
                  f"{time.perf_counter() - _setup_t0:.3f}s "
                  f"proc={time.perf_counter() - _PROCESS_T0:.3f}s",
                  flush=True)

    _setup_mark("pre-gauge")
    gauge_path = Path(args.gauge).expanduser()
    source_path = Path(args.source).expanduser()
    if gauge_path.suffix.lower() in (".h5", ".hdf5"):
        from pyqcu.testing.simple.mpi._distributed_mg_cache import (
            _drop_file_cache,
            _hdf5_gauge_slab,
        )

        gauge_local = _hdf5_gauge_slab(
            gauge_path, starts, local_lattice, numpy_dtype)
        _drop_file_cache(gauge_path)
        _setup_mark("gauge-read")
    else:
        expected_gauge_sha = getattr(args, "gauge_sha256", None)
        if expected_gauge_sha:
            # Production LIME path: verify the file by SHA256 (fail-closed)
            # and read only this rank's QDP slab.  The SciDAC checksum covers
            # the global field and its Python row loop costs minutes at L48,
            # so it is replaced by the whole-file digest.
            from pyqcu.testing.simple._layouts import qdp_gauge_to_qcu
            # ``is_lime_file`` lives in the MPI-side common helpers (it was
            # moved out of ``_lime``); only the slab reader stays in ``_lime``.
            # The stale import aborted every --gauge-sha256 LIME production
            # run at startup (L32 job 75246021, 2026-12-08).
            from pyqcu.testing.simple.mpi._common import is_lime_file
            from pyqcu.testing.simple._lime import read_lime_gauge_slab
            from pyqcu.tools._legacy_mg_cache import file_sha256

            if not is_lime_file(gauge_path):
                raise ValueError(
                    "--gauge-sha256 is only implemented for LIME gauges")
            # One rank reads the file; broadcasting the digest avoids eight
            # concurrent whole-file reads on the shared filesystem.
            actual_sha = file_sha256(gauge_path) if rank == 0 else None
            actual_sha = str(comm.bcast(actual_sha, root=0))
            if actual_sha != str(expected_gauge_sha).strip().lower():
                raise ValueError(
                    f"gauge file sha256 mismatch: {actual_sha} != "
                    f"{expected_gauge_sha}")
            gauge_local = qdp_gauge_to_qcu(
                read_lime_gauge_slab(gauge_path, starts, local_lattice))
        else:
            gauge_full, _, _ = read_gauge(args.gauge, args.lat, numpy_dtype)
            gauge_local = slice_last4(gauge_full, starts, local_lattice)
    source_extra_local: list[np.ndarray] = []
    if source_path.suffix.lower() in (".h5", ".hdf5"):
        import h5py
        # This helper is imported in the gauge-HDF5 branch above only; a LIME
        # gauge paired with an HDF5 source (the production LIME path) would
        # otherwise raise UnboundLocalError before the solve starts.
        from pyqcu.testing.simple.mpi._distributed_mg_cache import (
            _drop_file_cache,
        )

        spatial = tuple(
            slice(int(starts[axis]), int(starts[axis] + local_lattice[axis]))
            for axis in range(4))
        with h5py.File(source_path, "r") as handle:
            _source_data = handle["data"]
            if num_src > 1:
                # P1 MRHS: one batched source [num_src, 4, 3, x, y, z, t];
                # every rank reads its own spatial slab of all sources.
                if _source_data.ndim != 7 or int(_source_data.shape[0]) < num_src:
                    raise ValueError(
                        f"--num-src {num_src} requires an HDF5 source with "
                        f"leading batch axis, got {tuple(_source_data.shape)}")
                _batch = np.ascontiguousarray(
                    _source_data[(slice(0, num_src), slice(None),
                                  slice(None), *spatial)],
                    dtype=numpy_dtype)
                source_local = _batch[0]
                source_extra_local = [
                    _batch[index] for index in range(1, num_src)]
            else:
                source_local = np.ascontiguousarray(
                    _source_data[(slice(None), slice(None), *spatial)],
                    dtype=numpy_dtype)
        _drop_file_cache(source_path)
    else:
        if num_src > 1:
            raise ValueError(
                "--num-src > 1 requires an HDF5 source with a leading "
                "batch axis")
        source_full, _, _ = read_source(args.source, args.lat, numpy_dtype)
        source_local = slice_last4(source_full, starts, local_lattice)
    _setup_mark("source-read")
    gauge_np = canonical_gauge(gauge_local)
    source_np = canonical_fermion(source_local)

    # Optional warm-start guess (two-stage refinement).  The file uses the same
    # global [4,3,x,y,z,t] layout the worker writes for --output, so the same
    # rank slab slicing as the HDF5 source applies.
    guess_np = None
    if getattr(args, "init_guess", None):
        import h5py
        from pyqcu.testing.simple.mpi._distributed_mg_cache import (
            _drop_file_cache,
        )
        guess_path = Path(args.init_guess).expanduser()
        guess_spatial = tuple(
            slice(int(starts[axis]), int(starts[axis] + local_lattice[axis]))
            for axis in range(4))
        with h5py.File(guess_path, "r") as handle:
            guess_local = np.ascontiguousarray(
                handle["data"][(slice(None), slice(None), *guess_spatial)],
                dtype=numpy_dtype)
        _drop_file_cache(guess_path)
        guess_np = canonical_fermion(guess_local)

    # S2: prefetch the level-1 coarse assets before the runtime/Clover setup
    # so the slab reads overlap the runtime init, the gauge H2D copy and the
    # Clover build (h5py releases the GIL).  Deeper levels stay sequential; a
    # failure surfaces on result() with the original exception.
    # Measured 2026-12-12: the post-Clover remainder of the coarse load drops
    # from +1.25 s to +0.66 s (GIL contention prevents full overlap).
    _coarse_prefetch = None
    _prefetch_pool = None
    if args.levels > 1 and args.restart != 0 and args.coarse_cache:
        import concurrent.futures as _futures
        _pre_local = [int(local_lattice[0]), int(local_lattice[1]),
                      int(local_lattice[2]), int(local_lattice[3]) // 2]
        _pre_starts = [int(starts[0]), int(starts[1]), int(starts[2]),
                       int(starts[3]) // 2]
        for _axis in range(4):
            _pre_local[_axis] //= int(args.mg_grid[_axis])
            _pre_starts[_axis] //= int(args.mg_grid[_axis])
        _pre_dtype = (np.dtype(np.complex64)
                      if os.environ.get("PYQCU_MG_COARSE_C64") == "1"
                      else numpy_dtype)
        _prefetch_pool = _futures.ThreadPoolExecutor(max_workers=1)
        _coarse_prefetch = _prefetch_pool.submit(
            load_coarse_assets, args.coarse_cache, _pre_dtype,
            starts=tuple(_pre_starts), local_shape=tuple(_pre_local),
            with_left=True)
    runtime = QcuRuntime.from_lattice(
        local_lattice, mass=args.mass, csw=args.csw, atol=args.atol,
        dtype=tensor_dtype, device=device, plan=define._SET_PLAN2_,
        max_iter=args.max_iter, seed=args.seed,
        # Historical diagnostics (notably the FGMRES-GATE message that records
        # a silent switch to unpreconditioned FGMRES) are gated on the native
        # verbose flag.  Keep it on so the gate state can be reported; the
        # incremental log volume is a few lines per solve.
        verbose=1, grid=args.grid)
    _setup_mark("runtime-init")
    gauge = torch.from_numpy(gauge_np).to(device=device, dtype=tensor_dtype)
    # The host parity copy is only a staging buffer for the device tensor; at
    # L48 it is ~0.8 GB per rank and the per-task cgroup is 13.5 GB.
    del gauge_np
    _setup_mark("gauge-to-device")
    _stout_already = bool(getattr(args, "stout_already_applied", False))
    if int(getattr(args, "stout_nstep", 0)) > 0 and not _stout_already:
        # The worker gauge is KUPL parity-compressed [2,3,3,4,x,y,z,t/2];
        # stout_smear() works on the full [3,3,4,x,y,z,t] layout, so expand,
        # smear with MPI halo support, and compress back.  Smearing runs BEFORE
        # the clover term, the same order the QUDA benchmark and
        # prepare_case() use.  The boundary phase stays in the hop-sign word on
        # the QCU side and in QUDA's link flip at load, so both backends apply
        # it to the same smeared links.
        from pyqcu.testing.simple._layouts import (
            kupl_gauge_to_qcu as _expand,
            qcu_gauge_to_kupl as _compress,
        )
        from pyqcu.torch import smear as _smear
        if int(comm.Get_size()) > 1:
            # stout_smear() reads the process grid from this variable; without
            # it the halo exchange would assume a factorised 2x1x1x1 grid and
            # smear across the wrong neighbours.
            os.environ["PYQCU_PROCESS_GRID"] = ",".join(
                str(int(value)) for value in args.grid)
        full = torch.from_numpy(
            _expand(gauge.detach().cpu().numpy())).to(
                device=device, dtype=tensor_dtype)
        full = _smear.stout_smear(
            full, nstep=int(args.stout_nstep), rho=float(args.stout_rho),
            support_parallel=(int(comm.Get_size()) > 1),
            dir_ignore=int(args.stout_dir_ignore))
        gauge = torch.from_numpy(
            _compress(full.detach().cpu().numpy())).to(
                device=device, dtype=tensor_dtype)
        del full
        torch.cuda.synchronize(device)
    source = torch.from_numpy(source_np).to(device=device, dtype=tensor_dtype)
    # P1 MRHS: additional right-hand sides on the same hierarchy.  They are
    # canonicalised exactly like the primary source and only solved after the
    # primary result is published.
    source_extra_np = [canonical_fermion(value) for value in source_extra_local]
    source_extra_t = [
        torch.from_numpy(value).to(
            device=device, dtype=tensor_dtype).contiguous()
        for value in source_extra_np
    ]
    # Every native slot copies this word during applyInitQcu; set it before the
    # first clover build so the gauge halo, the fine dslash and the independent
    # residual all use the same four-direction global boundary phase.
    from pyqcu import tools as _tools
    boundary_phase = _tools.normalize_boundary_phase(
        getattr(args, "boundary_phase", None)
        if getattr(args, "boundary_phase", None) is not None
        else (None if getattr(args, "t_boundary", None) is None
              else (1, 1, 1, int(args.t_boundary))))
    runtime.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
        _tools.encode_boundary_phase(boundary_phase))

    # Production MG semantics (2026-12-13): QUDA builds the multigrid
    # hierarchy on the fly and never reads or writes a cache; one hierarchy
    # serves every right-hand side of the propagator group.  When no
    # --coarse-cache is given the worker builds the level-1 hierarchy in-run
    # from the distributed null vectors.  The lonv overlap patch is assembled
    # by an MPI block exchange instead of the dev builder's write-then-read
    # HDF5 round trip, and the gauge patch is a parallel HDF5 read of the
    # production gauge (or a gather for smeared/LIME inputs).
    # WARNING (2026-12-17 third severe measurement error): the in-run hierarchy
    # builder aliases clover_odd_inv=clover_even_inv; the C++ null-vector
    # builder now forces PYQCU_CLOVER_BISTABCG_SYMMETRIC=0/EVEN=0 so inner
    # solves use the unconditional odd-Schur operator (A_ee^{-1} + A_oo), and
    # lattice_clover_bistabcg.h fails closed on the alias.  If an in-run MG
    # solve trips FGMRES-GATE or the tuner picks mu_post>=20 while mu8/10 take
    # thousands of iterations, compare against an explicit historical cache
    # (L24 stout_laplace c128 ~51-60 it/~2 s) before publishing; v2 in-run MG
    # data was invalid for this reason (logs/v202612172050.txt).
    in_run_assets = None
    in_run_stats = None
    if (args.levels > 1 and args.restart != 0 and not args.coarse_cache
            and args.backend == "cuda"):
        from pyqcu.testing.simple.mpi._distributed_mg_cache import (
            build_in_run_mg_assets,
        )
        _in_run_dtype = (
            np.dtype(np.complex64)
            if os.environ.get("PYQCU_MG_COARSE_C64") == "1" else numpy_dtype)
        _in_run_gauge = gauge_local
        if (int(getattr(args, "stout_nstep", 0)) > 0
                and not _stout_already):
            # The hierarchy must be built from the same smeared gauge the
            # solve uses; gauge_local is the unsmeared input in that case.
            from pyqcu.testing.simple._layouts import kupl_gauge_to_qcu
            _in_run_gauge = kupl_gauge_to_qcu(
                gauge.detach().cpu().numpy())
        _gauge_patch_path = None
        if ((int(getattr(args, "stout_nstep", 0)) == 0 or _stout_already)
                and gauge_path.suffix.lower() in (".h5", ".hdf5", ".lime")):
            # LIME patches are read directly from the file by
            # _lime_gauge_patch; the old MPI gather path overflows the 2^31
            # byte pickled-gather limit at L48 (~3 GB gauge) with MPI_ERR_ARG.
            _gauge_patch_path = gauge_path
        in_run_assets, in_run_stats = build_in_run_mg_assets(
            _in_run_gauge, args.lat, args.grid, local_lattice, coordinate,
            comm, mass=args.mass, csw=args.csw, dof=args.dof,
            mg_grid=args.mg_grid, nv_iters=args.nv_iters,
            nv_tol=args.nv_tol, nv_solve_atol=args.nv_solve_atol,
            nv_smooth_steps=getattr(args, "nv_smooth_steps", 0),
            seed=args.seed, batch_size=args.build_batch_size,
            boundary_phase=boundary_phase, dtype=_in_run_dtype,
            gauge_patch_path=_gauge_patch_path,
            device_name=str(device), verbose=bool(args.verbose),
            return_device=True)
        del _in_run_gauge
        # The full host gauge is not needed after the hierarchy build (the
        # solve runs from the device tensor); release it for the L48 budget.
        del gauge_local
        torch.cuda.empty_cache()
        _dump_assets = os.environ.get("PYQCU_MG_DUMP_ASSETS")
        if _dump_assets:
            # Dev-only: write this rank's in-run assets so they can be
            # compared against the dev cache builder's global datasets.
            import h5py
            _dump_path = Path(_dump_assets)
            if int(comm.Get_size()) > 1:
                _dump_path = _dump_path.with_name(
                    f"{_dump_path.stem}.rank{int(rank)}{_dump_path.suffix}")
            with h5py.File(_dump_path, "w") as _handle:
                for _name, _value in zip(
                        ("lonv", "hnn", "hdg", "sit"), in_run_assets[:4]):
                    if isinstance(_value, torch.Tensor):
                        _value = _value.detach().cpu().numpy()
                    _handle.create_dataset(_name, data=_value)
        _setup_mark("in-run-mg-setup")

    # Optional in-process two-stage refinement (mixed precision, QUDA style):
    # a cheap complex64 solve supplies the initial guess for the complex128
    # production solve on the same smeared gauge.  The c64 stage is only a
    # preconditioner -- the final c128 solve and the independent residual
    # check remain authoritative.
    #
    # 2026-12-12: the stage now runs the same 2-level MG hierarchy in c64
    # instead of a fine-only solve (fine-only c64 needed 7-10 s and never paid
    # off; logs/v202612120330.txt direction 1).  The stage runtime/clover are
    # prepared here and executed after the coarse cache is registered, so the
    # already-loaded complex64 assets are reused.
    # Measured with the c64 cache: stage 1.768 s, c128 polish 1.96 s /
    # 28 cycles (was 57), t=0 3.727 s / 4.81e-10 and t=6 3.723 s /
    # 5.48e-10 -- -2.6% for a single solve, 1.96 s per additional source.
    # The stage costs the same ~54.6 ms/cycle as the c128 solve (the
    # homogeneous c64 hierarchy takes the S-path coarse solve), which caps
    # the single-solve win.
    warm_solution = None
    two_stage_seconds = None
    stage_ctx = None
    if bool(getattr(args, "two_stage", False)):
        stage_atol = float(getattr(args, "two_stage_atol", 1.0e-4))
        stage_max_iter = int(getattr(args, "two_stage_max_iter", 2000))
        stage_dtype = torch.complex64
        # The stout smearing above leaves large cached blocks behind; release
        # them before the c64 stage allocates its own Clover tensors so the
        # L48 two-stage run stays inside the 16 GiB device budget.
        torch.cuda.empty_cache()
        runtime64 = QcuRuntime.from_lattice(
            local_lattice, mass=args.mass, csw=args.csw, atol=stage_atol,
            dtype=stage_dtype, device=device, plan=define._SET_PLAN2_,
            max_iter=stage_max_iter, seed=args.seed, verbose=0,
            grid=args.grid)
        runtime64.set_ptrs[define._SET_PTRS_BOUNDARY_PHASE_] = int(
            _tools.encode_boundary_phase(boundary_phase))
        gauge64 = gauge.to(dtype=stage_dtype)
        source64 = source.to(dtype=stage_dtype)
        clover64_even, clover64_even_inv = runtime64.make_clover(
            gauge64, with_inverse=True, parity=0)
        clover64_odd, clover64_odd_inv = runtime64.make_clover(
            gauge64, with_inverse=True, parity=1)
        stage_solution = torch.empty_like(source64)
        stage_ctx = dict(
            runtime=runtime64, gauge=gauge64, source=source64,
            clover_even=clover64_even, clover_odd=clover64_odd,
            clover_even_inv=clover64_even_inv,
            clover_odd_inv=clover64_odd_inv,
            solution=stage_solution, atol=stage_atol,
            max_iter=stage_max_iter)
        del runtime64, gauge64, source64, stage_solution
        del clover64_even, clover64_even_inv
        del clover64_odd, clover64_odd_inv

    clover_even, clover_even_inv = runtime.make_clover(
        gauge, with_inverse=True, parity=0)
    clover_odd, clover_odd_inv = runtime.make_clover(
        gauge, with_inverse=True, parity=1)
    _setup_mark("clover-build")

    coarse_refs: list[torch.Tensor] = []
    coarse_pair = "galerkin-v"
    use_coarse = args.levels > 1 and args.restart != 0
    if use_coarse and args.coarse_cache:
        # A hierarchy is only reusable for the operator it was built from:
        # verify the full manifest identity (gauge digest, discretisation
        # parameters, boundary phase and stout record) before loading assets.
        # Checking only the stout triple would silently accept a cache from a
        # different mass, grid or configuration.
        import hashlib as _hashlib
        import json as _json
        from pyqcu.tools._legacy_mg_cache import cache_manifest_path
        _sidecar = cache_manifest_path(Path(args.coarse_cache).expanduser())
        if not _sidecar.is_file():
            raise ValueError(
                f"coarse cache {args.coarse_cache} has no sidecar manifest; "
                "cannot verify its identity")
        _identity = _json.loads(
            _sidecar.read_text(encoding="utf-8")).get("identity", {})

        def _cache_mismatch(field, cached, wanted):
            raise ValueError(
                f"coarse cache {field} {cached!r} != requested {wanted!r}; "
                "a hierarchy built for another operator cannot be reused")

        _checks = (
            ("lattice", tuple(_identity.get("lattice", ())),
             tuple(int(value) for value in args.lat)),
            ("dof", tuple(_identity.get("dof", ())),
             tuple(int(value) for value in args.dof[:2])),
            ("mg_grid", tuple(_identity.get("mg_grid", ())),
             tuple(int(value) for value in args.mg_grid)),
            ("boundary_phase", tuple(_identity.get("boundary_phase", ())),
             tuple(int(value) for value in boundary_phase)),
        )
        for _field, _cached, _wanted in _checks:
            if _cached != _wanted:
                _cache_mismatch(_field, _cached, _wanted)
        for _field, _cached, _wanted in (
                ("mass", _identity.get("mass"), args.mass),
                ("csw", _identity.get("csw"), args.csw)):
            try:
                if abs(float(_cached) - float(_wanted)) > 1e-12:
                    _cache_mismatch(_field, _cached, _wanted)
            except (TypeError, ValueError):
                _cache_mismatch(_field, _cached, _wanted)
        _wanted_dtype = ("complex64" if numpy_dtype == np.complex64
                         else "complex128")
        # Mixed-precision experiment: a complex64 coarse cache may drive a
        # complex128 fine solve (fine operator and true residual stay exact).
        _allowed_dtypes = {None, _wanted_dtype}
        if os.environ.get("PYQCU_MG_COARSE_C64") == "1":
            _allowed_dtypes.add("complex64")
        if _identity.get("dtype") not in _allowed_dtypes:
            _cache_mismatch("dtype", _identity.get("dtype"), _wanted_dtype)
        _cached_stout = _identity.get("stout", {"nstep": 0}) or {"nstep": 0}
        _present = (
            int(_cached_stout.get("nstep", 0)),
            float(_cached_stout.get("rho", 0.0)),
            int(_cached_stout.get("dir_ignore", 4)))
        # The manifest canonicalises rho to 0 when nstep == 0 (the smoothing
        # parameter is meaningless without smearing); apply the same rule to
        # the requested triple or every pre-smoothed-gauge cache is rejected.
        _requested_nstep = int(getattr(args, "stout_nstep", 0))
        _requested = (
            _requested_nstep,
            float(getattr(args, "stout_rho", 0.125))
            if _requested_nstep > 0 else 0.0,
            int(getattr(args, "stout_dir_ignore", 4)))
        if _present != _requested:
            _cache_mismatch("stout", _present, _requested)
        _gauge_path = Path(args.gauge).expanduser()
        if _gauge_path.suffix.lower() == ".lime":
            _cached_sha = _identity.get("gauge_file_sha256")
            if _cached_sha:
                _digest = _hashlib.sha256()
                with _gauge_path.open("rb") as _handle:
                    for _block in iter(lambda: _handle.read(1 << 20), b""):
                        _digest.update(_block)
                if _digest.hexdigest() != _cached_sha:
                    _cache_mismatch("gauge_file_sha256",
                                    _digest.hexdigest(), _cached_sha)
        else:
            _cached_sha = _identity.get("gauge_canonical_sha256")
            if _cached_sha:
                from pyqcu.testing.simple.mpi._distributed_mg_cache import (
                    _hdf5_gauge_canonical_sha256,
                )
                # S2: hash the 509 MB gauge once on rank 0 and broadcast the
                # digest; the old code hashed the whole file on every rank.
                _current_sha = (_hdf5_gauge_canonical_sha256(_gauge_path)
                                if rank == 0 else None)
                _current_sha = str(comm.bcast(_current_sha, root=0))
                if _current_sha != _cached_sha:
                    _cache_mismatch("gauge_canonical_sha256",
                                    _current_sha, _cached_sha)
    runtime.params[define._MG_USE_DEFLATE_] = int(use_coarse)
    outer_mode = {
        # Explicit deprecated bit: a zero word now means FGMRES in C++.
        "bicgstab": define._MG_MODE_BICGSTAB_,
        "fgmres": define._MG_MODE_FGMRES_,
        "ca-gcr": define._MG_MODE_CA_GCR_,
    }[args.outer]
    if args.smoother == "mr":
        outer_mode |= define._MG_MODE_MR_SMOOTHER_
    elif args.smoother == "chebyshev":
        outer_mode |= define._MG_MODE_CHEBYSHEV_
    if args.mu_post is not None:
        outer_mode |= define.encode_mu_post(args.mu_post)
    runtime.params[define._MG_USE_OUTER_MODE_] = outer_mode
    if args.mu_pre is not None:
        # Native sentinel: <0 means zero steps, 0 means "unset, default 4".
        runtime.params[define._MG_MU_PRE_] = (
            int(args.mu_pre) if int(args.mu_pre) > 0 else -1)
    if use_coarse:
        cache_paths = ([args.coarse_cache, *args.coarse_cache_level]
                       if args.coarse_cache else [])
        if in_run_assets is None and len(cache_paths) < args.levels - 1:
            raise ValueError(
                f"levels={args.levels} requires {args.levels - 1} coarse "
                f"caches, got {len(cache_paths)}")
        if in_run_assets is not None and args.levels > 2:
            raise ValueError(
                "the in-run hierarchy build supports --levels 2 only; deeper "
                "hierarchies still need --coarse-cache")
        runtime.params[define._MG_NUM_LEVEL_] = args.levels
        # Runtime vectors are parity-compressed in time.  Slice caches in that
        # same geometry instead of relying on h5py to clip a full-T request.
        coarse_local = [
            int(local_lattice[0]), int(local_lattice[1]),
            int(local_lattice[2]), int(local_lattice[3]) // 2]
        coarse_starts = [
            int(starts[0]), int(starts[1]), int(starts[2]),
            int(starts[3]) // 2]
        for level_index in range(1, args.levels):
            cache_path = (cache_paths[level_index - 1]
                          if level_index <= len(cache_paths) else None)
            if not cache_path and in_run_assets is None:
                raise ValueError(
                    f"CUDA multigrid level {level_index} requires a cache")
            coarse_local = [
                coarse_local[axis] // args.mg_grid[axis] for axis in range(4)
            ]
            coarse_starts = [
                coarse_starts[axis] // args.mg_grid[axis] for axis in range(4)
            ]
            # Mixed-precision knob: load the coarse hierarchy in complex64
            # while the fine operator remains complex128.  The C++ side
            # detects the per-level dtype mismatch and uses the mixed path.
            _coarse_c64 = (os.environ.get("PYQCU_MG_COARSE_C64") == "1")
            _asset_np_dtype = (
                np.dtype(np.complex64) if _coarse_c64 else numpy_dtype)
            _asset_torch_dtype = (
                torch.complex64 if _coarse_c64 else tensor_dtype)
            if in_run_assets is not None and level_index == 1:
                assets = in_run_assets
            elif level_index == 1 and _coarse_prefetch is not None:
                assets = _coarse_prefetch.result()
                if _prefetch_pool is not None:
                    _prefetch_pool.shutdown(wait=False)
            else:
                assets = load_coarse_assets(
                    cache_path, _asset_np_dtype,
                    starts=tuple(coarse_starts),
                    local_shape=tuple(coarse_local), with_left=True)
            lonv, hnn, hdg, sit, lonv_left = assets
            # R3-C experiment: re-lay the 33-tensor stencil site-major
            # ([.., x,y,z,t, E_out, E_in]) so the coarse kernel can read each
            # site's E x E block contiguously.  A load-time transpose keeps
            # the on-disk cache format unchanged; the C++ side switches its
            # index arithmetic on the same env flag.
            if os.environ.get("PYQCU_MG_SITE_MAJOR") == "1":
                if isinstance(hnn, torch.Tensor):
                    hnn = hnn.permute(0, 1, 4, 5, 6, 7, 2, 3).contiguous()
                    hdg = hdg.permute(0, 1, 2, 5, 6, 7, 8, 3, 4).contiguous()
                    sit = sit.permute(2, 3, 4, 5, 0, 1).contiguous()
                else:
                    hnn = np.ascontiguousarray(
                        np.transpose(hnn, (0, 1, 4, 5, 6, 7, 2, 3)))
                    hdg = np.ascontiguousarray(
                        np.transpose(hdg, (0, 1, 2, 5, 6, 7, 8, 3, 4)))
                    sit = np.ascontiguousarray(
                        np.transpose(sit, (2, 3, 4, 5, 0, 1)))
            lonv, hnn, hdg, sit = [
                (value.to(device=device, dtype=_asset_torch_dtype).contiguous()
                 if isinstance(value, torch.Tensor) else
                 torch.from_numpy(value).to(
                     device=device, dtype=_asset_torch_dtype).contiguous())
                for value in (lonv, hnn, hdg, sit)
            ]
            # Experimental preconditioner knob: dropping the 24 two-axis
            # (corner) blocks turns the exact 33-block Schur Galerkin into a
            # QUDA-style 9-block coarse operator.  The outer Krylov solve and
            # the independent true residual remain on the exact operator, so
            # this only trades preconditioner quality for a 3.7x smaller
            # coarse stencil.
            if os.environ.get("PYQCU_MG_SKIP_HDG") == "1":
                hdg = torch.zeros_like(hdg)
            left_tensor = None
            if lonv_left is not None:
                left_tensor = (
                    lonv_left.to(device=device, dtype=_asset_torch_dtype)
                    .contiguous()
                    if isinstance(lonv_left, torch.Tensor) else
                    torch.from_numpy(lonv_left).to(
                        device=device, dtype=_asset_torch_dtype).contiguous())
            coarse_refs.extend((lonv, hnn, hdg, sit))
            if left_tensor is not None:
                coarse_refs.append(left_tensor)
            if cache_path:
                _drop_file_cache(Path(cache_path))
            _setup_mark(f"coarse-load-L{level_index}")
            base = define._SET_PTRS_COARSE_BASE_ + 4 * (level_index - 1)
            runtime.set_ptrs[base + 0] = lonv.data_ptr()
            runtime.set_ptrs[base + 1] = hnn.data_ptr()
            runtime.set_ptrs[base + 2] = hdg.data_ptr()
            runtime.set_ptrs[base + 3] = sit.data_ptr()
            if left_tensor is not None:
                runtime.set_ptrs[
                    define._SET_PTRS_COARSE_LEFT_BASE_ + (level_index - 1)
                ] = left_tensor.data_ptr()
                coarse_pair = "petrov-u-dag-s-v"
            level_base = define._MG_LEVEL1_E_ + 8 * (level_index - 1)
            runtime.params[level_base + 0] = int(lonv.shape[0])
            runtime.params[level_base + 1] = int(lonv.shape[2])
            runtime.params[level_base + 2] = int(lonv.shape[4])
            runtime.params[level_base + 3] = int(lonv.shape[6])
            runtime.params[level_base + 4] = int(lonv.shape[8])
            runtime.params[level_base + 5] = int(args.coarse_max_iter)
            runtime.params[level_base + 6] = int(
                define.epytd(_asset_torch_dtype).item())
            runtime.params[level_base + 7] = int(args.restart)
            runtime.argv[define._MG_LEVEL1_ATOL_ + level_index - 1] = float(
                args.atol * args.coarse_tol_factor *
                (3 ** (level_index - 1)))
    else:
        runtime.params[define._MG_NUM_LEVEL_] = 1

    # Two-stage c64 MG stage: execute only when the coarse assets were loaded
    # in complex64 (the production PYQCU_MG_COARSE_C64=1 path); otherwise the
    # stage keeps its historical fine-only behaviour.
    if stage_ctx is not None:
        _stage = stage_ctx
        _r64 = _stage["runtime"]
        if use_coarse and _asset_torch_dtype == torch.complex64:
            _r64.params[define._MG_USE_DEFLATE_] = 1
            _r64.params[define._MG_NUM_LEVEL_] = int(args.levels)
            # One entry per coarse level (levels - 1); cache_paths holds one
            # cache per transition, so it must not bound this loop.
            for _level_index in range(1, args.levels):
                _l = 4 * (_level_index - 1)
                _lonv, _hnn, _hdg, _sit = coarse_refs[_l:_l + 4]
                _base = define._SET_PTRS_COARSE_BASE_ + 4 * (_level_index - 1)
                _r64.set_ptrs[_base + 0] = _lonv.data_ptr()
                _r64.set_ptrs[_base + 1] = _hnn.data_ptr()
                _r64.set_ptrs[_base + 2] = _hdg.data_ptr()
                _r64.set_ptrs[_base + 3] = _sit.data_ptr()
                _level_base = define._MG_LEVEL1_E_ + 8 * (_level_index - 1)
                _r64.params[_level_base + 0] = int(_lonv.shape[0])
                _r64.params[_level_base + 1] = int(_lonv.shape[2])
                _r64.params[_level_base + 2] = int(_lonv.shape[4])
                _r64.params[_level_base + 3] = int(_lonv.shape[6])
                _r64.params[_level_base + 4] = int(_lonv.shape[8])
                _r64.params[_level_base + 5] = int(args.coarse_max_iter)
                _r64.params[_level_base + 6] = int(
                    define.epytd(torch.complex64).item())
                _r64.params[_level_base + 7] = int(args.restart)
                _r64.argv[define._MG_LEVEL1_ATOL_ + _level_index - 1] = float(
                    _stage["atol"] * args.coarse_tol_factor *
                    (3 ** (_level_index - 1)))
            _r64.params[define._MG_USE_OUTER_MODE_] = outer_mode
            _r64.params[define._MG_MU_PRE_] = runtime.params[
                define._MG_MU_PRE_]
        _r64.configure(plan=define._SET_PLAN1_, parity=0,
                       mass=args.mass, csw=args.csw, atol=_stage["atol"],
                       max_iter=_stage["max_iter"])
        if rank == 0 and os.environ.get("PYQCU_TWOSTAGE_DEBUG") == "1":
            print("TWOSTAGE_DEBUG deflate=%d levels=%d dtype_l1=%d E_l1=%d "
                  "outer=%d mu_pre=%d plan=%d" % (
                      int(_r64.params[define._MG_USE_DEFLATE_]),
                      int(_r64.params[define._MG_NUM_LEVEL_]),
                      int(_r64.params[define._MG_LEVEL1_DATA_TYPE_]),
                      int(_r64.params[define._MG_LEVEL1_E_]),
                      int(_r64.params[define._MG_USE_OUTER_MODE_]),
                      int(_r64.params[define._MG_MU_PRE_]),
                      int(_r64.params[define._SET_PLAN_])), flush=True)
        torch.cuda.synchronize(device)
        comm.Barrier()
        _stage_started = time.perf_counter()
        with _r64.operation("applyCloverMultigridQcu") as operation:
            operation(_stage["solution"], _stage["source"],
                      _stage["gauge"], _stage["clover_even"],
                      _stage["clover_odd"], _stage["clover_even_inv"],
                      _stage["clover_odd_inv"])
        torch.cuda.synchronize(device)
        comm.Barrier()
        two_stage_seconds = float(comm.allreduce(
            time.perf_counter() - _stage_started, op=MPI.MAX))
        warm_solution = _stage["solution"].to(dtype=tensor_dtype)
        del _r64, _stage, stage_ctx
        import gc as _gc
        _gc.collect()
        torch.cuda.empty_cache()

    runtime.configure(plan=define._SET_PLAN1_, parity=0,
                      mass=args.mass, csw=args.csw, atol=args.atol,
                      max_iter=args.max_iter)
    solution = torch.empty_like(source)
    guess = None
    if guess_np is not None:
        guess = torch.from_numpy(guess_np).to(
            device=device, dtype=tensor_dtype)
    if guess is None and warm_solution is not None:
        # In-process c64 stage: use its upcast solution as x0.
        guess = warm_solution
    if guess is not None:
        solution.copy_(guess)
    runtime.params[define._MG_USE_INIT_GUESS_] = 0 if guess is None else 1
    if bool(getattr(args, "residual_only", False)) and guess is None:
        raise ValueError("--residual-only requires --init-guess")

    # P2 block solver: one persistent MG hierarchy + block BiCGStab over the
    # --num-src right-hand sides.  The native V-cycle (one apply per column)
    # is the preconditioner; the Schur dslash is the operator.  The whole
    # block solve runs inside ONE QcuSession slot so the hierarchy survives
    # every call; the session is opened with synchronize=False and the ops
    # closures perform their own stream hand-off syncs.
    block_outcome = None
    block_seconds = None
    precomputed_solutions = None
    if bool(getattr(args, "block_solver", False)):
        if tensor_dtype != torch.complex128:
            raise ValueError("--block-solver currently requires --dtype c128")
        if guess is not None:
            raise ValueError(
                "--block-solver is incompatible with --init-guess/--two-stage")
        parity_shape_blk = (*local_lattice[:3], local_lattice[3] // 2)
        all_sources = [source] + list(source_extra_t)
        from pyqcu.testing.simple.mpi.block_solver import (
            block_bicgstab_native, make_gram, make_qcu_ops)
        clovers = (clover_even, clover_odd, clover_even_inv, clover_odd_inv)
        torch.cuda.synchronize(device)
        comm.Barrier()
        block_started = time.perf_counter()
        session = runtime.session(synchronize=False)
        with session:
            try:
                init_status = int(session(
                    "applyCloverMultigridPreconditionerInitQcu", solution,
                    source, gauge, *clovers))
                if init_status != 0:
                    raise RuntimeError(
                        "MG preconditioner init failed: "
                        f"status {init_status}")
                # The Schur problem needs b__o = b_o + k H_oe D_ee^-1 b_e,
                # not the raw odd half: the same prepare step the native
                # BiStabCG solver runs before its iteration.
                block_b = torch.empty(
                    (len(all_sources), 12, *parity_shape_blk),
                    dtype=tensor_dtype, device=device)
                torch.cuda.synchronize(device)
                for index, src in enumerate(all_sources):
                    prepare_status = session(
                        "applyCloverBistabCgPrepareQcu", block_b[index],
                        src, gauge, *clovers)
                    if prepare_status is not None and int(prepare_status) != 0:
                        raise RuntimeError(
                            "Schur rhs prepare failed: "
                            f"status {int(prepare_status)}")
                torch.cuda.synchronize(device)
                ops = make_qcu_ops(session, gauge, clovers, device)
                block_outcome = block_bicgstab_native(
                    block_b, ops[0], ops[1], make_gram(comm),
                    tol=float(args.atol), max_iter=int(args.max_iter),
                    reliable_update=int(getattr(
                        args, "block_reliable_update", 20)),
                    lock=True,
                    rcond=float(os.environ.get(
                        "PYQCU_BLOCK_RCOND", "1e-12")),
                    verbose=(rank == 0 and os.environ.get(
                        "PYQCU_BLOCK_VERBOSE") == "1"))
                solved_full = []
                for index, src in enumerate(all_sources):
                    full = torch.empty_like(src)
                    ops[2](full, src, block_outcome["x"][index])
                    solved_full.append(full)
            finally:
                try:
                    session("applyCloverMultigridPreconditionerEndQcu")
                except Exception:
                    pass
        torch.cuda.synchronize(device)
        comm.Barrier()
        block_seconds = float(comm.allreduce(
            time.perf_counter() - block_started, op=MPI.MAX))
        solution.copy_(solved_full[0])
        precomputed_solutions = solved_full
        if rank == 0:
            print("PYQCU::SOLVER::BLOCK_MG:\n"
                  f" blocks={block_outcome['blocks']} "
                  f"iterations={block_outcome['iterations']} "
                  f"true_norm={['%.3e' % value for value in block_outcome['true_norm']]} "
                  f"seconds={block_seconds:.3f}", flush=True)
        del block_b, all_sources

    # Native five-part hierarchy diagnostics (projection, restriction/
    # prolongation adjointness, Galerkin stencil, Schur preconditioner,
    # normal operator).  This is the only multi-rank check of the coarse
    # operator that runs in the production geometry.
    verify_status = None
    if args.verify:
        with runtime.operation("verifyCloverMultigridQcu") as operation:
            verify_status = int(operation(
                solution, source, gauge, clover_even, clover_odd,
                clover_even_inv, clover_odd_inv))
        if rank == 0:
            print(f"PYQCU::VERIFY::MULTIGRID:: worker status={verify_status}",
                  flush=True)

    def solve_once(source_override=None,
                   keep_guess: bool = False) -> tuple[float, float]:
        # Every sampled solve is a cold solve with the same source (or the
        # same warm-start guess).  Keep the reset and synchronization outside
        # the timed region.  source_override issues the same solve with a
        # different right-hand side on the already-built hierarchy.
        # keep_guess=True leaves a caller-seeded solution in place (P5
        # cross-source warm start: params[_MG_USE_INIT_GUESS_]=1).
        rhs = source if source_override is None else source_override
        if keep_guess:
            pass
        elif guess is not None and source_override is None:
            solution.copy_(guess)
        else:
            solution.zero_()
        torch.cuda.synchronize(device)
        comm.Barrier()
        started = time.perf_counter()
        with runtime.operation("applyCloverMultigridQcu") as operation:
            operation(solution, rhs, gauge, clover_even, clover_odd,
                      clover_even_inv, clover_odd_inv)
        torch.cuda.synchronize(device)
        comm.Barrier()
        local_seconds = time.perf_counter() - started
        distributed_seconds = float(comm.allreduce(
            local_seconds, op=MPI.MAX))
        return distributed_seconds, float(local_seconds)

    # Optional solver autotuning (pyqcu.tools.tune): measure the production
    # outer-solver/mu_post candidates with real solves on this exact operator
    # and cache the winner under a key that includes lattice, grid, dtype,
    # device name and operator identity.  A later production run with the
    # same key hits the table and skips the search.  Disabled by default, so
    # nothing changes unless --tune-solver is passed.
    tune_result = None
    tune_payload = None
    if bool(getattr(args, "tune_solver", False)):
        import pyqcu.tools.tune as _tune

        def _mode_word(outer: str, mu_post: int) -> int:
            base = {
                # Explicit deprecated bit: a zero word now means FGMRES.
                "bicgstab": define._MG_MODE_BICGSTAB_,
                "fgmres": define._MG_MODE_FGMRES_,
                "ca-gcr": define._MG_MODE_CA_GCR_,
            }[outer]
            base |= define._MG_MODE_MR_SMOOTHER_
            base |= int(define.encode_mu_post(int(mu_post)))
            return base

        tune_key = _tune.TuneKey(
            backend="cuda",
            operation="clover-solve",
            geometry="lat" + "x".join(str(int(v)) for v in args.lat)
                     + "_grid" + "x".join(str(int(v)) for v in args.grid),
            dtype=str(args.dtype),
            device=torch.cuda.get_device_name(device_index),
            aux=("mass=%.10g;csw=%.10g;stout=%d,%.10g,%d;phase=%s;"
                 "levels=%d;two_stage=%d;dof=%s;mg_grid=%s;nv_iters=%d;"
                 "coarse_c64=%d;fine64=%d") % (
                     args.mass, args.csw, int(args.stout_nstep),
                     float(args.stout_rho), int(args.stout_dir_ignore),
                     "".join(str(int(v)) for v in boundary_phase),
                     int(args.levels), int(bool(args.two_stage)),
                     ",".join(str(int(v)) for v in args.dof),
                     "x".join(str(int(v)) for v in args.mg_grid),
                     int(args.nv_iters),
                     int(os.environ.get("PYQCU_MG_COARSE_C64") == "1"),
                     int(os.environ.get("PYQCU_MG_FINE64") == "1")),
        )
        # First candidate is the production default (ties keep the earlier
        # candidate); then the historical mu_post scale and the documented
        # best set candidates (mu_pre 4/mu_post 6, mu6/mu8/mu10).
        # WARNING (2026-12-17 severe measurement error): a tuner winner at
        # mu_post >= 20 while mu8/mu10 need thousands of iterations and the
        # native log shows "FGMRES-GATE: preconditioner disabled" means the
        # coarse hierarchy is weak/broken, NOT that large mu_post is optimal.
        # That is exactly how a broken in-run null basis (aliased
        # clover_odd_inv = clover_even_inv consumed as A_oo^{-1} by the
        # symmetric BiCGStab preconditioner) silently produced a false
        # "BiCGStab beats MG" matrix.  Before publishing MG data, verify
        # preconditioner_gate_events == 0 / gate_disabled == False and compare
        # in-run against an explicit reference cache on a representative cell.
        tune_candidates = [
            ("fgmres-mu20", {"outer": "fgmres", "mu_post": 20,
                             "mu_pre": 0}),
            ("fgmres-mu35", {"outer": "fgmres", "mu_post": 35,
                             "mu_pre": 0}),
            ("fgmres-mu24", {"outer": "fgmres", "mu_post": 24,
                             "mu_pre": 0}),
            ("fgmres-mu16", {"outer": "fgmres", "mu_post": 16,
                             "mu_pre": 0}),
            ("fgmres-mu10", {"outer": "fgmres", "mu_post": 10,
                             "mu_pre": 0}),
            ("fgmres-mu8", {"outer": "fgmres", "mu_post": 8,
                            "mu_pre": 0}),
            ("fgmres-mu6", {"outer": "fgmres", "mu_post": 6,
                            "mu_pre": 0}),
            ("fgmres-mu6-pre4", {"outer": "fgmres", "mu_post": 6,
                                 "mu_pre": 4}),
            ("fgmres-mu8-pre4", {"outer": "fgmres", "mu_post": 8,
                                 "mu_pre": 4}),
            ("fgmres-mu0", {"outer": "fgmres", "mu_post": 0,
                            "mu_pre": 0}),
            ("bicgstab", {"outer": "bicgstab", "mu_post": 0,
                          "mu_pre": 0}),
        ]

        def _mu_pre_word(value: int) -> int:
            return int(value) if int(value) > 0 else -1

        def _apply_candidate(config):
            runtime.params[define._MG_USE_OUTER_MODE_] = _mode_word(
                str(config["outer"]), int(config["mu_post"]))
            runtime.params[define._MG_MU_PRE_] = _mu_pre_word(
                int(config.get("mu_pre", args.mu_pre or 0)))

        def _measure_candidate(config):
            _apply_candidate(config)
            seconds, _ = solve_once()
            return {"solve_seconds": seconds}

        # Every MPI rank runs the same collective tuning search, but only
        # rank 0 writes the shared cache: concurrent os.replace onto
        # tune.json from 8 ranks/2 nodes on ParaStor raised
        # FileExistsError/FileNotFoundError (L48 job 131420859, 2026-12-15).
        tune_cache = _tune.TuneCache(
            getattr(args, "tune_cache", None) or _tune.default_cache_path(),
            save_enabled=(rank == 0))
        tune_result = _tune.search(
            tune_key, tune_candidates, _measure_candidate,
            repeat=int(getattr(args, "tune_repeat", 1)),
            budget=float(getattr(args, "tune_budget", 600.0)),
            cache=tune_cache,
            use_cache=not bool(getattr(args, "tune_force", False)),
            log=(lambda message: print(message, flush=True)
                 if rank == 0 else None))
        _apply_candidate(tune_result.best_config)
        # The report's outer/mu fields must name what actually ran, not the
        # CLI request that the tuner overrode.
        args.outer = str(tune_result.best_config.get("outer", args.outer))
        args.mu_post = int(tune_result.best_config.get("mu_post",
                                                       args.mu_post or 0))
        args.mu_pre = int(tune_result.best_config.get("mu_pre",
                                                      args.mu_pre or 0))
        if rank == 0:
            print("PYQCU::TUNE::SOLVER::\n best="
                  f"{tune_result.best_label} "
                  f"seconds={tune_result.best_seconds} "
                  f"cached={tune_result.cached} "
                  f"searched={tune_result.searched}", flush=True)
        tune_payload = tune_result.as_dict()

    # The native solver logs to ``$QCU_LOG_DIR`` (or ``logs``) and only emits
    # the preconditioner-gate message under verbose; read the appended region
    # so a silently disabled MG preconditioner becomes machine-readable.
    _native_log = (Path(os.environ.get("QCU_LOG_DIR", "logs"))
                   / "clover_multigrid.log")

    def _native_log_size() -> int:
        try:
            return _native_log.stat().st_size
        except OSError:
            return 0

    # Each aligned runner arm must use its own QCU_LOG_DIR: sharing the
    # default logs/clover_multigrid.log across concurrent jobs made the log
    # delta (and therefore iterations_per_solve) contain foreign lines.
    # Start after the tuning phase so only warmup+repeat primary solves count.
    _native_log_start = _native_log_size()
    warmup_seconds: list[float] = []
    warmup_local_seconds: list[float] = []
    steady_seconds: list[float] = []
    steady_local_seconds: list[float] = []
    if precomputed_solutions is not None:
        # Block mode already solved every source jointly; report the joint
        # wall time (the per-source rows share it) instead of re-solving.
        steady_seconds = [float(block_seconds)]
        steady_local_seconds = [float(block_seconds)]
    elif not bool(getattr(args, "residual_only", False)):
        for _ in range(int(args.warmup)):
            distributed, local = solve_once()
            warmup_seconds.append(distributed)
            warmup_local_seconds.append(local)
        for _ in range(int(args.repeat)):
            distributed, local = solve_once()
            steady_seconds.append(distributed)
            steady_local_seconds.append(local)
    else:
        # Residual-only mode: the solution came from --init-guess; nothing is
        # solved here, so report zero solve time instead of failing on an
        # empty sample list.
        steady_seconds = [0.0]
        steady_local_seconds = [0.0]

    # MG setup-reuse timing: the first solve builds the hierarchy, a second
    # solve with a DIFFERENT source reuses it.  The src-A solution is restored
    # before the residual/output stages below.
    second_source = str(getattr(args, "second_source", "none"))
    second_solve_seconds = None
    if (second_source == "random"
            and not bool(getattr(args, "residual_only", False))):
        generator = torch.Generator(device="cpu").manual_seed(20261211)
        if tensor_dtype == torch.complex64:
            real = torch.randn(source.shape, generator=generator)
            imag = torch.randn(source.shape, generator=generator)
        else:
            real = torch.randn(source.shape, generator=generator,
                               dtype=torch.float64)
            imag = torch.randn(source.shape, generator=generator,
                               dtype=torch.float64)
        source_b = torch.complex(real, imag).to(
            device=device, dtype=tensor_dtype).contiguous()
        del real, imag
        solution_a = solution.clone()
        second_solve_seconds, _ = solve_once(source_b)
        solution.copy_(solution_a)
        del solution_a, source_b
    solve_seconds = float(median(steady_seconds))
    solve_mad_seconds = float(median(
        abs(value - solve_seconds) for value in steady_seconds))
    local_solve_seconds = float(median(steady_local_seconds))
    try:
        with _native_log.open("r", encoding="utf-8", errors="replace") as _fh:
            _fh.seek(_native_log_start)
            _native_delta = _fh.read()
    except OSError:
        _native_delta = ""
    # Current library emits FGMRES-GATE; GCR-GATE is the historical spelling
    # from before the FGMRES/GCR naming split and is still counted for logs
    # produced by older builds.
    _gate_events = int(_native_delta.count("FGMRES-GATE")
                       + _native_delta.count("GCR-GATE"))
    # Per-source outer-iteration evidence for the P5 warm-start experiment.
    # The native log line is " Total FGMRES iters: <n>"; with warmup=0 and
    # repeat=1 the delta above covers exactly the primary source.
    import re as _re

    def _fgmres_iters(text: str) -> int:
        return int(sum(int(value) for value in _re.findall(
            r"Total FGMRES iters:\s*(\d+)", text)))

    def _outer_iters(text: str, outer_mode: str) -> list[int]:
        """Per-solve outer iteration counts from the native log.

        FGMRES prints 'Total FGMRES iters: N'; the uniform BiCGStab MG outer
        prints 'Total iterations: N'; the mixed-precision c128 outer prints
        'Mixed-precision BiCGStab: N fine iterations, final residual: ...'.
        **Tuning caveat (2026-12-17 fix)**: with `--tune-solver`, the log
        delta also contains iteration lines from all 11 tuning candidates,
        including FGMRES candidates even when the winner is BiCGStab.  The
        old parser always preferred the first matching regex and therefore
        reported the sum of tuning-candidate FGMRES iterations (e.g. 570/594)
        instead of the actual outer iterations of the final BiCGStab solves.
        Select the pattern family for the *actual winner* outer mode, then
        take only the last (warmup + repeat) primary solves; tuning lines
        precede the measured solve(s).
        """
        patterns: list[str]
        if outer_mode == "bicgstab":
            patterns = [
                r"Total iterations:\s*(\d+)",
                r"Mixed-precision BiCGStab:\s*(\d+)\s+fine iterations",
                r"Total FGMRES iters:\s*(\d+)",
            ]
        else:
            patterns = [
                r"Total FGMRES iters:\s*(\d+)",
                r"Total iterations:\s*(\d+)",
                r"Mixed-precision BiCGStab:\s*(\d+)\s+fine iterations",
            ]
        for pattern in patterns:
            values = [int(value) for value in _re.findall(pattern, text)]
            if values:
                return values
        return []

    _outer_mode = str(getattr(args, "outer", "fgmres")).lower()
    _num_primary_solves = max(1, int(args.warmup) + int(args.repeat))
    _all_outer_iters = _outer_iters(_native_delta, _outer_mode)
    # Tuning-candidate logs precede the primary solves; keep only the last
    # warmup+repeat entries so iterations_per_solve has exactly the measured
    # solve list (and never sums tuning candidates).
    _primary_outer_iters = (
        _all_outer_iters[-_num_primary_solves:]
        if len(_all_outer_iters) > _num_primary_solves
        else _all_outer_iters)
    _primary_fgmres_iters = (
        sum(_primary_outer_iters) if _primary_outer_iters
        else _fgmres_iters(_native_delta))
    _primary_timed_iters = (
        _primary_outer_iters[-int(args.repeat):]
        if _primary_outer_iters and int(args.repeat) > 0
        else _primary_outer_iters)
    _primary_iterations = (
        int(median(_primary_timed_iters)) if _primary_timed_iters else None)
    if _primary_iterations is None and _primary_fgmres_iters > 0:
        _primary_iterations = int(round(
            _primary_fgmres_iters / _num_primary_solves))
    _mrhs_log_pos = _native_log_size()

    parity_shape = (*local_lattice[:3], local_lattice[3] // 2)
    kappa = 1.0 / (2.0 * args.mass + 8.0)
    # solution_np is also the independent-residual input; always materialize
    # it.  --skip-solution-output skips only the HDF5 publish.
    solution_np = solution.detach().cpu().numpy().reshape(
        2, 12, *parity_shape)
    if bool(getattr(args, "skip_solution_output", False)):
        solution_io_record = None
    else:
        # Publish the solution before the independent residual: the residual
        # materializes one Clover parity on the host and can exhaust a tight
        # per-node memory cap (L48 8-rank), and losing an already converged
        # solution to that bookkeeping would be the worst failure mode.
        solution_io_record = _native_publish_solution(
            args, rank, local_lattice, starts=starts, coordinate=coordinate,
            comm=comm, solution_np=solution_np, mpi_size=size,
            backend="cuda", solver="applyCloverMultigridQcu", kappa=kappa)
    # Keep the report schema identical to the Torch/KUPL paths: a list of
    # per-source I/O records (CUDA currently publishes one source).
    solution_io = [solution_io_record] if solution_io_record else []

    residual_started = time.perf_counter()
    if args.skip_independent_residual:
        residual = None
        converged = True
        status = "PASS"
        acceptance = float(args.atol)
        residual_source = "native solve only; independent check skipped"
    else:
        source_np_result = source.detach().cpu().numpy().reshape(
            2, 12, *parity_shape)
        gauge_np_result = gauge.detach().cpu().numpy()
        residual = distributed_relative_residual_streaming(
            solution_np, source_np_result, gauge_np_result,
            lambda target: (
                clover_even if target == 0 else clover_odd
            ).detach().cpu().numpy(), kappa,
            comm, coordinate, args.grid,
            phase=(boundary_phase if boundary_phase != (1, 1, 1, 1)
                   else None))
        accept_atol = float(
            getattr(args, "acceptance_atol", None) or args.atol)
        converged, status, acceptance = convergence_status(
            residual, accept_atol, dtype=numpy_dtype)
        residual_source = (
            "independent distributed NumPy Wilson-Clover reconstruction "
            "with MPI halo exchange")
    residual_seconds = time.perf_counter() - residual_started
    residual_seconds = float(comm.allreduce(residual_seconds, op=MPI.MAX))

    # P1 MRHS: publish/solve/verify the remaining sources on the same
    # hierarchy.  The primary source above keeps the historical single-source
    # schema; extras are accumulated into "sources" (index 0 = primary).
    mrhs_rows: list[dict] = []
    if num_src > 1:
        import copy as _copy
        _clover_host: dict[int, np.ndarray] = {}

        def _clover_host_for(target):
            key = int(target)
            if key not in _clover_host:
                tensor = clover_even if key == 0 else clover_odd
                _clover_host[key] = tensor.detach().cpu().numpy()
            return _clover_host[key]

        _accept_mrhs = float(
            getattr(args, "acceptance_atol", None) or args.atol)
        _gauge_host = (None if args.skip_independent_residual
                       else gauge.detach().cpu().numpy())
        _warm_mrhs = bool(getattr(args, "mrhs_warm", False))
        _previous_solution = solution.clone() if _warm_mrhs else None
        for _index, _src_t in enumerate(source_extra_t, start=1):
            if precomputed_solutions is not None:
                solution.copy_(precomputed_solutions[_index])
                _seconds = float(block_seconds)
            elif _warm_mrhs:
                # P5 experiment: seed the next source with the previous
                # solution (params[_MG_USE_INIT_GUESS_]=1).  The native MG
                # refreshes that flag from params at call time, so no
                # transaction rebuild is needed.
                solution.copy_(_previous_solution)
                runtime.params[define._MG_USE_INIT_GUESS_] = 1
                _seconds, _ = solve_once(_src_t, keep_guess=True)
                runtime.params[define._MG_USE_INIT_GUESS_] = 0
            else:
                _seconds, _ = solve_once(_src_t)
            _sol_np = solution.detach().cpu().numpy().reshape(
                2, 12, *parity_shape)
            _args_i = _copy.copy(args)
            if args.output:
                _out = Path(args.output).expanduser()
                _args_i.output = str(_out.with_name(
                    f"{_out.stem}.src{_index}{_out.suffix}"))
            _io = _native_publish_solution(
                _args_i, rank, local_lattice, starts=starts,
                coordinate=coordinate, comm=comm, solution_np=_sol_np,
                mpi_size=size, backend="cuda",
                solver="applyCloverMultigridQcu", kappa=kappa)
            if _gauge_host is None:
                _res, _conv, _stat, _acc = None, True, "PASS", _accept_mrhs
            else:
                _res = distributed_relative_residual_streaming(
                    _sol_np,
                    source_extra_np[_index - 1].reshape(
                        2, 12, *parity_shape),
                    _gauge_host,
                    _clover_host_for, kappa, comm, coordinate, args.grid,
                    phase=(boundary_phase
                           if boundary_phase != (1, 1, 1, 1) else None))
                _conv, _stat, _acc = convergence_status(
                    _res, _accept_mrhs, dtype=numpy_dtype)
            _extra_iters = None
            try:
                with _native_log.open("r", encoding="utf-8",
                                      errors="replace") as _fh:
                    _fh.seek(_mrhs_log_pos)
                    _extra_iters = _fgmres_iters(_fh.read())
                _mrhs_log_pos = _native_log_size()
            except OSError:
                _extra_iters = None
            mrhs_rows.append({
                "index": _index,
                "wall_seconds": _seconds,
                "final_true_residual": _res,
                "residual_acceptance": _acc,
                "converged": bool(_conv),
                "status": _stat,
                "fgmres_iterations": _extra_iters,
                "solution_io": [_io] if _io else [],
            })
            if _warm_mrhs:
                _previous_solution.copy_(solution)
        del _clover_host, _gauge_host
        for _row in mrhs_rows:
            solution_io.extend(_row["solution_io"])
    mrhs_rows.insert(0, {
        "index": 0,
        "wall_seconds": solve_seconds,
        "final_true_residual": residual,
        "residual_acceptance": acceptance,
        "fgmres_iterations": _primary_fgmres_iters,
        "converged": bool(converged),
        "status": status,
        "solution_io": [solution_io_record] if solution_io_record else [],
    })

    local_record = {
        "rank": rank,
        "coordinate": list(coordinate),
        "gpu": device_index,
        "gpu_name": torch.cuda.get_device_name(device_index),
        "local_lattice": list(local_lattice),
        "local_starts": list(starts),
        "solve_seconds": local_solve_seconds,
        "steady_seconds": steady_local_seconds,
        "steady_mad_seconds": float(median(
            abs(value - local_solve_seconds)
            for value in steady_local_seconds)),
        "warmup_seconds": warmup_local_seconds,
        "affinity_cpus": _affinity(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    records = comm.gather(local_record, root=0)
    _mrhs_failed = (any(row["status"] == "FAIL" for row in mrhs_rows)
                    if num_src > 1 else False)
    failed = int(comm.allreduce(
        int(status == "FAIL" or _mrhs_failed), op=MPI.MAX))
    final_status = "FAIL" if failed else status
    report = {
        "status": final_status,
        "backend": "cuda",
        "solver": "applyCloverMultigridQcu",
        "lattice": list(args.lat),
        "grid": list(args.grid),
        "mpi_size": size,
        "dtype": args.dtype,
        "mass": args.mass,
        "kappa": kappa,
        "csw": args.csw,
        "atol": args.atol,
        "boundary_phase": list(boundary_phase),
        "outer": args.outer,
        "smoother": args.smoother,
        "stout": {
            "nstep": int(args.stout_nstep),
            "rho": float(args.stout_rho),
            "dir_ignore": int(args.stout_dir_ignore),
            "staple_convention": "quda",
            "already_applied": bool(getattr(
                args, "stout_already_applied", False)),
        },
        "coarse_pair": coarse_pair if use_coarse else None,
        "mu_pre": args.mu_pre,
        "mu_post": args.mu_post,
        "init_guess": (str(Path(args.init_guess).expanduser())
                       if getattr(args, "init_guess", None) else None),
        "two_stage": bool(getattr(args, "two_stage", False)),
        "two_stage_atol": (float(getattr(args, "two_stage_atol", 0.0))
                           if getattr(args, "two_stage", False) else None),
        "two_stage_mu_post": (int(getattr(args, "two_stage_mu_post", 0))
                              if getattr(args, "two_stage", False) else None),
        "two_stage_seconds": two_stage_seconds,
        "mrhs_warm": bool(getattr(args, "mrhs_warm", False)),
        "fgmres_iterations_total": (
            _primary_fgmres_iters
            + sum((row.get("fgmres_iterations") or 0)
                  for row in mrhs_rows if row.get("index") != 0)),
        # Per-solve outer iteration count (median of the timed samples) and
        # the full warmup+repeat list.  Covers both FGMRES ('Total FGMRES
        # iters') and the BiCGStab MG outer ('Total iterations'); the old
        # fgmres_iterations_total is the sum over all solves and is kept for
        # backward compatibility.
        "iterations": _primary_iterations,
        "iterations_per_solve": _primary_outer_iters,
        "final_iterations": (
            _primary_outer_iters[-1] if _primary_outer_iters else None),
        "iterations_total": (
            sum(_primary_outer_iters) if _primary_outer_iters else None),
        "iterations_source": (
            "native log: Total FGMRES iters / Total iterations per solve"),
        "block_solver": bool(precomputed_solutions is not None),
        "block_reliable_update": (
            int(getattr(args, "block_reliable_update", 20))
            if precomputed_solutions is not None else None),
        "block_blocks": (int(block_outcome["blocks"])
                         if block_outcome is not None else None),
        "block_iterations": (list(block_outcome["iterations"])
                             if block_outcome is not None else None),
        "block_true_norm": (list(block_outcome["true_norm"])
                            if block_outcome is not None else None),
        "block_thresholds": (list(block_outcome["thresholds"])
                             if block_outcome is not None else None),
        "block_seconds": block_seconds,
        "residual_only": bool(getattr(args, "residual_only", False)),
        "tuning": tune_payload,
        "verify_status": verify_status,
        "levels": args.levels if use_coarse else 1,
        "dof": list(args.dof),
        "mg_grid": list(args.mg_grid),
        "restart": args.restart,
        "coarse_cache": args.coarse_cache,
        "in_run_setup": in_run_stats,
        "wall_seconds": solve_seconds,
        "second_source": second_source,
        "second_solve_seconds": second_solve_seconds,
        "wall_seconds_samples": steady_seconds,
        "wall_seconds_mad": solve_mad_seconds,
        "warmup_seconds": warmup_seconds,
        "warmup_runs": int(args.warmup),
        "timed_samples": int(args.repeat),
        "residual_seconds": residual_seconds,
        "final_true_residual": residual,
        "residual_acceptance": acceptance,
        "preconditioner_gate_events": _gate_events,
        "preconditioner_gate_disabled": bool(_gate_events),
        "atol_relaxed_by_dtype_floor": acceptance_relaxed(
            residual, float(getattr(args, "acceptance_atol", None)
                            or args.atol), dtype=numpy_dtype),
        "residual_source": residual_source,
        "converged": converged and final_status != "FAIL",
        "solution_io": solution_io,
        "sources": mrhs_rows if num_src > 1 else None,
        "ranks": records,
    }
    if rank == 0:
        report = json_safe(report, omit_none=True)
        write_json(args.report, report, omit_none=True)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if final_status != "FAIL" else 1


def _torch_device(args, comm: MPI.Comm):
    import pyqcu.cann as _torch

    requested = str(args.torch_device)
    on_dcu_partition = os.environ.get("SLURM_JOB_PARTITION") == "kshdnormal"
    if requested == "cpu" and on_dcu_partition:
        raise RuntimeError(
            "refusing a CPU-only Torch solve on the kshdnormal DCU partition")
    if requested == "cpu":
        return _torch.device("cpu"), None
    if not _torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("Torch CUDA requested, but CUDA is unavailable")
        if on_dcu_partition:
            raise RuntimeError(
                "refusing CPU fallback for a Torch solve on the DCU partition")
        return _torch.device("cpu"), None
    local_rank = _cuda_local_rank(comm)
    visible = int(_torch.cuda.device_count())
    if local_rank >= visible:
        raise RuntimeError(
            f"MPI local rank {local_rank} has no private CUDA device "
            f"(visible={visible})")
    _torch.cuda.set_device(local_rank)
    return _torch.device(f"cuda:{local_rank}"), local_rank


def _collective_call(comm: MPI.Comm, label: str, function):
    """Run one rank-local phase, then fail uniformly if any rank failed.

    Callers must complete all failure-prone local I/O, validation and tensor
    preparation before invoking any MPI operation.  If ``function`` enters
    MPI, that must happen only after a previous ``_collective_call`` has
    established that every rank is ready; otherwise one rank can still block
    in a mismatched send/receive or reduction.
    """
    rank = int(comm.Get_rank())
    try:
        result = function()
        local_failure = None
    except Exception as exc:
        result = None
        local_failure = (
            rank, type(exc).__name__, str(exc), traceback.format_exc())
    failures = [
        failure for failure in comm.allgather(local_failure)
        if failure is not None
    ]
    if failures:
        failed_rank, error_type, message, detail = failures[0]
        raise RuntimeError(
            f"{label} failed on rank {failed_rank} ({error_type}): "
            f"{message}\n{detail}") from None
    return result


def _publish_rename_or_raise(partial: Path, output: Path, comm, rank: int) -> None:
    """Rename the staged file on rank 0 and release every other rank.

    A rename failure used to raise on rank 0 while the other ranks blocked
    in the following barrier.  The error text is now allgathered so every
    rank raises the same exception.
    """
    error = None
    if rank == 0:
        try:
            os.replace(partial, output)
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
            try:
                partial.unlink()
            except OSError:
                pass
    if comm is None:
        if error:
            raise RuntimeError(f"publishing {output} failed: {error}")
        return
    errors = comm.allgather(error)
    first_error = next((text for text in errors if text), None)
    if first_error:
        raise RuntimeError(f"publishing {output} failed: {first_error}")


def _native_publish_solution(
        args, rank: int, local_lattice: Sequence[int], *,
        starts: Sequence[int], coordinate: Sequence[int], comm,
        solution_np, mpi_size: int, backend: str, solver: str,
        kappa: float) -> None:
    """Atomically publish a native solution, slab by slab when possible.

    ``solution_np`` is the rank-local parity-compact block
    ``[2, 12, X, Y, Z, T/2]``.  With an MPI-enabled h5py every rank expands
    its own block to the full local field and writes that slab through the
    ``mpio`` driver; rank 0 renames the ``.partial`` file after a barrier.
    A non-MPI h5py falls back to the historical ``gather_solution`` path.

    Returns the I/O evidence for the report (``None`` without ``--output``):
    wall seconds on every rank, byte count on rank 0 (the only rank that can
    stat the published name).
    """
    import h5py
    import torch
    from pyqcu import tools

    if not args.output:
        return None
    started = time.perf_counter()
    numpy_dtype = np.dtype(
        np.complex64 if args.dtype == "c64" else np.complex128)
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    metadata = {
        "backend": backend,
        "solver": solver,
        "mass": args.mass,
        "kappa": kappa,
        "csw": args.csw,
        "atol": args.atol,
        "lattice": list(args.lat),
        "grid": list(args.grid),
        "mpi_size": mpi_size,
        "layout": "[spin,color,x,y,z,t]",
    }
    attributes = {"format": "pyqcu.simple.v1", "source_path": str(partial)}
    attributes.update(metadata)
    parallel = bool(int(mpi_size) > 1 and h5py.get_config().mpi and comm)
    try:
        if parallel:
            compact = np.ascontiguousarray(
                solution_np.reshape(2, 4, 3, *solution_np.shape[2:]))
            local_full = tools.poooxyzt2oooxyzt(
                torch.from_numpy(compact)).numpy()
            # Chunk aligned to one (spin,color) plane of this rank's slab.
            # A contiguous dataset makes a t-split slab strided in the file
            # (t is the fastest axis) and MPI-IO then needs ~2 min for
            # 170 MB, while an x/y/z slab is contiguous (~3 s).  With
            # slab-aligned chunks every rank writes whole, disjoint chunks
            # for every decomposition; the on-disk data and layout are
            # unchanged.  h5py's *auto* chunking is still avoided: it can
            # straddle slab boundaries.
            local_shape = tuple(int(value) for value in local_lattice)
            with h5py.File(partial, "w", driver="mpio",
                           comm=comm) as handle:
                dataset = handle.create_dataset(
                    "data", shape=(4, 3, *args.lat),
                    dtype=numpy_dtype, chunks=(1, 1, *local_shape))
                dataset[(slice(None), slice(None), *(
                    slice(int(starts[axis]),
                          int(starts[axis]) + local_lattice[axis])
                    for axis in range(4)))] = local_full.astype(
                        numpy_dtype, copy=False)
                for key, value in attributes.items():
                    if value is not None:
                        handle.attrs[key] = value
            comm.Barrier()
            _publish_rename_or_raise(partial, output, comm, rank)
            return {
                "writer": "mpio",
                "path": str(output),
                "seconds": round(time.perf_counter() - started, 6),
                "bytes": int(output.stat().st_size) if rank == 0 else None,
            }
        from pyqcu.testing.simple.kupl_residual import gather_solution
        solution_full = gather_solution(
            solution_np, args.lat, args.grid, starts, comm)
        if rank == 0:
            write_h5(partial, solution_full, metadata=metadata)
        _publish_rename_or_raise(partial, output, comm, rank)
        return {
            "writer": "gather",
            "path": str(output),
            "seconds": round(time.perf_counter() - started, 6),
            "bytes": int(output.stat().st_size) if rank == 0 else None,
        }
    except BaseException:
        if rank == 0:
            try:
                partial.unlink()
            except OSError:
                pass
        raise


def _torch_publish_solution(
        args, rank: int, local_lattice: Sequence[int], *,
        mpi_size: int, torch_num_threads: int, kappa: float,
        local_solution, coordinate, comm,
        source_index: int | None = None) -> None:
    """Atomically publish the Torch solution, slab by slab when possible.

    With ``h5py`` built against MPI and more than one rank, every rank writes
    its own slab into the ``.partial`` file through the ``mpio`` driver and
    rank 0 renames it after a barrier.  That removes the whole-solution gather
    (L32 c128 ~1.6 GB, L48 ~4 GB on rank 0).  A non-MPI ``h5py`` falls back to
    the historical gather-on-rank-0 path.

    Returns the I/O evidence for the report: wall seconds on every rank and the
    published byte count on rank 0.
    """
    import h5py

    started = time.perf_counter()
    numpy_dtype = np.dtype(
        np.complex64 if args.dtype == "c64" else np.complex128)
    output = Path(args.output).expanduser()
    if source_index is not None:
        output = output.with_name(
            f"{output.stem}.src{source_index + 1}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    metadata = {
        "backend": "torch",
        "solver": "LegacyMultigrid",
        "mass": args.mass,
        "kappa": kappa,
        "csw": args.csw,
        "atol": args.atol,
        "lattice": list(args.lat),
        "grid": list(args.grid),
        "mpi_size": mpi_size,
        "torch_num_threads": torch_num_threads,
        "warmup_runs": args.warmup,
        "timed_samples": args.repeat,
        "num_src": int(getattr(args, "num_src", 1)),
        "source": (None if source_index is None else source_index + 1),
        "layout": "[spin,color,x,y,z,t]",
    }
    attributes = {"format": "pyqcu.simple.v1", "source_path": str(partial)}
    attributes.update(metadata)
    parallel = bool(int(mpi_size) > 1 and h5py.get_config().mpi and comm)
    try:
        if parallel:
            # Chunk aligned to one (spin,color) plane of this rank's slab.
            # A contiguous dataset makes a t-split slab strided in the file
            # (t is the fastest axis) and MPI-IO then needs ~2 min for
            # 170 MB, while an x/y/z slab is contiguous (~3 s).  With
            # slab-aligned chunks every rank writes whole, disjoint chunks
            # for every decomposition; the on-disk data and layout are
            # unchanged.  h5py's *auto* chunking is still avoided: it can
            # straddle slab boundaries.
            local_shape = tuple(int(value) for value in local_lattice)
            with h5py.File(partial, "w", driver="mpio",
                           comm=comm) as handle:
                dataset = handle.create_dataset(
                    "data", shape=(4, 3, *args.lat),
                    dtype=numpy_dtype, chunks=(1, 1, *local_shape))
                starts = tuple(
                    int(coordinate[axis]) * local_lattice[axis]
                    for axis in range(4))
                dataset[(slice(None), slice(None), *(
                    slice(starts[axis],
                          starts[axis] + local_lattice[axis])
                    for axis in range(4)))] = local_solution
                for key, value in attributes.items():
                    if value is not None:
                        handle.attrs[key] = value
            comm.Barrier()
            _publish_rename_or_raise(partial, output, comm, rank)
            return {
                "writer": "mpio",
                "path": str(output),
                "seconds": round(time.perf_counter() - started, 6),
                "bytes": int(output.stat().st_size) if rank == 0 else None,
            }
        parts = comm.gather(
            (tuple(coordinate), local_solution), root=0)
        if rank == 0:
            solution_full = np.zeros(
                (4, 3, *args.lat), dtype=numpy_dtype)
            for part_coordinate, part in parts:
                part_starts = tuple(
                    int(part_coordinate[axis]) * local_lattice[axis]
                    for axis in range(4))
                selection = (slice(None), slice(None), *(
                    slice(part_starts[axis],
                          part_starts[axis] + local_lattice[axis])
                    for axis in range(4)))
                solution_full[selection] = part
            write_h5(partial, solution_full, metadata=metadata)
        _publish_rename_or_raise(partial, output, comm, rank)
        return {
            "writer": "gather",
            "path": str(output),
            "seconds": round(time.perf_counter() - started, 6),
            "bytes": int(output.stat().st_size) if rank == 0 else None,
        }
    except BaseException:
        if rank == 0:
            try:
                partial.unlink()
            except OSError:
                pass
        raise


def _torch_hierarchy_extents(
        local_lattice: Sequence[int], max_level: int, min_size: int,
        mg_grid: Sequence[int]) -> tuple[int, list[list[int]]]:
    """Mirror Legacy's level construction before loading coarse assets."""
    local = [int(value) for value in local_lattice]
    block = [int(value) for value in mg_grid]
    if len(local) != 4 or len(block) != 4 or any(value <= 0 for value in block):
        raise ValueError("local_lattice and mg_grid must contain four positive integers")
    effective_min_size = min(max(2, int(min_size)), min(local))
    current = list(local)
    extents: list[list[int]] = []
    while (len(extents) < int(max_level) and
           all(value >= effective_min_size for value in current)):
        extents.append(list(current))
        current = [current[axis] // block[axis] for axis in range(4)]
    if not extents:
        raise ValueError(
            f"local lattice {tuple(local)} cannot construct a Torch level")
    return effective_min_size, extents


def _median_mad(values: Sequence[float]) -> tuple[float, float]:
    samples = np.asarray(values, dtype=np.float64)
    median = float(np.median(samples))
    mad = float(np.median(np.abs(samples - median)))
    return median, mad


def _torch_solution_parity(
        solution, local_lattice: Sequence[int]) -> np.ndarray:
    """Extract the canonical parity field without entering MPI."""
    solution_local = solution.reshape(
        4, 3, *local_lattice).detach().cpu().numpy()
    parity_shape = (*local_lattice[:3], local_lattice[3] // 2)
    return canonical_fermion(solution_local).reshape(
        2, 12, *parity_shape)


def _torch_true_residual(
        solution, source_parity: np.ndarray, gauge_parity: np.ndarray,
        clover_parity: np.ndarray, kappa: float, comm: MPI.Comm,
        coordinate: Sequence[int], process_grid: Sequence[int],
        local_lattice: Sequence[int],
        solution_parity: np.ndarray | None = None,
        phase: Sequence[int] | None = None) -> float:
    """Evaluate the rank-local solution with an independent NumPy operator."""
    from pyqcu.testing.simple.kupl_residual import (
        distributed_relative_residual,
    )

    if solution_parity is None:
        solution_parity = _torch_solution_parity(solution, local_lattice)
    return distributed_relative_residual(
        solution_parity, source_parity, gauge_parity,
        clover_parity[0], clover_parity[1], kappa, comm,
        tuple(coordinate), tuple(process_grid),
        phase=(tuple(int(v) for v in phase) if phase is not None else None))


def _run_torch(args, comm: MPI.Comm) -> int:
    import pyqcu.cann as _torch
    from pyqcu import tools
    from pyqcu.torch import dslash
    from pyqcu.torch.solver._legacy_multigrid import LegacyMultigrid

    boundary_phase = _run_kupl_phase(args)
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    selected_grid = tuple(int(value) for value in args.grid)
    os.environ["PYQCU_PROCESS_GRID"] = ",".join(
        str(value) for value in selected_grid)
    setup_started = time.perf_counter()

    def initialize_runtime():
        expected_grid = tuple(int(value) for value in tools.give_grid_size())
        if selected_grid != expected_grid:
            raise ValueError(
                "Torch MPI process-grid environment does not match the worker "
                f"grid: expected={expected_grid}, selected={selected_grid}")
        local_device, local_device_index = _torch_device(args, comm)
        if local_device_index is None:
            _torch.set_num_threads(args.omp_threads)
        local_lattice, starts, coordinate = local_geometry(
            args.lat, args.grid, rank)
        return (
            local_device, local_device_index, local_lattice, starts,
            coordinate, _torch.get_num_threads())

    (device, device_index, local_lattice, starts, coordinate,
     torch_num_threads) = _collective_call(
         comm, "Torch runtime initialization", initialize_runtime)
    tensor_dtype = _torch.complex64 if args.dtype == "c64" else _torch.complex128
    real_dtype = _torch.float32 if args.dtype == "c64" else _torch.float64
    numpy_dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)

    num_src = int(getattr(args, "num_src", 1))
    if num_src < 1:
        raise ValueError(f"--num-src must be >= 1, got {num_src}")

    def _read_source_batch():
        """Return the B rank-local source fields for this rank.

        ``--num-src 1`` keeps the historical single-file path.  A batch source
        is HDF5 ``data`` with shape ``[B, 4, 3, x, y, z, t]``; every RHS is cut
        with the same rank slab as the gauge, so all ranks read a consistent
        partition and the solves share one gauge/Clover/hierarchy setup.
        """
        if num_src == 1:
            full, _, _ = read_source(args.source, args.lat, numpy_dtype)
            return [slice_last4(full, starts, local_lattice)]
        source_path = Path(args.source).expanduser()
        if source_path.suffix.lower() not in (".h5", ".hdf5"):
            raise ValueError(
                "--num-src > 1 requires an HDF5 source with a leading batch "
                f"axis [B,4,3,x,y,z,t]; got {source_path.name}")
        import h5py
        spatial = tuple(
            slice(int(starts[axis]), int(starts[axis] + local_lattice[axis]))
            for axis in range(4))
        from pyqcu.testing.simple.mpi._distributed_mg_cache import (
            _drop_file_cache,
        )
        with h5py.File(source_path, "r") as handle:
            data = handle["data"]
            if data.ndim != 7 or int(data.shape[0]) < num_src:
                raise ValueError(
                    f"batch source data must be [B,4,3,x,y,z,t] with B >= "
                    f"{num_src}, got {tuple(data.shape)}")
            batch = np.ascontiguousarray(
                data[(slice(0, num_src), slice(None), slice(None), *spatial)],
                dtype=numpy_dtype)
        _drop_file_cache(source_path)
        return [np.ascontiguousarray(batch[index])
                for index in range(num_src)]

    def prepare_fields():
        gauge_full, _, _ = read_gauge(args.gauge, args.lat, numpy_dtype)
        source_locals = _read_source_batch()
        gauge_local = slice_last4(gauge_full, starts, local_lattice)
        gauge_tensor = _torch.as_tensor(
            gauge_local, dtype=tensor_dtype, device=device)
        sources = [
            _torch.as_tensor(value, dtype=tensor_dtype, device=device)
            for value in source_locals]
        kappa_tensor = _torch.tensor(
            [1.0 / (2.0 * args.mass + 8.0)], dtype=real_dtype,
            device=device)
        u_0 = _torch.tensor([1.0], dtype=real_dtype, device=device)
        kappa = float(kappa_tensor.item())
        source_parities = None
        gauge_parity = None
        if not args.skip_independent_residual:
            parity_shape = (*local_lattice[:3], local_lattice[3] // 2)
            source_parities = [
                canonical_fermion(value).reshape(2, 12, *parity_shape)
                for value in source_locals]
            gauge_parity = canonical_gauge(gauge_local)
        return (gauge_tensor, sources, kappa_tensor, u_0, kappa,
                source_parities, gauge_parity)

    (gauge, sources, kappa_tensor, u_0, kappa, source_parities,
     gauge_parity) = _collective_call(
         comm, "Torch local field setup", prepare_fields)
    clover = dslash.make_clover(
        gauge, kappa=kappa_tensor, u_0=u_0,
        support_parallel=True, verbose=False, csw=args.csw)

    def prepare_clover_parity():
        if args.skip_independent_residual:
            return None
        clover_onsite = dslash.add_I(clover)
        return tools.oooxyzt2poooxyzt(
            clover_onsite.reshape(12, 12, *local_lattice)
        ).detach().cpu().numpy()

    clover_parity = _collective_call(
        comm, "Torch local Clover parity setup", prepare_clover_parity)

    def hierarchy_layout():
        effective_min_size, level_extents = _torch_hierarchy_extents(
            local_lattice, args.levels, args.min_size, args.mg_grid)
        actual_levels = len(level_extents)
        return (
            effective_min_size, level_extents, actual_levels,
            actual_levels > 1 and args.restart != 0)

    (effective_min_size, level_extents, actual_levels,
     use_coarse) = _collective_call(
         comm, "Torch hierarchy validation", hierarchy_layout)

    solver = None

    def construct_solver():
        nonlocal solver
        coarse_assets = []
        provided_caches = False
        if use_coarse:
            cache_paths = [args.coarse_cache, *args.coarse_cache_level]
            # Torch parity LegacyMultigrid builds its own lazy R S P hierarchy
            # when no coarse cache is supplied (2026-12-18 tune support).  Only
            # enter the cached-asset path when the caller actually provided a
            # cache path; the legacy support_parity=True hierarchy rejects
            # cached native 33-tensor assets by design.
            provided_caches = bool(any(cache_paths))
        if provided_caches:
            if len(cache_paths) < actual_levels - 1:
                raise ValueError(
                    f"levels={actual_levels} requires {actual_levels - 1} "
                    f"coarse caches, got {len(cache_paths)}")
            coarse_local = [
                int(local_lattice[0]), int(local_lattice[1]),
                int(local_lattice[2]), int(local_lattice[3]) // 2]
            coarse_starts = [
                int(starts[0]), int(starts[1]), int(starts[2]),
                int(starts[3]) // 2]
            for level_index, cache_path in enumerate(
                    cache_paths[:actual_levels - 1], start=1):
                if not cache_path:
                    raise ValueError(
                        f"Torch multigrid level {level_index} requires a cache")
                coarse_local = [
                    coarse_local[axis] // args.mg_grid[axis]
                    for axis in range(4)]
                coarse_starts = [
                    coarse_starts[axis] // args.mg_grid[axis]
                    for axis in range(4)]
                values = load_coarse_assets(
                    cache_path, numpy_dtype, starts=tuple(coarse_starts),
                    local_shape=tuple(coarse_local))
                coarse_assets.append({
                    name: _torch.as_tensor(
                        value, dtype=tensor_dtype, device=device)
                    for name, value in zip(
                        ("lonv", "hnn", "hdg", "sit"), values)
                })
        solver = LegacyMultigrid(
            dtype_list=[tensor_dtype] * actual_levels,
            device_list=[device] * actual_levels,
            U=gauge,
            clover_term=clover,
            kappa=kappa_tensor,
            u_0=u_0,
            max_level=actual_levels,
            min_size=effective_min_size,
            mg_grid_size=list(args.mg_grid),
            dof_list=list(args.dof[:actual_levels]),
            tol=args.atol,
            max_iter=args.max_iter,
            num_restart=args.restart,
            root=0,
            support_parity=True,
            verbose=bool(args.verbose),
            seed=args.seed,
            coarse_assets=(coarse_assets if coarse_assets else None),
            coarse_tol=args.atol * args.coarse_tol_factor,
            coarse_max_iter=args.coarse_max_iter,
            deflate=use_coarse,
            process_grid=selected_grid,
            outer_solver=(
                "ca-gcr" if str(getattr(args, "outer", "fgmres")) == "ca-gcr"
                else "bicgstab"),
            boundary_phase=tuple(int(v) for v in boundary_phase),
        )
        return solver

    try:
        _collective_call(comm, "Torch solver construction", construct_solver)
        assert solver is not None
        solver.setup()

        def synchronize_setup():
            if device_index is not None:
                _torch.cuda.synchronize(device)

        _collective_call(comm, "Torch hierarchy device sync", synchronize_setup)
        comm.Barrier()
        setup_seconds = float(comm.allreduce(
            time.perf_counter() - setup_started, op=MPI.MAX))

        def solve_once(label: str, source_index: int = 0):
            def synchronize_before_solve():
                if device_index is not None:
                    _torch.cuda.synchronize(device)

            _collective_call(
                comm, f"{label} device preflight", synchronize_before_solve)
            comm.Barrier()
            started = time.perf_counter()

            def execute():
                result = solver.solve(sources[source_index])
                if device_index is not None:
                    _torch.cuda.synchronize(device)
                return result

            result = _collective_call(comm, label, execute)
            local_seconds = time.perf_counter() - started
            finite_local = bool(_torch.isfinite(result).all().item())
            finite = bool(comm.allreduce(int(finite_local), op=MPI.MIN))
            stop_reasons = comm.allgather(
                solver.last_solve_report.get("stop_reason"))
            iterations = comm.allgather(
                int(solver.last_solve_report.get("iterations", 0)))
            if len(set(stop_reasons)) != 1 or len(set(iterations)) != 1:
                raise RuntimeError(
                    "Torch ranks diverged in solve control flow: "
                    f"stop_reasons={stop_reasons}, iterations={iterations}")
            stop_reason = stop_reasons[0]
            native_ok = finite and stop_reason in (
                "full_residual", "native_tolerance")
            if not native_ok:
                raise RuntimeError(
                    f"{label} did not converge: finite={finite}, "
                    f"stop_reason={stop_reason}, iterations={iterations[0]}")
            utility = float(comm.allreduce(local_seconds, op=MPI.MAX))
            return result, utility, stop_reason, iterations[0]

        for warmup_index in range(args.warmup):
            for source_index in range(num_src):
                solve_once(
                    f"Torch warmup {warmup_index + 1} source "
                    f"{source_index + 1}", source_index)

        timed_samples = []
        solutions = [None] * num_src
        for sample_index in range(args.repeat):
            for source_index in range(num_src):
                solution, solve_seconds, stop_reason, iterations = solve_once(
                    f"Torch timed solve {sample_index + 1} source "
                    f"{source_index + 1}", source_index)
                solutions[source_index] = solution
                if args.skip_independent_residual:
                    residual = None
                    converged = True
                    acceptance = float(args.atol)
                    residual_seconds = None
                else:
                    def prepare_residual_solution():
                        return _torch_solution_parity(
                            solution, local_lattice)

                    prepared_solution = _collective_call(
                        comm,
                        "Torch residual solution preparation "
                        f"{sample_index + 1} source {source_index + 1}",
                        prepare_residual_solution)

                    def evaluate_residual():
                        started = time.perf_counter()
                        value = _torch_true_residual(
                            solution, source_parities[source_index],
                            gauge_parity, clover_parity, kappa, comm,
                            coordinate, selected_grid, local_lattice,
                            solution_parity=prepared_solution,
                            phase=boundary_phase)
                        return value, time.perf_counter() - started

                    residual, local_residual_seconds = _collective_call(
                        comm, "Torch independent residual "
                        f"{sample_index + 1} source {source_index + 1}",
                        evaluate_residual)
                    residual_seconds = float(comm.allreduce(
                        local_residual_seconds, op=MPI.MAX))
                    accept_atol = float(
                        getattr(args, "acceptance_atol", None) or args.atol)
                    converged, residual_status, acceptance =                         convergence_status(
                            residual, accept_atol, dtype=numpy_dtype)
                    if residual_status == "FAIL":
                        raise RuntimeError(
                            f"independent residual failed on source "
                            f"{source_index + 1}: {residual:.6e} > "
                            f"{acceptance:.6e}")
                timed_samples.append({
                    "sample": sample_index + 1,
                    "source": source_index + 1,
                    "iterations": iterations,
                    "stop_reason": stop_reason,
                    "solve_seconds": solve_seconds,
                    "residual_seconds": residual_seconds,
                    "true_residual": residual,
                    "residual_acceptance": acceptance,
                    "converged": converged,
                })
        solution = solutions[-1]

        solve_median, solve_mad = _median_mad(
            [sample["solve_seconds"] for sample in timed_samples])
        residual_values = [
            sample["true_residual"] for sample in timed_samples
            if sample["true_residual"] is not None]
        residual_times = [
            sample["residual_seconds"] for sample in timed_samples
            if sample["residual_seconds"] is not None]
        residual_median = (
            _median_mad(residual_values)[0] if residual_values else None)
        residual_time_median, residual_time_mad = (
            _median_mad(residual_times) if residual_times else (None, None))
        iterations = [sample["iterations"] for sample in timed_samples]
        block_times = []
        for sample_index in range(args.repeat):
            block_times.append(sum(
                sample["solve_seconds"] for sample in timed_samples
                if sample["sample"] == sample_index + 1))
        block_median, block_mad = _median_mad(block_times)
        last_sample = max(sample["sample"] for sample in timed_samples)
        per_source = [
            {"source": sample["source"],
             "iterations": sample["iterations"],
             "true_residual": sample["true_residual"],
             "converged": sample["converged"]}
            for sample in timed_samples if sample["sample"] == last_sample]

        solution_io = []
        if not bool(getattr(args, "skip_solution_output", False)):
            for source_index, source_solution in enumerate(solutions):
                assert source_solution is not None

                def prepare_local_solution(field=source_solution):
                    return field.reshape(
                        4, 3, *local_lattice).detach().cpu().numpy()

                local_solution = _collective_call(
                    comm, "Torch local solution extraction",
                    prepare_local_solution)
                solution_io.append(_collective_call(
                    comm, "Torch HDF5 output",
                    lambda si=source_index: _torch_publish_solution(
                        args, rank, local_lattice, mpi_size=size,
                        torch_num_threads=torch_num_threads, kappa=kappa,
                        local_solution=local_solution,
                        coordinate=tuple(coordinate), comm=comm,
                        source_index=(si if num_src > 1 else None))))

        converged = all(sample["converged"] for sample in timed_samples)
        failed = int(comm.allreduce(int(not converged), op=MPI.MAX))
        status = "FAIL" if failed else "PASS"
        local_sample_times = [
            sample["solve_seconds"] for sample in timed_samples]
        local_median, local_mad = _median_mad(local_sample_times)
        local_record = {
            "rank": rank,
            "coordinate": list(coordinate),
            "device": str(device),
            "device_index": device_index,
            "local_lattice": list(local_lattice),
            "local_starts": list(starts),
            "solve_seconds_median": local_median,
            "solve_seconds_mad": local_mad,
            "affinity_cpus": _affinity(),
            "torch_num_threads": torch_num_threads,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        }
        records = comm.gather(local_record, root=0)
        solve_report = dict(solver.last_solve_report)
        report = {
            "status": status,
            "backend": "torch",
            "solver": "LegacyMultigrid",
            "lattice": list(args.lat),
            "grid": list(args.grid),
            "mpi_size": size,
            "topology": {
                "policy": "one Python process per MPI rank",
                "device_type": device.type,
                "torch_num_threads": torch_num_threads,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            },
            "dtype": args.dtype,
            "mass": args.mass,
            "kappa": kappa,
            "csw": args.csw,
            "atol": args.atol,
            "requested_levels": args.levels,
            "levels": actual_levels,
            "level_extents": level_extents,
            "requested_min_size": args.min_size,
            "effective_min_size": effective_min_size,
            "dof": list(args.dof[:actual_levels]),
            "mg_grid": list(args.mg_grid),
            "restart": args.restart,
            "coarse_cache": args.coarse_cache,
            "warmup_runs": args.warmup,
            "timed_samples": timed_samples,
            "setup_seconds": setup_seconds,
            "num_src": num_src,
            "per_source": per_source,
            "solution_io": solution_io,
            "iterations_min": min(iterations),
            "wall_seconds": solve_median,
            "wall_seconds_total": block_median,
            "wall_seconds_total_mad": block_mad,
            "timing_summary": {
                "solve_seconds": {
                    "samples": [sample["solve_seconds"]
                                for sample in timed_samples],
                    "median": solve_median,
                    "mad": solve_mad,
                },
                "residual_seconds": {
                    "samples": residual_times,
                    "median": residual_time_median,
                    "mad": residual_time_mad,
                },
            },
            "final_true_residual": (
                max(residual_values) if residual_values else None),
            "true_residual_median": residual_median,
            "residual_acceptance": max(
                sample["residual_acceptance"] for sample in timed_samples),
            "residual_source": (
                "independent distributed NumPy Wilson-Clover reconstruction "
                "with MPI halo exchange" if residual_values else
                "native solve only; independent check skipped"),
            "iterations": iterations[-1],
            "iterations_per_sample": iterations,
            "converged": converged and status == "PASS",
            "stop_reason": timed_samples[-1]["stop_reason"],
            "solver_report": solve_report,
            "ranks": records,
        }
        if rank == 0:
            report = json_safe(report, omit_none=True)
            write_json(args.report, report, omit_none=True)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0 if status == "PASS" else 1
    finally:
        if solver is not None:
            solver.close()


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("kupl", "cuda", "torch"),
                        required=True)
    parser.add_argument("--torch-device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--kupl-legacy-layout",
                        choices=("auto", "odd-schur", "full-site"),
                        default="auto")
    parser.add_argument("--gauge", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--mixed-coarse", action="store_true",
        help=("KUPL only: build a c128-fine/c64-coarse Legacy hierarchy "
              "(requires --levels 2; multi-rank needs a global --coarse-cache "
              "or --write-coarse-cache)."))
    parser.add_argument(
        "--skip-export-galerkin", action="store_true",
        help=("KUPL only: skip the Galerkin export self-check in the coarse "
              "builder; passed through to simple/kupl_multigrid.py"))
    parser.add_argument(
        "--second-source", choices=("none", "random"), default="none",
        help=("CUDA only: after the timed solves, issue one more solve with a "
              "deterministic random source in the same process (reuses the "
              "loaded MG hierarchy) and report second_solve_seconds."))
    parser.add_argument(
        "--num-src", type=int, default=1,
        help=("number of right-hand sides solved on one setup.  >1 requires "
              "an HDF5 source whose data has a leading batch axis "
              "[B,4,3,x,y,z,t]; Torch and KUPL worker paths share one setup, "
              "the CUDA path is fail-closed for now."))
    parser.add_argument("--lat", nargs=4, type=int, required=True)
    parser.add_argument("--grid", nargs=4, type=int, required=True)
    parser.add_argument("--mass", type=float, required=True)
    parser.add_argument("--csw", type=float, required=True)
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"),
        help=(
            "four-direction global boundary phase (x,y,z,t); each entry is "
            "+1 periodic or -1 antiperiodic.  This is the canonical spelling."
        ))
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None,
        help="QUDA-style convenience alias for --boundary-phase 1 1 1 PT")
    parser.add_argument(
        "--outer", choices=("ca-gcr", "fgmres", "bicgstab"), default="fgmres",
        help=(
            "outer Krylov solver of the multigrid entry.  Default fgmres "
            "(measured fastest: L24x64, 2 rank, MR post-smoothing).  With "
            "--levels 1 it runs the fine-only solver.  MEASURED: "
            "fgmres converges in 2 iterations where ca-gcr needs 12 "
            "(0.200 s vs 1.40 s, 1.29x faster than QUDA MG).  The standalone "
            "BiCGStab entry is mpi/qcu_bistabcg.py, not this option.\n"
            "ca-gcr and bicgstab arms: **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。"
        ))
    parser.add_argument(
        "--smoother", choices=("default", "mr", "chebyshev"),
        default="mr",
        help=(
            "inner-level smoother mode bit.  'default' keeps the historical "
            "CG smoother; 'mr' selects the QUDA-style MR smoother and "
            "'chebyshev' the Chebyshev smoother.  Both OR into the same "
            "params[_MG_USE_OUTER_MODE_] word as --outer."
        ))
    parser.add_argument(
        "--verify", action="store_true",
        help=(
            "run verifyCloverMultigridQcu on the wired hierarchy before the "
            "solve and record the status in the report (CUDA backend only)"
        ))
    parser.add_argument(
        "--mu-post", type=int, default=20,
        help=(
            "MR post-smoothing steps applied after the coarse correction "
            "inside each V-cycle (packed into the outer-mode word so the "
            "params ABI is unchanged).  Omit to keep the backend default "
            "(no post-smoothing unless PYQCU_MG_MU_POST is set)."
        ))
    parser.add_argument(
        "--mu-pre", type=int, default=0,
        help=(
            "pre-smoothing steps applied inside each V-cycle level "
            "(params[_MG_MU_PRE_]).  Omit to keep the historical default of "
            "4; --mu-pre 0 disables pre-smoothing (QUDA nu_pre=0) and is "
            "encoded as a negative slot because 0 means 'unset' in the "
            "native backend."
        ))
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument(
        "--acceptance-atol", type=float, default=None,
        help="independent true-residual acceptance; defaults to --atol. "
             "A production run can solve with a tighter --atol so the "
             "independently recomputed residual lands at or below the "
             "requested acceptance even though the recurrence stops earlier.")
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument(
        "--omp-threads", type=int,
        default=int(os.environ.get("OMP_NUM_THREADS", "1")))
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument(
        "--stout-nstep", type=int, default=0,
        help="stout smearing steps applied to the gauge before the clover term "
             "(same recipe as the QUDA benchmark; requires --levels 1 until "
             "the cache identity records the stout parameters)")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument(
        "--stout-already-applied", action="store_true",
        help="the input gauge is already stout-smeared: record the provenance "
             "(--stout-nstep/rho/dir-ignore, staple_convention=quda) but do "
             "not re-smear")
    parser.add_argument("--levels", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--dof", nargs="+", type=int, required=True)
    parser.add_argument("--mg-grid", nargs=4, type=int, required=True)
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument(
        "--coarse-max-iter", type=int, default=5,
        help="coarse-solve cap per V-cycle.  Measured on L24x64 2 rank: "
             "the GRAPH_SEG=8 segment ignored smaller caps; after the "
             "fix cap 5 cuts coarse_iters 256->160 and wall 2.475->1.973 s "
             "with the same true residual.")
    parser.add_argument("--coarse-tol-factor", type=float, default=1.0e4)
    parser.add_argument("--nv-iters", type=int, default=1)
    parser.add_argument(
        "--nv-tol", type=float, default=1.0e-2,
        help=("outer null-vector gate for the in-run hierarchy build "
              "(production caches were built with 1e-2); ignored when "
              "--coarse-cache is given"))
    parser.add_argument(
        "--nv-solve-atol", type=float, default=None,
        help=("inner S^-1 Krylov tolerance for every null-vector iteration "
              "step (argv[1]); unset keeps the C++ coupling inner atol = "
              "--nv-tol.  Ignored when --coarse-cache is given"))
    parser.add_argument(
        "--nv-smooth-steps", type=int, default=0,
        help=("smoothed-aggregation null basis: run exactly this many fixed "
              "inner Krylov steps per column (atol 0) instead of solving to "
              "a tolerance.  0 keeps the historical inverse iteration.  "
              "Ignored when --coarse-cache is given"))
    parser.add_argument(
        "--build-batch-size", type=int, default=33,
        help=("coarse-stencil batch size of the in-run hierarchy build; "
              "ignored when --coarse-cache is given"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--coarse-cache", default=None)
    parser.add_argument("--coarse-cache-level", action="append", default=[])
    parser.add_argument("--skip-independent-residual", action="store_true")
    parser.add_argument(
        "--skip-solution-output", action="store_true",
        help="do not publish solution.h5 (the solve and independent "
             "residual still run; report solution_io=[])")
    parser.add_argument(
        "--gauge-sha256", default=None,
        help="expected whole-file SHA256 of the LIME gauge.  When given, the "
             "worker verifies it fail-closed and reads only this rank's QDP "
             "slab instead of loading and checksumming the whole field on "
             "every rank.")
    parser.add_argument(
        "--two-stage", action="store_true",
        help="run one complex64 V-cycle solve on the same smeared gauge "
             "before the production complex128 solve and use its upcast "
             "solution as the initial guess (mixed-precision refinement).")
    parser.add_argument("--two-stage-atol", type=float, default=1.0e-4)
    parser.add_argument("--two-stage-mu-post", type=int, default=16)
    parser.add_argument("--two-stage-max-iter", type=int, default=2000)
    parser.add_argument(
        "--block-solver", action="store_true",
        help="P2: solve the --num-src right-hand sides jointly with a "
             "right-preconditioned block BiCGStab on one persistent MG "
             "hierarchy (CUDA, c128 only).")
    parser.add_argument("--block-reliable-update", type=int, default=20,
                        help="block BiCGStab true-residual replacement "
                             "period (0 disables; 20 is the reference "
                             "default).")
    parser.add_argument(
        "--mrhs-warm", action="store_true",
        help="P5 experiment: solve each extra --num-src source with the "
             "previous source's solution as the initial guess "
             "(params[_MG_USE_INIT_GUESS_]=1); report per-source wall and "
             "total FGMRES iterations.")
    parser.add_argument(
        "--tune-solver", action="store_true",
        help="measure outer-solver/mu_post candidates with real solves on "
             "this operator, cache the winner via pyqcu.tools.tune and use "
             "it for the reported solves (disabled by default).")
    parser.add_argument("--tune-cache", default=None)
    parser.add_argument("--tune-budget", type=float, default=600.0,
                        help="wall-clock budget for one tuning search, s")
    parser.add_argument("--tune-repeat", type=int, default=1)
    parser.add_argument("--tune-force", action="store_true",
                        help="ignore a cached row and search again")
    parser.add_argument(
        "--residual-only", action="store_true",
        help="skip the solve and only recompute the independent true "
             "residual for the solution given by --init-guess (used when the "
             "solve job saved its solution but a tight memory cap killed the "
             "residual step).")
    parser.add_argument(
        "--init-guess", default=None,
        help="HDF5 solution in the same global [4,3,x,y,z,t] layout as "
             "--output; used as the initial guess with "
             "params[_MG_USE_INIT_GUESS_]=1 (two-stage mixed-precision "
             "refinement: c64 solve first, then a c128 correction).")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    args.lat = list(validate_lattice(args.lat))
    if len(args.dof) < args.levels:
        parser.error("--dof must provide one value per requested level")
    if args.min_size < 2:
        parser.error("--min-size must be at least 2")
    if args.omp_threads < 1:
        parser.error("--omp-threads must be positive")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    # Slurm task launch on Kunshan resets RLIMIT_CORE across srun, so the
    # wrapper's `ulimit -c 0` is not enough: a DCU HSA abort writes a ~3-6 GB
    # core.<pid> in the repo root and can fill the 50 GB /public quota.
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    args = _parse_args(argv)
    from pyqcu._multigrid_warnings import warn_deprecated_outer_solver
    warn_deprecated_outer_solver(getattr(args, "outer", None),
                                 context="mpi/worker")
    comm = MPI.COMM_WORLD
    try:
        validate_rank_count(int(comm.Get_size()))
    except ValueError as exc:
        if int(comm.Get_rank()) == 0:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if int(np.prod(args.grid)) != int(comm.Get_size()):
        raise ValueError(
            f"grid {tuple(args.grid)} contains {int(np.prod(args.grid))} ranks, "
            f"MPI world has {int(comm.Get_size())}")
    local_geometry(args.lat, args.grid, int(comm.Get_rank()))
    if args.backend == "kupl":
        return _run_kupl(args, comm)
    if args.backend == "cuda":
        return _run_cuda(args, comm)
    return _run_torch(args, comm)


if __name__ == "__main__":
    exit_code = main()
    if not MPI.Is_finalized():
        MPI.Finalize()
    raise SystemExit(exit_code)
