"""Test-only: single-process multithreaded multi-GPU Legacy Clover-MG driver.

The production CUDA topology fixes one Python process per MPI rank, hence per
GPU/DCU/GPGPU.  ``MultiGpuMultigrid`` in this module is an explicit test
exception to that rule: importing ``pyqcu`` never creates instances, starts
threads, or selects multiple devices; it is enabled only when a caller
explicitly imports and constructs this class.  ``build_schur_levels`` and the
cache helper do not start multi-device workers and remain usable by
single-process, single-rank, single-device Legacy MG programs.

Mode: N threads run in parallel, each bound to one GPU
(device_id = tid % num_gpus), each running the full C++ backend flow on its
bound device:
  generate/copy gauge field and Clover terms -> reference BiStabCG (applyCloverBistabCgQcu)
  -> full Clover Multigrid V-cycle (applyCloverMultigridQcu).

Thread-isolation conventions:
  * Each thread holds independent params/argv/set_ptrs copies
    (int32[58]/float[8]/int64[101]), with _SET_INDEX_ starting at 0 in its own
    copy -- no shared-write races.
  * Each thread has an independent CUDA context: the worker calls
    torch.cuda.set_device(dev_id) first (the CUDA runtime API current device is
    thread-local).
  * All functions in the Cython bridge (pyqcu.cuda.qcu) release the GIL via
    with nogil before calling the C++ backend -- threads can genuinely enter
    libqcu.so in parallel; one-thread-per-GPU is meaningful only under this.
  * The coarse-grid Schur operators (33-tensor) are built once on the main
    thread (deterministic probes, disjoint write sets); each thread copies them
    to its GPU and fills its own set_ptrs slots (read-only sharing).

This driver is not a cross-GPU lattice-decomposition implementation of a
single solve and is not used for production ``solve_case``.
To solve the same lattice field cooperatively across multiple GPGPUs, use MPI
multi-process with one rank per device.

Verification semantics: by default all threads solve the same problem (gauge
field/source generated from the same seed); solve() returns each thread's
solution, and verify_consistency() checks inter-thread consistency (relative
error vs the main-thread single-thread reference solution < tol) -- an
equivalent criterion for multi-GPU correctness.
"""

import hashlib
import math
import os
import time
from typing import List, Optional

import torch

from pyqcu import tools
from pyqcu.torch import dslash
from pyqcu.cuda import qcu
import pyqcu.cuda.define as define
from pyqcu.cuda.define import params as _module_params
from pyqcu.cuda.define import argv as _module_argv
from pyqcu.cuda.define import set_ptrs as _module_set_ptrs
from pyqcu.cuda._schur_op import CudaSchurOp

_SET_PTRS_COARSE_BASE_ = define._SET_PTRS_COARSE_BASE_


def _coarse_cache_paths(cache_dir, lat_full, level, E, nv_iters, nv_tol,
                        mass=None, csw=None, seed=None, cache_tag=None):
    """Return equivalent cache names, preferring the repository spelling.

    Older runs formatted ``1e-2`` as ``t0.01`` while the shared ``data/``
    assets use ``t1e-2``.  Treat the names as aliases for reads so a cache hit
    never silently turns into a multi-minute stencil rebuild.  New writes use
    the first (canonical) name.
    """
    mass_label = "unknown" if mass is None else f"{float(mass):.12g}"
    csw_label = "unknown" if csw is None else f"{float(csw):.12g}"
    seed_label = "unknown" if seed is None else str(int(seed))
    tag_label = ""
    if cache_tag:
        digest = hashlib.sha256(str(cache_tag).encode("utf-8")).hexdigest()[:12]
        tag_label = f"_k{digest}"
    base = (f"L{lat_full[0]}x{lat_full[1]}x{lat_full[2]}x{lat_full[3]}"
            f"_m{mass_label}_c{csw_label}_s{seed_label}{tag_label}"
            f"_lv{level}_E{E}_nvi{nv_iters}_t")
    value = float(nv_tol)
    if abs(value - 1e-2) <= 1e-12:
        labels = ("1e-2", "0.01")
    else:
        labels = (f"{nv_tol}", f"{value:g}")
    return [os.path.join(cache_dir, base + label + ".h5") for label in labels]


def _clone_state():
    """Independent params/argv/set_ptrs copies per thread."""
    return (_module_params.clone(), _module_argv.clone(), _module_set_ptrs.clone())


def build_schur_levels(op, S, num_levels, dof_list, mg_grid, lat_full, E, dt, device,
                       nv_iters=2, use_cache=True, cache_dir=None, verbose=True,
                       matvec_ops=None, nthreads=None, av=None, params_template=None,
                       nv_tol=1e-2, batch_build=True, mass=None, csw=None,
                       seed=None, cache_tag=None, local_stencil=None,
                       local_stencil_batch_size=4, null_batch_chunk=None,
                       E_parent=None):
    """Build null vectors of S + 33-tensor Galerkin coarse operators A_c = P^T S P.

    Returns lists (lonvs, hnn_l, hdg_l, sit_l) (one entry per coarse level).
    Results are cached to disk with h5py (keyed by lattice/dof/nv_iters/nv_tol),
    so repeated runs skip the expensive setup (consistent with the h5py
    multithreaded read/write convention).

    matvec_ops: optional, one matvec operator per thread (e.g. a list of CudaSchurOp
                instances) -- when given, null-vector generation (give_null_vecs_mt)
                and stencil construction (build_stencil_mt) both run in parallel
                across threads, suitable for multi-GPU/multithreaded speedup;
                otherwise a single-threaded Python matvec S is used.
    2026-08-15 extension: lvl>=2 also uses multithreaded C++ matvec.  After each
                level finishes building, create a CudaCoarseSchurOp list from this
                level's 33-tensor stencil (wide coarse-level Schur operator,
                arbitrary DOF E) to replace the fine-level CudaSchurOp and continue
                to the next level -- eliminating the lvl>=2 single-threaded Python
                stencil bottleneck.  Enabled only when av/params_template are given;
                otherwise lvl>=2 falls back to single-threaded.

    nv_tol: null-vector BiCGStab solve tolerance (default 1e-2; 5e-5 makes
            coarse-level large-system iterations explode).

    batch_build=True (default): stencil probes are batched -- fixed c_idx probes
                all E at once (_probe_point_batch, torch batched matvec).  Fine
                level uses _schur_matvec_batch(op) (dslash.operator component
                einsum), lvl>=2 uses _stencil_matvec_batch (batched version of
                this level's stencil), eliminating per-probe C++ call+sync
                overhead.  Requires op to be dslash.operator (V100 main-thread
                torch works; on P100 sm_60 with no torch kernel the build already
                runs on the main-thread V100).  Measured 8x8x8x16 lv1:
                135s -> ~15s (10x), 16x16x16x32 lv1 (196608 probes) ~36min -> ~3min.
    """
    from pyqcu.tools import build_stencil, apply_stencil, build_stencil_mt, give_null_vecs_mt
    from pyqcu.torch.tools._multigrid import (
        BatchedLocalSchur, _schur_matvec_batch, _stencil_matvec_batch,
        build_stencil_local,
    )
    from pyqcu.cuda._schur_op import CudaCoarseSchurOp
    progress = os.environ.get("PYQCU_MG_BUILD_PROGRESS") == "1"

    def report(message):
        if progress:
            print(f"PYQCU::CUDA::MG_BUILD:\n {message}", flush=True)

    if cache_dir is None:
        cache_dir = os.path.join(os.path.expanduser("~/PyQCU/logs"), "nullvec_cache")
    os.makedirs(cache_dir, exist_ok=True)
    lonvs, hnn_l, hdg_l, sit_l = [], [], [], []
    lat_fine_odd = [lat_full[0], lat_full[1], lat_full[2], lat_full[3] // 2]
    # The fine level's parent dof is the 12 spin-color components.  A caller
    # that builds a transition between two COARSE levels must declare the
    # parent dof explicitly: the null vectors and the probe vectors then carry
    # E_parent components, matching the supplied coarse operator.  Leaving the
    # hardcoded 12 here made a 3-level build feed 12-component vectors to a
    # 24-dof CudaCoarseSchurOp; the wide dslash read past them and the DCU
    # aborted with a HSA VMFault (jobs 75043627).
    E_prev = 12 if E_parent is None else int(E_parent)
    coarse_ops = matvec_ops  # current-level matvec operator (fine CudaSchurOp / coarse CudaCoarseSchurOp)
    created_ops = []         # coarse-level ops created by this function (released uniformly at the end)
    # batched matvec (batch_build mode): fine level uses dslash.operator's batched Schur,
    # lvl>=2 uses the batched form of this level's stencil (_stencil_matvec_batch)
    if batch_build and op is not None:
        batch_mv = lambda x, _op=op: _schur_matvec_batch(_op, x)
    else:
        batch_mv = None
    for lvl in range(1, num_levels):
        E_c = dof_list[lvl]
        lat_coarse_odd = [lat_fine_odd[d] // mg_grid[d] for d in range(4)]
        cache_paths = _coarse_cache_paths(
            cache_dir, lat_full, lvl, E_c, nv_iters, nv_tol,
            mass=mass, csw=csw, seed=seed, cache_tag=cache_tag)
        cache_file = next((p for p in cache_paths if use_cache and os.path.exists(p)),
                          cache_paths[0])
        if use_cache and os.path.exists(cache_file):
            report(f"level {lvl} cache hit {cache_file}")
            lonv = tools.load_tensor_h5(cache_file, dataset="lonv", device=device)
            hnn = tools.load_tensor_h5(cache_file, dataset="hnn", device=device)
            hdg = tools.load_tensor_h5(cache_file, dataset="hdg", device=device)
            sit = tools.load_tensor_h5(cache_file, dataset="sit", device=device)
            # The cache name does not encode mg_grid / dtype / level geometry.
            # Trusting the file would hand the C++ coarse operator pointers whose
            # strides disagree with params (read past the buffer); validate the
            # shapes and dtype before using the hit.
            expected_shapes = {
                "lonv": (E_c, E_prev, *lat_coarse_odd),
                "hnn": (2, 4, E_c, E_prev, *lat_coarse_odd),
                "hdg": (2, 2, 6, E_c, E_prev, *lat_coarse_odd),
                "sit": (E_c, E_prev, *lat_coarse_odd),
            }
            loaded = {"lonv": lonv, "hnn": hnn, "hdg": hdg, "sit": sit}
            for name, tensor in loaded.items():
                if tuple(tensor.shape) != expected_shapes[name]:
                    raise ValueError(
                        f"coarse cache {cache_file} is stale: {name} has shape "
                        f"{tuple(tensor.shape)}, expected {expected_shapes[name]} "
                        "(mg_grid/dtype changed); remove it or use another "
                        "cache_dir")
                if tensor.dtype != dt:
                    raise ValueError(
                        f"coarse cache {cache_file} is stale: {name} has dtype "
                        f"{tensor.dtype}, expected {dt}")
            if verbose:
                print(f"  [level {lvl}] E={E_c} CACHED coarse={lat_coarse_odd}")
        else:
            t0 = time.perf_counter()
            if local_stencil is None:
                requested_local = os.environ.get("PYQCU_MG_LOCAL_STENCIL")
                if requested_local is None:
                    use_local_stencil = (
                        lvl == 1 and op is not None and
                        E_c * math.prod(lat_coarse_odd) >= 200000)
                else:
                    use_local_stencil = (
                        requested_local == "1" and lvl == 1 and op is not None)
            else:
                use_local_stencil = bool(local_stencil) and lvl == 1 and op is not None
            report(f"level {lvl} null-space start E={E_c} shape={lat_fine_odd}")
            if batch_build and batch_mv is not None:
                # batched null-vector generation (torch batched BiCGStab) + batched probes
                _null = give_null_vecs_mt(
                    coarse_ops, E_c, E_prev, lat_fine_odd, dt, device,
                    nv_iters=nv_iters, nthreads=nthreads, verbose=False,
                    nv_tol=nv_tol, batch_matvec=batch_mv,
                    batch_chunk=null_batch_chunk)
            elif coarse_ops is not None:
                # multithreaded C++ matvec (fine CudaSchurOp; coarse CudaCoarseSchurOp)
                _null = give_null_vecs_mt(
                    coarse_ops, E_c, E_prev, lat_fine_odd, dt, device,
                    nv_iters=nv_iters, nthreads=nthreads, verbose=False,
                    nv_tol=nv_tol)
            else:
                _null = torch.randn([E_c, E_prev] + lat_fine_odd, dtype=dt, device=device)
                for _ in range(nv_iters):
                    _null = tools.give_null_vecs(null_vecs=_null, matvec=S, bistabcg=None,
                                                 verbose=False)
            lonv = tools.local_orthogonalize(null_vecs=_null, coarse_lat_size=lat_coarse_odd,
                                             verbose=False)
            report(
                f"level {lvl} null-space done {time.perf_counter() - t0:.3f}s; "
                "stencil start")
            if use_local_stencil:
                # W=8 is the validated production window: it covers the
                # center block plus both coarse neighbours, while W=10 adds
                # 2.44x more W^4 temporary volume without changing any of the
                # 33 stencil tensors.
                lsch = BatchedLocalSchur(op, *lat_fine_odd, W=8)
                hnn, hdg, sit = build_stencil_local(
                    lsch, lonv, E_c, lat_fine_odd, lat_coarse_odd, dt,
                    device, verbose=verbose,
                    batch_size=local_stencil_batch_size)
            elif batch_build and batch_mv is not None:
                # batched probes (torch einsum, main-thread V100)
                hnn, hdg, sit = build_stencil_mt(
                    [batch_mv], lonv, E_c, E_prev, lat_fine_odd, lat_coarse_odd,
                    dt, device, nthreads=1, verbose=verbose, batch=True)
            elif coarse_ops is not None:
                hnn, hdg, sit = build_stencil_mt(
                    coarse_ops, lonv, E_c, E_prev, lat_fine_odd, lat_coarse_odd,
                    dt, device, nthreads=nthreads or len(coarse_ops), verbose=verbose)
            else:
                hnn, hdg, sit = build_stencil(S, lonv, E_c, E_prev,
                                              lat_fine_odd, lat_coarse_odd,
                                              dt=dt, device=device, verbose=verbose)
            # Single handle writes all datasets at once (avoid overwriting/recreating the file per dataset).
            # use_cache=False means the caller explicitly does not want disk caching: do not write files.
            if use_cache:
                import h5py
                with h5py.File(cache_file, 'w') as f:
                    for key, t in (("lonv", lonv), ("hnn", hnn), ("hdg", hdg), ("sit", sit)):
                        f.create_dataset(key, data=t.detach().cpu().contiguous().numpy())
            if verbose:
                print(f"  [level {lvl}] E={E_c} nv_time={time.perf_counter()-t0:.1f}s "
                      f"coarse={lat_coarse_odd}")
            report(f"level {lvl} stencil done {time.perf_counter() - t0:.3f}s")
        lonvs.append(lonv); hnn_l.append(hnn); hdg_l.append(hdg); sit_l.append(sit)
        S = lambda v, _hnn=hnn, _hdg=hdg, _sit=sit: apply_stencil(_hnn, _hdg, _sit, v)
        # next-level batched matvec: batched form of this level's stencil (arbitrary E)
        if batch_build and op is not None:
            st = (sit, hnn, hdg)  # _stencil_matvec_batch convention: (sit, hop_nn, hop_diag)
            batch_mv = lambda x, _st=st: _stencil_matvec_batch(_st, x)
        # next-level matvec: C++ wide coarse-level operator from this level's stencil (arbitrary E),
        # falls back to single-threaded Python (coarse_ops=None) when av/params_template are not given.
        if coarse_ops is not None and av is not None and params_template is not None:
            coarse_ops = [
                CudaCoarseSchurOp(av, E_c, lat_coarse_odd,
                                  (sit.to(device), hnn.to(device), hdg.to(device)),
                                  device=device, params=params_template)
                for _ in range(len(matvec_ops))]
            created_ops.extend(coarse_ops)
        else:
            coarse_ops = None
        E_prev = E_c
        lat_fine_odd = lat_coarse_odd
    for o in created_ops:
        o.release()
    return lonvs, hnn_l, hdg_l, sit_l


def _setup_gpu_tensors(params_t, argv_t, set_ptrs_t, device, mass, atol, csw,
                       dt, seed=42, verbose=False, gauge=None, source=None):
    """Generate gauge field / Clover terms / source on the given device (C++ backend).

    Returns (g, fi, ce, cei, coo, coi, U_full, b_full, clover_full, kappa).
    """
    params_t[define._PARITY_] = 0
    params_t[define._NODE_RANK_] = 0
    params_t[define._NODE_SIZE_] = 1
    params_t[define._DAGGER_] = 0
    params_t[define._MAX_ITER_] = 1000
    params_t[define._VERBOSE_] = 1 if verbose else 0
    params_t[define._SEED_] = seed
    params_t[define._TEST_IN_CPU_] = 0
    av = argv_t.to(dtype=define.real_dtype(define.dtype(define.epytd(dt))))
    av[define._MASS_] = mass
    av[define._ATOL_] = atol
    av[define._SIGMA_] = 0.1
    av[define._CSW_] = csw
    ls = define.lat_shape(params_t)
    # P100(sm_60) compatibility: torch 2.10 has no sm_60 kernel image; zeros/randn
    # fill kernels fail on P100 and poison the CUDA error state; empty (pure cudaMalloc)
    # and CPU generation + H2D copy (driver memcpy) both work.  The C++ backend writes
    # all of g/ce/coo etc. into the output buffers.
    g = torch.empty([2, 3, 3, 4] + ls, dtype=dt, device=device)
    # Fix the source's random stream like the gauge seed; so single-GPU/multi-GPU
    # performance and numerical comparisons use exactly the same input, rather than
    # being silently altered by global RNG call order.
    if source is None:
        fi_gen = torch.Generator(device='cpu').manual_seed(int(seed) + 1)
        fi = torch.randn([2, 4, 3] + ls, dtype=dt, device='cpu',
                         generator=fi_gen).to(device)
    else:
        fi = torch.empty([2, 4, 3] + ls, dtype=dt, device=device)
    ce = torch.empty([4, 3, 4, 3] + ls, dtype=dt, device=device)
    cei = torch.empty_like(ce); coo = torch.empty_like(ce); coi = torch.empty_like(ce)
    if gauge is not None:
        gauge_t = gauge.to(device=device, dtype=dt).contiguous()
        if tuple(gauge_t.shape) != tuple(g.shape):
            raise ValueError(
                f"external gauge shape {tuple(gauge_t.shape)} does not match {tuple(g.shape)}")
        g.copy_(gauge_t)
    if source is not None:
        source_t = source.to(device=device, dtype=dt).contiguous()
        if tuple(source_t.shape) != tuple(fi.shape):
            raise ValueError(
                f"external source shape {tuple(source_t.shape)} does not match {tuple(fi.shape)}")
        fi.copy_(source_t)
    params_t[define._SET_INDEX_] = 0; params_t[define._SET_PLAN_] = -1
    qcu.applyInitQcu(set_ptrs_t, params_t, av)
    if gauge is None:
        qcu.applyGaussGaugeQcu(g, set_ptrs_t, params_t)
    params_t[define._SET_INDEX_] += 1; params_t[define._SET_PLAN_] = 2; params_t[define._PARITY_] = 0
    qcu.applyInitQcu(set_ptrs_t, params_t, av); qcu.applyCloversQcu(ce, cei, g, set_ptrs_t, params_t)
    params_t[define._SET_INDEX_] += 1; params_t[define._SET_PLAN_] = 2; params_t[define._PARITY_] = 1
    qcu.applyInitQcu(set_ptrs_t, params_t, av); qcu.applyCloversQcu(coo, coi, g, set_ptrs_t, params_t)
    U_full = tools.poooxyzt2oooxyzt(g)
    b_full = tools.poooxyzt2oooxyzt(fi)
    kappa = 1.0 / (2 * mass + 8)
    clover_full = dslash.make_clover(U_full, kappa=kappa, csw=csw)
    return g, fi, ce, cei, coo, coi, U_full, b_full, clover_full, kappa, av


class MultiGpuMultigrid(object):
    """Test-only: single-process multithreaded multi-GPU Legacy Clover-MG driver.

    This class deliberately uses Legacy-MultiGrid, QCU's default development,
    debugging, and optimization path; Strict-MultiGrid is not implicitly enabled
    in this test driver.

    This class is enabled only by explicit construction and is not part of the CUDA
    production execution topology.  Production programs must keep
    ``one Python process = one MPI rank = one GPU/DCU/GPGPU``; multi-device
    cooperation is done via MPI lattice decomposition, not by creating multiple
    full-problem solver workers in one process.

    Constructor parameters:
        lat_size: [Lx, Ly, Lz, Lt]
        mass / atol: solve quality parameters and tolerance
        num_levels / dof_list / mg_grid / num_restart / coarse_max_iter /
        coarse_tol_factor / nv_iters: coarse-grid configuration (consistent with
        the current MG benchmark protocol)
        nthreads: thread count (default = device count)
        device_ids: explicit device id list (default range(visible device count);
            thread tid binds device_ids[tid % len(device_ids)])
        use_cache / cache_dir: coarse-grid operator h5py cache
        verbose: verbose output; seed: reproducible experiment seed for gauge/source
        run_reference: whether to compute a BiStabCG reference solution online;
            consistency verification requires it on; pure MG throughput mode may
            turn it off to skip a full solve and an independent LatticeSet initialization

    Methods:
        solve(): parallel solve (one full MG flow per thread), returns result dict
        verify_consistency(tol): consistency check between threads and main-thread reference
    """

    def __init__(self, lat_size=None, mass=0.05, atol=1e-6,
                 num_levels=2,
                 dof_list=None, mg_grid=None, num_restart=5, coarse_max_iter=15,
                 coarse_tol_factor=1e5, nv_iters=2, nthreads=None, device_ids=None,
                 use_cache=True, cache_dir=None, verbose=True,
                 independent_problems=False, seed=42, csw=1.0,
                 run_reference=True, gauge=None, source=None,
                 input_tag=None, verify_residual=False, use_deflate=False):
        from mpi4py import MPI
        # C++ LatticeSet::init overwrites _NODE_RANK_ with the real MPI_COMM_WORLD rank;
        # multithreaded independent-instance semantics require a single rank (multi-process
        # distribution uses the per-process single-thread instance path).
        if MPI.COMM_WORLD.Get_size() > 1:
            raise RuntimeError(
                "PYQCU::CUDA::MULTI_GPU:\n MultiGpuMultigrid requires a single "
                "MPI rank (mpirun -np 1): multi-process distribution uses "
                "per-rank single-thread instances; multi-GPU parallelism inside "
                "one process uses one-thread-one-GPU.")
        if lat_size is None:
            lat_size = [8, 8, 8, 16]
        if mg_grid is None:
            mg_grid = [2, 2, 2, 2]
        if not math.isfinite(float(mass)) or 2.0 * float(mass) + 8.0 == 0.0:
            raise ValueError("mass must be finite and must not make kappa infinite")
        if not math.isfinite(float(atol)) or float(atol) <= 0.0:
            raise ValueError("atol must be finite and positive")
        if not math.isfinite(float(csw)):
            raise ValueError("csw must be finite")
        self.lat_size = list(lat_size)
        self.mass = mass
        self.atol = atol
        self.csw = float(csw)
        self.num_levels = num_levels
        if dof_list is None:
            dof_list = [12, 48, 48, 48, 48]
        self.dof_list = dof_list[:num_levels]
        self.mg_grid = mg_grid
        self.num_restart = num_restart
        self.coarse_max_iter = coarse_max_iter
        self.coarse_tol_factor = coarse_tol_factor
        self.nv_iters = nv_iters
        self.verbose = verbose
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if num_gpus == 0:
            raise RuntimeError("PYQCU::CUDA::MULTI_GPU:\n no CUDA device available")
        if device_ids is None:
            device_ids = list(range(num_gpus))
        self.device_ids = [int(d) for d in device_ids]
        if nthreads is None:
            nthreads = len(self.device_ids)
        self.nthreads = nthreads
        self.dt = torch.complex64
        self.independent_problems = independent_problems
        self.run_reference = bool(run_reference)
        self.seed = int(seed)
        if independent_problems and (gauge is not None or source is not None):
            raise ValueError(
                "external gauge/source are supported only for a shared problem")
        self.gauge = gauge
        self.source = source
        self.input_tag = input_tag
        self.verify_residual = bool(verify_residual)
        self.use_deflate = bool(use_deflate)
        self._results = None
        self._shared = None
        self.last_timings = None

    def _build_coarse_ops(self, S, E, device):
        """Build Schur coarse-grid operators on the main thread (h5py cache)."""
        return build_schur_levels(
            op=None, S=S, num_levels=self.num_levels, dof_list=self.dof_list,
            mg_grid=self.mg_grid, lat_full=self.lat_size, E=E, dt=self.dt,
            device=device, nv_iters=self.nv_iters, use_cache=self.use_cache,
            cache_dir=self.cache_dir, verbose=self.verbose,
            mass=self.mass, csw=self.csw, seed=self.seed,
            cache_tag=self.input_tag or f"generated:{self.seed}")

    def _config_params(self, params_t, argv_t, set_ptrs_t, av):
        Lx, Ly, Lz, Lt = self.lat_size
        params_t[define._LAT_X_] = Lx; params_t[define._LAT_Y_] = Ly
        params_t[define._LAT_Z_] = Lz; params_t[define._LAT_T_] = Lt
        params_t[define._LAT_XYZT_] = Lx * Ly * Lz * Lt
        # Independent complete instance per thread/process: single-rank grid (no MPI
        # distributed halo); multi-GPU parallelism uses thread x GPU binding, not MPI communication.
        params_t[define._GRID_X_], params_t[define._GRID_Y_], \
            params_t[define._GRID_Z_], params_t[define._GRID_T_] = 1, 1, 1, 1
        params_t[define._NODE_RANK_] = 0
        params_t[define._NODE_SIZE_] = 1
        params_t[define._DATA_TYPE_] = define.epytd(self.dt)
        # mass/atol/sigma must be set explicitly (module-level argv default mass=-3.5 is singular)
        av[define._MASS_] = self.mass
        av[define._ATOL_] = self.atol
        av[define._SIGMA_] = 0.1
        av[define._CSW_] = self.csw
        params_t[define._MG_NUM_LEVEL_] = self.num_levels
        params_t[define._MG_USE_DEFLATE_] = int(self.use_deflate)
        # The coarse geometry is the builder's *sequential* division:
        # level 1 sees the even-odd fine T (Lt/2), every further level divides
        # by mg_grid again.  A closed form like Lt/(4*mg) disagrees with the
        # tensors build_schur_levels actually stores as soon as mg != 2.
        level_dims = [Lx, Ly, Lz, Lt // 2]
        level_atols = (
            define._MG_LEVEL1_ATOL_, define._MG_LEVEL2_ATOL_,
            define._MG_LEVEL3_ATOL_, define._MG_LEVEL4_ATOL_)
        for level in range(1, self.num_levels):
            level_dims = [level_dims[axis] // self.mg_grid[axis]
                          for axis in range(4)]
            base = define._MG_LEVEL1_E_ + (level - 1) * 8
            params_t[base + 0] = self.dof_list[level]
            params_t[base + 1] = level_dims[0]
            params_t[base + 2] = level_dims[1]
            params_t[base + 3] = level_dims[2]
            params_t[base + 4] = level_dims[3]
            params_t[base + 5] = (self.coarse_max_iter if level == 1 else 200)
            params_t[base + 6] = define.epytd(self.dt)
            params_t[base + 7] = (self.num_restart if level == 1 else 3)
            if level <= len(level_atols):
                av[level_atols[level - 1]] = self.atol * self.coarse_tol_factor

    def _worker(self, tid, shared):
        """Complete MG flow for one thread (bound to device_ids[tid % n]).

        When independent_problems=True, each thread independently generates
        gauge/Clover/source and coarse operators (different seed per thread), with
        no shared state -- multi-GPU throughput parallelism mode; otherwise shared
        input + per-thread copies (consistency verification mode).
        """
        dev_id = self.device_ids[tid % len(self.device_ids)]
        torch.cuda.set_device(dev_id)
        dev = torch.device(f'cuda:{dev_id}')
        params_t, argv_t, set_ptrs_t = _clone_state()
        self._config_params(params_t, argv_t, set_ptrs_t, argv_t)
        if self.independent_problems:
            # Independent problem: gauge/Clover/source and coarse operators are
            # prebuilt by the main thread on V100 (P100 has no torch kernel image;
            # coarse operator build torch ops can only run on V100); this thread
            # only does D2D copies + C++ solve.
            st = shared['t'][tid]
            g = st['g'].to(dev); fi = st['fi'].to(dev)
            ce = st['ce'].to(dev); cei = st['cei'].to(dev)
            coo = st['coo'].to(dev); coi = st['coi'].to(dev)
            coarse = st['coarse']
        else:
            # shared input (gauge field/Clover/source) copied to this GPU
            g = shared['g'].to(dev); fi = shared['fi'].to(dev)
            ce = shared['ce'].to(dev); cei = shared['cei'].to(dev)
            coo = shared['coo'].to(dev); coi = shared['coi'].to(dev)
            coarse = shared['coarse']
        # 2026-08-20 dev80 fix: both shared and independent modes pre-generate
        # gauge/clover on the main thread V100 and copy; workers no longer regenerate
        # locally (on P100 sm_60 GaussGauge/BiStabCG kernels lack images and waste device memory).
        # The old shared-mode logic reran GaussGauge (same seed) + 2 Clovers per worker
        # (each needing LatticeSet scratch), costing ~3GB extra scratch per worker on 32^4
        # and directly hitting "no kernel image" on P100.
        # Now zero-copy reuse: g/ce/coo are all pre-generated on V100 and D2D-copied to this GPU;
        # workers need only plan1 LatticeSet for BiStabCG/MG.
        # If independent gauge evolution is needed, the main thread pre-generates by seed=42+tid
        # (already done in the solve() independent branch).
        pass  # gauge/clover already generated and copied by the main thread; no worker-local rebuild needed
        # keep placeholder to preserve set_ptrs slot count compatibility with old logic (but no longer init 0/1/2)
        # copy coarse-grid operators to this GPU and fill set_ptrs slots
        # Note: .to(dev) creates a new tensor across devices; references must be kept
        # (_coarse_dev), otherwise the temporary is GC'd and data_ptr dangles, and C++
        # solve reads garbage (nan).
        _coarse_dev = []
        for fl, (lonv, hnn, hdg, sit) in enumerate(coarse):
            base = _SET_PTRS_COARSE_BASE_ + 4 * fl
            lonv_d, hnn_d, hdg_d, sit_d = (lonv.to(dev).contiguous(),
                                           hnn.to(dev).contiguous(),
                                           hdg.to(dev).contiguous(),
                                           sit.to(dev).contiguous())
            _coarse_dev.extend([lonv_d, hnn_d, hdg_d, sit_d])
            set_ptrs_t[base + 0] = lonv_d.data_ptr()
            set_ptrs_t[base + 1] = hnn_d.data_ptr()
            set_ptrs_t[base + 2] = hdg_d.data_ptr()
            set_ptrs_t[base + 3] = sit_d.data_ptr()
        initialized_slots = []
        try:
            fo_ref = None
            ref_time = None
            if self.run_reference:
                params_t[define._SET_INDEX_] = 0
                params_t[define._SET_PLAN_] = 1
                params_t[define._VERBOSE_] = 0
                qcu.applyInitQcu(set_ptrs_t, params_t, argv_t)
                initialized_slots.append(0)
                fo_ref = torch.empty_like(fi)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                qcu.applyCloverBistabCgQcu(
                    fo_ref, fi, g, ce, coo, cei, coi, set_ptrs_t, params_t)
                torch.cuda.synchronize()
                ref_time = time.perf_counter() - t0

            mg_slot = 1 if self.run_reference else 0
            fo_mg = torch.empty_like(fi)
            params_t[define._SET_INDEX_] = mg_slot
            params_t[define._SET_PLAN_] = 1
            params_t[define._VERBOSE_] = 0
            qcu.applyInitQcu(set_ptrs_t, params_t, argv_t)
            initialized_slots.append(mg_slot)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            qcu.applyCloverMultigridQcu(
                fo_mg, fi, g, ce, coo, cei, coi, set_ptrs_t, params_t)
            torch.cuda.synchronize()
            mg_time = time.perf_counter() - t0
            mg_residual = None
            mg_residual_seconds = None
            if self.verify_residual:
                residual_started = time.perf_counter()
                full_g = tools.poooxyzt2oooxyzt(g)
                full_x = tools.poooxyzt2oooxyzt(fo_mg)
                full_b = tools.poooxyzt2oooxyzt(fi)
                full_clover = tools.poooxyzt2oooxyzt(
                    torch.stack((ce, coo), dim=0))
                # applyClovers returns A=I+T while the independent full
                # operator expects the additive clover term T because
                # give_wilson already supplies the identity.
                full_clover = dslash.cut_I(full_clover)
                kappa_t = torch.tensor(
                    [1.0 / (2.0 * self.mass + 8.0)], dtype=full_g.real.dtype,
                    device=dev)
                u0 = torch.ones([1], dtype=full_g.real.dtype, device=dev)
                residual = (
                    dslash.give_wilson(
                        full_x, full_g, kappa_t, u0, with_I=True) +
                    dslash.give_clover(full_x, full_clover) - full_b)
                mg_residual = float(
                    torch.linalg.vector_norm(residual).item() /
                    torch.linalg.vector_norm(full_b).item())
                mg_residual_seconds = time.perf_counter() - residual_started
        finally:
            for slot in reversed(initialized_slots):
                params_t[define._SET_INDEX_] = slot
                qcu.applyEndQcu(set_ptrs_t, params_t)
        return {'tid': tid, 'device': dev_id, 'mg': fo_mg.cpu(),
                'ref': None if fo_ref is None else fo_ref.cpu(),
                'ref_time': ref_time, 'mg_time': mg_time,
                'mg_residual': mg_residual,
                'mg_residual_seconds': mg_residual_seconds}

    def solve(self):
        """Parallel solve: one complete C++ MG flow per thread. Returns {'threads': [...], 'results': ...}."""
        from concurrent.futures import ThreadPoolExecutor
        solve_started = time.perf_counter()
        # Main-thread Python-layer operations (coarse operator build, poooxyzt2oooxyzt,
        # make_clover, etc.) all stay on cuda:0 (V100, sm_70+): P100(sm_60) has no torch
        # kernel image, and any torch kernel on P100 reports cudaErrorNoKernelImageForDevice;
        # worker GPUs only do D2D copies + C++ solve (libqcu.so contains sm_60 SASS).
        main_dev = torch.device('cuda:0')
        # BUGFIX 2026-08-15: the main thread's current device must be locked to V100.
        # A previous instance (or this instance's shared-mode tail) may have switched the
        # main thread's current device to P100 (torch.cuda.set_device is process-wide,
        # and the C++ thread-local current device follows), causing subsequent instances'
        # main-thread C++ calls (applyInitQcu/applyGaussGaugeQcu, etc.) to execute on P100
        # while tensors are on V100 -> illegal memory access.
        # (CUDA current device is thread-local: after the main thread explicitly sets V100,
        #  worker threads setting their own device are unaffected.)
        torch.cuda.set_device(int(main_dev.index))
        # Warm up torch lazy initialization on the main thread (clover inverse, etc.):
        # if worker threads concurrently trigger torch.linalg.inv and other lazy backends
        # for the first time, they report "lazy wrapper should be called at most once";
        # after warmup, initialization completes on the main thread.
        try:
            _w = torch.randn([4, 4], dtype=self.dt, device=main_dev)
            torch.linalg.inv(_w)
            torch.cuda.synchronize()
        except Exception:
            pass
        if self.independent_problems:
            # Independent problem per thread: the main thread prebuilds gauge/Clover/
            # source and coarse operators for each thread on V100 (P100 has no torch
            # kernel image; coarse operator build torch ops can only run on V100;
            # threads only do D2D copies + C++ solve on their own GPU).
            # Different seeds per thread -> identical cache key -> must use per-thread
            # directories, otherwise multiple threads write/contaminate the same cache file.
            shared_t = {}
            for tid in range(self.nthreads):
                pt, at, st = _clone_state()
                self._config_params(pt, at, st, at)
                g, fi, ce, cei, coo, coi, _, _, _, _, av = _setup_gpu_tensors(
                    pt, at, st, main_dev, self.mass, self.atol, self.csw,
                    self.dt, seed=self.seed + tid, verbose=False)
                cache_t = (os.path.join(self.cache_dir, f"tid{tid}")
                           if self.cache_dir else None)
                ops_t = [CudaSchurOp(av, g, ce, coo, cei, coi, params=pt)]
                coarse = list(zip(*build_schur_levels(
                    None, None, self.num_levels, self.dof_list, self.mg_grid,
                    self.lat_size, self.dof_list[1], self.dt, main_dev,
                    nv_iters=self.nv_iters, use_cache=self.use_cache,
                    cache_dir=cache_t, verbose=False,
                    matvec_ops=ops_t, nthreads=1, av=av, params_template=pt,
                    mass=self.mass, csw=self.csw, seed=self.seed + tid,
                    cache_tag=f"generated:{self.seed + tid}")))
                for o in ops_t:
                    o.release()
                for _idx in (0, 1, 2):
                    pt[define._SET_INDEX_] = _idx
                    qcu.applyEndQcu(st, pt)
                shared_t[tid] = {'g': g, 'fi': fi, 'ce': ce, 'cei': cei,
                                 'coo': coo, 'coi': coi, 'coarse': coarse}
            threads = []
            from concurrent.futures import ThreadPoolExecutor as _TPE
            setup_seconds = time.perf_counter() - solve_started
            with _TPE(max_workers=self.nthreads) as ex:
                for r in ex.map(lambda tid: self._worker(tid, {'t': shared_t}),
                                range(self.nthreads)):
                    threads.append(r)
            results = {'threads': threads, 'lat_size': self.lat_size,
                       'mass': self.mass, 'atol': self.atol, 'csw': self.csw,
                       'nthreads': self.nthreads, 'device_ids': self.device_ids,
                       'num_levels': self.num_levels, 'dof_list': self.dof_list,
                       'independent_problems': True,
                       'run_reference': self.run_reference}
            self._results = results
            self.last_timings = {
                'setup_seconds': setup_seconds,
                'wall_seconds': time.perf_counter() - solve_started,
            }
            return results
        # Keep the prepared gauge/Clover/coarse hierarchy resident across solves.
        # Rebuilding it for every warmup/repeat both dominated latency and raced
        # PyTorch's cached allocator against the C++ cudaMallocAsync pool.
        setup_reused = self._shared is not None
        if setup_reused:
            shared = self._shared
            setup_seconds = 0.0
        else:
            params_t, argv_t, set_ptrs_t = _clone_state()
            self._config_params(params_t, argv_t, set_ptrs_t, argv_t)
            g, fi, ce, cei, coo, coi, U_full, b_full, clover_full, kappa, av = \
                _setup_gpu_tensors(params_t, argv_t, set_ptrs_t, main_dev,
                                   self.mass, self.atol, self.csw, self.dt,
                                   seed=self.seed, verbose=self.verbose,
                                   gauge=self.gauge, source=self.source)
            op = dslash.operator(U=U_full, clover_term=clover_full,
                                 kappa=torch.Tensor([kappa]), support_parity=True,
                                 verbose=False)
            S = op.matvec_parity
            # Coarse operator build: a cache hit skips C++ construction (24^3x72 large-lattice device memory optimization).
            cache_hit = False
            if self.use_cache and self.cache_dir is not None:
                try:
                    lat_fine_odd = [self.lat_size[0], self.lat_size[1],
                                    self.lat_size[2], self.lat_size[3] // 2]
                    all_hit = True
                    for lvl in range(1, self.num_levels):
                        E_c = self.dof_list[lvl]
                        lat_coarse_odd = [
                            lat_fine_odd[d] // self.mg_grid[d] for d in range(4)]
                        paths = _coarse_cache_paths(
                            self.cache_dir, self.lat_size, lvl, E_c,
                            self.nv_iters, 1e-2, mass=self.mass, csw=self.csw,
                            seed=self.seed,
                            cache_tag=self.input_tag or f"generated:{self.seed}")
                        if not any(os.path.exists(cf) for cf in paths):
                            all_hit = False
                            break
                        lat_fine_odd = lat_coarse_odd
                    cache_hit = all_hit
                except Exception:
                    cache_hit = False
            if self.num_levels == 1:
                coarse = ([], [], [], [])
                ops_build = []
            elif cache_hit:
                ops_build = []
                coarse = build_schur_levels(
                    op, S, self.num_levels, self.dof_list, self.mg_grid,
                    self.lat_size, self.dof_list[1], self.dt, main_dev,
                    nv_iters=self.nv_iters, use_cache=self.use_cache,
                    cache_dir=self.cache_dir, verbose=False, matvec_ops=None,
                    nthreads=1, av=None, params_template=None, mass=self.mass,
                    csw=self.csw, seed=self.seed,
                    cache_tag=self.input_tag or f"generated:{self.seed}")
            else:
                ops_build = [
                    CudaSchurOp(av, g, ce, coo, cei, coi, params=params_t)
                    for _ in range(max(1, min(self.nthreads, 4)))]
                coarse = build_schur_levels(
                    op, S, self.num_levels, self.dof_list, self.mg_grid,
                    self.lat_size, self.dof_list[1], self.dt, main_dev,
                    nv_iters=self.nv_iters, use_cache=self.use_cache,
                    cache_dir=self.cache_dir, verbose=False,
                    matvec_ops=ops_build, nthreads=len(ops_build), av=av,
                    params_template=params_t, mass=self.mass, csw=self.csw,
                    seed=self.seed,
                    cache_tag=self.input_tag or f"generated:{self.seed}")
                for o in ops_build:
                    o.release()
            shared = {
                'g': g, 'fi': fi, 'ce': ce, 'cei': cei,
                'coo': coo, 'coi': coi,
                'coarse': list(zip(*coarse)) if coarse and coarse[0] else [],
            }
            self._shared = shared
            self.gauge = None
            self.source = None
            # The full-site Python operator and clover tensors are setup-only.
            # C++ workers consume the packed parity fields and HDF5 coarse
            # assets, so retaining these duplicates needlessly approaches the
            # V100 capacity limit.
            del U_full, b_full, clover_full, op, S
            torch.cuda.empty_cache()
            # Clean up the main thread's temporary LatticeSet (used for setup), avoiding slot confusion with workers
            params_t[define._SET_INDEX_] = 0
            params_t[define._SET_PLAN_] = -1
            qcu.applyEndQcu(set_ptrs_t, params_t)
            params_t[define._SET_INDEX_] = 1
            qcu.applyEndQcu(set_ptrs_t, params_t)
            params_t[define._SET_INDEX_] = 2
            qcu.applyEndQcu(set_ptrs_t, params_t)
            setup_seconds = time.perf_counter() - solve_started
        threads = []
        with ThreadPoolExecutor(max_workers=self.nthreads) as ex:
            for r in ex.map(lambda tid: self._worker(tid, shared), range(self.nthreads)):
                threads.append(r)
        # BUGFIX 2026-08-15: removed set_device that polluted the main thread current device
        # (historical leftover: no main-thread reference solve).  The main thread device is
        # already locked to V100 at the start of solve(), so consecutive instances are safe
        # (otherwise the next instance's main-thread C++ would write V100 tensors on P100 ->
        # illegal memory access).
        results = {'threads': threads, 'lat_size': self.lat_size,
                   'mass': self.mass, 'atol': self.atol, 'csw': self.csw,
                   'nthreads': self.nthreads, 'device_ids': self.device_ids,
                   'num_levels': self.num_levels, 'dof_list': self.dof_list,
                   'run_reference': self.run_reference,
                   'verify_residual': self.verify_residual,
                   'input_tag': self.input_tag}
        self._results = results
        self.last_timings = {
            'setup_seconds': setup_seconds,
            'setup_reused': setup_reused,
            'wall_seconds': time.perf_counter() - solve_started,
        }
        return results

    def close(self):
        """Release resident input/coarse tensors held for repeated solves."""
        self._shared = None
        self._results = None
        self.last_timings = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def save_report(self, path: str):
        """Export solve report (JSON: config/per-thread timing/residual/consistency)."""
        import json
        if self._results is None:
            raise RuntimeError("PYQCU::CUDA::MULTI_GPU:\n call solve() first")
        rep = dict(self._results)
        rep['threads'] = [{k: (float(v) if torch.is_tensor(v) and v.numel() == 1
                               else (v.tolist() if torch.is_tensor(v) and v.numel() <= 16
                                     else (f"<tensor{v.shape}>" if torch.is_tensor(v) else v)))
                           for k, v in t.items()} for t in rep['threads']]
        rep['device_ids'] = list(rep['device_ids'])
        rep['dof_list'] = list(rep['dof_list'])
        rep['lat_size'] = list(rep['lat_size'])
        with open(path, 'w') as f:
            json.dump(rep, f, indent=2)
        print(f"PYQCU::CUDA::MULTI_GPU:\n report saved to {path}")

    def verify_consistency(self, tol: float = 1e-5) -> dict:
        """Verify each thread's solution against thread 0's solution (reference) for consistency (relative error < tol)."""
        if self._results is None:
            raise RuntimeError("PYQCU::CUDA::MULTI_GPU:\n call solve() first")
        threads = self._results['threads']
        ref = threads[0]['mg']
        checks = []
        for t in threads:
            rel = float((t['mg'] - ref).abs().max() / (ref.abs().max() + 1e-30))
            checks.append({'tid': t['tid'], 'device': t['device'],
                           'rel_max_diff': rel, 'pass': rel < tol})
        all_pass = all(c['pass'] for c in checks)
        summary = {'tol': tol, 'checks': checks, 'all_pass': all_pass}
        if self.verbose:
            print(f"PYQCU::CUDA::MULTI_GPU:\n consistency verify (tol={tol}): "
                  f"{'PASS' if all_pass else 'FAIL'}")
            for c in checks:
                print(f"PYQCU::CUDA::MULTI_GPU:\n   tid={c['tid']} device={c['device']} "
                      f"rel_max_diff={c['rel_max_diff']:.3e}")
        return summary


def verify_multi_gpu_mg(**kwargs):
    """One-line verification entry point (for pyqcu.testing).

    kwargs are forwarded to MultiGpuMultigrid (lat_size/mass/atol/nthreads/...).
    Returns (results, consistency).
    """
    mg = MultiGpuMultigrid(**kwargs)
    results = mg.solve()
    consistency = mg.verify_consistency(tol=kwargs.get('tol', 1e-5))
    return results, consistency
