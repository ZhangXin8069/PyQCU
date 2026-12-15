#!/usr/bin/env python3
"""Measure the hardware ratio ``R_hw`` of the QCU Wilson-dslash ABI.

The v20261214 task book compares KUPL (CPU) and CUDA (DCU) wall times through
a *measured* hardware ratio instead of theoretical peaks::

    R_hw = (AC9R DCU achievable throughput) / (AC9R CPU all-thread throughput)
    pass  <=>  kupl_wall <= cuda_wall * R_hw

Both sides run the **same kernel through the same ABI entry point**
(``applyWilsonDslashQcu`` by default; ``--kernel`` selects the clover or
BiStabCG Schur entry), on one parity block with a spin/color-full point
source, parity-compact gauge. The only differences are the backend module and
the device, so the ratio is a property of the hardware, not of a hand-written
benchmark loop on either side.

The script has two subcommands and writes JSON records with hardware identity,
library SHA256, dtype and lattice so every later performance row can cite them.

``measure``
    Run the kernel locally (one process per MPI rank) and write one record::

        srun ... python pyqcu/testing/kupl/bench_hw_ratio.py measure \
            --backend cpu --grid 2 2 2 1 --threads 4 --calls 20 \
            --output logs/hw_cpu.json

    On the CPU side use ``--grid`` ranks x ``--threads`` OpenMP threads equal
    to the node's core budget (the cluster rule caps ``--cpus-per-task`` at 4,
    so a full 32-core node is 8 ranks x 4 threads). On the DCU side one rank
    owns one DCU; ``--grid`` must match the MPI size exactly.

    Multi-rank cross-backend identity: ``--gauge-input`` accepts a ``{rank}``
    placeholder (e.g. ``cpu_rank{rank}.npz``) so each rank loads the same
    local compact gauge as the other backend; ``--dump`` writes one
    ``<prefix>_rank<N>.npz`` per rank. For ``--kernel coarse-wide`` the
    optional ``--dump-minimal`` stores only ``output`` and ``source`` instead
    of multi-GB stencil tensors (E1/E2 evidence in ``logs/v202612150438.txt``
    and ``logs/v202612150447.txt``).

``compare``
    Element-wise compare two ``--dump`` files (or per-rank pairs with
    ``--ranks N``): input fields must be bitwise identical and operator
    outputs are checked against c64 1e-5 / c128 1e-13.

``judge``
    Combine a CPU record and a DCU record, print ``R_hw`` (FLOP/s and logical
    bytes/s variants) and judge wall-time rows::

        python ... bench_hw_ratio.py judge --cpu logs/hw_cpu.json \
            --dcu logs/hw_dcu.json --row "L32-stencil:6.6:0.155"

    ``--row name:cuda_wall:kupl_wall`` is repeatable; the exit status is 1 if
    any row violates ``kupl_wall <= cuda_wall * R_hw``.

Throughput conventions (identical on both sides, so they cancel in ``R_hw``;
absolute numbers use the same formulas as the QUDA-style dslash count):

* one call applies the bare hopping sum to ``prod(local)/2`` target sites;
* ``flops_per_site = 8 hops * 4 spin * 9 complex MAC * 8 flops = 2304``
  (the gamma projection is add-only, identical on both sides and excluded);
* ``logical_bytes_per_site`` = read source (12 complex) + write output
  (12 complex) + gauge links (4 dirs * 9 complex): 960 B at c128, 480 B at
  c64. The gauge working set is shared by neighbours, so this is a logical
  intensity, not a DRAM counter.

``--kernel coarse-wide`` measures the 33-tensor coarse operator named in the
task book. It consumes MG tensors instead of a gauge field, so it uses its own
raw contract (``params[_MG_LEVEL1_*]``; see ``_measure_coarse_wide``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

#: one entry point per kernel. The first three take (out, src, gauge).
#: ``schur`` is ``applyWilsonBistabCgDslashQcu`` (plan 1, same-parity in/out);
#: the known-good contract is ``cpp/kupl/qcu/tests/test_dslash_block_mpi.py``
#: plus ``test_new_abi.params_for(target_parity=1)``. It aborts when the set is
#: initialized as a plan-0 Wilson set, so ``measure`` picks plan 1 and target
#: parity 1 for it (see ``logs/v2026121404.txt`` §5).
#: ``coarse-wide`` is ``applyMultigridCoarseDslashWideQcu`` and has its own
#: MG params/tensor contract, so ``_measure_coarse_wide`` drives it directly.
KERNEL_ENTRY = {
    "wilson": "applyWilsonDslashQcu",
    "clover": "applyCloverDslashQcu",
    "schur": "applyWilsonBistabCgDslashQcu",
    "coarse-wide": "applyMultigridCoarseDslashWideQcu",
    "solve-wilson": "applyWilsonBistabCgQcu",
}
#: flops per target site. Wilson = bare hopping (8 hops * 4 spin * 9 complex
#: MAC * 8 flops). Clover adds one 12x12 complex matvec (144 * 8 = 1152) for
#: the A^{-1} application. Schur applies the hopping sum twice
#: (``phi - kappa^2 D_W D_W phi``); the kappa^2 scaling and subtraction are
#: O(12 complex) and excluded, like the add-only gamma projection.
KERNEL_FLOPS = {
    "wilson": 8 * 4 * 9 * 8,
    "clover": 8 * 4 * 9 * 8 + 144 * 8,
    "schur": 2 * 8 * 4 * 9 * 8,
}
#: complex numbers touched per target site: source 12 + output 12 + gauge 36;
#: the clover kernels additionally read the 12x12 clover inverse (+144) and
#: the Schur kernel sweeps the gauge links twice (+36).
KERNEL_COMPLEX = {
    "wilson": 12 + 12 + 4 * 9,
    "clover": 12 + 12 + 4 * 9 + 144,
    "schur": 12 + 12 + 2 * 4 * 9,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_library(backend: str) -> dict[str, object]:
    """Record the native library actually loaded by the backend module."""
    candidates = []
    if backend == "cpu":
        value = os.environ.get("PYQCU_KUPL_LIB")
        if value:
            candidates.append(Path(value))
        candidates.append(Path(__file__).resolve().parents[3]
                          / "cpp/kupl/qcu/libqcu.so")
    else:
        for name in ("PYQCU_DCU_LIB", "PYQCU_CUDA_LIB"):
            value = os.environ.get(name)
            if value:
                candidates.append(Path(value))
        candidates.append(Path(__file__).resolve().parents[3]
                          / "pyqcu/cuda/libqcu.so")
    for candidate in candidates:
        if candidate.exists():
            return {
                "path": str(candidate.resolve()),
                "sha256": _sha256(candidate),
                "bytes": candidate.stat().st_size,
            }
    return {"path": None, "sha256": None, "bytes": None,
            "candidates": [str(item) for item in candidates]}


def _cpu_identity() -> dict[str, object]:
    model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(
                encoding="utf-8").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    affinity = None
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu_model": model,
        "cpu_count": os.cpu_count(),
        "affinity_count": affinity,
        "mpi_local_size": os.environ.get("SLURM_NTASKS_PER_NODE")
        or os.environ.get("SLURM_STEP_NUM_TASKS"),
    }


def _device_identity(torch: object) -> dict[str, object]:
    info: dict[str, object] = {"device_name": None, "device_count": None,
                               "memory_bytes": None, "capability": None}
    try:
        if torch.cuda.is_available():  # type: ignore[attr-defined]
            properties = torch.cuda.get_device_properties(0)  # type: ignore[attr-defined]
            info.update(
                device_name=torch.cuda.get_device_name(0),  # type: ignore[attr-defined]
                device_count=torch.cuda.device_count(),  # type: ignore[attr-defined]
                memory_bytes=int(properties.total_memory),
                capability=f"{properties.major}.{properties.minor}",
            )
    except BaseException as error:  # noqa: BLE001 - identity only
        info["error"] = f"{type(error).__name__}: {error}"
    return info


def _rank_origin(grid: tuple[int, ...], local: tuple[int, ...],
                 rank: int) -> tuple[int, int, int, int]:
    """This rank's origin in the global lattice (native rank order).

    ``lattice_geometry.cpp`` maps ``rank = ((x*Gy + y)*Gz + z)*Gt + t`` with
    ``t`` fastest, the same order ``pyqcu.tools.give_grid_index`` produces.
    """
    coordinate = [0, 0, 0, 0]
    remainder = int(rank)
    for axis in range(3, -1, -1):
        coordinate[axis] = remainder % grid[axis]
        remainder //= grid[axis]
    return tuple(index * extent for index, extent
                 in zip(coordinate, local))  # type: ignore[return-value]


def _localize(field: object, origin: tuple[int, ...],
              local: tuple[int, ...], *, compact_time: bool) -> object:
    """Cut a global field down to this rank's slab.

    The last four axes are ``x, y, z, t``; a parity-compact field carries
    ``t/2`` there, so its time origin and length are halved as well.
    """
    cuts = [slice(None)] * (field.dim() - 4)  # type: ignore[attr-defined]
    for axis in range(4):
        start = origin[axis] // 2 if axis == 3 and compact_time \
            else origin[axis]
        length = local[axis] // 2 if axis == 3 and compact_time \
            else local[axis]
        cuts.append(slice(start, start + length))
    return field[tuple(cuts)].contiguous()  # type: ignore[attr-defined]


def _load_backend(backend: str) -> object:
    if backend == "cpu":
        from pyqcu.kupl import qcu
        return qcu
    from pyqcu.cuda import qcu
    return qcu


def measure(args: argparse.Namespace) -> int:
    # OpenMP controls must exist before the KUPL library initializes.
    os.environ["KUPL_OMP_THREADS"] = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"

    if args.kernel == "coarse-wide":
        return _measure_coarse_wide(args)
    if args.kernel == "solve-wilson":
        return _measure_solve_wilson(args)

    import pyqcu.cann as _torch
    from pyqcu import lattice, tools
    from pyqcu.cuda import QcuRuntime, define

    torch = _torch.torch
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    grid = tuple(int(value) for value in args.grid)
    if len(grid) != 4 or any(value <= 0 for value in grid):
        raise SystemExit("--grid must contain four positive integers")
    if int(torch.tensor(grid).prod()) != size:
        raise SystemExit(f"--grid {grid} implies {int(torch.tensor(grid).prod())} "
                         f"ranks but MPI size is {size}")
    lattice_size = tuple(int(value) for value in args.lattice)
    if len(lattice_size) != 4 or any(
            value <= 0 or value % 2 for value in lattice_size):
        raise SystemExit("--lattice must contain four positive even extents")
    local = tuple(value // grid[axis]
                  for axis, value in enumerate(lattice_size))
    if any(value <= 0 or value % 2 for value in local):
        raise SystemExit(f"grid {grid} does not split {lattice_size} into "
                         "positive even local extents")

    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    device = torch.device("cpu")
    if args.backend == "dcu":
        index = args.device
        if index == "auto":
            # One process per DCU: take the launcher's local-rank variable,
            # preferring the explicit QCU override. OMPI comes before
            # SLURM_LOCALID because a batch shell exports SLURM_LOCALID=0 into
            # every mpirun child, which would put all ranks on device 0.
            index = int(os.environ.get("PYQCU_MPI_DEVICE_ID")
                        or os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
                        or os.environ.get("SLURM_LOCALID") or 0)
        device = torch.device(f"cuda:{index}")
    element_bytes = 8 if args.dtype == "c64" else 16

    # -- inputs: one global field per rank, then the local slab ------------
    started = time.perf_counter()
    if args.gauge_input:
        import numpy as _np
        gauge_path = str(args.gauge_input).format(rank=int(rank))
        with _np.load(gauge_path) as _packed:
            gauge = torch.from_numpy(_packed["gauge"]).to(device)
    else:
        full_gauge = torch.empty((3, 3, 4, *lattice_size), dtype=dtype)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(args.seed))
            lattice.generate_gauge_field(full_gauge, sigma=float(args.sigma),
                                         seed=int(args.seed), verbose=False)
        gauge_global = tools.oooxyzt2poooxyzt(full_gauge).contiguous()
    # Target parity of the kernel: the parity dslash applies D_W to parity 0
    # (fed by the odd block), while the Schur entry stays on one parity block
    # and its known-good contract uses parity 1.
    target_parity = 1 if args.kernel == "schur" else 0
    source_parity = target_parity if args.kernel == "schur" \
        else 1 - target_parity
    # Spin/color-full point source on a site of the source parity, compact
    # layout [2,4,3,...]. The origin is even; parity 1 needs [1,0,0,0].
    point_site = [1, 0, 0, 0] if source_parity == 1 else [0, 0, 0, 0]
    source_global = torch.zeros(
        (2, 4, 3, *lattice_size[:3], lattice_size[3] // 2), dtype=dtype)
    source_global[(source_parity, slice(None), slice(None), *point_site)] = \
        1.0 + 0.0j
    origin = _rank_origin(grid, local, rank)
    if not args.gauge_input:
        gauge = _localize(gauge_global, origin, local,
                          compact_time=True).to(device)
    source = _localize(source_global, origin, local,
                       compact_time=True).to(device)
    build_seconds = time.perf_counter() - started

    # A clover session must be initialized with plan 2: applyCloversQcu builds
    # the term/inverse inside the set, and the CUDA backend aborts if the set
    # was initialized as a plain Wilson set (DCU job 75749097, HSA abort).
    # The Schur entry needs plan 1 (BiStabCG/CG); under a plan-0 set it
    # MPI_ABORTs (H2 attempts, logs/v2026121404.txt §5).
    if args.kernel == "clover":
        plan = define._SET_PLAN2_
    elif args.kernel == "schur":
        plan = define._SET_PLAN1_
    else:
        plan = define._SET_PLAN0_
    csw = 0.0 if args.kernel == "schur" else 1.0
    runtime = QcuRuntime.from_lattice(
        local, mass=float(args.mass), csw=csw, atol=1.0e-6,
        sigma=float(args.sigma), dtype=dtype, device=device, plan=plan,
        parity=target_parity, seed=int(args.seed), verbose=0, grid=grid,
        qcu_module=_load_backend(args.backend))
    entry = KERNEL_ENTRY[args.kernel]
    # A parity dslash with target parity 0 is fed by the odd source block; the
    # Schur entry consumes the target block itself (same-parity in/out).
    kernel_source = source[source_parity].contiguous()
    output = torch.empty_like(kernel_source)
    clover_shape = (4, 3, 4, 3, *local[:3], local[3] // 2)
    term = torch.empty(clover_shape, dtype=dtype, device=device) \
        if args.kernel == "clover" else None
    inverse = torch.empty(clover_shape, dtype=dtype, device=device) \
        if args.kernel == "clover" else None

    def one_call(session: object) -> float:
        if args.backend == "dcu":
            torch.cuda.synchronize(device)
        begin = time.perf_counter()
        session(entry, output, kernel_source, gauge)
        if args.backend == "dcu":
            torch.cuda.synchronize(device)
        return time.perf_counter() - begin

    with runtime.session(synchronize=True) as session:
        if term is not None:
            # applyCloverDslashQcu (A^{-1} D_W) needs the clover term and its
            # inverse registered in this slot first.
            session("applyCloversQcu", term, inverse, gauge)
        for _ in range(int(args.warmup)):
            one_call(session)
        samples = [one_call(session) for _ in range(int(args.calls))]

    if args.dump:
        import numpy as _np
        payload = {
            "output": output.detach().to("cpu").numpy(),
            "source": kernel_source.detach().to("cpu").numpy(),
            "gauge": gauge.detach().to("cpu").numpy(),
        }
        if term is not None:
            payload["term"] = term.detach().to("cpu").numpy()
            payload["inverse"] = inverse.detach().to("cpu").numpy()
        _np.savez(f"{args.dump}_rank{rank}.npz", **payload)

    # Global wall is the slowest rank's median: MPI kernels finish together.
    local_median = float(statistics.median(samples))
    local_min = float(min(samples))
    global_median, global_min = comm.allreduce(local_median, op=MPI.MAX), \
        comm.allreduce(local_min, op=MPI.MAX)
    per_rank = comm.allgather({
        "rank": int(rank),
        "device_index": str(device),
        "median_seconds": local_median,
        "min_seconds": local_min,
    })
    sites_per_call = int(torch.tensor(local).prod()) // 2
    total_sites = sites_per_call * size
    flops_per_call = KERNEL_FLOPS[args.kernel] * total_sites
    bytes_per_call = KERNEL_COMPLEX[args.kernel] * element_bytes * total_sites
    source_spec = {"kind": "point-full", "site": point_site,
                   "target_parity": target_parity,
                   "source_parity": source_parity}
    record = {
        "kind": "hw_ratio_measure",
        "status": "PASS",
        "backend": args.backend,
        "kernel": args.kernel,
        "entry": entry,
        "protocol": "QcuRuntime.session (one applyInit/applyEnd, sync per call)",
        "lattice": list(lattice_size),
        "local_lattice": list(local),
        "grid": list(grid),
        "mpi_size": size,
        "dtype": args.dtype,
        "threads": int(args.threads),
        "calls": int(args.calls),
        "warmup": int(args.warmup),
        "seed": int(args.seed),
        "mass": float(args.mass),
        "kappa": runtime.kappa,
        "gauge_sigma": float(args.sigma),
        "source": source_spec,
        "sites_per_call_total": total_sites,
        "flops_per_site": KERNEL_FLOPS[args.kernel],
        "complex_per_site": KERNEL_COMPLEX[args.kernel],
        "wall_seconds": {
            "median_rank0": local_median,
            "min_rank0": local_min,
            "global_median": float(global_median),
            "global_min": float(global_min),
            "samples_rank0": samples,
        },
        "per_rank": per_rank,
        "flops_per_second": flops_per_call / float(global_median),
        "logical_bytes_per_second": bytes_per_call / float(global_median),
        "build_seconds": build_seconds,
        "hardware": _cpu_identity(),
        "device_index": str(device),
        # Never probe torch.cuda on the CPU backend: the base PyPI torch in the
        # compute-node environment calls cudaGetDeviceCount() through the DTK
        # libcuda shim and segfaults (jobs 75745995/75745996).
        "device": _device_identity(torch) if args.backend == "dcu" else {},
        "library": _resolve_library(args.backend),
        "env": {name: os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "KUPL_OMP_THREADS", "OMP_DYNAMIC",
                 "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = json.dumps(record, indent=2, sort_keys=True)
    if args.output and rank == 0:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    if rank == 0:
        print(payload)
    return 0


def _measure_solve_wilson(args: argparse.Namespace) -> int:
    """Time one complete Wilson BiStabCG solve.

    The wall covers every iteration's parity dslash, the halo exchange and the
    global reductions, so this production-shaped row closes the H2
    halo/reduction phases without a separate probe. Iteration counts are read
    back with ``getCloverBistabCgIterationsQcu``; both backends must agree on
    them for the wall comparison to be meaningful.
    """
    import pyqcu.cann as _torch
    from pyqcu import lattice, tools
    from pyqcu.cuda import QcuRuntime, define
    from mpi4py import MPI

    torch = _torch.torch
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    grid = tuple(int(value) for value in args.grid)
    if len(grid) != 4 or any(value <= 0 for value in grid):
        raise SystemExit("--grid must contain four positive integers")
    if int(torch.tensor(grid).prod()) != size:
        raise SystemExit(f"--grid {grid} implies "
                         f"{int(torch.tensor(grid).prod())} ranks but MPI "
                         f"size is {size}")
    lattice_size = tuple(int(value) for value in args.lattice)
    if len(lattice_size) != 4 or any(
            value <= 0 or value % 2 for value in lattice_size):
        raise SystemExit("--lattice must contain four positive even extents")
    local = tuple(value // grid[axis]
                  for axis, value in enumerate(lattice_size))
    if any(value <= 0 or value % 2 for value in local):
        raise SystemExit(f"grid {grid} does not split {lattice_size} into "
                         "positive even local extents")
    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    device = torch.device("cpu")
    if args.backend == "dcu":
        index = args.device
        if index == "auto":
            index = int(os.environ.get("PYQCU_MPI_DEVICE_ID")
                        or os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
                        or os.environ.get("SLURM_LOCALID") or 0)
        device = torch.device(f"cuda:{index}")
    element_bytes = 8 if args.dtype == "c64" else 16

    started = time.perf_counter()
    if args.gauge_input:
        import numpy as _np
        gauge_path = str(args.gauge_input).format(rank=int(rank))
        with _np.load(gauge_path) as _packed:
            gauge = torch.from_numpy(_packed["gauge"]).to(device)
    else:
        full_gauge = torch.empty((3, 3, 4, *lattice_size), dtype=dtype)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(args.seed))
            lattice.generate_gauge_field(full_gauge, sigma=float(args.sigma),
                                         seed=int(args.seed), verbose=False)
        gauge_global = tools.oooxyzt2poooxyzt(full_gauge).contiguous()
    # Spin/color-full point source at the origin; the solver works on both
    # parity blocks of the compact field.
    source_global = torch.zeros(
        (2, 4, 3, *lattice_size[:3], lattice_size[3] // 2), dtype=dtype)
    source_global[0, :, :, 0, 0, 0, 0] = 1.0 + 0.0j
    origin = _rank_origin(grid, local, rank)
    if not args.gauge_input:
        gauge = _localize(gauge_global, origin, local,
                          compact_time=True).to(device)
    source = _localize(source_global, origin, local,
                       compact_time=True).to(device)
    build_seconds = time.perf_counter() - started

    runtime = QcuRuntime.from_lattice(
        local, mass=float(args.mass), csw=0.0, atol=float(args.atol),
        sigma=float(args.sigma), dtype=dtype, device=device,
        plan=define._SET_PLAN1_, parity=0, max_iter=int(args.max_iter),
        seed=int(args.seed), verbose=0, grid=grid,
        qcu_module=_load_backend(args.backend))
    output = torch.empty_like(source)

    with runtime.session(synchronize=True) as session:
        def one_call() -> tuple[float, int]:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            session("applyWilsonBistabCgQcu", output, source, gauge)
            iterations = int(session.read("getCloverBistabCgIterationsQcu"))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return time.perf_counter() - begin, iterations

        for _ in range(int(args.warmup)):
            one_call()
        samples = [one_call() for _ in range(int(args.calls))]

    if args.dump:
        import numpy as _np
        _np.savez(f"{args.dump}_rank{rank}.npz",
                  output=output.detach().to("cpu").numpy(),
                  source=source.detach().to("cpu").numpy())

    walls = [wall for wall, _ in samples]
    iterations_per_call = [count for _, count in samples]
    iteration_counts = comm.allgather(int(iterations_per_call[-1]))
    local_median = float(statistics.median(walls))
    local_min = float(min(walls))
    global_median, global_min = comm.allreduce(local_median, op=MPI.MAX), \
        comm.allreduce(local_min, op=MPI.MAX)
    per_rank = comm.allgather({
        "rank": int(rank),
        "device_index": str(device),
        "median_seconds": local_median,
        "min_seconds": local_min,
        "iterations": int(iterations_per_call[-1]),
    })
    total_sites = int(torch.tensor(local).prod()) // 2 * size
    flops_per_call = KERNEL_FLOPS["wilson"] * total_sites
    bytes_per_call = KERNEL_COMPLEX["wilson"] * element_bytes * total_sites
    iterations = int(iterations_per_call[-1])
    record = {
        "kind": "hw_ratio_measure",
        "status": "PASS",
        "backend": args.backend,
        "kernel": args.kernel,
        "entry": KERNEL_ENTRY[args.kernel],
        "protocol": "QcuRuntime.session; full Wilson BiStabCG solve "
                    "(plan 1, cold start, params[57]=0)",
        "lattice": list(lattice_size),
        "local_lattice": list(local),
        "grid": list(grid),
        "mpi_size": size,
        "dtype": args.dtype,
        "threads": int(args.threads),
        "calls": int(args.calls),
        "warmup": int(args.warmup),
        "seed": int(args.seed),
        "mass": float(args.mass),
        "kappa": runtime.kappa,
        "atol": float(args.atol),
        "max_iter": int(args.max_iter),
        "iterations": iterations,
        "iterations_per_call": iterations_per_call,
        "iterations_all_ranks": iteration_counts,
        "iterations_consistent": len(set(iteration_counts)) == 1,
        "gauge_sigma": float(args.sigma),
        "source": {"kind": "point-full", "site": [0, 0, 0, 0],
                   "parity": 0},
        "sites_per_call_total": total_sites,
        "flops_per_site": KERNEL_FLOPS["wilson"],
        "complex_per_site": KERNEL_COMPLEX["wilson"],
        "flops_per_second": flops_per_call * iterations / float(global_median),
        "logical_bytes_per_second":
            bytes_per_call * iterations / float(global_median),
        "wall_seconds": {
            "median_rank0": local_median,
            "min_rank0": local_min,
            "global_median": float(global_median),
            "global_min": float(global_min),
            "samples_rank0": walls,
        },
        "per_rank": per_rank,
        "build_seconds": build_seconds,
        "hardware": _cpu_identity(),
        "device_index": str(device),
        "device": _device_identity(torch) if args.backend == "dcu" else {},
        "library": _resolve_library(args.backend),
        "env": {name: os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "KUPL_OMP_THREADS", "OMP_DYNAMIC",
                 "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = json.dumps(record, indent=2, sort_keys=True)
    if args.output and rank == 0:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    if rank == 0:
        print(payload)
    return 0


def _measure_coarse_wide(args: argparse.Namespace) -> int:
    """Time the 33-tensor coarse operator on both backends.

    The wide coarse operator consumes MG tensors instead of a gauge field, so
    it bypasses QcuRuntime and follows the raw contract of
    ``cpp/kupl/qcu/tests/test_multigrid.py::run_coarse_dslash_test``: one
    ``applyInitQcu`` with the coarse geometry in ``params[_MG_LEVEL1_*]``,
    then ``applyMultigridCoarseDslashWideQcu(out, src, sitting, hop_nn,
    hop_diag, set_ptrs, params)``. Tensors are random with the production
    shapes (E coarse DOFs per site); this row measures the apply cost only.
    """
    import pyqcu.cann as _torch
    from pyqcu.cuda import define
    from mpi4py import MPI

    torch = _torch.torch
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    grid = tuple(int(value) for value in args.grid)
    if len(grid) != 4 or any(value <= 0 for value in grid):
        raise SystemExit("--grid must contain four positive integers")
    if int(torch.tensor(grid).prod()) != size:
        raise SystemExit(f"--grid {grid} implies "
                         f"{int(torch.tensor(grid).prod())} ranks but MPI "
                         f"size is {size}")
    coarse = tuple(int(value) for value in args.coarse_lattice)
    if len(coarse) != 4 or any(value <= 0 for value in coarse):
        raise SystemExit("--coarse-lattice must contain four positive "
                         "integers")
    local = tuple(value // grid[axis] for axis, value in enumerate(coarse))
    if any(value <= 0 for value in local):
        raise SystemExit(f"grid {grid} does not split {coarse}")
    if int(args.coarse_e) <= 0:
        raise SystemExit("--coarse-e must be positive")

    dtype = torch.complex64 if args.dtype == "c64" else torch.complex128
    data_type = int(define.epytd(dtype).item())
    element_bytes = 8 if args.dtype == "c64" else 16
    device = torch.device("cpu")
    if args.backend == "dcu":
        index = args.device
        if index == "auto":
            index = int(os.environ.get("PYQCU_MPI_DEVICE_ID")
                        or os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
                        or os.environ.get("SLURM_LOCALID") or 0)
        device = torch.device(f"cuda:{index}")
    qcu = _load_backend(args.backend)
    E = int(args.coarse_e)

    params = torch.zeros(define._PARAMS_SIZE_, dtype=torch.int32)
    params[define._LAT_X_] = local[0]
    params[define._LAT_Y_] = local[1]
    params[define._LAT_Z_] = local[2]
    params[define._LAT_T_] = local[3]
    params[define._LAT_XYZT_] = int(torch.tensor(local).prod())
    params[define._GRID_X_] = grid[0]
    params[define._GRID_Y_] = grid[1]
    params[define._GRID_Z_] = grid[2]
    params[define._GRID_T_] = grid[3]
    params[define._NODE_RANK_] = int(rank)
    params[define._NODE_SIZE_] = int(size)
    params[define._MAX_ITER_] = 200
    params[define._DATA_TYPE_] = data_type
    params[define._SET_PLAN_] = define._SET_PLAN0_
    params[define._MG_LEVEL1_E_] = E
    params[define._MG_LEVEL1_X_] = local[0]
    params[define._MG_LEVEL1_Y_] = local[1]
    params[define._MG_LEVEL1_Z_] = local[2]
    params[define._MG_LEVEL1_T_] = local[3]
    params = params.contiguous()
    argv = define.make_argv(float(args.mass), atol=1.0e-6,
                            sigma=float(args.sigma), csw=0.0,
                            data_type=data_type).contiguous()
    set_ptrs = torch.zeros(define._SET_PTRS_SIZE_,
                           dtype=torch.int64).contiguous()

    started = time.perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(args.seed))
        # Generate on the host and move afterwards: torch.randn on a CUDA
        # device draws from the device RNG, so CPU and DCU ranks would not
        # see the same coarse operator and an element-wise comparison would
        # be meaningless.
        source = torch.randn((E, *local), dtype=dtype).to(device)
        sitting = torch.randn((E, E, *local), dtype=dtype).to(device)
        hop_nn = torch.randn((2, 4, E, E, *local), dtype=dtype).to(device)
        hop_diag = torch.randn((2, 2, 6, E, E, *local), dtype=dtype).to(
            device)
    output = torch.empty((E, *local), dtype=dtype, device=device)
    build_seconds = time.perf_counter() - started

    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.synchronize(device)
    qcu.applyInitQcu(set_ptrs, params, argv)
    try:
        def one_call() -> float:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            qcu.applyMultigridCoarseDslashWideQcu(
                output, source, sitting, hop_nn, hop_diag, set_ptrs, params)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return time.perf_counter() - begin

        for _ in range(int(args.warmup)):
            one_call()
        samples = [one_call() for _ in range(int(args.calls))]
    finally:
        qcu.applyEndQcu(set_ptrs, params)

    if args.dump:
        import numpy as _np
        payload = {
            "output": output.detach().to("cpu").numpy(),
            "source": source.detach().to("cpu").numpy(),
        }
        if not getattr(args, "dump_minimal", False):
            payload["sitting"] = sitting.detach().to("cpu").numpy()
            payload["hop_nn"] = hop_nn.detach().to("cpu").numpy()
            payload["hop_diag"] = hop_diag.detach().to("cpu").numpy()
        _np.savez(f"{args.dump}_rank{rank}.npz", **payload)

    local_median = float(statistics.median(samples))
    local_min = float(min(samples))
    global_median, global_min = comm.allreduce(local_median, op=MPI.MAX), \
        comm.allreduce(local_min, op=MPI.MAX)
    per_rank = comm.allgather({
        "rank": int(rank),
        "device_index": str(device),
        "median_seconds": local_median,
        "min_seconds": local_min,
    })
    sites_per_call = int(torch.tensor(coarse).prod())
    flops_per_site = 33 * E * E * 8
    complex_per_site = 33 * E * E + 2 * E
    flops_per_call = flops_per_site * sites_per_call
    bytes_per_call = complex_per_site * element_bytes * sites_per_call
    record = {
        "kind": "hw_ratio_measure",
        "status": "PASS",
        "backend": args.backend,
        "kernel": args.kernel,
        "entry": KERNEL_ENTRY[args.kernel],
        "protocol": "raw applyInitQcu/applyEndQcu; MG coarse-wide params "
                    "(_MG_LEVEL1_E_/XYZ T, _SET_PLAN0_)",
        "lattice": list(coarse),
        "local_lattice": list(local),
        "grid": list(grid),
        "mpi_size": size,
        "dtype": args.dtype,
        "threads": int(args.threads),
        "calls": int(args.calls),
        "warmup": int(args.warmup),
        "seed": int(args.seed),
        "mass": float(args.mass),
        "gauge_sigma": float(args.sigma),
        "coarse_e": E,
        "source": {"kind": "random-normal", "generator": "torch.randn"},
        "sites_per_call_total": sites_per_call,
        "flops_per_site": flops_per_site,
        "complex_per_site": complex_per_site,
        "wall_seconds": {
            "median_rank0": local_median,
            "min_rank0": local_min,
            "global_median": float(global_median),
            "global_min": float(global_min),
            "samples_rank0": samples,
        },
        "per_rank": per_rank,
        "flops_per_second": flops_per_call / float(global_median),
        "logical_bytes_per_second": bytes_per_call / float(global_median),
        "build_seconds": build_seconds,
        "hardware": _cpu_identity(),
        "device_index": str(device),
        "device": _device_identity(torch) if args.backend == "dcu" else {},
        "library": _resolve_library(args.backend),
        "env": {name: os.environ.get(name) for name in
                ("OMP_NUM_THREADS", "KUPL_OMP_THREADS", "OMP_DYNAMIC",
                 "SLURM_JOB_ID", "SLURM_NTASKS", "SLURM_CPUS_PER_TASK")},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = json.dumps(record, indent=2, sort_keys=True)
    if args.output and rank == 0:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    if rank == 0:
        print(payload)
    return 0


def judge(args: argparse.Namespace) -> int:
    cpu = json.loads(Path(args.cpu).read_text(encoding="utf-8"))
    dcu = json.loads(Path(args.dcu).read_text(encoding="utf-8"))
    for name, record in (("cpu", cpu), ("dcu", dcu)):
        if record.get("kind") != "hw_ratio_measure" or \
                record.get("status") != "PASS":
            raise SystemExit(f"{name} record is not a completed measurement")
    # R_hw must come from the reference (same-kernel) hardware records, while
    # the --cpu/--dcu records identify the phase under test. Without the
    # override both roles are the same records.
    ratio_cpu = cpu if args.hw_cpu is None else json.loads(
        Path(args.hw_cpu).read_text(encoding="utf-8"))
    ratio_dcu = dcu if args.hw_dcu is None else json.loads(
        Path(args.hw_dcu).read_text(encoding="utf-8"))
    for name, record in (("hw_cpu", ratio_cpu), ("hw_dcu", ratio_dcu)):
        if record.get("kind") != "hw_ratio_measure" or \
                record.get("status") != "PASS":
            raise SystemExit(f"{name} record is not a completed measurement")
    for field in ("kernel", "dtype", "lattice", "flops_per_site",
                  "complex_per_site", "coarse_e"):
        if cpu.get(field) != dcu.get(field):
            raise SystemExit(
                f"records differ in {field}: cpu={cpu.get(field)!r} "
                f"dcu={dcu.get(field)!r}; R_hw needs one configuration")
    ratio_flops = float(ratio_dcu["flops_per_second"]) / float(
        ratio_cpu["flops_per_second"])
    ratio_bytes = float(ratio_dcu["logical_bytes_per_second"]) / float(
        ratio_cpu["logical_bytes_per_second"])
    ratio = ratio_bytes if args.ratio == "bytes" else ratio_flops
    summary = {
        "kind": "hw_ratio_judge",
        "cpu": {"backend": cpu["backend"], "lattice": cpu["lattice"],
                "grid": cpu["grid"], "threads": cpu["threads"],
                "mpi_size": cpu["mpi_size"],
                "flops_per_second": cpu["flops_per_second"],
                "logical_bytes_per_second":
                    cpu["logical_bytes_per_second"],
                "wall_seconds_global": cpu["wall_seconds"]["global_median"],
                "hardware": cpu["hardware"], "library": cpu["library"]},
        "dcu": {"backend": dcu["backend"], "lattice": dcu["lattice"],
                "grid": dcu["grid"], "threads": dcu["threads"],
                "mpi_size": dcu["mpi_size"],
                "flops_per_second": dcu["flops_per_second"],
                "logical_bytes_per_second":
                    dcu["logical_bytes_per_second"],
                "wall_seconds_global": dcu["wall_seconds"]["global_median"],
                "device": dcu["device"], "library": dcu["library"]},
        "r_hw_flops": ratio_flops,
        "r_hw_logical_bytes": ratio_bytes,
        "r_hw_used": ratio,
        "ratio_basis": args.ratio,
        "r_hw_kernel": ratio_dcu.get("kernel"),
        "r_hw_records": {"cpu": ratio_cpu.get("library"),
                         "dcu": ratio_dcu.get("library")},
        "rows": [],
    }
    failed = False
    for row in args.row or ():
        try:
            name, cuda_wall, kupl_wall = row.split(":", 2)
            cuda_value, kupl_value = float(cuda_wall), float(kupl_wall)
        except ValueError:
            raise SystemExit(
                f"--row {row!r} must be NAME:CUDA_WALL:KUPL_WALL") from None
        limit = cuda_value * ratio
        passed = kupl_value <= limit
        failed = failed or not passed
        summary["rows"].append({
            "name": name, "cuda_wall": cuda_value, "kupl_wall": kupl_value,
            "limit": limit, "margin": limit - kupl_value,
            "verdict": "PASS" if passed else "FAIL",
        })
    payload = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    print(payload)
    return 1 if failed else 0


def compare_fields(args: argparse.Namespace) -> int:
    """Element-wise cross-backend comparison of ``--dump`` files.

    Inputs are generated on the host by ``measure`` and must be bitwise
    identical across backends (max_abs == 0); operator outputs are compared
    against a dtype-specific relative tolerance derived from floating-point
    round-off (c64 1e-5, c128 1e-13).  Bitwise identity is not expected for
    the outputs because KUPL and CUDA accumulate in different orders.
    """
    import numpy as np

    rel_tol = float(args.rel_tol) if args.rel_tol is not None else (
        1.0e-13 if args.dtype == "c128" else 1.0e-5)
    ranks = int(args.ranks) if getattr(args, "ranks", None) else None
    if ranks is None:
        pair_paths = [(str(args.left), str(args.right))]
    else:
        pair_paths = [
            (f"{args.left}_rank{r}.npz", f"{args.right}_rank{r}.npz")
            for r in range(ranks)
        ]
    input_keys = ("source", "gauge", "sitting", "hop_nn", "hop_diag")
    output_keys = ("output", "term", "inverse", "solution")
    fields: dict[str, Any] = {}
    ok = True
    rank_reports: list[dict[str, Any]] = []
    for left_path, right_path in pair_paths:
        left = np.load(left_path)
        right = np.load(right_path)
        rank_ok = True
        rank_fields: dict[str, Any] = {}
        for key in input_keys + output_keys:
            if key not in left or key not in right:
                continue
            a = np.asarray(left[key]).astype(
                np.complex128 if np.iscomplexobj(left[key]) else np.float64)
            b = np.asarray(right[key]).astype(a.dtype)
            if a.shape != b.shape:
                rank_fields[key] = {"status": "FAIL",
                                    "reason": f"shape {a.shape} != {b.shape}"}
                rank_ok = False
                continue
            diff = np.abs(a - b)
            max_abs = float(diff.max()) if diff.size else 0.0
            scale = max(float(np.abs(a).max()) if a.size else 0.0,
                        float(np.abs(b).max()) if b.size else 0.0, 1.0e-30)
            max_rel = max_abs / scale
            if key in input_keys:
                field_ok = max_abs == 0.0
                tolerance = 0.0
            else:
                field_ok = max_rel <= rel_tol
                tolerance = rel_tol
            rank_fields[key] = {
                "status": "PASS" if field_ok else "FAIL",
                "max_abs": max_abs,
                "max_abs_rel": max_rel,
                "scale": scale,
                "tolerance": tolerance,
                "shape": list(a.shape),
            }
            rank_ok = rank_ok and field_ok
        rank_reports.append({
            "left": left_path,
            "right": right_path,
            "status": "PASS" if rank_ok else "FAIL",
            "fields": rank_fields,
        })
        ok = ok and rank_ok
        rank_index = len(rank_reports) - 1
        for key, value in rank_fields.items():
            previous = fields.get(key)
            if previous is None:
                fields[key] = dict(value, worst_rank=rank_index)
                continue
            if previous.get("status") == "FAIL" or \
                    value.get("status") == "FAIL":
                if value.get("status") == "FAIL":
                    fields[key] = dict(value, worst_rank=rank_index)
                continue
            if key in input_keys:
                worst_abs = max(previous["max_abs"], value["max_abs"])
                merged = dict(previous)
                merged["max_abs"] = worst_abs
                merged["max_abs_rel"] = worst_abs / min(previous["scale"],
                                                         value["scale"])
                merged["status"] = "PASS" if worst_abs == 0.0 else "FAIL"
                if worst_abs > previous["max_abs"]:
                    merged["worst_rank"] = rank_index
                fields[key] = merged
            elif value["max_abs_rel"] > previous["max_abs_rel"]:
                fields[key] = dict(value, worst_rank=rank_index)
    report = {
        "kind": "hw_ratio_compare",
        "status": "PASS" if ok else "FAIL",
        "left": str(args.left),
        "right": str(args.right),
        "dtype": args.dtype,
        "rel_tolerance": rel_tol,
        "ranks": ranks,
        "fields": fields,
    }
    if ranks is not None:
        report["rank_reports"] = rank_reports
    payload = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    print(payload)
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    measure_parser = subparsers.add_parser(
        "measure", help="run the dslash microbenchmark on this rank set")
    measure_parser.add_argument("--backend", choices=("cpu", "dcu"),
                                required=True)
    measure_parser.add_argument("--lattice", nargs=4, type=int,
                                default=(16, 16, 16, 32),
                                help="global lattice (default 16 16 16 32)")
    measure_parser.add_argument("--grid", nargs=4, type=int,
                                default=(1, 1, 1, 1),
                                help="MPI process grid; product must equal "
                                     "the MPI size")
    measure_parser.add_argument("--threads", type=int, default=4,
                                help="OpenMP threads per rank (<=4 per the "
                                     "cluster rule)")
    measure_parser.add_argument("--dtype", choices=("c64", "c128"),
                                default="c64")
    measure_parser.add_argument(
        "--kernel", choices=tuple(KERNEL_ENTRY), default="wilson",
        help="wilson: bare parity dslash; clover: A^-1 D_W; "
             "schur: BiStabCG Schur entry (two hopping sums); "
             "coarse-wide: 33-tensor coarse operator (own MG contract); "
             "solve-wilson: one complete Wilson BiStabCG solve")
    measure_parser.add_argument(
        "--atol", type=float, default=1.0e-6,
        help="solver tolerance for --kernel solve-wilson")
    measure_parser.add_argument(
        "--max-iter", type=int, default=1000,
        help="iteration cap for --kernel solve-wilson")
    measure_parser.add_argument(
        "--coarse-lattice", nargs=4, type=int, default=(8, 8, 8, 16),
        help="global coarse lattice for --kernel coarse-wide "
             "(default 8 8 8 16)")
    measure_parser.add_argument(
        "--coarse-e", type=int, default=48,
        help="coarse DOF per site for --kernel coarse-wide "
             "(default 48 = 12 x 4 null vectors)")
    measure_parser.add_argument("--calls", type=int, default=20)
    measure_parser.add_argument("--warmup", type=int, default=3)
    measure_parser.add_argument("--mass", type=float, default=0.05)
    measure_parser.add_argument("--sigma", type=float, default=0.12)
    measure_parser.add_argument("--seed", type=int, default=42)
    measure_parser.add_argument("--device", default="auto",
                                help="DCU device for --backend dcu; auto uses "
                                     "PYQCU_MPI_DEVICE_ID or SLURM_LOCALID")
    measure_parser.add_argument("--output", type=Path)
    measure_parser.add_argument(
        "--gauge-input", type=str, default=None,
        help="load the local compact gauge from an earlier --dump npz "
             "instead of generating it; a {rank} placeholder selects "
             "<prefix>_rankR.npz per MPI rank for multi-rank identity")
    measure_parser.add_argument(
        "--dump", type=str, default=None,
        help="write the final fields to <dump>_rank<N>.npz for the "
             "cross-backend element-wise compare subcommand")
    measure_parser.add_argument(
        "--dump-minimal", action="store_true",
        help="coarse-wide only: dump output and source instead of the huge "
             "coarse stencil tensors (fixed-input parity check)")
    measure_parser.set_defaults(function=measure)

    judge_parser = subparsers.add_parser(
        "judge", help="combine records and judge kupl_wall <= cuda_wall*R_hw")
    judge_parser.add_argument("--cpu", type=Path, required=True)
    judge_parser.add_argument("--dcu", type=Path, required=True)
    judge_parser.add_argument(
        "--hw-cpu", type=Path, default=None,
        help="reference CPU record that defines R_hw (default: --cpu)")
    judge_parser.add_argument(
        "--hw-dcu", type=Path, default=None,
        help="reference DCU record that defines R_hw (default: --dcu)")
    judge_parser.add_argument("--ratio", choices=("flops", "bytes"),
                              default="flops")
    judge_parser.add_argument("--row", action="append", default=[],
                              metavar="NAME:CUDA_WALL:KUPL_WALL")
    judge_parser.add_argument("--output", type=Path)
    judge_parser.set_defaults(function=judge)

    compare_parser = subparsers.add_parser(
        "compare", help="element-wise compare of two --dump files")
    compare_parser.add_argument("--left", type=Path, required=True)
    compare_parser.add_argument("--right", type=Path, required=True)
    compare_parser.add_argument("--dtype", choices=("c64", "c128"),
                                default="c64")
    compare_parser.add_argument(
        "--ranks", type=int, default=None,
        help="compare per-rank dump pairs <left>_rank0..N-1.npz vs "
             "<right>_rank0..N-1.npz and report the worst field across ranks")
    compare_parser.add_argument("--rel-tol", type=float, default=None,
                                help="override the dtype default "
                                     "(c64 1e-5, c128 1e-13)")
    compare_parser.add_argument("--output", type=Path)
    compare_parser.set_defaults(function=compare_fields)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "measure":
        if args.calls <= 0:
            raise SystemExit("--calls must be positive")
        if args.warmup < 0:
            raise SystemExit("--warmup must be nonnegative")
        if args.threads <= 0:
            raise SystemExit("--threads must be positive")
    return int(args.function(args))


if __name__ == "__main__":
    sys.exit(main())
