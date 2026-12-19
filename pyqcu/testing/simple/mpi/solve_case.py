#!/usr/bin/env python3
"""Launch a small MPI QCU Clover-MG solve from a PyQUDA LIME gauge.

The public entry point prepares one small gauge/source pair, optionally builds
the shared 33-tensor coarse hierarchy, then launches the MPI worker. KUPL uses
4D MPI domain decomposition plus OpenMP; CUDA uses one MPI rank per visible
GPU. This is distinct from ``MultiGpuMultigrid``, which replicates a complete
solve in one process and is intended for throughput/consistency studies.

WARNING (2026-12-17 third severe measurement error): in-run MG hierarchies
built by _build_cuda_null_vectors were silently corrupted because
clover_odd_inv aliased clover_even_inv while the symmetric BiCGStab
preconditioner consumed it as A_oo^{-1}; mu10 took 1934 it / 9.34 s with
FGMRES-GATE disabling the preconditioner instead of ~51 it / 1.94 s.  The
null-vector C++ builder now forces SYMMETRIC=0/EVEN=0 and the solver fails
closed on aliasing.  Before publishing any qcu MG result check
preconditioner_gate_events==0 / gate_disabled==False and run an explicit-cache
vs in-run A/B; see logs/v202612172050.txt.

Default configuration (2026-12-18): `--backend cuda` (qcu-mg) defaults to the
measured-best Legacy-MG configuration of the 2026-12-17 aligned AC9R v3 matrix
(`mg_best`, see docs/kunshan_pyquda_pyqucu_benchmark.md §6.10.1): E20
(--dof 12 20), --mg-grid 4 4 4 4, --nv-iters 3, FGMRES+MR, --mu-pre 0
--mu-post 20, --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5, in-run
hierarchy, --tune-solver (11 candidates, cached), --max-iter 5000, solver
target 5e-7 (c64) / 5e-9 (c128) with acceptance gate 1e-6 / 1e-8, and c128
also enables PYQCU_MG_COARSE_C64=1 / PYQCU_MG_FINE64=1 unless those variables
are explicitly set.  KUPL/Torch keep their historical small-lattice defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from pyqcu.tools._legacy_mg_cache import (
    file_sha256,
    is_legacy_mg_ranked_cache,
    legacy_mg_cache_identity,
    legacy_mg_cache_shapes,
    legacy_mg_geometry,
    logical_array_sha256,
    TRANSITION_NULL_VECTOR_BUILDER,
    null_vector_builder,
    read_legacy_mg_ranked_manifest,
    validate_legacy_mg_cache,
)

from pyqcu.testing.simple._common import (
    DATA_DIR,
    json_safe,
    read_h5_metadata,
    resolve_path,
    write_h5,
    write_json,
)
from pyqcu.testing.simple._runner import libqcu_environment
from pyqcu.testing.simple.mpi._common import (
    DEFAULT_LIME,
    is_lime_file,
    lime_metadata,
    mass_and_csw,
    read_gauge,
    read_source,
    resolve_grid,
    validate_lattice,
)
from pyqcu.testing.simple.mpi._entrypoint import (
    benchmark_environment,
    require_launcher_singleton,
)
from pyqcu.testing.simple.mpi.mpi_ranks_power_of_two import validate_rank_count


REPO = Path(__file__).resolve().parents[4]
BUILD_CACHE = REPO / "pyqcu" / "testing" / "simple" / "build_full_mg_cache.py"
#: One cache root per Galerkin transition.  ``--coarse-cache`` names transition
#: 1 and every repeated ``--coarse-cache-level`` names the next one, in order.
COARSE_CACHE_LEVEL_OPTION = "--coarse-cache-level"
#: Galerkin bridge builder for transitions >= 2 (probes the parent stencil).
GALERKIN_TRANSITION_MODULE = "pyqcu.testing.simple.mg_transition"


def _input_metadata(path: Path) -> dict[str, Any]:
    if is_lime_file(path):
        return lime_metadata(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        return read_h5_metadata(path)
    return {}


def _local_numa_count() -> int | None:
    """Return local online NUMA domains without requiring numactl."""
    try:
        text = Path("/sys/devices/system/node/online").read_text(
            encoding="ascii").strip()
    except OSError:
        return None
    count = 0
    try:
        for part in text.split(","):
            if "-" in part:
                start, stop = (int(value) for value in part.split("-", 1))
                count += stop - start + 1
            elif part:
                count += 1
    except ValueError:
        return None
    return count or None


def _case_tag(path: Path, lattice: Sequence[int], mass: float, csw: float,
              seed: int, dtype: str) -> str:
    try:
        stat = path.stat()
        identity_path = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        identity_path = f"{path.absolute()}:missing-dry-run"
    identity = (
        f"{identity_path}:"
        f"{tuple(lattice)}:{mass:.12g}:{csw:.12g}:{seed}:{dtype}")
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem)
    lat = "x".join(str(value) for value in lattice)
    mass_tag = f"{mass:.6g}".replace("-", "m").replace(".", "p")
    return f"{stem}_{lat}_m{mass_tag}_s{seed}_{digest}"


def _materialize_case(args, dtype: np.dtype) -> dict[str, Any]:
    source_input = resolve_path(
        args.gauge or args.lime, Path(args.gauge or args.lime).expanduser())
    if not source_input.is_file():
        raise FileNotFoundError(source_input)
    lattice = validate_lattice(args.lat)

    gauge_direct = bool(getattr(args, "gauge_direct", False))
    source_direct = bool(getattr(args, "source_direct", False))
    if source_direct and not args.source:
        raise ValueError("--source-direct requires --source")
    if gauge_direct:
        if is_lime_file(source_input):
            expected_gauge_sha = str(
                getattr(args, "gauge_sha256", "") or "").strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", expected_gauge_sha):
                raise ValueError(
                    "--gauge-direct requires --gauge-sha256 "
                    "(64 lowercase hex digits)")
            metadata = lime_metadata(source_input)
            full = tuple(int(value) for value in metadata["lattice_xyzt"])
            if any(lattice[axis] > full[axis] for axis in range(4)):
                raise ValueError(
                    f"requested lattice {lattice} exceeds LIME lattice {full}")
            gauge_format = "LIME/SciDAC (direct rank slab)"
        elif source_input.suffix.lower() in (".h5", ".hdf5"):
            # Pre-smeared HDF5 gauge (e.g. the L64 stout field prepared once
            # by the windowed native-stout job): every rank reads only its
            # own slab, so the launcher must not materialise 19 GB first.
            metadata = read_h5_metadata(source_input)
            expected_gauge_sha = None
            gauge_format = "HDF5 (direct rank slab)"
        else:
            raise ValueError(
                "--gauge-direct requires a LIME or HDF5 gauge input")
        gauge_full = None
        gauge_stat = source_input.stat()
    else:
        gauge_full, metadata, gauge_format = read_gauge(
            source_input, lattice, dtype)
    mass, csw = mass_and_csw(metadata, args.mass, args.csw)
    # The reuse key must include the requested RHS identity: a second run in
    # the same work dir with a different --source (or generated vs file) used
    # to reuse the first run's source_global_*.h5 silently.
    if args.source:
        source_candidate = resolve_path(
            args.source, Path(args.source).expanduser())
        source_key = (f"{source_candidate}:{file_sha256(source_candidate)}"
                      if source_candidate.is_file() else str(source_candidate))
    else:
        source_key = f"generated:seed={int(args.seed)}"
    work_dir = (
        resolve_path(args.work_dir, Path(args.work_dir).expanduser())
        if args.work_dir else
        DATA_DIR / "mpi_simple" / _case_tag(
            source_input, lattice, mass, csw, args.seed, args.dtype))
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = work_dir / "case_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {
            "input": str(source_input),
            "lattice": list(lattice),
            "mass": mass,
            "csw": csw,
            "seed": int(args.seed),
            "dtype": args.dtype,
            "source_key": source_key,
        }
        if all(existing.get(key) == value for key, value in expected.items()):
            gauge_record = existing.get("gauge", {})
            source_record = existing.get("source", {})

            def _record_matches(record_path: Path,
                                record: dict[str, Any]) -> bool:
                if not record_path.is_file():
                    return False
                stat = record_path.stat()
                if record.get("direct"):
                    return (stat.st_size == record.get("bytes") and
                            stat.st_mtime_ns == record.get("mtime_ns"))
                # S2: stat fast path for the materialised gauge/source files
                # (PYQCU_CACHE_VERIFY=stat).  Records written before the
                # bytes/mtime fields existed still fall back to the digest.
                if (os.environ.get("PYQCU_CACHE_VERIFY") == "stat" and
                        record.get("bytes") is not None and
                        record.get("mtime_ns") is not None):
                    return (stat.st_size == record.get("bytes") and
                            stat.st_mtime_ns == record.get("mtime_ns"))
                return file_sha256(record_path) == record.get("sha256")

            gauge_existing = Path(str(gauge_record.get("path", "")))
            source_existing = Path(str(source_record.get("path", "")))
            if (_record_matches(gauge_existing, gauge_record) and
                    _record_matches(source_existing, source_record)):
                return {
                    **existing,
                    "work_dir": str(work_dir),
                    "manifest": str(manifest_path),
                    "gauge_path": str(gauge_existing),
                    "source_path": str(source_existing),
                    "gauge_sha256": (
                        gauge_record.get("sha256")
                        if gauge_record.get("direct") else None),
                }

    if gauge_direct:
        gauge_path = source_input
    else:
        gauge_path = work_dir / "gauge_global_c64.h5" if args.dtype == "c64" else \
            work_dir / "gauge_global_c128.h5"
        if args.dtype == "c128":
            gauge_path = work_dir / "gauge_global_c128.h5"
        write_h5(gauge_path, gauge_full, metadata={
            "backend_input": gauge_format,
            "source_path": str(source_input),
            "lattice": list(lattice),
            "mass": mass,
            "csw": csw,
            "layout": "[color,color,dir,x,y,z,t]",
            "note": "small prefix sub-volume; seams are not periodic",
        })

    if args.source_list is not None:
        # P4 campaign: N single-source files -> one batched staged source.
        # The worker then runs its existing MRHS loop, so the gauge, Clover
        # terms, coarse hierarchy and the process itself are loaded once for
        # the whole campaign instead of once per source job.
        if args.source:
            raise ValueError(
                "--source-list and --source are mutually exclusive")
        if source_direct:
            raise ValueError(
                "--source-list cannot be combined with --source-direct")
        if int(getattr(args, "num_src", 1)) > 1:
            raise ValueError(
                "--source-list defines its own source count; do not pass "
                "--num-src")
        list_path = resolve_path(
            args.source_list, Path(args.source_list).expanduser())
        if not list_path.is_file():
            raise FileNotFoundError(list_path)
        entries = [
            line.strip()
            for line in list_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not entries:
            raise ValueError(f"--source-list {list_path} is empty")
        source_paths = [
            resolve_path(entry, list_path.parent) for entry in entries]
        args.num_src = len(source_paths)
        source_metadata = {
            "source_list": str(list_path),
            "count": len(source_paths),
        }
        source_format = "HDF5 (source list)"
        source_provenance = [str(path) for path in source_paths]
    elif args.source:
        source_input_path = resolve_path(
            args.source, Path(args.source).expanduser())
        if not source_input_path.is_file():
            raise FileNotFoundError(source_input_path)
        if source_direct:
            import h5py

            with h5py.File(source_input_path, "r") as handle:
                if "data" not in handle:
                    raise ValueError(
                        "--source-direct HDF5 must contain dataset 'data'")
                direct_shape = tuple(
                    int(value) for value in handle["data"].shape)
            expected_shape = (4, 3, *lattice)
            if direct_shape != expected_shape:
                raise ValueError(
                    f"--source-direct data shape {direct_shape} != "
                    f"{expected_shape}")
            source_path = source_input_path
            source_metadata = read_h5_metadata(source_input_path)
            source_format = "HDF5 (direct)"
            source_provenance = str(source_input_path)
        elif int(getattr(args, "num_src", 1)) > 1:
            # P1 MRHS: the input must be a batched HDF5 source; pass the
            # batch through to the worker unchanged (same layout as the
            # single-source work file, one extra leading axis).
            import h5py
            num_src = int(getattr(args, "num_src", 1))
            with h5py.File(source_input_path, "r") as handle:
                if "data" not in handle:
                    raise ValueError(
                        "--num-src > 1 requires an HDF5 source with "
                        "dataset 'data'")
                _data = handle["data"]
                if _data.ndim != 7 or int(_data.shape[0]) < num_src:
                    raise ValueError(
                        f"--num-src {num_src} requires a batched source "
                        f"[num_src,4,3,x,y,z,t]; got {tuple(_data.shape)}")
                source_full = np.ascontiguousarray(
                    _data[(slice(0, num_src), slice(None), slice(None),
                           slice(None), slice(None))], dtype=dtype)
            source_metadata = read_h5_metadata(source_input_path)
            source_format = "HDF5 (batched)"
            source_provenance = str(source_input_path)
        else:
            source_full, source_metadata, source_format = read_source(
                source_input_path, lattice, dtype)
            source_provenance = str(source_input_path)
    else:
        rng = np.random.default_rng(args.seed)
        source_full = (
            rng.normal(size=(4, 3, *lattice)) +
            1j * rng.normal(size=(4, 3, *lattice))).astype(dtype)
        source_metadata = {"seed": int(args.seed), "generator": "PCG64"}
        source_format = "generated"
        source_provenance = "generated"
    if not source_direct:
        source_path = work_dir / f"source_global_{args.dtype}.h5"
        if args.source_list is not None:
            # Stream one source at a time: a 64-slice campaign would need
            # ~11 GB if the batch were materialized in memory first.
            import h5py

            with h5py.File(source_path, "w") as handle:
                dataset = handle.create_dataset(
                    "data", shape=(len(source_paths), 4, 3, *lattice),
                    dtype=dtype)
                for index, path in enumerate(source_paths):
                    array, _, _ = read_source(path, lattice, dtype)
                    dataset[index] = array
                for key, value in {
                    "source_format": source_format,
                    "source_path": str(list_path),
                    "seed": int(args.seed),
                    "lattice": list(lattice),
                    "layout": "[batch,spin,color,x,y,z,t]",
                }.items():
                    if value is not None:
                        handle.attrs[key] = value
        else:
            write_h5(source_path, np.ascontiguousarray(source_full), metadata={
                "source_format": source_format,
                "source_path": source_provenance,
                "seed": int(args.seed),
                "lattice": list(lattice),
                "layout": "[spin,color,x,y,z,t]",
            })

    manifest = {
        "input": str(source_input),
        "input_format": gauge_format,
        "input_metadata": metadata,
        "source_input_format": source_format,
        "source_metadata": source_metadata,
        "lattice": list(lattice),
        "mass": mass,
        "csw": csw,
        "seed": int(args.seed),
        "dtype": args.dtype,
        "source_key": source_key,
        "gauge": (
            {"path": str(gauge_path), "direct": True,
             "sha256": expected_gauge_sha,
             "bytes": gauge_stat.st_size,
             "mtime_ns": gauge_stat.st_mtime_ns}
            if gauge_direct else
            {"path": str(gauge_path), "sha256": file_sha256(gauge_path),
             "bytes": gauge_path.stat().st_size,
             "mtime_ns": gauge_path.stat().st_mtime_ns,
             "canonical_sha256": logical_array_sha256(gauge_full)}),
        "source": (
            {"path": str(source_path), "direct": True,
             "sha256": file_sha256(source_path),
             "bytes": source_path.stat().st_size,
             "mtime_ns": source_path.stat().st_mtime_ns}
            if source_direct else
            {"path": str(source_path), "sha256": file_sha256(source_path),
             "bytes": source_path.stat().st_size,
             "mtime_ns": source_path.stat().st_mtime_ns}),
        # "sub-volume" = user-requested prefix truncation of the input lattice
        # (nonperiodic seams), not a rank-local block/slab from the MPI grid.
        "sub_volume_note": (
            "The requested lattice is a prefix sub-volume of the input gauge; "
            "its boundary seams are not periodic."),
    }
    write_json(manifest_path, manifest)
    return {
        **manifest,
        "work_dir": str(work_dir),
        "manifest": str(manifest_path),
        "gauge_path": str(gauge_path),
        "source_path": str(source_path),
        "gauge_sha256": expected_gauge_sha if gauge_direct else None,
    }


def _coarse_cache_path(args, case: dict[str, Any]) -> Path:
    dof = "_".join(str(value) for value in args.dof[:args.levels])
    block = "x".join(str(value) for value in args.mg_grid)
    phase_tag = "".join(
        "p" if int(value) > 0 else "a" for value in _boundary_phase(args))
    return Path(case["work_dir"]) / (
        f"coarse_{args.dtype}_lv{args.levels}_E{dof}_mg{block}"
        f"_nvi{args.nv_iters}_s{args.seed}_bp{phase_tag}.h5")


def _boundary_phase(args) -> tuple[int, int, int, int]:
    """Resolve the canonical four-direction phase from the CLI spellings."""
    from pyqcu import tools
    explicit = getattr(args, "boundary_phase", None)
    if explicit is not None:
        return tools.normalize_boundary_phase(explicit)
    t_boundary = getattr(args, "t_boundary", None)
    return tools.normalize_boundary_phase(
        None if t_boundary is None else (1, 1, 1, int(t_boundary)))


def _coarse_dtype(args: Any) -> str:
    """CLI dtype word of the coarse cache roots of one solve."""
    return "c64" if os.environ.get("PYQCU_MG_COARSE_C64") == "1" \
        else str(args.dtype)


def _coarse_cache_identity(args, case: dict[str, Any], *,
                           lattice: Sequence[int] | None = None,
                           dof: Sequence[int] | None = None,
                           nv_iters: int | None = None,
                           nv_builder: str | None = None) -> dict[str, Any]:
    """Identity of one transition root.

    The defaults reproduce the finest transition of a two-level case exactly
    (``lattice=args.lat``, ``dof=args.dof[:2]``, ``nv_iters=args.nv_iters``, no
    claimed builder revision); a deeper transition passes its own root lattice,
    its own ``[E_parent, E_child]`` pair, and the revision of the builder that
    really produced it, because one cache root describes exactly one Galerkin
    step.
    """
    identity: dict[str, Any] = {
        "gauge_canonical_sha256": case["gauge"]["canonical_sha256"],
        "gauge_file_sha256": case["gauge"]["sha256"],
        "lattice": args.lat if lattice is None else lattice,
        # A mixed-precision hierarchy stores its coarse roots in complex64
        # (PYQCU_MG_COARSE_C64=1), so the identity of every transition root
        # must claim that precision, not the fine solve's dtype.
        "dtype": _coarse_dtype(args),
        "mass": case["mass"],
        "csw": case["csw"],
        "dof": args.dof[:args.levels] if dof is None else dof,
        "mg_grid": args.mg_grid,
        "nv_iters": args.nv_iters if nv_iters is None else nv_iters,
        "seed": args.seed,
        "boundary_phase": list(_boundary_phase(args)),
        "t_boundary": int(_boundary_phase(args)[3]),
    }
    if nv_builder is not None:
        identity["nv_builder"] = nv_builder
    return legacy_mg_cache_identity(**identity)


def _coarse_cache_valid(
        path: Path, identity: dict[str, Any]) -> bool:
    # S2: PYQCU_CACHE_VERIFY=stat skips the full-file/dataset SHA-256 passes
    # (4.8 s on the 2.06 GB L24 cache).  The manifest identity, dataset
    # shapes and the solve's independent true residual still gate reuse; the
    # default keeps the fail-closed whole-file verification.
    # Measured 2026-12-12: parent in-main 7.7 -> 1.1 s, one-arm job
    # 63 -> 41 s.  The stat path is opt-in; production keeps the hashes.
    _stat_only = os.environ.get("PYQCU_CACHE_VERIFY") == "stat"
    direct_error = None
    try:
        validate_legacy_mg_cache(
            path, identity, verify_file_sha256=not _stat_only,
            verify_dataset_sha256=not _stat_only)
        return True
    except (OSError, ValueError, TypeError) as error:
        # Python 3 deletes the ``as`` name at the end of the except block, so
        # keeping the exception for the debug print needs an explicit copy.
        direct_error = error
    # Mixed-precision experiment: a complex64 coarse hierarchy may drive a
    # complex128 fine solve.  The validate() above rejected only the dtype, so
    # retry with the coarse dtype recorded in the cache identity.
    if os.environ.get("PYQCU_MG_COARSE_C64") == "1":
        alt = dict(identity)
        alt["dtype"] = "complex64"
        try:
            validate_legacy_mg_cache(
                path, alt, verify_file_sha256=not _stat_only,
                verify_dataset_sha256=not _stat_only)
            return True
        except (OSError, ValueError, TypeError) as alt_error:
            if os.environ.get("PYQCU_CACHE_DEBUG") == "1":
                print(f"PYQCU::CACHE::DEBUG: direct={direct_error!r} "
                      f"alt={alt_error!r}", flush=True)
            return False
    if os.environ.get("PYQCU_CACHE_DEBUG") == "1":
        print(f"PYQCU::CACHE::DEBUG: direct={direct_error!r} (no alt retry)",
              flush=True)
    return False


def _odd_lattice(lattice: Sequence[int]) -> list[int]:
    """Odd-Schur geometry (time halved once) of one level."""
    values = [int(value) for value in lattice]
    return [values[0], values[1], values[2], values[3] // 2]


def _child_lattice(lattice: Sequence[int],
                   mg_grid: Sequence[int]) -> list[int]:
    """Return the identity lattice of the root one transition publishes.

    ``lattice`` uses the ``--lat`` convention (an even time extent) and is the
    *parent root's* identity lattice.  A cache root stores the odd-Schur
    operator, so a transition halves time exactly once: the coarse box the new
    root's tensors live on is the parent's odd geometry divided by ``mg_grid``,
    and the next root re-expresses that box as an even-time lattice.  This is
    the same recursion as
    :func:`pyqcu.testing.simple.mg_transition.transition_geometry`, so the
    chain planned here is exactly the chain the bridge builder accepts.
    """
    _, coarse = legacy_mg_geometry(lattice, mg_grid)
    return [int(coarse[0]), int(coarse[1]), int(coarse[2]), 2 * int(coarse[3])]


def _transition_parent_lattice(root_lattices: Sequence[Sequence[int]],
                               transition: int) -> list[int]:
    """Parent root identity lattice consumed by ``transition``.

    Transition 1 is gauge-built from ``--lat``; from transition 2 on the bridge
    builder derives its child from the *parent root's* identity lattice, so
    transition ``k >= 2`` consumes the lattice root ``k - 1`` published.
    """
    index = 0 if int(transition) == 1 else int(transition) - 2
    return [int(value) for value in root_lattices[index]]


def _root_lattice_chain(lattice: Sequence[int],
                        mg_grid: Sequence[int],
                        levels: int) -> list[tuple[list[int], list[int]]]:
    """``(parent_lattice, published_root_lattice)`` for every transition.

    Root 1 publishes the solve's own ``--lat`` identity lattice because the C++
    builder coarsens the gauge operator directly; root ``k >= 2`` publishes the
    child lattice its parent root implies.  Both the planner and the pre-flight
    validation walk this single recurrence.
    """
    root_lattices = [[int(value) for value in lattice]]
    pairs: list[tuple[list[int], list[int]]] = []
    for transition in range(1, int(levels)):
        parent = _transition_parent_lattice(root_lattices, transition)
        if transition == 1:
            root = list(parent)
        else:
            try:
                root = _child_lattice(parent, mg_grid)
            except ValueError as exc:
                raise ValueError(
                    f"multigrid transition {transition} (parent lattice "
                    f"{tuple(parent)}) is not a valid Galerkin step for "
                    f"--mg-grid {tuple(int(value) for value in mg_grid)}: "
                    f"{exc}") from exc
            root_lattices.append(root)
        pairs.append((parent, root))
    return pairs


def _validate_transition_geometry(lattice: Sequence[int],
                                  mg_grid: Sequence[int], levels: int,
                                  dof: Sequence[int]) -> None:
    """Reject an impossible coarse chain before any cache is built."""
    values = [int(value) for value in dof]
    block = [int(value) for value in mg_grid]
    for transition, (_, root) in enumerate(
            _root_lattice_chain(lattice, block, levels), start=1):
        # The root's own odd-Schur box must divide by the block as well: it is
        # the geometry every dataset of the root is stored on.
        try:
            legacy_mg_geometry(root, block)
        except ValueError as exc:
            raise ValueError(
                f"multigrid transition {transition} publishes level-"
                f"{transition} lattice {tuple(root)}, whose odd-Schur box is "
                f"not divisible by --mg-grid {tuple(block)}: {exc}") from exc
        # The blocked lonv layout carries the parent level's basis dimension
        # on its e axis, so any positive E_parent is buildable (2026-12-13:
        # the previous E_parent == 12 restriction was a shapes-helper
        # hardcoding, not a format limit).


def _missing_root_message(levels: int, count: int) -> str:
    """Name the first transition whose cache root was not supplied."""
    first = count + 1
    return (
        f"multigrid transition {first} has no cache root: --levels {levels} "
        f"needs {levels - 1} per-transition roots, got {count}. A level-N solve "
        f"consumes N-1 roots in order - --coarse-cache names transition 1 and "
        f"each {COARSE_CACHE_LEVEL_OPTION} names the next one (the first "
        f"{COARSE_CACHE_LEVEL_OPTION} is transition 2)")


def _transition_identity(args, case: dict[str, Any],
                         entry: dict[str, Any]) -> dict[str, Any]:
    """Identity of the root one transition publishes.

    Transition 1 is the gauge-built C++ artifact, so its identity is the solve's
    own (lattice, ``--nv-iters``, builder revision unclaimed) - byte for byte the
    two-level identity this launcher has always used.  From transition 2 on the
    Galerkin bridge builder performs exactly one inverse-iteration pass per
    vector and claims that revision, so the expected identity says so too and a
    freshly built child root validates instead of being rebuilt every run.
    """
    if entry["builder"] == "stencil":
        return _coarse_cache_identity(
            args, case, lattice=entry["root_lattice"],
            dof=[entry["parent_e"], entry["child_e"]])
    return _coarse_cache_identity(
        args, case, lattice=entry["root_lattice"],
        dof=[entry["parent_e"], entry["child_e"]],
        nv_iters=int(getattr(args, "transition_nv_rounds", 1)),
        nv_builder=TRANSITION_NULL_VECTOR_BUILDER)


def _finest_cache_path(args, case: dict[str, Any]) -> Path:
    """Resolve the transition-1 root (``--coarse-cache`` or the case default)."""
    if args.coarse_cache:
        return resolve_path(args.coarse_cache, Path(args.coarse_cache).expanduser())
    return _coarse_cache_path(args, case)


def _coarse_cache_chain(args, case: dict[str, Any],
                        finest: Path | None = None) -> list[dict[str, Any]]:
    """Planned cache roots, parents, and child geometries of one solve.

    Transition ``t`` consumes the root of transition ``t - 1`` - the gauge-built
    33-tensor stencil for ``t == 1``, the Galerkin projection of it afterwards -
    and publishes level ``t``, so a level-``L`` solve needs ``L - 1`` roots in
    order (one root per transition, the repository's cache layout).  Every
    lattice uses the ``--lat`` (even time) convention, exactly like
    :func:`pyqcu.tools._legacy_mg_cache.legacy_mg_geometry`, and the field names
    mirror :func:`pyqcu.testing.simple.mg_transition.transition_geometry`.
    """
    levels = int(args.levels)
    if levels < 2:
        return []
    roots = [Path(finest) if finest is not None else _finest_cache_path(args, case)]
    roots.extend(
        resolve_path(value, Path(value).expanduser())
        for value in getattr(args, "coarse_cache_level", []))
    if len(roots) < levels - 1:
        raise RuntimeError(_missing_root_message(levels, len(roots)))
    dof = [int(value) for value in args.dof]
    if len(dof) < levels:
        raise RuntimeError(
            f"--levels {levels} needs {levels} --dof values, got {dof}")
    block = [int(value) for value in args.mg_grid]
    chain: list[dict[str, Any]] = []
    for transition, (parent, root_lattice) in enumerate(
            _root_lattice_chain(args.lat, block, levels), start=1):
        output = roots[transition - 1]
        entry: dict[str, Any] = {
            "transition": transition,
            "parent_level": transition - 1,
            "child_level": transition,
            "parent_cache": (
                "<gauge>" if transition == 1 else str(roots[transition - 2])),
            "parent_lattice": parent,
            "parent_odd_lattice": _odd_lattice(parent),
            "parent_coarse_lattice": list(
                legacy_mg_geometry(parent, block)[1]),
            "root_lattice": list(root_lattice),
            "root_odd_lattice": _odd_lattice(root_lattice),
            "coarse_lattice": list(legacy_mg_geometry(root_lattice, block)[1]),
            "block": list(block),
            "parent_e": dof[transition - 1],
            "child_e": dof[transition],
            "output": str(output),
            "report": str(_transition_report_path(output, transition)),
            "builder": "stencil" if transition == 1 else "galerkin",
            "status": "pending",
        }
        entry["identity"] = _transition_identity(args, case, entry)
        chain.append(entry)
    return chain


def _transition_report_path(output: str | Path, transition: int) -> Path:
    """Run report path of one transition build.

    Transition 1 keeps the historical ``<root>.json`` report, so a two-level
    build issues exactly the command it always has.  A child build reports to
    ``<stem>.transition.json`` instead, because the bridge builder refuses a
    ``--report`` that would overwrite the cache manifest it just published.
    """
    path = Path(output)
    if int(transition) <= 1:
        return path.with_suffix(".json")
    return path.with_suffix(".transition.json")


def _chain_record(entry: dict[str, Any], *,
                  command: Sequence[str] | None = None) -> dict[str, Any]:
    """JSON record of one planned transition (optionally with its command)."""
    record = {name: entry[name] for name in (
        "transition", "parent_level", "child_level", "parent_cache",
        "parent_lattice", "parent_odd_lattice", "parent_coarse_lattice",
        "root_lattice", "root_odd_lattice", "coarse_lattice", "block",
        "parent_e", "child_e", "output", "report", "builder", "status")}
    if command is not None:
        record["command"] = list(command)
    return record


def _transition_builder_available() -> bool:
    try:
        return importlib.util.find_spec(GALERKIN_TRANSITION_MODULE) is not None
    except (ImportError, ValueError):
        return False


def _require_transition_builder(entry: dict[str, Any]) -> None:
    """Refuse (naming the transition) when the bridge builder does not exist."""
    if _transition_builder_available():
        return
    raise RuntimeError(
        f"the cache root of multigrid transition {entry['transition']} "
        f"(level-{entry['parent_level']} {tuple(entry['parent_lattice'])} -> "
        f"level-{entry['child_level']} E={entry['child_e']}, "
        f"{entry['output']}) is missing and cannot be built: "
        f"{GALERKIN_TRANSITION_MODULE} is not available. Provide the root with "
        f"{COARSE_CACHE_LEVEL_OPTION} number {entry['transition'] - 1}, or "
        f"build it with the Galerkin bridge builder first")


def _manifest_of(path: Path) -> dict[str, Any]:
    """Cache manifest of a ranked root or of a single-file root, fail closed."""
    if is_legacy_mg_ranked_cache(path):
        return dict(read_legacy_mg_ranked_manifest(path))
    manifest = json.loads(
        Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    return dict(manifest) if isinstance(manifest, dict) else {}


def _transition_root_geometry_valid(
        path: Path, entry: dict[str, Any]) -> bool:
    """Check a child root against the geometry and identity fields it declares.

    A level-2+ root is a pure function of its parent root, ``block``, and
    ``(E_parent, E_child)``, and its parent is validated strictly in the same
    loop.  A bridge builder that writes an equivalent identity in another
    spelling (a different ``nv_builder`` revision, a different ``nv_iters``
    default) still publishes exactly this geometry, so those fields are
    compared only when the artifact declares them - while the lattice, block,
    dof, dtype, seed, and dataset shapes must match exactly.
    """
    try:
        manifest = _manifest_of(path)
    except (OSError, ValueError, TypeError):
        return False
    if manifest.get("status") != "PASS":
        return False
    try:
        shapes = legacy_mg_cache_shapes(
            entry["root_lattice"], entry["block"],
            [entry["parent_e"], entry["child_e"]])
    except ValueError:
        return False
    identity = manifest.get("identity")
    identity = dict(identity) if isinstance(identity, dict) else {}
    for key, expected in (
            ("lattice", entry["root_lattice"]),
            ("mg_grid", entry["block"]),
            ("dof", [entry["parent_e"], entry["child_e"]]),
            ("seed", entry["identity"]["seed"]),
            ("mass", entry["identity"]["mass"]),
            ("csw", entry["identity"]["csw"])):
        actual = identity.get(key)
        if actual is None:
            continue
        if key in ("mass", "csw", "seed"):
            if float(actual) != float(expected):
                return False
        elif [int(value) for value in actual] != [int(value) for value in expected]:
            return False
    dtype = np.dtype(entry["identity"]["dtype"])
    if identity.get("dtype") is not None and \
            np.dtype(identity["dtype"]) != dtype:
        return False
    if is_legacy_mg_ranked_cache(path):
        declared = manifest.get("global_shapes")
        declared = declared if isinstance(declared, dict) else {}
        for name, shape in shapes.items():
            actual = declared.get(name)
            if actual is None or tuple(int(v) for v in actual) != tuple(shape):
                return False
        return True
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            for name, shape in shapes.items():
                if name not in handle:
                    return False
                dataset = handle[name]
                if tuple(int(value) for value in dataset.shape) != tuple(shape):
                    return False
                if np.dtype(dataset.dtype) != dtype:
                    return False
    except OSError:
        return False
    return True


def _chain_root_reusable(entry: dict[str, Any]) -> bool:
    """True when the root on disk already is what this transition needs."""
    path = Path(entry["output"])
    if _coarse_cache_valid(path, entry["identity"]):
        return True
    if entry["builder"] == "stencil":
        return False
    return _transition_root_geometry_valid(path, entry)


def _cache_builder_arguments(args, case: dict[str, Any],
                             entry: dict[str, Any]) -> list[str]:
    """Builder argv for one transition root (without ``mpirun``)."""
    values = [
        *_worker_environment_prefix(),
        sys.executable, str(BUILD_CACHE),
    ]
    if entry["builder"] == "stencil":
        # Transition 1 probes the gauge-built 33-tensor stencil: unchanged
        # command, including the solve's MPI grid forwarded as --grid.
        values.extend([
            "--gauge", case["gauge_path"],
            "--lat", *(str(value) for value in entry["parent_lattice"]),
            "--mass", str(case["mass"]),
            "--csw", str(case["csw"]),
            "--boundary-phase", *(
                str(int(value)) for value in _boundary_phase(args)),
            "--dtype", _coarse_dtype(args),
            "--dof", str(entry["parent_e"]), str(entry["child_e"]),
            "--mg-grid", *(str(value) for value in entry["block"]),
            "--nv-iters", str(args.nv_iters),
            "--seed", str(args.seed),
            "--build-device", args.build_device,
            "--batch-size", str(args.build_batch_size),
            "--grid", *(str(value) for value in args.grid),
            "--output", entry["output"],
            "--report", entry["report"],
        ])
        return values
    # Transitions >= 2 project the parent root's 33-tensor stencil, one local
    # probe pass over the parent: no gauge, so no MPI domain decomposition, and
    # no --nv-iters either - the bridge builder performs exactly one
    # inverse-iteration pass per vector and records that in the root identity.
    values.extend([
        "--parent-cache", str(entry["parent_cache"]),
        "--level", str(entry["transition"]),
        "--lat", *(str(value) for value in entry["parent_lattice"]),
        "--mass", str(case["mass"]),
        "--csw", str(case["csw"]),
        "--dtype", _coarse_dtype(args),
        "--dof", str(entry["parent_e"]), str(entry["child_e"]),
        "--mg-grid", *(str(value) for value in entry["block"]),
        "--seed", str(args.seed),
        "--build-device", args.build_device,
        "--transition-nv-rounds", str(getattr(args, "transition_nv_rounds", 1)),
        "--transition-nv-tol", str(getattr(args, "transition_nv_tol", 5.0e-5)),
        "--output", entry["output"],
        "--report", entry["report"],
    ])
    return values


def _run_cache_builder(args, case: dict[str, Any],
                       entry: dict[str, Any]) -> None:
    """Run one transition build and fail closed, naming the transition."""
    arguments = _cache_builder_arguments(args, case, entry)
    if entry["builder"] == "stencil":
        command = build_mpirun_command(
            mpirun=args.mpirun, ranks=args.ranks, bind_to=args.bind_to,
            map_by=args.map_by, oversubscribe=args.oversubscribe,
            allow_run_as_root=args.allow_run_as_root,
            worker_arguments=arguments)
    else:
        _require_transition_builder(entry)
        command = arguments
    # The Galerkin transition builder is a single-process tool; the solve's
    # PYQCU_PROCESS_GRID (e.g. 1,1,1,4) would fail its MPI-size check inside
    # the child (2026-12-13).
    environment = dict(os.environ)
    environment.pop("PYQCU_PROCESS_GRID", None)
    completed = subprocess.run(command, cwd=REPO, check=False, env=environment)
    if completed.returncode != 0 or not Path(entry["output"]).is_file():
        raise RuntimeError(
            f"coarse-cache build for multigrid transition {entry['transition']} "
            f"(level-{entry['parent_level']} -> level-{entry['child_level']}, "
            f"E={entry['child_e']}) failed with exit={completed.returncode}: "
            f"{' '.join(command)}")


def _build_coarse_cache(args, case: dict[str, Any],
                        cache_path: Path) -> list[dict[str, Any]]:
    """Build every missing transition root, in order, reusing the valid ones.

    ``cache_path`` is transition 1 (the gauge-built 33-tensor stencil); the roots
    of transitions ``2..N`` come from ``--coarse-cache-level`` in order, and each
    one is built from the root of the transition before it.  A root that already
    validates against this chain is reused, so an interrupted build resumes at
    the first missing transition instead of restarting from the gauge.
    """
    chain = _coarse_cache_chain(args, case, finest=cache_path)
    rebuild = bool(getattr(args, "rebuild_coarse_cache", False))
    for entry in chain:
        if not rebuild and _chain_root_reusable(entry):
            entry["status"] = "reused"
            continue
        _run_cache_builder(args, case, entry)
        entry["status"] = "built"
    return chain


def _worker_arguments(args, case: dict[str, Any], cache_path: Path | None,
                      grid: Sequence[int], output: Path, report: Path) -> list[str]:
    values = [
        *_worker_environment_prefix(),
        sys.executable, "-m", "pyqcu.testing.simple.mpi.worker",
        "--backend", args.backend,
        "--torch-device", args.torch_device,
        "--kupl-legacy-layout", args.kupl_legacy_layout,
        "--gauge", case["gauge_path"],
        *(["--gauge-sha256", str(case["gauge_sha256"])]
          if case.get("gauge_sha256") else []),
        "--source", case["source_path"],
        "--lat", *(str(value) for value in args.lat),
        "--grid", *(str(value) for value in grid),
        "--mass", str(case["mass"]),
        "--csw", str(case["csw"]),
        "--boundary-phase", *(str(int(value)) for value in _boundary_phase(args)),
        "--outer", str(args.outer),
        "--smoother", str(args.smoother),
        *(["--mu-pre", str(args.mu_pre)] if getattr(args, "mu_pre", None)
          is not None else []),
        *(["--mu-post", str(args.mu_post)] if getattr(args, "mu_post", None)
          is not None else []),
        "--atol", str(args.atol),
        "--max-iter", str(args.max_iter),
        "--omp-threads", str(args.omp_threads),
        "--dtype", args.dtype,
        "--second-source", str(getattr(args, "second_source", "none")),
        "--stout-nstep", str(args.stout_nstep),
        "--stout-rho", str(args.stout_rho),
        "--stout-dir-ignore", str(args.stout_dir_ignore),
        *(["--stout-already-applied"]
          if getattr(args, "stout_already_applied", False) else []),
        "--levels", str(args.levels),
        "--min-size", str(args.min_size),
        "--dof", *(str(value) for value in args.dof[:args.levels]),
        "--mg-grid", *(str(value) for value in args.mg_grid),
        "--restart", str(args.restart),
        "--coarse-max-iter", str(args.coarse_max_iter),
        "--coarse-tol-factor", str(args.coarse_tol_factor),
        "--nv-iters", str(args.nv_iters),
        "--nv-tol", str(getattr(args, "nv_tol", 1.0e-2)),
        *(["--nv-solve-atol", str(args.nv_solve_atol)]
          if getattr(args, "nv_solve_atol", None) is not None else []),
        *(["--nv-smooth-steps", str(args.nv_smooth_steps)]
          if getattr(args, "nv_smooth_steps", 0) else []),
        "--build-batch-size",
        str(getattr(args, "build_batch_size", 33)),
        *(["--two-stage"] if getattr(args, "two_stage", False) else []),
        "--two-stage-atol", str(getattr(args, "two_stage_atol", 1.0e-4)),
        "--two-stage-max-iter",
        str(getattr(args, "two_stage_max_iter", 2000)),
        *(["--block-solver"] if getattr(args, "block_solver", False) else []),
        "--block-reliable-update",
        str(getattr(args, "block_reliable_update", 20)),
        *(["--mrhs-warm"] if getattr(args, "mrhs_warm", False) else []),
        *(["--mixed-coarse"] if getattr(args, "mixed_coarse", False) else []),
        *(["--skip-export-galerkin"]
          if getattr(args, "skip_export_galerkin", False) else []),
        *(["--tune-solver"] if getattr(args, "tune_solver", False) else []),
        *(["--tune-cache", str(args.tune_cache)]
          if getattr(args, "tune_cache", None) else []),
        "--tune-budget", str(getattr(args, "tune_budget", 600.0)),
        "--tune-repeat", str(getattr(args, "tune_repeat", 1)),
        *(["--tune-force"] if getattr(args, "tune_force", False) else []),
        "--num-src", str(getattr(args, "num_src", 1)),
        "--seed", str(args.seed),
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
        "--output", str(output),
        "--report", str(report),
    ]
    if cache_path is not None:
        values.extend(["--coarse-cache", str(cache_path)])
    for level_cache in args.coarse_cache_level:
        values.extend(["--coarse-cache-level", str(level_cache)])
    if args.skip_independent_residual:
        values.append("--skip-independent-residual")
    if getattr(args, "skip_solution_output", False):
        values.append("--skip-solution-output")
    if getattr(args, "verify", False):
        values.append("--verify")
    if getattr(args, "acceptance_atol", None) is not None:
        values.extend(["--acceptance-atol", str(args.acceptance_atol)])
    return values


def build_mpirun_command(*, mpirun: str, ranks: int, bind_to: str,
                         map_by: str | None, oversubscribe: bool,
                         allow_run_as_root: bool,
                         worker_arguments: Sequence[str]) -> list[str]:
    command = [mpirun]
    if allow_run_as_root:
        command.append("--allow-run-as-root")
    if oversubscribe:
        command.append("--oversubscribe")
    command.extend(["--bind-to", bind_to])
    if map_by:
        command.extend(["--map-by", map_by])
    command.extend(["-np", str(int(ranks)), *worker_arguments])
    return command


def _launch_environment(args) -> dict[str, str]:
    env = benchmark_environment()
    env["PYTHONPATH"] = _worker_pythonpath(env.get("PYTHONPATH", ""))
    env["PYQCU_ROOT"] = str(REPO)
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["KUPL_OMP_THREADS"] = str(args.omp_threads)
    if args.backend == "kupl":
        for name in (
            "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
            "GOMP_CPU_AFFINITY", "KMP_AFFINITY", "KUPL_NUMA_BIND",
            "KUPL_CPU_NODE", "KUPL_REQUIRE_TOPOLOGY",
            "KUPL_ALLOW_OVERSUBSCRIBE", "KUPL_SYSFS_NODE_ROOT",
            "KUPL_FUSED_BICG_DOTS", "KUPL_DISABLE_CLOVER_CACHE",
            "KUPL_MEMORY_POLICY", "KUPL_MEMORY_NODE",
            "KUPL_REQUIRE_MEMORY_BIND", "KUPL_HUGEPAGE",
            "KUPL_TOPOLOGY_REPORT", "PYQCU_KUPL_PROFILE",
        ):
            env.pop(name, None)
        env["KUPL_NUMA_BIND"] = "1" if args.kupl_numa_bind == "library" else "0"
        env["OMP_DYNAMIC"] = "FALSE"
        env["KUPL_FUSED_BICG_DOTS"] = "1" if args.kupl_fused_bicg_dots else "0"
        env["KUPL_DISABLE_CLOVER_CACHE"] = (
            "1" if args.kupl_disable_clover_cache else "0")
        if args.kupl_cpu_node is not None:
            env["KUPL_CPU_NODE"] = str(args.kupl_cpu_node)
        if args.kupl_allow_oversubscribe:
            env["KUPL_ALLOW_OVERSUBSCRIBE"] = "1"
        if args.kupl_profile != "generic":
            env["PYQCU_KUPL_PROFILE"] = args.kupl_profile
        if args.kupl_memory_policy is not None:
            env["KUPL_MEMORY_POLICY"] = args.kupl_memory_policy
            env["KUPL_REQUIRE_MEMORY_BIND"] = "1"
        if args.kupl_memory_node is not None:
            env["KUPL_MEMORY_NODE"] = args.kupl_memory_node
        if args.kupl_hugepage:
            env["KUPL_HUGEPAGE"] = "1"
        if args.kupl_topology_report:
            env["KUPL_TOPOLOGY_REPORT"] = "1"
    elif args.backend == "torch":
        for name in (
            "OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY",
            "KMP_AFFINITY", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS",
        ):
            env.pop(name, None)
        threads = str(args.omp_threads)
        env["OMP_DYNAMIC"] = "FALSE"
        env["MKL_NUM_THREADS"] = threads
        env["OPENBLAS_NUM_THREADS"] = threads
        env["NUMEXPR_NUM_THREADS"] = threads
        env["TORCH_NUM_THREADS"] = threads
    elif args.backend == "cuda":
        env = libqcu_environment(env, "cuda:0", args.libqcu)
    return env


def _worker_pythonpath(current: str) -> str:
    entries = [str(REPO), *[item for item in current.split(":") if item]]
    return ":".join(dict.fromkeys(entries))


def _worker_environment_prefix() -> list[str]:
    env_program = shutil.which("env")
    if env_program is None:
        raise RuntimeError("cannot locate the env executable for MPI workers")
    return [
        env_program,
        f"PYTHONPATH={_worker_pythonpath(os.environ.get('PYTHONPATH', ''))}",
        f"PYQCU_ROOT={REPO}",
    ]


def _resolve_backend_defaults(args: argparse.Namespace) -> None:
    """Fill MG/stopping defaults that depend on the selected backend.

    ``--backend cuda`` (qcu-mg) defaults to the measured-best Legacy-MG
    configuration of the 2026-12-17 aligned AC9R v3 matrix (``mg_best``):
    E20 (``--dof 12 20``), ``--mg-grid 4 4 4 4``, ``--nv-iters 3``,
    FGMRES+MR, ``--mu-pre 0 --mu-post 20``, ``--coarse-max-iter 8
    --coarse-tol-factor 1e9 --restart 5``, in-run hierarchy,
    ``--tune-solver`` (11 candidates, cached), ``--max-iter 5000``, solver
    target 5e-7 (c64) / 5e-9 (c128) and acceptance gate 1e-6 / 1e-8.
    KUPL/Torch keep the historical small-lattice defaults.
    """
    cuda = args.backend == "cuda"
    c64 = args.dtype == "c64"
    if args.atol is None:
        args.atol = ((5.0e-7 if c64 else 5.0e-9) if cuda else 1.0e-6)
    if args.acceptance_atol is None and cuda:
        args.acceptance_atol = 1.0e-6 if c64 else 1.0e-8
    if args.max_iter is None:
        args.max_iter = 5000 if cuda else 1000
    if args.dof is None:
        args.dof = (12, 20) if cuda else (12, 12)
    if args.mg_grid is None:
        args.mg_grid = (4, 4, 4, 4) if cuda else (2, 2, 2, 2)
    if args.coarse_max_iter is None:
        args.coarse_max_iter = 8 if cuda else 5
    if args.coarse_tol_factor is None:
        args.coarse_tol_factor = 1.0e9 if cuda else 1.0e4
    if args.nv_iters is None:
        args.nv_iters = 3 if cuda else 1
    if args.tune_solver is None:
        args.tune_solver = bool(cuda)
    if args.build_batch_size is None:
        args.build_batch_size = 4 if cuda else 33
    if args.build_device is None:
        args.build_device = "cuda" if cuda else "cpu"


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("kupl", "cuda", "torch"),
                        default="kupl")
    parser.add_argument("--lime", default=str(DEFAULT_LIME),
                        help="PyQUDA/QIO LIME gauge; default: ~/data/<reference>.lime")
    parser.add_argument("--gauge", default=None,
                        help="LIME or HDF5 gauge; overrides --lime")
    parser.add_argument("--source", default=None,
                        help="optional HDF5 source [spin,color,x,y,z,t]")
    parser.add_argument(
        "--source-list", default=None,
        help="P4 campaign: text file with one single-source HDF5 path per "
             "line (blank lines and # comments ignored); the driver stages "
             "them as one batched [N,4,3,x,y,z,t] source and solves all N in "
             "one job/process, reusing the gauge, Clover terms and hierarchy")
    parser.add_argument(
        "--gauge-direct", action="store_true",
        help="use the LIME gauge in place: rank 0 verifies --gauge-sha256 and "
             "every rank reads only its own QDP slab (no gauge HDF5 copy)")
    parser.add_argument(
        "--gauge-sha256", default=None,
        help="whole-file SHA256 of the LIME gauge; required by --gauge-direct")
    parser.add_argument(
        "--source-direct", action="store_true",
        help="use the --source HDF5 in place instead of copying it into the "
             "work directory (requires --source)")
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16),
                        help="small validation lattice; sub-volume of the input")
    parser.add_argument("--mass", type=float, default=None)
    parser.add_argument("--csw", type=float, default=None)
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--boundary-phase", nargs=4, type=int, choices=(1, -1), default=None,
        metavar=("PX", "PY", "PZ", "PT"),
        help="four-direction global boundary phase (x,y,z,t); each entry is "
             "+1 periodic or -1 antiperiodic.  It is written to the native "
             "set_ptrs phase word, the KUPL environment and the coarse-cache "
             "identity.")
    phase_group.add_argument(
        "--t-boundary", type=int, choices=(1, -1), default=None,
        help="QUDA-style convenience alias for --boundary-phase 1 1 1 PT")
    parser.add_argument(
        "--outer", choices=("ca-gcr", "fgmres", "bicgstab"), default="fgmres",
        help="outer Krylov solver of the multigrid entry (default fgmres, "
             "measured 1.29x faster than QUDA MG on L24x64; levels=1 then "
             "means the fine-only solver).\n"
             "ca-gcr / bicgstab: **事实弃用（2026-12-09）**：保留接口，仅作对照/消融；除非开发者明确要求，后续不再更新。")
    parser.add_argument(
        "--mu-post", type=int, default=20,
        help="MR post-smoothing steps per V-cycle forwarded to the native "
             "worker")
    parser.add_argument(
        "--mu-pre", type=int, default=0,
        help="V-cycle pre-smoothing steps forwarded to the native worker; "
             "0 disables pre-smoothing (QUDA nu_pre=0), omission keeps the "
             "historical default of 4")
    parser.add_argument(
        "--second-source", choices=("none", "random"), default="none",
        help=("CUDA only: after the timed samples, issue one more solve with "
              "a deterministic random source in the same process so the MG "
              "hierarchy is reused (setup-reuse timing)."))
    parser.add_argument(
        "--smoother", choices=("default", "mr", "chebyshev"),
        default="mr",
        help="inner V-cycle smoother forwarded to the native worker "
             "(default keeps the historical CG smoother)")
    parser.add_argument(
        "--atol", type=float, default=None,
        help="solver stopping target (default: cuda qcu-mg mg_best "
             "5e-7 c64 / 5e-9 c128; kupl/torch 1e-6)")
    parser.add_argument(
        "--max-iter", type=int, default=None,
        help="outer iteration cap (default: cuda qcu-mg mg_best 5000; "
             "kupl/torch 1000)")
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c64")
    parser.add_argument(
        "--stout-nstep", type=int, default=0,
        help="stout smearing steps applied to the gauge before the clover "
             "term (forwarded to the native worker)")
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument(
        "--stout-already-applied", action="store_true",
        help="the input gauge is already stout-smeared: record provenance "
             "but do not re-smear (worker --stout-already-applied)")
    parser.add_argument("--levels", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument(
        "--dof", nargs="+", type=int, default=None,
        help="per-level block degrees of freedom (default: cuda qcu-mg "
             "mg_best 12 20; kupl/torch 12 12)")
    parser.add_argument(
        "--mg-grid", nargs=4, type=int, default=None,
        help="coarsening block (default: cuda qcu-mg mg_best 4 4 4 4; "
             "kupl/torch 2 2 2 2); when --grid is omitted the balanced grid "
             "is restricted to local odd-Schur extents divisible by it")
    parser.add_argument("--restart", type=int, default=5)
    parser.add_argument(
        "--coarse-max-iter", type=int, default=None,
        help="coarse-solve cap per V-cycle (default: cuda qcu-mg mg_best 8; "
             "kupl/torch 5).  Measured on L24x64 2 rank: the GRAPH_SEG=8 "
             "segment ignored smaller caps; after the fix cap 5 cuts "
             "coarse_iters 256->160 and wall 2.475->1.973 s with the same "
             "true residual.")
    parser.add_argument(
        "--coarse-tol-factor", type=float, default=None,
        help="coarse relative tolerance = atol * factor (default: cuda "
             "qcu-mg mg_best 1e9; kupl/torch 1e4)")
    parser.add_argument(
        "--nv-iters", type=int, default=None,
        help="null-space inverse iterations (default: cuda qcu-mg mg_best "
             "3; kupl/torch 1)")
    parser.add_argument(
        "--nv-tol", type=float, default=1.0e-2,
        help="outer null-vector gate of the in-run hierarchy build")
    parser.add_argument(
        "--nv-solve-atol", type=float, default=None,
        help="inner S^-1 tolerance of every null-vector iteration step; "
             "unset keeps the C++ coupling inner atol = --nv-tol")
    parser.add_argument(
        "--transition-nv-rounds", type=int, default=1,
        help=("inverse-iteration rounds of the Galerkin transition basis "
              "(default 1, the historical single pass); must match the "
              "round count the supplied L2 root declares in nv_iters"))
    parser.add_argument(
        "--transition-nv-tol", type=float, default=5.0e-5,
        help=("inner inverse-iteration tolerance of the Galerkin transition "
              "null vectors (default 5e-5, the historical value)"))
    parser.add_argument(
        "--nv-smooth-steps", type=int, default=0,
        help=("smoothed-aggregation null basis: run exactly this many fixed "
              "inner Krylov steps per column (atol 0) instead of solving to "
              "a tolerance.  0 keeps the historical inverse iteration"))
    parser.add_argument(
        "--in-run-setup", action="store_true",
        help=("build the multigrid hierarchy on the fly in the solve run "
              "(QUDA-style production semantics: no cache read or write).  "
              "This is the default whenever --coarse-cache is absent; the "
              "flag forces it even when a cache path is given"))
    parser.add_argument("--two-stage", action="store_true",
                        help="In-process complex64 MG stage supplies the "
                             "complex128 initial guess (reuses the c64 cache)")
    parser.add_argument("--two-stage-atol", type=float, default=1.0e-4)
    parser.add_argument("--two-stage-max-iter", type=int, default=2000)
    parser.add_argument("--block-solver", action="store_true",
                        help="P2: right-preconditioned block BiCGStab over "
                             "the --num-src right-hand sides on one persistent "
                             "MG hierarchy (CUDA, c128)")
    parser.add_argument("--block-reliable-update", type=int, default=20,
                        help="block BiCGStab true-residual replacement period "
                             "(0 disables; 20 is the reference default)")
    parser.add_argument("--verify", action="store_true",
                        help="run verifyCloverMultigridQcu on the wired "
                             "hierarchy before the solve (five-part native "
                             "diagnostic: projection, transfer adjointness, "
                             "Galerkin stencil, preconditioner, normal)")
    parser.add_argument(
        "--mrhs-warm", action="store_true",
        help="P5 experiment: solve each extra --num-src source with the "
             "previous source's solution as the initial guess")
    parser.add_argument(
        "--mixed-coarse", action="store_true",
        help="KUPL only: request the c128-fine/c64-coarse Legacy hierarchy "
             "(forwarded to worker --mixed-coarse)")
    parser.add_argument(
        "--skip-export-galerkin", action="store_true",
        help="KUPL only: skip the Galerkin export self-check in the coarse "
             "builder (forwarded to worker --skip-export-galerkin)")
    parser.add_argument(
        "--tune-solver", action=argparse.BooleanOptionalAction,
        default=None,
        help="use pyqcu.tools.tune to select the outer solver and mu_pre/"
             "mu_post on this operator with real solves, then run the "
             "reported solves with the winner (worker --tune-solver).  "
             "Default: on for --backend cuda (part of the measured mg_best "
             "configuration; cached under --tune-cache), off otherwise; "
             "--no-tune-solver disables it")
    parser.add_argument("--tune-cache", default=None,
                        help="pyqcu.tune.v1 JSON table path")
    parser.add_argument("--tune-budget", type=float, default=600.0,
                        help="wall-clock budget for one tuning search, s")
    parser.add_argument("--tune-repeat", type=int, default=1)
    parser.add_argument("--tune-force", action="store_true",
                        help="ignore a cached tune row and search again")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--num-src", type=int, default=1,
                        help="P1 MRHS: solve N right-hand sides from a "
                             "batched HDF5 source [N,4,3,x,y,z,t] on one "
                             "hierarchy (per-source out.srcK.h5 + residual)")
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--grid", nargs=4, type=int, default=None)
    parser.add_argument("--omp-threads", type=int, default=8)
    parser.add_argument("--bind-to", choices=("core", "numa", "none"),
                        default=None)
    parser.add_argument("--map-by", default=None)
    parser.add_argument("--kupl-numa-bind", choices=("scheduler", "library"),
                        default="scheduler")
    parser.add_argument("--kupl-cpu-node", type=int, default=None,
                        help="requires --kupl-numa-bind library")
    parser.add_argument("--kupl-fused-bicg-dots",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kupl-disable-clover-cache",
                        action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--kupl-legacy-layout",
                        choices=("auto", "odd-schur", "full-site"),
                        default="auto")
    parser.add_argument("--kupl-allow-oversubscribe", action="store_true")
    parser.add_argument("--kupl-memory-policy",
                        choices=("preferred", "bind"), default=None)
    parser.add_argument("--kupl-memory-node", default=None,
                        help="local, N, or local+N; requires --kupl-numa-bind library")
    parser.add_argument("--kupl-profile",
                        choices=("generic", "kunpeng", "kunpeng-2numa"),
                        default="generic")
    parser.add_argument("--kupl-hugepage", action="store_true")
    parser.add_argument("--kupl-topology-report", action="store_true")
    parser.add_argument("--oversubscribe", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--allow-run-as-root", action=argparse.BooleanOptionalAction,
                        default=None)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--libqcu", choices=("auto", "sm60", "sm70", "default"),
                        default="auto")
    parser.add_argument("--torch-device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument(
        "--build-device", choices=("cpu", "cuda"), default=None,
        help="coarse cache build device (default: cuda for --backend cuda "
             "qcu-mg mg_best; cpu for kupl/torch)")
    parser.add_argument(
        "--build-batch-size", type=int, default=None,
        help="coarse sites per native local-stencil launch (default: 4 for "
             "--backend cuda qcu-mg mg_best, the measured aligned setting; "
             "33 keeps all 33 tagged runs in one group for kupl/torch, "
             "L24/L32 ~0.05 s faster than 32)")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--coarse-cache", default=None)
    parser.add_argument("--coarse-cache-level", action="append", default=[])
    parser.add_argument("--rebuild-coarse-cache", action="store_true")
    parser.add_argument("--skip-independent-residual", action="store_true")
    parser.add_argument(
        "--skip-solution-output", action="store_true",
        help="worker does not publish solution.h5; skips the "
             "solution I/O and host copy (report solution_io=[])")
    parser.add_argument(
        "--acceptance-atol", type=float, default=None,
        help="independent true-residual acceptance threshold; defaults to "
             "--atol (cuda qcu-mg mg_best: 1e-6 c64 / 1e-8 c128, half-decade "
             "above the solver target).  Set it when the task criterion is "
             "looser than the production solve target: --atol 5e-10 stops "
             "the FGMRES at 5e-10 while --acceptance-atol 1e-9 lets a "
             "5-6e-10 true residual publish (the stop rule targets the "
             "recurred residual, so the achieved true residual lands at "
             "roughly 0.9-1.2x --atol).")
    parser.add_argument("--output", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    _resolve_backend_defaults(args)
    require_launcher_singleton(parser)

    args.lat = list(validate_lattice(args.lat))
    if len(args.dof) < args.levels:
        parser.error("--dof must provide one value per requested level")
    # One cache root per Galerkin transition: --coarse-cache names transition 1
    # and every repeated --coarse-cache-level names the next one, in order.  The
    # counts below are N-level; only the message names which transition is
    # missing, so an incomplete chain never reports a backend limit.
    if args.levels > 2 and args.coarse_cache is None:
        parser.error(
            f"multigrid transition 1 has no cache root: --levels {args.levels} "
            f"needs {args.levels - 1} per-transition roots and the root of "
            "transition 1 (the gauge-built 33-tensor stencil) is --coarse-cache "
            "<path>")
    if len(args.coarse_cache_level) < max(0, args.levels - 2):
        parser.error(
            _missing_root_message(
                args.levels, 1 + len(args.coarse_cache_level)))
    if args.levels > 2 and args.restart != 0:
        try:
            _validate_transition_geometry(
                args.lat, args.mg_grid, args.levels, args.dof)
        except ValueError as exc:
            parser.error(str(exc))
    if args.levels < 1 or args.omp_threads < 1:
        parser.error("--levels and --omp-threads must be positive")
    if args.min_size < 2:
        parser.error("--min-size must be at least 2")
    if args.build_batch_size < 1:
        parser.error("--build-batch-size must be positive")
    if args.backend == "kupl" and args.kupl_numa_bind == "library" and \
            args.bind_to not in (None, "none"):
        parser.error("--kupl-numa-bind library requires --bind-to none")
    if args.backend == "kupl" and args.kupl_numa_bind != "library" and (
            args.kupl_memory_policy is not None or args.kupl_memory_node is not None):
        parser.error("KUPL memory policy/node requires --kupl-numa-bind library")
    if args.backend == "kupl" and args.kupl_cpu_node is not None and \
            args.kupl_numa_bind != "library":
        parser.error("--kupl-cpu-node requires --kupl-numa-bind library")
    if args.backend != "kupl" and (
            args.kupl_numa_bind != "scheduler" or args.kupl_profile != "generic" or
            args.kupl_memory_policy is not None or args.kupl_memory_node is not None or
            args.kupl_cpu_node is not None or not args.kupl_fused_bicg_dots or
            args.kupl_disable_clover_cache or args.kupl_allow_oversubscribe or
            args.kupl_hugepage or args.kupl_topology_report):
        parser.error("KUPL runtime options require --backend kupl")
    if args.backend != "torch" and args.torch_device != "auto":
        parser.error("--torch-device requires --backend torch")
    if (args.backend != "kupl" and
            args.kupl_legacy_layout != "auto"):
        parser.error("--kupl-legacy-layout requires --backend kupl")
    try:
        args.ranks = validate_rank_count(args.ranks)
    except ValueError as exc:
        parser.error(str(exc))
    if args.restart < 0 or args.max_iter < 1 or args.nv_iters < 1:
        parser.error("--restart must be nonnegative and iteration counts positive")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be positive")
    if not np.isfinite(args.atol) or args.atol <= 0.0:
        parser.error("--atol must be finite and positive")
    mg_constraint = (tuple(args.mg_grid)
                     if args.levels > 1 and args.restart != 0 else None)
    args.grid = list(resolve_grid(args.lat, args.ranks, args.grid,
                                  mg_grid=mg_constraint))
    if any(args.lat[axis] % args.grid[axis] for axis in range(4)):
        parser.error("--grid must divide every lattice axis")
    if args.levels > 1 and args.restart != 0:
        local = [args.lat[axis] // args.grid[axis] for axis in range(4)]
        try:
            legacy_mg_geometry(tuple(local), args.mg_grid)
        except ValueError as exc:
            parser.error(
                f"local lattice {tuple(local)} is not divisible by "
                f"--mg-grid {tuple(args.mg_grid)}: {exc}")
    numa_count = _local_numa_count() if args.backend == "kupl" else None
    args.binding_fallback = False
    if args.bind_to is None:
        if args.backend == "kupl" and args.kupl_numa_bind == "library":
            args.bind_to = "none"
        elif args.backend == "kupl" and numa_count is not None and \
                args.ranks <= numa_count:
            args.bind_to = "numa"
        elif (args.backend == "torch" and args.torch_device == "cpu" and
              args.omp_threads == 1):
            args.bind_to = "core"
        else:
            args.bind_to = "none"
            args.binding_fallback = args.backend == "kupl"
    if args.map_by is None:
        if args.backend == "kupl" and args.bind_to == "numa":
            args.map_by = "ppr:1:numa"
        elif args.backend == "kupl" and args.kupl_numa_bind == "library":
            args.map_by = "ppr:1:numa"
        elif (args.backend == "torch" and args.torch_device == "cpu" and
              args.bind_to == "core" and args.omp_threads == 1):
            args.map_by = "slot:PE=1"
        else:
            args.map_by = None
    if (args.backend == "torch" and args.torch_device == "cpu" and
            args.bind_to == "core" and args.omp_threads != 1):
        parser.error(
            "--bind-to core currently requires --omp-threads 1 for Torch CPU")
    if (args.backend == "kupl" and args.bind_to == "numa" and
            args.map_by and "pe=" in args.map_by):
        parser.error(
            "OpenMPI rejects --bind-to numa with map-by pe=N; use "
            "--bind-to core for pe=N, or --map-by ppr:1:numa with NUMA binding")
    map_ppr = re.fullmatch(
        r"ppr:(\d+):(?:numa|node)(?::.*)?", args.map_by or "")
    if (args.backend == "kupl" and args.bind_to == "numa" and map_ppr and
            int(map_ppr.group(1)) > 1):
        parser.error(
            "multiple ranks per NUMA with --bind-to numa overlap cpusets; "
            "use --kupl-numa-bind library --bind-to none or an explicit rankfile")
    if (args.backend == "kupl" and args.bind_to == "numa" and
            numa_count is not None and args.ranks > numa_count):
        parser.error(
            "more MPI ranks than local NUMA domains cannot all use "
            "--bind-to numa; use --kupl-numa-bind library --bind-to none")
    if args.allow_run_as_root is None:
        args.allow_run_as_root = hasattr(os, "geteuid") and os.geteuid() == 0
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
    if args.backend == "cuda" and args.dtype == "c128":
        # mg_best_c128 (AC9R v3): c64 coarse hierarchy + c64 fine mirror.
        # Explicit PYQCU_MG_COARSE_C64=0 / PYQCU_MG_FINE64=0 disables.
        os.environ.setdefault("PYQCU_MG_COARSE_C64", "1")
        os.environ.setdefault("PYQCU_MG_FINE64", "1")
    dtype = np.dtype(np.complex64 if args.dtype == "c64" else np.complex128)

    if args.dry_run:
        input_path = resolve_path(
            args.gauge or args.lime, Path(args.gauge or args.lime).expanduser())
        metadata = _input_metadata(input_path) if input_path.is_file() else {}
        mass, csw = mass_and_csw(metadata, args.mass, args.csw)
        work_dir = resolve_path(
            args.work_dir, Path(args.work_dir).expanduser()
        ) if args.work_dir else (
            DATA_DIR / "mpi_simple" / _case_tag(
                input_path, args.lat, mass, csw, args.seed, args.dtype))
        output_default = work_dir / f"solution_mpi_{args.dtype}.h5"
        report_default = work_dir / "report_mpi.json"
        output = resolve_path(args.output, output_default) if args.output else \
            output_default
        report = resolve_path(args.report, report_default) if args.report else \
            report_default
        placeholder_case = {"work_dir": str(work_dir)}
        cache = (
            resolve_path(args.coarse_cache, Path(args.coarse_cache).expanduser())
            if args.coarse_cache else
            _coarse_cache_path(args, placeholder_case)
            if args.levels > 1 and args.restart else None)
        placeholder = {
            "gauge_path": str(work_dir / f"gauge_global_{args.dtype}.h5"),
            "source_path": str(work_dir / f"source_global_{args.dtype}.h5"),
            "mass": mass,
            "csw": csw,
        }
        # The planned chain is the only way to inspect the wiring before an
        # expensive build: one record per transition with its parent root, child
        # basis, geometry, and exact builder command.  Nothing is validated or
        # built here, so a dry run stays cheap on large roots.
        dry_run_case = {
            **placeholder,
            "gauge": {"canonical_sha256": "0" * 64, "sha256": "0" * 64},
        }
        coarse_chain = [
            {
                **_chain_record(
                    entry,
                    command=_cache_builder_arguments(args, dry_run_case, entry)),
                "root_exists": Path(entry["output"]).is_file(),
                "parent_root_exists": (
                    entry["transition"] == 1 or
                    Path(str(entry["parent_cache"])).is_file()),
                "builder_available": (
                    entry["builder"] == "stencil" or
                    _transition_builder_available()),
            }
            for entry in (
                _coarse_cache_chain(args, dry_run_case, finest=cache)
                if cache else [])
        ]
        worker = _worker_arguments(
            args, placeholder, cache, args.grid, output, report)
        command = build_mpirun_command(
            mpirun=args.mpirun, ranks=args.ranks, bind_to=args.bind_to,
            map_by=args.map_by, oversubscribe=args.oversubscribe,
            allow_run_as_root=args.allow_run_as_root,
            worker_arguments=worker)
        launch_environment = _launch_environment(args)
        dry_run_payload = json_safe({
            "status": "DRY-RUN", "backend": args.backend,
            "lime": str(input_path), "lattice": args.lat, "grid": args.grid,
            "ranks": args.ranks, "omp_threads": args.omp_threads,
            "bind_to": args.bind_to, "map_by": args.map_by,
            "binding_fallback": args.binding_fallback,
            "trace_enabled": False,
            "quda_enable_tuning": "0",
            "coarse_chain": coarse_chain,
            "command": command,
            "environment": {
                key: launch_environment.get(key) for key in (
                    "KUPL_OMP_THREADS", "OMP_NUM_THREADS", "OMP_DYNAMIC",
                    "KUPL_NUMA_BIND", "KUPL_MEMORY_POLICY", "KUPL_MEMORY_NODE",
                    "KUPL_REQUIRE_MEMORY_BIND", "KUPL_HUGEPAGE",
                    "KUPL_TOPOLOGY_REPORT", "KUPL_CPU_NODE",
                    "KUPL_ALLOW_OVERSUBSCRIBE", "KUPL_FUSED_BICG_DOTS",
                    "KUPL_DISABLE_CLOVER_CACHE",
                    "PYQCU_KUPL_PROFILE", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "TORCH_NUM_THREADS", "PYQCU_MG_COARSE_C64",
                    "PYQCU_MG_FINE64")
            },
        }, omit_none=True)
        print(json.dumps(dry_run_payload, indent=2, ensure_ascii=False))
        return 0

    _case_prof = os.environ.get("PYQCU_SETUP_PROF") == "1"
    _case_t0 = time.perf_counter()

    def _case_mark(label):
        if _case_prof:
            print(f"PYQCU_CASE {label}: "
                  f"{time.perf_counter() - _case_t0:.3f}s", flush=True)

    _case_mark("main-start")
    case = _materialize_case(args, dtype)
    _case_mark("materialize")
    cache_path: Path | None = None
    coarse_chain: list[dict[str, Any]] = []
    if args.levels > 1 and args.restart != 0:
        # Production semantics (2026-12-13): QUDA builds the hierarchy on the
        # fly and never reads or writes a cache, because one hierarchy serves
        # every right-hand side of a propagator group and the cache I/O costs
        # more than the setup it saves.  With no --coarse-cache the worker
        # therefore builds the level-1 hierarchy in-run; an explicit cache
        # path keeps the dev reuse workflow.
        in_run_setup = (bool(getattr(args, "in_run_setup", False))
                        or (not args.coarse_cache and args.backend == "cuda"))
        if in_run_setup:
            if args.levels > 2 or args.coarse_cache_level:
                raise RuntimeError(
                    "the in-run MG setup supports --levels 2 only; deeper "
                    "hierarchies still need --coarse-cache")
            print("PYQCU::SIMPLE::MPI_SOLVE:\n in-run MG setup "
                  "(no coarse cache read or write)", flush=True)
        else:
            cache_path = _finest_cache_path(args, case)
            coarse_chain = _build_coarse_cache(args, case, cache_path)
    _case_mark("coarse-cache-check")

    output = (
        resolve_path(args.output, Path(args.output).expanduser())
        if args.output else Path(case["work_dir"]) / f"solution_mpi_{args.dtype}.h5")
    report = (
        resolve_path(args.report, Path(args.report).expanduser())
        if args.report else Path(case["work_dir"]) / "report_mpi.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    run_tag = f"{os.getpid()}-{time.time_ns()}"
    staged_output = output.with_name(f".{output.name}.{run_tag}.partial")
    staged_report = report.with_name(f".{report.name}.{run_tag}.partial")

    worker = _worker_arguments(
        args, case, cache_path, args.grid, staged_output, staged_report)
    command = build_mpirun_command(
        mpirun=args.mpirun, ranks=args.ranks, bind_to=args.bind_to,
        map_by=args.map_by, oversubscribe=args.oversubscribe,
        allow_run_as_root=args.allow_run_as_root,
        worker_arguments=worker)
    env = _launch_environment(args)
    launch_payload = json_safe({
        "stage": "launch", "backend": args.backend,
        "command": command, "lattice": args.lat, "grid": args.grid,
        "omp_threads": args.omp_threads, "bind_to": args.bind_to,
        "map_by": args.map_by, "binding_fallback": args.binding_fallback,
        "coarse_chain": [_chain_record(entry) for entry in coarse_chain],
        "worker_pythonpath": env["PYTHONPATH"],
    }, omit_none=True)
    print(json.dumps(launch_payload, ensure_ascii=False), flush=True)
    _case_mark("launch")
    completed = subprocess.run(command, cwd=REPO, env=env, check=False)
    _case_mark("worker-done")
    if not staged_report.is_file():
        try:
            staged_output.unlink()
        except FileNotFoundError:
            pass
        failure = {
            "status": "FAIL",
            "backend": args.backend,
            "exit_code": completed.returncode,
            "error": "worker did not publish a JSON report",
        }
        write_json(staged_report, failure)
        os.replace(staged_report, report)
        failure_payload = json_safe({
            "status": "FAIL", "backend": args.backend,
            "exit_code": completed.returncode,
            "error": "worker did not publish a JSON report",
            "report": str(report),
        }, omit_none=True)
        print(json.dumps(failure_payload, ensure_ascii=False))
        return 1 if completed.returncode == 0 else completed.returncode

    payload = json.loads(staged_report.read_text(encoding="utf-8"))
    publish_output = bool(
        completed.returncode == 0 and payload.get("status") not in ("FAIL", "SKIP")
        and staged_output.is_file())
    if not publish_output:
        try:
            staged_output.unlink()
        except FileNotFoundError:
            pass
    payload["launcher"] = {
        "exit_code": completed.returncode,
        "command": command,
        "lime": case["input"],
        "input_format": case["input_format"],
        "case_manifest": case["manifest"],
        "small_lattice": args.lat,
        "sub_volume_note": case["sub_volume_note"],
        "output_published": publish_output,
        "output": str(output) if publish_output else None,
    }
    if completed.returncode != 0 and payload.get("status") not in ("FAIL", "SKIP"):
        payload["status"] = "FAIL"
        payload["converged"] = False
    payload = json_safe(payload, omit_none=True)
    write_json(staged_report, payload, omit_none=True)
    if publish_output:
        os.replace(staged_output, output)
        # P1 MRHS: the worker publishes extras as <staged>.srcK.partial;
        # rename them to the final per-source names.
        num_src = int(getattr(args, "num_src", 1))
        for _index in range(1, num_src):
            _staged_i = staged_output.with_name(
                f"{staged_output.stem}.src{_index}{staged_output.suffix}")
            _final_i = output.with_name(
                f"{output.stem}.src{_index}{output.suffix}")
            if _staged_i.is_file():
                os.replace(_staged_i, _final_i)
    os.replace(staged_report, report)
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if completed.returncode == 0 and payload.get("status") != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
