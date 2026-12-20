#!/usr/bin/env python3
"""Production solver autotuning for CUDA/DCU, KUPL and Torch QCU.

The tuner evaluates the Cartesian product of

* solver families: dtype-matched Clover BiCGStab (complex64 full;
  complex128 mixed) and Legacy-Multigrid
  parameter sets (outer/smoother/mu_pre/mu_post/mg-grid/dof/nv-iters/coarse
  solver/restart/mixed-precision hierarchy)
* valid MPI grid decompositions for the fixed rank count (minimum local
  lattice, even local extents and mg-grid divisibility respected)
* CUDA runtime launch block size (``PYQCU_CUDA_BLOCK_SIZE``) or KUPL
  per-rank OpenMP thread count

and caches the winner with ``pyqcu.tools.tune``.  Every candidate runs in an
isolated subprocess (fresh MPI/local process) with a hard parent-side timeout
(process-group kill on expiry); the runner also supports ``min_wall_ms``
pruning and the profile.csv / record.csv sidecars from ``pyqcu.tools.tune``.

The default ``staged`` strategy avoids measuring the full product on large
production lattices:

1. solver-config stage: all presets on the default legal grid and layout;
2. layout stage: all legal grids x CUDA block sizes (or KUPL thread counts)
   for the winning solver preset(s).

Pass ``--strategy full`` to evaluate the complete product explicitly.
``--dry-run`` prints the candidate plan without launching jobs.

The runner reuses the repository's established drivers
(``pyqcu.testing.simple.mpi.solve_case``, ``mpi/qcu_bistabcg.py``,
``mpi/kupl_bistabcg.py``, ``torch_mixed_bistabcg.py``).  It therefore works
from a PyQCU checkout; an installed sdist without ``pyqcu.testing`` reports a
clear error instead of silently skipping candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from pyqcu.tools import tune as _tune


REPO = Path(__file__).resolve().parents[2]
DEFAULT_MIN_LOCAL = 4
DEFAULT_BLOCK_SIZES = (256, 128, 64)


class CandidateRejected(RuntimeError):
    """The candidate ran but failed the publication/acceptance gate."""


# ---------------------------------------------------------------------------
# Pure planning helpers
# ---------------------------------------------------------------------------

def _validate_lattice(lattice: Sequence[int]) -> tuple[int, int, int, int]:
    values = tuple(int(value) for value in lattice)
    if len(values) != 4 or any(value <= 0 for value in values):
        raise ValueError(f"lattice must contain four positive extents: {values}")
    if values[3] % 2:
        raise ValueError(f"time extent must be even: {values}")
    return values  # type: ignore[return-value]


def _validate_ranks(ranks: int) -> int:
    value = int(ranks)
    if value <= 0:
        raise ValueError(f"ranks must be a positive integer, got {ranks}")
    return value


def _divisors(value: int) -> tuple[int, ...]:
    return tuple(number for number in range(1, int(value) + 1)
                 if int(value) % number == 0)


def enumerate_grids(
    lattice: Sequence[int],
    ranks: int,
    *,
    backend: str = "cuda",
    mg_grid: Sequence[int] | None = None,
    min_local: int = DEFAULT_MIN_LOCAL,
    block_size: int | None = None,
    axis_preference: Sequence[int] = (0, 1, 2, 3),
    max_grids: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """All legal 4D process grids for a fixed rank count.

    Constraints:
    * ``prod(grid) == ranks``, each ``grid[i]`` divides ``lattice[i]``;
    * every local extent is even and at least ``min_local``;
    * when ``mg_grid`` is given the odd-Schur local lattice
      ``(lx, ly, lz, lt // 2)`` is divisible by ``mg_grid`` on every axis;
    * for CUDA a local parity volume of at least ``block_size`` sites is
      required so the grid cannot become smaller than one launch block.

    Results are ordered by isotropic aspect ratio, then by grid extents in
    ``axis_preference`` order (ties keep the earlier / less split axis first).
    """
    values = _validate_lattice(lattice)
    rank_count = _validate_ranks(ranks)
    preference = tuple(int(axis) for axis in axis_preference)
    if sorted(preference) != [0, 1, 2, 3]:
        raise ValueError("axis_preference must be a permutation of 0..3")
    if min_local < 2:
        raise ValueError("min_local must be >= 2")
    mg = None
    if mg_grid is not None:
        mg = tuple(int(value) for value in mg_grid)
        if len(mg) != 4 or any(value <= 0 for value in mg):
            raise ValueError(f"mg_grid must contain four positive extents: {mg}")
    divisors = _divisors(rank_count)
    candidates: list[tuple[int, int, int, int]] = []

    def visit(axis: int, grid: list[int]) -> None:
        if axis == 4:
            if math.prod(grid) != rank_count:
                return
            local = tuple(values[index] // grid[index] for index in range(4))
            if any(extent < min_local or extent % 2 for extent in local):
                return
            if mg is not None:
                odd = (*local[:3], local[3] // 2)
                if any(odd[index] % mg[index] for index in range(4)):
                    return
            if backend == "cuda" and block_size is not None:
                if math.prod(local) // 2 < int(block_size):
                    return
            candidates.append(tuple(grid))  # type: ignore[arg-type]
            return
        for extent in divisors:
            if values[axis] % extent:
                continue
            grid.append(extent)
            visit(axis + 1, grid)
            grid.pop()

    visit(0, [])

    def sort_key(grid: tuple[int, int, int, int]) -> tuple[Any, ...]:
        local = tuple(values[index] // grid[index] for index in range(4))
        aspect = Fraction(max(local), min(local))
        return (aspect, *(grid[index] for index in preference))

    result = sorted(set(candidates), key=sort_key)
    if max_grids is not None and int(max_grids) > 0:
        result = result[:int(max_grids)]
    return result


def thread_candidates(
    ranks: int,
    *,
    explicit: Sequence[int] | None = None,
    cpus_per_rank: int | None = None,
) -> list[int]:
    """Ordered KUPL per-rank OpenMP thread candidates.

    Explicit values preserve the user's order.  Otherwise the full available
    CPU count per rank comes first (production default), followed by power-of-
    two divisors down to 1.  The value is capped by ``SLURM_CPUS_PER_TASK``
    or the process affinity divided by the rank count when available; KUPL
    itself enforces that the value is identical on all ranks and <= the
    per-rank affinity.
    """
    rank_count = _validate_ranks(ranks)
    if explicit:
        values: list[int] = []
        for raw in explicit:
            value = int(raw)
            if value <= 0:
                raise ValueError(f"threads must be positive, got {raw}")
            if value not in values:
                values.append(value)
        return values
    available: int | None = cpus_per_rank
    if available is None:
        raw = os.environ.get("SLURM_CPUS_PER_TASK")
        if raw:
            try:
                value = int(raw)
                if value > 0:
                    available = value
            except ValueError:
                available = None
    if available is None:
        try:
            total = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            total = int(os.cpu_count() or 1)
        available = max(1, int(total) // rank_count)
    full = max(1, int(available))
    ordered = [full]
    power = 1
    powers: list[int] = []
    while power <= full:
        if power not in ordered:
            powers.append(power)
        power *= 2
    for value in sorted(powers, reverse=True):
        if value not in ordered:
            ordered.append(value)
    return ordered


def _mg_base(backend: str, dtype: str) -> dict[str, Any]:
    c128 = dtype == "c128"
    if backend == "cuda":
        return {
            "solver": "mg", "levels": 2, "dof": [12, 20],
            "mg_grid": [4, 4, 4, 4], "nv_iters": 3, "nv_tol": 1.0e-2,
            "outer": "fgmres", "smoother": "mr", "mu_pre": 0,
            "mu_post": 20, "coarse_max_iter": 8,
            "coarse_tol_factor": 1.0e9, "restart": 5,
            "coarse_c64": c128, "fine64": c128, "mixed_coarse": False,
            "two_stage": False, "skip_export_galerkin": False,
        }
    if backend == "kupl":
        return {
            "solver": "mg", "levels": 2, "dof": [12, 20],
            "mg_grid": [4, 4, 4, 4], "nv_iters": 3, "nv_tol": 0.05,
            "outer": "fgmres", "smoother": "mr", "mu_pre": 0,
            "mu_post": 6, "coarse_max_iter": 200,
            "coarse_tol_factor": 1.0e9, "restart": 5,
            "coarse_c64": c128, "fine64": c128, "mixed_coarse": c128,
            "two_stage": False, "skip_export_galerkin": True,
        }
    if backend == "torch":
        return {
            "solver": "mg", "levels": 2, "dof": [12, 24],
            "mg_grid": [2, 2, 2, 2], "nv_iters": 1, "nv_tol": 1.0e-2,
            "outer": "bicgstab", "smoother": "default", "mu_pre": 0,
            "mu_post": 0, "coarse_max_iter": 200,
            "coarse_tol_factor": 1.0e4, "restart": 5,
            "coarse_c64": False, "fine64": False, "mixed_coarse": False,
            "two_stage": False, "skip_export_galerkin": False,
        }
    raise ValueError(f"unknown backend {backend!r}")


def solver_presets(
    backend: str,
    dtype: str,
    *,
    quick: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    """Ordered solver presets for one backend/dtype.

    The first MG preset is the measured production default for that backend
    (CUDA: AC9R aligned v3 ``mg_best``; KUPL: NSLS L24 test50 recipe; Torch:
    Legacy-Multigrid default bicgstab path).  Exactly one standalone
    BiCGStab preset is generated per dtype to avoid measuring a redundant
    solver family: complex128 gets ``bistabcg-mixed`` (true c64 Krylov +
    c128 reliable residual), complex64 gets ``bistabcg-full`` (c64 is
    already single precision, so mixed is meaningless).  Unsupported
    combinations are simply absent (never silently mapped to a different
    algorithm).
    """
    if backend not in ("cuda", "kupl", "torch"):
        raise ValueError(f"unknown backend {backend!r}")
    if dtype not in ("c64", "c128"):
        raise ValueError(f"dtype must be c64 or c128, got {dtype!r}")
    c128 = dtype == "c128"
    base = _mg_base(backend, dtype)
    presets: list[tuple[str, dict[str, Any]]] = []

    def add(label: str, **overrides: Any) -> None:
        config = dict(base)
        config.update(overrides)
        # Drop meaningless precision toggles for c64 and keep configs JSON
        # friendly (lists rather than tuples).
        if not c128:
            config["coarse_c64"] = False
            config["fine64"] = False
            config["mixed_coarse"] = False
            config["two_stage"] = False
        presets.append((label, config))

    if backend == "cuda":
        add("mg_best")
        if not quick:
            add("mg_mu16", mu_post=16)
            add("mg_mu12", mu_post=12)
            add("mg_mu10", mu_post=10)
            add("mg_mu8", mu_post=8)
            add("mg_mu6", mu_post=6)
            add("mg_mu0", mu_post=0)
            add("mg_pre4", mu_pre=4)
            add("mg_cheb", smoother="chebyshev")
            add("mg_cmi4", coarse_max_iter=4)
            add("mg_cmi16", coarse_max_iter=16)
            add("mg_ctol1e6", coarse_tol_factor=1.0e6)
            add("mg_ctol1e8", coarse_tol_factor=1.0e8)
            add("mg_restart10", restart=10)
            add("mg_grid2", mg_grid=[2, 2, 2, 2], dof=[12, 24],
                nv_iters=3)
            add("mg_dof16", dof=[12, 16])
            add("mg_nv2", nv_iters=2)
            if c128:
                add("mg_c64coarse", fine64=False, coarse_c64=True)
                add("mg_c64full", fine64=False, coarse_c64=False)
                add("mg_two_stage", two_stage=True)
    elif backend == "kupl":
        add("mg_test50")
        if not quick:
            add("mg_mgbest_like", mu_post=20, coarse_max_iter=8,
                mixed_coarse=False, fine64=c128)
            add("mg_mu16", mu_post=16)
            add("mg_mu12", mu_post=12)
            add("mg_mu10", mu_post=10)
            add("mg_mu8", mu_post=8)
            add("mg_mu0", mu_post=0)
            add("mg_pre4", mu_pre=4)
            add("mg_cheb", smoother="chebyshev")
            add("mg_cmi8", coarse_max_iter=8)
            add("mg_cmi4", coarse_max_iter=4)
            add("mg_ctol1e8", coarse_tol_factor=1.0e8)
            add("mg_restart10", restart=10)
            add("mg_grid2", mg_grid=[2, 2, 2, 2], dof=[12, 24],
                nv_iters=3)
            add("mg_dof16", dof=[12, 16])
            add("mg_nv2", nv_iters=2)
            add("mg_nvtol1e-2", nv_tol=1.0e-2)
            add("mg_nomixedcoarse", mixed_coarse=False)
            add("mg_nofine64", fine64=False)
            add("mg_noskip_export", skip_export_galerkin=False)
            # KUPL does not implement worker --two-stage (the flag would be
            # silently ignored and duplicate a plain MG candidate), so no
            # two-stage preset is generated for this backend.
    else:
        add("mg_base")
        if not quick:
            add("mg_ca_gcr", outer="ca-gcr")
            add("mg_dof12", dof=[12, 12])
            add("mg_restart3", restart=3)
            add("mg_restart10", restart=10)
            add("mg_cmi50", coarse_max_iter=50)
            add("mg_cmi500", coarse_max_iter=500)
            add("mg_ctol1e2", coarse_tol_factor=1.0e2)
            add("mg_ctol1e6", coarse_tol_factor=1.0e6)
            add("mg_grid4", mg_grid=[4, 4, 4, 4], dof=[12, 24])

    # Pick the one meaningful standalone BiCGStab variant for this dtype:
    # c128 uses true mixed precision; c64 is already the sloppy precision and
    # uses full c64.  The other family is not measured (saves tune time and
    # removes a redundant candidate).
    if c128:
        presets.append(("bistabcg-mixed", {
            "solver": "bistabcg", "precision": "mixed",
            "levels": 1,
        }))
    else:
        presets.append(("bistabcg-full", {
            "solver": "bistabcg", "precision": "full",
            "levels": 1,
        }))
    # De-duplicate identical parameter sets while preserving order.
    seen: set[str] = set()
    result: list[tuple[str, dict[str, Any]]] = []
    for label, config in presets:
        token = json.dumps(config, sort_keys=True)
        if token in seen:
            continue
        seen.add(token)
        result.append((label, config))
    return result


def _layout_label(config: Mapping[str, Any]) -> str:
    grid = "x".join(str(int(v)) for v in config["grid"])
    if config.get("backend") == "cuda":
        return f"grid={grid};bs={int(config.get('block_size', 256))}"
    if config.get("backend") == "kupl":
        return f"grid={grid};thr={int(config.get('threads', 1))}"
    return f"grid={grid}"


def candidate_label(preset: str, config: Mapping[str, Any]) -> str:
    return f"{preset}|{_layout_label(config)}"


def expand_candidate(
    preset: str,
    base_config: Mapping[str, Any],
    *,
    backend: str,
    dtype: str,
    grid: Sequence[int],
    block_size: int | None = None,
    threads: int | None = None,
) -> tuple[str, dict[str, Any]]:
    config = {
        **base_config,
        "backend": backend,
        "dtype": dtype,
        "grid": [int(value) for value in grid],
        "preset": preset,
    }
    if backend == "cuda":
        config["block_size"] = int(block_size if block_size is not None
                                   else DEFAULT_BLOCK_SIZES[0])
    if backend == "kupl":
        config["threads"] = int(threads if threads is not None else 1)
    if config.get("solver") == "mg":
        config["dof"] = [int(v) for v in config.get("dof", [])]
        config["mg_grid"] = [int(v) for v in config.get("mg_grid", [])]
    return candidate_label(preset, config), config


def build_candidate_matrix(
    *,
    backend: str,
    dtype: str,
    lattice: Sequence[int],
    ranks: int,
    presets: Sequence[tuple[str, Mapping[str, Any]]],
    block_sizes: Sequence[int] = DEFAULT_BLOCK_SIZES,
    threads: Sequence[int] | None = None,
    min_local: int = DEFAULT_MIN_LOCAL,
    max_grids: int | None = None,
    quick: bool = False,
    max_candidates: int | None = None,
) -> list[tuple[str, dict[str, Any], list[tuple[int, int, int, int]]]]:
    """Build the full Cartesian candidate list (without running anything)."""
    values = _validate_lattice(lattice)
    rank_count = _validate_ranks(ranks)
    if backend == "cuda":
        blocks = [int(value) for value in block_sizes]
        if any((value < 16 or value > 256 or (value & (value - 1)) != 0)
               for value in blocks):
            raise ValueError(
                "CUDA block sizes must be powers of two in [16, 256]: "
                f"{blocks}")
    else:
        blocks = [None]  # type: ignore[list-item]
    if backend == "kupl":
        thread_values = list(threads) if threads else thread_candidates(rank_count)
    else:
        thread_values = [None]
    results: list[tuple[str, dict[str, Any], list[tuple[int, int, int, int]]]] = []
    for preset, base in presets:
        mg_constraint = (tuple(base["mg_grid"])
                         if base.get("solver") == "mg" else None)
        max_bs = max(blocks) if backend == "cuda" else None
        grids = enumerate_grids(
            values, rank_count, backend=backend, mg_grid=mg_constraint,
            min_local=min_local, block_size=max_bs,
            max_grids=max_grids)
        if not grids:
            continue
        results.append((preset, dict(base), grids))
    if not results:
        return []
    # Return a flat list for callers; grouping is recomputed when needed.
    flat: list[tuple[str, dict[str, Any], list[tuple[int, int, int, int]]]] = []
    for preset, base, grids in results:
        for grid in grids:
            for block in blocks:
                for thread in thread_values:
                    label, config = expand_candidate(
                        preset, base, backend=backend, dtype=dtype,
                        grid=grid, block_size=block, threads=thread)
                    flat.append((label, config, grids))
    if max_candidates is not None and int(max_candidates) > 0:
        flat = flat[:int(max_candidates)]
    return flat


# ---------------------------------------------------------------------------
# Runtime execution
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _library_identity(backend: str) -> str:
    if backend == "cuda":
        candidate = Path(os.environ.get(
            "PYQCU_CUDA_LIB", str(REPO / "cpp/cuda/qcu/libqcu.so")))
    elif backend == "kupl":
        candidate = Path(os.environ.get(
            "PYQCU_KUPL_LIB", str(REPO / "cpp/kupl/qcu/libqcu.so")))
    else:
        candidate = None
    digest = _sha256_file(candidate) if candidate is not None else None
    if digest:
        return f"{backend}-lib:{digest[:16]}"
    try:
        import pyqcu
        return f"{backend}-pyqcu:{getattr(pyqcu, '__version__', 'unknown')}"
    except Exception:
        return f"{backend}-pyqcu:unknown"


def _device_identity(backend: str) -> str:
    if backend == "cuda":
        try:
            from pyqcu import cann as _torch
            if _torch.cuda.is_available():
                return f"gpu:{_torch.cuda.get_device_name(0)}"
        except Exception:
            pass
        return f"cuda:{os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}"
    if backend == "torch":
        return f"torch:{platform.machine()}:{os.cpu_count() or 1}"
    return f"cpu:{platform.machine()}:{os.cpu_count() or 1}"


def _device_key(backend: str, requested: str | None) -> str:
    if requested:
        return requested
    return _device_identity(backend)


def _tail(path: Path, limit: int = 2000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _run_process(command: Sequence[str], env: Mapping[str, str],
                 log_path: Path, timeout: float | None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log_handle:
        process = subprocess.Popen(
            list(command), cwd=str(REPO), env=dict(env),
            stdout=log_handle, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            return int(process.wait(timeout=timeout))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            except OSError:
                pass
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                except OSError:
                    pass
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            raise _tune.TuneTimeout(
                f"candidate exceeded timeout {timeout}s; log={log_path}",
                details={"log_path": str(log_path), "log_tail": _tail(log_path)})


def _resolve_mass_csw(args: argparse.Namespace) -> tuple[float | None, float | None]:
    mass, csw = args.mass, args.csw
    if mass is not None and csw is not None:
        return mass, csw
    try:
        from pyqcu.testing.simple._common import (
            DEFAULT_CSW, DEFAULT_MASS, lime_metadata, read_h5_metadata,
        )
        gauge = Path(args.gauge).expanduser() if args.gauge else None
        metadata: dict[str, Any] = {}
        if gauge is not None and gauge.is_file():
            if gauge.suffix.lower() == ".lime":
                metadata = lime_metadata(gauge) or {}
            elif gauge.suffix.lower() in (".h5", ".hdf5"):
                metadata = read_h5_metadata(gauge) or {}
        if mass is None:
            mass = float(metadata.get(
                "reference_mass", metadata.get("mass", DEFAULT_MASS)))
        if csw is None:
            csw = float(metadata.get("csw", DEFAULT_CSW))
    except Exception:
        if mass is None:
            mass = 0.05
        if csw is None:
            csw = 1.160920226
    return float(mass), float(csw)


def _ensure_source(args: argparse.Namespace) -> Path:
    if args.source:
        return Path(args.source).expanduser().resolve()
    out_dir = Path(args.work_dir).expanduser().resolve() / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ("source_point_"
            + "x".join(str(int(v)) for v in args.lat)
            + f"_c128.h5")
    target = out_dir / name
    if target.is_file():
        return target
    try:
        from pyqcu.testing.simple.prepare_case import prepare_source
        return Path(prepare_source(args.lat, out_dir, args.seed)).resolve()
    except Exception as exc:
        raise RuntimeError(
            "--source was not provided and preparing a default point source "
            f"failed: {type(exc).__name__}: {exc}") from exc


def _default_gauge(args: argparse.Namespace) -> Path:
    if args.gauge:
        return Path(args.gauge).expanduser().resolve()
    try:
        from pyqcu.testing.simple._common import DEFAULT_LIME
        path = Path(DEFAULT_LIME).expanduser().resolve()
    except Exception:
        path = Path.home() / "data"
    if not path.is_file():
        raise FileNotFoundError(
            f"no --gauge supplied and default gauge not found: {path}")
    return path


def _boundary_phase(args: argparse.Namespace) -> tuple[int, int, int, int] | None:
    if args.boundary_phase is not None:
        return tuple(int(v) for v in args.boundary_phase)
    if args.t_boundary is not None:
        return (1, 1, 1, int(args.t_boundary))
    return None


def _base_env(args: argparse.Namespace, backend: str,
              candidate_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        str(REPO) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""))
    env["PYQCU_ROOT"] = str(REPO)
    env["QCU_LOG_DIR"] = str(candidate_dir / "qcu_logs")
    env["PYQCU_TUNE"] = "0"
    env.setdefault("UCX_MODULES", "-cuda")
    env.setdefault("PYQCU_MPI_DEVICE_AWARE", "0")
    if backend == "kupl":
        env.setdefault("KUPL_NUMA_BIND", "0")
        env.setdefault("OMP_DYNAMIC", "FALSE")
    return env


def _candidate_env(args: argparse.Namespace, config: Mapping[str, Any],
                   candidate_dir: Path) -> dict[str, str]:
    backend = str(config["backend"])
    env = _base_env(args, backend, candidate_dir)
    if backend == "cuda":
        env["PYQCU_CUDA_BLOCK_SIZE"] = str(int(config.get("block_size", 256)))
    if backend in ("cuda", "kupl"):
        for name, key in (("PYQCU_MG_COARSE_C64", "coarse_c64"),
                          ("PYQCU_MG_FINE64", "fine64")):
            if config.get(key) is not None:
                env[name] = "1" if bool(config.get(key)) else "0"
    threads = config.get("threads")
    if threads is not None:
        env["KUPL_OMP_THREADS"] = str(int(threads))
        env["OMP_NUM_THREADS"] = str(int(threads))
    elif args.omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(int(args.omp_threads))
    if backend == "kupl":
        env["PYQCU_MG_FINE64"] = "1" if bool(config.get("fine64")) else "0"
    return env


def _common_mg_args(args: argparse.Namespace, config: Mapping[str, Any],
                    *, gauge: Path, source: Path, mass: float, csw: float,
                    report: Path, output: Path, workdir: Path) -> list[str]:
    backend = str(config["backend"])
    command = [
        sys.executable, "-B", "-m", "pyqcu.testing.simple.mpi.solve_case",
        "--backend", backend,
        "--gauge", str(gauge),
        "--source", str(source),
        "--lat", *(str(int(v)) for v in args.lat),
        "--grid", *(str(int(v)) for v in config["grid"]),
        "--ranks", str(int(args.ranks)),
        "--mass", str(mass), "--csw", str(csw),
        "--dtype", str(config["dtype"]),
        "--atol", str(float(args.atol)),
        "--acceptance-atol", str(float(args.acceptance_atol)),
        "--max-iter", str(int(args.max_iter)),
        "--levels", str(int(config.get("levels", 2))),
        "--min-size", str(int(args.min_size)),
        "--dof", *(str(int(v)) for v in config.get("dof", [])),
        "--mg-grid", *(str(int(v)) for v in config.get("mg_grid", [])),
        "--restart", str(int(config.get("restart", 5))),
        "--outer", str(config.get("outer", "fgmres")),
        "--smoother", str(config.get("smoother", "mr")),
        "--mu-pre", str(int(config.get("mu_pre", 0))),
        "--mu-post", str(int(config.get("mu_post", 0))),
        "--coarse-max-iter", str(int(config.get("coarse_max_iter", 5))),
        "--coarse-tol-factor", str(float(config.get("coarse_tol_factor", 1e4))),
        "--nv-iters", str(int(config.get("nv_iters", 1))),
        "--nv-tol", str(float(config.get("nv_tol", 1.0e-2))),
        "--no-tune-solver",
        "--warmup", "0",
        "--repeat", str(int(args.repeat)),
        "--omp-threads", str(int(config.get("threads", args.omp_threads
                                           if args.omp_threads is not None
                                           else (4 if backend == "cuda" else 1)))),
        "--mpirun", str(args.mpirun),
        "--skip-solution-output",
        "--work-dir", str(workdir),
        "--output", str(output),
        "--report", str(report),
    ]
    if config.get("two_stage"):
        if backend != "cuda":
            raise CandidateRejected(
                "--two-stage is implemented only by the CUDA/DCU worker")
        command.append("--two-stage")
    if config.get("mixed_coarse"):
        command.append("--mixed-coarse")
    if config.get("skip_export_galerkin"):
        command.append("--skip-export-galerkin")
    if backend == "torch":
        command.extend(["--torch-device", str(args.torch_device)])
    phase = _boundary_phase(args)
    if phase is not None:
        command.extend(["--boundary-phase", *(str(int(v)) for v in phase)])
    if args.stout_nstep:
        command.extend([
            "--stout-nstep", str(int(args.stout_nstep)),
            "--stout-rho", str(float(args.stout_rho)),
            "--stout-dir-ignore", str(int(args.stout_dir_ignore)),
        ])
    if args.stout_already_applied:
        command.append("--stout-already-applied")
    if args.coarse_cache:
        command.extend(["--coarse-cache", str(args.coarse_cache)])
    else:
        # Build the hierarchy inside the solve worker for every backend.  This
        # avoids solve_case's separate cache-builder subprocess (and the
        # direct-gauge canonical-hash path) and matches the measured in-run
        # mg_best protocol; simple/kupl_multigrid and Torch LegacyMultigrid
        # both build their same-end hierarchy lazily when no cache is given.
        command.append("--in-run-setup")
    if args.bind_to is not None:
        command.extend(["--bind-to", str(args.bind_to)])
    if args.map_by is not None:
        command.extend(["--map-by", str(args.map_by)])
    if gauge.suffix.lower() == ".lime":
        command.append("--gauge-direct")
        digest = _sha256_file(gauge)
        if digest is not None:
            command.extend(["--gauge-sha256", digest])
    elif gauge.suffix.lower() in (".h5", ".hdf5"):
        # solve_case.py supports direct rank-slab reads for HDF5 gauges too
        # (no --gauge-sha256 required).  Avoids copying a multi-GB gauge into
        # every candidate work directory.
        command.append("--gauge-direct")
    command.append("--source-direct")
    return command


def _bistabcg_command(args: argparse.Namespace, config: Mapping[str, Any],
                      *, gauge: Path, source: Path, mass: float, csw: float,
                      report: Path) -> list[str]:
    backend = str(config["backend"])
    phase = _boundary_phase(args)
    mixed = config.get("precision") == "mixed"
    if backend == "cuda":
        command = [
            sys.executable, "-B", "-m",
            "pyqcu.testing.simple.mpi.qcu_bistabcg",
            "--gauge", str(gauge), "--source", str(source),
            "--lat", *(str(int(v)) for v in args.lat),
            "--grid", *(str(int(v)) for v in config["grid"]),
            "--ranks", str(int(args.ranks)),
            "--mass", str(mass), "--csw", str(csw),
            "--dtype", str(config["dtype"]),
            "--atol", str(float(args.atol)),
            "--max-iter", str(int(args.max_iter)),
            "--warmups", "0", "--repeats", str(int(args.repeat)),
            "--seed", str(int(args.seed)),
            "--mpirun", str(args.mpirun),
            "--report", str(report),
        ]
        if mixed:
            command.append("--mixed-precision")
    elif backend == "kupl":
        command = [
            sys.executable, "-B", "-m",
            "pyqcu.testing.simple.mpi.kupl_bistabcg",
            "--gauge", str(gauge), "--source", str(source),
            "--lat", *(str(int(v)) for v in args.lat),
            "--grid", *(str(int(v)) for v in config["grid"]),
            "--ranks", str(int(args.ranks)),
            "--mass", str(mass), "--csw", str(csw),
            "--dtype", str(config["dtype"]),
            "--atol", str(float(args.atol)),
            "--max-iter", str(int(args.max_iter)),
            "--threads", str(int(config.get("threads", 1))),
            "--warmups", "0", "--repeats", str(int(args.repeat)),
            "--seed", str(int(args.seed)),
            "--mpirun", str(args.mpirun),
            "--report", str(report),
        ]
        if mixed:
            command.append("--mixed-precision")
    elif backend == "torch":
        if int(args.ranks) != 1:
            raise RuntimeError(
                "Torch standalone BiCGStab tuning currently supports "
                "single-rank only (use --ranks 1 or the Torch MG solver)")
        if gauge.suffix.lower() == ".lime" or source.suffix.lower() == ".lime":
            raise RuntimeError(
                "Torch standalone BiCGStab requires HDF5 --gauge and "
                "--source files")
        if float(args.atol) < 1.0e-12:
            pass
        t_boundary = int(phase[3]) if phase is not None else 1
        if phase is not None and tuple(phase[:3]) != (1, 1, 1):
            raise RuntimeError(
                "Torch standalone BiCGStab only supports t-direction boundary "
                "phase; use (1,1,1,+-1)")
        command = [
            sys.executable, "-B",
            str(REPO / "pyqcu/testing/simple/torch_mixed_bistabcg.py"),
            "--lat", *(str(int(v)) for v in args.lat),
            "--mass", str(mass), "--csw", str(csw),
            "--dtype", str(config["dtype"]),
            "--device", str(args.torch_device if args.torch_device != "auto"
                            else "cpu"),
            "--seed", str(int(args.seed)),
            "--source-seed", str(int(args.seed) + 1),
            "--gauge-file", str(gauge), "--source-file", str(source),
            "--stout", str(int(args.stout_nstep)),
            "--stout-rho", str(float(args.stout_rho)),
            "--t-boundary", str(t_boundary),
            "--tol", str(float(args.atol)),
            "--max-iter", str(int(args.max_iter)),
            "--chunk", str(int(args.bistabcg_chunk)),
            "--repeat", str(int(args.repeat)), "--warmup", "0",
            "--json-out", str(report),
        ]
        if not mixed:
            command.append("--full-only")
    else:
        raise ValueError(f"unknown backend {backend!r}")
    if phase is not None and backend in ("cuda", "kupl"):
        command.extend(["--boundary-phase", *(str(int(v)) for v in phase)])
    if args.stout_nstep and backend == "torch":
        if args.stout_already_applied:
            command.append("--stout-already-applied")
    if args.stout_nstep and backend == "cuda":
        command.extend([
            "--stout-nstep", str(int(args.stout_nstep)),
            "--stout-rho", str(float(args.stout_rho)),
            "--stout-dir-ignore", str(int(args.stout_dir_ignore)),
        ])
        if args.stout_already_applied:
            command.append("--stout-already-applied")
    # KUPL's benchmark_kupl_lime_mpi consumes the gauge as given and has no
    # stout step of its own.  If the operator is pre-stouted, the gauge file
    # is already smeared and both arms act on it directly; an unsmeared raw
    # gauge with --stout-nstep > 0 would otherwise compare MG on a smeared
    # operator against BiCGStab on a raw one, so main() rejects that case.
    return command


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _last_number(value: Any) -> float | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = [_as_float(item) for item in value]
        values = [item for item in values if item is not None]
        return values[-1] if values else None
    return _as_float(value)


def _median_number(value: Any) -> float | None:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = [_as_float(item) for item in value]
        values = [item for item in values if item is not None]
        if not values:
            return None
        ordered = sorted(values)
        return ordered[len(ordered) // 2]
    return _as_float(value)


def _extract_mg_metrics(backend: str, report: Mapping[str, Any]) -> dict[str, Any]:
    solve = _as_float(report.get("wall_seconds"))
    if solve is None:
        timing = report.get("timing_summary") or {}
        solve = _as_float((timing.get("solve_seconds") or {}).get("median"))
    setup = None
    in_run = report.get("in_run_setup")
    if isinstance(in_run, Mapping):
        setup = _as_float(in_run.get("total_seconds"))
    if setup is None:
        setup = _as_float(report.get("builder_seconds"))
    if setup is None:
        setup = _as_float(report.get("setup_seconds"))
    if setup is None:
        setup = 0.0
    null_vector_seconds = None
    null_vector_total_seconds = None
    if isinstance(in_run, Mapping):
        null_vector_seconds = _as_float(in_run.get("null_vector_seconds"))
        null_vector_total_seconds = _as_float(
            in_run.get("null_vector_total_seconds"))
    two_stage = _as_float(report.get("two_stage_seconds"))
    if solve is not None and two_stage is not None and two_stage >= 0.0:
        # worker --two-stage times the c64 stage separately before the c128
        # timed solve; production pays both, so the solver cost must include it
        # (excluding it made L24 two-stage look 1.20 s instead of ~1.95 s).
        solve = solve + two_stage
    iterations = report.get("iterations")
    if iterations is None:
        iterations = report.get("final_iterations")
    if iterations is None:
        # KUPL worker reports iterations_per_source / per_source; Torch and
        # other drivers may nest the count under solver_report.
        for key in ("iterations_per_source", "iterations_per_sample"):
            values = report.get(key)
            if isinstance(values, Sequence) and not isinstance(
                    values, (str, bytes)) and values:
                iterations = values[-1]
                break
    if iterations is None:
        per_source = report.get("per_source")
        if isinstance(per_source, Sequence) and not isinstance(
                per_source, (str, bytes)) and per_source:
            last_source = per_source[-1]
            if isinstance(last_source, Mapping):
                iterations = last_source.get("iterations")
    if iterations is None and isinstance(report.get("solver_report"), Mapping):
        iterations = report["solver_report"].get("iterations")
    residual = _as_float(report.get("final_true_residual"))
    if residual is None:
        residual = _as_float(report.get("true_residual_median"))
    acceptance = _as_float(report.get("residual_acceptance"))
    return {
        "solve_seconds": solve,
        "setup_seconds": setup,
        "total_seconds": (None if solve is None else solve + setup),
        "iterations": iterations,
        "final_true_residual": residual,
        "residual_acceptance": acceptance,
        "status": report.get("status"),
        "preconditioner_gate_events": report.get("preconditioner_gate_events"),
        "preconditioner_gate_disabled": report.get("preconditioner_gate_disabled"),
        "outer": report.get("outer"),
        "solver": report.get("solver"),
        "two_stage_seconds": two_stage,
        "null_vector_seconds": null_vector_seconds,
        "null_vector_total_seconds": null_vector_total_seconds,
        "outer_solver": report.get("outer_solver"),
        "mu_pre": report.get("mu_pre"),
        "mu_post": report.get("mu_post"),
        "dof": report.get("dof"),
        "mg_grid": report.get("mg_grid"),
        "restart": report.get("restart"),
        "coarse_max_iter": report.get("coarse_max_iter"),
        "coarse_tol_factor": report.get("coarse_tol_factor"),
        "coarse_source": report.get("coarse_source"),
    }


def _extract_bistabcg_metrics(backend: str, precision: str,
                              report: Mapping[str, Any]) -> dict[str, Any]:
    solve = setup = residual = acceptance = iterations = None
    status = report.get("status")
    if backend == "cuda":
        ranks = report.get("ranks") or []
        medians = []
        iterative = []
        residuals = []
        setup_values = []
        for rank in ranks:
            timings = rank.get("timings", {})
            solver = timings.get("clover_schur_bistabcg_solve", {})
            steady = solver.get("steady", {})
            value = _as_float((steady.get("operation_seconds") or {}).get("median"))
            if value is None:
                value = _as_float(steady.get("median"))
            if value is not None:
                medians.append(value)
            rank_setup = 0.0
            saw_setup = False
            for setup_key in ("clover_setup_even", "clover_setup_odd"):
                setup_block = (timings.get(setup_key) or {}).get("steady", {})
                setup_value = _as_float(
                    (setup_block.get("operation_seconds") or {}).get("median"))
                if setup_value is None:
                    setup_value = _as_float(setup_block.get("median"))
                if setup_value is not None:
                    rank_setup += setup_value
                    saw_setup = True
            if saw_setup:
                setup_values.append(rank_setup)
            native = rank.get("solver_native", {})
            iterations_list = native.get("iterations") or []
            if iterations_list:
                iterative.append(iterations_list[-1])
            ind = rank.get("independent_true_residual") or {}
            value = _as_float(ind.get("value"))
            if value is not None:
                residuals.append(value)
            acc = _as_float(ind.get("acceptance"))
            if acc is not None:
                acceptance = max(acceptance or 0.0, acc)
        solve = max(medians) if medians else None
        iterations = iterative[-1] if iterative else None
        residual = max(residuals) if residuals else None
        setup = max(setup_values) if setup_values else 0.0
    elif backend == "kupl":
        timing = report.get("timing", {})
        solver = timing.get("clover_bistabcg", {}).get("aggregate", {})
        steady = solver.get("steady", {})
        solve = _as_float(steady.get("median_seconds"))
        iterative = steady.get("iterations") or []
        iterations = iterative[-1] if iterative else None
        acceptance_block = report.get("acceptance", {})
        residual = _as_float(acceptance_block.get("independent_true_residual"))
        acceptance = _as_float(acceptance_block.get("residual_floor"))
        setup_block = timing.get("clover_setup_even", {}).get("aggregate", {})
        setup_even = _as_float((setup_block.get("steady") or {}).get("median_seconds"))
        setup_block = timing.get("clover_setup_odd", {}).get("aggregate", {})
        setup_odd = _as_float((setup_block.get("steady") or {}).get("median_seconds"))
        setup = (setup_even or 0.0) + (setup_odd or 0.0)
    elif backend == "torch":
        side = "mixed" if precision == "mixed" else "high"
        block = report.get(side, {})
        solve = _as_float(block.get("median_seconds"))
        samples = block.get("samples") or []
        if samples:
            residual = _as_float(samples[-1].get("relative_residual"))
            iterations = samples[-1].get("iterations")
        if iterations is None and side == "mixed":
            # Older mixed reports did not store iterations on the mixed
            # sample; the high-precision sample is the same solve's
            # independent verification.
            high_samples = (report.get("high") or {}).get("samples") or []
            if high_samples:
                iterations = high_samples[-1].get("iterations")
        if residual is None:
            residual = _as_float(report.get("relative_residual"))
        acceptance = None
        setup = 0.0
        raw_setup = report.get("setup_seconds")
        if isinstance(raw_setup, Mapping):
            setup_values = [_as_float(value) for value in raw_setup.values()]
            setup = sum(value for value in setup_values
                        if value is not None)
        elif _as_float(raw_setup) is not None:
            setup = _as_float(raw_setup) or 0.0
        if report.get("status") == "PASS":
            status = "PASS"
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return {
        "solve_seconds": solve,
        "setup_seconds": setup,
        "total_seconds": (None if solve is None else solve + (setup or 0.0)),
        "iterations": iterations,
        "final_true_residual": residual,
        "residual_acceptance": acceptance,
        "status": status,
        "solver": "bistabcg-" + precision,
    }


def _validate_candidate(args: argparse.Namespace,
                        config: Mapping[str, Any],
                        report: Mapping[str, Any],
                        metrics: Mapping[str, Any]) -> None:
    if str(report.get("status", "")).upper() != "PASS":
        raise CandidateRejected(
            f"candidate report status={report.get('status')!r}")
    solve = metrics.get("solve_seconds")
    if solve is None or solve <= 0 or not math.isfinite(solve):
        raise CandidateRejected(f"invalid solve_seconds={solve!r}")
    residual = metrics.get("final_true_residual")
    acceptance = metrics.get("residual_acceptance")
    gate = float(args.acceptance_atol)
    if acceptance is not None and acceptance > 0:
        # c64 dtype floors (e.g. 2048*eps32) are part of the worker's
        # published acceptance; never relax below our requested gate.
        gate = max(gate, float(acceptance))
    if residual is not None and math.isfinite(residual):
        if residual > gate * 1.0000001:
            raise CandidateRejected(
                f"independent residual {residual:.6e} exceeds acceptance {gate:.6e}")
    if config.get("backend") == "cuda" and config.get("solver") == "mg":
        if ("preconditioner_gate_events" not in report or
                "preconditioner_gate_disabled" not in report):
            raise CandidateRejected(
                "CUDA MG report lacks preconditioner_gate_events/"
                "preconditioner_gate_disabled fields (bug50 publication gate)")
        if int(report.get("preconditioner_gate_events") or 0) != 0 or \
                bool(report.get("preconditioner_gate_disabled")):
            raise CandidateRejected(
                "CUDA MG preconditioner gate fired/disabled "
                f"(events={report.get('preconditioner_gate_events')}, "
                f"disabled={report.get('preconditioner_gate_disabled')})")
    iterations = _last_number(metrics.get("iterations"))
    if iterations is None:
        raise CandidateRejected(
            "candidate report lacks iteration count (required by the "
            "publication/measurement gate)")
    if iterations <= 0:
        raise CandidateRejected(f"non-positive iterations={iterations!r}")


def _find_report_value(report: Any, keys: Sequence[str]) -> float | None:
    if isinstance(report, Mapping):
        for key in keys:
            if key in report:
                value = _as_float(report[key])
                if value is not None:
                    return value
        for value in report.values():
            found = _find_report_value(value, keys)
            if found is not None:
                return found
    elif isinstance(report, Sequence) and not isinstance(report, (str, bytes)):
        for item in report:
            found = _find_report_value(item, keys)
            if found is not None:
                return found
    return None


def run_candidate(args: argparse.Namespace, config: Mapping[str, Any],
                  *, index: int, gauge: Path, source: Path,
                  mass: float, csw: float,
                  work_root: Path) -> dict[str, Any]:
    """Execute one candidate with a fresh process (hard timeout included)."""
    label = candidate_label(str(config.get("preset", "candidate")), config)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_"
                   for ch in label)[:120]
    cand_dir = work_root / f"cand_{index:04d}_{safe}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    report_path = cand_dir / "report.json"
    output_path = cand_dir / "solution.h5"
    log_path = cand_dir / "run.log"
    env = _candidate_env(args, config, cand_dir)
    if config.get("solver") == "mg":
        command = _common_mg_args(
            args, config, gauge=gauge, source=source, mass=mass, csw=csw,
            report=report_path, output=output_path, workdir=cand_dir)
    elif config.get("solver") == "bistabcg":
        command = _bistabcg_command(
            args, config, gauge=gauge, source=source, mass=mass, csw=csw,
            report=report_path)
    else:
        raise ValueError(f"unknown solver {config.get('solver')!r}")
    if args.verbosity > 1:
        print("TUNE_CANDIDATE_CMD", " ".join(command), flush=True)
    started = time.perf_counter()
    try:
        returncode = _run_process(command, env, log_path, float(args.timeout))
    except _tune.TuneTimeout:
        raise
    runner_wall = time.perf_counter() - started
    if not report_path.is_file():
        raise RuntimeError(
            f"candidate produced no report (rc={returncode}); "
            f"log={log_path}; tail={_tail(log_path, 800)!r}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"candidate report unreadable: {exc}; log={log_path}") from exc
    if not isinstance(report, Mapping):
        raise RuntimeError("candidate report is not a JSON object")
    if config.get("solver") == "mg":
        metrics = _extract_mg_metrics(str(config["backend"]), report)
    else:
        metrics = _extract_bistabcg_metrics(
            str(config["backend"]), str(config.get("precision", "full")), report)
    metrics["runner_wall_seconds"] = runner_wall
    metrics["returncode"] = returncode
    metrics["metric_seconds"] = (
        metrics["total_seconds"]
        if args.metric == "total" and metrics.get("total_seconds") is not None
        else metrics.get("solve_seconds"))
    metrics["metric"] = args.metric
    _validate_candidate(args, config, report, metrics)
    details = {
        "candidate": dict(config),
        "metrics": metrics,
        "report": str(report_path),
        "log": str(log_path),
        "command": list(command),
        "runner_wall_seconds": runner_wall,
        "solve_seconds": metrics.get("solve_seconds"),
        "setup_seconds": metrics.get("setup_seconds"),
        "total_seconds": metrics.get("total_seconds"),
        "metric_seconds": metrics.get("metric_seconds"),
        "iterations": metrics.get("iterations"),
        "final_true_residual": metrics.get("final_true_residual"),
        "residual_acceptance": metrics.get("residual_acceptance"),
        "preconditioner_gate_events": metrics.get("preconditioner_gate_events"),
        "preconditioner_gate_disabled": metrics.get("preconditioner_gate_disabled"),
        "status": report.get("status"),
        "tuning": report.get("tuning"),
        "in_run_setup": report.get("in_run_setup"),
    }
    return details


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------

def _require_repo_drivers() -> None:
    """Fail early when the checkout-only production drivers are absent."""
    try:
        spec = importlib.util.find_spec(
            "pyqcu.testing.simple.mpi.solve_case")
    except (ImportError, AttributeError, ModuleNotFoundError):
        spec = None
    if spec is None:
        raise SystemExit(
            "pyqcu.tools.solver_tune drives the production solve drivers in "
            "pyqcu.testing.simple.mpi (solve_case/worker/qcu_bistabcg) which "
            "are shipped only in a PyQCU source checkout; an installed sdist "
            "does not include pyqcu.testing.  Run from the repository "
            "checkout (source ./env.sh) or use python -m pyqcu.test for "
            "installed-package verification.")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("cuda", "kupl", "torch"),
                        required=True)
    parser.add_argument("--lat", nargs=4, type=int, default=(8, 8, 8, 16))
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--gauge", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--mass", type=float, default=None)
    parser.add_argument("--csw", type=float, default=None)
    parser.add_argument("--dtype", choices=("c64", "c128"), default="c128")
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--acceptance-atol", type=float, default=None)
    parser.add_argument("--max-iter", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--min-local", type=int, default=DEFAULT_MIN_LOCAL)
    parser.add_argument("--max-grids", type=int, default=None)
    parser.add_argument("--block-sizes", nargs="+", type=int,
                        default=list(DEFAULT_BLOCK_SIZES))
    parser.add_argument("--threads", nargs="+", type=int, default=None,
                        help="explicit KUPL per-rank OpenMP thread candidates")
    parser.add_argument("--omp-threads", type=int, default=None,
                        help="fixed host/torch OpenMP threads when not tuned")
    parser.add_argument("--torch-device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--bistabcg-chunk", type=int, default=50)
    parser.add_argument("--boundary-phase", nargs=4, type=int,
                        choices=(1, -1), default=None)
    parser.add_argument("--t-boundary", type=int, choices=(1, -1), default=None)
    parser.add_argument("--stout-nstep", type=int, default=0)
    parser.add_argument("--stout-rho", type=float, default=0.125)
    parser.add_argument("--stout-dir-ignore", type=int, default=4)
    parser.add_argument("--stout-already-applied", action="store_true")
    parser.add_argument("--coarse-cache", default=None)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--bind-to", choices=("core", "numa", "none"),
                        default=None)
    parser.add_argument("--map-by", default=None)
    parser.add_argument("--strategy", choices=("staged", "full"),
                        default="staged")
    parser.add_argument("--top-k", type=int, default=1,
                        help="solver presets carried into the layout stage")
    parser.add_argument("--quick", action="store_true",
                        help="reduced preset list for smoke / CI runs")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--metric", choices=("solve", "total"), default="solve",
                        help="objective: solve-only seconds (default) or "
                             "setup+solve total seconds")
    parser.add_argument("--timeout", type=float, default=900.0,
                        help="hard per-candidate wall timeout (s)")
    parser.add_argument("--budget", type=float, default=3600.0,
                        help="overall tuning budget (s)")
    parser.add_argument("--min-wall-ms", type=float, default=None,
                        help="initial min_wall_ms pruning bound")
    parser.add_argument("--min-wall-factor", type=float, default=1.0,
                        help="pruning cutoff multiplier applied to the current "
                             "min_wall_ms bound (default 1.0, PyQCD einsum rule; "
                             "use >1 on noisy shared nodes)")
    parser.add_argument("--cache", default=None,
                        help="tune JSON/cache path (profile/record CSVs are "
                             "written next to it)")
    parser.add_argument("--force", action="store_true",
                        help="ignore cached rows and measure again")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--device", default=None,
                        help="device identity string for the cache key")
    parser.add_argument("--verbosity", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the candidate plan without running jobs")
    parser.add_argument("--dump-candidates", default=None,
                        help="write the planned candidate list JSON")
    args = parser.parse_args(argv)
    _validate_lattice(args.lat)
    _validate_ranks(args.ranks)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.budget is not None and args.budget <= 0:
        parser.error("--budget must be positive")
    if args.atol is None:
        args.atol = 5.0e-9 if args.dtype == "c128" else 5.0e-7
    if args.acceptance_atol is None:
        args.acceptance_atol = (
            1.0e-8 if args.dtype == "c128" else 1.0e-6)
    if args.work_dir is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        args.work_dir = str(REPO / "data" / "tune" / f"run-{args.backend}-{stamp}")
    args.work_dir = str(Path(args.work_dir).expanduser().resolve())
    if args.boundary_phase is not None and args.t_boundary is not None:
        parser.error("--boundary-phase and --t-boundary are mutually exclusive")
    if (args.backend == "kupl" and args.stout_nstep > 0
            and not args.stout_already_applied):
        parser.error(
            "--backend kupl with --stout-nstep > 0 requires a pre-stouted "
            "gauge and --stout-already-applied: benchmark_kupl_lime_mpi does "
            "not smear the gauge itself, while the KUPL MG worker would smear "
            "it, which would compare different operators")
    return args


def _default_grids_for_preset(args: argparse.Namespace,
                              preset: str, base: Mapping[str, Any]
                              ) -> list[tuple[int, int, int, int]]:
    mg_constraint = (tuple(base["mg_grid"])
                     if base.get("solver") == "mg" else None)
    max_bs = max(int(v) for v in args.block_sizes) if args.backend == "cuda" else None
    return enumerate_grids(
        args.lat, args.ranks, backend=args.backend, mg_grid=mg_constraint,
        min_local=args.min_local, block_size=max_bs,
        max_grids=args.max_grids)


def _stage_candidates(args: argparse.Namespace,
                      presets: Sequence[tuple[str, Mapping[str, Any]]],
                      *, layout_all: bool,
                      top_presets: Sequence[str] | None = None
                      ) -> list[tuple[str, dict[str, Any]]]:
    if args.backend == "cuda":
        block_values: Sequence[int | None] = tuple(args.block_sizes)
    else:
        block_values = (None,)
    if args.backend == "kupl":
        thread_values: Sequence[int | None] = tuple(
            args.threads if args.threads
            else thread_candidates(args.ranks))
    else:
        thread_values = (None,)
    candidates: list[tuple[str, dict[str, Any]]] = []
    for preset, base in presets:
        if top_presets is not None and preset not in top_presets:
            continue
        grids = _default_grids_for_preset(args, preset, base)
        if not grids:
            continue
        if layout_all:
            grid_list = grids
            blocks = block_values
            threads = thread_values
        else:
            # Stage 1 uses the first legal grid and the production default
            # layout (block 256 / full thread count stays first in the list).
            grid_list = grids[:1]
            blocks = (block_values[0],)
            threads = (thread_values[0],)
        for grid in grid_list:
            for block in blocks:
                for thread in threads:
                    label, config = expand_candidate(
                        preset, base, backend=args.backend, dtype=args.dtype,
                        grid=grid, block_size=block, threads=thread)
                    candidates.append((label, config))
    if args.max_candidates is not None and args.max_candidates > 0:
        candidates = candidates[:int(args.max_candidates)]
    return candidates


def _candidate_log(log_message: Callable[[str], None]
                   ) -> Callable[[str], None]:
    def emit(message: str) -> None:
        log_message(message)
    return emit


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    presets = solver_presets(args.backend, args.dtype, quick=args.quick)
    work_root = Path(args.work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    phase = _boundary_phase(args)
    if args.strategy == "full":
        plan = build_candidate_matrix(
            backend=args.backend, dtype=args.dtype, lattice=args.lat,
            ranks=args.ranks, presets=presets,
            block_sizes=args.block_sizes,
            threads=(args.threads if args.backend == "kupl" else None),
            min_local=args.min_local, max_grids=args.max_grids,
            quick=args.quick, max_candidates=args.max_candidates)
        stage_plans = [("full", [(label, config)
                                 for label, config, _ in plan])]
    else:
        stage1 = _stage_candidates(args, presets, layout_all=False)
        stage_plans = [("solver", stage1)]
        # Stage 2 is added after stage 1 finishes (needs the winner).
    if args.dump_candidates:
        payload = [{"label": label, "config": config}
                   for _stage, entries in stage_plans
                   for label, config in entries]
        Path(args.dump_candidates).write_text(
            json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    if args.dry_run:
        for stage, entries in stage_plans:
            print(f"TUNE_PLAN stage={stage} candidates={len(entries)}")
            for label, _config in entries[:10]:
                print("  " + label)
            if len(entries) > 10:
                print(f"  ... ({len(entries) - 10} more)")
        if args.strategy == "staged":
            print("stage=layout candidates computed after solver stage")
        return 0

    _require_repo_drivers()
    gauge = _default_gauge(args)
    source = _ensure_source(args)
    mass, csw = _resolve_mass_csw(args)
    cache_path = (Path(args.cache).expanduser() if args.cache
                  else _tune.default_cache_path())
    cache = _tune.TuneCache(cache_path, save_enabled=True)
    device_key = _device_key(args.backend, args.device)
    effective_threads: Sequence[int] | None = None
    if args.backend == "kupl":
        effective_threads = (tuple(args.threads) if args.threads
                             else tuple(thread_candidates(args.ranks)))
    plan_token = json.dumps({
        "presets": presets,
        "quick": bool(args.quick),
        "strategy": args.strategy,
        "top_k": int(args.top_k),
        "block_sizes": (list(args.block_sizes)
                        if args.backend == "cuda" else None),
        "threads": list(effective_threads) if effective_threads else None,
        "min_local": int(args.min_local),
        "min_size": int(args.min_size),
        "max_grids": args.max_grids,
        "max_candidates": args.max_candidates,
    }, sort_keys=True, default=str)
    plan_hash = hashlib.sha256(plan_token.encode("utf-8")).hexdigest()[:16]
    identity_aux = (
        "tune_solver=3;mass=%.10g;csw=%.10g;stout=%d,%.10g,%d,already=%d;"
        "phase=%s;ranks=%d;min_local=%d;min_size=%d;atol=%.10g;gate=%.10g;"
        "max_iter=%d;repeat=%d;seed=%d;chunk=%d;metric=%s;lib=%s;plan=%s"
        % (mass, csw, int(args.stout_nstep), float(args.stout_rho),
           int(args.stout_dir_ignore), int(bool(args.stout_already_applied)),
           "" if phase is None else "".join(str(int(v)) for v in phase),
           int(args.ranks), int(args.min_local), int(args.min_size),
           float(args.atol), float(args.acceptance_atol), int(args.max_iter),
           int(args.repeat), int(args.seed), int(args.bistabcg_chunk),
           args.metric, _library_identity(args.backend), plan_hash))
    geometry = ("lat" + "x".join(str(int(v)) for v in args.lat)
                + "_ranks" + str(int(args.ranks)))

    def key_for(stage: str, extra: str = "") -> _tune.TuneKey:
        aux = identity_aux + f";stage={stage}"
        if extra:
            aux += ";" + extra
        return _tune.TuneKey(
            backend=args.backend, operation="solver-tune",
            geometry=geometry, dtype=args.dtype, device=device_key, aux=aux)

    primary_key = key_for("best")

    index_counter = {"n": 0}

    def measure_for(stage: str) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
        def measure(config: Mapping[str, Any]) -> dict[str, Any]:
            index_counter["n"] += 1
            return run_candidate(
                args, config, index=index_counter["n"], gauge=gauge,
                source=source, mass=mass, csw=csw,
                work_root=work_root)
        return measure

    stage_results: list[tuple[str, _tune.TuneResult]] = []
    if args.strategy == "full":
        result = _tune.search(
            key_for("full"), stage_plans[0][1], measure_for("full"),
            warmup=0, repeat=1, budget=args.budget, cache=cache,
            use_cache=not args.force,
            log=(lambda message: print(message, flush=True)
                 if args.verbosity > 0 else None),
            timeout=args.timeout, min_wall_ms=args.min_wall_ms,
            min_wall_factor=args.min_wall_factor, time_key="metric_seconds")
        stage_results.append(("full", result))
        final_result = result
    else:
        result1 = _tune.search(
            key_for("solver"), stage_plans[0][1], measure_for("solver"),
            warmup=0, repeat=1, budget=args.budget, cache=cache,
            use_cache=not args.force,
            log=(lambda message: print(message, flush=True)
                 if args.verbosity > 0 else None),
            timeout=args.timeout, min_wall_ms=args.min_wall_ms,
            min_wall_factor=args.min_wall_factor, time_key="metric_seconds")
        stage_results.append(("solver", result1))
        # Find the winning preset (preset name is part of the label/config).
        winner_configs = [item for item in stage_plans[0][1]
                          if item[0] == result1.best_label]
        winner_preset = (str(result1.best_config.get("preset"))
                         if isinstance(result1.best_config, Mapping)
                         else None)
        top_presets = [winner_preset] if winner_preset else []
        if args.top_k > 1:
            ranked = sorted(
                (sample for sample in result1.samples
                 if sample.status == "ok" and sample.median is not None),
                key=lambda sample: sample.median)
            for sample in ranked:
                preset = str((sample.config or {}).get("preset", ""))
                if preset and preset not in top_presets:
                    top_presets.append(preset)
                if len(top_presets) >= args.top_k:
                    break
        # Fall back to the best label's prefix if config metadata is absent.
        if not top_presets and "|" in result1.best_label:
            top_presets = [result1.best_label.split("|", 1)[0]]
        layout = _stage_candidates(
            args, presets, layout_all=True, top_presets=top_presets)
        if layout:
            remaining_budget = args.budget
            if remaining_budget is not None:
                remaining_budget = max(1.0, remaining_budget - float(
                    result1.elapsed_seconds or 0.0))
            result2 = _tune.search(
                key_for("layout", "winner=" + ",".join(top_presets)),
                layout, measure_for("layout"),
                warmup=0, repeat=1, budget=remaining_budget, cache=cache,
                use_cache=not args.force,
                log=(lambda message: print(message, flush=True)
                     if args.verbosity > 0 else None),
                timeout=args.timeout,
                min_wall_ms=args.min_wall_ms,
                min_wall_factor=args.min_wall_factor,
                time_key="metric_seconds")
            stage_results.append(("layout", result2))
            candidates = [result1, result2]
            final_result = min(
                candidates,
                key=lambda item: (float("inf") if item.best_seconds is None
                                  else float(item.best_seconds)))
        else:
            final_result = result1
    # Persist the final winner under the stable primary key, with the full
    # stage-sample trail attached for auditability.
    all_samples = []
    for _stage, result in stage_results:
        all_samples.extend(result.samples)
    primary = _tune.TuneResult(
        key=primary_key,
        best_label=final_result.best_label,
        best_config=final_result.best_config,
        best_seconds=final_result.best_seconds,
        samples=all_samples,
        searched=bool(final_result.searched),
        min_wall_ms=final_result.min_wall_ms,
        elapsed_seconds=sum(float(result.elapsed_seconds or 0.0)
                            for _stage, result in stage_results),
    )
    cache.put(primary_key, {
        **primary.as_dict(), "schema": "pyqcu.tune.v1",
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    cache.save()
    summary = {
        "backend": args.backend,
        "dtype": args.dtype,
        "lattice": list(args.lat),
        "ranks": int(args.ranks),
        "mass": mass,
        "csw": csw,
        "strategy": args.strategy,
        "metric": args.metric,
        "best_label": final_result.best_label,
        "best_config": dict(final_result.best_config),
        "best_seconds": final_result.best_seconds,
        "cache": str(cache_path),
        "profile_csv": str(_tune.profile_path(cache_path)),
        "record_csv": str(_tune.record_path(cache_path)),
        "stages": [
            {"stage": stage, **result.as_dict()}
            for stage, result in stage_results
        ],
        "work_dir": str(work_root),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    summary_path = (Path(args.summary).expanduser() if args.summary
                    else work_root / "tune_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8")
    print("TUNE_SOLVER best="
          f"{final_result.best_label} metric={args.metric} "
          f"seconds={final_result.best_seconds} cache={cache_path} "
          f"summary={summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
