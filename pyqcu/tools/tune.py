"""Backend-agnostic autotuning cache and search runner for PyQCU.

Design distilled from two references (2026-12-07):

* QUDA's ``tune`` module (:file:`~/quda/include/tune_quda.h`): every tunable
  kernel has a ``TuneKey`` — a *volume string + kernel name + auxiliary
  string* — that maps to the winning ``TuneParam`` (launch geometry and free
  tuning dimensions) and its measured time.  Tuning runs once per key,
  reuses the cached winner afterwards, and persists the table to disk.
* PyQCD's einsum autotune (:file:`~/PyQCD/pyqcd/einsum/_autotune.py`): the
  *first* call for a key tunes instead of warning; the switch is an
  environment variable parsed with the same word list it documents (never
  ``bool("0")``); one attempt per key per process is recorded even when the
  search fails; recursion inside the tuning call is guarded per thread and
  per key rather than with a global boolean.

PyQCU runs on three backends with different runtime knobs, so this module is
deliberately **backend-neutral**: it owns the key, the cache and the search,
while each backend supplies candidate configurations and a callable that
performs the operation.  The native CUDA/DCU and KUPL solvers expose their
tuning dimensions through ``params`` (outer solver, ``mu_post``, two-stage
precision split), and the Torch backend can tune contraction/einsum choices;
none of that leaks into this layer.

Semantics
---------
``search``
    Runs the candidates in the order given, timings each with ``warmup``
    calls followed by ``repeat`` calls (median + MAD, like the rest of the
    repository), and returns the fastest.  Ties keep the earlier candidate,
    so a baseline listed first wins ties — the production default is never
    displaced by noise.  Per-candidate timeouts (``timeout``), the global
    ``budget``, and ``min_wall_ms`` pruning are recorded as explicit
    ``status=timeout|error|pruned|skipped`` samples with reasons instead of
    aborting the sweep; ``time_key`` lets a backend-supplied metric override
    the outer wall clock.
``TuneCache``
    A JSON table keyed by ``TuneKey.as_dict()`` with one row per identity.
    Rows store the winner *and every measured sample* so a tuning decision
    can be audited later without rerunning it.  Writes are atomic
    (unique temp file + ``os.replace``) and merge with the on-disk table so
    two sequential tuning jobs do not drop each other's rows — the repository
    runs one tuning job at a time; concurrent writers are last-write-wins on
    the whole file (unique temp paths prevent multi-node rank collisions).
    Two CSV sidecars are written next to the JSON table following the
    PyQCD-einsum profile/record split: ``pyqcu.solver.profile.csv`` holds the
    single winning row per key, and ``pyqcu.solver.record.csv`` holds every
    candidate/sample including skipped, timeout, error and pruned rows.
Environment
-----------
``PYQCU_TUNE``
    ``1/true/on/yes`` enables tuning; unset or ``0/false/off/no`` disables it
    (production runs then fall back to the caller's default candidate).
    Default: disabled;
``PYQCU_TUNE_CACHE``
    Cache path override.  Default: ``$PYQCU_ROOT/data/tune/pyqcu-tune.json``
    when ``PYQCU_ROOT`` is set, else ``~/.cache/pyqcu/tune.json``.
``PYQCU_TUNE_BUDGET_MS``
    Wall-clock budget for one search, in milliseconds.  Once exceeded, the
    remaining candidates are marked ``skipped`` instead of measured.
``PYQCU_TUNE_TIMEOUT_S``
    Default per-call timeout for :func:`search` (seconds; ``0`` disables).
"""
from __future__ import annotations

import csv
import json
import os
import socket
import statistics
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "AUTOTUNE_ENV",
    "CACHE_ENV",
    "BUDGET_ENV",
    "TIMEOUT_ENV",
    "MIN_WALL_FACTOR",
    "PROFILE_FILENAME",
    "RECORD_FILENAME",
    "PROFILE_COLUMNS",
    "RECORD_COLUMNS",
    "TuneKey",
    "TuneSample",
    "TuneResult",
    "TuneCache",
    "TuneTimeout",
    "TunePruned",
    "tuning_enabled",
    "budget_seconds",
    "timeout_seconds",
    "default_cache_path",
    "profile_path",
    "record_path",
    "read_records",
    "search",
]

#: ``0/false/off/no`` disables tuning; the parser below is the single source
#: of truth so ``bool("0")`` can never silently force tuning on.
AUTOTUNE_ENV = "PYQCU_TUNE"
CACHE_ENV = "PYQCU_TUNE_CACHE"
BUDGET_ENV = "PYQCU_TUNE_BUDGET_MS"
TIMEOUT_ENV = "PYQCU_TUNE_TIMEOUT_S"

#: Fixed pruning factor (PyQCD-einsum convention, 1.0: cutoff == current
#: best min_wall_ms).
MIN_WALL_FACTOR = 1.0

#: Profile/record sidecars follow the PyQCD-einsum convention: a small
#: winner table plus a full candidate record table next to the JSON cache.
PROFILE_FILENAME = "pyqcu.solver.profile.csv"
RECORD_FILENAME = "pyqcu.solver.record.csv"
PROFILE_SCHEMA_VERSION = 2
PROFILE_COLUMNS = (
    "schema_version", "backend", "operation", "geometry", "dtype", "device",
    "aux", "best_label", "best_config", "best_seconds", "min_wall_ms",
    "cached", "updated_at", "host", "pyqcu_version",
)
RECORD_COLUMNS = (
    "schema_version", "backend", "operation", "geometry", "dtype", "device",
    "aux", "label", "config", "status", "reason", "seconds",
    "median_seconds", "mad_seconds", "best", "details", "min_wall_ms",
    "updated_at", "host", "pyqcu_version",
)

_OFF = frozenset({"0", "false", "off", "no"})
_ON = frozenset({"1", "true", "on", "yes"})
_SCHEMA = "pyqcu.tune.v1"


class TuneTimeout(RuntimeError):
    """A candidate exceeded its per-candidate timeout."""

    def __init__(self, message: str = "", *, details: Any = None) -> None:
        super().__init__(message)
        self.details = details


class TunePruned(RuntimeError):
    """A candidate was terminated early because it exceeded min_wall_ms."""

    def __init__(self, wall_ms: float, min_wall_ms: float,
                 *, details: Any = None) -> None:
        self.wall_ms = float(wall_ms)
        self.min_wall_ms = float(min_wall_ms)
        self.details = details
        super().__init__(
            "耗时大于min_wall_ms,此组被终止  "
            f"wall_ms={self.wall_ms:.6f}  min_wall_ms={self.min_wall_ms:.6f}")


def _switch(value: Any, default: str = "0") -> bool:
    """Parse one switch value: unset/off words false, on words true.

    Autotuning is disabled by default; ``PYQCU_TUNE=1/true/on/yes`` opts in.
    Unknown strings fail closed instead of being treated as truthy.
    """
    if value is None:
        value = os.environ.get(AUTOTUNE_ENV, default)
    if isinstance(value, str):
        token = value.strip().lower()
        if token in _OFF or not token:
            return False
        return token in _ON
    return bool(value)


def tuning_enabled(value: Any = None) -> bool:
    """Whether autotuning is enabled (explicit ``value`` beats the env var)."""
    return _switch(value)


def budget_seconds(default: float | None = None) -> float | None:
    """Per-search budget in seconds, or ``None`` for unlimited."""
    raw = os.environ.get(BUDGET_ENV)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw) / 1000.0
    except ValueError:
        return default
    return value if value > 0.0 else default


def timeout_seconds(default: float | None = None) -> float | None:
    """Per-call timeout in seconds (``PYQCU_TUNE_TIMEOUT_S``)."""
    raw = os.environ.get(TIMEOUT_ENV)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0.0 else None


def default_cache_path() -> Path:
    """The cache file used when ``PYQCU_TUNE_CACHE`` is not set."""
    explicit = os.environ.get(CACHE_ENV)
    if explicit:
        return Path(explicit).expanduser()
    root = os.environ.get("PYQCU_ROOT")
    if root:
        return Path(root).expanduser() / "data" / "tune" / "pyqcu-tune.json"
    return Path.home() / ".cache" / "pyqcu" / "tune.json"


def profile_path(cache_path: str | Path | None = None) -> Path:
    """Profile CSV path: fixed filename next to the JSON cache."""
    base = (Path(cache_path).expanduser() if cache_path is not None
            else default_cache_path())
    return base.with_name(PROFILE_FILENAME)


def record_path(cache_path: str | Path | None = None) -> Path:
    """Record CSV path: fixed filename next to the JSON cache."""
    base = (Path(cache_path).expanduser() if cache_path is not None
            else default_cache_path())
    return base.with_name(RECORD_FILENAME)


def read_records(cache_path: str | Path | None = None) -> list[dict[str, str]]:
    """Read the full record CSV for reports/tools (never for cache hits)."""
    path = record_path(cache_path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _pyqcu_version() -> str:
    try:
        from pyqcu import __version__
        return str(__version__)
    except Exception:
        return "unknown"


def _host_name() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class TuneKey:
    """Identity of one tuned operation.

    Mirrors QUDA's ``(volume, name, aux)`` triple: ``operation`` names the
    kernel/solver, ``geometry`` the lattice and process grid, and ``aux``
    carries the remaining identity in a stable textual form (dtype, ranks,
    device, library digest).  All fields must be stable across processes for
    the cache to hit — do not embed pointers or timestamps.
    """

    backend: str
    operation: str
    geometry: str
    dtype: str
    device: str
    aux: str = "default"

    def as_dict(self) -> dict[str, str]:
        return {
            "backend": self.backend,
            "operation": self.operation,
            "geometry": self.geometry,
            "dtype": self.dtype,
            "device": self.device,
            "aux": self.aux,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TuneKey":
        return cls(
            backend=str(payload["backend"]),
            operation=str(payload["operation"]),
            geometry=str(payload["geometry"]),
            dtype=str(payload["dtype"]),
            device=str(payload["device"]),
            aux=str(payload.get("aux", "default")),
        )

    def row_id(self) -> str:
        """Stable single-string id for reports (JSON keys stay structured)."""
        return "|".join((self.backend, self.operation, self.geometry,
                         self.dtype, self.device, self.aux))


@dataclass
class TuneSample:
    """One measured candidate.

    ``seconds`` holds every timed call (``repeat`` of them); ``median`` and
    ``mad`` summarise them.  ``details`` carries whatever the backend's
    measure function returned (iterations, true residual, ...) so the table
    documents *why* a candidate was rejected, not only how slow it was.
    """

    label: str
    config: Mapping[str, Any]
    seconds: list[float] = field(default_factory=list)
    median: float | None = None
    mad: float | None = None
    details: Any = None
    skipped: str | None = None
    status: str = "ok"
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "config": _json_safe(self.config),
            "seconds": [float(value) for value in self.seconds],
            "median_seconds": self.median,
            "mad_seconds": self.mad,
            "details": _json_safe(self.details),
            "skipped": self.skipped,
            "status": self.status if self.status else (
                "skipped" if self.skipped else "ok"),
            "reason": self.reason if self.reason is not None else self.skipped,
        }


@dataclass
class TuneResult:
    """Outcome of one :func:`search` (a hit or a fresh measurement)."""

    key: TuneKey
    best_label: str
    best_config: Mapping[str, Any]
    best_seconds: float | None
    samples: list[TuneSample]
    cached: bool = False
    searched: bool = False
    min_wall_ms: float | None = None
    elapsed_seconds: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.as_dict(),
            "best_label": self.best_label,
            "best_config": _json_safe(self.best_config),
            "best_seconds": self.best_seconds,
            "samples": [sample.as_dict() for sample in self.samples],
            "cached": self.cached,
            "searched": self.searched,
            "min_wall_ms": self.min_wall_ms,
            "elapsed_seconds": self.elapsed_seconds,
        }


def _json_safe(value: Any) -> Any:
    """Convert tuples/paths/dtypes to JSON-friendly values without losing data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


class TuneCache:
    """JSON-backed tuning table with atomic, merge-on-write persistence."""

    def __init__(self, path: str | Path | None = None, *,
                 save_enabled: bool = True,
                 profile_path: str | Path | None = None,
                 record_path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else None
        self.profile_path = (
            Path(profile_path).expanduser() if profile_path is not None
            else (self.path.with_name(PROFILE_FILENAME) if self.path else None))
        self.record_path = (
            Path(record_path).expanduser() if record_path is not None
            else (self.path.with_name(RECORD_FILENAME) if self.path else None))
        self.save_enabled = bool(save_enabled)
        self.rows: dict[str, dict[str, Any]] = {}
        self.load_error: str | None = None
        # Rows changed in this process; save() merges the current file and
        # applies only these, so a stale in-memory copy can never overwrite a
        # row another sequential tuning job wrote after we loaded.
        self._dirty: set[str] = set()
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # a corrupt table must not break runs
            self.load_error = str(exc)
            return
        if not isinstance(payload, Mapping) or payload.get("schema") != _SCHEMA:
            self.load_error = "schema mismatch"
            return
        rows = payload.get("rows")
        if isinstance(rows, Mapping):
            self.rows = {str(key): dict(value) for key, value in rows.items()
                         if isinstance(value, Mapping)}

    def get(self, key: TuneKey) -> dict[str, Any] | None:
        return self.rows.get(key.row_id())

    def put(self, key: TuneKey, row: Mapping[str, Any]) -> None:
        self.rows[key.row_id()] = dict(row)
        self._dirty.add(key.row_id())

    def remove(self, row_id: str) -> bool:
        """Drop one row by its ``row_id`` and mark the deletion for save()."""
        if row_id in self.rows:
            self.rows.pop(row_id)
            self._dirty.add(row_id)
            self.save()
            return True
        return False

    def clear(self, key: TuneKey | None = None) -> None:
        if key is None:
            self._dirty.update(self.rows)
            self.rows.clear()
        else:
            self.rows.pop(key.row_id(), None)
            self._dirty.add(key.row_id())

    def save(self) -> None:
        if self.path is None or not self.save_enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Merge with the current file first: a sequential tuning job in
        # another process may have added rows since we loaded.
        merged: dict[str, Any] = {}
        if self.path.is_file():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                if (isinstance(payload, Mapping)
                        and payload.get("schema") == _SCHEMA
                        and isinstance(payload.get("rows"), Mapping)):
                    merged.update({str(k): v for k, v in
                                   payload["rows"].items()})
            except (OSError, ValueError):
                pass
        for row_id in self._dirty:
            if row_id in self.rows:
                merged[row_id] = self.rows[row_id]
            else:
                merged.pop(row_id, None)
        self.rows = merged
        self._dirty.clear()
        payload = {
            "schema": _SCHEMA,
            "rows": self.rows,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        # Use a unique temp file per writer (host/process/thread): the MPI
        # solver calls TuneCache.save from every rank and multi-node ranks can
        # share a PID.  The old name was only ``...tmp.<pid>``; with 8 ranks
        # on 2 nodes two ranks collided on the same temp path and the second
        # os.replace raised FileNotFoundError (L48 solution verification job
        # 131410501, 2026-12-15).
        payload_text = json.dumps(payload, indent=1, sort_keys=True)
        descriptor, temp_name = tempfile.mkstemp(
            prefix=self.path.name + ".tmp.", dir=str(self.path.parent))
        replaced = False
        last_error: OSError | None = None
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload_text)
            # ParaStor on Kunshan can return transient EEXIST/ENOENT when
            # multiple MPI ranks rename onto the same cache path at once
            # (L48 job 131420859, 2026-12-15).  The MPI worker now enables
            # save() on rank 0 only, but retry briefly and fall back to a
            # direct write for other shared-filesystem callers.
            for attempt in range(20):
                try:
                    os.replace(temp_name, self.path)
                    replaced = True
                    break
                except OSError as exc:
                    last_error = exc
                    time.sleep(0.02 * (attempt + 1))
            if not replaced:
                try:
                    with self.path.open("w", encoding="utf-8") as handle:
                        handle.write(payload_text)
                except OSError:
                    raise last_error
        finally:
            if not replaced and os.path.exists(temp_name):
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
        self._save_csv()

    def _save_csv(self) -> None:
        """Write profile.csv (winners) and record.csv (all candidates).

        Follows the PyQCD-einsum profile/record split: the JSON table remains
        the cache-lookup source (and carries every sample); profile.csv mirrors
        the single winning row per key for schema-compatible inspection, and
        record.csv is the full audit trail of every tested candidate including
        skipped/timeout/error/pruned rows.
        """
        if not self.save_enabled:
            return
        if self.profile_path is None and self.record_path is None:
            return
        host = _host_name()
        version = _pyqcu_version()
        profile_rows: list[dict[str, Any]] = []
        record_rows: list[dict[str, Any]] = []
        for row_id, row in sorted(self.rows.items()):
            key = row.get("key") if isinstance(row.get("key"), Mapping) else {}
            parts = str(row_id).split("|")
            fields = {
                "backend": key.get("backend", parts[0] if len(parts) > 0 else ""),
                "operation": key.get("operation", parts[1] if len(parts) > 1 else ""),
                "geometry": key.get("geometry", parts[2] if len(parts) > 2 else ""),
                "dtype": key.get("dtype", parts[3] if len(parts) > 3 else ""),
                "device": key.get("device", parts[4] if len(parts) > 4 else ""),
                "aux": key.get("aux", parts[5] if len(parts) > 5 else ""),
            }
            updated = row.get("written_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
            min_wall = row.get("min_wall_ms")
            best_label = row.get("best_label")
            profile_rows.append({
                "schema_version": PROFILE_SCHEMA_VERSION,
                **fields,
                "best_label": best_label,
                "best_config": json.dumps(_json_safe(row.get("best_config", {})),
                                          sort_keys=True, ensure_ascii=False),
                "best_seconds": row.get("best_seconds"),
                "min_wall_ms": min_wall,
                "cached": row.get("cached", False),
                "updated_at": updated,
                "host": host,
                "pyqcu_version": version,
            })
            for sample in row.get("samples", []) or []:
                if not isinstance(sample, Mapping):
                    continue
                status = sample.get("status")
                skipped = sample.get("skipped")
                if not status:
                    status = "skipped" if skipped else "ok"
                reason = sample.get("reason")
                if reason is None:
                    reason = skipped
                record_rows.append({
                    "schema_version": PROFILE_SCHEMA_VERSION,
                    **fields,
                    "label": sample.get("label", ""),
                    "config": json.dumps(_json_safe(sample.get("config", {})),
                                         sort_keys=True, ensure_ascii=False),
                    "status": status,
                    "reason": "" if reason is None else str(reason),
                    "seconds": json.dumps(sample.get("seconds", [])),
                    "median_seconds": sample.get("median_seconds"),
                    "mad_seconds": sample.get("mad_seconds"),
                    "best": str(sample.get("label", "")) == str(best_label),
                    "details": json.dumps(_json_safe(sample.get("details")),
                                          sort_keys=True, ensure_ascii=False),
                    "min_wall_ms": min_wall,
                    "updated_at": updated,
                    "host": host,
                    "pyqcu_version": version,
                })
        self._write_csv(self.profile_path, PROFILE_COLUMNS, profile_rows)
        self._write_csv(self.record_path, RECORD_COLUMNS, record_rows)

    @staticmethod
    def _write_csv(path: Path | None, columns: Sequence[str],
                   rows: Sequence[Mapping[str, Any]]) -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(
            prefix=path.name + ".tmp.", dir=str(path.parent))
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(columns),
                                        extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({name: row.get(name, "") for name in columns})
            os.replace(temp_name, path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise


def _call_with_timeout(measure: Callable[[Mapping[str, Any]], Any],
                       config: Mapping[str, Any],
                       timeout: float | None) -> Any:
    """Invoke ``measure``; enforce a soft per-call timeout when requested.

    This in-process guard is useful for Python/synthetic callbacks.  For
    native CUDA/KUPL calls use the subprocess-isolated runner in
    ``pyqcu.tools.solver_tune`` (a Python thread cannot interrupt a
    blocked C/CUDA call; only the parent killing a subprocess can).
    """
    if timeout is None:
        return measure(config)
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = measure(config)
        except BaseException as exc:  # re-raised in caller thread
            result["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(float(timeout))
    if worker.is_alive():
        raise TuneTimeout(
            f"candidate {config.get('label', '')!r} exceeded per-call "
            f"timeout {float(timeout):.3f}s")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _measure(
    measure: Callable[[Mapping[str, Any]], Any],
    config: Mapping[str, Any],
    *,
    warmup: int,
    repeat: int,
    timeout: float | None = None,
    time_key: str | None = None,
) -> tuple[list[float], Any]:
    for _ in range(max(0, int(warmup))):
        _call_with_timeout(measure, config, timeout)
    detail = None
    seconds: list[float] = []
    for _ in range(max(1, int(repeat))):
        started = time.perf_counter()
        detail = _call_with_timeout(measure, config, timeout)
        elapsed = time.perf_counter() - started
        if (time_key is not None and isinstance(detail, Mapping)
                and detail.get(time_key) is not None):
            elapsed = float(detail[time_key])
        seconds.append(elapsed)
    return seconds, detail


def search(
    key: TuneKey,
    candidates: Iterable[tuple[str, Mapping[str, Any]]],
    measure: Callable[[Mapping[str, Any]], Any],
    *,
    warmup: int = 0,
    repeat: int = 1,
    budget: float | None = None,
    cache: TuneCache | None = None,
    use_cache: bool = True,
    log: Callable[[str], None] | None = None,
    timeout: float | None = None,
    min_wall_ms: float | None = None,
    min_wall_factor: float = MIN_WALL_FACTOR,
    time_key: str | None = None,
) -> TuneResult:
    """Measure ``candidates`` in order and return the fastest.

    Semantics follow PyQCD-einsum's tune runner:

    * cache hit returns immediately without calling ``measure``;
    * candidates run in order; ties keep the earlier (production default
      first) candidate;
    * each candidate gets ``warmup + repeat`` calls; per-call exceptions and
      timeouts are recorded as ``status=error/timeout`` and do **not** abort
      the sweep;
    * ``min_wall_ms`` pruning: the upper bound starts at ``min_wall_ms`` (or
      ``timeout * 1000`` when only a timeout is given) and is lowered by
      each successful candidate's fastest call.  A candidate whose single
      call exceeds ``bound * min_wall_factor`` is aborted with the fixed
      reason string (min_wall_ms exceeded; this group was terminated) and
      marked ``status=pruned``;
    * the overall ``budget`` marks remaining candidates ``status=skipped``;
    * every sample (configs, intermediate details, iterations/residuals,
      statuses, timings) is stored in the JSON cache and exported to
      profile.csv / record.csv.
    """
    ordered = [(str(label), dict(config)) for label, config in candidates]
    if not ordered:
        raise ValueError("search needs at least one candidate")
    table = cache if cache is not None else TuneCache(default_cache_path())

    if use_cache:
        row = table.get(key)
        if row is not None:
            samples = []
            for item in row.get("samples", []):
                if not isinstance(item, Mapping):
                    continue
                skipped = item.get("skipped")
                status = str(item.get("status", "skipped" if skipped else "ok"))
                samples.append(TuneSample(
                    label=str(item.get("label", "")),
                    config=_json_safe(item.get("config", {})),
                    seconds=[float(value) for value in
                             item.get("seconds", [])],
                    median=item.get("median_seconds"),
                    mad=item.get("mad_seconds"),
                    details=item.get("details"),
                    skipped=skipped,
                    status=status,
                    reason=item.get("reason", skipped),
                ))
            return TuneResult(
                key=key,
                best_label=str(row.get("best_label", ordered[0][0])),
                best_config=row.get("best_config", ordered[0][1]),
                best_seconds=row.get("best_seconds"),
                samples=samples,
                cached=True,
                min_wall_ms=row.get("min_wall_ms"),
                elapsed_seconds=row.get("elapsed_seconds"),
            )

    samples: list[TuneSample] = []
    best: TuneSample | None = None
    started = time.perf_counter()
    bound_ms: float | None = None
    if min_wall_ms is not None and float(min_wall_ms) > 0:
        bound_ms = float(min_wall_ms)
    elif timeout is not None and float(timeout) > 0:
        bound_ms = float(timeout) * 1000.0
    factor = float(min_wall_factor)

    for label, config in ordered:
        if budget is not None and best is not None:
            if time.perf_counter() - started > float(budget):
                reason = f"budget {float(budget):.1f}s exhausted"
                samples.append(TuneSample(
                    label=label, config=config, skipped=reason,
                    status="skipped", reason=reason))
                if log is not None:
                    log(f"TUNE {key.row_id()}: {label} skipped (budget)")
                continue
        seconds: list[float] = []
        detail: Any = None
        candidate_start = time.perf_counter()
        try:
            for _ in range(max(0, int(warmup))):
                _call_with_timeout(measure, config, timeout)
            for _ in range(max(1, int(repeat))):
                call_start = time.perf_counter()
                detail = _call_with_timeout(measure, config, timeout)
                wall = time.perf_counter() - call_start
                if (time_key is not None and isinstance(detail, Mapping)
                        and detail.get(time_key) is not None):
                    wall = float(detail[time_key])
                wall_ms = wall * 1000.0
                if bound_ms is not None and wall_ms > bound_ms * factor:
                    raise TunePruned(wall_ms, bound_ms, details=detail)
                seconds.append(wall)
        except TuneTimeout as exc:
            sample = TuneSample(
                label=label, config=config, seconds=seconds,
                median=(float(statistics.median(seconds)) if seconds else None),
                mad=None, details=getattr(exc, "details", detail),
                status="timeout", reason=str(exc))
            samples.append(sample)
            if log is not None:
                log(f"TUNE {key.row_id()}: {label} timeout ({exc})")
            continue
        except TunePruned as exc:
            sample = TuneSample(
                label=label, config=config, seconds=seconds,
                median=(float(statistics.median(seconds)) if seconds else None),
                mad=None, details=exc.details,
                status="pruned", reason=str(exc))
            samples.append(sample)
            if log is not None:
                log(f"TUNE {key.row_id()}: {label} pruned ({exc})")
            continue
        except Exception as exc:  # noqa: BLE001 - record and continue sweep
            reason = f"{type(exc).__name__}: {exc}"
            sample = TuneSample(
                label=label, config=config, seconds=seconds,
                median=(float(statistics.median(seconds)) if seconds else None),
                mad=None, details=detail, status="error", reason=reason)
            samples.append(sample)
            if log is not None:
                log(f"TUNE {key.row_id()}: {label} error ({reason})")
            continue
        median = float(statistics.median(seconds))
        mad = float(statistics.median(abs(value - median)
                                      for value in seconds))
        sample = TuneSample(label=label, config=config, seconds=seconds,
                            median=median, mad=mad, details=detail,
                            status="ok", reason=None)
        samples.append(sample)
        if best is None or median < best.median:
            best = sample
        elif bound_ms is not None:
            # Keep the pruning bound from the fastest observed single call;
            # best selection itself uses median (robust to outliers).
            pass
        if bound_ms is not None and seconds:
            bound_ms = min(bound_ms, min(seconds) * 1000.0)
        if log is not None:
            log(f"TUNE {key.row_id()}: {label} {median:.6g}s "
                f"(mad {mad:.3g}, status=ok)")
    if best is None:
        # Everything was skipped/error/timeout: keep the caller's baseline.
        reason = "all candidates skipped"
        if samples:
            first_bad = samples[0]
            if first_bad.status in ("error", "timeout", "pruned"):
                reason = f"all candidates unavailable ({first_bad.status})"
        best = TuneSample(label=ordered[0][0], config=ordered[0][1],
                          details=reason, skipped=reason,
                          status="skipped", reason=reason)
        samples.insert(0, best)

    elapsed = time.perf_counter() - started
    result = TuneResult(
        key=key,
        best_label=best.label,
        best_config=best.config,
        best_seconds=best.median,
        samples=samples,
        searched=True,
        min_wall_ms=bound_ms,
        elapsed_seconds=elapsed,
    )
    if use_cache:
        table.put(key, {**result.as_dict(), "schema": _SCHEMA,
                        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        table.save()
    return result


def _cli(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default=None)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--show", default=None, metavar="ROW_ID")
    parser.add_argument("--clear", default=None, nargs="?", const="*",
                        metavar="ROW_ID")
    args = parser.parse_args(argv)
    table = TuneCache(args.cache if args.cache else default_cache_path())
    if table.load_error:
        print(f"cache load error: {table.load_error}")
    if args.clear is not None:
        if args.clear == "*":
            table.clear()
            table.save()
            print("cache cleared")
        else:
            if table.remove(args.clear):
                print(f"removed {args.clear}")
            else:
                print(f"no row {args.clear!r}")
        return 0
    if args.show is not None:
        row = table.rows.get(args.show)
        if row is None:
            print(f"no row {args.show!r}")
            return 1
        print(json.dumps(row, indent=1, sort_keys=True))
        return 0
    # Default: list rows with their winner.
    for row_id, row in sorted(table.rows.items()):
        print(f"{row_id}\t{row.get('best_label')}\t"
              f"{row.get('best_seconds')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
