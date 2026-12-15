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
    displaced by noise.
``TuneCache``
    A JSON table keyed by ``TuneKey.as_dict()`` with one row per identity.
    Rows store the winner *and every measured sample* so a tuning decision
    can be audited later without rerunning it.  Writes are atomic
    (unique temp file + ``os.replace``) and merge with the on-disk table so
    two sequential tuning jobs do not drop each other's rows — the repository
    runs one tuning job at a time; concurrent writers are last-write-wins on
    the whole file (unique temp paths prevent multi-node rank collisions).
Environment
-----------
``PYQCU_TUNE``
    ``0/false/off/no`` disables tuning (production runs then fall back to the
    caller's default candidate).  Default: enabled.
``PYQCU_TUNE_CACHE``
    Cache path override.  Default: ``$PYQCU_ROOT/data/tune/pyqcu-tune.json``
    when ``PYQCU_ROOT`` is set, else ``~/.cache/pyqcu/tune.json``.
``PYQCU_TUNE_BUDGET_MS``
    Wall-clock budget for one search, in milliseconds.  Once exceeded, the
    remaining candidates are marked ``skipped`` instead of measured.
"""
from __future__ import annotations

import json
import os
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "AUTOTUNE_ENV",
    "CACHE_ENV",
    "BUDGET_ENV",
    "TuneKey",
    "TuneSample",
    "TuneResult",
    "TuneCache",
    "tuning_enabled",
    "budget_seconds",
    "default_cache_path",
    "search",
]

#: ``0/false/off/no`` disables tuning; the parser below is the single source
#: of truth so ``bool("0")`` can never silently force tuning on.
AUTOTUNE_ENV = "PYQCU_TUNE"
CACHE_ENV = "PYQCU_TUNE_CACHE"
BUDGET_ENV = "PYQCU_TUNE_BUDGET_MS"

_OFF = frozenset({"0", "false", "off", "no"})
_SCHEMA = "pyqcu.tune.v1"


def _switch(value: Any, default: str = "1") -> bool:
    if value is None:
        value = os.environ.get(AUTOTUNE_ENV, default)
    if isinstance(value, str):
        return value.strip().lower() not in _OFF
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


def default_cache_path() -> Path:
    """The cache file used when ``PYQCU_TUNE_CACHE`` is not set."""
    explicit = os.environ.get(CACHE_ENV)
    if explicit:
        return Path(explicit).expanduser()
    root = os.environ.get("PYQCU_ROOT")
    if root:
        return Path(root).expanduser() / "data" / "tune" / "pyqcu-tune.json"
    return Path.home() / ".cache" / "pyqcu" / "tune.json"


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

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "config": _json_safe(self.config),
            "seconds": [float(value) for value in self.seconds],
            "median_seconds": self.median,
            "mad_seconds": self.mad,
            "details": _json_safe(self.details),
            "skipped": self.skipped,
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.as_dict(),
            "best_label": self.best_label,
            "best_config": _json_safe(self.best_config),
            "best_seconds": self.best_seconds,
            "samples": [sample.as_dict() for sample in self.samples],
            "cached": self.cached,
            "searched": self.searched,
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
                 save_enabled: bool = True) -> None:
        self.path = Path(path).expanduser() if path is not None else None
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


def _measure(
    measure: Callable[[Mapping[str, Any]], Any],
    config: Mapping[str, Any],
    *,
    warmup: int,
    repeat: int,
) -> tuple[list[float], Any]:
    for _ in range(max(0, int(warmup))):
        measure(config)
    detail = None
    seconds: list[float] = []
    for _ in range(max(1, int(repeat))):
        started = time.perf_counter()
        detail = measure(config)
        seconds.append(time.perf_counter() - started)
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
) -> TuneResult:
    """Measure ``candidates`` in order and return the fastest.

    A cache hit skips the measurement entirely.  On a miss the search runs
    ``warmup + repeat`` calls per candidate; once the wall-clock ``budget``
    is exhausted the remaining candidates are recorded as ``skipped`` rather
    than silently dropped, and the best measured candidate so far wins.
    The winner (with every sample) is written back to ``cache`` so later
    processes hit.
    """
    ordered = [(str(label), dict(config)) for label, config in candidates]
    if not ordered:
        raise ValueError("search needs at least one candidate")
    table = cache if cache is not None else TuneCache(default_cache_path())

    if use_cache:
        row = table.get(key)
        if row is not None:
            samples = [
                TuneSample(
                    label=str(item.get("label", "")),
                    config=_json_safe(item.get("config", {})),
                    seconds=[float(value) for value in
                             item.get("seconds", [])],
                    median=item.get("median_seconds"),
                    mad=item.get("mad_seconds"),
                    details=item.get("details"),
                    skipped=item.get("skipped"),
                )
                for item in row.get("samples", [])
                if isinstance(item, Mapping)
            ]
            return TuneResult(
                key=key,
                best_label=str(row.get("best_label", ordered[0][0])),
                best_config=row.get("best_config", ordered[0][1]),
                best_seconds=row.get("best_seconds"),
                samples=samples,
                cached=True,
            )

    samples: list[TuneSample] = []
    best: TuneSample | None = None
    started = time.perf_counter()
    for label, config in ordered:
        if budget is not None and best is not None:
            if time.perf_counter() - started > float(budget):
                samples.append(TuneSample(
                    label=label, config=config,
                    skipped=f"budget {float(budget):.1f}s exhausted"))
                if log is not None:
                    log(f"TUNE {key.row_id()}: {label} skipped (budget)")
                continue
        seconds, detail = _measure(measure, config, warmup=warmup,
                                   repeat=repeat)
        median = float(statistics.median(seconds))
        mad = float(statistics.median(abs(value - median)
                                      for value in seconds))
        sample = TuneSample(label=label, config=config, seconds=seconds,
                            median=median, mad=mad, details=detail)
        samples.append(sample)
        if best is None or median < best.median:
            best = sample
        if log is not None:
            log(f"TUNE {key.row_id()}: {label} {median:.6g}s "
                f"(mad {mad:.3g})")
    if best is None:
        # Everything was skipped: keep the caller's baseline.
        best = TuneSample(label=ordered[0][0], config=ordered[0][1],
                          details="all candidates skipped")
        samples.insert(0, best)

    result = TuneResult(
        key=key,
        best_label=best.label,
        best_config=best.config,
        best_seconds=best.median,
        samples=samples,
        searched=True,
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
