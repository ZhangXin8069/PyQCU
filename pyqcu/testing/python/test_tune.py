#!/usr/bin/env python3
"""Contract tests for ``pyqcu.tools.tune`` (cache + search semantics).

Pure Python (no GPU/MPI): the measure callable is a synthetic sleep, so these
tests fix the *policy* — first-call tuning, cache hits, budget skipping,
merge-on-write and corrupt-file tolerance — not any backend timing.
"""
from __future__ import annotations

import json
import time

import pytest

from pyqcu.tools.tune import (
    AUTOTUNE_ENV,
    TuneCache,
    TuneKey,
    budget_seconds,
    default_cache_path,
    search,
    tuning_enabled,
)


def _key(operation: str = "solve", aux: str = "default") -> TuneKey:
    return TuneKey(backend="cuda", operation=operation, geometry="8x8x8x16",
                   dtype="c128", device="Z100SM", aux=aux)


def test_env_switch_parses_the_documented_word_list(monkeypatch):
    # Default is off when PYQCU_TUNE is unset/empty.
    monkeypatch.delenv(AUTOTUNE_ENV, raising=False)
    assert tuning_enabled() is False
    for value in ("0", "false", "off", "no", " OFF ", "", "unknown"):
        monkeypatch.setenv(AUTOTUNE_ENV, value)
        assert tuning_enabled() is False, value
    for value in ("1", "true", "on", "yes", " ON "):
        monkeypatch.setenv(AUTOTUNE_ENV, value)
        assert tuning_enabled() is True, value
    # Explicit argument beats the environment in both directions.
    monkeypatch.setenv(AUTOTUNE_ENV, "0")
    assert tuning_enabled(True) is True
    monkeypatch.setenv(AUTOTUNE_ENV, "1")
    assert tuning_enabled(False) is False


def test_budget_seconds(monkeypatch):
    monkeypatch.delenv("PYQCU_TUNE_BUDGET_MS", raising=False)
    assert budget_seconds() is None
    monkeypatch.setenv("PYQCU_TUNE_BUDGET_MS", "2500")
    assert budget_seconds() == pytest.approx(2.5)
    monkeypatch.setenv("PYQCU_TUNE_BUDGET_MS", "not-a-number")
    assert budget_seconds(7.0) == pytest.approx(7.0)


def test_search_caches_the_fastest_candidate_and_skips_on_hit(tmp_path):
    cache_path = tmp_path / "tune.json"
    table = TuneCache(cache_path)
    slept = {"slow": 0.0}

    def measure(config):
        time.sleep(config["delay"])
        if config["label"] == "slow":
            slept["slow"] += config["delay"]
        return {"iterations": int(config["delay"] * 1000)}

    candidates = [
        ("baseline", {"label": "baseline", "delay": 0.010}),
        ("fast", {"label": "fast", "delay": 0.002}),
        ("slow", {"label": "slow", "delay": 0.030}),
    ]
    result = search(_key(), candidates, measure, repeat=2, cache=table)
    assert result.searched and not result.cached
    assert result.best_label == "fast"
    assert result.best_seconds is not None and result.best_seconds < 0.02
    assert len(result.samples) == 3
    assert all(sample.median is not None for sample in result.samples)
    assert result.samples[1].details == {"iterations": 2}
    payload = json.loads(cache_path.read_text())
    assert payload["schema"] == "pyqcu.tune.v1"
    row = payload["rows"][_key().row_id()]
    assert row["best_label"] == "fast"
    assert [sample["label"] for sample in row["samples"]] == [
        "baseline", "fast", "slow"]

    # A second call must hit and must not sleep at all.
    before = slept["slow"]
    started = time.perf_counter()
    hit = search(_key(), candidates, measure, repeat=2,
                 cache=TuneCache(cache_path))
    elapsed = time.perf_counter() - started
    assert hit.cached and not hit.searched
    assert hit.best_label == "fast"
    assert slept["slow"] == before
    assert elapsed < 0.05


def test_budget_skips_remaining_candidates_and_records_them(tmp_path):
    table = TuneCache(tmp_path / "tune.json")
    calls = {"slow": 0}

    def measure(config):
        if config["label"] == "slow":
            calls["slow"] += 1
            time.sleep(0.05)
        return None

    candidates = [
        ("fast", {"label": "fast"}),
        ("slow", {"label": "slow"}),
        ("never", {"label": "never"}),
    ]
    result = search(_key("budget"), candidates, measure, repeat=1,
                    budget=0.01, cache=table)
    assert result.best_label == "fast"
    skipped = [sample for sample in result.samples if sample.skipped]
    assert skipped and skipped[0].label in {"slow", "never"}
    assert calls["slow"] in (0, 1)  # depending on where the budget tripped


def test_merge_on_write_keeps_rows_from_other_sessions(tmp_path):
    path = tmp_path / "tune.json"
    first = TuneCache(path)
    first.put(_key("op1"), {"best_label": "a", "best_seconds": 1.0,
                            "samples": []})
    first.save()

    # A stale in-memory view loaded before the second row existed.
    stale = TuneCache(path)
    second = TuneCache(path)
    second.put(_key("op2"), {"best_label": "b", "best_seconds": 2.0,
                             "samples": []})
    second.save()
    assert set(stale.rows) == {_key("op1").row_id()}
    payload = json.loads(path.read_text())
    assert set(payload["rows"]) == {
        _key("op1").row_id(), _key("op2").row_id()}


def test_corrupt_cache_is_reported_but_never_breaks_a_search(tmp_path):
    path = tmp_path / "tune.json"
    path.write_text("{not json", encoding="utf-8")
    table = TuneCache(path)
    assert table.load_error is not None
    result = search(_key("corrupt"), [("only", {"label": "only"})],
                    lambda config: None, cache=table)
    assert result.best_label == "only"
    payload = json.loads(path.read_text())
    assert _key("corrupt").row_id() in payload["rows"]


def test_remove_marks_the_deletion_for_save(tmp_path):
    path = tmp_path / "tune.json"
    table = TuneCache(path)
    key = _key("remove-me")
    table.put(key, {"best_label": "x", "best_seconds": 1.0, "samples": []})
    table.save()
    assert json.loads(path.read_text())["rows"].get(key.row_id())
    # A fresh instance must still delete the row, not resurrect it from disk.
    fresh = TuneCache(path)
    assert fresh.remove(key.row_id()) is True
    assert key.row_id() not in json.loads(path.read_text())["rows"]
    assert fresh.remove(key.row_id()) is False


def test_default_cache_path_uses_pyqcu_root(monkeypatch, tmp_path):
    monkeypatch.delenv("PYQCU_TUNE_CACHE", raising=False)
    monkeypatch.setenv("PYQCU_ROOT", str(tmp_path))
    assert default_cache_path() == tmp_path / "data" / "tune" / "pyqcu-tune.json"
    monkeypatch.setenv("PYQCU_TUNE_CACHE", str(tmp_path / "x.json"))
    assert default_cache_path() == tmp_path / "x.json"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_timeout_and_error_are_recorded_and_sweep_continues(tmp_path):
    table = TuneCache(tmp_path / "tune.json")
    from pyqcu.tools.tune import TuneTimeout

    def measure(config):
        delay = config["delay"]
        if delay == "timeout":
            time.sleep(0.2)
            return None
        if delay == "error":
            raise RuntimeError("boom")
        time.sleep(0.002)
        return {"ok": True}

    candidates = [
        ("timeout", {"delay": "timeout"}),
        ("error", {"delay": "error"}),
        ("good", {"delay": 0.002}),
    ]
    result = search(_key("statuses"), candidates, measure, repeat=1,
                    timeout=0.05, cache=table)
    assert [sample.status for sample in result.samples] == [
        "timeout", "error", "ok"]
    assert "timeout" in (result.samples[0].reason or "")
    assert "boom" in (result.samples[1].reason or "")
    assert result.best_label == "good"


def test_min_wall_ms_prunes_slower_candidates(tmp_path):
    table = TuneCache(tmp_path / "tune.json")
    calls = []

    def measure(config):
        calls.append(config["label"])
        time.sleep(config["delay"])
        return {"label": config["label"]}

    candidates = [
        ("fast", {"label": "fast", "delay": 0.005}),
        ("slow", {"label": "slow", "delay": 0.05}),
        ("fast2", {"label": "fast2", "delay": 0.004}),
    ]
    result = search(_key("prune"), candidates, measure, repeat=1,
                    min_wall_ms=20.0, cache=table)
    slow = [sample for sample in result.samples if sample.label == "slow"][0]
    assert slow.status == "pruned"
    assert "耗时大于min_wall_ms,此组被终止" in (slow.reason or "")
    assert result.best_label in {"fast", "fast2"}
    assert all(sample.status == "ok" for sample in result.samples
               if sample.label != "slow")


def test_profile_and_record_csv_sidecars(tmp_path):
    cache_path = tmp_path / "tune.json"
    table = TuneCache(cache_path)
    result = search(
        _key("csv"), [("a", {"label": "a"}), ("b", {"label": "b"})],
        lambda config: {"iterations": 3, "detail": {"x": 1}},
        repeat=1, cache=table)
    assert result.searched
    profile = cache_path.with_name("pyqcu.solver.profile.csv")
    record = cache_path.with_name("pyqcu.solver.record.csv")
    assert profile.is_file() and record.is_file()
    profile_text = profile.read_text().splitlines()
    record_text = record.read_text().splitlines()
    assert profile_text[0].startswith("schema_version,")
    assert "best_label" in profile_text[0]
    assert len(profile_text) == 2
    assert len(record_text) == 3
    assert "status" in record_text[0]
    from pyqcu.tools.tune import read_records
    rows = read_records(cache_path)
    assert [row["label"] for row in rows] == ["a", "b"]
    assert sum(row["best"] == "True" for row in rows) == 1


def test_time_key_allows_backend_reported_timing(tmp_path):
    table = TuneCache(tmp_path / "tune.json")

    def measure(config):
        time.sleep(0.002)
        return {"metric_seconds": config["reported"],
                "iterations": config["reported"] * 100}

    result = search(
        _key("timekey"),
        [("slow", {"reported": 0.2}), ("reported-fast", {"reported": 0.01})],
        measure, repeat=1, time_key="metric_seconds", cache=table)
    assert result.best_label == "reported-fast"
    assert result.best_seconds == pytest.approx(0.01)
