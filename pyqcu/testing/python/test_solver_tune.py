#!/usr/bin/env python3
"""Planner contract tests for pyqcu.tools.solver_tune (pure, no GPU/MPI)."""
from __future__ import annotations

import pytest

from pyqcu.tools import solver_tune as st


def test_enumerate_grids_enforces_mg_grid_and_min_local():
    grids = st.enumerate_grids(
        (8, 8, 8, 16), 4, backend="cuda", mg_grid=(4, 4, 4, 4),
        min_local=4, block_size=256)
    assert (1, 1, 2, 2) in grids
    assert (1, 1, 1, 4) not in grids  # local odd-Schur z/odd t not 4-divisible
    assert all(
        all(v >= 4 for v in (8 // g[0], 8 // g[1], 8 // g[2], 16 // g[3]))
        for g in grids)
    # A block larger than the local parity volume excludes the grid.
    assert st.enumerate_grids(
        (8, 8, 8, 16), 4, backend="cuda", mg_grid=(4, 4, 4, 4),
        min_local=4, block_size=4096) == []


def test_enumerate_grids_supports_non_power_of_two_ranks():
    grids = st.enumerate_grids((12, 12, 12, 24), 3, backend="kupl",
                               min_local=4)
    assert (1, 1, 1, 3) in grids and (3, 1, 1, 1) in grids
    assert all(g[0] * g[1] * g[2] * g[3] == 3 for g in grids)
    with pytest.raises(ValueError):
        st.enumerate_grids((8, 8, 8, 16), 0)
    with pytest.raises(ValueError):
        st.enumerate_grids((8, 8, 8, 16), -2)


def test_thread_candidates_explicit_and_auto():
    assert st.thread_candidates(2, explicit=[4, 8, 4]) == [4, 8]
    assert st.thread_candidates(2, cpus_per_rank=8) == [8, 4, 2, 1]
    with pytest.raises(ValueError):
        st.thread_candidates(2, explicit=[0])


def test_solver_presets_are_ordered_and_backend_specific():
    cuda = st.solver_presets("cuda", "c128")
    assert cuda[0][0] == "mg_best"
    assert any(label == "bistabcg-mixed" for label, _ in cuda)
    assert not any(label == "bistabcg-full" for label, _ in cuda)
    cuda64 = st.solver_presets("cuda", "c64")
    assert not any(label == "bistabcg-mixed" for label, _ in cuda64)
    assert any(label == "bistabcg-full" for label, _ in cuda64)
    kupl = st.solver_presets("kupl", "c128")
    assert kupl[0][0] == "mg_test50"
    base = kupl[0][1]
    assert base["mu_post"] == 6 and base["nv_tol"] == pytest.approx(0.05)
    assert base["mixed_coarse"] and base["fine64"]
    assert not any(label == "mg_two_stage" for label, _ in kupl)
    assert any(label == "mg_two_stage" for label, _ in cuda)
    torch = st.solver_presets("torch", "c128")
    assert torch[0][0] == "mg_base"
    assert torch[0][1]["outer"] == "bicgstab"
    assert any(label == "bistabcg-mixed" for label, _ in torch)
    assert not any(label == "bistabcg-full" for label, _ in torch)


@pytest.mark.parametrize("backend", ["cuda", "kupl", "torch"])
def test_bistabcg_preset_matches_dtype(backend):
    p128 = dict(st.solver_presets(backend, "c128"))
    p64 = dict(st.solver_presets(backend, "c64"))
    assert "bistabcg-mixed" in p128 and "bistabcg-full" not in p128
    assert p128["bistabcg-mixed"]["precision"] == "mixed"
    assert "bistabcg-full" in p64 and "bistabcg-mixed" not in p64
    assert p64["bistabcg-full"]["precision"] == "full"


def test_torch_bistabcg_command_sets_dtype_and_full_only(tmp_path):
    gauge = tmp_path / "gauge.h5"
    source = tmp_path / "source.h5"
    report = tmp_path / "report.json"
    for dtype, precision, want_full_only in (
            ("c64", "full", True), ("c128", "mixed", False)):
        args = st._parse_args([
            "--backend", "torch", "--lat", "8", "8", "8", "16",
            "--ranks", "1", "--dtype", dtype,
            "--gauge", str(gauge), "--source", str(source),
        ])
        config = {
            "backend": "torch", "dtype": dtype, "grid": (1, 1, 1, 1),
            "solver": "bistabcg", "precision": precision,
        }
        command = st._bistabcg_command(
            args, config, gauge=gauge, source=source, mass=0.05, csw=1.0,
            report=report)
        assert command[command.index("--dtype") + 1] == dtype
        assert ("--full-only" in command) is want_full_only


def test_candidate_matrix_multiplies_solver_grid_and_backend_layout():
    presets = st.solver_presets("cuda", "c128", quick=True)
    matrix = st.build_candidate_matrix(
        backend="cuda", dtype="c128", lattice=(8, 8, 8, 16), ranks=4,
        presets=presets, block_sizes=(256, 128), min_local=4)
    labels = [label for label, _, _ in matrix]
    assert any("mg_best" in label and "bs=256" in label for label in labels)
    assert any("mg_best" in label and "bs=128" in label for label in labels)
    assert any("grid=1x1x2x2" in label for label in labels)
    kupl_presets = st.solver_presets("kupl", "c128", quick=True)
    kupl_matrix = st.build_candidate_matrix(
        backend="kupl", dtype="c128", lattice=(8, 8, 8, 16), ranks=2,
        presets=kupl_presets, threads=(2, 1), min_local=4)
    assert any("thr=2" in label for label, _, _ in kupl_matrix)
    assert any("thr=1" in label for label, _, _ in kupl_matrix)


def test_cuda_block_sizes_must_be_power_of_two_16_to_256():
    presets = st.solver_presets("cuda", "c128", quick=True)
    with pytest.raises(ValueError):
        st.build_candidate_matrix(
            backend="cuda", dtype="c128", lattice=(8, 8, 8, 16), ranks=1,
            presets=presets, block_sizes=(512,))
    with pytest.raises(ValueError):
        st.build_candidate_matrix(
            backend="cuda", dtype="c128", lattice=(8, 8, 8, 16), ranks=1,
            presets=presets, block_sizes=(96,))


def test_extract_mg_metrics_and_gate_helpers():
    report = {
        "status": "PASS", "wall_seconds": 1.5,
        "final_true_residual": 2e-9, "residual_acceptance": 1e-8,
        "iterations": 12, "in_run_setup": {"total_seconds": 3.0},
        "preconditioner_gate_events": 0,
        "preconditioner_gate_disabled": False,
    }
    metrics = st._extract_mg_metrics("cuda", report)
    assert metrics["solve_seconds"] == pytest.approx(1.5)
    assert metrics["setup_seconds"] == pytest.approx(3.0)
    assert metrics["total_seconds"] == pytest.approx(4.5)
    assert metrics["iterations"] == 12


def test_run_process_timeout_kills_process_group(tmp_path):
    import sys
    import time

    started = time.monotonic()
    with pytest.raises(st._tune.TuneTimeout):
        st._run_process(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            {}, tmp_path / "timeout.log", 0.3)
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    # A normal short command still returns its exit code.
    assert st._run_process(
        [sys.executable, "-c", "print('ok')"],
        {}, tmp_path / "ok.log", 5.0) == 0
    assert "ok" in (tmp_path / "ok.log").read_text(encoding="utf-8")


def test_kupl_stout_requires_prestouted_marker():
    with pytest.raises(SystemExit):
        st._parse_args([
            "--backend", "kupl", "--stout-nstep", "1",
        ])
    args = st._parse_args([
        "--backend", "kupl", "--stout-nstep", "1",
        "--stout-already-applied",
    ])
    assert args.stout_already_applied is True


def test_extract_kupl_mg_iterations_and_torch_mixed_iterations():
    kupl_report = {
        "status": "PASS", "wall_seconds": 1.0,
        "final_true_residual": 1e-9, "residual_acceptance": 5e-9,
        "iterations_per_source": [12], "builder_seconds": 8.0,
    }
    metrics = st._extract_mg_metrics("kupl", kupl_report)
    assert metrics["iterations"] == 12
    assert metrics["setup_seconds"] == pytest.approx(8.0)
    torch_report = {
        "status": "PASS",
        "mixed": {"median_seconds": 0.2,
                  "samples": [{"iterations": 33,
                               "relative_residual": 1e-9}]},
        "high": {"median_seconds": 0.4,
                 "samples": [{"iterations": 31, "relative_residual": 1e-9}]},
    }
    mixed = st._extract_bistabcg_metrics("torch", "mixed", torch_report)
    assert mixed["iterations"] == 33
    assert mixed["final_true_residual"] == pytest.approx(1e-9)


def test_extract_bistabcg_setup_timings_and_report_fields():
    report = {
        "status": "PASS",
        "ranks": [{
            "timings": {
                "clover_schur_bistabcg_solve": {
                    "steady": {"operation_seconds": {"median": 1.25}}},
                "clover_setup_even": {
                    "steady": {"operation_seconds": {"median": 0.1}}},
                "clover_setup_odd": {
                    "steady": {"operation_seconds": {"median": 0.05}}},
            },
            "solver_native": {"iterations": [7, 7]},
            "independent_true_residual": {"value": 1e-9, "acceptance": 5e-9},
        }],
    }
    metrics = st._extract_bistabcg_metrics("cuda", "mixed", report)
    assert metrics["solve_seconds"] == pytest.approx(1.25)
    assert metrics["setup_seconds"] == pytest.approx(0.15)
    assert metrics["iterations"] == 7
    assert metrics["final_true_residual"] == pytest.approx(1e-9)
    torch_report = {
        "status": "PASS",
        "setup_seconds": {"torch.complex128": 0.2, "torch.complex64": 0.1},
        "mixed": {"median_seconds": 0.3,
                  "samples": [{"iterations": 9,
                               "relative_residual": 2e-9}]},
    }
    mixed = st._extract_bistabcg_metrics("torch", "mixed", torch_report)
    assert mixed["setup_seconds"] == pytest.approx(0.3)
    assert mixed["iterations"] == 9


def test_extract_mg_metrics_includes_separate_two_stage_time():
    report = {
        "status": "PASS", "wall_seconds": 1.2,
        "two_stage_seconds": 0.75,
        "final_true_residual": 4e-9, "residual_acceptance": 1e-8,
        "iterations": 21,
    }
    metrics = st._extract_mg_metrics("cuda", report)
    assert metrics["solve_seconds"] == pytest.approx(1.95)
    assert metrics["two_stage_seconds"] == pytest.approx(0.75)
    assert "two_stage_seconds" in metrics


def test_validate_rejects_missing_iterations():
    class Args:
        acceptance_atol = 1e-8

    report = {
        "status": "PASS",
        "preconditioner_gate_events": 0,
        "preconditioner_gate_disabled": False,
    }
    metrics = {"solve_seconds": 1.0, "final_true_residual": 1e-9,
               "residual_acceptance": 1e-8, "iterations": None}
    with pytest.raises(st.CandidateRejected):
        st._validate_candidate(
            Args(), {"backend": "cuda", "solver": "mg"}, report, metrics)


def test_require_repo_drivers_reports_checkout_only(monkeypatch):
    monkeypatch.setattr(st.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit) as exc_info:
        st._require_repo_drivers()
    assert "checkout" in str(exc_info.value)


def test_cuda_mg_presets_include_bug50_mu8_and_mu10():
    labels = [label for label, _ in st.solver_presets("cuda", "c128")]
    assert "mg_mu8" in labels and "mg_mu10" in labels
    assert labels[0] == "mg_best"
    base = dict(st.solver_presets("cuda", "c128"))["mg_best"]
    assert base["dof"] == [12, 20]
    assert base["mg_grid"] == [4, 4, 4, 4]
    assert base["nv_iters"] == 3 and base["mu_pre"] == 0
    assert base["coarse_max_iter"] == 8
    assert base["coarse_tol_factor"] == pytest.approx(1e9)

