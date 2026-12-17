#!/usr/bin/env python3
"""Build corrected AC9R aligned best-config / tuned-QUDA workbook from results.

Corrected campaign 2026-12-17 PM (supersedes the 1000-iteration / smallE
version): max_iter=5000, solver targets 5e-7/5e-9 with gates 1e-6/1e-8,
qcu_mg_smallE_* fake-MG arms removed, every row exposes exact configuration
and true_final_residual/final_iterations (plus medians/lists).  Evidence:
logs/v202612172050.txt (third correction/v3), logs/v202612170959.txt (v2 correction), logs/v202612170615.txt (first correction).
Third correction (2026-12-17 evening): v2 qcu_mg_best_* rows were invalidated
by a broken in-run null basis (clover_odd_inv alias used as A_oo^{-1} by the
symmetric BiCGStab preconditioner; FGMRES-GATE disabled it and tuner picked
mu35).  This generator reads v3 (v2 standalone/QUDA + fixed MG re-runs);
never publish MG rows with gate_disabled=True or without the explicit-cache
spot check.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import subprocess
import sys

REPO = pathlib.Path('/work/home/ac9rhm6bgh/PyQCU')
JOB = pathlib.Path('/work/home/ac9rhm6bgh/.claude/jobs/1ecae12b/tmp')
BASE = JOB / 'ac9r-aligned-results-v3'
SUMMARY = BASE / 'aligned_summary.json'
OUT = REPO / 'docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx'
CELL_ORDER = [f'{lat}:{c}' for lat in ('L24', 'L32') for c in
              ('raw_point', 'raw_wall', 'raw_laplace',
               'stout_point', 'stout_wall', 'stout_laplace')]
ARMS = [
    'qcu_bicg_c64', 'qcu_bicg_c128_full', 'qcu_bicg_c128_mixed',
    'qcu_mg_best_c64', 'qcu_mg_best_c128',
    'quda_bicg_c64', 'quda_bicg_c128_full', 'quda_bicg_c128_mixed',
    'quda_mg_n6_post8_c64', 'quda_mg_n6_post8_c128',
]
sys.path.insert(0, str(JOB / 'pydeps'))
sys.path.insert(0, str(REPO / 'refer/huzc'))
import workbook_xlsx  # noqa: E402


def load():
    return json.load(open(SUMMARY))


def cell_parts(cell):
    sm, src = cell.split('_', 1)
    return ('stout' if sm == 'stout' else 'raw', src)


def val(r, key, default=''):
    v = r.get(key)
    return default if v is None else v


def best_pass(cands):
    ok = [r for r in cands if r and r.get('strict_gate') == 'PASS'
          and isinstance(r.get('solve_s'), (int, float))]
    if not ok:
        return None
    return min(ok, key=lambda r: float(r['solve_s']))


def ratio(a, b):
    try:
        return round(float(a) / float(b), 4)
    except Exception:
        return ''


def build_sheets(data):
    rows = data['rows']
    tune = data['tune_candidates']
    manifests = data.get('manifests', {})
    rm = {(r['lattice'], r['cell'], r['arm']): r for r in rows}

    lat_cells = [
        ('L24', ('raw_point', 'raw_wall', 'raw_laplace',
                 'stout_point', 'stout_wall', 'stout_laplace')),
        ('L32', ('raw_point', 'raw_wall', 'raw_laplace',
                 'stout_point', 'stout_wall', 'stout_laplace')),
    ]
    if any(r['lattice'] == 'L48' for r in rows):
        lat_cells.append(('L48', ('raw_point',)))

    # 01 configs
    cfg_headers = ['arm', 'side', 'family', 'dtype', 'role', 'entry',
                   'options', 'env', 'notes']
    cfg_rows = []
    defs = [
        ('qcu_bicg_c64', 'qcu', 'bicg', 'c64', 'standalone_best',
         'benchmark_qcu_lime_mpi.py',
         '--dtype c64 --atol 5e-7 --max-iter 5000 --warmups 1 --repeats 3(L24)/2(L32/L48)',
         '', 'standalone c64; solver target 5e-7; gate 1e-6*1.05'),
        ('qcu_bicg_c128_full', 'qcu', 'bicg', 'c128', 'standalone_full',
         'benchmark_qcu_lime_mpi.py',
         '--dtype c128 --atol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2',
         '', 'uniform double standalone; solver target 5e-9; gate 1e-8*1.05'),
        ('qcu_bicg_c128_mixed', 'qcu', 'bicg', 'c128', 'standalone_other',
         'benchmark_qcu_lime_mpi.py',
         '--dtype c128 --atol 5e-9 --mixed-precision --max-iter 5000 --warmups 1 --repeats 3/2',
         'PYQCU_CLOVER_BISTABCG_MIXED=1', 'other config G40 true mixed standalone'),
        ('qcu_mg_best_c64', 'qcu', 'mg', 'c64', 'best_mg',
         'solve_case.py --backend cuda',
         '--levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-budget 600 --tune-repeat 1 --tune-force --build-batch-size 4(L24/L32)/1(L48) --atol 5e-7 --acceptance-atol 1e-6 --max-iter 5000',
         '', 'aligned mg_best E20/grid4444/nv3 + per-cell tune all 11 candidates; L48 batch1 retry'),
        ('qcu_mg_best_c128', 'qcu', 'mg', 'c128', 'best_mg',
         'solve_case.py --backend cuda',
         'same mg_best command as c64 with --dtype c128 --atol 5e-9 --acceptance-atol 1e-8 --max-iter 5000; --build-batch-size 1 on L48',
         'PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1 (L24/L32); L48 coarse-c64 only',
         'aligned mg_best c128; L48 16GB DCU boundary coarse-c64 only + fine64 unset'),
        ('quda_bicg_c64', 'quda', 'bicg', 'c64', 'standalone_tuned',
         'benchmark_quda_lime_mpi.py',
         '--dtype c64 --solver bicgstab --tol 1e-6 --solve-tol 5e-7 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning',
         'QUDA_PATH=$HOME/quda-build/quda-install-full QUDA_ENABLE_TUNING=1 QUDA_RESOURCE_PATH=<job>',
         'full QUDA tuned; gate 1e-6, solver target 5e-7; post-tune steady'),
        ('quda_bicg_c128_full', 'quda', 'bicg', 'c128', 'standalone_full_tuned',
         'benchmark_quda_lime_mpi.py',
         '--dtype c128 --solver bicgstab --sloppy-precision double --tol 1e-8 --solve-tol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning',
         'QUDA_ENABLE_TUNING=1', 'other config uniform double tuned; gate 1e-8, solver target 5e-9'),
        ('quda_bicg_c128_mixed', 'quda', 'bicg', 'c128', 'standalone_mixed_tuned',
         'benchmark_quda_lime_mpi.py',
         '--dtype c128 --solver bicgstab --sloppy-precision single --tol 1e-8 --solve-tol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning',
         'QUDA_ENABLE_TUNING=1', 'full QUDA mixed c128 (double outer/true residual + single sloppy)'),
        ('quda_mg_n6_post8_c64', 'quda', 'mg', 'c64', 'mg_tuned',
         'benchmark_quda_lime_mpi.py',
         '--dtype c64 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 --tol 1e-6 --solve-tol 5e-7 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning',
         'QUDA_ENABLE_TUNING=1 QUDA_RESOURCE_PATH=<job>', 'full QUDA tuned MG c64; gate 1e-6, solver target 5e-7'),
        ('quda_mg_n6_post8_c128', 'quda', 'mg', 'c128', 'mg_tuned',
         'benchmark_quda_lime_mpi.py',
         '--dtype c128 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 --tol 1e-8 --solve-tol 5e-9 --max-iter 5000 --warmups 1 --repeats 3/2 --quda-tuning',
         'QUDA_ENABLE_TUNING=1', 'full QUDA tuned MG c128 (QUDA standard mixed precision); gate 1e-8, solver target 5e-9'),
    ]
    for x in defs:
        cfg_rows.append(dict(zip(cfg_headers, x)))

    # 02 matrix rows
    row_headers = [
        'lattice', 'cell', 'smearing', 'source', 'dtype', 'arm', 'side',
        'family', 'config_kind', 'status', 'strict_gate', 'solve_median_s',
        'true_final_residual', 'final_iterations', 'iterations_median',
        'iterations_per_solve', 'iterations_reported', 'iterations_source',
        'iterations_parse_note', 'tol', 'solver_atol', 'max_iter',
        'residual_acceptance', 'converged', 'setup_s',
        'outer', 'smoother', 'mu_pre', 'mu_post', 'levels', 'dof', 'mg_grid',
        'nv_iters', 'coarse_max_iter', 'coarse_tol_factor', 'restart',
        'build_batch_size', 'coarse_c64', 'fine64', 'tune_best_label',
        'tune_best_config', 'tune_candidates', 'preconditioner_gate_disabled',
        'preconditioner_gate_events',
        'quda_solver', 'quda_levels', 'quda_nvec_resolved', 'quda_mg_block',
        'quda_nu_pre', 'quda_nu_post', 'quda_inverter', 'quda_precision',
        'quda_sloppy_precision', 'quda_mixed_precision_mg', 'quda_tol',
        'quda_solve_tol', 'quda_max_iter', 'quda_tuning_enabled',
        'quda_tuning_env', 'quda_contract_tuning_enabled',
        'quda_contract_env_enabled', 'quda_tunecache_sha256',
        'quda_tunecache_lines', 'quda_tune_log_loaded_sets',
        'quda_tune_log_saved_sets', 'quda_setup_s', 'quda_warmup_wall_s',
        'config_description', 'job_id', 'report_json', 'notes',
    ]
    matrix_rows = []
    for lat, cells in lat_cells:
        for cell in cells:
            sm, src = cell_parts(cell)
            for arm in ARMS:
                r = rm.get((lat, cell, arm), {})
                logev = r.get('quda_tune_log') or {}
                tc = r.get('quda_tunecache') or {}
                notes = ''
                if r.get('missing'):
                    notes = 'MISSING report'
                elif r.get('error'):
                    notes = 'error: ' + r['error']
                if r.get('side') == 'quda':
                    if r.get('status') == 'PASS' and not r.get('quda_tuning_enabled'):
                        notes = (notes + '; ' if notes else '') + 'ERROR: tuned protocol requires quda_tuning_enabled=true'
                    if r.get('quda_tuning_enabled'):
                        notes = (notes + '; ' if notes else '') + (
                            f"QUDA tune on; log loaded={logev.get('loaded_sets')} "
                            f"saved={logev.get('saved_sets')} cache_not_found={logev.get('cache_file_not_found')}")
                if isinstance(r.get('final_iterations'), (int, float)) and r.get('max_iter') and int(r['final_iterations']) >= int(r['max_iter']):
                    notes = (notes + '; ' if notes else '') + f"hit max_iter={r['max_iter']} (not converged)"
                matrix_rows.append({
                    'lattice': lat, 'cell': cell, 'smearing': sm, 'source': src,
                    'dtype': r.get('dtype'), 'arm': arm, 'side': r.get('side'),
                    'family': r.get('family'), 'config_kind': r.get('config_kind'),
                    'status': val(r, 'status'), 'strict_gate': val(r, 'strict_gate'),
                    'solve_median_s': val(r, 'solve_s'),
                    'true_final_residual': val(r, 'true_final_residual'),
                    'final_iterations': val(r, 'final_iterations'),
                    'iterations_median': val(r, 'iterations_median'),
                    'iterations_per_solve': val(r, 'iterations_per_solve'),
                    'iterations_reported': val(r, 'iterations_reported'),
                    'iterations_source': val(r, 'iterations_source'),
                    'iterations_parse_note': val(r, 'iterations_parse_note'),
                    'tol': val(r, 'tol'), 'solver_atol': val(r, 'solver_atol'),
                    'max_iter': val(r, 'max_iter'),
                    'residual_acceptance': val(r, 'residual_acceptance'),
                    'converged': val(r, 'converged'), 'setup_s': val(r, 'setup_s'),
                    'outer': val(r, 'outer'), 'smoother': val(r, 'smoother'),
                    'mu_pre': val(r, 'mu_pre'), 'mu_post': val(r, 'mu_post'),
                    'levels': val(r, 'levels'), 'dof': str(val(r, 'dof')),
                    'mg_grid': str(val(r, 'mg_grid')), 'nv_iters': val(r, 'nv_iters'),
                    'coarse_max_iter': val(r, 'coarse_max_iter'),
                    'coarse_tol_factor': val(r, 'coarse_tol_factor'),
                    'restart': val(r, 'restart'),
                    'build_batch_size': val(r, 'build_batch_size'),
                    'coarse_c64': val(r, 'coarse_c64'), 'fine64': val(r, 'fine64'),
                    'tune_best_label': val(r, 'tune_best_label'),
                    'tune_best_config': val(r, 'tune_best_config'),
                    'tune_candidates': val(r, 'tune_candidates'),
                    'preconditioner_gate_disabled': val(r, 'preconditioner_gate_disabled'),
                    'preconditioner_gate_events': val(r, 'preconditioner_gate_events'),
                    'quda_solver': val(r, 'quda_solver'),
                    'quda_levels': val(r, 'quda_levels'),
                    'quda_nvec_resolved': str(val(r, 'quda_nvec_resolved')),
                    'quda_mg_block': str(val(r, 'quda_mg_block')),
                    'quda_nu_pre': val(r, 'quda_nu_pre'),
                    'quda_nu_post': val(r, 'quda_nu_post'),
                    'quda_inverter': val(r, 'quda_inverter'),
                    'quda_precision': val(r, 'quda_precision'),
                    'quda_sloppy_precision': val(r, 'quda_sloppy_precision'),
                    'quda_mixed_precision_mg': val(r, 'quda_mixed_precision_mg'),
                    'quda_tol': val(r, 'quda_tol'),
                    'quda_solve_tol': val(r, 'quda_solve_tol'),
                    'quda_max_iter': val(r, 'quda_max_iter'),
                    'quda_tuning_enabled': val(r, 'quda_tuning_enabled'),
                    'quda_tuning_env': val(r, 'quda_tuning_env'),
                    'quda_contract_tuning_enabled': val(r, 'quda_contract_tuning_enabled'),
                    'quda_contract_env_enabled': val(r, 'quda_contract_env_enabled'),
                    'quda_tunecache_sha256': val(tc, 'sha256'),
                    'quda_tunecache_lines': val(tc, 'lines'),
                    'quda_tune_log_loaded_sets': str(logev.get('loaded_sets', '')),
                    'quda_tune_log_saved_sets': str(logev.get('saved_sets', '')),
                    'quda_setup_s': val(r, 'setup_s'),
                    'quda_warmup_wall_s': val(r, 'quda_warmup_wall_s'),
                    'config_description': val(r, 'config_description'),
                    'job_id': val(r, 'job_id'), 'report_json': val(r, 'report'),
                    'notes': notes,
                })

    # 03 matrix summary (26 rows, 13 cells x 2 dtypes)
    sum_headers = [
        'lattice', 'cell', 'dtype', 'tol', 'solver_atol', 'max_iter',
        'qcu_best_arm', 'qcu_best_config', 'qcu_best_s', 'qcu_best_true_final_residual',
        'qcu_best_final_iterations', 'qcu_best_iterations_median', 'qcu_best_gate', 'qcu_best_job_id',
        'qcu_mg_best_config', 'qcu_mg_best_s', 'qcu_mg_best_true_final_residual',
        'qcu_mg_best_final_iterations', 'qcu_mg_best_iterations_median', 'qcu_mg_best_gate',
        'qcu_mg_best_tol', 'qcu_mg_best_solver_atol', 'qcu_mg_best_max_iter',
        'qcu_mg_best_outer', 'qcu_mg_best_smoother', 'qcu_mg_best_mu_pre', 'qcu_mg_best_mu_post',
        'qcu_mg_best_levels', 'qcu_mg_best_dof', 'qcu_mg_best_mg_grid', 'qcu_mg_best_nv_iters',
        'qcu_mg_best_coarse_max_iter', 'qcu_mg_best_coarse_tol_factor', 'qcu_mg_best_restart',
        'qcu_mg_best_build_batch_size', 'qcu_mg_best_coarse_c64', 'qcu_mg_best_fine64',
        'qcu_mg_best_tune_winner', 'qcu_mg_best_tune_best_config', 'qcu_mg_best_tune_candidates',
        'qcu_mg_best_preconditioner_gate_disabled', 'qcu_mg_best_preconditioner_gate_events',
        'quda_best_arm', 'quda_best_config', 'quda_best_s', 'quda_best_true_final_residual',
        'quda_best_final_iterations', 'quda_best_iterations_median', 'quda_best_gate', 'quda_best_job_id',
        'quda_mg_config', 'quda_mg_s', 'quda_mg_true_final_residual', 'quda_mg_final_iterations',
        'quda_mg_iterations_median', 'quda_mg_gate', 'quda_mg_job_id',
        'qcu_best_over_quda_best', 'qcu_mg_best_over_quda_mg',
        'qcu_mg_best_over_quda_best', 'qcu_best_over_quda_mg', 'job_ids', 'notes',
    ]
    sum_rows = []
    for lat, cells in lat_cells:
        for cell in cells:
            for dtype in ('c64', 'c128'):
                def rr(arm):
                    return rm.get((lat, cell, arm), {})
                if dtype == 'c64':
                    qarms = ['qcu_bicg_c64', 'qcu_mg_best_c64']
                else:
                    qarms = ['qcu_bicg_c128_full', 'qcu_bicg_c128_mixed', 'qcu_mg_best_c128']
                qcands = [rr(a) for a in qarms]
                qb = best_pass(qcands)
                qmg = rr('qcu_mg_best_' + dtype)
                if dtype == 'c64':
                    qdarms = ['quda_bicg_c64', 'quda_mg_n6_post8_c64']
                else:
                    qdarms = ['quda_bicg_c128_full', 'quda_bicg_c128_mixed', 'quda_mg_n6_post8_c128']
                qd = best_pass([rr(a) for a in qdarms])
                qdmg = rr('quda_mg_n6_post8_' + dtype)
                jobs = sorted({str(r.get('job_id')) for r in qcands + [qmg, qdmg] + ([qd] if qd else [])
                               if r and r.get('job_id')})
                notes = ''
                if not qb:
                    notes += 'no qcu strict-PASS arm; '
                if not qd:
                    notes += 'no quda strict-PASS arm; '
                if qb and qd and float(qb['solve_s']) > float(qd['solve_s']):
                    pass
                row = {
                    'lattice': lat, 'cell': cell, 'dtype': dtype,
                    'tol': qmg.get('tol') or (1e-6 if dtype == 'c64' else 1e-8),
                    'solver_atol': qmg.get('solver_atol'),
                    'max_iter': qmg.get('max_iter'),
                }
                def pfx(p, r):
                    if not r:
                        return {}
                    return {
                        p + '_s': r.get('solve_s'),
                        p + '_true_final_residual': r.get('true_final_residual'),
                        p + '_final_iterations': r.get('final_iterations'),
                        p + '_iterations_median': r.get('iterations_median'),
                        p + '_gate': r.get('strict_gate'),
                    }
                if qb:
                    row.update({'qcu_best_arm': qb.get('arm'),
                                'qcu_best_config': qb.get('config_description'),
                                'qcu_best_job_id': qb.get('job_id')})
                    row.update(pfx('qcu_best', qb))
                else:
                    row.update({'qcu_best_arm': '', 'qcu_best_config': '',
                                'qcu_best_s': None, 'qcu_best_true_final_residual': None,
                                'qcu_best_final_iterations': None,
                                'qcu_best_iterations_median': None,
                                'qcu_best_gate': 'FAIL', 'qcu_best_job_id': ''})
                row.update({
                    'qcu_mg_best_config': qmg.get('config_description'),
                    'qcu_mg_best_s': qmg.get('solve_s'),
                    'qcu_mg_best_true_final_residual': qmg.get('true_final_residual'),
                    'qcu_mg_best_final_iterations': qmg.get('final_iterations'),
                    'qcu_mg_best_iterations_median': qmg.get('iterations_median'),
                    'qcu_mg_best_gate': qmg.get('strict_gate'),
                    'qcu_mg_best_tol': qmg.get('tol'),
                    'qcu_mg_best_solver_atol': qmg.get('solver_atol'),
                    'qcu_mg_best_max_iter': qmg.get('max_iter'),
                    'qcu_mg_best_outer': qmg.get('outer'),
                    'qcu_mg_best_smoother': qmg.get('smoother'),
                    'qcu_mg_best_mu_pre': qmg.get('mu_pre'),
                    'qcu_mg_best_mu_post': qmg.get('mu_post'),
                    'qcu_mg_best_levels': qmg.get('levels'),
                    'qcu_mg_best_dof': str(qmg.get('dof')),
                    'qcu_mg_best_mg_grid': str(qmg.get('mg_grid')),
                    'qcu_mg_best_nv_iters': qmg.get('nv_iters'),
                    'qcu_mg_best_coarse_max_iter': qmg.get('coarse_max_iter'),
                    'qcu_mg_best_coarse_tol_factor': qmg.get('coarse_tol_factor'),
                    'qcu_mg_best_restart': qmg.get('restart'),
                    'qcu_mg_best_build_batch_size': qmg.get('build_batch_size'),
                    'qcu_mg_best_coarse_c64': qmg.get('coarse_c64'),
                    'qcu_mg_best_fine64': qmg.get('fine64'),
                    'qcu_mg_best_tune_winner': qmg.get('tune_best_label'),
                    'qcu_mg_best_tune_best_config': qmg.get('tune_best_config'),
                    'qcu_mg_best_tune_candidates': qmg.get('tune_candidates'),
                    'qcu_mg_best_preconditioner_gate_disabled': qmg.get('preconditioner_gate_disabled'),
                    'qcu_mg_best_preconditioner_gate_events': qmg.get('preconditioner_gate_events'),
                })
                if qd:
                    row.update({'quda_best_arm': qd.get('arm'),
                                'quda_best_config': qd.get('config_description'),
                                'quda_best_job_id': qd.get('job_id')})
                    row.update(pfx('quda_best', qd))
                else:
                    row.update({'quda_best_arm': '', 'quda_best_config': '',
                                'quda_best_s': None, 'quda_best_true_final_residual': None,
                                'quda_best_final_iterations': None,
                                'quda_best_iterations_median': None,
                                'quda_best_gate': 'FAIL', 'quda_best_job_id': ''})
                row.update({
                    'quda_mg_config': qdmg.get('config_description'),
                    'quda_mg_s': qdmg.get('solve_s'),
                    'quda_mg_true_final_residual': qdmg.get('true_final_residual'),
                    'quda_mg_final_iterations': qdmg.get('final_iterations'),
                    'quda_mg_iterations_median': qdmg.get('iterations_median'),
                    'quda_mg_gate': qdmg.get('strict_gate'),
                    'quda_mg_job_id': qdmg.get('job_id'),
                    'qcu_best_over_quda_best': ratio((qb or {}).get('solve_s'), (qd or {}).get('solve_s')),
                    'qcu_mg_best_over_quda_mg': ratio(qmg.get('solve_s'), qdmg.get('solve_s')),
                    'qcu_mg_best_over_quda_best': ratio(qmg.get('solve_s'), (qd or {}).get('solve_s')),
                    'qcu_best_over_quda_mg': ratio((qb or {}).get('solve_s'), qdmg.get('solve_s')),
                    'job_ids': ','.join(jobs), 'notes': notes.strip('; '),
                })
                sum_rows.append(row)

    # 04 tune candidates
    tune_headers = ['lattice', 'cell', 'dtype', 'arm', 'label', 'outer',
                    'mu_pre', 'mu_post', 'median_seconds', 'mad_seconds',
                    'seconds', 'is_best', 'report_json']
    tune_rows = []
    for t in tune:
        tune_rows.append({k: t.get(k) for k in (
            'lattice', 'cell', 'dtype', 'arm', 'label', 'outer',
            'mu_pre', 'mu_post', 'median_seconds', 'mad_seconds', 'is_best')} | {
            'seconds': str(t.get('seconds')), 'report_json': t.get('report')})

    # 05 QUDA tuning evidence
    qt_headers = ['lattice', 'cell', 'arm', 'dtype', 'status', 'strict_gate',
                  'solve_median_s', 'true_final_residual', 'final_iterations',
                  'iterations_median', 'tol', 'solver_atol', 'max_iter',
                  'tuning_enabled', 'tuning_environment', 'contract_tuning_enabled',
                  'contract_env_enabled', 'resource_path', 'tunecache_sha256',
                  'tunecache_bytes', 'tunecache_lines', 'log_cache_file_not_found',
                  'log_autotuning_disabled', 'log_loaded_sets', 'log_saved_sets',
                  'warmup_wall_s', 'gauge_setup_s', 'config_description',
                  'report_json', 'log_file']
    qt_rows = []
    for r in rows:
        if r.get('side') != 'quda':
            continue
        lat = r['lattice']; cell = r['cell']; arm = r['arm']
        stem = arm[len('quda_'):]
        rep = BASE / f'{lat}_{cell}' / f'quda_{stem}.json'
        logp = BASE / f'{lat}_{cell}' / f'quda_{stem}.log'
        tc = r.get('quda_tunecache') or {}
        le = r.get('quda_tune_log') or {}
        qt_rows.append({
            'lattice': lat, 'cell': cell, 'arm': arm, 'dtype': r.get('dtype'),
            'status': r.get('status'), 'strict_gate': r.get('strict_gate'),
            'solve_median_s': r.get('solve_s'),
            'true_final_residual': r.get('true_final_residual'),
            'final_iterations': r.get('final_iterations'),
            'iterations_median': r.get('iterations_median'),
            'tol': r.get('tol'), 'solver_atol': r.get('solver_atol'),
            'max_iter': r.get('max_iter'),
            'tuning_enabled': r.get('quda_tuning_enabled'),
            'tuning_environment': r.get('quda_tuning_env'),
            'contract_tuning_enabled': r.get('quda_contract_tuning_enabled'),
            'contract_env_enabled': r.get('quda_contract_env_enabled'),
            'resource_path': r.get('quda_tuning_resource_path'),
            'tunecache_sha256': tc.get('sha256'),
            'tunecache_bytes': tc.get('bytes'),
            'tunecache_lines': tc.get('lines'),
            'log_cache_file_not_found': le.get('cache_file_not_found'),
            'log_autotuning_disabled': le.get('autotuning_disabled'),
            'log_loaded_sets': str(le.get('loaded_sets')),
            'log_saved_sets': str(le.get('saved_sets')),
            'warmup_wall_s': r.get('quda_warmup_wall_s'),
            'gauge_setup_s': r.get('setup_s'),
            'config_description': r.get('config_description'),
            'report_json': str(rep), 'log_file': str(logp),
        })

    # 06 job ledger from manifests + sacct
    job_headers = ['job_id', 'job_name', 'partition', 'nodes', 'ntasks',
                   'cpus_per_task', 'alloc_cpus', 'state', 'exit_code',
                   'elapsed', 'repeat', 'cells', 'tunecache_sha256',
                   'manifest_or_output']
    jids = []
    jrows = []
    for mf in sorted(BASE.glob('manifest_*.json')):
        try:
            m = json.load(open(mf))
        except Exception:
            continue
        jid = str(m.get('job_id') or m.get('jobtag') or '')
        jids.append(jid)
        is_l48 = str(m.get('tag')) == 'L48'
        jrows.append({
            'job_id': jid, 'job_name': m.get('jobtag', ''),
            'partition': 'xahdtest',
            'nodes': 4 if is_l48 else 1,
            'ntasks': 8 if is_l48 else 4,
            'cpus_per_task': 4,
            'alloc_cpus': '', 'state': '', 'exit_code': '',
            'elapsed': '', 'repeat': m.get('repeat'),
            'cells': ','.join(m.get('cells', [])),
            'tunecache_sha256': (m.get('tunecache') or {}).get('sha256'),
            'manifest_or_output': mf.name,
        })
    if jids:
        try:
            txt = subprocess.check_output(
                ['sacct', '-j', ','.join(jids), '--format=JobID,State,ExitCode,Elapsed,NTasks,AllocCPUS,Partition,NNodes', '--parsable2', '-n'],
                text=True, stderr=subprocess.DEVNULL, timeout=30)
            sacct = {}
            for line in txt.splitlines():
                p = line.split('|')
                if len(p) >= 8 and p[0] in jids:
                    sacct[p[0]] = p
            for row in jrows:
                p = sacct.get(row['job_id'])
                if p:
                    row['state'] = p[1]; row['exit_code'] = p[2]
                    row['elapsed'] = p[3]; row['ntasks'] = p[4]
                    row['alloc_cpus'] = p[5]; row['partition'] = p[6] or row['partition']
                    row['nodes'] = p[7]
        except Exception as e:
            print('sacct unavailable:', e)

    # 07 notes
    notes_rows = [
        ('severity_previous', '前一轮对齐数据（commit 02f6a27b）存在四项新的严重错误：(1) --max-iter 1000 太小，许多行在 1000 上限或边界停住未收敛；(2) 汇总只给 qcu-mg "best" arm 名，未给出具体配置；(3) qcu_mg_smallE_* 是假 MG 配置，不应作为 MG 测量/展示；(4) 汇总缺独立真最终残差与真实最终迭代次数（并有 log 混用导致的迭代聚合污染）。本工作簿是 2026-12-17 PM 纠正后的重测主数据。'),
        ('protocol', 'max_iter=5000（全部 QCU/QUDA 臂）；solver stopping target c64 5e-7 / c128 5e-9；严格独立真残差验收门保持 c64 1e-6 / c128 1e-8（PASS 条件 status==PASS AND converged AND residual <= 1.05*gate_tol）。旧对齐数据及小 E 历史保留在 git/旧日志，不再作主结论。'),
        ('smallE_removed', 'qcu_mg_smallE_*（old E1/E2 fixed fake MG）已从新矩阵、汇总、配置表、文档和 runner 中完全移除；不再测量或展示为 MG。'),
        ('qcu_mg_config', 'qcu-mg 每个 cell 的具体配置现在逐行展开并写入 02/03 表：outer/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/coarse_max_iter/coarse_tol_factor/restart/build_batch_size/coarse_c64/fine64/tune winner/tune candidates/preconditioner gate 等；并附 config_description 字符串。'),
        ('true_final_values', '每行导出 true_final_residual（独立真残差：QCU 为 distributed NumPy Wilson-Clover 重算；QUDA 为最后 steady 样本 true_res_max）与 final_iterations（最终求解迭代数：QCU standalone 最后一个 steady 样本；QCU MG iterations_per_solve 最后一项；QUDA 最后 steady 样本 max-by-rank）；另记录 iterations_median、iterations_per_solve 与 iterations_source。'),
        ('quda_tuned', 'full QUDA = ~/quda-build/quda-install-full/lib/libquda.so sha256 0ef07a6031e43d877d12a3bc3fcb380cb549cf9a47d940d7b26b4e47b4f33dc1；QUDA_ENABLE_TUNING=1；--quda-tuning；warmup=1 在首轮完成/加载 autotune，steady 为 post-tune；65/65 臂保留 tunecache 指纹与日志证据。'),
        ('quda_boundary', 'full QUDA CMake 未开 GPU_MULTIGRID_DOUBLE；c128 MG 为 QUDA 标准 mixed precision（double outer + single MG kernels）；L48 c128 mg_best 只开 coarse-c64（16GB DCU 边界），L48 mg_best 使用 --build-batch-size 1（batch4/2 VMFault 证据保留）。'),
        ('other_configs', '保留的其他配置：qcu standalone c64 / c128 full / c128 mixed；qcu mg_best c64/c128（11 tune 候选全量）；QUDA tuned bicg c64 / c128 full / c128 mixed / MG c64 / MG c128。smallE 不再包含。'),
        ('l48_batch_retry', 'L48 raw_point 旧 batch4/2 在 multigrid_quda_tagged_fill 触发 VMFault；本重测使用 --build-batch-size 1，失败证据保留为旧日志历史。'),
        ('evidence', '完整协议/结果/资源台账：logs/v202612172050.txt（第三次纠正：in-run null-builder 别名 bug 与 v3 重测）；日志 logs/v202612170959.txt（v2 四项纠正历史）；原始 JSON/log/manifest/tunecache 在 ~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3/。'),
    ]

    return {
        '01_Aligned_Configs': (
            '对齐配置定义（cuda-qcu + full QUDA tuned；smallE 已剔除）',
            '每个 arm 的入口、精确参数、环境与角色；qcu-mg 的固定配置与 tune 候选说明。',
            cfg_headers, cfg_rows),
        '02_Aligned_Matrix_Rows': (
            '纠正后对齐逐臂原始结果（13 cell × 10 arms = 130 行）',
            'L24/L32 × raw/stout × point/wall/laplace + L48 raw_point；10 个有效 arm（qcu mg_best + standalone + QUDA tuned 五档）；含精确配置、true_final_residual、final_iterations、门与 tuning 证据。',
            row_headers, matrix_rows),
        '03_Aligned_Matrix_Summary': (
            '纠正后对齐矩阵汇总（26 行：13 cell × 2 dtype；含精确配置/真残差/真迭代）',
            '每个 cell/dtype 的 qcu best、qcu mg_best、QUDA best、QUDA mg：精确配置字符串、耗时、独立真最终残差、最终迭代次数、中位迭代与严格门。',
            sum_headers, sum_rows),
        '04_Aligned_MG_Tune': (
            'mg_best 逐格 tune 全候选（11 候选 × 13 cell × 2 dtype = 286 行）',
            'report["tuning"]["samples"] 全量记录；is_best=True 为实际 winner。',
            tune_headers, tune_rows),
        '05_Aligned_QUDA_Tuning': (
            'full QUDA tuned 证据（65 行：13 cell × 5 arms）',
            'tuning.enabled/env/契约/资源路径/tunecache 指纹/日志 Loaded/Saved/Cache not found，以及每臂 true_final_residual/final_iterations/config_description。',
            qt_headers, qt_rows),
        '06_Aligned_JobLedger': (
            '纠正后重测作业台账',
            '作业号/manifest/tunecache/sacct state/elapsed/资源；所有作业 ulimit -c 0。',
            job_headers, jrows),
        '07_Aligned_Notes': (
            '三次严重错误更正、协议与口径说明',
            'max_iter/solver target/gate、smallE 剔除、qcu-mg 配置展开、真残差/真迭代定义、QUDA 边界与证据路径。',
            ['item', 'value'], [{'item': k, 'value': v} for k, v in notes_rows]),
    }


def main():
    data = load()
    sheets = build_sheets(data)
    order = []
    for name, (title, desc, headers, rows) in sheets.items():
        # The title text is shown in README row; pass sheet name + desc.
        order.append((name, desc, headers, rows))
    readme = '''AC9R corrected aligned best-config / full tuned QUDA re-measurement
(2026-12-17 PM; supersedes the earlier 1000-iteration/smallE aligned workbook).

Four severe errors fixed here: (1) --max-iter 1000 was too low and left many
runs capped/non-converged -> every arm now uses --max-iter 5000; (2) qcu-mg was
shown only as "best" without concrete config -> each cell row/summary now
exposes outer/mu_pre/mu_post/dof(E)/mg_grid/nv_iters/coarse_max_iter/
coarse_tol_factor/restart/build_batch_size/coarse_c64/fine64/tune winner and a
config_description; (3) qcu_mg_smallE_* was a fake/meaningless MG config ->
removed completely from runner, matrix, summary, docs and workbook;
(4) summary omitted independent true final residual and final iteration ->
every row/summary now carries true_final_residual and final_iterations (plus
iterations_median/iterations_per_solve/iterations_source).

THIRD SEVERE ERROR CORRECTION (2026-12-17 evening): the v2 qcu_mg_best_*
in-run rows were invalidated by a silent alias bug -- the CUDA null-vector
builder only built A_ee^{-1} and A_oo and aliased clover_odd_inv =
clover_even_inv, while the default symmetric BiCGStab preconditioner (since
92b889cb) consumed it as A_oo^{-1}; the coarse basis became garbage,
FGMRES-GATE disabled the preconditioner (window factor ~0.90), mu8/10 needed
1600-1900 it / 8-9 s, and the tuner was forced to mu35 (L24 stout_laplace c128
4.28 s).  On the same library the explicit historical cache needed 51 it /
1.943 s (mu10).  Fixed by forcing SYMMETRIC=0/EVEN=0 for null-builder inner
solves in multigrid.cu plus an alias fail-closed guard in
lattice_clover_bistabcg.h; all qcu MG arms were re-measured in v3 with the
rebuilt library (sha256 3424ac3a...).  v2 qcu MG rows must not be cited;
pre-publish check: preconditioner_gate_events==0, gate_disabled==False and an
explicit-cache in-run spot check (~51-60 it / ~2 s).  Standalone QCU (v2,
lib d48247b2) and QUDA data are unaffected.

Protocol: solver target 5e-7 (c64) / 5e-9 (c128) while the strict independent
acceptance gate stays 1e-6 / 1e-8 (strict PASS requires status==PASS AND
converged AND residual <= 1.05*gate_tol).  cuda-qcu MG = mg_best E20
(--dof 12 20), mg-grid 4 4 4 4, nv-iters 3, FGMRES+MR, mu-pre 0/mu-post 20,
coarse-max-iter 8, coarse-tol-factor 1e9, restart 5, in-run, --tune-solver
(all 11 candidates recorded); c128 adds PYQCU_MG_COARSE_C64=1
PYQCU_MG_FINE64=1 (L48 c128 coarse-c64 only).  Full QUDA (quda-install-full
0ef07a60...) uses QUDA_ENABLE_TUNING=1 + --quda-tuning + --solve-tol 5e-7/5e-9
+ --tol 1e-6/1e-8 + --max-iter 5000; warmup>=1; steady post-tune; tunecache and
logs retained.  Evidence: logs/v202612172050.txt (third correction/v3), logs/v202612170959.txt
(v2 four-error correction) and logs/v202612170615.txt; raw results in
~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3/ (v2 standalone/QUDA copied;
qcu MG code=1 invalidated by the null-basis alias bug).  Old aligned workbook at commit 02f6a27b is
historical only and must not be cited as valid primary data.
'''
    readme_meta = {
        '页面标题': 'AC9R 纠正后对齐最佳配置 + 满血 tuned QUDA 重测数据工作簿 — 00_README / 读数口径',
        '生成说明': '由 refer/huzc/make_ac9r_aligned_workbook.py + workbook_xlsx.py 从 ac9r-aligned-results-v3 的 aligned_summary.json、原始 report JSON/日志、manifest 与 tunecache 指纹生成；所有实测数值保留原始精度；颜色与批注仅辅助阅读。',
        '工作簿': 'AC9R 纠正后对齐 best-config + 满血 tuned QUDA 重测数据工作簿（2026-12-17 PM；真实 Excel .xlsx，含列批注与读数口径）',
        '生成脚本': 'refer/huzc/make_ac9r_aligned_workbook.py + summarize_ac9r_aligned.py + workbook_xlsx.py（从 ~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3 生成）',
        '数据源': '~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3/{L24,L32,L48}/... report JSON/log、aligned_summary.json、manifest_*.json、quda tunecache.tsv 指纹',
        '任务书/结论': 'logs/v202612172050.txt（第三次：in-run null-builder 别名 bug + v3 重测）；logs/v202612170959.txt（v2 四项纠正历史）；docs/kunshan_pyquda_pyqucu_benchmark.md §6.10.1；docs/AGENTS.md',
        'Markdown 镜像': '无独立 Markdown 镜像；摘要见纠正日志 §4 与 docs/kunshan_pyquda_pyqucu_benchmark.md §6.10.1',
        '生成依赖': 'openpyxl（生成时加载 job tmp pydeps；原始结果 JSON/log 保留在 job tmp）',
        '空值语义': '空单元格 = 原始报告/汇总器未提供或不适用（如 standalone 无 setup 分项），不是 0。',
        '缺失/失败保留': 'FAIL、MISSING、VMFault/hit max_iter 记录均保留；严格门未通过行不进入最佳；L48 batch4/2 失败证据保留为历史并在 07_Aligned_Notes 说明。',
        '数据来源行': '数据来源：~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3/ 与纠正日志；列口径见 00_README。',
        '默认表注释': '由 aligned_summary.json 与原始 report JSON/log 生成；点击表头查看列注释。',
    }
    sheet_notes = {
        '01_Aligned_Configs': '10 个有效 arm（mg_best 为主；smallE 已剔除；含精确参数/target/gate）',
        '02_Aligned_Matrix_Rows': '13 cell × 10 arms = 130 行；含 config_description、true_final_residual、final_iterations、tuning 证据',
        '03_Aligned_Matrix_Summary': '26 行（13 cell × 2 dtype）；含精确配置、真残差、真迭代、门与比值',
        '04_Aligned_MG_Tune': '286 行（11 候选 × 13 cell × 2 dtype）；is_best=True 为 winner',
        '05_Aligned_QUDA_Tuning': '65 行（13 cell × 5 QUDA 臂）；tunecache 指纹/日志/真残差/真迭代',
        '06_Aligned_JobLedger': '由 manifest_*.json 与 sacct 生成（含纠正后新作业）',
        '07_Aligned_Notes': '三次严重错误声明（含 in-run null-builder 别名 bug 与 v3 重测）、纠正协议、smallE 剔除、qcu-mg 配置口径、gate_events 自检、真残差/真迭代定义与证据路径',
    }
    stats = workbook_xlsx.write_xlsx(
        OUT, order, readme,
        title='AC9R 纠正后对齐最佳配置 + 满血 tuned QUDA 重测工作簿',
        subject='Corrected AC9R aligned best-config (max_iter 5000, no fake smallE, exact config + true final residual/final iterations) and full tuned QUDA measurements',
        creator='PyQCU refer/huzc/make_ac9r_aligned_workbook.py',
        description='Corrected aligned AC9R 6-cell + L48 raw_point matrix: exact qcu-mg configs, true_final_residual, final_iterations, mg_best tune candidates, QUDA tuning evidence and job ledger',
        keywords='PyQCU;QUDA;AC9R;aligned;tuned;mg_best;max_iter_5000;true_residual;final_iterations;correction2',
        readme_meta=readme_meta, sheet_extra_notes=sheet_notes)
    print('wrote', OUT, stats)


if __name__ == '__main__':
    main()
