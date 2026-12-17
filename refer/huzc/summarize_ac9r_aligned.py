#!/usr/bin/env python3
"""Parse and summarize AC9R corrected aligned best-config / tuned-QUDA results.

Corrected protocol (2026-12-17 PM; see logs/v2026121706xx.txt):
  * max-iter 5000 for every QCU/QUDA arm (old 1000 was too low);
  * solver target 5e-7 (c64) / 5e-9 (c128), while the strict acceptance gate
    stays 1e-6 / 1e-8 (so independent true residual must pass 1.05x gate);
  * qcu_mg_smallE_* removed from ARMS and workbook (fake/meaningless MG);
  * every row carries its exact config fields plus true_final_residual and
    final_iterations (plus median/steady lists), not just an arm name.
Third correction (2026-12-17 evening): v2 qcu_mg_best_* rows were measured
with a broken in-run null basis (clover_odd_inv alias consumed as A_oo^{-1}
by the symmetric BiCGStab preconditioner; FGMRES-GATE disabled the
preconditioner and tuner picked mu35).  BASE is v3, which reuses v2
standalone/QUDA files and replaces all qcu MG files.  Rows must have
preconditioner_gate_events==0 / gate_disabled==False; in-run vs explicit
cache is the mandatory sanity check before publishing MG data.
"""
import datetime
import hashlib
import json
import pathlib
import re
import statistics
import sys

BASE = pathlib.Path(
    '/work/home/ac9rhm6bgh/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3')
_CELL6 = ('raw_point', 'raw_wall', 'raw_laplace',
          'stout_point', 'stout_wall', 'stout_laplace')
CELLS = [(lat, cell) for lat in ('L24', 'L32') for cell in _CELL6]
if (BASE / 'L48_raw_point' / 'qcu_c64.json').is_file():
    CELLS.append(('L48', 'raw_point'))
ARMS = [
    ('qcu_bicg_c64', 'qcu_c64', 'qcu', 'bicg', 'c64', 'standalone_best'),
    ('qcu_bicg_c128_full', 'qcu_c128_full', 'qcu', 'bicg', 'c128', 'standalone_full'),
    ('qcu_bicg_c128_mixed', 'qcu_c128_mixed', 'qcu', 'bicg', 'c128', 'standalone_mixed'),
    ('qcu_mg_best_c64', 'qcu_mg_best_c64', 'qcu', 'mg', 'c64', 'mg_best'),
    ('qcu_mg_best_c128', 'qcu_mg_best_c128', 'qcu', 'mg', 'c128', 'mg_best'),
    ('quda_bicg_c64', 'quda_bicg_c64', 'quda', 'bicg', 'c64', 'standalone_tuned'),
    ('quda_bicg_c128_full', 'quda_bicg_c128_full', 'quda', 'bicg', 'c128', 'standalone_full_tuned'),
    ('quda_bicg_c128_mixed', 'quda_bicg_c128_mixed', 'quda', 'bicg', 'c128', 'standalone_mixed_tuned'),
    ('quda_mg_n6_post8_c64', 'quda_mg_n6_post8_c64', 'quda', 'mg', 'c64', 'mg_tuned'),
    ('quda_mg_n6_post8_c128', 'quda_mg_n6_post8_c128', 'quda', 'mg', 'c128', 'mg_tuned'),
]
GATE_TOL = {'c64': 1e-6, 'c128': 1e-8}
SOLVER_ATOL = {'c64': 5e-7, 'c128': 5e-9}


def parse_tunecache(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    data = p.read_bytes()
    return {'path': str(p), 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
            'lines': data.count(b'\n')}


def parse_tune_evidence(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    text = p.read_text(encoding='utf-8', errors='replace')
    return {
        'bytes': int(re.search(r'bytes=(\d+)', text).group(1)) if re.search(r'bytes=(\d+)', text) else None,
        'lines': int(re.search(r'lines=(\d+)', text).group(1)) if re.search(r'lines=(\d+)', text) else None,
        'sha256': (re.search(r'sha256=([0-9a-f]+)', text).group(1) if re.search(r'sha256=([0-9a-f]+)', text) else None),
    }


def parse_quda_log(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return {}
    text = p.read_text(encoding='utf-8', errors='replace')
    load = re.findall(r'Loaded (\d+) sets of cached parameters', text)
    save = re.findall(r'Saving (\d+) sets of cached parameters', text)
    return {
        'cache_file_not_found': 'Cache file not found' in text,
        'autotuning_disabled': 'Autotuning disabled' in text,
        'loaded_sets': [int(x) for x in load],
        'saved_sets': [int(x) for x in save],
        'tuning_log_lines': [l for l in text.splitlines()
                             if ('Cache file not found' in l
                                 or 'Loaded ' in l and 'sets of cached' in l
                                 or 'Saving ' in l and 'sets of cached' in l)][:8],
    }


def _cmd_opt(cmd, flag, default=None):
    if not isinstance(cmd, (list, tuple)):
        return default
    for i, item in enumerate(cmd):
        if item == flag and i + 1 < len(cmd):
            return cmd[i + 1]
    return default


def _cmd_multi(cmd, flag, n, default=None):
    if not isinstance(cmd, (list, tuple)):
        return default
    for i, item in enumerate(cmd):
        if item == flag and i + n < len(cmd):
            return list(cmd[i + 1:i + 1 + n])
    return default


def _cmd_int(cmd, flag, default=None):
    value = _cmd_opt(cmd, flag, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _cmd_float(cmd, flag, default=None):
    value = _cmd_opt(cmd, flag, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def strict_gate(status, converged, residual, tol):
    ok = str(status).upper() == 'PASS'
    if converged is not None:
        ok = ok and bool(converged)
    if residual is not None and tol is not None:
        ok = ok and float(residual) <= 1.05 * float(tol)
    else:
        ok = False
    return 'PASS' if ok else 'FAIL'


def _fmt_float(value):
    if value is None:
        return ''
    try:
        return f'{float(value):g}'
    except (TypeError, ValueError):
        return str(value)


def _qcu_mg_config(d, cmd):
    tun = d.get('tuning') or {}
    key = (tun.get('key') or {}).get('aux', '')
    cm = re.search(r'coarse_c64=(\d+);fine64=(\d+)', str(key))
    coarse_c64 = int(cm.group(1)) if cm else None
    fine64 = int(cm.group(2)) if cm else None
    dof = d.get('dof') or _cmd_multi(cmd, '--dof', 2, []) or []
    mg_grid = d.get('mg_grid') or _cmd_multi(cmd, '--mg-grid', 4, []) or []
    cfg = {
        'outer': d.get('outer'),
        'smoother': d.get('smoother'),
        'mu_pre': d.get('mu_pre'),
        'mu_post': d.get('mu_post'),
        'levels': d.get('levels'),
        'dof': list(dof),
        'mg_grid': list(mg_grid),
        'nv_iters': _cmd_int(cmd, '--nv-iters', 3),
        'coarse_max_iter': _cmd_int(cmd, '--coarse-max-iter', 8),
        'coarse_tol_factor': _cmd_float(cmd, '--coarse-tol-factor', 1e9),
        'restart': d.get('restart'),
        'build_batch_size': _cmd_int(cmd, '--build-batch-size', 4),
        'coarse_c64': coarse_c64,
        'fine64': fine64,
        'solver_atol': d.get('atol'),
        'max_iter': _cmd_int(cmd, '--max-iter', d.get('max_iter')),
        'tune_best_label': tun.get('best_label'),
        'tune_best_config': tun.get('best_config'),
        'tune_candidates': len(tun.get('samples') or []),
        'tune_budget': _cmd_float(cmd, '--tune-budget', 600.0),
        'tune_repeat': _cmd_int(cmd, '--tune-repeat', 1),
        'preconditioner_gate_disabled': d.get('preconditioner_gate_disabled'),
        'preconditioner_gate_events': d.get('preconditioner_gate_events'),
    }
    dof_s = ','.join(str(x) for x in cfg['dof']) if isinstance(cfg['dof'], list) else str(cfg['dof'])
    grid_s = 'x'.join(str(x) for x in cfg['mg_grid']) if isinstance(cfg['mg_grid'], list) else str(cfg['mg_grid'])
    desc = (f"outer={cfg['outer']}; smoother={cfg['smoother']}; mu=({cfg['mu_pre']},{cfg['mu_post']}); "
            f"levels={cfg['levels']}; dof={dof_s}; mg_grid={grid_s}; nv_iters={cfg['nv_iters']}; "
            f"coarse_max_iter={cfg['coarse_max_iter']}; coarse_tol_factor={_fmt_float(cfg['coarse_tol_factor'])}; "
            f"restart={cfg['restart']}; build_batch_size={cfg['build_batch_size']}; "
            f"coarse_c64={cfg['coarse_c64']}; fine64={cfg['fine64']}; "
            f"tune={cfg['tune_best_label']}; candidates={cfg['tune_candidates']}; "
            f"solver_atol={_fmt_float(cfg['solver_atol'])}; max_iter={cfg['max_iter']}")
    cfg['config_description'] = desc
    return cfg


def _quda_config(d, cfg, contract):
    mg = contract.get('mg_controls') or {}
    npre = mg.get('nu_pre_resolved') or []
    npost = mg.get('nu_post_resolved') or []
    nvec_res = contract.get('nvec_resolved') or []
    cfgx = {
        'quda_solver': contract.get('solver') or cfg.get('solver'),
        'quda_levels': contract.get('levels'),
        'quda_nvec_requested': contract.get('nvec_requested'),
        'quda_nvec_resolved': list(nvec_res) if isinstance(nvec_res, list) else nvec_res,
        'quda_mg_block': contract.get('mg_block'),
        'quda_nu_pre': (npre[0] if npre else mg.get('nu_pre_requested')),
        'quda_nu_post': (npost[0] if npost else mg.get('nu_post_requested')),
        'quda_inverter': contract.get('inverter_type'),
        'quda_precision': contract.get('cuda_precision'),
        'quda_sloppy_precision': contract.get('cuda_sloppy_precision'),
        'quda_mixed_precision_mg': contract.get('mixed_precision_mg'),
        'quda_tuning': bool((d.get('tuning') or {}).get('enabled')),
        'quda_tol': cfg.get('tol'),
        'quda_solve_tol': cfg.get('solve_tol', cfg.get('solver_tol', contract.get('tol'))),
        'quda_max_iter': cfg.get('max_iter', contract.get('maxiter')),
    }
    desc = (f"quda solver={cfgx['quda_solver']}; levels={cfgx['quda_levels']}; "
            f"nvec={cfgx['quda_nvec_resolved'] or '-'}; mg_block={cfgx['quda_mg_block']}; "
            f"nu_pre={cfgx['quda_nu_pre'] if cfgx['quda_nu_pre'] is not None else '-'}; "
            f"nu_post={cfgx['quda_nu_post'] if cfgx['quda_nu_post'] is not None else '-'}; "
            f"dtype={cfg.get('dtype')}; inverter={cfgx['quda_inverter']}; "
            f"precision={cfgx['quda_precision']}; sloppy={cfgx['quda_sloppy_precision']}; "
            f"mixed_precision_mg={cfgx['quda_mixed_precision_mg']}; "
            f"tol={_fmt_float(cfgx['quda_tol'])}; solve_tol={_fmt_float(cfgx['quda_solve_tol'])}; "
            f"max_iter={cfgx['quda_max_iter']}; tuning={cfgx['quda_tuning']}")
    cfgx['config_description'] = desc
    return cfgx


def parse_row(lat, cell, arm, stem, side, family, dtype, kind, job_id):
    path = BASE / f'{lat}_{cell}' / f'{stem}.json'
    gate_tol = GATE_TOL[dtype]
    if not path.is_file():
        return {'lattice': lat, 'cell': cell, 'arm': arm, 'side': side,
                'family': family, 'dtype': dtype, 'config_kind': kind,
                'job_id': job_id, 'missing': True, 'status': 'MISSING',
                'tol': gate_tol}
    try:
        d = json.load(open(path))
    except Exception as e:
        return {'lattice': lat, 'cell': cell, 'arm': arm, 'side': side,
                'family': family, 'dtype': dtype, 'config_kind': kind,
                'job_id': job_id, 'error': str(e), 'status': 'BADJSON',
                'tol': gate_tol}
    row = {'lattice': lat, 'cell': cell, 'arm': arm, 'side': side,
           'family': family, 'dtype': dtype, 'config_kind': kind,
           'job_id': job_id, 'report': str(path), 'status': d.get('status'),
           'tol': gate_tol}
    if side == 'qcu' and family == 'bicg':
        r = (d.get('ranks') or [{}])[0]
        tim = (r.get('timings') or {}).get('clover_schur_bistabcg_solve') or {}
        st = tim.get('steady') or tim.get('warmup') or {}
        ws = tim.get('warmup') or {}
        res = (r.get('independent_true_residual') or {})
        steady_samples = st.get('samples') or []
        warm_samples = ws.get('samples') or []
        per_solve = [int(s['iterations']) for s in list(warm_samples) + list(steady_samples)
                     if s.get('iterations') is not None]
        final_it = per_solve[-1] if per_solve else None
        median_it = (st.get('iterations') or {}).get('median')
        physics = d.get('physics') or {}
        cmd = d.get('command') or []
        solver_atol = physics.get('atol')
        max_iter = physics.get('max_iter')
        cfgdesc = (f"standalone Clover BiCGStab dtype={dtype}; solver_atol={_fmt_float(solver_atol)}; "
                   f"max_iter={max_iter}; mixed={('--mixed-precision' in cmd)}; "
                   f"warmups={len(warm_samples)}; repeats={len(steady_samples)}")
        row.update({
            'solve_s': (st.get('operation_seconds') or {}).get('median'),
            'true_final_residual': res.get('value'),
            'residual': res.get('value'),
            'final_iterations': final_it,
            'iterations': median_it,
            'iterations_median': median_it,
            'iterations_per_solve': per_solve,
            'iterations_source': 'steady.samples[*].iterations / warmup+steady',
            'solver_atol': solver_atol, 'max_iter': max_iter,
            'residual_acceptance': res.get('acceptance'),
            'converged': r.get('status') == 'PASS',
            'setup_s': None,
            'config_description': cfgdesc,
            'qcu_lib': ((d.get('execution') or {}).get('libqcu', {}) or {}).get('sha256')
                       if isinstance((d.get('execution') or {}).get('libqcu'), dict) else None,
        })
        row['strict_gate'] = strict_gate(row['status'], row.get('converged'),
                                         row['residual'], gate_tol)
    elif side == 'qcu' and family == 'mg':
        tun = d.get('tuning') or {}
        cfg = _qcu_mg_config(d, (d.get('launcher') or {}).get('command') or [])
        raw_per = d.get('iterations_per_solve') or []
        per_solve = [int(x) for x in raw_per if x is not None]
        timed_n = int(d.get('timed_samples') or 1)
        timed = per_solve[-timed_n:] if per_solve else []
        median_it = int(round(statistics.median(timed))) if timed else d.get('iterations')
        row.update({
            'solve_s': d.get('wall_seconds'),
            'true_final_residual': d.get('final_true_residual'),
            'residual': d.get('final_true_residual'),
            'final_iterations': (d.get('final_iterations')
                                 if d.get('final_iterations') is not None
                                 else (per_solve[-1] if per_solve else None)),
            'iterations': median_it,
            'iterations_median': median_it,
            'iterations_per_solve': per_solve,
            'iterations_reported': d.get('iterations'),
            'iterations_source': 'report iterations_per_solve; final=last sample',
            'iterations_parse_note': (
                'warmup+steady primary solve list; old worker/full-log mixture '
                'resolved by unique QCU_LOG_DIR and 2026-12-17 parser fix'
                if d.get('iterations') != median_it else ''),
            'solver_atol': cfg.get('solver_atol'),
            'max_iter': cfg.get('max_iter'),
            'residual_acceptance': d.get('residual_acceptance'),
            'converged': d.get('converged'),
            'setup_s': (d.get('in_run_setup') or {}).get('total_seconds'),
            'in_run_null_vector_seconds': (d.get('in_run_setup') or {}).get('null_vector_seconds'),
            'in_run_null_vector_total_seconds': (d.get('in_run_setup') or {}).get('null_vector_total_seconds'),
            'qcu_lib': None,
        })
        row.update({k: cfg.get(k) for k in (
            'outer', 'smoother', 'mu_pre', 'mu_post', 'levels', 'dof',
            'mg_grid', 'nv_iters', 'coarse_max_iter', 'coarse_tol_factor',
            'restart', 'build_batch_size', 'coarse_c64', 'fine64',
            'tune_best_label', 'tune_best_config', 'tune_candidates',
            'tune_budget', 'tune_repeat', 'preconditioner_gate_disabled',
            'preconditioner_gate_events',
            'config_description')})
        row['strict_gate'] = strict_gate(row['status'], row.get('converged'),
                                         row['residual'], gate_tol)
    else:  # quda
        cfg = d.get('config') or {}
        contract = ((d.get('mpi', {}).get('ranks') or [{}])[0].get(
            'parameter_contract') or {})
        ph = d.get('phases') or {}
        st = ph.get('steady') or {}
        samples = st.get('samples') or []
        res_vals = [s.get('true_res_max') for s in samples
                    if s.get('true_res_max') is not None]
        it_vals = [max(s.get('iterations_by_rank') or [0]) for s in samples
                   if s.get('iterations_by_rank')]
        last_res = samples[-1].get('true_res_max') if samples else None
        last_it = (max(samples[-1].get('iterations_by_rank') or [0])
                   if samples and samples[-1].get('iterations_by_rank') else None)
        median_it = int(round(statistics.median(it_vals))) if it_vals else None
        r0 = (d.get('mpi', {}).get('ranks') or [{}])[0]
        pc = r0.get('parameter_contract') or {}
        tun = d.get('tuning') or {}
        tc = parse_tune_evidence(BASE / f'{lat}_{cell}' / f'quda_tunecache_{arm[len("quda_"):]}.txt')
        logev = parse_quda_log(BASE / f'{lat}_{cell}' / f'quda_{arm[len("quda_"):]}.log')
        cfgx = _quda_config(d, cfg, contract)
        row.update({
            'solve_s': (st.get('distributed_wall') or {}).get('median_seconds'),
            'true_final_residual': last_res,
            'residual': last_res,
            'final_iterations': last_it,
            'iterations': median_it,
            'iterations_median': median_it,
            'iterations_per_solve': it_vals,
            'iterations_source': 'steady samples last sample (by_rank max)',
            'solver_atol': cfg.get('solve_tol', cfg.get('solver_tol', cfg.get('tol'))),
            'max_iter': cfg.get('max_iter', contract.get('maxiter')),
            'residual_acceptance': cfg.get('tol'),
            'converged': d.get('status') == 'PASS',
            'setup_s': (ph.get('gauge_load_setup') or {}).get('median_seconds'),
            'quda_tuning_enabled': tun.get('enabled'),
            'quda_tuning_env': tun.get('environment'),
            'quda_contract_tuning_enabled': pc.get('tuning_enabled'),
            'quda_contract_env_enabled': pc.get('environment_tuning_enabled'),
            'quda_tuning_resource_path': tun.get('resource_path'),
            'quda_warmup_wall_s': (max([s.get('max_wall_seconds', 0.0)
                                        for s in (ph.get('warmups') or {}).get('samples', [])] or [None])
                                   if (ph.get('warmups') or {}).get('samples') else None),
            'quda_tunecache': tc,
            'quda_tune_log': logev,
            'quda_lib': (d.get('libquda') or {}).get('sha256'),
            'quda_precision': cfg.get('dtype'),
            'quda_sloppy_mode': cfg.get('cuda_sloppy_precision'),
            'quda_mixed_precision_mg': pc.get('mixed_precision_mg'),
        })
        row.update(cfgx)
        row['strict_gate'] = strict_gate(row['status'], row.get('converged'),
                                         row['residual'], gate_tol)
    return row


def collect():
    manifests = []
    cell_job = {}
    cell_job_rev = {}
    for m in sorted(BASE.glob('manifest_*.json')):
        try:
            d = json.load(open(m))
        except Exception:
            continue
        manifests.append((m.name, d))
        rev = str((d.get('protocol') or {}).get('aligned_revision', ''))
        is_current = rev.startswith('2026-12-17-correction-3')
        for item in d.get('cells', []):
            sm, src = item.split(':')
            cell = f'{sm}_{"laplace" if src == "laplace" else src}'
            key = (d.get('tag'), cell)
            # v2 manifests are retained only for standalone/QUDA provenance;
            # its qcu MG files copied into v3 are invalid.  For the cell->job
            # ledger prefer the correction-3 MG re-run job.
            if key not in cell_job or (is_current and not cell_job_rev.get(key)):
                cell_job[key] = str(d.get('job_id'))
                cell_job_rev[key] = is_current
    rows = []
    for lat, cell in CELLS:
        job = cell_job.get((lat, cell), '')
        for arm, stem, side, family, dtype, kind in ARMS:
            rows.append(parse_row(lat, cell, arm, stem, side, family,
                                  dtype, kind, job))
    tune = []
    for lat, cell in CELLS:
        for arm, stem, dtype in [('qcu_mg_best_c64', 'qcu_mg_best_c64', 'c64'),
                                 ('qcu_mg_best_c128', 'qcu_mg_best_c128', 'c128')]:
            p = BASE / f'{lat}_{cell}' / f'{stem}.json'
            if not p.is_file():
                continue
            d = json.load(open(p))
            tun = d.get('tuning') or {}
            for s in tun.get('samples') or []:
                cfg = s.get('config') or {}
                secs = s.get('seconds') or []
                tune.append({'lattice': lat, 'cell': cell, 'dtype': dtype,
                             'arm': arm, 'label': s.get('label'),
                             'outer': cfg.get('outer'),
                             'mu_pre': cfg.get('mu_pre'),
                             'mu_post': cfg.get('mu_post'),
                             'median_seconds': s.get('median_seconds'),
                             'mad_seconds': s.get('mad_seconds'),
                             'seconds': secs,
                             'is_best': s.get('label') == tun.get('best_label'),
                             'report': str(p)})
    return rows, tune, manifests, cell_job


def main():
    rows, tune, manifests, cell_job = collect()
    payload = {
        'generated': datetime.datetime.now().isoformat(timespec='seconds'),
        'protocol': {
            'aligned_revision': '2026-12-17-correction-3-null-builder-fix',
            'max_iter': 5000,
            'gate_tol': GATE_TOL,
            'solver_atol': SOLVER_ATOL,
            'smallE_excluded': True,
            'null_builder_fix': ('forced unconditional odd-Schur inner solver + alias guard; '
                                 'v2 qcu MG rows invalidated; v3 MG re-run with lib 3424ac3a'),
            'notes': ('third correction: in-run MG null-basis alias bug fixed; '
                      'publish gate preconditioner_gate_events==0 and explicit-cache A/B; '
                      'max-iter 1000 too low; qcu_mg_smallE fake MG removed; '
                      'qcu-mg exact config and true_final_residual/final_iterations exposed'),
        },
        'rows': rows,
        'tune_candidates': tune,
        'manifests': dict(manifests),
        'cell_job': {f'{k[0]}:{k[1]}': v for k, v in cell_job.items()},
    }
    out = BASE / 'aligned_summary.json'
    out.write_text(json.dumps(payload, indent=1, default=str) + '\n')
    print('wrote', out, 'rows', len(rows), 'tune', len(tune))
    for lat in ('L24', 'L32', 'L48'):
        if not any(r['lattice'] == lat for r in rows):
            continue
        print(f'== {lat} ==')
        for _, cell in [x for x in CELLS if x[0] == lat]:
            rr = {r['arm']: r for r in rows if r['lattice'] == lat and r['cell'] == cell}
            def fmt(a):
                r = rr.get(a)
                if not r or r.get('missing'):
                    return 'MISSING'
                s = r.get('solve_s')
                return (f"{r.get('status')}/{r.get('strict_gate')} {s:.4f}s "
                        f"final_it={r.get('final_iterations')} res={r.get('true_final_residual')}"
                        if isinstance(s, (int, float)) else f"{r.get('status')}/{r.get('strict_gate')}")
            print(cell, '| qcuC64', fmt('qcu_bicg_c64'),
                  '| qcuFull', fmt('qcu_bicg_c128_full'),
                  '| qcuMix', fmt('qcu_bicg_c128_mixed'),
                  '| bestMG64', fmt('qcu_mg_best_c64'),
                  '| bestMG128', fmt('qcu_mg_best_c128'),
                  '| QUDA64', fmt('quda_bicg_c64'),
                  '| QUDAFull', fmt('quda_bicg_c128_full'),
                  '| QUDAMix', fmt('quda_bicg_c128_mixed'),
                  '| QDMG64', fmt('quda_mg_n6_post8_c64'),
                  '| QDMG128', fmt('quda_mg_n6_post8_c128'))


if __name__ == '__main__':
    main()
