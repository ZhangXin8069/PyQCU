#!/usr/bin/env python3
"""Build aligned AC9R best-config / tuned-QUDA workbook from aligned results."""
from __future__ import annotations
import json, pathlib, subprocess, sys
from collections import defaultdict

REPO = pathlib.Path('/work/home/ac9rhm6bgh/PyQCU')
JOB = pathlib.Path('/work/home/ac9rhm6bgh/.claude/jobs/1ecae12b/tmp')
sys.path.insert(0, str(JOB / 'pydeps'))
sys.path.insert(0, str(REPO / 'refer/huzc'))
import workbook_xlsx  # noqa: E402

BASE = JOB / 'ac9r-aligned-results'
SUMMARY = BASE / 'aligned_summary.json'
OUT = REPO / 'docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx'
CELL_ORDER = [f'{lat}:{c}' for lat in ('L24','L32') for c in
              ('raw_point','raw_wall','raw_laplace','stout_point','stout_wall','stout_laplace')]

def load():
    return json.load(open(SUMMARY))

def cell_parts(cell):
    sm, src = cell.split('_', 1)
    return ('stout' if sm == 'stout' else 'raw', src)

def row_map(rows):
    return {(r['lattice'], r['cell'], r['arm']): r for r in rows}

def get_r(rm, lat, cell, arm):
    return rm.get((lat, cell, arm), {})

def val(r, key, default=''):
    v = r.get(key)
    return default if v is None else v

def best_pass(cands):
    ok = [r for r in cands if r and r.get('strict_gate') == 'PASS' and isinstance(r.get('solve_s'), (int, float))]
    if not ok: return None
    return min(ok, key=lambda r: float(r['solve_s']))

def build_sheets(data):
    rows = data['rows']; tune = data['tune_candidates']; manifests = data.get('manifests', {})
    rm = row_map(rows)

    # 02 matrix rows
    row_headers = [
        'lattice','cell','smearing','source','dtype','arm','side','family','config_role',
        'status','strict_gate','solve_median_s','iterations','iterations_reported','iterations_per_solve','iterations_parse_note','residual','tol',
        'residual_acceptance','setup_s','tuner_best','tuner_candidates_recorded',
        'outer','mu_pre','mu_post','dof','mg_grid','preconditioner_gate_disabled',
        'quda_tuning_enabled','quda_tuning_env','quda_contract_tuning_enabled',
        'quda_tunecache_sha256','quda_tunecache_lines','quda_tune_log_loaded_sets',
        'quda_tune_log_saved_sets','quda_setup_s','quda_warmup_wall_s','job_id',
        'report_json','notes']
    matrix_rows=[]
    L48_PRESENT = (BASE / 'L48_raw_point' / 'qcu_c64.json').is_file()
    LAT_CELLS = [('L24', ('raw_point','raw_wall','raw_laplace','stout_point','stout_wall','stout_laplace')),
                 ('L32', ('raw_point','raw_wall','raw_laplace','stout_point','stout_wall','stout_laplace'))]
    if L48_PRESENT:
        LAT_CELLS.append(('L48', ('raw_point',)))
    for lat, cells in LAT_CELLS:
        for cell in cells:
            sm, src = cell_parts(cell)
            for arm, stem, side, family, dtype, kind in [
                ('qcu_bicg_c64','qcu_c64','qcu','bicg','c64','standalone'),
                ('qcu_bicg_c128_full','qcu_c128_full','qcu','bicg','c128','standalone'),
                ('qcu_bicg_c128_mixed','qcu_c128_mixed','qcu','bicg','c128','standalone'),
                ('qcu_mg_best_c64','qcu_mg_best_c64','qcu','mg','c64','best_mg'),
                ('qcu_mg_best_c128','qcu_mg_best_c128','qcu','mg','c128','best_mg'),
                ('qcu_mg_smallE_c64','qcu_mg_smallE_c64','qcu','mg','c64','other_mg_smallE'),
                ('qcu_mg_smallE_c128','qcu_mg_smallE_c128','qcu','mg','c128','other_mg_smallE'),
                ('quda_bicg_c64','quda_bicg_c64','quda','bicg','c64','standalone_tuned'),
                ('quda_bicg_c128_full','quda_bicg_c128_full','quda','bicg','c128','standalone_full_tuned'),
                ('quda_bicg_c128_mixed','quda_bicg_c128_mixed','quda','bicg','c128','standalone_mixed_tuned'),
                ('quda_mg_n6_post8_c64','quda_mg_n6_post8_c64','quda','mg','c64','mg_tuned'),
                ('quda_mg_n6_post8_c128','quda_mg_n6_post8_c128','quda','mg','c128','mg_tuned'),
            ]:
                r = get_r(rm, lat, cell, arm)
                logev = r.get('quda_tune_log') or {}
                tc = r.get('quda_tunecache') or {}
                notes = ''
                if r.get('missing'): notes = 'MISSING report'
                elif r.get('error'): notes = 'error: '+r['error']
                if side=='quda':
                    if r.get('status') == 'PASS' and not r.get('quda_tuning_enabled'):
                        notes = (notes+'; ' if notes else '')+'ERROR: tuned protocol requires quda_tuning_enabled=true'
                    if r.get('quda_tuning_enabled'):
                        notes = (notes+'; ' if notes else '')+f"QUDA tune on; log loaded={logev.get('loaded_sets')} saved={logev.get('saved_sets')} cache_not_found={logev.get('cache_file_not_found')}"
                if arm == 'qcu_mg_smallE_c64' or arm == 'qcu_mg_smallE_c128':
                    notes = (notes+'; ' if notes else '')+'other config (old fixed small-E), NOT aligned mg_best'
                if lat == 'L48' and kind == 'best_mg':
                    notes = (notes+'; ' if notes else '')+'L48 mg_best used --build-batch-size 1 retry (job 75973772; batch4/2 VMFault preserved as .batch4_fail.*)'
                if arm.startswith('qcu_bicg_c128_mixed'):
                    notes = (notes+'; ' if notes else '')+'other standalone config; Kunshan standard c128 is qcu_bicg_c128_full'
                if arm == 'quda_bicg_c128_full':
                    notes = (notes+'; ' if notes else '')+'other QUDA config (uniform double); Kunshan standard c128 is mixed'
                warm = r.get('quda_warmup_wall_s', '')
                matrix_rows.append({
                    'lattice':lat,'cell':cell,'smearing':sm,'source':src,'dtype':dtype,'arm':arm,
                    'side':side,'family':family,'config_role':kind,'status':val(r,'status'),
                    'strict_gate':val(r,'strict_gate'),'solve_median_s':val(r,'solve_s'),
                    'iterations':val(r,'iterations'),'iterations_reported':val(r,'iterations_reported'),
                    'iterations_per_solve':str(val(r,'iterations_per_solve')),
                    'iterations_parse_note':val(r,'iterations_parse_note'),
                    'residual':val(r,'residual'),'tol':val(r,'tol'),
                    'residual_acceptance':val(r,'residual_acceptance'),'setup_s':val(r,'setup_s'),
                    'tuner_best':val(r,'tune_best_label'),
                    'tuner_candidates_recorded':val(r,'tune_candidates'),
                    'outer':val(r,'outer'),'mu_pre':val(r,'mu_pre'),'mu_post':val(r,'mu_post'),
                    'dof':str(val(r,'dof')) if r.get('dof') is not None else '',
                    'mg_grid':str(val(r,'mg_grid')) if r.get('mg_grid') is not None else '',
                    'preconditioner_gate_disabled':val(r,'preconditioner_gate_disabled'),
                    'quda_tuning_enabled':val(r,'quda_tuning_enabled'),
                    'quda_tuning_env':val(r,'quda_tuning_env'),
                    'quda_contract_tuning_enabled':val(r,'quda_contract_tuning_enabled'),
                    'quda_tunecache_sha256':val(tc,'sha256'),'quda_tunecache_lines':val(tc,'lines'),
                    'quda_tune_log_loaded_sets':str(logev.get('loaded_sets','')),
                    'quda_tune_log_saved_sets':str(logev.get('saved_sets','')),
                    'quda_setup_s':val(r,'setup_s'),'quda_warmup_wall_s':warm,
                    'job_id':val(r,'job_id'),'report_json':val(r,'report'),'notes':notes,
                })

    # 03 matrix summary
    sum_headers=['lattice','cell','dtype','tol','qcu_best_arm','qcu_best_s','qcu_best_it','qcu_best_gate',
                 'qcu_best_mg_arm','qcu_best_mg_s','qcu_best_mg_it','qcu_best_mg_gate','qcu_best_mg_tuner',
                 'qcu_mg_best_config_s','qcu_mg_best_config_it','qcu_mg_best_config_gate','qcu_mg_best_config_tuner',
                 'qcu_mg_smallE_s','qcu_mg_smallE_it','qcu_mg_smallE_gate',
                 'qcu_bicg_c64_s','qcu_bicg_c128_full_s','qcu_bicg_c128_mixed_s',
                 'quda_best_arm','quda_best_s','quda_best_it','quda_best_gate',
                 'quda_bicg_c64_s','quda_bicg_c128_full_s','quda_bicg_c128_mixed_s',
                 'quda_mg_c64_s','quda_mg_c128_s','qcu_best_over_quda_best','qcu_mg_best_over_quda_mg',
                 'job_ids','notes']
    sum_rows=[]
    for lat, cells in LAT_CELLS:
        for cell in cells:
            for dtype in ('c64','c128'):
                def rr(arm): return get_r(rm,lat,cell,arm)
                qarms=[('qcu_bicg_c64' if dtype=='c64' else 'qcu_bicg_c128_full'), 'qcu_mg_best_'+dtype, 'qcu_mg_smallE_'+dtype]
                if dtype=='c64': qarms += ['qcu_bicg_c128_full','qcu_bicg_c128_mixed'] # only same dtype? exclude for best
                qcands=[rr(a) for a in qarms if (dtype=='c64' and 'c128' not in a) or (dtype=='c128')]
                # strict candidate filter by dtype already in arms; ensure dtype matches
                qcands=[r for r in qcands if r and r.get('dtype')==dtype]
                qb=best_pass(qcands)
                mgbest=rr('qcu_mg_best_'+dtype); mgsmall=rr('qcu_mg_smallE_'+dtype)
                qmgcands=[r for r in (mgbest,mgsmall) if r.get('strict_gate')=='PASS' and isinstance(r.get('solve_s'),(int,float))]
                qmg=min(qmgcands,key=lambda r:r['solve_s']) if qmgcands else None
                qdarms=['quda_bicg_c64' if dtype=='c64' else 'quda_bicg_c128_mixed','quda_bicg_c128_full','quda_mg_n6_post8_'+dtype]
                qd=best_pass([rr(a) for a in qdarms if rr(a).get('dtype')==dtype])
                qdmg=rr('quda_mg_n6_post8_'+dtype)
                qb_s=qb.get('solve_s') if qb else None; qd_s=qd.get('solve_s') if qd else None
                qmg_s=mgbest.get('solve_s'); qdm_s=qdmg.get('solve_s')
                def ratio(a,b):
                    try: return round(float(a)/float(b),4)
                    except Exception: return ''
                jobs=sorted({str(r.get('job_id')) for r in (qcands+[mgbest,mgsmall,qdmg]+([qd] if qd else [])) if r and r.get('job_id')})
                note=''
                if qmg is not None and qmg is not mgbest: note='qcu fastest MG is small-E other config on this cell (not aligned best MG)'
                if mgbest.get('strict_gate')!='PASS': note=(note+'; ' if note else '')+'aligned mg_best strict_gate='+str(mgbest.get('strict_gate'))
                sum_rows.append({
                    'lattice':lat,'cell':cell,'dtype':dtype,'tol':val(mgbest,'tol'),
                    'qcu_best_arm': (qb or {}).get('arm',''),'qcu_best_s':qb_s,'qcu_best_it':(qb or {}).get('iterations'),'qcu_best_gate':(qb or {}).get('strict_gate',''),
                    'qcu_best_mg_arm':(qmg or {}).get('arm',''),'qcu_best_mg_s':qmg_s,'qcu_best_mg_it':(qmg or {}).get('iterations'),'qcu_best_mg_gate':(qmg or {}).get('strict_gate',''),'qcu_best_mg_tuner':(qmg or {}).get('tune_best_label',''),
                    'qcu_mg_best_config_s':qmg_s if False else mgbest.get('solve_s'),'qcu_mg_best_config_it':mgbest.get('iterations'),'qcu_mg_best_config_gate':mgbest.get('strict_gate'),'qcu_mg_best_config_tuner':mgbest.get('tune_best_label'),
                    'qcu_mg_smallE_s':mgsmall.get('solve_s'),'qcu_mg_smallE_it':mgsmall.get('iterations'),'qcu_mg_smallE_gate':mgsmall.get('strict_gate'),
                    'qcu_bicg_c64_s':rr('qcu_bicg_c64').get('solve_s'),'qcu_bicg_c128_full_s':rr('qcu_bicg_c128_full').get('solve_s'),'qcu_bicg_c128_mixed_s':rr('qcu_bicg_c128_mixed').get('solve_s'),
                    'quda_best_arm':(qd or {}).get('arm',''),'quda_best_s':qd_s,'quda_best_it':(qd or {}).get('iterations'),'quda_best_gate':(qd or {}).get('strict_gate',''),
                    'quda_bicg_c64_s':rr('quda_bicg_c64').get('solve_s'),'quda_bicg_c128_full_s':rr('quda_bicg_c128_full').get('solve_s'),'quda_bicg_c128_mixed_s':rr('quda_bicg_c128_mixed').get('solve_s'),
                    'quda_mg_c64_s':rr('quda_mg_n6_post8_c64').get('solve_s'),'quda_mg_c128_s':rr('quda_mg_n6_post8_c128').get('solve_s'),
                    'qcu_best_over_quda_best':ratio(qb_s,qd_s),'qcu_mg_best_over_quda_mg':ratio(qmg_s,qdm_s),
                    'job_ids':','.join(jobs),'notes':note,
                })

    # 04 tune candidates
    tune_headers=['lattice','cell','dtype','arm','label','outer','mu_pre','mu_post','median_seconds','mad_seconds','seconds','is_best','report_json']
    tune_rows=[]
    for t in tune:
        tune_rows.append({k:t.get(k) for k in ('lattice','cell','dtype','arm','label','outer','mu_pre','mu_post','median_seconds','mad_seconds','is_best')} | {'seconds':str(t.get('seconds')),'report_json':t.get('report')})

    # 05 QUDA tuning evidence
    qt_headers=['lattice','cell','arm','dtype','status','strict_gate','solve_median_s','iterations','residual','tol','tuning_enabled','tuning_environment','contract_tuning_enabled','contract_env_enabled','resource_path','tunecache_sha256','tunecache_bytes','tunecache_lines','log_cache_file_not_found','log_autotuning_disabled','log_loaded_sets','log_saved_sets','warmup_wall_s','gauge_setup_s','report_json','log_file']
    qt_rows=[]
    for r in rows:
        if r.get('side')!='quda': continue
        lat=r['lattice']; cell=r['cell']; arm=r['arm']; stem=arm[len('quda_'):]
        rep=BASE/f'{lat}_{cell}'/f'quda_{stem}.json'; logp=BASE/f'{lat}_{cell}'/f'quda_{stem}.log'
        d={}
        try: d=json.load(open(rep))
        except Exception: pass
        warm=''
        try:
            warm=max(s.get('max_wall_seconds',0) for s in d.get('phases',{}).get('warmups',{}).get('samples',[]))
        except Exception: warm=''
        tc=r.get('quda_tunecache') or {}; le=r.get('quda_tune_log') or {}
        qt_rows.append({'lattice':lat,'cell':cell,'arm':arm,'dtype':r.get('dtype'),'status':r.get('status'),'strict_gate':r.get('strict_gate'),
                        'solve_median_s':r.get('solve_s'),'iterations':r.get('iterations'),'residual':r.get('residual'),'tol':r.get('tol'),
                        'tuning_enabled':r.get('quda_tuning_enabled'),'tuning_environment':r.get('quda_tuning_env'),
                        'contract_tuning_enabled':r.get('quda_contract_tuning_enabled'),'contract_env_enabled':r.get('quda_contract_env_enabled'),
                        'resource_path':r.get('quda_tuning_resource_path'),'tunecache_sha256':tc.get('sha256'),'tunecache_bytes':tc.get('bytes'),'tunecache_lines':tc.get('lines'),
                        'log_cache_file_not_found':le.get('cache_file_not_found'),'log_autotuning_disabled':le.get('autotuning_disabled'),
                        'log_loaded_sets':str(le.get('loaded_sets')),'log_saved_sets':str(le.get('saved_sets')),
                        'warmup_wall_s':warm,'gauge_setup_s':r.get('setup_s'),'report_json':str(rep),'log_file':str(logp)})

    # 01 configs
    cfg_headers=['arm','side','family','dtype','role','entry','options','env','notes']
    cfg_rows=[]
    defs=[
      ('qcu_bicg_c64','qcu','bicg','c64','standalone','benchmark_qcu_lime_mpi.py','--dtype c64 --atol 1e-6 --max-iter 1000 --warmups 1 --repeats 3(L24)/2(L32)','','best standalone c64 candidate (aligned with Kunshan bicg_c64); output operation_seconds steady median'),
      ('qcu_bicg_c128_full','qcu','bicg','c128','standalone','benchmark_qcu_lime_mpi.py','--dtype c128 --atol 1e-8 --max-iter 1000 --warmups 1 --repeats 3/2','','uniform double standalone; Kunshan standard c128 qcu bicg'),
      ('qcu_bicg_c128_mixed','qcu','bicg','c128','standalone_other','benchmark_qcu_lime_mpi.py','--dtype c128 --atol 1e-8 --mixed-precision --max-iter 1000 --warmups 1 --repeats 3/2','PYQCU_CLOVER_BISTABCG_MIXED=1','other config (G40 true mixed standalone) recorded separately'),
      ('qcu_mg_best_c64','qcu','mg','c64','best_mg','solve_case.py --backend cuda','--levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-budget 600 --tune-repeat 1 --tune-force --build-batch-size 4','','aligned Kunshan mg_best E20/grid4444/nv3/in-run + per-cell tune; all 11 candidates in report["tuning"]["samples"]'),
      ('qcu_mg_best_c128','qcu','mg','c128','best_mg','solve_case.py --backend cuda','same mg_best command as c64 with --dtype c128 --atol 1e-8','PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1','aligned Kunshan mg_best c128 mixed (c64 coarse + fine64) + per-cell tune; all 11 candidates recorded'),
      ('qcu_mg_smallE_c64','qcu','mg','c64','other_mg_smallE','solve_case.py --backend cuda','--levels 2 --outer fgmres --smoother mr --mu-pre 2 --mu-post 12 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 1 --coarse-tol-factor 1e9 --restart 5 --dof 12 E (E2 L24, E1 L32)','','other config (old raw-point-tuned small-E fixed; NOT best config; retained for comparison)'),
      ('qcu_mg_smallE_c128','qcu','mg','c128','other_mg_smallE','solve_case.py --backend cuda','same small-E command with --dtype c128 --atol 1e-8 --dof 12 E (E1 L24/L32)','','other config (small-E fixed; NOT best config)'),
      ('quda_bicg_c64','quda','bicg','c64','standalone_tuned','benchmark_quda_lime_mpi.py','--dtype c64 --solver bicgstab --tol 1e-6 --warmups 1 --repeats 3(L24)/2(L32) --quda-tuning','QUDA_PATH=$HOME/quda-build/quda-install-full QUDA_ENABLE_TUNING=1 QUDA_RESOURCE_PATH=<job dir>','full QUDA tuned; warmup performs/loads autotune; steady post-tune; tunecache+logs retained'),
      ('quda_bicg_c128_full','quda','bicg','c128','standalone_full_tuned','benchmark_quda_lime_mpi.py','--dtype c128 --solver bicgstab --sloppy-precision double --tol 1e-8 --warmups 1 --repeats 3/2 --quda-tuning','QUDA_ENABLE_TUNING=1','other config uniform double tuned; recorded separately'),
      ('quda_bicg_c128_mixed','quda','bicg','c128','standalone_mixed_tuned','benchmark_quda_lime_mpi.py','--dtype c128 --solver bicgstab --sloppy-precision single --tol 1e-8 --warmups 1 --repeats 3/2 --quda-tuning','QUDA_ENABLE_TUNING=1','full QUDA tuned; Kunshan standard c128 QUDA bicg mixed'),
      ('quda_mg_n6_post8_c64','quda','mg','c64','mg_tuned','benchmark_quda_lime_mpi.py','--dtype c64 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 --tol 1e-6 --warmups 1 --repeats 3/2 --quda-tuning','QUDA_ENABLE_TUNING=1 QUDA_RESOURCE_PATH=<job dir>','full QUDA tuned; first MG load includes QUDA autotune (setup includes overhead; steady post-tune); c64'),
      ('quda_mg_n6_post8_c128','quda','mg','c128','mg_tuned','benchmark_quda_lime_mpi.py','--dtype c128 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8 --tol 1e-8 --warmups 1 --repeats 3/2 --quda-tuning','QUDA_ENABLE_TUNING=1','full QUDA tuned; c128 standard mixed precision MG (double outer + single MG); build lacks GPU_MULTIGRID_DOUBLE (documented boundary)'),
    ]
    for x in defs:
        cfg_rows.append(dict(zip(cfg_headers,x)))

    # 06 job ledger
    job_headers=['job_id','job_name','partition','nodes','ntasks','cpus_per_task','gres_dcu','alloc_cpus','state','elapsed','result_summary','manifest_or_output']
    # gather manifest jobs
    manifest_files=sorted(BASE.glob('manifest_*.json'))
    by_job={}
    for mf in manifest_files:
        try: m=json.load(open(mf))
        except Exception: continue
        jid=str(m.get('job_id') or m.get('jobtag',''))
        by_job[jid]={'manifest':mf.name,'data':m}
    known_names={'75968429':'quda-tune-smoke','75968487':'aligned-L24-raw-point','75968988':'aligned-L24-rest','75968989':'aligned-L32-raw','75968990':'aligned-L32-stout-pw','75968991':'aligned-L32-stout-lap','75972021':'aligned-L48-raw','75973772':'retry-L48-BestMG-b1'}
    job_resources={
        '75968429': (1,4,4,4,'16 (4 task x 4 CPU; 4 DCU)'),
        '75968487': (1,4,4,4,'16 (4 task x 4 CPU)'),
        '75968988': (1,4,4,4,'16 (4 task x 4 CPU)'),
        '75968989': (1,4,4,4,'16 (4 task x 4 CPU)'),
        '75968990': (1,4,4,4,'16 (4 task x 4 CPU)'),
        '75968991': (1,4,4,4,'16 (4 task x 4 CPU)'),
        '75972021': (4,8,4,'8 (2 DCU/node x 4 nodes; 4 nodes)','32 (8 task x 4 CPU; 4 nodes)'),
        '75973772': (4,8,4,'8 (2 DCU/node x 4 nodes; 4 nodes)','32 (8 task x 4 CPU; 4 nodes)'),
    }
    job_rows=[]
    for jid,name in known_names.items():
        info=by_job.get(jid,{})
        data=info.get('data',{})
        nodes,ntasks,cpus,gres,alloc=job_resources.get(jid,(1,4,4,4,'16 (4 task x 4 CPU)'))
        job_rows.append({'job_id':jid,'job_name':name,'partition':'xahdtest','nodes':nodes,'ntasks':ntasks,'cpus_per_task':cpus,'gres_dcu':gres,
                         'alloc_cpus':alloc,'state':'','elapsed':'','result_summary':('cells='+','.join(data.get('cells',[])) if data else ('QUDA tuning smoke PASS' if jid=='75968429' else '')),
                         'manifest_or_output':info.get('manifest','')})
    # fill sacct if available
    try:
        ids=','.join(known_names)
        txt=subprocess.check_output(['sacct','-j',ids,'--format=JobID,State,ExitCode,Elapsed,NTasks,AllocCPUS,Partition','--parsable2','-n'],text=True,stderr=subprocess.DEVNULL,timeout=30)
        sacct={}
        for line in txt.splitlines():
            parts=line.split('|')
            if len(parts)>=7 and parts[0] in known_names:
                sacct[parts[0]]=parts
        for row in job_rows:
            p=sacct.get(row['job_id'])
            if p:
                row['state']=p[1]; row['elapsed']=p[3]; row['alloc_cpus']=f"{p[5]} (AllocCPUS; {row['nodes']} node(s), {row['ntasks']} task x {row['cpus_per_task']} CPU)"
                if p[6]: row['partition']=p[6]
    except Exception as e:
        print('sacct unavailable:',e)

    notes_rows=[
        ('severity','2026-12-17 严重实测错误：旧 AC9R 6 格矩阵 MG 使用 small-E 固定配置（非 mg_best），QUDA 使用 QUDA_ENABLE_TUNING=0 tune-off（未做 QUDA tune）；此工作簿是对齐重测的数据，旧 MG/QUDA 行仅作其他配置/tune-off 历史保留。'),
        ('alignment','对齐 stab74-Kunshan：cuda-qcu MG = mg_best（E20 / --dof 12 20 / --mg-grid 4 4 4 4 / --nv-iters 3 / FGMRES+MR / --mu-pre 0 --mu-post 20 / --coarse-max-iter 8 --coarse-tol-factor 1e9 / --restart 5 / in-run / --tune-solver）；c128 加 PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1。'),
        ('quda_tuned','full QUDA = ~/quda-build/quda-install-full/lib/libquda.so sha256 0ef07a6031e43d877d12a3bc3fcb380cb549cf9a47d940d7b26b4e47b4f33dc1；QUDA_ENABLE_TUNING=1；benchmark --quda-tuning（pyquda.init enable_tuning=True）；warmup=1 完成/加载 autotune；steady 全部 post-tune；保留 tunecache.tsv 与日志。'),
        ('quda_boundary','该 full build CMake 未开 GPU_MULTIGRID_DOUBLE；QUDA c128 MG 为 QUDA 标准 mixed precision（double outer + single MG kernels）；c64/c128 standalone 与 c128 full 见配置表。tune cache 由每个作业首臂 autotune 生成，后续臂 Loaded cached；setup 列包含 autotune 开销，稳态 solve median 为 post-tune。'),
        ('other_configs','其他配置全部保留：qcu c64/c128 full/c128 mixed standalone；qcu small-E MG c64/c128（旧固定配置，非 best）；QUDA c64/128 full/128 mixed/mg c64/c128 五档；mg_best 的 11 个 tune 候选逐项在 04_Aligned_MG_Tune。'),
        ('gates','严格门：report status PASS AND converged AND independent true residual <= 1.05*tol（c64 tol 1e-6 → 1.05e-6；c128 tol 1e-8 → 1.05e-8）。runner status 与 strict_gate 分列。'),
        ('iteration_parse_fix','2026-12-17 发现并修复 worker 迭代数解析缺陷：--tune-solver 日志含 11 候选 FGMRES iters，旧解析总取 Total FGMRES iters 导致 outer=bicgstab 的 iterations 被写成候选累加值（如 L32 raw_wall c128 594、L32 raw_laplace c64 570，实际 24/21）。worker.py 已按实际 outer 选择 Total iterations/Mixed-precision BiCGStab 并只取最后 warmup+repeat 解；工作簿由原生日志重算 iterations，iterations_reported 保留旧报告值并在 iterations_parse_note 标注。'),
        ('timing','solve_median_s：qcu standalone operation_seconds median；qcu MG wall_seconds（steady median）；QUDA steady distributed_wall median_seconds（max rank per sample，median）；setup 列 qcu in_run_setup.total_seconds / QUDA gauge_load_setup median_seconds；warmup 不计入 steady。'),
        ('repeat','warmup=1；repeat L24=3、L32=2（对齐 Kunshan matrix 的 REPEAT 设置）；L48 raw_point repeat=2（8 ranks grid 2 1 1 4；csw 1.160920225783；c128 mg_best coarse-c64 only 因 16GB DCU fine64 OOM 边界，与 Kunshan L48 成功运行一致）；所有输入同一 LIME/源，mass −0.277、t-boundary −1；stout 1×0.125 预 smearing 文件两侧同读。'),
        ('l48_batch_retry','L48 raw_point mg_best：作业 75972021 以 --build-batch-size 4(c64)/2(c128) 在 kernel multigrid_quda_tagged_fill 触发 DCU VMFault/Fail；重试作业 75973772 改 --build-batch-size 1（c128 仍 coarse-c64 only，fine64 unset）→ c64 PASS 20 it/0.75635 s/残差 1.873e-7、c128 PASS 5 it/2.45250 s/残差 6.023e-10；aligned 结果采用 batch1，原 batch4 fail JSON/log 以 .batch4_fail.* 保留。'),
        ('jobs','作业与资源：75968429 QUDA tuning smoke（00:00:39）；75968487 对齐单 cell L24 raw_point（00:05:41）；75968988/75968989/75968990/75968991 全矩阵（1 node, 4 task x 4 CPU, 4 DCU/1 node, Elapsed 00:33:59/00:23:46/00:33:31/00:19:35）；75972021 aligned-L48-raw（4 nodes x 8 task x 4 CPU/2 DCU per node =8 DCU, 00:23:34；其 mg_best batch4/2 VMFault 保留）；75973772 retry-L48-BestMG-b1（同 4 nodes/8 task/8 DCU, 00:06:21, --build-batch-size 1 PASS）。所有作业 ulimit -c 0，提交前/后队列空，同时 ≤4（账户 8 DCU 上限）。'),
        ('evidence','事件/协议/命令与结果台账：logs/v202612170615.txt；原错误日志：logs/v202612170320.txt（尾部更正块）；原始 JSON/log：~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results/；runner：refer/huzc/run_ac9r_aligned.sh。'),
    ]
    return {
        '01_Aligned_Configs':('对齐配置定义（cuda-qcu best + other configs + full QUDA tuned）','每个 arm 的入口、参数、环境与角色；mg_best 为主，small-E 与其他配置明确标注。',cfg_headers,cfg_rows),
        '02_Aligned_Matrix_Rows':('对齐 6 格矩阵逐臂原始结果（12 cell × 12 arms = 144 行）','L24/L32 × raw/stout × point/wall/laplace；qcu mg_best + small-E + standalone + QUDA tuned 五档；含 tuning/严格门/证据。',row_headers,matrix_rows),
        '03_Aligned_Matrix_Summary':('对齐矩阵汇总（24 行：L2 格点×6 cell×2 dtype）','qcu best arm / best MG(mg_best vs small-E) / quda best arm / ratio；完整分项列保留。',sum_headers,sum_rows),
        '04_Aligned_MG_Tune':('mg_best 逐格 tune 全候选（11 候选 × 12 cell × 2 dtype）','report["tuning"]["samples"] 全量记录；best 标记为实际 winner。',tune_headers,tune_rows),
        '05_Aligned_QUDA_Tuning':('full QUDA tuned 证据（每 cell/arm）','tuning.enabled/env、parameter_contract、tunecache 指纹、日志 Loaded/Saved/Cache not found、warmup/setup。',qt_headers,qt_rows),
        '06_Aligned_JobLedger':('对齐重测作业资源台账','作业号/资源/Elapsed/覆盖 cells/输出；ulimit -c 0、并发与队列记录。',job_headers,job_rows),
        '07_Aligned_Notes':('更正、对齐协议与口径说明','严重错误声明、QUDA 边界、严格门、计时、其他配置、证据路径。',['item','value'], [{'item':k,'value':v} for k,v in notes_rows]),
    }

def main():
    data=load(); sheets=build_sheets(data)
    # convert dict to ordered tuple expected by write_xlsx
    order=[]
    for name,(title,desc,headers,rows) in sheets.items():
        order.append((name,desc,headers,rows))
    readme = '''AC9R aligned best-config / full tuned QUDA re-measurement (2026-12-17).

This workbook is the corrected aligned campaign after the severe 2026-12-17
measurement error: old AC9R 6-cell MG rows used small-E fixed config (not
mg_best/E20/tune) and old QUDA rows were tune-off (QUDA_ENABLE_TUNING=0,
enable_tuning=False), not full tuned QUDA.  Old rows are retained only as
"other configs (small-E fixed, QUDA tune-off)" and must NOT be used for
best-config / tuned-QUDA conclusions.

Protocol matches stab74-Kunshan for cuda-qcu: mg_best E20 (--dof 12 20),
grid 4 4 4 4, nv-iters 3, FGMRES+MR, mu-pre 0 / mu-post 20, coarse-max-iter 8,
coarse-tol-factor 1e9, restart 5, in-run, --tune-solver (all 11 candidates
recorded); c128 adds PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1.  Other cuda-qcu
configs (standalone c64/c128 full/c128 mixed, small-E MG) are recorded too.

QUDA is the full build (libquda.so sha256 0ef07a60...) run with
QUDA_ENABLE_TUNING=1 and --quda-tuning (pyquda.init enable_tuning=True,
warmups>=1, first warmup completes/loads QUDA autotuning, steady samples are
post-tuning), preserving tunecache.tsv and logs as evidence.  The full build
has no GPU_MULTIGRID_DOUBLE; c128 MG is QUDA standard mixed precision.

Strict gate: report status PASS AND converged AND independent true residual
<= 1.05*tol (c64 tol 1e-6, c128 tol 1e-8).  Cross-environment wall-clock values
are diagnostic only; iteration counts and independent residuals are the
machine-independent checks.  Evidence: logs/v202612170615.txt; raw JSON/logs:
~/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results/.
'''
    stats=workbook_xlsx.write_xlsx(OUT, order, readme,
        title='AC9R 对齐最佳配置 + 满血 tuned QUDA 重测工作簿',
        subject='AC9R aligned best-config (mg_best + tune) and full tuned QUDA measurements',
        creator='PyQCU refer/huzc/make_ac9r_aligned_workbook.py',
        description='Corrected aligned AC9R 6-cell matrix, mg_best tune candidates, other configs, QUDA tuning evidence and job ledger',
        keywords='PyQCU;QUDA;AC9R;aligned;tuned;mg_best;correction')
    print('wrote',OUT,stats)

if __name__=='__main__': main()
