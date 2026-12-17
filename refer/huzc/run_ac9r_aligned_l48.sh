#!/bin/bash
# AC9R aligned L48 raw_point (8 ranks, grid [2,1,1,4], 4 nodes x (2 task x 4 CPU / 2 DCU))
# THIRD SEVERE MEASUREMENT ERROR (2026-12-17 evening): v2 qcu_mg_best_* rows
# used a broken in-run null basis (clover_odd_inv alias consumed as A_oo^{-1}
# by symmetric BiCGStab; FGMRES-GATE disabled the preconditioner; tuner picked
# mu35 instead of mu8/mu10).  This runner writes v3; see the full warning in
# run_ac9r_aligned.sh and logs/v202612172050.txt.
# Corrected 2026-12-17 PM protocol same as run_ac9r_aligned.sh:
#   --max-iter 5000 (old 1000 was too low), solver targets 5e-7/5e-9 while
#   acceptance gates stay 1e-6/1e-8; qcu_mg_smallE fake MG removed; exact
#   config/true final residual/final iterations recorded in reports/workbook.
# cuda-qcu mg_best E20 + --tune-solver (c128 coarse-c64 only, fine64 unset as
# documented Kunshan L48 16GB-DCU boundary); QUDA full tuned --quda-tuning.
# 2026-12-17 L48 measured: --build-batch-size 4(c64)/2(c128) triggered DCU VMFault in
# multigrid_quda_tagged_fill (job 75972021); --build-batch-size 1 PASS both
# (retry job 75973772: c64 20 it/0.75635 s, c128 5 it/2.45250 s). Keep batch 1.
set -uo pipefail
ulimit -c 0
unset LD_LIBRARY_PATH
source "$HOME/env.sh" >/dev/null 2>&1
quda_activate_pyquda >/dev/null 2>&1 || true
source /work/home/ac9rhm6bgh/PyQCU/env.sh >/dev/null 2>&1

REPO=/work/home/ac9rhm6bgh/PyQCU
PY="${PYQUDA_VENV:-$HOME/quda-build/venv-torch}/bin/python"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"
BASE=/work/home/ac9rhm6bgh/.claude/jobs/1ecae12b/tmp/ac9r-aligned-results-v3
JOBTAG="${JOBTAG:-${SLURM_JOB_ID:-manual}}"
REPEAT="${REPEAT:-2}"
MAX_ITER="${MAX_ITER:-5000}"
OUT="$BASE/L48_raw_point"; mkdir -p "$OUT"
QRES="$BASE/quda-resource-L48-${JOBTAG}"; mkdir -p "$QRES"
export UCX_MODULES=-cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYQCU_MPI_DEVICE_AWARE=0
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
cd "$REPO"
TAG=L48; LAT="48 48 48 96"; GRID="2 1 1 4"; RANKS=8
CSW="1.160920225783"
GAUGE="/work/home/ac9rhm6bgh/data/beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime"
GSHA="e3b27a2ee9ee3b78b6512549ca84340f8f65c60122d84356ce5693a0324b6acb"
NPY="/work/home/ac9rhm6bgh/.claude/jobs/beffeee9/tmp/ac9r-compare/sources/source_point_48x48x48x96_c128.npy"
H5="/work/home/ac9rhm6bgh/.claude/jobs/beffeee9/tmp/ac9r-compare/L48_r8_mg/source_point_48x48x48x96_c128.h5"
for p in "$GAUGE" "$NPY" "$H5"; do [ -f "$p" ] || { echo missing "$p"; exit 2; }; done
QUDA_PATH="$HOME/quda-build/quda-install-full"; QUDA_LIB="$QUDA_PATH/lib/libquda.so"; QTUNE="$QRES/tunecache.tsv"
STAMP=$(date +%Y%m%d%H%M%S)
echo "=== host=$(hostname) job=${SLURM_JOB_ID:-manual} TAG=L48 cell=raw_point repeat=$REPEAT start=$(date -Is) ==="
echo "libquda=$(sha256sum "$QUDA_LIB"|cut -d' ' -f1) libqcu=$(sha256sum "$REPO/cpp/cuda/qcu/libqcu.so"|cut -d' ' -f1) QRES=$QRES"
echo "gauge_sha=$(sha256sum "$GAUGE"|cut -d' ' -f1) npy_sha=$(sha256sum "$NPY"|cut -d' ' -f1) h5_sha=$(sha256sum "$H5"|cut -d' ' -f1)"

probe() {
  python3 - "$1" "$2" <<'PY'
import json,sys
p,kind=sys.argv[1],sys.argv[2]
try: d=json.load(open(p))
except Exception as e: print('NO_REPORT',type(e).__name__,e); raise SystemExit
if kind=='qcu_bicg':
    r=d.get('ranks',[{}])[0]; s=r.get('timings',{}).get('clover_schur_bistabcg_solve',{}).get('steady',{})
    print(d.get('status'),'it',(s.get('iterations') or {}).get('median'),'solve',(s.get('operation_seconds') or {}).get('median'),'res',(r.get('independent_true_residual') or {}).get('value'))
elif kind=='qcu_mg':
    print(d.get('status'),'it',d.get('iterations'),'solve',d.get('wall_seconds'),'setup',(d.get('in_run_setup') or {}).get('total_seconds'),'res',d.get('final_true_residual'),'outer',d.get('outer'),'mu',d.get('mu_pre'),d.get('mu_post'))
else:
    ph=d.get('phases',{}); st=ph.get('steady',{}); r=d.get('mpi',{}).get('ranks',[{}])[0]
    print(d.get('status'),'it',(st.get('samples') or [{}])[0].get('iterations_by_rank'),'solve',(st.get('distributed_wall') or {}).get('median_seconds'),'setup',(ph.get('gauge_load_setup') or {}).get('median_seconds'),'tuning',(d.get('tuning') or {}).get('enabled'),'env',(d.get('tuning') or {}).get('environment'),'contract',(r.get('parameter_contract') or {}).get('tuning_enabled'))
PY
}
run_qcu_bicg() {
  local name="$1"; shift
  local out="$OUT/qcu_${name}.json" log="$OUT/qcu_${name}.log"; rm -f "$out"
  local qlog="$OUT/qcu_log_${name}"; mkdir -p "$qlog"
  QCU_LOG_DIR="$qlog" timeout 1500 "$WRAP" -np $RANKS "$PY" -B pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py \
    --gauge "$GAUGE" --lat $LAT --grid $GRID --source "$NPY" \
    --mass -0.277 --csw "$CSW" --t-boundary -1 "$@" \
    --max-iter "$MAX_ITER" --warmups 1 --repeats "$REPEAT" --report "$out" > "$log" 2>&1
  echo "rc=$? qcu_bicg L48 raw_point $name $(probe "$out" qcu_bicg)"
}
run_qcu_mg() {
  local name="$1" dtype="$2" atol="$3"; shift 3
  local out="$OUT/qcu_mg_${name}.json" log="$OUT/qcu_mg_${name}.log"; rm -f "$out"
  local qlog="$OUT/qcu_log_${name}"; mkdir -p "$qlog"
  local solve_atol
  case "$dtype" in
    c64) solve_atol=5e-7;;
    c128) solve_atol=5e-9;;
    *) echo "bad dtype $dtype" >&2; return 1;;
  esac
  QCU_LOG_DIR="$qlog" timeout 1800 "$PY" -B pyqcu/testing/simple/mpi/solve_case.py --backend cuda \
    --gauge "$GAUGE" --gauge-direct --gauge-sha256 "$GSHA" --source "$H5" --source-direct \
    --lat $LAT --grid $GRID --ranks $RANKS --mass -0.277 --csw "$CSW" --t-boundary -1 \
    --dtype "$dtype" --atol "$solve_atol" --acceptance-atol "$atol" --max-iter "$MAX_ITER" \
    "$@" --warmup 1 --repeat "$REPEAT" --omp-threads 4 --bind-to none --map-by slot --libqcu default --build-device cuda \
    --skip-solution-output --mpirun "$WRAP" --work-dir "$OUT/work_${name}" \
    --output "$OUT/qcu_mg_${name}.sol.h5" --report "$out" > "$log" 2>&1
  echo "rc=$? qcu_mg L48 raw_point $name $(probe "$out" qcu_mg)"
  grep -E "PYQCU::TUNE::SOLVER|best=" "$log" | tail -2 | sed 's/^/  TUNE /'
}
quda_env=(env QUDA_PATH="$QUDA_PATH" QUDA_RESOURCE_PATH="$QRES" QUDA_ENABLE_TUNING=1 PYQCU_QUDA_ARRAY_BACKEND=torch
  LD_LIBRARY_PATH="$QUDA_PATH/lib:$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
  PYTHONPATH="$HOME/quda-build/pyquda-full-site:$REPO:${PYTHONPATH:-}")
run_quda() {
  local name="$1" dtype="$2" tol="$3"; shift 3
  local out="$OUT/quda_${name}.json" log="$OUT/quda_${name}.log"; rm -f "$out"
  local solve_tol
  case "$dtype" in
    c64) solve_tol=5e-7;;
    c128) solve_tol=5e-9;;
    *) echo "bad dtype $dtype" >&2; return 1;;
  esac
  "${quda_env[@]}" timeout 1800 "$WRAP" -np $RANKS "$PY" -B pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$GAUGE" --lat $LAT --grid $GRID --source "$NPY" \
    --mass -0.277 --csw "$CSW" --t-boundary -1 --dtype "$dtype" --tol "$tol" --solve-tol "$solve_tol" --max-iter "$MAX_ITER" "$@" \
    --warmups 1 --repeats "$REPEAT" --quda-tuning --report "$out" > "$log" 2>&1
  local rc=$?
  if [ -f "$QTUNE" ]; then echo "name=$name lines=$(wc -l < "$QTUNE") bytes=$(stat -c%s "$QTUNE") sha256=$(sha256sum "$QTUNE"|cut -d' ' -f1)" > "$OUT/quda_tunecache_${name}.txt"; fi
  echo "rc=$rc quda L48 raw_point $name $(probe "$out" quda)"
  grep -E "Cache file not found|Loaded [0-9]+ sets|Saving [0-9]+ sets of cached parameters|Autotuning disabled" "$log" | tail -3 | sed 's/^/  QTUNE /'
}
run_qcu_bicg c64 --dtype c64 --atol 5e-7 --acceptance-atol 1e-6
run_qcu_bicg c128_full --dtype c128 --atol 5e-9 --acceptance-atol 1e-8
run_qcu_bicg c128_mixed --dtype c128 --atol 5e-9 --acceptance-atol 1e-8 --mixed-precision
run_qcu_mg best_c64 c64 1e-6 --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-cache "$OUT/tune_best_c64.json" --tune-budget 600 --tune-repeat 1 --tune-force --build-batch-size 1
export PYQCU_MG_COARSE_C64=1; unset PYQCU_MG_FINE64
run_qcu_mg best_c128 c128 1e-8 --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 --tune-solver --tune-cache "$OUT/tune_best_c128.json" --tune-budget 600 --tune-repeat 1 --tune-force --build-batch-size 1
unset PYQCU_MG_COARSE_C64 PYQCU_MG_FINE64
run_quda bicg_c64 c64 1e-6 --solver bicgstab
run_quda bicg_c128_full c128 1e-8 --solver bicgstab --sloppy-precision double
run_quda bicg_c128_mixed c128 1e-8 --solver bicgstab --sloppy-precision single
run_quda mg_n6_post8_c64 c64 1e-6 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8
run_quda mg_n6_post8_c128 c128 1e-8 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8
python3 - "$BASE" "$JOBTAG" "$QRES" "$REPEAT" "$STAMP" <<'PY'
import json,os,sys,pathlib,hashlib
base,jobtag,qres,repeat,stamp=sys.argv[1:]
qt=pathlib.Path(qres)/'tunecache.tsv'
out={'tag':'L48','jobtag':jobtag,'job_id':os.environ.get('SLURM_JOB_ID'),'host':os.uname().nodename,
     'cells':['raw:point'],'repeat':int(repeat),'stamp':stamp,'quda_resource_path':qres,
     'protocol': {'max_iter': int(os.environ.get('MAX_ITER', '5000')),
                  'gate_tol': {'c64': 1e-6, 'c128': 1e-8},
                  'solver_atol': {'c64': 5e-7, 'c128': 5e-9},
                  'smallE_excluded': True,
                  'null_builder_fix': 'forced unconditional odd-Schur inner solver + alias guard',
                  'aligned_revision': '2026-12-17-correction-3-null-builder-fix'},
     'quda_enable_tuning':'1','quda_tuning_flag':True,
     'tunecache':({'path':str(qt),'bytes':qt.stat().st_size,'sha256':hashlib.sha256(qt.read_bytes()).hexdigest(),'lines':qt.read_bytes().count(b'\n')} if qt.is_file() else None)}
p=pathlib.Path(base)/f'manifest_L48_{jobtag}.json'; p.write_text(json.dumps(out,indent=2)+'\n'); print('MANIFEST',p)
PY
echo "=== done $(date -Is) ==="
