#!/bin/bash
# AC9R aligned 6-cell matrix runner (corrected 2026-12-17 PM, updated for the
# 2026-12-17 evening third correction).
# THIRD SEVERE MEASUREMENT ERROR (2026-12-17 evening): the v2 qcu_mg_best_*
# rows were measured with a broken in-run MG null basis: the CUDA builder
# aliased clover_odd_inv=clover_even_inv while the new BiCGStab symmetric
# preconditioner consumed it as A_oo^{-1}, so the coarse space was garbage.
# Example L24 stout_laplace c128: explicit historical cache -> 51 it / 1.943 s
# (gate_events=0); in-run -> 1934 it / 9.337 s with FGMRES-GATE disabling the
# preconditioner (window factor 0.928) and the tuner forced to mu_post=35.
# C++ now forces the unconditional odd-Schur inner solver for null vectors and
# fails closed on the alias; MG rows must be re-measured in v3 and must check
# preconditioner_gate_events==0 / gate_disabled==False.  Never publish MG
# results when small-mu candidates are gate-disabled or in-run disagrees with
# the explicit cache.
# Severe errors fixed in this protocol (must stay in docs/logs/skills/comments):
#   - old --max-iter 1000 was too low: many rows stopped at the cap;
#     now --max-iter 5000 for every QCU and QUDA arm.
#   - old summary hid concrete qcu-mg config behind "best" and omitted true
#     final residual / final iteration; now concrete config args are recorded
#     and reports are parsed for true final residual / final iterations.
#   - old qcu_mg_smallE_* was a fake/meaningless MG configuration and is
#     removed from this runner and all new data.
# - cuda-qcu MG = mg_best (E20 --dof 12 20 / mg-grid 4 4 4 4 / nv-iters 3 /
#   FGMRES+MR / mu-pre 0 mu-post 20 / coarse-max-iter 8 / coarse-tol-factor 1e9 /
#   restart 5 / in-run hierarchy / --tune-solver, all 11 candidates recorded);
#   c128 adds PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1.
# - solver stopping target is 0.5x the acceptance gate so the independent true
#   residual lands inside the strict gate: c64 atol 5e-7 vs gate 1e-6;
#   c128 atol 5e-9 vs gate 1e-8 (QCU: --atol vs --acceptance-atol;
#   QUDA: --solve-tol vs --tol).  Full config/true residual/final iterations
#   are written to reports and the summary/workbook.
# - other configs recorded: cuda-qcu standalone c64 / c128 full / c128 mixed;
#   full QUDA tuned bicg c64 / c128 full / c128 mixed / MG c64 / MG c128.
# - full QUDA (quda-install-full) with QUDA_ENABLE_TUNING=1 + --quda-tuning;
#   first warmup completes/loads tuning, steady samples are post-tuning;
#   tunecache.tsv kept and fingerprinted per job.
# Usage: TAG=L24 JOBTAG=... CELLS="raw:point raw:wall ..." bash run_aligned.sh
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
IN=/work/home/ac9rhm6bgh/.claude/jobs/1ecae12b/tmp/ac9r-matrix/inputs
TAG="${TAG:?TAG=L24|L32}"
CELLS="${CELLS:?CELLS=...}"
REPEAT="${REPEAT:-$([ "$TAG" = L24 ] && echo 3 || echo 2)}"
JOBTAG="${JOBTAG:-${SLURM_JOB_ID:-manual}}"
MAX_ITER="${MAX_ITER:-5000}"
QRES="$BASE/quda-resource-${TAG}-${JOBTAG}"
mkdir -p "$QRES"

export UCX_MODULES=-cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYQCU_MPI_DEVICE_AWARE=0
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
cd "$REPO"
STAMP=$(date +%Y%m%d%H%M%S)

if [ "$TAG" = L24 ]; then
  LAT="24 24 24 64"; L=24
  RAW_LIME="/work/home/ac9rhm6bgh/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
  RAW_SHA="a49773fa3742d310f4ea162a932cf559253aeab708bac08a8dd1f6847df4294b"
  STOUT_LIME="$IN/gauge_L24x64_stout1_rho0.125.lime"
  STOUT_SHA="bcabe5ef3e8809d9bfb1050a56a97012c007cdee86d30fc552212956a50cddba"
  POINT_NPY="/work/home/ac9rhm6bgh/.claude/jobs/beffeee9/tmp/quda-full/source_point_24x24x24x64_c128.npy"
  POINT_H5="/work/home/ac9rhm6bgh/.claude/jobs/beffeee9/tmp/ac9r-compare/L24_r4_mg/source_point_24x24x24x64_c128.h5"
else
  LAT="32 32 32 64"; L=32
  RAW_LIME="/work/home/ac9rhm6bgh/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime"
  RAW_SHA="daa59a53542eade112ee5d5ebce7e1166cdcd57525502a29cef1d7deb04fd4c6"
  STOUT_LIME="$IN/gauge_L32x64_stout1_rho0.125.lime"
  STOUT_SHA="7a85eae16cde1e22ba54c97bbd77b91685655b8186e180b3d2a3528f2d372e7a"
  POINT_NPY="/work/home/ac9rhm6bgh/.claude/jobs/beffeee9/tmp/ac9r-compare/sources/source_point_32x32x32x64_c128.npy"
  POINT_H5="/work/home/ac9rhm6bgh/.claude/jobs/beffeee9/tmp/ac9r-compare/L32_r4_mg/source_point_32x32x32x64_c128.h5"
fi
WALL_NPY="$IN/source_wall_t0_${TAG}.npy"; WALL_H5="$IN/source_wall_t0_${TAG}.h5"
EIG_NPY="$IN/source_eig_${TAG}_t0_c128.npy"
EIG_H5="$REPO/data/l${L}-prod/source_eig_${TAG}_t0_c128.h5"
for p in "$RAW_LIME" "$STOUT_LIME" "$WALL_NPY" "$WALL_H5" "$EIG_NPY" "$EIG_H5" "$POINT_NPY" "$POINT_H5"; do
  [ -f "$p" ] || { echo "missing input $p" >&2; exit 2; }
done

QUDA_PATH="$HOME/quda-build/quda-install-full"
QUDA_LIB="$QUDA_PATH/lib/libquda.so"
QTUNE_CSV="$QRES/tunecache.tsv"
echo "=== host=$(hostname) job=${SLURM_JOB_ID:-manual} TAG=$TAG JOBTAG=$JOBTAG cells=[$CELLS] repeat=$REPEAT start=$(date -Is) ==="
echo "libquda=$(sha256sum "$QUDA_LIB" | cut -d' ' -f1) libqcu=$(sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" | cut -d' ' -f1) QUDA_RESOURCE_PATH=$QRES"
echo "python=$PY $($PY -V 2>&1)"

latest_json_probe() {
  python3 - "$1" "$2" <<'PY'
import json,sys
p=sys.argv[1]; side=sys.argv[2]
try:
    d=json.load(open(p))
except Exception as e:
    print('NO_REPORT',type(e).__name__,e); raise SystemExit
if side=='qcu_bicg':
    r=d.get('ranks',[{}])[0]; sm=r.get('timings',{}).get('clover_schur_bistabcg_solve',{}).get('steady',{})
    print(d.get('status'), 'it', (sm.get('iterations') or {}).get('median'), 'solve', (sm.get('operation_seconds') or {}).get('median'), 'res', (r.get('independent_true_residual') or {}).get('value'))
elif side=='qcu_mg':
    print(d.get('status'),'it',d.get('iterations'),'solve',d.get('wall_seconds'),'setup',(d.get('in_run_setup') or {}).get('total_seconds'),'res',d.get('final_true_residual'),'outer',d.get('outer'),'mu_pre',d.get('mu_pre'),'mu_post',d.get('mu_post'))
else:
    ph=d.get('phases',{}); st=ph.get('steady',{}); print(d.get('status'),'it',(st.get('samples') or [{}])[0].get('iterations_by_rank'),'solve',(st.get('distributed_wall') or {}).get('median_seconds'),'setup',(ph.get('gauge_load_setup') or {}).get('median_seconds'),'tuning',(d.get('tuning') or {}).get('enabled'),'env',(d.get('tuning') or {}).get('environment'))
PY
}

run_qcu_bicg() {
  local name="$1" gauge="$2" src="$3" sm="$4"; shift 4
  local out="$OUT/qcu_${name}.json" log="$OUT/qcu_${name}.log"; rm -f "$out"
  local qlog="$OUT/qcu_log_${name}"; mkdir -p "$qlog"
  local stout_args=()
  if [ "$sm" = stout ]; then stout_args=(--stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 --stout-staple-convention quda --stout-already-applied); fi
  QCU_LOG_DIR="$qlog" timeout 1500 "$WRAP" -np 4 "$PY" -B pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py \
    --gauge "$gauge" --lat $LAT --grid 1 1 1 4 --source "$src" \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 ${stout_args[@]+"${stout_args[@]}"} "$@" \
    --max-iter "$MAX_ITER" --warmups 1 --repeats "$REPEAT" --report "$out" > "$log" 2>&1
  local rc=$?
  echo "rc=$rc qcu_bicg $TAG $CELL $name $(latest_json_probe "$out" qcu_bicg)"
}

run_qcu_mg() {
  local name="$1" gauge="$2" gsha="$3" src="$4" sm="$5" dtype="$6" atol="$7"; shift 7
  local out="$OUT/qcu_mg_${name}.json" log="$OUT/qcu_mg_${name}.log"; rm -f "$out"
  local qlog="$OUT/qcu_log_${name}"; mkdir -p "$qlog"
  local solve_atol
  case "$dtype" in
    c64) solve_atol=5e-7;;
    c128) solve_atol=5e-9;;
    *) echo "bad dtype $dtype" >&2; return 1;;
  esac
  local stout_args=()
  if [ "$sm" = stout ]; then stout_args=(--stout-nstep 1 --stout-rho 0.125 --stout-dir-ignore 4 --stout-already-applied); fi
  QCU_LOG_DIR="$qlog" timeout 1800 "$PY" -B pyqcu/testing/simple/mpi/solve_case.py --backend cuda \
    --gauge "$gauge" --gauge-direct --gauge-sha256 "$gsha" --source "$src" --source-direct \
    --lat $LAT --grid 1 1 1 4 --ranks 4 --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    ${stout_args[@]+"${stout_args[@]}"} --dtype "$dtype" --atol "$solve_atol" --acceptance-atol "$atol" --max-iter "$MAX_ITER" \
    "$@" --warmup 1 --repeat "$REPEAT" --omp-threads 4 --bind-to none --map-by slot --libqcu default --build-device cuda \
    --skip-solution-output --mpirun "$WRAP" --work-dir "$OUT/work_${name}" \
    --output "$OUT/qcu_mg_${name}.sol.h5" --report "$out" > "$log" 2>&1
  local rc=$?
  echo "rc=$rc qcu_mg $TAG $CELL $name $(latest_json_probe "$out" qcu_mg)"
  if [ -f "$log" ]; then grep -E "PYQCU::TUNE::SOLVER|best=" "$log" | tail -2 | sed 's/^/  TUNE /'; fi
}

quda_env=(env QUDA_PATH="$QUDA_PATH"
  QUDA_RESOURCE_PATH="$QRES" QUDA_ENABLE_TUNING=1 PYQCU_QUDA_ARRAY_BACKEND=torch
  LD_LIBRARY_PATH="$QUDA_PATH/lib:$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
  PYTHONPATH="$HOME/quda-build/pyquda-full-site:$REPO:${PYTHONPATH:-}")

record_tunecache() {
  local name="$1"
  if [ -f "$QTUNE_CSV" ]; then
    echo "name=$name lines=$(wc -l < "$QTUNE_CSV") bytes=$(stat -c%s "$QTUNE_CSV") sha256=$(sha256sum "$QTUNE_CSV" | cut -d' ' -f1)" > "$OUT/quda_tunecache_${name}.txt"
  fi
}

run_quda() {
  local name="$1" gauge="$2" src="$3" sm="$4" dtype="$5" tol="$6"; shift 6
  local out="$OUT/quda_${name}.json" log="$OUT/quda_${name}.log"; rm -f "$out"
  local solve_tol
  case "$dtype" in
    c64) solve_tol=5e-7;;
    c128) solve_tol=5e-9;;
    *) echo "bad dtype $dtype" >&2; return 1;;
  esac
  local stout_args=()
  if [ "$sm" = stout ]; then stout_args=(--stout-steps 1 --stout-rho 0.125 --stout-dir-ignore 4 --stout-already-applied); fi
  "${quda_env[@]}" timeout 1800 "$WRAP" -np 4 "$PY" -B pyqcu/testing/quda/benchmark_quda_lime_mpi.py \
    --gauge "$gauge" --lat $LAT --grid 1 1 1 4 --source "$src" \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 ${stout_args[@]+"${stout_args[@]}"} \
    --dtype "$dtype" --tol "$tol" --solve-tol "$solve_tol" --max-iter "$MAX_ITER" "$@" \
    --warmups 1 --repeats "$REPEAT" --quda-tuning --report "$out" > "$log" 2>&1
  local rc=$?
  record_tunecache "$name"
  echo "rc=$rc quda $TAG $CELL $name $(latest_json_probe "$out" quda)"
  grep -E "Cache file not found|Loaded [0-9]+ sets|Saving [0-9]+ sets|Autotuning disabled" "$log" | tail -3 | sed 's/^/  QTUNE /'
}

for c in $CELLS; do
  sm=${c%%:*}; src_kind=${c##*:}
  if [ "$sm" = raw ]; then gauge="$RAW_LIME"; gsha="$RAW_SHA"; else gauge="$STOUT_LIME"; gsha="$STOUT_SHA"; fi
  case "$src_kind" in
    point) srcnpy="$POINT_NPY"; srch5="$POINT_H5";;
    wall) srcnpy="$WALL_NPY"; srch5="$WALL_H5";;
    laplace) srcnpy="$EIG_NPY"; srch5="$EIG_H5";;
    *) echo "bad source $src_kind" >&2; continue;;
  esac
  CELL="${sm}_${src_kind}"; OUT="$BASE/${TAG}_${CELL}"; mkdir -p "$OUT"
  echo "--- cell=$TAG $CELL start=$(date -Is) gauge_sha=$(sha256sum "$gauge" | cut -d' ' -f1) src_npy_sha=$(sha256sum "$srcnpy"|cut -d' ' -f1) src_h5_sha=$(sha256sum "$srch5"|cut -d' ' -f1)"

  # --- cuda-qcu standalone configs (best + other) ---
  run_qcu_bicg c64 "$gauge" "$srcnpy" "$sm" --dtype c64 --atol 5e-7 --acceptance-atol 1e-6
  run_qcu_bicg c128_full "$gauge" "$srcnpy" "$sm" --dtype c128 --atol 5e-9 --acceptance-atol 1e-8
  run_qcu_bicg c128_mixed "$gauge" "$srcnpy" "$sm" --dtype c128 --atol 5e-9 --acceptance-atol 1e-8 --mixed-precision

  # --- cuda-qcu Legacy-MG best (Kunshan aligned: E20/grid4444/nv3 + tune) ---
  run_qcu_mg best_c64 "$gauge" "$gsha" "$srch5" "$sm" c64 1e-6 \
    --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 \
    --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 \
    --tune-solver --tune-cache "$OUT/tune_best_c64.json" --tune-budget 600 --tune-repeat 1 --tune-force \
    --build-batch-size 4
  export PYQCU_MG_COARSE_C64=1 PYQCU_MG_FINE64=1
  run_qcu_mg best_c128 "$gauge" "$gsha" "$srch5" "$sm" c128 1e-8 \
    --levels 2 --outer fgmres --smoother mr --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3 \
    --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5 \
    --tune-solver --tune-cache "$OUT/tune_best_c128.json" --tune-budget 600 --tune-repeat 1 --tune-force \
    --build-batch-size 4
  unset PYQCU_MG_COARSE_C64 PYQCU_MG_FINE64

  # --- full QUDA with tuning ON (all five standard/other arms) ---
  run_quda bicg_c64 "$gauge" "$srcnpy" "$sm" c64 1e-6 --solver bicgstab
  run_quda bicg_c128_full "$gauge" "$srcnpy" "$sm" c128 1e-8 --solver bicgstab --sloppy-precision double
  run_quda bicg_c128_mixed "$gauge" "$srcnpy" "$sm" c128 1e-8 --solver bicgstab --sloppy-precision single
  run_quda mg_n6_post8_c64 "$gauge" "$srcnpy" "$sm" c64 1e-6 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8
  run_quda mg_n6_post8_c128 "$gauge" "$srcnpy" "$sm" c128 1e-8 --solver mg --levels 2 --nvec 6 --mg-block 2 2 2 2 --nu-pre 0 --nu-post 8

  echo "--- cell=$TAG $CELL done=$(date -Is)"
done

python3 - "$BASE" "$TAG" "$JOBTAG" "$QRES" "$CELLS" "$REPEAT" "$STAMP" <<'PY'
import json, os, sys, time, hashlib, pathlib
base,tag,jobtag,qres,cells,repeat,stamp=sys.argv[1:]
qt=pathlib.Path(qres)/'tunecache.tsv'
out={'tag':tag,'jobtag':jobtag,'job_id':os.environ.get('SLURM_JOB_ID'),'host':os.uname().nodename,
     'cells':cells.split(),'repeat':int(repeat),'stamp':stamp,'quda_resource_path':qres,
     'protocol': {'max_iter': int(os.environ.get('MAX_ITER', '5000')),
                  'gate_tol': {'c64': 1e-6, 'c128': 1e-8},
                  'solver_atol': {'c64': 5e-7, 'c128': 5e-9},
                  'smallE_excluded': True,
                  'null_builder_fix': 'forced unconditional odd-Schur inner solver + alias guard',
                  'aligned_revision': '2026-12-17-correction-3-null-builder-fix'},
     'quda_enable_tuning':'1','quda_tuning_flag':True,
     'quda_lib':{'path':str(pathlib.Path(os.environ.get('HOME',''))/'quda-build/quda-install-full/lib/libquda.so')},
     'tunecache':({'path':str(qt),'bytes':qt.stat().st_size,'sha256':hashlib.sha256(qt.read_bytes()).hexdigest(),
                   'lines':sum(1 for _ in qt.open('rb'))} if qt.is_file() else None)}
p=pathlib.Path(base)/f'manifest_{tag}_{jobtag}.json'; p.write_text(json.dumps(out,indent=2)+'\n')
print('MANIFEST',p)
PY
echo "=== done $(date -Is) ==="
