#!/bin/bash
# [stout-smear yes/no] x [point, wall, laplace-eigen] measurement matrix.
#
# Gauge: raw LIME (no stout) vs the presmeared stout 1x0.125 dir_ignore=4
#        (staple_convention=quda) LIME from run_kunshan_sources_stout_l24_l32.sh;
#        both sides record --stout-already-applied provenance and read the
#        identical presmeared file.
# Sources: point [0,0,0,0] all spin/color; wall t=0 all spin/color/space;
#          refer/sush-style Laplace-eigen (eigen gauge stout 10x0.12, 3D
#          covariant color Laplacian lowest Ritz ncv=300, t0, spin0).
# Both sides run the candidate best configs; the orchestrator selects the
# fastest PASS per dtype/side (iterations and true residuals are recorded).
# --resume reuses PASS report.json files; an interrupted L24/L32 matrix can be
# resumed with a CELLS subset.  QCU runs use --no-solution-output to avoid
# multi-hundred-MB solution files (independent residual still runs).
# Aggregated results: docs/kunshan_pyquda_pyqucu_measurements-xlsx.md.
# WARNING (2026-12-17): the historical stab74 matrix ran QUDA with
# QUDA_ENABLE_TUNING=0 (tune-off) and its cuda-qcu MG was `mg_best` E20/tune;
# tune-off QUDA rows must never be labelled "full tuned QUDA".  For aligned
# tuned-QUDA comparisons pass --quda-tuning (warmup >= 1, QUDA_ENABLE_TUNING=1,
# preserve tunecache) and record other configs separately; see
# logs/v202612170615.txt and refer/huzc/run_ac9r_aligned.sh.
# 2026-12-17 evening third error: aligned v2 qcu_mg_best in-run rows were
# invalid (null-builder clover_odd_inv alias consumed as A_oo^{-1} by the
# symmetric BiCGStab preconditioner; FGMRES-GATE disabled; mu35 forced).
# Do not reuse v2 qcu MG data; require gate_events==0 + explicit-cache A/B;
# see logs/v202612172050.txt.
# Solution-vector acceptance (canonical .h5/.npy): run_kunshan_solution_verify.sh.
#
# Usage: sbatch run_kunshan_matrix.sh l24|l32
#        CELLS="raw:point raw:wall raw:laplace" sbatch ... # subset (e.g. L32 split)
#
#SBATCH --job-name=kunshan-matrix
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/matrix-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
PHASE=${1:-${PHASE:-l24}}
OUT_ROOT="$REPO/data/tmp/kunshan-bench"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} phase=$PHASE ==="
echo "PYQCU_PY=$PYQCU_PY PYQUDA_PY=$PYQUDA_PY"
squeue -u "$USER" 2>&1 | head -5

if [ "$PHASE" = "l24" ]; then
    LAT="24 24 24 64"
    RAW_LIME="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
    STOUT_LIME="$OUT_ROOT/stout1_rho0.125_L24x64_cfg_9950.lime"
    SRC_POINT_H5="$OUT_ROOT/source_point_24x24x24x64_c128.h5"
    SRC_POINT_NPY="$OUT_ROOT/source_point_24x24x24x64_c128.npy"
    SRC_WALL_H5="$OUT_ROOT/source_wall_24x24x24x64_t0_c128.h5"
    SRC_WALL_NPY="$OUT_ROOT/source_wall_24x24x24x64_t0_c128.npy"
    SRC_EIG_H5="$OUT_ROOT/laplace_e0_L24x64_c128.h5"
    SRC_EIG_NPY="$OUT_ROOT/laplace_e0_L24x64_c128.npy"
    REPEAT=${REPEAT:-3}
elif [ "$PHASE" = "l32" ]; then
    LAT="32 32 32 64"
    RAW_LIME="/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime"
    STOUT_LIME="$OUT_ROOT/stout1_rho0.125_L32x64_cfg_11000.lime"
    SRC_POINT_H5="$OUT_ROOT/source_point_32x32x32x64_c128.h5"
    SRC_POINT_NPY="$OUT_ROOT/source_point_32x32x32x64_c128.npy"
    SRC_WALL_H5="$OUT_ROOT/source_wall_32x32x32x64_t0_c128.h5"
    SRC_WALL_NPY="$OUT_ROOT/source_wall_32x32x32x64_t0_c128.npy"
    SRC_EIG_H5="$OUT_ROOT/laplace_e0_L32x64_c128.h5"
    SRC_EIG_NPY="$OUT_ROOT/laplace_e0_L32x64_c128.npy"
    REPEAT=${REPEAT:-2}
else
    echo "usage: $0 l24|l32" >&2
    exit 2
fi

for path in "$RAW_LIME" "$STOUT_LIME" "$SRC_POINT_H5" "$SRC_POINT_NPY" \
            "$SRC_WALL_H5" "$SRC_WALL_NPY" "$SRC_EIG_H5" "$SRC_EIG_NPY"; do
    if [ ! -f "$path" ]; then
        echo "missing input: $path" >&2
        exit 2
    fi
done

run_cell() {
    local gauge=$1 source=$2
    local lime src_h5 src_npy out
    local -a extra=()
    if [ "$gauge" = "raw" ]; then
        lime="$RAW_LIME"
    else
        lime="$STOUT_LIME"
        extra+=(--stout-applied)
    fi
    case "$source" in
        point) src_h5="$SRC_POINT_H5"; src_npy="$SRC_POINT_NPY" ;;
        wall) src_h5="$SRC_WALL_H5"; src_npy="$SRC_WALL_NPY" ;;
        laplace) src_h5="$SRC_EIG_H5"; src_npy="$SRC_EIG_NPY" ;;
        *) echo "bad source $source" >&2; return 2 ;;
    esac
    out="$OUT_ROOT/${PHASE^^}/r4/matrix/${gauge}_${source}"
    echo "=== cell $gauge x $source -> $out ==="
    python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
        --pyqcu-python "$PYQCU_PY" --pyquda-python "$PYQUDA_PY" \
        --mpirun "$WRAP" \
        --lime "$lime" --source "$src_h5" --quda-source "$src_npy" \
        --lat $LAT --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --ranks 4 --grid-mode t --mode sweep \
        --qcu-configs bicg_c64,bicg_c128,mg_best_c64,mg_best_c128 \
        --quda-configs bicg_c64,bicg_c128_mixed,mg_n6_post8_c64,mg_n6_post8_c128 \
        --qcu-gauge-direct --qcu-source-direct \
        --no-solution-output --resume \
        --warmup 1 --repeat "$REPEAT" \
        --notes "matrix $gauge x $source, raw/stout1 presmeared, t=-1" \
        ${extra[@]+"${extra[@]}"} \
        --out-dir "$out"
    echo "=== cell $gauge x $source rc=$? ==="
}

if [ -n "${CELLS:-}" ]; then
    # Optional subset: CELLS="raw:point raw:wall" (space-separated gauge:source)
    # lets L32 run the 6 cells as two <=2h Slurm jobs (raw / stout).
    for item in $CELLS; do
        run_cell "${item%%:*}" "${item##*:}"
    done
else
    for gauge in raw stout; do
        for source in point wall laplace; do
            run_cell "$gauge" "$source"
        done
    done
fi

echo "=== matrix $PHASE finished ==="
