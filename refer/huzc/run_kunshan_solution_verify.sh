#!/bin/bash
# Direct PyQCU-vs-QUDA solution-vector verification for the benchmark
# acceptance matrix (4-rank / 2-rank L24/L32; raw/stout x point/wall/laplace).
# Both official entry points write canonical solution files; every passing
# qcu/quda config pair in a (ranks,dtype) group is compared element by element
# with refer/huzc/compare_solutions.py; comparison JSON is kept under
# <out-dir>/solution_compare/ and the large solution files are deleted.
#
# PHASE: core24 | core32 | r2 | matrix24_raw | matrix24_stout | matrix32_raw | matrix32_stout
# Optional env overrides for targeted matrix cells/arms:
#   CELLS="stout:laplace" QCONFIG="bicg_c128" DCONFIG="bicg_c128_mixed,mg_n6_post8_c128" \
#     sbatch refer/huzc/run_kunshan_solution_verify.sh matrix24_stout
#
#SBATCH --job-name=kunshan-sol-verify
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/sol-verify-%j.out

set -uo pipefail
ulimit -c 0 2>/dev/null || true
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT_ROOT=${OUT_ROOT:-$REPO/data/tmp/kunshan-bench}
PHASE=${1:-${PHASE:-core24}}
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"
LIME_DIR=${LIME_DIR:-/public/home/sunpeng_1/data}
LIME_L24="$LIME_DIR/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
LIME_L32="$LIME_DIR/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime"
STOUT_L24="$OUT_ROOT/stout1_rho0.125_L24x64_cfg_9950.lime"
STOUT_L32="$OUT_ROOT/stout1_rho0.125_L32x64_cfg_11000.lime"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} phase=$PHASE ==="
echo "PYQCU_PY=$PYQCU_PY PYQUDA_PY=$PYQUDA_PY"
"$PYQCU_PY" -V 2>&1
"$PYQUDA_PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" "${QUDA_PATH:-/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906}/lib/libquda.so" 2>&1
squeue -u "$USER" 2>&1 | head -5

QCONFIG=${QCONFIG:-"bicg_c64,bicg_c128,mg_best_c64,mg_best_c128"}
DCONFIG=${DCONFIG:-"bicg_c64,bicg_c128_mixed,mg_n6_post8_c64,mg_n6_post8_c128"}

run_orch() {
    local out="$1"; shift
    echo "=== orchestrator -> $out ==="
    python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
        --pyqcu-python "$PYQCU_PY" --pyquda-python "$PYQUDA_PY" \
        --quda-path "${QUDA_PATH:-/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906}" \
        --mpirun "$WRAP" \
        --solution-compare --delete-solutions \
        --warmup 1 --repeat 1 \
        --out-dir "$out" "$@"
    echo "=== orchestrator rc=$? ==="
}

run_r2() {
    local tag=$1 lat_a=$2 lime=$3 h5=$4 npy=$5
    run_orch "$OUT_ROOT/$tag/r2/solution_verify" \
        --lime "$lime" --source "$h5" --quda-source "$npy" \
        --lat $lat_a --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --ranks 2 --grid-mode t --mode sweep \
        --qcu-configs bicg_c64,bicg_c128 \
        --quda-configs bicg_c64,bicg_c128_mixed \
        --qcu-gauge-direct --qcu-source-direct \
        --notes "solution verification $tag 2-rank raw point"
}

run_matrix() {
    local tag=$1 cells=$2
    local lat_a raw_lime stout_lime
    local p_h5 p_npy w_h5 w_npy e_h5 e_npy
    if [ "$tag" = "L24" ]; then
        lat_a="24 24 24 64"; raw_lime="$LIME_L24"; stout_lime="$STOUT_L24"
        p_h5="$OUT_ROOT/source_point_24x24x24x64_c128.h5"; p_npy="$OUT_ROOT/source_point_24x24x24x64_c128.npy"
        w_h5="$OUT_ROOT/source_wall_24x24x24x64_t0_c128.h5"; w_npy="$OUT_ROOT/source_wall_24x24x24x64_t0_c128.npy"
        e_h5="$OUT_ROOT/laplace_e0_L24x64_c128.h5"; e_npy="$OUT_ROOT/laplace_e0_L24x64_c128.npy"
    else
        lat_a="32 32 32 64"; raw_lime="$LIME_L32"; stout_lime="$STOUT_L32"
        p_h5="$OUT_ROOT/source_point_32x32x32x64_c128.h5"; p_npy="$OUT_ROOT/source_point_32x32x32x64_c128.npy"
        w_h5="$OUT_ROOT/source_wall_32x32x32x64_t0_c128.h5"; w_npy="$OUT_ROOT/source_wall_32x32x32x64_t0_c128.npy"
        e_h5="$OUT_ROOT/laplace_e0_L32x64_c128.h5"; e_npy="$OUT_ROOT/laplace_e0_L32x64_c128.npy"
    fi
    local item gauge src lime h5 npy
    local -a extra=()
    for item in $cells; do
        gauge=${item%%:*}; src=${item##*:}
        extra=()
        if [ "$gauge" = "raw" ]; then
            lime="$raw_lime"
        else
            lime="$stout_lime"; extra+=(--stout-applied)
        fi
        case "$src" in
            point) h5="$p_h5"; npy="$p_npy" ;;
            wall) h5="$w_h5"; npy="$w_npy" ;;
            laplace) h5="$e_h5"; npy="$e_npy" ;;
            *) echo "bad source $src" >&2; return 2 ;;
        esac
        run_orch "$OUT_ROOT/$tag/r4/solution_verify/matrix/${gauge}_${src}" \
            --lime "$lime" --source "$h5" --quda-source "$npy" \
            --lat $lat_a --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks 4 --grid-mode t --mode sweep \
            --qcu-configs "$QCONFIG" --quda-configs "$DCONFIG" \
            --qcu-gauge-direct --qcu-source-direct \
            --notes "solution verification matrix $tag $gauge x $src" \
            ${extra[@]+"${extra[@]}"}
    done
}

case "$PHASE" in
    core24)
        run_orch "$OUT_ROOT/L24/r4/solution_verify" \
            --lime "$LIME_L24" \
            --source "$OUT_ROOT/source_point_24x24x24x64_c128.h5" \
            --quda-source "$OUT_ROOT/source_point_24x24x24x64_c128.npy" \
            --lat 24 24 24 64 --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks 4 --grid-mode t --mode sweep \
            --qcu-configs "$QCONFIG" --quda-configs "$DCONFIG" \
            --qcu-gauge-direct --qcu-source-direct \
            --notes "solution verification core L24 raw point"
        ;;
    core32)
        run_orch "$OUT_ROOT/L32/r4/solution_verify" \
            --lime "$LIME_L32" \
            --source "$OUT_ROOT/source_point_32x32x32x64_c128.h5" \
            --quda-source "$OUT_ROOT/source_point_32x32x32x64_c128.npy" \
            --lat 32 32 32 64 --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks 4 --grid-mode t --mode sweep \
            --qcu-configs "$QCONFIG" --quda-configs "$DCONFIG" \
            --qcu-gauge-direct --qcu-source-direct \
            --notes "solution verification core L32 raw point"
        ;;
    r2)
        run_r2 L24 "24 24 24 64" "$LIME_L24" \
            "$OUT_ROOT/source_point_24x24x24x64_c128.h5" \
            "$OUT_ROOT/source_point_24x24x24x64_c128.npy"
        run_r2 L32 "32 32 32 64" "$LIME_L32" \
            "$OUT_ROOT/source_point_32x32x32x64_c128.h5" \
            "$OUT_ROOT/source_point_32x32x32x64_c128.npy"
        ;;
    matrix24_raw)
        run_matrix L24 "${CELLS:-raw:point raw:wall raw:laplace}"
        ;;
    matrix24_stout)
        run_matrix L24 "${CELLS:-stout:point stout:wall stout:laplace}"
        ;;
    matrix32_raw)
        run_matrix L32 "${CELLS:-raw:point raw:wall raw:laplace}"
        ;;
    matrix32_stout)
        run_matrix L32 "${CELLS:-stout:point stout:wall stout:laplace}"
        ;;
    *)
        echo "usage: $0 core24|core32|r2|matrix24_raw|matrix24_stout|matrix32_raw|matrix32_stout" >&2
        exit 2
        ;;
esac
echo "=== solution verification $PHASE finished ==="
