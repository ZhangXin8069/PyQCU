#!/bin/bash
# Submission entry for the PyQCU-vs-PyQUDA production benchmark (Kunshan).
#
# The orchestrator itself creates the MPI ranks, so this script is a single
# Slurm task that spawns mpirun.  Use BENCH_RANKS and the sbatch resource
# overrides together:
#
#   BENCH_RANKS=1 PHASE=sweep24 sbatch --gres=dcu:1 --ntasks=1 \
#       --cpus-per-task=2 refer/huzc/run_kunshan_bench.sh
#   BENCH_RANKS=2 PHASE=sweep24 sbatch --gres=dcu:2 --ntasks=2 ...
#   BENCH_RANKS=4 PHASE=sweep24 sbatch --gres=dcu:4 --ntasks=4 ...
#
# L48 (48^3x96) is the documented exception: up to 16 tasks / 4 nodes.
#   BENCH_RANKS=8 PHASE=l48 sbatch --nodes=2 --ntasks=8 --gres=dcu:8 \
#       --cpus-per-task=2 refer/huzc/run_kunshan_bench.sh
#
# Phases:
#   sweep24  all c64/c128 candidates, one rank count, raw L24x64
#   abba24   best pair, ABBA order, raw L24x64
#   abba24_both  c64 and c128 best pairs, two ABBA blocks in one allocation
#   sweep32  reduced candidates, raw L32x64
#   abba32   best pair, ABBA order, raw L32x64
#   l32_c128 rerun the L32 c128 BiCGStab arm (the sweep's srun step timed out)
#   mixed_bicg  single-rank c128 BiCGStab: full double vs mixed precision
#   l48      best pair, 8 ranks, direct slab reads, L48x96
#
#SBATCH --job-name=pyqcu-pyquda-bench
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/bench-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2

PHASE=${1:-${PHASE:-sweep24}}
BENCH_RANKS=${BENCH_RANKS:-4}
if [ "$PHASE" = "mixed_bicg" ]; then
    # PyQCU's c128 BiCGStab mixed path is single-rank only; this phase always
    # runs one rank regardless of the default BENCH_RANKS=4.
    BENCH_RANKS=1
fi
OUT_ROOT=${OUT_ROOT:-$REPO/data/tmp/kunshan-bench}
LIME_DIR=${LIME_DIR:-/public/home/sunpeng_1/data}
LIME_L24="$LIME_DIR/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime"
LIME_L32="$LIME_DIR/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime"
LIME_L48="$LIME_DIR/beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime"
SRC_L24="$OUT_ROOT/source_point_24x24x24x64_c128.h5"
SRC_L32="$OUT_ROOT/source_point_32x32x32x64_c128.h5"
SRC_L48="$OUT_ROOT/source_point_48x48x48x96_c128.h5"
SRC_L24_NPY="$OUT_ROOT/source_point_24x24x24x64_c128.npy"
SRC_L32_NPY="$OUT_ROOT/source_point_32x32x32x64_c128.npy"
SRC_L48_NPY="$OUT_ROOT/source_point_48x48x48x96_c128.npy"
QCU_BEST=${QCU_BEST:-fgmres_l1_post20_c64}
QUDA_BEST=${QUDA_BEST:-mg_n6_post8_c64}
WARMUP=${WARMUP:-1}
REPEAT=${REPEAT:-3}

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

mkdir -p "$OUT_ROOT"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} phase=$PHASE ranks=$BENCH_RANKS ==="
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "QUDA_PATH=${QUDA_PATH:-unset}"
echo "PYQCU_PY=$PYQCU_PY"
echo "PYQUDA_PY=$PYQUDA_PY"
"$PYQUDA_PY" -V 2>&1
"$PYQCU_PY" -V 2>&1
rocm-smi -L 2>&1 || true
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" "$QUDA_PATH/lib/libquda.so" 2>&1
squeue -u "$USER" 2>&1 | head -5

bench() {
    local out_dir=$1
    shift
    echo "=== orchestrator -> $out_dir ==="
    python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
        --pyqcu-python "$PYQCU_PY" \
        --pyquda-python "$PYQUDA_PY" \
        --quda-path "${QUDA_PATH:-/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906}" \
        --mpirun "$REPO/refer/huzc/srun_mpi_wrapper.sh" \
        --out-dir "$out_dir" \
        "$@"
    local rc=$?
    echo "=== orchestrator rc=$rc ==="
    return 0
}

case "$PHASE" in
    sweep24)
        bench "$OUT_ROOT/L24/r${BENCH_RANKS}/sweep" \
            --lime "$LIME_L24" --lat 24 24 24 64 --source "$SRC_L24" \
            --quda-source "$SRC_L24_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode sweep \
            --qcu-configs all --quda-configs all \
            --warmup "$WARMUP" --repeat "$REPEAT" \
            --notes "raw LIME, point source [0,0,0,0], t=-1"
        ;;
    abba24)
        bench "$OUT_ROOT/L24/r${BENCH_RANKS}/abba" \
            --lime "$LIME_L24" --lat 24 24 24 64 --source "$SRC_L24" \
            --quda-source "$SRC_L24_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 2 \
            --qcu-configs "$QCU_BEST" --quda-configs "$QUDA_BEST" \
            --warmup "$WARMUP" --repeat "$REPEAT" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, ABBA best pair"
        ;;
    abba24_both)
        # One allocation, two ABBA pairs: the c64 and c128 best arms selected
        # from the 4-rank sweep.  Keeping them in one job avoids a second
        # queue wait and pins both to the same node.
        bench "$OUT_ROOT/L24/r${BENCH_RANKS}/abba_c64" \
            --lime "$LIME_L24" --lat 24 24 24 64 --source "$SRC_L24" \
            --quda-source "$SRC_L24_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 2 \
            --qcu-configs "${QCU_BEST_C64:-fgmres_l1_post20_c64}" \
            --quda-configs "${QUDA_BEST_C64:-mg_n6_post8_c64}" \
            --warmup "$WARMUP" --repeat "$REPEAT" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, ABBA c64 best pair"
        bench "$OUT_ROOT/L24/r${BENCH_RANKS}/abba_c128" \
            --lime "$LIME_L24" --lat 24 24 24 64 --source "$SRC_L24" \
            --quda-source "$SRC_L24_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 2 \
            --qcu-configs "${QCU_BEST_C128:-two_stage_c128}" \
            --quda-configs "${QUDA_BEST_C128:-mg_n6_post8_c128}" \
            --warmup "$WARMUP" --repeat "$REPEAT" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, ABBA c128 best pair"
        ;;
    sweep32)
        bench "$OUT_ROOT/L32/r${BENCH_RANKS}/sweep" \
            --lime "$LIME_L32" --lat 32 32 32 64 --source "$SRC_L32" \
            --quda-source "$SRC_L32_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode sweep \
            --qcu-configs bicg_c64,fgmres_l1_post20_c64,mg_l2_post20_c64,bicg_c128 \
            --quda-configs bicg_c64,mg_n6_post8_c64,mg_n6_post8_c128,bicg_c128 \
            --qcu-gauge-direct --qcu-source-direct \
            --warmup "$WARMUP" --repeat "${REPEAT32:-2}" \
            --notes "raw LIME, point source [0,0,0,0], t=-1"
        ;;
    abba32)
        bench "$OUT_ROOT/L32/r${BENCH_RANKS}/abba" \
            --lime "$LIME_L32" --lat 32 32 32 64 --source "$SRC_L32" \
            --quda-source "$SRC_L32_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 2 \
            --qcu-configs "$QCU_BEST" --quda-configs "$QUDA_BEST" \
            --warmup "$WARMUP" --repeat "${REPEAT32:-2}" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, ABBA best pair"
        ;;
    abba32_both)
        # L32 c64 and c128 final best pairs, two ABBA blocks in one allocation.
        bench "$OUT_ROOT/L32/r${BENCH_RANKS}/abba_c64" \
            --lime "$LIME_L32" --lat 32 32 32 64 --source "$SRC_L32" \
            --quda-source "$SRC_L32_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 2 \
            --qcu-configs "${QCU_BEST_C64:-mg_best_c64}" \
            --quda-configs "${QUDA_BEST_C64:-bicg_c64}" \
            --qcu-gauge-direct --qcu-source-direct \
            --warmup "$WARMUP" --repeat "${REPEAT32:-2}" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, ABBA c64 best pair"
        bench "$OUT_ROOT/L32/r${BENCH_RANKS}/abba_c128" \
            --lime "$LIME_L32" --lat 32 32 32 64 --source "$SRC_L32" \
            --quda-source "$SRC_L32_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 2 \
            --qcu-configs "${QCU_BEST_C128:-mg_best_c128}" \
            --quda-configs "${QUDA_BEST_C128:-mg_n6_post8_c128}" \
            --qcu-gauge-direct --qcu-source-direct \
            --warmup "$WARMUP" --repeat "${REPEAT32:-2}" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, ABBA c128 best pair"
        ;;
    l32_c128)
        # The 4-rank sweep's [007] c128 BiCGStab child died in `srun` with
        # "Socket timed out on send/recv operation" before the worker started;
        # rerun that arm with the QUDA reference in the same allocation.
        bench "$OUT_ROOT/L32/r${BENCH_RANKS}/c128" \
            --lime "$LIME_L32" --lat 32 32 32 64 --source "$SRC_L32" \
            --quda-source "$SRC_L32_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode sweep \
            --qcu-configs bicg_c128 --quda-configs bicg_c128 \
            --qcu-gauge-direct --qcu-source-direct \
            --warmup "$WARMUP" --repeat "${REPEAT32:-2}" \
            --notes "raw LIME, point source [0,0,0,0], t=-1, c128 rerun"
        ;;
    mixed_bicg)
        # PyQCU's c128 BiCGStab G40 path is single-rank only (multi-rank
        # falls back to the full c128 solver).  Compare it with QUDA's
        # standard mixed precision: double outer solve/true residual, single
        # sloppy Krylov vectors.
        bench "$OUT_ROOT/L24/r1/mixed-bicg" \
            --lime "$LIME_L24" --lat 24 24 24 64 --source "$SRC_L24" \
            --quda-source "$SRC_L24_NPY" \
            --mass -0.277 --csw 1.160920226 --t-boundary -1 \
            --ranks 1 --grid-mode t --mode sweep \
            --qcu-configs standalone_bicg_c128,bicg_c128_mixed \
            --quda-configs bicg_c128,bicg_c128_mixed \
            --warmup "$WARMUP" --repeat "${REPEAT_MIXED:-3}" \
            --notes "single rank c128 BiCGStab full vs mixed (c64 sloppy)"
        ;;
    l48)
        if [[ ! -f "$SRC_L48" || ! -f "$SRC_L48_NPY" ]]; then
            echo "missing L48 source: $SRC_L48 or $SRC_L48_NPY" >&2
            echo "create both on the login node from a [4,3,48,48,48,96]" >&2
            echo "complex128 point source at [0,0,0,0] before submitting." >&2
            exit 2
        fi
        bench "$OUT_ROOT/L48/r${BENCH_RANKS}/abba" \
            --lime "$LIME_L48" --lat 48 48 48 96 --source "$SRC_L48" \
            --quda-source "$SRC_L48_NPY" \
            --mass -0.277 --csw 1.160920225783 --t-boundary -1 \
            --ranks "$BENCH_RANKS" --grid-mode t --mode abba --cycles 1 \
            --qcu-configs "$QCU_BEST" --quda-configs "$QUDA_BEST" \
            --qcu-gauge-direct --qcu-source-direct \
            --warmup 0 --repeat 1 --timeout 3600 \
            --notes "raw LIME, point source [0,0,0,0], t=-1, direct slab reads"
        ;;
    *)
        echo "unknown PHASE=$PHASE (sweep24|abba24|sweep32|abba32|l32_c128|mixed_bicg|l48)" >&2
        exit 2
        ;;
esac

echo "=== phase $PHASE finished; queue ==="
squeue -u "$USER" 2>&1 | head -5
