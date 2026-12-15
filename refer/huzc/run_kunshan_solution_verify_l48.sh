#!/bin/bash
# Direct PyQCU-vs-QUDA solution-vector verification for L48x96 best-config
# comparisons on 2 nodes / 8 tasks / 8 DCU with process grid [2,1,1,4].
# QCU c64 MG uses --build-batch-size 4; QCU c128 MG uses coarse-c64 only
# (PYQCU_MG_FINE64 unset) and --build-batch-size 2, matching job 131342259.
# Disk note: each L48 canonical solution is ~1-2 GB (c64/c128); keep >=20 GB
# free under data/tmp/kunshan-bench before running, or move old/partial
# solution.h5/.npy files to ~/tmp (do not delete evidence).
#
#SBATCH --job-name=kunshan-sol-verify-l48
#SBATCH --partition=kshdnormal
#SBATCH --nodes=2
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=02:00:00
#SBATCH --output=data/tmp/kunshan-bench/sol-verify-l48-%j.out

set -uo pipefail
ulimit -c 0 2>/dev/null || true
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT_ROOT=${OUT_ROOT:-$REPO/data/tmp/kunshan-bench}
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"
LIME="${LIME_L48:-/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime}"
SRC_H5="$OUT_ROOT/source_point_48x48x48x96_c128.h5"
SRC_NPY="$OUT_ROOT/source_point_48x48x48x96_c128.npy"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "PYQCU_PY=$PYQCU_PY PYQUDA_PY=$PYQUDA_PY"
"$PYQCU_PY" -V 2>&1
"$PYQUDA_PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" "${QUDA_PATH:-/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906}/lib/libquda.so" 2>&1
squeue -u "$USER" 2>&1 | head -5

# Two orchestrator invocations keep the peak solution-file footprint smaller
# (L48 c128 solution is ~2 GB per file; all nine arms at once would hold
# ~14 GB).  Each invocation compares all passing pairs within its group and
# deletes the solution files afterwards.
run_l48_group() {
    local group=$1 qcfg=$2 dcfg=$3
    local out="$OUT_ROOT/L48/r8_grid214/solution_verify/$group"
    echo "=== orchestrator ($group) -> $out ==="
    python3 -B "$REPO/refer/huzc/bench_pyqcu_pyquda.py" \
        --pyqcu-python "$PYQCU_PY" --pyquda-python "$PYQUDA_PY" \
        --quda-path "${QUDA_PATH:-/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906}" \
        --mpirun "$WRAP" \
        --lime "$LIME" --source "$SRC_H5" --quda-source "$SRC_NPY" \
        --lat 48 48 48 96 --mass -0.277 --csw 1.160920225783 --t-boundary -1 \
        --ranks 8 --grid-mode t --grid-xyzt 2 1 1 4 --mode sweep \
        --qcu-configs "$qcfg" --quda-configs "$dcfg" \
        --qcu-gauge-direct --qcu-source-direct \
        --qcu-mg-build-batch-size-c64 4 --qcu-mg-build-batch-size-c128 2 \
        --qcu-mg-fine64 off \
        --solution-compare --delete-solutions --warmup 1 --repeat 1 \
        --notes "solution verification L48 grid [2,1,1,4] raw point ($group)" \
        --out-dir "$out"
    echo "=== orchestrator ($group) rc=$? ==="
}

# L48_GROUPS defaults to both groups; set L48_GROUPS=mg to rerun only the MG
# group after a failure without touching the completed bicg results.
L48_GROUPS=${L48_GROUPS:-"bicg mg"}
case " $L48_GROUPS " in *" bicg "*)
    run_l48_group bicg "bicg_c64,bicg_c128" "bicg_c64,bicg_c128_mixed,bicg_c128"
    ;;
esac
case " $L48_GROUPS " in *" mg "*)
    run_l48_group mg "mg_best_c64,mg_best_c128" "mg_n6_post8_c64,mg_n6_post8_c128"
    ;;
esac
echo "=== solution verification l48 finished ==="
