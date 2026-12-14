#!/bin/bash
# L24 4-rank extra measurements on one 4-DCU node:
#   1. standalone PyQCU Clover BiCGStab (applyCloverBistabCgQcu) c64 + c128
#      (the direct counterpart of QUDA's BiCGStab; the solve_case MG entry's
#      levels=1 bicgstab is a different outer loop);
#   2. PyQCU two-stage c128 with the in-run c64 hierarchy
#      (PYQCU_MG_COARSE_C64=1, no --coarse-cache, so the in-run builder is
#      used; the earlier two-stage failed only because the env was unset);
#   3. homogeneous c128 2-level MG with --omp-threads 1 (clean rerun of the
#      0.8522 s probe result which accidentally used omp_threads=8);
#   4. L32 c128 BiCGStab rerun (sweep [007] was killed by a transient srun
#      socket timeout before the worker started).
#
#SBATCH --job-name=kunshan-l24-extra
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:40:00
#SBATCH --output=data/tmp/kunshan-bench/l24-extra-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/L24/r4/extra"
mkdir -p "$OUT"
CASE="$REPO/data/mpi_simple/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950_24x24x24x64_mm0p277_s42_47ecc1736d9e"
SRC="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PY=$(command -v python)

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_MPI_DEVICE_AWARE=0
export OMP_NUM_THREADS=1

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "PY=$PY"
"$PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so"
squeue -u "$USER" 2>&1 | head -5

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@"
    echo "=== $name rc=$? ==="
}

run standalone_c64 "$WRAP" -np 4 "$PY" -B \
    "$REPO/pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py" \
    --gauge "$CASE/gauge_global_c128.h5" \
    --lat 24 24 24 64 --grid 1 1 1 4 \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c64 --atol 1e-6 --max-iter 2000 --warmups 1 --repeats 3 \
    --source "$SRC" --report "$OUT/standalone_c64.json"

run standalone_c128 "$WRAP" -np 4 "$PY" -B \
    "$REPO/pyqcu/testing/qcu/benchmark_qcu_lime_mpi.py" \
    --gauge "$CASE/gauge_global_c128.h5" \
    --lat 24 24 24 64 --grid 1 1 1 4 \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c128 --atol 1e-8 --max-iter 2000 --warmups 1 --repeats 3 \
    --source "$SRC" --report "$OUT/standalone_c128.json"

PYQCU_MG_COARSE_C64=1 run two_stage_inrun \
    "$PY" -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py" \
    --backend cuda \
    --gauge "$CASE/gauge_global_c128.h5" \
    --source "$CASE/source_global_c128.h5" --source-direct \
    --lat 24 24 24 64 --grid 1 1 1 4 --ranks 4 \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 --max-iter 2000 \
    --levels 2 --outer fgmres --mu-pre 0 --mu-post 20 \
    --dof 12 12 --mg-grid 2 2 2 2 --coarse-max-iter 5 \
    --two-stage --two-stage-atol 1e-5 --two-stage-max-iter 2000 \
    --warmup 1 --repeat 3 --omp-threads 1 --bind-to none --map-by slot \
    --libqcu default --build-device cuda --mpirun "$WRAP" \
    --report "$OUT/two_stage_inrun.json" --output "$OUT/two_stage_inrun.h5"

run mg_l2_c128_omp1 \
    "$PY" -B "$REPO/pyqcu/testing/simple/mpi/solve_case.py" \
    --backend cuda \
    --gauge "$CASE/gauge_global_c128.h5" \
    --source "$CASE/source_global_c128.h5" --source-direct \
    --lat 24 24 24 64 --grid 1 1 1 4 --ranks 4 \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c128 --atol 1e-8 --acceptance-atol 1e-8 --max-iter 2000 \
    --levels 2 --outer fgmres --mu-pre 0 --mu-post 20 \
    --dof 12 12 --mg-grid 2 2 2 2 --coarse-max-iter 5 \
    --warmup 1 --repeat 3 --omp-threads 1 --bind-to none --map-by slot \
    --libqcu default --build-device cuda --mpirun "$WRAP" \
    --report "$OUT/mg_l2_c128_omp1.json" --output "$OUT/mg_l2_c128_omp1.h5"

echo "=== L32 c128 rerun ==="
bash "$REPO/refer/huzc/run_kunshan_bench.sh" l32_c128
echo "=== L32 c128 rerun rc=$? ==="

echo "=== L24 extra finished ==="
python3 - <<EOF
import json
from pathlib import Path
for name in ("standalone_c64", "standalone_c128", "two_stage_inrun", "mg_l2_c128_omp1"):
    p = Path("$OUT") / f"{name}.json"
    if not p.is_file():
        print(name, "NO REPORT")
        continue
    r = json.loads(p.read_text())
    if name.startswith("standalone_"):
        ss = r.get("strong_scaling") or {}
        rk = (r.get("ranks") or [{}])[0]
        print(name, "status", r.get("status"),
              "solve", ss.get("solver_steady_operation_seconds_max_rank"),
              "iters", ss.get("solver_iterations_median"),
              "tres", (rk.get("independent_true_residual") or {}).get("value"))
    else:
        print(name, "status", r.get("status"),
              "wall", r.get("wall_seconds"),
              "tres", r.get("final_true_residual"),
              "two_stage_s", r.get("two_stage_seconds"))
EOF
