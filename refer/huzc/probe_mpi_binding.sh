#!/bin/bash
# 4-rank PyQCU binding probe: does srun give each rank its own cpuset?
#
# Run with:
#   sbatch refer/huzc/probe_mpi_binding.sh
# Expected if the fix works: the report's ranks[*].affinity_cpus are four
# different CPU ids (or four distinct 4-CPU sets), and the c64 BiCGStab solve
# is back in the sub-second range instead of ~10 s.
#
#SBATCH --job-name=kunshan-binding-probe
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:4
#SBATCH --time=00:20:00
#SBATCH --output=data/tmp/kunshan-bench/binding-probe-%j.out

set -uo pipefail

REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/binding-probe"
mkdir -p "$OUT"

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
CASE="$REPO/data/mpi_simple/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950_24x24x24x64_mm0p277_s42_a778d1127f46"

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "PYQCU_PY=$PYQCU_PY"
echo "case=$CASE"

# The batch script's own cpuset is one CPU; put the launcher in a 1-task
# srun step with four CPUs and let the inner mpirun bind the four ranks to
# those four cores.  This keeps --cpus-per-task=4 and avoids the one-CPU
# cpuset that made all ranks report affinity_cpus=[0].
srun --ntasks=1 --cpus-per-task=4 --mpi=pmix \
    "$PYQCU_PY" -B pyqcu/testing/simple/mpi/solve_case.py \
    --backend cuda \
    --gauge "$CASE/gauge_global_c64.h5" \
    --source "$CASE/source_global_c64.h5" \
    --source-direct \
    --lat 24 24 24 64 --grid 1 1 1 4 --ranks 4 \
    --mass -0.277 --csw 1.160920226 --t-boundary -1 \
    --dtype c64 --atol 1e-6 --acceptance-atol 1e-6 --max-iter 2000 \
    --levels 1 --outer bicgstab --omp-threads 1 \
    --libqcu default --build-device cuda \
    --warmup 0 --repeat 1 --skip-independent-residual \
    --bind-to core --map-by core \
    --report "$OUT/probe_report.json" \
    --output "$OUT/probe_solution.h5"
rc=$?
echo "=== solve_case rc=$rc ==="
python3 - <<EOF
import json
from pathlib import Path
p = Path("$OUT/probe_report.json")
if p.is_file():
    r = json.loads(p.read_text())
    print("status:", r.get("status"), "wall:", r.get("wall_seconds"))
    print("affinity:", [x.get("affinity_cpus") for x in r.get("ranks", [])])
else:
    print("no report")
EOF
