#!/bin/bash
# Create the L48x96 global point source [4,3,48,48,48,96] complex128 at
# [0,0,0,0] as HDF5 (PyQCU worker) and .npy (PyQUDA benchmark), 4.1 GB total.
# Run as a short 1-task job because the login-node short-command budget (120 s)
# is not meant for multi-GB writes.
#
#SBATCH --job-name=kunshan-l48-source
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:30:00
#SBATCH --output=data/tmp/kunshan-bench/l48-source-%j.out

set -uo pipefail
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PY=$(command -v python)
OUT="$REPO/data/tmp/kunshan-bench"
echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
"$PY" -V 2>&1
"$PY" -B "$REPO/refer/huzc/make_point_source.py" \
    --lat 48 48 48 96 --out-dir "$OUT" \
    --name source_point_48x48x48x96_c128
rc=$?
echo "=== make_point_source rc=$rc ==="
ls -l "$OUT/source_point_48x48x48x96_c128.h5" \
      "$OUT/source_point_48x48x48x96_c128.npy" 2>&1
sha256sum "$OUT/source_point_48x48x48x96_c128.h5" \
          "$OUT/source_point_48x48x48x96_c128.npy" 2>&1
exit $rc
