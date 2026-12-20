#!/bin/bash
# ============================================================
# AC9R (xahdtest / Hygon DCU Z100SM / gfx906) job template
#
# Edit two places and it is ready to use:
#   1. the job name in -J above
#   2. the commands in run_payload() below
#
# Watchdog semantics (default policy; see references/job-templates.md §4):
#   WATCHDOG_HEALTH_SECONDS=300  run a health check after 5 min (does not kill)
#   WATCHDOG_KILL_SECONDS=600    capture evidence and force-kill after 10 min, exit 124
# Relaxing these requires measured justification and a note in the comment stating the source.
# ============================================================

#SBATCH --job-name=ac9r-template
#SBATCH --partition=xahdtest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.log
#
# Resource constraints (verified by actual submission errors; do not change):
#   --gres=dcu:1  required; QOS limits each job to at most 1 device, omitting it gets rejected
#   -c not above 8   16 cores reports "node configuration is not available"
#   omit --mem    auto-allocated as DefMemPerCPU=3500MB × core count; requesting more is rejected

set -uo pipefail

# ---- Environment preparation (sbatch does not read .bashrc) ----
. "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate base

# env.sh already includes: DTK 25.04.2 switch, openssl11 prerequisite, QUDA_PATH/PYQUDA_VENV
source "$HOME/env.sh" >/dev/null 2>&1
quda_activate_pyquda

HEALTH_SECONDS=${WATCHDOG_HEALTH_SECONDS:-300}
KILL_SECONDS=${WATCHDOG_KILL_SECONDS:-600}
LOG=${SLURM_JOB_ID:-$$}.payload.log

# ---- Only edit here ----
run_payload() {
    "$PYQUDA_VENV/bin/python" -u -c "
from pyquda import init
init([1,1,1,1], backend='torch', backend_target='hip')
print('>>> PyQUDA + QUDA + DCU OK')
import torch
print('DCU:', torch.cuda.get_device_name(0))
print('sum =', float(torch.ones(4, device='cuda').sum()))
"
}

# ---- Watchdog ----
dcu_stats() {
    if command -v rocm-smi >/dev/null 2>&1; then
        rocm-smi --showuse 2>&1 | head -12
    else
        echo "(rocm-smi 不可用)"
    fi
}

health() {
    echo "=== HEALTH @ ${1}s (pid=$PID) ==="
    if kill -0 "$PID" 2>/dev/null; then
        echo "status=RUNNING"
        ps -o pid,etime,pcpu,pmem,rss,stat,cmd -p "$PID"
        dcu_stats
        echo "log lines: $(wc -l <"$LOG" 2>/dev/null || echo 0)"
        tail -5 "$LOG" 2>/dev/null
    else
        echo "status=EXITED"
    fi
}

dump_and_kill() {
    echo "=== HARD STOP @ ${1}s (pid=$PID) ==="
    echo "--- payload process tree ---"
    ps -o pid,ppid,etime,pcpu,rss,stat,cmd -p "$PID" 2>/dev/null
    pstree -p "$PID" 2>/dev/null | head -20
    dcu_stats
    echo "--- last 60 log lines ---"
    tail -60 "$LOG" 2>/dev/null
    kill -TERM "$PID" 2>/dev/null
    sleep 10
    kill -KILL "$PID" 2>/dev/null
    echo "status=KILLED_BY_WATCHDOG"
}

run_payload >"$LOG" 2>&1 &
PID=$!

START=$(date +%s)
HEALTH_DONE=0
while kill -0 "$PID" 2>/dev/null; do
    NOW=$(( $(date +%s) - START ))
    if [ "$HEALTH_DONE" -eq 0 ] && [ "$NOW" -ge "$HEALTH_SECONDS" ]; then
        health "$NOW"
        HEALTH_DONE=1
    fi
    if [ "$NOW" -ge "$KILL_SECONDS" ]; then
        dump_and_kill "$NOW"
        wait "$PID" 2>/dev/null
        echo "WATCHDOG_EXIT=124"
        exit 124
    fi
    sleep 10
done

wait "$PID"
RC=$?
echo "payload exit=$RC elapsed=$(( $(date +%s) - START ))s"
cat "$LOG"
exit "$RC"
