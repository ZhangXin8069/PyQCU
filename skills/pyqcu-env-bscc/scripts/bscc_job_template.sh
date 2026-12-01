#!/bin/bash
#SBATCH -J PyQCU-TEMPLATE
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --gpus=1
#SBATCH --time=15

# BSCC 单卡作业模板（格式同 ~/sleep.sh）。
# 改两处即可用：上面 -J 的名称，下面 run_payload() 里的命令。
#
# 看门狗语义（默认策略，见 references/job-templates.md §3）：
#   WATCHDOG_HEALTH_SECONDS=300  运行满 5 min 做一次健康性检查（不杀）
#   WATCHDOG_KILL_SECONDS=600    运行满 10 min 留证后强杀，exit 124
# 放宽须有实测依据，并在注释里写明来源。

set -u

# sbatch 继承提交者 shell 环境；旧 PYTHONPATH（如 ~/lib/PyQuda-master 0.3.2）
# 会在计算节点上遮蔽已安装的 PyQUDA 0.10.54。
unset PYTHONPATH
source /home/bingxing2/home/scx8080/configure/lib/bscc-v20261015/env.sh
cd /home/bingxing2/home/scx8080/PyQCU || exit 1

HEALTH_SECONDS=${WATCHDOG_HEALTH_SECONDS:-300}
KILL_SECONDS=${WATCHDOG_KILL_SECONDS:-600}
LOG=${SLURM_JOB_ID:-$$}.payload.log

run_payload() {
    python -u pyqcu/testing/simple/quda_bistabcg.py \
        --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 \
        --tol 1e-6 --max-iter 500 --warmup 0 --repeats 1 \
        --report "${SLURM_JOB_ID:-$$}-r.json"
}

gpu_stats() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw \
                   --format=csv,noheader
    else
        echo "(nvidia-smi 不可用)"
    fi
}

health() {
    echo "=== HEALTH @ ${1}s (pid=$PID) ==="
    if kill -0 "$PID" 2>/dev/null; then
        echo "status=RUNNING"
        ps -o pid,etime,pcpu,pmem,rss,stat,cmd -p "$PID"
        gpu_stats
        echo "log lines: $(wc -l <"$LOG" 2>/dev/null || echo 0)"
        tail -5 "$LOG" 2>/dev/null
    else
        echo "status=EXITED"
    fi
}

dump_and_kill() {
    echo "=== HARD STOP @ ${1}s (pid=$PID) ==="
    echo "--- payload process tree (self + descendants) ---"
    ps -o pid,ppid,etime,pcpu,rss,stat,cmd -p "$PID" 2>/dev/null
    pstree -p "$PID" 2>/dev/null | head -20
    gpu_stats
    echo "--- last 60 log lines ---"
    tail -60 "$LOG" 2>/dev/null
    if command -v py-spy >/dev/null 2>&1; then
        py-spy dump --pid "$PID" || true
    else
        echo "(py-spy 不可用；无栈转储)"
    fi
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
