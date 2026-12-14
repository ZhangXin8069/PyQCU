#!/bin/bash
ulimit -c 0 2>/dev/null || true
# Translate the OpenMPI-style command built by solve_case.py into a Slurm
# srun step, so every rank gets its own cpuset.
#
# Why this exists (Kunshan, 2026-12-14): a batch script launched by sbatch is
# one Slurm task.  Its own cpuset can be a single CPU, and an inner
# ``mpirun -np 4`` inherits that cpuset; all four PyQCU ranks then report
# ``affinity_cpus=[0]`` and the pinned-host halo path runs ~28x slower than
# on AC9R.  ``srun --ntasks=4 --cpus-per-task=4`` creates four separate task
# cpusets and restores the expected binding.
#
# The wrapper accepts the subset of mpirun flags that solve_case.py emits and
# drops the OpenMPI binding flags; srun owns placement.
set -euo pipefail

n=1
args=()
while [ $# -gt 0 ]; do
    case "$1" in
        -np|-n)
            n="$2"
            shift 2
            ;;
        --oversubscribe|--allow-run-as-root)
            shift
            ;;
        --bind-to|--map-by)
            shift 2
            ;;
        --)
            shift
            args+=("$@")
            break
            ;;
        *)
            args+=("$1")
            shift
            ;;
    esac
done
cpus="${SLURM_CPUS_PER_TASK:-1}"
exec srun --mpi=pmix --ntasks="$n" --cpus-per-task="$cpus" --cpu-bind=cores ${args[@]+"${args[@]}"}
