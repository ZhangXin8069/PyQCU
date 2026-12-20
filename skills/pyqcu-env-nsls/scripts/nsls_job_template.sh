#!/bin/bash
# NSLS job skeleton. Copy and edit three things: job name, resource block, run_payload().
#
#   scp skills/pyqcu-env-nsls/scripts/nsls_job_template.sh \
#       nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/run.sh
#   ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
#   source /opt/batch/cli/envs/profile.env
#   cd /home/share/nsls_yangyb && dsub -s run.sh
#   EOS
#
# After submission, verify the actual placement (-nl is only a preference):
#   djob -ll <id> | grep -E 'state|execNode|reqAffinity|mainStateReasonMsg'

#DSUB -n pyqcu-run
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=38;mem=48G"
#DSUB -T 900
#DSUB -oo /home/share/nsls_yangyb/run.out

# Deliberately leave set -u off: HPCKit's setvars.sh uses an unbound array (line 130
# comp_names[$comp_name]), which under set -u exits immediately with unbound variable (measured).
# Also leave set -e off: when KUPL raises an error, keep the log and exit non-zero rather than
# silently stopping at the first line.

SHARE=/home/share/nsls_yangyb
REPO=$SHARE/PyQCU-main
HPCKIT=${HPCKIT:-/work_ssd/software/HPCKit/25.2.1}
CONDA=${CONDA:-/work_ssd/software/soft/tool/anaconda3/2023.3}

echo "=== host $(hostname), nproc $(nproc), task $(date -Is)"
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status

# 1) Toolchain. Without sourcing this there is no mpirun, and cmake reports Could not find CMAKE_ROOT.
source "$HPCKIT/setvars.sh"
export PATH="$HPCKIT/hmpi/bisheng/release/hmpi/bin:$CONDA/bin:$PATH"
export OMPI_MCA_rmaps_base_oversubscribe=1

# 2) Repository environment. cd in before sourcing; otherwise PYQCU_ROOT points elsewhere.
cd "$REPO" || { echo "ERROR: $REPO missing"; exit 4; }
source ./env.sh

# 3) Clear binding variables inherited from the login node: KUPL_NUMA_BIND=1 is mutually exclusive with them.
unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY

# 4) Binding: choose one of the three configurations; criteria in references/node-binding.md §3.1.
#    A Scheduler provides a NUMA cpuset: KUPL_NUMA_BIND=0       + --bind-to numa
#    B In-library binding (default):    KUPL_NUMA_BIND=1       + --bind-to none
#    C HBM on-package memory:           B + KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind
#    Specifying only --map-by without --bind-to is equivalent to no binding (measured).
# `python -m pyqcu --selftest` is informative only at a single rank (with multiple ranks both kupl/cuda layers
# are skipped outright; measured: `native self-test requires one MPI rank, got size=2`).
# To run a multi-rank solve, increase RANKS and replace the payload with your own driver.
RANKS=1
THREADS=18
RANKS_PER_NUMA=1

run_payload() {
  # With RANKS=1, NUMA_BIND=1 yields a slice of only about 2 CPUs and is rejected (see references/traps.md §15),
  # so single-rank runs use KUPL_NUMA_BIND=0.
  KUPL_TOPOLOGY_REPORT=1 \
  KUPL_NUMA_BIND=$([ "$RANKS" -gt 1 ] && echo 1 || echo 0) \
  KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS \
  mpirun -np $RANKS \
    --map-by ppr:$RANKS_PER_NUMA:numa \
    --bind-to none \
    "$CONDA/bin/python3" -m pyqcu --selftest
  # When replacing the payload with something else, keep the same mpirun shape: one dsub job = one task = the whole driver;
  # do not wrap mpirun again outside (recursive MPI fails immediately).
  # Note: `python -m pyqcu.test --quick` fails with RC=1 under 2 ranks due to native rows (2 ranks
  # are not its target configuration); to run it use RANKS=1 with KUPL_NUMA_BIND=0, or use
  # pyqcu.test's --mode full ledger.
}

run_payload
rc=$?
echo "RC=$rc"
exit $rc
