#!/bin/bash
# Does the binding configuration change the PRODUCTION path, or only the probe?
#
#   scp skills/pyqcu-env-nsls/scripts/nsls_binding_bench.sh \
#       nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/
#   ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
#   source /opt/batch/cli/envs/profile.env
#   cd /home/share/nsls_yangyb && dsub -s nsls_binding_bench.sh
#   EOS
#
# Four rules this script follows, each learned by getting it wrong first:
#   1. inputs are prepared ONCE in a single process - prepare_gauge/prepare_source have
#      no rank guard, so N ranks writing the same file fail on the h5py lock
#      ("BlockingIOError: unable to lock file, errno = 11");
#   2. the driver is launched ONCE - solve_case.py runs its own mpirun, so wrapping it
#      gives "mpirun does not support recursive calls";
#   3. the library is checked for 41 exported symbols before anything is measured;
#   4. the lattice is bounded by the shipped LIME (24^3x64), so L32 is refused by
#      prepare_case.py rather than measured.
#
# What it cannot express: solve_case.py's kupl_command hardcodes `--bind-to none`
# (_runner.py:220), so configuration A (scheduler binding) needs kupl_multigrid.py
# called directly. That is a separate comparison, deliberately not mixed in here.

#DSUB -n nsbindperf
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=76;mem=120G"
#DSUB -T 2400
#DSUB -oo /home/share/nsls_yangyb/bindperf.out
# Does the binding configuration change the PRODUCTION path, or only the probe?
#
# Same solve, same gauge, same source, three binding configurations, back to back in
# one allocation. Iteration count and the independent true residual are the
# machine-independent judgement; wall clock is reported per configuration with the
# thread count spelled out, because that is what a reader needs to compare anything.
echo "=== HOST $(hostname) nproc=$(nproc) ==="
grep Cpus_allowed_list /proc/self/status

HPCKIT=/work_ssd/software/HPCKit/25.2.1
CONDA=/work_ssd/software/soft/tool/anaconda3/2023.3
REPO=/home/share/nsls_yangyb/PyQCU-main
SHARE=/home/share/nsls_yangyb
OUT=$SHARE/bind_bench

(
  . "$HPCKIT/setvars.sh" >/dev/null 2>&1
  export PATH="$HPCKIT/hmpi/bisheng/release/hmpi/bin:$CONDA/bin:$PATH"
  export OMPI_MCA_rmaps_base_oversubscribe=1
  cd "$REPO" || exit 4
  export PYQCU_KUPL_LIB="$REPO/cpp/kupl/qcu/build-nsls-verify/libqcu.so"
  export PYTHONPATH="$REPO:${PYTHONPATH:-}"
  unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY

  echo "lib       : $PYQCU_KUPL_LIB"
  echo "exports   : $(nm -D --defined-only "$PYQCU_KUPL_LIB" | grep -c ' T ') (expect 41)"
  if [ "$(nm -D --defined-only "$PYQCU_KUPL_LIB" | grep -c ' T ')" -lt 41 ]; then
    echo "REFUSING to measure: stale library, see references/traps.md section 21"
    exit 5
  fi

  rm -rf "$OUT"; mkdir -p "$OUT"

  # prepare_gauge/prepare_source have no rank guard: N ranks write the same input concurrently,
  # and an 8-rank measured run failed on the h5py file lock
  #   BlockingIOError: Unable to create file (unable to lock file, errno = 11)
  # so generate inputs first in a **single process**; each arm only reads them.
  echo "-- preparing inputs once, single process"
  python3 pyqcu/testing/simple/prepare_case.py \
    --lat 24 24 24 24 --out-dir "$OUT/inputs" --seed 42 2>&1 | tail -3
  GAUGE=$(ls "$OUT"/inputs/*gauge*.h5 2>/dev/null | head -1)
  SOURCE=$(ls "$OUT"/inputs/*source*.h5 2>/dev/null | head -1)
  echo "gauge  : $GAUGE"
  echo "source : $SOURCE"
  if [ -z "$GAUGE" ] || [ -z "$SOURCE" ]; then
    echo "REFUSING: inputs were not prepared; a multi-rank run would hit the h5py"
    echo "file lock instead of measuring anything"
    ls -l "$OUT/inputs" 2>/dev/null | head
    exit 6
  fi

  # 4^3 x 8 per rank at 8 ranks is too small to say anything; L16 keeps the run short
  # while still exercising halo exchange on a 2x2x2x1 grid.
  # L16 solve takes only 0.15 s, so wall clock is dominated by startup cost; L32 lets dslash really dominate.
  LAT="24 24 24 24"
  RANKS=8
  THREADS=9          # 8 ranks over 16 NUMA nodes -> each rank gets a whole 37-CPU node
  GRID="2 2 2 1"

  run_arm() {
    label="$1"; shift
    echo
    echo "########## $label"
    arm="$OUT/$label"
    mkdir -p "$arm"
    # solve_case.py launches MPI itself (it builds kupl_command from --kupl-ranks/--kupl-grid).
    # Wrapping another mpirun outside yields "mpirun does not support recursive calls" -- this is
    # a direct consequence of skill hard constraint #3 (one job = one task = the whole driver); do not repeat it.
    env "$@" \
      python3 pyqcu/testing/simple/solve_case.py \
        --backend kupl --lat $LAT --kupl-ranks $RANKS --kupl-threads $THREADS \
        --kupl-grid $GRID --gauge "$GAUGE" --source "$SOURCE" \
        --out-dir "$arm" \
        --report "$arm/report.json" 2>&1 |
      grep -vE '^\[ROCE\]|^SDMA ERROR' |
      grep -E 'PYQCU::KUPL::TOPOLOGY|cpuset=|iterations|final_true_residual|status|recursive|Error|error|exceeds' |
      head -14
    echo "-- report:"
    if [ -f "$arm/report.json" ]; then
      python3 - "$arm/report.json" <<'PYREPORT'
import json, sys
d = json.load(open(sys.argv[1]))
m = d.get("metrics", d)
keys = ("status", "iterations", "wall_seconds", "final_true_residual",
        "converged", "mpi_size", "local_lattice", "grid")
print("   " + "  ".join(f"{k}={m.get(k)}" for k in keys if k in m))
PYREPORT
    else
      echo "   (no report.json)"
    fi
  }

  # solve_case.py's kupl_command hardcodes mpirun --bind-to none (_runner.py:220),
  # so this entry point can express only "in-library binding" and "no binding". Configuration A (scheduler binding) must bypass it
  # and call kupl_multigrid.py directly -- that is a separate path and is not mixed into this batch.
  run_arm "B_library_bind" KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=1 \
    KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS
  run_arm "C_hbm_bind" KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=1 \
    KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind KUPL_REQUIRE_MEMORY_BIND=1 \
    KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS
  run_arm "D_unbound_control" KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=0 \
    KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS
  run_arm "E_unbound_1thread" KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=0 \
    KUPL_OMP_THREADS=1 OMP_NUM_THREADS=1
  # Second round: a single sample cannot support a conclusion (skill §5)
  run_arm "B2_library_bind" KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=1 \
    KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS
  run_arm "D2_unbound_control" KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=0 \
    KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS

  echo
  echo "=== SUMMARY (iteration count and residual are the comparable columns)"
  for arm in "$OUT"/*/report.json; do
    [ -f "$arm" ] || continue
    python3 - "$arm" <<'PYSUM'
import json, sys
path = sys.argv[1]
d = json.load(open(path))
m = d.get("metrics", d)
print("%-22s status=%-5s it=%-4s wall=%-8.4f true_res=%-12.4g converged=%s" % (
    path.split("/")[-2], m.get("status"), m.get("iterations"),
    float(m.get("wall_seconds") or 0), float(m.get("final_true_residual") or 0),
    m.get("converged")))
PYSUM
  done
)
echo "=== DONE ==="
