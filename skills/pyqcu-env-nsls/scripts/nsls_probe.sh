#!/bin/bash
# Re-measure every fact this skill records, on a compute node.
#
#   scp skills/pyqcu-env-nsls/scripts/nsls_probe.sh nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/
#   ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
#   source /opt/batch/cli/envs/profile.env
#   cd /home/share/nsls_yangyb && dsub -s nsls_probe.sh
#   EOS
#
# Then read /home/share/nsls_yangyb/nsls_probe.out and compare with
# references/environment-facts.md.  Anything that moved means the skill is stale.
#
# Two rules this script follows and every job script should:
#   1. it writes its Python payload into /home/share, because /tmp is per-node;
#   2. it does not pipe the interesting output through grep - the failure messages are
#      what tell you which layer broke.

#DSUB -n nsls-probe
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=38;mem=48G"
#DSUB -T 900
#DSUB -oo /home/share/nsls_yangyb/nsls_probe.out

SHARE=/home/share/nsls_yangyb
REPO=$SHARE/PyQCU-main
HPCKIT=${HPCKIT:-/work_ssd/software/HPCKit/25.2.1}
CONDA=${CONDA:-/work_ssd/software/soft/tool/anaconda3/2023.3}

echo "=== 1. host"
hostname
uname -m
uname -r
echo "nproc            = $(nproc)"
lscpu | grep -E '^CPU\(s\)|Model name|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA node\(s\)'

echo
echo "=== 2. cpuset this task actually got"
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status

echo
echo "=== 3. NUMA nodes: CPU nodes vs memory-only (HBM) nodes"
python3 - <<'PY'
import pathlib
root = pathlib.Path("/sys/devices/system/node")
cpu_nodes, mem_nodes = [], []
for node in sorted(root.glob("node[0-9]*"), key=lambda p: int(p.name[4:])):
    if not node.name[4:].isdigit():
        continue
    slot = int(node.name[4:])
    cpulist = (node / "cpulist")
    cpus = cpulist.read_text().strip() if cpulist.is_file() else ""
    total = 0
    meminfo = node / "meminfo"
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if "MemTotal" in line:
                total = int(line.split()[3]) // 1024
    (cpu_nodes if cpus else mem_nodes).append((slot, cpus, total))
print(f"CPU nodes   : {len(cpu_nodes)}")
for slot, cpus, mb in cpu_nodes[:4]:
    print(f"  node{slot:<2} cpus={cpus:<12} mem={mb} MB")
print(f"  ... ({len(cpu_nodes)} total)")
print(f"memory-only : {len(mem_nodes)}")
for slot, _, mb in mem_nodes[:4]:
    print(f"  node{slot:<2} cpus=''      mem={mb} MB")
print(f"  ... ({len(mem_nodes)} total)")
if cpu_nodes and mem_nodes:
    offset = mem_nodes[0][0] - cpu_nodes[0][0]
    print(f"first HBM offset = +{offset}")
    try:
        dist = (root / "node0" / "distance").read_text().split()
        print(f"node0 -> node{offset} distance = {dist[offset]}")
    except Exception as error:
        print("distance unavailable:", error)
PY

echo
echo "=== 4. sysctls that change the binding story"
echo "numa_balancing = $(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"
echo "thp_enabled    = $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"

echo
echo "=== 5-8. toolchain, python stack, MPI binding, KUPL binding"
# Do everything in the **same subshell**: HPCKit's setvars.sh must be loaded with `.`, and the
# PATH/LD_LIBRARY_PATH it sets are valid only inside that shell. Write it as one whole block; do not
# expect those variables to propagate back (measured: when split, mpicc reports libopen-pal.so.40 not found).
(
  . "$HPCKIT/setvars.sh" >/dev/null 2>&1
  export PATH="$HPCKIT/hmpi/bisheng/release/hmpi/bin:$CONDA/bin:$PATH"
  export OMPI_MCA_rmaps_base_oversubscribe=1

  echo
  echo "=== 5. toolchain"
  echo "mpirun   : $(command -v mpirun)  ($(mpirun --version 2>&1 | head -1))"
  echo "mpicc    : $(command -v mpicc)"
  echo "cmake    : $(command -v cmake)  ($(cmake --version 2>&1 | head -1))"
  echo "gcc      : $(gcc --version 2>&1 | head -1)"
  echo "python3  : $(command -v python3)  ($(python3 -V 2>&1))"

  echo
  echo "=== 6. Python stack"
  python3 - <<'PYSTACK'
import importlib
for name in ("numpy", "h5py", "mpi4py", "Cython", "pytest", "torch", "psutil"):
    try:
        module = importlib.import_module(name)
        print(f"  {name:9s} {getattr(module, '__version__', '?')}")
    except Exception as error:
        print(f"  {name:9s} MISSING ({type(error).__name__})")
try:
    import h5py
    print(f"  hdf5      {h5py.version.hdf5_version}  mpi={h5py.get_config().mpi}")
except Exception:
    pass
PYSTACK

  echo
  echo "=== 7. MPI binding behaviour (the discriminating test)"
  cat > "$SHARE/nsls_bind_probe.c" <<'CBIND'
#define _GNU_SOURCE
#include <stdio.h>
#include <sched.h>
#include <mpi.h>
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  cpu_set_t set;
  CPU_ZERO(&set);
  sched_getaffinity(0, sizeof(set), &set);
  int count = CPU_COUNT(&set), first = -1, last = -1;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &set)) { if (first < 0) first = cpu; last = cpu; }
  }
  if (rank == 0) printf("ranks=%d\n", size);
  printf("rank %d cpus=%d first=%d last=%d\n", rank, count, first, last);
  MPI_Finalize();
  return 0;
}
CBIND
  if ! mpicc -O0 "$SHARE/nsls_bind_probe.c" -o "$SHARE/nsls_bind_probe"; then
    echo "COMPILE FAILED - the error above is the finding, do not read it as a binding result"
  else
    probe_mpi() {
      echo "-- $1"
      out=$(mpirun -np 2 $2 "$SHARE/nsls_bind_probe" 2>/dev/null | grep -E '^rank|^ranks')
      if [ -z "$out" ]; then
        echo "NO OUTPUT - mpirun produced nothing matching rank lines; report the run above,"
        echo "do not treat an empty section as 'no binding'"
      else
        printf '%s\n' "$out"
      fi
    }
    probe_mpi "--bind-to none (expect every rank to see the whole node)" "--bind-to none"
    probe_mpi "--map-by ppr:1:numa --bind-to numa (expect one NUMA node each)" \
      "--map-by ppr:1:numa --bind-to numa"
  fi

  echo
  echo "=== 8. KUPL topology report (configs A / B / C)"
  # First validate the library itself: binding conclusions hold only when the library matches (trap 21).
  # Fewer than 41 exported symbols means a stale library; any "binding did not take effect" conclusion is a misdiagnosis.
  KUPL_LIB="${PYQCU_KUPL_LIB:-$REPO/cpp/kupl/qcu/libqcu.so}"
  KUPL_LIB=$(readlink -f "$KUPL_LIB" 2>/dev/null || echo "$KUPL_LIB")
  exports=$(nm -D --defined-only "$KUPL_LIB" 2>/dev/null | grep -c ' T ')
  echo "lib       : $KUPL_LIB"
  echo "exports   : $exports (expect 41; fewer means a stale library)"
  if [ "${exports:-0}" -lt 41 ]; then
    echo "SKIP the three configurations: this library predates the current binding,"
    echo "rebuild it first (references/traps.md section 21). A binding verdict from a"
    echo "stale library would be a misdiagnosis."
  elif [ ! -d "$REPO" ]; then
    echo "$REPO not present; skipping"
  else
    cat > "$SHARE/nsls_kupl_probe.py" <<'PYKUPL'
import sys
sys.path.insert(0, "/home/share/nsls_yangyb/PyQCU-main")
import torch
from pyqcu.kupl import qcu
params = torch.zeros(58, dtype=torch.int32)
argv = torch.zeros(8, dtype=torch.float64)
ptrs = torch.zeros(101, dtype=torch.int64)
params[0:4] = torch.tensor([4, 4, 4, 4], dtype=torch.int32)
params[13] = 50
params[14] = 2          # c64; 0 is rejected as "unsupported data type"
qcu.applyInitQcu(ptrs, params, argv)
qcu.applyEndQcu(ptrs, params)
print("INIT_OK")
PYKUPL
    export PYTHONPATH="$REPO:${PYTHONPATH:-}"
    # Each configuration: label | bind-to | env assignments.
    # Do NOT pipe through a narrow grep: an import failure (undefined symbol) does not
    # match the topology pattern and would vanish, leaving an empty section that looks
    # like "no binding" instead of "no library".
    run_config() {
      label="$1"; bindto="$2"; shift 2
      echo "-- $label"
      # Do not swallow the output with a narrow grep: keep the raw output first and trim only if a topology line appears;
      # otherwise print the raw output with filter noise removed, so messages that do not match the expected
      # pattern (ValueError/ImportError, etc.) remain visible (this script once swallowed the ValueError from set_ptrs=100
      # and left empty B/A/C sections).
      raw=$(env KUPL_TOPOLOGY_REPORT=1 OMP_NUM_THREADS=18 "$@" \
        mpirun -np 2 --map-by ppr:1:numa --bind-to "$bindto" \
        python3 "$SHARE/nsls_kupl_probe.py" 2>&1 |
        grep -vE '^\[ROCE\]|^SDMA ERROR')
      if printf '%s\n' "$raw" | grep -q 'PYQCU::KUPL::TOPOLOGY'; then
        printf '%s\n' "$raw" |
          grep -E 'PYQCU::KUPL::TOPOLOGY|cpuset=|INIT_OK|exceeds|memory policy|undefined symbol|AttributeError|ModuleNotFound|ValueError' |
          head -8
      else
        echo "NO TOPOLOGY LINE - raw output (filtered for ROCE/SDMA noise):"
        printf '%s\n' "$raw" | tail -20
      fi
    }
    run_config "B: KUPL_NUMA_BIND=1 + bind-to none" none \
      KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=18
    run_config "A: KUPL_NUMA_BIND=0 + bind-to numa" numa \
      KUPL_NUMA_BIND=0 KUPL_OMP_THREADS=36
    run_config "C: NUMA_BIND=1 + MEMORY_NODE=local+16 policy=bind" none \
      KUPL_NUMA_BIND=1 KUPL_MEMORY_NODE=local+16 \
      KUPL_MEMORY_POLICY=bind KUPL_REQUIRE_MEMORY_BIND=1 KUPL_OMP_THREADS=18
  fi

)
echo "=== 9. scheduler view of this job"
# The job does **not** expose its own job id (measured: env has only CCS_CLI_HOME / DONAU_UI_VERSION
# etc., no DSUB_JOB_ID), so look it up by job name. The name is fixed as nsls-probe in #DSUB -n.
if command -v djob >/dev/null 2>&1; then
  djob -n nsls-probe -l 2>&1 | head -4
  echo "-- detail of the newest one:"
  djob -n nsls-probe -ll 2>&1 |
    grep -E 'jobId|state|execNode|reqAffinity|allocAffinity|timeout|mainStateReasonMsg' |
    head -8
else
  echo "djob not on PATH here; run 'djob -n nsls-probe -ll' from a login node"
fi

echo "=== DONE"
