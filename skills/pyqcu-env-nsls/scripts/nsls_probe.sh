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
# 全部在**同一个子 shell** 里做：HPCKit 的 setvars.sh 必须用 `.` 载入，而它设的
# PATH/LD_LIBRARY_PATH 只在那个 shell 里有效。把它写成一整块，别指望变量带回来
# （实测：分开做时 mpicc 报 libopen-pal.so.40 找不到）。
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
    echo "-- --bind-to none (expect every rank to see the whole node)"
    mpirun -np 2 --bind-to none "$SHARE/nsls_bind_probe" 2>/dev/null | grep -E '^rank|^ranks'
    echo "-- --map-by ppr:1:numa --bind-to numa (expect one NUMA node each)"
    mpirun -np 2 --map-by ppr:1:numa --bind-to numa "$SHARE/nsls_bind_probe" 2>/dev/null | grep -E '^rank|^ranks'
  fi

  echo
  echo "=== 8. KUPL topology report (configs A / B / C)"
  if [ ! -d "$REPO" ]; then
    echo "$REPO not present; skipping"
  else
    cat > "$SHARE/nsls_kupl_probe.py" <<'PYKUPL'
import sys
sys.path.insert(0, "/home/share/nsls_yangyb/PyQCU-main")
import torch
from pyqcu.kupl import qcu
params = torch.zeros(58, dtype=torch.int32)
argv = torch.zeros(8, dtype=torch.float64)
ptrs = torch.zeros(100, dtype=torch.int64)
params[0:4] = torch.tensor([4, 4, 4, 4], dtype=torch.int32)
params[13] = 50
params[14] = 2          # c64; 0 is rejected as "unsupported data type"
qcu.applyInitQcu(ptrs, params, argv)
qcu.applyEndQcu(ptrs, params)
print("INIT_OK")
PYKUPL
    export PYTHONPATH="$REPO:${PYTHONPATH:-}"
    run_config() {
      local label="$1"; shift
      echo "-- $label"
      env "$@" mpirun -np 2 --map-by ppr:1:numa --bind-to ${BINDTO} \
        python3 "$SHARE/nsls_kupl_probe.py" 2>&1 |
        grep -vE '^\[ROCE\]|^SDMA ERROR' |
        grep -E 'PYQCU::KUPL::TOPOLOGY|cpuset|INIT_OK|exceeds|memory policy|unsupported' |
        head -6
    }
    BINDTO=none run_config "B: KUPL_NUMA_BIND=1, --bind-to none" \
      KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=1 KUPL_OMP_THREADS=18 OMP_NUM_THREADS=18
    BINDTO=numa run_config "A: KUPL_NUMA_BIND=0, --bind-to numa" \
      KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=0 KUPL_OMP_THREADS=18 OMP_NUM_THREADS=18
    BINDTO=none run_config "C: KUPL_NUMA_BIND=1 + MEMORY_NODE=local+16 policy=bind" \
      KUPL_TOPOLOGY_REPORT=1 KUPL_NUMA_BIND=1 KUPL_MEMORY_NODE=local+16 \
      KUPL_MEMORY_POLICY=bind KUPL_OMP_THREADS=18 OMP_NUM_THREADS=18
  fi
)

echo "=== 9. scheduler view of this job"
source /opt/batch/cli/envs/profile.env >/dev/null 2>&1
djob -ll "${DSUB_JOB_ID:-${CCS_JOB_ID:-}}" 2>/dev/null |
  grep -E 'jobId|state|mainStateReasonMsg|reqAffinity|allocAffinity|execNode|timeout' |
  head -12 || echo "job id not exposed in the environment; read it from djob -l"

echo
echo "=== DONE"
