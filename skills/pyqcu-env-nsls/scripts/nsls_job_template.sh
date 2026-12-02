#!/bin/bash
# NSLS 作业骨架。复制后改三处：作业名、资源块、run_payload()。
#
#   scp skills/pyqcu-env-nsls/scripts/nsls_job_template.sh \
#       nsls_yangyb@10.44.9.4:/home/share/nsls_yangyb/run.sh
#   ssh nsls_yangyb@10.44.9.4 'bash -ls' <<'EOS'
#   source /opt/batch/cli/envs/profile.env
#   cd /home/share/nsls_yangyb && dsub -s run.sh
#   EOS
#
# 提交后核对实际落点（-nl 只是偏好）：
#   djob -ll <id> | grep -E 'state|execNode|reqAffinity|mainStateReasonMsg'

#DSUB -n pyqcu-run
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=38;mem=48G"
#DSUB -T 900
#DSUB -oo /home/share/nsls_yangyb/run.out

# set -u 刻意不开：HPCKit 的 setvars.sh 用了未绑定数组（line 130
# comp_names[$comp_name]），在 set -u 下会直接 unbound variable 退出（实测）。
# set -e 也不开：KUPL 抛错时要留下日志并以非零码退出，而不是静默停在第一行。

SHARE=/home/share/nsls_yangyb
REPO=$SHARE/PyQCU-main
HPCKIT=${HPCKIT:-/work_ssd/software/HPCKit/25.2.1}
CONDA=${CONDA:-/work_ssd/software/soft/tool/anaconda3/2023.3}

echo "=== host $(hostname), nproc $(nproc), task $(date -Is)"
grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status

# 1) 工具链。不 source 就没有 mpirun、cmake 会报 Could not find CMAKE_ROOT。
source "$HPCKIT/setvars.sh"
export PATH="$HPCKIT/hmpi/bisheng/release/hmpi/bin:$CONDA/bin:$PATH"
export OMPI_MCA_rmaps_base_oversubscribe=1

# 2) 仓库环境。cd 进去再 source，否则 PYQCU_ROOT 指向别处。
cd "$REPO" || { echo "ERROR: $REPO missing"; exit 4; }
source ./env.sh

# 3) 清掉从登录节点继承的绑定变量：KUPL_NUMA_BIND=1 与它们互斥。
unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY

# 4) 绑定：三种配置选一种，判据见 references/node-binding.md §3.1。
#    A 调度器已给 NUMA cpuset：  KUPL_NUMA_BIND=0       + --bind-to numa
#    B 库内绑定（默认）        ：  KUPL_NUMA_BIND=1       + --bind-to none
#    C HBM 片上内存            ：  B + KUPL_MEMORY_NODE=local+16 KUPL_MEMORY_POLICY=bind
#    只写 --map-by 不写 --bind-to 等于没绑（实测）。
# `python -m pyqcu --selftest` 只在单 rank 下有信息量（多 rank 时 kupl/cuda 两层
# 直接 SKIP，实测 `native self-test requires one MPI rank, got size=2`）。
# 要跑多 rank 的求解，把 RANKS 调上去，并把 payload 换成自己的驱动。
RANKS=1
THREADS=18
RANKS_PER_NUMA=1

run_payload() {
  # RANKS=1 时 NUMA_BIND=1 的切片只有约 2 个 CPU，会被拒（见 references/traps.md §15），
  # 所以单 rank 走 KUPL_NUMA_BIND=0。
  KUPL_TOPOLOGY_REPORT=1 \
  KUPL_NUMA_BIND=$([ "$RANKS" -gt 1 ] && echo 1 || echo 0) \
  KUPL_OMP_THREADS=$THREADS OMP_NUM_THREADS=$THREADS \
  mpirun -np $RANKS \
    --map-by ppr:$RANKS_PER_NUMA:numa \
    --bind-to none \
    "$CONDA/bin/python3" -m pyqcu --selftest
  # payload 换成别的时保持同样的 mpirun 形状：一个 dsub 作业 = 一个 task = 整个驱动，
  # 外层不要再包 mpirun（递归 MPI 会直接失败）。
  # 提示：`python -m pyqcu.test --quick` 在 2 rank 下会因 native 行失败而 RC=1（2 rank
  # 不是它的目标形态）；要跑它就用 RANKS=1 并配 KUPL_NUMA_BIND=0，或改用
  # pyqcu.test 的 --mode full 台账。
}

run_payload
rc=$?
echo "RC=$rc"
exit $rc
