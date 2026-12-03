#DSUB -n nsfeat
#DSUB -q q_hpcapp
#DSUB -N 1
#DSUB -rpn 1
#DSUB -R "cpu=38;mem=48G"
#DSUB -T 1800
#DSUB -oo /home/share/nsls_yangyb/feat.out
# Correctness of stout / laplace / boundary phase / MRHS on a compute node.
#
# The login node cannot be used: importing torch there fails with
#   ImportError: /usr/lib64/libstdc++.so.6: version `GLIBCXX_3.4.29' not found
# which is the same finding recorded in pyqcu/test/units.py. Every case here needs the
# compute node's library set.
echo "=== HOST $(hostname) nproc=$(nproc) ==="
HPCKIT=/work_ssd/software/HPCKit/25.2.1
CONDA=/work_ssd/software/soft/tool/anaconda3/2023.3
REPO=/home/share/nsls_yangyb/PyQCU-main
SHARE=/home/share/nsls_yangyb
(
  . "$HPCKIT/setvars.sh" >/dev/null 2>&1
  export PATH="$HPCKIT/hmpi/bisheng/release/hmpi/bin:$CONDA/bin:$PATH"
  export OMPI_MCA_rmaps_base_oversubscribe=1
  export PYQCU_KUPL_LIB="$REPO/cpp/kupl/qcu/build-nsls-verify/libqcu.so"
  export PYTHONPATH="$REPO:${PYTHONPATH:-}"
  unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY
  # import torch needs GLIBCXX_3.4.29, which only the conda libstdc++ has. Without this
  # the loader falls back to /usr/lib64/libstdc++.so.6 (GLIBCXX_3.4.28) and torch fails
  # with "version `GLIBCXX_3.4.29' not found" - on the compute node too, not just the
  # login node.
  export LD_LIBRARY_PATH="$CONDA/lib:${LD_LIBRARY_PATH:-}"

  echo "lib     : $PYQCU_KUPL_LIB"
  echo "exports : $(nm -D --defined-only "$PYQCU_KUPL_LIB" | grep -c ' T ') (expect 41)"
  echo "sha256  : $(sha256sum "$PYQCU_KUPL_LIB" | cut -d' ' -f1)"
  echo
  python3 "$SHARE/nsls_feature_correctness.py" --rapi "$PYQCU_KUPL_LIB" --python "$REPO" \
    --lat 4 4 4 4 --only stout,laplace,mhrs
  echo
  echo "########## boundary phase (spawns one child per phase)"
  python3 "$SHARE/nsls_feature_correctness.py" --rapi "$PYQCU_KUPL_LIB" --python "$REPO" \
    --lat 4 4 4 4 --only boundary
)
echo "=== DONE ==="
