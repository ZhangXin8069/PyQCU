#!/bin/bash
# Direct solution-vector comparison check: PyQCU vs QUDA on L24 raw point
# source (1 rank, c64 and c128), including QUDA with the QUDA-vs-PyQCU spin
# basis transform (V matrix generated locally as a diagnostic; see the
# 2026-12-15 correction in skills/pyqcu-testing-pyquda/SKILL.md).
#
#SBATCH --job-name=kunshan-sol-compare
#SBATCH --partition=kshdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --time=00:20:00
#SBATCH --output=data/tmp/kunshan-bench/solution-compare-%j.out

set -uo pipefail
ulimit -c 0 2>/dev/null || true
REPO=${PYQCU_ROOT:-/public/home/sunpeng_1/PyQCU}
cd "$REPO" || exit 2
OUT="$REPO/data/tmp/kunshan-bench/solution-compare/L24_r1"
mkdir -p "$OUT"
LIME="${LIME_L24:-/public/home/sunpeng_1/data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime}"
SRC_H5="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.h5"
SRC_NPY="$REPO/data/tmp/kunshan-bench/source_point_24x24x24x64_c128.npy"
WRAP="$REPO/refer/huzc/srun_mpi_wrapper.sh"
# Diagnostic-only historical spin matrix (do NOT use for production runs; see
# skills/pyqcu-testing-pyquda/SKILL.md 2026-12-15 correction).  Generated here
# so no JSON needs to be tracked in the repository.
VJSON="$OUT/quda_spin_basis_V_diagnostic.json"
QUDA_PATH_DEFAULT="${QUDA_PATH:-/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906}"

python3 - "$VJSON" <<'PY'
import json, math, sys
s = [[0, 1, 0, 1], [-1, 0, -1, 0], [0, 1, 0, -1], [-1, 0, 1, 0]]
inv = 1.0 / math.sqrt(2.0)
payload = {
    "V": [[v * inv for v in row] for row in s],
    "name": "quda_spin_basis_V_historical_diagnostic_only",
    "note": "diagnostic only; raw canonical solutions already match (c64 2.60e-6, c128 2.69e-8); applying V gives 0.712/1.414",
}
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(payload, indent=2) + "\n")
PY

source "$HOME/env.sh" >/dev/null 2>&1
pyquda_use_torch >/dev/null 2>&1
PYQCU_PY=$(command -v python)
pyquda_activate >/dev/null 2>&1
PYQUDA_PY="$PYQUDA_VENV/bin/python"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda:${LD_LIBRARY_PATH:-}"
export PYQCU_CUDA_LIB="$REPO/cpp/cuda/qcu/libqcu.so"
export PYQCU_MPI_DEVICE_AWARE=0
export OMP_NUM_THREADS=4

echo "=== host=$(hostname) job=${SLURM_JOB_ID:-unset} ==="
echo "PYQCU_PY=$PYQCU_PY"
echo "PYQUDA_PY=$PYQUDA_PY"
"$PYQCU_PY" -V 2>&1
"$PYQUDA_PY" -V 2>&1
sha256sum "$REPO/cpp/cuda/qcu/libqcu.so" "$QUDA_PATH_DEFAULT/lib/libquda.so" 2>&1
squeue -u "$USER" 2>&1 | head -5

run_qcu() {
    local dtype=$1 tol=$2 out=$3
    echo "=== qcu $dtype -> $out ==="
    QCU_LOG_DIR="$OUT/qcu_${dtype}_logs" "$PYQCU_PY" -B \
        "$REPO/pyqcu/testing/simple/mpi/solve_case.py" \
        --backend cuda --gauge "$LIME" --gauge-direct --gauge-sha256 \
        "$(sha256sum "$LIME" | awk '{print $1}')" \
        --source "$SRC_H5" --source-direct \
        --lat 24 24 24 64 --grid 1 1 1 1 --ranks 1 \
        --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --dtype "$dtype" --atol "$tol" --acceptance-atol "$tol" \
        --max-iter 2000 --warmup 1 --repeat 1 --omp-threads 4 \
        --bind-to none --map-by slot --libqcu default --build-device cuda \
        --mpirun "$WRAP" --report "$out/report.json" --output "$out/solution.h5" \
        --levels 1 --outer bicgstab
    echo "=== qcu $dtype rc=$? ==="
}

run_quda() {
    local dtype=$1 tol=$2 name=$3
    shift 3
    local out="$OUT/quda_${dtype}_${name}"
    mkdir -p "$out"
    echo "=== quda $dtype $name -> $out ==="
    env PYTHONPATH= PYQCU_QUDA_ARRAY_BACKEND=cupy QUDA_ENABLE_TUNING=0 \
        QUDA_PATH="$QUDA_PATH_DEFAULT" \
        LD_LIBRARY_PATH="$QUDA_PATH_DEFAULT/lib:${LD_LIBRARY_PATH:-}" \
        "$WRAP" -np 1 --oversubscribe --bind-to none \
        "$PYQUDA_PY" -B "$REPO/pyqcu/testing/quda/benchmark_quda_lime_mpi.py" \
        --gauge "$LIME" --lat 24 24 24 64 --grid 1 1 1 1 \
        --mass -0.277 --csw 1.160920226 --t-boundary -1 \
        --dtype "$dtype" --tol "$tol" --max-iter 2000 \
        --source "$SRC_NPY" --warmups 1 --repeats 1 --solver bicgstab \
        --report "$out/report.json" --solution-output "$out/solution.npy" "$@"
    echo "=== quda $dtype $name rc=$? ==="
}

for spec in "c64 1e-6" "c128 1e-8"; do
    set -- $spec
    dtype=$1; tol=$2
    mkdir -p "$OUT/qcu_${dtype}" "$OUT/quda_${dtype}_raw" "$OUT/quda_${dtype}_V"
    run_qcu "$dtype" "$tol" "$OUT/qcu_${dtype}"
    run_quda "$dtype" "$tol" raw
    run_quda "$dtype" "$tol" V --spin-transform "$VJSON"
    "$PYQCU_PY" -B "$REPO/refer/huzc/compare_solutions.py" \
        --qcu "$OUT/qcu_${dtype}/solution.h5" \
        --quda "$OUT/quda_${dtype}_raw/solution.npy" \
        --out "$OUT/compare_${dtype}_raw.json" \
        --label "L24 r1 ${dtype}: PyQCU vs QUDA raw (no spin transform)" \
        > "$OUT/compare_${dtype}_raw.log" 2>&1
    "$PYQCU_PY" -B "$REPO/refer/huzc/compare_solutions.py" \
        --qcu "$OUT/qcu_${dtype}/solution.h5" \
        --quda "$OUT/quda_${dtype}_raw/solution.npy" \
        --transform-quda "$VJSON" \
        --out "$OUT/compare_${dtype}_raw_withV.json" \
        --label "L24 r1 ${dtype}: PyQCU vs QUDA raw with V applied offline" \
        > "$OUT/compare_${dtype}_raw_withV.log" 2>&1
    "$PYQCU_PY" -B "$REPO/refer/huzc/compare_solutions.py" \
        --qcu "$OUT/qcu_${dtype}/solution.h5" \
        --quda "$OUT/quda_${dtype}_V/solution.npy" \
        --out "$OUT/compare_${dtype}_V.json" \
        --label "L24 r1 ${dtype}: PyQCU vs QUDA --spin-transform V" \
        > "$OUT/compare_${dtype}_V.log" 2>&1
    echo "--- ${dtype} compare raw ---"; cat "$OUT/compare_${dtype}_raw.log"
    echo "--- ${dtype} compare raw+V ---"; cat "$OUT/compare_${dtype}_raw_withV.log"
    echo "--- ${dtype} compare V ---"; cat "$OUT/compare_${dtype}_V.log"
    python3 - "$OUT" "$dtype" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1]); dtype = sys.argv[2]
for tag in ("raw", "raw_withV", "V"):
    p = out / f"compare_{dtype}_{tag}.json"
    if p.exists():
        d = json.load(open(p)); m = d["metrics"]
        print(dtype, tag, "rel_l2", m["relative_l2"], "rel_max", m["relative_max_abs"],
              "norm_ratio", m["norm_ratio_qcu_over_quda"], "cos", m["cosine"])
for tag in ("raw", "V"):
    p = out / f"quda_{dtype}_{tag}" / "report.json"
    if p.exists():
        r = json.load(open(p)); ph = r.get("phases", {})
        steady = ph.get("steady", {})
        samples = steady.get("samples") or []
        last = samples[-1] if samples else {}
        print(dtype, "quda", tag, "status", r.get("status"), "iters", last.get("iterations_by_rank"),
              "true_res", last.get("true_res_max"), "spin", r.get("input", {}).get("spin_transform"))
p = out / f"qcu_{dtype}" / "report.json"
if p.exists():
    r = json.load(open(p))
    print(dtype, "qcu status", r.get("status"), "iters", r.get("iterations"), "res", r.get("final_true_residual"))
PY
done
echo "=== solution check finished ==="
