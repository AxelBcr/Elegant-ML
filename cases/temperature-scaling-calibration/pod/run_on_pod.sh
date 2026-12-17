#!/usr/bin/env bash
# Runs the long parts of the case on a rented CPU pod (Ubuntu 24.04): uv, frozen sync, fetch, then each part under
# its own timeout with a status file; a rerun skips parts already done, and the base part and ablation 1 resume
# from their saved stages. Ends with the archive of out/ and results/.
#
#   bash pod/run_on_pod.sh                      # on the pod, from anywhere
#   PARTS="fetch smoke" OUT_TGZ=data/smoke/out.tgz JOBS=2 bash pod/run_on_pod.sh   # local dry run
set -u
cd "$(dirname "$0")/.."

JOBS="${JOBS:-16}"
PARTS="${PARTS:-fetch pytest base analyse testboot abl6 abl4 abl1}"
OUT_TGZ="${OUT_TGZ:-/workspace/temperature-scaling-calibration_out.tgz}"
mkdir -p out/status out/logs
# The pod shows 128 CPUs but has a 16-vCPU quota; without these, BLAS and torch start one thread per visible CPU.
export OMP_NUM_THREADS="$JOBS" MKL_NUM_THREADS="$JOBS" OPENBLAS_NUM_THREADS="$JOBS"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/0.11.8/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --frozen > out/logs/uv_sync.log 2>&1 || { echo "uv sync failed" > out/status/uv_sync.failed; }

{ date -u; uname -a; nproc; lscpu 2>/dev/null; free -g 2>/dev/null; echo "JOBS=$JOBS"; } > out/hardware.txt

run_part() {
  local name=$1 limit=$2
  shift 2
  if [ -f "out/status/$name.done" ]; then
    echo "skip $name (done)"
    return 0
  fi
  echo "run $name (timeout ${limit}s)"
  local t0 t1 rc
  t0=$(date +%s)
  timeout "$limit" "$@" >> "out/logs/$name.log" 2>&1
  rc=$?
  t1=$(date +%s)
  if [ "$rc" -eq 0 ]; then
    echo "wall_seconds $((t1 - t0)) jobs $JOBS" > "out/status/$name.done"
    rm -f "out/status/$name.failed"
  else
    echo "exit $rc after $((t1 - t0)) s" > "out/status/$name.failed"
  fi
  printf '%s\t%s\t%s\n' "$name" "$rc" "$((t1 - t0))" >> out/times.tsv
}

RUN="uv run python -u -W ignore::RuntimeWarning -m temperature_scaling_calibration"
for part in $PARTS; do
  case "$part" in
    fetch)  run_part fetch 7200 $RUN.fetch ;;
    pytest) run_part pytest 1800 uv run pytest -q ;;
    base)   run_part base 10800 $RUN.run --part base --jobs "$JOBS" ;;
    analyse) run_part analyse 1800 $RUN.run --part analyse ;;
    testboot) run_part testboot 1800 $RUN.run --part testboot --jobs "$JOBS" ;;
    abl6)   run_part abl6 1800 $RUN.run --part abl6 --jobs "$JOBS" ;;
    abl4)   run_part abl4 5400 $RUN.run --part abl4 --jobs "$JOBS" ;;
    abl1)   run_part abl1 10800 $RUN.run --part abl1 --jobs "$JOBS" ;;
    smoke)  run_part smoke 1800 $RUN.run --part abl1 --nets c10_resnet110 --sizes 250 --draws 2 --jobs "$JOBS" ;;
    *)      echo "unknown part $part" ;;
  esac
done

mkdir -p "$(dirname "$OUT_TGZ")"
# The base cache (about 5 MB) lets results/ be rebuilt with `run --part analyse` without refitting.
CACHES=$(ls data/cache/base_results.npz data/cache/base_meta.json data/cache/abl1_stage/tuned.json 2>/dev/null)
tar czf "$OUT_TGZ" out results $CACHES
echo "archive: $OUT_TGZ"
exit 0
