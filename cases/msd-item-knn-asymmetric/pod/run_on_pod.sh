#!/usr/bin/env bash
# Long parts of the msd-item-knn-asymmetric reproduction on a Linux CPU pod (16 vCPU, 64 GB, Ubuntu 24.04).
#
#   cd cases/msd-item-knn-asymmetric && bash pod/run_on_pod.sh
#
# Needs results/metrics.json from the local run (validation steps already done there are skipped).
# Each part runs under its own timeout and writes out/status/<part>.done (seconds) or .failed; rerunning the script
# skips finished parts. Everything ends in $WORKSPACE/msd-item-knn-asymmetric_out.tgz (out/ and results/).
# SMOKE=1 runs only fetch, two quick test files and a deliberately failing part (local dry run of this logic).
# COST4=1 adds --method-only at 4 threads (the rubric's laptop stand-in); with the other parts' status files present,
# only that part runs.
set -u
cd "$(dirname "$0")/.."
SLUG=msd-item-knn-asymmetric
WORKSPACE=${WORKSPACE:-/workspace}
OUT=out
mkdir -p "$OUT/status" "$OUT/logs" "$WORKSPACE"
export PATH="${HOME:-/root}/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen || exit 1
NT=$(nproc)
PY="uv run --frozen python -m msd_item_knn_asymmetric"

run_part() {  # name timeout threads command...
  local name=$1 t=$2 th=$3
  shift 3
  if [ -f "$OUT/status/$name.done" ]; then echo "skip $name (done)"; return; fi
  rm -f "$OUT/status/$name.failed"
  echo "start $name $(date -u +%FT%TZ) threads=$th timeout=$t" | tee -a "$OUT/progress.log"
  local s rc e
  s=$(date +%s)
  NUMBA_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th OMP_NUM_THREADS=$th timeout "$t" "$@" > "$OUT/logs/$name.log" 2>&1
  rc=$?
  e=$(( $(date +%s) - s ))
  if [ $rc -eq 0 ]; then echo "$e" > "$OUT/status/$name.done"; else echo "rc=$rc after ${e}s" > "$OUT/status/$name.failed"; fi
  echo "end $name rc=$rc ${e}s" | tee -a "$OUT/progress.log"
}

if [ "${SMOKE:-0}" = 1 ]; then
  run_part fetch 1h "$NT" $PY.fetch
  run_part tests_quick 30m "$NT" uv run --frozen pytest -q tests/test_metrics_aggregate.py tests/test_baselines.py
  run_part must_fail 1m 1 false
else
  run_part fetch 2h "$NT" $PY.fetch
  run_part tests 1h "$NT" uv run --frozen pytest -q
  run_part val 4h "$NT" $PY.run --part val
  run_part e1 3h "$NT" $PY.run --part e1
  run_part e2 4h "$NT" $PY.run --part e2
  run_part calib 3h "$NT" $PY.run --part calib
  run_part ease41k 3h "$NT" $PY.run --part ease41k
  run_part ials_large 8h "$NT" $PY.run --part ials_large
  run_part e3 8h "$NT" $PY.run --part e3
  run_part method_only 4h 8 $PY.run --method-only  # COST is defined on 8 cores
  if [ "${COST4:-0}" = 1 ]; then run_part method_only_threads4 4h 4 $PY.run --method-only; fi  # rubric's laptop stand-in
  for a in A2 A3 A4a A5 A7 A8 A9 A10; do
    run_part "$a" 4h "$NT" $PY.ablations --only "$a"
  done
fi
tar czf "$WORKSPACE/${SLUG}_out.tgz" "$OUT" results
echo "archive $WORKSPACE/${SLUG}_out.tgz"
exit 0
