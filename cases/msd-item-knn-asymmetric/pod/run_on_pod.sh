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
#
# POSTHOC=1 runs only the post hoc parts approved after the verified pass (fresh pod, no status files needed). Estimates
# for 32 vCPU of an AMD EPYC 4564P class CPU and 124 GB, from the first pod run and a local per-row benchmark of
# `implicit` (Zen 4, 32 MB L3):
#   cost4                   --method-only at 4 threads, download and cache build included   40 to 70 min
#   ials_xl_tune            iALS at 512 factors, 7 to 11 fits on the validation users       20 to 40 min
#   ials_xl_f2048_s<seed>   seeds 2012, 2013, 2014: fit, validation, all 100,000 test users 17 to 30 min each
#   ials_xl_report_2048     paired IS minus iALS on all test users                           1 to 2 min
#   ials_xl_f4096_s<seed>   XL4096_SEEDS (default 2012 2013 2014), XL4096_TIMEOUT (4h)        2 to 8 h each
#   ials_xl_report          the same with 4,096 factors                                      1 to 2 min
# STAGE 2 (4,096 factors, one seed): push the stage 1 results/ and the stage 1 status files except ials_xl_report.done
# (data/pod_push_xl4096 holds them), then
#   POSTHOC=1 XL4096_SEEDS=2012 XL4096_TIMEOUT=6h TAG=_xl4096 bash pod/run_on_pod.sh
# cost4, the tuning, the three 2048 fits and their report are skipped by their status files; fetch, the 4,096 fit and a
# new report run; the archive is $WORKSPACE/msd-item-knn-asymmetric_out_xl4096.tgz (out/, results/, data/cache/ap).
# At 4,096 factors the order-4,096 Gram matrix (64 MB) leaves the 32 MB L3, and the local benchmark slowed 8.8 times
# from 2,048 to 4,096 factors against 3.5 times per doubling below; when the first 4,096 seed fails, the others are
# skipped. Peak RAM under 40 GB (4,096 factors: training-user factors 16.7 GB, item factors 6.3 GB); disk under 5 GB.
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

if [ "${POSTHOC:-0}" = 1 ]; then
  run_part cost4 3h 4 $PY.run --method-only  # alone on the pod; the rubric's laptop stand-in
  run_part ials_xl_tune 3h "$NT" $PY.posthoc tune
  for s in 2012 2013 2014; do
    run_part "ials_xl_f2048_s$s" 3h "$NT" $PY.posthoc fit 2048 "$s"
  done
  run_part ials_xl_report_2048 1h "$NT" $PY.posthoc report
  run_part fetch 1h "$NT" $PY.fetch  # a fresh pod has no zips; cost4 fetched them in stage 1
  for s in ${XL4096_SEEDS-2012 2013 2014}; do
    run_part "ials_xl_f4096_s$s" "${XL4096_TIMEOUT:-4h}" "$NT" $PY.posthoc fit 4096 "$s"
    [ -f "$OUT/status/ials_xl_f4096_s$s.failed" ] && break
  done
  run_part ials_xl_report 1h "$NT" $PY.posthoc report
elif [ "${SMOKE:-0}" = 1 ]; then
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
# data/cache/ap holds the per-user vectors the paired intervals need (a few MB)
tar czf "$WORKSPACE/${SLUG}_out${TAG:-}.tgz" "$OUT" results $([ -d data/cache/ap ] && echo data/cache/ap)
echo "archive $WORKSPACE/${SLUG}_out${TAG:-}.tgz"
exit 0
