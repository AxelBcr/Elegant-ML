#!/usr/bin/env bash
# Runs the case's long parts on a rented CPU pod (Ubuntu 24.04), resumable: a part with out/status/<part>.done is
# skipped. Env: PARTS (space-separated subset), SOCCER_THREADS (default 4, the laptop-like count used for timings),
# OUT_TGZ (default /workspace/soccer-elo-ordered-logit_out.tgz).
set -u
cd "$(dirname "$0")/.."
export SOCCER_THREADS="${SOCCER_THREADS:-4}"
OUT_TGZ="${OUT_TGZ:-/workspace/soccer-elo-ordered-logit_out.tgz}"
mkdir -p out/status out/logs results

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --frozen || { echo "uv sync failed" > out/status/setup.failed; exit 1; }
uv run python -m soccer_elo_ordered_logit.fetch > out/logs/fetch.log 2>&1 || {
  echo "fetch failed" > out/status/setup.failed; tail -5 out/logs/fetch.log; exit 1; }

declare -A CMD=(
  [base]="python -m soccer_elo_ordered_logit.run --part base"
  [e2sens]="python -m soccer_elo_ordered_logit.run --part e2sens"
  [tests_quick]="pytest -q tests/test_core.py -k rps_examples"
)
declare -A LIMIT=([base]=10800 [e2sens]=10800 [tests_quick]=600)
for a in A0 A2 A3 A4 A5 A6 A7 A10 A11 PARAMS A9 A1 A8; do
  CMD[$a]="python -m soccer_elo_ordered_logit.ablations --only $a"
  LIMIT[$a]=7200
done
PARTS="${PARTS:-base e2sens A0 A2 A3 A4 A5 A6 A7 A10 A11 PARAMS A9 A1 A8}"

for p in $PARTS; do
  if [ -f "out/status/$p.done" ]; then echo "skip $p (done)"; continue; fi
  rm -f "out/status/$p.failed"
  echo "start $p $(date -u +%FT%TZ)"
  start=$(date +%s)
  timeout "${LIMIT[$p]}" uv run ${CMD[$p]} > "out/logs/$p.log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - start ))
  if [ $rc -eq 0 ]; then
    echo "$secs s, threads $SOCCER_THREADS, $(nproc) vCPU" > "out/status/$p.done"
  else
    echo "exit $rc after $secs s" > "out/status/$p.failed"
  fi
  echo "end $p rc=$rc ${secs}s"
done

cp -f data/cache/preds_*.npz out/ 2>/dev/null || true
tar czf "$OUT_TGZ" out results
echo "archive $OUT_TGZ"
exit 0
