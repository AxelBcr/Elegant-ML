#!/usr/bin/env bash
# Pod job of the case ncf-vs-dot-product: E1 and the ablations A1, A2, A3, A4, A7, A8 (and E2 if missing).
#
# Target: fresh Ubuntu 24.04 pod (runpod/base image), 16 vCPU, 64 GB, no GPU; the pushed case folder (without data/
# or .venv/) at /workspace/case. Run:  bash /workspace/case/pod/run_on_pod.sh
# Archive to pull afterwards: /workspace/ncf_out.tgz (folders out/ and results/ of the case).
#
# Steps: install uv, `uv sync --frozen`, fetch the four data files (sha256 checked), parse them once, then the parts in
# waves (parts of one wave run side by side, each under its own `timeout`, which kills its whole process group):
#
#   wave  part       command (from the case folder)                                       limit  expected output
#   1     base       uv run python -m ncf_vs_dot_product.run --part base --workers 8       5h    results/runs_base.json
#   2     A1         uv run python -m ncf_vs_dot_product.run --part A1 --workers 10        7h    results/ablations/runs_A1.json
#   2     A2         uv run python -m ncf_vs_dot_product.run --part A2 --workers 2         4h    results/ablations/runs_A2.json
#   2     A7         uv run python -m ncf_vs_dot_product.run --part A7 --workers 2         5h    results/ablations/runs_A7.json
#   2     A8         uv run python -m ncf_vs_dot_product.run --part A8 --workers 2         4h    results/ablations/runs_A8.json
#   3     A3         uv run python -m ncf_vs_dot_product.run --part A3 --workers 8         4h    results/ablations/runs_A3.json
#   3     A4         uv run python -m ncf_vs_dot_product.run --part A4 --workers 8         4h    results/ablations/runs_A4.json
#   4     synthetic  uv run python -m ncf_vs_dot_product.run --part synthetic --workers 16 4h    results/synthetic.json
#   5     report     uv run python -m ncf_vs_dot_product.run --part report                30m   results/comparisons.json
#
# base runs alone on 8 workers, the plan's E1 setting, so that its wall time (results/timing.json) is the COST
# measurement on a machine with no other load. Every part also writes per-user values to results/per_user/ and (E1, A1, A2, A7, A8) per-epoch test logs to
# results/test_curves/. A4 reads results/timing.json written by base (MF-64 and MF-128 run there if base moved them).
# A part is skipped when its expected output exists, so a restart resumes; report always reruns. Each part leaves
# out/<part>/status (exit code, wall seconds, limit, workers, start and end) and out/<part>/log; out/env.txt records
# the hardware. The script ends with the archive and exit 0, also when a part failed or timed out (exit 124).
#
# Overrides for a local dry run: SMOKE=1 (adds --smoke), PARTS="A2 report" (subset), RES=<results folder>,
# OUT=<status folder>, ARCHIVE=<path>, LIMIT=<timeout for every part, e.g. 5s>, SKIP_SETUP=1 (uv already set up).

set -u
CASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$CASE"
RES="${RES:-results}"
OUT="${OUT:-out}"
ARCHIVE="${ARCHIVE:-/workspace/ncf_out.tgz}"
PARTS="${PARTS:-base A1 A2 A7 A8 A3 A4 synthetic report}"
SMOKE_FLAG=""
[ "${SMOKE:-0}" = "1" ] && SMOKE_FLAG="--smoke"
mkdir -p "$OUT" "$RES"

finish() {
  tar czf "$ARCHIVE" "$OUT" "$RES"
  echo "archive: $ARCHIVE"
  exit 0
}

wanted() { [[ " $PARTS " == *" $1 "* ]]; }

run_part() {  # name limit workers expected-output
  local name=$1 limit=${LIMIT:-$2} workers=$3 output=$4 dir="$OUT/$1"
  mkdir -p "$dir"
  if [ "$output" != "-" ] && [ -e "$RES/$output" ]; then
    echo "part=$name skipped=1 reason=$RES/$output exists" > "$dir/status"
    return 0
  fi
  local start end rc
  start=$(date +%s)
  echo "part=$name started=$(date -u +%FT%TZ) limit=$limit workers=$workers running=1" > "$dir/status"
  timeout -k 120 "$limit" uv run python -m ncf_vs_dot_product.run --part "$name" --workers "$workers" \
    --out "$RES" $SMOKE_FLAG > "$dir/log" 2>&1
  rc=$?
  end=$(date +%s)
  echo "part=$name exit=$rc wall_seconds=$((end - start)) limit=$limit workers=$workers" \
       "started=$(date -u -d "@$start" +%FT%TZ 2>/dev/null || echo "$start")" \
       "ended=$(date -u +%FT%TZ)" > "$dir/status"
}

wave() {  # "name limit workers output" ...
  local spec pids=()
  for spec in "$@"; do
    set -- $spec
    if wanted "$1"; then
      run_part "$1" "$2" "$3" "$4" &
      pids+=($!)
    fi
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

{
  echo "date: $(date -u +%FT%TZ)"
  uname -a
  nproc 2>/dev/null
  lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|MHz"
  free -g 2>/dev/null
} > "$OUT/env.txt"

if [ "${SKIP_SETUP:-0}" != "1" ]; then
  if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$PATH"
  if ! uv sync --frozen > "$OUT/setup.log" 2>&1; then
    echo "uv sync failed, see $OUT/setup.log" >> "$OUT/env.txt"
    finish
  fi
fi
if ! timeout 30m uv run python -m ncf_vs_dot_product.fetch > "$OUT/fetch.log" 2>&1 \
   || ! uv run python -c "from ncf_vs_dot_product import data; data.parse_raw()" >> "$OUT/fetch.log" 2>&1; then
  echo "fetch failed, see $OUT/fetch.log" >> "$OUT/env.txt"
  finish
fi

wave "base 5h 8 runs_base.json"
wave "A1 7h 10 ablations/runs_A1.json" "A2 4h 2 ablations/runs_A2.json" "A7 5h 2 ablations/runs_A7.json" \
     "A8 4h 2 ablations/runs_A8.json"
wave "A3 4h 8 ablations/runs_A3.json" "A4 4h 8 ablations/runs_A4.json"
wave "synthetic 4h 16 synthetic.json"
wave "report 30m 1 -"
finish
