#!/usr/bin/env bash
# Run the case on a Linux CPU pod: bash pod/run_on_pod.sh (from any directory).
# Each part runs under its own timeout and leaves out/<part>.status; finished parts are skipped on a rerun.
# Env: WORKERS (default nproc), PARTS (default base a0..a13 secondary checks), SMOKE=1 (every 8th part, results-smoke/),
#      ARCHIVE (default /workspace/intermittent-demand-metric-decides_out.tgz).
set -u
cd "$(dirname "$0")/.."
SLUG=intermittent-demand-metric-decides
WORKERS=${WORKERS:-$(nproc)}
SMOKE=${SMOKE:-0}
PARTS=${PARTS:-"base a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 secondary checks"}
ARCHIVE=${ARCHIVE:-/workspace/${SLUG}_out.tgz}
# one BLAS/OpenMP thread per process: the parallel work is spread over WORKERS processes
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p out

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >out/uv_install.log 2>&1
  export PATH="$HOME/.local/bin:$PATH"
fi
{ uname -a; nproc; free -g 2>/dev/null; uv --version; } >out/hardware.txt 2>&1
uv sync --frozen >out/sync.log 2>&1 || echo "uv sync failed, see out/sync.log"
uv run python -m intermittent_demand_metric_decides.fetch >out/fetch.log 2>&1 || echo "fetch failed, see out/fetch.log"

limit() {
  case "$1" in
    base|a9) echo 5400 ;;
    a2|a6|a8|a12) echo 2700 ;;
    *) echo 1200 ;;
  esac
}

flag=""
[ "$SMOKE" = 1 ] && flag="--smoke"
for p in $PARTS; do
  st="out/$p.status"
  if [ -f "$st" ] && grep -q '^done' "$st"; then
    echo "skip $p (done)"
    continue
  fi
  s=$(date +%s)
  timeout "$(limit "$p")" uv run python -m intermittent_demand_metric_decides.run --part "$p" --workers "$WORKERS" $flag \
    >"out/$p.log" 2>&1
  rc=$?
  state=failed
  [ "$rc" = 0 ] && state=done
  [ "$rc" = 124 ] && state=timeout
  echo "$state rc=$rc wall_s=$(( $(date +%s) - s )) workers=$WORKERS finished=$(date -u +%FT%TZ)" >"$st"
  echo "$p: $(cat "$st")"
done

res=results
cache=data/cache
[ "$SMOKE" = 1 ] && res=results-smoke && cache=data/cache-smoke
# the cache holds every arm's forecasts and levels, so scores can be recomputed locally without the pod
tar czf "$ARCHIVE" out "$res" $( [ -d "$cache" ] && echo "$cache" )
echo "archive: $ARCHIVE"
exit 0
