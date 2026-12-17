#!/usr/bin/env bash
# Long ablations of garch-evt-tail-risk on a rented CPU pod (Ubuntu 24.04, 16 vCPU).
# Usage, from anywhere: bash pod/run_on_pod.sh   (PARTS="a3:3600 a4:3600 a7:3600 a9:5400" by default)
# Each part runs under its own timeout and leaves out/<part>.status; a rerun skips parts marked done.
set -u
cd "$(dirname "$0")/.."
OUT=out
ARCHIVE="${ARCHIVE:-/workspace/garch-evt-tail-risk_out.tgz}"
PARTS="${PARTS:-a3:3600 a4:3600 a7:3600 a9:5400}"
export GARCH_EVT_WORKERS="${GARCH_EVT_WORKERS:-$(nproc)}"
mkdir -p "$OUT"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh > "$OUT/uv_install.log" 2>&1
  export PATH="$HOME/.local/bin:$PATH"
fi

step() {  # step <name> <timeout seconds> <command...>
  local name=$1 limit=$2
  shift 2
  if [ "$(cat "$OUT/$name.status" 2>/dev/null)" = done ]; then
    echo "$name: done earlier, skipped"
    return 0
  fi
  local start rc
  start=$(date +%s)
  timeout "$limit" "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  echo "$name exit $rc wall $(( $(date +%s) - start )) s workers $GARCH_EVT_WORKERS $(date -u +%FT%TZ)" >> "$OUT/timings.txt"
  if [ $rc -eq 0 ]; then echo done > "$OUT/$name.status"; else echo "failed $rc" > "$OUT/$name.status"; fi
  echo "$name: exit $rc"
  return $rc
}

step sync 1800 uv sync --frozen || exit 1
step fetch 1800 uv run python -m garch_evt_tail_risk.fetch || exit 1
for spec in $PARTS; do
  step "${spec%%:*}" "${spec##*:}" uv run python -m garch_evt_tail_risk.run --part "${spec%%:*}"
done

mkdir -p "$(dirname "$ARCHIVE")"
tar czf "$ARCHIVE" "$OUT" results
echo "archive: $ARCHIVE"
exit 0
