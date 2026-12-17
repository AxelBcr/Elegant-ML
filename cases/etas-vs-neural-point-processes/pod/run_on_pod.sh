#!/usr/bin/env bash
# The case's long runs on a rented CPU pod (RunPod, 16 vCPU, 64 GB, Ubuntu 24.04), launched by the Lead through
# cloud-ops. Each part runs under its own timeout and writes out/status_<part>; a restart skips the parts whose
# status says exit=0; the script always ends with the archive and exit 0, so `run` pulls what exists.
# The smoke part runs every part with --smoke first, so a broken pipeline costs only minutes of pod time.
# POD_SMOKE=1 runs only smoke settings; POD_PARTS restricts the parts.
set -u
SLUG=etas-vs-neural-point-processes
WS="${POD_WORKSPACE:-/workspace}"
CASE="$WS/$SLUG"
OUT="$CASE/out"
SMOKE=""
[ -n "${POD_SMOKE:-}" ] && SMOKE="--smoke"
PARTS="${POD_PARTS:-sync fetch tests smoke clean_smoke method_w8 method_w4 theory stability ablations slow_tests}"
W8="${POD_W8:-8}"
WMANY="${POD_WMANY:-14}"
mkdir -p "$OUT"

finish() {
  cd "$CASE" && tar czf "$WS/${SLUG}_out.tgz" out results data/scores 2>> "$OUT/tar.txt"
  exit 0
}

cd "$CASE" || exit 0
# `run` starts the script again after a dropped SSH connection: a second copy waits here for the first.
exec 9> "$WS/run_on_pod.lock"
flock 9
export HOME="${HOME:-/root}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv > /dev/null; then
  if ! command -v curl > /dev/null; then
    apt-get update -qq > "$OUT/apt.txt" 2>&1 && apt-get install -y -qq curl >> "$OUT/apt.txt" 2>&1
  fi
  curl -LsSf https://astral.sh/uv/install.sh | sh > "$OUT/uv_install.txt" 2>&1
fi
{ nproc; grep -m1 "model name" /proc/cpuinfo; free -g; uname -a; uv --version; uptime; } > "$OUT/machine.txt" 2>&1

wanted() { case " $PARTS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# part <name> <timeout seconds> <command...>: returns the command's exit code (0 when already done)
part() {
  local name=$1 limit=$2
  shift 2
  wanted "$name" || return 0
  if [ -f "$OUT/status_$name" ] && grep -q '^exit=0 ' "$OUT/status_$name"; then
    return 0
  fi
  local t0 code
  t0=$(date +%s)
  timeout "$limit" "$@" > "$OUT/log_$name.txt" 2>&1
  code=$?
  echo "exit=$code seconds=$(( $(date +%s) - t0 )) started=$(date -u -d "@$t0" +%FT%TZ)" > "$OUT/status_$name"
  return $code
}

RUN="uv run python -m etas_vs_neural_point_processes.run"
part sync 1800 uv sync --frozen || finish
part fetch 900 uv run python -m etas_vs_neural_point_processes.fetch || finish
part tests 1800 uv run pytest -q -p no:warnings
part smoke 3600 bash -c "$RUN --part method --workers $W8 --smoke && $RUN --part stats --workers 4 --smoke \
  && $RUN --part theory --workers 4 --smoke \
  && $RUN --part stability --workers $WMANY --smoke && $RUN --part ablations --workers $WMANY --smoke" || finish
part clean_smoke 60 rm -rf results data/scores data/stability || finish
part method_w8 5400 $RUN --part method --workers "$W8" $SMOKE || finish
part method_w4 5400 $RUN --part method --workers 4 $SMOKE
part theory 3600 $RUN --part theory --workers 4 $SMOKE
part stability 14400 $RUN --part stability --workers "$WMANY" $SMOKE
part ablations 14400 $RUN --part ablations --workers "$WMANY" $SMOKE
part slow_tests 7200 uv run pytest -m slow -q -p no:warnings
cp data/tmp/recovery.json data/tmp/simulator_vs_package.json "$OUT/" 2>/dev/null
finish
