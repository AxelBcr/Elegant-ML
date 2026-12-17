#!/usr/bin/env bash
# Main comparison and ablations of symbolic-regression-physical-laws on a Linux CPU pod (16 vCPU).
# Resumable: a finished part leaves out/status/<part>.done and is skipped; PySR fits are cached per cell in
# data/runs/, so a part cut by its timeout resumes where it stopped.
# Local dry run of the logic, without Julia, from the case folder:
#   DRY=1 PARTS=smoke WORKERS=2 ARCHIVE="$PWD/data/out_dry.tgz" bash pod/run_on_pod.sh
# Usage, from a clean clone: bash cases/symbolic-regression-physical-laws/pod/run_on_pod.sh
set -u
cd "$(dirname "$0")/.."
SLUG=symbolic-regression-physical-laws
PARTS=${PARTS:-"base short a3 a4 a5 a6"}
ARCHIVE=${ARCHIVE:-/workspace/${SLUG}_out.tgz}
mkdir -p out/status out/logs results

export PATH="${HOME:-/root}/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PYTHON_JULIACALL_THREADS=8  # PySR searches on 8 threads, as in the plan

step() {  # step <name> <timeout> <command...>
  local name=$1 limit=$2
  shift 2
  if [ -f "out/status/$name.done" ]; then
    echo "$name: done before, skipped"
    return 0
  fi
  local t0=$(date +%s)
  timeout --kill-after=60 "$limit" "$@" > "out/logs/$name.log" 2>&1
  local rc=$?
  echo "$rc $(( $(date +%s) - t0 ))" > "out/status/$name.rc"
  [ "$rc" -eq 0 ] && touch "out/status/$name.done"
  echo "$name: exit $rc after $(( $(date +%s) - t0 )) s"
  return "$rc"
}

{
  echo "host: $(uname -a); $(nproc) vCPU; $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null); start $(date -u)"
  step sync 30m uv sync --frozen &&
  step fetch 30m uv run python -m symbolic_regression_physical_laws.fetch &&
  if [ -n "${DRY:-}" ]; then
    step tests 20m uv run pytest -q -m "not slow"
  else
    step julia 90m uv run python -c "import pysr, juliacall; print('pysr', pysr.__version__)" &&
    step tests 60m uv run pytest -q -s
  fi
  if [ -f out/status/tests.done ]; then
    for p in $PARTS; do
      step "$p" "${TIMEOUT_PART:-6h}" uv run python -m symbolic_regression_physical_laws.run --part "$p" \
        --workers "${WORKERS:-8}" ${DRY:+--no-search}
    done
  fi
  mkdir -p out/data
  cp -r data/runs data/cache out/data/ 2>/dev/null
  echo "end $(date -u)"
} 2>&1 | tee -a out/logs/pod.log

cd ..
tar czf "$ARCHIVE" "$SLUG/out" "$SLUG/results"
echo "archive: $ARCHIVE"
exit 0
