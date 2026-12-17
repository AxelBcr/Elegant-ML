#!/usr/bin/env bash
# Every remaining timed part of this case on a Linux CPU pod (16 vCPU): the FEM ladders on the pod's hardware, the
# ablations A0, A1, A2, A3, A4, A5, A7, A8, A10, A11 and the post-hoc P3 to P6 check. Resumable: a part with
# out/<part>.done is skipped. Run from anywhere: bash cases/pinn-vs-finite-elements/pod/run_on_pod.sh
# Needs, beside the code: results/metrics.json (the best P2 configurations, the C4 values that trigger A5) and
# data/cache/base/{p0,stage1,stage2}.pkl (the local PINN states, for the F2 extension rule and the post-hoc check).
# Environment: SMOKE=1 (tiny caps, outputs under data/cache/smoke/), WORKERS (8), ARCHIVE, ONLY="part part ...".
set -u
SLUG=pinn-vs-finite-elements
cd "$(dirname "$0")/.."
mkdir -p out
SMOKE=${SMOKE:-}
W=${WORKERS:-8}
ARCHIVE=${ARCHIVE:-/workspace/${SLUG}_out.tgz}
ONLY=${ONLY:-}

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

part() {  # part NAME SECONDS COMMAND...
    local name=$1 limit=$2
    shift 2
    if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then
        return 0
    fi
    if [ -f "out/$name.done" ]; then
        echo "skip $name (done)"
        return 0
    fi
    echo "running since $(date -Is)" > "out/$name.status"
    local t0=$SECONDS
    timeout "$limit" "$@" > "out/$name.log" 2>&1
    local rc=$?
    echo "exit $rc after $((SECONDS - t0)) s, $(date -Is), load $(cat /proc/loadavg 2>/dev/null)" > "out/$name.status"
    [ "$rc" -eq 0 ] && touch "out/$name.done"
    echo "$name: $(cat "out/$name.status")"
    return 0
}

S=${SMOKE:+--smoke}
A="uv run python -m pinn_vs_finite_elements.ablations --tag pod $S"
part sync 1800 uv sync --frozen
part fetch 600 uv run python -m pinn_vs_finite_elements.fetch
part ref 1800 uv run python -m pinn_vs_finite_elements.run --part ref $S
part fem 3600 uv run python -m pinn_vs_finite_elements.run --part fem --workers "$W" $S
if [ -n "$SMOKE" ]; then  # smoke ablations read a smoke metrics.json, written by a smoke base run
    part smoke_base 1800 uv run python -m pinn_vs_finite_elements.run --part base --workers "$W" --smoke
fi
part A3 5400 $A --only A3 --workers "$W"
part A5 5400 $A --only A5 --workers "$W"
part A0_A4_A10 7200 $A --only A0,A4,A10 --workers "$W"
part A1 5400 $A --only A1 --workers 1
part A7 5400 $A --only A7 --workers "$W"
[ -z "$SMOKE" ] && part posthoc 1800 uv run python -m pinn_vs_finite_elements.posthoc
part A11 7200 $A --only A11 --workers "$W"
part A8 14400 $A --only A8 --workers "$W"
part A2 10800 $A --only A2 --workers 1

{ uname -a; nproc; grep -m1 "model name" /proc/cpuinfo; free -g | head -2
  echo "container memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)"
} > out/machine.txt 2>&1
tar czf "$ARCHIVE" out results
exit 0
