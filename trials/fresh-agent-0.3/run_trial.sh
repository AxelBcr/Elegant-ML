#!/usr/bin/env bash
# One trial run: a fresh headless Claude Code session on one problem in one arm.
# Usage: run_trial.sh <A|B|C> <P|B> <k> <model> <budget_usd>
#   arm P: elegant-ml plugin loaded, problem statement only
#   arm B: no plugin, problem statement plus brief-B.md
# Runs live outside the repo so the agents never see cases/; the transcript sits beside the run folder.
set -euo pipefail
problem=$1 arm=$2 k=$3 model=$4 budget=$5
kit=$(cd "$(dirname "$0")" && pwd)
root=${TRIAL_ROOT:?set TRIAL_ROOT to the trial scratch folder}  # drive form on Windows: native python and claude misread /c/
name=$problem-$arm-$k
run=$root/runs/$name
[ -e "$run" ] && { echo "exists: $run" >&2; exit 2; }
[ -d "$root/plugin-snapshot" ] || { echo "missing $root/plugin-snapshot" >&2; exit 2; }

mkdir -p "$run"
cd "$run"
git init -q
git config user.name trial-agent
git config user.email trial@localhost
git commit -q --allow-empty -m "start"

prompt=$root/runs/$name.prompt.md
: > "$prompt"
plugin=()
if [ "$arm" = P ]; then
  plugin=(--plugin-dir ../../plugin-snapshot)
  [ "${P_UNNAMED:-0}" = 1 ] || printf '/elegant-ml:elegant-ml\n\n' > "$prompt"
fi
cat "$kit"/problems/"$problem"-*.md "$kit"/common.md >> "$prompt"
if [ "$arm" = B ]; then
  printf '\n' >> "$prompt"; cat "$kit"/brief-B.md >> "$prompt"
fi

start=$(date -u +%FT%TZ); t0=$(date +%s); code=0
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
timeout 3600 claude -p --model "$model" --setting-sources project "${plugin[@]}" \
  --permission-mode acceptEdits --max-turns 100 --max-budget-usd "$budget" \
  --output-format stream-json --verbose --no-session-persistence \
  --allowedTools Read Write Edit MultiEdit Glob Grep WebFetch WebSearch TodoWrite Task Agent Skill \
    'Bash(uv:*)' 'Bash(uvx:*)' 'Bash(python:*)' 'Bash(git:*)' 'Bash(curl:*)' 'Bash(ls:*)' 'Bash(mkdir:*)' \
    'Bash(cat:*)' 'Bash(head:*)' 'Bash(tail:*)' 'Bash(wc:*)' 'Bash(sha256sum:*)' 'Bash(unzip:*)' 'Bash(find:*)' \
    'Bash(grep:*)' 'Bash(cp:*)' 'Bash(mv:*)' 'Bash(echo:*)' 'Bash(pwd)' \
  < "$prompt" > "$root/runs/$name.transcript.jsonl" 2> "$root/runs/$name.stderr" || code=$?
secs=$(( $(date +%s) - t0 ))

python - "$root/runs/$name.transcript.jsonl" "$name" "$model" "$start" "$secs" "$code" >> "$root/ledger.jsonl" <<'EOF'
import json, sys
path, name, model, start, secs, code = sys.argv[1:]
res = {}
for line in open(path, encoding="utf-8", errors="replace"):
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if ev.get("type") == "result":
        res = ev
print(json.dumps({"run": name, "model": model, "start": start, "wall_s": int(secs), "exit": int(code),
                  "subtype": res.get("subtype"), "turns": res.get("num_turns"),
                  "cost_usd": res.get("total_cost_usd"), "is_error": res.get("is_error")}))
EOF
tail -1 "$root/ledger.jsonl"
