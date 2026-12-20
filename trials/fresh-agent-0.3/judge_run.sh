#!/usr/bin/env bash
# Blind judge of one finished run. Usage: judge_run.sh <run-name> <model> <budget_usd>
# The case is copied under a random id without .git, .venv, data/ or the transcript, so the judge sees no arm label.
set -euo pipefail
name=$1 model=$2 budget=$3
kit=$(cd "$(dirname "$0")" && pwd)
root=${TRIAL_ROOT:-C:/Users/Axel/AppData/Local/Temp/elegant-ml-trial}
id=j$(printf '%04x%04x' $RANDOM $RANDOM)
dst=$root/judge/$id
mkdir -p "$dst"
(cd "$root/runs/$name" && git log --format='%h %ad %s' --date=iso > "$dst/COMMITS.txt" || true)
python -c "import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True,
    ignore=shutil.ignore_patterns('.git', '.venv', 'data', '__pycache__'))" "$root/runs/$name" "$dst"
echo "{\"judge\": \"$id\", \"run\": \"$name\"}" >> "$root/judge_map.jsonl"
cd "$dst"
timeout 1800 claude -p --model "$model" --setting-sources project --plugin-dir ../../plugin-snapshot \
  --permission-mode default --max-turns 60 --max-budget-usd "$budget" \
  --output-format stream-json --verbose --no-session-persistence \
  --allowedTools Read Glob Grep TodoWrite Task Agent Skill \
  < "$kit/judge.md" > "$root/judge/$id.transcript.jsonl" 2> "$root/judge/$id.stderr" || true
python - "$root/judge/$id.transcript.jsonl" <<'EOF' > "$root/judge/$id.verdict.txt"
import json, sys
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if ev.get("type") == "result":
        print(ev.get("result", ""))
        print("cost_usd", ev.get("total_cost_usd"), "turns", ev.get("num_turns"))
EOF
tail -3 "$root/judge/$id.verdict.txt"
