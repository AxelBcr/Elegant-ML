#!/usr/bin/env bash
# Rerun of problem A under elegant-ml 0.3.1: 3 runs per arm, two workers, each run followed by its blind judge.
# Its own root keeps the 0.3.0 runs and their snapshot intact; run numbers continue round one's so names stay unique.
set -u
kit=$(cd "$(dirname "$0")" && pwd)
export TRIAL_ROOT=${TRIAL_ROOT:?set TRIAL_ROOT to a scratch folder apart from the 0.3.0 one}
snap=$TRIAL_ROOT/plugin-snapshot
if [ ! -f "$snap/.claude-plugin/plugin.json" ]; then
  mkdir -p "$snap"
  # from the repository root: run in a subfolder, git archive keeps only that subfolder's part of the tree
  git -C "$(git -C "$kit" rev-parse --show-toplevel)" archive HEAD:plugins/elegant-ml | tar -x -C "$snap"
fi
grep -q '"version": "0.3.1"' "$snap/.claude-plugin/plugin.json" || { echo "snapshot is not 0.3.1: $snap" >&2; exit 2; }
worker() {
  for item in "$@"; do
    read -r p a k <<< "$item"
    bash "$kit/run_trial.sh" "$p" "$a" "$k" sonnet 8
    echo "judged $p-$a-$k $(bash "$kit/judge_run.sh" "$p-$a-$k" sonnet 2 | tail -1)"
  done
}
echo "rerun start"
worker "A P 5" "A B 5" "A P 7" &
worker "A B 4" "A P 6" "A B 6" &
wait
echo "rerun done"
