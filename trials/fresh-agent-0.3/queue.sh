#!/usr/bin/env bash
# The 17 runs after the pilot, two workers in parallel (one CPU thread each), each run followed by its blind judge.
set -u
kit=$(cd "$(dirname "$0")" && pwd)
worker() {
  for item in "$@"; do
    read -r p a k <<< "$item"
    bash "$kit/run_trial.sh" "$p" "$a" "$k" sonnet 8
    echo "judged $p-$a-$k $(bash "$kit/judge_run.sh" "$p-$a-$k" sonnet 2 | tail -1)"
  done
}
echo "queue start"
worker "A P 2" "A B 2" "B P 1" "B B 1" "C P 1" "C B 1" "A P 4" "B P 3" "C B 3" &
worker "A B 3" "A P 3" "B B 2" "B P 2" "C B 2" "C P 2" "B B 3" "C P 3" &
wait
echo "queue done"
