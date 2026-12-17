#!/usr/bin/env bash
# Concurrent variant of runpod_job.sh for the AutoSTPP retraining left after batch D: batches E1, E2 and C.
# One training process drives the GPU at 25 to 30 % from a single CPU core (3.7 to 3.9 GB of GPU memory), so the
# configs of a batch run side by side; the configs and their training settings are those of runpod_job.sh, which
# stays the record of batches A, B and D.
# Batches: NPP_BATCH=E1 (needs NPP_E1_1554=0|1: 1 when batch D's SanJac_10 seed 1554 did not finish) | E2 |
# C (needs NPP_LR=0p001|0p01, the winner in E1's lr_check.json).
# `run` pulls files only after a zero exit and repeats the script after a dropped SSH connection, so the job
# always exits 0, skips finished configs, and keeps its deadline across restarts.
set -u
WS="${NPP_WORKSPACE:-/workspace}"
BATCH="${NPP_BATCH:-}"
OUT="$WS/out"
REPO="$WS/EarthquakeNPP/Experiments/AutoSTPP"
LIMIT="${NPP_LIMIT:-18000}"
PER_CONFIG="${NPP_PER_CONFIG:-14400}"
# The configs share one Aim repo (.blackhole), its only shared writer; staggered starts keep its run creation apart.
STAGGER="${NPP_STAGGER:-20}"
mkdir -p "$OUT"

finish() {
  {
    nvidia-smi 2>&1 || true
  } > "$OUT/nvidia-smi.txt"
  python -V > "$OUT/python.txt" 2>&1 || true
  pip freeze > "$OUT/pip-freeze.txt" 2>&1 || true
  git -C "$WS/EarthquakeNPP" submodule status > "$OUT/submodules.txt" 2>&1 || true
  # out_<batch>/ inside the archive: these configs share their names with batch A's test-only folders.
  tar czf "$WS/npp_out_${BATCH:-none}.tgz" -C "$WS" --transform "s,^out,out_${BATCH:-none}," out
  exit 0
}

case "$BATCH" in
  E1)
    case "${NPP_E1_1554:-}" in
      0|1) ;;
      *) echo "batch E1 needs NPP_E1_1554=0 or 1 (1 when batch D's SanJac_10 seed 1554 did not finish)" > "$OUT/error.txt"; finish ;;
    esac ;;
  E2) ;;
  C)
    case "${NPP_LR:-}" in
      0p001|0p01) ;;
      *) echo "batch C needs NPP_LR=0p001 or 0p01" > "$OUT/error.txt"; finish ;;
    esac ;;
  *) echo "NPP_BATCH must be E1, E2 or C" > "$OUT/error.txt"; finish ;;
esac
if [ -z "${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-}" ]; then
  echo "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD is not set" > "$OUT/error.txt"
  finish
fi

# The background configs inherit fd 9, so a restarted copy waits until every one of them has ended.
exec 9>"$WS/job.lock"
flock 9
# After a dropped SSH connection the configs keep running: nothing writes to the closed pipe, and HUP stays ignored
# in every child.
exec >> "$OUT/job_log.txt" 2>&1
trap '' HUP
# torch and numpy size their CPU thread pools from the host's cores (128 on an EPYC 7742), while the configs share a
# cgroup quota of about 14 cores.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

# shellcheck disable=SC1091
source "$WS/venv/bin/activate" || finish
cd "$REPO" || finish
export PYTHONPATH=src

[ -f "$WS/deadline_$BATCH" ] || echo $(( $(date +%s) + LIMIT )) > "$WS/deadline_$BATCH"
DEADLINE=$(cat "$WS/deadline_$BATCH")

time_left() { echo $(( DEADLINE - $(date +%s) )); }

model_json() {
  python - "$1" <<'PY'
import json, sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
n = int(sum(v.numel() for v in ck["state_dict"].values()))
scores = [float(v["best_model_score"]) for v in ck.get("callbacks", {}).values()
          if isinstance(v, dict) and v.get("best_model_score") is not None]
print(json.dumps({"n_parameters": n, "best_val_nll": min(scores) if scores else None,
                  "epoch": ck.get("epoch"), "global_step": ck.get("global_step")}))
PY
}

# run_config <config> <train|test>: returns 0 when augmented_catalog.csv was produced
run_config() {
  local cfg=$1 mode=$2 dir="$OUT/$1"
  [ -f "$dir/augmented_catalog.csv" ] && return 0
  # A config that hit its time limit cannot finish in the shorter time a restart leaves.
  grep -qs "^exit=124 " "$dir/status" && return 1
  local left
  left=$(time_left)
  if [ "$left" -le 60 ]; then
    echo "skipped: no time left" > "$dir.skipped"
    echo "$cfg skipped: no time left" >> "$OUT/status.txt"
    return 1
  fi
  local lim=$(( left < PER_CONFIG ? left : PER_CONFIG ))
  mkdir -p "$dir"
  local t0 code used=no newer=no clean=no
  t0=$(date +%s)
  if [ "$mode" = train ]; then
    rm -rf "output_data/$cfg"
    timeout "$lim" make run_stpp_earthquakeNPP config="$cfg" > "$dir/log.txt" 2>&1
    code=$?
  else
    rm -f "output_data/$cfg"/lls-*.pt "output_data/$cfg/augmented_catalog.csv"
    timeout "$lim" bash -c "python src/experiment/create_dataset.py configs/$cfg.yaml \
      && python src/experiment/run_stpp.py -c configs/$cfg.yaml --trainer.max_epochs 0 \
      && python src/experiment/collate_results.py configs/$cfg.yaml" > "$dir/log.txt" 2>&1
    code=$?
  fi
  grep -q "Using best checkpoint: output_data/$cfg/best.ckpt" "$dir/log.txt" && used=yes
  compgen -G "output_data/$cfg/best-v*.ckpt" > /dev/null || newer=yes
  if [ "$mode" = train ]; then
    # Scores must come from this run's best.ckpt; a best-v*.ckpt means a second writer in the folder.
    if [ "$used" = yes ] && [ "$newer" = yes ]; then
      echo "pass: tested best.ckpt=$used, no best-v*.ckpt=$newer" > "$dir/ckpt_check.txt"
    else
      echo "FAIL: tested best.ckpt=$used, no best-v*.ckpt=$newer" > "$dir/ckpt_check.txt"
    fi
  else
    [ -z "$(git status --porcelain -- "output_data/$cfg/best.ckpt")" ] && clean=yes
    if [ "$used" = yes ] && [ "$newer" = yes ] && [ "$clean" = yes ]; then
      echo "pass: tested best.ckpt=$used, no best-v*.ckpt=$newer, committed file unchanged=$clean" > "$dir/ckpt_check.txt"
    else
      echo "FAIL: tested best.ckpt=$used, no best-v*.ckpt=$newer, committed file unchanged=$clean" > "$dir/ckpt_check.txt"
    fi
  fi
  local line
  line="exit=$code seconds=$(( $(date +%s) - t0 )) mode=$mode"
  echo "$line" > "$dir/status"
  echo "$cfg $line" >> "$OUT/status.txt"
  cp "output_data/$cfg/augmented_catalog.csv" "$dir/" 2>/dev/null
  cp "output_data/$cfg"/best*.ckpt "$dir/" 2>/dev/null
  [ -f "output_data/$cfg/best.ckpt" ] && model_json "output_data/$cfg/best.ckpt" > "$dir/model.json" 2>> "$dir/log.txt"
  [ "$code" -eq 0 ] && [ -f "$dir/augmented_catalog.csv" ]
}

# run_all <train|test> <config>...: the configs side by side; returns 0 when every one produced its scores
run_all() {
  local mode=$1 cfg rc=0 pids=()
  shift
  for cfg in "$@"; do
    [ -f "$OUT/$cfg/augmented_catalog.csv" ] && continue
    [ ${#pids[@]} -gt 0 ] && sleep "$STAGGER"
    run_config "$cfg" "$mode" &
    pids+=("$!")
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  for cfg in "$@"; do [ -f "$OUT/$cfg/augmented_catalog.csv" ] || rc=1; done
  return $rc
}

lr_check() {
  python - "$OUT" > "$OUT/lr_check.json" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
rates = {"0p001": 0.001, "0p004": 0.004, "0p01": 0.01}
# 0.004 is the source's own rate: batch E1's retrained SanJac_10 seed 1553 is that run, under the source name.
configs = {"0p001": "SanJac_10_lr0p001_autoint_stpp_seed_1553",
           "0p004": "SanJac_10_autoint_stpp_seed_1553",
           "0p01": "SanJac_10_lr0p01_autoint_stpp_seed_1553"}
val = {}
for tag, cfg in configs.items():
    d = out / cfg
    status = (d / "status").read_text() if (d / "status").exists() else ""
    try:
        finished = status.startswith("exit=0 ") and (d / "augmented_catalog.csv").exists()
        val[tag] = json.loads((d / "model.json").read_text())["best_val_nll"] if finished else None
    except (OSError, ValueError, KeyError):
        val[tag] = None
done = {k: v for k, v in val.items() if v is not None}
win = min(done, key=done.get) if len(done) == len(rates) else None
print(json.dumps({"val_nll": val, "configs": configs, "winner": win, "winner_rate": rates.get(win),
                  "batch_C_needed": (win is not None and win != "0p004"),
                  "complete": len(done) == len(rates)}, indent=1))
PY
}

case "$BATCH" in
  E1)
    LIST="SanJac_10_autoint_stpp_seed_1553 SanJac_10_autoint_stpp_seed_1555"
    [ "$NPP_E1_1554" = 1 ] && LIST="$LIST SanJac_10_autoint_stpp_seed_1554"
    LIST="$LIST SanJac_10_lr0p001_autoint_stpp_seed_1553 SanJac_10_lr0p01_autoint_stpp_seed_1553" ;;
  E2) LIST="SCEDC_30_autoint_stpp_seed_1553 SCEDC_30_autoint_stpp_seed_1554 SCEDC_30_autoint_stpp_seed_1555" ;;
  C) LIST="SanJac_10_lr${NPP_LR}_autoint_stpp_seed_1554 SanJac_10_lr${NPP_LR}_autoint_stpp_seed_1555" ;;
esac
# The two smoke configs side by side check the concurrent path (shared Aim repo, one GPU) before the long runs.
run_all train SanJac_10_smoke_deep_stpp_seed_1553 SanJac_10_smoke_autoint_stpp_seed_1553 || finish
# shellcheck disable=SC2086
run_all train $LIST
[ "$BATCH" = E1 ] && lr_check
finish
