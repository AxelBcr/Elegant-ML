#!/usr/bin/env bash
# RunPod job for the neural baselines; the write-up's "Neural baselines on RunPod" section is its specification.
# Batches: NPP_BATCH=A|B|C|D (C also needs NPP_LR=0p001|0p01, the winning learning rate of batch B).
# `run` pulls files only after a zero exit and repeats the script after a dropped SSH connection, so the job
# always exits 0, skips finished configs, and keeps its deadline across restarts.
set -u
WS="${NPP_WORKSPACE:-/workspace}"
BATCH="${NPP_BATCH:-}"
OUT="$WS/out"
REPO="$WS/EarthquakeNPP/Experiments/AutoSTPP"
PER_CONFIG=5400
mkdir -p "$OUT"

finish() {
  {
    nvidia-smi 2>&1 || true
  } > "$OUT/nvidia-smi.txt"
  python -V > "$OUT/python.txt" 2>&1 || true
  pip freeze > "$OUT/pip-freeze.txt" 2>&1 || true
  git -C "$WS/EarthquakeNPP" submodule status > "$OUT/submodules.txt" 2>&1 || true
  tar czf "$WS/npp_out_${BATCH:-none}.tgz" -C "$WS" out
  exit 0
}

case "$BATCH" in
  A) LIMIT=12600 ;;
  B) LIMIT=18000 ;;
  C) LIMIT=9000 ;;
  D) LIMIT=18000 ;;
  *) echo "NPP_BATCH must be A, B, C or D" > "$OUT/error.txt"; finish ;;
esac
if [ -z "${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-}" ]; then
  echo "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD is not set" > "$OUT/error.txt"
  finish
fi

exec 9>"$WS/job.lock"
flock 9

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
  local left
  left=$(time_left)
  if [ "$left" -le 60 ]; then
    echo "skipped: no time left" > "$dir.skipped"
    return 1
  fi
  local lim=$(( left < PER_CONFIG ? left : PER_CONFIG ))
  mkdir -p "$dir"
  local t0 code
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
    local used=no newer=no clean=no
    grep -q "Using best checkpoint: output_data/$cfg/best.ckpt" "$dir/log.txt" && used=yes
    compgen -G "output_data/$cfg/best-v*.ckpt" > /dev/null || newer=yes
    [ -z "$(git status --porcelain -- "output_data/$cfg/best.ckpt")" ] && clean=yes
    if [ "$used" = yes ] && [ "$newer" = yes ] && [ "$clean" = yes ]; then
      echo "pass: tested best.ckpt=$used, no best-v*.ckpt=$newer, committed file unchanged=$clean" > "$dir/ckpt_check.txt"
    else
      echo "FAIL: tested best.ckpt=$used, no best-v*.ckpt=$newer, committed file unchanged=$clean" > "$dir/ckpt_check.txt"
    fi
  fi
  echo "exit=$code seconds=$(( $(date +%s) - t0 )) mode=$mode" > "$dir/status"
  cp "output_data/$cfg/augmented_catalog.csv" "$dir/" 2>/dev/null
  cp "output_data/$cfg"/best*.ckpt "$dir/" 2>/dev/null
  [ -f "output_data/$cfg/best.ckpt" ] && model_json "output_data/$cfg/best.ckpt" > "$dir/model.json" 2>> "$dir/log.txt"
  [ "$code" -eq 0 ] && [ -f "$dir/augmented_catalog.csv" ]
}

SEEDS="1553 1554 1555"
case "$BATCH" in
  A)
    run_config SanJac_10_smoke_deep_stpp_seed_1553 train || finish
    run_config SanJac_10_smoke_autoint_stpp_seed_1553 train || finish
    for d in SanJac_10 SCEDC_30 WHITE_06; do
      for s in $SEEDS; do run_config "${d}_autoint_stpp_seed_$s" test; done
    done
    for d in SanJac_10 SCEDC_30 SCEDC_30c WHITE_06; do
      for s in $SEEDS; do run_config "${d}_deep_stpp_seed_$s" train; done
    done
    ;;
  B)
    for s in $SEEDS; do run_config "SCEDC_30c_autoint_stpp_seed_$s" train; done
    for lr in 0p001 0p004 0p01; do run_config "SanJac_10_lr${lr}_autoint_stpp_seed_1553" train; done
    python - "$OUT" > "$OUT/lr_check.json" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
rates = {"0p001": 0.001, "0p004": 0.004, "0p01": 0.01}
val = {}
for tag in rates:
    f = out / f"SanJac_10_lr{tag}_autoint_stpp_seed_1553" / "model.json"
    val[tag] = json.loads(f.read_text())["best_val_nll"] if f.exists() else None
done = {k: v for k, v in val.items() if v is not None}
win = min(done, key=done.get) if len(done) == len(rates) else None
print(json.dumps({"val_nll": val, "winner": win, "winner_rate": rates.get(win),
                  "batch_C_needed": (win is not None and win != "0p004"),
                  "complete": len(done) == len(rates)}, indent=1))
PY
    ;;
  C)
    case "${NPP_LR:-}" in
      0p001|0p01) ;;
      *) echo "batch C needs NPP_LR=0p001 or 0p01" > "$OUT/error.txt"; finish ;;
    esac
    for s in 1554 1555; do run_config "SanJac_10_lr${NPP_LR}_autoint_stpp_seed_$s" train; done
    ;;
  D)
    for d in SanJac_10 SCEDC_30; do
      for s in $SEEDS; do run_config "${d}_autoint_stpp_seed_$s" train; done
    done
    ;;
esac
finish
