#!/usr/bin/env bash
# Pod setup, run by the runpods skill as: --setup "timeout 45m bash /workspace/npp/setup_pod.sh".
# Idempotent: `run` repeats it after a dropped SSH connection.
set -euo pipefail
WS="${NPP_WORKSPACE:-/workspace}"
cd "$WS"

if ! command -v make >/dev/null || ! python3.11 -c "import ensurepip" 2>/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq make python3.11-venv
fi

[ -d EarthquakeNPP/.git ] || git clone -q https://github.com/ss15859/EarthquakeNPP.git
git -C EarthquakeNPP checkout -q 26d18048e1ca8ff2b02c7016b993de48ed0760f5
git -C EarthquakeNPP submodule update --init Experiments/AutoSTPP
test "$(git -C EarthquakeNPP/Experiments/AutoSTPP rev-parse HEAD)" = "e3526bd0a875f7c3be24592817a7b648766c424f"

[ -x venv/bin/python ] || python3.11 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q -r npp/requirements-pod.txt

cp SCEDC_30_clean.csv EarthquakeNPP/Datasets/SCEDC/SCEDC_30_clean.csv
cp npp/configs/*.yaml EarthquakeNPP/Experiments/AutoSTPP/configs/
echo "setup done: $(venv/bin/python -V), torch $(venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"
