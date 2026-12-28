#!/usr/bin/env bash
# Prepares a Linux machine (GPU or CPU). Safe to run again. Costs nothing by itself; it neither rents servers nor calls paid services.
#   VENV=~/cctv-venv CCTV_WEIGHTS=~/weights bash tools/gpu_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${VENV:-$HOME/cctv-venv}"
export CCTV_WEIGHTS="${CCTV_WEIGHTS:-$HOME/weights}"
command -v ffmpeg >/dev/null || { apt-get update -qq && apt-get install -y -qq ffmpeg; }
# --system-site-packages keeps the PyTorch of a GPU image, which already matches its driver
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install -q -e ".[models,detectors,dev]"
"$VENV/bin/pip" install -q --no-deps "facexlib==0.3.0"
"$VENV/bin/python" -m cctv_pipeline fetch-weights retinaface SCUNet_psnr SwinIR_psnr_x4 ${EXTRA_MODELS:-}
"$VENV/bin/python" -m cctv_pipeline doctor
"$VENV/bin/python" -m pytest -q -p no:cacheprovider
"$VENV/bin/python" -m cctv_pipeline bench SCUNet_psnr SwinIR_psnr_x4 --out bench_this_machine.json
echo "Ready: source $VENV/bin/activate && export CCTV_WEIGHTS=$CCTV_WEIGHTS && python -m cctv_pipeline run INPUT --config configs/default.yaml --out runs/NAME"
