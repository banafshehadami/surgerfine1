#!/bin/bash
#SBATCH --job-name=cholec-all-cues
#SBATCH --gres=gpu:1
#SBATCH --constraint=gmem48|gmem80
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --output=object_cues_full/cues-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?}"
dir=object_cues_full
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/cholec-full-cues.XXXXXX")
trap 'rm -r -- "$work"' EXIT
py="$HOME/llm_eval/open_models_20261106/env/modern_vlm_v1/venv/bin/python"
mkdir "$work/config"
export YOLO_CONFIG_DIR="$work/config" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$py" -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: --no-deps --target "$work/deps" 'ultralytics==8.4.21' 'opencv-python-headless==4.13.0.92' 'ultralytics-thop==2.0.18' 'polars==1.39.3' 'polars-runtime-32==1.39.3'
curl --fail --location --silent --show-error --max-time 180 'https://huggingface.co/cesaraha/yolov8s-surgical-instrument-detection-cholec80/resolve/c1f30aa/yolov8s_cholec80.pt' -o "$work/yolo.pt"
printf 'd6b0512e4f8fbc4a6d66689c25c76a2deb35baab69a237ba154896f942fd3c09  %s\n' "$work/yolo.pt" | sha256sum -c -
curl --fail --location --silent --show-error --retry 2 --max-time 240 --max-filesize 240000000 'https://github.com/mhjd/cholecseg8k-deeplabv3/releases/download/deeplabv3-baseline-checkpoint/best_deeplabv3_resnet50.pth' -o "$work/deep.pth"
printf '3e30b6aba22ca81fa1a468dae0dfb80f1e1d0efb3ff3285000d0fb1e9a12ff9c  %s\n' "$work/deep.pth" | sha256sum -c -
PYTHONPATH="$work/deps" "$py" "$dir/full_yolo.py" detect "$dir/yolo" "$work/yolo.pt"
"$py" "$dir/full_anatomy.py" predict "$dir/anatomy" "$work/deep.pth"
