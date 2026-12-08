#!/bin/bash
#SBATCH --job-name=surg-base
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Frames + ResNet-50 + TCN + classical baselines. ~3-5 h.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"; source jobs/env.sh
[ -d "$DATA/labels" ] || python scripts/prepare_cholec80.py --root "$CHOLEC80" --out "$DATA" --workers 8
[ -d runs/base/pred_resnet ] || python scripts/train_framenet.py --data "$DATA" --out runs/base --epochs 4 --workers 8
[ -d runs/base/pred_tcn ] || python scripts/train_tcn.py --base runs/base --data "$DATA" --epochs 100
for B in resnet tcn; do python scripts/run_baselines.py --pred runs/base/pred_$B --data "$DATA" --out runs/bl_$B; done
python scripts/evaluate.py --data "$DATA" --ref runs/base/pred_tcn --md results/baselines_tcn.md --method \
  ResNet=runs/base/pred_resnet TCN=runs/base/pred_tcn Median=runs/bl_tcn/median HMM=runs/bl_tcn/hmm HMM-causal=runs/bl_tcn/hmm_causal
