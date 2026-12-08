#!/bin/bash
#SBATCH --job-name=surg-pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# VLM pilot: 2 VALIDATION videos (41, 42), 10 queries each. Tune the prompt / thresholds on val only,
# never on test videos (49-80). Read the output before launching 03.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"; source jobs/env.sh
MODEL=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
rm -rf runs/pilot
python scripts/refine.py --pred runs/base/pred_tcn --data "$DATA" --out runs/pilot --backend hf --model "$MODEL" \
  --videos video41 video42 --max-queries 10 --init runs/bl_tcn/hmm
python scripts/show_queries.py runs/pilot --data "$DATA"
python scripts/evaluate.py --data "$DATA" --split val --ref runs/bl_tcn/hmm --method HMM=runs/bl_tcn/hmm Pilot=runs/pilot
