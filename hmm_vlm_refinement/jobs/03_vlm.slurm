#!/bin/bash
#SBATCH --job-name=surg-vlm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# All VLM runs + ablations + tables. Resumable: resubmit if it times out (responses are cached).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"; source jobs/env.sh
TUNED="--prompt v1 --threshold 0.8 --min-len 60" VLM_ARGS="--backend hf --model ${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}" bash run_all.sh
# don't overwrite an audit sheet that may already be filled in
[ -f runs/vlm_hmm/audit.csv ] || python scripts/show_queries.py runs/vlm_hmm --data "$DATA" --audit 10
