#!/bin/bash
# Template for a SLURM GPU cluster. Replace every <...> with your cluster's values.
#SBATCH --job-name=vlm-refine
#SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# usage: sbatch slurm/query_vlm.sbatch <packets.jsonl> <run_dir> [inputs] [model]
PACKETS=${1:?packets file}
OUT=${2:?run dir}
INPUTS=${3:-full}
MODEL=${4:-Qwen/Qwen2.5-VL-7B-Instruct}

module load <cuda-or-anaconda-module>        # if your cluster uses modules
source activate <your-env>                   # or: conda activate <your-env>
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

cd "$(dirname "$0")/.."
mkdir -p logs
nvidia-smi
python scripts/query_vlm.py --packets "$PACKETS" --out "$OUT" --backend hf \
    --model "$MODEL" --inputs "$INPUTS" --prompt v2
