#!/bin/bash
# Validation-only tuning of the VLM refiner on top of HMM (videos 41-48; test videos 49-80 are never touched).
# Each config is a run dir under runs/val/; responses come from the shared cache when the prompt matches.
# Usage: bash jobs/02b_val_tuning.sh            (all configs, then results/val_tuning.md)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"; source jobs/env.sh
MODEL=${MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
VALS="video41 video42 video43 video44 video45 video46 video47 video48"
CACHE=runs/vlm_cache.jsonl

R() {  # R <name> <flags...>
  name=$1; shift
  [ -f runs/val/$name/summary.json ] && return
  before=$(wc -l < $CACHE)
  python scripts/refine.py --pred runs/base/pred_tcn --data "$DATA" --out runs/val/$name --backend hf \
    --model "$MODEL" --videos $VALS --max-queries 30 --init runs/bl_tcn/hmm "$@" 2>&1 | grep -E "^\{" || true
  echo "$name: $(( $(wc -l < $CACHE) - before )) new VLM calls"
}

# step 2/3: current prompt (v1), threshold x min-len sweep
for M in 30 60; do for T in 0.5 0.7 0.8 0.9; do
  R v1_t${T/./}_m$M --prompt v1 --threshold $T --min-len $M
done; done
# step 4: prompt variants at the chosen threshold / min-len (set by the caller, default 0.5 / 30)
T=${BEST_T:-0.5}; M=${BEST_M:-30}
R v2_t${T/./}_m$M --prompt v2 --threshold $T --min-len $M
R v3_t${T/./}_m$M --prompt v3 --threshold $T --min-len $M

mkdir -p results
args=(HMM=runs/bl_tcn/hmm)
for d in runs/val/v*_t*_m*; do args+=("$(basename $d)=$d"); done
python scripts/evaluate.py --data "$DATA" --split val --ref runs/bl_tcn/hmm --method "${args[@]}" \
  --md results/val_tuning_raw.md --csv results/val_tuning.csv
