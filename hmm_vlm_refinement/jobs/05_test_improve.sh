#!/bin/bash
# TEST runs of the improved variants; settings were fixed on validation videos 41-48 before the test run.
# Same settings as the main run vlm_hmm (run_all.sh): prompt v1, threshold 0.8, min_len 60, on HMM, max 60 queries/video.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"; source jobs/env.sh
TUNED="--prompt v1 --threshold 0.8 --min-len 60 --init runs/bl_tcn/hmm --max-queries 60"
R() { name=$1; shift; [ -f runs/$name/summary.json ] && { echo "$name: done"; return; }
      echo "== $name ($(date +%H:%M))"
      python scripts/refine.py --pred runs/base/pred_tcn --data "$DATA" --out runs/$name --backend hf $TUNED "$@" 2>&1 \
        | grep -E "^\{|Error|Traceback" || true; }
R vlm7b_ref1_hmm  --model Qwen/Qwen2.5-VL-7B-Instruct --quant 4bit --ref-frames 1 --seed 0   # primary
R vlm7b_noimg_hmm --model Qwen/Qwen2.5-VL-7B-Instruct --quant 4bit --no-image                # 7B text-only control
R vlm3b_ref2_hmm  --model Qwen/Qwen2.5-VL-3B-Instruct --ref-frames 2 --seed 0                # secondary
echo "EXIT=0"
