#!/bin/bash
# Nov 24-27: try to make the VLM use the images. VALIDATION ONLY (videos 41-48); test is never touched here.
# Same setting as the chosen config (prompt v1, threshold 0.8, min_len 60, on top of HMM, max 30 queries/video),
# changing one thing at a time. Finished runs (summary.json present) are skipped; responses are cached.
#   bash jobs/04_val_improve.sh [stage...]      stages: base A B C B3 C3 table   (default: all)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"; source jobs/env.sh
VALS="video41 video42 video43 video44 video45 video46 video47 video48"
CACHE=runs/vlm_cache.jsonl
M3=Qwen/Qwen2.5-VL-3B-Instruct
M7=Qwen/Qwen2.5-VL-7B-Instruct
OUT=runs/val_improve
mkdir -p $OUT logs

R() {  # R <name> <model> <flags...>
  name=$1; model=$2; shift 2
  if [ -f $OUT/$name/summary.json ]; then echo "$name: done"; return; fi
  echo "== $name ($(date +%H:%M))"
  python scripts/refine.py --pred runs/base/pred_tcn --data "$DATA" --out $OUT/$name --backend hf \
    --model "$model" --videos $VALS --max-queries 30 --init runs/bl_tcn/hmm \
    --prompt v1 --threshold 0.8 --min-len 60 "$@" 2>&1 | grep -E "^\{|Error|error|Traceback" || true
}

stages=${*:-base A B C B3 C3 table}
for st in $stages; do case $st in
  base) # the baseline to beat is runs/val/v1_t08_m60 (3B, images); add its text-only twin for the image gap
        R 3b_noimg $M3 --no-image ;;
  A)    R 7b4 $M7 --quant 4bit
        R 7b4_noimg $M7 --quant 4bit --no-image ;;
  B)    R 7b4_ref1 $M7 --quant 4bit --ref-frames 1
        R 7b4_ref2 $M7 --quant 4bit --ref-frames 2 ;;
  C)    R 7b4_votes3 $M7 --quant 4bit --votes 3 ;;
  B3)   R 3b_ref1 $M3 --ref-frames 1
        R 3b_ref2 $M3 --ref-frames 2 ;;
  C3)   R 3b_votes3 $M3 --votes 3 ;;
  table) python scripts/val_improve_table.py ;;
esac; done
