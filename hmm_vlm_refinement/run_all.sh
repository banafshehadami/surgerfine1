#!/usr/bin/env bash
# Every experiment for the report, in order. Run on a GPU node from the repo root.
#   CHOLEC80=/path/to/cholec80 bash run_all.sh
# Each step is skipped if its output already exists, so the script can be re-run after a crash.
set -euo pipefail
PY=${PY:-python}
DATA=${DATA:-data}
VLM_ARGS=${VLM_ARGS:---backend hf --model Qwen/Qwen2.5-VL-3B-Instruct}   # 7B bf16 does not fit in 16 GB
# Tuned on validation videos 41-48 only (jobs/02b_val_tuning.sh, results/val_tuning.md): original prompt,
# apply a change only at VLM confidence >= 0.8, query segments shorter than 60 s. Later flags override these.
TUNED=${TUNED:---prompt v1 --threshold 0.8 --min-len 60}
# faster alternative: start `vllm serve Qwen/Qwen2.5-VL-7B-Instruct --limit-mm-per-prompt image=4` and use
# VLM_ARGS="--backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct"

# 1. data (1 fps frames + labels)
[ -d "$DATA/labels" ] || $PY scripts/prepare_cholec80.py --root "${CHOLEC80:?set CHOLEC80}" --out "$DATA" --workers 8

# 2. base models: ResNet-50 (frame-level, base model #1) and causal MS-TCN (base model #2)
[ -d runs/base/pred_resnet ] || $PY scripts/train_framenet.py --data "$DATA" --out runs/base --epochs 4
[ -d runs/base/pred_tcn ]    || $PY scripts/train_tcn.py --base runs/base --data "$DATA" --epochs 100

# 3. classical baselines for both base models
for B in resnet tcn; do
  [ -d runs/bl_$B ] || $PY scripts/run_baselines.py --pred runs/base/pred_$B --data "$DATA" --out runs/bl_$B
done

# 4. VLM refinement on the TCN predictions. Headline = vlm_hmm (VLM on top of HMM, tuned flags).
#    Every ablation also starts from HMM with the tuned flags, so it differs from vlm_hmm by exactly one factor.
R() { name=$1; shift; [ -f runs/$name/summary.json ] || $PY scripts/refine.py --pred runs/base/pred_tcn --data "$DATA" --out runs/$name $VLM_ARGS $TUNED "$@"; }
H="--init runs/bl_tcn/hmm"
R vlm_hmm       $H                            # headline: full method on top of HMM smoothing
R vlm_noimg_hmm $H --no-image                 # text-only LLM (same model, no frames)
R vlm_notime    $H --no-timeline              # no timeline context
R vlm_norules   $H --no-rules                 # no workflow rules
R vlm_noconf    $H --no-conf                  # no model confidences
R vlm_notools   $H --no-tools                 # no instrument detector scores
R vlm_free      $H --free-answer              # no candidate restriction
R vlm_th05      $H --threshold 0.5            # less selective application (old default)
R vlm_tools     $H --refine-tools             # joint phase + instrument refinement
R vlm_causal    --causal --init runs/bl_tcn/hmm_causal   # online setting: causal HMM init, past-only timeline
# extra rows: no HMM init (raw TCN), and base-model generality on the ResNet predictions
R vlm_full
[ -f runs/vlm_full_resnet/summary.json ] || $PY scripts/refine.py --pred runs/base/pred_resnet --data "$DATA" --out runs/vlm_full_resnet $VLM_ARGS $TUNED

# 5. tables
mkdir -p results
$PY scripts/evaluate.py --data "$DATA" --ref runs/base/pred_tcn --md results/main_tcn.md --csv results/main_tcn.csv \
  --per-video results/per_video_tcn.csv --method \
  Raw=runs/base/pred_tcn Median=runs/bl_tcn/median Mode=runs/bl_tcn/mode ConfHold=runs/bl_tcn/conf_hold \
  Rules=runs/bl_tcn/rules HMM=runs/bl_tcn/hmm HMM-causal=runs/bl_tcn/hmm_causal \
  TextOnlyLLM+HMM=runs/vlm_noimg_hmm VLM=runs/vlm_full VLM+HMM=runs/vlm_hmm VLM-causal=runs/vlm_causal
# ablations: all start from HMM, so measure against HMM
$PY scripts/evaluate.py --data "$DATA" --ref runs/bl_tcn/hmm --md results/ablations.md --csv results/ablations.csv --method \
  HMM=runs/bl_tcn/hmm Full=runs/vlm_hmm NoImage=runs/vlm_noimg_hmm NoTimeline=runs/vlm_notime NoRules=runs/vlm_norules \
  NoConf=runs/vlm_noconf NoTools=runs/vlm_notools FreeAnswer=runs/vlm_free Thresh0.5=runs/vlm_th05 JointTools=runs/vlm_tools
$PY scripts/evaluate.py --data "$DATA" --ref runs/base/pred_resnet --md results/main_resnet.md --csv results/main_resnet.csv --method \
  Raw=runs/base/pred_resnet Median=runs/bl_resnet/median HMM=runs/bl_resnet/hmm VLM=runs/vlm_full_resnet
# headline table: everything measured against the HMM output it starts from
$PY scripts/evaluate.py --data "$DATA" --ref runs/bl_tcn/hmm --md results/main_vs_hmm.md --csv results/main_vs_hmm.csv \
  --per-video results/per_video_vs_hmm.csv --method \
  HMM=runs/bl_tcn/hmm VLM+HMM=runs/vlm_hmm TextOnlyLLM+HMM=runs/vlm_noimg_hmm \
  HMM-causal=runs/bl_tcn/hmm_causal VLM-causal=runs/vlm_causal
echo "done -> results/"
