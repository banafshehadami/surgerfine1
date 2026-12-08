#!/usr/bin/env bash
# End-to-end smoke test on synthetic data (CPU, ~1 min). Uses the oracle test double instead of a VLM.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
D=$(mktemp -d)
$PY tests/make_synthetic.py --out "$D"
TR="video01 video02 video03"; TE="video04 video05 video06"

# temporal model on synthetic features
$PY scripts/train_tcn.py --base "$D/base" --data "$D" --epochs 30 \
    --train-videos $TR --val-videos $TE --pred-videos $TE

# baselines + refinement on the noisy base predictions
$PY scripts/run_baselines.py --pred "$D/pred_base" --data "$D" --out "$D/bl" --train-videos $TR
$PY scripts/refine.py --pred "$D/pred_base" --data "$D" --out "$D/vlm_oracle" --videos $TE \
    --backend oracle --oracle-error 0.2 --cache "$D/cache.jsonl" --refine-tools
$PY scripts/refine.py --pred "$D/pred_base" --data "$D" --out "$D/vlm_oracle_noimg" --videos $TE \
    --backend oracle --oracle-error 0.2 --cache "$D/cache.jsonl" --no-image --causal

$PY scripts/refine.py --pred "$D/pred_base" --data "$D" --out "$D/vlm_oracle_hmm" --videos $TE \
    --backend oracle --oracle-error 0.2 --cache "$D/cache.jsonl" --init "$D/bl/hmm"

$PY scripts/evaluate.py --data "$D" --ref "$D/pred_base" --method \
    Raw="$D/pred_base" Median="$D/bl/median" Mode="$D/bl/mode" ConfHold="$D/bl/conf_hold" \
    Rules="$D/bl/rules" HMM="$D/bl/hmm" HMMcausal="$D/bl/hmm_causal" \
    Oracle="$D/vlm_oracle" OracleOnHMM="$D/vlm_oracle_hmm" OracleNoImgCausal="$D/vlm_oracle_noimg" TCN="$D/base/pred_tcn"
echo "--- sample query prompt ---"
$PY - "$D" <<'EOF'
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from surgrefine.predictions import load_pred
from surgrefine.refiner import RefineConfig, suspicious_segments, build_query
D = Path(sys.argv[1]); d = load_pred(D / "pred_base", "video04")
cfg = RefineConfig(refine_tools=True)
P = d["phase_probs"]; lab = P.argmax(1)
l, s, e = suspicious_segments(lab, P, cfg)[0]
print(build_query("video04", lab, P, d["tool_probs"], l, s, e, cfg, D / "frames").prompt)
EOF
echo "OK ($D)"
