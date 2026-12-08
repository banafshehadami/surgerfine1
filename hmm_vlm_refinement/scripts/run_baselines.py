"""Classical post-processing baselines on a base model's predictions.

    python scripts/run_baselines.py --pred runs/base/pred_tcn --data data --out runs/baselines_tcn

Writes one sub-directory per baseline: median, mode, mode_causal, conf_hold, rules, hmm, hmm_causal.
The HMM transition matrix is estimated from the TRAINING videos' labels.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine import baselines as B  # noqa: E402
from surgrefine.cholec80 import NUM_PHASES, SPLITS, read_labels  # noqa: E402
from surgrefine.predictions import list_videos, load_pred, save_pred  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=int, default=31)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--persist", type=int, default=10)
    ap.add_argument("--train-videos", nargs="*", default=None)
    a = ap.parse_args()

    tr = a.train_videos or SPLITS["train"]
    labels = a.data / "labels"
    have = [v for v in tr if (labels / f"{v}.csv").exists()]
    A = B.estimate_transitions(labels, have) if have else B.default_transitions()
    prior = np.bincount(np.concatenate([read_labels(labels / f"{v}.csv")[0] for v in have]),
                        minlength=NUM_PHASES) if have else np.ones(NUM_PHASES)
    prior = prior / prior.sum()

    for v in list_videos(a.pred):
        d = load_pred(a.pred, v)
        P, raw = d["phase_probs"], d["phase_pred"]
        tool = d.get("tool_pred")
        outs = {
            "median": B.median_smooth(raw, a.window),
            "mode": B.mode_smooth(raw, a.window),
            "mode_causal": B.mode_smooth(raw, a.window, causal=True),
            "conf_hold": B.confidence_hold(P, a.tau),
            "rules": B.rule_based(P, a.persist),
            "hmm": B.hmm_decode(P, A, prior=prior),
            "hmm_causal": B.hmm_decode(P, A, causal=True, prior=prior),
        }
        for name, lab in outs.items():
            save_pred(a.out / name, v, phase_pred=lab, tool_pred=tool)
    print(f"wrote {len(outs)} baselines for {len(list_videos(a.pred))} videos to {a.out}")


if __name__ == "__main__":
    main()
