"""Non-VLM temporal baselines: median filter, causal mode filter, HMM (offline Viterbi / online filtering).

    python scripts/run_baselines.py --pred data/predictions/tcn \
        --split val --out runs/baselines/tcn

Writes <out>/<name>/videoXX.npz (tool predictions copied unchanged) and prints a summary table.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA  # noqa: E402
from refine.baselines import causal_mode_filter, median_filter, online_viterbi, viterbi  # noqa: E402
from refine.evaluation import HEADER, fmt_row, quick_eval  # noqa: E402
from surgrefine.cholec80 import SPLITS  # noqa: E402
from surgrefine.predictions import list_videos, load_pred, save_pred  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=DATA / "predictions" / "tcn")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--labels", type=Path, default=DATA / "labels")
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    have = set(list_videos(a.pred))
    vids = [v for v in SPLITS[a.split] if v in have]
    methods = {
        f"median{a.window}_offline": lambda p: median_filter(p["phase_pred"], a.window),
        f"mode{a.window}_causal": lambda p: causal_mode_filter(p["phase_pred"], a.window),
        "hmm_offline": lambda p: viterbi(p["phase_probs"]),
        "hmm_causal": lambda p: online_viterbi(p["phase_probs"]),
    }
    base = {v: load_pred(a.pred, v) for v in vids}
    print(HEADER)
    print(fmt_row("base", quick_eval(base, base, a.labels)))
    for name, fn in methods.items():
        new = {}
        for v, p in base.items():
            pp = fn(p)
            new[v] = {"phase_pred": pp, "phase_probs": p["phase_probs"], "tool_probs": p.get("tool_probs")}
            # keep the base probabilities so the smoothed output can itself be a base for the VLM
            save_pred(a.out / name, v, phase_probs=p["phase_probs"], phase_pred=pp, tool_probs=p.get("tool_probs"))
        print(fmt_row(name, quick_eval(new, base, a.labels)))
    print(f"wrote {a.out}/<method>/")


if __name__ == "__main__":
    main()
