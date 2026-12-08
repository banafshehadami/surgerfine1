"""Append the compact "Improvements" table (test, vs HMM) and the image effect per model size to results/main_vs_hmm.md.
Run after scripts/evaluate.py has (re)written results/main_vs_hmm.md and .csv (see the evaluate.py call in run_all.sh).

    python scripts/improve_summary.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surgrefine.cholec80 import PHASES, read_labels  # noqa: E402

ROWS = [("HMM", "HMM", None), ("3B VLM+HMM (old main)", "VLM+HMM", "vlm_hmm"),
        ("3B TextOnly+HMM", "TextOnlyLLM+HMM", "vlm_noimg_hmm"), ("3B + 2 ref frames (secondary)", "VLM3B+2ref+HMM", "vlm3b_ref2_hmm"),
        ("7B-4bit TextOnly+HMM", "TextOnly7B+HMM", "vlm7b_noimg_hmm"),
        ("7B-4bit + 1 ref frame (primary)", "VLM7B+1ref+HMM", "vlm7b_ref1_hmm")]
GT = {}


def gt(v):
    if v not in GT:
        GT[v] = read_labels(ROOT / "data/labels" / f"{v}.csv")[0]
    return GT[v]


def kinds(run):
    c = Counter()
    for line in open(ROOT / "runs" / run / "queries.jsonl"):
        r = json.loads(line)
        g = gt(r["video"])[r["start"]:r["end"]]
        m = PHASES[Counter(g.tolist()).most_common(1)[0][0]]
        if r["applied"]:
            c["helpful" if r["new"] == m else ("harmful" if r["orig"] == m else "w2w")] += 1
    return c


def per_video(run):
    """per-video net gain (frames) and accuracy difference vs HMM."""
    net, dacc = [], []
    for f in sorted((ROOT / "runs" / run).glob("video*.npz")):
        p = np.load(f)["phase_pred"]
        q = np.load(ROOT / "runs/bl_tcn/hmm" / f.name)["phase_pred"]
        g = gt(f.stem)[:len(p)]
        d = p != q
        net.append(int((d & (p == g)).sum() - (d & (q == g)).sum()))
        dacc.append(100 * ((p == g).mean() - (q == g).mean()))
    return np.array(net), np.array(dacc)


def boot_ci(x, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ev = {r["method"]: r for r in csv.DictReader(open(ROOT / "results/main_vs_hmm.csv"))}
    f1 = lambda x: f"{float(x):.1f}" if x not in ("", "nan") and float(x) == float(x) else "-"  # noqa: E731
    L = ["", "## Improvements (Nov 24): reference frames and a 4-bit 7B model, test, reference = HMM", "",
         "Pre-registered before these test runs: `results/preregistration.md` (primary = 7B-4bit + 1 ref frame).",
         "Settings as the main run (prompt v1, threshold 0.8, min_len 60, on HMM, max 60 queries/video). 7B = Qwen2.5-VL-7B-Instruct",
         "in 4-bit bitsandbytes NF4; ref frames = labelled frames of each candidate phase from training videos 1-40.", "",
         "| Method | Acc | Edit | F1@25 | Net gain | Corr. prec % | Regress % | Helpful / harmful / wrong→wrong | Videos +/− | Δacc [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    nets = {}
    for name, key, run in ROWS:
        e = ev[key]
        if run is None:
            L.append(f"| {name} | {f1(e['acc'])} | {f1(e['edit'])} | {f1(e['f1@25'])} | 0 | - | - | - | - | - |")
            continue
        k = kinds(run)
        net, dacc = per_video(run)
        nets[run] = int(float(e["net_gain"]))
        lo, hi = boot_ci(dacc)
        L.append(f"| {name} | {f1(e['acc'])} | {f1(e['edit'])} | {f1(e['f1@25'])} | {int(float(e['net_gain'])):+d} | "
                 f"{f1(e['corr_prec'])} | {f1(e['regress'])} | {k['helpful']} / {k['harmful']} / {k['w2w']} | "
                 f"{(net > 0).sum()}/{(net < 0).sum()} | {dacc.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    L += ["", "Image effect = net gain (VLM with images) − net gain (same model, text only), test:",
          f"- 3B, plain frames (old main): {nets['vlm_hmm']:+d} − ({nets['vlm_noimg_hmm']:+d}) = "
          f"**{nets['vlm_hmm'] - nets['vlm_noimg_hmm']:+d} frames**",
          f"- 3B + 2 ref frames: {nets['vlm3b_ref2_hmm']:+d} − ({nets['vlm_noimg_hmm']:+d}) = "
          f"**{nets['vlm3b_ref2_hmm'] - nets['vlm_noimg_hmm']:+d} frames**",
          f"- 7B-4bit + 1 ref frame: {nets['vlm7b_ref1_hmm']:+d} − ({nets['vlm7b_noimg_hmm']:+d}) = "
          f"**{nets['vlm7b_ref1_hmm'] - nets['vlm7b_noimg_hmm']:+d} frames**",
          f"- model size alone (text only, 7B − 3B): {nets['vlm7b_noimg_hmm']:+d} − ({nets['vlm_noimg_hmm']:+d}) = "
          f"{nets['vlm7b_noimg_hmm'] - nets['vlm_noimg_hmm']:+d} frames", ""]
    p = ROOT / "results/main_vs_hmm.md"
    txt = p.read_text().split("\n## Improvements")[0].rstrip("\n") + "\n"
    p.write_text(txt + "\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
