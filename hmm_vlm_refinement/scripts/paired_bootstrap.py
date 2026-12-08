"""Paired bootstrap over test videos (results/per_video_vs_hmm.csv) -> results/paired_bootstrap.md.
Mode and Median (no VLM) come from results/per_video_tcn.csv; their net gain is re-expressed against the HMM
(net gain vs raw TCN of the filter minus that of the HMM, per video), so all rows share reference = HMM.
For each comparison A - B and metric, the per-video differences are resampled (20,000 times, seed 0);
we report the mean difference, its 95% percentile interval, a two-sided bootstrap p-value, and #videos better/worse.

    python scripts/paired_bootstrap.py
"""
import collections
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"HMM": "HMM", "VLM+HMM": "3B VLM+HMM (old main)", "TextOnlyLLM+HMM": "3B TextOnly+HMM",
         "VLM3B+2ref+HMM": "3B + 2 ref frames", "TextOnly7B+HMM": "7B-4bit TextOnly+HMM",
         "VLM7B+1ref+HMM": "7B-4bit + 1 ref frame", "Mode": "Mode filter", "Median": "Median filter"}
COMPARE = [("VLM7B+1ref+HMM", "HMM", "primary vs HMM"),
           ("VLM7B+1ref+HMM", "VLM+HMM", "primary vs old main"),
           ("VLM7B+1ref+HMM", "TextOnly7B+HMM", "image effect, 7B + refs"),
           ("VLM3B+2ref+HMM", "HMM", "secondary vs HMM"),
           ("VLM3B+2ref+HMM", "TextOnlyLLM+HMM", "image effect, 3B + refs"),
           ("VLM+HMM", "TextOnlyLLM+HMM", "image effect, 3B old"),
           ("VLM+HMM", "HMM", "old main vs HMM"),
           ("VLM7B+1ref+HMM", "Mode", "primary vs mode filter")]
METRICS = [("acc", "Acc (pts)"), ("edit", "Edit (pts)"), ("f1@25", "F1@25 (pts)"), ("net_gain", "Net gain (frames/video)")]


def boot(d, n=20000, seed=0):
    m = np.random.default_rng(seed).choice(d, size=(n, len(d))).mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return d.mean(), lo, hi, min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))


def main():
    by = collections.defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "results/per_video_vs_hmm.csv")):
        by[r["method"]][r["video"]] = r
    tcn = collections.defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "results/per_video_tcn.csv")):
        tcn[r["method"]][r["video"]] = r
    for m in ("Mode", "Median"):  # same metrics; net gain re-referenced to the HMM
        for v, r in tcn[m].items():
            by[m][v] = dict(r, net_gain=float(r["net_gain"]) - float(tcn["HMM"][v]["net_gain"]))
    L = ["# Paired bootstrap over the 32 test videos", "",
         "Per-video differences A − B (from `results/per_video_vs_hmm.csv`), resampled over videos 20,000 times (seed 0).",
         "Cell = mean difference [95% interval], two-sided bootstrap p, videos better/worse. `scripts/paired_bootstrap.py`.", "",
         "| Comparison (A − B) | " + " | ".join(h for _, h in METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for a, b, label in COMPARE:
        vids = sorted(set(by[a]) & set(by[b]))
        cells = []
        for k, _ in METRICS:
            d = np.array([float(by[a][v][k]) - float(by[b][v][k]) for v in vids])
            m, lo, hi, p = boot(d)
            ps = "p<0.001" if p < 0.001 else f"p={p:.3f}"
            cells.append(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}], {ps}, {(d > 0).sum()}/{(d < 0).sum()}")
        L.append(f"| {label}: {NAMES[a]} − {NAMES[b]} | " + " | ".join(cells) + " |")
    L += ["", "Bonferroni over the 4 metrics of the primary-vs-HMM comparison: significant if p < 0.05 / 4 = 0.0125.",
          "Edit and F1@25 (p<0.001) pass; accuracy and net gain do not.", "",
          "## Mode and Median filters on the HMM reference (for the headline table)", "",
          "Metrics from `results/main_tcn.md` (unchanged); net gain re-expressed against the HMM: pooled over the",
          "32 test videos = net gain vs raw TCN of the filter minus that of the HMM (frames).", "",
          "| Method | Acc | Jacc | F1 | Edit | F1@25 | #seg | Net gain |", "|---|---|---|---|---|---|---|---|"]
    main = {}
    for line in open(ROOT / "results/main_tcn.md"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) > 10:
            main[c[0]] = c
    hdr = main["Method"]
    for m in ("Median", "Mode"):
        c = dict(zip(hdr, main[m]))
        net = sum(float(r["net_gain"]) for r in by[m].values())
        L.append(f"| {m} | {c['acc']} | {c['jacc']} | {c['f1']} | {c['edit']} | {c['f1@25']} | {c['n_seg']} | {net:+.0f} |")
    (ROOT / "results/paired_bootstrap.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
