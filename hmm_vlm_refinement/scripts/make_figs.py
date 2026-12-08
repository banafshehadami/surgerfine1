"""Report figures.

    python scripts/make_figs.py --data data --out report/figs [--videos video76 video58]

(a) timeline_<video>.png : GT / TCN / HMM / VLM+HMM phase strips for one test video, plus where VLM+HMM differs from HMM.
(b) bars_acc_edit.png     : test accuracy and Edit score of the main methods (from results/main_tcn.csv + main_vs_hmm.csv).
(c) slides_bars.png, slides_timeline_<video>.png : large-font versions for the slides (HMM, Mode, 3B, 7B + refs).
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import PHASES, read_labels  # noqa: E402

# categorical slots 1-7 of the dataviz reference palette (validated: CVD/normal-vision pass, contrast WARN -> labelled)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
SHORT = ["P1 Prep", "P2 Calot", "P3 Clip/Cut", "P4 GB dissect", "P5 Packaging", "P6 Clean/Coag", "P7 Retraction"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": "white", "axes.facecolor": "white"})


def runs(x):
    """(start, end, label) runs of a 1-D label array."""
    cut = np.flatnonzero(np.diff(x)) + 1
    s = np.r_[0, cut]
    e = np.r_[cut, len(x)]
    return [(a, b, int(x[a])) for a, b in zip(s, e)]


def timeline(video, data, out):
    gt = read_labels(data / "labels" / f"{video}.csv")[0]
    rows = [("Ground truth", gt),
            ("TCN (raw)", np.load(f"runs/base/pred_tcn/{video}.npz")["phase_pred"]),
            ("HMM", np.load(f"runs/bl_tcn/hmm/{video}.npz")["phase_pred"]),
            ("VLM+HMM", np.load(f"runs/vlm_hmm/{video}.npz")["phase_pred"])]
    n = min(len(y) for _, y in rows)  # same truncation as scripts/evaluate.py
    rows = [(name, y[:n]) for name, y in rows]
    gt = rows[0][1]
    hmm, vlm = rows[2][1], rows[3][1]
    fig, ax = plt.subplots(figsize=(10, 2.9))
    h, gap = 0.8, 1.0
    for i, (name, y) in enumerate(rows):
        yb = (len(rows) - i) * gap
        for a, b, k in runs(y):
            ax.barh(yb, b - a, left=a, height=h, color=COLORS[k], linewidth=0)
            if i == 0 and b - a > 0.045 * n:  # direct phase labels on the GT strip
                ax.text((a + b) / 2, yb, SHORT[k].split()[0], ha="center", va="center", fontsize=8,
                        color="#0b0b0b" if COLORS[k] == "#eda100" else "white")
        acc = (y == gt).mean() * 100
        ax.text(-0.01 * n, yb, name, ha="right", va="center", color=INK)
        ax.text(1.01 * n, yb, "" if i == 0 else f"{acc:.1f}%", ha="left", va="center", color=MUTED)
    # bottom row: frames where VLM+HMM differs from HMM, split by whether the change helped
    yb = 0.35
    diff = vlm != hmm
    for mask, col, lab in ((diff & (vlm == gt), "#0b0b0b", "changed, now correct"),
                           (diff & (hmm == gt), "#d03b3b", "changed, was correct"),
                           (diff & (vlm != gt) & (hmm != gt), MUTED, "changed, wrong both times")):
        for a, b, k in runs(mask.astype(int)):
            if k:
                ax.barh(yb, b - a, left=a, height=0.35, color=col, linewidth=0)
    ax.text(-0.01 * n, yb, "VLM changes", ha="right", va="center", color=INK)
    ax.set_xlim(0, n)
    ax.set_ylim(0, len(rows) * gap + 0.6)
    ax.set_yticks([])
    ax.set_xlabel("time (s, 1 fps)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    leg = [Patch(color=c, label=l) for c, l in zip(COLORS, SHORT)]
    leg += [Patch(color="#0b0b0b", label="change: now correct"), Patch(color="#d03b3b", label="change: was correct")]
    ax.legend(handles=leg, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=8)
    ax.set_title(f"{video} (test): phase timelines, accuracy on the right", loc="left", color=INK, fontsize=10)
    fig.savefig(out / f"timeline_{video}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def bars(out):
    tab = {}
    for f in ("results/main_tcn.csv", "results/main_vs_hmm.csv"):
        for r in csv.DictReader(open(f)):
            tab.setdefault(r["Method"] if "Method" in r else r["method"], r)
    order = ["Raw", "Median", "Mode", "HMM", "TextOnlyLLM+HMM", "VLM+HMM", "TextOnly7B+HMM", "VLM7B+1ref+HMM",
             "HMM-causal", "VLM-causal"]
    names = ["TCN raw", "Median", "Mode", "HMM", "3B text\nonly+HMM", "3B\nVLM+HMM", "7B text\nonly+HMM",
             "7B+1 ref\n+HMM", "HMM\n(causal)", "VLM\n(causal)"]

    def val(m, k):
        return float(str(tab[m][k]).split("±")[0])

    acc = [val(m, "acc") for m in order]
    edit = [val(m, "edit") for m in order]
    x = np.arange(len(order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 3.2))
    b1 = ax.bar(x - w / 2 - 0.01, acc, w, color=COLORS[0], label="Accuracy (%)")
    b2 = ax.bar(x + w / 2 + 0.01, edit, w, color=COLORS[1], label="Edit score")
    for bs in (b1, b2):
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}", ha="center",
                    va="bottom", fontsize=7, color="#52514e")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.axvline(7.5, color=GRID, linewidth=1)
    ax.text(8.5, 108, "online (causal)", ha="center", fontsize=7, color=MUTED, va="top")
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.12))
    fig.savefig(out / "bars_acc_edit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def slides_figs(data, out, video="video51"):
    """Large-font figures for the slides: bars (acc / Edit / F1@25) and a 4-row timeline strip."""
    tab = {}
    for f in ("results/main_tcn.csv", "results/main_vs_hmm.csv"):
        for r in csv.DictReader(open(f)):
            tab.setdefault(r["Method"] if "Method" in r else r["method"], r)
    order = ["HMM", "Mode", "VLM+HMM", "TextOnly7B+HMM", "VLM7B+1ref+HMM"]
    names = ["HMM\n(start)", "Mode filter\n(no VLM)", "3B VLM\n+HMM", "7B text\nonly+HMM", "7B + 1 ref\n+HMM"]
    mets = [("acc", "Accuracy %"), ("edit", "Edit"), ("f1@25", "F1@25")]
    with plt.rc_context({"font.size": 15}):
        fig, ax = plt.subplots(figsize=(12, 4.6))
        x = np.arange(len(order))
        w = 0.27
        for j, (k, lab) in enumerate(mets):
            v = [float(str(tab[m][k]).split("±")[0]) for m in order]
            bs = ax.bar(x + (j - 1) * w, v, w * 0.95, color=COLORS[j], label=lab)
            for b in bs:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center",
                        va="bottom", fontsize=12, color="#52514e")
        ax.set_xticks(x, names)
        ax.set_ylim(60, 100)
        ax.set_yticks(range(60, 101, 10))
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.13))
        ax.text(1.0, -0.2, "y-axis starts at 60", transform=ax.transAxes, ha="right", fontsize=11, color=MUTED)
        fig.savefig(out / "slides_bars.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        gt = read_labels(data / "labels" / f"{video}.csv")[0]
        strip(out / f"slides_problem_{video}.png",
              [("Ground truth", gt), ("TCN (raw)", np.load(f"runs/base/pred_tcn/{video}.npz")["phase_pred"]),
               ("HMM", np.load(f"runs/bl_tcn/hmm/{video}.npz")["phase_pred"])])
        strip(out / f"slides_timeline_{video}.png",
              [("Ground truth", gt), ("HMM", np.load(f"runs/bl_tcn/hmm/{video}.npz")["phase_pred"]),
               ("3B VLM+HMM", np.load(f"runs/vlm_hmm/{video}.npz")["phase_pred"]),
               ("7B + 1 ref", np.load(f"runs/vlm7b_ref1_hmm/{video}.npz")["phase_pred"])])


def strip(path, rows):
    with plt.rc_context({"font.size": 15}):
        n = min(len(y) for _, y in rows)
        rows = [(name, y[:n]) for name, y in rows]
        gt = rows[0][1]
        fig, ax = plt.subplots(figsize=(12, 0.9 * len(rows) + 0.4))
        for i, (name, y) in enumerate(rows):
            yb = len(rows) - i
            for a, b, k in runs(y):
                ax.barh(yb, b - a, left=a, height=0.8, color=COLORS[k], linewidth=0)
            ax.text(-0.01 * n, yb, name, ha="right", va="center", color=INK)
            ax.text(1.01 * n, yb, "" if i == 0 else f"{(y == gt).mean() * 100:.1f}%", ha="left", va="center", color=MUTED)
        ax.set_xlim(0, n)
        ax.set_ylim(0.4, len(rows) + 0.5)
        ax.set_yticks([])
        ax.set_xlabel("time (s)")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, SHORT)], ncol=4, loc="upper center",
                  bbox_to_anchor=(0.5, -0.3), frameon=False, fontsize=12)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("report/figs"))
    ap.add_argument("--videos", nargs="+", default=["video76", "video58"])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for v in a.videos:
        timeline(v, a.data, a.out)
    bars(a.out)
    slides_figs(a.data, a.out)
    print("figures ->", a.out)
