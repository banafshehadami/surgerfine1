"""Fig. 1 (pipeline) and Fig. 4 (qualitative examples) for the report and slides.

    python scripts/make_pipeline_fig.py --out report/figs

pipeline.png : four panels (a) base models, (b) triggers, (c) evidence packet -> frozen VLM, (d) validator.
examples.png : the 3 frames the VLM saw for one helpful and one harmful change (rows from runs/vlm_hmm/audit.csv),
               with the VLM's evidence sentence and the audit judgment.
"""
import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

# same phase colours as scripts/make_figs.py
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, MUTED, LINE, PANEL = "#0b0b0b", "#6b6a65", "#b9b8b0", "#f6f5f1"
RED, GREEN, GREY = "#c62828", "#2e7d32", "#9e9e9e"
ROOT = Path(__file__).resolve().parents[1]


def box(ax, x, y, w, h, text, fc="white", ec=LINE, fs=8, bold=False, color=INK, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=INK, ls="-", lw=1.1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def bar(ax, x, y, w, h, segs, outline=None):
    """Phase timeline bar; segs = [(fraction, phase_idx)], outline = (start_frac, end_frac)."""
    cx = x
    for f, p in segs:
        ax.add_patch(Rectangle((cx, y), w * f, h, fc=COLORS[p], ec="none"))
        cx += w * f
    if outline:
        a, b = outline
        ax.add_patch(Rectangle((x + w * a, y - 0.006), w * (b - a), h + 0.012, fc="none", ec=RED, lw=1.6))


def pipeline(out):
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panels = [(0.010, "(a) Base models (frozen)"), (0.262, "(b) Suspicious-segment triggers"),
              (0.514, "(c) Evidence packet  →  frozen VLM"), (0.766, "(d) Validator and apply")]
    pw = 0.224
    for x, t in panels:
        ax.add_patch(FancyBboxPatch((x, 0.05), pw, 0.86, boxstyle="round,pad=0.004,rounding_size=0.015",
                                    fc=PANEL, ec="none"))
        ax.text(x + 0.008, 0.945, t, fontsize=10.5, fontweight="bold", color=INK, va="center")
    for i in range(3):
        x = panels[i][0] + pw
        arrow(ax, x + 0.002, 0.48, x + 0.026, 0.48, lw=1.6)

    timeline = [(0.07, 0), (0.22, 1), (0.03, 2), (0.08, 1), (0.10, 2), (0.25, 3), (0.08, 4), (0.12, 5), (0.05, 6)]

    # (a) base models
    x0 = 0.022
    for i in range(4):
        ax.add_patch(Rectangle((x0 + i * 0.047, 0.80), 0.042, 0.075, fc="#7a4b3a", ec="white", lw=1.5))
    ax.text(x0 + 0.095, 0.775, "Cholec80 video, 1 fps", ha="center", va="top", fontsize=7.5, color=MUTED)
    arrow(ax, x0 + 0.095, 0.745, x0 + 0.095, 0.715)
    box(ax, x0, 0.635, 0.19, 0.08, "ResNet-50\n(phase + tool heads)", fs=8)
    arrow(ax, x0 + 0.095, 0.635, x0 + 0.095, 0.585)
    ax.text(x0 + 0.1, 0.61, "2048-d features", fontsize=7, color=MUTED, va="center")
    box(ax, x0, 0.505, 0.19, 0.08, "causal MS-TCN\n(2 stages)", fs=8)
    arrow(ax, x0 + 0.095, 0.505, x0 + 0.095, 0.455)
    ax.text(x0 + 0.1, 0.48, "per-second phase probs", fontsize=7, color=MUTED, va="center")
    box(ax, x0, 0.375, 0.19, 0.08, "HMM (Viterbi)\noptional init", fs=8)
    arrow(ax, x0 + 0.095, 0.375, x0 + 0.095, 0.325)
    bar(ax, x0, 0.27, 0.19, 0.05, timeline)
    ax.text(x0 + 0.095, 0.245, "phase timeline to refine", ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.text(x0 + 0.095, 0.13, "tool presence p(tool) also\ngoes to the evidence packet (c)", ha="center",
            va="center", fontsize=7.5, color=MUTED, style="italic")
    ax.text(x0 + 0.095, 0.075, "no training at refinement time", ha="center", fontsize=7.5, color=INK,
            fontweight="bold")

    # (b) triggers
    x0 = 0.274
    bar(ax, x0, 0.70, 0.20, 0.07, timeline)
    # confidence curve
    import numpy as np
    t = np.linspace(0, 1, 200)
    c = 0.85 + 0.08 * np.sin(t * 25) - 0.35 * np.exp(-((t - 0.58) / 0.04) ** 2)
    ax.plot(x0 + 0.20 * t, 0.56 + 0.10 * c, color=INK, lw=1)
    ax.plot([x0, x0 + 0.2], [0.56 + 0.06, 0.56 + 0.06], color=MUTED, lw=0.8, ls="--")
    ax.text(x0 + 0.202, 0.62, "0.6", fontsize=6.5, color=MUTED, va="center")
    ax.text(x0, 0.545, "confidence (max prob.)", fontsize=7, color=MUTED, va="top")
    # outlines: short sliver (0.29-0.32), low conf (0.55-0.61), invalid transition (0.32-0.40: P2 after P3)
    for a, b in [(0.29, 0.32), (0.40, 0.50), (0.32, 0.40)]:
        ax.add_patch(Rectangle((x0 + 0.2 * a, 0.694), 0.2 * (b - a), 0.082, fc="none", ec=RED, lw=1.5))
    trig = [("1", "short  (< min_len = 60 s)"), ("2", "low confidence  (mean < 0.6)"),
            ("3", "invalid transition  (e.g. P2 after P3)")]
    for i, (n, s) in enumerate(trig):
        y = 0.43 - i * 0.065
        ax.add_patch(plt.Circle((x0 + 0.012, y), 0.009, fc=RED, ec="none"))
        ax.text(x0 + 0.012, y, n, ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        ax.text(x0 + 0.03, y, s, fontsize=8, va="center", color=INK)
    ax.text(x0 + 0.1, 0.14, "segments ranked;\nat most 60 queries per video", ha="center", va="center",
            fontsize=7.5, color=MUTED, style="italic")

    # (c) evidence packet
    x0 = 0.526
    ax.add_patch(FancyBboxPatch((x0, 0.47), 0.20, 0.42, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc="white", ec=RED, lw=1.3))
    rows = ["3 frames from the segment", "timeline ± 10 min", "top-3 phase probabilities",
            "instruments with p ≥ 0.5", "workflow rules P1→P2→…→P7"]
    for i, r in enumerate(rows):
        y = 0.845 - i * 0.078
        if i == 0:
            for k in range(3):
                ax.add_patch(Rectangle((x0 + 0.012 + k * 0.028, y - 0.018), 0.024, 0.036, fc="#7a4b3a", ec="none"))
            ax.text(x0 + 0.1, y, "1. 3 frames\n    from segment", fontsize=7.5, va="center")
        else:
            ax.text(x0 + 0.012, y, f"{i + 1}. {r}", fontsize=7.5, va="center")
    arrow(ax, x0 + 0.1, 0.47, x0 + 0.1, 0.43)
    box(ax, x0, 0.35, 0.20, 0.08, "Qwen2.5-VL-3B-Instruct\nfrozen, greedy", fs=8, bold=True)
    arrow(ax, x0 + 0.1, 0.35, x0 + 0.1, 0.31)
    box(ax, x0, 0.18, 0.20, 0.13,
        '{"phase": "ClippingCutting",\n "confidence": 0.8,\n "evidence": "a clipper applies\n  clips to the cystic duct"}',
        fc="#fbfaf6", fs=7, color=INK)
    ax.text(x0 + 0.1, 0.135, "answer restricted to candidates\n{current, top-2, previous, next}",
            ha="center", va="center", fontsize=7.5, color=MUTED, style="italic")
    ax.text(x0 + 0.1, 0.075, "(JSON shown is illustrative)", ha="center", fontsize=6.5, color=MUTED)

    # (d) validator
    x0 = 0.778
    box(ax, x0, 0.76, 0.20, 0.09, "valid JSON?  phase in candidates?\n0 ≤ conf ≤ 1?", fs=7.5)
    arrow(ax, x0 + 0.15, 0.76, x0 + 0.15, 0.71, color=GREY)
    box(ax, x0 + 0.105, 0.645, 0.095, 0.065, "no → keep\noriginal", fc="#eeeeee", fs=7.5, color=MUTED)
    arrow(ax, x0 + 0.05, 0.76, x0 + 0.05, 0.58)
    ax.text(x0 + 0.057, 0.67, "yes", fontsize=7.5, color=INK)
    box(ax, x0, 0.50, 0.20, 0.08, "conf ≥ τ (0.8)  and\nphase ≠ current?", fs=7.5)
    arrow(ax, x0 + 0.15, 0.50, x0 + 0.15, 0.455, color=GREY)
    box(ax, x0 + 0.105, 0.39, 0.095, 0.065, "no → keep\n(declined)", fc="#eeeeee", fs=7.5, color=MUTED)
    arrow(ax, x0 + 0.05, 0.50, x0 + 0.05, 0.34)
    ax.text(x0 + 0.057, 0.41, "yes", fontsize=7.5, color=INK)
    box(ax, x0, 0.28, 0.20, 0.06, "relabel whole segment", fc="#e8f3e9", ec=GREEN, fs=8, color=GREEN, bold=True)
    fixed = [(0.07, 0), (0.22, 1), (0.03, 1), (0.08, 1), (0.10, 2), (0.25, 3), (0.08, 4), (0.12, 5), (0.05, 6)]
    bar(ax, x0, 0.19, 0.20, 0.05, fixed)
    ax.add_patch(Rectangle((x0 + 0.2 * 0.29, 0.184), 0.2 * 0.03, 0.062, fc="none", ec=GREEN, lw=1.6))
    ax.text(x0 + 0.1, 0.165, "refined timeline", ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.text(x0 + 0.1, 0.09, "every decision + evidence + frames\nlogged → explanation audit; responses cached",
            ha="center", va="center", fontsize=7, color=MUTED, style="italic")

    fig.savefig(out / "pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def examples(out, audit):
    rows = {(r["video"], r["start"]): r for r in csv.DictReader(open(audit))}
    picks = [("helpful", rows[("video72", "88")], GREEN), ("harmful", rows[("video76", "957")], RED)]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 6.4), gridspec_kw={"hspace": 0.9, "wspace": 0.03})
    for (kind, r, col), axr in zip(picks, axes):
        for a, p in zip(axr, r["images"].split()):
            a.imshow(mpimg.imread(p))
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_edgecolor(col)
                s.set_linewidth(2)
            a.set_xlabel(f"t = {int(Path(p).stem)} s", fontsize=8, color=MUTED, labelpad=2)
        title = (f"{kind.upper()}  {r['video']}, {r['start']}–{r['end']} s:  {r['orig']} → {r['new']}"
                 f"  (conf {r['conf']}; ground truth {r['gt']})")
        ev = textwrap.fill(f"VLM evidence: “{r['evidence']}”", 115)
        axr[0].set_title(title, loc="left", fontsize=9, color=col, fontweight="bold", pad=14 + 11 * ev.count("\n") + 10)
        axr[0].text(0, 1.04, ev, transform=axr[0].transAxes, fontsize=8, color=INK, style="italic", va="bottom")
        verdict = {"y": "matches the frames", "n": "does NOT match the frames", "partial": "partly matches"}[
            r["evidence_matches_image (y/n)"]]
        axr[0].text(0, -0.2, textwrap.fill(f"Audit: evidence {verdict}. {r['notes']}", 115),
                    transform=axr[0].transAxes, fontsize=8, color=MUTED, va="top")
    fig.savefig(out / "examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "report" / "figs"))
    ap.add_argument("--audit", default=str(ROOT / "runs" / "vlm_hmm" / "audit.csv"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pipeline(out)
    examples(out, a.audit)
    print("wrote", out / "pipeline.png", out / "examples.png")
