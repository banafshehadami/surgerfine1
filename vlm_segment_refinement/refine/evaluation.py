"""Quick in-memory evaluation (same metric code as the team's evaluate.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from surgrefine.cholec80 import read_labels
from surgrefine.metrics import correction_stats, phase_metrics, tool_metrics

KEYS = ["acc", "jacc", "prec", "rec", "f1", "edit", "f1@10", "f1@50", "n_seg", "tool_f1",
        "changed_frames", "corr_prec", "regress", "net_gain"]


def quick_eval(preds: dict, refs: dict, labels_dir: Path) -> dict:
    """preds/refs: {video: pred dict}. Returns mean metrics over videos (sums for frame counts)."""
    rows = []
    for v, p in preds.items():
        gt_p, gt_t = read_labels(Path(labels_dir) / f"{v}.csv")
        ref = refs[v]["phase_pred"]
        n = min(len(gt_p), len(p["phase_pred"]), len(ref))
        r = phase_metrics(gt_p[:n], p["phase_pred"][:n])
        if "tool_probs" in p:
            r.update(tool_metrics(gt_t[:n], (p["tool_probs"][:n] >= 0.5).astype(int)))
        r.update(correction_stats(gt_p[:n], ref[:n], p["phase_pred"][:n]))
        rows.append(r)
    out = {}
    for k in KEYS:
        vals = np.asarray([r.get(k, np.nan) for r in rows], dtype=float)
        out[k] = float(np.nansum(vals)) if k in ("changed_frames", "net_gain") else (
            float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan"))
    # pooled over all changed frames (frame-weighted; videos without changes do not count)
    ch = np.asarray([r["changed_frames"] for r in rows], dtype=float)
    fixed = np.nansum([r["corr_prec"] * r["changed_frames"] / 100 for r in rows if r["changed_frames"]])
    broken = np.nansum([r["regress"] * r["changed_frames"] / 100 for r in rows if r["changed_frames"]])
    n = ch.sum()
    out["corr_prec"] = 100 * fixed / n if n else float("nan")
    out["regress"] = 100 * broken / n if n else float("nan")
    return out


def fmt_row(name: str, m: dict) -> str:
    def f(k, d=1):
        x = m.get(k, float("nan"))
        return "-" if x != x else (f"{x:.0f}" if d == 0 else f"{x:.{d}f}")
    return (f"| {name} | {f('acc')} | {f('jacc')} | {f('f1')} | {f('edit')} | {f('f1@50')} | {f('n_seg', 0)} | "
            f"{f('tool_f1')} | {f('changed_frames', 0)} | {f('corr_prec')} | {f('regress')} | {f('net_gain', 0)} |")


HEADER = ("| Method | acc | jacc | f1 | edit | f1@50 | n_seg | tool_f1 | changed | corr_prec | regress | net_gain |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|")
