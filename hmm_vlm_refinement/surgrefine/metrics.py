"""Phase / tool metrics and correction statistics.

Phase metrics follow the common Cholec80 protocol (per-phase precision / recall /
Jaccard computed per video, averaged over phases, then over videos) and the
MS-TCN segmental metrics (Edit, F1@{10,25,50}). Note: many papers also report a
"relaxed" +-10 s boundary version from the official MATLAB script; we report the
strict version only.
"""
from __future__ import annotations

import numpy as np

from .cholec80 import NUM_PHASES, NUM_TOOLS
from .predictions import segments


def _phase_prj(gt, pred):
    P, R, J = [], [], []
    for c in range(NUM_PHASES):
        g, p = gt == c, pred == c
        if not g.any() and not p.any():
            continue
        tp = (g & p).sum()
        P.append(tp / p.sum() if p.any() else np.nan)
        R.append(tp / g.sum() if g.any() else np.nan)
        J.append(tp / (g | p).sum())
    P, R, J = map(np.asarray, (P, R, J))
    with np.errstate(invalid="ignore", divide="ignore"):
        F1 = np.where((P + R) > 0, 2 * P * R / (P + R), 0.0)
    return np.nanmean(P), np.nanmean(R), np.nanmean(J), np.nanmean(F1)


def _levenshtein(a, b):
    d = np.zeros((len(a) + 1, len(b) + 1))
    d[:, 0] = np.arange(len(a) + 1)
    d[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return d[-1, -1]


def edit_score(gt, pred):
    a = [s[0] for s in segments(pred)]
    b = [s[0] for s in segments(gt)]
    return (1 - _levenshtein(a, b) / max(len(a), len(b), 1)) * 100


def f1_at_k(gt, pred, overlap):
    ps, gs = segments(pred), segments(gt)
    used = np.zeros(len(gs), bool)
    tp = fp = 0
    for lab, s, e in ps:
        best_iou, best_j = 0.0, -1
        for j, (gl, gs_, ge) in enumerate(gs):
            if gl != lab:
                continue
            inter = max(0, min(e, ge) - max(s, gs_))
            union = max(e, ge) - min(s, gs_)
            iou = inter / union
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= overlap and not used[best_j]:
            tp += 1
            used[best_j] = True
        else:
            fp += 1
    fn = len(gs) - used.sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec) * 100


def phase_metrics(gt, pred) -> dict:
    gt, pred = np.asarray(gt), np.asarray(pred)
    P, R, J, F1 = _phase_prj(gt, pred)
    return {
        "acc": (gt == pred).mean() * 100,
        "prec": P * 100, "rec": R * 100, "jacc": J * 100, "f1": F1 * 100,
        "edit": edit_score(gt, pred),
        "f1@10": f1_at_k(gt, pred, 0.10), "f1@25": f1_at_k(gt, pred, 0.25), "f1@50": f1_at_k(gt, pred, 0.50),
        "n_seg": len(segments(pred)), "n_seg_gt": len(segments(gt)),
    }


def tool_metrics(gt, pred) -> dict:
    """gt, pred: [T, 7] binary. Macro F1 over tools that appear in gt."""
    f1s = []
    for k in range(NUM_TOOLS):
        g, p = gt[:, k] == 1, pred[:, k] == 1
        if not g.any():
            continue
        tp = (g & p).sum()
        prec = tp / max(p.sum(), 1)
        rec = tp / g.sum()
        f1s.append(0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return {"tool_f1": np.mean(f1s) * 100 if f1s else np.nan, "tool_acc": (gt == pred).mean() * 100}


def correction_stats(gt, ref, new) -> dict:
    """How a refinement changed a reference prediction.
    correction precision = changed frames that became correct / changed frames
    regression rate      = changed frames that were correct before / changed frames
    """
    gt, ref, new = map(np.asarray, (gt, ref, new))
    changed = ref != new
    n = changed.sum()
    fixed = (changed & (new == gt)).sum()
    broken = (changed & (ref == gt)).sum()
    return {
        "changed_frames": int(n),
        "corr_prec": fixed / n * 100 if n else np.nan,
        "regress": broken / n * 100 if n else np.nan,
        "net_gain": int(fixed - broken),
    }


def aggregate(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    out = {}
    for k in keys:
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        if k in ("changed_frames", "net_gain", "queries"):
            out[k] = np.nansum(vals)
        else:
            out[k] = np.nanmean(vals)
            out[k + "_std"] = np.nanstd(vals)
    return out
