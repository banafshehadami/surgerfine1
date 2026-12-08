"""Evidence packets: which predicted segments to query, and what evidence to show.

A *packet* is one JSON record describing one predicted phase segment that the
trigger policy selected. It contains only information available to the
refiner at inference time (base-model predictions, confidences, tool
probabilities, frame paths). Ground truth is never stored in a packet.

Trigger policy (segment level):
    a predicted segment is queried if   length < min_len   OR   mean confidence < conf_thr.

Context:
    anchors = nearest predicted segment before / after with length >= min_len
              (stable predictions; flicker segments in between are skipped).
    causal  = no information after the end of the queried segment is used
              (no next anchor, no "after" timeline, no "after" frames).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from surgrefine.cholec80 import PHASES, TOOLS, frame_path
from surgrefine.predictions import segments


def _mmss(sec: int) -> str:
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


def find_anchor(segs, i: int, min_len: int, direction: int):
    j = i + direction
    while 0 <= j < len(segs):
        lab, s, e = segs[j]
        if e - s >= min_len:
            return j
        j += direction
    return None


def select_segments(segs, conf, min_len: int, conf_thr: float, skip_first: bool = False):
    """Indices of predicted segments that trigger a query."""
    out = []
    for i, (lab, s, e) in enumerate(segs):
        if skip_first and i == 0:
            continue
        short = (e - s) < min_len
        lowc = conf_thr > 0 and float(conf[s:e].mean()) < conf_thr
        if short or lowc:
            out.append(i)
    return out


def _even(s: int, e: int, n: int) -> list[int]:
    """n evenly spaced seconds strictly inside [s, e)."""
    if e <= s or n <= 0:
        return []
    if e - s <= n:
        return list(range(s, e))
    step = (e - s) / n
    return sorted({int(s + step * (k + 0.5)) for k in range(n)})


def build_video_packets(video: str, pred: dict, frames_dir: Path | None, *, min_len=60, conf_thr=0.0,
                        n_seg_frames=4, n_ctx_frames=2, ctx_window=30, causal=False,
                        n_timeline=6) -> list[dict]:
    phase_pred = pred["phase_pred"]
    probs = pred["phase_probs"]
    conf = probs.max(1)
    tool_probs = pred.get("tool_probs")
    T = len(phase_pred)
    segs = segments(phase_pred)
    packets = []
    for i in select_segments(segs, conf, min_len, conf_thr):
        lab, s, e = segs[i]
        pa = find_anchor(segs, i, min_len, -1)
        na = None if causal else find_anchor(segs, i, min_len, +1)
        mean_p = probs[s:e].mean(0)
        top = np.argsort(-mean_p)[:3]

        cands = [PHASES[lab]]
        for j in ([pa] if pa is not None else []) + ([na] if na is not None else []):
            cands.append(PHASES[segs[j][0]])
        cands += [PHASES[k] for k in top[:2]]
        cands = list(dict.fromkeys(cands))[:4]

        frames = []
        if pa is not None:
            _, ps, pe = segs[pa]
            for t in _even(max(ps, pe - ctx_window), pe, n_ctx_frames):
                frames.append({"sec": t, "role": "before"})
        for t in _even(s, e, n_seg_frames):
            frames.append({"sec": t, "role": "segment"})
        if na is not None:
            _, ns, ne = segs[na]
            for t in _even(ns, min(ne, ns + ctx_window), n_ctx_frames):
                frames.append({"sec": t, "role": "after"})
        for f in frames:
            f["file"] = f"{video}/{f['sec']:06d}.jpg"
            if frames_dir is not None:
                f["exists"] = frame_path(frames_dir, video, f["sec"]).exists()

        before = [(PHASES[l], e2 - s2) for l, s2, e2 in segs[max(0, i - n_timeline):i]]
        after = [] if causal else [(PHASES[l], e2 - s2) for l, s2, e2 in segs[i + 1:i + 1 + n_timeline // 2]]

        def anchor(j):
            if j is None:
                return None
            l, a, b = segs[j]
            return {"phase": PHASES[l], "start": int(a), "end": int(b)}

        pk = {
            "qid": f"{video}_s{i:03d}",
            "video": video,
            "seg_idx": i,
            "start": int(s), "end": int(e), "length": int(e - s),
            "start_mmss": _mmss(s), "end_mmss": _mmss(e),
            "video_len": None if causal else int(T),
            "pred_phase": PHASES[lab],
            "mean_conf": round(float(conf[s:e].mean()), 3),
            "mean_probs": {PHASES[k]: round(float(mean_p[k]), 3) for k in top},
            "prev_anchor": anchor(pa),
            "next_anchor": anchor(na),
            "prev_frame_phase": PHASES[phase_pred[s - 1]] if s > 0 else None,
            "next_frame_phase": (PHASES[phase_pred[e]] if e < T else None) if not causal else None,
            "candidates": cands,
            "timeline_before": before,
            "timeline_after": after,
            "frames": frames,
            "causal": causal,
        }
        if tool_probs is not None:
            tp = tool_probs[s:e].mean(0)
            pk["tool_probs"] = {TOOLS[k]: round(float(tp[k]), 2) for k in range(len(TOOLS))}
        packets.append(pk)
    return packets
