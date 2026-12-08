"""Prediction files: one .npz per video per method.

Keys:
    phase_probs [T, 7] float   (may be one-hot for methods that output hard labels)
    phase_pred  [T]    int
    tool_probs  [T, 7] float   (optional)
    tool_pred   [T, 7] int     (optional)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_pred(out_dir: Path, video: str, phase_probs=None, phase_pred=None, tool_probs=None, tool_pred=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = {}
    if phase_probs is not None:
        d["phase_probs"] = np.asarray(phase_probs, dtype=np.float32)
        if phase_pred is None:
            phase_pred = d["phase_probs"].argmax(1)
    d["phase_pred"] = np.asarray(phase_pred, dtype=np.int64)
    if tool_probs is not None:
        d["tool_probs"] = np.asarray(tool_probs, dtype=np.float32)
        if tool_pred is None:
            tool_pred = (d["tool_probs"] >= 0.5).astype(np.int64)
    if tool_pred is not None:
        d["tool_pred"] = np.asarray(tool_pred, dtype=np.int64)
    np.savez_compressed(out_dir / f"{video}.npz", **d)


def load_pred(pred_dir: Path, video: str) -> dict:
    with np.load(Path(pred_dir) / f"{video}.npz") as z:
        return {k: z[k] for k in z.files}


def list_videos(pred_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(pred_dir).glob("video*.npz"))


def segments(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Run-length encode -> list of (label, start, end_exclusive)."""
    out = []
    if len(labels) == 0:
        return out
    start = 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[start]:
            out.append((int(labels[start]), start, t))
            start = t
    return out
