"""Non-VLM temporal baselines on top of base-model phase predictions."""
from __future__ import annotations

import numpy as np

from surgrefine.cholec80 import NUM_PHASES, transition_matrix


def median_filter(pred: np.ndarray, w: int = 15) -> np.ndarray:
    """Offline (centered) majority filter. Uses future frames."""
    h = w // 2
    xp = np.pad(pred, (h, h), mode="edge")
    return np.array([np.bincount(xp[i:i + w], minlength=NUM_PHASES).argmax() for i in range(len(pred))])


def causal_mode_filter(pred: np.ndarray, w: int = 15) -> np.ndarray:
    """Online majority over the last w seconds (past only)."""
    return np.array([np.bincount(pred[max(0, i - w + 1):i + 1], minlength=NUM_PHASES).argmax()
                     for i in range(len(pred))])


def viterbi(probs: np.ndarray, start_penalty: float = 5.0) -> np.ndarray:
    """Offline HMM decoding: emissions = base-model probabilities, transitions = allowed workflow (hard)."""
    A = transition_matrix()
    la = np.where(A > 0, 0.0, -1e9)
    lp = np.log(probs + 1e-8)
    T = len(lp)
    start = np.full(NUM_PHASES, -start_penalty)
    start[:2] = 0.0                                    # video starts with Preparation or Calot dissection
    d = lp[0] + start
    bp = np.zeros((T, NUM_PHASES), dtype=np.int64)
    for t in range(1, T):
        s = d[:, None] + la
        bp[t] = s.argmax(0)
        d = s.max(0) + lp[t]
    out = np.zeros(T, dtype=np.int64)
    out[-1] = d.argmax()
    for t in range(T - 1, 0, -1):
        out[t - 1] = bp[t, out[t]]
    return out


def online_viterbi(probs: np.ndarray, start_penalty: float = 5.0) -> np.ndarray:
    """Causal HMM filtering: at each t, the best path ending at t (forward pass only, no backtracking)."""
    A = transition_matrix()
    la = np.where(A > 0, 0.0, -1e9)
    lp = np.log(probs + 1e-8)
    start = np.full(NUM_PHASES, -start_penalty)
    start[:2] = 0.0
    d = lp[0] + start
    out = [int(d.argmax())]
    for t in range(1, len(lp)):
        d = (d[:, None] + la).max(0) + lp[t]
        out.append(int(d.argmax()))
    return np.asarray(out, dtype=np.int64)
