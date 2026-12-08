"""Non-VLM post-processing baselines operating on phase probabilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from .cholec80 import ALLOWED_TRANSITIONS, NUM_PHASES, PHASE_TO_ID, PHASES, read_labels


def median_smooth(pred: np.ndarray, window: int = 31) -> np.ndarray:
    """Median filter on phase ids (phase ids are ordinal in Cholec80). Offline / centered."""
    return median_filter(pred, size=window, mode="nearest")


def mode_smooth(pred: np.ndarray, window: int = 31, causal: bool = False) -> np.ndarray:
    """Majority vote in a window. causal=True uses only the past `window` seconds."""
    T = len(pred)
    onehot = np.eye(NUM_PHASES)[pred]
    cs = np.vstack([np.zeros((1, NUM_PHASES)), np.cumsum(onehot, 0)])
    out = np.empty(T, dtype=np.int64)
    for t in range(T):
        if causal:
            s, e = max(0, t - window + 1), t + 1
        else:
            s, e = max(0, t - window // 2), min(T, t + window // 2 + 1)
        out[t] = (cs[e] - cs[s]).argmax()
    return out


def confidence_hold(probs: np.ndarray, tau: float = 0.7) -> np.ndarray:
    """Causal: keep the previous output whenever the max probability is below tau."""
    pred = probs.argmax(1)
    out = pred.copy()
    for t in range(1, len(pred)):
        if probs[t].max() < tau:
            out[t] = out[t - 1]
    return out


def rule_based(probs: np.ndarray, persist: int = 10) -> np.ndarray:
    """Causal workflow rule: switch phase only to an allowed next phase, and only after the
    model has predicted it for `persist` consecutive seconds (output lags by `persist` s)."""
    pred = probs.argmax(1)
    cur = pred[0]
    out = np.empty_like(pred)
    run_lab, run_len = None, 0
    for t, p in enumerate(pred):
        if p != cur and PHASES[p] in ALLOWED_TRANSITIONS[PHASES[cur]]:
            run_len = run_len + 1 if p == run_lab else 1
            run_lab = p
            if run_len >= persist:
                cur = p
                run_lab, run_len = None, 0
        else:
            run_lab, run_len = None, 0
        out[t] = cur
    return out


def estimate_transitions(labels_dir: Path, videos: list[str], eps: float = 1e-6) -> np.ndarray:
    A = np.full((NUM_PHASES, NUM_PHASES), eps)
    for v in videos:
        y, _ = read_labels(Path(labels_dir) / f"{v}.csv")
        np.add.at(A, (y[:-1], y[1:]), 1)
    return A / A.sum(1, keepdims=True)


def default_transitions(stay: float = 0.995) -> np.ndarray:
    A = np.full((NUM_PHASES, NUM_PHASES), 1e-8)
    for p, nxt in ALLOWED_TRANSITIONS.items():
        i = PHASE_TO_ID[p]
        A[i, i] = stay
        for q in nxt:
            A[i, PHASE_TO_ID[q]] = (1 - stay) / len(nxt)
    return A / A.sum(1, keepdims=True)


def hmm_decode(probs: np.ndarray, A: np.ndarray, causal: bool = False, prior=None) -> np.ndarray:
    """Viterbi (offline) or forward-filtering argmax (causal). Emissions = probs / class prior."""
    T = len(probs)
    prior = np.ones(NUM_PHASES) / NUM_PHASES if prior is None else prior
    logE = np.log(np.clip(probs / prior, 1e-12, None))
    logA = np.log(A)
    pi = np.full(NUM_PHASES, np.log(1e-6))
    pi[0] = 0.0  # videos start in Preparation
    if causal:
        alpha = pi + logE[0]
        out = [alpha.argmax()]
        for t in range(1, T):
            m = alpha[:, None] + logA
            alpha = np.logaddexp.reduce(m, axis=0) + logE[t]
            alpha -= alpha.max()
            out.append(alpha.argmax())
        return np.asarray(out)
    delta = pi + logE[0]
    back = np.zeros((T, NUM_PHASES), dtype=np.int64)
    for t in range(1, T):
        m = delta[:, None] + logA
        back[t] = m.argmax(0)
        delta = m.max(0) + logE[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = delta.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path
