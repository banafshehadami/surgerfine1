"""Create a tiny fake Cholec80 (already at 1 fps) + noisy base-model predictions,
so the whole pipeline can be tested without the real dataset or a GPU.

    python tests/make_synthetic.py --out /tmp/synth
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import NUM_PHASES, NUM_TOOLS, write_labels  # noqa: E402
from surgrefine.predictions import save_pred  # noqa: E402

COLORS = np.random.RandomState(0).randint(0, 255, (NUM_PHASES, 3))


def fake_video(rng, T):
    order = [0, 1, 2, 3, 4, 5, 6]
    if rng.rand() < 0.5:
        order = [0, 1, 2, 3, 5, 4, 6]
    lens = rng.dirichlet(np.ones(len(order)) * 3) * T
    lens = np.maximum(lens.astype(int), 20)
    y = np.concatenate([np.full(l, p) for p, l in zip(order, lens)])[:T]
    if len(y) < T:
        y = np.concatenate([y, np.full(T - len(y), order[-1])])
    tools = np.zeros((T, NUM_TOOLS), dtype=np.int64)
    tools[:, 0] = rng.rand(T) < 0.8
    tools[np.isin(y, [1, 3]), 2] = 1
    tools[y == 2, 4] = 1
    tools[y == 4, 6] = 1
    tools[y == 5, 5] = 1
    return y, tools


def noisy_probs(rng, y, flip=0.08, burst=6):
    T = len(y)
    logits = rng.randn(T, NUM_PHASES) * 0.6
    logits[np.arange(T), y] += 2.5
    # inject short wrong bursts (what the refiner is supposed to fix)
    for _ in range(int(T * flip / burst)):
        s = rng.randint(0, T - burst)
        wrong = rng.randint(NUM_PHASES)
        logits[s:s + burst, wrong] += 4.0
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--videos", type=int, default=6)
    ap.add_argument("--T", type=int, default=400)
    a = ap.parse_args()
    rng = np.random.RandomState(1)
    proj = rng.randn(NUM_PHASES, 64)  # shared class->feature mapping across videos
    for i in range(1, a.videos + 1):
        v = f"video{i:02d}"
        y, tools = fake_video(rng, a.T)
        write_labels(a.out / "labels" / f"{v}.csv", y, tools)
        fd = a.out / "frames" / v
        fd.mkdir(parents=True, exist_ok=True)
        for t in range(a.T):
            img = np.zeros((32, 32, 3), np.uint8) + COLORS[y[t]].astype(np.uint8)
            Image.fromarray(img).save(fd / f"{t:06d}.jpg")
        P = noisy_probs(rng, y)
        tp = np.clip(tools * 0.8 + rng.rand(a.T, NUM_TOOLS) * 0.35, 0, 1)
        save_pred(a.out / "pred_base", v, phase_probs=P, tool_probs=tp)
        feats = (np.eye(NUM_PHASES)[y] @ proj + 2 * rng.randn(a.T, 64)).astype(np.float16)
        (a.out / "base" / "features").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.out / "base" / "features" / f"{v}.npz", features=feats)
    print(f"synthetic data in {a.out}")


if __name__ == "__main__":
    main()
