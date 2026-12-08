"""Stage 2: train a causal MS-TCN (TeCNO-style) on the ResNet features.

    python scripts/train_tcn.py --base runs/base --data data --epochs 100

Writes <base>/pred_tcn/videoXX.npz for val+test videos (tool predictions are copied
from the ResNet head so the evidence packet has both phase and instruments).
Takes a few minutes on GPU, ~15-30 min on CPU.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import SPLITS  # noqa: E402
from surgrefine.data import FeatureVideoDataset  # noqa: E402
from surgrefine.models import MSTCN, mstcn_loss  # noqa: E402
from surgrefine.predictions import load_pred, save_pred  # noqa: E402


def run_video(model, feats, dev):
    x = feats.T.unsqueeze(0).to(dev)  # [1, D, T]
    return model(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("runs/base"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--offline", action="store_true", help="non-causal (uses future frames)")
    ap.add_argument("--name", default="pred_tcn")
    ap.add_argument("--train-videos", nargs="*", default=None)
    ap.add_argument("--val-videos", nargs="*", default=None)
    ap.add_argument("--pred-videos", nargs="*", default=None)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_dir, labels = a.base / "features", a.data / "labels"
    tr_v = a.train_videos or SPLITS["train"]
    va_v = a.val_videos or SPLITS["val"]
    pr_v = a.pred_videos or (SPLITS["val"] + SPLITS["test"])
    tr = FeatureVideoDataset(feat_dir, labels, tr_v)
    va = FeatureVideoDataset(feat_dir, labels, va_v)
    in_dim = tr[0][1].shape[1]
    model = MSTCN(in_dim=in_dim, causal=not a.offline).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    best, ckpt = -1.0, a.base / f"{a.name}.pt"

    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for i in torch.randperm(len(tr)).tolist():
            _, f, y = tr[i]
            outs = run_video(model, f, dev)
            loss = mstcn_loss(outs, y.unsqueeze(0).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            c = n = 0
            for _, f, y in va:
                pred = run_video(model, f, dev)[-1].argmax(1).squeeze(0).cpu()
                c += (pred == y).sum().item()
                n += len(y)
        acc = c / max(n, 1)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), ckpt)
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep}: loss {tot / len(tr):.4f} val acc {acc:.4f} (best {best:.4f})", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()
    ds = FeatureVideoDataset(feat_dir, labels, pr_v)
    with torch.no_grad():
        for v, f, _ in ds:
            probs = F.softmax(run_video(model, f, dev)[-1], 1).squeeze(0).T.cpu().numpy()
            tool_probs = None
            rp = a.base / "pred_resnet" / f"{v}.npz"
            if rp.exists():
                tool_probs = load_pred(a.base / "pred_resnet", v).get("tool_probs")
                if tool_probs is not None:
                    tool_probs = tool_probs[: len(probs)]
            save_pred(a.base / a.name, v, phase_probs=probs, tool_probs=tool_probs)
    print(f"saved predictions for {len(ds)} videos to {a.base / a.name}")


if __name__ == "__main__":
    main()
