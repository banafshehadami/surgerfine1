"""Stage 1: fine-tune a multi-task ResNet-50 (phase + tool presence) on the training videos,
then run it on ALL videos to save
    <out>/features/videoXX.npz      (2048-d features, used by the TCN)
    <out>/pred_resnet/videoXX.npz   (frame-level phase + tool predictions = base model #1)

    python scripts/train_framenet.py --data data --out runs/base --epochs 4 --batch 64

On one modern GPU, 4 epochs over the 40 training videos at 1 fps (~86k frames) with
stride 2 takes roughly 1-2 h; extraction of all 80 videos ~20 min.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import SPLITS  # noqa: E402
from surgrefine.data import FrameDataset  # noqa: E402
from surgrefine.models import FrameNet  # noqa: E402
from surgrefine.predictions import save_pred  # noqa: E402


def transforms(train: bool):
    import torchvision.transforms as T
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
    return T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), norm])


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    correct = total = 0
    for x, p, _, _, _ in loader:
        lp, _, _ = model(x.to(dev))
        correct += (lp.argmax(1).cpu() == p).sum().item()
        total += len(p)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/base"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--stride", type=int, default=2, help="train on every k-th second")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train-videos", nargs="*", default=None, help="override (for smoke tests)")
    ap.add_argument("--val-videos", nargs="*", default=None)
    ap.add_argument("--extract-videos", nargs="*", default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="load <out>/framenet.pt and only extract")
    a = ap.parse_args()

    frames, labels = a.data / "frames", a.data / "labels"
    tr_v = a.train_videos or SPLITS["train"]
    va_v = a.val_videos or SPLITS["val"]
    ex_v = a.extract_videos or (SPLITS["train"] + SPLITS["val"] + SPLITS["test"])
    dev = device()
    a.out.mkdir(parents=True, exist_ok=True)
    model = FrameNet(pretrained=not a.no_pretrained).to(dev)
    ckpt = a.out / "framenet.pt"

    if not a.skip_train:
        tr = FrameDataset(frames, labels, tr_v, transforms(True), stride=a.stride)
        va = FrameDataset(frames, labels, va_v, transforms(False), stride=5)
        # class-balanced phase weights (Cholec80 phases are very imbalanced)
        counts = np.bincount([it[3] for it in tr.items], minlength=7).astype(np.float64)
        w = torch.tensor(counts.sum() / (7 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
        dl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
        dv = DataLoader(va, a.batch, num_workers=a.workers)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
        best = -1
        for ep in range(a.epochs):
            model.train()
            t0, run = time.time(), 0.0
            for i, (x, p, t, _, _) in enumerate(dl):
                x, p, t = x.to(dev), p.to(dev), t.to(dev)
                lp, lt, _ = model(x)
                loss = F.cross_entropy(lp, p, weight=w) + F.binary_cross_entropy_with_logits(lt, t)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                run += loss.item()
                if i % 100 == 0:
                    print(f"ep {ep} it {i}/{len(dl)} loss {run / (i + 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
            acc = evaluate(model, dv, dev)
            print(f"epoch {ep}: val frame acc {acc:.4f}", flush=True)
            if acc > best:
                best = acc
                torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()

    # ---- extraction on every video
    for v in ex_v:
        ds = FrameDataset(frames, labels, [v], transforms(False), stride=1)
        dl = DataLoader(ds, 128, num_workers=a.workers)
        feats, pp, tp = [], [], []
        with torch.no_grad():
            for x, _, _, _, _ in dl:
                lp, lt, f = model(x.to(dev))
                feats.append(f.cpu().numpy().astype(np.float16))
                pp.append(F.softmax(lp, 1).cpu().numpy())
                tp.append(torch.sigmoid(lt).cpu().numpy())
        feats, pp, tp = map(np.concatenate, (feats, pp, tp))
        (a.out / "features").mkdir(exist_ok=True)
        np.savez_compressed(a.out / "features" / f"{v}.npz", features=feats)
        save_pred(a.out / "pred_resnet", v, phase_probs=pp, tool_probs=tp)
        print(f"extracted {v}: {len(feats)} frames", flush=True)


if __name__ == "__main__":
    main()
