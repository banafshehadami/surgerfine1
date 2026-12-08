"""Torch datasets for 1-fps Cholec80 frames and pre-extracted features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .cholec80 import frame_path, read_labels


def num_frames(frames_dir: Path, labels_dir: Path, video: str) -> int:
    phases, _ = read_labels(Path(labels_dir) / f"{video}.csv")
    n_img = len(list((Path(frames_dir) / video).glob("*.jpg")))
    return min(len(phases), n_img)


class FrameDataset(Dataset):
    """(image, phase, tools, video_idx, sec) for every (sub-sampled) 1-fps frame."""

    def __init__(self, frames_dir, labels_dir, videos, transform, stride: int = 1):
        self.frames_dir, self.transform = Path(frames_dir), transform
        self.items = []
        for vi, v in enumerate(videos):
            phases, tools = read_labels(Path(labels_dir) / f"{v}.csv")
            n = num_frames(frames_dir, labels_dir, v)
            for s in range(0, n, stride):
                self.items.append((v, vi, s, int(phases[s]), tools[s].astype(np.float32)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, vi, s, p, t = self.items[i]
        img = Image.open(frame_path(self.frames_dir, v, s)).convert("RGB")
        return self.transform(img), p, torch.from_numpy(t), vi, s


class FeatureVideoDataset(Dataset):
    """Whole-video feature sequences for the temporal model."""

    def __init__(self, feat_dir, labels_dir, videos):
        self.items = []
        for v in videos:
            f = np.load(Path(feat_dir) / f"{v}.npz")
            feats = f["features"].astype(np.float32)
            phases, _ = read_labels(Path(labels_dir) / f"{v}.csv")
            n = min(len(feats), len(phases))
            self.items.append((v, torch.from_numpy(feats[:n]), torch.from_numpy(phases[:n])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]
