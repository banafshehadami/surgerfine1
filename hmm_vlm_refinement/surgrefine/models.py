"""Base task models: a multi-task ResNet-50 (phase + tool presence, EndoNet-style)
and a causal multi-stage TCN on its features (TeCNO-style)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cholec80 import NUM_PHASES, NUM_TOOLS


class FrameNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = torchvision.models.resnet50(weights=w)
        net.fc = nn.Identity()
        self.backbone = net
        self.phase_head = nn.Linear(2048, NUM_PHASES)
        self.tool_head = nn.Linear(2048, NUM_TOOLS)

    def forward(self, x):
        f = self.backbone(x)
        return self.phase_head(f), self.tool_head(f), f


class CausalDilatedResidual(nn.Module):
    def __init__(self, dilation: int, ch: int, causal: bool):
        super().__init__()
        self.pad = (2 * dilation, 0) if causal else (dilation, dilation)
        self.conv = nn.Conv1d(ch, ch, 3, dilation=dilation)
        self.out = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        h = F.relu(self.conv(F.pad(x, self.pad)))
        return x + self.drop(self.out(h))


class Stage(nn.Module):
    def __init__(self, in_dim, ch, n_classes, n_layers, causal):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, ch, 1)
        self.layers = nn.ModuleList(CausalDilatedResidual(2 ** i, ch, causal) for i in range(n_layers))
        self.cls = nn.Conv1d(ch, n_classes, 1)

    def forward(self, x):
        h = self.inp(x)
        for l in self.layers:
            h = l(h)
        return self.cls(h)


class MSTCN(nn.Module):
    """Input [B, D, T] -> list of stage logits [B, C, T]. causal=True is the online setting."""

    def __init__(self, in_dim=2048, ch=64, n_classes=NUM_PHASES, n_stages=2, n_layers=10, causal=True):
        super().__init__()
        self.stages = nn.ModuleList(
            [Stage(in_dim, ch, n_classes, n_layers, causal)]
            + [Stage(n_classes, ch, n_classes, n_layers, causal) for _ in range(n_stages - 1)])

    def forward(self, x):
        outs = []
        h = self.stages[0](x)
        outs.append(h)
        for s in self.stages[1:]:
            h = s(F.softmax(h, dim=1))
            outs.append(h)
        return outs


def mstcn_loss(outs, target, lam=0.15):
    loss = 0.0
    for o in outs:
        loss = loss + F.cross_entropy(o, target)
        lp = F.log_softmax(o, dim=1)
        loss = loss + lam * torch.clamp(F.mse_loss(lp[:, :, 1:], lp.detach()[:, :, :-1], reduction="none"), 0, 16).mean()
    return loss
