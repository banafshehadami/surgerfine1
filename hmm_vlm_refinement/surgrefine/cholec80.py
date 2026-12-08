"""Cholec80 constants, splits, workflow knowledge, and label I/O.

Expected raw layout (as distributed by CAMMA):
    cholec80/videos/video01.mp4 ... video80.mp4            (25 fps)
    cholec80/phase_annotations/video01-phase.txt           (one row per 25-fps frame)
    cholec80/tool_annotations/video01-tool.txt             (one row every 25 frames)

After scripts/prepare_cholec80.py everything is at 1 fps:
    data/frames/video01/000000.jpg ...
    data/labels/video01.csv   -> columns: sec, phase, Grasper, Bipolar, Hook, Scissors, Clipper, Irrigator, SpecimenBag
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

PHASES = [
    "Preparation",
    "CalotTriangleDissection",
    "ClippingCutting",
    "GallbladderDissection",
    "GallbladderPackaging",
    "CleaningCoagulation",
    "GallbladderRetraction",
]
PHASE_TO_ID = {p: i for i, p in enumerate(PHASES)}
NUM_PHASES = len(PHASES)

TOOLS = ["Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"]
NUM_TOOLS = len(TOOLS)

# Standard split used by TeCNO / Trans-SVNet / LoViT: 40 train, 8 val, 32 test.
TRAIN_VIDEOS = [f"video{i:02d}" for i in range(1, 41)]
VAL_VIDEOS = [f"video{i:02d}" for i in range(41, 49)]
TEST_VIDEOS = [f"video{i:02d}" for i in range(49, 81)]
SPLITS = {"train": TRAIN_VIDEOS, "val": VAL_VIDEOS, "test": TEST_VIDEOS}

# Workflow knowledge given to the VLM / rule baseline. Cholec80 phases are mostly
# sequential; after GallbladderDissection the last three phases may interleave.
ALLOWED_TRANSITIONS = {
    "Preparation": ["CalotTriangleDissection"],
    "CalotTriangleDissection": ["ClippingCutting"],
    "ClippingCutting": ["GallbladderDissection"],
    "GallbladderDissection": ["GallbladderPackaging", "CleaningCoagulation"],
    "GallbladderPackaging": ["CleaningCoagulation", "GallbladderRetraction"],
    "CleaningCoagulation": ["GallbladderPackaging", "GallbladderRetraction"],
    "GallbladderRetraction": ["CleaningCoagulation"],
}

PHASE_TOOL_HINTS = {
    "Preparation": "grasper and hook appear; no clipper or specimen bag",
    "CalotTriangleDissection": "hook (electrocautery) and grasper dissect fat around cystic duct/artery",
    "ClippingCutting": "clipper applies clips and scissors cut the cystic duct/artery",
    "GallbladderDissection": "hook separates the gallbladder from the liver bed; grasper retracts it",
    "GallbladderPackaging": "specimen bag is introduced and the gallbladder is placed inside",
    "CleaningCoagulation": "irrigator (suction) and bipolar clean and coagulate the liver bed",
    "GallbladderRetraction": "the specimen bag is pulled out through the trocar",
}


def workflow_rules_text() -> str:
    lines = ["Phase order of a laparoscopic cholecystectomy (Cholec80):"]
    for i, p in enumerate(PHASES, 1):
        lines.append(f"  P{i} {p}: {PHASE_TOOL_HINTS[p]}")
    lines.append("Allowed forward transitions:")
    for p, nxt in ALLOWED_TRANSITIONS.items():
        lines.append(f"  {p} -> {', '.join(nxt)}")
    lines.append("Phases never go backwards to P1-P4 once a later phase has started. "
                 "Real phases last tens of seconds to many minutes; segments of a few seconds are usually errors.")
    return "\n".join(lines)


def transition_matrix(allowed_bonus: float = 1.0) -> np.ndarray:
    """Binary allowed-transition mask (self-transitions allowed)."""
    A = np.eye(NUM_PHASES)
    for p, nxt in ALLOWED_TRANSITIONS.items():
        for q in nxt:
            A[PHASE_TO_ID[p], PHASE_TO_ID[q]] = allowed_bonus
    return A


# --------------------------------------------------------------------------- I/O

def read_raw_phase(path: Path) -> np.ndarray:
    """Return per-25fps-frame phase ids from a Cholec80 *-phase.txt file."""
    ids = []
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                ids.append(PHASE_TO_ID[parts[1]])
    return np.asarray(ids, dtype=np.int64)


def read_raw_tools(path: Path) -> dict[int, np.ndarray]:
    """Return {frame_index: 7-dim binary vector} from a Cholec80 *-tool.txt file."""
    out = {}
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.split()
            if len(parts) >= 1 + NUM_TOOLS:
                out[int(parts[0])] = np.asarray([int(x) for x in parts[1:1 + NUM_TOOLS]], dtype=np.int64)
    return out


def write_labels(path: Path, phases: np.ndarray, tools: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sec", "phase", *TOOLS])
        for t, (p, tv) in enumerate(zip(phases, tools)):
            w.writerow([t, int(p), *[int(x) for x in tv]])


def read_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (phase ids [T], tool presence [T, 7]) at 1 fps."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    return data[:, 1], data[:, 2:2 + NUM_TOOLS]


def frame_path(frames_dir: Path, video: str, sec: int) -> Path:
    return Path(frames_dir) / video / f"{sec:06d}.jpg"
