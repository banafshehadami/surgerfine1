"""Folder layout and path helpers.

Everything lives inside this folder:

    vlm_segment_refinement/
      surgrefine/      Cholec80 constants, label reader and metrics (from the team's week 1-2 code)
      refine/          this part: evidence packets, prompts, backends, validator, evaluation
      data/            predictions/, labels/, frames/, cholec80/ (raw downloads)
      runs/            packets, cached model replies, results

Set VLM_REFINE_DATA=/other/path to keep the data folder somewhere else.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VLM_REFINE_DATA", ROOT / "data")).expanduser()


def add_surgrefine() -> Path:
    """Make the bundled ``surgrefine`` package importable."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return ROOT


def rel(p) -> str:
    """Store a path relative to this folder when it is inside it (keeps packets portable)."""
    p = Path(p).expanduser().resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def resolve(p) -> Path:
    """Inverse of rel(): relative paths are taken from this folder."""
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p
