"""Extract 1-fps frames and 1-fps labels from raw Cholec80.

    python scripts/prepare_cholec80.py --root /path/to/cholec80 --out data --size 250 --workers 8

Produces data/frames/videoXX/000000.jpg and data/labels/videoXX.csv.
Needs ffmpeg on PATH.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import NUM_TOOLS, read_raw_phase, read_raw_tools, write_labels  # noqa: E402

FPS = 25


def process(video_path: Path, root: Path, out: Path, size: int) -> str:
    vid = video_path.stem
    phase = read_raw_phase(root / "phase_annotations" / f"{vid}-phase.txt")
    tools_raw = read_raw_tools(root / "tool_annotations" / f"{vid}-tool.txt")
    n_sec = (len(phase) + FPS - 1) // FPS
    phases = phase[np.arange(n_sec) * FPS]
    tools = np.zeros((n_sec, NUM_TOOLS), dtype=np.int64)
    last = np.zeros(NUM_TOOLS, dtype=np.int64)
    for s in range(n_sec):
        last = tools_raw.get(s * FPS, last)
        tools[s] = last
    write_labels(out / "labels" / f"{vid}.csv", phases, tools)

    fdir = out / "frames" / vid
    if fdir.exists() and len(list(fdir.glob("*.jpg"))) >= n_sec:
        return f"{vid}: frames exist, {n_sec} s"
    fdir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(video_path),
           "-vf", f"fps=1,scale={size}:{size}", "-q:v", "3", "-start_number", "0",
           str(fdir / "%06d.jpg")]
    subprocess.run(cmd, check=True)
    got = len(list(fdir.glob("*.jpg")))
    return f"{vid}: {got} frames / {n_sec} labels"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--size", type=int, default=250)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    videos = sorted((a.root / "videos").glob("video*.mp4"))
    if not videos:
        sys.exit(f"no videos under {a.root/'videos'}")
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda v: process(v, a.root, a.out, a.size), videos):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
