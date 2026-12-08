"""Turn raw Cholec80 annotations into 1-fps label files (data/labels/videoXX.csv).

    python scripts/make_labels.py --ids 41-80

Reads data/cholec80/phase_annotations/videoXX-phase.txt and tool_annotations/videoXX-tool.txt
(from download_cholec80.py --annotations, or from an extracted copy of the official dataset via --root).
Output columns: sec, phase (0-6), then the 7 tool flags. Second k uses the phase of video frame 25*k,
and each second keeps the most recent tool annotation (tools are annotated once per second at 25 fps).
Same conversion as the team's prepare_cholec80.py, so the files match the predictions frame for frame.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA  # noqa: E402
from surgrefine.cholec80 import NUM_TOOLS, read_raw_phase, read_raw_tools, write_labels  # noqa: E402

FPS = 25


def parse_ids(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def convert(vid: str, root: Path, out: Path) -> str:
    phase = read_raw_phase(root / "phase_annotations" / f"{vid}-phase.txt")
    tools_raw = read_raw_tools(root / "tool_annotations" / f"{vid}-tool.txt")
    n_sec = (len(phase) + FPS - 1) // FPS
    phases = phase[np.arange(n_sec) * FPS]
    tools = np.zeros((n_sec, NUM_TOOLS), dtype=np.int64)
    last = np.zeros(NUM_TOOLS, dtype=np.int64)
    for s in range(n_sec):
        last = tools_raw.get(s * FPS, last)
        tools[s] = last
    write_labels(out / f"{vid}.csv", phases, tools)
    return f"{vid}: {n_sec} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="41-80", help="video numbers, e.g. 41-80")
    ap.add_argument("--root", type=Path, default=DATA / "cholec80",
                    help="folder containing phase_annotations/ and tool_annotations/")
    ap.add_argument("--out", type=Path, default=DATA / "labels")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for i in parse_ids(a.ids):
        vid = f"video{i:02d}"
        try:
            print(convert(vid, a.root, a.out), flush=True)
        except FileNotFoundError as e:
            print(f"{vid}: missing {e.filename}", flush=True)
    print(f"labels in {a.out}")


if __name__ == "__main__":
    main()
