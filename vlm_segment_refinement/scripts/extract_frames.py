"""Extract 1-fps frames for the VLM from raw Cholec80 videos (aspect ratio kept).

    python scripts/extract_frames.py --ids 41-80          # videos from data/cholec80/videos

Writes <out>/videoXX/000000.jpg ... (default <out> = data/frames).
Frame k is second k of the video, the same indexing as the team's prepare_cholec80.py and the
label/prediction files (fps=1 filter, numbering from 0). Only val (41-48) and test (49-80) are needed.
Needs ffmpeg on PATH (macOS: brew install ffmpeg). If it is interrupted, run the same command again:
it resumes each unfinished video from its last saved second.
"""
import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA  # noqa: E402


def parse_ids(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def n_label_rows(video: str) -> int | None:
    f = DATA / "labels" / f"{video}.csv"
    if not f.exists():
        return None
    with open(f) as fh:
        return sum(1 for _ in fh) - 1


def extract(video: str, src: Path, out: Path, width: int, quality: int, overwrite: bool) -> str:
    dst = out / video
    expected = n_label_rows(video)
    have = len(list(dst.glob("*.jpg"))) if dst.exists() else 0
    if have and not overwrite and (expected is None or have >= expected):
        return f"{video}: {have} frames exist, skipped"
    dst.mkdir(parents=True, exist_ok=True)
    # resume an interrupted extraction: redo the last 2 frames (the last file may be cut off)
    start = 0 if (overwrite or have < 3) else have - 2
    seek = ["-ss", str(start)] if start else []
    cmd = ["ffmpeg", "-loglevel", "error", "-y", *seek, "-i", str(src), "-vf", f"fps=1,scale={width}:-2",
           "-q:v", str(quality), "-start_number", str(start), str(dst / "%06d.jpg")]
    subprocess.run(cmd, check=True)
    got = len(list(dst.glob("*.jpg")))
    note = "" if expected is None else f" / {expected} label rows" + ("" if abs(got - expected) <= 2 else "  <-- CHECK")
    return f"{video}: {got} frames{note}" + (f" (resumed at {start} s)" if start else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", type=Path, default=DATA / "cholec80" / "videos", help="folder with video41.mp4 ... video80.mp4")
    ap.add_argument("--ids", default="41-80", help="e.g. 41-80 or 41,42,49-52")
    ap.add_argument("--out", type=Path, default=DATA / "frames")
    ap.add_argument("--width", type=int, default=448, help="output width; height keeps the 16:9 aspect")
    ap.add_argument("--quality", type=int, default=3, help="JPEG quality for ffmpeg (2 best .. 31 worst)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found (macOS: brew install ffmpeg; Ubuntu: sudo apt install ffmpeg)")
    jobs = []
    for i in parse_ids(a.ids):
        v = f"video{i:02d}"
        src = a.videos_dir.expanduser() / f"{v}.mp4"
        if not src.exists():
            print(f"{v}: missing {src}")
            continue
        jobs.append((v, src))
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: extract(j[0], j[1], a.out, a.width, a.quality, a.overwrite), jobs):
            print(msg, flush=True)
    print(f"frames in {a.out}")


if __name__ == "__main__":
    main()
