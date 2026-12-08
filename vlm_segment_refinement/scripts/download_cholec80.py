"""Download selected Cholec80 files straight out of the official ZIP, without the whole 70 GB.

    python scripts/download_cholec80.py --ids 41-80 --annotations-only   # labels only (a few MB)
    python scripts/download_cholec80.py --ids 41-48 --annotations        # val videos (~7 GB) + labels
    python scripts/download_cholec80.py --ids 49-80 --annotations        # test videos (~28 GB) + labels

Saves to data/cholec80/{videos,phase_annotations,tool_annotations}/ by default (change with --out).
- Uses HTTP byte ranges, so only the requested files are transferred.
- Resumable: if it stops (Ctrl+C, Wi-Fi drop, laptop sleep), run the same command again.
- Parallel: --workers files at once (default 4). The server is slow per connection (~0.1 MB/s),
  so more workers help (8-16).
- Each finished file is checked against the CRC32 stored in the ZIP.
Needs: pip install requests remotezip
Dataset: CAMMA Cholec80, CC BY-NC-SA 4.0 (non-commercial). Cite Twinanda et al., IEEE TMI 2017.
"""
import argparse
import os
import signal
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://s3.unistra.fr/camma_public/datasets/cholec80/cholec80.zip"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(os.environ.get("VLM_REFINE_DATA", ROOT / "data")).expanduser() / "cholec80"
CHUNK = 1 << 20
READ = 64 << 10                     # small network reads so Ctrl+C reacts within a second
_print_lock = threading.Lock()
STOP = threading.Event()


def _on_sigint(sig, frame):
    if STOP.is_set():               # second Ctrl+C: quit immediately
        os._exit(130)
    STOP.set()
    log("\nStopping... progress is saved. Run the same command to resume. (Ctrl+C again = force quit)")


def log(msg):
    with _print_lock:
        print(msg, flush=True)


def parse_ids(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def data_offset(session, url, info) -> int:
    """Byte offset where the member's (compressed) data starts: after its local file header."""
    off = info.header_offset
    r = session.get(url, headers={"Range": f"bytes={off}-{off + 29}"}, timeout=(15, 60))
    r.raise_for_status()
    h = r.content
    if len(h) < 30 or struct.unpack("<I", h[:4])[0] != 0x04034B50:
        raise RuntimeError(f"bad local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", h[26:30])
    return off + 30 + name_len + extra_len


def crc_of(path: Path) -> int:
    c = 0
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def fetch(url, info, out_dir: Path, max_tries: int = 50):
    import requests
    name = Path(info.filename).name
    final = out_dir / name
    if final.exists() and final.stat().st_size == info.file_size:
        return f"{name}: already complete"
    part = out_dir / (name + ".part")
    total = info.compress_size
    s = requests.Session()
    start = data_offset(s, url, info)
    tries = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= total:
            break
        if STOP.is_set():
            return f"{name}: paused at {have / 1e9:.2f}/{total / 1e9:.2f} GB"
        try:
            hdr = {"Range": f"bytes={start + have}-{start + total - 1}"}
            with s.get(url, headers=hdr, stream=True, timeout=(15, 120)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"server did not return a byte range (HTTP {r.status_code})")
                t0, got, last = time.time(), 0, time.time()
                with open(part, "ab") as f:
                    for b in r.iter_content(READ):
                        if STOP.is_set():
                            break
                        f.write(b)
                        got += len(b)
                        if time.time() - last > 30:
                            done = have + got
                            spd = got / max(time.time() - t0, 1e-6) / 1e6
                            eta = (total - done) / max(spd * 1e6, 1) / 60
                            log(f"  {name}: {done / 1e9:.2f}/{total / 1e9:.2f} GB  {spd:.1f} MB/s  ETA {eta:.0f} min")
                            last = time.time()
        except Exception as e:  # network hiccup: resume from where the file ends
            tries += 1
            if tries >= max_tries:
                return f"{name}: FAILED after {tries} tries ({e}); run the command again to resume"
            log(f"  {name}: connection problem ({type(e).__name__}), retrying in {min(60, 5 * tries)} s")
            STOP.wait(min(60, 5 * tries))

    if info.compress_type == 0:                      # stored: the downloaded bytes are the file
        tmp = part
    else:                                            # deflated: inflate to the real file
        tmp = out_dir / (name + ".inflate")
        d = zlib.decompressobj(-15)
        with open(part, "rb") as fi, open(tmp, "wb") as fo:
            for b in iter(lambda: fi.read(CHUNK), b""):
                fo.write(d.decompress(b))
            fo.write(d.flush())
    if crc_of(tmp) != info.CRC or tmp.stat().st_size != info.file_size:
        return f"{name}: CHECKSUM MISMATCH - delete {tmp.name} and run again"
    tmp.rename(final)
    if part.exists():
        part.unlink()
    return f"{name}: done, checksum OK ({info.file_size / 1e9:.2f} GB)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="41-48", help="video numbers, e.g. 41-48 or 49-80 or 41,45")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="destination folder")
    ap.add_argument("--annotations", action="store_true", help="also download phase and tool annotations")
    ap.add_argument("--annotations-only", action="store_true", help="only the annotations, no videos")
    ap.add_argument("--workers", type=int, default=4, help="files downloaded at the same time")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--list", action="store_true", help="only list the files and their sizes")
    a = ap.parse_args()

    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("missing package: pip install remotezip requests")

    out = a.out.expanduser()
    with RemoteZip(a.url) as z:
        infos = {Path(i.filename).name: i for i in z.infolist()}
    ids = parse_ids(a.ids)
    wanted = []                                       # (member name, destination folder)
    if not a.annotations_only:
        wanted += [(f"video{i:02d}.mp4", out / "videos") for i in ids]
    if a.annotations or a.annotations_only:
        wanted += [(f"video{i:02d}-phase.txt", out / "phase_annotations") for i in ids]
        wanted += [(f"video{i:02d}-tool.txt", out / "tool_annotations") for i in ids]
    missing = [w for w, _ in wanted if w not in infos]
    if missing:
        print("not in the ZIP:", missing)
    todo = [(infos[w], d) for w, d in wanted if w in infos]
    gb = sum(i.compress_size for i, _ in todo) / 1e9
    print(f"{len(todo)} files, {gb:.2f} GB to transfer -> {out}")
    for i, d in todo:
        print(f"  {d.name}/{Path(i.filename).name}  {i.compress_size / 1e6:.1f} MB  "
              f"({'stored' if i.compress_type == 0 else 'deflated'})")
    if a.list:
        return
    for d in {d for _, d in todo}:
        d.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGINT, _on_sigint)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda t: fetch(a.url, t[0], t[1]), todo):
            log(msg)
    if STOP.is_set():
        print("paused. Run the same command again to resume.")
        return
    print("finished. Next:")
    if a.annotations or a.annotations_only:
        print(f"  python scripts/make_labels.py --ids {a.ids}")
    if not a.annotations_only:
        print(f"  python scripts/extract_frames.py --ids {a.ids}")


if __name__ == "__main__":
    main()
