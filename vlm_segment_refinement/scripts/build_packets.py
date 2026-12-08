"""Step 1: select suspicious predicted segments and write evidence packets (JSONL).

    python scripts/build_packets.py --pred data/predictions/tcn \
        --split val --out runs/packets/tcn_val.jsonl

Writes <out> (one packet per line) and <out>.meta.json (videos, settings, coverage).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA, rel  # noqa: E402
from refine.evidence import build_video_packets  # noqa: E402
from surgrefine.cholec80 import SPLITS, read_labels  # noqa: E402
from surgrefine.predictions import list_videos, load_pred  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=DATA / "predictions" / "tcn", help="base-model prediction dir")
    ap.add_argument("--split", default="val", choices=["val", "test", "all"])
    ap.add_argument("--videos", nargs="*", default=None, help="override the split")
    ap.add_argument("--frames", type=Path, default=DATA / "frames", help="1-fps frames: <frames>/videoXX/000000.jpg")
    ap.add_argument("--labels", type=Path, default=DATA / "labels", help="only used to print oracle coverage stats")
    ap.add_argument("--min-len", type=int, default=60, help="segments shorter than this (s) are queried")
    ap.add_argument("--conf-thr", type=float, default=0.0, help="also query segments with mean conf below this (0=off)")
    ap.add_argument("--n-seg-frames", type=int, default=4)
    ap.add_argument("--n-ctx-frames", type=int, default=2, help="frames from each stable neighbour")
    ap.add_argument("--causal", action="store_true", help="no future context (online setting)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    have = set(list_videos(a.pred))
    vids = a.videos or ([v for v in SPLITS["val"] + SPLITS["test"]] if a.split == "all" else SPLITS[a.split])
    vids = [v for v in vids if v in have]
    if not vids:
        sys.exit(f"no prediction files for the requested videos in {a.pred}")

    frames_dir = a.frames if a.frames.exists() else None
    if frames_dir is None:
        print(f"[warn] frames dir {a.frames} not found: packets are built, but image prompts need frames later")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_pk = n_fr = tot = err_in = err_tot = miss = 0
    with open(a.out, "w") as f:
        for v in vids:
            p = load_pred(a.pred, v)
            pks = build_video_packets(v, p, frames_dir, min_len=a.min_len, conf_thr=a.conf_thr,
                                      n_seg_frames=a.n_seg_frames, n_ctx_frames=a.n_ctx_frames, causal=a.causal)
            T = len(p["phase_pred"])
            tot += T
            if (a.labels / f"{v}.csv").exists():
                gt = read_labels(a.labels / f"{v}.csv")[0]
                n = min(len(gt), T)
                wrong = gt[:n] != p["phase_pred"][:n]
                err_tot += int(wrong.sum())
                for pk in pks:
                    err_in += int(wrong[pk["start"]:min(pk["end"], n)].sum())
            for pk in pks:
                n_fr += pk["length"]
                miss += sum(1 for fr in pk["frames"] if fr.get("exists") is False)
                f.write(json.dumps(pk) + "\n")
            n_pk += len(pks)

    meta = {"videos": vids, "pred": rel(a.pred), "split": a.split, "min_len": a.min_len, "conf_thr": a.conf_thr,
            "n_seg_frames": a.n_seg_frames, "n_ctx_frames": a.n_ctx_frames, "causal": a.causal,
            "n_packets": n_pk, "frames_in_packets": n_fr, "frames_total": tot,
            "frames_dir": rel(a.frames), "missing_frame_files": miss}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(vids)} videos, {n_pk} packets, {n_fr}/{tot} frames inside queried segments ({100 * n_fr / tot:.1f}%)")
    if err_tot:
        print(f"base-model errors inside queried segments: {err_in}/{err_tot} ({100 * err_in / err_tot:.1f}%)")
    if frames_dir is not None:
        print(f"missing frame files referenced by packets: {miss}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
