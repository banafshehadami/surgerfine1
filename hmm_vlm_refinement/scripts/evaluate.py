"""Evaluate several prediction directories on the same videos and print a results table.

    python scripts/evaluate.py --data data --ref runs/base/pred_tcn \
        --method Raw=runs/base/pred_tcn Median=runs/baselines_tcn/median HMM=runs/baselines_tcn/hmm \
                 TextLLM=runs/vlm_noimg VLM=runs/vlm_full \
        --csv results/main.csv --md results/main.md

--ref is the base model; correction precision / regression rate are computed against it.
Only videos present in every method directory are used.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import SPLITS, read_labels  # noqa: E402
from surgrefine.metrics import aggregate, correction_stats, phase_metrics, tool_metrics  # noqa: E402
from surgrefine.predictions import list_videos, load_pred  # noqa: E402

COLS = ["acc", "prec", "rec", "jacc", "f1", "edit", "f1@10", "f1@25", "f1@50", "n_seg",
        "tool_f1", "changed_frames", "corr_prec", "regress", "net_gain", "queries"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--method", nargs="+", required=True, help="Name=dir")
    ap.add_argument("--split", default="test")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    ap.add_argument("--per-video", type=Path, default=None)
    a = ap.parse_args()

    methods = [m.split("=", 1) for m in a.method]
    vids = set(list_videos(a.ref))
    for _, d in methods:
        vids &= set(list_videos(d))
    split = [v for v in SPLITS.get(a.split, []) if v in vids]
    vids = split or sorted(vids)
    print(f"evaluating {len(vids)} videos")

    table, per_video = [], []
    for name, d in methods:
        d = Path(d)
        nq = {}
        if (d / "queries.jsonl").exists():
            for line in open(d / "queries.jsonl"):
                r = json.loads(line)
                nq[r["video"]] = nq.get(r["video"], 0) + 1
        rows = []
        for v in vids:
            gt_p, gt_t = read_labels(a.data / "labels" / f"{v}.csv")
            p = load_pred(d, v)
            ref = load_pred(a.ref, v)["phase_pred"]
            n = min(len(gt_p), len(p["phase_pred"]), len(ref))
            r = phase_metrics(gt_p[:n], p["phase_pred"][:n])
            if "tool_pred" in p:
                r.update(tool_metrics(gt_t[:n], p["tool_pred"][:n]))
            else:
                r.update({"tool_f1": float("nan"), "tool_acc": float("nan")})
            r.update(correction_stats(gt_p[:n], ref[:n], p["phase_pred"][:n]))
            r["queries"] = nq.get(v, 0)
            rows.append(r)
            per_video.append({"method": name, "video": v, **r})
        agg = aggregate(rows)
        table.append((name, agg))

    hdr = "| Method | " + " | ".join(COLS) + " |"
    lines = [hdr, "|" + "---|" * (len(COLS) + 1)]
    for name, agg in table:
        cells = []
        for c in COLS:
            x = agg.get(c, float("nan"))
            if c in ("changed_frames", "net_gain", "queries", "n_seg"):
                cells.append(f"{x:.0f}" if x == x else "-")
            elif c in ("acc", "jacc", "f1") and agg.get(c + "_std") is not None:
                cells.append(f"{x:.1f}±{agg[c + '_std']:.1f}")
            else:
                cells.append(f"{x:.1f}" if x == x else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    print(md)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(md + "\n")
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", *COLS])
            for name, agg in table:
                w.writerow([name, *[agg.get(c) for c in COLS]])
    if a.per_video:
        a.per_video.parent.mkdir(parents=True, exist_ok=True)
        with open(a.per_video, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_video[0].keys()))
            w.writeheader()
            w.writerows(per_video)


if __name__ == "__main__":
    main()
