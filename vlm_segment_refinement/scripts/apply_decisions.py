"""Step 3: validate cached answers, apply them, and write refined predictions.

    python scripts/apply_decisions.py --packets runs/packets/tcn_val.jsonl --responses runs/tcn_val_full \
        --pred data/predictions/tcn --tau 0.6

Writes <out>/videoXX.npz (same format as the base model predictions),
<out>/queries.jsonl (one line per query, with the validator status) and prints a quick summary.
Default <out> = <responses>/pred_tau<tau>.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA, resolve  # noqa: E402
from refine.apply import apply_video, decide_all, load_packets, load_responses, status_counts  # noqa: E402
from refine.evaluation import HEADER, fmt_row, quick_eval  # noqa: E402
from surgrefine.predictions import load_pred, save_pred  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True, help="run dir from query_vlm.py")
    ap.add_argument("--pred", type=Path, default=None, help="base predictions (default: the dir used for packets)")
    ap.add_argument("--labels", type=Path, default=DATA / "labels")
    ap.add_argument("--tau", type=float, default=0.8, help="min confidence to apply a relabel")
    ap.add_argument("--no-order-check", action="store_true", help="ablation: skip the workflow-order check")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    packets, meta = load_packets(a.packets)
    responses, run_args = load_responses(a.responses)
    pred_dir = a.pred or resolve(meta["pred"])
    out = a.out or (a.responses / f"pred_tau{a.tau:g}")
    decisions = decide_all(packets, responses, run_args, a.tau, check_order=not a.no_order_check)

    by_video = {}
    for pk, d in decisions:
        by_video.setdefault(pk["video"], []).append((pk, d))
    out.mkdir(parents=True, exist_ok=True)
    base, new = {}, {}
    for v in meta["videos"]:
        p = load_pred(pred_dir, v)
        r = apply_video(p, by_video.get(v, []))
        save_pred(out, v, phase_probs=r["phase_probs"], phase_pred=r["phase_pred"], tool_probs=r.get("tool_probs"))
        base[v], new[v] = p, r

    lat = {q: r.get("latency_s") for q, r in responses.items()}
    with open(out / "queries.jsonl", "w") as f:
        for pk, d in decisions:
            f.write(json.dumps({"video": pk["video"], "qid": pk["qid"], "start": pk["start"], "end": pk["end"],
                                "pred": pk["pred_phase"], "status": d["status"], "new": d["phase"],
                                "confidence": d["confidence"], "remove_tools": d["remove_tools"],
                                "evidence": d["evidence"], "latency_s": lat.get(pk["qid"])}) + "\n")

    print("validator status:", status_counts(decisions))
    lats = [x for x in lat.values() if x is not None]
    if lats:
        print(f"queries: {len(lats)}, mean latency {sum(lats) / len(lats):.2f} s, total {sum(lats) / 60:.1f} min")
    if all((a.labels / f"{v}.csv").exists() for v in meta["videos"]):
        print(HEADER)
        print(fmt_row("base", quick_eval(base, base, a.labels)))
        print(fmt_row(f"refined (tau={a.tau:g})", quick_eval(new, base, a.labels)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
