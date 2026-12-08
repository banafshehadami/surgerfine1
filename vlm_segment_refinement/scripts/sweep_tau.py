"""Coverage vs. regression trade-off: re-validate cached answers at several confidence thresholds.
Pick tau on the VALIDATION split only, then use that value once on test.

    python scripts/sweep_tau.py --packets runs/packets/tcn_val.jsonl --responses runs/tcn_val_full \
        --csv runs/tcn_val_full/tau_sweep.csv --plot runs/tcn_val_full/tau_sweep.png
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA, resolve  # noqa: E402
from refine.apply import apply_video, decide_all, load_packets, load_responses, status_counts  # noqa: E402
from refine.evaluation import HEADER, fmt_row, quick_eval  # noqa: E402
from surgrefine.predictions import load_pred  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=DATA / "labels")
    ap.add_argument("--taus", default="0,0.3,0.5,0.6,0.7,0.8,0.9,0.95")
    ap.add_argument("--no-order-check", action="store_true")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args()

    packets, meta = load_packets(a.packets)
    responses, run_args = load_responses(a.responses)
    pred_dir = a.pred or resolve(meta["pred"])
    base = {v: load_pred(pred_dir, v) for v in meta["videos"]}
    rows = [("base", None, quick_eval(base, base, a.labels), {})]
    for tau in [float(x) for x in a.taus.split(",")]:
        dec = decide_all(packets, responses, run_args, tau, check_order=not a.no_order_check)
        byv = {}
        for pk, d in dec:
            byv.setdefault(pk["video"], []).append((pk, d))
        new = {v: apply_video(base[v], byv.get(v, [])) for v in base}
        rows.append((f"tau={tau:g}", tau, quick_eval(new, base, a.labels), status_counts(dec)))

    print(HEADER)
    for name, _, m, _ in rows:
        print(fmt_row(name, m))
    for name, _, _, sc in rows[1:]:
        print(f"{name}: {sc}")
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        keys = list(rows[0][2].keys())
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "tau", *keys, "applied"])
            for name, tau, m, sc in rows:
                w.writerow([name, tau, *[m[k] for k in keys], sc.get("applied", 0)])
        print(f"wrote {a.csv}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pts = [(r[1], r[2]) for r in rows[1:]]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot([t for t, _ in pts], [m["acc"] for _, m in pts], "o-", label="refined")
        ax[0].axhline(rows[0][2]["acc"], ls="--", c="gray", label="base")
        ax[0].set_xlabel("confidence threshold tau"); ax[0].set_ylabel("frame accuracy (%)"); ax[0].legend()
        ax[1].plot([m["changed_frames"] for _, m in pts], [m["regress"] for _, m in pts], "o-")
        for t, m in pts:
            ax[1].annotate(f"{t:g}", (m["changed_frames"], m["regress"]), fontsize=7)
        ax[1].set_xlabel("changed frames"); ax[1].set_ylabel("regression rate (%)")
        fig.tight_layout()
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=200)
        print(f"wrote {a.plot}")


if __name__ == "__main__":
    main()
