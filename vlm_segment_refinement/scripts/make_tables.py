"""Build every result table from cached runs (no model calls).

    python scripts/make_tables.py            # writes runs/results/*.md and *.csv

Settings frozen on validation: prompt v2, tau = 0.8, workflow-order check on, segments < 60 s.
Tables:
    main_test        test videos 49-80, both backbones: raw, rules, VLM text-only, VLM text+frames, oracle
    val_ablation     validation videos 41-48 (TCN): prompt v1 vs v2, evidence ablations, image-only, order check
    validator        validator status counts per run
    segment_types    where changes help or hurt (island / boundary / edge), test set
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA, ROOT, resolve  # noqa: E402
from refine.apply import apply_video, decide_all, load_packets, load_responses  # noqa: E402
from refine.evaluation import quick_eval  # noqa: E402
from surgrefine.cholec80 import PHASES, read_labels  # noqa: E402
from surgrefine.predictions import load_pred  # noqa: E402

TAU = 0.8
COLS = ["acc", "jacc", "prec", "rec", "edit", "f1@50", "n_seg", "changed_frames", "corr_prec", "regress", "net_gain"]
HEAD = ["Accuracy", "Jaccard", "Precision", "Recall", "Edit", "F1@50", "Segments", "Changed s",
        "Corr. prec.", "Regression", "Net s"]


class Ctx:
    def __init__(self, runs: Path, labels: Path):
        self.runs, self.labels = runs, labels
        self._packets, self._base, self._gt = {}, {}, {}

    def packets(self, name):
        if name not in self._packets:
            self._packets[name] = load_packets(self.runs / "packets" / f"{name}.jsonl")
        return self._packets[name]

    def base(self, name):
        if name not in self._base:
            _, meta = self.packets(name)
            pred_dir = resolve(meta["pred"])
            self._base[name] = {v: load_pred(pred_dir, v) for v in meta["videos"]}
        return self._base[name]

    def gt(self, v):
        if v not in self._gt:
            self._gt[v] = read_labels(self.labels / f"{v}.csv")[0]
        return self._gt[v]


def score(ctx: Ctx, pk_name: str, run: str | None, tau=TAU, order=True):
    """Metrics (+ status counts, latency) of one run applied to its base predictions."""
    packets, _ = ctx.packets(pk_name)
    base = ctx.base(pk_name)
    if run is None:
        return quick_eval(base, base, ctx.labels), {}, None, []
    responses, args = load_responses(ctx.runs / run)
    dec = decide_all(packets, responses, args, tau, check_order=order)
    byv = collections.defaultdict(list)
    for pk, d in dec:
        byv[pk["video"]].append((pk, d))
    new = {v: apply_video(base[v], byv.get(v, [])) for v in base}
    st = collections.Counter(d["status"] for _, d in dec)
    lat = [r["latency_s"] for r in responses.values() if r.get("latency_s") is not None]
    return quick_eval(new, base, ctx.labels), dict(st), (np.mean(lat) if lat else None), dec


def shape(p):
    pa = (p.get("prev_anchor") or {}).get("phase")
    na = (p.get("next_anchor") or {}).get("phase")
    if pa and na and pa == na:
        return "island (A-x-A)"
    if pa and na:
        return "boundary (A-x-B)"
    return "video edge"


def outcome(ctx, p, d):
    g = ctx.gt(p["video"])[p["start"]:p["end"]]
    truth = PHASES[int(np.bincount(g, minlength=len(PHASES)).argmax())] if len(g) else p["pred_phase"]
    if d["status"] == "applied" and d["phase"] != p["pred_phase"]:
        return "fixed" if d["phase"] == truth else ("broke" if p["pred_phase"] == truth else "wrong→wrong")
    return "kept correct" if p["pred_phase"] == truth else "kept wrong"


def fmt(x, k):
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{x:.0f}" if k in ("n_seg", "changed_frames", "net_gain") else f"{x:.2f}"


def write(out: Path, name: str, title: str, rows, note=""):
    """rows: list of (group, method, metrics dict, extra dict)."""
    md = [f"## {title}", "", "| Group | Method | " + " | ".join(HEAD) + " | Queries | s/query |",
          "|---|---|" + "---|" * (len(HEAD) + 2)]
    for g, m, met, ex in rows:
        md.append(f"| {g} | {m} | " + " | ".join(fmt(met.get(k), k) for k in COLS) +
                  f" | {ex.get('queries', '–')} | {fmt(ex.get('lat'), 'x')} |")
    if note:
        md += ["", note]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "method", *COLS, "queries", "sec_per_query"])
        for g, m, met, ex in rows:
            w.writerow([g, m, *[met.get(k) for k in COLS], ex.get("queries"), ex.get("lat")])
    print("\n".join(md) + "\n")


def teammate_rows(path: Path):
    """Raw / Viterbi / GPT rows from the teammate's verified table, if present (acc, jacc, F1@50 only)."""
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["family"], r["run"])
            out[key] = {"acc": float(r["accuracy"]), "jacc": float(r["jaccard"]), "f1@50": float(r["f1_at_50"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--labels", type=Path, default=DATA / "labels")
    ap.add_argument("--teammate", type=Path, default=DATA / "team_reference" / "headline_verified.csv",
                    help="team table with the Viterbi / GPT reference rows")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.runs / "results"
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(a.runs, a.labels)
    tm = teammate_rows(a.teammate)
    status_rows, seg_rows = [], []

    # ---------------- main test table
    rows = []
    for b, label, tm_key, tm_gpt in [("tcn", "TCN", "tcn", "openai-tcn-scores-415390"),
                                     ("mamba", "SurgicalMamba", "mamba", "openai-mamba-scores-415389")]:
        pk = f"{b}_test"
        arms = [("Raw backbone", None), ("Rules, same segments", f"{b}_test_rules"),
                ("VLM text-only (v2)", f"{b}_test_text_v2"), ("VLM text + frames (v2)", f"{b}_test_full_v2"),
                ("Oracle, same segments + validator", f"{b}_test_oracle")]
        for name, run in arms:
            if run and not (a.runs / run / "responses.jsonl").exists():
                continue
            met, st, lat, dec = score(ctx, pk, run, tau=(0.0 if run and "oracle" in run else TAU))
            rows.append((label, name, met, {"queries": sum(st.values()) if st else "–", "lat": lat}))
            if run:
                status_rows.append((f"{label} test", name, st))
            if run and "v2" in run:
                c = collections.defaultdict(collections.Counter)
                for p, d in dec:
                    c[shape(p)][outcome(ctx, p, d)] += 1
                seg_rows.append((f"{label} test", name, c))
        for fam, run, name in [("viterbi", tm_key, "Viterbi (teammate)"),
                               ("whole_timeline_raw_panel", tm_gpt, "GPT whole-video + confidence (teammate)")]:
            if (fam, run) in tm:
                rows.append((label, name, tm[(fam, run)], {}))
    write(out, "main_test", f"Test videos 49–80 (tau = {TAU}, prompt v2, order check on)", rows,
          "Teammate rows report accuracy, Jaccard and F1@50 only. Oracle = majority ground-truth phase per "
          "queried segment (upper bound for this trigger and candidate set; uses labels, not a method). "
          "Corr. prec. / Regression = share of changed seconds that became correct / were correct before.")

    # ---------------- validation ablations
    rows = []
    vb = [("Reference", "Raw TCN", None, {}), ("Reference", "Rules, same segments", "tcn_val_rules", {}),
          ("Reference", "Oracle, same segments + validator", "tcn_val_oracle", {"tau": 0.0}),
          ("Prompt v1", "Text-only", "tcn_val_text", {}), ("Prompt v1", "Text + frames", "tcn_val_full", {}),
          ("Prompt v2", "Text-only (all text inputs)", "tcn_val_text_v2", {}),
          ("Prompt v2", "Text + frames", "tcn_val_full_v2", {}),
          ("Prompt v2", "Frames only (image-only)", "tcn_val_imgonly_v2", {}),
          ("Ablation (text-only v2)", "− confidence", "tcn_val_text_v2_noconf", {}),
          ("Ablation (text-only v2)", "− timeline", "tcn_val_text_v2_notimeline", {}),
          ("Ablation (text-only v2)", "− rules", "tcn_val_text_v2_norules", {}),
          ("Ablation (text-only v2)", "− tool probabilities", "tcn_val_text_v2_notools", {}),
          ("Validator ablation", "Text-only v2, no order check", "tcn_val_text_v2", {"order": False}),
          ("Validator ablation", "Text + frames v2, no order check", "tcn_val_full_v2", {"order": False}),
          ("Validator ablation", "Text-only v2, no confidence threshold (tau 0)", "tcn_val_text_v2", {"tau": 0.0}),
          ("Validator ablation", "Text + frames v2, tau 0", "tcn_val_full_v2", {"tau": 0.0})]
    for g, name, run, kw in vb:
        if run and not (a.runs / run / "responses.jsonl").exists():
            continue
        met, st, lat, _ = score(ctx, "tcn_val", run, tau=kw.get("tau", TAU), order=kw.get("order", True))
        rows.append((g, name, met, {"queries": sum(st.values()) if st else "–", "lat": lat}))
        if run and g.startswith("Prompt"):
            status_rows.append(("TCN val", f"{g}: {name}", st))
    write(out, "val_ablation", f"Validation videos 41–48, TCN (tau = {TAU} unless stated)", rows,
          "Validation was used to choose the prompt version and tau, so these numbers are optimistic; "
          "the TCN checkpoint was also selected on validation.")

    # ---------------- validator status
    keys = ["applied", "keep", "low_conf", "illegal_transition", "bad_phase", "invalid_json", "missing"]
    md = ["## Validator decisions per run", "", "| Set | Run | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for s, n, st in status_rows:
        md.append(f"| {s} | {n} | " + " | ".join(str(st.get(k, 0)) for k in keys) + " |")
    (out / "validator.md").write_text("\n".join(md) + "\n")
    print("\n".join(md) + "\n")

    # ---------------- segment types
    oc = ["fixed", "broke", "wrong→wrong", "kept correct", "kept wrong"]
    md = ["## Where changes help or hurt (test, number of queried segments)", "",
          "| Set | Run | Segment type | " + " | ".join(oc) + " |", "|---|---|---|" + "---|" * len(oc)]
    for s, n, c in seg_rows:
        for t in ["island (A-x-A)", "boundary (A-x-B)", "video edge"]:
            md.append(f"| {s} | {n} | {t} | " + " | ".join(str(c[t][o]) for o in oc) + " |")
    (out / "segment_types.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    json.dump({"tau": TAU, "prompt": "v2", "order_check": True}, open(out / "settings.json", "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
