"""results/val_improve.md: validation results of the "use the images" variants, same columns as results/val_tuning.md,
plus an image-gap / cost table.

    python scripts/val_improve_table.py
"""
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surgrefine.cholec80 import PHASES, read_labels  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "runs" / "val_improve"
# (row name, run dir, description); the first VLM row is the baseline to beat
RUNS = [("3B v1 (chosen config, baseline)", ROOT / "runs/val/v1_t08_m60", "3B bf16"),
        ("3B no-image", OUT / "3b_noimg", "3B bf16, text only"),
        ("A: 7B 4-bit", OUT / "7b4", "7B bnb-4bit"),
        ("A: 7B 4-bit no-image", OUT / "7b4_noimg", "7B bnb-4bit, text only"),
        ("B: 7B 4-bit + ref-frames 1", OUT / "7b4_ref1", "7B bnb-4bit"),
        ("B: 7B 4-bit + ref-frames 2", OUT / "7b4_ref2", "7B bnb-4bit"),
        ("C: 7B 4-bit + votes 3", OUT / "7b4_votes3", "7B bnb-4bit"),
        ("B: 3B + ref-frames 1", OUT / "3b_ref1", "3B bf16"),
        ("B: 3B + ref-frames 2", OUT / "3b_ref2", "3B bf16"),
        ("C: 3B + votes 3", OUT / "3b_votes3", "3B bf16")]
# image gap: (with images, its text-only twin)
GAPS = [("3B v1 (chosen config, baseline)", "3B no-image"), ("A: 7B 4-bit", "A: 7B 4-bit no-image"),
        ("B: 7B 4-bit + ref-frames 1", "A: 7B 4-bit no-image"), ("B: 7B 4-bit + ref-frames 2", "A: 7B 4-bit no-image"),
        ("C: 7B 4-bit + votes 3", "A: 7B 4-bit no-image"), ("B: 3B + ref-frames 1", "3B no-image"),
        ("B: 3B + ref-frames 2", "3B no-image"), ("C: 3B + votes 3", "3B no-image")]


def kinds(run):
    gts, c = {}, Counter()
    for line in open(run / "queries.jsonl"):
        r = json.loads(line)
        v = r["video"]
        gts.setdefault(v, read_labels(DATA / "labels" / f"{v}.csv")[0])
        g = gts[v][r["start"]:r["end"]]
        gt = PHASES[Counter(g.tolist()).most_common(1)[0][0]]
        if r["error"]:
            c["invalid"] += 1
        elif r["applied"]:
            c["helpful" if r["new"] == gt else ("harmful" if r["orig"] == gt else "wrong->wrong")] += 1
    return c


def main():
    done = [(n, d, desc) for n, d, desc in RUNS if (d / "summary.json").exists()]
    tmp = ROOT / "results" / ".val_improve_eval.csv"
    args = ["HMM=runs/bl_tcn/hmm"] + [f"R{i}={d}" for i, (_, d, _) in enumerate(done)]
    subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), "--data", str(DATA), "--split", "val",
                    "--ref", "runs/bl_tcn/hmm", "--method", *args, "--csv", str(tmp)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    ev = {r["method"]: r for r in csv.DictReader(open(tmp))}
    tmp.unlink()

    def f(x, nd=1):
        try:
            x = float(x)
        except (TypeError, ValueError):
            return "-"
        return "-" if x != x else f"{x:.{nd}f}"

    rows, info = [], {}
    h = ev["HMM"]
    rows.append(["HMM", "-", "-", "-", f(h["acc"]), f(h["edit"]), f(h["f1@25"]), "0", "-", "-", "0", "-", "-", "0"])
    for i, (name, d, desc) in enumerate(done):
        e, cfg, sm, k = ev[f"R{i}"], json.load(open(d / "config.json")), json.load(open(d / "summary.json")), kinds(d)
        extra = [] if cfg.get("use_image", True) else ["no image"]
        if cfg.get("ref_frames"):
            extra.append(f"refs {cfg['ref_frames']}")
        if cfg.get("votes", 1) > 1:
            extra.append(f"votes {cfg['votes']}")
        rows.append([name, cfg["prompt"], str(cfg["threshold"]), str(cfg["min_len"]), f(e["acc"]), f(e["edit"]),
                     f(e["f1@25"]), str(sm["queries"]), str(k["helpful"]), str(k["harmful"]),
                     f(e["changed_frames"], 0), f(e["corr_prec"]), f(e["regress"]), f(e["net_gain"], 0)])
        info[name] = dict(net=float(e["net_gain"]), reg=e["regress"], helpful=k["helpful"], harmful=k["harmful"],
                          applied=sm["applied"], invalid=sm["invalid"], calls=sm.get("vlm_calls"),
                          spc=sm.get("s_per_call"), mem=sm.get("gpu_peak_gb"), desc=desc + (", " + ", ".join(extra) if extra else ""))

    L = ["# Validation: making the VLM use the images (videos 41-48 only, on top of HMM)", "",
         "All runs: prompt v1, threshold 0.8, min_len 60, max 30 queries/video, reference = HMM (`--ref runs/bl_tcn/hmm`);",
         "21,437 val frames. Same columns as `results/val_tuning.md`. Helpful / harmful = applied changes whose segment",
         "majority GT is the new / the old label. Test videos were not used. Runs: `runs/val_improve/` (`jobs/04_val_improve.sh`).", "",
         "| Config | prompt | thr | min-len | acc | Edit | F1@25 | queries | helpful | harmful | changed frames | corr. prec % | regress % | net gain (frames) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(r) + " |" for r in rows]
    L += ["", "**Image gap** (net gain with images minus net gain of the same model without images; > 0 means the images help)",
          "and cost. s/call is measured on real VLM calls (cache misses); GPU peak = max allocated memory.", "",
          "| Config | model / setting | applied | invalid | net gain | text-only net gain | image gap | regress % | VLM calls | s/call | GPU peak GB |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, b in GAPS:
        if a in info:
            x = info[a]
            t = info.get(b)
            gap = f"{x['net'] - t['net']:+.0f}" if t else "-"
            L.append(f"| {a} | {x['desc']} | {x['applied']} | {x['invalid']} | {x['net']:+.0f} | "
                     f"{'%+.0f' % t['net'] if t else '-'} | {gap} | {f(x['reg'])} | {x['calls'] if x['calls'] is not None else '-'} | "
                     f"{x['spc'] if x['spc'] is not None else '-'} | {x['mem'] if x['mem'] is not None else '-'} |")
    for name in ("3B no-image", "A: 7B 4-bit no-image"):
        if name in info:
            x = info[name]
            L.append(f"| {name} | {x['desc']} | {x['applied']} | {x['invalid']} | {x['net']:+.0f} | - | - | {f(x['reg'])} | "
                     f"{x['calls'] if x['calls'] is not None else '-'} | {x['spc'] if x['spc'] is not None else '-'} | "
                     f"{x['mem'] if x['mem'] is not None else '-'} |")
    base = info.get(RUNS[0][0])
    if base:
        L += ["", f"**Decision rule:** a variant qualifies for test only if net gain > {base['net']:+.0f} AND regress % < "
              f"{f(base['reg'])} (the baseline row). Qualifying: " +
              (", ".join(n for n, x in info.items() if n != RUNS[0][0] and "no-image" not in n
                         and x["net"] > base["net"] and float(x["reg"]) < float(base["reg"])) or "none") + "."]
    (ROOT / "results" / "val_improve.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
