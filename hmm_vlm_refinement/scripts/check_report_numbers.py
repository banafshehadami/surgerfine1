"""Consistency check: numbers in report/report.md (tables) vs results/*.md, plus derived numbers recomputed
from runs/*/queries.jsonl, runs/*/summary.json and the per-frame predictions.

    python scripts/check_report_numbers.py            # prints MISMATCH lines for tables, then the derived facts

The derived facts are printed (not auto-compared) so that the prose can be checked against them by hand.
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surgrefine.cholec80 import PHASES, read_labels  # noqa: E402

COL = {"acc": "acc", "prec": "prec", "rec": "rec", "jacc": "jacc", "f1": "f1", "edit": "edit", "f1@10": "f1@10",
       "f1@25": "f1@25", "f1@50": "f1@50", "#seg": "n_seg", "tool f1": "tool_f1", "changed": "changed_frames",
       "changed frames": "changed_frames", "corr. prec %": "corr_prec", "corr. prec.": "corr_prec",
       "regress %": "regress", "regression rate": "regress", "net gain": "net_gain", "queries": "queries"}
ALIAS = {"3b chosen config": "3b v1 (chosen config baseline)", "a: 7b 4-bit (plain frames)": "a: 7b 4-bit",
         "a: 7b 4-bit text only": "a: 7b 4-bit no-image", "b: 3b + 2 reference frames": "b: 3b + ref-frames 2",
         "b: 7b 4-bit + 1 reference frame": "b: 7b 4-bit + ref-frames 1", "3b + 2 ref frames": "3b + 2 ref frames (secondary)",
         "7b 4-bit text only": "7b-4bit textonly+hmm", "7b 4-bit + 1 ref frame": "7b-4bit + 1 ref frame (primary)",
         "3b chosen config (old main)": "3b v1 (chosen config baseline)", "3b text only": "3b no-image",
         "a: 7b-4bit": "a: 7b 4-bit", "a: 7b-4bit text only": "a: 7b 4-bit no-image",
         "b: 7b-4bit + 1 ref frame": "b: 7b 4-bit + ref-frames 1", "b: 7b-4bit + 2 ref frames": "b: 7b 4-bit + ref-frames 2",
         "b: 3b + 1 ref frame": "b: 3b + ref-frames 1", "b: 3b + 2 ref frames": "b: 3b + ref-frames 2",
         "c: 7b-4bit + 3 votes": "c: 7b 4-bit + votes 3", "c: 3b + 3 votes": "c: 3b + votes 3",
         "resnet-50 (frame-level)": "resnet", "causal ms-tcn (raw)": "raw", "+ median filter": "median",
         "+ mode filter": "mode", "+ hmm (viterbi) - our starting point": "hmm", "no image (text-only)": "noimage",
         "no confidences": "noconf", "no timeline": "notimeline", "threshold 0.5": "thresh0.5",
         'v2 "keep unless clearly different"': "v2_t08_m60", "v3 v2 + top-2 restriction": "v3_t08_m60",
         "tcn (raw)": "raw", "resnet (raw)": "raw", "vlm (on raw tcn)": "vlm", "textonly+hmm": "textonlyllm+hmm",
         "text-only llm + hmm": "textonlyllm+hmm", "vlm + hmm": "vlm+hmm", "full": "full", "mode (no vlm)": "mode", "3b vlm+hmm": "3b vlm+hmm (old main)"}


def norm(x):
    x = re.sub(r"<[^>]+>", "", x).replace("–", "-")
    x = re.sub(r"[*`%]", "", x).replace("−", "-").replace(",", "").strip()
    return x.split("±")[0].strip()


def md_tables(text):
    """yield (line_no, caption_text_before, header, rows)"""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| :]+\|$", lines[i + 1]):
            hdr = [c.strip() for c in lines[i].strip("|").split("|")]
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip("|").split("|")])
                j += 1
            cap = "\n".join(lines[max(0, i - 9):i])
            yield i + 1, cap, hdr, rows
            i = j
        else:
            i += 1


def load_results():
    src = {}
    for f in (ROOT / "results").glob("*.md"):
        for _, _, hdr, rows in md_tables(f.read_text()):
            h = [c.lower() for c in hdr]
            for r in rows:
                src.setdefault(f.name, {}).setdefault(norm(r[0]).lower().replace(" (chosen)", ""), {}).update(zip(h, r))
    return src


def check_tables(path, src, order=None):
    text = Path(path).read_text()
    n_bad = n_ok = 0
    for ti, (ln, cap, hdr, rows) in enumerate(md_tables(text)):
        m = re.findall(r"results/(\w+\.md)", cap)
        if order:
            m = order[ti] if isinstance(order[ti], list) else [order[ti]]
        fname = m[0] if order else (m[-1] if m else None)
        if fname is None or fname not in src:
            continue
        for r in rows:
            table = src[fname]
            key = norm(r[0]).lower()
            key = ALIAS.get(key, key)
            mv = re.match(r"(v\d),? thr (\d)\.(\d),? min_len (\d+)", key)
            if mv:
                key = f"{mv[1]}_t{mv[2]}{mv[3]}_m{mv[4]}"
            if key not in table and fname == "main_tcn.md" and key == "resnet":
                table = src["baselines_tcn.md"]
            if key not in table:
                for alt in m:
                    if alt in src and key in src[alt]:
                        table = src[alt]
                        break
            if key not in table:
                print(f"  ? {path}:{ln} row '{r[0]}' not in {fname}")
                continue
            for h, v in zip(hdr[1:], r[1:]):
                c = COL.get(norm(h).lower().strip()) or COL.get(h.lower().replace("*", "").strip())
                if fname in ("val_tuning.md", "val_improve.md"):
                    c = {"acc": "acc", "edit": "edit", "f1@25": "f1@25", "queries": "queries", "helpful": "helpful",
                         "harmful": "harmful", "changed": "changed frames", "corr. prec %": "corr. prec %",
                         "regress %": "regress %", "net gain": "net gain (frames)", "image gap": "image gap"}.get(h.lower())
                    if h.lower() == "helpful / harmful" and "/" in v:
                        a, b = v.replace("*", "").split("/")
                        v, c = a.strip(), "helpful"
                if (not c or c not in table[key]) and h.lower().replace("*", "").strip() in table[key]:
                    c = h.lower().replace("*", "").strip()   # tables whose source uses display headers
                if not c or c not in table[key]:
                    continue
                a, b = norm(v), norm(table[key][c])
                try:
                    same = abs(float(a) - float(b)) < 1e-9
                except ValueError:
                    same = a == b
                if same:
                    n_ok += 1
                else:
                    n_bad += 1
                    print(f"  MISMATCH {path}:{ln} [{fname}] row '{r[0]}' col '{h}': doc {v!r} vs results {table[key][c]!r}")
    print(f"{path}: {n_ok} table cells match, {n_bad} mismatches")


GT = {}


def gt(v):
    if v not in GT:
        GT[v] = read_labels(ROOT / "data" / "labels" / f"{v}.csv")[0]
    return GT[v]


def kinds(run):
    out = []
    for line in open(ROOT / "runs" / run / "queries.jsonl"):
        r = json.loads(line)
        g = gt(r["video"])[r["start"]:r["end"]]
        r["gt"] = PHASES[Counter(g.tolist()).most_common(1)[0][0]] if len(g) else "?"
        if r["error"]:
            r["kind"] = "invalid"
        elif r["applied"]:
            r["kind"] = "helpful" if r["new"] == r["gt"] else ("harmful" if r["orig"] == r["gt"] else "wrong->wrong")
        else:
            r["kind"] = "declined_ok" if r["orig"] == r["gt"] else "missed"
        out.append(r)
    return out


def frames(run, ref):
    """pooled fixed / broken frames and per-video acc deltas of run vs ref"""
    fixed = broken = changed = 0
    per = {}
    for f in sorted((ROOT / "runs" / run).glob("video*.npz")):
        v = f.stem
        p = np.load(f)["phase_pred"]
        q = np.load(ROOT / "runs" / ref / f.name)["phase_pred"]
        g = gt(v)[:len(p)]
        d = p != q
        changed += d.sum()
        fixed += (d & (p == g)).sum()
        broken += (d & (q == g)).sum()
        per[v] = 100 * ((p == g).mean() - (q == g).mean())
    return int(fixed), int(broken), int(changed), per


def derived():
    print("\n== derived facts ==")
    for d in sorted(x for x in (ROOT / "runs").glob("vlm_*") if x.is_dir()):
        s = json.load(open(d / "summary.json"))
        k = Counter(r["kind"] for r in kinds(d.name))
        print(f"{d.name:16s} q={s['queries']} applied={s['applied']} invalid={s['invalid']} sec={s['seconds']} "
              f"s/q={s['seconds'] / s['queries']:.2f} | " + ", ".join(f"{a} {b}" for a, b in sorted(k.items())))
    for run in ("vlm_hmm", "vlm_noimg_hmm"):
        fx, br, ch, per = frames(run, "bl_tcn/hmm")
        worse = {v: x for v, x in per.items() if x < -1e-9}
        better = {v: x for v, x in per.items() if x > 1e-9}
        print(f"{run} vs HMM: fixed {fx}, broken {br}, changed {ch} ({100 * fx / ch:.1f}% / {100 * br / ch:.1f}%); "
              f"worse {len(worse)} (min {min(worse.values()):.1f} {min(worse, key=worse.get)}), "
              f"better {len(better)} (max {max(better.values()):.1f} {max(better, key=better.get)}), "
              f"unchanged {len(per) - len(worse) - len(better)}")
    a = {(r["video"], r["start"]): r for r in kinds("vlm_hmm")}
    b = {(r["video"], r["start"]): r for r in kinds("vlm_noimg_hmm")}

    def dec(r):
        return r["new"] if r["applied"] else "keep"
    same = sum(dec(a[k]) == dec(b[k]) for k in a if k in b)
    print(f"VLM vs text-only: same segments {len(set(a) & set(b))}, same decision {same}")
    sub = all(a[k]["applied"] and a[k]["new"] == b[k]["new"] for k in b if b[k]["applied"])
    extra = Counter(a[k]["kind"] for k in a if a[k]["applied"] and not b[k]["applied"])
    print(f"  all text-only changes also made by VLM with same label: {sub}; VLM-only changes: {dict(extra)}")
    rs = kinds("vlm_hmm")
    sov = [r for r in rs if r["kind"] == "harmful" and r["orig"] == "Preparation" and r["new"] == "CalotTriangleDissection"
           and r["start"] < 60]
    print(f"start-of-video harmful: {len(sov)}, starts {sorted(set(r['start'] for r in sov))}, "
          f"len {min(r['end'] - r['start'] for r in sov)}-{max(r['end'] - r['start'] for r in sov)}, "
          f"conf {min(r['conf'] for r in sov)}-{max(r['conf'] for r in sov)}, frames {sum(r['end'] - r['start'] for r in sov)}")
    allprep = [r for r in rs if r["orig"] == "Preparation" and r["start"] == 0]
    print(f"  queried first-segment Preparation: {len(allprep)}, applied {sum(r['applied'] for r in allprep)}")
    harm = [r for r in rs if r["kind"] == "harmful"]
    print(f"harmful confs: {sorted(r['conf'] for r in harm)}")
    v76 = [r for r in harm if r["video"] == "video76"]
    print(f"video76 harmful: {[(r['start'], r['end'], r['orig'], r['new']) for r in v76]}, "
          f"frames {sum(r['end'] - r['start'] for r in v76)}")
    print(f"vlm_hmm kinds: {Counter(r['kind'] for r in rs)}")
    th = kinds("vlm_th05")
    print(f"th05 harmful confs: {sorted(r['conf'] for r in th if r['kind'] == 'harmful')}")
    val = kinds("../runs/val/v1_t08_m60") if False else None
    vrs = []
    for line in open(ROOT / "runs/val/v1_t08_m60/queries.jsonl"):
        vrs.append(json.loads(line))
    vk = kinds("val/v1_t08_m60")
    print(f"val chosen kinds: {Counter(r['kind'] for r in vk)}; harmful confs "
          f"{sorted(r['conf'] for r in vk if r['kind'] == 'harmful')}; "
          f"start-of-video harmful {[(r['video'], r['start']) for r in vk if r['kind'] == 'harmful' and r['start'] == 0]}")
    aud = list(csv.DictReader(open(ROOT / "runs/vlm_hmm/audit.csv")))
    col = "evidence_matches_image (y/n)"
    tab = Counter((r["kind"], r[col]) for r in aud)
    for k in ("helpful", "harmful", "declined_ok", "missed"):
        n = sum(v for (a_, _), v in tab.items() if a_ == k)
        y, p = tab[(k, "y")], tab[(k, "partial")]
        print(f"audit {k:12s} n={n} y={y} partial={p} n={tab[(k, 'n')]} y%={100 * y / n:.0f} y|p%={100 * (y + p) / n:.0f}")
    n = len(aud)
    y = sum(r[col] == "y" for r in aud)
    p = sum(r[col] == "partial" for r in aud)
    imgs = sum(len(r["images"].split()) for r in aud)
    uimgs = len({i for r in aud for i in r["images"].split()})
    print(f"audit all n={n} y={y} p={p} y%={100 * y / n:.0f} y|p%={100 * (y + p) / n:.0f}; images {imgs} (unique {uimgs})")
    sov_a = [r for r in aud if r["kind"] == "harmful" and r["orig"] == "Preparation" and int(r["start"]) < 60]
    print(f"audit start-of-video harmful rows: {len(sov_a)}: {[(r['video'], r[col]) for r in sov_a]}")
    full = kinds("vlm_full")
    print(f"vlm_full kinds: {Counter(r['kind'] for r in full)}")


if __name__ == "__main__":
    src = load_results()
    check_tables(ROOT / "report/report.md", src)
    check_tables(ROOT / "report/slides.md", src, order=["main_tcn.md", "val_tuning.md", "main_vs_hmm.md", None, "val_improve.md", ["main_vs_hmm.md", "paired_bootstrap.md"]])
    derived()
