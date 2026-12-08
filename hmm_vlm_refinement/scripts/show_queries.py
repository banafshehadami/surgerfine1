"""Read a refinement run's decisions next to the ground truth (for the pilot and the explanation audit).

    python scripts/show_queries.py runs/pilot --data data            # every decision
    python scripts/show_queries.py runs/vlm_full --audit 10          # 10 helpful / 10 harmful / 10 declined -> audit.csv
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.cholec80 import PHASES, read_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--audit", type=int, default=0, help="sample N per category into <run>/audit.csv")
    a = ap.parse_args()

    gts, rows = {}, []
    for line in open(a.run / "queries.jsonl"):
        r = json.loads(line)
        v = r["video"]
        if v not in gts:
            gts[v] = read_labels(a.data / "labels" / f"{v}.csv")[0]
        g = gts[v][r["start"]:r["end"]]
        r["gt"] = PHASES[Counter(g.tolist()).most_common(1)[0][0]] if len(g) else "?"
        if r["error"]:
            r["kind"] = "invalid:" + r["error"]
        elif r["applied"]:
            r["kind"] = "helpful" if r["new"] == r["gt"] else ("harmful" if r["orig"] == r["gt"] else "wrong->wrong")
        else:
            r["kind"] = "declined_ok" if r["orig"] == r["gt"] else "missed"
        rows.append(r)

    kinds = Counter(r["kind"] for r in rows)
    print(f"{len(rows)} queries: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
    if not a.audit:
        for r in rows:
            print(f"[{r['kind']:>12}] {r['video']} {r['start']:>5}-{r['end']:<5} {r['orig']:>24} -> "
                  f"{str(r['new']):<24} gt={r['gt']:<24} conf={r['conf']}  {r['evidence']}")
        return
    random.seed(0)
    pick = []
    for k in ("helpful", "harmful", "declined_ok", "missed"):
        group = [r for r in rows if r["kind"] == k]
        pick += random.sample(group, min(a.audit, len(group)))
    with open(a.run / "audit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "video", "start", "end", "orig", "new", "gt", "conf", "evidence", "images",
                    "evidence_matches_image (y/n)", "notes"])
        for r in pick:
            w.writerow([r["kind"], r["video"], r["start"], r["end"], r["orig"], r["new"], r["gt"], r["conf"],
                        r["evidence"], " ".join(r["images"]), "", ""])
    print(f"wrote {len(pick)} rows to {a.run / 'audit.csv'} (fill in the last two columns by looking at the frames)")


if __name__ == "__main__":
    main()
