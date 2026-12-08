"""Rough, keyword-based count of what the VLM's evidence sentences cite (for the explanation audit).

    python scripts/evidence_source.py runs/vlm_hmm [runs/val/v1_t08_m60 ...]

Per valid decision, the evidence sentence is tagged
  text   : cites the text packet (instrument detector / probabilities / the model / numbers like 0.83),
  visual : no text-packet cue, but describes something seen (anatomy, an instrument acting, bleeding, ...),
  other  : neither (e.g. only restates a rule).
This is a heuristic on wording only; the manual audit (audit.csv) checks whether the sentence matches the frames.
"""
import json
import re
import sys
from collections import Counter

TEXT = re.compile(r"detector|probabilit|\bprob\b|presence|model'?s|predict|confidence|\b0\.\d+|\(\d\.\d+\)", re.I)
VISUAL = re.compile(r"\b(visible|seen|see|shows?n?|frames?|image|tissue|liver|gallbladder|duct|artery|bleed|"
                    r"blood|clip|bag|fat|smoke|cavity|dissect\w*|retract\w*|cut\w*|separat\w*)\b", re.I)


def tag(ev: str) -> str:
    if TEXT.search(ev):
        return "text"
    return "visual" if VISUAL.search(ev) else "other"


for run in sys.argv[1:]:
    by_kind = {"all": Counter(), "applied": Counter()}
    for line in open(f"{run}/queries.jsonl"):
        r = json.loads(line)
        if r.get("error") or r.get("skipped") or r.get("evidence") is None:
            continue
        t = tag(r["evidence"])
        by_kind["all"][t] += 1
        if r["applied"]:
            by_kind["applied"][t] += 1
    for k, c in by_kind.items():
        n = sum(c.values())
        print(f"{run} [{k}] n={n}: " + ", ".join(f"{t} {c[t]} ({c[t] / n * 100:.0f}%)" for t in ("text", "visual", "other")
                                                     if n) )
