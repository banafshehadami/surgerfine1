"""Apply validated decisions to base predictions (segment geometry never changes, only labels)."""
from __future__ import annotations

import json
from pathlib import Path


from surgrefine.cholec80 import PHASE_TO_ID, TOOLS

from .prompts import candidates, parse_inputs
from .validator import validate


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_packets(path: Path) -> tuple[list[dict], dict]:
    path = Path(path)
    meta_p = path.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return load_jsonl(path), meta


def load_responses(path: Path) -> tuple[dict, dict]:
    """path = run dir (containing responses.jsonl + args.json) or a responses.jsonl file."""
    path = Path(path)
    run_dir = path if path.is_dir() else path.parent
    f = run_dir / "responses.jsonl" if path.is_dir() else path
    args = json.loads((run_dir / "args.json").read_text()) if (run_dir / "args.json").exists() else {}
    return {r["qid"]: r for r in load_jsonl(f)}, args


def apply_video(pred: dict, decisions: list[tuple[dict, dict]]) -> dict:
    """decisions: list of (packet, validated decision). Returns a new prediction dict."""
    phase_pred = pred["phase_pred"].copy()
    phase_probs = pred["phase_probs"].copy()
    tool_probs = pred.get("tool_probs")
    tool_probs = None if tool_probs is None else tool_probs.copy()
    for pk, d in decisions:
        if d["status"] != "applied":
            continue
        s, e = pk["start"], pk["end"]
        k = PHASE_TO_ID[d["phase"]]
        phase_pred[s:e] = k
        phase_probs[s:e] = 0.0
        phase_probs[s:e, k] = 1.0
        if tool_probs is not None:
            for t in d["remove_tools"]:
                tool_probs[s:e, TOOLS.index(t)] = 0.0
    out = {"phase_probs": phase_probs, "phase_pred": phase_pred}
    if tool_probs is not None:
        out["tool_probs"] = tool_probs
    return out


def decide_all(packets, responses, run_args: dict, tau: float, check_order: bool = True):
    """Validate every packet's response. Missing responses count as 'missing' (prediction kept)."""
    inputs = parse_inputs(run_args.get("inputs", "image,preds,conf,timeline,rules,tools"))
    out = []
    for pk in packets:
        r = responses.get(pk["qid"])
        if r is None:
            out.append((pk, {"status": "missing", "phase": pk["pred_phase"], "confidence": None,
                             "remove_tools": [], "evidence": None}))
            continue
        version = run_args.get("prompt", "v1")
        out.append((pk, validate(pk, r.get("raw"), candidates(pk, inputs, version), tau, check_order)))
    return out


def status_counts(decisions) -> dict:
    c = {}
    for _, d in decisions:
        c[d["status"]] = c.get(d["status"], 0) + 1
    return c
