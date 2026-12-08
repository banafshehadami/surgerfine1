"""Deterministic checker: a VLM answer changes a prediction only if it passes every check.

Status codes (one per query):
    keep                 valid answer that keeps the prediction
    applied              valid relabel (and/or tool removal) that is applied
    invalid_json         no parsable JSON object in the answer
    bad_phase            phase not in the candidate list
    illegal_transition   relabel would break the allowed workflow order w.r.t. the stable neighbours
    low_conf             relabel with confidence < tau
Anything other than "applied" leaves the base prediction unchanged.
"""
from __future__ import annotations

import json
import re

from surgrefine.cholec80 import PHASE_TO_ID, PHASES, TOOLS, transition_matrix

_A = transition_matrix()
_TOOL_LC = {t.lower(): t for t in TOOLS}


def extract_json(text: str):
    if text is None:
        return None
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    return None


def _norm_phase(x):
    if not isinstance(x, str):
        return None
    k = re.sub(r"[\s_\-]", "", x).lower()
    for p in PHASES:
        if p.lower() == k:
            return p
    return None


def legal(prev_phase, new_phase, next_phase) -> bool:
    ok = True
    if prev_phase:
        ok &= _A[PHASE_TO_ID[prev_phase], PHASE_TO_ID[new_phase]] > 0
    if next_phase:
        ok &= _A[PHASE_TO_ID[new_phase], PHASE_TO_ID[next_phase]] > 0
    return bool(ok)


def validate(packet: dict, raw: str, cands: list[str], tau: float, check_order: bool = True) -> dict:
    cur = packet["pred_phase"]
    d = {"status": None, "phase": cur, "confidence": None, "remove_tools": [], "evidence": None}
    obj = extract_json(raw)
    if obj is None:
        d["status"] = "invalid_json"
        return d
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = min(max(conf, 0.0), 1.0)
    d["confidence"] = conf
    d["evidence"] = str(obj.get("evidence", ""))[:300]

    ph = _norm_phase(obj.get("phase"))
    decision = str(obj.get("decision", "")).lower()
    if decision == "keep":
        ph = cur
    if ph is None or ph not in cands:
        d["status"] = "bad_phase"
        return d

    rt = obj.get("remove_tools") or []
    rt = [_TOOL_LC.get(str(x).lower()) for x in rt] if isinstance(rt, list) else []
    present = {k for k, v in (packet.get("tool_probs") or {}).items() if v >= 0.5}
    rt = [x for x in rt if x in present]

    if ph == cur and not rt:
        d["status"] = "keep"
        return d
    if conf < tau:
        d["status"] = "low_conf"
        return d
    if ph != cur and check_order:
        prev = (packet.get("prev_anchor") or {}).get("phase") or packet.get("prev_frame_phase")
        nxt = (packet.get("next_anchor") or {}).get("phase") or packet.get("next_frame_phase")
        if not legal(prev, ph, nxt):
            d["status"] = "illegal_transition"
            return d
    d.update(status="applied", phase=ph, remove_tools=rt)
    return d
