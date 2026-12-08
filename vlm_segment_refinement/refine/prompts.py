"""Turn an evidence packet into a VLM prompt.

Evidence components (switch on/off for ablations with --inputs):
    image     segment frames + context frames
    preds     predicted phase of the segment, candidate list, stable neighbouring predictions
    conf      base-model confidence and mean phase probabilities
    timeline  predicted timeline before/after the segment, position in the video
    rules     workflow order, instrument cues and typical durations (training statistics)
    tools     instrument-presence probabilities from the tool head

Typical settings:
    full method      image,preds,conf,timeline,rules,tools
    text-only LLM    preds,conf,timeline,rules,tools
    image-only VLM   image
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from surgrefine.cholec80 import PHASES, frame_path

from .knowledge import phase_list_text, rules_text

ALL_INPUTS = ("image", "preds", "conf", "timeline", "rules", "tools")
PROMPT_VERSIONS = ("v1", "v2")
PROMPT_VERSION = "v2"          # default
# v1: "keep or relabel?" question, decision field first.
# v2: neutral "which phase is shown?" question, candidates in surgical order, evidence before the answer,
#     base-rate and boundary guidance. Written after v1 relabeled 96% of validation segments.


def parse_inputs(s: str) -> tuple[str, ...]:
    if s in ("all", "full"):
        return ALL_INPUTS
    parts = tuple(x.strip() for x in s.split(",") if x.strip())
    bad = [x for x in parts if x not in ALL_INPUTS]
    if bad:
        raise ValueError(f"unknown input component(s) {bad}; choose from {ALL_INPUTS}")
    return parts


def _mmss(sec) -> str:
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


def candidates(packet: dict, inputs, version: str = "v1") -> list[str]:
    if "preds" not in inputs:
        return list(PHASES)
    c = list(packet["candidates"])
    return sorted(c, key=PHASES.index) if version == "v2" else c


def system_prompt(inputs, tool_actions: bool, version: str = "v1") -> str:
    has_preds = "preds" in inputs
    has_img = "image" in inputs
    lines = [
        "You are an expert assistant for laparoscopic cholecystectomy videos (Cholec80 dataset, 1 frame per second).",
        "The seven surgical phases are:",
        phase_list_text(),
        "",
    ]
    if has_preds and version == "v1":
        lines += [
            "An automatic phase-recognition model has labeled every second of the video. You review one predicted "
            "segment that is suspicious (short or low confidence) and decide whether its predicted phase is correct "
            "or should be relabeled to one of the candidate phases.",
            "",
            "Decision policy:",
            "- Keep the prediction unless the frames and the context clearly support a different candidate.",
            "- Recognition models often produce short false segments ('flicker') inside a long phase. A short segment "
            "between two stable segments of the same phase is usually an error, unless the frames clearly show the "
            "activity of the predicted phase.",
            "- Some phases are legitimately short (for example GallbladderRetraction or Preparation).",
            "- Only choose a phase from the candidate list.",
            "- Give a calibrated confidence: low when the frames are ambiguous.",
        ]
    elif has_preds:
        lines += [
            "An automatic phase-recognition model has labeled every second of the video. It is right for about "
            "9 of every 10 seconds, but it makes short mistakes. You look at one short predicted segment and say "
            "which phase the segment really shows. The predicted phase is one of the candidates, and it is the "
            "correct answer whenever the evidence is consistent with it.",
            "",
            "How to decide:",
        ]
        if has_img:
            lines += ["- First look at the frames inside the segment: which instruments and anatomy are visible and "
                      "what action is happening. Compare them with the frames before and after the segment."]
        lines += [
            "- A short segment of phase X lying between two stable segments of the same phase Y is usually a "
            "mistake: answer Y, unless the evidence clearly shows the activity of X.",
            "- If the phases before and after the segment differ (A before, B after), the segment usually belongs "
            "to A or B; the predicted phase is often right and only the exact boundary is uncertain.",
            "- Short phases at the very start (Preparation) and at the end (GallbladderRetraction, "
            "CleaningCoagulation) of a video are often real.",
            "- Only answer with a phase from the candidate list.",
            "- Confidence: how sure you are that your answer is the true phase (low when the evidence is ambiguous).",
        ]
    else:
        lines += ["You are shown frames from one segment of the video. Decide which phase the segment shows."]
    if "rules" in inputs:
        lines += ["", "Procedural knowledge:", rules_text()]
    if version == "v2":
        schema = ['"evidence": "<at most 30 words: what you see / what supports the answer>"',
                  '"phase": "<phase name>"', '"confidence": <number between 0 and 1>']
        if tool_actions and "tools" in inputs:
            schema.insert(2, '"remove_tools": [<instrument names>]')
    else:
        schema = ['"decision": "keep" or "relabel"'] if has_preds else []
        schema += ['"phase": "<phase name>"', '"confidence": <number between 0 and 1>']
        if tool_actions and "tools" in inputs:
            schema += ['"remove_tools": [<instrument names>]']
        schema += ['"evidence": "<at most 30 words on what supports the decision>"']
    lines += ["", "Answer with exactly one JSON object and nothing else:", "{" + ", ".join(schema) + "}"]
    return "\n".join(lines)


def build_prompt(packet: dict, inputs, frames_dir: Path | None = None, tool_actions: bool = False,
                 allow_missing: bool = False, version: str = "v1"):
    """Returns (system, parts). parts = list of ("text", str) or ("image", Path)."""
    inputs = tuple(inputs)
    has_preds = "preds" in inputs
    parts: list[tuple[str, object]] = []

    if "image" in inputs:
        parts.append(("text", "Video frames (1 fps). Each frame is labeled with its time and its position relative "
                              "to the segment under review."))
        pa, na = packet.get("prev_anchor"), packet.get("next_anchor")
        k = 0
        for f in packet["frames"]:
            p = frame_path(frames_dir, packet["video"], f["sec"]) if frames_dir else Path(f["file"])
            if frames_dir is not None and not p.exists():
                if allow_missing:
                    continue
                raise FileNotFoundError(f"missing frame {p} (use --allow-missing to skip)")
            k += 1
            if f["role"] == "before":
                where = "before the segment" + (f" (stable prediction there: {pa['phase']})" if has_preds and pa else "")
            elif f["role"] == "after":
                where = "after the segment" + (f" (stable prediction there: {na['phase']})" if has_preds and na else "")
            else:
                where = "inside the segment under review"
            parts.append(("text", f"[Frame {k}] t={_mmss(f['sec'])}, {where}:"))
            parts.append(("image", p))

    t = [f"Segment under review: {packet['start_mmss']}-{packet['end_mmss']} ({packet['length']} s)."]
    if "timeline" in inputs and packet.get("video_len"):
        pct = 100 * packet["start"] / max(packet["video_len"], 1)
        t.append(f"Video length: {_mmss(packet['video_len'])}; the segment starts at {pct:.0f}% of the video.")
    elif "timeline" in inputs:
        t.append(f"Elapsed time since the start of the video: {packet['start_mmss']}.")
    if has_preds:
        t.append(f"Predicted phase of the segment: {packet['pred_phase']}.")
        pa, na = packet.get("prev_anchor"), packet.get("next_anchor")
        t.append("Stable prediction before: " + (f"{pa['phase']} ({_mmss(pa['start'])}-{_mmss(pa['end'])})." if pa else "none (start of video)."))
        if not packet.get("causal"):
            t.append("Stable prediction after: " + (f"{na['phase']} ({_mmss(na['start'])}-{_mmss(na['end'])})." if na else "none (end of video)."))
    if "conf" in inputs:
        mp = ", ".join(f"{k} {v:.2f}" for k, v in packet["mean_probs"].items())
        t.append(f"Model confidence in this segment (mean max-probability): {packet['mean_conf']:.2f}. Mean phase probabilities: {mp}.")
    if "timeline" in inputs:
        tb = "; ".join(f"{p} {d}s" for p, d in packet["timeline_before"]) or "none"
        t.append(f"Predicted timeline just before the segment (phase duration): {tb}.")
        if not packet.get("causal"):
            ta = "; ".join(f"{p} {d}s" for p, d in packet["timeline_after"]) or "none"
            t.append(f"Predicted timeline just after the segment: {ta}.")
    if "tools" in inputs and packet.get("tool_probs"):
        tp = ", ".join(f"{k} {v:.2f}" for k, v in packet["tool_probs"].items())
        t.append(f"Instrument-presence model, mean probability over the segment (>=0.5 means predicted visible): {tp}.")

    cands = candidates(packet, inputs, version)
    if has_preds and version == "v2":
        t.append(f"Which phase does the segment under review show? Candidate phases: {', '.join(cands)}.")
    elif has_preds:
        t.append(f"Candidate phases: {', '.join(cands)}.")
        t.append(f"Should this segment keep the predicted phase '{packet['pred_phase']}' or be relabeled to another candidate?")
    else:
        t.append(f"Which phase does this segment show? Choose one of: {', '.join(cands)}.")
    if tool_actions and "tools" in inputs and packet.get("tool_probs"):
        t.append("In remove_tools, list instruments predicted visible (probability >= 0.5) that you cannot see in any "
                 "segment frame; use [] if none.")
    t.append("Reply with the JSON object only.")
    parts.append(("text", "\n".join(t)))
    return system_prompt(inputs, tool_actions, version), parts


def prompt_hash(system: str, parts) -> str:
    h = hashlib.sha1(system.encode())
    for kind, v in parts:
        h.update(kind.encode())
        h.update(str(v if kind == "text" else f"{Path(v).parent.name}/{Path(v).name}").encode())
    return h.hexdigest()[:16]
