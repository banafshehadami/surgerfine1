"""Training-free VLM refinement of phase (and tool) predictions.

Unit of work = a *suspicious segment* of the base model's phase timeline:
  - shorter than `min_len` seconds, or
  - mean max-probability below `tau`, or
  - entered through a transition the workflow rules do not allow.
For each one we build an evidence packet (frames from the segment, the surrounding
timeline, the model's top candidate phases with confidences, predicted instruments,
and workflow rules), ask the VLM for a JSON decision, validate it, and apply it to
the whole segment only if it is valid and confident enough. Everything else keeps
the original prediction.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .cholec80 import (ALLOWED_TRANSITIONS, NUM_TOOLS, PHASES, SPLITS, TOOLS, frame_path, read_labels,
                       workflow_rules_text)
from .predictions import segments


@dataclass
class RefineConfig:
    min_len: int = 30            # seconds; shorter predicted segments are queried
    tau: float = 0.6             # mean confidence below this -> queried
    frames_per_query: int = 3
    context_sec: int = 600       # timeline window shown around the segment
    causal: bool = False         # if True, timeline shows only the past (no future segments)
    threshold: float = 0.5       # minimum VLM confidence to apply a change
    max_queries: int = 60        # per video
    use_image: bool = True
    use_timeline: bool = True
    use_rules: bool = True
    use_conf: bool = True
    use_tools: bool = True
    refine_tools: bool = False   # also let the VLM keep/remove borderline tool detections
    restrict: bool = True        # answer must be one of the candidate phases (neighbours + model top-2)
    tool_band: tuple = (0.3, 0.7)
    prompt: str = "v1"            # v1: original; v2: conservative + describe first; v3: v2 + workflow-consistent top-2 only
    ref_frames: int = 0          # K labelled reference frames per candidate phase, from TRAINING videos (0 = off)
    votes: int = 1               # N queries with different frame samples; change only if all N agree
    seed: int = 0                # for reference-frame and vote frame sampling


@dataclass
class Query:
    video: str
    start: int
    end: int
    orig_phase: int
    prompt: str
    image_paths: list = field(default_factory=list)
    borderline_tools: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    image_labels: list = field(default_factory=list)   # text shown right before each image ([] = none)


def reference_bank(labels_dir, frames_dir, k: int, seed: int = 0) -> dict:
    """phase index -> k (path, video, second) reference frames from TRAINING videos only (1-40).
    For each phase, k training videos that contain it are drawn with a fixed seed, and the frame in the middle
    of that video's longest segment of the phase is used. The same references are used for every query."""
    train = SPLITS["train"]
    gts = {v: read_labels(Path(labels_dir) / f"{v}.csv")[0] for v in train}
    bank = {}
    for p in range(len(PHASES)):
        have = [v for v in train if (gts[v] == p).any()]
        pick = random.Random(seed * 1000 + p).sample(have, min(k, len(have)))
        refs = []
        for v in pick:
            best = max((sg for sg in segments(gts[v]) if sg[0] == p), key=lambda sg: sg[2] - sg[1])
            t = (best[1] + best[2]) // 2
            refs.append((str(frame_path(frames_dir, v, int(t))), v, int(t)))
        bank[p] = refs
    return bank

def fmt_time(s: int) -> str:
    return f"{s // 60:02d}:{s % 60:02d}"


def suspicious_segments(pred, probs, cfg: RefineConfig):
    segs = segments(pred)
    conf = probs.max(1)
    out = []
    for i, (lab, s, e) in enumerate(segs):
        short = (e - s) < cfg.min_len
        lowc = conf[s:e].mean() < cfg.tau
        bad_tr = i > 0 and PHASES[lab] not in ALLOWED_TRANSITIONS[PHASES[segs[i - 1][0]]]
        if short or lowc or bad_tr:
            # rank: worst first, so the per-video budget goes to the most doubtful segments
            score = (e - s) / cfg.min_len + conf[s:e].mean() - (1.0 if bad_tr else 0.0)
            out.append((score, i, lab, s, e))
    out.sort()
    keep = sorted(out[: cfg.max_queries], key=lambda x: x[3])
    return [(lab, s, e) for _, _, lab, s, e in keep]


def timeline_text(labels, probs, s, e, cfg: RefineConfig):
    lo = max(0, s - cfg.context_sec)
    hi = e if cfg.causal else min(len(labels), e + cfg.context_sec)
    pieces = [(lab, a + lo, b + lo, "") for lab, a, b in segments(labels[lo:s])]
    pieces.append((int(labels[s]), s, e, "   <-- SEGMENT UNDER REVIEW"))
    pieces += [(lab, a + e, b + e, "") for lab, a, b in segments(labels[e:hi])]
    lines = []
    for lab, a, b, tag in pieces:
        c = f" (mean conf {probs[a:b].max(1).mean():.2f})" if cfg.use_conf else ""
        lines.append(f"  {fmt_time(a)}-{fmt_time(b)} ({b - a:>4d}s) {PHASES[lab]}{c}{tag}")
    return "\n".join(lines)


def _ok(a: int, b: int) -> bool:
    """Transition a -> b is allowed by the workflow rules (staying in the same phase is always allowed)."""
    return a == b or PHASES[b] in ALLOWED_TRANSITIONS[PHASES[a]]


def segment_frame_idx(s, e, cfg: RefineConfig, sample: int = 0):
    """sample 0: uniform (the original sampling); sample j>0: a seeded random draw of distinct seconds."""
    if sample == 0:
        idx = np.linspace(s, e - 1, cfg.frames_per_query).round().astype(int)
        return sorted(set(idx.tolist()))
    rng = np.random.default_rng([cfg.seed, s, e, sample])
    n = min(cfg.frames_per_query, e - s)
    return sorted(int(t) for t in rng.choice(np.arange(s, e), size=n, replace=False))


def build_query(video, labels, probs, tool_probs, lab, s, e, cfg: RefineConfig, frames_dir,
                sample: int = 0, refbank: dict | None = None) -> Query:
    parts = []
    use_refs = cfg.use_image and cfg.ref_frames > 0 and refbank is not None
    if use_refs:
        parts.append(f"The first images, labelled 'Segment frame', are laparoscopic frames sampled from "
                     f"{fmt_time(s)} to {fmt_time(e)} of a cholecystectomy video (the segment under review). "
                     f"The following images, labelled 'Reference: <phase>', are example frames of each candidate "
                     f"phase taken from other cholecystectomy videos ({cfg.ref_frames} per phase). Compare the "
                     f"segment frames with the references: which phase do they look most like?")
    elif cfg.use_image:
        parts.append(f"The {cfg.frames_per_query} attached images are laparoscopic frames sampled "
                     f"from {fmt_time(s)} to {fmt_time(e)} of a cholecystectomy video.")
    else:
        parts.append(f"No images are available. Decide from the text only. The segment spans {fmt_time(s)} to {fmt_time(e)}.")
    if cfg.use_rules:
        parts.append(workflow_rules_text())
    else:
        parts.append("Valid phases: " + ", ".join(PHASES))
    parts.append(f"\nThe phase recognition model predicted '{PHASES[lab]}' for this {e - s}-second segment.")
    if cfg.use_conf:
        mp = probs[s:e].mean(0)
        top = np.argsort(-mp)[:3]
        parts.append("Model's mean phase probabilities in the segment: " +
                     ", ".join(f"{PHASES[k]} {mp[k]:.2f}" for k in top))
    borderline = []
    if cfg.use_tools and tool_probs is not None:
        tp = tool_probs[s:e].mean(0)
        present = [f"{TOOLS[k]} ({tp[k]:.2f})" for k in range(NUM_TOOLS) if tp[k] >= 0.5]
        parts.append("Instrument detector (mean presence prob.): " + (", ".join(present) or "none above 0.5"))
        borderline = [k for k in range(NUM_TOOLS) if cfg.tool_band[0] <= tp[k] < cfg.tool_band[1]]
        if cfg.refine_tools and borderline:
            parts.append("Uncertain instruments to verify in the images: " + ", ".join(TOOLS[k] for k in borderline))
    if cfg.use_timeline:
        when = "before" if cfg.causal else "around"
        parts.append(f"\nPredicted phase timeline {when} the segment (mm:ss):\n" +
                     timeline_text(labels, probs, s, e, cfg))
    # candidate answers: current label, neighbouring segments' labels, model's top-2 phases
    mp = probs[s:e].mean(0)
    cands = {int(lab), *[int(k) for k in np.argsort(-mp)[:2]]}
    if s > 0:
        cands.add(int(labels[s - 1]))
    if e < len(labels) and not cfg.causal:
        cands.add(int(labels[e]))
    if cfg.prompt == "v3":
        # a change is only allowed to the model's top-2 phases that fit the neighbouring phases under the rules
        prev = int(labels[s - 1]) if s > 0 else None
        nxt = int(labels[e]) if (e < len(labels) and not cfg.causal) else None
        cands = {int(lab)} | {int(k) for k in np.argsort(-mp)[:2]
                              if (prev is None or _ok(prev, int(k))) and (nxt is None or _ok(int(k), nxt))}
    cands = sorted(cands)
    allowed = [PHASES[k] for k in cands] if cfg.restrict else PHASES
    schema = {"phase": "<one of: " + " | ".join(allowed) + ">",
              "confidence": "<0.0-1.0, how sure you are of your answer>",
              "evidence": "<one short sentence naming what you see / which rule applies>"}
    if use_refs:
        schema["evidence"] = ("<one short sentence: what the segment frames show and which reference they "
                              "resemble most>")
    if cfg.refine_tools and borderline:
        schema["tools"] = {TOOLS[k]: "keep | remove" for k in borderline}
    if cfg.prompt in ("v2", "v3"):
        schema = {"observation": "<first describe what the frames show: instruments, anatomy, actions>", **schema}
        parts.append(f"\nTask: decide the surgical phase for the segment under review. The current label is "
                     f"'{PHASES[lab]}'. Keep the current label unless the frames clearly show a different phase. "
                     "If unsure, answer the current label. First describe what you see (instruments, anatomy), "
                     "then pick the phase. Reply with ONLY this JSON:\n" + json.dumps(schema, indent=1))
    elif use_refs:
        parts.append("\nTask: decide the correct surgical phase for the segment under review. Compare the segment "
                     "frames with the reference frames of the candidate phases. Keep the model's prediction unless "
                     "the images and workflow clearly contradict it. Reply with ONLY this JSON:\n"
                     + json.dumps(schema, indent=1))
    else:
        parts.append("\nTask: decide the correct surgical phase for the segment under review. Keep the model's "
                 "prediction unless the images and workflow clearly contradict it. Reply with ONLY this JSON:\n"
                     + json.dumps(schema, indent=1))
    prompt = "\n".join(parts)

    paths, img_labels = [], []
    if cfg.use_image:
        paths = [str(frame_path(frames_dir, video, int(t))) for t in segment_frame_idx(s, e, cfg, sample)]
        if use_refs:
            img_labels = [f"Segment frame {i + 1}:" for i in range(len(paths))]
            for k in (cands if cfg.restrict else range(len(PHASES))):
                for path, _, _ in refbank[k]:
                    paths.append(path)
                    img_labels.append(f"Reference: {PHASES[k]}")
    return Query(video, s, e, lab, prompt, paths, borderline, cands if cfg.restrict else list(range(len(PHASES))),
                 img_labels)




def parse_and_validate(text: str, q: Query):
    """Return (decision dict, None) or (None, error string). Deterministic schema check."""
    text = text or ""
    if "{" not in text:
        return None, "no_json"
    d, dec = None, json.JSONDecoder()
    for i, ch in enumerate(text):  # first position that decodes to a JSON object (tolerates fences / chatter)
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                d = obj
                break
    if d is None:
        return None, "bad_json"
    ph = d.get("phase")
    if ph not in PHASES:
        return None, "bad_phase"
    if q.candidates and PHASES.index(ph) not in q.candidates:
        return None, "not_candidate"
    try:
        c = float(d.get("confidence", 0))
    except (TypeError, ValueError):
        return None, "bad_conf"
    if not 0 <= c <= 1:
        return None, "bad_conf"
    tools = {}
    if isinstance(d.get("tools"), dict):
        for k, v in d["tools"].items():
            if k in TOOLS and TOOLS.index(k) in q.borderline_tools and v in ("keep", "remove"):
                tools[k] = v
    return {"phase": PHASES.index(ph), "confidence": c, "evidence": str(d.get("evidence", ""))[:300],
            "tools": tools}, None


class Cache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.d = {}
        if self.path.exists():
            for line in open(self.path):
                try:
                    r = json.loads(line)
                    self.d[r["key"]] = r["response"]
                except Exception:
                    pass

    @staticmethod
    def key(model, prompt, paths):
        return hashlib.sha1(json.dumps([model, prompt, paths]).encode()).hexdigest()

    def get(self, k):
        return self.d.get(k)

    def put(self, k, response, extra):
        self.d[k] = response
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"key": k, "response": response, **extra}) + "\n")


def refine_video(video, probs, tool_probs, backend, cfg: RefineConfig, frames_dir, cache: Cache | None, log,
                 init_labels=None):
    """Returns (refined phase labels, refined tool labels or None, list of per-query records).
    init_labels: start from another method's output (e.g. HMM-smoothed) instead of argmax(probs)."""
    labels = probs.argmax(1).copy() if init_labels is None else np.asarray(init_labels)[: len(probs)].copy()
    tool_pred = None if tool_probs is None else (tool_probs >= 0.5).astype(np.int64)
    records = []
    refbank = (reference_bank(Path(frames_dir).parent / "labels", frames_dir, cfg.ref_frames, cfg.seed)
               if cfg.ref_frames > 0 and cfg.use_image else None)

    def ask(q, s, e):
        k = Cache.key(backend.name, q.prompt, q.image_paths)
        resp = cache.get(k) if cache else None
        if resp is None:
            imgs = [Image.open(p).convert("RGB") for p in q.image_paths]
            resp = backend.generate(q.prompt, imgs, {"video": video, "start": s, "end": e,
                                                    "image_labels": q.image_labels})
            if cache:
                cache.put(k, resp, {"video": video, "start": s, "end": e})
        return parse_and_validate(resp, q)

    for lab, s, e in suspicious_segments(labels, probs, cfg):
        qs = [build_query(video, labels, probs, tool_probs, lab, s, e, cfg, frames_dir, sample=j, refbank=refbank)
              for j in range(max(1, cfg.votes))]
        q = qs[0]
        if cfg.prompt == "v3" and q.candidates == [int(lab)]:
            rec = {"video": video, "start": s, "end": e, "orig": PHASES[lab], "new": PHASES[lab], "conf": None,
                   "applied": False, "error": None, "evidence": "skipped: no rule-consistent alternative",
                   "tools": None, "images": q.image_paths, "skipped": True}
            records.append(rec)
            if log:
                log(rec)
            continue
        results = [ask(qq, s, e) for qq in qs]
        dec, err = results[0]
        votes = None
        if len(qs) > 1:
            votes = [{"phase": PHASES[d["phase"]] if d else None, "conf": d["confidence"] if d else None,
                      "error": er, "images": qq.image_paths} for (d, er), qq in zip(results, qs)]
            if dec is not None and all(d is not None and d["phase"] == dec["phase"] for d, _ in results):
                dec = {**dec, "confidence": min(d["confidence"] for d, _ in results)}  # all must clear the threshold
            elif dec is not None:
                dec = {**dec, "confidence": 0.0}   # disagreement -> never applied
                err = None
        applied = False
        if dec is not None and dec["confidence"] >= cfg.threshold:
            if dec["phase"] != lab:
                labels[s:e] = dec["phase"]
                applied = True
            if tool_pred is not None:
                for name, act in dec["tools"].items():
                    tool_pred[s:e, TOOLS.index(name)] = 1 if act == "keep" else 0
        rec = {"video": video, "start": s, "end": e, "orig": PHASES[lab],
               "new": PHASES[dec["phase"]] if dec else None, "conf": dec["confidence"] if dec else None,
               "applied": applied, "error": err, "evidence": dec["evidence"] if dec else None,
               "tools": dec["tools"] if dec else None, "images": q.image_paths}
        if votes is not None:
            rec["votes"] = votes
            rec["agree"] = dec is not None and dec["confidence"] > 0
        records.append(rec)
        if log:
            log(rec)
    return labels, tool_pred, records
