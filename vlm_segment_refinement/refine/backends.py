"""Answer generators. Every backend returns raw text that the validator parses.

    hf      Hugging Face transformers, local GPU (Qwen2.5-VL-3B/7B-Instruct by default)
    openai  any OpenAI-compatible chat endpoint, e.g. a vLLM server running Qwen2.5-VL
    mock    always "keep"            -> sanity check: must reproduce the base model exactly
    oracle  majority ground truth    -> upper bound of the trigger policy + candidate set (uses labels!)
    rules   deterministic heuristic  -> rule-based phase-tool baseline (no VLM)
"""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import numpy as np

from surgrefine.cholec80 import PHASE_TO_ID, PHASES, read_labels, transition_matrix


class Backend:
    name = "base"
    uses_images = False

    def generate(self, system: str, parts, packet: dict, cands: list[str]) -> str:
        raise NotImplementedError


# --------------------------------------------------------------------------- non-VLM backends

class MockKeep(Backend):
    name = "mock"

    def generate(self, system, parts, packet, cands):
        cur = packet["pred_phase"] if packet["pred_phase"] in cands else cands[0]
        return json.dumps({"decision": "keep", "phase": cur, "confidence": 1.0, "evidence": "mock"})


class Oracle(Backend):
    """Majority ground-truth phase of the segment if it is a candidate. NOT a method: an upper bound."""
    name = "oracle"

    def __init__(self, labels_dir: Path):
        self.labels_dir = Path(labels_dir)
        self.cache = {}

    def generate(self, system, parts, packet, cands):
        v = packet["video"]
        if v not in self.cache:
            self.cache[v] = read_labels(self.labels_dir / f"{v}.csv")[0]
        gt = self.cache[v][packet["start"]:packet["end"]]
        maj = PHASES[int(np.bincount(gt, minlength=len(PHASES)).argmax())] if len(gt) else packet["pred_phase"]
        ph = maj if maj in cands else packet["pred_phase"]
        dec = "keep" if ph == packet["pred_phase"] else "relabel"
        return json.dumps({"decision": dec, "phase": ph, "confidence": 1.0, "remove_tools": [], "evidence": "oracle"})


class Rules(Backend):
    """Rule-based phase-instrument correction with the same trigger and candidates as the VLM."""
    name = "rules"
    TOOL_PHASE = [("Clipper", "ClippingCutting"), ("Scissors", "ClippingCutting"),
                  ("SpecimenBag", "GallbladderPackaging")]

    def __init__(self):
        self.A = transition_matrix()

    def _legal(self, a, b):
        return a is None or b is None or self.A[PHASE_TO_ID[a], PHASE_TO_ID[b]] > 0

    def generate(self, system, parts, packet, cands):
        cur = packet["pred_phase"]
        pa = (packet.get("prev_anchor") or {}).get("phase")
        na = (packet.get("next_anchor") or {}).get("phase")

        def out(ph, c, ev):
            return json.dumps({"decision": "keep" if ph == cur else "relabel", "phase": ph,
                               "confidence": c, "remove_tools": [], "evidence": ev})

        # 1) isolated island inside one stable phase -> merge
        if pa and na and pa == na and cur != pa:
            return out(pa, 0.9, f"isolated segment between two {pa} segments")
        # 2) strong instrument cue
        tp = packet.get("tool_probs") or {}
        for tool, ph in self.TOOL_PHASE:
            if tp.get(tool, 0) >= 0.5 and ph in cands and ph != cur and self._legal(pa, ph) and self._legal(ph, na):
                return out(ph, 0.7, f"{tool} predicted visible")
        # 3) workflow violation -> fall back to the previous stable phase
        if not (self._legal(pa, cur) and self._legal(cur, na)) and pa in cands and self._legal(pa, na):
            return out(pa, 0.6, "predicted phase violates workflow order")
        return out(cur, 1.0, "no rule fired")


# --------------------------------------------------------------------------- VLM backends

class HFBackend(Backend):
    name = "hf"
    uses_images = True

    def __init__(self, model_id: str, max_new_tokens: int = 256, max_pixels: int | None = None,
                 attn_impl: str | None = None):
        import torch
        import transformers
        from packaging.version import Version
        from transformers import AutoProcessor
        if "2.5-VL" in model_id or "2_5_VL" in model_id:
            from transformers import Qwen2_5_VLForConditionalGeneration as Model
        else:
            from transformers import AutoModelForImageTextToText as Model
        dkey = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16   # T4/V100 -> fp16
        else:
            dtype = torch.float32
        kw = {dkey: dtype, "device_map": "auto"}
        if attn_impl:
            kw["attn_implementation"] = attn_impl
        self.torch = torch
        self.model = Model.from_pretrained(model_id, **kw).eval()
        pk = {"max_pixels": max_pixels} if max_pixels else {}
        self.proc = AutoProcessor.from_pretrained(model_id, **pk)
        self.max_new_tokens = max_new_tokens

    def generate(self, system, parts, packet=None, cands=None):
        from PIL import Image
        content, images = [], []
        for kind, v in parts:
            if kind == "image":
                content.append({"type": "image"})
                images.append(Image.open(v).convert("RGB"))
            else:
                content.append({"type": "text", "text": v})
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=images or None, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class OpenAIBackend(Backend):
    """OpenAI-compatible endpoint, e.g.  vllm serve Qwen/Qwen2.5-VL-7B-Instruct  ->  http://localhost:8000/v1"""
    name = "openai"
    uses_images = True

    def __init__(self, base_url: str, model: str, max_new_tokens: int = 256, timeout: int = 300):
        import requests
        self.requests = requests
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.max_new_tokens, self.timeout = max_new_tokens, timeout

    def generate(self, system, parts, packet=None, cands=None):
        content = []
        for kind, v in parts:
            if kind == "image":
                b64 = base64.b64encode(Path(v).read_bytes()).decode()
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            else:
                content.append({"type": "text", "text": v})
        payload = {"model": self.model, "temperature": 0, "max_tokens": self.max_new_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        for attempt in range(3):
            try:
                r = self.requests.post(self.url, json=payload, timeout=self.timeout,
                                       headers={"Authorization": f"Bearer {self.key}"})
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))


def make_backend(a) -> Backend:
    if a.backend == "mock":
        return MockKeep()
    if a.backend == "oracle":
        return Oracle(a.labels)
    if a.backend == "rules":
        return Rules()
    if a.backend == "hf":
        return HFBackend(a.model, a.max_new_tokens, a.max_pixels, a.attn_impl)
    if a.backend == "openai":
        return OpenAIBackend(a.base_url, a.model, a.max_new_tokens)
    raise ValueError(a.backend)
