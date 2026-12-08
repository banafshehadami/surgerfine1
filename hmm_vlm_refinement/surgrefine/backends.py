"""VLM backends. Every backend implements generate(prompt, images, meta) -> str.

- hf      : Qwen2.5-VL (or any HF image-text-to-text chat model) loaded with transformers.
- openai  : any OpenAI-compatible endpoint, e.g. `vllm serve Qwen/Qwen2.5-VL-7B-Instruct`
            (much faster: batched), or GPT-4o if you have a key.
- oracle  : test double that answers from ground truth with a configurable error rate.
            Only for checking the pipeline; never report it as a result.
"""
from __future__ import annotations

import base64
import io
import json
import os
import random

SYSTEM = ("You are an expert laparoscopic surgeon reviewing the output of automatic surgical "
          "video analysis models. You answer only with a single JSON object.")


class HFBackend:
    """quant: "none" (bf16), "4bit" (bitsandbytes NF4, bf16 compute) or "8bit" (bitsandbytes LLM.int8).
    Pre-quantized checkpoints (e.g. an -AWQ repo) carry their own quantization config: use quant="none".
    The cache key (self.name) gets a "+bnb4"/"+bnb8" suffix so quantized answers never mix with bf16 ones."""

    def __init__(self, model="Qwen/Qwen2.5-VL-7B-Instruct", max_new_tokens=200, dtype="bfloat16", quant="none"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28)
        kw = {"dtype": getattr(torch, dtype), "device_map": "auto"}
        if quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=getattr(torch, dtype), bnb_4bit_use_double_quant=True)
                if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
        elif quant != "none":
            raise ValueError(quant)
        self.model = AutoModelForImageTextToText.from_pretrained(model, **kw)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.name = model + {"none": "", "4bit": "+bnb4", "8bit": "+bnb8"}[quant]

    def generate(self, prompt, images, meta=None):
        labels = (meta or {}).get("image_labels") or [None] * len(images)
        content = []
        for lab in labels:  # optional text label right before each image (e.g. "Reference: ClippingCutting")
            if lab:
                content.append({"type": "text", "text": lab})
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})
        msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        out = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(out, skip_special_tokens=True)[0]


class OpenAIBackend:
    def __init__(self, model="Qwen/Qwen2.5-VL-7B-Instruct", base_url="http://localhost:8000/v1",
                 max_new_tokens=200):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.model, self.max_new_tokens, self.name = model, max_new_tokens, model

    @staticmethod
    def _b64(img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def generate(self, prompt, images, meta=None):
        labels = (meta or {}).get("image_labels") or [None] * len(images)
        content = []
        for lab, im in zip(labels, images):
            if lab:
                content.append({"type": "text", "text": lab})
            content.append({"type": "image_url", "image_url": {"url": self._b64(im)}})
        content.append({"type": "text", "text": prompt})
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=self.max_new_tokens,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}])
        return r.choices[0].message.content


class OracleBackend:
    """Answers with the ground-truth majority phase of the queried segment, wrong with prob `error`."""

    def __init__(self, gt_by_video: dict, error=0.2, seed=0):
        self.gt, self.error, self.rng, self.name = gt_by_video, error, random.Random(seed), f"oracle-{error}"

    def generate(self, prompt, images, meta=None):
        from collections import Counter
        from .cholec80 import PHASES
        g = self.gt[meta["video"]][meta["start"]:meta["end"]]
        phase = PHASES[Counter(g.tolist()).most_common(1)[0][0]]
        if self.rng.random() < self.error:
            phase = self.rng.choice(PHASES)
        return "Sure.\n" + json.dumps({"phase": phase, "confidence": 0.9, "evidence": "oracle"})


def make_backend(kind: str, **kw):
    if kind == "hf":
        return HFBackend(model=kw.get("model") or "Qwen/Qwen2.5-VL-7B-Instruct", quant=kw.get("quant") or "none")
    if kind == "openai":
        return OpenAIBackend(model=kw.get("model") or "Qwen/Qwen2.5-VL-7B-Instruct",
                             base_url=kw.get("base_url") or "http://localhost:8000/v1")
    if kind == "oracle":
        return OracleBackend(kw["gt_by_video"], error=kw.get("oracle_error", 0.2))
    raise ValueError(kind)
