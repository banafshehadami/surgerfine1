"""Step 2: send every packet to a backend and cache the raw answers (resumable).

    # real VLM on a GPU node
    python scripts/query_vlm.py --packets runs/packets/tcn_val.jsonl --out runs/tcn_val_full \
        --backend hf --model Qwen/Qwen2.5-VL-7B-Instruct --inputs full --tool-actions

    # text-only LLM baseline (same model, no frames)
    python scripts/query_vlm.py ... --out runs/tcn_val_textonly --inputs preds,conf,timeline,rules,tools

    # sanity / bounds without a GPU
    python scripts/query_vlm.py ... --backend mock    # must reproduce the base model
    python scripts/query_vlm.py ... --backend oracle  # upper bound (reads labels)
    python scripts/query_vlm.py ... --backend rules   # rule-based baseline

Writes <out>/responses.jsonl (one line per packet) and <out>/args.json.
Re-running the same command skips packets that already have an answer.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA  # noqa: E402
from refine.apply import load_packets  # noqa: E402
from refine.backends import make_backend  # noqa: E402
from refine.prompts import PROMPT_VERSION, PROMPT_VERSIONS, build_prompt, candidates, parse_inputs, prompt_hash  # noqa: E402

KEY_ARGS = ("packets", "backend", "model", "inputs", "tool_actions", "max_pixels", "prompt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="run directory")
    ap.add_argument("--backend", default="hf", choices=["hf", "openai", "mock", "oracle", "rules"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--base-url", default="http://localhost:8000/v1", help="for --backend openai")
    ap.add_argument("--inputs", default="full", help="comma list of image,preds,conf,timeline,rules,tools or 'full'")
    ap.add_argument("--tool-actions", action="store_true", help="let the VLM remove predicted tools")
    ap.add_argument("--prompt", default=PROMPT_VERSION, choices=PROMPT_VERSIONS, help="prompt version (see refine/prompts.py)")
    ap.add_argument("--frames", type=Path, default=DATA / "frames")
    ap.add_argument("--labels", type=Path, default=DATA / "labels", help="only for --backend oracle")
    ap.add_argument("--allow-missing", action="store_true", help="skip missing frame files instead of failing")
    ap.add_argument("--limit", type=int, default=None, help="only the first N packets (prompt debugging)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-pixels", type=int, default=None, help="Qwen processor max_pixels per image")
    ap.add_argument("--attn-impl", default=None, help="e.g. flash_attention_2 or sdpa")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    try:
        import torch
        torch.manual_seed(a.seed)
    except ImportError:
        pass

    inputs = parse_inputs(a.inputs)
    packets, meta = load_packets(a.packets)
    if a.limit:
        packets = packets[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    args_d = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    args_d["inputs"] = ",".join(inputs)
    args_f = a.out / "args.json"
    if args_f.exists():
        old = json.loads(args_f.read_text())
        diff = {k: (old.get(k), args_d.get(k)) for k in KEY_ARGS if old.get(k) != args_d.get(k)}
        if old.get("prompt") is None and "prompt" in diff and diff["prompt"][1] == "v1":
            diff.pop("prompt")          # runs made before --prompt existed used v1
        if diff:
            sys.exit(f"{a.out} was created with different settings {diff}; use a new --out directory")
    args_f.write_text(json.dumps(args_d, indent=2))

    resp_f = a.out / "responses.jsonl"
    done = set()
    if resp_f.exists():
        with open(resp_f) as f:
            done = {json.loads(l)["qid"] for l in f if l.strip()}
    todo = [p for p in packets if p["qid"] not in done]
    print(f"{len(packets)} packets, {len(done)} already answered, {len(todo)} to query; inputs={','.join(inputs)}")
    if not todo:
        return

    backend = make_backend(a)
    use_frames = backend.uses_images and "image" in inputs
    if use_frames and not a.frames.exists():
        sys.exit(f"frames dir {a.frames} not found (needed for image inputs)")
    t_all = time.time()
    with open(resp_f, "a") as f:
        for i, pk in enumerate(todo):
            system, parts = build_prompt(pk, inputs, a.frames if use_frames else None, a.tool_actions,
                                         allow_missing=a.allow_missing, version=a.prompt)
            if not backend.uses_images:          # mock / oracle / rules never look at pixels
                parts = [(k, v) for k, v in parts if k == "text"]
            t0 = time.time()
            try:
                raw = backend.generate(system, parts, pk, candidates(pk, inputs, a.prompt))
                err = None
            except Exception as e:  # keep going; the validator treats this as invalid_json
                raw, err = None, f"{type(e).__name__}: {e}"
            rec = {"qid": pk["qid"], "video": pk["video"], "raw": raw, "error": err,
                   "latency_s": round(time.time() - t0, 3), "n_images": sum(k == "image" for k, _ in parts),
                   "prompt_hash": prompt_hash(system, parts)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 20 == 0 or i == len(todo) - 1:
                el = time.time() - t_all
                eta = el / (i + 1) * (len(todo) - i - 1)
                print(f"  {i + 1}/{len(todo)}  {el / (i + 1):.2f} s/query  ETA {eta / 60:.1f} min", flush=True)
            if err and i < 3:
                print(f"  [error] {pk['qid']}: {err}")
    print(f"wrote {resp_f}")


if __name__ == "__main__":
    main()
