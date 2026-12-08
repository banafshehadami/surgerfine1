"""Run training-free VLM refinement on a base model's predictions.

Full method (Qwen2.5-VL-7B loaded in-process):
    python scripts/refine.py --pred runs/base/pred_tcn --data data --out runs/vlm_full --backend hf

Faster: start a vLLM server once, then point several runs at it:
    vllm serve Qwen/Qwen2.5-VL-7B-Instruct --max-model-len 8192 --limit-mm-per-prompt image=4
    python scripts/refine.py ... --backend openai --base-url http://localhost:8000/v1

Ablations (each is just a flag):
    --no-image      text-only LLM baseline (same model, no frames)
    --no-timeline   --no-rules   --no-conf   --no-tools   --causal
    --threshold 0.8 (selective application)   --refine-tools (also verify borderline instruments)

Outputs: <out>/videoXX.npz (refined predictions), <out>/queries.jsonl (every decision,
with evidence text, for the explanation audit), and a shared response cache
(--cache, default runs/vlm_cache.jsonl) so re-running a configuration costs nothing.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surgrefine.backends import make_backend  # noqa: E402
from surgrefine.cholec80 import SPLITS, read_labels  # noqa: E402
from surgrefine.predictions import list_videos, load_pred, save_pred  # noqa: E402
from surgrefine.refiner import Cache, RefineConfig, refine_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--videos", nargs="*", default=None, help="default: test split present in --pred")
    ap.add_argument("--backend", choices=["hf", "openai", "oracle"], default="hf")
    ap.add_argument("--model", default=None)
    ap.add_argument("--quant", choices=["none", "4bit", "8bit"], default="none",
                    help="hf backend: bitsandbytes quantization (e.g. Qwen2.5-VL-7B in 4-bit fits 16 GB)")
    ap.add_argument("--ref-frames", type=int, default=0,
                    help="K labelled reference frames per candidate phase from TRAINING videos (1-40)")
    ap.add_argument("--votes", type=int, default=1,
                    help="ask N times with different frame samples; change only if all N agree")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--oracle-error", type=float, default=0.2)
    ap.add_argument("--cache", type=Path, default=Path("runs/vlm_cache.jsonl"))
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--context", type=int, default=600)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-queries", type=int, default=60)
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--no-timeline", action="store_true")
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--no-conf", action="store_true")
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--refine-tools", action="store_true")
    ap.add_argument("--prompt", choices=["v1", "v2", "v3"], default="v1",
                    help="v1 original prompt; v2 conservative + describe-then-decide; v3 v2 + rule-consistent top-2 only")
    ap.add_argument("--free-answer", action="store_true", help="ablation: allow any phase, not only candidates")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from another method's labels, e.g. runs/baselines_tcn/hmm (probs still from --pred)")
    a = ap.parse_args()

    cfg = RefineConfig(min_len=a.min_len, tau=a.tau, frames_per_query=a.frames, context_sec=a.context,
                       causal=a.causal, threshold=a.threshold, max_queries=a.max_queries,
                       use_image=not a.no_image, use_timeline=not a.no_timeline, use_rules=not a.no_rules,
                       use_conf=not a.no_conf, use_tools=not a.no_tools, refine_tools=a.refine_tools,
                       restrict=not a.free_answer, prompt=a.prompt, ref_frames=a.ref_frames, votes=a.votes,
                       seed=a.seed)
    available = list_videos(a.pred)
    videos = a.videos or [v for v in SPLITS["test"] if v in available] or available

    gt = None
    if a.backend == "oracle":
        gt = {v: read_labels(a.data / "labels" / f"{v}.csv")[0] for v in videos}
    backend = make_backend(a.backend, model=a.model, base_url=a.base_url, gt_by_video=gt,
                           oracle_error=a.oracle_error, quant=a.quant)
    cache = Cache(a.cache)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({**vars(cfg), "backend": backend.name,
                                                   "pred": str(a.pred), "init": str(a.init)}, indent=1, default=str))
    qlog = open(a.out / "queries.jsonl", "w")
    n_q = n_applied = n_err = 0
    n_new = [0]
    _put = cache.put

    def put(*args, **kw):  # count real VLM calls (cache misses) for s/query
        n_new[0] += 1
        return _put(*args, **kw)
    cache.put = put
    t0 = time.time()
    for v in videos:
        d = load_pred(a.pred, v)
        init = load_pred(a.init, v)["phase_pred"] if a.init else None
        labels, tools, recs = refine_video(v, d["phase_probs"], d.get("tool_probs"), backend, cfg,
                                           a.data / "frames", cache, log=lambda r: qlog.write(json.dumps(r) + "\n"),
                                           init_labels=init)
        qlog.flush()
        save_pred(a.out, v, phase_pred=labels, tool_pred=tools if tools is not None else d.get("tool_pred"))
        n_q += len(recs)
        n_applied += sum(r["applied"] for r in recs)
        n_err += sum(r["error"] is not None for r in recs)
        print(f"{v}: {len(recs)} queries, {sum(r['applied'] for r in recs)} changes "
              f"({time.time() - t0:.0f}s elapsed)", flush=True)
    secs = time.time() - t0
    summary = {"videos": len(videos), "queries": n_q, "applied": n_applied, "invalid": n_err,
               "seconds": round(secs, 1), "vlm_calls": n_new[0],
               "s_per_call": round(secs / n_new[0], 2) if n_new[0] else None}
    if a.backend == "hf":
        import torch
        if torch.cuda.is_available():
            summary["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
