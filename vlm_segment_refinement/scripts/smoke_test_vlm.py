"""Check that the VLM loads and answers before running anything big.

    python scripts/smoke_test_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --image data/frames/video41/000600.jpg
    python scripts/smoke_test_vlm.py --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct --image ...
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine.backends import HFBackend, OpenAIBackend  # noqa: E402
from refine.validator import extract_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hf", choices=["hf", "openai"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--image", type=Path, default=None, help="any frame; a synthetic image is used if omitted")
    a = ap.parse_args()

    img = a.image
    if img is None:
        from PIL import Image, ImageDraw
        img = Path("smoke_test.jpg")
        im = Image.new("RGB", (250, 250), (150, 40, 40))
        ImageDraw.Draw(im).rectangle([90, 60, 160, 200], fill=(200, 200, 210))
        im.save(img)

    t0 = time.time()
    be = HFBackend(a.model) if a.backend == "hf" else OpenAIBackend(a.base_url, a.model)
    print(f"model ready in {time.time() - t0:.1f} s")
    system = "You are a helpful assistant. Answer with one JSON object only."
    parts = [("text", "Describe this image."), ("image", img),
             ("text", 'Reply as {"description": "<10 words>", "confidence": <0-1>}')]
    t0 = time.time()
    raw = be.generate(system, parts)
    print(f"answer in {time.time() - t0:.1f} s:\n{raw}")
    print("parsed JSON:", extract_json(raw))
    try:
        import torch
        if torch.cuda.is_available():
            print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
