"""Print the exact prompt for one packet (and optionally save a frame contact sheet for slides).

    python scripts/show_prompt.py --packets runs/packets/tcn_val.jsonl --idx 0
    python scripts/show_prompt.py --packets runs/packets/tcn_val.jsonl --qid video41_s003 --sheet figs/video41_s003.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refine import DATA  # noqa: E402
from refine.apply import load_packets  # noqa: E402
from refine.prompts import build_prompt, parse_inputs  # noqa: E402


def contact_sheet(parts, out: Path, cell: int = 250):
    from PIL import Image, ImageDraw
    imgs = [(parts[i - 1][1] if i > 0 and parts[i - 1][0] == "text" else "", p)
            for i, (k, p) in enumerate(parts) if k == "image"]
    if not imgs:
        print("no images in prompt")
        return
    cols = min(4, len(imgs))
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 30)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (label, p) in enumerate(imgs):
        im = Image.open(p).convert("RGB").resize((cell, cell))
        x, y = (j % cols) * cell, (j // cols) * (cell + 30)
        sheet.paste(im, (x, y + 30))
        d.text((x + 4, y + 4), str(label)[:48], fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--qid", default=None)
    ap.add_argument("--inputs", default="full")
    ap.add_argument("--tool-actions", action="store_true")
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    ap.add_argument("--frames", type=Path, default=DATA / "frames")
    ap.add_argument("--sheet", type=Path, default=None, help="save the prompt's frames as one image")
    a = ap.parse_args()

    packets, _ = load_packets(a.packets)
    pk = next(p for p in packets if p["qid"] == a.qid) if a.qid else packets[a.idx]
    frames = a.frames if a.frames.exists() else None
    system, parts = build_prompt(pk, parse_inputs(a.inputs), frames, a.tool_actions, allow_missing=True, version=a.prompt)
    print("=" * 30, "SYSTEM", "=" * 30)
    print(system)
    print("=" * 30, "USER", "=" * 30)
    for k, v in parts:
        print(f"<image {v}>" if k == "image" else v)
    n_img = sum(k == "image" for k, _ in parts)
    n_chr = len(system) + sum(len(v) for k, v in parts if k == "text")
    print("=" * 66)
    print(f"{n_img} images, ~{n_chr // 4} text tokens")
    if a.sheet:
        if frames is None:
            print("frames dir not found; cannot draw sheet")
        else:
            contact_sheet(parts, a.sheet)


if __name__ == "__main__":
    main()
