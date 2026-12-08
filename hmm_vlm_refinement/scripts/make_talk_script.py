"""report/talk_script.md from the speaker notes in report/slides.md (notes start with "[Presenter · m:ss]").

    python scripts/make_talk_script.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / "report/slides.md").read_text()
slides = s.split("\n---\n")[1:]
out = ["# Talk script (about 11 min) — generated from the speaker notes in report/slides.md", "",
       "Regenerate after editing the slides (`python scripts/make_talk_script.py`); the notes in slides.md are the source.", "",
       "| Presenter | Slides | Time |", "|---|---|---|"]
rows, tot = [], {}
for i, sl in enumerate(slides, 1):
    title = re.search(r"^#+ (.*)$", sl, re.M).group(1)
    for n in re.findall(r"<!--\n(.*?)-->", sl, re.S):
        m = re.match(r"\[(\w+) · (\d+):(\d+)\]\n(.*)", n, re.S)
        if m:
            who, mm, ss, txt = m.groups()
            tot.setdefault(who, [[], 0])
            tot[who][0].append(i)
            tot[who][1] += int(mm) * 60 + int(ss)
            rows.append(f"## Slide {i} — {title}\n**{who}**, {mm}:{ss}\n\n" + txt.strip() + "\n")
T = 0
for w, (sl, sec) in tot.items():
    out.append(f"| {w} | {sl[0]}–{sl[-1]} | {sec // 60}:{sec % 60:02d} |")
    T += sec
out.append(f"| **Total** | 1–{len(slides)} | **{T // 60}:{T % 60:02d}** |")
(ROOT / "report/talk_script.md").write_text("\n".join(out + [""] + rows))
print("\n".join(out[4:]))
