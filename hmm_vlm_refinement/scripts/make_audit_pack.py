"""Build report/audit_pack.zip: both audit sheets (3B VLM+HMM, 39 rows; 7B-4bit + 1 ref frame, 20 rows) + their
frames + one HTML viewer per audit, so a teammate can check them without the lab machine (report/AUDIT_CHECK.md).

    python scripts/make_audit_pack.py
"""
import csv
import html
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDITS = [("3b", "3B VLM+HMM (old main)", ROOT / "runs" / "vlm_hmm" / "audit.csv"),
          ("7b", "7B-4bit + 1 reference frame (primary)", ROOT / "runs" / "vlm7b_ref1_hmm" / "audit.csv")]
OUT = ROOT / "report" / "audit_pack.zip"
COL = "evidence_matches_image (y/n)"


def build(tag, title, audit, tmp, files):
    rows = list(csv.DictReader(open(audit)))
    out_rows = []
    for i, r in enumerate(rows, 1):
        rel = []
        for p in r["images"].split():
            p = Path(p)
            arc = f"frames/{p.parent.name}/{p.name}"
            files[arc] = p
            rel.append(arc)
        out_rows.append({"row": i, "kind": r["kind"], "video": r["video"], "start": r["start"], "end": r["end"],
                         "orig": r["orig"], "new": r["new"], "gt": r["gt"], "conf": r["conf"],
                         "evidence": r["evidence"], "images": " ".join(rel), "prefill": r[COL],
                         "prefill_notes": r["notes"], COL: r[COL], "checked_by": "", "teammate_notes": ""})

    with open(tmp / "audit_pack" / f"audit_check_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    cards = []
    for r in out_rows:
        ims = r["images"].split()
        imgs = "".join(f'<figure><img src="{a}" loading="lazy"><figcaption>{Path(a).stem.lstrip("0") or "0"} s'
                       f"</figcaption></figure>" for a in ims[:3])
        if len(ims) > 3:  # 7B run: the images after the 3 segment frames are reference frames (do not judge them)
            imgs += '<p class="refs">Reference frames shown to the model (do NOT judge these):</p>' + "".join(
                f'<figure class="ref"><img src="{a}" loading="lazy"><figcaption>{Path(a).parent.name}</figcaption>'
                f"</figure>" for a in ims[3:])
        change = f'{r["orig"]} → {r["new"]}' if r["kind"] in ("helpful", "harmful") else f'kept {r["orig"]}'
        cards.append(
            f'<section class="card {r["kind"]}"><h2>Row {r["row"]} · {r["kind"]} · {r["video"]} '
            f'{r["start"]}–{r["end"]} s</h2>'
            f'<p class="meta">{html.escape(change)} · conf {r["conf"]} · ground truth <b>{r["gt"]}</b></p>'
            f'<div class="imgs">{imgs}</div>'
            f'<p class="ev">VLM evidence: “{html.escape(r["evidence"])}”</p>'
            f'<details class="pre"><summary>Show first-pass label (judge first)</summary><b>{r["prefill"]}</b>. '
            f'{html.escape(r["prefill_notes"])}</details>'
            f"</section>")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Audit check: {title}</title>
<style>
body{{font:15px/1.45 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1b1b1b}}
.card{{border:1px solid #ddd;border-left:6px solid #999;border-radius:6px;padding:10px 14px;margin:14px 0}}
.helpful{{border-left-color:#2e7d32}} .harmful{{border-left-color:#c62828}}
.declined_ok{{border-left-color:#1565c0}} .missed{{border-left-color:#ef6c00}}
h2{{font-size:16px;margin:4px 0}} .meta{{margin:2px 0;color:#444}}
.imgs{{display:flex;gap:10px;flex-wrap:wrap}} figure{{margin:0}} img{{width:300px;height:300px;object-fit:contain;background:#000}}
figcaption{{font-size:12px;color:#666;text-align:center}} .ref img{{width:150px;height:150px;opacity:.75}}
.refs{{width:100%;margin:4px 0 0;color:#666;font-size:13px}} .ev{{font-style:italic}} .pre{{color:#555;font-size:14px}}
</style>
<h1>Explanation audit: {len(out_rows)} decisions of {title}</h1>
<p>For each row: does the VLM's evidence sentence match what is visible in the 3 segment frames? Record
<b>y</b> / <b>partial</b> / <b>n</b> and your initials in <code>audit_check_{tag}.csv</code> (see AUDIT_CHECK.md).
Colours: green = helpful change, red = harmful change, blue = correct decline, orange = missed error.</p>
{''.join(cards)}
</html>"""
    (tmp / "audit_pack" / f"audit_viewer_{tag}.html").write_text(page)
    return len(out_rows)


def main():
    tmp = ROOT / "report" / ".audit_pack_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "audit_pack").mkdir(parents=True)
    files = {}
    n = {tag: build(tag, title, audit, tmp, files) for tag, title, audit in AUDITS}
    shutil.copy(ROOT / "report" / "AUDIT_CHECK.md", tmp / "audit_pack" / "AUDIT_CHECK.md")

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((tmp / "audit_pack").iterdir()):
            z.write(p, f"audit_pack/{p.name}")
        for arc, src in sorted(files.items()):
            z.write(src, f"audit_pack/{arc}")
    shutil.rmtree(tmp)
    print(f"wrote {OUT} (rows {n}, {len(files)} frames, {OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
