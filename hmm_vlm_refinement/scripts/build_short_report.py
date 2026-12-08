"""Build report/report_short.md (main text <= 8 pages + references, the rest in appendices) from report/report.md.

    python scripts/build_short_report.py && cd report && pandoc report_short.md -o report_short.pdf ... (see scripts/build_pdfs.sh)

The short version is generated, never edited by hand: fix text in report.md and re-run this script.
Blocks are moved by their first words, so the script fails loudly if report.md changes in a way it cannot follow.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / "report" / "report.md").read_text()
ORIG = s
appendix = {}


def cut(start, end, app=None, repl=""):
    """Remove text from `start` (inclusive) to `end` (exclusive); optionally file it under appendix `app`."""
    global s
    i = s.index(start)
    j = s.index(end, i + len(start))
    block = s[i:j]
    s = s[:i] + repl + s[j:]
    if app:
        pos = ORIG.find(start)
        assert pos >= 0, start
        appendix.setdefault(app, []).append((pos, block.strip()))


def sub(a, b):
    global s
    assert a in s, a[:70]
    s = s.replace(a, b, 1)


A = "A: Method and setup details"
B = "B: Validation tuning"
C = "C: Additional results"
D = "D: Further discussion"

# --- Method: training details and optional tool refinement -> A
cut("*Frame-level model (ResNet).*", "Using two base models of different quality", A,
    "*Frame-level model (ResNet)*: an ImageNet-pretrained ResNet-50 with a 7-way phase head and a 7-tool\n"
    "presence head. *Temporal model (TCN)*: a causal two-stage MS-TCN trained on the frozen ResNet features;\n"
    "its tool probabilities are copied from the ResNet tool head. Training details are in Appendix A.\n\n")
cut("*Joint tool refinement (optional).*", "### 3.5 HMM initialisation", A)

# --- Setup details -> A, validation -> B
cut("The tables in `results/main_tcn.md` and `results/main_resnet.md` use the raw base model", "**Baselines (no VLM).**", A,
    "Tables against the HMM use it as the reference, so the change statistics measure exactly what the VLM\n"
    "changes on top of the HMM (details in Appendix A).\n\n")
cut("**Baselines (no VLM).**", "**Explanation audit.**", A,
    "**Baselines and ablations.** Without a VLM we compare median and mode filters (31 s), a causal confidence\n"
    "hold, causal workflow rules, and the HMM (Viterbi offline, forward filtering causal). TextOnly+HMM uses\n"
    "the same Qwen model and prompt without frames, on top of the HMM. Each ablation differs from VLM+HMM in\n"
    "one factor: no image, no timeline, no rules, no confidences, no tools, free answer (no candidate set),\n"
    "threshold 0.5, or joint tool refinement. Full lists and the causal/raw-TCN variants are in Appendix A.\n\n")
cut("**Method selection on validation.**", "**Changes from the proposal.** Three planned", B,
    "**Method selection.** Prompt, threshold and min_len were chosen on the 8 validation videos only. The\n"
    "selected setting (prompt v1, threshold 0.8, min_len 60) gains only +32 frames over the HMM on\n"
    "validation (5 helpful vs. 3 harmful changes); the sweep and prompt variants are in Appendix B.\n\n")

# --- Results -> C
cut("Table 2. Base models on test", "The temporal model matters most", C)
cut("Table 5. All methods against the raw TCN", "Figure 2 shows the timelines", C)
cut("![Test accuracy and Edit score of the main methods.]", "**VLM+HMM does not beat the HMM on test.**", C)
sub("case). Figure 3 compares accuracy and Edit of the main methods.",
    "case). Figure 3 (Appendix C) compares accuracy and Edit of the main methods.")
cut("**On the raw TCN and in the causal setting.**", "### 5.3 Ablations", C,
    "**Other starting points.** On the raw TCN, in the causal setting and on the weaker ResNet the VLM does\n"
    "not help either, except for a tiny gain on the ResNet (80.5% → 80.8%, +182 frames) that a free median\n"
    "filter dwarfs (86.8%). Details are in Appendix C.\n\n")
cut("### 5.4 Weaker base model", "### 5.5 Decision analysis", C)  # must run before the ablation-bullet cut
s = s.replace("### 5.5 Decision analysis and explanation audit", "### 5.4 Decision analysis and explanation audit")
cut("Table 8. What the evidence sentences cite", "With the frames, about a third", C)
cut("- **The start-of-video errors are boundary cases.**", "Qualitative examples (frames in", C)
cut("Qualitative examples (frames in", "![The three frames the VLM saw", C)

# --- further trimming to fit 8 pages
cut("**Temporal action segmentation.**", "**VLMs and language models for surgery.**", A)
cut("A deterministic validator (`parse_and_validate`)", "### 3.5 HMM initialisation", A,
    "A deterministic validator rejects responses without valid JSON, with an unknown or non-candidate phase,\n"
    "or with a confidence outside [0, 1] (details in Appendix A). A valid decision is **applied** only if its\n"
    "confidence is at least 0.8 (chosen on validation) and its phase differs from the current label; the\n"
    "whole segment is then relabelled. Everything else keeps the original prediction.\n\n")
cut("The reasoning is that the HMM already removes most flicker cheaply", "## 4 Experimental Setup", A,
    "The HMM removes most flicker cheaply, so the VLM budget goes to the remaining hard segments.\n\n")
cut("- **Rules, candidate restriction, tools.**", "### 5.4 Decision analysis", C,
    "- **Rules, candidate restriction, tools, threshold.** Differences of one to three segments each; a lower\n"
    "  threshold (0.5) costs 233 more frames. Details in Appendix C.\n\n")
cut("**Annotation boundaries.**", "**Baseline strength.**", D)

cut("In a check with the real pipeline", "**Metrics.**", A,
    "It returned no invalid answer in any run on the TCN; checks and run times are in Appendix A.\n\n")
cut("The temporal model matters most:", "### 5.2 VLM refinement", C,
    "The temporal model matters most (Tables C1 and C2): the TCN is 10.7 points more accurate than the\n"
    "ResNet (91.2% vs. 80.5%). Smoothing raises Edit a lot (30.6 → 72.2 median / 73.8 mode / 68.1 HMM). The\n"
    "mode filter is the strongest classical baseline (91.7% accuracy); the HMM, our starting point (chosen\n"
    "before the test runs), *lowers* accuracy to 90.8% (net −409 frames).\n\n")
cut("**What the evidence cites.**", "**Manual audit.**", C,
    "**What the evidence cites.** A keyword heuristic (`scripts/evidence_source.py`, Table C5) tags 69% of\n"
    "the VLM+HMM evidence sentences as citing the text packet (detector scores, probabilities) and 29% as\n"
    "visual. The text-only model, which sees no frames, still writes 13% \"visual\" sentences, and several\n"
    "visual sentences repeat the prompt's phase descriptions almost word for word. Without the tool scores\n"
    "(NoTools) 69% of the sentences become visual, but the decisions do not improve (10 helpful, 15\n"
    "harmful). Together with the 136/147 agreement with the text-only model, this indicates that **the 3B\n"
    "VLM acts mostly as a reader of the text packet**, not as a second visual opinion.\n\n")
cut("- **Right for the wrong reason.**", "![The three frames the VLM saw", C)
cut("The design keeps the VLM on a short leash.", "Contributions:", A)
cut("**Explanation audit.** We sample up to 10", "**Method selection.**", A,
    "**Explanation audit.** For 39 decisions of VLM+HMM (all 9 helpful changes and 10 from each other\n"
    "category) we check whether the evidence sentence matches the 3 frames the VLM saw (*y* / *partial* /\n"
    "*n*). The first pass was automated and is checked by a team member.\n\n")
cut("- **Images (NoImage).**", "- **Rules, candidate restriction, tools, threshold.**", C)
cut("All tables are generated by `run_all.sh`", "### 5.1 Base models", A,
    "Accuracy, Jaccard and F1 are mean ± std over the 32 test videos; Edit, F1@k and #seg are means. An\n"
    "applied change is *helpful* if the segment's majority ground-truth label is the new label, *harmful* if\n"
    "it is the old label, and *wrong→wrong* otherwise.\n\n")
cut("**Main finding.**", "**Why validation did not transfer.**", D)
# --- Sec. 5.6 (improvements): validation table and explanation detail -> appendices
cut("Table 10. Validation (videos 41", "**Pre-registration.**", B,
    "On validation (Table B2 in Appendix B), the larger model alone does not help with plain frames (its\n"
    "images hurt), and voting changes little; reference frames help both models and make the image gap\n"
    "strongly positive (7B-4bit + 1 ref frame: +300 frames vs. +32 for the old configuration).\n\n")
cut("**Explanations.** The evidence sentences change character", "## 6 Discussion and Limitations", C,
    "**Explanations.** The evidence sentences now cite the references instead of the detector scores, but a\n"
    "20-row audit finds them no more faithful to the frames (35% fully / 70% partly vs. 41% / 69%; Appendix C).\n\n"
    "**Whole-timeline text-only LLMs.** In a separate experiment by S. H. Arman, 19 text-only LLMs refining\n"
    "SurgicalMamba timelines add nothing over Viterbi (95.04% vs. best 95.07%; Table 13 in Appendix C), which agrees\n"
    "with our text-only controls.\n\n")
# --- more room for Sec. 5.6 in the short version
cut("**One systematic failure accounts for most of the harm.**", "**Other starting points.**", C,
    "**One systematic failure accounts for most of the harm.** 9 of the 14 harmful changes relabel the short first\n"
    "(Preparation) segment of a video as CalotTriangleDissection with confidence 0.98–0.99 (280 of the 738 broken\n"
    "frames; details in Appendix C).\n\n")
cut("- **Named tools are usually there; the claimed action or anatomy often is not.**", "![The three frames the VLM saw", C)
cut("![The three frames the VLM saw", "### 5.6 Improvements", C)
cut("- **A. Larger model:**", "On validation (Table B2", A,
    "(A) Qwen2.5-VL-7B-Instruct in 4 bits (bitsandbytes NF4; 6.5 GB, 2–3 s per query); (B) `--ref-frames K`: for each\n"
    "candidate phase, K labelled example frames (\"Reference: ClippingCutting\") from *training* videos, which the prompt\n"
    "asks the model to compare with the segment frames; (C) `--votes 3`: three frame samples, change only if all agree.\n"
    "Details are in Appendix A.\n\n")
cut("**The pre-registered primary improves on both the HMM and the old main result.**", "Table 12. Paired bootstrap", C,
    "**The pre-registered primary improves on both the HMM and the old main result, in segment metrics.** It is the\n"
    "first configuration with a positive pooled net gain on test (+920 frames; 43 helpful vs. 17 harmful changes). In a\n"
    "paired bootstrap over the 32 videos (Table 12), Edit (+11.4 points per video, 95% CI +5.7 to +16.8) and F1@25 (+8.6,\n"
    "CI +5.2 to +12.0) improve significantly over the HMM (p < 0.001), but accuracy does **not** (+0.17, CI −1.13 to +1.48,\n"
    "p = 0.80) and neither does the net gain per video (p = 0.19). The Edit and F1@25 gains stay significant with a\n"
    "Bonferroni correction for these 4 tests (p < 0.0125). Against the old main result all four improve significantly\n"
    "(accuracy +1.03, CI +0.15 to +2.00, p = 0.02). **The free mode filter is still the most accurate method** (91.7%;\n"
    "pooled net gain over the HMM +867 frames, almost the primary's +920): per video the primary is 0.76 points less\n"
    "accurate (p = 0.20), and its higher Edit (+5.7, p = 0.054) and F1@25 (+4.5, p = 0.018) are not significant after\n"
    "correction. The primary makes the start-of-video error once (the 3B runs: 9 times). Details in Appendix C.\n\n")
cut("**How much is model size and how much is images?**", "**Explanations.** The evidence sentences now cite", C,
    "**Model size or images?** Without images the 7B is worse than the 3B on test (−313 vs. −193 frames), so size alone\n"
    "does not help. The image effect (with images minus the same model's text-only run) is −164 frames for the old 3B\n"
    "configuration, +474 for 3B + 2 references and +1,233 for 7B + 1 reference: the gain comes from the images together\n"
    "with the labelled references, and the 7B model uses them better (per video, the 7B image effect is significant for\n"
    "Edit, p = 0.005, and F1@25, p < 0.001, but not for accuracy, p = 0.14). The old 3B configuration's image effect is\n"
    "not significant for any metric (Table 5).\n\n")
cut("**Why validation did not transfer.**", "**Baseline strength.**", D)
cut("- **Timeline (NoTimeline).**", "- **Rules, candidate restriction, tools, threshold.**", C)
cut("**Explanation audit.** For 39 decisions of VLM+HMM", "**Method selection.**")  # full text already in A
cut("**What the evidence cites.** A keyword heuristic", "**Manual audit.**", None,
    "**What the evidence cites.** By a keyword heuristic (Table C5), 69% of the evidence sentences cite the text packet\n"
    "(detector scores, probabilities). With the 136/147 agreement with the text-only model, this indicates that **the\n"
    "3B VLM acts mostly as a reader of the text packet**, not as a second visual opinion.\n\n")
sub("The first-pass judgments come from an AI assistant and are marked as such (Sec. 4).",
    "The first-pass judgments come from an AI assistant and are marked as such (Appendix A).")
sub("but the samples are small (9 and 10). What we saw:",
    "but the samples are small (9 and 10). What we saw in the frames is summarised in Appendix C.")
# --- Discussion -> D
cut("**Baseline strength.**", "## 7 Conclusion", D)

# --- references to moved material
sub("(Sec. 5.7): refined SurgicalMamba", "(Appendix C): refined SurgicalMamba")
s = s.replace("Sec. 5.5", "Sec. 5.4")

# --- renumber tables/figures (main: 4->1, 6->2, 9->3; moved ones get appendix numbers)
tmap = {"1": "B1", "2": "C1", "3": "C2", "4": "1", "5": "C3", "6": "2", "7": "C4", "8": "C5", "9": "3",
        "10": "B2", "11": "4", "12": "5", "13": "C6"}
fmap = {"1": "1", "2": "2", "3": "3", "4": "4"}  # LaTeX numbers by position: bars (App. C) before examples (App. C)


def renum(t):
    t = t.replace("Tables 3 and 4", "Tables C2 and 1").replace("Tables 4 and 6", "Tables 1 and 2")
    t = re.sub(r"Table (\d+)\b", lambda m: "Table " + tmap[m[1]], t)
    t = re.sub(r"Figure (\d)\b", lambda m: "Figure " + fmap[m[1]], t)
    return t


s = renum(s)
for k in appendix:
    appendix[k] = [renum(b) for _, b in sorted(appendix[k])]  # keep the order of the full report

# --- discussion stub pointing to the appendix
sub("## 7 Conclusion", "Baseline strength (the mode filter beats the HMM and VLM+HMM), model size, domain gap, the causal variant, metric protocol, audit, cost, tuning and the changes from\n"
    "the proposal are discussed in Appendix D.\n\n## 7 Conclusion")
s = s.replace("Notes for editing this file (not shown in the PDF):",
              "GENERATED by scripts/build_short_report.py from report.md. Do not edit by hand.\n"
              "Notes for editing report.md:")

body, refs = s.split("## References", 1)
title = re.search(r"^# (.*)$", s, re.M).group(1)
app = [f"# Appendix to: {title}\n\nQingyang Liu, Shajedul Hasan Arman, Banafsheh Adami — CAP 5516, Fall 2026. Supplement to "
       "report_short.pdf; table, figure and reference numbers refer to that document.\n\n"
       "```{=latex}\n\\setcounter{figure}{" + str(sum(1 for ln in body.split("\n") if ln.startswith("!["))) + "}\n```\n"]
for k in (A, B, C, D):
    blocks = appendix[k]
    txt = "\n\n".join(blocks)
    txt = txt.replace("### Changes from the proposal", "**Changes from the proposal.**")
    txt = txt.replace("### 5.4 Weaker base model", "**Weaker base model (ResNet).**")
    app.append(f"## Appendix {k}\n\n{txt}\n")
out = body + "## References" + refs.rstrip() + "\n"
apx = "\n".join(app).replace("\n\n\n", "\n\n")
out = out.replace("\n\n\n", "\n\n")
out = out.replace("(figs/timeline_video76.png){width=100%}", "(figs/timeline_video76.png){width=62%}")
out = out.replace("(figs/examples.png){width=90%}", "(figs/examples.png){width=55%}")
out = out.replace("(figs/pipeline.png){width=100%}", "(figs/pipeline.png){width=80%}")
(ROOT / "report" / "report_short.md").write_text(out)
(ROOT / "report" / "report_appendix.md").write_text(apx)
print("wrote report/report_short.md and report/report_appendix.md")
