#!/bin/bash
# Build report/final_submission.zip: PDFs, results/, code (no data/, model weights, checkpoints, predictions, cache),
# no runs/ or logs/ (decisions are summarised in results/; the audit sheets are in audit_pack.zip). Absolute paths are made relative in the zip copy only.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
TMP=$(mktemp -d); D=$TMP/final_submission; mkdir -p $D/code/report
cp report/report.pdf report/report_short.pdf report/report_appendix.pdf report/slides.pdf report/slides.pptx \
  report/talk_script.md report/audit_pack.zip $D/
rsync -a --exclude __pycache__ --exclude '*.pyc' --exclude '*.bak_*' surgrefine scripts jobs tests run_all.sh requirements.txt \
  README.md GPU_GUIDE.md $D/code/
rsync -a report/report.md report/report_short.md report/report_appendix.md report/slides.md report/talk_script.md report/AUDIT_CHECK.md \
  report/figure_pipeline.md report/pdf_header_pdflatex.tex report/pdf_header_short.tex report/table_fit.lua report/figs $D/code/report/
rsync -a --exclude '.*' results $D/
cat > $D/README.txt <<'TXT'
CAP 5516 final project: Training-Free Vision-Language Refinement of Surgical Phase Predictions
Team: Qingyang Liu, Shajedul Hasan Arman, Banafsheh Adami

report.pdf        full report
report_short.pdf  short version: main text <= 8 pages + references
report_appendix.pdf  appendices A-D to report_short.pdf
slides.pdf/.pptx  presentation (~11 min, 15 slides); talk_script.md = speaker notes per presenter
audit_pack.zip    both explanation audits (3B: 39 rows, 7B: 20 rows) with their frames; AUDIT_CHECK.md inside
results/          all result tables (markdown + csv); preregistration.md = choice of the improved variant, written
                  before its test run; val_improve.md = validation results of the improvements;
                  paired_bootstrap.md = per-video significance tests
code/             source: surgrefine/ (library), scripts/, jobs/, tests/, run_all.sh, report sources (report.md, slides.md, figs/)

Not included: Cholec80 data (licensed separately), model weights (.hf_cache/), runs/ (checkpoints, predictions,
VLM decisions and cache) and logs/.
Reproduce: see code/README.md, code/GPU_GUIDE.md, code/run_all.sh, code/jobs/04_val_improve.sh, code/jobs/05_test_improve.sh;
rebuild PDFs with code/scripts/build_pdfs.sh.
TXT
grep -rlI "$HOME" $D | while read f; do sed -i "s#$ROOT/##g; s#$HOME/datasets#/path/to/cholec80#g; s#$HOME#~#g" "$f"; done
rm -f report/final_submission.zip
(cd $TMP && zip -qr "$ROOT/report/final_submission.zip" final_submission)
rm -rf $TMP
echo "report/final_submission.zip: $(du -h report/final_submission.zip | cut -f1), $(unzip -l report/final_submission.zip | tail -1 | awk '{print $2}') files"
