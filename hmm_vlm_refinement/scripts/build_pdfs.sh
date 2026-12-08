#!/bin/bash
# Rebuild report.pdf, report_short.pdf (main text + references), report_appendix.pdf and slides.pdf (run from repo root).
# pdfLaTeX with \pdfinterwordspaceon (pdf_header_pdflatex.tex) so the PDF text layer has real spaces;
# table_fit.lua picks a font size per table (check the .log for "Overfull \hbox ... in alignment" after edits).
set -e
cd "$(dirname "$0")/.."
python3 scripts/build_short_report.py
cd report
OPTS=(--pdf-engine=pdflatex --lua-filter table_fit.lua --columns=250 -H pdf_header_pdflatex.tex
  -V geometry:margin=0.9in -V fontsize=10pt -V colorlinks)
pandoc report.md -o report.pdf "${OPTS[@]}"
pandoc report_short.md -o report_short.pdf "${OPTS[@]}" -H pdf_header_short.tex
pandoc report_appendix.md -o report_appendix.pdf "${OPTS[@]}" -H pdf_header_short.tex
timeout 250 npx -y @marp-team/marp-cli@4.5.1 slides.md --no-stdin --pdf --allow-local-files \
  --browser chrome --browser-path /usr/bin/google-chrome --browser-timeout 120 -o slides.pdf \
  || echo "WARNING: marp failed/timed out; re-run the npx line above alone"
timeout 250 npx -y @marp-team/marp-cli@4.5.1 slides.md --no-stdin --pptx --allow-local-files \
  --browser chrome --browser-path /usr/bin/google-chrome --browser-timeout 120 -o slides.pptx \
  || echo "WARNING: marp pptx failed/timed out; re-run it alone"
for f in report.pdf report_short.pdf report_appendix.pdf slides.pdf; do echo "$f: $(pdfinfo $f | awk '/Pages/{print $2}') pages"; done
