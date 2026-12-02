#!/usr/bin/env bash
# Rebuild data, figures, tables and the PLOS PDFs. Run from projects/tiebreak/paper.
set -euo pipefail
cd "$(dirname "$0")/.."
# METHOD.json selects the current rule. Historical studies are retained outside
# this build and cannot overwrite its results.
[[ -f data/probe/geometry_cub200.json ]] && python3 tools/derive_probe.py || true
python3 tools/derive_eight.py
python3 tools/derive_usage.py
python3 tools/derive_forecast.py
python3 tools/derive_calib.py
python3 tools/make_figures.py
python3 tools/make_fig2.py
python3 tools/make_shots.py
python3 tools/make_compare.py
python3 tools/make_usage_figures.py
if [[ -f data/forecast.json ]]; then python3 tools/make_forecast_figure.py; else echo "forecast snapshot absent: keeping figures/S1_Forecast.tex"; fi
python3 tools/build_tables.py
# PLOS template ruling for every generated table (vertical rules, \hline per row, \thickhline under the header)
python3 tools/plos_tables.py
(cd figures && for f in Fig1 Fig2 Fig3 Fig4 Fig5 Fig6 S1_Fig S1_Shots S1_Coverage S1_Usage S1_Geometry S1_Forecast; do
   pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" > /dev/null
   pdftoppm -r 300 -png -singlefile "$f.pdf" "$f"
   python3 -c "from PIL import Image; Image.open('$f.png').convert('RGB').save('$f.tif', compression='tiff_lzw', dpi=(300,300))"
 done)
for doc in main_plos S1_Text; do
  [[ -f $doc.tex ]] || continue
  pdflatex -interaction=nonstopmode -halt-on-error $doc > /dev/null
  bibtex $doc > /dev/null || true
  # plos2025.bst prints an empty page field as ". ." for proceedings without pages
  sed -i -E 's/; ([0-9]{4})\. \.$/; \1./' $doc.bbl
  pdflatex -interaction=nonstopmode -halt-on-error $doc > /dev/null
  pdflatex -interaction=nonstopmode -halt-on-error $doc > /dev/null
done
# PLOS submission source: one .tex file (numbers, tables and references inlined, no \input), and its PDF
# with text, captions and tables only; the figures are uploaded separately as Fig*.tif
python3 tools/flatten.py
for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error main_plos_submission > /dev/null; done
python3 tools/validate.py
