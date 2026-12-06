#!/bin/sh
# Build docs/pommitron.pdf from docs/pommitron.md (the only source of the text).
# Needs pandoc and a TeX Live with xelatex.
cd "$(dirname "$0")"
python3 make_bibliography.py
pandoc pommitron.md -o pommitron.pdf \
  --shift-heading-level-by=-1 --lua-filter=pdf_filter.lua --number-sections \
  --pdf-engine=xelatex \
  -M date="Agent: 2018. Write-up: December 2026." \
  -V documentclass=article -V fontsize=10pt -V geometry:margin=1in \
  -V mainfont="TeX Gyre Termes" -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.82" \
  -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
  -V header-includes='\usepackage{microtype}\usepackage{xurl}\setlength{\parskip}{3pt}'
