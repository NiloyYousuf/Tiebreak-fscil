#!/usr/bin/env python3
"""Checks on the built PLOS PDFs: abstract length, unresolved references,
run-record names that must not be printed, figure sizes and pending markers."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parents[1]
errors, notes = [], []

tex = (HERE / "main_plos.tex").read_text()
abstract = tex.split("\\section*{Abstract}", 1)[1].split("\\clearpage", 1)[0]
words = len(re.sub(r"\\[a-zA-Z]+\{?\}?|[{}$\\]", " ", abstract).split())
(errors if words > 300 else notes).append(f"abstract words (approx., macros count as one): {words}")

for doc in ("main_plos", "S1_Text"):
    log = (HERE / f"{doc}.log").read_text(errors="ignore")
    if re.search(r"undefined|Rerun to get", log):
        errors.append(f"{doc}: undefined references or rerun needed")
    text = subprocess.run(["pdftotext", str(HERE / f"{doc}.pdf"), "-"], capture_output=True, text=True).stdout
    for banned in ("TIEBREAK", "Discriminative Pairwise Predictive", "repaired", "stable-ties", "Arbiter", "ARBITER"):
        if banned in text:
            errors.append(f"{doc}: prints run-record name '{banned}'")
    n_pend = len(re.findall(r"\bpending\b", text))
    notes.append(f"{doc}: {n_pend} pending marker(s)")

for f in sorted((HERE / "figures").glob("Fig*.tif")) + sorted((HERE / "figures").glob("S1*.tif")):
    im = Image.open(f)
    w_cm = im.size[0] / 300 * 2.54
    if w_cm > 19.05 + 1e-6:
        notes.append(f"{f.name}: {w_cm:.1f} cm wide at 300 dpi; PLOS maximum is 19.05 cm (rescale on export)")

# PLOS ONE figure rules for the main figures: TIFF/LZW/RGB, 300-600 dpi, <=19.05 x 22.23 cm, <10 MB,
# text in Arial, Times or Symbol (or metric clones) at 8-12 pt at final size.
ALLOWED_FONT = re.compile(r"Arimo|Arial|Liberation ?Sans|NimbusRomNo9L|TeXGyreTermes|Times|NewTX|txsy|txex|txmia|"
                          r"StandardSymL|Symbol|psy", re.I)
for f in sorted((HERE / "figures").glob("Fig*.tif")):
    im = Image.open(f)
    w, h = im.size
    dpi = round(im.info.get("dpi", (0, 0))[0])
    if not (300 <= dpi <= 600) or w > 2250 * dpi / 300 or h > 2625 * dpi / 300 or w < 789 * dpi / 300:
        errors.append(f"{f.name}: {w}x{h} px at {dpi} dpi is outside PLOS limits")
    if im.mode not in ("RGB", "L") or im.info.get("compression") != "tiff_lzw" or getattr(im, "n_frames", 1) != 1:
        errors.append(f"{f.name}: mode {im.mode}, compression {im.info.get('compression')}; PLOS wants single-page LZW RGB")
    if f.stat().st_size >= 10e6:
        errors.append(f"{f.name}: larger than 10 MB")
    stext = subprocess.run(["mutool", "draw", "-q", "-F", "stext", "-o", "-", str(f.with_suffix(".pdf"))],
                           capture_output=True, text=True).stdout
    for name, size in set(re.findall(r'<font name="([^"]+)" size="([0-9.]+)"', stext)):
        if float(size) < 7.95 or float(size) > 12.05:
            errors.append(f"{f.stem}: text at {float(size):.1f} pt ({name}); PLOS wants 8-12 pt")
        if not ALLOWED_FONT.search(name):
            errors.append(f"{f.stem}: font {name} is not Arial, Times or Symbol")
# PLOS tables: black text only (cell shading is allowed when the legend describes it)
for name in re.findall(r"\\input\{(generated/tab_[^}]+)\}", tex):
    if "\\textcolor" in (HERE / f"{name}.tex").read_text():
        errors.append(f"{name}: coloured text; PLOS tables must use black text")
# PLOS template: one source file for submission, no coloured text, figure titles of 15 words or fewer
sub = HERE / "main_plos_submission.tex"
if not sub.exists() or re.search(r"\\input\{|\\bibliography\{", sub.read_text()):
    errors.append("main_plos_submission.tex: missing or not a single file")
if "\\textcolor" in tex.split("\\begin{document}", 1)[1]:
    errors.append("main_plos.tex: coloured text in the manuscript")
for title in re.findall(r"\\caption\{\\textbf\{((?:[^{}]|\{[^{}]*\})*)\}", tex):
    if len(re.sub(r"\\[a-zA-Z]+\{\}|[{}]", " ", title).split()) > 15:
        errors.append(f"figure title longer than 15 words: {title}")
for name in re.findall(r"\\input\{(generated/tab_[^}]+)\}", tex):
    if "\\begin{tabularx}{\\linewidth}" not in (HERE / f"{name}.tex").read_text():
        errors.append(f"{name}: not a full-width table")
for doc in ("main_plos", "main_plos_submission", "S1_Text"):
    if "Overfull" in (HERE / f"{doc}.log").read_text(errors="ignore"):
        errors.append(f"{doc}: overfull box (a table or line is wider than the text)")
if "\\previewfiguresfalse" not in tex:
    errors.append("main_plos.tex: no way to build the figure-free submission PDF")

print("\n".join(notes))
if errors:
    print("ERRORS:\n" + "\n".join(errors))
    sys.exit(1)
print("validation passed")
