"""Converts manuscript/Naskah-Manuskrip.md to manuscript/Naskah-Manuskrip.docx (headings, paragraphs, pipe tables, images) and writes manuscript/Highlights.txt
(3-5 bullets, max 85 characters each, per the journal guide). Minimal markdown subset only: #, ##, ###, **bold**, *italic*, pipe tables, ![](path)."""
import re
import sys
from docx import Document
from docx.shared import Inches, Pt

ROOT = r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3"
MD = open(ROOT + r"\manuscript\Naskah-Manuskrip.md", encoding="utf8").read().split("\n")
HL = [
    "Pooled conformal sets undercover new wells; well-unit calibration restores it",
    "Mondrian well-unit sets restore class coverage when 10+ wells hold the class",
    "Classes in fewer than 10 calibration wells cannot be guaranteed at any setting",
    "Conformal sets pick review samples no better than maximum-probability scores",
    "Patterns repeat on a second dataset and across four class mappings",
]
bad = [h for h in HL if len(h) > 85]
if bad:
    print("TOO LONG:", [(len(h), h) for h in bad])
    sys.exit(1)
open(ROOT + r"\manuscript\Highlights.txt", "w", encoding="utf8").write("\n".join(HL) + "\n")

doc = Document()
doc.styles["Normal"].font.name = "Times New Roman"
doc.styles["Normal"].font.size = Pt(11)


def runs(par, text):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part)


i = 0
while i < len(MD):
    ln = MD[i]
    if ln.startswith("|"):
        rows = []
        while i < len(MD) and MD[i].startswith("|"):
            cells = [c.strip() for c in MD[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            i += 1
        t = doc.add_table(rows=len(rows), cols=max(len(r) for r in rows))
        t.style = "Table Grid"
        for a, r in enumerate(rows):
            for b, c in enumerate(r):
                t.cell(a, b).text = c
                for p in t.cell(a, b).paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(8.5)
                        run.bold = a == 0
        continue
    m = re.match(r"!\[[^\]]*\]\(\.\./(.+?)\)", ln)
    if m:
        doc.add_picture(ROOT + "\\" + m.group(1).replace("/", "\\"), width=Inches(5.8))
    elif ln.startswith("# "):
        doc.add_heading(ln[2:], 0)
    elif ln.startswith("## "):
        doc.add_heading(ln[3:], 1)
    elif ln.startswith("### "):
        doc.add_heading(ln[4:], 2)
    elif ln.strip():
        runs(doc.add_paragraph(), ln)
    i += 1
doc.save(ROOT + r"\manuscript\Naskah-Manuskrip.docx")
print("saved docx; highlights", [len(h) for h in HL])
