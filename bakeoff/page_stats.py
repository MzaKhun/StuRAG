"""Gibt pro Seite eines PDFs Textlänge, Bildanzahl und Textanfang aus, um Testseiten auszuwählen."""
import sys
from pypdf import PdfReader

path = sys.argv[1]
r = PdfReader(path)
print(f"{path}: {len(r.pages)} Seiten")
for i, p in enumerate(r.pages, 1):
    t = (p.extract_text() or "").replace("\n", " ")
    try:
        n_img = len(p.images)
    except Exception:
        n_img = -1
    print(f"{i:4d} | {len(t):5d} Z | {n_img:2d} Img | {t[:110]}")
