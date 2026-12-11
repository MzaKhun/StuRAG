"""Docling auf allen Testseiten, mit Formel- und Code-Erkennung und Seitentrennern."""
import sys
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "docling"
OUT.mkdir(parents=True, exist_ok=True)

opts = PdfPipelineOptions()
opts.do_formula_enrichment = True  # Formeln als LaTeX statt Platzhalter
opts.do_code_enrichment = True     # Code-Blöcke erkennen
conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

for pdf in sorted((ROOT / "samples").glob("*.pdf")):
    t = time.time()
    doc = conv.convert(pdf).document
    md = doc.export_to_markdown(page_break_placeholder="\n\n<!-- SEITE -->\n\n")
    (OUT / f"{pdf.stem}.md").write_text(md)
    line = f"{pdf.stem} {time.time() - t:.0f}s"
    print(line, flush=True)
    with open(OUT / "timing.txt", "a") as f:
        f.write(line + "\n")
