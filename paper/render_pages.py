#!/usr/bin/env python3
"""Render every page of a PDF to PNG.  Usage: python paper/render_pages.py <pdf> <outdir> [dpi=150]"""
import sys
from pathlib import Path

import pypdfium2 as pdfium


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    pdf_path, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    dpi = float(sys.argv[3]) if len(sys.argv) > 3 else 150
    if not pdf_path.exists():
        print(f"PDF not found: {pdf_path}")
        return 1
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("page-*.png"):
        old.unlink()
    pdf = pdfium.PdfDocument(str(pdf_path))
    n = len(pdf)
    for i in range(n):
        img = pdf[i].render(scale=dpi / 72).to_pil()
        img.save(outdir / f"page-{i + 1:02d}.png")
    pdf.close()
    print(f"{n} pages rendered to {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
