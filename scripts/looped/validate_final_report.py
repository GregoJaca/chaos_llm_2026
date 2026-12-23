"""Validate the assembled figure-first report and its PDF.

Checks source image links, placeholder removal, table/figure counts, PDF page
count, and embedded raster-image count. Run after assemble_final_report.py.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", default=str(REPO / "looped_report.md"))
    ap.add_argument("--pdf", default=str(REPO / "looped_report" / "looped_report.pdf"))
    ap.add_argument("--min-figures", type=int, default=15)
    args = ap.parse_args()

    md_path = Path(args.markdown)
    pdf_path = Path(args.pdf)
    if md_path.stem != pdf_path.stem:
        raise RuntimeError(f"Markdown/PDF name mismatch: {md_path.stem} vs {pdf_path.stem}")
    if list(pdf_path.parent.glob("*.zip")):
        raise RuntimeError("Unexpected ZIP archive in report directory")
    text = md_path.read_text(encoding="utf-8")
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    missing = [link for link in links if not (REPO / link).exists()]
    if missing:
        raise FileNotFoundError(f"Missing report images: {missing}")
    placeholders = re.findall(r"\{\{[A-Z_]+\}\}", text)
    if placeholders:
        raise RuntimeError(f"Unreplaced placeholders: {sorted(set(placeholders))}")
    if len(links) < args.min_figures:
        raise RuntimeError(f"Only {len(links)} figures; expected at least {args.min_figures}")

    doc = pymupdf.open(pdf_path)
    image_count = sum(len(page.get_images(full=True)) for page in doc)
    pdf_text = "\n".join(page.get_text() for page in doc)
    table_count = len(re.findall(r"^\|(?:\s*:?-+:?\s*\|)+$", text, flags=re.M))
    print(f"Markdown: {md_path}")
    print(f"PDF: {pdf_path}")
    print(f"pages={len(doc)} figures={len(links)} tables={table_count} embedded_images={image_count}")
    print(f"pdf_bytes={pdf_path.stat().st_size:,}")
    if len(doc) < 10:
        raise RuntimeError("PDF is unexpectedly short")
    if image_count < args.min_figures:
        raise RuntimeError(f"PDF has only {image_count} embedded images")
    for phrase in ("Looped language models III", "Token stability is not state stability", "degenerate token fixed point"):
        if phrase not in pdf_text:
            raise RuntimeError(f"PDF text is missing expected phrase: {phrase}")
    if "\\(" in pdf_text or "\\)" in pdf_text:
        raise RuntimeError("PDF contains unrendered TeX inline delimiters")
    doc.close()


if __name__ == "__main__":
    main()
