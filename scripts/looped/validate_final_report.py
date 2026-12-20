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
    ap.add_argument("--markdown", default=str(REPO / "looped_report_final.md"))
    ap.add_argument("--pdf", default=str(REPO / "looped_report" / "looped_report.pdf"))
    ap.add_argument("--bundle", default=str(REPO / "looped_report" / "looped_expanded_analysis_bundle.zip"))
    ap.add_argument("--min-figures", type=int, default=40)
    args = ap.parse_args()

    md_path = Path(args.markdown)
    pdf_path = Path(args.pdf)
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
    for phrase in ("Looped language models II", "Margin regulation", "Zero-radius bfloat16"):
        if phrase not in pdf_text:
            raise RuntimeError(f"PDF text is missing expected phrase: {phrase}")
    bundle = Path(args.bundle)
    if not bundle.exists():
        raise FileNotFoundError(bundle)
    import zipfile
    with zipfile.ZipFile(bundle) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"Corrupt bundle member: {bad}")
        if len(zf.namelist()) < args.min_figures:
            raise RuntimeError("Analysis bundle is missing figures")
    print(f"bundle={bundle} bytes={bundle.stat().st_size:,} members={len(zf.namelist())}")
    doc.close()


if __name__ == "__main__":
    main()
