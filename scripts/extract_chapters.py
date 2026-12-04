"""
extract_chapters.py  -  builds output/metadata/chapters.json from the PDF bookmarks.

For every PDF in textbooks/ it reads the bookmark (outline) entries and turns them into
chapter page ranges. Page numbers are PDF page numbers (page 1 = first PDF page), the
same numbering used by page_001.txt, rag_data.json and chunks.json.

The file is meant to be EDITED by you:
  * "name" is filled from the bookmark only when it is a real name (e.g. "Unit_1" -> "Unit 1").
    Range-like bookmark titles such as "87-102" are NOT real names, so "name" is null.
  * "first_lines_preview" shows the first lines of the chapter's first page so you can
    type the real chapter title into "name" yourself.
  * Books without bookmarks get an empty list - you may add entries by hand.

An existing chapters.json is never overwritten unless you use --force.

Usage (run from the project folder):
    python scripts/extract_chapters.py
    python scripts/extract_chapters.py --force
"""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

try:
    import pymupdf
except ImportError:  # older installs
    import fitz as pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
TEXTBOOK_DIR = BASE_DIR / "textbooks"
TEXT_DIR = BASE_DIR / "output" / "extracted_text"
META_DIR = BASE_DIR / "output" / "metadata"
OUT_FILE = META_DIR / "chapters.json"
META_DIR.mkdir(parents=True, exist_ok=True)

RANGE_LIKE = re.compile(r"[\d\s\-–_]+")


def clean_title(raw):
    """'Unit_1' -> 'Unit 1'. Returns None if the title is only digits/ranges."""
    title = raw.replace("_", " ").strip()
    if not title or RANGE_LIKE.fullmatch(raw.strip()):
        return None
    return title


def first_lines(book, page, count=3):
    f = TEXT_DIR / book / f"page_{page:03d}.txt"
    if not f.exists():
        return []
    lines = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [l[:80] for l in lines[:count]]


def read_book(pdf_path):
    book = pdf_path.stem
    doc = pymupdf.open(pdf_path)
    total = doc.page_count
    toc = [t for t in doc.get_toc() if t[0] == 1 and 1 <= t[2] <= total]  # top-level only
    doc.close()

    toc.sort(key=lambda t: t[2])
    entries = []
    for i, (_, title, start) in enumerate(toc):
        end = toc[i + 1][2] - 1 if i + 1 < len(toc) else total
        if end < start:       # two bookmarks on the same page
            continue
        entries.append({
            "start_page": start,
            "end_page": end,
            "bookmark_title": title,
            "name": clean_title(title),
            "first_lines_preview": first_lines(book, start),
        })
    return {"total_pages": total, "chapters": entries}


def main():
    parser = argparse.ArgumentParser(description="Create chapters.json from PDF bookmarks")
    parser.add_argument("--force", action="store_true", help="overwrite an existing chapters.json")
    args = parser.parse_args()

    if OUT_FILE.exists() and not args.force:
        print(f"{OUT_FILE.relative_to(BASE_DIR).as_posix()} already exists - not overwritten "
              f"(your edits are safe). Use --force to rebuild it.")
        return

    books = {}
    for pdf in sorted(TEXTBOOK_DIR.glob("*.pdf")):
        info = read_book(pdf)
        books[pdf.stem] = info
        named = sum(1 for c in info["chapters"] if c["name"])
        print(f"{pdf.stem}: {len(info['chapters'])} chapter entries, {named} with a real name")
        if not info["chapters"]:
            print("   (no bookmarks - chapters stay empty; add entries by hand if you need them)")

    OUT_FILE.write_text(json.dumps({
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "Edit 'name' to the real chapter title. Keep start_page/end_page as PDF page numbers.",
        "books": books,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_FILE.relative_to(BASE_DIR).as_posix()}")


if __name__ == "__main__":
    main()