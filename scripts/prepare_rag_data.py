import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "output"
TEXT_DIR = OUT_DIR / "extracted_text"
TABLE_DIR = OUT_DIR / "tables"
DESC_DIR = OUT_DIR / "image_descriptions"
META_DIR = OUT_DIR / "metadata"
RAG_DIR = OUT_DIR / "rag_data"
RAG_DIR.mkdir(parents=True, exist_ok=True)

BOOK_PATTERN = re.compile(r"^class[_ ]?(\d+)[_ ](.+)$", re.IGNORECASE)
PAGE_FILE_PATTERN = re.compile(r"^page_(\d+)\.txt$")
# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, OSError) as e:
        print(f"  [warn] could not read {path.name}: {e}")
        return default

def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def parse_book_name(book):
    m = BOOK_PATTERN.match(book)
    if not m:
        return None, None
    return m.group(1), m.group(2).replace("_", " ")

def csv_to_markdown(csv_path):
    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    except (OSError, csv.Error) as e:
        print(f"  [warn] could not read table {csv_path.name}: {e}")
        return ""
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |",
             "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)

def page_number_from_name(name, pattern):
    m = re.search(pattern, name)
    return int(m.group(1)) if m else None

DEFAULT_CLASSES = "1,2,3,4,5,6,7,8,9,10"

def list_books(selected, classes):
    books = sorted(d.name for d in TEXT_DIR.iterdir() if d.is_dir()) if TEXT_DIR.exists() else []
    if selected:
        match = [b for b in books if b.lower() == selected.lower()]
        if not match:
            print(f"Textbook '{selected}' not found. Available: {', '.join(books) or 'none'}")
        return match
    kept = []
    for b in books:
        class_no, _ = parse_book_name(b)
        if class_no in classes:
            kept.append(b)
        else:
            print(f"Skipping '{b}' (class not in {sorted(classes, key=int)})")
    return kept

# ----------------------------------------------------------------------
# Load the pieces for one textbook
# ----------------------------------------------------------------------
def get_page_numbers(book, manifest):
    if manifest and manifest.get("pages"):
        return [p["page"] for p in manifest["pages"]]
    nums = []
    for f in (TEXT_DIR / book).glob("page_*.txt"):
        n = page_number_from_name(f.name, r"page_(\d+)\.txt$")
        if n is not None:
            nums.append(n)
    return sorted(nums)

def load_images_by_page(book):
    data = read_json(DESC_DIR / book / "captions.json")
    by_page, no_page = {}, 0
    if not data:
        return by_page, None, no_page
    for rec in data.get("captions", []):
        page = rec.get("page_number")
        if page is None:
            no_page += 1  # never guess a page
            continue
        by_page.setdefault(page, []).append(rec)
    return by_page, True, no_page

def load_tables_by_page(book):
    by_page = {}
    folder = TABLE_DIR / book
    if not folder.exists():
        return by_page
    for f in sorted(folder.glob("page_*_table_*.csv")):
        page = page_number_from_name(f.name, r"page_(\d+)_table_")
        if page is None:
            continue
        md = csv_to_markdown(f)
        if md:
            by_page.setdefault(page, []).append({"file": f.name, "markdown": md})
    return by_page

# ----------------------------------------------------------------------
# Build one page record
# ----------------------------------------------------------------------
def build_page_record(book, page_no, page_meta, tables, images, class_no, subject):
    text_file = TEXT_DIR / book / f"page_{page_no:03d}.txt"
    text = clean_text(text_file.read_text(encoding="utf-8")) if text_file.exists() else ""
    print("DEBUG book:", book)
    print("DEBUG page:", page_no)
    print("DEBUG path:", text_file.resolve())
    print("DEBUG exists:", text_file.exists())
    print("DEBUG text:", repr(text[:200]))
    image_items = []
    for rec in images:
        if rec.get("status") not in (None, "ok"):
            continue  # skip blank / failed images
        description = (rec.get("description") or "").strip()
        ocr = (rec.get("ocr_text") or "").strip()
        if not description and not ocr:
            continue
        image_items.append({
            "image_file": rec.get("image_file"),
            "image_path": rec.get("image_path"),
            "description": description,
            "ocr_text": ocr,
            "reviewed": bool(rec.get("reviewed")),
            "image_position": rec.get("image_position"),
        })

    # Text that will be chunked and embedded later
    parts = []
    if text:
        parts.append(text)
    for t in tables:
        parts.append("Table:\n" + t["markdown"])
    for img in image_items:
        line = f"Image on this page ({img['image_file']}): {img['description']}".strip()
        if img["ocr_text"]:
            line += f" Text visible in image: {img['ocr_text']}"
        parts.append(line)
    combined = "\n\n".join(parts)

    return {
        "id": f"{book}_p{page_no:03d}",
        "textbook": book,
        "class": class_no,
        "subject": subject,
        "page_number": page_no,
        "source_label": f"{book}, page {page_no}",
        "text_method": (page_meta or {}).get("text_method"),
        "text": text,
        "tables": tables,
        "images": image_items,
        "combined_text": combined,
    }

# ----------------------------------------------------------------------
# Process one textbook
# ----------------------------------------------------------------------
def process_book(book):
    print(f"\n=== {book} ===")
    class_no, subject = parse_book_name(book)
    manifest = read_json(META_DIR / f"{book}_manifest.json")
    if not manifest:
        print("  [warn] no manifest found - using page text files only.")
    meta_by_page = {p["page"]: p for p in (manifest or {}).get("pages", [])}

    page_numbers = get_page_numbers(book, manifest)
    images_by_page, captions_found, no_page = load_images_by_page(book)
    tables_by_page = load_tables_by_page(book)

    if captions_found is None:
        print("  [warn] no captions.json - image descriptions will be missing "
              "(run the image description step first).")

    records, empty_pages, needs_ocr = [], [], []
    for n in page_numbers:
        rec = build_page_record(book, n, meta_by_page.get(n), tables_by_page.get(n, []),
                                images_by_page.get(n, []), class_no, subject)
        if rec["text_method"] == "needs_ocr":
            needs_ocr.append(n)
        if not rec["combined_text"]:
            empty_pages.append(n)
            continue  # nothing to search on this page
        records.append(rec)

    out_file = RAG_DIR / f"{book}_pages.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "textbook": book,
        "class": class_no,
        "subject": subject,
        "total_pages": len(page_numbers),
        "pages_saved": len(records),
        "pages_with_images": sum(1 for r in records if r["images"]),
        "pages_with_tables": sum(1 for r in records if r["tables"]),
        "total_characters": sum(len(r["combined_text"]) for r in records),
        "empty_pages": empty_pages,
        "pages_needing_ocr": needs_ocr,
        "captions_file_found": bool(captions_found),
        "images_without_page_number": no_page,
        "output_file": out_file.relative_to(BASE_DIR).as_posix(),
    }
    print(f"  pages: {summary['pages_saved']}/{summary['total_pages']} saved | "
          f"with images: {summary['pages_with_images']} | "
          f"with tables: {summary['pages_with_tables']} | "
          f"characters: {summary['total_characters']:,}")
    if empty_pages:
        print(f"  [note] {len(empty_pages)} page(s) had no content: {empty_pages[:15]}"
              f"{' ...' if len(empty_pages) > 15 else ''}")
    if needs_ocr:
        print(f"  [warn] {len(needs_ocr)} page(s) are scanned but were not OCR'd: {needs_ocr[:15]}")
    return summary

COMBINED_FILE = RAG_DIR / "rag_data.json"
REQUIRED_KEYS = ("id", "textbook", "class", "subject", "page_number", "combined_text")

def build_combined(classes):
    pages, books = [], []
    for jsonl in sorted(RAG_DIR.glob("*_pages.jsonl")):
        book = jsonl.name[: -len("_pages.jsonl")]
        class_no, subject = parse_book_name(book)
        if class_no not in classes:
            continue
        count = 0
        with open(jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    pages.append(json.loads(line))
                    count += 1
        books.append({"textbook": book, "class": class_no, "subject": subject,
                      "pages_saved": count})
    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_books": len(books),
        "total_pages": len(pages),
        "books": books,
        "pages": pages,
    }
    tmp = COMBINED_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(COMBINED_FILE)
    size_mb = COMBINED_FILE.stat().st_size / (1024 * 1024)
    print(f"\nSaved {COMBINED_FILE.relative_to(BASE_DIR).as_posix()} "
          f"({len(pages)} pages, {len(books)} books, {size_mb:.2f} MB)")

def verify_combined(classes):
    print("\n=== Verifying rag_data.json ===")
    data = read_json(COMBINED_FILE)
    if not data:
        print("  [FAIL] rag_data.json missing or unreadable.")
        return False
    ok = True
    pages = data.get("pages", [])

    if not pages:
        print("  [FAIL] no pages in the file.")
        return False

    # 1. required fields present and not empty
    bad = [p.get("id", "?") for p in pages
           if any(p.get(k) in (None, "") for k in REQUIRED_KEYS)]
    if bad:
        ok = False
        print(f"  [FAIL] {len(bad)} page(s) with missing fields, e.g. {bad[:5]}")
    else:
        print("  [OK] every page has textbook, class, subject, page number and text")

    # 2. duplicate ids
    ids = [p.get("id") for p in pages]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        ok = False
        print(f"  [FAIL] duplicate ids: {sorted(dupes)[:5]}")
    else:
        print("  [OK] no duplicate page ids")

    # 3. expected classes present
    found = {str(p.get("class")) for p in pages}
    missing = [c for c in sorted(classes, key=int) if c not in found]
    if missing:
        print(f"  [WARN] no data for class(es): {', '.join(missing)}")
    else:
        print(f"  [OK] all expected classes present: {', '.join(sorted(found, key=int))}")

    # 4. per-book overview
    print("\n  Textbook            pages  first-last  with-images  with-tables  avg-chars")
    for b in data.get("books", []):
        bp = [p for p in pages if p["textbook"] == b["textbook"]]
        nums = [p["page_number"] for p in bp]
        avg = sum(len(p["combined_text"]) for p in bp) // max(len(bp), 1)
        print(f"  {b['textbook']:<18} {len(bp):>5}  {min(nums):>4}-{max(nums):<5}  "
              f"{sum(1 for p in bp if p['images']):>11}  "
              f"{sum(1 for p in bp if p['tables']):>11}  {avg:>9}")
        if avg < 100:
            print(f"    [WARN] very little text per page in {b['textbook']} - check extraction/OCR")

    # 5. sample (prefer a page that has an image)
    sample = next((p for p in pages if p["images"]), pages[0])
    print(f"\n  Sample: {sample['source_label']}")
    print("  " + sample["combined_text"][:300].replace("\n", "\n  "))
    print("\n  Result:", "PASSED" if ok else "PROBLEMS FOUND (see above)")
    return ok

def main():
    parser = argparse.ArgumentParser(description="Combine extracted data into RAG-ready page records")
    parser.add_argument("--book", help="Textbook folder name, e.g. Class_1_Maths (default: selected classes)")
    parser.add_argument("--classes", default=DEFAULT_CLASSES,
                        help=f"Class numbers to include, comma-separated (default: {DEFAULT_CLASSES})")
    parser.add_argument("--verify-only", action="store_true",
                        help="Only check the existing rag_data.json")
    args = parser.parse_args()
    classes = {c.strip() for c in args.classes.split(",") if c.strip()}

    if args.verify_only:
        sys.exit(0 if verify_combined(classes) else 1)

    books = list_books(args.book, classes)
    if not books:
        print(f"No extracted textbooks found in {TEXT_DIR}. Run extract_textbook.py first.")
        sys.exit(1)

    summaries = []
    for book in books:
        try:
            summaries.append(process_book(book))
        except Exception as e:  # one broken book should not stop the rest
            print(f"  [error] {book}: {type(e).__name__}: {e}")

    report_path = RAG_DIR / "rag_report.json"
    # keep results of books not processed this time
    old = read_json(report_path, default={}) or {}
    merged = {s["textbook"]: s for s in old.get("books", [])}
    merged.update({s["textbook"]: s for s in summaries})
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"generated_at": datetime.now().isoformat(timespec="seconds"),
                   "books": [merged[k] for k in sorted(merged)]},
                  f, ensure_ascii=False, indent=2)
    print(f"\nReport: {report_path.relative_to(BASE_DIR).as_posix()}")

    build_combined(classes)
    verify_combined(classes)

if __name__ == "__main__":
    main()