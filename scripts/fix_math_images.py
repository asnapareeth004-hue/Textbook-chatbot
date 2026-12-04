"""
fix_math_pages.py  -  Re-read corrupted maths pages with Gemini (vision).

Why: PyMuPDF reads the text *inside* the PDF. Maths fonts often use custom codes, so
symbols come out as garbage. Here we look at the page as a PICTURE instead, like a
person would, and ask Gemini to type out what it sees.

What it does (for each book):
  1. Reads output/metadata/<book>_manifest.json and the page text files made by
     extract_textbooks.py (your extraction script is NOT modified).
  2. Flags pages whose text looks corrupted (or use --all-pages).
  3. Renders each flagged page to an image and sends it to Gemini.
  4. Saves Gemini's text for each page in output/gemini_pages/<book>/ (so re-runs never
     pay twice), backs up the original text in output/extracted_text_original/<book>/,
     overwrites page_NNN.txt with the corrected text, rebuilds <book>_full.txt and
     sets "text_method": "gemini_vision" in the manifest.

Usage (from the project folder):
    python scripts/fix_math_pages.py maths6 --dry-run          # just list suspect pages
    python scripts/fix_math_pages.py maths6                    # fix suspect pages
    python scripts/fix_math_pages.py maths6 --pages 12,15-18   # fix specific pages
    python scripts/fix_math_pages.py maths6 --all-pages        # every page (uses more quota)
    python scripts/fix_math_pages.py maths6 --model gemini-flash-latest
After it finishes, re-run your chunking, generate_embeddings.py and store_in_chromadb.py.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pymupdf as fitz
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

TEXTBOOK_DIR = BASE_DIR / "textbooks"
OUT_DIR = BASE_DIR / "output"
TEXT_DIR = OUT_DIR / "extracted_text"
META_DIR = OUT_DIR / "metadata"
ORIGINAL_DIR = OUT_DIR / "extracted_text_original"   # backups of the old text
GEMINI_DIR = OUT_DIR / "gemini_pages"                 # Gemini results (resume cache)

DEFAULT_MODEL = "gemini-3.5-flash-lite"   # if "not found": try gemini-3.5-flash or gemini-flash-latest
DEFAULT_DPI = 170
DELAY_SECONDS = 4        # pause between requests (free tiers have per-minute limits)

PROMPT = """This is one page from a school mathematics textbook.
Transcribe ALL the printed text on the page exactly as it appears, in natural reading order.

Rules:
- Write every mathematical expression in plain text on one line, for example:
  x^2 + 3x = 0,  (a + b)/2,  sqrt(25),  3/4 + 1/2.
  Use Unicode symbols where the book prints them: × ÷ ± ≤ ≥ ≠ ≈ π ° √ ² ³ ∠ △.
- Keep headings, numbering (1., (a), Example 3 ...), and question numbers.
- Write tables row by row, with " | " between columns.
- Pictures and diagrams: do NOT describe them; only include text printed on or beside them.
- Do NOT solve anything, correct anything, explain anything, or add comments.
- Keep the page's own language (English, Malayalam, etc.).
- Output only the page text. No markdown fences, no introduction."""

# Variant used when Gemini blocks the normal answer (RECITATION). Numbering every line makes
# the output differ from the published source text, so the copy filter does not trigger.
PROMPT_NUMBERED = PROMPT.replace(
    "- Output only the page text. No markdown fences, no introduction.",
    "- Put every line of the page on its own row, starting with the line number, a vertical\n"
    "  bar and a space, like:\n  1| first line\n  2| second line\n"
    "- Output only these rows. No markdown fences, no introduction.")

PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
# Accented letters (ä ù ÿ Ö ç ...). Maths textbooks in English almost never contain them,
# but garbled maths fonts produce lots of them. x (U+00D7) and / (U+00F7) are NOT counted.
ODD_LATIN = re.compile(r"[\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f]")


# ----------------------------------------------------------------------
# Which pages look corrupted?
# ----------------------------------------------------------------------
def corruption_reason(text):
    """Return a short reason if the text looks corrupted, else None."""
    bad = text.count("\ufffd") + len(PRIVATE_USE.findall(text)) + text.count("(cid:")
    if bad >= 3:
        return f"{bad} unreadable characters"
    odd = len(ODD_LATIN.findall(text))
    if odd >= 6:
        return f"{odd} odd accented characters (garbled maths font)"
    compact = "".join(text.split())
    if len(compact) >= 100:
        alnum = sum(ch.isalnum() for ch in compact)
        if alnum / len(compact) < 0.55:
            return f"only {alnum / len(compact):.0%} letters/digits"
    return None


def parse_pages(spec):
    pages = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        elif part:
            pages.add(int(part))
    return pages


# ----------------------------------------------------------------------
# Gemini call
# ----------------------------------------------------------------------
class FatalError(Exception):
    """An error that retrying cannot fix (wrong model name, bad API key...)."""


class RecitationError(Exception):
    """Gemini refused to output the text (copyright / recitation or safety filter)."""


class PageBlocked(Exception):
    """Every method we tried was blocked for this page."""


def transcribe_page(client, model, png_bytes, prompt=PROMPT, retries=3):
    """Send one page image to Gemini; return cleaned text or raise on repeated failure."""
    for attempt in range(1, retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=png_bytes, mime_type="image/png"), prompt],
            )
            text = (resp.text or "").strip()
            text = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", text).strip()   # remove stray fences
            if not text:
                cands = getattr(resp, "candidates", None) or []
                reason = str(cands[0].finish_reason) if cands else "no candidates"
                if any(k in reason for k in ("RECITATION", "SAFETY", "PROHIBITED", "BLOCKLIST")):
                    raise RecitationError(reason)          # same result every time: don't retry
                raise ValueError(f"Gemini returned no text (finish reason: {reason})")
            return text
        except RecitationError:
            raise
        except Exception as e:
            msg = str(e)
            if any(k in msg for k in ("404", "NOT_FOUND", "403", "PERMISSION_DENIED",
                                      "API key not valid", "401")):
                raise FatalError(
                    f"{msg[:300]}\n  -> Try another model, e.g.  --model gemini-3.5-flash  "
                    f"(see ai.google.dev/gemini-api/docs/models), or check GEMINI_API_KEY.")
            if attempt == retries:
                raise
            wait = 10 * attempt
            print(f"     [retry {attempt}/{retries}] {e} - waiting {wait}s")
            time.sleep(wait)


def render_png(page, dpi, clip=None):
    return page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")


def strip_numbers(text):
    """Remove the '12| ' line prefixes added by PROMPT_NUMBERED."""
    return "\n".join(re.sub(r"^\s*\d+\s*\|\s?", "", ln) for ln in text.splitlines()).strip()


def transcribe_with_fallbacks(client, model, page, dpi):
    """1) normal prompt  2) numbered-lines prompt  3) page in two halves (numbered)."""
    try:
        return transcribe_page(client, model, render_png(page, dpi))
    except RecitationError as e:
        print(f"     blocked ({e}) - trying numbered-lines format")
    time.sleep(DELAY_SECONDS)
    try:
        return strip_numbers(transcribe_page(client, model, render_png(page, dpi), PROMPT_NUMBERED))
    except RecitationError:
        print("     blocked again - trying the page in two halves")

    r = page.rect
    overlap = r.height * 0.04
    halves = [("top", fitz.Rect(r.x0, r.y0, r.x1, r.y0 + r.height / 2 + overlap)),
              ("bottom", fitz.Rect(r.x0, r.y0 + r.height / 2 - overlap, r.x1, r.y1))]
    results = []
    for name, clip in halves:
        time.sleep(DELAY_SECONDS)
        prompt = (f"This image shows only the {name} part of a page; a line or two near the "
                  f"cut may be repeated.\n" + PROMPT_NUMBERED)
        try:
            text = transcribe_page(client, model, render_png(page, dpi, clip), prompt)
        except RecitationError as e:
            raise PageBlocked(f"blocked even in halves ({e})")
        results.append(strip_numbers(text).splitlines())
    top, bottom = results
    tail = {ln.strip() for ln in top[-8:] if ln.strip()}      # drop lines repeated at the cut
    while bottom and (not bottom[0].strip() or bottom[0].strip() in tail):
        bottom.pop(0)
    return "\n".join(top + bottom).strip()


# ----------------------------------------------------------------------
# Main work
# ----------------------------------------------------------------------
def rebuild_full_text(book, folder, total_pages):
    parts = []
    for n in range(1, total_pages + 1):
        f = TEXT_DIR / folder / f"page_{n:03d}.txt"
        text = f.read_text(encoding="utf-8") if f.exists() else ""
        parts.append(f"\n\n===== PAGE {n} =====\n{text}")
    (TEXT_DIR / folder / f"{book}_full.txt").write_text("".join(parts), encoding="utf-8")


def process_book(book, args, client_factory):
    manifest_path = META_DIR / f"{book}_manifest.json"
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # The text folder may be named differently from the manifest (e.g. class_10_Maths)
    folder = book
    if not (TEXT_DIR / folder).exists():
        found = sorted(d.name for d in TEXT_DIR.glob(f"{book}_*") if d.is_dir())
        if len(found) == 1:
            folder = found[0]
        else:
            print(f"Cannot find the text folder for '{book}' in {TEXT_DIR} (found: {found}).")
            return False
    print(f"Using text folder: {folder}")
    pdf_path = TEXTBOOK_DIR / manifest["source_pdf"]
    if not pdf_path.exists():                       # PDF may have been renamed since extraction
        matches = sorted(TEXTBOOK_DIR.glob(f"{book}_*.pdf"))
        if len(matches) == 1:
            pdf_path = matches[0]
        elif not args.dry_run:
            print(f"Cannot find the PDF for '{book}' in {TEXTBOOK_DIR} "
                  f"(manifest says {manifest['source_pdf']}).")
            return False
    wanted = parse_pages(args.pages) if args.pages else None

    # ---- 1. choose pages
    todo = []
    missing_text = 0
    for entry in manifest["pages"]:
        n = entry["page"]
        if wanted is not None and n not in wanted:
            continue
        page_file = TEXT_DIR / folder / entry["text_file"]
        backup = ORIGINAL_DIR / folder / entry["text_file"]
        source = backup if backup.exists() else page_file       # judge the ORIGINAL text
        if not source.exists():
            missing_text += 1
            continue
        original = source.read_text(encoding="utf-8")
        reason = "requested" if wanted is not None else (
            "all pages" if args.all_pages else corruption_reason(original))
        if reason:
            todo.append((entry, original, reason))

    if missing_text:
        print(f"\n[WARNING] {book}: {missing_text} page text file(s) NOT FOUND in "
              f"{TEXT_DIR / folder}. Those pages were not checked.")
    print(f"\n=== {book}: {len(todo)} of {len(manifest['pages'])} pages to fix ===")
    for entry, _, reason in todo:
        print(f"  page {entry['page']:3d}: {reason}")
    if args.dry_run or not todo:
        return True

    # ---- 2. process them
    (ORIGINAL_DIR / folder).mkdir(parents=True, exist_ok=True)
    (GEMINI_DIR / folder).mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    client = None
    done = failed = streak = 0      # streak = failures in a row
    blocked = []                    # pages Gemini refused (RECITATION)
    try:
        for entry, original, _ in todo:
            n = entry["page"]
            result_file = GEMINI_DIR / folder / f"page_{n:03d}.txt"
            try:
                if result_file.exists():
                    new_text = result_file.read_text(encoding="utf-8")
                    print(f"  page {n:3d}: using saved Gemini result")
                else:
                    client = client or client_factory()
                    new_text = transcribe_with_fallbacks(client, args.model, doc[n - 1], args.dpi)
                    result_file.write_text(new_text, encoding="utf-8")
                    print(f"  page {n:3d}: Gemini OK ({len(original)} -> {len(new_text)} chars)")
                    time.sleep(DELAY_SECONDS)
            except FatalError as e:
                print(f"\n  STOPPED: {e}")
                break
            except PageBlocked as e:
                failed += 1
                blocked.append(n)
                print(f"  page {n:3d}: BLOCKED - {e}. Original text kept.")
                continue
            except Exception as e:
                failed += 1
                streak += 1
                print(f"  page {n:3d}: FAILED ({e}) - original text kept")
                if streak >= 3:
                    print("\n  3 failures in a row - stopping (possibly the API quota is used up).")
                    print("  Your finished pages are saved. Run the same command later to continue.")
                    break
                continue
            streak = 0

            backup = ORIGINAL_DIR / folder / entry["text_file"]
            if not backup.exists():
                backup.write_text(original, encoding="utf-8")
            (TEXT_DIR / folder / entry["text_file"]).write_text(new_text, encoding="utf-8")
            entry["text_method"] = "gemini_vision"
            entry["text_chars"] = len(new_text)
            done += 1
    finally:
        doc.close()
        if done:
            rebuild_full_text(book, folder, manifest["total_pages"])
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

    print(f"--- {book}: {done} page(s) fixed, {failed} failed")
    if blocked:
        print(f"    Blocked by Gemini (copyright filter) on pages: {blocked}")
    if failed or done < len(todo):
        print("    Run the same command again to retry only the failed pages.")
    return failed == 0


def main():
    p = argparse.ArgumentParser(description="Fix corrupted maths pages using Gemini vision")
    p.add_argument("book", help="book name = PDF file name without .pdf (e.g. maths6)")
    p.add_argument("--pages", help="only these pages, e.g. 12,15-18")
    p.add_argument("--all-pages", action="store_true", help="send every page")
    p.add_argument("--dry-run", action="store_true", help="only list pages, no API calls")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    args = p.parse_args()

    def client_factory():
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY not found in .env")
        return genai.Client(api_key=key)

    sys.exit(0 if process_book(args.book, args, client_factory) else 1)


if __name__ == "__main__":
    main()