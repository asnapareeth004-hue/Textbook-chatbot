import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from google import genai
import pymupdf as fitz
import pdfplumber
import os
from dotenv import load_dotenv

try:
    import pytesseract
    from PIL import Image
    OCR_PACKAGES = True
except ImportError:
    OCR_PACKAGES = False

# ----------------------------------------------------------------------
# Folder setup
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
TEXTBOOK_DIR = BASE_DIR / "textbooks"
OUT_DIR = BASE_DIR / "output"

TEXT_DIR = OUT_DIR / "extracted_text"
IMAGE_DIR = OUT_DIR / "images"
TABLE_DIR = OUT_DIR / "tables"
LAYOUT_DIR = OUT_DIR / "layout"
RENDER_DIR = OUT_DIR / "page_renders"
META_DIR = OUT_DIR / "metadata"
DESC_DIR = OUT_DIR / "image_descriptions"  # filled in Milestone 4

for d in (TEXT_DIR, IMAGE_DIR, TABLE_DIR, LAYOUT_DIR, RENDER_DIR, META_DIR, DESC_DIR):
    d.mkdir(parents=True, exist_ok=True)

MIN_TEXT_CHARS = 30      # fewer characters than this => treat the page as scanned
MIN_IMAGE_SIZE = 60      # ignore images smaller than 60x60 px (bullets, lines)
VECTOR_DRAWING_LIMIT = 15  # many vector shapes + no bitmap => render page as image

def check_tesseract():
    if not OCR_PACKAGES:
        print("[warn] pytesseract / pillow not installed - OCR disabled.")
        return False
    if shutil.which("tesseract") is None:
        win_path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if win_path.exists():
            pytesseract.pytesseract.tesseract_cmd = str(win_path)
            return True
        print("[warn] Tesseract program not found - OCR disabled.")
        return False
    return True

def extract_page_text(page):
    return page.get_text("text", sort=True).strip()

def extract_page_images(doc, page, page_no, img_out_dir):
    saved = []
    seen_xrefs = set()

    for idx, img in enumerate(page.get_images(full=True), start=1):
        xref = img[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        try:
            pix = fitz.Pixmap(doc, xref)
            if img[1]:
                mask = fitz.Pixmap(doc, img[1])
                pix = fitz.Pixmap(pix, mask)
            if pix.colorspace is None or pix.colorspace != fitz.csRGB:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            if pix.width < MIN_IMAGE_SIZE or pix.height < MIN_IMAGE_SIZE:
                continue

            filename = f"page_{page_no:03d}_img_{idx:02d}.png"
            pix.save(img_out_dir / filename)

            rects = page.get_image_rects(xref)
            bbox = [round(v, 1) for v in rects[0]] if rects else None

            saved.append({
                "file": filename,
                "page": page_no,
                "width": pix.width,
                "height": pix.height,
                "bbox_on_page": bbox,   # [x0, y0, x1, y1]  used later to find captions
                "xref": xref,
            })
        except Exception as e:
            print(f"   [warn] page {page_no}: could not extract image xref {xref}: {e}")

    return saved

def extract_page_tables(plumber_page, page_no, table_out_dir):
    saved = []
    try:
        tables = plumber_page.extract_tables()
    except Exception as e:
        print(f"   [warn] page {page_no}: table extraction failed: {e}")
        return saved

    for t_idx, table in enumerate(tables, start=1):
        if not table or len(table) < 2:
            continue
        filename = f"page_{page_no:03d}_table_{t_idx:02d}.csv"
        with open(table_out_dir / filename, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(
                [[(c or "").replace("\n", " ") for c in row] for row in table]
            )
        saved.append({"file": filename, "page": page_no, "rows": len(table),
                      "cols": len(table[0])})
    return saved

def ocr_page(page, page_no, lang, dpi, render_out_dir):
    pix = page.get_pixmap(dpi=dpi)
    render_path = render_out_dir / f"page_{page_no:03d}.png"
    pix.save(render_path)
    text = pytesseract.image_to_string(Image.open(render_path), lang=lang)
    return text.strip(), render_path.name

def extract_layout(page):
    blocks = []
    for b in page.get_text("blocks", sort=True):
        x0, y0, x1, y1, content, block_no, block_type = b[:7]
        blocks.append({
            "type": "image" if block_type == 1 else "text",
            "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "text": content.strip() if block_type == 0 else "",
        })
    return {"page_width": page.rect.width, "page_height": page.rect.height,
            "blocks": blocks}

def process_pdf(pdf_path, lang, dpi, ocr_enabled):
    book = pdf_path.stem
    print(f"\n=== Processing: {pdf_path.name} ===")

    txt_dir = TEXT_DIR / book
    img_dir = IMAGE_DIR / book
    tbl_dir = TABLE_DIR / book
    lay_dir = LAYOUT_DIR / book
    ren_dir = RENDER_DIR / book
    for d in (txt_dir, img_dir, tbl_dir, lay_dir, ren_dir):
        d.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    manifest = {
        "book": book,
        "source_pdf": pdf_path.name,
        "total_pages": len(doc),
        "pdf_metadata": doc.metadata,
        "pages": [],
    }
    full_text_parts = []

    with pdfplumber.open(pdf_path) as plumber_pdf:
        for i, page in enumerate(doc):
            page_no = i + 1

            # ---- text (Milestone 2)
            text = extract_page_text(page)
            method = "digital"

            # ---- images (Milestone 2)
            images = extract_page_images(doc, page, page_no, img_dir)

            # ---- OCR for scanned pages (Milestone 3)
            render_file = None
            if len(text) < MIN_TEXT_CHARS:
                if ocr_enabled:
                    text, render_file = ocr_page(page, page_no, lang, dpi, ren_dir)
                    method = "ocr"
                else:
                    method = "needs_ocr"

            # ---- vector-only illustrations: keep a page render for BLIP later
            if not images and len(page.get_drawings()) > VECTOR_DRAWING_LIMIT:
                if render_file is None:
                    pix = page.get_pixmap(dpi=150)
                    render_file = f"page_{page_no:03d}.png"
                    pix.save(ren_dir / render_file)

            # ---- tables (Milestone 3)
            tables = extract_page_tables(plumber_pdf.pages[i], page_no, tbl_dir)

            # ---- layout (Milestone 3)
            layout = extract_layout(page)
            with open(lay_dir / f"page_{page_no:03d}.json", "w", encoding="utf-8") as f:
                json.dump(layout, f, ensure_ascii=False, indent=2)

            # ---- save text
            (txt_dir / f"page_{page_no:03d}.txt").write_text(text, encoding="utf-8")
            full_text_parts.append(f"\n\n===== PAGE {page_no} =====\n{text}")

            manifest["pages"].append({
                "page": page_no,
                "text_method": method,
                "text_chars": len(text),
                "text_file": f"page_{page_no:03d}.txt",
                "images": images,
                "tables": tables,
                "page_render": render_file,
            })

            print(f"  page {page_no:3d}: {method:9s} chars={len(text):5d} "
                  f"images={len(images)} tables={len(tables)}")

    (txt_dir / f"{book}_full.txt").write_text("".join(full_text_parts), encoding="utf-8")
    with open(META_DIR / f"{book}_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    n_img = sum(len(p["images"]) for p in manifest["pages"])
    n_tbl = sum(len(p["tables"]) for p in manifest["pages"])
    n_ocr = sum(1 for p in manifest["pages"] if p["text_method"] == "ocr")
    print(f"--- Done {book}: {len(doc)} pages | {n_img} images | "
          f"{n_tbl} tables | {n_ocr} OCR pages")
    doc.close()

def main():
    parser = argparse.ArgumentParser(description="Extract text, images, tables from textbooks")
    parser.add_argument("pdf", nargs="?", help="PDF file name inside textbooks/ (default: all)")
    parser.add_argument("--lang", default="eng",
                        help="Tesseract language, e.g. eng, mal, eng+mal (default: eng)")
    parser.add_argument("--dpi", type=int, default=300, help="OCR render DPI (default 300)")
    args = parser.parse_args()

    pdfs = [TEXTBOOK_DIR / args.pdf] if args.pdf else sorted(TEXTBOOK_DIR.glob("*.pdf"))
    pdfs = [p for p in pdfs if p.exists()]
    if not pdfs:
        print(f"No PDFs found in {TEXTBOOK_DIR}")
        sys.exit(1)

    ocr_enabled = check_tesseract()
    for pdf in pdfs:
        process_pdf(pdf, args.lang, args.dpi, ocr_enabled)

if __name__ == "__main__":
    main()