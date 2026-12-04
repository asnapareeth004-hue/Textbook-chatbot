import argparse
import json
import logging
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageStat, UnidentifiedImageError

import torch
from transformers import BlipForConditionalGeneration, BlipProcessor

try:
    import pytesseract
    OCR_PACKAGE = True
except ImportError:
    OCR_PACKAGE = False
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "output"
IMAGE_DIR = OUT_DIR / "images"
DESC_DIR = OUT_DIR / "image_descriptions"
META_DIR = OUT_DIR / "metadata"
LAYOUT_DIR = OUT_DIR / "layout"

DESC_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"
PAGE_PATTERN = re.compile(r"page_(\d+)_img_(\d+)", re.IGNORECASE)
SAVE_EVERY = 10  

# ----------------------------------------------------------------------
# Logging: terminal + log file
# ----------------------------------------------------------------------
log = logging.getLogger("stage4")
log.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
_console = logging.StreamHandler(sys.stdout)
_console.setFormatter(_fmt)
_file = logging.FileHandler(DESC_DIR / "generate_descriptions.log", encoding="utf-8")
_file.setFormatter(_fmt)
log.addHandler(_console)
log.addHandler(_file)

# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def rel_path(path):
    try:
        return path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()

def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, OSError) as e:
        log.warning(f"Could not read {path.name}: {e}")
        return default

def write_json_safely(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)

def find_textbooks(selected):
    if not IMAGE_DIR.exists():
        log.error(f"Folder not found: {IMAGE_DIR}. Run extract_textbook.py first.")
        return []
    books = sorted(d.name for d in IMAGE_DIR.iterdir() if d.is_dir())
    if selected:
        match = [b for b in books if b.lower() == selected.lower()]
        if not match:
            log.error(f"Textbook '{selected}' not found. Available: {', '.join(books) or 'none'}")
        return match
    return books

def load_book_metadata(book):
    manifest = read_json(META_DIR / f"{book}_manifest.json")
    lookup = {}
    if not manifest:
        log.warning(f"{book}: no manifest found - page numbers will come from filenames only.")
        return lookup
    for page in manifest.get("pages", []):
        for img in page.get("images", []):
            lookup[img["file"]] = {
                "page": page["page"],
                "bbox": img.get("bbox_on_page"),
                "page_text_method": page.get("text_method"),
            }
    return lookup

def get_page_number(filename, meta):
    from_name = None
    m = PAGE_PATTERN.search(filename)
    if m:
        from_name = int(m.group(1))
    if meta and "page" in meta:
        if from_name is not None and from_name != meta["page"]:
            log.warning(f"{filename}: filename says page {from_name}, "
                        f"manifest says page {meta['page']}. Using manifest.")
        return meta["page"]
    return from_name

def get_image_position(book, page_no, meta):
    if not meta or not meta.get("bbox") or page_no is None:
        return None
    position = {"bbox": meta["bbox"], "page_width": None, "page_height": None}
    layout = read_json(LAYOUT_DIR / book / f"page_{page_no:03d}.json")
    if layout:
        position["page_width"] = layout.get("page_width")
        position["page_height"] = layout.get("page_height")
    return position

# ----------------------------------------------------------------------
# Model (captioning) and OCR
# ----------------------------------------------------------------------
def load_model(model_name):
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    log.info(f"Loading model '{model_name}' on {device.type.upper()} "
             f"(first run downloads about 1 GB)...")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    if use_cuda:
        log.info(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        log.info("No CUDA GPU found - running on CPU (slower but works).")
    return model, processor, device, dtype

def make_caption(model, processor, device, dtype, image):
    inputs = processor(images=image, return_tensors="pt")
    inputs["pixel_values"] = inputs["pixel_values"].to(device, dtype)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=50, num_beams=3)
    text = processor.decode(ids[0], skip_special_tokens=True).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith(".") else text + "."

def setup_ocr(enabled):
    if not enabled:
        return False
    if not OCR_PACKAGE:
        log.warning("pytesseract not installed - OCR text will be empty.")
        return False
    if shutil.which("tesseract") is None:
        win_path = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if win_path.exists():
            pytesseract.pytesseract.tesseract_cmd = str(win_path)
            return True
        log.warning("Tesseract program not found - OCR text will be empty.")
        return False
    return True

def read_text_in_image(image, lang):
    try:
        raw = pytesseract.image_to_string(image, lang=lang, config="--psm 11")
    except Exception as e:
        log.warning(f"OCR failed: {e}")
        return ""
    text = " ".join(raw.split())
    visible = text.replace(" ", "")
    alnum = sum(ch.isalnum() for ch in visible)
    if alnum < 3 or alnum / max(len(visible), 1) < 0.5:
        return ""
    return text

def open_image_safely(path):
    with Image.open(path) as probe:
        probe.verify()  # detects truncated / corrupted files
    with Image.open(path) as img:
        img.load()
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)  # transparent -> white
        return img.convert("RGB")


def is_blank(image):
    return max(ImageStat.Stat(image.convert("L")).stddev) < 2.0

# ----------------------------------------------------------------------
# Process one textbook
# ----------------------------------------------------------------------
def process_book(book, model_bundle, model_name, use_ocr, ocr_lang, force, limit):
    model, processor, device, dtype = model_bundle
    img_folder = IMAGE_DIR / book
    out_file = DESC_DIR / book / "captions.json"

    files = sorted(p for p in img_folder.iterdir() if p.is_file())
    if not files:
        log.warning(f"{book}: no images found, skipping.")
        return

    unsupported = [p for p in files if p.suffix.lower() not in SUPPORTED_EXT]
    for p in unsupported:
        log.warning(f"{book}: skipping unsupported file {p.name}")
    files = [p for p in files if p.suffix.lower() in SUPPORTED_EXT]

    # Existing results -> avoid duplicate work on re-runs
    old = read_json(out_file, default={}) or {}
    existing = {c["image_file"]: c for c in old.get("captions", []) if "image_file" in c}

    metadata = load_book_metadata(book)
    results = {}
    counts = {"new": 0, "reused": 0, "errors": 0, "blank": 0}
    total = len(files) if not limit else min(limit, len(files))
    log.info(f"=== {book}: {len(files)} images found ===")

    def save():
        ordered = [results[k] for k in sorted(results)]
        write_json_safely(out_file, {
            "textbook": book,
            "model": model_name,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "total_images": len(ordered),
            "captions": ordered,
        })

    try:
        for n, path in enumerate(files[:total], start=1):
            name = path.name
            old_rec = existing.get(name)

            # Keep human-reviewed captions forever; keep good captions unless --force
            if old_rec and (old_rec.get("reviewed") or
                            (old_rec.get("status") in ("ok", "blank") and not force)):
                results[name] = old_rec
                counts["reused"] += 1
                print(f"  [{n}/{total}] {name}  (already done)")
                continue

            meta = metadata.get(name)
            page_no = get_page_number(name, meta)
            record = {
                "textbook": book,
                "page_number": page_no,
                "image_file": name,
                "image_path": rel_path(path),
                "description": "",
                "ocr_text": "",
                "image_position": get_image_position(book, page_no, meta),
                "page_is_scanned": bool(meta and meta.get("page_text_method") == "ocr"),
                "status": "ok",
                "error": None,
                "model": model_name,
                "reviewed": False,
            }

            try:
                image = open_image_safely(path)
                record["image_size"] = [image.width, image.height]

                if is_blank(image):
                    record["status"] = "blank"
                    counts["blank"] += 1
                else:
                    record["description"] = make_caption(model, processor, device, dtype, image)
                    # Scanned pages were already OCR'd as full pages by extract_textbook.py,
                    # so we skip image-level OCR there to avoid duplicate work.
                    if use_ocr and not record["page_is_scanned"]:
                        record["ocr_text"] = read_text_in_image(image, ocr_lang)
                counts["new"] += 1
                print(f"  [{n}/{total}] {name}  ->  {record['description'] or '(blank image)'}")

            except (UnidentifiedImageError, OSError, SyntaxError) as e:
                record["status"] = "error"
                record["error"] = f"Corrupted or unsupported image: {e}"
                counts["errors"] += 1
                log.error(f"{book}/{name}: {record['error']}")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                record["status"] = "error"
                record["error"] = "GPU out of memory"
                counts["errors"] += 1
                log.error(f"{book}/{name}: GPU out of memory")
            except Exception as e:  # never let one image stop the whole run
                record["status"] = "error"
                record["error"] = f"{type(e).__name__}: {e}"
                counts["errors"] += 1
                log.error(f"{book}/{name}: {record['error']}")

            results[name] = record
            if n % SAVE_EVERY == 0:
                save()
    except KeyboardInterrupt:
        log.warning("Stopped by user - saving progress. Run again to continue.")
        save()
        raise
    save()
    log.info(f"{book} finished: {counts['new']} new, {counts['reused']} reused, "
             f"{counts['blank']} blank, {counts['errors']} errors -> {rel_path(out_file)}")
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Stage 4: describe extracted textbook images")
    parser.add_argument("--book", help="Textbook folder name, e.g. Class_1_Maths (default: all)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face BLIP model name")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate captions (human-reviewed ones are still kept)")
    parser.add_argument("--no-ocr", action="store_true", help="Skip OCR text inside images")
    parser.add_argument("--ocr-lang", default="eng", help="Tesseract language, e.g. eng or eng+mal")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N images per book")
    args = parser.parse_args()

    books = find_textbooks(args.book)
    if not books:
        sys.exit(1)

    use_ocr = setup_ocr(not args.no_ocr)
    try:
        model_bundle = load_model(args.model)
    except Exception as e:
        log.error(f"Could not load model: {e}")
        log.error("Check your internet connection (needed once) and that torch/transformers are installed.")
        sys.exit(1)

    try:
        for book in books:
            process_book(book, model_bundle, args.model, use_ocr, args.ocr_lang,
                         args.force, args.limit)
    except KeyboardInterrupt:
        sys.exit(130)
    log.info("All done.")

if __name__ == "__main__":
    main()