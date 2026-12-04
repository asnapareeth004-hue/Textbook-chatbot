"""
ingest.py  -  add ANY documents to the chatbot, doing only the new work.

Put files in the  documents/  folder (sub-folders are fine), then run:

    python scripts/ingest.py

Supported: PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV, text (.txt), Markdown (.md)

What it does efficiently:
  * remembers every file (size, date, fingerprint) -> unchanged files cost nothing
  * a NEW file is read, split into chunks and embedded
  * a CHANGED file: only chunks whose text really changed are embedded again
  * a DELETED file: its chunks are removed, so the bot never answers from removed documents
  * progress is saved after every batch, so if the quota runs out you just run it again

Options:
    --status      show what is indexed, do nothing
    --ocr         read scanned / unreadable PDF pages with Gemini vision (uses API requests,
                  only for pages that have no usable text; results are saved, never repeated)
    --force       read every file again (e.g. after adding --ocr, or after an update of this script)
    --reset       delete the document index and start again

Install once for Word/PowerPoint/Excel files:   pip install python-docx python-pptx openpyxl
Privacy: chunks of your documents and your questions are sent to the Gemini API
(for embeddings, answers and optional OCR). Check Google's terms for your plan
before using confidential company documents.

Settings in .env (all optional): GEMINI_API_KEY, EMBED_MODEL, EMBED_DIMS, DOCS_COLLECTION,
GEMINI_VISION_MODEL, GEMINI_BACKUP_MODELS
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import chromadb
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DOCS_DIR = BASE_DIR / "textbooks"
OUT_DIR = BASE_DIR / "output" / "docs"
STATE_FILE = OUT_DIR / "state.json"
OCR_DIR = OUT_DIR / "ocr_cache"
DB_PATH = BASE_DIR / "chroma_db"

COLLECTION = os.getenv("DOCS_COLLECTION", "textbooks")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIMS = int(os.getenv("EMBED_DIMS", "768"))
VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")

CHUNK_SIZE = 1000        # characters per chunk
OVERLAP = 150            # characters shared between neighbouring chunks
MIN_CHUNK = 15
BATCH = 20               # chunks embedded per API request
SUPPORTED = {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md"}

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ----------------------------------------------------------------------
# State (what has been indexed)
# ----------------------------------------------------------------------
def load_state():
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=1), encoding="utf-8")


def sha1_of(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan(state):
    """Return (files, changed, removed). Cheap: compares size and modified time only."""
    DOCS_DIR.mkdir(exist_ok=True)
    files = {}
    for p in sorted(DOCS_DIR.rglob("*")):
        if (p.is_file() and p.suffix.lower() in SUPPORTED
                and not p.name.startswith(("~$", "."))):
            files[p.relative_to(DOCS_DIR).as_posix()] = p
    changed = []
    for name, p in files.items():
        st, stat = state.get(name), p.stat()
        if st and st.get("size") == stat.st_size and st.get("mtime") == stat.st_mtime_ns:
            continue
        changed.append(name)
    removed = [n for n in state if n not in files]
    return files, changed, removed


# ----------------------------------------------------------------------
# Reading files -> list of (location, text)
# ----------------------------------------------------------------------
def rows_to_text(rows):
    """Spreadsheet rows -> readable lines: 'Name: Ann; Salary: 5000'."""
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    header = rows[0]
    looks_like_header = len(rows) > 1 and all(c.strip() for c in header) and \
        not all(re.fullmatch(r"[\d.,\-]+", c.strip()) for c in header)
    if looks_like_header:
        lines = ["Columns: " + ", ".join(header)]
        for r in rows[1:]:
            lines.append("; ".join(f"{h}: {v}" for h, v in zip(header, r) if v.strip()))
        return "\n".join(lines)
    return "\n".join(" | ".join(r) for r in rows)


def read_text_file(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def extract_txt(path):
    return [("document", read_text_file(path))], []


def extract_md(path):
    segs, heading, buf = [], "start", []
    for line in read_text_file(path).splitlines():
        if line.startswith("#"):
            if "\n".join(buf).strip():
                segs.append((f"section: {heading}", "\n".join(buf)))
            heading, buf = line.lstrip("# ").strip() or "section", [line]
        else:
            buf.append(line)
    if "\n".join(buf).strip():
        segs.append((f"section: {heading}", "\n".join(buf)))
    return segs, []


def extract_csv(path):
    text = read_text_file(path)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [[c for c in row] for row in csv.reader(text.splitlines(), dialect)]
    return [("rows", rows_to_text(rows))], []


def extract_xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    segs = []
    for ws in wb.worksheets:
        rows = [[("" if c is None else str(c)).strip() for c in row]
                for row in ws.iter_rows(values_only=True)]
        text = rows_to_text(rows)
        if text:
            segs.append((f"sheet {ws.title}", text))
    wb.close()
    return segs, []


def extract_docx(path):
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(str(path))
    segs, heading, buf = [], "start", []

    def flush():
        text = "\n\n".join(b for b in buf if b.strip())
        if text.strip():
            segs.append((f"section: {heading}", text))
        buf.clear()

    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, d)
            t = para.text.strip()
            if not t:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            if style.lower().startswith(("heading", "title")):
                flush()
                heading = t
            buf.append(t)
        elif tag == "tbl":
            table = Table(child, d)
            rows = [" | ".join(c.text.strip().replace("\n", " ") for c in r.cells)
                    for r in table.rows]
            buf.append("\n".join(rows))
    flush()
    return segs, []


def extract_pptx(path):
    from pptx import Presentation
    segs = []
    for n, slide in enumerate(Presentation(str(path)).slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False) and shape.has_table:
                parts.append("\n".join(" | ".join(c.text.strip() for c in r.cells)
                                       for r in shape.table.rows))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
            parts.append("Notes: " + slide.notes_slide.notes_text_frame.text.strip())
        if parts:
            segs.append((f"slide {n}", "\n\n".join(parts)))
    return segs, []


UNREADABLE_CHARS = re.compile(r"[\ue000-\uf8ff\ufffd]")      # private-use / replacement characters
# Broken maths/symbol fonts produce tokens that MIX digits with accented letters ("2ù", "ÿ5").
# Real text in any language almost never does that, so this is safe for French, German, etc.
_ACCENT = "\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f"
MIXED_TOKEN = re.compile(rf"[0-9][{_ACCENT}]|[{_ACCENT}][0-9]")


def looks_garbled(text):
    if len(UNREADABLE_CHARS.findall(text)) >= 3:
        return True
    tokens = text.split()
    if len(tokens) >= 20:
        mixed = sum(1 for t in tokens if MIXED_TOKEN.search(t))
        if mixed >= 5 and mixed / len(tokens) >= 0.05:
            return True
    return False


def page_needs_ocr(text, page):
    if looks_garbled(text):
        return True                                           # broken fonts
    return len(text) < 30 and bool(page.get_images())        # scanned page (picture only)


OCR_PROMPT = ("Transcribe ALL the text on this page exactly as printed, in reading order. "
              "Write tables row by row with ' | ' between columns. Do not describe pictures, "
              "do not summarise, do not add comments. Output only the text.")


def models_to_try(primary):
    raw = os.getenv("GEMINI_BACKUP_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite")
    return [primary] + [m.strip() for m in raw.split(",") if m.strip() and m.strip() != primary]


def ocr_page(client, page, file_sha, page_no):
    """Read one page with Gemini vision. Results are saved so a page is never paid for twice."""
    from google.genai import errors, types
    cache = OCR_DIR / f"{file_sha[:12]}_p{page_no}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    png = page.get_pixmap(dpi=150).tobytes("png")
    for model in models_to_try(VISION_MODEL):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), OCR_PROMPT])
            text = (resp.text or "").strip()
            if text:
                OCR_DIR.mkdir(parents=True, exist_ok=True)
                cache.write_text(text, encoding="utf-8")
                return text
        except (errors.ServerError, errors.ClientError):
            continue
    return ""


def extract_pdf(path, ocr=False, client=None, file_sha=""):
    import pymupdf
    segs, need = [], []
    doc = pymupdf.open(str(path))
    for i, page in enumerate(doc, 1):
        text = page.get_text("text", sort=True).strip()
        if page_needs_ocr(text, page):
            if ocr and client is not None:
                text = ocr_page(client, page, file_sha, i) or text
            if looks_garbled(text):
                need.append(i)
                text = ""                       # never index unreadable text
            elif len(text) < 30 and page.get_images():
                need.append(i)
        if text.strip():
            segs.append((f"page {i}", text))
    doc.close()
    return segs, need


def extract(path, ocr, client, file_sha):
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path, ocr, client, file_sha)
    return {".docx": extract_docx, ".pptx": extract_pptx, ".xlsx": extract_xlsx,
            ".csv": extract_csv, ".txt": extract_txt, ".md": extract_md}[ext](path)


# ----------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------
def split_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
            continue
        for line in para.split("\n"):                       # long block: lines, then sentences
            line = line.strip()
            if not line:
                continue
            if len(line) <= size:
                units.append(line)
                continue
            for sent in re.split(r"(?<=[.!?])\s+", line):
                while len(sent) > size:
                    units.append(sent[:size])
                    sent = sent[size:]
                if sent.strip():
                    units.append(sent.strip())
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]            # start the overlap at a word boundary
            cur = f"{tail}\n{u}" if tail else u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return [c.strip() for c in chunks if len(c.strip()) >= MIN_CHUNK]


def make_chunks(name, segments):
    title = Path(name).stem.replace("_", " ").replace("-", " ")
    chunks, seen = [], set()
    for location, text in segments:
        for part in split_text(text):
            cid = hashlib.sha1(f"{name}|{location}|{part}".encode("utf-8")).hexdigest()[:24]
            if cid in seen:
                continue
            seen.add(cid)
            chunks.append({
                "id": cid, "text": part,
                "embed_text": f"Document: {title} ({location})\n{part}",
                "metadata": {"source": name, "title": title, "location": location,
                             "doc_type": Path(name).suffix.lower().lstrip("."),
                             "chunk_index": len(chunks)},
            })
    return chunks


# ----------------------------------------------------------------------
# Embedding
# ----------------------------------------------------------------------
def normalize(vec):
    vec = [float(v) for v in vec]
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def embed_texts(client, texts, retries=5):
    from google.genai import errors, types
    for attempt in range(1, retries + 1):
        try:
            resp = client.models.embed_content(
                model=EMBED_MODEL, contents=texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT",
                                                output_dimensionality=EMBED_DIMS))
            vecs = [normalize(e.values) for e in resp.embeddings]
            if len(vecs) != len(texts) or any(len(v) != EMBED_DIMS for v in vecs):
                raise ValueError("unexpected embedding size from Gemini")
            return vecs
        except errors.ServerError:
            time.sleep(3 * attempt)
        except errors.ClientError as e:
            if e.code == 429:
                if attempt == retries:
                    raise RuntimeError("Embedding quota reached. Run the command again later; "
                                       "finished work is saved.")
                time.sleep(10 * attempt)
            else:
                raise
    raise RuntimeError("Gemini is busy. Run the command again in a few minutes.")


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def batches(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


# ----------------------------------------------------------------------
# Main work
# ----------------------------------------------------------------------
def ingest_all(client, ocr=False, quiet=False, force=False):
    """Index new/changed files, remove deleted ones. Returns a summary dict."""
    log = (lambda *a: None) if quiet else print
    state = load_state()
    files, changed, removed = scan(state)
    if force:
        changed = list(files)                              # re-read every file
    collection = get_collection()
    summary = {"new": 0, "updated": 0, "removed": 0, "embedded": 0, "reused": 0,
               "needs_ocr": {}, "error": None}

    for name in removed:                                   # deleted documents
        ids = state[name].get("ids", [])
        for b in batches(ids, 500):
            collection.delete(ids=b)
        del state[name]
        summary["removed"] += 1
        log(f"  removed: {name} ({len(ids)} chunks)")
    save_state(state)

    for name in changed:
        path = files[name]
        stat = path.stat()
        sha = sha1_of(path)
        old = state.get(name)
        if old and old.get("sha1") == sha and not force and not (ocr and old.get("pages_need_ocr")):
            old.update(size=stat.st_size, mtime=stat.st_mtime_ns)    # only the date changed
            save_state(state)
            continue

        log(f"\n{'updating' if old else 'new file'}: {name}")
        try:
            segments, need_ocr = extract(path, ocr, client, sha)
        except ImportError as e:
            log(f"  [skipped] missing library ({e}). Install: pip install python-docx python-pptx openpyxl")
            continue
        except Exception as e:
            log(f"  [skipped] could not read this file: {type(e).__name__}: {e}")
            continue

        chunks = make_chunks(name, segments)
        new_ids = {c["id"] for c in chunks}
        stale = [i for i in (old or {}).get("ids", []) if i not in new_ids]
        for b in batches(stale, 500):
            collection.delete(ids=b)

        existing = set()
        for b in batches(list(new_ids), 500):
            existing |= set(collection.get(ids=b, include=[])["ids"])
        todo = [c for c in chunks if c["id"] not in existing]
        log(f"  {len(chunks)} chunks: {len(todo)} to embed, {len(chunks) - len(todo)} already known")
        if need_ocr:
            summary["needs_ocr"][name] = need_ocr
            log(f"  [!] {len(need_ocr)} page(s) have no readable text (pages {need_ocr[:10]}"
                f"{'...' if len(need_ocr) > 10 else ''})" + ("" if ocr else ". Run with --ocr to read them."))
        if not chunks:
            log("  [!] no text found in this file")

        try:
            for b in batches(todo, BATCH):
                vecs = embed_texts(client, [c["embed_text"] for c in b])
                collection.upsert(ids=[c["id"] for c in b], embeddings=vecs,
                                  documents=[c["text"] for c in b],
                                  metadatas=[c["metadata"] for c in b])
                summary["embedded"] += len(b)
                log(f"  embedded {summary['embedded']} so far...")
        except RuntimeError as e:
            summary["error"] = str(e)
            log(f"\n  STOPPED: {e}")
            return summary                                 # nothing saved for this file: rerun resumes

        summary["reused"] += len(chunks) - len(todo)
        summary["updated" if old else "new"] += 1
        state[name] = {"sha1": sha, "size": stat.st_size, "mtime": stat.st_mtime_ns,
                       "ids": sorted(new_ids), "chunks": len(chunks),
                       "pages_need_ocr": need_ocr,
                       "indexed_at": datetime.now().isoformat(timespec="seconds")}
        save_state(state)
    return summary


def make_client():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit(f"GEMINI_API_KEY not found in {BASE_DIR / '.env'}")
    from google import genai
    return genai.Client(api_key=key)


def main():
    p = argparse.ArgumentParser(description="Add documents to the chatbot")
    p.add_argument("--status", action="store_true")
    p.add_argument("--ocr", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--reset", action="store_true")
    a = p.parse_args()

    if a.reset:
        try:
            chromadb.PersistentClient(path=str(DB_PATH)).delete_collection(COLLECTION)
        except Exception:
            pass
        STATE_FILE.unlink(missing_ok=True)
        print("Document index cleared. (Saved OCR results were kept.) Run ingest.py to index again.")
        return

    state = load_state()
    files, changed, removed = scan(state)
    if a.status:
        print(f"{'File':<45} {'state':<9} {'chunks':>6}  notes")
        for name in files:
            s = state.get(name)
            label = "NEW" if s is None else "CHANGED" if name in changed else "indexed"
            note = f"{len(s['pages_need_ocr'])} page(s) unreadable" if s and s.get("pages_need_ocr") else ""
            print(f"{name:<45} {label:<9} {s['chunks'] if s else '-':>6}  {note}")
        for name in removed:
            print(f"{name:<45} {'REMOVED':<9}")
        if not files:
            print(f"(no documents yet - put files in {DOCS_DIR})")
        return

    if not changed and not removed and not a.force:
        print("Everything is up to date." if files else f"No documents yet. Put files in {DOCS_DIR}")
        return
    s = ingest_all(make_client(), ocr=a.ocr, force=a.force)
    print(f"\nDone: {s['new']} new, {s['updated']} updated, {s['removed']} removed; "
          f"{s['embedded']} chunks embedded, {s['reused']} reused.")
    if s["error"]:
        print("Not finished: run the command again to continue.")


if __name__ == "__main__":
    main()