"""
chunk_rag_data.py  -  RAG Step 3: split page text into small, metadata-rich chunks.

Reads : output/rag_data/rag_data.json     (from prepare_rag_data.py)
Writes: output/rag_data/chunks.json

Rules:
  * Chunks NEVER cross a page, so every chunk has an exact page number.
  * Chunks NEVER mix different section_types (definition, summary, activity,
    exercise, image_description), so retrieval can prioritize explanations
    over unrelated exercises.
  * Paragraphs, tables and image descriptions are kept whole when they fit.
  * Long paragraphs are split at sentence ends; long tables at row ends.
  * Consecutive chunks within the same section on a page overlap a little so
    a sentence cut at the boundary still appears complete in one chunk.
  * Metadata added to every chunk:
      chapter_title, section_type, class_level, image_category (plus legacy keys).

Usage (run from the project folder):
    python scripts/chunk_rag_data.py
    python scripts/chunk_rag_data.py --size 900 --overlap 150
    python scripts/chunk_rag_data.py --verify-only
"""

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAG_DIR = BASE_DIR / "output" / "rag_data"
INPUT_FILE = RAG_DIR / "rag_data.json"
OUTPUT_FILE = RAG_DIR / "chunks.json"
CHAPTERS_FILE = BASE_DIR / "output" / "metadata" / "chapters.json"

DEFAULT_SIZE = 900      # max characters per chunk
DEFAULT_OVERLAP = 150   # characters repeated between neighbouring chunks
MIN_ALNUM = 15          # tiny fragments below this are merged or dropped

SECTION_TYPES = (
    "definition",
    "summary",
    "activity",
    "exercise",
    "image_description",
)

# Lower number = higher retrieval priority for conceptual explanations
SECTION_PRIORITY = {
    "definition": 1,
    "summary": 2,
    "image_description": 3,
    "activity": 4,
    "exercise": 5,
}

HEADING_PATTERN = re.compile(
    r"^\s*(?:chapter|unit|lesson|module|അധ്യായം|യൂണിറ്റ്|പാഠം)\s*[:\-.]?\s*(\d+)\b(.*)$",
    re.IGNORECASE,
)
NUMBERED_CHAPTER_RE = re.compile(
    r"^\s*(\d{1,2})\s*[.\-–:]\s+([A-Z][A-Za-z0-9\s,'\-&()]{2,65})\s*$"
)
BOILERPLATE_HEADING_RE = re.compile(
    r"^(?:mathematics|maths|part\s*[12i]+|scert|kerala|standard\s*[ivx\d]+|"
    r"class\s*[ivx\d]+|contents|preface|foreword|syllabus|page\s*\d+|"
    r"fig\.?\s*\d+|table\s*\d+)$",
    re.IGNORECASE,
)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+")

# Section detection patterns (SCERT Kerala textbooks)
SUMMARY_HEADING_RE = re.compile(
    r"^(?:summary|what\s+we\s+have\s+discussed|points\s+to\s+remember|"
    r"things\s+to\s+remember|key\s+points|looking\s+back|let\s+us\s+recall|"
    r"let['’]?s\s+recall|at\s+a\s+glance|recap|സംഗ്രഹം)\b[:.\-–\s]*",
    re.IGNORECASE,
)
ACTIVITY_HEADING_RE = re.compile(
    r"^(?:activit(?:y|ies)|let['’]?s\s+do|let\s+us\s+do|try\s+th(?:is|ese)|"
    r"think\s+and\s+discuss|project(?:\s+work)?|classroom\s+activity|"
    r"group\s+activity|group\s+work|mental\s+maths|fun\s+time|game|"
    r"find\s+out|explore|hands[\s\-]on|പ്രവർത്തനം)\b[:.\-–\s]*",
    re.IGNORECASE,
)
EXERCISE_HEADING_RE = re.compile(
    r"^(?:exercises?|let['’]?s\s+practi[cs]e|let\s+us\s+practi[cs]e|"
    r"practi[cs]e\s*(?:questions|problems|time)?|worksheet|test\s+yourself|"
    r"questions|answer\s+the\s+following|solve\s+the\s+following|"
    r"review\s+exercises?|check\s+your\s+progress|assignment|homework|"
    r"problems?\s+to\s+solve|more\s+questions|അഭ്യാസം)\b[:.\-–\s]*",
    re.IGNORECASE,
)
DEFINITION_HEADING_RE = re.compile(
    r"^(?:definitions?|properties|property|theorems?|formulas?|rules?|"
    r"in\s+general|remember|note|important|concept|explanation|"
    r"worked\s+examples?|examples?|introduction|key\s+concept|നിർവചനം)\b[:.\-–\s]*",
    re.IGNORECASE,
)

QUESTION_LINE_RE = re.compile(
    r"^\s*(?:\d{1,2}[\.\)]|\([a-z0-9]{1,3}\)|[ivxlc]{1,4}\))\s+\S",
    re.IGNORECASE,
)
EXERCISE_VERBS_RE = re.compile(
    r"\b(?:find|calculate|compute|solve|draw|construct|write|fill\s+in|"
    r"match\s+the\s+following|choose\s+the\s+correct|tick|state\s+whether|"
    r"prove\s+that|show\s+that|simplify|evaluate|how\s+many|what\s+is\s+the)\b",
    re.IGNORECASE,
)
DEFINITION_CUES_RE = re.compile(
    r"\b(?:is\s+called|are\s+called|is\s+known\s+as|is\s+defined\s+as|"
    r"means|refers\s+to|in\s+general|therefore|property|properties|"
    r"theorem|formula|has\s+\w+\s+sides|all\s+sides\s+are\s+equal|"
    r"opposite\s+sides|equal\s+angles|right\s+angles?|perpendicular|"
    r"parallel|quadrilateral|polygon|triangle|fraction|numerator|denominator)\b",
    re.IGNORECASE,
)
SUMMARY_CUES_RE = re.compile(
    r"\b(?:we\s+have\s+seen|we\s+learned|we\s+studied|in\s+summary|"
    r"points\s+to\s+remember|to\s+sum\s+up)\b",
    re.IGNORECASE,
)


# ----------------------------------------------------------------------
# Splitting text into units no longer than `size`
# ----------------------------------------------------------------------
def hard_split(text, size):
    """Last resort: cut a very long piece at word boundaries."""
    words, parts, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > size:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        parts.append(cur)
    out = []
    for p in parts:
        out.extend(p[i:i + size] for i in range(0, len(p), size)) if len(p) > size else out.append(p)
    return out


def split_paragraph(par, size):
    """Break one oversized paragraph into pieces <= size."""
    if len(par) <= size:
        return [par]
    is_table = par.lstrip().startswith("Table:") or par.count("|") > 6
    pieces = par.split("\n") if is_table else SENTENCE_SPLIT.split(par)
    units = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        units.extend([piece] if len(piece) <= size else hard_split(piece, size))
    return units


def make_units(text, size):
    units = []
    for par in re.split(r"\n\s*\n", text):
        par = par.strip()
        if par:
            units.extend(split_paragraph(par, size))
    return units


# ----------------------------------------------------------------------
# Packing units into overlapping chunks
# ----------------------------------------------------------------------
def pack_units(units, size, overlap):
    """Greedy packing. The next chunk starts with the last few units of the previous one."""
    chunks, cur, cur_len, new_units = [], [], 0, 0

    def joined_len(items):
        return sum(len(x) for x in items) + 2 * max(len(items) - 1, 0)

    for u in units:
        extra = len(u) + (2 if cur else 0)
        if cur and cur_len + extra > size:
            if new_units:
                chunks.append("\n\n".join(cur))
            carry, carry_len = [], 0
            for x in reversed(cur):
                add = len(x) + (2 if carry else 0)
                if carry_len + add <= overlap:
                    carry.insert(0, x)
                    carry_len += add
                else:
                    break
            if carry and joined_len(carry) + 2 + len(u) > size:
                carry = []
            cur, new_units = carry, 0
            cur_len = joined_len(cur)
            extra = len(u) + (2 if cur else 0)
        cur.append(u)
        cur_len += extra
        new_units += 1
    if cur and new_units:
        chunks.append("\n\n".join(cur))
    return chunks


def chunk_page_text(text, size, overlap):
    chunks = pack_units(make_units(text, size), size, overlap)
    if len(chunks) >= 2 and len(chunks[-1]) < 60 and len(chunks[-2]) + len(chunks[-1]) + 2 <= size * 1.3:
        chunks[-2] = chunks[-2] + "\n\n" + chunks[-1]
        chunks.pop()
    return chunks


# ----------------------------------------------------------------------
# Chapter detection (chapters.json, page metadata, or real headings)
# ----------------------------------------------------------------------
def _is_section_heading(line):
    return bool(
        SUMMARY_HEADING_RE.match(line)
        or ACTIVITY_HEADING_RE.match(line)
        or EXERCISE_HEADING_RE.match(line)
        or DEFINITION_HEADING_RE.match(line)
    )


def find_headings(page_text):
    found = []
    for line in (page_text or "").split("\n")[:10]:
        s = line.strip()
        if not s or BOILERPLATE_HEADING_RE.match(s) or _is_section_heading(s):
            continue
        m = HEADING_PATTERN.match(s)
        if m:
            found.append(s[:80])
            continue
        m2 = NUMBERED_CHAPTER_RE.match(s)
        if m2 and not EXERCISE_VERBS_RE.search(m2.group(2)):
            found.append(s[:80])
    return found


def load_chapter_table():
    """{textbook: [chapter entries]} from chapters.json (made by extract_chapters.py)."""
    try:
        data = json.loads(CHAPTERS_FILE.read_text(encoding="utf-8"))
        return {b: v.get("chapters", []) for b, v in data.get("books", {}).items()}
    except (OSError, json.JSONDecodeError):
        return {}


def assign_chapters_from_table(pages, entries):
    """{page_id: (label, source, [start, end])} using the chapter page ranges."""
    result = {}
    for p in pages:
        n = p["page_number"]
        match = next((e for e in entries if e["start_page"] <= n <= e["end_page"]), None)
        if match:
            label = match.get("name") or f"Pages {match['start_page']}-{match['end_page']}"
            result[p["id"]] = (label, "chapters_file", [match["start_page"], match["end_page"]])
        else:
            pre = p.get("chapter_title")
            if pre and pre not in ("Front Matter", "General"):
                result[p["id"]] = (pre, "page_metadata", None)
            else:
                result[p["id"]] = (None, "not_in_chapter_table", None)
    return result


def assign_chapters(pages):
    """Fallback by heading text / page metadata. ONE textbook, sorted."""
    result, current = {}, None
    for p in pages:
        headings = find_headings(p.get("text", ""))
        if len(headings) >= 3:
            result[p["id"]] = (None, "contents_page", None)
            continue
        if headings:
            current = headings[0]
            result[p["id"]] = (current, "detected_heading", None)
        elif p.get("chapter_title") and p["chapter_title"] not in ("Front Matter", "General"):
            current = p["chapter_title"]
            result[p["id"]] = (current, "page_metadata", None)
        elif current:
            result[p["id"]] = (current, "carried_forward", None)
        else:
            result[p["id"]] = (None, "not_found", None)
    return result


# ----------------------------------------------------------------------
# Section classification & section-aware page splitting
# ----------------------------------------------------------------------
def classify_heading_line(line):
    """Return section_type if line begins with a known section heading, else None."""
    s = line.strip()
    if not s or len(s) > 90:
        return None
    if SUMMARY_HEADING_RE.match(s):
        return "summary"
    if ACTIVITY_HEADING_RE.match(s):
        return "activity"
    if EXERCISE_HEADING_RE.match(s):
        return "exercise"
    if DEFINITION_HEADING_RE.match(s):
        return "definition"
    return None


def classify_block_text(block_text, heading_hint=None):
    """
    Classify a text block into one of:
      'definition', 'summary', 'activity', 'exercise'
    """
    if heading_hint in ("definition", "summary", "activity", "exercise"):
        lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
        q_lines = sum(1 for ln in lines if QUESTION_LINE_RE.match(ln))
        if heading_hint == "definition" and q_lines >= 3 and block_text.count("?") >= 2:
            return "exercise"
        return heading_hint

    lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
    if not lines:
        return "definition"

    if SUMMARY_CUES_RE.search(block_text):
        return "summary"

    q_marks = block_text.count("?")
    q_lines = sum(1 for ln in lines if QUESTION_LINE_RE.match(ln))
    ex_verbs = len(EXERCISE_VERBS_RE.findall(block_text))
    def_cues = len(DEFINITION_CUES_RE.findall(block_text))

    if ACTIVITY_HEADING_RE.search(lines[0]):
        return "activity"
    if EXERCISE_HEADING_RE.search(lines[0]):
        return "exercise"
    if SUMMARY_HEADING_RE.search(lines[0]):
        return "summary"

    if (q_lines >= 2 and ex_verbs >= 1) or (q_marks >= 2 and def_cues == 0):
        return "exercise"
    if q_lines >= 1 and ex_verbs >= 2 and def_cues == 0:
        return "exercise"
    if def_cues >= 1:
        return "definition"
    if ex_verbs >= 1 and q_marks >= 1:
        return "exercise"
    return "definition"


def split_text_into_typed_sections(text, size):
    """
    Split page prose into typed sections so definitions, summaries, activities,
    and exercises are never mixed in the same chunk.
    """
    if not text or not text.strip():
        return []

    raw_sections = []
    cur_hint = None
    cur_lines = []

    def flush():
        nonlocal cur_lines
        body = "\n".join(cur_lines).strip()
        if body:
            raw_sections.append({
                "section_type": classify_block_text(body, heading_hint=cur_hint),
                "text": body,
            })
        cur_lines = []

    for line in text.splitlines():
        stripped = line.strip()
        detected = classify_heading_line(stripped)
        if detected is not None:
            flush()
            cur_hint = detected
            cur_lines = [stripped]
        else:
            if not stripped and cur_hint is None and cur_lines:
                flush()
            else:
                cur_lines.append(line)
    flush()

    merged = []
    for sec in raw_sections:
        if (
            merged
            and merged[-1]["section_type"] == sec["section_type"]
            and len(merged[-1]["text"]) + len(sec["text"]) + 2 <= size
        ):
            merged[-1]["text"] += "\n\n" + sec["text"]
        else:
            merged.append(sec)
    return merged


def infer_table_section_type(table_md, page_sections):
    lower = table_md.lower()
    if any(k in lower for k in ("fill in", "complete the table", "find the", "exercise")):
        return "exercise"
    if any(k in lower for k in ("activity", "observe", "measure", "record")):
        return "activity"
    if any(k in lower for k in ("formula", "summary", "properties", "property")):
        return "definition"
    if page_sections:
        counts = Counter(s["section_type"] for s in page_sections)
        return counts.most_common(1)[0][0]
    return "definition"


def infer_image_category(img):
    """Return image_category from captions metadata or infer a safe fallback."""
    cat = img.get("image_category")
    if cat and cat != "decorative":
        return cat
    text = f"{img.get('description', '')} {img.get('ocr_text', '')}".lower()
    if any(k in text for k in ("triangle", "square", "rectangle", "circle", "angle", "quadrilateral", "polygon", "parallel", "perpendicular")):
        return "geometry_diagram"
    if any(k in text for k in ("bar graph", "pie chart", "line graph", "pictograph", "histogram", "x-axis", "y-axis")):
        return "graph_or_chart"
    if "number line" in text:
        return "number_line"
    if any(k in text for k in ("equation", "solve", "step", "=")):
        return "equation_or_worked_example"
    return "mathematical_diagram"


def format_image_chunk_text(img):
    """Build self-contained text for an image_description chunk."""
    parts = []
    desc = (img.get("description") or "").strip()
    if desc:
        parts.append(f"Image on this page ({img.get('image_file', 'image')}): {desc}")

    geom = img.get("geometry_properties")
    if isinstance(geom, dict):
        geom_bits = []
        for label, key in (
            ("Shapes", "shapes"),
            ("Sides", "side_properties"),
            ("Angles", "angle_properties"),
            ("Markings", "markings"),
            ("Measurements", "measurements"),
            ("Symmetry/Divisions", "symmetry_or_divisions"),
        ):
            vals = geom.get(key)
            if vals:
                geom_bits.append(f"{label}: {', '.join(vals)}")
        if geom_bits:
            parts.append("Geometry properties: " + "; ".join(geom_bits))

    ocr = (img.get("ocr_text") or "").strip()
    if ocr:
        parts.append(f"Text visible in image: {ocr}")

    eqs = img.get("ocr_equations") or []
    if eqs:
        parts.append("Equations in image: " + "; ".join(eqs))

    return "\n".join(parts).strip()


def parse_class_level(p):
    val = p.get("class_level")
    if isinstance(val, int):
        return val
    raw = p.get("class")
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


# ----------------------------------------------------------------------
# Main chunking
# ----------------------------------------------------------------------
def alnum_count(text):
    return sum(ch.isalnum() for ch in text)


def _build_page_segments(p, size, overlap):
    """
    Build typed segments on a page:
    returns list of {"text": str, "section_type": str, "image_category": str|None,
                     "image_subcategory": str|None, "has_table": bool,
                     "has_image_description": bool, "image_files": list[str]}
    """
    segments = []
    page_text = (p.get("text") or "").strip()
    tables = p.get("tables") or []
    images = p.get("images") or []

    if page_text or tables or images:
        sections = split_text_into_typed_sections(page_text, size)
        for sec in sections:
            for piece in chunk_page_text(sec["text"], size, overlap):
                segments.append({
                    "text": piece,
                    "section_type": sec["section_type"],
                    "image_category": None,
                    "image_subcategory": None,
                    "has_table": False,
                    "has_image_description": False,
                    "image_files": [],
                })

        for tbl in tables:
            md = (tbl.get("markdown") or "").strip()
            if not md:
                continue
            tbl_text = f"Table:\n{md}"
            tbl_type = infer_table_section_type(md, sections)
            for piece in chunk_page_text(tbl_text, size, overlap):
                segments.append({
                    "text": piece,
                    "section_type": tbl_type,
                    "image_category": None,
                    "image_subcategory": None,
                    "has_table": True,
                    "has_image_description": False,
                    "image_files": [],
                })

        for img in images:
            if img.get("status") not in (None, "ok"):
                continue
            if img.get("excluded") or img.get("is_decorative") or img.get("image_category") == "decorative":
                continue
            img_text = format_image_chunk_text(img)
            if not img_text:
                continue
            img_cat = infer_image_category(img)
            img_subcat = (img.get("image_subcategory") or "").strip() or None
            img_file = img.get("image_file")
            for piece in chunk_page_text(img_text, size, overlap):
                segments.append({
                    "text": piece,
                    "section_type": "image_description",
                    "image_category": img_cat,
                    "image_subcategory": img_subcat,
                    "has_table": False,
                    "has_image_description": True,
                    "image_files": [img_file] if img_file else [],
                })
    else:
        # Fallback if a page record only provides combined_text
        combined = (p.get("combined_text") or "").strip()
        for sec in split_text_into_typed_sections(combined, size):
            for piece in chunk_page_text(sec["text"], size, overlap):
                segments.append({
                    "text": piece,
                    "section_type": sec["section_type"],
                    "image_category": None,
                    "image_subcategory": None,
                    "has_table": "Table:" in piece,
                    "has_image_description": "Image on this page" in piece,
                    "image_files": [],
                })

    return segments


def _filter_or_merge_tiny(segments, size):
    """Merge tiny fragments into an adjacent same-type segment when possible; drop noise."""
    kept = []
    dropped = 0
    for seg in segments:
        if alnum_count(seg["text"]) >= MIN_ALNUM:
            kept.append(seg)
            continue
        if (
            kept
            and kept[-1]["section_type"] == seg["section_type"]
            and kept[-1]["image_category"] == seg["image_category"]
            and len(kept[-1]["text"]) + len(seg["text"]) + 2 <= size * 1.3
        ):
            kept[-1]["text"] += "\n\n" + seg["text"]
            kept[-1]["has_table"] |= seg["has_table"]
            kept[-1]["has_image_description"] |= seg["has_image_description"]
            for f in seg["image_files"]:
                if f not in kept[-1]["image_files"]:
                    kept[-1]["image_files"].append(f)
        else:
            dropped += 1
    return kept, dropped


def build_chunks(data, size, overlap):
    pages = data.get("pages", [])
    by_book = {}
    for p in pages:
        by_book.setdefault(p["textbook"], []).append(p)

    chapter_table = load_chapter_table()
    if not chapter_table:
        print("(no chapters.json found - using page metadata / heading detection. "
              "Run extract_chapters.py to use PDF bookmarks.)")

    all_chunks, dropped = [], 0
    for book in sorted(by_book):
        book_pages = sorted(by_book[book], key=lambda p: p["page_number"])
        if chapter_table.get(book):
            chapters = assign_chapters_from_table(book_pages, chapter_table[book])
        else:
            chapters = assign_chapters(book_pages)

        for p in book_pages:
            raw_segments = _build_page_segments(p, size, overlap)
            kept, page_dropped = _filter_or_merge_tiny(raw_segments, size)
            dropped += page_dropped

            chapter, chapter_source, chapter_pages = chapters[p["id"]]
            class_level = parse_class_level(p)

            for idx, seg in enumerate(kept, start=1):
                sec_type = seg["section_type"]
                all_chunks.append({
                    "chunk_id": f"{p['id']}_c{idx:02d}",
                    "text": seg["text"],
                    "textbook": p["textbook"],
                    "class": p["class"],
                    "class_level": class_level,
                    "subject": p["subject"],
                    "chapter_title": chapter,
                    "chapter": chapter,
                    "chapter_source": chapter_source,
                    "chapter_pages": chapter_pages,
                    "section_type": sec_type,
                    "section_priority": SECTION_PRIORITY.get(sec_type, 99),
                    "image_category": seg["image_category"],
                    "image_subcategory": seg["image_subcategory"],
                    "page_number": p["page_number"],
                    "source_label": p["source_label"],
                    "chunk_index": idx,
                    "chunks_on_page": len(kept),
                    "has_table": seg["has_table"],
                    "has_image_description": seg["has_image_description"],
                    "image_files": seg["image_files"],
                    "char_count": len(seg["text"]),
                })
    return all_chunks, dropped


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------
def words_of(text):
    return set(re.findall(r"\w+", text.lower()))


def verify(size, overlap):
    print("\n=== Verifying chunks.json ===")
    try:
        chunks_data = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
        source = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"  [FAIL] cannot read files: {e}")
        return False

    chunks = chunks_data["chunks"]
    pages = source["pages"]
    ok = True
    if not chunks:
        print("  [FAIL] no chunks.")
        return False

    # 1. required metadata
    keys = ("chunk_id", "text", "textbook", "class", "subject", "section_type", "page_number", "source_label")
    bad = [c.get("chunk_id", "?") for c in chunks if any(c.get(k) in (None, "") for k in keys)]
    missing_meta_keys = [
        c.get("chunk_id", "?") for c in chunks
        if not all(k in c for k in ("chapter_title", "section_type", "class_level", "image_category"))
    ]
    bad_sec = [c.get("chunk_id", "?") for c in chunks if c.get("section_type") not in SECTION_TYPES]
    print(f"  [{'FAIL' if bad or missing_meta_keys else 'OK'}] metadata complete"
          + (f" - problems: {(bad or missing_meta_keys)[:5]}" if (bad or missing_meta_keys) else ""))
    print(f"  [{'FAIL' if bad_sec else 'OK'}] valid section_type values"
          + (f" - invalid: {bad_sec[:5]}" if bad_sec else ""))
    ok &= not bad and not missing_meta_keys and not bad_sec

    # 2. unique ids
    ids = [c["chunk_id"] for c in chunks]
    dup = len(ids) - len(set(ids))
    print(f"  [{'FAIL' if dup else 'OK'}] chunk ids unique" + (f" - {dup} duplicates" if dup else ""))
    ok &= not dup

    # 3. size limit
    too_big = [c["chunk_id"] for c in chunks if c["char_count"] > size * 1.3]
    print(f"  [{'FAIL' if too_big else 'OK'}] chunk sizes within limit (max {int(size * 1.3)} chars)"
          + (f" - too big: {too_big[:5]}" if too_big else ""))
    ok &= not too_big

    # 4. every page covered, and no words lost from text/tables
    by_page = {}
    for c in chunks:
        by_page.setdefault((c["textbook"], c["page_number"]), []).append(c)
    uncovered, lost = [], []
    for p in pages:
        key = (p["textbook"], p["page_number"])
        if key not in by_page:
            uncovered.append(p["id"])
            continue
        expected_parts = [p.get("text", "")]
        expected_parts.extend(t.get("markdown", "") for t in p.get("tables", []))
        for img in p.get("images", []):
            if img.get("status") in (None, "ok") and not img.get("excluded") and not img.get("is_decorative"):
                expected_parts.append(img.get("description", ""))
                expected_parts.append(img.get("ocr_text", ""))
        expected_text = " ".join(expected_parts).strip() or p.get("combined_text", "")
        missing = words_of(expected_text) - words_of(" ".join(c["text"] for c in by_page[key]))
        if missing:
            lost.append((p["id"], sorted(missing)[:5]))
    print(f"  [{'WARN' if uncovered else 'OK'}] every page has chunks"
          + (f" - uncovered pages: {uncovered[:5]}" if uncovered else ""))
    print(f"  [{'WARN' if lost else 'OK'}] no words lost from page content"
          + (f" - e.g. {lost[:3]}" if lost else ""))
    ok &= not lost

    # 5. per-book statistics
    print("\n  Textbook            chunks  avg-chars  min  max  chapters-found")
    for book in sorted({c["textbook"] for c in chunks}):
        bc = [c for c in chunks if c["textbook"] == book]
        sizes = [c["char_count"] for c in bc]
        chap = len({c["chapter_title"] for c in bc if c.get("chapter_title")})
        print(f"  {book:<18} {len(bc):>6}  {sum(sizes) // len(sizes):>9}  {min(sizes):>3}  {max(sizes):>3}  {chap:>8}")

    sec_counts = Counter(c["section_type"] for c in chunks)
    img_cat_counts = Counter(c["image_category"] for c in chunks if c.get("image_category"))
    print(f"\n  Section types   : {dict(sec_counts)}")
    if img_cat_counts:
        print(f"  Image categories: {dict(img_cat_counts)}")

    if not any(c.get("chapter_title") for c in chunks):
        print("\n  [NOTE] no chapter headings detected - 'chapter_title' is null. "
              "Check how chapters are titled in your PDFs.")

    # 6. sample
    multi = next((c for c in chunks if c["chunks_on_page"] > 1), chunks[0])
    print(f"\n  Sample chunk: {multi['chunk_id']} ({multi['source_label']}, "
          f"chapter: {multi['chapter_title']}, section: {multi['section_type']}, "
          f"class_level: {multi['class_level']})")
    print("  " + multi["text"][:300].replace("\n", "\n  "))
    print("\n  Result:", "PASSED" if ok else "PROBLEMS FOUND (see above)")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Split rag_data.json pages into metadata-enriched chunks")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="max characters per chunk")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="overlap in characters")
    parser.add_argument("--verify-only", action="store_true", help="only check the existing chunks.json")
    args = parser.parse_args()

    if args.overlap >= args.size // 2:
        print("Overlap must be smaller than half of the chunk size.")
        sys.exit(1)
    if args.verify_only:
        sys.exit(0 if verify(args.size, args.overlap) else 1)

    if not INPUT_FILE.exists():
        print(f"Not found: {INPUT_FILE}\nRun prepare_rag_data.py first.")
        sys.exit(1)
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {data.get('total_pages', len(data['pages']))} pages from rag_data.json")

    chunks, dropped = build_chunks(data, args.size, args.overlap)
    section_counts = dict(Counter(c["section_type"] for c in chunks))
    image_cat_counts = dict(Counter(c["image_category"] for c in chunks if c.get("image_category")))

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {"chunk_size_chars": args.size, "overlap_chars": args.overlap},
        "total_chunks": len(chunks),
        "dropped_tiny_chunks": dropped,
        "section_type_counts": section_counts,
        "image_category_counts": image_cat_counts,
        "chunks": chunks,
    }
    tmp = OUTPUT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(OUTPUT_FILE)
    print(f"Saved {OUTPUT_FILE.relative_to(BASE_DIR).as_posix()}: {len(chunks)} chunks "
          f"(size {args.size}, overlap {args.overlap}, dropped {dropped} tiny)")

    verify(args.size, args.overlap)


if __name__ == "__main__":
    main()