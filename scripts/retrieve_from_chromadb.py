import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent
RAG_DIR = BASE_DIR / "output" / "rag_data"
EMBED_FILE = RAG_DIR / "embeddings.json"
CACHE_FILE = RAG_DIR / "query_cache.json"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "textbook_chunks"

DEFAULT_TOP_K = 5
WEAK_DISTANCE = 0.5   

CLASS_PATTERNS = [
    re.compile(r"\b(?:class|std|standard|grade)\s*[-:]?\s*(\d{1,2})\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,2})\s*(?:st|nd|rd|th)\s*(?:class|std|standard|grade)\b", re.IGNORECASE),
]

try:  # Windows consoles: show Malayalam / special characters properly
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_collection = None

# ----------------------------------------------------------------------
# Database + settings
# ----------------------------------------------------------------------
def get_collection():
    global _collection
    if _collection is None:
        try:
            _collection = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION_NAME)
        except Exception as e:
            print(f"ChromaDB collection '{COLLECTION_NAME}' not found in {DB_PATH}.\n"
                  f"Run store_in_chromadb.py first. ({e})")
            sys.exit(1)
    return _collection

def embedding_settings():
    try:
        s = json.loads(EMBED_FILE.read_text(encoding="utf-8"))
        return s["model"], s["dimensions"]
    except (OSError, KeyError, json.JSONDecodeError):
        return "gemini-embedding-001", 768


def available_filters():
    """Classes and subjects that are really stored in the database."""
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    return (sorted({m["class"] for m in metas}, key=str),
            sorted({m["subject"] for m in metas}))


# ----------------------------------------------------------------------
# Question -> embedding (with cache and retries)
# ----------------------------------------------------------------------
def _cache_key(question, model, dims):
    text = " ".join(question.lower().split())
    return hashlib.sha1(f"{model}|{dims}|{text}".encode("utf-8")).hexdigest()


def _load_cache():
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def embed_question(question, retries=4):
    model, dims = embedding_settings()
    key = _cache_key(question, model, dims)
    cache = _load_cache()
    if key in cache:
        return cache[key]

    from dotenv import load_dotenv
    from google import genai
    from google.genai import errors, types
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(f"GEMINI_API_KEY not found in {BASE_DIR / '.env'}")
        sys.exit(1)
    client = genai.Client(api_key=api_key)

    for attempt in range(1, retries + 1):
        try:
            resp = client.models.embed_content(
                model=model, contents=question,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY",
                                                output_dimensionality=dims))
            vec = [float(v) for v in resp.embeddings[0].values]
            norm = sum(v * v for v in vec) ** 0.5
            vec = [v / norm for v in vec] if norm else vec   # same scaling as stored chunks
            if len(vec) != dims:
                raise ValueError(f"question vector has {len(vec)} numbers, expected {dims}")
            cache[key] = vec
            CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
            return vec
        except errors.ServerError as e:
            wait = 2 ** attempt
            print(f"  Gemini busy ({e.code}). Retry {attempt}/{retries} in {wait}s...")
            time.sleep(wait)
        except errors.ClientError as e:
            if e.code == 429:
                raise RuntimeError(
                    "Embedding quota reached, so the question cannot be embedded right now. "
                    "Try again after the quota resets, or test offline with "
                    "--from-chunk <chunk_id>.")
            raise
    raise RuntimeError("Gemini is busy. Try again in a few minutes.")


# ----------------------------------------------------------------------
# Class detection and search
# ----------------------------------------------------------------------
def detect_class(question):
    for pattern in CLASS_PATTERNS:
        m = pattern.search(question)
        if m:
            return int(m.group(1))
    return None


def build_filter(class_no, subject):
    conditions = []
    if class_no is not None:
        conditions.append({"class": class_no})
    if subject:
        conditions.append({"subject": subject})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def search(vector, top_k=DEFAULT_TOP_K, class_no=None, subject=None):
    res = get_collection().query(
        query_embeddings=[vector], n_results=top_k, where=build_filter(class_no, subject),
        include=["documents", "metadatas", "distances"])
    return [{"id": i, "text": d, "metadata": m, "distance": dist}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0])]

def retrieve(question, top_k=DEFAULT_TOP_K, class_no=None, subject=None, auto_class=True):
    """Main function for step 7. Returns (hits, info)."""
    detected = detect_class(question) if (class_no is None and auto_class) else None
    used_class = class_no if class_no is not None else detected
    hits = search(embed_question(question), top_k, used_class, subject)
    return hits, {"class_filter": used_class, "class_auto_detected": detected is not None,
                  "subject_filter": subject}
# ----------------------------------------------------------------------
# Checks and display
# ----------------------------------------------------------------------
def check_hits(hits, class_no, subject):
    """Verify results belong to the requested class / subject. Returns list of problems."""
    problems = []
    for h in hits:
        m = h["metadata"]
        if class_no is not None and m["class"] != class_no:
            problems.append(f"{h['id']} is class {m['class']}, expected {class_no}")
        if subject and m["subject"].lower() != subject.lower():
            problems.append(f"{h['id']} is subject {m['subject']}, expected {subject}")
    return problems

def show(question, hits, info, full):
    print(f"\nQuestion: {question}")
    flt = []
    if info["class_filter"] is not None:
        flt.append(f"class {info['class_filter']}" + (" (found in question)" if info["class_auto_detected"] else ""))
    if info["subject_filter"]:
        flt.append(f"subject {info['subject_filter']}")
    print("Filter  : " + (", ".join(flt) if flt else "none (searching all classes and subjects)"))

    if not hits:
        classes, subjects = available_filters()
        print("\nNo results. Stored classes:", ", ".join(map(str, classes)),
              "| subjects:", ", ".join(subjects))
        print("(A class can be missing if its chunks are not embedded/stored yet.)")
        return

    for rank, h in enumerate(hits, start=1):
        m, d = h["metadata"], h["distance"]
        weak = "  (weak match)" if d > WEAK_DISTANCE else ""
        print(f"\n#{rank}  {m['source_label']}  |  chapter: {m['chapter'] or '-'}  |  distance {d:.3f}{weak}")
        extras = []
        if m.get("has_table"):
            extras.append("contains a table")
        if m.get("image_files"):
            extras.append("images: " + m["image_files"])
        if extras:
            print("    [" + "; ".join(extras) + "]")
        body = h["text"] if full else " ".join(h["text"].split())[:300] + ("..." if len(h["text"]) > 300 else "")
        print("    " + body.replace("\n", "\n    "))

    # class / subject check
    problems = check_hits(hits, info["class_filter"], info["subject_filter"])
    spread = {}
    for h in hits:
        key = f"Class {h['metadata']['class']} {h['metadata']['subject']}"
        spread[key] = spread.get(key, 0) + 1
    print("\nCheck   : results come from -> " + ", ".join(f"{k} ({v})" for k, v in sorted(spread.items())))
    if problems:
        print("[FAIL] wrong class/subject in results:\n  " + "\n  ".join(problems))
    elif info["class_filter"] is not None or info["subject_filter"]:
        print("[OK] every result matches the requested class/subject")
    else:
        print("[NOTE] no class given, so results may mix classes. Add the class to your question "
              "(e.g. 'in class 6') or use --class 6.")

def answer_from_chunk(chunk_id, top_k, class_no, subject):
    """Offline test: use a stored chunk's own vector as the 'question'."""
    got = get_collection().get(ids=[chunk_id], include=["embeddings", "documents", "metadatas"])
    if not len(got["ids"]):
        print(f"Chunk '{chunk_id}' not found in the database.")
        sys.exit(1)
    question = " ".join(got["documents"][0].split())[:120]
    hits = search([float(x) for x in got["embeddings"][0]], top_k, class_no, subject)
    return question, hits, {"class_filter": class_no, "class_auto_detected": False, "subject_filter": subject}

def main():
    parser = argparse.ArgumentParser(description="Retrieve textbook chunks for a question")
    parser.add_argument("question", nargs="*", help="the student's question")
    parser.add_argument("--class", dest="class_no", type=int, help="only this class, e.g. 6")
    parser.add_argument("--subject", help="only this subject, e.g. Maths")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--full", action="store_true", help="show full chunk text")
    parser.add_argument("--no-auto-class", action="store_true", help="do not read the class from the question")
    parser.add_argument("--from-chunk", help="offline test using a stored chunk id as the query")
    args = parser.parse_args()

    if args.from_chunk:
        q, hits, info = answer_from_chunk(args.from_chunk, args.top_k, args.class_no, args.subject)
        show(f"(stored chunk {args.from_chunk}) {q}", hits, info, args.full)
        return

    def ask(question):
        try:
            hits, info = retrieve(question, args.top_k, args.class_no, args.subject,
                                  auto_class=not args.no_auto_class)
        except RuntimeError as e:
            print(f"\nSTOPPED: {e}")
            return
        show(question, hits, info, args.full)

    if args.question:
        ask(" ".join(args.question))
    else:
        print("Type a question (empty line to quit).")
        while True:
            q = input("\nQuestion: ").strip()
            if not q:
                break
            ask(q)

if __name__ == "__main__":
    main()