"""
generate_embeddings.py  -  RAG Step 4: turn every chunk into an embedding vector.

Reads : output/rag_data/chunks.json
Writes: output/rag_data/embeddings.json

An embedding is a list of numbers that represents the MEANING of a text. Chunks and
questions with similar meaning get similar numbers, which is how search will work later.

Features
  * Resumable: chunks already embedded (same text, model and size) are skipped on re-runs.
  * Saves progress after every batch, so a crash or Ctrl+C loses almost nothing.
  * Retries automatically when Gemini is busy (503) or you hit a rate limit (429).
  * Ends with a small search test so you can see that similar meanings are found.

Usage (run from the project folder):
    python scripts/generate_embeddings.py --limit 20      # quick test on 20 chunks
    python scripts/generate_embeddings.py                 # all chunks
    python scripts/generate_embeddings.py --query "What is a triangle?"
    python scripts/generate_embeddings.py --list-models   # embedding models your key can use
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

BASE_DIR = Path(__file__).resolve().parent.parent
RAG_DIR = BASE_DIR / "output" / "rag_data"
CHUNKS_FILE = RAG_DIR / "chunks.json"
EMBED_FILE = RAG_DIR / "embeddings.json"

load_dotenv(BASE_DIR / ".env")
API_KEY = os.getenv("GEMINI_API_KEY")
# Documented embedding model. Override in .env with GEMINI_EMBED_MODEL if Google replaces it.
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
DIMENSIONS = 768       # smaller than the default 3072: much less storage, still good quality
BATCH_SIZE = 50        # chunks per request
PAUSE_SECONDS = 1.0    # polite pause between requests (free-tier rate limits)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
class QuotaExhausted(RuntimeError):
    """Raised when the daily request quota is used up."""


def text_for_embedding(chunk, use_header=True):
    """Chunk text with a short context line, so 'Class 6 Maths' is part of its meaning."""
    if not use_header:
        return chunk["text"]
    header = f"Class {chunk['class']} {chunk['subject']}"
    chapter = chunk.get("chapter")
    if chapter and not chapter.startswith("Pages "):   # skip neutral page-range labels
        header += f" - {chapter}"
    return f"{header}\n{chunk['text']}"


def fingerprint(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def normalize(vec):
    """Scale to length 1 (needed when the model returns reduced dimensions)."""
    length = math.sqrt(sum(v * v for v in vec))
    return [v / length for v in vec] if length else vec


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def write_json_safely(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def make_client():
    if not API_KEY or API_KEY.startswith("paste_your"):
        print(f"ERROR: GEMINI_API_KEY not found in {BASE_DIR / '.env'}")
        sys.exit(1)
    return genai.Client(api_key=API_KEY)


def embed_texts(client, texts, task_type, retries=5):
    """Embed a list of texts. Retries when Gemini is busy or rate-limited."""
    for attempt in range(1, retries + 1):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=DIMENSIONS),
            )
            vectors = [normalize(list(e.values)) for e in result.embeddings]
            if len(vectors) != len(texts):
                raise RuntimeError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
            return vectors
        except errors.ServerError as e:
            wait = 2 ** attempt
            print(f"  Gemini busy ({e.code}). Retry {attempt}/{retries} in {wait}s...")
            time.sleep(wait)
        except errors.ClientError as e:
            if e.code == 429:
                msg = str(e).lower()
                if attempt == 1:
                    print(f"  Google says: {' '.join(str(e).split())[:400]}")
                if "perday" in msg or "per day" in msg or "daily" in msg:
                    raise QuotaExhausted(
                        "Your DAILY free quota for embeddings is used up. Waiting will not help "
                        "today. Run the same command again tomorrow (progress is saved), or "
                        "enable billing in Google AI Studio.")
                wait = 20 * attempt
                print(f"  Rate limit. Retry {attempt}/{retries} in {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Gemini stayed unavailable after several retries. Run again later "
                       "- finished chunks are saved and will be skipped.")


# ----------------------------------------------------------------------
# Main steps
# ----------------------------------------------------------------------
def load_store():
    if EMBED_FILE.exists():
        try:
            store = json.loads(EMBED_FILE.read_text(encoding="utf-8"))
            if store.get("model") == EMBED_MODEL and store.get("dimensions") == DIMENSIONS:
                return store
            print("Existing embeddings use a different model/size - starting fresh.")
        except (OSError, json.JSONDecodeError):
            print("Could not read the existing embeddings.json - starting fresh.")
    return {"model": EMBED_MODEL, "dimensions": DIMENSIONS, "items": {}}


def save_store(store):
    store["updated_at"] = datetime.now().isoformat(timespec="seconds")
    store["total_items"] = len(store["items"])
    write_json_safely(EMBED_FILE, store)


def run_embedding(client, limit, use_header):
    if not CHUNKS_FILE.exists():
        print(f"Not found: {CHUNKS_FILE}\nRun chunk_rag_data.py first.")
        sys.exit(1)
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))["chunks"]
    if limit:
        chunks = chunks[:limit]
    store = load_store()
    store["header_used"] = use_header

    todo = []
    for c in chunks:
        text = text_for_embedding(c, use_header)
        fp = fingerprint(text)
        old = store["items"].get(c["chunk_id"])
        if old and old["fingerprint"] == fp:
            continue
        todo.append((c["chunk_id"], text, fp))

    print(f"Model: {EMBED_MODEL} | dimensions: {DIMENSIONS}")
    print(f"{len(chunks)} chunks | {len(chunks) - len(todo)} already done | {len(todo)} to embed")
    if not todo:
        print("Nothing to do.")
        return

    start = time.time()
    try:
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i:i + BATCH_SIZE]
            vectors = embed_texts(client, [t for _, t, _ in batch], "RETRIEVAL_DOCUMENT")
            for (cid, _, fp), vec in zip(batch, vectors):
                store["items"][cid] = {"fingerprint": fp, "embedding": vec}
            save_store(store)
            done = min(i + BATCH_SIZE, len(todo))
            elapsed = time.time() - start
            eta = elapsed / done * (len(todo) - done)
            print(f"  embedded {done}/{len(todo)}  (about {eta:.0f}s left)")
            time.sleep(PAUSE_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped by you - progress saved. Run again to continue.")
        save_store(store)
        sys.exit(130)
    print(f"Saved {EMBED_FILE.relative_to(BASE_DIR).as_posix()} ({len(store['items'])} embeddings)")


def verify_and_test(client, query):
    print("\n=== Verifying embeddings.json ===")
    store = json.loads(EMBED_FILE.read_text(encoding="utf-8"))
    chunks = {c["chunk_id"]: c for c in
              json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))["chunks"]}
    items = store["items"]
    ok = True

    dims = {len(v["embedding"]) for v in items.values()}
    norms_ok = all(abs(math.sqrt(dot(v["embedding"], v["embedding"])) - 1) < 0.01
                   for v in list(items.values())[:200])
    bad = any(math.isnan(x) for v in list(items.values())[:200] for x in v["embedding"])
    unknown = [k for k in items if k not in chunks]
    print(f"  [{'OK' if dims == {DIMENSIONS} else 'FAIL'}] vector size: {sorted(dims)}")
    print(f"  [{'OK' if norms_ok and not bad else 'FAIL'}] vectors valid (length 1, no NaN)")
    print(f"  [{'OK' if not unknown else 'WARN'}] every embedding matches a chunk"
          + (f" - unknown ids: {unknown[:3]}" if unknown else ""))
    ok = dims == {DIMENSIONS} and norms_ok and not bad
    print(f"  Embedded {len(items)} of {len(chunks)} chunks in chunks.json")

    # Small search test: embed a question and find the closest chunks
    print(f"\n=== Search test ===\n  Question: {query}")
    qvec = embed_texts(client, [query], "RETRIEVAL_QUERY")[0]
    scored = sorted(((dot(qvec, v["embedding"]), cid) for cid, v in items.items() if cid in chunks),
                    reverse=True)[:3]
    for rank, (score, cid) in enumerate(scored, start=1):
        c = chunks[cid]
        snippet = " ".join(c["text"].split())[:160]
        print(f"  {rank}. score {score:.3f} | {c['source_label']} | chapter: {c['chapter']}\n     {snippet}")
    print("\n  Result:", "PASSED" if ok else "PROBLEMS FOUND")


def list_embedding_models(client):
    print("Embedding models your API key can use:")
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if any("embed" in a.lower() for a in actions):
            print("  ", m.name.replace("models/", ""))


def main():
    global BATCH_SIZE, PAUSE_SECONDS
    parser = argparse.ArgumentParser(description="Create embeddings for all chunks")
    parser.add_argument("--limit", type=int, default=0, help="only the first N chunks (testing)")
    parser.add_argument("--no-header", action="store_true", help="embed the plain chunk text only")
    parser.add_argument("--query", default="What are the shapes circle, square and triangle?",
                        help="question used for the search test at the end")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="chunks per request (try 10 if you hit per-minute limits)")
    parser.add_argument("--pause", type=float, default=PAUSE_SECONDS,
                        help="seconds to wait between requests (try 5)")
    args = parser.parse_args()
    BATCH_SIZE, PAUSE_SECONDS = args.batch_size, args.pause

    client = make_client()
    if args.list_models:
        list_embedding_models(client)
        return
    try:
        run_embedding(client, args.limit, not args.no_header)
        if EMBED_FILE.exists():
            verify_and_test(client, args.query)
    except QuotaExhausted as e:
        print(f"\nSTOPPED: {e}")
        sys.exit(2)
    except Exception as e:
        print(f"\nFAILED: {type(e).__name__}: {e}")
        print("Tip: run  python scripts/generate_embeddings.py --list-models  to check the model name,")
        print("     and set GEMINI_EMBED_MODEL in .env if needed.")
        sys.exit(1)


if __name__ == "__main__":
    main()