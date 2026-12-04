"""
store_in_chromadb.py  -  RAG Step 5: store chunks + embeddings + metadata in ChromaDB.

Reads : output/rag_data/chunks.json
        output/rag_data/embeddings.json
Writes: chroma_db/   (the vector database, in the project folder)
        collection name: textbook_chunks

A vector database stores each chunk's text together with its embedding and metadata
(class, subject, chapter, page...). Given a question's embedding it quickly finds the
chunks with the closest meaning, and can filter by metadata (e.g. only class 6).

Safe to re-run: records are "upserted" (added or updated, never duplicated).
Chunks that have no valid embedding yet (e.g. embedding quota used up) are skipped and
reported; run this script again after generate_embeddings.py has finished them.

Usage (run from the project folder):
    python scripts/store_in_chromadb.py
    python scripts/store_in_chromadb.py --reset          # delete the collection and rebuild
    python scripts/store_in_chromadb.py --verify-only
    python scripts/store_in_chromadb.py --query "What is a triangle?"   # uses the Gemini API
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent
RAG_DIR = BASE_DIR / "output" / "rag_data"
CHUNKS_FILE = RAG_DIR / "chunks.json"
EMBED_FILE = RAG_DIR / "embeddings.json"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "textbook_chunks"
UPSERT_BATCH = 200


# ----------------------------------------------------------------------
# Must match generate_embeddings.py, so we can tell if an embedding is out of date
# ----------------------------------------------------------------------
def text_for_embedding(chunk, use_header=True):
    if not use_header:
        return chunk["text"]
    header = f"Class {chunk['class']} {chunk['subject']}"
    chapter = chunk.get("chapter")
    if chapter and not chapter.startswith("Pages "):
        header += f" - {chapter}"
    return f"{header}\n{chunk['text']}"


def fingerprint(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------
# Build records
# ----------------------------------------------------------------------
def clean_metadata(chunk):
    """ChromaDB metadata may only hold str / int / float / bool - never None or lists."""
    cls = chunk["class"]
    meta = {
        "textbook": chunk["textbook"],
        "class": int(cls) if str(cls).isdigit() else str(cls),   # int so filters like {"class": 6} work
        "subject": str(chunk["subject"]),
        "page_number": int(chunk["page_number"]),
        "source_label": chunk["source_label"],
        "chunk_index": int(chunk["chunk_index"]),
        "chunks_on_page": int(chunk["chunks_on_page"]),
        "has_table": bool(chunk.get("has_table")),
        "has_image_description": bool(chunk.get("has_image_description")),
        "chapter": chunk.get("chapter") or "",
        "chapter_source": chunk.get("chapter_source") or "",
        "image_files": ",".join(chunk.get("image_files") or []),
    }
    pages = chunk.get("chapter_pages")
    if pages:
        meta["chapter_start_page"], meta["chapter_end_page"] = int(pages[0]), int(pages[1])
    return meta


def load_records():
    if not CHUNKS_FILE.exists() or not EMBED_FILE.exists():
        print("chunks.json or embeddings.json is missing. Run chunk_rag_data.py and "
              "generate_embeddings.py first.")
        sys.exit(1)
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))["chunks"]
    store = json.loads(EMBED_FILE.read_text(encoding="utf-8"))
    items = store.get("items", {})
    use_header = store.get("header_used", True)
    dims = store.get("dimensions")

    ready, missing, outdated = [], [], []
    for c in chunks:
        item = items.get(c["chunk_id"])
        if not item:
            missing.append(c["chunk_id"])
        elif item["fingerprint"] != fingerprint(text_for_embedding(c, use_header)):
            outdated.append(c["chunk_id"])   # text changed after embedding
        else:
            ready.append((c, item["embedding"]))
    return chunks, ready, missing, outdated, dims


def get_collection(reset):
    client = chromadb.PersistentClient(path=str(DB_PATH))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"Deleted existing collection '{COLLECTION_NAME}'.")
        except Exception:
            pass
    # cosine distance: 0 = identical meaning, larger = less similar
    return client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


# ----------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------
def store(reset):
    chunks, ready, missing, outdated, dims = load_records()
    collection = get_collection(reset)

    print(f"Chunks in chunks.json : {len(chunks)}")
    print(f"With valid embedding  : {len(ready)}")
    if missing:
        books = sorted({m.rsplit('_p', 1)[0] for m in missing})
        print(f"[WARN] {len(missing)} chunk(s) have no embedding yet (books: {', '.join(books)}). "
              f"Skipped - run generate_embeddings.py, then this script again.")
    if outdated:
        print(f"[WARN] {len(outdated)} chunk(s) changed after embedding. Skipped - "
              f"run generate_embeddings.py to refresh them.")
    if not ready:
        print("Nothing to store.")
        return

    for i in range(0, len(ready), UPSERT_BATCH):
        batch = ready[i:i + UPSERT_BATCH]
        collection.upsert(
            ids=[c["chunk_id"] for c, _ in batch],
            documents=[c["text"] for c, _ in batch],
            embeddings=[emb for _, emb in batch],
            metadatas=[clean_metadata(c) for c, _ in batch],
        )
        print(f"  stored {min(i + UPSERT_BATCH, len(ready))}/{len(ready)}")

    # Remove records that are no longer valid (chunk deleted, or its text changed)
    valid_ids = {c["chunk_id"] for c, _ in ready}
    stale = [i for i in collection.get(include=[])["ids"] if i not in valid_ids]
    if stale:
        collection.delete(ids=stale)
        print(f"Removed {len(stale)} stale record(s) from the database.")
    print(f"Database folder: {DB_PATH.relative_to(BASE_DIR).as_posix()}/")


# ----------------------------------------------------------------------
# Verify + retrieval test (offline: uses stored vectors, no Gemini call)
# ----------------------------------------------------------------------
def verify():
    print("\n=== Verifying ChromaDB ===")
    chunks, ready, missing, outdated, dims = load_records()
    try:
        collection = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION_NAME)
    except Exception as e:
        print(f"  [FAIL] collection '{COLLECTION_NAME}' not found: {e}")
        return False
    ok = True

    # 1. count and ids
    stored_ids = set(collection.get(include=[])["ids"])
    expected_ids = {c["chunk_id"] for c, _ in ready}
    count_ok = collection.count() == len(expected_ids) and stored_ids == expected_ids
    print(f"  [{'OK' if count_ok else 'FAIL'}] records in database: {collection.count()} "
          f"(expected {len(expected_ids)})")
    ok &= count_ok

    # 2. vector size
    sample = collection.get(limit=1, include=["embeddings"])
    dim = len(sample["embeddings"][0]) if len(sample["embeddings"]) else 0
    dim_ok = dim == dims
    print(f"  [{'OK' if dim_ok else 'FAIL'}] vector size: {dim} (embeddings.json says {dims})")
    ok &= dim_ok

    # 3. per-book counts
    print("\n  Textbook            in-db  chunks-total")
    for book in sorted({c["textbook"] for c in chunks}):
        in_db = len(collection.get(where={"textbook": book}, include=[])["ids"])
        total = sum(1 for c in chunks if c["textbook"] == book)
        flag = "" if in_db == total else "   <- not all embedded yet"
        print(f"  {book:<18} {in_db:>6} {total:>8}{flag}")

    # 4. retrieval test: a stored chunk used as the query must find itself first
    print("\n  Retrieval test (a stored chunk should find itself as the best match):")
    by_id = {c["chunk_id"]: (c, emb) for c, emb in ready}
    ids = sorted(by_id)
    probes = [ids[0], ids[len(ids) // 2], ids[-1]] if ids else []
    for pid in probes:
        c, emb = by_id[pid]
        res = collection.query(query_embeddings=[emb], n_results=3,
                               include=["documents", "metadatas", "distances"])
        top = res["ids"][0][0]
        passed = top == pid
        ok &= passed
        print(f"   [{'OK' if passed else 'FAIL'}] {pid} -> best match {top} "
              f"(distance {res['distances'][0][0]:.4f})")
        for rid, dist, meta in zip(res["ids"][0][1:], res["distances"][0][1:], res["metadatas"][0][1:]):
            print(f"        next: {rid}  distance {dist:.3f}  ({meta['source_label']})")

    # 5. metadata filter test
    if probes:
        c, emb = by_id[probes[0]]
        cls = clean_metadata(c)["class"]
        res = collection.query(query_embeddings=[emb], n_results=5, where={"class": cls},
                               include=["metadatas"])
        only = all(m["class"] == cls for m in res["metadatas"][0])
        ok &= only
        print(f"  [{'OK' if only else 'FAIL'}] filter class={cls} returns only class {cls} chunks")

    print("\n  Result:", "PASSED" if ok else "PROBLEMS FOUND (see above)")
    return ok


def query_with_gemini(question):
    """Optional: embed a real question with Gemini (uses 1 API request)."""
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types
    load_dotenv(BASE_DIR / ".env")
    store_info = json.loads(EMBED_FILE.read_text(encoding="utf-8"))
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.embed_content(
        model=store_info["model"], contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY",
                                        output_dimensionality=store_info["dimensions"]))
    vec = list(resp.embeddings[0].values)
    collection = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION_NAME)
    res = collection.query(query_embeddings=[vec], n_results=4,
                           include=["documents", "metadatas", "distances"])
    print(f"\nQuestion: {question}")
    for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
        print(f"\n#{rank} {meta['source_label']} | chapter: {meta['chapter'] or '-'} | distance {dist:.3f}")
        print("   " + " ".join(doc.split())[:250])


def main():
    parser = argparse.ArgumentParser(description="Store chunks and embeddings in ChromaDB")
    parser.add_argument("--reset", action="store_true", help="delete and rebuild the collection")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--query", help="test with a real question (uses the Gemini API)")
    args = parser.parse_args()

    if args.query:
        query_with_gemini(args.query)
        return
    if not args.verify_only:
        store(args.reset)
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()