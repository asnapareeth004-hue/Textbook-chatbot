"""
pdf_question.py

Interactive textbook Q&A pipeline:
1. Open a PDF file picker.
2. Prompt the user for a question (e.g., "Explain question 5 from page 106.").
3. Identify the requested printed textbook page number (and question number).
4. Map the printed textbook page number to the corresponding 0-based PDF page.
5. Extract the requested question text and any diagrams/images on that page.
6. Retrieve supporting textbook passages from ChromaDB.
7. Generate a step-by-step answer with citations.
"""

from __future__ import annotations
from dotenv import load_dotenv

import os
import re
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Any

import chromadb
import fitz  # PyMuPDF
import generate_answer
from google import genai
from google.genai import types
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHROMA_DB_DIR = str(BASE_DIR / "chroma_db")

CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION", "textbook_chunks"
)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K_PASSAGES = 5


@dataclass
class ExtractedPageContent:
    printed_page: int
    pdf_page_index: int  # 0-based index in PyMuPDF
    question_number: str | None
    page_text: str
    question_text: str
    page_image_bytes: bytes
    diagram_images: list[tuple[str, bytes]]  # (label, png_bytes)


# ---------------------------------------------------------------------------
# Step 1: Open a PDF file picker
# ---------------------------------------------------------------------------

def pick_pdf_file() -> Path:
    """Open a native file dialog to select a PDF file."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        file_path = filedialog.askopenfilename(
            title="Select Textbook PDF",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
        )
    finally:
        root.destroy()

    if not file_path:
        raise SystemExit("No PDF file selected.")
    return Path(file_path)


# ---------------------------------------------------------------------------
# Step 2 & 3: Ask question & identify printed textbook page number
# ---------------------------------------------------------------------------


def parse_printed_page_and_question(
    user_query: str,
) -> tuple[int | None, str | None]:
    """
    Extract the printed page number and optional question number.
    A page number is optional for general PDF questions.
    """

    page_match = re.search(
        r"\b(?:page|pg|p)\.?\s*(\d+)\b",
        user_query,
        flags=re.IGNORECASE,
    )

    printed_page = int(page_match.group(1)) if page_match else None

    question_match = re.search(
        r"\b(?:question|q|problem|exercise|ex)\.?\s*#?\s*(\d+(?:\.\d+|[a-z])?)\b",
        user_query,
        flags=re.IGNORECASE,
    )

    question_number = question_match.group(1) if question_match else None

    return printed_page, question_number


# ---------------------------------------------------------------------------
# Step 4: Find the corresponding PDF page
# ---------------------------------------------------------------------------

def _extract_edge_page_number(page: fitz.Page) -> int | None:
    """
    Look at the top and bottom 12% of a page for an isolated printed page number.
    """
    rect = page.rect
    blocks = page.get_text("blocks")
    header_limit = rect.height * 0.12
    footer_limit = rect.height * 0.88

    candidates: list[int] = []
    for x0, y0, x1, y1, text, *_ in blocks:
        if y1 <= header_limit or y0 >= footer_limit:
            cleaned = text.strip()
            # Match standalone numbers or "Page 106" / "- 106 -"
            match = re.fullmatch(
                r"(?:page\s*)?[-–—]?\s*(\d{1,4})\s*[-–—]?",
                cleaned,
                flags=re.IGNORECASE,
            )
            if match:
                candidates.append(int(match.group(1)))
    return candidates[0] if len(candidates) == 1 else None


def find_pdf_page_for_printed_page(doc: fitz.Document, printed_page: int) -> int:
    """
    Resolve a printed textbook page number to a 0-based PDF page index.
    Strategy:
      1. Match explicit PDF page labels if embedded in the document.
      2. Match isolated header/footer printed numbers directly.
      3. Infer the front-matter page offset (pdf_index - printed_page) by
         sampling pages and taking the modal offset.
      4. Fall back to (printed_page - 1) if clamped within document bounds.
    """
    # 1. Embedded PDF page labels
    for idx in range(len(doc)):
        label = doc[idx].get_label().strip()
        if label.isdigit() and int(label) == printed_page:
            return idx

    # 2 & 3. Header/footer inspection + offset inference
    offsets: list[int] = []
    sample_indices = range(len(doc))
    for idx in sample_indices:
        detected = _extract_edge_page_number(doc[idx])
        if detected is not None:
            if detected == printed_page:
                return idx
            offset = idx - detected
            if -20 <= offset <= 100:
                offsets.append(offset)

    if offsets:
        modal_offset = max(set(offsets), key=offsets.count)
        inferred_idx = printed_page + modal_offset
        if 0 <= inferred_idx < len(doc):
            return inferred_idx

    # 4. Fallback to 1-based page number
    fallback_idx = printed_page - 1
    if 0 <= fallback_idx < len(doc):
        return fallback_idx

    raise ValueError(
        f"Printed page {printed_page} could not be mapped within {len(doc)} PDF pages."
    )


# ---------------------------------------------------------------------------
# Step 5: Extract the requested question and any diagrams
# ---------------------------------------------------------------------------

def _isolate_question_text(page_text: str, question_number: str | None) -> str:
    """
    Attempt to slice out the specific question block from the page text.
    Returns the full page text if no clear boundary is found.
    """
    if not question_number:
        return page_text

    escaped_q = re.escape(question_number)
    start_pattern = re.compile(
        rf"(?m)^(?:\s*(?:Q(?:uestion)?\.?\s*)?{escaped_q}[\.\):]\s+)",
        flags=re.IGNORECASE,
    )
    start_match = start_pattern.search(page_text)
    if not start_match:
        return page_text

    rest = page_text[start_match.start():]
    # Stop at the next numbered question if the question number is numeric
    base_num = re.match(r"(\d+)", question_number)
    if base_num:
        next_num = int(base_num.group(1)) + 1
        end_pattern = re.compile(
            rf"(?m)^\s*(?:Q(?:uestion)?\.?\s*)?{next_num}[\.\):]\s+",
            flags=re.IGNORECASE,
        )
        end_match = end_pattern.search(rest, pos=1)
        if end_match:
            return rest[:end_match.start()].strip()

    return rest.strip()


def _extract_diagrams_from_page(
    doc: fitz.Document,
    page: fitz.Page,
    dpi: int = 200,
) -> list[tuple[str, bytes]]:
    """
    Extract embedded raster images and cluster vector drawings as PNG images.
    """
    diagrams: list[tuple[str, bytes]] = []
    seen_rects: list[fitz.Rect] = []

    # 1. Embedded raster images
    for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
        xref = img_info[0]
        rects = page.get_image_rects(xref)
        if rects:
            for r_idx, rect in enumerate(rects, start=1):
                if rect.width < 40 or rect.height < 40:
                    continue
                clip = rect + (-8, -8, 8, 8)
                pix = page.get_pixmap(dpi=dpi, clip=clip & page.rect)
                diagrams.append((f"Embedded Figure {img_idx}.{r_idx}", pix.tobytes("png")))
                seen_rects.append(rect)
        else:
            extracted = doc.extract_image(xref)
            if extracted and extracted.get("image"):
                diagrams.append((f"Embedded Image {img_idx}", extracted["image"]))

    # 2. Vector graphics / line-art diagrams (merged bounding boxes)
    drawings = page.get_drawings()
    drawing_rects = [
        d["rect"]
        for d in drawings
        if d.get("rect") and d["rect"].width > 10 and d["rect"].height > 10
    ]

    merged_clusters: list[fitz.Rect] = []
    for r in drawing_rects:
        expanded = r + (-15, -15, 15, 15)
        merged = False
        for i, cluster in enumerate(merged_clusters):
            if cluster.intersects(expanded):
                merged_clusters[i] = cluster | r
                merged = True
                break
        if not merged:
            merged_clusters.append(fitz.Rect(r))

    vec_idx = 0
    for cluster in merged_clusters:
        # Filter out tiny rules, borders, or full-page frames
        is_meaningful_size = cluster.width >= 60 and cluster.height >= 45
        is_not_page_border = (
            cluster.width < page.rect.width * 0.92
            or cluster.height < page.rect.height * 0.92
        )
        overlaps_raster = any(cluster.intersects(sr) for sr in seen_rects)
        if is_meaningful_size and is_not_page_border and not overlaps_raster:
            vec_idx += 1
            clip = (cluster + (-10, -10, 10, 10)) & page.rect
            pix = page.get_pixmap(dpi=dpi, clip=clip)
            diagrams.append((f"Vector Diagram {vec_idx}", pix.tobytes("png")))

    return diagrams


def extract_question_and_diagrams(
    doc: fitz.Document,
    printed_page: int,
    pdf_page_index: int,
    question_number: str | None,
) -> ExtractedPageContent:
    """Extract page text, isolated question text, full page render, and diagrams."""
    page = doc[pdf_page_index]
    page_text = page.get_text("text").strip()
    question_text = _isolate_question_text(page_text, question_number)

    page_pix = page.get_pixmap(dpi=180)
    page_image_bytes = page_pix.tobytes("png")
    diagram_images = _extract_diagrams_from_page(doc, page)

    return ExtractedPageContent(
        printed_page=printed_page,
        pdf_page_index=pdf_page_index,
        question_number=question_number,
        page_text=page_text,
        question_text=question_text,
        page_image_bytes=page_image_bytes,
        diagram_images=diagram_images,
    )


# ---------------------------------------------------------------------------
# Step 6: Retrieve supporting textbook passages from ChromaDB
# ---------------------------------------------------------------------------

def retrieve_supporting_passages(
    client,
    query_text: str,
    extracted_question: str,
    db_dir: str = CHROMA_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    n_results: int = TOP_K_PASSAGES,
) -> list[dict[str, Any]]:
    """
    Retrieve supporting passages using the same Gemini embedding model
    and dimensions used when the existing ChromaDB collection was created.
    """

    chroma_client = chromadb.PersistentClient(path=db_dir)

    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception as e:
        print(f"Could not open ChromaDB collection: {e}")
        return []

    if collection.count() == 0:
        return []

    combined_query = f"{query_text}\n\n{extracted_question[:1000]}".strip()

    # Reuse the Gemini embedding function from chat.py.
    # This produces the 768-dimensional embedding expected by ChromaDB.
    query_embedding = generate_answer.embed_query(client, combined_query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    passages: list[dict[str, Any]] = []

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]
    ids = (results.get("ids") or [[]])[0]

    for doc_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
        passages.append(
            {
                "id": doc_id,
                "text": doc_text,
                "metadata": meta or {},
                "distance": dist,
            }
        )

    return passages



# ---------------------------------------------------------------------------
# Step 7: Generate a step-by-step answer with citations
# ---------------------------------------------------------------------------

def _format_passages_for_prompt(passages: list[dict[str, Any]]) -> str:
    """Format retrieved ChromaDB passages with source identifiers for citation."""
    if not passages:
        return "No additional passages were found in ChromaDB."

    formatted: list[str] = []
    for idx, item in enumerate(passages, start=1):
        meta = item["metadata"]
        page_ref = meta.get("printed_page") or meta.get("page") or "unknown"
        section = meta.get("section") or meta.get("chapter") or ""
        source = meta.get("source") or "Textbook"
        header = f"[Passage {idx} | Source: {source}, Page: {page_ref}"
        if section:
            header += f", Section: {section}"
        header += f", ChunkID: {item['id']}]"
        formatted.append(f"{header}\n{item['text']}")
    return "\n\n---\n\n".join(formatted)

def generate_step_by_step_answer(
    client,
    user_query: str,
    pdf_path: Path,
    content: ExtractedPageContent,
    passages: list[dict[str, Any]],
) -> str:
    """
    Send the extracted question text, page/diagram images, and ChromaDB passages
    to Gemini to produce a cited step-by-step explanation.
    """
    

    passages_block = _format_passages_for_prompt(passages)
    diagram_note = (
        f"{len(content.diagram_images)} cropped diagram(s) + 1 full-page render attached."
        if content.diagram_images
        else "1 full-page render attached (no separate diagram crops detected)."
    )

    prompt = f"""You are a precise textbook tutor. Answer the student's question using ONLY the provided textbook page content, attached diagrams/page image, and retrieved textbook passages.

Student Question:
{user_query}

Target Location:
- File: {pdf_path.name}
- Printed Textbook Page: {content.printed_page}
- PDF Page Number (1-based): {content.pdf_page_index + 1}
- Question Identifier: {content.question_number or "Not specified"}
- Visual Context: {diagram_note}

Extracted Question / Target Page Text:
\"\"\"
{content.question_text}
\"\"\"

Full Target Page Text (for surrounding context):
\"\"\"
{content.page_text}
\"\"\"

Supporting Passages Retrieved from ChromaDB:
\"\"\"
{passages_block}
\"\"\"

Instructions:
1. Restate the exact question clearly (incorporating any labels, values, or relationships read from the attached diagram(s)/page image).
2. Provide a clear, numbered, step-by-step explanation and solution.
3. Cite your sources inline throughout the steps using formats such as [Printed p. {content.printed_page}, PDF p. {content.pdf_page_index + 1}], [Diagram: <label>], or [Passage <N>, Page <X>].
4. End with a "Citations" section listing all referenced pages, diagrams, and ChromaDB passages.
5. If any required information is illegible or missing, explicitly state what is missing rather than guessing.
"""

    parts: list[Any] = [
        prompt,
        types.Part.from_bytes(data=content.page_image_bytes, mime_type="image/png"),
    ]
    for label, img_bytes in content.diagram_images:
        parts.append(f"Diagram ({label}):")
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=parts,
    )
    return response.text or "No response generated."


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Open PDF file picker
    pdf_path = pick_pdf_file()
    print(f"Selected PDF: {pdf_path}")

    # 2. Ask user to enter a question
    user_query = input(
        "\nEnter your question (e.g., 'Explain question 5 from page 106'): "
    ).strip()
    if not user_query:
        raise SystemExit("Question cannot be empty.")

    # 3. Identify requested printed textbook page number
    printed_page, question_number = parse_printed_page_and_question(user_query)
    with fitz.open(pdf_path) as doc:
        if printed_page is not None:
            # PAGE-BASED QUESTION
            print(
                f"Identified printed page: {printed_page}"+ (f", question: {question_number}" if question_number else "")
                )
            pdf_page_index = find_pdf_page_for_printed_page(
            doc, printed_page
             )
            print(f"Mapped printed page {printed_page} -> "
            f"PDF page {pdf_page_index + 1}"
            )

            content = extract_question_and_diagrams(
            doc=doc,
            printed_page=printed_page,
            pdf_page_index=pdf_page_index,
            question_number=question_number,
            )
        else:
            # GENERAL QUESTION: Search the selected PDF text
            print("No page number detected. Searching the PDF...")
            matching_pages = []

            query_words = {word.lower()
            for word in re.findall(r"\b[a-zA-Z]{3,}\b", user_query)
            }

            for index, page in enumerate(doc):
                page_text = page.get_text("text").strip()

                if not page_text:
                    continue

                page_words = set(
                    word.lower()
                    for word in re.findall(r"\b[a-zA-Z]{3,}\b", page_text)
                    )

                score = len(query_words & page_words)

                if score > 0:
                    matching_pages.append((score, index, page_text))

            matching_pages.sort(reverse=True, key=lambda item: item[0])
            if not matching_pages:
                raise SystemExit(
                "No matching text found in this PDF. "
                "The relevant page may require OCR."
                )

        # Use the best-matching page
        _, pdf_page_index, _ = matching_pages[0]

        print(
            f"Best matching PDF page: {pdf_page_index + 1}"
        )

        content = extract_question_and_diagrams(
            doc=doc,
            printed_page=pdf_page_index + 1,
            pdf_page_index=pdf_page_index,
            question_number=None,
        )

    print(
        f"Extracted {len(content.diagram_images)} diagram(s) from page."
    )

    

    # 6. Retrieve supporting textbook passages from ChromaDB
    # 6. Create Gemini client
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit(
            f"GEMINI_API_KEY not found. Check your .env file: {BASE_DIR / '.env'}"
            )
    client = genai.Client(api_key=api_key)
    # 7. Retrieve supporting textbook passages from ChromaDB
    passages = retrieve_supporting_passages(
    client=client,
    query_text=user_query,
    extracted_question=content.question_text
    )
    print(f"Retrieved {len(passages)} supporting passage(s) from ChromaDB.")
   

    # 7. Generate step-by-step answer with citations
    print("\nGenerating step-by-step answer...\n")
    answer = generate_step_by_step_answer(
    client=client,
    user_query=user_query,
    pdf_path=pdf_path,
    content=content,
    passages=passages,
)
    print(answer)


if __name__ == "__main__":
    main()