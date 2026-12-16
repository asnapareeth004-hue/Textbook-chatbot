# image_question.py
import argparse
import json
import mimetypes
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import tkinter as tk
from tkinter import filedialog

try:
    import chat
except ImportError:
    import generate_answer as chat

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
def pick_image():
    """Open a Windows file picker and return the selected image path."""
    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)

        selected = filedialog.askopenfilename(
            parent=root,
            title="Select a Maths Question Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp *.gif"),
                ("All files", "*.*")
            ]
        )
    finally:
        root.destroy()

    return selected or None

SUPPORTED_EXTS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024

VISION_EXTRACT_PROMPT = """Inspect this uploaded photo carefully and extract the student's question.

Return ONLY valid JSON with these exact keys:
{
  "question": "Exact transcribed question text. Preserve all mathematical symbols (+ - × ÷ = ≠ < > ≤ ≥ ² ³ √ π ° ∠ △), fractions (e.g. 3/4), equations, and numbers.",
  "diagram": "Detailed description of any diagram, figure, graph, geometric shape, vertex labels, measurements, or table shown in the image. Empty string if there is no diagram.",
  "search_query": "Short, clean search query with the core mathematical topic and keywords to retrieve relevant textbook passages.",
  "class_hint": null
}

Rules:
- If a class/grade/standard number (1 to 12) is visible in the image, set "class_hint" to that integer, otherwise null.
- Do not solve the question yet.
- Do not guess unclear text or measurements; mark illegible parts as [unclear].
- Output ONLY the JSON object."""

IMAGE_ANSWER_PROMPT = """ANSWER-TYPE GUIDE: {guide}

EXTRACTED QUESTION FROM IMAGE:
{question}

DIAGRAM / VISUAL DETAILS OBSERVED IN IMAGE:
{diagram}

DOCUMENT EXTRACTS:
{context}

INSTRUCTIONS:
- Look directly at the attached original image AND the document extracts above.
- Solve the question step by step, one operation per line, and end calculations with 'Answer: ...'.
- Use exact symbols and values visible in the uploaded image and supported by the extracts.
- Cite extracts with [1], [2], etc. ONLY where that extract supports the sentence.

ANSWER:"""


def _looks_like_valid_image(data, ext):
    if ext in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff")
    if ext == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if ext == ".gif":
        return data[:6] in (b"GIF87a", b"GIF89a")
    if ext == ".webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if ext == ".bmp":
        return data.startswith(b"BM")
    return True


# ----------------------------------------------------------------------
# A. Read the uploaded photo
# ----------------------------------------------------------------------
def read_image(image_path):
    """Validate an image file path and return (bytes, mime_type, Path)."""
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        allowed = ", ".join(sorted(SUPPORTED_EXTS))
        raise ValueError(f"Unsupported image format '{ext}'. Supported formats: {allowed}")

    data = path.read_bytes()
    if not data:
        raise ValueError(f"Image file is empty: {path}")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit: {path}")
    if not _looks_like_valid_image(data, ext):
        raise ValueError(f"File contents do not match a valid {ext} image: {path}")

    mime_type = SUPPORTED_EXTS.get(ext) or mimetypes.guess_type(str(path))[0] or "image/jpeg"
    return data, mime_type, path


def _call_gemini_vision(client, primary_model, prompt, image_bytes, mime_type,
                        system=None, temperature=0.0):
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    kwargs = {"temperature": temperature}
    if system:
        kwargs["system_instruction"] = system
    config = types.GenerateContentConfig(**kwargs)

    for model in chat.models_to_try(primary_model):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[prompt, image_part],
                config=config,
            )
            text = (resp.text or "").strip()
            if text:
                return text
        except (errors.ServerError, errors.ClientError) as e:
            if not chat._skippable(e):
                raise RuntimeError(f"Gemini Vision error: {e}")
    raise RuntimeError("Gemini Vision is busy or unavailable.")


def _parse_extracted_json(raw_text):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.I)
    match = re.search(r"\{.*\}", cleaned, re.S)
    candidate = match.group(0) if match else cleaned
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return {
            "question": raw_text.strip(),
            "diagram": "",
            "search_query": raw_text.strip()[:200],
            "class_hint": chat.detect_class(raw_text),
        }

    question = str(data.get("question") or "").strip()
    diagram = str(data.get("diagram") or "").strip()
    search_query = str(data.get("search_query") or question).strip()
    class_hint = data.get("class_hint")
    if isinstance(class_hint, str) and class_hint.strip().isdigit():
        class_hint = int(class_hint.strip())
    if not isinstance(class_hint, int) or not (1 <= class_hint <= 12):
        class_hint = chat.detect_class(question)

    return {
        "question": question,
        "diagram": diagram,
        "search_query": search_query or question,
        "class_hint": class_hint,
    }


# ----------------------------------------------------------------------
# B. Understand the question from the image
# ----------------------------------------------------------------------
def understand_image_question(client, image_bytes, mime_type, model=None):
    """Use Gemini Vision to extract the question, math symbols, and diagram details."""
    raw = _call_gemini_vision(
        client,
        model or chat.LLM_MODEL,
        VISION_EXTRACT_PROMPT,
        image_bytes,
        mime_type,
        temperature=0.0,
    )
    extracted = _parse_extracted_json(raw)
    if not extracted["question"]:
        raise RuntimeError("Could not read a question from the uploaded image.")
    return extracted


# ----------------------------------------------------------------------
# C. Retrieve relevant textbook information via existing RAG logic
# ----------------------------------------------------------------------
def retrieve_context(bot, extracted):
    """Query ChromaDB via Assistant.retrieve using the extracted question and diagram cues."""
    query = extracted["search_query"] or extracted["question"]
    if extracted["diagram"] and len(query.split()) < 10:
        query = f"{query} {extracted['diagram'][:120]}".strip()

    prev_filter = bot.class_filter
    if prev_filter is None and extracted.get("class_hint"):
        bot.class_filter = extracted["class_hint"]
    try:
        qtype, q_class, usable = bot.retrieve(query)
    finally:
        bot.class_filter = prev_filter

    detected_qtype = chat.question_type(extracted["question"])
    if detected_qtype != "general":
        qtype = detected_qtype
    return qtype, q_class, usable


# ----------------------------------------------------------------------
# D. Generate the step-by-step grounded answer
# ----------------------------------------------------------------------
def generate_image_answer(client, image_bytes, mime_type, extracted, qtype, usable,
                          strict=False, model=None):
    """Send original image + extracted question + retrieved passages to Gemini for final answer."""
    context_text = (
        chat.build_context(usable)
        if usable
        else "(No matching textbook passages were retrieved.)"
    )
    prompt = IMAGE_ANSWER_PROMPT.format(
        guide=chat.TYPE_GUIDE.get(qtype, chat.TYPE_GUIDE["general"]),
        question=extracted["question"],
        diagram=extracted["diagram"] or "(No diagram detected.)",
        context=context_text,
    )
    reply = _call_gemini_vision(
        client,
        model or chat.LLM_MODEL,
        prompt,
        image_bytes,
        mime_type,
        system=chat.system_prompt(strict),
        temperature=0.0,
    )
    if usable and hasattr(chat, "clean_invalid_citations"):
        reply = chat.clean_invalid_citations(reply, usable)
    return reply


def answer_image_question(client, bot, image_path, strict=False, debug=False):
    """Complete workflow: read photo -> understand question -> retrieve RAG -> generate answer."""
    image_bytes, mime_type, path = read_image(image_path)
    if debug:
        print(f"  [debug] image: {path} ({mime_type}, {len(image_bytes)} bytes)")

    extracted = understand_image_question(client, image_bytes, mime_type)
    print(f"\nExtracted question: {extracted['question']}")
    if extracted["diagram"]:
        print(f"Diagram details:    {extracted['diagram']}")

    if not bot.cols:
        print(chat.NO_DOCS)
        return {"extracted": extracted, "passages": [], "answer": chat.NO_DOCS}

    qtype, q_class, usable = retrieve_context(bot, extracted)
    if debug:
        print(f"  [debug] qtype={qtype}, class={q_class or 'all'}, passages={len(usable)}")

    if not usable and strict:
        msg = (
            f"I couldn't find that in the class {q_class} books."
            if q_class
            else "The textbook passages I found don't cover this."
        )
        print(f"\n{chat.NAME}: {msg}")
        return {"extracted": extracted, "qtype": qtype, "passages": [], "answer": msg}

    reply = generate_image_answer(
        client,
        image_bytes,
        mime_type,
        extracted,
        qtype,
        usable,
        strict=strict,
    )
    print(f"\n{chat.NAME}: {reply}")
    if usable:
        bot.sources_line(usable, reply)

    return {
        "extracted": extracted,
        "qtype": qtype,
        "class": q_class,
        "passages": usable,
        "answer": reply,
    }


def main():
    p = argparse.ArgumentParser(description="Ask a textbook question from an uploaded photo")
    p.add_argument("image", nargs="?", help="Path to question image (opens picker if omitted)")
    p.add_argument("--strict", action="store_true", help="Textbook only: never use general knowledge")
    p.add_argument("--collection", nargs="+", help="Search only these ChromaDB collections")
    p.add_argument("--debug", action="store_true", help="Show image and retrieval debug details")
    args = p.parse_args()

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit(f"GEMINI_API_KEY not found in {BASE_DIR / '.env'}")

    selected_path = args.image or pick_image()
    if not selected_path:
        print("No image selected.")
        return

    client = genai.Client(api_key=key)
    strict = args.strict or chat.STRICT_DEFAULT
    bot = chat.Assistant(
        client,
        use_llm=True,
        auto_update=False,
        collections=args.collection,
        debug=args.debug,
        strict=strict,
    )
    answer_image_question(client, bot, selected_path, strict=strict, debug=args.debug)


if __name__ == "__main__":
    main()