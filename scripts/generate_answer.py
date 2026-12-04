"""
chat.py  -  chat with your documents (company files, manuals, reports, notes, anything).

HYBRID: fast rules first, Gemini only when it adds value.
    "15 * 4", "(2+3)*4"             -> Python calculates it instantly
    "hi", "thanks", "bye"           -> short friendly reply
    a question asked before         -> saved answer (instant)
    "and the second one?", "why?"   -> ONE small Gemini call makes it a full question
    a question about the documents  -> search (embeddings + ChromaDB), then Gemini writes the
                                       answer from the best passages, streamed word by word
    nothing relevant found          -> a clear "not found" message (no guessing)
    Gemini busy / unavailable       -> shows the best passages instead

New documents: put files in the  documents/  folder. This chat notices them and reads them
before answering your next question (turn off with --no-auto-update).

Usage (from the project folder):
    python scripts/chat.py
    python scripts/chat.py --no-llm              # search only; never calls Gemini for answers
    python scripts/chat.py --collection documents   # search only this collection
In the chat:  /docs = list indexed documents   /update = read new files now
              /reset = forget the conversation   Enter = quit

.env (optional): GEMINI_API_KEY, GEMINI_LLM_MODEL (or GEMINI_MODEL), GEMINI_ROUTER_MODEL,
                 GEMINI_BACKUP_MODELS, ASSISTANT_NAME, MAX_DISTANCE
"""

import argparse
import ast
import hashlib
import json
import math
import operator
import os
import random
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import ingest                                    # same folder: reads new documents

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

LLM_MODEL = os.getenv("GEMINI_LLM_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
ROUTER_MODEL = os.getenv("GEMINI_ROUTER_MODEL", "gemini-3.5-flash-lite")
NAME = os.getenv("ASSISTANT_NAME", "Assistant")
# Only clearly unrelated passages are dropped here; Gemini decides if the rest really answers.
# Larger = accepts weaker matches. Run with --debug to see real distances for your documents.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.6"))
TOP_K = 8
HISTORY_MESSAGES = 8
EMBED_MODEL, EMBED_DIMS = ingest.EMBED_MODEL, ingest.EMBED_DIMS
DB_PATH = ingest.DB_PATH
CACHE_FILE = BASE_DIR / "output" / "docs" / "chat_cache.json"
QUERY_CACHE_FILE = BASE_DIR / "output" / "docs" / "query_cache.json"
CACHE_LIMIT = 500

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ----------------------------------------------------------------------
# 1. Python calculator (safe: no eval)
# ----------------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > 100 or abs(left) > 10 ** 6:
                raise ValueError("power too large")
            return left ** int(right)
        op = _OPS.get(type(node.op))
        if op is None:
            raise ValueError("unsupported")
        return op(left, right)
    raise ValueError("not arithmetic")


def format_number(v):
    return str(v.numerator) if v.denominator == 1 else f"{v} (= {float(v):.6g})"


def try_calculate(message):
    """Return a reply like '12 × 4 = 48' if the message is pure arithmetic, else None."""
    text = message.strip().lower()
    text = re.sub(r"^(what is|what's|whats|calculate|compute|solve|find|evaluate)\s+", "", text)
    text = text.rstrip("=? .!").strip()
    text = text.replace("×", "*").replace("÷", "/").replace("^", "**")
    text = re.sub(r"(?<=\d)\s*x\s*(?=[\d(])", "*", text)
    if not re.fullmatch(r"[\d\s.+\-*/%()]+", text):
        return None
    if not re.search(r"\d", text) or not re.search(r"[+\-*/%]", text.lstrip("+-")):
        return None
    try:
        value = _eval(ast.parse(text, mode="eval"))
    except ZeroDivisionError:
        return "That one can't be done: dividing by zero is not allowed."
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return None
    shown = " ".join(text.replace("**", "^").replace("*", "×").split())
    if "." in text:
        value_text = format_number(value) if value.denominator == 1 else f"{float(value):.10g}"
    elif value.denominator != 1 and shown.replace(" ", "") == str(value):
        value_text = f"{float(value):.6g}"
    else:
        value_text = format_number(value)
    return f"{shown} = {value_text}"


# ----------------------------------------------------------------------
# 2. Small talk without Gemini
# ----------------------------------------------------------------------
SMALL_TALK = [
    (re.compile(r"^(hi+|hello+|hey+|good (morning|afternoon|evening)|namaste)\b[\s!.?]*$", re.I),
     ["Hi there! What would you like to know about your documents?",
      "Hello! Ask me anything about the documents you've added.",
      "Hey! Ready when you are. What are you looking for?"]),
    (re.compile(r"^(thanks|thank you|thank u|thx|ok thanks|okay thanks)\b.*$", re.I),
     ["You're welcome! Ask me anything else whenever you like.",
      "Happy to help! What else can I look up?"]),
    (re.compile(r"^(bye|goodbye|see you|good night)\b.*$", re.I),
     ["Bye! Come back any time."]),
    (re.compile(r"^(ok|okay|fine|cool|nice|great|got it|understood)[\s!.]*$", re.I),
     ["Great! Anything else you'd like to find?",
      "Nice! Want to ask something else?"]),
]


def small_talk(message):
    for pattern, replies in SMALL_TALK:
        if pattern.match(message.strip()):
            return random.choice(replies)
    return None


# ----------------------------------------------------------------------
# 3. Searching the documents
# ----------------------------------------------------------------------
def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_json(path, data, limit=CACHE_LIMIT):
    while len(data) > limit:
        data.pop(next(iter(data)))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def embed_query(client, question, retries=4):
    """Question -> vector (RETRIEVAL_QUERY). Repeated questions come from a saved file."""
    key = hashlib.sha1(f"{EMBED_MODEL}|{EMBED_DIMS}|{' '.join(question.lower().split())}"
                       .encode("utf-8")).hexdigest()
    cache = load_json(QUERY_CACHE_FILE)
    if key in cache:
        return cache[key]
    for attempt in range(1, retries + 1):
        try:
            resp = client.models.embed_content(
                model=EMBED_MODEL, contents=question,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY",
                                                output_dimensionality=EMBED_DIMS))
            vec = [float(v) for v in resp.embeddings[0].values]
            norm = math.sqrt(sum(v * v for v in vec))
            vec = [v / norm for v in vec] if norm else vec
            cache[key] = vec
            save_json(QUERY_CACHE_FILE, cache, 1000)
            return vec
        except errors.ServerError:
            time.sleep(2 ** attempt)
        except errors.ClientError as e:
            if e.code == 429:
                raise RuntimeError("Embedding quota reached, so the question can't be searched "
                                   "right now. Please try again later.")
            raise
    raise RuntimeError("Gemini is busy. Please try again in a few minutes.")


def open_collections(names=None):
    chroma = chromadb.PersistentClient(path=str(DB_PATH))
    found = [getattr(c, "name", c) for c in chroma.list_collections()]
    use = [n for n in (names or found) if n in found]
    cols = [chroma.get_collection(n) for n in use]
    return [c for c in cols if c.count() > 0]


def label_of(h):
    m = h["metadata"]
    if m.get("source_label"):                        # older textbook collection
        return m["source_label"]
    loc = m.get("location")
    return f"{m.get('source', 'document')}" + (f", {loc}" if loc else "")


GARBLED = re.compile(r"[\ue000-\uf8ff\ufffd\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f]")


def unreadable(h):
    """Only the OLD textbook collection can hold garbled maths text; never judge new documents."""
    return "textbook" in h["metadata"] and len(GARBLED.findall(h["text"])) >= 6


def search(cols, vec, top_k=TOP_K, where=None):
    hits = []
    for col in cols:
        try:
            extra = {"where": where} if where else {}
            res = col.query(query_embeddings=[vec], n_results=min(top_k, col.count()),
                            include=["documents", "metadatas", "distances"], **extra)
        except Exception:                            # e.g. a collection with a different vector size
            continue
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                 res["metadatas"][0], res["distances"][0]):
            hits.append({"id": i, "text": d, "metadata": m, "distance": dist})
    hits.sort(key=lambda h: h["distance"])
    return hits[:top_k]


# ----------------------------------------------------------------------
# 4. Prompts and messages
# ----------------------------------------------------------------------
FOLLOW_PRONOUNS = re.compile(r"\b(it|its|that|this|these|those|them|they|more|again|another|"
                             r"simpler|elaborate|further)\b", re.I)
FOLLOW_OPENERS = re.compile(r"^(why|and|so|but|what about|how about|example|examples)\b", re.I)


def looks_like_followup(message):
    n = len(message.split())
    return (n <= 2 or bool(FOLLOW_PRONOUNS.search(message))
            or (n <= 6 and bool(FOLLOW_OPENERS.match(message.strip())))
            or (n <= 5 and bool(re.search(r"\bexamples?\b", message, re.I))))


def build_context(hits):
    return "\n\n".join(f"[{n}] ({label_of(h)})\n{h['text']}" for n, h in enumerate(hits, 1))


def show_passages(hits, intro):
    lines = [intro]
    for h in hits[:2]:
        text = re.sub(r"[ \t]+", " ", h["text"]).strip()          # keep line breaks (tables, rows)
        lines.append(f"\nFrom {label_of(h)}:\n{text[:500]}" + ("..." if len(text) > 500 else ""))
    reply = "\n".join(lines)
    print(reply)
    return reply


STYLE = """You are "{name}", a friendly, professional assistant who answers questions about the user's own documents.
Talk like a helpful colleague, not a robot:
- clear, natural language; short paragraphs, or a short list when it really helps
- never say things like "based on the provided context" or "according to the extracts"
- keep replies concise; do not repeat what you already said earlier in the chat
- you may end with one short, natural follow-up offer (not every time)"""

ANSWER_PROMPT = STYLE + """

Answer using the document extracts below whenever they help, and put a source number like [1] after those facts.
If the extracts do not fully answer the question, say so in one short sentence, then give a brief, simple
explanation from general knowledge, clearly marked "(general knowledge, not from your books)".
Keep it at school level. Never invent page numbers or quotes.

Document extracts:
{context}

Conversation so far:
{history}

User's question: {question}

Answer:"""

REWRITE_PROMPT = """Conversation so far:
{history}

New message from the user: {message}

Rewrite the new message as ONE complete question that makes sense on its own, replacing words
like "it", "that", "more", "why" using the conversation. Reply with only the question."""

NO_MATCH = ("I couldn't find that in your documents. Could you try asking it in a different way, "
            "or tell me which document it should be in?")
NO_DOCS = ("I don't have any documents yet. Put files in the 'documents' folder "
           "(PDF, Word, PowerPoint, Excel, CSV, text) and I'll read them automatically.")


# ----------------------------------------------------------------------
# 5. Gemini (fast fail-over: busy / limited model -> next model, no waiting)
# ----------------------------------------------------------------------
def models_to_try(primary):
    raw = os.getenv("GEMINI_BACKUP_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite")
    return [primary] + [m.strip() for m in raw.split(",") if m.strip() and m.strip() != primary]


def _skippable(e):
    return isinstance(e, errors.ServerError) or (
        isinstance(e, errors.ClientError) and e.code in (400, 404, 429))


def call_llm(client, primary, prompt):
    for model in models_to_try(primary):
        try:
            text = (client.models.generate_content(model=model, contents=prompt).text or "").strip()
            if text:
                return text
        except (errors.ServerError, errors.ClientError) as e:
            if not _skippable(e):
                raise RuntimeError(f"Gemini error: {e}")
    raise RuntimeError("Gemini is busy or unavailable.")


def stream_llm(client, primary, prompt):
    for model in models_to_try(primary):
        text = ""
        try:
            for part in client.models.generate_content_stream(model=model, contents=prompt):
                piece = part.text or ""
                print(piece, end="", flush=True)
                text += piece
            print()
            if text.strip():
                return text.strip()
        except (errors.ServerError, errors.ClientError) as e:
            if text:
                print()
                return text.strip()
            if not _skippable(e):
                raise RuntimeError(f"Gemini error: {e}")
    raise RuntimeError("Gemini is busy or unavailable.")


def cache_key(question, hits):
    q = " ".join(question.lower().split())
    ids = "|".join(f"{h['id']}:{hashlib.sha1(h['text'].encode('utf-8')).hexdigest()[:8]}" for h in hits)
    return hashlib.sha1(f"{q}|{ids}".encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# 6. The chat
# ----------------------------------------------------------------------
class Assistant:
    def __init__(self, client, use_llm=True, auto_update=True, collections=None, debug=False):
        self.client = client
        self.debug = debug
        self.use_llm = use_llm
        self.auto_update = auto_update
        self.collection_names = collections
        self.cols = open_collections(collections)
        self.history = []
        self.last_question = None
        self.class_filter = None
    def history_text(self):
        recent = self.history[-HISTORY_MESSAGES:]
        return "\n".join(f"{who}: {text}" for who, text in recent) or "(this is the start)"

    def finish(self, message, reply):
        self.history += [("User", message), ("Assistant", reply)]
        return reply

    def update_documents(self, announce=True):
        """Read new/changed/removed files, then reopen the database."""
        state = ingest.load_state()
        _, changed, removed = ingest.scan(state)
        if not changed and not removed:
            return False
        if announce:
            print(f"\n[Reading {len(changed)} new/changed and removing {len(removed)} deleted "
                  f"document(s)...]")
        summary = ingest.ingest_all(self.client, quiet=not announce)
        self.cols = open_collections(self.collection_names)
        if summary["error"]:
            print(f"[Update not finished: {summary['error']}]")
        elif announce:
            print("[Documents are up to date.]\n")
        return True

    def say(self, message):
        calc = try_calculate(message)                       # instant, no search, no Gemini
        if calc:
            print(calc)
            return self.finish(message, calc)
        talk = small_talk(message)
        if talk:
            print(talk)
            return self.finish(message, talk)

        if self.auto_update:
            self.update_documents()
        if not self.cols:
            print(NO_DOCS)
            return self.finish(message, NO_DOCS)

        question = message
        if self.history and looks_like_followup(message):
            question = self.rewrite(message)
        reply = self.answer_question(question, rewritten=(question != message))
        return self.finish(message, reply)

    def rewrite(self, message):
        fallback = f"{self.last_question} {message}" if self.last_question else message
        if not self.use_llm:
            return fallback
        try:
            out = call_llm(self.client, ROUTER_MODEL,
                           REWRITE_PROMPT.format(history=self.history_text(), message=message))
        except RuntimeError:
            return fallback
        line = out.strip().splitlines()[0].strip().strip("\"'") if out.strip() else ""
        return line[:300] or fallback

    def answer_question(self, question, rewritten):
        try:
            where = {"class": self.class_filter} if self.class_filter else None
            hits = search(self.cols, embed_query(self.client, question), where=where)
        except RuntimeError as e:
            print(e)
            return str(e)
        if self.debug:
            print("\n  [debug] closest passages: " + "; ".join(
                f"{h['distance']:.2f} {label_of(h)}" for h in hits[:5]) + f"  (cutoff {MAX_DISTANCE})")
        usable = [h for h in hits if h["distance"] <= MAX_DISTANCE and not unreadable(h)]
        if not usable:
            print(NO_MATCH)
            return NO_MATCH
        self.last_question = question

        if not self.use_llm:
            return show_passages(usable, "Here is what your documents say about that:")

        key = cache_key(question, usable)
        cache = load_json(CACHE_FILE)
        if not rewritten and key in cache:                  # saved answer: instant
            print(cache[key])
            return self.sources_line(usable, cache[key])

        prompt = ANSWER_PROMPT.format(name=NAME, context=build_context(usable),
                                      history=self.history_text(), question=question)
        try:
            reply = stream_llm(self.client, LLM_MODEL, prompt)
        except RuntimeError:
            return show_passages(usable, "I can't write a full answer right now, "
                                         "but this is what your documents say:")
        if not rewritten:
            cache[key] = reply
            save_json(CACHE_FILE, cache)
        return self.sources_line(usable, reply)

    @staticmethod
    def sources_line(usable, reply):
        """Show only the passages the answer actually used ([1], [2]...); else the best one."""
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply) if 1 <= int(n) <= len(usable)})
        chosen = [usable[n - 1] for n in cited] or usable[:1]
        labels = []
        for h in chosen:
            if label_of(h) not in labels:
                labels.append(label_of(h))
        print("  (from: " + "; ".join(labels) + ")")
        return reply


def list_documents():
    state = ingest.load_state()
    if not state:
        print("No documents indexed yet.")
    for name, s in sorted(state.items()):
        print(f"  {name}  ({s['chunks']} chunks)")


def main():
    p = argparse.ArgumentParser(description="Chat with your documents")
    p.add_argument("--no-llm", action="store_true", help="search only; never call Gemini for answers")
    p.add_argument("--no-auto-update", action="store_true", help="do not read new files automatically")
    p.add_argument("--collection", nargs="+", help="search only these collections")
    p.add_argument("--debug", action="store_true", help="show how close each passage is")
    a = p.parse_args()

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit(f"GEMINI_API_KEY not found in {BASE_DIR / '.env'}")
    client = genai.Client(api_key=key)
    bot = Assistant(client, use_llm=not a.no_llm, auto_update=not a.no_auto_update,
                    collections=a.collection, debug=a.debug)

    print(f"{NAME}: Hi! Ask me anything about your documents."
          + ("  [search-only mode]" if a.no_llm else ""))
    if a.no_auto_update is False:
        bot.update_documents()
    print(f"{NAME}: (/docs lists documents, /update reads new files, /reset starts over, Enter quits)")

    while True:
        message = input("\nYou: ").strip()
        if not message:
            print(f"{NAME}: Bye!")
            break
        if message == "/docs":
            list_documents()
            continue
        if message == "/update":
            if not bot.update_documents():
                print("[Nothing new. Everything is up to date.]")
            continue
        if message.startswith("/class"):
            arg=message[6:].strip().lower()
            if arg in ("","all"):
                bot.class_filter=None
                print(f"{Name}:Searching all classes.")
            elif arg.isdigit():
                bot.class_filter=None
                print(f"{NAME}:Searching all classes")
            elif arg.isdigit():
                bot.class_filter=int(arg)
                print(f"{NAME}:Now Searching only class {arg} books.")
            else:
                print(f"{NAME}:Use /class 7 or /class all")
            continue
        if message == "/reset":
            bot.history.clear()
            bot.last_question = None
            print(f"{NAME}: Fresh start!")
            continue
        print(f"{NAME}: ", end="", flush=True)
        start = time.time()
        try:
            bot.say(message)
        except RuntimeError as e:
            print(f"\n[Problem] {e}")
        print(f"  [{time.time() - start:.1f}s]")


if __name__ == "__main__":
    main()