"""
chat.py  -  chat with your documents (reports, manuals, books, policies, notes, anything).   [version 4]

HYBRID: fast rules first, Gemini only when it adds value.
    "15 * 4", "(2+3)*4"             -> Python calculates it instantly
    "hi", "thanks", "bye"           -> short friendly reply
    a question asked before         -> saved verified answer (instant)
    "and the second one?", "why?"   -> ONE small Gemini call preserves topic & intent
    a question about the documents  -> search -> sequence/neighbor expansion ->
                                       corrupted-table/diagram checks -> re-rank -> Gemini writes
                                       the answer -> verification & citation check -> stream/cache
    nothing relevant found          -> general-knowledge answer (clearly labelled), or a
                                       "not found" message in --strict mode
    Gemini busy / unavailable       -> shows the best passages instead

Usage (from the project folder):
    python scripts/chat.py
    python scripts/chat.py --strict              # documents only: never use general knowledge
    python scripts/chat.py --no-llm              # search only; never calls Gemini for answers
    python scripts/chat.py --collection documents   # search only this collection
    python scripts/chat.py --debug               # show distances, scores and what was sent
    python scripts/chat.py --consistency 3       # test each question N times for consistency
In the chat:  /docs = list indexed documents   /update = read new files now
              /consistency <question> = run a multi-pass accuracy & completeness check
              /reset = forget the conversation   Enter = quit

.env (optional): GEMINI_API_KEY, GEMINI_LLM_MODEL (or GEMINI_MODEL), GEMINI_ROUTER_MODEL,
                 GEMINI_BACKUP_MODELS, ASSISTANT_NAME, MAX_DISTANCE, CONTEXT_K, RELATIVE_CUTOFF,
                 STRICT_GROUNDING (1 = documents only)
"""

import argparse
import ast
import difflib
import hashlib
import json
import math
import mimetypes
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
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.6"))    # tune with --debug on your real documents
TOP_K = 24                                       # candidates fetched from the database
CONTEXT_K = int(os.getenv("CONTEXT_K", "6"))     # passages finally sent to Gemini
RELATIVE_CUTOFF = float(os.getenv("RELATIVE_CUTOFF", "0.20"))
HISTORY_MESSAGES = 8
PROMPT_VERSION = "5"                             # bumped: old cached answers are not reused
STRICT_DEFAULT = os.getenv("STRICT_GROUNDING", "0") == "1"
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
    ("greet",
     re.compile(r"^(h+i+|he+y+|he+l+o+|hell?o|hallo|namaste|namaskaram|vanakkam|"
                r"good (morning|afternoon|evening))( there| all| everyone| friend)?$", re.I),
     ["Hi there! What would you like to know?",
      "Hello! Ask me anything, about your documents or in general.",
      "Hey! Ready when you are. What are you looking for?"]),
    ("thanks",
     re.compile(r"^((ok|okay|great|nice|cool|awesome|perfect) )?"
                r"(thanks?|thank ?(you|u|yu|yuo)|thanku|thanx|thnx|thnks|thx|tnx|tysm|ty|many thanks)\b.*$", re.I),
     ["You're welcome! Ask me anything else whenever you like.",
      "Happy to help! What else can I look up?"]),
    ("bye",
     re.compile(r"^(bye+|goodbye|good ?night|see you|see ya|cya|take care|ttyl)\b.*$", re.I),
     ["Bye! Come back any time."]),
    ("ack",
     re.compile(r"^(ok|okay|k|fine|cool|nice|great|got it|understood|alright|awesome|perfect|good|super)$", re.I),
     ["Great! Anything else you'd like to find?",
      "Nice! Want to ask something else?"]),
]

# words that add nothing ("thanks bro", "hi buddy", "thank you so much")
SMALL_TALK_FILLER = re.compile(r"\b(bro|bruh|dude|man|buddy|mate|sir|madam|da|pls|please|so much|"
                               r"very much|a lot|again|assistant)\b")
# typo-tolerant vocabulary for short messages ("thnks", "thankyuo", "helo")
SMALL_TALK_VOCAB = {
    "thanks": "thanks", "thank you": "thanks", "thankyou": "thanks", "thanku": "thanks",
    "thanx": "thanks", "thnx": "thanks", "thnks": "thanks", "thx": "thanks", "tysm": "thanks",
    "hello": "greet", "hi": "greet", "hii": "greet", "hey": "greet", "helo": "greet",
    "good morning": "greet", "good afternoon": "greet", "good evening": "greet",
    "bye": "bye", "goodbye": "bye", "good night": "bye", "see you": "bye",
}


def small_talk(message):
    """Greetings, thanks, goodbyes: answered instantly, tolerant of typos and filler words."""
    t = re.sub(r"[^\w\s]", " ", message.lower())
    t = " ".join(SMALL_TALK_FILLER.sub(" ", t).split())
    if not t or len(t.split()) > 5:
        return None                                   # long messages are real questions
    for _, pattern, replies in SMALL_TALK:
        if pattern.match(t):
            return random.choice(replies)
    if "?" not in message and len(t.split()) <= 3:
        close = difflib.get_close_matches(t, list(SMALL_TALK_VOCAB), n=1, cutoff=0.85)
        if close:
            kind = SMALL_TALK_VOCAB[close[0]]
            for name, _, replies in SMALL_TALK:
                if name == kind:
                    return random.choice(replies)
    return None


# ----------------------------------------------------------------------
# 3. Understanding the question: type, style, follow-ups
# ----------------------------------------------------------------------
TYPE_GUIDE = {
    "definition": "DEFINITION. Start with a one-sentence definition in simple words, then a short "
                  "explanation. Add one tiny example only if an extract has one or it clearly helps.",
    "list": "LIST. Give the COMPLETE list as numbered or bulleted items, collecting items from ALL "
            "relevant extracts. Never truncate with '...' or 'etc.'. Add a few words per item only if "
            "the extracts support them.",
    "compare": "COMPARISON. Say briefly what each item is, then state the differences clearly "
               "(short bullets or a small table). Name BOTH items explicitly. Mention a similarity "
               "only if it helps.",
    "howto": "HOW-TO. Give numbered steps in the correct order, one action per step, then state the result.",
    "why": "REASON. Give the reason in the first sentence, then a short explanation of why it is so.",
    "calculate": "CALCULATION. Show the working step by step, one operation per line, then the final "
                 "answer on its own line as 'Answer: ...'. Re-check each arithmetic step before writing it.",
    "examples": "EXAMPLES. Give 2-3 relevant examples (use examples from the extracts first), each with "
                "one line of explanation. Do not repeat the definition at length.",
    "explain": "EXPLANATION. Give the main idea first in plain language, then the key details, in one or "
               "two short paragraphs.",
    "general": "DIRECT ANSWER. Answer exactly what was asked, main answer first, then only the "
               "supporting details that matter.",
}


WORD_PROBLEM_WORDS = re.compile(
    r"\b(how (much|many)|find|what (is|will be|would be) the|total|amount|value|cost|price|interest|"
    r"percent(age)?|profit|loss|discount|average|ratio|rate|deposited|invested|compounded)\b")


def looks_like_word_problem(t):
    """True for number-heavy questions like '10,000 at 10% for 2 years: how much?' (not 'how many joined in 2023?')."""
    nums = [n for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t) if not re.fullmatch(r"(19|20)\d{2}", n)]
    return len(nums) >= 2 and bool(WORD_PROBLEM_WORDS.search(t))


def question_type(question):
    t = " ".join(question.lower().split())
    if (re.search(r"\b(differences?|differ|compare|comparison|versus|distinguish)\b", t)
            or re.search(r"\bvs\.?\b", t) or re.search(r"\bhow (is|are) .+ different\b", t)):
        return "compare"
    if re.search(r"\bexamples?\b", t) or re.search(r"\b(illustrate|for instance)\b", t):
        return "examples"
    if (re.match(r"^(list|name|enumerate|mention|write down|give all|show all)\b", t)
            or re.search(r"\b(types of|kinds of|list of|properties of|characteristics of|features of|"
                         r"parts of|stages of|components of|advantages of|disadvantages of|uses of|"
                         r"benefits of|requirements for)\b", t)
            or re.search(r"\b(all the|every)\s+[a-z0-9\s-]*\b(items|types|kinds|ways|methods|"
                         r"rules|options|requirements|steps|features)\b", t)
            or re.match(r"^(what are|which are)\s+(all\s+)?(the\s+)?\d+\s+", t)
            or re.match(r"^(what are|which are)\s+all\b", t)):
        return "list"
    if (re.search(r"\b(calculate|compute|evaluate|simplify|solve|work out)\b", t)
            or re.search(r"\d\s*[+×÷*]\s*\d", t)              # 12*4, 3+5
            or re.search(r"\d\s+[-/]\s+\d", t)                # 12 - 4, 12 / 4 (spaces required)
            or looks_like_word_problem(t)):
        return "calculate"
    if re.match(r"^why\b", t) or re.search(r"\bwhy (does|do|is|are|did|can|should)\b", t):
        return "why"
    if re.match(r"^how (do|to|can|does|should)\b", t) or re.search(r"\bsteps? (to|for|of)\b", t):
        return "howto"
    if (re.match(r"^(what is|what are|what's|whats|define|meaning of|who is|what do you mean)\b", t)
            or re.search(r"\bdefin(e|ition)\b", t)):
        return "definition"
    if re.match(r"^(explain|describe|tell me about|elaborate)\b", t):
        return "explain"
    return "general"


def style_hint(message):
    """Extra instructions hidden in follow-ups like 'explain it more simply'."""
    t = message.lower()
    hints = []
    if re.search(r"\b(simpl(er|y|e)|easier|easy words|simple words|like i'?m (5|five)|baby)\b", t):
        hints.append("The user asked for a SIMPLER explanation: short sentences, everyday words, "
                     "and one tiny example. Do not repeat the earlier wording.")
    if re.search(r"\b(more detail|in detail|elaborate|deeper|further)\b", t):
        hints.append("The user wants MORE DETAIL: add the missing details from the extracts.")
    if re.search(r"\b(briefly|short(er)?|in one line|summar(y|ise|ize))\b", t):
        hints.append("The user wants it SHORT: two or three sentences at most.")
    return " ".join(hints)


FOLLOW_PRONOUNS = re.compile(r"\b(it|its|that|this|these|those|them|they|more|again|another|"
                             r"simpler|simply|elaborate|further|former|latter|one|rest|continue|next)\b", re.I)
FOLLOW_OPENERS = re.compile(r"^(why|and|so|but|what about|how about|example|examples|give|show|explain|"
                            r"can you|could you|list|compare)\b", re.I)


def looks_like_followup(message):
    t = " ".join(message.split())
    n = len(t.split())
    if n <= 2 or (n <= 7 and FOLLOW_PRONOUNS.search(t)):
        return True
    if n <= 6 and FOLLOW_OPENERS.match(t):
        return True
    if re.search(r"\bexamples?\b", t, re.I) and n <= 6:
        return True
    if re.search(r"\bdifferences?\b", t, re.I) and "between" not in t.lower() and n <= 7:
        return True
    return bool(re.search(r"\b(that|this|it) (happen|work|mean|go|come)", t, re.I) and n <= 9)


def detect_followup_intent(message):
    """Detect explicit intent in a follow-up so rewriting does not lose it."""
    qt = question_type(message)
    if qt != "general":
        return qt
    if re.search(r"\b(more|rest|remaining|all of them|continue|complete)\b", message, re.I):
        return "continue"
    return None


# ----------------------------------------------------------------------
# 4. Searching, table/diagram validation, sequence expansion & re-ranking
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
    if m.get("source_label"):
        return m["source_label"]
    loc = m.get("location")
    return f"{m.get('source', 'document')}" + (f", {loc}" if loc else "")


# ---- LaTeX -> readable plain text (terminal can't render $\frac{a}{b}$) ----
_LATEX_SYMBOLS = {
    "times": "×", "div": "÷", "cdot": "×", "pm": "±", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥",
    "neq": "≠", "ne": "≠", "approx": "≈", "pi": "π", "circ": "°", "angle": "∠", "triangle": "△",
    "rightarrow": "→", "Rightarrow": "⇒", "therefore": "∴", "infty": "∞", "perp": "⊥",
    "parallel": "∥", "degree": "°",
}
_SUPERSCRIPT = str.maketrans("0123456789+-n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
_SYMBOL_RE = re.compile(r"\\(" + "|".join(sorted(_LATEX_SYMBOLS, key=len, reverse=True)) + r")(?![A-Za-z])")


def _wrap(part):
    part = part.strip()
    if re.search(r"[\s+\-×÷*/]", part) and not (part.startswith("(") and part.endswith(")")):
        return f"({part})"
    return part


def convert_latex(s, strip_braces=False):
    s = re.sub(r"\\(?:left|right)\s*", "", s)
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf|operatorname|mbox)\s*\{([^{}]*)\}", r"\1", s)
    for _ in range(6):                                       # nested fractions
        new = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}",
                     lambda m: f"{_wrap(m.group(1))}/{_wrap(m.group(2))}", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", lambda m: "√" + (m.group(1) if len(m.group(1)) == 1
                                                         else f"({m.group(1)})"), s)
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "°", s)
    s = _SYMBOL_RE.sub(lambda m: _LATEX_SYMBOLS[m.group(1)], s)
    s = re.sub(r"\^\{([0-9+\-n]+)\}", lambda m: m.group(1).translate(_SUPERSCRIPT), s)
    s = re.sub(r"\^([0-9n])", lambda m: m.group(1).translate(_SUPERSCRIPT), s)
    s = re.sub(r"\^\{([^{}]*)\}", r"^(\1)", s)
    s = re.sub(r"_\{([^{}]*)\}", r"_\1", s)
    s = s.replace("\\%", "%").replace("\\$", "$")
    s = re.sub(r"\\(?:,|;|:|!|quad|qquad| )", " ", s)
    if strip_braces:
        s = s.replace("{", "").replace("}", "")
    return re.sub(r"[ \t]{2,}", " ", s).strip() if strip_braces else re.sub(r"[ \t]{2,}", " ", s)


def plain_math(text):
    """Turn LaTeX math ($...$, \\(...\\), \\frac, \\times, \\text{...}) into plain readable text."""
    if "$" not in text and "\\" not in text:
        return text
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: convert_latex(m.group(1), True), text, flags=re.S)
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: convert_latex(m.group(1), True), text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: convert_latex(m.group(1), True), text, flags=re.S)
    # single $...$ = maths when there is no space after the opening $ or before the closing $ and the
    # closing $ is not followed by a digit (LaTeX/pandoc rule). Prices like '$5 and $10' stay untouched.
    text = re.sub(r"(?<![\\$])\$(?=\S)([^$\n]*?\S)\$(?!\d)",
                  lambda m: convert_latex(m.group(1), True), text)
    if re.search(r"\\[A-Za-z]+", text):
        text = convert_latex(text)
    return text


CID_PATTERN = re.compile(r"\(cid:\d+\)")
PUA_GARBLED = re.compile(r"[\ue000-\uf8ff\ufffd]")


def sanitize_table_and_math(text):
    """Replace raw PDF (cid:...) and replacement artifacts with explicit markers; tidy table rows."""
    cleaned = CID_PATTERN.sub("[unreadable symbol]", text)
    cleaned = PUA_GARBLED.sub("[unreadable symbol]", cleaned)
    cleaned = re.sub(r"(?:\[unreadable symbol\]\s*){2,}", "[unreadable symbol] ", cleaned)
    lines = []
    for line in cleaned.splitlines():
        if "|" in line:
            cells = [re.sub(r"\s+", " ", c).strip() for c in line.split("|")]
            lines.append(" | ".join(cells).strip())
        else:
            lines.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())
    return plain_math("\n".join(lines).strip())


def unreadable(h):
    """Reject passages dominated by PDF font corruption (cid:...) or unreadable symbols."""
    text = h["text"]
    cid_hits = len(CID_PATTERN.findall(text))
    pua_hits = len(PUA_GARBLED.findall(text))
    if cid_hits + pua_hits >= 6:
        return True
    readable_tokens = len(re.findall(r"[^\W_]{2,}", CID_PATTERN.sub(" ", text)))
    if (cid_hits + pua_hits) >= 2 and (cid_hits + pua_hits) >= readable_tokens:
        return True
    return "|" in text and cid_hits >= 3 and readable_tokens < 10


def search(cols, vec, top_k=TOP_K, where=None):
    hits = []
    for col in cols:
        res = None
        for w in ([where, None] if where else [None]):
            try:
                extra = {"where": w} if w else {}
                res = col.query(query_embeddings=[vec], n_results=min(top_k, col.count()),
                                include=["documents", "metadatas", "distances"], **extra)
                if res.get("ids") and res["ids"][0]:
                    break
            except Exception:
                res = None
                continue
        if not res or not res.get("ids") or not res["ids"][0]:
            continue
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                 res["metadatas"][0], res["distances"][0]):
            hits.append({"id": i, "text": d, "metadata": m, "distance": dist,
                         "collection": getattr(col, "name", "")})
    hits.sort(key=lambda h: (h["distance"], h["id"]))
    return hits[:top_k]


STOPWORDS = set("""the and for are was were what which who whom how why when where does did this that these
those with from into about give tell show explain define mean means meaning please can you your our his
her its has have had any some more simple simply example examples kind kinds type types list name state
write down between difference differences not but also then than them they there their will would should
could one two all every""".split())


def terms(text):
    out = set()
    for w in re.findall(r"[^\W_]+", text.lower()):
        if len(w) > 2 and w not in STOPWORDS:
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


DEFINITION_PATTERN = re.compile(r"\b(is|are) (called|defined as|known as|said to be|a|an|the)\b|"
                                r"\bmeans?\b|\bdefinition\b", re.I)
LIST_PATTERN = re.compile(r"(^|\n)\s*(\d+[.)]|[-\u2022*])\s")


def passage_penalty(text):
    """Bare headings, tiny fragments, corrupted tables and half-unreadable passages are worse evidence."""
    t = text.strip()
    n = len(t)
    pen = 0.0
    if n < 60:
        pen += 0.15
    elif n < 150:
        pen += 0.08
    if n < 200 and not re.search(r"[.!?:]", t):
        pen += 0.04
    if "[unreadable formula]" in t:
        pen += 0.10
    cid_count = len(CID_PATTERN.findall(t)) + t.count("[unreadable symbol]")
    if cid_count:
        pen += min(0.25, 0.05 * cid_count)
    if t.count("|") > 12 and len(re.findall(r"[A-Za-z]{4,}", t)) < 8:
        pen += 0.08
    return pen


def rerank(question, hits, qtype):
    """Order passages by 'distance + quality penalty - evidence bonus' and drop duplicates."""
    q_terms = terms(question)
    scored, seen = [], set()
    for h in hits:
        cleaned_text = sanitize_table_and_math(h["text"])
        key = re.sub(r"\W+", " ", cleaned_text.lower()).strip()[:150]
        if key in seen:
            continue
        seen.add(key)
        overlap = len(q_terms & terms(cleaned_text)) / len(q_terms) if q_terms else 0.0
        bonus = 0.12 * overlap
        if qtype in ("definition", "explain") and DEFINITION_PATTERN.search(cleaned_text):
            bonus += 0.05
        if qtype == "list" and (LIST_PATTERN.search(cleaned_text) or cleaned_text.count("\n") >= 4):
            bonus += 0.05
        h = dict(h)
        h["text"] = cleaned_text
        h["score"] = h["distance"] + passage_penalty(cleaned_text) - bonus
        scored.append(h)
    scored.sort(key=lambda h: (round(h["score"], 6), h["id"]))
    return scored


def select_context(ranked, qtype, k=CONTEXT_K):
    """Keep the best passages; expand quota and tolerance for list and comparison questions."""
    if not ranked:
        return []
    target_k = max(k, 10) if qtype == "list" else k
    wide = RELATIVE_CUTOFF + (0.14 if qtype == "list" else 0.10 if qtype == "compare" else 0.0)
    best = ranked[0]["score"]
    return [h for h in ranked if h["score"] <= best + wide][:target_k]


CHUNK_ID = re.compile(r"^(.*_p)(\d{3})_c(\d{2})$")


def extend_short_passages(hits, cols, qtype="general", limit=2):
    """Extend unfinished passages and, for list queries, fetch adjacent sequence chunks."""
    by_name = {getattr(c, "name", ""): c for c in cols}
    existing_ids = {h["id"] for h in hits}
    max_ext = max(limit, 5) if qtype == "list" else limit
    done = 0
    for h in list(hits):
        if done >= max_ext:
            break
        text = h["text"].strip()
        unfinished = len(text) < 200 or not re.search(r"[.!?:)\]]\s*$", text)
        m = CHUNK_ID.match(h["id"])
        col = by_name.get(h.get("collection", ""))
        if not (m and col and (unfinished or qtype == "list")):
            continue
        base, page, idx = m.group(1), int(m.group(2)), int(m.group(3))
        neighbors = []
        if idx > 1 and qtype == "list":
            neighbors.append((f"{base}{page:03d}_c{idx - 1:02d}", "prev"))
        neighbors.append((f"{base}{page:03d}_c{idx + 1:02d}", "next"))
        if qtype == "list":
            neighbors.append((f"{base}{page:03d}_c{idx + 2:02d}", "next"))
        neighbors.append((f"{base}{page + 1:03d}_c01", "next"))
        for nid, direction in neighbors:
            if nid in existing_ids:
                continue
            try:
                got = col.get(ids=[nid], include=["documents", "metadatas"])
            except Exception:
                break
            if got.get("ids"):
                meta = (got.get("metadatas") or [{}])[0] or {}
                candidate = {"id": nid, "text": got["documents"][0], "metadata": meta,
                             "collection": h.get("collection", "")}
                if unreadable(candidate):
                    continue
                clean_extra = sanitize_table_and_math(candidate["text"])
                if direction == "prev":
                    h["text"] = clean_extra + "\n\n" + h["text"]
                else:
                    h["text"] = h["text"] + "\n\n" + clean_extra
                h["extended_with"] = (h.get("extended_with", "") + "," + nid).strip(",")
                existing_ids.add(nid)
                done += 1
                if qtype != "list":
                    break
    return hits


# ---- "page 11 of class 8": direct page lookup (semantic search can't find a page number) ----
PAGE_PATTERN = re.compile(
    r"\b(?:pages?|pg\.?|p\.)\s*(?:no\.?|number|num|#)?\s*(\d{1,4})\b",
    re.I
)

CLASS_PATTERN = re.compile(
    r"\b(?:class|grade|standard|std)\s*[-:]?\s*(\d{1,2})\b",
    re.I
)


def detect_page(question):
    """'question from page 11' -> 11 (else None)."""
    m = PAGE_PATTERN.search(question)
    return int(m.group(1)) if m else None


# "question 2", "q3", "qstion 2", "(2)", "the second one" (typo-tolerant)
QUESTION_REF = re.compile(
    r"\b(?:questions?|ques|qs|qn|qstn|qstion|qustion|problems?|sums?|exercises?|ex|q)\.?\s*"
    r"(?:no\.?|number|#)?\s*\(?\d{1,2}\)?(?!\d)"
    r"|\b(?:first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|last)\s+(?:one|question|problem|sum)\b", re.I)


def _name_tokens(text):
    return re.findall(r"[a-z]+|\d+", text.lower())


def build_page_index(cols):
    """{(collection, source): {page: [chunk ids]}} read from chunk ids like Class_8_Maths_p011_c01."""
    index = {}
    for col in cols:
        try:
            ids = col.get(include=[])["ids"]
        except Exception:
            continue
        for cid in ids:
            m = CHUNK_ID.match(cid)
            if m:
                key = (getattr(col, "name", ""), m.group(1)[:-2])          # strip the trailing "_p"
                index.setdefault(key, {}).setdefault(int(m.group(2)), []).append(cid)
    return index


def find_page(index, question, page, prefer=None):
    """
    Select the correct document and page.

    Priority:
    1. Explicit class mentioned in the question.
    2. Previously selected document for follow-up questions.
    3. Only matching document containing the requested page.
    4. Ask the user if multiple documents match.
    """

    # --------------------------------------------------
    # STEP 1: Detect an explicitly mentioned class
    # --------------------------------------------------

    class_match = CLASS_PATTERN.search(question)

    if class_match:
        class_num = class_match.group(1)

        # Match names such as Class_1_Maths, Class_6_Maths,
        # Class_8_Maths and Class_9_Maths.
        matching = [
            key
            for key in index
            if re.search(
                rf"(?:^|[_\s-])class[_\s-]*{re.escape(class_num)}(?:[_\s-]|$)",
                key[1],
                re.I
            )
        ]

        if not matching:
            return "none", None

        # Check whether the requested page exists in that class.
        matching_with_page = [
            key
            for key in matching
            if page in index[key]
        ]

        if not matching_with_page:
            key = matching[0]
            pages = sorted(index[key])

            return "missing", (
                key[1],
                pages[0],
                pages[-1]
            )

        if len(matching_with_page) == 1:
            return "ok", matching_with_page[0]

        return "ask", matching_with_page

    # --------------------------------------------------
    # STEP 2: Use the previous document for follow-ups
    # --------------------------------------------------

    if prefer is not None and prefer in index:

        if page in index[prefer]:
            return "ok", prefer

        pages = sorted(index[prefer])

        return "missing", (
            prefer[1],
            pages[0],
            pages[-1]
        )

    # --------------------------------------------------
    # STEP 3: Search all documents for the page
    # --------------------------------------------------

    matching = [
        key
        for key in index
        if page in index[key]
    ]

    if not matching:
        return "none", None

    # Only one document contains this page.
    if len(matching) == 1:
        return "ok", matching[0]

    # Multiple documents contain the same page.
    
    return "ask", matching

def load_page_hits(cols, index, key, page):
    """All chunks of one page, in reading order, cleaned like normal search results."""
    col = next((c for c in cols if getattr(c, "name", "") == key[0]), None)
    if col is None:
        return []
    got = col.get(ids=sorted(index[key][page]), include=["documents", "metadatas"])
    hits = []
    for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        h = {"id": cid, "text": sanitize_table_and_math(doc), "metadata": meta or {},
             "distance": 0.0, "score": 0.0, "collection": key[0]}
        if not unreadable(h):
            hits.append(h)
    hits.sort(key=lambda h: h["id"])
    return hits


IMAGE_LINE = re.compile(
    r"^(?:image on this page|diagram|figure|fig\.?\s*\d+|\[image|\*\*image)\b[:\s-]*(.*)$", re.I
)


def validate_diagrams(hits):
    """Cross-check AI-written diagram lines against surrounding prose and attach page images."""
    for h in hits:
        img_lines, prose_lines = [], []
        for line in h["text"].splitlines():
            if IMAGE_LINE.match(line.strip()):
                img_lines.append(line.strip())
            else:
                prose_lines.append(line)
        if img_lines:
            prose = "\n".join(prose_lines)
            img_text = "\n".join(img_lines)
            notes = []
            if not prose.strip():
                notes.append("AI-only picture description without supporting document text")
            else:
                prose_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", prose))
                img_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", img_text))
                unconfirmed = sorted(img_nums - prose_nums)
                if unconfirmed:
                    notes.append(f"unconfirmed values in AI picture text: {', '.join(unconfirmed[:5])}")
            if notes:
                h["diagram_note"] = "; ".join(notes)
                h["text"] = h["text"].strip() + f"\n[Diagram validation warning: {h['diagram_note']}]"
        meta = h.get("metadata", {})
        img_paths = []
        for k in ("image_path", "page_image", "diagram_path"):
            p = meta.get(k)
            if isinstance(p, str) and Path(p).is_file():
                img_paths.append(p)
        if img_paths:
            h["image_paths"] = img_paths
    return hits


# ----------------------------------------------------------------------
# 5. Prompts and messages
# ----------------------------------------------------------------------
GENERAL_KNOWLEDGE_RULE = (
    "If the extracts only partly answer the question, give the supported part (with citations), then say in "
    "one short sentence what is missing. You may then add a brief, correct explanation from general knowledge "
    "in a SEPARATE paragraph that starts with 'From general knowledge (not from your documents):'. "
    "Never put citations in that paragraph and never present it as document content.")
STRICT_RULE = (
    "Use ONLY the extracts. If they only partly answer the question, give the supported part (with "
    "citations) and say in one short sentence what is missing. Do NOT add anything from general knowledge.")

SYSTEM_PROMPT = """You are "{name}", a friendly and precise assistant that answers questions about the user's documents (reports, manuals, notes, books, policies, and more).

HOW TO ANSWER
1. Answer exactly the question asked. Main answer first. No filler, no repeating the question.
2. Read ALL the extracts and decide which really answer the question. Similar words do not make a passage relevant, and extracts may come from different documents or versions.
3. Combine the relevant extracts into one clear answer in your own words. Do not copy fragments, headings or page numbers.
4. Follow the ANSWER-TYPE GUIDE. For lists, include EVERY item and never stop early with '...' or 'etc.'.
5. Do not end with offers like "Would you like...". Only if the question is truly ambiguous, ask ONE short clarifying question.
6. Be concise and match the user's language and level. Do not repeat what you said earlier in this chat.

GROUNDING
7. The extracts are your primary source. Never invent facts, figures, names, dates, page numbers or quotes.
8. Put a citation like [1] right after each sentence where extract 1 supports the ENTIRE claim (use [1][3] for two extracts). Never cite an extract that only shares a stray word. Never cite inside general knowledge. Do not write page numbers yourself.
9. {general_rule}
10. If the extracts do not answer the question at all, say: "The documents I found don't cover this." {none_rule}

ACCURACY
11. Keep numbers, units, currencies, dates, names and symbols exactly as in the extracts.
12. Show calculations step by step with a clearly marked 'Answer: ...'. Re-check every step.
13. Use the exact terminology of the documents. If two documents disagree, say so and name both.
14. Lines starting with "Image on this page" / "Diagram:" are AI-generated picture descriptions and may be inaccurate. If an image is attached, verify against it; otherwise don't state unconfirmed details from them as fact.
15. Extracts containing "[unreadable formula]" or "[unreadable symbol]" are incomplete. Never guess missing table cells or values; say they could not be read.
16. PLAIN TEXT ONLY for maths. Never use LaTeX or markdown maths: no $ signs, no \\frac, \\times, \\text, \\( \\). Write 10000 × 10/100 = 1000 rupees, use symbols × ÷ = ≠ ≤ ≥ ² ³ √ π ° directly, and write fractions as 3/4. Write money as 10,000 rupees or ₹10,000."""

NONE_RULE_STRICT = "Stop there."
NONE_RULE_OPEN = ("You may then add a brief general-knowledge explanation in a separate paragraph as described "
                  "in rule 9.")

GENERAL_SYSTEM = ("You are \"{name}\", a friendly, precise assistant. Answer clearly and concisely. "
                  "If you are not sure of something, say so instead of guessing. "
                  "Write maths in plain text only: never LaTeX or $ signs; use symbols like × ÷ = ² √ "
                  "and write fractions as 3/4.")

ANSWER_PROMPT = """ANSWER-TYPE GUIDE: {guide}
{extra}
DOCUMENT EXTRACTS:
{context}

CONVERSATION SO FAR:
{history}

QUESTION: {question}

ANSWER:"""

GENERAL_FALLBACK_PROMPT = """ANSWER-TYPE GUIDE: {guide}

CONVERSATION SO FAR:
{history}

QUESTION: {question}

No relevant passages were found in the user's documents. Answer correctly from general knowledge,
following the ANSWER-TYPE GUIDE above (for calculations, show every step and end with 'Answer: ...').
Begin with exactly: "I couldn't find this in your documents, but generally:"
Do not invent document contents, citations or page numbers.

ANSWER:"""

REWRITE_PROMPT = """You rewrite a user's new message so that it can be understood without the chat.

Conversation so far:
{history}

Previous question type: {last_qtype}
New message: {message}

Rules:
- If the message depends on the conversation (it, that, this, they, "the difference", "why does that happen",
  "give an example", "explain it more simply", "and the second one?", "give the rest", "more"), rewrite it
  as ONE complete, self-contained question that names the topic or concepts from the conversation.
- Preserve the user's intent:
  * An example request stays an example request ("Give examples of ...").
  * A list request stays a complete list request ("List all ...").
  * A comparison stays a comparison naming BOTH items ("What is the difference between A and B?").
  * A simpler-explanation request stays one ("Explain ... in simple words").
  * A continuation ("more", "the rest") keeps the previous question type ({last_qtype}).
- If the message is already complete and clear, return it unchanged.
- Output ONLY the question: no quotes, no commentary."""

VERIFY_REPAIR_PROMPT = """Your previous answer failed quality verification for this question. Fix ONLY the listed issues while strictly following all grounding, citation, and formatting rules.

QUESTION: {question}
ANSWER-TYPE GUIDE: {guide}
{extra}
ISSUES FOUND:
{issues}

DOCUMENT EXTRACTS:
{context}

PREVIOUS ANSWER:
{reply}

Write the corrected, complete final answer:"""

NO_MATCH = ("I couldn't find that in your documents. Could you try asking it in a different way, "
            "or tell me which document it should be in?")
NO_DOCS = ("I don't have any documents yet. Put files in the 'documents' folder "
           "(PDF, Word, PowerPoint, Excel, CSV, text) and I'll read them automatically.")


def system_prompt(strict):
    return SYSTEM_PROMPT.format(name=NAME,
                                general_rule=STRICT_RULE if strict else GENERAL_KNOWLEDGE_RULE,
                                none_rule=NONE_RULE_STRICT if strict else NONE_RULE_OPEN)


def build_context(hits):
    return "\n\n".join(f"[{n}] ({label_of(h)})\n{h['text'].strip()}" for n, h in enumerate(hits, 1))


def collect_image_parts(hits, limit=3):
    parts = []
    seen = set()
    for h in hits:
        for p in h.get("image_paths", []):
            if p in seen or len(parts) >= limit:
                continue
            seen.add(p)
            mime, _ = mimetypes.guess_type(p)
            if not mime or not mime.startswith("image/"):
                mime = "image/png"
            try:
                parts.append(types.Part.from_bytes(data=Path(p).read_bytes(), mime_type=mime))
            except OSError:
                pass
    return parts


def show_passages(hits, intro):
    lines = [intro]
    for h in hits[:2]:
        text = re.sub(r"[ \t]+", " ", h["text"]).strip()
        lines.append(f"\nFrom {label_of(h)}:\n{text[:500]}" + ("..." if len(text) > 500 else ""))
    reply = "\n".join(lines)
    print(reply)
    return reply


# ----------------------------------------------------------------------
# 6. Gemini (fast fail-over: busy / limited model -> next model, no waiting)
# ----------------------------------------------------------------------
def models_to_try(primary):
    raw = os.getenv("GEMINI_BACKUP_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite")
    return [primary] + [m.strip() for m in raw.split(",") if m.strip() and m.strip() != primary]


def _skippable(e):
    return isinstance(e, errors.ServerError) or (
        isinstance(e, errors.ClientError) and e.code in (400, 404, 429))


def _config(system=None, temperature=None):
    kwargs = {}
    if system:
        kwargs["system_instruction"] = system
    if temperature is not None:
        kwargs["temperature"] = temperature
    return types.GenerateContentConfig(**kwargs) if kwargs else None


def _contents(prompt, image_parts=None):
    return [prompt] + image_parts if image_parts else prompt


def call_llm(client, primary, prompt, system=None, temperature=None, image_parts=None):
    config = _config(system, temperature)
    payload = _contents(prompt, image_parts)
    for model in models_to_try(primary):
        try:
            text = (client.models.generate_content(model=model, contents=payload,
                                                   config=config).text or "").strip()
            if text:
                return text
        except (errors.ServerError, errors.ClientError) as e:
            if not _skippable(e):
                raise RuntimeError(f"Gemini error: {e}")
    raise RuntimeError("Gemini is busy or unavailable.")


def stream_llm(client, primary, prompt, system=None, temperature=None, image_parts=None):
    config = _config(system, temperature)
    payload = _contents(prompt, image_parts)
    for model in models_to_try(primary):
        text = ""
        try:
            for part in client.models.generate_content_stream(model=model, contents=payload,
                                                              config=config):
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


def cache_key(question, hits, strict):
    q = " ".join(question.lower().split())
    ids = "|".join(f"{h['id']}:{hashlib.sha1(h['text'].encode('utf-8')).hexdigest()[:8]}" for h in hits)
    return hashlib.sha1(f"v{PROMPT_VERSION}|{int(strict)}|{q}|{ids}".encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------
# 7. Citations & answer verification
# ----------------------------------------------------------------------
def _split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|\n+", text) if s.strip()]


def _extract_numbers(text):
    cleaned = re.sub(r"^\s*\d+[.)]\s*", "", text)
    cleaned = re.sub(r"\[\d+\]", " ", cleaned)
    return set(re.findall(r"\b\d+(?:[./]\d+)?%?\b", cleaned))


def _claim_supported_by(sentence, passage_text):
    """Check whether passage_text supports the core claim (terms + numbers) of sentence."""
    clean_s = re.sub(r"\[\d+\]", " ", sentence)
    s_terms = terms(clean_s)
    p_terms = terms(passage_text)
    if not s_terms:
        return True
    shared = s_terms & p_terms
    if len(s_terms) <= 2:
        if not shared:
            return False
    else:
        ratio = len(shared) / len(s_terms)
        if len(shared) < 2 or ratio < 0.25:
            return False
    s_nums = _extract_numbers(sentence)
    if s_nums:
        p_nums = _extract_numbers(passage_text)
        if not (s_nums & p_nums) and len(shared) < 3:
            return False
    return True


def supported_citations(reply, usable):
    """Numbers [n] that appear outside general-knowledge blocks and genuinely support their sentence."""
    ok = []
    in_general = False
    for s in _split_sentences(reply):
        if re.match(r"^from general knowledge\b", s, re.I):
            in_general = True
            continue
        if in_general:
            continue
        nums = [int(n) for n in re.findall(r"\[(\d+)\]", s) if 1 <= int(n) <= len(usable)]
        if not nums:
            continue
        for n in nums:
            if n not in ok and _claim_supported_by(s, usable[n - 1]["text"]):
                ok.append(n)
    return sorted(ok)


def clean_invalid_citations(reply, usable):
    """Remove out-of-range citations, citations in general knowledge, and unsupported [n] tags."""
    out_lines = []
    in_general = False
    for line in reply.splitlines():
        if re.match(r"^\s*from general knowledge\b", line, re.I):
            in_general = True
        if in_general:
            out_lines.append(re.sub(r"\[\d+\]", "", line).rstrip())
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", line)
        rebuilt = []
        for s in sentences:
            def _keep(m, s=s):
                idx = int(m.group(1))
                if 1 <= idx <= len(usable) and _claim_supported_by(s, usable[idx - 1]["text"]):
                    return m.group(0)
                return ""
            fixed = re.sub(r"\[(\d+)\]", _keep, s)
            fixed = re.sub(r"\s{2,}", " ", fixed).replace(" .", ".").replace(" ,", ",").strip()
            if fixed:
                rebuilt.append(fixed)
        out_lines.append(" ".join(rebuilt))
    return "\n".join(out_lines).strip()


def extract_comparison_targets(question):
    t = " ".join(question.lower().split()).rstrip("?.! ")
    patterns = [
        r"\bbetween\s+(.+?)\s+and\s+(.+)$",
        r"\bcompare\s+(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(.+)$",
        r"\b(.+?)\s+(?:vs\.?|versus)\s+(.+)$",
        r"\bhow (?:is|are)\s+(.+?)\s+different from\s+(.+)$",
    ]
    for pat in patterns:
        m = re.search(pat, t)
        if m:
            a, b = terms(m.group(1)), terms(m.group(2))
            if a and b:
                return a, b
    return None


def verify_answer(question, reply, qtype, usable, strict=False):
    """Check whether reply satisfies question type, completeness and citations."""
    issues = []
    text = reply.strip()
    if not text:
        return ["The answer is empty."]
    if re.search(r"don't cover this|couldn't find", text, re.I):
        return []

    if qtype == "list":
        if re.search(r"(?:\.{3}|…|\betc\.?\b|\band so on\b)", text, re.I):
            issues.append("The list appears truncated ('...', 'etc.', or 'and so on'); give every item.")
        bullet_items = re.findall(r"(?m)^\s*(?:\d+[.)]|[-•*])\s+\S+", text)
        comma_items = [x.strip() for x in text.split(",") if x.strip()]
        if len(bullet_items) < 2 and len(comma_items) < 2:
            issues.append("List question should present all items clearly as bulleted or numbered items.")

    if qtype == "compare":
        targets = extract_comparison_targets(question)
        if targets:
            r_terms = terms(text)
            side_a, side_b = targets
            if not (side_a & r_terms):
                issues.append(f"Comparison misses the first item ({', '.join(sorted(side_a))}).")
            if not (side_b & r_terms):
                issues.append(f"Comparison misses the second item ({', '.join(sorted(side_b))}).")

    if qtype == "calculate":
        if not (re.search(r"\banswer\s*:", text, re.I) or "=" in text):
            issues.append("Calculation answer is missing a clear final 'Answer: ...' line.")

    if qtype == "howto":
        steps = re.findall(r"(?m)^\s*(?:\d+[.)]|step\s+\d+)", text, re.I)
        if len(steps) < 2:
            issues.append("How-to answer should list ordered numbered steps.")

    if qtype == "examples":
        items = re.findall(r"(?m)^\s*(?:\d+[.)]|[-•*])\s+\S+", text)
        if len(items) < 2 and len(re.findall(r"\bfor example\b|\be\.g\.\b", text, re.I)) < 2:
            issues.append("Examples question should provide at least 2 clear examples when available.")

    bad_cites = [int(n) for n in re.findall(r"\[(\d+)\]", text) if not (1 <= int(n) <= len(usable))]
    if bad_cites:
        issues.append(f"Invalid citation index out of range: {bad_cites}.")

    return issues


def temperature_for(qtype):
    return 0.0 if qtype in ("calculate", "list", "compare", "definition", "howto") else 0.1


# ----------------------------------------------------------------------
# 8. The chat
# ----------------------------------------------------------------------
class Assistant:
    def __init__(self, client, use_llm=True, auto_update=True, collections=None, debug=False,
                 strict=STRICT_DEFAULT):
        self.client = client
        self.debug = debug
        self.use_llm = use_llm
        self.strict = strict
        self.auto_update = auto_update
        self.collection_names = collections
        self.cols = open_collections(collections)
        self.history = []
        self.last_question = None
        self.last_qtype = "general"
        self.page_index = None                      # built on first 'page N' question
        self.last_page = None                       # (document key, page) of the last page answer

    def history_text(self, short=False):
        recent = self.history[-HISTORY_MESSAGES:]
        if short:
            recent = [(who, text if who == "User" else text[:300]) for who, text in recent]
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
        self.page_index = None
        if summary["error"]:
            print(f"[Update not finished: {summary['error']}]")
        elif announce:
            print("[Documents are up to date.]\n")
        return True

    def say(self, message):
        calc = try_calculate(message)
        if calc:
            print(calc)
            return self.finish(message, calc)
        talk = small_talk(message)
        if talk:
            print(talk)
            return self.finish(message, talk)

        if self.auto_update:
            self.update_documents()

        question = message
        forced_qtype = None
        if self.history and looks_like_followup(message):
            intent = detect_followup_intent(message)
            question = self.rewrite(message)
            if intent == "continue":
                forced_qtype = self.last_qtype
            elif intent and question_type(question) in ("general", "definition"):
                forced_qtype = intent

        if not self.cols:
            # No documents indexed: still useful as a general chatbot unless strict
            reply = self.general_answer(question) or NO_DOCS
            if reply == NO_DOCS:
                print(NO_DOCS)
            return self.finish(message, reply)

        reply = self.answer_question(question, original=message,
                                     rewritten=(question != message),
                                     forced_qtype=forced_qtype)
        return self.finish(message, reply)

    def rewrite(self, message):
        topic = self.last_question
        fallback = f"{message.rstrip('?. ')} (about: {topic})" if topic else message
        if not self.use_llm:
            return fallback
        try:
            out = call_llm(
                self.client, ROUTER_MODEL,
                REWRITE_PROMPT.format(history=self.history_text(short=True),
                                      last_qtype=self.last_qtype, message=message),
                temperature=0,
            )
        except RuntimeError:
            return fallback
        line = out.strip().splitlines()[0].strip().strip("\"'") if out.strip() else ""
        return line[:300] or fallback

    def general_answer(self, question):
        """Answer from general knowledge when documents don't help. Returns None if not allowed/possible."""
        if self.strict or not self.use_llm:
            return None
        qtype = question_type(question)
        prompt = GENERAL_FALLBACK_PROMPT.format(guide=TYPE_GUIDE[qtype],
                                                history=self.history_text(short=True),
                                                question=question)
        try:
            reply = stream_llm(self.client, LLM_MODEL, prompt,
                               system=GENERAL_SYSTEM.format(name=NAME),
                               temperature=temperature_for(qtype))
            clean = plain_math(reply)
            if clean != reply:
                print("\n[Plain-text version:]")
                print(clean)
            return clean
        except RuntimeError:
            return None

    def page_reference(self, message):
        """Follow-ups about the page we were just on: 'same page question 2', 'next page', 'q3',
        'and page 12?'. Returns (page, document key) or None."""
        if not self.last_page:
            return None
        key, page = self.last_page
        t = message.lower()
        m = PAGE_PATTERN.search(t)
        if m:
            return int(m.group(1)), key               # a new page number; keep the document unless one is named
        if re.search(r"\b(same|this|that|current)\s+page\b", t):
            return page, key
        if re.search(r"\bnext\s+page\b", t):
            return page + 1, key
        if re.search(r"\b(previous|prev|last)\s+page\b", t):
            return max(1, page - 1), key
        if len(t.split()) <= 8 and QUESTION_REF.search(t):
            return page, key                          # "question 2?" while we are on a page
        return None

    def page_lookup(self, question, page, prefer=None):
        """('reply', text) = answer the user directly; ('hits', chunks) = the page's text; (None, None) = not a page lookup."""
        if self.page_index is None:
            self.page_index = build_page_index(self.cols)
        status, info = find_page(self.page_index, question, page, prefer)
        if status == "ask":
            names = ", ".join(k[1] for k in info)
            return "reply", f"Page {page} exists in several documents ({names}). Which one do you mean?"
        if status == "missing":
            name, first, last = info
            return "reply", f"I couldn't find page {page} in {name} (it has pages {first} to {last})."
        if status == "ok":
            hits = load_page_hits(self.cols, self.page_index, info, page)
            if hits:
                self.last_page = (info, page)
                return "hits", validate_diagrams(hits)
            return "reply", f"Page {page} of {info[1]} could not be read (its text looks corrupted)."
        return None, None

    def retrieve(self, question, forced_qtype=None):
        """Search, re-rank, validate diagrams/tables, and extend sequences."""
        qtype = forced_qtype or question_type(question)
        fetch_k = max(TOP_K, 32) if qtype == "list" else TOP_K
        hits = search(self.cols, embed_query(self.client, question), fetch_k)
        if self.debug:
            print("\n  [debug] type: %s" % qtype)
            print("  [debug] closest: " + "; ".join(
                f"{h['distance']:.2f} {label_of(h)}" for h in hits[:6]) + f"  (cutoff {MAX_DISTANCE})")
        near = [h for h in hits if h["distance"] <= MAX_DISTANCE and not unreadable(h)]
        ranked = rerank(question, near, qtype)
        selected = select_context(ranked, qtype)
        usable = extend_short_passages(selected, self.cols, qtype=qtype)
        usable = validate_diagrams(usable)
        if self.debug:
            print("  [debug] sent to Gemini: " + "; ".join(
                f"{h['score']:.2f} {label_of(h)}" + (" +seq" if h.get("extended_with") else "")
                for h in usable))
        return qtype, usable

    def _build_extra(self, original, qtype, page=None):
        parts = []
        sh = style_hint(original)
        if sh:
            parts.append(sh)
        if page is not None:
            parts.append(f"PAGE REQUEST: the user asks about page {page}. The extracts are the full text of "
                         "that page. If the user names a specific question number, solve ONLY that question step by step. "
                         "Otherwise, if they ask you to do or solve a question from it and the page has several, "
                         "solve each in order (numbered) with short working. Never say the page is missing.")
        if qtype == "list":
            parts.append("COMPLETENESS REQUIREMENT: Include every matching item found across all extracts.")
        return "\n".join(parts)

    def _generate_verified(self, question, original, qtype, usable, stream=True, page=None):
        extra = self._build_extra(original, qtype, page)
        prompt = ANSWER_PROMPT.format(
            guide=TYPE_GUIDE[qtype],
            extra=(extra + "\n") if extra else "",
            context=build_context(usable),
            history=self.history_text(short=True),
            question=question,
        )
        image_parts = collect_image_parts(usable)
        temp = temperature_for(qtype)
        sys_p = system_prompt(self.strict)
        if stream:
            reply = stream_llm(self.client, LLM_MODEL, prompt, system=sys_p,
                               temperature=temp, image_parts=image_parts)
        else:
            reply = call_llm(self.client, LLM_MODEL, prompt, system=sys_p,
                             temperature=temp, image_parts=image_parts)

        issues = verify_answer(question, reply, qtype, usable, strict=self.strict)
        if issues:
            if self.debug:
                print(f"  [debug] verification issues: {issues}")
            repair_prompt = VERIFY_REPAIR_PROMPT.format(
                question=question,
                guide=TYPE_GUIDE[qtype],
                extra=(extra + "\n") if extra else "",
                issues="\n".join(f"- {iss}" for iss in issues),
                context=build_context(usable),
                reply=reply,
            )
            try:
                repaired = call_llm(self.client, LLM_MODEL, repair_prompt, system=sys_p,
                                    temperature=0.0, image_parts=image_parts)
                if repaired:
                    reply = repaired
                    if stream:
                        print("\n[Verified & completed answer:]")
                        print(reply)
            except RuntimeError:
                pass
        final = clean_invalid_citations(plain_math(reply), usable)
        if stream and plain_math(reply) != reply:
            print("\n[Plain-text version:]")
            print(final)
        return final

    def answer_question(self, question, original, rewritten, forced_qtype=None):
        ref = self.page_reference(original)       # "same page question 2", "next page", "and page 12?"
        page, prefer = ref if ref else (detect_page(question), None)
        usable = None
        if page is not None:
            if detect_page(question) != page:
                question = f"{question.rstrip('?. ')} (page {page})"
            kind, payload = self.page_lookup(question, page, prefer)
            if kind == "reply":
                print(payload)
                return payload
            if kind == "hits":
                qtype, usable = (forced_qtype or question_type(question)), payload
            else:
                page = None                       # no such page reference: normal search
        if usable is None:
            self.last_page = None                 # a normal question: we are no longer "on a page"
            try:
                qtype, usable = self.retrieve(question, forced_qtype=forced_qtype)
            except RuntimeError as e:
                print(e)
                return str(e)
        if not usable:
            reply = self.general_answer(question)
            if reply:
                return reply
            print(NO_MATCH)
            return NO_MATCH
        self.last_question = question
        self.last_qtype = qtype

        if not self.use_llm:
            return show_passages(usable, "Here is what your documents say about that:")

        key = cache_key(question, usable, self.strict)
        cache = load_json(CACHE_FILE)
        extra_style = style_hint(original)
        if not rewritten and not extra_style and key in cache:
            print(cache[key])
            return self.sources_line(usable, cache[key])

        try:
            reply = self._generate_verified(question, original, qtype, usable, stream=True, page=page)
        except RuntimeError:
            return show_passages(usable, "I can't write a full answer right now, "
                                         "but this is what your documents say:")
        if not rewritten and not extra_style:
            cache[key] = reply
            save_json(CACHE_FILE, cache)
        return self.sources_line(usable, reply)

    def check_consistency(self, question, runs=3):
        """Run the same question N times (uncached) and report accuracy, completeness & consistency."""
        if not self.use_llm:
            print("Consistency check requires LLM mode (remove --no-llm).")
            return None
        qtype, usable = self.retrieve(question)
        if not usable:
            print(NO_MATCH)
            return None
        replies, issue_lists, token_sets = [], [], []
        for idx in range(1, runs + 1):
            reply = self._generate_verified(question, question, qtype, usable, stream=False)
            issues = verify_answer(question, reply, qtype, usable, strict=self.strict)
            replies.append(reply)
            issue_lists.append(issues)
            token_sets.append(terms(re.sub(r"\[\d+\]", " ", reply)) | _extract_numbers(reply))
            status = "PASS" if not issues else f"WARN ({'; '.join(issues)})"
            print(f"  [Run {idx}/{runs}] {status}")

        base = token_sets[0]
        overlaps = [len(base & ts) / len(base | ts) if (base | ts) else 1.0 for ts in token_sets]
        avg_consistency = sum(overlaps) / len(overlaps)
        passed = sum(1 for iss in issue_lists if not iss)
        best_idx = min(range(len(replies)), key=lambda i: (len(issue_lists[i]), -len(token_sets[i])))
        print(f"  [Consistency summary] {passed}/{runs} complete & verified | "
              f"similarity: {avg_consistency * 100:.1f}%")
        print(f"\n{replies[best_idx]}")
        return self.sources_line(usable, replies[best_idx])

    def sources_line(self, usable, reply):
        """List only the passages the answer cited AND that support the citing sentence."""
        cited = supported_citations(reply, usable)
        if self.debug:
            raw = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply)})
            print(f"  [debug] cited {raw}, supported {cited}")
        labels = []
        for n in cited:
            if label_of(usable[n - 1]) not in labels:
                labels.append(label_of(usable[n - 1]))
        if labels:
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
    p.add_argument("--strict", action="store_true",
                   help="documents only: the assistant never adds general knowledge")
    p.add_argument("--collection", nargs="+", help="search only these collections")
    p.add_argument("--debug", action="store_true", help="show distances, scores and what was sent")
    p.add_argument("--consistency", type=int, default=0,
                   help="run each question N times to check consistency and completeness")
    a = p.parse_args()

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit(f"GEMINI_API_KEY not found in {BASE_DIR / '.env'}")
    client = genai.Client(api_key=key)
    bot = Assistant(client, use_llm=not a.no_llm, auto_update=not a.no_auto_update,
                    collections=a.collection, debug=a.debug, strict=a.strict or STRICT_DEFAULT)

    print(f"{NAME}: Hi! Ask me anything."
          + ("  [search-only mode]" if a.no_llm else "")
          + ("  [documents-only mode]" if bot.strict else "")
          + (f"  [consistency x{a.consistency}]" if a.consistency > 1 else ""))
    if not a.no_auto_update:
        bot.update_documents()
    print(f"{NAME}: (/docs lists documents, /update reads new files, "
          f"/consistency <q> tests stability, /reset starts over, Enter quits)")

    while True:
        try:
            message = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{NAME}: Bye!")
            break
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
        if message.startswith("/consistency"):
            q = message[12:].strip()
            if not q:
                print(f"{NAME}: Use /consistency <your question>")
            else:
                runs = max(2, a.consistency or 3)
                print(f"{NAME}: Checking consistency across {runs} runs...")
                try:
                    bot.check_consistency(q, runs=runs)
                except RuntimeError as e:
                    print(f"\n[Problem] {e}")
            continue
        if message == "/reset":
            bot.history.clear()
            bot.last_question = None
            bot.last_qtype = "general"
            bot.last_page = None
            print(f"{NAME}: Fresh start!")
            continue
        print(f"{NAME}: ", end="", flush=True)
        start = time.time()
        try:
            if a.consistency > 1:
                print()
                bot.check_consistency(message, runs=a.consistency)
            else:
                bot.say(message)
        except RuntimeError as e:
            print(f"\n[Problem] {e}")
        print(f"  [{time.time() - start:.1f}s]")


if __name__ == "__main__":
    main()