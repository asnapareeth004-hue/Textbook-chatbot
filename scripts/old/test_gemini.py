"""
test_gemini.py  -  checks that your Gemini API key and the google-genai library work.

Test 1: a simple text question
Test 2: describe the first extracted textbook image found in output/images/

Run from the project folder:
    python scripts/test_gemini.py
"""

import mimetypes
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# ----------------------------------------------------------------------
# Load the API key from the .env file in the project folder
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
# If this model name stops working, set GEMINI_MODEL in .env to a current one
# (see https://ai.google.dev/gemini-api/docs/models)
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not API_KEY or API_KEY.startswith("paste_your"):
    print("ERROR: GEMINI_API_KEY not found.")
    print(f"Check that this file exists and contains your key: {BASE_DIR / '.env'}")
    sys.exit(1)

client = genai.Client(api_key=API_KEY)
print(f"Using model: {MODEL}\n")

def list_available_models():
    """Ask Google which models YOUR API key can use for generating text."""
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            names.append(m.name.replace("models/", ""))
    return sorted(names)


def discover_fallbacks():
    """Pick 'flash' text models from the live list (skips image/audio/live variants)."""
    skip = ("image", "tts", "live", "audio", "embedding", "robotics", "computer-use")
    try:
        found = [n for n in list_available_models()
                 if "flash" in n and not any(s in n for s in skip)]
    except Exception as e:
        print(f"  (could not list models: {e})")
        found = []
    return found


# Optional: set GEMINI_FALLBACK_MODELS=model_a,model_b in .env to choose backups yourself.
# If not set, backups are discovered automatically from the models your key can use.
_env_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
FALLBACKS = [m.strip() for m in _env_fallbacks.split(",") if m.strip()]


def ask_gemini(contents, retries=4):
    """Call Gemini. Retries on 503 (busy) and 429 (rate limit) with growing waits,
    then tries the fallback models."""
    global FALLBACKS
    if not FALLBACKS:
        FALLBACKS = discover_fallbacks()
    models = [MODEL] + [m for m in FALLBACKS if m != MODEL][:3]  # at most 3 backups
    for model in models:
        for attempt in range(1, retries + 1):
            try:
                response = client.models.generate_content(model=model, contents=contents)
                if model != MODEL:
                    print(f"(answered by backup model: {model})")
                return response.text.strip()
            except errors.ServerError as e:  # 5xx: server busy / overloaded
                wait = 2 ** attempt  # 2, 4, 8, 16 seconds
                print(f"  {model} is busy ({e.code}). Retry {attempt}/{retries} in {wait}s...")
                time.sleep(wait)
            except errors.ClientError as e:
                if e.code == 429:  # rate limit / quota
                    wait = 15 * attempt
                    print(f"  Rate limit hit. Retry {attempt}/{retries} in {wait}s...")
                    time.sleep(wait)
                elif e.code == 404:  # model name not available
                    print(f"  Model '{model}' not found. Trying next model...")
                    break
                else:
                    raise
        print(f"  Giving up on {model}.")
    raise RuntimeError("All Gemini models are busy or unavailable. Try again in a few minutes.")


# ----------------------------------------------------------------------
# Test 1: text only
# ----------------------------------------------------------------------
def test_text():
    print("--- Test 1: text ---")
    answer = ask_gemini("Reply in one short sentence: what is 2 + 3?")
    print("Gemini says:", answer)


# ----------------------------------------------------------------------
# Test 2: describe one textbook image
# ----------------------------------------------------------------------
def find_first_image():
    image_root = BASE_DIR / "output" / "images"
    if not image_root.exists():
        return None
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        found = sorted(image_root.rglob(ext))
        if found:
            return found[0]
    return None


def test_image():
    print("\n--- Test 2: image description ---")
    image_path = find_first_image()
    if image_path is None:
        print("No images found in output/images/. Skipping (run extract_textbook.py first).")
        return

    print(f"Image: {image_path.relative_to(BASE_DIR)}")
    mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
    image_bytes = image_path.read_bytes()

    prompt = (
        "First say Good morning Asna. "
        "This image is from a school mathematics textbook. "
        "Describe what it shows in one or two simple sentences. "
        "If objects are shown, say how many only if you can count them clearly. "
        "Mention any visible text or numbers."
    )

    answer = ask_gemini([
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        prompt,
    ])
    print("Gemini says:", answer)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    if "--list" in sys.argv:
        print("Models your API key can use:")
        for name in list_available_models():
            print("  ", name)
        sys.exit(0)
    try:
        test_text()
        test_image()
        print("\nSUCCESS: Gemini is working.")
    except Exception as e:
        print(f"\nFAILED: {type(e).__name__}: {e}")
        print("\nCommon causes:")
        print(" - Wrong or expired API key in .env")
        print(" - Model name not available (set GEMINI_MODEL in .env)")
        print(" - No internet connection, or the free-tier quota is used up")
        sys.exit(1)
