import io
import os
import re
import wave
import time
import subprocess
import sys

import sounddevice as sd
from google import genai
from google.genai import types

import generate_answer as chat      # must be the updated chat.py (it provides chat.plain_math)


# ==========================================
# CONFIGURATION
# ==========================================

SAMPLE_RATE = 16000

# Automatic recording settings
SILENCE_DURATION = 1.5
MAX_RECORD_SECONDS = 30
WAIT_FOR_SPEECH_SECONDS = 8
MIN_SPEECH_SECONDS = 0.5
ENERGY_THRESHOLD = 500

# Voice response settings
MAX_SPEECH_WORDS = 60
MAX_SPEECH_LINES = 5
SUMMARY_SENTENCES = 3


# ==========================================
# 1. AUTOMATIC VOICE RECORDING
# ==========================================

def record():
    print("\n[VOICE 1/5] Listening... Start speaking.", flush=True)

    frames = []
    speech_started = False
    silence_start = None

    block_size = int(SAMPLE_RATE * 0.1)
    start_time = time.perf_counter()
    speech_start = None

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                            blocksize=block_size) as stream:
            while True:
                audio, overflowed = stream.read(block_size)
                if overflowed:
                    print("Warning: Audio input overflow.", flush=True)

                frames.append(audio.copy())

                # Microphone volume
                volume = float((audio.astype("float32") ** 2).mean() ** 0.5)
                elapsed = time.perf_counter() - start_time

                # Beginning of speech
                if volume > ENERGY_THRESHOLD:
                    if not speech_started:
                        speech_started = True
                        speech_start = time.perf_counter()
                        print("[VOICE 1/5] Speech detected...", flush=True)
                    silence_start = None

                # Silence after speech
                elif speech_started:
                    if silence_start is None:
                        silence_start = time.perf_counter()

                    if time.perf_counter() - silence_start >= SILENCE_DURATION:
                        if silence_start - speech_start >= MIN_SPEECH_SECONDS:
                            print("[VOICE 1/5] Silence detected. Stopping recording.", flush=True)
                            break

                # No speech started within the waiting period
                elif elapsed >= WAIT_FOR_SPEECH_SECONDS:
                    print("[VOICE 1/5] No speech detected. Please try again.", flush=True)
                    return None

                # Maximum recording duration
                if elapsed >= MAX_RECORD_SECONDS:
                    print("[VOICE 1/5] Maximum recording time reached.", flush=True)
                    break

    except Exception as e:
        print(f"Microphone recording failed: {e}", flush=True)
        return None

    if not speech_started:
        return None

    audio_data = b"".join(frame.tobytes() for frame in frames)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio_data)

    print(f"[VOICE 1/5] Recording completed ({time.perf_counter() - start_time:.2f}s)", flush=True)
    return buf.getvalue()


# ==========================================
# 2. SPEECH TO TEXT
# ==========================================

def transcribe(client, wav_bytes):
    print("[VOICE 2/5] Converting speech to text...", flush=True)
    start = time.perf_counter()

    resp = client.models.generate_content(
        model=chat.ROUTER_MODEL,
        contents=[
            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            "Transcribe this speech exactly. Output only the spoken words. "
            "If there is no speech, output nothing."
        ]
    )

    question = (resp.text or "").strip()
    print(f"[VOICE 2/5] Transcription completed ({time.perf_counter() - start:.2f}s)", flush=True)
    return question


# ==========================================
# 3. CLEAN ANSWER FOR SPEECH
# ==========================================

SYMBOLS_TO_WORDS = {
    "×": " times ",
    "÷": " divided by ",
    "≠": " is not equal to ",
    "≤": " is less than or equal to ",
    "≥": " is greater than or equal to ",
    "≈": " is approximately ",
    "=": " equals ",
    "+": " plus ",
    "±": " plus or minus ",
    "²": " squared",
    "³": " cubed",
    "√": " square root of ",
    "π": " pi ",
    "°": " degrees",
    "△": " triangle ",
    "∠": " angle ",
    "∥": " is parallel to ",
    "⊥": " is perpendicular to ",
    "∴": " therefore ",
    "→": " gives ",
    "%": " percent",
}


def clean_for_speech(text):
    # 1. Same LaTeX -> plain-text conversion used on screen, so no $ or \frac reaches the speaker
    text = chat.plain_math(text)

    # 2. Remove citation references like [1] or [1, 3]
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)

    # 3. Money
    text = re.sub(r"₹\s*(\d[\d,]*(?:\.\d+)?)", r"\1 rupees", text)
    text = re.sub(r"\$\s*(\d[\d,]*(?:\.\d+)?)", r"\1 dollars", text)
    text = text.replace("$", "")                      # any stray leftover dollar sign

    # 4. Markdown formatting
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)
    text = re.sub(r"[`_\\]", "", text)
    text = re.sub(r"^\s*[-•*]\s+", "", text, flags=re.M)      # bullet markers

    # 5. Fractions and ranges: 10/100 -> 10 divided by 100, 2023-24 -> 2023 to 24
    text = re.sub(r"(?<=\d)\s*/\s*(?=\d)", " divided by ", text)
    text = re.sub(r"(?<=\d)-(?=\d)", " to ", text)

    # 6a. Say variable runs letter by letter: xyz -> x y z (before the minus rule so "xy - yz" works)
    text = re.sub(r"(?<![A-Za-z])([xyz]{2,3})(?![A-Za-z])", lambda m: " ".join(m.group(1)), text)

    # 6b. Minus sign: 144 - 54, x³-3xyz, 2(a)-b   (but not hyphens inside words)
    text = re.sub(r"(?:(?<=\d)|(?<=\))|(?<=²)|(?<=³)|(?<=[^A-Za-z][a-z]))\s*-\s*(?=[\w(√])",
                  " minus ", text)
    text = re.sub(r"(?<![\w)])-(?=\d)", " minus ", text)       # negative numbers: -5

    # 7. Mathematical symbols -> words
    for symbol, spoken in SYMBOLS_TO_WORDS.items():
        text = text.replace(symbol, spoken)

    # 8. Tidy spaces and make every line a sentence
    lines = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        if line[-1] not in ".!?:;":
            line += "."
        lines.append(line)

    return "\n".join(lines)


# ==========================================
# 4. CHECK ANSWER LENGTH
# ==========================================

def is_short_answer(cleaned_text):
    lines = [ln for ln in cleaned_text.splitlines() if ln.strip()]
    words = cleaned_text.split()
    return len(lines) <= MAX_SPEECH_LINES and len(words) <= MAX_SPEECH_WORDS


# ==========================================
# 5. FALLBACK SUMMARY
# ==========================================

def fallback_summary(cleaned_text):
    lines = [ln for ln in cleaned_text.splitlines() if ln.strip()]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(lines)) if s.strip()]
    picked = sentences[:SUMMARY_SENTENCES]

    answer_lines = [ln for ln in lines if re.match(r"^answer\s*(:|equals)", ln, re.I)]
    if answer_lines and answer_lines[-1] not in picked:
        picked.append(answer_lines[-1])

    return " ".join(picked)


# ==========================================
# 6. SUMMARIZE LONG ANSWERS FOR SPEECH
# ==========================================

def summarize_for_speech(client, question, reply):
    prompt = (
        "Summarize the following answer for a voice assistant.\n"
        f"- Use 2 to {SUMMARY_SENTENCES} short sentences.\n"
        f"- Keep it under {MAX_SPEECH_WORDS} words.\n"
        "- Give the main answer first.\n"
        "- Preserve important facts, numbers and results.\n"
        "- Do not invent information.\n"
        "- Plain text only: no citations, no markdown, no LaTeX, no $ signs.\n\n"
        f"Question: {question}\n"
        f"Full answer:\n{chat.plain_math(reply)}\n\n"
        "Spoken summary:"
    )

    try:
        print("[VOICE 4/5] Creating short voice summary...", flush=True)
        start = time.perf_counter()

        resp = client.models.generate_content(
            model=chat.ROUTER_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )

        summary = clean_for_speech((resp.text or "").strip())

        if summary:
            print(f"[VOICE 4/5] Summary completed ({time.perf_counter() - start:.2f}s)", flush=True)
            return " ".join(summary.splitlines())

        print("Gemini returned an empty summary.", flush=True)

    except Exception as e:
        print(f"Summary generation failed: {e}", flush=True)

    print("Using fallback summary.", flush=True)
    return fallback_summary(clean_for_speech(reply))


# ==========================================
# 7. PREPARE VOICE RESPONSE
# ==========================================

def prepare_voice_reply(client, question, reply):
    print("[VOICE 4/5] Preparing answer for speech...", flush=True)

    cleaned = clean_for_speech(reply or "")
    if not cleaned:
        return ""

    if is_short_answer(cleaned):
        print("Short answer: using the complete answer.", flush=True)
        return " ".join(cleaned.splitlines())

    return summarize_for_speech(client, question, reply)


# ==========================================
# 8. TEXT TO SPEECH
# ==========================================

def speak(text):
    code = (
        "import sys, pyttsx3\n"
        "e = pyttsx3.init()\n"
        "e.setProperty('rate', 150)\n"
        "e.say(sys.argv[1])\n"
        "e.runAndWait()\n"
    )
    subprocess.run([sys.executable, "-c", code, text], check=True)


# ==========================================
# 9. MAIN VOICE CHATBOT
# ==========================================

def main():
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    bot = chat.Assistant(
        client,
        use_llm=True,
        auto_update=False,
        collections=None            # search every collection (was ["textbook_chunks"])
    )

    print("\nVoice bot ready!")
    print("Press Enter to speak. Type q + Enter to quit.")

    while True:
        user_input = input("\n[Enter to speak] ").strip().lower()

        if user_input == "q":
            print("Voice chatbot closed.")
            break

        total_start = time.perf_counter()

        try:
            # STEP 1: Automatic recording
            wav_bytes = record()
            if wav_bytes is None:
                continue

            # STEP 2: Speech transcription
            question = transcribe(client, wav_bytes)
            if not question:
                print("I didn't hear anything. Try again.", flush=True)
                continue

            print(f"\nYou said: {question}", flush=True)

            # STEP 3: RAG answer (bot.say already prints the answer as it streams)
            print("\n[VOICE 3/5] Getting answer from RAG chatbot...", flush=True)
            rag_start = time.perf_counter()

            reply = bot.say(question)

            print(f"\n[VOICE 3/5] RAG answer received ({time.perf_counter() - rag_start:.2f}s)", flush=True)

            # STEP 4: Prepare the spoken version
            spoken = prepare_voice_reply(client, question, reply)
            print("Voice reply:", repr(spoken), flush=True)

            # STEP 5: Speak
            if spoken and spoken.strip():
                print("[VOICE 5/5] Speaking answer...", flush=True)
                speech_start = time.perf_counter()
                speak(spoken)
                print(f"[VOICE 5/5] Speech completed ({time.perf_counter() - speech_start:.2f}s)", flush=True)
            else:
                print("No speech text was generated.", flush=True)

            print(f"\nTotal voice response time: {time.perf_counter() - total_start:.2f} seconds", flush=True)

        except Exception as e:
            print(f"\nAnswer or speech generation failed: {e}", flush=True)


if __name__ == "__main__":
    main()