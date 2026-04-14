# ============================
# backend.py  (FINAL VERSION + SAFE transcript/latest)
# ============================

from fastapi import FastAPI, UploadFile, File, Body
from fastapi.middleware.cors import CORSMiddleware
import whisper
import tempfile
from pathlib import Path
from datetime import datetime
import os
import requests
import uvicorn
import json
import time
from transformer_aslg.inference_final import predict_gloss
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import random

app = FastAPI()

# Static video directory
app.mount("/videos", StaticFiles(directory="data/video"), name="videos")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Whisper ASR
model = whisper.load_model("base")

# Data directories
TRANSCRIPT_DIR = Path("data/transcripts")
GLOSS_DIR = Path("data/gloss")
TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
GLOSS_DIR.mkdir(parents=True, exist_ok=True)

# ngrok
NGROK_BASE = "https://hye-taintless-earl.ngrok-free.dev"

# ========================================
# 1️⃣  Whisper: Audio → Transcript
# ========================================
@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Convert uploaded audio to English text via Whisper."""

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    result = model.transcribe(tmp_path)
    transcript = result["text"].strip()

    if not transcript:
        return {
            "text": "",
            "message": "⚠️ No speech detected. Transcript not saved.",
            "file_path": None
        }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    transcript_path = TRANSCRIPT_DIR / f"whisper_output_{timestamp}.txt"
    transcript_path.write_text(transcript, encoding="utf-8")

    return {
        "text": transcript,
        "file_path": str(transcript_path.resolve()),
        "message": "✅ Transcription successful and saved."
    }


# ========================================
# 2️⃣ Latest transcript helper
# ========================================
def get_latest_transcript() -> Path:
    txt_files = list(TRANSCRIPT_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError("No transcript files found.")
    return max(txt_files, key=os.path.getmtime)


# ========================================
# 3️⃣ Perplexity API — Text → Gloss
# ========================================
def text_to_gloss_online(plain_text: str) -> str:
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        raise EnvironmentError("PERPLEXITY_API_KEY not set.")

    url = "https://api.perplexity.ai/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    system_prompt = (
        "You are an expert ASL linguistics assistant. "
        "Translate English text into American Sign Language gloss. "
        "Output only the gloss, in uppercase, without punctuation mark or explanation or dash in between."
        "Don't give me the gloss that exceed the number of word I gave you"
        "Just translate what I gave you to ASL gloss."
        "'Take this medicine twice a day.' → 'THIS MEDICINE TAKE DAY TWICE'."
        "'You need a blood test.' → 'YOU NEED BLOOD TEST'."
        "'Your blood pressure is high.' → 'YOUR BLOOD PRESSURE HIGH'."
    )

    payload = {
        "model": "sonar",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": plain_text}
        ],
        "temperature": 0.0
    }

    resp = requests.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip().upper()


def text_to_gloss(text: str) -> str:
    try:
        return text_to_gloss_online(text)
    except Exception as e:
        print("⚠️ Perplexity error → using offline model:", e)
        return predict_gloss(text)


# ========================================
# 4️⃣ /gloss — return gloss + filename
# ========================================
@app.post("/gloss")
async def generate_gloss(payload: dict = Body(None)):
    """
    Generate ASL gloss from JSON text input OR fall back to latest transcript.
    Always returns: gloss + unique filename.
    """

    input_text = None

    # Option 1 — frontend text
    if payload and "text" in payload and payload["text"].strip():
        input_text = payload["text"].strip()
        print("📝 Received text from frontend.")

    # Option 2 — fallback latest transcript file
    if not input_text:
        try:
            latest_file = get_latest_transcript()
            input_text = latest_file.read_text(encoding="utf-8").strip()
            print("📄 Loaded latest transcript file.")
        except FileNotFoundError:
            return {"error": "No transcript found."}

    if not input_text:
        return {"error": "Transcript is empty."}

    gloss = text_to_gloss(input_text)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gloss_path = GLOSS_DIR / f"asl_output_{timestamp}.txt"
    gloss_path.write_text(gloss, encoding="utf-8")

    return {
        "input_text": input_text,
        "gloss": gloss,
        "gloss_filename": gloss_path.name
    }


# ========================================
# 5️⃣ Gloss → Video Mapping
# ========================================
def map_gloss_to_videos(gloss: str):
    """
    NEW VERSION:
    - Supports multi-word phrases (longest match first)
    - Falls back to single-word keys
    - Uses fallback videos when missing
    """
    mapping_path = Path("data/gloss_map.json")
    if not mapping_path.exists():
        raise FileNotFoundError("gloss_map.json missing.")

    video_map = json.loads(mapping_path.read_text(encoding="utf-8"))

    fallbacks = video_map.get("FALLBACKS", [])
    real_urls = set(video_map.values()) - set(fallbacks)

    used_urls = set()
    result_sequence = []
    missing_words = []

    # 🔥 Extract all keys except FALLBACKS and sort by length (longest phrase first)
    phrase_keys = sorted(
        [k for k in video_map.keys() if k != "FALLBACKS"],
        key=lambda x: len(x.split()),
        reverse=True
    )

    words = gloss.split()
    i = 0

    def get_unique_fallback():
        available = [
            url for url in fallbacks
            if url not in used_urls and url not in real_urls
        ]
        return random.choice(available) if available else None

    # 🔥 Smart phrase scanning
    while i < len(words):
        matched = False

        # Try longest phrase → shortest phrase
        for pk in phrase_keys:
            key_words = pk.split()
            L = len(key_words)

            # If phrase won’t fit at end, skip
            if i + L > len(words):
                continue

            # Check if phrase matches EXACTLY
            if words[i:i+L] == key_words:
                url = video_map.get(pk)

                # If URL reused → fallback
                if url in used_urls:
                    fb = get_unique_fallback()
                    if fb:
                        result_sequence.append({"word": pk, "video_url": fb})
                        used_urls.add(fb)
                    else:
                        missing_words.append(pk)
                else:
                    result_sequence.append({"word": pk, "video_url": url})
                    used_urls.add(url)

                i += L
                matched = True
                break

        # No phrase matched → single word fallback
        if not matched:
            word = words[i]

            if word in video_map:
                url = video_map[word]
                if url in used_urls:
                    fb = get_unique_fallback()
                    if fb:
                        result_sequence.append({"word": word, "video_url": fb})
                        used_urls.add(fb)
                    else:
                        missing_words.append(word)
                else:
                    result_sequence.append({"word": word, "video_url": url})
                    used_urls.add(url)
            else:
                fb = get_unique_fallback()
                if fb:
                    result_sequence.append({"word": word, "video_url": fb})
                    used_urls.add(fb)
                else:
                    missing_words.append(word)

            i += 1

    return {
        "sequence": result_sequence,
        "missing": missing_words
    }



# ========================================
# 6️⃣ /gloss/videos — accept filename, return video sequence
# ========================================
@app.post("/gloss/videos")
async def generate_gloss_videos(payload: dict = Body(None)):

    if not payload or "gloss_filename" not in payload:
        return JSONResponse({"error": "Missing gloss_filename"}, status_code=400)

    fname = payload["gloss_filename"]
    gloss_path = GLOSS_DIR / fname

    if not gloss_path.exists():
        return JSONResponse({"error": f"Gloss file not found: {fname}"}, status_code=404)

    gloss_text = gloss_path.read_text(encoding="utf-8").strip().upper()

    result = map_gloss_to_videos(gloss_text)

    return {
        "gloss": gloss_text,
        "videos": result["sequence"],
        "missing": result["missing"],
        "timestamp": time.time()
    }


# ========================================
# 7️⃣ /transcript/latest  (SAFE VERSION)
# ========================================
@app.get("/transcript/latest")
async def get_latest_transcript_text():
    """
    Safe version: never crashes even when the folder is empty.
    """
    try:
        latest = get_latest_transcript()
        text = latest.read_text(encoding="utf-8").strip()
        return {"file": str(latest), "text": text}
    except FileNotFoundError:
        return {"file": None, "text": ""}


# ========================================
# 8️⃣ Run
# ========================================
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
