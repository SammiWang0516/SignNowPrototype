from fastapi import FastAPI, UploadFile, File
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

app = FastAPI()

# ========================================
# CONFIGURATION
# ========================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = whisper.load_model("base")

# Base folders
TRANSCRIPT_DIR = Path("data/transcripts")
GLOSS_DIR = Path("data/gloss")
TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
GLOSS_DIR.mkdir(parents=True, exist_ok=True)

# ========================================
# 1️⃣  Whisper: Audio → Text
# ========================================
@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Convert uploaded audio to English text via Whisper."""
    # Save temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # Run transcription
    result = model.transcribe(tmp_path)
    transcript = result["text"].strip()

    # ⚠️ Check if transcription is empty (no speech or silence)
    if not transcript:
        return {
            "text": "",
            "message": "⚠️ No speech detected. Transcript not saved.",
            "file_path": None
        }

    # Save transcript only when text exists
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    transcript_path = TRANSCRIPT_DIR / f"whisper_output_{timestamp}.txt"
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    return {
        "text": transcript,
        "file_path": str(transcript_path.resolve()),
        "message": "✅ Transcription successful and saved."
    }

# ========================================
# 2️⃣  Perplexity: Text → ASL Gloss
# ========================================
def get_latest_transcript() -> Path:
    """Find the most recently modified transcript file."""
    txt_files = list(TRANSCRIPT_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError("No transcript files found in data/transcripts/")
    latest_file = max(txt_files, key=os.path.getmtime)
    return latest_file


def text_to_gloss_online(plain_text: str) -> str:
    """Convert plain English text into ASL gloss via Perplexity API."""
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        raise EnvironmentError("Please set PERPLEXITY_API_KEY environment variable.")

    url = "https://api.perplexity.ai/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    system_prompt = (
        "You are an expert ASL linguistics assistant. "
        "Translate English text into American Sign Language gloss. "
        "Output only the gloss, in uppercase, without punctuation or explanation. "
        "Example: 'Nice to meet you.' → NICE MEET-YOU. "
        "If homophones appear, change one to its semantic equivalent: "
        "Example: 'I fall during fall.' → I FALL DURING AUTUMN."
    )

    payload = {
        "model": "sonar",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": plain_text}
        ],
        "temperature": 0.0,
        "max_tokens": 100
    }

    response = requests.post(url, headers=headers, json=payload)
    response.raise_for_status()
    data = response.json()
    gloss = data["choices"][0]["message"]["content"].strip().upper()
    return gloss

def text_to_gloss(plain_text: str) -> str:
    """Try online API; fall back to local offline model."""
    try:
        return text_to_gloss_online(plain_text)
    except Exception as e:
        print("⚠️ Perplexity unavailable, using offline gloss model:", e)
        return predict_gloss(plain_text)

@app.post("/gloss")
async def generate_gloss():
    """
    Find the latest transcript file, translate its content into ASL gloss,
    and save the gloss in data/gloss/ with a timestamped name.
    """
    latest_file = get_latest_transcript()
    with open(latest_file, "r", encoding="utf-8") as f:
        text = f.read().strip()

    gloss = text_to_gloss(text)

    # Save gloss
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gloss_path = GLOSS_DIR / f"asl_output_{timestamp}.txt"
    with open(gloss_path, "w", encoding="utf-8") as f:
        f.write(gloss)

    return {
        "model_used": "online" if "http" in str(gloss).lower() else "offline",
        "source_transcript": str(latest_file.resolve()),
        "gloss": gloss,
        "gloss_path": str(gloss_path.resolve()),
    }

# ========================================
# Mapping: ASL Gloss → Videos
# ========================================

def map_gloss_to_videos(gloss: str):
    """
    Map ASL gloss words to their corresponding video URLs
    using the data/gloss_map.json file.
    """
    mapping_path = Path("data/gloss_map.json")

    if not mapping_path.exists():
        raise FileNotFoundError("gloss_map.json not found in data/")

    with open(mapping_path, "r", encoding="utf-8") as f:
        video_map = json.load(f)

    words = gloss.split()
    sequence = []
    missing = []

    for word in words:
        # If word exists in mapping, append the URL
        if word in video_map:
            sequence.append({
                "word": word,
                "video_url": video_map[word]
            })
        else:
            missing.append(word)

    return {
        "sequence": sequence,
        "missing": missing
    }

# ========================================
# Video Output: Video Database → Output
# ========================================

@app.post("/gloss/videos")
async def generate_gloss_videos():
    """
    1. Find latest gloss output file.
    2. Read gloss text.
    3. Map each word to corresponding video link.
    4. Return JSON sequence for frontend playback.
    """
    # Locate latest gloss file
    gloss_files = list(GLOSS_DIR.glob("*.txt"))
    if not gloss_files:
        return JSONResponse({"error": "No gloss file found."}, status_code=404)

    latest_gloss = max(gloss_files, key=os.path.getmtime)
    with open(latest_gloss, "r", encoding="utf-8") as f:
        gloss_text = f.read().strip().upper()

    # Map to videos
    mapping_result = map_gloss_to_videos(gloss_text)

    # For debugging in terminal
    print("🎬 Gloss:", gloss_text)
    print("🎞️ Sequence:", [x["word"] for x in mapping_result["sequence"]])
    print("🚫 Missing:", mapping_result["missing"])

    return JSONResponse({
        "gloss": gloss_text,
        "videos": mapping_result["sequence"],
        "missing": mapping_result["missing"],
        "timestamp": time.time()
    })


# ========================================
# Run server
# ========================================
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)

