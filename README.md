# SignNow

<p align="center">
  <img src="assets/welcome_signNowLogo.png" alt="SignNow Logo" width="180"/>
</p>

A real-time audio-to-ASL (American Sign Language) translation application designed for accessibility in healthcare, transportation, and educational settings. SignNow converts spoken English into ASL gloss notation and plays back the corresponding sign language video sequences.

## What It Does

1. **Record** — User speaks into the microphone
2. **Transcribe** — Audio is transcribed to English text via OpenAI Whisper (runs locally)
3. **Translate to Gloss** — English text is converted to ASL gloss notation via Perplexity API (with an offline transformer as fallback)
4. **Play Videos** — Gloss words are mapped to pre-recorded sign language video clips and played back sequentially

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Speech-to-Text | OpenAI Whisper (base model, local) |
| Gloss Translation | Perplexity API (`sonar` model) / offline transformer (fallback) |
| Offline ML Model | PyTorch Transformer (encoder-decoder) |
| Frontend | Vanilla HTML/CSS/JavaScript (ES6 modules) |
| Video Hosting | GitHub (yuehchloe/sign-language-datasets) |
| Tunneling | ngrok (for mobile device access) |

## Project Structure

```
SignNowPrototype/
├── backend.py                     # FastAPI server — transcription, gloss, video mapping
├── requirements.txt               # Python dependencies
├── index.html                     # Redirect to welcome page
├── css/
│   ├── globals.css                # Global styles
│   └── styleguide.css             # Design system / tokens
├── js/
│   ├── record.js                  # Microphone recording & transcription
│   ├── gloss.js                   # Gloss generation & sequential video playback
│   └── video.js                   # Video player utilities
├── pages/
│   ├── welcome/                   # Splash/landing screen
│   ├── language_select/           # Language selection (ASL / BSL / PSL)
│   ├── record/                    # Home screen with microphone button
│   ├── record_pause/              # Recording-in-progress screen
│   ├── video/                     # Translation output + video playback
│   ├── history/                   # Past translation history
│   └── history_video/             # Replay a saved translation
├── assets/                        # Images, icons, SVGs
├── data/
│   ├── gloss_map.json             # Gloss word/phrase → video URL mapping (~130 entries)
│   ├── asl-video-mapping.json     # Alternative mapping file
│   ├── transcripts/               # Timestamped Whisper transcript files
│   ├── gloss/                     # Timestamped ASL gloss output files
│   └── video/                     # Local video file storage
└── transformer_aslg/
    ├── inference_final.py         # Offline transformer model + 97 linguistic rules
    └── results/
        ├── transformer_model.pt           # Trained model weights (git-ignored)
        └── transformer_model.pt.vocab.json  # Encoder/decoder vocabularies
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/transcribe` | Audio file → Whisper → English transcript |
| `POST` | `/gloss` | English text → ASL gloss (Perplexity or offline model) |
| `POST` | `/gloss/videos` | Gloss filename → ordered list of video URLs |
| `GET` | `/transcript/latest` | Returns the most recently generated transcript |

## Setup

### Prerequisites

- Python 3.11+ with `pip`
- A Perplexity API key (optional — offline model is used as fallback)
- ngrok (optional — only needed to test on a physical mobile device)

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> The trained model weights (`transformer_model.pt`) are git-ignored. Obtain them separately and place them in `transformer_aslg/results/`.

### Run the server

```bash
source .venv/bin/activate
PERPLEXITY_API_KEY=your_key_here uvicorn backend:app --reload
```

The server starts at `http://127.0.0.1:8000`. Open `index.html` (or any page under `pages/`) directly in a browser, or serve it statically.

### Mobile access via ngrok

```bash
ngrok http 8000
```

Update the ngrok URL in `backend.py` and any hardcoded frontend references to match your tunnel address.

## Gloss Translation Pipeline

The `/gloss` endpoint uses a two-stage approach:

1. **Online (primary):** Sends the English transcript to the Perplexity `sonar` model with a system prompt tuned for medical/healthcare domain ASL gloss output.
2. **Offline (fallback):** If the API is unavailable or no key is set, `inference_final.py` runs a local encoder-decoder transformer. The model also applies 97 hardcoded linguistic rules covering common clinic, airport, and school phrases, plus ASL-specific post-processing (copula removal, negation placement, W-question ordering, semantic normalization).

## Video Mapping

`data/gloss_map.json` maps uppercase gloss tokens (e.g., `"BLOOD PRESSURE"`, `"MEDICINE"`) to `.mov` video URLs hosted on GitHub. The `map_gloss_to_videos()` function in `backend.py`:

- Performs **longest-phrase-first** matching to catch multi-word signs
- Falls back to single-word lookup if no phrase match is found
- Uses a pool of **fallback videos** to avoid duplicate clips in one sequence

## Design Notes

- **Mobile-first:** UI is styled to match an iPhone 15 Pro Max mockup
- **Client-side state:** The transcript is persisted in `localStorage` across page navigations
- **Domain focus:** Gloss rules and example prompts are oriented toward medical appointments and patient communication
- **Only ASL is currently implemented** — BSL and PSL appear in the language selector but are not functional
