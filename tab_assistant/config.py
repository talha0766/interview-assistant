"""Settings (kept in ~/.tab_assistant_config.json), paths and shared constants."""

from __future__ import annotations

import json
from pathlib import Path

# Project root: the folder holding server.py, templates/ and extension/.
ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT / "templates"
RESPONSE_HTML = TEMPLATES_DIR / "response.html"
SESSIONS_DIR = ROOT / "sessions"
CONFIG_FILE = Path.home() / ".tab_assistant_config.json"

MAX_UPLOAD = 15 * 1024 * 1024  # CV / JD uploads and /observe bodies

# Response-window size, shared by both native backends. It opens short and
# grows down as the answer needs room, up to MAX_H; after that it scrolls.
WIN_W = 460
MIN_H = 150
MAX_H = 640

DEFAULT_MODEL = "gemini-3.5-flash-lite"
BACKUP_MODEL = "gemini-3.1-flash-lite, groq:openai/gpt-oss-20b, gemini-3.5-flash, gemini-3.6-flash"

values: dict = {
    "api_key":         "",
    "groq_api_key":    "",   # for models named "groq:<name>" (or set GROQ_API_KEY)
    "detect_model":    DEFAULT_MODEL,
    "respond_model":   DEFAULT_MODEL,
    "backup_model":    BACKUP_MODEL,  # used in this order while the main model is busy or slow ("" = none)
    "frame_interval":  15,  # min seconds between screen-change screenshots
    "detect_interval": 5,   # min seconds between detector calls (rate limits)
    "respond_thinking": "medium",  # off / low / medium / high — reasoning before answering
    "window_alpha":    0.55,  # how solid the Mac / Windows window's panels are (0 clear – 1 solid)
    "stt":             "whisper",  # who writes down speech: "whisper" (this computer) or "gemini"
    "stt_model":       "",   # Whisper model; "" = large-v3-turbo
    "stt_language":    "",   # e.g. "en" to force English; "" = detect per clip
    "record_mic":      True, # write down what YOU say (your microphone) while monitoring
    "save_audio":      True, # keep every audio clip as a .wav next to the session log
    "save_transcript": True, # also write sessions/<id>.md: the whole session as a readable transcript
    "transcribe_my_answers": True,  # after you press stop, write down your mic answers with Whisper
    "review_session":  True, # then have the answer model write a summary + a review of your answers
}

_STALE_MODELS = {"gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash", "gemini-3.8-flash"}


def load() -> None:
    if CONFIG_FILE.exists():
        try:
            values.update(json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    for key in ("detect_model", "respond_model"):
        if values.get(key) in _STALE_MODELS:
            values[key] = DEFAULT_MODEL


def save() -> None:
    CONFIG_FILE.write_text(json.dumps(values, indent=2), encoding="utf-8")