"""WAV helpers and saved recordings.

Every clip — the interviewer's (exactly as the transcriber got it) and yours —
is saved to sessions/<session>/audio/, and listed in the session log under
"audio" with its loudness and what became of it: the words heard, "too quiet",
"heard nothing", or why it was thrown away.
"""

from __future__ import annotations

import array
import io
import math
import sys
import wave
from datetime import datetime

from . import config, state

# A clip needs this much audible sound to be worth transcribing. Near-silent
# clips (background noise, echo, someone far from their mic) make Gemini invent
# words nobody said.
SPEECH_DB = -40.0       # 20 ms windows louder than this (dBFS) count as sound
MIN_SPEECH_S = 0.4      # ...and a clip needs at least this many seconds of them

_audio_seq = 0


# ─── Loudness ─────────────────────────────────────────────────────────────────

def clip_loudness(blob: bytes) -> tuple[float, float]:
    """(seconds of audible sound, peak loudness in dBFS) of a 16-bit WAV clip."""
    try:
        with wave.open(io.BytesIO(blob)) as w:
            rate, width, channels = w.getframerate(), w.getsampwidth(), w.getnchannels()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return 0.0, -120.0
    if width != 2:
        return float("inf"), 0.0  # not 16-bit: don't judge it
    samples = array.array("h", frames)
    if sys.byteorder == "big":
        samples.byteswap()
    step = max(1, int(rate * channels * 0.02))  # 20 ms windows
    loud, peak = 0, -120.0
    for i in range(0, len(samples) - step + 1, step):
        chunk = samples[i:i + step]
        rms = math.sqrt(sum(x * x for x in chunk) / step) or 1e-9
        db = 20 * math.log10(rms / 32768)
        peak = max(peak, db)
        if db > SPEECH_DB:
            loud += 1
    return loud * 0.02, peak


def block_db(block: bytes) -> float:
    """Loudness (dBFS) of one block of raw 16-bit PCM."""
    samples = array.array("h", block)
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return -120.0
    rms = math.sqrt(sum(x * x for x in samples) / len(samples)) or 1e-9
    return 20 * math.log10(rms / 32768)


# ─── WAV building ─────────────────────────────────────────────────────────────

def pcm_to_wav(pcm: bytes, rate: int = 16000) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def merge_wavs(clips: list[bytes]) -> bytes | None:
    """Join same-format WAV clips with a short gap between them."""
    frames, params = [], None
    for blob in clips:
        try:
            with wave.open(io.BytesIO(blob)) as w:
                p = (w.getnchannels(), w.getsampwidth(), w.getframerate())
                if params is None:
                    params = p
                if p != params:
                    continue
                if frames:
                    frames.append(b"\x00" * int(p[0] * p[1] * p[2] * 0.3))  # 0.3 s silence
                frames.append(w.readframes(w.getnframes()))
        except (wave.Error, EOFError):
            continue
    if not frames:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(params[0])
        w.setsampwidth(params[1])
        w.setframerate(params[2])
        w.writeframes(b"".join(frames))
    return out.getvalue()


# ─── Saved clips ──────────────────────────────────────────────────────────────

def save_clip(who: str, wav: bytes, status: str, seconds: float, peak: float) -> dict | None:
    """Save one clip; returns its log entry (update it as the clip is handled)."""
    global _audio_seq
    if not config.values.get("save_audio", True):
        return None
    with state.state_lock:
        if not state.session:
            return None
        _audio_seq += 1
        now = datetime.now()
        name = f"{now.strftime('%H%M%S')}-{_audio_seq:03d}-{who}.wav"
        folder = config.SESSIONS_DIR / state.session["id"] / "audio"
        entry = {
            "t": now.isoformat(timespec="seconds"),
            "file": f"{state.session['id']}/audio/{name}",
            "who": who,                       # "interviewer" (the tab) or "you" (mic)
            "audible_s": round(seconds, 1),   # seconds louder than the speech threshold
            "peak_db": round(peak, 1),
            "status": status,
            "heard": "",
        }
        state.session.setdefault("audio", []).append(entry)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(wav)
    except OSError as exc:
        print(f"  [audio] couldn't save {name}: {exc}")
    return entry


def clip_result(entries: list, status: str, heard: str = "") -> None:
    with state.state_lock:
        for entry in entries:
            if entry is not None:
                entry["status"], entry["heard"] = status, heard
