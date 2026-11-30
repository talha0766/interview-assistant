"""Speech-to-text: Whisper on this computer.

Whisper writes down each clip; Gemini then only finds the questions in the
text. More accurate than having Gemini both hear and find in one go, and it
doesn't fill unclear audio with words from the conversation so far.
mlx-whisper runs on Apple Silicon; faster-whisper anywhere else. Without
either installed, Gemini transcribes the audio as before.

`backend` and `failed` are read and set from other modules: use them as
`stt.backend` / `stt.failed`.
"""

from __future__ import annotations

import io
import re
import threading
import time
import wave
from datetime import datetime

from . import config, profile_docs, state

MODELS = {
    "mlx":    "mlx-community/whisper-large-v3-turbo",
    "faster": "large-v3-turbo",
}
# The hint given to Whisper with every clip, so technical names come out right.
# It must read like speech: a long comma-separated list makes Whisper loop on it
# ("RAG, LLM, LLM, LLM…") instead of transcribing the clip.
HINT = ("We talked about RAG pipelines and LLMs, LangChain, LangGraph and LangSmith, "
        "vector databases like FAISS and Pinecone, fine-tuning with LoRA, and Python, "
        "Flask, FastAPI and Docker on AWS, Azure or GCP.")
# Whisper's well-known inventions on noise or silence.
_JUNK = re.compile(r"^(thank you( so much)?( for watching)?|thanks for watching|"
                   r"subtitles by.*|you|bye|\.+|okay\.?)[.!]*$", re.I)

# Languages expected in the interviews. Whisper sometimes guesses another one for
# unclear audio and invents a phrase in it ("Dziękuję bardzo"); such clips are
# transcribed again as English.
LANGUAGES = ("en", "ur", "hi")
dropped = threading.local()  # .text: what Whisper heard but wasn't used (last clip)

backend: str | None = None   # "mlx" / "faster" / None (not installed); set at startup
failed = False               # gave up on it this run: use Gemini
_model_obj = None            # faster-whisper model object, once loaded
_lock = threading.Lock()     # one transcription at a time
_ready = threading.Event()   # model loaded (the first start downloads it)
_wait_noted = False


def find_backend() -> str | None:
    try:
        import mlx_whisper  # noqa: F401  # pyright: ignore[reportMissingImports]
        return "mlx"
    except Exception:
        pass
    try:
        import faster_whisper  # noqa: F401  # pyright: ignore[reportMissingImports]
        return "faster"
    except Exception:
        return None


def wanted() -> bool:
    return (config.values.get("stt", "whisper") == "whisper" and backend is not None
            and not failed)


def on() -> bool:
    """Whisper is wanted AND loaded. While it loads, Gemini transcribes instead
    of clips waiting minutes for the download."""
    global _wait_noted
    if not wanted():
        return False
    if _ready.is_set():
        return True
    if not _wait_noted:
        _wait_noted = True
        print("  [stt] Whisper is still loading — Gemini transcribes until it's ready")
    return False


def _vocabulary() -> str:
    """The hint for Whisper: technical names to expect, plus the line just said."""
    docs = profile_docs.all_text()
    # Only distinctive product names from the CV / JD — CamelCase (TensorFlow) or
    # with a version or extension (GPT-4, Node.js) — and only a few. Plain
    # acronyms (TF, DB, USA) add noise without helping.
    found = re.findall(r"\b(?:[A-Za-z]+(?:\.js|-\d+(?:\.\d+)?)|[A-Z][a-z]+[A-Z][A-Za-z]*)\b", docs)
    extra, seen = [], set(re.findall(r"[A-Za-z][\w.-]*", HINT.lower()))
    for term in found:
        if term.lower() not in seen:
            seen.add(term.lower())
            extra.append(term)
    prompt = HINT
    if extra:
        prompt += " Also " + ", ".join(extra[:5]) + (" and " + extra[5] if len(extra) > 5 else "") + "."
    # A speaker who pauses mid-sentence arrives in pieces ("Imagine," / "You have
    # a..." / "Every cell"). Whisper hears each piece alone unless it's told what
    # was just said, so give it the last line when it's recent.
    with state.state_lock:
        last = state.transcript[-1] if state.transcript else None
    if last:
        try:
            age = (datetime.now() - datetime.fromisoformat(last["t"])).total_seconds()
        except (KeyError, ValueError):
            age = 999
        if age <= 15:
            prompt += " " + last["text"][-200:]
    return prompt


def _samples(wav: bytes):
    """16 kHz mono float32 samples, as Whisper wants them."""
    import numpy as np
    with wave.open(io.BytesIO(wav)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if rate != 16000:  # the extension sends 16 kHz; just in case
        pcm = np.interp(np.arange(0, len(pcm), rate / 16000), np.arange(len(pcm)), pcm).astype(np.float32)
    return pcm


def _is_noise(seg) -> bool:
    """(text, no_speech_prob, avg_logprob, compression_ratio) that looks like noise."""
    _, no_speech, logprob, ratio = seg
    return no_speech >= 0.6 or ratio >= 2.4 or (logprob <= -1.0 and no_speech >= 0.3)


def transcribe(wav: bytes) -> str:
    """Text of one clip ("" for silence or noise)."""
    audio = _samples(wav)
    language = config.values.get("stt_language") or None  # None = detect per clip
    prompt = _vocabulary()
    model = config.values.get("stt_model") or MODELS[backend]

    def run(lang, hint=prompt):
        global _model_obj
        if backend == "mlx":
            import mlx_whisper  # pyright: ignore[reportMissingImports]
            result = mlx_whisper.transcribe(
                audio, path_or_hf_repo=model, language=lang, initial_prompt=hint,
                temperature=0.0, condition_on_previous_text=False, verbose=None)
            return result.get("language"), [
                (seg.get("text", ""), seg.get("no_speech_prob", 0.0),
                 seg.get("avg_logprob", 0.0), seg.get("compression_ratio", 1.0))
                for seg in result.get("segments", [])]
        if _model_obj is None:
            from faster_whisper import WhisperModel  # pyright: ignore[reportMissingImports]
            _model_obj = WhisperModel(model, device="auto", compute_type="int8")
        segs, info = _model_obj.transcribe(
            audio, language=lang, initial_prompt=hint, beam_size=5,
            temperature=0.0, condition_on_previous_text=False, vad_filter=True)
        return info.language, [(seg.text, seg.no_speech_prob, seg.avg_logprob,
                                seg.compression_ratio) for seg in segs]

    def keep(segments):
        # Keep what Whisper heard, except: what it thinks is silence (no_speech),
        # loops it got stuck in ("já, já, já…": a high compression ratio), and words
        # it's unsure of that may not be speech at all. Unsure words in clear speech
        # — often Urdu / English mixed — are kept.
        kept, lost = [], []
        for seg in segments:
            (lost if _is_noise(seg) else kept).append(seg[0].strip())
        text = " ".join(kept).strip()
        if _JUNK.match(text):
            lost.append(text)
            text = ""
        return text, " ".join(lost).strip()

    def sureness(segs):
        # Only count what the noise filter would keep: Whisper stuck in a loop
        # ("जो जो जो…") can be very sure of itself, but that's thrown away anyway.
        good = [s for s in segs if not _is_noise(s)]
        return (sum(s[2] for s in good) / len(good)) if good and keep(good)[0] else -99.0

    with _lock:
        detected, segments = run(language)
        if language is None and detected and detected not in LANGUAGES:
            # A wrong guess ('pl', 'tr', 'ja'…) is usually short English or Urdu/Hindi.
            # Forced to English, Urdu comes out as made-up English ("Thank you, I was
            # very happy"), so try both and keep the one Whisper is surer of. Hindi
            # rather than Urdu: Whisper knows it far better, and Gemini reads either.
            # No vocabulary hint for Hindi: an English hint pushes it to translate.
            tries = {lang: run(lang, hint=None if lang == "hi" else prompt)[1] for lang in ("en", "hi")}
            best = max(tries, key=lambda lang: sureness(tries[lang]))
            print(f"  [stt] Whisper guessed language '{detected}' — transcribed as "
                  f"{'English' if best == 'en' else 'Hindi/Urdu'} "
                  f"(sureness en {sureness(tries['en']):.2f}, hi {sureness(tries['hi']):.2f})")
            detected, segments = best, tries[best]
        text, lost = keep(segments)
        # The hint (technical terms + the previous line) helps with names, but
        # Whisper sometimes gets stuck on it — repeating it back instead of
        # transcribing — and the clip comes out empty. Try once without it.
        if not text and segments:
            _, segments = run(language if language else (detected if detected in LANGUAGES else "en"),
                              hint=None)
            text, lost_plain = keep(segments)
            print("  [stt] nothing usable with the vocabulary hint — "
                  + (f"without it: {text[:80]}" if text else "nothing without it either"))
            lost = lost or lost_plain

    dropped.text = lost
    if not text and lost:
        print(f"  [stt] heard but not used (looked like noise): {lost[:100]}")
    return text


def warm_up() -> None:
    """Load (and on first use, download) the model now, not on the first question."""
    global failed
    if not wanted() or _ready.is_set():
        return
    model = config.values.get("stt_model") or MODELS[backend]
    print(f"  [stt] loading Whisper ({model}) — the first time this downloads it (~1.6 GB)…")
    silence = io.BytesIO()
    with wave.open(silence, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    started = time.time()
    try:
        transcribe(silence.getvalue())
        _ready.set()
        print(f"  [stt] Whisper ready ({time.time() - started:.1f} s) — transcribing from now on")
    except Exception as exc:
        failed = True
        print(f"  [stt] Whisper failed to load ({exc}) — Gemini will transcribe instead")