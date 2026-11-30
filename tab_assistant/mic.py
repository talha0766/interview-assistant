"""Your answers: the microphone (for debugging).

The extension only hears the tab (the interviewer). While a tab is monitored,
this records your microphone, cuts it at your pauses and saves each piece as
an audio clip, listed with the question you were answering. It is NOT
transcribed during the interview: that would compete with the interviewer's
audio for Whisper. When the session stops, transcribe_answers() writes your
clips down with Whisper and adds the words to the session log and transcript
(turn off with "transcribe_my_answers": false in the settings file).
"""

from __future__ import annotations

import collections
import json
import queue
import threading
import time

from . import audio, config, session, state, stt

RATE = 16000
BLOCK = 320          # 20 ms
SPEECH_DB = -42.0    # starting guess; adapts to your mic (see worker)
ABOVE_NOISE_DB = 12  # talking = this much louder than the room's background
START_MS = 200       # this much sound starts a recording
END_MS = 1200        # this much quiet ends it (answers have thinking pauses)
PREROLL_MS = 300
MAX_S = 45           # long answers are saved in pieces

_stream = None
_q: queue.Queue = queue.Queue()
_lock = threading.Lock()


def available() -> bool:
    try:
        import sounddevice  # noqa: F401  # pyright: ignore[reportMissingImports]
        return True
    except Exception:  # not installed, or no audio library
        return False


def start() -> None:
    """Start recording your microphone (called when monitoring starts)."""
    global _stream
    if not config.values.get("record_mic", True):
        return
    with _lock:
        if _stream is not None:
            return
        try:
            import sounddevice as sd  # pyright: ignore[reportMissingImports]
            device = config.values.get("mic_device") or None
            _stream = sd.RawInputStream(
                samplerate=RATE, blocksize=BLOCK, channels=1, dtype="int16",
                device=device, callback=lambda data, *_: _q.put(bytes(data)))
            _stream.start()
            try:
                name = sd.query_devices(device if device is not None else sd.default.device[0])["name"]
            except Exception:
                name = "default input"
            print(f"  🎤 recording your answers from: {name}")
        except ImportError:
            print("  🎤 not recording your answers — pip install sounddevice")
        except Exception as exc:
            _stream = None
            print(f"  🎤 couldn't open the microphone: {exc}")


def stop() -> None:
    global _stream
    with _lock:
        stream, _stream = _stream, None
    if stream is not None:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass
        _q.put(None)  # flush whatever you were saying
        print("  🎤 stopped recording your answers")


def worker() -> None:
    """Cuts the mic into utterances at your pauses and hands them on.

    "Talking" means louder than the room's background noise by
    ABOVE_NOISE_DB, so it works for a laptop mic and a quiet headset mic
    alike. Every 20 s without a saved answer it prints how loud it hears you,
    so a mic that's too quiet (or the wrong one) is easy to spot.
    """
    speaking, voiced, quiet, clip, preroll, loud_blocks = False, 0, 0, [], [], 0
    recent = collections.deque(maxlen=500)          # last 10 s of levels
    threshold = SPEECH_DB
    report_at, loudest, saved_since_report = time.time() + 20, -120.0, False
    started = None
    while True:
        try:
            block = _q.get(timeout=5)
        except queue.Empty:
            if _stream is not None and started and time.time() - started > 5:
                print("  🎤 no sound is arriving from the microphone — check System Settings → "
                      "Sound → Input, and Privacy & Security → Microphone (Terminal)")
                started = time.time() + 60  # say it again in a minute at most
            continue
        if block is None:  # recording stopped
            if speaking and clip and loud_blocks * 20 >= 600:
                _finish(b"".join(clip), loud_blocks * 0.02)
            speaking, voiced, quiet, clip, preroll, loud_blocks = False, 0, 0, [], [], 0
            started = None
            continue
        if started is None:
            started = time.time()
            report_at, loudest, saved_since_report = time.time() + 20, -120.0, False
        db = audio.block_db(block)
        recent.append(db)
        loudest = max(loudest, db)
        if len(recent) >= 50:  # after the first second: background = the quieter fifth
            floor = sorted(recent)[len(recent) // 5]
            threshold = max(-60.0, min(-30.0, floor + ABOVE_NOISE_DB))
        if loudest <= -100 and time.time() - started > 8:
            print("  🎤 the microphone is silent — allow it in System Settings → "
                  "Privacy & Security → Microphone (for Terminal), then restart the server")
            loudest = -99.0  # say it once
        if time.time() >= report_at:
            if not saved_since_report and not speaking:  # mid-answer isn't "nothing saved"
                print(f"  🎤 no answer saved in the last 20 s — loudest sound {loudest:.0f} dB, "
                      f"talking needs {threshold:.0f} dB")
            report_at, loudest, saved_since_report = time.time() + 20, -120.0, False
        loud = db > threshold
        if not speaking:
            preroll = (preroll + [block])[-(PREROLL_MS // 20):]
            voiced = voiced + 20 if loud else 0
            if voiced >= START_MS:
                speaking, quiet, clip, preroll = True, 0, preroll, []
                state.my_speech_at = time.time()  # you're answering: later questions are new ones
                loud_blocks = voiced // 20
            continue
        clip.append(block)
        loud_blocks += 1 if loud else 0
        quiet = 0 if loud else quiet + 20
        if quiet >= END_MS or len(clip) * 20 >= MAX_S * 1000:
            if loud_blocks * 20 >= 600:  # at least 0.6 s of talking, not a cough
                _finish(b"".join(clip), loud_blocks * 0.02)
                saved_since_report = True
            speaking, voiced, quiet, clip, loud_blocks = False, 0, 0, [], 0


def _finish(pcm: bytes, talking_s: float) -> None:
    question = state.current_question  # what you were answering when you spoke
    wav = audio.pcm_to_wav(pcm, RATE)
    _, peak = audio.clip_loudness(wav)
    entry = audio.save_clip("you", wav, "saved — not transcribed", talking_s, peak)
    if entry is not None:
        print(f"  🎤 saved your answer ({len(pcm) / 2 / RATE:.0f} s)")
        session.save_my_answer(question, entry["file"])


# ─── After the session: write down what you said ────────────────────────────

_writing: threading.Thread | None = None  # writing down a session's answers right now


def transcribe_answers_later(session_id: str) -> None:
    """Start transcribe_answers() in the background (it can take a while)."""
    global _writing
    if config.values.get("transcribe_my_answers", True):
        _writing = threading.Thread(target=transcribe_answers, args=(session_id,), daemon=True)
        _writing.start()


def still_writing() -> bool:
    return _writing is not None and _writing.is_alive()


def _save_words(session_id: str, data: dict, words: dict[str, str]) -> None:
    # Still the current session (stopped, no new one yet): update it in memory
    # too, or the next save would drop the words. Otherwise update the file.
    with state.state_lock:
        current = state.session.get("id") == session_id
        if current:
            session.add_my_words(state.session, words)
    if current:
        session.write()
    else:
        session.add_my_words(data, words)
        session.write_data(data)


def transcribe_answers(session_id: str) -> None:
    """Write down your answer clips of a finished session with Whisper, and save
    the words into its log and transcript. Each clip is saved as soon as it's
    written down, so quitting part-way keeps what's done; clips already written
    down are skipped next time."""
    path = config.SESSIONS_DIR / f"{session_id}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    todo = [m for m in data.get("my_speech") or [] if m.get("audio") and not m.get("text")]
    if not todo:
        return
    if not stt.on():
        print(f"  🎤 your {len(todo)} answer clip(s) weren't written down — Whisper isn't on")
        return
    print(f"  🎤 writing down your {len(todo)} answer clip(s)…")
    started = time.time()
    words: dict[str, str] = {}
    for n, m in enumerate(todo, 1):
        try:
            text = stt.transcribe((config.SESSIONS_DIR / m["audio"]).read_bytes()).strip()
        except Exception as exc:
            print(f"  🎤 {n}/{len(todo)} couldn't write down {m['audio']}: {exc}")
            continue
        if text:
            words[m["audio"]] = text
            _save_words(session_id, data, words)
        print(f"  🎤 {n}/{len(todo)} {'written down' if text else 'no words in it'} "
              f"({time.time() - started:.0f} s)")
    if words:
        print(f"  🎤 wrote down {len(words)} of your answer clip(s) ({time.time() - started:.0f} s)"
              f" — in {path.with_suffix('.md').name}")
    else:
        print("  🎤 no words found in your answer clips")


if __name__ == "__main__":
    # Write down your answers in a session saved earlier:
    #   python -m tab_assistant.mic 20261110-101500
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: python -m tab_assistant.mic <session id>")
    from . import profile_docs
    config.load()
    profile_docs.load()  # Whisper's vocabulary hint comes partly from the CV
    stt.backend = stt.find_backend()  # which Whisper is installed (the server does this at start)
    if stt.backend is None:
        sys.exit("Whisper isn't installed: pip install mlx-whisper (Mac) or faster-whisper")
    if config.values.get("stt", "whisper") != "whisper":
        print('  (your settings use Gemini for speech; using Whisper for this anyway)')
        config.values["stt"] = "whisper"
    stt.warm_up()        # load Whisper
    if not stt.on():
        sys.exit("Whisper couldn't be loaded — see the message above")
    transcribe_answers(sys.argv[1])