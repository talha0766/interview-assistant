"""After a session: write down your answers, then review the whole session.

When a session stops (web.py → after_session_later), this runs in the
background:
  1. your microphone answers are written down with Whisper (mic.py);
  2. the session — the interviewer's questions, the suggested answers and what
     you said — goes to the answer model, which writes a summary and a review
     of your answers (prompts.py: REVIEW_SYSTEM);
  3. the review is saved in its own file, sessions/<id>-review.md (and in the
     session log as "review"), and shown in the response window.

Turn it off with "review_session": false in the settings file. To review a
session again (or one saved before this existed):
    python3 -m tab_assistant.review 20261110-114726
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime

from google.genai import types

from . import config, events, gemini, mic, session, state
from .prompts import REVIEW_SYSTEM, REVIEW_TASK

TIMEOUT_MS = 90_000          # a whole session is a long prompt; the review takes a while
SUGGESTED_CHARS = 1200       # each suggested answer, as given to the reviewer (code is cut)
ATTEMPTS = 4                 # tries, switching to the backups like answers do

_busy: threading.Thread | None = None


def busy() -> bool:
    """Writing down answers or the review right now."""
    return _busy is not None and _busy.is_alive()


def after_session_later(session_id: str) -> None:
    """Start after_session() in the background."""
    global _busy
    _busy = threading.Thread(target=after_session, args=(session_id,), daemon=True)
    _busy.start()


def after_session(session_id: str) -> None:
    if config.values.get("transcribe_my_answers", True):
        mic.transcribe_answers(session_id)
    if config.values.get("review_session", True):
        review(session_id)


def review_path(session_id: str):
    return config.SESSIONS_DIR / f"{session_id}-review.md"


# ─── The record the reviewer reads ────────────────────────────────────────────

def _load(session_id: str) -> dict | None:
    with state.state_lock:
        if state.session.get("id") == session_id:
            return json.loads(json.dumps(state.session))  # a copy of the current session
    try:
        return json.loads((config.SESSIONS_DIR / f"{session_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _record(s: dict) -> str:
    """Everything in time order: the interviewer's speech, then each question
    with its suggested answer and what the candidate said."""
    items: list[tuple[str, int, str]] = []
    for t in s.get("transcript") or []:
        items.append((t.get("t") or "", 0, f"[{(t.get('t') or '')[11:19]}] Interviewer: {t.get('text', '').strip()}"))
    # A question taken over by a fuller one (asked together, completed or narrowed)
    # isn't reviewed on its own: the fuller one holds both and your answer.
    qas = [qa for qa in s.get("qa") or [] if not qa.get("replaced_by")]
    for n, qa in enumerate(qas, 1):
        if (qa.get("answer") or "").startswith("[error]"):
            suggested = "(no suggestion — the assistant failed)"
        else:
            suggested = (qa.get("answer") or "").strip()
            if len(suggested) > SUGGESTED_CHARS:
                suggested = suggested[:SUGGESTED_CHARS].rstrip() + " …"
        said = (qa.get("your_answer") or "").strip()
        if not said and qa.get("your_answer_audio"):
            said = "(the candidate spoke, but it wasn't written down)"
        block = (f"QUESTION {n}: {qa.get('question', '').strip()}\n"
                 f"Suggested answer shown to the candidate:\n<<<\n{suggested}\n>>>\n"
                 f"What the candidate said (speech-to-text):\n<<<\n{said or '(no answer recorded)'}\n>>>")
        items.append((qa.get("asked") or qa.get("time") or "", 1, block))
    items.sort(key=lambda it: (it[0], it[1]))
    return "\n\n".join(text for _, _, text in items)


# ─── Writing the review ───────────────────────────────────────────────────────

def review(session_id: str) -> str:
    """Review a finished session; returns the review ("" if it couldn't be written)."""
    s = _load(session_id)
    if not s or not (s.get("qa") or s.get("transcript")):
        print("  📋 nothing to review in this session")
        return ""
    qa = [q for q in s.get("qa") or [] if not q.get("replaced_by")]
    answered = sum(1 for q in qa if q.get("your_answer"))
    prompt = REVIEW_TASK.format(
        when=(s.get("started_at") or "")[:16].replace("T", " "),
        n_questions=len(qa), n_answered=answered, record=_record(s))
    # Show it in the window, unless a new session is already running there.
    show = not state.capturing()
    print(f"  📋 writing the session review ({len(qa)} questions, {answered} answered)…")
    if show:
        events.broadcast({"type": "new_question", "question": "Session review", "kind": "review",
                          "source": "review", "relation": "new", "ts": time.time()})
    thinking = types.ThinkingConfig(thinking_level="MEDIUM")
    text, used, started = "", "", time.time()
    for attempt in range(ATTEMPTS):
        model = gemini.model("respond")
        text = ""
        try:
            for chunk in gemini.generate_stream(
                    model, [prompt],
                    types.GenerateContentConfig(
                        system_instruction=REVIEW_SYSTEM, max_output_tokens=8192,
                        thinking_config=thinking, http_options=gemini.http_options(TIMEOUT_MS))):
                piece = getattr(chunk, "text", None)
                if piece:
                    text += piece
                    if show:
                        events.broadcast({"type": "chunk", "text": piece})
            used = model
            gemini.report("respond", model, ok=True)
            break
        except Exception as exc:
            if text:  # cut off part-way: keep what came
                used = model
                text += "\n\n_(The review was cut off here.)_"
                break
            if thinking is not None and gemini.rejects_thinking(exc):
                thinking = None
                continue
            gemini.report("respond", model, ok=False, error=exc)
            print(f"  📋 review failed with {model} ({gemini.short_error(exc)})"
                  + (" — trying again" if attempt < ATTEMPTS - 1 else ""))
            time.sleep(3 * (attempt + 1))
    if show:
        if not text:
            events.broadcast({"type": "error", "message": "The session review couldn't be written — "
                              f"run: python3 -m tab_assistant.review {session_id}"})
        events.broadcast({"type": "done"})
    if not text:
        print(f"  📋 couldn't write the review — try later:  python3 -m tab_assistant.review {session_id}")
        return ""
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "model": used, "text": text.strip()}
    _save(session_id, entry)
    _write_file(session_id, s, entry)
    print(f"  📋 session review written with {used} ({time.time() - started:.0f} s): "
          f"{review_path(session_id)}")
    return text


def _save(session_id: str, entry: dict) -> None:
    """Keep the review in the session log too ("review")."""
    with state.state_lock:
        current = state.session.get("id") == session_id
        if current:
            state.session["review"] = entry
    if current:
        session.write()
        return
    data = _load(session_id)
    if data is not None:
        data["review"] = entry
        session.write_data(data)


def _write_file(session_id: str, s: dict, entry: dict) -> None:
    """The review on its own: sessions/<id>-review.md."""
    tab = s.get("tab") or {}
    lines = [f"# Session review — {tab.get('title') or 'Session'} — {session_id}", "",
             f"- Session: {(s.get('started_at') or '?').replace('T', ' ')} to "
             f"{(s.get('ended_at') or '?').replace('T', ' ')}",
             f"- Transcript: {session_id}.md",
             f"- Written: {entry['time'].replace('T', ' ')} by {entry['model']}",
             "", "---", "", entry["text"], ""]
    path = review_path(session_id)
    try:
        config.SESSIONS_DIR.mkdir(exist_ok=True)
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text("\n".join(lines), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        print(f"  📋 couldn't write {path.name}: {exc} (the review is in the session log)")


if __name__ == "__main__":
    import sys

    from . import profile_docs, stt
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -m tab_assistant.review <session id>")
    config.load()
    profile_docs.load()
    sid = sys.argv[1]
    if not (config.SESSIONS_DIR / f"{sid}.json").exists():
        sys.exit(f"No session {sid} in {config.SESSIONS_DIR}")
    data = _load(sid) or {}
    waiting = [m for m in data.get("my_speech") or [] if not m.get("text")]
    if waiting:  # answers not written down yet: do that first (needs Whisper)
        stt.backend = stt.find_backend()
        if stt.backend is not None:
            config.values["stt"] = "whisper"
            stt.warm_up()
            mic.transcribe_answers(sid)
        else:
            print("  (Whisper isn't installed — reviewing without your unwritten answers)")
    review(sid)