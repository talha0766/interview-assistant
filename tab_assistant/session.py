"""Session log (sessions/<id>.json): transcript, Q&A, audio list, your answers.

Each save also writes sessions/<id>.md: the same session as a readable
transcript (what was said, each question and its suggested answer, and what
you said, in time order). Turn it off with "save_transcript": false in the
settings file. Your answers are written down after the session (mic.py).
"""

from __future__ import annotations

import json
import threading
from datetime import datetime

from . import config, state

# How much of this session's earlier Q&A each answer sees, so follow-ups
# ("what was hardest about that project?") stay consistent with what was said.
HISTORY_PAIRS = 5
HISTORY_ANSWER_CHARS = 800  # long answers (code) are cut to this in the history

_write_lock = threading.Lock()  # detector and answerer both save the log


def log_path():
    return config.SESSIONS_DIR / f"{state.session['id']}.json"


def new(tab: dict | None, keep_pending: bool = False) -> None:
    with state.state_lock:
        started = datetime.now()
        state.session.clear()
        state.session.update({
            "id": started.strftime("%Y%m%d-%H%M%S"),
            "started_at": started.isoformat(timespec="seconds"),
            "ended_at": None,
            "tab": tab or {},
            "transcript": [],
            "qa": [],
        })
        state.transcript.clear()
        if not keep_pending:
            state.answered.clear()
            state.last_page_text = ""
    if not keep_pending:
        with state.obs_cv:
            state.pending.clear()
    write()
    print(f"  📝 Session log: {log_path()}")
    if config.values.get("save_transcript", True):
        print(f"  📄 Transcript : {transcript_path()}")
    if config.values.get("save_audio", True):
        print(f"  🔊 Audio clips: {config.SESSIONS_DIR / state.session['id'] / 'audio'}")


def write() -> None:
    """Save the current session (the .json log, and the .md transcript)."""
    with _write_lock:
        with state.state_lock:
            if not state.session:
                return
            state.session["transcript"] = list(state.transcript)
            data = json.dumps(state.session, indent=2, ensure_ascii=False)
        _save(data)


def write_data(session_data: dict) -> None:
    """Save a session that is no longer the current one (e.g. after a new one started)."""
    with _write_lock:
        _save(json.dumps(session_data, indent=2, ensure_ascii=False))


def _save(data: str) -> None:
    session_id = json.loads(data)["id"]
    path = config.SESSIONS_DIR / f"{session_id}.json"
    config.SESSIONS_DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)
    if config.values.get("save_transcript", True):
        try:
            md = _transcript_markdown(json.loads(data))
            md_path = path.with_suffix(".md")
            md_tmp = md_path.with_suffix(".md.tmp")
            md_tmp.write_text(md, encoding="utf-8")
            md_tmp.replace(md_path)
        except Exception as exc:  # the JSON log is saved; never let this break it
            print(f"  [transcript] couldn't write the .md: {exc}")


def mark_ended() -> None:
    """Note the end time (stop pressed, or the server quit) and save."""
    with state.state_lock:
        if not state.session or state.session.get("ended_at"):
            return
        state.session["ended_at"] = datetime.now().isoformat(timespec="seconds")
    write()


def add_my_words(session_data: dict, words: dict[str, str]) -> None:
    """Put what you said (audio file → text) into a session: on each of your
    clips, on the clip's entry in the audio list, and as "your_answer" on the
    question each clip answered."""
    for m in session_data.get("my_speech") or []:
        if m.get("audio") in words:
            m["text"] = words[m["audio"]]
    for a in session_data.get("audio") or []:
        if a.get("file") in words:
            a["heard"] = words[a["file"]]
            a["status"] = "transcribed after the session"
    said = {m["audio"]: m["text"] for m in session_data.get("my_speech") or [] if m.get("text")}
    for qa in session_data.get("qa") or []:
        parts = [said[f] for f in qa.get("your_answer_audio") or [] if said.get(f)]
        if parts:
            qa["your_answer"] = " ".join(parts)


def transcript_path():
    return config.SESSIONS_DIR / f"{state.session['id']}.md"


def _clock(ts: str | None) -> str:
    return (ts or "")[11:19] or "--:--:--"


def _transcript_markdown(s: dict) -> str:
    """The session as a readable transcript, everything in time order."""
    tab = s.get("tab") or {}
    lines = [f"# {tab.get('title') or 'Session'} — {s.get('id', '')}", ""]
    if tab.get("url"):
        lines.append(f"- Tab: {tab['url']}")
    lines.append(f"- Started: {s.get('started_at') or '?'}")
    lines.append(f"- Ended: {s.get('ended_at') or 'still running'}")
    lines += ["", "---", ""]

    # (time, order, text): order keeps a question before its answer clip at the same second
    items: list[tuple[str, int, str]] = []
    for t in s.get("transcript") or []:
        items.append((t.get("t") or "", 0, f"**[{_clock(t.get('t'))}] Speaker:** {t.get('text', '').strip()}"))
    for qa in s.get("qa") or []:
        # Listed when it was ASKED (older logs only have the time the answer finished).
        asked = qa.get("asked") or qa.get("time") or ""
        done = f" _(answer finished {_clock(qa.get('time'))})_" if qa.get("time") and qa.get("time") != asked else ""
        block = [f"### [{_clock(asked)}] Q ({qa.get('source', '?')}): {qa.get('question', '').strip()}",
                 "", f"**Suggested answer:**{done}", "", (qa.get("answer") or "").strip()]
        if qa.get("replaced_by"):
            block += ["", f"_(Answered again together with the next part: {qa['replaced_by']})_"]
        items.append((asked, 1, "\n".join(block)))
    for m in s.get("my_speech") or []:
        clip = f"`{m.get('audio', '')}`"
        if m.get("text"):
            line = f"**[{_clock(m.get('t'))}] You:** {m['text'].strip()} _(clip {clip})_"
        else:
            about = f" (answering: {m['question']})" if m.get("question") else ""
            line = f"*[{_clock(m.get('t'))}] You spoke — clip {clip}{about} (not written down yet)*"
        items.append((m.get("t") or "", 2, line))

    items.sort(key=lambda it: (it[0], it[1]))
    if not items:
        lines.append("_Nothing heard or asked yet._")
    for _, _, text in items:
        lines += [text, ""]
    return "\n".join(lines).rstrip() + "\n"


def qa_history() -> str:
    """The session's last few questions and answers, oldest first, or ""."""
    with state.state_lock:
        pairs = [qa for qa in state.session.get("qa", [])
                 if qa.get("answer") and not qa["answer"].startswith("[error]")][-HISTORY_PAIRS:]
    if not pairs:
        return ""
    lines = []
    for qa in pairs:
        answer = qa["answer"].strip()
        if len(answer) > HISTORY_ANSWER_CHARS:
            answer = answer[:HISTORY_ANSWER_CHARS].rstrip() + " …"
        line = f"Q: {qa['question']}\nSuggested: {answer}"
        if qa.get("your_answer"):
            mine = qa["your_answer"].strip()
            if len(mine) > HISTORY_ANSWER_CHARS:
                mine = mine[:HISTORY_ANSWER_CHARS].rstrip() + " …"
            line += f"\nWhat I actually said: {mine}"
        lines.append(line)
    return ("Earlier questions and answers in this session, oldest first. Stay consistent "
            "with them: same stories, facts and numbers. Where \"What I actually said\" "
            "is given, that is what the interviewer heard — follow-ups build on it, not on "
            "the suggestion. A follow-up like \"that project\" or \"can you expand on "
            "that?\" refers to these:\n<<<\n"
            + "\n\n".join(lines) + "\n>>>\n\n")


def recent_transcript(max_chars: int = 2500) -> str:
    with state.state_lock:
        text = " ".join(t["text"] for t in state.transcript)
    return text[-max_chars:]


def save_my_answer(question: str, audio_file: str) -> None:
    """List one of your answer clips with the question you were answering."""
    with state.state_lock:
        if not state.session:
            return
        state.session.setdefault("my_speech", []).append({
            "t": datetime.now().isoformat(timespec="seconds"),
            "audio": audio_file,
            "question": question,
        })
        entry = next((qa for qa in reversed(state.session.get("qa", []))
                      if qa["question"] == question), None) if question else None
        if entry is not None:
            entry.setdefault("your_answer_audio", []).append(audio_file)
        elif question:
            state.my_answers.setdefault(question, []).append(audio_file)
    write()