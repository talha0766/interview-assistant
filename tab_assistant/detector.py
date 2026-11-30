"""Detector: observations → transcript + new questions.

One multimodal Gemini call per batch of whatever arrived (speech clips,
screenshots, page text). New questions are put on state.answer_q.
"""

from __future__ import annotations

import json
import difflib
import re
import time
from datetime import datetime
from pathlib import Path

from google.genai import types
from pydantic import BaseModel

from . import audio, config, dedup, events, gemini, profile_docs, session, state, stt
from .prompts import DETECT_PROFILE_NOTE, DETECT_PROMPT, TRANSCRIBE_TASK, TRANSCRIBED_TASK


class DetectedQuestion(BaseModel):
    question: str
    kind: str
    source: str
    relation: str = "new"  # to the previous question: new / continues / clarifies / follow_up
    about_me: bool = False  # about the candidate (their background, projects…): the answer gets the CV / JD


class Detection(BaseModel):
    transcript: str
    questions: list[DetectedQuestion]


# Detection is transcription + picking out questions: it needs little reasoning,
# and every second spent here delays the answer. Lowest level first; a model that
# rejects one gets the next (None = the model's default).
THINKING = ["MINIMAL", "LOW", None]
_thinking: dict[str, str | None] = {}  # model → level it accepted

# A Gemini call that sends nothing for this long is given up and retried,
# instead of holding up every question queued behind it.
TIMEOUT_MS = 15_000

# Speech is detected right away (at most one call per this many seconds);
# detect_interval only throttles screenshot / page-text batches.
SPEECH_GAP = 1.0

_fragment: tuple[str, float] | None = None  # speech that may be a question's first half
_last_asked = 0.0  # when the last spoken question was queued (for short add-ons)

# Small talk, not interview questions: never answered.
_SMALL_TALK = re.compile(
    r"^(so,?\s+|and\s+|okay,?\s+)?("
    r"how (was|is|has) your (day|morning|evening|weekend|week)( been| going)?( so far)?( today)?|"
    r"how are you( doing)?( today)?|how('s| is) it going|how are things|how have you been|"
    r"did you (hear|see) the news|can you hear me( (okay|ok|well|clearly|now))?|"
    r"is my (audio|voice|mic|microphone|sound) (okay|ok|clear|working)|"
    r"can you see my screen|how('s| is) the weather( there)?|"
    r"are you ready( to (start|begin))?|shall we (start|begin)|ready to (start|begin)"
    r")\s*[?.!]*$", re.I)

# A short add-on narrowing the question just asked: "In Python.", "For a tree?",
# "Using recursion." — it changes that question, it isn't a new one.
_ADD_ON_START = re.compile(
    r"^(in|for|with|without|using|on|from|via|by|at|inside|under|like|say|i mean)\b", re.I)
ADD_ON_WITHIN_S = 20.0

# Two questions asked back to back, before you've said anything ("What is the
# difference between overfitting and underfitting?" + "And how would you
# implement them?") are one question in two parts: you answer them together.
# The second, when it refers back ("and…", "them", "it"), is joined onto the
# first, and the joined question replaces it (one answer covering both).
TOGETHER_WITHIN_S = 15.0
_REFERS_BACK = re.compile(r"^(and|also|so|then|plus|or)\b|\b(them|it|this|that|those|these)\b", re.I)

# ── Keeping each detection call small ──
DETECT_TRANSCRIPT_CHARS = 1000  # earlier speech sent with each call (was 2,500)
DETECT_ANSWERED = 5             # last answered questions listed (the duplicate check still sees all)
# A speech clip carries a screenshot while screen watching is on. It's only sent
# on to Gemini when the speech points at the screen; screen-change and snapshot
# screenshots are always sent.
_POINTS_AT_SCREEN = re.compile(
    r"\b(screen|shown|showing|displayed|here|these|above|below|following|look(ing)? at|"
    r"can you see|this (code|function|snippet|query|program|script|error|output|question|"
    r"problem|page|slide|diagram|chart|graph|image|picture|table|example|line|one|option)|"
    r"the (code|snippet|output|error|diagram|chart|graph|table|slide|options?|choices)|"
    r"line \d+|option [a-e]|which of)\b", re.I)


def points_at_screen(text: str) -> bool:
    return bool(_POINTS_AT_SCREEN.search(text or ""))

# ── Joining speech that was cut at a pause ──
# A speaker who pauses mid-sentence arrives as several short clips ("Suppose we
# want to build…" / "an AI sales agent that…" / "…personalized emails."). Heard
# one at a time, Whisper loses the context and detection judges half-sentences.
# So when Whisper's text looks unfinished, the clip is held for a moment; if the
# next clip comes, the AUDIO of both is joined and transcribed again as one.
# The extension signals when speech starts (web.py, /speaking). With that:
#   nobody starts talking within PAUSE_S of the unfinished clip → it was the end, send it;
#   someone does → the rest is being spoken: wait for that clip.
# An older extension sends no signals: then simply wait HOLD_S.
PAUSE_S = 3.0           # after a clearly cut-off line ("…"): joins pauses up to ~3.5 s
SENTENCE_PAUSE_S = 2.0  # after a line ending in "." (may be a fragment): joins pauses up to ~2.5 s
HOLD_S = 4.0            # without speech signals: wait this long after the clip arrived
SPEECH_MAX_S = 22.0     # a clip is at most 20 s (the extension splits longer speech)
HOLD_MAX_S = 30.0       # never hold speech longer than this in total
HOLD_MAX_CLIPS = 5      # or join more than this many clips
# Words a sentence can't end on, even with a full stop after them ("…between the.")
_DANGLING = re.compile(
    r"^(and|or|but|the|a|an|to|of|for|with|about|between|that|which|whether|if|than)$", re.I)
_held: dict | None = None  # {"batch": [...], "text": str, "arrived": t, "since": t}

# Whisper's text of the last batch of clips. When Gemini fails and the same
# clips are tried again, this is reused instead of running Whisper again.
_whisper_cache: dict = {"clips": None, "text": None}


def _clips_key(batch: list[dict]) -> tuple:
    return tuple((o["t"], len(o["audio"])) for o in batch if o.get("audio"))


def drop_waiting() -> None:
    """The session stopped: forget speech still waiting to be detected (held
    for joining, or put back to retry after a Gemini error)."""
    global _held, _fragment
    with state.obs_cv:
        dropped = sum(1 for o in state.pending if o.get("audio")) + (
            sum(1 for o in _held["batch"] if o.get("audio")) if _held else 0)
        state.pending.clear()
        _held = None
        _fragment = None
    if dropped:
        print(f"  [detect] session stopped — {dropped} clip(s) not detected yet were dropped "
              f"(the audio is saved)")


def _hold_deadline() -> float:
    """Until when held speech waits for the rest."""
    arrived, sp, pause = _held["arrived"], state.speech, _held["pause"]
    cap = _held["since"] + HOLD_MAX_S
    if not sp["signals"]:
        return min(cap, arrived + (HOLD_S if pause >= PAUSE_S else pause))
    if sp["started"] > max(arrived, sp["ended"]):  # someone is talking: that clip is coming
        return min(cap, sp["started"] + SPEECH_MAX_S)
    return min(cap, max(arrived, sp["ended"]) + pause)


def hold_for(text: str) -> float:
    """How long to wait for more speech after this line (0 = send it now).

    "?" / "!" → now. "…", a trailing comma, no end punctuation, or a full stop after
    "and" / "the"… → clearly cut off: PAUSE_S. A plain full stop → SENTENCE_PAUSE_S:
    Whisper puts full stops on fragments too ("…identifies potential customers."),
    so a sentence only counts as the end when the speaker doesn't carry on."""
    t = text.strip()
    if not t or t[-1] in "?!।":
        return 0.0
    if t.endswith(("...", "…")) or t[-1] in ",;:-–—":
        return PAUSE_S
    words = re.sub(r"[.]+$", "", t).split()
    if t[-1] == ".":
        if words and _DANGLING.match(words[-1].strip(",;:")):
            return PAUSE_S
        # Already holds a whole question ("…array in Python? So how was your day.")
        # — don't make it wait for chat after it; only a clear cut-off holds it.
        return 0.0 if "?" in t else SENTENCE_PAUSE_S
    # No end punctuation. Whisper punctuates what it hears as finished, so if the
    # line has punctuation elsewhere it was cut off. A line with none at all is
    # Whisper's plain style (no-hint retry): only a short one counts as cut off.
    if re.search(r"[.?!,]", t) or len(words) < 15:
        return PAUSE_S
    return 0.0


def unfinished(text: str) -> bool:
    """Clearly cut off (not just ending in a full stop)."""
    return hold_for(text) >= PAUSE_S


# How spoken questions and interview requests start ("Tell me about…", "Walk me
# through…", "Write a…"). A detected "question" that neither ends in "?" nor
# starts like this is a statement the model rephrased — e.g. "Suppose we want to
# build an AI sales agent … and researches companies." — and isn't answered.
_ASK_START = re.compile(
    r"^(what|what's|whats|how|why|when|where|which|who|whom|whose|is|are|was|were|do|does|did|"
    r"can|could|would|will|should|shall|may|have|has|had|tell|explain|describe|walk|write|"
    r"design|implement|build|create|give|talk|compare|list|show|define|name|discuss|share|"
    r"solve|find|calculate|estimate|draw|code|debug|fix|reverse|sort|suggest|summari[sz]e|"
    r"introduce|elaborate|clarify|go|take|let's|please|given|imagine|consider|in what|on what)\b", re.I)


def _asks(question: str) -> bool:
    q = question.strip().lstrip("\"'“‘(").strip()
    return q.endswith("?") or bool(_ASK_START.match(q))


_CONTINUATION_START = r"(whether|that|which|who|where|when|and|or|for|if|to|with|about|between)\b"


# ─── Detection log (sessions/<id>/detect_log.jsonl) ───────────────────────────
# One JSON line per batch: what was sent to Gemini (the speech text, or audio;
# screenshot; page text; the full prompt), what Gemini replied, and what the app
# did with each question it found — so "why wasn't that answered?" can be checked.

def _log(record: dict) -> None:
    with state.state_lock:
        sid = state.session.get("id") if state.session else None
    if not sid:
        return
    try:
        folder = config.SESSIONS_DIR / sid
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "detect_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"  [detect] couldn't write the detection log: {exc}")


def _summary(record: dict) -> str:
    """'Whisper text (12 words) + screenshot' — what this batch sent."""
    sent = record["sent"]
    bits = []
    if sent.get("speech_text") is not None:
        bits.append(f"Whisper's text ({len(sent['speech_text'].split())} words)")
    if sent.get("audio_to_gemini"):
        bits.append("the audio (Gemini transcribes)")
    if sent.get("screenshot"):
        bits.append("screenshot")
    if sent.get("page_text_chars"):
        bits.append(f"page text ({sent['page_text_chars']} chars)")
    return " + ".join(bits) or "nothing"


# ─── One Gemini call ──────────────────────────────────────────────────────────

def detect(batch: list[dict], known_text: str | None = None,
           may_hold: bool = True) -> tuple[dict, bytes | None]:
    """One Gemini call covering everything in the batch.

    known_text: Whisper's text of this audio, already worked out (held speech
    released as it is). may_hold=False: send it now even if it looks unfinished."""
    global _held
    clip = audio.merge_wavs([o["audio"] for o in batch if o.get("audio")])
    frames = [o for o in batch if o.get("frame")]
    frame = frames[-1]["frame"] if frames else None
    speech_frame = bool(frames) and frames[-1].get("kind") == "speech"
    pages = [o["page"] for o in batch if o.get("page")]
    page = pages[-1] if pages else None

    parts, inputs = [], []
    said = None  # Whisper's text of the audio, when Whisper is on
    n_clips = sum(1 for o in batch if o.get("audio"))
    key = _clips_key(batch)
    if known_text is not None:
        said = known_text
    elif clip and key == _whisper_cache["clips"]:
        said = _whisper_cache["text"]  # the same clips, tried again after a Gemini error
        print("  [stt] same clips as before — reusing Whisper's text")
    elif clip and stt.on():
        started = time.time()
        try:
            said = stt.transcribe(clip)
            _whisper_cache.update(clips=key, text=said)
            print(f"[timing] speech-to-text took {time.time() - started:.1f} s"
                  + (f" ({n_clips} clips joined)" if n_clips > 1 else ""))
        except Exception as exc:
            stt.failed = True
            print(f"  [stt] Whisper failed ({exc}) — Gemini transcribes from now on")
    pause = hold_for(said) if said else 0.0
    if pause and may_hold and known_text is None and n_clips < HOLD_MAX_CLIPS:
        now = time.time()
        since = min((o.get("held_since", now) for o in batch), default=now)
        if now - since < HOLD_MAX_S:
            for o in batch:
                o.setdefault("held_since", since)
            arrived = max((o["t"] for o in batch if o.get("audio")), default=now)
            _held = {"batch": batch, "text": said, "arrived": arrived, "since": since, "pause": pause}
            print(f"  [join] {'unfinished' if pause >= PAUSE_S else 'may continue'} — "
                  f"waiting for the rest: {said[:80]}")
            _log({"time": datetime.now().isoformat(timespec="seconds"),
                  "clips": [Path(o["clip"]["file"]).name for o in batch if o.get("audio") and o.get("clip")],
                  "held_for_rest": said, "gemini_called": False})
            return {"_held": True}, None
    skipped_frame = False
    if frame is not None and speech_frame and said is not None and not points_at_screen(said):
        # The speech doesn't refer to the screen: don't pay for the image (here or in the answer).
        older = [o["frame"] for o in frames[:-1] if o.get("kind") != "speech"]
        frame = older[-1] if older else None
        skipped_frame = True
        print("  [detect] screenshot left out — the speech doesn't refer to the screen")
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "clips": [Path(o["clip"]["file"]).name for o in batch if o.get("audio") and o.get("clip")],
        "joined": n_clips > 1 and any(o.get("held_since") for o in batch),
        "sent": {
            "speech_text": said,                       # Whisper's words (None = Whisper not used)
            "whisper_dropped": getattr(stt.dropped, "text", "") if said is not None else "",
            "audio_to_gemini": bool(clip) and said is None,
            "screenshot": bool(frame),
            "screenshot_left_out": skipped_frame,
            "page_text_chars": len(page[:4000]) if page else 0,
        },
    }
    if said is not None:
        if said:
            inputs.append("what was just said (below)")
        elif not frame and not page:  # only noise: nothing to ask Gemini
            record["gemini_called"] = False
            record["why"] = "Whisper heard no usable words, and there was no screenshot or page text"
            _log(record)
            print("  [detect] not sent to Gemini — Whisper heard no usable words"
                  + (f" (dropped: {record['sent']['whisper_dropped'][:60]})"
                     if record["sent"]["whisper_dropped"] else ""))
            return {"transcript": "", "questions": [],
                    "stt_dropped": getattr(stt.dropped, "text", "")}, None
    elif clip:
        parts.append(types.Part.from_bytes(data=clip, mime_type="audio/wav"))
        inputs.append("the tab's latest audio")
    if frame:
        parts.append(types.Part.from_bytes(data=frame, mime_type="image/jpeg"))
        inputs.append("a screenshot of the tab")
    if page:
        inputs.append("text read from the page (below)")

    with state.state_lock:
        answered = "\n".join(f"- {q}" for q in state.answered[-DETECT_ANSWERED:]) or "(none yet)"
    prompt = DETECT_PROMPT.format(
        inputs=", ".join(inputs) or "nothing",
        transcript=session.recent_transcript(DETECT_TRANSCRIPT_CHARS) or "(none yet)",
        answered=answered,
        page=f"\nText read from the page:\n<<<\n{page[:4000]}\n>>>\n" if page else "",
        speech=(f"\nWhat was just said (the latest speech, from speech recognition):\n"
                f"<<<\n{said}\n>>>\n" if said else ""),
        transcript_task=TRANSCRIBED_TASK if said is not None else TRANSCRIBE_TASK,
    )
    if profile_docs.has_cv():
        prompt += "\n" + DETECT_PROFILE_NOTE

    record["prompt"] = prompt
    model = gemini.model("detect")  # the main model, or the backup while it's busy / slow
    while True:
        level = _thinking.get(model, THINKING[0])
        called = time.time()
        try:
            resp = gemini.generate(
                model,
                parts + [prompt],
                types.GenerateContentConfig(
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                    response_schema=Detection,
                    thinking_config=types.ThinkingConfig(thinking_level=level) if level else None,
                    http_options=gemini.http_options(TIMEOUT_MS),
                ),
            )
            gemini.report("detect", model, ok=True, seconds=time.time() - called)
            break
        except Exception as exc:
            # This model doesn't take that thinking level: try the next one down the list.
            if level and gemini.rejects_thinking(exc):
                nxt = THINKING[THINKING.index(level) + 1]
                print(f"[detect] {model} rejected thinking {level} — "
                      f"using {nxt or 'its default'}")
                _thinking[model] = nxt
                continue
            on_backup = model != config.values["detect_model"]
            record.update(gemini_called=True, model=model, thinking=level,
                          seconds=round(time.time() - called, 1), error=gemini.short_error(exc))
            _log(record)
            if gemini.is_rate_limit(exc) or gemini.is_temporary(exc) or on_backup:
                # Any error from the backup (even "model not found") means: back to
                # the main model and try this speech again, rather than losing it.
                exc.switched = gemini.report("detect", model, ok=False, error=exc)  # read by worker()
                exc.model = model
                exc.retry = True
            raise
    if model != config.values["detect_model"]:
        print(f"[detect] answered by the backup, {model}")
    try:
        data = json.loads(resp.text or "{}")
    except json.JSONDecodeError:
        data = {}
    record.update(gemini_called=True, model=model, thinking=level,
                  seconds=round(time.time() - called, 1),
                  reply=json.loads(json.dumps(data)) if data else {"unreadable": (resp.text or "")[:2000]})
    data["_record"] = record  # handle() adds what was done with each question, then logs it
    if said is not None:
        data["transcript"] = said  # Whisper's words, not the model's
        data["stt_dropped"] = getattr(stt.dropped, "text", "")
    return data, frame


# ─── Turning a detection into questions ───────────────────────────────────────

REPEAT_AFTER_S = 20.0   # the same words this much later: the interviewer asked again
_shown_again: dict[str, float] = {}


def _show_again(said: str) -> None:
    """The interviewer repeated an earlier question (e.g. "would you like me to repeat
    the question?"): put its answer back in the window — no new Gemini call. If that
    question never got an answer (Gemini failed), answer it now."""
    new = dedup.norm(said)
    now = datetime.now()
    with state.state_lock:
        lines = list(state.transcript)
        qa = list(state.session.get("qa", []))
    for line in reversed(lines):
        old = dedup.norm(line.get("text", ""))
        if not old or not (new in old or old in new
                           or difflib.SequenceMatcher(None, new, old).ratio() >= 0.85):
            continue
        try:
            ago = (now - datetime.fromisoformat(line["t"])).total_seconds()
        except (KeyError, ValueError):
            return
        if ago < REPEAT_AFTER_S:
            return  # overlapping clips of the same speech, not a repeat
        entry = next((q for q in qa if q.get("asked") == line["t"] and q.get("source") == "speech"), None)
        for _ in range(5):  # taken over by a fuller version of it: use that one
            nxt = next((q for q in qa if entry and entry.get("replaced_by")
                        and q.get("question") == entry["replaced_by"]), None)
            if nxt is None:
                break
            entry = nxt
        if entry is None:
            return  # that speech held no question
        question = entry["question"]
        if time.time() - _shown_again.get(question, 0) < REPEAT_AFTER_S:
            return  # just shown again (the question was in two clips)
        _shown_again[question] = time.time()
        answer = entry.get("answer") or ""
        if not answer or answer.startswith("[error]"):
            print(f"  [detect] the interviewer asked again — it was never answered, answering now: {question[:80]}")
            state.answer_q.put({"question": question, "kind": entry.get("kind") or "open",
                                "source": "speech", "frame": None, "relation": "new",
                                "heard_at": time.time(), "context": session.recent_transcript(1500)})
            return
        print(f"  [detect] the interviewer asked again — showing its answer again: {question[:80]}")
        events.broadcast({"type": "new_question", "question": question, "kind": entry.get("kind") or "open",
                          "source": "speech", "relation": "new", "ts": time.time(), "repeat": True})
        events.broadcast({"type": "chunk", "text": answer})
        events.broadcast({"type": "done"})
        return


def source_is_speech(item: dict) -> bool:
    return (item.get("source") or "speech") == "speech"


def handle(data: dict, frame: bytes | None, had_audio: bool = True,
           heard_at: float | None = None, clips: list | None = None) -> None:
    global _fragment, _last_asked
    record = data.pop("_record", None)
    outcomes: list[dict] = []
    # One time for this detection: the speech line and the questions found in it
    # share it, so the session transcript lists each question right after its speech.
    asked_at = datetime.now().isoformat(timespec="seconds")
    # With no audio in the batch, any "transcript" is the model reading the
    # screen back to us — don't let it into the speech history.
    said = (data.get("transcript") or "").strip() if had_audio else ""
    if said and dedup.copies_earlier_speech(said):
        # Gemini filled unclear audio with words from the context we gave it.
        print(f"  [transcript] ignored — repeats earlier speech word for word: {said[:100]}")
        _show_again(said)
        audio.clip_result(clips or [], "thrown away — copied earlier speech", said)
        if record is not None:
            record["transcript_thrown_away"] = f"copies earlier speech word for word: {said}"
        said = ""
        clips = None
        data["questions"] = [q for q in data.get("questions") or [] if q.get("source") != "speech"]
    if clips:
        dropped = data.get("stt_dropped") or ""
        audio.clip_result(clips, "heard" if said else
                          f"heard nothing usable — Whisper's guess: {dropped}" if dropped else
                          "heard nothing", said)
    if said:
        with state.state_lock:
            state.transcript.append({"t": asked_at, "text": said,
                                     "audio": [c["file"] for c in clips or [] if c]})
        print(f"  heard: {said}")
        events.broadcast({"type": "transcript", "text": said})

    questions = data.get("questions") or []
    # The start of a question can arrive alone ("How do you decide") and is left
    # out as incomplete; when the rest comes ("Whether to use LangGraph or
    # LangChain"), put the two back together.
    fragment, _fragment = _fragment, None
    if fragment and time.time() - fragment[1] < 20:
        for item in questions:
            q = (item.get("question") or "").strip()
            if item.get("source") == "speech" and re.match(_CONTINUATION_START, q, re.I):
                start = re.sub(r"[^\w\s]", "", fragment[0]).lower().split()
                if " ".join(start) in re.sub(r"[^\w\s]", "", q).lower():
                    continue  # the model already put the first half in ("and how would you…")
                item["question"] = f"{fragment[0].rstrip(' ?.…')} {q[0].lower()}{q[1:]}"
    if said and not questions and len(said.split()) <= 10:
        _fragment = (said, time.time())

    # "In Python." right after "What's the difference between a list and an array?":
    # one add-on to that question, whatever the model made of it.
    add_on = (said if had_audio and said and len(said.split()) <= 5 and "?" not in said
              and _ADD_ON_START.match(said.strip()) and state.answered
              and time.time() - _last_asked < ADD_ON_WITHIN_S else "")
    if add_on and len(questions) <= 1:
        phrase = add_on.strip().rstrip(".!…")
        phrase = phrase[0].lower() + phrase[1:]
        previous = state.answered[-1].rstrip(" ?.")
        merged = f"{previous} {phrase}?"
        if not questions or questions[0].get("relation") != "clarifies" \
                or not dedup.contains_question(questions[0].get("question", ""), previous):
            print(f"  [detect] \"{add_on}\" narrows the last question → {merged}")
            questions = [{"question": merged, "kind": (questions[0].get("kind") if questions else None)
                          or "open", "source": "speech", "relation": "clarifies"}]

    # Both parts of a two-part question in the same batch: join them before
    # either is answered, so there's one answer instead of one then a replacement.
    joined: list[dict] = []
    for item in questions:
        q = (item.get("question") or "").strip()
        prev = joined[-1] if joined else None
        if (prev is not None and source_is_speech(item) and source_is_speech(prev) and q
                and (item.get("relation") in ("follow_up", "continues") or _REFERS_BACK.search(q))):
            first = (prev.get("question") or "").strip()
            prev["question"] = f"{first.rstrip(' ?.')} — {q[0].lower() + q[1:]}"
            if item.get("kind") == "coding":
                prev["kind"] = "coding"
            prev["about_me"] = bool(prev.get("about_me") or item.get("about_me"))
            print(f"  [detect] two parts of one question, asked together: {prev['question'][:100]}")
            continue
        joined.append(dict(item))
    questions = joined

    context = session.recent_transcript(1500)
    for item in questions:
        question = (item.get("question") or "").strip()
        outcome = {"question": question, "relation": item.get("relation"), "source": item.get("source")}
        outcomes.append(outcome)
        if len(question) < 8:
            outcome["result"] = "dropped — too short"
            continue
        if item.get("source") == "speech" and _SMALL_TALK.match(question):
            print(f"  [detect] ignored — small talk: {question}")
            outcome["result"] = "dropped — small talk"
            continue
        if item.get("source") == "speech" and not _asks(question):
            print(f"  [detect] ignored — a statement, not a question: {question[:100]}")
            outcome["result"] = "dropped — a statement, not a question"
            continue
        if (item.get("source") in ("screen", "page") and "?" not in question
                and len(question.split()) < 5):
            print(f"  [detect] ignored — on-screen text, not a question: {question}")
            outcome["result"] = "dropped — on-screen text, not a question"
            continue
        with state.state_lock:
            relation = item.get("relation") or ("continues" if item.get("continues") else "new")
            if relation not in ("new", "continues", "clarifies", "follow_up"):
                relation = "new"
            if relation in ("continues", "clarifies", "follow_up") and not state.answered:
                relation = "new"
            # Only the first question of this speech can join the one before it, and
            # only if this speech itself starts by referring back ("And how would…").
            opening = re.split(r"(?<=[.?!])\s+", said.strip())[0] if had_audio and said else question
            if (relation in ("new", "follow_up") and state.answered and source_is_speech(item)
                    and item is questions[0]
                    and time.time() - _last_asked < TOGETHER_WITHIN_S
                    and state.my_speech_at < _last_asked
                    and _REFERS_BACK.search(opening)):
                print(f"  [detect] asked right after the last question, before you answered — "
                      f"one question: {question[:80]}")
                relation = "continues"
            # A continuation or clarification REPLACES the previous question (so it
            # isn't rejected as a rewording of it). If the model gave only the new
            # half, put the two together here.
            merges = relation in ("continues", "clarifies")
            if merges and not dedup.contains_question(question, state.answered[-1]):
                question = f"{state.answered[-1].rstrip(' ?.')} — {question[0].lower() + question[1:]}"
            previous = state.answered.pop() if merges else None
            if dedup.is_duplicate(question, wording_only=relation == "follow_up"):
                if previous is not None:
                    state.answered.append(previous)
                print(f"  [detect] not answered — already answered: {question[:100]}")
                outcome["result"] = "dropped — already answered"
                continue
            state.answered.append(question)
        outcome.update(result="answered", relation=relation, asked_as=question)
        kind = item.get("kind") if item.get("kind") in ("coding", "screen", "open") else "open"
        source = item.get("source") or "speech"
        note = {"continues": " (completes the previous question)",
                "clarifies": " (the previous question, asked more specifically)",
                "follow_up": " (follow-up to the previous question)"}.get(relation, "")
        if source == "speech":
            _last_asked = time.time()
        print(f"  ➜ question [{kind}/{source}]{note}: {question[:120]}")
        state.answer_q.put({
            "question": question,
            "kind": kind,
            "source": source,
            "frame": frame,
            "context": context,
            "heard_at": heard_at if source == "speech" else None,
            "continues": merges,
            "relation": relation,
            "about_me": bool(item.get("about_me")),
            "asked_at": asked_at,
            "replaces": previous,  # the earlier question this one takes over from (or None)
        })
    if record is not None:
        found = len(data.get("questions") or [])
        short = (record.get("model") or "").replace("gemini-", "")
        print(f"  [detect] sent {_summary(record)} to {short} → "
              + (f"{found} question{'s' if found != 1 else ''}" if found else "no question in it"))
        if _fragment and said and _fragment[0] == said:
            record["held_to_join_with_next"] = said  # short and no question: may be a question's first half
        record["transcript_kept"] = said
        record["questions"] = outcomes
        _log(record)
    session.write()


# ─── Worker thread ────────────────────────────────────────────────────────────

def worker() -> None:
    """Batches pending observations into as few Gemini calls as possible."""
    next_allowed = 0.0
    last_call = 0.0
    throttled = False  # after a rate-limit / busy error, everything waits the backoff
    failures = 0  # consecutive temporary failures, for backoff
    global _held
    while True:
        with state.obs_cv:
            if _held:
                # Unfinished speech: wait for the next clip, or until it's clear none is
                # coming. A "speaking" signal wakes this up and moves the deadline.
                while not any(o.get("audio") for o in state.pending):
                    remaining = _hold_deadline() - time.time()
                    if remaining <= 0:
                        break
                    seen = (state.speech["started"], state.speech["ended"])
                    state.obs_cv.wait_for(
                        lambda: any(o.get("audio") for o in state.pending)
                        or (state.speech["started"], state.speech["ended"]) != seen,
                        timeout=remaining)
            else:
                state.obs_cv.wait_for(lambda: bool(state.pending))

        # Respect the rate limit; anything arriving meanwhile joins this batch.
        # Speech skips most of the wait: it's what someone is waiting on.
        while True:
            with state.obs_cv:
                has_speech = bool(_held) or any(o.get("audio") for o in state.pending)
            gate = (min(next_allowed, last_call + SPEECH_GAP)
                    if has_speech and not throttled else next_allowed)
            delay = gate - time.time()
            if delay <= 0:
                break
            with state.obs_cv:  # wake early if speech arrives while waiting on a screenshot
                state.obs_cv.wait(timeout=delay)

        with state.obs_cv:
            batch = state.pending[:]
            state.pending.clear()
        known_text, may_hold = None, True
        if _held:
            held, _held = _held, None
            if any(o.get("audio") for o in batch):  # the rest arrived: join the audio
                print(f"  [join] joining with the next clip: {held['text'][:60]}…")
            else:  # nothing more came: send it as it was heard
                print(f"  [join] nothing more came — sending it as it is: {held['text'][:60]}")
                known_text, may_hold = held["text"], False
            batch = held["batch"] + batch
        if not batch:
            continue
        if not gemini.has_key_for(config.values["detect_model"]):
            print("[detect] no API key set for the detection model — skipping")
            continue

        state.is_detecting = True
        last_call = time.time()
        next_allowed = last_call + float(config.values.get("detect_interval", 5))
        throttled = False
        heard_at = max((o["t"] for o in batch if o.get("audio")), default=None)
        levels = [o["level"] for o in batch if o.get("level") is not None]
        try:
            data, frame = detect(batch, known_text=known_text, may_hold=may_hold)
            if data.get("_held"):  # unfinished: waiting for the rest (see detect())
                continue
            if heard_at:
                print(f"[timing] question detection took {time.time() - last_call:.1f} s")
            if levels:
                print(f"  [audio] peak {max(levels):.0f} dB")
            handle(data, frame, any(o.get("audio") for o in batch), heard_at,
                   [o.get("clip") for o in batch if o.get("audio")])
            failures = 0
        except Exception as exc:
            if gemini.is_rate_limit(exc) or gemini.is_temporary(exc) or getattr(exc, "retry", False):
                failures += 1
                if gemini.is_rate_limit(exc):
                    wait, why = 20, "rate-limited"
                else:
                    wait, why = min(30, 3 * 2 ** (failures - 1)), "Gemini busy"  # 3, 6, 12, 24, 30 s
                if getattr(exc, "switched", False):  # another model now: no need to wait it out
                    wait, failures = 1, 0
                if not (gemini.is_rate_limit(exc) or gemini.is_temporary(exc)):
                    why = "error"
                print(f"[detect] {getattr(exc, 'model', 'Gemini')}: {why} ({gemini.short_error(exc)}) — "
                      f"retrying in {wait} s with {gemini.model('detect')}, same speech")
                next_allowed = time.time() + wait
                throttled = True
                if not state.capturing():  # stopped meanwhile: don't keep trying
                    print("  [detect] session stopped — not retrying")
                    continue
                with state.obs_cv:
                    # Put the batch back in front of anything newer. Keep the last
                    # ~2 minutes of speech plus the latest screenshot and page text,
                    # so a question isn't lost to a temporary error.
                    keep = [o for o in batch if o.get("audio")][-8:]
                    for key in ("frame", "page"):
                        last = next((o for o in reversed(batch)
                                     if o.get(key) and not o.get("audio")), None)
                        if last:
                            keep.append(last)
                    keep.sort(key=lambda o: o["t"])
                    state.pending[0:0] = keep
            else:
                print(f"[detect] {exc}")
                events.broadcast({"type": "frame_error", "message": str(exc)})
        finally:
            state.is_detecting = False