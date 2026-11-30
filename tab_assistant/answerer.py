"""Answering: one question at a time from state.answer_q, streamed to the window."""

from __future__ import annotations

import time
import re
from datetime import datetime

from google.genai import types

from . import config, dedup, events, gemini, profile_docs, session, state
from .prompts import SYSTEM_PROMPT

# Reasoning level for spoken questions (about you, concepts, general knowledge).
# "minimal" or "low" start the answer sooner; "medium" or "high" are slower
# but more accurate on spoken puzzles. Coding / screen / typed questions use
# the configured level.
SPOKEN_THINKING = "medium"
_no_minimal: set[str] = set()  # answer models that rejected "minimal"

# Reasoning about a hard problem can take a while before the first word.
TIMEOUT_MS = 30_000

# Simple questions need little reasoning: "low" thinking answers them sooner and
# uses fewer tokens. Questions about you are told from the CV (no puzzle to
# solve); short "what is / difference between / explain" questions are recall.
SIMPLE_THINKING = "low"
SIMPLE_MAX_WORDS = 20
_SIMPLE_START = re.compile(
    r"^(what (is|are|does|do)|what's|define|explain|describe|difference between|"
    r"what('s| is) the difference|name|list|which (is|are)|who (is|was))\b", re.I)

# Questions the detector didn't flag as being about you, but clearly are.
_ABOUT_ME = re.compile(
    r"\b(yourself|your (cv|resume|résumé|background|experience|projects?|career|role|team|"
    r"strengths?|weakness(es)?|biggest|favou?rite|last job|current job)|tell me about a time|"
    r"why (this|our) (role|company|job|position)|why do you want|have you (ever )?(used|worked|"
    r"built|led|managed|done|deployed))\b", re.I)


_STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "with", "own", "this",
         "that", "these", "those", "most", "main", "current", "recent", "latest", "first"}


def _mentions_cv(question: str) -> bool:
    """The question names something from the CV: "your Inventory Dashboard",
    "at Example Corp", "the order tracking system"."""
    cv = ((profile_docs._docs.get("cv") or {}).get("text") or "").lower()
    if not cv:
        return False
    # "your X Y Z": the longest run of up to 4 words after "your" that the CV contains
    for m in re.finditer(r"\byour\s+((?:[\w&.+#/-]+\s+){0,3}[\w&.+#/-]+)", question, re.I):
        words = m.group(1).split()
        for n in range(len(words), 0, -1):
            phrase = " ".join(words[:n]).lower().strip(".,?!")
            if len(phrase) >= 5 and not set(phrase.split()) <= _STOP and phrase in cv:
                return True
    # Names of two or more capitalised words ("Inventory Dashboard", "Example Corp")
    for m in re.finditer(r"\b([A-Z][\w&.+#/-]*(?:\s+[A-Z][\w&.+#/-]*)+)", question):
        if m.group(1).lower() in cv:
            return True
    # A distinctive project phrase from the CV, e.g. "order tracking system"
    q = re.sub(r"[^a-z0-9&+# ]", " ", question.lower())
    words = [w for w in q.split() if w not in _STOP]
    for i in range(len(words) - 1):
        if len(words[i]) > 3 and f"{words[i]} {words[i + 1]}" in cv and re.search(r"\byou\b", question, re.I):
            return True
    return False


def needs_profile(job: dict) -> bool:
    """Does this answer need the CV / job description? Questions about you do —
    and screenshots, whose question we can't read beforehand (they're taken on
    request or when the screen changes, so they're few)."""
    source = job.get("source")
    if source in ("snapshot", "screen"):
        return True
    if source not in (None, "speech", "manual") or job.get("kind") != "open":
        return False
    question = job.get("question", "")
    return bool(job.get("about_me") or _ABOUT_ME.search(question) or _mentions_cv(question))


def _build_prompt(job: dict) -> str:
    prompt = f"Question ({job['kind']}):\n{job['question']}"
    relation = job.get("relation") or ("continues" if job.get("continues") else "new")
    if relation == "continues":
        prompt += ("\n\n(This is the full version of the previous question, which was "
                   "cut off mid-sentence and answered too early. Answer this whole "
                   "question; don't build on the earlier partial answer.)")
    elif relation == "clarifies":
        prompt += ("\n\n(The interviewer re-asked the previous question more specifically. "
                   "Answer this version in full, so it replaces the earlier answer.)")
    elif relation == "follow_up":
        prompt += ("\n\n(A follow-up to the previous question. Build on the earlier "
                   "answer: add new detail or depth, don't repeat its points.)")
    if profile_docs.has_cv():
        if needs_profile(job):
            prompt += ("\n\n(Answer as me, in the first person. This question is about me: "
                       "use my CV — CV mode rules.)")
        else:
            prompt += ("\n\n(Answer as me, in the first person — what I'll say out loud — "
                       "answering the question directly and correctly on its own. My CV is "
                       "loaded but left out here to keep this short: never say that no CV is "
                       "loaded. If the question does turn out to be about my own work, give the "
                       "shape of a strong answer without inventing details.)")
    if job.get("context"):
        prompt = (f"Recent speech in the tab, for context:\n<<<\n{job['context']}\n>>>\n"
                  "Other questions in that speech, including ones asked after this one, are "
                  "answered separately: answer ONLY the question below, exactly as asked — e.g. "
                  "if it asks how to do something, don't answer a later \"can you do it without "
                  "X?\" instead.\n\n" + prompt)
    prompt = session.qa_history() + prompt
    if job.get("page"):
        prompt = f"Text read from the page:\n<<<\n{job['page']}\n>>>\n\n" + prompt
    if job.get("frame"):
        prompt = ("The attached screenshot shows the tab when the question came up. "
                  "Read the question's details and options from it.\n\n") + prompt
    return prompt


def is_simple(job: dict) -> bool:
    """A spoken question that needs little reasoning (see SIMPLE_THINKING)."""
    if job.get("source") != "speech" or job.get("kind") != "open":
        return False
    if needs_profile(job):
        return True
    question = job.get("question", "").strip()
    return len(question.split()) <= SIMPLE_MAX_WORDS and bool(_SIMPLE_START.match(question))


def _thinking_level(job: dict, model: str) -> str:
    level = str(config.values.get("respond_thinking", "medium")).lower()
    if job.get("source") == "speech" and job.get("kind") == "open" and level != "off":
        level = SIMPLE_THINKING if is_simple(job) else SPOKEN_THINKING  # spoken: start sooner
    if level == "minimal" and model in _no_minimal:
        level = "low"
    return level


def _thinking_config(level: str):
    return None if level == "off" else types.ThinkingConfig(thinking_level=level.upper())


# Why Gemini ended a stream. Anything but STOP on an answer with text means it
# was cut short (e.g. MAX_TOKENS: thinking counts towards the limit). The safety
# reasons are Gemini refusing — those aren't continued.
_REFUSALS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


def _finish_reason(chunk) -> str | None:
    try:
        reason = chunk.candidates[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        return None
    if reason is None:
        return None
    return str(getattr(reason, "name", reason)).split(".")[-1]


def _continue(parts: list, prompt: str, system: str, answer: str) -> str:
    """The answer was cut off: have a model write the rest, from exactly where it
    stops, streamed into the window after what's already there. Returns the rest."""
    added = ""
    cont = prompt if not answer else (
        prompt + "\n\n(Your answer so far was cut off mid-way. Here it is:\n<<<\n" + answer +
        "\n>>>\nContinue it from exactly where it stops. Output only the rest — don't "
        "repeat anything, no preamble.)")
    thinking = types.ThinkingConfig(thinking_level="LOW")
    for attempt in range(3):
        model = gemini.model("respond")
        try:
            for chunk in gemini.generate_stream(
                model,
                parts + [cont],
                types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=8192,
                    thinking_config=thinking,
                    http_options=gemini.http_options(TIMEOUT_MS),
                ),
            ):
                text = getattr(chunk, "text", None)
                if text:
                    added += text
                    events.broadcast({"type": "chunk", "text": text})
            print(f"[answer] finished it with {model} (+{len(added)} characters)")
            return added
        except Exception as exc:
            if added:
                return added
            if thinking is not None and gemini.rejects_thinking(exc):
                thinking = None
                continue
            gemini.report("respond", model, ok=False, error=exc)
            print(f"[answer] couldn't finish it with {model} ({gemini.short_error(exc)})")
            time.sleep(2)
    return added


def generate(job: dict) -> str:
    state.is_generating = True
    answer = ""
    try:
        parts = []
        if job.get("frame"):
            parts.append(types.Part.from_bytes(data=job["frame"], mime_type="image/jpeg"))
        prompt = _build_prompt(job)
        model = gemini.model("respond")  # the main model, or the backup while it's busy / slow
        level = _thinking_level(job, model)
        thinking = _thinking_config(level)
        started = time.time()
        first_words = False
        # The CV / job description only go with questions about you (they're the
        # biggest part of the prompt).
        system = SYSTEM_PROMPT + (profile_docs.prompt() if needs_profile(job) else "")
        finish = None      # why the stream ended
        broke = None       # the error that cut the stream off after some text

        for attempt in range(4):
            called = time.time()
            try:
                for chunk in gemini.generate_stream(
                    model,
                    parts + [prompt],
                    types.GenerateContentConfig(
                        system_instruction=system,
                        # Thinking tokens count towards this limit, so it has to
                        # be much bigger than the visible answer.
                        max_output_tokens=8192,
                        thinking_config=thinking,
                        http_options=gemini.http_options(TIMEOUT_MS),
                    ),
                ):
                    finish = _finish_reason(chunk) or finish
                    text = getattr(chunk, "text", None)
                    if text:
                        if not first_words:
                            first_words = True
                            gemini.report("respond", model, ok=True, seconds=time.time() - called)
                            msg = (f"[timing] answer started after {time.time() - started:.1f} s "
                                   f"(thinking {level}{', with CV' if needs_profile(job) and profile_docs.has_cv() else ''})")
                            if model != config.values["respond_model"]:
                                msg += f" (backup: {model})"
                            if job.get("heard_at"):
                                # The clip arrives ~0.6 s after the speaker stops (the pause it waits for).
                                msg += (f" — {time.time() - job['heard_at'] + 0.6:.1f} s after "
                                        f"the speaker stopped")
                            print(msg)
                        answer += text
                        events.broadcast({"type": "chunk", "text": text})
                break
            except Exception as exc:
                if answer:  # cut off mid-answer: finished below, from where it stopped
                    broke = exc
                    break
                # Some models don't take "minimal" (e.g. 3.8 Flash): use "low" (and remember that).
                if level == "minimal" and gemini.rejects_thinking(exc):
                    print(f"[answer] {model} rejected thinking minimal — using low")
                    _no_minimal.add(model)
                    level = "low"
                    thinking = _thinking_config(level)
                    continue
                # Some models don't take a thinking setting: retry without it.
                if thinking is not None and gemini.rejects_thinking(exc):
                    print(f"[answer] {model} rejected thinking — answering without it")
                    thinking = None
                    continue
                on_backup = model != config.values["respond_model"]
                if attempt < 3 and (gemini.is_rate_limit(exc) or gemini.is_temporary(exc) or on_backup):
                    timed_out = "timed out" in str(exc).lower()
                    why = ("Rate-limited" if gemini.is_rate_limit(exc) else
                           f"Gemini sent nothing for {TIMEOUT_MS // 1000} s" if timed_out
                           else "Gemini busy" if gemini.is_temporary(exc) else "error")
                    why += f" ({gemini.short_error(exc)})"
                    gemini.report("respond", model, ok=False, error=exc)
                    now_model = gemini.model("respond")
                    if now_model != model:  # switched (to the backup, or back from it): go right away
                        model, wait = now_model, 0
                        level = _thinking_level(job, model)
                        thinking = _thinking_config(level)
                    else:
                        wait = 15 if gemini.is_rate_limit(exc) else 0 if timed_out else 4 * (attempt + 1)
                    print(f"[answer] {why} — retrying in {wait} s with {model}")
                    time.sleep(wait)
                    continue
                raise

        # Cut short? Finish it rather than leave half an answer.
        if broke is not None:
            gemini.report("respond", model, ok=False, error=broke)
            why = f"the stream broke: {gemini.short_error(broke)}"
        elif finish and finish not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
            why = finish
        elif not answer:
            why = "no text came back"
        else:
            why = None
        if why and finish in _REFUSALS:
            print(f"[answer] Gemini stopped the answer ({finish}) — not continuing it")
        elif why:
            print(f"[answer] stopped early ({why}) after {len(answer)} characters — continuing")
            answer += _continue(parts, prompt, system, answer)
        events.broadcast({"type": "done"})
    except Exception as exc:
        events.broadcast({"type": "error", "message": str(exc)})
        events.broadcast({"type": "done"})
        answer = answer or f"[error] {exc}"
    finally:
        state.is_generating = False
    return answer


def worker() -> None:
    """Answers one question at a time, in the order they were detected."""
    while True:
        job = state.answer_q.get()
        state.current_question = job["question"]
        job.setdefault("asked_at", datetime.now().isoformat(timespec="seconds"))
        try:
            events.broadcast({
                "type": "new_question",
                "question": job["question"],
                "kind": job["kind"],
                "source": job["source"],
                "relation": job.get("relation", "new"),
                "ts": time.time(),
            })
            # Typed questions with no session yet (no tab monitored since the
            # server started) get one of their own, so they're saved too.
            if job["source"] == "manual" and not state.session:
                session.new({"title": "Typed questions (no tab monitored)"}, keep_pending=True)
            answer = generate(job)
            with state.state_lock:
                if state.session:
                    state.session["qa"].append({
                        "asked": job["asked_at"],                              # when it was asked
                        "time": datetime.now().isoformat(timespec="seconds"),  # when the answer finished
                        "question": job["question"],
                        "kind": job["kind"],
                        "source": job["source"],
                        "answer": answer,
                    })
                    clips = state.my_answers.pop(job["question"], None)
                    if clips:
                        state.session["qa"][-1]["your_answer_audio"] = clips
                    if job.get("replaces"):
                        _take_over(job["replaces"], state.session["qa"][-1])
            session.write()
        except Exception as exc:
            print(f"[answer] {exc}")
        finally:
            state.answer_q.task_done()


def _take_over(previous: str, entry: dict) -> None:
    """This question replaced an earlier one (it completes or narrows it, or was
    asked together with it): mark the earlier Q&A entry, so the transcript and
    the review treat them as one question, and move any answer clips of yours
    to this one. Call with state.state_lock held."""
    for qa in reversed(state.session.get("qa", [])[:-1]):
        if qa.get("question") == previous and not qa.get("replaced_by"):
            qa["replaced_by"] = entry["question"]
            moved = qa.pop("your_answer_audio", None)
            if moved:
                entry["your_answer_audio"] = moved + entry.get("your_answer_audio", [])
                for m in state.session.get("my_speech", []):
                    if m.get("audio") in moved:
                        m["question"] = entry["question"]
            break


# ─── Queuing without detection ────────────────────────────────────────────────

def queue_snapshot(frame: bytes) -> None:
    """Screenshot taken with the response window's button: answer it directly."""
    with state.state_lock:
        page = state.last_page_text
    state.answer_q.put({
        "question": "Answer the question or solve the problem shown in this screenshot.",
        "kind": "screen",
        "source": "snapshot",
        "frame": frame,
        "context": session.recent_transcript(1500),
        "page": page[:4000] if page else "",
    })


def queue_direct(question: str, kind: str = "open", source: str = "manual") -> bool:
    """Skip detection and answer this question (manual box / tests). A typed
    question is always answered, even if it was asked before: you asked for it."""
    with state.state_lock:
        again = dedup.is_duplicate(question)
        if not again:
            state.answered.append(question)
    print(f"  ✍ typed question{' (asked before — answering again)' if again else ''}: {question[:90]}")
    state.answer_q.put({"question": question, "kind": kind, "source": source,
                        "frame": None, "context": session.recent_transcript(1500)})
    return True