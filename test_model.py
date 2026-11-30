"""Test whether a model can do this app's two Gemini jobs, without adding it.

Runs the same kinds of calls the app makes, with the app's real prompts:
  1. a plain call (does the model answer at all, and how fast)
  2. the settings the app sends: a system instruction, a JSON reply format,
     and each thinking level
  3. detection: three speech samples, checked against what should be found
  4. answering: two questions streamed, timed to the first words
  5. (optional) a screenshot, with --image

Run it from the tab-assistant folder (it uses your saved API key):
    python3 test_model.py                              # gemma-4-26b-a4b-it
    python3 test_model.py gemma-4-31b-it
    python3 test_model.py gemma-4-26b-a4b-it --compare gemini-3.1-flash-lite
    python3 test_model.py gemma-4-26b-a4b-it --image ~/Desktop/screenshot.png
    python3 test_model.py groq:openai/gpt-oss-120b      # Groq models: "groq:" + the name

Each model uses about 15 requests of its daily free quota.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from google.genai import types

from tab_assistant import answerer, config, detector, gemini, profile_docs
from tab_assistant.prompts import DETECT_PROMPT, SYSTEM_PROMPT, TRANSCRIBED_TASK

TIMEOUT_MS = 30_000
THINKING_LEVELS = ["MINIMAL", "LOW", "MEDIUM", "HIGH"]

# Speech → the questions detection should find (from the mock interviews).
DETECT_CASES = [
    ("How was your day?", 0),
    ("What is the difference between overfitting and underfitting?", 1),
    ("How would you flip a linked list? Can you do it without a loop?", 2),
]
ANSWER_CASES = [
    ("What is the difference between a list and an array?", "open"),
    ("How would you flip a linked list?", "coding"),
]


def short(exc: Exception) -> str:
    return gemini.short_error(exc)[:160]


def busy(exc: Exception) -> bool:
    """Google's side failing (busy, internal error), not the model refusing the call."""
    return gemini.is_temporary(exc) or "500" in str(exc) or "INTERNAL" in str(exc)


def call(model: str, contents, **cfg):
    """One call; a busy or internal error is tried once more after 3 s."""
    for attempt in (1, 2):
        started = time.time()
        try:
            resp = gemini.generate(
                model, contents,
                types.GenerateContentConfig(http_options=gemini.http_options(TIMEOUT_MS), **cfg))
            return resp, time.time() - started
        except Exception as exc:
            if attempt == 2 or not busy(exc):
                raise
            time.sleep(3)


def thinking(level: str | None):
    return types.ThinkingConfig(thinking_level=level) if level else None


def test(model: str, image: Path | None) -> dict:
    print(f"\n{'=' * 64}\n  {model}\n{'=' * 64}")
    res: dict = {"model": model}

    # 1. Plain call
    try:
        resp, s = call(model, ["Reply with just the word: ready"])
        print(f"1. plain call ............ ok ({s:.1f} s): {(resp.text or '').strip()[:40]!r}")
        res["plain_s"] = s
    except Exception as exc:
        print(f"1. plain call ............ FAILED: {short(exc)}")
        print("   (Google is busy with this model right now — try again later)" if busy(exc)
              else "   (the model can't be used with this key — stopping here)")
        return res

    # 2. Settings the app sends
    try:
        _, s = call(model, ["Say hi."], system_instruction="Answer in one word.")
        res["system"] = True
        print(f"2. system instruction .... ok ({s:.1f} s)")
    except Exception as exc:
        res["system"] = False
        print(f"2. system instruction .... REJECTED: {short(exc)}")
    try:
        resp, s = call(model, ["Speech: \"What is RAG?\" List the questions in it."],
                       response_mime_type="application/json", response_schema=detector.Detection)
        json.loads(resp.text)
        res["json"] = True
        print(f"   JSON reply format ..... ok ({s:.1f} s)")
    except Exception as exc:
        res["json"] = False
        print(f"   JSON reply format ..... FAILED: {short(exc)}")
    res["thinking"] = []
    for level in THINKING_LEVELS:
        try:
            _, s = call(model, ["What is 2 + 2?"], thinking_config=thinking(level))
            res["thinking"].append(level)
            print(f"   thinking {level:<8} ..... ok ({s:.1f} s)")
        except Exception as exc:
            print(f"   thinking {level:<8} ..... rejected: {short(exc)}")

    # 3. Detection, with the app's real prompt
    det_level = next((lv for lv in ("MINIMAL", "LOW") if lv in res["thinking"]), None)
    use_json = res.get("json")
    print(f"3. detection (thinking {det_level or 'default'}"
          f"{'' if use_json else ', JSON asked for in words only'}):")
    res["detect"] = []
    for speech, expected in DETECT_CASES:
        prompt = DETECT_PROMPT.format(
            inputs="what was just said (below)", transcript="(none yet)", answered="(none yet)",
            page="", speech=f"\nWhat was just said (the latest speech, from speech recognition):\n"
                            f"<<<\n{speech}\n>>>\n",
            transcript_task=TRANSCRIBED_TASK)
        cfg = dict(thinking_config=thinking(det_level))
        if use_json:
            cfg.update(response_mime_type="application/json", response_schema=detector.Detection)
        else:
            prompt += "\nReply with JSON only: {\"transcript\": str, \"questions\": [{\"question\", \"kind\", \"source\"}]}"
        try:
            resp, s = call(model, [prompt], **cfg)
            text = (resp.text or "").strip().removeprefix("```json").removesuffix("```").strip()
            found = [q.get("question", "") for q in json.loads(text).get("questions", [])]
            ok = len(found) == expected
            res["detect"].append((s, ok))
            print(f"   {'ok  ' if ok else 'MISS'} {s:4.1f} s  {speech[:46]!r} → {len(found)} "
                  f"(expected {expected}){': ' + ' | '.join(found) if found else ''}")
        except Exception as exc:
            res["detect"].append((None, False))
            print(f"   FAIL       {speech[:46]!r}: {short(exc)}")

    # 4. Answering, streamed, with the app's real prompts
    ans_level = next((lv for lv in ("LOW", "MEDIUM", "MINIMAL") if lv in res["thinking"]), None)
    print(f"4. answering (streamed, thinking {ans_level or 'default'}"
          f"{'' if res.get('system') else ', system prompt put in the message'}):")
    res["answer"] = []
    for question, kind in ANSWER_CASES:
        prompt = answerer._build_prompt({"question": question, "kind": kind, "source": "speech"})
        cfg = dict(max_output_tokens=8192, thinking_config=thinking(ans_level))
        contents = [prompt]
        if res.get("system"):
            cfg["system_instruction"] = SYSTEM_PROMPT
        else:
            contents = [SYSTEM_PROMPT + "\n\n" + prompt]
        try:
            for attempt in (1, 2):
                started, first, text = time.time(), None, ""
                try:
                    for chunk in gemini.generate_stream(
                            model, contents,
                            types.GenerateContentConfig(http_options=gemini.http_options(TIMEOUT_MS), **cfg)):
                        if getattr(chunk, "text", None):
                            first = first or time.time() - started
                            text += chunk.text
                    break
                except Exception as exc:
                    if attempt == 2 or text or not busy(exc):
                        raise
                    time.sleep(3)
            total = time.time() - started
            res["answer"].append((first, total))
            print(f"   first words {first or 0:4.1f} s, done {total:4.1f} s, {len(text):5} chars  "
                  f"{question!r}")
            print("      " + text.strip().replace("\n", " ")[:150] + " …")
        except Exception as exc:
            res["answer"].append((None, None))
            print(f"   FAIL {question!r}: {short(exc)}")

    # 5. Screenshot
    if image:
        mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
        try:
            resp, s = call(model, [types.Part.from_bytes(data=image.read_bytes(), mime_type=mime),
                                   "What question or problem does this screenshot show? One sentence."])
            print(f"5. screenshot ............ ok ({s:.1f} s): {(resp.text or '').strip()[:120]}")
        except Exception as exc:
            print(f"5. screenshot ............ FAILED: {short(exc)}")
    return res


def summary(results: list[dict]) -> None:
    print(f"\n{'=' * 64}\n  Summary\n{'=' * 64}")
    for r in results:
        if "plain_s" not in r:
            print(f"  {r['model']}: not usable")
            continue
        det = [s for s, _ in r["detect"] if s is not None]
        right = sum(1 for _, ok in r["detect"] if ok)
        firsts = [f for f, _ in r["answer"] if f]
        print(f"  {r['model']}")
        print(f"    settings : system instruction {'yes' if r['system'] else 'NO'}, "
              f"JSON format {'yes' if r['json'] else 'NO'}, thinking {', '.join(r['thinking']) or 'NONE'}")
        print(f"    detection: {right}/{len(DETECT_CASES)} right"
              + (f", {sum(det) / len(det):.1f} s on average" if det else ""))
        if firsts:
            print(f"    answers  : first words after {sum(firsts) / len(firsts):.1f} s on average")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="gemma-4-26b-a4b-it")
    ap.add_argument("--compare", action="append", default=[], metavar="MODEL",
                    help="also test this model, for comparison (can repeat)")
    ap.add_argument("--image", type=Path, help="a screenshot to test image input with")
    args = ap.parse_args()
    config.load()
    profile_docs.load()  # the answer prompt changes when a CV is loaded, as in the app
    for m in [args.model, *args.compare]:
        if not gemini.has_key_for(m):
            sys.exit(f"No API key for {m} — set it in the app's settings first.")
    if args.image and not args.image.expanduser().exists():
        sys.exit(f"No such image: {args.image}")
    image = args.image.expanduser() if args.image else None
    print("Nothing is changed in your settings: this only tests the model(s).")
    summary([test(m, image) for m in [args.model, *args.compare]])


if __name__ == "__main__":
    main()