"""Shared Gemini client, error classification, and which model each job uses.

generate() / generate_stream() send a request to whichever provider the model
belongs to: Gemini, or Groq for models named "groq:<name>" (groq_api.py)."""

from __future__ import annotations

import re
import threading
import time

from google import genai
from google.genai import types

from . import config, groq_api

_client: genai.Client | None = None
_client_key = ""
_client_lock = threading.Lock()


def client() -> genai.Client:
    """Shared Gemini client, kept alive for the life of the server.

    google-genai closes a Client's connection when the Client object is garbage
    collected, so a throwaway `genai.Client(...).models.generate_content(...)`
    fails with "Cannot send a request, as the client has been closed".
    """
    global _client, _client_key
    key = config.values["api_key"]
    if not key:
        raise RuntimeError("No Gemini API key configured.")
    with _client_lock:
        if _client is None or _client_key != key:
            _client = genai.Client(api_key=key)
            _client_key = key
        return _client


def generate(model: str, contents: list, cfg: types.GenerateContentConfig):
    """One reply from `model` — Gemini, or Groq for "groq:…" models."""
    if groq_api.is_groq(model):
        return groq_api.generate(model, contents, cfg)
    return client().models.generate_content(model=model, contents=contents, config=cfg)


def generate_stream(model: str, contents: list, cfg: types.GenerateContentConfig):
    """A streamed reply from `model` — Gemini, or Groq for "groq:…" models."""
    if groq_api.is_groq(model):
        return groq_api.generate_stream(model, contents, cfg)
    return client().models.generate_content_stream(model=model, contents=contents, config=cfg)


def has_key_for(model: str) -> bool:
    return bool(groq_api.api_key() if groq_api.is_groq(model) else config.values.get("api_key"))


# ─── Backup models ────────────────────────────────────────────────────────────
# Gemini's "busy" errors, slow spells and quota limits usually hit one model at a
# time. When a main model (detection's or the answers') fails or is slow twice in
# a row, every job using it switches to the first free model in config
# "backup_model" — one name, or several separated by commas, in order of
# preference — for a few minutes, then tries the main model again. A backup that
# fails too is rested for 10 min and the next one in the list takes over.

SLOW_S = {"detect": 8.0, "respond": 12.0}  # a call slower than this counts as a strike
STRIKES_TO_SWITCH = 2
BACKUP_FOR_S = 180
BACKUP_REST_S = 150  # a backup that fails isn't used again for this long (Gemini outages are often short)

# main model → {"strikes": {job: bad calls in a row}, "until": end of its backup period}.
# Strikes are counted per job (a fast answer doesn't cancel out slow detection);
# the switch is shared by every job on that main model.
_routes: dict[str, dict] = {}
_routes_lock = threading.Lock()

_rest: dict[str, float] = {}       # backup → not used before (it failed as a backup)
# Models out of quota (e.g. the free tier's daily limit), until Google's retry
# time: no job uses them before then, as main model or as backup.
_out_until: dict[str, float] = {}


def _usable(model: str) -> bool:
    return bool(model) and time.time() >= _out_until.get(model, 0.0)


def _available(model: str) -> bool:
    return _usable(model) and time.time() >= _rest.get(model, 0.0)


def _retry_seconds(exc: Exception | None) -> float:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", str(exc or ""))
    return float(m.group(1)) if m else 0.0


def _note_quota(model: str, exc: Exception | None) -> None:
    """A quota error with a long retry time (a daily limit): stop using that model until then."""
    wait = _retry_seconds(exc)
    if wait >= 60 and _out_until.get(model, 0.0) < time.time() + wait - 1:
        _out_until[model] = time.time() + wait
        h, m = divmod(int(wait) // 60, 60)
        print(f"[gemini] {model} is out of quota — not using it for {f'{h} h ' if h else ''}{m} min")


def _main_model(job: str) -> str:
    return config.values["detect_model" if job == "detect" else "respond_model"]


def backups(job: str) -> list[str]:
    """This job's backups, in order. A name that is this job's own main model is
    replaced by the other job's main model, so with detection on one model and
    answers on another, each backs up the other."""
    raw = config.values.get("backup_model") or ""
    names = raw if isinstance(raw, list) else str(raw).split(",")
    main = _main_model(job)
    other = _main_model("respond" if job == "detect" else "detect")
    out: list[str] = []
    for name in names:
        name = str(name).strip()
        if name == main:
            name = other
        if name and name != main and name not in out:
            out.append(name)
    return out


def _backup_model(job: str) -> str:
    """The first backup that isn't out of quota or resting ("" = none free)."""
    return next((b for b in backups(job) if _available(b)), "")


def model(job: str) -> str:
    """The model to use now for `job` ("detect" or "respond")."""
    main = _main_model(job)
    with _routes_lock:
        backup = _backup_model(job)
        if not _usable(main) and backup:  # main is out of quota for now
            return backup
        route = _routes.setdefault(main, {"strikes": {}, "until": 0.0})
        if route["until"]:
            if time.time() < route["until"] and backup:
                return backup
            route["until"] = 0.0
            print(f"[{job}] trying {main} again")
        return main


def short_error(exc: Exception | None) -> str:
    """The first line of Google's error, for the log — plus, for quota errors,
    which limit was hit and when to retry (they're at the end of the message)."""
    text = " ".join(str(exc or "").split())
    short = text[:160] + ("…" if len(text) > 160 else "")
    limit = re.search(r"quotaId['\"]?\s*:\s*['\"]([^'\"]+)", text)
    delay = re.search(r"retryDelay['\"]?\s*:\s*['\"]([^'\"]+)", text)
    if limit or delay:
        short += (f" [limit: {limit.group(1)}" if limit else " [") + \
                 (f"; retry in {delay.group(1)}]" if delay else "]")
    return short


def report(job: str, used: str, ok: bool, seconds: float | None = None,
           error: Exception | None = None) -> bool:
    """Record how a call went. Returns True if `job` just switched model."""
    if not ok and error is not None and is_rate_limit(error):
        _note_quota(used, error)
    main = _main_model(job)
    slow = seconds is not None and seconds > SLOW_S.get(job, 10.0)
    with _routes_lock:
        route = _routes.setdefault(main, {"strikes": {}, "until": 0.0})
        strikes = route["strikes"]
        if used != main:  # a backup
            if ok:
                return False
            # It failed too: rest it, and move on to the next backup in the list —
            # or back to the main model if no other backup is free.
            _rest[used] = time.time() + BACKUP_REST_S
            nxt = _backup_model(job)
            if nxt:
                where = f"trying {nxt}"
            elif _usable(main):
                route["until"] = 0.0
                strikes.clear()
                where = f"no other backup free — back to {main}"
            else:
                where = "no other backup free"
            print(f"[{job}] backup {used} failed too ({short_error(error)}) — {where}; "
                  f"not using {used} for {BACKUP_REST_S / 60:g} min")
            return True
        if ok and not slow:
            strikes[job] = 0
            return False
        strikes[job] = strikes.get(job, 0) + 1
        if error is not None and is_rate_limit(error):
            strikes[job] = STRIKES_TO_SWITCH  # quota used up: waiting won't help, switch now
        backup = _backup_model(job)
        if strikes[job] < STRIKES_TO_SWITCH or not backup:
            return False
        strikes.clear()
        route["until"] = time.time() + BACKUP_FOR_S
    why = (f"slow ({seconds:.1f} s)" if ok else
           "out of quota" if error is not None and is_rate_limit(error) else "failing")
    print(f"[{job}] {main} is {why} — using {backup} for the next {BACKUP_FOR_S // 60} min"
          " (detection and answers)")
    return True


def rejects_thinking(exc: Exception) -> bool:
    """The model refused the thinking setting (e.g. 3.8 Flash has no "minimal")."""
    text = str(exc).lower()
    return "think" in text or "minimal" in text


def http_options(timeout_ms: int) -> types.HttpOptions:
    """One attempt per call. Some google-genai versions quietly retry busy errors
    for minutes inside a single call; the app does its own retrying and switches
    to the backup, which only works if it hears about the failure straight away."""
    return types.HttpOptions(timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1))


def is_rate_limit(exc: Exception) -> bool:
    text = str(exc)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def is_temporary(exc: Exception) -> bool:
    """Server-side hiccups worth retrying: overloaded (503), internal (500), timeouts."""
    text = str(exc)
    return any(s in text for s in (
        "503", "UNAVAILABLE", "500", "INTERNAL", "overloaded", "high demand",
        "504", "DEADLINE_EXCEEDED", "timed out",
    ))