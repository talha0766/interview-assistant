"""Groq models, through Groq's OpenAI-compatible API.

A model named "groq:<name>" (e.g. "groq:openai/gpt-oss-120b") anywhere a model
is set — detection, answers or the backup list — goes to Groq instead of
Gemini. gemini.generate() / gemini.generate_stream() call into here, so the
detector and answerer don't need to know which provider they're using.

What Groq models don't do that Gemini does:
  * audio: Groq models can't take a speech clip, so with a Groq model Whisper
    must be on (it is by default);
  * images: only the vision models (Llama 4 Scout / Maverick) can see
    screenshots — other models get a note that one was left out;
  * Gemini's thinking levels: gpt-oss and Qwen models get the closest
    "reasoning_effort"; other models simply answer.

Errors are worded like Gemini's (429 RESOURCE_EXHAUSTED, 503 UNAVAILABLE,
retryDelay) so the backup switching treats them the same way.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
from types import SimpleNamespace

import httpx

from . import config

BASE_URL = "https://api.groq.com/openai/v1"
PREFIX = "groq:"
MAX_OUTPUT_TOKENS = 4096   # Groq's free tier counts tokens per minute; answers fit in this
_VISION = re.compile(r"llama-4|vision|scout|maverick", re.I)

_http: httpx.Client | None = None
_http_lock = threading.Lock()
_no_reasoning: set[str] = set()  # models that rejected the reasoning settings


class GroqError(Exception):
    pass


def is_groq(model: str) -> bool:
    return str(model or "").startswith(PREFIX)


def api_key() -> str:
    return (config.values.get("groq_api_key") or os.environ.get("GROQ_API_KEY") or "").strip()


def _client() -> httpx.Client:
    global _http
    with _http_lock:
        if _http is None:
            _http = httpx.Client(base_url=BASE_URL)
        return _http


def _headers() -> dict:
    key = api_key()
    if not key:
        raise GroqError("No Groq API key set (settings, or GROQ_API_KEY).")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


# ─── Gemini request → Groq request ────────────────────────────────────────────

def _messages(name: str, contents: list, cfg) -> list[dict]:
    """Gemini contents (strings and Parts) → one system + one user message."""
    texts, images, dropped = [], [], 0
    for c in contents:
        if isinstance(c, str):
            texts.append(c)
            continue
        inline = getattr(c, "inline_data", None)
        if getattr(c, "text", None):
            texts.append(c.text)
        elif inline is not None:
            mime = inline.mime_type or ""
            if mime.startswith("audio/"):
                raise GroqError("400 INVALID_ARGUMENT: Groq models can't take audio — "
                                "turn Whisper on to use a Groq model")
            if mime.startswith("image/") and _VISION.search(name):
                images.append(f"data:{mime};base64,{base64.b64encode(inline.data).decode()}")
            else:
                dropped += 1
    if dropped:
        texts.insert(0, "(A screenshot of the tab was taken, but this model can't see images — "
                        "answer from the text below.)")
    system = getattr(cfg, "system_instruction", None) or ""
    schema = getattr(cfg, "response_schema", None)
    if schema is not None or getattr(cfg, "response_mime_type", None) == "application/json":
        shape = ""
        if schema is not None:
            try:
                shape = json.dumps(schema.model_json_schema())
            except Exception:
                shape = ""
        system = (system + "\n\n" if system else "") + (
            "Reply with a single JSON object only, no other text"
            + (f", matching this JSON schema:\n{shape}" if shape else "."))
    user: object = "\n\n".join(texts)
    if images:
        user = [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": {"url": u}} for u in images]
    out = [{"role": "system", "content": system}] if system else []
    return out + [{"role": "user", "content": user}]


def _reasoning(name: str, cfg) -> dict:
    """Gemini's thinking level → Groq's reasoning settings, for models that have them."""
    if name in _no_reasoning:
        return {}
    level = getattr(getattr(cfg, "thinking_config", None), "thinking_level", None)
    level = str(getattr(level, "value", level) or "").split(".")[-1].upper()
    if "gpt-oss" in name:
        effort = {"MINIMAL": "low", "LOW": "low", "MEDIUM": "medium", "HIGH": "high"}.get(level, "low")
        return {"reasoning_effort": effort, "include_reasoning": False}
    if "qwen3" in name:
        return {"reasoning_effort": "default" if level in ("MEDIUM", "HIGH") else "none",
                "reasoning_format": "hidden"}
    return {}


def _body(name: str, contents: list, cfg, stream: bool) -> dict:
    body = {"model": name, "messages": _messages(name, contents, cfg), "stream": stream,
            "max_completion_tokens": min(MAX_OUTPUT_TOKENS,
                                         getattr(cfg, "max_output_tokens", None) or MAX_OUTPUT_TOKENS)}
    if getattr(cfg, "response_schema", None) is not None or \
            getattr(cfg, "response_mime_type", None) == "application/json":
        body["response_format"] = {"type": "json_object"}
    body.update(_reasoning(name, cfg))
    return body


def _timeout(cfg) -> float:
    ms = getattr(getattr(cfg, "http_options", None), "timeout", None)
    return (ms or 30_000) / 1000


# ─── Errors, worded like Gemini's ─────────────────────────────────────────────

def _wait_seconds(text: str, headers) -> float:
    """Groq says when to retry: "try again in 7m12.5s", or a retry-after header."""
    m = re.search(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", text)
    if m and any(m.groups()):
        h, mi, s = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + s
    try:
        return float(headers.get("retry-after") or 0)
    except (TypeError, ValueError):
        return 0.0


def _error(resp: httpx.Response) -> GroqError:
    try:
        err = resp.json().get("error") or {}
        message = err.get("message") or resp.text
    except Exception:
        message = resp.text
    message = " ".join(str(message).split())[:400]
    code = resp.status_code
    if code in (429, 413):  # 413: the request is bigger than the per-minute token limit
        wait = _wait_seconds(message, resp.headers)
        return GroqError(f"429 RESOURCE_EXHAUSTED (Groq {code}). {message}"
                         + (f" {{'retryDelay': '{wait:.0f}s'}}" if wait else ""))
    if code >= 500:
        return GroqError(f"503 UNAVAILABLE (Groq {code}). {message}")
    return GroqError(f"{code} INVALID_ARGUMENT (Groq). {message}")


def _post(name: str, body: dict, timeout: float, stream: bool):
    """POST, retrying once without the reasoning settings if the model rejects them."""
    try:
        req = _client().build_request("POST", "/chat/completions", json=body,
                                      headers=_headers(), timeout=timeout)
        resp = _client().send(req, stream=stream)
    except httpx.TimeoutException as exc:
        raise GroqError(f"504 DEADLINE_EXCEEDED (Groq): the read operation timed out ({exc})") from exc
    except httpx.HTTPError as exc:
        raise GroqError(f"503 UNAVAILABLE (Groq): {exc}") from exc
    if resp.status_code == 200:
        return resp
    if stream:
        resp.read()
    exc = _error(resp)
    resp.close()
    if resp.status_code == 400 and "reasoning" in str(exc).lower() and \
            any(k in body for k in ("reasoning_effort", "reasoning_format", "include_reasoning")):
        _no_reasoning.add(name)
        print(f"[groq] {name} rejected the reasoning settings — sending without them")
        for k in ("reasoning_effort", "reasoning_format", "include_reasoning"):
            body.pop(k, None)
        return _post(name, body, timeout, stream)
    raise exc


def _finish(reason: str | None):
    name = {"stop": "STOP", "length": "MAX_TOKENS", "content_filter": "SAFETY"}.get(
        reason or "", (reason or "").upper() or None)
    return [SimpleNamespace(finish_reason=name)] if name else []


# ─── What gemini.generate() / generate_stream() call ──────────────────────────

def generate(model: str, contents: list, cfg):
    """One reply, shaped like a Gemini response (.text, .candidates[0].finish_reason)."""
    name = model[len(PREFIX):] if is_groq(model) else model
    resp = _post(name, _body(name, contents, cfg, stream=False), _timeout(cfg), stream=False)
    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    if getattr(cfg, "response_mime_type", None) == "application/json":
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return SimpleNamespace(text=text, parsed=None, candidates=_finish(choice.get("finish_reason")),
                           usage_metadata=data.get("usage"))


def generate_stream(model: str, contents: list, cfg):
    """Streamed reply: chunks shaped like Gemini's (.text, last one with a finish reason)."""
    name = model[len(PREFIX):] if is_groq(model) else model
    resp = _post(name, _body(name, contents, cfg, stream=True), _timeout(cfg), stream=True)
    try:
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                choice = (json.loads(payload).get("choices") or [{}])[0]
            except ValueError:
                continue
            text = (choice.get("delta") or {}).get("content") or None
            yield SimpleNamespace(text=text, candidates=_finish(choice.get("finish_reason")))
    except httpx.TimeoutException as exc:
        raise GroqError(f"504 DEADLINE_EXCEEDED (Groq): the read operation timed out ({exc})") from exc
    except httpx.HTTPError as exc:
        raise GroqError(f"503 UNAVAILABLE (Groq): {exc}") from exc
    finally:
        resp.close()


def list_models() -> list[str]:
    """Groq's chat models for this key, as "groq:<name>"."""
    resp = _client().get("/models", headers=_headers(), timeout=15)
    if resp.status_code != 200:
        raise _error(resp)
    skip = re.compile(r"whisper|tts|guard|orpheus|playai", re.I)  # not chat models
    return sorted(PREFIX + m["id"] for m in resp.json().get("data", [])
                  if m.get("id") and not skip.search(m["id"]))
