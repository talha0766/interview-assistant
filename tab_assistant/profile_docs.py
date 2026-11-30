"""CV and job description.

Uploaded (or pasted) in the response window's settings, kept between runs in
~/.tab_assistant_profile.json, and given to every answer as background.
"""

from __future__ import annotations

import html as _html
import io
import json
import re
import threading
import zipfile
from pathlib import Path

from google.genai import types

from . import config, gemini
from .prompts import PROFILE_RULES

PROFILE_FILE = Path.home() / ".tab_assistant_profile.json"
DOCS = {"cv": "CV", "jd": "Job description"}
MAX_CHARS = {"cv": 20000, "jd": 12000}

_docs: dict = {}            # "cv"/"jd" → {"name", "text"}
_lock = threading.Lock()


# ─── Storage ──────────────────────────────────────────────────────────────────

def load() -> None:
    if PROFILE_FILE.exists():
        try:
            data = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
            with _lock:
                _docs.update({k: v for k, v in data.items()
                              if k in DOCS and isinstance(v, dict) and v.get("text")})
        except Exception as exc:
            print(f"[profile] couldn't read {PROFILE_FILE}: {exc}")


def save() -> None:
    with _lock:
        data = dict(_docs)
    PROFILE_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def summary() -> dict:
    with _lock:
        return {k: ({"name": v["name"], "chars": len(v["text"])} if (v := _docs.get(k)) else None)
                for k in DOCS}


def has_cv() -> bool:
    with _lock:
        return bool(_docs.get("cv"))


def all_text() -> str:
    """Every loaded document's text, joined (for Whisper's vocabulary hint)."""
    with _lock:
        return " ".join(v["text"] for v in _docs.values())


def prompt() -> str:
    """Extra system-prompt text for the CV / job description, or "" if neither is set."""
    with _lock:
        docs = [(DOCS[k], _docs[k]["text"]) for k in DOCS if k in _docs]
    if not docs:
        return ""
    blocks = "".join(f"\n\n{title}:\n<<<\n{text}\n>>>" for title, text in docs)
    return PROFILE_RULES + blocks


def store(doc: str, name: str, blob: bytes) -> dict:
    """Read the text out of an uploaded file (or pasted text) and keep it.

    Returns the new profile summary plus "truncated"; raises ValueError with a
    message for the user when the file can't be used.
    """
    if not blob:
        raise ValueError("The file is empty.")
    pasted = name == "Pasted text"
    text = extract_text("pasted.txt" if pasted else name, blob)
    if pasted:
        # Typed or pasted: anything goes, even a short job title.
        if not text:
            raise ValueError("Type or paste some text first.")
    elif len(text) < 20:
        # A file with (almost) no text usually means a scan or an image.
        raise ValueError("Found almost no text in this file — try pasting the text instead.")
    truncated = len(text) > MAX_CHARS[doc]
    text = text[:MAX_CHARS[doc]]
    with _lock:
        _docs[doc] = {"name": name, "text": text}
    save()
    print(f"  📄 {DOCS[doc]} loaded: {name} ({len(text)} chars"
          f"{', truncated' if truncated else ''})")
    return {**summary(), "truncated": truncated}


def remove(doc: str) -> dict:
    with _lock:
        _docs.pop(doc, None)
    save()
    print(f"  📄 {DOCS[doc]} removed")
    return summary()


# ─── Text extraction ──────────────────────────────────────────────────────────

def _docx_text(blob: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        try:
            info = zf.getinfo("word/document.xml")
        except KeyError:
            raise ValueError("That doesn't look like a Word (.docx) file.")
        if info.file_size > 30 * 1024 * 1024:
            raise ValueError("That Word file is too large to read.")
        xml = zf.read(info).decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:(tab|br|cr)\b[^>]*/>", lambda m: "\t" if m.group(1) == "tab" else "\n", xml)
    return _html.unescape(re.sub(r"<[^>]+>", "", xml))


def _pdf_text(blob: bytes) -> str:
    text = ""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(blob))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except ImportError:
        print("[profile] pypdf not installed — reading the PDF with Gemini instead")
    except Exception as exc:
        print(f"[profile] pypdf couldn't read the PDF ({exc}) — trying Gemini")
    if len(text.strip()) >= 50:
        return text
    # Scanned / image-only PDF (or no pypdf): have Gemini read it.
    if not config.values["api_key"]:
        raise ValueError("Couldn't read text from this PDF. Set the Gemini API key "
                         "(it can read scanned PDFs), or paste the text instead.")
    resp = gemini.client().models.generate_content(
        model=config.values["detect_model"],
        contents=[types.Part.from_bytes(data=blob, mime_type="application/pdf"),
                  "Transcribe all the text in this document as plain text, in reading "
                  "order, keeping its headings. Output only the document's text."],
    )
    return resp.text or ""


def extract_text(name: str, blob: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf" or blob[:5] == b"%PDF-":
        text = _pdf_text(blob)
    elif ext == ".docx" or (blob[:2] == b"PK" and ext not in (".txt", ".md")):
        text = _docx_text(blob)
    elif ext in (".doc", ".pages", ".odt", ".rtf"):
        raise ValueError(f"{ext} files aren't supported — save it as PDF or .docx, or paste the text.")
    else:
        if b"\x00" in blob[:4096]:
            raise ValueError("Unsupported file type — use PDF, .docx or .txt, or paste the text.")
        try:
            text = blob.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = blob.decode("latin-1")
    # Tidy whitespace: no runs of blank lines or trailing spaces.
    text = re.sub(r"[ \t]+\n", "\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()
