"""Flask app: every HTTP route the extension and the response window use."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

from . import (answerer, audio, config, dedup, detector, events, gemini, groq_api, mic,
               profile_docs, review, session, state, stt, ui)

app = Flask(__name__, template_folder=str(config.TEMPLATES_DIR))
CORS(app)  # allow requests from chrome-extension:// origins
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD


# ─── Status and live updates ──────────────────────────────────────────────────

@app.route("/")
def index():
    return jsonify({"service": "Tab Q&A Assistant", "status": "running"})


@app.route("/status")
def status():
    with state.obs_cv:
        pending = len(state.pending)
    return jsonify({
        "service":    "tab-assistant",  # the extension looks for this when finding the port
        "running":    True,
        "generating": state.is_generating,
        "detecting":  state.is_detecting or pending > 0,
        "queue":      state.answer_q.qsize(),
        "clients":    len(events.clients),
        "has_key":    bool(config.values["api_key"]),
        "session":    state.session.get("id"),
        "native_ui":  ui.available(),
    })


@app.route("/stream")
def stream():
    """Server-Sent Events endpoint consumed by the response window."""
    client_q = events.subscribe()

    def generate():
        yield f"data: {json.dumps({'type': 'connected'})}\n\n"
        try:
            while True:
                try:
                    payload = client_q.get(timeout=20)
                    yield f"data: {payload}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        except GeneratorExit:
            pass
        finally:
            events.unsubscribe(client_q)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── Settings ─────────────────────────────────────────────────────────────────

@app.route("/config", methods=["GET"])
def get_config():
    cfg = config.values
    return jsonify({
        "has_key":         bool(cfg["api_key"] or groq_api.api_key()),
        "has_gemini_key":  bool(cfg["api_key"]),
        "has_groq_key":    bool(groq_api.api_key()),
        "detect_model":    cfg["detect_model"],
        "respond_model":   cfg["respond_model"],
        "backup_model":    cfg.get("backup_model", ""),
        "frame_interval":  cfg["frame_interval"],
        "detect_interval": cfg["detect_interval"],
        "respond_thinking": cfg.get("respond_thinking", "medium"),
        "window_alpha":    cfg.get("window_alpha", 0.55),
        "stt":             cfg.get("stt", "whisper"),
        "stt_available":   stt.backend is not None,
        "record_mic":      bool(cfg.get("record_mic", True)),
        "save_audio":      bool(cfg.get("save_audio", True)),
        "mic_available":   mic.available(),
        "native_ui":       ui.available(),
    })


@app.route("/config", methods=["POST"])
def set_config():
    cfg = config.values
    data = request.get_json(force=True) or {}
    for key in ("api_key", "groq_api_key", "detect_model", "respond_model", "frame_interval", "detect_interval",
                "respond_thinking", "stt"):
        if key in data and data[key] not in (None, ""):
            cfg[key] = data[key]
    if "backup_model" in data:  # "" turns the backup off
        cfg["backup_model"] = (data["backup_model"] or "").strip()
    if "window_alpha" in data:
        try:
            cfg["window_alpha"] = min(1.0, max(0.0, float(data["window_alpha"])))
        except (TypeError, ValueError):
            pass
    if "save_audio" in data:
        cfg["save_audio"] = bool(data["save_audio"])
    if "record_mic" in data:
        cfg["record_mic"] = bool(data["record_mic"])
    config.save()
    if "record_mic" in data and state.capturing():  # switched during a session: apply now
        mic.start() if cfg["record_mic"] else mic.stop()
    if data.get("stt") == "whisper":
        threading.Thread(target=stt.warm_up, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/models")
def list_models():
    """Models these API keys can use: Gemini's, and Groq's as "groq:<name>"."""
    names, errors = [], []
    if config.values["api_key"]:
        try:
            names += sorted(
                m.name.replace("models/", "")
                for m in gemini.client().models.list()
                if "generateContent" in (getattr(m, "supported_actions", None) or [])
                or "gemini" in (m.name or "").lower()
            )
        except Exception as exc:
            errors.append(f"Gemini: {exc}")
    if groq_api.api_key():
        try:
            names += groq_api.list_models()
        except Exception as exc:
            errors.append(f"Groq: {exc}")
    if not names and not errors:
        return jsonify({"error": "No API key configured"}), 400
    if not names:
        return jsonify({"error": "; ".join(errors)}), 500
    return jsonify({"models": names, "errors": errors})


# ─── CV / job description ─────────────────────────────────────────────────────

@app.route("/profile", methods=["GET"])
def get_profile():
    """Which of the CV / job description are loaded (names and sizes, not the text)."""
    return jsonify(profile_docs.summary())


@app.route("/profile/<doc>", methods=["POST"])
def set_profile_doc(doc):
    """Upload a file (multipart "file") or send pasted text (JSON {"text"}) for the CV or JD."""
    if doc not in profile_docs.DOCS:
        return jsonify({"error": "unknown document"}), 404
    upload = request.files.get("file")
    if upload:
        name, blob = Path(upload.filename or "upload").name, upload.read()
    else:
        data = request.get_json(force=True, silent=True) or {}
        name, blob = "Pasted text", str(data.get("text") or "").encode("utf-8")
    try:
        return jsonify(profile_docs.store(doc, name, blob))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        print(f"[profile] {exc}")
        return jsonify({"error": f"Couldn't read it: {exc}"}), 500


@app.route("/profile/<doc>", methods=["DELETE"])
def clear_profile_doc(doc):
    if doc not in profile_docs.DOCS:
        return jsonify({"error": "unknown document"}), 404
    return jsonify(profile_docs.remove(doc))


# ─── Monitoring a tab ─────────────────────────────────────────────────────────

@app.route("/session/start", methods=["POST"])
def session_start():
    data = request.get_json(force=True) or {}
    session.new({"url": data.get("url"), "title": data.get("title"),
                 "options": data.get("options")})
    print(f"\n▶ Monitoring: {data.get('title') or data.get('url')}")
    opts = data.get("options") or {}
    state.controls["listen"] = opts.get("speech", True) is not False
    state.controls["watch"] = opts.get("visual", True) is not False
    state.broadcast_controls()
    state.my_answers.clear()
    mic.start()
    return jsonify({"ok": True, "session": state.session["id"]})


@app.route("/session/stop", methods=["POST"])
def session_stop():
    mic.stop()
    detector.drop_waiting()
    session.mark_ended()
    session.write()
    if state.session:
        review.after_session_later(state.session["id"])  # write down your answers, then review
    if state.session:
        print(f"■ Stopped. Log: {session.log_path()}")
    state.broadcast_controls()
    return jsonify({"ok": True})


@app.route("/observe", methods=["POST"])
def observe():
    """Speech clip and/or screenshot from the extension's offscreen document."""
    clip = request.files.get("audio")
    frame = request.files.get("frame")
    obs = {"kind": request.form.get("kind", "screen"), "t": time.time()}

    if clip:
        state.speech["ended"] = time.time()  # this stretch of speech is over (see /speaking)
        blob = clip.read()
        if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
            return jsonify({"error": "audio must be WAV"}), 400
        speech_s, peak = audio.clip_loudness(blob)
        quiet = speech_s < audio.MIN_SPEECH_S
        entry = audio.save_clip("interviewer", blob, "too quiet — not sent" if quiet else "sent",
                                speech_s, peak)
        if quiet:
            print(f"  [audio] skipped a near-silent clip ({speech_s:.1f} s audible, "
                  f"peak {peak:.0f} dB)")
        else:
            obs["audio"] = blob
            obs["level"] = peak
            obs["clip"] = entry
    if frame:
        blob = frame.read()
        if blob[:2] != b"\xff\xd8":
            return jsonify({"error": "frame must be JPEG"}), 400
        obs["frame"] = blob
    if "audio" not in obs and "frame" not in obs:
        if clip:
            return jsonify({"skipped": "too quiet"})
        return jsonify({"error": "nothing to analyse"}), 400

    if obs["kind"] == "snapshot" and "frame" in obs:
        answerer.queue_snapshot(obs["frame"])
        return jsonify({"queued": True})

    with state.obs_cv:
        state.pending.append(obs)
        state.obs_cv.notify()
    return jsonify({"queued": True})


@app.route("/speaking", methods=["POST"])
def speaking():
    """The extension heard speech start ("start"), or a sound too short to keep ("dropped")."""
    now = time.time()
    with state.obs_cv:
        state.speech["signals"] = True
        if request.form.get("state", "start") == "start":
            state.speech["started"] = now
        else:
            state.speech["ended"] = now
        state.obs_cv.notify()  # the detector may be holding half a sentence
    return ("", 204)


@app.route("/page-text", methods=["POST"])
def page_text():
    """Problem statement read from the page by content.js."""
    data = request.get_json(force=True) or {}
    text = (data.get("text") or "").strip()
    if len(text) < 20:
        return jsonify({"error": "too short"}), 400
    with state.state_lock:
        if dedup.norm(text) == dedup.norm(state.last_page_text):
            return jsonify({"status": "unchanged"})
        state.last_page_text = text
    with state.obs_cv:
        state.pending.append({"kind": "page", "t": time.time(), "page": text})
        state.obs_cv.notify()
    return jsonify({"queued": True})


# ─── Response-window tools ────────────────────────────────────────────────────

@app.route("/controls", methods=["GET", "POST"])
def controls():
    """Listen / screen-watch / mic switches from the response window's toolbar.

    The mic switch is a saved setting ("record_mic"): it can be changed any time,
    and while a tab is monitored it starts or stops the recording right away."""
    if request.method == "POST":
        data = request.get_json(force=True) or {}
        for key in ("listen", "watch"):
            if isinstance(data.get(key), bool):
                state.controls[key] = data[key]
        if isinstance(data.get("mic"), bool) and data["mic"] != bool(config.values.get("record_mic", True)):
            config.values["record_mic"] = data["mic"]
            config.save()
            if state.capturing():
                mic.start() if data["mic"] else mic.stop()
        state.broadcast_controls()
        print(f"  tools: listen={'on' if state.controls['listen'] else 'off'}, "
              f"screen={'on' if state.controls['watch'] else 'off'}, "
              f"mic={'on' if config.values.get('record_mic', True) else 'off'}")
    return jsonify({**state.controls, "capturing": state.capturing(),
                    "mic": bool(config.values.get("record_mic", True)),
                    "mic_available": mic.available()})


@app.route("/snapshot", methods=["POST"])
def snapshot():
    """Ask the extension for a screenshot of the tab right now."""
    if not state.capturing():
        return jsonify({"error": "Not monitoring a tab — start it from the extension first."}), 409
    events.broadcast({"type": "control", "action": "screenshot"})
    print("  📸 screenshot requested")
    return jsonify({"requested": True})


@app.route("/question", methods=["POST"])
@app.route("/test", methods=["POST"])
def submit_question():
    """Answer a typed question directly (the response window's ask box)."""
    data = request.get_json(force=True) or {}
    question = (data.get("question") or "What is a binary search tree?").strip()
    if len(question) < 3:
        return jsonify({"error": "too short"}), 400
    queued = answerer.queue_direct(question)
    return jsonify({"status": "queued" if queued else "duplicate"})


@app.route("/response")
def response_window():
    """Serve the Q&A response display page."""
    return render_template("response.html")


@app.route("/window/show", methods=["POST"])
def window_show():
    """Bring the native response window to the front (un-minimise / un-hide).

    Returns ok=False when there is no native window, so the extension opens
    the Chrome popup instead.
    """
    return jsonify({"ok": ui.show()})