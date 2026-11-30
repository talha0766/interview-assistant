"""Entry point: load settings, start the workers and Flask, then run the window."""

from __future__ import annotations

import atexit
import sys
import threading
import time

from . import answerer, config, detector, gemini, groq_api, mic, net, profile_docs, review, stt, ui
from .web import app


def _utf8_console() -> None:
    # Windows terminals default to a legacy code page that can't print ✓ ➜ ▶ etc.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _print_banner() -> None:
    cfg, port, first = config.values, net.port, net.PORTS[0]
    print("=" * 58)
    print("  Tab Q&A Assistant")
    print("=" * 58)
    print(f"  Server  : {net.base_url()}"
          + ("" if port == first else
             f"   (port {first} was busy)" if port == first + 1 else
             f"   (ports {first}–{port - 1} were busy)"))
    print("  Logs    :", config.SESSIONS_DIR)
    print("  API key :", "✓ loaded" if cfg["api_key"] else "⚠  not set",
          "| Groq: " + ("✓ loaded" if groq_api.api_key() else "not set"))
    print("  Models  :", cfg["detect_model"], "(detect) /", cfg["respond_model"], "(answer)")
    order = gemini.backups("detect") or gemini.backups("respond")
    print("  Backup  :", (" → ".join(order) if order else "none")
          + (" (in this order, while the main model is busy or slow)" if order else ""))
    if cfg.get("stt", "whisper") != "whisper":
        stt_label = "Gemini (set in settings)"
    elif stt.backend:
        stt_label = f"Whisper on this computer ({stt.backend}-whisper)"
    else:
        stt_label = ("Gemini — for Whisper: pip install "
                     + ("mlx-whisper" if sys.platform == "darwin" else "faster-whisper"))
    print("  Speech  :", stt_label)
    print("  You     :", ("recording your answers while monitoring (microphone)"
                          if cfg.get("record_mic", True) and mic.available()
                          else "not recorded (turn on with 🎤 Mic in the window)" if not cfg.get("record_mic", True)
                          else "not recorded — pip install sounddevice"))
    docs = [f"{profile_docs.DOCS[k]} ({v['name']})" for k, v in profile_docs.summary().items() if v]
    print("  Context :", ", ".join(docs) if docs else "no CV / job description")
    print("=" * 58)


def _on_quit() -> None:
    try:
        from . import session, state
        if review.busy():  # stop was pressed: answers being written down / the review written
            print("\n  📋 still writing down your answers and the session review — waiting for it "
                  "(Ctrl+C again to quit now; what's done is saved)")
            try:
                while review.busy():
                    time.sleep(0.2)
            except KeyboardInterrupt:
                if state.session:
                    print(f"  📋 stopped part-way — finish later with:  "
                          f"python3 -m tab_assistant.review {state.session['id']}")
            return
        if not state.session or state.session.get("ended_at"):
            return
        session.mark_ended()
        waiting = sum(1 for m in state.session.get("my_speech") or [] if not m.get("text"))
        print(f"\n■ Saved the session: {session.log_path()}")
        if waiting:
            print(f"  Your {waiting} answer clip(s) weren't written down or reviewed — press stop "
                  f"before quitting next time, or run:  python3 -m tab_assistant.review "
                  f"{state.session['id']}")
    except Exception as exc:
        print(f"  couldn't save the session on quit: {exc}")


def run() -> None:
    _utf8_console()
    config.load()
    profile_docs.load()
    stt.backend = stt.find_backend()  # before the warm-up thread starts
    net.port = net.pick_port()

    # Quitting (Ctrl+C, closing the window) without pressing stop still notes the
    # end time and saves the session log and transcript.
    atexit.register(_on_quit)

    for target in (detector.worker, stt.warm_up, answerer.worker, mic.worker):
        threading.Thread(target=target, daemon=True).start()

    _print_banner()

    # Flask runs in a background thread so NSApplication can own the main thread.
    threading.Thread(
        target=lambda: app.run(host=net.HOST, port=net.port, debug=False, threaded=True),
        daemon=True,
    ).start()

    page = config.RESPONSE_HTML.read_text(encoding="utf-8")
    if ui.available() and "messageHandlers?.fit" not in page:
        print("  ⚠  templates/response.html is an older version — the window won't auto-grow."
              " Replace it with the latest one.")

    if ui.NATIVE_UI:
        ui.mac.run()                              # Mac: AppKit window
    elif ui.PYWEBVIEW:
        print("  Response window: native (transparent, floating, grows with the answer)")
        ui.pywebview_win.run()                    # Windows / other: pywebview window
    else:
        # No native window available: the extension opens the response page in
        # a Chrome window instead.
        if sys.platform == "darwin":
            print("  pyobjc not found — answers will show in a Chrome window"
                  " (pip install pyobjc-framework-WebKit for the native one)")
        elif sys.platform.startswith("win"):
            print("  pywebview not found — answers will show in a Chrome window"
                  " (pip install pywebview for the native one)")
        else:
            print(f"  Answers show in a Chrome window ({net.base_url()}/response)")
        # A sleep loop rather than Event().wait(): on Windows that can't be
        # interrupted, so Ctrl+C wouldn't stop the server.
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass