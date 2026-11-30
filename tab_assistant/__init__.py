"""Tab Q&A Assistant — Python/Gemini backend.

Module map (dependencies point downwards only):

    main.py          entry point: starts the workers, Flask and the window
    web.py           Flask app and every HTTP route
    ui/              response window: mac.py (AppKit), pywebview_win.py (Windows)
    detector.py      observations → transcript + new questions (worker thread)
    answerer.py      questions → streamed answers (worker thread)
    mic.py           records your microphone answers (worker thread)
    stt.py           Whisper speech-to-text on this computer
    audio.py         WAV helpers, loudness, saving clips
    dedup.py         question / transcript similarity checks
    session.py       session log, transcript and Q&A history
    profile_docs.py  CV / job description: storage and text extraction
    gemini.py        shared Gemini client, error classification
    prompts.py       every prompt string
    state.py         shared runtime state (queues, locks, session data)
    events.py        Server-Sent Events broadcast
    net.py           host / port selection
    config.py        settings file, paths, constants
"""
