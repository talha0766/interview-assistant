"""Shared runtime state: the queues between workers and the current session.

Values that get reassigned (last_page_text, is_generating, …) must be used as
`state.name`, never imported with `from state import name`, or the importer
keeps a stale copy.
"""

from __future__ import annotations

import queue
import threading

from . import config, events

obs_cv = threading.Condition()     # guards `pending`
pending: list[dict] = []           # observations waiting for the detector

answer_q: queue.Queue[dict] = queue.Queue()

state_lock = threading.Lock()      # guards the session fields below
session: dict = {}
transcript: list[dict] = []        # {"t", "text", "audio"}
answered: list[str] = []           # questions already sent for answering
last_page_text = ""

is_generating = False
is_detecting = False

# Manual tools in the response window: what the extension is allowed to send.
controls = {"listen": True, "watch": True}

# When the tab's speaker last started talking / a clip last arrived, from the
# extension's "speaking" signal. Lets the detector tell whether more of a
# sentence is on its way (see detector.py, "Joining speech").
speech = {"started": 0.0, "ended": 0.0, "signals": False}

current_question = ""              # the question you're answering (the latest one shown)
my_speech_at = 0.0                 # when you last started speaking (microphone), for detector.py
my_answers: dict[str, list[str]] = {}  # question → your clips, before its Q&A entry exists


def capturing() -> bool:
    return bool(session) and not session.get("ended_at")


def broadcast_controls() -> None:
    events.broadcast({"type": "controls", **controls, "capturing": capturing(),
                      "mic": bool(config.values.get("record_mic", True))})