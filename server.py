#!/usr/bin/env python3
"""
Tab Q&A Assistant — Python/Gemini backend server.

The Chrome extension sends three kinds of observations from one tab:
  • speech clips (16 kHz WAV, cut at the speaker's pauses) + a screenshot of
    that moment
  • screenshots whenever the picture on screen changes
  • problem statements read from the page text (LeetCode, HackerRank, ...)

A detector (one multimodal Gemini call, batching whatever arrived) turns them
into a running transcript and a list of NEW questions: spoken ones, ones
written on screen, and spoken ones about what's on screen. Each new question
is answered (streamed) into the response window, and the transcript plus
every question/answer is saved to sessions/<timestamp>.json.

The code lives in the tab_assistant/ package; see tab_assistant/__init__.py
for which module does what.

Usage:
    pip install -r requirements.txt
    python server.py

Then load the Chrome extension from ./extension/ in Chrome (developer mode).
"""

from tab_assistant.main import run

if __name__ == "__main__":
    run()
