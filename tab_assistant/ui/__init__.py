"""Response window: native Mac (AppKit) first, then pywebview, else a Chrome window."""

from __future__ import annotations

from . import mac, pywebview_win

NATIVE_UI = mac.AVAILABLE
PYWEBVIEW = pywebview_win.AVAILABLE


def available() -> bool:
    return NATIVE_UI or PYWEBVIEW


def show() -> bool:
    """Bring the native window to the front. False when there is none,
    so the extension opens the Chrome popup instead."""
    if NATIVE_UI and mac.controller is not None:
        return mac.show()
    if PYWEBVIEW and pywebview_win.window is not None:
        return pywebview_win.show()
    return False
