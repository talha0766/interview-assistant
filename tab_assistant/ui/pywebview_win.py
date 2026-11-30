"""pywebview response window (Windows and other non-Mac).

A frameless, transparent, always-on-top window that grows with the answer —
the same behaviour as the Mac window, built on pywebview instead of AppKit.
On Windows 10 2004+ it is also excluded from screen capture.
AVAILABLE is False when pywebview isn't installed.
"""

from __future__ import annotations

import ctypes
import sys

from .. import config, net

try:
    import webview as _webview
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

window = None  # the pywebview window, once it exists


def show() -> bool:
    if not AVAILABLE or window is None:
        return False
    try:
        window.restore()
        window.show()
        window.on_top = True
    except Exception:
        pass
    return True


class _PyApi:
    """The page calls window.pywebview.api.fit(height) as its answer grows."""

    def __init__(self) -> None:
        self.height = config.MIN_H

    def fit(self, wanted) -> None:
        if window is None:
            return
        try:
            wanted = int(float(wanted))
        except (TypeError, ValueError):
            return
        # Grow only, never past MAX_H; the top-left stays put so it grows down.
        height = max(config.MIN_H, min(config.MAX_H, wanted))
        if height <= self.height:
            return
        self.height = height
        try:
            window.resize(config.WIN_W, height)
        except Exception:
            pass


# ─── Windows screen-capture hiding ────────────────────────────────────────────

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

_user32 = None

if sys.platform == "win32":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)

    _user32.SetWindowDisplayAffinity.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    _user32.SetWindowDisplayAffinity.restype = ctypes.c_bool

    _user32.GetWindowDisplayAffinity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    _user32.GetWindowDisplayAffinity.restype = ctypes.c_bool


def _hide_from_capture() -> bool:
    """Exclude the pywebview response window from supported screen captures."""

    if sys.platform != "win32" or _user32 is None:
        return False

    try:
        native = window.native

        # pywebview's Windows backend uses a native WinForms window.
        handle = getattr(native, "Handle", None)

        if handle is None:
            print("[capture] Could not obtain the Windows HWND")
            return False

        hwnd = int(handle.ToInt64()) if hasattr(handle, "ToInt64") else int(handle)

        if not hwnd:
            print("[capture] Invalid Windows HWND")
            return False

        # WDA_EXCLUDEFROMCAPTURE requires Windows 10 version 2004+.
        if sys.getwindowsversion().build < 19041:
            print("[capture] WDA_EXCLUDEFROMCAPTURE requires Windows 10 2004+")
            return False

        ctypes.set_last_error(0)

        success = _user32.SetWindowDisplayAffinity(
            ctypes.c_void_p(hwnd),
            WDA_EXCLUDEFROMCAPTURE,
        )

        if not success:
            error = ctypes.get_last_error()
            print(f"[capture] SetWindowDisplayAffinity failed: "
                  f"{ctypes.WinError(error)}")
            return False

        # Verify the applied setting.
        affinity = ctypes.c_uint32()

        if _user32.GetWindowDisplayAffinity(
            ctypes.c_void_p(hwnd),
            ctypes.byref(affinity),
        ):
            if affinity.value == WDA_EXCLUDEFROMCAPTURE:
                print("[capture] ✓ Response window hidden from supported captures")
                return True

        print("[capture] Warning: Could not verify capture affinity")
        return False

    except Exception as exc:
        print(f"[capture] Windows capture hiding failed: {exc}")
        return False


def run() -> None:
    """Create the window and run pywebview's loop on the main thread (blocks)."""
    global window

    url = f"{net.base_url()}/response?ui=native"

    window = _webview.create_window(
        "Tab Q&A Assistant",
        url,
        width=config.WIN_W,
        height=config.MIN_H,
        x=60,
        y=60,
        frameless=True,
        easy_drag=False,
        on_top=True,
        transparent=True,
        js_api=_PyApi(),
    )

    def on_window_ready():
        # The native HWND is available after pywebview initializes.
        _hide_from_capture()

    _webview.start(func=on_window_ready)
