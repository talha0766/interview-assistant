"""Native macOS response window (hidden from screen sharing).

NSWindow (NSWindowSharingNone) containing a WKWebView that loads the response
page HTML directly from disk — no dependency on Flask being ready at startup.
AVAILABLE is False when PyObjC isn't installed.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from .. import config, net, profile_docs

try:
    import objc
    from AppKit import (
        NSApplication,
        NSApplicationActivationPolicyAccessory,
        NSBackingStoreBuffered,
        NSColor,
        NSFloatingWindowLevel,
        NSMakeRect,
        NSMenu,
        NSMenuItem,
        NSOpenPanel,
        NSScreen,
        NSView,
        NSWindow,
        NSWindowCollectionBehaviorCanJoinAllSpaces,
        NSWindowCollectionBehaviorFullScreenAuxiliary,
        NSWindowSharingNone,
        NSWindowStyleMaskClosable,
        NSWindowStyleMaskFullSizeContentView,
        NSWindowStyleMaskMiniaturizable,
        NSWindowStyleMaskResizable,
        NSWindowStyleMaskTitled,
    )
    from Foundation import NSObject, NSURL
    from WebKit import WKWebView, WKWebViewConfiguration
    from PyObjCTools import AppHelper
    AVAILABLE = True
except ImportError:
    AVAILABLE = False

controller = None  # the window's controller, once it exists

# Size of the header strip in response.html (html.native header), and the
# room its buttons take on the right. The drag bar covers the rest of it.
HEADER_H = 40
TRAFFIC_LIGHTS_W = 76
HEADER_BUTTONS_W = 96


def show() -> bool:
    """Bring the window to the front; safe to call from any thread."""
    if not AVAILABLE or controller is None:
        return False
    # AppKit may only be touched from the main thread; Flask runs on another.
    AppHelper.callAfter(controller.showWindow)
    return True


if AVAILABLE:

    class ResizeHandler(NSObject, protocols=[objc.protocolNamed("WKScriptMessageHandler")]):
        """Receives the page's wanted height (window.webkit.messageHandlers.fit)."""

        def initWithController_(self, controller):
            self = objc.super(ResizeHandler, self).init()
            if self is not None:
                self.controller = controller
            return self

        def userContentController_didReceiveScriptMessage_(self, _ucc, message):
            try:
                self.controller.fitHeight_(float(message.body()))
            except Exception:
                import traceback
                traceback.print_exc()

    class FilePicker(NSObject, protocols=[objc.protocolNamed("WKScriptMessageHandler")]):
        """"Upload" for the CV / job description in the Mac window.

        The page posts "cv" or "jd" to window.webkit.messageHandlers.pickFile.
        This shows the Open dialog, reads the chosen file in Python and stores
        it, then tells the page the result (window.nativeDocResult). The page's
        own <input type="file"> isn't used here: WKWebView only opens a file
        dialog through a UI-delegate completion block, which PyObjC can't call.
        """

        def initWithController_(self, controller):
            self = objc.super(FilePicker, self).init()
            if self is not None:
                self.controller = controller
            return self

        def userContentController_didReceiveScriptMessage_(self, _ucc, message):
            try:
                doc = str(message.body())  # "cv" or "jd"
                if doc not in profile_docs.DOCS:
                    return
                panel = NSOpenPanel.openPanel()
                panel.setCanChooseFiles_(True)
                panel.setCanChooseDirectories_(False)
                panel.setAllowsMultipleSelection_(False)
                panel.setMessage_(f"Choose your {profile_docs.DOCS[doc]} — PDF, Word (.docx) or text")
                NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
                if panel.runModal() != 1:  # NSModalResponseOK; cancelled
                    return
                path = Path(str(panel.URLs()[0].path()))
            except Exception:
                import traceback
                traceback.print_exc()
                return
            self.controller.sendDocResult(doc, {"reading": True})
            # Reading can take a while (a scanned PDF goes to Gemini): do it
            # off the main thread so the window stays responsive.
            threading.Thread(target=self._read, args=(doc, path), daemon=True).start()

        @objc.python_method  # plain Python helper, not an Objective-C method
        def _read(self, doc, path):
            try:
                if path.stat().st_size > config.MAX_UPLOAD:
                    raise ValueError("File too large (max 15 MB).")
                result = profile_docs.store(doc, path.name, path.read_bytes())
            except ValueError as exc:
                result = {"error": str(exc)}
            except Exception as exc:
                print(f"[profile] {exc}")
                result = {"error": f"Couldn't read it: {exc}"}
            AppHelper.callAfter(self.controller.sendDocResult, doc, result)

    def _install_edit_menu(ns_app):
        """A main menu with Edit commands so Cmd+C / Cmd+V / Cmd+A work in the page.

        It's an accessory app, so the menu bar never shows; the menu is only
        there for its keyboard shortcuts.
        """
        main = NSMenu.alloc().init()
        main.addItem_(NSMenuItem.alloc().init())  # app menu (required first item)
        edit_item = NSMenuItem.alloc().init()
        main.addItem_(edit_item)
        edit = NSMenu.alloc().initWithTitle_("Edit")
        for title, action, key in (("Undo", "undo:", "z"), ("Redo", "redo:", "Z"),
                                   ("Cut", "cut:", "x"), ("Copy", "copy:", "c"),
                                   ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")):
            edit.addItemWithTitle_action_keyEquivalent_(title, action, key)
        edit_item.setSubmenu_(edit)
        ns_app.setMainMenu_(main)

    class DragBar(NSView):
        """Invisible strip over the page's header that moves the window.

        The web view sits under the transparent title bar and swallows every
        click there, so without this the window can't be dragged.
        """

        def mouseDown_(self, event):
            self.window().performWindowDragWithEvent_(event)

        def mouseDownCanMoveWindow(self):
            return True

    class ResponseController(NSObject):

        def applicationDidFinishLaunching_(self, notification):
            ns_app = NSApplication.sharedApplication()

            style = (
                NSWindowStyleMaskTitled
                | NSWindowStyleMaskClosable
                | NSWindowStyleMaskMiniaturizable
                | NSWindowStyleMaskResizable
                | NSWindowStyleMaskFullSizeContentView  # page extends under the title bar
            )
            # Start short, near the top-left of the screen, so it has room to
            # grow downward.
            screen = NSScreen.mainScreen().visibleFrame()
            top = screen.origin.y + screen.size.height - 40
            self.max_h = config.MAX_H
            self.win = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                NSMakeRect(screen.origin.x + 80, top - config.MIN_H, config.WIN_W, config.MIN_H),
                style, NSBackingStoreBuffered, False,
            )
            self.win.setTitle_("Tab Q&A Assistant")
            self.win.setLevel_(NSFloatingWindowLevel)
            # A fullscreen app (Chrome in fullscreen, or a fullscreen video)
            # lives in its own Space. Without these flags the window stays on
            # the desktop Space and disappears behind it. CanJoinAllSpaces
            # makes it follow you to every Space; FullScreenAuxiliary lets it
            # sit on top of a fullscreen window in that Space.
            self.win.setCollectionBehavior_(
                NSWindowCollectionBehaviorCanJoinAllSpaces
                | NSWindowCollectionBehaviorFullScreenAuxiliary
            )
            self.win.setHidesOnDeactivate_(False)
            self.win.setDelegate_(self)  # so the close button hides instead of quitting

            # Transparent window: no window background, and the title bar
            # blends into the (see-through) content. How see-through it is
            # is set by --alpha in response.html.
            self.win.setOpaque_(False)
            self.win.setBackgroundColor_(NSColor.clearColor())
            self.win.setTitlebarAppearsTransparent_(True)
            self.win.setTitleVisibility_(1)  # NSWindowTitleHidden: the page draws its own header
            try:
                self.win.setSharingType_(NSWindowSharingNone)
            except Exception as exc:
                print("setSharingType_ unavailable:", exc)

            cfg = WKWebViewConfiguration.alloc().init()
            # Allow localhost HTTP and cross-origin requests from file/data loads
            cfg.preferences().setValue_forKey_(True, "allowFileAccessFromFileURLs")
            # The page reports how tall it wants to be; see fitHeight_.
            self._resize_handler = ResizeHandler.alloc().initWithController_(self)
            cfg.userContentController().addScriptMessageHandler_name_(self._resize_handler, "fit")
            # "Upload" for the CV / job description; see FilePicker.
            self._file_picker = FilePicker.alloc().initWithController_(self)
            cfg.userContentController().addScriptMessageHandler_name_(self._file_picker, "pickFile")

            wv = WKWebView.alloc().initWithFrame_configuration_(
                NSMakeRect(0, 0, config.WIN_W, config.MIN_H), cfg
            )
            wv.setAutoresizingMask_(18)  # width + height
            wv.setValue_forKey_(False, "drawsBackground")  # don't paint white behind the page
            self.win.contentView().addSubview_(wv)

            # Drag strip on top of the web view: from after the traffic-light
            # buttons to just before the page's header buttons.
            w, h = config.WIN_W, config.MIN_H
            bar = DragBar.alloc().initWithFrame_(NSMakeRect(
                TRAFFIC_LIGHTS_W, h - HEADER_H,
                w - TRAFFIC_LIGHTS_W - HEADER_BUTTONS_W, HEADER_H))
            bar.setAutoresizingMask_(2 | 8)  # stretch with width, stay pinned to the top
            self.win.contentView().addSubview_(bar)
            self._wv = wv

            self.win.makeKeyAndOrderFront_(None)
            ns_app.activateIgnoringOtherApps_(True)

            # Load HTML from disk with base URL = server origin so relative
            # fetch/EventSource paths (/stream, /config, …) resolve correctly.
            html = config.RESPONSE_HTML.read_text(encoding="utf-8")
            # Tell the page it's in the native window, which turns on the
            # see-through styles (a Chrome window can't be transparent).
            alpha = min(1.0, max(0.0, float(config.values.get("window_alpha", 0.55))))
            html = html.replace("<html", f'<html class="native" style="--alpha:{alpha}"', 1)
            base = NSURL.URLWithString_(net.base_url() + "/")
            self._wv.loadHTMLString_baseURL_(html, base)

        def fitHeight_(self, wanted):
            """Grow to fit the page's content (never shrink), keeping the top edge fixed."""
            if not getattr(self, "_fit_seen", False):
                self._fit_seen = True
                print(f"[window] page is reporting its height ({int(wanted)} px) — auto-grow active")
            frame = self.win.frame()
            top = frame.origin.y + frame.size.height
            screen = (self.win.screen() or NSScreen.mainScreen()).visibleFrame()
            limit = min(self.max_h, top - screen.origin.y)  # don't run off the bottom
            h = int(max(config.MIN_H, min(limit, wanted)))
            # Only ever grow: once the window has got bigger it stays that size
            # (a shorter next answer just leaves empty space below it).
            if h <= frame.size.height + 1:
                if wanted > frame.size.height + 1 and not getattr(self, "_cap_noted", False):
                    self._cap_noted = True
                    print(f"[window] answer needs {int(wanted)} px but the window is at its "
                          f"limit ({int(frame.size.height)} px) — it scrolls from here")
                return
            # Plain (non-animated) resize: always applies immediately.
            self.win.setFrame_display_(NSMakeRect(frame.origin.x, top - h, frame.size.width, h), True)

        @objc.python_method  # plain Python helper, not an Objective-C method
        def sendDocResult(self, doc, result):
            """Pass an upload's result to the page (main thread only)."""
            js = f"window.nativeDocResult && window.nativeDocResult({json.dumps(doc)}, {json.dumps(result)})"
            try:
                self._wv.evaluateJavaScript_completionHandler_(js, None)
            except Exception:
                # An exception escaping into AppKit would abort the whole server.
                import traceback
                traceback.print_exc()

        # Resizing by hand: dragging it TALLER than the usual limit raises the limit
        # (the window can grow that far); dragging it smaller just makes it smaller
        # for now — the next answer that needs room grows it again.
        def windowDidEndLiveResize_(self, _notification):
            h = int(self.win.frame().size.height)
            self.max_h = max(config.MAX_H, h)
            self._cap_noted = False
            print(f"[window] resized by hand to {h} px — grows again up to {self.max_h} px "
                  f"when an answer needs room")

        def showWindow(self):
            """Called on the main thread via AppHelper.callAfter."""
            if self.win.isMiniaturized():
                self.win.deminiaturize_(None)
            self.win.makeKeyAndOrderFront_(None)
            NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

        # Close button → hide the window. Closing it used to quit the whole
        # server, so there was nothing left for "Open Response Window" to show.
        def windowShouldClose_(self, sender):
            sender.orderOut_(None)
            return False

        def applicationShouldTerminateAfterLastWindowClosed_(self, _app):
            return False

        # Clicking the Dock icon also brings the window back.
        def applicationShouldHandleReopen_hasVisibleWindows_(self, _app, _visible):
            self.showWindow()
            return True


def run() -> None:
    """Run the AppKit event loop on the main thread (blocks)."""
    global controller
    ns_app = NSApplication.sharedApplication()
    # Accessory app: the window works normally, but there's no Dock icon,
    # no Cmd+Tab entry and no menu bar. Set before run() so the icon never flashes.
    ns_app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    _install_edit_menu(ns_app)
    controller = ResponseController.alloc().init()
    ns_app.setDelegate_(controller)
    # Ctrl+C in the terminal still quits (the window no longer quits on close).
    AppHelper.installMachInterrupt()
    ns_app.run()