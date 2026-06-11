"""macOS menu-bar UI: status icon, bootstrap/error/recording states, prompt editor.

The menubar appears immediately; model loading (mlx-vlm) runs on a worker thread
and reports progress through ``set_status()``. Uses module-level click handlers
(rumps's documented pattern) rather than class methods.
"""

from __future__ import annotations

import sys
import threading

import rumps
from AppKit import (
    NSAlert,
    NSAlertFirstButtonReturn,
    NSAppearance,
    NSApp,
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSBezelBorder,
    NSScrollView,
    NSTextView,
)
from Foundation import NSMakeRect, NSUserDefaults

import config
import paths

# Lifecycle icons. Single emoji works best — macOS menu bar real estate is tiny.
_ICON_BOOTSTRAP = "⚙️"
_ICON_DOWNLOADING = "⬇️"
_ICON_STARTING = "🔄"
_ICON_IDLE = "🎙️"
_ICON_RECORDING = "🔴"
_ICON_TRANSCRIBING = "⏳"
_ICON_ERROR = "⚠️"

# Singletons — set on VaiceMenuBar construction, read by module-level handlers.
_app: VaiceMenuBar | None = None
_quit_event: threading.Event | None = None


def _show_prompt_editor(current: str) -> tuple[bool, str]:
    """Multi-line NSAlert with an NSTextView. Returns (saved, text)."""
    NSApp.activateIgnoringOtherApps_(True)

    alert = NSAlert.alloc().init()
    alert.setMessageText_("System Prompt")
    alert.setInformativeText_(
        "Instructions sent with every transcription. "
        "Saved to ~/Library/Application Support/Vaice/config/system_prompt.txt."
    )
    alert.addButtonWithTitle_("Save")
    alert.addButtonWithTitle_("Cancel")

    if NSUserDefaults.standardUserDefaults().stringForKey_("AppleInterfaceStyle") == "Dark":
        alert.window().setAppearance_(
            NSAppearance.appearanceNamed_("NSAppearanceNameVibrantDark")
        )

    width, height = 560, 240
    rect = NSMakeRect(0, 0, width, height)
    scroll = NSScrollView.alloc().initWithFrame_(rect)
    scroll.setHasVerticalScroller_(True)
    scroll.setBorderType_(NSBezelBorder)

    text_view = NSTextView.alloc().initWithFrame_(rect)
    text_view.setVerticallyResizable_(True)
    text_view.setHorizontallyResizable_(False)
    text_view.setEditable_(True)
    text_view.setRichText_(False)
    text_view.setString_(current)

    scroll.setDocumentView_(text_view)
    alert.setAccessoryView_(scroll)
    alert.window().makeKeyAndOrderFront_(None)

    response = alert.runModal()
    if response == NSAlertFirstButtonReturn:
        return True, str(text_view.string())
    return False, ""


@rumps.clicked("Edit System Prompt…")
def _on_edit_prompt(_sender) -> None:
    print("[ui] click: Edit System Prompt…", flush=True)
    try:
        saved, text = _show_prompt_editor(config.get_prompt())
        if saved:
            config.set_prompt(text)
            print(f"[ui] saved system prompt ({len(text)} chars)", flush=True)
        else:
            print("[ui] prompt edit cancelled", flush=True)
    except Exception as e:
        print(f"[ui] edit prompt failed: {e}", file=sys.stderr, flush=True)
        raise


@rumps.clicked("Reset to Default")
def _on_reset_prompt(_sender) -> None:
    print("[ui] click: Reset to Default", flush=True)
    NSApp.activateIgnoringOtherApps_(True)
    if rumps.alert(
        title="Reset system prompt to default?",
        message="This discards any custom instructions you've saved.",
        ok="Reset",
        cancel="Cancel",
    ):
        config.reset_prompt()
        print("[ui] reset system prompt to default", flush=True)


@rumps.timer(0.15)
def _on_tick(_sender) -> None:
    if _quit_event is not None and _quit_event.is_set():
        rumps.quit_application()
        return
    if _app is None:
        return
    # Always set (cheap); avoids any subtle equality issues.
    _app.title = _app._desired_title
    if _app._pending_status_text is not None:
        _app._status_item.title = _app._pending_status_text
        _app._pending_status_text = None


class VaiceMenuBar(rumps.App):
    def __init__(self, quit_event: threading.Event) -> None:
        super().__init__(name="Vaice", title=_ICON_BOOTSTRAP, quit_button="Quit")
        # Greyed-by-design info item showing the current phase/status.
        self._status_item = rumps.MenuItem("Initializing…")
        self.menu = [
            self._status_item,
            None,                      # separator
            "Edit System Prompt…",
            "Reset to Default",
            None,                      # separator before quit
        ]
        # macOS Tahoe auto-disables items whose target can't validate; turn off.
        self.menu._menu.setAutoenablesItems_(False)

        self._desired_title = _ICON_BOOTSTRAP
        self._pending_status_text: str | None = None

        global _app, _quit_event
        _app = self
        _quit_event = quit_event

    # Called from worker / listener threads. CPython attribute assignment is
    # atomic; the timer (main run loop) applies these on the next tick.
    def set_status(self, message: str) -> None:
        """Update the menu's status text + pick an icon based on the message."""
        low = message.lower()
        if "download" in low:
            self._desired_title = _ICON_DOWNLOADING
        elif "load" in low:
            self._desired_title = _ICON_STARTING
        elif "fail" in low or "error" in low:
            self._desired_title = _ICON_ERROR
        else:
            self._desired_title = _ICON_BOOTSTRAP
        self._pending_status_text = message
        print(f"[ui] status: {message}", flush=True)

    def set_idle(self) -> None:
        self._desired_title = _ICON_IDLE
        self._pending_status_text = "Ready — hold Right Option to dictate"
        print(f"[ui] → idle  {_ICON_IDLE}", flush=True)

    def set_recording(self) -> None:
        self._desired_title = _ICON_RECORDING
        self._pending_status_text = "Recording…"
        print(f"[ui] → recording  {_ICON_RECORDING}", flush=True)

    def set_transcribing(self) -> None:
        self._desired_title = _ICON_TRANSCRIBING
        self._pending_status_text = "Transcribing…"
        print(f"[ui] → transcribing  {_ICON_TRANSCRIBING}", flush=True)

    def set_error(self, message: str) -> None:
        self._desired_title = _ICON_ERROR
        self._pending_status_text = f"Error: {message}"
        print(f"[ui] ERROR  {message}", file=sys.stderr, flush=True)

    def run(self, **options) -> None:
        # Status-bar-only mode (no Dock icon, no app-switcher entry) is only
        # appropriate for the packaged .app. In dev (`uv run main.py`) the
        # console-script context doesn't accept Accessory cleanly on macOS
        # Tahoe — the NSStatusItem fails to place. Keep dev as Regular so the
        # menu-bar icon stays visible; a Dock rocket in dev is fine.
        if paths.IS_BUNDLE:
            NSApplication.sharedApplication().setActivationPolicy_(
                NSApplicationActivationPolicyAccessory
            )
        super().run(**options)
