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
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSApplicationActivationPolicyRegular,
    NSBezelBorder,
    NSColor,
    NSImage,
    NSImageSymbolConfiguration,
    NSScrollView,
    NSTextView,
)
from Foundation import NSMakeRect, NSMakeSize, NSUserDefaults

import config
import paths
import runtime

# Lifecycle icons as (SF Symbol name, red-accent?) tuples. Template symbols are
# monochrome and auto-tint for light/dark menu bars; the recording state uses a
# red, non-template symbol as a clear "live" cue (see _symbol_image).
_SYM_BOOTSTRAP = ("gearshape", False)
_SYM_DOWNLOADING = ("arrow.down.circle", False)
_SYM_STARTING = ("arrow.triangle.2.circlepath", False)
_SYM_IDLE = ("mic", False)
_SYM_RECORDING = ("mic.fill", True)
_SYM_TRANSCRIBING = ("waveform", False)
_SYM_COMMAND = ("sparkles", False)
_SYM_ERROR = ("exclamationmark.triangle", False)

# Singletons — set on VaiceMenuBar construction, read by module-level handlers.
_app: VaiceMenuBar | None = None
_quit_event: threading.Event | None = None


def _as_foreground_app(thunk):
    """Run `thunk` (which presents a modal dialog) with the app temporarily a
    regular foreground app, then restore the prior policy.

    A menu-bar-only app runs with NSApplicationActivationPolicyAccessory
    (LSUIElement) in the bundle, and such an app can't reliably bring an
    NSAlert/window to the front with activateIgnoringOtherApps_ alone — the
    dialog opens behind everything and looks like nothing happened. Flipping to
    Regular for the dialog's lifetime forces it frontmost; we flip back after."""
    app = NSApplication.sharedApplication()
    prev_policy = app.activationPolicy()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    app.activateIgnoringOtherApps_(True)
    try:
        return thunk()
    finally:
        app.setActivationPolicy_(prev_policy)


def _show_prompt_editor(current: str, title: str, info: str) -> tuple[bool, str]:
    """Multi-line NSAlert with an NSTextView. Returns (saved, text)."""
    alert = NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(info)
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

    response = _as_foreground_app(alert.runModal)
    if response == NSAlertFirstButtonReturn:
        return True, str(text_view.string())
    return False, ""


@rumps.clicked("Edit System Prompt…")
def _on_edit_prompt(_sender) -> None:
    print("[ui] click: Edit System Prompt…", flush=True)
    try:
        saved, text = _show_prompt_editor(
            config.get_prompt(),
            "System Prompt",
            "Instructions sent with every transcription. "
            "Saved to ~/Library/Application Support/Vaice/config/system_prompt.txt.",
        )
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
    if _as_foreground_app(lambda: rumps.alert(
        title="Reset system prompt to default?",
        message="This discards any custom instructions you've saved.",
        ok="Reset",
        cancel="Cancel",
    )):
        config.reset_prompt()
        print("[ui] reset system prompt to default", flush=True)


@rumps.clicked("Edit Command Prompt…")
def _on_edit_command_prompt(_sender) -> None:
    print("[ui] click: Edit Command Prompt…", flush=True)
    try:
        saved, text = _show_prompt_editor(
            config.get_command_prompt(),
            "Command Prompt",
            "Used in command mode — when a transcript starts with \"Command\", the "
            "rest is sent with this prompt to generate a snippet. "
            "Saved to ~/Library/Application Support/Vaice/config/command_prompt.txt.",
        )
        if saved:
            config.set_command_prompt(text)
            print(f"[ui] saved command prompt ({len(text)} chars)", flush=True)
        else:
            print("[ui] command prompt edit cancelled", flush=True)
    except Exception as e:
        print(f"[ui] edit command prompt failed: {e}", file=sys.stderr, flush=True)
        raise


@rumps.clicked("Reset Command Prompt")
def _on_reset_command_prompt(_sender) -> None:
    print("[ui] click: Reset Command Prompt", flush=True)
    if _as_foreground_app(lambda: rumps.alert(
        title="Reset command prompt to default?",
        message="This discards any custom command instructions you've saved.",
        ok="Reset",
        cancel="Cancel",
    )):
        config.reset_command_prompt()
        print("[ui] reset command prompt to default", flush=True)


def _on_select_model(sender) -> None:
    """Persist the chosen model (or auto) and prompt for a restart to apply it.

    Passed as the ``callback`` for each Model submenu item; we map the sender
    back to its key via the app's _model_items registry."""
    if _app is None:
        return
    key = next((k for k, item in _app._model_items.items() if item is sender), None)
    if key is None:
        return
    config.set_model(None if key == "auto" else key)
    _app._refresh_model_checks()
    print(f"[ui] model selection → {key}", flush=True)
    _as_foreground_app(lambda: rumps.alert(
        title="Model changed",
        message="Restart Vaice to load the new model.",
        ok="OK",
    ))


@rumps.timer(0.15)
def _on_tick(_sender) -> None:
    if _quit_event is not None and _quit_event.is_set():
        rumps.quit_application()
        return
    if _app is None:
        return
    # Apply the status icon only when it changes — rebuilding the NSImage every
    # 0.15 s would be wasteful. This runs on the main run loop, so all AppKit
    # mutation stays on the main thread (worker threads only set _desired_icon).
    if _app._desired_icon != _app._applied_icon:
        name, red = _app._desired_icon
        _app._apply_symbol(name, red=red)
        _app._applied_icon = _app._desired_icon
    if _app._pending_status_text is not None:
        _app._status_item.title = _app._pending_status_text
        _app._pending_status_text = None


class VaiceMenuBar(rumps.App):
    def __init__(self, quit_event: threading.Event) -> None:
        # title=None → icon-only; the first icon is applied on the first tick,
        # once rumps has created the NSStatusItem during run().
        super().__init__(name="Vaice", title=None, quit_button="Quit")
        # Greyed-by-design info item showing the current phase/status.
        self._status_item = rumps.MenuItem("Initializing…")
        self._model_menu = self._build_model_menu()
        self.menu = [
            self._status_item,
            None,                      # separator
            self._model_menu,
            None,                      # separator
            "Edit System Prompt…",
            "Reset to Default",
            "Edit Command Prompt…",
            "Reset Command Prompt",
            None,                      # separator before quit
        ]
        # macOS Tahoe auto-disables items whose target can't validate; turn off.
        self.menu._menu.setAutoenablesItems_(False)

        # Icon state is a (SF Symbol name, red?) tuple; the tick applies it when
        # it differs from what's currently shown.
        self._desired_icon: tuple[str, bool] = _SYM_BOOTSTRAP
        self._applied_icon: tuple[str, bool] | None = None
        self._pending_status_text: str | None = None

        global _app, _quit_event
        _app = self
        _quit_event = quit_event

    # --- Model submenu ----------------------------------------------------
    def _build_model_menu(self) -> rumps.MenuItem:
        """A 'Model' submenu: 'Auto' + one item per audio-capable model, built
        from runtime.MODELS so it stays in sync. Items map back to their key via
        self._model_items in the click handler."""
        menu = rumps.MenuItem("Model")
        self._model_items: dict[str, rumps.MenuItem] = {}
        detected = runtime.auto_select_key()
        auto_item = rumps.MenuItem(f"Auto (detected: {detected})", callback=_on_select_model)
        self._model_items["auto"] = auto_item
        menu.add(auto_item)
        for key, spec in runtime.MODELS.items():
            item = rumps.MenuItem(spec["label"], callback=_on_select_model)
            self._model_items[key] = item
            menu.add(item)
        self._refresh_model_checks()
        return menu

    def _refresh_model_checks(self) -> None:
        """Checkmark the active choice — the saved key, or 'auto' if unset/unknown."""
        selected = config.get_model()
        if selected not in runtime.MODELS:
            selected = "auto"
        for key, item in self._model_items.items():
            item.state = 1 if key == selected else 0

    # --- Status icon ------------------------------------------------------
    def _symbol_image(self, name: str, *, red: bool = False) -> NSImage | None:
        """Build a menu-bar NSImage from an SF Symbol name. Monochrome symbols
        are templates (auto light/dark tint); red ones are tinted, non-template."""
        img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, "Vaice status")
        if img is None:  # symbol unavailable (very old macOS) — caller keeps prior icon
            return None
        if red:
            cfg = NSImageSymbolConfiguration.configurationWithHierarchicalColor_(
                NSColor.systemRedColor()
            )
            img = img.imageWithSymbolConfiguration_(cfg)
            img.setTemplate_(False)
        else:
            img.setTemplate_(True)
        img.setSize_(NSMakeSize(18, 18))
        return img

    def _apply_symbol(self, name: str, *, red: bool = False) -> None:
        """Set the status-bar icon via rumps' own plumbing (_icon_nsimage is the
        attribute its delegate reads in setStatusBarIcon). Main thread only."""
        img = self._symbol_image(name, red=red)
        if img is None:
            return
        self._icon_nsimage = img
        self._title = None  # icon-only, no text label
        self._nsapp.setStatusBarIcon()

    # Called from worker / listener threads. CPython attribute assignment is
    # atomic; the timer (main run loop) applies these on the next tick.
    def _set(self, icon: tuple[str, bool], status_text: str) -> None:
        self._desired_icon = icon
        self._pending_status_text = status_text

    def set_status(self, message: str) -> None:
        """Update the menu's status text + pick an icon based on the message."""
        low = message.lower()
        if "download" in low:
            icon = _SYM_DOWNLOADING
        elif "load" in low:
            icon = _SYM_STARTING
        elif "fail" in low or "error" in low:
            icon = _SYM_ERROR
        else:
            icon = _SYM_BOOTSTRAP
        self._set(icon, message)
        print(f"[ui] status: {message}", flush=True)

    def set_idle(self) -> None:
        self._set(_SYM_IDLE, "Ready — hold Right Option to dictate")
        print("[ui] → idle", flush=True)

    def set_recording(self) -> None:
        self._set(_SYM_RECORDING, "Recording…")
        print("[ui] → recording", flush=True)

    def set_transcribing(self) -> None:
        self._set(_SYM_TRANSCRIBING, "Transcribing…")
        print("[ui] → transcribing", flush=True)

    def set_command(self) -> None:
        self._set(_SYM_COMMAND, "Running command…")
        print("[ui] → command", flush=True)

    def set_no_speech(self) -> None:
        self._set(_SYM_IDLE, "No speech detected — skipped")
        print("[ui] → no speech", flush=True)

    def set_error(self, message: str) -> None:
        self._set(_SYM_ERROR, f"Error: {message}")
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
