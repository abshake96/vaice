"""Accessibility-based context capture: what app/field the user is dictating into.

Reads the frontmost app (via NSWorkspace, no permission) and the focused UI
element (via the Accessibility API, the SAME TCC grant pynput already needs for
the keyboard listener — no new permission, no signing change). The captured text
is injected into the model prompt so it knows *where* the dictation lands.

Privacy: secure fields (password boxes, role ``AXSecureTextField``) are never
read; their text is dropped. Field text is capped and only the tail is kept.

Every AX call is wrapped defensively — a missing a11y grant, an app that exposes
nothing, or any PyObjC error returns a partial dict or ``None``. This module is
called on the hotkey path and must NEVER raise into it.
"""

from __future__ import annotations

import sys

from AppKit import NSWorkspace
import ApplicationServices as AX

# Role string for a macOS secure text field (password box). The PyObjC constant
# kAXSecureTextFieldRole isn't exported in this binding, so we match the literal.
_SECURE_ROLE = "AXSecureTextField"
_FIELD_TEXT_CAP = 800  # keep the tail; cursor is usually at the end while dictating


def _ax_value(element, attribute):
    """Read one AX attribute; return its value or None on any failure.

    PyObjC's AXUIElementCopyAttributeValue returns (error_code, value). A
    non-zero error code (attribute absent, app not accessible, etc.) means no
    value — we swallow it and return None rather than raise."""
    try:
        err, value = AX.AXUIElementCopyAttributeValue(element, attribute, None)
    except Exception:
        return None
    if err != 0:
        return None
    return value


def capture_context(include_field_text: bool) -> dict | None:
    """Snapshot the active app + focused field. Returns a small dict or None.

    Shape (any field may be absent/empty on failure)::

        {"app", "bundle_id", "window_title", "field_role", "secure", "field_text"}

    Defensive throughout: any error yields a partial dict (or None if even the
    frontmost app can't be read). Never raises."""
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
    except Exception as e:
        print(f"[ctx] frontmost app unavailable: {e}", file=sys.stderr)
        return None
    if app is None:
        return None

    ctx: dict = {
        "app": app.localizedName() or "",
        "bundle_id": app.bundleIdentifier() or "",
        "window_title": "",
        "field_role": "",
        "secure": False,
        "field_text": "",
    }

    try:
        pid = app.processIdentifier()
        ax_app = AX.AXUIElementCreateApplication(pid)
    except Exception:
        return ctx  # app name/bundle still useful even without AX

    # Focused window title (best-effort).
    window = _ax_value(ax_app, AX.kAXFocusedWindowAttribute)
    if window is not None:
        title = _ax_value(window, AX.kAXTitleAttribute)
        if title:
            ctx["window_title"] = str(title)

    # Focused UI element → role + value.
    element = _ax_value(ax_app, AX.kAXFocusedUIElementAttribute)
    if element is None:
        return ctx

    role = _ax_value(element, AX.kAXRoleAttribute)
    if role:
        ctx["field_role"] = str(role)

    if ctx["field_role"] == _SECURE_ROLE:
        ctx["secure"] = True
        return ctx  # never read a password field's value

    if include_field_text:
        value = _ax_value(element, AX.kAXValueAttribute)
        if value:
            text = str(value)
            if len(text) > _FIELD_TEXT_CAP:
                text = text[-_FIELD_TEXT_CAP:]
            ctx["field_text"] = text

    return ctx


def format_block(ctx: dict | None) -> str:
    """Render a captured context dict as an injectable prompt block.

    Empty string if ctx is None/empty so callers can filter() it out cleanly."""
    if not ctx:
        return ""

    lines = ["[Active context]"]
    app = ctx.get("app") or ""
    bundle = ctx.get("bundle_id") or ""
    if app:
        lines.append(f"App: {app} ({bundle})" if bundle else f"App: {app}")
    if ctx.get("window_title"):
        lines.append(f"Window: {ctx['window_title']}")

    role = ctx.get("field_role") or ""
    field_text = ctx.get("field_text") or ""
    if role and field_text:
        lines.append(f"You are typing into an {role}. Nearby text:")
        lines.append(f'"""{field_text}"""')
    elif role:
        lines.append(f"You are typing into an {role}.")

    if len(lines) == 1:  # nothing beyond the header — not worth injecting
        return ""
    return "\n".join(lines)
