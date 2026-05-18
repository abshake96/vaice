"""Persistent user config (system prompt for now)."""

from __future__ import annotations

import threading

import paths

CONFIG_DIR = paths.CONFIG_DIR
PROMPT_FILE = CONFIG_DIR / "system_prompt.txt"

DEFAULT_PROMPT = (
    "Transcribe the following speech into English text. "
    "Remove filler words (um, uh, like, you know). "
    "Apply correct punctuation and capitalization. "
    "Resolve self-corrections by keeping only the corrected phrase. "
    "Output ONLY the cleaned transcript — no preamble, no quotation marks, no commentary."
)

_lock = threading.Lock()


def get_prompt() -> str:
    """Current system prompt — user override if present, else the default."""
    if PROMPT_FILE.exists():
        text = PROMPT_FILE.read_text(encoding="utf-8").strip()
        if text:
            return text
    return DEFAULT_PROMPT


def set_prompt(text: str) -> None:
    """Persist a custom prompt. Empty/whitespace-only input reverts to default."""
    text = text.strip()
    with _lock:
        if not text:
            PROMPT_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        PROMPT_FILE.write_text(text, encoding="utf-8")


def reset_prompt() -> None:
    """Drop the user override; next get_prompt() returns DEFAULT_PROMPT."""
    with _lock:
        PROMPT_FILE.unlink(missing_ok=True)
