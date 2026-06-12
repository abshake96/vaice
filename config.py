"""Persistent user config (system prompt for now)."""

from __future__ import annotations

import threading

import paths

CONFIG_DIR = paths.CONFIG_DIR
PROMPT_FILE = CONFIG_DIR / "system_prompt.txt"
COMMAND_PROMPT_FILE = CONFIG_DIR / "command_prompt.txt"
MODEL_FILE = CONFIG_DIR / "model.txt"  # stores a model key (e.g. "E4B"); absent → auto

DEFAULT_PROMPT = (
    "Transcribe the following speech into English text. "
    "Remove filler words (um, uh, like, you know). "
    "Apply correct punctuation and capitalization. "
    "Resolve self-corrections by keeping only the corrected phrase. "
    "Output ONLY the cleaned transcript — no preamble, no quotation marks, no commentary."
)

# Used in command mode: when a transcript starts with "Command", the remainder
# is fed to a text-only LLM pass with this prompt to generate a snippet.
DEFAULT_COMMAND_PROMPT = (
    "You are a writing and coding assistant embedded in a dictation tool. "
    "The user will speak an instruction. Produce ONLY the text or code the "
    "instruction asks for — ready to paste at the cursor. No preamble, no "
    "explanation, no surrounding quotation marks, and no markdown code fences "
    "unless the output itself is code that needs them."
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


def get_command_prompt() -> str:
    """Current command-mode prompt — user override if present, else the default."""
    if COMMAND_PROMPT_FILE.exists():
        text = COMMAND_PROMPT_FILE.read_text(encoding="utf-8").strip()
        if text:
            return text
    return DEFAULT_COMMAND_PROMPT


def set_command_prompt(text: str) -> None:
    """Persist a custom command prompt. Empty/whitespace-only reverts to default."""
    text = text.strip()
    with _lock:
        if not text:
            COMMAND_PROMPT_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        COMMAND_PROMPT_FILE.write_text(text, encoding="utf-8")


def reset_command_prompt() -> None:
    """Drop the override; next get_command_prompt() returns DEFAULT_COMMAND_PROMPT."""
    with _lock:
        COMMAND_PROMPT_FILE.unlink(missing_ok=True)


def get_model() -> str | None:
    """Manually-selected model key, or None for auto (RAM-based) selection.

    Storage is intentionally dumb — the key is validated against the registry by
    runtime.resolve_model_key(), so we avoid importing runtime here (it imports
    config, which would be a cycle)."""
    if MODEL_FILE.exists():
        key = MODEL_FILE.read_text(encoding="utf-8").strip()
        if key:
            return key
    return None


def set_model(key: str | None) -> None:
    """Persist a manual model choice. None/empty reverts to auto-selection."""
    with _lock:
        if not key:
            MODEL_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_FILE.write_text(key, encoding="utf-8")
