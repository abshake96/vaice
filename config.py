"""Persistent user config: prompts, personal context, and OMLX backend settings."""

from __future__ import annotations

import os
import threading

import paths

CONFIG_DIR = paths.CONFIG_DIR
PROMPT_FILE = CONFIG_DIR / "system_prompt.txt"
COMMAND_PROMPT_FILE = CONFIG_DIR / "command_prompt.txt"
PERSONAL_INFO_FILE = CONFIG_DIR / "personal_info.txt"  # labeled "About the user" lines
VOCABULARY_FILE = CONFIG_DIR / "vocabulary.txt"  # one proper noun / jargon term per line

# --- OMLX backend ---------------------------------------------------------
# Inference is served by a local OMLX server (OpenAI-compatible). Models are
# managed in OMLX's own admin UI; here we only hold which model ids to call and
# how to reach the server. Both model ids are overridable via a config file
# (mirroring the prompt files) so they can change without a code edit.
OMLX_BASE_URL = os.environ.get("OMLX_BASE_URL", "http://localhost:8000/v1")
# NOTE: OMLX ids must match what `GET /v1/models` lists. Chat models keep the
# "mlx-community--" prefix; the Parakeet STT model registers under its bare name.
# IMPORTANT OMLX SETUP: parakeet ships a raw NeMo config.json with no `model_type`
# / `architectures`, so OMLX mis-detects it as an LLM and transcription 500s with
# KeyError 'model_type'. Fix once, on the OMLX host, after downloading the model:
# add `"model_type": "parakeet"` to
#   ~/.omlx/models/mlx-community/parakeet-tdt-0.6b-v2/config.json
# then reload OMLX (POST /admin/api/reload). It then registers as engine audio_stt.
DEFAULT_ASR_MODEL = "parakeet-tdt-0.6b-v2"  # Pass 1: English ASR
DEFAULT_CHAT_MODEL = "mlx-community--gemma-4-E4B-it-qat-4bit"  # Pass 2 + command
ASR_MODEL_FILE = CONFIG_DIR / "asr_model.txt"
CHAT_MODEL_FILE = CONFIG_DIR / "chat_model.txt"
# API key: env wins (dev: `export OMLX_API_KEY=…`); the file fallback lets the
# bundled .app authenticate since GUI apps don't inherit the shell environment.
API_KEY_FILE = CONFIG_DIR / "omlx_api_key.txt"
# Accessibility-context toggle. Flag-file semantics: file ABSENT → enabled
# (default on); file PRESENT → disabled. Only gates the AX capture, never the
# personal context (which is always injected when set).
CONTEXT_OFF_FILE = CONFIG_DIR / "ax_context_off"

# Dictation accuracy is a two-pass pipeline. Pass 1 is faithful transcription —
# now handled by a dedicated ASR model (Parakeet) on the OMLX server, which takes
# no text prompt, so there is no transcribe-prompt constant. Pass 2 (DEFAULT_PROMPT
# below, text→text) does the cleanup, where the model sees the literal repeated
# words and can actually dedupe them (a single combined audio pass fails — the
# transcription objective dominates and disfluencies pass through verbatim).

# Pass 2 (text → text): the editable "system prompt" the user tunes. Sent as the
# chat user message to the OMLX chat model (OMLX applies the model's chat template
# server-side). Kept concise and imperative and grounded with few-shot examples, the single
# most reliable lever for a 4B model. Examples cover the three failure modes:
# filler, restarted-phrase repetition, and retraction. main.py appends the raw
# transcript as a final `Raw: "…"\nCleaned:` line so the model continues the
# few-shot pattern.
DEFAULT_PROMPT = (
    "You are a dictation cleanup assistant. Below is a raw speech-to-text "
    "transcript. Rewrite it as clean, natural written English, applying these rules:\n"
    "- Remove filler words and verbal stalls (um, uh, er, like, you know, I mean, so).\n"
    "- If a phrase is repeated or restarted, output it only ONCE, keeping the most "
    "complete version. Never write the same phrase twice.\n"
    "- If the speaker corrects themselves — often signalled by \"wait\", \"no\", \"actually\", "
    "\"sorry\", \"scratch that\", \"rather\" — keep only the corrected version and drop both the "
    "abandoned wording and the correction cue.\n"
    "- Merge the surviving fragments into smooth, grammatical sentences with correct "
    "punctuation and capitalization.\n"
    "- Preserve the speaker's meaning, tone, and details. Never add anything they did not say.\n"
    "\n"
    "Examples:\n"
    "Raw: \"I'd like to make an appointment. I'd like to make an appointment for Thursday.\"\n"
    "Cleaned: I'd like to make an appointment for Thursday.\n"
    "Raw: \"So let's move on to the next feature. Wait, actually no. Let's move on to the bug fixes.\"\n"
    "Cleaned: Let's move on to the bug fixes.\n"
    "Raw: \"I'm thinking, uh, I'm thinking that we'll book an appointment for next Wednesday.\"\n"
    "Cleaned: I'm thinking that we'll book an appointment for next Wednesday.\n"
    "\n"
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

# Pre-filled template for the personal-info editor — labeled lines the user
# completes. Stored verbatim; blank labels are dropped when building the block.
DEFAULT_PERSONAL_INFO = (
    "Name:\n"
    "Email:\n"
    "Phone:\n"
    "Address:\n"
    "Company:\n"
    "Role:"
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


def _read_override(path, default: str) -> str:
    """A trimmed file override if present and non-empty, else `default`."""
    if path.exists():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return default


def get_asr_model() -> str:
    """OMLX model id for Pass 1 (transcription)."""
    return _read_override(ASR_MODEL_FILE, DEFAULT_ASR_MODEL)


def get_chat_model() -> str:
    """OMLX model id for Pass 2 (cleanup) and command mode."""
    return _read_override(CHAT_MODEL_FILE, DEFAULT_CHAT_MODEL)


def get_api_key() -> str:
    """OMLX API key — env var wins, then the config-file fallback (for the
    bundled .app, which doesn't inherit the shell environment). "" if unset."""
    key = os.environ.get("OMLX_API_KEY")
    if key:
        return key.strip()
    return _read_override(API_KEY_FILE, "")


# --- Personal context -----------------------------------------------------
def get_personal_info() -> str:
    """User-provided 'About me' lines, or "" if none saved."""
    if PERSONAL_INFO_FILE.exists():
        return PERSONAL_INFO_FILE.read_text(encoding="utf-8").strip()
    return ""


def set_personal_info(text: str) -> None:
    """Persist personal info. Empty/whitespace-only (or the untouched template)
    input removes the file so nothing is injected."""
    text = text.strip()
    with _lock:
        if not text or text == DEFAULT_PERSONAL_INFO:
            PERSONAL_INFO_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        PERSONAL_INFO_FILE.write_text(text, encoding="utf-8")


def get_vocabulary() -> str:
    """User-provided vocabulary (one proper noun / term per line), or ""."""
    if VOCABULARY_FILE.exists():
        return VOCABULARY_FILE.read_text(encoding="utf-8").strip()
    return ""


def set_vocabulary(text: str) -> None:
    """Persist the vocabulary list. Empty/whitespace-only removes the file."""
    text = text.strip()
    with _lock:
        if not text:
            VOCABULARY_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        VOCABULARY_FILE.write_text(text, encoding="utf-8")


def _personal_info_lines() -> list[str]:
    """Personal-info lines with blank-valued labels (e.g. 'Phone:') dropped."""
    lines = []
    for raw in get_personal_info().splitlines():
        line = raw.strip()
        if not line:
            continue
        # Keep a labeled line only if it has a non-empty value after the colon.
        label, sep, value = line.partition(":")
        if sep and not value.strip():
            continue
        lines.append(line)
    return lines


def get_personal_context_block() -> str:
    """Combine personal info + vocabulary into an injectable prompt block.

    Empty string if neither is set, so callers can filter() it out."""
    sections: list[str] = []

    info_lines = _personal_info_lines()
    if info_lines:
        sections.append("[About the user]\n" + "\n".join(info_lines))

    vocab = [t.strip() for t in get_vocabulary().splitlines() if t.strip()]
    if vocab:
        sections.append(
            "[Spell these correctly if you hear them]\n" + ", ".join(vocab)
        )

    return "\n".join(sections)


# --- Accessibility-context toggle -----------------------------------------
def context_enabled() -> bool:
    """True unless the user disabled AX capture (flag-file absent = enabled)."""
    return not CONTEXT_OFF_FILE.exists()


def set_context_enabled(enabled: bool) -> None:
    """Toggle AX capture. Enabled removes the flag file; disabled creates it."""
    with _lock:
        if enabled:
            CONTEXT_OFF_FILE.unlink(missing_ok=True)
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONTEXT_OFF_FILE.write_text("", encoding="utf-8")
