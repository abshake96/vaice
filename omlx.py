"""OMLX backend client — talks to a local OMLX server (OpenAI-compatible API).

Dictation inference is served by OMLX (jundot/omlx) running on localhost, not
in-process. Two endpoints are used:
  - Pass 1 (transcription): POST /v1/audio/transcriptions with a dedicated ASR
    model (Parakeet). Parakeet takes no text prompt — it just transcribes.
  - Pass 2 (cleanup) + command mode: POST /v1/chat/completions with a chat LLM
    (Gemma). OMLX applies the model's chat template server-side, so we send a
    plain user message.

The audio capture is an in-memory 16 kHz mono float32 ndarray; the transcription
endpoint wants a file, so we encode WAV bytes in-memory with soundfile (no temp
file). Network/auth errors propagate — callers in main.py wrap each pass and
surface an error state in the menu bar.
"""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf
from openai import APIConnectionError, AuthenticationError, OpenAI

import config

# A single shared client. base_url/api_key are read once at construction;
# config.get_api_key() reads the env (or file fallback) at import time.
_client = OpenAI(base_url=config.OMLX_BASE_URL, api_key=config.get_api_key() or "none")


def check() -> tuple[bool, str]:
    """Probe the server, returning (ok, human-readable reason). Distinguishes
    the common failure modes — missing key, rejected key, server down — so the
    menu bar can show something actionable instead of a generic 'unreachable'."""
    if not config.get_api_key():
        return False, "no API key — set OMLX_API_KEY or config/omlx_api_key.txt"
    try:
        _client.models.list()
        return True, "ok"
    except AuthenticationError:
        return False, "API key rejected"
    except APIConnectionError:
        return False, "server unreachable — start OMLX"
    except Exception as e:  # unexpected — surface the class name
        return False, f"error: {type(e).__name__}"


def transcribe(audio: np.ndarray, sample_rate: int) -> str:
    """Pass 1 — audio → raw transcript via the ASR model. `audio` is mono
    float32 in [-1, 1]; we encode it to in-memory PCM-16 WAV bytes for upload."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    buf.seek(0)
    result = _client.audio.transcriptions.create(
        model=config.get_asr_model(),
        file=("audio.wav", buf.read(), "audio/wav"),
        language="en",
    )
    return (getattr(result, "text", "") or "").strip()


def chat(prompt: str, max_tokens: int) -> str:
    """Pass 2 / command — text → text via the chat model. Deterministic
    (temperature 0) since both cleanup and command generation want stable output."""
    result = _client.chat.completions.create(
        model=config.get_chat_model(),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    return (result.choices[0].message.content or "").strip()
