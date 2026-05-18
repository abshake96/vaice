# Vaice

**Offline voice dictation for macOS.** Hold Right Option, speak, release — a cleaned transcript appears at your cursor. No cloud, no API keys, no usage limits. All inference runs locally on Apple Silicon via a self-managed [llama.cpp](https://github.com/ggml-org/llama.cpp) server using Google's [Gemma 4 E2B](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) (a 2B-effective-param model with built-in audio understanding).

This is the working PoC that proves a fully-local Wispr Flow-style dictation app is viable on consumer Apple hardware. A packaged `.app` build via Nuitka is included but currently has a known TCC issue with ad-hoc signing (see [Status](#status)).

## How it works

```
hold Right Option ──┐
                    ▼
         sounddevice captures 16 kHz mono PCM
                    ▼
   on release → WAV in memory → base64 in /v1/chat/completions
                    ▼
   llama-server (Gemma 4 E2B + BF16 mmproj audio encoder)
                    ▼
   cleaned transcript ── clipboard save → ⌘V → restore
                    ▼
   appears at cursor in the focused app
```

Single-pass audio-to-cleaned-text via Gemma 4 E2B is the key architectural choice — no separate Whisper ASR + LLM cleanup stage. The audio encoder is a 12-layer USM Conformer; a 30 s hard cap per recording is enforced (longer audio is truncated).

The menu-bar icon doubles as a status indicator: ⚙️ bootstrapping · ⬇️ downloading · 🔄 starting server · 🎙️ idle · 🔴 recording · ⏳ transcribing · ⚠️ error. Click it to edit the system prompt that's sent with every transcription, reset it to the default, or quit.

## Requirements

- **macOS arm64** (Apple Silicon). The bootstrap fails fast on Intel or other platforms.
- Python 3.12+ via [uv](https://docs.astral.sh/uv/).
- ~6 GB free disk for the model weights + llama-server binary.

## First-run setup

### 1. Grant macOS privacy permissions

`uv run` will inherit your terminal app's permissions, so grant them to your terminal (Terminal.app / iTerm / Ghostty / WezTerm, etc.) in **System Settings → Privacy & Security**:

- **Microphone**
- **Input Monitoring** (for the Right Option PTT detection)
- **Accessibility** (for the ⌘V paste simulation)

Restart your terminal after granting.

### 2. Install Python deps

```bash
uv sync
```

### 3. Run

```bash
uv run main.py
```

On first launch, the app will:

1. Download `llama-server` build `b9190` (macOS arm64, ~8.5 MB) into `.bin/`.
2. Download `gemma-4-E2B-it-Q6_K.gguf` (~4.2 GB) and `mmproj-BF16.gguf` (~941 MB) from `unsloth/gemma-4-E2B-it-GGUF` into `models/`.
3. Spawn `llama-server` on a free local port and wait for `/health`.
4. Show the 🎙️ icon in your menu bar — start dictating.

Subsequent launches reuse the cached binary + models — **zero network calls at runtime**. To wipe and re-bootstrap: `rm -rf .bin models`.

## Project layout

```
poc/
├── main.py        # entrypoint: PTT listener, audio capture, paste-at-cursor
├── runtime.py     # bootstrap: download llama-server + GGUFs, spawn/teardown
├── menubar.py     # rumps NSStatusItem: status icon, system-prompt editor
├── config.py      # persisted system prompt (loaded fresh on each transcribe)
├── paths.py       # bundle-aware paths (dev → ./, app → ~/Library/...)
├── build.sh       # Nuitka → Vaice.app build script (ad-hoc signed)
└── pyproject.toml
```

## Building a `.app` (experimental)

```bash
./build.sh
```

Produces `dist/Vaice.app` (~115 MB, ad-hoc signed). Open with `open dist/Vaice.app`.

> **Known issue**: ad-hoc-signed bundles don't reliably establish TCC permissions on macOS 26 (Tahoe) for `pynput`'s keyboard event tap — see [Apple Developer Forums thread #649501](https://developer.apple.com/forums/thread/649501). The menu bar, status icon, bootstrap, and llama-server lifecycle all work; the Right Option keypress just may not reach the listener. The fix is to sign with a real Developer ID certificate (~5-line change in `build.sh`). For daily use right now, run via `uv run main.py` from a terminal that has the required permissions.

## Non-obvious behaviour worth knowing

- **Audio is sent via `/v1/chat/completions` with `input_audio` content blocks**, *not* `/completion` with `multimodal_data`. The latter silently drops audio in current llama.cpp builds (the model ends up hallucinating from text-only input).
- **Always set `chat_template_kwargs.enable_thinking = false`**. Without it, Gemma 4's reasoning tokens consume `max_tokens` and longer recordings come back empty.
- **`max_tokens` ≥ 512**. 256 is too small once Gemma's thinking overhead is included.
- **BF16 mmproj only**. F16 and Q8_0 silently corrupt outputs with repeated text ([llama.cpp PR #21421](https://github.com/ggml-org/llama.cpp/pull/21421)).
- **PTT is Right Option, not SPACE**, because SPACE auto-repeats characters into the focused target app while held — corrupting the insertion point.
- **Clipboard is save/restore around ⌘V** with a ~150 ms settle. Non-text clipboard contents (images, files) are not preserved.
- **HuggingFace's `hf-xet` backend is disabled** (`HF_HUB_DISABLE_XET=1`) — its adaptive concurrency controller stalls on high-RTT CDN PoPs and the legacy single-conn HTTP path turns out to be empirically faster end-to-end.

## Acknowledgements

- [Unsloth](https://huggingface.co/unsloth) for the Gemma 4 E2B GGUF conversion.
- [@moses-palmer](https://github.com/moses-palmer/pynput) for `pynput`, which despite the macOS TCC dragons makes global PTT achievable in pure Python.
- [@jaredks](https://github.com/jaredks/rumps) for `rumps`, which makes the NSStatusItem dance tolerable.
- [@ggerganov](https://github.com/ggml-org/llama.cpp) for llama.cpp landing audio multimodal in record time.

## Licence

MIT.
