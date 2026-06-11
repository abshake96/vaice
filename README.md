# Vaice

**Offline voice dictation for macOS.** Hold Right Option, speak, release — a cleaned transcript appears at your cursor. No cloud, no API keys, no usage limits. All inference runs locally on Apple Silicon via [mlx-vlm](https://github.com/ml-explore/mlx-vlm) using Google's [Gemma 4 E4B](https://huggingface.co/mlx-community/gemma-4-E4B-it-qat-4bit) (a 4B QAT-4-bit model with built-in audio understanding).

This is the working PoC that proves a fully-local Wispr Flow-style dictation app is viable on consumer Apple hardware. A packaged `.app` build via Nuitka is included but currently has a known TCC issue with ad-hoc signing (see [Status](#status)).

## How it works

```
hold Right Option ──┐
                    ▼
         sounddevice captures 16 kHz mono PCM
                    ▼
   on release → WAV file → mlx-vlm.generate(audio=[...])
                    ▼
   Gemma 4 E4B (QAT 4-bit, in-process on Apple Silicon Metal)
                    ▼
   cleaned transcript ── clipboard save → ⌘V → restore
                    ▼
   appears at cursor in the focused app
```

Single-pass audio-to-cleaned-text via Gemma 4 E4B is the key architectural choice — no separate Whisper ASR + LLM cleanup stage. The audio encoder is a 12-layer Conformer; a 30 s hard cap per recording is enforced (longer audio is truncated).

Inference runs **in-process** via mlx-vlm on Apple Silicon's Neural Engine/GPU — no external server, no HTTP overhead. The model is a QAT (Quantization-Aware Trained) 4-bit variant, delivering high-quality dictation at ~2 GB on disk.

The menu-bar icon doubles as a status indicator: ⚙️ bootstrapping · ⬇️ downloading · 🔄 loading model · 🎙️ idle · 🔴 recording · ⏳ transcribing · ⚠️ error. Click it to edit the system prompt that's sent with every transcription, reset it to the default, or quit.

## Requirements

- **macOS arm64** (Apple Silicon). MLX requires Metal — Intel Macs are not supported.
- Python 3.12+ via [uv](https://astral.sh/uv).
- ~2 GB free disk for the model weights (cached after first download).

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

1. Download `gemma-4-E4B-it-qat-4bit` (~2 GB) from `mlx-community` on HuggingFace Hub into `models/`.
2. Load the model into MLX (in-process, Metal-accelerated).
3. Show the 🎙️ icon in your menu bar — start dictating.

Subsequent launches reuse the cached model — **zero network calls at runtime**. To wipe and re-bootstrap: `rm -rf models .config .logs`.

## Project layout

```
vaice/
├── main.py        # entrypoint: PTT listener, audio capture, paste-at-cursor
├── runtime.py     # bootstrap: download + load MLX model (in-process)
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

> **Known issue**: ad-hoc-signed bundles don't reliably establish TCC permissions on macOS 26 (Tahoe) for `pynput`'s keyboard event tap — see [Apple Developer Forums thread #649501](https://developer.apple.com/forums/thread/649501). The menu bar, status icon, bootstrap, and model loading all work; the Right Option keypress just may not reach the listener. The fix is to sign with a real Developer ID certificate (~5-line change in `build.sh`). For daily use right now, run via `uv run main.py` from a terminal that has the required permissions.

## Non-obvious behaviour worth knowing

- **Model is QAT 4-bit** — quantization-aware trained at 4-bit precision. Higher fidelity than post-training quantization, ~2 GB on disk vs ~16 GB full-precision.
- **Audio uses a Conformer encoder** with 128-bin mel spectrogram input (16 kHz). Audio tokens expand dynamically (~40 ms per token, up to 750 tokens).
- **Always disable thinking mode** — Gemma 4's chain-of-thought reasoning (`enable_thinking=True`) is disabled. Reasoning tokens consume `max_tokens` and corrupt dictation output.
- **`max_tokens` ≥ 512**. 256 is too small for longer recordings.
- **PTT is Right Option, not SPACE**, because SPACE auto-repeats characters into the focused target app while held — corrupting the insertion point.
- **Clipboard is save/restore around ⌘V** with a ~150 ms settle. Non-text clipboard contents (images, files) are not preserved.
- **HuggingFace's `hf-xet` backend is disabled** (`HF_HUB_DISABLE_XET=1`) — its adaptive concurrency controller stalls on high-RTT CDN PoPs and the legacy single-conn HTTP path turns out to be empirically faster end-to-end.

## Migrations

- **v0.2 (mlx-vlm)** — replaced llama.cpp + external server with in-process MLX inference. Smaller model (~2 GB vs ~5 GB), no HTTP IPC, no separate process to manage.
- **v0.1 (llama.cpp)** — original PoC using `llama-server` + GGUF models on a separate process.

## Acknowledgements

- [ml-explore/mlx-vlm](https://github.com/ml-explore/mlx-vlm) for the unified multimodal VLM library on Apple Silicon.
- [mlx-community](https://huggingface.co/mlx-community) for the Gemma 4 E4B QAT 4-bit conversion.
- [@moses-palmer](https://github.com/moses-palmer/pynput) for `pynput`, which despite the macOS TCC dragons makes global PTT achievable in pure Python.
- [@jaredks](https://github.com/jaredks/rumps) for `rumps`, which makes the NSStatusItem dance tolerable.

## Licence

MIT.
