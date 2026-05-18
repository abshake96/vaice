"""Voice dictation PoC: hold Right Option → speak → release → cleaned transcript pasted at cursor.

The menu-bar UI comes up immediately; bootstrap (binary + model download +
llama-server spawn) runs on a worker thread and reports progress through the
menu-bar status item. Logs go to ~/Library/Logs/Vaice/app.log when bundled.
"""

import base64
import io
import queue
import sys
import threading
import time
import traceback

import httpx
import numpy as np
import pyperclip
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

import config
import menubar
import paths
import runtime

SERVER_URL = ""  # populated by bootstrap worker
SAMPLE_RATE = 16_000
MAX_SECONDS = 30  # Gemma 4 audio encoder hard cap
PTT_KEY = keyboard.Key.alt_r
_KEYUP_SETTLE_S = 0.08
_PASTE_SETTLE_S = 0.15

_audio_q: queue.Queue[np.ndarray] = queue.Queue()
_stream: sd.InputStream | None = None
_recording = False
_controller = keyboard.Controller()
_worker_busy = threading.Lock()
_quit_event = threading.Event()
_menubar: menubar.VaiceMenuBar | None = None
_server_proc = None
_listener: keyboard.Listener | None = None


def _redirect_stdio_to_log() -> None:
    """When packaged (no terminal), point stdout+stderr at a real log file so we
    can debug + tail it. In dev (`uv run main.py`) keep the terminal."""
    if not paths.IS_BUNDLE:
        return
    paths.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = paths.LOG_DIR / "app.log"
    fh = open(log_file, "a", buffering=1, encoding="utf-8")
    fh.write(f"\n--- vaice started {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
    sys.stdout = fh
    sys.stderr = fh
    print(f"[startup] logs redirected to {log_file}", flush=True)


def _paste_at_cursor(text: str) -> None:
    """Save clipboard, set transcript, ⌘V, restore clipboard."""
    if not text:
        return
    try:
        saved = pyperclip.paste()
    except Exception as e:
        print(f"[paste] could not read clipboard: {e}", file=sys.stderr)
        saved = ""
    try:
        pyperclip.copy(text)
        time.sleep(_KEYUP_SETTLE_S)
        with _controller.pressed(keyboard.Key.cmd):
            _controller.tap("v")
        time.sleep(_PASTE_SETTLE_S)
    except Exception as e:
        print(f"[paste] failed: {e}", file=sys.stderr)
    finally:
        try:
            pyperclip.copy(saved)
        except Exception:
            pass


def _audio_cb(indata: np.ndarray, frames: int, time_info, status) -> None:
    if status:
        print(f"[audio] {status}", file=sys.stderr)
    _audio_q.put(indata.copy())


def _start_recording() -> None:
    global _stream, _recording
    if _recording:
        return
    if _worker_busy.locked():
        print("[busy] previous transcription still running; ignoring press", file=sys.stderr)
        return
    _recording = True
    while not _audio_q.empty():
        _audio_q.get_nowait()
    _stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=_audio_cb
    )
    _stream.start()
    if _menubar:
        _menubar.set_recording()
    print("[rec] listening…", flush=True)


def _stop_recording() -> np.ndarray | None:
    """Stop the audio stream and return the captured samples (or None)."""
    global _stream, _recording
    if not _recording:
        return None
    _recording = False
    _stream.stop()
    _stream.close()
    _stream = None

    chunks: list[np.ndarray] = []
    while not _audio_q.empty():
        chunks.append(_audio_q.get_nowait())

    if not chunks:
        print("[rec] no audio captured")
        return None

    audio = np.concatenate(chunks).flatten()
    duration = len(audio) / SAMPLE_RATE
    if duration > MAX_SECONDS:
        print(f"[warn] truncating {duration:.1f}s → {MAX_SECONDS}s")
        audio = audio[: SAMPLE_RATE * MAX_SECONDS]
    return audio


def _transcribe_and_paste(audio: np.ndarray) -> None:
    """Worker body: send audio to llama-server, print + paste the cleaned transcript."""
    if not _worker_busy.acquire(blocking=False):
        print("[busy] already transcribing; dropping this capture", file=sys.stderr)
        return
    if _menubar:
        _menubar.set_transcribing()
    try:
        duration = len(audio) / SAMPLE_RATE
        print(f"[rec] {duration:.1f}s captured, transcribing…", flush=True)

        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
        audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{SERVER_URL}/v1/chat/completions",
                json={
                    "model": "gemma-4-E2B-it-Q6_K.gguf",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": config.get_prompt()},
                            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                        ],
                    }],
                    "temperature": 0,
                    "max_tokens": 512,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=60.0,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            print(f"[err] server returned {e.response.status_code}:\n{e.response.text}", file=sys.stderr)
            return
        except httpx.HTTPError as e:
            print(f"[err] request failed: {e}", file=sys.stderr)
            return

        elapsed = time.perf_counter() - t0
        content = resp.json()["choices"][0]["message"]["content"] or ""
        content = content.strip()
        print(f"[done] {elapsed:.2f}s\n\n{content}\n", flush=True)
        _paste_at_cursor(content)
    finally:
        _worker_busy.release()
        if _menubar:
            _menubar.set_idle()


def on_press(key: keyboard.Key) -> None:
    if key == PTT_KEY:
        _start_recording()


def on_release(key: keyboard.Key) -> bool | None:
    if key == PTT_KEY:
        audio = _stop_recording()
        if _menubar:
            _menubar.set_idle()
        if audio is not None:
            threading.Thread(target=_transcribe_and_paste, args=(audio,), daemon=True).start()
    elif key == keyboard.Key.esc:
        _quit_event.set()  # menubar timer picks this up and quits the run loop
        return False  # also stops the listener thread


def _bootstrap_worker() -> None:
    """Runs in a daemon thread so the menu-bar UI can appear immediately.
    Posts status updates through the menubar; on success, starts the listener."""
    global SERVER_URL, _server_proc, _listener
    try:
        _server_proc, SERVER_URL = runtime.bootstrap(
            progress=_menubar.set_status if _menubar else None
        )
    except SystemExit as e:
        if _menubar:
            _menubar.set_error(str(e) or "bootstrap exited")
        return
    except Exception as e:
        traceback.print_exc()
        if _menubar:
            _menubar.set_error(str(e))
        return

    _listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    _listener.start()
    if _menubar:
        _menubar.set_idle()
    print(
        "Ready. Hold RIGHT OPTION to dictate (max 30s). "
        "Use the menu bar Quit (or ESC) to exit.",
        flush=True,
    )


def main() -> None:
    global _menubar
    _redirect_stdio_to_log()
    _menubar = menubar.VaiceMenuBar(quit_event=_quit_event)
    threading.Thread(target=_bootstrap_worker, daemon=True, name="bootstrap").start()
    try:
        _menubar.run()  # blocks the main thread on NSApplication's run loop
    finally:
        if _listener is not None:
            _listener.stop()
        runtime.stop_server(_server_proc)


if __name__ == "__main__":
    main()
