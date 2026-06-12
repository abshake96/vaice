"""Voice dictation PoC: hold Right Option → speak → release → cleaned transcript pasted at cursor.

The menu-bar UI comes up immediately; model bootstrap runs on a worker thread
and reports progress through the menu-bar status item. Inference is in-process
via mlx-vlm (no external server). Logs go to ~/Library/Logs/Vaice/app.log when bundled.
"""

import queue
import sys
import threading
import time
import traceback

import numpy as np
import pyperclip
import sounddevice as sd
from pynput import keyboard

# NOTE: mlx_vlm is imported lazily on the inference thread (see _bootstrap_worker),
# NOT here. At import time mlx_vlm binds a per-thread GPU stream, and generate()
# must run on that same thread — importing it on the main thread is what caused
# "RuntimeError: There is no Stream(gpu, 1) in current thread."

import config
import menubar
import paths
import runtime

MODEL, PROCESSOR = None, None  # populated by bootstrap worker
generate = None  # mlx_vlm.generate — bound lazily on the inference thread
apply_chat_template = None  # mlx_vlm.prompt_utils — bound lazily on the inference thread
SAMPLE_RATE = 16_000
MAX_SECONDS = 30  # Gemma 4 audio encoder hard cap
PTT_KEY = keyboard.Key.alt_r
_KEYUP_SETTLE_S = 0.08
_PASTE_SETTLE_S = 0.15
SILENCE_DBFS = -45.0  # full-clip RMS below this ⇒ treat as no speech, skip the LLM
COMMAND_TRIGGER = "command"  # transcripts starting with this enter command mode

_audio_q: queue.Queue[np.ndarray] = queue.Queue()
_job_q: queue.Queue[np.ndarray] = queue.Queue()  # captures handed to the inference thread
_stream: sd.InputStream | None = None
_recording = False
_controller = keyboard.Controller()
_worker_busy = threading.Lock()
_quit_event = threading.Event()
_menubar: menubar.VaiceMenuBar | None = None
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


def _has_speech(audio: np.ndarray | None) -> bool:
    """Cheap energy gate: True if the clip is loud enough to plausibly contain
    speech. Lets us skip the LLM entirely on empty/near-silent presses. The
    capture is mono float32 in [-1, 1] (see _start_recording); SILENCE_DBFS is a
    tunable threshold."""
    if audio is None or audio.size < SAMPLE_RATE // 20:  # < ~50 ms ⇒ nothing
        return False
    rms = float(np.sqrt(np.mean(np.square(audio))))
    dbfs = 20.0 * np.log10(max(rms, 1e-10))
    print(f"[vad] level {dbfs:.1f} dBFS (gate {SILENCE_DBFS})", flush=True)
    return dbfs > SILENCE_DBFS


def _parse_command(text: str) -> str | None:
    """If `text` starts with the trigger word, return the instruction after it
    (None otherwise). Tolerates the punctuation the transcriber tends to add,
    e.g. 'Command, write…' / 'Command: …'."""
    stripped = text.lstrip()
    if not stripped.lower().startswith(COMMAND_TRIGGER):
        return None
    rest = stripped[len(COMMAND_TRIGGER):].lstrip(" ,.:;-—\t")
    return rest or None


def _run_generate(prompt_text: str, audio: list[np.ndarray] | None, max_tokens: int) -> str:
    """One mlx_vlm generation. With `audio` it's the audio→text dictation pass;
    with `audio=None` it's a text-only pass (command mode). MUST run on the
    inference thread — see _transcribe_and_paste."""
    prompt = apply_chat_template(
        PROCESSOR,
        MODEL.config,
        prompt_text,
        num_audios=1 if audio else 0,
    )
    result = generate(
        model=MODEL,
        processor=PROCESSOR,
        prompt=prompt,
        **({"audio": audio} if audio else {}),
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=0.95,
        top_k=64,
    )
    # mlx_vlm.generate() returns a GenerationResult; the text is .text.
    return (getattr(result, "text", result) or "").strip()


def _transcribe_and_paste(audio: np.ndarray) -> None:
    """Run mlx_vlm inference on captured audio, paste the result.

    MUST be called on the inference thread (the one that imported mlx_vlm and
    loaded the model). mlx_vlm binds a per-thread GPU stream at import time and
    generate() asserts that stream exists on the calling thread; running it on
    any other thread raises:
        RuntimeError: There is no Stream(gpu, 1) in current thread.
    The caller (_bootstrap_worker's inference loop) holds _worker_busy for us.
    """
    global MODEL, PROCESSOR

    if MODEL is None or PROCESSOR is None:
        print("[err] model not loaded yet", file=sys.stderr)
        if _menubar:
            _menubar.set_idle()
        return
    if _menubar:
        _menubar.set_transcribing()
    try:
        duration = len(audio) / SAMPLE_RATE
        print(f"[rec] {duration:.1f}s captured, transcribing…", flush=True)

        # Pass 1 — audio → cleaned transcript. The raw capture is passed
        # in-memory: mlx_vlm.load_audio() accepts an np.ndarray (float32, mono)
        # directly but does NOT resample, so it must already be at the model's
        # feature-extractor rate. Our capture is 16 kHz mono (see
        # _start_recording), matching Gemma's audio encoder.
        t0 = time.perf_counter()
        try:
            transcript = _run_generate(config.get_prompt(), [audio], 512)
        except Exception as e:
            print(f"[err] transcription failed: {e}", file=sys.stderr)
            traceback.print_exc()
            return
        print(f"[done] {time.perf_counter() - t0:.2f}s\n\n{transcript}\n", flush=True)

        # Command mode — if the transcript opens with the trigger word, run a
        # second, text-only pass that turns the instruction into a snippet, and
        # paste that instead of the literal transcript.
        command = _parse_command(transcript)
        if command is not None:
            if _menubar:
                _menubar.set_command()
            print(f"[cmd] {command}", flush=True)
            t1 = time.perf_counter()
            try:
                command_prompt = f"{config.get_command_prompt()}\n\n{command}"
                snippet = _run_generate(command_prompt, None, 1024)
            except Exception as e:
                print(f"[err] command generation failed: {e}", file=sys.stderr)
                traceback.print_exc()
                return
            print(f"[cmd done] {time.perf_counter() - t1:.2f}s\n\n{snippet}\n", flush=True)
            _paste_at_cursor(snippet)
        else:
            _paste_at_cursor(transcript)
    finally:
        if _menubar:
            _menubar.set_idle()


def on_press(key: keyboard.Key) -> None:
    if key == PTT_KEY:
        _start_recording()


def on_release(key: keyboard.Key) -> bool | None:
    if key == PTT_KEY:
        audio = _stop_recording()
        # Energy gate: skip the LLM entirely when nothing was said.
        if audio is not None and not _has_speech(audio):
            print("[vad] no speech detected; skipping LLM", flush=True)
            if _menubar:
                _menubar.set_no_speech()
            return
        if _menubar:
            _menubar.set_idle()
        if audio is not None:
            # Hand off to the inference thread rather than spawning one per
            # capture: generate() must run on the thread that imported mlx_vlm.
            # _worker_busy gates overlapping captures and is released by the
            # inference loop once this job finishes.
            if _worker_busy.acquire(blocking=False):
                _job_q.put(audio)
            else:
                print("[busy] already transcribing; dropping this capture", file=sys.stderr)
    elif key == keyboard.Key.esc:
        _quit_event.set()  # menubar timer picks this up and quits the run loop
        return False  # also stops the listener thread


def _bootstrap_worker() -> None:
    """Runs in a daemon thread so the menu-bar UI can appear immediately.

    This thread owns the entire mlx_vlm lifecycle: it performs the *first*
    import of mlx_vlm (inside runtime.load_model), loads the model, and then
    serves every generate() call from _job_q. mlx_vlm binds a GPU stream to
    whichever thread imports it, and generate() must run on that thread — so all
    inference is funnelled here instead of onto per-capture worker threads.
    """
    global MODEL, PROCESSOR, _listener, generate, apply_chat_template
    try:
        MODEL, PROCESSOR = runtime.load_model(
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

    # Safe now: mlx_vlm was first imported above (on THIS thread) by load_model,
    # so its per-thread GPU stream is bound here — where generate() will run.
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    _listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    _listener.start()
    if _menubar:
        _menubar.set_idle()
    print(
        "Ready. Hold RIGHT OPTION to dictate (max 30s). "
        "Use the menu bar Quit (or ESC) to exit.",
        flush=True,
    )

    # Inference loop — every generate() runs on this thread. _worker_busy is
    # acquired by on_release (the producer) and released here once done.
    while not _quit_event.is_set():
        try:
            audio = _job_q.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            _transcribe_and_paste(audio)
        finally:
            _worker_busy.release()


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


if __name__ == "__main__":
    main()
