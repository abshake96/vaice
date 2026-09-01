"""Voice dictation PoC: hold Right Option → speak → release → cleaned transcript pasted at cursor.

The menu-bar UI comes up immediately; a worker thread checks the OMLX server and
then serves every dictation. Inference is served by a local OMLX server over HTTP
(see omlx.py) — Parakeet for transcription, a chat LLM for cleanup. Logs go to
~/Library/Logs/Vaice/app.log when bundled.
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

import config
import context
import menubar
import omlx
import paths

SAMPLE_RATE = 16_000
MAX_SECONDS = 30  # cap push-to-talk captures (Parakeet itself handles long audio)
PTT_KEY = keyboard.Key.alt_r
_KEYUP_SETTLE_S = 0.08
_PASTE_SETTLE_S = 0.15
SILENCE_DBFS = -45.0  # full-clip RMS below this ⇒ treat as no speech, skip the LLM
COMMAND_TRIGGER = "command"  # transcripts starting with this enter command mode

_audio_q: queue.Queue[np.ndarray] = queue.Queue()
_job_q: queue.Queue[np.ndarray] = queue.Queue()  # captures handed to the worker thread
_stream: sd.InputStream | None = None
_recording = False
_controller = keyboard.Controller()
_worker_busy = threading.Lock()
_quit_event = threading.Event()
_menubar: menubar.VaiceMenuBar | None = None
_listener: keyboard.Listener | None = None
# Accessibility context snapshot, taken at key-down (see _start_recording) so it
# reflects the field the user was focused on BEFORE releasing the hotkey, and
# consumed by _transcribe_and_paste. None when capture is disabled/unavailable.
_pending_context: dict | None = None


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
    global _stream, _recording, _pending_context
    if _recording:
        return
    if _worker_busy.locked():
        print("[busy] previous transcription still running; ignoring press", file=sys.stderr)
        return
    _recording = True
    # Snapshot the focused app/field NOW — at key-down, while it's still the true
    # dictation target — overlapping with recording. AX reads are quick; this
    # runs on the pynput listener thread. capture_context never raises.
    _pending_context = (
        context.capture_context(include_field_text=True)
        if config.context_enabled()
        else None
    )
    if _pending_context:
        print(
            f"[ctx] {_pending_context.get('app', '?')} / "
            f"{_pending_context.get('field_role') or 'no-field'} / "
            f"{'secure' if _pending_context.get('secure') else str(len(_pending_context.get('field_text', '')))+' chars'}",
            flush=True,
        )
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


def _transcribe_and_paste(audio: np.ndarray) -> None:
    """Two-pass dictation over the OMLX server, then paste the result.

    Pass 1 (Parakeet ASR) → raw transcript; Pass 2 (chat LLM) → cleaned text.
    Command mode runs a single chat pass instead of the cleanup. Called on the
    worker thread, which holds _worker_busy for us. HTTP has no thread affinity,
    so unlike the old in-process backend there is no GPU-stream constraint here.
    """
    if _menubar:
        _menubar.set_transcribing()
    try:
        duration = len(audio) / SAMPLE_RATE
        print(f"[rec] {duration:.1f}s captured, transcribing…", flush=True)

        # Build the shared context preamble once: personal/vocab info (always
        # injected when set) + the AX snapshot taken at key-down. Parakeet takes
        # no prompt, so this feeds the CHAT passes only (cleanup + command); the
        # vocabulary still fixes ASR misspellings during the cleanup pass.
        preamble = "\n\n".join(filter(None, [
            config.get_personal_context_block(),
            context.format_block(_pending_context),
        ]))
        # Full context dump for debugging. NOTE: this prints personal info and
        # captured field text verbatim to app.log — intentional debug aid, not
        # privacy-safe. The [ctx] summary line at key-down stays concise.
        if preamble:
            print(f"[ctx full] injected context preamble:\n{preamble}\n", flush=True)
        else:
            print("[ctx full] no context preamble (empty)", flush=True)

        # Pass 1 — audio → RAW transcript via the ASR model. The in-memory 16 kHz
        # mono float32 capture is WAV-encoded and uploaded (see omlx.transcribe).
        t0 = time.perf_counter()
        try:
            raw = omlx.transcribe(audio, SAMPLE_RATE)
        except Exception as e:
            print(f"[err] transcription failed: {e}", file=sys.stderr)
            traceback.print_exc()
            if _menubar:
                _menubar.set_error("OMLX transcription failed")
            return
        print(f"[raw] {time.perf_counter() - t0:.2f}s\n\n{raw}\n", flush=True)
        if not raw:
            print("[raw] empty transcript; nothing to paste", flush=True)
            return

        # Command mode — detected on the RAW transcript so the trigger word and
        # instruction reach the command pass faithfully. Run a chat pass that
        # turns the instruction into a snippet, paste that, and SKIP the cleanup.
        command = _parse_command(raw)
        if command is not None:
            if _menubar:
                _menubar.set_command()
            print(f"[cmd] {command}", flush=True)
            t1 = time.perf_counter()
            try:
                command_prompt = config.get_command_prompt()
                if preamble:
                    command_prompt = f"{command_prompt}\n\n{preamble}"
                command_prompt = f"{command_prompt}\n\n{command}"
                snippet = omlx.chat(command_prompt, 1024)
            except Exception as e:
                print(f"[err] command generation failed: {e}", file=sys.stderr)
                traceback.print_exc()
                if _menubar:
                    _menubar.set_error("OMLX command failed")
                return
            print(f"[cmd done] {time.perf_counter() - t1:.2f}s\n\n{snippet}\n", flush=True)
            _paste_at_cursor(snippet)
        else:
            # Pass 2 — text → cleaned transcript via the chat model. The raw
            # transcript is appended as a final few-shot turn (`Raw: "…"\nCleaned:`)
            # so the model continues the example pattern, which is what reliably
            # gets it to dedupe restarts and drop fillers.
            t2 = time.perf_counter()
            try:
                cleanup_prompt = config.get_prompt()
                if preamble:
                    cleanup_prompt = f"{cleanup_prompt}\n\n{preamble}"
                cleanup_prompt = f'{cleanup_prompt}\n\nRaw: "{raw}"\nCleaned:'
                cleaned = omlx.chat(cleanup_prompt, 512)
            except Exception as e:
                print(f"[err] cleanup failed: {e}", file=sys.stderr)
                traceback.print_exc()
                # Fall back to the raw transcript rather than dropping the dictation.
                cleaned = raw
            # Guard against a degenerate cleanup (empty/refusal) eating the text.
            if not cleaned:
                cleaned = raw
            print(f"[clean] {time.perf_counter() - t2:.2f}s\n\n{cleaned}\n", flush=True)
            _paste_at_cursor(cleaned)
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
            # Hand off to the single worker thread so captures stay ordered and
            # don't fire concurrent HTTP calls. _worker_busy gates overlapping
            # captures and is released by the worker loop once this job finishes.
            if _worker_busy.acquire(blocking=False):
                _job_q.put(audio)
            else:
                print("[busy] already transcribing; dropping this capture", file=sys.stderr)
    # NOTE: ESC is intentionally NOT a quit hotkey. The listener is global, so a
    # stray ESC anywhere would kill the app mid-work. Quit via the menu bar only.


def _bootstrap_worker() -> None:
    """Runs in a daemon thread so the menu-bar UI can appear immediately.

    With the OMLX backend there is no in-process model to load: this thread does
    a quick reachability check, starts the keyboard listener, then serves every
    capture from _job_q over HTTP. The listener still lives here so dictation
    only arms once we've reported the server's status.
    """
    global _listener
    if _menubar:
        _menubar.set_status(f"Checking OMLX at {config.OMLX_BASE_URL}…")
    ok, reason = omlx.check()
    if ok:
        if _menubar:
            _menubar.set_idle()
        print(f"[omlx] reachable at {config.OMLX_BASE_URL}", flush=True)
    else:
        # Non-fatal: arm anyway so a later capture retries — the cause may be
        # fixed after launch. _transcribe_and_paste surfaces per-request failures.
        if _menubar:
            _menubar.set_error(f"OMLX: {reason}")
        print(f"[omlx] NOT ready at {config.OMLX_BASE_URL}: {reason}", file=sys.stderr, flush=True)

    _listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    _listener.start()
    print(
        "Ready. Hold RIGHT OPTION to dictate (max 30s). "
        "Use the menu bar Quit to exit.",
        flush=True,
    )

    # Job loop — each capture is served over HTTP on this thread. _worker_busy is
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
