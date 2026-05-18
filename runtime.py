"""First-run bootstrap: download llama-server + Gemma 4 GGUFs, manage server lifecycle."""

from __future__ import annotations

import atexit
import os
import platform
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable

# Force the legacy single-connection HTTP path. xet's adaptive concurrency
# controller has been observed to stall on this network (both low and high RTT):
# it ramps to 100+ sub-connections but per-conn throughput collapses and the
# .incomplete file stops growing. Single-conn delivers full per-connection
# bandwidth from the CDN — empirically faster end-to-end here.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import httpx
from huggingface_hub import hf_hub_download

import paths

LLAMA_BUILD = "b9190"
LLAMA_REPO = "ggml-org/llama.cpp"

MODEL_REPO = "unsloth/gemma-4-E2B-it-GGUF"
MODEL_FILE = "gemma-4-E2B-it-Q6_K.gguf"
MMPROJ_FILE = "mmproj-BF16.gguf"

BIN_ROOT = paths.BIN_ROOT
BIN_DIR = BIN_ROOT / f"llama-{LLAMA_BUILD}"
MODELS_DIR = paths.MODELS_DIR
SERVER_LOG = paths.LOG_DIR / "server.log"

_HEALTH_TIMEOUT_S = 60.0
_HEALTH_POLL_S = 0.2
_STOP_TIMEOUT_S = 5.0


def _check_platform() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        sys.exit(
            f"[error] unsupported platform: {sys.platform}/{platform.machine()}. "
            "PoC bootstrap supports macOS arm64 only."
        )


def _binary_url() -> str:
    return (
        f"https://github.com/{LLAMA_REPO}/releases/download/"
        f"{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-macos-arm64.tar.gz"
    )


def _find_server_binary(root: Path) -> Path | None:
    if not root.exists():
        return None
    for p in root.rglob("llama-server"):
        if p.is_file():
            return p
    return None


def ensure_binary() -> Path:
    """Download + extract the llama-server release if missing. Returns absolute binary path."""
    existing = _find_server_binary(BIN_DIR)
    if existing:
        return existing

    BIN_ROOT.mkdir(parents=True, exist_ok=True)
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    url = _binary_url()
    print(f"[bootstrap] downloading llama-server {LLAMA_BUILD} ({url})…", flush=True)

    tmp_tar = BIN_ROOT / f"llama-{LLAMA_BUILD}.tar.gz"
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(tmp_tar, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1 << 16):
                f.write(chunk)

    with tarfile.open(tmp_tar, "r:gz") as tar:
        tar.extractall(BIN_DIR)
    tmp_tar.unlink(missing_ok=True)

    # Strip macOS Gatekeeper quarantine attribute so first launch isn't blocked.
    subprocess.run(
        ["xattr", "-dr", "com.apple.quarantine", str(BIN_DIR)],
        check=False,
        stderr=subprocess.DEVNULL,
    )

    binary = _find_server_binary(BIN_DIR)
    if binary is None:
        sys.exit(f"[error] llama-server binary not found inside extracted tarball at {BIN_DIR}")
    binary.chmod(binary.stat().st_mode | 0o111)
    return binary


def ensure_models() -> tuple[Path, Path]:
    """Download Gemma 4 E2B + mmproj GGUFs if missing. Returns (model, mmproj) paths."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for fname in (MODEL_FILE, MMPROJ_FILE):
        local = MODELS_DIR / fname
        if local.exists():
            out.append(local)
            continue
        print(f"[bootstrap] downloading {fname} from {MODEL_REPO}…", flush=True)
        downloaded = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=fname,
            local_dir=str(MODELS_DIR),
        )
        out.append(Path(downloaded))
    return out[0], out[1]


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(binary: Path, model: Path, mmproj: Path, port: int) -> subprocess.Popen:
    """Spawn llama-server on the given port; block until /health reports ready."""
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(SERVER_LOG, "ab", buffering=0)
    cmd = [
        str(binary),
        "-m", str(model),
        "--mmproj", str(mmproj),
        "-ngl", "99",
        "-c", "4096",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"[bootstrap] starting llama-server on :{port} (log → {SERVER_LOG})…", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(binary.parent),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )

    deadline = time.monotonic() + _HEALTH_TIMEOUT_S
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            sys.exit(
                f"[error] llama-server exited with code {proc.returncode} before becoming ready. "
                f"See {SERVER_LOG} for details."
            )
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                print("[bootstrap] server ready", flush=True)
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(_HEALTH_POLL_S)

    stop_server(proc)
    sys.exit(f"[error] llama-server did not report healthy within {_HEALTH_TIMEOUT_S:.0f}s")


def stop_server(proc: subprocess.Popen | None) -> None:
    """SIGTERM → wait → SIGKILL fallback. Idempotent / safe to double-call."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    except ProcessLookupError:
        pass


def bootstrap(
    progress: Callable[[str], None] | None = None,
) -> tuple[subprocess.Popen, str]:
    """Full first-run setup + server start. Returns (proc, base_url) and wires cleanup.

    `progress`, if given, is called with a short human-readable status string at
    each phase boundary — useful for driving a menu-bar or notification UI.
    """
    def _note(msg: str) -> None:
        if progress is not None:
            try:
                progress(msg)
            except Exception:
                pass

    _check_platform()
    _note("Preparing llama-server…")
    binary = ensure_binary()
    _note("Downloading Gemma 4 model (≈5.5 GB on first run)…")
    model, mmproj = ensure_models()
    _note("Starting llama-server…")
    port = pick_free_port()
    proc = start_server(binary, model, mmproj, port)

    # Register cleanup at process exit. We deliberately skip signal handlers
    # here because this function now runs on a worker thread (signal.signal is
    # main-thread-only). atexit covers normal exit, NSApp.terminate, ESC, and
    # Ctrl-C — anything we'd want here.
    atexit.register(stop_server, proc)

    return proc, f"http://127.0.0.1:{port}"
