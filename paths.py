"""Bundle-aware path resolution.

In dev (`uv run main.py`), everything lives under `poc/`.
In an .app bundle (Nuitka --macos-create-app-bundle), runtime data must live in
the standard macOS Application Support / Logs locations because the bundle
itself is read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path

# A reliable bundle-detection heuristic: the entrypoint binary's path lives
# inside `.app/Contents/MacOS/` when launched from a Nuitka/py2app/PyInstaller
# bundle, and inside `.venv/bin/` (or similar) in dev.
IS_BUNDLE = ".app/Contents/" in str(Path(sys.executable).resolve())

APP_NAME = "Vaice"

if IS_BUNDLE:
    _APP_SUPPORT = Path.home() / "Library" / "Application Support" / APP_NAME
    BIN_ROOT = _APP_SUPPORT / "bin"
    MODELS_DIR = _APP_SUPPORT / "models"
    CONFIG_DIR = _APP_SUPPORT / "config"
    LOG_DIR = Path.home() / "Library" / "Logs" / APP_NAME
else:
    _POC_DIR = Path(__file__).resolve().parent
    BIN_ROOT = _POC_DIR / ".bin"
    MODELS_DIR = _POC_DIR / "models"
    CONFIG_DIR = _POC_DIR / ".config"
    LOG_DIR = _POC_DIR / ".bin"


def ensure_dirs() -> None:
    """Create all writable runtime directories if missing. Safe to call repeatedly."""
    for d in (BIN_ROOT, MODELS_DIR, CONFIG_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
