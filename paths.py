"""Bundle-aware path resolution.

In dev (`uv run main.py`), everything lives under `vaice/`.
In an .app bundle (Nuitka --macos-create-app-bundle), runtime data must live in
the standard macOS Application Support / Logs locations because the bundle
itself is read-only.

MLX model weights are cached in MODELS_DIR via HF_HUB_CACHE.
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
    MODELS_DIR = _APP_SUPPORT / "models"
    CONFIG_DIR = _APP_SUPPORT / "config"
    LOG_DIR = Path.home() / "Library" / "Logs" / APP_NAME
else:
    _POC_DIR = Path(__file__).resolve().parent
    MODELS_DIR = _POC_DIR / "models"
    CONFIG_DIR = _POC_DIR / ".config"
    LOG_DIR = _POC_DIR / ".logs"
