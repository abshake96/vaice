"""First-run bootstrap: download Gemma 4 E4B QAT 4-bit MLX model, manage lifecycle.

No external server — inference runs in-process via mlx-vlm on Apple Silicon Metal.
"""

from __future__ import annotations

import platform
import sys
import time
from typing import Callable

# Force the legacy single-connection HTTP path. xet's adaptive concurrency
# controller has been observed to stall on this network (both low and high RTT):
# it ramps to 100+ sub-connections but per-conn throughput collapses and the
# .incomplete file stops growing. Single-conn delivers full per-connection
# bandwidth from the CDN — empirically faster end-to-end here.
os_env_hf = "HF_HUB_DISABLE_XET"
import os
os.environ.setdefault(os_env_hf, "1")

# Point HF Hub cache to our managed models dir so first-run downloads land
# in a known spot and are reused across launches.
import paths
os.environ.setdefault("HF_HUB_CACHE", str(paths.MODELS_DIR))

MODEL_ID = "mlx-community/gemma-4-E4B-it-qat-4bit"


def _check_platform() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        sys.exit(
            f"[error] unsupported platform: {sys.platform}/{platform.machine()}. "
            "Vaice requires macOS arm64 (Apple Silicon) for MLX Metal acceleration."
        )


def load_model(
    progress: Callable[[str], None] | None = None,
) -> tuple:
    """Download (if needed) and load the Gemma 4 E4B QAT 4-bit model.

    Returns ``(model, processor)`` from ``mlx_vlm.load()``.

    The model is cached in ``HF_HUB_CACHE`` (→ ``MODELS_DIR``) after first
    download, so subsequent launches skip the network entirely.

    Imports mlx_vlm lazily, on purpose: mlx_vlm binds a per-thread GPU stream at
    import time, and generate() must later run on this same thread. Keeping the
    import here ensures it happens on the dedicated inference thread rather than
    on the main thread at process startup.
    """
    import mlx_vlm

    def _note(msg: str) -> None:
        if progress is not None:
            try:
                progress(msg)
            except Exception:
                pass
        print(f"[bootstrap] {msg}", flush=True)

    _check_platform()

    # Ensure the models dir exists so HF Hub has somewhere to cache.
    paths.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    _note(f"Loading model {MODEL_ID}…")
    t0 = time.perf_counter()
    try:
        model, processor = mlx_vlm.load(MODEL_ID)
    except Exception as e:
        elapsed = time.perf_counter() - t0
        sys.exit(
            f"[error] failed to load model after {elapsed:.0f}s: {e}\n"
            f"Check your internet connection and disk space (~2 GB needed)."
        )

    elapsed = time.perf_counter() - t0
    _note(f"Model loaded in {elapsed:.1f}s")
    return model, processor
