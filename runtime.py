"""First-run bootstrap: download Gemma 4 E4B QAT 4-bit MLX model, manage lifecycle.

No external server — inference runs in-process via mlx-vlm on Apple Silicon Metal.
"""

from __future__ import annotations

import platform
import sys
import time
from typing import Callable

import config  # safe to import early — no dependency on the HF env vars set below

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

# Audio-capable Gemma-4 MLX models, ordered largest → smallest. Only the E2B/E4B
# variants ship the Conformer audio encoder this app needs (the 12B/26B/31B
# Gemma-4 models are vision+text only), so model choice is between these two.
# Both QAT 4-bit; they share the HF_HUB_CACHE dir so they cache side-by-side.
MODELS: dict[str, dict] = {
    "E4B": {
        "id": "mlx-community/gemma-4-E4B-it-qat-4bit",
        "min_ram_gb": 16,
        "label": "Gemma 4 E4B — higher quality (~16 GB)",
    },
    "E2B": {
        "id": "mlx-community/gemma-4-E2B-it-qat-4bit",
        "min_ram_gb": 8,
        "label": "Gemma 4 E2B — lighter (~8 GB)",
    },
}
_KEYS_LARGEST_FIRST = ("E4B", "E2B")
DEFAULT_KEY = "E4B"  # fallback if the RAM probe ever fails


def total_ram_gb() -> float:
    """Total physical RAM in GiB (pure stdlib, no psutil)."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3


def auto_select_key() -> str:
    """Largest model whose min_ram_gb fits this machine; smallest if none do."""
    try:
        ram = total_ram_gb()
    except (ValueError, OSError):
        return DEFAULT_KEY
    for key in _KEYS_LARGEST_FIRST:
        if ram >= MODELS[key]["min_ram_gb"]:
            return key
    return _KEYS_LARGEST_FIRST[-1]


def resolve_model_key() -> str:
    """Manual override (config) wins if it names a known model; else auto by RAM."""
    override = config.get_model()
    if override in MODELS:
        return override
    return auto_select_key()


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

    key = resolve_model_key()
    model_id = MODELS[key]["id"]
    source = "manual" if config.get_model() in MODELS else f"auto, {total_ram_gb():.0f} GB RAM"
    _note(f"Loading model {model_id} [{key}, {source}]…")
    t0 = time.perf_counter()
    try:
        model, processor = mlx_vlm.load(model_id)
    except Exception as e:
        elapsed = time.perf_counter() - t0
        sys.exit(
            f"[error] failed to load model after {elapsed:.0f}s: {e}\n"
            f"Check your internet connection and disk space (~2 GB needed)."
        )

    elapsed = time.perf_counter() - t0
    _note(f"Model loaded in {elapsed:.1f}s")
    return model, processor
