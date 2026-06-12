#!/usr/bin/env bash
# Build Vaice.app via Nuitka (macOS arm64, accessory / menu-bar app).
# The MLX model is downloaded on first launch into ~/Library/Application Support/Vaice
# — it is NOT bundled.
set -euo pipefail

cd "$(dirname "$0")"

APP_NAME="Vaice"
APP_VERSION="0.1.0"
APP_BUNDLE_ID="com.vaice.poc"
OUTPUT_DIR="dist"

# Clean prior build artifacts so stale data can't pollute a new build.
rm -rf "$OUTPUT_DIR" main.build main.dist main.app

echo "==> Building $APP_NAME.app with Nuitka (this takes ~5–15 min)…"

uv run --group dev python -m nuitka main.py \
    --standalone \
    --macos-create-app-bundle \
    --macos-app-mode=ui-element \
    --macos-app-name="$APP_NAME" \
    --macos-app-version="$APP_VERSION" \
    --macos-app-protected-resource=NSMicrophoneUsageDescription:"$APP_NAME needs the microphone to record dictation." \
    --macos-app-protected-resource=NSAppleEventsUsageDescription:"$APP_NAME uses Apple Events to paste the transcript into the focused app." \
    --include-package=rumps \
    --include-package=pynput \
    --include-package=sounddevice \
    --include-package=soundfile \
    --include-package=pyperclip \
    --include-package=mlx \
    --include-package=mlx_vlm \
    --include-package=huggingface_hub \
    --include-module=paths \
    --include-module=config \
    --include-module=menubar \
    --include-module=runtime \
    --assume-yes-for-downloads \
    --output-dir="$OUTPUT_DIR" \
    --remove-output

# Nuitka names the bundle after the entrypoint script — rename for clarity.
mv "$OUTPUT_DIR/main.app" "$OUTPUT_DIR/$APP_NAME.app"

# Patch in Info.plist keys Nuitka's whitelist doesn't accept yet but macOS
# expects for fine-grained permission prompts.
INFO_PLIST="$OUTPUT_DIR/$APP_NAME.app/Contents/Info.plist"
/usr/libexec/PlistBuddy -c \
    "Add :NSInputMonitoringUsageDescription string '$APP_NAME needs input monitoring to detect the Right-Option push-to-talk key.'" \
    "$INFO_PLIST"
# LSUIElement=true → menu-bar-only app (no Dock icon, no app-switcher entry).
# Nuitka's --macos-app-mode=ui-element is the accessory mode (no Dock icon, but
# can still open the prompt-editor/alert windows), but it doesn't reliably set
# LSUIElement as of 4.1, so we force it here.
/usr/libexec/PlistBuddy -c "Add :LSUIElement bool true" "$INFO_PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Set :LSUIElement true" "$INFO_PLIST"
# Set a proper reverse-DNS bundle identifier — TCC keys permission grants
# (Accessibility, Input Monitoring, Microphone) to this string, so without it
# every rebuild looks like a fresh app and existing grants don't apply.
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $APP_BUNDLE_ID" "$INFO_PLIST"

# mlx loads its compiled Metal shader library (mlx.metallib) at runtime from the
# directory next to libmlx.dylib. Nuitka bundles the dylib (a linked library) but
# NOT the .metallib — it's package *data*, so --include-package=mlx misses it and
# the GPU backend dies with "Failed to load the default metallib". Nuitka flattens
# libmlx.dylib into Contents/MacOS/, and mlx searches colocated, so the metallib
# must land there too.
MACOS_DIR="$OUTPUT_DIR/$APP_NAME.app/Contents/MacOS"
# mlx is a namespace package (no __init__.py → __file__ is None), so resolve its
# directory via __path__.
MLX_METALLIB=$(uv run python -c "import mlx, pathlib; print(pathlib.Path(list(mlx.__path__)[0]) / 'lib' / 'mlx.metallib')")
if [ ! -f "$MLX_METALLIB" ]; then
    echo "ERROR: mlx.metallib not found at '$MLX_METALLIB'" >&2
    exit 1
fi
cp "$MLX_METALLIB" "$MACOS_DIR/mlx.metallib"
echo "==> bundled mlx.metallib ($(du -h "$MACOS_DIR/mlx.metallib" | cut -f1))"

# Ad-hoc sign with an explicit identifier so TCC sees a stable identity across
# rebuilds. For real distribution, replace `-` with a Developer ID. Runs last so
# every post-build edit (Info.plist, metallib) is covered by the signature.
codesign --force --deep --identifier "$APP_BUNDLE_ID" --sign - "$OUTPUT_DIR/$APP_NAME.app"

echo
echo "✅ Built $OUTPUT_DIR/$APP_NAME.app"
echo "Launch with:  open $OUTPUT_DIR/$APP_NAME.app"
echo "Runtime data: ~/Library/Application Support/$APP_NAME/"
echo "Logs:         ~/Library/Logs/$APP_NAME/app.log"
