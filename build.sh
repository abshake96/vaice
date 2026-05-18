#!/usr/bin/env bash
# Build Vaice.app via Nuitka (macOS arm64, accessory / menu-bar app).
# Models + llama-server binary are downloaded by the app on first launch into
# ~/Library/Application Support/Vaice — they are NOT bundled.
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
    --macos-app-mode=background \
    --macos-app-name="$APP_NAME" \
    --macos-app-version="$APP_VERSION" \
    --macos-app-protected-resource=NSMicrophoneUsageDescription:"$APP_NAME needs the microphone to record dictation." \
    --macos-app-protected-resource=NSAppleEventsUsageDescription:"$APP_NAME uses Apple Events to paste the transcript into the focused app." \
    --include-package=rumps \
    --include-package=pynput \
    --include-package=sounddevice \
    --include-package=soundfile \
    --include-package=pyperclip \
    --include-package=huggingface_hub \
    --include-package=httpx \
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
# Nuitka's --macos-app-mode=background should set this but doesn't reliably as
# of 4.1, so we force it.
/usr/libexec/PlistBuddy -c "Add :LSUIElement bool true" "$INFO_PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Set :LSUIElement true" "$INFO_PLIST"
# Set a proper reverse-DNS bundle identifier — TCC keys permission grants
# (Accessibility, Input Monitoring, Microphone) to this string, so without it
# every rebuild looks like a fresh app and existing grants don't apply.
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $APP_BUNDLE_ID" "$INFO_PLIST"

# Ad-hoc sign with an explicit identifier so TCC sees a stable identity across
# rebuilds. For real distribution, replace `-` with a Developer ID.
codesign --force --deep --identifier "$APP_BUNDLE_ID" --sign - "$OUTPUT_DIR/$APP_NAME.app"

echo
echo "✅ Built $OUTPUT_DIR/$APP_NAME.app"
echo "Launch with:  open $OUTPUT_DIR/$APP_NAME.app"
echo "Runtime data: ~/Library/Application Support/$APP_NAME/"
echo "Logs:         ~/Library/Logs/$APP_NAME/server.log"
