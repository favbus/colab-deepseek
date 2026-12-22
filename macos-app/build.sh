#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_NAME="Colab LLM"
APP_BUNDLE="/Applications/${APP_NAME}.app"
BIN_PATH="${APP_BUNDLE}/Contents/MacOS/ColabLLM"

pkill -x ColabLLM 2>/dev/null || true
rm -rf "$APP_BUNDLE"
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"

swiftc -O \
    -parse-as-library \
    -framework Cocoa \
    -framework SwiftUI \
    -o "$BIN_PATH" \
    "${SCRIPT_DIR}/ColabLLMApp.swift"

cat > "${APP_BUNDLE}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>ColabLLM</string>
    <key>CFBundleIdentifier</key>
    <string>com.favbus.colab-llm</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>ColabLLMRepoPath</key>
    <string>${REPO_DIR}</string>
</dict>
</plist>
EOF

codesign --force --deep --sign - "$APP_BUNDLE" >/dev/null 2>&1 || true
defaults read com.favbus.colab-llm "NSStatusItem Preferred Position Item-0" >/dev/null 2>&1 || \
    defaults write com.favbus.colab-llm "NSStatusItem Preferred Position Item-0" -float 350
echo "✓ built ${APP_BUNDLE}"
