#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Builds VisualDeck.app on a Mac. Written without a Mac and NOT yet run; VisualDeck does
# not run on macOS until its output window has its own process (README.md here).
#   tools/macos/build_macos.sh
#   VD_MAC_IDENTITY="Developer ID Application: <name> (<team>)" VD_NOTARY_PROFILE=<notarytool profile> \
#       tools/macos/build_macos.sh          # also signs, notarizes and staples
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python3.12}"
WORK="$ROOT/build/macos"; DIST="$ROOT/dist"; VENV="$ROOT/build/macos-venv"
mkdir -p "$WORK" "$DIST"
[[ -x "$VENV/bin/python" ]] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q -r "$ROOT/requirements.txt" "pyinstaller==6.11.1"
VERSION="$("$VENV/bin/python" -c "import sys; sys.path.insert(0, '$ROOT/src'); import version; print(version.LABEL)")"
export VD_VERSION="${VERSION#v}"
"$VENV/bin/python" -m PyInstaller --noconfirm --clean --distpath "$WORK/dist" --workpath "$WORK/pyinstaller" \
    "$ROOT/tools/macos/VisualDeck-macos.spec"
APP="$WORK/dist/VisualDeck.app"
"$APP/Contents/MacOS/VisualDeck" --self-test "$WORK/selftest.json"
ZIP="$DIST/VisualDeck-$VD_VERSION-macos.zip"
if [[ -n "${VD_MAC_IDENTITY:-}" ]]; then
    codesign --force --deep --options runtime --timestamp --entitlements "$ROOT/tools/macos/entitlements.plist" \
        --sign "$VD_MAC_IDENTITY" "$APP"
    codesign --verify --deep --strict "$APP"
    if [[ -n "${VD_NOTARY_PROFILE:-}" ]]; then
        ditto -c -k --keepParent "$APP" "$WORK/notarize.zip"
        xcrun notarytool submit "$WORK/notarize.zip" --keychain-profile "$VD_NOTARY_PROFILE" --wait
        xcrun stapler staple "$APP"
    fi
fi
ditto -c -k --keepParent "$APP" "$ZIP"
echo "Built $ZIP"
