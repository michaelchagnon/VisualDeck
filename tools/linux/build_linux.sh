#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Builds VisualDeck for Linux (x86_64): a folder made by PyInstaller, checked with
# `visualdeck --self-test`, packed as VisualDeck-<version>-linux-x86_64.tar.gz and,
# when appimagetool is given, as VisualDeck-<version>-x86_64.AppImage.
#
#   tools/linux/build_linux.sh [--appimagetool /path/to/appimagetool-x86_64.AppImage]
#
# Needs Python 3.12 (python3.12 on the PATH, or PYTHON=...). Uses its own environment in
# build/linux-venv; the development .venv is not touched. Writes build/ and dist/ in the
# repository. appimagetool is not downloaded here: get it from the AppImage project
# (github.com/AppImage/appimagetool, release 1.9.0 or later) and pass its path.
# The PyAV wheel's FFmpeg includes the GPL encoders x264 and x265: see
# docs/LICENSING_AND_EDITIONS.md before distributing a Linux build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python3.12}"
TOOL=""
if [[ "${1:-}" == "--appimagetool" ]]; then TOOL="$2"; fi
WORK="$ROOT/build/linux"; DIST="$ROOT/dist"; VENV="$ROOT/build/linux-venv"
mkdir -p "$WORK" "$DIST"
echo "== Python environment"
[[ -x "$VENV/bin/python" ]] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --disable-pip-version-check -q -r "$ROOT/requirements.txt" "pyinstaller==6.11.1"
VERSION="$("$VENV/bin/python" -c "import sys; sys.path.insert(0, '$ROOT/src'); import version; print(version.LABEL)")"
SAFE="$(echo "$VERSION" | tr -c 'A-Za-z0-9._\n-' '_')"
echo "== PyInstaller (VisualDeck $VERSION)"
"$VENV/bin/python" -m PyInstaller --noconfirm --clean --log-level WARN --distpath "$WORK/dist" \
    --workpath "$WORK/pyinstaller" "$ROOT/tools/linux/VisualDeck-linux.spec"
OUT="$WORK/dist/VisualDeck"
echo "== Self-test"
REPORT="$WORK/selftest.json"
RUNX=()
if [[ -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null; then RUNX=(xvfb-run -a -s "-screen 0 1920x1080x24"); fi
SDL_AUDIODRIVER="${SDL_AUDIODRIVER:-dummy}" "${RUNX[@]}" "$OUT/visualdeck" --self-test "$REPORT" || {
    echo "SELF-TEST FAILED (see $REPORT)"; exit 1; }
echo "== Archive"
TAR="$DIST/VisualDeck-$SAFE-linux-x86_64.tar.gz"
tar -C "$WORK/dist" -czf "$TAR" VisualDeck
echo "Archive $TAR ($(du -h "$TAR" | cut -f1))"
if [[ -n "$TOOL" ]]; then
    echo "== AppImage"
    APPDIR="$WORK/VisualDeck.AppDir"
    rm -rf "$APPDIR"; mkdir -p "$APPDIR/usr/lib"
    cp -a "$OUT" "$APPDIR/usr/lib/visualdeck"
    cat > "$APPDIR/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/visualdeck/visualdeck" "$@"
RUN
    chmod +x "$APPDIR/AppRun"
    cp "$ROOT/tools/linux/visualdeck.desktop" "$APPDIR/visualdeck.desktop"
    cp "$ROOT/tools/linux/visualdeck.png" "$APPDIR/visualdeck.png"
    APP="$DIST/VisualDeck-$SAFE-x86_64.AppImage"
    ARCH=x86_64 "$TOOL" --no-appstream "$APPDIR" "$APP"
    echo "AppImage $APP"
fi
echo "BUILD OK"
