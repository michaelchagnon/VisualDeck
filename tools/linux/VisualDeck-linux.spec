# SPDX-License-Identifier: MPL-2.0
# PyInstaller spec for the Linux build: one folder with the VisualDeck program, which
# build_linux.sh then packs as a .tar.gz and, where appimagetool may run, as an AppImage.
# -*- mode: python -*-
import glob
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, "..", ".."))      # noqa: F821 - SPECPATH is set by PyInstaller
SRC = os.path.join(ROOT, "src")

ours = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, "*.py")))
ours += ["utils." + os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, "utils", "*.py"))
         if not p.endswith("__init__.py")]
hidden = ours + collect_submodules("OpenGL.platform") + collect_submodules("OpenGL.arrays")
try:
    hidden += collect_submodules("OpenGL_accelerate")
except Exception:  # noqa: BLE001 - the accelerator is optional
    pass
hidden += ["PIL._tkinter_finder", "PIL.ImageTk", "pygame._sdl2.audio", "pygame._sdl2.sdl2", "rtmidi", "pythonosc.dispatcher", "pythonosc.osc_server",
           "pythonosc.udp_client", "cramjam"]
# Standard-library modules plugins commonly need (docs/PLUGINS.md).
hidden += ["asyncio", "base64", "concurrent.futures", "csv", "ctypes", "dataclasses", "hashlib", "hmac",
           "http.client", "http.server", "ipaddress", "secrets", "selectors", "socket", "socketserver", "ssl",
           "struct", "urllib.parse", "urllib.request", "uuid", "xml.etree.ElementTree", "zipfile"]

datas = [
    (os.path.join(SRC, "effects", "*.fs"), "effects"),
    (os.path.join(SRC, "visualdeck.ico"), "src"),
    (os.path.join(SRC, "splash.png"), "src"),
]
for path in glob.glob(os.path.join(ROOT, "plugins", "**", "*"), recursive=True):
    if os.path.isfile(path) and "__pycache__" not in path:
        datas.append((path, os.path.dirname(os.path.relpath(path, ROOT))))

a = Analysis(  # noqa: F821
    [os.path.join(SRC, "app.py")],
    pathex=[SRC],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    excludes=["pytest", "_pytest", "playwright", "IPython", "matplotlib", "win32api", "win32process", "win32con",
              "SpoutGL"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="visualdeck",
    console=True,
    upx=False,
    strip=False,
)
coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name="VisualDeck",
)
