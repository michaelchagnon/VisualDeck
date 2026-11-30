# SPDX-License-Identifier: MPL-2.0
# PyInstaller spec for macOS: VisualDeck.app. Written without a Mac and not yet run
# (see README.md in this folder: the output window needs its own process first).
# -*- mode: python -*-
import glob
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, "..", ".."))      # noqa: F821
SRC = os.path.join(ROOT, "src")
ours = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, "*.py")))
ours += ["utils." + os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(SRC, "utils", "*.py"))
         if not p.endswith("__init__.py")]
hidden = ours + collect_submodules("OpenGL.platform") + collect_submodules("OpenGL.arrays")
hidden += ["PIL._tkinter_finder", "PIL.ImageTk", "pygame._sdl2.audio", "pygame._sdl2.sdl2", "rtmidi", "pythonosc.dispatcher", "pythonosc.osc_server",
           "pythonosc.udp_client", "cramjam"]
datas = [(os.path.join(SRC, "effects", "*.fs"), "effects"), (os.path.join(SRC, "visualdeck.ico"), "src"),
         (os.path.join(SRC, "splash.png"), "src")]
for path in glob.glob(os.path.join(ROOT, "plugins", "**", "*"), recursive=True):
    if os.path.isfile(path) and "__pycache__" not in path:
        datas.append((path, os.path.dirname(os.path.relpath(path, ROOT))))

a = Analysis([os.path.join(SRC, "app.py")], pathex=[SRC], datas=datas, hiddenimports=hidden,  # noqa: F821
             excludes=["pytest", "_pytest", "playwright", "IPython", "matplotlib", "win32api", "win32process",
                       "win32con", "SpoutGL"])
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VisualDeck", console=False, upx=False,  # noqa: F821
          codesign_identity=os.environ.get("VD_MAC_IDENTITY") or None,
          entitlements_file=os.path.join(SPECPATH, "entitlements.plist"))  # noqa: F821
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="VisualDeck")  # noqa: F821
app = BUNDLE(  # noqa: F821
    coll,
    name="VisualDeck.app",
    bundle_identifier="org.visualdeck.VisualDeck",
    info_plist={
        "CFBundleShortVersionString": os.environ.get("VD_VERSION", "1.1.0"),
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": "VisualDeck listens to an audio input for LTC timecode and for "
                                        "effects that follow the sound, when you choose one.",
        "NSCameraUsageDescription": "VisualDeck shows cameras and capture cards you add as live sources.",
        "NSLocalNetworkUsageDescription": "VisualDeck receives OSC, Art-Net and the browser remote, and talks "
                                          "to a backup machine, on your network when you turn them on.",
    },
)
