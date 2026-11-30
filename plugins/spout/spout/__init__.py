# SPDX-License-Identifier: MPL-2.0
"""Spout in and out for VisualDeck on Windows (plugin API 1.0), through SpoutGL
(https://pypi.org/project/SpoutGL/, BSD-3-Clause; Spout itself is BSD-2-Clause).

- A live source `spout://<sender name>` (`spout://` alone: the active sender),
  received as RGBA. Find Devices lists the senders on this computer.
- A video output "Spout": a display's picture as a Spout sender.

Spout shares textures between programs through the graphics card; SpoutGL
needs an OpenGL context on the thread that uses it, so each source and output
makes its own hidden one (createOpenGL) on its own thread.
"""
import time
import urllib.parse

import numpy as np

GL_RGBA = 0x1908
MAX_POLL_HZ = 60.0          # without Spout's frame counter: ask at most this often


def _spout():
    try:
        import SpoutGL
    except ImportError as e:
        raise RuntimeError("SpoutGL is not installed (it comes with VisualDeck's Windows build)") from e
    return SpoutGL


def url_for(name):
    return "spout://" + urllib.parse.quote(name, safe=" ()-_.")


def name_from(url):
    return urllib.parse.unquote(str(url).split("://", 1)[1]).strip("/")


class SpoutSource:
    pixel_format = "rgba"
    fps = None

    def __init__(self, url, module=None):
        self.name = name_from(url)
        self._mod = module
        self._rx = None
        self._buf = None
        self._size = None
        self._next = 0.0

    def open(self):
        mod = self._mod or _spout()
        self._rx = mod.SpoutReceiver()
        self._rx.createOpenGL()
        if self.name:
            self._rx.setReceiverName(self.name)

    def read(self):
        rx = self._rx
        ok = rx.receiveImage(self._buf, GL_RGBA, False, 0)
        if rx.isUpdated():                                   # a new sender or a new size: new buffer
            w, h = rx.getSenderWidth(), rx.getSenderHeight()
            if w <= 0 or h <= 0:
                return None
            self._size = (w, h)
            self._buf = np.zeros(h * w * 4, np.uint8)
            return None
        if not ok or self._buf is None:
            time.sleep(0.01)
            return None
        if rx.isFrameCountEnabled():
            if not rx.isFrameNew():
                time.sleep(0.002)
                return None
        else:
            now = time.monotonic()
            if now < self._next:
                time.sleep(min(0.01, self._next - now))
                return None
            self._next = now + 1.0 / MAX_POLL_HZ
        w, h = self._size
        return self._buf.reshape(h, w, 4).copy()

    def close(self):
        if self._rx is not None:
            try:
                self._rx.releaseReceiver()
            finally:
                self._rx.closeOpenGL()
                self._rx = None


class SpoutOutput:
    def __init__(self, settings, module=None):
        self.name = str(settings.get("name") or "VisualDeck").strip() or "VisualDeck"
        self.flip = bool(settings.get("flip", False))
        self._mod = module
        self._tx = None

    def open(self, width, height, fps):
        mod = self._mod or _spout()
        self._tx = mod.SpoutSender()
        self._tx.createOpenGL()
        self._tx.setSenderName(self.name)

    def send(self, frame, timestamp):
        a = np.ascontiguousarray(frame)
        h, w = a.shape[:2]
        if not self._tx.sendImage(a, w, h, GL_RGBA, self.flip, 0):
            raise RuntimeError("Spout did not take the frame")
        self._tx.setFrameSync(self.name)

    def close(self):
        if self._tx is not None:
            try:
                self._tx.releaseSender()
            finally:
                self._tx.closeOpenGL()
                self._tx = None


def register(api):
    def discover():
        try:
            mod = _spout()
        except RuntimeError as e:
            api.log.warning(f"Spout: {e}")
            return []
        rx = mod.SpoutReceiver()
        try:
            return [(url_for(n), n) for n in rx.getSenderList()]
        finally:
            rx.releaseReceiver()

    api.add_source("spout", SpoutSource, label="Spout", discover=discover,
                   help="spout://<sender name>, or spout:// for the active sender")
    api.add_output("send", SpoutOutput, label="Spout", fields=[
        {"key": "name", "label": "Sender name", "type": "text", "default": "VisualDeck",
         "help": "Receiving programs list the picture under this name."},
        {"key": "flip", "label": "Flip vertically", "type": "bool", "default": False,
         "help": "Turn this on if a receiving program shows the picture upside down."}],
        help="Shares the picture with other programs on this computer through Spout.")
