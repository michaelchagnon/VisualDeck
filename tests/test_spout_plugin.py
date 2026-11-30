# SPDX-License-Identifier: MPL-2.0
"""plugins/spout against a stand-in for the SpoutGL package (the real one is Windows-only)."""
import importlib.util
import os
import sys
import types

import numpy as np
import pytest

import plugins

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeReceiver:
    senders = {"Resolume (Main)": (4, 2)}
    frame_count = True

    def __init__(self):
        self.name, self.gl, self.calls, self.new = None, False, 0, True
        self.last_size = None

    def createOpenGL(self):
        self.gl = True

    def closeOpenGL(self):
        self.gl = False

    def setReceiverName(self, n):
        self.name = n

    def receiveImage(self, buf, fmt, invert, fbo):
        assert self.gl and fmt == 0x1908 and invert is False
        self.calls += 1
        w, h = self.senders.get(self.name or "Resolume (Main)", (0, 0))
        self._updated = self.last_size != (w, h)
        self.last_size = (w, h)
        if buf is not None:
            buf[:] = np.tile(np.array([9, 8, 7, 6], np.uint8), w * h)
        return w > 0

    def isUpdated(self):
        return self._updated

    def getSenderWidth(self):
        return self.last_size[0]

    def getSenderHeight(self):
        return self.last_size[1]

    def isFrameCountEnabled(self):
        return self.frame_count

    def isFrameNew(self):
        n, self.new = self.new, not self.new
        return n

    def releaseReceiver(self):
        pass

    def getSenderList(self):
        return list(self.senders)


class FakeSender:
    sent = []

    def __init__(self):
        self.gl = False

    def createOpenGL(self):
        self.gl = True

    def closeOpenGL(self):
        self.gl = False

    def setSenderName(self, n):
        self.name = n

    def sendImage(self, buf, w, h, fmt, invert, fbo):
        assert self.gl and buf.flags["C_CONTIGUOUS"]
        FakeSender.sent.append((self.name, w, h, fmt, invert, bytes(buf[0, 0])))
        return True

    def setFrameSync(self, n):
        pass

    def releaseSender(self):
        pass


@pytest.fixture
def spout(monkeypatch):
    fake = types.SimpleNamespace(SpoutReceiver=FakeReceiver, SpoutSender=FakeSender)
    monkeypatch.setitem(sys.modules, "SpoutGL", fake)
    spec = importlib.util.spec_from_file_location("vd_spout_test", os.path.join(ROOT, "plugins", "spout", "spout",
                                                                                "__init__.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    FakeSender.sent = []
    return mod


def test_manifest_is_windows_only():
    mgr = plugins.PluginManager(dirs=[os.path.join(ROOT, "plugins")]).load_all()
    p = mgr.plugins["org.visualdeck.spout"]
    assert p.state == ("loaded" if sys.platform == "win32" else "other platform"), p.message


def test_receive(spout):
    src = spout.SpoutSource("spout://Resolume%20(Main)")
    src.open()
    assert src._rx.name == "Resolume (Main)"
    assert src.read() is None                         # first: the sender's size is learned
    a = src.read()
    assert a.shape == (2, 4, 4) and tuple(a[1, 3]) == (9, 8, 7, 6)
    assert src.read() is None                         # same frame again (frame counter): nothing new
    src.close()
    assert src._rx is None


def test_send(spout):
    out = spout.SpoutOutput({"name": "VD main", "flip": True})
    out.open(64, 36, 60)
    f = np.zeros((36, 64, 4), np.uint8)
    f[0, 0] = (1, 2, 3, 4)
    out.send(f, 0.0)
    assert FakeSender.sent == [("VD main", 64, 36, 0x1908, True, bytes([1, 2, 3, 4]))]
    out.close()


def test_discover_and_urls(spout):
    api_calls = {}

    class Api:
        log = types.SimpleNamespace(warning=print)

        def add_source(self, scheme, factory, label, discover=None, help=""):
            api_calls["discover"] = discover

        def add_output(self, *a, **k):
            pass
    spout.register(Api())
    assert api_calls["discover"]() == [("spout://Resolume (Main)", "Resolume (Main)")]
    assert spout.name_from("spout://") == ""
