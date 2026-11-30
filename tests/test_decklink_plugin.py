# SPDX-License-Identifier: MPL-2.0
"""plugins/decklink against stand-in COM objects (vtables of Python functions in the
DeckLink SDK 12.0 method order). The real card is checked on Windows."""
import ctypes
import importlib.util
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "plugins", "decklink", "decklink")
FN = ctypes.CFUNCTYPE
VP, PVP, HR = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_long


@pytest.fixture
def dl(monkeypatch):
    spec = importlib.util.spec_from_file_location("vd_decklink_test", os.path.join(PKG, "__init__.py"),
                                                  submodule_search_locations=[PKG])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vd_decklink_test"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("vd_decklink_test", None)


class Fake:
    """A COM object: a pointer to a vtable whose entries are ctypes callbacks."""
    keep = []

    def __init__(self, methods, impl, protos):
        names = methods
        self.funcs = []
        table = (ctypes.c_void_p * len(names))()
        for i, n in enumerate(names):
            proto, fn = protos.get(n, FN(HR, VP)), impl.get(n, lambda this: 0)
            cb = proto(fn)
            self.funcs.append(cb)
            table[i] = ctypes.cast(cb, ctypes.c_void_p).value
        self.table = table
        self.obj = ctypes.c_void_p(ctypes.addressof(table))
        self.ref = (ctypes.c_void_p * 1)(self.obj.value)
        self.ptr = ctypes.addressof(self.ref)
        self.released = 0
        Fake.keep.append(self)


def build(dl, frames, status=2, modes=((1920, 1080, 1000, 50000, "1080p50"), (1920, 1080, 1001, 60000, "1080p59.94"),
                                      (1280, 720, 1000, 50000, "720p50"))):
    ids = dl.sdk_ids
    log = {"enabled": None, "displayed": 0, "disabled": 0, "frame_args": None}
    buf = (ctypes.c_ubyte * (1920 * 1080 * 4))()
    rel = lambda f: (lambda this: setattr(f, "released", f.released + 1) or 0)  # noqa: E731

    frame = Fake(ids.METHODS["IDeckLinkMutableVideoFrame"],
                 {"GetBytes": lambda this, out: (out.__setitem__(0, ctypes.addressof(buf)), 0)[1]},
                 {"GetBytes": FN(HR, VP, PVP)})
    frame_obj = frame

    def make_mode(w, h, dur, scale, name, code):
        return Fake(ids.METHODS["IDeckLinkDisplayMode"], {
            "GetWidth": lambda this: w, "GetHeight": lambda this: h,
            "GetFieldDominance": lambda this: ids.bmdProgressiveFrame,
            "GetFrameRate": lambda this, d, s: (d.__setitem__(0, dur), s.__setitem__(0, scale), 0)[2],
            "GetName": lambda this, out: (out.__setitem__(0, 0), 0)[1],
            "GetDisplayMode": lambda this: code},
            {"GetWidth": FN(ctypes.c_long, VP), "GetHeight": FN(ctypes.c_long, VP),
             "GetFieldDominance": FN(ctypes.c_uint32, VP), "GetDisplayMode": FN(ctypes.c_uint32, VP),
             "GetFrameRate": FN(HR, VP, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)),
             "GetName": FN(HR, VP, PVP)})
    mode_objs = [make_mode(*m, code=1000 + i) for i, m in enumerate(modes)]
    pos = {"i": 0}

    def next_mode(this, out):
        if pos["i"] >= len(mode_objs):
            return 1                                  # S_FALSE: no more
        out[0] = mode_objs[pos["i"]].ptr
        pos["i"] += 1
        return 0
    mode_it = Fake(ids.METHODS["IDeckLinkDisplayModeIterator"], {"Next": next_mode}, {"Next": FN(HR, VP, PVP)})

    def create_frame(this, w, h, row, fmt, flags, out):
        log["frame_args"] = (w, h, row, fmt, flags)
        out[0] = frame_obj.ptr
        return 0

    def display(this, fr):
        log["displayed"] += 1
        log["first"] = bytes(buf[:4])
        return 0
    output = Fake(ids.METHODS["IDeckLinkOutput"], {
        "GetDisplayModeIterator": lambda this, out: (out.__setitem__(0, mode_it.ptr), 0)[1],
        "EnableVideoOutput": lambda this, mode, flags: (log.__setitem__("enabled", (mode, flags)), 0)[1],
        "DisableVideoOutput": lambda this: (log.__setitem__("disabled", log["disabled"] + 1), 0)[1],
        "CreateVideoFrame": create_frame, "DisplayVideoFrameSync": display,
        "GetReferenceStatus": lambda this, st: (st.__setitem__(0, status), 0)[1]},
        {"GetDisplayModeIterator": FN(HR, VP, PVP), "EnableVideoOutput": FN(HR, VP, ctypes.c_uint32, ctypes.c_uint32),
         "DisableVideoOutput": FN(HR, VP),
         "CreateVideoFrame": FN(HR, VP, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, PVP),
         "DisplayVideoFrameSync": FN(HR, VP, VP),
         "GetReferenceStatus": FN(HR, VP, ctypes.POINTER(ctypes.c_uint32))})

    def qi(this, iid, out):
        out[0] = output.ptr
        return 0
    device = Fake(ids.METHODS["IDeckLink"], {"QueryInterface": qi,
                                             "GetDisplayName": lambda this, out: (out.__setitem__(0, 0), 0)[1]},
                  {"QueryInterface": FN(HR, VP, VP, PVP), "GetDisplayName": FN(HR, VP, PVP)})
    devs = {"i": 0}

    def next_dev(this, out):
        if devs["i"] >= 1:
            return 1
        out[0] = device.ptr
        devs["i"] += 1
        return 0
    iterator = Fake(ids.METHODS["IDeckLinkIterator"], {"Next": next_dev}, {"Next": FN(HR, VP, PVP)})
    dl.com.create_iterator = lambda: dl.com.Obj(iterator.ptr, "IDeckLinkIterator")
    dl.com.bstr_text = lambda b: "DeckLink Mini Monitor 4K" if b is None or b == 0 else str(b)
    return log


def test_output_picks_the_mode_and_plays_frames(dl):
    log = build(dl, frames=1)
    out = dl.DeckLinkOutput({"device": ""})
    out.open(1920, 1080, 59.94)
    assert log["enabled"] == (1001, 0)                                  # 1080p59.94: the closest rate
    assert log["frame_args"] == (1920, 1080, 1920 * 4, 0x42475241, 0)
    assert out.reference is True                                         # status 2: locked
    f = np.zeros((1080, 1920, 4), np.uint8)
    f[0, 0] = (10, 20, 30, 255)                                          # RGBA in
    out.send(f, 0.0)
    assert log["displayed"] == 1 and log["first"] == bytes([30, 20, 10, 255])   # BGRA to the card
    with pytest.raises(ValueError):
        out.send(np.zeros((720, 1280, 4), np.uint8), 0.0)
    out.close()
    assert log["disabled"] == 1


def test_no_mode_of_that_size(dl):
    build(dl, frames=1)
    out = dl.DeckLinkOutput({})
    with pytest.raises(dl.com.COMError, match="no progressive mode of 1024x768"):
        out.open(1024, 768, 60)


def test_reference_not_supported_and_device_names(dl):
    build(dl, frames=1, status=1)
    out = dl.DeckLinkOutput({"device": "DeckLink Mini Monitor 4K"})
    out.open(1280, 720, 50)
    assert out.reference is None
    out.close()
    build(dl, frames=1)
    assert dl.list_devices() == [(0, "DeckLink Mini Monitor 4K")]
    build(dl, frames=1)
    with pytest.raises(dl.com.COMError, match="no DeckLink device 'Other'"):
        dl.open_device("Other")


def test_method_tables_match_the_sdk_counts(dl):
    m = dl.sdk_ids.METHODS
    assert len(m["IDeckLinkOutput"]) == 3 + 29 and m["IDeckLinkOutput"].index("DisplayVideoFrameSync") == 12
    assert m["IDeckLinkMutableVideoFrame"].index("GetBytes") == 8
    assert m["IDeckLinkDisplayMode"].index("GetFrameRate") == 7
