# SPDX-License-Identifier: MPL-2.0
"""Blackmagic DeckLink output for VisualDeck on Windows (plugin API 1.0).

A video output "Blackmagic DeckLink" plays a display's picture out of a
DeckLink or UltraStudio card (SDI/HDMI), in the card mode that matches the
output's size and frame rate. With a reference signal (black burst or
tri-level) on the card's reference input, the card locks its output to it in
hardware (genlock); the plugin reports whether the reference is locked.

Input from DeckLink cards needs no plugin: Desktop Video's Windows capture
driver shows the card in Insert › Add Live Source › Find Devices (dshow://).

Uses Blackmagic Desktop Video (the card's driver) through COM; the interface
identifiers are from the DeckLink SDK 12.0 (sdk_ids.py, with its license).
"""
import ctypes
import threading
import time

import numpy as np

from . import com, sdk_ids

try:
    import cv2
except ImportError:  # noqa: SIM105 - VisualDeck has OpenCV; a stand-alone test may not
    cv2 = None


def list_devices():
    """[(index, display name)] of the DeckLink devices this computer has."""
    it = com.create_iterator()
    out = []
    try:
        i = 0
        while True:
            dev = ctypes.c_void_p()
            if it.method("Next", com.HRESULT, ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(dev)) != sdk_ids.S_OK \
                    or not dev:
                break
            d = com.Obj(dev, "IDeckLink")
            name = ctypes.c_void_p()
            try:
                d.call("GetDisplayName", ctypes.byref(name), argtypes=[ctypes.POINTER(ctypes.c_void_p)])
                out.append((i, com.bstr_text(name.value)))
            except com.COMError:
                out.append((i, f"DeckLink {i + 1}"))
            finally:
                d.release()
            i += 1
    finally:
        it.release()
    return out


def open_device(which):
    """The IDeckLink whose display name is `which` (or whose index it is; blank: the first)."""
    it = com.create_iterator()
    try:
        i = 0
        while True:
            dev = ctypes.c_void_p()
            if it.method("Next", com.HRESULT, ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(dev)) != sdk_ids.S_OK \
                    or not dev:
                raise com.COMError(f"no DeckLink device {which!r}" if which else "no DeckLink device")
            d = com.Obj(dev, "IDeckLink")
            name = ctypes.c_void_p()
            try:
                d.call("GetDisplayName", ctypes.byref(name), argtypes=[ctypes.POINTER(ctypes.c_void_p)])
                text = com.bstr_text(name.value)
            except com.COMError:
                text = ""
            if not which or which == text or which == str(i):
                return d, text
            d.release()
            i += 1
    finally:
        it.release()


def pick_mode(output, width, height, fps):
    """(BMDDisplayMode, name, fps) of the card's progressive mode with this size whose frame rate is
    closest to `fps`; raises if the card has no mode of this size."""
    out = ctypes.c_void_p()
    output.call("GetDisplayModeIterator", ctypes.byref(out), argtypes=[ctypes.POINTER(ctypes.c_void_p)])
    it = com.Obj(out, "IDeckLinkDisplayModeIterator")
    best = None
    try:
        while True:
            m = ctypes.c_void_p()
            if it.method("Next", com.HRESULT, ctypes.POINTER(ctypes.c_void_p))(ctypes.byref(m)) != sdk_ids.S_OK \
                    or not m:
                break
            mode = com.Obj(m, "IDeckLinkDisplayMode")
            try:
                w = mode.method("GetWidth", ctypes.c_long)()
                h = mode.method("GetHeight", ctypes.c_long)()
                field = mode.method("GetFieldDominance", ctypes.c_uint32)()
                if (w, h) != (width, height) or field != sdk_ids.bmdProgressiveFrame:
                    continue
                dur, scale = ctypes.c_int64(), ctypes.c_int64()
                mode.call("GetFrameRate", ctypes.byref(dur), ctypes.byref(scale),
                          argtypes=[ctypes.POINTER(ctypes.c_int64)] * 2)
                rate = scale.value / dur.value if dur.value else 0
                name = ctypes.c_void_p()
                mode.call("GetName", ctypes.byref(name), argtypes=[ctypes.POINTER(ctypes.c_void_p)])
                key = abs(rate - fps)
                if best is None or key < best[0]:
                    best = (key, mode.method("GetDisplayMode", ctypes.c_uint32)(), com.bstr_text(name.value), rate)
            finally:
                mode.release()
    finally:
        it.release()
    if best is None:
        raise com.COMError(f"the card has no progressive mode of {width}x{height}: set the video output's Size "
                           "to one it has (for example 1920x1080)")
    return best[1], best[2], best[3]


class DeckLinkOutput:
    """Window › Video Outputs › Blackmagic DeckLink."""

    def __init__(self, settings, api=None):
        self.device = str(settings.get("device") or "").strip()
        self.api = api
        self._dev = self._out = self._frame = None
        self._bytes = None
        self._size = None
        self.reference = None          # True locked / False not locked / None not supported or unknown
        self._checked = 0.0

    def open(self, width, height, fps):
        self._dev, name = open_device(self.device)
        self._out = self._dev.query(sdk_ids.IID_IDeckLinkOutput, "IDeckLinkOutput")
        mode, mode_name, rate = pick_mode(self._out, width, height, fps)
        self._out.call("EnableVideoOutput", ctypes.c_uint32(mode), ctypes.c_uint32(sdk_ids.bmdVideoOutputFlagDefault))
        frame = ctypes.c_void_p()
        self._out.call("CreateVideoFrame", ctypes.c_int(width), ctypes.c_int(height), ctypes.c_int(width * 4),
                       ctypes.c_uint32(sdk_ids.bmdFormat8BitBGRA), ctypes.c_uint32(sdk_ids.bmdFrameFlagDefault),
                       ctypes.byref(frame), argtypes=[ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                                                      ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)])
        self._frame = com.Obj(frame, "IDeckLinkMutableVideoFrame")
        buf = ctypes.c_void_p()
        self._frame.call("GetBytes", ctypes.byref(buf), argtypes=[ctypes.POINTER(ctypes.c_void_p)])
        self._bytes = buf.value
        self._size = (width, height)
        self.check_reference()
        if self.api is not None:
            self.api.log.info(f"DeckLink {name}: {mode_name} ({rate:.3f} fps); reference "
                              + {True: "locked", False: "not locked", None: "not supported"}[self.reference])

    def check_reference(self):
        st = ctypes.c_uint32(0)
        try:
            self._out.call("GetReferenceStatus", ctypes.byref(st), argtypes=[ctypes.POINTER(ctypes.c_uint32)])
        except com.COMError:
            self.reference = None
            return None
        if st.value & sdk_ids.bmdReferenceNotSupportedByHardware:
            self.reference = None
        else:
            self.reference = bool(st.value & sdk_ids.bmdReferenceLocked)
        return self.reference

    def status_text(self):
        """Shown in Window › Video Outputs and Output Health."""
        return {True: "reference locked", False: "no reference", None: ""}[self.reference]

    def send(self, frame, timestamp):
        now = time.monotonic()
        if now - self._checked >= 1.0:                    # the reference can come and go
            self._checked = now
            before = self.reference
            if self.check_reference() != before and self.api is not None:
                self.api.log.info("DeckLink reference " + ("locked" if self.reference else "lost"))
        w, h = self._size
        a = np.ascontiguousarray(frame)
        if a.shape[:2] != (h, w):
            raise ValueError(f"frame {a.shape[1]}x{a.shape[0]} for a {w}x{h} card mode")
        bgra = cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA) if cv2 is not None else np.ascontiguousarray(a[..., [2, 1, 0, 3]])
        ctypes.memmove(self._bytes, bgra.ctypes.data, w * h * 4)
        self._out.call("DisplayVideoFrameSync", self._frame.ptr, argtypes=[ctypes.c_void_p])

    def close(self):
        try:
            if self._out is not None:
                try:
                    self._out.call("DisableVideoOutput", argtypes=[])
                except com.COMError:
                    pass
        finally:
            for o in (self._frame, self._out, self._dev):
                if o is not None:
                    o.release()
            self._frame = self._out = self._dev = None


def register(api):
    api.add_output("output", lambda settings: DeckLinkOutput(settings, api), label="Blackmagic DeckLink", fields=[
        {"key": "device", "label": "Device", "type": "text", "default": "",
         "help": "The card's name as Desktop Video Setup shows it (for example DeckLink Mini Monitor 4K), or "
                 "its number from 0; blank: the first card."}],
        help="Plays the picture out of a DeckLink or UltraStudio card. Set Size and Frames per second to a mode "
             "the card has (for example 1920x1080 at 50 or 59.94). With a reference signal on the card, its "
             "output is locked to it.")

    def look():                       # COM is started on its own thread, never on the UI thread
        try:
            found = list_devices()
            api.log.info("DeckLink devices: " + (", ".join(n for _, n in found) or "none"))
        except (com.COMError, OSError) as e:
            api.log.info(f"DeckLink: {e}")
    threading.Thread(target=look, daemon=True, name="DeckLinkFind").start()
