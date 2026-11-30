# SPDX-License-Identifier: MPL-2.0
"""NDI® in and out for VisualDeck (plugin API 1.0).

- A live source `ndi://<source name>` (Insert › Add Live Source…, with the
  sources found on the network listed): the source's video, received as RGBA.
- A video output "NDI®" (Window › Video Outputs): a display's picture sent as
  an NDI source with the name you give it.

Uses the NDI Runtime installed on this computer (ndi_lib.py); without it,
the plugin still loads (shows that use ndi:// stay intact) and says what to
install. NDI® is a registered trademark of Vizrt NDI AB; ndi.video.
"""
import ctypes
import urllib.parse

import numpy as np

from . import ndi_lib

LINK = "ndi.video"


def url_for(name):
    return "ndi://" + urllib.parse.quote(name, safe=" ()-_.")


def name_from(url):
    return urllib.parse.unquote(str(url).split("://", 1)[1])


class NDISource:
    """One NDI source, received as RGBA (or RGBX, shown opaque)."""
    pixel_format = "rgba"
    fps = None
    WAIT_MS = 100

    def __init__(self, url, lib_loader=ndi_lib.load):
        self.name = name_from(url)
        self._load = lib_loader
        self._lib = None
        self._recv = None
        self._frame = ndi_lib.VideoFrameV2()

    def open(self):
        self._lib = self._load()
        src = ndi_lib.Source(self.name.encode("utf-8"), None)
        settings = ndi_lib.RecvCreateV3(src, ndi_lib.COLOR_RGBX_RGBA, ndi_lib.BANDWIDTH_HIGHEST, False,
                                        b"VisualDeck")
        self._recv = self._lib.NDIlib_recv_create_v3(ctypes.byref(settings))
        if not self._recv:
            raise ConnectionError(f"could not create an NDI receiver for {self.name}")

    def read(self):
        lib, f = self._lib, self._frame
        kind = lib.NDIlib_recv_capture_v2(self._recv, ctypes.byref(f), None, None, self.WAIT_MS)
        if kind == ndi_lib.FRAME_ERROR:
            raise ConnectionError(f"NDI connection to {self.name} lost")
        if kind != ndi_lib.FRAME_VIDEO:
            return None
        try:
            return self._copy(f)
        finally:
            lib.NDIlib_recv_free_video_v2(self._recv, ctypes.byref(f))

    def _copy(self, f):
        w, h, stride = f.xres, f.yres, f.line_stride_in_bytes
        kind = ndi_lib.FOURCC_NAME.get(f.FourCC)
        if kind not in ("RGBA", "RGBX", "BGRA", "BGRX") or not f.p_data or w <= 0 or h <= 0 or stride < w * 4:
            raise ValueError(f"unexpected NDI video format {kind or hex(f.FourCC)} {w}x{h}")
        buf = (ctypes.c_uint8 * (stride * h)).from_address(f.p_data)
        arr = np.frombuffer(buf, np.uint8).reshape(h, stride)[:, : w * 4].reshape(h, w, 4).copy()
        if kind.endswith("X"):
            arr[..., 3] = 255
        self.pixel_format = "rgba" if kind.startswith("RGB") else "bgra"
        if f.frame_rate_D:
            self.fps = f.frame_rate_N / f.frame_rate_D
        return arr

    def close(self):
        if self._recv:
            self._lib.NDIlib_recv_destroy(self._recv)
            self._recv = None


class NDIOutput:
    """A display's picture as an NDI source."""

    def __init__(self, settings, lib_loader=ndi_lib.load):
        self.name = str(settings.get("name") or "VisualDeck").strip() or "VisualDeck"
        self.groups = str(settings.get("groups") or "").strip() or None
        self._load = lib_loader
        self._lib = self._send = None
        self._rate = (60000, 1000)

    def open(self, width, height, fps):
        self._lib = self._load()
        settings = ndi_lib.SendCreate(self.name.encode("utf-8"), self.groups.encode("utf-8") if self.groups else None,
                                      False, False)
        self._send = self._lib.NDIlib_send_create(ctypes.byref(settings))
        if not self._send:
            raise ConnectionError(f"could not create the NDI source {self.name!r}")
        self._rate = (int(round(float(fps) * 1000)), 1000)

    def send(self, frame, timestamp):
        a = np.ascontiguousarray(frame)
        h, w = a.shape[:2]
        vf = ndi_lib.VideoFrameV2(w, h, ndi_lib.FOURCC["RGBA"], self._rate[0], self._rate[1], w / h,
                                  ndi_lib.FORMAT_PROGRESSIVE, ndi_lib.TIMECODE_SYNTHESIZE,
                                  a.ctypes.data, w * 4, None, 0)
        self._lib.NDIlib_send_send_video_v2(self._send, ctypes.byref(vf))   # copies the frame before returning

    def close(self):
        if self._send:
            self._lib.NDIlib_send_destroy(self._send)
            self._send = None


def register(api):
    def discover():
        try:
            lib = ndi_lib.load()
        except ndi_lib.NDIUnavailable as e:
            api.log.warning(f"NDI: {e}")
            return []
        return [(url_for(n), n) for n in ndi_lib.find_sources(lib)]

    api.add_source("ndi", NDISource, label="NDI®", discover=discover,
                   help="ndi://<source name>, e.g. ndi://STUDIO-PC (Camera 1). Needs the NDI Runtime "
                        f"(NDI Tools, {LINK}). NDI® is a registered trademark of Vizrt NDI AB.")
    api.add_output("send", NDIOutput, label="NDI®", fields=[
        {"key": "name", "label": "NDI name", "type": "text", "default": "VisualDeck",
         "help": "Receivers list this source as <this computer's name> (<NDI name>)."},
        {"key": "groups", "label": "Groups", "type": "text", "default": "",
         "help": "NDI groups, comma-separated; blank: the default (public) group."}],
        help=f"Sends the picture as an NDI source on the network. Needs the NDI Runtime (NDI Tools, {LINK}). "
             "NDI® is a registered trademark of Vizrt NDI AB.")
    try:
        ndi_lib.load()
        api.log.info("NDI Runtime found")
    except ndi_lib.NDIUnavailable as e:
        api.log.warning(f"NDI: {e}; ndi:// sources and NDI outputs will not work until it is installed")
