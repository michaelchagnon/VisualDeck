# SPDX-License-Identifier: MPL-2.0
"""ctypes access to the NDI® runtime (Processing.NDI.Lib), loaded at run time.

VisualDeck does not ship the NDI runtime: it uses the copy installed by NDI
Tools or the NDI Runtime installer (ndi.video), found through the
NDI_RUNTIME_DIR_V6 / NDI_RUNTIME_DIR_V5 environment variables those installers
set, else by the library's name. The structures follow the NDI SDK
documentation (docs.ndi.video, "Frame Types" and "NDI-RECV/SEND"); only the
calls this plugin uses are declared. NDI® is a registered trademark of Vizrt
NDI AB.
"""
import ctypes
import os
import sys
import threading

FRAME_NONE, FRAME_VIDEO, FRAME_AUDIO, FRAME_METADATA, FRAME_ERROR, FRAME_STATUS_CHANGE = 0, 1, 2, 3, 4, 100
COLOR_RGBX_RGBA = 2
BANDWIDTH_HIGHEST = 100
FORMAT_PROGRESSIVE = 1
TIMECODE_SYNTHESIZE = 0x7FFFFFFFFFFFFFFF


def fourcc(text):
    a, b, c, d = (ord(ch) for ch in text)
    return a | (b << 8) | (c << 16) | (d << 24)


FOURCC = {"RGBA": fourcc("RGBA"), "RGBX": fourcc("RGBX"), "BGRA": fourcc("BGRA"), "BGRX": fourcc("BGRX"),
          "UYVY": fourcc("UYVY")}
FOURCC_NAME = {v: k for k, v in FOURCC.items()}


class Source(ctypes.Structure):
    _fields_ = [("p_ndi_name", ctypes.c_char_p), ("p_url_address", ctypes.c_char_p)]


class FindCreate(ctypes.Structure):
    _fields_ = [("show_local_sources", ctypes.c_bool), ("p_groups", ctypes.c_char_p),
                ("p_extra_ips", ctypes.c_char_p)]


class RecvCreateV3(ctypes.Structure):
    _fields_ = [("source_to_connect_to", Source), ("color_format", ctypes.c_int), ("bandwidth", ctypes.c_int),
                ("allow_video_fields", ctypes.c_bool), ("p_ndi_recv_name", ctypes.c_char_p)]


class VideoFrameV2(ctypes.Structure):
    _fields_ = [("xres", ctypes.c_int), ("yres", ctypes.c_int), ("FourCC", ctypes.c_uint32),
                ("frame_rate_N", ctypes.c_int), ("frame_rate_D", ctypes.c_int),
                ("picture_aspect_ratio", ctypes.c_float), ("frame_format_type", ctypes.c_int),
                ("timecode", ctypes.c_int64), ("p_data", ctypes.c_void_p),
                ("line_stride_in_bytes", ctypes.c_int), ("p_metadata", ctypes.c_char_p),
                ("timestamp", ctypes.c_int64)]


class SendCreate(ctypes.Structure):
    _fields_ = [("p_ndi_name", ctypes.c_char_p), ("p_groups", ctypes.c_char_p), ("clock_video", ctypes.c_bool),
                ("clock_audio", ctypes.c_bool)]


class NDIUnavailable(RuntimeError):
    pass


def candidates():
    """Where to look for the runtime, in order."""
    if sys.platform == "win32":
        names = ["Processing.NDI.Lib.x64.dll" if sys.maxsize > 2 ** 32 else "Processing.NDI.Lib.x86.dll"]
    elif sys.platform == "darwin":
        names = ["libndi.dylib"]
    else:
        names = ["libndi.so.6", "libndi.so.5", "libndi.so"]
    out = []
    for var in ("NDI_RUNTIME_DIR_V6", "NDI_RUNTIME_DIR_V5"):
        d = os.environ.get(var)
        if d:
            out += [os.path.join(d, n) for n in names]
    if sys.platform == "darwin":
        out.append("/Library/NDI SDK for Apple/lib/macOS/libndi.dylib")
    return out + names


_lib = None
_lock = threading.Lock()


def load(paths=None):
    """The initialized runtime (a ctypes library with its calls declared); raises NDIUnavailable."""
    global _lib
    with _lock:
        if _lib is not None and paths is None:
            return _lib
        errors = []
        lib = None
        for p in paths or candidates():
            try:
                lib = ctypes.CDLL(p)
                break
            except OSError as e:
                errors.append(f"{p}: {e}")
        if lib is None:
            raise NDIUnavailable("the NDI Runtime is not installed (install NDI Tools or the NDI Runtime from "
                                 "ndi.video)")
        _declare(lib)
        if not lib.NDIlib_initialize():
            raise NDIUnavailable("the NDI Runtime refused to start (this processor is not supported)")
        if paths is None:
            _lib = lib
        return lib


def _declare(lib):
    vp, u32, b = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_bool
    for name, res, args in (
            ("NDIlib_initialize", b, []),
            ("NDIlib_find_create_v2", vp, [ctypes.POINTER(FindCreate)]),
            ("NDIlib_find_wait_for_sources", b, [vp, u32]),
            ("NDIlib_find_get_current_sources", ctypes.POINTER(Source), [vp, ctypes.POINTER(u32)]),
            ("NDIlib_find_destroy", None, [vp]),
            ("NDIlib_recv_create_v3", vp, [ctypes.POINTER(RecvCreateV3)]),
            ("NDIlib_recv_destroy", None, [vp]),
            ("NDIlib_recv_capture_v2", ctypes.c_int, [vp, ctypes.POINTER(VideoFrameV2), vp, vp, u32]),
            ("NDIlib_recv_free_video_v2", None, [vp, ctypes.POINTER(VideoFrameV2)]),
            ("NDIlib_send_create", vp, [ctypes.POINTER(SendCreate)]),
            ("NDIlib_send_send_video_v2", None, [vp, ctypes.POINTER(VideoFrameV2)]),
            ("NDIlib_send_destroy", None, [vp])):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args


def find_sources(lib, wait_ms=1500, groups=None, extra_ips=None):
    """The names of the NDI sources seen on the network within `wait_ms`."""
    settings = FindCreate(True, groups.encode() if groups else None, extra_ips.encode() if extra_ips else None)
    finder = lib.NDIlib_find_create_v2(ctypes.byref(settings))
    if not finder:
        raise NDIUnavailable("could not look for NDI sources")
    try:
        lib.NDIlib_find_wait_for_sources(finder, wait_ms)
        n = ctypes.c_uint32(0)
        arr = lib.NDIlib_find_get_current_sources(finder, ctypes.byref(n))
        return [arr[i].p_ndi_name.decode("utf-8", "replace") for i in range(n.value) if arr[i].p_ndi_name]
    finally:
        lib.NDIlib_find_destroy(finder)
