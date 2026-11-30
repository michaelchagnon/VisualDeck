# SPDX-License-Identifier: MPL-2.0
"""plugins/ndi against a stand-in NDI runtime (tests/fake_ndi/fake_ndi.c, built with the C
compiler): the ctypes layouts, receiving, sending and finding. The real NDI runtime is
checked on Windows with NDI Tools."""
import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import plugins

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN = os.path.join(ROOT, "plugins", "ndi")


@pytest.fixture(scope="module")
def fake_lib(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None or sys.platform == "win32":
        pytest.skip("needs a C compiler (Linux/macOS)")
    out = tmp_path_factory.mktemp("ndi") / "libfakendi.so"
    subprocess.run([cc, "-shared", "-fPIC", "-O0", "-o", str(out),
                    os.path.join(ROOT, "tests", "fake_ndi", "fake_ndi.c")], check=True)
    return str(out)


@pytest.fixture
def ndi(fake_lib, tmp_path):
    mgr = plugins.PluginManager(dirs=[os.path.join(ROOT, "plugins")]).load_all()
    p = mgr.plugins["org.visualdeck.ndi"]
    assert p.state == "loaded", p.message
    mod = p.module
    lib = mod.ndi_lib.load([fake_lib])
    loader = lambda: lib  # noqa: E731
    helpers = ctypes.CDLL(fake_lib)
    helpers.fake_recv_name.restype = ctypes.c_char_p
    helpers.fake_send_name.restype = ctypes.c_char_p
    helpers.fake_last_send.restype = ctypes.POINTER(ctypes.c_int64)
    return mod, mgr, loader, helpers


def test_layouts_are_the_documented_ones():
    spec = importlib.util.spec_from_file_location("ndi_lib_t", os.path.join(PLUGIN, "ndi", "ndi_lib.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    names = [f[0] for f in m.VideoFrameV2._fields_]
    assert names == ["xres", "yres", "FourCC", "frame_rate_N", "frame_rate_D", "picture_aspect_ratio",
                     "frame_format_type", "timecode", "p_data", "line_stride_in_bytes", "p_metadata", "timestamp"]
    assert m.FOURCC["RGBA"] == 0x41424752 and m.FOURCC["BGRX"] == 0x58524742


def test_receive_copies_rows_and_frees_the_frame(ndi):
    mod, mgr, loader, h = ndi
    src = mod.NDISource("ndi://TEST%20%28A%29", lib_loader=loader)
    src.open()
    assert h.fake_recv_name() == b"TEST (A)" and h.fake_recv_color() == 2      # RGBX_RGBA
    frees = h.fake_frees()
    arr = src.read()
    assert arr.shape == (2, 6, 4) and arr.flags["C_CONTIGUOUS"] and src.pixel_format == "rgba"
    assert tuple(arr[1, 5]) == (50, 101, 200, 7)                                # RGBA keeps alpha, stride skipped
    assert h.fake_frees() == frees + 1 and abs(src.fps - 29.97) < 0.01
    src.close()
    ok = mod.NDISource("ndi://TEST (B ok)", lib_loader=loader)
    ok.open()
    assert tuple(ok.read()[0, 0]) == (0, 100, 200, 255)                         # RGBX: opaque
    ok.close()


def test_receive_errors_and_idle(ndi):
    mod, mgr, loader, h = ndi
    idle = mod.NDISource("ndi://IDLE", lib_loader=loader)
    idle.open()
    assert idle.read() is None
    bad = mod.NDISource("ndi://ERR", lib_loader=loader)
    bad.open()
    with pytest.raises(ConnectionError):
        bad.read()


def test_send_passes_the_frame(ndi):
    mod, mgr, loader, h = ndi
    out = mod.NDIOutput({"name": "Stage left", "groups": ""}, lib_loader=loader)
    out.open(64, 36, 59.94)
    frame = np.zeros((36, 64, 4), np.uint8)
    frame[0, 0] = (1, 2, 3, 255)
    out.send(frame, 1.0)
    s = h.fake_last_send()
    assert h.fake_send_name() == b"Stage left"
    assert [s[i] for i in range(6)] == [64, 36, 0x41424752, 59940, 1000, 256]
    assert [s[i] for i in range(6, 10)] == [1, 2, 3, 255] and s[10] == 1001 and s[11] == 0
    out.close()


def test_finding_sources_and_urls(ndi):
    mod, mgr, loader, h = ndi
    names = mod.ndi_lib.find_sources(loader())
    assert names == ["TEST (A)", "TEST (B ok)"]
    assert mod.url_for("STUDIO (Cam 1)") == "ndi://STUDIO (Cam 1)"
    assert mod.name_from(mod.url_for("A/B?c#d")) == "A/B?c#d"


def test_without_the_runtime_the_plugin_still_loads(monkeypatch):
    monkeypatch.setenv("NDI_RUNTIME_DIR_V6", "/nonexistent")
    monkeypatch.delenv("NDI_RUNTIME_DIR_V5", raising=False)
    mgr = plugins.PluginManager(dirs=[os.path.join(ROOT, "plugins")]).load_all()
    p = mgr.plugins["org.visualdeck.ndi"]
    assert p.state == "loaded" and "ndi" in mgr.sources and "org.visualdeck.ndi:send" in mgr.outputs
    with pytest.raises(p.module.ndi_lib.NDIUnavailable, match="NDI Runtime is not installed"):
        p.module.ndi_lib.load(["/nonexistent/libndi.so.6"])
    assert mgr.discover_sources() == []                    # nothing to find without the runtime
