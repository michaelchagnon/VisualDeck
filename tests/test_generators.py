# SPDX-License-Identifier: MPL-2.0
"""Generators (generators.py): their URLs, pictures and pacing; the Generators plugin that
plays them as gen:// live sources; Insert › Add Generator… (generator_ui.py); the show
using them (thumbnails, sizes, Edit Generator…, Preshow)."""
import os
import time

import numpy as np
import pytest

import generators as G
import live_source
import plugins
import preshow
import render_engine
from ring_buffer import FastRingBuffer
from test_cue_activation import ci, commands  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_urls_round_trip_with_checked_settings():
    u = G.url("gradient", {"a": "#102030", "b": "ABCDEF", "angle": 45, "shape": "radial"}, (1280, 720))
    assert u == "gen://gradient?a=102030&angle=45.0&b=abcdef&h=720&shape=radial&w=1280"
    assert G.parse(u) == ("gradient", {"a": "#102030", "b": "#abcdef", "angle": 45.0, "shape": "radial"},
                          (1280, 720))
    kind, s, size = G.parse("gen://noise?scale=9&speed=-1&seed=x&a=zzz&w=99999&h=2&extra=1")
    assert kind == "noise" and size == (G.MAX_SIDE, G.MIN_SIDE)
    assert s == {"a": "#000000", "b": "#ffffff", "scale": 1.0, "speed": 0.0, "seed": 1}
    t = G.url("text", {"t": "Hello & {time}?", "font": "Comic", "scroll": 120})
    kind, s, _ = G.parse(t)
    assert s["t"] == "Hello & {time}?" and s["font"] == "Sans Bold" and s["scroll"] == 120.0
    assert G.parse("gen://wobble?x=1") is None and G.parse("udp://x") is None and G.parse(None) is None
    with pytest.raises(ValueError):
        G.url("wobble")
    assert G.describe(G.url("color", {"c": "#00ff00"}, (640, 360))) == "Color #00ff00, 640 × 360"
    assert G.moves(G.url("noise")) and not G.moves(G.url("noise", {"speed": 0}))
    assert G.moves(t) and G.moves(G.url("text", {"t": "{hm}"})) and not G.moves(G.url("text", {"t": "Hi"}))
    assert not G.moves(G.url("gradient"))


def test_pictures():
    img = G.frame(G.url("color", {"c": "#ff8000"}, (64, 36)))
    assert img.shape == (36, 64, 3) and img.dtype == np.uint8 and (img == [255, 128, 0]).all()
    lin = G.frame(G.url("gradient", {"a": "#000000", "b": "#ffffff", "angle": 0}, (200, 100)))
    assert lin[50, 0, 0] < 5 and lin[50, 199, 0] > 250 and abs(int(lin[50, 100, 0]) - 128) < 4
    assert (lin[0] == lin[99]).all()                                  # across, not up and down
    down = G.frame(G.url("gradient", {"a": "#000000", "b": "#ffffff", "angle": 90}, (200, 100)))
    assert down[0, 100, 0] < 5 and down[99, 100, 0] > 250             # top to bottom
    rad = G.frame(G.url("gradient", {"a": "#ff0000", "b": "#0000ff", "shape": "radial"}, (200, 100)))
    assert rad[50, 100].tolist()[0] > 250 and rad[0, 0].tolist()[2] > 250
    n = G.url("noise", {"a": "#000000", "b": "#ffffff", "speed": 2, "scale": 0.2}, (160, 90))
    a, b = G.frame(n, 0.0), G.frame(n, 0.5)
    assert a.shape == (90, 160, 3) and a.std() > 10 and not (a == b).all()
    assert (G.frame(n, 0.25) == G.frame(n, 0.25)).all()               # the same at the same time
    assert not (G.frame(n, 0.0) == G.frame(G.url("noise", {"seed": 2, "speed": 2, "scale": 0.2}, (160, 90)))).all()
    still = G.url("noise", {"speed": 0}, (160, 90))
    assert (G.frame(still, 0) == G.frame(still, 9)).all()
    # Drawn small and enlarged: within a level of the clouds drawn at full size
    import cv2
    for size, scale in (((1920, 1080), 0.2), ((1280, 720), 0.05), ((640, 360), 0.15)):
        s = G.parse(G.url("noise", {"a": "#102030", "b": "#f0c040", "scale": scale, "speed": 1}, size))[1]
        w, h = size
        gw = max(2, int(round(1.0 / s["scale"]))) + 1
        gh = max(2, int(round(gw * h / float(w)))) + 1
        f = 0.3 * 0.3 * (3 - 2 * 0.3)
        g = G._grid(s["seed"], 0, gw, gh) * (1 - f) + G._grid(s["seed"], 1, gw, gh) * f
        full = G._ramp(np.clip((cv2.resize(g, size, interpolation=cv2.INTER_CUBIC) - 0.15) / 0.7, 0, 1)
                       .astype(np.float32), s["a"], s["b"])
        got = G._noise(s, w, h, 0.3)
        diff = np.abs(got.astype(int) - full.astype(int))
        assert got.shape == (h, w, 3) and diff.max() <= 8 and diff.mean() < 0.5, (size, diff.max())
    txt = G.frame(G.url("text", {"t": "VisualDeck", "size": 40}, (320, 180)))
    assert txt.shape == (180, 320, 4) and txt[0, 0, 3] == 0 and txt[..., 3].max() == 255


def test_clock_text_and_ticker():
    now = time.mktime((2026, 11, 28, 14, 5, 9, 0, 0, -1))
    assert G.text_of({"t": "{date} {time} {hm}"}, now) == "2026-11-28 14:05:09 14:05"
    u = G.url("text", {"t": "TICKER", "size": 40, "scroll": 100, "valign": "middle"}, (400, 100))

    def ink_x(img):
        cols = np.nonzero(img[..., 3].max(axis=0))[0]
        return (int(cols[0]), int(cols[-1])) if cols.size else None
    assert ink_x(G.frame(u, 0.0)) is None                              # starts just off the right edge
    x1 = ink_x(G.frame(u, 1.0))
    x2 = ink_x(G.frame(u, 2.0))
    assert x1 and x2 and 295 <= x1[0] <= 305 and 195 <= x2[0] <= 205  # 100 px a second, right to left


class Clock:
    def __init__(self):
        self.t = 50.0

    def __call__(self):
        return self.t


def test_the_source_paces_itself(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    c = Clock()
    g = G.Generator(G.url("gradient", size=(64, 36)))
    g.open(clock=c)
    assert g.fps is None and g.pixel_format == "rgb"
    assert g.read() is not None and g.read() is None                  # a still picture: once,
    c.t += 0.5
    assert g.read() is None
    c.t += 0.6
    assert g.read() is not None                                       # and again every second
    n = G.Generator(G.url("noise", size=(64, 36)))
    n.open(clock=c)
    got = 0
    for _ in range(300):                                              # one second in 1/300 s steps
        c.t += 1 / 300
        got += n.read() is not None
    assert n.fps == 30.0 and 29 <= got <= 31
    c.t += 10                                                         # far behind: one frame, no burst
    assert n.read() is not None and n.read() is None
    clock = G.Generator(G.url("text", {"t": "{time}"}, (64, 36)))
    clock.open(clock=c)
    assert clock.pixel_format == "rgba" and clock.read() is not None
    with pytest.raises(ValueError):
        G.Generator("gen://nothing")


def test_the_plugin_plays_generators():
    mgr = plugins.PluginManager(dirs=[os.path.join(ROOT, "plugins")]).load_all()
    p = mgr.plugins["org.visualdeck.generators"]
    assert p.state == "loaded" and "gen" in mgr.sources
    assert not [u for u, *_ in mgr.discover_sources() if u.startswith("gen://")]   # not a device to find
    u = G.url("color", {"c": "#00ff00"}, (320, 180))
    q = FastRingBuffer(4)
    player = render_engine.PluginSourcePlayer(u, q, mgr.source_for(u), output_format="yuv")
    player.start()
    try:
        deadline = time.monotonic() + 5
        while player.frames_decoded < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert player.state == "playing" and player.size == (320, 180)
        item = q.get_nowait() if hasattr(q, "get_nowait") else q.get()
        assert item["format"] == "rgba" and item["rgba"][0, 0].tolist() == [0, 255, 0, 255]
    finally:
        player.stop()
        player.join(2)


def test_generators_are_live_sources_even_without_the_plugin():
    live_source.PLUGIN_SCHEMES.clear()
    u = G.url("noise", size=(640, 360))
    assert live_source.is_live(u) and live_source.is_plugin(u) and live_source.clean(u) == u
    assert live_source.label(u) == "Noise, 640 × 360"
    assert live_source.probe(u)["error"] == "the plugin for this source is not running"
    import media_relink
    assert media_relink.find_missing([u]) == []


def test_the_show_draws_and_sizes_generators(ci):  # noqa: F811
    u = G.url("color", {"c": "#0000ff"}, (800, 600))
    assert ci._live_size(u) == (800, 600)
    card = ci._live_card(u)
    assert card.size == (800, 600) and card.getpixel((5, 5)) == (0, 0, 255, 255)
    assert ci._live_card(u, size=(80, 60)).size == (80, 60)
    ci.grid_cells[(0, 0)] = u
    plugins.ACTIVE = None
    assert ci._preshow_facts()["generators_off"] == 1
    rows = preshow.checks({}, {"output": "Display 0", "generators_off": 1})
    assert ("warn", "1 generator not drawn") in [r[:2] for r in rows]


tk = pytest.importorskip("tkinter")


@pytest.fixture
def root():
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def test_add_and_edit_generator_dialog(root, ci):  # noqa: F811
    import generator_ui
    ci.root = root
    for name in ("_build_media_list", "_update_cell_preview", "_update_active_players"):
        setattr(ci, name, lambda *a, **k: None)
    plugins.ACTIVE = None
    win = generator_ui.open_generator_dialog(ci)
    form = win._vd["form"]
    assert "plugin is off" in win._vd["msg"].cget("text")
    form.kind_var.set("Gradient")
    form._kind_changed()
    form.vars["a"].set("#ff0000")
    form.vars["shape"].set("radial")
    form.w_var.set("640")
    form.h_var.set("360")
    form.draw()
    assert form._photo.width() <= generator_ui.PREVIEW[0]
    assert "Gradient, 640 × 360" in form.preview_note.cget("text")
    u = win._vd["ok"]()
    assert G.parse(u) == ("gradient", {"a": "#ff0000", "b": "#2060ff", "angle": 90.0, "shape": "radial"}, (640, 360))
    assert ci.project_media_paths[-1] == u
    ci.grid_cells[(0, 1)] = u
    win = generator_ui.open_generator_dialog(ci, u)                   # Edit Generator…
    form = win._vd["form"]
    assert form.kind() == "gradient" and form.vars["a"].get() == "#ff0000"
    form.kind_var.set("Live text")                                    # switching keeps each kind's settings
    form._kind_changed()
    form.text_box.delete("1.0", "end")
    form.text_box.insert("1.0", "Doors {hm}")
    form.vars["scroll"].set("200")
    form.kind_var.set("Gradient")
    form._kind_changed()
    assert form.vars["a"].get() == "#ff0000"
    form.kind_var.set("Live text")
    form._kind_changed()
    assert form.text_box.get("1.0", "end").strip() == "Doors {hm}"
    new = win._vd["ok"]()
    assert G.parse(new)[0] == "text" and G.parse(new)[1]["scroll"] == 200.0
    assert ci.grid_cells[(0, 1)] == new and u not in ci.project_media_paths and new in ci.project_media_paths
