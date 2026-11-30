# SPDX-License-Identifier: MPL-2.0
"""Video outputs (video_outputs.py) and the Balanced/Compatibility side of the engine taps."""
import threading
import time

import numpy as np
import pytest

import plugins
import video_outputs as vo


class Recorder:
    """A plugin Output that records what it gets."""
    instances = []

    def __init__(self, settings, fail_send=0, fail_open=0):
        self.settings = settings
        self.opened, self.sent, self.closed = [], [], 0
        self.fail_send, self.fail_open = fail_send, fail_open
        Recorder.instances.append(self)

    def open(self, w, h, fps):
        if self.fail_open:
            self.fail_open -= 1
            raise ConnectionError("receiver busy")
        self.opened.append((w, h, fps))

    def send(self, frame, ts):
        if self.fail_send:
            self.fail_send -= 1
            raise OSError("network down")
        self.sent.append((frame.shape, ts))

    def close(self):
        self.closed += 1


def entry(factory):
    return {"plugin": plugins.Plugin("/x", {"id": "rec", "name": "Rec"}), "factory": factory, "label": "Rec",
            "fields": [], "help": ""}


def cfg(**kw):
    c = {"id": "o1", "kind": "rec:out", "name": "Main", "display": 0, "size": None, "fps": None, "enabled": True,
         "settings": {"name": "VD"}}
    c.update(kw)
    return vo.clean([c])[0]


def wait_for(cond, timeout=3.0):
    t = time.monotonic()
    while not cond() and time.monotonic() - t < timeout:
        time.sleep(0.01)
    return cond()


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(vo, "KEEPALIVE_S", 0.2)
    monkeypatch.setattr(vo, "RETRY_S", (0.05, 0.1))
    Recorder.instances = []


def test_clean_keeps_good_entries():
    raw = [{"id": "a", "kind": "p:k", "display": "1", "size": [1280, 720], "fps": "30"},
           {"id": "a", "kind": "p:k"},                                    # duplicate id
           {"id": "b", "kind": "nocolon"}, "junk",
           {"id": "c", "kind": "p:k", "size": [5, 5], "fps": 999, "settings": "x"}]
    out = vo.clean(raw)
    assert [o["id"] for o in out] == ["a", "c"]
    assert out[0]["display"] == 1 and out[0]["size"] == [1280, 720] and out[0]["fps"] == 30.0
    assert out[1]["size"] is None and out[1]["fps"] is None and out[1]["settings"] == {}
    assert vo.new_id(out) == "o1" and vo.new_id([{"id": "o1"}]) == "o2"


def test_runner_sends_the_newest_frame_and_keeps_a_still_picture_alive():
    r = vo.OutputRunner(cfg(), entry(Recorder)).start()
    try:
        f = np.zeros((36, 64, 4), np.uint8)
        r.deliver(f, 1.0)
        assert wait_for(lambda: Recorder.instances and len(Recorder.instances[0].sent) >= 1)
        out = Recorder.instances[0]
        assert out.opened == [(64, 36, 60.0)] and out.settings == {"name": "VD"}
        assert wait_for(lambda: len(out.sent) >= 3, 2.0)                  # re-sent while nothing new arrives
        assert r.status()["state"] == "sending" and r.status()["size"] == (64, 36)
        r.deliver(np.zeros((72, 128, 4), np.uint8), 2.0)                   # the display's size changed
        assert wait_for(lambda: len(Recorder.instances) == 2 and Recorder.instances[1].opened == [(128, 72, 60.0)])
        assert out.closed == 1
    finally:
        r.stop()
    assert Recorder.instances[-1].closed == 1 and r.state == "stopped"


def test_failures_are_reported_and_the_output_opens_again():
    made = []

    def factory(settings):
        o = Recorder(settings, fail_open=1 if not made else 0, fail_send=1 if len(made) == 1 else 0)
        made.append(o)
        return o
    e = entry(factory)
    r = vo.OutputRunner(cfg(), e).start()
    try:
        for i in range(40):
            r.deliver(np.zeros((8, 8, 4), np.uint8), float(i))
            time.sleep(0.01)
            if any(o.sent for o in made):
                break
        assert wait_for(lambda: any(o.sent for o in made))
        assert e["plugin"].error_count == 2
        assert {x[2] for x in e["plugin"].errors} == {"ConnectionError: receiver busy", "OSError: network down"}
        assert made[1].closed == 1 and r.state == "sending"
    finally:
        r.stop()


def test_outputs_follow_the_settings_and_skip_missing_plugins():
    mgr = type("M", (), {"outputs": {"rec:out": entry(Recorder)}})()
    outs = vo.VideoOutputs()
    taps = outs.apply([cfg(), cfg(id="o2", kind="gone:out", name="Gone"), cfg(id="o3", enabled=False)], mgr)
    assert set(taps) == {"o1"} and taps["o1"]["display"] == 0 and callable(taps["o1"]["deliver"])
    first = outs.runners["o1"]
    assert outs.apply([cfg()], mgr) == outs.taps() and outs.runners["o1"] is first   # unchanged: kept
    outs.apply([cfg(size=[320, 180])], mgr)
    assert outs.runners["o1"] is not first and outs.taps()["o1"]["size"] == (320, 180)
    assert first.state == "stopped"
    outs.apply([], mgr)
    assert outs.runners == {} and vo.VideoOutputs.health_line([]) is None
    outs.stop_all()


def test_pygame_engine_copies_the_displays_out(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    import render_engine as rem
    pygame.display.init()
    try:
        eng = rem.PygameRenderEngine(media_manager=None, mode="cpu")
        eng.window = pygame.Surface((300, 100))
        eng.window.fill((0, 0, 255))
        eng.window.fill((255, 0, 0), pygame.Rect(200, 0, 100, 100))       # display 1 is red
        eng.window.fill((0, 255, 0), pygame.Rect(0, 0, 10, 10))           # a green corner on display 0
        got = {}
        eng.set_output_taps({"a": {"display": 0, "size": None, "fps": None,
                                   "deliver": lambda f, t: got.setdefault("a", f)},
                             "b": {"display": 1, "size": (50, 50), "fps": None,
                                   "deliver": lambda f, t: got.setdefault("b", f)},
                             "c": {"display": 2, "size": None, "fps": None,
                                   "deliver": lambda f, t: got.setdefault("c", f)}})
        eng._tap_pygame({0: (0, 0, 200, 100), 1: (200, 0, 100, 100)})
        a, b = got["a"], got["b"]
        assert a.shape == (100, 200, 4) and tuple(a[2, 2]) == (0, 255, 0, 255) and tuple(a[50, 100]) == (0, 0, 255, 255)
        assert b.shape == (50, 50, 4) and tuple(b[25, 25]) == (255, 0, 0, 255) and "c" not in got
        eng.set_output_taps({})
        assert eng._tap_state == {}
    finally:
        pygame.display.quit()
