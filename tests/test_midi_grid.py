# SPDX-License-Identifier: MPL-2.0
"""A pad controller as the cue grid (midi_grid.py): pad notes, the lights sent to a stand-in
MIDI output, pads from the MIDI input, the app's states and Window › MIDI Grid…"""
import os

import pytest

import midi_grid as G
import midi_remote
import preshow
from test_clip_launch import clips  # noqa: F401
from test_cue_activation import ci, commands  # noqa: F401


class FakeOut:
    ports = ["APC MINI 1", "Other"]
    instances = []

    def __init__(self):
        self.sent, self.opened, self.closed = [], None, False
        FakeOut.instances.append(self)

    def get_ports(self):
        return list(self.ports)

    def open_port(self, i):
        self.opened = i

    def send_message(self, msg):
        self.sent.append(tuple(msg))

    def close_port(self):
        self.closed = True


def test_settings_and_pad_notes():
    cfg = G.clean({"enabled": True, "out_port": "APC", "base": 999, "rows": 0, "velocity": {"has": 200, "playing": 3}})
    assert cfg["base"] == 0 and cfg["rows"] == 8 and cfg["velocity"]["has"] == 5 and cfg["velocity"]["playing"] == 3
    apc = G.clean(G.PRESETS["APC mini"])
    assert G.note_for(apc, 0, 0) == 56 and G.note_for(apc, 7, 0) == 0 and G.note_for(apc, 0, 7) == 63
    assert G.note_for(apc, 8, 0) is None and G.note_for(apc, 0, 8) is None
    assert G.cell_for(apc, 1, 56) == (0, 0) and G.cell_for(apc, 1, 7) == (7, 7) and G.cell_for(apc, 2, 56) is None
    assert G.cell_for(apc, 1, 64) is None
    page2 = dict(apc, first_col=8)
    assert G.note_for(page2, 0, 8) == 56 and G.cell_for(page2, 1, 57) == (0, 9) and G.note_for(page2, 0, 0) is None
    top = G.clean(dict(G.PRESETS["Generic 8 x 8 (notes 36 up)"], bottom_up=False, rows=2, cols=4, row_step=16))
    assert G.note_for(top, 0, 0) == 36 and G.note_for(top, 1, 3) == 55 and G.cell_for(top, 1, 52) == (1, 0)
    for r in range(8):                                         # every pad: there and back
        for c in range(8):
            assert G.cell_for(apc, 1, G.note_for(apc, r, c)) == (r, c)


def test_lights_send_only_what_changed():
    FakeOut.instances = []
    lights = G.Lights({"enabled": True, "out_port": "APC MINI 2", "channel": 2}, backend=FakeOut)
    assert lights.start() and lights.opened_port == "APC MINI 1"      # the same name, another number
    out = FakeOut.instances[-1]
    lights.show({(0, 0): "playing", (1, 2): "has"})
    assert len(out.sent) == 64                                         # every pad once
    assert (0x91, 56, 1) in out.sent and (0x91, 50, 5) in out.sent and (0x91, 0, 0) in out.sent
    out.sent.clear()
    lights.show({(0, 0): "playing", (1, 2): "has"})
    assert out.sent == []                                              # nothing changed
    lights.show({(0, 0): "has", (1, 2): "queued"})
    assert sorted(out.sent) == [(0x91, 50, 2), (0x91, 56, 5)]
    out.sent.clear()
    lights.stop()                                                      # what it lit goes dark
    assert sorted(out.sent) == [(0x91, 50, 0), (0x91, 56, 0)] and out.closed and not lights.open
    missing = G.Lights({"out_port": "Launchpad"}, backend=FakeOut)
    assert not missing.start() and "not found" in missing.error

    class Broken(FakeOut):
        def send_message(self, msg):
            raise OSError("device unplugged")
    lights = G.Lights({"out_port": ""}, backend=Broken)
    assert lights.start()
    lights.show({})
    assert not lights.open and "unplugged" in lights.error


def test_pads_come_in_on_the_midi_input():
    got = []
    apc = G.clean(G.PRESETS["APC mini"])
    r = midi_remote.MidiRemote(lambda c, a: got.append((c, a)), mapping={"go": ["note", 1, 63]}, grid=apc)
    r._on_message(([0x90, 56, 127], 0.0))
    r._on_message(([0x90, 63, 127], 0.0))                  # a learned trigger keeps its meaning
    r._on_message(([0x90, 57, 0], 0.0))                    # a release
    r._on_message(([0x91, 57, 127], 0.0))                  # another channel
    assert got == [("grid", (0, 0)), ("go", None)]
    r = midi_remote.MidiRemote(lambda c, a: got.append((c, a)))
    r._on_message(([0x90, 56, 127], 0.0))
    assert got == [("grid", (0, 0)), ("go", None)]         # without a grid: nothing


def test_the_app_lights_and_presses(clips, fixtures):  # noqa: F811
    ci = clips
    st = ci._grid_states()
    assert st == {(0, 0): "playing", (0, 1): "has", (1, 1): "has", (0, 2): "has"}
    ci.launch_quantize = "bar"
    ci.tempo.clock.t = 100.2
    ci._ui_ready = True
    ci._handle_remote_command("grid", (1, 1))              # a pad in clip launch mode: launches its cell
    assert ci._grid_states()[(1, 1)] == "queued"
    commands(ci)
    ci._handle_remote_command("grid", (0, 3))              # an empty pad: stops its layer
    assert ci._grid_states()[(0, 0)] == "stopping"
    ci._set_clip_mode(False)
    went = []
    ci._go_to_cue = lambda col: went.append(col)
    ci._handle_remote_command("grid", (1, 2))              # otherwise: its cue
    ci._handle_remote_command("grid", (99, 2))             # off the grid: nothing
    assert went == [2]


def test_app_settings_status_and_preshow(ci, monkeypatch):  # noqa: F811
    FakeOut.instances = []
    monkeypatch.setattr(G, "_default_out", FakeOut)
    assert ci._midi_grid_status() == {"enabled": False}
    ci.midi_grid = G.clean({"enabled": True, "out_port": "APC MINI 1"})
    ci._restart_midi_grid()
    assert ci._midi_lights.open and ci._midi_grid_status()["port"] == "APC MINI 1"
    ci._update_midi_lights()
    assert len(FakeOut.instances[-1].sent) == 64
    rows = preshow.checks({"midi_grid": ci._midi_grid_status()}, {"output": "Display 0"})
    assert ("ok", "MIDI grid lights on") in [r[:2] for r in rows]
    rows = preshow.checks({"midi_grid": {"enabled": True, "listening": False, "error": "no MIDI output ports"}},
                          {"output": "Display 0"})
    assert ("warn", "MIDI grid lights off") in [r[:2] for r in rows]
    import json
    ci._save_config()
    assert json.load(open(ci.config_path))["midi_grid"]["out_port"] == "APC MINI 1"


tk = pytest.importorskip("tkinter")


def test_the_window(ci, monkeypatch):  # noqa: F811
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    import midi_grid_ui
    FakeOut.instances = []
    monkeypatch.setattr(G, "_default_out", FakeOut)
    root = tk.Tk()
    root.withdraw()
    try:
        ci.root = root
        win = midi_grid_ui.open_midi_grid(ci)
        v = win._vd
        assert v["port"].get() == "APC MINI 1"              # the first output port found
        v["preset"].set("Generic 8 x 8 (notes 36 up)")
        v["apply_preset"]()
        assert v["vars"]["base"].get() == "36" and v["vel"]["playing"].get() == "127"
        v["enabled"].set(True)
        v["vars"]["first_col"].set("9")                     # the second page of cues
        saved = v["save"]()
        assert saved["enabled"] and saved["base"] == 36 and saved["first_col"] == 8 and ci.midi_grid == saved
        assert ci._midi_lights is not None and ci._midi_lights.open
    finally:
        if ci._midi_lights is not None:
            ci._midi_lights.stop()
        root.destroy()
