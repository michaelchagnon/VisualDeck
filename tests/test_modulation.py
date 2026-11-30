# SPDX-License-Identifier: MPL-2.0
"""Effect inputs that follow the sound or the beat (modulation.py), the sound input that
measures it (sound_input.py), and the show carrying it (editor controls, remotes, Preshow)."""
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

import isf
import modulation as M
import preshow
import sound_input as S
import tempo as T
from test_cue_activation import ci, commands  # noqa: F401

FLOAT = {"NAME": "amount", "TYPE": "float", "DEFAULT": 0.5, "MIN": 0.0, "MAX": 2.0}
LONG = {"NAME": "sides", "TYPE": "long", "DEFAULT": 4, "MIN": 2, "MAX": 12}
LIST = {"NAME": "keep", "TYPE": "long", "DEFAULT": 0, "VALUES": [0, 1, 2, 3]}
BOOL = {"NAME": "on", "TYPE": "bool", "DEFAULT": False}
COLOR = {"NAME": "tint", "TYPE": "color", "DEFAULT": [1.0, 0.0, 0.0, 1.0]}


def test_saved_follow_is_checked():
    assert M.clean_follow({"amount": {"source": "bass", "depth": 3},
                           "turn": {"source": "beat", "depth": -0.25},
                           "x": {"source": "wind", "depth": 0.5},
                           "y": {"source": "mid", "depth": 0},
                           "z": {"source": "treble", "depth": "much"},
                           "w": "bass"}) == {
        "amount": {"source": "bass", "depth": 1.0},
        "turn": {"source": "beat", "depth": -0.25},
        "z": {"source": "treble", "depth": M.DEFAULT_DEPTH}}
    assert M.clean_follow(None) == {} and M.clean_follow([1]) == {}
    fx = isf.clean({"name": "Invert.fs", "inputs": {"amount": 0.2},
                    "follow": {"amount": {"source": "level", "depth": 0.5}, "bad": {}}})
    assert fx == {"name": "Invert.fs", "inputs": {"amount": 0.2},
                  "follow": {"amount": {"source": "level", "depth": 0.5}}}
    assert "follow" not in isf.clean({"name": "Invert.fs", "follow": {"amount": {"source": "no"}}})
    assert isf.layer_stack({"effects": [fx]})[0]["follow"] == fx["follow"]
    assert M.follows([fx]) and M.uses_sound([fx])
    beat = dict(fx, follow={"amount": {"source": "bar", "depth": 1}})
    assert M.follows([beat]) and not M.uses_sound([beat])


def test_values_move_from_the_slider_by_depth_times_the_range():
    spec = {"source": "bass", "depth": 0.5}
    assert M.value(FLOAT, 0.5, spec, {"bass": 0.0}) == 0.5
    assert M.value(FLOAT, 0.5, spec, {"bass": 1.0}) == pytest.approx(1.5)       # + half of 0..2
    assert M.value(FLOAT, 1.8, spec, {"bass": 1.0}) == 2.0                      # clamped
    assert M.value(FLOAT, 0.5, {"source": "bass", "depth": -1}, {"bass": 1.0}) == 0.0
    assert M.value(FLOAT, 0.5, spec, {}) == 0.5                                  # no signal: at rest
    assert M.value(FLOAT, 0.5, None, {"bass": 1.0}) == 0.5
    assert M.value(FLOAT, 9.0, None, {}) == 2.0                                  # cleaned as always
    assert M.value(LONG, 4, {"source": "beat", "depth": 0.5}, {"beat": 1.0}) == 9   # 4 + 5, whole steps
    assert isinstance(M.value(LONG, 4, {"source": "beat", "depth": 0.5}, {"beat": 0.3}), int)
    assert M.value(LIST, 1, {"source": "bar", "depth": 1.0}, {"bar": 1.0}) == 3     # steps through its values
    assert M.value(LIST, 1, {"source": "bar", "depth": 1.0}, {"bar": 0.4}) == 2
    assert M.value(LIST, 1, {"source": "bar", "depth": -1.0}, {"bar": 1.0}) == 0
    flip = {"source": "level", "depth": 1.0}
    assert M.value(BOOL, False, flip, {"level": 0.4}) is False
    assert M.value(BOOL, False, flip, {"level": 0.6}) is True
    assert M.value(BOOL, True, {"source": "level", "depth": -1.0}, {"level": 0.9}) is False
    assert M.value(COLOR, [0, 1, 0], flip, {"level": 1.0}) == [0.0, 1.0, 0.0, 1.0]   # colors do not follow


def test_beat_and_bar_signals():
    c = [0.0]
    tp = T.Tempo(bpm=120, clock=lambda: c[0])          # a beat every 0.5 s from t=0
    assert M.signals(None, tp)["beat"] == pytest.approx(1.0)
    c[0] = 0.25                                        # half way through the beat
    sig = M.signals(None, tp)
    assert sig["beat"] == pytest.approx(math.exp(-M.PULSE * 0.5))
    assert sig["bar"] == pytest.approx(0.125)          # half a beat of four
    c[0] = 1.5
    assert M.signals(None, tp)["bar"] == pytest.approx(0.75)
    tp.midi(0xFC)                                      # stopped: no pulse, the bar held
    sig = M.signals(None, tp)
    assert sig["beat"] == 0.0 and sig["bar"] == pytest.approx(0.75)
    assert M.signals() == dict.fromkeys(M.SOURCES, 0.0)


def _sine(freq, seconds, amp, rate=S.RATE):
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_sound_levels_by_band():
    now = [100.0]
    snd = S.SoundInput(backend="offline", clock=lambda: now[0])
    assert snd.start() and snd.listening
    assert snd.levels() == dict.fromkeys(S.NAMES, 0.0)
    snd.feed(_sine(80, 1.0, 0.5))
    lv = snd.levels()
    assert lv["bass"] > 0.9 and lv["level"] > 0.9
    assert lv["treble"] < 0.05 and lv["mid"] < 0.3, lv
    snd2 = S.SoundInput(backend="offline", clock=lambda: now[0])
    snd2.feed(_sine(8000, 1.0, 0.5))
    lv = snd2.levels()
    assert lv["treble"] > 0.9 and lv["bass"] < 0.05, lv
    now[0] += S.STALE + 0.1                            # nothing since: the input stopped
    assert snd.levels() == dict.fromkeys(S.NAMES, 0.0)


def test_sound_falls_away_and_has_its_own_gain():
    snd = S.SoundInput(backend="offline", clock=lambda: 0.0)
    snd.feed(_sine(100, 1.0, 0.03))                    # quiet (-30 dBFS) is raised to full
    assert snd.levels()["level"] > 0.9
    snd.feed(np.full(int(S.RELEASE * S.RATE), 0.0, dtype=np.float32))  # silence for one release time
    assert 0.0 < snd.levels()["level"] < 0.5           # falling away, not cut
    snd.feed(np.zeros(S.RATE, dtype=np.float32))
    assert snd.levels()["level"] == 0.0                # below the floor: silence
    snd.feed(_sine(100, 0.5, 0.0005))                  # hiss under the floor is not raised
    assert snd.levels()["level"] == 0.0
    loud = S.SoundInput(backend="offline", clock=lambda: 0.0)
    loud.feed(_sine(100, 1.0, 0.8))
    loud.feed(_sine(100, 0.5, 0.2))                    # quieter after loud: a quarter, at first
    assert 0.15 < loud.levels()["level"] < 0.4
    assert loud.status()["listening"] is False and "level" in loud.status()


def test_layers_that_follow_are_redrawn_every_frame():
    from control_interface import _moving_effect
    still = {"effects": [{"name": "Invert.fs", "inputs": {}}]}
    follows = {"effects": [{"name": "Invert.fs", "inputs": {},
                            "follow": {"amount": {"source": "beat", "depth": 1}}}]}
    assert not _moving_effect(still) and _moving_effect(follows)


def test_remotes_keep_what_an_input_follows(ci):  # noqa: F811
    follow = {"amount": {"source": "bass", "depth": 0.5}}
    ci.cell_positions[(0, 0)] = {"x": 0.5, "y": 0.5, "scale_x": 1, "scale_y": 1, "rotation": 0,
                                 "effects": [{"name": "Invert.fs", "inputs": {}, "follow": follow}]}
    ci._send_program(ci._get_layers_for_col(0))
    commands(ci)
    assert ci._remote_layer_effect(0, "amount", [0.25])
    ci._flush_remote_effects()
    sent = commands(ci, "render")[-1]["layers"][0]["effects"][0]
    assert sent == {"name": "Invert.fs", "inputs": {"amount": 0.25}, "follow": follow}
    assert ci.cell_positions[(0, 0)]["effects"][0]["follow"] == follow
    ci._set_output_effect(0, {"name": "Invert.fs", "inputs": {}, "follow": follow})
    commands(ci)
    assert ci._remote_display_effect(0, "amount", [0.75])
    assert ci.output_effects["0"][0] == {"name": "Invert.fs", "inputs": {"amount": 0.75}, "follow": follow}


def test_sound_setting_and_status(ci, monkeypatch):  # noqa: F811
    assert ci._sound_status() == {"enabled": False}
    opened = []
    monkeypatch.setattr(S.SoundInput, "start", lambda self: opened.append(self.device_name) or True)
    ci.render_thread = SimpleNamespace(sound=None)
    ci.sound_device = "Line In (USB)"
    ci._restart_sound()
    assert opened == ["Line In (USB)"] and ci.render_thread.sound is ci._sound
    st = ci._sound_status()
    assert st["enabled"] and set(S.NAMES) <= set(st)
    ci.sound_device = ""
    ci._restart_sound()
    assert ci._sound is None and ci.render_thread.sound is None


def test_preshow_says_when_effects_follow_sound_that_does_not_come():
    show = {"output": "Display 0", "sound_effects": 2, "path": "/s.vjdeck", "locked": True}
    rows = preshow.checks({"render_thread_alive": True}, show)
    assert ("warn", "2 effects follow the sound, but no sound comes in") in [r[:2] for r in rows]
    rows = preshow.checks({"sound": {"enabled": True, "listening": False, "error": "no audio inputs"}}, show)
    assert ("fail", "Sound input is on but not listening") in [r[:2] for r in rows]
    rows = preshow.checks({"sound": {"enabled": True, "listening": True, "device": "Line In"}}, show)
    assert ("ok", "Sound input listening") in [r[:2] for r in rows]
    assert not any("follow the sound" in r[1] for r in rows)


def test_preshow_counts_effects_that_follow_sound(ci):  # noqa: F811
    ci.grid_cells[(0, 0)] = "/m/a.png"
    ci.cell_positions[(0, 0)] = {"effects": [
        {"name": "Invert.fs", "inputs": {}, "follow": {"amount": {"source": "treble", "depth": 1}}},
        {"name": "Invert.fs", "inputs": {}, "follow": {"amount": {"source": "beat", "depth": 1}}}]}
    ci.output_effects = {"0": [{"name": "Wave.fs", "inputs": {}, "follow": {"amount": {"source": "bass", "depth": 1}}}]}
    assert ci._preshow_facts()["sound_effects"] == 2


tk = pytest.importorskip("tkinter")


@pytest.fixture
def root():
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def test_effect_controls_set_what_inputs_follow(root):
    import effect_ui
    got = []
    eng = SimpleNamespace(draws_effects=True, effect_errors={})
    saved = {"name": "Invert.fs", "inputs": {"amount": 0.5}, "follow": {"amount": {"source": "beat", "depth": 0.25}}}
    ec = effect_ui.EffectControls(root, saved, got.append, eng)
    assert ec.value() == saved and ec._follow_open
    src_var, depth_var, update = ec.follow_rows["amount"]
    assert src_var.get() == "Beat" and depth_var.get() == 0.25
    src_var.set("Bass")
    depth_var.set(-0.6)
    update()
    assert got[-1]["follow"] == {"amount": {"source": "bass", "depth": -0.6}}
    src_var.set(effect_ui.STEADY)
    update()
    assert "follow" not in got[-1] and ec.value() == {"name": "Invert.fs", "inputs": {"amount": 0.5}}
    ec.var.set("Mirror")                                  # another effect: nothing follows
    ec.choose()
    assert "follow" not in got[-1] and set(ec.follow_rows) == {"direction"}
    assert not ec._follow_open
    ec.follow_toggle()
    assert ec._follow_open and ec.follow_head.cget("text").startswith("▾")
    tint = effect_ui.EffectControls(root, {"name": "Tint.fs", "inputs": {}}, got.append, eng)
    assert set(tint.follow_rows) == {"amount"}            # its color does not follow
    gone = {"name": "Gone.fs", "inputs": {"a": 1}, "follow": {"a": {"source": "mid", "depth": 1.0}}}
    assert effect_ui.EffectControls(root, gone, got.append, eng).value() == gone   # kept as it was
