# SPDX-License-Identifier: MPL-2.0
"""Layer animation (animation.py) and how the render thread plays it."""
import queue
import threading

import pytest

import animation as A
import control_interface as ci_mod
import layer_mask as lm
import remote_control


def layer(anim=None, **kw):
    out = {"path": "a.png", "order": kw.pop("order", 0), "act": kw.pop("act", 1), "screens": [0],
           "position": {"x": 0.5, "y": 0.5, "scale_x": 1.0, "scale_y": 1.0, "rotation": 0.0}, "opacity": 1.0}
    if anim is not None:
        out["anim"] = anim
    out.update(kw)
    return out


def pos(l):
    return round(l["position"]["x"], 4), round(l["position"]["y"], 4)


# --- cleaning ---------------------------------------------------------------------------------

def test_clean_keeps_what_is_valid_and_drops_the_rest():
    assert A.clean(None) is None and A.clean({}) is None and A.clean({"in": {"type": "none"}}) is None
    a = A.clean({"in": {"type": "fly", "from": "point", "point": [0.1, 9], "duration": -3, "delay": "x",
                        "ease": "wobble", "on": "never"},
                 "out": {"type": "wipe", "to": "point", "on": "time", "at": 1e9},
                 "keys": [{"t": 2, "x": 0.9}, {"t": 1, "opacity": 3}, {"t": 5}, "junk"], "loop": True})
    assert a["in"] == {"type": "fly", "duration": 0.0, "ease": "out", "on": "start", "from": "point",
                       "point": [0.1, 3.0], "delay": 0.0}
    assert a["out"]["to"] == "left"                       # a point only for Fly
    assert a["out"]["at"] == A.MAX_SECONDS
    assert [k["t"] for k in a["keys"]] == [1.0, 2.0] and a["keys"][0]["opacity"] == 1.0
    assert a["loop"] is True
    assert "loop" not in A.clean({"keys": [{"t": 0, "x": 0.2}], "loop": True})      # nothing to loop over
    assert A.clean({"keys": {"t": 1}}) is None


def test_easing_ends_at_zero_and_one():
    for name in A.EASES:
        assert A.ease(name, 0.0) == pytest.approx(0.0, abs=1e-9)
        assert A.ease(name, 1.0) == pytest.approx(1.0, abs=1e-9)
    assert A.ease("out_back", 0.6) > 1.0                  # overshoots
    assert A.ease("in", 0.5) < 0.5 < A.ease("out", 0.5)


# --- entrances and exits ------------------------------------------------------------------------

@pytest.mark.parametrize("side,start", [("left", (-0.26, 0.5)), ("right", (1.26, 0.5)),
                                         ("top", (0.5, -0.26)), ("bottom", (0.5, 1.26))])
def test_fly_starts_just_outside_the_edge(side, start):
    l = layer({"in": {"type": "fly", "from": side, "duration": 2, "ease": "linear"}})
    assert pos(A.apply(l, 0.0, extent=[0.25, 0.25])) == start
    mid = pos(A.apply(l, 1.0, extent=[0.25, 0.25]))
    assert mid == pytest.approx(((start[0] + 0.5) / 2, (start[1] + 0.5) / 2))
    assert pos(A.apply(l, 2.0, extent=[0.25, 0.25])) == (0.5, 0.5)


def test_fly_from_a_point_push_and_slide():
    l = layer({"in": {"type": "fly", "from": "point", "point": [0.1, 0.9], "duration": 1, "ease": "linear"}})
    assert pos(A.apply(l, 0)) == (0.1, 0.9)
    l = layer({"in": {"type": "push", "from": "right", "duration": 1, "ease": "linear"}})
    assert pos(A.apply(l, 0)) == (1.5, 0.5)                          # one whole display away
    l = layer({"in": {"type": "slide", "from": "bottom", "duration": 1, "ease": "linear"}})
    s = A.apply(l, 0.5)
    assert pos(s) == (0.5, 0.55) and s["opacity"] == pytest.approx(0.5)


def test_fade_zoom_spin_and_delay():
    l = layer({"in": {"type": "fade", "duration": 1, "delay": 1, "ease": "linear"}})
    assert A.apply(l, 0.5)["opacity"] == 0.0                         # waiting for its delay
    assert A.apply(l, 1.5)["opacity"] == pytest.approx(0.5)
    l = layer({"in": {"type": "zoom", "duration": 1, "ease": "linear"}})
    assert A.apply(l, 0.25)["position"]["scale_x"] == pytest.approx(0.25)
    assert A.apply(l, 0)["position"]["scale_x"] > 0                  # never exactly nothing
    l = layer({"in": {"type": "spin", "duration": 1, "ease": "linear"}})
    s = A.apply(l, 0.5)
    assert s["position"]["rotation"] == pytest.approx(-180) and s["position"]["scale_y"] == pytest.approx(0.5)


def test_wipe_and_iris_are_masks_from_hidden_to_whole():
    l = layer({"in": {"type": "wipe", "from": "left", "duration": 1, "ease": "linear"}})
    m0 = lm.layer_mask(A.apply(l, 0.0))
    assert lm.factor(0.5, 0.5, m0, 100, 100) == 0.0                  # all hidden
    mid = lm.layer_mask(A.apply(l, 0.5))
    assert lm.factor(0.2, 0.5, mid, 100, 100) == 1.0 and lm.factor(0.8, 0.5, mid, 100, 100) == 0.0
    near = lm.layer_mask(A.apply(l, 0.999))
    assert min(lm.factor(u, v, near, 100, 100) for u in (0.0, 0.999) for v in (0.0, 0.999)) > 0.99
    assert "mask" not in A.apply(l, 1.0)                              # done: the layer's own (none)
    l = layer({"in": {"type": "iris", "duration": 1, "ease": "linear"}})
    assert A.apply(l, 0.0)["opacity"] == 0.0                          # not even its middle
    m = lm.layer_mask(A.apply(l, 0.4))
    assert lm.factor(0.5, 0.5, m, 100, 100) == 1.0 and lm.factor(0.02, 0.02, m, 100, 100) == 0.0
    end = lm.layer_mask(A.apply(l, 0.999))
    assert lm.factor(0.001, 0.001, end, 160, 90) > 0.99               # the corners too


def test_a_rectangle_mask_of_its_own_is_kept_during_a_wipe():
    l = layer({"in": {"type": "wipe", "from": "left", "duration": 1, "ease": "linear"}},
              mask={"shape": "rect", "top": 0.3})
    m = lm.layer_mask(A.apply(l, 0.5))
    assert lm.factor(0.2, 0.1, m, 100, 100) == 0.0 and lm.factor(0.2, 0.7, m, 100, 100) == 1.0


def test_exits_at_a_time_when_leaving_and_by_remote():
    l = layer({"out": {"type": "fly", "to": "top", "duration": 1, "on": "time", "at": 3, "ease": "linear"}})
    assert pos(A.apply(l, 2.9, extent=[0.25, 0.25])) == (0.5, 0.5)
    assert pos(A.apply(l, 3.5, extent=[0.25, 0.25])) == pytest.approx((0.5, 0.12))
    assert A.apply(l, 4.5)["opacity"] == 0.0                         # out for the rest of the cue
    l = layer({"out": {"type": "fade", "duration": 2, "on": "leave", "ease": "linear"}})
    assert A.apply(l, 10)["opacity"] == 1.0
    assert A.apply(l, 11, exit_t=10)["opacity"] == pytest.approx(0.5)
    plain = layer()
    assert A.apply(plain, 5) is plain                                 # nothing to do: the same dict
    assert A.apply(plain, 5.25, triggers={"out": 5.0})["opacity"] == pytest.approx(0.5)    # a half-second fade


def test_an_entrance_by_remote_waits_hidden():
    l = layer({"in": {"type": "fade", "duration": 1, "on": "remote", "ease": "linear"}})
    assert A.apply(l, 20)["opacity"] == 0.0
    assert A.apply(l, 20.5, triggers={"in": 20})["opacity"] == pytest.approx(0.5)
    assert not A.moving(l, 20) and A.moving(l, 20.5, triggers={"in": 20})


def test_keyframes_interpolate_hold_and_loop():
    l = layer({"keys": [{"t": 1, "x": 0.2, "opacity": 0.0}, {"t": 3, "x": 0.6, "opacity": 1.0, "ease": "linear"}]})
    assert pos(A.apply(l, 0))[0] == 0.2 and A.apply(l, 0)["opacity"] == 0.0
    assert pos(A.apply(l, 2))[0] == pytest.approx(0.4)
    assert pos(A.apply(l, 9))[0] == 0.6
    assert A.moving(l, 2) and not A.moving(l, 9)
    l["anim"]["loop"] = True
    assert pos(A.apply(l, 5))[0] == pytest.approx(0.4) and A.moving(l, 1000)
    # an entrance on top of the keys: a fly ends at the keyed position
    l = layer({"in": {"type": "fly", "from": "left", "duration": 1, "ease": "linear"},
               "keys": [{"t": 0, "x": 0.3}]})
    assert pos(A.apply(l, 1.0))[0] == pytest.approx(0.3)


def test_summary_text():
    assert A.summary(None) == "None"
    assert A.summary({"in": {"type": "fly", "from": "left"}, "out": {"type": "fade"},
                      "keys": [{"t": 0, "x": 0.5}]}) == "Fly in from left, fade out, 1 keyframe"


# --- the render thread -------------------------------------------------------------------------

class Engine:
    def __init__(self):
        self.window = None
        self.monitors = []
        self.preroll_keep = set()
        self.active_players = {}
        self.stopped = []
        self.drawn = []

    def source_key(self, layer):
        return layer.get("instance") or layer.get("path")

    def stop_players(self, keys):
        self.stopped.append(set(keys))

    def update_layers(self, layers, force_restart_paths=None):
        pass


def rt():
    return ci_mod.RenderThread(Engine(), queue.Queue(), queue.Queue(maxsize=1), threading.Event())


def render(r, layers=None, ts=None, now=None):
    if now is not None:
        r.clock = lambda: now
    return r._apply_command({"action": "render", "layers": layers or {},
                             "transition_state": ts or {"active": False}})


def test_nothing_animated_draws_the_state_as_it_is():
    r = rt()
    layers = {0: layer()}
    render(r, layers)
    out, ts, moving = r._animate(r.current_render_state, 1.0)
    assert out is r.current_render_state["layers"] and not moving


def test_an_entrance_plays_from_the_cue_start_and_an_update_does_not_restart_it():
    r = rt()
    fly = {"in": {"type": "fade", "duration": 2, "ease": "linear"}}
    render(r, {0: layer(fly)})
    out, _, moving = r._animate(r.current_render_state, 100.0)
    assert out[0]["opacity"] == 0.0 and moving
    render(r, {0: layer(fly)})                                   # Update Output: same activation
    out, _, _ = r._animate(r.current_render_state, 101.0)
    assert out[0]["opacity"] == pytest.approx(0.5)
    render(r, {0: layer(fly, act=2)})                            # GO again: a new activation
    out, _, _ = r._animate(r.current_render_state, 102.0)
    assert out[0]["opacity"] == 0.0


def test_an_exit_when_leaving_stays_on_top_of_the_next_cue_until_it_ends():
    r = rt()
    leaving = layer({"out": {"type": "fade", "duration": 1, "ease": "linear", "on": "leave"}}, order=2,
                    path="title.png")
    r._animate({"layers": {2: leaving}, "transition_state": {"active": False}}, 0.0)
    render(r, {2: leaving}, now=0.0)
    r._animate(r.current_render_state, 5.0)
    render(r, {0: layer(act=2, path="next.png")}, now=5.0)     # a cut to the next cue
    out, _, moving = r._animate(r.current_render_state, 5.5)
    over = [l for l in out.values() if l["path"] == "title.png"]
    assert len(over) == 1 and over[0]["order"] >= 10000 and moving
    assert over[0]["opacity"] == pytest.approx(0.5, abs=0.05)
    out, _, _ = r._animate(r.current_render_state, 6.2)
    assert [l["path"] for l in out.values()] == ["next.png"]


def test_an_exit_during_a_fade_is_drawn_over_both_cues_not_faded():
    r = rt()
    leaving = layer({"out": {"type": "fly", "to": "left", "duration": 2, "on": "leave"}}, path="t.png")
    other = layer(order=1, path="bg.png")
    render(r, {0: leaving, 1: other}, now=0.0)
    r._animate(r.current_render_state, 0.0)
    ts = {"active": True, "progress": 0.1, "from": {0: leaving, 1: other}, "to": {0: layer(act=2, path="n.png")}}
    render(r, {}, ts, now=0.5)
    _, new_ts, moving = r._animate(r.current_render_state, 1.0)
    assert [l["path"] for l in new_ts["from"].values()] == ["bg.png"]
    assert [l["path"] for l in new_ts["over"].values()] == ["t.png"] and moving


def test_a_video_leaving_with_an_exit_keeps_its_decoder_until_the_exit_ends():
    r = rt()
    vid = layer({"out": {"type": "fade", "duration": 1, "on": "leave"}}, path="clip.mp4", instance="@1:0:0|clip.mp4")
    render(r, {0: vid}, now=0.0)
    r._animate(r.current_render_state, 0.0)
    render(r, {0: layer(act=2, path="next.png")}, now=0.0)
    assert "@1:0:0|clip.mp4" in r.re.anim_keep
    r._animate(r.current_render_state, 0.5)
    r._animate(r.current_render_state, 1.2)
    assert "@1:0:0|clip.mp4" not in r.re.anim_keep
    assert {"@1:0:0|clip.mp4"} in r.re.stopped


def test_remote_triggers_reach_the_layer_of_that_row():
    r = rt()
    waiting = {"in": {"type": "fade", "duration": 1, "on": "remote", "ease": "linear"}}
    render(r, {0: layer(waiting), 1: layer(waiting, order=1, path="b.png")}, now=0.0)
    r._animate(r.current_render_state, 0.0)
    r.clock = lambda: 2.0
    assert r._apply_command({"action": "anim_trigger", "row": 1, "which": "in"})
    t = next(iter(r._anim_triggers.values()))["in"]
    out, _, _ = r._animate(r.current_render_state, t + 0.5)
    assert out[0]["opacity"] == 0.0 and out[1]["opacity"] == pytest.approx(0.5, abs=0.05)
    r._apply_command({"action": "anim_trigger", "row": None, "which": "out"})
    assert all("out" in v for v in r._anim_triggers.values())


def test_start_from_starts_the_animation_that_far_in():
    r = rt()
    l = layer({"in": {"type": "fade", "duration": 4, "ease": "linear"}}, anim_t0=3.0)
    render(r, {0: l})
    out, _, _ = r._animate(r.current_render_state, 50.0)
    assert out[0]["opacity"] == pytest.approx(0.75)


def test_remote_commands_parse():
    assert remote_control.parse("/visualdeck/layer_in", []) == ("layer_in", None)
    assert remote_control.parse("/visualdeck/layer_out", [2]) == ("layer_out", 2)
    assert remote_control.parse("/visualdeck/layer_out", ["all"]) == ("layer_out", None)
    assert remote_control.parse("/visualdeck/layer_out", [0]) is None
    assert remote_control.parse("/visualdeck/layer_in", [1, 2]) is None


def test_balanced_mode_draws_exits_over_a_fade_and_never_caches_animated_layers(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from PIL import Image
    import render_engine as rem
    pygame.display.init()
    pygame.display.set_mode((1, 1))
    try:
        paths = {}
        for name, rgb in (("b", (0, 0, 255)), ("g", (0, 255, 0)), ("r", (255, 0, 0))):
            paths[name] = str(tmp_path / f"{name}.png")
            Image.new("RGBA", (40, 30), rgb + (255,)).save(paths[name])
        eng = rem.PygameRenderEngine(media_manager=None, mode="cpu")
        full = {"x": 0.5, "y": 0.5, "scale_x": 1.0, "scale_y": 1.0}
        small = {"x": 0.5, "y": 0.5, "scale_x": 0.25, "scale_y": 0.25}
        frm = eng._render_layers_to_surface({0: {"path": paths["b"], "order": 0, "position": full}}, (40, 30))
        to = eng._render_layers_to_surface({0: {"path": paths["g"], "order": 0, "position": full}}, (40, 30))
        mixed = eng.get_transition_frame(frm, to, 0.5, (0.5, 0.5))
        out = eng._with_over(mixed, {"x": {"path": paths["r"], "order": 10000, "position": small}}, (40, 30))
        assert tuple(out.get_at((20, 15)))[:3] == (255, 0, 0)
        corner = tuple(out.get_at((1, 1)))[:3]
        assert abs(corner[1] - 128) <= 2 and abs(corner[2] - 127) <= 2 and corner[0] == 0
        assert eng._with_over(mixed, None, (40, 30)) is mixed
        assert not eng.is_cue_static({0: {"path": paths["r"], "anim": {"keys": []}}})
        assert eng.is_cue_static({0: {"path": paths["r"]}})
    finally:
        pygame.display.quit()
