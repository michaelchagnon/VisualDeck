# SPDX-License-Identifier: MPL-2.0
"""Clip launch mode (Show › Clip Launch Mode): cells launched on their layers, scenes,
stops, launches on the beat or bar, the render thread waiting for a launch's time, the
borders, remotes and the show file."""
import queue
import threading
import time

import pytest

import control_interface as ci_mod
import remote_control
import render_engine as rem
import tempo as T
from test_cue_activation import ci, commands  # noqa: F401


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clips(ci):  # noqa: F811
    """The cue grid of test_cue_activation (cue 1: a video on layer 1; cue 2: the video and an
    image on layer 2; cue 3: another video on layer 1) in clip launch mode, the tempo on a
    clock the test moves."""
    c = Clock()
    ci.tempo = T.Tempo(bpm=120, clock=c)               # a beat every 0.5 s from t=100
    ci._send_program(ci._get_layers_for_col(0))       # cue 1 on the output
    commands(ci)
    ci._set_clip_mode(True)
    ci._ui_ready, ci._startup_inhibit_triggers = True, False
    return ci


def paths(layers):
    return {r: l["path"] for r, l in layers.items()}


def test_turning_it_on_keeps_the_output(clips, fixtures):
    ci = clips
    assert ci.clip_mode and ci._clips == {0: {"col": 0, "at": 0.0, "prev": None}}
    assert commands(ci, "render") == []                           # nothing changes on the output
    assert ci._clip_cell_state(0, 0) == "playing" and ci._clip_cell_state(1, 1) is None


def test_a_cell_launches_on_its_layer_and_stops_it_again(clips, fixtures):
    ci = clips
    assert ci._launch_cell(1, 1)                                  # the image of cue 2 on layer 2
    (cmd,) = commands(ci, "render")
    assert cmd["preroll"] and "at" not in cmd                     # at once
    assert paths(cmd["layers"]) == {0: fixtures["counting"], 1: fixtures["red_png"]}
    assert cmd["layers"][0]["instance"] == ci._get_layers_for_col(0)[0]["instance"]   # layer 1 plays on
    assert ci._program["col"] == 0 and ci._clip_cell_state(1, 1) == "playing"
    assert ci._launch_cell(0, 2)                                  # another video on layer 1
    (cmd,) = commands(ci, "render")
    assert paths(cmd["layers"]) == {0: fixtures["black_709"], 1: fixtures["red_png"]}
    assert ci._clip_cell_state(0, 2) == "playing" and ci._clip_cell_state(0, 0) is None
    assert ci._launch_cell(1, 1)                                  # the playing cell again: stops its layer
    (cmd,) = commands(ci, "render")
    assert paths(cmd["layers"]) == {0: fixtures["black_709"]}
    assert not ci._launch_cell(1, 0)                              # an empty cell launches nothing
    assert not ci._stop_row(1)                                    # nothing to stop
    ci._update_clip_ui()
    assert 1 not in ci._clips                                     # a stopped layer is forgotten


def test_launches_wait_for_the_next_beat_or_bar(clips, fixtures):
    ci = clips
    ci.tempo.clock.t = 100.2                                      # 0.4 beats in
    ci.launch_quantize = "beat"
    assert ci._launch_cell(1, 1)
    (cmd,) = commands(ci, "render")
    assert cmd["at"] == pytest.approx(100.5)
    assert ci._clip_cell_state(1, 1) == "queued"
    ci.tempo.clock.t = 100.3
    ci.launch_quantize = "bar"                                    # a later launch never comes first
    assert ci._launch_cell(0, 2)
    (cmd,) = commands(ci, "render")
    assert cmd["at"] == pytest.approx(102.0)                      # the bar after the launch waiting
    assert ci._clip_cell_state(0, 0) == "playing" and ci._clip_cell_state(0, 2) == "queued"
    ci._trigger_column()                                          # a re-send keeps the time
    (cmd,) = commands(ci, "render")
    assert cmd["at"] == pytest.approx(102.0) and paths(cmd["layers"])[0] == fixtures["black_709"]
    assert ci._stop_row(1)
    assert ci._clip_cell_state(1, 1) == "stopping"
    ci.tempo.clock.t = 102.0
    assert ci._clip_cell_state(0, 2) == "playing" and ci._clip_cell_state(1, 1) is None


def test_scenes_go_and_back(clips, fixtures):
    ci = clips
    started = []
    ci._cue_started = lambda col: started.append(col)
    ci._trigger_go()                                              # GO: the next scene
    (cmd,) = commands(ci, "render")
    assert paths(cmd["layers"]) == {0: fixtures["counting"], 1: fixtures["red_png"]}
    assert ci.active_col == 1 and started == [1] and ci.transition_thread.started == []   # no fade
    assert ci._clips[0]["prev"] == 0 and ci._clips[1] == {"col": 1, "at": pytest.approx(100.0), "prev": None}
    ci._go_to_cue(2)                                              # a cue by remote or a click: its scene
    (cmd,) = commands(ci, "render")
    assert paths(cmd["layers"]) == {0: fixtures["black_709"]}       # layer 2 has nothing there: it stops
    assert 1 not in ci._clips                                     # stopped at once, so forgotten
    ci._go_back()
    (cmd,) = commands(ci, "render")
    assert ci.active_col == 1 and set(cmd["layers"]) == {0, 1}
    ci.launch_quantize = "bar"
    ci.tempo.clock.t = 100.1
    ci._trigger_go()
    assert commands(ci, "render")[-1]["at"] == pytest.approx(102.0)
    assert started[-1] == 1 and ci.root.calls                     # the cue's start waits for its bar
    ci._blackout()                                     # Blackout while a launch waits: a cut to black
    assert ci._clips == {} and ci.transition_thread.started == []
    assert commands(ci, "render")[-1]["layers"] == {}


def test_the_scene_uses_the_preloaded_decoders(clips):
    ci = clips
    ci._update_active_players()
    pre = ci._reserved_activation.get(1)
    assert pre is not None
    ci._launch_scene(1)
    assert ci._live_activation == {1: pre}


def test_no_edits_wait_in_clip_mode_and_off_brings_cues_back(clips, fixtures):
    ci = clips
    ci._launch_cell(1, 1)
    commands(ci)
    assert not ci._live_edits_pending()
    ci._set_clip_mode(False)
    assert not ci.clip_mode and ci._clips == {}
    assert commands(ci, "render") == []                           # the output stays as it is
    ci._trigger_go()                                              # cues as usual: a fade
    assert ci.transition_thread.started


def test_saved_with_the_show(clips, tmp_path):
    ci = clips
    ci.launch_quantize = "beat"
    data = ci._build_save_data(str(tmp_path / "s.vjdeck"))
    assert data["tempo"]["clip_mode"] is True and data["tempo"]["launch"] == "beat"
    ci._set_clip_mode(False)
    assert "clip_mode" not in ci._build_save_data(str(tmp_path / "s.vjdeck"))["tempo"]


def test_remote_launch_and_stop(clips, fixtures):
    ci = clips
    assert remote_control.parse("/visualdeck/launch", [2, 2]) == ("launch", (2, 2))
    assert remote_control.parse("/visualdeck/launch", ["2", "3"]) == ("launch", (2, 3))
    assert remote_control.parse("/visualdeck/launch", [2]) is None
    assert remote_control.parse("/visualdeck/launch", [0, 1]) is None
    assert remote_control.parse("/visualdeck/stop_layer", [2]) == ("stop_layer", 2)
    assert remote_control.parse("/visualdeck/stop_layer", []) is None
    ci._ui_ready = True
    ci._handle_remote_command("launch", (2, 2))
    (cmd,) = commands(ci, "render")
    assert paths(cmd["layers"])[1] == fixtures["red_png"]
    ci._handle_remote_command("stop_layer", 2)
    (cmd,) = commands(ci, "render")
    assert 1 not in cmd["layers"]
    ci._set_clip_mode(False)
    ci._handle_remote_command("launch", (2, 2))                   # ignored outside clip launch mode
    assert commands(ci, "render") == []


def test_clicks_launch_also_while_locked(clips, fixtures):
    ci = clips
    ci._cleanup_drag = lambda: None
    ci._notice = None
    ci.edit_locked = True
    ci.drag_motion_detected, ci.drag_data = False, {"row": 1, "col": 1}
    ci._on_cell_drop(None)
    (cmd,) = commands(ci, "render")
    assert paths(cmd["layers"])[1] == fixtures["red_png"]
    ci.drag_motion_detected, ci.drag_data = True, {"row": 1, "col": 1}
    ci.root.bell = lambda: None
    ci._refresh_cue_clock = lambda: None
    ci._on_cell_drop(None)                                        # a move while locked: refused
    assert commands(ci, "render") == [] and ci._notice
    ci.edit_locked = False
    ci._start_cell_drag(1, 0)                                     # an empty cell stops its layer
    (cmd,) = commands(ci, "render")
    assert 1 not in cmd["layers"]


def test_the_render_thread_waits_for_the_launch_time(fixtures):
    from test_player_instances import vlayer, wait_for
    eng = rem.BaseRenderEngine(media_manager=None, mode="opengl")
    rt = ci_mod.RenderThread(eng, queue.Queue(), queue.Queue(maxsize=1), threading.Event())
    try:
        playing = vlayer(fixtures["counting"], 1)
        eng.update_layers({0: playing})
        rt.current_render_state["layers"] = {0: playing}
        new = vlayer(fixtures["counting"], 2, row=1)
        at = time.perf_counter() + 0.6
        rt._begin_preroll({"action": "render", "preroll": True, "layers": {0: playing, 1: new}, "at": at,
                           "transition_state": {"active": False}})
        p = eng.active_players[eng.source_key(new)]["player"]
        assert wait_for(lambda: p.frames_decoded >= 1) and p.held
        assert not rt._preroll_ready(), "ready, but not its time yet"
        assert wait_for(lambda: rt._preroll_ready(), timeout=2)
        assert time.perf_counter() >= at
        rt._commit_preroll()
        assert "at" not in rt.current_render_state and not p.held
    finally:
        eng.stop_players(list(eng.active_players))
