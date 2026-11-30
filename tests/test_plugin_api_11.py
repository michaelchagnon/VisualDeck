# SPDX-License-Identifier: MPL-2.0
"""Plugin API 1.1 (plugin_ui.PluginApp, plugins.PluginAPI): the cue list, cue timecodes, a
timecode a plugin feeds, Start From by position, health, and data saved with the show."""
import json
import queue
import time

import plugin_ui
import plugins
import timecode
from test_cue_activation import ci, commands  # noqa: F401


def app_of(ci):  # noqa: F811
    ci._plugin_calls = queue.Queue()
    return plugin_ui.PluginApp(ci)


def test_cues_and_their_timecodes(ci):  # noqa: F811
    app = app_of(ci)
    ci.plugin_manager = object()                      # with plugins, the status is kept up to date
    app.set_cue_timecode(2, "1:00:12:00")
    app.set_cue_timecode(3, "not a time")
    app.set_cue_timecode(9999, "01:00:00:00")
    plugin_ui.drain_calls(ci)
    assert ci.cue_settings["1"]["timecode"] == "01:00:12:00" and "2" not in ci.cue_settings
    ci._web_status = ci._build_web_status()
    cues = app.cues()
    assert cues[1]["timecode"] == "01:00:12:00" and cues[1]["number"] == 2 and cues[0]["timecode"] is None
    assert cues[0]["has_media"] and not cues[5]["has_media"]
    app.set_cue_timecode(2, None)
    plugin_ui.drain_calls(ci)
    assert "1" not in ci.cue_settings


def test_the_show_follows_a_timecode_a_plugin_feeds(ci, monkeypatch):  # noqa: F811
    app = app_of(ci)
    ci.cue_settings["2"] = {"timecode": "00:00:10:00"}
    went = []
    ci._go_to_cue = lambda col: went.append(col)
    ci._refresh_ready = lambda: None
    app.feed_timecode((0, 0, 9, 20, 1))
    assert ci._timecode_source()[0] == "plugin"
    ci._timecode_tick()                               # the first time is a start
    app.feed_timecode((0, 0, 10, 1, 1))
    assert ci._timecode_tick() == 2 and went == [2]   # ran through cue 3's time
    app.feed_timecode((0, 0, 30, 0, 1))
    assert ci._timecode_tick() is None                # a jump fires nothing
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 2.0)
    assert ci._timecode_source()[0] == "mtc"          # not fed for a second: not followed
    app.feed_timecode(None)
    assert ci._plugin_timecode is None


def test_start_from_by_position_and_health(ci):  # noqa: F811
    app = app_of(ci)
    got = []
    ci._remote_queue = queue.Queue()
    app.start_from_at(2, 12.5)
    assert ci._remote_queue.get_nowait()[:2] == ("start_from_at", (2, 12.5))
    assert app.health() == {"level": "none", "reasons": ["no data yet"]}
    ci._health_brief = {"level": "warn", "reasons": ["3 late frames"]}
    h = app.health()
    h["reasons"].append("changed")
    assert app.health() == {"level": "warn", "reasons": ["3 late frames"]} and not got


def test_plugin_data_is_saved_with_the_show(ci, tmp_path):  # noqa: F811
    app = app_of(ci)
    mgr = plugins.PluginManager(dirs=[], app=app)
    p = plugins.Plugin(str(tmp_path), {"id": "org.example.timeline", "name": "T"})
    api = plugins.PluginAPI(mgr, p)
    assert api.show_data() == {}
    api.set_show_data({"length": 300, "marks": [1.5, 9]})
    api.set_show_data({"bad": object()})              # not JSON: refused, the old data kept
    plugin_ui.drain_calls(ci)
    assert api.show_data() == {"length": 300, "marks": [1.5, 9]}
    d = api.show_data()
    d["length"] = 1
    assert api.show_data()["length"] == 300           # a copy
    path = str(tmp_path / "s.vjdeck")
    data = ci._build_save_data(path)
    assert data["plugin_data"] == {"org.example.timeline": {"length": 300, "marks": [1.5, 9]}}
    data = json.loads(json.dumps(data))
    data["plugin_data"]["org.other"] = {"kept": True}  # a plugin not installed here: kept as it was
    ci.plugin_data = {}
    for name in ("_build_media_list", "_build_grid", "_initialize_render_engine", "_on_toggle_presentation_mode"):
        setattr(ci, name, lambda *a, **k: None)
    ci._apply_project_data(data, path)
    assert ci.plugin_data == {"org.example.timeline": {"length": 300, "marks": [1.5, 9]}, "org.other": {"kept": True}}
    api.set_show_data({})
    plugin_ui.drain_calls(ci)
    assert "org.example.timeline" not in ci.plugin_data
    assert plugins.API_TEXT == "1.1" and timecode.clean("1:2:3:4") is None
