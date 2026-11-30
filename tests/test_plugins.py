# SPDX-License-Identifier: MPL-2.0
"""Plugins (plugins.py): finding, loading, guarding, sources, installing."""
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np
import pytest

import edition
import live_source
import plugins
import render_engine
from ring_buffer import FastRingBuffer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "docs", "examples", "plugins", "moving_bars")


def make_plugin(base, pid, code="def register(api):\n    pass\n", **manifest):
    folder = base / pid
    folder.mkdir(parents=True)
    m = {"id": pid, "name": pid.title(), "version": "1.0", "api": "1.0", "entry": "main.py"}
    m.update(manifest)
    (folder / "plugin.json").write_text(json.dumps(m))
    (folder / "main.py").write_text(code)
    return folder


@pytest.fixture(autouse=True)
def clean_globals():
    yield
    plugins.ACTIVE = None
    live_source.PLUGIN_SCHEMES.clear()


def test_the_example_plugin_loads_and_adds_what_it_says(tmp_path):
    shutil.copytree(EXAMPLE, tmp_path / "moving_bars")
    mgr = plugins.PluginManager(dirs=[str(tmp_path)]).load_all()
    p = mgr.plugins["org.visualdeck.example.moving-bars"]
    assert p.state == "loaded", p.message
    assert "bars" in mgr.sources and p.contributions[0] == "source bars://"
    assert "org.visualdeck.example.moving-bars:log" in mgr.cue_actions
    assert [m["label"] for m in mgr.menu_items] == ["Moving Bars: say hello"]
    assert mgr.discover_sources() == [("bars://8", "8 moving bars", "Moving bars"),
                                      ("bars://4", "4 moving bars", "Moving bars")]
    assert mgr.health_line() == "1 of 1 running" and mgr.problems() == []


def test_manifest_problems_are_reported_not_raised(tmp_path):
    make_plugin(tmp_path, "noapi", api="one")
    make_plugin(tmp_path, "future", api="2.0")
    make_plugin(tmp_path, "newer-minor", api=f"1.{plugins.API_VERSION[1] + 1}")
    make_plugin(tmp_path, "escape", entry="../outside.py")
    make_plugin(tmp_path, "elsewhere", platforms=["no-such-os"])
    (tmp_path / "badjson").mkdir()
    (tmp_path / "badjson" / "plugin.json").write_text("{nope")
    (tmp_path / "no-manifest").mkdir()                                   # not a plugin: ignored
    mgr = plugins.PluginManager(dirs=[str(tmp_path)]).load_all()
    st = {pid: p.state for pid, p in mgr.plugins.items()}
    assert st["future"] == "incompatible" and st["newer-minor"] == "incompatible"
    assert st["elsewhere"] == "other platform"
    assert st["?noapi"] == "error" and st["?escape"] == "error" and st["?badjson"] == "error"
    assert "no-manifest" not in str(st)
    assert "inside the plugin's folder" in mgr.plugins["?escape"].message
    assert "1 of" not in (mgr.health_line() or "")                      # none running


def test_a_failing_register_leaves_nothing_behind(tmp_path):
    make_plugin(tmp_path, "half", code=(
        "def register(api):\n"
        "    api.add_source('half', object, label='Half')\n"
        "    api.add_menu_item('Half item', print)\n"
        "    raise RuntimeError('broken on purpose')\n"))
    make_plugin(tmp_path, "whole", code="def register(api):\n    api.add_source('whole', object, label='W')\n")
    mgr = plugins.PluginManager(dirs=[str(tmp_path)]).load_all()
    assert mgr.plugins["half"].state == "error" and "broken on purpose" in mgr.plugins["half"].message
    assert set(mgr.sources) == {"whole"} and mgr.menu_items == []
    assert mgr.problems() == [("Half", mgr.plugins["half"].message)]


def test_disabled_and_taken_schemes(tmp_path):
    make_plugin(tmp_path, "off", code="raise SystemExit('must not even be imported')\n")
    make_plugin(tmp_path, "thief", code="def register(api):\n    api.add_source('udp', object, label='x')\n")
    mgr = plugins.PluginManager(dirs=[str(tmp_path)], disabled=["off"],
                                reserved_schemes=live_source.SCHEMES).load_all()
    assert mgr.plugins["off"].state == "disabled"
    assert mgr.plugins["thief"].state == "error" and "already taken" in mgr.plugins["thief"].message


def test_a_later_folder_replaces_an_earlier_plugin(tmp_path):
    a, b = tmp_path / "shipped", tmp_path / "user"
    make_plugin(a, "same", version="1.0")
    make_plugin(b, "same", version="2.0")
    mgr = plugins.PluginManager(dirs=[str(a), str(b)]).load_all()
    assert mgr.plugins["same"].version == "2.0"


def test_professional_plugins_need_a_license_with_their_feature(tmp_path):
    make_plugin(tmp_path, "pro-any", edition="professional")
    make_plugin(tmp_path, "pro-timeline", edition="professional", feature="timeline")
    community = plugins.PluginManager(dirs=[str(tmp_path)]).load_all()
    assert {p.state for p in community.plugins.values()} == {"unlicensed"}
    lic = edition.Status(edition.PROFESSIONAL, "Valid.", {"features": ["backup_takeover"]})
    partly = plugins.PluginManager(dirs=[str(tmp_path)], edition=lic).load_all()
    assert partly.plugins["pro-any"].state == "loaded"
    assert partly.plugins["pro-timeline"].state == "unlicensed"
    assert "with timeline" in partly.plugins["pro-timeline"].message
    full = plugins.PluginManager(dirs=[str(tmp_path)],
                                 edition=edition.Status(edition.PROFESSIONAL, "Valid.", {})).load_all()
    assert {p.state for p in full.plugins.values()} == {"loaded"}


def test_events_and_controls_are_guarded(tmp_path):
    make_plugin(tmp_path, "listener", code=(
        "seen = []\n"
        "def register(api):\n"
        "    api.on('cue', lambda **kw: seen.append(kw))\n"
        "    api.on('cue', lambda **kw: 1 / 0)\n"
        "    api.add_control('ctl', lambda: seen.append('start'), lambda: seen.append('stop'))\n"))
    mgr = plugins.PluginManager(dirs=[str(tmp_path)]).load_all()
    mgr.emit("cue", col=2, number="3", name="Finale")
    mgr.start_controls()
    mgr.stop_controls()
    p = mgr.plugins["listener"]
    assert p.module.seen == [{"col": 2, "number": "3", "name": "Finale"}, "start", "stop"]
    assert p.error_count == 1 and "ZeroDivisionError" in p.errors[-1][2] and p.errors[-1][1] == "event cue"
    assert "1 error" in p.status_text() and "Listener: ZeroDivisionError" in mgr.health_line()
    with pytest.raises(plugins.PluginError):
        plugins.PluginAPI(mgr, p).on("no-such-event", print)


def test_settings_have_types_and_defaults(tmp_path):
    make_plugin(tmp_path, "cfg", code=(
        "def register(api):\n"
        "    api.declare_settings([\n"
        "        {'key': 'host', 'label': 'Host', 'type': 'text', 'default': '10.0.0.1'},\n"
        "        {'key': 'port', 'label': 'Port', 'type': 'int', 'default': 4352},\n"
        "        {'key': 'on', 'label': 'On', 'type': 'bool', 'default': False},\n"
        "        {'key': 'mode', 'label': 'Mode', 'type': 'choice', 'default': 'a', 'choices': ['a', 'b']}])\n"
        "    global API\n"
        "    API = api\n"))
    saved = {"cfg": {"port": "4353", "on": "yes", "mode": "zzz"}}
    mgr = plugins.PluginManager(dirs=[str(tmp_path)], saved_settings=saved).load_all()
    api = mgr.plugins["cfg"].module.API
    assert api.settings() == {"host": "10.0.0.1", "port": 4353, "on": True, "mode": "a"}
    with pytest.raises(plugins.PluginError):
        plugins.clean_fields([{"key": "x", "type": "colour"}])


def test_frames_from_plugins_in_every_render_mode():
    rgb = np.zeros((2, 3, 3), np.uint8)
    rgb[..., 0] = 200                                                # red
    item = render_engine.plugin_frame_item(rgb, "rgb", "yuv")
    assert item["format"] == "rgba" and item["rgba"].shape == (2, 3, 4) and tuple(item["rgba"][0, 0]) == (200, 0, 0, 255)
    data, size = render_engine.plugin_frame_item(rgb, "rgb", "pygame")
    assert size == (3, 2) and tuple(np.frombuffer(data, np.uint8)[:4]) == (0, 0, 200, 255)    # BGRA
    bgr = render_engine.plugin_frame_item(rgb, "rgb", "numpy")
    assert bgr.shape == (2, 3, 3) and tuple(bgr[0, 0]) == (0, 0, 200)
    bgra = np.dstack([rgb[..., ::-1], np.full((2, 3), 128, np.uint8)])
    keep = render_engine.plugin_frame_item(bgra, "bgra", "numpy")
    assert keep.shape == (2, 3, 4) and tuple(keep[0, 0]) == (0, 0, 200, 128)                  # alpha kept
    assert tuple(render_engine.plugin_frame_item(bgra, "bgra", "yuv")["rgba"][0, 0]) == (200, 0, 0, 128)
    assert tuple(render_engine.plugin_frame_item(bgra, "bgra", "rgb")[0, 0]) == (200, 0, 0)
    for bad in (rgb.astype(np.float32), rgb[..., :2], np.zeros((4, 4), np.uint8)):
        with pytest.raises(ValueError):
            render_engine.plugin_frame_item(bad, "rgb", "yuv")
    with pytest.raises(ValueError):
        render_engine.plugin_frame_item(rgb, "yuv422", "yuv")


def _loaded_example(tmp_path):
    shutil.copytree(EXAMPLE, tmp_path / "moving_bars")
    mgr = plugins.PluginManager(dirs=[str(tmp_path)]).load_all()
    plugins.ACTIVE = mgr
    for scheme, s in mgr.sources.items():
        live_source.register_scheme(scheme, s["label"])
    return mgr


def test_plugin_scheme_is_a_live_source(tmp_path):
    _loaded_example(tmp_path)
    assert live_source.is_live("bars://8") and live_source.is_plugin("bars://8")
    assert not live_source.is_device("bars://8") and live_source.label("bars://8") == "Moving bars 8"
    assert live_source.clean(" bars://4 ") == "bars://4"
    res = live_source.probe("bars://4", timeout=2)
    assert res["ok"] and (res["width"], res["height"]) == (640, 360) and res["codec"] == "Moving bars"
    assert res["preview"] is not None and res["preview"].size[0] <= 320
    live_source.PLUGIN_SCHEMES.clear()
    assert not live_source.is_live("bars://8")


def test_player_shows_a_plugin_source_and_reconnects(tmp_path):
    mgr = _loaded_example(tmp_path)
    q = FastRingBuffer(4)
    player = render_engine.PluginSourcePlayer("bars://8", q, mgr.source_for("bars://8"), output_format="yuv")
    player.start()
    try:
        deadline = time.monotonic() + 5
        while player.frames_decoded < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert player.state == "playing" and player.size == (640, 360) and player.source_fps == 30
        item = q.get_nowait() if hasattr(q, "get_nowait") else q.get()
        assert item["format"] == "rgba" and item["rgba"].shape == (360, 640, 4)
    finally:
        player.stop()
        player.join(2)
    assert not player.is_alive() and player.state == "stopped"

    class Flaky:
        opened = closed = 0

        def __init__(self, url):
            pass

        def open(self):
            Flaky.opened += 1
            if Flaky.opened == 1:
                raise OSError("no sender yet")

        def read(self):
            if Flaky.opened == 2:
                raise ConnectionError("sender went away")
            return np.zeros((4, 4, 4), np.uint8)

        def close(self):
            Flaky.closed += 1
    plug = plugins.Plugin(str(tmp_path), {"id": "flaky", "name": "Flaky"})
    player = render_engine.PluginSourcePlayer("flaky://x", FastRingBuffer(4),
                                              {"plugin": plug, "factory": Flaky, "label": "Flaky"})
    player._sleep_interruptible = lambda s: player.is_running            # no back-off waits in the test
    player.start()
    try:
        deadline = time.monotonic() + 5
        while player.frames_decoded < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert player.frames_decoded >= 2 and player.reconnects == 1          # a failed open is not a reconnect
        assert Flaky.closed >= 2 and plug.error_count == 2
        assert {e[2] for e in plug.errors} == {"OSError: no sender yet", "ConnectionError: sender went away"}
    finally:
        player.stop()
        player.join(2)


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)


def test_install_from_zip(tmp_path):
    dest = tmp_path / "installed"
    manifest = json.dumps({"id": "zipped", "name": "Zipped", "version": "1.0", "api": "1.0", "entry": "m.py"})
    _zip(tmp_path / "flat.zip", {"plugin.json": manifest, "m.py": "def register(api): pass\n"})
    m = plugins.install_zip(str(tmp_path / "flat.zip"), str(dest))
    assert m["id"] == "zipped" and (dest / "zipped" / "m.py").exists()
    newer = manifest.replace('"1.0", "api"', '"2.0", "api"')
    _zip(tmp_path / "nested.zip", {"zipped-2.0/plugin.json": newer, "zipped-2.0/m.py": "def register(api): pass\n",
                                   "zipped-2.0/data/a.txt": "x"})
    plugins.install_zip(str(tmp_path / "nested.zip"), str(dest))
    assert plugins.read_manifest(str(dest / "zipped"))["version"] == "2.0"
    assert (dest / "zipped" / "data" / "a.txt").exists() and sorted(os.listdir(dest)) == ["zipped"]
    _zip(tmp_path / "evil.zip", {"plugin.json": manifest, "../../evil.py": "x"})
    with pytest.raises(plugins.PluginError, match="unsafe path"):
        plugins.install_zip(str(tmp_path / "evil.zip"), str(dest))
    assert not (tmp_path / "evil.py").exists() and plugins.read_manifest(str(dest / "zipped"))["version"] == "2.0"
    _zip(tmp_path / "none.zip", {"readme.txt": "no manifest"})
    with pytest.raises(plugins.PluginError, match="no plugin.json"):
        plugins.install_zip(str(tmp_path / "none.zip"), str(dest))
    _zip(tmp_path / "badid.zip", {"plugin.json": manifest.replace('"zipped"', '"../x"'), "m.py": ""})
    with pytest.raises(plugins.PluginError):
        plugins.install_zip(str(tmp_path / "badid.zip"), str(dest))
    assert sorted(os.listdir(dest)) == ["zipped"]                        # nothing half-installed


def test_builtin_dir_is_next_to_the_program(monkeypatch):
    assert plugins.builtin_dir() == os.path.join(ROOT, "plugins")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", os.path.join("C:", os.sep, "VisualDeck", "VisualDeck.exe"))
    assert plugins.builtin_dir() == os.path.join("C:", os.sep, "VisualDeck", "plugins")
    monkeypatch.setattr(sys, "_MEIPASS", os.path.join("C:", os.sep, "VisualDeck", "_internal"), raising=False)
    assert plugins.builtin_dir() == os.path.join("C:", os.sep, "VisualDeck", "_internal", "plugins")
