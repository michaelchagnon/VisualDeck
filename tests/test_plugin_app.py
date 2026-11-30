# SPDX-License-Identifier: MPL-2.0
"""Plugins in the running app: cue actions, events, commands, the windows."""
import json
import os
import shutil
import threading
import time

import pytest

import edition
import live_source
import plugin_ui
import plugins
import project_schema
from test_blind_editing import ci as blind_ci  # noqa: F401
from test_cue_activation import ci as _base_ci  # noqa: F401

tk = pytest.importorskip("tkinter")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, "docs", "examples", "plugins", "moving_bars")


def recorder_plugin(base):
    folder = base / "recorder"
    folder.mkdir(parents=True)
    (folder / "plugin.json").write_text(json.dumps(
        {"id": "rec", "name": "Recorder", "version": "1.0", "api": "1.0", "entry": "rec.py"}))
    (folder / "rec.py").write_text(
        "import threading\n"
        "done = threading.Event()\n"
        "calls = []\n"
        "def run(params, context):\n"
        "    calls.append(('action', params, context, threading.current_thread().name))\n"
        "    done.set()\n"
        "def register(api):\n"
        "    global API\n"
        "    API = api\n"
        "    api.add_cue_action('note', run, label='Note', fields=[{'key': 'text', 'label': 'Text', 'type': 'text',"
        " 'default': 'hi'}, {'key': 'n', 'label': 'N', 'type': 'int', 'default': 1}])\n"
        "    for ev in ('cue', 'blackout', 'go', 'show_saved'):\n"
        "        api.on(ev, lambda ev=ev, **kw: calls.append((ev, kw)))\n")
    return folder


@pytest.fixture
def app(blind_ci, tmp_path):
    recorder_plugin(tmp_path / "plugins")
    mgr = plugins.PluginManager(dirs=[str(tmp_path / "plugins")], app=plugin_ui.PluginApp(blind_ci)).load_all()
    blind_ci.plugin_manager = mgr
    blind_ci._plugin_calls = __import__("queue").Queue()
    mod = mgr.plugins["rec"].module
    mod.calls.clear()
    yield blind_ci, mod
    ex = getattr(blind_ci, "_action_executor", None)
    if ex is not None:
        ex.shutdown(wait=True)
    plugins.ACTIVE = None
    live_source.PLUGIN_SCHEMES.clear()


def test_a_cue_runs_its_actions_off_the_ui_thread_when_it_starts(app):
    ci, mod = app
    ci.cue_settings["1"] = {"actions": [{"kind": "rec:note", "params": {"text": "open shutter", "n": 2}},
                                        {"kind": "gone:thing", "params": {}}]}
    ci._cut_to_column(1)
    assert mod.done.wait(3)
    acts = [c for c in mod.calls if c[0] == "action"]
    assert len(acts) == 1
    _, params, context, thread = acts[0]
    assert params == {"text": "open shutter", "n": 2} and thread.startswith("CueActions")
    assert context == {"col": 1, "position": 2, "number": None, "name": "Cue 2"}
    assert ("cue", {"col": 1, "position": 2, "number": None, "name": "Cue 2"}) in mod.calls


def test_opening_a_show_or_starting_up_does_not_start_its_cue(app):
    ci, mod = app
    ci.cue_settings["0"] = {"actions": [{"kind": "rec:note", "params": {}}]}
    ci._opening_show = True
    ci._cut_to_column(0)
    ci._opening_show = False
    ci._ui_ready = False
    ci._cut_to_column(0)
    time.sleep(0.2)
    assert mod.calls == []


def test_blackout_and_go_events(app):
    ci, mod = app
    ci._set_program(None, {})
    ci._set_program(None, {})                       # still black: told once
    ci._set_program(0, {})
    ci._set_program(None, {}, fixed_screens=True)   # a test pattern is not a blackout
    assert [c[0] for c in mod.calls] == ["blackout"]


def test_plugin_commands_run_through_the_remote_queue(app):
    ci, mod = app
    api_app = mod.API.app
    api_app.cue_at(2)
    got = ci._remote_queue.get_nowait()
    assert got == ("cue_at", 2, ("Plugin", 0))
    seen = []
    api_app.run_on_ui(seen.append, "ran")
    plugin_ui.drain_calls(ci)
    assert seen == ["ran"]


def test_cue_actions_survive_saving_and_cleaning(app, tmp_path):
    ci, _ = app
    raw = {"3": {"actions": [{"kind": "rec:note", "params": {"text": "x", "n": 2, "bad": [1]}},
                             {"kind": "no-colon"}, "junk"]}}
    clean = project_schema.clean_cue_settings(raw)
    assert clean == {"3": {"actions": [{"kind": "rec:note", "params": {"text": "x", "n": 2}}]}}
    ci.cue_settings = clean
    path = str(tmp_path / "show.vjdeck")
    ci._perform_save(path)
    with open(path) as f:
        assert json.load(f)["cue_settings"]["3"]["actions"][0]["kind"] == "rec:note"


@pytest.fixture
def ui_app(app):
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    ci, mod = app
    root = tk.Tk()
    import ui_theme
    ui_theme.apply(root)
    ci.root = root
    yield ci, mod
    root.destroy()


def test_cue_settings_actions_dialog(ui_app, monkeypatch):
    ci, mod = ui_app
    monkeypatch.setattr(ci, "_set_dirty_flag", lambda *a: None)
    errors = []
    monkeypatch.setattr(plugin_ui.messagebox, "showerror", lambda *a, **k: errors.append(a[1]))
    win = ci._open_cue_settings(2)
    vd = win._vd
    assert vd["actions_label"].cget("text") == "none"
    dlg = plugin_ui.open_cue_actions(ci, win, vd["actions"], vd["actions_done"])
    d = dlg._vd
    assert d["kind_var"].get() == "Note"
    d["add"]()
    pdlg, form, ok = d["param_dialog"]
    form.vars["text"].set("lamp on")
    form.vars["n"].set("five")
    ok()
    assert pdlg.winfo_exists() and errors == ["N must be a whole number"]   # not a number: stays open
    form.vars["n"].set("5")
    ok()
    assert d["actions"] == [{"kind": "rec:note", "params": {"text": "lamp on", "n": 5}}]
    d["done"]()
    assert vd["actions_label"].cget("text") == "Note: Text lamp on, N 5"
    vd["ok"]()
    assert ci.cue_settings["2"]["actions"] == [{"kind": "rec:note", "params": {"text": "lamp on", "n": 5}}]
    assert plugin_ui.action_label(ci.plugin_manager, {"kind": "x:y", "params": {}}) == \
        "x:y (its plugin is not running)"


def test_plugins_window_turns_a_plugin_off_for_the_next_start(ui_app, monkeypatch):
    ci, _ = ui_app
    saved = []
    monkeypatch.setattr(ci, "_save_config", lambda: saved.append(list(ci.plugins_disabled)))
    monkeypatch.setattr(ci, "_help_link", lambda parent, topic, bg=None: tk.Label(parent, text="?"))
    ci.plugins_disabled = []
    win = plugin_ui.open_plugins_window(ci)
    vd = win._vd
    assert vd["tree"].get_children() == ("rec",)
    assert vd["tree"].item("rec")["values"][2] == "Running"
    vd["toggle"]()
    assert ci.plugins_disabled == ["rec"] and saved == [["rec"]]
    assert vd["tree"].item("rec")["values"][2] == "Running (off at next start)"
    assert "restart" in vd["pending"].cget("text")
    vd["toggle"]()
    assert ci.plugins_disabled == [] and vd["tree"].item("rec")["values"][2] == "Running"
    win.destroy()


def test_license_window_shows_the_edition(ui_app):
    ci, _ = ui_app
    ci.license_status = edition.Status()
    win = plugin_ui.open_license_window(ci)
    assert win._vd["head"].cget("text") == "Community edition"
    ci.license_status = edition.Status(edition.PROFESSIONAL, "Valid.", {
        "licensee": "Example Theater", "id": "VD-1", "issued": "2026-11-28", "updates_until": "2027-11-28",
        "features": ["timeline"]})
    win._vd["refresh"]()
    text = win._vd["info"].cget("text")
    assert win._vd["head"].cget("text") == "Professional edition, licensed to Example Theater"
    assert "versions released up to 2027-11-28" in text and "Features: Timeline mode" in text
    win.destroy()


def test_plugin_settings_dialog_saves_typed_values(ui_app, tmp_path, monkeypatch):
    ci, _ = ui_app
    shutil.copytree(EXAMPLE, tmp_path / "ex" / "moving_bars")
    mgr = plugins.PluginManager(dirs=[str(tmp_path / "ex")]).load_all()
    p = next(iter(mgr.plugins.values()))
    saved = []
    monkeypatch.setattr(ci, "_save_config", lambda: saved.append(True))
    ci.plugin_settings = {}
    win = plugin_ui.open_plugin_settings(ci, p, ci.root)
    win._vd["form"].vars["greeting"].set("Bonjour")
    win._vd["save"]()
    assert ci.plugin_settings == {p.id: {"greeting": "Bonjour"}} and saved


def test_video_outputs_window_adds_an_output_that_reaches_the_render_engine(ui_app, tmp_path, monkeypatch):
    ci, _ = ui_app
    shutil.copytree(EXAMPLE, tmp_path / "ex" / "moving_bars")
    ci.plugin_manager = plugins.PluginManager(dirs=[str(tmp_path / "ex")]).load_all()
    monkeypatch.setattr(ci, "_save_config", lambda: None)
    monkeypatch.setattr(ci, "_help_link", lambda parent, topic, bg=None: tk.Label(parent, text="?"))
    sent = []
    monkeypatch.setattr(ci.render_command_queue, "put", lambda c: sent.append(c))
    ci.video_outputs_cfg = []
    win = plugin_ui.open_video_outputs_window(ci)
    dlg = plugin_ui._output_dialog(ci, win, None, lambda new: win._vd["save"](ci.video_outputs_cfg + [new]))
    d = dlg._vd
    assert d["kind"].get() == "PNG snapshots"
    form = d["state"]["form"]
    form.vars["folder"].set(str(tmp_path / "snaps"))
    form.vars["every"].set("0.5")
    d["size"].set("640x360")
    d["ok"]()
    c = ci.video_outputs_cfg[0]
    assert c["size"] == [640, 360] and c["settings"] == {"folder": str(tmp_path / "snaps"), "every": 0.5}
    taps = sent[-1]["taps"]
    assert sent[-1]["action"] == "set_taps" and list(taps) == [c["id"]] and taps[c["id"]]["size"] == (640, 360)
    import numpy as np
    taps[c["id"]]["deliver"](np.full((360, 640, 4), 200, np.uint8), time.monotonic())
    deadline = time.monotonic() + 3
    while not (tmp_path / "snaps" / "visualdeck-output.png").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (tmp_path / "snaps" / "visualdeck-output.png").exists()
    win._vd["refresh"]()
    assert win._vd["tree"].item(c["id"])["values"][3].startswith("Sending 640x360")
    win._vd["tree"].selection_set(c["id"])
    win._vd["toggle"]()
    assert ci.video_outputs_cfg[0]["enabled"] is False and sent[-1]["taps"] == {}
    assert win._vd["tree"].item(c["id"])["values"][3] == "Off"
    win._vd["remove"]()
    assert ci.video_outputs_cfg == []
    ci._video_outputs.stop_all()
    win.destroy()


def test_cue_settings_wipe_options_and_the_show_options_window(ui_app, monkeypatch):
    """Cue Settings › Transition Wipe/Push/Iris/Image Wipe shows the side, soft edge and picture;
    the main window's Options… sets the show default's."""
    ci, mod = ui_app
    monkeypatch.setattr(ci, "_set_dirty_flag", lambda *a: None)
    win = ci._open_cue_settings(2)
    vd = win._vd
    ci.root.update()
    assert not vd["style_box"].winfo_ismapped()                      # a fade: no options
    vd["transition"].set("Push")
    ci.root.update()
    assert vd["style_box"].winfo_ismapped()
    vd["style"]["side"].set("Bottom")
    vd["style"]["soft"].set("12")
    vd["ok"]()
    assert ci.cue_settings["2"]["transition"] == "Push"
    assert ci.cue_settings["2"]["transition_from"] == "bottom" and ci.cue_settings["2"]["transition_soft"] == 0.12
    opts = ci._open_transition_options()
    opts._vd["form"]["side"].set("Right")
    opts._vd["form"]["image"].set("/pics/wipe.png")
    opts._vd["ok"]()
    assert ci.transition_options == {"from": "right", "soft": 0.05, "image": "/pics/wipe.png"}
