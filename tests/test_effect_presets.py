# SPDX-License-Identifier: MPL-2.0
"""Effect presets (effect_presets.py): named effect stacks kept on this computer, and the
Presets row of the effect controls (effect_ui.EffectStack)."""
import json
import os
from types import SimpleNamespace

import pytest

import effect_presets as P
from test_cue_activation import ci, commands  # noqa: F401

KAL = {"name": "Kaleidoscope.fs", "inputs": {"sides": 8.0}, "follow": {"turn": {"source": "beat", "depth": 0.5}}}
INV = {"name": "Invert.fs", "inputs": {"amount": 0.5}}


def test_presets_are_saved_checked_and_deleted(tmp_path):
    path = str(tmp_path / "effect_presets.json")
    assert P.load(path) == ({}, None, True)
    assert P.put("  Club   look ", [KAL, INV], path) == ("Club look", None)
    assert P.put("", [INV], path) == (None, "Give the preset a name.")
    assert P.put("Empty", [], path) == (None, "Add an effect first.")
    presets, note, ok = P.load(path)
    assert ok and note is None and presets == {"Club look": [KAL, INV]}
    st = P.stack_of(presets, "Club look")
    st[0]["inputs"]["sides"] = 3.0
    assert presets["Club look"][0]["inputs"]["sides"] == 8.0          # a copy
    assert P.put("Club look", [INV], path)[0] == "Club look"           # replaced
    assert P.load(path)[0] == {"Club look": [INV]}
    data = json.load(open(path))
    assert data["version"] == 1
    data["presets"]["Bad"] = "nothing"
    data["presets"]["Long " + "x" * 60] = [INV]
    data["presets"]["Five"] = [INV] * 6
    json.dump(data, open(path, "w"))
    presets = P.load(path)[0]
    assert "Bad" not in presets and len(presets["Five"]) == 4          # at most isf.MAX_STACK
    assert any(n.startswith("Long x") and len(n) == P.MAX_NAME for n in presets)
    assert P.remove("Club look", path) and not P.remove("Club look", path)
    assert "Club look" not in P.load(path)[0]
    assert P.describe([KAL, {"name": "Gone.fs", "inputs": {}}]) == "Kaleidoscope, Gone (missing)"


def test_an_unreadable_file_is_moved_aside(tmp_path):
    path = str(tmp_path / "effect_presets.json")
    with open(path, "w") as f:
        f.write("{not json")
    presets, note, ok = P.load(path)
    assert presets == {} and ok and "moved to" in note
    assert os.path.exists(path + ".bad") and not os.path.exists(path)
    assert P.put("A", [INV], path) == ("A", None)


tk = pytest.importorskip("tkinter")


@pytest.fixture
def root():
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def test_the_effect_controls_apply_save_and_delete_presets(root, tmp_path, monkeypatch):
    import effect_ui
    from tkinter import messagebox, simpledialog
    path = str(tmp_path / "effect_presets.json")
    P.put("Club look", [KAL, INV], path)
    got = []
    eng = SimpleNamespace(draws_effects=True, effect_errors={})
    st = effect_ui.EffectStack(root, [], got.append, eng, presets_path=path)
    assert list(st.preset_box.cget("values")) == ["Club look"] and st.preset_var.get() == "Club look"
    assert st.apply_preset()
    assert got[-1] == [KAL, INV] and len(st.items) == 2
    assert st.items[0].follow == KAL["follow"]                      # what follows comes along
    st.items[1].set_value("amount", 1.0)
    monkeypatch.setattr(simpledialog, "askstring", lambda *a, **k: "Strobe")
    assert st.save_preset() == "Strobe"
    assert P.load(path)[0]["Strobe"][1]["inputs"]["amount"] == 1.0
    assert list(st.preset_box.cget("values")) == ["Club look", "Strobe"] and st.preset_var.get() == "Strobe"
    asked = []
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: asked.append(a) or False)
    assert st.save_preset("Club look") is None and asked           # replacing asks first; No keeps it
    assert P.load(path)[0]["Club look"] == [KAL, INV]
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    assert st.delete_preset("Strobe") and "Strobe" not in P.load(path)[0]
    assert list(st.preset_box.cget("values")) == ["Club look"]
    empty = effect_ui.EffectStack(root, [], got.append, eng, presets_path=path)
    assert empty.save_preset("Nothing") is None and "Add an effect" in empty.preset_note.cget("text")
    none = effect_ui.EffectStack(root, [], got.append, eng, presets_path=str(tmp_path / "none.json"))
    assert not none.apply_preset() and str(none.apply_button.cget("state")) == "disabled"


def test_output_effects_ask_before_a_preset_reaches_the_output(root, ci, tmp_path, monkeypatch):  # noqa: F811
    from tkinter import messagebox
    path = str(tmp_path / "effect_presets.json")
    monkeypatch.setattr(P, "default_path", lambda: path)
    P.put("Negative", [INV], path)
    ci.root = root
    ci.re.monitors = [SimpleNamespace(x=0, y=0, width=1920, height=1080)]
    win = ci._open_output_effects(0)
    st = win._vd["state"]["controls"]
    commands(ci)
    asked = []
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: asked.append(a[1]) or False)
    assert not st.apply_preset("Negative") and ci.output_effects == {}
    assert "at once, on the output" in asked[0]
    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    assert st.apply_preset("Negative")
    assert ci.output_effects == {"0": [INV]}
    assert commands(ci, "set_output_effects")[-1]["effects"] == {"0": [INV]}
    win.destroy()
