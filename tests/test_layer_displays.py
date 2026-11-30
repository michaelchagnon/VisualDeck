# SPDX-License-Identifier: MPL-2.0
"""One layer on several displays (Multiple mode › Display › Also on)."""
import json

import project_schema
from test_blind_editing import ci as blind_ci  # noqa: F401
from test_cue_activation import Var, ci as _base_ci, commands  # noqa: F401


def setup(ci):
    ci.screen_var = Var(ci.MULTIPLE)
    ci.re.monitors = [type("M", (), {"width": 1920, "height": 1080, "x": 0, "y": 0})()] * 3
    ci.layer_screens = {"0": 0, "1": 2}
    ci.layer_extra_screens = {}


def test_a_layer_can_be_on_more_displays(blind_ci):
    ci = blind_ci
    setup(ci)
    ci._toggle_layer_extra(0, 1)
    ci._toggle_layer_extra(0, 2)
    ci._toggle_layer_extra(0, 0)                           # its own display: ignored
    assert ci.layer_extra_screens == {"0": [1, 2]}
    assert ci._screens_for_row(0) == [0, 1, 2] and ci._screens_for_row(1) == [2]
    assert ci._assigned_screens(ci.MULTIPLE) == {0, 1, 2}
    commands(ci)
    ci._cut_to_column(0)
    layers = [c for c in commands(ci) if c.get("action") == "render"][-1]["layers"]
    assert any(l["screens"] == [0, 1, 2] for l in layers.values()), layers
    ci._toggle_layer_extra(0, 1)
    assert ci.layer_extra_screens == {"0": [2]}
    ci._set_layer_output(0, 2)                             # its display becomes the extra one: dropped
    assert ci.layer_extra_screens == {} and ci._screens_for_row(0) == [2]
    ci._toggle_layer_extra(0, 0)
    ci._set_layer_output(0, None)                          # no display: no extras either
    assert ci.layer_extra_screens == {} and ci._screens_for_row(0) == []


def test_saved_reordered_deleted_and_undone(blind_ci, tmp_path, monkeypatch):
    ci = blind_ci
    setup(ci)
    ci.layer_extra_screens = {"0": [1], "1": [0]}
    path = str(tmp_path / "s.vjdeck")
    ci._perform_save(path)
    with open(path) as f:
        assert json.load(f)["outputs"]["layer_extra_screens"] == {"0": [1], "1": [0]}
    ci._reorder_layers(0, 1)
    assert ci.layer_extra_screens == {"1": [1], "0": [0]}
    monkeypatch.setattr("tkinter.messagebox.askyesno", lambda *a, **k: True)
    ci._delete_layer(0)
    assert ci.layer_extra_screens == {"0": [1]}
    assert "layer_extra_screens" in ci._UNDO_KEYS


def test_clean_extra_screens():
    assert project_schema.clean_extra_screens({"0": [2, 1, 1, True, "x", -1], "a": [1], "3": "no", "4": []}) == \
        {"0": [1, 2]}
    assert project_schema.clean_extra_screens(None) == {}
