# SPDX-License-Identifier: MPL-2.0
"""The position editor's Animation section (animation_ui.py) and the show's layers carrying
their animation."""
import os
from types import SimpleNamespace

import pytest
from PIL import Image

import animation as A
from test_cue_activation import ci  # noqa: F401

tk = pytest.importorskip("tkinter")


@pytest.fixture
def root():
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def _editor(root, tmp_path, pos=None, presets=None):
    from editor import MediaEditor
    p = str(tmp_path / "w.png")
    Image.new("RGB", (400, 200), (255, 0, 0)).save(p)
    marks = []
    parent = SimpleNamespace(root=root, anim_presets=presets if presets is not None else {},
                             _set_dirty_flag=lambda: marks.append(1))
    sent = []
    ed = MediaEditor(parent, p, None, SimpleNamespace(monitors=[]), initial_pos=pos or {},
                     realtime_callback=lambda pos: sent.append(dict(pos)))
    return ed, sent, marks


def _set(ctl, key, value):
    var, mapping = ctl.vars[key]
    if mapping:
        value = {v: k for k, v in mapping.items()}[value]
    var.set(value)
    ctl._changed()


def test_entrance_exit_and_fields_shown(root, tmp_path):
    ed, sent, _ = _editor(root, tmp_path)
    try:
        ctl = ed.animation
        ed.sections["animation"].toggle()
        root.update()
        assert "anim" not in ed.current_pos and ed.sections["animation"].opened
        rows = ctl._in_rows
        assert rows["type"].winfo_manager() and not rows["duration"].winfo_manager()   # None: only the type
        _set(ctl, "in.type", "fly")
        _set(ctl, "in.side", "point")
        ctl.vars["in.pointx"][0].set("10")
        ctl.vars["in.duration"][0].set("2,5")
        _set(ctl, "in.ease", "out_back")
        assert ed.current_pos["anim"]["in"] == {"type": "fly", "duration": 2.5, "ease": "out_back", "on": "start",
                                                "from": "point", "point": [0.1, 0.5], "delay": 0.0}
        assert rows["point"].winfo_manager() and rows["side"].winfo_manager()
        order = [r for r in rows.values() if r.winfo_manager()]
        assert order == [rows[k] for k in ("type", "side", "point", "duration", "delay", "ease", "on")]
        _set(ctl, "out.type", "wipe")
        _set(ctl, "out.on", "time")
        ctl.vars["out.at"][0].set("8")
        ctl._changed()
        out = ed.current_pos["anim"]["out"]
        assert out["type"] == "wipe" and out["on"] == "time" and out["at"] == 8.0 and out["to"] == "left"
        assert ctl._out_rows["at"].winfo_manager()
        ed._flush_realtime_callback()                                     # (sent at most every 30 ms)
        assert sent and sent[-1]["anim"] == ed.current_pos["anim"]          # live editing gets it
        _set(ctl, "in.type", "none")
        _set(ctl, "out.type", "none")
        assert "anim" not in ed.current_pos
        assert ed.original_pos.get("anim") is None
    finally:
        ed.window.destroy()


def test_keyframes_presets_and_preview(root, tmp_path):
    presets = {}
    ed, sent, marks = _editor(root, tmp_path, pos={"x": 0.2, "y": 0.5, "scale_x": 1.0, "scale_y": 1.0},
                              presets=presets)
    try:
        ctl = ed.animation
        ctl.key_t.set("0")
        ctl.set_key()
        ed.current_pos.update(x=0.8, rotation=90.0, opacity=0.5)
        ctl.key_t.set("2")
        ctl.set_key()
        keys = ed.current_pos["anim"]["keys"]
        assert [(k["t"], k["x"], k["rotation"]) for k in keys] == [(0.0, 0.2, 0.0), (2.0, 0.8, 90.0)]
        assert ctl.key_list.size() == 2 and "opacity 50 %" in ctl.key_list.get(1)
        ctl.key_list.selection_set(0)
        ctl._key_selected()
        assert ed.current_pos["x"] == 0.2 and ctl.key_t.get() == "0"
        ctl.loop_var.set(True)
        ctl._changed()
        assert ed.current_pos["anim"]["loop"] is True
        assert ctl.save_preset("Drift") == "Drift" and marks and presets["Drift"]["keys"][1]["x"] == 0.8
        ctl.key_list.selection_set(1)
        ctl.delete_key()
        assert len(ed.current_pos["anim"]["keys"]) == 1
        assert ctl.apply_preset("Drift") and len(ed.current_pos["anim"]["keys"]) == 2
        assert ctl.preset_box.cget("values") in (("Drift",), "Drift", ["Drift"])
        # Preview: plays on the canvas without changing the setting
        before = dict(ed.current_pos)
        ctl.toggle_preview()
        assert ed._anim_playing and ctl.play_btn.cget("text") == "Stop"
        for _ in range(5):
            ctl._step()
        ctl.stop_preview()
        assert not ed._anim_playing and ed.current_pos == before
        assert ctl.preview_length(A.clean({"in": {"type": "fade", "duration": 1, "delay": 1},
                                           "out": {"type": "fade", "duration": 2, "on": "leave"}})) == (4.8, 2.5)
        ed._save_and_close()
    except Exception:
        ed.window.destroy()
        raise


def test_show_layers_carry_the_animation_and_presets_are_saved(ci, tmp_path):
    p = str(tmp_path / "a.png")
    Image.new("RGB", (480, 270), (255, 0, 0)).save(p)
    ci.grid_cells[(0, 3)] = p
    ci.cell_positions[(0, 3)] = {"x": 0.5, "y": 0.5, "scale_x": 2.0, "scale_y": 2.0,
                                 "anim": {"in": {"type": "fly", "from": "left"}, "bogus": 1}}
    ci._layout_size = lambda display: (1920, 1080)
    l = ci._get_layers_for_col(3)[0]
    assert l["anim"] == A.clean({"in": {"type": "fly", "from": "left"}}) and l["act"] is not None
    assert l["extent"] == [0.25, 0.25]
    assert "extent" not in [ly for ly in ci._get_layers_for_col(1).values()][0]      # no animation, no size
    ci.anim_presets = {"Fly": l["anim"]}
    data = ci._build_save_data(str(tmp_path / "s.vjdeck"))
    assert data["anim_presets"] == {"Fly": l["anim"]}
