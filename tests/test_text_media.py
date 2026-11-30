# SPDX-License-Identifier: MPL-2.0
"""Text and surtitle cues (text_media.py, text_ui.py, ControlInterface._add_surtitles)."""
import json
import os

import numpy as np
import pytest
from PIL import Image

import text_media
from test_blind_editing import ci as blind_ci  # noqa: F401
from test_cue_activation import ci as _base_ci  # noqa: F401


def alpha_rows(img):
    a = np.asarray(img)[..., 3]
    rows = np.where(a.max(axis=1) > 0)[0]
    cols = np.where(a.max(axis=0) > 0)[0]
    return (rows.min(), rows.max(), cols.min(), cols.max()) if len(rows) else None


def test_render_places_the_text():
    base = {"text": "Hello world", "canvas": [640, 360], "size": 40, "outline": 0}
    bottom = alpha_rows(text_media.render(base))
    top = alpha_rows(text_media.render(dict(base, valign="top")))
    left = alpha_rows(text_media.render(dict(base, align="left", width=80)))
    assert bottom and bottom[1] > 300 and top[0] < 60                   # bottom margin 6 %, top
    assert abs((bottom[2] + bottom[3]) / 2 - 320) < 12                   # centered across
    assert left[2] < 80                                                  # left of the 80 % line width
    img = text_media.render(dict(base, color="#ff0000"))
    px = np.asarray(img)
    assert (px[..., 3] == 255).any() and px[px[..., 3] == 255][:, 0].min() > 200   # red text
    boxed = np.asarray(text_media.render(dict(base, box=True, box_opacity=0.5)))
    assert (np.abs(boxed[..., 3].astype(int) - 128) <= 1).sum() > 500   # the half-opaque box
    assert alpha_rows(text_media.render(dict(base, text="   "))) is None


def test_long_text_wraps_and_clean_fixes_bad_values():
    lines = text_media.render({"text": "word " * 40, "canvas": [400, 300], "size": 20, "valign": "top",
                               "outline": 0})
    r = alpha_rows(lines)
    assert r[1] - r[0] > 60 and r[3] - r[2] <= 400 * 0.9 + 2             # several lines, within 90 %
    s = text_media.clean({"size": -5, "color": "red", "align": "justify", "canvas": [1, 1], "box_opacity": 3,
                          "font": "../etc/passwd", "bogus": 1})
    assert s["size"] == 64 and s["color"] == "#ffffff" and s["align"] == "center" and s["canvas"] == [1920, 1080]
    assert s["box_opacity"] == 0.6 and s["font"] == "Sans" and "bogus" not in s


def test_titles_and_files(tmp_path):
    assert text_media.split_titles("One\nline two\n\n\n Three \n\nFour") == ["One\nline two", "Three", "Four"]
    spec = {"text": "Act One: The Storm", "canvas": [320, 180]}
    p1 = text_media.make(spec, str(tmp_path))
    assert os.path.basename(p1).startswith("act-one-the-storm-") and Image.open(p1).size == (320, 180)
    assert text_media.make(spec, str(tmp_path)) == p1 and text_media.file_for(dict(spec, size=30),
                                                                                str(tmp_path)) != p1


@pytest.fixture
def headless(blind_ci, monkeypatch):
    for name in ("_build_media_list", "_build_grid", "_update_cue_dropdown", "_on_toggle_presentation_mode",
                 "_initialize_render_engine", "_open_relink_dialog"):
        monkeypatch.setattr(blind_ci, name, lambda *a: None)
    return blind_ci


def test_surtitles_make_cues_and_survive_saving(headless, tmp_path):
    ci = headless
    ci.current_project_path = str(tmp_path / "Opera.vjdeck")
    cols_before = ci.COLS
    cols = ci._add_surtitles(["Ah, fors'è lui", "che l'anima", "solinga ne' tumulti"],
                             text_media.clean({"canvas": [1920, 1080], "box": True}), 1, cols_before - 1)
    assert cols == [cols_before - 1, cols_before, cols_before + 1] and ci.COLS == cols_before + 2
    p = ci.grid_cells[(1, cols[1])]
    assert p in ci.text_media and ci.text_media[p]["text"] == "che l'anima" and os.path.exists(p)
    assert os.path.dirname(p) == str(tmp_path / "Opera text")
    assert ci.cue_names[str(cols[0])] == "Ah, fors'è lui"
    assert ci.cell_positions[(1, cols[0])]["scale_x"] == pytest.approx(1.0)
    path = str(tmp_path / "Opera.vjdeck")
    ci._perform_save(path)
    with open(path) as f:
        data = json.load(f)
    assert set(data["text_media"]) == {ci.grid_cells[(1, c)] for c in cols}
    os.remove(p)                                                         # another computer: picture missing
    ci._apply_project_data(data, path)
    assert os.path.exists(p) and ci.grid_cells[(1, cols[1])] == p


def test_editing_a_text_replaces_it_everywhere(headless, tmp_path):
    ci = headless
    ci.current_project_path = None
    ci.CONFIG_DIR = str(tmp_path / "cfg")
    old = ci._add_text_media({"text": "Interval", "canvas": [640, 360]})
    ci.grid_cells[(0, 2)] = old
    new = ci._add_text_media({"text": "Interval: 15 minutes", "canvas": [640, 360]}, replace=old)
    assert new != old and ci.grid_cells[(0, 2)] == new and old not in ci.text_media
    assert ci.project_media_paths.count(new) == 1 and old not in ci.project_media_paths
    assert os.path.dirname(new) == str(tmp_path / "cfg" / "text")


def test_dialogs(headless, tmp_path, monkeypatch):
    import tkinter as tk
    import text_ui
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    ci = headless
    ci.current_project_path = None
    ci.CONFIG_DIR = str(tmp_path / "cfg")
    root = tk.Tk()
    try:
        ci.root = root
        win = text_ui.open_text_dialog(ci)
        win._vd["text"].insert("1.0", "Please switch off your phones")
        win._vd["form"].vars["size"].set("48")
        path = win._vd["ok"]()
        assert ci.text_media[path]["text"] == "Please switch off your phones" and ci.text_media[path]["size"] == 48
        edit = text_ui.open_text_dialog(ci, path)
        assert edit._vd["form"].vars["size"].get() == "48"
        edit.destroy()
        sw = text_ui.open_surtitles_dialog(ci)
        sw._vd["script"].insert("1.0", "First\n\nSecond")
        sw._vd["start"].set("2")
        cols = sw._vd["ok"]()
        assert cols == [1, 2] and ci.text_media[ci.grid_cells[(ci.ROWS - 1, 2)]]["text"] == "Second"
    finally:
        root.destroy()
