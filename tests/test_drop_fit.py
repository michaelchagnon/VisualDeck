# SPDX-License-Identifier: MPL-2.0
"""A file dropped on a cell starts sized to fit its display (1.1), like the editor's Fit."""
from types import SimpleNamespace

import pytest

from test_control_state import Var, ci  # noqa: F401

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _displays(ci, *sizes):
    ci.re = SimpleNamespace(monitors=[SimpleNamespace(width=w, height=h) for w, h in sizes],
                            invalidate_static_cache_for_column=lambda c: None)


def _fake_sizes(ci, sizes):
    ci.mm = SimpleNamespace(get_media_info=lambda p: (1, 0) + sizes.get(p, (0, 0)))


def test_fit_scale_matches_the_editors_fit(ci):
    _displays(ci, (1920, 1080))
    ci.selected_display = 0
    _fake_sizes(ci, {"uhd.mp4": (3840, 2160), "hd.mp4": (1280, 720), "tall.png": (1080, 1920),
                     "scope.mp4": (2048, 858)})
    assert ci._fit_scale("uhd.mp4", 0) == pytest.approx(0.5)            # 4K on 1080p: whole picture
    assert ci._fit_scale("hd.mp4", 0) == pytest.approx(1.5)             # 720p fills the height
    assert ci._fit_scale("tall.png", 0) == pytest.approx(1080 / 1920)   # portrait: height-limited
    assert ci._fit_scale("scope.mp4", 0) == pytest.approx(1920 / 2048)  # wider than 16:9: width-limited


def test_unknown_size_keeps_100_percent(ci):
    _displays(ci, (1920, 1080))
    _fake_sizes(ci, {})
    assert ci._fit_scale("missing.mp4", 0) == 1.0
    ci.mm = SimpleNamespace(get_media_info=lambda p: 1 / 0)
    assert ci._fit_scale("broken.mp4", 0) == 1.0


def test_no_output_uses_1080p_and_multiple_mode_uses_the_layers_display(ci):
    _displays(ci, (1920, 1080), (1280, 1024))
    _fake_sizes(ci, {"uhd.mp4": (3840, 2160)})
    ci.selected_display = None
    assert ci._fit_scale("uhd.mp4", ci._layer_display(0)) == pytest.approx(0.5)
    ci.screen_var = Var(ci.MULTIPLE)
    ci.layer_screens = {"0": 0, "1": 1}
    assert ci._layer_display(1) == 1
    assert ci._fit_scale("uhd.mp4", ci._layer_display(1)) == pytest.approx(1280 / 3840)


def test_live_source_uses_its_size(ci):
    _displays(ci, (1920, 1080))
    assert ci._fit_scale("srt://10.0.0.5:9000", 0) == pytest.approx(1.0)   # 1920x1080 until seen
    ci.live_sizes = {"srt://10.0.0.5:9000": (3840, 2160)}
    assert ci._fit_scale("srt://10.0.0.5:9000", 0) == pytest.approx(0.5)


def test_drop_on_a_cell_stores_the_fit_scale(ci, tmp_path, monkeypatch):
    img = tmp_path / "poster.png"
    cv2.imwrite(str(img), np.zeros((2160, 3840, 3), np.uint8))           # a real 4K still
    _displays(ci, (1920, 1080))
    ci.selected_display = 0
    cell = object()
    ci._cell_frames = {cell: (1, 2)}
    ci.drag_data, ci.drag_motion_detected = str(img), True
    monkeypatch.setattr(ci, "_get_cell_under", lambda x, y: cell)
    for name in ("_update_cell_preview", "_cleanup_drag", "_set_dirty_flag"):
        monkeypatch.setattr(ci, name, lambda *a: None)
    ci.active_col = 0
    ci._on_media_drop(SimpleNamespace(x_root=0, y_root=0))
    pos = ci.cell_positions[(1, 2)]
    assert ci.grid_cells[(1, 2)] == str(img)
    assert (pos["x"], pos["y"], pos["rotation"], pos["loop"]) == (0.5, 0.5, 0, True)
    assert pos["scale_x"] == pos["scale_y"] == pytest.approx(0.5)
