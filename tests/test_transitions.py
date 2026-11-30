# SPDX-License-Identifier: MPL-2.0
"""Cue transitions with a shape (transitions.py): Wipe, Push, Iris and Image Wipe, in the
Pygame engines and the CPU preview, and how the show sets them."""
import os

import numpy as np
import pytest
from PIL import Image

import project_schema
import show_collect
import transitions as T
from test_cue_activation import ci, commands  # noqa: F401


def test_clean_style():
    assert T.clean_style("Fade", {}) is None and T.clean_style("None", {"from": "top"}) is None
    assert T.clean_style("Wipe", None) == {"kind": "wipe", "from": "left", "soft": T.DEFAULT_SOFT}
    assert T.clean_style("Push", {"from": "top", "soft": 9}) == {"kind": "push", "from": "top", "soft": 0.5}
    assert T.clean_style("Image Wipe", {"image": " "})["image"] is None
    assert T.clean_style("Iris", {"from": "middle", "soft": "x"})["from"] == "left"


@pytest.mark.parametrize("side,first,last", [("left", (0, 0), (0, -1)), ("right", (0, -1), (0, 0)),
                                              ("top", (0, 0), (-1, 0)), ("bottom", (-1, 0), (0, 0))])
def test_wipe_values_start_on_the_side_the_new_cue_comes_from(side, first, last):
    v = T.values("wipe", side, 40, 30)
    assert v.shape == (30, 40) and v[first] < 0.05 and v[last] > 0.95


def test_iris_values_and_the_soft_edge():
    v = T.values("iris", "left", 160, 90)
    assert v[45, 80] < 0.02 and v[0, 0] > 0.97
    b = np.array([0.0, 0.4, 0.5, 0.6, 1.0], np.float32)
    assert T.incoming(b, 0.5, 0.0).tolist() == [1, 1, 0, 0, 0]
    m = T.incoming(b, 0.5, 0.2)
    assert m[0] == 1.0 and m[-1] == 0.0 and 0 < m[2] < 1
    assert T.incoming(b, 1.0, 0.2).tolist() == [1] * 5 and T.incoming(b, 0.0, 0.2).tolist() == [0] * 5


def test_compose_push_and_image(tmp_path):
    a = np.zeros((20, 40, 3), np.uint8)
    a[...] = (0, 0, 255)
    b = np.zeros((20, 40, 3), np.uint8)
    b[...] = (0, 255, 0)
    out = T.compose_u8(a, b, {"kind": "push", "from": "left", "soft": 0}, 0.25)
    assert tuple(out[10, 5]) == (0, 255, 0) and tuple(out[10, 15]) == (0, 0, 255)
    assert np.allclose(T.compose(a, b, {"kind": "push", "from": "left", "soft": 0}, 0.25), out)
    p = str(tmp_path / "ramp.png")
    Image.fromarray(np.tile(np.linspace(0, 255, 40).astype(np.uint8), (20, 1))).save(p)
    st = {"kind": "image", "from": "left", "soft": 0.05, "image": p}
    assert T.style_of({"style": st}) == st
    out = T.compose_u8(a, b, st, 0.5)
    assert tuple(out[10, 2]) == (0, 255, 0) and tuple(out[10, 37]) == (0, 0, 255)
    assert T.style_of({"style": dict(st, image=str(tmp_path / "gone.png"))}) is None      # drawn as a fade
    assert T.progress({"progress": 0.5, "style": {"kind": "push"}}) == 0.5
    assert T.progress({"progress": 0.25, "style": {"kind": "push"}}) < 0.25 < T.progress(
        {"progress": 0.25, "style": {"kind": "wipe"}}) + 0.01


def test_balanced_mode_draws_the_styles(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    import render_engine as rem
    pygame.display.init()
    pygame.display.set_mode((1, 1))
    try:
        eng = rem.PygameRenderEngine(media_manager=None, mode="cpu")
        frm = pygame.Surface((40, 20), pygame.SRCALPHA)
        frm.fill((0, 0, 255, 255))
        to = pygame.Surface((40, 20), pygame.SRCALPHA)
        to.fill((0, 255, 0, 255))
        ts = {"active": True, "progress": 0.5, "style": {"kind": "wipe", "from": "right", "soft": 0.05}}
        out = eng.get_transition_frame(frm, to, 0.5, (0.5, 0.5), ts)
        assert tuple(out.get_at((38, 10)))[:3] == (0, 255, 0) and tuple(out.get_at((1, 10)))[:3] == (0, 0, 255)
        out = eng.get_transition_frame(None, to, 0.5, (0.0, 0.5), dict(ts, style={"kind": "iris", "from": "left",
                                                                                     "soft": 0.05}))
        assert tuple(out.get_at((20, 10)))[:3] == (0, 255, 0) and tuple(out.get_at((0, 0)))[:3] == (0, 0, 0)
        plain = eng.get_transition_frame(frm, to, 0.5, (0.5, 0.5), {"active": True, "progress": 0.5})
        assert abs(plain.get_at((1, 10))[1] - 128) <= 2                   # no style: the crossfade as before
    finally:
        pygame.display.quit()


def test_cue_settings_and_show_options(ci, tmp_path):  # noqa: F811
    assert "Wipe" in project_schema.TRANSITION_TYPES
    ci.transition_options = {"from": "top", "soft": 0.1}
    ci.transition_var.set("Wipe")
    assert ci._transition_style(1, "Wipe") == {"kind": "wipe", "from": "top", "soft": 0.1}
    assert ci._transition_style(1, "Fade") is None
    ci.cue_settings["1"] = {"transition": "Push", "transition_from": "right"}
    assert ci._transition_style(1, "Push") == {"kind": "push", "from": "right", "soft": 0.1}
    clean = project_schema.clean_cue_settings({"1": {"transition": "Image Wipe", "transition_from": "up",
                                                     "transition_soft": 0.9, "transition_image": "/x/y.png"}})
    assert clean == {"1": {"transition": "Image Wipe", "transition_image": "/x/y.png"}}
    # GO to cue 2 with its own Push: the transition thread gets the style
    ci._initiate_transition(0, 1)
    assert ci.transition_thread.styles[-1] == {"kind": "push", "from": "right", "soft": 0.1}
    data = ci._build_save_data(str(tmp_path / "s.vjdeck"))
    assert data["transitions"]["from"] == "top" and data["transitions"]["soft"] == 0.1
    # Image Wipe pictures: Preshow Check names a missing one, Collect Show copies and points to them
    pic = str(tmp_path / "pic.png")
    Image.new("L", (8, 8)).save(pic)
    ci.cue_settings["2"] = {"transition": "Image Wipe", "transition_image": pic}
    ci.cue_settings["3"] = {"transition": "Image Wipe", "transition_image": str(tmp_path / "gone.png")}
    assert ci._transition_images() == [pic, str(tmp_path / "gone.png")]
    assert ci._preshow_facts()["missing_transition_images"] == ["gone.png"]
    data = ci._build_save_data(str(tmp_path / "s.vjdeck"))
    out = show_collect.rewrite(data, {pic: "/collected/media/pic.png"}, str(tmp_path / "c.vjdeck"))
    assert out["cue_settings"]["2"]["transition_image"] == "/collected/media/pic.png"
