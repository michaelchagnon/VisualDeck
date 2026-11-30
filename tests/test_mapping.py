# SPDX-License-Identifier: MPL-2.0
"""Mapping (1.1 group F): mask pictures per display, turned slices, Bézier handles on the mesh,
several surfaces from one picture, presets keeping all of it, and a grid per surface."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import mesh_warp as mw
import output_mask as om
import output_presets as op
import output_surfaces as osf
import show_collect
import span as span_mod
import test_patterns as tp
from test_blind_editing import ci as blind_ci  # noqa: F401
from test_cue_activation import ci as _base_ci, commands  # noqa: F401
from test_render_gl import close, run_gl_scenario


def test_mapping_on_the_gpu(fixtures, x_display):
    r = run_gl_scenario("mapping", fixtures, x_display)
    G, R, B, K = [0, 255, 0], [255, 0, 0], [0, 0, 255], [0, 0, 0]
    assert r["mask"]["left"] == K and close(r["mask"]["right"], G, 3), r
    # the first frame with the new mask too (its texture is made in it; a still cue keeps that frame)
    assert r["mask_first_frame"]["left"] == K and close(r["mask_first_frame"]["right"], G, 3), r
    assert close(r["mask_inverted"]["left"], R, 3) and r["mask_inverted"]["right"] == K, r
    assert close(r["surfaces"]["left"], G, 3) and close(r["surfaces"]["right"], R, 3), r       # halves swapped
    assert r["one_surface"]["left"] == K and close(r["one_surface"]["right"], R, 3), r
    assert close(r["slice"]["top"], R, 3) and close(r["slice"]["bottom"], B, 3), r
    assert close(r["slice_turned"]["left"], R, 3) and close(r["slice_turned"]["right"], B, 3), r   # turned


# --- mask pictures ---------------------------------------------------------------------------

def test_mask_clean_and_apply(tmp_path):
    assert om.clean(None) is None and om.clean({"image": " "}) is None
    assert om.clean({"image": "/m.png", "invert": 1}) == {"image": "/m.png"}
    p = str(tmp_path / "m.png")
    m = Image.new("L", (4, 2), 0)
    m.paste(255, (2, 0, 4, 2))
    m.save(p)
    arr = np.full((20, 40, 4), 200, np.uint8)
    out = om.apply(arr, {"image": p})
    assert out[10, 5, 0] == 0 and out[10, 35, 0] == 200 and out[10, 5, 3] == 200      # alpha kept
    out = om.apply(arr, {"image": p, "invert": True})
    assert out[10, 5, 0] == 200 and out[10, 35, 0] == 0
    assert om.apply(arr, {"image": str(tmp_path / "gone.png")}) is arr                # unreadable: unmasked


# --- turned slices ---------------------------------------------------------------------------

def test_span_slices_keep_their_turn():
    raw = {"displays": [1], "overlap": 0, "canvas": [3840, 1080], "slices": {"1": [960, 0, 1920, 1080]},
           "rotations": {"1": -90, "2": 45}}
    sp = span_mod.clean(raw)
    assert sp["rotations"] == {"1": 270.0}
    mons = [SimpleNamespace(width=1920, height=1080)] * 2
    (cw, ch), parts = span_mod.layout(mons, sp)
    assert parts[1]["rotation"] == 270.0
    assert "turned 270°" in span_mod.describe(mons, sp)[1]
    assert "rotations" not in span_mod.clean(dict(raw, rotations={"1": 360}))


# --- Bézier handles ------------------------------------------------------------------------------

def test_mesh_handles_bend_the_surface_and_round_trip():
    raw = {"cols": 3, "rows": 3, "points": [[i / 2, j / 2] for j in range(3) for i in range(3)]}
    assert mw.clean(raw) is None                                               # flat: nothing
    curved = dict(raw, handles={"4": [0.5, 0.0, 0.25, 0.5]})
    m = mw.clean(curved)
    assert m is not None and len(m) == 4 and mw.as_dict(m)["handles"] == {"4": [0.5, 0.0, 0.25, 0.5]}
    assert mw.evaluate(m, 0.5, 0.5) == pytest.approx((0.5, 0.5))                 # through its point
    assert mw.evaluate(m, 0.5, 0.75)[0] != pytest.approx(0.5)                     # its v handle leans
    tu, tv = mw.tangents(mw.parse(raw))
    assert tu[1, 1] == pytest.approx([0.5, 0.0]) and tv[1, 1] == pytest.approx([0.0, 0.5])
    # the smooth tangents written as handles give the same surface as none
    same = dict(raw, points=[[0.0, 0.0], [0.55, 0.05], [1, 0], [0, 0.5], [0.5, 0.5], [1, 0.5], [0, 1], [0.5, 1],
                              [1, 1]])
    plain = mw.parse(same)
    tu, tv = mw.tangents(plain)
    explicit = mw.parse(dict(same, handles={str(i): [*tu[i // 3, i % 3], *tv[i // 3, i % 3]] for i in range(9)}))
    us = np.linspace(0, 1, 9)
    assert np.abs(mw.surface(plain, us, us) - mw.surface(explicit, us, us)).max() < 1e-9
    assert mw.parse(dict(raw, handles={"9": [0, 0, 0, 0], "1": [9, 0, 0, 0], "x": 1})) == mw.parse(raw)


# --- surfaces --------------------------------------------------------------------------------------

def test_surfaces_clean_and_describe():
    assert osf.clean(None) == [] and osf.clean([1, None]) == []
    got = osf.clean([{"name": "  Left   wall ", "source": [0.5, 0, 0.2, 1], "rotation": -90,
                      "corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "mesh": {"cols": 2}},
                     {"corners": [[0.1, 0], [1, 0], [1, 1], [0, 1]]}])
    assert got[0] == {"name": "Left wall", "source": [0.0, 0.0, 1.0, 1.0], "rotation": 270.0}   # no pin, no mesh
    assert got[1]["corners"][0] == [0.1, 0.0]
    assert got[1]["name"] == "Surface 2"
    assert len(osf.clean([{}] * 40)) == osf.MAX_SURFACES
    eng = osf.for_engine([{"source": [0, 0, 0.5, 1], "corners": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]}])
    assert eng[0][0] == (0, 0, 0.5, 1) and eng[0][2] is not None and hash(eng)
    assert osf.describe([{"name": "A", "source": [0, 0, 0.5, 1], "rotation": 90}], 1920, 1080) == \
        ["A: picture 0,0 to 960,1080 (turned 90°)"]


def test_balanced_mode_masks_turns_and_surfaces(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    import render_engine as rem
    pygame.display.init()
    pygame.display.set_mode((1, 1))
    try:
        eng = rem.PygameRenderEngine(media_manager=None, mode="cpu")
        eng.monitors = [SimpleNamespace(x=0, y=0, width=80, height=40)]
        pic = pygame.Surface((80, 40), pygame.SRCALPHA)
        pic.fill((255, 0, 0, 255), pygame.Rect(0, 0, 40, 40))
        pic.fill((0, 255, 0, 255), pygame.Rect(40, 0, 40, 40))
        mp = str(tmp_path / "m.png")
        m = Image.new("L", (2, 1), 0)
        m.putpixel((1, 0), 255)
        m.save(mp)
        eng.set_output_masks({0: {"image": mp}})
        out = eng._warp_surface(pic, 0)
        assert tuple(out.get_at((5, 20)))[:3] == (0, 0, 0) and tuple(out.get_at((75, 20)))[:3] == (0, 255, 0)
        eng.set_output_masks({})
        eng.set_output_surfaces({0: [{"source": [0, 0, 0.5, 1], "corners": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]},
                                     {"source": [0.5, 0, 1, 1], "corners": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}]})
        for _ in range(50):                      # the pin tables are built in the background
            out = eng._warp_surface(pic, 0)
            if eng._pin_maps.get((0, 0)) and eng._pin_maps.get((0, 1)):
                break
            import time
            time.sleep(0.02)
        out = eng._warp_surface(pic, 0)
        assert tuple(out.get_at((10, 20)))[:3] == (0, 255, 0) and tuple(out.get_at((70, 20)))[:3] == (255, 0, 0)
        eng.set_output_surfaces({})
        canvas = pygame.Surface((80, 80), pygame.SRCALPHA)
        canvas.fill((255, 0, 0, 255), pygame.Rect(0, 0, 80, 40))
        canvas.fill((0, 0, 255, 255), pygame.Rect(0, 40, 80, 40))
        eng.set_output_regions({0: {"rect": [0, 0.25, 1, 0.75], "canvas": [80, 80], "rotation": 90}})
        out = eng._region_surface(canvas, 0)
        assert out.get_size() == (80, 40)
        assert tuple(out.get_at((3, 20)))[:3] == (255, 0, 0) and tuple(out.get_at((76, 20)))[:3] == (0, 0, 255)
    finally:
        pygame.display.quit()


# --- presets, Collect Show, Preshow Check, the grid per surface ------------------------------------------

def test_presets_keep_masks_surfaces_and_extra_displays():
    mons = [SimpleNamespace(width=1920, height=1080)] * 3
    p = op.capture("Multiple", {"0": 1}, {}, {}, mons, masks={"1": {"image": "/m.png", "invert": True}},
                   extra_screens={"0": [2, 2, 1]},
                   surfaces={"1": [{"name": "Floor", "source": [0, 0.5, 1, 1]}]})
    assert p["masks"] == {"1": {"image": "/m.png", "invert": True}} and p["extra_screens"] == {"0": [1, 2]}
    assert p["surfaces"]["1"][0]["name"] == "Floor" and op.used_displays(p) == {1, 2}
    assert "mask on 1" in op.summary(p) and "surfaces on 1" in op.summary(p)
    assert op.clean({"mode": "None"})["masks"] == {}                      # presets saved before 1.1


def test_grid_per_surface(tmp_path):
    img = tp.make("surfaces", 400, 200, "D0", parts=[("A", (0, 0, 200, 200), 0.0), ("B", (200, 0, 400, 200), 90.0)])
    assert img.size == (400, 200) and img.getpixel((0, 100)) == (255, 255, 255)     # A's edge
    assert tp.make("surfaces", 400, 200, "D0").getpixel((0, 0)) == tp.make("grid", 400, 200, "D0").getpixel((0, 0))
    a = tp.ensure_file("surfaces", 400, 200, "D0", str(tmp_path), [("A", (0, 0, 200, 200), 0.0)])
    b = tp.ensure_file("surfaces", 400, 200, "D0", str(tmp_path), [("A", (0, 0, 100, 200), 0.0)])
    assert a != b and os.path.exists(a) and os.path.exists(b)


def test_show_keeps_mapping_and_collect_and_preshow(blind_ci, tmp_path):
    ci = blind_ci
    pic = str(tmp_path / "mask.png")
    Image.new("L", (8, 8), 255).save(pic)
    ci._set_output_mask(0, {"image": pic})
    ci._set_output_mask(1, {"image": str(tmp_path / "gone.png")})
    ci._set_output_surfaces(0, [{"name": "A", "source": [0, 0, 0.5, 1]}])
    assert commands(ci, "set_surfaces")[-1]["surfaces"]["0"][0]["name"] == "A"
    data = ci._build_save_data(str(tmp_path / "s.vjdeck"))
    assert data["outputs"]["masks"]["0"] == {"image": pic} and data["outputs"]["surfaces"]["0"][0]["name"] == "A"
    out = show_collect.rewrite(data, {pic: "/c/media/mask.png"}, str(tmp_path / "c.vjdeck"))
    assert out["outputs"]["masks"]["0"]["image"] == "/c/media/mask.png"
    assert ci._preshow_facts()["missing_mask_images"] == ["display 1: gone.png"]
    ci._set_output_surfaces(0, [])
    assert "0" not in ci.output_surfaces


def test_corner_pin_window_surfaces_handles_and_mask(blind_ci, tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("needs a display")
    import ui_theme
    import control_interface as ci_mod
    ci = blind_ci
    root = tk.Tk()
    root.withdraw()
    ui_theme.apply(root)
    ci.root = root
    ci.re.monitors = [SimpleNamespace(x=0, y=0, width=1920, height=1080)]
    ci.selected_display = 0
    ci._layout_size = lambda display: (1920, 1080)
    try:
        win = ci._open_corner_pin()
        vd = win._vd
        M, CW, h = vd["M"], vd["CW"], vd["ch"]()
        ev = lambda x, y, state=0: SimpleNamespace(x=x, y=y, state=state)  # noqa: E731
        # a display corner pin first; the first surface takes it over
        vd["press"](ev(M + 3, M + 2))
        vd["motion"](ev(M + 0.1 * CW, M + 0.1 * h))
        assert ci.output_warps["0"][0] == pytest.approx([0.1, 0.1], abs=1e-3)
        assert vd["add_surface"]() == 0
        assert "0" not in ci.output_warps and ci.output_surfaces["0"][0]["corners"][0] == pytest.approx([0.1, 0.1],
                                                                                                         abs=1e-3)
        assert vd["surf_var"].get() == "Surface 1"
        vd["src_vars"][2].set("960")                                     # its part: the left half
        vd["sname_var"].set("Left")
        assert ci.output_surfaces["0"][0]["source"] == [0.0, 0.0, 0.5, 1.0]
        assert ci.output_surfaces["0"][0]["name"] == "Left"
        vd["srot_var"].set("x")                                          # half-typed: nothing changes
        assert ci.output_surfaces["0"][0]["rotation"] == 0.0
        vd["srot_var"].set("15")
        assert ci.output_surfaces["0"][0]["rotation"] == 15.0
        vd["src_vars"][0].set("2000")
        assert "inside the picture" in vd["surf_note"].cget("text")
        vd["src_vars"][0].set("0")
        assert vd["add_surface"]() == 1
        two = ci.output_surfaces["0"]
        assert len(two) == 2 and two[1]["corners"][0] == [0.25, 0.25]
        # dragging a corner now moves surface 2's pin, not surface 1's nor the display's
        vd["press"](ev(M + 0.25 * CW, M + 0.25 * h))
        vd["motion"](ev(M + 0.3 * CW, M + 0.2 * h))
        assert ci.output_surfaces["0"][1]["corners"][0] == pytest.approx([0.3, 0.2], abs=2e-3)
        assert ci.output_surfaces["0"][0]["corners"][0] == pytest.approx([0.1, 0.1], abs=1e-3)
        assert "0" not in ci.output_warps
        # Bézier handles on surface 2's mesh
        vd["bezier_on"].set(True)
        assert vd["mesh_on"].get()
        hp = vd["handle_points"]()
        assert hp["u+"][0] > hp["u-"][0]
        assert vd["commit_handle"]("u+", hp["u+"][0], hp["u+"][1] + 0.05)
        mesh = ci.output_surfaces["0"][1]["mesh"]
        assert mesh["handles"]["4"][1] == pytest.approx(0.15, abs=1e-6)  # 3 x the handle's move
        vd["smooth_point"]()
        assert "mesh" not in ci.output_surfaces["0"][1]                  # smooth and flat: no mesh
        vd["delete_surface"]()
        vd["delete_surface"]()
        assert "0" not in ci.output_surfaces and vd["surf_var"].get() == "Whole display"
        # the mask picture
        pic = str(tmp_path / "m.png")
        Image.new("L", (4, 4), 255).save(pic)
        monkeypatch.setattr(ci_mod.filedialog, "askopenfilename", lambda **k: pic)
        vd["mask_set"](pic)
        assert ci.output_masks["0"] == {"image": pic} and vd["mask_lbl"].cget("text") == "m.png"
        vd["mask_inv"].set(True)
        vd["mask_set"]()
        assert ci.output_masks["0"] == {"image": pic, "invert": True}
        vd["mask_set"](clear=True)
        assert ci.output_masks == {} and commands(ci, "set_masks")[-1]["masks"] == {}
        win.destroy()
    finally:
        root.destroy()
