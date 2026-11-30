# SPDX-License-Identifier: MPL-2.0
"""The program preview asks for a new picture after anything that changes the output's look:
a still cue is drawn once and never previewed again by itself, so on the owner's PC
(2026-11-28) the preview kept showing the picture after a Blackout by cut, a display
effect, a mask picture, ... while the output had changed."""
from PIL import Image

from test_blind_editing import ci as blind_ci  # noqa: F401
from test_cue_activation import ci as _base_ci, commands  # noqa: F401

BLEND = {"left": 0.25, "right": 0.1, "top": 0.0, "bottom": 0.2, "gamma": 2.2, "curve": 2.0}
MESH = {"cols": 3, "rows": 3, "points": [[0, 0], [0.5, 0], [1, 0], [0.1, 0.5], [0.65, 0.6], [1, 0.5],
                                         [0, 1], [0.5, 1], [1, 1]]}


def refreshes(ci, change):
    asked = []
    ci.set_preview_dirty = lambda: asked.append(1)     # the fixture's stand-in does nothing
    change()
    return bool(asked)


def test_output_changes_ask_for_a_new_preview(blind_ci, tmp_path):  # noqa: F811
    ci = blind_ci
    pic = str(tmp_path / "mask.png")
    Image.new("L", (8, 8), 255).save(pic)
    assert refreshes(ci, lambda: ci._set_output_effect(0, [{"name": "Invert", "inputs": {}}]))
    assert refreshes(ci, lambda: ci._set_output_effect(0, None))
    assert refreshes(ci, lambda: ci._set_output_mask(0, {"image": pic}))
    assert refreshes(ci, lambda: ci._set_output_surfaces(0, [{"name": "A", "source": [0, 0, 0.5, 1]}]))
    assert refreshes(ci, lambda: ci._set_output_warp(0, [[0.1, 0], [1, 0], [1, 1], [0, 1]]))
    assert refreshes(ci, lambda: ci._set_output_blend(0, BLEND))
    assert refreshes(ci, lambda: ci._set_output_mesh(0, MESH))
    # Nothing changed: nothing asked
    assert not refreshes(ci, lambda: ci._set_output_mask(0, {"image": pic}))


def test_a_blackout_by_cut_asks_for_a_new_preview(blind_ci):  # noqa: F811
    ci = blind_ci
    ci.transition_var.set("None")
    assert refreshes(ci, ci._blackout) and ci._output_is_black()
