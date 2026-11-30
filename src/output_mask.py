# SPDX-License-Identifier: MPL-2.0
"""Mask images per display: a picture the size of the output (any size; it is
stretched) whose white parts show and black parts are hidden, with the grays in
between, to keep projection off parts of a set, a proscenium or the audience.
It is applied last, in the projector's own coordinates (after the corner pin,
mesh and edge blend), so it stays where it was drawn whatever the picture does.

Saved with the show as outputs.masks = {"<display>": {"image": path,
"invert": bool}}. The OpenGL engine multiplies in its warp and mesh shaders
(render_engine), the Pygame engines with `apply` here.

No GL or UI here.
"""
from __future__ import annotations

import functools
import logging
import os

import numpy as np

log = logging.getLogger("visualdeck.output_mask")

MAX_SIDE = 4096          # a mask picture larger than this is scaled down when it is read


def clean(raw):
    """{"image": path, "invert": bool} or None (no image)."""
    if not isinstance(raw, dict):
        return None
    image = raw.get("image")
    if not isinstance(image, str) or not image.strip():
        return None
    out = {"image": image.strip()}
    if raw.get("invert") is True:
        out["invert"] = True
    return out


@functools.lru_cache(maxsize=8)
def _read(path, mtime):
    from PIL import Image
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE))
            arr = np.asarray(im, dtype=np.uint8).copy()
    except Exception as e:  # noqa: BLE001 - the display is drawn unmasked
        log.warning(f"Mask picture {path} cannot be read ({e}); the display is not masked")
        return None
    arr.setflags(write=False)
    return arr


def picture(path):
    """The mask's brightness (uint8, rows top first, its own size), or None if it cannot be read."""
    try:
        mtime = os.path.getmtime(path)
    except (OSError, TypeError):
        return None
    return _read(path, mtime)


@functools.lru_cache(maxsize=8)
def _sized(path, mtime, invert, w, h):
    import cv2
    arr = _read(path, mtime)
    if arr is None:
        return None
    out = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA if w < arr.shape[1] else cv2.INTER_LINEAR)
    if invert:
        out = 255 - out
    out = np.ascontiguousarray(out)
    out.setflags(write=False)
    return out


def at_size(mask, w, h):
    """The mask (a cleaned dict) as uint8 h x w, inverted if asked, or None."""
    try:
        mtime = os.path.getmtime(mask["image"])
    except (OSError, TypeError, KeyError):
        return None
    return _sized(mask["image"], mtime, bool(mask.get("invert")), int(w), int(h))


def apply(arr, mask):
    """An h x w x 3/4 uint8 picture (any channel order; alpha kept) with the mask multiplied in."""
    import cv2
    h, w = arr.shape[:2]
    m = at_size(mask, w, h)
    if m is None:
        return arr
    out = np.ascontiguousarray(arr).copy()
    k = cv2.merge([m, m, m])
    out[..., :3] = cv2.multiply(out[..., :3], k, scale=1.0 / 255.0)
    return out
