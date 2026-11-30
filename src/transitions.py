# SPDX-License-Identifier: MPL-2.0
"""Cue transitions with a shape (no GL, no UI): Wipe, Push, Iris and Image Wipe.

The fades (Fade, Smooth Fade, Dip to Black) are opacities (render_engine.
transition_alphas). These four are drawn picture against picture: a transition
state carries "style": {"kind": "wipe" | "push" | "iris" | "image", "from":
left | right | top | bottom (where the new cue comes from), "soft" (the soft
edge, 0..0.5 of the way), "image" (a picture's path, for "image")}.

Wipe, Iris and Image Wipe are one idea: each point of the picture has a value
b from 0 to 1 and the new cue shows where b is below the progress (with a soft
edge): for a wipe b goes across the picture from the side the new cue comes
from, for an iris it is the distance from the middle, and for an image wipe it
is the image's brightness (dark parts first). Push slides the new cue in from
a side while the old one goes out the other.

The OpenGL engine does this in its mix shader (render_engine.MIX_FRAGMENT_SHADER);
the Pygame engines and the CPU preview use the numpy code here: the same values
(rows top first here, bottom first in GL).
"""
from __future__ import annotations

import functools
import logging
import os

import numpy as np

log = logging.getLogger("visualdeck.transitions")

KINDS = {"Wipe": "wipe", "Push": "push", "Iris": "iris", "Image Wipe": "image"}
SIDES = ("left", "right", "top", "bottom")
SIDE_LABELS = {"left": "Left", "right": "Right", "top": "Top", "bottom": "Bottom"}
DEFAULT_SOFT = 0.05
MAX_SOFT = 0.5


def clean_style(transition_type, raw):
    """The style for a transition type (None for the fades and a cut)."""
    kind = KINDS.get(transition_type)
    if kind is None:
        return None
    raw = raw if isinstance(raw, dict) else {}
    side = raw.get("from") if raw.get("from") in SIDES else "left"
    try:
        soft = float(raw.get("soft", DEFAULT_SOFT))
    except (TypeError, ValueError):
        soft = DEFAULT_SOFT
    soft = DEFAULT_SOFT if soft != soft else min(MAX_SOFT, max(0.0, soft))
    out = {"kind": kind, "from": side, "soft": soft}
    if kind == "image":
        image = raw.get("image")
        out["image"] = image if isinstance(image, str) and image.strip() else None
    return out


def style_of(transition_state):
    """The usable style of a transition state, or None (a fade). An image wipe whose
    picture cannot be read is drawn as a fade."""
    st = (transition_state or {}).get("style")
    if not isinstance(st, dict) or st.get("kind") not in KINDS.values():
        return None
    if st["kind"] == "image" and image_values(st.get("image"), 8, 8) is None:
        return None
    return st


def progress(transition_state):
    """How far the shape has moved, 0..1: a push eases in and out, the others go evenly."""
    try:
        p = min(1.0, max(0.0, float(transition_state.get("progress", 1.0))))
    except (TypeError, ValueError):
        p = 1.0
    st = transition_state.get("style") or {}
    if st.get("kind") == "push":
        return p * p * (3.0 - 2.0 * p)
    return p


@functools.lru_cache(maxsize=8)
def _image_cached(path, mtime, w, h):
    from PIL import Image
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("L").resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    except Exception as e:  # noqa: BLE001 - drawn as a fade instead
        log.warning(f"Transition picture {path} cannot be read ({e}); a fade is used")
        return None
    arr.setflags(write=False)
    return arr


def image_values(path, w, h):
    """A transition picture's brightness, 0..1, at w x h (rows top first), or None."""
    if not path:
        return None
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    return _image_cached(path, mtime, int(w), int(h))


@functools.lru_cache(maxsize=16)
def values(kind, side, w, h, image=None):
    """b for each pixel (h x w float32, rows top first): where the new cue shows first."""
    w, h = int(w), int(h)
    if kind == "image":
        arr = image_values(image, w, h)
        if arr is not None:
            return arr
        kind = "wipe"
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    if kind == "iris":
        a = w / float(h)
        dx = (u - 0.5) * a
        dy = v - 0.5
        out = np.sqrt(dx[None, :] ** 2 + dy[:, None] ** 2) / np.sqrt((0.5 * a) ** 2 + 0.25)
    else:
        line = {"left": u, "right": 1.0 - u, "top": v, "bottom": 1.0 - v}[side]
        out = np.broadcast_to(line[None, :] if side in ("left", "right") else line[:, None], (h, w))
    out = np.ascontiguousarray(out, dtype=np.float32)
    out.setflags(write=False)
    return out


def incoming(b, p, soft):
    """The new cue's share, 0..1, where the values are b, at progress p."""
    if soft <= 0:
        return (b < p).astype(np.float32) if p < 1.0 else np.ones_like(b)
    return np.clip((p * (1.0 + soft) - b) / soft, 0.0, 1.0)


def push_offsets(side, p, w, h):
    """((outgoing x, y), (incoming x, y)) in pixels, rows down: where each picture's corner goes."""
    if side == "left":
        return (round(p * w), 0), (round((p - 1.0) * w), 0)
    if side == "right":
        return (round(-p * w), 0), (round((1.0 - p) * w), 0)
    if side == "top":
        return (0, round(p * h)), (0, round((p - 1.0) * h))
    return (0, round(-p * h)), (0, round((1.0 - p) * h))


def compose(a, b, style, p):
    """Outgoing picture `a` and incoming `b` (h x w x 3 or 4 arrays, the same size, each
    over black) at progress p: the transition's picture (float32, the same channels)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    h, w = a.shape[:2]
    if style["kind"] == "push":
        out = np.zeros_like(a)
        (fx, fy), (tx, ty) = push_offsets(style["from"], p, w, h)
        for img, (ox, oy) in ((a, (fx, fy)), (b, (tx, ty))):
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(w, w + ox), min(h, h + oy)
            if x1 > x0 and y1 > y0:
                out[y0:y1, x0:x1] = img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        return out
    m = incoming(values(style["kind"], style["from"], w, h, style.get("image")), p, style["soft"])[..., None]
    return a * (1.0 - m) + b * m


def compose_u8(a, b, style, p):
    """compose() for uint8 pictures (h x w x 3, over black), quickly (OpenCV): the
    Pygame engines and the CPU preview, every frame of a transition."""
    import cv2
    a = np.ascontiguousarray(a, dtype=np.uint8)
    b = np.ascontiguousarray(b, dtype=np.uint8)
    h, w = a.shape[:2]
    if style["kind"] == "push":
        out = np.zeros_like(a)
        (fx, fy), (tx, ty) = push_offsets(style["from"], p, w, h)
        for img, (ox, oy) in ((a, (fx, fy)), (b, (tx, ty))):
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(w, w + ox), min(h, h + oy)
            if x1 > x0 and y1 > y0:
                out[y0:y1, x0:x1] = img[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        return out
    m = np.ascontiguousarray(incoming(values(style["kind"], style["from"], w, h, style.get("image")), p,
                                      style["soft"]), dtype=np.float32)
    return cv2.blendLinear(a, b, 1.0 - m, m)
