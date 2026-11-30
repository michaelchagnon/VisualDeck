# SPDX-License-Identifier: MPL-2.0
"""Layer animation: entrances, exits and keyframes (no GL, no UI).

A layer's animation is saved with its cell as "anim":

    {"in":   {"type", "from", "point", "duration", "delay", "ease", "on"},
     "out":  {"type", "to", "point", "duration", "ease", "on", "at"},
     "keys": [{"t", "x", "y", "scale_x", "scale_y", "rotation", "opacity", "ease"}, ...],
     "loop": bool}

Entrance and exit types: fade (a dissolve), fly (from just outside an edge, or
from a point), slide (a short move with a fade), push (from one whole display
away), zoom (from nothing), spin (a turn while growing), wipe (revealed from a
side), iris (a circle opening from the middle). "from"/"to": left, right, top,
bottom or point (then "point": [x, y], 0..1 of the display, y down).

When: an entrance plays when the cue starts ("on": "start", after "delay"
seconds) or when a remote control says so ("remote"; hidden until then). An
exit plays when the cue is left ("leave": the layer stays on top of the next
cue until it is out), "at" seconds after the cue started ("time"), or when a
remote control says so ("remote"). A remote control can also start any
layer's exit or play its entrance again.

Keyframes set position, size, rotation and opacity at times (seconds from the
cue's start); between two keys the values move with the later key's easing.
Before the first key the layer holds it, after the last it holds that one, or
starts again from the first ("loop"). The entrance and exit work on top of the
keyframed values (a fly moves the keyframed position in from outside).

`apply(layer, t, ...)` returns the layer as it is drawn t seconds into its cue.
"""
from __future__ import annotations

import math

TYPES = ("none", "fade", "fly", "slide", "push", "zoom", "spin", "wipe", "iris")
TYPE_LABELS = {"none": "None", "fade": "Fade (dissolve)", "fly": "Fly", "slide": "Slide", "push": "Push",
               "zoom": "Zoom", "spin": "Spin", "wipe": "Wipe", "iris": "Iris"}
SIDES = ("left", "right", "top", "bottom", "point")
SIDE_LABELS = {"left": "Left", "right": "Right", "top": "Top", "bottom": "Bottom", "point": "A point"}
EASES = ("linear", "in", "out", "in_out", "out_back", "out_bounce")
EASE_LABELS = {"linear": "Linear", "in": "Ease in", "out": "Ease out", "in_out": "Ease in and out",
               "out_back": "Overshoot", "out_bounce": "Bounce"}
IN_WHEN = ("start", "remote")
OUT_WHEN = ("leave", "time", "remote")
WHEN_LABELS = {"start": "When the cue starts", "remote": "By remote control", "leave": "When the cue is left",
               "time": "After a time"}
KEY_PROPS = ("x", "y", "scale_x", "scale_y", "rotation", "opacity")
MAX_KEYS = 64
MAX_SECONDS = 3600.0
SLIDE_DISTANCE = 0.1          # of the display, for "slide"
REMOTE_FADE = 0.5             # an exit asked for by remote control on a layer with no exit set
WIPE_FEATHER = 0.04           # soft edge of a wipe, of the picture's shorter side
IRIS_FEATHER = 0.06


# --- Easing -------------------------------------------------------------------------------

def ease(name, q):
    """Eased progress for q in 0..1 (out_back overshoots past 1 on the way)."""
    q = 0.0 if q <= 0.0 else 1.0 if q >= 1.0 else q
    if name == "in":
        return q * q * q
    if name == "out":
        r = 1.0 - q
        return 1.0 - r * r * r
    if name == "in_out":
        return 4.0 * q * q * q if q < 0.5 else 1.0 - (-2.0 * q + 2.0) ** 3 / 2.0
    if name == "out_back":
        c1 = 1.70158
        c3 = c1 + 1.0
        return 1.0 + c3 * (q - 1.0) ** 3 + c1 * (q - 1.0) ** 2
    if name == "out_bounce":
        n1, d1 = 7.5625, 2.75
        if q < 1 / d1:
            return n1 * q * q
        if q < 2 / d1:
            q -= 1.5 / d1
            return n1 * q * q + 0.75
        if q < 2.5 / d1:
            q -= 2.25 / d1
            return n1 * q * q + 0.9375
        q -= 2.625 / d1
        return n1 * q * q + 0.984375
    return q


# --- Cleaning -------------------------------------------------------------------------------

def _num(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if v != v or math.isinf(v):
        return default
    return min(hi, max(lo, v))


def _point(raw):
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return [_num(raw[0], -2.0, 3.0, 0.5), _num(raw[1], -2.0, 3.0, 0.5)]
    return [0.5, 0.5]


def _clean_move(raw, side_key, when_choices, default_when, default_ease):
    if not isinstance(raw, dict) or raw.get("type") not in TYPES or raw.get("type") == "none":
        return None
    out = {"type": raw["type"],
           "duration": _num(raw.get("duration", 1.0), 0.0, MAX_SECONDS, 1.0),
           "ease": raw.get("ease") if raw.get("ease") in EASES else default_ease,
           "on": raw.get("on") if raw.get("on") in when_choices else default_when}
    if out["type"] in ("fly", "slide", "push", "wipe"):
        side = raw.get(side_key)
        if side not in SIDES or (side == "point" and out["type"] != "fly"):
            side = "left"
        out[side_key] = side
        if side == "point":
            out["point"] = _point(raw.get("point"))
    if side_key == "from":
        out["delay"] = _num(raw.get("delay", 0.0), 0.0, MAX_SECONDS, 0.0)
    elif out["on"] == "time":
        out["at"] = _num(raw.get("at", 5.0), 0.0, MAX_SECONDS, 5.0)
    return out


def _clean_key(raw):
    if not isinstance(raw, dict):
        return None
    k = {"t": _num(raw.get("t", 0.0), 0.0, MAX_SECONDS, 0.0),
         "ease": raw.get("ease") if raw.get("ease") in EASES else "in_out"}
    ranges = {"x": (-5.0, 6.0), "y": (-5.0, 6.0), "scale_x": (0.0, 50.0), "scale_y": (0.0, 50.0),
              "rotation": (-36000.0, 36000.0), "opacity": (0.0, 1.0)}
    for p in KEY_PROPS:
        if p in raw:
            v = _num(raw[p], *ranges[p], None)
            if v is not None:
                k[p] = v
    return k if len(k) > 2 else None


def clean(raw):
    """A checked animation, or None when it does nothing."""
    if not isinstance(raw, dict):
        return None
    out = {}
    a = _clean_move(raw.get("in"), "from", IN_WHEN, "start", "out")
    if a:
        out["in"] = a
    b = _clean_move(raw.get("out"), "to", OUT_WHEN, "leave", "in")
    if b:
        out["out"] = b
    raw_keys = raw.get("keys") if isinstance(raw.get("keys"), list) else []
    keys = [k for k in (_clean_key(k) for k in raw_keys[:MAX_KEYS]) if k]
    if keys:
        keys.sort(key=lambda k: k["t"])
        out["keys"] = keys
        if raw.get("loop") and keys[-1]["t"] > 0:
            out["loop"] = True
    return out or None


def layer_anim(layer):
    """The cleaned animation of a render layer (its 'anim' key), or None."""
    return clean(layer.get("anim")) if isinstance(layer, dict) else None


def exits_on_leave(anim):
    return bool(anim and anim.get("out", {}).get("on") == "leave")


def exit_length(anim):
    """Seconds an exit takes (a remote control's default fade when none is set)."""
    out = (anim or {}).get("out")
    return out["duration"] if out else REMOTE_FADE


# --- Evaluation -------------------------------------------------------------------------------

def _keyed(anim, t, base):
    """The base position and opacity with the keyframes at t applied."""
    keys = anim.get("keys")
    if not keys:
        return base
    end = keys[-1]["t"]
    if anim.get("loop") and end > 0 and t > end:
        t = math.fmod(t, end)
    out = dict(base)
    for p in KEY_PROPS:
        pts = [(k["t"], k[p], k["ease"]) for k in keys if p in k]
        if not pts:
            continue
        if t <= pts[0][0]:
            out[p] = pts[0][1]
            continue
        if t >= pts[-1][0]:
            out[p] = pts[-1][1]
            continue
        for (t0, v0, _), (t1, v1, e1) in zip(pts, pts[1:]):
            if t0 <= t <= t1:
                q = ease(e1, (t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                out[p] = v0 + (v1 - v0) * q
                break
    return out


def _offset(side, point, state, extent, kind):
    """Where a fly/slide/push starts (entrance) or ends (exit): (x, y)."""
    x, y = state["x"], state["y"]
    hw, hh = extent if extent else (0.5 * max(1.0, abs(state["scale_x"])), 0.5 * max(1.0, abs(state["scale_y"])))
    if side == "point":
        return point[0], point[1]
    if kind == "slide":
        d = SLIDE_DISTANCE
        return {"left": (x - d, y), "right": (x + d, y), "top": (x, y - d), "bottom": (x, y + d)}[side]
    if kind == "push":
        return {"left": (x - 1.0, y), "right": (x + 1.0, y), "top": (x, y - 1.0), "bottom": (x, y + 1.0)}[side]
    # fly: from just outside the edge (the picture's far side on the display's edge)
    return {"left": (-hw - 0.01, y), "right": (1.0 + hw + 0.01, y),
            "top": (x, -hh - 0.01), "bottom": (x, 1.0 + hh + 0.01)}[side]


def _modify(spec, q, state, extent, side_key):
    """The state at progress q of an entrance (q: 0 start, 1 in place); exits pass 1 - progress.
    Returns (state, mask or None)."""
    kind = spec["type"]
    s = dict(state)
    mask = None
    if kind == "fade":
        s["opacity"] *= q
    elif kind in ("fly", "slide", "push"):
        ox, oy = _offset(spec.get(side_key, "left"), spec.get("point"), state, extent, kind)
        s["x"] = ox + (state["x"] - ox) * q
        s["y"] = oy + (state["y"] - oy) * q
        if kind == "slide":
            s["opacity"] *= max(0.0, min(1.0, q))
    elif kind == "zoom":
        f = max(0.0, q)
        s["scale_x"] = state["scale_x"] * f
        s["scale_y"] = state["scale_y"] * f
    elif kind == "spin":
        f = max(0.0, q)
        s["scale_x"] = state["scale_x"] * f
        s["scale_y"] = state["scale_y"] * f
        s["rotation"] = state["rotation"] - 360.0 * (1.0 - q)
    elif kind == "wipe":
        # Revealed from the side: the far inset shrinks from the whole picture to past the
        # edge (by the soft edge, so nothing of it is left at the end).
        f = WIPE_FEATHER
        inset = (1.0 - q) * (1.0 + f) - f
        far = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}[spec.get(side_key, "left")]
        mask = {"shape": "rect", "left": -f, "right": -f, "top": -f, "bottom": -f, "feather": f, "anim": True}
        mask[far] = inset
    elif kind == "iris":
        f = IRIS_FEATHER
        # From a point in the middle to an ellipse round the whole picture (inset -0.2071 =
        # (1 - sqrt 2) / 2: the ellipse through the corners), plus its soft edge.
        inset = 0.5 - q * (0.5 + 0.2071 + f)
        mask = {"shape": "ellipse", "left": inset, "right": inset, "top": inset, "bottom": inset, "feather": f,
                "anim": True}
        if q <= 0.0:
            s["opacity"] = 0.0          # an ellipse of no size still shows its very middle
    return s, mask


def _intersect(own, anim_mask):
    """The layer's own mask with a wipe's or an iris's: two rectangles meet as one;
    otherwise the animation's mask is used while it runs."""
    if not own:
        return anim_mask
    if own.get("shape") == "rect" == anim_mask.get("shape") and not own.get("invert"):
        out = dict(anim_mask)
        for side in ("left", "right", "top", "bottom"):
            out[side] = max(float(own.get(side, 0.0)), float(anim_mask[side]))
        out["feather"] = max(float(own.get("feather", 0.0)), anim_mask["feather"])
        return out
    return anim_mask


def apply(layer, t, exit_t=None, triggers=None, extent=None):
    """The layer as drawn t seconds into its cue: a copy with 'position', 'opacity' and
    'mask' changed, or the layer itself when it has no animation.

    exit_t: seconds into the cue when it was left (an exit "when the cue is left").
    triggers: {'in': t, 'out': t} seconds into the cue when a remote control asked.
    extent: the picture's half width and height in display widths and heights (how far
    a fly has to start to be outside), or None for an estimate."""
    anim = layer_anim(layer)
    if anim is None and not (triggers or {}).get("out"):
        return layer
    anim = anim or {}
    triggers = triggers or {}
    pos = layer.get("position") or {}
    base = {"x": _num(pos.get("x", 0.5), -5, 6, 0.5), "y": _num(pos.get("y", 0.5), -5, 6, 0.5),
            "scale_x": _num(pos.get("scale_x", 1.0), 0, 50, 1.0), "scale_y": _num(pos.get("scale_y", 1.0), 0, 50, 1.0),
            "rotation": _num(pos.get("rotation", 0.0), -36000, 36000, 0.0),
            "opacity": _num(layer.get("opacity", 1.0), 0, 1, 1.0)}
    state = _keyed(anim, t, base)
    mask = None

    spec = anim.get("in")
    start = None
    if spec is not None:
        start = triggers.get("in")
        if start is None and spec["on"] == "start":
            start = 0.0
        if start is None:                                  # waiting for a remote control
            state["opacity"] = 0.0
        else:
            d = spec["duration"]
            q = (t - start - spec["delay"]) / d if d > 0 else (1.0 if t >= start + spec["delay"] else 0.0)
            if q < 1.0:
                state, mask = _modify(spec, ease(spec["ease"], q), state, extent, "from")

    out = anim.get("out")
    leave = triggers.get("out")
    if leave is None and out is not None:
        if out["on"] == "time":
            leave = out.get("at", 0.0)
        elif out["on"] == "leave":
            leave = exit_t
    if leave is not None and t >= leave:
        spec = out or {"type": "fade", "duration": REMOTE_FADE, "ease": "linear", "on": "remote"}
        d = spec["duration"]
        q = (t - leave) / d if d > 0 else 1.0
        if q >= 1.0:
            state["opacity"] = 0.0
        else:
            state, m = _modify(spec, 1.0 - ease(spec["ease"], q), state, extent, "to")
            mask = m or mask

    new = dict(layer)
    new_pos = dict(pos)
    for p in ("x", "y", "scale_x", "scale_y", "rotation"):
        new_pos[p] = state[p]
    if abs(new_pos["scale_x"]) < 1e-4:
        new_pos["scale_x"] = 1e-4
    if abs(new_pos["scale_y"]) < 1e-4:
        new_pos["scale_y"] = 1e-4
    new["position"] = new_pos
    new["opacity"] = max(0.0, min(1.0, state["opacity"]))
    if mask is not None:
        new["mask"] = _intersect(layer.get("mask"), mask)
    return new


def moving(layer, t, exit_t=None, triggers=None):
    """True while the layer changes over time at t (draw every frame), False when it is
    settled until something happens (a cue change or a remote control)."""
    anim = layer_anim(layer)
    triggers = triggers or {}
    if anim is None:
        out_t = triggers.get("out")
        return out_t is not None and t < out_t + REMOTE_FADE + 0.1
    if anim.get("keys") and (anim.get("loop") or t <= anim["keys"][-1]["t"] + 0.1):
        return True
    spec = anim.get("in")
    if spec is not None:
        start = triggers.get("in", 0.0 if spec["on"] == "start" else None)
        if start is not None and t <= start + spec["delay"] + spec["duration"] + 0.1:
            return True
    out = anim.get("out")
    leave = triggers.get("out")
    if leave is None and out is not None:
        leave = out.get("at") if out["on"] == "time" else exit_t if out["on"] == "leave" else None
    if leave is not None and t <= leave + exit_length(anim) + 0.1:
        return True
    return False


def summary(anim):
    """A few words for the editor and Help: 'Fly in from left, fade out'."""
    a = clean(anim)
    if not a:
        return "None"
    parts = []
    if "in" in a:
        s = a["in"]
        parts.append(f"{TYPE_LABELS[s['type']].split(' (')[0]} in" + (f" from {s['from']}" if s.get("from") and
                                                                      s["from"] != "point" else ""))
    if "out" in a:
        s = a["out"]
        parts.append(f"{TYPE_LABELS[s['type']].split(' (')[0].lower()} out" + (f" to {s['to']}" if s.get("to") and
                                                                              s["to"] != "point" else ""))
    if "keys" in a:
        parts.append(f"{len(a['keys'])} keyframe" + ("s" if len(a["keys"]) != 1 else "") +
                     (" (loop)" if a.get("loop") else ""))
    text = ", ".join(parts)
    return text[:1].upper() + text[1:]
