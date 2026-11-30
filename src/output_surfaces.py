# SPDX-License-Identifier: MPL-2.0
"""Several surfaces from one picture: a display (a projector) may show several
parts of its picture, each moved to its own place on the output with its own
corner pin and mesh (Bézier handles too). One projector can so cover three set
pieces, the floor and a screen, each with its own part of the picture.

Saved with the show as outputs.surfaces = {"<display>": [{"name": text,
"source": [x0, y0, x1, y1] (the part, 0..1 of the display's picture: its
layout, or the whole canvas of a span, y down), "rotation": degrees the part
is turned (clockwise) on the picture, "corners": the corner pin (output_warp;
absent: the whole output), "mesh": a mesh (mesh_warp; absent: none)}, ...]}.

With surfaces, the display's own corner pin, mesh and span part are not used
(each surface has its own); its edge blend and mask picture still apply, over
the whole output. Surfaces are drawn in order, a later one over an earlier
one where they meet; outside them the output is black.

No GL or UI here.
"""
from __future__ import annotations

import mesh_warp
import output_warp

MAX_SURFACES = 16
MAX_NAME = 32


def default_surface(n, source=(0.0, 0.0, 1.0, 1.0)):
    return {"name": f"Surface {n}", "source": [float(v) for v in source], "rotation": 0.0}


def clean_one(raw, n=1):
    """A checked surface (malformed parts dropped or set to their defaults), or None."""
    if not isinstance(raw, dict):
        return None
    out = default_surface(n)
    name = " ".join(str(raw.get("name") or "").split())[:MAX_NAME]
    if name:
        out["name"] = name
    try:
        x0, y0, x1, y1 = (float(v) for v in raw.get("source"))
        if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
            out["source"] = [round(v, 6) for v in (x0, y0, x1, y1)]
    except (TypeError, ValueError):
        pass
    try:
        r = float(raw.get("rotation", 0.0))
        if r == r and abs(r) != float("inf"):
            out["rotation"] = round(r % 360.0, 4)
    except (TypeError, ValueError):
        pass
    c = output_warp.clean(raw.get("corners")) if raw.get("corners") is not None else None
    if c is not None:
        out["corners"] = [list(p) for p in c]
    m = mesh_warp.clean(raw.get("mesh")) if raw.get("mesh") is not None else None
    if m is not None:
        out["mesh"] = mesh_warp.as_dict(m)
    return out


def clean(raw):
    """A display's surfaces, checked (an empty list when there are none)."""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw[:MAX_SURFACES]:
        s = clean_one(item, len(out) + 1)
        if s is not None:
            out.append(s)
    return out


def for_engine(surfaces):
    """What the engines draw: a tuple of (source (x0, y0, x1, y1), rotation, corners or None,
    mesh or None) per surface (hashable, so their caches can key on it)."""
    out = []
    for s in clean(surfaces):
        corners = output_warp.clean(s.get("corners")) if s.get("corners") else None
        mesh = mesh_warp.clean(s.get("mesh")) if s.get("mesh") else None
        out.append((tuple(s["source"]), float(s.get("rotation", 0.0)), corners, mesh))
    return tuple(out)


def describe(surfaces, width, height):
    """One line per surface, for the window and Output Health."""
    lines = []
    for s in clean(surfaces):
        x0, y0, x1, y1 = s["source"]
        part = (f"{int(round(x0 * width))},{int(round(y0 * height))} to "
                f"{int(round(x1 * width))},{int(round(y1 * height))}")
        extra = []
        if s.get("rotation"):
            extra.append(f"turned {s['rotation']:g}°")
        if s.get("corners"):
            extra.append("pinned")
        if s.get("mesh"):
            extra.append("mesh")
        lines.append(f"{s['name']}: picture {part}" + (f" ({', '.join(extra)})" if extra else ""))
    return lines
