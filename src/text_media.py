# SPDX-License-Identifier: MPL-2.0
"""Text and surtitle media (Insert › Add Text…, Insert › Surtitles…).

A text item is drawn once into a transparent PNG the size of its display, so
it plays like any still image in every render mode, in thumbnails, the editor
and Collect Show. The show keeps each item's spec (`text_media`: {png path:
spec}), so Edit Text… can draw it again, and a show opened where a PNG is
missing draws it again from the spec.

A spec: {"text", "font", "size" (px), "color" "#rrggbb", "align" left|center|
right, "valign" top|middle|bottom, "margin" (% of the height), "width" (% of
the picture's width the lines may use), "outline" (px), "outline_color",
"box" (bool: a box behind the text), "box_color", "box_opacity" (0-1),
"line_spacing" (x the size), "canvas" [w, h]}.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

FONTS = {   # name -> font files tried in order (Windows names first, then common Linux/macOS ones)
    "Sans": ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf",
             "Helvetica.ttc"],
    "Sans Bold": ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
                  "Arial Bold.ttf"],
    "Serif": ["georgia.ttf", "times.ttf", "DejaVuSerif.ttf", "LiberationSerif-Regular.ttf", "Times New Roman.ttf"],
    "Mono": ["consola.ttf", "cour.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "Courier New.ttf"],
}
DEFAULT = {"text": "", "font": "Sans", "size": 64, "color": "#ffffff", "align": "center", "valign": "bottom",
           "margin": 6.0, "width": 90.0, "outline": 3, "outline_color": "#000000", "box": False,
           "box_color": "#000000", "box_opacity": 0.6, "line_spacing": 1.2, "canvas": [1920, 1080]}
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def clean(spec):
    """A complete, checked spec (unknown keys dropped, bad values replaced by the defaults)."""
    s = dict(DEFAULT)
    if not isinstance(spec, dict):
        return s
    if isinstance(spec.get("text"), str):
        s["text"] = spec["text"][:5000].replace("\r\n", "\n")
    if isinstance(spec.get("font"), str) and (spec["font"] in FONTS or os.path.isabs(spec["font"])):
        s["font"] = spec["font"]
    for key, lo, hi in (("size", 6, 1000), ("outline", 0, 50)):
        v = spec.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi:
            s[key] = int(v)
    for key, lo, hi in (("margin", 0, 45), ("width", 10, 100), ("box_opacity", 0, 1), ("line_spacing", 0.8, 3)):
        v = spec.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi:
            s[key] = float(v)
    for key in ("color", "outline_color", "box_color"):
        if isinstance(spec.get(key), str) and _HEX.match(spec[key]):
            s[key] = spec[key].lower()
    if spec.get("align") in ("left", "center", "right"):
        s["align"] = spec["align"]
    if spec.get("valign") in ("top", "middle", "bottom"):
        s["valign"] = spec["valign"]
    s["box"] = bool(spec.get("box", False))
    c = spec.get("canvas")
    if isinstance(c, (list, tuple)) and len(c) == 2 and all(isinstance(v, int) and 16 <= v <= 16384 for v in c):
        s["canvas"] = [int(c[0]), int(c[1])]
    return s


def font_path(name):
    """The font file for a spec's font: a path as given, or the first of FONTS[name] found."""
    if os.path.isabs(name):
        return name if os.path.exists(name) else None
    dirs = []
    if sys.platform == "win32":
        dirs.append(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    elif sys.platform == "darwin":
        dirs += ["/System/Library/Fonts/Supplemental", "/Library/Fonts", "/System/Library/Fonts"]
    else:
        dirs += ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation",
                 "/usr/share/fonts/TTF", "/usr/share/fonts/dejavu", "/usr/share/fonts"]
    for f in FONTS.get(name, FONTS["Sans"]):
        for d in dirs:
            p = os.path.join(d, f)
            if os.path.exists(p):
                return p
    return None


def _font(spec):
    path = font_path(spec["font"])
    try:
        return ImageFont.truetype(path, spec["size"]) if path else ImageFont.load_default(spec["size"])
    except (OSError, TypeError):
        return ImageFont.load_default()


def _wrap(draw, text, font, max_w):
    lines = []
    for para in text.split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            trial = w if not cur else cur + " " + w
            if draw.textlength(trial, font=font) <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def _rgba(hex_color, alpha=1.0):
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5)) + (int(round(alpha * 255)),)


def render(spec):
    """The text as a transparent RGBA picture of the spec's canvas size."""
    s = clean(spec)
    w, h = s["canvas"]
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if not s["text"].strip():
        return img
    draw = ImageDraw.Draw(img)
    font = _font(s)
    lines = _wrap(draw, s["text"], font, w * s["width"] / 100.0)
    step = s["size"] * s["line_spacing"]
    widths = [draw.textlength(ln, font=font) for ln in lines]
    block_h = step * (len(lines) - 1) + s["size"]
    margin = h * s["margin"] / 100.0
    top = {"top": margin, "middle": (h - block_h) / 2, "bottom": h - margin - block_h}[s["valign"]]
    side = (w - w * s["width"] / 100.0) / 2

    def x_of(lw):
        return {"left": side, "center": (w - lw) / 2, "right": w - side - lw}[s["align"]]
    if s["box"]:
        pad = s["size"] * 0.35
        box = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(box)
        x0 = min(x_of(lw) for lw in widths) - pad
        x1 = max(x_of(lw) + lw for lw in widths) + pad
        bd.rectangle([x0, top - pad, x1, top + block_h + pad], fill=_rgba(s["box_color"], s["box_opacity"]))
        img = Image.alpha_composite(img, box)
        draw = ImageDraw.Draw(img)
    for i, (ln, lw) in enumerate(zip(lines, widths)):
        draw.text((x_of(lw), top + i * step), ln, font=font, fill=_rgba(s["color"]),
                  stroke_width=s["outline"], stroke_fill=_rgba(s["outline_color"]))
    return img


def file_for(spec, folder):
    """Where a spec's picture is kept: <folder>/<first words>-<hash of the spec>.png."""
    s = clean(spec)
    key = hashlib.sha1(json.dumps(s, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    words = re.sub(r"[^\w]+", "-", s["text"].strip().lower())[:32].strip("-") or "text"
    return os.path.join(folder, f"{words}-{key}.png")


def make(spec, folder):
    """Draw the spec into its PNG in `folder` (kept if it already exists). Returns the path."""
    path = file_for(spec, folder)
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        tmp = path + ".tmp.png"
        render(spec).save(tmp)
        os.replace(tmp, path)
    return path


def split_titles(script):
    """Surtitles from a pasted script: blocks separated by blank lines, each one title."""
    blocks, cur = [], []
    for line in str(script or "").replace("\r\n", "\n").split("\n"):
        if line.strip():
            cur.append(line.strip())
        elif cur:
            blocks.append("\n".join(cur))
            cur = []
    if cur:
        blocks.append("\n".join(cur))
    return blocks
