# SPDX-License-Identifier: MPL-2.0
"""Generators: pictures made by VisualDeck itself, played as live sources
(gen://), so they work in every render mode, take effects, masks and
animation like any layer, and need no media file:
- color: one color;
- gradient: two colors, linear at any angle or radial from the middle;
- noise: soft moving clouds between two colors (smooth value noise; Size is
  the size of a cloud as a share of the picture's width, Speed how many
  times a second it changes, 0 = still);
- text: live text, drawn like Add Text (text_media.py) and drawn again when
  it changes: {time} (14:05:09), {hm} (14:05) and {date} (2026-11-28) are
  replaced by this computer's clock; Scroll moves it across from right to
  left as a ticker (pixels a second; 0 = still).

A generator is its URL: gen://<kind>?<settings>&w=<width>&h=<height>, e.g.
gen://gradient?a=000000&angle=90&b=2060ff&h=1080&shape=linear&w=1920 (keys
sorted, colors without '#'). `url` builds one, `parse` reads one back
(settings checked; unknown keys dropped), `Generator` is the live source (the
Generators plugin, plugins/generators, registers it for gen://), `frame`
draws one picture at a time (thumbnails and the editor use it too).

No UI here.
"""
from __future__ import annotations

import math
import re
import time
from urllib.parse import parse_qsl, quote, urlencode

import numpy as np

SCHEME = "gen"
KINDS = ("color", "gradient", "noise", "text")
KIND_LABELS = {"color": "Color", "gradient": "Gradient", "noise": "Noise", "text": "Live text"}
DEFAULT_SIZE = (1920, 1080)
MIN_SIDE, MAX_SIDE = 16, 4096
STILL_RESEND = 1.0          # a still generator sends its picture again every second
_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")

# Settings per kind: key -> (type, default, low, high) for numbers, (type, default, choices) for "choice".
SETTINGS = {
    "color": {"c": ("color", "#ff8000")},
    "gradient": {"a": ("color", "#000000"), "b": ("color", "#2060ff"),
                 "angle": ("float", 90.0, -360.0, 360.0), "shape": ("choice", "linear", ("linear", "radial"))},
    "noise": {"a": ("color", "#000000"), "b": ("color", "#ffffff"), "scale": ("float", 0.15, 0.02, 1.0),
              "speed": ("float", 0.5, 0.0, 10.0), "seed": ("int", 1, 0, 9999)},
    "text": {"t": ("text", "{time}"), "font": ("choice", "Sans Bold", ("Sans", "Sans Bold", "Serif", "Mono")),
             "size": ("int", 120, 6, 1000), "c": ("color", "#ffffff"), "outline": ("int", 3, 0, 50),
             "oc": ("color", "#000000"), "align": ("choice", "center", ("left", "center", "right")),
             "valign": ("choice", "middle", ("top", "middle", "bottom")),
             "scroll": ("float", 0.0, 0.0, 2000.0)},
}
MAX_TEXT = 500


def _color(v, default):
    m = _HEX.match(str(v or "").strip())
    return "#" + m.group(1).lower() if m else default


def clean(kind, raw):
    """{key: value} for `kind`, every key present, checked (bad values: the defaults)."""
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for key, spec in SETTINGS.get(kind, {}).items():
        t, default = spec[0], spec[1]
        v = raw.get(key, default)
        if t == "color":
            out[key] = _color(v, default)
        elif t == "text":
            out[key] = str(v if v is not None else default).replace("\r\n", "\n")[:MAX_TEXT]
        elif t == "choice":
            out[key] = v if v in spec[2] else default
        else:
            try:
                f = float(v)
                if f != f:
                    raise ValueError
            except (TypeError, ValueError):
                f = float(default)
            f = min(spec[3], max(spec[2], f))
            out[key] = int(round(f)) if t == "int" else round(f, 4)
    return out


def clean_size(w, h):
    def side(v, d):
        try:
            return min(MAX_SIDE, max(MIN_SIDE, int(v)))
        except (TypeError, ValueError):
            return d
    return side(w, DEFAULT_SIZE[0]), side(h, DEFAULT_SIZE[1])


def url(kind, settings=None, size=DEFAULT_SIZE):
    """The gen:// URL of a generator (settings checked)."""
    if kind not in KINDS:
        raise ValueError(f"unknown generator {kind!r}")
    s = clean(kind, settings)
    w, h = clean_size(*size)
    q = {k: (v[1:] if SETTINGS[kind][k][0] == "color" else v) for k, v in s.items()}
    q.update(w=w, h=h)
    return f"{SCHEME}://{kind}?" + urlencode(sorted(q.items()), quote_via=quote)


def is_generator(path):
    return str(path or "").lower().startswith(SCHEME + "://")


def parse(u):
    """(kind, settings, (w, h)) of a gen:// URL, or None if it is not one."""
    if not is_generator(u):
        return None
    rest = str(u).split("://", 1)[1]
    kind, _, query = rest.partition("?")
    kind = kind.strip("/").lower()
    if kind not in KINDS:
        return None
    raw = dict(parse_qsl(query, keep_blank_values=True))
    return kind, clean(kind, raw), clean_size(raw.get("w"), raw.get("h"))


def describe(u):
    """'Noise, 1920 × 1080' for lists and headers ('' if not a generator)."""
    p = parse(u)
    if p is None:
        return ""
    kind, s, (w, h) = p
    what = KIND_LABELS[kind]
    if kind == "color":
        what += f" {s['c']}"
    elif kind == "text":
        what += f" “{s['t'][:24]}”"
    return f"{what}, {w} × {h}"


def moves(u):
    """True if the generator's picture changes by itself (noise with speed, text with a clock or scroll)."""
    p = parse(u)
    if p is None:
        return False
    kind, s, _ = p
    if kind == "noise":
        return s["speed"] > 0
    if kind == "text":
        return s["scroll"] > 0 or bool(re.search(r"\{(time|hm|date)\}", s["t"]))
    return False


# --- drawing -----------------------------------------------------------------------------------

def _rgb(hex_color):
    return np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def _ramp(t, a, b):
    """uint8 (h, w, 3): colors a..b at t (0..1, float32 (h, w))."""
    import cv2
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    steps = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
    lut[:, 0, :] = np.clip(np.rint(_rgb(a) * (1 - steps) + _rgb(b) * steps), 0, 255).astype(np.uint8)
    idx = np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(cv2.merge([idx, idx, idx]), lut)


def _gradient(s, w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (x + 0.5) / w - 0.5
    y = (y + 0.5) / h - 0.5
    if s["shape"] == "radial":
        aspect = w / float(h)
        d = np.sqrt((x * aspect) ** 2 + y ** 2)
        t = d / math.hypot(0.5 * aspect, 0.5)
    else:
        # angle 0: from the left (a) to the right (b); 90: from the top to the bottom (y goes down)
        ang = math.radians(s["angle"])
        cx, cy = math.cos(ang), math.sin(ang)
        aspect = w / float(h)
        p = x * aspect * cx + y * cy
        half = abs(0.5 * aspect * cx) + abs(0.5 * cy)
        t = (p / half + 1.0) / 2.0 if half > 0 else np.zeros_like(p)
    return _ramp(np.clip(t, 0.0, 1.0).astype(np.float32), s["a"], s["b"])


def _grid(seed, k, gw, gh):
    rng = np.random.default_rng((int(seed) * 1000003 + int(k)) & 0xFFFFFFFF)
    return rng.random((gh, gw), dtype=np.float32)


def _noise(s, w, h, t):
    import cv2
    gw = max(2, int(round(1.0 / s["scale"]))) + 1
    gh = max(2, int(round(gw * h / float(w)))) + 1
    pos = t * s["speed"]
    k = math.floor(pos)
    f = pos - k
    f = f * f * (3 - 2 * f)                     # smoothstep: no jolt at each step
    g = _grid(s["seed"], k, gw, gh) * (1 - f) + _grid(s["seed"], k + 1, gw, gh) * f
    # The clouds are smooth: drawn at a quarter of the size (at least 16 pixels a cell) and
    # enlarged once by OpenCV, they differ from drawing them at full size by at most 7 levels
    # of 255 and 0.25 on average (sizes 640 x 360 to 3840 x 2160, every Size; measured
    # 2026-11-28), at a sixth of the cost.
    # At full size the numpy work held Python's lock long enough to make the render thread late
    # (owner's PC, 1080p noise: 14 % of frames late).
    sw = min(w, max(gw * 16, (w + 3) // 4))
    sh = min(h, max(gh * 16, (h + 3) // 4))
    v = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_CUBIC)
    v = (v - 0.15) / 0.7                        # the middle of the spread across the whole ramp
    small = _ramp(np.clip(v, 0.0, 1.0).astype(np.float32), s["a"], s["b"])
    if (sw, sh) == (w, h):
        return small
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def text_of(s, now=None):
    """The text with {time}, {hm} and {date} replaced from the clock (local time)."""
    lt = time.localtime(now)
    return (s["t"].replace("{time}", time.strftime("%H:%M:%S", lt)).replace("{hm}", time.strftime("%H:%M", lt))
            .replace("{date}", time.strftime("%Y-%m-%d", lt)))


def _text_spec(s, w, h, text):
    return {"text": text, "font": s["font"], "size": s["size"], "color": s["c"], "outline": s["outline"],
            "outline_color": s["oc"], "align": s["align"], "valign": s["valign"], "canvas": [w, h],
            "margin": 6.0, "width": 90.0}


def _ticker_strip(s, h, text):
    """(RGBA uint8 (line height, width), top y) of the text on one line."""
    from PIL import Image, ImageDraw
    import text_media
    spec = text_media.clean(_text_spec(s, 16, 16, text))
    font = text_media._font(spec)
    line = " ".join(text.split("\n"))
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), line, font=font, stroke_width=spec["outline"])
    tw, th = max(1, int(math.ceil(x1 - min(0, x0)))), max(1, int(math.ceil(y1 - min(0, y0))))
    img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((-min(0, x0), -min(0, y0)), line, font=font,
                             fill=text_media._rgba(spec["color"]), stroke_width=spec["outline"],
                             stroke_fill=text_media._rgba(spec["outline_color"]))
    margin = h * 0.06
    top = {"top": margin, "middle": (h - th) / 2.0, "bottom": h - margin - th}[s["valign"]]
    return np.asarray(img, dtype=np.uint8), int(round(top))


def _ticker(strip, top, w, h, x):
    """A transparent w x h RGBA frame with the strip's left edge at x (may be off the picture)."""
    out = np.zeros((h, w, 4), dtype=np.uint8)
    sh, sw = strip.shape[:2]
    xa, xb = max(0, x), min(w, x + sw)
    ya, yb = max(0, top), min(h, top + sh)
    if xa < xb and ya < yb:
        out[ya:yb, xa:xb] = strip[ya - top:yb - top, xa - x:xb - x]
    return out


def frame(u, t=0.0, now=None):
    """One picture of generator `u` at t seconds after it started (now: the clock for text):
    uint8 (h, w, 3) RGB, or (h, w, 4) RGBA for text. Raises ValueError for a bad URL."""
    p = parse(u)
    if p is None:
        raise ValueError(f"not a generator: {u!r}")
    kind, s, (w, h) = p
    if kind == "color":
        return np.ascontiguousarray(np.broadcast_to(_rgb(s["c"]).astype(np.uint8), (h, w, 3)))
    if kind == "gradient":
        return _gradient(s, w, h)
    if kind == "noise":
        return _noise(s, w, h, t)
    text = text_of(s, now)
    if s["scroll"] > 0:
        strip, top = _ticker_strip(s, h, text)
        span = w + strip.shape[1]
        return _ticker(strip, top, w, h, w - int(t * s["scroll"]) % span)
    import text_media
    return np.asarray(text_media.render(_text_spec(s, w, h, text)), dtype=np.uint8)


class Generator:
    """The live source for gen:// URLs (plugin Source protocol: open, read, close).
    read() paces itself: noise and scrolling text at `fps`, a clock's text when it
    changes, still pictures once a second."""

    def __init__(self, u):
        p = parse(u)
        if p is None:
            raise ValueError(f"not a generator: {u!r}")
        self.url = u
        self.kind, self.settings, self.size = p
        self.pixel_format = "rgba" if self.kind == "text" else "rgb"
        scroll = self.kind == "text" and self.settings["scroll"] > 0
        if (self.kind == "noise" and self.settings["speed"] > 0) or scroll:
            self.fps = 60.0 if scroll else 30.0
        else:
            self.fps = None
        self.clock = time.monotonic
        self._t0 = None
        self._next = 0.0
        self._still = None              # (text, frame) of a still picture or a clock's text
        self._sent = 0.0                # when the still picture was last sent
        self._strip = None              # (text, strip, top) of a ticker

    def open(self, clock=None):
        self.clock = clock or self.clock
        self._t0 = self.clock()
        self._next = self._t0

    def read(self):
        now = self.clock()
        if now < self._next:
            time.sleep(min(0.005, self._next - now))
            return None
        t = now - self._t0
        if self.fps:
            self._next += 1.0 / self.fps
            if self._next < now:                         # behind: skip, never a burst of frames
                self._next = now + 1.0 / self.fps
            if self.kind == "noise":
                return frame(self.url, t)
            text = text_of(self.settings)
            if self._strip is None or self._strip[0] != text:
                self._strip = (text,) + _ticker_strip(self.settings, self.size[1], text)
            _, strip, top = self._strip
            w, h = self.size
            span = w + strip.shape[1]
            return _ticker(strip, top, w, h, w - int(t * self.settings["scroll"]) % span)
        # A still picture, or text that changes only with the clock: drawn when it changes,
        # sent again every STILL_RESEND seconds.
        text = text_of(self.settings) if self.kind == "text" else None
        self._next = now + (0.1 if self.kind == "text" else STILL_RESEND)
        if self._still is None or self._still[0] != text:
            self._still = (text, frame(self.url, t))
            self._sent = now
            return self._still[1]
        if now - self._sent >= STILL_RESEND:
            self._sent = now
            return self._still[1]
        return None

    def close(self):
        self._still = self._strip = None

