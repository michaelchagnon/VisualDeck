# SPDX-License-Identifier: MPL-2.0
"""Example VisualDeck plugin (plugin API 1.0); see docs/PLUGINS.md.

Copy this folder to ~/.visualdeck/plugins/ and restart VisualDeck. Then:
- Insert › Add Live Source… › bars://8 is a live source of 8 moving color bars;
- Cue Settings › Actions › "Write to the log" writes a line when the cue starts;
- Window › Plugin Tools › "Moving Bars: say hello" writes to the log;
- Window › Video Outputs › Add… › "PNG snapshots" saves the output as a picture.
"""
import os
import time

import numpy as np

COLORS = np.array([[255, 255, 255], [255, 255, 0], [0, 255, 255], [0, 255, 0],
                   [255, 0, 255], [255, 0, 0], [0, 0, 255], [16, 16, 16]], dtype=np.uint8)


class MovingBars:
    """A Source: read() returns RGB frames at about `fps` frames per second."""
    pixel_format = "rgb"

    def __init__(self, url, width=640, height=360, fps=30):
        rest = url.split("://", 1)[1].strip("/")
        self.count = max(1, min(64, int(rest))) if rest.isdigit() else 8
        self.width, self.height, self.fps = width, height, fps
        self._next = 0.0
        self._t0 = None

    def open(self):
        self._t0 = time.monotonic()
        self._next = self._t0

    def read(self):
        now = time.monotonic()
        if now < self._next:
            time.sleep(min(0.01, self._next - now))
            return None                              # no new frame yet
        self._next += 1.0 / self.fps
        shift = int((now - self._t0) * 120) % self.width
        cols = (np.arange(self.width) + shift) * self.count // self.width % self.count
        row = COLORS[cols % len(COLORS)]
        return np.ascontiguousarray(np.broadcast_to(row, (self.height, self.width, 3)))

    def close(self):
        pass


class Snapshots:
    """An Output: saves the picture as a PNG in a folder, at most once per `every` seconds."""

    def __init__(self, settings):
        self.folder = os.path.expanduser(settings.get("folder") or "~")
        self.every = max(0.1, float(settings.get("every") or 1.0))
        self._last = 0.0

    def open(self, width, height, fps):
        os.makedirs(self.folder, exist_ok=True)

    def send(self, frame, timestamp):
        if timestamp - self._last >= self.every:
            self._last = timestamp
            from PIL import Image
            Image.fromarray(frame[..., :3]).save(os.path.join(self.folder, "visualdeck-output.png"))

    def close(self):
        pass


def register(api):
    api.declare_settings([
        {"key": "greeting", "label": "Greeting", "type": "text", "default": "Hello from Moving Bars"},
    ])
    api.add_source("bars", MovingBars, label="Moving bars",
                   discover=lambda: [("bars://8", "8 moving bars"), ("bars://4", "4 moving bars")],
                   help="bars://<number of bars>")
    api.add_cue_action("log", lambda params, context: api.log.info(
        f"Cue {context['number'] or context['position']} {context['name']!r} started: {params.get('text', '')}"),
        label="Write to the log", fields=[{"key": "text", "label": "Text", "type": "text", "default": ""}])
    api.add_output("snapshots", Snapshots, label="PNG snapshots", fields=[
        {"key": "folder", "label": "Folder", "type": "text", "default": "~/VisualDeck snapshots"},
        {"key": "every", "label": "Seconds between pictures", "type": "float", "default": 1.0}],
        help="Saves the picture as visualdeck-output.png in the folder (replaced each time).")
    api.add_menu_item("Moving Bars: say hello", lambda: api.log.info(api.settings()["greeting"]))
    api.on("cue", lambda col, position, number, name: api.log.debug(f"live cue: {number or position} {name}"))
