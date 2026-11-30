# SPDX-License-Identifier: MPL-2.0
"""Video outputs: a display's picture sent elsewhere by a plugin (NDI, Spout,
a capture card...), as configured in Window › Video Outputs.

The render engine copies the display out after each frame it draws
(render_engine: output taps); an OutputRunner hands the newest copy to the
plugin's Output on its own thread, so a slow or failing output never holds up
the display. When the picture does not change (a still cue is drawn once), the
last frame is sent again every KEEPALIVE_S, so a receiver that connects later
still gets a picture. A failing output is reported, closed and opened again.

Machine setting `video_outputs` (config.json): a list of
  {"id", "kind" (plugin id:kind), "name", "display", "size": [w, h] or null,
   "fps": number or null, "enabled": bool, "settings": {...}}
"""
from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("visualdeck.outputs")

KEEPALIVE_S = 1.0
RETRY_S = (1.0, 5.0)          # first and longest pause before an output is opened again
MAX_OUTPUTS = 8


def clean(entries):
    """The checked list of video output settings (bad entries dropped)."""
    out, seen = [], set()
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict) or not isinstance(e.get("kind"), str) or ":" not in e["kind"]:
            continue
        oid = str(e.get("id") or "")
        if not oid or oid in seen:
            continue
        try:
            display = int(e.get("display", 0))
        except (TypeError, ValueError):
            continue
        size = e.get("size")
        if size is not None:
            try:
                w, h = (int(v) for v in size)
                size = [w, h] if 16 <= w <= 8192 and 16 <= h <= 8192 else None
            except (TypeError, ValueError):
                size = None
        fps = e.get("fps")
        try:
            fps = float(fps) if fps not in (None, "") else None
            fps = fps if fps is None or 1 <= fps <= 240 else None
        except (TypeError, ValueError):
            fps = None
        seen.add(oid)
        out.append({"id": oid, "kind": e["kind"], "name": str(e.get("name") or e["kind"])[:80],
                    "display": display, "size": size, "fps": fps, "enabled": bool(e.get("enabled", True)),
                    "settings": dict(e.get("settings") or {}) if isinstance(e.get("settings"), dict) else {}})
        if len(out) >= MAX_OUTPUTS:
            break
    return out


class OutputRunner:
    """One configured video output: takes frames from the render thread, sends them on its own thread."""

    def __init__(self, cfg, entry):
        self.cfg = cfg
        self.entry = entry                    # plugins.PluginManager.outputs[kind]
        self.plugin = entry["plugin"]
        self.state = "waiting"                # waiting|sending|error|stopped
        self.last_error = None
        self.frames_sent = 0
        self.fps = 0.0
        self.size = None
        self._frame = None                    # (array, time), newest from the render thread
        self._out = None                      # the plugin's Output while it is open
        self._new = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"VideoOut-{cfg['name'][:30]}")

    # -- render thread ------------------------------------------------------------------
    def deliver(self, frame, ts):
        self._frame = (frame, ts)
        self._new.set()

    def tap(self):
        """What the render engine needs for this output (BaseRenderEngine.output_taps)."""
        return {"display": self.cfg["display"], "size": tuple(self.cfg["size"]) if self.cfg["size"] else None,
                "fps": self.cfg["fps"], "deliver": self.deliver}

    # -- its own thread -----------------------------------------------------------------------
    def start(self):
        self._thread.start()
        return self

    def stop(self, wait=2.0):
        self._stop.set()
        self._new.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(wait)
        self.state = "stopped"

    def _run(self):
        out = None
        opened_size = None
        retry_at, pause = 0.0, RETRY_S[0]
        last_sent = 0.0
        count_t0, count = time.monotonic(), 0
        while not self._stop.is_set():
            fresh = self._new.wait(KEEPALIVE_S)
            self._new.clear()
            if self._stop.is_set():
                break
            item = self._frame
            if item is None:
                continue
            now = time.monotonic()
            if not fresh and now - last_sent < KEEPALIVE_S:
                continue
            frame, ts = item
            size = (frame.shape[1], frame.shape[0])
            if out is not None and size != opened_size:
                self._close(out)                       # the display's size changed: open again
                out = None
            if out is None:
                if now < retry_at:
                    continue
                ok, out = self._call("open", lambda: self._open(size))
                if not ok:
                    out = None
                    retry_at, pause = now + pause, min(pause * 2, RETRY_S[1])
                    continue
                opened_size, pause = size, RETRY_S[0]
                self._out = out
                self.size = size
                log.info(f"Video output {self.cfg['name']}: sending display {self.cfg['display']} "
                         f"at {size[0]}x{size[1]}")
            ok, _ = self._call("send", out.send, frame, ts)
            if not ok:
                self._close(out)
                out = None
                retry_at = now + pause
                continue
            last_sent = now
            self.state, self.last_error = "sending", None
            self.frames_sent += 1
            count += 1
            if now - count_t0 >= 1.0:
                self.fps, count, count_t0 = round(count / (now - count_t0), 1), 0, now
        if out is not None:
            self._close(out)
        self._out = None
        self.state = "stopped"

    def _open(self, size):
        out = self.entry["factory"](dict(self.cfg["settings"]))
        fps = self.cfg["fps"] or 60.0
        if hasattr(out, "open"):
            out.open(size[0], size[1], fps)
        return out

    def _call(self, where, fn, *args):
        try:
            return True, fn(*args)
        except Exception as e:  # noqa: BLE001 - an output plugin never stops VisualDeck
            msg = self.plugin.record_error(f"{where} {self.cfg['name']}", e)
            if self.state != "error" or msg != self.last_error:
                log.warning(f"Video output {self.cfg['name']}: {where} failed: {msg}")
            self.state, self.last_error = "error", msg
            return False, None

    def _close(self, out):
        if hasattr(out, "close"):
            self._call("close", out.close)

    def status(self):
        detail = None
        out = self._out
        if out is not None and hasattr(out, "status_text"):
            try:
                detail = out.status_text() or None       # e.g. a DeckLink card's reference lock
            except Exception:  # noqa: BLE001
                detail = None
        return {"name": self.cfg["name"], "display": self.cfg["display"], "state": self.state,
                "fps": self.fps if self.state == "sending" else 0.0, "frames": self.frames_sent,
                "size": self.size, "error": self.last_error, "detail": detail}


class VideoOutputs:
    """The configured outputs that are on and whose plugin is running."""

    def __init__(self):
        self.runners = {}

    def apply(self, configs, manager):
        """Start, keep or stop runners to match `configs` (clean() list). Returns the render engine's taps."""
        wanted = {c["id"]: c for c in configs if c["enabled"]}
        for oid in list(self.runners):
            r = self.runners[oid]
            if oid not in wanted or wanted[oid] != r.cfg:
                r.stop()
                del self.runners[oid]
        for oid, c in wanted.items():
            if oid in self.runners:
                continue
            entry = manager.outputs.get(c["kind"]) if manager is not None else None
            if entry is None:
                log.warning(f"Video output {c['name']}: its plugin ({c['kind'].split(':')[0]}) is not running")
                continue
            self.runners[oid] = OutputRunner(c, entry).start()
        return self.taps()

    def taps(self):
        return {oid: r.tap() for oid, r in self.runners.items()}

    def stop_all(self):
        for r in self.runners.values():
            r.stop()
        self.runners.clear()

    def status(self):
        return [r.status() for r in self.runners.values()]

    @staticmethod
    def health_line(statuses):
        if not statuses:
            return None
        return "   ".join(f"{s['name']}: " + (f"{s['fps']:.0f} fps" if s["state"] == "sending" else s["state"])
                           + (f" ({s['detail']})" if s.get("detail") else "") for s in statuses)


def new_id(existing):
    n = 1
    ids = {e.get("id") for e in existing}
    while f"o{n}" in ids:
        n += 1
    return f"o{n}"

