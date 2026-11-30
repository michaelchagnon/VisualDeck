# SPDX-License-Identifier: MPL-2.0
"""A pad controller as the cue grid (Window › MIDI Grid…): its pads launch
cells and its lights show them.

The controller's pads are a grid of notes: note = base + pad row x row step +
pad column, on one channel. Pad rows are the show's layers (the top row is
layer 1, also when the controller numbers its notes from the bottom row, as
the APC mini does), pad columns its cues from "first cue" on.
- In: a press of a pad (Note On) launches that cell in clip launch mode, or
  goes to that cue otherwise. Notes learned for GO, BACK, Blackout or Update
  Output keep their meaning.
- Out: each pad's light gets a Note On whose velocity says what the cell is:
  empty, has media, playing (the live cue's cells, or a launched clip),
  waiting for its launch time, or a layer about to stop. Most pad controllers
  choose the color (and blinking) by velocity; the values are settings.
  Only changes are sent; everything again when the output port opens.

The APC mini preset (8 x 8, notes 0-63 from the bottom left, velocities 0 off,
1 green, 2 green blinking, 3 red, 4 red blinking, 5 yellow, 6 yellow blinking)
is from a community description of the controller, not checked on one.

No UI here (Window › MIDI Grid… is ControlInterface._open_midi_grid).
"""
from __future__ import annotations

import logging

import midi_remote

log = logging.getLogger("visualdeck.midi")

STATES = ("empty", "has", "playing", "queued", "stopping")
STATE_LABELS = {"empty": "Empty pad", "has": "Has media", "playing": "Playing", "queued": "Waiting to start",
                "stopping": "Waiting to stop"}
PRESETS = {
    "APC mini": {"base": 0, "row_step": 8, "rows": 8, "cols": 8, "bottom_up": True, "channel": 1,
                 "velocity": {"empty": 0, "has": 5, "playing": 1, "queued": 2, "stopping": 4}},
    "Generic 8 x 8 (notes 36 up)": {"base": 36, "row_step": 8, "rows": 8, "cols": 8, "bottom_up": True,
                                    "channel": 1,
                                    "velocity": {"empty": 0, "has": 32, "playing": 127, "queued": 64,
                                                 "stopping": 16}},
}
DEFAULT = dict(PRESETS["APC mini"], enabled=False, out_port="", first_col=0)


def _int(v, lo, hi, d):
    if isinstance(v, bool):
        return d
    try:
        v = int(v)
    except (TypeError, ValueError):
        return d
    return v if lo <= v <= hi else d


def clean(raw):
    """Checked settings (bad values: the defaults)."""
    raw = raw if isinstance(raw, dict) else {}
    out = {"enabled": raw.get("enabled") is True,
           "out_port": str(raw.get("out_port") or "")[:200],
           "base": _int(raw.get("base"), 0, 127, DEFAULT["base"]),
           "row_step": _int(raw.get("row_step"), 1, 64, DEFAULT["row_step"]),
           "rows": _int(raw.get("rows"), 1, 16, DEFAULT["rows"]),
           "cols": _int(raw.get("cols"), 1, 16, DEFAULT["cols"]),
           "bottom_up": raw.get("bottom_up", DEFAULT["bottom_up"]) is not False,
           "channel": _int(raw.get("channel"), 1, 16, DEFAULT["channel"]),
           "first_col": _int(raw.get("first_col"), 0, 999, 0)}
    vel = raw.get("velocity") if isinstance(raw.get("velocity"), dict) else {}
    out["velocity"] = {k: _int(vel.get(k), 0, 127, DEFAULT["velocity"][k]) for k in STATES}
    return out


def note_for(cfg, row, col):
    """The note of the pad for layer `row`, cue `col`, or None when it is not on the controller."""
    pr, pc = row, col - cfg["first_col"]
    if not (0 <= pr < cfg["rows"] and 0 <= pc < cfg["cols"]):
        return None
    if cfg["bottom_up"]:
        pr = cfg["rows"] - 1 - pr
    n = cfg["base"] + pr * cfg["row_step"] + pc
    return n if 0 <= n <= 127 else None


def cell_for(cfg, channel, note):
    """(layer row, cue col) of a pad's note on `channel`, or None."""
    if channel != cfg["channel"]:
        return None
    k = note - cfg["base"]
    if k < 0:
        return None
    pr, pc = divmod(k, cfg["row_step"])
    if not (0 <= pr < cfg["rows"] and 0 <= pc < cfg["cols"]):
        return None
    if cfg["bottom_up"]:
        pr = cfg["rows"] - 1 - pr
    return pr, pc + cfg["first_col"]


def lights(cfg, states):
    """{note: velocity} for every pad, from {(row, col): state} (a cell not in it: empty)."""
    out = {}
    for pr in range(cfg["rows"]):
        for pc in range(cfg["cols"]):
            row, col = pr, pc + cfg["first_col"]
            n = note_for(cfg, row, col)
            if n is not None:
                out[n] = cfg["velocity"][states.get((row, col), "empty")]
    return out


def _default_out():
    import rtmidi
    return rtmidi.MidiOut()


def list_out_ports(backend=None):
    """(MIDI output port names, error or None)."""
    return midi_remote.list_ports(backend or _default_out)


class Lights:
    """The controller's lights: opens a MIDI output port and sends what changed."""

    def __init__(self, cfg, backend=None):
        self.cfg = clean(cfg)
        self._backend = backend or _default_out
        self._out = None
        self._sent = {}
        self.opened_port = None
        self.error = None
        self.sent = 0

    @property
    def open(self):
        return self._out is not None

    def start(self):
        try:
            m = self._backend()
        except Exception as e:  # noqa: BLE001
            self.error = f"no MIDI system: {e}"
            log.error(f"MIDI grid lights: {self.error}")
            return False
        try:
            ports = list(m.get_ports())
            idx = midi_remote.find_port(ports, self.cfg["out_port"])
            if idx is None:
                self.error = (f"MIDI output '{self.cfg['out_port']}' not found" if ports
                              else "no MIDI output ports")
                log.error(f"MIDI grid lights: {self.error}")
                midi_remote._close(m)
                return False
            m.open_port(idx)
        except Exception as e:  # noqa: BLE001
            self.error = f"cannot open MIDI output: {e}"
            log.error(f"MIDI grid lights: {self.error}")
            midi_remote._close(m)
            return False
        self._out, self.opened_port, self.error = m, ports[idx], None
        self._sent = {}
        log.info(f"MIDI grid lights on '{ports[idx]}'")
        return True

    def stop(self, dark=True):
        """Close the port (turning the lights it lit off first)."""
        m, self._out = self._out, None
        if m is not None:
            if dark:
                for n, v in self._sent.items():
                    if v:
                        self._note(m, n, 0)
            midi_remote._close(m)
        self._sent = {}
        self.opened_port = None

    def _note(self, m, note, velocity):
        try:
            m.send_message([0x90 | (self.cfg["channel"] - 1), note & 0x7F, velocity & 0x7F])
            self.sent += 1
            return True
        except Exception as e:  # noqa: BLE001 - an unplugged controller
            self.error = f"cannot send: {e}"
            return False

    def show(self, states):
        """Light the pads for {(row, col): state}; only the ones that changed are sent."""
        m = self._out
        if m is None:
            return 0
        n = 0
        for note, v in lights(self.cfg, states).items():
            if self._sent.get(note) != v:
                if not self._note(m, note, v):
                    log.warning(f"MIDI grid lights: {self.error}; closing the port")
                    self.stop(dark=False)
                    return n
                self._sent[note] = v
                n += 1
        return n
