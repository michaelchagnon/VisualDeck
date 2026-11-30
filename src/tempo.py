# SPDX-License-Identifier: MPL-2.0
"""Tempo: one beat clock for the show (clip launches on the beat, effects that
move with the beat).

Its source (a machine setting, Preferences › Tempo):
- "tap": the tempo of the last taps (Tap, the tempo's keyboard shortcut, OSC
  /visualdeck/tap): each tap is a beat; a gap of more than 2 s starts again.
  A typed tempo (OSC /visualdeck/bpm) keeps the beat where it is.
- "midi": MIDI clock from the MIDI input (24 clocks a beat; Start puts the
  beat at 0, Stop holds it, Continue goes on).
- "link": Ableton Link, through Carabiner (Deep Symmetry's free program that
  joins a Link session and answers on TCP port 17000 of this computer;
  VisualDeck runs nothing of Link itself). Its status messages give the
  session's tempo and the beat when they were sent.

All of it runs on several threads (MIDI, network, UI, render): the clock is one
tuple replaced at once, (bpm, t0, beat0, running), so a reader always sees a
whole one. beat(t) = beat0 + (t - t0) * bpm / 60 while running.

No UI here.
"""
from __future__ import annotations

import logging
import math
import re
import socket
import threading
import time

log = logging.getLogger("visualdeck.tempo")

SOURCES = ("tap", "midi", "link")
SOURCE_LABELS = {"tap": "Tap (or typed)", "midi": "MIDI clock", "link": "Ableton Link (Carabiner)"}
MIN_BPM, MAX_BPM = 20.0, 300.0
TAP_RESET = 2.0             # seconds without a tap: the next tap starts a new count
TAP_KEEP = 8                # the last taps averaged
CLOCKS_PER_BEAT = 24        # MIDI clock
CARABINER_PORT = 17000
QUANTA = {"now": 0, "beat": 1, "bar": 4}


def clamp_bpm(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if v != v:
        return None
    return min(MAX_BPM, max(MIN_BPM, v))


class Tempo:
    def __init__(self, bpm=120.0, clock=time.perf_counter):
        self.clock = clock
        self._state = (clamp_bpm(bpm) or 120.0, clock(), 0.0, True)
        self._lock = threading.Lock()          # writers only; readers take the tuple as it is
        self._taps = []
        self._midi_ticks = []
        self._midi_count = None                # clocks since Start, or None before a Start
        self.source = "tap"
        self.peers = None                      # Link: peers in the session (None: not connected)
        self.last_update = None                # when the source last said something (clock seconds)

    # --- reading -----------------------------------------------------------------------------
    @property
    def bpm(self):
        return self._state[0]

    @property
    def running(self):
        return self._state[3]

    def beat(self, t=None):
        bpm, t0, b0, running = self._state
        t = self.clock() if t is None else t
        return b0 + (t - t0) * bpm / 60.0 if running else b0

    def phase(self, quantum=1.0, t=None):
        """0..1 within the current beat (quantum 1) or bar (4)."""
        b = self.beat(t)
        return (b % quantum) / quantum if quantum > 0 else 0.0

    def time_of_beat(self, beat):
        """Clock time at which `beat` comes (in the past for an earlier one)."""
        bpm, t0, b0, _running = self._state
        return t0 + (beat - b0) * 60.0 / bpm

    def next_time(self, quantum, t=None):
        """When the next beat (quantum 1) or bar (4) starts after t; t itself for 0 (now)
        or while stopped."""
        t = self.clock() if t is None else t
        if not quantum or not self.running:
            return t
        b = self.beat(t)
        nxt = math.floor(b / quantum + 1e-9) * quantum + quantum
        return self.time_of_beat(nxt)

    # --- setting -----------------------------------------------------------------------------
    def _set(self, bpm, beat_now, running=True, t=None):
        t = self.clock() if t is None else t
        with self._lock:
            self._state = (clamp_bpm(bpm) or self._state[0], t, beat_now, running)
            self.last_update = t

    def set_bpm(self, bpm, t=None):
        """A typed tempo: the beat goes on from where it is."""
        v = clamp_bpm(bpm)
        if v is None:
            return False
        t = self.clock() if t is None else t
        self._set(v, self.beat(t), self.running, t)
        return True

    def tap(self, t=None):
        """A tap is a beat: the tempo of the last taps, the beat put on a whole number."""
        t = self.clock() if t is None else t
        if self._taps and t - self._taps[-1] > TAP_RESET:
            self._taps = []
        self._taps = (self._taps + [t])[-TAP_KEEP:]
        if len(self._taps) >= 2:
            span = self._taps[-1] - self._taps[0]
            bpm = 60.0 * (len(self._taps) - 1) / span if span > 0 else self.bpm
        else:
            bpm = self.bpm
        self._set(bpm, float(round(self.beat(t))), True, t)
        return self.bpm

    def midi(self, status, t=None):
        """A MIDI real-time message: 0xF8 clock, 0xFA Start, 0xFB Continue, 0xFC Stop."""
        t = self.clock() if t is None else t
        if status == 0xFA:                     # Start: the next clock is beat 0
            self._midi_count = 0
            self._midi_ticks = []
            self._set(self.bpm, 0.0, True, t)
        elif status == 0xFC:                   # Stop: hold the beat
            self._set(self.bpm, self.beat(t), False, t)
        elif status == 0xFB:                   # Continue
            self._set(self.bpm, self.beat(t), True, t)
        elif status == 0xF8:
            self._midi_ticks = (self._midi_ticks + [t])[-CLOCKS_PER_BEAT - 1:]
            if self._midi_count is not None:
                self._midi_count += 1
            if len(self._midi_ticks) >= 7:
                span = self._midi_ticks[-1] - self._midi_ticks[0]
                if span > 0:
                    bpm = 60.0 * (len(self._midi_ticks) - 1) / (span * CLOCKS_PER_BEAT)
                    beat = self._midi_count / CLOCKS_PER_BEAT if self._midi_count is not None else self.beat(t)
                    self._set(bpm, beat, self.running, t)

    def link_status(self, bpm, beat, t=None, peers=None):
        """A Carabiner status: the session's tempo and its beat when it was sent."""
        self.peers = peers
        self._set(bpm, float(beat), True, t)


# --- Ableton Link through Carabiner ---------------------------------------------------------------

_STATUS = re.compile(r"status\s*\{([^}]*)\}")
_FIELD = re.compile(r":(\w[\w-]*)\s+([^\s}]+)")


def parse_carabiner(line):
    """{'peers', 'bpm', 'beat', 'start', 'playing'?} from a Carabiner status line, or None."""
    m = _STATUS.search(line or "")
    if not m:
        return None
    out = {}
    for k, v in _FIELD.findall(m.group(1)):
        if v in ("true", "false"):
            out[k] = v == "true"
            continue
        try:
            out[k] = float(v)
        except ValueError:
            continue
    return out if "bpm" in out and "beat" in out else None


class CarabinerClient(threading.Thread):
    """Keeps a Tempo on an Ableton Link session through Carabiner on this computer:
    asks for its status twice a second and reads every status it sends."""

    def __init__(self, tempo, port=CARABINER_PORT, host="127.0.0.1"):
        super().__init__(daemon=True, name="CarabinerClient")
        self.tempo = tempo
        self.addr = (host, int(port))
        self._stop = threading.Event()
        self.connected = False
        self.error = None

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            try:
                with socket.create_connection(self.addr, timeout=1.0) as sock:
                    sock.settimeout(0.5)
                    self.connected, self.error = True, None
                    log.info(f"Ableton Link: connected to Carabiner on port {self.addr[1]}")
                    pending = b""
                    last_ask = 0.0
                    while not self._stop.is_set():
                        now = time.monotonic()
                        if now - last_ask >= 0.5:
                            sock.sendall(b"status\n")
                            last_ask = now
                        try:
                            data = sock.recv(4096)
                        except socket.timeout:
                            continue
                        if not data:
                            raise ConnectionError("Carabiner closed the connection")
                        pending += data
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            st = parse_carabiner(line.decode("utf-8", "replace"))
                            if st is not None:
                                self.tempo.link_status(st["bpm"], st["beat"],
                                                       peers=int(st.get("peers", 0)))
            except OSError as e:
                if self.connected or self.error is None:
                    log.warning(f"Ableton Link: no Carabiner on port {self.addr[1]} ({e}); trying again")
                self.connected, self.error = False, str(e)
                self.tempo.peers = None
                self._stop.wait(2.0)
