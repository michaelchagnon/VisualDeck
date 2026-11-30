# SPDX-License-Identifier: MPL-2.0
"""Sound for effects that follow it (modulation.py): an audio input (a line in,
a microphone, or a loopback device that carries what the computer plays),
read on SDL's audio thread and measured as four levels, 0..1:
- level: the whole sound (RMS);
- bass (20-250 Hz), mid (250-4,000 Hz), treble (4,000-16,000 Hz): the sound in
  each band, from a Hann-windowed FFT of the last 1,024 samples, taken every
  512 samples (about 94 times a second at 48 kHz).

Each level rises at once and falls away over RELEASE seconds, and has its
own automatic gain: it is divided by the loudest it has been lately (that
peak falls away over AGC_RELEASE seconds), so a quiet room and a loud one
both move effects across their range. Below FLOOR (about -40 dBFS) a sound
counts as silence and is not raised.

The levels are one tuple replaced at once (SDL's thread writes it, the render
thread reads it), so a reader always gets a whole one; when nothing has come
for STALE seconds (the input stopped or was unplugged) they read as 0.

backend="offline" opens nothing (tests call feed() themselves). No UI here.
"""
from __future__ import annotations

import logging
import math
import threading
import time

import numpy as np

import sdl_audio_safe

log = logging.getLogger("visualdeck.sound_input")

OFF = "Off"
DEFAULT_DEVICE = "System default"
RATE = 48000
CHUNK = 512
WINDOW = 1024
BANDS = {"bass": (20.0, 250.0), "mid": (250.0, 4000.0), "treble": (4000.0, 16000.0)}
NAMES = ("level", "bass", "mid", "treble")
RELEASE = 0.25              # seconds for a level to fall to 1/e
AGC_RELEASE = 8.0           # seconds for the automatic gain's peak to fall to 1/e
FLOOR = 0.01                # amplitude (1.0 = full scale): below it, silence
STALE = 0.5                 # seconds without sound: the levels read 0


class SoundInput:
    def __init__(self, device=None, backend="sdl", rate=RATE, clock=time.monotonic):
        self.device_name = device if device and device not in (DEFAULT_DEVICE, OFF) else None
        self.backend = backend
        self.rate = int(rate)
        self.clock = clock
        self.opened = None
        self.error = None
        self.callbacks = 0
        self._dev = None
        self._lock = threading.Lock()
        self._buf = np.zeros(WINDOW, dtype=np.float32)
        self._win = np.hanning(WINDOW).astype(np.float32)
        self._norm = 2.0 / float(self._win.sum())
        freqs = np.fft.rfftfreq(WINDOW, 1.0 / self.rate)
        self._bins = {k: (freqs >= lo) & (freqs < hi) for k, (lo, hi) in BANDS.items()}
        self._env = dict.fromkeys(NAMES, 0.0)
        self._peak = dict.fromkeys(NAMES, FLOOR)
        self._levels = (0.0, 0.0, 0.0, 0.0, None)      # level, bass, mid, treble, when (clock)

    @property
    def listening(self):
        return self.opened is not None

    # --- device ---------------------------------------------------------------------------
    def start(self):
        if self.backend == "offline":
            self.opened = "offline"
            return True
        try:
            import pygame
            import pygame._sdl2.audio as sdl_audio
            if not pygame.get_init():
                sdl_audio_safe.init_pygame()       # without pygame.mixer
            names = list(sdl_audio.get_audio_device_names(True))
            name = self.device_name if self.device_name in names else (names[0] if names else None)
            if name is None:
                raise RuntimeError("no audio inputs")
            if self.device_name and self.device_name not in names:
                log.warning(f"Sound input '{self.device_name}' not found; using '{name}'")
            self._dev = sdl_audio.AudioDevice(devicename=name, iscapture=True, frequency=self.rate,
                                              audioformat=sdl_audio.AUDIO_F32, numchannels=2,
                                              chunksize=CHUNK, allowed_changes=0, callback=self._callback)
            self._dev.pause(0)
            self.opened = name
            log.info(f"Sound input for effects: '{name}' at {self.rate} Hz")
            return True
        except Exception as e:  # noqa: BLE001
            self.error = f"cannot open audio input: {e}"[:200]
            log.error(f"Sound input: {self.error}")
            self._dev = None
            return False

    def stop(self):
        dev, self._dev = self._dev, None
        self.opened = None
        if dev is not None:
            try:
                sdl_audio_safe.pause_and_close(dev)    # pygame's own can deadlock with the callback
            except Exception:  # noqa: BLE001
                pass

    def _callback(self, _dev, mem):
        try:
            self.callbacks += 1
            x = np.frombuffer(bytes(mem), dtype=np.float32).reshape(-1, 2)
            self.feed(x.mean(axis=1))
        except Exception:  # noqa: BLE001 - never raise into SDL's audio thread
            log.exception("Sound input callback failed")

    # --- measuring ------------------------------------------------------------------------
    def feed(self, mono, now=None):
        """Samples (mono float, full scale 1.0) as they come, in any number."""
        mono = np.asarray(mono, dtype=np.float32).ravel()
        if mono.size == 0:
            return
        now = self.clock() if now is None else now
        with self._lock:
            for start in range(0, mono.size, CHUNK):
                self._measure(mono[start:start + CHUNK], now)

    def _measure(self, chunk, now):
        n = chunk.size
        self._buf = np.concatenate((self._buf[n:], chunk)) if n < WINDOW else chunk[-WINDOW:].copy()
        spec = np.abs(np.fft.rfft(self._buf * self._win)) * self._norm
        raw = {"level": float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)) * math.sqrt(2.0))}
        for k, sel in self._bins.items():
            raw[k] = float(np.sqrt(np.sum(spec[sel].astype(np.float64) ** 2)))
        dt = n / float(self.rate)
        fall = math.exp(-dt / RELEASE)
        agc = math.exp(-dt / AGC_RELEASE)
        out = []
        for k in NAMES:
            e = max(raw[k], self._env[k] * fall)
            self._env[k] = e
            p = max(e, self._peak[k] * agc, FLOOR)
            self._peak[k] = p
            out.append(min(1.0, e / p) if e >= FLOOR else 0.0)
        self._levels = (out[0], out[1], out[2], out[3], now)

    def levels(self, now=None):
        """{'level', 'bass', 'mid', 'treble'}: 0..1 each (0 when nothing has come lately)."""
        lv = self._levels
        now = self.clock() if now is None else now
        if lv[4] is None or now - lv[4] > STALE:
            return dict.fromkeys(NAMES, 0.0)
        return dict(zip(NAMES, lv[:4]))

    def status(self):
        st = {"listening": self.listening, "device": self.opened}
        st.update({k: round(v, 3) for k, v in self.levels().items()})
        if self.error:
            st["error"] = self.error
        return st
