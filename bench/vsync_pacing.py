# SPDX-License-Identifier: MPL-2.0
"""Frame intervals of the real OpenGL engine under two pacing schemes, with VSync on and off.

Why: the 1.1 soak on the owner's PC (2026-11-28) had 2.8 % late frames with VSync on, against
0.38 % for 1.0's soak with VSync off. The render loop sleeps to its own 60 Hz grid and then
pygame.display.flip() waits for the display's next vertical blank, so with VSync on the time a
frame is finished depends on where that grid falls between two blanks. This measures it.

Schemes:
  grid   the 1.0/1.1 loop: PreciseFramePacer at 60 fps, then render (render ends with flip).
  locked no own grid: render, and let the swap wait for the blank; the swap interval is set to
         k blanks (k = round(refresh / 60)), with a floor sleep if a swap comes back too early.

    python bench/vsync_pacing.py VIDEO [--seconds 20] [--displays 0,1] [--out FILE]

Result on the owner's PC (2026-11-29, AMD Radeon iGPU, a 144 Hz panel as Display 0 and a dummy
plug at 60 Hz as Display 1, the 4K Croatia clip decoded at half size, 20 s a run):
  VSync off, grid:  intervals p1/p50/p99 15.3/16.8/18.0 ms on both displays (render 1.1-1.3 ms).
  VSync on, grid:   intervals in steps of 6.9 ms (13.9 and 20.8, a few 27.8) on BOTH displays: the
                    swap waits for Windows' compositor, which runs at the 144 Hz panel's rate, not
                    for the 60 Hz display the window is on. Render (with the swap) 5.5 ms.
  VSync on, locked: SDL_GL_SetSwapInterval(2) was not kept to (96 frames a second, 1 and 2
                    refreshes alternating), so pacing by the swap is not usable there.
VisualDeck therefore keeps VSync off by default (DEFAULTS_VERSION 3).

Each run plays VIDEO on one display at Fit (as a cue would), waits 2 s for the decoder, then
records the time each render (with its flip) ends, as Output Health does. Prints and writes a
summary per run: renders/s, late share by the Health rule (an interval over 1.5 periods of the
60 fps target) and by the run's own period, interval percentiles and a histogram in blanks.
"""
import argparse
import ctypes
import ctypes.util
import glob
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import pygame  # noqa: E402
import render_engine as rem  # noqa: E402  (before OpenGL.GL: it sets PyOpenGL's flags)
from media_manager import MediaManager  # noqa: E402


class _Mode(ctypes.Structure):
    _fields_ = [("format", ctypes.c_uint32), ("w", ctypes.c_int), ("h", ctypes.c_int),
                ("refresh_rate", ctypes.c_int), ("driverdata", ctypes.c_void_p)]


def _sdl():
    base = os.path.dirname(pygame.__file__)
    for p in [os.path.join(base, "SDL2.dll")] + glob.glob(os.path.join(base + ".libs", "libSDL2-2*.so*")):
        if os.path.exists(p):
            return ctypes.CDLL(p)
    return ctypes.CDLL(ctypes.util.find_library("SDL2"))


SDL = _sdl()
SDL.SDL_GL_GetCurrentWindow.restype = ctypes.c_void_p
SDL.SDL_GetWindowDisplayIndex.argtypes = [ctypes.c_void_p]
SDL.SDL_GetCurrentDisplayMode.argtypes = [ctypes.c_int, ctypes.POINTER(_Mode)]
SDL.SDL_GL_SetSwapInterval.argtypes = [ctypes.c_int]


def refresh_hz():
    m = _Mode()
    win = SDL.SDL_GL_GetCurrentWindow()
    if win and SDL.SDL_GetCurrentDisplayMode(SDL.SDL_GetWindowDisplayIndex(win), ctypes.byref(m)) == 0:
        return m.refresh_rate
    return 0


def measured_period(n=90):
    """Median time between flips of an empty frame (the blank period when the swap waits)."""
    from OpenGL.GL import glClear, glClearColor, GL_COLOR_BUFFER_BIT
    ts = []
    for _ in range(n):
        glClearColor(0, 0, 0, 1)
        glClear(GL_COLOR_BUFFER_BIT)
        pygame.display.flip()
        pygame.event.pump()
        ts.append(time.perf_counter())
    d = [b - a for a, b in zip(ts, ts[1:])][10:]
    return statistics.median(d)


def run(video, mon_idx, vsync, scheme, seconds, target=60.0):
    eng = rem.OpenGLRenderEngine(MediaManager(), use_pbo=True, use_vsync=vsync)
    eng._init_pygame_and_gl()
    mon = eng.monitors[mon_idx]
    scale = 0.5                                                   # a 4K clip at Fit on 1080p, decoded at that size
    L = {0: {"path": video, "screens": [mon_idx], "order": 0, "loop": True,
             "position": {"x": 0.5, "y": 0.5, "scale_x": scale, "scale_y": scale, "rotation": 0}}}
    eng.update_layers(L)
    ts = {"active": False}
    for _ in range(3):
        eng.render(L, target_monitor=mon_idx, transition_state=ts)
    hz = refresh_hz()
    period = measured_period() if vsync else 0.0
    k = 1
    if scheme == "locked":
        blank = (1.0 / hz) if hz else period
        k = max(1, round((1.0 / target) / blank)) if blank else 1
        SDL.SDL_GL_SetSwapInterval(k)
        run_period = k * blank
    else:
        run_period = 1.0 / target
    pacer = rem.PreciseFramePacer(target_fps=target)
    t_end = time.perf_counter() + 2.0                            # decoder warm-up
    ends, costs = [], []
    measuring_from = t_end
    stop = t_end + seconds
    last = time.perf_counter()
    while True:
        pygame.event.pump()
        t0 = time.perf_counter()
        eng.render(L, target_monitor=mon_idx, transition_state=ts)
        t1 = time.perf_counter()
        if t1 >= measuring_from:
            ends.append(t1)
            costs.append(t1 - t0)
        if t1 >= stop:
            break
        if scheme == "grid":
            pacer.wait_for_next_frame()
        else:
            floor = last + 0.9 * run_period                     # the swap came back early: no blank wait
            while time.perf_counter() < floor:
                time.sleep(0.0005)
        last = t1
    eng.update_layers({})
    try:
        eng.clear()
    except Exception:
        pass
    eng.close_window()
    iv = [b - a for a, b in zip(ends, ends[1:])]
    s = sorted(iv)
    pct = lambda p: round(s[min(len(s) - 1, int(p / 100.0 * len(s)))] * 1000, 2)  # noqa: E731
    blank = (1.0 / hz) if hz else (period or 0)
    hist = {}
    if blank:
        for v in iv:
            b = round(v / blank)
            hist[b] = hist.get(b, 0) + 1
    res = {"display": mon_idx, "size": [mon.width, mon.height], "vsync": vsync, "scheme": scheme,
           "refresh_hz": hz, "measured_blank_ms": round(period * 1000, 3) if period else None,
           "swap_interval": k if scheme == "locked" else (1 if vsync else 0),
           "renders_per_s": round(len(iv) / (ends[-1] - ends[0]), 2) if len(ends) > 1 else 0,
           "late_health_rule": round(100.0 * sum(v > 1.5 / target for v in iv) / max(1, len(iv)), 3),
           "late_own_period": round(100.0 * sum(v > 1.5 * run_period for v in iv) / max(1, len(iv)), 3),
           "interval_ms": {"p1": pct(1), "p50": pct(50), "p99": pct(99), "max": round(s[-1] * 1000, 2)},
           "render_ms": {"p50": round(statistics.median(costs) * 1000, 2),
                         "p99": round(sorted(costs)[int(0.99 * len(costs))] * 1000, 2)},
           "blanks_histogram": {str(k2): v for k2, v in sorted(hist.items())}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--displays", default="0")
    ap.add_argument("--out")
    a = ap.parse_args()
    results = []
    for d in [int(x) for x in a.displays.split(",") if x.strip()]:
        for vsync, scheme in ((True, "grid"), (True, "locked"), (False, "grid")):
            try:
                r = run(a.video, d, vsync, scheme, a.seconds)
            except Exception as e:                               # a display may be missing
                import traceback
                r = {"display": d, "vsync": vsync, "scheme": scheme, "error": repr(e),
                     "where": traceback.format_exc().splitlines()[-6:]}
            print(json.dumps(r), flush=True)
            results.append(r)
            if a.out:
                with open(a.out, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
