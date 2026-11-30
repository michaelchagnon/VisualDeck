# SPDX-License-Identifier: MPL-2.0
"""Effect inputs that follow the sound or the beat.

An input of a shader effect (isf.py) may follow a signal: its slider sets
where it rests, and the signal moves it from there by `depth` (-1..1) times
its whole range (MIN..MAX) at full signal, clamped to the range. The signals,
all 0..1:
- "level", "bass", "mid", "treble": the sound coming into the chosen audio
  input (sound_input.py), each with its own automatic gain;
- "beat": a pulse on every beat of the show's tempo (tempo.py), 1 on the beat
  and falling away before the next one (0 while the tempo is stopped);
- "bar": a ramp from 0 to 1 over each bar of 4 beats (held while stopped).

A slider input (float, or long without a list) moves smoothly (a long one by
whole steps); a list (long with VALUES) steps through its values from the
resting one; an on/off input (bool) is turned the other way while
|depth| x signal is at least one half. Colors and points do not follow.

Saved with the effect as "follow": {NAME: {"source": one of SOURCES, "depth":
-1..1}} (beside its "inputs"). No UI or GL here.
"""
from __future__ import annotations

import math

import isf

SOURCES = ("level", "bass", "mid", "treble", "beat", "bar")
SOURCE_LABELS = {"level": "Level", "bass": "Bass", "mid": "Mid", "treble": "Treble",
                 "beat": "Beat", "bar": "Bar"}
SOUND_SOURCES = ("level", "bass", "mid", "treble")
FOLLOW_TYPES = ("float", "long", "bool")
PULSE = 5.0                 # the beat pulse: exp(-PULSE x the phase in the beat)
DEFAULT_DEPTH = 0.5


def clean_one(raw):
    """{'source', 'depth'} or None."""
    if not isinstance(raw, dict) or raw.get("source") not in SOURCES:
        return None
    try:
        d = float(raw.get("depth", DEFAULT_DEPTH))
    except (TypeError, ValueError):
        d = DEFAULT_DEPTH
    if d != d:
        d = DEFAULT_DEPTH
    return {"source": raw["source"], "depth": round(min(1.0, max(-1.0, d)), 4)}


def clean_follow(raw):
    """{input NAME: {'source', 'depth'}} from a saved 'follow' ({} when there is none)."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for k, v in raw.items():
        c = clean_one(v)
        if c is not None and c["depth"] != 0.0:
            out[str(k)] = c
    return out


def follows(effects):
    """True if any effect of a stack has an input that follows a signal."""
    return any(fx.get("follow") for fx in effects or ())


def uses_sound(effects):
    """True if any input of a stack follows the sound (not only the beat)."""
    return any(spec.get("source") in SOUND_SOURCES
               for fx in effects or () for spec in (fx.get("follow") or {}).values())


def value(inp, base, spec, sig):
    """The value of input `inp` resting at `base` (cleaned) with `spec` ({'source', 'depth'}
    or None) at the signals `sig` ({source: 0..1})."""
    base = isf.clean_value(inp, base)
    if not spec:
        return base
    s = min(1.0, max(0.0, float(sig.get(spec.get("source"), 0.0) or 0.0)))
    d = float(spec.get("depth", 0.0))
    t = inp.get("TYPE")
    if t == "bool":
        return (not base) if abs(d) * s >= 0.5 else base
    if t == "long" and inp.get("VALUES"):
        vals = list(inp["VALUES"])
        i = vals.index(base) if base in vals else 0
        j = int(round(i + d * s * (len(vals) - 1)))
        return vals[min(len(vals) - 1, max(0, j))]
    if t in ("float", "long"):
        lo = isf._num(inp.get("MIN"), 0.0)
        hi = isf._num(inp.get("MAX"), 1.0 if t == "float" else 100)
        v = base + d * s * (max(lo, hi) - min(lo, hi))
        return isf.clean_value(inp, int(round(v)) if t == "long" else v)
    return base


def signals(sound=None, tempo=None, t=None):
    """{source: 0..1} now: the sound's levels (sound_input.SoundInput.levels(); 0 without
    one) and the beat and bar of `tempo` (tempo.Tempo; 0 without one)."""
    out = dict.fromkeys(SOURCES, 0.0)
    if sound is not None:
        try:
            out.update(sound.levels())
        except Exception:  # noqa: BLE001 - a failing input moves nothing
            pass
    if tempo is not None:
        if tempo.running:
            out["beat"] = math.exp(-PULSE * tempo.phase(1.0, t))
        out["bar"] = tempo.phase(4.0, t)
    return out
