# SPDX-License-Identifier: MPL-2.0
"""Effect presets: named stacks of shader effects kept on this computer, for
any show (the position editor's Effects and Window › Output Effects: Presets,
Apply, Save as…, Delete).

A preset is a stack as a layer saves it (isf.stack: at most isf.MAX_STACK
effects, each {"name", "inputs", "follow"?}). Presets are a machine setting,
like output presets: ~/.visualdeck/effect_presets.json, {"version": 1,
"presets": {name: [effect, ...]}}. Applying one copies it into the layer or
display (saved with the show as before); an effect file missing on this
computer is kept, and shown as missing. A file that cannot be read is moved
aside (effect_presets.json.bad), never overwritten.

No UI here.
"""
from __future__ import annotations

import copy
import json
import logging
import os

import isf
from project_io import atomic_write_json

log = logging.getLogger("visualdeck.effect_presets")

FILE_NAME = "effect_presets.json"
MAX_NAME = 40
MAX_PRESETS = 100


def default_path():
    return os.path.join(os.path.expanduser("~"), ".visualdeck", FILE_NAME)


def clean_name(name):
    """A preset name: stripped, at most MAX_NAME characters, or None if empty."""
    name = " ".join(str(name or "").split())[:MAX_NAME]
    return name or None


def clean(raw):
    """A preset's stack (isf.stack), or None if it holds no effect."""
    if not isinstance(raw, (list, dict)):
        return None
    st = isf.stack(raw)
    return st or None


def load(path=None):
    """(presets, note, writable): {name: stack} from `path`. A missing file is
    empty. An unreadable one is moved aside to <path>.bad and reads as empty; if
    it cannot be moved, `writable` is False and the caller must not save."""
    path = path or default_path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        presets = data.get("presets") if isinstance(data, dict) else None
        if not isinstance(presets, dict):
            raise ValueError("no 'presets' object")
    except FileNotFoundError:
        return {}, None, True
    except (OSError, ValueError) as e:
        bad = path + ".bad"
        try:
            os.replace(path, bad)
        except OSError as e2:
            log.error(f"Effect presets: {path} could not be read ({e}) or moved aside ({e2})")
            return {}, f"{path} could not be read ({e}); presets cannot be saved until it is fixed or removed", False
        log.warning(f"Effect presets: {path} could not be read ({e}); moved to {bad}")
        return {}, f"{path} could not be read ({e}); it was moved to {bad}", True
    out = {}
    for name, raw in presets.items():
        n, st = clean_name(name), clean(raw)
        if n and st and len(out) < MAX_PRESETS:
            out[n] = st
        else:
            log.warning(f"Effect presets: skipped an unreadable preset {name!r}")
    return out, None, True


def save(presets, path=None):
    path = path or default_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    atomic_write_json(path, {"version": 1, "presets": presets}, keep_backup=False, indent=2, sort_keys=True)


def put(name, effects, path=None):
    """Save `effects` as preset `name` (replacing one of that name). Returns (name, error):
    error is a sentence for the operator, or None."""
    n, st = clean_name(name), clean(effects)
    if not n:
        return None, "Give the preset a name."
    if not st:
        return None, "Add an effect first."
    presets, note, writable = load(path)
    if not writable:
        return None, note
    if n not in presets and len(presets) >= MAX_PRESETS:
        return None, f"There are already {MAX_PRESETS} effect presets: delete one first."
    presets[n] = st
    try:
        save(presets, path)
    except OSError as e:
        return None, f"The presets could not be saved ({e})."
    return n, None


def remove(name, path=None):
    """Delete preset `name`; True if it was there and the file was saved."""
    presets, _note, writable = load(path)
    if not writable or name not in presets:
        return False
    del presets[name]
    try:
        save(presets, path)
    except OSError as e:
        log.error(f"Effect presets: could not save after deleting {name!r} ({e})")
        return False
    return True


def stack_of(presets, name):
    """A copy of preset `name`'s stack, or None."""
    st = presets.get(name)
    return copy.deepcopy(st) if st else None


def describe(stack):
    """'Kaleidoscope, Wave' (with '(missing)' for an effect not on this computer)."""
    have = isf.available()
    return ", ".join(isf.title(fx) + ("" if fx["name"] in have or os.path.isfile(fx["name"]) else " (missing)")
                     for fx in stack or [])
