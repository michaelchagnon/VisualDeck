# SPDX-License-Identifier: MPL-2.0
"""Window › MIDI Grid…: a pad controller as the cue grid (midi_grid.py): the
output port for its lights, how its pads are numbered, which cues it shows
and the velocity of each light. Saved (and applied) with Save, as a setting
of this computer."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import midi_grid
import ui_theme as T

FIELDS = (("channel", "MIDI channel", 1, 16), ("base", "First pad's note", 0, 127),
          ("row_step", "Notes from row to row", 1, 64), ("rows", "Pad rows (layers)", 1, 16),
          ("cols", "Pad columns (cues)", 1, 16), ("first_col", "First cue shown", 1, 1000))


def open_midi_grid(ci):
    cfg = midi_grid.clean(ci.midi_grid)
    win = tk.Toplevel(ci.root)
    win.title("MIDI Grid")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=14)
    body.pack(fill="both", expand=True)
    ttk.Label(body, foreground=T.MUTED, wraplength=430, justify="left", text=(
        "A pad controller as the cue grid: its pads launch cells (Show › Clip Launch Mode) or go to "
        "their cue, and its lights show what each cell is doing. The pads come in on the MIDI input "
        "(Preferences › Remote control › MIDI: choose the controller there); the lights go out "
        "on the output port below.")).grid(row=0, column=0, columnspan=3, sticky="w")
    enabled = tk.BooleanVar(value=cfg["enabled"])
    ttk.Checkbutton(body, text="Use a pad controller", variable=enabled).grid(row=1, column=0, columnspan=3,
                                                                             sticky="w", pady=(8, 4))
    ttk.Label(body, text="Lights on output port").grid(row=2, column=0, sticky="w")
    port = tk.StringVar(value=cfg["out_port"])
    port_box = ttk.Combobox(body, textvariable=port, width=30, state="readonly")
    port_box.grid(row=2, column=1, sticky="w")
    port_note = ttk.Label(body, foreground=T.MUTED, wraplength=430)

    def refresh():
        ports, err = midi_grid.list_out_ports()
        port_box["values"] = ports
        if ports and port.get() not in ports:
            port.set(ports[0])
        port_note.config(text=err or ("" if ports else "No MIDI output ports: connect the controller, "
                                                        "then Refresh."))
    ttk.Button(body, text="Refresh", command=refresh).grid(row=2, column=2, sticky="w", padx=(6, 0))
    port_note.grid(row=3, column=0, columnspan=3, sticky="w")
    ttk.Label(body, text="Controller").grid(row=4, column=0, sticky="w", pady=(8, 2))
    preset = tk.StringVar(value="")
    preset_box = ttk.Combobox(body, textvariable=preset, width=30, state="readonly",
                              values=list(midi_grid.PRESETS))
    preset_box.grid(row=4, column=1, sticky="w", pady=(8, 2))
    vars_ = {}
    for i, (key, label, lo, hi) in enumerate(FIELDS):
        ttk.Label(body, text=label).grid(row=5 + i, column=0, sticky="w")
        v = tk.StringVar(value=str(cfg[key] + (1 if key == "first_col" else 0)))
        ttk.Spinbox(body, from_=lo, to=hi, textvariable=v, width=6).grid(row=5 + i, column=1, sticky="w", pady=1)
        vars_[key] = v
    r = 5 + len(FIELDS)
    bottom = tk.BooleanVar(value=cfg["bottom_up"])
    ttk.Checkbutton(body, text="Notes counted from the bottom row (the top row is layer 1)",
                    variable=bottom).grid(row=r, column=0, columnspan=3, sticky="w", pady=(4, 6))
    ttk.Label(body, text="Light velocities", font=T.font(10, "bold")).grid(row=r + 1, column=0, sticky="w")
    vel = {}
    for j, st in enumerate(midi_grid.STATES):
        ttk.Label(body, text=midi_grid.STATE_LABELS[st]).grid(row=r + 2 + j, column=0, sticky="w")
        v = tk.StringVar(value=str(cfg["velocity"][st]))
        ttk.Spinbox(body, from_=0, to=127, textvariable=v, width=6).grid(row=r + 2 + j, column=1, sticky="w", pady=1)
        vel[st] = v
    r += 2 + len(midi_grid.STATES)
    status = ttk.Label(body, foreground=T.MUTED, wraplength=430, justify="left")
    status.grid(row=r, column=0, columnspan=3, sticky="w", pady=(8, 0))
    lights = ci._midi_lights
    if lights is not None:
        status.config(text=(f"Lights on “{lights.opened_port}”, {lights.sent} messages sent"
                            if lights.open else f"Lights: {lights.error}"))

    def apply_preset(_e=None):
        p = midi_grid.PRESETS.get(preset.get())
        if not p:
            return
        for key, *_ in FIELDS:
            if key in p:
                vars_[key].set(str(p[key]))
        bottom.set(p["bottom_up"])
        for st in midi_grid.STATES:
            vel[st].set(str(p["velocity"][st]))
    preset_box.bind("<<ComboboxSelected>>", apply_preset)

    def values():
        raw = {"enabled": enabled.get(), "out_port": port.get(), "bottom_up": bottom.get(),
               "velocity": {st: vel[st].get() for st in midi_grid.STATES}}
        for key, *_ in FIELDS:
            raw[key] = vars_[key].get()
        try:
            raw["first_col"] = int(raw["first_col"]) - 1
        except (TypeError, ValueError):
            raw["first_col"] = 0
        return midi_grid.clean(raw)

    def save():
        ci.midi_grid = values()
        ci._save_config()
        ci._restart_midi_grid()
        win.destroy()
        return ci.midi_grid

    btns = ttk.Frame(body)
    btns.grid(row=r + 1, column=0, columnspan=3, sticky="e", pady=(12, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="Save", command=save).pack(side="right", padx=(0, 6))
    win.bind("<Escape>", lambda e: win.destroy())
    refresh()
    win._vd = {"save": save, "values": values, "preset": preset, "apply_preset": apply_preset, "vars": vars_,
               "vel": vel, "enabled": enabled, "port": port, "status": status}
    return win
