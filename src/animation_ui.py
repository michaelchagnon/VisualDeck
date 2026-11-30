# SPDX-License-Identifier: MPL-2.0
"""The position editor's Animation section (animation.py): entrance, exit,
keyframes, presets, and a preview played on the editor's canvas."""
from __future__ import annotations

import copy
import tkinter as tk
from tkinter import simpledialog, ttk

import animation as A
import ui_theme as T


def _label_map(choices, labels):
    return {labels[c]: c for c in choices}


class AnimationControls:
    """Builds the controls in `frame` for `editor` (MediaEditor): its current_pos['anim']
    is kept up to date; `presets` is the show's {name: anim} (changed in place)."""

    PREVIEW_STEP_MS = 33

    def __init__(self, editor, frame, presets=None, on_presets_changed=None):
        self.ed = editor
        self.presets = presets if presets is not None else {}
        self.on_presets_changed = on_presets_changed
        anim = A.clean(editor.current_pos.get('anim')) or {}
        self.vars = {}
        self._building = True
        self.frame = frame
        for which, title in (('in', "Entrance"), ('out', "Exit")):
            self._build_move(frame, which, title, anim.get(which) or {})
        self._build_keys(frame, anim)
        self._build_presets(frame)
        row = tk.Frame(frame, bg=T.BG)
        row.pack(fill='x', pady=(6, 0))
        self.play_btn = ttk.Button(row, text="Preview", command=self.toggle_preview)
        self.play_btn.pack(side='left')
        self.note = tk.Label(frame, text="", fg=T.MUTED, bg=T.BG, font=T.font(9), anchor='w', justify='left',
                             wraplength=self.ed.PANEL_WIDTH - 20)
        self.note.pack(fill='x', pady=(2, 0))
        self._building = False
        self._playing = None
        self._show_fields()

    # --- building -------------------------------------------------------------------------
    def _row(self, parent, text):
        row = tk.Frame(parent, bg=T.BG)
        row.pack(fill='x', pady=1)
        tk.Label(row, text=text, fg='white', bg=T.BG, width=10, anchor='w').pack(side='left')
        return row

    def _combo(self, parent, text, key, choices, labels, value, width=16):
        row = self._row(parent, text)
        var = tk.StringVar(value=labels.get(value, labels[choices[0]]))
        box = ttk.Combobox(row, textvariable=var, state='readonly', width=width,
                           values=[labels[c] for c in choices])
        box.pack(side='left')
        box.bind('<<ComboboxSelected>>', lambda e: self._changed())
        self.vars[key] = (var, _label_map(choices, labels))
        return row

    def _entry(self, parent, text, key, value, width=6, after=None):
        row = self._row(parent, text)
        var = tk.StringVar(value=f"{value:g}" if isinstance(value, (int, float)) else str(value))
        ent = ttk.Entry(row, textvariable=var, width=width)
        ent.pack(side='left')
        ent.bind('<Return>', lambda e: self._changed())
        ent.bind('<FocusOut>', lambda e: self._changed())
        if after:
            tk.Label(row, text=after, fg=T.MUTED, bg=T.BG, font=T.font(9)).pack(side='left', padx=4)
        self.vars[key] = (var, None)
        return row

    def _build_move(self, frame, which, title, spec):
        tk.Label(frame, text=title, fg=T.TEXT, bg=T.BG, font=T.font(9, 'bold'), anchor='w').pack(fill='x', pady=(4, 0))
        box = tk.Frame(frame, bg=T.BG)
        box.pack(fill='x')
        side_key = 'from' if which == 'in' else 'to'
        rows = {}           # in order, each shown or not by _show_fields
        rows['type'] = self._combo(box, "Type", f"{which}.type", A.TYPES, A.TYPE_LABELS, spec.get('type', 'none'))
        rows['side'] = self._combo(box, "From" if which == 'in' else "To", f"{which}.side", A.SIDES, A.SIDE_LABELS,
                                   spec.get(side_key, 'left'), width=10)
        pt = spec.get('point') or [0.5, 0.5]
        prow = self._row(box, "Point (%)")
        for i, axis in enumerate(('x', 'y')):
            var = tk.StringVar(value=f"{pt[i] * 100:g}")
            tk.Label(prow, text=axis, fg=T.MUTED, bg=T.BG).pack(side='left', padx=(0 if not i else 6, 2))
            ent = ttk.Entry(prow, textvariable=var, width=5)
            ent.pack(side='left')
            ent.bind('<Return>', lambda e: self._changed())
            ent.bind('<FocusOut>', lambda e: self._changed())
            self.vars[f"{which}.point{axis}"] = (var, None)
        rows['point'] = prow
        rows['duration'] = self._entry(box, "Time (s)", f"{which}.duration", spec.get('duration', 1.0))
        if which == 'in':
            rows['delay'] = self._entry(box, "Delay (s)", "in.delay", spec.get('delay', 0.0))
        rows['ease'] = self._combo(box, "Easing", f"{which}.ease", A.EASES, A.EASE_LABELS,
                                   spec.get('ease', 'out' if which == 'in' else 'in'))
        when = A.IN_WHEN if which == 'in' else A.OUT_WHEN
        rows['on'] = self._combo(box, "When", f"{which}.on", when, A.WHEN_LABELS,
                                 spec.get('on', when[0]), width=20)
        if which == 'out':
            rows['at'] = self._entry(box, "At (s)", "out.at", spec.get('at', 5.0), after="after the cue starts")
        setattr(self, f"_{which}_rows", rows)

    def _build_keys(self, frame, anim):
        tk.Label(frame, text="Keyframes", fg=T.TEXT, bg=T.BG, font=T.font(9, 'bold'), anchor='w').pack(
            fill='x', pady=(6, 0))
        self.keys = [dict(k) for k in anim.get('keys', [])]
        self.key_list = tk.Listbox(frame, height=4, bg=T.INPUT, fg=T.TEXT, selectbackground=T.ACCENT,
                                   highlightthickness=0, activestyle='none', font=T.font(9))
        self.key_list.pack(fill='x', pady=(2, 2))
        self.key_list.bind('<<ListboxSelect>>', lambda e: self._key_selected())
        row = self._row(frame, "At (s)")
        self.key_t = tk.StringVar(value="0")
        ttk.Entry(row, textvariable=self.key_t, width=6).pack(side='left')
        ttk.Button(row, text="Set key", command=self.set_key).pack(side='left', padx=(6, 0))
        ttk.Button(row, text="Delete", command=self.delete_key).pack(side='left', padx=(4, 0))
        self.loop_var = tk.BooleanVar(value=bool(anim.get('loop')))
        ttk.Checkbutton(frame, text="Loop the keyframes", variable=self.loop_var,
                        command=self._changed).pack(anchor='w')
        tk.Label(frame, text="Set key stores the position, size, rotation and opacity shown now at that time.",
                 fg=T.MUTED, bg=T.BG, font=T.font(9), anchor='w', justify='left',
                 wraplength=self.ed.PANEL_WIDTH - 20).pack(fill='x')
        self._fill_keys()

    def _build_presets(self, frame):
        tk.Label(frame, text="Presets", fg=T.TEXT, bg=T.BG, font=T.font(9, 'bold'), anchor='w').pack(
            fill='x', pady=(6, 0))
        row = tk.Frame(frame, bg=T.BG)
        row.pack(fill='x', pady=1)
        self.preset_var = tk.StringVar()
        self.preset_box = ttk.Combobox(row, textvariable=self.preset_var, state='readonly', width=14)
        self.preset_box.pack(side='left')
        ttk.Button(row, text="Apply", command=self.apply_preset).pack(side='left', padx=(4, 0))
        ttk.Button(row, text="Save as…", command=self.save_preset).pack(side='left', padx=(4, 0))
        self._fill_presets()

    # --- values ---------------------------------------------------------------------------
    def _get(self, key):
        var, mapping = self.vars[key]
        v = var.get()
        return mapping.get(v, v) if mapping else v

    @staticmethod
    def _f(text, default):
        try:
            return float(str(text).strip().replace(',', '.'))
        except ValueError:
            return default

    def raw(self):
        """The animation as the form shows it (not cleaned)."""
        out = {}
        for which in ('in', 'out'):
            kind = self._get(f"{which}.type")
            if kind == 'none':
                continue
            side_key = 'from' if which == 'in' else 'to'
            spec = {'type': kind, side_key: self._get(f"{which}.side"),
                    'duration': self._f(self._get(f"{which}.duration"), 1.0),
                    'ease': self._get(f"{which}.ease"), 'on': self._get(f"{which}.on")}
            if spec[side_key] == 'point':
                spec['point'] = [self._f(self._get(f"{which}.pointx"), 50.0) / 100.0,
                                 self._f(self._get(f"{which}.pointy"), 50.0) / 100.0]
            if which == 'in':
                spec['delay'] = self._f(self._get("in.delay"), 0.0)
            elif spec['on'] == 'time':
                spec['at'] = self._f(self._get("out.at"), 5.0)
            out[which] = spec
        if self.keys:
            out['keys'] = [dict(k) for k in self.keys]
            if self.loop_var.get():
                out['loop'] = True
        return out

    def _changed(self):
        if self._building:
            return
        anim = A.clean(self.raw())
        if anim:
            self.ed.current_pos['anim'] = anim        # a new dict: original_pos must not change
        else:
            self.ed.current_pos.pop('anim', None)
        self._show_fields()
        self.ed._trigger_realtime_callback()

    def _show_fields(self):
        """Only the fields the chosen types use."""
        for which in ('in', 'out'):
            rows = getattr(self, f"_{which}_rows")
            kind = self._get(f"{which}.type")
            used = kind != 'none'
            sided = kind in ('fly', 'slide', 'push', 'wipe')
            point = sided and kind == 'fly' and self._get(f"{which}.side") == 'point'
            wanted = [row for name, row in rows.items()
                      if name == 'type' or (used and (name not in ('side', 'point', 'at') or
                                                      (name == 'side' and sided) or (name == 'point' and point) or
                                                      (name == 'at' and self._get("out.on") == 'time')))]
            if [r for r in rows.values() if r.winfo_manager()] != wanted:
                for row in rows.values():               # packed again in their order
                    row.pack_forget()
                for row in wanted:
                    row.pack(fill='x', pady=1)
        anim = A.clean(self.raw())
        notes = []
        for which in ('in', 'out'):
            s = (anim or {}).get(which)
            if s and s['type'] in ('slide', 'push', 'wipe') and self._get(f"{which}.side") == 'point':
                notes.append(f"A point is only for Fly: {A.TYPE_LABELS[s['type']]} uses Left.")
            if s and s['type'] in ('wipe', 'iris') and self.ed.current_pos.get('mask'):
                notes.append("While a wipe or iris runs it replaces this layer's own mask "
                             "(a rectangle mask is kept).")
                break
        if (anim or {}).get('in', {}).get('on') == 'remote' or (anim or {}).get('out', {}).get('on') == 'remote':
            notes.append("By remote control: OSC /visualdeck/layer/<n>/in or /out, or the browser remote's "
                         "API (Help › Remote control).")
        if hasattr(self, 'note'):
            self.note.config(text=" ".join(notes))

    # --- keyframes ------------------------------------------------------------------------
    def _fill_keys(self):
        self.key_list.delete(0, 'end')
        for k in self.keys:
            parts = [f"{k['t']:g} s:"]
            if 'x' in k:
                parts.append(f"{k['x'] * 100:.0f}, {k.get('y', 0.5) * 100:.0f} %")
            if 'scale_x' in k:
                parts.append(f"size {k['scale_x'] * 100:.0f} %")
            if 'rotation' in k:
                parts.append(f"{k['rotation']:.0f}°")
            if 'opacity' in k:
                parts.append(f"opacity {k['opacity'] * 100:.0f} %")
            self.key_list.insert('end', " ".join(parts))

    def set_key(self):
        t = max(0.0, self._f(self.key_t.get(), 0.0))
        p = self.ed.current_pos
        key = {'t': t, 'x': float(p.get('x', 0.5)), 'y': float(p.get('y', 0.5)),
               'scale_x': float(p.get('scale_x', 1.0)), 'scale_y': float(p.get('scale_y', 1.0)),
               'rotation': float(p.get('rotation', 0.0)), 'opacity': float(p.get('opacity', 1.0)),
               'ease': 'in_out'}
        self.keys = [k for k in self.keys if abs(k['t'] - t) > 1e-6] + [key]
        self.keys.sort(key=lambda k: k['t'])
        self._fill_keys()
        self._changed()

    def delete_key(self):
        sel = self.key_list.curselection()
        if sel:
            del self.keys[sel[0]]
            self._fill_keys()
            self._changed()

    def _key_selected(self):
        """A chosen key: its time in the field and its values on the canvas (to change them)."""
        sel = self.key_list.curselection()
        if not sel:
            return
        k = self.keys[sel[0]]
        self.key_t.set(f"{k['t']:g}")
        for p in ('x', 'y', 'scale_x', 'scale_y', 'rotation', 'opacity'):
            if p in k:
                self.ed.current_pos[p] = k[p]
        self.ed._update_ui_from_pos()

    # --- presets --------------------------------------------------------------------------
    def _fill_presets(self):
        names = sorted(self.presets)
        self.preset_box.config(values=names)
        if self.preset_var.get() not in names:
            self.preset_var.set(names[0] if names else "")

    def apply_preset(self, name=None):
        name = name or self.preset_var.get()
        anim = A.clean(self.presets.get(name))
        if not anim:
            return False
        self.load(anim)
        return True

    def save_preset(self, name=None):
        anim = A.clean(self.raw())
        if not anim:
            self.note.config(text="Set an entrance, an exit or keyframes first.")
            return None
        if name is None:
            name = simpledialog.askstring("Animation preset", "Name:", parent=self.ed.window)
        name = (name or "").strip()[:40]
        if not name:
            return None
        self.presets[name] = copy.deepcopy(anim)
        self._fill_presets()
        self.preset_var.set(name)
        if self.on_presets_changed:
            self.on_presets_changed()
        return name

    def load(self, anim):
        """Show `anim` in the form (and use it)."""
        self._building = True
        for which in ('in', 'out'):
            spec = anim.get(which) or {}
            side_key = 'from' if which == 'in' else 'to'
            for field, value in (('type', spec.get('type', 'none')), ('side', spec.get(side_key, 'left')),
                                 ('ease', spec.get('ease', 'out' if which == 'in' else 'in')),
                                 ('on', spec.get('on', 'start' if which == 'in' else 'leave'))):
                var, mapping = self.vars[f"{which}.{field}"]
                inv = {v: k for k, v in mapping.items()}
                var.set(inv.get(value, var.get()))
            self.vars[f"{which}.duration"][0].set(f"{spec.get('duration', 1.0):g}")
            pt = spec.get('point') or [0.5, 0.5]
            self.vars[f"{which}.pointx"][0].set(f"{pt[0] * 100:g}")
            self.vars[f"{which}.pointy"][0].set(f"{pt[1] * 100:g}")
        self.vars["in.delay"][0].set(f"{(anim.get('in') or {}).get('delay', 0.0):g}")
        self.vars["out.at"][0].set(f"{(anim.get('out') or {}).get('at', 5.0):g}")
        self.keys = [dict(k) for k in anim.get('keys', [])]
        self.loop_var.set(bool(anim.get('loop')))
        self._fill_keys()
        self._building = False
        self._changed()

    # --- preview on the editor's canvas ----------------------------------------------------
    def preview_length(self, anim):
        """How long the preview plays, and when it starts an exit set for leaving or remote."""
        end = 0.5
        a = anim.get('in')
        if a:
            end = max(end, a['delay'] + a['duration'])
        if anim.get('keys'):
            end = max(end, anim['keys'][-1]['t'] * (2 if anim.get('loop') else 1))
        b = anim.get('out')
        leave = None
        if b:
            if b['on'] == 'time':
                end = max(end, b.get('at', 0.0) + b['duration'])
            else:
                leave = end + 0.5
                end = leave + b['duration']
        return end + 0.3, leave

    def toggle_preview(self):
        if self._playing is not None:
            self.stop_preview()
            return
        anim = A.clean(self.raw())
        if not anim:
            self.note.config(text="Nothing to preview: set an entrance, an exit or keyframes.")
            return
        length, leave = self.preview_length(anim)
        self._playing = {'t': 0.0, 'length': length, 'leave': leave, 'anim': anim,
                         'base': dict(self.ed.current_pos)}
        self.play_btn.config(text="Stop")
        self.ed._anim_playing = True
        self._step()

    def _step(self):
        st = self._playing
        if st is None:
            return
        t = st['t']
        layer = {'position': st['base'], 'opacity': st['base'].get('opacity', 1.0), 'anim': st['anim'],
                 'mask': st['base'].get('mask')}
        trig = {}
        if st['anim'].get('in', {}).get('on') == 'remote':
            trig['in'] = 0.0
        exit_t = None
        out = st['anim'].get('out')
        if out and out['on'] == 'leave':
            exit_t = st['leave']
        elif out and out['on'] == 'remote':
            trig['out'] = st['leave']
        shown = A.apply(layer, t, exit_t, trig, self.ed.layer_extent())
        pos = dict(st['base'])
        pos.update(shown['position'])
        pos['opacity'] = shown['opacity']
        if shown.get('mask') is not None:
            pos['mask'] = shown['mask']
        saved = self.ed.current_pos
        self.ed.current_pos = pos
        try:
            self.ed._update_canvas()
        finally:
            self.ed.current_pos = saved
        st['t'] = t + self.PREVIEW_STEP_MS / 1000.0
        if t >= st['length']:
            self.stop_preview()
            return
        st['job'] = self.ed.window.after(self.PREVIEW_STEP_MS, self._step)

    def stop_preview(self):
        st, self._playing = self._playing, None
        if st and st.get('job'):
            try:
                self.ed.window.after_cancel(st['job'])
            except tk.TclError:
                pass
        self.ed._anim_playing = False
        try:
            self.play_btn.config(text="Preview")
            self.ed._update_canvas()
        except tk.TclError:
            pass
