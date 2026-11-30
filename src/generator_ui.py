# SPDX-License-Identifier: MPL-2.0
"""Insert › Add Generator… and Edit Generator… (generators.py): the kind, its
settings, the size, and a moving preview."""
from __future__ import annotations

import logging
import tkinter as tk
from tkinter import colorchooser, ttk

from PIL import Image, ImageTk

import generators as G
import plugins
import ui_theme as T

log = logging.getLogger("visualdeck.generators")
PREVIEW = (384, 216)
LABELS = {  # setting -> label in the form
    "c": "Color", "a": "From color", "b": "To color", "angle": "Angle (°)", "shape": "Shape",
    "scale": "Size of a cloud", "speed": "Speed (changes a second)", "seed": "Pattern number",
    "t": "Text", "font": "Font", "size": "Text size (px)", "outline": "Outline (px)", "oc": "Outline color",
    "align": "Across", "valign": "Up and down", "scroll": "Scroll (px a second)",
}
SLIDERS = {"angle": (-180, 180), "scale": (0.02, 1.0), "speed": (0.0, 5.0), "scroll": (0, 1000)}
NOTES = {
    "noise": "Soft clouds moving between the two colors. Speed 0 holds them still.",
    "text": "{time}, {hm} and {date} are replaced by this computer's clock. Scroll above 0 runs the text "
            "across from right to left as a ticker (one line).",
    "gradient": "Angle 0 runs from the left (From) to the right (To), 90 from the top to the bottom.",
}


def plugin_running():
    mgr = plugins.ACTIVE
    return mgr is not None and mgr.source_for(G.SCHEME + "://x") is not None


def _layout_size(ci):
    try:
        return tuple(int(v) for v in ci._layout_size(ci._layer_display(0)))
    except Exception:  # noqa: BLE001
        return G.DEFAULT_SIZE


class GeneratorForm:
    """The kind, its settings and the size, with a preview that moves like the output will."""

    def __init__(self, parent, url=None, size=None):
        p = G.parse(url) if url else None
        self.kind_var = tk.StringVar(value=G.KIND_LABELS[p[0]] if p else G.KIND_LABELS["color"])
        self.saved = {p[0]: dict(p[1])} if p else {}      # settings per kind while switching
        w, h = p[2] if p else (size or G.DEFAULT_SIZE)
        self.frame = ttk.Frame(parent)
        left, right = ttk.Frame(self.frame), ttk.Frame(self.frame)
        left.grid(row=0, column=0, sticky="n")
        right.grid(row=0, column=1, sticky="n", padx=(14, 0))
        top = ttk.Frame(left)
        top.pack(fill="x")
        ttk.Label(top, text="Kind").pack(side="left")
        box = ttk.Combobox(top, textvariable=self.kind_var, state="readonly", width=12,
                           values=[G.KIND_LABELS[k] for k in G.KINDS])
        box.pack(side="left", padx=(8, 0))
        box.bind("<<ComboboxSelected>>", lambda e: self._kind_changed())
        self.form = ttk.Frame(left)
        self.form.pack(fill="x", pady=(8, 0))
        size_row = ttk.Frame(left)
        size_row.pack(fill="x", pady=(8, 0))
        ttk.Label(size_row, text="Size (px)").pack(side="left")
        self.w_var, self.h_var = tk.StringVar(value=str(w)), tk.StringVar(value=str(h))
        for var, after in ((self.w_var, "×"), (self.h_var, None)):
            ttk.Entry(size_row, textvariable=var, width=6).pack(side="left", padx=(8 if after else 0, 0))
            if after:
                ttk.Label(size_row, text=after).pack(side="left", padx=(4, 4))
            var.trace_add("write", lambda *_: self.changed())
        self.note = ttk.Label(left, foreground=T.MUTED, wraplength=320, justify="left")
        self.note.pack(fill="x", pady=(8, 0))
        self.preview = tk.Label(right, bg="#202020")
        self.preview.pack()
        self.preview_note = ttk.Label(right, foreground=T.MUTED)
        self.preview_note.pack(anchor="w", pady=(4, 0))
        self.vars = {}
        self._t0 = None
        self._job = None
        self._build()

    # --- the form ------------------------------------------------------------------------
    def kind(self):
        label = self.kind_var.get()
        return next((k for k, v in G.KIND_LABELS.items() if v == label), "color")

    def _kind_changed(self):
        self.saved[self._built] = self.settings()
        self._build()

    def _build(self):
        for w in self.form.winfo_children():
            w.destroy()
        kind = self.kind()
        self._built = kind
        s = G.clean(kind, self.saved.get(kind))
        self.vars = {}
        self.text_box = None
        for i, (key, spec) in enumerate(G.SETTINGS[kind].items()):
            ttk.Label(self.form, text=LABELS.get(key, key)).grid(row=i, column=0, sticky="nw", padx=(0, 8), pady=2)
            t = spec[0]
            if t == "text":
                self.text_box = tk.Text(self.form, width=30, height=3, wrap="word")
                self.text_box.insert("1.0", s[key])
                self.text_box.grid(row=i, column=1, sticky="w", pady=2)
                self.text_box.bind("<<Modified>>", lambda e: (self.text_box.edit_modified(False), self.changed()))
                continue
            var = tk.StringVar(value=s[key] if t != "float" else f"{s[key]:g}")
            if t == "color":
                w = ttk.Frame(self.form)
                swatch = tk.Button(w, width=3, relief="flat", bg=s[key], activebackground=s[key])
                swatch.config(command=lambda v=var, sw=swatch: self._pick(v, sw))
                swatch.pack(side="left")
                ttk.Entry(w, textvariable=var, width=9).pack(side="left", padx=(6, 0))
                var.trace_add("write", lambda *_, v=var, sw=swatch: self._swatch(v, sw))
            elif t == "choice":
                w = ttk.Combobox(self.form, textvariable=var, state="readonly", width=12, values=list(spec[2]))
            elif key in SLIDERS:
                w = ttk.Frame(self.form)
                lo, hi = SLIDERS[key]
                dv = tk.DoubleVar(value=float(s[key]))
                shown = ttk.Label(w, textvariable=var, width=6)
                ttk.Scale(w, from_=lo, to=hi, variable=dv, length=160,
                          command=lambda _v, d=dv, v=var, k=key: v.set(
                              f"{round(d.get(), 2 if k in ('scale', 'speed') else 0):g}")).pack(side="left")
                shown.pack(side="left", padx=(6, 0))
            else:
                w = ttk.Entry(self.form, textvariable=var, width=8)
            w.grid(row=i, column=1, sticky="w", pady=2)
            var.trace_add("write", lambda *_: self.changed())
            self.vars[key] = var
        self.note.config(text=NOTES.get(kind, ""))
        self._t0 = None
        self.changed()

    def _pick(self, var, swatch):
        got = colorchooser.askcolor(color=var.get(), parent=self.frame)
        if got and got[1]:
            var.set(got[1])

    @staticmethod
    def _swatch(var, swatch):
        c = G._color(var.get(), None)
        if c:
            try:
                swatch.config(bg=c, activebackground=c)
            except tk.TclError:
                pass

    def settings(self):
        raw = {k: v.get() for k, v in self.vars.items()}
        if self.text_box is not None:
            raw["t"] = self.text_box.get("1.0", "end").rstrip("\n")
        return G.clean(self._built, raw)

    def url(self):
        return G.url(self._built, self.settings(), G.clean_size(self.w_var.get(), self.h_var.get()))

    # --- preview -------------------------------------------------------------------------
    def changed(self):
        if self._job is not None:
            try:
                self.frame.after_cancel(self._job)
            except tk.TclError:
                pass
        try:
            self._job = self.frame.after(120, self.draw)
        except tk.TclError:
            self._job = None

    def draw(self):
        """The preview at this moment; again every 1/10 s while the generator moves."""
        import time
        self._job = None
        try:
            if not self.frame.winfo_exists():
                return
        except tk.TclError:
            return
        u = self.url()
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        try:
            arr = G.frame(u, now - self._t0)
        except Exception as e:  # noqa: BLE001 - shown, never raised into Tk
            self.preview_note.config(text=f"Cannot draw it: {e}"[:120])
            return
        img = Image.fromarray(arr)
        if img.mode == "RGBA":
            bg = Image.new("RGBA", img.size, (40, 40, 40, 255))
            bg.alpha_composite(img)
            img = bg
        img = img.convert("RGB")
        img.thumbnail(PREVIEW)
        self._photo = ImageTk.PhotoImage(img)
        self.preview.config(image=self._photo)
        w, h = G.clean_size(self.w_var.get(), self.h_var.get())
        self.preview_note.config(text=f"{G.KIND_LABELS[self._built]}, {w} × {h}"
                                 + (" (moving)" if G.moves(u) else ""))
        if G.moves(u):
            self._job = self.frame.after(100, self.draw)


def open_generator_dialog(ci, path=None):
    """Add a generator to the media list, or (path) change one: the show's cells that use it
    take the new one (the output shows it the next time its cue starts)."""
    win = tk.Toplevel(ci.root)
    win.title("Generator")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=12)
    body.pack(fill="both", expand=True)
    form = GeneratorForm(body, path, _layout_size(ci))
    form.frame.pack(fill="both")
    msg = ttk.Label(body, foreground=T.MUTED, wraplength=720, justify="left")
    msg.pack(fill="x", pady=(10, 0))
    if not plugin_running():
        msg.config(text="The Generators plugin is off (Window › Plugins): generators are added, but the output "
                        "shows them only when it is on.")

    def ok():
        u = form.url()
        if path is None:
            if u in ci.project_media_paths:
                msg.config(text="That generator is already in the media list.")
                return None
            ci.project_media_paths.append(u)
            ci._build_media_list()
            ci._set_dirty_flag()
            log.info(f"Generator added: {G.describe(u)}")
        elif u != path:
            ci._apply_relink({path: u})
            log.info(f"Generator changed: {G.describe(path)} -> {G.describe(u)}")
        win.destroy()
        return u

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(12, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="OK" if path else "Add", command=ok).pack(side="right", padx=(0, 6))
    win.bind("<Escape>", lambda e: win.destroy())
    win._vd = {"form": form, "ok": ok, "msg": msg}
    return win
