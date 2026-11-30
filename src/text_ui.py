# SPDX-License-Identifier: MPL-2.0
"""Insert › Add Text… and Insert › Surtitles… (text_media.py): the style form,
a preview, and making the pictures."""
from __future__ import annotations

import logging
import os
import tkinter as tk
from tkinter import colorchooser, messagebox, ttk

from PIL import Image, ImageTk

import text_media
import ui_theme as T

log = logging.getLogger("visualdeck.text")
PREVIEW = (480, 270)


class StyleForm:
    """Font, size, colors, placement and box of a text spec, with a live preview."""

    def __init__(self, parent, spec, on_change):
        self.spec = text_media.clean(spec)
        self.on_change = on_change
        self.vars = {}
        f = ttk.Frame(parent)
        self.frame = f
        s = self.spec
        rows = [("Font", "font", "combo", list(text_media.FONTS)), ("Size (px)", "size", "entry", None),
                ("Color", "color", "color", None), ("Outline (px)", "outline", "entry", None),
                ("Outline color", "outline_color", "color", None),
                ("Across", "align", "combo", ["left", "center", "right"]),
                ("Up and down", "valign", "combo", ["top", "middle", "bottom"]),
                ("Margin (% of the height)", "margin", "entry", None),
                ("Line width (% of the width)", "width", "entry", None)]
        for i, (label, key, kind, choices) in enumerate(rows):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=1)
            var = tk.StringVar(value=str(s[key]) if not isinstance(s[key], float) else f"{s[key]:g}")
            if kind == "combo":
                w = ttk.Combobox(f, textvariable=var, values=choices, width=14,
                                 state="readonly" if key != "font" else "normal")
            elif kind == "color":
                w = ttk.Frame(f)
                ttk.Entry(w, textvariable=var, width=9).pack(side="left")
                ttk.Button(w, text="…", width=3, command=lambda v=var: self._pick(v)).pack(side="left",
                                                                                              padx=(4, 0))
            else:
                w = ttk.Entry(f, textvariable=var, width=8)
            w.grid(row=i, column=1, sticky="w", pady=1)
            var.trace_add("write", lambda *_: self.on_change())
            self.vars[key] = var
        self.box_var = tk.BooleanVar(value=s["box"])
        ttk.Checkbutton(f, text="Box behind the text", variable=self.box_var,
                        command=self.on_change).grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(f, text="Box opacity (0-1)").grid(row=len(rows) + 1, column=0, sticky="w")
        self.vars["box_opacity"] = tk.StringVar(value=f"{s['box_opacity']:g}")
        ttk.Entry(f, textvariable=self.vars["box_opacity"], width=8).grid(row=len(rows) + 1, column=1, sticky="w")
        self.vars["box_opacity"].trace_add("write", lambda *_: self.on_change())

    def _pick(self, var):
        got = colorchooser.askcolor(color=var.get(), parent=self.frame)
        if got and got[1]:
            var.set(got[1])

    def values(self, text, canvas):
        """The spec from the form (bad numbers fall back to the defaults: text_media.clean)."""
        raw = {"text": text, "canvas": list(canvas), "box": self.box_var.get()}
        for key, var in self.vars.items():
            v = var.get().strip()
            try:
                raw[key] = float(v) if key in ("margin", "width", "box_opacity") else (
                    int(float(v)) if key in ("size", "outline") else v)
            except ValueError:
                pass
        return text_media.clean(raw)


def _preview_label(parent):
    lbl = tk.Label(parent, bg="#202020", width=PREVIEW[0], height=PREVIEW[1])
    return lbl


def _show_preview(lbl, spec):
    img = text_media.render(spec)
    bg = Image.new("RGBA", img.size, (40, 40, 40, 255))
    bg.alpha_composite(img)
    bg.thumbnail(PREVIEW)
    photo = ImageTk.PhotoImage(bg)
    lbl.config(image=photo, width=bg.width, height=bg.height)
    lbl.image = photo


def text_folder(ci):
    """Where text pictures are kept: '<show name> text' next to the show, else in the settings folder."""
    show = ci.current_project_path
    if show:
        return os.path.join(os.path.dirname(os.path.abspath(show)),
                            os.path.splitext(os.path.basename(show))[0] + " text")
    return os.path.join(ci.CONFIG_DIR, "text")


def canvas_size(ci):
    try:
        return tuple(int(v) for v in ci._layout_size(ci._layer_display(0)))
    except Exception:  # noqa: BLE001
        return (1920, 1080)


def open_text_dialog(ci, path=None):
    """Add a text item to the media list, or (path) edit one: its picture is drawn again."""
    old = ci.text_media.get(path) if path else None
    win = tk.Toplevel(ci.root)
    win.title("Text")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=12)
    body.pack(fill="both", expand=True)
    left, right = ttk.Frame(body), ttk.Frame(body)
    left.grid(row=0, column=0, sticky="n")
    right.grid(row=0, column=1, sticky="n", padx=(12, 0))
    ttk.Label(left, text="Text").pack(anchor="w")
    text = tk.Text(left, width=42, height=5, wrap="word")
    text.insert("1.0", (old or {}).get("text", ""))
    text.pack(fill="x", pady=(2, 8))
    canvas = tuple((old or {}).get("canvas") or canvas_size(ci))
    preview = _preview_label(right)
    preview.pack()
    ttk.Label(right, text=f"Drawn at {canvas[0]}×{canvas[1]}, the size of the display.", foreground=T.MUTED
              ).pack(anchor="w", pady=(4, 0))
    state = {"job": None}

    def changed():
        if state["job"] is not None:
            win.after_cancel(state["job"])
        state["job"] = win.after(150, lambda: _show_preview(preview, form.values(text.get("1.0", "end").strip(),
                                                                                 canvas)))
    form = StyleForm(left, old or {}, changed)
    form.frame.pack(fill="x")
    text.bind("<<Modified>>", lambda e: (text.edit_modified(False), changed()))

    def ok():
        spec = form.values(text.get("1.0", "end").strip(), canvas)
        if not spec["text"].strip():
            messagebox.showerror("Text", "Type the text first.", parent=win)
            return
        new = ci._add_text_media(spec, replace=path)
        win.destroy()
        return new

    btns = ttk.Frame(body)
    btns.grid(row=1, column=0, columnspan=2, sticky="e", pady=(10, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="OK" if path else "Add", command=ok).pack(side="right", padx=(0, 6))
    win.bind("<Escape>", lambda e: win.destroy())
    _show_preview(preview, form.values(text.get("1.0", "end").strip(), canvas))
    win._vd = {"text": text, "form": form, "ok": ok, "preview": preview}
    return win


def open_surtitles_dialog(ci):
    """Paste a script; each block (blank lines between) becomes a text cue on one layer."""
    win = tk.Toplevel(ci.root)
    win.title("Surtitles")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=12)
    body.pack(fill="both", expand=True)
    left, right = ttk.Frame(body), ttk.Frame(body)
    left.grid(row=0, column=0, sticky="n")
    right.grid(row=0, column=1, sticky="n", padx=(12, 0))
    ttk.Label(left, text="Script: one title per block, a blank line between titles").pack(anchor="w")
    script = tk.Text(left, width=46, height=10, wrap="word")
    script.pack(fill="x", pady=(2, 8))
    where = ttk.Frame(left)
    where.pack(fill="x", pady=(0, 8))
    layer_names = [ci.layer_names.get(str(r), f"Layer {r + 1}") for r in range(ci.ROWS)]
    layer_var = tk.StringVar(value=layer_names[-1])
    ttk.Label(where, text="On layer").grid(row=0, column=0, sticky="w")
    ttk.Combobox(where, textvariable=layer_var, values=layer_names, state="readonly", width=16).grid(
        row=0, column=1, sticky="w", padx=(6, 0))
    ttk.Label(where, text="From cue (position)").grid(row=1, column=0, sticky="w")
    start_var = tk.StringVar(value=str(ci.active_col + 1 if ci.active_col is not None else 1))
    ttk.Entry(where, textvariable=start_var, width=6).grid(row=1, column=1, sticky="w", padx=(6, 0))
    canvas = canvas_size(ci)
    preview = _preview_label(right)
    preview.pack()
    count = ttk.Label(right, foreground=T.MUTED)
    count.pack(anchor="w", pady=(4, 0))

    def first_title():
        titles = text_media.split_titles(script.get("1.0", "end"))
        count.config(text=f"{len(titles)} title(s); the preview shows the first. Cues are added at the end "
                          "when needed.")
        return titles[0] if titles else "First title"

    def changed():
        _show_preview(preview, form.values(first_title(), canvas))
    form = StyleForm(left, {"valign": "bottom", "box": True}, changed)
    form.frame.pack(fill="x")
    script.bind("<<Modified>>", lambda e: (script.edit_modified(False), changed()))

    def ok():
        titles = text_media.split_titles(script.get("1.0", "end"))
        if not titles:
            messagebox.showerror("Surtitles", "Paste the script first.", parent=win)
            return None
        try:
            start = int(start_var.get()) - 1
            if start < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Surtitles", "From cue: a cue position, 1 or more.", parent=win)
            return None
        row = layer_names.index(layer_var.get())
        style = form.values("", canvas)
        cols = ci._add_surtitles(titles, style, row, start)
        win.destroy()
        return cols

    btns = ttk.Frame(body)
    btns.grid(row=1, column=0, columnspan=2, sticky="e", pady=(10, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="Make Cues", command=ok).pack(side="right", padx=(0, 6))
    win.bind("<Escape>", lambda e: win.destroy())
    changed()
    win._vd = {"script": script, "form": form, "ok": ok, "layer": layer_var, "start": start_var}
    return win
