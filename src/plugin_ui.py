# SPDX-License-Identifier: MPL-2.0
"""The app's side of plugins (plugins.py) and editions (edition.py): what a
plugin may ask of the running app (PluginApp), Window › Plugins…, a plugin's
settings, and Help › License….
"""
from __future__ import annotations

import logging
import os
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import edition
import plugins
import ui_theme as T
from utils.tooltips import CreateToolTip

log = logging.getLogger("visualdeck.plugins")


class PluginApp:
    """`api.app`: commands for the running show, from any thread. They go
    through the same queue as OSC and the browser remote, so they run on the UI
    thread with the same checks (nothing happens before the output is ready)."""

    def __init__(self, ci):
        self._ci = ci

    def _send(self, cmd, arg=None):
        self._ci._remote_queue.put((cmd, arg, ("Plugin", 0)))

    def go(self):
        self._send("go")

    def back(self):
        self._send("back")

    def blackout(self):
        self._send("blackout")

    def update_output(self):
        self._send("update")

    def cue(self, number):
        """Go to the cue with this Cue Settings number (or name), like OSC /visualdeck/cue."""
        self._send("cue", number)

    def cue_at(self, position):
        """Go to the cue at this position (1 = first)."""
        self._send("cue_at", int(position))

    def start_from(self, number, seconds):
        self._send("start_from", (number, float(seconds)))

    def status(self):
        """The browser remote's status: live cue, next cue, cue list, clock, black (a copy)."""
        return dict(getattr(self._ci, "_web_status", None) or {})

    # -- API 1.1 -----------------------------------------------------------------------------
    def cues(self):
        """[{'number' (position, 1 = first), 'name', 'cue_number', 'has_media', 'notes', 'timecode'
        ("HH:MM:SS:FF" or None)}] for every cue column, as of the last status (twice a second)."""
        return [dict(c) for c in (self.status().get("cues") or [])]

    def start_from_at(self, position, seconds):
        """Start Cue From by position (1 = first): that cue with its videos `seconds` in."""
        self._send("start_from_at", (int(position), float(seconds)))

    def set_cue_timecode(self, position, text):
        """Set (or with None clear) the Timecode of the cue at `position` (1 = first),
        "HH:MM:SS:FF". Saved with the show."""
        self.run_on_ui(self._ci._plugin_set_cue_timecode, int(position) - 1, text)

    def feed_timecode(self, tc):
        """A running timecode the show follows like MIDI timecode or LTC (cues go when it runs
        through their Timecode): (hours, minutes, seconds, frames, rate code 0=24 1=25 3=30),
        a new tuple each frame; None stops. Not fed for a second: not followed."""
        import time as _time
        self._ci._plugin_timecode = None if tc is None else tuple(int(v) for v in tc[:5]) + (_time.monotonic(),)

    def health(self):
        """{'level': 'ok' | 'warn' | 'error' | 'none', 'reasons': [text]} as Output Health shows it."""
        h = getattr(self._ci, "_health_brief", None) or {"level": "none", "reasons": ["no data yet"]}
        return {"level": h["level"], "reasons": list(h["reasons"])}

    def show_data(self, plugin_id):
        """A copy of a plugin's data saved with the open show ({} if none)."""
        import copy
        return copy.deepcopy((getattr(self._ci, "plugin_data", None) or {}).get(plugin_id, {}))

    def set_show_data(self, plugin_id, data):
        self.run_on_ui(self._ci._plugin_set_show_data, plugin_id, data)

    @property
    def show_path(self):
        return self._ci.current_project_path

    def take_over(self):
        """A backup machine stops following the main one and runs the show (Window › Backup)."""
        self.run_on_ui(self._ci._take_over)

    @property
    def backup_role(self):
        return self._ci.backup_role

    def run_on_ui(self, fn, *args):
        """Run fn(*args) on the UI thread soon (for plugins that keep their own threads)."""
        self._ci._plugin_calls.put((fn, args))


def drain_calls(ci, limit=20):
    """Run queued PluginApp.run_on_ui calls (from the UI thread's poll)."""
    for _ in range(limit):
        try:
            fn, args = ci._plugin_calls.get_nowait()
        except queue.Empty:
            return
        try:
            fn(*args)
        except Exception:  # noqa: BLE001
            log.exception("A plugin's UI call failed")


# -- settings forms -------------------------------------------------------------------------
class FieldsForm:
    """Entry widgets for a plugins.clean_fields schema; values() reads them back as their types."""

    def __init__(self, parent, fields, values):
        self.fields = fields
        self.vars = {}
        self.frame = ttk.Frame(parent)
        for i, f in enumerate(fields):
            val = plugins.coerce(f, values.get(f["key"], f["default"]))
            if f["type"] == "bool":
                var = tk.BooleanVar(value=bool(val))
                w = ttk.Checkbutton(self.frame, text=f["label"], variable=var)
                w.grid(row=i, column=0, columnspan=2, sticky="w", pady=2)
            else:
                ttk.Label(self.frame, text=f["label"]).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
                var = tk.StringVar(value="" if val is None else str(val))
                if f["type"] == "choice":
                    w = ttk.Combobox(self.frame, textvariable=var, values=f["choices"], state="readonly", width=28)
                else:
                    w = ttk.Entry(self.frame, textvariable=var, width=30, show="•" if f["type"] == "password" else "")
                w.grid(row=i, column=1, sticky="we", pady=2)
            if f["help"]:
                CreateToolTip(w, f["help"])
            self.vars[f["key"]] = var
        self.frame.columnconfigure(1, weight=1)

    def values(self):
        """{key: value}; raises ValueError naming a field whose text is not its type."""
        out = {}
        for f in self.fields:
            raw = self.vars[f["key"]].get()
            if f["type"] in ("int", "float"):
                try:
                    out[f["key"]] = int(raw) if f["type"] == "int" else float(raw)
                except (TypeError, ValueError):
                    raise ValueError(f"{f['label']} must be a {'whole ' if f['type'] == 'int' else ''}number") \
                        from None
            else:
                out[f["key"]] = plugins.coerce(f, raw)
        return out


def open_plugin_settings(ci, plugin, parent):
    """A dialog for a plugin's own settings (PluginAPI.declare_settings)."""
    win = tk.Toplevel(parent)
    win.title(f"{plugin.name} Settings")
    win.configure(bg=T.SURFACE)
    win.transient(parent)
    body = ttk.Frame(win, padding=14)
    body.pack(fill="both", expand=True)
    form = FieldsForm(body, plugin.settings_fields, ci.plugin_settings.get(plugin.id, {}))
    form.frame.pack(fill="x")
    ttk.Label(body, foreground=T.MUTED, text="Saved for this computer. Some plugins use a new value only "
              "after VisualDeck restarts.", wraplength=380, justify="left").pack(anchor="w", pady=(10, 0))

    def save(_e=None):
        try:
            vals = form.values()
        except ValueError as e:
            messagebox.showerror(win.title(), str(e), parent=win)
            return
        ci.plugin_settings[plugin.id] = vals
        ci._save_config()
        log.info(f"Plugin {plugin.id}: settings saved")
        win.destroy()

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(12, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="Save", command=save).pack(side="right", padx=(0, 6))
    win.bind("<Return>", save)
    win.bind("<Escape>", lambda e: win.destroy())
    win._vd = {"form": form, "save": save}           # for tests
    return win


# -- Window › Plugins… ----------------------------------------------------------------------
def open_plugins_window(ci):
    mgr = ci.plugin_manager
    existing = getattr(ci, "_plugins_win", None)
    if existing is not None:
        try:
            if existing.winfo_exists():
                existing.lift()
                return existing
        except tk.TclError:
            pass
    win = tk.Toplevel(ci.root)
    ci._plugins_win = win
    win.title("Plugins")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=14)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text=f"Plugins add sources, outputs, cue actions and controls to VisualDeck (plugin API "
              f"{plugins.API_TEXT}). {ci.license_status.summary()}.", wraplength=620,
              justify="left").pack(anchor="w")
    cols = ("name", "version", "status", "adds")
    tree = ttk.Treeview(body, columns=cols, show="headings", height=8, selectmode="browse")
    for c, text, w in (("name", "Plugin", 170), ("version", "Version", 70), ("status", "Status", 200),
                       ("adds", "Adds", 260)):
        tree.heading(c, text=text)
        tree.column(c, width=w, stretch=(c == "adds"))
    tree.pack(fill="both", expand=True, pady=(10, 6))
    detail = ttk.Label(body, foreground=T.MUTED, wraplength=620, justify="left")
    detail.pack(anchor="w", fill="x")
    pending = ttk.Label(body, foreground=T.WARN, wraplength=620, justify="left")
    pending.pack(anchor="w", fill="x", pady=(4, 0))

    def rows():
        return list(mgr.plugins.values()) if mgr is not None else []

    def wanted_off(p):
        return p.id in ci.plugins_disabled

    def status_text(p):
        text = p.status_text()
        if wanted_off(p) != (p.state == "disabled") and p.state in ("loaded", "disabled", "error", "unlicensed"):
            text += " (off at next start)" if wanted_off(p) else " (on at next start)"
        return text

    def refresh():
        tree.delete(*tree.get_children())
        for p in rows():
            tree.insert("", "end", iid=p.id, values=(p.name, p.version, status_text(p),
                                                     ", ".join(p.contributions) or "—"))
        if not rows():
            detail.config(text=f"No plugins installed. Install one from its .zip, or put its folder in "
                               f"{plugins.user_dir(ci.CONFIG_DIR)}.")
        show_selected()

    def selected():
        sel = tree.selection()
        return mgr.plugins.get(sel[0]) if sel and mgr is not None else None

    def show_selected(_e=None):
        p = selected()
        if p is None:
            for b in (toggle_btn, settings_btn):
                b.state(["disabled"])
            return
        m = p.manifest
        lines = [m.get("description") or ""]
        who = ", ".join(x for x in (m.get("author"), m.get("license")) if x)
        if who:
            lines.append(who)
        lines.append(f"Folder: {p.folder}")
        if p.message and p.state != "disabled":
            lines.append(p.message)
        if p.errors:
            lines.append(f"Last error ({p.errors[-1][1]}): {p.errors[-1][2]}")
        detail.config(text="\n".join(x for x in lines if x))
        toggle_btn.state(["!disabled"])
        toggle_btn.config(text="Turn On" if wanted_off(p) else "Turn Off")
        settings_btn.state(["!disabled"] if (p.settings_fields and p.state == "loaded") else ["disabled"])

    def toggle():
        p = selected()
        if p is None:
            return
        if wanted_off(p):
            ci.plugins_disabled = [x for x in ci.plugins_disabled if x != p.id]
        else:
            ci.plugins_disabled = sorted(set(ci.plugins_disabled) | {p.id})
        ci._save_config()
        pending.config(text="Plugins are turned on and off when VisualDeck starts: restart it to apply.")
        log.info(f"Plugin {p.id} set to {'off' if wanted_off(p) else 'on'} at the next start")
        refresh()
        tree.selection_set(p.id)

    def settings():
        p = selected()
        if p is not None and p.settings_fields:
            open_plugin_settings(ci, p, win)

    def install():
        path = filedialog.askopenfilename(parent=win, title="Install Plugin",
                                          filetypes=[("Plugin", "*.zip"), ("All files", "*.*")])
        if not path:
            return
        if not messagebox.askyesno("Install Plugin", "A plugin runs inside VisualDeck with the same rights as "
                                   "VisualDeck: it can read and change files and use the network. Install "
                                   "it only if you trust where it came from.\n\nInstall "
                                   f"{os.path.basename(path)}?", parent=win):
            return
        try:
            m = plugins.install_zip(path, plugins.user_dir(ci.CONFIG_DIR))
        except (plugins.PluginError, OSError) as e:
            messagebox.showerror("Install Plugin", f"Not installed: {e}", parent=win)
            return
        except Exception as e:  # noqa: BLE001 - a bad .zip (zipfile.BadZipFile) or worse
            messagebox.showerror("Install Plugin", f"Not installed: {type(e).__name__}: {e}", parent=win)
            return
        log.info(f"Plugin {m['id']} {m['version']} installed in {m['folder']}")
        pending.config(text=f"{m['name']} {m['version']} is installed. It starts the next time VisualDeck starts.")

    def open_folder():
        folder = plugins.user_dir(ci.CONFIG_DIR)
        os.makedirs(folder, exist_ok=True)
        ci._open_folder(folder)

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(10, 0))
    toggle_btn = ttk.Button(btns, text="Turn Off", command=toggle)
    toggle_btn.pack(side="left")
    settings_btn = ttk.Button(btns, text="Settings…", command=settings)
    settings_btn.pack(side="left", padx=(6, 0))
    ttk.Button(btns, text="Install from .zip…", command=install).pack(side="left", padx=(18, 0))
    ttk.Button(btns, text="Open Plugins Folder", command=open_folder).pack(side="left", padx=(6, 0))
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")
    ci._help_link(btns, "Plugins", bg=None).pack(side="right", padx=(0, 8))
    tree.bind("<<TreeviewSelect>>", show_selected)
    win.bind("<Escape>", lambda e: win.destroy())
    refresh()
    if rows():
        tree.selection_set(rows()[0].id)
    win._vd = {"tree": tree, "toggle": toggle, "detail": detail, "pending": pending, "refresh": refresh,
               "settings": settings}
    return win


# -- Help › License… ------------------------------------------------------------------------
def open_license_window(ci):
    win = tk.Toplevel(ci.root)
    win.title("License")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=16)
    body.pack(fill="both", expand=True)
    head = ttk.Label(body, font=T.font(T.BASE_SIZE + 3, "bold"))
    head.pack(anchor="w")
    info = ttk.Label(body, wraplength=480, justify="left")
    info.pack(anchor="w", pady=(6, 0))

    def refresh():
        st = ci.license_status
        head.config(text=st.summary())
        if st.professional:
            lic = st.license
            rows = [f"License {lic.get('id', '?')}, issued {lic.get('issued', '?')}"]
            if lic.get("updates_until"):
                rows.append(f"Updates and support: versions released up to {lic['updates_until']}")
            if lic.get("expires"):
                rows.append(f"Expires: {lic['expires']}")
            feats = lic.get("features")
            rows.append("Features: " + (", ".join(edition.FEATURES.get(f, f) for f in feats) if feats is not None
                                        else "all Professional features"))
        else:
            rows = ["VisualDeck is free software under the Mozilla Public License 2.0. The Professional "
                    "edition adds plugins for automatic backup takeover, several machines in sync, a timeline "
                    "mode and remote management of show machines; they run with a Professional license file."]
            if st.path:
                rows.append(f"The license file here is not used: {st.reason}")
        info.config(text="\n".join(rows))

    def install():
        path = filedialog.askopenfilename(parent=win, title="Install License",
                                          filetypes=[("VisualDeck license", "*.vdlicense"), ("All files", "*.*")])
        if not path:
            return
        st = edition.install(path, config_dir=ci.CONFIG_DIR)
        if not st.professional:
            messagebox.showerror("Install License", f"Not installed: {st.reason}", parent=win)
            return
        ci.license_status = st
        refresh()
        messagebox.showinfo("Install License", f"{st.summary()}. Professional plugins start the next time "
                            "VisualDeck starts.", parent=win)

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(14, 0))
    ttk.Button(btns, text="Install License File…", command=install).pack(side="left")
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")
    win.bind("<Escape>", lambda e: win.destroy())
    refresh()
    win._vd = {"head": head, "info": info, "refresh": refresh}
    return win


# -- Cue Settings › Actions -------------------------------------------------------------------
def action_label(mgr, action):
    """How a cue action reads in lists: its label, or its kind when its plugin is not running."""
    entry = mgr.cue_actions.get(action.get("kind")) if mgr is not None else None
    if entry is None:
        return f"{action.get('kind')} (its plugin is not running)"
    shown = [f"{f['label']} {action['params'].get(f['key'])}" for f in entry["fields"]
             if f["type"] != "password" and action.get("params", {}).get(f["key"]) not in (None, "")]
    return entry["label"] + (f": {', '.join(shown)}" if shown else "")


def actions_summary(mgr, actions):
    if not actions:
        return "none"
    return "; ".join(action_label(mgr, a) for a in actions)


def open_cue_actions(ci, parent, actions, on_done):
    """Edit a cue's actions (a list of {"kind", "params"}); on_done(new list) when OK is pressed."""
    mgr = ci.plugin_manager
    actions = [dict(a, params=dict(a.get("params") or {})) for a in actions]
    win = tk.Toplevel(parent)
    win.title("Cue Actions")
    win.configure(bg=T.SURFACE)
    win.transient(parent)
    body = ttk.Frame(win, padding=12)
    body.pack(fill="both", expand=True)
    ttk.Label(body, wraplength=440, justify="left",
              text="Actions run, in this order, when the cue starts (GO, a click, a follow or a remote). "
                   "They run beside the output and never hold it up.").pack(anchor="w")
    lst = tk.Listbox(body, height=6, width=60, bg=T.RAISED, fg=T.TEXT, highlightthickness=0,
                     selectbackground=T.ACCENT, activestyle="none")
    lst.pack(fill="both", expand=True, pady=(8, 6))
    kinds = sorted((e["label"], k) for k, e in (mgr.cue_actions.items() if mgr is not None else []))
    add_row = ttk.Frame(body)
    add_row.pack(fill="x")
    kind_var = tk.StringVar(value=kinds[0][0] if kinds else "")
    combo = ttk.Combobox(add_row, textvariable=kind_var, values=[k[0] for k in kinds], state="readonly", width=30)
    combo.pack(side="left")
    note = ttk.Label(body, foreground=T.MUTED, wraplength=440, justify="left",
                     text="" if kinds else "No plugin that adds cue actions is running (Window › Plugins).")
    note.pack(anchor="w", pady=(6, 0))

    def refresh(sel=None):
        lst.delete(0, "end")
        for a in actions:
            lst.insert("end", action_label(mgr, a))
        if sel is not None and 0 <= sel < len(actions):
            lst.selection_set(sel)

    def current():
        s = lst.curselection()
        return s[0] if s else None

    def edit_params(i, after=None):
        entry = mgr.cue_actions.get(actions[i]["kind"]) if mgr is not None else None
        if entry is None or not entry["fields"]:
            if after:
                after()
            return
        dlg = tk.Toplevel(win)
        dlg.title(entry["label"])
        dlg.configure(bg=T.SURFACE)
        dlg.transient(win)
        fr = ttk.Frame(dlg, padding=12)
        fr.pack(fill="both", expand=True)
        form = FieldsForm(fr, entry["fields"], actions[i]["params"])
        form.frame.pack(fill="x")
        if entry["help"]:
            ttk.Label(fr, text=entry["help"], foreground=T.MUTED, wraplength=360).pack(anchor="w", pady=(8, 0))

        def ok(_e=None):
            try:
                actions[i]["params"] = form.values()
            except ValueError as e:
                messagebox.showerror(entry["label"], str(e), parent=dlg)
                return
            dlg.destroy()
            refresh(i)
            if after:
                after()
        b = ttk.Frame(fr)
        b.pack(fill="x", pady=(10, 0))
        ttk.Button(b, text="Cancel", command=dlg.destroy).pack(side="right")
        ttk.Button(b, text="OK", command=ok).pack(side="right", padx=(0, 6))
        dlg.bind("<Return>", ok)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        win._vd["param_dialog"] = (dlg, form, ok)

    def add():
        label = kind_var.get()
        kind = next((k for lbl, k in kinds if lbl == label), None)
        if kind is None:
            return
        entry = mgr.cue_actions[kind]
        actions.append({"kind": kind, "params": {f["key"]: f["default"] for f in entry["fields"]
                                                 if f["default"] is not None}})
        refresh(len(actions) - 1)
        edit_params(len(actions) - 1)

    def remove():
        i = current()
        if i is not None:
            del actions[i]
            refresh(min(i, len(actions) - 1))

    def move(d):
        i = current()
        if i is not None and 0 <= i + d < len(actions):
            actions[i], actions[i + d] = actions[i + d], actions[i]
            refresh(i + d)

    def done(_e=None):
        on_done(actions)
        win.destroy()

    ttk.Button(add_row, text="Add", command=add, state="normal" if kinds else "disabled").pack(side="left",
                                                                                                padx=(6, 0))
    ttk.Button(add_row, text="Edit…", command=lambda: current() is not None and edit_params(current())).pack(
        side="left", padx=(6, 0))
    ttk.Button(add_row, text="Remove", command=remove).pack(side="left", padx=(6, 0))
    ttk.Button(add_row, text="▲", width=3, command=lambda: move(-1)).pack(side="left", padx=(6, 0))
    ttk.Button(add_row, text="▼", width=3, command=lambda: move(1)).pack(side="left", padx=(2, 0))
    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(12, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="OK", command=done).pack(side="right", padx=(0, 6))
    win.bind("<Escape>", lambda e: win.destroy())
    lst.bind("<Double-Button-1>", lambda e: current() is not None and edit_params(current()))
    refresh(0 if actions else None)
    win._vd = {"actions": actions, "kind_var": kind_var, "add": add, "remove": remove, "move": move,
               "done": done, "list": lst}
    return win


# -- Window › Video Outputs… ----------------------------------------------------------------
def _output_dialog(ci, parent, cfg, on_ok):
    """Add or edit one video output (cfg: a video_outputs.clean() entry, or None for a new one)."""
    import video_outputs
    mgr = ci.plugin_manager
    kinds = sorted((e["label"], k) for k, e in (mgr.outputs.items() if mgr is not None else []))
    if cfg is None and not kinds:
        messagebox.showinfo("Video Outputs", "No plugin that adds a video output is running (Window › "
                            "Plugins).", parent=parent)
        return None
    cfg = dict(cfg or {"id": video_outputs.new_id(ci.video_outputs_cfg), "kind": kinds[0][1], "name": kinds[0][0],
                       "display": 0, "size": None, "fps": None, "enabled": True, "settings": {}})
    win = tk.Toplevel(parent)
    win.title("Video Output")
    win.configure(bg=T.SURFACE)
    win.transient(parent)
    body = ttk.Frame(win, padding=12)
    body.pack(fill="both", expand=True)
    grid = ttk.Frame(body)
    grid.pack(fill="x")
    name_var = tk.StringVar(value=cfg["name"])
    label_of = {k: lbl for lbl, k in kinds}
    kind_var = tk.StringVar(value=label_of.get(cfg["kind"], cfg["kind"]))
    n_disp = len(getattr(ci.re, "monitors", None) or []) if ci.re else 0
    disp_choices = [f"Display {i}" for i in range(max(n_disp, cfg["display"] + 1))]
    disp_var = tk.StringVar(value=f"Display {cfg['display']}")
    size_var = tk.StringVar(value="" if not cfg["size"] else f"{cfg['size'][0]}x{cfg['size'][1]}")
    fps_var = tk.StringVar(value="" if not cfg["fps"] else f"{cfg['fps']:g}")
    rows = (("Name", ttk.Entry(grid, textvariable=name_var, width=30)),
            ("Send with", ttk.Combobox(grid, textvariable=kind_var, values=[k[0] for k in kinds], state="readonly",
                                       width=28)),
            ("Picture of", ttk.Combobox(grid, textvariable=disp_var, values=disp_choices, state="readonly",
                                        width=28)),
            ("Size", ttk.Entry(grid, textvariable=size_var, width=14)),
            ("Frames per second", ttk.Entry(grid, textvariable=fps_var, width=8)))
    for i, (text, w) in enumerate(rows):
        ttk.Label(grid, text=text).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=2)
        w.grid(row=i, column=1, sticky="w", pady=2)
    ttk.Label(grid, text="blank: the display's own, or e.g. 1920x1080", foreground=T.MUTED).grid(
        row=3, column=2, sticky="w", padx=(6, 0))
    ttk.Label(grid, text="blank: every frame drawn", foreground=T.MUTED).grid(row=4, column=2, sticky="w",
                                                                               padx=(6, 0))
    fields_box = ttk.LabelFrame(body, text="Settings", padding=8)
    fields_box.pack(fill="x", pady=(10, 0))
    state = {"form": None, "kind": None}

    def show_fields(*_):
        kind = next((k for lbl, k in kinds if lbl == kind_var.get()), cfg["kind"])
        if kind == state["kind"]:
            return
        state["kind"] = kind
        for child in fields_box.winfo_children():
            child.destroy()
        entry = mgr.outputs.get(kind) if mgr is not None else None
        if entry is None:
            ttk.Label(fields_box, text="Its plugin is not running.", foreground=T.MUTED).pack(anchor="w")
            state["form"] = None
            return
        if entry["help"]:
            ttk.Label(fields_box, text=entry["help"], foreground=T.MUTED, wraplength=380,
                      justify="left").pack(anchor="w", pady=(0, 6))
        state["form"] = FieldsForm(fields_box, entry["fields"], cfg["settings"] if kind == cfg["kind"] else {})
        state["form"].frame.pack(fill="x")
    kind_var.trace_add("write", show_fields)
    show_fields()

    def ok(_e=None):
        try:
            size = None
            if size_var.get().strip():
                w, h = (int(v) for v in size_var.get().lower().replace("×", "x").split("x"))
                if not (16 <= w <= 8192 and 16 <= h <= 8192):
                    raise ValueError
                size = [w, h]
        except ValueError:
            messagebox.showerror("Video Output", "Size as width x height, e.g. 1920x1080", parent=win)
            return
        try:
            fps = float(fps_var.get()) if fps_var.get().strip() else None
            if fps is not None and not 1 <= fps <= 240:
                raise ValueError
        except ValueError:
            messagebox.showerror("Video Output", "Frames per second: a number from 1 to 240, or blank",
                                 parent=win)
            return
        try:
            settings = state["form"].values() if state["form"] is not None else cfg["settings"]
        except ValueError as e:
            messagebox.showerror("Video Output", str(e), parent=win)
            return
        new = dict(cfg, name=name_var.get().strip() or kind_var.get(), kind=state["kind"],
                   display=int(disp_var.get().split()[-1]), size=size, fps=fps, settings=settings)
        win.destroy()
        on_ok(new)

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(12, 0))
    ttk.Button(btns, text="Cancel", command=win.destroy).pack(side="right")
    ttk.Button(btns, text="OK", command=ok).pack(side="right", padx=(0, 6))
    win.bind("<Escape>", lambda e: win.destroy())
    win._vd = {"name": name_var, "kind": kind_var, "display": disp_var, "size": size_var, "fps": fps_var,
               "state": state, "ok": ok}
    return win


def open_video_outputs_window(ci):
    import video_outputs
    existing = getattr(ci, "_vout_win", None)
    if existing is not None:
        try:
            if existing.winfo_exists():
                existing.lift()
                return existing
        except tk.TclError:
            pass
    win = tk.Toplevel(ci.root)
    ci._vout_win = win
    win.title("Video Outputs")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=14)
    body.pack(fill="both", expand=True)
    ttk.Label(body, wraplength=600, justify="left",
              text="Send a display's picture to other programs and devices (NDI, Spout and others, through "
                   "plugins). The display must be in use by the output. Changes apply at once.").pack(anchor="w")
    cols = ("name", "with", "of", "status")
    tree = ttk.Treeview(body, columns=cols, show="headings", height=6, selectmode="browse")
    for c, text, w in (("name", "Name", 160), ("with", "Sent with", 150), ("of", "Picture of", 140),
                       ("status", "Status", 220)):
        tree.heading(c, text=text)
        tree.column(c, width=w, stretch=(c == "status"))
    tree.pack(fill="both", expand=True, pady=(10, 6))

    def kind_label(kind):
        e = ci.plugin_manager.outputs.get(kind) if ci.plugin_manager is not None else None
        return e["label"] if e else f"{kind} (not running)"

    def status_of(cfg, statuses):
        if not cfg["enabled"]:
            return "Off"
        s = statuses.get(cfg["id"])
        if s is None:
            return "Not running (its plugin is off)"
        if s["state"] == "sending":
            text = f"Sending {s['size'][0]}x{s['size'][1]}, {s['fps']:.0f} fps" if s["size"] else "Sending"
            return text + (f", {s['detail']}" if s.get("detail") else "")
        if s["state"] == "error":
            return f"Error: {s['error']}"
        return "Waiting for the display's picture"

    def refresh(keep=True):
        sel = tree.selection()
        statuses = {oid: r.status() for oid, r in ci._video_outputs.runners.items()}
        tree.delete(*tree.get_children())
        for c in ci.video_outputs_cfg:
            of = f"Display {c['display']}" + (f", {c['size'][0]}x{c['size'][1]}" if c["size"] else "")
            tree.insert("", "end", iid=c["id"], values=(c["name"], kind_label(c["kind"]), of,
                                                        status_of(c, statuses)))
        if keep and sel and tree.exists(sel[0]):
            tree.selection_set(sel[0])

    def tick():
        if win.winfo_exists():
            refresh()
            win.after(1000, tick)

    def save(cfgs):
        ci.video_outputs_cfg = video_outputs.clean(cfgs)
        ci._save_config()
        ci._apply_video_outputs()
        refresh()

    def selected():
        sel = tree.selection()
        return next((c for c in ci.video_outputs_cfg if sel and c["id"] == sel[0]), None)

    def add():
        _output_dialog(ci, win, None, lambda new: save(ci.video_outputs_cfg + [new]))

    def edit():
        c = selected()
        if c is not None:
            _output_dialog(ci, win, c, lambda new: save([new if x["id"] == c["id"] else x
                                                         for x in ci.video_outputs_cfg]))

    def remove():
        c = selected()
        if c is not None:
            save([x for x in ci.video_outputs_cfg if x["id"] != c["id"]])

    def toggle():
        c = selected()
        if c is not None:
            save([dict(x, enabled=not x["enabled"]) if x["id"] == c["id"] else x for x in ci.video_outputs_cfg])

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(8, 0))
    ttk.Button(btns, text="Add…", command=add).pack(side="left")
    ttk.Button(btns, text="Edit…", command=edit).pack(side="left", padx=(6, 0))
    ttk.Button(btns, text="Turn On/Off", command=toggle).pack(side="left", padx=(6, 0))
    ttk.Button(btns, text="Remove", command=remove).pack(side="left", padx=(6, 0))
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")
    ci._help_link(btns, "Video outputs", bg=None).pack(side="right", padx=(0, 8))
    tree.bind("<Double-Button-1>", lambda e: edit())
    win.bind("<Escape>", lambda e: win.destroy())
    refresh(False)
    win.after(1000, tick)
    win._vd = {"tree": tree, "add": add, "edit": edit, "remove": remove, "toggle": toggle, "save": save,
               "refresh": refresh}
    return win


# -- Window › Backup… -----------------------------------------------------------------------
def open_backup_window(ci):
    import backup as backup_mod
    existing = getattr(ci, "_backup_win", None)
    if existing is not None:
        try:
            if existing.winfo_exists():
                existing.lift()
                return existing
        except tk.TclError:
            pass
    win = tk.Toplevel(ci.root)
    ci._backup_win = win
    win.title("Backup")
    win.configure(bg=T.SURFACE)
    win.transient(ci.root)
    body = ttk.Frame(win, padding=14)
    body.pack(fill="both", expand=True)
    ttk.Label(body, wraplength=460, justify="left",
              text="A second computer with the same show follows this one cue for cue. If the main computer "
                   "fails, switch the video to the backup and press Take Over (Ctrl+Shift+T) on it.").pack(anchor="w")
    role_var = tk.StringVar(value=ci.backup_role)
    for value, text in (("off", "Off"), ("main", "This is the main computer"),
                        ("backup", "This is the backup computer")):
        ttk.Radiobutton(body, text=text, value=value, variable=role_var).pack(anchor="w", pady=1)
    grid = ttk.Frame(body)
    grid.pack(fill="x", pady=(8, 0))
    peer_var = tk.StringVar(value=ci.backup_peer)
    port_var = tk.StringVar(value=str(ci.backup_port))
    peer_label = ttk.Label(grid)
    peer_label.grid(row=0, column=0, sticky="w", padx=(0, 8))
    ttk.Entry(grid, textvariable=peer_var, width=22).grid(row=0, column=1, sticky="w")
    ttk.Label(grid, text="Port (UDP)").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(4, 0))
    ttk.Entry(grid, textvariable=port_var, width=8).grid(row=1, column=1, sticky="w", pady=(4, 0))
    status = ttk.Label(body, wraplength=460, justify="left")
    status.pack(anchor="w", pady=(10, 0))

    def relabel(*_):
        peer_label.config(text="The backup computer's address" if role_var.get() == "main" else
                          "The main computer's address (blank: the first one heard)")
    role_var.trace_add("write", relabel)
    relabel()

    def apply():
        try:
            port = int(port_var.get())
            if not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            messagebox.showerror("Backup", "The port must be a number from 1 to 65535.", parent=win)
            return False
        if role_var.get() == "main" and not peer_var.get().strip():
            messagebox.showerror("Backup", "Type the backup computer's address (for example 192.168.1.21).",
                                 parent=win)
            return False
        ci.backup_role, ci.backup_peer, ci.backup_port = role_var.get(), peer_var.get().strip(), port
        ci._save_config()
        ci._restart_backup()
        return True

    def tick():
        if win.winfo_exists():
            status.config(text="Now: " + ci._backup_status())
            win.after(500, tick)

    btns = ttk.Frame(body)
    btns.pack(fill="x", pady=(12, 0))
    ttk.Button(btns, text="Apply", command=apply).pack(side="left")
    ttk.Button(btns, text="Take Over", command=ci._take_over).pack(side="left", padx=(12, 0))
    ttk.Button(btns, text="Follow Main Again", command=ci._follow_main_again).pack(side="left", padx=(6, 0))
    ttk.Button(btns, text="Close", command=win.destroy).pack(side="right")
    win.bind("<Escape>", lambda e: win.destroy())
    tick()
    win._vd = {"role": role_var, "peer": peer_var, "port": port_var, "apply": apply, "status": status}
    _ = backup_mod
    return win
