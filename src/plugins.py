# SPDX-License-Identifier: MPL-2.0
"""Plugins: extensions of VisualDeck in their own folders (plugin API 1.x).

A plugin is a folder with a `plugin.json` and a Python module:

    plugin.json
        {"id": "org.example.hello",     lowercase letters, digits, ".", "-" and "_"
         "name": "Hello",
         "version": "1.0.0",
         "api": "1.0",                  the plugin API it was written for
         "entry": "hello.py",           a .py file, or a folder with __init__.py
         "description": "...", "author": "...", "license": "MPL-2.0",
         "platforms": ["win32", "linux", "darwin"],   optional; default all
         "edition": "professional",     optional: needs a Professional license
         "feature": "timeline"}         with "edition": the license feature it needs

    hello.py
        def register(api):              called once at start, on the UI thread
            api.add_source("hello", HelloSource, label="Hello pattern")

Folders searched, later ones winning for the same id: `plugins` next to the
program (plugins shipped with VisualDeck), then ~/.visualdeck/plugins (the
user's). Plugins are loaded once at start; enabling, disabling and installing
take effect at the next start. A plugin runs inside VisualDeck with the same
rights as VisualDeck itself: install only plugins from people you trust.

API versions: a plugin written for API "1.x" loads in a VisualDeck whose API
is 1.y with y >= x. API 2 would be a break, and 1.x plugins would not load.

What a plugin can add (PluginAPI): ISF effect folders, live video sources
(by URL scheme, e.g. ndi://), video outputs (frames of the output sent
elsewhere), cue actions (run when a cue starts), control protocols (start,
stop, run commands), items in Window › Plugins, and handlers for events
(cue, blackout, show opened/saved, GO, shutdown). Every call into a plugin is
guarded: an exception is logged, counted and shown in Window › Plugins and
Output Health; it never stops the output.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
import zipfile

log = logging.getLogger("visualdeck.plugins")

API_VERSION = (1, 1)
API_TEXT = f"{API_VERSION[0]}.{API_VERSION[1]}"
MANIFEST = "plugin.json"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]{1,30}$")
EVENTS = ("cue", "blackout", "go", "show_opened", "show_saved", "shutdown", "main_lost", "main_back", "took_over")
FIELD_TYPES = ("text", "int", "float", "bool", "choice", "password")
MAX_ERRORS_KEPT = 20

# The running app's PluginManager (set by control_interface at start), for the
# render thread's live sources and live_source.probe. None when there is none.
ACTIVE = None


def builtin_dir():
    """`plugins` of the program: in the Windows build's contents folder (frozen;
    PyInstaller's sys._MEIPASS, else next to the .exe) or the source tree."""
    if getattr(sys, "frozen", False):
        return os.path.join(getattr(sys, "_MEIPASS", None) or os.path.dirname(sys.executable), "plugins")
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugins")


def user_dir(config_dir=None):
    return os.path.join(config_dir or os.path.join(os.path.expanduser("~"), ".visualdeck"), "plugins")


class PluginError(Exception):
    pass


def parse_api(text):
    m = re.fullmatch(r"(\d+)\.(\d+)", str(text or ""))
    if not m:
        raise PluginError(f"\"api\" must look like \"{API_TEXT}\"")
    return int(m.group(1)), int(m.group(2))


def api_compatible(wanted):
    return wanted[0] == API_VERSION[0] and wanted[1] <= API_VERSION[1]


def clean_fields(fields):
    """A settings schema: [{key, label, type, default, choices?, help?}] (checked)."""
    out = []
    for f in fields or ():
        if not isinstance(f, dict) or not f.get("key") or f.get("type", "text") not in FIELD_TYPES:
            raise PluginError(f"bad settings field {f!r}")
        g = {"key": str(f["key"]), "label": str(f.get("label") or f["key"]), "type": f.get("type", "text"),
             "default": f.get("default"), "help": str(f.get("help") or "")}
        if g["type"] == "choice":
            g["choices"] = [str(c) for c in f.get("choices") or ()]
            if not g["choices"]:
                raise PluginError(f"field {g['key']!r}: a choice needs choices")
        out.append(g)
    return out


def coerce(field, value):
    """A settings value as its field's type (or the default when it is not one)."""
    t = field["type"]
    try:
        if t == "bool":
            return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
        if t == "int":
            return int(value)
        if t == "float":
            return float(value)
        if t == "choice":
            return value if value in field["choices"] else (field["default"] if field["default"] in field["choices"]
                                                            else field["choices"][0])
        return "" if value is None else str(value)
    except (TypeError, ValueError):
        return field["default"]


def read_manifest(folder):
    """The checked plugin.json of `folder` (dict); raises PluginError."""
    path = os.path.join(folder, MANIFEST)
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
    except OSError as e:
        raise PluginError(f"cannot read {MANIFEST}: {e}") from None
    except ValueError as e:
        raise PluginError(f"{MANIFEST} is not valid JSON: {e}") from None
    if not isinstance(m, dict):
        raise PluginError(f"{MANIFEST} must be a JSON object")
    pid = str(m.get("id", ""))
    if not _ID_RE.match(pid):
        raise PluginError("\"id\" must be 2-64 lowercase letters, digits, '.', '-' or '_'")
    for key in ("name", "version", "entry"):
        if not isinstance(m.get(key), str) or not m[key].strip():
            raise PluginError(f"\"{key}\" is missing")
    m["api_tuple"] = parse_api(m.get("api"))
    entry = os.path.normpath(os.path.join(folder, m["entry"]))
    if os.path.commonpath([os.path.abspath(entry), os.path.abspath(folder)]) != os.path.abspath(folder):
        raise PluginError("\"entry\" must be inside the plugin's folder")
    m["entry_path"] = entry
    m["edition"] = str(m.get("edition") or "community").lower()
    if m["edition"] not in ("community", "professional"):
        raise PluginError("\"edition\" must be \"community\" or \"professional\"")
    plats = m.get("platforms")
    if plats is not None and not (isinstance(plats, list) and all(isinstance(p, str) for p in plats)):
        raise PluginError("\"platforms\" must be a list of names (win32, linux, darwin)")
    m["folder"] = folder
    return m


class Plugin:
    """One plugin found in a plugin folder, and what happened to it."""

    def __init__(self, folder, manifest=None, error=None):
        self.folder = folder
        self.manifest = manifest or {}
        self.id = self.manifest.get("id") or os.path.basename(folder)
        self.name = self.manifest.get("name") or os.path.basename(folder)
        self.version = self.manifest.get("version") or "?"
        self.state = "error" if error else "found"   # found|loaded|disabled|error|incompatible|unlicensed|other platform
        self.message = error or ""
        self.module = None
        self.errors = []          # [(time, where, message)] at run time
        self.error_count = 0
        self.settings_fields = []
        self.contributions = []   # ["source ndi", "output NDI", ...]

    @property
    def professional(self):
        return self.manifest.get("edition") == "professional"

    def record_error(self, where, exc):
        self.error_count += 1
        msg = f"{type(exc).__name__}: {exc}"[:300]
        self.errors.append((time.time(), where, msg))
        del self.errors[:-MAX_ERRORS_KEPT]
        return msg

    def status_text(self):
        if self.state == "loaded":
            text = "Running"
            if self.error_count:
                text += f", {self.error_count} error{'s' if self.error_count != 1 else ''}"
            return text
        return {"disabled": "Off", "found": "Not loaded"}.get(self.state, self.message or self.state)


class Source:
    """What a live-source plugin's factory returns (duck-typed; subclassing is optional).

    open() connects (may block; it runs on the source's own thread), read()
    returns the next frame as a numpy array (height, width, 3 or 4), uint8,
    in `pixel_format` ("rgb", "rgba", "bgr" or "bgra"), or None when there is
    no new frame yet (then VisualDeck waits briefly and asks again); raising
    means the signal was lost (VisualDeck reconnects). close() disconnects.
    `fps` may be set when known."""
    pixel_format = "rgba"
    fps = None

    def open(self):
        pass

    def read(self):
        raise NotImplementedError

    def close(self):
        pass


class Output:
    """What a video-output plugin's factory returns. open(width, height, fps)
    before the first frame; send(frame, timestamp) for each output frame (a
    numpy array (height, width, 4), uint8, RGBA, top row first; called on the
    output's own thread, never the render thread); close() at the end."""

    def open(self, width, height, fps):
        pass

    def send(self, frame, timestamp):
        raise NotImplementedError

    def close(self):
        pass


class PluginAPI:
    """What `register(api)` receives. Everything a plugin adds is recorded on its Plugin."""

    def __init__(self, manager, plugin):
        self._m = manager
        self._p = plugin
        self.version = API_TEXT
        self.plugin_id = plugin.id
        self.log = logging.getLogger(f"visualdeck.plugin.{plugin.id}")
        self.folder = plugin.folder

    # -- facts -----------------------------------------------------------------------
    @property
    def edition(self):
        return self._m.edition

    @property
    def app(self):
        """Commands and state of the running app (AppFacade); None in tests without one."""
        return self._m.app

    # -- data saved with the show (API 1.1) --------------------------------------------------
    def show_data(self):
        """This plugin's own data saved in the open show ({} if none, or without an app)."""
        app = self._m.app
        return app.show_data(self._p.id) if app is not None and hasattr(app, "show_data") else {}

    def set_show_data(self, data):
        """Keep `data` (JSON: dicts, lists, text, numbers) in the open show; saved with it."""
        app = self._m.app
        if app is not None and hasattr(app, "set_show_data"):
            app.set_show_data(self._p.id, data)

    # -- settings ----------------------------------------------------------------------
    def declare_settings(self, fields):
        """The plugin's own settings (Window › Plugins › Settings…): a list of
        {key, label, type (text|int|float|bool|choice|password), default, choices, help}."""
        self._p.settings_fields = clean_fields(fields)

    def settings(self):
        """{key: value} of the plugin's settings (defaults for those never set)."""
        saved = self._m.saved_settings.get(self._p.id, {})
        return {f["key"]: coerce(f, saved.get(f["key"], f["default"])) for f in self._p.settings_fields}

    # -- contributions -----------------------------------------------------------------
    def add_effects_folder(self, path):
        """A folder of ISF effects (.fs) offered like the built-in ones."""
        path = os.path.join(self.folder, path) if not os.path.isabs(path) else path
        self._m.effects_folders.append(path)
        self._p.contributions.append(f"effects {os.path.basename(path)}")

    def add_source(self, scheme, factory, label, discover=None, help=""):
        """Live sources at `scheme://...`: factory(url) -> Source. discover()
        -> [(url, name)] lists what can be chosen now (Add Live Source)."""
        scheme = str(scheme).lower()
        if not _SCHEME_RE.match(scheme):
            raise PluginError(f"bad scheme {scheme!r}")
        if scheme in self._m.sources or scheme in self._m.reserved_schemes:
            raise PluginError(f"the scheme {scheme}:// is already taken")
        self._m.sources[scheme] = {"plugin": self._p, "factory": factory, "label": str(label),
                                   "discover": discover, "help": str(help)}
        self._p.contributions.append(f"source {scheme}://")

    def add_output(self, kind, factory, label, fields=(), help=""):
        """A video output: factory(settings dict) -> Output, with its settings fields."""
        kind = f"{self._p.id}:{kind}"
        self._m.outputs[kind] = {"plugin": self._p, "factory": factory, "label": str(label),
                                 "fields": clean_fields(fields), "help": str(help)}
        self._p.contributions.append(f"output {label}")

    def add_cue_action(self, kind, run, label, fields=(), help=""):
        """An action a cue can run when it starts (Cue Settings › Actions):
        run(params dict, context dict) on a worker thread; context has the cue's
        number and name. Long work is fine; it never holds up the output."""
        kind = f"{self._p.id}:{kind}"
        self._m.cue_actions[kind] = {"plugin": self._p, "run": run, "label": str(label),
                                     "fields": clean_fields(fields), "help": str(help)}
        self._p.contributions.append(f"cue action {label}")

    def add_control(self, name, start, stop=None):
        """A control protocol: start() when VisualDeck is ready, stop() at the end.
        It drives VisualDeck through api.app (go, back, cue, ...)."""
        self._m.controls.append({"plugin": self._p, "name": str(name), "start": start, "stop": stop})
        self._p.contributions.append(f"control {name}")

    def add_menu_item(self, label, callback):
        """An item in Window › Plugins (callback() on the UI thread)."""
        self._m.menu_items.append({"plugin": self._p, "label": str(label), "callback": callback})

    def on(self, event, callback):
        """callback(**details) on the UI thread when `event` happens: cue (col, position,
        number, name), blackout, go, show_opened (path), show_saved (path), shutdown."""
        if event not in EVENTS:
            raise PluginError(f"unknown event {event!r}; known: {', '.join(EVENTS)}")
        self._m.handlers.setdefault(event, []).append((self._p, callback))


class PluginManager:
    """Finds, loads and keeps the plugins and what they add."""

    def __init__(self, dirs=None, disabled=(), saved_settings=None, edition=None, app=None,
                 reserved_schemes=()):
        if dirs is None:
            dirs = [builtin_dir(), user_dir()]
        self.dirs = list(dirs)
        self.disabled = set(disabled)
        self.saved_settings = saved_settings if saved_settings is not None else {}
        if edition is None:
            import edition as edition_mod
            edition = edition_mod.Status()
        self.edition = edition
        self.app = app
        self.reserved_schemes = set(reserved_schemes)
        self.plugins = {}           # id -> Plugin (in load order)
        self.effects_folders = []
        self.sources = {}
        self.outputs = {}
        self.cue_actions = {}
        self.controls = []
        self.menu_items = []
        self.handlers = {}
        self._lock = threading.Lock()

    # -- finding and loading -----------------------------------------------------------
    def discover(self):
        """{id: Plugin} for every plugin folder (a later folder replaces an earlier one's plugin)."""
        found = {}
        for d in self.dirs:
            try:
                names = sorted(os.listdir(d))
            except OSError:
                continue
            for n in names:
                folder = os.path.join(d, n)
                if not os.path.isdir(folder) or n.startswith((".", "_")):
                    continue
                if not os.path.exists(os.path.join(folder, MANIFEST)):
                    continue
                try:
                    p = Plugin(folder, read_manifest(folder))
                except PluginError as e:
                    p = Plugin(folder, error=str(e))
                    p.id = f"?{n}"
                found[p.id] = p
        return found

    def load_all(self):
        self.plugins = self.discover()
        for p in self.plugins.values():
            self._load(p)
        loaded = [p for p in self.plugins.values() if p.state == "loaded"]
        if self.plugins:
            log.info(f"Plugins: {len(loaded)} of {len(self.plugins)} loaded"
                     + "".join(f"; {p.name}: {p.status_text()}" for p in self.plugins.values()
                               if p.state != "loaded"))
        return self

    def _load(self, p):
        if p.state == "error":
            log.warning(f"Plugin in {p.folder}: {p.message}")
            return
        m = p.manifest
        if p.id in self.disabled:
            p.state, p.message = "disabled", "Off"
            return
        if not api_compatible(m["api_tuple"]):
            p.state = "incompatible"
            p.message = f"Written for plugin API {m['api']}; this VisualDeck has {API_TEXT}"
            log.warning(f"Plugin {p.id}: {p.message}")
            return
        plats = m.get("platforms")
        if plats and not any(sys.platform.startswith(x) for x in plats):
            p.state, p.message = "other platform", f"Only for {', '.join(plats)}"
            return
        if p.professional:
            feature = m.get("feature")
            if not (self.edition.professional and (feature is None or self.edition.allows(feature))):
                p.state = "unlicensed"
                p.message = "Needs a Professional license" + ("" if not self.edition.professional
                                                              else f" with {feature}")
                log.info(f"Plugin {p.id}: {p.message}")
                return
        before = self._snapshot()
        try:
            module = self._import(p)
            register = getattr(module, "register", None)
            if not callable(register):
                raise PluginError("its module has no register(api)")
            register(PluginAPI(self, p))
        except Exception as e:  # noqa: BLE001 - a broken plugin never stops VisualDeck
            self._rollback(p, before)
            p.state = "error"
            p.message = f"Could not load: {type(e).__name__}: {e}"[:300]
            log.error(f"Plugin {p.id}: {p.message}\n{traceback.format_exc(limit=4)}")
            return
        p.module = module
        p.state, p.message = "loaded", ""
        log.info(f"Plugin {p.id} {p.version} loaded" + (f": {', '.join(p.contributions)}" if p.contributions else ""))

    def _import(self, p):
        entry = p.manifest["entry_path"]
        name = "vd_plugin_" + re.sub(r"[^0-9a-zA-Z_]", "_", p.id)
        if os.path.isdir(entry):
            spec = importlib.util.spec_from_file_location(name, os.path.join(entry, "__init__.py"),
                                                          submodule_search_locations=[entry])
        else:
            spec = importlib.util.spec_from_file_location(name, entry)
        if spec is None or spec.loader is None:
            raise PluginError(f"cannot load {p.manifest['entry']}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return module

    def _snapshot(self):
        return (len(self.effects_folders), set(self.sources), set(self.outputs), set(self.cue_actions),
                len(self.controls), len(self.menu_items), {k: len(v) for k, v in self.handlers.items()})

    def _rollback(self, p, snap):
        """Forget what a plugin that failed to load had already added."""
        n_fx, srcs, outs, acts, n_ctl, n_menu, hand = snap
        del self.effects_folders[n_fx:]
        for reg, keep in ((self.sources, srcs), (self.outputs, outs), (self.cue_actions, acts)):
            for k in [k for k in reg if k not in keep]:
                del reg[k]
        del self.controls[n_ctl:]
        del self.menu_items[n_menu:]
        for k in list(self.handlers):
            del self.handlers[k][hand.get(k, 0):]
        p.contributions = []

    # -- calling plugins safely ---------------------------------------------------------
    def call(self, plugin, where, fn, *args, **kwargs):
        """fn(*args, **kwargs); an exception is recorded on the plugin and logged. Returns (ok, result)."""
        try:
            return True, fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            msg = plugin.record_error(where, e)
            log.error(f"Plugin {plugin.id} ({where}): {msg}")
            return False, None

    def emit(self, event, **details):
        """Tell the plugins listening for `event` (on the calling thread: the UI thread)."""
        for p, cb in list(self.handlers.get(event, ())):
            self.call(p, f"event {event}", cb, **details)

    def start_controls(self):
        for c in self.controls:
            self.call(c["plugin"], f"start {c['name']}", c["start"])

    def stop_controls(self):
        for c in self.controls:
            if c["stop"] is not None:
                self.call(c["plugin"], f"stop {c['name']}", c["stop"])

    # -- sources ---------------------------------------------------------------------------
    def source_for(self, url):
        """The registered source for a URL's scheme, or None."""
        m = re.match(r"^([A-Za-z][A-Za-z0-9+.-]*)://", str(url or ""))
        return self.sources.get(m.group(1).lower()) if m else None

    def discover_sources(self):
        """[(url, name, source label)] from every source plugin that can list what is available."""
        out = []
        for scheme, s in self.sources.items():
            if s["discover"] is None:
                continue
            ok, found = self.call(s["plugin"], f"discover {scheme}", s["discover"])
            for item in (found or []) if ok else []:
                try:
                    url, name = item
                except (TypeError, ValueError):
                    continue
                out.append((str(url), str(name), s["label"]))
        return out

    # -- health ------------------------------------------------------------------------------
    def health_line(self):
        """One line for Output Health, or None when there are no plugins."""
        if not self.plugins:
            return None
        loaded = [p for p in self.plugins.values() if p.state == "loaded"]
        bad = [p for p in self.plugins.values() if p.state in ("error",) or p.error_count]
        text = f"{len(loaded)} of {len(self.plugins)} running"
        if bad:
            text += "; " + "; ".join(f"{p.name}: {p.errors[-1][2] if p.errors else p.message}" for p in bad[:3])
        return text

    def problems(self):
        """[(plugin name, message)] for plugins that failed to load or reported errors."""
        return [(p.name, p.errors[-1][2] if p.errors else p.message) for p in self.plugins.values()
                if p.state == "error" or p.error_count]


# -- installing from a .zip ------------------------------------------------------------------
def install_zip(zip_path, dest_dir):
    """Unpack a plugin .zip (plugin.json at its top, or in one top folder) into
    dest_dir/<id>. Returns the manifest. Refuses paths that leave the folder,
    and replaces an installed plugin with the same id only after the new one
    unpacked and read correctly."""
    import shutil
    import tempfile
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if not names:
            raise PluginError("the .zip is empty")
        tops = {n.split("/", 1)[0] for n in z.namelist()}
        prefix = ""
        if MANIFEST not in names and len(tops) == 1:
            prefix = next(iter(tops)) + "/"
        if prefix + MANIFEST not in names:
            raise PluginError(f"no {MANIFEST} at the top of the .zip")
        tmp = tempfile.mkdtemp(prefix=".install-", dir=dest_dir)
        try:
            for info in z.infolist():
                if not info.filename.startswith(prefix) or info.filename.endswith("/"):
                    continue
                rel = info.filename[len(prefix):]
                target = os.path.normpath(os.path.join(tmp, rel))
                if os.path.isabs(rel) or os.path.commonpath([target, tmp]) != tmp:
                    raise PluginError(f"unsafe path in the .zip: {info.filename}")
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
            manifest = read_manifest(tmp)
            final = os.path.join(dest_dir, manifest["id"])
            if os.path.exists(final):
                old = final + ".old"
                shutil.rmtree(old, ignore_errors=True)
                os.replace(final, old)
                os.replace(tmp, final)
                shutil.rmtree(old, ignore_errors=True)
            else:
                os.replace(tmp, final)
            manifest["folder"] = final
            return manifest
        finally:
            if os.path.exists(tmp):
                shutil.rmtree(tmp, ignore_errors=True)
