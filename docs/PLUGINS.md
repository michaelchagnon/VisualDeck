# Writing a VisualDeck plugin

Plugin API **1.1** (VisualDeck 1.1; 1.0 plugins load unchanged). The code is `src/plugins.py`; an example
that uses most of it is `docs/examples/plugins/moving_bars/`.

A plugin runs inside VisualDeck with VisualDeck's own rights. Users install it
from a `.zip` (Window › Plugins › Install from .zip…) or by copying its folder
into `~/.visualdeck/plugins/`. Plugins that ship with VisualDeck are in the
`plugins` folder of the installation (of the source tree when running from
source). Plugins load once, when VisualDeck starts.

## The folder

```
my_plugin/
  plugin.json
  my_plugin.py        (or a package folder with __init__.py)
```

`plugin.json`:

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | 2–64 lowercase letters, digits, `.`, `-`, `_`. Reverse-DNS style is a good idea: `org.example.pjlink`. |
| `name` | yes | Shown in Window › Plugins. |
| `version` | yes | Your version, shown to users. |
| `api` | yes | The plugin API you wrote it for: `"1.0"` or `"1.1"`. A VisualDeck with API 1.y loads plugins written for 1.x with x ≤ y; API 2 will not. |
| `entry` | yes | The `.py` file (or package folder) to import, inside the plugin's folder. |
| `description`, `author`, `license` | no | Shown in Window › Plugins. |
| `platforms` | no | e.g. `["win32"]`; on other systems the plugin is listed but not loaded. |
| `edition` | no | `"professional"`: loads only with a Professional license (`src/edition.py`). |
| `feature` | no | With `edition`: the license feature it needs (`backup_takeover`, `multi_machine_sync`, `timeline`, `remote_management`). |

The module has `register(api)`, called once at start on the UI thread. If it
raises, everything it had added is removed again and the plugin is shown with
the error. Keep `register` quick: start threads and network connections in a
control's `start()` (below), not at import.

## What `api` offers

```python
api.version          # "1.1"
api.plugin_id        # your id
api.folder           # your plugin's folder
api.log              # a logger: lines go to VisualDeck's log as visualdeck.plugin.<id>
api.edition          # edition.Status: .professional, .allows(feature), .licensee
api.app              # commands and state of the running app (below)
```

### Settings

```python
api.declare_settings([
    {"key": "host", "label": "Projector address", "type": "text", "default": "192.168.0.50"},
    {"key": "port", "label": "Port", "type": "int", "default": 4352},
    {"key": "password", "label": "Password", "type": "password", "default": ""},
    {"key": "input", "label": "Input", "type": "choice", "choices": ["HDMI 1", "HDMI 2"], "default": "HDMI 1"},
])
api.settings()       # {"host": "192.168.0.50", "port": 4352, ...}, typed, defaults filled in
```

Types: `text`, `password`, `int`, `float`, `bool`, `choice`. Users edit them in
Window › Plugins › Settings…; they are saved for that computer. Read
`api.settings()` when you need the values (they can change while running).

### Live sources

```python
class MySource:
    pixel_format = "rgba"            # "rgb", "rgba", "bgr" or "bgra"
    fps = None                       # set it when known (shown in Output Health)

    def __init__(self, url): ...     # e.g. "ndi://STUDIO (Camera 1)"
    def open(self): ...              # connect; may block; raise if it cannot
    def read(self):                  # the next frame, numpy uint8 (h, w, 3 or 4), or None
        ...
    def close(self): ...

api.add_source("myproto", MySource, label="My protocol",
               discover=lambda: [("myproto://cam1", "Camera 1")])
```

A layer's media can then be `myproto://…` (Insert › Add Live Source…). The
source runs on its own thread, one per URL however many cues use it.
`read()` may block for a short while (up to about 100 ms) waiting for a frame;
return `None` when there is none yet. If `open()` or `read()` raises,
VisualDeck shows the last picture, reports the error in Output Health and
opens the source again after 0.5 s, then up to every 5 s. A scheme that
VisualDeck or another plugin already uses cannot be taken.

### Cue actions

```python
def shutter(params, context):        # on a worker thread, in the cue's order
    ...                              # context: {"col", "position", "number", "name"} of the cue

api.add_cue_action("shutter", shutter, label="Projector shutter",
                   fields=[{"key": "state", "label": "Shutter", "type": "choice",
                            "choices": ["closed", "open"], "default": "open"}])
```

Users add them in Cue Settings › Actions. They run when the cue starts (GO, a
click on the cue, a follow, a remote, Start From), never when a show is opened
or VisualDeck starts. A show keeps the actions of plugins that are not
installed (they are skipped, with a line in the log).

### Video outputs

```python
class MyOutput:
    def open(self, width, height, fps): ...
    def send(self, frame, timestamp): ...   # numpy uint8 (h, w, 4) RGBA, top row first
    def close(self): ...
    def status_text(self): ...              # optional: a few words for the status (e.g. "reference locked")

api.add_output("send", lambda settings: MyOutput(settings), label="My output", fields=[...])
```

Users add outputs in Window › Video Outputs (which display, size, frames per
second, and your fields). `send` runs on the output's own thread with the
newest picture; a still picture is sent again once a second. If `open` or
`send` raises, the output is closed, reported, and opened again after 1 s,
then up to every 5 s. A new display size closes and opens the output again.

### Controls, events, menu items, effects

```python
api.add_control("listener", start=lambda: ..., stop=lambda: ...)   # once the output is ready / at exit
api.on("cue", lambda col, position, number, name: ...)   # a cue started (position 1 = first;
                                                 # number: its Cue Settings number or None)
api.on("blackout", lambda: ...)                  # the output went black
api.on("go", lambda: ...)                        # GO was pressed (before it acts)
api.on("show_opened", lambda path: ...)
api.on("show_saved", lambda path: ...)
api.on("shutdown", lambda: ...)
api.on("main_lost", lambda silent: ...)          # a backup machine stopped hearing the main one
api.on("main_back", lambda: ...)
api.on("took_over", lambda: ...)                 # the backup took over (Take Over, or api.app.take_over())
api.add_menu_item("My tool…", callback)          # Window › Plugin Tools
api.add_effects_folder("effects")                # ISF .fs files offered like the built-in effects
```

Events and menu callbacks run on the UI thread: return quickly, and do slow
work on your own thread.

### Driving VisualDeck: `api.app`

```python
api.app.go(); api.app.back(); api.app.blackout(); api.app.update_output()
api.app.cue("12.5")              # by Cue Settings number (or name), like OSC /visualdeck/cue
api.app.cue_at(3)                # by position, 1 = first
api.app.start_from("12", 30.0)   # Start From
api.app.status()                 # the browser remote's status dict (live cue, next cue, cues, clock)
api.app.show_path                # the open show's file, or None
api.app.run_on_ui(fn, *args)     # run fn on the UI thread soon
api.app.take_over()              # a backup machine stops following the main one (Window › Backup)
api.app.backup_role              # "off", "main" or "backup"
# API 1.1:
api.app.cues()                   # [{number (position), name, cue_number, has_media, notes, timecode}]
api.app.start_from_at(3, 12.5)   # Start From by position
api.app.set_cue_timecode(3, "01:00:12:00")   # a cue's Timecode (None clears it); saved with the show
api.app.feed_timecode((1, 0, 12, 0, 1))      # a timecode the show follows like MTC or LTC (h, m, s, f, rate
                                             # code 0=24 1=25 3=30); a new tuple each frame, None stops
api.app.health()                 # {"level": "ok" | "warn" | "error" | "none", "reasons": [...]}
```

Data that belongs to a show (API 1.1) is kept in the show file:

```python
api.show_data()                  # this plugin's data in the open show ({} if none)
api.set_show_data({"length": 300, "marks": [...]})   # JSON only; marks the show changed
api.on("show_opened", lambda path: reload())         # read it again when another show opens
```

The commands can be called from any thread. They take the same path as OSC
and the browser remote, so they are ignored until the output is ready, and
Lock Editing and blind editing apply as usual.

## Errors

Every call into a plugin (register, events, sources, actions, controls, menu
items) is guarded. An exception is logged with the plugin's id, counted, and
shown in Window › Plugins and Output Health; it never stops the output.

## Python packages

In the installed VisualDeck (Windows), a plugin can import the Python standard
library modules the build includes (sockets, SSL, HTTP, JSON, XML, ctypes,
asyncio and the like), NumPy, OpenCV (`cv2`), Pillow and PyAV (`av`). Put any
other pure-Python package in the plugin's own folder and add that folder to
`sys.path` in your module before importing it. Native libraries (DLLs) can be
loaded with ctypes from the plugin's folder.

## Packaging

Zip the folder (the `plugin.json` at the top of the `.zip`, or in one folder
at its top). Installing a newer `.zip` with the same `id` replaces the old
version.

## Licensing

VisualDeck is MPL-2.0. A plugin in its own files, loaded through this API, is
a separate work: it may use any license, including a proprietary one (the
MPL's file-level copyleft covers changes to VisualDeck's own files). Libraries
a plugin uses keep their own terms (the NDI SDK, for example).
