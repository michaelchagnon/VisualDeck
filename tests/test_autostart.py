# SPDX-License-Identifier: MPL-2.0
"""Preferences › Startup: the sign-in entry (autostart.py) and an unattended start."""
import json
import os
import plistlib
import subprocess
import time
from types import SimpleNamespace

import pytest

import autostart
from test_control_state import Var, ci  # noqa: F401


class FakeWinreg:
    """The part of winreg that autostart.py uses, in memory."""
    HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ = "HKCU", 1, 2, 1

    def __init__(self):
        self.keys = {}

    class _Key:
        def __init__(self, values):
            self.values = values

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def OpenKey(self, root, path, reserved, access):
        if (root, path) not in self.keys:
            raise FileNotFoundError(path)
        return self._Key(self.keys[(root, path)])

    def CreateKeyEx(self, root, path, reserved, access):
        return self._Key(self.keys.setdefault((root, path), {}))

    def QueryValueEx(self, key, name):
        if name not in key.values:
            raise FileNotFoundError(name)
        return key.values[name], self.REG_SZ

    def SetValueEx(self, key, name, reserved, kind, value):
        key.values[name] = value

    def DeleteValue(self, key, name):
        if name not in key.values:
            raise FileNotFoundError(name)
        del key.values[name]


def test_command_of_the_installed_app_and_from_source(tmp_path):
    assert autostart.command(frozen=True, executable=r"C:\Program Files\VisualDeck\VisualDeck.exe") == \
        [r"C:\Program Files\VisualDeck\VisualDeck.exe", "--autostart"]
    py = tmp_path / "python.exe"
    py.write_text("")
    (tmp_path / "pythonw.exe").write_text("")
    cmd = autostart.command(frozen=False, executable=str(py), platform="win32")
    assert cmd[0] == str(tmp_path / "pythonw.exe")                    # no console window
    assert cmd[1].endswith("app.py") and os.path.exists(cmd[1]) and cmd[2] == "--autostart"
    assert autostart.command(frozen=False, executable="/usr/bin/python3", platform="linux")[0] == "/usr/bin/python3"


def test_windows_run_value_is_added_and_removed():
    reg = FakeWinreg()
    assert not autostart.is_enabled(platform="win32", reg=reg)
    exe = r"C:\Users\Show PC\AppData\Local\Programs\VisualDeck\VisualDeck.exe"
    ok, msg = autostart.set_enabled(True, cmd=[exe, "--autostart"], platform="win32", reg=reg)
    assert ok and "Run" in msg
    value = reg.keys[("HKCU", autostart.RUN_KEY)]["VisualDeck"]
    assert value == f'"{exe}" --autostart' == subprocess.list2cmdline([exe, "--autostart"])
    assert autostart.is_enabled(platform="win32", reg=reg)
    assert autostart.set_enabled(False, cmd=[exe, "--autostart"], platform="win32", reg=reg)[0]
    assert not autostart.is_enabled(platform="win32", reg=reg)
    assert autostart.set_enabled(False, cmd=[exe, "--autostart"], platform="win32", reg=reg)[0]   # already off


def test_linux_desktop_entry(tmp_path):
    cmd = ["/opt/Visual Deck/VisualDeck", "--autostart"]
    assert autostart.set_enabled(True, cmd=cmd, platform="linux", home=str(tmp_path))[0]
    path = tmp_path / ".config" / "autostart" / "visualdeck.desktop"
    text = path.read_text()
    assert 'Exec="/opt/Visual Deck/VisualDeck" --autostart\n' in text and "Type=Application\n" in text
    assert autostart.is_enabled(platform="linux", home=str(tmp_path))
    assert autostart.set_enabled(False, cmd=cmd, platform="linux", home=str(tmp_path))[0]
    assert not path.exists() and not autostart.is_enabled(platform="linux", home=str(tmp_path))


def test_desktop_exec_quoting_follows_the_spec():
    q = autostart._exec_quote
    assert q("/usr/bin/visualdeck") == "/usr/bin/visualdeck"
    assert q("/a b/$x") == '"/a b/\\\\$x"'          # \\$ in the file: a literal $ inside quotes
    assert q("/a\\b") == '"/a\\\\\\\\b"'             # four backslashes: one literal backslash
    assert q("50%") == "50%%"


def test_macos_launch_agent(tmp_path):
    cmd = ["/Applications/VisualDeck.app/Contents/MacOS/VisualDeck", "--autostart"]
    assert autostart.set_enabled(True, cmd=cmd, platform="darwin", home=str(tmp_path))[0]
    path = tmp_path / "Library" / "LaunchAgents" / "org.visualdeck.VisualDeck.plist"
    with open(path, "rb") as f:
        agent = plistlib.load(f)
    assert agent["ProgramArguments"] == cmd and agent["RunAtLoad"] is True
    assert autostart.is_enabled(platform="darwin", home=str(tmp_path))
    autostart.set_enabled(False, cmd=cmd, platform="darwin", home=str(tmp_path))
    assert not path.exists()


def test_a_write_error_is_reported_not_raised(tmp_path):
    blocker = tmp_path / ".config"
    blocker.write_text("a file where the folder should be")
    ok, msg = autostart.set_enabled(True, cmd=["x"], platform="linux", home=str(tmp_path))
    assert not ok and msg.startswith("Could not add")


def test_labels():
    assert autostart.label("win32").endswith("sign in to Windows")
    assert "Mac" in autostart.label("darwin") and autostart.label("linux").endswith("log in")


# -- the app, started at sign-in ----------------------------------------------------
def _autosave_newer_than(ci, show):
    data = json.load(open(show))
    data["autosaved_at"] = time.time() + 60
    data["autosave_of"] = show
    p = ci._autosave_path(show)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(data, f)
    return p


def test_recovery_is_not_asked_at_sign_in_and_the_autosave_stays(ci, tmp_path, monkeypatch):
    show = str(tmp_path / "foyer.vjdeck")
    ci._perform_save(show)
    p = _autosave_newer_than(ci, show)
    asked = []
    monkeypatch.setattr(ci_messagebox(), "askyesno", lambda *a, **k: asked.append(a) or False)
    ci.started_at_sign_in, ci._ui_ready = True, False
    assert ci._offer_recovery(show) is False
    assert not asked and os.path.exists(p)                 # kept for the next time the show is opened
    ci._ui_ready, ci.root = True, None                     # later, opened by hand: it is asked again
    assert ci._offer_recovery(show) is False and len(asked) == 1


def ci_messagebox():
    import control_interface
    return control_interface.messagebox


def test_presentation_starts_after_sign_in_only_when_both_are_on(ci, monkeypatch):
    started = []
    monkeypatch.setattr(ci, "_start_presentation", lambda: started.append(1))
    ci.presentation_mode_var = Var(True)
    assert ci._resume_after_sign_in() is False and not started          # started by hand: waits for GO
    ci.started_at_sign_in = True
    ci.autostart_presentation = False
    assert ci._resume_after_sign_in() is False and not started          # the machine setting is off
    ci.autostart_presentation = True
    ci.presentation_mode_var = Var(False)
    assert ci._resume_after_sign_in() is False and not started          # the show does not use it
    ci.presentation_mode_var = Var(True)
    assert ci._resume_after_sign_in() is True and started == [1]


def test_machine_setting_is_saved(ci):
    ci._load_config()
    assert ci.autostart_presentation is True
    ci.autostart_presentation = False
    ci._save_config()
    ci.autostart_presentation = None
    ci._load_config()
    assert ci.autostart_presentation is False
