# SPDX-License-Identifier: MPL-2.0
"""Start VisualDeck when the user signs in (Preferences › Startup), for
unattended installations that must come back by themselves after a reboot or
a power cut.

The entry is the user's own, so no administrator rights are needed:

- Windows: a value under HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\
  CurrentVersion\\Run (the list Task Manager › Startup apps shows);
- Linux: ~/.config/autostart/visualdeck.desktop (XDG autostart);
- macOS: ~/Library/LaunchAgents/org.visualdeck.VisualDeck.plist (RunAtLoad).

The command carries --autostart, so VisualDeck knows nobody may be there to
answer a question (control_interface: started_at_sign_in). Signing in to the
computer without a password is the operating system's setting, not VisualDeck's.
"""
import os
import plistlib
import subprocess
import sys

FLAG = "--autostart"
NAME = "VisualDeck"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
DESKTOP_FILE = "visualdeck.desktop"
AGENT_LABEL = "org.visualdeck.VisualDeck"


def _platform(platform=None):
    p = platform or sys.platform
    if p.startswith("win"):
        return "windows"
    if p == "darwin":
        return "macos"
    return "linux"


def command(frozen=None, executable=None, platform=None):
    """The command line (a list) that starts this copy of VisualDeck at sign-in."""
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    exe = executable or sys.executable
    if frozen:
        return [exe, FLAG]
    if _platform(platform) == "windows":
        # pythonw.exe: no console window next to the show
        head, tail = os.path.split(exe)
        if tail.lower() == "python.exe" and os.path.exists(os.path.join(head, "pythonw.exe")):
            exe = os.path.join(head, "pythonw.exe")
    return [exe, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py"), FLAG]


def label(platform=None):
    """The words for the setting on this system."""
    return {"windows": "Start VisualDeck when you sign in to Windows",
            "macos": "Start VisualDeck when you log in to this Mac",
            "linux": "Start VisualDeck when you log in"}[_platform(platform)]


# -- Linux: XDG autostart ------------------------------------------------------------
_EXEC_RESERVED = set(' \t\n"\'\\><~|&;$*?#()`')


def _exec_quote(arg):
    """One argument of a .desktop Exec line (Desktop Entry Specification: quote
    an argument with reserved characters, escape " ` $ and backslash inside the
    quotes, and the backslash once more for the string-value rule; % is %%)."""
    arg = arg.replace("%", "%%")
    if not any(ch in _EXEC_RESERVED for ch in arg):
        return arg
    inner = "".join("\\" + ch if ch in '"`$\\' else ch for ch in arg)
    return '"' + inner.replace("\\", "\\\\") + '"'


def _desktop_path(home):
    base = os.environ.get("XDG_CONFIG_HOME") if home is None else None
    base = base or os.path.join(home or os.path.expanduser("~"), ".config")
    return os.path.join(base, "autostart", DESKTOP_FILE)


def _desktop_text(cmd):
    return ("[Desktop Entry]\n"
            "Type=Application\n"
            f"Name={NAME}\n"
            "Comment=Video cues for live shows (started at log-in by VisualDeck's Preferences)\n"
            f"Exec={' '.join(_exec_quote(a) for a in cmd)}\n"
            "Terminal=false\n"
            "X-GNOME-Autostart-enabled=true\n")


# -- macOS: a LaunchAgent --------------------------------------------------------------
def _agent_path(home):
    return os.path.join(home or os.path.expanduser("~"), "Library", "LaunchAgents", AGENT_LABEL + ".plist")


# -- Windows: the Run key ----------------------------------------------------------------
def _winreg(reg):
    if reg is not None:
        return reg
    import winreg  # noqa: PLC0415 - Windows only
    return winreg


def is_enabled(platform=None, home=None, reg=None):
    """True if VisualDeck is set to start at sign-in (any copy of it)."""
    kind = _platform(platform)
    try:
        if kind == "windows":
            wr = _winreg(reg)
            with wr.OpenKey(wr.HKEY_CURRENT_USER, RUN_KEY, 0, wr.KEY_READ) as key:
                value, _ = wr.QueryValueEx(key, NAME)
                return bool(value)
        if kind == "macos":
            return os.path.exists(_agent_path(home))
        return os.path.exists(_desktop_path(home))
    except OSError:
        return False


def set_enabled(on, cmd=None, platform=None, home=None, reg=None):
    """Add (with this copy's command) or remove the sign-in entry.
    Returns (ok, message); the message is for the log and an error box."""
    kind = _platform(platform)
    cmd = cmd or command(platform=platform)
    try:
        if kind == "windows":
            wr = _winreg(reg)
            with wr.CreateKeyEx(wr.HKEY_CURRENT_USER, RUN_KEY, 0, wr.KEY_SET_VALUE) as key:
                if on:
                    wr.SetValueEx(key, NAME, 0, wr.REG_SZ, subprocess.list2cmdline(cmd))
                else:
                    try:
                        wr.DeleteValue(key, NAME)
                    except FileNotFoundError:
                        pass
            where = "HKCU\\" + RUN_KEY
        else:
            path = _agent_path(home) if kind == "macos" else _desktop_path(home)
            where = path
            if on:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + ".tmp"
                if kind == "macos":
                    with open(tmp, "wb") as f:
                        plistlib.dump({"Label": AGENT_LABEL, "ProgramArguments": list(cmd),
                                       "RunAtLoad": True, "ProcessType": "Interactive"}, f)
                else:
                    with open(tmp, "w", encoding="utf-8") as f:
                        f.write(_desktop_text(cmd))
                os.replace(tmp, path)
            else:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
    except OSError as e:
        return False, f"Could not {'add' if on else 'remove'} the sign-in entry: {e}"
    return True, (f"Starts at sign-in: {' '.join(cmd)} ({where})" if on else f"No longer starts at sign-in ({where})")
