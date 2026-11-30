# SPDX-License-Identifier: MPL-2.0
"""A backup machine (Window › Backup): a second computer runs the same show and
follows the main one cue for cue, so that if the main one fails, its picture is
already there: switch the video router (or the projectors' inputs) to the
backup and press Take Over (Ctrl+Shift+T) there. Automatic takeover is a
Professional plugin (it uses the main_lost event and PluginApp.take_over).

The main computer sends its state over UDP (port 47900 by default) to the
backup's address about ten times a second and at once when a cue starts or the
output goes black: {"v": 1, "seq", "show" (file name), "hash" (of the show
file), "col", "act" (the cue start's number), "black", "elapsed" (seconds since
the cue started), "number", "name"}. The backup acts when "act" or "black"
changes: the same cue with the cue's own transition, or Start From when it
joins a cue that has been running for a while. It accepts state only from the
main computer's address when one is set.
"""
from __future__ import annotations

import hashlib
import json
import logging
import socket
import threading
import time

log = logging.getLogger("visualdeck.backup")

PORT = 47900
VERSION = 1
SEND_PERIOD = 0.1            # seconds between state packets
LOST_AFTER = 2.0             # seconds without a packet before the main computer counts as lost
JOIN_AFTER = 1.0             # a cue running longer than this when the backup joins: Start From


def show_hash(path):
    """A short hash of a show file's contents ('' if it cannot be read)."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except (OSError, TypeError):
        return ""


def decide(last, state, joined):
    """What a following backup does with `state` (the main's), given the `last` state it acted
    on (None at first). Returns ("blackout",), ("cue", col), ("start_from", col, seconds) or None.
    `joined`: this is the first state since the backup started following."""
    if not isinstance(state, dict) or state.get("v") != VERSION:
        return None
    if state.get("black"):
        if last is None or not last.get("black"):
            return ("blackout",)
        return None
    col, act = state.get("col"), state.get("act")
    if not isinstance(col, int) or col < 0:
        return None
    if last is not None and not last.get("black") and last.get("act") == act and last.get("col") == col:
        return None
    elapsed = state.get("elapsed") or 0.0
    if (joined or last is None) and elapsed > JOIN_AFTER:
        return ("start_from", col, float(elapsed))
    return ("cue", col)


class Sender:
    """The main computer's side: state packets to the backup."""

    def __init__(self, host, port=PORT):
        self.target = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self.sent = 0
        self.error = None

    def send(self, state):
        self.seq += 1
        data = json.dumps(dict(state, v=VERSION, seq=self.seq), separators=(",", ":")).encode()
        try:
            self.sock.sendto(data, self.target)
            self.sent += 1
            self.error = None
        except OSError as e:
            self.error = str(e)

    def close(self):
        self.sock.close()


class Listener(threading.Thread):
    """The backup's side: receives state packets on its own thread; the newest is
    taken by the UI thread (take()). Packets from other addresses than `main`
    (when set) are ignored."""

    def __init__(self, port=PORT, main=None, host="0.0.0.0"):
        super().__init__(daemon=True, name="BackupListener")
        self.main = main or None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, int(port)))
        self.sock.settimeout(0.5)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._newest = None
        self.heard_at = None          # monotonic time of the newest accepted packet
        self.heard_from = None
        self.received = 0
        self.ignored = 0

    def run(self):
        while not self._stop.is_set():
            try:
                data, addr = self.sock.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if self.main and addr[0] != self.main:
                self.ignored += 1
                continue
            try:
                state = json.loads(data.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self.ignored += 1
                continue
            if not isinstance(state, dict) or state.get("v") != VERSION:
                self.ignored += 1
                continue
            with self._lock:
                if self._newest is None or state.get("seq", 0) >= self._newest.get("seq", 0) \
                        or state.get("seq", 0) < 10:              # the main restarted: its count began again
                    self._newest = state
                self.heard_at = time.monotonic()
                self.heard_from = addr[0]
                self.received += 1

    def take(self):
        """The newest state not taken yet, or None."""
        with self._lock:
            s, self._newest = self._newest, None
            return s

    def silent_for(self, now=None):
        """Seconds since the last packet (None if never heard)."""
        if self.heard_at is None:
            return None
        return (time.monotonic() if now is None else now) - self.heard_at

    def stop(self):
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
