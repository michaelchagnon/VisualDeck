# SPDX-License-Identifier: MPL-2.0
"""The backup machine (backup.py and ControlInterface's side of it)."""
import socket
import time

import pytest

import backup
from test_blind_editing import ci as blind_ci  # noqa: F401
from test_cue_activation import ci as _base_ci  # noqa: F401


def st(col, act, black=False, elapsed=0.1, **kw):
    return dict({"v": 1, "col": col, "act": act, "black": black, "elapsed": elapsed}, **kw)


def test_decide():
    assert backup.decide(None, st(2, 5), joined=True) == ("cue", 2)
    assert backup.decide(None, st(2, 5, elapsed=40.0), joined=True) == ("start_from", 2, 40.0)  # joins late
    assert backup.decide(st(2, 5), st(2, 5, elapsed=3.0), joined=False) is None                 # same cue start
    assert backup.decide(st(2, 5), st(2, 6, elapsed=0.05), joined=False) == ("cue", 2)          # re-triggered
    assert backup.decide(st(2, 5), st(3, 6, elapsed=5.0), joined=False) == ("cue", 3)           # not a join: GO
    assert backup.decide(st(2, 5), st(None, 5, black=True), joined=False) == ("blackout",)
    assert backup.decide(st(None, 5, black=True), st(None, 5, black=True), joined=False) is None
    assert backup.decide(st(None, 5, black=True), st(2, 6), joined=False) == ("cue", 2)
    assert backup.decide(None, {"v": 99, "col": 1}, joined=True) is None
    assert backup.decide(None, st(-1, 1), joined=True) is None


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_sender_and_listener_over_udp():
    port = free_port()
    lis = backup.Listener(port, main="127.0.0.1", host="127.0.0.1")
    lis.start()
    try:
        snd = backup.Sender("127.0.0.1", port)
        for i in range(3):
            snd.send(st(i, i))
        deadline = time.monotonic() + 3
        got = None
        while time.monotonic() < deadline:
            got = lis.take() or got
            if got and got["col"] == 2:
                break
            time.sleep(0.02)
        assert got["col"] == 2 and got["seq"] == 3 and lis.heard_from == "127.0.0.1"
        assert lis.silent_for() < 1.0 and lis.take() is None
        snd.close()
    finally:
        lis.stop()
    other = backup.Listener(free_port(), main="10.9.9.9", host="127.0.0.1")
    other.start()
    try:
        s2 = backup.Sender("127.0.0.1", other.sock.getsockname()[1])
        s2.send(st(1, 1))
        time.sleep(0.3)
        assert other.take() is None and other.ignored >= 1          # not from the main computer: ignored
        s2.close()
    finally:
        other.stop()


class FakeListener:
    def __init__(self):
        self.states, self.heard = [], time.monotonic()
        self.heard_from = "10.0.0.1"

    def take(self):
        return self.states.pop(0) if self.states else None

    def silent_for(self, now=None):
        return (now or time.monotonic()) - self.heard

    def stop(self):
        pass


def test_the_main_computer_sends_its_cue(blind_ci):
    ci = blind_ci
    sent = []
    ci._backup_sender = type("S", (), {"send": lambda self, s: sent.append(s), "close": lambda self: None,
                                       "target": ("10.0.0.2", 47900), "error": None})()
    ci._cut_to_column(1)
    ci._backup_tick(now=100.0)
    ci._backup_tick(now=100.01)                       # nothing new and not 0.1 s later: not sent
    ci._backup_tick(now=100.2)
    assert len(sent) == 2 and sent[0]["col"] == 1 and sent[0]["act"] >= 1 and not sent[0]["black"]
    act = sent[0]["act"]
    ci._cut_to_column(1)                              # the same cue again: a new start
    ci._backup_tick(now=100.21)
    assert sent[-1]["act"] == act + 1
    ci._blackout()
    ci._backup_tick(now=100.22)
    assert sent[-1]["black"] is True and sent[-1]["col"] is None
    ci._finalize_transition_from_thread(None)
    ci._initiate_transition(None, 2)                  # GO with a fade: the target cue is sent at once
    ci._backup_tick(now=100.23)
    assert sent[-1]["col"] == 2 and not sent[-1]["black"] and ci.transition_active


def test_the_backup_follows_and_takes_over(blind_ci, monkeypatch):
    ci = blind_ci
    ci.backup_role = "backup"
    lis = FakeListener()
    ci._backup_listener = lis
    done = []
    monkeypatch.setattr(ci, "_go_to_cue", lambda c: done.append(("cue", c)))
    monkeypatch.setattr(ci, "_cut_to_column_at", lambda c, t: done.append(("from", c, t)))
    monkeypatch.setattr(ci, "_blackout", lambda: done.append(("black",)))
    events = []
    ci._plugin_emit = lambda ev, **kw: events.append(ev)
    lis.states = [st(2, 7, elapsed=12.5)]
    ci._backup_tick()
    lis.states = [st(2, 7, elapsed=12.6), st(3, 8)]
    ci._backup_tick()
    ci._backup_tick()
    lis.states = [st(None, 8, black=True)]
    ci._backup_tick()
    assert done == [("from", 2, 12.5), ("cue", 3), ("black",)]
    ci.transition_active = True                       # busy: the same state is tried again later
    lis.states = [st(1, 9)]
    ci._backup_tick()
    assert len(done) == 3 and ci._backup_last["act"] == 8
    ci.transition_active = False
    lis.states = [st(1, 9)]
    ci._backup_tick()
    assert done[-1] == ("cue", 1)
    lis.heard = time.monotonic() - 5                  # the main computer goes quiet
    ci._backup_tick()
    assert events == ["main_lost"] and ci._backup_lost and "MAIN COMPUTER LOST" in ci._backup_status()
    assert ci._take_over() and not ci._take_over() and events[-1] == "took_over"
    lis.states = [st(4, 10)]
    lis.heard = time.monotonic()
    ci._backup_tick()
    assert done[-1] == ("cue", 1) and events[-1] == "main_back"   # heard again, but no longer followed
    assert ci._backup_status().startswith("IN CONTROL")
    ci._follow_main_again()
    lis.states = [st(4, 10)]
    ci._backup_tick()
    assert done[-1] == ("cue", 4)
