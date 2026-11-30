# SPDX-License-Identifier: MPL-2.0
"""The tempo (tempo.py): taps, MIDI clock, Ableton Link through Carabiner, and the show's use of it."""
import socket
import threading
import time

import pytest

import midi_remote
import remote_control
import tempo as T
from test_cue_activation import ci, commands  # noqa: F401


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def test_taps_set_the_tempo_and_put_the_beat_on_them():
    c = Clock()
    tp = T.Tempo(clock=c)
    for i in range(5):
        c.t = 100.0 + i * 0.5
        tp.tap()
    assert tp.bpm == pytest.approx(120.0)
    assert tp.beat() == round(tp.beat()) and tp.phase() == pytest.approx(0.0)
    c.t += 0.25
    assert tp.phase() == pytest.approx(0.5)
    c.t += 10.0                                         # a long gap: the next taps count afresh
    tp.tap()
    c.t += 0.4
    tp.tap()
    assert tp.bpm == pytest.approx(150.0)
    assert tp.set_bpm(500) and tp.bpm == T.MAX_BPM
    assert not tp.set_bpm("fast")


def test_next_beat_and_bar():
    c = Clock(0.0)
    tp = T.Tempo(bpm=120, clock=c)                      # beat 0 at t=0, a beat every 0.5 s
    c.t = 0.6
    assert tp.next_time(0) == 0.6
    assert tp.next_time(1) == pytest.approx(1.0)
    assert tp.next_time(4) == pytest.approx(2.0)
    c.t = 2.0
    assert tp.next_time(4) == pytest.approx(4.0)        # on a bar: the next one
    tp.midi(0xFC)                                       # stopped: at once
    assert tp.next_time(4) == 2.0 and not tp.running


def test_midi_clock():
    c = Clock(10.0)
    tp = T.Tempo(clock=c)
    tp.midi(0xFA)                                       # Start
    for i in range(1, 49):                              # two beats at 100 BPM: a clock every 25 ms
        c.t = 10.0 + i * 0.025
        tp.midi(0xF8)
    assert tp.bpm == pytest.approx(100.0)
    assert tp.beat() == pytest.approx(2.0)
    tp.midi(0xFC)
    c.t += 5
    assert tp.beat() == pytest.approx(2.0)              # held while stopped
    tp.midi(0xFB)
    c.t += 0.6
    assert tp.beat() == pytest.approx(3.0)


def test_midi_remote_feeds_the_clock_to_the_tempo():
    tp = T.Tempo()
    got = []
    r = midi_remote.MidiRemote(lambda c, a: got.append(c), tempo=tp)
    r._on_message(([0xFA], 0.0))
    for _ in range(30):
        r._on_message(([0xF8], 0.0))
    assert got == [] and tp._midi_count == 30


def test_carabiner_status_lines():
    st = T.parse_carabiner("status { :peers 2 :bpm 128.500000 :start 73743731220 :beat 597.737570 }")
    assert st == {"peers": 2.0, "bpm": 128.5, "start": 73743731220.0, "beat": 597.73757}
    assert T.parse_carabiner("status { :peers 1 :bpm 120 :start 1 :beat 2 :playing true }")["playing"] is True
    assert T.parse_carabiner("bad-bpm") is None and T.parse_carabiner("status { :peers 1 }") is None


def test_carabiner_client_against_a_stand_in():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    asked = []

    def serve():
        conn, _ = srv.accept()
        with conn:
            conn.sendall(b"status { :peers 1 :bpm 128.000000 :start 5 :beat 16.000000 }\n")
            conn.settimeout(3)
            try:
                asked.append(conn.recv(100))
            except OSError:
                pass
            time.sleep(0.3)
    threading.Thread(target=serve, daemon=True).start()
    tp = T.Tempo()
    cl = T.CarabinerClient(tp, port)
    cl.start()
    deadline = time.time() + 3
    while time.time() < deadline and tp.peers is None:
        time.sleep(0.02)
    cl.stop()
    srv.close()
    assert tp.bpm == 128.0 and tp.peers == 1 and 16.0 <= tp.beat() < 17.0
    assert asked and asked[0].startswith(b"status")


def test_remote_commands():
    assert remote_control.parse("/visualdeck/tap", []) == ("tap", None)
    assert remote_control.parse("/visualdeck/bpm", [128]) == ("bpm", 128.0)
    assert remote_control.parse("/visualdeck/bpm", ["90.5"]) == ("bpm", 90.5)
    assert remote_control.parse("/visualdeck/bpm", [900]) is None and remote_control.parse("/visualdeck/bpm", []) is None


def test_the_show_keeps_its_tempo_and_taps_follow_the_source(ci, tmp_path):  # noqa: F811
    ci.tempo_bpm_var = None
    assert ci._set_tempo(98) and ci.tempo.bpm == 98.0
    ci.launch_quantize = "bar"
    data = ci._build_save_data(str(tmp_path / "s.vjdeck"))
    assert data["tempo"] == {"bpm": 98.0, "launch": "bar"}
    ci.tempo_source = "midi"
    assert ci._tap_tempo() is None and not ci._set_tempo(140) and ci.tempo.bpm == 98.0
    assert ci._tempo_text().startswith("MIDI clock")
    ci.tempo_source = "link"
    assert ci._tempo_text() == "Link: Carabiner not found"
