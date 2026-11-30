# SPDX-License-Identifier: MPL-2.0
"""Linux and macOS: SIGTERM and SIGHUP close VisualDeck without asking, keeping unsaved
changes in the autosave; SDL's own signal handlers are kept out."""
import signal
import sys

import pytest

from test_cue_activation import ci  # noqa: F401


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGTERM handling on Windows")
def test_sigterm_closes_without_asking(ci, monkeypatch):  # noqa: F811
    asked, exits, saves = [], [], []
    monkeypatch.setattr(type(ci), "_check_before_closing_project", lambda self: asked.append(1) or True)
    monkeypatch.setattr(type(ci), "_on_exit", lambda self, ask=True: exits.append(ask))
    ci._autosave_now = lambda: saves.append(1) or "/tmp/autosave/show"
    ci._on_terminate(signal.SIGTERM)
    ci._on_terminate(signal.SIGTERM)                  # a second signal while closing: nothing more
    assert exits == [False] and saves == [1] and asked == []


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGTERM handling on Windows")
def test_the_handlers_are_installed(ci, monkeypatch):  # noqa: F811
    got = {}
    monkeypatch.setattr(signal, "signal", lambda sig, h: got.setdefault(sig, h))
    later = []
    ci.root.after = lambda ms, fn: later.append(fn)
    ci._install_signal_handlers()
    assert set(got) == {signal.SIGTERM, signal.SIGHUP}
    ran = []
    ci._on_terminate = lambda signum=None: ran.append(signum)
    got[signal.SIGTERM](signal.SIGTERM, None)         # the handler only schedules the close
    assert ran == [] and len(later) == 1
    later[0]()
    assert ran == [signal.SIGTERM]


def test_sdl_keeps_its_hands_off_signals():
    src = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "src", "app.py")).read()
    assert src.index('os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")') < src.index("from control_interface")
