# SPDX-License-Identifier: MPL-2.0
"""plugins/pjlink against a PJLink class 1 projector emulator (a local TCP server)."""
import hashlib
import os
import socketserver
import threading

import pytest

import plugins

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Projector(socketserver.StreamRequestHandler):
    state = {"POWR": "0", "AVMT": "30", "INPT": "31", "LAMP": "1234 1", "ERST": "000000", "NAME": "Stage left"}
    password = None
    log = []

    def handle(self):
        rnd = "498e4a67"
        self.wfile.write((f"PJLINK 1 {rnd}\r" if self.password else "PJLINK 0\r").encode())
        first = True
        while True:
            buf = b""
            while not buf.endswith(b"\r"):                 # PJLink: CR only, as projectors send it
                ch = self.rfile.read(1)
                if not ch:
                    return
                buf += ch
            text = buf.decode().rstrip("\r")
            if first and self.password:
                digest = hashlib.md5((rnd + self.password).encode()).hexdigest()
                if not text.startswith(digest):
                    self.wfile.write(b"PJLINK ERRA\r")
                    return
                text = text[len(digest):]
            first = False
            cmd, _, arg = text[2:].partition(" ")
            Projector.log.append(text)
            if arg == "?":
                self.wfile.write(f"%1{cmd}={self.state.get(cmd, 'ERR1')}\r".encode())
            elif cmd == "INPT" and arg not in ("11", "31", "32"):
                self.wfile.write(b"%1INPT=ERR2\r")
            elif cmd in ("POWR", "AVMT", "INPT"):
                self.state[cmd] = arg
                self.wfile.write(f"%1{cmd}=OK\r".encode())
            else:
                self.wfile.write(f"%1{cmd}=ERR1\r".encode())


@pytest.fixture
def projector():
    Projector.password, Projector.log = None, []
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Projector)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def pj():
    mgr = plugins.PluginManager(dirs=[os.path.join(ROOT, "plugins")], saved_settings={}).load_all()
    p = mgr.plugins["org.visualdeck.pjlink"]
    assert p.state == "loaded", p.message
    return p.module, mgr


def test_parse_projectors(pj):
    mod, _ = pj
    assert mod.parse_projectors("Main=192.168.1.50, Side=10.0.0.5:4353; 10.0.0.9") == {
        "Main": ("192.168.1.50", 4352), "Side": ("10.0.0.5", 4353), "10.0.0.9": ("10.0.0.9", 4352)}
    with pytest.raises(mod.PJLinkError):
        mod.parse_projectors("A=1.2.3.4:x")


def test_commands_and_status(pj, projector):
    mod, _ = pj
    assert mod.send("127.0.0.1", projector, ["POWR 1", "AVMT 31"]) == ["OK", "OK"]
    st = mod.status("127.0.0.1", projector)
    assert st["power"] == "on" and st["shutter"] == "closed" and st["lamp hours"] == "1234" and st["name"] == "Stage left"
    with pytest.raises(mod.PJLinkError, match="refused this value"):
        mod.send("127.0.0.1", projector, ["INPT 99"])


def test_password(pj, projector):
    mod, _ = pj
    Projector.password = "secret"
    assert mod.send("127.0.0.1", projector, ["POWR 0"], password="secret") == ["OK"]
    with pytest.raises(mod.PJLinkError, match="wrong PJLink password"):
        mod.send("127.0.0.1", projector, ["POWR 1"], password="nope")
    with pytest.raises(mod.PJLinkError, match="needs its PJLink password"):
        mod.send("127.0.0.1", projector, ["POWR 1"])


def test_unreachable(pj):
    mod, _ = pj
    with pytest.raises(mod.PJLinkError, match="cannot reach"):
        mod.send("127.0.0.1", 1, ["POWR 1"], timeout=1)


def test_cue_actions_by_name_and_all(pj, projector):
    mod, mgr = pj
    mgr.saved_settings["org.visualdeck.pjlink"] = {"projectors": f"Main=127.0.0.1:{projector}, "
                                                                f"Side=127.0.0.1:{projector}"}
    shutter = mgr.cue_actions["org.visualdeck.pjlink:shutter"]["run"]
    power = mgr.cue_actions["org.visualdeck.pjlink:power"]["run"]
    inp = mgr.cue_actions["org.visualdeck.pjlink:input"]["run"]
    shutter({"projector": "Main", "state": "Closed"}, {})
    power({"projector": "All", "state": "On"}, {})
    inp({"projector": f"127.0.0.1:{projector}", "input": 32}, {})
    assert Projector.log == ["%1AVMT 31", "%1POWR 1", "%1POWR 1", "%1INPT 32"]
    with pytest.raises(mod.PJLinkError, match="no projector called"):
        shutter({"projector": "Nowhere", "state": "Open"}, {})
    mgr.saved_settings["org.visualdeck.pjlink"] = {"projectors": "Main=127.0.0.1:1"}
    with pytest.raises(mod.PJLinkError, match="Main: cannot reach"):
        power({"projector": "All", "state": "Off"}, {})
