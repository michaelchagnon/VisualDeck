# SPDX-License-Identifier: MPL-2.0
"""PJLink (class 1) projector control for VisualDeck (plugin API 1.0).

PJLink is the projector makers' standard for control over TCP port 4352: power
(POWR), A/V mute or shutter (AVMT), input (INPT) and status queries. A
projector with a PJLink password answers "PJLINK 1 <random>" and expects
MD5(random + password) in front of the first command.

Settings: the projectors by name (Main=192.168.1.50, Side=192.168.1.51:4352)
and their password. Cue actions: Projector power, Projector shutter,
Projector input. Window › Plugin Tools › Projectors… shows their state.
"""
import hashlib
import socket
import threading

PORT = 4352
TIMEOUT = 4.0
ERRORS = {"ERR1": "the projector does not know this command", "ERR2": "the projector refused this value",
          "ERR3": "the projector cannot do it now (warming up, cooling down or off)",
          "ERR4": "the projector reports a fault", "ERRA": "wrong PJLink password"}
POWER_STATE = {"0": "standby", "1": "on", "2": "cooling down", "3": "warming up"}
MUTE_STATE = {"10": "open", "11": "picture muted", "21": "sound muted", "30": "open", "31": "closed"}


class PJLinkError(Exception):
    pass


def parse_projectors(text):
    """{name: (host, port)} from "Main=192.168.1.50, Side=10.0.0.5:4353" (a bare address names itself)."""
    out = {}
    for part in str(text or "").replace(";", ",").replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, addr = part.partition("=") if "=" in part else (part, "", part)
        name, addr = name.strip(), addr.strip()
        host, _, port = addr.rpartition(":") if addr.count(":") == 1 else (addr, "", "")
        try:
            out[name or host] = (host or addr, int(port) if port else PORT)
        except ValueError:
            raise PJLinkError(f"bad port in {part!r}") from None
    return out


def send(host, port, commands, password="", timeout=TIMEOUT):
    """Send PJLink class 1 commands (e.g. ["POWR 1"], or ["POWR ?"]) on one connection.
    Returns the answers (the text after '='); raises PJLinkError."""
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except OSError as e:
        raise PJLinkError(f"cannot reach {host}:{port} ({e})") from None
    with sock:
        sock.settimeout(timeout)
        pending = bytearray()

        def line():
            """One answer: PJLink ends each with a carriage return (CR, no line feed)."""
            while b"\r" not in pending:
                data = sock.recv(256)
                if not data:
                    raise PJLinkError(f"{host} closed the connection")
                pending.extend(data)
                if len(pending) > 1024:
                    raise PJLinkError(f"{host} sent no end of line")
            end = pending.index(b"\r")
            text = bytes(pending[:end]).strip(b"\n").decode("ascii", "replace")
            del pending[:end + 1]
            return text
        try:
            hello = line()
            if not hello.startswith("PJLINK "):
                raise PJLinkError(f"{host} does not speak PJLink ({hello[:40]!r})")
            prefix = ""
            if hello.startswith("PJLINK 1"):
                if not password:
                    raise PJLinkError(f"{host} needs its PJLink password (plugin settings)")
                prefix = hashlib.md5((hello.split()[2] + password).encode()).hexdigest()
            elif hello.startswith("PJLINK ERRA"):
                raise PJLinkError(ERRORS["ERRA"])
            answers = []
            for cmd in commands:
                sock.sendall(f"{prefix}%1{cmd}\r".encode("ascii"))
                prefix = ""                         # only in front of the first command
                ans = line()
                if ans.startswith("PJLINK ERRA"):
                    raise PJLinkError(ERRORS["ERRA"])
                head, _, value = ans.partition("=")
                if not head.startswith("%1" + cmd[:4]):
                    raise PJLinkError(f"unexpected answer {ans[:40]!r}")
                if value in ERRORS:
                    raise PJLinkError(f"{cmd[:4]}: {ERRORS[value]}")
                answers.append(value)
            return answers
        except socket.timeout:
            raise PJLinkError(f"{host} did not answer in {timeout:g} s") from None
        except OSError as e:
            raise PJLinkError(f"{host}: {e}") from None


def status(host, port, password=""):
    """{'power', 'shutter', 'input', 'lamp hours', 'errors', 'name'} of a projector."""
    powr, avmt, inpt, lamp, erst, name = send(host, port, ["POWR ?", "AVMT ?", "INPT ?", "LAMP ?", "ERST ?",
                                                           "NAME ?"], password)
    return {"power": POWER_STATE.get(powr, powr), "shutter": MUTE_STATE.get(avmt, avmt), "input": inpt,
            "lamp hours": lamp.split()[0] if lamp else "", "errors": erst, "name": name}


def register(api):
    api.declare_settings([
        {"key": "projectors", "label": "Projectors", "type": "text", "default": "",
         "help": "Name=address, separated by commas: Main=192.168.1.50, Side=192.168.1.51 (add :port if not 4352)."},
        {"key": "password", "label": "PJLink password", "type": "password", "default": "",
         "help": "Only for projectors with PJLink authentication on; the same for all of them."}])

    def targets(name):
        projs = parse_projectors(api.settings()["projectors"])
        if name not in projs and name not in ("", "All") and ("." in name or ":" in name):
            return [(name, next(iter(parse_projectors(name).values())))]       # an address typed in the cue
        if not projs:
            raise PJLinkError("no projectors set (Window \u203a Plugins \u203a PJLink \u203a Settings)")
        if name in ("", "All"):
            return list(projs.items())
        if name in projs:
            return [(name, projs[name])]
        raise PJLinkError(f"no projector called {name!r} in the settings ({', '.join(projs)})")

    def run(command):
        def act(params, context):
            pw = api.settings()["password"]
            failures = []
            for name, (host, port) in targets(str(params.get("projector") or "")):
                cmd = command(params)
                try:
                    send(host, port, [cmd], pw)
                    api.log.info(f"PJLink {name}: {cmd}")
                except PJLinkError as e:
                    failures.append(f"{name}: {e}")
            if failures:
                raise PJLinkError("; ".join(failures))
        return act

    projector_field = {"key": "projector", "label": "Projector", "type": "text", "default": "All",
                       "help": "A name from the plugin's settings, an address, or All."}
    api.add_cue_action("power", run(lambda p: "POWR 1" if p.get("state") == "On" else "POWR 0"),
                       label="Projector power", fields=[projector_field, {
                           "key": "state", "label": "Power", "type": "choice", "choices": ["On", "Off"],
                           "default": "On"}],
                       help="Projectors take 30 s or more to warm up and to cool down.")
    api.add_cue_action("shutter", run(lambda p: {"Closed": "AVMT 31", "Open": "AVMT 30", "Picture muted": "AVMT 11",
                                                 "Picture unmuted": "AVMT 10"}[p.get("state", "Open")]),
                       label="Projector shutter", fields=[projector_field, {
                           "key": "state", "label": "Shutter", "type": "choice",
                           "choices": ["Closed", "Open", "Picture muted", "Picture unmuted"], "default": "Closed"}],
                       help="Closed mutes picture and sound (AVMT 31); many projectors close a mechanical "
                            "shutter.")
    api.add_cue_action("input", run(lambda p: f"INPT {int(p.get('input', 31))}"),
                       label="Projector input", fields=[projector_field, {
                           "key": "input", "label": "Input (PJLink number)", "type": "int", "default": 31,
                           "help": "11-19 RGB, 21-29 video, 31-39 digital (31 is usually HDMI 1), 41-49 storage, "
                                   "51-59 network."}])

    def projectors_window():
        app = api.app
        lines = {}

        def check():
            for name, (host, port) in parse_projectors(api.settings()["projectors"]).items():
                try:
                    st = status(host, port, api.settings()["password"])
                    lines[name] = (f"{name} ({host}): power {st['power']}, shutter {st['shutter']}, input "
                                   f"{st['input']}, lamp {st['lamp hours']} h"
                                   + (f", errors {st['errors']}" if st["errors"].strip("0") else ""))
                except PJLinkError as e:
                    lines[name] = f"{name} ({host}): {e}"
            if app is not None:
                app.run_on_ui(show)
        threading.Thread(target=check, daemon=True, name="PJLinkCheck").start()

        def show():
            from tkinter import messagebox
            messagebox.showinfo("Projectors", "\n".join(lines.values()) or "No projectors set (Window › "
                                "Plugins › PJLink › Settings).")
    api.add_menu_item("Projectors (PJLink)…", projectors_window)
