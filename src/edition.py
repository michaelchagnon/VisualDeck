# SPDX-License-Identifier: MPL-2.0
"""Editions. VisualDeck is the Community edition (free, MPL-2.0). The
Professional edition adds plugins that are not open source; they run only
with a license file signed by the VisualDeck project.

A license file (`*.vdlicense`, JSON) holds the license and its Ed25519
signature:

    {"license": {"format": 1, "product": "VisualDeck Professional", "id": "VD-2026-0001",
                 "licensee": "Example Theater", "email": "...", "issued": "2026-12-01",
                 "updates_until": "2027-12-01", "expires": null, "seats": 2,
                 "features": null},
     "key": "vd1", "signature": "<base64 of the 64-byte signature>"}

The signature covers `canonical(license)`: the license object as JSON with
sorted keys and no spaces, in UTF-8. It is checked offline against the
public keys in license_keys.py; nothing is sent anywhere.

- `expires` (optional): the license stops working after that day (a trial or
  a subscription).
- `updates_until` (optional): the license works with VisualDeck versions
  released on or before that day (version.RELEASE_DATE): the period of
  updates and support it came with. Later versions run as Community.
- `features` (optional): only these Professional features; absent means all.

The installed license is ~/.visualdeck/license.vdlicense (Help › License…
installs one). Which plugin needs which feature is in the plugin's
plugin.json (plugins.py).
"""
from __future__ import annotations

import base64
import datetime
import json
import logging
import os
import shutil

import ed25519
import version

log = logging.getLogger("visualdeck.edition")

COMMUNITY = "Community"
PROFESSIONAL = "Professional"
FORMAT = 1
PRODUCT = "VisualDeck Professional"
FILE_NAME = "license.vdlicense"
# The Professional edition's features (owner's decision, 2026-11-28); plugins name them.
FEATURES = {
    "backup_takeover": "Automatic takeover by a backup machine",
    "multi_machine_sync": "Several machines in sync",
    "timeline": "Timeline mode",
    "remote_management": "Remote management of several show machines",
}


def canonical(lic):
    """The signed bytes of a license object."""
    return json.dumps(lic, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def make(lic, secret_key, key_id):
    """A license file's contents (dict) for `lic`, signed with `secret_key` (32 bytes).
    Used by tools/vd_license.py on the owner's computer."""
    lic = dict(lic)
    lic.setdefault("format", FORMAT)
    lic.setdefault("product", PRODUCT)
    sig = ed25519.sign(secret_key, canonical(lic))
    return {"license": lic, "key": key_id, "signature": base64.b64encode(sig).decode("ascii")}


class Status:
    """What the license on this computer allows."""

    def __init__(self, edition=COMMUNITY, reason="No license installed.", license=None, path=None):
        self.edition = edition
        self.reason = reason               # one sentence for Help › License and the log
        self.license = license or {}
        self.path = path

    @property
    def professional(self):
        return self.edition == PROFESSIONAL

    @property
    def licensee(self):
        return self.license.get("licensee") or ""

    def allows(self, feature):
        """True if the Professional feature `feature` may run."""
        if not self.professional:
            return False
        feats = self.license.get("features")
        return feats is None or feature in feats

    def summary(self):
        if self.professional:
            who = f", licensed to {self.licensee}" if self.licensee else ""
            return f"Professional edition{who}"
        return "Community edition"

    def __repr__(self):
        return f"<edition {self.edition}: {self.reason}>"


def _date(text, field):
    if text in (None, ""):
        return None
    try:
        return datetime.date.fromisoformat(str(text))
    except ValueError:
        raise ValueError(f"{field} is not a date (YYYY-MM-DD)") from None


def check(data, keys=None, today=None, release_date=None, path=None):
    """Status for a license file's parsed contents. `keys` {key id: 32-byte
    public key} defaults to license_keys.PUBLIC_KEYS. Never raises."""
    if keys is None:
        import license_keys
        keys = license_keys.public_keys()
    today = today or datetime.date.today()
    release = release_date if release_date is not None else getattr(version, "RELEASE_DATE", None)
    try:
        if not isinstance(data, dict) or not isinstance(data.get("license"), dict):
            return Status(reason="This is not a VisualDeck license file.", path=path)
        lic = data["license"]
        if lic.get("format") != FORMAT or lic.get("product") != PRODUCT:
            return Status(reason="This license is not for this version of VisualDeck Professional.",
                          license=lic, path=path)
        key = keys.get(data.get("key"))
        if key is None:
            return Status(reason="This license was signed with a key this copy of VisualDeck does not know.",
                          license=lic, path=path)
        try:
            sig = base64.b64decode(str(data.get("signature", "")), validate=True)
        except (ValueError, TypeError):
            sig = b""
        if not ed25519.verify(key, canonical(lic), sig):
            return Status(reason="The license's signature does not match: the file was changed or is not genuine.",
                          license=lic, path=path)
        expires = _date(lic.get("expires"), "expires")
        until = _date(lic.get("updates_until"), "updates_until")
        if expires is not None and today > expires:
            return Status(reason=f"The license expired on {expires.isoformat()}.", license=lic, path=path)
        rel = _date(release, "release date") if isinstance(release, str) else release
        if until is not None and rel is not None and rel > until:
            return Status(reason=f"The license covers versions released up to {until.isoformat()}; this "
                                 f"version was released on {rel.isoformat()}.", license=lic, path=path)
        feats = lic.get("features")
        if feats is not None and not (isinstance(feats, list) and all(isinstance(f, str) for f in feats)):
            return Status(reason="The license's feature list is not valid.", license=lic, path=path)
        return Status(PROFESSIONAL, reason="Valid.", license=lic, path=path)
    except ValueError as e:
        return Status(reason=f"The license is not valid: {e}.", path=path)
    except Exception as e:  # noqa: BLE001 - a bad file never stops VisualDeck
        log.exception("License check failed")
        return Status(reason=f"The license could not be checked ({type(e).__name__}).", path=path)


def default_path(config_dir=None):
    return os.path.join(config_dir or os.path.join(os.path.expanduser("~"), ".visualdeck"), FILE_NAME)


def load(path=None, keys=None, today=None, release_date=None):
    """Status of the installed license (Community when there is none)."""
    path = path or default_path()
    if not os.path.exists(path):
        return Status(path=None)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        return Status(reason=f"The license file could not be read: {e}", path=path)
    return check(data, keys=keys, today=today, release_date=release_date, path=path)


def install(src, config_dir=None, keys=None, today=None, release_date=None):
    """Check the license file `src` and, if it is valid, make it this computer's
    license (copied into the settings folder). Returns its Status; an invalid
    file is not installed."""
    status = load(src, keys=keys, today=today, release_date=release_date)
    if status.path is None:
        return Status(reason="The file does not exist.")
    if not status.professional:
        return status
    dest = default_path(config_dir)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)
    status.path = dest
    log.info(f"License installed: {status.summary()} ({status.license.get('id', '?')})")
    return status


def remove(config_dir=None):
    """Remove this computer's license (VisualDeck runs as Community again)."""
    try:
        os.remove(default_path(config_dir))
        return True
    except FileNotFoundError:
        return False
