# SPDX-License-Identifier: MPL-2.0
"""Professional license files: signing, checking, installing (edition.py, tools/vd_license.py)."""
import datetime
import json
import os
import subprocess
import sys

import ed25519
import edition

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRET = bytes(range(32))
KEYS = {"t1": ed25519.public_key(SECRET)}
DAY = datetime.date(2026, 12, 1)


def lic(**extra):
    return edition.make({"id": "VD-T-1", "licensee": "Example Theater", "issued": "2026-11-28", **extra},
                        SECRET, "t1")


def test_a_signed_license_is_professional():
    st = edition.check(lic(), keys=KEYS, today=DAY, release_date="2026-11-21")
    assert st.professional and st.licensee == "Example Theater"
    assert st.summary() == "Professional edition, licensed to Example Theater"
    assert all(st.allows(f) for f in edition.FEATURES)


def test_changed_or_foreign_licenses_are_community():
    data = lic()
    data["license"]["licensee"] = "Someone Else"                     # edited after signing
    st = edition.check(data, keys=KEYS, today=DAY)
    assert not st.professional and "signature does not match" in st.reason
    other = edition.make({"id": "X", "licensee": "A"}, bytes(32), "t1")   # another private key, same id
    assert not edition.check(other, keys=KEYS, today=DAY).professional
    assert "key this copy" in edition.check(lic(), keys={}, today=DAY).reason
    assert not edition.check({"hello": 1}, keys=KEYS).professional
    assert not edition.check("not even a dict", keys=KEYS).professional
    bad_sig = lic()
    bad_sig["signature"] = "not base64!!"
    assert not edition.check(bad_sig, keys=KEYS, today=DAY).professional


def test_expiry_updates_and_features():
    assert not edition.check(lic(expires="2026-11-30"), keys=KEYS, today=DAY).professional
    assert edition.check(lic(expires="2026-12-01"), keys=KEYS, today=DAY).professional   # the last day counts
    st = edition.check(lic(updates_until="2026-11-01"), keys=KEYS, today=DAY, release_date="2026-11-21")
    assert not st.professional and "versions released up to 2026-11-01" in st.reason
    assert edition.check(lic(updates_until="2027-11-01"), keys=KEYS, today=DAY,
                         release_date="2026-11-21").professional
    st = edition.check(lic(features=["timeline"]), keys=KEYS, today=DAY)
    assert st.allows("timeline") and not st.allows("backup_takeover")
    assert not edition.check(lic(features="timeline"), keys=KEYS, today=DAY).professional
    assert not edition.check(lic(expires="next week"), keys=KEYS, today=DAY).professional


def test_community_status_allows_nothing():
    st = edition.Status()
    assert not st.professional and not st.allows("timeline") and st.summary() == "Community edition"


def test_install_copies_only_a_valid_license(tmp_path):
    good, bad = tmp_path / "good.vdlicense", tmp_path / "bad.vdlicense"
    good.write_text(json.dumps(lic()))
    data = lic()
    data["license"]["seats"] = 99
    bad.write_text(json.dumps(data))
    cfg = tmp_path / "cfg"
    st = edition.install(str(bad), config_dir=str(cfg), keys=KEYS, today=DAY)
    assert not st.professional and not os.path.exists(edition.default_path(str(cfg)))
    st = edition.install(str(good), config_dir=str(cfg), keys=KEYS, today=DAY)
    assert st.professional and os.path.exists(edition.default_path(str(cfg)))
    assert edition.load(edition.default_path(str(cfg)), keys=KEYS, today=DAY).professional
    assert edition.remove(str(cfg)) and not edition.load(edition.default_path(str(cfg)), keys=KEYS).professional
    assert not edition.install(str(tmp_path / "missing.vdlicense"), config_dir=str(cfg), keys=KEYS).professional


def test_shipped_keys_are_well_formed():
    import license_keys
    for kid, key in license_keys.public_keys().items():
        assert len(key) == 32 and kid


def test_license_tool_end_to_end(tmp_path):
    tool = os.path.join(ROOT, "tools", "vd_license.py")
    key = tmp_path / "k.vdkey"
    out = subprocess.run([sys.executable, tool, "keygen", "--out", str(key), "--id", "t9"],
                         capture_output=True, text=True, check=True).stdout
    assert '"t9": "' in out
    assert subprocess.run([sys.executable, tool, "keygen", "--out", str(key)], capture_output=True).returncode != 0
    lic_file = tmp_path / "x.vdlicense"
    subprocess.run([sys.executable, tool, "issue", "--key", str(key), "--licensee", "Théâtre Exemple",
                    "--id", "VD-1", "--features", "timeline", "--updates-until", "2030-01-01",
                    "--out", str(lic_file)], capture_output=True, text=True, check=True)
    r = subprocess.run([sys.executable, tool, "check", str(lic_file), "--key-file", str(key)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "Professional edition, licensed to Théâtre Exemple" in r.stdout
    r = subprocess.run([sys.executable, tool, "check", str(lic_file)], capture_output=True, text=True)
    assert r.returncode == 1                                          # not signed by a shipped key
    r = subprocess.run([sys.executable, tool, "issue", "--key", str(key), "--licensee", "A", "--id", "2",
                        "--features", "flying", "--out", str(tmp_path / "y.vdlicense")], capture_output=True, text=True)
    assert r.returncode != 0 and "unknown features" in r.stderr
