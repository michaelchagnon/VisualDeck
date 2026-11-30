# SPDX-License-Identifier: MPL-2.0
"""Make and check VisualDeck Professional license files (src/edition.py).

Run it on the computer that keeps the project's private key, never on a show
machine:

  python tools/vd_license.py keygen --out D:/keys/visualdeck-vd1.vdkey [--id vd1]
      Makes a key pair. Keep the .vdkey file private and backed up: anyone with
      it can make licenses, and without it no new license can be made for the
      copies that trust its public key. Prints the line to put in
      src/license_keys.py (PUBLIC_KEYS_HEX).

  python tools/vd_license.py issue --key D:/keys/visualdeck-vd1.vdkey --licensee "Example Theater" \\
        --id VD-2026-0001 [--email ...] [--updates-until 2027-12-01] [--expires 2027-01-15] \\
        [--seats 2] [--features backup_takeover,timeline] --out Example-Theater.vdlicense
      Signs a license. Send the .vdlicense file to the customer; Help › License…
      installs it.

  python tools/vd_license.py check Example-Theater.vdlicense [--key-file D:/keys/visualdeck-vd1.vdkey]
      Says whether a license file is valid for this source tree's keys (or for
      the key pair in --key-file).
"""
import argparse
import datetime
import json
import os
import secrets
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import ed25519   # noqa: E402
import edition   # noqa: E402


def _read_key(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    secret = bytes.fromhex(data["secret"])
    if ed25519.public_key(secret).hex() != data["public"]:
        raise SystemExit(f"{path}: the secret and public key do not match")
    return data["id"], secret


def keygen(args):
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; not overwritten")
    secret = secrets.token_bytes(32)
    public = ed25519.public_key(secret).hex()
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"id": args.id, "secret": secret.hex(), "public": public,
                   "made": datetime.date.today().isoformat(),
                   "note": "VisualDeck Professional license signing key. Keep private."}, f, indent=2)
    print(f"Key pair written to {args.out} (keep it private).")
    print("Add this line to PUBLIC_KEYS_HEX in src/license_keys.py:")
    print(f'    "{args.id}": "{public}",')


def issue(args):
    key_id, secret = _read_key(args.key)
    lic = {"id": args.id, "licensee": args.licensee, "issued": datetime.date.today().isoformat()}
    if args.email:
        lic["email"] = args.email
    for field, value in (("updates_until", args.updates_until), ("expires", args.expires)):
        if value:
            datetime.date.fromisoformat(value)
            lic[field] = value
    if args.seats:
        lic["seats"] = args.seats
    if args.features:
        feats = [f.strip() for f in args.features.split(",") if f.strip()]
        unknown = [f for f in feats if f not in edition.FEATURES]
        if unknown:
            raise SystemExit(f"unknown features {unknown}; known: {sorted(edition.FEATURES)}")
        lic["features"] = feats
    data = edition.make(lic, secret, key_id)
    status = edition.check(data, keys={key_id: ed25519.public_key(secret)}, release_date="1970-01-01")
    if not status.professional:
        raise SystemExit(f"the new license does not check: {status.reason}")
    with open(args.out, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"{args.out}: {status.summary()} ({lic['id']})")


def check(args):
    with open(args.file, encoding="utf-8") as f:
        data = json.load(f)
    keys = None
    if args.key_file:
        key_id, secret = _read_key(args.key_file)
        keys = {key_id: ed25519.public_key(secret)}
    status = edition.check(data, keys=keys)
    print(f"{args.file}: {status.summary()}. {status.reason}")
    return 0 if status.professional else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--out", required=True)
    k.add_argument("--id", default="vd1")
    i = sub.add_parser("issue")
    i.add_argument("--key", required=True)
    i.add_argument("--licensee", required=True)
    i.add_argument("--id", required=True)
    i.add_argument("--email")
    i.add_argument("--updates-until")
    i.add_argument("--expires")
    i.add_argument("--seats", type=int)
    i.add_argument("--features")
    i.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("file")
    c.add_argument("--key-file")
    args = p.parse_args(argv)
    return {"keygen": keygen, "issue": issue, "check": check}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
