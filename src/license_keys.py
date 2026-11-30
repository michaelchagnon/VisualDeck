# SPDX-License-Identifier: MPL-2.0
"""Public keys that sign Professional licenses (edition.py).

Only public keys belong here. The private key stays with the VisualDeck
project's owner (tools/vd_license.py keygen writes it to a file outside the
repository); whoever has it can make licenses.

Format: key id -> the 32-byte Ed25519 public key in hex. Empty until the
owner makes the project's key: until then no license is valid and every copy
runs as the Community edition.
"""

PUBLIC_KEYS_HEX = {
}


def public_keys():
    """{key id: 32-byte public key}."""
    return {k: bytes.fromhex(v) for k, v in PUBLIC_KEYS_HEX.items()}
