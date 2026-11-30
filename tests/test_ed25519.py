# SPDX-License-Identifier: MPL-2.0
"""ed25519.py against RFC 8032's test vectors and the cryptography package."""
import os
import time

import pytest

import ed25519

# RFC 8032, section 7.1, TEST 1-3: (secret, public, message, signature)
VECTORS = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46b"
     "d25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c"
     "387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc659"
     "4a7c15e9716ed28dc027beceea1ec40a"),
]


@pytest.mark.parametrize("secret,public,message,signature", VECTORS)
def test_rfc8032_vectors(secret, public, message, signature):
    sk, pk, msg, sig = (bytes.fromhex(x) for x in (secret, public, message, signature))
    assert ed25519.public_key(sk) == pk
    assert ed25519.sign(sk, msg) == sig
    assert ed25519.verify(pk, msg, sig)


def test_tampering_is_refused():
    sk, pk, _, sig = (bytes.fromhex(x) for x in VECTORS[1])
    assert not ed25519.verify(pk, b"\x73", sig)                        # another message
    bad = bytearray(sig)
    bad[10] ^= 1
    assert not ed25519.verify(pk, b"\x72", bytes(bad))                 # a changed signature
    assert not ed25519.verify(bytes.fromhex(VECTORS[0][1]), b"\x72", sig)   # another key
    assert not ed25519.verify(pk, b"\x72", sig[:63])                   # wrong lengths
    assert not ed25519.verify(pk[:31], b"\x72", sig)
    s_plus_l = int.from_bytes(sig[32:], "little") + ed25519.L          # non-canonical S
    assert not ed25519.verify(pk, b"\x72", sig[:32] + s_plus_l.to_bytes(32, "little"))
    assert not ed25519.verify(None, b"", sig)


def test_matches_the_cryptography_package_both_ways():
    crypto = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    from cryptography.hazmat.primitives import serialization
    raw = serialization.Encoding.Raw, serialization.PublicFormat.Raw
    for n in range(8):
        sk = os.urandom(32)
        msg = os.urandom(n * 37)
        theirs = crypto.Ed25519PrivateKey.from_private_bytes(sk)
        pk = theirs.public_key().public_bytes(*raw)
        assert ed25519.public_key(sk) == pk
        assert ed25519.sign(sk, msg) == theirs.sign(msg)               # Ed25519 signing is deterministic
        theirs.public_key().verify(ed25519.sign(sk, msg), msg)          # raises if invalid


def test_a_check_is_quick_enough_for_start_up():
    sk, pk, msg, sig = (bytes.fromhex(x) for x in VECTORS[2])
    t = time.perf_counter()
    for _ in range(5):
        assert ed25519.verify(pk, msg, sig)
    assert (time.perf_counter() - t) / 5 < 0.5
