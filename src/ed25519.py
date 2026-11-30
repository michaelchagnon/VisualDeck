# SPDX-License-Identifier: MPL-2.0
"""Ed25519 signatures (RFC 8032) in plain Python, for the Professional
edition's license files (edition.py): VisualDeck checks a license offline
against a public key built into the app; only the owner of the private key can
make one (tools/vd_license.py).

Plain Python so the app needs no cryptography package: checking one
signature takes a few tens of milliseconds, once at start. Signing is not
constant-time; it is meant for the license tool on the owner's own computer.
Tested against RFC 8032's test vectors and the `cryptography` package.
"""
import hashlib

P = 2 ** 255 - 19
L = 2 ** 252 + 27742317777372353535851937790883648493     # order of the base point


def _inv(x):
    return pow(x, P - 2, P)


D = -121665 * _inv(121666) % P
SQRT_M1 = pow(2, (P - 1) // 4, P)


def _recover_x(y, sign):
    if y >= P:
        return None
    x2 = (y * y - 1) * _inv(D * y * y + 1) % P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (P + 3) // 8, P)
    if (x * x - x2) % P:
        x = x * SQRT_M1 % P
    if (x * x - x2) % P:
        return None
    if (x & 1) != sign:
        x = P - x
    return x


_GY = 4 * _inv(5) % P
_GX = _recover_x(_GY, 0)
G = (_GX, _GY, 1, _GX * _GY % P)          # extended coordinates (X, Y, Z, T)
_ZERO = (0, 1, 1, 0)


def _add(p1, p2):
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = (y1 - x1) * (y2 - x2) % P
    b = (y1 + x1) * (y2 + x2) % P
    c = 2 * t1 * t2 * D % P
    d = 2 * z1 * z2 % P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def _mul(k, point):
    out = _ZERO
    while k > 0:
        if k & 1:
            out = _add(out, point)
        point = _add(point, point)
        k >>= 1
    return out


def _equal(p1, p2):
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return (x1 * z2 - x2 * z1) % P == 0 and (y1 * z2 - y2 * z1) % P == 0


def _compress(point):
    x, y, z, _ = point
    zi = _inv(z)
    x, y = x * zi % P, y * zi % P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _decompress(data):
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % P)


def _hash_mod_l(data):
    return int.from_bytes(hashlib.sha512(data).digest(), "little") % L


def _expand(secret):
    if len(secret) != 32:
        raise ValueError("an Ed25519 secret key is 32 bytes")
    h = hashlib.sha512(secret).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def public_key(secret):
    """The 32-byte public key of a 32-byte secret key."""
    a, _ = _expand(secret)
    return _compress(_mul(a, G))


def sign(secret, message):
    """The 64-byte signature of `message` (bytes) with a 32-byte secret key."""
    a, prefix = _expand(secret)
    pub = _compress(_mul(a, G))
    r = _hash_mod_l(prefix + message)
    rs = _compress(_mul(r, G))
    h = _hash_mod_l(rs + pub + message)
    s = (r + h * a) % L
    return rs + int.to_bytes(s, 32, "little")


def verify(public, message, signature):
    """True if `signature` is a valid signature of `message` by `public`. Never raises."""
    try:
        public, message, signature = bytes(public), bytes(message), bytes(signature)
    except (TypeError, ValueError):
        return False
    if len(public) != 32 or len(signature) != 64:
        return False
    a = _decompress(public)
    r = _decompress(signature[:32])
    if a is None or r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    h = _hash_mod_l(signature[:32] + public + message)
    return _equal(_mul(s, G), _add(r, _mul(h, a)))
