# SPDX-License-Identifier: MPL-2.0
"""HAP frames for the GPU (Performance Mode): a HAP video's frames are already
DXT (S3TC) textures, with at most a Snappy layer on top, so instead of
decoding them to pixels on the CPU (FFmpeg's hap decoder) VisualDeck can take
the texture data out of each packet and give it to the GPU as it is
(glCompressedTexImage2D): a quarter (DXT5) or an eighth (DXT1) of the bytes of
RGBA, and no decoding work.

Supported: Hap (RGB DXT1) and Hap Alpha (RGBA DXT5), with no second-stage
compressor, Snappy, or chunks (decode instructions). Hap Q (scaled YCoCg),
Hap R (BC7) and the others are left to FFmpeg's decoder.

Frame layout from the HAP specification (github.com/Vidvox/hap,
documentation/HapVideoDRAFT.md): a section header of 3 bytes of little-endian
size and 1 byte of type (or 3 zero bytes, the type, and a 4-byte size), then
the data.
"""
from __future__ import annotations

import struct

FORMATS = {0xB: "dxt1", 0xE: "dxt5"}          # low nibble of the top-level type
STAGE_NONE, STAGE_SNAPPY, STAGE_COMPLEX = 0xA, 0xB, 0xC
BLOCK_BYTES = {"dxt1": 8, "dxt5": 16}


class HapError(ValueError):
    pass


def _header(buf, pos):
    """(type, size, data start) of the section at pos."""
    if len(buf) < pos + 4:
        raise HapError("truncated section header")
    size = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16)
    kind = buf[pos + 3]
    if size == 0:
        if len(buf) < pos + 8:
            raise HapError("truncated section header")
        size = struct.unpack_from("<I", buf, pos + 4)[0]
        start = pos + 8
    else:
        start = pos + 4
    if start + size > len(buf):
        raise HapError("section larger than the frame")
    return kind, size, start


def _snappy(data):
    try:
        import cramjam
    except ImportError as e:
        raise HapError("Snappy-compressed HAP needs the cramjam package") from e
    return bytes(cramjam.snappy.decompress_raw(bytes(data)))


def texture_format(packet):
    """'dxt1', 'dxt5' or None (a kind this module leaves to FFmpeg) for a packet's bytes."""
    try:
        kind, _, _ = _header(packet, 0)
    except HapError:
        return None
    return FORMATS.get(kind & 0x0F) if (kind >> 4) in (STAGE_NONE, STAGE_SNAPPY, STAGE_COMPLEX) else None


def decode(packet):
    """(format, texture bytes) of one HAP frame; raises HapError."""
    buf = memoryview(bytes(packet))
    kind, size, start = _header(buf, 0)
    fmt = FORMATS.get(kind & 0x0F)
    stage = kind >> 4
    if fmt is None:
        raise HapError(f"HAP texture type 0x{kind:02X} is not supported on the GPU path")
    data = buf[start:start + size]
    if stage == STAGE_NONE:
        return fmt, bytes(data)
    if stage == STAGE_SNAPPY:
        return fmt, _snappy(data)
    if stage != STAGE_COMPLEX:
        raise HapError(f"unknown second-stage compressor 0x{stage:X}")
    # Decode instructions container (0x01), then the frame data.
    ckind, csize, cstart = _header(data, 0)
    if ckind != 0x01:
        raise HapError("missing decode instructions")
    compressors, sizes, offsets = None, None, None
    pos = cstart
    while pos < cstart + csize:
        skind, ssize, sstart = _header(data, pos)
        body = data[sstart:sstart + ssize]
        if skind == 0x02:
            compressors = list(body)
        elif skind == 0x03:
            sizes = list(struct.unpack(f"<{ssize // 4}I", body))
        elif skind == 0x04:
            offsets = list(struct.unpack(f"<{ssize // 4}I", body))
        pos = sstart + ssize
    frame = data[cstart + csize:]
    if sizes is None:
        raise HapError("decode instructions without a chunk size table")
    compressors = compressors or [STAGE_NONE] * len(sizes)
    if len(compressors) != len(sizes) or (offsets is not None and len(offsets) != len(sizes)):
        raise HapError("decode instruction tables of different lengths")
    if offsets is None:
        offsets, total = [], 0
        for s in sizes:
            offsets.append(total)
            total += s
    out = []
    for comp, off, n in zip(compressors, offsets, sizes):
        chunk = frame[off:off + n]
        if len(chunk) != n:
            raise HapError("chunk beyond the frame data")
        out.append(bytes(chunk) if comp == STAGE_NONE else _snappy(chunk) if comp == STAGE_SNAPPY else None)
        if out[-1] is None:
            raise HapError(f"unknown chunk compressor 0x{comp:X}")
    return fmt, b"".join(out)


def expected_size(fmt, width, height):
    """Bytes of a DXT texture of this size (blocks of 4 x 4 pixels)."""
    return ((width + 3) // 4) * ((height + 3) // 4) * BLOCK_BYTES[fmt]


# --- CPU pictures of DXT textures (the CPU preview, tests) ---------------------------------

def _rgb565(c):
    """uint16 RGB565 -> float32 (..., 3) in 0-255."""
    r = (c >> 11) & 0x1F
    g = (c >> 5) & 0x3F
    b = c & 0x1F
    import numpy as np
    return np.stack([r * (255.0 / 31), g * (255.0 / 63), b * (255.0 / 31)], axis=-1).astype(np.float32)


def _blocks(fmt, data, width, height):
    import numpy as np
    bw, bh = (width + 3) // 4, (height + 3) // 4
    n = bw * bh
    raw = np.frombuffer(data, np.uint8, count=n * BLOCK_BYTES[fmt]).reshape(n, BLOCK_BYTES[fmt])
    return raw, bw, bh


def _color_palettes(color, opaque_only):
    """(n, 4, 4) float32 RGBA palette and (n, 16) indices of DXT color blocks (8 bytes each)."""
    import numpy as np
    c = color.view("<u2")                      # (n, 4): c0, c1, index words
    c0, c1 = c[:, 0], c[:, 1]
    p0, p1 = _rgb565(c0), _rgb565(c1)
    four = (c0 > c1) | opaque_only             # DXT5 colors always use the four-color form
    pal = np.empty((len(c0), 4, 4), np.float32)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[:, 2, :3] = np.where(four[:, None], (2 * p0 + p1) / 3, (p0 + p1) / 2)
    pal[:, 3, :3] = np.where(four[:, None], (p0 + 2 * p1) / 3, 0.0)
    pal[:, :, 3] = 255.0
    pal[:, 3, 3] = np.where(four, 255.0, 0.0)
    bits = color[:, 4:8].copy().view("<u4")[:, 0]
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    return pal, idx


def _alpha(alpha_block):
    """(n, 16) float32 alpha of DXT5 alpha blocks (8 bytes each)."""
    import numpy as np
    a0 = alpha_block[:, 0].astype(np.float32)
    a1 = alpha_block[:, 1].astype(np.float32)
    eight = a0 > a1
    pal = np.empty((len(a0), 8), np.float32)
    pal[:, 0], pal[:, 1] = a0, a1
    for i in range(1, 7):
        pal[:, i + 1] = np.where(eight, ((7 - i) * a0 + i * a1) / 7,
                                 ((5 - i) * a0 + i * a1) / 5 if i < 5 else (0.0 if i == 5 else 255.0))
    bits = np.zeros(len(a0), np.uint64)
    for k in range(6):
        bits |= alpha_block[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
    idx = (bits[:, None] >> (3 * np.arange(16, dtype=np.uint64))) & np.uint64(7)
    return np.take_along_axis(pal, idx.astype(np.intp), axis=1)


def to_rgba(fmt, data, width, height):
    """The texture as an RGBA uint8 array (height, width, 4): what the GPU shows."""
    import numpy as np
    raw, bw, bh = _blocks(fmt, data, width, height)
    color = raw[:, 8:16] if fmt == "dxt5" else raw[:, 0:8]
    pal, idx = _color_palettes(np.ascontiguousarray(color), fmt == "dxt5")
    px = np.take_along_axis(pal, idx[:, :, None].astype(np.intp), axis=1)          # (n, 16, 4)
    if fmt == "dxt5":
        px[:, :, 3] = _alpha(np.ascontiguousarray(raw[:, 0:8]))
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(np.clip(img[:height, :width] + 0.5, 0, 255).astype(np.uint8))


_LUTS = {}


def _luts():
    """Sums of the palette weights of 4 indices at a time: for color index bytes
    (4 x 2 bits) and for alpha 12-bit groups (4 x 3 bits), in each palette form."""
    if not _LUTS:
        import numpy as np
        b = np.arange(256)
        two = [(b >> (2 * k)) & 3 for k in range(4)]
        for name, w0, w1 in (("four", [1, 0, 2 / 3, 1 / 3], [0, 1, 1 / 3, 2 / 3]),
                             ("three", [1, 0, 1 / 2, 0], [0, 1, 1 / 2, 0])):
            _LUTS[name] = (sum(np.take(w0, t) for t in two).astype(np.float32),
                           sum(np.take(w1, t) for t in two).astype(np.float32))
        _LUTS["clear"] = sum((t == 3).astype(np.float32) for t in two)
        g = np.arange(4096)
        three = [(g >> (3 * k)) & 7 for k in range(4)]
        eight_w0 = [1, 0] + [(7 - i) / 7 for i in range(1, 7)]
        eight_w1 = [0, 1] + [i / 7 for i in range(1, 7)]
        six_w0 = [1, 0] + [(5 - i) / 5 for i in range(1, 5)] + [0, 0]
        six_w1 = [0, 1] + [i / 5 for i in range(1, 5)] + [0, 0]
        six_c = [0] * 7 + [255]                        # index 7 of the six-value form is 255
        _LUTS["a8"] = (sum(np.take(eight_w0, t) for t in three).astype(np.float32),
                       sum(np.take(eight_w1, t) for t in three).astype(np.float32), None)
        _LUTS["a6"] = (sum(np.take(six_w0, t) for t in three).astype(np.float32),
                       sum(np.take(six_w1, t) for t in three).astype(np.float32),
                       sum(np.take(six_c, t) for t in three).astype(np.float32))
    return _LUTS


def block_means(fmt, data, width, height):
    """One RGBA pixel per 4 x 4 block, the mean of its 16 (a quarter-size picture, for previews;
    each block's mean is a weighted sum of its two endpoints, the weights from lookup tables)."""
    import numpy as np
    raw, bw, bh = _blocks(fmt, data, width, height)
    luts = _luts()
    color = np.ascontiguousarray(raw[:, 8:16] if fmt == "dxt5" else raw[:, 0:8])
    c = color.view("<u2")
    c0, c1 = c[:, 0], c[:, 1]
    four = (c0 > c1) | (fmt == "dxt5")
    w0 = np.zeros(len(c0), np.float32)
    w1 = np.zeros(len(c0), np.float32)
    for k in range(4):
        byte = color[:, 4 + k]
        w0 += np.where(four, luts["four"][0][byte], luts["three"][0][byte])
        w1 += np.where(four, luts["four"][1][byte], luts["three"][1][byte])
    rgb = (w0[:, None] * _rgb565(c0) + w1[:, None] * _rgb565(c1)) / 16.0
    out = np.empty((len(c0), 4), np.float32)
    out[:, :3] = rgb
    if fmt == "dxt5":
        a = raw[:, 0:8]
        a0, a1 = a[:, 0].astype(np.float32), a[:, 1].astype(np.float32)
        bits = np.zeros(len(a0), np.uint64)
        for k in range(6):
            bits |= a[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
        eight = a0 > a1
        s0 = np.zeros(len(a0), np.float32)
        s1 = np.zeros(len(a0), np.float32)
        sc = np.zeros(len(a0), np.float32)
        for k in range(4):
            g = ((bits >> np.uint64(12 * k)) & np.uint64(0xFFF)).astype(np.intp)
            s0 += np.where(eight, luts["a8"][0][g], luts["a6"][0][g])
            s1 += np.where(eight, luts["a8"][1][g], luts["a6"][1][g])
            sc += np.where(eight, 0.0, luts["a6"][2][g])
        out[:, 3] = (s0 * a0 + s1 * a1 + sc) / 16.0
    else:
        see_through = np.zeros(len(c0), np.float32)      # index 3 of the three-color form: black, alpha 0
        for k in range(4):
            see_through += luts["clear"][color[:, 4 + k]]
        out[:, 3] = np.where(four, 255.0, 255.0 * (16.0 - see_through) / 16.0)
    return np.clip(out.reshape(bh, bw, 4) + 0.5, 0, 255).astype(np.uint8)
