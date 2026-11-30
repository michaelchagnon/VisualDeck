# SPDX-License-Identifier: MPL-2.0
"""HAP textures straight to the GPU (hap.py, GPUVideoPlayerThread._hap_frames).

Frames are built by hand from the HAP specification (github.com/Vidvox/hap,
documentation/HapVideoDRAFT.md) and, where an ffmpeg program with the hap
encoder is installed, taken from real HAP clips and compared with FFmpeg's
own HAP decoder.
"""
import struct
from types import SimpleNamespace

import cramjam
import numpy as np
import pytest

import hap
import render_engine as rem


def section(kind, body, long=False):
    body = bytes(body)
    if long or len(body) >= 1 << 24:
        return bytes([0, 0, 0, kind]) + struct.pack("<I", len(body)) + body
    return struct.pack("<I", len(body))[:3] + bytes([kind]) + body


def texture(fmt, w, h, seed=0):
    return np.random.default_rng(seed).integers(0, 256, hap.expected_size(fmt, w, h), dtype=np.uint8).tobytes()


def test_sizes():
    assert hap.expected_size("dxt1", 1920, 1080) == 480 * 270 * 8
    assert hap.expected_size("dxt5", 1920, 1080) == 480 * 270 * 16
    assert hap.expected_size("dxt1", 6, 6) == 4 * 8                 # partial blocks count whole


@pytest.mark.parametrize("long", [False, True])
def test_frame_without_second_stage_compressor(long):
    tex = texture("dxt1", 16, 8)
    packet = section(0xAB, tex, long=long)
    assert hap.texture_format(packet) == "dxt1"
    assert hap.decode(packet) == ("dxt1", tex)


def test_snappy_frame():
    tex = texture("dxt5", 32, 16, 1)
    packet = section(0xBE, bytes(cramjam.snappy.compress_raw(tex)))
    assert hap.texture_format(packet) == "dxt5"
    assert hap.decode(packet) == ("dxt5", tex)


@pytest.mark.parametrize("with_offsets", [False, True])
def test_chunked_frame_with_decode_instructions(with_offsets):
    tex = texture("dxt1", 32, 32, 2)
    a, b = tex[:200], tex[200:]
    chunks = [a, bytes(cramjam.snappy.compress_raw(b))]
    instructions = section(0x02, [0x0A, 0x0B]) + section(0x03, struct.pack("<2I", *map(len, chunks)))
    if with_offsets:
        # Offsets in their own order: the second chunk first in the data
        data = chunks[1] + chunks[0]
        instructions += section(0x04, struct.pack("<2I", len(chunks[1]), 0))
    else:
        data = chunks[0] + chunks[1]
    packet = section(0xCB, section(0x01, instructions) + data)
    assert hap.texture_format(packet) == "dxt1"
    assert hap.decode(packet) == ("dxt1", tex)


def test_frames_left_to_ffmpeg_and_bad_frames():
    tex = texture("dxt5", 8, 8)
    assert hap.texture_format(section(0xBF, tex)) is None          # Hap Q (scaled YCoCg DXT5)
    assert hap.texture_format(section(0xAC, tex)) is None          # Hap R (BC7)
    assert hap.texture_format(b"\x01") is None
    with pytest.raises(hap.HapError):
        hap.decode(section(0xBF, tex))
    with pytest.raises(hap.HapError):
        hap.decode(section(0xAB, tex)[:-3])                         # section larger than the frame
    bad_chunk = section(0x01, section(0x02, [0x0D]) + section(0x03, struct.pack("<I", 4))) + b"abcd"
    with pytest.raises(hap.HapError):
        hap.decode(section(0xCB, bad_chunk))                        # unknown chunk compressor
    with pytest.raises(hap.HapError):
        hap.decode(section(0xCB, section(0x01, section(0x02, [0x0A])) + b"abcd"))   # no size table


def rgb565(r, g, b):
    return (r >> 3) << 11 | (g >> 2) << 5 | (b >> 3)


def test_dxt1_three_color_block_and_four_color_block():
    """S3TC: color0 <= color1 is the three-color form (index 2 halfway, index 3 black and
    see-through); color0 > color1 the four-color form (thirds)."""
    red, blue = rgb565(255, 0, 0), rgb565(0, 0, 255)
    idx = sum(k << (2 * i) for i, k in enumerate([0, 1, 2, 3] * 4))
    three = struct.pack("<HHI", blue, red, idx)       # blue (31) < red (63488): three-color form
    four = struct.pack("<HHI", red, blue, idx)
    img = hap.to_rgba("dxt1", three + four, 8, 4)
    assert img[0, 0].tolist() == [0, 0, 255, 255] and img[0, 1].tolist() == [255, 0, 0, 255]
    assert img[0, 2].tolist() == [128, 0, 128, 255]                 # halfway
    assert img[0, 3].tolist() == [0, 0, 0, 0]                       # black, see-through
    assert img[0, 4].tolist() == [255, 0, 0, 255] and img[0, 5].tolist() == [0, 0, 255, 255]
    assert img[0, 6].tolist() == [170, 0, 85, 255] and img[0, 7].tolist() == [85, 0, 170, 255]
    means = hap.block_means("dxt1", three + four, 8, 4)
    assert means[0, 0].tolist() == [96, 0, 96, 191]        # (blue + red + half + black) / 4, 3 of 4 seen


def test_dxt5_alpha_block_forms():
    """Alpha 0 > alpha 1: eight values; otherwise six values plus 0 and 255."""
    idx = sum(k << (3 * i) for i, k in enumerate(list(range(8)) * 2))
    bits = struct.pack("<Q", idx)[:6]
    color = struct.pack("<HHI", rgb565(255, 255, 255), 0, 0)
    eight = bytes([255, 0]) + bits + color
    six = bytes([0, 255]) + bits + color
    a8 = hap.to_rgba("dxt5", eight, 4, 4)[0, :, 3].tolist() + hap.to_rgba("dxt5", eight, 4, 4)[1, :, 3].tolist()
    a6 = hap.to_rgba("dxt5", six, 4, 4)[0, :, 3].tolist() + hap.to_rgba("dxt5", six, 4, 4)[1, :, 3].tolist()
    assert a8 == [255, 0, 219, 182, 146, 109, 73, 36]
    assert a6 == [0, 255, 51, 102, 153, 204, 0, 255]


@pytest.mark.parametrize("fmt", ["dxt1", "dxt5"])
def test_block_means_are_the_mean_of_each_block(fmt):
    w, h = 64, 32
    tex = texture(fmt, w, h, 5)
    full = hap.to_rgba(fmt, tex, w, h).astype(float)
    means = hap.block_means(fmt, tex, w, h).astype(float)
    assert means.shape == (h // 4, w // 4, 4)
    assert np.abs(full.reshape(h // 4, 4, w // 4, 4, 4).mean(axis=(1, 3)) - means).max() <= 1.0


def hap_clips(fixtures):
    clips = {k: fixtures[k] for k in ("hap_dxt1", "hap_alpha", "hap_q") if k in fixtures}
    if not clips:
        pytest.skip("no ffmpeg program with the hap encoder: HAP clips not made")
    return clips


def test_real_clips_decode_like_ffmpeg(fixtures):
    import av
    clips = hap_clips(fixtures)
    for key, path in clips.items():
        with av.open(path) as c:
            s = c.streams.video[0]
            w, h = s.codec_context.width, s.codec_context.height
            n = 0
            for packet in c.demux(s):
                if not packet.size:
                    continue
                data = bytes(packet)
                ref = packet.decode()[0].to_ndarray(format="rgba")
                fmt = hap.texture_format(data)
                if key == "hap_q":
                    assert fmt is None
                    continue
                assert fmt == {"hap_dxt1": "dxt1", "hap_alpha": "dxt5"}[key]
                f, tex = hap.decode(data)
                img = hap.to_rgba(f, tex, w, h)
                assert np.abs(img.astype(int) - ref.astype(int)).max() <= 1, key
                n += 1
            assert key == "hap_q" or n >= 5


def frames_of(path, gpu, monkeypatch):
    import av
    monkeypatch.setattr(rem.GPUVideoPlayerThread, "HAP_GPU", gpu)
    p = rem.GPUVideoPlayerThread(path, rem.FastRingBuffer(2), None, loop=False, output_format="yuv")
    with av.open(path) as c:
        s = c.streams.video[0]
        ok = p._hap_gpu_ok(s)
        return ok, [f for f in p._hap_frames(c, s)] if ok else []


def test_player_takes_textures_from_packets_when_the_gpu_can(fixtures, monkeypatch):
    clips = hap_clips(fixtures)
    if "hap_dxt1" in clips:
        ok, frames = frames_of(clips["hap_dxt1"], True, monkeypatch)
        assert ok and len(frames) == 6 and all(isinstance(f, rem.HapGPUFrame) for f in frames)
        item = frames[0].item
        assert item["format"] == "dxt1" and (item["width"], item["height"]) == (320, 180)
        assert len(item["data"]) == hap.expected_size("dxt1", 320, 180)
        assert [f.pts for f in frames] == sorted(f.pts for f in frames)
        assert rem._item_bytes(item) == len(item["data"])
        # No S3TC (yet): FFmpeg decodes them, the same generator
        ok, frames = frames_of(clips["hap_dxt1"], False, monkeypatch)
        assert ok and len(frames) == 6 and not any(isinstance(f, rem.HapGPUFrame) for f in frames)
    if "hap_q" in clips:
        ok, frames = frames_of(clips["hap_q"], True, monkeypatch)
        assert ok and len(frames) == 6 and not any(isinstance(f, rem.HapGPUFrame) for f in frames)


def test_frames_ffmpeg_decodes_are_all_handed_over_with_frame_threading(fixtures, monkeypatch):
    """Hap Q goes through FFmpeg inside the HAP path; with 8 decoder threads (the owner's PC)
    FFmpeg holds frames back until the end-of-file packet, so a 6-frame clip gave none."""
    import av
    clips = hap_clips(fixtures)
    monkeypatch.setattr(rem.GPUVideoPlayerThread, "HAP_GPU", True)
    monkeypatch.setattr(rem.os, "cpu_count", lambda: 16)
    for key in ("hap_q", "hap_dxt1"):
        if key not in clips:
            continue
        p = rem.GPUVideoPlayerThread(clips[key], rem.FastRingBuffer(2), None, loop=False, output_format="yuv")
        with av.open(clips[key]) as c:
            s = c.streams.video[0]
            p._set_threading(s)
            assert p.media_info["threads"].startswith("8 ")
            frames = list(p._hap_frames(c, s))
        assert len(frames) == 6, key
        assert [f.pts for f in frames] == sorted(f.pts for f in frames), key


def test_only_hap_in_performance_mode_forward_in_whole_blocks():
    p = rem.GPUVideoPlayerThread("x.mov", rem.FastRingBuffer(2), None, output_format="yuv")

    def stream(name="hap", w=320, h=180):
        return SimpleNamespace(codec_context=SimpleNamespace(name=name, width=w, height=h))
    assert p._hap_gpu_ok(stream())
    assert not p._hap_gpu_ok(stream("h264"))
    assert not p._hap_gpu_ok(stream(w=322)) and not p._hap_gpu_ok(stream(h=181))
    p.direction = "reverse"
    assert not p._hap_gpu_ok(stream())
    p.direction = "forward"
    p.output_format = "pygame"
    assert not p._hap_gpu_ok(stream())


def test_cpu_preview_of_a_dxt_frame():
    """Multiple mode composes the preview on the CPU: a HAP frame on its way to the GPU
    is shown from its block means."""
    red = struct.pack("<HHI", rgb565(255, 0, 0), rgb565(255, 0, 0), 0)
    blue = struct.pack("<HHI", rgb565(0, 0, 255), rgb565(0, 0, 255), 0)
    frame = {"format": "dxt1", "width": 8, "height": 4, "data": red + blue}
    img = rem.BaseRenderEngine._video_frame_to_pil(frame, 2.0, 2.0)
    assert img.size == (16, 8)
    assert img.getpixel((2, 4))[:3] == (255, 0, 0) and img.getpixel((13, 4))[:3] == (0, 0, 255)


def test_health_window_names_the_hap_path():
    import control_interface as ci
    row = ci.ControlInterface._decoder_row({"hw_engaged": False, "hap_gpu": True, "live": True})
    assert "HAP to GPU" in row
