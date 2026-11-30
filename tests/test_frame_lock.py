# SPDX-License-Identifier: MPL-2.0
"""frame_lock.py with stand-in swap-group functions (the real ones need an NVIDIA professional GPU)."""
import ctypes

import frame_lock


def fake(groups, barriers, join_ok=True, bind_ok=True, calls=None, missing=()):
    calls = calls if calls is not None else []

    def proc(name, restype, *argtypes):
        if any(m in name for m in missing):
            return None
        if "QueryMax" in name:
            def q(*args):
                calls.append((name, args[:-2]))
                ctypes.cast(args[-2], ctypes.POINTER(ctypes.c_uint))[0] = groups
                ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_uint))[0] = barriers
                return 1
            return q
        if "Join" in name:
            return lambda *a: calls.append((name, a)) or int(join_ok)
        return lambda *a: calls.append((name, a)) or int(bind_ok)
    return proc


def wgl():
    return (1234,), "wgl"


def glx():
    return (99, 7), "glX"


def test_locked_with_a_sync_card():
    calls = []
    state, msg = frame_lock.join(proc=fake(4, 1, calls=calls), surface=wgl)
    assert state == "locked" and "Quadro Sync" in msg
    assert ("wglJoinSwapGroupNV", (1234, 1)) in calls and ("wglBindSwapBarrierNV", (1, 1)) in calls


def test_group_only_without_a_barrier():
    state, msg = frame_lock.join(proc=fake(4, 0), surface=wgl)
    assert state == "group" and "no Quadro Sync" in msg


def test_glx_arguments():
    calls = []
    assert frame_lock.join(proc=fake(1, 1, calls=calls), surface=glx)[0] == "locked"
    assert ("glXQueryMaxSwapGroupsNV", (99, 0)) in calls          # display, screen 0
    assert ("glXJoinSwapGroupNV", (99, 7, 1)) in calls and ("glXBindSwapBarrierNV", (99, 1, 1)) in calls
    frame_lock.leave(proc=fake(1, 1, calls=calls), surface=glx)
    assert ("glXBindSwapBarrierNV", (99, 1, 0)) in calls and ("glXJoinSwapGroupNV", (99, 7, 0)) in calls


def test_unavailable_cases():
    assert frame_lock.join(proc=fake(0, 0, missing=("Join",)), surface=wgl)[0] == "unavailable"
    assert frame_lock.join(proc=fake(0, 0), surface=wgl)[0] == "unavailable"
    assert frame_lock.join(proc=fake(2, 1, join_ok=False), surface=wgl)[1] == "joining the swap group failed"
    assert frame_lock.join(proc=fake(2, 1, bind_ok=False), surface=wgl)[0] == "group"
    assert frame_lock.join(proc=fake(2, 1), surface=lambda: ((0,), "wgl"))[0] == "unavailable"

    def broken():
        raise OSError("no libGL")
    assert frame_lock.join(proc=fake(2, 1), surface=broken)[0] == "unavailable"
