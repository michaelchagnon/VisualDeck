# SPDX-License-Identifier: MPL-2.0
"""Frame lock for the OpenGL output (Preferences › Rendering › Frame lock):
join NVIDIA's swap group and swap barrier, so the output's buffer swaps happen
together with the other displays and computers in the group: on one computer
with several outputs of one GPU, and across computers and GPUs connected by an
NVIDIA Quadro Sync (or Sync II) card, which also takes house sync (genlock).

The extensions are WGL_NV_swap_group on Windows and GLX_NV_swap_group on
Linux; NVIDIA's professional GPUs (Quadro / RTX professional) have them, other
GPUs do not. Called on the render thread with the output's GL context current.
A failure leaves the output as it was and says why.
"""
from __future__ import annotations

import ctypes
import logging
import sys

log = logging.getLogger("visualdeck.framelock")

GROUP = 1
BARRIER = 1


def _proc(name, restype, *argtypes):
    """An extension function of the current GL context, or None."""
    if sys.platform == "win32":
        gl = ctypes.windll.opengl32
        gl.wglGetProcAddress.restype = ctypes.c_void_p
        gl.wglGetProcAddress.argtypes = [ctypes.c_char_p]
        addr = gl.wglGetProcAddress(name.encode())
        proto = ctypes.WINFUNCTYPE(restype, *argtypes)
    else:
        try:
            gl = ctypes.CDLL("libGL.so.1")
        except OSError:
            return None
        gl.glXGetProcAddressARB.restype = ctypes.c_void_p
        gl.glXGetProcAddressARB.argtypes = [ctypes.c_char_p]
        addr = gl.glXGetProcAddressARB(name.encode())
        proto = ctypes.CFUNCTYPE(restype, *argtypes)
    return proto(addr) if addr else None


def _surface():
    """(platform handle for the calls, extension prefix) of the current context."""
    if sys.platform == "win32":
        gl = ctypes.windll.opengl32
        gl.wglGetCurrentDC.restype = ctypes.c_void_p
        return (gl.wglGetCurrentDC(),), "wgl"
    gl = ctypes.CDLL("libGL.so.1")
    gl.glXGetCurrentDisplay.restype = ctypes.c_void_p
    gl.glXGetCurrentDrawable.restype = ctypes.c_ulong
    return (gl.glXGetCurrentDisplay(), gl.glXGetCurrentDrawable()), "glX"


def join(group=GROUP, barrier=BARRIER, proc=_proc, surface=_surface):
    """Join swap group `group` and bind it to swap barrier `barrier`. Returns
    (state, message): state 'locked' (group and barrier), 'group' (group only:
    no sync card), or 'unavailable'."""
    try:
        handles, pre = surface()
    except Exception as e:  # noqa: BLE001
        return "unavailable", f"no OpenGL context ({e})"
    if not handles[0]:
        return "unavailable", "no OpenGL context"
    hargs = [ctypes.c_void_p] if pre == "wgl" else [ctypes.c_void_p, ctypes.c_ulong]
    uint_p = ctypes.POINTER(ctypes.c_uint)
    query = proc(f"{pre}QueryMaxSwapGroupsNV", ctypes.c_int, *(hargs if pre == "wgl" else hargs[:1] + [ctypes.c_int]),
                 uint_p, uint_p)
    join_fn = proc(f"{pre}JoinSwapGroupNV", ctypes.c_int, *hargs, ctypes.c_uint)
    bind = proc(f"{pre}BindSwapBarrierNV", ctypes.c_int, *(hargs[:1] if pre == "glX" else []), ctypes.c_uint,
                ctypes.c_uint)
    if query is None or join_fn is None or bind is None:
        return "unavailable", "this GPU has no swap groups (NVIDIA professional GPUs have them)"
    groups, barriers = ctypes.c_uint(0), ctypes.c_uint(0)
    qargs = handles if pre == "wgl" else (handles[0], 0)          # GLX: display and screen 0
    if not query(*qargs, ctypes.byref(groups), ctypes.byref(barriers)) or groups.value < group:
        return "unavailable", f"no swap group available (the GPU offers {groups.value})"
    if not join_fn(*handles, group):
        return "unavailable", "joining the swap group failed"
    if barriers.value < barrier:
        return "group", (f"in swap group {group}; no swap barrier (no Quadro Sync card), so the lock covers this "
                         f"computer's outputs only")
    bargs = (group, barrier) if pre == "wgl" else (handles[0], group, barrier)
    if not bind(*bargs):
        return "group", f"in swap group {group}; binding swap barrier {barrier} failed"
    return "locked", f"in swap group {group} with swap barrier {barrier} (Quadro Sync)"


def leave(proc=_proc, surface=_surface):
    """Leave the swap group (group 0) and unbind the barrier; never raises."""
    try:
        handles, pre = surface()
        hargs = [ctypes.c_void_p] if pre == "wgl" else [ctypes.c_void_p, ctypes.c_ulong]
        bind = proc(f"{pre}BindSwapBarrierNV", ctypes.c_int, *(hargs[:1] if pre == "glX" else []), ctypes.c_uint,
                    ctypes.c_uint)
        join_fn = proc(f"{pre}JoinSwapGroupNV", ctypes.c_int, *hargs, ctypes.c_uint)
        if bind is not None:
            bind(*((GROUP, 0) if pre == "wgl" else (handles[0], GROUP, 0)))
        if join_fn is not None:
            join_fn(*handles, 0)
    except Exception as e:  # noqa: BLE001
        log.debug(f"Leaving the swap group: {e}")
