# SPDX-License-Identifier: MPL-2.0
"""Just enough COM through ctypes to call the DeckLink API on Windows: an object
is a pointer to a pointer to its table of methods; sdk_ids.METHODS gives each
method's place in that table."""
import ctypes
import uuid

from . import sdk_ids

FUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
HRESULT = ctypes.c_long


class GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, text):
        u = uuid.UUID(text)
        return cls(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))


class COMError(OSError):
    pass


class Obj:
    """A COM interface pointer with the method names of sdk_ids.METHODS[iface]."""

    def __init__(self, ptr, iface):
        if not ptr:
            raise COMError(f"no {iface}")
        self.ptr = ctypes.c_void_p(ptr if isinstance(ptr, int) else ptr.value)
        self.iface = iface

    def method(self, name, restype, *argtypes):
        index = sdk_ids.METHODS[self.iface].index(name)
        vtbl = ctypes.cast(self.ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        proto = FUNCTYPE(restype, ctypes.c_void_p, *argtypes)
        return lambda *args: proto(vtbl[index])(self.ptr, *args)

    def call(self, name, *args, argtypes=None):
        """An HRESULT method; raises COMError when it fails."""
        hr = self.method(name, HRESULT, *(argtypes or [type(a) for a in args]))(*args)
        if hr < 0:
            raise COMError(f"{self.iface}.{name} failed (0x{hr & 0xFFFFFFFF:08X})")
        return hr

    def query(self, iid, iface):
        out = ctypes.c_void_p()
        self.call("QueryInterface", ctypes.byref(GUID.of(iid)), ctypes.byref(out),
                  argtypes=[ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)])
        return Obj(out, iface)

    def release(self):
        if self.ptr:
            self.method("Release", ctypes.c_ulong)()
            self.ptr = ctypes.c_void_p()


def bstr_text(bstr):
    """A BSTR's text, freed afterwards (Windows only)."""
    if not bstr:
        return ""
    try:
        return ctypes.wstring_at(bstr)
    finally:
        ctypes.windll.oleaut32.SysFreeString(bstr)


def create_iterator():
    ole = ctypes.windll.ole32
    ole.CoInitializeEx(None, 0)                              # COINIT_MULTITHREADED; already done: fine
    out = ctypes.c_void_p()
    hr = ole.CoCreateInstance(ctypes.byref(GUID.of(sdk_ids.CLSID_CDeckLinkIterator)), None, 1 | 4,
                              ctypes.byref(GUID.of(sdk_ids.IID_IDeckLinkIterator)), ctypes.byref(out))
    if hr < 0 or not out:
        raise COMError("Blackmagic Desktop Video is not installed (no DeckLink driver)")
    return Obj(out, "IDeckLinkIterator")
