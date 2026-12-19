"""Load the PyO3 extension with a global symbol scope on Unix.

Ladybug's vector and fts extensions are ``dlopen``-ed by the core and resolve
the core's C++ symbols from the process-global symbol scope. CPython imports
extension modules with ``RTLD_LOCAL`` by default, so on Unix load the native
module with ``RTLD_GLOBAL`` instead; the shared liblbug it links then becomes
visible to the extensions as well. Windows resolves the symbols without this
flag.
"""
from __future__ import annotations

import importlib
import os
import sys


def _promote(module) -> None:
    """Promote a module already imported out of band to the global scope."""
    if os.name == "nt" or not hasattr(os, "RTLD_GLOBAL"):
        return
    path = getattr(module, "__file__", None)
    if not path:
        return
    import ctypes

    mode = os.RTLD_GLOBAL | getattr(os, "RTLD_NOLOAD", 0)
    try:
        ctypes.CDLL(path, mode=mode)
    except OSError:
        pass


def load_native():
    name = "okfgraph._native"
    existing = sys.modules.get(name)
    if existing is not None:
        _promote(existing)
        return existing
    if (
        os.name == "nt"
        or not hasattr(sys, "setdlopenflags")
        or not hasattr(os, "RTLD_GLOBAL")
    ):
        return importlib.import_module(name)
    flags = sys.getdlopenflags()
    if flags & os.RTLD_GLOBAL:
        return importlib.import_module(name)
    sys.setdlopenflags(flags | os.RTLD_GLOBAL)
    try:
        return importlib.import_module(name)
    finally:
        sys.setdlopenflags(flags)
