"""Only this module mirrors the layout and calling convention of fd3.h."""

import ctypes as c
import ctypes.util
import os

from . import _bundle

U32 = c.c_uint32
P = c.c_void_p
Sink = c.CFUNCTYPE(c.c_int, P, U32, P)


class Reference(c.Structure):
    _fields_ = [("transcript", c.c_char_p), ("codes", c.POINTER(c.c_int32)), ("frames", U32)]


class Options(c.Structure):
    _fields_ = [
        ("size", U32), ("seed", U32), ("max_frames", U32), ("sampling", c.c_int32),
        ("temperature", c.c_float), ("top_k", c.c_int32), ("top_p", c.c_float),
        ("epsilon", c.c_float), ("trace_path", c.c_char_p),
    ]


class CacheStats(c.Structure):
    _fields_ = [("size", U32), ("entries", U32)] + [(key, c.c_uint64) for key in (
        "budget_bytes", "bytes", "peak_bytes", "hits", "misses", "stores", "evictions", "skipped",
    )]


class Plan(c.Structure):
    _fields_ = [(key, U32) for key in (
        "size", "positions", "sessions", "vram_mib", "tower", "slots",
        "scheduling", "free_mib", "estimated_mib",
    )]


class Pressure(c.Structure):
    _fields_ = [(key, U32) for key in ("size", "free_mib", "required_mib", "retry_mib")]


class Error(RuntimeError):
    """The native library rejected an operation or could not execute it."""


def load(path=None):
    name = path or os.environ.get("FD3_LIBRARY") or _bundle.library() or ctypes.util.find_library("fd3_api")
    if not name:
        raise OSError("Specify library= or set FD3_LIBRARY to the built fd3_api library")
    lib = _bundle.load(c.CDLL, name)

    def declare(symbol, result, *args):
        fn = getattr(lib, "fd3_" + symbol)
        fn.argtypes = args
        fn.restype = result

    declare("version", U32)
    if lib.fd3_version() != 1:
        raise Error("Incompatible fd3_api ABI")
    declare("open", P, c.c_char_p)
    declare("open_preloaded", P, c.c_char_p)
    if hasattr(lib, "fd3_expert_format"):
        declare("expert_format", c.c_char_p, P)
    declare("fork", P, P)
    if hasattr(lib, "fd3_sibling_mib"):
        declare("sibling_mib", c.c_uint32, c.c_uint32)
    if hasattr(lib, "fd3_fork_pool"):
        declare("fork_pool", P, P, c.POINTER(Pressure))
    declare("reusable", c.c_int, P)
    if hasattr(lib, "fd3_warmup_icl"):
        declare("warmup_icl", c.c_int, P, U32)
    if hasattr(lib, "fd3_prefix_cache_stats"):
        declare("prefix_cache_stats", c.c_int, P, c.POINTER(CacheStats))
        declare("prefix_cache_reset", c.c_int, P, U32)
    if hasattr(lib, "fd3_encode_wav"):
        declare("encode_wav", U32, P, c.c_char_p, c.POINTER(c.c_int32), U32)
    if hasattr(lib, "fd3_encode_wav_memory"):
        declare("encode_wav_memory", U32, P, c.c_char_p, U32, c.POINTER(c.c_int32), U32)
    if hasattr(lib, "fd3_set_references"):
        declare("set_references", c.c_int, P, c.POINTER(Reference), U32)
    declare("prompt_rows", U32, P, c.c_char_p)
    declare("cuda_auto", c.c_int, P, c.POINTER(Plan))
    if hasattr(lib, "fd3_cuda_expert_profile"):
        declare("cuda_expert_profile", c.c_int, P, c.POINTER(U32), U32)
    if hasattr(lib, "fd3_cuda_auto_ex"):
        declare("cuda_auto_ex", c.c_int, P, c.POINTER(Plan), U32)
    declare("defaults", c.c_int, c.POINTER(Options), U32)
    declare("speak", c.c_int, P, c.c_char_p, c.POINTER(Options), Sink, P)
    if hasattr(lib, "fd3_speak_and_reference"):
        declare("speak_and_reference", c.c_int, *lib.fd3_speak.argtypes)
    declare("error", c.c_char_p)
    declare("close", None, P)
    return lib


def error(lib):
    return Error((lib.fd3_error() or b"native engine failure").decode("utf-8", "replace"))
