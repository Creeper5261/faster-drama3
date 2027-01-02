from __future__ import annotations

import ctypes as c
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum
import math
import os
import operator
import threading
import weakref
from typing import Callable

from . import _native as native
from .models import resolve_model


class Finish(IntEnum):
    EOS = 0
    LIMIT = 1
    CANCELLED = 2


@dataclass(frozen=True)
class PoolRetry:
    lane: int
    vram_mib: int
    slots: int
    estimated_mib: int
    free_mib: int | None
    required_mib: int | None
    retry_mib: int
    reason: str = "post_calibration_headroom"


@dataclass(frozen=True)
class Placement:
    positions: int
    sessions: int
    vram_mib: int
    compact_tower: bool
    slots: int
    scheduling: int
    free_mib: int
    estimated_mib: int
    device: str = "cuda"
    fallbacks: tuple[PoolRetry, ...] = ()
    expert_format: str | None = None

    @property
    def requested_vram_mib(self):
        return self.fallbacks[0].vram_mib if self.fallbacks else self.vram_mib


def _int(name, n, low=0, high=2**32-1):
    if type(n) is not int or not low <= n <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return n


def _code_index(value):
    if (getattr(value, "ndim", 0) != 0 or isinstance(value, bool)
            or str(getattr(value, "dtype", "")) in ("bool", "torch.bool")):
        raise ValueError("Expected integer reference codes")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError("Expected integer reference codes") from exc


def _encode(text):
    if not isinstance(text, str) or "\0" in text:
        raise ValueError("Expected a string without embedded NULs")
    return text.encode("utf-8")


def _options(lib, *, seed=None, max_frames=None, sampling=None, temperature=None,
             top_k=None, top_p=None, epsilon=None, trace_path=None):
    opt = native.Options()
    if lib.fd3_defaults(c.byref(opt), c.sizeof(opt)):
        raise native.error(lib)
    if seed is not None:
        opt.seed = _int("seed", seed)
    if max_frames is not None:
        opt.max_frames = _int("max_frames", max_frames, 1, 4096)
    if sampling is not None:
        opt.sampling = ("standard", "argmax", "ras").index(sampling)
    if top_k is not None:
        opt.top_k = _int("top_k", top_k, 1, 2**31-1)
    for name, value in (("temperature", temperature), ("top_p", top_p), ("epsilon", epsilon)):
        if value is not None:
            if type(value) not in (int, float) or not math.isfinite(c.c_float(value).value):
                raise ValueError(f"Expected a finite number for {name}")
            setattr(opt, name, value)
    if trace_path is not None:
        opt.trace_path = _encode(os.fspath(trace_path))
    return opt


class Session:
    """One reusable decoder. Fork idle sessions for independent callers."""

    def __init__(self, model, *, library=None, preload=False):
        lib = native.load(library)
        opener = lib.fd3_open_preloaded if preload else lib.fd3_open
        self._attach(lib, opener(_encode(resolve_model(model))), None)

    def _attach(self, lib, handle, placement):
        if not handle:
            raise native.error(lib)
        self._release = weakref.finalize(self, lib.fd3_close, handle)
        self._lib = lib
        self._handle = handle
        self._load_monitor = None
        if not hasattr(lib, "fd3_speak_and_reference"):
            self._speak_as_reference = None
        self._lock = threading.Lock()
        self.placement = placement
        self.expert_format = None
        if hasattr(lib, "fd3_expert_format"):
            value = lib.fd3_expert_format(handle)
            if not value:
                raise native.error(lib)
            self.expert_format = value.decode("ascii")

    def __enter__(self):
        if not self._release.alive:
            raise native.Error("Session is closed")
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def _operation(self):
        # A callback can re-enter Python while fd3_speak owns the handle.
        # Failing immediately avoids a self-deadlock or closing a live decoder.
        if not self._lock.acquire(blocking=False):
            raise native.Error("Session is busy")
        try:
            if not self._release.alive:
                raise native.Error("Session is closed")
            yield self._handle
        finally:
            self._lock.release()

    @property
    def reusable(self) -> bool:
        if not self._lock.acquire(blocking=False):
            return False
        try:
            return self._release.alive and bool(self._lib.fd3_reusable(self._handle))
        finally:
            self._lock.release()

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise native.Error("Session is busy")
        try:
            self._release()
        finally:
            self._lock.release()

    def warmup_icl(self, *, prefault=False):
        """Cache the reference instruction. Optionally touch host weights on high-RAM systems."""
        if type(prefault) is not bool:
            raise ValueError("prefault must be boolean")
        if not hasattr(self._lib, "fd3_warmup_icl"):
            raise native.Error("Library does not support ICL warmup")
        with self._operation() as handle:
            if self._lib.fd3_warmup_icl(handle, int(prefault)):
                raise native.error(self._lib)

    def reset_cache(self, budget_mib=512):
        """Discard all shared prefix snapshots. Set zero to disable storage."""
        if not hasattr(self._lib, "fd3_prefix_cache_reset"):
            raise native.Error("Library does not support prefix cache budgets")
        with self._operation() as handle:
            if self._lib.fd3_prefix_cache_reset(handle, _int("budget_mib", budget_mib)):
                raise native.error(self._lib)

    def cache_stats(self):
        """Host prefix bytes, budget and counters across all siblings."""
        if not hasattr(self._lib, "fd3_prefix_cache_stats"):
            raise native.Error("Library does not support prefix cache statistics")
        stats = native.CacheStats(c.sizeof(native.CacheStats))
        with self._operation() as handle:
            if self._lib.fd3_prefix_cache_stats(handle, c.byref(stats)):
                raise native.error(self._lib)
        return {name: getattr(stats, name) for name, _ in stats._fields_ if name != "size"}

    def encode_wav(self, path):
        """Encode once. Reuse the returned [10, frames] codes with set_references."""
        if not hasattr(self._lib, "fd3_encode_wav"):
            raise native.Error("Library does not support WAV references")
        return self._encode_audio(self._lib.fd3_encode_wav, _encode(os.fspath(path)))

    def encode_wav_bytes(self, wav: bytes):
        """Use the same native codec on a RIFF/WAVE buffer, without a temporary file."""
        if not isinstance(wav, bytes) or not 0 < len(wav) < 2**32:
            raise ValueError("Expected a nonempty WAV byte string")
        if not hasattr(self._lib, "fd3_encode_wav_memory"):
            raise native.Error("Library does not support in-memory WAV references")
        return self._encode_audio(self._lib.fd3_encode_wav_memory, wav, len(wav))

    def _encode_audio(self, encode, *args):
        capacity = 4096
        data = (c.c_int32 * (capacity * 10))()
        with self._operation() as handle:
            n = encode(handle, *args, data, capacity)
            if not n:
                raise native.error(self._lib)
        return tuple(tuple(data[i:10*n:10]) for i in range(10))

    def set_references(self, references=()):
        """Replace conditioning with (transcript, [10, frames] codes) pairs. No arguments clears it."""
        if not hasattr(self._lib, "fd3_set_references"):
            raise native.Error("Library does not support reference conditioning")
        rows = []
        remaining = 8192
        for transcript, codes in references:
            if len(codes) != 10:
                raise ValueError("Expected [10, frames] reference codes")
            n = len(codes[0])
            if not 1 <= n <= remaining or any(len(book) != n for book in codes):
                raise ValueError("Invalid reference frame count")
            remaining -= n
            values = [_code_index(v) for frame in zip(*codes) for v in frame]
            if any(not 0 <= v < 4096 for v in values):
                raise ValueError("Reference code outside 0..4095")
            data = (c.c_int32 * len(values))(*values)
            rows.append(native.Reference(_encode(transcript), data, n))
        refs = (native.Reference * len(rows))(*rows)
        with self._operation() as handle:
            if self._lib.fd3_set_references(handle, refs, len(refs)):
                raise native.error(self._lib)

    def _reset_conditioning(self):
        if hasattr(self._lib, "fd3_set_references"):
            self.set_references()

    def prompt_rows(self, text: str) -> int:
        with self._operation() as handle:
            n = self._lib.fd3_prompt_rows(handle, _encode(text))
            if not n:
                raise native.error(self._lib)
            return n

    def cuda(self, *, positions: int, sessions: int = 1, vram_mib: int = 0,
             compact_tower: bool = False, feedback: int = 0, cache_text: bool = False) -> Placement:
        """Reserve context. cache_text retains complete no-reference prompts in the host LRU."""
        if type(cache_text) is not bool:
            raise ValueError("cache_text must be boolean")
        if type(compact_tower) is not bool:
            raise ValueError("compact_tower must be boolean")
        plan = native.Plan(c.sizeof(native.Plan), _int("positions", positions, 1, 12288),
                           _int("sessions", sessions, 1), _int("vram_mib", vram_mib),
                           int(compact_tower))
        with self._operation() as handle:
            _int("feedback", feedback)
            if cache_text:
                feedback |= 8192  # FD3_CACHE_TEXT
            if feedback:
                if not hasattr(self._lib, "fd3_cuda_auto_ex"):
                    raise native.Error("Library does not support feedback scheduling")
                ret = self._lib.fd3_cuda_auto_ex(handle, c.byref(plan), feedback)
            else:
                ret = self._lib.fd3_cuda_auto(handle, c.byref(plan))
            if ret:
                raise native.error(self._lib)
            self.placement = Placement(plan.positions, sessions, vram_mib, compact_tower,
                                       plan.slots, plan.scheduling, plan.free_mib,
                                       plan.estimated_mib, expert_format=self.expert_format)
            return self.placement

    def rank_experts(self, counts):
        """Set flat layer-major top-8 counts for this model between cuda() and warmup."""
        if len(counts) != 40 * 256:
            raise ValueError("Expected 40 x 256 expert counts")
        values = (c.c_uint32 * (40 * 256))(*(_int("count", n) for n in counts))
        with self._operation() as handle:
            if not hasattr(self._lib, "fd3_cuda_expert_profile"):
                raise native.Error("Library does not support expert profiles")
            if self._lib.fd3_cuda_expert_profile(handle, values, len(values)):
                raise native.error(self._lib)

    def fork(self) -> Session:
        """Share weights after a warm-up of at least two generated frames."""
        with self._operation() as handle:
            sibling = Session.__new__(Session)
            sibling._attach(self._lib, self._lib.fd3_fork(handle), self.placement)
            return sibling

    def _fork_pool(self):
        """Only for an unpublished pool. Older runtimes keep their original checks."""
        if not hasattr(self._lib, "fd3_fork_pool"):
            try:
                return self.fork(), None
            except native.Error as exc:
                # Only old libraries need string matching. They cannot report
                # the free memory at the instant the native check failed.
                if str(exc) != "insufficient CUDA budget for another session":
                    raise
                return None, None
        pressure = native.Pressure(c.sizeof(native.Pressure))
        with self._operation() as handle:
            child = self._lib.fd3_fork_pool(handle, c.byref(pressure))
            if not child and pressure.required_mib:
                return None, pressure
            sibling = Session.__new__(Session)
            sibling._attach(self._lib, child, self.placement)
            return sibling, None

    def speak(self, text: str, sink: Callable[[bytes], bool | None], **settings) -> Finish:
        """Send PCM chunks to sink on this thread. Return False from sink to cancel."""
        return self._speak(self._lib.fd3_speak, text, sink, settings)

    def _speak_as_reference(self, text, sink, **settings):
        return self._speak(self._lib.fd3_speak_and_reference, text, sink, settings)

    def _speak(self, generate, text, sink, settings):
        if not callable(sink):
            raise TypeError("sink must be callable")
        data = _encode(text)
        with self._operation() as handle:
            opt = _options(self._lib, **settings)
            monitor = self._load_monitor
            if monitor is not None:
                sink = monitor.start(self, handle, sink)
            errors = []

            @native.Sink
            def receive(samples, count, context):
                try:
                    return int(sink(c.string_at(samples, count * 2)) is not False)
                except BaseException as exc:
                    errors.append(exc)
                    return 0

            result = generate(handle, data, c.byref(opt), receive, None)
            if errors:
                raise errors[0]
            if result < 0:
                raise native.error(self._lib)
            if monitor is not None and result == Finish.EOS and monitor.elapsed > 0:
                monitor.observe(monitor.size / (88200 * monitor.elapsed))
            return Finish(result)

    def stream(self, text: str, **settings):
        """Use 'with session.stream(text) as chunks' to pull bounded PCM audio."""
        from .stream import stream
        return stream(self, text, settings)
