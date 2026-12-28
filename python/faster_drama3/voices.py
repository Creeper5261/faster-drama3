"""Voice names and encoded WAVs are scoped to one model, independent of CUDA lanes."""

from array import array
from collections import OrderedDict
from hashlib import sha256
from threading import Condition
from time import perf_counter

from ._native import Error
from .session import _encode


def voice_id(name):
    if (not isinstance(name, str) or not 1 <= len(name) <= 64
            or name in {".", "..", "default"}
            or any(not (c.isalnum() or c in "._-") for c in name)):
        raise ValueError("Invalid voice ID")
    return name


def _check(cancelled):
    if cancelled and cancelled():
        raise ConnectionAbortedError("Client left during reference preparation")


class Voices:
    """Bounded content cache and named, immutable (transcript, codes) pairs."""

    def __init__(self):
        self._condition = Condition()
        self._names = {}
        self._pending = set()
        self._codes = OrderedDict()
        self._hits = self._encodes = self._revision = 0

    def names(self):
        with self._condition:
            return sorted(self._names)

    def remove(self, name):
        with self._condition:
            if self._names.pop(voice_id(name), None) is None:
                return False
            self._revision += 1
            return True

    def stats(self):
        with self._condition:
            return dict(registered=len(self._names), encoded=len(self._codes), revision=self._revision,
                        encoding=len(self._pending), hits=self._hits, encodes=self._encodes)

    def _encode(self, lane, data, cancelled):
        if not isinstance(data, bytes) or not 0 < len(data) <= 16 << 20:
            raise ValueError("Expected a WAV of at most 16 MiB")
        key = sha256(data).digest()
        with self._condition:
            while key in self._pending:
                _check(cancelled)
                self._condition.wait(0.1 if cancelled else None)
            if key in self._codes:
                self._hits += 1
                self._codes.move_to_end(key)
                return self._codes[key], True
            self._pending.add(key)
        try:
            _check(cancelled)
            try:
                # Use two bytes per code. Do not retain the source recording.
                codes = tuple(memoryview(array("H", row).tobytes()).cast("H")
                              for row in lane.encode_wav_bytes(data))
            except Error as exc:
                raise ValueError("Cannot encode reference WAV") from exc
            with self._condition:
                self._encodes += 1
                self._codes[key] = codes
                if len(self._codes) > 256:
                    self._codes.popitem(last=False)
            return codes, False
        finally:
            with self._condition:
                self._pending.discard(key)
                self._condition.notify_all()

    @staticmethod
    def _text(text):
        if not 1 <= len(_encode(text)) <= 32768 or not text.strip():
            raise ValueError("Expected a nonempty reference transcript")
        return text

    def register(self, lane, name, wav, transcript, cancelled):
        name = voice_id(name)
        self._text(transcript)
        start = perf_counter()
        codes, hit = self._encode(lane, wav, cancelled)
        elapsed = perf_counter() - start
        pair = (transcript, codes)
        # Ask the native tokenizer to validate speaker tags before publishing.
        self.bind(lane, [pair])
        _check(cancelled)
        with self._condition:
            if len(self._names) >= 128 and name not in self._names:
                raise ValueError("Voice limit reached")
            self._names[name] = pair
            self._revision += 1
        return dict(id=name, frames=len(codes[0]), cached=hit, encode_ms=1000 * elapsed)

    @staticmethod
    def bind(lane, pairs):
        try:
            lane.set_references(pairs)
        except Error as exc:
            raise ValueError("Invalid reference prompt") from exc

    def condition(self, lane, voice, references, cancelled):
        if voice != "default":
            if references:
                raise ValueError("Specify either a voice or ordered references")
            references = [voice_id(voice)]
        if not isinstance(references, (list, tuple)) or len(references) > 16:
            raise ValueError("Expected up to 16 ordered references")
        if not references:
            lane._reset_conditioning()
            return
        # Snapshot all names together. An update cannot change the middle of a prompt.
        with self._condition:
            items = [self._names[voice_id(r)] if isinstance(r, str) else None for r in references]
        for i, item in enumerate(items):
            if item is not None:
                continue
            source = references[i]
            if not isinstance(source, (list, tuple)) or len(source) != 2:
                raise ValueError("Expected a voice ID or a (WAV bytes, transcript) pair")
            audio, text = source
            self._text(text)
            codes, _ = self._encode(lane, audio, cancelled)
            items[i] = (text, codes)
        self.bind(lane, items)
